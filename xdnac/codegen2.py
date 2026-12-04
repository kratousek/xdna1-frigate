# SPDX-License-Identifier: Apache-2.0
"""[xopt] Direct-DMA chained codegen on top of the base xdnac package.

Idea: every activation tensor lives in ONE buffer object ("act BO") in a padded layout
    [(H+2) x (W+2) pixels] x ps int16      (ps = pixel record size in channels, multiple of 32)
so that stride-1 convolutions read their input straight from it through the shim DMA (1x1: plain rows,
3x3: flat-index im2col with 3 chained BDs) and write their output straight into the next tensor's
record - no CPU pack / unpack / sync between layers. Consecutive such convolutions are emitted as one
control-code stream = one ioctl ("segment").

  * channel SLICE          -> a view (same record, channel offset)
  * CONCAT (equal scales)  -> producers write into the concat record at a channel offset
  * the two junk columns that the flat-index trick produces land on the padding pixels; if a 3x3
    convolution reads that record next, a "zero tile" (zero weights, zero bias) rewrites the padding.
  * 3x3 stride-2 convolutions read a SPLIT record: even and odd rows of the tensor are two records with a row pitch
    of two output rows, so that the flat output index addresses the taps with a step of two pixels. Such a tensor is
    written by the CPU (pooling) or by the first convolution.
  * the first convolution (3x3 stride 2 on the image) reads "vertical im2col" records packed by the CPU (STEM step)
  * an ADD is fused into the convolution that produces one of its operands (engines with a residual chunk)
  * Q ROWS (engine v8): a stride-1 convolution with at most 64 output channels computes q = 2 or 4 neighbouring
    pixels per tile row, one per group of engine columns (activation position = q pixel records, 3x3: two taps,
    per-column weights / row mask / output BD) -> q times fewer tiles; q is chosen by a cycle model (run_cost)
  * RUN GROUPS: runs that do not depend on each other (the blocks / passes / tile ranges of one convolution, and
    convolutions that become ready together and touch different records) are queued back to back with their own
    BD ids and the control code waits once, for the last of them. The wait and the restart of the streams cost
    ~18 us per run; runs that read what the previous run wrote must still wait (the shim would read stale data).
Everything else (pooling, upsample, other convolutions) stays on the CPU / base path.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import txn as T
from .device import address_mode
from .codegen import (ENGINE, PDI_LIB_DIR, _check_no_magic_collision, _DynKTemplate,
                      compile_to_xdnapkg, pack_inband_param_chunk_128)
from .hw_spec import align_up
from .ir import XdnaGraph

M_T, N_T = 256, 128
ZSRC_OFF, TRASH_OFF, ROOTS_OFF = 0, 128 * 1024, 256 * 1024
MAX_SEG_BYTES = 160 * 1024
ACT_TO_MODE = {"SILU_LUT": 0, "NONE": 1, "RELU": 2, "RELU6": 3}


def _ins(op: Dict[str, Any]) -> List[int]:
    return list(op["in_ids"]) if "in_ids" in op else [op["in_id"]]


def _a32(c: int) -> int:
    return (c + 31) // 32 * 32


def _subrange(pcs: List[Tuple[int, int]], st: int, n: int) -> List[Tuple[int, int]]:
    out, pos = [], 0
    for (o, k) in pcs:
        a, b = max(st, pos), min(st + n, pos + k)
        if a < b:
            out.append((o + a - pos, b - a))
        pos += k
    return out


def _merge(pcs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for (o, n) in pcs:
        if out and out[-1][0] + out[-1][1] == o:
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((o, n))
    return out


def emit_run(tmpl: _DynKTemplate, n_rep: int, a_bds, b_words: int, b_off: int, c_bds, a_res: int = 9,
             abs_addr: bool = False, tokens: int = 3, ids=None, sync: bool = True):
    """One tile-run: every shim BD is programmed once and the task queues repeat it n_rep times.

    a_bds[col] / c_bds[col]: list of BD specs (dicts) chained in order:
        len, d0w, d1w, d1s [, d0s, d2s], off (bytes in the arg BO), arg (0 = A side, 2 = C side), it (iteration
        step in words, 0 = none)
    abs_addr: no address-patch ops; returns relocations (byte offset of the BD's address word in the returned
    stream, argument index, byte offset in the argument) that the runtime resolves once at load time.
    tokens: which task-completion tokens the run waits for: bit 0 = the output (S2MM) of every column, bit 1 = also
    the activation and weight streams (MM2S). The outputs are written last, so their tokens are enough.
    ids: BD ids of the run, per column (A chain, weights, C chain); None = the template's 0 / 1 / 2 + the free ones.
    sync=False: the run is only queued (no tokens, no wait). The following runs must use other BD ids until one of
    them waits; the cores take the tiles of all of them as one stream (see emit_group).
    Returns (chunks, number of ops, relocations)."""
    assert 1 <= n_rep <= 64
    assert (ids is None and sync) or abs_addr
    out: List[bytes] = []
    nops = pos = 0
    relocs: List[Tuple[int, int, int]] = []
    bw_pos: Dict[int, int] = {}

    def put(b: bytes, n: int = 1):
        nonlocal nops, pos
        out.append(b); nops += n; pos += len(b)

    for o in tmpl.tpl:
        if o.kind == T.OP_BLOCKWRITE:
            col = T.col_of(o.reg)
            bdid = (T.local(o.reg) - T.SHIM_BD_BASE) // T.SHIM_BD_STRIDE
            arg = tmpl.tpl_arg[(col, bdid)]
            assert bdid == arg
            if arg == 1:
                bd = T.Bd.decode(o.words)
                bd.length = b_words
                bw_pos[o.reg] = pos
                put(T.mk_blockwrite(o.reg if ids is None else T.bd_reg(col, ids[col][1]), bd.encode()))
                continue
            specs = a_bds[col] if arg == 0 else c_bds[col]
            if ids is not None:
                bids = list(ids[col][0] if arg == 0 else ids[col][2])
                assert len(bids) == len(specs)
            elif arg == 0:
                assert len(specs) - 1 <= a_res
                bids = [bdid] + tmpl.free_ids[: len(specs) - 1]
            else:
                assert len(specs) - 1 <= len(tmpl.free_ids) - a_res
                bids = [bdid] + tmpl.free_ids[a_res: a_res + len(specs) - 1]
            for i, sp in enumerate(specs):
                bd = T.Bd.decode(o.words)
                bd.length = sp["len"]
                bd.d0_wrap, bd.d0_step = sp["d0w"], sp.get("d0s", 1)
                bd.d1_wrap, bd.d1_step = sp["d1w"], sp["d1s"]
                bd.d2_step = sp.get("d2s", 1)
                assert bd.length > 0 and 0 <= bd.d0_wrap < 1024 and 0 <= bd.d1_wrap < 1024
                assert 1 <= bd.d0_step <= (1 << 20) and 1 <= bd.d1_step <= (1 << 20) and 1 <= bd.d2_step <= (1 << 20)
                bd.next_bd = bids[i + 1] if i + 1 < len(specs) else None
                bd.tlast_suppress = (arg == 0 and i + 1 < len(specs))
                if n_rep > 1 and sp.get("it", 0):
                    assert sp["it"] <= (1 << 20)
                    bd.iter_wrap, bd.iter_step = n_rep, sp["it"]
                else:
                    bd.iter_wrap, bd.iter_step = 1, 1
                if abs_addr:
                    assert sp["off"] % 4 == 0 and sp["off"] >= 0
                    relocs.append((pos + 20, sp["arg"], sp["off"]))
                    put(T.mk_blockwrite(T.bd_reg(col, bids[i]), bd.encode()))
                else:
                    put(T.mk_bd(col, bids[i], bd, sp["arg"], sp["off"]), 2)
        elif o.kind == T.OP_DDR_PATCH:
            if o.arg_idx == 1:
                if abs_addr:
                    relocs.append((bw_pos[o.reg - 4] + 20, 1, o.arg_plus + b_off))
                else:
                    put(T.mk_ddr_patch(o.reg, 1, o.arg_plus + b_off))
        elif o.kind == T.OP_WRITE32 and T.local(o.reg) in T.QUEUE_REGS:
            v = (o.value & ~(0xFF << 16)) | ((n_rep - 1) << 16)
            if ids is not None:                               # the template's BD ids are 0 = A, 1 = B, 2 = C
                st = ids[T.col_of(o.reg)]
                v = (v & ~0xF) | (st[0][0], st[1], st[2][0])[o.value & 0xF]
            if not sync or (not tokens & 2 and T.QUEUE_REGS[T.local(o.reg)].startswith("MM2S")):
                v &= 0x7FFFFFFF                               # no token for this task
            put(T.mk_write32(o.reg, v))
        elif o.kind == T.OP_TCT_SYNC:
            direction = int.from_bytes(o.raw[8:12], "little") & 0xFF      # 0 = S2MM, 1 = MM2S
            if sync and (tokens & 2 or direction == 0):
                put(o.raw)
        else:
            put(o.raw)
    return out, nops, relocs


def compile_to_xdnapkg2(graph: XdnaGraph, weights: Dict[str, np.ndarray], out_pkg_dir: str,
                        direct: bool = True, verbose: bool = True, share: bool = True, bench_reps: int = 0,
                        fuse_add: bool = True, split_s2: bool = True, stem_q: bool = True,
                        abs_addr: Optional[bool] = None, qrows: int = 3, tokens: int = 1, group: int = 3) -> str:
    """abs_addr: absolute DMA addresses in the control code (True) or the firmware's address patching (False);
    None = device.address_mode("auto"): absolute only on an NPU with tested firmware."""
    if abs_addr is None:
        abs_addr = address_mode("auto") == "abs"
    abs_addr = bool(abs_addr) and bool(ENGINE["mask"])      # absolute addresses need the engine's row mask
    # The pre-pass writes the graph description (program.json). Its weights and control code are for convolutions
    # packed by the CPU, which this engine does not run (see the check at the end): the package starts without them.
    compile_to_xdnapkg(graph, weights, out_pkg_dir, bd_repeat=True)
    with open(os.path.join(out_pkg_dir, "program.json")) as f:
        prog = json.load(f)
    for op in prog["ops"]:
        op.pop("chunks", None)
    wt_blob = bytearray()
    txn_blob = bytearray()
    tmpl = _DynKTemplate(os.path.join(PDI_LIB_DIR, f"{ENGINE['name']}.npu_inst.txt"))
    PA = ENGINE["param_a"]                       # dummy A chunks consumed with the parameter chunk
    # Engine v6: the parameter chunk is the FIRST B chunk of a tile and carries a plan (number of activation chunks,
    # weight chunks ("taps") per activation chunk, K-groups to multiply); an activation chunk has 66 positions and
    # tap t uses the positions shifted by t, so one transfer of a pixel row serves the three kw of a 3x3 kernel.
    V6 = bool(ENGINE.get("v6"))
    NPOS = 66 if V6 else 64                      # positions (M rows + sliding margin) per activation chunk
    CHW = NPOS * 64                              # words of one activation chunk
    slide = V6 and bool(int(os.environ.get("XO_SLIDE", "1")))
    assert not V6 or PA == 0
    TOK = int(os.environ.get("XO_TOKENS", int(tokens))) if V6 else 3
    # RUN GROUPS: at most GR independent runs are queued before the control code waits (1 = every run waits)
    GR = min(3, int(os.environ.get("XO_GROUP", int(group)))) if (V6 and abs_addr) else 1     # (4 = queue depth: untested)
    # Q ROWS (engines with the general row mask): a convolution with few output channels computes q neighbouring
    # pixels per M row, one per group of engine columns -> q times fewer tiles (and epilogs).
    # qrows: bit 0 = 1x1 convolutions, bit 1 = 3x3 stride 1
    #        tests: bit 2 = always the largest q that fits (default: the cheaper one by the cycle model),
    #               bit 3 = 1x1: never the contiguous layout, bit 4 = at most 2 pixels per row
    QR = (int(os.environ.get("XO_QROWS", int(qrows))) & 31) if (V6 and ENGINE.get("qrows")) else 0

    ops: List[Dict[str, Any]] = prog["ops"]
    tens: List[Dict[str, Any]] = prog["tensors"]
    NT = len(tens)
    H = [t["shape"][1] for t in tens]
    W = [t["shape"][2] for t in tens]
    C = [t["shape"][3] for t in tens]
    node_by_id = {n.id: n for n in graph.nodes}
    g_inputs = set(prog["inputs"])
    cons: Dict[int, List[int]] = defaultdict(list)
    for i, op in enumerate(ops):
        for t in _ins(op):
            cons[t].append(i)

    def cand_direct(op: Dict[str, Any]) -> bool:
        if not direct or op["op_type"] != "CONV2D_NHWC" or (op["sh"], op["sw"]) != (1, 1):
            return False
        if op["in_id"] in g_inputs or (op["ih"], op["iw"]) != (op["oh"], op["ow"]):
            return False
        geo = (op["kh"], op["kw"], op["pt"], op["pl"], op["pb"], op["pr"])
        return geo in ((1, 1, 0, 0, 0, 0), (3, 3, 1, 1, 1, 1))

    # ---- stride-2 convolutions on the direct path (need the on-chip row mask) --------------------------------------
    def geo_s2(op: Dict[str, Any]) -> bool:
        return (op["op_type"] == "CONV2D_NHWC" and (op["kh"], op["kw"], op["sh"], op["sw"]) == (3, 3, 2, 2)
                and (op["pt"], op["pl"]) == (1, 1) and op["pb"] <= 1 and op["pr"] <= 1
                and 2 * op["oh"] - 1 <= op["ih"] - 1 + op["pb"] and 2 * op["ow"] - 1 <= op["iw"] - 1 + op["pr"]
                and op["ih"] <= 2 * op["oh"] + 1 and op["iw"] <= 2 * op["ow"] + 1)

    prod_of = {op["out_id"]: i for i, op in enumerate(ops)}
    g_outputs = set(prog["outputs"])
    stem_ops, s2_ops = set(), set()
    if direct and ENGINE["mask"] and split_s2:
        for i, op in enumerate(ops):             # the first convolution: image -> "vertical im2col" records (CPU)
            if geo_s2(op) and op["in_id"] in g_inputs and op["ci"] <= 4 and op["groups"] == 1:
                stem_ops.add(i)
        for i, op in enumerate(ops):             # input in the split layout: written by the CPU or by the stem
            if not geo_s2(op):
                continue
            t = op["in_id"]
            if t in g_inputs or t in g_outputs or cons[t] != [i] or t not in prod_of:
                continue
            if prod_of[t] in stem_ops or ops[prod_of[t]]["op_type"] in ("AVGPOOL", "MAXPOOL"):
                s2_ops.add(i)
    split_t = set(ops[i]["in_id"] for i in s2_ops)

    needs_contig = {t: any((cand_direct(ops[i]) and ops[i]["kh"] == 3) or i in s2_ops for i in cons[t])
                    for t in range(NT)}

    # ---- views (channel slices) -------------------------------------------------------------------------------
    par: Dict[int, Tuple[int, int]] = {}
    for i, op in enumerate(ops):
        if op["op_type"] != "SLICE" or not direct:
            continue
        P, O = op["in_id"], op["out_id"]
        if list(op["axes"]) == [3] and list(op["steps"]) == [1] and P not in g_inputs and not needs_contig[O]:
            st = op["starts"][0] + (C[P] if op["starts"][0] < 0 else 0)
            par[O] = (P, st)

    # ---- concat placement -------------------------------------------------------------------------------------
    placed: Dict[int, Tuple[int, int]] = {}
    own: Dict[int, List[Tuple[int, int]]] = {t: [(0, C[t])] for t in range(NT)}
    ext: Dict[int, int] = {t: _a32(C[t]) for t in range(NT)}
    concat_copies: Dict[int, List[Tuple[int, int]]] = {}
    virt_ops = set(i for i, op in enumerate(ops) if op["op_type"] == "SLICE" and op["out_id"] in par)
    structural = set()
    for i, op in enumerate(ops):
        if op["op_type"] != "CONCAT" or not direct:
            continue
        O, mem = op["out_id"], list(op["in_ids"])
        if op["axis"] != 3 or not all(op["same_scale"]):
            continue                                              # stays a plain CPU concat
        cur, pcs, copies, k = 0, [], [], 0
        while k < len(mem):
            m, unit = mem[k], None
            if m in par:
                P = par[m][0]
                j, cover = k, 0
                while j < len(mem) and mem[j] in par and par[mem[j]] == (P, cover):
                    cover += C[mem[j]]; j += 1
                if cover == C[P] and P not in par and P not in placed and not needs_contig[P] and P not in g_inputs:
                    unit = (P, j)
            elif m not in placed and not needs_contig[m] and m not in g_inputs:
                unit = (m, k + 1)
            if unit:
                U, k2 = unit
                placed[U] = (O, cur)
                for mm in mem[k:k2]:
                    src = own[U] if mm == U else _subrange(own[U], par[mm][1], C[mm])
                    pcs += [(cur + o, n) for (o, n) in src]
                cur += ext[U]; k = k2
            else:
                copies.append((m, sum(C[x] for x in mem[:k])))
                pcs.append((cur, C[m])); cur += _a32(C[m]); k += 1
        own[O], ext[O] = _merge(pcs), cur
        structural.add(O)
        if copies:
            concat_copies[i] = copies
        else:
            virt_ops.add(i)

    def abs_off(t: int) -> Tuple[int, int]:
        off = 0
        while t in placed:
            t, o = placed[t]
            off += o
        return t, off

    def pieces(t: int) -> Tuple[int, List[Tuple[int, int]]]:
        if t in par:
            r, pp = pieces(par[t][0])
            return r, _subrange(pp, par[t][1], C[t])
        r, b = abs_off(t)
        return r, [(b + o, n) for (o, n) in own[t]]

    plain_ops = set(i for i, op in enumerate(ops) if cand_direct(op))
    direct_ops = plain_ops | s2_ops | stem_ops
    for i in direct_ops:
        if ops[i]["kh"] == 3:
            assert ops[i]["in_id"] not in par and ops[i]["in_id"] not in placed

    # ---- ADDs fused into the convolution that produces one operand ---------------------------------------------
    # The other operand is streamed to the cores as one more A chunk ("residual") and added in the epilog, exactly
    # as the reference computes the ADD. The convolution then writes the ADD's output; its own output tensor is
    # never materialized.
    fuse: Dict[int, Dict[str, Any]] = {}
    fused_add: Dict[int, int] = {}
    if direct and ENGINE.get("res") and fuse_add:
        for k, op in enumerate(ops):
            if op["op_type"] != "ADD" or op["m0"] < 0 or op["m1"] < 0:
                continue
            best = None
            for side in (0, 1):
                t, y = op["in_ids"][side], op["in_ids"][1 - side]
                j = prod_of.get(t)
                if j is None or j not in plain_ops or j in fuse or cons[t] != [k] or ops[j]["co"] > N_T:
                    continue
                if t == y or t in g_outputs or y in g_inputs or (H[t], W[t], C[t]) != (H[y], W[y], C[y]):
                    continue
                _, py = pieces(y)
                _, po = pieces(op["out_id"])
                if len(py) != 1 or py[0][0] % 2 or len(po) != 1 or op["out_id"] in g_inputs:
                    continue
                if best is None or j > best[0]:
                    best = (j, side, y)
            if best:
                j, side, y = best
                ms = [(op["m0"], op["s0"]), (op["m1"], op["s1"])]
                fuse[j] = dict(add=k, res=y, out=op["out_id"], dead=op["in_ids"][side],
                               prm=(*ms[1 - side], *ms[side], op["qmin"], op["qmax"]))
                fused_add[k] = j

    def out_of(i: int) -> int:
        return fuse[i]["out"] if i in fuse else ops[i]["out_id"]

    # ---- which tensors live in the act BO ---------------------------------------------------------------------
    root_of = {t: pieces(t)[0] for t in range(NT)}
    act_roots = set()
    for t in range(NT):
        touched = t in par or t in placed or t in structural
        touched = touched or any(i in direct_ops for i in cons[t])
        touched = touched or any(i in direct_ops and out_of(i) == t for i in range(len(ops)))
        touched = touched or any(f["res"] == t for f in fuse.values())
        if touched:
            act_roots.add(root_of[t])
    for t in range(NT):                       # parents of views must be act as well
        if t in par:
            act_roots.add(root_of[t])
    act_roots -= g_inputs
    zero_roots = set(root_of[ops[i]["in_id"]] for i in direct_ops if ops[i]["kh"] == 3)
    if ENGINE["mask"]:                           # the cores zero the padding rows themselves
        zero_roots = set()

    ps = {r: ext[r] for r in act_roots}
    # q rows: the last tile of a run reads / writes up to q tiles of pixels (masked) instead of one
    qguard: Dict[int, int] = defaultdict(int)
    for i in sorted(plain_ops):
        if QR and ops[i]["co"] <= 64:
            qc = 4 // math.ceil(ops[i]["co"] / 32)
            for t in [ops[i]["in_id"], out_of(i)] + ([fuse[i]["res"]] if i in fuse else []):
                qguard[root_of[t]] = max(qguard[root_of[t]], (qc - 1) * M_T + 16)
    root_off: Dict[int, int] = {}
    cur = ROOTS_OFF
    split_info: Dict[int, Dict[str, int]] = {}
    for r in sorted(act_roots):
        if r in split_t:          # records E (rows 0, 2, ..) and O (rows -1, 1, 3, ..), pixel x in the column x + 1
            cv = ops[cons[r][0]]
            assert r not in par and r not in placed and own[r] == [(0, C[r])]
            RW = 2 * (cv["ow"] + 2)
            n_sl = 2 * math.ceil(cv["oh"] * (cv["ow"] + 2) / M_T) * M_T + 3 * RW + 64
            if prod_of[r] in stem_ops:                # q pixels per M row: up to q tiles of (masked) overrun
                n_sl += 4 * M_T
            rec = align_up(n_sl * ps[r] * 2 + (3 * ps[r] + 512) * 2, 64)
            split_info[r] = dict(E=cur, O=cur + rec, RW=RW, p00=cur + ps[r] * 2, podd=cur + rec + (RW + 1) * ps[r] * 2)
            root_off[r] = cur
            cur += 2 * rec
            continue
        Wp = W[r] + 2
        npx = (H[r] + 2) * Wp + 2 * Wp + 2 * M_T + 16
        if any(root_of[ops[i]["out_id"]] == r for i in stem_ops):
            npx += 4 * M_T
        npx += qguard[r]
        root_off[r] = cur
        cur = align_up(cur + npx * ps[r] * 2 + (3 * ps[r] + 512) * 2, 64)

    # stem: per pass (all rows, or even / odd output rows when the output is split) one record of slots
    # [3 kernel rows x 4 int16], two slots per output pixel; the pixel index runs over rows of Wm output pixels.
    # With few output channels one M row computes q neighbouring pixels, one per group of engine columns (the 128
    # int16 an M row reads cover the 2q+1 slots they need; every column has its own weights, mask and output BD).
    stem_plan: Dict[int, Dict[str, Any]] = {}
    for i in sorted(stem_ops):
        op = ops[i]
        tout, pv, plan = op["out_id"], 12, []
        if tout in split_info:
            si = split_info[tout]
            for odd in (0, 1):
                nrows = (op["oh"] + 1 - odd) // 2
                if nrows:
                    plan.append(dict(Wm=si["RW"], y0=odd, ys=2, nrows=nrows, cbase=si["podd"] if odd else si["p00"]))
        else:
            plan.append(dict(Wm=op["ow"] + 2, y0=0, ys=1, nrows=op["oh"], cbase=None))
        cpp, q = math.ceil(op["co"] / 32), 1
        for qq in (4, 2):
            if stem_q and cpp * qq <= 4 and (2 * qq + 1) * pv <= 128 and all(pz["Wm"] % qq == 0 for pz in plan):
                q = qq
                break
        for pz in plan:
            pz["Wv"], pz["rows"] = op["ow"], pz["nrows"] * (pz["Wm"] // q)       # rows = M rows (groups of q pixels)
            pz["nt"] = math.ceil(pz["rows"] / M_T)
            assert 2 * pz["Wm"] >= op["iw"] + 2
            pz["v_off"] = cur
            cur = align_up(cur + (2 * q * pz["nt"] * M_T + 64) * pv * 2 + 1024, 64)
        stem_plan[i] = dict(pv=pv, passes=plan, q=q, cpp=cpp)
    act_bytes = cur

    arena_off, acur = [], 0
    for t in range(NT):
        arena_off.append(acur)
        acur += align_up(H[t] * W[t] * C[t] * 2, 64)
    x_tensors = []
    for t in range(NT):
        r, pcs = pieces(t)
        if r in split_info:
            x_tensors.append({"kind": 1, "arena_offset": arena_off[t], "root": r, "p00_off": split_info[r]["p00"],
                              "p_odd_off": split_info[r]["podd"], "rw": split_info[r]["RW"], "ps": ps[r],
                              "pieces": [v for p in pcs for v in p]})
        elif r in act_roots:
            x_tensors.append({"kind": 1, "arena_offset": arena_off[t], "root": r,
                              "p00_off": root_off[r] + (W[r] + 3) * ps[r] * 2, "rw": W[r] + 2, "ps": ps[r],
                              "pieces": [v for p in pcs for v in p]})
        else:
            x_tensors.append({"kind": 0, "arena_offset": arena_off[t], "root": t, "p00_off": 0, "rw": W[t],
                              "ps": C[t], "pieces": [0, C[t]]})

    # ---- weights ----------------------------------------------------------------------------------------------
    def put_weights(arr: np.ndarray) -> int:
        pad = (64 - (len(wt_blob) % 64)) % 64
        if pad:
            wt_blob.extend(b"\x00" * pad)
        off = len(wt_blob)
        wt_blob.extend(np.ascontiguousarray(arr).tobytes())
        return off

    zprm = pack_inband_param_chunk_128(np.zeros(N_T, np.int64), np.zeros(N_T, np.int64), np.ones(N_T, np.int64),
                                       None, 1, -32767, 32767, 0)
    zero_wt: List[int] = []                      # weights of the zero-fill runs (address patching only)

    def zero_wt_off() -> int:
        if not zero_wt:
            zero_wt.append(put_weights(np.concatenate([np.zeros((128, N_T), np.int8), zprm], axis=0)))
        return zero_wt[0]

    def conv_params(op: Dict[str, Any]):
        n = node_by_id[op["id"]]
        co = op["co"]
        W_q = weights[n.weight_q_key]
        gr = op["groups"]
        if gr > 1:      # grouped conv = full conv with block-diagonal weights (the DMA reads all channels anyway)
            ci_g, co_g = op["ci"] // gr, co // gr
            W_full = np.zeros((co, op["kh"], op["kw"], op["ci"]), dtype=np.int8)
            for gi in range(gr):
                W_full[gi * co_g:(gi + 1) * co_g, :, :, gi * ci_g:(gi + 1) * ci_g] = W_q[gi * co_g:(gi + 1) * co_g, :, :, :ci_g]
            W_q = W_full
        out_q = graph.tensors[n.outputs[0]].quant
        epi_mode = ACT_TO_MODE.get(n.attrs.get("activation", "NONE"), 1)

        def poly_of(n_):               # engine v9: the layer's table-free SiLU (must match the degree in the cores)
            key = n_.attrs.get("act_poly_key")
            if key is None or int(weights[key][0]) != int(ENGINE["poly"]):
                raise RuntimeError(f"engine {ENGINE['name']} needs the polynomial SiLU of degree {ENGINE['poly']} "
                                   f"(quantize_graph after set_engine): node {n_.id}")
            return weights[key]
        qmax_v = int(out_q.qmax)
        return dict(W=W_q, bias=weights[n.quant.bias_q_key].astype(np.int64),
                    mult=weights[n.quant.mult_key].astype(np.int64), shift=weights[n.quant.shift_key].astype(np.int64),
                    mode=epi_mode, lut=weights[n.quant.act_lut_key].astype(np.int16) if epi_mode == 0 else None,
                    poly=poly_of(n) if epi_mode == 0 and ENGINE.get("poly") else None,
                    qmin=int(out_q.qmin), qmax=qmax_v,
                    q6=min(qmax_v, int(round(6.0 / max(out_q.scale, 1e-12)))) if epi_mode == 3 else 0)

    def block_weights(block, k_chunks: int, kmap, mask=None, res=None, plan=None) -> int:
        """One B stream (weights + in-band parameters) for a block = list of (op, n0, n_val, col0): the output
        channels [n0, n0 + n_val) of op sit in the engine columns starting at col0.
        plan (engine v6) = (activation chunks, taps, period, nk_tail): chunk number a is multiplied over 32 K-groups,
        the last one of every period over nk_tail."""
        W_kn = np.zeros((k_chunks * 128, N_T), dtype=np.int8)
        prm_joint = None
        for ent in block:                 # optional: K offset of this entry's weights, its own row mask, the
            opm, n0, n_val, col0 = ent[:4]    # pixel it computes (q rows) and its own weight map
            ksh = ent[4] if len(ent) > 4 else 0
            msk = ent[5] if len(ent) > 5 else mask
            P = conv_params(opm)
            p0 = 32 * col0
            for (kr, kh_i, kw_i, c0, cn) in (ent[7] if len(ent) > 7 else kmap):
                W_kn[ksh + kr: ksh + kr + cn, p0: p0 + n_val] = P["W"][n0: n0 + n_val, kh_i, kw_i, c0: c0 + cn].T
            bq_p = np.zeros(N_T, dtype=np.int64); bq_p[p0: p0 + n_val] = P["bias"][n0: n0 + n_val]
            mu_p = np.zeros(N_T, dtype=np.int64); mu_p[p0: p0 + n_val] = P["mult"][n0: n0 + n_val]
            sh_p = np.ones(N_T, dtype=np.int64); sh_p[p0: p0 + n_val] = P["shift"][n0: n0 + n_val]
            prm = pack_inband_param_chunk_128(bq_p, mu_p, sh_p, P["lut"], P["mode"], P["qmin"], P["qmax"], P["q6"],
                                              mask=msk, res=res, poly=P["poly"])
            if prm_joint is None:
                prm_joint = prm.copy()
            else:                      # the parameter chunk is self-contained per 32-channel engine column
                p1 = p0 + 32 * math.ceil(n_val / 32)
                prm_joint[:, p0:p1] = prm[:, p0:p1]
        if V6:
            n_a, taps, period, nk_tail = plan
            assert n_a >= 1 and taps in (1, 2, 3) and n_a * taps == k_chunks and 4 <= nk_tail <= 32 and period >= 1
            for a in range(n_a):               # nothing may sit in the K-groups the cores skip
                if a % period == period - 1 and nk_tail < 32:
                    for t in range(taps):
                        assert not W_kn[(a * taps + t) * 128 + 4 * nk_tail: (a * taps + t + 1) * 128].any()
            pw = np.array(plan, dtype="<i4").view(np.int8)       # parameter block bytes 16..31 of every column
            for c in range(4):
                prm_joint[2, 32 * c: 32 * c + 8] = pw[0:8]
                prm_joint[3, 32 * c: 32 * c + 8] = pw[8:16]
            return put_weights(np.concatenate([prm_joint, W_kn], axis=0))
        _check_no_magic_collision(W_kn)
        return put_weights(np.concatenate([W_kn, prm_joint], axis=0))

    trash_c = [[dict(len=4096, d0w=16, d1w=256, d1s=64, off=TRASH_OFF + 64 * c, arg=2, it=0)] for c in range(4)]

    def conv_ops(idxs: List[int], emit: bool = True):
        """Control code of one direct convolution, or of several that share the input and the kernel geometry and
        together fit into the 4 engine columns (one tile-run computes them all).
        Returns (chunks, nops, tiles, runs, k_chunks, relocs); with emit=False (run specs = the arguments of
        emit_run, tiles, runs, k_chunks) - the caller emits the runs itself (emit_group)."""
        i0 = idxs[0]
        op = ops[i0]
        tin = op["in_id"]
        kmap = []
        fz = fuse.get(i0) if len(idxs) == 1 else None
        qsel, kmaps = 1, None
        # passes: the M index runs over rows of Wm pixels (Wv valid), `rows` M rows in nt tiles;
        #         a(col, j0) = A-side BD chain, cb(rout, j0) = byte offset of the output pixel record of M row j0
        if i0 in stem_ops:
            sp = stem_plan[i0]
            pv = sp["pv"]
            psi, span, k_chunks = pv, 3 * pv, 1
            plan = (1, 1, 1, min(32, math.ceil((2 * sp["q"] + 1) * pv / 4)))
            for kh_i in range(3):
                for kw_i in range(3):
                    kmap.append((kw_i * pv + 4 * kh_i, kh_i, kw_i, 0, op["ci"]))
            passes, q, cpp = [], sp["q"], sp["cpp"]
            for pz in sp["passes"]:
                def a_spec(col: int, j0: int, v=pz["v_off"]):
                    return [dict(len=CHW, d0w=64, d1w=NPOS, d1s=q * pv, d2s=64, arg=0, it=M_T * q * pv,
                                 off=v + (j0 + 64 * col) * 2 * q * pv * 2)]
                if pz["cbase"] is None:
                    cb = lambda rout, px, Wm=pz["Wm"]: root_off[rout] + (Wm + 1 + px) * ps[rout] * 2
                else:
                    cb = lambda rout, px, b=pz["cbase"]: b + px * ps[rout] * 2
                Wg = pz["Wm"] // q           # pixel 4m + pix is valid  <=>  (m mod Wg) < ceil((Wv - pix) / q)
                blk = [(op, 0, op["co"], pix * cpp, pix * 2 * pv,
                        (1, Wg, (pz["Wv"] - pix + q - 1) // q, 0, pz["rows"], 256 % Wg, 64 % Wg, pz["nt"]), pix)
                       for pix in range(q)]
                passes.append(dict(Wm=Wg, Wv=pz["Wv"], rows=pz["rows"], nt=pz["nt"], a=a_spec, cb=cb,
                                   split=pz["cbase"] is not None, q=q, block=blk))
        elif i0 in s2_ops:
            si = split_info[tin]
            psi = ps[tin]
            Wm = op["ow"] + 2
            cpk = math.ceil(3 * psi / 128)
            k_chunks, span = 3 * cpk, 3 * psi
            plan = (3 * cpk, 1, cpk, math.ceil((3 * psi - 128 * (cpk - 1)) / 4))
            for kh_i in range(3):
                for kw_i in range(3):
                    kmap.append((kh_i * cpk * 128 + kw_i * psi, kh_i, kw_i, 0, op["ci"]))
            bases = [si["O"], si["E"], si["O"] + si["RW"] * psi * 2]     # input rows 2y-1, 2y, 2y+1

            def a_spec(col: int, j0: int):
                return [dict(len=cpk * CHW, d0w=64, d1w=NPOS, d1s=psi, d2s=64, arg=0, it=M_T * psi,
                             off=b + (j0 + 64 * col) * 2 * psi * 2) for b in bases]
            passes = [dict(Wm=Wm, Wv=op["ow"], rows=op["oh"] * Wm, nt=math.ceil(op["oh"] * Wm / M_T), a=a_spec,
                           cb=lambda rout, j0: root_off[rout] + (Wm + 1 + j0) * ps[rout] * 2)]
        else:
            rin, pin = pieces(tin)
            Wp = op["iw"] + 2
            psi = ps[rin]
            if op["kh"] == 1:
                lo = min(o for o, _ in pin) & ~1
                hi = max(o + n for o, n in pin)
                nch = math.ceil((hi - lo) / 128)
                k_chunks, span = nch, hi - lo
                c0 = 0
                for (o, n) in pin:
                    kmap.append((o - lo, 0, 0, c0, n)); c0 += n

                plan = (nch, 1, nch, max(4, math.ceil((span - 128 * (nch - 1)) / 4)))

                def a_spec(col: int, j0: int):
                    return [dict(len=(nch + PA) * CHW, d0w=64, d1w=NPOS, d1s=psi // 2, d2s=64, arg=0,
                                 it=M_T * psi // 2, off=root_off[rin] + ((Wp + 1 + j0 + 64 * col) * psi + lo) * 2)]
            else:
                span = 3 * psi
                base3 = lambda col, j0, kh_i, q=1: root_off[rin] + (q * (j0 + 64 * col) + kh_i * Wp) * psi * 2
                if slide and psi >= 96:
                    # SLIDING WINDOW, one kernel row per activation chunk (cps slices of 128 channels when the pixel
                    # record is wider): chunk (kh, g) = channels [128g, 128g + 128) of the pixels j .. j + 65 of
                    # the kernel row kh; its three weight chunks are kw = 0, 1, 2 (the cores shift by kw positions).
                    cps = math.ceil(psi / 128)
                    k_chunks = 9 * cps
                    plan = (3 * cps, 3, cps, math.ceil((psi - 128 * (cps - 1)) / 4))
                    for kh_i in range(3):
                        for g in range(cps):
                            for kw_i in range(3):
                                vb, c0 = ((kh_i * cps + g) * 3 + kw_i) * 128, 0
                                for (o, n) in pin:
                                    lo_, hi_ = max(o, 128 * g), min(o + n, 128 * g + 128)
                                    if lo_ < hi_:
                                        kmap.append((vb + lo_ - 128 * g, kh_i, kw_i, c0 + lo_ - o, hi_ - lo_))
                                    c0 += n

                    def a_spec(col: int, j0: int):
                        return [dict(len=cps * CHW, d0w=64, d1w=NPOS, d1s=psi // 2, d2s=64, arg=0, it=M_T * psi // 2,
                                     off=base3(col, j0, kh_i)) for kh_i in range(3)]
                elif slide:
                    # SLIDING WINDOW, narrow records (32 / 64 channels): a position of a chunk is the pixel of rpc
                    # kernel rows one after another (K = slot * psi + channel), i.e. 3 rows in 1 chunk (ps 32, the
                    # 4th slot is never multiplied) or in 2 chunks (ps 64: [kh0 kh1], [kh2 -]).
                    assert psi in (32, 64)
                    rpc = 128 // psi
                    n_a = math.ceil(3 / rpc)
                    real = [min(3, (a + 1) * rpc) - a * rpc for a in range(n_a)]      # kernel rows in chunk a
                    k_chunks = 3 * n_a
                    plan = (n_a, 3, n_a, real[-1] * psi // 4)
                    for kh_i in range(3):
                        for kw_i in range(3):
                            vb, c0 = ((kh_i // rpc) * 3 + kw_i) * 128 + (kh_i % rpc) * psi, 0
                            for (o, n) in pin:
                                kmap.append((vb + o, kh_i, kw_i, c0, n)); c0 += n

                    def a_spec(col: int, j0: int):
                        return [dict(len=CHW, d0w=psi // 2, d1w=rpc, d1s=Wp * psi // 2 if real[a] > 1 else 1,
                                     d2s=psi // 2, arg=0, it=M_T * psi // 2, off=base3(col, j0, a * rpc))
                                for a in range(n_a)]
                else:
                    cpk = math.ceil(3 * psi / 128)
                    k_chunks = 3 * cpk
                    plan = (3 * cpk, 1, cpk, math.ceil((3 * psi - 128 * (cpk - 1)) / 4))
                    for kh_i in range(3):
                        for kw_i in range(3):
                            c0 = 0
                            for (o, n) in pin:
                                kmap.append((kh_i * cpk * 128 + kw_i * psi + o, kh_i, kw_i, c0, n)); c0 += n

                    def a_spec(col: int, j0: int):
                        return [dict(len=(cpk + (PA if kh_i == 2 else 0)) * CHW, d0w=64, d1w=NPOS, d1s=psi // 2,
                                     d2s=64, arg=0, it=M_T * psi // 2, off=base3(col, j0, kh_i)) for kh_i in range(3)]
            rows_px = op["ih"] * Wp
            nt_px = math.ceil(rows_px / M_T)

            def q_layout(q: int):
                """Q ROWS: position m of an activation chunk = the pixels q m .. q m + q - 1 (flat index); the pixel
                q m + p is computed by the engine columns p * (4 / q) .. with their own weight map kmaps[p].
                Returns (plan, a_spec, kmaps)."""
                pq = q * psi                           # int16 from one position to the next
                kms = [[] for _ in range(q)]
                if op["kh"] == 1:
                    lo_ = min(o for o, _ in pin) & ~1
                    spn = max(o + n for o, n in pin) - lo_
                    base = lambda col, j0: root_off[rin] + ((Wp + 1 + q * (j0 + 64 * col)) * psi + lo_) * 2
                    nch_ = math.ceil(spn / 128)
                    ppc = 1                            # pixels that fit into the 128 int16 of one chunk position
                    while ppc < q and spn * 2 * ppc <= 128:
                        ppc *= 2
                    n_b = math.ceil(((q - 1) * psi + spn) / 128)
                    if n_b <= (q // ppc) * nch_ and not QR & 8:    # the q records are read as they lie (K = p * ps + channel)
                        kind = "1x1-contig"
                        pl = (n_b, 1, n_b, max(4, math.ceil(((q - 1) * psi + spn - 128 * (n_b - 1)) / 4)))
                        kof = lambda p: p * psi

                        def a_sp(col: int, j0: int):
                            return [dict(len=n_b * CHW, d0w=64, d1w=NPOS, d1s=pq // 2, d2s=64, arg=0,
                                         it=M_T * pq // 2, off=base(col, j0))]
                    elif nch_ > 1:                     # per pixel its own chunks (one BD per pixel)
                        kind = "1x1-pixel-bds"
                        pl = (q * nch_, 1, nch_, max(4, math.ceil((spn - 128 * (nch_ - 1)) / 4)))
                        kof = lambda p: p * nch_ * 128

                        def a_sp(col: int, j0: int):
                            return [dict(len=nch_ * CHW, d0w=64, d1w=NPOS, d1s=pq // 2, d2s=64, arg=0,
                                         it=M_T * pq // 2, off=base(col, j0) + p * psi * 2) for p in range(q)]
                    elif ppc == 1:                     # per pixel one chunk: the chunk index steps by one pixel
                        kind = "1x1-pixel-chunks"
                        pl = (q, 1, 1, max(4, math.ceil(spn / 4)))
                        kof = lambda p: p * 128

                        def a_sp(col: int, j0: int):
                            return [dict(len=q * CHW, d0w=64, d1w=NPOS, d1s=pq // 2, d2s=psi // 2, arg=0,
                                         it=M_T * pq // 2, off=base(col, j0))]
                    else:                              # ppc pixels per chunk, 128 / ppc int16 each
                        kind = "1x1-packed"
                        sw = 128 // ppc
                        pl = (q // ppc, 1, 1, max(4, math.ceil(((ppc - 1) * sw + spn) / 4)))
                        kof = lambda p: (p // ppc) * 128 + (p % ppc) * sw

                        def a_sp(col: int, j0: int):
                            return [dict(len=CHW, d0w=sw // 2, d1w=ppc, d1s=psi // 2, d2s=pq // 2, arg=0,
                                         it=M_T * pq // 2, off=base(col, j0) + cc * ppc * psi * 2)
                                    for cc in range(q // ppc)]
                    for p in range(q):
                        c0 = 0
                        for (o, n) in pin:
                            kms[p].append((kof(p) + o - lo_, 0, 0, c0, n)); c0 += n
                    return pl, a_sp, kms, f"{kind}-q{q}"
                # 3x3: the window slides by q pixels per tap -> two taps; kw goes to (tap, slot) = divmod(p + kw, q)
                if pq >= 96:                           # one kernel row per activation chunk (cps slices of 128)
                    cps_ = math.ceil(pq / 128)
                    pl = (3 * cps_, 2, cps_, math.ceil((pq - 128 * (cps_ - 1)) / 4))
                    krow = lambda kh_i, K: (kh_i * cps_ + K // 128) * 256 + K % 128

                    def a_sp(col: int, j0: int):
                        return [dict(len=cps_ * CHW, d0w=64, d1w=NPOS, d1s=pq // 2, d2s=64, arg=0, it=M_T * pq // 2,
                                     off=base3(col, j0, kh_i, q)) for kh_i in range(3)]
                else:                                  # 2 x 32 channels: chunks [kh0 kh1], [kh2 -]
                    assert pq == 64
                    pl = (2, 2, 2, 16)
                    krow = lambda kh_i, K: (kh_i // 2) * 256 + (kh_i % 2) * 64 + K

                    def a_sp(col: int, j0: int):
                        return [dict(len=CHW, d0w=32, d1w=2, d1s=Wp * psi // 2 if a == 0 else 1, d2s=32, arg=0,
                                     it=M_T * 32, off=base3(col, j0, 2 * a, q)) for a in range(2)]
                for p in range(q):
                    for kh_i in range(3):
                        for kw_i in range(3):
                            tap, slot = divmod(p + kw_i, q)
                            c0 = 0
                            for (o, n) in pin:
                                K0 = slot * psi + o
                                ka = K0
                                while ka < K0 + n:     # a piece may cross a 128-channel slice
                                    kb = min(K0 + n, (ka // 128 + 1) * 128)
                                    kms[p].append((krow(kh_i, ka) + tap * 128, kh_i, kw_i, c0 + ka - K0, kb - ka))
                                    ka = kb
                                c0 += n
                return pl, a_sp, kms, f"3x3-{'rows' if pq >= 96 else 'narrow'}-q{q}"

            def run_cost(pl, nt_: int) -> int:
                """Core cycles of the tile-runs (counted in the engine v8 ELF; activation stream: ~4600 per chunk)."""
                n_a_, taps_, per_, nkt_ = pl
                mac = sum(taps_ * 16 * (4 * (nkt_ if a % per_ == per_ - 1 else 32) + 45) for a in range(n_a_))
                silu_fix = int(os.environ.get("XO_SILU_FIX", 4000 if ENGINE.get("poly") else 7200))   # v9: no table
                fix = silu_fix if any(conv_params(ops[i])["mode"] == 0 for i in idxs) else 2250
                tile = max(fix + mac + (2060 if fz else 0), (n_a_ + (1 if fz else 0)) * 4575)
                return 25000 * math.ceil(nt_ / 64) + nt_ * tile

            used = sum(math.ceil(ops[i]["co"] / 32) for i in idxs)
            if QR & (1 if op["kh"] == 1 else 2) and (op["kh"] == 1 or slide):
                best = run_cost(plan, nt_px)
                for q in (2, 4):
                    if q * used > 4 or (q > 2 and QR & 16):
                        break
                    nt_q = math.ceil(math.ceil(rows_px / q) / M_T)
                    pl, a_sp, kms, kind = q_layout(q)
                    if run_cost(pl, nt_q) < best or QR & 4:
                        best, qsel, nt_px, qkind = run_cost(pl, nt_q), q, nt_q, kind
                        plan, a_spec, kmaps, k_chunks = pl, a_sp, kms, pl[0] * pl[1]
            if fz:                                   # residual chunk: the ADD's other operand at the output pixels
                assert PA == 0 and op["co"] <= N_T
                ry, py = pieces(fz["res"])
                psy, a_conv = ps[ry], a_spec

                if qsel == 1:
                    def a_spec(col: int, j0: int):
                        return a_conv(col, j0) + [dict(len=CHW, d0w=64, d1w=NPOS, d1s=psy // 2, d2s=64, arg=0,
                                                       it=M_T * psy // 2,
                                                       off=root_off[ry] + ((Wp + 1 + j0 + 64 * col) * psy + py[0][0]) * 2)]
                else:                                # K = 32 * (engine column) + channel: 4 / q columns per pixel
                    def a_spec(col: int, j0: int):
                        return a_conv(col, j0) + [dict(len=CHW, d0w=64 // qsel, d1w=qsel, d1s=psy // 2,
                                                       d2s=qsel * psy // 2, arg=0, it=M_T * qsel * psy // 2,
                                                       off=root_off[ry] + ((Wp + 1 + qsel * (j0 + 64 * col)) * psy
                                                                           + py[0][0]) * 2)]
            passes = [dict(Wm=Wp, Wv=op["iw"], rows=rows_px, nt=nt_px, a=a_spec,
                           cb=lambda rout, j0: root_off[rout] + (Wp + 1 + j0) * ps[rout] * 2)]
        if len(idxs) == 1:
            blocks = [[(op, nb * N_T, min(N_T, op["co"] - nb * N_T), 0)] for nb in range(math.ceil(op["co"] / N_T))]
        else:
            blocks, col = [[]], 0
            for i in idxs:
                blocks[0].append((ops[i], 0, ops[i]["co"], col)); col += math.ceil(ops[i]["co"] / 32)
            assert col <= 4
        if qsel > 1:                 # one entry per pixel p: columns p * (4 / q) .., own mask (pixels q m + p) and weights
            assert len(blocks) == 1 and len(passes) == 1
            gs, pz = 4 // qsel, passes[0]
            Wq, Wvq = pz["Wm"], pz["Wv"]
            pz["q"] = qsel
            pz["block"] = [(o_, n0_, nv_, p * gs + c_, 0,
                            (1, Wq, Wvq, p % Wq, (pz["rows"] - p + qsel - 1) // qsel, (256 * qsel) % Wq,
                             (64 * qsel) % Wq, pz["nt"], qsel), p, kmaps[p])
                           for p in range(qsel) for (o_, n0_, nv_, c_) in blocks[0]]
        chunks: List[bytes] = []
        relocs: List[Tuple[int, int, int]] = []
        specs = []
        nops = runs = tiles = nbytes = 0
        for block in blocks:
            for pz in passes:
                Wm, nt = pz["Wm"], pz["nt"]
                mask = (1, Wm, pz["Wv"], 0, pz["rows"], 256 % Wm, 64 % Wm, nt) if ENGINE["mask"] else None
                blk, q = pz.get("block", block), pz.get("q", 1)
                w_off = block_weights(blk, k_chunks, kmap, mask, fz["prm"] if fz else None, plan)
                owner = {}
                for ent in blk:
                    opm, n0, n_val, col0 = ent[:4]
                    rout, pout = pieces(fz["out"] if fz else opm["out_id"])
                    assert len(pout) == 1 and pout[0][1] == opm["co"], (opm["name"], pout)
                    if i0 in plain_ops:
                        assert (H[root_of[tin]], W[root_of[tin]]) == (H[rout], W[rout]) == (opm["ih"], opm["iw"])
                    else:
                        assert (H[rout], W[rout]) == (opm["oh"], opm["ow"])
                        assert (rout in split_info) == bool(pz.get("split"))
                    for c in range(col0, col0 + math.ceil(n_val / 32)):
                        owner[c] = (rout, pout[0][0] + n0 + 32 * (c - col0), ent[6] if len(ent) > 6 else 0)
                for t0 in range(0, nt, 64):
                    n_rep = min(64, nt - t0)
                    j0 = t0 * M_T
                    c_bds = []
                    for col in range(4):
                        if col not in owner:
                            c_bds.append(trash_c[col])
                        else:
                            rout, mch, pix = owner[col]
                            pso = ps[rout]
                            c_bds.append([dict(len=4096, d0w=16, d1w=256, d1s=q * pso // 2, arg=2,
                                               it=M_T * q * pso // 2, off=pz["cb"](rout, q * j0 + pix) + mch * 2)])
                    spec = (n_rep, [pz["a"](c, j0) for c in range(4)], (k_chunks + 1) * 1024, w_off, c_bds)
                    specs.append(spec); runs += 1
                    if emit:
                        o_, n_, r_ = emit_run(tmpl, *spec, abs_addr=abs_addr, tokens=TOK)
                        relocs += [(nbytes + p_, a_, f_) for (p_, a_, f_) in r_]
                        chunks += o_; nops += n_; nbytes += sum(len(x) for x in o_)
                tiles += nt
        for bi, i in enumerate(idxs):                      # per-conv facts for the cost model
            o = ops[i]
            conv_facts[i] = dict(H=o["oh"], W=o["ow"], kh=o["kh"], ci=o["ci"], co=o["co"], ps=psi, span=span,
                                 nt=sum(pz["nt"] for pz in passes), blocks=len(blocks) if bi == 0 else 0,
                                 lead=int(bi == 0), mode=conv_params(o)["mode"], kc=k_chunks, res=int(bool(fz)),
                                 s2=int(i in s2_ops), stem=int(i in stem_ops), na=plan[0], taps=plan[1], q=qsel)
            stat["q_convs"] = stat.get("q_convs", 0) + (qsel > 1)
        if qsel > 1:
            stat.setdefault("q_kinds", {})
            stat["q_kinds"][qkind + ("-res" if fz else "")] = stat["q_kinds"].get(qkind + ("-res" if fz else ""), 0) + 1
        if not emit:
            return specs, tiles, runs, k_chunks
        return chunks, nops, tiles, runs, k_chunks, relocs

    def emit_group(specs):
        """RUN GROUP: mutually independent runs queued back to back, each with its own BD ids; only the last one
        issues tokens and is waited for (the task queues are FIFOs, so its end implies the end of all of them).
        The wait and the start of the streams after it cost ~18 us per run - a group pays them once."""
        if len(specs) == 1:
            return emit_run(tmpl, *specs[0], abs_addr=abs_addr, tokens=TOK)
        assert len(specs) <= 4                                 # depth of a task queue
        free = [list(range(T.SHIM_NUM_BDS)) for _ in range(4)]
        ch: List[bytes] = []
        rl: List[Tuple[int, int, int]] = []
        no = pos = 0
        for k, sp in enumerate(specs):
            ids = []
            for col in range(4):
                na, nc, f = len(sp[1][col]), len(sp[4][col]), free[col]
                assert len(f) >= na + 1 + nc
                ids.append((f[:na], f[na], f[na + 1: na + 1 + nc]))
                del f[: na + 1 + nc]
            o_, n_, r_ = emit_run(tmpl, *sp, abs_addr=abs_addr, tokens=TOK, ids=ids, sync=(k == len(specs) - 1))
            rl += [(pos + p_, a_, f_) for (p_, a_, f_) in r_]
            ch += o_; no += n_; pos += sum(len(x) for x in o_)
        return ch, no, rl

    def zero_ops(r: int):
        """Zero tiles that rewrite the padding pixels of root r (right/left pad pairs + bottom row)."""
        assert not V6
        Hh, Wp, pw = H[r], W[r] + 2, ps[r] // 2
        groups = 2 * pw // 16
        parts = [groups // 4 + (1 if c < groups % 4 else 0) for c in range(4)]
        bottom_words = (Wp - 1) * pw
        y = bdone = 0
        chunks: List[bytes] = []
        nops = runs = 0
        a_bds = [[dict(len=(1 + PA) * 4096, d0w=64, d1w=64, d1s=64, d2s=64, arg=0, it=0, off=ZSRC_OFF + col * 64 * 256)]
                 for col in range(4)]
        while y < Hh or bdone < bottom_words:
            ny = min(Hh - y, 4096 // (parts[0] * 16)) if y < Hh else 0
            c_bds, woff = [], 0
            for col in range(4):
                sp, used = [], 0
                if ny and parts[col]:
                    nw = parts[col] * 16
                    sp.append(dict(len=ny * nw, d0w=nw, d1w=ny, d1s=Wp * pw, arg=2, it=0,
                                   off=root_off[r] + ((y + 1) * Wp + W[r] + 1) * ps[r] * 2 + woff * 4))
                    used += ny * nw
                woff += parts[col] * 16
                if y + ny >= Hh and bdone < bottom_words and used < 4096:
                    take = min(4096 - used, bottom_words - bdone)
                    sp.append(dict(len=take, d0w=16, d1w=256, d1s=16, arg=2, it=0,
                                   off=root_off[r] + ((Hh + 1) * Wp + 1) * ps[r] * 2 + bdone * 4))
                    bdone += take; used += take
                if used < 4096:
                    sp.append(dict(len=4096 - used, d0w=16, d1w=256, d1s=16, arg=2, it=0, off=TRASH_OFF + 64 * col))
                c_bds.append(sp)
            y += ny
            o_, n_, _ = emit_run(tmpl, 1, a_bds, 2 * 1024, zero_wt_off(), c_bds)
            chunks += o_; nops += n_; runs += 1
        return chunks, nops, runs

    # ---- schedule ---------------------------------------------------------------------------------------------
    avail = set(g_inputs)
    remaining = list(range(len(ops)))
    steps: List[Dict[str, Any]] = []
    stat = dict(direct_convs=0, legacy_convs=0, segments=0, zero_runs=0, direct_tiles=0, direct_runs=0, copies=0,
                fused_adds=len(fuse), adds=sum(1 for op in ops if op["op_type"] == "ADD"),
                s2_direct=len(s2_ops), stems=len(stem_ops), stem_q=[v["q"] for v in stem_plan.values()],
                waits=0, group_sizes=[0, 0, 0, 0])
    stem_done = set()
    legacy_names: List[str] = []
    conv_info: Dict[int, Dict[str, int]] = {}
    conv_facts: Dict[int, Dict[str, int]] = {}

    def ready(i: int) -> bool:
        if i in fuse and fuse[i]["res"] not in avail:
            return False
        return all(t in avail for t in _ins(ops[i]))

    def flush_seg(seg_chunks, seg_nops, seg_meta, seg_relocs=()):
        if not seg_meta["convs"]:
            return
        tb = T.assemble(tmpl.hdr, seg_chunks, seg_nops)
        if seg_relocs:                 # (word index of the BD address word, argument, byte offset)
            assert all(p_ % 4 == 0 for (p_, _, _) in seg_relocs)
            seg_meta = dict(seg_meta, relocs=[[p_ // 4, a_, f_] for (p_, a_, f_) in seg_relocs])
        steps.append({"k": "seg", "txn_offset": len(txn_blob), "txn_words": len(tb) // 4, **seg_meta})
        txn_blob.extend(tb)
        stat["segments"] += 1

    while remaining:
        progress = True
        while progress:                                           # CPU island (+ virtual ops)
            progress = False
            for i in list(remaining):
                if i in stem_ops and i not in stem_done and ready(i):      # CPU part of the first convolution
                    steps.append({"k": "stem", "i": i, "in": ops[i]["in_id"], "pv": stem_plan[i]["pv"],
                                  "passes": [[pz["v_off"], pz["y0"], pz["ys"], pz["nrows"], 2 * pz["Wm"]]
                                             for pz in stem_plan[i]["passes"]]})
                    stem_done.add(i); progress = True
                    continue
                if i in direct_ops or i in fused_add or not ready(i):
                    continue
                if i in virt_ops:
                    pass
                elif i in concat_copies:
                    for (m, ch) in concat_copies[i]:
                        steps.append({"k": "copy", "in": m, "out": ops[i]["out_id"], "ch": ch}); stat["copies"] += 1
                else:
                    steps.append({"k": "op", "i": i})
                    if ops[i]["op_type"] == "CONV2D_NHWC":
                        stat["legacy_convs"] += 1
                        legacy_names.append(ops[i].get("name") or str(i))
                avail.add(ops[i]["out_id"]); remaining.remove(i); progress = True
        seg_chunks: List[bytes] = []
        seg_relocs: List[Tuple[int, int, int]] = []
        seg_nops, seg_bytes = 0, 16
        seg_meta = {"convs": [], "tiles": 0, "runs": 0}
        progress = True
        while progress:                                           # NPU segment: transitive closure
            progress = False
            wave: List[List[int]] = []                # bundles that are ready together (without groups: one)
            taken = set()
            for i in list(remaining):
                if i in taken or not ready(i):
                    continue
                if i in virt_ops:
                    avail.add(ops[i]["out_id"]); remaining.remove(i); progress = True
                    continue
                if i not in direct_ops or (i in stem_ops and i not in stem_done):
                    continue
                bundle = [i]                              # siblings: same input + geometry, fit into 4 columns
                if share and ops[i]["co"] <= N_T and i not in fuse and i in plain_ops:
                    used = math.ceil(ops[i]["co"] / 32)
                    geo = lambda o: (o["in_id"], o["kh"], o["kw"], o["pt"], o["pl"])
                    for j in remaining:
                        if (j != i and j not in taken and j in plain_ops and j not in fuse
                                and geo(ops[j]) == geo(ops[i]) and ready(j)):
                            cj = math.ceil(ops[j]["co"] / 32)
                            if used + cj <= 4:
                                bundle.append(j); used += cj
                wave.append(bundle); taken.update(bundle)
                if GR <= 1:
                    break                                 # one bundle at a time, in the order of the graph
            if not wave:
                continue
            meta, groups = [], []                         # groups: (chunks, nops, relocs, bundles that start in it)
            if GR <= 1:
                bundle = wave[0]
                ch, no, tiles, runs, kc, rl = conv_ops(bundle)
                for j in bundle:
                    rout = root_of[out_of(j)]
                    if rout in zero_roots:
                        assert not abs_addr
                        zc, zn, zr = zero_ops(rout)
                        ch += zc; no += zn; runs += zr; tiles += zr; stat["zero_runs"] += zr
                meta.append((bundle, tiles, runs, kc))
                groups.append((ch, no, rl, [0]))
                stat["waits"] += runs
            else:
                # RUN GROUPS: the bundles of a wave do not depend on each other. Their runs are packed (first fit)
                # into groups of at most GR runs and 16 BDs per shim; a group is waited for once. Runs of different
                # bundles share a group only if neither touches a root the other writes.
                items = []
                for bi, bundle in enumerate(wave):
                    specs, tiles, runs, kc = conv_ops(bundle, emit=False)
                    i0 = bundle[0]
                    rd = {("stem", i0)} if i0 in stem_ops else {root_of[ops[i0]["in_id"]]}
                    if i0 in fuse:
                        rd.add(root_of[fuse[i0]["res"]])
                    wr = {root_of[out_of(j)] for j in bundle}
                    assert not any(root_of[out_of(j)] in zero_roots for j in bundle)
                    meta.append((bundle, tiles, runs, kc, rd, wr))
                    items += [(sp, bi) for sp in specs]
                bins: List[Dict[str, Any]] = []
                for sp, bi in items:
                    nd = [len(sp[1][c]) + 1 + len(sp[4][c]) for c in range(4)]
                    rd, wr = meta[bi][4], meta[bi][5]
                    for bn in bins:
                        if len(bn["sp"]) >= GR or any(u + n > T.SHIM_NUM_BDS for u, n in zip(bn["bd"], nd)):
                            continue
                        if any((b2 == bi and rd & wr) or (b2 != bi and (meta[b2][5] & (rd | wr) or meta[b2][4] & wr))
                               for b2 in bn["b"]):
                            continue
                        break
                    else:
                        bn = {"sp": [], "bd": [0] * 4, "b": []}
                        bins.append(bn)
                    bn["sp"].append(sp); bn["b"].append(bi); bn["bd"] = [u + n for u, n in zip(bn["bd"], nd)]
                started = set()
                for bn in bins:
                    new = [b2 for b2 in dict.fromkeys(bn["b"]) if b2 not in started]
                    started.update(new)
                    groups.append((*emit_group(bn["sp"]), new))
                    stat["group_sizes"][len(bn["sp"]) - 1] += 1
                stat["waits"] += len(bins)
            for (ch, no, rl, new) in groups:
                sz = sum(len(x) for x in ch)
                if seg_meta["convs"] and seg_bytes + sz > MAX_SEG_BYTES:
                    flush_seg(seg_chunks, seg_nops, seg_meta, seg_relocs)
                    seg_chunks, seg_relocs, seg_nops, seg_bytes = [], [], 0, 16
                    seg_meta = {"convs": [], "tiles": 0, "runs": 0}
                seg_relocs += [(seg_bytes + p_, a_, f_) for (p_, a_, f_) in rl]
                seg_chunks += ch; seg_nops += no; seg_bytes += sz
                for b2 in new:
                    bundle, tiles, runs, kc = meta[b2][:4]
                    seg_meta["tiles"] += tiles; seg_meta["runs"] += runs
                    seg_meta["convs"] += bundle
            for (bundle, tiles, runs, kc, *_) in meta:
                stat["shared_runs"] = stat.get("shared_runs", 0) + (len(bundle) > 1)
                stat["direct_tiles"] += tiles; stat["direct_runs"] += runs
                for bi, j in enumerate(bundle):
                    conv_info[j] = {"tiles": tiles if bi == 0 else 0, "runs": runs if bi == 0 else 0, "k_chunks": kc}
                    stat["direct_convs"] += 1
                    avail.add(ops[j]["out_id"]); remaining.remove(j)
                    if j in fuse:                         # the ADD is done as well
                        avail.add(fuse[j]["out"]); remaining.remove(fuse[j]["add"])
            progress = True
        flush_seg(seg_chunks, seg_nops, seg_meta, seg_relocs)
        if not seg_meta["convs"] and remaining and not any(ready(i) for i in remaining):
            raise RuntimeError("scheduling is stuck")

    # ---- micro-benchmark segments: the same convolution 1x and Rx in one ioctl (re-running it is harmless) -------
    if bench_reps:
        for i in sorted(direct_ops):
            ch, no, tiles, runs, kc, rl = conv_ops([i])
            sz = sum(len(x) for x in ch)
            R = max(2, min(bench_reps, (MAX_SEG_BYTES - 16) // sz))
            for reps in (1, R):
                flush_seg(ch * reps, no * reps, {"convs": [i] * reps, "tiles": tiles * reps, "runs": runs * reps,
                                                 "bench": i, "reps": reps, "kc": kc, "tiles1": tiles, "runs1": runs,
                                                 "mode": conv_params(ops[i])["mode"]},
                          [(16 + k_ * sz + p_, a_, f_) for k_ in range(reps) for (p_, a_, f_) in rl])

    with open(os.path.join(out_pkg_dir, "weights.bin"), "wb") as f:
        f.write(wt_blob)
    with open(os.path.join(out_pkg_dir, "txns.bin"), "wb") as f:
        f.write(txn_blob)
    prog["weights_bytes"], prog["txns_bytes"] = len(wt_blob), len(txn_blob)
    if V6 and stat["legacy_convs"]:
        raise RuntimeError("engine v6 runs direct convolutions only; %d would use the CPU-packed path: %s"
                           % (stat["legacy_convs"], ", ".join(legacy_names[:8]) + (" ..." if len(legacy_names) > 8 else "")))
    stat["abs_addr"] = int(abs_addr)
    prog["xopt"] = {"act_bytes": act_bytes, "arena_bytes": acur, "tensors": x_tensors, "steps": steps, "stat": stat,
                    "nomat": sorted(f["dead"] for f in fuse.values()),
                    "conv_info": {str(k): v for k, v in conv_info.items()},
                    "conv_facts": {str(k): v for k, v in conv_facts.items()}}
    with open(os.path.join(out_pkg_dir, "program.json"), "w") as f:
        json.dump(prog, f)
    if verbose:
        ioctls = stat["segments"] + sum(len(ops[s["i"]]["chunks"]) for s in steps
                                        if s["k"] == "op" and ops[s["i"]]["op_type"] == "CONV2D_NHWC")
        print(f"[xopt] act BO {act_bytes / 1e6:.1f} MB | {stat} | ioctls/inference = {ioctls}")
    return out_pkg_dir
