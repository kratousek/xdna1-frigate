# SPDX-License-Identifier: Apache-2.0
"""Phase 4.2+: Whole-Graph Dynamic-K 1-PDI Codegen for AMD XDNA1 (npu1_4col).

Implements three optimizations:
  1. Exact piecewise-linear SiLU (scalar LUT gather + 32-lane AIE2 vector interpolation)
     + exact 3-limb 48-bit Horner requantization (100% bit-exact with xdna-ref-sim).
  2. Virtual im2col via chained ShimDMA BDs (zero CPU im2col for 3x3 s=1 p=1 and 1x1 s=1 p=0).
  3. Full layer K in a single Dynamic-K tile invocation with in-band epilog parameters in the
     weight stream (zero core L1 BLOCKWRITEs, zero K=256 splitting, 1 persistent PDI).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
from typing import Any, Dict, List, Optional, Tuple, Sequence

import numpy as np

from . import txn as T
from .hw_spec import DEFAULT_NPU1_SPEC, align_up
from .ir import OpNode, XdnaGraph
from .planner import ExecutionPlan, plan_graph


PDI_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdi_lib")
DYNK_ENGINE_NAME = "xopt_v9"          # the only engine shipped (xdnac/pdi_lib/xopt_v9.{pdi,npu_inst.txt})

# Engine features (the code generator and the reference simulator follow them):
#   param_a  number of dummy activation chunks consumed with the in-band parameter chunk (0 = parameter chunk first)
#   mask     on-chip row mask        res   residual ADD fused into the epilog
#   v6       sliding window: 66 positions per activation chunk, 3 weight chunks per activation chunk of a 3x3 kernel
#   qrows    several output pixels per tile row (row-mask vectors at parameter-block bytes 3392..3519)
#   poly     table-free SiLU: relu minus a polynomial bump of this degree (see silu_poly.py); the reference uses it too
ENGINES = {
    "xopt_v9": {"param_a": 0, "mask": True, "res": True, "v6": True, "qrows": True, "poly": 10},
}
ENGINE = {"name": DYNK_ENGINE_NAME, **ENGINES[DYNK_ENGINE_NAME]}


def set_engine(name: str) -> None:
    ENGINE.clear()
    ENGINE.update({"name": name, **ENGINES[name]})
XDNA_MAGIC_BYTES = np.frombuffer(b"XDNAAIE2", dtype=np.uint8)

# Input packing modes for C++ runtime (xdnac_graph.cpp)
INPUT_MODE_DMA_3X3 = 0      # Padded [H+2, W+2, c_pad_dma] BO; 3 chained ShimDMA BDs do virtual im2col
INPUT_MODE_DMA_1X1 = 1      # Direct unpadded [H*W, C_in] BO; 1 ShimDMA BD reads full K directly
INPUT_MODE_PACKED_FULLK = 2 # Pre-packed [m_tiles, 256, k_chunks*128] full-K tiles in BO


def pack_inband_param_chunk_128(
    bq: np.ndarray,
    mult: np.ndarray,
    shift: np.ndarray,
    lut: Optional[np.ndarray],
    mode: int,
    qmin: int,
    qmax: int,
    q6: int,
    mask: Optional[Sequence[int]] = None,
    res: Optional[Sequence[int]] = None,
    poly: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Pack the 128 x 128 int8 in-band parameter chunk (appended to the weight stream).
    Starts with 64-bit magic 'XDNAAIE2' in every column's 4096-byte L1 weight tile.
    Exact layout matching the core microkernels engine/ukernels/{matmul.cc,trunci.cc}.
    """
    N = 128
    assert len(bq) == N and len(mult) == N and len(shift) == N
    if lut is None:
        lut = np.zeros(257, dtype=np.int16)
    l64 = lut.astype(np.int64)
    assert np.abs(l64).max() <= 32767 and np.abs(np.diff(l64)).max() < 32768
    lut32 = ((l64[:256] << 16) | (np.diff(l64) & 0xFFFF)).astype(np.uint32)
    lut32 = lut32[np.arange(256) ^ 0x80]

    prm = np.zeros((128, N), dtype=np.int8)
    for c in range(4):
        img = np.zeros(4096, dtype=np.uint8)
        img[0:8] = XDNA_MAGIC_BYTES
        sl = slice(32 * c, 32 * c + 32)
        sh_c = shift[sl].astype(np.int64)
        mu_c = mult[sl].astype(np.int64)
        S = int(sh_c.max())
        if S <= 0:
            S = 1
        # Keep S <= 46 and Mfold < 2^48 (shrink shift spread safely if a dead/zero channel has huge shift)
        Mfold = []
        for m, sh in zip(mu_c, sh_c):
            if m <= 0:
                Mfold.append(0)
            else:
                dsh = S - int(sh)
                if dsh >= 0:
                    val = int(m) << dsh
                else:
                    val = int(m) >> (-dsh)
                Mfold.append(val)
        while max(Mfold, default=0) >= (1 << 48) or S > 46:
            S -= 1
            Mfold = [v >> 1 for v in Mfold]
        A = np.array(
            [min(2**31 - 1, (1 << (S + 15)) // m + 2) if m > 0 else (2**31 - 1) for m in Mfold],
            dtype=np.int64,
        )
        img[8:12] = np.array([S], dtype="<i4").view(np.uint8)
        M0 = np.array([m & 0xFFFF for m in Mfold], dtype=np.uint16)
        M1 = np.array([(m >> 16) & 0xFFFF for m in Mfold], dtype=np.uint16)
        M2 = np.array([m >> 32 for m in Mfold], dtype=np.uint16)
        for j in range(4):
            o = 64 + 384 * j
            ch = slice(8 * j, 8 * j + 8)
            bias16 = np.tile(bq[sl][ch].astype(np.int64), 2)
            assert np.abs(bias16).max() < 2**31, f"Bias out of int32 range: {np.abs(bias16).max()}"
            img[o : o + 64] = bias16.astype("<i4").view(np.uint8)
            img[o + 64 : o + 128] = np.tile(A[ch], 2).astype("<i4").view(np.uint8)
            img[o + 128 : o + 192] = np.tile(-A[ch], 2).astype("<i4").view(np.uint8)
            for q_, limb in enumerate([M2, M1, M0]):
                v = np.zeros(32, dtype="<u2")
                v[:16] = np.tile(limb[ch], 2)
                img[o + 64 * (q_ + 3) : o + 64 * (q_ + 4)] = v.view(np.uint8)
        if poly is not None:   # [xopt] engine v9: activation parameters (silu_poly.fit) instead of the SiLU table
            pv = np.asarray(poly, dtype=np.int64)
            assert len(pv) <= 32 and 0 <= pv[4] < 65536 and np.abs(np.delete(pv, 4)).max() < 32768
            img[1600 : 1600 + 4 * len(pv)] = pv.astype("<i4").view(np.uint8)
        else:
            img[1600 : 1600 + 1024] = lut32.astype("<u4").view(np.uint8)
        img[2624 : 2640] = np.array([mode, qmin, qmax, q6], dtype="<i4").view(np.uint8)
        if mask is not None:   # [xopt] row mask: enable, Wp, Wv, x0, rows, 256 mod Wp, 64 mod Wp, tiles [, step]
            assert len(mask) in (8, 9)
            img[2640 : 2672] = np.array(mask[:8], dtype="<i4").view(np.uint8)
            # engine v8: IS[i] = (i * step) mod Wp for the 64 rows of a core (step = pixels per tile row)
            step = mask[8] if len(mask) > 8 else 1
            assert 1 <= mask[1] < 16384 and 1 <= step < 16384
            img[3392 : 3520] = ((np.arange(64, dtype=np.int64) * step) % mask[1]).astype("<i2").view(np.uint8)
        if res is not None:    # [xopt] fused ADD: (m_a, s_a) of the streamed operand, (m_b, s_b) of this tile, qmin, qmax
            m_a, s_a, m_b, s_b, r_lo, r_hi = (int(v) for v in res)
            assert 0 <= m_a < (1 << 31) and 0 <= m_b < (1 << 31) and 0 <= s_a < 48 and 0 <= s_b < 48
            img[2672 : 2684] = np.array([1, s_a, s_b], dtype="<i4").view(np.uint8)
            limbs = [m_a >> 16, m_a & 0xFFFF, m_b >> 16, m_b & 0xFFFF]
            for half in range(2):          # limb in the elements 0..15 (lower lanes) / 16..31 (upper lanes)
                for q_, limb in enumerate(limbs):
                    v = np.zeros(32, dtype="<u2")
                    v[16 * half : 16 * half + 16] = limb
                    o = 2816 + 64 * (4 * half + q_)
                    img[o : o + 64] = v.view(np.uint8)
            img[3328 : 3336] = np.array([r_lo, r_hi], dtype="<i4").view(np.uint8)
        img[2688 : 2752] = np.full(32, 256, dtype="<i2").view(np.uint8)
        img[2752 : 2816] = np.full(32, 0x00FF, dtype="<u2").view(np.uint8)
        prm[:, sl] = img.view(np.int8).reshape(4, 32, 4, 8).transpose(1, 2, 0, 3).reshape(128, 32)
    return prm


def _check_no_magic_collision(W_kn: np.ndarray) -> None:
    """Assert no real 128x32 weight tile starts with the 8-byte 'XDNAAIE2' magic."""
    k_chunks = W_kn.shape[0] // 128
    # Core L1 layout puts [j=0, i=0, s=0..3, t=0..7] -> first 8 bytes are row 0, cols 0..7 of each 32-col slice
    head = W_kn.reshape(k_chunks, 128, 4, 32)[:, 0, :, 0:8].reshape(-1, 8).view(np.uint8)
    assert not (head == XDNA_MAGIC_BYTES).all(axis=1).any(), "Weight tile collided with XDNAAIE2 magic!"


class _DynKTemplate:
    def __init__(self, inst_path: str):
        self.hdr, self.tpl = T.parse(T.load_words(inst_path))
        self.tpl_bd: Dict[Tuple[int, int], T.Bd] = {}
        self.tpl_arg: Dict[Tuple[int, int], int] = {}
        for o in self.tpl:
            if o.kind == T.OP_BLOCKWRITE:
                key = (T.col_of(o.reg), (T.local(o.reg) - T.SHIM_BD_BASE) // T.SHIM_BD_STRIDE)
                self.tpl_bd[key] = T.Bd.decode(o.words)
            elif o.kind == T.OP_DDR_PATCH:
                key = (T.col_of(o.reg), (T.local(o.reg) - T.SHIM_BD_BASE) // T.SHIM_BD_STRIDE)
                self.tpl_arg[key] = o.arg_idx
        used_ids = {k[1] for k in self.tpl_bd}
        self.free_ids = [b for b in range(T.SHIM_NUM_BDS) if b not in used_ids]
        assert len(self.free_ids) >= 2

    def tile_ops_dma_3x3(
        self,
        j0: int,
        wp: int,
        c_pad_dma: int,
        chunks_per_kh: int,
        d2_step_words: int,
        off_b: int,
        off_c: int,
        n_rep: int = 1,
        a_iter_words: int = 0,
        c_iter_words: int = 0,
    ) -> Tuple[List[bytes], int]:
        """3 chained ShimDMA BDs per column performing virtual 3x3 im2col directly from padded [H+2, W+2, c_pad_dma].

        n_rep > 1: the BDs are programmed ONCE for n_rep consecutive M-tiles; BD iteration advances the A and C
        addresses by one tile per execution and the task queues repeat the BD (chain) n_rep times."""
        assert 1 <= n_rep <= 64 and a_iter_words <= (1 << 20) and c_iter_words <= (1 << 20)
        px_bytes = c_pad_dma * 2
        px_words = px_bytes // 4
        nch_total = 3 * chunks_per_kh + 1
        out: List[bytes] = []
        nops = 0
        for o in self.tpl:
            col = T.col_of(o.reg) if o.kind in (T.OP_BLOCKWRITE, T.OP_DDR_PATCH, T.OP_WRITE32) else 0
            if o.kind == T.OP_BLOCKWRITE:
                bdid = (T.local(o.reg) - T.SHIM_BD_BASE) // T.SHIM_BD_STRIDE
                arg = self.tpl_arg[(col, bdid)]
                if arg == 0:
                    chain = [bdid] + self.free_ids[:2]
                    for kh in range(3):
                        bd = T.Bd.decode(o.words)
                        nch = chunks_per_kh + (ENGINE["param_a"] if kh == 2 else 0)
                        bd.length = nch * 64 * 64          # nch chunks x 64 rows x 64 words (128 int16)
                        bd.d0_wrap = 64
                        bd.d1_wrap = 64
                        bd.d1_step = px_words              # next flat pixel
                        bd.d2_step = d2_step_words         # next K-chunk
                        bd.next_bd = chain[kh + 1] if kh < 2 else None
                        bd.tlast_suppress = (kh < 2)
                        if n_rep > 1:
                            bd.iter_wrap, bd.iter_step = n_rep, a_iter_words
                        off = (j0 + col * 64 + kh * wp) * px_bytes
                        out.append(T.mk_bd(col, chain[kh], bd, 0, off))
                        nops += 2
                    continue
                elif arg == 1:
                    bd = T.Bd.decode(o.words)
                    bd.length = nch_total * 1024           # nch_total chunks x 128 x 32 / 4 words
                    out.append(T.mk_blockwrite(o.reg, bd.encode()))
                    nops += 1
                    continue
                if n_rep > 1:                              # C: next tile -> next output slot
                    bd = T.Bd.decode(o.words)
                    bd.iter_wrap, bd.iter_step = n_rep, c_iter_words
                    out.append(T.mk_blockwrite(o.reg, bd.encode())); nops += 1
                    continue
                out.append(o.raw); nops += 1
            elif o.kind == T.OP_DDR_PATCH:
                if o.arg_idx == 0:
                    continue
                elif o.arg_idx == 1:
                    out.append(T.mk_ddr_patch(o.reg, 1, o.arg_plus + off_b)); nops += 1
                elif o.arg_idx == 2:
                    out.append(T.mk_ddr_patch(o.reg, 2, o.arg_plus + off_c)); nops += 1
            elif n_rep > 1 and o.kind == T.OP_WRITE32 and T.local(o.reg) in T.QUEUE_REGS:
                out.append(T.mk_write32(o.reg, (o.value & ~(0xFF << 16)) | ((n_rep - 1) << 16))); nops += 1
            else:
                out.append(o.raw); nops += 1
        return out, nops

    def tile_ops_fullk_gemm(
        self,
        k_chunks: int,
        row_stride_bytes: int,
        off_a: int,
        off_b: int,
        off_c: int,
        n_rep: int = 1,
        a_iter_words: int = 0,
        c_iter_words: int = 0,
    ) -> Tuple[List[bytes], int]:
        """Single ShimDMA A BD reading full-K (k_chunks*128 + 1 dummy param chunk) for 256 rows.
        n_rep > 1: programmed once for n_rep consecutive M-tiles (see tile_ops_dma_3x3)."""
        assert 1 <= n_rep <= 64 and a_iter_words <= (1 << 20) and c_iter_words <= (1 << 20)
        nch = k_chunks + 1
        row_stride_words = row_stride_bytes // 4
        out: List[bytes] = []
        nops = 0
        for o in self.tpl:
            col = T.col_of(o.reg) if o.kind in (T.OP_BLOCKWRITE, T.OP_DDR_PATCH, T.OP_WRITE32) else 0
            if o.kind == T.OP_BLOCKWRITE:
                bdid = (T.local(o.reg) - T.SHIM_BD_BASE) // T.SHIM_BD_STRIDE
                arg = self.tpl_arg[(col, bdid)]
                bd = T.Bd.decode(o.words)
                if arg == 0:
                    bd.length = (k_chunks + ENGINE["param_a"]) * 64 * 64
                    bd.d0_wrap = 64
                    bd.d1_wrap = 64
                    bd.d1_step = row_stride_words
                    bd.d2_step = 64
                    if n_rep > 1:
                        bd.iter_wrap, bd.iter_step = n_rep, a_iter_words
                    out.append(T.mk_blockwrite(o.reg, bd.encode())); nops += 1
                elif arg == 1:
                    bd.length = nch * 1024
                    out.append(T.mk_blockwrite(o.reg, bd.encode())); nops += 1
                elif n_rep > 1:
                    bd.iter_wrap, bd.iter_step = n_rep, c_iter_words
                    out.append(T.mk_blockwrite(o.reg, bd.encode())); nops += 1
                else:
                    out.append(o.raw); nops += 1
            elif o.kind == T.OP_DDR_PATCH:
                if o.arg_idx == 0:
                    out.append(T.mk_ddr_patch(o.reg, 0, off_a + col * 64 * row_stride_bytes)); nops += 1
                elif o.arg_idx == 1:
                    out.append(T.mk_ddr_patch(o.reg, 1, o.arg_plus + off_b)); nops += 1
                elif o.arg_idx == 2:
                    out.append(T.mk_ddr_patch(o.reg, 2, o.arg_plus + off_c)); nops += 1
            elif n_rep > 1 and o.kind == T.OP_WRITE32 and T.local(o.reg) in T.QUEUE_REGS:
                out.append(T.mk_write32(o.reg, (o.value & ~(0xFF << 16)) | ((n_rep - 1) << 16))); nops += 1
            else:
                out.append(o.raw); nops += 1
        return out, nops


def compile_to_xdnapkg(
    graph: XdnaGraph,
    weights: Dict[str, np.ndarray],
    out_pkg_dir: str,
    plan: Optional[ExecutionPlan] = None,
    fused_onchip: bool = True,
    forced_tile: Optional[str] = None,
    max_tiles_per_chunk: int = 64,
    max_txn_bytes: int = 192 * 1024,
    sync_hw_mult_to_weights: bool = False,
    bd_repeat: bool = True,
) -> str:
    """
    Emit a Phase 4.2+ Dynamic-K 1-PDI Whole-Graph package (.xdnapkg):
      - Single persistent PDI (xdnac/pdi_lib/<engine>.pdi), ZERO core L1 BLOCKWRITEs.
      - Exact scalar-LUT + 32-lane vector-interp SiLU + exact 3-limb 48-bit Horner requant.
      - Virtual ShimDMA im2col for 3x3 s=1 p=1 (C=32, C=64, C>=96) and 1x1 s=1 p=0 (C%128==0).
      - Full layer K in ONE tile invocation with in-band parameter chunk in weights.bin.
    """
    if graph.precision != "w8a16":
        raise ValueError(f"Phase 4 codegen targets w8a16 (got '{graph.precision}')")

    os.makedirs(out_pkg_dir, exist_ok=True)
    if plan is None:
        plan = plan_graph(graph, precision="w8a16", hw=DEFAULT_NPU1_SPEC)

    M_t, K_chunk, N_t = 256, 128, 128
    pdi_src = os.path.join(PDI_LIB_DIR, f"{ENGINE['name']}.pdi")
    inst_src = os.path.join(PDI_LIB_DIR, f"{ENGINE['name']}.npu_inst.txt")
    shutil.copy2(pdi_src, os.path.join(out_pkg_dir, "model.pdi"))
    tmpl = _DynKTemplate(inst_src)

    node_by_id = {n.id: n for n in graph.nodes}
    ordered_nodes: List[OpNode] = []
    for sop in plan.super_ops:
        for oid in sop.op_ids:
            ordered_nodes.append(node_by_id[oid])

    tensor_names = list(graph.tensors.keys())
    tensor_id_map = {name: idx for idx, name in enumerate(tensor_names)}

    # Op-level liveness -> 2D interval-packed int16 NHWC activation arena
    birth: Dict[str, int] = {t: -1 for t in graph.inputs}
    death: Dict[str, int] = {t: -1 for t in graph.inputs}
    for step, n in enumerate(ordered_nodes):
        for i in n.inputs:
            death[i] = max(death.get(i, step), step)
        for o in n.outputs:
            birth[o] = step
            death[o] = max(death.get(o, step), step)
    for o in graph.outputs:
        death[o] = len(ordered_nodes)

    arena_items = []
    for name in tensor_names:
        if name not in birth:
            continue
        sh = graph.tensors[name].shape_nhwc
        nbytes = align_up(int(math.prod(sh)) * 2, 64)
        arena_items.append((name, birth[name], death[name], nbytes))
    arena_items.sort(key=lambda x: (-x[3], -(x[2] - x[1]), x[1]))
    placed: List[Tuple[int, int, int, int]] = []
    arena_offsets: Dict[str, int] = {}
    arena_total_bytes = 0
    for name, b, d, sz in arena_items:
        busy = [(off, off + psz) for (pb, pd, off, psz) in placed if not (pd < b or pb > d)]
        busy.sort()
        cand = 0
        for lo, hi in busy:
            if cand + sz <= lo:
                break
            cand = max(cand, align_up(hi, 64))
        placed.append((b, d, cand, sz))
        arena_offsets[name] = cand
        arena_total_bytes = max(arena_total_bytes, cand + sz)

    tensors_meta = [
        {
            "id": tensor_id_map[name],
            "name": name,
            "shape": list(graph.tensors[name].shape_nhwc),
            "scale": float(graph.tensors[name].quant.scale),
            "qmin": int(graph.tensors[name].quant.qmin),
            "qmax": int(graph.tensors[name].quant.qmax),
            "arena_offset": int(arena_offsets.get(name, 0)),
        }
        for name in tensor_names
    ]

    wt_blob = bytearray()
    txn_blob = bytearray()

    tile_c_bytes = M_t * N_t * 2  # final int16 output tile = 64 KB
    max_a_bo_bytes = 256 * 1024
    max_c_slots = 1
    total_npu_tiles = 0
    total_ert_chunks = 0
    dma_im2col_layers = 0
    dma_1x1_layers = 0

    ops_meta: List[Dict[str, Any]] = []
    # Map activation string -> trunci.cc mode: 0=SILU_LUT, 1=NONE, 2=RELU, 3=RELU6
    ACT_TO_MODE = {"SILU_LUT": 0, "NONE": 1, "RELU": 2, "RELU6": 3}

    for n in ordered_nodes:
        out_name = n.outputs[0]
        out_ts = graph.tensors[out_name]

        if n.op_type == "CONV2D_NHWC":
            in_name = n.inputs[0]
            in_ts = graph.tensors[in_name]
            _, ih, iw, ci = in_ts.shape_nhwc
            _, oh, ow, co = out_ts.shape_nhwc
            kh, kw = [int(v) for v in n.attrs["kernel_shape"]]
            sh, sw = [int(v) for v in n.attrs["strides"]]
            pt, pl, pb, pr = [int(v) for v in n.attrs["pads"]]
            gr = int(n.attrs["groups"])
            ci_g = ci // gr
            co_g = co // gr
            M = oh * ow
            n_tiles = math.ceil(co_g / N_t)

            W_q = weights[n.weight_q_key]  # int8 [Co, kH, kW, Ci/g]
            bias_arr = weights[n.quant.bias_q_key].astype(np.int64)
            mult_arr = weights[n.quant.mult_key].astype(np.int64)
            shift_arr = weights[n.quant.shift_key].astype(np.int64)
            act_str = n.attrs.get("activation", "NONE")
            epi_mode = ACT_TO_MODE.get(act_str, 1)
            lut_arr = weights[n.quant.act_lut_key].astype(np.int16) if epi_mode == 0 else None
            qmin_v, qmax_v = int(out_ts.quant.qmin), int(out_ts.quant.qmax)
            q6_v = min(qmax_v, int(round(6.0 / max(out_ts.quant.scale, 1e-12)))) if epi_mode == 3 else 0

            # Decide input mode:
            # 1) DMA virtual im2col for 3x3 s=1 p=1 groups=1 with C=32, C=64, or C>=96!
            is_3x3_s1_p1 = (kh == 3 and kw == 3 and sh == 1 and sw == 1 and pt == 1 and pl == 1 and pb == 1 and pr == 1 and gr == 1)
            is_1x1_direct = (kh == 1 and kw == 1 and sh == 1 and sw == 1 and pt == 0 and pl == 0 and pb == 0 and pr == 0 and gr == 1 and ci % 128 == 0)

            if is_3x3_s1_p1 and (ci == 32 or ci == 64 or ci >= 96):
                input_mode = INPUT_MODE_DMA_3X3
                dma_im2col_layers += 1
                wp = iw + 2
                mp = ih * wp
                if ci == 32:
                    c_pad_dma = 32
                    chunks_per_kh = 1
                    d2_step_words = 16
                    k_chunks = 3
                elif ci == 64:
                    c_pad_dma = 64
                    chunks_per_kh = 2
                    d2_step_words = 32
                    k_chunks = 6
                else:
                    c_pad_dma = align_up(ci, 128)
                    cp = c_pad_dma // 128
                    chunks_per_kh = 3 * cp
                    d2_step_words = 64
                    k_chunks = 9 * cp

                # Pack padded BO size: (H+2)*(W+2) + M_t + 64 pixels slack (for tail + dummy param chunk)
                p_pixels = (ih + 2) * wp + M_t + 64
                a_bo_bytes = align_up(p_pixels * c_pad_dma * 2, 64)
                max_a_bo_bytes = max(max_a_bo_bytes, a_bo_bytes)

                # Pack full-K weights + in-band param chunk per n_tile!
                wt_nt_offs: List[int] = []
                for nt_i in range(n_tiles):
                    n0 = nt_i * N_t
                    n_val = min(N_t, co - n0)
                    W_sub = W_q[n0 : n0 + n_val]  # [n_val, 3, 3, ci]
                    W_kn = np.zeros((k_chunks * 128, N_t), dtype=np.int8)
                    if ci == 32:
                        for kh_i in range(3):
                            for kw_i in range(3):
                                W_kn[kh_i * 128 + kw_i * 32 : kh_i * 128 + (kw_i + 1) * 32, :n_val] = W_sub[:, kh_i, kw_i, :].T
                    elif ci == 64:
                        for kh_i in range(3):
                            # chunk 2*kh+0: [kw=0, kw=1]; chunk 2*kh+1: [zeros, kw=2]
                            base0 = (2 * kh_i) * 128
                            base1 = (2 * kh_i + 1) * 128
                            W_kn[base0 : base0 + 64, :n_val] = W_sub[:, kh_i, 0, :].T
                            W_kn[base0 + 64 : base0 + 128, :n_val] = W_sub[:, kh_i, 1, :].T
                            W_kn[base1 + 64 : base1 + 128, :n_val] = W_sub[:, kh_i, 2, :].T
                    else:
                        cp = c_pad_dma // 128
                        for kh_i in range(3):
                            for kw_i in range(3):
                                base = (kh_i * 3 * cp + kw_i * cp) * 128
                                W_kn[base : base + ci, :n_val] = W_sub[:, kh_i, kw_i, :].T

                    _check_no_magic_collision(W_kn)
                    bq_p = np.zeros(N_t, dtype=np.int64); bq_p[:n_val] = bias_arr[n0 : n0 + n_val]
                    mu_p = np.zeros(N_t, dtype=np.int64); mu_p[:n_val] = mult_arr[n0 : n0 + n_val]
                    sh_p = np.ones(N_t, dtype=np.int64);  sh_p[:n_val] = shift_arr[n0 : n0 + n_val]
                    prm = pack_inband_param_chunk_128(bq_p, mu_p, sh_p, lut_arr, epi_mode, qmin_v, qmax_v, q6_v)
                    B_full = np.ascontiguousarray(np.concatenate([W_kn, prm], axis=0))
                    pad = (64 - (len(wt_blob) % 64)) % 64
                    if pad: wt_blob.extend(b"\x00" * pad)
                    wt_nt_offs.append(len(wt_blob))
                    wt_blob.extend(B_full.tobytes())

                # Tile flat output starts j0 over [0, Mp) (strictly disjoint for parallel unpack)
                starts = list(range(0, mp, M_t))

                # Build chunked TXNs (up to max_tiles_per_chunk & max_txn_bytes; A is synced ONCE per layer!)
                chunks_meta = []
                cur_ops: List[bytes] = []
                cur_nops = 0
                cur_bytes = 16
                cur_units: List[List[int]] = []  # [g_idx=0, j0, nt_i, c_slot]

                def flush_3x3():
                    nonlocal cur_nops, cur_bytes, total_npu_tiles, total_ert_chunks, max_c_slots
                    if not cur_units:
                        return
                    tb = T.assemble(tmpl.hdr, cur_ops, cur_nops)
                    toff = len(txn_blob)
                    txn_blob.extend(tb)
                    chunks_meta.append({
                        "txn_offset": toff,
                        "txn_words": len(tb) // 4,
                        "num_c_slots": len(cur_units),
                        "units": list(cur_units),
                    })
                    max_c_slots = max(max_c_slots, len(cur_units))
                    total_npu_tiles += len(cur_units)
                    total_ert_chunks += 1
                    cur_ops.clear(); cur_nops = 0; cur_bytes = 16; cur_units.clear()

                for nt_i in range(n_tiles):
                    t_i = 0
                    while t_i < len(starts):
                        if len(cur_units) >= max_tiles_per_chunk:
                            flush_3x3()
                        n_rep = min(len(starts) - t_i, max_tiles_per_chunk - len(cur_units), 64) if bd_repeat else 1
                        c_slot = len(cur_units)
                        t_ops, t_nops = tmpl.tile_ops_dma_3x3(
                            starts[t_i], wp, c_pad_dma, chunks_per_kh, d2_step_words, wt_nt_offs[nt_i],
                            c_slot * tile_c_bytes,
                            n_rep=n_rep, a_iter_words=M_t * c_pad_dma * 2 // 4, c_iter_words=tile_c_bytes // 4,
                        )
                        t_sz = sum(len(x) for x in t_ops)
                        if cur_units and cur_bytes + t_sz > max_txn_bytes:
                            flush_3x3()
                            continue
                        cur_ops.extend(t_ops); cur_nops += t_nops; cur_bytes += t_sz
                        for k in range(n_rep):
                            cur_units.append([0, starts[t_i + k], nt_i, c_slot + k])
                        t_i += n_rep
                flush_3x3()

                ops_meta.append({
                    "id": n.id, "name": n.name, "op_type": "CONV2D_NHWC",
                    "input_mode": input_mode,
                    "ih": ih, "iw": iw, "ci": ci, "oh": oh, "ow": ow, "co": co,
                    "kh": kh, "kw": kw, "sh": sh, "sw": sw, "pt": pt, "pl": pl, "pb": pb, "pr": pr,
                    "groups": gr, "in_id": tensor_id_map[in_name], "out_id": tensor_id_map[out_name],
                    "c_pad_dma": c_pad_dma, "k_chunks": k_chunks, "a_bo_bytes": a_bo_bytes,
                    "chunks": chunks_meta,
                })

            elif is_1x1_direct:
                input_mode = INPUT_MODE_DMA_1X1
                dma_1x1_layers += 1
                k_chunks = ci // 128
                m_tiles = math.ceil(M / M_t)
                # Direct unpadded [M_pad + 64, ci] BO (slack for last tile + dummy param chunk)
                a_bo_bytes = align_up((m_tiles * M_t * ci + M_t * 128) * 2, 64)
                max_a_bo_bytes = max(max_a_bo_bytes, a_bo_bytes)

                wt_nt_offs = []
                for nt_i in range(n_tiles):
                    n0 = nt_i * N_t
                    n_val = min(N_t, co - n0)
                    W_kn = np.zeros((k_chunks * 128, N_t), dtype=np.int8)
                    W_kn[:ci, :n_val] = W_q[n0 : n0 + n_val].reshape(n_val, ci).T
                    _check_no_magic_collision(W_kn)
                    bq_p = np.zeros(N_t, dtype=np.int64); bq_p[:n_val] = bias_arr[n0 : n0 + n_val]
                    mu_p = np.zeros(N_t, dtype=np.int64); mu_p[:n_val] = mult_arr[n0 : n0 + n_val]
                    sh_p = np.ones(N_t, dtype=np.int64);  sh_p[:n_val] = shift_arr[n0 : n0 + n_val]
                    prm = pack_inband_param_chunk_128(bq_p, mu_p, sh_p, lut_arr, epi_mode, qmin_v, qmax_v, q6_v)
                    B_full = np.ascontiguousarray(np.concatenate([W_kn, prm], axis=0))
                    pad = (64 - (len(wt_blob) % 64)) % 64
                    if pad: wt_blob.extend(b"\x00" * pad)
                    wt_nt_offs.append(len(wt_blob))
                    wt_blob.extend(B_full.tobytes())

                chunks_meta = []
                cur_ops, cur_nops, cur_bytes, cur_units = [], 0, 16, []
                row_stride_b = ci * 2

                def flush_1x1():
                    nonlocal cur_nops, cur_bytes, total_npu_tiles, total_ert_chunks, max_c_slots
                    if not cur_units:
                        return
                    tb = T.assemble(tmpl.hdr, cur_ops, cur_nops)
                    toff = len(txn_blob)
                    txn_blob.extend(tb)
                    chunks_meta.append({
                        "txn_offset": toff, "txn_words": len(tb) // 4,
                        "num_c_slots": len(cur_units), "units": list(cur_units),
                    })
                    max_c_slots = max(max_c_slots, len(cur_units))
                    total_npu_tiles += len(cur_units)
                    total_ert_chunks += 1
                    cur_ops.clear(); cur_nops = 0; cur_bytes = 16; cur_units.clear()

                for nt_i in range(n_tiles):
                    mt_i = 0
                    while mt_i < m_tiles:
                        if len(cur_units) >= max_tiles_per_chunk:
                            flush_1x1()
                        n_rep = min(m_tiles - mt_i, max_tiles_per_chunk - len(cur_units), 64) if bd_repeat else 1
                        c_slot = len(cur_units)
                        off_a = mt_i * M_t * row_stride_b
                        t_ops, t_nops = tmpl.tile_ops_fullk_gemm(
                            k_chunks, row_stride_b, off_a, wt_nt_offs[nt_i], c_slot * tile_c_bytes,
                            n_rep=n_rep, a_iter_words=M_t * row_stride_b // 4, c_iter_words=tile_c_bytes // 4,
                        )
                        t_sz = sum(len(x) for x in t_ops)
                        if cur_units and cur_bytes + t_sz > max_txn_bytes:
                            flush_1x1()
                            continue
                        cur_ops.extend(t_ops); cur_nops += t_nops; cur_bytes += t_sz
                        for k in range(n_rep):
                            cur_units.append([0, (mt_i + k) * M_t, nt_i, c_slot + k])
                        mt_i += n_rep
                flush_1x1()

                ops_meta.append({
                    "id": n.id, "name": n.name, "op_type": "CONV2D_NHWC",
                    "input_mode": input_mode,
                    "ih": ih, "iw": iw, "ci": ci, "oh": oh, "ow": ow, "co": co,
                    "kh": kh, "kw": kw, "sh": sh, "sw": sw, "pt": pt, "pl": pl, "pb": pb, "pr": pr,
                    "groups": gr, "in_id": tensor_id_map[in_name], "out_id": tensor_id_map[out_name],
                    "c_pad_dma": ci, "k_chunks": k_chunks, "a_bo_bytes": a_bo_bytes,
                    "chunks": chunks_meta,
                })

            else:
                # General full-K packed mode (still 1 single tile for full K + in-band params + exact SiLU!)
                input_mode = INPUT_MODE_PACKED_FULLK
                K = ci_g * kh * kw
                k_chunks = max(1, math.ceil(K / 128))
                K_pad = k_chunks * 128
                m_tiles = math.ceil(M / M_t)
                row_stride_b = K_pad * 2
                tile_a_fullk_bytes = M_t * row_stride_b
                # Pack [gr * m_tiles, M_t, K_pad] + 1-chunk slack at end
                a_bo_bytes = align_up(gr * m_tiles * tile_a_fullk_bytes + M_t * 128 * 2, 64)
                max_a_bo_bytes = max(max_a_bo_bytes, a_bo_bytes)

                wt_gnt_offs: Dict[Tuple[int, int], int] = {}
                for g_idx in range(gr):
                    go0 = g_idx * co_g
                    for nt_i in range(n_tiles):
                        n0 = nt_i * N_t
                        n_val = min(N_t, co_g - n0)
                        W_kn = np.zeros((K_pad, N_t), dtype=np.int8)
                        W_kn[:K, :n_val] = W_q[go0 + n0 : go0 + n0 + n_val].reshape(n_val, K).T
                        _check_no_magic_collision(W_kn)
                        bq_p = np.zeros(N_t, dtype=np.int64); bq_p[:n_val] = bias_arr[go0 + n0 : go0 + n0 + n_val]
                        mu_p = np.zeros(N_t, dtype=np.int64); mu_p[:n_val] = mult_arr[go0 + n0 : go0 + n0 + n_val]
                        sh_p = np.ones(N_t, dtype=np.int64);  sh_p[:n_val] = shift_arr[go0 + n0 : go0 + n0 + n_val]
                        prm = pack_inband_param_chunk_128(bq_p, mu_p, sh_p, lut_arr, epi_mode, qmin_v, qmax_v, q6_v)
                        B_full = np.ascontiguousarray(np.concatenate([W_kn, prm], axis=0))
                        pad = (64 - (len(wt_blob) % 64)) % 64
                        if pad: wt_blob.extend(b"\x00" * pad)
                        wt_gnt_offs[(g_idx, nt_i)] = len(wt_blob)
                        wt_blob.extend(B_full.tobytes())

                chunks_meta = []
                cur_ops, cur_nops, cur_bytes, cur_units = [], 0, 16, []

                def flush_pk():
                    nonlocal cur_nops, cur_bytes, total_npu_tiles, total_ert_chunks, max_c_slots
                    if not cur_units:
                        return
                    tb = T.assemble(tmpl.hdr, cur_ops, cur_nops)
                    toff = len(txn_blob)
                    txn_blob.extend(tb)
                    chunks_meta.append({
                        "txn_offset": toff, "txn_words": len(tb) // 4,
                        "num_c_slots": len(cur_units), "units": list(cur_units),
                    })
                    max_c_slots = max(max_c_slots, len(cur_units))
                    total_npu_tiles += len(cur_units)
                    total_ert_chunks += 1
                    cur_ops.clear(); cur_nops = 0; cur_bytes = 16; cur_units.clear()

                for g_idx in range(gr):
                    for nt_i in range(n_tiles):
                        mt_i = 0
                        while mt_i < m_tiles:
                            if len(cur_units) >= max_tiles_per_chunk:
                                flush_pk()
                            n_rep = min(m_tiles - mt_i, max_tiles_per_chunk - len(cur_units), 64) if bd_repeat else 1
                            c_slot = len(cur_units)
                            off_a = (g_idx * m_tiles + mt_i) * tile_a_fullk_bytes
                            t_ops, t_nops = tmpl.tile_ops_fullk_gemm(
                                k_chunks, row_stride_b, off_a, wt_gnt_offs[(g_idx, nt_i)], c_slot * tile_c_bytes,
                                n_rep=n_rep, a_iter_words=tile_a_fullk_bytes // 4, c_iter_words=tile_c_bytes // 4,
                            )
                            t_sz = sum(len(x) for x in t_ops)
                            if cur_units and cur_bytes + t_sz > max_txn_bytes:
                                flush_pk()
                                continue
                            cur_ops.extend(t_ops); cur_nops += t_nops; cur_bytes += t_sz
                            for k in range(n_rep):
                                cur_units.append([g_idx, (mt_i + k) * M_t, nt_i, c_slot + k])
                            mt_i += n_rep
                flush_pk()

                ops_meta.append({
                    "id": n.id, "name": n.name, "op_type": "CONV2D_NHWC",
                    "input_mode": input_mode,
                    "ih": ih, "iw": iw, "ci": ci, "oh": oh, "ow": ow, "co": co,
                    "kh": kh, "kw": kw, "sh": sh, "sw": sw, "pt": pt, "pl": pl, "pb": pb, "pr": pr,
                    "groups": gr, "in_id": tensor_id_map[in_name], "out_id": tensor_id_map[out_name],
                    "c_pad_dma": K_pad, "k_chunks": k_chunks, "a_bo_bytes": a_bo_bytes,
                    "chunks": chunks_meta,
                })

        elif n.op_type == "ADD":
            m = weights[n.quant.mult_key].astype(np.int32)
            sh = weights[n.quant.shift_key].astype(np.int32)
            ops_meta.append({
                "id": n.id, "name": n.name, "op_type": "ADD",
                "in_ids": [tensor_id_map[i] for i in n.inputs], "out_id": tensor_id_map[out_name],
                "m0": int(m[0]), "s0": int(sh[0]), "m1": int(m[1]), "s1": int(sh[1]),
                "qmin": int(out_ts.quant.qmin), "qmax": int(out_ts.quant.qmax),
            })
        elif n.op_type == "CONCAT":
            m = weights[n.quant.mult_key].astype(np.int32)
            sh = weights[n.quant.shift_key].astype(np.int32)
            same_scale = [abs(graph.tensors[i].quant.scale - out_ts.quant.scale) < 1e-12 for i in n.inputs]
            ops_meta.append({
                "id": n.id, "name": n.name, "op_type": "CONCAT",
                "in_ids": [tensor_id_map[i] for i in n.inputs], "out_id": tensor_id_map[out_name],
                "axis": int(n.attrs["axis"]),
                "mults": [int(v) for v in m], "shifts": [int(v) for v in sh], "same_scale": same_scale,
                "qmin": int(out_ts.quant.qmin), "qmax": int(out_ts.quant.qmax),
            })
        elif n.op_type == "SLICE":
            ops_meta.append({
                "id": n.id, "name": n.name, "op_type": "SLICE",
                "in_id": tensor_id_map[n.inputs[0]], "out_id": tensor_id_map[out_name],
                "starts": [int(v) for v in n.attrs["starts"]], "ends": [int(v) for v in n.attrs["ends"]],
                "axes": [int(v) for v in n.attrs["axes"]], "steps": [int(v) for v in n.attrs["steps"]],
            })
        elif n.op_type in ("MAXPOOL", "AVGPOOL"):
            m0, s0 = (int(weights[n.quant.mult_key][0]), int(weights[n.quant.shift_key][0])) if n.op_type == "AVGPOOL" else (1, 0)
            ops_meta.append({
                "id": n.id, "name": n.name, "op_type": n.op_type,
                "in_id": tensor_id_map[n.inputs[0]], "out_id": tensor_id_map[out_name],
                "kh": int(n.attrs["kernel_shape"][0]), "kw": int(n.attrs["kernel_shape"][1]),
                "sh": int(n.attrs["strides"][0]), "sw": int(n.attrs["strides"][1]),
                "pt": int(n.attrs["pads"][0]), "pl": int(n.attrs["pads"][1]),
                "pb": int(n.attrs["pads"][2]), "pr": int(n.attrs["pads"][3]),
                "mult": m0, "shift": s0, "qmin": int(out_ts.quant.qmin), "qmax": int(out_ts.quant.qmax),
            })
        elif n.op_type == "UPSAMPLE_NEAREST":
            ops_meta.append({
                "id": n.id, "name": n.name, "op_type": "UPSAMPLE_NEAREST",
                "in_id": tensor_id_map[n.inputs[0]], "out_id": tensor_id_map[out_name],
                "scale_h": int(n.attrs["scale_h"]), "scale_w": int(n.attrs["scale_w"]),
            })
        else:
            raise NotImplementedError(n.op_type)

    with open(os.path.join(out_pkg_dir, "weights.bin"), "wb") as f:
        f.write(wt_blob)
    with open(os.path.join(out_pkg_dir, "params.bin"), "wb") as f:
        f.write(b"\x00" * 64)
    with open(os.path.join(out_pkg_dir, "txns.bin"), "wb") as f:
        f.write(txn_blob)

    tail_rel = None
    if graph.cpu_tail_onnx_path and os.path.exists(graph.cpu_tail_onnx_path):
        tail_rel = "cpu_tail.onnx"
        shutil.copy2(graph.cpu_tail_onnx_path, os.path.join(out_pkg_dir, tail_rel))

    program = {
        "model_name": graph.model_name,
        "precision": "w8a16",
        "dynk_inband": True,
        "tile_name": ENGINE["name"],
        "tile_m": M_t, "tile_k": K_chunk, "tile_n": N_t,
        "max_a_bo_bytes": max_a_bo_bytes,
        "max_c_slots": max_c_slots,
        "arena_bytes": arena_total_bytes,
        "weights_bytes": len(wt_blob),
        "txns_bytes": len(txn_blob),
        "total_npu_tiles": total_npu_tiles,
        "total_ert_chunks": total_ert_chunks,
        "dma_im2col_layers": dma_im2col_layers,
        "dma_1x1_layers": dma_1x1_layers,
        "inputs": [tensor_id_map[i] for i in graph.inputs],
        "outputs": [tensor_id_map[o] for o in graph.outputs],
        "tail_input_names": list(graph.tail_input_names),
        "cpu_tail_onnx": tail_rel,
        "tensors": tensors_meta,
        "ops": ops_meta,
    }
    with open(os.path.join(out_pkg_dir, "program.json"), "w") as f:
        json.dump(program, f)
    return out_pkg_dir
