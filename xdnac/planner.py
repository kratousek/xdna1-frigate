# SPDX-License-Identifier: Apache-2.0
"""Phase 3: Whole-Graph SRAM Planner, Line-Buffered Fusion, 3-Level Tiler & Memory Allocator for XDNA1."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

from .hw_spec import DEFAULT_NPU1_SPEC, Npu1HardwareSpec, PrecisionProfile, align_up
from .ir import OpNode, TensorSpec, XdnaGraph


# ---------------------------------------------------------------------------
# Plan Data Structures (Serializable to <model>_<prec>.plan.json for Phase 4)
# ---------------------------------------------------------------------------

@dataclass
class BufferAlloc:
    name: str
    space: str            # "L1" | "L2" | "DDR5_ACT" | "DDR5_WT"
    bank: int             # core/col index (0..3 for L2, 0 for unified DDR5, -1 for broadcast L1)
    offset: int           # exact byte offset
    size: int             # aligned byte size
    start_step: int       # inclusive super-op step (or -1 for static / graph input)
    end_step: int         # inclusive super-op step (or T for graph output / static)


@dataclass
class OpTilePlan:
    op_id: int
    op_name: str
    op_type: str
    inputs: List[str]
    outputs: List[str]
    # Spatial strip dimensions processed per super-op strip iteration
    in_h_strip: int
    in_w: int
    out_h_strip: int
    out_w: int
    c_in: int
    c_out: int
    # 3-level tiling parameters
    dataflow: str         # "WS_L2" (weights resident in L2) | "OS_CHUNKED" | "DMA_VIEW" | "ELEMWISE"
    l1_m: int
    l1_k: int
    l1_n: int
    l2_wt_tile_bytes: int
    l1_buffers: List[BufferAlloc]
    l1_total_bytes: int
    # DMA & Compute cost breakdown for this op (summed over all strips of the frame)
    macs: int
    weight_bytes: int
    ddr_weight_bytes: int
    l2_noc_bytes: int
    compute_ms: float
    ddr_dma_ms: float
    l2_dma_ms: float
    exec_ms: float
    memtile_bds: int
    shimtile_bds: int


@dataclass
class SuperOpPlan:
    step_id: int
    op_ids: List[int]
    op_names: List[str]
    external_inputs: List[str]
    external_outputs: List[str]
    internal_tensors: List[str]       # 100% L2 line-buffered, ZERO DDR5 traffic!
    # Horizontal line-buffered strip parameters
    num_strips: int
    out_h_full: int
    out_h_strip: int
    halo_rows: int
    # Hardware resource footprints per MemTile column
    l2_scratch_per_col: int           # strip line buffers + weight tiles in scratch pool
    l2_scratch_allocs: List[BufferAlloc]
    max_core_l1_bytes: int
    memtile_bds_per_col: int
    shimtile_bds_per_col: int
    # Traffic & latency estimates
    ddr_act_read_bytes: int
    ddr_act_write_bytes: int
    ddr_wt_read_bytes: int
    l2_noc_bytes: int
    saved_ddr_act_bytes: int          # activation bytes kept in L2 vs naive layer-by-layer
    compute_ms: float
    ddr_dma_ms: float
    l2_dma_ms: float
    exec_ms: float
    op_tiles: List[OpTilePlan]


@dataclass
class TensorPlacement:
    name: str
    shape_nhwc: List[int]
    c_pad: int
    full_bytes: int
    storage: str                      # "L2_INTERNAL" | "L2_PERSISTENT" | "DDR5"
    birth_step: int
    death_step: int
    ddr_offset: Optional[int] = None
    l2_col_offsets: Optional[List[int]] = None   # per-col offset when L2_PERSISTENT
    l2_bytes_per_col: int = 0


@dataclass
class ExecutionPlan:
    model_name: str
    target: str
    precision: str
    compile_time_s: float
    num_ops: int
    num_super_ops: int
    num_txn_chunks: int
    txn_chunks: List[List[int]]       # list of super_op step_ids per ERT_START_CU chunk
    placements: Dict[str, TensorPlacement]
    super_ops: List[SuperOpPlan]
    weight_allocs: List[BufferAlloc]
    # Summary metrics
    total_macs: int
    total_weight_bytes: int
    ddr_act_arena_bytes: int
    ddr_wt_bo_bytes: int
    peak_l2_per_col_bytes: int
    peak_l1_per_core_bytes: int
    peak_memtile_bds: int
    peak_shimtile_bds: int
    naive_ddr_act_bytes: int
    planned_ddr_act_bytes: int
    ddr_act_reduction_pct: float
    planned_ddr_wt_bytes: int
    est_compute_ms: float
    est_ddr_dma_ms: float
    est_exec_ms: float
    est_dispatch_ms: float
    est_ctrl_ms: float
    est_total_npu_ms: float

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "ExecutionPlan":
        with open(path, "r") as f:
            d = json.load(f)
        placements = {k: TensorPlacement(**v) for k, v in d["placements"].items()}
        super_ops = []
        for s in d["super_ops"]:
            op_tiles = []
            for ot in s["op_tiles"]:
                ot2 = dict(ot)
                ot2["l1_buffers"] = [BufferAlloc(**b) for b in ot["l1_buffers"]]
                op_tiles.append(OpTilePlan(**ot2))
            s2 = dict(s)
            s2["l2_scratch_allocs"] = [BufferAlloc(**b) for b in s["l2_scratch_allocs"]]
            s2["op_tiles"] = op_tiles
            super_ops.append(SuperOpPlan(**s2))
        weight_allocs = [BufferAlloc(**b) for b in d["weight_allocs"]]
        d2 = dict(d)
        d2["placements"] = placements
        d2["super_ops"] = super_ops
        d2["weight_allocs"] = weight_allocs
        return cls(**d2)


# ---------------------------------------------------------------------------
# Helper: Tensor & Weight Byte Calculations
# ---------------------------------------------------------------------------

def tensor_padded_bytes(ts: TensorSpec, prof: PrecisionProfile, hw: Npu1HardwareSpec) -> int:
    sh = ts.shape_nhwc
    if len(sh) == 4:
        n, h, w, c = sh
        c_eff = ts.c_pad if ts.c_pad > 0 else align_up(c, 8)
        raw = n * h * w * c_eff * prof.act_bytes
    else:
        raw = math.prod(sh) * prof.act_bytes
    return align_up(raw, hw.vector_align_bytes)


def strip_bytes_per_col(h_rows: int, w: int, c_pad: int, prof: PrecisionProfile, hw: Npu1HardwareSpec) -> int:
    """
    Activation strip split evenly across 4 MemTile columns (channel-sharded or row-sharded).
    Each column stores 1/4 of the strip aligned to 32 bytes.
    """
    total = h_rows * w * c_pad * prof.act_bytes
    per_col = (total + hw.num_cols - 1) // hw.num_cols
    return align_up(per_col, hw.vector_align_bytes)


def op_weight_bytes(node: OpNode, prof: PrecisionProfile, hw: Npu1HardwareSpec) -> int:
    if node.op_type not in ("CONV2D_NHWC", "DWCONV2D_NHWC", "MATMUL"):
        return 0
    kh, kw = node.attrs.get("kernel_shape", [1, 1])
    groups = int(node.attrs.get("groups", 1))
    c_in = int(node.attrs.get("c_in", 0))
    c_in_pad = int(node.attrs.get("c_in_pad", align_up(c_in, 8)))
    c_out_pad = int(node.attrs.get("c_out_pad", align_up(int(node.attrs.get("c_out", 0)), 8)))
    if node.op_type == "DWCONV2D_NHWC":
        raw_w = c_out_pad * kh * kw * prof.wt_bytes
    else:
        ci_per_g = c_in_pad if groups == 1 else align_up(c_in // max(1, groups), 8)
        raw_w = c_out_pad * ci_per_g * kh * kw * prof.wt_bytes
    # Add quantized bias + requantization parameters (mult_i32 + shift + bias_i32 = 12 B per C_out)
    raw_params = c_out_pad * 12
    return align_up(raw_w + raw_params, hw.ddr_align_bytes)


# ---------------------------------------------------------------------------
# Stage 1: Min-Peak-Liveness Topological Scheduler
# ---------------------------------------------------------------------------

def schedule_dag_min_liveness(
    graph: XdnaGraph,
    prof: PrecisionProfile,
    hw: Npu1HardwareSpec,
) -> List[OpNode]:
    """
    Memory-aware topological sort minimizing peak live activation footprint
    while preserving locality for line-buffered vertical fusion.
    """
    node_by_id = {n.id: n for n in graph.nodes}
    prod_of: Dict[str, int] = {}
    cons_of: Dict[str, List[int]] = {t: [] for t in graph.tensors}
    for n in graph.nodes:
        for o in n.outputs:
            prod_of[o] = n.id
        for i in n.inputs:
            cons_of.setdefault(i, []).append(n.id)

    t_bytes = {k: tensor_padded_bytes(v, prof, hw) for k, v in graph.tensors.items()}
    graph_outputs = set(graph.outputs)

    indeg: Dict[int, int] = {}
    children: Dict[int, List[int]] = {n.id: [] for n in graph.nodes}
    for n in graph.nodes:
        deps = {prod_of[i] for i in n.inputs if i in prod_of}
        indeg[n.id] = len(deps)
        for d in deps:
            children[d].append(n.id)

    # Remaining unscheduled consumer count per tensor
    rem_cons = {t: len(cs) for t, cs in cons_of.items()}
    ready: List[int] = [n.id for n in graph.nodes if indeg[n.id] == 0]
    scheduled: List[OpNode] = []
    last_outputs: Set[str] = set(graph.inputs)

    while ready:
        best_id = None
        best_score = None
        for nid in ready:
            n = node_by_id[nid]
            # 1) Immediate locality: consumes output of the previous node
            is_chain = 1 if any(i in last_outputs for i in n.inputs) else 0
            # 2) Net memory delta: negative is better (frees more than allocates)
            freed = 0
            for i in set(n.inputs):
                if i not in graph_outputs and rem_cons.get(i, 0) == 1:
                    freed += t_bytes.get(i, 0)
            alloc = sum(t_bytes.get(o, 0) for o in n.outputs)
            net_delta = alloc - freed
            # 3) Prefer zero-cost / small ops that drain branches (SLICE, ADD, CONCAT) when ready
            drain_bonus = 1 if n.op_type in ("ADD", "CONCAT", "SLICE") else 0
            # Score tuple (higher is better)
            score = (is_chain, -net_delta, drain_bonus, -nid)
            if best_score is None or score > best_score:
                best_score = score
                best_id = nid

        assert best_id is not None
        ready.remove(best_id)
        n = node_by_id[best_id]
        scheduled.append(n)
        for i in n.inputs:
            if i in rem_cons:
                rem_cons[i] -= 1
        last_outputs = set(n.outputs)
        for ch in children[best_id]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)

    if len(scheduled) != len(graph.nodes):
        raise RuntimeError(f"Cycle detected in graph DAG: scheduled {len(scheduled)}/{len(graph.nodes)}")
    return scheduled


# ---------------------------------------------------------------------------
# Stage 2: Exact 3-Level Op Tiler (Core L1 <= 56 KB, L2 & DDR5 Cost Model)
# ---------------------------------------------------------------------------

def _alloc_l1_pingpong(
    a_bytes: int,
    b_bytes: int,
    c_bytes: int,
    hw: Npu1HardwareSpec,
) -> Tuple[List[BufferAlloc], int]:
    """Assign exact non-overlapping 32-byte aligned offsets inside [0, 56 KB) Core L1."""
    allocs: List[BufferAlloc] = []
    cur = 0
    for name, sz in [
        ("A_ping", a_bytes), ("A_pong", a_bytes),
        ("B_ping", b_bytes), ("B_pong", b_bytes),
        ("C_ping", c_bytes), ("C_pong", c_bytes),
    ]:
        if sz <= 0:
            continue
        asz = align_up(sz, hw.vector_align_bytes)
        allocs.append(BufferAlloc(name=name, space="L1", bank=-1, offset=cur, size=asz, start_step=0, end_step=0))
        cur += asz
    return allocs, cur


def tile_op_for_npu1(
    node: OpNode,
    graph: XdnaGraph,
    out_h_strip: int,
    in_h_strip: int,
    num_strips: int,
    l2_wt_budget_total: int,
    prof: PrecisionProfile,
    hw: Npu1HardwareSpec,
) -> OpTilePlan:
    """
    Solve Level-1 (Core L1 ping-pong <= 56 KB) and Level-2 (MemTile weight stationarity)
    tiling for a single op inside a SuperOp strip.
    """
    out_ts = graph.tensors[node.outputs[0]]
    _, out_h_full, out_w, _ = out_ts.shape_nhwc
    c_out = out_ts.c_pad if out_ts.c_pad > 0 else align_up(out_ts.shape_nhwc[3], 8)

    in_ts = graph.tensors[node.inputs[0]]
    _, in_h_full, in_w, _ = in_ts.shape_nhwc
    c_in = in_ts.c_pad if in_ts.c_pad > 0 else align_up(in_ts.shape_nhwc[3], 8)

    wt_total = op_weight_bytes(node, prof, hw)

    # Case A: Zero-compute DMA/BD view ops (SLICE, channel-aligned CONCAT)
    if node.op_type in ("SLICE", "CONCAT"):
        total_out_bytes = out_h_full * out_w * c_out * prof.act_bytes
        # If CONCAT merges multiple tensors in L2, MemTile DMA scatters/gathers via BDs
        l2_noc = total_out_bytes if node.op_type == "CONCAT" else 0
        l2_ms = l2_noc / (hw.l2_noc_bw_gb_s * 1e6)
        bds = max(2, 2 * len(node.inputs))
        return OpTilePlan(
            op_id=node.id, op_name=node.name, op_type=node.op_type,
            inputs=list(node.inputs), outputs=list(node.outputs),
            in_h_strip=in_h_strip, in_w=in_w, out_h_strip=out_h_strip, out_w=out_w,
            c_in=c_in, c_out=c_out, dataflow="DMA_VIEW",
            l1_m=0, l1_k=0, l1_n=0, l2_wt_tile_bytes=0,
            l1_buffers=[], l1_total_bytes=0,
            macs=0, weight_bytes=0, ddr_weight_bytes=0, l2_noc_bytes=l2_noc,
            compute_ms=0.0, ddr_dma_ms=0.0, l2_dma_ms=l2_ms, exec_ms=l2_ms,
            memtile_bds=bds, shimtile_bds=0,
        )

    # Case B: Vector elementwise / spatial pool / upsample ops (ADD, MAXPOOL, AVGPOOL, UPSAMPLE_NEAREST)
    if node.op_type in ("ADD", "MAXPOOL", "AVGPOOL", "UPSAMPLE_NEAREST"):
        # Tile across 16 cores: each core processes pixels_per_core x c_per_col in ping-pong L1
        c_col = align_up((c_out + hw.num_cols - 1) // hw.num_cols, 8)
        px_per_core = max(1, (out_h_strip * out_w + hw.compute_rows - 1) // hw.compute_rows)
        # Choose tile pixel count m_l1 so 2*(in_inputs + out) * m_l1 * c_l1 * act_bytes <= 56 KB
        n_in = len(node.inputs)
        kh, kw = node.attrs.get("kernel_shape", [1, 1]) if "POOL" in node.op_type else [1, 1]
        in_factor = max(n_in, kh)
        best_m, best_c = 1, min(c_col, 64)
        for c_cand in [min(c_col, 128), min(c_col, 64), min(c_col, 32), min(c_col, 16), 8]:
            c_cand = max(8, align_up(c_cand, 8))
            for m_cand in [256, 128, 64, 32, 16, 8, 4]:
                m_eff = min(px_per_core, m_cand)
                a_b = m_eff * in_factor * c_cand * prof.act_bytes
                c_b = m_eff * c_cand * prof.act_bytes
                _, tot = _alloc_l1_pingpong(a_b, 0, c_b, hw)
                if tot <= hw.core_l1_usable_bytes:
                    best_m, best_c = m_eff, c_cand
                    break
            else:
                continue
            break

        a_b = best_m * in_factor * best_c * prof.act_bytes
        c_b = best_m * best_c * prof.act_bytes
        l1_bufs, l1_tot = _alloc_l1_pingpong(a_b, 0, c_b, hw)
        assert l1_tot <= hw.core_l1_usable_bytes

        total_out_bytes = out_h_full * out_w * c_out * prof.act_bytes
        total_in_bytes = sum(tensor_padded_bytes(graph.tensors[i], prof, hw) for i in node.inputs)
        l2_noc = total_in_bytes + total_out_bytes
        # AIE2 vector elementwise/pool throughput ~16 GB/s across 16 cores
        vec_bw = 16.0 if node.op_type != "UPSAMPLE_NEAREST" else 32.0
        comp_ms = (total_in_bytes + total_out_bytes) / (vec_bw * 1e6)
        l2_ms = l2_noc / (hw.l2_noc_bw_gb_s * 1e6)
        return OpTilePlan(
            op_id=node.id, op_name=node.name, op_type=node.op_type,
            inputs=list(node.inputs), outputs=list(node.outputs),
            in_h_strip=in_h_strip, in_w=in_w, out_h_strip=out_h_strip, out_w=out_w,
            c_in=c_in, c_out=c_out, dataflow="ELEMWISE",
            l1_m=best_m, l1_k=1, l1_n=best_c, l2_wt_tile_bytes=0,
            l1_buffers=l1_bufs, l1_total_bytes=l1_tot,
            macs=0, weight_bytes=0, ddr_weight_bytes=0, l2_noc_bytes=l2_noc,
            compute_ms=comp_ms, ddr_dma_ms=0.0, l2_dma_ms=l2_ms,
            exec_ms=max(comp_ms, l2_ms),
            memtile_bds=2 * (len(node.inputs) + 1), shimtile_bds=0,
        )

    # Case C: CONV2D_NHWC / DWCONV2D_NHWC / MATMUL — 3-Level Tiling Solver
    kh, kw = node.attrs.get("kernel_shape", [1, 1])
    groups = int(node.attrs.get("groups", 1))
    is_dw = (node.op_type == "DWCONV2D_NHWC")
    is_1x1 = (kh == 1 and kw == 1 and groups == 1 and not is_dw)

    # Effective GEMM dimensions for one strip: M = out_h_strip * out_w, K = (c_in/groups)*kh*kw, N = c_out
    M_strip = max(1, out_h_strip * out_w)
    K_eff = (kh * kw) if is_dw else (align_up(c_in // max(1, groups), 8) * kh * kw)
    N_eff = c_out

    # Per-core spatial/channel shares across 4 rows x 4 cols
    m_per_row = align_up((M_strip + hw.compute_rows - 1) // hw.compute_rows, prof.mac_m)
    n_per_col = align_up((N_eff + hw.num_cols - 1) // hw.num_cols, prof.mac_n)

    # Search best (m_l1, k_l1, n_l1) maximizing arithmetic intensity within 56 KB ping-pong L1
    best_cfg = None
    best_score = -1.0

    m_cands = sorted({min(m_per_row, align_up(x, prof.mac_m)) for x in [64, 48, 32, 24, 16, 12, 8, 4]} | {prof.mac_m}, reverse=True)
    n_cands = sorted({min(n_per_col, align_up(x, prof.mac_n)) for x in [64, 48, 32, 24, 16, 8]} | {prof.mac_n}, reverse=True)
    if is_dw:
        k_cands = [max(prof.mac_k, align_up(kh * kw, prof.mac_k))]
    else:
        k_cands = sorted({min(K_eff, align_up(x, prof.mac_k)) for x in [128, 96, 64, 48, 32, 24, 16, 8, 4]} | {prof.mac_k}, reverse=True)

    for m_t in m_cands:
        for n_t in n_cands:
            for k_t in k_cands:
                if is_dw:
                    # Depthwise conv: input window [m_t, kh*kw, n_t], weight [kh*kw, n_t], out [m_t, n_t]
                    a_b = m_t * kh * kw * n_t * prof.act_bytes
                    b_b = kh * kw * n_t * prof.wt_bytes
                    c_b = m_t * n_t * prof.act_bytes
                else:
                    a_b = m_t * k_t * prof.act_bytes
                    b_b = k_t * n_t * prof.wt_bytes
                    c_b = m_t * n_t * prof.act_bytes
                _, tot_l1 = _alloc_l1_pingpong(a_b, b_b, c_b, hw)
                if tot_l1 <= hw.core_l1_usable_bytes:
                    # Score: arithmetic intensity (MACs per byte moved into L1) * tile size preference
                    ops = m_t * k_t * n_t
                    bytes_moved = max(1, a_b + b_b + c_b)
                    ai = ops / bytes_moved
                    score = ai * (1.0 + 0.05 * math.log2(max(1, ops)))
                    if score > best_score:
                        best_score = score
                        best_cfg = (m_t, k_t, n_t, a_b, b_b, c_b)

    assert best_cfg is not None, f"Failed to find valid L1 tile for op {node.name} ({node.op_type})"
    m_l1, k_l1, n_l1, a_b, b_b, c_b = best_cfg
    l1_bufs, l1_tot = _alloc_l1_pingpong(a_b, b_b, c_b, hw)

    # Level-2 Weight Residency Decision:
    # If full layer weights fit in L2 weight budget -> WS_L2 (read from DDR5 ONCE per frame across all strips!)
    # Otherwise -> OS_CHUNKED (stream weights in L2 tiles; if num_strips > 1, weights re-streamed per strip)
    if wt_total <= l2_wt_budget_total:
        dataflow = "WS_L2"
        l2_wt_tile = wt_total
        ddr_wt_bytes = wt_total
    else:
        dataflow = "OS_CHUNKED"
        # Tile weights along C_out into ping-pong L2 chunks fitting inside l2_wt_budget_total
        l2_wt_tile = align_up(min(wt_total, max(hw.vector_align_bytes * 4, l2_wt_budget_total)), hw.vector_align_bytes)
        # Re-read weights once per horizontal strip
        ddr_wt_bytes = wt_total * num_strips

    # Compute time calibrated to Phase 2 silicon measurements
    macs = node.macs
    if is_dw:
        eff_base = prof.dwconv_efficiency
    elif is_1x1:
        eff_base = 1.0
    else:
        eff_base = prof.conv_kxk_efficiency
        if groups > 1:
            eff_base *= 0.72  # grouped conv channel split overhead

    # Core utilization (padding to 4x4 grid)
    m_full = out_h_full * out_w
    m_pad_grid = align_up(m_full, prof.mac_m * hw.compute_rows)
    n_pad_grid = align_up(N_eff, prof.mac_n * hw.num_cols)
    k_pad_grid = align_up(K_eff, prof.mac_k)
    pad_eff = (m_full * N_eff * K_eff) / max(1, m_pad_grid * n_pad_grid * k_pad_grid)
    k_iters = max(1.0, K_eff / (prof.mac_k * 4.0))
    pipe_eff = k_iters / (k_iters + 1.2)
    eff = max(0.12, eff_base * pad_eff * pipe_eff)

    compute_ms = (macs / (prof.sustained_gmac_per_s * 1e6)) / eff

    # L2 <-> L1 NoC traffic (accounting for L1 tile reuse across N and M tiles!)
    n_tiles = max(1, (N_eff + n_l1 * hw.num_cols - 1) // (n_l1 * hw.num_cols))
    m_tiles = max(1, (m_full + m_l1 * hw.compute_rows - 1) // (m_l1 * hw.compute_rows))
    in_full_bytes = in_h_full * in_w * c_in * prof.act_bytes
    out_full_bytes = out_h_full * out_w * c_out * prof.act_bytes
    # Im2col / broadcast reuse factor across columns
    l2_noc_bytes = int(in_full_bytes * min(n_tiles, 4) + wt_total * min(m_tiles, 4) + out_full_bytes)
    l2_dma_ms = l2_noc_bytes / (hw.l2_noc_bw_gb_s * 1e6)
    ddr_wt_ms = ddr_wt_bytes / (hw.ddr_bw_gb_s * 1e6)
    exec_ms = max(compute_ms, l2_dma_ms, ddr_wt_ms) + 0.06 * min(compute_ms, max(l2_dma_ms, ddr_wt_ms))

    # BD counts per column: 2 (A ping/pong) + 2 (B ping/pong) + 2 (C ping/pong) = 6 MemTile BDs; 2 Shim BDs for weights
    mem_bds = 6 if is_1x1 else 8  # 3x3 im2col uses 2D/3D stride wrap BD
    shim_bds = 2 if wt_total > 0 else 0

    return OpTilePlan(
        op_id=node.id, op_name=node.name, op_type=node.op_type,
        inputs=list(node.inputs), outputs=list(node.outputs),
        in_h_strip=in_h_strip, in_w=in_w, out_h_strip=out_h_strip, out_w=out_w,
        c_in=c_in, c_out=c_out, dataflow=dataflow,
        l1_m=m_l1, l1_k=k_l1, l1_n=n_l1, l2_wt_tile_bytes=l2_wt_tile,
        l1_buffers=l1_bufs, l1_total_bytes=l1_tot,
        macs=macs, weight_bytes=wt_total, ddr_weight_bytes=ddr_wt_bytes, l2_noc_bytes=l2_noc_bytes,
        compute_ms=compute_ms, ddr_dma_ms=ddr_wt_ms, l2_dma_ms=l2_dma_ms, exec_ms=exec_ms,
        memtile_bds=mem_bds, shimtile_bds=shim_bds,
    )


# ---------------------------------------------------------------------------
# Stage 3: Line-Buffered Vertical Layer Fusion + Strip Sizing
# ---------------------------------------------------------------------------

def _backprop_strip_heights(
    group: List[OpNode],
    graph: XdnaGraph,
    out_h_strip: int,
) -> Tuple[Dict[str, int], int]:
    """
    Propagate output strip height backwards through a candidate SuperOp group
    to compute exact required row counts (including halo overlap!) for every tensor in the group.
    """
    last_out = group[-1].outputs[0]
    last_h_full = graph.tensors[last_out].shape_nhwc[1]
    req_h: Dict[str, int] = {last_out: min(out_h_strip, last_h_full)}
    max_halo = 0

    # Walk backwards through the group
    for n in reversed(group):
        o_name = n.outputs[0]
        oh_full = graph.tensors[o_name].shape_nhwc[1]
        oh = req_h.get(o_name, min(out_h_strip, oh_full))
        req_h[o_name] = min(oh, oh_full)

        for inp in n.inputs:
            ih_full = graph.tensors[inp].shape_nhwc[1]
            if n.op_type in ("CONV2D_NHWC", "DWCONV2D_NHWC", "MAXPOOL", "AVGPOOL"):
                kh = int(n.attrs.get("kernel_shape", [1, 1])[0])
                sh = int(n.attrs.get("strides", [1, 1])[0])
                need = (oh - 1) * sh + kh
                halo = max(0, kh - sh)
                max_halo = max(max_halo, halo)
            elif n.op_type == "UPSAMPLE_NEAREST":
                scale_h = max(1, int(n.attrs.get("scale_h", 2)))
                need = (oh + scale_h - 1) // scale_h
            else:
                need = oh
            need = min(ih_full, max(1, need))
            req_h[inp] = max(req_h.get(inp, 0), need)

    return req_h, max_halo


def _evaluate_super_op_l2_scratch(
    group: List[OpNode],
    graph: XdnaGraph,
    out_h_strip: int,
    ext_inputs: List[str],
    ext_outputs: List[str],
    internal_tensors: List[str],
    l2_scratch_cap_per_col: int,
    prof: PrecisionProfile,
    hw: Npu1HardwareSpec,
) -> Optional[Tuple[int, List[BufferAlloc], List[OpTilePlan], int, int, int]]:
    """
    Check if a candidate SuperOp group with strip height `out_h_strip` fits strictly inside
    `l2_scratch_cap_per_col`, `memtile_max_bds`, and `shimtile_max_bds`.
    Returns (scratch_per_col, scratch_allocs, op_tiles, mem_bds, shim_bds, halo) or None if infeasible.
    """
    req_h, halo = _backprop_strip_heights(group, graph, out_h_strip)
    last_h_full = graph.tensors[group[-1].outputs[0]].shape_nhwc[1]
    num_strips = max(1, (last_h_full + out_h_strip - 1) // out_h_strip)

    # Compute exact strip buffer sizes per column for every tensor touched by the group
    group_tensors = list(dict.fromkeys(ext_inputs + internal_tensors + ext_outputs))
    strip_sz: Dict[str, int] = {}
    for t in group_tensors:
        ts = graph.tensors[t]
        h_t = req_h.get(t, ts.shape_nhwc[1])
        w_t = ts.shape_nhwc[2]
        c_pad = ts.c_pad if ts.c_pad > 0 else align_up(ts.shape_nhwc[3], 8)
        # Ping-pong double buffering (x2) for streaming inputs/outputs when num_strips > 1
        mult = 2 if (num_strips > 1 and (t in ext_inputs or t in ext_outputs)) else 1
        strip_sz[t] = mult * strip_bytes_per_col(h_t, w_t, c_pad, prof, hw)

    # Pack activation strip buffers in L2 scratch using exact intra-group liveness!
    # External inputs are live from local step 0 until their last use in group.
    # External outputs are live from their producing local step until local step len(group)-1.
    # Internal tensors are live from producing local step until last consuming local step.
    local_birth: Dict[str, int] = {}
    local_death: Dict[str, int] = {}
    for t in ext_inputs:
        local_birth[t] = 0
        local_death[t] = 0
    for idx, n in enumerate(group):
        for i in n.inputs:
            local_death[i] = max(local_death.get(i, 0), idx)
        for o in n.outputs:
            local_birth[o] = idx
            local_death[o] = max(local_death.get(o, idx), idx)
    for t in ext_outputs:
        local_death[t] = len(group) - 1

    # Greedy 2D interval packing for strip activation buffers (in [0, act_peak))
    intervals = sorted(
        [(local_birth[t], local_death[t], strip_sz[t], t) for t in group_tensors],
        key=lambda x: (-x[2], x[0]),
    )
    placed: List[Tuple[int, int, int, int, str]] = []  # (start_step, end_step, off, sz, name)
    act_peak_per_col = 0
    for b, d, sz, name in intervals:
        # Find lowest 32-byte aligned offset not overlapping any interval overlapping [b, d]
        busy = [(off, off + s) for (pb, pd, off, s, _) in placed if not (pd < b or pb > d)]
        busy.sort()
        cand = 0
        for lo, hi in busy:
            if cand + sz <= lo:
                break
            cand = max(cand, align_up(hi, hw.vector_align_bytes))
        placed.append((b, d, cand, sz, name))
        act_peak_per_col = max(act_peak_per_col, cand + sz)

    # Remaining L2 scratch per column available for weight tiles
    rem_wt_per_col = l2_scratch_cap_per_col - act_peak_per_col
    # Need at least 16 KB/col (64 KB total) for weight streaming buffer if any conv exists in group
    has_weights = any(op_weight_bytes(n, prof, hw) > 0 for n in group)
    min_wt_per_col = 16 * 1024 if has_weights else 0
    if rem_wt_per_col < min_wt_per_col:
        return None

    # Reserve per-op weight L2 space:
    # Try to keep ALL group weights resident in L2 (WS_L2) if sum(wt)/4 <= rem_wt_per_col!
    # Otherwise share a single weight streaming tile buffer across sequential ops in the group.
    total_group_wt_per_col = sum(
        align_up((op_weight_bytes(n, prof, hw) + hw.num_cols - 1) // hw.num_cols, hw.vector_align_bytes)
        for n in group
    )
    all_wt_resident = (total_group_wt_per_col <= rem_wt_per_col)

    op_tiles: List[OpTilePlan] = []
    wt_scratch_per_col = 0
    wt_allocs: List[BufferAlloc] = []
    wt_cursor = align_up(act_peak_per_col, hw.vector_align_bytes)

    for idx, n in enumerate(group):
        ih_s = req_h.get(n.inputs[0], graph.tensors[n.inputs[0]].shape_nhwc[1])
        oh_s = req_h.get(n.outputs[0], graph.tensors[n.outputs[0]].shape_nhwc[1])
        wt_b = op_weight_bytes(n, prof, hw)
        if all_wt_resident:
            l2_wt_budget = wt_b
        else:
            # Allow WS_L2 if this op's weight fits in rem_wt_per_col and num_strips == 1, else stream tile
            l2_wt_budget = rem_wt_per_col * hw.num_cols if num_strips == 1 else min(wt_b, rem_wt_per_col * hw.num_cols)
            # If weights must be shared across ops in a multi-strip group, only WS_L2 if all resident
            if num_strips > 1 and not all_wt_resident:
                l2_wt_budget = min(rem_wt_per_col * hw.num_cols, max(64 * 1024, rem_wt_per_col * hw.num_cols // 2))
                if wt_b > l2_wt_budget:
                    pass  # will choose OS_CHUNKED

        ot = tile_op_for_npu1(n, graph, oh_s, ih_s, num_strips, l2_wt_budget, prof, hw)
        op_tiles.append(ot)
        if ot.l2_wt_tile_bytes > 0:
            w_col = align_up((ot.l2_wt_tile_bytes + hw.num_cols - 1) // hw.num_cols, hw.vector_align_bytes)
            if all_wt_resident:
                wt_allocs.append(BufferAlloc(
                    name=f"wt_op{n.id}", space="L2", bank=-1,
                    offset=wt_cursor, size=w_col, start_step=0, end_step=len(group) - 1,
                ))
                wt_cursor += w_col
                wt_scratch_per_col = max(wt_scratch_per_col, wt_cursor - act_peak_per_col)
            else:
                # Shared weight tile reused step-by-step (only live at local step idx)
                wt_allocs.append(BufferAlloc(
                    name=f"wt_op{n.id}", space="L2", bank=-1,
                    offset=align_up(act_peak_per_col, hw.vector_align_bytes),
                    size=w_col, start_step=idx, end_step=idx,
                ))
                wt_scratch_per_col = max(wt_scratch_per_col, w_col)

    total_scratch_per_col = align_up(act_peak_per_col, hw.vector_align_bytes) + wt_scratch_per_col
    if total_scratch_per_col > l2_scratch_cap_per_col:
        return None

    # Check MemTile & ShimTile BD limits (active at any single local op step + external strip I/O BDs)
    # In a pipelined SuperOp, external inputs/outputs each need 2 Shim BDs (if DDR) and 2 MemTile BDs,
    # plus the max per-op MemTile/ShimTile BDs.
    max_op_mem_bds = max((ot.memtile_bds for ot in op_tiles), default=2)
    max_op_shim_bds = max((ot.shimtile_bds for ot in op_tiles), default=0)
    # Internal line-buffered tensors live concurrently in MemTile need 2 BDs each (write+read ring)
    max_live_internal = 0
    for idx in range(len(group)):
        live_int = sum(1 for t in internal_tensors if local_birth[t] <= idx <= local_death[t])
        max_live_internal = max(max_live_internal, live_int)
    mem_bds = max_op_mem_bds + 2 * (len(ext_inputs) + len(ext_outputs) + max_live_internal)
    shim_bds = max_op_shim_bds + 2 * (len(ext_inputs) + len(ext_outputs))

    if mem_bds > hw.memtile_max_bds or shim_bds > hw.shimtile_max_bds:
        return None

    # Build scratch BufferAlloc list (relative to scratch base; shifted into exact [0, 512 KB) in Stage 4)
    scratch_allocs: List[BufferAlloc] = []
    for b, d, off, sz, name in placed:
        scratch_allocs.append(BufferAlloc(
            name=f"strip:{name}", space="L2", bank=-1, offset=off, size=sz, start_step=b, end_step=d
        ))
    scratch_allocs.extend(wt_allocs)

    return total_scratch_per_col, scratch_allocs, op_tiles, mem_bds, shim_bds, halo


def build_fused_super_ops(
    ordered_nodes: List[OpNode],
    graph: XdnaGraph,
    prof: PrecisionProfile,
    hw: Npu1HardwareSpec,
    max_group_ops: int = 10,
) -> List[Tuple[List[OpNode], int, List[str], List[str], List[str], Tuple[Any, ...]]]:
    """
    Greedily fuse sequential ops into Line-Buffered SuperOps maximizing DDR5 activation savings
    while respecting per-column L2 SRAM, Core L1, and MemTile/ShimTile BD limits.
    """
    # Map every tensor to its set of consumer op_ids
    consumers: Dict[str, Set[int]] = {t: set() for t in graph.tensors}
    for n in ordered_nodes:
        for i in n.inputs:
            consumers.setdefault(i, set()).add(n.id)
    graph_outputs = set(graph.outputs)

    # Allow up to 448 KB/col for streaming scratch inside a fused SuperOp (leaving >=64 KB/col headroom
    # or full 512 KB/col if needed for single huge layers)
    fusion_l2_cap = 448 * 1024
    single_l2_cap = hw.memtile_l2_bytes

    groups = []
    i = 0
    N = len(ordered_nodes)

    while i < N:
        best_j = i + 1
        best_res = None

        for j in range(i + 1, min(N, i + max_group_ops) + 1):
            cand = ordered_nodes[i:j]
            cand_ids = {n.id for n in cand}
            produced = {o for n in cand for o in n.outputs}

            # Classify tensors touching `cand`
            ext_inputs: List[str] = []
            seen_ei: Set[str] = set()
            for n in cand:
                for inp in n.inputs:
                    if inp not in produced and inp not in seen_ei:
                        ext_inputs.append(inp)
                        seen_ei.add(inp)

            ext_outputs: List[str] = []
            internal: List[str] = []
            for n in cand:
                for o in n.outputs:
                    outside_cons = (consumers.get(o, set()) - cand_ids)
                    if outside_cons or o in graph_outputs:
                        ext_outputs.append(o)
                    else:
                        internal.append(o)

            # Avoid fusing disjoint disconnected branches (must share an internal edge when len > 1)
            if j > i + 1:
                new_node = cand[-1]
                if not any(inp in produced - set(new_node.outputs) for inp in new_node.inputs):
                    break
                # Avoid fusing across huge spatial resolution jumps (> 4x) to prevent strip explosion
                h_first = graph.tensors[cand[0].outputs[0]].shape_nhwc[1]
                h_last = graph.tensors[cand[-1].outputs[0]].shape_nhwc[1]
                if max(h_first, h_last) > 4 * max(1, min(h_first, h_last)):
                    break

            cap = single_l2_cap if (j == i + 1) else fusion_l2_cap
            last_h = graph.tensors[cand[-1].outputs[0]].shape_nhwc[1]

            # Search candidate strip heights (largest first for maximum weight reuse and minimum halo overhead!)
            strip_cands = []
            for h_c in [last_h, 64, 40, 32, 20, 16, 10, 8, 5, 4, 2, 1]:
                if 1 <= h_c <= last_h and h_c not in strip_cands:
                    strip_cands.append(h_c)

            found_for_j = None
            best_j_cost = float("inf")
            for h_strip in strip_cands:
                ev = _evaluate_super_op_l2_scratch(
                    cand, graph, h_strip, ext_inputs, ext_outputs, internal, cap, prof, hw
                )
                if ev is not None:
                    scratch_col, _, op_tiles, _, _, _ = ev
                    # Minimize total DDR weight reads + halo recompute penalty
                    wt_ddr = sum(ot.ddr_weight_bytes for ot in op_tiles)
                    num_s = max(1, (last_h + h_strip - 1) // h_strip)
                    halo_pen = (num_s - 1) * ev[5] / max(1, last_h)
                    # Prefer keeping weights resident (WS_L2) and minimizing strips
                    cost = wt_ddr + halo_pen * 1e6 + scratch_col * 0.1
                    if cost < best_j_cost:
                        best_j_cost = cost
                        found_for_j = (h_strip, ev)
                    # If full height fits with all weights resident, that's globally optimal for this group
                    if h_strip == last_h and all(ot.dataflow != "OS_CHUNKED" for ot in op_tiles):
                        break

            if found_for_j is not None:
                # Only accept fusing op j-1 if it actually saves DDR traffic (adds an internal tensor)
                # and doesn't blow up weight re-reads compared to keeping it separate!
                h_strip, ev = found_for_j
                if j == i + 1:
                    best_j = j
                    best_res = (cand, h_strip, ext_inputs, ext_outputs, internal, ev)
                else:
                    # Verify net DDR traffic (saved internal act bytes > extra weight re-read bytes)
                    saved_act = sum(2 * tensor_padded_bytes(graph.tensors[t], prof, hw) for t in internal)
                    extra_wt = sum(max(0, ot.ddr_weight_bytes - ot.weight_bytes) for ot in ev[2])
                    if saved_act >= extra_wt:
                        best_j = j
                        best_res = (cand, h_strip, ext_inputs, ext_outputs, internal, ev)
            else:
                if j > i + 1:
                    break

        assert best_res is not None, f"Single op {ordered_nodes[i].name} could not fit in NPU1 L2/L1!"
        groups.append(best_res)
        i = best_j

    return groups


# ---------------------------------------------------------------------------
# Stage 4: Whole-Graph Persistent L2 Residency, DDR5 Spill Manager & 2D Allocators
# ---------------------------------------------------------------------------

def _pack_intervals_1d(
    items: List[Tuple[str, int, int, int]],
    align: int,
) -> Tuple[Dict[str, int], int]:
    """
    2D Interval Memory Allocator (Best-Fit / Lowest-Offset First).
    items: list of (name, start_step, end_step, size_bytes)
    Returns (offsets_dict, high_water_mark_bytes).
    """
    # Place largest, longest-lived tensors first to minimize fragmentation
    ordered = sorted(items, key=lambda x: (-x[3], -(x[2] - x[1]), x[1], x[0]))
    placed: List[Tuple[int, int, int, int, str]] = []  # (start, end, off, sz, name)
    offsets: Dict[str, int] = {}
    hwm = 0

    for name, s, e, sz in ordered:
        asz = align_up(sz, align)
        busy = [(off, off + psz) for (ps, pe, off, psz, _) in placed if not (pe < s or ps > e)]
        busy.sort()
        cand = 0
        for lo, hi in busy:
            if cand + asz <= lo:
                break
            cand = max(cand, align_up(hi, align))
        placed.append((s, e, cand, asz, name))
        offsets[name] = cand
        hwm = max(hwm, cand + asz)
    return offsets, hwm


def plan_graph(
    graph: XdnaGraph,
    precision: Optional[str] = None,
    hw: Npu1HardwareSpec = DEFAULT_NPU1_SPEC,
) -> ExecutionPlan:
    """
    Execute the complete Phase 3 Whole-Graph SRAM Planning & 3-Level Tiling pipeline:
      1. Min-peak-liveness DAG scheduling
      2. Line-buffered vertical layer fusion + 3-level tiling (L1 <= 56 KB, L2 <= 512 KB/col, BDs <= 48/16)
      3. Persistent Inter-SuperOp L2 Residency + DDR5 Spill Manager
      4. Exact 2D Interval Memory Allocation for L1, L2 (4 cols), DDR5 Activation Arena, and Weight BO
      5. Calibrated latency & DDR5 traffic cost evaluation
    """
    t0 = time.perf_counter()
    prec = (precision or graph.precision or "w8a16").lower()
    if prec == "fp32":
        prec = "w8a16"
    prof = hw.get_precision(prec)

    # 1. Schedule DAG
    ordered_nodes = schedule_dag_min_liveness(graph, prof, hw)

    # 2. Fuse into Line-Buffered SuperOps
    raw_groups = build_fused_super_ops(ordered_nodes, graph, prof, hw)
    T = len(raw_groups)

    # 3. Compute SuperOp-level liveness for all external tensors
    graph_inputs = set(graph.inputs)
    graph_outputs = set(graph.outputs)
    internal_set: Set[str] = set()
    birth_step: Dict[str, int] = {t: -1 for t in graph.inputs}
    death_step: Dict[str, int] = {t: -1 for t in graph.inputs}

    for step_id, (cand, h_strip, ext_in, ext_out, internal, ev) in enumerate(raw_groups):
        for t in internal:
            internal_set.add(t)
            birth_step[t] = step_id
            death_step[t] = step_id
        for t in ext_in:
            death_step[t] = max(death_step.get(t, step_id), step_id)
        for t in ext_out:
            if t not in birth_step:
                birth_step[t] = step_id
            death_step[t] = max(death_step.get(t, step_id), step_id)
    for t in graph_outputs:
        death_step[t] = T  # live until host/CPU tail reads output

    # 4. Persistent L2 Residency + DDR5 Spill Manager
    # Every inter-SuperOp tensor (not internal, not graph input/output) is a candidate to stay
    # pinned in the Persistent L2 Pool across steps [birth_step, death_step]!
    # Constraint at every step s in [0..T-1]:
    #   persistent_l2_high_water[s] + super_op_scratch[s] <= 524,288 B (per MemTile column)
    scratch_per_step = [g[5][0] for g in raw_groups]
    avail_persistent_at_step = [hw.memtile_l2_bytes - sc for sc in scratch_per_step]

    candidates = []
    for t in graph.tensors:
        if t in internal_set or t in graph_inputs or t in graph_outputs:
            continue
        if t not in birth_step:
            continue
        b, d = birth_step[t], death_step[t]
        ts = graph.tensors[t]
        full_b = tensor_padded_bytes(ts, prof, hw)
        per_col_b = align_up((full_b + hw.num_cols - 1) // hw.num_cols, hw.vector_align_bytes)
        # Can only reside in persistent L2 if it fits in every step of its lifetime [b, d]
        min_avail = min(avail_persistent_at_step[s] for s in range(max(0, b), min(T - 1, d) + 1))
        if per_col_b <= min_avail:
            # Priority: prefer high DDR savings per unit of (size * lifetime) -> short-lived big tensors win!
            lifetime = max(1, d - b)
            benefit_density = (2.0 * full_b) / (per_col_b * lifetime)
            candidates.append((benefit_density, full_b, -lifetime, t, b, d, per_col_b))

    candidates.sort(reverse=True)

    # Greedily pin candidates into the Persistent L2 Pool [0, persistent_top) while keeping
    # scratch safely anchored at the top [512 KB - scratch[s], 512 KB) with ZERO overlap!
    pinned_intervals: List[Tuple[int, int, int, int, str]] = []  # (b, d, off, sz_col, name)
    l2_persistent_offsets: Dict[str, Tuple[int, int]] = {}       # name -> (off_per_col, sz_col)

    for _, full_b, _, t, b, d, sz_col in candidates:
        # Find lowest aligned offset in [0, min_avail - sz_col] not overlapping existing pinned intervals
        busy = [(off, off + psz) for (pb, pd, off, psz, _) in pinned_intervals if not (pd < b or pb > d)]
        busy.sort()
        cand_off = 0
        for lo, hi in busy:
            if cand_off + sz_col <= lo:
                break
            cand_off = max(cand_off, align_up(hi, hw.vector_align_bytes))

        # Check exact headroom against EVERY step s in [b, d]
        ok = True
        for s in range(max(0, b), min(T - 1, d) + 1):
            if cand_off + sz_col + scratch_per_step[s] > hw.memtile_l2_bytes:
                ok = False
                break
        if ok:
            pinned_intervals.append((b, d, cand_off, sz_col, t))
            l2_persistent_offsets[t] = (cand_off, sz_col)

    # 5. Allocate Unified DDR5 Activation Arena for all DDR5-backed tensors (inputs, outputs, spilled)
    ddr_act_items: List[Tuple[str, int, int, int]] = []
    for t, ts in graph.tensors.items():
        if t in internal_set or t in l2_persistent_offsets:
            continue
        if t not in birth_step:
            continue
        full_b = tensor_padded_bytes(ts, prof, hw)
        ddr_act_items.append((t, birth_step[t], death_step[t], full_b))

    ddr_offsets, ddr_act_arena_bytes = _pack_intervals_1d(ddr_act_items, hw.ddr_align_bytes)

    # Build TensorPlacement table
    placements: Dict[str, TensorPlacement] = {}
    for t, ts in graph.tensors.items():
        if t not in birth_step:
            continue
        full_b = tensor_padded_bytes(ts, prof, hw)
        if t in internal_set:
            placements[t] = TensorPlacement(
                name=t, shape_nhwc=list(ts.shape_nhwc), c_pad=ts.c_pad,
                full_bytes=full_b, storage="L2_INTERNAL",
                birth_step=birth_step[t], death_step=death_step[t],
            )
        elif t in l2_persistent_offsets:
            off_c, sz_c = l2_persistent_offsets[t]
            placements[t] = TensorPlacement(
                name=t, shape_nhwc=list(ts.shape_nhwc), c_pad=ts.c_pad,
                full_bytes=full_b, storage="L2_PERSISTENT",
                birth_step=birth_step[t], death_step=death_step[t],
                l2_col_offsets=[off_c] * hw.num_cols, l2_bytes_per_col=sz_c,
            )
        else:
            placements[t] = TensorPlacement(
                name=t, shape_nhwc=list(ts.shape_nhwc), c_pad=ts.c_pad,
                full_bytes=full_b, storage="DDR5",
                birth_step=birth_step[t], death_step=death_step[t],
                ddr_offset=ddr_offsets[t],
            )

    # 6. Allocate Static Read-Only Weight BO in DDR5
    weight_allocs: List[BufferAlloc] = []
    wt_bo_cursor = 0
    for n in ordered_nodes:
        wb = op_weight_bytes(n, prof, hw)
        if wb > 0:
            weight_allocs.append(BufferAlloc(
                name=f"wt_op{n.id}_{n.name}", space="DDR5_WT", bank=0,
                offset=wt_bo_cursor, size=wb, start_step=-1, end_step=T,
            ))
            wt_bo_cursor += wb

    # 7. Finalize SuperOpPlans with exact top-anchored L2 scratch addresses & calibrated costs
    super_ops: List[SuperOpPlan] = []
    peak_l2_col = 0
    peak_l1_core = 0
    peak_mem_bds = 0
    peak_shim_bds = 0
    total_ddr_act = 0
    total_ddr_wt = 0
    est_compute_ms = 0.0
    est_ddr_dma_ms = 0.0
    est_exec_ms = 0.0

    # Naive baseline DDR5 activation traffic (every op reads all its inputs from DDR5 and writes output to DDR5)
    naive_ddr_act_bytes = 0
    for n in ordered_nodes:
        for inp in n.inputs:
            naive_ddr_act_bytes += tensor_padded_bytes(graph.tensors[inp], prof, hw)
        for out in n.outputs:
            naive_ddr_act_bytes += tensor_padded_bytes(graph.tensors[out], prof, hw)

    for step_id, (cand, h_strip, ext_in, ext_out, internal, ev) in enumerate(raw_groups):
        scratch_col, rel_scratch_allocs, op_tiles, mem_bds, shim_bds, halo = ev

        # Anchor scratch pool cleanly at [512 KB - scratch_col, 512 KB) in each column!
        scratch_base = hw.memtile_l2_bytes - scratch_col
        abs_scratch_allocs = [
            BufferAlloc(
                name=a.name, space="L2", bank=-1,
                offset=scratch_base + a.offset, size=a.size,
                start_step=a.start_step, end_step=a.end_step,
            )
            for a in rel_scratch_allocs
        ]

        # Compute persistent L2 live bytes at this step for peak tracking
        pers_hi = 0
        for (pb, pd, off, psz, _) in pinned_intervals:
            if pb <= step_id <= pd:
                pers_hi = max(pers_hi, off + psz)
        assert pers_hi <= scratch_base, f"L2 overlap at step {step_id}: pers_hi={pers_hi} > scratch_base={scratch_base}"
        peak_l2_col = max(peak_l2_col, pers_hi + scratch_col)

        # Compute exact DDR5 activation read/write for this SuperOp (ONLY for DDR5-placed external tensors!)
        ddr_act_r = sum(placements[t].full_bytes for t in ext_in if placements[t].storage == "DDR5")
        ddr_act_w = sum(placements[t].full_bytes for t in ext_out if placements[t].storage == "DDR5")
        ddr_wt_r = sum(ot.ddr_weight_bytes for ot in op_tiles)
        l2_noc = sum(ot.l2_noc_bytes for ot in op_tiles)

        # Refine ShimTile BDs to count only actual DDR5-backed external tensors + weight streams
        ddr_ext_count = (
            sum(1 for t in ext_in if placements[t].storage == "DDR5")
            + sum(1 for t in ext_out if placements[t].storage == "DDR5")
        )
        max_op_shim = max((ot.shimtile_bds for ot in op_tiles), default=0)
        actual_shim_bds = min(hw.shimtile_max_bds, max_op_shim + 2 * ddr_ext_count)

        # Saved activation bytes compared to naive for the ops in this SuperOp
        naive_step_act = sum(
            sum(tensor_padded_bytes(graph.tensors[inp], prof, hw) for inp in n.inputs)
            + sum(tensor_padded_bytes(graph.tensors[out], prof, hw) for out in n.outputs)
            for n in cand
        )
        saved_act = max(0, naive_step_act - (ddr_act_r + ddr_act_w))

        # Calibrated SuperOp latency (compute overlapped with DDR5 + L2 DMA via ping-pong double buffering)
        s_comp = sum(ot.compute_ms for ot in op_tiles)
        s_l2 = sum(ot.l2_dma_ms for ot in op_tiles)
        s_ddr = (ddr_act_r + ddr_act_w + ddr_wt_r) / (hw.ddr_bw_gb_s * 1e6)
        s_exec = max(s_comp, s_ddr, s_l2) + 0.08 * min(s_comp, max(s_ddr, s_l2))

        last_h_full = graph.tensors[cand[-1].outputs[0]].shape_nhwc[1]
        num_strips = max(1, (last_h_full + h_strip - 1) // h_strip)
        max_l1 = max((ot.l1_total_bytes for ot in op_tiles), default=0)

        peak_l1_core = max(peak_l1_core, max_l1)
        peak_mem_bds = max(peak_mem_bds, mem_bds)
        peak_shim_bds = max(peak_shim_bds, actual_shim_bds)
        total_ddr_act += ddr_act_r + ddr_act_w
        total_ddr_wt += ddr_wt_r
        est_compute_ms += s_comp
        est_ddr_dma_ms += s_ddr
        est_exec_ms += s_exec

        super_ops.append(SuperOpPlan(
            step_id=step_id,
            op_ids=[n.id for n in cand],
            op_names=[n.name for n in cand],
            external_inputs=ext_in,
            external_outputs=ext_out,
            internal_tensors=internal,
            num_strips=num_strips,
            out_h_full=last_h_full,
            out_h_strip=h_strip,
            halo_rows=halo,
            l2_scratch_per_col=scratch_col,
            l2_scratch_allocs=abs_scratch_allocs,
            max_core_l1_bytes=max_l1,
            memtile_bds_per_col=mem_bds,
            shimtile_bds_per_col=actual_shim_bds,
            ddr_act_read_bytes=ddr_act_r,
            ddr_act_write_bytes=ddr_act_w,
            ddr_wt_read_bytes=ddr_wt_r,
            l2_noc_bytes=l2_noc,
            saved_ddr_act_bytes=saved_act,
            compute_ms=s_comp,
            ddr_dma_ms=s_ddr,
            l2_dma_ms=s_l2,
            exec_ms=s_exec,
            op_tiles=op_tiles,
        ))

    # 8. Group SuperOps into ERT_START_CU Transaction Chunks (up to 64 ops/chunk)
    txn_chunks: List[List[int]] = []
    cur_chunk: List[int] = []
    cur_ops = 0
    for s in super_ops:
        if cur_chunk and cur_ops + len(s.op_ids) > hw.max_ops_per_txn_chunk:
            txn_chunks.append(cur_chunk)
            cur_chunk = []
            cur_ops = 0
        cur_chunk.append(s.step_id)
        cur_ops += len(s.op_ids)
    if cur_chunk:
        txn_chunks.append(cur_chunk)

    est_dispatch_ms = len(txn_chunks) * hw.dispatch_overhead_ms
    est_ctrl_ms = len(ordered_nodes) * hw.per_op_ctrl_overhead_ms
    est_total_npu_ms = est_exec_ms + est_dispatch_ms + est_ctrl_ms
    reduction_pct = 100.0 * (1.0 - total_ddr_act / max(1, naive_ddr_act_bytes))

    compile_time_s = time.perf_counter() - t0
    return ExecutionPlan(
        model_name=graph.model_name,
        target=hw.name,
        precision=prec,
        compile_time_s=round(compile_time_s, 3),
        num_ops=len(ordered_nodes),
        num_super_ops=len(super_ops),
        num_txn_chunks=len(txn_chunks),
        txn_chunks=txn_chunks,
        placements=placements,
        super_ops=super_ops,
        weight_allocs=weight_allocs,
        total_macs=graph.total_macs(),
        total_weight_bytes=wt_bo_cursor,
        ddr_act_arena_bytes=ddr_act_arena_bytes,
        ddr_wt_bo_bytes=wt_bo_cursor,
        peak_l2_per_col_bytes=peak_l2_col,
        peak_l1_per_core_bytes=peak_l1_core,
        peak_memtile_bds=peak_mem_bds,
        peak_shimtile_bds=peak_shim_bds,
        naive_ddr_act_bytes=naive_ddr_act_bytes,
        planned_ddr_act_bytes=total_ddr_act,
        ddr_act_reduction_pct=round(reduction_pct, 2),
        planned_ddr_wt_bytes=total_ddr_wt,
        est_compute_ms=round(est_compute_ms, 3),
        est_ddr_dma_ms=round(est_ddr_dma_ms, 3),
        est_exec_ms=round(est_exec_ms, 3),
        est_dispatch_ms=round(est_dispatch_ms, 3),
        est_ctrl_ms=round(est_ctrl_ms, 3),
        est_total_npu_ms=round(est_total_npu_ms, 3),
    )
