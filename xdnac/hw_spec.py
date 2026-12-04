# SPDX-License-Identifier: Apache-2.0
"""Hardware specification and silicon-calibrated cost model for AMD XDNA1 (npu1_4col)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


def align_up(value: int, align: int) -> int:
    if align <= 1:
        return value
    return ((value + align - 1) // align) * align


@dataclass(frozen=True)
class PrecisionProfile:
    name: str
    act_bytes: int               # bytes per activation element in SRAM/DDR
    wt_bytes: int                # bytes per weight element in SRAM/DDR
    acc_bytes: int               # accumulator width in registers/scratch
    mac_m: int                   # native AIE2 ukernel M granularity per core
    mac_k: int                   # native AIE2 ukernel K granularity per core
    mac_n: int                   # native AIE2 ukernel N granularity per core
    sustained_tops: float        # Phase-2 silicon-calibrated sustained TOPS (16 cores, default clock)
    # Efficiency multiplier for non-GEMM 3x3/5x5 im2col or grouped convs vs pure 1x1 GEMM
    conv_kxk_efficiency: float = 0.78
    dwconv_efficiency: float = 0.25

    @property
    def sustained_gmac_per_s(self) -> float:
        # 1 MAC = 2 OPS
        return (self.sustained_tops * 1e3) / 2.0


@dataclass(frozen=True)
class Npu1HardwareSpec:
    """Exact hardware resource budgets for AMD Ryzen 7 8845HS XDNA1 (Phoenix/HawkPoint npu1_4col)."""
    name: str = "npu1_4col"
    num_cols: int = 4
    compute_rows: int = 4

    # Core L1 Data Memory (64 KB physical; 8 KB reserved for stack, SiLU LUT, requant params)
    core_l1_total_bytes: int = 64 * 1024
    core_l1_reserved_bytes: int = 8 * 1024
    core_l1_usable_bytes: int = 56 * 1024

    # Core Program Memory (16 KB physical; 2 KB safety margin)
    core_pm_total_bytes: int = 16 * 1024
    core_pm_usable_bytes: int = 14 * 1024

    # MemTile L2 SRAM (4 x 512 KB = 2.0 MB total)
    memtile_l2_bytes: int = 512 * 1024
    memtile_max_bds: int = 48
    memtile_dma_channels: int = 6
    memtile_locks: int = 64

    # ShimTile DMA (4 x 2 MM2S + 2 S2MM)
    shimtile_max_bds: int = 16
    shimtile_mm2s_channels: int = 2
    shimtile_s2mm_channels: int = 2

    # Alignment requirements
    vector_align_bytes: int = 32   # 256-bit AIE2 vector load/store alignment
    ddr_align_bytes: int = 64      # 64-byte cacheline / ShimDMA alignment

    # Calibrated bandwidths and latencies (Ryzen 7 8845HS default power mode, FW 1.5.2.380)
    ddr_bw_gb_s: float = 24.0              # Conservative sustained ShimDMA <-> DDR5 bandwidth
    l2_noc_bw_gb_s: float = 48.0           # Conservative sustained MemTile <-> Core L1 bandwidth
    dispatch_overhead_ms: float = 0.39     # Measured persistent 1-PDI ERT_START_CU launch overhead
    per_op_ctrl_overhead_ms: float = 0.008 # On-chip BD/lock reconfiguration per op inside a chunk
    max_ops_per_txn_chunk: int = 64        # Max ops packed into one ERT_START_CU transaction buffer
    host_bo_sync_bw_gb_s: float = 12.0     # Measured host CPU <-> DMA BO memcpy (Phase 2: ~3.2ms/36MB)

    precisions: Dict[str, PrecisionProfile] = field(default_factory=lambda: {
        # Measured Phase 2: INT8 2.26 TOPS, W8A16 1.67 TOPS, BF16 0.94 TFLOPS (default power mode)
        "w8a8": PrecisionProfile(
            name="w8a8", act_bytes=1, wt_bytes=1, acc_bytes=4,
            mac_m=4, mac_k=8, mac_n=8, sustained_tops=2.26,
            conv_kxk_efficiency=0.78, dwconv_efficiency=0.25,
        ),
        "w8a16": PrecisionProfile(
            name="w8a16", act_bytes=2, wt_bytes=1, acc_bytes=4,
            mac_m=4, mac_k=4, mac_n=8, sustained_tops=1.67,
            conv_kxk_efficiency=0.78, dwconv_efficiency=0.25,
        ),
        "bf16": PrecisionProfile(
            name="bf16", act_bytes=2, wt_bytes=2, acc_bytes=4,
            mac_m=4, mac_k=8, mac_n=4, sustained_tops=0.94,
            conv_kxk_efficiency=0.80, dwconv_efficiency=0.25,
        ),
    })

    @property
    def num_cores(self) -> int:
        return self.num_cols * self.compute_rows

    @property
    def total_l2_bytes(self) -> int:
        return self.num_cols * self.memtile_l2_bytes

    @property
    def total_l1_usable_bytes(self) -> int:
        return self.num_cores * self.core_l1_usable_bytes

    def get_precision(self, precision: str) -> PrecisionProfile:
        key = precision.lower()
        if key not in self.precisions:
            raise ValueError(f"Unsupported precision '{precision}'. Expected one of {list(self.precisions)}")
        return self.precisions[key]

    def estimate_gemm_ms(
        self,
        M: int,
        K: int,
        N: int,
        precision: str,
        include_dispatch: bool = True,
        include_host_copy: bool = False,
    ) -> Dict[str, float]:
        """
        Silicon-calibrated analytical cost model for a standalone GEMM [M, K] x [K, N] -> [M, N].
        Used both by the Phase 3 tiler and for Gate 3 calibration against Phase 2 benchmarks.
        """
        prof = self.get_precision(precision)
        macs = M * K * N
        # Utilization penalty when M or N don't cleanly fill 4x4=16 cores at native tile granularity
        m_tiles = max(1, (M + prof.mac_m * self.compute_rows - 1) // (prof.mac_m * self.compute_rows))
        n_tiles = max(1, (N + prof.mac_n * self.num_cols - 1) // (prof.mac_n * self.num_cols))
        m_padded = m_tiles * prof.mac_m * self.compute_rows
        n_padded = n_tiles * prof.mac_n * self.num_cols
        k_padded = align_up(K, prof.mac_k)
        pad_eff = (M * K * N) / max(1, m_padded * k_padded * n_padded)

        # Small-K pipeline fill/drain penalty (software pipelining ramps over ~8 K-iterations)
        k_iters = max(1.0, K / (prof.mac_k * 4.0))
        pipe_eff = k_iters / (k_iters + 1.2)
        eff = max(0.15, pad_eff * pipe_eff)

        compute_ms = (macs / (prof.sustained_gmac_per_s * 1e6)) / eff

        # DDR5 traffic (assuming tiled weight reuse across M or activation reuse across N)
        bytes_a = M * K * prof.act_bytes
        bytes_b = K * N * prof.wt_bytes
        bytes_c = M * N * prof.act_bytes
        # If weights + tile fit in 2 MB L2, weights are read once from DDR5; otherwise streamed per M-strip
        l2_cap = self.total_l2_bytes * 0.75
        wt_passes = 1 if bytes_b <= l2_cap else max(1, int(round((bytes_a + bytes_b) / l2_cap)))
        ddr_bytes = bytes_a + bytes_b * wt_passes + bytes_c
        ddr_dma_ms = (ddr_bytes / (self.ddr_bw_gb_s * 1e6))

        # L2 <-> L1 NoC streaming (inputs + weights + output)
        l2_bytes = bytes_a + bytes_b + bytes_c
        l2_dma_ms = (l2_bytes / (self.l2_noc_bw_gb_s * 1e6))

        # Double-buffered execution overlaps compute with DMA; residual non-overlapped tail ~10%
        exec_ms = max(compute_ms, ddr_dma_ms, l2_dma_ms) + 0.08 * min(compute_ms, ddr_dma_ms)
        dispatch_ms = self.dispatch_overhead_ms if include_dispatch else 0.0
        host_ms = ((bytes_a + bytes_b + bytes_c) / (self.host_bo_sync_bw_gb_s * 1e6)) if include_host_copy else 0.0

        return {
            "compute_ms": compute_ms,
            "ddr_dma_ms": ddr_dma_ms,
            "l2_dma_ms": l2_dma_ms,
            "exec_ms": exec_ms,
            "dispatch_ms": dispatch_ms,
            "host_copy_ms": host_ms,
            "total_ms": exec_ms + dispatch_ms + host_ms,
            "ddr_bytes": ddr_bytes,
            "efficiency": eff,
        }


DEFAULT_NPU1_SPEC = Npu1HardwareSpec()
