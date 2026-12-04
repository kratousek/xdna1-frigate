# SPDX-License-Identifier: Apache-2.0
"""XDNA-IR: Hardware-aligned NHWC graph IR for AMD XDNA1 (npu1_4col)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def pad_channels(c: int, align: int = 8) -> int:
    return ((c + align - 1) // align) * align


@dataclass
class QuantSpec:
    """Exact AIE2 fixed-point quantization metadata for a tensor or op."""
    dtype: str = "fp32"          # "fp32" | "bf16" | "int8" | "int16"
    scale: float = 1.0           # symmetric scale: real_val ≈ q_val * scale
    zero_point: int = 0          # always 0 for symmetric AIE2 quantization
    qmin: int = -127
    qmax: int = 127
    # Optional per-channel scales (saved by key in weights .npz)
    per_channel_scale_key: Optional[str] = None
    # Exact AIE2 srs requantization: out_q = clip(round((acc * mult) >> shift), qmin, qmax)
    mult_key: Optional[str] = None      # int32[C_out] in .npz
    shift_key: Optional[str] = None     # uint8[C_out] or int32[C_out] in .npz
    bias_q_key: Optional[str] = None    # int32[C_out] quantized bias in .npz
    # Precomputed activation LUT (e.g. SiLU_LUT: int8[256] or int16[512] in .npz)
    act_lut_key: Optional[str] = None
    act_lut_scale: float = 1.0          # scale of input entering LUT


@dataclass
class TensorSpec:
    name: str
    shape_nhwc: List[int]               # [N, H, W, C] (or lower rank if not 4D)
    c_orig: int = 0                     # original unpadded channel count
    c_pad: int = 0                      # 8-channel aligned count for AIE2 DMA/MAC
    quant: QuantSpec = field(default_factory=QuantSpec)


@dataclass
class OpNode:
    id: int
    name: str
    op_type: str                        # CONV2D_NHWC, DWCONV2D_NHWC, ADD, CONCAT, SLICE, MAXPOOL, AVGPOOL, UPSAMPLE_NEAREST, MATMUL
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, Any] = field(default_factory=dict)
    # Weight/bias keys inside the companion weights dict / .npz
    weight_key: Optional[str] = None    # FP32 OHWI (or quantized int8 OHWI)
    bias_key: Optional[str] = None      # FP32 [C_out]
    weight_q_key: Optional[str] = None  # INT8 OHWI (C_in padded to multiple of 8 when groups==1)
    quant: QuantSpec = field(default_factory=QuantSpec)
    macs: int = 0
    is_pointwise_gemm: bool = False


@dataclass
class XdnaGraph:
    model_name: str
    target: str = "npu1_4col"
    precision: str = "fp32"             # "fp32" | "bf16" | "w8a16" | "w8a8"
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    # Mapping of NPU graph outputs back to NCHW names consumed by cpu_tail.onnx
    tail_input_names: List[str] = field(default_factory=list)
    cpu_tail_onnx_path: Optional[str] = None
    tensors: Dict[str, TensorSpec] = field(default_factory=dict)
    nodes: List[OpNode] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def total_macs(self) -> int:
        return sum(n.macs for n in self.nodes)

    def summary(self) -> str:
        op_counts: Dict[str, int] = {}
        pw_count = 0
        for n in self.nodes:
            op_counts[n.op_type] = op_counts.get(n.op_type, 0) + 1
            if n.is_pointwise_gemm:
                pw_count += 1
        lines = [
            f"XDNA-IR Graph: {self.model_name} (target={self.target}, precision={self.precision})",
            f"  NPU ops: {len(self.nodes)} total ({pw_count} pointwise 1x1 GEMMs), Total MACs: {self.total_macs()/1e9:.3f} GMACs",
            f"  Op breakdown: {dict(sorted(op_counts.items(), key=lambda x: -x[1]))}",
            f"  Inputs (NHWC): {[(k, self.tensors[k].shape_nhwc) for k in self.inputs]}",
            f"  Outputs (NHWC -> CPU tail): {[(k, self.tensors[k].shape_nhwc) for k in self.outputs]}",
        ]
        if self.stats:
            lines.append(f"  Coverage stats: {self.stats}")
        return "\n".join(lines)

    def save(self, prefix_path: str, weights: Dict[str, np.ndarray]) -> Tuple[str, str]:
        """Serialize graph IR to <prefix>.xdna.json and weights to <prefix>.xdna.npz."""
        os.makedirs(os.path.dirname(os.path.abspath(prefix_path)), exist_ok=True)
        json_path = f"{prefix_path}.xdna.json"
        npz_path = f"{prefix_path}.xdna.npz"
        payload = {
            "model_name": self.model_name,
            "target": self.target,
            "precision": self.precision,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "tail_input_names": self.tail_input_names,
            "cpu_tail_onnx_path": self.cpu_tail_onnx_path,
            "stats": self.stats,
            "tensors": {k: asdict(v) for k, v in self.tensors.items()},
            "nodes": [asdict(n) for n in self.nodes],
        }
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        np.savez(npz_path, **weights)
        return json_path, npz_path

    @classmethod
    def load(cls, prefix_path: str) -> Tuple["XdnaGraph", Dict[str, np.ndarray]]:
        json_path = f"{prefix_path}.xdna.json"
        npz_path = f"{prefix_path}.xdna.npz"
        with open(json_path, "r") as f:
            d = json.load(f)
        tensors = {}
        for k, td in d["tensors"].items():
            q = QuantSpec(**td["quant"])
            tensors[k] = TensorSpec(
                name=td["name"],
                shape_nhwc=td["shape_nhwc"],
                c_orig=td["c_orig"],
                c_pad=td["c_pad"],
                quant=q,
            )
        nodes = []
        for nd in d["nodes"]:
            q = QuantSpec(**nd["quant"])
            nd2 = dict(nd)
            nd2["quant"] = q
            nodes.append(OpNode(**nd2))
        g = cls(
            model_name=d["model_name"],
            target=d["target"],
            precision=d["precision"],
            inputs=d["inputs"],
            outputs=d["outputs"],
            tail_input_names=d["tail_input_names"],
            cpu_tail_onnx_path=d["cpu_tail_onnx_path"],
            tensors=tensors,
            nodes=nodes,
            stats=d.get("stats", {}),
        )
        wfile = np.load(npz_path)
        weights = {k: wfile[k] for k in wfile.files}
        return g, weights
