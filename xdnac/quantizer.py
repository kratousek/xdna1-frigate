# SPDX-License-Identifier: Apache-2.0
"""Static PTQ Quantizer for XDNA-IR: BF16, W8A16, and pure INT8 (W8A8) with exact AIE2 srs & SiLU LUT."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Tuple
import numpy as np

from .ir import OpNode, QuantSpec, TensorSpec, XdnaGraph
from .ref_sim import run_npu_graph_fp32_with_trace


def encode_aie2_srs_multiplier(real_mult: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode positive floating-point multipliers into exact AIE2 integer (mult_i32, shift_u8) pairs:
        real_mult ≈ mult_i32 / (2 ** shift)
    with mult_i32 in [2^29, 2^30 - 1] (signed 31-bit safe for int64 multiply-shift).
    """
    rm = np.asarray(real_mult, dtype=np.float64)
    mult = np.zeros(rm.shape, dtype=np.int32)
    shift = np.zeros(rm.shape, dtype=np.int32)
    for idx in np.ndindex(rm.shape):
        v = float(rm[idx])
        if v <= 0.0:
            mult[idx] = 0
            shift[idx] = 0
            continue
        # Find integer shift s such that 0.5 <= v * 2^s_exp < 1.0 -> mult = round(v * 2^(s_exp + 30))
        mant, exp = math.frexp(v)  # v = mant * 2^exp, mant in [0.5, 1.0)
        q = int(round(mant * (1 << 30)))
        s = 30 - exp
        if q == (1 << 30):
            q >>= 1
            s -= 1
        # Clamp shift >= 0
        if s < 0:
            q = min((1 << 31) - 1, q << (-s))
            s = 0
        mult[idx] = q
        shift[idx] = s
    return mult, shift


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def build_silu_lut_i8(s_pre: float, s_out: float) -> np.ndarray:
    """256-entry int8 LUT mapping q_pre in [-128..127] -> q_out in [-127..127]."""
    q_in = np.arange(-128, 128, dtype=np.float64)
    y = _silu_f64(q_in * s_pre)
    q_out = np.clip(np.round(y / max(s_out, 1e-12)), -127, 127).astype(np.int8)
    return q_out


def build_silu_lut_i16_pwl(s_pre: float, s_out: float) -> np.ndarray:
    """
    257-entry int16 piecewise-linear LUT over q_pre in [-32768..32768] (step 256).
    AIE2 computes exact integer interpolation: y0 + (((y1 - y0) * frac) >> 8).
    """
    pts = np.arange(-32768, 32769, 256, dtype=np.float64)  # 257 knots
    y = _silu_f64(pts * s_pre)
    q_out = np.clip(np.round(y / max(s_out, 1e-12)), -32767, 32767).astype(np.int16)
    return q_out


def quantize_graph(
    graph_fp32: XdnaGraph,
    weights_fp32: Dict[str, np.ndarray],
    calib_inputs_nhwc: List[np.ndarray],
    precision: str = "w8a8",
    percentile: float = 99.99,
    keep_outputs_int16: bool = True,
    unify_concat_scales: bool = True,
) -> Tuple[XdnaGraph, Dict[str, np.ndarray]]:
    """
    Quantize an FP32 XDNA-IR graph to:
      - "bf16"  : BF16 inputs/weights, FP32 accumulation (matches AIE2 aie::mmul<4,8,4,bf16,bf16>)
      - "w8a16" : INT8 per-channel weights x INT16 activations (AIE2 native int8xint16 MAC + PWL SiLU LUT)
      - "w8a8"  : INT8 per-channel weights x INT8 activations (pure INT8 + AIE2 srs + 256B SiLU LUT;
                  optional INT16 output heads for bounding-box precision)
    """
    assert precision in ("fp32", "bf16", "w8a16", "w8a8"), f"Unsupported precision: {precision}"
    g = copy.deepcopy(graph_fp32)
    w = {k: v.copy() for k, v in weights_fp32.items()}
    g.precision = precision

    if precision == "fp32":
        return g, w

    if precision == "bf16":
        import ml_dtypes
        for t in g.tensors.values():
            t.quant = QuantSpec(dtype="bf16", scale=1.0)
        for n in g.nodes:
            n.quant = QuantSpec(dtype="bf16", scale=1.0)
            if n.weight_key is not None:
                w[n.weight_key] = w[n.weight_key].astype(ml_dtypes.bfloat16).astype(np.float32)
        return g, w

    # --- Static PTQ calibration for w8a8 / w8a16 ---
    # Collect activation ranges for every tensor AND every Conv pre-activation tensor
    absmax_obs: Dict[str, List[float]] = {}
    pre_act_obs: Dict[int, List[float]] = {}

    # Identify sensitive head tensors: NPU graph outputs + direct producers feeding output Concat
    sensitive_int16 = set(g.outputs)
    if keep_outputs_int16:
        for n in g.nodes:
            if n.outputs[0] in sensitive_int16 and n.op_type == "CONCAT":
                sensitive_int16.update(n.inputs)

    # Track positive max for pre-SiLU (since SiLU(x) ≈ 0 for x < -8, wasting LUT range on -100 destroys precision!)
    pre_pos_obs: Dict[int, List[float]] = {}
    eff_pct = 100.0 if precision == "w8a16" else max(percentile, 99.998)
    absmax_obs.clear()
    pre_act_obs.clear()
    for x_nhwc in calib_inputs_nhwc:
        t_map, pre_map = run_npu_graph_fp32_with_trace(g, w, x_nhwc)
        for tname, arr in t_map.items():
            a = np.abs(arr).ravel()
            p = 100.0 if (tname in sensitive_int16 or eff_pct >= 100.0) else eff_pct
            val = float(np.max(a)) if p >= 100.0 else (float(np.percentile(a, p)) if a.size > 0 else 1.0)
            absmax_obs.setdefault(tname, []).append(val)
        for nid, arr in pre_map.items():
            a = np.abs(arr).ravel()
            pos_val = float(np.max(arr)) if arr.size > 0 else 1.0
            pre_pos_obs.setdefault(nid, []).append(max(pos_val, 8.0))
            val = float(np.max(a)) if eff_pct >= 100.0 else (float(np.percentile(a, eff_pct)) if a.size > 0 else 1.0)
            pre_act_obs.setdefault(nid, []).append(val)

    def get_absmax(vals: List[float]) -> float:
        m = max(vals) if vals else 1.0
        return max(m, 1e-6)

    act_bits = 16 if precision == "w8a16" else 8
    act_qmax = 32767 if act_bits == 16 else 127
    act_dtype = "int16" if act_bits == 16 else "int8"

    output_set = sensitive_int16
    # Assign per-tensor activation scales
    for tname, tspec in g.tensors.items():
        amax = get_absmax(absmax_obs.get(tname, [1.0]))
        if keep_outputs_int16 and tname in sensitive_int16:
            tspec.quant = QuantSpec(dtype="int16", scale=amax / 32767.0, qmin=-32767, qmax=32767)
        else:
            tspec.quant = QuantSpec(dtype=act_dtype, scale=amax / float(act_qmax), qmin=-act_qmax, qmax=act_qmax)

    # Propagate shared scales across zero-copy layout ops (SLICE, MAXPOOL, UPSAMPLE_NEAREST)
    # so they require zero requantization in hardware!
    for n in g.nodes:
        if n.op_type in ("SLICE", "MAXPOOL", "UPSAMPLE_NEAREST"):
            in_q = g.tensors[n.inputs[0]].quant
            out_t = g.tensors[n.outputs[0]]
            if out_t.name not in output_set:
                out_t.quant = copy.deepcopy(in_q)

    # [xopt] Unify the scale of every CONCAT's inputs and output (and of the zero-copy ops attached to them), so a
    # concat is a pure copy and producers can write straight into the concat buffer through the shim DMA.
    if unify_concat_scales:
        parent: Dict[str, str] = {t: t for t in g.tensors}

        def find(t: str) -> str:
            while parent[t] != t:
                parent[t] = parent[parent[t]]
                t = parent[t]
            return t

        for n in g.nodes:
            if n.op_type in ("CONCAT", "SLICE", "MAXPOOL", "UPSAMPLE_NEAREST"):
                for t in list(n.inputs):
                    parent[find(t)] = find(n.outputs[0])
        cls_scale: Dict[str, float] = {}
        for t, ts in g.tensors.items():
            r = find(t)
            cls_scale[r] = max(cls_scale.get(r, 0.0), float(ts.quant.scale))
        for t, ts in g.tensors.items():
            ts.quant = copy.deepcopy(ts.quant)
            ts.quant.scale = cls_scale[find(t)]

    # Quantize every node's weights, biases, AIE2 srs multipliers, and activation LUTs
    for n in g.nodes:
        if n.op_type in ("CONV2D_NHWC", "DWCONV2D_NHWC"):
            s_in = g.tensors[n.inputs[0]].quant.scale
            out_q = g.tensors[n.outputs[0]].quant
            s_out = out_q.scale
            W_f = w[n.weight_key]  # [Co, kH, kW, Ci/g]
            b_f = w[n.bias_key]    # [Co]
            co = W_f.shape[0]

            # Per-channel symmetric INT8 weights [-127, 127]
            w_amax = np.max(np.abs(W_f.reshape(co, -1)), axis=1)
            w_amax = np.maximum(w_amax, 1e-8)
            s_w = (w_amax / 127.0).astype(np.float64)
            W_q = np.clip(np.round(W_f / s_w.reshape((-1, 1, 1, 1))), -127, 127).astype(np.int8)

            # Quantized int64 bias (AIE2 acc48/acc64 accumulator): b_q = round(b / (s_in * s_w))
            eff_scale = s_in * s_w  # float64[Co]
            b_q = np.round(b_f.astype(np.float64) / eff_scale).astype(np.int64)

            wq_key = f"wq_{n.id}"
            sw_key = f"sw_{n.id}"
            bq_key = f"bq_{n.id}"
            m_key = f"mult_{n.id}"
            sh_key = f"shift_{n.id}"
            w[wq_key] = W_q
            w[sw_key] = s_w.astype(np.float32)
            w[bq_key] = b_q

            act = n.attrs.get("activation", "NONE")
            lut_key = None
            s_pre = s_out

            if act == "SILU_LUT":
                # Focus SiLU LUT range on [-max_pos, +max_pos] where max_pos = max(8.0, observed_pos_max)
                # since SiLU(x) == 0 for all x < -8.0 (avoids wasting LUT resolution on -100 background!)
                pre_amax = get_absmax(pre_pos_obs.get(n.id, pre_act_obs.get(n.id, [8.0])))
                if out_q.dtype == "int16":
                    s_pre = pre_amax / 32767.0
                    lut = build_silu_lut_i16_pwl(s_pre, s_out)
                else:
                    s_pre = pre_amax / 127.0
                    lut = build_silu_lut_i8(s_pre, s_out)
                lut_key = f"lut_{n.id}"
                w[lut_key] = lut
                real_mult = eff_scale / s_pre
            else:
                real_mult = eff_scale / s_out

            mult_i32, shift_i32 = encode_aie2_srs_multiplier(real_mult)
            w[m_key] = mult_i32
            w[sh_key] = shift_i32

            n.weight_q_key = wq_key
            n.quant = QuantSpec(
                dtype=out_q.dtype,
                scale=s_out,
                qmin=out_q.qmin,
                qmax=out_q.qmax,
                per_channel_scale_key=sw_key,
                mult_key=m_key,
                shift_key=sh_key,
                bias_q_key=bq_key,
                act_lut_key=lut_key,
                act_lut_scale=s_pre,
            )

        elif n.op_type == "ADD":
            # Integer rescaled Add: out_q = srs(a_q * m_a) + srs(b_q * m_b)
            s_a = g.tensors[n.inputs[0]].quant.scale
            s_b = g.tensors[n.inputs[1]].quant.scale
            out_q = g.tensors[n.outputs[0]].quant
            m_arr, sh_arr = encode_aie2_srs_multiplier(np.array([s_a / out_q.scale, s_b / out_q.scale]))
            m_key, sh_key = f"mult_{n.id}", f"shift_{n.id}"
            w[m_key] = m_arr
            w[sh_key] = sh_arr
            n.quant = QuantSpec(dtype=out_q.dtype, scale=out_q.scale, qmin=out_q.qmin, qmax=out_q.qmax, mult_key=m_key, shift_key=sh_key)

        elif n.op_type == "CONCAT":
            # Integer rescaling of each branch to unified output scale
            out_q = g.tensors[n.outputs[0]].quant
            ratios = np.array([g.tensors[inp].quant.scale / out_q.scale for inp in n.inputs], dtype=np.float64)
            m_arr, sh_arr = encode_aie2_srs_multiplier(ratios)
            m_key, sh_key = f"mult_{n.id}", f"shift_{n.id}"
            w[m_key] = m_arr
            w[sh_key] = sh_arr
            n.quant = QuantSpec(dtype=out_q.dtype, scale=out_q.scale, qmin=out_q.qmin, qmax=out_q.qmax, mult_key=m_key, shift_key=sh_key)

        elif n.op_type == "AVGPOOL":
            # Integer avgpool: sum / (kH*kW) rescaled to out_q.scale via single srs multiplier
            s_in = g.tensors[n.inputs[0]].quant.scale
            out_q = g.tensors[n.outputs[0]].quant
            kh, kw = n.attrs["kernel_shape"]
            m_arr, sh_arr = encode_aie2_srs_multiplier(np.array([s_in / (kh * kw * out_q.scale)], dtype=np.float64))
            m_key, sh_key = f"mult_{n.id}", f"shift_{n.id}"
            w[m_key] = m_arr
            w[sh_key] = sh_arr
            n.quant = QuantSpec(dtype=out_q.dtype, scale=out_q.scale, qmin=out_q.qmin, qmax=out_q.qmax, mult_key=m_key, shift_key=sh_key)

        else:
            out_q = g.tensors[n.outputs[0]].quant
            n.quant = copy.deepcopy(out_q)

    # [xopt] engines without the SiLU table (v9): the polynomial activation is the reference
    from . import codegen as _cg
    if precision == "w8a16" and _cg.ENGINE.get("poly"):
        from .silu_poly import attach as _attach_poly
        _attach_poly(g, w, deg=int(_cg.ENGINE["poly"]))
    return g, w
