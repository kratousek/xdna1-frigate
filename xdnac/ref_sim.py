# SPDX-License-Identifier: Apache-2.0
"""xdna-ref-sim: Bit-Exact Golden Reference Emulator for XDNA-IR (FP32, BF16, W8A16, W8A8 INT8)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import onnxruntime as ort

from .ir import OpNode, XdnaGraph


def _aie2_srs_mul_shift(acc: np.ndarray, mult_i32: np.ndarray, shift_i32: np.ndarray) -> np.ndarray:
    """
    Bit-exact integer emulation of AIE2 fixed-point scaling (round-half-up / nearest):
        out = round((int64(acc) * int64(mult_i32)) / 2^shift)
    Supports scalar or per-channel [C] mult/shift broadcasting over NHWC.
    """
    a64 = acc.astype(np.int64)
    m64 = mult_i32.astype(np.int64)
    s64 = shift_i32.astype(np.int64)
    prod = a64 * m64
    # Signed rounding toward nearest (add half-lsb with sign)
    half = np.where(s64 > 0, np.int64(1) << np.maximum(s64 - 1, 0), np.int64(0))
    rounded = np.where(prod >= 0, prod + half, prod - half)
    # Arithmetic shift toward zero for symmetric sign behavior
    sign = np.where(rounded >= 0, np.int64(1), np.int64(-1))
    mag = np.abs(rounded) >> s64
    return (sign * mag).astype(np.int32)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


def _apply_silu_lut_i16_pwl(q_pre: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Pure integer piecewise-linear LUT lookup on int16 q_pre in [-32768..32767]."""
    u = q_pre.astype(np.int32) + 32768  # [0..65535]
    idx = np.clip(u >> 8, 0, 255)
    frac = u & 255
    y0 = lut[idx].astype(np.int32)
    y1 = lut[idx + 1].astype(np.int32)
    out = y0 + (((y1 - y0) * frac + 128) >> 8)
    return np.clip(out, -32767, 32767).astype(np.int16)


def _conv2d_nhwc_impl(
    x: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    strides: List[int],
    pads: List[int],
    groups: int,
    integer_mode: bool,
) -> np.ndarray:
    """
    Exact NHWC Conv2D (supports groups=1, groups=4, and depthwise groups=C_in).
    x: [1, H, W, C_in] (float32 or int32)
    W: [C_out, kH, kW, C_in/g] (float32 or int32)
    b: [C_out] (float32 or int32)
    Returns [1, OH, OW, C_out] in float32 (or int32 if integer_mode).
    """
    N, H, W_in, C_in = x.shape
    C_out, kH, kW, C_in_g = W.shape
    sH, sW = strides
    pT, pL, pB, pR = pads
    if pT or pL or pB or pR:
        xp = np.pad(x, ((0, 0), (pT, pB), (pL, pR), (0, 0)), mode="constant", constant_values=0)
    else:
        xp = x

    # Fast path for 1x1 stride 1 groups 1 (pure GEMM!)
    if kH == 1 and kW == 1 and sH == 1 and sW == 1 and groups == 1 and not (pT or pL or pB or pR):
        if integer_mode:
            x2d = xp.reshape(-1, C_in).astype(np.int64)
            w2d = W.reshape(C_out, C_in).T.astype(np.int64)
            out = (x2d @ w2d + b.astype(np.int64))
        else:
            x2d = xp.reshape(-1, C_in).astype(np.float32)
            w2d = W.reshape(C_out, C_in).T.astype(np.float32)
            out = (x2d @ w2d + b).astype(np.float32)
        return out.reshape(N, H, W_in, C_out)

    # Extract sliding windows: (N, OH, OW, kH, kW, C_in)
    win = np.lib.stride_tricks.sliding_window_view(xp, (kH, kW), axis=(1, 2))
    # win shape is (N, H_p - kH + 1, W_p - kW + 1, C_in, kH, kW)
    win = win[:, ::sH, ::sW, :, :, :]
    OH, OW = win.shape[1], win.shape[2]
    # Reorder to (N, OH, OW, kH, kW, C_in)
    win = np.transpose(win, (0, 1, 2, 4, 5, 3))

    if groups == 1:
        col = win.reshape(N * OH * OW, kH * kW * C_in)
        w2d = W.reshape(C_out, kH * kW * C_in).T
        if integer_mode:
            out = (col.astype(np.int64) @ w2d.astype(np.int64) + b.astype(np.int64))
        else:
            out = (col.astype(np.float32) @ w2d.astype(np.float32) + b).astype(np.float32)
        return out.reshape(N, OH, OW, C_out)

    # Grouped / Depthwise convolution (e.g. groups=4 in YOLOv9 cv2 head, or groups=C_in in MobileNet)
    co_g = C_out // groups
    out_dtype = np.int64 if integer_mode else np.float32
    out = np.empty((N * OH * OW, C_out), dtype=out_dtype)
    for g_idx in range(groups):
        c0 = g_idx * C_in_g
        c1 = c0 + C_in_g
        o0 = g_idx * co_g
        o1 = o0 + co_g
        col_g = win[..., c0:c1].reshape(N * OH * OW, kH * kW * C_in_g)
        w_g = W[o0:o1].reshape(co_g, kH * kW * C_in_g).T
        if integer_mode:
            out[:, o0:o1] = (col_g.astype(np.int64) @ w_g.astype(np.int64) + b[o0:o1].astype(np.int64))
        else:
            out[:, o0:o1] = (col_g.astype(np.float32) @ w_g.astype(np.float32) + b[o0:o1]).astype(np.float32)
    return out.reshape(N, OH, OW, C_out)


def _pool_nhwc_impl(x: np.ndarray, mode: str, kshape: List[int], strides: List[int], pads: List[int], count_include_pad: int) -> np.ndarray:
    kH, kW = kshape
    sH, sW = strides
    pT, pL, pB, pR = pads
    if mode == "MAXPOOL":
        fill = -np.inf if np.issubdtype(x.dtype, np.floating) else np.iinfo(x.dtype).min
        xp = np.pad(x, ((0, 0), (pT, pB), (pL, pR), (0, 0)), mode="constant", constant_values=fill) if any(pads) else x
        win = np.lib.stride_tricks.sliding_window_view(xp, (kH, kW), axis=(1, 2))[:, ::sH, ::sW, :, :, :]
        return np.max(win, axis=(4, 5))
    else:  # AVGPOOL
        xp = np.pad(x, ((0, 0), (pT, pB), (pL, pR), (0, 0)), mode="constant", constant_values=0) if any(pads) else x
        win = np.lib.stride_tricks.sliding_window_view(xp, (kH, kW), axis=(1, 2))[:, ::sH, ::sW, :, :, :]
        if np.issubdtype(x.dtype, np.floating):
            if count_include_pad or not any(pads):
                return np.mean(win, axis=(4, 5)).astype(np.float32)
            # Exclude zero-padded positions from divisor (ONNX default count_include_pad=0)
            ones = np.ones((1, x.shape[1], x.shape[2], 1), dtype=np.float32)
            op = np.pad(ones, ((0, 0), (pT, pB), (pL, pR), (0, 0)), mode="constant", constant_values=0)
            owin = np.lib.stride_tricks.sliding_window_view(op, (kH, kW), axis=(1, 2))[:, ::sH, ::sW, :, :, :]
            denom = np.maximum(np.sum(owin, axis=(4, 5)), 1.0)
            return (np.sum(win, axis=(4, 5)) / denom).astype(np.float32)
        else:
            # Return integer sum (caller applies AIE2 srs multiplier 1/(kH*kW))
            return np.sum(win.astype(np.int32), axis=(4, 5))


def _slice_nhwc(x: np.ndarray, attrs: Dict) -> np.ndarray:
    sl = [slice(None)] * x.ndim
    for st, en, ax, step in zip(attrs["starts"], attrs["ends"], attrs["axes"], attrs["steps"]):
        sl[ax] = slice(st, en, step)
    return np.ascontiguousarray(x[tuple(sl)])


def run_npu_graph_fp32_with_trace(
    graph: XdnaGraph, weights: Dict[str, np.ndarray], x_nhwc: np.ndarray
) -> Tuple[Dict[str, np.ndarray], Dict[int, np.ndarray]]:
    """Run FP32 NHWC graph returning all tensor activations and Conv pre-activations for PTQ calibration."""
    t_map: Dict[str, np.ndarray] = {graph.inputs[0]: x_nhwc.astype(np.float32)}
    pre_map: Dict[int, np.ndarray] = {}

    for n in graph.nodes:
        if n.op_type in ("CONV2D_NHWC", "DWCONV2D_NHWC"):
            x = t_map[n.inputs[0]]
            y = _conv2d_nhwc_impl(
                x, weights[n.weight_key], weights[n.bias_key],
                n.attrs["strides"], n.attrs["pads"], n.attrs["groups"],
                integer_mode=False,
            )
            pre_map[n.id] = y
            act = n.attrs.get("activation", "NONE")
            if act == "SILU_LUT":
                y = _silu_f32(y)
            elif act == "RELU":
                y = np.maximum(y, 0.0)
            elif act == "RELU6":
                y = np.clip(y, 0.0, 6.0)
            t_map[n.outputs[0]] = y
        elif n.op_type == "ADD":
            t_map[n.outputs[0]] = t_map[n.inputs[0]] + t_map[n.inputs[1]]
        elif n.op_type == "CONCAT":
            t_map[n.outputs[0]] = np.concatenate([t_map[i] for i in n.inputs], axis=n.attrs["axis"])
        elif n.op_type == "SLICE":
            t_map[n.outputs[0]] = _slice_nhwc(t_map[n.inputs[0]], n.attrs)
        elif n.op_type in ("MAXPOOL", "AVGPOOL"):
            t_map[n.outputs[0]] = _pool_nhwc_impl(
                t_map[n.inputs[0]], n.op_type, n.attrs["kernel_shape"], n.attrs["strides"], n.attrs["pads"],
                n.attrs.get("count_include_pad", 0),
            )
        elif n.op_type == "UPSAMPLE_NEAREST":
            x = t_map[n.inputs[0]]
            y = np.repeat(np.repeat(x, n.attrs["scale_h"], axis=1), n.attrs["scale_w"], axis=2)
            t_map[n.outputs[0]] = y
        else:
            raise NotImplementedError(n.op_type)
    return t_map, pre_map


class XdnaRefSim:
    """Bit-Exact Golden Reference Emulator executing XDNA-IR (NPU graph + optional CPU tail)."""

    def __init__(self, graph: XdnaGraph, weights: Dict[str, np.ndarray]):
        self.graph = graph
        self.weights = weights
        self.tail_sess: Optional[ort.InferenceSession] = None
        if graph.cpu_tail_onnx_path:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self.tail_sess = ort.InferenceSession(graph.cpu_tail_onnx_path, so, providers=["CPUExecutionProvider"])

    def _run_npu_bf16(self, x_nhwc: np.ndarray) -> Dict[str, np.ndarray]:
        import ml_dtypes
        to_bf16_f32 = lambda a: a.astype(ml_dtypes.bfloat16).astype(np.float32)
        t_map: Dict[str, np.ndarray] = {self.graph.inputs[0]: to_bf16_f32(x_nhwc)}
        for n in self.graph.nodes:
            if n.op_type in ("CONV2D_NHWC", "DWCONV2D_NHWC"):
                x = t_map[n.inputs[0]]
                y = _conv2d_nhwc_impl(
                    x, self.weights[n.weight_key], self.weights[n.bias_key],
                    n.attrs["strides"], n.attrs["pads"], n.attrs["groups"],
                    integer_mode=False,
                )
                act = n.attrs.get("activation", "NONE")
                if act == "SILU_LUT":
                    y = _silu_f32(y)
                elif act == "RELU":
                    y = np.maximum(y, 0.0)
                elif act == "RELU6":
                    y = np.clip(y, 0.0, 6.0)
                t_map[n.outputs[0]] = to_bf16_f32(y)
            elif n.op_type == "ADD":
                t_map[n.outputs[0]] = to_bf16_f32(t_map[n.inputs[0]] + t_map[n.inputs[1]])
            elif n.op_type == "CONCAT":
                t_map[n.outputs[0]] = np.concatenate([t_map[i] for i in n.inputs], axis=n.attrs["axis"])
            elif n.op_type == "SLICE":
                t_map[n.outputs[0]] = _slice_nhwc(t_map[n.inputs[0]], n.attrs)
            elif n.op_type in ("MAXPOOL", "AVGPOOL"):
                t_map[n.outputs[0]] = to_bf16_f32(_pool_nhwc_impl(
                    t_map[n.inputs[0]], n.op_type, n.attrs["kernel_shape"], n.attrs["strides"], n.attrs["pads"],
                    n.attrs.get("count_include_pad", 0),
                ))
            elif n.op_type == "UPSAMPLE_NEAREST":
                x = t_map[n.inputs[0]]
                t_map[n.outputs[0]] = np.repeat(np.repeat(x, n.attrs["scale_h"], axis=1), n.attrs["scale_w"], axis=2)
        return t_map

    def _run_npu_integer(self, x_nhwc: np.ndarray, hook=None, base=None, start: int = 0) -> Dict[str, np.ndarray]:
        """Pure integer execution (ZERO floating point inside the NPU graph!): exact AIE2 srs + LUT.
        [xopt] analysis only: hook(name, tensor) -> tensor replaces a tensor right after it is computed; base / start
        re-use the tensors of an earlier run for the nodes before index `start`."""
        inp_name = self.graph.inputs[0]
        inp_q = self.graph.tensors[inp_name].quant
        q_dtype = np.int16 if inp_q.dtype == "int16" else np.int8
        if base is not None:
            t_map: Dict[str, np.ndarray] = dict(base)
        else:
            x_q = np.clip(np.round(x_nhwc.astype(np.float64) / inp_q.scale), inp_q.qmin, inp_q.qmax).astype(q_dtype)
            t_map = {inp_name: x_q if hook is None else hook(inp_name, x_q)}

        for ni, n in enumerate(self.graph.nodes):
            if ni < start:
                continue
            out_q = self.graph.tensors[n.outputs[0]].quant
            out_np_dtype = np.int16 if out_q.dtype == "int16" else np.int8

            if n.op_type in ("CONV2D_NHWC", "DWCONV2D_NHWC"):
                x = t_map[n.inputs[0]]
                W_q = self.weights[n.weight_q_key]
                b_q = self.weights[n.quant.bias_q_key]
                acc = _conv2d_nhwc_impl(
                    x, W_q, b_q,
                    n.attrs["strides"], n.attrs["pads"], n.attrs["groups"],
                    integer_mode=True,
                )
                mult = self.weights[n.quant.mult_key]
                shift = self.weights[n.quant.shift_key]
                q_pre = _aie2_srs_mul_shift(acc, mult, shift)

                act = n.attrs.get("activation", "NONE")
                if act == "SILU_LUT":
                    if "silu_simd_c8" in n.attrs and out_q.dtype == "int16":
                        # Bit-exact emulation of AIE2 512-bit SIMD Zero-LUT SiLU (rnd_sym_inf)
                        c_p1, c_p2, c_cap, c_t0, c_t1, c_t2 = n.attrs["silu_simd_c8"][:6]
                        q = np.clip(q_pre, -32767, 32767).astype(np.int32)
                        t = np.abs(q)
                        t_2 = (t + 1) >> 1
                        t_4 = (t + 2) >> 2
                        t_8 = (t + 4) >> 3
                        t_16 = (t + 8) >> 4
                        t_64 = (t + 32) >> 6
                        peak = np.minimum(np.minimum(t_2, t_4 + c_p1), np.minimum(t_16 + c_p2, c_cap))
                        tail = np.maximum(np.maximum(0, c_t2 - t_64),
                                          np.maximum(c_t1 - (t_16 - t_64), c_t0 - (t_8 - t_64)))
                        y_q = np.clip(np.maximum(q, 0) - np.minimum(peak, tail), out_q.qmin, out_q.qmax).astype(np.int16)
                    elif n.attrs.get("act_poly_key") and out_q.dtype == "int16":
                        # [xopt] engine v9: table-free SiLU (relu - polynomial bump), see silu_poly.py
                        from .silu_poly import apply as _silu_poly_apply
                        y_q = _silu_poly_apply(np.clip(q_pre, -32768, 32767), self.weights[n.attrs["act_poly_key"]])
                    else:
                        lut = self.weights[n.quant.act_lut_key]
                        if out_q.dtype == "int16":
                            q_clamped = np.clip(q_pre, -32768, 32767).astype(np.int16)
                            y_q = _apply_silu_lut_i16_pwl(q_clamped, lut)
                        else:
                            q_idx = np.clip(q_pre, -128, 127) + 128
                            y_q = lut[q_idx]
                elif act == "RELU":
                    y_q = np.clip(np.maximum(q_pre, 0), 0, out_q.qmax).astype(out_np_dtype)
                elif act == "RELU6":
                    q6 = min(out_q.qmax, int(round(6.0 / out_q.scale)))
                    y_q = np.clip(q_pre, 0, q6).astype(out_np_dtype)
                else:
                    y_q = np.clip(q_pre, out_q.qmin, out_q.qmax).astype(out_np_dtype)
                t_map[n.outputs[0]] = y_q

            elif n.op_type == "ADD":
                m = self.weights[n.quant.mult_key]
                sh = self.weights[n.quant.shift_key]
                a_r = _aie2_srs_mul_shift(t_map[n.inputs[0]], m[0], sh[0])
                b_r = _aie2_srs_mul_shift(t_map[n.inputs[1]], m[1], sh[1])
                t_map[n.outputs[0]] = np.clip(a_r + b_r, out_q.qmin, out_q.qmax).astype(out_np_dtype)

            elif n.op_type == "CONCAT":
                m = self.weights[n.quant.mult_key]
                sh = self.weights[n.quant.shift_key]
                parts = []
                for idx_i, inp_name_i in enumerate(n.inputs):
                    in_s = self.graph.tensors[inp_name_i].quant.scale
                    if abs(in_s - out_q.scale) < 1e-12 and t_map[inp_name_i].dtype == out_np_dtype:
                        parts.append(t_map[inp_name_i])
                    else:
                        r = _aie2_srs_mul_shift(t_map[inp_name_i], m[idx_i], sh[idx_i])
                        parts.append(np.clip(r, out_q.qmin, out_q.qmax).astype(out_np_dtype))
                t_map[n.outputs[0]] = np.concatenate(parts, axis=n.attrs["axis"])

            elif n.op_type == "SLICE":
                t_map[n.outputs[0]] = _slice_nhwc(t_map[n.inputs[0]], n.attrs)

            elif n.op_type == "MAXPOOL":
                t_map[n.outputs[0]] = _pool_nhwc_impl(
                    t_map[n.inputs[0]], "MAXPOOL", n.attrs["kernel_shape"], n.attrs["strides"], n.attrs["pads"], 0
                )

            elif n.op_type == "AVGPOOL":
                s_sum = _pool_nhwc_impl(
                    t_map[n.inputs[0]], "AVGPOOL", n.attrs["kernel_shape"], n.attrs["strides"], n.attrs["pads"],
                    n.attrs.get("count_include_pad", 0),
                )
                m = self.weights[n.quant.mult_key][0]
                sh = self.weights[n.quant.shift_key][0]
                r = _aie2_srs_mul_shift(s_sum, m, sh)
                t_map[n.outputs[0]] = np.clip(r, out_q.qmin, out_q.qmax).astype(out_np_dtype)

            elif n.op_type == "UPSAMPLE_NEAREST":
                x = t_map[n.inputs[0]]
                t_map[n.outputs[0]] = np.repeat(np.repeat(x, n.attrs["scale_h"], axis=1), n.attrs["scale_w"], axis=2)

            else:
                raise NotImplementedError(n.op_type)

            if hook is not None:
                t_map[n.outputs[0]] = hook(n.outputs[0], t_map[n.outputs[0]])

        self.last_t_map = t_map   # [xopt] all integer tensors, for per-tensor comparison
        # Dequantize ONLY the NPU graph outputs entering the CPU tail (float32)
        out_f32: Dict[str, np.ndarray] = {}
        for o in self.graph.outputs:
            oq = self.graph.tensors[o].quant
            out_f32[o] = t_map[o].astype(np.float32) * float(oq.scale)
        return out_f32

    def run(self, x_nhwc_f32: np.ndarray) -> List[np.ndarray]:
        """Run complete model (NPU XDNA-IR graph in NHWC + CPU tail in NCHW)."""
        if self.graph.precision == "fp32":
            t_map, _ = run_npu_graph_fp32_with_trace(self.graph, self.weights, x_nhwc_f32)
            npu_outs = {o: t_map[o] for o in self.graph.outputs}
        elif self.graph.precision == "bf16":
            t_map = self._run_npu_bf16(x_nhwc_f32)
            npu_outs = {o: t_map[o] for o in self.graph.outputs}
        else:
            npu_outs = self._run_npu_integer(x_nhwc_f32)

        if self.tail_sess is None:
            return [np.transpose(npu_outs[o], (0, 3, 1, 2)) for o in self.graph.outputs]

        # Feed NPU outputs converted NHWC -> NCHW into cpu_tail.onnx
        feed = {}
        for npu_o, tail_i in zip(self.graph.outputs, self.graph.tail_input_names):
            arr = npu_outs[npu_o]
            feed[tail_i] = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)), dtype=np.float32)
        return self.tail_sess.run(None, feed)
