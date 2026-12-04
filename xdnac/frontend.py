# SPDX-License-Identifier: Apache-2.0
"""ONNX -> XDNA-IR Frontend: NCHW->NHWC canonicalizer, Conv+BN/SiLU fusion & NPU/CPU partitioner."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

from .ir import OpNode, QuantSpec, TensorSpec, XdnaGraph, pad_channels


def _get_attrs(node: onnx.NodeProto) -> Dict[str, object]:
    out = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            out[a.name] = a.i
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = a.f
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode("utf-8")
        elif a.type == onnx.AttributeProto.INTS:
            out[a.name] = list(a.ints)
        elif a.type == onnx.AttributeProto.FLOATS:
            out[a.name] = list(a.floats)
        elif a.type == onnx.AttributeProto.TENSOR:
            out[a.name] = numpy_helper.to_array(a.t)
    return out


def _const_values(g: onnx.GraphProto) -> Dict[str, np.ndarray]:
    vals = {init.name: numpy_helper.to_array(init) for init in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            attrs = _get_attrs(n)
            if "value" in attrs:
                vals[n.output[0]] = np.array(attrs["value"])
    return vals


def _slice_before_avgpool(model: onnx.ModelProto) -> int:
    """AveragePool -> Slice (channels) becomes Slice (channels) -> AveragePool, for every slice of the pool's output.

    The result is the same (the pool works on each channel by itself). YOLOv9-C and -E downsample with ADown: one
    average pool, then half of its channels go to a 3x3 stride-2 convolution and half to a max pool. The NPU runs a
    stride-2 convolution directly only when its input comes straight from a pool (which the CPU writes in the layout
    the convolution needs); after the swap it does. Returns the number of pools that were split this way.
    """
    g = model.graph
    consts = _const_values(g)
    outputs = {o.name for o in g.output}
    consumers: Dict[str, List[onnx.NodeProto]] = {}
    for n in g.node:
        for t in n.input:
            if t:
                consumers.setdefault(t, []).append(n)

    def channel_slice(n: onnx.NodeProto) -> bool:
        if n.op_type != "Slice" or len(n.input) < 4 or not n.input[3] or n.input[3] not in consts:
            return False
        if [int(v) for v in consts[n.input[3]].ravel()] not in ([1], [-3]):
            return False
        if len(n.input) > 4 and n.input[4]:
            return n.input[4] in consts and [int(v) for v in consts[n.input[4]].ravel()] == [1]
        return True

    new_nodes: List[onnx.NodeProto] = []
    dropped: Set[int] = set()
    dead: Set[str] = set()
    swaps = 0
    for n in g.node:
        if id(n) in dropped:
            continue
        users = consumers.get(n.output[0], []) if n.op_type == "AveragePool" else []
        if users and n.output[0] not in outputs and all(channel_slice(u) for u in users):
            for k, u in enumerate(users):
                pre = f"{u.output[0]}__xdnac_in"
                new_nodes.append(onnx.helper.make_node("Slice", [n.input[0], *u.input[1:]], [pre],
                                                       name=f"{u.name or u.output[0]}__xdnac_before_pool"))
                pool = onnx.helper.make_node("AveragePool", [pre], [u.output[0]],
                                             name=f"{n.name or n.output[0]}__xdnac_{k}")
                pool.attribute.extend(n.attribute)
                new_nodes.append(pool)
                dropped.add(id(u))
            dead.add(n.output[0])
            swaps += 1
            continue
        new_nodes.append(n)
    if swaps:
        del g.node[:]
        g.node.extend(new_nodes)
        keep = [vi for vi in g.value_info if vi.name not in dead]
        del g.value_info[:]
        g.value_info.extend(keep)
    return swaps


def _nchw_to_nhwc_shape(shape: List[int]) -> List[int]:
    if len(shape) == 4:
        return [shape[0], shape[2], shape[3], shape[1]]
    return list(shape)


def _fold_conv_bn(
    W: np.ndarray,
    b: Optional[np.ndarray],
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if b is None:
        b = np.zeros(W.shape[0], dtype=np.float32)
    inv_std = gamma / np.sqrt(var + eps)
    W_fused = W * inv_std.reshape((-1, 1, 1, 1))
    b_fused = (b - mean) * inv_std + beta
    return W_fused.astype(np.float32), b_fused.astype(np.float32)


def compile_onnx_to_xdna_ir(
    onnx_path: str,
    out_dir: str,
    model_name: Optional[str] = None,
    channel_align: int = 8,
) -> Tuple[XdnaGraph, Dict[str, np.ndarray]]:
    """
    Canonicalize an ONNX CNN model into XDNA-IR (NHWC):
      1. Infer static shapes & extract initializers / Constant tensors.
      2. Partition into NPU_GRAPH (4D spatial CNN ops) + CPU_TAIL (Reshape/DFL/Softmax/Decode).
      3. Fuse Conv+BatchNorm, Conv+SiLU (Sigmoid+Mul), Conv+ReLU, Conv+Clip(0,6) -> ReLU6.
      4. Convert all 4D tensors NCHW -> NHWC and weights OIHW -> OHWI.
      5. Annotate 8-channel alignment (e.g. RGB C=3 -> c_pad=8) for AIE2 vector MACs.
    """
    os.makedirs(out_dir, exist_ok=True)
    if model_name is None:
        model_name = os.path.splitext(os.path.basename(onnx_path))[0]

    model = onnx.load(onnx_path)
    pool_swaps = _slice_before_avgpool(model)
    model = shape_inference.infer_shapes(model)
    g = model.graph

    # Collect known shapes (NCHW) and initializers / Constants
    shapes_nchw: Dict[str, List[int]] = {}
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        if vi.type.tensor_type.HasField("shape"):
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if all(x > 0 for x in dims):
                shapes_nchw[vi.name] = dims

    consts: Dict[str, np.ndarray] = {}
    for init in g.initializer:
        consts[init.name] = numpy_helper.to_array(init)
    for n in g.node:
        if n.op_type == "Constant":
            attrs = _get_attrs(n)
            if "value" in attrs:
                consts[n.output[0]] = np.array(attrs["value"])

    # Build consumer map: tensor_name -> list of node indices
    consumers: Dict[str, List[int]] = {}
    for idx, n in enumerate(g.node):
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(idx)

    # Identify NPU-eligible ops vs CPU tail boundary.
    # For CNN detectors (YOLO, MobileNet-SSD, etc.), once a tensor enters Reshape/Transpose/Softmax/Split
    # for 1D anchor/DFL decoding, everything downstream of that belongs to CPU_TAIL.
    NPU_RAW_OPS = {
        "Conv", "BatchNormalization", "Sigmoid", "Mul", "Relu", "Clip",
        "Add", "Concat", "Slice", "MaxPool", "AveragePool", "Resize", "Constant",
    }

    is_tail_node = [False] * len(g.node)
    tail_tensors: Set[str] = set()
    for idx, n in enumerate(g.node):
        if n.op_type == "Constant":
            continue
        # If any input already came from a tail node -> this node is also tail
        if any(inp in tail_tensors for inp in n.input):
            is_tail_node[idx] = True
            tail_tensors.update(n.output)
            continue
        # Non-NPU op (e.g., Reshape, Transpose, Softmax, Split, Sub, Div) -> starts CPU tail
        if n.op_type not in NPU_RAW_OPS:
            is_tail_node[idx] = True
            tail_tensors.update(n.output)
            continue
        # Standalone Sigmoid/Mul that is NOT part of a Conv->SiLU pair and operates on non-4D -> tail
        out_sh = shapes_nchw.get(n.output[0], [])
        if out_sh and len(out_sh) != 4:
            is_tail_node[idx] = True
            tail_tensors.update(n.output)

    # Determine NPU outputs = tensors produced by NPU nodes (or graph input) and consumed by tail nodes (or graph outputs)
    graph_output_names = [o.name for o in g.output]
    npu_produced: Set[str] = {i.name for i in g.input if i.name not in consts}
    for idx, n in enumerate(g.node):
        if not is_tail_node[idx] and n.op_type != "Constant":
            npu_produced.update(n.output)

    tail_inputs_ordered: List[str] = []
    seen_ti: Set[str] = set()
    for idx, n in enumerate(g.node):
        if is_tail_node[idx]:
            for inp in n.input:
                if inp in npu_produced and inp not in consts and inp not in seen_ti:
                    tail_inputs_ordered.append(inp)
                    seen_ti.add(inp)
    # If there is no CPU tail at all, NPU outputs are the graph outputs directly
    has_cpu_tail = any(is_tail_node)
    if not has_cpu_tail:
        tail_inputs_ordered = list(graph_output_names)

    cpu_tail_path: Optional[str] = None
    if has_cpu_tail:
        cpu_tail_path = os.path.join(out_dir, f"{model_name}_cpu_tail.onnx")
        onnx.utils.extract_model(
            onnx_path, cpu_tail_path, tail_inputs_ordered, graph_output_names, check_model=False
        )

    # Fuse and lower NPU nodes to XDNA-IR (NHWC)
    consumed_by_fusion: Set[int] = set()
    xdna_nodes: List[OpNode] = []
    weights: Dict[str, np.ndarray] = {}
    tensors: Dict[str, TensorSpec] = {}
    # Alias map when a fused op replaces the output tensor name of a previous op
    name_alias: Dict[str, str] = {}

    def resolve_name(tname: str) -> str:
        while tname in name_alias:
            tname = name_alias[tname]
        return tname

    def reg_tensor(tname: str, shape_nchw: Optional[List[int]] = None):
        if tname in tensors:
            return
        sh_nchw = shape_nchw or shapes_nchw.get(tname)
        if sh_nchw is None:
            raise ValueError(f"Missing static shape for tensor {tname}")
        sh_nhwc = _nchw_to_nhwc_shape(sh_nchw)
        c_orig = sh_nhwc[-1] if len(sh_nhwc) == 4 else 0
        c_pad = pad_channels(c_orig, channel_align) if c_orig > 0 else 0
        tensors[tname] = TensorSpec(name=tname, shape_nhwc=sh_nhwc, c_orig=c_orig, c_pad=c_pad)

    graph_inputs = [i.name for i in g.input if i.name not in consts]
    for inp in graph_inputs:
        reg_tensor(inp)

    raw_npu_count = 0
    fused_bn_count = 0
    fused_act_count = 0
    node_id = 0

    for idx, n in enumerate(g.node):
        if is_tail_node[idx] or n.op_type == "Constant":
            continue
        raw_npu_count += 1
        if idx in consumed_by_fusion:
            continue

        attrs = _get_attrs(n)

        if n.op_type == "Conv":
            x_name = resolve_name(n.input[0])
            W_oihw = consts[n.input[1]].astype(np.float32)  # [Co, Ci/g, kH, kW]
            b_vec = consts[n.input[2]].astype(np.float32) if len(n.input) >= 3 and n.input[2] else None
            out_name = n.output[0]
            groups = int(attrs.get("group", 1))
            strides = list(attrs.get("strides", [1, 1]))
            pads = list(attrs.get("pads", [0, 0, 0, 0]))
            dilations = list(attrs.get("dilations", [1, 1]))

            # Pattern 1: Fuse Conv -> BatchNormalization
            c_list = consumers.get(out_name, [])
            if len(c_list) == 1 and not is_tail_node[c_list[0]] and g.node[c_list[0]].op_type == "BatchNormalization":
                bn = g.node[c_list[0]]
                bn_attrs = _get_attrs(bn)
                W_oihw, b_vec = _fold_conv_bn(
                    W_oihw, b_vec,
                    consts[bn.input[1]].astype(np.float32),
                    consts[bn.input[2]].astype(np.float32),
                    consts[bn.input[3]].astype(np.float32),
                    consts[bn.input[4]].astype(np.float32),
                    float(bn_attrs.get("epsilon", 1e-5)),
                )
                consumed_by_fusion.add(c_list[0])
                out_name = bn.output[0]
                fused_bn_count += 1
                c_list = consumers.get(out_name, [])

            # Pattern 2: Fuse Conv -> Sigmoid + Mul (SiLU), Relu, or Clip(0, 6) -> ReLU6
            act = "NONE"
            if len(c_list) == 2 and all(not is_tail_node[ci] for ci in c_list):
                n_a, n_b = g.node[c_list[0]], g.node[c_list[1]]
                sig_idx, mul_idx = None, None
                if n_a.op_type == "Sigmoid" and n_b.op_type == "Mul":
                    sig_idx, mul_idx = c_list[0], c_list[1]
                elif n_b.op_type == "Sigmoid" and n_a.op_type == "Mul":
                    sig_idx, mul_idx = c_list[1], c_list[0]
                if sig_idx is not None:
                    sig_out = g.node[sig_idx].output[0]
                    mul_inps = set(g.node[mul_idx].input)
                    if mul_inps == {out_name, sig_out}:
                        act = "SILU_LUT"
                        consumed_by_fusion.add(sig_idx)
                        consumed_by_fusion.add(mul_idx)
                        out_name = g.node[mul_idx].output[0]
                        fused_act_count += 1
            elif len(c_list) == 1 and not is_tail_node[c_list[0]]:
                nxt = g.node[c_list[0]]
                if nxt.op_type == "Relu":
                    act = "RELU"
                    consumed_by_fusion.add(c_list[0])
                    out_name = nxt.output[0]
                    fused_act_count += 1
                elif nxt.op_type == "Clip":
                    nxt_attrs = _get_attrs(nxt)
                    cmin = float(consts[nxt.input[1]]) if len(nxt.input) > 1 and nxt.input[1] in consts else float(nxt_attrs.get("min", -1e9))
                    cmax = float(consts[nxt.input[2]]) if len(nxt.input) > 2 and nxt.input[2] in consts else float(nxt_attrs.get("max", 1e9))
                    if abs(cmin - 0.0) < 1e-6 and abs(cmax - 6.0) < 1e-6:
                        act = "RELU6"
                        consumed_by_fusion.add(c_list[0])
                        out_name = nxt.output[0]
                        fused_act_count += 1

            reg_tensor(x_name)
            reg_tensor(out_name)
            co, ci_g, kh, kw = W_oihw.shape
            _, oh, ow, _ = tensors[out_name].shape_nhwc
            ci_total = ci_g * groups
            macs = int(oh * ow * co * ci_g * kh * kw)

            # Convert weight OIHW -> OHWI
            W_ohwi = np.ascontiguousarray(np.transpose(W_oihw, (0, 2, 3, 1)))
            if b_vec is None:
                b_vec = np.zeros(co, dtype=np.float32)

            wkey = f"w_{node_id}"
            bkey = f"b_{node_id}"
            weights[wkey] = W_ohwi
            weights[bkey] = b_vec

            is_dw = (groups == ci_total and groups == co and groups > 1)
            op_type = "DWCONV2D_NHWC" if is_dw else "CONV2D_NHWC"
            is_pw = (not is_dw and groups == 1 and kh == 1 and kw == 1 and strides == [1, 1] and pads == [0, 0, 0, 0])

            xdna_nodes.append(OpNode(
                id=node_id,
                name=n.name or f"conv_{node_id}",
                op_type=op_type,
                inputs=[x_name],
                outputs=[out_name],
                attrs={
                    "kernel_shape": [kh, kw],
                    "strides": strides,
                    "pads": pads,
                    "dilations": dilations,
                    "groups": groups,
                    "activation": act,
                    "c_in": ci_total,
                    "c_in_pad": pad_channels(ci_total, channel_align),
                    "c_out": co,
                    "c_out_pad": pad_channels(co, channel_align),
                },
                weight_key=wkey,
                bias_key=bkey,
                macs=macs,
                is_pointwise_gemm=is_pw,
            ))
            node_id += 1

        elif n.op_type == "Add":
            a_name = resolve_name(n.input[0])
            b_name = resolve_name(n.input[1])
            out_name = n.output[0]
            reg_tensor(a_name); reg_tensor(b_name); reg_tensor(out_name)
            xdna_nodes.append(OpNode(
                id=node_id, name=n.name or f"add_{node_id}", op_type="ADD",
                inputs=[a_name, b_name], outputs=[out_name], attrs={},
            ))
            node_id += 1

        elif n.op_type == "Concat":
            inps = [resolve_name(i) for i in n.input]
            out_name = n.output[0]
            for i in inps:
                reg_tensor(i)
            reg_tensor(out_name)
            axis_nchw = int(attrs.get("axis", 1))
            axis_map = {0: 0, 1: 3, 2: 1, 3: 2, -3: 3, -2: 1, -1: 2}
            axis_nhwc = axis_map[axis_nchw]
            xdna_nodes.append(OpNode(
                id=node_id, name=n.name or f"concat_{node_id}", op_type="CONCAT",
                inputs=inps, outputs=[out_name], attrs={"axis": axis_nhwc},
            ))
            node_id += 1

        elif n.op_type == "Slice":
            x_name = resolve_name(n.input[0])
            out_name = n.output[0]
            reg_tensor(x_name); reg_tensor(out_name)
            starts = [int(v) for v in consts[n.input[1]].ravel()]
            ends = [int(v) for v in consts[n.input[2]].ravel()]
            axes_nchw = [int(v) for v in consts[n.input[3]].ravel()] if len(n.input) > 3 and n.input[3] else list(range(len(starts)))
            steps = [int(v) for v in consts[n.input[4]].ravel()] if len(n.input) > 4 and n.input[4] else [1] * len(starts)
            axis_map = {0: 0, 1: 3, 2: 1, 3: 2, -3: 3, -2: 1, -1: 2}
            axes_nhwc = [axis_map[a] for a in axes_nchw]
            xdna_nodes.append(OpNode(
                id=node_id, name=n.name or f"slice_{node_id}", op_type="SLICE",
                inputs=[x_name], outputs=[out_name],
                attrs={"starts": starts, "ends": ends, "axes": axes_nhwc, "steps": steps},
            ))
            node_id += 1

        elif n.op_type in ("MaxPool", "AveragePool"):
            x_name = resolve_name(n.input[0])
            out_name = n.output[0]
            reg_tensor(x_name); reg_tensor(out_name)
            xdna_nodes.append(OpNode(
                id=node_id, name=n.name or f"pool_{node_id}",
                op_type="MAXPOOL" if n.op_type == "MaxPool" else "AVGPOOL",
                inputs=[x_name], outputs=[out_name],
                attrs={
                    "kernel_shape": list(attrs.get("kernel_shape", [2, 2])),
                    "strides": list(attrs.get("strides", [1, 1])),
                    "pads": list(attrs.get("pads", [0, 0, 0, 0])),
                    "ceil_mode": int(attrs.get("ceil_mode", 0)),
                    "count_include_pad": int(attrs.get("count_include_pad", 0)),
                },
            ))
            node_id += 1

        elif n.op_type == "Resize":
            x_name = resolve_name(n.input[0])
            out_name = n.output[0]
            reg_tensor(x_name); reg_tensor(out_name)
            in_h, in_w = tensors[x_name].shape_nhwc[1], tensors[x_name].shape_nhwc[2]
            out_h, out_w = tensors[out_name].shape_nhwc[1], tensors[out_name].shape_nhwc[2]
            xdna_nodes.append(OpNode(
                id=node_id, name=n.name or f"resize_{node_id}", op_type="UPSAMPLE_NEAREST",
                inputs=[x_name], outputs=[out_name],
                attrs={"scale_h": out_h // in_h, "scale_w": out_w // in_w, "mode": str(attrs.get("mode", "nearest"))},
            ))
            node_id += 1

        else:
            raise NotImplementedError(f"Unhandled NPU op {n.op_type} ({n.name}) at index {idx}")

    # Resolve NPU outputs
    npu_outputs = [resolve_name(t) for t in tail_inputs_ordered]
    for o in npu_outputs:
        reg_tensor(o)

    tail_node_count = sum(1 for x in is_tail_node if x)
    total_non_const = sum(1 for n in g.node if n.op_type != "Constant")
    stats = {
        "onnx_non_const_nodes": total_non_const,
        "npu_raw_onnx_nodes": raw_npu_count,
        "npu_fused_xdna_ops": len(xdna_nodes),
        "fused_bn": fused_bn_count,
        "fused_activations": fused_act_count,
        "cpu_tail_nodes": tail_node_count,
        "npu_node_coverage_pct": round(100.0 * raw_npu_count / max(1, total_non_const), 2),
        "weights_fp32_mb": round(sum(w.nbytes for w in weights.values()) / (1024 * 1024), 2),
        "weights_int8_mb": round(sum(w.size for k, w in weights.items() if k.startswith("w_")) / (1024 * 1024), 2),

        "avgpool_slice_swaps": pool_swaps,
    }

    graph = XdnaGraph(
        model_name=model_name,
        target="npu1_4col",
        precision="fp32",
        inputs=graph_inputs,
        outputs=npu_outputs,
        tail_input_names=tail_inputs_ordered,
        cpu_tail_onnx_path=cpu_tail_path,
        tensors=tensors,
        nodes=xdna_nodes,
        stats=stats,
    )
    return graph, weights
