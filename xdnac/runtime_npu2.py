# SPDX-License-Identifier: Apache-2.0
"""Runs a compiled package (.xdnapkg, see compile.py) on the XDNA1 NPU."""
from __future__ import annotations

import ctypes
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from .device import check_npu_device, firmware_tested, firmware_version
from .runtime_npu import _GraphStats, get_rt_lib

I32P = ctypes.POINTER(ctypes.c_int32)


def _i32(a) -> np.ndarray:
    return np.ascontiguousarray(np.array(a, dtype=np.int32))


class XdnacNpuRunner2:
    def __init__(self, pkg_dir: str):
        check_npu_device()
        self.pkg_dir = pkg_dir
        lib = self.lib = get_rt_lib()
        lib.xdnac_graph_alloc_act.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.xdnac_graph_alloc_act.restype = ctypes.c_int
        lib.xdnac_graph_set_tensor_layout.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t, ctypes.c_int32,
                                                      ctypes.c_int32, I32P, ctypes.c_int32]
        lib.xdnac_graph_set_tensor_layout.restype = None
        lib.xdnac_graph_add_seg.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32]
        lib.xdnac_graph_add_seg.restype = ctypes.c_int
        lib.xdnac_graph_add_copy.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.xdnac_graph_add_copy.restype = None
        lib.xdnac_graph_read_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
        lib.xdnac_graph_read_tensor.restype = None
        lib.xdnac_graph_op_prof.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        lib.xdnac_graph_op_prof.restype = ctypes.c_int
        lib.xdnac_graph_op_prof_reset.argtypes = [ctypes.c_void_p]
        lib.xdnac_graph_op_prof_reset.restype = None
        lib.xdnac_graph_set_tensor_split.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t]
        lib.xdnac_graph_set_tensor_split.restype = None
        lib.xdnac_graph_set_input_f32.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_double,
                                                  ctypes.c_int32, ctypes.c_int32]
        lib.xdnac_graph_set_input_f32.restype = None
        lib.xdnac_graph_read_output_nchw_f32.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_float]
        lib.xdnac_graph_read_output_nchw_f32.restype = None
        lib.xdnac_graph_add_stem.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                                             ctypes.POINTER(ctypes.c_int64), ctypes.c_int32]
        lib.xdnac_graph_add_stem.restype = None
        lib.xdnac_graph_seg_reloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64),
                                              ctypes.c_int32]
        lib.xdnac_graph_seg_reloc.restype = None
        lib.xdnac_graph_bo_addr.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.xdnac_graph_bo_addr.restype = ctypes.c_uint64
        lib.xdnac_graph_yolo_setup.argtypes = [ctypes.c_void_p, ctypes.c_int32, I32P, ctypes.c_void_p, ctypes.c_int32,
                                               ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.xdnac_graph_yolo_setup.restype = ctypes.c_int
        lib.xdnac_graph_yolo_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.xdnac_graph_yolo_run.restype = None

        with open(os.path.join(pkg_dir, "program.json")) as f:
            self.prog = json.load(f)
        xo = self.xo = self.prog["xopt"]
        if (xo.get("stat", {}).get("abs_addr") and not firmware_tested()
                and os.environ.get("XDNAC_ALLOW_ABS_ADDR") != "1"):
            raise RuntimeError(
                f"{pkg_dir} was compiled with absolute DMA addresses, which are verified only on the tested NPU "
                f"firmware; this NPU runs firmware {firmware_version() or '(unknown)'}. Compile the package again on "
                "this machine (python3 -m xdnac.compile ...): it then uses the firmware's address patching. "
                "XDNAC_ALLOW_ABS_ADDR=1 loads it anyway.")
        self.handle = lib.xdnac_graph_create(
            os.path.join(pkg_dir, "model.pdi").encode(), os.path.join(pkg_dir, "weights.bin").encode(),
            os.path.join(pkg_dir, "txns.bin").encode(), self.prog["tile_m"], self.prog["tile_n"],
            self.prog["max_a_bo_bytes"], self.prog["max_c_slots"], 0)
        if not self.handle:
            raise RuntimeError(f"Failed to initialize XDNA1 NPU runtime for {pkg_dir}")
        if lib.xdnac_graph_alloc_act(self.handle, xo["act_bytes"], xo["arena_bytes"]) != 0:
            raise RuntimeError("act BO allocation failed")

        self.tensors = self.prog["tensors"]
        for t, xt in zip(self.tensors, xo["tensors"]):
            sh = t["shape"]
            lib.xdnac_graph_add_tensor(self.handle, sh[1], sh[2], sh[3], xt["arena_offset"])
        for tid, xt in enumerate(xo["tensors"]):
            if xt["kind"] == 1:
                pcs = _i32(xt["pieces"])
                lib.xdnac_graph_set_tensor_layout(self.handle, tid, xt["p00_off"], xt["rw"], xt["ps"],
                                                  pcs.ctypes.data_as(I32P), len(pcs) // 2)
                if xt.get("p_odd_off"):
                    lib.xdnac_graph_set_tensor_split(self.handle, tid, xt["p_odd_off"])
        self.steps = xo["steps"]
        for st in self.steps:
            if st["k"] == "seg":
                if st.get("relocs"):          # absolute BD addresses instead of address-patch ops
                    rl = np.ascontiguousarray(np.array(st["relocs"], dtype=np.int64).ravel())
                    lib.xdnac_graph_seg_reloc(self.handle, st["txn_offset"],
                                              rl.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(st["relocs"]))
                if lib.xdnac_graph_add_seg(self.handle, st["txn_offset"], st["txn_words"], st["tiles"]) != 0:
                    raise RuntimeError("failed to prepare a segment TXN")
            elif st["k"] == "copy":
                lib.xdnac_graph_add_copy(self.handle, st["in"], st["out"], st["ch"])
            elif st["k"] == "stem":
                pa = np.ascontiguousarray(np.array(st["passes"], dtype=np.int64).ravel())
                lib.xdnac_graph_add_stem(self.handle, st["in"], st["pv"],
                                         pa.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(st["passes"]))
            else:
                self._add_op(self.prog["ops"][st["i"]])

        self.tail_sess: Optional[ort.InferenceSession] = None
        if self.prog.get("cpu_tail_onnx"):
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.tail_sess = ort.InferenceSession(os.path.join(pkg_dir, self.prog["cpu_tail_onnx"]), so,
                                                  providers=["CPUExecutionProvider"])
        self.in_id = self.prog["inputs"][0]
        self.in_meta = self.tensors[self.in_id]
        self.out_ids = self.prog["outputs"]
        self.tail_input_names = self.prog["tail_input_names"]
        self.out_bufs = [np.empty((1, self.tensors[o]["shape"][3], self.tensors[o]["shape"][1],
                                   self.tensors[o]["shape"][2]), dtype=np.float32) for o in self.out_ids]
        self.last_stats: Dict[str, float] = {}
        # Fast tail: a YOLO (DFL) head is computed by the runtime straight from the int16 graph outputs. The first
        # inferences run ONNX Runtime as well and compare; any difference switches the fast path off for good.
        self.fast_tail = "off"                 # off | check | on
        self.tail_check: List[Tuple[float, float]] = []   # max |fast - ORT| of the checked inferences (boxes, scores)
        self.tail_buf: Optional[np.ndarray] = None
        if self.tail_sess is not None and os.environ.get("XO_FAST_TAIL", "1") != "0":
            self._setup_yolo_tail(os.path.join(pkg_dir, self.prog["cpu_tail_onnx"]))

    def _setup_yolo_tail(self, path: str) -> None:
        import onnx
        from onnx import numpy_helper
        g = onnx.load(path).graph
        kinds = [n.op_type for n in g.node]
        allowed = {"Constant", "Reshape", "Concat", "Split", "Transpose", "Softmax", "Conv", "Sub", "Add", "Div", "Mul",
                   "Sigmoid"}
        if not set(kinds) <= allowed or [kinds.count(k) for k in ("Softmax", "Sigmoid", "Conv")] != [1, 1, 1]:
            return
        if len(g.output) != 1 or [i.name for i in g.input] != list(self.tail_input_names):
            return
        osh = [d.dim_value for d in g.output[0].type.tensor_type.shape.dim]
        shp = [self.tensors[o]["shape"] for o in self.out_ids]
        n_anch = sum(s[1] * s[2] for s in shp)
        ch = shp[0][3]
        consts = [numpy_helper.to_array(i) for i in g.initializer]
        consts += [numpy_helper.to_array(a.t) for n in g.node if n.op_type == "Constant" for a in n.attribute
                   if a.name == "value"]
        dfl = [c for c in consts if c.ndim == 4 and c.shape[0] == 1 and c.shape[2:] == (1, 1) and c.dtype == np.float32]
        anch = [c for c in consts if c.shape == (1, 2, n_anch) and c.dtype == np.float32]
        strd = [c for c in consts if c.shape == (1, n_anch) and c.dtype == np.float32]
        if len(dfl) != 1 or len(anch) != 1 or len(strd) != 1 or any(s[3] != ch for s in shp):
            return
        reg = dfl[0].shape[1]
        nc = ch - 4 * reg
        if nc < 1 or osh != [1, 4 + nc, n_anch]:
            return
        tids = _i32(self.out_ids)
        scales = np.array([self.tensors[o]["scale"] for o in self.out_ids], dtype=np.float32)
        w = np.ascontiguousarray(dfl[0].reshape(-1), dtype=np.float32)
        a = np.ascontiguousarray(anch[0].reshape(-1), dtype=np.float32)
        st = np.ascontiguousarray(strd[0].reshape(-1), dtype=np.float32)
        if self.lib.xdnac_graph_yolo_setup(self.handle, len(tids), tids.ctypes.data_as(I32P), scales.ctypes.data, reg, nc,
                                           w.ctypes.data, a.ctypes.data, st.ctypes.data) != 0:
            return
        self.tail_buf = np.empty((1, 4 + nc, n_anch), dtype=np.float32)
        self.fast_tail = "check"

    def read_graph_outputs(self) -> List[np.ndarray]:
        """De-quantized NCHW float copies of the graph outputs (the inputs of the CPU tail)."""
        for oid, buf in zip(self.out_ids, self.out_bufs):
            self.lib.xdnac_graph_read_output_nchw_f32(self.handle, oid, buf.ctypes.data,
                                                      float(self.tensors[oid]["scale"]))
        return self.out_bufs

    def _add_op(self, op) -> None:
        lib, h = self.lib, self.handle
        ot = op["op_type"]
        if ot == "CONV2D_NHWC":
            op_idx = lib.xdnac_graph_add_conv(
                h, op["in_id"], op["out_id"], op["input_mode"], op["ih"], op["iw"], op["ci"], op["oh"], op["ow"],
                op["co"], op["kh"], op["kw"], op["sh"], op["sw"], op["pt"], op["pl"], op["pb"], op["pr"],
                op["groups"], op["c_pad_dma"], op["k_chunks"], op["a_bo_bytes"])
            for ch in op["chunks"]:
                u_flat = _i32(ch["units"]).ravel()
                if lib.xdnac_graph_add_conv_chunk(h, op_idx, ch["txn_offset"], ch["txn_words"], ch["num_c_slots"],
                                                  u_flat.ctypes.data_as(I32P), len(ch["units"])) != 0:
                    raise RuntimeError(f"Failed to prepare TXN chunk for op {op['name']}")
        elif ot == "ADD":
            lib.xdnac_graph_add_add(h, op["in_ids"][0], op["in_ids"][1], op["out_id"], op["m0"], op["s0"], op["m1"],
                                    op["s1"], op["qmin"], op["qmax"])
        elif ot == "CONCAT":
            in_arr, m_arr, s_arr = _i32(op["in_ids"]), _i32(op["mults"]), _i32(op["shifts"])
            ss_arr = np.array([1 if v else 0 for v in op["same_scale"]], dtype=np.uint8)
            lib.xdnac_graph_add_concat(h, in_arr.ctypes.data_as(I32P), len(in_arr), op["out_id"], op["axis"],
                                       m_arr.ctypes.data_as(I32P), s_arr.ctypes.data_as(I32P),
                                       ss_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), op["qmin"], op["qmax"])
        elif ot == "SLICE":
            in_sh = self.tensors[op["in_id"]]["shape"]
            st4, en4, sp4 = [0, 0, 0, 0], list(in_sh), [1, 1, 1, 1]
            for st, en, ax, step in zip(op["starts"], op["ends"], op["axes"], op["steps"]):
                if st < 0:
                    st += in_sh[ax]
                if en < 0:
                    en += in_sh[ax]
                st4[ax] = max(0, min(in_sh[ax], st))
                en4[ax] = max(0, min(in_sh[ax], en))
                sp4[ax] = step
            a_st, a_en, a_sp = _i32(st4), _i32(en4), _i32(sp4)
            lib.xdnac_graph_add_slice(h, op["in_id"], op["out_id"], a_st.ctypes.data_as(I32P),
                                      a_en.ctypes.data_as(I32P), a_sp.ctypes.data_as(I32P))
        elif ot in ("MAXPOOL", "AVGPOOL"):
            lib.xdnac_graph_add_pool(h, 1 if ot == "AVGPOOL" else 0, op["in_id"], op["out_id"], op["kh"], op["kw"],
                                     op["sh"], op["sw"], op["pt"], op["pl"], op["pb"], op["pr"], op["mult"],
                                     op["shift"], op["qmin"], op["qmax"])
        elif ot == "UPSAMPLE_NEAREST":
            lib.xdnac_graph_add_upsample(h, op["in_id"], op["out_id"], op["scale_h"], op["scale_w"])
        else:
            raise NotImplementedError(ot)

    def read_tensor(self, tid: int) -> np.ndarray:
        arr = np.empty(tuple(self.tensors[tid]["shape"]), dtype=np.int16)
        self.lib.xdnac_graph_read_tensor(self.handle, tid, arr.ctypes.data)
        return arr

    def step_prof(self, reset: bool = False) -> np.ndarray:
        """Accumulated [pack, sync, npu, epi/other] ms per step since the last reset."""
        n = len(self.steps)
        buf = (ctypes.c_double * (n * 4))()
        got = self.lib.xdnac_graph_op_prof(self.handle, buf, n * 4)
        arr = np.array(buf[:]).reshape(-1, 4) if got == n * 4 else np.zeros((n, 4))
        if reset:
            self.lib.xdnac_graph_op_prof_reset(self.handle)
        return arr

    def run_npu_only(self, x_nhwc_f32: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        scale = self.in_meta["scale"]
        x_q = np.clip(np.round(x_nhwc_f32.astype(np.float64) / scale), self.in_meta["qmin"], self.in_meta["qmax"])
        x_q = np.ascontiguousarray(x_q.astype(np.int16))
        ctypes.memmove(self.lib.xdnac_graph_tensor_ptr(self.handle, self.in_id), x_q.ctypes.data, x_q.nbytes)
        st = _GraphStats()
        rc = self.lib.xdnac_graph_execute(self.handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"xdnac_graph_execute failed with rc={rc}")
        outs: Dict[str, np.ndarray] = {}
        for oid in self.out_ids:
            tm = self.tensors[oid]
            outs[tm["name"]] = self.read_tensor(oid).astype(np.float32) * float(tm["scale"])
        stats = {k: getattr(st, k) for k in ("total_ms", "npu_ioctl_ms", "bo_sync_ms", "pack_im2col_ms",
                                              "epilogue_ms", "other_ops_ms", "ert_chunks_run", "npu_tiles_run")}
        self.last_stats = stats
        return outs, stats

    def run(self, x_nhwc_f32: np.ndarray) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """Whole inference: the input is quantized and the outputs are de-quantized (NCHW float) in the runtime."""
        lib = self.lib
        x = np.ascontiguousarray(x_nhwc_f32, dtype=np.float32)
        assert x.size == int(np.prod(self.in_meta["shape"]))
        lib.xdnac_graph_set_input_f32(self.handle, self.in_id, x.ctypes.data, float(self.in_meta["scale"]),
                                      int(self.in_meta["qmin"]), int(self.in_meta["qmax"]))
        st = _GraphStats()
        rc = lib.xdnac_graph_execute(self.handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"xdnac_graph_execute failed with rc={rc}")
        stats = {k: getattr(st, k) for k in ("total_ms", "npu_ioctl_ms", "bo_sync_ms", "pack_im2col_ms",
                                              "epilogue_ms", "other_ops_ms", "ert_chunks_run", "npu_tiles_run")}
        self.last_stats = stats
        if self.fast_tail == "on":
            lib.xdnac_graph_yolo_run(self.handle, self.tail_buf.ctypes.data)
            return [self.tail_buf.copy()], stats
        self.read_graph_outputs()
        if self.tail_sess is None:
            return [b.copy() for b in self.out_bufs], stats
        ref = self.tail_sess.run(None, dict(zip(self.tail_input_names, self.out_bufs)))
        if self.fast_tail == "check":
            lib.xdnac_graph_yolo_run(self.handle, self.tail_buf.ctypes.data)
            d = np.abs(self.tail_buf - ref[0])
            dbox, dcls = float(d[:, :4].max()), float(d[:, 4:].max())
            self.tail_check.append((dbox, dcls))
            if not (dbox <= 2e-2 and dcls <= 1e-5):          # pixels / score
                self.fast_tail = "off"
                print(f"[xopt] fast YOLO tail differs from ONNX Runtime (box {dbox:.3g}, score {dcls:.3g}) -> off")
            else:
                if len(self.tail_check) >= 2:
                    self.fast_tail = "on"
                return [self.tail_buf.copy()], stats
        return ref, stats

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.xdnac_graph_destroy(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
