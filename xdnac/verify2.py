# SPDX-License-Identifier: Apache-2.0
"""Compile a model, run it on the NPU, compare EVERY tensor with the reference simulator, check the detections
against FP32 ONNX Runtime and measure the latency.

    python3 -m xdnac.verify2 --models-dir models --images-dir calib --models yolov9-s-320.onnx [--stress 2]

The first 8 images of --images-dir calibrate the quantization (as xdnac.compile does), the first 10 are used for the
checks. The package is written to --out-dir (default: packages) and can be served right away.
Exit code 0 = every check passed.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import onnxruntime as ort

from .codegen2 import compile_to_xdnapkg2
from .device import address_mode
from .frontend import compile_onnx_to_xdna_ir
from .quantizer import quantize_graph
from .ref_sim import XdnaRefSim
from .runtime_npu2 import XdnacNpuRunner2
from .evalutil import compare_boxes, compare_confident_boxes, decode_yolov9_boxes, load_coco_images, model_input_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models", help="directory with the ONNX models")
    ap.add_argument("--images-dir", default="calib", help="JPEG/PNG images: the first 8 calibrate, the first 10 are checked")
    ap.add_argument("--out-dir", default="packages", help="where the compiled packages go")
    ap.add_argument("--models", nargs="+", default=["yolov9-s-320.onnx"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skip-coco", action="store_true")
    ap.add_argument("--no-share", action="store_true", help="do not let sibling convolutions share a tile-run")
    ap.add_argument("--stress", type=int, default=0, help="compare all tensors on N more images")
    ap.add_argument("--steps", action="store_true", help="print the per-step profile")
    ap.add_argument("--qrows", type=int, default=3, help="q pixels per tile row: bit 0 = 1x1, bit 1 = 3x3 convolutions")
    ap.add_argument("--group", type=int, default=3, help="run groups: independent runs queued per wait (1 = off)")
    ap.add_argument("--address-mode", choices=("auto", "abs", "patch"), default="auto",
                    help="DMA addresses in the control code, as for xdnac.compile (auto = abs on tested firmware)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ok_all = True
    for m in args.models:
        onnx_path = os.path.join(args.models_dir, m)
        mname = os.path.splitext(m)[0]
        size = model_input_size(onnx_path)
        imgs = load_coco_images(args.images_dir, size=size, limit=10)
        if len(imgs) < 8:
            sys.exit(f"need at least 8 images in {args.images_dir} (found {len(imgs)})")
        ir_dir = tempfile.mkdtemp(prefix=f".{mname}_ir_", dir=args.out_dir)
        atexit.register(shutil.rmtree, ir_dir, True)       # the reference simulator reads the CPU tail from here
        g, w = compile_onnx_to_xdna_ir(onnx_path, ir_dir, model_name=mname)
        gq, wq = quantize_graph(g, w, precision="w8a16", calib_inputs_nhwc=[a for _, a in imgs[:8]])
        pkg = os.path.join(args.out_dir, f"{mname}.xdnapkg")
        mode = address_mode(args.address_mode)
        print(f"\n=== {mname} (addresses: {mode}) ===")
        compile_to_xdnapkg2(gq, wq, pkg, direct=True, share=not args.no_share, qrows=args.qrows, group=args.group,
                            abs_addr=(mode == "abs"))
        r = XdnacNpuRunner2(pkg)
        ops, tens, xo = r.prog["ops"], r.prog["tensors"], r.xo

        # ---- every tensor vs the reference ----
        sim = XdnaRefSim(gq, wq)
        img0 = imgs[0][1]
        sim._run_npu_integer(img0)
        ref = sim.last_t_map
        r.run_npu_only(img0)
        prod = {op["out_id"]: op for op in ops}
        direct_ops = set(i for s in r.steps if s["k"] == "seg" for i in s["convs"])
        idx_of = {id(op): i for i, op in enumerate(ops)}
        bad = 0
        nomat = set(xo.get("nomat", []))
        for tid, t in enumerate(tens):
            if t["name"] not in ref or tid in nomat:
                continue
            hw = r.read_tensor(tid)
            rf = ref[t["name"]].astype(np.int32).reshape(hw.shape)
            d = np.abs(hw.astype(np.int32) - rf)
            if d.max() > 0:
                bad += 1
                if bad <= 12:
                    op = prod.get(tid)
                    kind = "?" if op is None else op["op_type"] + (
                        f" {op['kh']}x{op['kw']} s{op['sh']} g{op['groups']} {'DIRECT' if idx_of[id(op)] in direct_ops else 'legacy'}"
                        if op["op_type"] == "CONV2D_NHWC" else "")
                    ys, xs, cs = np.nonzero(d[0])
                    xt = xo["tensors"][tid]
                    print(f"  MISMATCH t{tid} {t['shape']} by {kind}: {int((d > 0).sum())}/{d.size} differ, max {int(d.max())}"
                          f" | y {ys.min()}..{ys.max()} x {xs.min()}..{xs.max()} c {cs.min()}..{cs.max()}"
                          f" | first (y,x,c)=({ys[0]},{xs[0]},{cs[0]}) hw={hw[0, ys[0], xs[0], cs[0]]} ref={rf[0, ys[0], xs[0], cs[0]]}"
                          f" | kind={xt['kind']} root={xt['root']} ps={xt['ps']} pieces={xt['pieces'][:8]}")
        outs_ok = all(np.array_equal(r.read_tensor(o), ref[tens[o]["name"]].reshape(tens[o]["shape"])) for o in r.out_ids)
        print(f"[BIT-EXACT] tensors differing from xdna-ref-sim: {bad} of {len(tens) - len(nomat)} | graph outputs "
              f"{'identical -> PASS' if outs_ok else 'DIFFER -> FAIL'}")
        ok_all &= outs_ok and bad == 0

        # ---- the runtime's own input quantization / output de-quantization against the numpy path ----
        np_out, _ = r.run_npu_only(img0)
        xq_np = r.read_tensor(r.in_id) if r.tensors[r.in_id]["name"] in ref else None
        r.run(img0)
        r.read_graph_outputs()
        io_ok = all(np.array_equal(np.transpose(np_out[tens[o]["name"]], (0, 3, 1, 2)), b) for o, b in zip(r.out_ids, r.out_bufs))
        if xq_np is not None:
            io_ok = io_ok and np.array_equal(xq_np, r.read_tensor(r.in_id))
        print(f"[FAST I/O] runtime input quantization + NCHW float outputs identical to the numpy path: {io_ok}")
        ok_all &= io_ok
        if r.tail_sess is not None and r.fast_tail != "off":   # the runtime's own YOLO head against ONNX Runtime
            dmax = [0.0, 0.0]
            for _, arr in imgs:
                got = r.run(arr)[0][0]
                r.read_graph_outputs()
                ref_t = r.tail_sess.run(None, dict(zip(r.tail_input_names, r.out_bufs)))[0]
                dd = np.abs(got - ref_t)
                dmax = [max(dmax[0], float(dd[:, :4].max())), max(dmax[1], float(dd[:, 4:].max()))]
            print(f"[FAST TAIL] state {r.fast_tail} | max difference from the ONNX Runtime tail on {len(imgs)} images: "
                  f"box {dmax[0]:.2e} px, score {dmax[1]:.2e}")
            ok_all &= dmax[0] <= 2e-2 and dmax[1] <= 1e-5

        # ---- consecutive different images: every tensor again (catches stale data between inferences) ----
        for k in range(1, args.stress + 1):
            img = imgs[k % len(imgs)][1]
            sim._run_npu_integer(img)
            r.run_npu_only(img)
            nbad = sum(1 for tid, t in enumerate(tens) if t["name"] in sim.last_t_map and tid not in nomat and not np.array_equal(
                r.read_tensor(tid), sim.last_t_map[t["name"]].reshape(t["shape"])))
            print(f"[STRESS image {k}] tensors differing: {nbad} of {len(tens) - len(nomat)}")
            ok_all &= nbad == 0

        # ---- COCO (silicon + CPU tail vs FP32 ONNX) ----
        if not args.skip_coco:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            tp = fp = fn = 0
            ious = []
            n_ref = n_npu = missed = extra = 0
            ious_c = []
            for _, arr in imgs:
                fp32 = sess.run(None, {in_name: np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)), dtype=np.float32)})[0]
                out, _ = r.run(arr)
                ref_b, npu_b = decode_yolov9_boxes(fp32), decode_yolov9_boxes(out[0])
                a, b, c, io = compare_boxes(ref_b, npu_b)
                tp += a; fp += b; fn += c; ious += io
                a, b, c, d, io = compare_confident_boxes(ref_b, npu_b)
                n_ref += a; n_npu += b; missed += c; extra += d; ious_c += io
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            miou = float(np.mean(ious)) if ious else 0.0
            print(f"[DETECTIONS {len(imgs)} images, NPU vs FP32 ONNX Runtime] TP={tp} FP={fp} FN={fn} | F1={f1 * 100:.1f}% | MeanIoU={miou:.3f}")
            # The verdict: confident detections (score >= 0.4, what Frigate gets) must agree, with a match allowed
            # down to 0.25. A single threshold (the line above) flips boxes near it, which on a few camera frames
            # with few objects says nothing about the quantization.
            agree = 1.0 - (missed + extra) / max(1, n_ref + n_npu)
            miou_c = float(np.mean(ious_c)) if ious_c else 1.0
            ok_det = agree >= 0.9 and miou_c >= 0.9
            note = "" if n_ref + n_npu else " (no confident objects in these images: only the tensor tests apply)"
            print(f"[CONFIDENT DETECTIONS score >= 0.40, matched down to 0.25] FP32 {n_ref}, NPU {n_npu} | "
                  f"missed {missed}, extra {extra} | MeanIoU={miou_c:.3f} -> {'PASS' if ok_det else 'FAIL'}{note}")
            ok_all &= ok_det
            del sess

        # ---- latency ----
        for _ in range(3):
            r.run(img0)
        r.step_prof(reset=True)
        e2e, sts = [], []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            _, st = r.run(img0)
            e2e.append((time.perf_counter() - t0) * 1e3)
            sts.append(st)
        med = {k: float(np.median([s[k] for s in sts])) for k in sts[0]}
        m_e2e = float(np.median(e2e))
        print(f"[LATENCY {args.iters} runs] end-to-end {m_e2e:.2f} ms ({1000 / m_e2e:.1f} FPS) | graph {med['total_ms']:.2f} | "
              f"NPU {med['npu_ioctl_ms']:.2f} | sync {med['bo_sync_ms']:.2f} | pack {med['pack_im2col_ms']:.2f} | "
              f"unpack {med['epilogue_ms']:.2f} | cpu-ops {med['other_ops_ms']:.2f} | tail {max(0.0, m_e2e - med['total_ms']):.2f} | "
              f"ioctls {int(med['ert_chunks_run'])} tiles {int(med['npu_tiles_run'])}")
        prof = r.step_prof() / args.iters
        agg = collections.defaultdict(lambda: np.zeros(5))
        for st, p in zip(r.steps, prof):
            if st["k"] == "seg":
                key = "SEG (direct convs)"
            elif st["k"] == "copy":
                key = "COPY"
            elif st["k"] == "stem":
                key = "STEM pack"
            else:
                op = ops[st["i"]]
                key = op["op_type"] + (" legacy" if op["op_type"] == "CONV2D_NHWC" else "")
            agg[key] += np.append(p, 1)
        print("  per step class [n | pack sync npu unpack/other ms]:")
        for k, v in sorted(agg.items(), key=lambda kv: -kv[1][:4].sum()):
            print(f"    {k:22s} n={int(v[4]):3d} | {v[0]:6.2f} {v[1]:6.2f} {v[2]:6.2f} {v[3]:6.2f}")
        if args.steps:
            for i, (st, p) in enumerate(zip(r.steps, prof)):
                if st["k"] == "seg":
                    kc = sum(xo["conv_info"][str(c)]["k_chunks"] * xo["conv_info"][str(c)]["tiles"] for c in st["convs"])
                    print(f"STEP {i} seg convs={len(st['convs'])} runs={st['runs']} tiles={st['tiles']} tilechunks={kc} npu_ms={p[2]:.4f}")
                else:
                    nm = st["k"] if st["k"] in ("copy", "stem") else ops[st["i"]]["op_type"]
                    print(f"STEP {i} {nm} pack={p[0]:.4f} sync={p[1]:.4f} npu={p[2]:.4f} other={p[3]:.4f}")
        r.close()
    print(f"\n>>> OVERALL: {'PASS' if ok_all else 'FAIL'} <<<")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
