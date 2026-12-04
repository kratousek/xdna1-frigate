# SPDX-License-Identifier: Apache-2.0
"""COCO val2017 evaluation and stress benchmark of the XDNA1 NPU (engine xopt_v9) against FP32 ONNX Runtime.

    python3 -m xdnac.eval_coco --coco-dir coco --models-dir models --images-dir calib \
        --models yolov9-s-320.onnx --fp32-limit 500 --npu-limit 500

--coco-dir must contain val2017/ and annotations/instances_val2017.json. Packages are compiled into --out-dir if they
are missing (calibration: the first 8 images of --images-dir). Results also go to --save-json.


Supports:
  - Official pycocotools COCOeval (mAP@0.50:0.95, mAP@0.50, mAP@0.75, AP_S/M/L)
  - Per-class AP for Frigate-relevant classes (person, car, truck, bus, bicycle, motorcycle, dog, cat, bird)
  - 1:1 XDNA1 (W8A16) vs FP32 ONNX Runtime comparison (delta-mAP + operational conf=0.25 F1/IoU)
  - Full 5,000-image continuous silicon stress test (latency percentiles, RSS leak check, ioctls/tiles)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from . import codegen as _cg
from .compile import compile_model
from .runtime_npu2 import XdnacNpuRunner2
from .evalutil import compare_boxes, decode_yolov9_boxes, model_input_size

FRIGATE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog"]


def letterbox_rgb(bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, int, int]:
    """Standard YOLO letterbox resize -> [1, size, size, 3] float32 RGB in [0, 1]."""
    h, w = bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (w, h) != (nw, nh):
        interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    else:
        resized = bgr
    dw = (size - nw) / 2.0
    dh = (size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    arr = np.ascontiguousarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    return arr[None, ...], r, left, top


def decode_coco_detections(
    raw_out: np.ndarray,
    img_id: int,
    orig_h: int,
    orig_w: int,
    scale: float,
    pad_left: int,
    pad_top: int,
    cat_ids: List[int],
    conf_th: float = 0.001,
    iou_th: float = 0.65,
    max_det: int = 300,
) -> List[Dict]:
    """Multi-label batched NMS matching standard YOLOv9/Ultralytics COCOeval protocol."""
    pred = raw_out[0]
    if pred.shape[0] == 84:
        pred = pred.T  # [N, 84]
    cls_scores = pred[:, 4:]
    # Multi-label threshold
    anchor_idx, cls_idx = np.nonzero(cls_scores > conf_th)
    if anchor_idx.size == 0:
        return []
    scores = cls_scores[anchor_idx, cls_idx]
    if scores.size > 30000:
        top_sel = np.argpartition(-scores, 30000)[:30000]
        anchor_idx = anchor_idx[top_sel]
        cls_idx = cls_idx[top_sel]
        scores = scores[top_sel]

    boxes = pred[anchor_idx, :4]  # cx, cy, w, h in letterbox space
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - bw * 0.5
    y1 = cy - bh * 0.5

    # Class-offset batched NMS in OpenCV C++
    off = cls_idx.astype(np.float32) * 4096.0
    nms_boxes = np.stack([x1 + off, y1 + off, bw, bh], axis=1).tolist()
    keep = cv2.dnn.NMSBoxes(nms_boxes, scores.astype(float).tolist(), conf_th, iou_th)
    if len(keep) == 0:
        return []
    keep = np.asarray(keep).ravel()
    if keep.size > max_det:
        order = np.argsort(-scores[keep])[:max_det]
        keep = keep[order]

    # Map kept boxes back to original image COCO [x, y, w, h]
    inv_s = 1.0 / scale
    kx1 = np.clip((x1[keep] - pad_left) * inv_s, 0.0, float(orig_w))
    ky1 = np.clip((y1[keep] - pad_top) * inv_s, 0.0, float(orig_h))
    kx2 = np.clip((x1[keep] + bw[keep] - pad_left) * inv_s, 0.0, float(orig_w))
    ky2 = np.clip((y1[keep] + bh[keep] - pad_top) * inv_s, 0.0, float(orig_h))
    kw = kx2 - kx1
    kh = ky2 - ky1
    kscores = scores[keep]
    kcls = cls_idx[keep]

    dets = []
    for i in range(keep.size):
        if kw[i] <= 0.0 or kh[i] <= 0.0:
            continue
        dets.append({
            "image_id": img_id,
            "category_id": cat_ids[int(kcls[i])],
            "bbox": [round(float(kx1[i]), 2), round(float(ky1[i]), 2), round(float(kw[i]), 2), round(float(kh[i]), 2)],
            "score": round(float(kscores[i]), 5),
        })
    return dets


def run_cocoeval(coco_gt: COCO, dets: List[Dict], img_ids: List[int]) -> Dict[str, object]:
    if not dets:
        return {"ap": 0.0, "ap50": 0.0, "ap75": 0.0, "ap_s": 0.0, "ap_m": 0.0, "ap_l": 0.0, "per_class": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    s = ev.stats
    # Per-class AP@0.50:0.95 and AP@0.50 from precision tensor [T, R, K, A, M]
    # T=10 (0.50..0.95), K=80, A=0 (all), M=2 (maxDets=100)
    prec = ev.eval["precision"]
    cat_ids = list(ev.params.catIds)
    id_to_name = {c["id"]: c["name"] for c in coco_gt.loadCats(cat_ids)}
    per_class = {}
    for k, cid in enumerate(cat_ids):
        name = id_to_name[cid]
        if name in FRIGATE_CLASSES:
            p_all = prec[:, :, k, 0, 2]
            p_50 = prec[0, :, k, 0, 2]
            ap_c = float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else float("nan")
            ap50_c = float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else float("nan")
            per_class[name] = (ap_c, ap50_c)

    return {
        "ap": float(s[0]),
        "ap50": float(s[1]),
        "ap75": float(s[2]),
        "ap_s": float(s[3]),
        "ap_m": float(s[4]),
        "ap_l": float(s[5]),
        "per_class": per_class,
    }


def get_rss_mb() -> float:
    with open("/proc/self/statm") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)


def ensure_package(onnx_path: str, mname: str, calib_dir: str, out_dir: str, engine: str) -> str:
    """The model's package in out_dir; compiled (xdnac.compile) when missing or made for another engine."""
    pkg = os.path.join(out_dir, f"{mname}.xdnapkg")
    prog_path = os.path.join(pkg, "program.json")
    if os.path.isfile(prog_path):
        p = json.load(open(prog_path))
        if p.get("tile_name") == engine and "waits" in p.get("xopt", {}).get("stat", {}):
            return pkg
    return compile_model(onnx_path, calib_dir, out_dir, verbose=False)


def evaluate_model(
    onnx_path: str,
    coco_gt: COCO,
    img_dir: str,
    img_metas: List[Dict],
    fp32_limit: int,
    npu_limit: int,
    calib_dir: str,
    out_dir: str,
    engine: str,
) -> Dict:
    mname = os.path.splitext(os.path.basename(onnx_path))[0]
    size = model_input_size(onnx_path)
    cat_ids = sorted(coco_gt.getCatIds())
    assert len(cat_ids) == 80 and cat_ids[0] == 1 and cat_ids[2] == 3

    print(f"\n================================================================================")
    print(f"=== COCO val2017 BENCHMARK: {mname} ({size}x{size}, engine={engine}) ===")
    print(f"================================================================================")

    pkg = ensure_package(onnx_path, mname, calib_dir, out_dir, engine)
    runner = XdnacNpuRunner2(pkg)

    # Warmup (also triggers fast_tail self-check -> "on")
    dummy = np.zeros((1, size, size, 3), dtype=np.float32)
    for _ in range(4):
        runner.run(dummy)
    print(f"[Setup] pkg={pkg} | fast_tail={runner.fast_tail} | act_bo={runner.xo['act_bytes']/1e6:.1f} MB")

    # ---- PHASE A: Full NPU silicon pass over npu_limit images (up to 5,000!) ----
    sub_npu = img_metas[:npu_limit]
    npu_dets: List[Dict] = []
    npu_dets_fp32_sub: List[Dict] = []
    npu_boxes_op: Dict[int, List] = {}  # conf=0.25 boxes for first fp32_limit images

    e2e_ms: List[float] = []
    npu_ms: List[float] = []
    tot_ioctls = 0
    tot_tiles = 0
    rss_start = get_rss_mb()
    rss_after_warmup = rss_start
    t_wall0 = time.perf_counter()

    for idx, im in enumerate(sub_npu):
        img_id = int(im["id"])
        bgr = cv2.imread(os.path.join(img_dir, im["file_name"]))
        assert bgr is not None, im["file_name"]
        oh, ow = bgr.shape[:2]
        inp, sc, pl, pt = letterbox_rgb(bgr, size)

        t0 = time.perf_counter()
        out_list, st = runner.run(inp)
        e2e_ms.append((time.perf_counter() - t0) * 1e3)
        npu_ms.append(float(st["npu_ioctl_ms"]))
        tot_ioctls += int(st["ert_chunks_run"])
        tot_tiles += int(st["npu_tiles_run"])

        dets = decode_coco_detections(out_list[0], img_id, oh, ow, sc, pl, pt, cat_ids)
        npu_dets.extend(dets)
        if idx < fp32_limit:
            npu_dets_fp32_sub.extend(dets)
            npu_boxes_op[img_id] = decode_yolov9_boxes(out_list[0], conf_th=0.25, iou_th=0.45)

        if idx == 10:
            rss_after_warmup = get_rss_mb()
        if (idx + 1) % 1000 == 0 or (idx + 1) == len(sub_npu):
            el = time.perf_counter() - t_wall0
            print(f"  [NPU] {idx+1:4d}/{len(sub_npu)} imgs | wall={el:.1f}s | med_e2e={np.median(e2e_ms):.2f}ms | med_npu={np.median(npu_ms):.2f}ms | RSS={get_rss_mb():.1f}MB", flush=True)

    wall_s = time.perf_counter() - t_wall0
    rss_end = get_rss_mb()
    runner.close()

    # Official COCOeval on full NPU pass
    npu_full_ids = [int(im["id"]) for im in sub_npu]
    res_npu_full = run_cocoeval(coco_gt, npu_dets, npu_full_ids)

    # ---- PHASE B: FP32 ONNX Runtime reference on first fp32_limit images (1:1 comparison!) ----
    sub_fp = img_metas[:fp32_limit]
    fp_ids = [int(im["id"]) for im in sub_fp]
    res_npu_sub = run_cocoeval(coco_gt, npu_dets_fp32_sub, fp_ids) if fp32_limit < len(sub_npu) else res_npu_full

    res_fp_sub = None
    op_agree = None
    if fp32_limit > 0:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        fp_dets: List[Dict] = []
        fp_ms: List[float] = []
        tp = fp = fn = 0
        ious: List[float] = []
        t_fp0 = time.perf_counter()
        for idx, im in enumerate(sub_fp):
            img_id = int(im["id"])
            bgr = cv2.imread(os.path.join(img_dir, im["file_name"]))
            oh, ow = bgr.shape[:2]
            inp, sc, pl, pt = letterbox_rgb(bgr, size)
            nchw = np.ascontiguousarray(np.transpose(inp, (0, 3, 1, 2)), dtype=np.float32)
            t0 = time.perf_counter()
            raw = sess.run(None, {in_name: nchw})[0]
            fp_ms.append((time.perf_counter() - t0) * 1e3)
            fp_dets.extend(decode_coco_detections(raw, img_id, oh, ow, sc, pl, pt, cat_ids))
            ref_b = decode_yolov9_boxes(raw, conf_th=0.25, iou_th=0.45)
            a, b, c, io_l = compare_boxes(ref_b, npu_boxes_op[img_id])
            tp += a; fp += b; fn += c; ious.extend(io_l)
            if (idx + 1) % 250 == 0 or (idx + 1) == len(sub_fp):
                print(f"  [FP32 CPU] {idx+1:4d}/{len(sub_fp)} imgs | wall={time.perf_counter()-t_fp0:.1f}s | med={np.median(fp_ms):.2f}ms", flush=True)
        del sess
        res_fp_sub = run_cocoeval(coco_gt, fp_dets, fp_ids)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        op_agree = {
            "tp": tp, "fp": fp, "fn": fn,
            "f1": f1, "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "fp32_med_ms": float(np.median(fp_ms)),
        }

    # ---- Print clean summary ----
    a_e2e = np.asarray(e2e_ms)
    a_npu = np.asarray(npu_ms)
    print(f"\n--- SUMMARY: {mname} ---")
    if res_fp_sub is not None:
        print(
            f"[1:1 on {fp32_limit} imgs] "
            f"FP32 mAP={res_fp_sub['ap']*100:.2f}% (AP50={res_fp_sub['ap50']*100:.2f}%) | "
            f"XDNA1 mAP={res_npu_sub['ap']*100:.2f}% (AP50={res_npu_sub['ap50']*100:.2f}%) | "
            f"d_mAP={(res_npu_sub['ap']-res_fp_sub['ap'])*100:+.2f} pp (d_AP50={(res_npu_sub['ap50']-res_fp_sub['ap50'])*100:+.2f} pp)"
        )
        print(
            f"[Frigate conf=0.25 on {fp32_limit} imgs vs FP32] "
            f"TP={op_agree['tp']} FP={op_agree['fp']} FN={op_agree['fn']} | "
            f"F1={op_agree['f1']*100:.2f}% | MeanIoU={op_agree['mean_iou']:.4f} | "
            f"CPU FP32 med={op_agree['fp32_med_ms']:.2f}ms vs XDNA1 med={np.median(a_e2e):.2f}ms "
            f"({op_agree['fp32_med_ms']/np.median(a_e2e):.2f}x speedup)"
        )
    print(
        f"[FULL {len(sub_npu)} imgs XDNA1 Silicon] "
        f"mAP@50:95={res_npu_full['ap']*100:.2f}% | mAP@50={res_npu_full['ap50']*100:.2f}% | "
        f"mAP@75={res_npu_full['ap75']*100:.2f}% | AP_S={res_npu_full['ap_s']*100:.2f}% | "
        f"AP_M={res_npu_full['ap_m']*100:.2f}% | AP_L={res_npu_full['ap_l']*100:.2f}%"
    )
    print(
        f"[STRESS & LATENCY ({len(sub_npu)} continuous imgs)] "
        f"e2e min={np.min(a_e2e):.2f}ms med={np.median(a_e2e):.2f}ms p95={np.percentile(a_e2e,95):.2f}ms p99={np.percentile(a_e2e,99):.2f}ms "
        f"({1000.0/np.median(a_e2e):.1f} FPS) | NPU min={np.min(a_npu):.2f}ms med={np.median(a_npu):.2f}ms | "
        f"wall={wall_s:.1f}s | ioctls={tot_ioctls} | tiles={tot_tiles} | "
        f"RSS {rss_after_warmup:.1f}->{rss_end:.1f} MB (delta {rss_end-rss_after_warmup:+.1f} MB)"
    )
    print("  Frigate classes (full NPU AP@50:95 / AP@50" + (f" | {fp32_limit}-img d_AP vs FP32" if res_fp_sub else "") + "):")
    f_aps = []
    for cname in FRIGATE_CLASSES:
        ap_f, ap50_f = res_npu_full["per_class"].get(cname, (float("nan"), float("nan")))
        f_aps.append(ap_f)
        extra = ""
        if res_fp_sub is not None:
            ap_n = res_npu_sub["per_class"][cname][0]
            ap_r = res_fp_sub["per_class"][cname][0]
            extra = f" | {fp32_limit}img: NPU {ap_n*100:5.2f}% vs FP32 {ap_r*100:5.2f}% ({(ap_n-ap_r)*100:+.2f} pp)"
        print(f"    {cname:12s}: {ap_f*100:5.2f}% / {ap50_f*100:5.2f}%{extra}")
    print(f"    {'MEAN(9)':12s}: {np.nanmean(f_aps)*100:5.2f}%")

    return {
        "model": mname,
        "npu_full": res_npu_full,
        "npu_sub": res_npu_sub,
        "fp32_sub": res_fp_sub,
        "op_agree": op_agree,
        "latency": {
            "min_e2e_ms": float(np.min(a_e2e)),
            "med_e2e_ms": float(np.median(a_e2e)),
            "p95_e2e_ms": float(np.percentile(a_e2e, 95)),
            "p99_e2e_ms": float(np.percentile(a_e2e, 99)),
            "min_npu_ms": float(np.min(a_npu)),
            "med_npu_ms": float(np.median(a_npu)),
            "wall_s": wall_s,
            "ioctls": tot_ioctls,
            "tiles": tot_tiles,
            "rss_start_mb": rss_after_warmup,
            "rss_end_mb": rss_end,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-dir", default="coco", help="contains val2017/ and annotations/instances_val2017.json")
    ap.add_argument("--models-dir", default="models", help="directory with the ONNX models")
    ap.add_argument("--images-dir", default="calib", help="calibration images (the first 8 are used)")
    ap.add_argument("--out-dir", default="packages", help="compiled packages (compiled here if missing)")
    ap.add_argument("--models", nargs="+", default=["yolov9-s-320.onnx"])
    ap.add_argument("--fp32-limit", type=int, default=500, help="images for the FP32 reference and the comparison")
    ap.add_argument("--npu-limit", type=int, default=5000, help="images for the NPU mAP and the stress run")
    ap.add_argument("--save-json", default="coco_eval_results.json")
    args = ap.parse_args()

    ann_path = os.path.join(args.coco_dir, "annotations", "instances_val2017.json")
    img_dir = os.path.join(args.coco_dir, "val2017")
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(ann_path)
    img_ids = sorted(coco_gt.getImgIds())
    img_metas = coco_gt.loadImgs(img_ids)
    print(f"[COCO val2017] Loaded {len(img_metas)} images from {args.coco_dir}")

    results = []
    for m in args.models:
        r = evaluate_model(
            os.path.join(args.models_dir, m),
            coco_gt, img_dir, img_metas,
            args.fp32_limit, args.npu_limit,
            args.images_dir, args.out_dir, _cg.DYNK_ENGINE_NAME,
        )
        results.append(r)

    with open(args.save_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON results to {args.save_json}")


if __name__ == "__main__":
    main()
