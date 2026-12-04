# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the tools: model input size, image loading, YOLOv9 output decoding and detection matching."""
from __future__ import annotations

import glob
import os
from typing import List, Tuple

import cv2
import numpy as np


def model_input_size(onnx_path: str) -> int:
    """Square input size of a YOLO ONNX model ([1, 3, S, S]); raises for anything else."""
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    if len(dims) != 4 or dims[1] != 3 or dims[2] <= 0 or dims[2] != dims[3]:
        raise ValueError(f"{onnx_path}: expected a fixed input [1, 3, S, S], got {dims}")
    return int(dims[2])


IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def image_paths(img_dir: str) -> List[str]:
    """Images of a directory in name order (the calibration uses the first 8)."""
    return sorted({p for pat in IMAGE_PATTERNS for p in glob.glob(os.path.join(img_dir, pat))})


def load_coco_images(img_dir: str, size: int, limit: int = 10) -> List[Tuple[str, np.ndarray]]:
    """The first `limit` images of a directory, RGB, plain resize to size x size, [1, H, W, 3] float32 in [0, 1]."""
    paths = image_paths(img_dir)[:limit]
    out = []
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        arr = (res.astype(np.float32) / 255.0)[None, ...]  # [1, H, W, 3]
        out.append((os.path.basename(p), arr))
    return out


def decode_yolov9_boxes(raw_out: np.ndarray, conf_th: float = 0.25, iou_th: float = 0.45):
    """Decode [1, 84, N] YOLOv9 output into NMS boxes [(x1, y1, x2, y2, score, cls)]."""
    pred = raw_out[0]
    if pred.shape[0] == 84:
        pred = pred.T  # [N, 84]
    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_ids)), cls_ids]
    keep = scores >= conf_th
    if not np.any(keep):
        return []
    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]
    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    order = np.argsort(-scores)
    kept = []
    while len(order) > 0:
        i = order[0]
        kept.append((float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(scores[i]), int(cls_ids[i])))
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(1e-6, (x2[i] - x1[i]) * (y2[i] - y1[i]))
        area_r = np.maximum(1e-6, (x2[rest] - x1[rest]) * (y2[rest] - y1[rest]))
        iou = inter / (area_i + area_r - inter)
        same_cls = (cls_ids[rest] == cls_ids[i])
        order = rest[~(same_cls & (iou > iou_th))]
    return kept


def box_iou(a, b) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def compare_boxes(ref_boxes, test_boxes, iou_th: float = 0.5) -> Tuple[int, int, int, List[float]]:
    matched = set()
    ious = []
    tp = 0
    for tb in test_boxes:
        best_j, best_iou = -1, 0.0
        for j, rb in enumerate(ref_boxes):
            if j in matched or rb[5] != tb[5]:
                continue
            v = box_iou(rb, tb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_th:
            matched.add(best_j)
            tp += 1
            ious.append(best_iou)
    fp = len(test_boxes) - tp
    fn = len(ref_boxes) - tp
    return tp, fp, fn, ious
