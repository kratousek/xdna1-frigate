# SPDX-License-Identifier: Apache-2.0
"""Frigate 0.17/0.18 ZMQ detector sidecar on the AMD XDNA1 NPU (Ryzen 7040/8040 "Phoenix"/"Hawk Point").

Implements the exact protocol of Frigate's `frigate/detectors/plugins/zmq_ipc.py`:
  1. Model handshake:
       REQ: [ {"model_request": true, "model_name": "yolov9-m-320.onnx"} ]
       REP: [ {"model_available": true, "model_loaded": true} ]
  2. Inference:
       REQ: [ {"shape": [...], "dtype": "uint8"|"float32", "model_type": "..."}, raw_tensor_bytes ]
       REP: [ (20, 6) float32 bytes: [class_id, score, ymin, xmin, ymax, xmax] normalized 0..1 ]

Usage (packages compiled with `python3 -m xdnac.compile`):
    OMP_NUM_THREADS=4 python3 -m xdnac.frigate_zmq \\
        --pkg-dir packages \\
        --preload yolov9-s-320 \\
        --endpoint tcp://0.0.0.0:5555
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np
import zmq

from .runtime_npu2 import XdnacNpuRunner2


def _stem(model_name: str) -> str:
    base = os.path.basename(model_name)
    for ext in (".xdnapkg", ".onnx", ".tflite"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return base


def _to_nhwc_f32(arr: np.ndarray) -> np.ndarray:
    """Accept Frigate's NCHW or NHWC, uint8 or float32 (normalized or 0..255) -> NHWC float32 [0, 1]."""
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        raise ValueError(f"Expected 3D/4D tensor, got shape {arr.shape}")
    # Convert NCHW (1, 3, H, W) -> NHWC (1, H, W, 3)
    if arr.shape[1] == 3 and arr.shape[3] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr, dtype=np.float32) * (1.0 / 255.0)
    out = np.ascontiguousarray(arr, dtype=np.float32)
    # Handle float_denorm (0..255) if configured in Frigate
    if out.size and float(out.max()) > 1.5:
        out = out * (1.0 / 255.0)
    return out


def post_process_yolo_frigate(
    predictions: np.ndarray,
    width: int,
    height: int,
    score_threshold: float = 0.4,
    nms_threshold: float = 0.4,
) -> np.ndarray:
    """Match Frigate 0.18 `frigate/util/model.py::__post_process_nms_yolo` exactly.

    Returns (20, 6) float32 sorted by descending score:
      [class_id, confidence, ymin/height, xmin/width, ymax/height, xmax/width]
    """
    pred = np.squeeze(predictions)
    if pred.ndim != 2:
        return np.zeros((20, 6), dtype=np.float32)
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T  # [N, 4 + nc]

    cls_scores = pred[:, 4:]
    scores = np.max(cls_scores, axis=1)
    keep = scores > score_threshold
    if not np.any(keep):
        return np.zeros((20, 6), dtype=np.float32)

    pred = pred[keep]
    scores = scores[keep]
    class_ids = np.argmax(pred[:, 4:], axis=1)

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = cx - bw * 0.5
    y1 = cy - bh * 0.5
    x2 = cx + bw * 0.5
    y2 = cy + bh * 0.5
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    # Class-agnostic greedy NMS (matches cv2.dnn.NMSBoxes used in Frigate's __post_process_nms_yolo)
    order = np.argsort(-scores)
    selected = []
    while order.size > 0 and len(selected) < 20:
        i = int(order[0])
        selected.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        denom = areas[i] + areas[rest] - inter
        iou = np.where(denom > 0.0, inter / denom, 0.0)
        order = rest[iou <= nms_threshold]

    detections = np.zeros((20, 6), dtype=np.float32)
    inv_w = 1.0 / float(width)
    inv_h = 1.0 / float(height)
    for out_i, idx in enumerate(selected):
        detections[out_i, 0] = float(class_ids[idx])
        detections[out_i, 1] = float(scores[idx])
        detections[out_i, 2] = float(np.clip(y1[idx] * inv_h, 0.0, 1.0))
        detections[out_i, 3] = float(np.clip(x1[idx] * inv_w, 0.0, 1.0))
        detections[out_i, 4] = float(np.clip(y2[idx] * inv_h, 0.0, 1.0))
        detections[out_i, 5] = float(np.clip(x2[idx] * inv_w, 0.0, 1.0))
    return detections


class XdnaFrigateServer:
    def __init__(
        self,
        pkg_dir: str,
        conf: float = 0.4,
        iou: float = 0.4,
        fallback_model: Optional[str] = None,
    ):
        self.pkg_dir = pkg_dir
        self.conf = conf
        self.iou = iou
        self.fallback_model = _stem(fallback_model) if fallback_model else None
        self.runner: Optional[XdnacNpuRunner2] = None
        self.loaded_stem: Optional[str] = None
        self.in_h = 0
        self.in_w = 0

    def _resolve_pkg(self, model_name: str) -> Tuple[Optional[str], Optional[str]]:
        st = _stem(model_name)
        cand = os.path.join(self.pkg_dir, f"{st}.xdnapkg")
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "program.json")):
            return st, cand
        if self.fallback_model:
            fb = os.path.join(self.pkg_dir, f"{self.fallback_model}.xdnapkg")
            if os.path.isdir(fb) and os.path.isfile(os.path.join(fb, "program.json")):
                return self.fallback_model, fb
        return None, None

    def load_model(self, model_name: str) -> Tuple[bool, bool]:
        st, pkg_path = self._resolve_pkg(model_name)
        if not pkg_path or not st:
            print(f"[xdna-zmq] Model '{model_name}' not found in {self.pkg_dir}", flush=True)
            return False, False
        if self.runner is not None and self.loaded_stem == st:
            return True, True
        if self.runner is not None:
            print(f"[xdna-zmq] Switching model {self.loaded_stem} -> {st}", flush=True)
            self.runner.close()
            self.runner = None
            self.loaded_stem = None
        try:
            t0 = time.perf_counter()
            r = XdnacNpuRunner2(pkg_path)
            sh = r.in_meta["shape"]  # [1, H, W, 3]
            h, w = int(sh[1]), int(sh[2])
            # Run 3 warmup passes so fast_tail transitions check -> on and NPU caches are hot
            dummy = np.zeros((1, h, w, 3), dtype=np.float32)
            for _ in range(3):
                r.run(dummy)
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.runner = r
            self.loaded_stem = st
            self.in_h, self.in_w = h, w
            print(
                f"[xdna-zmq] Loaded {st}.xdnapkg ({w}x{h}, fast_tail={r.fast_tail}) in {dt_ms:.0f} ms",
                flush=True,
            )
            return True, True
        except Exception as exc:  # noqa: BLE001
            print(f"[xdna-zmq] Failed to load {pkg_path}: {exc}", file=sys.stderr, flush=True)
            return True, False

    def infer(self, header: Dict, payload: bytes) -> Tuple[np.ndarray, float, float]:
        if self.runner is None:
            return np.zeros((20, 6), dtype=np.float32), 0.0, 0.0
        t0 = time.perf_counter()
        shape = tuple(header["shape"])
        dtype = np.dtype(header["dtype"])
        arr = np.frombuffer(payload, dtype=dtype).reshape(shape)
        x = _to_nhwc_f32(arr)
        if x.shape[1] != self.in_h or x.shape[2] != self.in_w:
            raise ValueError(
                f"Input shape {x.shape} does not match loaded model {self.loaded_stem} ({self.in_h}x{self.in_w})"
            )
        outs, stats = self.runner.run(x)
        dets = post_process_yolo_frigate(
            outs[0],
            width=self.in_w,
            height=self.in_h,
            score_threshold=self.conf,
            nms_threshold=self.iou,
        )
        e2e_ms = (time.perf_counter() - t0) * 1e3
        return dets, e2e_ms, float(stats.get("npu_ioctl_ms", 0.0))

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
            self.runner = None


def main() -> None:
    ap = argparse.ArgumentParser(description="Frigate 0.17/0.18 ZMQ IPC detector sidecar on AMD XDNA1")
    ap.add_argument("--pkg-dir", default="packages", help="Directory containing *.xdnapkg")
    ap.add_argument("--endpoint", default="tcp://0.0.0.0:5555", help="ZMQ REP bind endpoint (tcp:// or ipc://)")
    ap.add_argument("--preload", default="", help="Model name to preload & warm up before serving (e.g. yolov9-m-320)")
    ap.add_argument("--fallback-model", default="", help="Fallback model stem if requested model_name is not found")
    ap.add_argument("--conf", type=float, default=0.4, help="Confidence threshold (Frigate default: 0.4)")
    ap.add_argument("--iou", type=float, default=0.4, help="NMS IoU threshold (Frigate default: 0.4)")
    ap.add_argument("--log-every", type=int, default=100, help="Log latency summary every N inferences (0 = off)")
    args = ap.parse_args()

    srv = XdnaFrigateServer(
        pkg_dir=args.pkg_dir,
        conf=args.conf,
        iou=args.iou,
        fallback_model=args.fallback_model or None,
    )
    if args.preload:
        avail, loaded = srv.load_model(args.preload)
        if not (avail and loaded):
            sys.exit(1)

    if args.endpoint.startswith("ipc://"):
        sock_path = args.endpoint[len("ipc://") :]
        os.makedirs(os.path.dirname(sock_path), exist_ok=True)
        if os.path.exists(sock_path):
            os.unlink(sock_path)

    zctx = zmq.Context()
    sock = zctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(args.endpoint)
    if args.endpoint.startswith("ipc://"):
        os.chmod(args.endpoint[len("ipc://") :], 0o666)

    stop = False

    def _on_sig(signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)

    print(
        f"[xdna-zmq] Listening on {args.endpoint} (pkg_dir={args.pkg_dir}, conf={args.conf}, iou={args.iou})",
        flush=True,
    )

    e2e_win: deque[float] = deque(maxlen=max(1, args.log_every))
    npu_win: deque[float] = deque(maxlen=max(1, args.log_every))
    n_req = 0

    try:
        while not stop:
            ev = dict(poller.poll(250))
            if sock not in ev:
                continue
            frames = sock.recv_multipart()
            try:
                header = json.loads(frames[0].decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                print(f"[xdna-zmq] Invalid header frame: {exc}", file=sys.stderr, flush=True)
                sock.send(np.zeros((20, 6), dtype=np.float32).tobytes())
                continue

            if header.get("model_request"):
                mname = header.get("model_name", "")
                avail, loaded = srv.load_model(mname)
                rep = {"model_available": avail, "model_loaded": loaded}
                print(f"[xdna-zmq] Handshake model_request='{mname}' -> {rep}", flush=True)
                sock.send_multipart([json.dumps(rep).encode("utf-8")])
                continue

            if header.get("model_data"):
                mname = header.get("model_name", "")
                # Precompiled .xdnapkg models must be compiled ahead of time with codegen2
                avail, loaded = srv.load_model(mname)
                rep = {"model_saved": avail, "model_loaded": loaded}
                print(f"[xdna-zmq] model_data='{mname}' -> {rep}", flush=True)
                sock.send_multipart([json.dumps(rep).encode("utf-8")])
                continue

            if len(frames) < 2:
                sock.send(np.zeros((20, 6), dtype=np.float32).tobytes())
                continue

            try:
                dets, e2e_ms, npu_ms = srv.infer(header, frames[1])
                sock.send(dets.tobytes())
                n_req += 1
                e2e_win.append(e2e_ms)
                npu_win.append(npu_ms)
                if args.log_every and n_req % args.log_every == 0:
                    med_e2e = float(np.median(e2e_win))
                    med_npu = float(np.median(npu_win))
                    print(
                        f"[xdna-zmq] reqs={n_req} model={srv.loaded_stem} "
                        f"median e2e={med_e2e:.2f} ms (NPU={med_npu:.2f} ms)",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"[xdna-zmq] Inference error: {exc}", file=sys.stderr, flush=True)
                sock.send(np.zeros((20, 6), dtype=np.float32).tobytes())
    finally:
        print("[xdna-zmq] Shutting down cleanly...", flush=True)
        sock.close(linger=0)
        zctx.term()
        srv.close()


if __name__ == "__main__":
    main()
