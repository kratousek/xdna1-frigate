# SPDX-License-Identifier: Apache-2.0
"""Talk to a running detector (python3 -m xdnac.frigate_zmq) the way Frigate's ZMQ detector does, without Frigate:
the model handshake, then a number of inferences on one image; prints the detections and the round-trip time.

    python3 -m xdnac.zmq_check --endpoint tcp://127.0.0.1:5555 --model yolov9-s-320.onnx --image calib/frame.jpg

--model is the file name Frigate would send (the base name of `model.path` in Frigate's config); the detector looks for
<pkg-dir>/<name without extension>.xdnapkg. The image is resized to the model's input like Frigate's `nchw` + `float`
input (no letterbox), so the boxes are relative to the whole image.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

import cv2
import numpy as np
import zmq

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
          "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
          "hair drier", "toothbrush"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Check a running XDNA1 ZMQ detector without Frigate")
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--model", required=True, help="model file name as Frigate sends it, e.g. yolov9-s-320.onnx")
    ap.add_argument("--image", required=True, help="a JPEG/PNG image")
    ap.add_argument("--size", type=int, default=0, help="model input size (default: the number after the last '-' "
                                                        "in the model name, e.g. 320)")
    ap.add_argument("--count", type=int, default=20, help="number of inferences (default 20)")
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for each answer (default 60)")
    args = ap.parse_args()

    size = args.size
    if not size:
        m = re.search(r"-(\d+)(?:\.[A-Za-z]+)?$", args.model)
        if not m:
            sys.exit("cannot tell the input size from the model name: give --size")
        size = int(m.group(1))
    bgr = cv2.imread(args.image)
    if bgr is None:
        sys.exit(f"cannot read {args.image}")
    h0, w0 = bgr.shape[:2]
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) / 255.0)   # [1, 3, S, S], 0..1

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, int(args.timeout * 1000))
    sock.connect(args.endpoint)
    try:
        t0 = time.perf_counter()
        sock.send_multipart([json.dumps({"model_request": True, "model_name": args.model}).encode()])
        rep = json.loads(sock.recv_multipart()[0])
        print(f"handshake ({(time.perf_counter() - t0) * 1e3:.0f} ms): {rep}")
        if not (rep.get("model_available") and rep.get("model_loaded")):
            sys.exit("the detector does not have this model (see its log)")
        header = json.dumps({"shape": list(x.shape), "dtype": "float32", "model_type": "yolo-generic"}).encode()
        rtt, out = [], b""
        for _ in range(max(1, args.count)):
            t0 = time.perf_counter()
            sock.send_multipart([header, x.tobytes()])
            out = sock.recv()
            rtt.append((time.perf_counter() - t0) * 1e3)
    except zmq.Again:
        sys.exit(f"no answer from {args.endpoint} within {args.timeout:.0f} s")
    finally:
        sock.close(0)
        ctx.term()

    det = np.frombuffer(out, dtype=np.float32)
    if det.size != 120:
        sys.exit(f"unexpected answer: {det.size} floats instead of 20 x 6")
    det = det.reshape(20, 6)
    print(f"{len(rtt)} inferences, round trip median {np.median(rtt):.2f} ms (min {min(rtt):.2f}, max {max(rtt):.2f})")
    shown = 0
    for cls, score, y1, x1, y2, x2 in det:
        if score <= 0:
            continue
        name = COCO80[int(cls)] if 0 <= int(cls) < len(COCO80) else str(int(cls))
        print(f"  {name:14s} {score:.2f}  box x {x1 * w0:6.0f}..{x2 * w0:6.0f}  y {y1 * h0:6.0f}..{y2 * h0:6.0f} px")
        shown += 1
    if not shown:
        print("  (no detections above the detector's threshold)")


if __name__ == "__main__":
    main()
