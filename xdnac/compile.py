# SPDX-License-Identifier: Apache-2.0
"""Compile YOLO ONNX models into packages for the XDNA1 NPU (engine xopt_v9). Runs on the CPU only.

    python3 -m xdnac.compile models/yolov9-s-320.onnx [more.onnx ...] --calib-dir calib --out-dir packages

--address-mode auto (default) uses absolute DMA addresses only if this machine has an XDNA1 NPU with tested firmware
(faster), and otherwise lets the firmware patch the addresses (any firmware); see xdnac/device.py. A package compiled
with absolute addresses refuses to load on other firmware, so compile on the machine that runs the detector.

The first 8 images of --calib-dir (name order; JPEG or PNG) calibrate the quantization; frames from your own cameras
are a good choice. Every model becomes <out-dir>/<model name>.xdnapkg, which `python3 -m xdnac.frigate_zmq` serves
and `python3 -m xdnac.verify2` checks on the NPU.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time

from . import codegen as _cg
from .codegen2 import compile_to_xdnapkg2
from .device import address_mode
from .evalutil import load_coco_images, model_input_size
from .frontend import compile_onnx_to_xdna_ir
from .quantizer import quantize_graph

CALIB_IMAGES = 8


def compile_model(onnx_path: str, calib_dir: str, out_dir: str, verbose: bool = False, address: str = "auto") -> str:
    """ONNX model -> <out_dir>/<model name>.xdnapkg; returns the package path. address: auto | abs | patch."""
    mname = os.path.splitext(os.path.basename(onnx_path))[0]
    size = model_input_size(onnx_path)
    imgs = load_coco_images(calib_dir, size=size, limit=CALIB_IMAGES)
    if len(imgs) < CALIB_IMAGES:
        raise SystemExit(f"need at least {CALIB_IMAGES} calibration images in {calib_dir} (found {len(imgs)})")
    _cg.set_engine(_cg.DYNK_ENGINE_NAME)
    os.makedirs(out_dir, exist_ok=True)
    pkg = os.path.join(out_dir, f"{mname}.xdnapkg")
    ir_dir = tempfile.mkdtemp(prefix=f".{mname}_ir_", dir=out_dir)
    try:
        g, w = compile_onnx_to_xdna_ir(onnx_path, ir_dir, model_name=mname)
        gq, wq = quantize_graph(g, w, precision="w8a16", calib_inputs_nhwc=[a for _, a in imgs])
        compile_to_xdnapkg2(gq, wq, pkg, verbose=verbose, abs_addr=address_mode(address) == "abs")
    finally:
        shutil.rmtree(ir_dir, ignore_errors=True)
    return pkg


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile YOLO ONNX models for the AMD XDNA1 NPU (engine xopt_v9)")
    ap.add_argument("models", nargs="+", help="ONNX model files (YOLOv9 exported as the Frigate docs describe)")
    ap.add_argument("--calib-dir", default="calib", help="calibration images (JPEG/PNG, the first 8 are used)")
    ap.add_argument("--out-dir", default="packages", help="where the packages go (default: packages)")
    ap.add_argument("--address-mode", choices=("auto", "abs", "patch"), default="auto",
                    help="absolute DMA addresses (abs, tested firmware only) or firmware address patching (patch); "
                         "auto = abs on an XDNA1 NPU with tested firmware, else patch")
    ap.add_argument("--verbose", action="store_true", help="print the code generator's statistics")
    args = ap.parse_args()
    mode = address_mode(args.address_mode)
    for path in args.models:
        t0 = time.time()
        pkg = compile_model(path, args.calib_dir, args.out_dir, verbose=args.verbose, address=mode)
        print(f"compiled {path} -> {pkg} ({time.time() - t0:.0f} s, addresses: {mode})", flush=True)


if __name__ == "__main__":
    main()
