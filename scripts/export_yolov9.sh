#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Export a YOLOv9 model to ONNX exactly the way the tested models were made: YOLOv9 repository commit 5b1ea9a,
# PyTorch 2.5.1 (CPU), ONNX opset 12, onnx 1.18.0, onnxsim 0.8.1. For s-320, m-320 and s-640 this reproduces
# the tested files byte for byte (see docs/MODELS.md for the checksums).
#
#   scripts/export_yolov9.sh <size: t|s|m|c|e> <input: 320|640|...> [out-dir]   -> <out-dir>/yolov9-<size>-<input>.onnx
#
# Needs git, curl and uv (https://docs.astral.sh/uv/; it provides the Python 3.11 that PyTorch 2.5.1 needs).
# Downloads about 1 GB the first time (PyTorch CPU and the YOLOv9 requirements); work directory: build/yolov9-export
# (or $XDNAC_EXPORT_DIR). The YOLOv9 code and weights are GPL-3.0: https://github.com/WongKinYiu/yolov9
set -euo pipefail
SIZE=${1:?usage: export_yolov9.sh <t|s|m|c|e> <input size> [out-dir]}
IMG=${2:?usage: export_yolov9.sh <t|s|m|c|e> <input size> [out-dir]}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${3:-$ROOT/models}"
OUT=$(cd "${3:-$ROOT/models}" && pwd)
W=${XDNAC_EXPORT_DIR:-$ROOT/build/yolov9-export}
COMMIT=5b1ea9a8b3f0ffe4fe0e203ec6232d788bb3fcff
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
mkdir -p "$W"
cd "$W"

if [ ! -f yolov9/export.py ]; then
  rm -rf yolov9
  git init -q yolov9
  git -C yolov9 fetch -q --depth 1 https://github.com/WongKinYiu/yolov9.git "$COMMIT"
  git -C yolov9 checkout -q FETCH_HEAD
fi
[ -f "yolov9-$SIZE.pt" ] || curl -fsSL -o "yolov9-$SIZE.pt" \
  "https://github.com/WongKinYiu/yolov9/releases/download/v0.1/yolov9-$SIZE-converted.pt"

VENV_TAG="torch-2.5.1 opencv-headless 1"           # change it when the pins below change: the venv is rebuilt
if [ "$(cat venv/.xdnac-ready 2>/dev/null)" != "$VENV_TAG" ]; then
  rm -rf venv
  uv venv -q --python 3.11 venv
  uv pip install -q --python venv/bin/python torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu
  # YOLOv9's requirements without torch (installed above), and OpenCV without GUI: opencv-python needs X11 libraries
  # (libxcb, libGL) that servers and containers usually lack; the export only imports OpenCV.
  grep -v -i -E "^(torch|torchvision)([^a-z]|$)" yolov9/requirements.txt \
    | sed -E 's/^opencv-python([^-a-z]|$)/opencv-python-headless\1/' > requirements-notorch.txt
  uv pip install -q --python venv/bin/python -r requirements-notorch.txt \
    "onnx==1.18.0" onnxruntime "onnx-simplifier==0.5.0" "onnxsim==0.8.1" "onnxscript==0.7.2" "onnx-ir==1.1.0" \
    "ml-dtypes==0.7.0" "setuptools<81"
  echo "$VENV_TAG" > venv/.xdnac-ready
fi

cp "yolov9-$SIZE.pt" yolov9/
(cd yolov9 && ../venv/bin/python export.py --weights "./yolov9-$SIZE.pt" --imgsz "$IMG" --simplify --include onnx \
   > "../export-$SIZE-$IMG.log" 2>&1) || { tail -20 "export-$SIZE-$IMG.log"; exit 1; }
if grep -q "simplifier failure" "export-$SIZE-$IMG.log"; then      # export.py only warns; the result would differ
  grep "simplifier failure" "export-$SIZE-$IMG.log"; exit 1
fi
mv "yolov9/yolov9-$SIZE.onnx" "$OUT/yolov9-$SIZE-$IMG.onnx"
rm -f "yolov9/yolov9-$SIZE.pt"
echo "exported $OUT/yolov9-$SIZE-$IMG.onnx ($(md5sum < "$OUT/yolov9-$SIZE-$IMG.onnx" | cut -d' ' -f1))"
