#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Install the XDNA1 detector for Frigate on this machine, the steps of docs/SETUP.md in one go:
# check the NPU, install the packages, build the runtime, export the model, take calibration frames from Frigate,
# compile the model and test it on the NPU, set up the systemd service, and print the configuration for Frigate.
#
#   git clone https://github.com/kratousek/xdna1-frigate.git /opt/xdna1-frigate
#   /opt/xdna1-frigate/scripts/install.sh --frigate http://<Frigate address>:5000
#
# Run it as root on the machine (or container) with the NPU. It can be run again: it reuses what is already there
# (venv, model, calibration images) and compiles and tests the model again. Details go to build/install.log.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

MODEL=yolov9-m-320
ONNX=""
FRIGATE=""
CALIB=""
PORT=5555
BIND=0.0.0.0
SERVICE=1
APT=1
SVC_NAME=xdna1-detector
SVC_FILE=/etc/systemd/system/$SVC_NAME.service

usage() {
  cat <<EOF
Usage: scripts/install.sh [options]

  --frigate URL      Frigate's address with its API port 5000, e.g. http://192.0.2.20:5000:
                     the calibration frames are taken from your cameras through it
  --calib-dir DIR    use the images in DIR (at least 8 JPEG/PNG) instead of frames from Frigate
  --model NAME       yolov9-m-320 (default), yolov9-s-320 or yolov9-s-640 (other YOLOv9 sizes are untested)
  --onnx FILE        use this ONNX model instead of exporting one; its file name becomes the model name
  --port N           detector port (default 5555)
  --bind ADDR        address the detector listens on (default 0.0.0.0 = all)
  --no-service       do not install the systemd service
  --no-apt           do not install system packages with apt
  -h, --help         this help

Without --frigate and --calib-dir it uses the images already in calib/.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --frigate) FRIGATE=${2:?--frigate needs a URL}; shift 2 ;;
    --calib-dir) CALIB=${2:?--calib-dir needs a directory}; shift 2 ;;
    --model) MODEL=${2:?--model needs a name}; shift 2 ;;
    --onnx) ONNX=${2:?--onnx needs a file}; shift 2 ;;
    --port) PORT=${2:?--port needs a number}; shift 2 ;;
    --bind) BIND=${2:?--bind needs an address}; shift 2 ;;
    --no-service) SERVICE=0; shift ;;
    --no-apt) APT=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1"; usage; exit 2 ;;
  esac
done

# paths given relative to the current directory, before moving to the repository
[ -z "$CALIB" ] || CALIB=$(realpath -m "$CALIB")
[ -z "$ONNX" ] || ONNX=$(realpath -m "$ONNX")
cd "$ROOT"
mkdir -p build
LOG="$ROOT/build/install.log"
echo "=== install.sh $(date -Is) $*" >>"$LOG"
STEP=0
step() { STEP=$((STEP + 1)); echo; echo "[$STEP/9] $*"; echo "=== [$STEP] $*" >>"$LOG"; }
die() { echo; echo "ERROR: $*" >&2; exit 1; }
run() {  # run a command with its output in the log; on failure show the end of the log and stop
  echo "+ $*" >>"$LOG"
  if ! "$@" >>"$LOG" 2>&1; then
    echo; echo "FAILED: $*" >&2; echo "--- last lines of $LOG:" >&2; tail -n 25 "$LOG" >&2; exit 1
  fi
}

[ "$(id -u)" = 0 ] || die "run it as root (sudo $0 ...)"

# --- model name and input size
if [ -n "$ONNX" ]; then
  [ -f "$ONNX" ] || die "no such file: $ONNX"
  MODEL=$(basename "$ONNX" .onnx)
else
  MODEL=yolov9-${MODEL#yolov9-}
  MODEL=${MODEL%.onnx}
  [[ $MODEL =~ ^yolov9-([tsmce])-([0-9]+)$ ]] || die "--model: expected a name like yolov9-m-320, got $MODEL"
  SIZE=${BASH_REMATCH[1]}
  IMG=${BASH_REMATCH[2]}
  (( IMG % 32 == 0 )) || die "--model: the input size must be a multiple of 32"
  case "$MODEL" in
    yolov9-s-320|yolov9-m-320|yolov9-s-640) ;;
    *) echo "note: $MODEL is untested; the test on the NPU shows whether it works" ;;
  esac
fi

step "Checking the NPU"
DEV=/dev/accel/accel0
if [ ! -e "$DEV" ]; then
  echo "  $DEV does not exist. Possible causes:"
  echo "  - the NPU is switched off in the firmware setup (BIOS/UEFI; may be called IPU or NPU)"
  echo "  - the kernel is older than 6.14 (this one: $(uname -r)) or the NPU firmware is missing"
  echo "    (/lib/firmware/amdnpu/1502_00/, from the linux-firmware package)"
  echo "  - in a container: the device is not passed in (see docs/FRIGATE.md, Proxmox LXC)"
  exit 1
fi
SYS=/sys/class/accel/accel0/device
ID="$(cat "$SYS/vendor" 2>/dev/null || true):$(cat "$SYS/device" 2>/dev/null || true)"
case "$ID" in
  0x1022:0x1502) echo "  XDNA1 NPU (1022:1502), firmware $(cat "$SYS/fw_version" 2>/dev/null || echo unknown)" ;;
  :) echo "  $DEV present (PCI id not readable here, checked again in step 4)" ;;
  *) die "the NPU is ${ID//0x/}, not an XDNA1 NPU (1022:1502); this project does not support it" ;;
esac
ulimit -l unlimited 2>/dev/null || true

step "Installing system packages"
if [ "$APT" = 1 ] && command -v apt-get >/dev/null; then
  MISSING=""
  for p in python3-venv g++ git curl linux-libc-dev ca-certificates; do
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || MISSING="$MISSING $p"
  done
  if [ -n "$MISSING" ]; then
    echo "  apt install$MISSING"
    run apt-get update -q
    # shellcheck disable=SC2086  # one word per package
    run env DEBIAN_FRONTEND=noninteractive apt-get install -y -q $MISSING
  else
    echo "  all there"
  fi
else
  for c in python3 g++ git curl; do
    command -v "$c" >/dev/null || die "$c is missing: install it, and the Linux UAPI headers and Python's venv module"
  done
  echo "  skipped apt; python3, g++, git and curl are there"
fi

step "Python environment and runtime library"
if [ ! -x venv/bin/python ]; then
  run python3 -m venv venv
fi
run venv/bin/pip install -q -r requirements.txt
echo "  venv: $ROOT/venv"
run scripts/build_runtime.sh
echo "  built xdnac/runtime/libxdnac_rt.so"
export PATH="$ROOT/venv/bin:$PATH"

step "Checking the system"
scripts/check_system.sh | sed 's/^/  /' || die "the check failed (FAIL lines above); fix that and run install.sh again"

step "Model $MODEL"
mkdir -p models
if [ -n "$ONNX" ]; then
  [ "$(realpath "$ONNX")" = "$(realpath -m "models/$MODEL.onnx")" ] || cp "$ONNX" "models/$MODEL.onnx"
  IMG=$(venv/bin/python -c "import sys; from xdnac.evalutil import model_input_size as s; print(s(sys.argv[1]))" \
        "models/$MODEL.onnx") || die "models/$MODEL.onnx is not a YOLOv9 model with a fixed square input"
  echo "  using models/$MODEL.onnx (input ${IMG}x$IMG)"
elif [ -f "models/$MODEL.onnx" ]; then
  echo "  using models/$MODEL.onnx (already there)"
else
  FREE_GB=$(( $(df -Pk "$ROOT" | awk 'NR==2 {print $4}') / 1024 / 1024 ))
  [ -d build/yolov9-export/venv ] || [ "$FREE_GB" -ge 3 ] \
    || die "the export needs about 3 GB of free disk space in $ROOT, there are $FREE_GB GB"
  echo "  exporting it from the YOLOv9 weights; the first time this downloads about 1 GB and takes several minutes"
  run venv/bin/pip install -q uv
  run scripts/export_yolov9.sh "$SIZE" "$IMG"
  echo "  exported models/$MODEL.onnx"
fi

step "Calibration images"
images() {  # the images of a directory in name order (none if it does not exist)
  [ -d "$1" ] || return 0
  find "$1" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort
}
count_images() { images "$1" | wc -l; }
if [ -n "$CALIB" ]; then
  [ -d "$CALIB" ] || die "no such directory: $CALIB"
  N=$(count_images "$CALIB")
  [ "$N" -ge 8 ] || die "$CALIB holds $N images; at least 8 are needed"
  echo "  using $N images in $CALIB"
else
  CALIB=calib
  N=$(count_images calib)
  if [ "$N" -ge 8 ]; then
    echo "  using the $N images in calib/ (to take new frames from Frigate, delete calib/ and run install.sh again)"
  elif [ -n "$FRIGATE" ]; then
    if ! venv/bin/python -m xdnac.frigate_frames --frigate "$FRIGATE" --out-dir calib --count 8 2>&1 \
         | tee -a "$LOG" | sed 's/^/  /'; then
      die "could not get the frames from Frigate (see above)"
    fi
  else
    die "no calibration images: give --frigate http://<Frigate address>:5000, or put at least 8 JPEG frames from
       your cameras into $ROOT/calib (or another directory with --calib-dir)"
  fi
fi

step "Compiling $MODEL and testing it on the NPU"
WAS_ACTIVE=0
if command -v systemctl >/dev/null && systemctl is-active --quiet "$SVC_NAME" 2>/dev/null; then
  echo "  stopping the running $SVC_NAME service for the test (Frigate reconnects by itself)"
  systemctl stop "$SVC_NAME"
  WAS_ACTIVE=1
fi
echo "  this takes about a minute; other programs using the NPU at the same time slow it down"
VLOG="$ROOT/build/verify2-$MODEL.log"
RC=0
venv/bin/python -m xdnac.verify2 --models-dir models --images-dir "$CALIB" --out-dir packages \
  --models "$MODEL.onnx" --stress 2 >"$VLOG" 2>&1 || RC=$?
cat "$VLOG" >>"$LOG"
grep -E '^\[(BIT-EXACT|DETECTIONS|CONFIDENT|LATENCY)' "$VLOG" | sed 's/^/  /' || true
if [ "$RC" != 0 ] || ! grep -q '>>> OVERALL: PASS <<<' "$VLOG"; then
  tail -n 25 "$VLOG" >&2
  [ "$WAS_ACTIVE" = 0 ] || systemctl start "$SVC_NAME"
  die "the test on the NPU failed (details in $VLOG). Do not use this package; please report it with the log."
fi
echo "  PASS: packages/$MODEL.xdnapkg"

step "Detector service"
if [ "$SERVICE" = 1 ] && [ -d /run/systemd/system ]; then
  {
    echo "# Generated by scripts/install.sh $(date -I); run it again to regenerate. Template: deploy/$SVC_NAME.service"
    sed -e '1,2d' \
        -e "s|/opt/xdna1-frigate|$ROOT|g" \
        -e "s|--preload yolov9-m-320|--preload $MODEL|" \
        -e "s|--endpoint tcp://0.0.0.0:5555|--endpoint tcp://$BIND:$PORT|" \
        "deploy/$SVC_NAME.service"
  } >"$SVC_FILE.new"
  mv "$SVC_FILE.new" "$SVC_FILE"
  systemctl daemon-reload
  systemctl enable --quiet "$SVC_NAME"
  systemctl restart "$SVC_NAME"
  echo "  $SVC_FILE installed, enabled and started"
  CHECK_HOST=$BIND; [ "$BIND" = 0.0.0.0 ] && CHECK_HOST=127.0.0.1
  FIRST=$(images "$CALIB" | head -n 1 || true)
  echo "  test request like Frigate's (image $(basename "$FIRST")):"
  if ! venv/bin/python -m xdnac.zmq_check --endpoint "tcp://$CHECK_HOST:$PORT" --model "$MODEL.onnx" \
       --image "$FIRST" --size "$IMG" --count 5 --timeout 30 2>&1 | tee -a "$LOG" | sed 's/^/    /'; then
    journalctl -u "$SVC_NAME" -n 20 -o cat >&2 || true
    die "the detector did not answer (see its log above: journalctl -u $SVC_NAME)"
  fi
else
  [ "$WAS_ACTIVE" = 0 ] || systemctl start "$SVC_NAME"
  echo "  skipped. Start the detector yourself:"
  echo "    cd $ROOT && OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 \\"
  echo "      venv/bin/python -m xdnac.frigate_zmq --pkg-dir packages --preload $MODEL --endpoint tcp://$BIND:$PORT"
fi

step "Frigate configuration"
ADDR=$BIND
if [ "$ADDR" = 0.0.0.0 ]; then
  ADDR=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}' || true)
  [ -n "$ADDR" ] || ADDR=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
  [ -n "$ADDR" ] || ADDR="<address of this machine>"
fi
cat <<EOF
  Done. In Frigate's configuration, replace the detectors: and model: sections with this (keep a backup):

detectors:
  xdna1:
    type: zmq
    endpoint: tcp://$ADDR:$PORT
    request_timeout_ms: 500

model:
  path: /config/model_cache/$MODEL.onnx   # only the file name matters; the file need not exist in Frigate
  model_type: yolo-generic
  width: $IMG
  height: $IMG
  input_tensor: nhwc
  input_dtype: int
  labelmap_path: /labelmap/coco-80.txt

  Then restart Frigate. The detector must be running when Frigate starts; otherwise Frigate stays without
  detections until its next restart. Check: journalctl -u $SVC_NAME -f shows the handshake and, every 100
  requests, the latency; Frigate's System metrics page shows the detector xdna1.
  The detector port $PORT has no password: allow it only from the Frigate machine.
EOF
