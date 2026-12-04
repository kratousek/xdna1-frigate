#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Read-only check of the machine (or container) before the first run. Usage: scripts/check_system.sh
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FAIL=0
ok()   { echo "  OK    $*"; }
warn() { echo "  WARN  $*"; }
bad()  { echo "  FAIL  $*"; FAIL=1; }

echo "kernel $(uname -r), CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
DEV=$(ls -1 /dev/accel/accel* 2>/dev/null | sort | head -1)
if [ -z "$DEV" ]; then
  bad "no /dev/accel/accel* device (is the amdxdna driver loaded? is the device passed into the container?)"
else
  ok "NPU device $DEV"
  S=/sys/class/accel/$(basename "$DEV")/device
  ID="$(cat "$S/vendor" 2>/dev/null):$(cat "$S/device" 2>/dev/null)"
  case "$ID" in
    0x1022:0x1502) ok "PCI id 1022:1502 = XDNA1 NPU (Ryzen 7040 / 8040)" ;;
    :) warn "cannot read the PCI id here (container without sysfs access?)" ;;
    *) bad "PCI id ${ID//0x/} is not an XDNA1 NPU (1022:1502); this engine does not run on it" ;;
  esac
  FW=$(cat "$S/fw_version" 2>/dev/null)
  if [ "$ID" = "0x1022:0x1502" ] || [ "$ID" = ":" ]; then
    if [ "$FW" = "1.5.2.380" ]; then ok "NPU firmware $FW (tested; packages use absolute DMA addresses)"
    else warn "NPU firmware ${FW:-unknown} (tested: 1.5.2.380): packages use the firmware's address patching; check with xdnac.verify2"; fi
  fi
  if [ -r "$DEV" ] && [ -w "$DEV" ]; then ok "$DEV is readable and writable"; else bad "no read/write access to $DEV (run as root, or add the user to the device's group, usually render)"; fi
fi
ML=$(ulimit -l)
if [ "$ML" = unlimited ]; then ok "locked-memory limit: unlimited"; else warn "locked-memory limit ${ML} kB: the runtime locks its NPU buffers in memory; if loading a model fails, raise it (ulimit -l unlimited / LimitMEMLOCK=infinity)"; fi
python3 - <<'EOF' || FAIL=1
import importlib, sys
bad = 0
for mod, name in (("numpy", "numpy"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("cv2", "opencv"), ("zmq", "pyzmq"),
                  ("pycocotools", "pycocotools (only for xdnac.eval_coco)")):
    try:
        m = importlib.import_module(mod)
        print(f"  OK    {name} {getattr(m, '__version__', '')}")
    except Exception as exc:  # noqa: BLE001
        print(f"  {'WARN' if mod == 'pycocotools' else 'FAIL'}  {name}: {exc}")
        bad |= mod != "pycocotools"
print(f"  OK    python {sys.version.split()[0]}")
sys.exit(1 if bad else 0)
EOF
if [ -f "$ROOT/xdnac/runtime/libxdnac_rt.so" ]; then ok "runtime library built"; else bad "runtime library missing: run scripts/build_runtime.sh"; fi
[ "$FAIL" = 0 ] && echo "ready" || echo "not ready"
exit $FAIL
