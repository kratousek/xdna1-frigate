# SPDX-License-Identifier: Apache-2.0
"""xdnac: YOLO object detection on the AMD XDNA1 NPU (Ryzen 7040 / 8040), with a Frigate ZMQ detector."""
import os as _os

__version__ = "0.1.0"

# ONNX Runtime (1.32 at least) collects usage telemetry on Linux too and uploads it to Microsoft. A detector for a
# home NVR has no business doing that: switch it off before any module imports onnxruntime.
_os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
