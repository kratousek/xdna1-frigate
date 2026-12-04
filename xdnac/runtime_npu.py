"""ctypes bindings of the XDNA1 NPU runtime library (runtime/libxdnac_rt.so) and the device check."""
from __future__ import annotations

import ctypes
import os
import sys
from typing import Optional

# The engine (xdnac/pdi_lib) is built for the first-generation XDNA NPU only: AIE2, 4 columns ("npu1"), as in the
# Ryzen 7040 "Phoenix" and 8040 "Hawk Point" processors (PCI 1022:1502). XDNA2 (Ryzen AI 300, PCI 1022:17f0) differs.
NPU1_PCI_IDS = {(0x1022, 0x1502)}
TESTED_FIRMWARE = {"1.5.2.380"}


def default_accel_device() -> str:
    """The device the runtime opens: the first /dev/accel/accel* in name order (as the shim's default)."""
    try:
        names = sorted(n for n in os.listdir("/dev/accel") if n.startswith("accel"))
    except OSError:
        names = []
    return os.path.join("/dev/accel", names[0] if names else "accel0")


def check_npu_device() -> None:
    """Refuse to start on anything but an XDNA1 NPU; warn about untested NPU firmware.
    XDNAC_SKIP_DEVICE_CHECK=1 skips the check (at your own risk)."""
    if os.environ.get("XDNAC_SKIP_DEVICE_CHECK") == "1":
        return
    dev = default_accel_device()
    if not os.path.exists(dev):
        raise RuntimeError(f"{dev} not found: is the amdxdna driver loaded and the device available here?")
    sysdev = os.path.join("/sys/class/accel", os.path.basename(dev), "device")
    try:
        with open(os.path.join(sysdev, "vendor")) as f:
            vendor = int(f.read(), 16)
        with open(os.path.join(sysdev, "device")) as f:
            device = int(f.read(), 16)
    except (OSError, ValueError):
        print(f"[xdnac] warning: cannot read the PCI id of {dev}; assuming an XDNA1 NPU", file=sys.stderr, flush=True)
        return
    if (vendor, device) not in NPU1_PCI_IDS:
        raise RuntimeError(f"{dev} is PCI {vendor:04x}:{device:04x}, not an XDNA1 NPU (1022:1502). This engine runs only "
                           "on the NPU of Ryzen 7040 / 8040 processors (Phoenix / Hawk Point).")
    try:
        with open(os.path.join(sysdev, "fw_version")) as f:
            fw = f.read().strip()
    except OSError:
        fw = ""
    if fw and fw not in TESTED_FIRMWARE:
        print(f"[xdnac] warning: NPU firmware {fw} is untested (tested: {', '.join(sorted(TESTED_FIRMWARE))}); "
              "run `python3 -m xdnac.verify2` to check that the results are still bit-exact", file=sys.stderr, flush=True)


class _GraphStats(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("npu_ioctl_ms", ctypes.c_double),
        ("bo_sync_ms", ctypes.c_double),
        ("pack_im2col_ms", ctypes.c_double),
        ("epilogue_ms", ctypes.c_double),
        ("other_ops_ms", ctypes.c_double),
        ("ert_chunks_run", ctypes.c_int32),
        ("npu_tiles_run", ctypes.c_int32),
    ]


def _load_rt_lib() -> ctypes.CDLL:
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "libxdnac_rt.so")
    lib = ctypes.CDLL(so_path)
    lib.xdnac_graph_create.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_size_t, ctypes.c_int32,
        ctypes.c_size_t,
    ]
    lib.xdnac_graph_create.restype = ctypes.c_void_p
    lib.xdnac_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.xdnac_graph_add_tensor.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_size_t,
    ]
    lib.xdnac_graph_add_conv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_size_t,
    ]
    lib.xdnac_graph_add_conv.restype = ctypes.c_int32
    lib.xdnac_graph_add_conv_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
    ]
    lib.xdnac_graph_add_conv_chunk.restype = ctypes.c_int
    lib.xdnac_graph_add_add.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_add_concat.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_add_slice.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.xdnac_graph_add_pool.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_add_upsample.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_tensor_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.xdnac_graph_tensor_ptr.restype = ctypes.c_void_p
    lib.xdnac_graph_execute.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GraphStats)]
    lib.xdnac_graph_execute.restype = ctypes.c_int
    return lib


_RT_LIB: Optional[ctypes.CDLL] = None


def get_rt_lib() -> ctypes.CDLL:
    global _RT_LIB
    if _RT_LIB is None:
        _RT_LIB = _load_rt_lib()
    return _RT_LIB
