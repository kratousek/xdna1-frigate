# SPDX-License-Identifier: Apache-2.0
"""The NPU of this machine: device node, PCI id and firmware version, read from sysfs without opening the device."""
from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

# The engine (xdnac/pdi_lib) is built for the first-generation XDNA NPU only: AIE2, 4 columns ("npu1"), as in the
# Ryzen 7040 "Phoenix" and 8040 "Hawk Point" processors (PCI 1022:1502). XDNA2 (Ryzen AI 300, PCI 1022:17f0) differs.
NPU1_PCI_IDS = {(0x1022, 0x1502)}

# NPU firmware versions on which the engine and the runtime were verified bit for bit. Only these get packages with
# absolute DMA addresses by default (see address_mode): their address offset was measured on this firmware.
TESTED_FIRMWARE = {"1.5.2.380"}


def default_accel_device() -> str:
    """The device the runtime opens: the first /dev/accel/accel* in name order (as the shim's default)."""
    try:
        names = sorted(n for n in os.listdir("/dev/accel") if n.startswith("accel"))
    except OSError:
        names = []
    return os.path.join("/dev/accel", names[0] if names else "accel0")


def _sysfs(dev: str, name: str) -> Optional[str]:
    try:
        with open(os.path.join("/sys/class/accel", os.path.basename(dev), "device", name)) as f:
            return f.read().strip()
    except OSError:
        return None


def pci_id(dev: Optional[str] = None) -> Optional[Tuple[int, int]]:
    dev = dev or default_accel_device()
    vendor, device = _sysfs(dev, "vendor"), _sysfs(dev, "device")
    try:
        return (int(vendor, 16), int(device, 16)) if vendor and device else None
    except ValueError:
        return None


def firmware_version(dev: Optional[str] = None) -> Optional[str]:
    return _sysfs(dev or default_accel_device(), "fw_version") or None


def firmware_tested(dev: Optional[str] = None) -> bool:
    """True if this machine has an XDNA1 NPU with a firmware version from TESTED_FIRMWARE."""
    dev = dev or default_accel_device()
    return pci_id(dev) in NPU1_PCI_IDS and firmware_version(dev) in TESTED_FIRMWARE


def address_mode(requested: str = "auto") -> str:
    """How the compiled control code addresses memory.

    "abs":   the shim DMA descriptors carry absolute addresses, written once when the package is loaded. Fewer NPU
             runs (no zero-fill runs, queued run groups), so faster; but it relies on the address offset the firmware
             applies, which was measured on the TESTED_FIRMWARE versions only.
    "patch": the firmware patches the buffer addresses into the descriptors at every run. Works with any firmware.
    "auto":  "abs" on an XDNA1 NPU with tested firmware, otherwise "patch".
    """
    if requested not in ("auto", "abs", "patch"):
        raise ValueError(f"address mode must be auto, abs or patch, not {requested!r}")
    if requested != "auto":
        return requested
    return "abs" if firmware_tested() else "patch"


def check_npu_device() -> None:
    """Refuse to start on anything but an XDNA1 NPU; warn about untested NPU firmware.
    XDNAC_SKIP_DEVICE_CHECK=1 skips the check (at your own risk)."""
    if os.environ.get("XDNAC_SKIP_DEVICE_CHECK") == "1":
        return
    dev = default_accel_device()
    if not os.path.exists(dev):
        raise RuntimeError(f"{dev} not found: is the amdxdna driver loaded and the device available here?")
    pid = pci_id(dev)
    if pid is None:
        print(f"[xdnac] warning: cannot read the PCI id of {dev}; assuming an XDNA1 NPU", file=sys.stderr, flush=True)
        return
    if pid not in NPU1_PCI_IDS:
        raise RuntimeError(f"{dev} is PCI {pid[0]:04x}:{pid[1]:04x}, not an XDNA1 NPU (1022:1502). This engine runs "
                           "only on the NPU of Ryzen 7040 / 8040 processors (Phoenix / Hawk Point).")
    fw = firmware_version(dev)
    if fw and fw not in TESTED_FIRMWARE:
        print(f"[xdnac] warning: NPU firmware {fw} is untested (tested: {', '.join(sorted(TESTED_FIRMWARE))}); "
              "run `python3 -m xdnac.verify2` to check that the results are still bit-exact", file=sys.stderr, flush=True)
