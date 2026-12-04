# SPDX-License-Identifier: Apache-2.0
"""Entry point of the Docker image: prepare the model on the first start, then serve Frigate.

    python3 -m xdnac.container          prepare the model if needed, then run the detector (xdnac.frigate_zmq)
    python3 -m xdnac.container health   exit 0 if the detector accepts connections (the image's health check)

Preparing = taking 8 calibration frames from your cameras through Frigate's API, compiling the model and testing it
on the NPU (xdnac.verify2: bit-exact against the reference simulator). The result is kept in /data and reused until
the model, the calibration images, this program or the NPU firmware change.

Environment:
  XDNA1_MODEL        the model: /models/<XDNA1_MODEL>.onnx (default yolov9-m-320)
  XDNA1_FRIGATE_URL  Frigate's API, e.g. http://frigate:5000 (port 5000, no login): source of the calibration frames
  XDNA1_ENDPOINT     where the detector listens (default tcp://0.0.0.0:5555)
  XDNA1_THREADS      CPU threads for the parts that run on the CPU (default 4)
  XDNA1_ARGS         more options for xdnac.frigate_zmq, e.g. "--conf 0.5"
Directories: /models (ONNX files), /data (kept between starts), /calib (optional: your own calibration images).
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import shlex
import shutil
import socket
import subprocess
import sys
import time
from typing import List, Optional

from . import __version__
from .device import address_mode, default_accel_device, firmware_version, pci_id
from .evalutil import image_paths

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("XDNA1_DATA_DIR", "/data")
MODELS = os.environ.get("XDNA1_MODELS_DIR", "/models")
USER_CALIB = os.environ.get("XDNA1_CALIB_DIR", "/calib")
PACKAGES = os.path.join(DATA, "packages")
CALIB_IMAGES = 8


def log(msg: str) -> None:
    print(f"[xdna1] {msg}", flush=True)


def fail(msg: str) -> None:
    """Report a problem the user has to fix and wait, instead of exiting: a restart loop would only repeat it."""
    for line in msg.splitlines():
        log(f"ERROR: {line}")
    log("Not serving. Fix the cause and recreate the container (docker compose up -d --force-recreate).")
    while True:
        time.sleep(3600)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_hash() -> str:
    """Hash of the program files that shape a package (compiler, engine, runtime)."""
    h = hashlib.sha256()
    root = os.path.join(APP, "xdnac")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if name.endswith((".py", ".pdi", ".txt", ".so")):
                path = os.path.join(dirpath, name)
                h.update(os.path.relpath(path, root).encode() + b"\0" + sha256_file(path).encode())
    return h.hexdigest()


def check_device() -> None:
    dev = default_accel_device()
    if not os.path.exists(dev):
        fail(f"{dev} is missing in the container. Pass it in (devices: - /dev/accel/accel0:/dev/accel/accel0).\n"
             "If it is missing on the host too, the host lacks the amdxdna driver (kernel 6.14 or newer) or the NPU "
             "firmware.")
    if not os.access(dev, os.R_OK | os.W_OK):
        fail(f"no read/write access to {dev} for user {os.getuid()}. Add the device's group: "
             "group_add with NPU_GID=$(stat -c %g /dev/accel/accel0) on the host.")
    pid = pci_id(dev)
    if pid is not None and pid != (0x1022, 0x1502):
        fail(f"the NPU is {pid[0]:04x}:{pid[1]:04x}, not an XDNA1 NPU (1022:1502). This detector supports only the "
             "Ryzen 7040 / 8040 NPU.")
    soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY:
        fail(f"the locked-memory limit is {soft // 1024} kB; the runtime needs it unlimited "
             "(ulimits: memlock: {soft: -1, hard: -1}).")
    log(f"NPU {dev}: PCI {'%04x:%04x' % pid if pid else 'unknown'}, firmware {firmware_version(dev) or 'unknown'}")


def calibration_dir(frigate: str) -> str:
    """A directory with at least 8 calibration images: /calib if the user gave one, else frames from Frigate."""
    if len(image_paths(USER_CALIB)) >= CALIB_IMAGES:
        log(f"calibration images: {USER_CALIB} ({len(image_paths(USER_CALIB))} files, the first 8 are used)")
        return USER_CALIB
    calib = os.path.join(DATA, "calib")
    if len(image_paths(calib)) >= CALIB_IMAGES:
        log(f"calibration images: {calib} (taken earlier from Frigate)")
        return calib
    if not frigate:
        fail("no calibration images. Set XDNA1_FRIGATE_URL (e.g. http://frigate:5000) to take frames from your "
             "cameras, or mount a directory with at least 8 JPEG frames at /calib.")
    while True:
        shutil.rmtree(calib, ignore_errors=True)
        log(f"taking {CALIB_IMAGES} calibration frames from your cameras through {frigate}")
        r = subprocess.run([sys.executable, "-m", "xdnac.frigate_frames", "--frigate", frigate, "--out-dir", calib,
                            "--count", str(CALIB_IMAGES)], cwd=APP)
        if r.returncode == 0:
            return calib
        log("could not get the frames from Frigate (see above); trying again in 60 s")
        time.sleep(60)


def prepare(model: str, frigate: str) -> None:
    onnx_path = os.path.join(MODELS, f"{model}.onnx")
    if not os.path.isfile(onnx_path):
        found = sorted(f for f in os.listdir(MODELS) if f.endswith(".onnx")) if os.path.isdir(MODELS) else []
        fail(f"{onnx_path} not found (XDNA1_MODEL={model}). Mount the directory with the ONNX file at /models. "
             f"ONNX files in {MODELS}: {', '.join(found) or 'none'}")
    calib = calibration_dir(frigate)
    imgs = image_paths(calib)[:CALIB_IMAGES]
    key = {
        "version": __version__,
        "code": code_hash(),
        "onnx": sha256_file(onnx_path),
        "calib": [sha256_file(p) for p in imgs],
        "npu": "%04x:%04x" % pci_id() if pci_id() else None,
        "firmware": firmware_version(),
        "addresses": address_mode("auto"),
    }
    stamp = os.path.join(PACKAGES, f"{model}.prepared.json")
    pkg = os.path.join(PACKAGES, f"{model}.xdnapkg")
    try:
        with open(stamp) as f:
            if json.load(f).get("key") == key and os.path.isfile(os.path.join(pkg, "program.json")):
                log(f"model {model}: using the package prepared earlier")
                return
    except (OSError, ValueError):
        pass

    os.makedirs(PACKAGES, exist_ok=True)
    if os.path.exists(stamp):
        os.remove(stamp)
    vlog = os.path.join(DATA, f"verify2-{model}.log")
    log(f"model {model}: compiling it and testing it on the NPU (about a minute; full output in {vlog})")
    t0 = time.time()
    with open(vlog, "w") as out:
        r = subprocess.run([sys.executable, "-m", "xdnac.verify2", "--models-dir", MODELS, "--images-dir", calib,
                            "--out-dir", PACKAGES, "--models", f"{model}.onnx", "--stress", "2"],
                           cwd=APP, stdout=out, stderr=subprocess.STDOUT)
    with open(vlog) as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith(("[BIT-EXACT]", "[DETECTIONS", "[CONFIDENT", "[LATENCY", ">>> OVERALL")):
            log("  " + line)
    if r.returncode != 0 or not any(">>> OVERALL: PASS <<<" in line for line in lines):
        for line in lines[-15:]:
            log("  | " + line)
        fail(f"the test of {model} on the NPU failed; its package is not used. Details: {vlog} in the data volume. "
             "Please report it with that file.")
    with open(stamp, "w") as f:
        json.dump({"key": key, "prepared": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0)},
                  f, indent=1)
    log(f"model {model}: prepared in {time.time() - t0:.0f} s")


def serve(model: str, endpoint: str, threads: str, extra: List[str]) -> None:
    env = dict(os.environ, OMP_NUM_THREADS=threads, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
    args = [sys.executable, "-m", "xdnac.frigate_zmq", "--pkg-dir", PACKAGES, "--preload", model,
            "--fallback-model", model, "--endpoint", endpoint, "--log-every", "100", *extra]
    log(f"serving {model} to Frigate at {endpoint}")
    os.chdir(APP)
    os.execvpe(args[0], args, env)


def health(endpoint: str) -> int:
    if endpoint.startswith("ipc://"):
        return 0 if os.path.exists(endpoint[len("ipc://"):]) else 1
    port = int(endpoint.rsplit(":", 1)[1])
    try:
        socket.create_connection(("127.0.0.1", port), timeout=3).close()
        return 0
    except OSError:
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    endpoint = os.environ.get("XDNA1_ENDPOINT", "tcp://0.0.0.0:5555")
    if argv[:1] == ["health"]:
        return health(endpoint)
    if argv:
        print(__doc__)
        return 2
    model = os.environ.get("XDNA1_MODEL", "yolov9-m-320").strip()
    model = model[:-5] if model.endswith(".onnx") else model
    frigate = os.environ.get("XDNA1_FRIGATE_URL", "").strip()
    log(f"xdna1-frigate {__version__}: model {model}, endpoint {endpoint}")
    check_device()
    prepare(model, frigate)
    serve(model, endpoint, os.environ.get("XDNA1_THREADS", "4"), shlex.split(os.environ.get("XDNA1_ARGS", "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
