# xdna1-frigate

Object detection for [Frigate NVR](https://frigate.video) on the NPU of AMD Ryzen 7040 / 8040 processors
("Phoenix" / "Hawk Point", the first-generation **XDNA** NPU, PCI id `1022:1502`).

Frigate has no detector for this NPU, and AMD's Ryzen AI software does not support it on Linux. This project fills
the gap with its own small toolchain:

- a **compiler** (`xdnac`) that turns a YOLOv9 ONNX model into a package for the NPU (8-bit weights, 16-bit
  activations), calibrated on a few of your own images;
- a prebuilt **NPU engine** (`xdnac/pdi_lib`, built from the sources in `engine/`) that runs the network's
  convolutions on 16 AI Engine cores of the NPU;
- a C++ **runtime** that drives the NPU through the Linux `amdxdna` kernel driver (no XRT, no Ryzen AI SDK);
- a **detector service** that speaks Frigate's ZMQ detector protocol, so Frigate uses it like any other detector;
- a bit-exact **reference simulator** and test tools that check every tensor the NPU computes.

> **Status: experimental.** It serves the detections of a home Frigate installation, but it has been tested on
> **one machine only** (Ryzen 7 8845HS, NPU firmware 1.5.2.380, Linux 6.14). Read [Support](#support) before you
> use it.

**Setting it up:** [docs/SETUP.md](docs/SETUP.md) walks you through it step by step, from checking the NPU to
detections in Frigate.

## Results

Measured on a Ryzen 7 8845HS in an LXC container (Proxmox VE, kernel 6.14.11, NPU firmware 1.5.2.380, 4 CPU threads),
while the host ran its usual services.

| Model | Latency, median | of which NPU | mAP FP32 (CPU) | mAP on the NPU | Detections vs FP32 (F1) |
|---|---|---|---|---|---|
| yolov9-s-320 | 10.4 ms | 9.6 ms | 41.30 | 41.22 | 97.0 % |
| yolov9-m-320 | 16.2 ms | 15.2 ms | 47.09 | 47.48 | 98.4 % |
| yolov9-s-640 | 28.0 ms | 24.1 ms | 50.87 | 50.97 | 97.3 % |

- *Latency:* one frame, from the resized input image to the decoded network output (`xdnac.verify2`). With Frigate
  (yolov9-m-320, about 22 requests per second) the detector reports a median of 18.6 ms per request.
- *mAP:* COCO mAP@0.50:0.95 on the first 500 images of COCO val2017 (`xdnac.eval_coco`); FP32 = the same ONNX model
  in ONNX Runtime on the CPU. *F1:* agreement of the detections with FP32 at confidence 0.25.
- Only one process should use the NPU at a time: when two share it, both slow down a lot (45–50 ms per frame
  instead of 10–18 ms).

## Requirements

- AMD Ryzen 7040 or 8040 series processor with the NPU enabled in the firmware setup (`lspci -nn` shows
  `1022:1502`). The engine does **not** run on XDNA2 NPUs (Ryzen AI 300 and newer, `1022:17f0`); the runtime refuses
  to start there.
- Linux with the `amdxdna` driver (in the mainline kernel since 6.14) and the NPU firmware from linux-firmware
  (`/lib/firmware/amdnpu/1502_00/`). Tested: Proxmox VE kernel 6.14.11, firmware 1.5.2.380.
- Read/write access to `/dev/accel/accel0` and an unlimited locked-memory limit (the runtime locks its NPU buffers).
- Python 3 with numpy, onnx, onnxruntime, opencv and pyzmq (tested with Python 3.14 on Ubuntu 26.04 and Python 3.13 on
  Debian 13).
- To build the runtime: g++ with C++17 and OpenMP, and the Linux UAPI headers (`linux-libc-dev`).

## Quick start

The short version of [docs/SETUP.md](docs/SETUP.md):

```sh
sudo apt install python3-venv g++ git curl     # Debian / Ubuntu
git clone https://github.com/kratousek/xdna1-frigate.git && cd xdna1-frigate
python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt
scripts/build_runtime.sh                      # builds xdnac/runtime/libxdnac_rt.so (about 10 s)
scripts/check_system.sh                       # read-only check of the device, driver, limits and packages

# 1. a model: see docs/MODELS.md (pip install uv; scripts/export_yolov9.sh s 320 -> models/yolov9-s-320.onnx)
# 2. at least 8 calibration images in calib/, ideally frames from your own cameras
# 3. compile (CPU only, seconds to a minute) and check it on the NPU (verify2 compiles it again, identically)
python3 -m xdnac.compile models/yolov9-s-320.onnx --calib-dir calib --out-dir packages
python3 -m xdnac.verify2 --models-dir models --images-dir calib --models yolov9-s-320.onnx --stress 2

# 4. serve it to Frigate (see docs/FRIGATE.md for the Frigate configuration and a systemd unit)
OMP_NUM_THREADS=4 python3 -m xdnac.frigate_zmq --pkg-dir packages --preload yolov9-s-320 --endpoint tcp://0.0.0.0:5555

# 5. check the running detector without Frigate
python3 -m xdnac.zmq_check --endpoint tcp://127.0.0.1:5555 --model yolov9-s-320.onnx --image calib/<an image>.jpg
```

## Documentation

- [docs/SETUP.md](docs/SETUP.md) – step by step from a fresh machine to detections in Frigate
- [docs/MODELS.md](docs/MODELS.md) – getting the YOLOv9 models, which ones are tested, calibration images
- [docs/TESTING.md](docs/TESTING.md) – what the tests check and how to run them (bit-exactness, detections, COCO mAP)
- [docs/FRIGATE.md](docs/FRIGATE.md) – Frigate configuration, running the detector as a service, Proxmox LXC
- [docs/BUILDING.md](docs/BUILDING.md) – building the runtime; rebuilding the NPU engine from source (advanced)
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) – compiler, engine, runtime and reference simulator in brief

## Repository layout

| Path | Contents |
|---|---|
| `xdnac/` | Python package: compiler, quantizer, reference simulator, runtime bindings, tools |
| `xdnac/runtime/` | C++ runtime (built into `libxdnac_rt.so` by `scripts/build_runtime.sh`) |
| `xdnac/pdi_lib/` | the prebuilt NPU engine `xopt_v9` (reproducible from `engine/`, see docs/BUILDING.md) |
| `engine/` | sources of the NPU engine: AI Engine microkernels, core-loop rewriter, device description |
| `third_party/amdxdna-shim/` | user-space interface to the amdxdna driver, from iree-amd-aie (unmodified) |
| `scripts/` | build, export and check scripts |
| `deploy/` | example systemd unit and Frigate configuration |

## Limitations

- Tested models: YOLOv9 s and m at 320×320 and s at 640×640. Other YOLOv9 sizes and resolutions may work; other model
  families (YOLOv8, YOLO-NAS, D-FINE, …) are not supported. `xdnac.verify2` tells you whether a model works.
- Batch size 1; one model per detector process (a request for another model switches the loaded package).
- The NPU engine and the runtime were checked bit for bit against the reference simulator on one machine with one
  firmware version (1.5.2.380). On other firmware the compiler lets the firmware patch the DMA addresses instead of
  using absolute ones (a little slower), and packages compiled with absolute addresses refuse to load. Another firmware
  may behave differently: after firmware or kernel updates compile the packages again and run `xdnac.verify2`.
- A bug in the engine or the runtime can leave the NPU unresponsive until a reboot. Watch `dmesg` for `amdxdna`
  errors while testing.

## Support

This is a hobby project, provided as is and **without any warranty** (see the license). Questions and bug reports
are welcome as GitHub issues, but there is no guarantee of an answer, a fix or further development. Please include
the output of `scripts/check_system.sh` and of `python3 -m xdnac.verify2` in bug reports. Pull requests are welcome.

Do not use it where a missed detection could cause harm.

## License

- This project: Apache License 2.0, see [LICENSE](LICENSE).
- `third_party/amdxdna-shim`: Apache License 2.0 (with LLVM exceptions) from
  [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie); one kernel UAPI header is GPL-2.0 WITH Linux-syscall-note.
  See [third_party/amdxdna-shim/README.md](third_party/amdxdna-shim/README.md).
- `engine/ukernels/zero_fill.cc` is derived from iree-amd-aie (Apache License 2.0 with LLVM exceptions). Third-party
  notices: [NOTICE](NOTICE).
- No models are included. YOLOv9 code and weights are GPL-3.0
  ([WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9)); `scripts/export_yolov9.sh` downloads them.

## Acknowledgements

Built on the open-source AMD NPU stack: the Linux `amdxdna` driver, [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie),
[Peano / llvm-aie](https://github.com/Xilinx/llvm-aie) and [mlir-aie](https://github.com/Xilinx/mlir-aie). Models:
[YOLOv9](https://github.com/WongKinYiu/yolov9). Frigate's ZMQ detector interface makes external detectors like this one
possible.
