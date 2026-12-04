# xdna1-frigate

Run [Frigate](https://frigate.video) object detection on the NPU of AMD Ryzen 7040 / 8040 processors ("Phoenix" /
"Hawk Point", the first-generation **XDNA** NPU). It puts the otherwise idle NPU to work on the detection model;
decoding, motion and resizing still happen on your CPU/GPU as Frigate configures them.

- Works with stock Frigate through its ZMQ detector
- YOLOv9 ONNX models, the same files Frigate documents
- Calibrates on frames from your own cameras, tests the compiled model bit for bit on the NPU, then caches it
- No AMD SDK, no XRT: a small compiler and runtime of its own on the Linux `amdxdna` driver

Tested on a Ryzen 7 8845HS with Frigate 0.18, Linux 6.14 and NPU firmware 1.5.2.380. XDNA2 NPUs (Ryzen AI 300 and
newer) are not supported; for those see [frigate-xdna](https://github.com/mitchins/frigate-xdna). Status:
experimental, a hobby project ([Support](#support)).

## Requirements

- A Ryzen 7040 or 8040 series processor with the NPU enabled in the firmware setup: `lspci -nn | grep 1022:1502`
  shows it.
- Linux 6.14 or newer on the host, with the NPU firmware (`/lib/firmware/amdnpu/1502_00/`), so that
  `/dev/accel/accel0` exists. If it is missing, fix the host first; a container can't provide it.
- Docker Compose v2 (or Podman), and Frigate 0.17 or newer.

Linux 7.0 and newer load a newer NPU firmware if it is installed (`npu_7.sbin`, now 1.5.5.391), which has not been
tested yet. The detector then uses its
slower but firmware-independent addressing, and its test on the first start shows whether it works.

## Run it

Make a directory with this `compose.yaml` (also in [deploy/compose.yaml](deploy/compose.yaml)):

```yaml
services:
  xdna1:
    image: ghcr.io/kratousek/xdna1-frigate:latest
    init: true
    restart: unless-stopped
    user: "10001:10001"
    group_add:
      - "${NPU_GID:?Set NPU_GID to the group id of /dev/accel/accel0}"
    devices:
      - /dev/accel/accel0:/dev/accel/accel0
    environment:
      XDNA1_MODEL: yolov9-m-320                 # uses ./models/yolov9-m-320.onnx
      XDNA1_FRIGATE_URL: http://frigate:5000    # Frigate's API: calibration frames from your cameras
    volumes:
      - xdna1-data:/data                        # compiled model and calibration frames; keep it
      - ./models:/models:ro                     # directory with the ONNX file
    networks:
      - xdna1-net
    read_only: true
    tmpfs:
      - /tmp:rw,nosuid,nodev,size=256m
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    ulimits:
      memlock:
        soft: -1
        hard: -1

volumes:
  xdna1-data:
    name: xdna1-frigate-data

networks:
  xdna1-net:
    name: xdna1-frigate-net
```

Keep the `memlock` block: the runtime fails without it.

Put the model into `models/`. Either export it exactly as tested (downloads about 1 GB, takes a few minutes):

```sh
docker run --rm -v "$PWD/models:/out" python:3.11-slim sh -c "apt-get update -qq &&
  apt-get install -y -qq --no-install-recommends git curl ca-certificates >/dev/null &&
  pip install -q --root-user-action=ignore --disable-pip-version-check uv &&
  git clone -q --depth 1 https://github.com/kratousek/xdna1-frigate.git /src &&
  /src/scripts/export_yolov9.sh m 320 /out"
```

or use a YOLOv9 file you exported [as Frigate documents](https://docs.frigate.video/configuration/object_detectors/)
(name it `yolov9-m-320.onnx` or set `XDNA1_MODEL` to its name).

Start the detector, and let it reach Frigate's API now, without restarting Frigate (use your Frigate container's
name if it is not `frigate`):

```sh
export NPU_GID=$(stat -c %g /dev/accel/accel0)
docker compose up -d
docker network connect xdna1-frigate-net frigate
docker compose logs -f xdna1
```

On the first start it takes 8 frames from your cameras (now and, from the recordings, 6 to 18 hours ago, so that day
and night are both there), compiles the model and tests it on the NPU. That takes about a minute. Wait for
`serving yolov9-m-320 to Frigate` before you change Frigate's configuration: Frigate asks for the model only when it
starts, and waits 30 seconds.

## Point Frigate at it

Put Frigate on the detector's network in Frigate's Compose file, so that it stays there:

```yaml
services:
  frigate:
    networks:
      - xdna1-frigate-net

networks:
  xdna1-frigate-net:
    external: true
```

Replace the `detectors:` and `model:` sections of Frigate's configuration with:

```yaml
detectors:
  xdna1:
    type: zmq
    endpoint: tcp://xdna1:5555
    request_timeout_ms: 500        # Frigate's default is 200 ms; a slower request makes Frigate reconnect

model:
  path: /config/model_cache/yolov9-m-320.onnx   # only the name is sent; the file need not exist in Frigate
  model_type: yolo-generic
  width: 320
  height: 320
  input_tensor: nhwc               # 8-bit pixels: a quarter of the data of nchw/float
  input_dtype: int
  labelmap_path: /labelmap/coco-80.txt
```

`width` and `height` must match the model (640 for yolov9-s-640). Remove other detectors: Frigate would share the work
with them. Then recreate Frigate (`docker compose up -d` in its directory).

**Frigate with `network_mode: host`** can't use the network or the name `xdna1`. Add `ports: ["127.0.0.1:5555:5555"]`
to the detector, use `endpoint: tcp://127.0.0.1:5555`, and set `XDNA1_FRIGATE_URL` to `http://<host address>:5000`.
Never expose port 5555 beyond a trusted host: it has no authentication.

## Check it

```sh
docker compose logs -f xdna1
```

The log goes through:

```text
[xdna1] NPU /dev/accel/accel0: PCI 1022:1502, firmware 1.5.2.380
[xdna1] taking 8 calibration frames from your cameras through http://frigate:5000
[xdna1] model yolov9-m-320: compiling it and testing it on the NPU (about a minute; ...)
[xdna1]   [BIT-EXACT] tensors differing from xdna-ref-sim: 0 of 198 | graph outputs identical -> PASS
[xdna1]   >>> OVERALL: PASS <<<
[xdna1] serving yolov9-m-320 to Frigate at tcp://0.0.0.0:5555
[xdna-zmq] Handshake model_request='yolov9-m-320.onnx' -> {'model_available': True, 'model_loaded': True}
[xdna-zmq] reqs=100 model=yolov9-m-320 median e2e=18.62 ms (NPU=15.41 ms)
```

Frigate's *System metrics* page then shows the detector `xdna1` at about 15–20 ms. Later starts reuse the compiled
model and take a few seconds. It is compiled again when the model, the calibration frames, the image or the NPU firmware
change. A line starting with `[xdna1] ERROR:` names the cause; the full test output is in the volume
(`verify2-<model>.log`).

To update: `docker compose pull && docker compose up -d`. If the update compiles the model again, Frigate gets no
detections for about a minute and then reconnects by itself.

## Which model?

Measured on a Ryzen 7 8845HS (median latency per frame; mAP on 500 COCO val2017 images):

| YOLOv9 | Latency | mAP on the NPU | mAP FP32 (CPU) | |
|---|---:|---:|---:|---|
| s-320 | 10.4 ms | 41.22 | 41.30 | fastest |
| **m-320** | **16.2 ms** | **47.48** | **47.09** | **recommended** |
| c-320 | about 19 ms¹ | 49.48 | 49.60 | most accurate at 320 |
| s-640 | 28.0 ms | 50.97 | 50.87 | small, distant objects |

¹ measured next to a running Frigate detector on the same NPU: 14–18 % slower than m-320 under the same conditions.

With Frigate, m-320 handles about 50 detection requests per second (18–19 ms each), c-320 about 45, s-320 about half
as many again as m-320. The author's seven cameras ask for 15–50 per second, so at peak times m-320 runs at its limit.
Only one process should use the NPU: two slow each other down to 45–50 ms per frame.

Power: a detection costs about 0.10 J with m-320 and 0.16 J with c-320 (the rise of the processor's package power,
amdgpu `PPT`, while the NPU works flat out: +4.6 W at 48 detections per second with m-320). At the author's average of
20 detections per second that is about 2 W.

Other YOLOv9 sizes and input sizes are untested; the test at the first start tells whether they work. Other model
families are not supported. Details: [docs/MODELS.md](docs/MODELS.md), [docs/TESTING.md](docs/TESTING.md).

## Without Docker

On the NPU machine or in an LXC container (as root; Debian / Ubuntu):

```sh
git clone https://github.com/kratousek/xdna1-frigate.git /opt/xdna1-frigate
/opt/xdna1-frigate/scripts/install.sh --frigate http://<Frigate address>:5000
```

It does the same as the image and installs the detector as the systemd service `xdna1-detector`; at the end it
prints the Frigate configuration. [docs/SETUP.md](docs/SETUP.md) has the steps by hand,
[docs/FRIGATE.md](docs/FRIGATE.md) the Proxmox LXC settings. The Docker image also runs inside an unprivileged
Proxmox LXC container: pass the NPU in as described there and enable `nesting=1,keyctl=1`.

## More

- [docs/SETUP.md](docs/SETUP.md): installation by hand, step by step
- [docs/FRIGATE.md](docs/FRIGATE.md): detector options, systemd service, Proxmox LXC, troubleshooting
- [docs/MODELS.md](docs/MODELS.md): models, export, calibration images
- [docs/TESTING.md](docs/TESTING.md): what the tests check (bit-exactness, detections, COCO mAP)
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): compiler, NPU engine, runtime and reference simulator
- [docs/BUILDING.md](docs/BUILDING.md): building the runtime and the NPU engine

What is inside: a compiler (`xdnac`) that turns a YOLOv9 ONNX model into an NPU package (8-bit weights, 16-bit
activations); a prebuilt NPU engine (`xdnac/pdi_lib`, sources in `engine/`) that runs the convolutions on the NPU's
16 AI Engine cores; a C++ runtime that drives the NPU through the `amdxdna` kernel driver
(`third_party/amdxdna-shim` from iree-amd-aie); a bit-exact reference simulator; and the detector service that speaks
Frigate's ZMQ protocol. ONNX Runtime's telemetry is switched off (`ORT_DISABLE_TELEMETRY=1`).

## Limitations

- Batch size 1, one model per detector.
- Checked bit for bit on one machine with one NPU firmware version (1.5.2.380). Another firmware may behave
  differently: after firmware or kernel updates the model is compiled and tested again (the image does that by
  itself; with `install.sh`, run it again).
- A bug in the engine or the runtime can leave the NPU unresponsive until a reboot. `dmesg` shows `amdxdna` errors.

## Support

A hobby project, provided as is and **without any warranty** (see the license). Questions and bug reports are welcome
as GitHub issues, but there is no guarantee of an answer, a fix or further development. Please include the
detector's log (with the test output) in bug reports. Pull requests are welcome.

Do not use it where a missed detection could cause harm.

## License

- This project: Apache License 2.0, see [LICENSE](LICENSE).
- `third_party/amdxdna-shim`: Apache License 2.0 (with LLVM exceptions) from
  [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie); one kernel UAPI header is GPL-2.0 WITH Linux-syscall-note.
  See [third_party/amdxdna-shim/README.md](third_party/amdxdna-shim/README.md).
- `engine/ukernels/zero_fill.cc` is derived from iree-amd-aie (Apache License 2.0 with LLVM exceptions). Third-party
  notices: [NOTICE](NOTICE).
- The Docker image also contains Python and Python packages (numpy, ONNX, ONNX Runtime, OpenCV, pyzmq) under their own
  licenses.
- No models are included. YOLOv9 code and weights are GPL-3.0
  ([WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9)); `scripts/export_yolov9.sh` downloads them.

## Acknowledgements

Built on the open-source AMD NPU stack: the Linux `amdxdna` driver, [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie),
[Peano / llvm-aie](https://github.com/Xilinx/llvm-aie) and [mlir-aie](https://github.com/Xilinx/mlir-aie). Models:
[YOLOv9](https://github.com/WongKinYiu/yolov9). The layout of this README follows
[frigate-xdna](https://github.com/mitchins/frigate-xdna), the Frigate detector for XDNA2 NPUs. Frigate's ZMQ
detector interface makes external detectors like this one possible.
