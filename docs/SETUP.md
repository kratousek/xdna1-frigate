# Step by step: Frigate detections on the NPU

This guide takes you from a machine with a Ryzen 7040 / 8040 processor to Frigate running its object detection on
the NPU. You end up with a small service on the NPU machine, `xdna1-detector`, which runs YOLOv9 on the NPU.
Frigate sends its detection requests to that service over the network. Frigate can run on the same machine or on
another one.

You need:

- a Ryzen 7040 or 8040 series processor (Phoenix / Hawk Point) with the NPU enabled in the firmware setup;
- Linux with kernel 6.14 or newer on the NPU machine, which includes the `amdxdna` NPU driver;
- Frigate 0.17 or newer, which added the `zmq` detector type;
- about 3 GB of free disk space for exporting the model;
- root access to the NPU machine. All commands below run as root (`sudo -i`).

**With Docker**, follow the README ("Run it") instead: the image does all of this by itself.

**The quick way without Docker:** `scripts/install.sh` does steps 1 to 6 by itself and prints the Frigate configuration of step 7:

```sh
git clone https://github.com/kratousek/xdna1-frigate.git /opt/xdna1-frigate
/opt/xdna1-frigate/scripts/install.sh --frigate http://<Frigate address>:5000
```

`--help` lists its options. It writes details to `build/install.log` and can be run again. The rest of this guide
does the same by hand and explains each step.

## 1. Check that the NPU is there

```sh
lspci -nn | grep 1022:1502     # one line, ending in [1022:1502]
uname -r                       # 6.14 or newer
ls /dev/accel/                 # accel0
```

- If `lspci` shows nothing, the NPU is switched off in the firmware setup (BIOS/UEFI; it may be called *IPU* or
  *NPU*), or the processor is not a Ryzen 7040 / 8040. If it shows `1022:17f0`, you have a newer XDNA2 NPU, which this
  project does not support.
- If `/dev/accel/accel0` is missing, the kernel is too old or the NPU firmware is missing
  (`ls /lib/firmware/amdnpu/1502_00/`; it comes with the `linux-firmware` package).
- Inside a Proxmox LXC container, the container needs the device passed in first; see
  [FRIGATE.md](FRIGATE.md#running-it-in-a-proxmox-lxc-container).

## 2. Install the detector

The systemd unit in step 6 expects the code in `/opt/xdna1-frigate`.

```sh
apt install python3-venv g++ git curl linux-libc-dev    # Debian / Ubuntu
git clone https://github.com/kratousek/xdna1-frigate.git /opt/xdna1-frigate
cd /opt/xdna1-frigate
python3 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
scripts/build_runtime.sh        # builds the NPU runtime library (about 10 s)
scripts/check_system.sh         # the last line must say: ready
```

If `check_system.sh` warns about the locked-memory limit, run `ulimit -l unlimited` in this shell. The service in
step 6 sets that limit itself.

All the following steps run in `/opt/xdna1-frigate` with the venv active. In a new shell, first run
`cd /opt/xdna1-frigate && . venv/bin/activate`.

## 3. Get the model

The detector runs YOLOv9 models exported to ONNX. **yolov9-m-320** is a good default and is the model the author runs
with Frigate. The model files are not part of this repository because YOLOv9 is GPL-3.0.

```sh
pip install uv
scripts/export_yolov9.sh m 320          # -> models/yolov9-m-320.onnx
```

The first run downloads about 1 GB (PyTorch for the CPU and the YOLOv9 code). If Frigate already uses a YOLOv9 ONNX
model, you can instead copy that file into `models/`; step 5 checks whether it works.

Other tested models: `s 320` (faster, a little less accurate) and `s 640` (better for small, distant objects, about
twice as slow). [MODELS.md](MODELS.md) has the measured numbers.

## 4. Get calibration images from your cameras

The compiler converts the network to 8-bit and 16-bit numbers. To choose their ranges, it looks at **8 images** like
the ones the detector will see. Frames from your own cameras work best, ideally by day and by night.

```sh
python3 -m xdnac.frigate_frames --frigate http://192.0.2.20:5000 --out-dir calib   # the address of Frigate
```

This takes frames from all enabled cameras through Frigate's API: the current view and, if Frigate keeps recordings,
frames from 6, 12 and 18 hours ago, so that day and night are both there. It uses Frigate's port 5000, which has no
login (port 8971 does not work here; in Docker, port 5000 must be published).

Without Frigate's API, put at least 8 JPEG or PNG frames from your cameras into `calib/` yourself. The compiler
takes the first 8 files in name order. Even generic street photos give usable results.

## 5. Compile the model and test it on the NPU

```sh
python3 -m xdnac.compile models/yolov9-m-320.onnx --calib-dir calib --out-dir packages
python3 -m xdnac.verify2 --models-dir models --images-dir calib --models yolov9-m-320.onnx --stress 2
```

Compiling runs on the CPU and takes from a few seconds to a minute. `verify2` compiles the model again, runs it on the
NPU and compares every result with the reference simulator. Its last line must be:

```
>>> OVERALL: PASS <<<
```

Its `[LATENCY ...]` line shows how fast the model runs: about 16 ms per frame for yolov9-m-320 on a Ryzen 7 8845HS.
Run it while nothing else uses the NPU.

## 6. Run the detector as a service

```sh
cp deploy/xdna1-detector.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now xdna1-detector
journalctl -u xdna1-detector -f
```

The log should show `[xdna-zmq] Listening on tcp://0.0.0.0:5555 ...`. If you compiled a model other than
yolov9-m-320, change `--preload yolov9-m-320` in `/etc/systemd/system/xdna1-detector.service` to its name first.

The detector port has no password. Allow port 5555 only from the Frigate machine, in your firewall, or bind the service
to the right network address (`--endpoint`).

## 7. Point Frigate at the detector

Make a backup of your Frigate configuration. Then **replace** its `detectors:` and `model:` sections with:

```yaml
detectors:
  xdna1:
    type: zmq
    endpoint: tcp://192.0.2.10:5555   # IP address of the NPU machine
    request_timeout_ms: 500           # Frigate's default is 200 ms; a slower request makes Frigate reconnect

model:
  path: /config/model_cache/yolov9-m-320.onnx   # only the file name matters: it must match the compiled model
  model_type: yolo-generic
  width: 320
  height: 320
  input_tensor: nhwc
  input_dtype: int
  labelmap_path: /labelmap/coco-80.txt
```

- Frigate sends only the file name `yolov9-m-320.onnx` to the detector, which then loads
  `packages/yolov9-m-320.xdnapkg`. The file does not have to exist on the Frigate machine.
- `width` and `height` must match the model (`320` for the -320 models, `640` for yolov9-s-640).
- `input_tensor: nhwc` and `input_dtype: int` make Frigate send 8-bit pixels: 4× less data than floats, and the
  detector accepts both.
- If Frigate runs in Docker on the NPU machine itself, use the machine's network address, not `127.0.0.1`.
- Remove other detectors (`cpu`, `openvino`, …). Frigate would share the work with them, and they would need the model
  file.

**The detector must already run when Frigate starts.** Frigate checks the model only at startup: if the detector is
unreachable then, Frigate stays without detections until its next restart. On a machine that runs both, the
`enable` in step 6 takes care of that. With separate machines or containers, start the NPU one first.

Now restart Frigate.

## 8. Check that it works

- The detector log (`journalctl -u xdna1-detector -f`) shows the handshake
  `Handshake model_request='yolov9-m-320.onnx' -> {'model_available': True, 'model_loaded': True}`, and then, every 100
  requests, a line such as `reqs=100 model=yolov9-m-320 median e2e=18.62 ms (NPU=15.41 ms)`.
- Frigate's log shows `Model yolov9-m-320.onnx is ready`.
- Frigate's *System metrics* page shows the detector `xdna1` with an inference speed of about 15–20 ms.
- Walk in front of a camera: Frigate should detect a person.

## If something does not work

| What you see | What to do |
|---|---|
| Frigate log: `Failed to initialize model ...`, later `Model not ready, returning zero detections` | Frigate could not reach the detector when it started. Check that the service runs, that the address and port in `endpoint` are right and that no firewall blocks them. Then restart Frigate. |
| Detector log: `Model '....onnx' not found in /opt/xdna1-frigate/packages` | The file name in Frigate's `model.path` does not match a compiled model in `packages/`. Rename one of them, or compile that model. |
| Detector log: `Input shape ... does not match loaded model` | `width` / `height` in Frigate do not match the model. |
| Inference speed far above 20 ms | Something else uses the NPU, or the CPU is overloaded. Compare with `verify2` while Frigate is stopped. |
| Nothing works after a kernel or firmware update | Compile again (step 5) and run `verify2`. |

[FRIGATE.md](FRIGATE.md) has more options (thresholds, logging, Proxmox containers) and further error messages.

## Going back

Restore your backed-up Frigate configuration, restart Frigate, and stop the detector with
`systemctl disable --now xdna1-detector`.
