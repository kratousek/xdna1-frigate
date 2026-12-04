# Using the detector with Frigate

The detector runs as its own process next to Frigate and talks to it through Frigate's ZMQ detector interface
(Frigate 0.17 and newer; tested with 0.18). Frigate sends each region to be checked; the detector answers with up to
20 detections.

## 1. Prepare the packages

```sh
python3 -m xdnac.compile models/yolov9-m-320.onnx --calib-dir calib --out-dir packages
python3 -m xdnac.verify2 --models-dir models --images-dir calib --models yolov9-m-320.onnx --stress 2
```

The detector looks a model up by name: Frigate's `model.path` `.../yolov9-m-320.onnx` becomes
`<pkg-dir>/yolov9-m-320.xdnapkg`. `--fallback-model yolov9-m-320` serves that package for any unknown name.

## 2. Run the detector

```sh
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 \
python3 -m xdnac.frigate_zmq --pkg-dir packages --preload yolov9-m-320 --endpoint tcp://0.0.0.0:5555 --log-every 100
```

- `--preload` loads and warms up the model before the first request (well under a second).
- `--log-every 100` logs the median latency every 100 requests:
  `[xdna-zmq] reqs=100 model=yolov9-m-320 median e2e=18.62 ms (NPU=15.41 ms)`.
- `--conf` and `--iou` (default 0.4 / 0.4) are the score threshold and the NMS overlap, as in Frigate's own YOLO
  post-processing. Frigate applies its per-object filters (`min_score`, `threshold`) on top.
- The OpenMP settings keep the CPU threads from busy-waiting between frames.

`deploy/xdna1-detector.service` is a systemd unit for this (adjust the paths; it raises the locked-memory limit).

```sh
sudo cp deploy/xdna1-detector.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now xdna1-detector
journalctl -u xdna1-detector -f
```

The ZMQ endpoint has no authentication. Bind it to the address Frigate connects from (or `ipc://` on the same host),
or block the port in a firewall.

## 3. Configure Frigate

```yaml
detectors:
  xdna1:
    type: zmq
    endpoint: tcp://<detector host>:5555
    request_timeout_ms: 500   # Frigate's default is 200 ms; a slower request makes Frigate reconnect

model:
  path: /config/model_cache/yolov9-m-320.onnx   # the same ONNX file you compiled; its name selects the package
  model_type: yolo-generic
  width: 320
  height: 320
  input_tensor: nhwc
  input_dtype: int
  labelmap_path: /labelmap/coco-80.txt
```

`input_tensor: nhwc` with `input_dtype: int` makes Frigate send 8-bit pixels (a quarter of the data of floats); the
detector also accepts `nchw` and `float`. `deploy/frigate.yml` holds the same snippet.

Frigate asks the detector for the model only when it starts. If the detector is not reachable then, Frigate logs
`Failed to initialize model ...` and afterwards `Model not ready, returning zero detections`, and it detects nothing
until it is restarted. Start the detector before Frigate. If the detector restarts while Frigate runs, Frigate
reconnects by itself.

Restart Frigate; the detector logs the handshake
(`Handshake model_request='yolov9-m-320.onnx' -> {'model_available': True, 'model_loaded': True}`), and Frigate's
*System metrics* page shows the detector's inference speed.

## Running it in a Proxmox LXC container

The author runs the detector in an unprivileged Ubuntu container on Proxmox VE. The container needs the NPU device and
an unlimited locked-memory limit; in `/etc/pve/lxc/<id>.conf`:

```
dev0: /dev/accel/accel0,mode=0666
lxc.prlimit.memlock: unlimited
```

`mode=0666` lets every user in the container use the NPU; a `gid=` option restricts it to a group. The host needs the
`amdxdna` driver and the NPU firmware, the container only the Python packages and the runtime library (build it on any
x86-64 Linux with a compatible glibc, or install g++ in the container).

For Docker, use the image `ghcr.io/kratousek/xdna1-frigate` as described in the README ("Run it"). It needs the
same device and limit (`devices: /dev/accel/accel0`, `ulimits: memlock: -1`); in an LXC container Docker also needs
`features: nesting=1,keyctl=1`.

## Troubleshooting

- Frigate logs `Model not ready, returning zero detections`: the detector was not reachable when Frigate started;
  start it and restart Frigate (see above).
- `RuntimeError: ... is PCI 1022:17f0, not an XDNA1 NPU`: this NPU is not supported (see the README).
- The model fails to load with an out-of-memory or `mmap` error: raise the locked-memory limit (`ulimit -l unlimited`,
  `LimitMEMLOCK=infinity`, `lxc.prlimit.memlock: unlimited`).
- `Model '....onnx' not found in <pkg-dir>`: the package name must match Frigate's model file name, or use
  `--fallback-model`.
- Latency much higher than in the README: another process is using the NPU, or the CPU is busy; check with
  `python3 -m xdnac.verify2` while Frigate is stopped.
- `... was compiled with absolute DMA addresses, which are verified only on the tested NPU firmware ...`: the NPU
  firmware changed, or the package was compiled on another machine. Compile the packages again on this machine (the
  compiler then uses the firmware's address patching) and run `python3 -m xdnac.verify2`.
- After driver, firmware or kernel updates run `python3 -m xdnac.verify2` again.
