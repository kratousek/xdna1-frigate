# Testing

Run these after installing, after changing the calibration images or the model, and after kernel, driver or NPU
firmware updates (compile the packages again first: the compiler chooses the address mode by the firmware, see
[HOW_IT_WORKS.md](HOW_IT_WORKS.md)). Latency measurements need an otherwise idle NPU and CPU: a second NPU user, or a
busy container on the same CPU cores, slows them down a lot.

## 1. The system: `scripts/check_system.sh`

Read-only. Checks the NPU device and its PCI id, the firmware version, access rights, the locked-memory limit, the
Python packages and the runtime library. Every line should say `OK` and the last line `ready`.

## 2. On the NPU, bit for bit: `xdnac.verify2`

```sh
python3 -m xdnac.verify2 --models-dir models --images-dir calib --models yolov9-s-320.onnx --stress 2
```

It compiles the model (the first 8 images of `--images-dir` calibrate it), writes the package to `--out-dir`
(default `packages`) and then checks, on the first 10 images:

| Line | What is checked | Pass condition |
|---|---|---|
| `[BIT-EXACT]` | every tensor the NPU computes against the reference simulator | 0 tensors differ |
| `[FAST I/O]` | the runtime's input quantization and output conversion against the plain numpy path | `True` |
| `[FAST TAIL]` | the C++ decoding of the YOLO head against ONNX Runtime | box < 0.02 px, score < 1e-5 |
| `[STRESS image k]` | with `--stress N`: all tensors again on N more images (catches stale data between frames) | 0 differ |
| `[DETECTIONS]` | the detections against the FP32 model in ONNX Runtime (confidence 0.25) | for information |
| `[CONFIDENT DETECTIONS]` | the detections Frigate gets (score >= 0.4) against the FP32 model; a match may score down to 0.25 | agreement >= 90 %, mean IoU >= 0.9 |
| `[LATENCY]` | median time per frame over `--iters` runs (default 20), split into NPU and CPU parts | - |

`--address-mode patch` checks the package variant that other firmware versions get (the default, `auto`, uses absolute
addresses on the tested firmware).

The exit code is 0 only if everything passed. An example (yolov9-m-320 on a Ryzen 7 8845HS, calibrated and checked on
8 frames from home cameras, most of them at night; the `[xopt]` statistics line is left out). The single-threshold
line shows two weak objects (scores 0.2–0.3) on one side only; the confident detections agree:

```
=== yolov9-m-320 (addresses: abs) ===
[BIT-EXACT] tensors differing from xdna-ref-sim: 0 of 198 | graph outputs identical -> PASS
[FAST I/O] runtime input quantization + NCHW float outputs identical to the numpy path: True
[FAST TAIL] state on | max difference from the ONNX Runtime tail on 8 images: box 9.16e-05 px, score 1.32e-07
[STRESS image 1] tensors differing: 0 of 198
[STRESS image 2] tensors differing: 0 of 198
[DETECTIONS 8 images, NPU vs FP32 ONNX Runtime] TP=2 FP=2 FN=0 | F1=66.7% | MeanIoU=0.996
[CONFIDENT DETECTIONS score >= 0.40, matched down to 0.25] FP32 0, NPU 1 | missed 0, extra 0 | MeanIoU=1.000 -> PASS
[LATENCY 20 runs] end-to-end 16.88 ms (59.2 FPS) | graph 16.43 | NPU 15.50 | sync 0.00 | pack 0.14 | unpack 0.00 | cpu-ops 0.69 | tail 0.45 | ioctls 9 tiles 666
>>> OVERALL: PASS <<<
```

When another process uses the NPU at the same time, the latency rises to 45–50 ms.

Bit-exactness is the main test: the reference simulator (`xdnac/ref_sim.py`) is an independent integer model of what
the engine must compute, so a single wrong bit anywhere on the NPU shows up. The detection check only says that the
quantization is good on these images; for accuracy use step 4. It judges the confident detections with a margin
(0.4 / 0.25) because quantization moves scores a little: with one threshold, a weak object near it appears on one side
only, and on 8 night frames with two objects that alone would fail the test.

While testing, `sudo dmesg | grep -i amdxdna` should not show new errors.

## 3. The detector without Frigate: `xdnac.zmq_check`

Start the detector (`python3 -m xdnac.frigate_zmq ...`, see [FRIGATE.md](FRIGATE.md)), then:

```sh
python3 -m xdnac.zmq_check --endpoint tcp://127.0.0.1:5555 --model yolov9-s-320.onnx --image calib/<an image>.jpg
```

It performs Frigate's handshake, sends the image 20 times as Frigate would (`nchw`, `float`) and prints the
detections in pixels of the image and the round-trip time.

## 4. Accuracy on COCO: `xdnac.eval_coco`

Needs `unzip` (`sudo apt install unzip`) and about 3 GB of disk for COCO val2017 and its annotations.

```sh
mkdir -p coco && cd coco
curl -LO http://images.cocodataset.org/zips/val2017.zip                       # 5000 images, about 1 GB
curl -LO http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ..
python3 -m xdnac.eval_coco --coco-dir coco --models-dir models --images-dir calib \
    --models yolov9-s-320.onnx --fp32-limit 500 --npu-limit 500
```

It computes the official COCO mAP (pycocotools) of the NPU and of the FP32 model on the first images of val2017
(by image id), the agreement of their detections, and with a larger `--npu-limit` (up to 5000) it doubles as a
stress test with latency percentiles and a memory-leak check. The input is letterboxed as in the YOLOv9 evaluation.
The README's numbers come from `--fp32-limit 500 --npu-limit 500`. The FP32 part runs on the CPU and takes longer
than the NPU part.

## 5. In Frigate

The detector logs the median latency every `--log-every` requests, and Frigate's *System metrics* page shows the
detector's inference speed. Compare a few events with what you expect before relying on it.
