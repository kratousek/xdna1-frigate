# Models

No models are included in this repository. The detector runs YOLOv9 models exported to ONNX, the same files Frigate's
own documentation describes.

## Which models work

| Model | Status |
|---|---|
| yolov9-s-320 | tested: bit-exact on the NPU, COCO mAP measured |
| yolov9-m-320 | tested: bit-exact on the NPU, COCO mAP measured (the model the author runs with Frigate) |
| yolov9-s-640 | tested: bit-exact on the NPU, COCO mAP measured |
| yolov9-c-320 | tested: bit-exact on the NPU, COCO mAP measured (the most accurate one tested at 320) |
| other YOLOv9 sizes (t, e) and input sizes | untested; may compile and run, `xdnac.verify2` will tell |
| other model families | not supported |

The model needs a fixed square input `[1, 3, S, S]` (S a multiple of 32) and the plain YOLOv9 output `[1, 84, N]`
(80 COCO classes, no NMS in the model) - which is what the export below produces.

## Export (recommended): `scripts/export_yolov9.sh`

```sh
scripts/export_yolov9.sh s 320          # -> models/yolov9-s-320.onnx
scripts/export_yolov9.sh m 320          # -> models/yolov9-m-320.onnx
scripts/export_yolov9.sh s 640          # -> models/yolov9-s-640.onnx
scripts/export_yolov9.sh c 320          # -> models/yolov9-c-320.onnx
```

The script needs `git`, `curl` and [uv](https://docs.astral.sh/uv/) (`pip install uv` in the venv is enough; uv
supplies the Python 3.11 that PyTorch 2.5.1 needs). The first run downloads about 1 GB (PyTorch for the CPU and the
YOLOv9 requirements) into `build/yolov9-export`, which then takes about 2 GB. It pins everything that changes the exported graph: YOLOv9 repository commit `5b1ea9a`,
PyTorch 2.5.1, ONNX opset 12, onnx 1.18.0, onnxsim 0.8.1. It reproduces the tested files byte for byte:

| File | Size (bytes) | SHA-256 |
|---|---|---|
| yolov9-s-320.onnx | 28 643 952 | `f96b4e4fca1209e4b1fa4b204b444447183fd2837140f32fdda44cbaefde449a` |
| yolov9-m-320.onnx | 80 084 076 | `083d7a7acd0a3dddcfa4f1103419bde11bcd4b3952cba1d5473ebe1c70649201` |
| yolov9-s-640.onnx | 28 719 595 | `d0f7b564a332186844edb05c9e301337e410f37365f9eba63117f9d0cd724541` |
| yolov9-c-320.onnx | 101 332 018 | `015a0badfee4da95e41b6ac405c742e61f6dad814b4c337d02ae5ea0cfa42e24` |

## Export with Frigate's Docker command

Frigate's documentation ([Object Detectors](https://docs.frigate.video/configuration/object_detectors), section
*Downloading YOLO Models → YOLOv9*) has a Docker command that exports YOLOv9 with the newest PyTorch. Those steps were
tested outside Docker with PyTorch 2.15.0 for yolov9-s-320: PyTorch then writes an ONNX opset 18 model with a slightly
different graph, but the compiled NPU part (weights and command streams) is identical to that of the pinned export,
and the model passed `xdnac.verify2` on the NPU (bit-exact, same detections). The Docker command itself was not run.
Use the same file for Frigate's `model.path` and for the compiler.

## Calibration images

The compiler quantizes the network to 8-bit weights and 16-bit activations. The activation ranges come from
**8 calibration images**: the first 8 JPEG or PNG files, in name order, of the directory you pass with `--calib-dir`
(`--images-dir` for `verify2` and `eval_coco`). They are resized to the model's input size (no letterbox), the way
Frigate feeds its detector.

- Use frames that look like what the detector will see: snapshots or recording frames from your own cameras, ideally
  day and night. The numbers in the README were calibrated on 8 generic street and traffic photos.
- Compile again after changing the images; the package depends on them.
- The same images and the same library versions give the same package, byte for byte. On another machine or with other
  numpy / ONNX Runtime versions a few scale factors can differ in their last bits. That is harmless: every package is
  checked against its own reference.

## Licenses

YOLOv9 (code and weights) is GPL-3.0: <https://github.com/WongKinYiu/yolov9>. The exported ONNX files and the compiled
packages are derived from those weights; this repository contains neither.
