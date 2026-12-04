# How it works

```
model.onnx --frontend--> NPU graph + CPU tail --quantizer--> int8 / int16 graph --code generator--> package (.xdnapkg)
package + engine (PDI) --runtime--> NPU (convolutions) + CPU (pooling, upsampling, head decoding) --> detections
```

## Frontend (`frontend.py`, `ir.py`)

Reads the ONNX graph and turns the backbone and neck into an NHWC graph of convolutions (with their SiLU activations),
additions, concatenations, slices, pooling and upsampling. The decoding part of the YOLO head (distribution focal loss,
anchors, box conversion) is cut off and saved as `cpu_tail.onnx`; it runs on the CPU.

## Quantizer (`quantizer.py`, `silu_poly.py`)

- Weights: int8 with one scale per output channel. Activations: int16 with one scale per tensor, from the value ranges
  seen on the 8 calibration images. Biases: int32.
- Every convolution output is requantized with an exact integer multiply-and-shift (48-bit multipliers).
- SiLU is computed as `relu(x) - d(|x|)`, where `d` is a degree-10 polynomial fitted per layer and evaluated in
  int16 fixed point on the NPU (no lookup table).

## NPU engine (`engine/`, built into `xdnac/pdi_lib/xopt_v9.pdi`)

One configuration of the AI Engine array serves every convolution of every model: a *tile* computes 128 output channels
for up to 256 output positions over the full input depth, on 16 cores (4 columns x 4 rows, 64 x 32 outputs each).
Per tile, the weight stream starts with a parameter block (requantization constants, polynomial coefficients, row masks,
the plan of the tile), followed by the weights. The activations are read by the shim DMA straight from the input
tensor in memory, with chained buffer descriptors standing in for im2col; for 3x3 kernels the cores reuse each
activation chunk for the three kernel columns (a sliding window of 66 positions). A residual addition is done in the
epilog, with the second operand streamed in after the product. The microkernels are in `engine/ukernels`, the core loop
in `engine/tools/opt_loop.py`.

## Code generator (`planner.py`, `codegen.py`, `codegen2.py`, `txn.py`)

Splits every convolution (1x1 and 3x3, stride 1 and 2, including the first one) into tile runs, writes the weights with
their parameter blocks (`weights.bin`), and writes the DMA command streams of the runs (`txns.bin`). Consecutive
convolutions form *segments* that are submitted to the NPU together; independent runs within a segment are queued
behind one wait. For yolov9-s-320: 185 convolutions in 11 segments, all 42 additions fused into convolutions,
concatenations and slices handled by the memory layout. `program.json` describes the buffers and the steps.

The DMA descriptors need the addresses of the buffers. With *absolute addresses* (the default on the tested NPU
firmware) the runtime writes them into the control code once, when it loads the package, and up to three independent
runs are queued behind one wait. With *address patching* (the default on any other firmware) the firmware fills them in
at every run and every run waits for the previous one. Absolute addresses depend on the address offset the firmware
applies, which was measured on firmware 1.5.2.380 only; `xdnac.compile --address-mode` chooses, `xdnac/device.py`
decides the default, and the runtime refuses a package with absolute addresses on other firmware.

## Runtime (`xdnac/runtime/*.cpp`, `runtime_npu2.py`)

Opens the NPU through the `amdxdna` driver (the bundled shim in `third_party/amdxdna-shim`), loads the engine once,
allocates the weights, the activation arena and the command buffers as driver buffer objects shared with the NPU and
patches their addresses into the command streams. Per frame it quantizes the input, runs the segments on the NPU and
the few remaining operators (pooling, upsampling, a few copies) on the CPU with OpenMP, de-quantizes the outputs and
decodes the YOLO head in C++. The C++ head decoding is checked against ONNX Runtime running `cpu_tail.onnx` during the
warm-up and falls back to ONNX Runtime if the two disagree.

## Reference simulator (`ref_sim.py`) and tests

The reference simulator executes the quantized graph with the integer arithmetic of the engine: the same products,
roundings, requantization and polynomial. `xdnac.verify2` runs a model on the NPU and compares **every** tensor with
the simulator; a single differing bit fails the test. The simulator is also how the quantization was developed and
checked against the FP32 model without the NPU.

## Detector (`frigate_zmq.py`)

Implements Frigate's ZMQ detector protocol: the model handshake, then one request per region; it converts Frigate's
input tensor, runs the model and applies the same score threshold and non-maximum suppression as Frigate's own YOLO
post-processing, returning up to 20 detections.
