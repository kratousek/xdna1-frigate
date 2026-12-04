# Building

## The runtime library (needed)

```sh
sudo apt install g++ linux-libc-dev        # Debian / Ubuntu
scripts/build_runtime.sh                   # -> xdnac/runtime/libxdnac_rt.so
```

The library is the C++ runtime (`xdnac/runtime/*.cpp`) linked with the bundled user-space interface to the `amdxdna`
driver (`third_party/amdxdna-shim`). It uses AVX2 and OpenMP. Build it on the machine that runs the detector, or on
another x86-64 Linux with the same or an older glibc and copy the `.so` over (the detector machine then needs only
`libgomp`, which comes with gcc's runtime libraries).

## The NPU engine (advanced, not needed)

`xdnac/pdi_lib/xopt_v9.pdi` and `xopt_v9.npu_inst.txt` are the prebuilt NPU engine. Rebuilding them is only needed
to change the engine; `scripts/build_engine.sh` rebuilds it from `engine/` and compares the result with the shipped
files (expected: `identical to the shipped engine` for both).

What it is: a PDI is the configuration image of the NPU's AI Engine array - the programs of the 16 cores (4 columns x
4 rows) and the setup of their DMAs and stream switches. The engine is one "tile" kernel: an int16 x int8 matrix
product with a full-depth reduction, requantization, SiLU and residual add, which the compiler streams every
convolution of the network through (see [HOW_IT_WORKS.md](HOW_IT_WORKS.md)).

### Toolchain

The engine is built with [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie) and the
[Peano](https://github.com/Xilinx/llvm-aie) compiler for AI Engines. Versions used for the shipped engine:

- iree-amd-aie commit `fddfec1be6ceefbdb890079d957947dfa1fe0848` (2026-06-04), with one change (below), built as
  its README describes; the shipped engine came from a Release build configured with
  `IREE_CMAKE_PLUGIN_PATHS=<checkout>`, `IREE_EXTERNAL_HAL_DRIVERS=amdxdna`, `IREE_TARGET_BACKEND_DEFAULTS=OFF`,
  `IREE_TARGET_BACKEND_LLVM_CPU=ON`, `IREE_HAL_DRIVER_DEFAULTS=OFF`. The build provides `tools/iree-compile`,
  `tools/aie_cdo_gen_test` and `lib/libiree-aie-bootgen.a`;
- Peano: the `llvm-aie` wheel `19.0.0.2025052701+31d2aa6e`;
- g++, and the OpenSSL headers (`libssl-dev`) for the small bootgen front end in `engine/tools/bootgen_main.cpp`.

The change to iree-amd-aie: at that commit it has Peano microkernels only for npu4 (and Chess ones for npu1), so
`iree-compile` would stop with `Failed to get ukernel file content`. Copy ours in and register them before building
iree-amd-aie:

```sh
cd <iree-amd-aie checkout>
mkdir -p compiler/plugins/target/AMD-AIE/iree-amd-aie/Target/uKernels/npu1/peano
cp <this repository>/engine/ukernels/*.cc compiler/plugins/target/AMD-AIE/iree-amd-aie/Target/uKernels/npu1/peano/
git apply <this repository>/engine/iree-amd-aie-npu1-peano-ukernels.patch
```

(`scripts/build_engine.sh` substitutes the files in `engine/ukernels` at compile time anyway, so after changing them
you do not need to rebuild iree-amd-aie.)

### Build

```sh
IREE_AMD_AIE_BUILD=<iree-amd-aie build dir> \
IREE_AMD_AIE_INSTALL=<iree-amd-aie install dir> \
PEANO=<llvm-aie install dir> \
scripts/build_engine.sh                    # -> build/engine/xopt_v9.{pdi,npu_inst.txt}, compared with xdnac/pdi_lib
```

`--install` copies the result into `xdnac/pdi_lib`. The build takes a few seconds:

1. `iree-compile` builds `engine/in.mlir` (a 256 x 1280 int16 by 1280 x 128 int8 matrix product with requantization)
   for `npu1_4col`. The Peano wrappers the script writes make it compile the microkernels of `engine/ukernels` and
   pass the generated LLVM IR through `engine/tools/opt_loop.py`, which replaces the core loop with the engine's own
   (parameter block, sliding window, fused epilog, residual pass).
2. `engine/tools/mkdev.py` takes the device description `engine/dev/stock_256x128x128.mlir` (taken from iree-amd-aie's
   output for the stock 256x128x128 tile) and applies two edits: activations go straight from the shim DMA to the
   cores, and the cores get 66-position activation buffers for the sliding window.
3. `aie_cdo_gen_test` (from the iree-amd-aie build) turns the device description and the core ELFs into CDO streams,
   and bootgen packs them into the PDI.

After any change to the engine, the code generator (`xdnac/codegen*.py`) and the reference simulator
(`xdnac/ref_sim.py`) must describe the same arithmetic, and `python3 -m xdnac.verify2` must pass on the NPU.
