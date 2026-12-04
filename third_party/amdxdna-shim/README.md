# amdxdna-shim

The user-space side of the Linux `amdxdna` NPU driver interface (device, buffer objects, hardware contexts, command
queues), copied **unmodified** from [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie) at commit
`fddfec1be6ceefbdb890079d957947dfa1fe0848` (2026-06-04), directory
`runtime/src/iree-amd-aie/driver/amdxdna/shim/linux/kmq`. `scripts/build_runtime.sh` compiles it into the runtime
library.

Licenses (see the SPDX lines in the files):

| Files | License |
|---|---|
| `bo.*`, `device.*`, `fence.*`, `hwctx.*`, `hwq.*`, `kernel.*`, `shim_debug.*` | Apache-2.0 (Copyright AMD), as part of iree-amd-aie: Apache License v2.0 with LLVM Exceptions, `LICENSE.iree-amd-aie` |
| `xrt_mem.h` | Apache-2.0 (Copyright Xilinx) |
| `ert.h` | Apache-2.0 or GPL-2.0, at your option (Copyright Xilinx) |
| `amdxdna_accel.h` | GPL-2.0 WITH Linux-syscall-note (the kernel driver's UAPI header; the note allows its use by user programs), `LICENSE.GPL-2.0` |
