#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build the runtime library xdnac/runtime/libxdnac_rt.so (C++17, OpenMP, AVX2) from xdnac/runtime and the bundled
# amdxdna user-space shim (third_party/amdxdna-shim).
# Needs: g++ (C++17), OpenMP (libgomp, part of g++), the Linux UAPI headers (Debian/Ubuntu: linux-libc-dev).
# Usage: scripts/build_runtime.sh            (CXX=clang++ scripts/build_runtime.sh for another compiler)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SHIM="$ROOT/third_party/amdxdna-shim"
RT="$ROOT/xdnac/runtime"
CXX=${CXX:-g++}

"$CXX" -O3 -mavx2 -mclflushopt -fopenmp -std=c++17 -shared -fPIC -I"$SHIM" \
    "$RT/xdnac_rt.cpp" "$RT/xdnac_graph.cpp" \
    "$SHIM/bo.cpp" "$SHIM/device.cpp" "$SHIM/fence.cpp" "$SHIM/hwctx.cpp" "$SHIM/hwq.cpp" "$SHIM/kernel.cpp" \
    "$SHIM/shim_debug.cpp" \
    -o "$RT/libxdnac_rt.so.new"
mv "$RT/libxdnac_rt.so.new" "$RT/libxdnac_rt.so"
echo "built $RT/libxdnac_rt.so"
