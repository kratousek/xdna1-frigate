// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// From iree-amd-aie (commit fddfec1), compiler/plugins/target/AMD-AIE/iree-amd-aie/Target/uKernels/npu4/peano/
// zero_fill.cc, modified for xdna1-frigate: zero_fill micro-kernels for AIE2 (npu1) with the tile sizes of this
// engine and their own unrolling.

template <int M, int N, int r, int u>
void zero_fill_vectorized(v16int32 *__restrict pC, unsigned offsetC) {
  static_assert((M * N) % r == 0);
  v16int32 zeros = broadcast_zero_to_v16int32();
#pragma clang loop unroll_count(u)
  for (unsigned i = offsetC / r; i < offsetC / r + M * N / r; i++) {
    pC[i] = zeros;
  }
}

template <int M, int N, int r, int u>
void zero_fill_vectorized(v16float *__restrict pC, unsigned offsetC) {
  static_assert((M * N) % r == 0);
  v16float zeros = broadcast_zero_to_v16float();
#pragma clang loop unroll_count(u)
  for (unsigned i = offsetC / r; i < offsetC / r + M * N / r; i++) {
    pC[i] = zeros;
  }
}

extern "C" {
#define zero_fill_vectorized_c_func(ctype_out, mlir_type_out, M, N, r, u)          \
  void zero_fill_##mlir_type_out##_##M##x##N(ctype_out *c_out, unsigned offsetC) { \
    zero_fill_vectorized<M, N, r, u>(c_out, offsetC);                              \
  }

zero_fill_vectorized_c_func(v16int32, i32, 16, 16, 16, 4)
zero_fill_vectorized_c_func(v16int32, i32, 16, 48, 16, 4)
zero_fill_vectorized_c_func(v16int32, i32, 32, 16, 16, 4)
zero_fill_vectorized_c_func(v16int32, i32, 32, 32, 16, 8)
zero_fill_vectorized_c_func(v16int32, i32, 64, 16, 16, 8)
zero_fill_vectorized_c_func(v16int32, i32, 64, 32, 16, 8)
zero_fill_vectorized_c_func(v16int32, i32, 64, 64, 16, 8)
}
