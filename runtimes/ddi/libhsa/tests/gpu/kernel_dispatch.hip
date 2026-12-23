// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
extern "C" __global__ void rocddi_increment(unsigned *out) { out[0] += 1; }

// Exercise a second descriptor where the HSA minimum alignment is too small.
using Vector = unsigned __attribute__((ext_vector_type(16)));
extern "C" __global__ void rocddi_aligned(unsigned *out, Vector value) {
  out[0] = value[0];
}

// Dynamic addressing prevents the compiler from scalarizing this private
// array. The host checks that the code object actually requests scratch.
extern "C" __global__ void rocddi_scratch_increment(unsigned *out) {
  volatile unsigned slots[64];
  const unsigned index = out[0] & 63;
  slots[index] = out[0] + 1;
  out[0] = slots[index];
}
