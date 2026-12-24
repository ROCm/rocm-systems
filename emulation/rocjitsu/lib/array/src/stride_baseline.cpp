// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Portable comparison with no extra storage or vector-width assumptions.
#include "backends.h"
#include "compiler.h"

// Check a progression whose endpoint has already been proven representable.
int rj_array_stride_baseline(const uint64_t *values, int count, uint32_t stride) {
  RJ_ARRAY_UNROLL(4)
  for (int i = 1; i < count; ++i) {
    if (values[i] != values[0] + uint64_t(i) * stride) {
      return i;
    }
  }
  return count;
}
