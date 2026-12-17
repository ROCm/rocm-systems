// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Scalar word scans shared by the baseline and the tails of SIMD kernels.
// Include inside the backend's ISA-qualified namespace.
#pragma once
#include "compiler.h"

#include "trailing.h"

// Share the scan loop while leaving each requested Boolean operation static.
template <bool Difference, bool Exclude>
static inline int64_t first_in_words(const uint64_t *a, const uint64_t *b, const uint64_t *excluded,
                                     int begin, int count) {
  RJ_ARRAY_UNROLL(4)
  for (int i = begin; i < count; ++i) {
    uint64_t value = Difference ? (a[i] ^ b[i]) : (a[i] & b[i]);
    if constexpr (Exclude) {
      value &= ~excluded[i];
    }
    if (value != 0) {
      return int64_t(i) * 64 + trailing(value);
    }
  }
  return -1;
}
