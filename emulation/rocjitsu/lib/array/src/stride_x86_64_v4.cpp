// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// 512-bit stride comparisons with naturally aligned inputs and bounded scalar tails.
#include "backends.h"
#include <immintrin.h>

namespace rocjitsu::array::x86_64_v4 {
#include "trailing.h"
} // namespace rocjitsu::array::x86_64_v4

// Check complete vectors before the remaining elements, without overreading.
int rj_array_stride_x86_64_v4(const uint64_t *values, int count, uint32_t stride) {
  const int64_t step = stride;
  // Indices fit in 32 bits, so the cheaper unsigned 32x32 -> 64 multiply
  // constructs offsets exactly, including strides above INT32_MAX.
  const __m512i offsets =
      _mm512_mul_epu32(_mm512_set1_epi64(step), _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7));
  __m512i expected = _mm512_add_epi64(_mm512_set1_epi64(static_cast<int64_t>(values[0])), offsets);
  const __m512i advance = _mm512_set1_epi64(step * 8);
  int i = 0;
  for (; i <= count - 8; i += 8) {
    const unsigned mismatches = _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(values + i), expected);
    if (mismatches) {
      return i + rocjitsu::array::x86_64_v4::trailing(mismatches);
    }
    expected = _mm512_add_epi64(expected, advance);
  }
  for (; i < count; ++i) {
    if (values[i] != values[0] + uint64_t(i) * stride) {
      return i;
    }
  }
  return count;
}
