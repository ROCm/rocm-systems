// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// 256-bit stride comparisons with naturally aligned inputs and bounded scalar tails.
#include "backends.h"
#include <immintrin.h>

namespace rocjitsu::array::x86_64_v3 {
#include "trailing.h"
} // namespace rocjitsu::array::x86_64_v3

// Check complete vectors before the remaining elements, without overreading.
int rj_array_stride_x86_64_v3(const uint64_t *values, int count, uint32_t stride) {
  const int64_t step = stride;
  // Indices fit in 32 bits, so the cheaper unsigned 32x32 -> 64 multiply
  // constructs offsets exactly, including strides above INT32_MAX.
  const __m256i offsets =
      _mm256_mul_epu32(_mm256_set1_epi64x(step), _mm256_setr_epi64x(0, 1, 2, 3));
  __m256i expected = _mm256_add_epi64(_mm256_set1_epi64x(static_cast<int64_t>(values[0])), offsets);
  const __m256i advance = _mm256_set1_epi64x(step * 4);
  int i = 0;
  for (; i <= count - 4; i += 4) {
    const unsigned mismatches =
        15u ^ _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(
                  _mm256_loadu_si256(reinterpret_cast<const __m256i *>(values + i)), expected)));
    if (mismatches) {
      return i + rocjitsu::array::x86_64_v3::trailing(mismatches);
    }
    expected = _mm256_add_epi64(expected, advance);
  }
  for (; i < count; ++i) {
    if (values[i] != values[0] + uint64_t(i) * stride) {
      return i;
    }
  }
  return count;
}
