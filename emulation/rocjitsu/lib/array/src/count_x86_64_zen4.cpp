// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Population count for x86-64-zen4 word arrays.
#include "backends.h"
#include "compiler.h"
#include <immintrin.h>

// Count all words with no alignment or padding requirement.
uint64_t rj_array_count_bits_x86_64_zen4(const uint64_t *a, int count) {
  __m512i sums = _mm512_setzero_si512();
  int i = 0;
  RJ_ARRAY_UNROLL(4)
  for (; i <= count - 8; i += 8) {
    sums = _mm512_add_epi64(sums, _mm512_popcnt_epi64(_mm512_loadu_si512(a + i)));
  }
  uint64_t sum = _mm512_reduce_add_epi64(sums);
  for (; i < count; ++i) {
    sum += _mm_popcnt_u64(a[i]);
  }
  return sum;
}
