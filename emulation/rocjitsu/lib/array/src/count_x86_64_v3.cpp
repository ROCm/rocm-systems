// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Population count for x86-64-v3 word arrays.
#include "backends.h"
#include "compiler.h"
#include <immintrin.h>

// Count the register-set shapes directly and use nibble shuffles for arbitrary lengths.
uint64_t rj_array_count_bits_x86_64_v3(const uint64_t *a, int count) {
  if (count < 4) {
    uint64_t sum = 0;
    for (int i = 0; i < count; ++i) {
      sum += _mm_popcnt_u64(a[i]);
    }
    return sum;
  }
  // Register sets contain 34 ordinary words followed by one optional special word.
  if (count == 34 || count == 35) {
    uint64_t sum = 0;
    RJ_ARRAY_UNROLL(34)
    for (int i = 0; i < 34; ++i) {
      sum += _mm_popcnt_u64(a[i]);
    }
    return count == 35 ? sum + _mm_popcnt_u64(a[34]) : sum;
  }
  const __m256i table = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2,
                                         1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i mask = _mm256_set1_epi8(15);
  __m256i sums = _mm256_setzero_si256();
  int i = 0;
  for (; i <= count - 4; i += 4) {
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const __m256i low = _mm256_shuffle_epi8(table, _mm256_and_si256(x, mask));
    const __m256i high =
        _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask));
    sums =
        _mm256_add_epi64(sums, _mm256_sad_epu8(_mm256_add_epi8(low, high), _mm256_setzero_si256()));
  }
  const __m128i halves =
      _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
  uint64_t sum = _mm_cvtsi128_si64(_mm_add_epi64(halves, _mm_unpackhi_epi64(halves, halves)));
  for (; i < count; ++i) {
    sum += _mm_popcnt_u64(a[i]);
  }
  return sum;
}
