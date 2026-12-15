// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Find the first intersection or difference, optionally excluding already-ready bits.
#include "backends.h"
#include <immintrin.h>
namespace rocjitsu::array::x86_64_v3 {
#include "bitset_words.h"

// Share the scan loop while leaving each requested Boolean operation static.
template <bool Difference, bool Exclude>
static int64_t first(const uint64_t *a, const uint64_t *b, const uint64_t *excluded, int count) {
  int i = 0;
  for (; i <= count - 4; i += 4) {
    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
    const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
    auto value = Difference ? _mm256_xor_si256(x, y) : _mm256_and_si256(x, y);
    if constexpr (Exclude) {
      value = _mm256_andnot_si256(
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(excluded + i)), value);
    }
    if (!_mm256_testz_si256(value, value)) {
      uint64_t words[4];
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(words), value);
      for (int lane = 0; lane < 4; ++lane) {
        if (words[lane] != 0) {
          return int64_t(i + lane) * 64 + trailing(words[lane]);
        }
      }
    }
  }
  return first_in_words<Difference, Exclude>(a, b, excluded, i, count);
}
} // namespace rocjitsu::array::x86_64_v3

// Find the first visible overlap; a null exclusion selects the cheaper binary scan.
int64_t rj_array_first_intersection_x86_64_v3(const uint64_t *a, const uint64_t *b,
                                              const uint64_t *excluded, int count) {
  using namespace rocjitsu::array::x86_64_v3;
  return excluded ? first<false, true>(a, b, excluded, count)
                  : first<false, false>(a, b, nullptr, count);
}
// Find the first unequal bit without allocating or constructing an XOR array.
int64_t rj_array_first_difference_x86_64_v3(const uint64_t *a, const uint64_t *b, int count) {
  return rocjitsu::array::x86_64_v3::first<true, false>(a, b, nullptr, count);
}
