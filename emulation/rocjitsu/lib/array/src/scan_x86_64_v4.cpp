// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Find the first intersection, optionally excluding already-ready bits.
#include "backends.h"
#include <immintrin.h>
namespace rocjitsu::array::x86_64_v4 {
#include "bitset_words.h"

// Keep optional exclusion out of the inner loop when it is not requested.
template <bool Exclude>
static int64_t first(const uint64_t *a, const uint64_t *b, const uint64_t *excluded, int count) {
  int i = 0;
  for (; i <= count - 8; i += 8) {
    const auto x = _mm512_loadu_si512(a + i);
    const auto y = _mm512_loadu_si512(b + i);
    auto value = _mm512_and_si512(x, y);
    if constexpr (Exclude) {
      value = _mm512_andnot_si512(_mm512_loadu_si512(excluded + i), value);
    }
    const auto lanes = _mm512_test_epi64_mask(value, value);
    if (lanes != 0) {
      const int lane = trailing(lanes);
      // Reload just the selected word instead of compressing a whole ZMM.
      // This avoids VPCOMPRESSQ latency on Zen4 and needs no scratch array.
      uint64_t bits = (a[i + lane] & b[i + lane]);
      if constexpr (Exclude) {
        bits &= ~excluded[i + lane];
      }
      return int64_t(i + lane) * 64 + trailing(bits);
    }
  }
  return first_in_words<false, Exclude>(a, b, excluded, i, count);
}
} // namespace rocjitsu::array::x86_64_v4

// Find the first visible overlap; a null exclusion selects the cheaper binary scan.
int64_t rj_array_first_intersection_x86_64_v4(const uint64_t *a, const uint64_t *b,
                                              const uint64_t *excluded, int count) {
  using namespace rocjitsu::array::x86_64_v4;
  return excluded ? first<true>(a, b, excluded, count) : first<false>(a, b, nullptr, count);
}
