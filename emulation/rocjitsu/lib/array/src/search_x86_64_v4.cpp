// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Find free aligned runs with bounded bitset arithmetic.
#include "backends.h"
#include <immintrin.h>

namespace rocjitsu::array::x86_64_v4 {
#include "search_impl.h"

// Erode multiple adjacent words together, testing 512 candidate starts per group.
// The shifted high vector is bounded explicitly, including a partial final word.
static inline int64_t find_zero_run(const uint64_t *words, int bits, int start, int length,
                                    int alignment) {
  if (length > bits || start > bits - length) {
    return -1;
  }
  if (bits < 512 || length > 64 || alignment > 64) {
    return find_zero_run_scalar(words, bits, start, length, alignment);
  }
  const int last = bits - length;
  const int64_t candidate = (int64_t(start) + alignment - 1) & -int64_t(alignment);
  if (candidate > last) {
    return -1;
  }
  const int first_word = static_cast<int>(candidate / 64);
  const int word_count = static_cast<int>((int64_t(bits) + 63) / 64);
  const auto ones = _mm512_set1_epi64(-1);
  const auto aligned = _mm512_set1_epi64(static_cast<int64_t>(aligned_starts(alignment)));
  int i = first_word;
  for (; i <= last / 64 - 7; i += 8) {
    const auto lo_bits = _mm512_loadu_si512(words + i);
    const auto hi_bits = i + 8 < word_count ? _mm512_loadu_si512(words + i + 1)
                                            : _mm512_maskz_loadu_epi64(0x7f, words + i + 1);
    auto lo = _mm512_xor_si512(lo_bits, ones);
    auto hi = _mm512_xor_si512(hi_bits, ones);
    // Aligned pairs never straddle words, so one constant shift finds all starts.
    if (length == 2 && alignment >= 2) {
      lo = _mm512_and_si512(lo, _mm512_srli_epi64(lo, 1));
    } else {
      for (int span = 1; span < length; span *= 2) {
        const int step = span < length - span ? span : length - span;
        const auto right = _mm_cvtsi32_si128(step);
        const auto left = _mm_cvtsi32_si128(64 - step);
        lo = _mm512_and_si512(
            lo, _mm512_or_si512(_mm512_srl_epi64(lo, right), _mm512_sll_epi64(hi, left)));
        hi = _mm512_and_si512(hi, _mm512_srl_epi64(hi, right));
      }
    }
    lo = _mm512_and_si512(lo, aligned);
    if (i == first_word && candidate % 64 != 0) {
      lo = _mm512_mask_mov_epi64(lo, 1,
                                 _mm512_and_si512(lo, _mm512_set1_epi64(static_cast<int64_t>(
                                                          UINT64_MAX << (candidate % 64)))));
    }
    const int occupied = _mm512_test_epi64_mask(lo, lo);
    if (occupied != 0) {
      uint64_t lanes[8];
      _mm512_storeu_si512(lanes, lo);
      const int lane = trailing(static_cast<uint64_t>(occupied));
      const int64_t found = int64_t(i + lane) * 64 + trailing(lanes[lane]);
      return found <= last ? found : -1;
    }
  }
  const int64_t tail_start = int64_t(i) * 64;
  if (tail_start > last) {
    return -1;
  }
  return find_zero_run_scalar(words, bits,
                              static_cast<int>(tail_start > candidate ? tail_start : candidate),
                              length, alignment);
}
} // namespace rocjitsu::array::x86_64_v4

// Keep every callable search helper in its own compilation tier.
int64_t rj_array_find_zero_run_x86_64_v4(const uint64_t *words, int bits, int start, int length,
                                         int alignment) {
  return rocjitsu::array::x86_64_v4::find_zero_run(words, bits, start, length, alignment);
}
