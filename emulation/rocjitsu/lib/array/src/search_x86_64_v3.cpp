// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Find free aligned runs with bounded bitset arithmetic.
#include "backends.h"
#include <immintrin.h>

namespace rocjitsu::array::x86_64_v3 {
#include "search_impl.h"

// Erode multiple adjacent words together, testing 256 candidate starts per group.
// The shifted high vector is bounded explicitly, including a partial final word.
static inline int64_t find_zero_run(const uint64_t *words, int bits, int start, int length,
                                    int alignment) {
  if (length > bits || start > bits - length) {
    return -1;
  }
  if (bits < 256 || length > 64 || alignment > 64) {
    return find_zero_run_scalar(words, bits, start, length, alignment);
  }
  const int last = bits - length;
  const int64_t candidate = (int64_t(start) + alignment - 1) & -int64_t(alignment);
  if (candidate > last) {
    return -1;
  }
  const int first_word = static_cast<int>(candidate / 64);
  const int word_count = static_cast<int>((int64_t(bits) + 63) / 64);
  const auto ones = _mm256_set1_epi64x(-1);
  const auto aligned = _mm256_set1_epi64x(static_cast<int64_t>(aligned_starts(alignment)));
  int i = first_word;
  for (; i <= last / 64 - 3; i += 4) {
    const auto lo_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(words + i));
    const auto hi_bits =
        i + 4 < word_count
            ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(words + i + 1))
            : _mm256_maskload_epi64(reinterpret_cast<const long long *>(words + i + 1),
                                    _mm256_set_epi64x(0, -1, -1, -1));
    auto lo = _mm256_xor_si256(lo_bits, ones);
    auto hi = _mm256_xor_si256(hi_bits, ones);
    // A register pair needs one fixed shift. Only unaligned pairs can cross a word.
    if (length == 2) {
      auto next = _mm256_srli_epi64(lo, 1);
      if (alignment == 1) {
        next = _mm256_or_si256(next, _mm256_slli_epi64(hi, 63));
      }
      lo = _mm256_and_si256(lo, next);
    } else {
      for (int span = 1; span < length; span *= 2) {
        const int step = span < length - span ? span : length - span;
        const auto right = _mm_cvtsi32_si128(step);
        const auto left = _mm_cvtsi32_si128(64 - step);
        lo = _mm256_and_si256(
            lo, _mm256_or_si256(_mm256_srl_epi64(lo, right), _mm256_sll_epi64(hi, left)));
        hi = _mm256_and_si256(hi, _mm256_srl_epi64(hi, right));
      }
    }
    lo = _mm256_and_si256(lo, aligned);
    if (i == first_word && candidate % 64 != 0) {
      lo = _mm256_blend_epi32(lo,
                              _mm256_and_si256(lo, _mm256_set1_epi64x(static_cast<int64_t>(
                                                       UINT64_MAX << (candidate % 64)))),
                              3);
    }
    const int occupied =
        (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, _mm256_setzero_si256())))) &
        15;
    if (occupied != 0) {
      uint64_t lanes[4];
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes), lo);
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
} // namespace rocjitsu::array::x86_64_v3

// Keep every callable search helper in its own compilation tier.
int64_t rj_array_find_zero_run_x86_64_v3(const uint64_t *words, int bits, int start, int length,
                                         int alignment) {
  return rocjitsu::array::x86_64_v3::find_zero_run(words, bits, start, length, alignment);
}
