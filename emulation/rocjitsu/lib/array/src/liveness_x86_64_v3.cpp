// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 dataflow for 35 naturally aligned words: eight YMM chunks and a 3-word tail.
#include "backends.h"
#include "compiler.h"
#include <immintrin.h>

namespace rocjitsu::array::x86_64_v3 {
// Return (value & ~kill) | gen without reading or publishing storage.
static inline __m128i transfer(__m128i value, __m128i kill, __m128i gen) {
  return _mm_or_si128(_mm_andnot_si128(kill, value), gen);
}
// Return (value & ~kill) | gen without reading or publishing storage.
static inline __m256i transfer(__m256i value, __m256i kill, __m256i gen) {
  return _mm256_or_si256(_mm256_andnot_si256(kill, value), gen);
}
} // namespace rocjitsu::array::x86_64_v3

using rocjitsu::array::x86_64_v3::transfer;

// Union all sources before publishing; comparisons avoid materializing temporary sets.
bool rj_array_update_liveness_x86_64_v3(uint64_t *live_in, uint64_t *live_out, const uint64_t *kill,
                                        const uint64_t *gen, const uint64_t *const *successors,
                                        int successor_count) {
  __m256i values[8];
  __m128i tail;
  uint64_t last;
  if (successor_count != 0) {
    const uint64_t *first = successors[0];
    RJ_ARRAY_UNROLL(8)
    for (int i = 0; i < 8; ++i) {
      values[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(first + 4 * i));
    }
    tail = _mm_loadu_si128(reinterpret_cast<const __m128i *>(first + 32));
    last = first[34];
  } else {
    RJ_ARRAY_UNROLL(8)
    for (int i = 0; i < 8; ++i) {
      values[i] = _mm256_setzero_si256();
    }
    tail = _mm_setzero_si128();
    last = 0;
  }
  for (int s = 1; s < successor_count; ++s) {
    const uint64_t *source = successors[s];
    RJ_ARRAY_UNROLL(8)
    for (int i = 0; i < 8; ++i) {
      values[i] = _mm256_or_si256(
          values[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source + 4 * i)));
    }
    tail = _mm_or_si128(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(source + 32)));
    last |= source[34];
  }

  const uint64_t next_last = (last & ~kill[34]) | gen[34];
  bool changed = next_last != live_in[34];
  if (!changed) {
    // A short-circuit scan needs fewer live temporaries than a wide XOR reduction.
    RJ_ARRAY_UNROLL(8)
    for (int i = 0; i < 8; ++i) {
      const auto k = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kill + 4 * i));
      const auto g = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gen + 4 * i));
      const auto next = transfer(values[i], k, g);
      const auto diff = _mm256_xor_si256(
          next, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(live_in + 4 * i)));
      if (!_mm256_testz_si256(diff, diff)) {
        changed = true;
        break;
      }
    }
  }
  if (!changed) {
    const auto next = transfer(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(kill + 32)),
                               _mm_loadu_si128(reinterpret_cast<const __m128i *>(gen + 32)));
    const auto diff =
        _mm_xor_si128(next, _mm_loadu_si128(reinterpret_cast<const __m128i *>(live_in + 32)));
    changed = !_mm_testz_si128(diff, diff);
  }
  bool publish = changed || last != live_out[34];
  if (!publish) {
    RJ_ARRAY_UNROLL(8)
    for (int i = 0; i < 8; ++i) {
      const auto diff = _mm256_xor_si256(
          values[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(live_out + 4 * i)));
      if (!_mm256_testz_si256(diff, diff)) {
        publish = true;
        break;
      }
    }
    const auto diff =
        _mm_xor_si128(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(live_out + 32)));
    publish |= !_mm_testz_si128(diff, diff);
  }
  if (publish) {
    // Recompute cheap transfers while storing, rather than spilling a second set.
    RJ_ARRAY_UNROLL(8)
    for (int i = 0; i < 8; ++i) {
      const auto k = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kill + 4 * i));
      const auto g = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gen + 4 * i));
      const auto next = transfer(values[i], k, g);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(live_out + 4 * i), values[i]);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(live_in + 4 * i), next);
    }
    const auto next = transfer(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(kill + 32)),
                               _mm_loadu_si128(reinterpret_cast<const __m128i *>(gen + 32)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(live_out + 32), tail);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(live_in + 32), next);
    live_out[34] = last;
    live_in[34] = next_last;
  }
  return changed;
}
