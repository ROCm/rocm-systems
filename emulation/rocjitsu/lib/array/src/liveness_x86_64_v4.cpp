// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 whole-block update for 35 naturally aligned words, without padding.
#include "backends.h"
#include "compiler.h"
#include <immintrin.h>

namespace rocjitsu::array::x86_64_v4 {
// Return (value & ~kill) | gen without reading or publishing storage.
static inline __m128i transfer(__m128i value, __m128i kill, __m128i gen) {
  return _mm_ternarylogic_epi64(value, kill, gen, 0xba);
}
// Return (value & ~kill) | gen without reading or publishing storage.
static inline __m512i transfer(__m512i value, __m512i kill, __m512i gen) {
  return _mm512_ternarylogic_epi64(value, kill, gen, 0xba);
}
} // namespace rocjitsu::array::x86_64_v4

using rocjitsu::array::x86_64_v4::transfer;
#include <stdint.h>

// Union every source before publishing; report only changes to the input set.
bool rj_array_update_liveness_x86_64_v4(uint64_t *live_in, uint64_t *live_out, const uint64_t *kill,
                                        const uint64_t *gen, const uint64_t *const *sources,
                                        int count) {
  __m512i out[4];
  __m128i tail;
  uint64_t last;
  if (count != 0) {
    RJ_ARRAY_UNROLL(4)
    for (int i = 0; i < 4; ++i) {
      out[i] = _mm512_loadu_si512(sources[0] + 8 * i);
    }
    tail = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sources[0] + 32));
    last = sources[0][34];
  } else {
    RJ_ARRAY_UNROLL(4)
    for (int i = 0; i < 4; ++i) {
      out[i] = _mm512_setzero_si512();
    }
    tail = _mm_setzero_si128();
    last = 0;
  }
  for (int s = 1; s < count; ++s) {
    RJ_ARRAY_UNROLL(4)
    for (int i = 0; i < 4; ++i) {
      out[i] = _mm512_or_si512(out[i], _mm512_loadu_si512(sources[s] + 8 * i));
    }
    tail = _mm_or_si128(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(sources[s] + 32)));
    last |= sources[s][34];
  }
  __m512i next[4], differences[4];
  RJ_ARRAY_UNROLL(4)
  for (int i = 0; i < 4; ++i) {
    next[i] = transfer(out[i], _mm512_loadu_si512(kill + 8 * i), _mm512_loadu_si512(gen + 8 * i));
    differences[i] = _mm512_xor_si512(next[i], _mm512_loadu_si512(live_in + 8 * i));
  }
  const auto next_tail =
      transfer(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(kill + 32)),
               _mm_loadu_si128(reinterpret_cast<const __m128i *>(gen + 32)));
  const auto tail_diff =
      _mm_xor_si128(next_tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(live_in + 32)));
  const uint64_t next_last = (last & ~kill[34]) | gen[34];
  const auto diff = _mm512_or_si512(_mm512_or_si512(differences[0], differences[1]),
                                    _mm512_or_si512(differences[2], differences[3]));
  const bool changed = next_last != live_in[34] || _mm512_test_epi64_mask(diff, diff) != 0 ||
                       !_mm_testz_si128(tail_diff, tail_diff);
  bool publish = changed || last != live_out[34];
  if (!publish) {
    RJ_ARRAY_UNROLL(4)
    for (int i = 0; i < 4; ++i) {
      differences[i] = _mm512_xor_si512(out[i], _mm512_loadu_si512(live_out + 8 * i));
    }
    const auto d = _mm512_or_si512(_mm512_or_si512(differences[0], differences[1]),
                                   _mm512_or_si512(differences[2], differences[3]));
    const auto t =
        _mm_xor_si128(tail, _mm_loadu_si128(reinterpret_cast<const __m128i *>(live_out + 32)));
    publish = _mm512_test_epi64_mask(d, d) != 0 || !_mm_testz_si128(t, t);
  }
  if (publish) {
    RJ_ARRAY_UNROLL(4)
    for (int i = 0; i < 4; ++i) {
      _mm512_storeu_si512(live_out + 8 * i, out[i]);
      _mm512_storeu_si512(live_in + 8 * i, next[i]);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i *>(live_out + 32), tail);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(live_in + 32), next_tail);
    live_out[34] = last;
    live_in[34] = next_last;
  }
  return changed;
}
