// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Private transport loops; every callable belongs to its explicit ISA namespace.
#include "compiler.h"
#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::array::RJ_ARRAY_DOMAIN {
#if RJ_ARRAY_BITS == 512
// Copy full vectors and a fault-suppressed tail, without padding. Merge preserves
// destination bits outside the mask; filtering alone clears those bits.
template <bool Filter, bool Merge = false>
[[gnu::always_inline]] inline void copy(uint32_t *d, const uint32_t *s, int count, uint32_t bits) {
  const auto mask = _mm512_set1_epi32(bits);
  int i = 0;
  // Wave copies need only two or four iterations; Clang's generic unroll adds setup.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
  for (; i <= count - 16; i += 16) {
    auto value = _mm512_loadu_si512(s + i);
    if constexpr (Filter) {
      if constexpr (Merge) {
        const auto old = _mm512_loadu_si512(d + i);
        value = _mm512_or_si512(_mm512_andnot_si512(mask, old), _mm512_and_si512(value, mask));
      } else {
        value = _mm512_and_si512(value, mask);
      }
    }
    _mm512_storeu_si512(d + i, value);
  }
  if (i < count) {
    const auto tail = __mmask16((1U << (count - i)) - 1);
    auto value = _mm512_maskz_loadu_epi32(tail, s + i);
    if constexpr (Filter) {
      if constexpr (Merge) {
        const auto old = _mm512_maskz_loadu_epi32(tail, d + i);
        value = _mm512_or_si512(_mm512_andnot_si512(mask, old), _mm512_and_si512(value, mask));
      } else {
        value = _mm512_and_si512(value, mask);
      }
    }
    _mm512_mask_storeu_epi32(d + i, tail, value);
  }
}

// Mask both reads and writes so inactive destination elements stay untouched.
template <bool Merge>
[[gnu::always_inline]] inline void publish(uint32_t *d, const uint32_t *s, int count, uint64_t mask,
                                           uint32_t bits) {
  const auto selected_bits = _mm512_set1_epi32(bits);
  for (int i = 0; i < count; i += 16, mask >>= 16) {
    const auto active = __mmask16(mask);
    auto value = _mm512_maskz_loadu_epi32(active, s + i);
    if constexpr (Merge) {
      const auto old = _mm512_maskz_loadu_epi32(active, d + i);
      value = _mm512_or_si512(_mm512_andnot_si512(selected_bits, old),
                              _mm512_and_si512(selected_bits, value));
    }
    _mm512_mask_storeu_epi32(d + i, active, value);
  }
}
#else
#include "trailing.h"

// Copy complete vectors and a scalar tail, allowing exact aliasing. Merge preserves
// destination bits outside the mask; filtering alone clears those bits.
template <bool Filter, bool Merge = false>
[[gnu::always_inline]] inline void copy(uint32_t *d, const uint32_t *s, int count, uint32_t bits) {
  const auto mask = _mm256_set1_epi32(bits);
  const auto copy_vector = [&](int i) {
    auto value = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + i));
    if constexpr (Filter) {
      if constexpr (Merge) {
        const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + i));
        value = _mm256_or_si256(_mm256_andnot_si256(mask, old), _mm256_and_si256(value, mask));
      } else {
        value = _mm256_and_si256(value, mask);
      }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + i), value);
  };
  // One or two complete wave halves have no scalar tail.
  if (count == 32 || count == 64) {
    for (int offset = 0; offset < count; offset += 32) {
      RJ_ARRAY_UNROLL(4)
      for (int j = 0; j < 32; j += 8) {
        copy_vector(offset + j);
      }
    }
    return;
  }
  int i = 0;
  for (; i <= count - 8; i += 8) {
    copy_vector(i);
  }
  for (; i < count; ++i) {
    d[i] = Merge ? (d[i] & ~bits) | (s[i] & bits) : Filter ? s[i] & bits : s[i];
  }
}

// AVX2 selected scalar stores avoid the costly hardware masked-store path on Zen4.
template <bool Merge>
[[gnu::always_inline]] inline void publish(uint32_t *d, const uint32_t *s, int, uint64_t mask,
                                           uint32_t bits) {
  // Two independent bit scans let the second address form during the first store.
  const auto copy_lane = [&](uint64_t lanes) {
    const auto i = trailing(lanes);
    if constexpr (Merge) {
      d[i] = (d[i] & ~bits) | (s[i] & bits);
    } else {
      d[i] = s[i];
    }
  };
  while (mask) {
    const auto next = mask & (mask - 1);
    copy_lane(mask);
    if (!next) {
      break;
    }
    copy_lane(next);
    mask = next & (next - 1);
  }
}
#endif
// All selected lanes can use contiguous loads. A partial lane mask requires
// fault-suppressed or individual accesses even when all bits are selected.
inline void copy_selected(uint32_t *d, const uint32_t *s, int count, uint64_t mask, uint32_t bits) {
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  if (mask == full) {
    if (bits == UINT32_MAX) {
      return copy<false>(d, s, count, bits);
    }
    return copy<true, true>(d, s, count, bits);
  }
  if (bits == UINT32_MAX) {
    return publish<false>(d, s, count, mask, bits);
  }
  return publish<true>(d, s, count, mask, bits);
}
} // namespace rocjitsu::array::RJ_ARRAY_DOMAIN
