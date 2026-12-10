// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Private lane-address SIMD loops; every callable belongs to its explicit ISA namespace.
#include "compiler.h"
#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::array::RJ_ARRAY_DOMAIN {
#include "trailing.h"

static inline uint64_t full_mask(int count) {
  return count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
}

#if RJ_ARRAY_BITS == 512

[[gnu::always_inline]] inline void lane_addresses_u32(uint64_t *destination,
                                                      const uint32_t *offsets, int count,
                                                      uint64_t mask, uint64_t bias) {
  const __m512i vbias = _mm512_set1_epi64(static_cast<long long>(bias));
  if (mask == full_mask(count)) {
    const auto compute8 = [&](int i) {
      const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(offsets + i));
      _mm512_storeu_si512(destination + i, _mm512_add_epi64(_mm512_cvtepu32_epi64(lo), vbias));
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(4)
        for (int j = 0; j < 32; j += 8) {
          compute8(offset + j);
        }
      }
      return;
    }
    int i = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; i <= count - 8; i += 8) {
      compute8(i);
    }
    if (i < count) {
      const auto tail = __mmask8((1U << (count - i)) - 1);
      const __m256i lo = _mm256_maskz_loadu_epi32(tail, offsets + i);
      _mm512_mask_storeu_epi64(destination + i, tail,
                               _mm512_add_epi64(_mm512_cvtepu32_epi64(lo), vbias));
    }
    return;
  }
  if (!(mask & (mask - 1))) {
    const int i = trailing(mask);
    destination[i] = bias + offsets[i];
    return;
  }
  // Fault-suppressed opmask loads and stores touch strictly selected elements.
  for (int i = 0; i < count; i += 8, mask >>= 8) {
    const auto active = __mmask8(mask);
    if (!active) {
      continue;
    }
    const __m256i lo = _mm256_maskz_loadu_epi32(active, offsets + i);
    _mm512_mask_storeu_epi64(destination + i, active,
                             _mm512_add_epi64(_mm512_cvtepu32_epi64(lo), vbias));
  }
}

template <bool UnitScale>
[[gnu::always_inline]] inline void
lane_addresses_s32(uint64_t *destination, const uint32_t *offsets, int count, uint64_t mask,
                   uint64_t bias, uint32_t scale) {
  const __m512i vbias = _mm512_set1_epi64(static_cast<long long>(bias));
  const __m512i vscale = _mm512_set1_epi64(static_cast<long long>(scale));
  const auto scale_and_add = [&](__m256i lo) {
    if constexpr (UnitScale) {
      return _mm512_add_epi64(_mm512_cvtepi32_epi64(lo), vbias);
    } else {
      // VPMULDQ multiplies the low signed 32-bit lanes into 64-bit signed products.
      const __m512i offset = _mm512_mul_epi32(_mm512_cvtepu32_epi64(lo), vscale);
      return _mm512_add_epi64(offset, vbias);
    }
  };
  if (mask == full_mask(count)) {
    const auto compute8 = [&](int i) {
      const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(offsets + i));
      _mm512_storeu_si512(destination + i, scale_and_add(lo));
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(4)
        for (int j = 0; j < 32; j += 8) {
          compute8(offset + j);
        }
      }
      return;
    }
    int i = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; i <= count - 8; i += 8) {
      compute8(i);
    }
    if (i < count) {
      const auto tail = __mmask8((1U << (count - i)) - 1);
      const __m256i lo = _mm256_maskz_loadu_epi32(tail, offsets + i);
      _mm512_mask_storeu_epi64(destination + i, tail, scale_and_add(lo));
    }
    return;
  }
  if (!(mask & (mask - 1))) {
    const int i = trailing(mask);
    const int64_t offset =
        static_cast<int64_t>(static_cast<int32_t>(offsets[i])) * static_cast<int64_t>(scale);
    destination[i] = bias + static_cast<uint64_t>(offset);
    return;
  }
  for (int i = 0; i < count; i += 8, mask >>= 8) {
    const auto active = __mmask8(mask);
    if (!active) {
      continue;
    }
    const __m256i lo = _mm256_maskz_loadu_epi32(active, offsets + i);
    _mm512_mask_storeu_epi64(destination + i, active, scale_and_add(lo));
  }
}

[[gnu::always_inline]] inline void lane_addresses_u64(uint64_t *destination, const uint32_t *lo,
                                                      const uint32_t *hi, int count, uint64_t mask,
                                                      uint64_t bias) {
  const __m512i vbias = _mm512_set1_epi64(static_cast<long long>(bias));
  if (mask == full_mask(count)) {
    const __m512i idx_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i idx_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    const auto compute16 = [&](int i) {
      const __m512i l = _mm512_loadu_si512(lo + i);
      const __m512i h = _mm512_loadu_si512(hi + i);
      const __m512i even = _mm512_unpacklo_epi32(l, h);
      const __m512i odd = _mm512_unpackhi_epi32(l, h);
      const __m512i first = _mm512_permutex2var_epi64(even, idx_lo, odd);
      const __m512i second = _mm512_permutex2var_epi64(even, idx_hi, odd);
      _mm512_storeu_si512(destination + i, _mm512_add_epi64(first, vbias));
      _mm512_storeu_si512(destination + i + 8, _mm512_add_epi64(second, vbias));
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        compute16(offset);
        compute16(offset + 16);
      }
      return;
    }
    int i = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; i <= count - 16; i += 16) {
      compute16(i);
    }
    if (i < count) {
      const __m512i idx8 =
          _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
      for (; i < count; i += 8) {
        const auto tail = count - i >= 8 ? __mmask8{0xFF} : __mmask8((1U << (count - i)) - 1);
        const __m256i l = _mm256_maskz_loadu_epi32(tail, lo + i);
        const __m256i h = _mm256_maskz_loadu_epi32(tail, hi + i);
        const __m512i pair =
            _mm512_permutex2var_epi32(_mm512_castsi256_si512(l), idx8, _mm512_castsi256_si512(h));
        _mm512_mask_storeu_epi64(destination + i, tail, _mm512_add_epi64(pair, vbias));
      }
    }
    return;
  }
  if (!(mask & (mask - 1))) {
    const int i = trailing(mask);
    destination[i] = bias + ((uint64_t{hi[i]} << 32) | lo[i]);
    return;
  }
  // Interleave 8x u32 lo (indices 0..7) and 8x u32 hi (indices 16..23) into 8x u64.
  const __m512i idx8 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
  for (int i = 0; i < count; i += 8, mask >>= 8) {
    const auto active = __mmask8(mask);
    if (!active) {
      continue;
    }
    const __m256i l = _mm256_maskz_loadu_epi32(active, lo + i);
    const __m256i h = _mm256_maskz_loadu_epi32(active, hi + i);
    const __m512i pair =
        _mm512_permutex2var_epi32(_mm512_castsi256_si512(l), idx8, _mm512_castsi256_si512(h));
    _mm512_mask_storeu_epi64(destination + i, active, _mm512_add_epi64(pair, vbias));
  }
}

template <bool KeepAll>
[[gnu::always_inline]] inline uint64_t lanes_in_window_u64(const uint64_t *addresses, int count,
                                                           uint64_t mask, uint64_t keep,
                                                           uint64_t base) {
  const __m512i vkeep = _mm512_set1_epi64(static_cast<long long>(keep));
  const __m512i vbase = _mm512_set1_epi64(static_cast<long long>(base));
  const __m512i zero = _mm512_setzero_si512();
  uint64_t hits = 0;
  if (mask == full_mask(count)) {
    const auto check8 = [&](int i) {
      const __m512i addr = _mm512_loadu_si512(addresses + i);
      const __m512i masked = KeepAll ? addr : _mm512_and_si512(addr, vkeep);
      const __m512i offset = _mm512_sub_epi64(masked, vbase);
      const __mmask8 inside = _mm512_cmpeq_epi64_mask(_mm512_srli_epi64(offset, 32), zero);
      hits |= static_cast<uint64_t>(inside) << i;
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(4)
        for (int j = 0; j < 32; j += 8) {
          check8(offset + j);
        }
      }
      return hits;
    }
    int i = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; i <= count - 8; i += 8) {
      check8(i);
    }
    if (i < count) {
      const auto tail = __mmask8((1U << (count - i)) - 1);
      const __m512i addr = _mm512_maskz_loadu_epi64(tail, addresses + i);
      const __m512i masked = KeepAll ? addr : _mm512_and_si512(addr, vkeep);
      const __m512i offset = _mm512_sub_epi64(masked, vbase);
      const __mmask8 inside =
          _mm512_mask_cmpeq_epi64_mask(tail, _mm512_srli_epi64(offset, 32), zero);
      hits |= static_cast<uint64_t>(inside) << i;
    }
    return hits;
  }
  if (!(mask & (mask - 1))) {
    const int i = trailing(mask);
    const uint64_t addr = KeepAll ? addresses[i] : (addresses[i] & keep);
    return static_cast<uint64_t>(((addr - base) >> 32) == 0) << i;
  }
  for (int i = 0; i < count; i += 8, mask >>= 8) {
    const auto active = __mmask8(mask);
    if (!active) {
      continue;
    }
    const __m512i addr = _mm512_maskz_loadu_epi64(active, addresses + i);
    const __m512i masked = KeepAll ? addr : _mm512_and_si512(addr, vkeep);
    const __m512i offset = _mm512_sub_epi64(masked, vbase);
    const __mmask8 inside =
        _mm512_mask_cmpeq_epi64_mask(active, _mm512_srli_epi64(offset, 32), zero);
    hits |= static_cast<uint64_t>(inside) << i;
  }
  return hits;
}

#else // RJ_ARRAY_BITS == 256

// Two independent bit scans overlap address formation across sparse active lanes.
template <typename Fn> [[gnu::always_inline]] inline void for_each_selected(uint64_t mask, Fn fn) {
  while (mask) {
    const uint64_t next = mask & (mask - 1);
    fn(trailing(mask));
    if (!next) {
      break;
    }
    fn(trailing(next));
    mask = next & (next - 1);
  }
}

[[gnu::always_inline]] inline void lane_addresses_u32(uint64_t *destination,
                                                      const uint32_t *offsets, int count,
                                                      uint64_t mask, uint64_t bias) {
  if (mask == full_mask(count)) {
    const __m256i vbias = _mm256_set1_epi64x(static_cast<long long>(bias));
    const auto compute4 = [&](int i) {
      const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(offsets + i));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(destination + i),
                          _mm256_add_epi64(_mm256_cvtepu32_epi64(lo), vbias));
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(8)
        for (int j = 0; j < 32; j += 4) {
          compute4(offset + j);
        }
      }
      return;
    }
    int i = 0;
    for (; i <= count - 4; i += 4) {
      compute4(i);
    }
    for (; i < count; ++i) {
      destination[i] = bias + offsets[i];
    }
    return;
  }
  for_each_selected(mask, [&](int i) { destination[i] = bias + offsets[i]; });
}

template <bool UnitScale>
[[gnu::always_inline]] inline void
lane_addresses_s32(uint64_t *destination, const uint32_t *offsets, int count, uint64_t mask,
                   uint64_t bias, uint32_t scale) {
  const int64_t factor = static_cast<int64_t>(scale);
  if (mask == full_mask(count)) {
    const __m256i vbias = _mm256_set1_epi64x(static_cast<long long>(bias));
    const __m256i vscale = _mm256_set1_epi64x(factor);
    const auto compute4 = [&](int i) {
      const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(offsets + i));
      __m256i sum;
      if constexpr (UnitScale) {
        sum = _mm256_add_epi64(_mm256_cvtepi32_epi64(lo), vbias);
      } else {
        // VPMULDQ multiplies the low signed 32-bit lanes into 64-bit signed products.
        const __m256i offset = _mm256_mul_epi32(_mm256_cvtepu32_epi64(lo), vscale);
        sum = _mm256_add_epi64(offset, vbias);
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(destination + i), sum);
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(8)
        for (int j = 0; j < 32; j += 4) {
          compute4(offset + j);
        }
      }
      return;
    }
    int i = 0;
    for (; i <= count - 4; i += 4) {
      compute4(i);
    }
    for (; i < count; ++i) {
      const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(offsets[i])) * factor;
      destination[i] = bias + static_cast<uint64_t>(offset);
    }
    return;
  }
  for_each_selected(mask, [&](int i) {
    const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(offsets[i])) * factor;
    destination[i] = bias + static_cast<uint64_t>(offset);
  });
}

[[gnu::always_inline]] inline void lane_addresses_u64(uint64_t *destination, const uint32_t *lo,
                                                      const uint32_t *hi, int count, uint64_t mask,
                                                      uint64_t bias) {
  if (mask == full_mask(count)) {
    const __m256i vbias = _mm256_set1_epi64x(static_cast<long long>(bias));
    const auto compute8 = [&](int i) {
      const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lo + i));
      const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(hi + i));
      // Interleaving within 128-bit halves pairs lanes {0,1,4,5} and {2,3,6,7};
      // cross-half permutes restore ascending lane order.
      const __m256i even = _mm256_unpacklo_epi32(l, h);
      const __m256i odd = _mm256_unpackhi_epi32(l, h);
      const __m256i first = _mm256_permute2x128_si256(even, odd, 0x20);
      const __m256i second = _mm256_permute2x128_si256(even, odd, 0x31);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(destination + i),
                          _mm256_add_epi64(first, vbias));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(destination + i + 4),
                          _mm256_add_epi64(second, vbias));
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(4)
        for (int j = 0; j < 32; j += 8) {
          compute8(offset + j);
        }
      }
      return;
    }
    int i = 0;
    for (; i <= count - 8; i += 8) {
      compute8(i);
    }
    for (; i < count; ++i) {
      destination[i] = bias + ((uint64_t{hi[i]} << 32) | lo[i]);
    }
    return;
  }
  for_each_selected(mask,
                    [&](int i) { destination[i] = bias + ((uint64_t{hi[i]} << 32) | lo[i]); });
}

template <bool KeepAll>
[[gnu::always_inline]] inline uint64_t lanes_in_window_u64(const uint64_t *addresses, int count,
                                                           uint64_t mask, uint64_t keep,
                                                           uint64_t base) {
  uint64_t hits = 0;
  if (mask == full_mask(count)) {
    const __m256i vkeep = _mm256_set1_epi64x(static_cast<long long>(keep));
    const __m256i vbase = _mm256_set1_epi64x(static_cast<long long>(base));
    const __m256i zero = _mm256_setzero_si256();
    const auto check4 = [&](int i) {
      const __m256i addr = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(addresses + i));
      const __m256i masked = KeepAll ? addr : _mm256_and_si256(addr, vkeep);
      const __m256i offset = _mm256_sub_epi64(masked, vbase);
      const __m256i inside = _mm256_cmpeq_epi64(_mm256_srli_epi64(offset, 32), zero);
      hits |= static_cast<uint64_t>(_mm256_movemask_pd(_mm256_castsi256_pd(inside))) << i;
    };
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(8)
        for (int j = 0; j < 32; j += 4) {
          check4(offset + j);
        }
      }
      return hits;
    }
    int i = 0;
    for (; i <= count - 4; i += 4) {
      check4(i);
    }
    for (; i < count; ++i) {
      const uint64_t addr = KeepAll ? addresses[i] : (addresses[i] & keep);
      hits |= static_cast<uint64_t>(((addr - base) >> 32) == 0) << i;
    }
    return hits;
  }
  for (; mask; mask &= mask - 1) {
    const int i = trailing(mask);
    const uint64_t addr = KeepAll ? addresses[i] : (addresses[i] & keep);
    hits |= static_cast<uint64_t>(((addr - base) >> 32) == 0) << i;
  }
  return hits;
}

#endif

} // namespace rocjitsu::array::RJ_ARRAY_DOMAIN
