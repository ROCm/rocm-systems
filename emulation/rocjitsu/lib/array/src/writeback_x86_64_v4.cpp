// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Lane-major writeback compiled only for x86-64-v4 (AVX-512F/BW/DQ/VL + BMI2).
#include "backends.h"
#include "compiler.h"
#include "rj_array/rj_array.h"
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace rocjitsu::array::x86_64_v4 {
#include "trailing.h"
#include "writeback_scalar.h"

template <uint32_t R> constexpr __mmask16 b96_mask_c() {
  uint32_t mask = 0;
  for (uint32_t l = 0; l < 16; ++l) {
    if (3 * l + R >= 32) {
      mask |= 1U << l;
    }
  }
  return static_cast<__mmask16>(mask);
}

template <uint32_t R>
[[gnu::always_inline]] inline __m512i b96_column(__m512i a, __m512i b, __m512i c) {
  constexpr auto ab_idx = [](uint32_t l) constexpr -> int {
    const uint32_t d = 3 * l + R;
    return d < 32 ? static_cast<int>(d) : 0;
  };
  constexpr auto c_idx = [](uint32_t l) constexpr -> int {
    const uint32_t d = 3 * l + R;
    return d >= 32 ? static_cast<int>(d - 32) : 0;
  };
  const __m512i idx_ab = _mm512_setr_epi32(
      ab_idx(0), ab_idx(1), ab_idx(2), ab_idx(3), ab_idx(4), ab_idx(5), ab_idx(6), ab_idx(7),
      ab_idx(8), ab_idx(9), ab_idx(10), ab_idx(11), ab_idx(12), ab_idx(13), ab_idx(14), ab_idx(15));
  const __m512i idx_c = _mm512_setr_epi32(
      c_idx(0), c_idx(1), c_idx(2), c_idx(3), c_idx(4), c_idx(5), c_idx(6), c_idx(7), c_idx(8),
      c_idx(9), c_idx(10), c_idx(11), c_idx(12), c_idx(13), c_idx(14), c_idx(15));
  const __m512i ab = _mm512_permutex2var_epi32(a, idx_ab, b);
  return _mm512_mask_permutexvar_epi32(ab, b96_mask_c<R>(), idx_c, c);
}

template <bool Masked>
[[gnu::always_inline]] inline void store512(uint32_t *dst, __mmask16 k, __m512i v) {
  if constexpr (Masked) {
    _mm512_mask_storeu_epi32(dst, k, v);
  } else {
    _mm512_storeu_si512(dst, v);
  }
}

template <uint32_t Format, bool ZeroOtherHalf, bool Masked>
[[gnu::always_inline]] inline void store_16(uint32_t *const *dst, const uint8_t *src, int offset,
                                            __mmask16 k) {
  if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B32) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 4;
    const __m512i v = Masked ? _mm512_maskz_loadu_epi32(k, s) : _mm512_loadu_si512(s);
    store512<Masked>(dst[0] + offset, k, v);
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B64) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 8;
    const __m512i a =
        Masked ? _mm512_maskz_loadu_epi64(static_cast<__mmask8>(k), s) : _mm512_loadu_si512(s);
    const __m512i b = Masked ? _mm512_maskz_loadu_epi64(static_cast<__mmask8>(k >> 8), s + 64)
                             : _mm512_loadu_si512(s + 64);
    const __m512i even =
        _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd =
        _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    store512<Masked>(dst[0] + offset, k, _mm512_permutex2var_epi32(a, even, b));
    store512<Masked>(dst[1] + offset, k, _mm512_permutex2var_epi32(a, odd, b));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B96) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 12;
    __m512i a, b, c;
    if constexpr (Masked) {
      // Expand each active lane bit l into 3 consecutive dword bits 3*l..3*l+2.
      const uint64_t dmask = _pdep_u64(static_cast<uint64_t>(k), 0x0000249249249249ULL) * 7ULL;
      a = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask), s);
      b = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask >> 16), s + 64);
      c = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask >> 32), s + 128);
    } else {
      a = _mm512_loadu_si512(s);
      b = _mm512_loadu_si512(s + 64);
      c = _mm512_loadu_si512(s + 128);
    }
    store512<Masked>(dst[0] + offset, k, b96_column<0>(a, b, c));
    store512<Masked>(dst[1] + offset, k, b96_column<1>(a, b, c));
    store512<Masked>(dst[2] + offset, k, b96_column<2>(a, b, c));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B128) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 16;
    __m512i x0, x1, x2, x3;
    if constexpr (Masked) {
      // Expand each active lane bit l into 4 consecutive dword bits 4*l..4*l+3.
      const uint64_t dmask = _pdep_u64(static_cast<uint64_t>(k), 0x1111111111111111ULL) * 15ULL;
      x0 = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask), s);
      x1 = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask >> 16), s + 64);
      x2 = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask >> 32), s + 128);
      x3 = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(dmask >> 48), s + 192);
    } else {
      x0 = _mm512_loadu_si512(s);
      x1 = _mm512_loadu_si512(s + 64);
      x2 = _mm512_loadu_si512(s + 128);
      x3 = _mm512_loadu_si512(s + 192);
    }
    const __m512i t0 = _mm512_unpacklo_epi32(x0, x1);
    const __m512i t1 = _mm512_unpacklo_epi32(x2, x3);
    const __m512i t2 = _mm512_unpackhi_epi32(x0, x1);
    const __m512i t3 = _mm512_unpackhi_epi32(x2, x3);
    const __m512i u0 = _mm512_unpacklo_epi64(t0, t1);
    const __m512i u1 = _mm512_unpackhi_epi64(t0, t1);
    const __m512i u2 = _mm512_unpacklo_epi64(t2, t3);
    const __m512i u3 = _mm512_unpackhi_epi64(t2, t3);
    const __m512i idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    store512<Masked>(dst[0] + offset, k, _mm512_permutexvar_epi32(idx, u0));
    store512<Masked>(dst[1] + offset, k, _mm512_permutexvar_epi32(idx, u1));
    store512<Masked>(dst[2] + offset, k, _mm512_permutexvar_epi32(idx, u2));
    store512<Masked>(dst[3] + offset, k, _mm512_permutexvar_epi32(idx, u3));
  } else {
    constexpr bool kIs8 =
        Format == RJ_INTERNAL_ARRAY_WB_U8 || Format == RJ_INTERNAL_ARRAY_WB_I8 ||
        Format == RJ_INTERNAL_ARRAY_WB_D16_LO_U8 || Format == RJ_INTERNAL_ARRAY_WB_D16_LO_I8 ||
        Format == RJ_INTERNAL_ARRAY_WB_D16_HI_U8 || Format == RJ_INTERNAL_ARRAY_WB_D16_HI_I8;
    constexpr bool kSign =
        Format == RJ_INTERNAL_ARRAY_WB_I8 || Format == RJ_INTERNAL_ARRAY_WB_I16 ||
        Format == RJ_INTERNAL_ARRAY_WB_D16_LO_I8 || Format == RJ_INTERNAL_ARRAY_WB_D16_HI_I8;
    constexpr bool kD16Lo = Format == RJ_INTERNAL_ARRAY_WB_D16_LO_U8 ||
                            Format == RJ_INTERNAL_ARRAY_WB_D16_LO_I8 ||
                            Format == RJ_INTERNAL_ARRAY_WB_D16_LO_B16;
    constexpr bool kD16Hi = Format == RJ_INTERNAL_ARRAY_WB_D16_HI_U8 ||
                            Format == RJ_INTERNAL_ARRAY_WB_D16_HI_I8 ||
                            Format == RJ_INTERNAL_ARRAY_WB_D16_HI_B16;
    __m512i h;
    if constexpr (kIs8) {
      const __m128i x = Masked ? _mm_maskz_loadu_epi8(k, src + offset)
                               : _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + offset));
      h = kSign ? _mm512_cvtepi8_epi32(x) : _mm512_cvtepu8_epi32(x);
    } else {
      const uint8_t *s = src + static_cast<size_t>(offset) * 2;
      const __m256i x = Masked ? _mm256_maskz_loadu_epi16(k, s)
                               : _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
      h = kSign ? _mm512_cvtepi16_epi32(x) : _mm512_cvtepu16_epi32(x);
    }
    if constexpr (kD16Hi) {
      const __m512i hi = _mm512_slli_epi32(h, 16);
      if constexpr (ZeroOtherHalf) {
        h = hi;
      } else {
        const __m512i old = Masked ? _mm512_maskz_loadu_epi32(k, dst[0] + offset)
                                   : _mm512_loadu_si512(dst[0] + offset);
        // 0xD8 = (old & ~mask) | (hi & mask) selects hi in [31:16] and old in [15:0].
        h = _mm512_ternarylogic_epi32(old, hi, _mm512_set1_epi32(static_cast<int>(0xFFFF0000U)),
                                      0xD8);
      }
    } else if constexpr (kD16Lo) {
      if constexpr (ZeroOtherHalf) {
        h = _mm512_and_si512(h, _mm512_set1_epi32(0x0000FFFF));
      } else {
        const __m512i old = Masked ? _mm512_maskz_loadu_epi32(k, dst[0] + offset)
                                   : _mm512_loadu_si512(dst[0] + offset);
        h = _mm512_ternarylogic_epi32(old, h, _mm512_set1_epi32(0x0000FFFF), 0xD8);
      }
    }
    store512<Masked>(dst[0] + offset, k, h);
  }
}

template <uint32_t Format, bool ZeroOtherHalf>
[[gnu::always_inline]] inline void run_format(uint32_t *const *dst, const uint8_t *src, int count,
                                              uint64_t mask) {
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  if (mask == full) {
    if (count == 32) {
      store_16<Format, ZeroOtherHalf, false>(dst, src, 0, 0xFFFFU);
      store_16<Format, ZeroOtherHalf, false>(dst, src, 16, 0xFFFFU);
      return;
    }
    if (count == 64) {
      RJ_ARRAY_UNROLL(4)
      for (int i = 0; i < 64; i += 16) {
        store_16<Format, ZeroOtherHalf, false>(dst, src, i, 0xFFFFU);
      }
      return;
    }
    int i = 0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; i <= count - 16; i += 16) {
      store_16<Format, ZeroOtherHalf, false>(dst, src, i, 0xFFFFU);
    }
    if (i < count) {
      const __mmask16 tail = static_cast<__mmask16>((1U << (count - i)) - 1U);
      store_16<Format, ZeroOtherHalf, true>(dst, src, i, tail);
    }
    return;
  }
  if (__builtin_popcountll(mask) <= 2) {
    store_active_lanes<Format, ZeroOtherHalf>(dst, src, mask);
    return;
  }
  for (int i = 0; i < count; i += 16, mask >>= 16) {
    const __mmask16 k = static_cast<__mmask16>(mask);
    if (!k) {
      continue;
    }
    if (k == 0xFFFFU) {
      store_16<Format, ZeroOtherHalf, false>(dst, src, i, 0xFFFFU);
    } else {
      store_16<Format, ZeroOtherHalf, true>(dst, src, i, k);
    }
  }
}

} // namespace rocjitsu::array::x86_64_v4

void rj_array_writeback_lanes_x86_64_v4(uint32_t format, uint32_t *const *destinations,
                                        const uint8_t *source, int count, uint64_t element_mask,
                                        uint32_t flags) {
  using namespace rocjitsu::array::x86_64_v4;
  const bool zero_other = (flags & RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF) != 0;
  switch (format) {
  case RJ_INTERNAL_ARRAY_WB_B32:
    return run_format<RJ_INTERNAL_ARRAY_WB_B32, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_B64:
    return run_format<RJ_INTERNAL_ARRAY_WB_B64, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_B96:
    return run_format<RJ_INTERNAL_ARRAY_WB_B96, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_B128:
    return run_format<RJ_INTERNAL_ARRAY_WB_B128, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_U8:
    return run_format<RJ_INTERNAL_ARRAY_WB_U8, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_I8:
    return run_format<RJ_INTERNAL_ARRAY_WB_I8, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_U16:
    return run_format<RJ_INTERNAL_ARRAY_WB_U16, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_I16:
    return run_format<RJ_INTERNAL_ARRAY_WB_I16, false>(destinations, source, count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_LO_U8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_U8, false>(destinations, source, count,
                                                                   element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_U8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_LO_I8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_I8, true>(destinations, source,
                                                                         count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_I8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_LO_B16:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_U16, false>(destinations, source, count,
                                                                    element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_LO_B16, false>(destinations, source,
                                                                           count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_HI_U8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_U8, true>(destinations, source,
                                                                         count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_U8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_HI_I8:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_I8, true>(destinations, source,
                                                                         count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_I8, false>(destinations, source,
                                                                          count, element_mask);
  case RJ_INTERNAL_ARRAY_WB_D16_HI_B16:
    return zero_other ? run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_B16, true>(destinations, source,
                                                                          count, element_mask)
                      : run_format<RJ_INTERNAL_ARRAY_WB_D16_HI_B16, false>(destinations, source,
                                                                           count, element_mask);
  default:
    return;
  }
}
