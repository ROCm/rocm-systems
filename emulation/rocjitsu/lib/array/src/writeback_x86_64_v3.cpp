// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Lane-major writeback compiled only for x86-64-v3 (AVX2 + BMI1/BMI2).
#include "backends.h"
#include "compiler.h"
#include "rj_array/rj_array.h"
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace rocjitsu::array::x86_64_v3 {
#include "trailing.h"
#include "writeback_scalar.h"

[[gnu::always_inline]] inline __m256i load256(const void *p) {
  return _mm256_loadu_si256(static_cast<const __m256i *>(p));
}

[[gnu::always_inline]] inline void store256(void *p, __m256i v) {
  _mm256_storeu_si256(static_cast<__m256i *>(p), v);
}

template <uint32_t R> constexpr int b96_row_lanes(uint32_t row) {
  int mask = 0;
  for (uint32_t l = 0; l < 8; ++l) {
    if ((3 * l + R) / 8 == row) {
      mask |= 1 << l;
    }
  }
  return mask;
}

template <uint32_t R>
[[gnu::always_inline]] inline __m256i b96_column(__m256i a, __m256i b, __m256i c) {
  const __m256i column =
      _mm256_setr_epi32(static_cast<int>((3 * 0 + R) % 8), static_cast<int>((3 * 1 + R) % 8),
                        static_cast<int>((3 * 2 + R) % 8), static_cast<int>((3 * 3 + R) % 8),
                        static_cast<int>((3 * 4 + R) % 8), static_cast<int>((3 * 5 + R) % 8),
                        static_cast<int>((3 * 6 + R) % 8), static_cast<int>((3 * 7 + R) % 8));
  const __m256i pa = _mm256_permutevar8x32_epi32(a, column);
  const __m256i pb = _mm256_permutevar8x32_epi32(b, column);
  const __m256i pc = _mm256_permutevar8x32_epi32(c, column);
  constexpr int kMask1 = b96_row_lanes<R>(1);
  constexpr int kMask2 = b96_row_lanes<R>(2);
  return _mm256_blend_epi32(_mm256_blend_epi32(pa, pb, kMask1), pc, kMask2);
}

[[gnu::always_inline]] inline __m256 load_pair128_as_ps(const uint8_t *lo, const uint8_t *hi) {
  const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lo));
  const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(hi));
  return _mm256_castsi256_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1));
}

// Each 128-bit half transposes four independent rows.
[[gnu::always_inline]] inline void store_b128_columns(uint32_t *const *dst, int offset, __m256 x0,
                                                      __m256 x1, __m256 x2, __m256 x3) {
  const __m256 t0 = _mm256_unpacklo_ps(x0, x1);
  const __m256 t1 = _mm256_unpacklo_ps(x2, x3);
  const __m256 t2 = _mm256_unpackhi_ps(x0, x1);
  const __m256 t3 = _mm256_unpackhi_ps(x2, x3);
  store256(dst[0] + offset, _mm256_castps_si256(_mm256_shuffle_ps(t0, t1, 0x44)));
  store256(dst[1] + offset, _mm256_castps_si256(_mm256_shuffle_ps(t0, t1, 0xEE)));
  store256(dst[2] + offset, _mm256_castps_si256(_mm256_shuffle_ps(t2, t3, 0x44)));
  store256(dst[3] + offset, _mm256_castps_si256(_mm256_shuffle_ps(t2, t3, 0xEE)));
}

template <uint32_t Format, bool ZeroOtherHalf>
[[gnu::always_inline]] inline void store_8(uint32_t *const *dst, const uint8_t *src, int offset) {
  if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B32) {
    store256(dst[0] + offset, load256(src + static_cast<size_t>(offset) * 4));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B64) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 8;
    const __m256 a = _mm256_castsi256_ps(load256(s));
    const __m256 b = _mm256_castsi256_ps(load256(s + 32));
    store256(dst[0] + offset,
             _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
    store256(dst[1] + offset,
             _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B96) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 12;
    const __m256i a = load256(s);
    const __m256i b = load256(s + 32);
    const __m256i c = load256(s + 64);
    store256(dst[0] + offset, b96_column<0>(a, b, c));
    store256(dst[1] + offset, b96_column<1>(a, b, c));
    store256(dst[2] + offset, b96_column<2>(a, b, c));
  } else if constexpr (Format == RJ_INTERNAL_ARRAY_WB_B128) {
    const uint8_t *s = src + static_cast<size_t>(offset) * 16;
    const __m256 x0 = load_pair128_as_ps(s + 0, s + 64);
    const __m256 x1 = load_pair128_as_ps(s + 16, s + 80);
    const __m256 x2 = load_pair128_as_ps(s + 32, s + 96);
    const __m256 x3 = load_pair128_as_ps(s + 48, s + 112);
    store_b128_columns(dst, offset, x0, x1, x2, x3);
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
    __m256i h;
    if constexpr (kIs8) {
      const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + offset));
      h = kSign ? _mm256_cvtepi8_epi32(x) : _mm256_cvtepu8_epi32(x);
    } else {
      const __m128i x =
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + static_cast<size_t>(offset) * 2));
      h = kSign ? _mm256_cvtepi16_epi32(x) : _mm256_cvtepu16_epi32(x);
    }
    if constexpr (kD16Hi) {
      const __m256i hi = _mm256_slli_epi32(h, 16);
      if constexpr (ZeroOtherHalf) {
        h = hi;
      } else {
        h = _mm256_blend_epi16(load256(dst[0] + offset), hi, 0xAA);
      }
    } else if constexpr (kD16Lo) {
      if constexpr (ZeroOtherHalf) {
        h = _mm256_blend_epi16(_mm256_setzero_si256(), h, 0x55);
      } else {
        h = _mm256_blend_epi16(load256(dst[0] + offset), h, 0x55);
      }
    }
    store256(dst[0] + offset, h);
  }
}

template <uint32_t Format, bool ZeroOtherHalf>
[[gnu::always_inline]] inline void run_format(uint32_t *const *dst, const uint8_t *src, int count,
                                              uint64_t mask) {
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  if (mask == full) {
    if (count == 32 || count == 64) {
      for (int offset = 0; offset < count; offset += 32) {
        RJ_ARRAY_UNROLL(4)
        for (int j = 0; j < 32; j += 8) {
          store_8<Format, ZeroOtherHalf>(dst, src, offset + j);
        }
      }
      return;
    }
    int i = 0;
    for (; i <= count - 8; i += 8) {
      store_8<Format, ZeroOtherHalf>(dst, src, i);
    }
    for (; i < count; ++i) {
      store_lane<Format, ZeroOtherHalf>(dst, src, i);
    }
    return;
  }
  // Identify bytes where all 8 lanes are active: bit 8*c+7 is 1 iff byte c == 0xFF.
  // Because mask has bits >= count cleared, no partial tail byte can equal 0xFF.
  const uint64_t inv = ~mask;
  uint64_t full_chunks =
      ~((inv | ((inv & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL)) | 0x7F7F7F7F7F7F7F7FULL);
  if (!full_chunks) {
    store_active_lanes<Format, ZeroOtherHalf>(dst, src, mask);
    return;
  }
  uint64_t remaining = mask;
  for (; full_chunks; full_chunks &= full_chunks - 1) {
    const int offset = trailing(full_chunks) & ~7;
    store_8<Format, ZeroOtherHalf>(dst, src, offset);
    remaining &= ~(0xFFULL << offset);
  }
  if (remaining) {
    store_active_lanes<Format, ZeroOtherHalf>(dst, src, remaining);
  }
}

} // namespace rocjitsu::array::x86_64_v3

void rj_array_writeback_lanes_x86_64_v3(uint32_t format, uint32_t *const *destinations,
                                        const uint8_t *source, int count, uint64_t element_mask,
                                        uint32_t flags) {
  using namespace rocjitsu::array::x86_64_v3;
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

void rj_array_gather_b128_x86_64_v3(uint32_t *const *destinations, const uint8_t *source,
                                    const uint64_t *offsets, int count) {
  using namespace rocjitsu::array::x86_64_v3;
  const auto pair = [&](int lane) {
    return load_pair128_as_ps(source + offsets[lane], source + offsets[lane + 4]);
  };
  for (int lane = 0; lane < count; lane += 8) {
    store_b128_columns(destinations, lane, pair(lane), pair(lane + 1), pair(lane + 2),
                       pair(lane + 3));
  }
}
