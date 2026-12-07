// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 wider-arithmetic mixed FMA and narrowing into selected FP16 result halves.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/isa.h"
#include "fp/scalar_repair.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Round four finite FP64 values to FP16 encodings in four 32-bit elements.
inline __m128i mixed_half_narrow4(__m256d value, bool saturate, unsigned rounding = 0) {
  // Guest controls affect integer
  // rounding only, leaving host FP controls unchanged.
  auto bits = _mm256_castpd_si256(value);
  auto exponent = _mm256_and_si256(_mm256_srli_epi64(bits, 52), _mm256_set1_epi64x(2047));
  auto significand = _mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi64x(0x000fffffffffffff)),
                                     _mm256_set1_epi64x(INT64_C(1) << 52));
  auto normal = _mm256_cmpgt_epi64(exponent, _mm256_set1_epi64x(1008));
  auto not_tiny = _mm256_cmpgt_epi64(exponent, _mm256_set1_epi64x(997));
  auto shift = _mm256_blendv_epi8(_mm256_sub_epi64(_mm256_set1_epi64x(1051), exponent),
                                  _mm256_set1_epi64x(42), normal);
  shift = _mm256_blendv_epi8(_mm256_set1_epi64x(53), shift, not_tiny);
  auto rounded = _mm256_srlv_epi64(significand, shift);
  rounded = _mm256_add_epi64(
      rounded,
      _mm256_and_si256(
          normal, _mm256_slli_epi64(_mm256_sub_epi64(exponent, _mm256_set1_epi64x(1009)), 10)));
  const auto zero = _mm256_setzero_si256();
  const auto ones = _mm256_set1_epi64x(-1);
  const auto negative = _mm256_cmpgt_epi64(zero, bits);
  const auto away = rounding == 1   ? _mm256_andnot_si256(negative, ones)
                    : rounding == 2 ? negative
                                    : zero;
  if (rounding == 0) {
    auto unit = _mm256_sllv_epi64(_mm256_set1_epi64x(1), shift);
    auto remainder = _mm256_and_si256(significand, _mm256_sub_epi64(unit, _mm256_set1_epi64x(1)));

    auto halfway = _mm256_srli_epi64(unit, 1);
    auto increment = _mm256_or_si256(
        _mm256_cmpgt_epi64(remainder, halfway),
        _mm256_and_si256(_mm256_cmpeq_epi64(remainder, halfway),
                         _mm256_sub_epi64(_mm256_setzero_si256(),
                                          _mm256_and_si256(rounded, _mm256_set1_epi64x(1)))));
    rounded = _mm256_sub_epi64(rounded, _mm256_and_si256(increment, not_tiny));
  } else if (rounding != 3) {
    const auto unit = _mm256_sllv_epi64(_mm256_set1_epi64x(1), shift);
    const auto remainder =
        _mm256_and_si256(significand, _mm256_sub_epi64(unit, _mm256_set1_epi64x(1)));
    const auto nonzero =
        _mm256_cmpgt_epi64(_mm256_and_si256(bits, _mm256_set1_epi64x(INT64_MAX)), zero);
    const auto increment =
        _mm256_and_si256(away, _mm256_andnot_si256(_mm256_cmpeq_epi64(remainder, zero), nonzero));
    rounded = _mm256_sub_epi64(rounded, increment);
  }
  auto overflow = _mm256_or_si256(_mm256_cmpgt_epi64(exponent, _mm256_set1_epi64x(1038)),
                                  _mm256_cmpgt_epi64(rounded, _mm256_set1_epi64x(0x7bff)));
  auto overflow_value = _mm256_set1_epi64x(0x7bff);
  if (!saturate) {
    overflow_value = rounding == 0
                         ? _mm256_set1_epi64x(0x7c00)
                         : _mm256_blendv_epi8(overflow_value, _mm256_set1_epi64x(0x7c00), away);
  }
  rounded = _mm256_blendv_epi8(rounded, overflow_value, overflow);
  auto sign = _mm256_and_si256(_mm256_srli_epi64(bits, 48), _mm256_set1_epi64x(0x8000));
  auto packed = _mm256_shuffle_epi32(_mm256_or_si256(sign, rounded), _MM_SHUFFLE(2, 0, 2, 0));
  return _mm_unpacklo_epi64(_mm256_castsi256_si128(packed), _mm256_extracti128_si256(packed, 1));
}

// Return four FP16 mixed-FMA results with the selected rounding, saturation, and special-value
// policy.
inline __m128i mixed_half_value4(__m128 a, __m128 b, __m128 c, bool saturate, bool clamp,
                                 bool flush_output = false, bool keep_nan = false,
                                 unsigned rounding = 0, __m256d *exact = nullptr) {
  auto x = _mm256_cvtps_pd(a), y = _mm256_cvtps_pd(b), z = _mm256_cvtps_pd(c);
  auto product = _mm256_mul_pd(x, y);
  auto value = _mm256_add_pd(product, z);

  // Recover the addition residual so the intermediate can retain a sticky bit before FP16
  // rounding.
  auto virtual_c = _mm256_sub_pd(value, product);
  auto error = _mm256_add_pd(_mm256_sub_pd(product, _mm256_sub_pd(value, virtual_c)),
                             _mm256_sub_pd(z, virtual_c));
  auto bits = _mm256_castpd_si256(value);
  if (rounding == 2) {
    // Downward cancellation is -0; matching signed-zero terms keep their sign.
    const auto zero = _mm256_setzero_pd();
    const auto sign = _mm256_set1_epi64x(INT64_MIN);
    const auto matching_sign = _mm256_cmpeq_epi64(
        _mm256_and_si256(_mm256_xor_si256(_mm256_castpd_si256(product), _mm256_castpd_si256(z)),
                         sign),
        _mm256_setzero_si256());
    const auto matching_zero = _mm256_and_si256(
        matching_sign, _mm256_castpd_si256(_mm256_and_pd(_mm256_cmp_pd(product, zero, _CMP_EQ_OQ),
                                                         _mm256_cmp_pd(z, zero, _CMP_EQ_OQ))));
    const auto cancellation = _mm256_andnot_si256(
        matching_zero, _mm256_castpd_si256(_mm256_cmp_pd(value, zero, _CMP_EQ_OQ)));
    bits = _mm256_or_si256(bits, _mm256_and_si256(cancellation, sign));
  }

  auto even =
      _mm256_cmpeq_epi64(_mm256_and_si256(bits, _mm256_set1_epi64x(1)), _mm256_setzero_si256());
  auto adjust = _mm256_and_si256(
      even, _mm256_castpd_si256(_mm256_cmp_pd(error, _mm256_setzero_pd(), _CMP_NEQ_OQ)));
  auto same_sign =
      _mm256_cmpeq_epi64(_mm256_srli_epi64(_mm256_xor_si256(bits, _mm256_castpd_si256(error)), 63),
                         _mm256_setzero_si256());
  auto step = _mm256_blendv_epi8(_mm256_set1_epi64x(-1), _mm256_set1_epi64x(1), same_sign);
  bits = _mm256_add_epi64(bits, _mm256_and_si256(adjust, step));
  if (exact) {
    *exact = _mm256_castsi256_pd(bits);
  }
  auto result = mixed_half_narrow4(_mm256_castsi256_pd(bits), saturate, rounding);

  if (flush_output) {
    auto magnitude = _mm256_and_pd(_mm256_castsi256_pd(bits),
                                   _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX)));
    const auto negative = _mm256_cmpgt_epi64(_mm256_setzero_si256(), bits);
    const auto away = rounding == 1   ? _mm256_andnot_si256(negative, _mm256_set1_epi64x(-1))
                      : rounding == 2 ? negative
                                      : _mm256_setzero_si256();
    const auto threshold =
        rounding == 0 ? _mm256_set1_pd(0x1p-14 - 0x1p-26)
                      : _mm256_blendv_pd(_mm256_set1_pd(0x1p-14), _mm256_set1_pd(0x1p-14 - 0x1p-25),
                                         _mm256_castsi256_pd(away));
    auto tiny = _mm256_or_si256(
        _mm256_castpd_si256(_mm256_cmp_pd(magnitude, threshold, _CMP_LT_OQ)),
        _mm256_and_si256(away,
                         _mm256_castpd_si256(_mm256_cmp_pd(magnitude, threshold, _CMP_EQ_OQ))));
    auto packed = _mm256_shuffle_epi32(tiny, _MM_SHUFFLE(2, 0, 2, 0));
    auto mask =
        _mm_unpacklo_epi64(_mm256_castsi256_si128(packed), _mm256_extracti128_si256(packed, 1));
    result = _mm_blendv_epi8(result, _mm_and_si128(result, _mm_set1_epi32(0x8000)), mask);
  }
  auto aa = _mm_and_si128(_mm_castps_si128(a), _mm_set1_epi32(INT32_MAX));
  auto ab = _mm_and_si128(_mm_castps_si128(b), _mm_set1_epi32(INT32_MAX));
  auto ac = _mm_and_si128(_mm_castps_si128(c), _mm_set1_epi32(INT32_MAX));
  auto largest = _mm_max_epi32(_mm_max_epi32(aa, ab), ac);
  unsigned special = unsigned(
      _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(largest, _mm_set1_epi32(0x7f7fffff)))));
  if (special) {
    uint32_t av[4], bv[4], cv[4], out[4];
    _mm_storeu_si128(reinterpret_cast<__m128i *>(av), _mm_castps_si128(a));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(bv), _mm_castps_si128(b));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(cv), _mm_castps_si128(c));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out), result);
    for (int lane = 0; lane < 4; ++lane) {
      if ((special >> lane) & 1) {
        out[lane] = rocjitsu::arith::repair_mixed_special(av[lane], bv[lane], cv[lane]);
      }
    }
    result = _mm_loadu_si128(reinterpret_cast<const __m128i *>(out));
  }
  if (clamp) {
    auto negative = _mm_cmpgt_epi32(result, _mm_set1_epi32(0x7fff));
    auto nan =
        _mm_cmpgt_epi32(_mm_and_si128(result, _mm_set1_epi32(0x7fff)), _mm_set1_epi32(0x7c00));
    const auto original = result;
    result = _mm_andnot_si128(_mm_or_si128(negative, nan),
                              _mm_min_epi32(result, _mm_set1_epi32(0x3c00)));
    if (keep_nan) {
      result = _mm_blendv_epi8(result, original, nan);
    }
  }
  return result;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
