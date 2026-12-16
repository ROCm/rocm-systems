// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 vector saturation, denormal flushing, and output-modifier helpers.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/isa.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Clamp to [0,1], optionally preserving NaNs; zero results become positive zero.
inline __m512 clamp_f32(__m512 value, bool preserve_nan) {
  if (preserve_nan) {
    // Keep value as the second MIN/MAX operand so NaNs survive.
    value = _mm512_min_ps(_mm512_set1_ps(1), _mm512_max_ps(_mm512_setzero_ps(), value));
    auto zero = _mm512_cmp_ps_mask(value, _mm512_setzero_ps(), _CMP_EQ_OQ);
    return _mm512_mask_mov_ps(value, zero, _mm512_setzero_ps());
  }
  return _mm512_min_ps(_mm512_max_ps(value, _mm512_setzero_ps()), _mm512_set1_ps(1));
}

// Clamp the wrapped sum of signed 32-bit lanes to the signed range.
inline __m512i saturate_signed_sum(__m512i x, __m512i y, __m512i sum) {
  auto overflow = _mm512_and_si512(_mm512_xor_si512(x, sum), _mm512_xor_si512(y, sum));
  auto limit = _mm512_xor_si512(_mm512_srai_epi32(x, 31), _mm512_set1_epi32(0x7fffffff));
  return _mm512_mask_mov_epi32(
      sum, _mm512_cmp_epi32_mask(overflow, _mm512_setzero_si512(), _MM_CMPINT_LT), limit);
}

#if defined(RJ_ARITH_TARGET_AVX512VNNI)
// Add a signed 24-bit integer delta ([-8388608, 8388607]) to a signed 32-bit accumulator with
// signed 32-bit saturation. Decomposes delta as u8(b0) + 256 * s16(b1, b2) for one VPDPWSSDS.
inline __m512i saturate_signed_sum_24(__m512i acc, __m512i delta) {
  const __m512i split24 =
      _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, 1, 2, 4, -1, 5, 6, 8, -1, 9, 10, 12, -1, 13, 14));
  const __m512i scale24 = _mm512_set1_epi32(0x01000001);
  return _mm512_dpwssds_epi32(acc, _mm512_shuffle_epi8(delta, split24), scale24);
}
#endif

// Replace FP32 subnormals with zero of the same sign.
inline __m512 flush_denorm_f32(__m512 value) {
  auto bits = _mm512_castps_si512(value);
  auto magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MAX));
  auto tiny = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x00800000));
  auto sign = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MIN));
  return _mm512_mask_mov_ps(value, tiny, _mm512_castsi512_ps(sign));
}

// Replace FP64 subnormals with zero of the same sign.
inline __m512d flush_denorm_f64(__m512d value) {
  auto bits = _mm512_castpd_si512(value);
  auto magnitude = _mm512_and_si512(bits, _mm512_set1_epi64(INT64_MAX));
  auto tiny = _mm512_cmplt_epi64_mask(magnitude, _mm512_set1_epi64(0x0010000000000000LL));
  auto sign = _mm512_and_si512(bits, _mm512_set1_epi64(INT64_MIN));
  return _mm512_mask_mov_pd(value, tiny, _mm512_castsi512_pd(sign));
}

// Prepare FP32 results for a nonzero OMOD: tiny values become +0, while
// halving normal values below twice minimum normal produces signed zero.
inline __m512 prepare_omod_f32(__m512 value, uint32_t instruction_flags) {
  auto magnitude = _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(INT32_MAX));
  auto tiny = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x00800000));
  value = _mm512_mask_mov_ps(value, tiny, _mm512_setzero_ps());
  if ((instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) == RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
    auto underflow = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x01000000));
    auto sign = _mm512_castsi512_ps(
        _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(INT32_MIN)));
    value = _mm512_mask_mov_ps(value, underflow, sign);
  }
  return value;
}

// Prepare FP64 results for a nonzero OMOD.
inline __m512d prepare_omod_f64(__m512d value, uint32_t instruction_flags) {
  auto magnitude = _mm512_and_si512(_mm512_castpd_si512(value), _mm512_set1_epi64(INT64_MAX));
  auto tiny = _mm512_cmplt_epi64_mask(magnitude, _mm512_set1_epi64(INT64_C(0x0010000000000000)));
  value = _mm512_mask_mov_pd(value, tiny, _mm512_setzero_pd());
  if ((instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) == RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
    auto underflow =
        _mm512_cmplt_epi64_mask(magnitude, _mm512_set1_epi64(INT64_C(0x0020000000000000)));
    auto sign = _mm512_castsi512_pd(
        _mm512_and_si512(_mm512_castpd_si512(value), _mm512_set1_epi64(INT64_MIN)));
    value = _mm512_mask_mov_pd(value, underflow, sign);
  }
  return value;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
