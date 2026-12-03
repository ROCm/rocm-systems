// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 FP16 vector conversion and operand/output-modifier handling.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/isa.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Widen one selected FP16 half per lane and apply source sign modifiers.
inline __m512 half_input(__m512i words, int shift, uint32_t instruction_flags) {
  auto halves =
      _mm512_and_si512(_mm512_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                       _mm512_set1_epi32(instruction_flags & RJ_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
  halves = _mm512_xor_si512(halves,
                            _mm512_set1_epi32(instruction_flags & RJ_ARITH_ALU_NEG_A ? 0x8000 : 0));

  return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(halves));
}

// Narrow with instruction-local guest rounding and the same finite-saturation/NaN
// policy as the existing AVX2 arithmetic helper.
inline __m512i half_narrow(__m512 value, bool saturate, unsigned rounding = 0) {
  auto bits = _mm512_castps_si512(value);
  auto magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MAX));

  __m256i half;
  switch (rounding) {
  case 1:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    break;
  case 2:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    break;
  case 3:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    break;
  default:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    break;
  }
  auto result = _mm512_cvtepu16_epi32(half);
  if (saturate) {
    auto finite = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
    auto infinity = _mm512_cmpeq_epi32_mask(_mm512_and_si512(result, _mm512_set1_epi32(0x7fff)),
                                            _mm512_set1_epi32(0x7c00));
    result = _mm512_mask_sub_epi32(result, finite & infinity, result, _mm512_set1_epi32(1));
  }
  return result;
}

// Keep finite FP32 FMA overflow distinguishable from an infinite input when
// narrowing with FP16 saturation or toward-zero rounding.
inline __m512 half_finite_fma_overflow(__m512 value, __m512 a, __m512 b, __m512 c) {
  const auto magnitude = _mm512_set1_epi32(INT32_MAX);
  const auto abs = [&](auto x) { return _mm512_and_si512(_mm512_castps_si512(x), magnitude); };
  const auto inf = _mm512_set1_epi32(0x7f800000);
  const auto largest = _mm512_max_epi32(abs(a), _mm512_max_epi32(abs(b), abs(c)));
  const auto overflow =
      _mm512_cmpeq_epi32_mask(abs(value), inf) & _mm512_cmplt_epi32_mask(largest, inf);
  const auto limited = _mm512_or_si512(_mm512_set1_epi32(0x7f7fffff),
                                       _mm512_andnot_si512(magnitude, _mm512_castps_si512(value)));
  return _mm512_mask_mov_ps(value, overflow, _mm512_castsi512_ps(limited));
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
