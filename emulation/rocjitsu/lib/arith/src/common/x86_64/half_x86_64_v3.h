// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP16 vector conversion and operand/output-modifier handling.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/isa.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Flush widened FP16 subnormals to signed zero. 0x38800000 is the FP16
// minimum normal (2^-14) represented in FP32, not the FP32 normal threshold.
inline __m256 flush_denorm_f16(__m256 input) {
  auto bits = _mm256_castps_si256(input);
  auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000),
                                 _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)));
  return _mm256_castsi256_ps(
      _mm256_blendv_epi8(bits, _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MIN)), tiny));
}

// Applies FP16 OMOD tiny-result handling before output scaling. OMOD must be
// enabled; values are FP16 arithmetic results represented as FP32.
// AfterRounding treats exact wider values as alu_output_f16 does.
template <bool AfterRounding = false>
inline __m256 prepare_omod_f16(__m256 value, uint32_t instruction_flags) {
  constexpr int smallest_normal = AfterRounding ? 0x387ff000 : 0x38800000;
  constexpr int twice_smallest_normal = AfterRounding ? 0x38fff000 : 0x39000000;
  auto bits = _mm256_castps_si256(value);
  auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
  auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(smallest_normal), magnitude);
  if ((instruction_flags & RJ_ARITH_ALU_OMOD_HALF) == RJ_ARITH_ALU_OMOD_HALF) {
    auto underflow = _mm256_cmpgt_epi32(_mm256_set1_epi32(twice_smallest_normal), magnitude);
    auto sign = _mm256_and_si256(bits, _mm256_set1_epi32(int(0x80000000u)));
    bits = _mm256_blendv_epi8(bits, sign, underflow);
  }
  value = _mm256_castsi256_ps(_mm256_andnot_si256(tiny, bits));
  return value;
}

// Widen the selected halves with ABS then NEG. PreserveNan retains signaling
// bits through x86 conversion for selection operations.
template <bool PreserveNan = false>
__m256 half_input(__m256i words, int shift, uint32_t instruction_flags) {
  auto halves =
      _mm256_and_si256(_mm256_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                       _mm256_set1_epi32(instruction_flags & RJ_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
  halves = _mm256_xor_si256(halves,
                            _mm256_set1_epi32(instruction_flags & RJ_ARITH_ALU_NEG_A ? 0x8000 : 0));

  auto value = _mm256_cvtph_ps(
      _mm_packus_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1)));
  if constexpr (PreserveNan) {
    // All exponent bits set, quiet bit clear: sNaN or infinity. F16C only
    // changes the former's quiet bit; clearing that bit is harmless for infinity.
    auto signaling = _mm256_cmpeq_epi32(_mm256_and_si256(halves, _mm256_set1_epi32(0x7e00)),
                                        _mm256_set1_epi32(0x7c00));
    auto clear_quiet = _mm256_and_si256(signaling, _mm256_set1_epi32(0x00400000));
    value = _mm256_andnot_ps(_mm256_castsi256_ps(clear_quiet), value);
  }
  return value;
}

// Narrow to FP16 with optional finite-overflow saturation. PreserveNan leaves
// the selection operation in control of NaN quieting.
template <bool PreserveNan = false>
__m256i half_narrow(__m256 value, bool saturate, unsigned rounding = 0) {
  auto bits = _mm256_castps_si256(value);
  auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX));

  __m128i half;
  switch (rounding) {
  case 1:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    break;
  case 2:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    break;
  case 3:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    break;
  default:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    break;
  }
  auto result = _mm256_cvtepu16_epi32(half);
  if (saturate) {
    auto finite = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7f800000), magnitude);
    auto infinity = _mm256_cmpeq_epi32(_mm256_and_si256(result, _mm256_set1_epi32(0x7fff)),
                                       _mm256_set1_epi32(0x7c00));
    result = _mm256_add_epi32(result, _mm256_and_si256(finite, infinity));
  }
  if constexpr (PreserveNan) {
    // These NaNs originate in FP16, so narrowing retains their payload.
    auto signaling = _mm256_cmpeq_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7fc00000)),
                                        _mm256_set1_epi32(0x7f800000));
    auto clear_quiet = _mm256_and_si256(signaling, _mm256_set1_epi32(0x0200));
    result = _mm256_andnot_si256(clear_quiet, result);
  }
  return result;
}

// Keep finite FP32 FMA overflow distinguishable from an infinite input when
// narrowing with FP16 saturation or toward-zero rounding.
inline __m256 half_finite_fma_overflow(__m256 value, __m256 a, __m256 b, __m256 c) {
  const auto magnitude = _mm256_set1_epi32(INT32_MAX);
  const auto abs = [&](auto x) { return _mm256_and_si256(_mm256_castps_si256(x), magnitude); };
  const auto inf = _mm256_set1_epi32(0x7f800000);
  const auto largest = _mm256_max_epi32(abs(a), _mm256_max_epi32(abs(b), abs(c)));
  const auto overflow =
      _mm256_and_si256(_mm256_cmpeq_epi32(abs(value), inf), _mm256_cmpgt_epi32(inf, largest));
  const auto limited = _mm256_or_si256(_mm256_set1_epi32(0x7f7fffff),
                                       _mm256_andnot_si256(magnitude, _mm256_castps_si256(value)));
  return _mm256_blendv_ps(value, _mm256_castsi256_ps(limited), _mm256_castsi256_ps(overflow));
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
