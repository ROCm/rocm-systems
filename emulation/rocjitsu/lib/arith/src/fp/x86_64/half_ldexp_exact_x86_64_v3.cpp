// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 exact FP16 power-of-two scaling with guest rounding and output controls.
// All finite intermediates are exact normal FP32 values; conversion owns rounding.

#include "common/x86_64/half_x86_64_v3.h"
#include "fp/half_exponent.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace {

// Narrow finite values with guest rounding, optionally saturating finite overflow.
__m256i narrow(__m256 value, unsigned rounding, bool saturate) {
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
    auto infinity = _mm256_cmpeq_epi32(_mm256_and_si256(result, _mm256_set1_epi32(0x7fff)),
                                       _mm256_set1_epi32(0x7c00));
    result = _mm256_blendv_epi8(result, _mm256_sub_epi32(result, _mm256_set1_epi32(1)), infinity);
  }
  return result;
}

// Unsigned range test 1 <= x <= 30 with a single signed AVX2 compare.
[[gnu::always_inline]] inline __m256i in_normal_f16(__m256i x) {
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(INT32_MIN + 30),
                            _mm256_sub_epi32(x, _mm256_set1_epi32(INT32_MIN + 1)));
}

// Cold general FP32-widen/mul/narrow path for chunks with subnormals, overflow,
// or underflow. Keeps the normal-to-normal integer path register-clean on AVX2.
[[gnu::noinline]] __m256i half_ldexp_general_v3(__m256i bits, __m256i exponent, uint64_t flags,
                                                uint32_t modifiers, bool quiet_snan) {
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned omod = (modifiers >> 6) & 3;
  const bool saturate = flags & RJ_INTERNAL_ARITH_FP16_OVFL;
  const float scales[] = {1, 2, 4, 0.5f};
  auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
  auto special = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7bff));
  auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7c00));
  auto finite = _mm256_blendv_epi8(bits, _mm256_setzero_si256(), special);
  if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
    auto tiny_input = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), magnitude);
    finite =
        _mm256_blendv_epi8(finite, _mm256_and_si256(finite, _mm256_set1_epi32(0x8000)), tiny_input);
  }
  auto x = rocjitsu::arith::half_input(finite, 0, 0);
  auto factor = _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_add_epi32(exponent, _mm256_set1_epi32(127)), 23));
  auto value = _mm256_mul_ps(x, factor);
  auto tiny = _mm256_cmpgt_epi32(
      _mm256_set1_epi32(0x38800000),
      _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7fffffff)));
  auto result = narrow(value, rounding, saturate);
  if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
    result = _mm256_blendv_epi8(result, _mm256_and_si256(result, _mm256_set1_epi32(0x8000)), tiny);
  }
  if (omod) {
    auto rounded = _mm256_blendv_epi8(result, _mm256_setzero_si256(), tiny);
    value = _mm256_mul_ps(rocjitsu::arith::half_input(rounded, 0, 0), _mm256_set1_ps(scales[omod]));
    result = narrow(value, rounding, saturate);
    auto tiny_output = _mm256_cmpgt_epi32(
        _mm256_set1_epi32(0x38800000),
        _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7fffffff)));
    result = _mm256_blendv_epi8(result, _mm256_and_si256(result, _mm256_set1_epi32(0x8000)),
                                tiny_output);
  }
  auto exceptional = _mm256_blendv_epi8(
      bits, _mm256_or_si256(bits, _mm256_set1_epi32(quiet_snan ? 0x200 : 0)), nan);
  return _mm256_blendv_epi8(result, exceptional, special);
}

// Cold full-featured AVX2 FP16 path (modifiers, input flush, or subnormal/overflow/underflow).
// Encodes start_lane in flags[61:56] and quiet_snan in flags[63] for a 6-reg-arg jmp tail call.
[[gnu::noinline]] void half_ldexp_exact_cold_v3(uint64_t flags, uint32_t exec_mask,
                                                uint32_t modifiers, uint32_t *d, const uint32_t *a,
                                                const uint32_t *b) {
  const bool quiet_snan = rocjitsu::arith::ldexp_quiet_snan(flags);
  const int start_lane = rocjitsu::arith::ldexp_start_lane(flags);
  flags = rocjitsu::arith::ldexp_guest_flags(flags);
  const int a_shift = modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  const int b_shift = modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
  const int d_shift = modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const auto zero = _mm256_setzero_si256();
  const auto keep_d = _mm256_set1_epi32(d_shift ? 0xffff : int(0xffff0000U));
  const auto bit_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  for (int lane = start_lane; lane < 32; lane += 8) {
    auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    auto bits = _mm256_and_si256(
        _mm256_srl_epi32(raw, _mm_cvtsi32_si128(a_shift)),
        _mm256_set1_epi32(modifiers & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
    if (modifiers & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      bits = _mm256_xor_si256(bits, _mm256_set1_epi32(0x8000));
    }
    auto exponent = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    exponent = _mm256_sra_epi32(_mm256_sll_epi32(exponent, _mm_cvtsi32_si128(16 - b_shift)),
                                _mm_cvtsi32_si128(16));
    exponent =
        _mm256_min_epi32(_mm256_max_epi32(exponent, _mm256_set1_epi32(-64)), _mm256_set1_epi32(64));
    auto result = half_ldexp_general_v3(bits, exponent, flags, modifiers, quiet_snan);
    if (modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
      auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7c00));
      auto negative = _mm256_cmpgt_epi32(_mm256_and_si256(result, _mm256_set1_epi32(0x8000)), zero);
      auto clamped = _mm256_min_epi32(result, _mm256_set1_epi32(0x3c00));
      clamped = _mm256_andnot_si256(_mm256_or_si256(negative, nan), clamped);
      result = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)
                   ? _mm256_blendv_epi8(clamped, result, nan)
                   : clamped;
    }
    auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
    result = _mm256_or_si256(_mm256_sll_epi32(result, _mm_cvtsi32_si128(d_shift)),
                             _mm256_and_si256(old, keep_d));
    auto lanes = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)), bit_shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lanes, result);
  }
}

} // namespace

namespace rocjitsu::arith {

// Frameless AVX2 exact FP16 scaling: pure integer exponent addition on
// unmodified normal/special waves; modifiers or boundary lanes tail-call cold.
void half_ldexp_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t modifiers, uint32_t *d,
                                const uint32_t *a, const uint32_t *b) {
  if (modifiers || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) [[unlikely]] {
    return half_ldexp_exact_cold_v3(flags, exec_mask, modifiers, d, a, b);
  }
  const auto zero = _mm256_setzero_si256();
  const auto mask_lo16 = _mm256_set1_epi32(0xffff);
  const auto mask_hi16 = _mm256_set1_epi32(int(0xffff0000U));
  const auto bit_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  const auto qbit = _mm256_set1_epi32(rocjitsu::arith::ldexp_quiet_snan(flags) ? 0x200 : 0);
  for (int lane = 0; lane < 32; lane += 8) {
    const auto bits = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane)), mask_lo16);
    auto exponent = _mm256_srai_epi32(
        _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane)), 16), 16);
    exponent =
        _mm256_min_epi32(_mm256_max_epi32(exponent, _mm256_set1_epi32(-64)), _mm256_set1_epi32(64));
    const auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
    const auto exp = _mm256_srli_epi32(magnitude, 10);
    const auto scaled = _mm256_add_epi32(exp, exponent);
    const auto normal = _mm256_and_si256(in_normal_f16(exp), in_normal_f16(scaled));
    const auto special = _mm256_or_si256(_mm256_cmpeq_epi32(magnitude, zero),
                                         _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7bff)));
    if ((~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(normal, special))))) &
        0xffU) [[unlikely]] {
      return half_ldexp_exact_cold_v3(pack_ldexp_start_lane(flags, lane), exec_mask, modifiers, d,
                                      a, b);
    }
    auto result = _mm256_add_epi32(bits, _mm256_slli_epi32(exponent, 10));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) [[unlikely]] {
      const auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7c00));
      const auto spec = _mm256_or_si256(bits, _mm256_and_si256(nan, qbit));
      result = _mm256_blendv_epi8(result, spec, special);
    }
    const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
    result = _mm256_or_si256(result, _mm256_and_si256(old, mask_hi16));
    const auto lanes = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)), bit_shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lanes, result);
  }
}

} // namespace rocjitsu::arith
