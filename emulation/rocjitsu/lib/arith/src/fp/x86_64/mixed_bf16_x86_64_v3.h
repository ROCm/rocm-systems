// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 helpers for mixed-source decoding, BF16 narrowing and destination-half selection.
#pragma once

#include "common/isa.h"
#include "fp/mixed_bf16.h"
#include "rj_arith/detail/rj_arith_common.h"
#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {
// Decode eight raw mixed operands, then apply their source ABS/NEG modifiers.
inline __m256 mixed_bf16_input8(const uint32_t *source, uint32_t mode) {
  auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source));
  if (mode & RJ_INTERNAL_ARITH_MIX_BF16_A) {
    if (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A) {
      bits = _mm256_srli_epi32(bits, 16);
    }
    bits = _mm256_slli_epi32(bits, 16);
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    bits = _mm256_xor_si256(bits, _mm256_set1_epi32(INT32_MIN));
  }
  return _mm256_castsi256_ps(bits);
}

// Narrow eight FP32 results to BF16 with nearest-even rounding and quiet NaNs. Loose permits the
// preceding FP32 rounding.
inline __m256i mixed_bf16_loose_narrow8(__m256 value) {
  auto bits = _mm256_castps_si256(value);
  auto increment =
      _mm256_add_epi32(_mm256_set1_epi32(0x7fff),
                       _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1)));
  auto result = _mm256_srli_epi32(_mm256_add_epi32(bits, increment), 16);
  auto nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)),
                                _mm256_set1_epi32(0x7f800000));
  return _mm256_blendv_epi8(
      result, _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40)), nan);
}

// Merge BF16 results with the unselected destination half; FP32 replaces the word.
inline __m256i mixed_bf16_merge8(MixedFma destination, __m256i result, const uint32_t *d) {
  if (destination == MixedFma::Float) {
    return result;
  }
  const auto original = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d));
  if (destination == MixedFma::High) {
    return _mm256_or_si256(_mm256_and_si256(original, _mm256_set1_epi32(0xffff)),
                           _mm256_slli_epi32(result, 16));
  }
  return _mm256_or_si256(_mm256_and_si256(original, _mm256_set1_epi32(-65536)), result);
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
