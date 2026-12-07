// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "conversion/x86_64/lanes.h"
#include "fp/fract_status.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// A finite normal FRACT cannot report a cause unless its modified value is in
// (-0.5, 0). Check that interval and the exceptional encodings before converting
// the input: F16C widening would already have quieted a signaling half NaN.
template <int Width>
uint32_t fract_chunk_causes(conversion_simd::Lanes<32> words, const uint32_t *src, uint32_t exec,
                            uint32_t mode, uint64_t flags) {
  using Lanes = conversion_simd::Lanes<32>;
  using F = IeeeFormat<Width>;
  unsigned shift = Width == 16 && (mode & RJ_ARITH_ALU_HIGH_A) ? 16 : 0;
  Lanes raw = words >> shift;
  const Lanes mag = raw & (F::sign - 1);
  constexpr uint32_t min_normal = 1U << F::fraction;
  // Unsigned subtraction tests both ends of the finite-normal interval at once.
  Lanes possible = (mag - min_normal >= F::infinity - min_normal) & (mag != Lanes(0U));
  if (!(mode & RJ_ARITH_ALU_OMOD_MASK)) {
    const Lanes sign = (raw & (mode & RJ_ARITH_ALU_ABS_A ? 0U : uint32_t(F::sign))) ^
                       (mode & RJ_ARITH_ALU_NEG_A ? uint32_t(F::sign) : 0U);
    constexpr uint32_t half = (F::bias - 1) << F::fraction;
    possible |= (sign != Lanes(0U)) & (mag - 1U < half - 1U);
  }
#if defined(__AVX512F__)
  exec &= _mm512_movepi32_mask(possible.bits);
#else
  exec &= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(possible.bits)));
#endif
  uint32_t causes = 0;
  for (; exec; exec &= exec - 1) {
    auto operand = typename F::Bits(src[__builtin_ctz(exec)] >> shift);
    // The caller has already excluded the controls that mute a whole instruction.
    causes |= fract_causes<Width>(operand, flags, mode, false);
  }
  return causes;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
