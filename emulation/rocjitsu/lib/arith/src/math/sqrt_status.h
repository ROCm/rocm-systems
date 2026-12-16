// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/alu.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>

namespace rocjitsu::arith {

// gfx10/11 suppress all SQRT causes under DX10 or encoded OMOD. On gfx12
// OMOD suppresses INEXACT only. CLAMP suppresses all causes on both.
inline bool sqrt_causes_enabled(FpArch arch, uint64_t flags, uint64_t encoded) {
  return !(encoded & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
         (arch == FpArch::Gfx12 || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                                    !(encoded & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)));
}

// SQRT_F16/F64 raise INEXACT on finite positive inputs other than powers of
// four, even if the mathematical root is exactly representable (for example 9).
template <unsigned Bits>
inline unsigned sqrt_input_causes(uint64_t input, uint64_t flags, uint32_t encoded) {
  static_assert(Bits == 16 || Bits == 64);
  constexpr unsigned fraction_bits = Bits == 16 ? 10 : 52;
  constexpr uint64_t sign = uint64_t(1) << (Bits - 1), one = uint64_t(1) << fraction_bits;
  constexpr uint64_t inf = sign - one;
  const uint64_t mag = input & (sign - 1);
  if (mag > inf) {
    return mag & (one >> 1) ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
  }
  const bool subnormal = mag < one;
  if (!mag || (subnormal && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS))) {
    return 0;
  }
  const bool negative = (input & sign) && !(encoded & RJ_INTERNAL_ARITH_ALU_ABS_A);
  if (negative != bool(encoded & RJ_INTERNAL_ARITH_ALU_NEG_A)) {
    return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
  }
  if (mag == inf) {
    return 0;
  }
  // The minimum subnormal exponent is even in both formats and the bias is odd.
  const bool power_of_four = subnormal ? !(mag & (mag - 1)) && (mag & 0x5555555555555555ull)
                                       : (mag & (2 * one - 1)) == one;
  return (subnormal ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0) |
         (!power_of_four && !(encoded & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)
              ? RJ_INTERNAL_ARITH_EXCEPTION_INEXACT
              : 0);
}

// F64 RCP and RSQ honor preserved subnormals. RCP overflows or
// underflows according to the rounded hardware approximation and OMOD.
template <bool InverseRoot>
inline uint32_t reciprocal_f64_causes(uint64_t input, uint64_t result, uint64_t flags,
                                      uint32_t encoded) {
  constexpr uint64_t sign = uint64_t(1) << 63, one = uint64_t(1) << 52, inf = sign - one;
  const uint64_t mag = input & (sign - 1), output = result & (sign - 1);
  if (mag > inf) {
    return mag & (one >> 1) ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
  }
  const bool sub = mag < one;
  if (!mag || (sub && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS))) {
    return RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0;
  }
  if constexpr (InverseRoot) {
    const bool negative = (input & sign) && !(encoded & RJ_INTERNAL_ARITH_ALU_ABS_A);
    if (negative != bool(encoded & RJ_INTERNAL_ARITH_ALU_NEG_A)) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
  }
  if (mag == inf) {
    return 0;
  }
  const uint64_t fraction = mag & (one - 1);
  uint32_t causes = sub ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0;
  const bool omod = encoded & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  if (!InverseRoot && output == inf) {
    return causes | RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
           (omod ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
  }
  if (omod) {
    return causes;
  }
  const bool power_of_two = sub ? !(fraction & (fraction - 1)) : fraction == 0;
  const bool exact =
      InverseRoot ? power_of_two && (sub ? bool(mag & 0x5555555555555555ull) : bool(mag & one))
                  : power_of_two && output != 0;
  if (!exact) {
    causes |= RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
    if (!InverseRoot && output < one) {
      causes |= RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW;
    }
  }
  return causes;
}

} // namespace rocjitsu::arith
