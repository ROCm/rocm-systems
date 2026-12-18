// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/float_encoding.h"
#include "common/validation.h"
#include "math/unary.h"

#include <stdint.h>

namespace rocjitsu::arith {

template <Unary Op>
inline constexpr bool reciprocal_or_exp_log =
    Op == Unary::Rcp || Op == Unary::Rsq || Op == Unary::Exp || Op == Unary::Log;

// The scalar- and vector-destination SFUs classify the modified input and
// rounded destination. Keep encoded OMOD separate from numeric OMOD.
template <Unary Op, bool Half>
inline uint32_t sfu_input_causes(uint64_t flags, uint32_t mode, uint32_t raw, uint32_t result) {
  if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
    return 0;
  }
  constexpr unsigned fraction_bits = Half ? 10 : 23;
  constexpr int bias = Half ? 15 : 127;
  constexpr uint32_t one = 1U << fraction_bits;
  constexpr uint32_t sign = Half ? 0x8000U : 0x80000000U;
  constexpr uint32_t infinity = sign - one;
  const uint32_t magnitude = raw & (sign - 1);
  const bool negative = ((raw & sign) && !(mode & RJ_INTERNAL_ARITH_ALU_ABS_A)) !=
                        bool(mode & RJ_INTERNAL_ARITH_ALU_NEG_A);
  if (magnitude > infinity) {
    return (magnitude & (one >> 1)) ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
  }
  const unsigned omod =
      (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  const bool subnormal = magnitude < one;
  if (!magnitude ||
      (subnormal && (!Half || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)))) {
    if constexpr (Op == Unary::Rcp && Half) {
      // FP16_OVFL converts a reciprocal pole to max-finite before OMOD scales it.
      if ((flags & RJ_INTERNAL_ARITH_FP16_OVFL) && (omod == 1 || omod == 2)) {
        return RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0 | RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW;
      }
    }
    return Op == Unary::Exp || Op == Unary::Sqrt ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0;
  }
  if constexpr (Op == Unary::Sqrt || Op == Unary::Rsq || Op == Unary::Log) {
    if (negative) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
  }
  if (magnitude == infinity) {
    return 0;
  }

  const int increase = omod == 1 ? 1 : omod == 2 ? 2 : 0;
  uint32_t causes = subnormal ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0;
  auto widen = [](uint32_t m) {
    return Half ? rocjitsu::arith::f16_to_float(uint16_t(m)) : rocjitsu::arith::as_float(m);
  };
  const uint32_t output = result & (sign - 1);
  bool exact;
  if constexpr (Op == Unary::Exp) {
    const float x = negative ? -widen(magnitude) : widen(magnitude);
    if (x >= float(bias + 1 - increase)) {
      return causes | RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
             (omod ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
    }
    if (omod) {
      return causes;
    }
    // Anything below the smallest subnormal cannot be represented even at an integer exponent.
    exact = output && x >= float(1 - bias - int(fraction_bits)) && x == float(int(x));
  } else {
    const uint32_t fraction = magnitude & (one - 1);
    const bool power_of_two = subnormal ? !(fraction & (fraction - 1)) : fraction == 0;
    if constexpr (Op == Unary::Rcp) {
      // 1/(2^-16) overflows binary16. Every smaller input also overflows before scaling.
      // The corresponding binary32 inputs always flush to zero.
      const uint32_t limit = Half ? (one >> 2) << increase : increase == 2 ? one : 0;
      if (magnitude <= limit) {
        return causes | RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
               (omod ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
      }
    }
    if (omod) {
      return causes;
    }
    if constexpr (Op == Unary::Rsq || Op == Unary::Sqrt) {
      // Both root instructions report INEXACT except on powers of four,
      // including SQRT(9) where the rounded mathematical result is exactly 3.
      const int exponent = subnormal ? 1 - bias - int(fraction_bits) + __builtin_ctz(fraction)
                                     : int(magnitude >> fraction_bits) - bias;
      exact = power_of_two && !(exponent & 1);
    } else {
      exact = power_of_two && (Op != Unary::Rcp || output != 0);
    }
  }
  if (!exact) {
    causes |= RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
    if constexpr (Op == Unary::Exp || Op == Unary::Rcp) {
      if (output < one) {
        causes |= RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW;
      }
    }
  }
  return causes;
}

// Reuse the existing exact wave kernel. Its scratch result lets the classifier
// see the original input even when the destination aliases that input.
template <bool Half, auto Classify, typename Numeric>
int classify_sfu_wave(uint64_t flags, uint32_t exec, uint32_t encoded, uint32_t *dest,
                      const uint32_t *input, uint32_t *status, Numeric numeric) {
  alignas(64) uint32_t result[32]{};
  if (int error = numeric(result)) {
    return error;
  }
  const unsigned src_shift = Half && (encoded & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 16 : 0;
  const unsigned dst_shift = Half && (encoded & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 16 : 0;
  constexpr uint32_t magnitude = Half ? 0xffffu : 0xffffffffu;
  uint32_t causes = 0;
  for (uint32_t live = exec; live; live &= live - 1) {
    const unsigned lane = unsigned(__builtin_ctz(live));
    const uint32_t raw = (input[lane] >> src_shift) & magnitude;
    const uint32_t out = (result[lane] >> dst_shift) & magnitude;
    causes |= Classify(flags, encoded, raw, out);
  }
  for (uint32_t live = exec; live; live &= live - 1) {
    const unsigned lane = unsigned(__builtin_ctz(live));
    if constexpr (Half) {
      const uint32_t selected = magnitude << dst_shift;
      dest[lane] = (dest[lane] & ~selected) | (result[lane] & selected);
    } else {
      dest[lane] = result[lane];
    }
  }
  *status |= causes;
  return RJ_INTERNAL_ARITH_SUCCESS;
}

} // namespace rocjitsu::arith
