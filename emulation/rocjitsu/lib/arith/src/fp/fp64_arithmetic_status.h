// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/alu.h"
#include "fp/fp64_impl.h"
#include "fp/fp64_round.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Classify A*B+C before numeric OMOD/CLAMP and before any aliased VGPR is written.
// ADD supplies (A,1,B) and MUL supplies (A,B,0).
inline uint32_t fp64_fused_causes(uint64_t flags, uint32_t mode, uint64_t a, uint64_t b,
                                  uint64_t c) {
  using F = FmaF64Format;
  constexpr uint64_t normal = 1ULL << F::fraction;
  constexpr uint64_t quiet = normal >> 1;
  uint32_t causes = 0;
  bool nan = false, nonfinite = false;
  auto classify = [&](uint64_t &input) {
    const uint64_t magnitude = input & ~F::sign;
    if (magnitude >= F::infinity) {
      nonfinite = true;
      if (magnitude > F::infinity) {
        nan = true;
        if (!(magnitude & quiet)) {
          causes |= RJ_ARITH_EXCEPTION_INVALID;
        }
      }
    } else if (magnitude && magnitude < normal) {
      if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        input &= F::sign;
      } else {
        causes |= RJ_ARITH_EXCEPTION_INPUT_DENORM;
      }
    }
  };
  classify(a);
  classify(b);
  classify(c);
  if (nonfinite) {
    const uint64_t x = a & ~F::sign, y = b & ~F::sign, z = c & ~F::sign;
    if ((!x && y == F::infinity) || (!y && x == F::infinity) ||
        ((x == F::infinity || y == F::infinity) && x <= F::infinity && y <= F::infinity &&
         z == F::infinity && ((a ^ b ^ c) & F::sign))) {
      causes |= RJ_ARITH_EXCEPTION_INVALID;
    }
    return nan || (causes & RJ_ARITH_EXCEPTION_INVALID) ? causes & ~RJ_ARITH_EXCEPTION_INPUT_DENORM
                                                        : causes;
  }

  const unsigned rounding = (flags & RJ_ARITH_FP_ROUND_MASK) >> 24;
  FmaSumF64 sum = fma_sum_f64(a, b, c, rounding);
  if (!sum.significand) {
    return causes;
  }
  FmaRoundingF64 round{};
  const uint64_t magnitude =
      fma_round_ieee(sum.significand, sum.exponent, sum.negative, rounding, &round) & ~F::sign;
  if (round.overflow) {
    causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
  }
  const uint32_t omod = mode & RJ_ARITH_ALU_OMOD_MASK;
  if (omod) {
    const unsigned scale = omod == RJ_ARITH_ALU_OMOD_2 ? 1 : omod == RJ_ARITH_ALU_OMOD_4 ? 2 : 0;
    if (scale && (magnitude >> F::fraction) >= 0x7ffU - scale) {
      causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
    }
    return causes;
  }
  if (round.inexact) {
    causes |= RJ_ARITH_EXCEPTION_INEXACT;
  }
  if (magnitude <= normal && (round.inexact || (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
    // A rounded minimum normal can still be tiny at full precision with unbounded exponent.
    constexpr uint64_t scaled_min_normal = uint64_t(1 + 64) << F::fraction;
    if (magnitude < normal ||
        (fma_round_ieee(sum.significand, sum.exponent + 64, sum.negative, rounding) & ~F::sign) <
            scaled_min_normal) {
      causes |= RJ_ARITH_EXCEPTION_UNDERFLOW | RJ_ARITH_EXCEPTION_INEXACT;
    }
  }
  return causes;
}

template <Fp64 Op, FpArch Arch>
uint32_t fp64_arithmetic_causes(uint64_t flags, uint32_t exec, uint32_t encoded,
                                const uint32_t *const *a, const uint32_t *const *b,
                                const uint32_t *const *c) {
  if ((encoded & RJ_ARITH_ALU_CLAMP) ||
      (Arch == FpArch::PreGfx12 &&
       (!(flags & RJ_ARITH_FP_DX10_CLAMP_OFF) || (encoded & RJ_ARITH_ALU_OMOD_MASK)))) {
    return 0;
  }
  uint32_t causes = 0;
  uint32_t remaining = exec;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  // Settle the ordinary lanes in vector form first. Whatever it declines stays in remaining
  // and is classified below, so the two paths together cover exec exactly once.
  if (cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    causes |=
        rocjitsu::arith::fp64_arithmetic_causes_x86_64_v4(Op, flags, encoded, remaining, a, b, c);
  }
#endif
  for (uint32_t active = remaining; active; active &= active - 1) {
    const int lane = __builtin_ctz(active);
    uint64_t x = double_bits(fp64_input(a, lane, encoded));
    uint64_t y = double_bits(fp64_input(b, lane, encoded >> 1));
    uint64_t z = 0;
    if constexpr (Op == Fp64::Fma) {
      z = double_bits(fp64_input(c, lane, encoded >> 2));
    }
    if constexpr (Op == Fp64::Add) {
      z = y;
      y = 0x3ff0000000000000ULL;
    }
    causes |= fp64_fused_causes(flags, encoded, x, y, z);
  }
  return causes;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
