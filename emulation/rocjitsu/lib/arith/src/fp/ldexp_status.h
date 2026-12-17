// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/validation.h"
#include "common/vgpr.h"
#include "fp/float_output.h"
#include "register/dpp.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// LDEXP scales an integer significand exactly until it crosses an exponent
// boundary. The discarded bits determine INEXACT for gradual underflow.
template <int Width>
uint32_t ldexp_causes(typename IeeeFormat<Width>::Bits raw, int32_t adjustment, uint64_t flags,
                      unsigned omod) {
  using F = IeeeFormat<Width>;
  using T = typename F::Bits;
  const T mag = raw & (F::sign - 1);
  const T implicit = T{1} << F::fraction;
  if (mag >= F::infinity) {
    return (mag > F::infinity && !(mag & F::quiet)) ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0;
  }
  const unsigned encoded = mag >> F::fraction;
  if (!mag || (!encoded && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS))) {
    return 0;
  }
  uint32_t causes = encoded ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
  const T sig = (encoded ? implicit : 0) | (mag & (implicit - 1));
  const int64_t base = int64_t(encoded ? encoded : 1) + adjustment;
  const int64_t exponent = base + bit_width(sig) - 1 - F::fraction;
  if (exponent > 2 * F::bias) {
    return causes | RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
           (omod ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
  }
  if (exponent < 1 && !omod) {
    const int64_t lost_bits = 1 - base;
    const bool inexact =
        lost_bits > 0 && (lost_bits > F::fraction + 1 || (sig & ((T{1} << lost_bits) - 1)));
    if (inexact || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      causes |= RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
    }
  }
  if (omod && omod < 3 && exponent + omod > 2 * F::bias) {
    causes |= RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW;
  }
  return causes;
}

template <int Width, bool Legacy, bool AllowDpp = true, typename Mask, typename Numeric>
int rdna_ldexp(uint64_t flags, Mask exec, uint64_t mod,
               rocjitsu::arith::VgprOperand<Width, uint32_t> d,
               rocjitsu::arith::VgprSource<Width> a, const uint32_t *b, uint32_t *status,
               Numeric numeric) {
  if constexpr (AllowDpp && Width != 64) {
    if (mod >> 32) {
      return execute_routed_wave(flags, exec, mod, a, status,
                                 [&](Mask lanes, const uint32_t *source) {
                                   return rdna_ldexp<Width, Legacy>(flags, lanes, uint32_t(mod), d,
                                                                    source, b, status, numeric);
                                 });
    }
  }
  const bool ordinary = !(mod >> 32) && !(mod & RJ_INTERNAL_ARITH_ALU_SDWA);
  if (!reports_fp_status(flags)) {
    return numeric(flags, exec, mod, d, a, b, nullptr);
  }
  flags = without_fp_status(flags);
  if (int error = numeric(flags, Mask{0}, mod, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!ordinary) {
    if (flags & RJ_INTERNAL_ARITH_STRICT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    return numeric(flags, exec, mod, d, a, b, nullptr);
  }
  if (exec && !status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const unsigned scale =
      (mod & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  uint32_t causes = 0;
  if (!(mod & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
      (!Legacy || (!scale && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)))) {
    for (Mask active = exec; active; active &= active - 1) {
      const int lane = __builtin_ctzll(active);
      typename IeeeFormat<Width>::Bits raw = vgpr_word(a, 0)[lane];
      int32_t adj = bit_cast<int32_t>(b[lane]);
      if constexpr (Width == 16) {
        raw = uint16_t(raw >> (mod & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
        adj = bit_cast<int16_t>(uint16_t(b[lane] >> (mod & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0)));
      } else if constexpr (Width == 64) {
        raw |= uint64_t(a[1][lane]) << 32;
      }
      causes |= ldexp_causes<Width>(raw, adj, flags, scale);
    }
  }
  const int error = numeric(flags, exec, mod, d, a, b, nullptr);
  if (!error && exec) {
    *status |= causes;
  }
  return error;
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
