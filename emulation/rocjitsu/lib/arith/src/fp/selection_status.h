// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/input_status.h"
#include "common/validation.h"
#include "fp/float_output.h"
#include "register/dpp.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

template <int Width, typename Source>
auto selection_operand(Source source, int lane, uint64_t modifiers, int operand) {
  using F = IeeeFormat<Width>;
  typename F::Bits raw;
  if constexpr (Width == 64) {
    raw = source[0][lane] | (uint64_t(source[1][lane]) << 32);
  } else {
    raw = source[lane];
  }
  if constexpr (Width == 16) {
    raw = uint16_t(raw >> ((modifiers & (RJ_INTERNAL_ARITH_ALU_HIGH_A << operand)) ? 16 : 0));
  }
  if (modifiers & (RJ_INTERNAL_ARITH_ALU_ABS_A << operand)) {
    raw &= F::sign - 1;
  }
  return raw ^ (modifiers & (RJ_INTERNAL_ARITH_ALU_NEG_A << operand) ? F::sign : 0);
}

// For OMOD on GFX12, the numeric min/max can cross the overflow threshold
// even when directed rounding returns the largest finite value. Determine which
// finite operand is selected before scaling, preserving the NaN selection rule.
template <int Width, bool Maximum, bool PropagateNaN>
bool selection_overflows(typename IeeeFormat<Width>::Bits a, typename IeeeFormat<Width>::Bits b,
                         InputClasses ca, InputClasses cb, unsigned scale) {
  using F = IeeeFormat<Width>;
  const auto threshold = F::infinity - (typename F::Bits(scale) << F::fraction);
  const bool large_a = ca.finite && (a & (F::sign - 1)) >= threshold;
  const bool large_b = cb.finite && (b & (F::sign - 1)) >= threshold;
  if (large_a == large_b) {
    return large_a;
  }
  if (ca.nan || cb.nan) {
    return !PropagateNaN && !(ca.snan || cb.snan) && (large_a || large_b);
  }
  const auto ordered = [](typename F::Bits raw) {
    return (raw & F::sign) ? (F::sign - 1) - (raw & (F::sign - 1)) : raw | F::sign;
  };
  const bool select_a = Maximum ? ordered(a) > ordered(b) : ordered(a) < ordered(b);
  return select_a ? large_a : large_b;
}

template <int Width, bool Legacy, bool Maximum, bool PropagateNaN, typename Mask, typename Dest,
          typename Source, typename Numeric>
int rdna_binary_selection(uint64_t flags, Mask exec, uint64_t modifiers, Dest d, Source a, Source b,
                          uint32_t *status, Numeric numeric) {
  const bool dpp = modifiers >> 32;
  const bool sdwa = modifiers & RJ_INTERNAL_ARITH_ALU_SDWA;
  const bool qualified = (!dpp || Width != 64) && (!sdwa || (Legacy && Width != 64));
  // GFX10 selection applies the ordinary result controls to the selected words.
  // SDWA byte extraction and destination placement belong to the caller.
  if (sdwa && !dpp && qualified && is_exact(flags)) {
    modifiers &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  }
  if (!reports_fp_status(flags)) {
    return numeric(flags, exec, modifiers, d, a, b, nullptr);
  }
  const auto value_flags = without_fp_status(flags);
  if constexpr (Width < 64) {
    if (dpp) {
      if (sdwa || !valid_dpp(modifiers)) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      if (int error = numeric(value_flags, Mask{0}, uint32_t(modifiers), nullptr, nullptr, nullptr,
                              nullptr)) {
        return error;
      }
      if (exec && !status) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      if (!exec || ((modifiers & RJ_INTERNAL_ARITH_DPP16) &&
                    (!(modifiers & RJ_INTERNAL_ARITH_DPP_ROW_MASK) ||
                     !(modifiers & RJ_INTERNAL_ARITH_DPP_BANK_MASK)))) {
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
      uint32_t permuted[sizeof(Mask) * 8];
      Mask writes = 0;
      for (unsigned half = 0; half < sizeof(Mask) / sizeof(uint32_t); ++half) {
        auto lanes = uint32_t(exec >> (half * 32));
        if (!lanes) {
          continue;
        }
        const auto half_mode = dpp_half_wave_instruction_flags(modifiers, half);
        if (half_mode & RJ_INTERNAL_ARITH_DPP8) {
          dpp8_source(flags, lanes, half_mode, permuted + half * 32, a + half * 32);
        } else {
          lanes = dpp16_source(flags, lanes, half_mode, permuted + half * 32, a + half * 32);
        }
        writes |= Mask{lanes} << (half * 32);
      }
      const uint32_t *source = permuted;
      return rdna_binary_selection<Width, Legacy, Maximum, PropagateNaN>(
          flags, writes, uint32_t(modifiers), d, source, b, status, numeric);
    }
  }
  flags = value_flags;
  if (int error = numeric(flags, Mask{0}, modifiers, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!qualified) {
    if (flags & RJ_INTERNAL_ARITH_STRICT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    return numeric(flags, exec, modifiers, d, a, b, nullptr);
  }
  if (exec && !status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const unsigned scale =
      (modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
  uint32_t causes = 0;
  if (!(modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
      (!Legacy || (!scale && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)))) {
    for (Mask active = exec; active; active &= active - 1) {
      const int lane = __builtin_ctzll(active);
      const auto x = selection_operand<Width>(a, lane, modifiers, 0);
      const auto y = selection_operand<Width>(b, lane, modifiers, 1);
      const auto cx = classify_input<Width>(x), cy = classify_input<Width>(y);
      causes |= pair_causes(cx, cy, 1, flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
      if constexpr (!Legacy) {
        if (scale && scale < 3 &&
            selection_overflows<Width, Maximum, PropagateNaN>(x, y, cx, cy, scale)) {
          causes |= RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW;
        }
      }
    }
  }
  const int error = numeric(flags, exec, modifiers, d, a, b, nullptr);
  if (!error && exec) {
    *status |= causes;
  }
  return error;
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
