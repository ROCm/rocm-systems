// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/input_status.h"
#include "common/validation.h"
#include "fp/float_output.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

template <int Width>
auto selection_operand(const uint32_t *const *source, int lane, uint64_t modifiers, int operand) {
  using F = IeeeFormat<Width>;
  typename F::Bits raw = source[0][lane];
  if constexpr (Width == 16) {
    raw = uint16_t(raw >> ((modifiers & (RJ_ARITH_ALU_HIGH_A << operand)) ? 16 : 0));
  } else if constexpr (Width == 64) {
    raw |= uint64_t(source[1][lane]) << 32;
  }
  if (modifiers & (RJ_ARITH_ALU_ABS_A << operand)) {
    raw &= F::sign - 1;
  }
  return raw ^ (modifiers & (RJ_ARITH_ALU_NEG_A << operand) ? F::sign : 0);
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
    return !PropagateNaN && (large_a || large_b);
  }
  const auto ordered = [](typename F::Bits raw) {
    return (raw & F::sign) ? (F::sign - 1) - (raw & (F::sign - 1)) : raw | F::sign;
  };
  const bool select_a = Maximum ? ordered(a) > ordered(b) : ordered(a) < ordered(b);
  return select_a ? large_a : large_b;
}

template <int Width, bool Legacy, bool Maximum, bool PropagateNaN, typename Mask, typename Numeric>
int rdna_binary_selection(uint64_t flags, Mask exec, uint64_t modifiers, uint32_t *const *d,
                          const uint32_t *const *a, const uint32_t *const *b, uint32_t *status,
                          Numeric numeric) {
  const bool ordinary = !(modifiers >> 32) && !(modifiers & RJ_ARITH_ALU_SDWA);
  flags = resolve_compatibility(flags, status && ordinary
                                           ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                           : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (!reports_fp_status(flags)) {
    return numeric(flags, exec, modifiers, d, a, b, nullptr);
  }
  flags = without_fp_status(flags);
  if (int error = numeric(flags, Mask{0}, modifiers, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!ordinary) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  const unsigned scale = (modifiers & RJ_ARITH_ALU_OMOD_MASK) >> RJ_ARITH_ALU_OMOD_SHIFT;
  uint32_t causes = 0;
  if (!(modifiers & RJ_ARITH_ALU_CLAMP) &&
      (!Legacy || (!scale && (flags & RJ_ARITH_FP_DX10_CLAMP_OFF)))) {
    for (Mask active = exec; active; active &= active - 1) {
      const int lane = __builtin_ctzll(active);
      const auto x = selection_operand<Width>(a, lane, modifiers, 0);
      const auto y = selection_operand<Width>(b, lane, modifiers, 1);
      const auto cx = classify_input<Width>(x), cy = classify_input<Width>(y);
      causes |= pair_causes(cx, cy, 1, flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS);
      if constexpr (!Legacy) {
        if (scale && scale < 3 &&
            selection_overflows<Width, Maximum, PropagateNaN>(x, y, cx, cy, scale)) {
          causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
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
