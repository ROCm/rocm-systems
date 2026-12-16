// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/isa.h"
#include "fp/float_output.h"
#include "rj_arith/detail/rj_arith_common.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Each bit describes one lane. Scalar operations use bit zero.
struct InputClasses {
  uint32_t nan, snan, finite, denormal, infinity;
};

template <int Bits> struct ScalarInputLanes {
  using V = uint64_t;
  static V set(V bits) { return bits; }
  static V band(V x, V y) { return x & y; }
  static bool gt(V x, V y) { return x > y; }
  static bool eq(V x, V y) { return x == y; }
  static uint32_t mask(bool lane) { return lane; }
};

template <int Bits, typename L = ScalarInputLanes<Bits>>
inline InputClasses classify_input(typename L::V v) {
  constexpr uint64_t mag = (1ULL << (Bits - 1)) - 1;
  constexpr uint64_t inf = Bits == 16 ? 0x7c00 : Bits == 32 ? 0x7f800000 : 0x7ff0000000000000ULL;
  constexpr uint64_t quiet = (mag - inf + 1) >> 1;
  const auto a = L::band(v, L::set(mag));
  const auto nan = L::mask(L::gt(a, L::set(inf)));
  return {nan, nan & L::mask(L::eq(L::band(a, L::set(quiet)), L::set(0))),
          L::mask(L::gt(L::set(inf), a)),
          L::mask(L::gt(L::set(quiet << 1), a)) & ~L::mask(L::eq(a, L::set(0))),
          L::mask(L::eq(a, L::set(inf)))};
}

inline uint32_t input_causes(uint32_t invalid, uint32_t denormal, uint32_t active, bool flush) {
  return (invalid & active ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0) |
         (!flush && (denormal & active) ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0);
}

inline uint32_t pair_causes(InputClasses a, InputClasses b, uint32_t active, bool flush,
                            bool signaling = false) {
  return input_causes(signaling ? a.nan | b.nan : a.snan | b.snan,
                      a.finite & b.finite & (a.denormal | b.denormal), active, flush);
}

// Scaling follows the unmodified numeric selection. A signaling source takes
// precedence over output overflow even if a number-preferring operation returns a number.
template <int Width>
inline uint32_t selection_scale_causes(uint64_t selected, unsigned scale, uint32_t active) {
  using F = IeeeFormat<Width>;
  if (!scale || scale == 3) {
    return 0;
  }
  const uint64_t mag = selected & uint64_t(F::sign - 1);
  const uint64_t threshold = F::infinity - (typename F::Bits(scale) << F::fraction);
  const bool overflow = mag > threshold - 1 && uint64_t(F::infinity) > mag;
  return (overflow && (active & 1)) ? RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW : 0;
}

inline uint32_t frexp_causes(InputClasses a, uint32_t active, bool flush) {
  return input_causes(a.snan | a.infinity, a.denormal, active, flush);
}

// At multiplication overflow thresholds an integral-rounding operand is already integral.
template <int Bits>
inline uint32_t integral_causes(uint64_t raw, uint32_t active, uint64_t flags, uint32_t mode) {
  auto c = classify_input<Bits>(raw);
  uint32_t causes =
      input_causes(c.snan, c.denormal, active, flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
  if constexpr (Bits != 16) {
    unsigned scale = (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
    causes |= selection_scale_causes<Bits>(raw, scale, active);
  }
  return causes;
}

inline uint32_t median_causes(InputClasses a, InputClasses b, InputClasses c, uint32_t active,
                              bool flush) {
  return input_causes(a.snan | b.snan | c.snan,
                      a.finite & b.finite & c.finite & (a.denormal | b.denormal | c.denormal),
                      active, flush);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
