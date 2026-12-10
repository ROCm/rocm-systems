// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/isa.h"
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
  return (invalid & active ? RJ_ARITH_EXCEPTION_INVALID : 0) |
         (!flush && (denormal & active) ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0);
}

inline uint32_t pair_causes(InputClasses a, InputClasses b, uint32_t active, bool flush,
                            bool signaling = false) {
  return input_causes(signaling ? a.nan | b.nan : a.snan | b.snan,
                      a.finite & b.finite & (a.denormal | b.denormal), active, flush);
}

inline uint32_t frexp_causes(InputClasses a, uint32_t active, bool flush) {
  return input_causes(a.snan | a.infinity, a.denormal, active, flush);
}

inline uint32_t median_causes(InputClasses a, InputClasses b, InputClasses c, uint32_t active,
                              bool flush) {
  return input_causes(a.snan | b.snan | c.snan,
                      a.finite & b.finite & c.finite & (a.denormal | b.denormal | c.denormal),
                      active, flush);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
