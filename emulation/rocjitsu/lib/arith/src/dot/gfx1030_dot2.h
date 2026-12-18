// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Empirical gfx1030 (RDNA2) FP16 DOT2 numerical model.
// Internal helpers shared by scalar and x86 SIMD backends; not part of the public C API.

#pragma once

#include "common/float_encoding.h"
#include "common/validation.h"

#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Handle non-finite inputs for gfx1030 V_DOT2_F32_F16 / V_DOT2C_F32_F16.
// Verified against RX 6800 XT (gfx1030) hardware captures across all 84 MODEs and IEEE=0/1:
//   - NaN priority: a0 > b0 > a1 > b1 > c, all taking precedence over 0*Inf and Inf-Inf.
//   - FP16 NaNs are widened to FP32 with sign/payload preserved and quiet bit set.
//   - FP32 accumulator NaNs retain sign/payload with quiet bit set.
//   - Invalid products (0*Inf) and Inf - Inf return canonical -qNaN (0xffc00000).
inline uint32_t gfx1030_dot2_special(uint16_t a0, uint16_t b0, uint16_t a1, uint16_t b1,
                                     uint32_t acc) {
  const auto is_f16_nan = [](uint16_t h) { return (h & 0x7fffU) > 0x7c00U; };
  const auto is_f16_inf = [](uint16_t h) { return (h & 0x7fffU) == 0x7c00U; };
  const auto is_f16_zero = [](uint16_t h) { return (h & 0x7fffU) == 0; };
  const auto widen_f16_nan = [](uint16_t h) {
    return (uint32_t(h & 0x8000U) << 16) | 0x7fc00000U | (uint32_t(h & 0x03ffU) << 13);
  };

  if (is_f16_nan(a0)) {
    return widen_f16_nan(a0);
  }
  if (is_f16_nan(b0)) {
    return widen_f16_nan(b0);
  }
  if (is_f16_nan(a1)) {
    return widen_f16_nan(a1);
  }
  if (is_f16_nan(b1)) {
    return widen_f16_nan(b1);
  }
  if ((acc & 0x7fffffffU) > 0x7f800000U) {
    return acc | 0x00400000U;
  }

  const bool inv0 = (is_f16_inf(a0) && is_f16_zero(b0)) || (is_f16_inf(b0) && is_f16_zero(a0));
  const bool inv1 = (is_f16_inf(a1) && is_f16_zero(b1)) || (is_f16_inf(b1) && is_f16_zero(a1));
  if (inv0 || inv1) {
    return 0xffc00000U;
  }

  bool pos_inf = false;
  bool neg_inf = false;
  if (is_f16_inf(a0) || is_f16_inf(b0)) {
    ((a0 ^ b0) & 0x8000U ? neg_inf : pos_inf) = true;
  }
  if (is_f16_inf(a1) || is_f16_inf(b1)) {
    ((a1 ^ b1) & 0x8000U ? neg_inf : pos_inf) = true;
  }
  if ((acc & 0x7fffffffU) == 0x7f800000U) {
    (acc & 0x80000000U ? neg_inf : pos_inf) = true;
  }
  if (pos_inf && neg_inf) {
    return 0xffc00000U;
  }
  return neg_inf ? 0xff800000U : 0x7f800000U;
}

// Compute the empirical gfx1030 FP32 result of a0*b0 + a1*b1 + acc.
// Subnormal FP32 accumulators are flushed to a same-signed zero on input; FP16 subnormal factors
// are preserved. Finite sums use exact infinite-precision single-rounded IEEE-754 RNE (including
// full sticky bit when |exp(dot) - exp(c)| >= 64) via error-free FP64 TwoSum and exact midpoint
// nudging. An exact zero keeps the IEEE RNE sign: -0.0 only when every term is -0.0.
inline uint32_t gfx1030_dot2_f32(uint16_t a0, uint16_t b0, uint16_t a1, uint16_t b1, uint32_t acc) {
  if ((a0 & 0x7fffU) >= 0x7c00U || (b0 & 0x7fffU) >= 0x7c00U || (a1 & 0x7fffU) >= 0x7c00U ||
      (b1 & 0x7fffU) >= 0x7c00U || (acc & 0x7fffffffU) >= 0x7f800000U) {
    return gfx1030_dot2_special(a0, b0, a1, b1, acc);
  }

  const double p0 = double(f16_to_float(a0)) * double(f16_to_float(b0));
  const double p1 = double(f16_to_float(a1)) * double(f16_to_float(b1));
  const double cd = double(as_float(((acc >> 23) & 0xffU) == 0 ? acc & 0x80000000U : acc));

  auto two_sum = [](double x, double y, double &err) -> double {
    const double s = x + y;
    const double v = s - x;
    err = (x - (s - v)) + (y - v);
    return s;
  };
  double e0, e1, e2, err1;
  const double s0 = two_sum(p0, p1, e0);
  const double hi = two_sum(s0, cd, e1);
  const double lo = two_sum(e0, e1, e2);
  const double r = two_sum(hi, lo, err1);
  // An exact zero implies hi == p0 + p1 + cd == 0, so its FP64 sign is the IEEE sum sign.
  if (r == 0.0) {
    return uint32_t(double_bits(hi) >> 32) & 0x80000000U;
  }
  const double err = err1 + e2;
  uint64_t rb = double_bits(r);
  // Nudge an exact FP32 midpoint in the direction of the nonzero residual to prevent double
  // rounding.
  if ((rb & 0x1fffffffULL) == 0x10000000ULL && err != 0.0) {
    const uint64_t eb = double_bits(err);
    rb += ((rb ^ eb) >> 63) == 0 ? 1ULL : ~0ULL;
  }
  const uint32_t res = as_bits(float(as_double(rb)));
  return (res & 0x7fffffffU) == 0 ? 0U : res;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
