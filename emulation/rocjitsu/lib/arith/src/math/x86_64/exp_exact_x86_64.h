// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Vector evaluation of the existing EXP fixed-point polynomial and its staged roundings.
// Reuses the scalar model's coefficients; special values stay on the vector path.
#pragma once

#include "math/exp_model.h"
#include "math/x86_64/trans_exact_x86_64.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exp_simd {
using namespace trans_simd;

inline constexpr CoefficientsSoA kCoefficientsSoa =
    transpose_coefficients(detail::exp::coefficients);

// Evaluate the staged fixed-point polynomial on half of a 32-bit lane vector.
[[gnu::always_inline]] inline Vec64 half_poly(Vec64 constant, Vec64 linear, Vec64 inner,
                                              Vec64 fraction) {
  Vec64 zero{};
  Vec64 lp = mul32(linear, fraction);
  Vec64 lbig = lp >> 47;
  Vec64 lp23 = lp >> 23;
  Vec64 lbit = (lp23 ^ ((lp23 ^ (lp23 >> 1)) & (zero - lbig))) & 1ULL;
  Vec64 lin = (lp + 0x3fffffULL + (lbig << 22) + lbit) >> 24;

  Vec64 coord = fraction >> 6;
  Vec64 square = mul32(coord, coord) >> 12;
  Vec64 product = mul32(inner, square);
  Vec64 qbig = product >> 47;
  Vec64 p23 = product >> 23;
  Vec64 qbit = (p23 ^ ((p23 ^ (p23 >> 1)) & (zero - qbig))) & 1ULL;
  Vec64 quad = ((product + 0x3fffffULL + (qbig << 22) + qbit) >> 23) & ~qbig;

  Vec64 sum = ((constant + lin) << 8) + quad;
  return (sum + 0xfffULL + ((sum >> 13) & 1ULL)) >> 13;
}

// Apply source/output modifiers and store active results directly per chunk.
template <typename V>
void run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
         bool quiet_snan) {
  static_assert(sizeof(V) == sizeof(Vec64));
  for (int base = 0; base < 32; base += kWordLanes) {
    Words input = w_load(a + base);
    if (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A)) [[unlikely]] {
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        input &= 0x7fffffffU;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        input ^= 0x80000000U;
      }
    }

    Words zero{}, magnitude = input & 0x7fffffffU;
    Words negative = (Words)((input & 0x80000000U) != 0U);
    Words safe = w_choose((Words)((magnitude >= 0x33800000U) & (magnitude < 0x43000000U)),
                          magnitude, zero + 0x3e800000U);
    Words exponent = safe >> 23;
    Words mantissa = (safe & 0x7fffffU) | 0x800000U;
    // Split the Q29 shift into low 29 fractional bits and the integer part
    // (mantissa >> (150 - exponent)). Ones-complement flips both parts cleanly.
    Words shift_l = w_choose((Words)(exponent >= 121U), exponent - 121U, zero);
    Words shift_r = w_choose((Words)(exponent < 121U), 121U - exponent, zero);
#if defined(__AVX512F__)
    Words abs_lo = ((Words)_mm512_srlv_epi32(_mm512_sllv_epi32((__m512i)mantissa, (__m512i)shift_l),
                                             (__m512i)shift_r)) &
                   0x1fffffffU;
    Words abs_hi = (Words)_mm512_srlv_epi32((__m512i)mantissa, (__m512i)(150U - exponent));
#else
    Words abs_lo = ((Words)_mm256_srlv_epi32(_mm256_sllv_epi32((__m256i)mantissa, (__m256i)shift_l),
                                             (__m256i)shift_r)) &
                   0x1fffffffU;
    Words abs_hi = (Words)_mm256_srlv_epi32((__m256i)mantissa, (__m256i)(150U - exponent));
#endif
    Words phase_lo = (abs_lo ^ negative) & 0x1fffffffU;
    Words phase_hi = abs_hi ^ negative;
    Words fraction = phase_lo & 0xffffffU;
    Words index = phase_lo >> 24;

    Words c0 = w_lookup32(index, kCoefficientsSoa.constant);
    Words c1 = w_lookup32(index, kCoefficientsSoa.linear);
    Words c2 = w_lookup32(index, kCoefficientsSoa.quadratic);
    Words c3 = w_lookup32(index, kCoefficientsSoa.cubic);

    // (quadratic << 7) + cubic * (fraction >> 6) fits in 31 unsigned bits.
    Words inner_raw = (c2 << 7) + c3 * (fraction >> 6);
    Words inner = (inner_raw + 63U + ((inner_raw >> 7) & 1U)) >> 7;

    Vec64 even_r = half_poly((Vec64)c0 & 0xffffffffULL, (Vec64)c1 & 0xffffffffULL,
                             (Vec64)inner & 0xffffffffULL, (Vec64)fraction & 0xffffffffULL);
    Vec64 odd_r =
        half_poly((Vec64)c0 >> 32, (Vec64)c1 >> 32, (Vec64)inner >> 32, (Vec64)fraction >> 32);

    Words value = ((phase_hi + 126U) << 23) + w_merge(even_r, odd_r);
    value = w_choose((Words)(magnitude < 0x33800000U), zero + 0x3f800000U, value);
    value = w_choose(negative & (Words)(magnitude > 0x42fc0000U), zero, value);
    value = w_choose(~negative & (Words)(magnitude >= 0x43000000U), zero + 0x7f800000U, value);
    value = w_choose((Words)(magnitude > 0x7f800000U),
                     input | uint32_t(quiet_snan ? 0x400000U : 0U), value);
    // The scalar output stage flushes before OMOD, even if the polynomial rounded tiny.
    value = w_choose((Words)((value & 0x7f800000U) == 0U), value & 0x80000000U, value);
    w_masked_store(d + base, value, exec_mask >> base);
  }
  finish_wave_output(d, exec_mask, flags, mode);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exp_simd
