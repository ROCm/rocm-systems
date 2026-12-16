// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Vector evaluation of the inherited LOG2 fixed-point polynomial.
// Ordinary inputs stay in SIMD; the narrow near-one cancellation band repairs cold.
#pragma once

#include "math/log_model.h"
#include "math/x86_64/trans_exact_x86_64.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <cstring>
#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::log_simd {
using namespace trans_simd;

using SVec64 [[gnu::vector_size(sizeof(Vec64))]] = int64_t;

inline constexpr CoefficientsSoA kCoefficientsSoa =
    transpose_coefficients(detail::log::coefficients);

// Cold scalar repair for inputs strictly inside the near-one cancellation band
// (0x3f7c0000, 0x3f840000) \ {0x3f800000}.
[[gnu::noinline]] inline Words near_one_cold(Words inputs, Words values, uint32_t mask) {
  uint32_t in_arr[kWordLanes], val_arr[kWordLanes];
  std::memcpy(in_arr, &inputs, sizeof(in_arr));
  std::memcpy(val_arr, &values, sizeof(val_arr));
  while (mask) {
    int lane = __builtin_ctz(mask);
    mask &= mask - 1;
    uint32_t bits = in_arr[lane];
    val_arr[lane] = bits < 0x3f800000U ? detail::log::near_one_negative(bits)
                                       : detail::log::near_one_positive(bits);
  }
  std::memcpy(&values, val_arr, sizeof(val_arr));
  return values;
}

// Evaluate ordinary log2_f32 for half of a 32-bit lane vector.
[[gnu::always_inline]] inline Vec64 half_ordinary(Vec64 bits, Vec64 c0, Vec64 c1, Vec64 c2,
                                                  Vec64 c3) {
  Vec64 zero{};
  Vec64 frac = bits & 0x3ffffULL;
  Vec64 lin = mul32(c1, frac) >> 16;
  Vec64 inner_raw = (c2 << 22) - mul32(c3, frac * 2ULL + 1ULL);
  Vec64 inner = (inner_raw + 0x1fffffULL + ((inner_raw >> 22) & 1ULL)) >> 22;
  Vec64 square = mul32(frac, frac) >> 12;
  Vec64 product = mul32(inner, square);
  Vec64 qbig = product >> 47;
  Vec64 p23 = product >> 23;
  Vec64 qbit = (p23 ^ ((p23 ^ (p23 >> 1)) & (zero - qbig))) & 1ULL;
  Vec64 quad = ((product + 0x3fffffULL + (qbig << 22) + qbit) >> 23) & ~qbig;

  SVec64 exp = (SVec64)(bits >> 23) - 127LL;
  SVec64 fixed = (exp << 35) + (SVec64)(((c0 + lin) << 5) - quad);
  Vec64 neg_mask = (Vec64)(fixed < 0);
  Vec64 mag = choose(neg_mask, (Vec64)(-fixed), (Vec64)fixed);

#if defined(__AVX512F__)
  Vec64 leading = 63ULL - (Vec64)_mm512_lzcnt_epi64((__m512i)mag);
#else
  // Ordinary inputs outside (0.984375, 1.015625) satisfy mag in [2^29, 2^42],
  // so (mag >> 19) is positive and fits in 23 bits (exact in FP32 regardless of rounding).
  __m256 flt = _mm256_cvtepi32_ps((__m256i)(mag >> 19));
  Vec64 leading = (((Vec64)_mm256_castps_si256(flt) & 0x7f800000ULL) >> 23) - (127ULL - 19ULL);
#endif
  Vec64 shift = leading - 23ULL;
  Vec64 round_bias = neg_mask & (((zero + 1ULL) << shift) - 1ULL);
  Vec64 mant = (mag + round_bias) >> shift;
  Vec64 carry = (Vec64)(mant == (1ULL << 24));
  mant = choose(carry, mant >> 1, mant);
  leading += (carry & 1ULL);
  return (neg_mask & 0x80000000ULL) | ((leading + (127ULL - 35ULL)) << 23) | (mant & 0x7fffffULL);
}

// Compute bit-exact LOG2 with modifiers and guest denormal rules; preserve inactive lanes.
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
    Words mag = input & 0x7fffffffU;
    Words near_one = (Words)(input >= 0x3f7c0000U) & (Words)(input < 0x3f840000U) &
                     (Words)(input != 0x3f800000U);
    Words ordinary = (Words)(input >= 0x00800000U) & (Words)(input < 0x7f800000U) &
                     (Words)(input != 0x3f800000U) & ~near_one;
    Words safe = w_choose(ordinary, input, Words{} + 0x40000000U);

    Words frac = safe & 0x3ffffU;
    Words idx = (safe >> 18) & 31U;
    Words is32 = (Words)(idx == 1U) & (Words)(frac >= 0x20000U);
    Words c0 = w_choose(is32, Words{} + detail::log::coefficients[32].constant,
                        w_lookup32(idx, kCoefficientsSoa.constant));
    Words c1 = w_choose(is32, Words{} + detail::log::coefficients[32].linear,
                        w_lookup32(idx, kCoefficientsSoa.linear));
    Words c2 = w_choose(is32, Words{} + detail::log::coefficients[32].quadratic,
                        w_lookup32(idx, kCoefficientsSoa.quadratic));
    Words c3 = w_choose(is32, Words{} + detail::log::coefficients[32].cubic,
                        w_lookup32(idx, kCoefficientsSoa.cubic));

    Vec64 even_r = half_ordinary((Vec64)safe & 0xffffffffULL, (Vec64)c0 & 0xffffffffULL,
                                 (Vec64)c1 & 0xffffffffULL, (Vec64)c2 & 0xffffffffULL,
                                 (Vec64)c3 & 0xffffffffULL);
    Vec64 odd_r = half_ordinary((Vec64)safe >> 32, (Vec64)c0 >> 32, (Vec64)c1 >> 32,
                                (Vec64)c2 >> 32, (Vec64)c3 >> 32);
    Words value = w_merge(even_r, odd_r);

    value = w_choose((Words)(input == 0x3f800000U), Words{}, value);
    value = w_choose((Words)(mag == 0x7f800000U), Words{} + 0x7f800000U, value);
    value = w_choose((Words)((input & 0x80000000U) != 0U), Words{} + 0xffc00000U, value);
    value = w_choose((Words)(mag < 0x00800000U), Words{} + 0xff800000U, value);
    value =
        w_choose((Words)(mag > 0x7f800000U), input | uint32_t(quiet_snan ? 0x400000U : 0U), value);

    uint32_t near_mask = w_movemask(near_one);
    if (near_mask) [[unlikely]] {
      value = near_one_cold(input, value, near_mask);
    }
    // Flush subnormals before OMOD/CLAMP to match unary_exact_output.
    value = w_choose((Words)((value & 0x7f800000U) == 0U), value & 0x80000000U, value);
    w_masked_store(d + base, value, exec_mask >> base);
  }
  finish_wave_output(d, exec_mask, flags, mode);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::log_simd
