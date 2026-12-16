// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// x86 SIMD vector empirical square-root/reciprocal-square-root evaluation and scalar repair.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/bits.h"
#include "math/rsq_model.h"
#include "math/sqrt_model.h"
#include "math/x86_64/trans_exact_x86_64.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::root_simd {

using trans_simd::U4;
#if defined(__AVX512F__)
using trans_simd::U8;
#endif
using trans_simd::choose;
using trans_simd::load;
using trans_simd::mul32;
using trans_simd::store;

// Select the requested polynomial coefficient field for each reduced input.
template <bool Reciprocal, typename V> V coefficient(V index, int field) {
  if constexpr (Reciprocal && sizeof(V) == 32) {
    // Eight AVX2 register tables cost more than one gather for these 64 entries.
    auto words = _mm256_i64gather_epi32(
        reinterpret_cast<const int *>(detail::rsq::coefficients[field]), (__m256i)index, 4);
    return (U4)_mm256_cvtepu32_epi64(words);
  } else if constexpr (Reciprocal) {
    V lo = trans_simd::lookup32(index, detail::rsq::coefficients[field]);
    V hi = trans_simd::lookup32(index, detail::rsq::coefficients[field] + 32);
    return choose((V)(index >= 32ULL), hi, lo);
  } else {
    return trans_simd::lookup32(index, detail::sqrt::coefficients[field]);
  }
}

// Collect vector lane predicates into a scalar bit mask.
inline uint32_t bits(U4 mask) { return _mm256_movemask_pd(_mm256_castsi256_pd((__m256i)mask)); }
#if defined(__AVX512F__)
// Collect vector lane predicates into a scalar bit mask.
inline uint32_t bits(U8 mask) { return _mm512_movepi64_mask((__m512i)mask); }
#endif

// Arithmetic right shift expressed with unsigned lanes, including on AVX2.
template <typename V> V signed_shift(V value, int shift) {
  return (value >> shift) | ((V)((value >> 63) != 0ULL) << (64 - shift));
}

static_assert([] {
  for (int bucket = 0; bucket < 512; ++bucket) {
    int count = detail::kAmdgpuRsqCorrectionOffsets[bucket + 1] -
                detail::kAmdgpuRsqCorrectionOffsets[bucket];
    if (count > 32) {
      return false;
    }
  }
  return true;
}());

// Cold residual repair for square-root lanes within 1/2048 ULP of a midpoint.
[[gnu::noinline]] inline trans_simd::Words
repair_sqrt_cold(trans_simd::Words indices, trans_simd::Words values, uint32_t repair_mask) {
  uint32_t idx_arr[trans_simd::kWordLanes], val_arr[trans_simd::kWordLanes];
  std::memcpy(idx_arr, &indices, sizeof(idx_arr));
  std::memcpy(val_arr, &values, sizeof(val_arr));
  while (repair_mask) {
    int lane = __builtin_ctz(repair_mask);
    repair_mask &= repair_mask - 1;
    val_arr[lane] = detail::amdgpu_sqrt_correct(idx_arr[lane], val_arr[lane]);
  }
  std::memcpy(&values, val_arr, sizeof(val_arr));
  return values;
}

// Unsigned-shift translation of the inherited SQRT stages, avoiding 64-bit
// arithmetic right shifts that AVX2 lacks.
[[gnu::always_inline]] inline trans_simd::Vec64 sqrt_half_sum(trans_simd::Vec64 index,
                                                              trans_simd::Vec64 constant,
                                                              trans_simd::Vec64 linear,
                                                              trans_simd::Vec64 packed) {
  using Vec64 = trans_simd::Vec64;
  Vec64 fraction = index & 0x7ffffULL;
  Vec64 product = mul32(linear, fraction);
  Vec64 bias = (1ULL << 15) + ((product >> 40) << 15);
  linear = (product + bias) >> 17;
  Vec64 sq_in = fraction & ~3ULL;
  Vec64 square = mul32(sq_in, sq_in) >> 14;
  // For nonnegative t = cubic*fraction, floor((256 - t) / 1024) == -floor((t + 767) / 1024).
  Vec64 cf = mul32(packed >> 16, fraction);
  Vec64 inner = ((packed & 0xffffULL) << 8) - ((cf + 767ULL) >> 10);
  Vec64 quadratic = mul32(inner, square);
  // Same unsigned identity for floor((2^22 - q) / 2^23) and 2*floor((2^23 - q) / 2^24).
  Vec64 qbig = quadratic >> 47;
  Vec64 mag_neg = ((quadratic + ((1ULL << 22) - 1ULL) + (qbig << 22)) >> 23) & ~qbig;
  return (constant << 22) + (linear << 19) - (mag_neg << 12);
}

// Compute bit-exact roots/reciprocal roots and return requested FP causes from active
// lanes only.
template <bool Reciprocal, typename V>
uint32_t run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
             bool quiet_snan, bool reporting) {
  using trans_simd::kWordLanes;
  using trans_simd::Vec64;
  using trans_simd::Words;
  static_assert(sizeof(V) == sizeof(Vec64));
  uint32_t invalid = 0;
  for (int base = 0; base < 32; base += kWordLanes) {
    Words input = trans_simd::w_load(a + base);
    if (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A)) [[unlikely]] {
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        input &= 0x7fffffffU;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        input ^= 0x80000000U;
      }
    }
    Words sign = input & 0x80000000U;
    Words mag = input & 0x7fffffffU;
    if constexpr (!Reciprocal) {
      if (reporting) [[unlikely]] {
        invalid |= trans_simd::w_movemask((Words)(sign != 0U) & (Words)(mag != 0U) &
                                          (Words)(mag <= 0x7f800000U))
                   << base;
      }
    }
    Words index = (input ^ 0x800000U) & 0xffffffU;
    Words values;
#if defined(__AVX512F__)
    __mmask16 ordinary = _mm512_cmpge_epu32_mask((__m512i)input, _mm512_set1_epi32(0x800000)) &
                         _mm512_cmplt_epu32_mask((__m512i)input, _mm512_set1_epi32(0x7f800000));
#else
    Words ordinary = (Words)(input >= 0x800000U) & (Words)(input < 0x7f800000U);
#endif
    if constexpr (Reciprocal) {
      Words seg = index >> 18;
      Words c0 = trans_simd::w_lookup64(seg, detail::rsq::coefficients[0]);
      Words c1 = trans_simd::w_lookup64(seg, detail::rsq::coefficients[1]);
      Words c2 = trans_simd::w_lookup64(seg, detail::rsq::coefficients[2]);

      Vec64 even_sum = trans_simd::reciprocal_poly_sum<true>(
          (Vec64)index & 0xffffffULL, (Vec64)c0 & 0xffffffffULL, (Vec64)c1 & 0xffffffffULL,
          (Vec64)c2 & 0xffffffffULL);
      Vec64 odd_sum = trans_simd::reciprocal_poly_sum<true>((Vec64)index >> 32, (Vec64)c0 >> 32,
                                                            (Vec64)c1 >> 32, (Vec64)c2 >> 32);

      values = 0x3e800000U + trans_simd::w_merge((even_sum + 64ULL) >> 7, (odd_sum + 64ULL) >> 7);
      Words rem = trans_simd::w_merge(even_sum & 127ULL, odd_sum & 127ULL);
      // Exhaustive checks across all 2^24 indices prove every RSQ correction
      // and single-multiply boundary delta lies in rem in [60, 67].
#if defined(__AVX512F__)
      uint32_t near_mask =
          ordinary & _mm512_cmple_epu32_mask(
                         _mm512_and_si512(_mm512_sub_epi32((__m512i)rem, _mm512_set1_epi32(60)),
                                          _mm512_set1_epi32(127)),
                         _mm512_set1_epi32(7));
#else
      uint32_t near_mask = trans_simd::w_movemask(ordinary & (Words)(((rem - 60U) & 127U) <= 7U));
#endif
      if (near_mask) [[unlikely]] {
        values = trans_simd::repair_rcp_rsq_cold<true>(index, values, near_mask,
                                                       detail::kAmdgpuRsqCorrectionOffsets,
                                                       detail::kAmdgpuRsqCorrections);
      }
    } else {
      Words seg = index >> 19;
      Words c0 = trans_simd::w_lookup32(seg, detail::sqrt::coefficients[0]);
      Words c1 = trans_simd::w_lookup32(seg, detail::sqrt::coefficients[1]);
      Words c2 = trans_simd::w_lookup32(seg, detail::sqrt::coefficients[2]);

      Vec64 even_sum = sqrt_half_sum((Vec64)index & 0xffffffULL, (Vec64)c0 & 0xffffffffULL,
                                     (Vec64)c1 & 0xffffffffULL, (Vec64)c2 & 0xffffffffULL);
      Vec64 odd_sum =
          sqrt_half_sum((Vec64)index >> 32, (Vec64)c0 >> 32, (Vec64)c1 >> 32, (Vec64)c2 >> 32);

      Vec64 even_val = (even_sum + 0x7fffffULL + ((even_sum >> 24) & 1ULL)) >> 24;
      Vec64 odd_val = (odd_sum + 0x7fffffULL + ((odd_sum >> 24) & 1ULL)) >> 24;
      values = 0x3f800000U + trans_simd::w_merge(even_val, odd_val);
      Words rem = trans_simd::w_merge(even_sum & 0xffffffULL, odd_sum & 0xffffffULL);
#if defined(__AVX512F__)
      uint32_t repair_mask =
          ordinary & _mm512_cmple_epu32_mask(
                         _mm512_sub_epi32((__m512i)rem, _mm512_set1_epi32(0x800000 - 8192)),
                         _mm512_set1_epi32(16384));
#else
      uint32_t repair_mask =
          trans_simd::w_movemask(ordinary & (Words)((rem - (0x800000U - 8192U)) <= 16384U));
#endif
      if (repair_mask) [[unlikely]] {
        values = repair_sqrt_cold(index, values, repair_mask);
      }
    }
    Words half_exp = (((mag >> 23) + 1U) >> 1) - 64U;
    Words exp = Reciprocal ? ((values >> 23) - half_exp) : ((values >> 23) + half_exp);
    values = (exp << 23) | (values & 0x7fffffU);

#if defined(__AVX512F__)
    __m512i v = (__m512i)values;
    __m512i m = (__m512i)mag;
    __m512i s = (__m512i)sign;
    v = _mm512_mask_mov_epi32(v, _mm512_cmpeq_epi32_mask(m, _mm512_set1_epi32(0x7f800000)),
                              Reciprocal ? _mm512_setzero_si512() : (__m512i)input);
    v = _mm512_mask_mov_epi32(v, _mm512_test_epi32_mask(s, s), _mm512_set1_epi32(int(0xffc00000U)));
    v = _mm512_mask_mov_epi32(v, _mm512_cmplt_epu32_mask(m, _mm512_set1_epi32(0x800000)),
                              Reciprocal ? _mm512_or_si512(s, _mm512_set1_epi32(0x7f800000)) : s);
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(m, _mm512_set1_epi32(0x7f800000));
    if (is_nan) [[unlikely]] {
      v = _mm512_mask_mov_epi32(
          v, is_nan, _mm512_or_si512((__m512i)input, _mm512_set1_epi32(quiet_snan ? 0x400000 : 0)));
    }
    Words value = (Words)v;
#else
    Words zero{};
    Words value = values;
    value = trans_simd::w_choose((Words)(mag == 0x7f800000U), Reciprocal ? zero : input, value);
    value = trans_simd::w_choose((Words)(sign != 0U), zero + 0xffc00000U, value);
    value = trans_simd::w_choose((Words)(mag < 0x800000U), Reciprocal ? sign | 0x7f800000U : sign,
                                 value);
    value = trans_simd::w_choose((Words)(mag > 0x7f800000U),
                                 input | uint32_t(quiet_snan ? 0x400000U : 0U), value);
#endif
    trans_simd::w_masked_store(d + base, value, exec_mask >> base);
  }
  trans_simd::finish_wave_output(d, exec_mask, flags, mode);
  return (invalid & exec_mask) ? 1U : 0U;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::root_simd
