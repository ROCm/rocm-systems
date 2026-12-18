// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// x86 SIMD vector empirical reciprocal evaluation, corrections, and exceptional-lane repair.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/bits.h"
#include "math/rcp_model.h"
#include "math/x86_64/trans_exact_x86_64.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::rcp_simd {

using trans_simd::U4;
#if defined(__AVX512F__)
using trans_simd::U8;
#endif
using trans_simd::kWordLanes;
using trans_simd::SWords;
using trans_simd::Vec64;
using trans_simd::Words;

// Every inherited bucket fits in one AVX512 load or two AVX2 loads.
static_assert([] {
  for (int bucket = 0; bucket < 256; ++bucket) {
    int count = detail::kAmdgpuRcpCorrectionOffsets[bucket + 1] -
                detail::kAmdgpuRcpCorrectionOffsets[bucket];
    if (count > 32) {
      return false;
    }
  }
  return true;
}());

// Compute bit-exact reciprocals with modifiers and guest denormal rules; preserve
// inactive D lanes. Whole-wave D==A aliasing is safe per chunk because all lanes
// in a chunk are loaded before storing.
template <typename V>
void run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
         bool quiet_snan) {
  static_assert(sizeof(V) == sizeof(Vec64));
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
    Words mantissas = input & 0x7fffffU;
    Words seg = mantissas >> 18;
    Words c0 = trans_simd::w_lookup32(seg, detail::rcp_coefficients[0]);
    Words c1 = trans_simd::w_lookup32(seg, detail::rcp_coefficients[1]);
    Words c2 = trans_simd::w_lookup32(seg, detail::rcp_coefficients[2]);

    Vec64 even_sum = trans_simd::reciprocal_poly_sum<false>(
        (Vec64)mantissas & 0x7fffffULL, (Vec64)c0 & 0xffffffffULL, (Vec64)c1 & 0xffffffffULL,
        (Vec64)c2 & 0xffffffffULL);
    Vec64 odd_sum = trans_simd::reciprocal_poly_sum<false>((Vec64)mantissas >> 32, (Vec64)c0 >> 32,
                                                           (Vec64)c1 >> 32, (Vec64)c2 >> 32);

    Words values =
        0x3e800000U + trans_simd::w_merge((even_sum + 32ULL) >> 6, (odd_sum + 32ULL) >> 6);
    Words rem = trans_simd::w_merge(even_sum & 63ULL, odd_sum & 63ULL);

    // Exhaustive checks across all 2^23 normalized mantissas prove every
    // correction (and every single-multiply boundary delta) lies in rem in [30, 33].
#if defined(__AVX512F__)
    uint32_t near_mask = _mm512_cmple_epu32_mask(
        _mm512_and_si512(_mm512_sub_epi32((__m512i)rem, _mm512_set1_epi32(30)),
                         _mm512_set1_epi32(63)),
        _mm512_set1_epi32(3));
#else
    uint32_t near_mask = trans_simd::w_movemask((Words)(((rem - 30U) & 63U) <= 3U));
#endif
    if (near_mask) [[unlikely]] {
      values = trans_simd::repair_rcp_rsq_cold<false>(mantissas, values, near_mask,
                                                      detail::kAmdgpuRcpCorrectionOffsets,
                                                      detail::kAmdgpuRcpCorrections);
    }

#if defined(__AVX512F__)
    __m512i in_v = (__m512i)input;
    __m512i sign = _mm512_and_si512(in_v, _mm512_set1_epi32(INT32_MIN));
    __m512i mag = _mm512_and_si512(in_v, _mm512_set1_epi32(0x7fffffff));
    __m512i exp = _mm512_sub_epi32(
        _mm512_add_epi32(_mm512_srli_epi32((__m512i)values, 23), _mm512_set1_epi32(127)),
        _mm512_srli_epi32(mag, 23));
    __m512i val = _mm512_or_si512(
        sign, _mm512_or_si512(_mm512_slli_epi32(exp, 23),
                              _mm512_and_si512((__m512i)values, _mm512_set1_epi32(0x7fffff))));
    __m512i inf = _mm512_or_si512(sign, _mm512_set1_epi32(0x7f800000));
    val = _mm512_mask_mov_epi32(val, _mm512_cmpge_epi32_mask(exp, _mm512_set1_epi32(255)), inf);
    val = _mm512_mask_mov_epi32(val, _mm512_cmple_epi32_mask(exp, _mm512_setzero_si512()), sign);
    val =
        _mm512_mask_mov_epi32(val, _mm512_cmplt_epu32_mask(mag, _mm512_set1_epi32(0x800000)), inf);
    val = _mm512_mask_mov_epi32(val, _mm512_cmpeq_epi32_mask(mag, _mm512_set1_epi32(0x7f800000)),
                                sign);
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(mag, _mm512_set1_epi32(0x7f800000));
    if (is_nan) [[unlikely]] {
      val = _mm512_mask_mov_epi32(
          val, is_nan, _mm512_or_si512(in_v, _mm512_set1_epi32(quiet_snan ? 0x400000 : 0)));
    }
    Words value = (Words)val;
#else
    Words sign = input & 0x80000000U;
    Words magnitude = input & 0x7fffffffU;
    Words exp = (values >> 23) + 127U - (magnitude >> 23);
    Words value = sign | (exp << 23) | (values & 0x7fffffU);
    value = trans_simd::w_choose((Words)((SWords)exp >= 255), sign | 0x7f800000U, value);
    value = trans_simd::w_choose((Words)((SWords)exp <= 0), sign, value);
    value = trans_simd::w_choose((Words)(magnitude < 0x800000U), sign | 0x7f800000U, value);
    value = trans_simd::w_choose((Words)(magnitude == 0x7f800000U), sign, value);
    value = trans_simd::w_choose((Words)(magnitude > 0x7f800000U),
                                 input | uint32_t(quiet_snan ? 0x400000U : 0U), value);
#endif
    trans_simd::w_masked_store(d + base, value, exec_mask >> base);
  }
  trans_simd::finish_wave_output(d, exec_mask, flags, mode);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::rcp_simd
