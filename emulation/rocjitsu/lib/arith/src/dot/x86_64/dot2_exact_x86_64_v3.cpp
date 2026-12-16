// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 bit-exact FP16/BF16 DOT2 vector execution and masked result stores.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "dot/gfx1030_dot2.h"
#include "dot/x86_64/dot2_exact.h"
#include "dot/x86_64/dot2_exact_x86_64.h"

namespace rocjitsu::arith {
namespace {

inline __m256d two_sum_v3(__m256d a, __m256d b, __m256d &err) {
  const __m256d s = _mm256_add_pd(a, b);
  const __m256d v = _mm256_sub_pd(s, a);
  err = _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, v)), _mm256_sub_pd(b, v));
  return s;
}

inline __m128i dot2_gfx1030_4lanes_v3(__m128 a0f, __m128 b0f, __m128 a1f, __m128 b1f, __m128 cf) {
  const __m256d p0 = _mm256_mul_pd(_mm256_cvtps_pd(a0f), _mm256_cvtps_pd(b0f));
  const __m256d p1 = _mm256_mul_pd(_mm256_cvtps_pd(a1f), _mm256_cvtps_pd(b1f));
  const __m256d cd = _mm256_cvtps_pd(cf);
  __m256d e0, e1, e2, err1;
  const __m256d s0 = two_sum_v3(p0, p1, e0);
  const __m256d hi = two_sum_v3(s0, cd, e1);
  const __m256d lo = two_sum_v3(e0, e1, e2);
  const __m256d r = two_sum_v3(hi, lo, err1);
  const __m256d err = _mm256_add_pd(err1, e2);

  __m256i rb = _mm256_castpd_si256(r);
  const __m256i eb = _mm256_castpd_si256(err);
  const __m256i is_mid = _mm256_cmpeq_epi64(_mm256_and_si256(rb, _mm256_set1_epi64x(0x1fffffffLL)),
                                            _mm256_set1_epi64x(0x10000000LL));
  const __m256i err_nz = _mm256_castpd_si256(_mm256_cmp_pd(err, _mm256_setzero_pd(), _CMP_NEQ_OQ));
  const __m256i nudge_mask = _mm256_and_si256(is_mid, err_nz);
  // opp_sign is -1 when sign(r) != sign(err), else 0; opp_sign | 1 yields -1 or +1.
  const __m256i opp_sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), _mm256_xor_si256(rb, eb));
  const __m256i delta = _mm256_or_si256(opp_sign, _mm256_set1_epi64x(1));
  rb = _mm256_add_epi64(rb, _mm256_and_si256(nudge_mask, delta));

  const __m128i res = _mm_castps_si128(_mm256_cvtpd_ps(_mm256_castsi256_pd(rb)));
  const __m128i is_zero =
      _mm_cmpeq_epi32(_mm_and_si128(res, _mm_set1_epi32(0x7fffffff)), _mm_setzero_si128());
  // An exact zero implies hi == 0 with the IEEE sum sign; see gfx1030_dot2_f32.
  const __m128i zero =
      _mm_and_si128(_mm_castps_si128(_mm256_cvtpd_ps(hi)), _mm_set1_epi32(int32_t(0x80000000U)));
  return _mm_blendv_epi8(res, zero, is_zero);
}

inline __m256 widen_f16_v3(__m256i halves) {
  return _mm256_cvtph_ps(
      _mm_packus_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1)));
}

} // namespace

// Evaluate dot2 exact for the caller-selected operation. Preserve destination lanes outside
// exec_mask.
// Requires the named CPU features and validated instruction controls.
void dot2_exact_x86_64_v3(bool bf16, bool gfx11, uint32_t exec_mask, uint32_t instruction_flags,
                          uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  if (bf16) {
    if (gfx11) {
      exact_dot::dot2<true, true, __m256i>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      exact_dot::dot2<true, false, __m256i>(exec_mask, instruction_flags, d, a, b, c);
    }
  } else {
    if (gfx11) {
      exact_dot::dot2<false, true, __m256i>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      exact_dot::dot2<false, false, __m256i>(exec_mask, instruction_flags, d, a, b, c);
    }
  }
}

void dot2_gfx1030_exact_x86_64_v3(uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d,
                                  const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  const int a0_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_A_HIGH ? 16 : 0;
  const int b0_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_B_HIGH ? 16 : 0;
  const int a1_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_A_LOW ? 0 : 16;
  const int b1_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_B_LOW ? 0 : 16;
  auto half = [](__m256i words, int shift, uint32_t negate) -> __m256i {
    __m256i h = _mm256_and_si256(_mm256_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                                 _mm256_set1_epi32(0xffff));
    return negate ? _mm256_xor_si256(h, _mm256_set1_epi32(0x8000)) : h;
  };
  const __m256i abs_c_mask =
      _mm256_set1_epi32(instruction_flags & RJ_INTERNAL_ARITH_DOT_ABS_C ? 0x7fffffff : -1);
  const __m256i neg_c_mask =
      _mm256_set1_epi32(instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_C ? INT32_MIN : 0);
  const __m256i mag_f16 = _mm256_set1_epi32(0x7fff);
  const __m256i max_fin_f16 = _mm256_set1_epi32(0x7bff);
  const __m256i mag_f32 = _mm256_set1_epi32(0x7fffffff);
  const __m256i max_fin_f32 = _mm256_set1_epi32(0x7f7fffff);
  const __m256i exp_f32 = _mm256_set1_epi32(0x7f800000);

  for (int lane = 0; lane < 32; lane += 8) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + lane));

    const __m256i a0 = half(va, a0_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_LO_A);
    const __m256i b0 = half(vb, b0_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_LO_B);
    const __m256i a1 = half(va, a1_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_HI_A);
    const __m256i b1 = half(vb, b1_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_HI_B);
    const __m256i acc = _mm256_xor_si256(_mm256_and_si256(vc, abs_c_mask), neg_c_mask);

    __m256i bad = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_and_si256(a0, mag_f16), max_fin_f16),
                        _mm256_cmpgt_epi32(_mm256_and_si256(b0, mag_f16), max_fin_f16)),
        _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_and_si256(a1, mag_f16), max_fin_f16),
                        _mm256_cmpgt_epi32(_mm256_and_si256(b1, mag_f16), max_fin_f16)));
    bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(_mm256_and_si256(acc, mag_f32), max_fin_f32));

    // Zero non-finite lanes and flush subnormal FP32 accumulators to a signed zero.
    const __m256i c_sub = _mm256_and_si256(
        _mm256_cmpeq_epi32(_mm256_and_si256(acc, exp_f32), _mm256_setzero_si256()), mag_f32);
    const __m256 a0f = widen_f16_v3(_mm256_andnot_si256(bad, a0));
    const __m256 b0f = widen_f16_v3(_mm256_andnot_si256(bad, b0));
    const __m256 a1f = widen_f16_v3(_mm256_andnot_si256(bad, a1));
    const __m256 b1f = widen_f16_v3(_mm256_andnot_si256(bad, b1));
    const __m256 cf = _mm256_castsi256_ps(_mm256_andnot_si256(_mm256_or_si256(bad, c_sub), acc));

    const __m128i lo4 = dot2_gfx1030_4lanes_v3(
        _mm256_castps256_ps128(a0f), _mm256_castps256_ps128(b0f), _mm256_castps256_ps128(a1f),
        _mm256_castps256_ps128(b1f), _mm256_castps256_ps128(cf));
    const __m128i hi4 = dot2_gfx1030_4lanes_v3(
        _mm256_extractf128_ps(a0f, 1), _mm256_extractf128_ps(b0f, 1), _mm256_extractf128_ps(a1f, 1),
        _mm256_extractf128_ps(b1f, 1), _mm256_extractf128_ps(cf, 1));
    __m256i result = _mm256_inserti128_si256(_mm256_castsi128_si256(lo4), hi4, 1);

    const int exceptional = _mm256_movemask_ps(_mm256_castsi256_ps(bad));
    if (exceptional) {
      alignas(32) uint32_t a0s[8], b0s[8], a1s[8], b1s[8], accs[8], vals[8];
      _mm256_store_si256(reinterpret_cast<__m256i *>(a0s), a0);
      _mm256_store_si256(reinterpret_cast<__m256i *>(b0s), b0);
      _mm256_store_si256(reinterpret_cast<__m256i *>(a1s), a1);
      _mm256_store_si256(reinterpret_cast<__m256i *>(b1s), b1);
      _mm256_store_si256(reinterpret_cast<__m256i *>(accs), acc);
      _mm256_store_si256(reinterpret_cast<__m256i *>(vals), result);
      for (int i = 0; i < 8; ++i) {
        if ((exceptional >> i) & 1) {
          vals[i] = gfx1030_dot2_special(uint16_t(a0s[i]), uint16_t(b0s[i]), uint16_t(a1s[i]),
                                         uint16_t(b1s[i]), accs[i]);
        }
      }
      result = _mm256_load_si256(reinterpret_cast<const __m256i *>(vals));
    }

    exact_dot::masked_store(d + lane, exec_mask >> lane, result);
  }
}

} // namespace rocjitsu::arith
