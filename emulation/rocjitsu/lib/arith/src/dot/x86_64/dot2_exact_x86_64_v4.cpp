// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 bit-exact FP16/BF16 DOT2 vector execution and masked result stores.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "dot/gfx1030_dot2.h"
#include "dot/x86_64/dot2_exact.h"
#include "dot/x86_64/dot2_exact_x86_64.h"

namespace rocjitsu::arith {
namespace {

inline __m512d two_sum_v4(__m512d a, __m512d b, __m512d &err) {
  const __m512d s = _mm512_add_pd(a, b);
  const __m512d v = _mm512_sub_pd(s, a);
  err = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, v)), _mm512_sub_pd(b, v));
  return s;
}

inline __m256i dot2_gfx1030_8lanes_v4(__m256 a0f, __m256 b0f, __m256 a1f, __m256 b1f, __m256 cf) {
  const __m512d p0 = _mm512_mul_pd(_mm512_cvtps_pd(a0f), _mm512_cvtps_pd(b0f));
  const __m512d p1 = _mm512_mul_pd(_mm512_cvtps_pd(a1f), _mm512_cvtps_pd(b1f));
  const __m512d cd = _mm512_cvtps_pd(cf);
  __m512d e0, e1, e2, err1;
  const __m512d s0 = two_sum_v4(p0, p1, e0);
  const __m512d hi = two_sum_v4(s0, cd, e1);
  const __m512d lo = two_sum_v4(e0, e1, e2);
  const __m512d r = two_sum_v4(hi, lo, err1);
  const __m512d err = _mm512_add_pd(err1, e2);

  __m512i rb = _mm512_castpd_si512(r);
  const __m512i eb = _mm512_castpd_si512(err);
  const __mmask8 is_mid = _mm512_cmpeq_epi64_mask(
      _mm512_and_si512(rb, _mm512_set1_epi64(0x1fffffffLL)), _mm512_set1_epi64(0x10000000LL));
  const __mmask8 err_nz = _mm512_cmp_pd_mask(err, _mm512_setzero_pd(), _CMP_NEQ_OQ);
  const __mmask8 nudge = __mmask8(is_mid & err_nz);
  const __mmask8 opp_sign = _mm512_movepi64_mask(_mm512_xor_si512(rb, eb));
  const __m512i delta =
      _mm512_mask_mov_epi64(_mm512_set1_epi64(1), opp_sign, _mm512_set1_epi64(-1));
  rb = _mm512_mask_add_epi64(rb, nudge, rb, delta);

  const __m256i res = _mm256_castps_si256(_mm512_cvtpd_ps(_mm512_castsi512_pd(rb)));
  const __mmask8 is_zero = _mm256_cmpeq_epi32_mask(
      _mm256_and_si256(res, _mm256_set1_epi32(0x7fffffff)), _mm256_setzero_si256());
  // An exact zero implies hi == 0 with the IEEE sum sign; see gfx1030_dot2_f32.
  const __m256i zero = _mm256_and_si256(_mm256_castps_si256(_mm512_cvtpd_ps(hi)),
                                        _mm256_set1_epi32(int32_t(0x80000000U)));
  return _mm256_mask_mov_epi32(res, is_zero, zero);
}

inline __m512 widen_f16_v4(__m512i halves) {
  return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(halves));
}

} // namespace

// Evaluate dot2 exact for the caller-selected operation. Preserve destination lanes outside
// exec_mask.
// Requires the named CPU features and validated instruction controls.
void dot2_exact_x86_64_v4(bool bf16, bool gfx11, uint32_t exec_mask, uint32_t instruction_flags,
                          uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  if (bf16) {
    if (gfx11) {
      exact_dot::dot2<true, true, __m512i>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      exact_dot::dot2<true, false, __m512i>(exec_mask, instruction_flags, d, a, b, c);
    }
  } else {
    if (gfx11) {
      exact_dot::dot2<false, true, __m512i>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      exact_dot::dot2<false, false, __m512i>(exec_mask, instruction_flags, d, a, b, c);
    }
  }
}

void dot2_gfx1030_exact_x86_64_v4(uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d,
                                  const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  const int a0_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_A_HIGH ? 16 : 0;
  const int b0_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_B_HIGH ? 16 : 0;
  const int a1_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_A_LOW ? 0 : 16;
  const int b1_shift = instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_B_LOW ? 0 : 16;
  auto half = [](__m512i words, int shift, uint32_t negate) -> __m512i {
    __m512i h = _mm512_and_si512(_mm512_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                                 _mm512_set1_epi32(0xffff));
    return negate ? _mm512_xor_si512(h, _mm512_set1_epi32(0x8000)) : h;
  };
  const __m512i abs_c_mask =
      _mm512_set1_epi32(instruction_flags & RJ_INTERNAL_ARITH_DOT_ABS_C ? 0x7fffffff : -1);
  const __m512i neg_c_mask =
      _mm512_set1_epi32(instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_C ? INT32_MIN : 0);
  const __m512i mag_f16 = _mm512_set1_epi32(0x7fff);
  const __m512i max_fin_f16 = _mm512_set1_epi32(0x7bff);
  const __m512i mag_f32 = _mm512_set1_epi32(0x7fffffff);
  const __m512i max_fin_f32 = _mm512_set1_epi32(0x7f7fffff);
  const __m512i exp_f32 = _mm512_set1_epi32(0x7f800000);

  for (int lane = 0; lane < 32; lane += 16) {
    const __m512i va = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(a + lane));
    const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(b + lane));
    const __m512i vc = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(c + lane));

    const __m512i a0 = half(va, a0_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_LO_A);
    const __m512i b0 = half(vb, b0_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_LO_B);
    const __m512i a1 = half(va, a1_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_HI_A);
    const __m512i b1 = half(vb, b1_shift, instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_HI_B);
    const __m512i acc = _mm512_xor_si512(_mm512_and_si512(vc, abs_c_mask), neg_c_mask);

    __mmask16 bad = _mm512_cmpgt_epi32_mask(_mm512_and_si512(a0, mag_f16), max_fin_f16) |
                    _mm512_cmpgt_epi32_mask(_mm512_and_si512(b0, mag_f16), max_fin_f16) |
                    _mm512_cmpgt_epi32_mask(_mm512_and_si512(a1, mag_f16), max_fin_f16) |
                    _mm512_cmpgt_epi32_mask(_mm512_and_si512(b1, mag_f16), max_fin_f16) |
                    _mm512_cmpgt_epi32_mask(_mm512_and_si512(acc, mag_f32), max_fin_f32);

    const __mmask16 fin = __mmask16(~bad);
    const __mmask16 c_normal =
        _mm512_cmpneq_epi32_mask(_mm512_and_si512(acc, exp_f32), _mm512_setzero_si512());
    const __m512 a0f = widen_f16_v4(_mm512_maskz_mov_epi32(fin, a0));
    const __m512 b0f = widen_f16_v4(_mm512_maskz_mov_epi32(fin, b0));
    const __m512 a1f = widen_f16_v4(_mm512_maskz_mov_epi32(fin, a1));
    const __m512 b1f = widen_f16_v4(_mm512_maskz_mov_epi32(fin, b1));
    const __m512i acc_flushed =
        _mm512_mask_and_epi32(acc, __mmask16(~c_normal), acc, _mm512_set1_epi32(INT32_MIN));
    const __m512 cf = _mm512_castsi512_ps(_mm512_maskz_mov_epi32(fin, acc_flushed));

    const __m256i lo8 = dot2_gfx1030_8lanes_v4(
        _mm512_castps512_ps256(a0f), _mm512_castps512_ps256(b0f), _mm512_castps512_ps256(a1f),
        _mm512_castps512_ps256(b1f), _mm512_castps512_ps256(cf));
    const __m256i hi8 =
        dot2_gfx1030_8lanes_v4(_mm512_extractf32x8_ps(a0f, 1), _mm512_extractf32x8_ps(b0f, 1),
                               _mm512_extractf32x8_ps(a1f, 1), _mm512_extractf32x8_ps(b1f, 1),
                               _mm512_extractf32x8_ps(cf, 1));
    __m512i result = _mm512_inserti64x4(_mm512_castsi256_si512(lo8), hi8, 1);

    if (bad) {
      alignas(64) uint32_t a0s[16], b0s[16], a1s[16], b1s[16], accs[16], vals[16];
      _mm512_store_si512(a0s, a0);
      _mm512_store_si512(b0s, b0);
      _mm512_store_si512(a1s, a1);
      _mm512_store_si512(b1s, b1);
      _mm512_store_si512(accs, acc);
      _mm512_store_si512(vals, result);
      for (int i = 0; i < 16; ++i) {
        if ((bad >> i) & 1) {
          vals[i] = gfx1030_dot2_special(uint16_t(a0s[i]), uint16_t(b0s[i]), uint16_t(a1s[i]),
                                         uint16_t(b1s[i]), accs[i]);
        }
      }
      result = _mm512_load_si512(vals);
    }

    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), result);
  }
}

} // namespace rocjitsu::arith
