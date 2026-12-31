// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 directed interpolation: exact FP64 products and compensated sums locate
// the correct side of the nearest FP32 result, without changing host controls.
#include "common/validation.h"
#include "fp/mixed_fma_control.h"
#include "graphics/interp_gfx10.h"
#include <immintrin.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {
// Decode four coefficient/coordinate words and apply source modifiers and flushing.
static __m128 input(const uint32_t *source, uint64_t flags, uint32_t mode) {
  auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(source));
  const bool half = mode & RJ_INTERNAL_ARITH_MIX_F16_A;
  if (half) {
    bits = _mm_and_si128(_mm_srli_epi32(bits, mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0),
                         _mm_set1_epi32(0xffff));
    if (mixed_fma_flush_input(flags, mode)) {
      const auto tiny =
          _mm_cmplt_epi32(_mm_and_si128(bits, _mm_set1_epi32(0x7fff)), _mm_set1_epi32(0x400));
      bits = _mm_blendv_epi8(bits, _mm_and_si128(bits, _mm_set1_epi32(0x8000)), tiny);
    }
    bits = _mm_castps_si128(_mm_cvtph_ps(_mm_packus_epi32(bits, bits)));
  } else if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
    const auto tiny = _mm_cmplt_epi32(_mm_and_si128(bits, _mm_set1_epi32(0x7fffffff)),
                                      _mm_set1_epi32(0x00800000));
    bits = _mm_blendv_epi8(bits, _mm_and_si128(bits, _mm_set1_epi32(INT32_MIN)), tiny);
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    bits = _mm_and_si128(bits, _mm_set1_epi32(INT32_MAX));
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    bits = _mm_xor_si128(bits, _mm_set1_epi32(INT32_MIN));
  }
  return _mm_castsi128_ps(bits);
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE

namespace rocjitsu::arith {
// Implement the directed interpolation contract declared in graphics/interp_gfx10.h.
uint32_t interp_gfx10_directed_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c) {
  uint32_t repair = 0;
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  for (int lane = 0; lane < 32; lane += 4) {
    auto x = input(a + lane, flags, mode), y = input(b + lane, flags, mode >> 1),
         z = input(c + lane, flags, mode >> 2);
    auto product = _mm256_mul_pd(_mm256_cvtps_pd(x), _mm256_cvtps_pd(y));
    auto addend = _mm256_cvtps_pd(z);
    auto sum = _mm256_add_pd(product, addend);
    auto virtual_addend = _mm256_sub_pd(sum, product);
    auto residual = _mm256_add_pd(_mm256_sub_pd(product, _mm256_sub_pd(sum, virtual_addend)),
                                  _mm256_sub_pd(addend, virtual_addend));
    auto nearest = _mm256_cvtpd_ps(sum);
    auto back = _mm256_cvtps_pd(nearest);
    auto same = _mm256_cmp_pd(back, sum, _CMP_EQ_OQ);
    auto below =
        _mm256_or_pd(_mm256_cmp_pd(back, sum, _CMP_LT_OQ),
                     _mm256_and_pd(same, _mm256_cmp_pd(residual, _mm256_setzero_pd(), _CMP_GT_OQ)));
    auto above =
        _mm256_or_pd(_mm256_cmp_pd(back, sum, _CMP_GT_OQ),
                     _mm256_and_pd(same, _mm256_cmp_pd(residual, _mm256_setzero_pd(), _CMP_LT_OQ)));
    auto negative = _mm256_cmp_pd(sum, _mm256_setzero_pd(), _CMP_LT_OQ);
    auto adjust = rounding == 1   ? below
                  : rounding == 2 ? above
                                  : _mm256_blendv_pd(above, below, negative);
    auto mask64 = _mm256_castpd_si256(adjust);
    auto packed = _mm256_permutevar8x32_epi32(mask64, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    auto mask = _mm256_castsi256_si128(packed);
    auto bits = _mm_castps_si128(nearest);
    auto sign = _mm_srai_epi32(bits, 31);
    auto delta = _mm_or_si128(sign, _mm_set1_epi32(1));
    if (rounding == 2) {
      delta = _mm_sub_epi32(_mm_setzero_si128(), delta);
    }
    if (rounding == 3) {
      delta = _mm_set1_epi32(-1);
    }
    bits = _mm_add_epi32(bits, _mm_and_si128(mask, delta));
    // Repair exceptional inputs, cancellation and the underflow/overflow boundaries.
    auto magnitude = _mm_and_si128(bits, _mm_set1_epi32(INT32_MAX));
    auto bad = _mm_or_si128(_mm_cmpgt_epi32(_mm_set1_epi32(0x00800001), magnitude),
                            _mm_cmpgt_epi32(magnitude, _mm_set1_epi32(0x7f7ffffe)));
    const auto any_nonfinite = [&](auto value) {
      return _mm_cmpgt_epi32(_mm_and_si128(_mm_castps_si128(value), _mm_set1_epi32(INT32_MAX)),
                             _mm_set1_epi32(0x7f7fffff));
    };
    bad = _mm_or_si128(
        bad, _mm_or_si128(any_nonfinite(x), _mm_or_si128(any_nonfinite(y), any_nonfinite(z))));
    repair |= uint32_t(_mm_movemask_ps(_mm_castsi128_ps(bad))) << lane;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(d + lane), bits);
  }
  return repair & exec_mask;
}

// Compute RDNA1 (gfx1010) unfused multiply-round-add with unconditional input,
// product, and result denormal flushing; repair nonfinite (and boundary directed)
// lanes via the scalar reference.
uint32_t interp_gfx1010_unfused_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                          uint32_t *d, const uint32_t *a, const uint32_t *b,
                                          const uint32_t *c) {
  uint32_t repair = 0;
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  if (rounding == 0) {
    const auto abs_mask = _mm256_set1_epi32(INT32_MAX);
    const auto sign_mask = _mm256_set1_epi32(INT32_MIN);
    const auto min_norm = _mm256_set1_epi32(0x00800000);
    const auto max_finite = _mm256_set1_epi32(0x7f7fffff);
    const auto flush8 = [&](__m256i bits) -> __m256i {
      auto tiny = _mm256_cmpgt_epi32(min_norm, _mm256_and_si256(bits, abs_mask));
      return _mm256_blendv_epi8(bits, _mm256_and_si256(bits, sign_mask), tiny);
    };
    for (int lane = 0; lane < 32; lane += 8) {
      const auto read = [&](const uint32_t *src, uint32_t signs) {
        const auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src));
        const auto keep = _mm256_set1_epi32((signs & RJ_INTERNAL_ARITH_ALU_ABS_A) ? INT32_MAX : -1);
        const auto flip = _mm256_set1_epi32((signs & RJ_INTERNAL_ARITH_ALU_NEG_A) ? INT32_MIN : 0);
        return flush8(_mm256_xor_si256(_mm256_and_si256(bits, keep), flip));
      };
      const auto va = read(a + lane, mode);
      const auto vb = read(b + lane, mode >> 1);
      const auto vc = read(c + lane, mode >> 2);
      auto largest = _mm256_max_epi32(
          _mm256_and_si256(va, abs_mask),
          _mm256_max_epi32(_mm256_and_si256(vb, abs_mask), _mm256_and_si256(vc, abs_mask)));
      auto bad = _mm256_cmpgt_epi32(largest, max_finite);
      __m256i product = flush8(
          _mm256_castps_si256(_mm256_mul_ps(_mm256_castsi256_ps(va), _mm256_castsi256_ps(vb))));
      // Host subnormal rounding can promote a tiny product to min-normal.
      // Recompute that boundary with the gfx1010 unbounded-exponent rule.
      bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(product, abs_mask), min_norm));
      __m256i sum = flush8(_mm256_castps_si256(
          _mm256_add_ps(_mm256_castsi256_ps(product), _mm256_castsi256_ps(vc))));
      repair |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(bad))) << lane;
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + lane), sum);
    }
    return repair & exec_mask;
  }

  const auto abs_mask = _mm_set1_epi32(INT32_MAX);
  const auto sign_mask = _mm_set1_epi32(INT32_MIN);
  const auto min_norm = _mm_set1_epi32(0x00800000);
  const auto flush4 = [&](__m128i bits) -> __m128i {
    auto tiny = _mm_cmplt_epi32(_mm_and_si128(bits, abs_mask), min_norm);
    return _mm_blendv_epi8(bits, _mm_and_si128(bits, sign_mask), tiny);
  };
  const auto directed_narrow = [&](__m256d sum, __m256d residual, __m128i &bad) -> __m128i {
    auto nearest = _mm256_cvtpd_ps(sum);
    auto back = _mm256_cvtps_pd(nearest);
    auto same = _mm256_cmp_pd(back, sum, _CMP_EQ_OQ);
    auto below =
        _mm256_or_pd(_mm256_cmp_pd(back, sum, _CMP_LT_OQ),
                     _mm256_and_pd(same, _mm256_cmp_pd(residual, _mm256_setzero_pd(), _CMP_GT_OQ)));
    auto above =
        _mm256_or_pd(_mm256_cmp_pd(back, sum, _CMP_GT_OQ),
                     _mm256_and_pd(same, _mm256_cmp_pd(residual, _mm256_setzero_pd(), _CMP_LT_OQ)));
    auto negative = _mm256_cmp_pd(sum, _mm256_setzero_pd(), _CMP_LT_OQ);
    auto adjust = rounding == 1   ? below
                  : rounding == 2 ? above
                                  : _mm256_blendv_pd(above, below, negative);
    auto packed = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(adjust),
                                              _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    auto mask = _mm256_castsi256_si128(packed);
    auto bits = _mm_castps_si128(nearest);
    auto sign = _mm_srai_epi32(bits, 31);
    auto delta = _mm_or_si128(sign, _mm_set1_epi32(1));
    if (rounding == 2) {
      delta = _mm_sub_epi32(_mm_setzero_si128(), delta);
    }
    if (rounding == 3) {
      delta = _mm_set1_epi32(-1);
    }
    bits = _mm_add_epi32(bits, _mm_and_si128(mask, delta));
    auto magnitude = _mm_and_si128(bits, abs_mask);
    bad = _mm_or_si128(bad, _mm_or_si128(_mm_cmpgt_epi32(_mm_set1_epi32(0x00800001), magnitude),
                                         _mm_cmpgt_epi32(magnitude, _mm_set1_epi32(0x7f7ffffe))));
    return bits;
  };
  for (int lane = 0; lane < 32; lane += 4) {
    const auto read = [&](const uint32_t *src, uint32_t signs) {
      const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
      const auto keep = _mm_set1_epi32((signs & RJ_INTERNAL_ARITH_ALU_ABS_A) ? INT32_MAX : -1);
      const auto flip = _mm_set1_epi32((signs & RJ_INTERNAL_ARITH_ALU_NEG_A) ? INT32_MIN : 0);
      return flush4(_mm_xor_si128(_mm_and_si128(bits, keep), flip));
    };
    const auto va = read(a + lane, mode);
    const auto vb = read(b + lane, mode >> 1);
    const auto vc = read(c + lane, mode >> 2);
    const auto nonfinite = [&](__m128i bits) {
      return _mm_cmpgt_epi32(_mm_and_si128(bits, abs_mask), _mm_set1_epi32(0x7f7fffff));
    };
    auto bad = _mm_or_si128(nonfinite(va), _mm_or_si128(nonfinite(vb), nonfinite(vc)));
    auto prod_pd =
        _mm256_mul_pd(_mm256_cvtps_pd(_mm_castsi128_ps(va)), _mm256_cvtps_pd(_mm_castsi128_ps(vb)));
    __m128i product = directed_narrow(prod_pd, _mm256_setzero_pd(), bad);
    auto p_pd = _mm256_cvtps_pd(_mm_castsi128_ps(product));
    auto c_pd = _mm256_cvtps_pd(_mm_castsi128_ps(vc));
    auto sum_pd = _mm256_add_pd(p_pd, c_pd);
    auto virtual_addend = _mm256_sub_pd(sum_pd, p_pd);
    auto res_pd = _mm256_add_pd(_mm256_sub_pd(p_pd, _mm256_sub_pd(sum_pd, virtual_addend)),
                                _mm256_sub_pd(c_pd, virtual_addend));
    __m128i bits = directed_narrow(sum_pd, res_pd, bad);
    repair |= uint32_t(_mm_movemask_ps(_mm_castsi128_ps(bad))) << lane;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(d + lane), bits);
  }
  return repair & exec_mask;
}
} // namespace rocjitsu::arith
