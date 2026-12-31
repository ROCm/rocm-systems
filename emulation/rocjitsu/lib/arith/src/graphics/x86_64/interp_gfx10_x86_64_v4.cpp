// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 RDNA1 (gfx1010) unfused multiply-round-add with unconditional
// denormal flushing and instruction-local guest rounding.
#include "graphics/interp_gfx10.h"
#include "rj_arith/detail/rj_arith_common.h"
#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

template <int Round>
uint32_t unfused_v4(uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
                    const uint32_t *b, const uint32_t *c) {
  uint32_t repair = 0;
  const auto abs_mask = _mm512_set1_epi32(INT32_MAX);
  const auto sign_mask = _mm512_set1_epi32(INT32_MIN);
  const auto min_norm = _mm512_set1_epi32(0x00800000);
  const auto inf_bits = _mm512_set1_epi32(0x7f800000);
  const auto flush16 = [&](__m512i bits) -> __m512i {
    __mmask16 tiny = _mm512_cmplt_epu32_mask(_mm512_and_si512(bits, abs_mask), min_norm);
    return _mm512_mask_and_epi32(bits, tiny, bits, sign_mask);
  };
  for (int lane = 0; lane < 32; lane += 16) {
    const auto read = [&](const uint32_t *src, uint32_t signs) {
      const auto bits = _mm512_loadu_si512(src);
      const auto keep = _mm512_set1_epi32((signs & RJ_INTERNAL_ARITH_ALU_ABS_A) ? INT32_MAX : -1);
      const auto flip = _mm512_set1_epi32((signs & RJ_INTERNAL_ARITH_ALU_NEG_A) ? INT32_MIN : 0);
      return flush16(_mm512_xor_si512(_mm512_and_si512(bits, keep), flip));
    };
    const auto va = read(a + lane, mode);
    const auto vb = read(b + lane, mode >> 1);
    const auto vc = read(c + lane, mode >> 2);
    auto largest = _mm512_max_epu32(
        _mm512_and_si512(va, abs_mask),
        _mm512_max_epu32(_mm512_and_si512(vb, abs_mask), _mm512_and_si512(vc, abs_mask)));
    __mmask16 bad = _mm512_cmpge_epu32_mask(largest, inf_bits);
    __m512i product = flush16(_mm512_castps_si512(_mm512_mul_round_ps(
        _mm512_castsi512_ps(va), _mm512_castsi512_ps(vb), Round | _MM_FROUND_NO_EXC)));
    // Embedded rounding still uses the host subnormal range. Repair promotion
    // to min-normal using the gfx1010 unbounded-exponent product rule.
    bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(product, abs_mask), min_norm);
    __m512i sum = flush16(_mm512_castps_si512(_mm512_add_round_ps(
        _mm512_castsi512_ps(product), _mm512_castsi512_ps(vc), Round | _MM_FROUND_NO_EXC)));
    repair |= uint32_t(bad) << lane;
    _mm512_storeu_si512(d + lane, sum);
  }
  return repair & exec_mask;
}

} // namespace

uint32_t interp_gfx1010_unfused_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                          uint32_t *d, const uint32_t *a, const uint32_t *b,
                                          const uint32_t *c) {
  switch (unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24)) {
  case 1:
    return unfused_v4<_MM_FROUND_TO_POS_INF>(exec_mask, mode, d, a, b, c);
  case 2:
    return unfused_v4<_MM_FROUND_TO_NEG_INF>(exec_mask, mode, d, a, b, c);
  case 3:
    return unfused_v4<_MM_FROUND_TO_ZERO>(exec_mask, mode, d, a, b, c);
  default:
    return unfused_v4<_MM_FROUND_TO_NEAREST_INT>(exec_mask, mode, d, a, b, c);
  }
}

} // namespace rocjitsu::arith
