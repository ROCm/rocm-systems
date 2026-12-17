// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 FP16/FP32 narrowing to FP8/BF8 with nearest or seeded stochastic rounding.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "conversion/x86_64/fp8_narrow_x86_64_v4.h"
#include "conversion/fp8_narrow_impl.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <immintrin.h>
#include <stdint.h>
#include <type_traits>

namespace rocjitsu::arith {

namespace {

__m512i narrow_e4m3(__m512i raw, bool saturate, int saturated_infinity = 127) {
  const __m512i magnitude = _mm512_and_si512(raw, _mm512_set1_epi32(0x7fffffff));
  const __m512i one = _mm512_set1_epi32(1);
  const __m512i round_bit = _mm512_and_si512(_mm512_srli_epi32(magnitude, 20), one);
  const __m512i biased =
      _mm512_add_epi32(_mm512_add_epi32(magnitude, _mm512_set1_epi32(0x7ffff)), round_bit);
  const __m512i normal =
      _mm512_sub_epi32(_mm512_srli_epi32(biased, 20), _mm512_set1_epi32((127 - 7) << 3));
  const __mmask16 tiny = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x3c800000));
  // The FP32 spacing at 2^14 is 2^-9, the E4M3 subnormal spacing.
  // Embedded round-to-nearest and SAE preserve the caller's FP state.
  const __m512 f_offset = _mm512_set1_ps(16384.0f);
  const __m512 small = _mm512_maskz_add_round_ps(tiny, _mm512_castsi512_ps(magnitude), f_offset,
                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512i code = _mm512_mask_sub_epi32(normal, tiny, _mm512_castps_si512(small),
                                       _mm512_castps_si512(f_offset));
  const __m512i infinity = _mm512_set1_epi32(0x7f800000);
  const __m512i max = _mm512_set1_epi32(127);
  const __m512i max_finite = _mm512_set1_epi32(126);
  const __m512i limit =
      saturate ? _mm512_mask_mov_epi32(max_finite, _mm512_cmpeq_epi32_mask(magnitude, infinity),
                                       _mm512_set1_epi32(saturated_infinity))
               : max;
  const __m512i sign = _mm512_and_si512(_mm512_srli_epi32(raw, 24), _mm512_set1_epi32(128));
  code = _mm512_or_si512(sign, _mm512_min_epu32(code, limit));
  return _mm512_mask_mov_epi32(code, _mm512_cmpgt_epi32_mask(magnitude, infinity),
                               _mm512_set1_epi32(255));
}

} // namespace

// Narrow FP16/FP32 to FP8/BF8. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <bool Bf8, bool Stochastic, bool Half, bool Gfx12PackedFp8>
void fp8_narrow_x86_64_v4(uint32_t exec_mask, uint32_t mode, bool saturate, uint32_t *d,
                          const uint32_t *a, const uint32_t *b, Fp8NarrowPolicy policy,
                          bool flush_out, bool flush_in) {
  static_assert(!Gfx12PackedFp8 || (!Bf8 && !Stochastic && !Half));
  unsigned shift = Stochastic                            ? ((mode >> 16) & 3) * 8
                   : mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16
                                                         : 0;
  auto count = _mm_cvtsi32_si128(int(shift));
  uint32_t selected_bits = (Stochastic ? 255U : 65535U) << shift;
  auto selected = _mm512_set1_epi32(int(selected_bits));
  auto keep_a = _mm512_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_ABS_A ? INT32_MAX : -1);
  auto flip_a = _mm512_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? INT32_MIN : 0);
  auto keep_b = _mm512_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_ABS_B ? INT32_MAX : -1);
  auto flip_b = _mm512_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_NEG_B ? INT32_MIN : 0);
  const auto narrow = [&](__m512i raw, __m512i seed, auto gfx1250) {
    if constexpr (Gfx12PackedFp8) {
      // gfx1250 saturates infinities like finite overflow.
      return narrow_e4m3(raw, saturate, decltype(gfx1250)::value ? 126 : 127);
    } else {
      return x86_64_v4::fp8_narrow_detail::narrow<Bf8, Stochastic>(raw, seed, saturate, policy,
                                                                   flush_out);
    }
  };
  // gfx1250 gets its own loop so other policies keep their code. Under FP16_OVFL it turns
  // infinities into the largest finite input, which the shared rules saturate. FP16 sources flush
  // subnormals under flush_in and round stochastically at FP16 width (only the seed's top bits).
  auto flush_bits = _mm512_set1_epi32(flush_in ? 0x8000 : 0xffff);
  auto seed_keep = _mm512_set1_epi32(int(~0U << (22 + (Bf8 ? 2 : 3))));
  const __mmask16 saturating = saturate ? 0xffff : 0;
  auto finite = [&](__m512i raw) {
    auto magnitude = _mm512_and_si512(raw, _mm512_set1_epi32(0x7fffffff));
    auto infinity =
        _mm512_mask_cmpeq_epi32_mask(saturating, magnitude, _mm512_set1_epi32(0x7f800000));
    return _mm512_mask_sub_epi32(raw, infinity, raw, _mm512_set1_epi32(1));
  };
  auto run = [&](auto gfx1250) __attribute__((always_inline)) {
    for (int lane = 0; lane < 32; lane += 16) {
      auto av = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(a + lane));
      __m512i bv;
      if constexpr (Half && !Stochastic) {
        bv = _mm512_setzero_si512();
      } else {
        bv = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(b + lane));
      }
      if constexpr (Half) {
        // Native half widening may quiet NaNs; narrowing only depends on their sign.
        auto widen = [&](__m512i raw) {
          if constexpr (gfx1250) {
            auto subnormal = _mm512_testn_epi32_mask(raw, _mm512_set1_epi32(0x7c00));
            raw = _mm512_mask_and_epi32(raw, subnormal, raw, flush_bits);
          }
          return _mm512_castps_si512(_mm512_cvtph_ps(_mm512_cvtepi32_epi16(raw)));
        };
        if constexpr (!Stochastic) {
          bv = widen(_mm512_srli_epi32(av, 16));
        }
        if (Stochastic && (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A)) {
          av = _mm512_srli_epi32(av, 16);
        }
        av = widen(av);
        if constexpr (Stochastic && gfx1250) {
          bv = _mm512_and_si512(bv, seed_keep);
        }
      }
      auto old = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(d + lane));
      av = _mm512_xor_si512(_mm512_and_si512(av, keep_a), flip_a);
      if constexpr (gfx1250 && !Gfx12PackedFp8) {
        av = finite(av);
      }
      auto value = narrow(av, bv, gfx1250);
      if constexpr (!Stochastic) {
        bv = _mm512_xor_si512(_mm512_and_si512(bv, keep_b), flip_b);
        if constexpr (gfx1250 && !Gfx12PackedFp8) {
          bv = finite(bv);
        }
        auto high = narrow(bv, _mm512_setzero_si512(), gfx1250);
        value = _mm512_or_si512(value, _mm512_slli_epi32(high, 8));
      }
      value = _mm512_or_si512(_mm512_andnot_si512(selected, old), _mm512_sll_epi32(value, count));
      _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), value);
    }
  };
  if (policy == Fp8NarrowPolicy::Gfx1250) {
    run(std::true_type{});
  } else {
    run(std::false_type{});
  }
}

template void fp8_narrow_x86_64_v4<false, false, false, true>(uint32_t, uint32_t, bool, uint32_t *,
                                                              const uint32_t *, const uint32_t *,
                                                              Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<false, false, false>(uint32_t, uint32_t, bool, uint32_t *,
                                                        const uint32_t *, const uint32_t *,
                                                        Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<false, false, true>(uint32_t, uint32_t, bool, uint32_t *,
                                                       const uint32_t *, const uint32_t *,
                                                       Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<false, true, false>(uint32_t, uint32_t, bool, uint32_t *,
                                                       const uint32_t *, const uint32_t *,
                                                       Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<false, true, true>(uint32_t, uint32_t, bool, uint32_t *,
                                                      const uint32_t *, const uint32_t *,
                                                      Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<true, false, false>(uint32_t, uint32_t, bool, uint32_t *,
                                                       const uint32_t *, const uint32_t *,
                                                       Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<true, false, true>(uint32_t, uint32_t, bool, uint32_t *,
                                                      const uint32_t *, const uint32_t *,
                                                      Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<true, true, false>(uint32_t, uint32_t, bool, uint32_t *,
                                                      const uint32_t *, const uint32_t *,
                                                      Fp8NarrowPolicy, bool, bool);

template void fp8_narrow_x86_64_v4<true, true, true>(uint32_t, uint32_t, bool, uint32_t *,
                                                     const uint32_t *, const uint32_t *,
                                                     Fp8NarrowPolicy, bool, bool);

} // namespace rocjitsu::arith
