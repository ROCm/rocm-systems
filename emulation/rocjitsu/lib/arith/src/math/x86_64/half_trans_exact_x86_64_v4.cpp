// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 exact FP16 transcendental execution (RCP, RSQ, SQRT, EXP, LOG).
// Exhaustive 65,536-input verification proves EVEX-rounded FP32 div/sqrt and
// exp2_loose/log2_loose match the captured exact FP16 models on every finite
// input except one EXP magnitude (0x11c5), repaired inline before modifiers.

#include "common/x86_64/half_x86_64_v4.h"
#include "math/half_unary.h"
#include "math/x86_64/unary_loose_x86_64_v4.h"
#include "rj_arith/detail/rj_arith_math.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

namespace {

// Out-of-line post-pass for half OMOD/CLAMP. Keeping it outside the main loop
// stops the modifier constants from staying live across the arithmetic and
// spilling on the common unmodified call.
template <Unary Op>
[[gnu::noinline]] void apply_half_output_cold(uint32_t *d, uint32_t exec_mask, uint64_t flags,
                                              uint32_t mode) {
  const int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const bool saturate = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
  const unsigned omod = (mode >> 6) & 3;
  const __m512i mask_abs16 = _mm512_set1_epi32(0x7fff);
  const __m512i mask_sign16 = _mm512_set1_epi32(0x8000);
  for (int lane = 0; lane < 32; lane += 16) {
    __m512i old = _mm512_loadu_si512(d + lane);
    __m512i value = _mm512_and_si512(_mm512_srl_epi32(old, _mm_cvtsi32_si128(d_shift)),
                                     _mm512_set1_epi32(0xffff));
    __m512i magnitude = _mm512_and_si512(value, mask_abs16);
    if (omod) {
      __m512i scaled =
          _mm512_add_epi32(value, _mm512_set1_epi32(omod == 3 ? -0x400 : int(omod << 10)));
      if (omod != 3) {
        __mmask16 overflow =
            _mm512_cmpgt_epu32_mask(magnitude, _mm512_set1_epi32(0x7bff - int(omod << 10)));
        __m512i limit = _mm512_or_si512(_mm512_and_si512(value, mask_sign16),
                                        _mm512_set1_epi32(saturate ? 0x7bff : 0x7c00));
        scaled = _mm512_mask_mov_epi32(scaled, overflow, limit);
      }
      if constexpr (Op == Unary::Rcp || Op == Unary::Exp || Op == Unary::Log) {
        if (omod == 3) {
          __mmask16 underflow = _mm512_cmplt_epu32_mask(magnitude, _mm512_set1_epi32(0x800));
          scaled = _mm512_mask_and_epi32(scaled, underflow, value, mask_sign16);
        }
        __mmask16 flushed = _mm512_cmplt_epu32_mask(magnitude, _mm512_set1_epi32(0x400));
        scaled = _mm512_maskz_mov_epi32(~flushed, scaled);
      } else {
        __mmask16 is_zero = _mm512_cmpeq_epi32_mask(magnitude, _mm512_setzero_si512());
        scaled = _mm512_maskz_mov_epi32(~is_zero, scaled);
      }
      value = _mm512_mask_mov_epi32(
          value, _mm512_cmplt_epu32_mask(magnitude, _mm512_set1_epi32(0x7c00)), scaled);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      __m512i clamp_magnitude = _mm512_and_si512(value, mask_abs16);
      __mmask16 clamp_nan = _mm512_cmpgt_epu32_mask(clamp_magnitude, _mm512_set1_epi32(0x7c00));
      __mmask16 clamp_negative = _mm512_test_epi32_mask(value, mask_sign16);
      __m512i clamped = _mm512_maskz_mov_epi32(~(clamp_nan | clamp_negative),
                                               _mm512_min_epu32(value, _mm512_set1_epi32(0x3c00)));
      value = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)
                  ? _mm512_mask_mov_epi32(clamped, clamp_nan, value)
                  : clamped;
    }
    __m512i shifted = _mm512_sll_epi32(value, _mm_cvtsi32_si128(d_shift));
    __m512i merged = _mm512_or_si512(
        shifted, _mm512_and_si512(old, _mm512_set1_epi32(d_shift ? 0xffff : int(0xffff0000U))));
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), merged);
  }
}

} // namespace

template <Unary Op>
void half_trans_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                const uint32_t *a, bool quiet_snan) {
  static_assert(half_unary_rcp_rsq_sqrt<Op> || Op == Unary::Exp || Op == Unary::Log);
  const int a_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  const int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const bool saturate = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
  const __m512i mask_abs16 = _mm512_set1_epi32(0x7fff);
  const __m512i mask_sign16 = _mm512_set1_epi32(0x8000);

  for (int lane = 0; lane < 32; lane += 16) {
    __m512i words = _mm512_loadu_si512(a + lane);
    __m512i raw =
        _mm512_and_si512(_mm512_srl_epi32(words, _mm_cvtsi32_si128(a_shift)),
                         _mm512_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      raw = _mm512_xor_si512(raw, mask_sign16);
    }
    __m512i raw_magnitude = _mm512_and_si512(raw, mask_abs16);
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(raw_magnitude, _mm512_set1_epi32(0x7c00));
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      __mmask16 tiny = _mm512_cmplt_epu32_mask(raw_magnitude, _mm512_set1_epi32(0x400));
      raw = _mm512_mask_and_epi32(raw, tiny, raw, mask_sign16);
      raw_magnitude = _mm512_maskz_mov_epi32(~tiny, raw_magnitude);
    }
    __m512 x = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(raw));

    // Embedded nearest-even rounding keeps the host FP environment untouched;
    // guest ROUND does not reach TRANS arithmetic.
    __m512 y;
    if constexpr (Op == Unary::Rcp) {
      y = _mm512_div_round_ps(_mm512_set1_ps(1.0f), x,
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    } else if constexpr (Op == Unary::Rsq) {
      y = _mm512_div_round_ps(
          _mm512_set1_ps(1.0f),
          _mm512_sqrt_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    } else if constexpr (Op == Unary::Sqrt) {
      y = _mm512_sqrt_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    } else if constexpr (Op == Unary::Exp) {
      // The exhaustive FP16 equivalence proof binds these loose FP32 helpers:
      // changing either one invalidates this backend's exactness.
      y = x86_64_v4::exp2_loose<true>(x);
    } else {
      y = x86_64_v4::log2_loose(x);
    }

    __m512i value = half_narrow(y, saturate);
    if constexpr (Op == Unary::Exp) {
      // Exact exp2(0x11c5) rounds one half-ULP above exp2_loose<true>(0x11c5).
      __mmask16 repair = _mm512_cmpeq_epi32_mask(raw, _mm512_set1_epi32(0x11c5));
      value = _mm512_mask_add_epi32(value, repair, value, _mm512_set1_epi32(1));
    }
    if constexpr (Op == Unary::Rcp || Op == Unary::Rsq) {
      if (saturate) {
        __mmask16 is_zero = _mm512_cmpeq_epi32_mask(raw_magnitude, _mm512_setzero_si512());
        __m512i max_finite =
            _mm512_or_si512(_mm512_and_si512(raw, mask_sign16), _mm512_set1_epi32(0x7bff));
        value = _mm512_mask_mov_epi32(value, is_zero, max_finite);
      }
    }
    if constexpr (Op == Unary::Log) {
      __mmask16 is_zero = _mm512_cmpeq_epi32_mask(raw_magnitude, _mm512_setzero_si512());
      __mmask16 is_negative = _mm512_test_epi32_mask(raw, mask_sign16) & ~is_zero & ~is_nan;
      value = _mm512_mask_mov_epi32(value, is_zero, _mm512_set1_epi32(saturate ? 0xfbff : 0xfc00));
      value = _mm512_mask_mov_epi32(value, is_negative, _mm512_set1_epi32(0xfe00));
    }
    if constexpr (Op == Unary::Rsq || Op == Unary::Sqrt) {
      __mmask16 is_negative_nonzero =
          _mm512_test_epi32_mask(raw, mask_sign16) &
          _mm512_cmpneq_epi32_mask(raw_magnitude, _mm512_setzero_si512()) & ~is_nan;
      value = _mm512_mask_mov_epi32(value, is_negative_nonzero, _mm512_set1_epi32(0xfe00));
    }
    if (is_nan) [[unlikely]] {
      __m512i nan_out = quiet_snan ? _mm512_or_si512(raw, _mm512_set1_epi32(0x200)) : raw;
      value = _mm512_mask_mov_epi32(value, is_nan, nan_out);
    }

    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
      __mmask16 tiny =
          _mm512_cmplt_epu32_mask(_mm512_and_si512(value, mask_abs16), _mm512_set1_epi32(0x400));
      value = _mm512_mask_and_epi32(value, tiny, value, mask_sign16);
    }
    __m512i shifted = _mm512_sll_epi32(value, _mm_cvtsi32_si128(d_shift));
    __m512i old = _mm512_loadu_si512(d + lane);
    __m512i merged = _mm512_or_si512(
        shifted, _mm512_and_si512(old, _mm512_set1_epi32(d_shift ? 0xffff : int(0xffff0000U))));
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), merged);
  }
  if (mode & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP)) [[unlikely]] {
    apply_half_output_cold<Op>(d, exec_mask, flags, mode);
  }
}

template void half_trans_exact_x86_64_v4<Unary::Rcp>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);
template void half_trans_exact_x86_64_v4<Unary::Rsq>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);
template void half_trans_exact_x86_64_v4<Unary::Sqrt>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                      const uint32_t *, bool);
template void half_trans_exact_x86_64_v4<Unary::Exp>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);
template void half_trans_exact_x86_64_v4<Unary::Log>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);

} // namespace rocjitsu::arith
