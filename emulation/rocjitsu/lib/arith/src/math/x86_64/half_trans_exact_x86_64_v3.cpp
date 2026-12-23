// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 exact FP16 transcendental execution (RCP, RSQ, SQRT, EXP, LOG).
// Exhaustive 65,536-input verification proves native FP32 div/sqrt/exp2_loose/
// log2_loose match the captured exact FP16 models on every finite input except
// one EXP magnitude (0x11c5), which is repaired inline before output modifiers.

#include "common/x86_64/half_x86_64_v3.h"
#include "math/half_unary.h"
#include "math/x86_64/unary_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_math.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

namespace {

// Out-of-line post-pass for half OMOD/CLAMP so the main AVX2 loop stays within
// 16 YMM registers without spilling on unmodified calls.
template <Unary Op>
[[gnu::noinline]] void apply_half_output_cold(uint32_t *d, uint32_t exec_mask, uint64_t flags,
                                              uint32_t mode) {
  const int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const bool saturate = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
  const unsigned omod = (mode >> 6) & 3;
  const __m256i mask_abs16 = _mm256_set1_epi32(0x7fff);
  const __m256i mask_sign16 = _mm256_set1_epi32(0x8000);
  const __m256i zero = _mm256_setzero_si256();
  for (int lane = 0; lane < 32; lane += 8) {
    __m256i old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
    __m256i value = _mm256_and_si256(_mm256_srl_epi32(old, _mm_cvtsi32_si128(d_shift)),
                                     _mm256_set1_epi32(0xffff));
    __m256i magnitude = _mm256_and_si256(value, mask_abs16);
    if (omod) {
      __m256i scaled =
          _mm256_add_epi32(value, _mm256_set1_epi32(omod == 3 ? -0x400 : int(omod << 10)));
      if (omod != 3) {
        __m256i overflow =
            _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7bff - int(omod << 10)));
        __m256i limit = _mm256_or_si256(_mm256_and_si256(value, mask_sign16),
                                        _mm256_set1_epi32(saturate ? 0x7bff : 0x7c00));
        scaled = _mm256_blendv_epi8(scaled, limit, overflow);
      }
      if constexpr (Op == Unary::Rcp || Op == Unary::Exp || Op == Unary::Log) {
        if (omod == 3) {
          scaled = _mm256_blendv_epi8(scaled, _mm256_and_si256(value, mask_sign16),
                                      _mm256_cmpgt_epi32(_mm256_set1_epi32(0x800), magnitude));
        }
        scaled =
            _mm256_andnot_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), magnitude), scaled);
      } else {
        scaled = _mm256_andnot_si256(_mm256_cmpeq_epi32(magnitude, zero), scaled);
      }
      value = _mm256_blendv_epi8(value, scaled,
                                 _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7c00), magnitude));
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      __m256i clamp_magnitude = _mm256_and_si256(value, mask_abs16);
      __m256i clamp_nan = _mm256_cmpgt_epi32(clamp_magnitude, _mm256_set1_epi32(0x7c00));
      __m256i clamp_negative = _mm256_cmpgt_epi32(value, _mm256_set1_epi32(0x7fff));
      __m256i clamped = _mm256_andnot_si256(_mm256_or_si256(clamp_nan, clamp_negative),
                                            _mm256_min_epu32(value, _mm256_set1_epi32(0x3c00)));
      value = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)
                  ? _mm256_blendv_epi8(clamped, value, clamp_nan)
                  : clamped;
    }
    __m256i shifted = _mm256_sll_epi32(value, _mm_cvtsi32_si128(d_shift));
    __m256i merged = _mm256_or_si256(
        shifted, _mm256_and_si256(old, _mm256_set1_epi32(d_shift ? 0xffff : int(0xffff0000U))));
    __m256i mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                     _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), mask, merged);
  }
}

} // namespace

template <Unary Op>
void half_trans_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                const uint32_t *a, bool quiet_snan) {
  static_assert(half_unary_rcp_rsq_sqrt<Op> || Op == Unary::Exp || Op == Unary::Log);
  const int a_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  const int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const bool saturate = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
  const __m256i mask_abs16 = _mm256_set1_epi32(0x7fff);
  const __m256i mask_sign16 = _mm256_set1_epi32(0x8000);
  const __m256i zero = _mm256_setzero_si256();

  for (int lane = 0; lane < 32; lane += 8) {
    __m256i words = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    __m256i raw =
        _mm256_and_si256(_mm256_srl_epi32(words, _mm_cvtsi32_si128(a_shift)),
                         _mm256_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      raw = _mm256_xor_si256(raw, mask_sign16);
    }
    __m256i raw_mag = _mm256_and_si256(raw, mask_abs16);
    __m256i is_nan = _mm256_cmpgt_epi32(raw_mag, _mm256_set1_epi32(0x7c00));
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      __m256i tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), raw_mag);
      raw = _mm256_blendv_epi8(raw, _mm256_and_si256(raw, mask_sign16), tiny);
      raw_mag = _mm256_andnot_si256(tiny, raw_mag);
    }
    __m128i lo = _mm256_castsi256_si128(raw);
    __m128i hi = _mm256_extracti128_si256(raw, 1);
    __m256 x = _mm256_cvtph_ps(_mm_packus_epi32(lo, hi));

    __m256 y;
    if constexpr (Op == Unary::Rcp) {
      y = _mm256_div_ps(_mm256_set1_ps(1.0f), x);
    } else if constexpr (Op == Unary::Rsq) {
      y = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(x));
    } else if constexpr (Op == Unary::Sqrt) {
      y = _mm256_sqrt_ps(x);
    } else if constexpr (Op == Unary::Exp) {
      // The exhaustive FP16 equivalence proof binds these loose FP32 helpers:
      // changing either one invalidates this backend's exactness.
      y = x86_64_v3::exp2_loose<true>(x);
    } else {
      y = x86_64_v3::log2_loose(x);
    }

    __m256i value = half_narrow<false>(y, saturate);
    if constexpr (Op == Unary::Exp) {
      // Exact exp2(0x11c5) rounds one half-ULP above exp2_loose<true>(0x11c5).
      __m256i fix = _mm256_cmpeq_epi32(raw, _mm256_set1_epi32(0x11c5));
      value = _mm256_sub_epi32(value, fix);
    }
    if constexpr (Op == Unary::Rcp || Op == Unary::Rsq) {
      if (saturate) {
        __m256i is_zero = _mm256_cmpeq_epi32(raw_mag, zero);
        __m256i max_fin =
            _mm256_or_si256(_mm256_and_si256(raw, mask_sign16), _mm256_set1_epi32(0x7bff));
        value = _mm256_blendv_epi8(value, max_fin, is_zero);
      }
    }
    if constexpr (Op == Unary::Log) {
      __m256i is_zero = _mm256_cmpeq_epi32(raw_mag, zero);
      __m256i is_neg = _mm256_andnot_si256(_mm256_or_si256(is_zero, is_nan),
                                           _mm256_cmpgt_epi32(raw, _mm256_set1_epi32(0x7fff)));
      value = _mm256_blendv_epi8(value, _mm256_set1_epi32(saturate ? 0xfbff : 0xfc00), is_zero);
      value = _mm256_blendv_epi8(value, _mm256_set1_epi32(0xfe00), is_neg);
    }
    if constexpr (Op == Unary::Rsq || Op == Unary::Sqrt) {
      __m256i is_zero = _mm256_cmpeq_epi32(raw_mag, zero);
      __m256i is_neg_nz = _mm256_andnot_si256(_mm256_or_si256(is_zero, is_nan),
                                              _mm256_cmpgt_epi32(raw, _mm256_set1_epi32(0x7fff)));
      value = _mm256_blendv_epi8(value, _mm256_set1_epi32(0xfe00), is_neg_nz);
    }
    __m256i nan_out = quiet_snan ? _mm256_or_si256(raw, _mm256_set1_epi32(0x200)) : raw;
    value = _mm256_blendv_epi8(value, nan_out, is_nan);

    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
      __m256i magnitude = _mm256_and_si256(value, mask_abs16);
      __m256i tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), magnitude);
      value = _mm256_blendv_epi8(value, _mm256_and_si256(value, mask_sign16), tiny);
    }
    __m256i shifted = _mm256_sll_epi32(value, _mm_cvtsi32_si128(d_shift));
    __m256i old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
    __m256i merged = _mm256_or_si256(
        shifted, _mm256_and_si256(old, _mm256_set1_epi32(d_shift ? 0xffff : int(0xffff0000U))));
    __m256i mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                     _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), mask, merged);
  }
  if (mode & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP)) [[unlikely]] {
    apply_half_output_cold<Op>(d, exec_mask, flags, mode);
  }
}

template void half_trans_exact_x86_64_v3<Unary::Rcp>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);
template void half_trans_exact_x86_64_v3<Unary::Rsq>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);
template void half_trans_exact_x86_64_v3<Unary::Sqrt>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                      const uint32_t *, bool);
template void half_trans_exact_x86_64_v3<Unary::Exp>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);
template void half_trans_exact_x86_64_v3<Unary::Log>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, bool);

} // namespace rocjitsu::arith
