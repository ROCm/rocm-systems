// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP16 add/subtract/multiply, including packed forms and guest FP status and min/max
// selection. CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/packed_alu.h"
#include "common/x86_64/half_x86_64_v3.h"
#include "fp/binary.h"
#include "fp/binary_impl.h"
#include "fp/half_binary.h"
#include "fp/x86_64/minmax_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {
// SIMD equivalent of half_rounds_below for a positive power-of-two FP32 limit.
// On the lower side of the boundary, an FP16 ULP is 0x2000 FP32 encodings.
// The +1 on away rounding includes its boundary in the integer comparison.
__m256i rounds_below(__m256 value, int limit, unsigned rounding) {
  auto bits = _mm256_castps_si256(value);
  auto threshold = _mm256_set1_epi32(limit - (rounding == 0 ? 0x1000 : 0));
  if (rounding == 1 || rounding == 2) {
    auto negative = _mm256_srai_epi32(bits, 31);
    auto away = rounding == 2 ? negative : _mm256_xor_si256(negative, _mm256_set1_epi32(-1));
    threshold = _mm256_blendv_epi8(threshold, _mm256_set1_epi32(limit - 0x1fff), away);
  }
  return _mm256_cmpgt_epi32(threshold, _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)));
}

// Collapse four 64-bit comparison masks into four 32-bit masks.
__m128i mask32(__m256d mask) {
  auto words = _mm256_shuffle_epi32(_mm256_castpd_si256(mask), _MM_SHUFFLE(2, 0, 2, 0));
  return _mm_unpacklo_epi64(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
}

// Add four widened half operands exactly, then round toward the guest direction in FP32.
// Correcting at most one FP32 ULP lets the subsequent half conversion use that same direction.
__m128 add_directed4(__m128 x, __m128 y, unsigned rounding) {
  auto exact = _mm256_add_pd(_mm256_cvtps_pd(x), _mm256_cvtps_pd(y));
  auto nearest = _mm256_cvtpd_ps(exact);
  auto rounded = _mm256_cvtps_pd(nearest);
  auto above = mask32(_mm256_cmp_pd(rounded, exact, _CMP_GT_OQ));
  auto below = mask32(_mm256_cmp_pd(rounded, exact, _CMP_LT_OQ));
  auto bits = _mm_castps_si128(nearest);
  auto sign = _mm_srai_epi32(bits, 31);
  auto up = rounding == 1   ? below
            : rounding == 3 ? _mm_and_si128(below, sign)
                            : _mm_setzero_si128();
  auto down = rounding == 2   ? above
              : rounding == 3 ? _mm_andnot_si128(sign, above)
                              : _mm_setzero_si128();
  auto step = _mm_or_si128(sign, _mm_set1_epi32(1));
  bits = _mm_add_epi32(bits, _mm_and_si128(up, step));
  bits = _mm_sub_epi32(bits, _mm_and_si128(down, step));
  if (rounding == 2) {
    auto zero =
        _mm_cmpeq_epi32(_mm_and_si128(bits, _mm_set1_epi32(0x7fffffff)), _mm_setzero_si128());
    auto opposite = _mm_and_si128(_mm_xor_si128(_mm_castps_si128(x), _mm_castps_si128(y)),
                                  _mm_set1_epi32(int(0x80000000U)));
    bits = _mm_or_si128(bits, _mm_and_si128(zero, opposite));
  }
  return _mm_castsi128_ps(bits);
}

// Add eight half-derived operands with guest rounding; host controls remain unchanged.
__m256 add(__m256 x, __m256 y, unsigned rounding) {
  if (!rounding) {
    return _mm256_add_ps(x, y);
  }
  auto low = add_directed4(_mm256_castps256_ps128(x), _mm256_castps256_ps128(y), rounding);
  auto high = add_directed4(_mm256_extractf128_ps(x, 1), _mm256_extractf128_ps(y, 1), rounding);
  return _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
}

// Narrow eight FP32 values directly to eight packed FP16 encodings with guest rounding and
// saturation.
__m128i narrow_packed8(__m256 value, unsigned rounding, bool saturate) {
  __m128i half;
  switch (rounding) {
  case 1:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    break;
  case 2:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    break;
  case 3:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    break;
  default:
    half = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    break;
  }
  if (saturate) {
    auto magnitude = _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7fffffff));
    auto finite32 = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7f800000), magnitude);
    auto finite16 =
        _mm_packs_epi32(_mm256_castsi256_si128(finite32), _mm256_extracti128_si256(finite32, 1));
    auto infinity16 =
        _mm_cmpeq_epi16(_mm_and_si128(half, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
    half = _mm_add_epi16(half, _mm_and_si128(finite16, infinity16));
  }
  return half;
}

// Reorder eight packed FP16 halves within each 32-bit lane according to op_sel flags.
// Each 32-bit lane holds the low half in the even word and the high half in the odd word,
// so exchanging a lane's halves swaps each word pair and selecting one half broadcasts it.
__m128i select_packed_halves8(__m128i value, bool lo_high, bool hi_low) {
  constexpr int kSwapHalves = _MM_SHUFFLE(2, 3, 0, 1);
  constexpr int kBothFromHigh = _MM_SHUFFLE(3, 3, 1, 1);
  constexpr int kBothFromLow = _MM_SHUFFLE(2, 2, 0, 0);
  if (!lo_high && !hi_low) {
    return value;
  }
  if (lo_high && hi_low) {
    return _mm_shufflelo_epi16(_mm_shufflehi_epi16(value, kSwapHalves), kSwapHalves);
  }
  if (lo_high) {
    return _mm_shufflelo_epi16(_mm_shufflehi_epi16(value, kBothFromHigh), kBothFromHigh);
  }
  return _mm_shufflelo_epi16(_mm_shufflehi_epi16(value, kBothFromLow), kBothFromLow);
}

// General packed FP16 arithmetic for nonzero modifiers, directed rounding, FTZ, saturation, or
// preserved signaling NaNs. Kept out of line so the common unmodified entry stays frameless.
template <Binary Op>
[[gnu::noinline]] void half_binary_packed_general_v3(uint64_t flags, uint32_t exec_mask,
                                                     uint32_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     bool exact, bool preserve_input_snan) {
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const bool saturate = flags & RJ_INTERNAL_ARITH_FP16_OVFL;
  const bool ftz_in = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  const bool ftz_out = flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const bool clamp = instruction_flags & RJ_INTERNAL_ARITH_PK_CLAMP;
  // Source negation is an XOR of the two FP16 sign bits held in one 32-bit lane.
  const uint32_t neg_a = ((instruction_flags & RJ_INTERNAL_ARITH_PK_NEG_LO_A) ? 0x00008000U : 0U) |
                         ((instruction_flags & RJ_INTERNAL_ARITH_PK_NEG_HI_A) ? 0x80000000U : 0U);
  const uint32_t neg_b = ((instruction_flags & RJ_INTERNAL_ARITH_PK_NEG_LO_B) ? 0x00008000U : 0U) |
                         ((instruction_flags & RJ_INTERNAL_ARITH_PK_NEG_HI_B) ? 0x80000000U : 0U);
  const auto neg_a_vector = _mm_set1_epi32(int(neg_a));
  const auto neg_b_vector = _mm_set1_epi32(int(neg_b));
  const bool lo_a_high = instruction_flags & RJ_INTERNAL_ARITH_PK_LO_A_HIGH;
  const bool hi_a_low = instruction_flags & RJ_INTERNAL_ARITH_PK_HI_A_LOW;
  const bool lo_b_high = instruction_flags & RJ_INTERNAL_ARITH_PK_LO_B_HIGH;
  const bool hi_b_low = instruction_flags & RJ_INTERNAL_ARITH_PK_HI_B_LOW;
  const bool has_opsel = lo_a_high || hi_a_low || lo_b_high || hi_b_low;

  __m128i out[8];
  for (int chunk = 0; chunk < 8; ++chunk) {
    auto raw_a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + 4 * chunk));
    auto raw_b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 4 * chunk));
    if (has_opsel) {
      raw_a = select_packed_halves8(raw_a, lo_a_high, hi_a_low);
      raw_b = select_packed_halves8(raw_b, lo_b_high, hi_b_low);
    }
    if (neg_a) {
      raw_a = _mm_xor_si128(raw_a, neg_a_vector);
    }
    if (neg_b) {
      raw_b = _mm_xor_si128(raw_b, neg_b_vector);
    }
    auto x = _mm256_cvtph_ps(raw_a);
    auto y = _mm256_cvtph_ps(raw_b);
    if (ftz_in) {
      auto flush_input = [](__m256 input) {
        auto bits = _mm256_castps_si256(input);
        auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX));
        auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000), magnitude);
        auto sign = _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MIN));
        return _mm256_castsi256_ps(_mm256_blendv_epi8(bits, sign, tiny));
      };
      x = flush_input(x);
      y = flush_input(y);
    }
    __m256 value;
    if constexpr (Op == Binary::Mul) {
      value = _mm256_mul_ps(x, y);
    } else {
      value = add(x, y, rounding);
    }
    int any_nan = 0;
    if (exact) {
      any_nan = _mm256_movemask_ps(_mm256_cmp_ps(value, value, _CMP_UNORD_Q));
      if (any_nan) {
        value = _mm256_blendv_ps(value, y, _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
        value = _mm256_blendv_ps(value, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
      }
    }
    auto tiny = ftz_out ? rounds_below(value, 0x38800000, rounding) : _mm256_setzero_si256();
    if (clamp) {
      auto clamped = _mm256_min_ps(_mm256_max_ps(value, _mm256_setzero_ps()), _mm256_set1_ps(1.0f));
      if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
        clamped = _mm256_blendv_ps(clamped, value, _mm256_cmp_ps(value, value, _CMP_UNORD_Q));
      }
      value = clamped;
    }
    auto encoded = narrow_packed8(value, rounding, saturate);
    if (preserve_input_snan && any_nan &&
        (!clamp || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
      auto nan_x =
          _mm_cmpgt_epi16(_mm_and_si128(raw_a, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
      auto nan_y =
          _mm_cmpgt_epi16(_mm_and_si128(raw_b, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
      encoded = _mm_blendv_epi8(encoded, raw_b, nan_y);
      encoded = _mm_blendv_epi8(encoded, raw_a, nan_x);
    }
    if (ftz_out) {
      auto tiny16 =
          _mm_packs_epi32(_mm256_castsi256_si128(tiny), _mm256_extracti128_si256(tiny, 1));
      encoded =
          _mm_blendv_epi8(encoded, _mm_and_si128(encoded, _mm_set1_epi16(short(0x8000))), tiny16);
    }
    out[chunk] = encoded;
  }
  for (int chunk = 0; chunk < 4; ++chunk) {
    auto merged =
        _mm256_inserti128_si256(_mm256_castsi128_si256(out[2 * chunk]), out[2 * chunk + 1], 1);
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> (8 * chunk))),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + 8 * chunk), lane_exec_mask, merged);
  }
}
} // namespace

// Evaluate FP16 binary arithmetic. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <Binary Op, bool Packed>
void half_binary_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                           uint32_t *d, const uint32_t *a, const uint32_t *b, bool exact,
                           bool preserve_input_snan) {
  constexpr bool arithmetic = rocjitsu::arith::is_arithmetic(Op);
  if constexpr (Packed && arithmetic) {
    constexpr uint64_t kGeneralFlags =
        RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP16_OVFL;
    if (instruction_flags || (flags & kGeneralFlags)) {
      half_binary_packed_general_v3<Op>(flags, exec_mask, instruction_flags, d, a, b, exact,
                                        preserve_input_snan);
      return;
    }
    // Common unmodified RNE path: process eight contiguous FP16 values per YMM without setup
    // overhead.
    __m128i out[8];
    for (int chunk = 0; chunk < 8; ++chunk) {
      auto raw_a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + 4 * chunk));
      auto raw_b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 4 * chunk));
      auto x = _mm256_cvtph_ps(raw_a);
      auto y = _mm256_cvtph_ps(raw_b);
      __m256 value;
      if constexpr (Op == Binary::Mul) {
        value = _mm256_mul_ps(x, y);
      } else {
        value = _mm256_add_ps(x, y);
      }
      int any_nan = 0;
      if (exact) {
        any_nan = _mm256_movemask_ps(_mm256_cmp_ps(value, value, _CMP_UNORD_Q));
        if (__builtin_expect(any_nan != 0, 0)) {
          value = _mm256_blendv_ps(value, y, _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
          value = _mm256_blendv_ps(value, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        }
      }
      auto encoded = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      if (__builtin_expect(preserve_input_snan && any_nan != 0, 0)) {
        auto nan_x =
            _mm_cmpgt_epi16(_mm_and_si128(raw_a, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
        auto nan_y =
            _mm_cmpgt_epi16(_mm_and_si128(raw_b, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
        encoded = _mm_blendv_epi8(encoded, raw_b, nan_y);
        encoded = _mm_blendv_epi8(encoded, raw_a, nan_x);
      }
      out[chunk] = encoded;
    }
    if (exec_mask == UINT32_MAX) {
      for (int chunk = 0; chunk < 8; ++chunk) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d + 4 * chunk), out[chunk]);
      }
    } else {
      for (int chunk = 0; chunk < 4; ++chunk) {
        auto merged =
            _mm256_inserti128_si256(_mm256_castsi128_si256(out[2 * chunk]), out[2 * chunk + 1], 1);
        auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> (8 * chunk))),
                                                _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
        _mm256_maskstore_epi32(reinterpret_cast<int *>(d + 8 * chunk), lane_exec_mask, merged);
      }
    }
    return;
  }
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  constexpr bool legacy = Op == Binary::MinLegacy || Op == Binary::MaxLegacy ||
                          Op == Binary::MinLegacyCdna || Op == Binary::MaxLegacyCdna;
  constexpr bool preserve_nan_inputs = legacy || Op == Binary::Minimum || Op == Binary::Maximum;
  uint32_t instruction_flag_cases[] = {
      Packed ? packed_half_instruction_flags(instruction_flags, false) : instruction_flags,
      packed_half_instruction_flags(instruction_flags, true)};
  int d_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  auto keep = _mm256_set1_epi32(d_shift ? 65535 : -65536);
  const float scales[] = {1, 2, 4, 0.5f};
  for (int lane = 0; lane < 32; lane += 8) {
    auto a_words = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    auto b_words = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    auto result = _mm256_setzero_si256();
    for (int half = 0; half < (Packed ? 2 : 1); ++half) {
      uint32_t m = instruction_flag_cases[half];
      auto x =
          half_input<preserve_nan_inputs>(a_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0, m);
      auto y = half_input<preserve_nan_inputs>(b_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0,
                                               m >> 1);
      if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
        // FP16 subnormals are normal FP32 values after conversion. Compare the
        // promoted magnitude against FP16's minimum normal, retaining the sign.
        auto flush_input = [](__m256 input) {
          auto bits = _mm256_castps_si256(input);
          auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX));
          auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000), magnitude);
          auto sign = _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MIN));
          return _mm256_castsi256_ps(_mm256_blendv_epi8(bits, sign, tiny));
        };
        x = flush_input(x);
        y = flush_input(y);
      }
      __m256 value;
      if constexpr (Op == Binary::Add) {
        value = add(x, y, rounding);
      }
      if constexpr (Op == Binary::Sub) {
        y = _mm256_xor_ps(y, _mm256_set1_ps(-0.0f));
        value = add(x, y, rounding);
      }
      if constexpr (Op == Binary::Subrev) {
        x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
        value = add(x, y, rounding);
      }
      if constexpr (Op == Binary::Mul) {
        value = _mm256_mul_ps(x, y);
      }
      if constexpr (legacy) {
        constexpr bool maximum = Op == Binary::MaxLegacy || Op == Binary::MaxLegacyCdna;
        constexpr bool first_nan = Op != Binary::MinLegacyCdna && Op != Binary::MaxLegacyCdna;
        value = minmax_legacy<maximum, first_nan>(x, y, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
      }
      if constexpr (Op == Binary::MinNum) {
        value = minmax<false, false>(x, y);
      }
      if constexpr (Op == Binary::MaxNum) {
        value = minmax<true, false>(x, y);
      }
      if constexpr (Op == Binary::Minimum) {
        value = minmax<false, true>(x, y);
      }
      if constexpr (Op == Binary::Maximum) {
        value = minmax<true, true>(x, y);
      }

      auto tiny = _mm256_setzero_si256();
      if (arithmetic && ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
                         (m & RJ_INTERNAL_ARITH_ALU_OMOD_MASK))) {
        tiny = rounds_below(value, 0x38800000, rounding);
      }
      if (arithmetic && exact) {
        // Preserve source priority and the explicit subtraction sign flip on NaNs.
        value = _mm256_blendv_ps(value, y, _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
        value = _mm256_blendv_ps(value, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
      }
      if (m & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) {
        if (arithmetic) {
          value = _mm256_andnot_ps(_mm256_castsi256_ps(tiny), value);
        }
        if (arithmetic && exact && !Packed) {
          // Narrow and widen in registers; ordinary Loose needs neither conversion.
          auto narrowed = half_narrow(value, flags & RJ_INTERNAL_ARITH_FP16_OVFL, rounding);
          value = _mm256_cvtph_ps(_mm_packus_epi32(_mm256_castsi256_si128(narrowed),
                                                   _mm256_extracti128_si256(narrowed, 1)));
        }
        if constexpr (arithmetic) {
          if ((m & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) == RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
            auto underflow = rounds_below(value, 0x39000000, rounding);
            auto sign = _mm256_and_ps(value, _mm256_set1_ps(-0.0f));
            value = _mm256_blendv_ps(value, sign, _mm256_castsi256_ps(underflow));
          }
        } else {
          value = prepare_omod_f16(value, m);
        }
        auto scaled = _mm256_mul_ps(value, _mm256_set1_ps(scales[(m >> 6) & 3]));
        if constexpr (arithmetic) {
          value = scaled;
        } else {
          value = selection_omod_round<16>(value, scaled, flags);
          if constexpr (legacy) {
            if (!(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
              constexpr bool first_nan = Op != Binary::MinLegacyCdna && Op != Binary::MaxLegacyCdna;
              auto both_nan = _mm256_and_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q),
                                            _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
              value = _mm256_blendv_ps(value, first_nan ? x : y, both_nan);
            }
          }
        }
      }
      if (m & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        auto clamped = _mm256_min_ps(_mm256_max_ps(value, _mm256_setzero_ps()), _mm256_set1_ps(1));
        if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
          auto magnitude =
              _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(INT32_MAX));
          auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
          clamped = _mm256_blendv_ps(clamped, value, _mm256_castsi256_ps(nan));
        }
        value = clamped;
      }
      auto encoded = half_narrow<legacy>(value, flags & RJ_INTERNAL_ARITH_FP16_OVFL,
                                         arithmetic ? rounding : 0);
      if constexpr (arithmetic) {
        // DX10_CLAMP off lets a NaN through CLAMP, so the selected sNaN is restored as well.
        if (preserve_input_snan &&
            (!(m & RJ_INTERNAL_ARITH_ALU_CLAMP) || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
          // Restore selected raw sNaNs, with ABS, NEG and the SUB sign flip, after F16C has
          // quieted them.
          auto raw_half = [](__m256i words, int shift, bool abs, bool negate) {
            auto bits = _mm256_and_si256(_mm256_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                                         _mm256_set1_epi32(abs ? 0x7fff : 0xffff));
            return _mm256_xor_si256(bits, _mm256_set1_epi32(negate ? 0x8000 : 0));
          };
          auto raw_x = raw_half(a_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0,
                                m & RJ_INTERNAL_ARITH_ALU_ABS_A,
                                bool(m & RJ_INTERNAL_ARITH_ALU_NEG_A) != (Op == Binary::Subrev));
          auto raw_y = raw_half(b_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0,
                                m & RJ_INTERNAL_ARITH_ALU_ABS_B,
                                bool(m & RJ_INTERNAL_ARITH_ALU_NEG_B) != (Op == Binary::Sub));
          auto nan_x = _mm256_cmpgt_epi32(_mm256_and_si256(raw_x, _mm256_set1_epi32(0x7fff)),
                                          _mm256_set1_epi32(0x7c00));
          auto nan_y = _mm256_cmpgt_epi32(_mm256_and_si256(raw_y, _mm256_set1_epi32(0x7fff)),
                                          _mm256_set1_epi32(0x7c00));
          encoded = _mm256_blendv_epi8(encoded, raw_y, nan_y);
          encoded = _mm256_blendv_epi8(encoded, raw_x, nan_x);
        }
      }
      // Every subnormal result is tiny; OMOD has already zeroed tiny results.
      if (arithmetic && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {

        auto sign = _mm256_and_si256(encoded, _mm256_set1_epi32(0x8000));
        encoded = _mm256_blendv_epi8(encoded, sign, tiny);
      }

      if constexpr (Packed) {
        result = _mm256_or_si256(result, _mm256_sll_epi32(encoded, _mm_cvtsi32_si128(16 * half)));
      } else {
        result = _mm256_sll_epi32(encoded, _mm_cvtsi32_si128(d_shift));
      }
    }
    if constexpr (!Packed) {
      auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
      result = _mm256_or_si256(result, _mm256_and_si256(old, keep));
    }
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask, result);
  }
}

template void half_binary_x86_64_v3<Binary::Add>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *, const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::Sub>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *, const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::Subrev>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                    const uint32_t *, const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::Mul>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *, const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::MinNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                    const uint32_t *, const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::MaxNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                    const uint32_t *, const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::Minimum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, const uint32_t *, bool,
                                                     bool);
template void half_binary_x86_64_v3<Binary::Maximum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, const uint32_t *, bool,
                                                     bool);

template void half_binary_x86_64_v3<Binary::Add, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool);
template void half_binary_x86_64_v3<Binary::Mul, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool);
template void half_binary_x86_64_v3<Binary::MinNum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *, bool,
                                                          bool);
template void half_binary_x86_64_v3<Binary::MaxNum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *, bool,
                                                          bool);
template void half_binary_x86_64_v3<Binary::Minimum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                           const uint32_t *, const uint32_t *, bool,
                                                           bool);
template void half_binary_x86_64_v3<Binary::Maximum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                           const uint32_t *, const uint32_t *, bool,
                                                           bool);

template void half_binary_x86_64_v3<Binary::MinLegacy>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool);
template void half_binary_x86_64_v3<Binary::MaxLegacy>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool);
template void half_binary_x86_64_v3<Binary::MinLegacy, true>(uint64_t, uint32_t, uint32_t,
                                                             uint32_t *, const uint32_t *,
                                                             const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::MaxLegacy, true>(uint64_t, uint32_t, uint32_t,
                                                             uint32_t *, const uint32_t *,
                                                             const uint32_t *, bool, bool);

template void half_binary_x86_64_v3<Binary::MinLegacyCdna, false>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::MaxLegacyCdna, false>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::MinLegacyCdna, true>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *,
                                                                 const uint32_t *, bool, bool);
template void half_binary_x86_64_v3<Binary::MaxLegacyCdna, true>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *,
                                                                 const uint32_t *, bool, bool);
} // namespace rocjitsu::arith
