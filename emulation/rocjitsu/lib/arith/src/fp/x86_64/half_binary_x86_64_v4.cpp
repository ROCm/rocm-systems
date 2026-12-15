// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 ordinary and packed FP16 arithmetic with guest rounding and modifiers.

#include "common/packed_alu.h"
#include "common/x86_64/half_x86_64_v4.h"
#include "fp/half_binary.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace {
// SIMD equivalent of half_rounds_below for a positive power-of-two FP32 limit.
// An FP16 ULP below the boundary spans 0x2000 FP32 encodings; away rounding
// includes that boundary, hence the +1 encoded in 0x1fff.
__mmask16 rounds_below(__m512 value, int limit, unsigned rounding) {
  auto bits = _mm512_castps_si512(value);
  auto threshold = _mm512_set1_epi32(limit - (rounding == 0 ? 0x1000 : 0));
  if (rounding == 1 || rounding == 2) {
    auto negative = _mm512_cmplt_epi32_mask(bits, _mm512_setzero_si512());
    auto away = rounding == 2 ? negative : __mmask16(~negative);
    threshold = _mm512_mask_mov_epi32(threshold, away, _mm512_set1_epi32(limit - 0x1fff));
  }
  return _mm512_cmplt_epi32_mask(_mm512_and_si512(bits, _mm512_set1_epi32(INT32_MAX)), threshold);
}

// Round a sum toward the guest direction, including the sign of cancellation zero.
__m512 add(__m512 x, __m512 y, unsigned rounding) {
  switch (rounding) {
  case 1:
    return _mm512_add_round_ps(x, y, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
  case 2:
    return _mm512_add_round_ps(x, y, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  case 3:
    return _mm512_add_round_ps(x, y, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
  default:
    return _mm512_add_round_ps(x, y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
}

// Narrow with guest rounding and finite overflow saturation; retain NaN payloads.
__m512i narrow(__m512 value, unsigned rounding, bool saturate) {
  __m256i half;
  switch (rounding) {
  case 1:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    break;
  case 2:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    break;
  case 3:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    break;
  default:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    break;
  }
  auto result = _mm512_cvtepu16_epi32(half);
  if (saturate) {
    auto magnitude = _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(0x7fffffff));
    auto finite = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
    auto infinity = _mm512_cmpeq_epi32_mask(_mm512_and_si512(result, _mm512_set1_epi32(0x7fff)),
                                            _mm512_set1_epi32(0x7c00));
    result = _mm512_mask_sub_epi32(result, finite & infinity, result, _mm512_set1_epi32(1));
  }
  return result;
}

// Narrow 16 FP32 values directly to 16 packed FP16 encodings with guest rounding and saturation.
__m256i narrow_packed(__m512 value, unsigned rounding, bool saturate) {
  __m256i half;
  switch (rounding) {
  case 1:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    break;
  case 2:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    break;
  case 3:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    break;
  default:
    half = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    break;
  }
  if (saturate) {
    auto magnitude = _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(0x7fffffff));
    auto finite = _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
    auto infinity = _mm256_cmpeq_epi16_mask(_mm256_and_si256(half, _mm256_set1_epi16(0x7fff)),
                                            _mm256_set1_epi16(0x7c00));
    half = _mm256_mask_sub_epi16(half, __mmask16(finite & infinity), half, _mm256_set1_epi16(1));
  }
  return half;
}

// Reorder 16 packed FP16 halves within each 32-bit lane according to op_sel flags.
// Each 32-bit lane holds the low half in the even word and the high half in the odd word,
// so exchanging a lane's halves swaps each word pair and selecting one half broadcasts it.
__m256i select_packed_halves(__m256i value, bool lo_high, bool hi_low) {
  constexpr int kSwapHalves = _MM_SHUFFLE(2, 3, 0, 1);
  constexpr int kBothFromHigh = _MM_SHUFFLE(3, 3, 1, 1);
  constexpr int kBothFromLow = _MM_SHUFFLE(2, 2, 0, 0);
  if (!lo_high && !hi_low) {
    return value;
  }
  if (lo_high && hi_low) {
    return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(value, kSwapHalves), kSwapHalves);
  }
  if (lo_high) {
    return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(value, kBothFromHigh), kBothFromHigh);
  }
  return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(value, kBothFromLow), kBothFromLow);
}

// Flush promoted FP16 subnormal inputs while retaining zero signs.
__m512 flush(__m512 value) {
  auto bits = _mm512_castps_si512(value);
  auto tiny = _mm512_cmplt_epi32_mask(_mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff)),
                                      _mm512_set1_epi32(0x38800000));
  return _mm512_castsi512_ps(
      _mm512_mask_and_epi32(bits, tiny, bits, _mm512_set1_epi32(0x80000000U)));
}

// General packed FP16 arithmetic for nonzero modifiers, directed rounding, FTZ, saturation, or
// preserved signaling NaNs. Kept out of line so the common unmodified entry stays frameless.
template <rocjitsu::arith::Binary Op>
[[gnu::noinline]] void half_binary_packed_general_v4(uint64_t flags, uint32_t exec_mask,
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
  const auto neg_a_vector = _mm256_set1_epi32(int(neg_a));
  const auto neg_b_vector = _mm256_set1_epi32(int(neg_b));
  const bool lo_a_high = instruction_flags & RJ_INTERNAL_ARITH_PK_LO_A_HIGH;
  const bool hi_a_low = instruction_flags & RJ_INTERNAL_ARITH_PK_HI_A_LOW;
  const bool lo_b_high = instruction_flags & RJ_INTERNAL_ARITH_PK_LO_B_HIGH;
  const bool hi_b_low = instruction_flags & RJ_INTERNAL_ARITH_PK_HI_B_LOW;
  const bool has_opsel = lo_a_high || hi_a_low || lo_b_high || hi_b_low;

  __m256i out[4];
  for (int chunk = 0; chunk < 4; ++chunk) {
    auto raw_a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + 8 * chunk));
    auto raw_b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 8 * chunk));
    if (has_opsel) {
      raw_a = select_packed_halves(raw_a, lo_a_high, hi_a_low);
      raw_b = select_packed_halves(raw_b, lo_b_high, hi_b_low);
    }
    if (neg_a) {
      raw_a = _mm256_xor_si256(raw_a, neg_a_vector);
    }
    if (neg_b) {
      raw_b = _mm256_xor_si256(raw_b, neg_b_vector);
    }
    auto x = _mm512_cvt_roundph_ps(raw_a, _MM_FROUND_NO_EXC);
    auto y = _mm512_cvt_roundph_ps(raw_b, _MM_FROUND_NO_EXC);
    if (ftz_in) {
      x = flush(x);
      y = flush(y);
    }
    __m512 value;
    if constexpr (Op == rocjitsu::arith::Binary::Mul) {
      value = _mm512_mul_round_ps(x, y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    } else {
      value = add(x, y, rounding);
    }
    __mmask16 any_nan = 0;
    if (exact) {
      any_nan = _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q);
      if (any_nan) {
        value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q), y);
        value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), x);
      }
    }
    auto tiny = ftz_out ? rounds_below(value, 0x38800000, rounding) : __mmask16(0);
    if (clamp) {
      auto clamped = _mm512_min_ps(_mm512_max_ps(value, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
      if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
        auto result_nan = exact ? any_nan : _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q);
        value = _mm512_mask_mov_ps(clamped, result_nan, value);
      } else {
        value = clamped;
      }
    }
    auto encoded = narrow_packed(value, rounding, saturate);
    if (preserve_input_snan && any_nan &&
        (!clamp || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
      auto nan_x = _mm256_cmpgt_epu16_mask(_mm256_and_si256(raw_a, _mm256_set1_epi16(0x7fff)),
                                           _mm256_set1_epi16(0x7c00));
      auto nan_y = _mm256_cmpgt_epu16_mask(_mm256_and_si256(raw_b, _mm256_set1_epi16(0x7fff)),
                                           _mm256_set1_epi16(0x7c00));
      encoded = _mm256_mask_mov_epi16(encoded, nan_y, raw_b);
      encoded = _mm256_mask_mov_epi16(encoded, nan_x, raw_a);
    }
    if (ftz_out) {
      encoded = _mm256_mask_mov_epi16(encoded, tiny,
                                      _mm256_and_si256(encoded, _mm256_set1_epi16(short(0x8000))));
    }
    out[chunk] = encoded;
  }
  for (int chunk = 0; chunk < 4; ++chunk) {
    _mm256_mask_storeu_epi32(d + 8 * chunk, __mmask8(exec_mask >> (8 * chunk)), out[chunk]);
  }
}
} // namespace

namespace rocjitsu::arith {
// Evaluate ordinary/packed half arithmetic without scalar fallbacks for guest modes.
// Requires validated controls and AVX-512; inactive and unselected storage is preserved.
template <Binary Op, bool Packed>
void half_binary_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                           uint32_t *d, const uint32_t *a, const uint32_t *b, bool exact,
                           bool preserve_input_snan) {
  if constexpr (Packed) {
    constexpr uint64_t kGeneralFlags =
        RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP16_OVFL;
    if (instruction_flags || (flags & kGeneralFlags)) {
      half_binary_packed_general_v4<Op>(flags, exec_mask, instruction_flags, d, a, b, exact,
                                        preserve_input_snan);
      return;
    }
    // Common unmodified RNE path: process 16 contiguous FP16 values per ZMM without setup overhead.
    __m256i out[4];
    for (int chunk = 0; chunk < 4; ++chunk) {
      auto raw_a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + 8 * chunk));
      auto raw_b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 8 * chunk));
      auto x = _mm512_cvt_roundph_ps(raw_a, _MM_FROUND_NO_EXC);
      auto y = _mm512_cvt_roundph_ps(raw_b, _MM_FROUND_NO_EXC);
      __m512 value;
      if constexpr (Op == Binary::Mul) {
        value = _mm512_mul_round_ps(x, y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      } else {
        value = _mm512_add_round_ps(x, y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      }
      __mmask16 any_nan = 0;
      if (exact) {
        any_nan = _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q);
        if (__builtin_expect(any_nan != 0, 0)) {
          value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q), y);
          value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), x);
        }
      }
      auto encoded = _mm512_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      if (__builtin_expect(preserve_input_snan && any_nan != 0, 0)) {
        auto nan_x = _mm256_cmpgt_epu16_mask(_mm256_and_si256(raw_a, _mm256_set1_epi16(0x7fff)),
                                             _mm256_set1_epi16(0x7c00));
        auto nan_y = _mm256_cmpgt_epu16_mask(_mm256_and_si256(raw_b, _mm256_set1_epi16(0x7fff)),
                                             _mm256_set1_epi16(0x7c00));
        encoded = _mm256_mask_mov_epi16(encoded, nan_y, raw_b);
        encoded = _mm256_mask_mov_epi16(encoded, nan_x, raw_a);
      }
      out[chunk] = encoded;
    }
    if (exec_mask == UINT32_MAX) {
      for (int chunk = 0; chunk < 4; ++chunk) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 8 * chunk), out[chunk]);
      }
    } else {
      for (int chunk = 0; chunk < 4; ++chunk) {
        _mm256_mask_storeu_epi32(d + 8 * chunk, __mmask8(exec_mask >> (8 * chunk)), out[chunk]);
      }
    }
    return;
  }
  // Every packed instantiation returned above: v4 instantiates Packed only for
  // Add and Mul, whose one caller sits behind `if constexpr (arithmetic)`, and
  // packed selection leaves through selection_f16_x86_64_v4 before reaching it.
  // The remaining body therefore serves the unpacked halves alone.
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const bool saturate = flags & RJ_INTERNAL_ARITH_FP16_OVFL;
  const int d_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const float scales[] = {1, 2, 4, 0.5f};
  for (int lane = 0; lane < 32; lane += 16) {
    auto a_words = _mm512_loadu_si512(a + lane), b_words = _mm512_loadu_si512(b + lane);
    auto result = _mm512_setzero_si512();
    for (int half = 0; half < (Packed ? 2 : 1); ++half) {
      const uint32_t m =
          Packed ? packed_half_instruction_flags(instruction_flags, half != 0) : instruction_flags;
      auto x = half_input(a_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0, m);
      auto y = half_input(b_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0, m >> 1);
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        x = flush(x);
        y = flush(y);
      }
      if constexpr (Op == Binary::Sub) {
        y = _mm512_xor_ps(y, _mm512_set1_ps(-0.0f));
      }
      if constexpr (Op == Binary::Subrev) {
        x = _mm512_xor_ps(x, _mm512_set1_ps(-0.0f));
      }
      // Half products are exact in FP32. Directed sums and final narrowing use
      // the same direction, so an inexact FP32 sum cannot cross a half boundary.
      __m512 value;
      if constexpr (Op == Binary::Mul) {
        value = _mm512_mul_ps(x, y);
      } else {
        value = add(x, y, rounding);
      }
      if (exact) {
        value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q), y);
        value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), x);
      }
      const unsigned omod = (m >> 6) & 3;
      // Classify before narrowing: a subnormal-grid round-up can still be tiny.
      auto tiny = (omod || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))
                      ? rounds_below(value, 0x38800000, rounding)
                      : __mmask16(0);

      if (omod) {
        if (exact && !Packed) {
          value = half_input(narrow(value, rounding, saturate), 0, 0);
        }
        auto bits = _mm512_castps_si512(value);

        if (omod == 3) {
          auto underflow = rounds_below(value, 0x39000000, rounding);
          bits = _mm512_mask_and_epi32(bits, underflow, bits, _mm512_set1_epi32(0x80000000U));
        }
        bits = _mm512_mask_mov_epi32(bits, tiny, _mm512_setzero_si512());
        value = _mm512_mul_ps(_mm512_castsi512_ps(bits), _mm512_set1_ps(scales[omod]));
      }
      if (m & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        auto clamped = _mm512_min_ps(_mm512_max_ps(value, _mm512_setzero_ps()), _mm512_set1_ps(1));
        value =
            flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
                ? _mm512_mask_mov_ps(clamped, _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q), value)
                : clamped;
      }
      auto encoded = narrow(value, rounding, saturate);
      {
        if (preserve_input_snan &&
            (!(m & RJ_INTERNAL_ARITH_ALU_CLAMP) || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
          // Conversion quiets sNaNs; restore the selected source with its input modifiers.
          auto raw_half = [](__m512i words, int shift, bool abs, bool negate) {
            auto bits = _mm512_and_si512(_mm512_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                                         _mm512_set1_epi32(abs ? 0x7fff : 0xffff));
            return _mm512_xor_si512(bits, _mm512_set1_epi32(negate ? 0x8000 : 0));
          };
          auto raw_x = raw_half(a_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0,
                                m & RJ_INTERNAL_ARITH_ALU_ABS_A,
                                bool(m & RJ_INTERNAL_ARITH_ALU_NEG_A) != (Op == Binary::Subrev));
          auto raw_y = raw_half(b_words, m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0,
                                m & RJ_INTERNAL_ARITH_ALU_ABS_B,
                                bool(m & RJ_INTERNAL_ARITH_ALU_NEG_B) != (Op == Binary::Sub));
          auto nan_x = _mm512_cmpgt_epi32_mask(_mm512_and_si512(raw_x, _mm512_set1_epi32(0x7fff)),
                                               _mm512_set1_epi32(0x7c00));
          auto nan_y = _mm512_cmpgt_epi32_mask(_mm512_and_si512(raw_y, _mm512_set1_epi32(0x7fff)),
                                               _mm512_set1_epi32(0x7c00));
          encoded = _mm512_mask_mov_epi32(encoded, nan_y, raw_y);
          encoded = _mm512_mask_mov_epi32(encoded, nan_x, raw_x);
        }
      }
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {

        encoded = _mm512_mask_and_epi32(encoded, tiny, encoded, _mm512_set1_epi32(0x8000));
      }

      result = _mm512_or_si512(
          result, _mm512_sll_epi32(encoded, _mm_cvtsi32_si128(Packed ? half * 16 : d_shift)));
    }
    if constexpr (!Packed) {
      auto old = _mm512_loadu_si512(d + lane);
      result = _mm512_or_si512(
          result, _mm512_and_si512(old, _mm512_set1_epi32(d_shift ? 0xffff : int(0xffff0000U))));
    }
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), result);
  }
}

template void half_binary_x86_64_v4<Binary::Add, false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *, bool,
                                                        bool);
template void half_binary_x86_64_v4<Binary::Sub, false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *, bool,
                                                        bool);
template void half_binary_x86_64_v4<Binary::Subrev, false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                           const uint32_t *, const uint32_t *, bool,
                                                           bool);
template void half_binary_x86_64_v4<Binary::Mul, false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *, bool,
                                                        bool);
template void half_binary_x86_64_v4<Binary::Add, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool);
template void half_binary_x86_64_v4<Binary::Mul, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool);
} // namespace rocjitsu::arith
