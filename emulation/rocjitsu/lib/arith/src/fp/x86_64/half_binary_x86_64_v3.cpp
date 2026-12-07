// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP16 add/subtract/multiply, including packed forms and guest FP status and min/max
// selection. CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/packed_alu.h"
#include "common/x86_64/half_x86_64_v3.h"
#include "fp/binary.h"
#include "fp/binary_impl.h"
#include "fp/half_binary.h"
#include "fp/scalar_repair.h"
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

} // namespace

// Evaluate FP16 binary arithmetic. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <Binary Op, bool Packed, bool Report>
static uint32_t half_binary_wave(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                                 uint32_t *d, const uint32_t *a, const uint32_t *b, bool exact,
                                 bool preserve_input_snan, HalfOutputPolicy output) {
  uint32_t causes = 0;
  const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
  constexpr bool arithmetic = rocjitsu::arith::is_arithmetic(Op);
  constexpr bool legacy = Op == Binary::MinLegacy || Op == Binary::MaxLegacy ||
                          Op == Binary::MinLegacyCdna || Op == Binary::MaxLegacyCdna;
  constexpr bool preserve_nan_inputs = legacy || Op == Binary::Minimum || Op == Binary::Maximum;
  uint32_t instruction_flag_cases[] = {
      Packed ? packed_half_instruction_flags(instruction_flags, false) : instruction_flags,
      packed_half_instruction_flags(instruction_flags, true)};
  int d_shift = instruction_flags & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
  auto keep = _mm256_set1_epi32(d_shift ? 65535 : -65536);
  const float scales[] = {1, 2, 4, 0.5f};
  for (int lane = 0; lane < 32; lane += 8) {
    auto a_words = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    auto b_words = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    auto result = _mm256_setzero_si256();
    for (int half = 0; half < (Packed ? 2 : 1); ++half) {
      uint32_t m = instruction_flag_cases[half];
      auto x = half_input<preserve_nan_inputs>(a_words, m & RJ_ARITH_ALU_HIGH_A ? 16 : 0, m);
      auto y = half_input<preserve_nan_inputs>(b_words, m & RJ_ARITH_ALU_HIGH_B ? 16 : 0, m >> 1);
      if ((flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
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
        value = minmax_legacy<maximum, first_nan>(x, y, flags & RJ_ARITH_FP_IEEE_MODE);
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

      // Use guest rounding on the unrounded result, before Compatibility narrowing.
      auto tiny = _mm256_setzero_si256();
      if (arithmetic &&
          ((flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) || (m & RJ_ARITH_ALU_OMOD_MASK))) {
        if (output.rounded_tininess) {
          auto encoded = half_narrow(value, flags & RJ_ARITH_FP16_OVFL, rounding);
          tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400),
                                    _mm256_and_si256(encoded, _mm256_set1_epi32(0x7fff)));
        } else {
          tiny = rounds_below(value, 0x38800000, rounding);
        }
      }
      if (arithmetic && exact) {
        // Preserve source priority and the explicit subtraction sign flip on NaNs.
        value = _mm256_blendv_ps(value, y, _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
        value = _mm256_blendv_ps(value, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
      }
      if (m & RJ_ARITH_ALU_OMOD_MASK) {
        if (arithmetic && !output.scale_before_rounding) {
          // OMOD turns a tiny result into +0, before Compatibility rounds the others.
          value = _mm256_andnot_ps(_mm256_castsi256_ps(tiny), value);
        }
        if (arithmetic && exact && !Packed && !output.scale_before_rounding) {
          // Narrow and widen in registers; ordinary Loose needs neither conversion.
          auto narrowed = half_narrow(value, flags & RJ_ARITH_FP16_OVFL, rounding);
          value = _mm256_cvtph_ps(_mm_packus_epi32(_mm256_castsi256_si128(narrowed),
                                                   _mm256_extracti128_si256(narrowed, 1)));
        }
        if constexpr (arithmetic) {
          if (!output.scale_before_rounding &&
              (m & RJ_ARITH_ALU_OMOD_MASK) == RJ_ARITH_ALU_OMOD_HALF) {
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
        }
      }
      if (m & RJ_ARITH_ALU_CLAMP) {
        auto clamped = _mm256_min_ps(_mm256_max_ps(value, _mm256_setzero_ps()), _mm256_set1_ps(1));
        if (flags & RJ_ARITH_FP_DX10_CLAMP_OFF) {
          auto magnitude =
              _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(INT32_MAX));
          auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
          clamped = _mm256_blendv_ps(clamped, value, _mm256_castsi256_ps(nan));
        }
        value = clamped;
      }
      auto encoded =
          half_narrow<legacy>(value, flags & RJ_ARITH_FP16_OVFL, arithmetic ? rounding : 0);
      if constexpr (arithmetic) {
        // DX10_CLAMP off lets a NaN through CLAMP, so the selected sNaN is restored as well.
        if (preserve_input_snan &&
            (!(m & RJ_ARITH_ALU_CLAMP) || (flags & RJ_ARITH_FP_DX10_CLAMP_OFF))) {
          // Restore selected raw sNaNs, with ABS, NEG and the SUB sign flip, after F16C has
          // quieted them.
          auto raw_half = [](__m256i words, int shift, bool abs, bool negate) {
            auto bits = _mm256_and_si256(_mm256_srl_epi32(words, _mm_cvtsi32_si128(shift)),
                                         _mm256_set1_epi32(abs ? 0x7fff : 0xffff));
            return _mm256_xor_si256(bits, _mm256_set1_epi32(negate ? 0x8000 : 0));
          };
          auto raw_x = raw_half(a_words, m & RJ_ARITH_ALU_HIGH_A ? 16 : 0, m & RJ_ARITH_ALU_ABS_A,
                                bool(m & RJ_ARITH_ALU_NEG_A) != (Op == Binary::Subrev));
          auto raw_y = raw_half(b_words, m & RJ_ARITH_ALU_HIGH_B ? 16 : 0, m & RJ_ARITH_ALU_ABS_B,
                                bool(m & RJ_ARITH_ALU_NEG_B) != (Op == Binary::Sub));
          auto nan_x = _mm256_cmpgt_epi32(_mm256_and_si256(raw_x, _mm256_set1_epi32(0x7fff)),
                                          _mm256_set1_epi32(0x7c00));
          auto nan_y = _mm256_cmpgt_epi32(_mm256_and_si256(raw_y, _mm256_set1_epi32(0x7fff)),
                                          _mm256_set1_epi32(0x7c00));
          encoded = _mm256_blendv_epi8(encoded, raw_y, nan_y);
          encoded = _mm256_blendv_epi8(encoded, raw_x, nan_x);
        }
      }
      // Every subnormal result is tiny; OMOD has already zeroed tiny results.
      if (arithmetic && (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
        if (output.rounded_tininess) {
          tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400),
                                    _mm256_and_si256(encoded, _mm256_set1_epi32(0x7fff)));
        }
        auto sign = _mm256_and_si256(encoded, _mm256_set1_epi32(0x8000));
        encoded = _mm256_blendv_epi8(encoded, sign, tiny);
      }
      if (output.scale_before_rounding && (m & RJ_ARITH_ALU_OMOD_MASK)) {
        auto tiny_result = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400),
                                              _mm256_and_si256(encoded, _mm256_set1_epi32(0x7fff)));
        encoded = _mm256_andnot_si256(tiny_result, encoded);
      }
      if constexpr (Report) {
        const auto magnitude = _mm256_set1_epi32(0x7fff);
        const auto ax = _mm256_and_si256(
            _mm256_srl_epi32(a_words, _mm_cvtsi32_si128((m & RJ_ARITH_ALU_HIGH_A) ? 16 : 0)),
            magnitude);
        const auto by = _mm256_and_si256(
            _mm256_srl_epi32(b_words, _mm_cvtsi32_si128((m & RJ_ARITH_ALU_HIGH_B) ? 16 : 0)),
            magnitude);
        const auto mag = _mm256_and_si256(encoded, magnitude);
        const auto norm = [](__m256i bits) {
          return _mm256_and_si256(_mm256_cmpgt_epi32(bits, _mm256_set1_epi32(0x3ff)),
                                  _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7c00), bits));
        };
        const auto interior = _mm256_and_si256(_mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x400)),
                                               _mm256_cmpgt_epi32(_mm256_set1_epi32(0x77ff), mag));
        const unsigned active = (exec_mask >> lane) & 255;
        const unsigned normal =
            active & unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(
                         _mm256_and_si256(interior, _mm256_and_si256(norm(ax), norm(by))))));
        for (unsigned special = active & ~normal; special; special &= special - 1) {
          const unsigned i = lane + __builtin_ctz(special);
          auto source = [](uint32_t word, uint32_t mode, unsigned index) -> uint16_t {
            uint16_t h = uint16_t(word >> ((mode & (RJ_ARITH_ALU_HIGH_A << index)) ? 16 : 0));
            if (mode & (RJ_ARITH_ALU_ABS_A << index)) {
              h &= 0x7fff;
            }
            return h ^ ((mode & (RJ_ARITH_ALU_NEG_A << index)) ? 0x8000 : 0);
          };
          const uint16_t l = source(a[i], m, 0), r = source(b[i], m, 1);
          if constexpr (Op == Binary::Mul) {
            repair_fma_f16(l, r, 0, flags, 0, false, &causes);
          } else if constexpr (Op == Binary::Subrev) {
            repair_fma_f16(r, 0x3c00, l ^ 0x8000, flags, 0, false, &causes);
          } else {
            repair_fma_f16(l, 0x3c00, Op == Binary::Sub ? r ^ 0x8000 : r, flags, 0, false, &causes);
          }
        }
        if (normal && !(causes & RJ_ARITH_EXCEPTION_INEXACT)) {
          const __m256 rounded = half_input(encoded, 0, 0);
          unsigned discarded;
          if constexpr (Op == Binary::Mul) {
            // A normal FP16 product fits in FP32 (22 significant bits).
            discarded = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(value, rounded, _CMP_NEQ_UQ)));
          } else {
            // Any finite sum of two FP16 inputs fits exactly in FP64, even far apart.
            const auto compare = [](__m128 a, __m128 b, __m128 r) {
              return unsigned(_mm256_movemask_pd(
                  _mm256_cmp_pd(_mm256_add_pd(_mm256_cvtps_pd(a), _mm256_cvtps_pd(b)),
                                _mm256_cvtps_pd(r), _CMP_NEQ_UQ)));
            };
            discarded = compare(_mm256_castps256_ps128(x), _mm256_castps256_ps128(y),
                                _mm256_castps256_ps128(rounded)) |
                        (compare(_mm256_extractf128_ps(x, 1), _mm256_extractf128_ps(y, 1),
                                 _mm256_extractf128_ps(rounded, 1))
                         << 4);
          }
          if (discarded & normal) {
            causes |= RJ_ARITH_EXCEPTION_INEXACT;
          }
        }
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
  return causes;
}

template <Binary Op, bool Packed>
void half_binary_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                           const uint32_t *a, const uint32_t *b, bool exact,
                           bool preserve_input_snan, HalfOutputPolicy output) {
  half_binary_wave<Op, Packed, false>(flags, exec_mask, mode, d, a, b, exact, preserve_input_snan,
                                      output);
}

uint32_t half_binary_status_x86_64_v3(Binary op, uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                      uint32_t *d, const uint32_t *a, const uint32_t *b, bool rdna3,
                                      bool packed) {
  const bool keep_snan = rdna3 && !(flags & RJ_ARITH_FP_IEEE_MODE);
  switch (op) {
  case Binary::Add:
    if (packed) {
      return half_binary_wave<Binary::Add, true, true>(flags, exec_mask, mode, d, a, b, true,
                                                       keep_snan, {});
    }
    return half_binary_wave<Binary::Add, false, true>(flags, exec_mask, mode, d, a, b, true,
                                                      keep_snan, {});
  case Binary::Sub:
    return half_binary_wave<Binary::Sub, false, true>(flags, exec_mask, mode, d, a, b, true,
                                                      keep_snan, {});
  case Binary::Subrev:
    return half_binary_wave<Binary::Subrev, false, true>(flags, exec_mask, mode, d, a, b, true,
                                                         keep_snan, {});
  case Binary::Mul:
    if (packed) {
      return half_binary_wave<Binary::Mul, true, true>(flags, exec_mask, mode, d, a, b, true,
                                                       keep_snan, {});
    }
    return half_binary_wave<Binary::Mul, false, true>(flags, exec_mask, mode, d, a, b, true,
                                                      keep_snan, {});
  default:
    __builtin_unreachable();
  }
}

template void half_binary_x86_64_v3<Binary::Add>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *, const uint32_t *, bool, bool,
                                                 HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Sub>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *, const uint32_t *, bool, bool,
                                                 HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Subrev>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                    const uint32_t *, const uint32_t *, bool, bool,
                                                    HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Mul>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *, const uint32_t *, bool, bool,
                                                 HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MinNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                    const uint32_t *, const uint32_t *, bool, bool,
                                                    HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MaxNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                    const uint32_t *, const uint32_t *, bool, bool,
                                                    HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Minimum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, const uint32_t *, bool, bool,
                                                     HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Maximum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *, const uint32_t *, bool, bool,
                                                     HalfOutputPolicy);

template void half_binary_x86_64_v3<Binary::Add, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Mul, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MinNum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *, bool,
                                                          bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MaxNum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *, bool,
                                                          bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Minimum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                           const uint32_t *, const uint32_t *, bool,
                                                           bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::Maximum, true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                           const uint32_t *, const uint32_t *, bool,
                                                           bool, HalfOutputPolicy);

template void half_binary_x86_64_v3<Binary::MinLegacy>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MaxLegacy>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *, bool,
                                                       bool, HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MinLegacy, true>(uint64_t, uint32_t, uint32_t,
                                                             uint32_t *, const uint32_t *,
                                                             const uint32_t *, bool, bool,
                                                             HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MaxLegacy, true>(uint64_t, uint32_t, uint32_t,
                                                             uint32_t *, const uint32_t *,
                                                             const uint32_t *, bool, bool,
                                                             HalfOutputPolicy);

template void half_binary_x86_64_v3<Binary::MinLegacyCdna, false>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  const uint32_t *, bool, bool,
                                                                  HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MaxLegacyCdna, false>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  const uint32_t *, bool, bool,
                                                                  HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MinLegacyCdna, true>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *,
                                                                 const uint32_t *, bool, bool,
                                                                 HalfOutputPolicy);
template void half_binary_x86_64_v3<Binary::MaxLegacyCdna, true>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *,
                                                                 const uint32_t *, bool, bool,
                                                                 HalfOutputPolicy);

} // namespace rocjitsu::arith
