// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 add/subtract/multiply, including packed forms and guest FP status and min/max selection.
// Owns public entry points and their validation/dispatch policy.

#include "fp/half_binary.h"
#include "common/alu.h"
#include "common/float_encoding.h"
#include "common/packed_alu.h"
#include "common/sdwa_dispatch.h"
#include "common/validation.h"
#include "fp/binary.h"
#include "fp/binary_impl.h"
#include "fp/float_output.h"
#include "fp/half_fma_scalar.h"
#include "fp/minmax_impl.h"
#include "fp/selection_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Guest-mode packed ADD/MUL follows rocjitsu fp_mode::packed_binary_f16.
// Finite FP16 addition and multiplication are exact in FP64; narrow with
// integer rounding rather than changing the CPU environment.
template <rocjitsu::arith::Binary Op, bool Rdna3>
int packed_arithmetic_modes(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                            uint32_t *const *d, const uint32_t *const *a,
                            const uint32_t *const *b) {
  static_assert(Op == rocjitsu::arith::Binary::Add || Op == rocjitsu::arith::Binary::Mul);
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  uint32_t result[32] = {};
  for (int lane = 0; lane < 32; ++lane) {
    for (int half = 0; half < 2; ++half) {
      const uint32_t m =
          rocjitsu::arith::packed_half_instruction_flags(instruction_flags, half != 0);
      uint16_t x = uint16_t(a[0][lane] >> (m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
      uint16_t y = uint16_t(b[0][lane] >> (m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0));
      if (m & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        x ^= 0x8000;
      }
      if (m & RJ_INTERNAL_ARITH_ALU_NEG_B) {
        y ^= 0x8000;
      }
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        if ((x & 0x7fff) < 0x400) {
          x &= 0x8000;
        }
        if ((y & 0x7fff) < 0x400) {
          y &= 0x8000;
        }
      }
      const uint16_t mx = x & 0x7fff, my = y & 0x7fff;
      uint16_t encoded;
      // Finite results keep their exact value for the tininess test.
      double value = __builtin_inf();
      if (mx > 0x7c00 || my > 0x7c00) {
        encoded = (mx > 0x7c00 ? x : y) |
                  ((!Rdna3 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) ? 0x200 : 0);
      } else if constexpr (Op == rocjitsu::arith::Binary::Add) {
        if (mx == 0x7c00 && my == 0x7c00 && ((x ^ y) & 0x8000)) {
          encoded = 0xfe00;
        } else if (mx == 0x7c00 || my == 0x7c00) {
          encoded = mx == 0x7c00 ? x : y;
        } else {
          value =
              double(rocjitsu::arith::f16_to_float(x)) + double(rocjitsu::arith::f16_to_float(y));
          if (value == 0 && ((x ^ y) & 0x8000)) {
            value = rounding == 2 ? -0.0 : 0.0;
          }
          encoded = rocjitsu::arith::half_fma_narrow(rocjitsu::arith::bit_cast<uint64_t>(value),
                                                     flags & RJ_INTERNAL_ARITH_FP16_OVFL, rounding);
        }
      } else {
        if ((mx == 0 && my == 0x7c00) || (my == 0 && mx == 0x7c00)) {
          encoded = 0xfe00;
        } else if (mx == 0x7c00 || my == 0x7c00) {
          encoded = ((x ^ y) & 0x8000) | 0x7c00;
        } else {
          value =
              double(rocjitsu::arith::f16_to_float(x)) * double(rocjitsu::arith::f16_to_float(y));
          encoded = rocjitsu::arith::half_fma_narrow(rocjitsu::arith::bit_cast<uint64_t>(value),
                                                     flags & RJ_INTERNAL_ARITH_FP16_OVFL, rounding);
        }
      }
      const bool preserve_nan =
          Rdna3 && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) && (encoded & 0x7fff) > 0x7c00;
      if ((m & RJ_INTERNAL_ARITH_ALU_CLAMP) && !preserve_nan) {
        encoded = rocjitsu::arith::half_fma_clamp(encoded);
      }

      // Tininess is judged after rounding: a product that reaches the smallest normal only
      // on the subnormal grid still flushes. Every subnormal result is tiny.
      if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
          (rocjitsu::arith::half_rounds_below(value, 0x1p-14, rounding))) {
        encoded &= 0x8000;
      }
      result[lane] |= uint32_t(encoded) << (half * 16);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Ordinary directed ADD/SUB/MUL follows rocjitsu fp_mode::arithmetic_f16:
// finite FP16 operands produce an exact FP64 intermediate, then integer
// narrowing applies the guest rounding mode without changing host controls.
template <rocjitsu::arith::Binary Op, bool Rdna3>
int arithmetic_modes(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                     uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                     bool exact, bool preserve_input_snan, bool negative_invalid_qnan = false) {
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned a_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  const unsigned b_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
  const unsigned d_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const unsigned omod = (instruction_flags >> 6) & 3;
  uint16_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    uint16_t x = uint16_t(a[0][lane] >> a_shift);
    uint16_t y = uint16_t(b[0][lane] >> b_shift);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      if ((x & 0x7fff) < 0x400) {
        x &= 0x8000;
      }
      if ((y & 0x7fff) < 0x400) {
        y &= 0x8000;
      }
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      x &= 0x7fff;
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_B) {
      y &= 0x7fff;
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      x ^= 0x8000;
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_B) {
      y ^= 0x8000;
    }
    if constexpr (Op == rocjitsu::arith::Binary::Sub) {
      y ^= 0x8000;
    }
    if constexpr (Op == rocjitsu::arith::Binary::Subrev) {
      x ^= 0x8000;
    }
    const double lhs = rocjitsu::arith::f16_to_float(x), rhs = rocjitsu::arith::f16_to_float(y);
    double value;
    if constexpr (Op == rocjitsu::arith::Binary::Mul) {
      value = lhs * rhs;
    } else {
      value = lhs + rhs;
      if (value == 0 && ((x ^ y) & 0x8000)) {
        value = rounding == 2 ? -0.0 : 0.0;
      }
    }
    // Hardware returns the first NaN source; host ADD/MUL need not.
    if (exact) {
      if (__builtin_isnan(lhs)) {
        value = lhs;
      } else if (__builtin_isnan(rhs)) {
        value = rhs;
      }
    }
    // The exact value is tiny if it rounds below the smallest normal at FP16 precision,
    // even when subnormal rounding reaches it. OMOD and output flushing both use this test.
    const bool tiny = rocjitsu::arith::half_rounds_below(value, 0x1p-14, rounding);
    // Hardware rounds to FP16 before OMOD. Loose keeps the wider result so that scaling
    // and destination rounding can be combined.
    if (exact && omod && __builtin_isfinite(value)) {
      value = rocjitsu::arith::f16_to_float(
          rocjitsu::arith::half_fma_narrow(rocjitsu::arith::bit_cast<uint64_t>(value),
                                           flags & RJ_INTERNAL_ARITH_FP16_OVFL, rounding));
    }
    if (omod) {
      // Halving gives a signed zero when the rounded result has the smallest exponent.
      if (tiny) {
        value = 0;
      } else if (omod == 3 && rocjitsu::arith::half_rounds_below(value, 0x1p-13, rounding)) {
        value = value < 0 ? -0.0 : 0.0;
      }
      const double scales[] = {1, 2, 4, 0.5};
      value *= scales[omod];
    }
    if (exact && __builtin_isnan(value)) {
      if (negative_invalid_qnan && !__builtin_isnan(lhs) && !__builtin_isnan(rhs)) {
        value = rocjitsu::arith::bit_cast<double>(uint64_t(0xfff8000000000000ULL));
      } else {
        value = rocjitsu::arith::bit_cast<double>(rocjitsu::arith::bit_cast<uint64_t>(value) |
                                                  0x0008000000000000ULL);
      }
    }
    const bool nan = value != value;
    if ((instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
        !(nan && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
      value = !(value > 0) ? 0 : value > 1 ? 1 : value;
    }

    // The finite narrowing helper excludes NaNs/infinities.
    const uint64_t magnitude = rocjitsu::arith::double_bits(value) & 0x7fffffffffffffffULL;
    uint16_t encoded =
        magnitude >= 0x7ff0000000000000ULL
            ? rocjitsu::arith::float_to_f16(float(value), flags & RJ_INTERNAL_ARITH_FP16_OVFL)
            : rocjitsu::arith::half_fma_narrow(rocjitsu::arith::bit_cast<uint64_t>(value),
                                               flags & RJ_INTERNAL_ARITH_FP16_OVFL, rounding);
    // OMOD has already zeroed tiny results; scaled results are normal.
    if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && (tiny)) {
      encoded &= 0x8000;
    }

    // An unclamped NaN result keeps the selected input NaN unquieted.
    if (preserve_input_snan && (encoded & 0x7fff) > 0x7c00) {
      if ((x & 0x7fff) > 0x7c00) {
        encoded = x;
      } else if ((y & 0x7fff) > 0x7c00) {
        encoded = y;
      }
    }
    result[lane] = encoded;
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = (d[0][lane] & ~(0xffffU << d_shift)) | (uint32_t(result[lane]) << d_shift);
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Computes masked scalar results; GuestDenormals enables guest input/output flushing.
template <rocjitsu::arith::Binary Op, bool Packed, bool GuestDenormals, bool Rdna3>
[[gnu::noinline]] int
half_binary_scalar(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                   uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                   bool exact, bool preserve_input_snan, bool negative_invalid_qnan = false) {
  constexpr bool arithmetic = rocjitsu::arith::is_arithmetic(Op);
  // Each packed result half has independent source-half selectors and sign modifiers.
  uint32_t modes[] = {Packed
                          ? rocjitsu::arith::packed_half_instruction_flags(instruction_flags, false)
                          : uint32_t(instruction_flags),
                      rocjitsu::arith::packed_half_instruction_flags(instruction_flags, true)};
  int d_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = 0;
    for (int half = 0; half < (Packed ? 2 : 1); ++half) {
      uint32_t m = modes[half];
      int a_shift = m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
      int b_shift = m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
      uint16_t a_bits = uint16_t(a[0][lane] >> a_shift);
      uint16_t b_bits = uint16_t(b[0][lane] >> b_shift);
      if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
        if ((a_bits & 0x7fff) < 0x0400) {
          a_bits &= 0x8000;
        }
        if ((b_bits & 0x7fff) < 0x0400) {
          b_bits &= 0x8000;
        }
      }
      float x = rocjitsu::arith::alu_input(
          rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(a_bits)), m);
      float y = rocjitsu::arith::alu_input(
          rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(b_bits)), m >> 1);
      float value;
      if constexpr (Op == rocjitsu::arith::Binary::Add) {
        value = x + y;
      }
      if constexpr (Op == rocjitsu::arith::Binary::Sub) {
        y = rocjitsu::arith::as_float(rocjitsu::arith::as_bits(y) ^ 0x80000000U);
        value = x + y;
      }
      if constexpr (Op == rocjitsu::arith::Binary::Subrev) {
        x = rocjitsu::arith::as_float(rocjitsu::arith::as_bits(x) ^ 0x80000000U);
        value = x + y;
      }
      if constexpr (Op == rocjitsu::arith::Binary::Mul) {
        value = x * y;
      }
      if constexpr (Op == rocjitsu::arith::Binary::MinLegacy ||
                    Op == rocjitsu::arith::Binary::MaxLegacy ||
                    Op == rocjitsu::arith::Binary::MinLegacyCdna ||
                    Op == rocjitsu::arith::Binary::MaxLegacyCdna) {
        constexpr bool maximum = Op == rocjitsu::arith::Binary::MaxLegacy ||
                                 Op == rocjitsu::arith::Binary::MaxLegacyCdna;
        constexpr bool first_nan = Op != rocjitsu::arith::Binary::MinLegacyCdna &&
                                   Op != rocjitsu::arith::Binary::MaxLegacyCdna;
        value = rocjitsu::arith::minmax_legacy<maximum, first_nan>(
            x, y, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
      }
      if constexpr (Op == rocjitsu::arith::Binary::MinNum) {
        value = rocjitsu::arith::minmax<false, false>(x, y);
      }
      if constexpr (Op == rocjitsu::arith::Binary::MaxNum) {
        value = rocjitsu::arith::minmax<true, false>(x, y);
      }
      if constexpr (Op == rocjitsu::arith::Binary::Minimum) {
        value = rocjitsu::arith::minmax<false, true>(x, y);
      }
      if constexpr (Op == rocjitsu::arith::Binary::Maximum) {
        value = rocjitsu::arith::minmax<true, true>(x, y);
      }

      // FP16 sums and products are exact in FP32 near the smallest normal, so this is
      // tininess after rounding: subnormal rounding may still reach the smallest normal.
      const bool tiny =
          arithmetic && (rocjitsu::arith::half_rounds_below(double(value), 0x1p-14, 0));

      // Host subtraction may keep a NaN subtrahend's old sign, and host ADD
      // need not preserve the guest's first-source NaN priority.
      if (arithmetic && exact) {
        if (__builtin_isnan(x)) {
          value = x;
        } else if (__builtin_isnan(y)) {
          value = y;
        }
      }
      if (arithmetic && !Packed && (m & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) {
        // OMOD turns a tiny result into +0. Hardware rounds the others before scaling.
        if (tiny) {
          value = 0;
        } else if (exact) {
          value = rocjitsu::arith::f16_to_float(
              rocjitsu::arith::float_to_f16(value, flags & RJ_INTERNAL_ARITH_FP16_OVFL));
        }
      }
      if (arithmetic && exact && __builtin_isnan(value)) {
        if (negative_invalid_qnan && !__builtin_isnan(x) && !__builtin_isnan(y)) {
          value = rocjitsu::arith::as_float(0xffc00000U);
        } else {
          value = rocjitsu::arith::as_float(rocjitsu::arith::as_bits(value) | 0x00400000U);
        }
      }
      if ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
          (rocjitsu::arith::as_bits(value) & 0x7fffffff) > 0x7f800000) {
        m &= ~RJ_INTERNAL_ARITH_ALU_CLAMP;
      }
      uint16_t encoded;
      if constexpr (arithmetic) {
        encoded = rocjitsu::arith::float_to_f16(
            rocjitsu::arith::alu_output_f16</*AfterRounding=*/true>(value, m),
            flags & RJ_INTERNAL_ARITH_FP16_OVFL);
      } else {
        encoded = uint16_t(rocjitsu::arith::selection_output<16>(
            rocjitsu::arith::float_to_f16(value, false), m, flags));
      }
      if constexpr (Rdna3 && arithmetic) {
        // gfx11 preserves input sNaNs when IEEE is clear. The FP32/FP16 conversions are
        // bit-exact for NaNs, so the modified source keeps its signaling bit.
        if (preserve_input_snan && !(m & RJ_INTERNAL_ARITH_ALU_CLAMP)) {
          if (__builtin_isnan(x)) {
            encoded = rocjitsu::arith::float_to_f16(x);
          } else if (__builtin_isnan(y)) {
            encoded = rocjitsu::arith::float_to_f16(y);
          }
        }
      }
      // Every subnormal result is tiny; OMOD has already zeroed tiny results.
      if (GuestDenormals && arithmetic && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
          (tiny)) {
        encoded &= 0x8000;
      }

      result[lane] |= uint32_t(encoded) << (16 * half);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      if constexpr (Packed) {
        d[0][lane] = result[lane];
      } else {
        d[0][lane] = (d[0][lane] & ~(0xffffU << d_shift)) | (result[lane] << d_shift);
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP16 binary arithmetic or selection for the selected lanes. Reject invalid controls
// before changing outputs. exact applies the hardware stages the captures show (first-source NaN
// priority, FP16 rounding before OMOD, quieting); Loose may skip them.
template <rocjitsu::arith::Binary Op, bool Packed = false, bool Rdna3 = false,
          bool ExactCapable = Packed>
int half_binary(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, bool exact = false,
                bool negative_invalid_qnan = false, bool force_quiet_snan = false) {
  if (instruction_flags >> 32) {
    if constexpr (!Packed) {
      return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                          [&](uint32_t exec_mask, const uint32_t *const *source) {
                                            return half_binary<Op, Packed, Rdna3, ExactCapable>(
                                                flags, exec_mask, uint32_t(instruction_flags), d,
                                                source, b, exact, negative_invalid_qnan,
                                                force_quiet_snan);
                                          });
    } else {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }

  const uint32_t known = Packed
                             ? RJ_INTERNAL_ARITH_PK_NEG_LO_A | RJ_INTERNAL_ARITH_PK_NEG_LO_B |
                                   RJ_INTERNAL_ARITH_PK_NEG_HI_A | RJ_INTERNAL_ARITH_PK_NEG_HI_B |
                                   RJ_INTERNAL_ARITH_PK_CLAMP | RJ_INTERNAL_ARITH_PK_LO_A_HIGH |
                                   RJ_INTERNAL_ARITH_PK_LO_B_HIGH | RJ_INTERNAL_ARITH_PK_HI_A_LOW |
                                   RJ_INTERNAL_ARITH_PK_HI_B_LOW
                             : RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                   RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                   RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_CLAMP |
                                   RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
                                   RJ_INTERNAL_ARITH_ALU_HIGH_D;
  constexpr bool arithmetic = rocjitsu::arith::is_arithmetic(Op);
  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE;

  constexpr uint64_t mode_flags =
      RJ_INTERNAL_ARITH_FP_ROUND_MASK | (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (int error =
          rocjitsu::arith::validate(flags, instruction_flags & ~known, fp_flags | mode_flags)) {
    return error;
  }
  // RDNA3/RDNA4 entries opt in to strict exact; CDNA, gfx1250 and RDNA2 adapters opt out.
  constexpr bool exact_capable = ExactCapable;
  if (arithmetic && !exact_capable &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if constexpr (Rdna3 && !Packed) {
    instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  // Packed exact arithmetic uses the same SIMD backends as unpacked exact arithmetic.
  const bool exact_mode =
      exact || (Packed && arithmetic && exact_capable && rocjitsu::arith::is_exact(flags));
  // gfx11 keeps signaling NaN inputs when IEEE is clear.
  const bool preserve_input_snan =
      !force_quiet_snan && Rdna3 && exact_mode && !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (rocjitsu::arith::is_selection(Op)) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::selection_f16_x86_64_v4(Op, Packed, flags, exec_mask,
                                               uint32_t(instruction_flags), d[0], a[0], b[0]);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  if constexpr (arithmetic) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::half_binary_x86_64_v4<Op, Packed>(flags, exec_mask,
                                                         uint32_t(instruction_flags), d[0], a[0],
                                                         b[0], exact_mode, preserve_input_snan);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::half_binary_x86_64_v3<Op, Packed>(flags, exec_mask, instruction_flags, d[0],
                                                       a[0], b[0], exact_mode, preserve_input_snan);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  if constexpr (!Packed && arithmetic) {
    if (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) {
      return arithmetic_modes<Op, Rdna3>(flags, exec_mask, uint32_t(instruction_flags), d, a, b,
                                         exact_mode, preserve_input_snan, negative_invalid_qnan);
    }
  }
  if constexpr (Packed && arithmetic) {
    if (exact_mode || (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) ||
        ((instruction_flags & RJ_INTERNAL_ARITH_PK_CLAMP) &&
         (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
      return packed_arithmetic_modes<Op, Rdna3>(flags, exec_mask, uint32_t(instruction_flags), d, a,
                                                b);
    }
  }
  if constexpr (Packed) {
    if (!(flags & (RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                   RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
      return half_binary_scalar<Op, Packed, false, Rdna3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, exact, preserve_input_snan,
                                                          negative_invalid_qnan);
    }
  }
  return half_binary_scalar<Op, Packed, true, Rdna3>(flags, exec_mask, instruction_flags, d, a, b,
                                                     exact, preserve_input_snan,
                                                     negative_invalid_qnan);
}

// Evaluate FP16 binary arithmetic or selection for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Binary Op, bool Packed = false, bool Rdna3 = false,
          bool ExactCapable = Packed>
int half_binary_wave64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                       uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                       bool exact = false, bool negative_invalid_qnan = false,
                       bool force_quiet_snan = false) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = half_binary<Op, Packed, Rdna3, ExactCapable>(
          flags, 0, instruction_flags, nullptr, nullptr, nullptr, exact, negative_invalid_qnan,
          force_quiet_snan)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags =
        rocjitsu::arith::dpp_half_wave_instruction_flags(instruction_flags, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32;
    if (int error = half_binary<Op, Packed, Rdna3, ExactCapable>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &x, &y, exact,
            negative_invalid_qnan, force_quiet_snan)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Packed selection uses the ordinary FP16 cause rule independently on each
// selected result half. The destination may alias either complete input word.
template <rocjitsu::arith::Binary Op, typename Mask, typename Numeric>
int rdna_packed_selection(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                          const uint32_t *const *a, const uint32_t *const *b, uint32_t *status,
                          Numeric numeric) {
  using namespace rocjitsu::arith;
  if (int error = validate_semantics(flags)) {
    return error;
  }
  const uint64_t value_flags = without_fp_status(flags);
  if (int error = numeric(value_flags, Mask{0}, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool report = reports_fp_status(flags);
  if ((report && !status) || !d || !d[0] || !a || !a[0] || !b || !b[0]) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  constexpr bool legacy = Op == Binary::MinLegacy || Op == Binary::MaxLegacy;
  if (!report || (mode & RJ_INTERNAL_ARITH_PK_CLAMP) ||
      (legacy && !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
    return numeric(value_flags, exec, mode, d, a, b, nullptr);
  }
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    const uint32_t selected = packed_half_instruction_flags(uint32_t(mode), half != 0);
    for (Mask live = exec; live; live &= live - 1) {
      const unsigned lane = __builtin_ctzll(live);
      auto x = classify_input<16>(selection_operand<16>(a, lane, selected, 0));
      auto y = classify_input<16>(selection_operand<16>(b, lane, selected, 1));
      causes |= pair_causes(x, y, 1, flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    }
  }
  const int error = numeric(value_flags, exec, mode, d, a, b, nullptr);
  if (!error) {
    *status |= causes;
  }
  return error;
}

template <rocjitsu::arith::Binary Op, bool Packed, bool Rdna3, typename Mask>
int cdna_binary(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, uint32_t * = nullptr) {
  constexpr bool negative_invalid_qnan = false;
  if constexpr (!Packed) {
    mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  // Ordinary CDNA arithmetic quiets signaling NaNs even with IEEE clear.
  constexpr bool force_quiet_snan = !Packed;
  if constexpr (sizeof(Mask) == 4) {
    return half_binary<Op, Packed, Rdna3, false>(flags, exec_mask, mode, d, a, b, false,
                                                 negative_invalid_qnan, force_quiet_snan);
  } else {
    return half_binary_wave64<Op, Packed, Rdna3, false>(flags, exec_mask, mode, d, a, b, false,
                                                        negative_invalid_qnan, force_quiet_snan);
  }
}

// Rdna3 selects the RDNA3 OMOD gate and DX10_CLAMP control the entry inherited.
template <rocjitsu::arith::Binary Op, bool Rdna3, typename Mask>
int loose_only_binary(uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                      uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if constexpr (sizeof(Mask) == 4) {
    return half_binary<Op, false, Rdna3, false>(flags, exec_mask, instruction_flags, d, a, b,
                                                false);
  } else {
    return half_binary_wave64<Op, false, Rdna3, false>(flags, exec_mask, instruction_flags, d, a, b,
                                                       false);
  }
}

// GFX10 has no high-half selectors on these opcodes. Its named binary entries
// share the measured RDNA arithmetic for both exact modes.
template <rocjitsu::arith::Binary Op, bool Gfx1010, auto Qualified, bool NamedChip = true,
          typename Mask>
int gfx10_binary_policy(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                        const uint32_t *const *a, const uint32_t *const *b, uint32_t *state) {
  using namespace rocjitsu::arith;
  if (int error = validate_semantics(flags)) {
    return error;
  }
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  const bool qualified = semantics >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  if ((NamedChip || qualified) &&
      (mode & (RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
               RJ_INTERNAL_ARITH_ALU_HIGH_D))) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (qualified) {
    return Qualified(flags, exec, mode, d, a, b, state);
  }
  constexpr bool negative_invalid_qnan = false;
  if constexpr (sizeof(Mask) == 4) {
    return half_binary<Op, false, true, false>(flags, exec, mode, d, a, b, false,
                                               negative_invalid_qnan, Gfx1010);
  } else {
    return half_binary_wave64<Op, false, true, false>(flags, exec, mode, d, a, b, false,
                                                      negative_invalid_qnan, Gfx1010);
  }
}

// MI350X (gfx950) FP16 binary arithmetic: unbounded-exponent tininess, IEEE-gated sNaN
// preservation, and negative quiet NaN (0xfe00) on fresh invalid operations across hosts.
template <rocjitsu::arith::Binary Op, bool Packed, typename Mask>
int gfx950_binary(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a, const uint32_t *const *b) {
  if constexpr (Packed) {
    if (int error = rocjitsu::arith::validate_semantics(flags)) {
      return error;
    }
    if (rocjitsu::arith::reports_fp_status(flags)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    if (mode >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    constexpr bool negative_invalid_qnan = true;
    const bool exact = rocjitsu::arith::is_exact(flags);
    if constexpr (sizeof(Mask) == 4) {
      return half_binary<Op, true, true, true>(flags, exec_mask, mode, d, a, b, exact,
                                               negative_invalid_qnan);
    } else {
      return half_binary_wave64<Op, true, true, true>(flags, exec_mask, mode, d, a, b, exact,
                                                      negative_invalid_qnan);
    }
  } else {
    const bool requested_mode2 =
        (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    const bool has_sdwa = (mode & RJ_INTERNAL_ARITH_ALU_SDWA) != 0;
    const bool active_sdwa_omod =
        has_sdwa && (rocjitsu::arith::rdna3_output_modifiers(flags, mode) &
                     RJ_INTERNAL_ARITH_ALU_OMOD_MASK) != 0;
    const bool uncaptured_dpp = (mode >> 32) != 0;
    mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);

    if (int error = rocjitsu::arith::validate_semantics(flags)) {
      return error;
    }
    if (rocjitsu::arith::reports_fp_status(flags)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    constexpr bool negative_invalid_qnan = true;
    const bool exact = rocjitsu::arith::is_exact(flags);
    if (int error = half_binary<Op, false, true, true>(flags, 0, mode, nullptr, nullptr, nullptr,
                                                       exact, negative_invalid_qnan)) {
      return error;
    }
    if (requested_mode2 && (uncaptured_dpp || active_sdwa_omod)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
    if constexpr (sizeof(Mask) == 4) {
      return half_binary<Op, false, true, true>(flags, exec_mask, mode, d, a, b, exact,
                                                negative_invalid_qnan);
    } else {
      return half_binary_wave64<Op, false, true, true>(flags, exec_mask, mode, d, a, b, exact,
                                                       negative_invalid_qnan);
    }
  }
}
} // namespace

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_add_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Add, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_add_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Add, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_add_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return rj_internal_arith_v_add_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                 excp_flag_user);
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sub_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Sub, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_sub_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Sub, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_sub_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return rj_internal_arith_v_sub_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                 excp_flag_user);
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_subrev_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Subrev, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_subrev_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Subrev, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_subrev_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return rj_internal_arith_v_subrev_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                    excp_flag_user);
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Mul, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_mul_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Mul, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_mul_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return rj_internal_arith_v_mul_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                 excp_flag_user);
}

// Select the minimum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min_num_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::MinNum>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_min_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_min_num_f16_w32_gfx1250);
}

// Select the maximum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_max_num_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::MaxNum>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_max_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_max_num_f16_w32_gfx1250);
}

// Select the NaN-propagating minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minimum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Minimum>(flags, exec_mask, instruction_flags, d, a,
                                                       b);
}

int rj_internal_arith_v_minimum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_minimum_f16_w32_gfx1250);
}

// Select the NaN-propagating maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maximum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Maximum>(flags, exec_mask, instruction_flags, d, a,
                                                       b);
}

int rj_internal_arith_v_maximum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_maximum_f16_w32_gfx1250);
}

// Add the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_add_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary<rocjitsu::arith::Binary::Add, true>(flags, exec_mask, instruction_flags, d, a,
                                                         b, false);
}

int rj_internal_arith_v_pk_add_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return rj_internal_arith_v_pk_add_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                    excp_flag_user);
}

int rj_internal_arith_v_pk_add_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return rocjitsu::arith::gfx12_pk_add_f16_w32_numeric(flags, exec_mask, instruction_flags, d, a, b,
                                                       excp_flag_user);
}

// Multiply the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_mul_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary<rocjitsu::arith::Binary::Mul, true>(flags, exec_mask, instruction_flags, d, a,
                                                         b, false);
}

int rj_internal_arith_v_pk_mul_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return rj_internal_arith_v_pk_mul_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                    excp_flag_user);
}

// Select the minimum with packed elements, numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_min_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary<rocjitsu::arith::Binary::MinNum, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

// Select the maximum with packed elements, numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_max_num_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary<rocjitsu::arith::Binary::MaxNum, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

// Select the NaN-propagating minimum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_minimum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary<rocjitsu::arith::Binary::Minimum, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b);
}

// Select the NaN-propagating maximum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_maximum_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary<rocjitsu::arith::Binary::Maximum, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b);
}

// Select the minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_min_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary<rocjitsu::arith::Binary::MinLegacy, false, true>(flags, exec_mask,
                                                                            core_mode, d, a, b);
      });
}

int rj_internal_arith_v_min_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<16, true, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_min_f16_w32_numeric);
}

// Select the maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_max_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary<rocjitsu::arith::Binary::MaxLegacy, false, true>(flags, exec_mask,
                                                                            core_mode, d, a, b);
      });
}

int rj_internal_arith_v_max_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<16, true, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_max_f16_w32_numeric);
}

// Select the minimum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_min_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::MinLegacy, true, true>(flags, exec_mask,
                                                                     instruction_flags, d, a, b);
}

// Select the maximum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_max_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::MaxLegacy, true, true>(flags, exec_mask,
                                                                     instruction_flags, d, a, b);
}

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_add_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Add, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_add_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Add, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_add_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return rj_internal_arith_v_add_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                 excp_flag_user);
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sub_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Sub, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_sub_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Sub, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_sub_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return rj_internal_arith_v_sub_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                 excp_flag_user);
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_subrev_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Subrev, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_subrev_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Subrev, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_subrev_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return rj_internal_arith_v_subrev_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                    excp_flag_user);
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Mul, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_mul_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Mul, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, rocjitsu::arith::is_exact(flags));
}

int rj_internal_arith_v_mul_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return rj_internal_arith_v_mul_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                 excp_flag_user);
}

// Select the minimum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min_num_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MinNum>(flags, exec_mask, instruction_flags, d,
                                                             a, b);
}

int rj_internal_arith_v_min_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_min_num_f16_w64_gfx1250);
}

// Select the maximum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_max_num_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MaxNum>(flags, exec_mask, instruction_flags, d,
                                                             a, b);
}

int rj_internal_arith_v_max_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_max_num_f16_w64_gfx1250);
}

// Select the NaN-propagating minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minimum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Minimum>(flags, exec_mask, instruction_flags,
                                                              d, a, b);
}

int rj_internal_arith_v_minimum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_minimum_f16_w64_gfx1250);
}

// Select the NaN-propagating maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maximum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Maximum>(flags, exec_mask, instruction_flags,
                                                              d, a, b);
}

int rj_internal_arith_v_maximum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<16, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_internal_arith_v_maximum_f16_w64_gfx1250);
}

// Add the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_add_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Add, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, false);
}

int rj_internal_arith_v_pk_add_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return rj_internal_arith_v_pk_add_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                    excp_flag_user);
}

int rj_internal_arith_v_pk_add_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return rocjitsu::arith::gfx12_pk_add_f16_w64_numeric(flags, exec_mask, instruction_flags, d, a, b,
                                                       excp_flag_user);
}

// Multiply the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_mul_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Mul, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, false);
}

int rj_internal_arith_v_pk_mul_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return rj_internal_arith_v_pk_mul_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b,
                                                    excp_flag_user);
}

// Select the minimum with packed elements, numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_min_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MinNum, true>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

// Select the maximum with packed elements, numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_max_num_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MaxNum, true>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

// Select the NaN-propagating minimum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_minimum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Minimum, true>(flags, exec_mask,
                                                                    instruction_flags, d, a, b);
}

// Select the NaN-propagating maximum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_maximum_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Maximum, true>(flags, exec_mask,
                                                                    instruction_flags, d, a, b);
}

// Select the minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_min_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary_wave64<rocjitsu::arith::Binary::MinLegacy, false, true>(
            flags, exec_mask, core_mode, d, a, b);
      });
}

int rj_internal_arith_v_min_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<16, true, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_min_f16_w64_numeric);
}

// Select the maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_max_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary_wave64<rocjitsu::arith::Binary::MaxLegacy, false, true>(
            flags, exec_mask, core_mode, d, a, b);
      });
}

int rj_internal_arith_v_max_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<16, true, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_max_f16_w64_numeric);
}

// Select the minimum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_min_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MinLegacy, true, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Select the maximum with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_max_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MaxLegacy, true, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Add the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_add_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Add, true, true>(flags, exec_mask, instruction_flags,
                                                               d, a, b, false);
}

// Multiply the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_mul_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::Mul, true, true>(flags, exec_mask, instruction_flags,
                                                               d, a, b, false);
}

// Add the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_add_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Add, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, false);
}

// Multiply the operands with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pk_mul_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::Mul, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, false);
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_min_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary<rocjitsu::arith::Binary::MinLegacyCdna, false, true>(flags, exec_mask,
                                                                                core_mode, d, a, b);
      });
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_min_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary_wave64<rocjitsu::arith::Binary::MinLegacyCdna, false, true>(
            flags, exec_mask, core_mode, d, a, b);
      });
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_max_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary<rocjitsu::arith::Binary::MaxLegacyCdna, false, true>(flags, exec_mask,
                                                                                core_mode, d, a, b);
      });
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_max_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F16>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return half_binary_wave64<rocjitsu::arith::Binary::MaxLegacyCdna, false, true>(
            flags, exec_mask, core_mode, d, a, b);
      });
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_pk_min_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::MinLegacyCdna, true, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_pk_min_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MinLegacyCdna, true, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_pk_max_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary<rocjitsu::arith::Binary::MaxLegacyCdna, true, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Select FP16 operands with the inherited CDNA two-NaN and signaling-priority rules.
int rj_internal_arith_v_pk_max_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return half_binary_wave64<rocjitsu::arith::Binary::MaxLegacyCdna, true, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// MI350X (gfx950) legacy FP16 selection uses first-NaN priority, matching the RDNA3 model.
int rj_internal_arith_v_min_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_arith_v_min_f16_w32_numeric(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_min_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_arith_v_min_f16_w64_numeric(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_max_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_arith_v_max_f16_w32_numeric(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_max_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_arith_v_max_f16_w64_numeric(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pk_min_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return rj_internal_arith_v_pk_min_f16_w32(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pk_min_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return rj_internal_arith_v_pk_min_f16_w64(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pk_max_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return rj_internal_arith_v_pk_max_f16_w32(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pk_max_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return rj_internal_arith_v_pk_max_f16_w64(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

namespace {
// Pick the widest available packed NaN predicate. Kept out of the selection
// wrapper below so that wrapper stays small enough for its entry points to
// inline it rather than calling it indirectly through its Call parameter.
bool packed_selection_has_nan([[maybe_unused]] uint64_t flags, uint64_t exec_mask, int lanes,
                              uint32_t instruction_flags,
                              const uint32_t *const *const (&inputs)[2]) {
  if (!exec_mask) {
    return false;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    return rocjitsu::arith::packed_f16_has_nan_x86_64_v4(exec_mask, lanes, instruction_flags,
                                                         inputs, 2);
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    return rocjitsu::arith::packed_f16_has_nan_x86_64_v3(exec_mask, lanes, instruction_flags,
                                                         inputs, 2);
  }
#endif
  // The portable predicate takes its lane count from the mask width.
  if (lanes == 32) {
    return rocjitsu::arith::packed_f16_has_nan(uint32_t(exec_mask), instruction_flags, inputs);
  }
  return rocjitsu::arith::packed_f16_has_nan(exec_mask, instruction_flags, inputs);
}

// Loose retains the common fast selection behavior.
template <typename Mask, typename Call>
int cdna_packed_selection(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                          uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                          uint32_t *status) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    if (int error = call(flags, Mask(0), instruction_flags, nullptr, nullptr, nullptr, status)) {
      return error;
    }
    // gfx1250 packed NaN selection is not yet hardware-qualified for exact numeric mode.
    const uint32_t *const *const inputs[] = {a, b};
    if (packed_selection_has_nan(flags, uint64_t(exec_mask), int(sizeof(Mask) * 8),
                                 uint32_t(instruction_flags), inputs)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
  }
  int error = call(flags, exec_mask, instruction_flags, d, a, b, status);
  return error;
}
} // namespace

int rj_internal_arith_v_pk_minimum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  return cdna_packed_selection(rj_internal_arith_v_pk_minimum_f16_w32, flags, exec_mask,
                               instruction_flags, d, a, b, excp_flag_user);
}

int rj_internal_arith_v_pk_minimum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  return cdna_packed_selection(rj_internal_arith_v_pk_minimum_f16_w64, flags, exec_mask,
                               instruction_flags, d, a, b, excp_flag_user);
}

int rj_internal_arith_v_pk_maximum_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  return cdna_packed_selection(rj_internal_arith_v_pk_maximum_f16_w32, flags, exec_mask,
                               instruction_flags, d, a, b, excp_flag_user);
}

int rj_internal_arith_v_pk_maximum_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  return cdna_packed_selection(rj_internal_arith_v_pk_maximum_f16_w64, flags, exec_mask,
                               instruction_flags, d, a, b, excp_flag_user);
}

int rj_internal_arith_v_add_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Add, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

int rj_internal_arith_v_add_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Add, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, trapsts);
}

int rj_internal_arith_v_add_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Add, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

int rj_internal_arith_v_add_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Add, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, trapsts);
}

int rj_internal_arith_v_sub_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Sub, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

int rj_internal_arith_v_sub_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Sub, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, trapsts);
}

int rj_internal_arith_v_sub_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Sub, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

int rj_internal_arith_v_sub_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Sub, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, trapsts);
}

int rj_internal_arith_v_subrev_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Subrev, false, true>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

int rj_internal_arith_v_subrev_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Subrev, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_subrev_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Subrev, false, true>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

int rj_internal_arith_v_subrev_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Subrev, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

int rj_internal_arith_v_mul_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, trapsts);
}

int rj_internal_arith_v_mul_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

int rj_internal_arith_v_mul_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, false, true>(flags, exec_mask, instruction_flags,
                                                                d, a, b, trapsts);
}

int rj_internal_arith_v_pk_mul_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, true, true>(flags, exec_mask, instruction_flags,
                                                               d, a, b);
}

int rj_internal_arith_v_pk_mul_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, true, true>(flags, exec_mask, instruction_flags,
                                                               d, a, b);
}

int rj_internal_arith_v_pk_mul_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, true, false>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}
int rj_internal_arith_v_pk_mul_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, true, false>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

// CDNA packed ADD retains inherited arithmetic without claiming gfx1100 qualification.
int rj_internal_arith_v_pk_add_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Add, true, true>(flags, exec_mask, instruction_flags,
                                                               d, a, b);
}

// Wave64 form of CDNA packed ADD with the same Loose qualification.
int rj_internal_arith_v_pk_add_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Add, true, true>(flags, exec_mask, instruction_flags,
                                                               d, a, b);
}

int rj_internal_arith_v_add_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Add, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_add_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Add, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_sub_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Sub, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_sub_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Sub, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_subrev_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Subrev, false>(flags, exec_mask, instruction_flags,
                                                               d, a, b);
}

int rj_internal_arith_v_subrev_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Subrev, false>(flags, exec_mask, instruction_flags,
                                                               d, a, b);
}

int rj_internal_arith_v_mul_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Mul, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_mul_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Mul, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_pk_add_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Add, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b);
}

int rj_internal_arith_v_pk_add_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Add, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b);
}

int rj_internal_arith_v_pk_mul_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Mul, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b);
}

int rj_internal_arith_v_pk_mul_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  return gfx950_binary<rocjitsu::arith::Binary::Mul, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b);
}

// gfx1250 ordinary MUL judges tininess after narrowing.
int rj_internal_arith_v_mul_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, false, false>(flags, exec_mask,
                                                                 instruction_flags, d, a, b);
}

// gfx1250 ordinary MUL judges tininess after narrowing.
int rj_internal_arith_v_mul_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *trapsts) {
  return cdna_binary<rocjitsu::arith::Binary::Mul, false, false>(flags, exec_mask,
                                                                 instruction_flags, d, a, b);
}

// gfx1250 inherits the gfx12 F16 model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_add_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  return loose_only_binary<rocjitsu::arith::Binary::Add, false>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

// gfx1250 inherits the gfx12 F16 model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_add_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  return loose_only_binary<rocjitsu::arith::Binary::Add, false>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

// gfx1250 inherits the gfx12 F16 model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_sub_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  return loose_only_binary<rocjitsu::arith::Binary::Sub, false>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

// gfx1250 inherits the gfx12 F16 model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_sub_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            [[maybe_unused]] uint32_t *excp_flag_user) {
  return loose_only_binary<rocjitsu::arith::Binary::Sub, false>(flags, exec_mask, instruction_flags,
                                                                d, a, b);
}

// gfx1250 inherits the gfx12 F16 model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_subrev_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  return loose_only_binary<rocjitsu::arith::Binary::Subrev, false>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

// gfx1250 inherits the gfx12 F16 model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_subrev_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  return loose_only_binary<rocjitsu::arith::Binary::Subrev, false>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_add_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Add, false,
                             rj_internal_arith_v_add_f16_w32_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_add_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Add, false,
                             rj_internal_arith_v_add_f16_w64_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_sub_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Sub, false,
                             rj_internal_arith_v_sub_f16_w32_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_sub_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Sub, false,
                             rj_internal_arith_v_sub_f16_w64_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_subrev_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Subrev, false,
                             rj_internal_arith_v_subrev_f16_w32_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_subrev_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Subrev, false,
                             rj_internal_arith_v_subrev_f16_w64_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_mul_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Mul, false,
                             rj_internal_arith_v_mul_f16_w32_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// RDNA2 shares the qualified RDNA half arithmetic and low-half encoding controls.
int rj_internal_arith_v_mul_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Mul, false,
                             rj_internal_arith_v_mul_f16_w64_gfx11, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_add_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Add, true,
                             rj_internal_arith_v_add_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_add_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Add, true,
                             rj_internal_arith_v_add_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_sub_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Sub, true,
                             rj_internal_arith_v_sub_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_sub_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Sub, true,
                             rj_internal_arith_v_sub_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_subrev_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Subrev, true,
                             rj_internal_arith_v_subrev_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_subrev_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Subrev, true,
                             rj_internal_arith_v_subrev_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_mul_f16_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Mul, true,
                             rj_internal_arith_v_mul_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_mul_f16_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Mul, true,
                             rj_internal_arith_v_mul_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_add_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Add, false,
                             rj_internal_arith_v_add_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_add_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Add, false,
                             rj_internal_arith_v_add_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_sub_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Sub, false,
                             rj_internal_arith_v_sub_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_sub_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Sub, false,
                             rj_internal_arith_v_sub_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_subrev_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Subrev, false,
                             rj_internal_arith_v_subrev_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_subrev_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Subrev, false,
                             rj_internal_arith_v_subrev_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_mul_f16_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Mul, false,
                             rj_internal_arith_v_mul_f16_w32_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Evaluate selected lanes with GFX10 encoding controls and the requested FP16 semantics.
int rj_internal_arith_v_mul_f16_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *trapsts) {
  return gfx10_binary_policy<rocjitsu::arith::Binary::Mul, false,
                             rj_internal_arith_v_mul_f16_w64_gfx11>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pk_min_f16_w32_gfx10(uint64_t flags, uint32_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MinLegacy>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_min_f16_w32);
}

int rj_internal_arith_v_pk_min_f16_w64_gfx10(uint64_t flags, uint64_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MinLegacy>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_min_f16_w64);
}

int rj_internal_arith_v_pk_max_f16_w32_gfx10(uint64_t flags, uint32_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MaxLegacy>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_max_f16_w32);
}

int rj_internal_arith_v_pk_max_f16_w64_gfx10(uint64_t flags, uint64_t exec, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MaxLegacy>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_max_f16_w64);
}

int rj_internal_arith_v_pk_min_num_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MinNum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_min_num_f16_w32);
}

int rj_internal_arith_v_pk_min_num_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MinNum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_min_num_f16_w64);
}

int rj_internal_arith_v_pk_max_num_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MaxNum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_max_num_f16_w32);
}

int rj_internal_arith_v_pk_max_num_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::MaxNum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_max_num_f16_w64);
}

int rj_internal_arith_v_pk_minimum_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::Minimum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_minimum_f16_w32);
}

int rj_internal_arith_v_pk_minimum_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::Minimum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_minimum_f16_w64);
}

int rj_internal_arith_v_pk_maximum_f16_w32_gfx12(uint64_t flags, uint32_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::Maximum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_maximum_f16_w32);
}

int rj_internal_arith_v_pk_maximum_f16_w64_gfx12(uint64_t flags, uint64_t exec, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b, uint32_t *status) {
  return rdna_packed_selection<rocjitsu::arith::Binary::Maximum>(
      flags, exec, mode, d, a, b, status, rj_internal_arith_v_pk_maximum_f16_w64);
}
