// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 three-input minimum, maximum, median, and combined selections.
// Owns public entry points and their validation/dispatch policy.

#include "fp/half_minmax.h"
#include "common/alu.h"
#include "common/float_encoding.h"
#include "common/packed_alu.h"
#include "common/validation.h"
#include "fp/float_output.h"
#include "fp/half_binary.h"
#include "fp/minmax_impl.h"
#include "fp/ternary_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Select among three FP16 values for the selected lanes. Reject invalid controls before
// changing outputs.
template <rocjitsu::arith::Minmax3 Op>
int minmax3(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d, const uint32_t *a,
            const uint32_t *b, const uint32_t *c, uint32_t *causes = nullptr) {
  using Policy = rocjitsu::arith::MinmaxPolicy<Op>;
  constexpr bool FirstMaximum = Policy::first_maximum;
  constexpr bool SecondMaximum = Policy::second_maximum;
  constexpr bool PropagateNaN = Policy::propagate_nan;
  constexpr bool Legacy = Policy::legacy;
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *source) {
          return minmax3<Op>(flags, exec_mask, uint32_t(mode), d, source, b, c, causes);
        });
  }
  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                                (Legacy ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (int error = rocjitsu::arith::validate(flags, mode & ~0x1fffU, fp_flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) > RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if constexpr (Legacy) {
    mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!causes && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::minmax3_x86_64_v4(Op, true, flags, exec_mask, uint32_t(mode), d, a, b, c);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (!causes && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::half_minmax3_x86_64_v3<Op>(flags, exec_mask, mode, d, a, b, c);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  int a_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  int b_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
  int c_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0;
  int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  // Stage results before stores, preserving source aliases and the other half of D.
  uint16_t result[32];
  uint32_t raised = 0;
  for (int lane = 0; lane < 32; ++lane) {
    uint16_t a_bits = uint16_t(a[lane] >> a_shift);
    uint16_t b_bits = uint16_t(b[lane] >> b_shift);
    uint16_t c_bits = uint16_t(c[lane] >> c_shift);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      if ((a_bits & 0x7fff) < 0x0400) {
        a_bits &= 0x8000;
      }
      if ((b_bits & 0x7fff) < 0x0400) {
        b_bits &= 0x8000;
      }
      if ((c_bits & 0x7fff) < 0x0400) {
        c_bits &= 0x8000;
      }
    }
    float x = rocjitsu::arith::alu_input(
        rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(a_bits)), mode);
    float y = rocjitsu::arith::alu_input(
        rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(b_bits)), mode >> 1);
    float z = rocjitsu::arith::alu_input(
        rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(c_bits)), mode >> 2);
    float value;
    if constexpr (Legacy) {
      value = rocjitsu::arith::minmax3_legacy<FirstMaximum, SecondMaximum, Policy::median,
                                              !Policy::cdna>(
          x, y, z, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
    } else {
      value =
          rocjitsu::arith::minmax3_value<FirstMaximum, SecondMaximum, PropagateNaN, Policy::median>(
              x, y, z);
    }
    if (causes && ((exec_mask >> lane) & 1)) {
      const bool flush = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
      const auto classify = [](float input) {
        return rocjitsu::arith::classify_input<16>(rocjitsu::arith::float_to_f16(input));
      };
      const auto cx = classify(x), cy = classify(y), cz = classify(z);
      if constexpr (Policy::median) {
        raised |= rocjitsu::arith::median_causes(cx, cy, cz, 1, flush);
      } else {
        const auto ab = Legacy ? rocjitsu::arith::minmax_legacy<FirstMaximum>(
                                     x, y, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)
                               : rocjitsu::arith::minmax<FirstMaximum, PropagateNaN>(x, y);
        raised |= rocjitsu::arith::staged_selection_causes<16, Policy>(cx, cy, cz, classify(ab), 1,
                                                                       flush);
      }
      if constexpr (!Legacy) {
        const unsigned scale =
            (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
        raised |= rocjitsu::arith::selection_scale_causes<16>(
            rocjitsu::arith::float_to_f16(value), scale, !(cx.snan | cy.snan | cz.snan));
      }
    }
    result[lane] = uint16_t(rocjitsu::arith::selection_output<16>(
        rocjitsu::arith::float_to_f16(value, false), uint32_t(mode), flags));
  }
  if (causes) {
    *causes |= raised;
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[lane] = (d[lane] & ~(0xffffU << d_shift)) | (uint32_t(result[lane]) << d_shift);
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Select among three FP16 values for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Minmax3 Op>
int minmax3_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
                   const uint32_t *a, const uint32_t *b, const uint32_t *c,
                   uint32_t *causes = nullptr) {
  if (int error = minmax3<Op>(flags, 0, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = mode;
    if (mode & RJ_INTERNAL_ARITH_DPP16) {
      // Each half-wave uses only its own two DPP16 rows.
      uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
      half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                               (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
    }
    uint32_t *dest = d + half * 32;
    const uint32_t *x = a + half * 32, *y = b + half * 32, *z = c + half * 32;
    if (int error = minmax3<Op>(flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags,
                                dest, x, y, z, causes)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

template <rocjitsu::arith::Minmax3 Op, typename Mask>
int rdna_minmax3(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *d, const uint32_t *a,
                 const uint32_t *b, const uint32_t *c, uint32_t *status) {
  if (int error = rocjitsu::arith::resolve_ternary_status<Op>(flags, exec_mask, mode, status)) {
    return error;
  }
  if constexpr (sizeof(Mask) == 4) {
    return minmax3<Op>(flags, exec_mask, mode, d, a, b, c, status);
  } else {
    return minmax3_wave64<Op>(flags, exec_mask, mode, d, a, b, c, status);
  }
}

template <typename Mask, typename Entry>
int gfx950_legacy_minmax3(Entry entry, uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *d,
                          const uint32_t *a, const uint32_t *b, const uint32_t *c,
                          uint32_t *trapsts) {
  if (((mode >> 32) || (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) == RJ_INTERNAL_ARITH_ALU_OMOD_4) &&
      rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = entry(rocjitsu::arith::without_fp_status(flags), Mask{0}, mode, nullptr,
                          nullptr, nullptr, nullptr, nullptr)) {
      return error;
    }
    if (exec_mask && !trapsts) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return entry(flags, exec_mask, mode, d, a, b, c, trapsts);
}

// The SIMD backends select both halves in one pass over the 16-bit encodings; the portable
// fallback evaluates one half at a time and stages them before writing D. Gfx950 preserves
// quieted first-NaN payloads and selected denormals and accumulates TRAPSTS input causes per
// MI350X captures.
template <int Lanes, bool Maximum, bool Propagate, bool Gfx950 = false>
int packed_selection(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                     uint32_t *trapsts = nullptr) {
  const bool strict_numeric =
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;

  if (int error = rocjitsu::arith::validate(
          flags, mode & ~0x1fffULL,
          RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
              RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP16_OVFL)) {
    return error;
  }
  const bool report_requested = rocjitsu::arith::reports_fp_status(flags);
  if constexpr (!Gfx950) {
    if (report_requested) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  } else if (report_requested && exec_mask && !trapsts) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  uint32_t raised = 0;
  if constexpr (Gfx950) {
    if (report_requested && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
        !(mode & RJ_INTERNAL_ARITH_PK_CLAMP)) {
      using Policy = rocjitsu::arith::MinmaxPolicy<Maximum ? rocjitsu::arith::Minmax3::Maximum3
                                                           : rocjitsu::arith::Minmax3::Minimum3>;
      const bool flush = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
      const auto extract = [&](const uint32_t *src, int lane, uint32_t sel, int op_idx) {
        uint16_t bits = uint16_t(src[lane] >> (((sel >> (9 + op_idx)) & 1) * 16));
        if (sel & (1U << op_idx)) {
          bits ^= 0x8000U;
        }
        if (flush && (bits & 0x7fffU) < 0x0400U) {
          bits &= 0x8000U;
        }
        return bits;
      };
      for (uint64_t active = exec_mask; active; active &= active - 1) {
        const int lane = __builtin_ctzll(active);
        for (int half = 0; half < 2; ++half) {
          const uint32_t sel =
              rocjitsu::arith::packed_half_instruction_flags(uint32_t(mode), half != 0);
          const uint16_t ah = extract(a, lane, sel, 0);
          const uint16_t bh = extract(b, lane, sel, 1);
          const uint16_t ch = extract(c, lane, sel, 2);
          const auto ca = rocjitsu::arith::classify_input<16>(ah);
          const auto cb = rocjitsu::arith::classify_input<16>(bh);
          const auto cc = rocjitsu::arith::classify_input<16>(ch);
          const float ab = rocjitsu::arith::minmax<Maximum, true>(
              rocjitsu::arith::f16_to_float(ah), rocjitsu::arith::f16_to_float(bh));
          const auto cab = rocjitsu::arith::classify_input<16>(rocjitsu::arith::float_to_f16(ab));
          raised |= rocjitsu::arith::staged_selection_causes<16, Policy>(ca, cb, cc, cab, 1, flush);
        }
      }
    }
  }
  if constexpr (Propagate && !Gfx950) {
    // Exact NaN payloads await qualification.
    if (strict_numeric) {
      const uint32_t *const inputs[] = {a, b, c};
      bool has_nan = false;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
      if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
        has_nan = rocjitsu::arith::packed_f16_has_nan_x86_64_v4(exec_mask, Lanes, uint32_t(mode),
                                                                inputs, 3);
      } else
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
          if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
        has_nan = rocjitsu::arith::packed_f16_has_nan_x86_64_v3(exec_mask, Lanes, uint32_t(mode),
                                                                inputs, 3);
      } else
#endif
      {
        has_nan =
            Lanes == 32
                ? rocjitsu::arith::packed_f16_has_nan(uint32_t(exec_mask), uint32_t(mode), inputs)
                : rocjitsu::arith::packed_f16_has_nan(exec_mask, uint32_t(mode), inputs);
      }
      if (has_nan) {
        return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
      }
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::packed_minmax3_f16_x86_64_v4(Maximum, Propagate, Propagate && !Gfx950, Lanes,
                                                  flags, exec_mask, uint32_t(mode), d, a, b, c);
    if constexpr (Gfx950) {
      if (report_requested) {
        *trapsts |= raised;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::packed_minmax3_f16_x86_64_v3(Maximum, Propagate, Propagate && !Gfx950, Lanes,
                                                  flags, exec_mask, uint32_t(mode), d, a, b, c);
    if constexpr (Gfx950) {
      if (report_requested) {
        *trapsts |= raised;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  constexpr auto op =
      Propagate
          ? (Maximum ? rocjitsu::arith::Minmax3::Maximum3 : rocjitsu::arith::Minmax3::Minimum3)
          : (Maximum ? rocjitsu::arith::Minmax3::Max3Num : rocjitsu::arith::Minmax3::Min3Num);
  uint32_t result[Lanes] = {};
  for (int half = 0; half < 2; ++half) {
    const uint32_t selection =
        rocjitsu::arith::packed_half_instruction_flags(uint32_t(mode), half) &
        ~RJ_INTERNAL_ARITH_ALU_CLAMP;
    for (int block = 0; block < Lanes; block += 32) {
      uint32_t selected[32] = {};
      uint32_t *out = selected;
      const uint32_t *x = a + block, *y = b + block, *z = c + block;
      const uint64_t arithmetic_flags =
          flags & ~(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP16_OVFL);
      if (int error = minmax3<op>(arithmetic_flags, uint32_t(exec_mask >> block), selection, out, x,
                                  y, z)) {
        return error;
      }
      for (int lane = 0; lane < 32; ++lane) {
        uint32_t value = selected[lane] & 0xffffU;
        bool nan = (value & 0x7fffU) > 0x7c00U;
        if constexpr (Propagate && !Gfx950) {
          if (nan) {
            value = 0x7e00U;
          }
        }
        if ((mode & RJ_INTERNAL_ARITH_PK_CLAMP) &&
            !(nan && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
          value = nan || (value & 0x8000U) ? 0 : value > 0x3c00U ? 0x3c00U : value;
        }

        result[block + lane] |= value << (16 * half);
      }
    }
  }
  for (int lane = 0; lane < Lanes; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[lane] = result[lane];
    }
  }
  if constexpr (Gfx950) {
    if (report_requested) {
      *trapsts |= raised;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Select the minimum of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min3_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Min3Num>(flags, exec_mask, mode, d, a, b, c);
}

// Select the maximum of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_max3_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Max3Num>(flags, exec_mask, mode, d, a, b, c);
}

// Combine minimum then maximum selections with numeric-preferred NaN selection for selected
// lanes (V_MINMAX_NUM_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *d, const uint32_t *a, const uint32_t *b,
                                           const uint32_t *c,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MinmaxNum>(flags, exec_mask, mode, d, a, b, c);
}

// Combine maximum then minimum selections with numeric-preferred NaN selection for selected
// lanes (V_MAXMIN_NUM_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *d, const uint32_t *a, const uint32_t *b,
                                           const uint32_t *c,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MaxminNum>(flags, exec_mask, mode, d, a, b, c);
}

// Select the NaN-propagating minimum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minimum3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Minimum3>(flags, exec_mask, mode, d, a, b, c);
}

// Select the NaN-propagating maximum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maximum3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Maximum3>(flags, exec_mask, mode, d, a, b, c);
}

// Combine NaN-propagating minimum then maximum selections for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minimummaximum_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *d, const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MinimumMaximum>(flags, exec_mask, mode, d, a, b, c);
}

// Combine NaN-propagating maximum then minimum selections for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maximumminimum_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *d, const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MaximumMinimum>(flags, exec_mask, mode, d, a, b, c);
}

// Select the median of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_med3_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MedianNum>(flags, exec_mask, mode, d, a, b, c);
}

// Select the minimum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d,
                                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Min3Legacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select the maximum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_max3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d,
                                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine minimum then maximum selections for selected lanes (V_MINMAX_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *a, const uint32_t *b,
                                       const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine maximum then minimum selections for selected lanes (V_MAXMIN_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *a, const uint32_t *b,
                                       const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MaxminLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select the median of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_med3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d,
                                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select the minimum of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min3_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Min3Num>(flags, exec_mask, mode, d, a, b, c);
}

// Select the maximum of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_max3_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Max3Num>(flags, exec_mask, mode, d, a, b, c);
}

// Combine minimum then maximum selections with numeric-preferred NaN selection for selected
// lanes (V_MINMAX_NUM_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *d, const uint32_t *a, const uint32_t *b,
                                           const uint32_t *c,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MinmaxNum>(flags, exec_mask, mode, d, a, b, c);
}

// Combine maximum then minimum selections with numeric-preferred NaN selection for selected
// lanes (V_MAXMIN_NUM_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *d, const uint32_t *a, const uint32_t *b,
                                           const uint32_t *c,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MaxminNum>(flags, exec_mask, mode, d, a, b, c);
}

// Select the NaN-propagating minimum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minimum3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Minimum3>(flags, exec_mask, mode, d, a, b, c);
}

// Select the NaN-propagating maximum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maximum3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Maximum3>(flags, exec_mask, mode, d, a, b, c);
}

// Combine NaN-propagating minimum then maximum selections for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minimummaximum_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *d, const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MinimumMaximum>(flags, exec_mask, mode, d, a, b,
                                                                  c);
}

// Combine NaN-propagating maximum then minimum selections for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maximumminimum_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *d, const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MaximumMinimum>(flags, exec_mask, mode, d, a, b,
                                                                  c);
}

// Select the median of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_med3_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *a, const uint32_t *b,
                                         const uint32_t *c,
                                         [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MedianNum>(flags, exec_mask, mode, d, a, b, c);
}

// Select the minimum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
                                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Min3Legacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select the maximum of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_max3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
                                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine minimum then maximum selections for selected lanes (V_MINMAX_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *a, const uint32_t *b,
                                       const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine maximum then minimum selections for selected lanes (V_MAXMIN_F16).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *a, const uint32_t *b,
                                       const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MaxminLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select the median of three values for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_med3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
                                     const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_minimum3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<32, false, true>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_minimum3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<64, false, true>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_maximum3_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<32, true, true>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_maximum3_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<64, true, true>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_min3_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<32, false, false>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_min3_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<64, false, false>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_max3_num_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<32, true, false>(flags, exec_mask, mode, d, a, b, c);
}

// Select packed halfwords with independent selectors/signs and preserved source aliases.
int rj_internal_arith_v_pk_max3_num_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c,
                                            [[maybe_unused]] uint32_t *fp_status) {
  return packed_selection<64, true, false>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_min3_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Min3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_min3_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Min3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_max3_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Max3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_max3_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Max3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_med3_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MedianCdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_med3_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MedianCdna>(flags, exec_mask, mode, d, a, b, c);
}

// MI350X (gfx950) packed propagating selection preserves quieted first-NaN payloads and denormals
// and accumulates per-half TRAPSTS input causes when DX10_CLAMP and CLAMP are inactive.
int rj_internal_arith_v_pk_minimum3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *d, const uint32_t *a,
                                                   const uint32_t *b, const uint32_t *c,
                                                   uint32_t *trapsts) {
  return packed_selection<32, false, true, /*Gfx950=*/true>(flags, exec_mask, mode, d, a, b, c,
                                                            trapsts);
}

int rj_internal_arith_v_pk_minimum3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *d, const uint32_t *a,
                                                   const uint32_t *b, const uint32_t *c,
                                                   uint32_t *trapsts) {
  return packed_selection<64, false, true, /*Gfx950=*/true>(flags, exec_mask, mode, d, a, b, c,
                                                            trapsts);
}

int rj_internal_arith_v_pk_maximum3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *d, const uint32_t *a,
                                                   const uint32_t *b, const uint32_t *c,
                                                   uint32_t *trapsts) {
  return packed_selection<32, true, true, /*Gfx950=*/true>(flags, exec_mask, mode, d, a, b, c,
                                                           trapsts);
}

int rj_internal_arith_v_pk_maximum3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *d, const uint32_t *a,
                                                   const uint32_t *b, const uint32_t *c,
                                                   uint32_t *trapsts) {
  return packed_selection<64, true, true, /*Gfx950=*/true>(flags, exec_mask, mode, d, a, b, c,
                                                           trapsts);
}

// MI350X (gfx950) ternary FP16 selection uses first-NaN priority, ordered signed-zero median,
// and RDNA-style TRAPSTS input exception rules. Direct C-API DPP status remains unqualified.
int rj_internal_arith_v_min3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, uint32_t *trapsts) {
  return gfx950_legacy_minmax3(rj_internal_arith_v_min3_f16_w32_gfx10, flags, exec_mask, mode, d, a,
                               b, c, trapsts);
}

int rj_internal_arith_v_min3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, uint32_t *trapsts) {
  return gfx950_legacy_minmax3(rj_internal_arith_v_min3_f16_w64_gfx10, flags, exec_mask, mode, d, a,
                               b, c, trapsts);
}

int rj_internal_arith_v_max3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, uint32_t *trapsts) {
  return gfx950_legacy_minmax3(rj_internal_arith_v_max3_f16_w32_gfx10, flags, exec_mask, mode, d, a,
                               b, c, trapsts);
}

int rj_internal_arith_v_max3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, uint32_t *trapsts) {
  return gfx950_legacy_minmax3(rj_internal_arith_v_max3_f16_w64_gfx10, flags, exec_mask, mode, d, a,
                               b, c, trapsts);
}

int rj_internal_arith_v_med3_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, uint32_t *trapsts) {
  return gfx950_legacy_minmax3(rj_internal_arith_v_med3_f16_w32_gfx10, flags, exec_mask, mode, d, a,
                               b, c, trapsts);
}

int rj_internal_arith_v_med3_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *d, const uint32_t *a, const uint32_t *b,
                                            const uint32_t *c, uint32_t *trapsts) {
  return gfx950_legacy_minmax3(rj_internal_arith_v_med3_f16_w64_gfx10, flags, exec_mask, mode, d, a,
                               b, c, trapsts);
}

int rj_internal_arith_v_min3_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                           uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Legacy>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c, trapsts);
}

int rj_internal_arith_v_min3_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                           uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Legacy>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c, trapsts);
}

int rj_internal_arith_v_max3_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                           uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c, trapsts);
}

int rj_internal_arith_v_max3_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                           uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c, trapsts);
}

int rj_internal_arith_v_med3_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                           uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_med3_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                           uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_minmax_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_minmax_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_maxmin_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_maxmin_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_med3_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_med3_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_min3_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Num>(flags, exec_mask, instruction_flags, d, a,
                                                         b, c, excp_flag_user);
}

int rj_internal_arith_v_min3_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Num>(flags, exec_mask, instruction_flags, d, a,
                                                         b, c, excp_flag_user);
}

int rj_internal_arith_v_max3_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Num>(flags, exec_mask, instruction_flags, d, a,
                                                         b, c, excp_flag_user);
}

int rj_internal_arith_v_max3_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Num>(flags, exec_mask, instruction_flags, d, a,
                                                         b, c, excp_flag_user);
}

int rj_internal_arith_v_minmax_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_minmax_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maxmin_num_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maxmin_num_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_minimum3_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Minimum3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, excp_flag_user);
}

int rj_internal_arith_v_minimum3_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Minimum3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, excp_flag_user);
}

int rj_internal_arith_v_maximum3_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Maximum3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, excp_flag_user);
}

int rj_internal_arith_v_maximum3_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Maximum3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, excp_flag_user);
}

int rj_internal_arith_v_minimummaximum_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinimumMaximum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_minimummaximum_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinimumMaximum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maximumminimum_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaximumMinimum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maximumminimum_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaximumMinimum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}
