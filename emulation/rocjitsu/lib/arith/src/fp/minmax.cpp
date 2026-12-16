// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 two/three-input selection with gfx11/gfx12 NaN and signed-zero rules.
// Owns public entry points and their validation/dispatch policy.

#include "common/alu.h"
#include "common/input_status.h"
#include "common/validation.h"
#include "fp/float_output.h"
#include "fp/minmax_impl.h"
#include "fp/ternary_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Select FP32 minima, maxima, or medians for the selected lanes. Reject invalid controls
// before changing outputs.
template <rocjitsu::arith::Minmax3 Op,
          bool LegacyOutput = rocjitsu::arith::MinmaxPolicy<Op>::legacy>
int minmax3(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
            uint32_t *causes = nullptr) {
  using Policy = rocjitsu::arith::MinmaxPolicy<Op>;
  constexpr bool FirstMaximum = Policy::first_maximum;
  constexpr bool SecondMaximum = Policy::second_maximum;
  constexpr bool PropagateNaN = Policy::propagate_nan;
  constexpr bool Legacy = Policy::legacy;
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return minmax3<Op, LegacyOutput>(flags, exec_mask, uint32_t(mode), d, source, b, c,
                                           causes);
        });
  }

  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                                (LegacyOutput ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (int error = rocjitsu::arith::validate(flags, mode & ~0x1ffU, fp_flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) > RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if constexpr (LegacyOutput) {
    mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!causes && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::minmax3_x86_64_v4(Op, false, flags, exec_mask, uint32_t(mode), d[0], a[0],
                                       b[0], c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (!causes && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::minmax3_x86_64_v3(Op, flags, exec_mask, mode, d[0], a[0], b[0], c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  uint32_t raised = 0;
  for (int lane = 0; lane < 32; ++lane) {
    float x = rocjitsu::arith::alu_input(a[0][lane], mode);
    float y = rocjitsu::arith::alu_input(b[0][lane], mode >> 1);
    float z = rocjitsu::arith::alu_input(c[0][lane], mode >> 2);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = rocjitsu::arith::flush_denorm_f32(x);
      y = rocjitsu::arith::flush_denorm_f32(y);
      z = rocjitsu::arith::flush_denorm_f32(z);
    }
    // Keep the architecture-specific NaN selection rules separate from source and destination
    // modifiers.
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
        return rocjitsu::arith::classify_input<32>(rocjitsu::arith::as_bits(input));
      };
      const auto cx = classify(x), cy = classify(y), cz = classify(z);
      if constexpr (Policy::median) {
        raised |= rocjitsu::arith::median_causes(cx, cy, cz, 1, flush);
      } else {
        const auto ab = Legacy ? rocjitsu::arith::minmax_legacy<FirstMaximum>(
                                     x, y, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)
                               : rocjitsu::arith::minmax<FirstMaximum, PropagateNaN>(x, y);
        raised |= rocjitsu::arith::staged_selection_causes<32, Policy>(cx, cy, cz, classify(ab), 1,
                                                                       flush);
      }
      if constexpr (!Legacy) {
        const unsigned scale =
            (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) >> RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT;
        raised |= rocjitsu::arith::selection_scale_causes<32>(
            rocjitsu::arith::as_bits(value), scale, !(cx.snan | cy.snan | cz.snan));
      }
    }
    result[lane] = rocjitsu::arith::selection_output<32>(rocjitsu::arith::as_bits(value),
                                                         uint32_t(mode), flags);
  }
  if (causes) {
    *causes |= raised;
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Select FP32 minima, maxima, or medians for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Minmax3 Op,
          bool LegacyOutput = rocjitsu::arith::MinmaxPolicy<Op>::legacy>
int minmax3_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                   uint32_t *causes = nullptr) {
  if (int error = minmax3<Op, LegacyOutput>(flags, 0, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t raised = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = mode;
    if (mode & RJ_INTERNAL_ARITH_DPP16) {
      // Each half-wave uses only its own two DPP16 rows.
      uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
      half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                               (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
    }
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32, *z = c[0] + half * 32;
    if (int error = minmax3<Op, LegacyOutput>(flags, uint32_t(exec_mask >> (half * 32)),
                                              half_instruction_flags, &dest, &x, &y, &z,
                                              causes ? &raised : nullptr)) {
      return error;
    }
  }
  if (causes) {
    *causes |= raised;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Resolve status at the RDNA entry only. GFX10/11 DX10_CLAMP suppresses causes.
template <rocjitsu::arith::Minmax3 Op, typename Mask>
int rdna_minmax3(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
                 const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                 uint32_t *status) {
  if (int error = rocjitsu::arith::resolve_ternary_status<Op>(flags, exec_mask, mode, status)) {
    return error;
  }
  if constexpr (sizeof(Mask) == 4) {
    return minmax3<Op>(flags, exec_mask, mode, d, a, b, c, status);
  } else {
    return minmax3_wave64<Op>(flags, exec_mask, mode, d, a, b, c, status);
  }
}

} // namespace

int rj_internal_arith_v_min3_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Legacy>(flags, exec_mask, mode, d, a, b, c,
                                                            status);
}

int rj_internal_arith_v_min3_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Legacy>(flags, exec_mask, mode, d, a, b, c,
                                                            status);
}

int rj_internal_arith_v_max3_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, mode, d, a, b, c,
                                                            status);
}

int rj_internal_arith_v_max3_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, mode, d, a, b, c,
                                                            status);
}

int rj_internal_arith_v_med3_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, mode, d, a, b, c,
                                                              status);
}

int rj_internal_arith_v_med3_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
                                           uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, mode, d, a, b, c,
                                                              status);
}

int rj_internal_arith_v_min3_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Num>(flags, exec_mask, mode, d, a, b, c,
                                                         status);
}

int rj_internal_arith_v_min3_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Min3Num>(flags, exec_mask, mode, d, a, b, c,
                                                         status);
}

int rj_internal_arith_v_med3_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianNum>(flags, exec_mask, mode, d, a, b, c,
                                                           status);
}

int rj_internal_arith_v_med3_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MedianNum>(flags, exec_mask, mode, d, a, b, c,
                                                           status);
}

int rj_internal_arith_v_minimum3_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Minimum3>(flags, exec_mask, mode, d, a, b, c,
                                                          status);
}

int rj_internal_arith_v_minimum3_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
                                               uint32_t *status) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Minimum3>(flags, exec_mask, mode, d, a, b, c,
                                                          status);
}

// Select the minimum of three values with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_min3_num_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_max3_num_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
// lanes (V_MINMAX_NUM_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_num_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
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
// lanes (V_MAXMIN_NUM_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_num_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_minimum3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_maximum3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_minimummaximum_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_maximumminimum_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_med3_num_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_min3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_max3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine minimum then maximum selections for selected lanes (V_MINMAX_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *const *d, const uint32_t *const *a,
                                       const uint32_t *const *b, const uint32_t *const *c,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine maximum then minimum selections for selected lanes (V_MAXMIN_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *const *d, const uint32_t *const *a,
                                       const uint32_t *const *b, const uint32_t *const *c,
                                       [[maybe_unused]] uint32_t *trapsts) {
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
int rj_internal_arith_v_med3_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_min3_num_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_max3_num_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
// lanes (V_MINMAX_NUM_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_num_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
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
// lanes (V_MAXMIN_NUM_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_num_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_minimum3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_maximum3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_minimummaximum_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_maximumminimum_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_med3_num_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_min3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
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
int rj_internal_arith_v_max3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Max3Legacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine minimum then maximum selections for selected lanes (V_MINMAX_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_minmax_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint32_t *const *d, const uint32_t *const *a,
                                       const uint32_t *const *b, const uint32_t *const *c,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Combine maximum then minimum selections for selected lanes (V_MAXMIN_F32).
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_maxmin_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint32_t *const *d, const uint32_t *const *a,
                                       const uint32_t *const *b, const uint32_t *const *c,
                                       [[maybe_unused]] uint32_t *trapsts) {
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
int rj_internal_arith_v_med3_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MedianLegacy>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_min3_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Min3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_min3_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Min3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_max3_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Max3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_max3_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Max3Cdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_med3_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::MedianCdna>(flags, exec_mask, mode, d, a, b, c);
}

// Select three operands with the inherited CDNA NaN and median policies.
int rj_internal_arith_v_med3_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::MedianCdna>(flags, exec_mask, mode, d, a, b, c);
}

// MI350X (gfx950) ternary FP32 selection uses first-NaN priority and ordered signed-zero median.
int rj_internal_arith_v_min3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts) {
  return rj_internal_arith_v_min3_f32_w32(flags, exec_mask, mode, d, a, b, c, trapsts);
}

int rj_internal_arith_v_min3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts) {
  return rj_internal_arith_v_min3_f32_w64(flags, exec_mask, mode, d, a, b, c, trapsts);
}

int rj_internal_arith_v_max3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts) {
  return rj_internal_arith_v_max3_f32_w32(flags, exec_mask, mode, d, a, b, c, trapsts);
}

int rj_internal_arith_v_max3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts) {
  return rj_internal_arith_v_max3_f32_w64(flags, exec_mask, mode, d, a, b, c, trapsts);
}

int rj_internal_arith_v_med3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts) {
  return rj_internal_arith_v_med3_f32_w32(flags, exec_mask, mode, d, a, b, c, trapsts);
}

int rj_internal_arith_v_med3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b, const uint32_t *const *c,
                                            uint32_t *trapsts) {
  return rj_internal_arith_v_med3_f32_w64(flags, exec_mask, mode, d, a, b, c, trapsts);
}

// Apply CDNA4's inherited CLAMP policy to NaN-propagating selection. MI350X ignores OMOD here
// in every MODE, so it is dropped before the shared selection applies output modifiers.
int rj_internal_arith_v_minimum3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c,
                                                [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Minimum3, true>(
      flags, exec_mask, mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK), d, a, b, c);
}

// Apply CDNA4's inherited CLAMP policy to NaN-propagating selection. MI350X ignores OMOD here
// in every MODE, so it is dropped before the shared selection applies output modifiers.
int rj_internal_arith_v_minimum3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c,
                                                [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Minimum3, true>(
      flags, exec_mask, mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK), d, a, b, c);
}

// Apply CDNA4's inherited CLAMP policy to NaN-propagating selection. MI350X ignores OMOD here
// in every MODE, so it is dropped before the shared selection applies output modifiers.
int rj_internal_arith_v_maximum3_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c,
                                                [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3<rocjitsu::arith::Minmax3::Maximum3, true>(
      flags, exec_mask, mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK), d, a, b, c);
}

// Apply CDNA4's inherited CLAMP policy to NaN-propagating selection. MI350X ignores OMOD here
// in every MODE, so it is dropped before the shared selection applies output modifiers.
int rj_internal_arith_v_maximum3_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b, const uint32_t *const *c,
                                                [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return minmax3_wave64<rocjitsu::arith::Minmax3::Maximum3, true>(
      flags, exec_mask, mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK), d, a, b, c);
}

int rj_internal_arith_v_minmax_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_minmax_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_maxmin_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_maxmin_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminLegacy>(flags, exec_mask, instruction_flags,
                                                              d, a, b, c, trapsts);
}

int rj_internal_arith_v_max3_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Num>(flags, exec_mask, instruction_flags, d, a,
                                                         b, c, excp_flag_user);
}

int rj_internal_arith_v_max3_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Max3Num>(flags, exec_mask, instruction_flags, d, a,
                                                         b, c, excp_flag_user);
}

int rj_internal_arith_v_minmax_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_minmax_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinmaxNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maxmin_num_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maxmin_num_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaxminNum>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maximum3_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Maximum3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, excp_flag_user);
}

int rj_internal_arith_v_maximum3_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::Maximum3>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, excp_flag_user);
}

int rj_internal_arith_v_minimummaximum_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinimumMaximum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_minimummaximum_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MinimumMaximum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maximumminimum_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaximumMinimum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_maximumminimum_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c,
                                                     uint32_t *excp_flag_user) {
  return rdna_minmax3<rocjitsu::arith::Minmax3::MaximumMinimum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, c, excp_flag_user);
}
