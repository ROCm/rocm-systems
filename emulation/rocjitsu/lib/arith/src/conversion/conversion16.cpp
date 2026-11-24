// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Conversions between FP16 and FP32 or 16-bit integers.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/conversion16.h"
#include "common/alu.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "conversion/float_conversion.h"
#include "fp/rounding_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

template <rocjitsu::arith::Conversion16 Op>
inline uint32_t int_to_f16_causes(uint32_t raw, uint64_t flags, uint32_t mode) {
  if (mode & RJ_ARITH_ALU_CLAMP) {
    return 0;
  }
  const uint16_t bits = uint16_t(raw >> (mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
  if (!bits) {
    return 0;
  }
  const double exact =
      Op == rocjitsu::arith::Conversion16::SignedToHalf ? double(int16_t(bits)) : double(bits);
  const uint64_t exact_bits = rocjitsu::arith::double_bits(exact);
  const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned omod = (mode >> 6) & 3;
  if (omod) {
    uint32_t status = rocjitsu::arith::rounding_causes<true>(exact_bits, 0, rounding) &
                      RJ_ARITH_EXCEPTION_OVERFLOW;
    if (!status && omod != 3) {
      status =
          rocjitsu::arith::rounding_causes<true>(exact_bits + (uint64_t(omod) << 52), 0, rounding) &
          RJ_ARITH_EXCEPTION_OVERFLOW;
    }
    return status;
  }
  const uint32_t rounded = rocjitsu::arith::conversion_detail::convert16<Op>(
      raw, flags, mode & RJ_ARITH_ALU_HIGH_A, true);
  return rocjitsu::arith::rounding_causes<true>(exact_bits, rounded, rounding);
}

// Convert FP16, FP32, or 16-bit integers for the selected lanes. Reject invalid controls
// before changing outputs.
template <rocjitsu::arith::Conversion16 Op, bool AcceptExact = false, bool AllowSdwaWiden = false,
          bool ReportStatus = false>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, bool quiet_nan = true, bool preserve_half = true,
            uint32_t *excp_flag_user = nullptr) {
  if ((mode >> 32) && (mode & RJ_ARITH_CVT_SDWA)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return convert<Op, AcceptExact, AllowSdwaWiden, ReportStatus>(
              flags, exec_mask, uint32_t(mode), d, source, quiet_nan, preserve_half,
              excp_flag_user);
        });
  }
  constexpr bool from_integer = Op == rocjitsu::arith::Conversion16::SignedToHalf ||
                                Op == rocjitsu::arith::Conversion16::UnsignedToHalf;
  constexpr bool to_half = from_integer || Op == rocjitsu::arith::Conversion16::FloatToHalf;
  const uint32_t known =
      ((!preserve_half && to_half) || AllowSdwaWiden ? RJ_ARITH_CVT_SDWA : 0) |
      RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP |
      (from_integer ? 0 : RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A) |
      (Op == rocjitsu::arith::Conversion16::FloatToHalf ? 0 : RJ_ARITH_ALU_HIGH_A) |
      (Op == rocjitsu::arith::Conversion16::HalfToFloat ? 0 : RJ_ARITH_ALU_HIGH_D);
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  if ((mode & RJ_ARITH_CVT_SDWA) &&
      (flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  // Each conversion has one model. Entry points accept exact requests once their results have
  // been checked against hardware captures.
  if (!AcceptExact && (flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags);
  if constexpr (!ReportStatus) {
    if (report) {
      return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  if constexpr (AllowSdwaWiden) {
    // Legacy SDWA scaling quiets a signaling NaN even when widening preserves it.
    quiet_nan = quiet_nan || ((mode & RJ_ARITH_CVT_SDWA) && (mode & RJ_ARITH_ALU_OMOD_MASK));
  }
  uint32_t causes = 0;
  if constexpr (ReportStatus && from_integer) {
    if (report) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          causes |= int_to_f16_causes<Op>(a[0][lane], flags, uint32_t(mode));
        }
      }
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::conversion16_x86_64_v4<Op>(flags, exec_mask, mode, d[0], a[0], quiet_nan,
                                                preserve_half);
    if constexpr (ReportStatus) {
      if (report) {
        *excp_flag_user |= causes;
      }
    }
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    rocjitsu::arith::conversion16_x86_64_v3<Op>(flags, exec_mask, mode, d[0], a[0], quiet_nan,
                                                preserve_half);
    if constexpr (ReportStatus) {
      if (report) {
        *excp_flag_user |= causes;
      }
    }
    return RJ_ARITH_SUCCESS;
  }
#endif
  unsigned sd = mode & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] =
        rocjitsu::arith::conversion_detail::convert16<Op>(a[0][lane], flags, mode, quiet_nan);
    if constexpr (Op != rocjitsu::arith::Conversion16::HalfToFloat) {
      if (preserve_half || (mode & RJ_ARITH_ALU_HIGH_D)) {
        result[lane] = (d[0][lane] & ~(uint32_t(65535) << sd)) | (result[lane] << sd);
      }
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  if constexpr (ReportStatus) {
    if (report) {
      *excp_flag_user |= causes;
    }
  }
  return RJ_ARITH_SUCCESS;
}

// Convert FP16, FP32, or 16-bit integers for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Conversion16 Op, bool AcceptExact = false, bool AllowSdwaWiden = false,
          bool ReportStatus = false>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a, bool quiet_nan = true, bool preserve_half = true,
                   uint32_t *excp_flag_user = nullptr) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = convert<Op, AcceptExact, AllowSdwaWiden, ReportStatus>(
          flags, 0, mode, nullptr, nullptr, quiet_nan, preserve_half, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  const bool report = ReportStatus && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source = a[0] + half * 32;
    if (int error = convert<Op, AcceptExact, AllowSdwaWiden, ReportStatus>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &source,
            quiet_nan, preserve_half, report ? &causes : nullptr)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_ARITH_SUCCESS;
}

} // namespace

// Convert I16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_i16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<rocjitsu::arith::Conversion16::SignedToHalf, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, true, true, excp_flag_user);
}

// Convert U16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_u16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<rocjitsu::arith::Conversion16::UnsignedToHalf, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, true, true, excp_flag_user);
}

// Convert F16 to I16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion16::HalfToSigned, true>(flags, exec_mask,
                                                                    instruction_flags, d, a);
}

// Convert F16 to U16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion16::HalfToUnsigned, true>(flags, exec_mask,
                                                                      instruction_flags, d, a);
}

// Convert F32 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion16::FloatToHalf, true>(flags, exec_mask,
                                                                   instruction_flags, d, a);
}

// Convert F16 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion16::HalfToFloat, true>(flags, exec_mask,
                                                                   instruction_flags, d, a);
}

// Convert I16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_i16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::SignedToHalf, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, true, true, excp_flag_user);
}

// Convert U16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_u16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::UnsignedToHalf, true, false, true>(
      flags, exec_mask, instruction_flags, d, a, true, true, excp_flag_user);
}

// Convert F16 to I16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToSigned, true>(flags, exec_mask,
                                                                           instruction_flags, d, a);
}

// Convert F16 to U16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToUnsigned, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert F32 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::FloatToHalf, true>(flags, exec_mask,
                                                                          instruction_flags, d, a);
}

// Convert F16 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  flags &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToFloat, true>(flags, exec_mask,
                                                                          instruction_flags, d, a);
}

// Convert I16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_i16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::SignedToHalf, true>(flags, exec_mask,
                                                                    instruction_flags, d, a);
}

// Convert I16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_i16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::SignedToHalf, true>(flags, exec_mask,
                                                                           instruction_flags, d, a);
}

// Convert U16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_u16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::UnsignedToHalf, true>(flags, exec_mask,
                                                                      instruction_flags, d, a);
}

// Convert U16 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_u16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::UnsignedToHalf, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert F16 to I16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i16_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion16::HalfToSigned, true>(flags, exec_mask,
                                                                    instruction_flags, d, a);
}

// Convert F16 to I16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i16_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToSigned, true>(flags, exec_mask,
                                                                           instruction_flags, d, a);
}

// Convert F16 to U16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u16_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion16::HalfToUnsigned, true>(flags, exec_mask,
                                                                      instruction_flags, d, a);
}

// Convert F16 to U16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u16_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToUnsigned, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert F32 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::FloatToHalf, true>(flags, exec_mask,
                                                                   instruction_flags, d, a);
}

// Convert F32 to F16 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::FloatToHalf, true>(flags, exec_mask,
                                                                          instruction_flags, d, a);
}

// Convert F16 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::HalfToFloat, true, true>(
      flags, exec_mask, instruction_flags, d, a, (flags & RJ_ARITH_FP_IEEE_MODE) != 0);
}

// Convert F16 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a,
                               [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToFloat, true, true>(
      flags, exec_mask, instruction_flags, d, a, (flags & RJ_ARITH_FP_IEEE_MODE) != 0);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_f16_i16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::SignedToHalf, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_f16_i16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::SignedToHalf, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_f16_u16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::UnsignedToHalf, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_f16_u16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::UnsignedToHalf, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_i16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::HalfToSigned, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_i16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToSigned, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_u16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::HalfToUnsigned, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_u16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::HalfToUnsigned, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_f16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion16::FloatToHalf, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_arith_v_cvt_f16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, (instruction_flags & RJ_ARITH_CVT_SDWA)
                                                            ? RJ_ARITH_SEMANTICS_LOOSE
                                                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion16::FloatToHalf, true>(
      flags, exec_mask, instruction_flags, d, a, true, false);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_arith_v_cvt_f16_i16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_f16_i16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_i16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_f16_i16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_u16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_f16_u16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_u16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_f16_u16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_i16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_i16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_u16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_u16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  if (!(instruction_flags >> 32) &&
      !(rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags) &
        RJ_ARITH_ALU_OMOD_MASK)) {
    instruction_flags &= ~uint64_t(RJ_ARITH_CVT_SDWA);
  }
  return rj_arith_v_cvt_f16_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  if (!(instruction_flags >> 32) &&
      !(rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags) &
        RJ_ARITH_ALU_OMOD_MASK)) {
    instruction_flags &= ~uint64_t(RJ_ARITH_CVT_SDWA);
  }
  return rj_arith_v_cvt_f16_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f16_i16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  (void)excp_flag_user;
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error =
            rj_arith_v_cvt_f16_i16_w32_gfx12(rocjitsu::arith::without_fp_status(flags), 0,
                                             instruction_flags, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_f16_i16_w32_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f16_i16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  (void)excp_flag_user;
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error =
            rj_arith_v_cvt_f16_i16_w64_gfx12(rocjitsu::arith::without_fp_status(flags), 0,
                                             instruction_flags, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_f16_i16_w64_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f16_u16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  (void)excp_flag_user;
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error =
            rj_arith_v_cvt_f16_u16_w32_gfx12(rocjitsu::arith::without_fp_status(flags), 0,
                                             instruction_flags, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_f16_u16_w32_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f16_u16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  (void)excp_flag_user;
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error =
            rj_arith_v_cvt_f16_u16_w64_gfx12(rocjitsu::arith::without_fp_status(flags), 0,
                                             instruction_flags, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_f16_u16_w64_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f32_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f32_f16_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f32_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f32_f16_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_i16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_i16_f16_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_i16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_i16_f16_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_u16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_u16_f16_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_u16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_u16_f16_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                          excp_flag_user);
}

// gfx942 shares the RDNA3 F16-to-F32 widening model; empirically exact on MI300X.
int rj_arith_v_cvt_f32_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_f32_f16_w32(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_f32_f16_w64(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X (including non-prescaled
// SDWA).
int rj_arith_v_cvt_f32_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  if (!(instruction_flags >> 32) &&
      !(rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags) &
        RJ_ARITH_ALU_OMOD_MASK)) {
    instruction_flags &= ~uint64_t(RJ_ARITH_CVT_SDWA);
  }
  return rj_arith_v_cvt_f32_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  if (!(instruction_flags >> 32) &&
      !(rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags) &
        RJ_ARITH_ALU_OMOD_MASK)) {
    instruction_flags &= ~uint64_t(RJ_ARITH_CVT_SDWA);
  }
  return rj_arith_v_cvt_f32_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Older CDNA (gfx908/gfx90a) and RDNA1/2/3.5 inherit the RDNA3/gfx942 FP16 conversion
// models; strict exact stays unsupported pending per-architecture captures.
int rj_arith_v_cvt_f16_i16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_i16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_i16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_i16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_u16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_u16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_u16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_u16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_i16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_i16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_u16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_u16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f16_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f32_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_f32_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}
