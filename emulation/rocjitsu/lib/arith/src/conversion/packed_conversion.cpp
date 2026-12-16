// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Pairwise FP32 packing into RTZ FP16 or saturating I16/U16.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/packed_conversion.h"
#include "common/alu.h"
#include "common/sdwa_output.h"
#include "common/validation.h"
#include "conversion/float_conversion.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

// Qualification and packed SDWA output processing are independent policies.
enum class SdwaOutput { Finalize, Unmodified };

// Apply source modifiers and convert FP32 to the selected packed result format.
template <rocjitsu::arith::PackedConversion Op>
uint16_t narrow(uint32_t raw, uint32_t mode, uint64_t flags) {
  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    raw &= 0x7fffffff;
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    raw ^= 0x80000000;
  }
  if constexpr (Op == rocjitsu::arith::PackedConversion::HalfRtz) {
    return rocjitsu::arith::conversion_detail::float_policy<
        rocjitsu::arith::conversion_detail::fmt::F32, rocjitsu::arith::conversion_detail::fmt::F16>(
        (flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK) | RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0)(raw);
  } else {
    float value = rocjitsu::arith::as_float(raw);
    if constexpr (Op == rocjitsu::arith::PackedConversion::Unsigned) {
      return !(value > 0) ? 0 : value >= 65535 ? 65535 : uint16_t(value);
    } else {
      return __builtin_isnan(value) ? 0
             : value >= 32767       ? 32767
             : value <= -32768      ? 32768
                                    : uint16_t(int16_t(value));
    }
  }
}

// Pack two FP32 conversions into one word for the selected lanes. Reject invalid controls
// before changing outputs.
template <rocjitsu::arith::PackedConversion Op, bool AcceptExact = false, bool AllowSdwa = false,
          bool AcceptSdwaExact = false, SdwaOutput Output = SdwaOutput::Finalize>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b) {
  if ((mode >> 32) && (mode & RJ_INTERNAL_ARITH_CVT_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return convert<Op, AcceptExact, AllowSdwa, AcceptSdwaExact, Output>(
              flags, exec_mask, uint32_t(mode), d, source, b);
        });
  }
  const uint32_t known =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_A |
      RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_CLAMP |
      (Op == rocjitsu::arith::PackedConversion::HalfRtz ? RJ_INTERNAL_ARITH_ALU_OMOD_MASK : 0) |
      (AllowSdwa ? RJ_INTERNAL_ARITH_CVT_SDWA : 0);
  if (int error = rocjitsu::arith::validate(flags, mode & ~known,
                                            RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                                (AllowSdwa && (mode & RJ_INTERNAL_ARITH_CVT_SDWA)
                                                     ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
                                                     : 0))) {
    return error;
  }
  if (!AcceptSdwaExact && (mode & RJ_INTERNAL_ARITH_CVT_SDWA) &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  // Each conversion has one model. Entry points accept exact requests once their results have
  // been checked against hardware captures; none reports FP status.
  if (!AcceptExact &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if constexpr (Output == SdwaOutput::Unmodified) {
    // gfx1010/gfx1030 Probe 1B/6D: packed RTZ ignores OMOD/CLAMP, including
    // signed-zero lanes. Validate first, then bypass legacy SDWA finalization.
    mode &= ~uint64_t(RJ_INTERNAL_ARITH_CVT_SDWA);
  }
  if (mode & RJ_INTERNAL_ARITH_CVT_SDWA) {
    // This encoding finalizes rounded halves; it does not multiply RTZ inputs/results.
    mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::packed_conversion_x86_64_v4<Op>(flags, exec_mask, mode, d[0], a[0], b[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::packed_conversion_x86_64_v3<Op>(flags, exec_mask, mode, d[0], a[0], b[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  const auto output = rocjitsu::arith::sdwa_output_policy(flags, uint32_t(mode));
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = narrow<Op>(a[0][lane], mode, flags) |
                   (uint32_t(narrow<Op>(b[0][lane], mode >> 1, flags)) << 16);
    if (mode & RJ_INTERNAL_ARITH_CVT_SDWA) {
      result[lane] = rocjitsu::arith::sdwa_finalize_packed_f16(result[lane], output);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Pack two FP32 conversions into one word for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::PackedConversion Op, bool AcceptExact = false, bool AllowSdwa = false,
          bool AcceptSdwaExact = false, SdwaOutput Output = SdwaOutput::Finalize>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a, const uint32_t *const *b) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = convert<Op, AcceptExact, AllowSdwa, AcceptSdwaExact, Output>(
          flags, 0, mode, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source_a = a[0] + half * 32, *source_b = b[0] + half * 32;
    if (int error = convert<Op, AcceptExact, AllowSdwa, AcceptSdwaExact, Output>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &source_a,
            &source_b)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Convert F32 to F16 and pack results with packed elements, round-to-zero conversion for
// selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert<rocjitsu::arith::PackedConversion::HalfRtz, true>(flags, exec_mask,
                                                                   instruction_flags, d, a, b);
}

// Convert F32 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert<rocjitsu::arith::PackedConversion::Signed, true>(flags, exec_mask,
                                                                  instruction_flags, d, a, b);
}

// Convert F32 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert<rocjitsu::arith::PackedConversion::Unsigned, true>(flags, exec_mask,
                                                                    instruction_flags, d, a, b);
}

// Convert F32 to F16 and pack results with packed elements, round-to-zero conversion for
// selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert_wave64<rocjitsu::arith::PackedConversion::HalfRtz, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Convert F32 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert_wave64<rocjitsu::arith::PackedConversion::Signed, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Convert F32 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert_wave64<rocjitsu::arith::PackedConversion::Unsigned, true>(
      flags, exec_mask, instruction_flags, d, a, b);
}

// Convert F32 to F16 and pack results with packed elements, round-to-zero conversion for
// selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (!(mode & RJ_INTERNAL_ARITH_CVT_SDWA)) {
    flags = rocjitsu::arith::without_fp_status(flags);
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::PackedConversion::HalfRtz, true, true>(flags, exec_mask, mode, d,
                                                                         a, b);
}

// Convert F32 to F16 and pack results with packed elements, round-to-zero conversion for
// selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (!(mode & RJ_INTERNAL_ARITH_CVT_SDWA)) {
    flags = rocjitsu::arith::without_fp_status(flags);
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::PackedConversion::HalfRtz, true, true>(flags, exec_mask,
                                                                                mode, d, a, b);
}

// Convert F32 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_i16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Convert F32 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_i16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Convert F32 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_u16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Convert F32 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_u16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a, b,
                                                      excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a, b,
                                                      excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a, b,
                                                      excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a, b,
                                                      excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

namespace {

template <typename Call, typename Mask>
int run_cdna_pk_rtz_f16_f32(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                            uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                            bool allow_all_mode3_omod) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags & RJ_INTERNAL_ARITH_CVT_SDWA) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  const bool unmeasured_omod =
      !allow_all_mode3_omod && (instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_4) != 0;
  if (((instruction_flags >> 32) || unmeasured_omod) && rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = call(numeric_flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return call(numeric_flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

} // namespace

// gfx942 shares the RDNA3 numeric model and leaves TRAPSTS unchanged across MI300X Wave 3A/3C
// (plain) and final_micro_closure (VOP3 mul:2 and clamp) captures; DPP and unmeasured mul:4/div:2
// OMOD encodings return UNSUPPORTED_FP_STATUS in bit_exact_strict_with_fp_status.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_rtz_f16_f32(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32, flags, exec_mask,
                                 instruction_flags, d, a, b, /*allow_all_mode3_omod=*/false);
}

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_rtz_f16_f32(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64, flags, exec_mask,
                                 instruction_flags, d, a, b, /*allow_all_mode3_omod=*/false);
}

// gfx950 shares the gfx942 numeric and zero-TRAPSTS model on MI350X.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_rtz_f16_f32(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32, flags, exec_mask,
                                 instruction_flags, d, a, b, /*allow_all_mode3_omod=*/true);
}

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_rtz_f16_f32(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64, flags, exec_mask,
                                 instruction_flags, d, a, b, /*allow_all_mode3_omod=*/true);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 numeric model, including SDWA.
// RTZ conversion raises no causes, so FP-status requests preserve sticky status.
int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert<rocjitsu::arith::PackedConversion::HalfRtz, true, true, true,
                 SdwaOutput::Unmodified>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert_wave64<rocjitsu::arith::PackedConversion::HalfRtz, true, true, true,
                        SdwaOutput::Unmodified>(flags, exec_mask, instruction_flags, d, a, b);
}
