// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Conversions between FP32 and signed/unsigned 32-bit integers.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/conversion32.h"
#include "common/alu.h"
#include "common/bits.h"
#include "common/validation.h"
#include "conversion/float_conversion.h"
#include "conversion/rdna_status.h"
#include "fp/rounding_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

using rocjitsu::arith::FpArch;

template <rocjitsu::arith::Conversion32 Op>
inline uint32_t int_to_f32_causes(uint32_t a, uint64_t flags) {
  if (!a) {
    return 0;
  }
  const double exact =
      Op == rocjitsu::arith::Conversion32::SignedToFloat ? double(int32_t(a)) : double(a);
  const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
  const uint32_t rounded = rocjitsu::arith::conversion_detail::convert32<Op>(a, flags, 0);
  return rocjitsu::arith::rounding_causes<false>(rocjitsu::arith::double_bits(exact), rounded,
                                                 rounding);
}

// Convert FP32 and 32-bit integers for the selected lanes. Reject invalid controls before
// changing outputs.
template <rocjitsu::arith::Conversion32 Op, bool AcceptExact = false, bool ReportStatus = false,
          FpArch Arch = FpArch::Gfx12>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, uint32_t *excp_flag_user = nullptr) {
  if (ReportStatus && exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return convert<Op, AcceptExact, ReportStatus, Arch>(flags, exec_mask, uint32_t(mode), d,
                                                              source, excp_flag_user);
        });
  }
  constexpr bool to_float = Op == rocjitsu::arith::Conversion32::SignedToFloat ||
                            Op == rocjitsu::arith::Conversion32::UnsignedToFloat;
  const uint32_t known =
      RJ_ARITH_ALU_CLAMP | (to_float ? 0 : RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A) |
      (Op == rocjitsu::arith::Conversion32::Nearest || Op == rocjitsu::arith::Conversion32::Floor
           ? 0
           : RJ_ARITH_ALU_OMOD_MASK);
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          (ReportStatus && Arch == FpArch::PreGfx12 ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0) |
              RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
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
  uint32_t causes = 0;
  // CLAMP and the encoded OMOD suppress integer-to-float causes entirely. Decide once per
  // wave, before the pre-gfx12 rewrite below can clear OMOD out of the numeric mode.
  const bool classify = ReportStatus && to_float && report &&
                        (Arch == FpArch::Gfx12 || (flags & RJ_ARITH_FP_DX10_CLAMP_OFF)) &&
                        !(mode & (RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK));
  if constexpr (ReportStatus && Arch == FpArch::PreGfx12) {
    // The encoded OMOD suppresses status even when guest controls disable scaling.
    mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::conversion32_x86_64_v4<Op>(flags, exec_mask, mode, d[0], a[0],
                                                classify ? &causes : nullptr);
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
    rocjitsu::arith::conversion32_x86_64_v3<Op>(flags, exec_mask, mode, d[0], a[0],
                                                classify ? &causes : nullptr);
    if constexpr (ReportStatus) {
      if (report) {
        *excp_flag_user |= causes;
      }
    }
    return RJ_ARITH_SUCCESS;
  }
#endif
  if constexpr (ReportStatus && to_float) {
    if (classify) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          causes |= int_to_f32_causes<Op>(a[0][lane], flags);
        }
      }
    }
  }
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = rocjitsu::arith::conversion_detail::convert32<Op>(a[0][lane], flags, mode);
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

// Convert FP32 and 32-bit integers for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Conversion32 Op, bool AcceptExact = false, bool ReportStatus = false,
          FpArch Arch = FpArch::Gfx12>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a, uint32_t *excp_flag_user = nullptr) {
  if (ReportStatus && exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = convert<Op, AcceptExact, ReportStatus, Arch>(flags, 0, mode, nullptr, nullptr,
                                                               excp_flag_user)) {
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
    if (int error = convert<Op, AcceptExact, ReportStatus, Arch>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &source,
            report ? &causes : nullptr)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_ARITH_SUCCESS;
}

// Use the existing scalar/AVX numeric conversion for each selected public architecture.
template <typename Int, bool Gfx12, typename Mask>
int truncate_rdna(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a, uint32_t *status) {
  constexpr auto op = std::is_signed_v<Int> ? rocjitsu::arith::Conversion32::FloatToSigned
                                            : rocjitsu::arith::Conversion32::FloatToUnsigned;
  const auto numeric = [](uint64_t f, Mask mask, uint64_t control, uint32_t *const *dest,
                          const uint32_t *const *source) {
    f &= ~RJ_ARITH_FP_DX10_CLAMP_OFF;
    if constexpr (sizeof(Mask) == 8) {
      return convert_wave64<op, true>(f, mask, control, dest, source);
    } else {
      return convert<op, true>(f, mask, control, dest, source);
    }
  };
  using Format = rocjitsu::arith::conversion_model::fp_format::F32;
  return rocjitsu::arith::report_rdna_conversion<false>(
      flags, exec, mode, d, a, status,
      rocjitsu::arith::conversion_status_enabled<Gfx12>(flags, mode), numeric,
      rocjitsu::arith::truncation_causes<Format, Int>);
}

} // namespace

// Convert I32 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_i32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<rocjitsu::arith::Conversion32::SignedToFloat, true, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert U32 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_u32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<rocjitsu::arith::Conversion32::UnsignedToFloat, true, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i32_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return truncate_rdna<int32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u32_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return truncate_rdna<uint32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_nearest_i32_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert<rocjitsu::arith::Conversion32::Nearest, true>(flags, exec_mask, instruction_flags,
                                                               d, a);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_floor_i32_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert<rocjitsu::arith::Conversion32::Floor, true>(flags, exec_mask, instruction_flags, d,
                                                             a);
}

// Convert I32 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_i32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<rocjitsu::arith::Conversion32::SignedToFloat, true, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert U32 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_f32_u32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<rocjitsu::arith::Conversion32::UnsignedToFloat, true, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i32_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return truncate_rdna<int32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u32_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return truncate_rdna<uint32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_nearest_i32_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert_wave64<rocjitsu::arith::Conversion32::Nearest, true>(flags, exec_mask,
                                                                      instruction_flags, d, a);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_floor_i32_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags);
  return convert_wave64<rocjitsu::arith::Conversion32::Floor, true>(flags, exec_mask,
                                                                    instruction_flags, d, a);
}

// Convert I32 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_i32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert<rocjitsu::arith::Conversion32::SignedToFloat, true, true, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert I32 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_i32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert_wave64<rocjitsu::arith::Conversion32::SignedToFloat, true, true, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert U32 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_u32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert<rocjitsu::arith::Conversion32::UnsignedToFloat, true, true, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert U32 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_u32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert_wave64<rocjitsu::arith::Conversion32::UnsignedToFloat, true, true,
                        FpArch::PreGfx12>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i32_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F32 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_i32_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F32 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u32_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F32 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_u32_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f32_i32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_f32_i32_w32_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f32_i32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_f32_i32_w64_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f32_u32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_f32_u32_w32_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_f32_u32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_f32_u32_w64_gfx12(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion32::FloatToSigned, true>(flags, exec_mask,
                                                                     instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion32::FloatToSigned, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_u32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert<rocjitsu::arith::Conversion32::FloatToUnsigned, true>(flags, exec_mask,
                                                                       instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_u32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return convert_wave64<rocjitsu::arith::Conversion32::FloatToUnsigned, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_arith_v_cvt_floor_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_floor_i32_f32_w32(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_arith_v_cvt_floor_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_floor_i32_f32_w64(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_arith_v_cvt_nearest_i32_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_nearest_i32_f32_w32(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_arith_v_cvt_nearest_i32_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_arith_v_cvt_nearest_i32_f32_w64(flags, exec_mask, instruction_flags, d, a);
}

// gfx942 shares the RDNA3 numeric model; empirically exact on MI300X.
int rj_arith_v_cvt_f32_i32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion32::SignedToFloat, true>(flags, exec_mask,
                                                                     instruction_flags, d, a);
}

int rj_arith_v_cvt_f32_i32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion32::SignedToFloat, true>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_f32_u32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert<rocjitsu::arith::Conversion32::UnsignedToFloat, true>(flags, exec_mask,
                                                                       instruction_flags, d, a);
}

int rj_arith_v_cvt_f32_u32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  return convert_wave64<rocjitsu::arith::Conversion32::UnsignedToFloat, true>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_i32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<rocjitsu::arith::Conversion32::FloatToSigned, true>(flags, exec_mask,
                                                                     instruction_flags, d, a);
}

int rj_arith_v_cvt_i32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<rocjitsu::arith::Conversion32::FloatToSigned, true>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_u32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<rocjitsu::arith::Conversion32::FloatToUnsigned, true>(flags, exec_mask,
                                                                       instruction_flags, d, a);
}

int rj_arith_v_cvt_u32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<rocjitsu::arith::Conversion32::FloatToUnsigned, true>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_floor_i32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert<rocjitsu::arith::Conversion32::Floor, true>(flags, exec_mask, instruction_flags, d,
                                                             a);
}

int rj_arith_v_cvt_floor_i32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert_wave64<rocjitsu::arith::Conversion32::Floor, true>(flags, exec_mask,
                                                                    instruction_flags, d, a);
}

int rj_arith_v_cvt_nearest_i32_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert<rocjitsu::arith::Conversion32::Nearest, true>(flags, exec_mask, instruction_flags,
                                                               d, a);
}

int rj_arith_v_cvt_nearest_i32_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert_wave64<rocjitsu::arith::Conversion32::Nearest, true>(flags, exec_mask,
                                                                      instruction_flags, d, a);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_arith_v_cvt_f32_i32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  return rj_arith_v_cvt_f32_i32_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_f32_i32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  return rj_arith_v_cvt_f32_i32_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_f32_u32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  return rj_arith_v_cvt_f32_u32_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_f32_u32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a) {
  return rj_arith_v_cvt_f32_u32_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_i32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_i32_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_i32_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_u32_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rj_arith_v_cvt_u32_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_floor_i32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a) {
  return rj_arith_v_cvt_floor_i32_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_floor_i32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a) {
  return rj_arith_v_cvt_floor_i32_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_nearest_i32_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return rj_arith_v_cvt_nearest_i32_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_arith_v_cvt_nearest_i32_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return rj_arith_v_cvt_nearest_i32_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

// RDNA1/2 integer-to-float forms use the measured pre-gfx12 numeric and status model.
int rj_arith_v_cvt_f32_i32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert<rocjitsu::arith::Conversion32::SignedToFloat, true, true, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_i32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert_wave64<rocjitsu::arith::Conversion32::SignedToFloat, true, true, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_u32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert<rocjitsu::arith::Conversion32::UnsignedToFloat, true, true, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_f32_u32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  return convert_wave64<rocjitsu::arith::Conversion32::UnsignedToFloat, true, true,
                        FpArch::PreGfx12>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_u32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_arith_v_cvt_floor_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a) {
  // FLR and RPI leave every guest exception bit unchanged.
  return rj_arith_v_cvt_floor_i32_f32_w32(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                          instruction_flags, d, a);
}

int rj_arith_v_cvt_floor_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a) {
  // FLR and RPI leave every guest exception bit unchanged.
  return rj_arith_v_cvt_floor_i32_f32_w64(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                          instruction_flags, d, a);
}

int rj_arith_v_cvt_nearest_i32_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a) {
  // FLR and RPI leave every guest exception bit unchanged.
  return rj_arith_v_cvt_nearest_i32_f32_w32(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                            instruction_flags, d, a);
}

int rj_arith_v_cvt_nearest_i32_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a) {
  // FLR and RPI leave every guest exception bit unchanged.
  return rj_arith_v_cvt_nearest_i32_f32_w64(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                            instruction_flags, d, a);
}
