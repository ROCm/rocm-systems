// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Conversions between FP64 and FP32 or 32-bit integers in split VGPR layouts.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/conversion64.h"
#include "common/alu.h"
#include "common/validation.h"
#include "conversion/float_conversion.h"
#include "conversion/rdna_status.h"
#include "fp/fp64_impl.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Convert FP64, FP32, or 32-bit integers for the selected lanes. Reject invalid controls
// before changing outputs.
template <rocjitsu::arith::Conversion64 Op, bool AcceptExact = false>
int convert(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
            const uint32_t *const *a, bool quiet_nan = true) {
  constexpr bool from_integer = Op == rocjitsu::arith::Conversion64::SignedToDouble ||
                                Op == rocjitsu::arith::Conversion64::UnsignedToDouble;
  constexpr bool to_double = from_integer || Op == rocjitsu::arith::Conversion64::FloatToDouble;
  const uint32_t known =
      RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
      (from_integer ? 0 : RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A);
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
              RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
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
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::conversion64_x86_64_v4<Op>(flags, exec_mask, mode, d, a, quiet_nan);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::conversion64_x86_64_v3<Op>(flags, exec_mask, mode, d, a, quiet_nan);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[to_double ? 2 : 1][32];
  for (int lane = 0; lane < 32; ++lane) {
    if constexpr (to_double || Op == rocjitsu::arith::Conversion64::DoubleToFloat) {
      uint64_t raw = a[0][lane];
      if constexpr (!to_double) {
        raw |= uint64_t(a[1][lane]) << 32;
      }
      uint64_t bits =
          rocjitsu::arith::conversion_detail::convert64<Op>(raw, flags, mode, quiet_nan);
      result[0][lane] = uint32_t(bits);
      if constexpr (to_double) {
        result[1][lane] = uint32_t(bits >> 32);
      }
    } else {
      double value = rocjitsu::arith::fp64_input(a, lane, mode);
      if constexpr (Op == rocjitsu::arith::Conversion64::DoubleToUnsigned) {
        // Match rocjitsu's sema_lower.py: truncate, saturate, map NaN to zero.
        // Classify before casting, to avoid undefined out-of-range casts.
        result[0][lane] = !(value > 0) ? 0 : value >= 4294967296.0 ? UINT32_MAX : uint32_t(value);
      } else {
        result[0][lane] = __builtin_isnan(value)   ? 0
                          : value >= 2147483648.0  ? uint32_t(INT32_MAX)
                          : value <= -2147483648.0 ? uint32_t(INT32_MIN)
                                                   : uint32_t(int32_t(value));
      }
      // Integer outputs ignore CLAMP and OMOD numerically. GPU exception
      // reporting is not part of the host FP environment contract.
    }
  }
  for (int reg = 0; reg < (to_double ? 2 : 1); ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[reg][lane] = result[reg][lane];
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Convert FP64, FP32, or 32-bit integers for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::Conversion64 Op, bool AcceptExact = false>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *const *d,
                   const uint32_t *const *a, bool quiet_nan = true) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = convert<Op, AcceptExact>(flags, 0, mode, nullptr, nullptr, quiet_nan)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  constexpr bool to_double = Op == rocjitsu::arith::Conversion64::SignedToDouble ||
                             Op == rocjitsu::arith::Conversion64::UnsignedToDouble ||
                             Op == rocjitsu::arith::Conversion64::FloatToDouble;
  constexpr int inputs = to_double ? 1 : 2, outputs = to_double ? 2 : 1;
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest[outputs];
    const uint32_t *source[inputs];
    for (int reg = 0; reg < outputs; ++reg) {
      dest[reg] = d[reg] + half * 32;
    }
    for (int reg = 0; reg < inputs; ++reg) {
      source[reg] = a[reg] + half * 32;
    }
    if (int error = convert<Op, AcceptExact>(flags, uint32_t(exec_mask >> (half * 32)), mode, dest,
                                             source, quiet_nan)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

enum class IntegerWidenArch { Rdna3, Gfx12, Cdna };

template <rocjitsu::arith::Conversion64 Op, IntegerWidenArch Arch, typename Mask>
int widen_integer(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a) {
  using namespace rocjitsu::arith;
  if (int error = validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (Arch != IntegerWidenArch::Gfx12) {
    mode = rdna3_output_modifiers(flags, mode);
  }
  if constexpr (Arch != IntegerWidenArch::Cdna) {
    // Both integer input widths convert exactly. Encoded OMOD and CLAMP are status-silent too.
    flags = without_fp_status(flags);
  }
  flags &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  if constexpr (sizeof(Mask) == 4) {
    return convert<Op, true>(flags, exec_mask, uint32_t(mode), d, a);
  } else {
    return convert_wave64<Op, true>(flags, exec_mask, uint32_t(mode), d, a);
  }
}

// Use the existing scalar/AVX numeric conversion for each selected public architecture.
template <typename Int, bool Gfx12, typename Mask>
int truncate_rdna(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a, uint32_t *status) {
  constexpr auto op = std::is_signed_v<Int> ? rocjitsu::arith::Conversion64::DoubleToSigned
                                            : rocjitsu::arith::Conversion64::DoubleToUnsigned;
  const auto numeric = [](uint64_t f, Mask mask, uint64_t control, uint32_t *const *dest,
                          const uint32_t *const *source) {
    if (control >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    f &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    if constexpr (sizeof(Mask) == 8) {
      return convert_wave64<op, true>(f, mask, control, dest, source);
    } else {
      return convert<op, true>(f, mask, control, dest, source);
    }
  };
  using Format = rocjitsu::arith::conversion_model::fp_format::F64;
  return rocjitsu::arith::report_rdna_conversion<true>(
      flags, exec, mode, d, a, status,
      rocjitsu::arith::conversion_status_enabled<Gfx12>(flags, mode), numeric,
      rocjitsu::arith::truncation_causes<Format, Int>);
}

template <rocjitsu::arith::Conversion64 Op, bool Gfx12, typename Mask>
int convert_float_rdna(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                       const uint32_t *const *a, uint32_t *status) {
  using namespace rocjitsu::arith;
  using namespace conversion_model::fp_format;
  constexpr bool widen = Op == Conversion64::FloatToDouble;
  using From = std::conditional_t<widen, F32, F64>;
  using To = std::conditional_t<widen, F64, F32>;
  const auto numeric = [](uint64_t f, Mask mask, uint64_t control, uint32_t *const *dest,
                          const uint32_t *const *source) -> int {
    if (control >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if constexpr (Gfx12) {
      f &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    } else {
      control = rdna3_output_modifiers(f, control);
    }
    const bool quiet = !widen || Gfx12 || (f & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
    if constexpr (sizeof(Mask) == 8) {
      return convert_wave64<Op, true>(f, mask, control, dest, source, quiet);
    } else {
      return convert<Op, true>(f, mask, control, dest, source, quiet);
    }
  };
  return report_rdna_conversion<!widen>(flags, exec, mode, d, a, status,
                                        conversion_status_enabled<Gfx12>(flags, mode) &&
                                            !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP),
                                        numeric, floating_conversion_causes<From, To>);
}

} // namespace

// Convert I32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_i32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::SignedToDouble, IntegerWidenArch::Gfx12>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert U32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_u32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::UnsignedToDouble, IntegerWidenArch::Gfx12>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert F64 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_i32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return truncate_rdna<int32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F64 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_u32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return truncate_rdna<uint32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to F64 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f64_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::FloatToDouble, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F64 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f32_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::DoubleToFloat, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert I32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_i32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::SignedToDouble, IntegerWidenArch::Gfx12>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert U32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_u32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::UnsignedToDouble, IntegerWidenArch::Gfx12>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert F64 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_i32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return truncate_rdna<int32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F64 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_u32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return truncate_rdna<uint32_t, true>(flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F32 to F64 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f64_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::FloatToDouble, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert F64 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f32_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::DoubleToFloat, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Convert I32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_i32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::SignedToDouble, IntegerWidenArch::Rdna3>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert I32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_i32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::SignedToDouble, IntegerWidenArch::Rdna3>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert U32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_u32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::UnsignedToDouble, IntegerWidenArch::Rdna3>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert U32 to F64 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_f64_u32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::UnsignedToDouble, IntegerWidenArch::Rdna3>(
      flags, exec_mask, instruction_flags, d, a);
}

// Convert F64 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_i32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F64 to I32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_i32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F64 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_u32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F64 to U32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_u32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F32 to F64 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f64_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::FloatToDouble, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F32 to F64 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f64_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::FloatToDouble, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F64 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f32_f64_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::DoubleToFloat, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// Convert F64 to F32 for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_f32_f64_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::DoubleToFloat, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_f32_f64_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_f32_f64_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_f64_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_f64_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_i32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_i32_w32_gfx12(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_i32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_i32_w64_gfx12(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_u32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_u32_w32_gfx12(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_f64_u32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_u32_w64_gfx12(flags, exec_mask, instruction_flags, d, a);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_i32_f64_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_i32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_i32_f64_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u32_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_u32_f64_w32_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_u32_f64_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_u32_f64_w64_gfx12(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// gfx942 shares the RDNA3 numeric model; empirically exact on MI300X.
int rj_internal_arith_v_cvt_f32_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return convert<rocjitsu::arith::Conversion64::DoubleToFloat, true>(flags, exec_mask,
                                                                     instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f32_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return convert_wave64<rocjitsu::arith::Conversion64::DoubleToFloat, true>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return convert<rocjitsu::arith::Conversion64::FloatToDouble, true>(
      flags, exec_mask, instruction_flags, d, a, bool(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
}

int rj_internal_arith_v_cvt_f64_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return convert_wave64<rocjitsu::arith::Conversion64::FloatToDouble, true>(
      flags, exec_mask, instruction_flags, d, a, bool(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
}

int rj_internal_arith_v_cvt_f64_i32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::SignedToDouble, IntegerWidenArch::Cdna>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_i32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::SignedToDouble, IntegerWidenArch::Cdna>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::UnsignedToDouble, IntegerWidenArch::Cdna>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return widen_integer<rocjitsu::arith::Conversion64::UnsignedToDouble, IntegerWidenArch::Cdna>(
      flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_i32_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_i32_f64_w32(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_i32_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_i32_f64_w64(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_u32_f64_w32(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_u32_f64_w64(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_cvt_f32_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_f32_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f32_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_f32_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f64_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_f64_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f64_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_f64_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f64_i32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_i32_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_i32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_i32_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_u32_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_u32_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_i32_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_i32_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_i32_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_i32_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_u32_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, uint32_t *trapsts) {
  return rj_internal_arith_v_cvt_u32_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 numeric model and share its FP64
// conversion status model.
int rj_internal_arith_v_cvt_f32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::DoubleToFloat, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::DoubleToFloat, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f64_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::FloatToDouble, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f64_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return convert_float_rdna<rocjitsu::arith::Conversion64::FloatToDouble, false>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f64_i32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_i32_w32(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                             instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_i32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_i32_w64(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                             instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_u32_w32(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                             instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_f64_u32_w64(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                             instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_i32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_i32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<int32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *trapsts) {
  return truncate_rdna<uint32_t, false>(flags, exec_mask, instruction_flags, d, a, trapsts);
}
