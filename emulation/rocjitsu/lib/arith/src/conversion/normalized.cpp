// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16/FP32 conversion to signed/unsigned normalized 16-bit encodings.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/normalized.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "conversion/rdna_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Convert one selected FP16/FP32 value to normalized signed/unsigned 16-bit bits, honoring
// input flushing.
template <bool Unsigned, bool Half>
uint16_t normalized(uint32_t raw, uint32_t mode, bool flush_input) {
  if constexpr (Half) {
    uint16_t bits = uint16_t(raw >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
    if (flush_input && (bits & 0x7fff) < 0x400) {
      bits &= 0x8000;
    }
    raw = rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(bits));
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    raw &= 0x7fffffff;
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    raw ^= 0x80000000;
  }
  double value = rocjitsu::arith::as_float(raw);
  if (__builtin_isnan(value)) {
    return 0;
  }
  constexpr double scale = Unsigned ? 65535 : 32767;
  value = value < (Unsigned ? 0 : -1) ? (Unsigned ? 0 : -1) : value > 1 ? 1 : value;

  // rocjitsu's normalized model uses an exact double product before rounding
  // to nearest-even, avoiding FP32 products that round onto a false tie.
  double product = value * scale;
  double lower = __builtin_floor(product), fraction = product - lower;
  int32_t result = int32_t(lower);
  result += fraction > 0.5 || (fraction == 0.5 && (uint32_t(result) & 1));
  return uint16_t(result);
}

// Convert to normalized 16-bit values for the selected lanes. Reject invalid controls before
// changing outputs.
template <bool Unsigned, rocjitsu::arith::NormalizedForm Form, bool AcceptExact = false>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b, bool preserve_half = true) {
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return convert<Unsigned, Form, AcceptExact>(flags, exec_mask, uint32_t(mode), d, source,
                                                      b, preserve_half);
        });
  }
  constexpr bool unary = Form == rocjitsu::arith::NormalizedForm::Half;
  constexpr bool half = Form != rocjitsu::arith::NormalizedForm::PackedFloat;
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                         RJ_INTERNAL_ARITH_ALU_CLAMP | (half ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0) |
                         (unary ? RJ_INTERNAL_ARITH_ALU_HIGH_D | RJ_INTERNAL_ARITH_ALU_OMOD_MASK
                                : RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                      (half ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0));
  if (int error = rocjitsu::arith::validate(flags, mode & ~known,
                                            RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  // Each conversion has one model. Entry points accept exact requests once their results have
  // been checked against hardware captures. The reporting unary wrapper observes the original
  // source.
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

  // Flush half inputs before widening; widened subnormals would be normal FP32 values.
  const bool flush_input = half && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::normalized_x86_64_v4<Unsigned, Form>(
        exec_mask, mode, d[0], a[0], unary ? nullptr : b[0], flush_input, preserve_half);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::normalized_x86_64_v3<Unsigned, Form>(
        exec_mask, mode, d[0], a[0], unary ? nullptr : b[0], flush_input, preserve_half);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  // Stage results before writing D; unary forms also preserve its unselected halfword.
  uint32_t result[32];
  unsigned shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t low = normalized<Unsigned, half>(a[0][lane], mode, flush_input);
    if constexpr (unary) {
      result[lane] =
          preserve_half || shift ? (d[0][lane] & ~(65535u << shift)) | (low << shift) : low;
    } else {
      result[lane] =
          low | (uint32_t(normalized<Unsigned, half>(b[0][lane], mode >> 1, flush_input)) << 16);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Convert to normalized 16-bit values for Wave64. Reject invalid controls before changing
// outputs.
template <bool Unsigned, rocjitsu::arith::NormalizedForm Form, bool AcceptExact = false>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a, const uint32_t *const *b, bool preserve_half = true) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = convert<Unsigned, Form, AcceptExact>(flags, 0, mode, nullptr, nullptr, nullptr,
                                                       preserve_half)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source_a = a[0] + half * 32, *source_b = nullptr;
    if constexpr (Form != rocjitsu::arith::NormalizedForm::Half) {
      source_b = b[0] + half * 32;
    }
    if (int error = convert<Unsigned, Form, AcceptExact>(flags, uint32_t(exec_mask >> (half * 32)),
                                                         half_instruction_flags, &dest, &source_a,
                                                         &source_b, preserve_half)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Both normalized pack inputs are status-silent. A single normalized FP16 input
// raises INVALID on an sNaN or INPUT_DENORM on a retained subnormal. RDNA1/2 (_gfx10) keep
// the zero-extending gfx942 numeric model in every mode; their ISA dispatch masks the bytes.
template <bool Unsigned, bool Gfx12, bool Gfx10 = false, typename Mask>
int normalized_half_rdna(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                         const uint32_t *const *a, uint32_t *status) {
  auto numeric = [](uint64_t flags, Mask active, uint64_t mode, uint32_t *const *d,
                    const uint32_t *const *a) {
    if constexpr (!Gfx12) {
      flags &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    }
    if constexpr (sizeof(Mask) == 4) {
      return convert<Unsigned, rocjitsu::arith::NormalizedForm::Half, true>(flags, active, mode, d,
                                                                            a, nullptr, !Gfx10);
    } else {
      return convert_wave64<Unsigned, rocjitsu::arith::NormalizedForm::Half, true>(
          flags, active, mode, d, a, nullptr, !Gfx10);
    }
  };
  auto classify = [](uint64_t raw, uint64_t flags, uint32_t mode) -> uint32_t {
    const uint16_t bits =
        uint16_t(raw >> ((mode & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 16 : 0)) & 0x7fff;
    if (bits > 0x7c00 && !(bits & 0x0200)) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
    return bits && bits < 0x0400 && !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)
               ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM
               : 0;
  };
  // gfx1100 drops these causes under any nonzero OMOD; gfx1201 keeps them. CLAMP drops them on
  // both (MODE 0xf0 captures of v_cvt_norm_i16_f16_e64).
  const bool enabled = (Gfx12 || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                                  !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK))) &&
                       !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP);
  return rocjitsu::arith::report_rdna_conversion<false>(flags, exec, mode, d, a, status, enabled,
                                                        numeric, classify);
}

} // namespace

// Convert F32 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return convert<false, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F32 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return convert<true, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F16 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *excp_flag_user) {
  return convert<false, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F16 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *excp_flag_user) {
  return convert<true, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F16 to I16 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_norm_i16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<false, false>(flags, exec_mask, instruction_flags, d, a, status);
}

int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<false, true>(flags, exec_mask, instruction_flags, d, a, status);
}

// Convert F16 to U16 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_norm_u16_f16_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<true, false>(flags, exec_mask, instruction_flags, d, a, status);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<true, true>(flags, exec_mask, instruction_flags, d, a, status);
}

// Convert F32 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F32 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F16 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *excp_flag_user) {
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F16 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b,
                                                      [[maybe_unused]] uint32_t *excp_flag_user) {
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

// Convert F16 to I16 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_norm_i16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<false, false>(flags, exec_mask, instruction_flags, d, a, status);
}

int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<false, true>(flags, exec_mask, instruction_flags, d, a, status);
}

// Convert F16 to U16 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_cvt_norm_u16_f16_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<true, false>(flags, exec_mask, instruction_flags, d, a, status);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<true, true>(flags, exec_mask, instruction_flags, d, a, status);
}

// Convert F16 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *trapsts) {
  return convert<false, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b);
}

// Convert F16 to I16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *trapsts) {
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b);
}

// Convert F16 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *trapsts) {
  return convert<true, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b);
}

// Convert F16 to U16 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *trapsts) {
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<false, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<true, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, false);
}

// Convert with gfx942 low-half zero-extension and high-half preservation.
int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr, false);
}

// gfx950 shares the gfx942 numeric model; empirically exact on MI350X.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *const *d,
                                                    const uint32_t *const *a) {
  return rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 unary normalized model; low-half
// zero-extension remains part of this API, while RDNA1/2 ISA dispatch masks low-half
// destination writes. Older CDNA uses its separate gfx9 policy entries. FP status follows
// the measured pre-gfx12 model.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<false, false, true>(flags, exec_mask, instruction_flags, d, a,
                                                  status);
}

int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<false, false, true>(flags, exec_mask, instruction_flags, d, a,
                                                  status);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<true, false, true>(flags, exec_mask, instruction_flags, d, a, status);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a, uint32_t *status) {
  return normalized_half_rdna<true, false, true>(flags, exec_mask, instruction_flags, d, a, status);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx12(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx1250(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx12(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx12(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx1250(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx12(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return convert<false, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return convert<true, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::Half, true>(
      flags, exec_mask, instruction_flags, d, a, nullptr);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_i16_f32_w32(flags, exec_mask, instruction_flags, d, a, b);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_i16_f32_w64(flags, exec_mask, instruction_flags, d, a, b);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_u16_f32_w32(flags, exec_mask, instruction_flags, d, a, b);
}

// gfx1250 inherits the shared RDNA numeric model; strict exact is unsupported pending gfx1250
// captures.
int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/false)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_u16_f32_w64(flags, exec_mask, instruction_flags, d, a, b);
}

namespace {

template <typename Call, typename Mask>
int run_cdna_pk_norm_f16(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                         uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                         bool allow_mode3_clamp) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  const bool unmeasured_clamp =
      !allow_mode3_clamp && (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  if (((instruction_flags >> 32) || unmeasured_clamp) &&
      rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = call(numeric_flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return call(numeric_flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

template <typename Call, typename Mask>
int run_cdna_pk_norm_f32(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                         uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                         bool allow_mode3_clamp) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  const bool unmeasured_clamp =
      !allow_mode3_clamp && (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  if (((instruction_flags >> 32) || unmeasured_clamp) &&
      rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = call(numeric_flags, 0, instruction_flags, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return call(numeric_flags, exec_mask, instruction_flags, d, a, b);
}

} // namespace

// gfx942 shares the RDNA3 packed normalized model and leaves TRAPSTS unchanged across all 8
// MI300X Wave 3A guest MODE presets; DPP and unmeasured VOP3 CLAMP reject mode 3.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_i16_f32_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_i16_f32_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_u16_f32_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/false);
}

// gfx950 shares the gfx942 packed normalized numeric and zero-TRAPSTS model on MI350X (including
// VOP3 CLAMP, captured in div_cvt_micro).
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       [[maybe_unused]] uint32_t *trapsts) {
  return run_cdna_pk_norm_f16(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_i16_f32_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_i16_f32_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t instruction_flags,
                                                       uint32_t *const *d, const uint32_t *const *a,
                                                       const uint32_t *const *b) {
  return run_cdna_pk_norm_f32(rj_internal_arith_v_cvt_pk_norm_u16_f32_w64, flags, exec_mask,
                              instruction_flags, d, a, b, /*allow_mode3_clamp=*/true);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 packed normalized model, which is
// status-silent.
int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *) {
  return convert<false, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *) {
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *) {
  return convert<true, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b, uint32_t *) {
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::PackedHalf, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b) {
  return convert<false, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b) {
  return convert_wave64<false, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b) {
  return convert<true, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags,
                                                      uint32_t *const *d, const uint32_t *const *a,
                                                      const uint32_t *const *b) {
  return convert_wave64<true, rocjitsu::arith::NormalizedForm::PackedFloat, true>(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b);
}
