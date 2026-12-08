// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Byte-to-FP32 conversion, signed nibble offsets, and FP32-to-byte packing.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/byte_conversion.h"
#include "common/alu.h"
#include "common/validation.h"
#include "conversion/float_conversion.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

// Convert selected bytes to FP32 for the selected lanes. Reject invalid controls before
// changing outputs.
template <int Byte>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a) {
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return convert<Byte>(flags, exec_mask, uint32_t(mode), d, source);
        });
  }
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~(RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::byte_conversion_x86_64_v4<Byte>(exec_mask, mode, d[0], a[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    rocjitsu::arith::byte_conversion_x86_64_v3<Byte>(exec_mask, mode, d[0], a[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
  // rocjitsu's execute_v_cvt_f32_ubyte*_vop3 extracts an unsigned byte,
  // converts it exactly, then applies OMOD and CLAMP.
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    float value = float((a[0][lane] >> (8 * Byte)) & 255);
    result[lane] = rocjitsu::arith::as_bits(rocjitsu::arith::alu_output(value, mode));
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_ARITH_SUCCESS;
}

} // namespace

// Convert UBYTE0 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte0_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<0>(flags, exec_mask, instruction_flags, d, a);
}

// Convert UBYTE1 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte1_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<1>(flags, exec_mask, instruction_flags, d, a);
}

// Convert UBYTE2 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte2_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<2>(flags, exec_mask, instruction_flags, d, a);
}

// Convert UBYTE3 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte3_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<3>(flags, exec_mask, instruction_flags, d, a);
}

// Convert I4 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_off_f32_i4_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return rj_arith_v_cvt_off_f32_i4_w32_gfx12(flags, exec_mask, uint32_t(mode), d, source);
        });
  }
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~(RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::nibble_offset_x86_64_v4(exec_mask, mode, d[0], a[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    rocjitsu::arith::nibble_offset_x86_64_v3(exec_mask, mode, d[0], a[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    int nibble = int(a[0][lane] & 15);
    if (nibble & 8) {
      nibble -= 16;
    }
    result[lane] =
        rocjitsu::arith::as_bits(rocjitsu::arith::alu_output(float(nibble) * 0.0625f, mode));
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_ARITH_SUCCESS;
}

// Convert the selected input format and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_u8_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *const *d, const uint32_t *const *a,
                                       const uint32_t *const *b, const uint32_t *const *c,
                                       [[maybe_unused]] uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, exec_mask, uint32_t(mode), d, source, b,
                                                    c, nullptr);
        });
  }
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_CLAMP),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::byte_pack_x86_64_v4(flags, exec_mask, mode, d[0], a[0], b[0], c[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    rocjitsu::arith::byte_pack_x86_64_v3(flags, exec_mask, mode, d[0], a[0], b[0], c[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = rocjitsu::arith::conversion_detail::byte_pack_policy(flags, mode)(
        a[0][lane], b[0][lane], c[0][lane]);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_ARITH_SUCCESS;
}

namespace {

// Byte 4 denotes the signed-nibble offset conversion.
template <int Byte>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a) {
  const auto instruction = Byte == 4 ? rj_arith_v_cvt_off_f32_i4_w32_gfx12 : convert<Byte % 4>;

  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = instruction(flags, 0, mode, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source = a[0] + half * 32;
    if (int error = instruction(flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags,
                                &dest, &source)) {
      return error;
    }
  }
  return RJ_ARITH_SUCCESS;
}

} // namespace

// Convert UBYTE0 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte0_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<0>(flags, exec_mask, mode, d, a);
}

// Convert UBYTE1 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte1_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<1>(flags, exec_mask, mode, d, a);
}

// Convert UBYTE2 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte2_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<2>(flags, exec_mask, mode, d, a);
}

// Convert UBYTE3 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte3_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<3>(flags, exec_mask, mode, d, a);
}

// Convert I4 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_off_f32_i4_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<4>(flags, exec_mask, mode, d, a);
}

// Convert the selected input format and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_u8_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint32_t *const *d, const uint32_t *const *a,
                                       const uint32_t *const *b, const uint32_t *const *c,
                                       uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (int error = rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, 0, mode, nullptr, nullptr, nullptr,
                                                     nullptr, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source_a = a[0] + half * 32, *source_b = b[0] + half * 32,
                   *source_c = c[0] + half * 32;
    if (int error = rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, uint32_t(exec_mask >> (half * 32)),
                                                       half_instruction_flags, &dest, &source_a,
                                                       &source_b, &source_c, excp_flag_user)) {
      return error;
    }
  }
  return RJ_ARITH_SUCCESS;
}

// Convert UBYTE0 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte0_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte0_w32_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE0 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte0_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte0_w64_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE1 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte1_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte1_w32_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE1 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte1_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte1_w64_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE2 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte2_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte2_w32_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE2 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte2_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte2_w64_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE3 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte3_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte3_w32_gfx12(flags, exec_mask, mode, d, a);
}

// Convert UBYTE3 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_f32_ubyte3_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_f32_ubyte3_w64_gfx12(flags, exec_mask, mode, d, a);
}

// Convert I4 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_off_f32_i4_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_off_f32_i4_w32_gfx12(flags, exec_mask, mode, d, a);
}

// Convert I4 to F32 for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_off_f32_i4_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }

  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  return rj_arith_v_cvt_off_f32_i4_w64_gfx12(flags, exec_mask, mode, d, a);
}

// Convert the selected input format and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_u8_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                 uint32_t *const *d, const uint32_t *const *a,
                                 const uint32_t *const *b, const uint32_t *const *c,
                                 [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a, b, c,
                                            nullptr);
}

// Convert the selected input format and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_u8_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                 uint32_t *const *d, const uint32_t *const *a,
                                 const uint32_t *const *b, const uint32_t *const *c,
                                 [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_pk_u8_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a, b, c,
                                            nullptr);
}

// Truncate and saturate A to a byte, selecting its position with B and retaining other bytes of C.
// Preserve the inherited PKACCUM policy: modifiers and guest rounding/flushing are ignored.
int rj_arith_v_cvt_pkaccum_u8_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint32_t *trapsts) {
  // The inherited model mismatches the gfx942 captures; strict exact stays unsupported.
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (int error = rocjitsu::arith::validate(
          flags,
          instruction_flags & ~uint64_t(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A |
                                        RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  flags = (flags & ~(RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) |
          RJ_ARITH_FP_ROUND_ZERO;
  return rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, exec_mask, 0, d, a, b, c, trapsts);
}

// Truncate and saturate A to a byte, selecting its position with B and retaining other bytes of C.
// Preserve the inherited PKACCUM policy: modifiers and guest rounding/flushing are ignored.
int rj_arith_v_cvt_pkaccum_u8_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint32_t *trapsts) {
  // The inherited model mismatches the gfx942 captures; strict exact stays unsupported.
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (int error = rocjitsu::arith::validate(
          flags,
          instruction_flags & ~uint64_t(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A |
                                        RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  flags = (flags & ~(RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) |
          RJ_ARITH_FP_ROUND_ZERO;
  return rj_arith_v_cvt_pk_u8_f32_w64_gfx12(flags, exec_mask, 0, d, a, b, c, trapsts);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_pk_u8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, exec_mask, instruction_flags, d, a, b, c,
                                            excp_flag_user);
}

// gfx1250 inherits the gfx12 numeric model; strict exact is unsupported pending gfx1250 captures.
int rj_arith_v_cvt_pk_u8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_pk_u8_f32_w64_gfx12(flags, exec_mask, instruction_flags, d, a, b, c,
                                            excp_flag_user);
}

// gfx942 shares the RDNA3 numeric model; empirically exact on MI300X.
int rj_arith_v_cvt_pk_u8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *trapsts) {
  return rj_arith_v_cvt_pk_u8_f32_w32(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_arith_v_cvt_pk_u8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t *trapsts) {
  return rj_arith_v_cvt_pk_u8_f32_w64(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// gfx950 shares the gfx942 numeric model and leaves TRAPSTS unchanged across all 8 Wave 4A
// guest MODE presets on MI350X; DPP has no CDNA4 encoding and returns UNSUPPORTED_FP_STATUS in
// mode 3.
int rj_arith_v_cvt_pk_u8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c,
                                        [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  if ((instruction_flags >> 32) && rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = rj_arith_v_cvt_pk_u8_f32_w32_gfx942(
            numeric_flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_pk_u8_f32_w32_gfx942(numeric_flags, exec_mask, instruction_flags, d, a, b,
                                             c, nullptr);
}

int rj_arith_v_cvt_pk_u8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c,
                                        [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  if ((instruction_flags >> 32) && rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = rj_arith_v_cvt_pk_u8_f32_w64_gfx942(
            numeric_flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr, nullptr)) {
      return error;
    }
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_arith_v_cvt_pk_u8_f32_w64_gfx942(numeric_flags, exec_mask, instruction_flags, d, a, b,
                                             c, nullptr);
}

// Older CDNA (gfx908/gfx90a) and RDNA1/2/3.5 inherit the RDNA3 numeric model; strict exact
// stays unsupported pending per-architecture captures.
int rj_arith_v_cvt_pk_u8_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_pk_u8_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b, c,
                                             trapsts);
}

int rj_arith_v_cvt_pk_u8_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  return rj_arith_v_cvt_pk_u8_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b, c,
                                             trapsts);
}

// MI300X (gfx942) V_CVT_PKACCUM_U8_F32 honors guest FP32 rounding and input-denormal flushing
// like V_CVT_PK_U8_F32; VOP3 source/output modifiers remain unqualified for strict exactness.
int rj_arith_v_cvt_pkaccum_u8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c,
                                             [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, instruction_flags ? RJ_ARITH_SEMANTICS_LOOSE : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate(
          flags,
          instruction_flags & ~uint64_t(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A |
                                        RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags &&
      (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return rj_arith_v_cvt_pk_u8_f32_w32_gfx12(flags, exec_mask, 0, d, a, b, c, nullptr);
}

int rj_arith_v_cvt_pkaccum_u8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c,
                                             [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, instruction_flags ? RJ_ARITH_SEMANTICS_LOOSE : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate(
          flags,
          instruction_flags & ~uint64_t(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A |
                                        RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK),
          RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags &&
      (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return rj_arith_v_cvt_pk_u8_f32_w64_gfx12(flags, exec_mask, 0, d, a, b, c, nullptr);
}

// gfx950 shares the gfx942 PKACCUM model and leaves TRAPSTS unchanged across all 8 Wave 4A
// guest MODE presets on MI350X; VOP3 modifiers remain loose-only (UNSUPPORTED_SEMANTICS in modes
// 2/3).
int rj_arith_v_cvt_pkaccum_u8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c,
                                             [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, instruction_flags ? RJ_ARITH_SEMANTICS_LOOSE : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rj_arith_v_cvt_pkaccum_u8_f32_w32_gfx942(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b, c, nullptr);
}

int rj_arith_v_cvt_pkaccum_u8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c,
                                             [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, instruction_flags ? RJ_ARITH_SEMANTICS_LOOSE : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rj_arith_v_cvt_pkaccum_u8_f32_w64_gfx942(
      rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a, b, c, nullptr);
}
