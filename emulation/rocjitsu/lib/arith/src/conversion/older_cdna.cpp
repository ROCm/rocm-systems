// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Preserve the inherited CDNA1/2 conversion policy independently of RDNA qualification.
// These are policy wrappers around the pre-qualification numeric targets, not new models.
// Mode 3 validates through an empty call so malformed controls retain their old precedence,
// then refuses explicitly even if that target later learns to report status.

#include "common/validation.h"
#include "rj_arith/detail/rj_arith_conversion.h"

namespace {
// Check malformed controls through the inherited target before rejecting strict status.
template <auto Convert, typename Mask, typename... Operands>
int inherited_conversion(uint64_t flags, Mask exec, uint64_t mode, Operands... operands) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = Convert(flags, Mask{0}, mode, operands...)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return Convert(flags, exec, mode, operands...);
}
} // namespace

int rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_cvt_f16_i16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f16_i16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f16_i16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f16_i16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f16_u16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f16_u16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f16_u16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f16_u16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_i16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_i16_f16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_i16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_i16_f16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_u16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_u16_f16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_u16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_u16_f16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f16_f32_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f16_f32_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f32_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f32_f16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f32_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_f32_f16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cvt_f32_i32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f32_i32_w32(flags, exec_mask, instruction_flags, d, a, nullptr);
}

int rj_internal_arith_v_cvt_f32_i32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f32_i32_w64(flags, exec_mask, instruction_flags, d, a, nullptr);
}

int rj_internal_arith_v_cvt_f32_u32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f32_u32_w32(flags, exec_mask, instruction_flags, d, a, nullptr);
}

int rj_internal_arith_v_cvt_f32_u32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f32_u32_w64(flags, exec_mask, instruction_flags, d, a, nullptr);
}

int rj_internal_arith_v_cvt_i32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_i32_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_i32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_i32_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_u32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_u32_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_u32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_u32_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *d,
                                                   const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_floor_i32_f32_w32(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *d,
                                                   const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_floor_i32_f32_w64(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_nearest_i32_f32_w32(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_nearest_i32_f32_w64(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f32_f64_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f32_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f32_f64_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f32_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f64_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_f32_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f64_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_f32_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_f64_i32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_i32_w32(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_i32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_i32_w64(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_u32_w32(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_f64_u32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_f64_u32_w64(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_i32_f64_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_i32_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_i32_f64_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_i32_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_u32_f64_w32_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_u32_f64_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::limit_value_only(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_u32_f64_w64_gfx942(flags, exec_mask, instruction_flags, d, a,
                                                    trapsts);
}

int rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx942(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx942(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx942(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b) {
  if (int error = rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE)) {
    return error;
  }
  return rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx942(flags, exec_mask, instruction_flags, d,
                                                            a, b);
}

int rj_internal_arith_v_pack_b32_f16_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *a, const uint32_t *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return inherited_conversion<rj_internal_arith_v_pack_b32_f16_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pack_b32_f16_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *a, const uint32_t *b,
                                              [[maybe_unused]] uint32_t *trapsts) {
  if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return inherited_conversion<rj_internal_arith_v_pack_b32_f16_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx9(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *d,
                                                    const uint32_t *a, const uint32_t *b,
                                                    uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx9(uint64_t flags, uint64_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *d,
                                                    const uint32_t *a, const uint32_t *b,
                                                    uint32_t *trapsts) {
  return inherited_conversion<rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx942>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}
