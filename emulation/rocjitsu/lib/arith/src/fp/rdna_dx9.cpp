// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rj_arith/detail/rj_arith_fp.h"

int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b, uint32_t *trapsts) {
  // The GFX10 SDWA bridge passes preselected operands here.
  if (mode >> 32 && (mode & RJ_INTERNAL_ARITH_ALU_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  return rj_internal_arith_v_mul_dx9_zero_f32_w32(flags, exec_mask, mode, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t mode, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user) {
  return rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx12(flags, exec_mask, mode, d, a, b,
                                                        excp_flag_user);
}

int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b, uint32_t *trapsts) {
  // The GFX10 SDWA bridge passes preselected operands here.
  if (mode >> 32 && (mode & RJ_INTERNAL_ARITH_ALU_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  return rj_internal_arith_v_mul_dx9_zero_f32_w64(flags, exec_mask, mode, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                                     uint64_t mode, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user) {
  return rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx12(flags, exec_mask, mode, d, a, b,
                                                        excp_flag_user);
}
