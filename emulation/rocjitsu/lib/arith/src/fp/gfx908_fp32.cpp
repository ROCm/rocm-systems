// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Gfx908 ADD and MUL share the unsuffixed numerical and modifier implementation.
#include "rj_arith/detail/rj_arith_fp.h"

int rj_internal_arith_v_add_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_internal_arith_v_add_f32_w32(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_add_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_internal_arith_v_add_f32_w64(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_internal_arith_v_mul_f32_w32(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_mul_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  return rj_internal_arith_v_mul_f32_w64(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}
