// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx115x VALU uses the measured gfx1100 profile for ordinary and routed FP32 arithmetic.
#include "rj_arith/detail/rj_arith_fp.h"

namespace {
// GFX10 and GFX11 share the mathematical profile. The older SDWA operand
// adapter remains available to legacy numeric callers, including its validation.
template <auto Legacy, auto Qualified, typename Mask, typename... Sources>
int run(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d, Sources... sources) {
  if ((flags & RJ_ARITH_SEMANTICS_MASK) <= RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT ||
      (mode & RJ_ARITH_ALU_SDWA)) {
    return Legacy(flags, exec, mode, d, sources...);
  }
  return Qualified(flags, exec, mode, d, sources...);
}
} // namespace

int rj_arith_v_add_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run<rj_arith_v_add_f32_w32, rj_arith_v_add_f32_w32_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_add_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run<rj_arith_v_add_f32_w64, rj_arith_v_add_f32_w64_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_sub_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run<rj_arith_v_sub_f32_w32, rj_arith_v_sub_f32_w32_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_sub_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run<rj_arith_v_sub_f32_w64, rj_arith_v_sub_f32_w64_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_subrev_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts) {
  return run<rj_arith_v_subrev_f32_w32, rj_arith_v_subrev_f32_w32_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_subrev_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts) {
  return run<rj_arith_v_subrev_f32_w64, rj_arith_v_subrev_f32_w64_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_mul_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run<rj_arith_v_mul_f32_w32, rj_arith_v_mul_f32_w32_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_mul_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run<rj_arith_v_mul_f32_w64, rj_arith_v_mul_f32_w64_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_fma_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, const uint32_t *const *c,
                                   uint32_t *trapsts) {
  return run<rj_arith_v_fma_f32_w32, rj_arith_v_fma_f32_w32_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_arith_v_fma_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, const uint32_t *const *c,
                                   uint32_t *trapsts) {
  return run<rj_arith_v_fma_f32_w64, rj_arith_v_fma_f32_w64_gfx10>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}
