// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RDNA 3.5 Wave32 dual DX9 multiply.
#include "rj_arith/detail/rj_arith_dual.h"

// gfx1151 shares the RDNA3 bit-exact result and TRAPSTS rules.
int rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags, uint32_t *d,
                                                          const uint32_t *a, const uint32_t *b,
                                                          uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    return rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx12(flags, exec_mask, instruction_flags,
                                                               d, a, b, trapsts);
  }
  return rj_internal_arith_v_dual_mul_dx9_zero_f32_w32(flags, exec_mask, instruction_flags, d, a, b,
                                                       trapsts);
}
