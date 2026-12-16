// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Legacy Wave32 DX9 multiply helper. Its post-round flush differs from the shared RDNA3
// implementation used by the gfx1150 VM.
#include "rj_arith/detail/rj_arith_dual.h"

int rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags, uint32_t *d,
                                                          const uint32_t *a, const uint32_t *b,
                                                          uint32_t *trapsts) {
  if (instruction_flags) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  // Loose multiplication already flushes rounded results in the ordinary SIMD path.
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ||
      !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx12(flags, exec_mask, 0, d, a, b,
                                                               trapsts);
  }
  // Stage before stores so overlapping operands remain intact. This legacy path
  // rounds the product before testing it for subnormality.
  uint32_t results[32]{};
  uint32_t *output = results;
  if (int error = rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx12(
          flags & ~RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, exec_mask, 0, output, a, b,
          trapsts)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int lane = 0; lane < 32; ++lane) {
    if (exec_mask & (1U << lane)) {
      const uint32_t value = results[lane];
      d[lane] = (value & 0x7f800000U) ? value : value & 0x80000000U;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
