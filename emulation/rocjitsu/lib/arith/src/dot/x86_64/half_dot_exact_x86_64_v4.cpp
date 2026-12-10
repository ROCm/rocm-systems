// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 bit-exact packed FP16/BF16 DOT2 vector execution and masked result stores.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "dot/x86_64/half_dot_exact.h"
#include "dot/x86_64/half_dot_exact_x86_64.h"

namespace rocjitsu::arith {

// Evaluate packed DOT2 exact for the caller-selected operation. Preserve the unselected
// destination half and the lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void half_dot_exact_x86_64_v4(bool bf16, bool gfx11, bool saturate, uint32_t exec_mask,
                              uint32_t instruction_flags, uint32_t *d, const uint32_t *a,
                              const uint32_t *b, const uint32_t *c) {
  if (bf16) {
    if (gfx11) {
      exact_dot::half_dot_exact<true, true, __m512i>(saturate, exec_mask, instruction_flags, d, a,
                                                     b, c);
    } else {
      exact_dot::half_dot_exact<true, false, __m512i>(saturate, exec_mask, instruction_flags, d, a,
                                                      b, c);
    }
  } else {
    if (gfx11) {
      exact_dot::half_dot_exact<false, true, __m512i>(saturate, exec_mask, instruction_flags, d, a,
                                                      b, c);
    } else {
      exact_dot::half_dot_exact<false, false, __m512i>(saturate, exec_mask, instruction_flags, d, a,
                                                       b, c);
    }
  }
}

} // namespace rocjitsu::arith
