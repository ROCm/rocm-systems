// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 bit-exact FP8/BF8 DOT4 vector execution and masked result stores.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "dot/x86_64/fp8_dot_exact.h"
#include "dot/x86_64/fp8_dot_exact_x86_64.h"

namespace rocjitsu::arith {

// Evaluate DOT4 exact for the caller-selected factor formats. Preserve destination lanes
// outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void fp8_dot_exact_x86_64_v4(bool bf8_a, bool bf8_b, uint32_t exec_mask, uint32_t instruction_flags,
                             uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  if (bf8_a) {
    if (bf8_b) {
      exact_dot8::fp8_dot4_exact<true, true>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      exact_dot8::fp8_dot4_exact<true, false>(exec_mask, instruction_flags, d, a, b, c);
    }
  } else {
    if (bf8_b) {
      exact_dot8::fp8_dot4_exact<false, true>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      exact_dot8::fp8_dot4_exact<false, false>(exec_mask, instruction_flags, d, a, b, c);
    }
  }
}

} // namespace rocjitsu::arith
