// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// x86 SIMD interfaces for bit-exact gfx12 FP8/BF8 DOT4 kernels.
// Backend declarations; entry-point policy and dispatch remain in the family callers.

#pragma once

#include <stdint.h>

namespace rocjitsu::arith {

// Evaluate DOT4 exact for the caller-selected factor formats. Preserve destination lanes
// outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void fp8_dot_exact_x86_64_v3(bool bf8_a, bool bf8_b, uint32_t exec_mask, uint32_t instruction_flags,
                             uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c);

// Evaluate DOT4 exact for the caller-selected factor formats. Preserve destination lanes
// outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void fp8_dot_exact_x86_64_v4(bool bf8_a, bool bf8_b, uint32_t exec_mask, uint32_t instruction_flags,
                             uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c);

} // namespace rocjitsu::arith
