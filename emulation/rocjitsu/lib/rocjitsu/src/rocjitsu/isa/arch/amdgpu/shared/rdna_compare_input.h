// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Share pre-GFX12 RDNA constant-compare operand reads across execution, DPP and wait checks.
#pragma once

#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>

namespace rocjitsu::amdgpu {

// Constant predicates read operands in status-reporting modes when DX10_CLAMP is clear.
inline bool rdna_constant_compare_reads_inputs(uint64_t flags, bool dx10_clamp) {
  return !dx10_clamp && (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
                            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
}

} // namespace rocjitsu::amdgpu
