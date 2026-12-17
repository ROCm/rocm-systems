// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/validation.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// The encoded output controls gate reporting even when exponent extraction
// ignores them numerically or the legacy MODE makes numeric scaling ineffective.
template <bool Legacy>
inline int resolve_frexp_flags(uint64_t &flags, uint64_t exec, uint64_t modifiers,
                               uint32_t *status) {
  if (exec && !status && reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP) ||
      (Legacy && ((modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) ||
                  !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)))) {
    flags = without_fp_status(flags);
  }
  return validate_semantics(flags);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
