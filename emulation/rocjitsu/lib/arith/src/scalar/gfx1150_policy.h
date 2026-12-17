// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Qualification boundary for the gfx1150 scalar floating-point model.
#pragma once
#include "common/validation.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {
// On gfx115x DX10_CLAMP suppresses all scalar FP causes, so mode 3 reports only when
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF is set. The flag itself is consumed here.
inline uint64_t gfx1150_scalar_flags(uint64_t flags) {
  const bool enabled = flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  flags &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  return enabled ? flags : without_fp_status(flags);
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
