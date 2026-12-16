// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/validation.h"

namespace rocjitsu::arith {

// GFX10/11 DX10_CLAMP suppresses guest causes even for signaling instructions.
// Numeric-only F/T calls can skip both source registers.
inline uint64_t pre_gfx12_compare_flags(uint64_t flags, const uint32_t *status) {
  const bool dx10_off = flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  flags &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  // An explicit reporting request with missing storage must reach the common
  // validator, including when DX10 suppresses all arithmetic causes.
  return dx10_off || !status ? flags : without_fp_status(flags);
}

template <int Bits, bool Truth, typename Mask>
int rdna_constant_compare_status(uint64_t flags, Mask exec, uint64_t mode, Mask *result,
                                 const uint32_t *const *a, const uint32_t *const *b,
                                 uint32_t *status);

} // namespace rocjitsu::arith
