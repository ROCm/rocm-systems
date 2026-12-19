// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/input_status.h"
#include "common/validation.h"
#include "fp/float_output.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// CEIL, FLOOR, RNDNE and TRUNC have the same input causes. Discarding a
// fraction is exception-silent. On GFX12 only the FP32/64 output multiplier
// can also report overflow. Its input in the overflow range is already integral.
template <bool Legacy, bool Routed = false, typename Mask, typename Numeric>
int rdna_integral(uint64_t flags, Mask exec, uint64_t modifiers, uint32_t *status,
                  Numeric numeric) {
  const bool dpp = modifiers >> 32;
  const bool sdwa = modifiers & RJ_INTERNAL_ARITH_ALU_SDWA;
  const bool qualified = (Routed || !dpp) && (!sdwa || (Routed && Legacy && !dpp));
  // For GFX10 SDWA the register layer stages the selected source bytes.
  // Arithmetic still sees the raw OMOD and CLAMP before applying the value policy.
  if (sdwa && qualified && is_exact(flags)) {
    modifiers &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  }
  if (!reports_fp_status(flags)) {
    return numeric(flags, exec, modifiers, nullptr);
  }
  const auto value_flags = without_fp_status(flags);
  if (!qualified) {
    if (int error = numeric(value_flags, Mask{0}, modifiers, nullptr)) {
      return error;
    }
    if (flags & RJ_INTERNAL_ARITH_STRICT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    return numeric(value_flags, exec, modifiers, nullptr);
  }
  if (exec && !status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const bool suppress = (modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP) ||
                        (Legacy && ((modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) ||
                                    !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)));
  return numeric(suppress ? value_flags : flags, exec, modifiers, suppress ? nullptr : status);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
