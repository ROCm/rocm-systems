// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/input_status.h"
#include "common/validation.h"
#include "fp/float_output.h"
#include "fp/minmax.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Resolve the status policy before DPP routes the source or numeric OMOD is normalized.
template <Minmax3 Op>
int resolve_ternary_status(uint64_t &flags, uint64_t exec_mask, uint64_t mode, uint32_t *&status) {
  using Policy = MinmaxPolicy<Op>;
  if (exec_mask && !status && reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const bool report = reports_fp_status(flags) && !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
                      (!Policy::legacy || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                                           !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)));
  flags = without_fp_status(flags);
  status = report ? status : nullptr;
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// First-pair DEN and the selected intermediate's DEN have separate qualification.
// On GFX12 a propagating F32 operation gates first-pair DEN on the third
// operand, whereas CDNA4 (gfx950) keeps first-pair DEN independent of C. A
// number-preferring F16 first pair with an sNaN suppresses stage-two DEN.
template <int Width, typename Policy, bool GateFirstDenormOnC = true>
inline uint32_t staged_selection_causes(InputClasses a, InputClasses b, InputClasses c,
                                        InputClasses ab, uint32_t exec, bool flush) {
  uint32_t first = a.finite & b.finite & (a.denormal | b.denormal);
  if constexpr (Width == 32 && Policy::propagate_nan && GateFirstDenormOnC) {
    first &= c.finite;
  }
  uint32_t second = ab.finite & c.finite & (ab.denormal | c.denormal);
  if constexpr (Width == 16 && !Policy::legacy && !Policy::propagate_nan) {
    second &= ~(a.snan | b.snan);
  }
  return input_causes(a.snan | b.snan | c.snan, first | second, exec, flush);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
