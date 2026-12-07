// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/validation.h"
#include "fp/float_output.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// For negative x in (-1, 0), FRACT rounds 1 - |x|. The low bit of an FP
// number immediately below one is 2^(-fraction-1).
template <int Width>
uint32_t fract_causes(typename IeeeFormat<Width>::Bits raw, uint64_t flags, uint64_t mode,
                      bool legacy) {
  using F = IeeeFormat<Width>;
  using T = typename F::Bits;
  const bool scaled = mode & RJ_ARITH_ALU_OMOD_MASK;
  if ((mode & RJ_ARITH_ALU_CLAMP) ||
      (legacy && (scaled || !(flags & RJ_ARITH_FP_DX10_CLAMP_OFF)))) {
    return 0;
  }
  raw = (raw & (mode & RJ_ARITH_ALU_ABS_A ? F::sign - 1 : ~T{0})) ^
        (mode & RJ_ARITH_ALU_NEG_A ? F::sign : 0);
  const T mag = raw & (F::sign - 1);
  const T leading = T{1} << F::fraction;
  if (mag >= F::infinity) {
    return !(mag & F::quiet) ? RJ_ARITH_EXCEPTION_INVALID : 0;
  }
  if (!mag || (mag < leading && (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS))) {
    return 0;
  }
  uint32_t causes = mag < leading ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0;
  if (scaled) {
    return causes;
  }
  if (!(raw & F::sign)) {
    if (mag < leading && (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      causes |= RJ_ARITH_EXCEPTION_UNDERFLOW | RJ_ARITH_EXCEPTION_INEXACT;
    }
    return causes;
  }
  const int encoded = int(mag >> F::fraction);
  const int discard = F::bias - 1 - (encoded ? encoded : 1);
  const T significand = (mag & (leading - 1)) | (encoded ? leading : 0);
  if (discard > F::fraction || (discard > 0 && (significand & ((T{1} << discard) - 1)))) {
    causes |= RJ_ARITH_EXCEPTION_INEXACT;
  }
  return causes;
}

template <bool Legacy, typename Mask, typename Numeric>
int rdna_fract64(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                 const uint32_t *const *a, uint32_t *status, Numeric numeric) {
  flags = resolve_compatibility(flags, status ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                              : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (!reports_fp_status(flags)) {
    return numeric(flags, exec, mode, d, a, nullptr);
  }
  flags = without_fp_status(flags);
  if (int error = numeric(flags, Mask{0}, mode, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (exec && !status) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  uint32_t causes = 0;
  for (Mask active = exec; active; active &= active - 1) {
    const int lane = __builtin_ctzll(active);
    const uint64_t raw = uint64_t(a[1][lane]) << 32 | a[0][lane];
    causes |= fract_causes<64>(raw, flags, mode, Legacy);
  }
  const int error = numeric(flags, exec, mode, d, a, nullptr);
  if (!error && exec) {
    *status |= causes;
  }
  return error;
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
