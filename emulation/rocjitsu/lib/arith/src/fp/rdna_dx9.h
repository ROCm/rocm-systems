// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/alu.h"
#include "fp/mul_exceptions.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"

namespace rocjitsu::arith {

template <FpArch Arch, auto Numeric, typename Mask>
int dx9_mul(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d, const uint32_t *const *a,
            const uint32_t *const *b, uint32_t *status) {
  if (missing_fp_status(flags, exec, status)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  flags = resolve_compatibility(flags, status ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                              : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    if (mode & RJ_ARITH_ALU_SDWA) {
      return RJ_ARITH_ERROR_INVALID_FLAGS;
    }
    return execute_routed_wave(
        flags, exec, mode, a, status, [&](Mask lanes, const uint32_t *const *physical) {
          return dx9_mul<Arch, Numeric>(flags, lanes, uint32_t(mode), d, physical, b, status);
        });
  }
  if (mode & RJ_ARITH_ALU_SDWA) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t numeric_flags = without_fp_status(flags);
  if (!exec || !reports_fp_status(flags)) {
    return Numeric(numeric_flags, exec, mode, d, a, b, nullptr);
  }
  if (const int error = Numeric(numeric_flags, Mask{0}, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  uint32_t causes = 0;
  if (Arch == FpArch::Gfx12 ||
      ((flags & RJ_ARITH_FP_DX10_CLAMP_OFF) && !(mode & RJ_ARITH_ALU_OMOD_MASK))) {
    for (Mask active = exec; active; active &= active - 1) {
      const unsigned lane = __builtin_ctzll(active);
      causes |= mul_exceptions_f32<true>(a[0][lane], b[0][lane], flags, mode);
    }
  }
  const int error = Numeric(numeric_flags, exec, mode, d, a, b, nullptr);
  if (!error) {
    *status |= causes;
  }
  return error;
}

} // namespace rocjitsu::arith
