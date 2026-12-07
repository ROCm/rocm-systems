// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/alu.h"
#include "fp/fract_status.h"
#include "rj_arith/detail/rj_arith_math.h"

namespace {
using rocjitsu::arith::FpArch;

template <unsigned Width, FpArch Arch, auto Numeric, typename Mask>
int fract(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d, const uint32_t *const *a,
          uint32_t *status) {
  using namespace rocjitsu::arith;
  if (mode >> 32 || (mode & RJ_ARITH_ALU_SDWA)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  flags = resolve_compatibility(flags, status ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                              : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  const uint64_t numeric_flags = without_fp_status(flags);
  if (!exec || !reports_fp_status(flags)) {
    return Numeric(numeric_flags, exec, mode, d, a, nullptr);
  }
  if (const int error = Numeric(numeric_flags, Mask{0}, mode, nullptr, nullptr, nullptr)) {
    return error;
  }
  uint32_t causes = 0;
  for (Mask active = exec; active; active &= active - 1) {
    uint32_t value = a[0][__builtin_ctzll(active)];
    if constexpr (Width == 16) {
      value = uint16_t(value >> ((mode & RJ_ARITH_ALU_HIGH_A) ? 16 : 0));
    }
    causes |= fract_causes<Width>(value, flags, mode, Arch == FpArch::PreGfx12);
  }
  const int error = Numeric(numeric_flags, exec, mode, d, a, nullptr);
  if (!error) {
    *status |= causes;
  }
  return error;
}
} // namespace

int rj_arith_v_fract_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<16, FpArch::PreGfx12, rj_arith_v_fract_f16_w32>(flags, exec_mask, mode, d, a,
                                                               trapsts);
}

int rj_arith_v_fract_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return fract<16, FpArch::Gfx12, rj_arith_v_fract_f16_w32_gfx12>(flags, exec_mask, mode, d, a,
                                                                  excp_flag_user);
}

int rj_arith_v_fract_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<16, FpArch::PreGfx12, rj_arith_v_fract_f16_w64>(flags, exec_mask, mode, d, a,
                                                               trapsts);
}

int rj_arith_v_fract_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return fract<16, FpArch::Gfx12, rj_arith_v_fract_f16_w64_gfx12>(flags, exec_mask, mode, d, a,
                                                                  excp_flag_user);
}

int rj_arith_v_fract_f32_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<32, FpArch::PreGfx12, rj_arith_v_fract_f32_w32>(flags, exec_mask, mode, d, a,
                                                               trapsts);
}

int rj_arith_v_fract_f32_w32_gfx1201(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return fract<32, FpArch::Gfx12, rj_arith_v_fract_f32_w32_gfx12>(flags, exec_mask, mode, d, a,
                                                                  excp_flag_user);
}

int rj_arith_v_fract_f32_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<32, FpArch::PreGfx12, rj_arith_v_fract_f32_w64>(flags, exec_mask, mode, d, a,
                                                               trapsts);
}

int rj_arith_v_fract_f32_w64_gfx1201(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *excp_flag_user) {
  return fract<32, FpArch::Gfx12, rj_arith_v_fract_f32_w64_gfx12>(flags, exec_mask, mode, d, a,
                                                                  excp_flag_user);
}
