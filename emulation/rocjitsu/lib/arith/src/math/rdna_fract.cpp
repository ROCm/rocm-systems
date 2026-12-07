// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/alu.h"
#include "fp/fract_status.h"
#include "math/fract.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_math.h"

namespace {
using rocjitsu::arith::FpArch;

template <unsigned Width, FpArch Arch, auto Numeric, typename Mask>
[[gnu::noinline]] int report_fract(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                                   const uint32_t *const *a, uint32_t *status) {
  using namespace rocjitsu::arith;
  const uint64_t numeric_flags = without_fp_status(flags);
  constexpr bool legacy = Arch == FpArch::PreGfx12;
  const bool muted =
      (mode & RJ_ARITH_ALU_CLAMP) ||
      (legacy && ((mode & RJ_ARITH_ALU_OMOD_MASK) || !(flags & RJ_ARITH_FP_DX10_CLAMP_OFF)));
  if (!exec || muted) {
    return Numeric(numeric_flags, exec, mode, d, a, nullptr);
  }
  if (const int error = Numeric(numeric_flags, Mask{0}, mode, nullptr, nullptr, nullptr)) {
    return error;
  }
  uint32_t causes = 0;
#if defined(RJ_ARITH_HAVE_X86_64_V3) || defined(RJ_ARITH_HAVE_X86_64_V4)
  using Kernel = decltype(&fract_f32_status_x86_64_v3);
  Kernel kernel = nullptr;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    kernel = Width == 16 ? fract_f16_status_x86_64_v4 : fract_f32_status_x86_64_v4;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (!kernel && cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    kernel = Width == 16 ? fract_f16_status_x86_64_v3 : fract_f32_status_x86_64_v3;
  }
#endif
  if (kernel) {
    // The older profile can filter OMOD numerically only when status is already muted.
    // gfx12 always quiets numeric NaNs. Status still tests the original encoding.
    const uint64_t fp = numeric_flags | (legacy ? 0 : RJ_ARITH_FP_IEEE_MODE);
    for (unsigned lane = 0; lane < sizeof(Mask) * 8; lane += 32) {
      if (uint32_t active = uint32_t(exec >> lane)) {
        causes |= kernel(fp, active, uint32_t(mode), d[0] + lane, a[0] + lane);
      }
    }
    *status |= causes;
    return RJ_ARITH_SUCCESS;
  }
#endif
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

template <unsigned Width, FpArch Arch, auto Numeric, bool Gfx10 = false, typename Mask>
int fract(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d, const uint32_t *const *a,
          uint32_t *status) {
  using namespace rocjitsu::arith;
  if constexpr (Gfx10) {
    if (mode & (RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_HIGH_D)) {
      return RJ_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  if (mode & RJ_ARITH_ALU_SDWA) {
    // SRC_SEL, ABS, NEG and DST_SEL belong to the decoded SDWA staging.
    // The arithmetic API receives the selected low source and returns a low result.
    if (!Gfx10 || mode >> 32) {
      return RJ_ARITH_ERROR_INVALID_FLAGS;
    }
    mode &= ~uint64_t(RJ_ARITH_ALU_SDWA);
  }
  if (mode >> 32) {
    return execute_routed_wave(flags, exec, mode, a, status,
                               [&](Mask writes, const uint32_t *const *source) {
                                 return fract<Width, Arch, Numeric, Gfx10>(
                                     flags, writes, uint32_t(mode), d, source, status);
                               });
  }
  flags = resolve_compatibility(flags, status ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                              : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (!reports_fp_status(flags)) {
    return Numeric(flags, exec, mode, d, a, nullptr);
  }
  return report_fract<Width, Arch, Numeric>(flags, exec, mode, d, a, status);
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

int rj_arith_v_fract_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<16, FpArch::PreGfx12, rj_arith_v_fract_f16_w32, true>(flags, exec_mask, mode, d, a,
                                                                     trapsts);
}

int rj_arith_v_fract_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<16, FpArch::PreGfx12, rj_arith_v_fract_f16_w64, true>(flags, exec_mask, mode, d, a,
                                                                     trapsts);
}

int rj_arith_v_fract_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<32, FpArch::PreGfx12, rj_arith_v_fract_f32_w32, true>(flags, exec_mask, mode, d, a,
                                                                     trapsts);
}

int rj_arith_v_fract_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   uint32_t *trapsts) {
  return fract<32, FpArch::PreGfx12, rj_arith_v_fract_f32_w64, true>(flags, exec_mask, mode, d, a,
                                                                     trapsts);
}
