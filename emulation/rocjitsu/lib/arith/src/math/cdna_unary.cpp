// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 math reuses the models already used by CDNA and older Radeon handlers. Their validation on
// RDNA hardware does not establish empirical bit-exactness on these architectures.

#include "common/sdwa_dispatch.h"
#include "common/validation.h"
#include "math/cdna_sfu.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_math.h"

#include <stdint.h>

namespace {
// Forward the inherited model without advertising new hardware-validated semantics.
// Reject strict requests before any destination or FP-status access.
template <typename Call, typename Mask>
int inherited_math(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                   uint32_t *d, const uint32_t *a, uint32_t *state) {
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return call(flags, exec_mask, instruction_flags, d, a, state);
}

// Native SDWA arithmetic uses nearest rounding; output follows its separate inherited policy.
// The underlying call owns qualification and status before output scaling and clamp.
template <rocjitsu::arith::SdwaOutput Output, typename Call, typename Mask>
int sdwa_math(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *d,
              const uint32_t *a, uint32_t *state) {
  const uint64_t core_flags = instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA
                                  ? flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK
                                  : flags;
  return rocjitsu::arith::with_sdwa_output<Output>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return inherited_math(call, core_flags, exec_mask, core_mode, d, a, state);
      });
}

// Forward MI300X/MI350X-calibrated FP32 SFU entry points. Uncaptured active OMOD encodings reject
// mode 2 and fall back in mode 1; mode 3 remains gated until SFU TRAPSTS causes are wired.
template <bool RegisterOmod4Captured, bool SdwaPreservedSubnormOmodCaptured, bool DenormGatesOmod,
          bool RejectExplicitStatus, typename Call, typename Mask>
int gfx950_math(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *d,
                const uint32_t *a, uint32_t *trapsts) {
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  const uint64_t omod = instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  const bool sdwa = (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) != 0;
  const bool omod_captured =
      sdwa ? (omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 ||
              (SdwaPreservedSubnormOmodCaptured &&
               !(flags & (RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))))
           : (omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 || omod == RJ_INTERNAL_ARITH_ALU_OMOD_HALF ||
              (RegisterOmod4Captured && omod == RJ_INTERNAL_ARITH_ALU_OMOD_4));
  const bool active_omod =
      omod && !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) &&
      (!DenormGatesOmod || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS));
  const uint64_t core_flags = sdwa ? (flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK) : flags;
  auto invoke_core = [&](uint64_t core_mode) {
    if constexpr (RejectExplicitStatus) {
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
        const uint64_t check_flags = (core_flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) |
                                     RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
        if (int error = call(check_flags, 0, core_mode, nullptr, nullptr, nullptr)) {
          return error;
        }
        return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
      }
    }
    if (!omod_captured && active_omod) {
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
        if (int error = call(core_flags, 0, core_mode, nullptr, nullptr, nullptr)) {
          return error;
        }
        return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
      }
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
        return call((core_flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) |
                        RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                    exec_mask, core_mode, d, a, trapsts);
      }
    }
    return call(core_flags, exec_mask, core_mode, d, a, trapsts);
  };
  if constexpr (DenormGatesOmod) {
    if (sdwa) {
      if (instruction_flags >> 32) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      // MI350X V_SIN_F32 SDWA preserves sNaNs at IEEE=0 and gates OMOD on FLUSH_OUTPUT_DENORMALS,
      // matching the VOP3 core directly rather than SdwaOutput::F32Mode NaN quieting.
      return invoke_core(instruction_flags & ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA));
    }
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Nearest>(
      flags, exec_mask, instruction_flags, d, invoke_core);
}
} // namespace

// MI300X (gfx942) calibrated FP32 SFU entry points.
int rj_internal_arith_v_rcp_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rcp_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

// Evaluate the inherited rcp model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_rcp_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w32_gfx12>,
                        flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_rsq_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

// Evaluate the inherited rsq model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_rsq_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w32_gfx12>,
                        flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_sqrt_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, true>(rj_internal_arith_v_sqrt_f32_w32, flags, exec_mask,
                                               instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, true>(rj_internal_arith_v_sqrt_f32_w64, flags, exec_mask,
                                               instruction_flags, d, a, trapsts);
}

// Evaluate the inherited sqrt model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_sqrt_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rj_internal_arith_v_sqrt_f32_w32_gfx12, flags, exec_mask, instruction_flags,
                        d, a, excp_flag_user);
}

int rj_internal_arith_v_exp_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

// Evaluate the inherited exp model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_exp_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w32_gfx12>,
                        flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_log_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

// Evaluate the inherited log model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_log_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w32_gfx12>,
                        flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_sin_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, true, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sin_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, true, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

// Evaluate the inherited sin model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_sin_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w32_gfx12>,
                        flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_cos_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cos_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

// Evaluate the inherited cos model for the selected lanes, preserving inactive outputs.
int rj_internal_arith_v_cos_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *excp_flag_user) {
  return inherited_math(rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w32_gfx12>,
                        flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

// Older CDNA1/CDNA2 FP32 SFU and legacy encodings retain the inherited CDNA models.
int rj_internal_arith_v_rcp_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rcp_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rj_internal_arith_v_sqrt_f32_w32, flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rj_internal_arith_v_sqrt_f32_w64, flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sin_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Mode>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sin_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Mode>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cos_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cos_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_legacy_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_legacy_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_legacy_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_legacy_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return sdwa_math<rocjitsu::arith::SdwaOutput::F32Nearest>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

namespace {

template <int Lanes, bool RejectRowShareStrict = false, typename Mask>
int cdna_legacy_sfu_f32(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *d,
                        const uint32_t *a, uint32_t *trapsts) {
  using namespace rocjitsu::arith;
  const bool dx10_clamp_off = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) != 0;
  if (int error = validate_semantics(flags)) {
    return error;
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
                         RJ_INTERNAL_ARITH_ALU_SDWA;
  const uint64_t allowed_fp = RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                              RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                              RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP16_OVFL;
  const bool report = reports_fp_status(flags);
  if (mode >> 32) {
    if ((mode & RJ_INTERNAL_ARITH_ALU_SDWA) ||
        !(mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (int error = validate(without_fp_status(flags), uint32_t(mode) & ~known, allowed_fp)) {
      return error;
    }
    if (!valid_dpp(mode)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (report) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    if constexpr (RejectRowShareStrict) {
      const unsigned ctrl =
          unsigned((mode & RJ_INTERNAL_ARITH_DPP_CTRL_MASK) >> RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT);
      if ((mode & RJ_INTERNAL_ARITH_DPP16) && ctrl >= 0x150U && ctrl <= 0x15fU &&
          (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
              RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
        return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
      }
    }
    if (!exec_mask) {
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
    if constexpr (Lanes == 32) {
      return execute_dpp(without_fp_status(flags), exec_mask, mode, a,
                         [&](uint32_t m, const uint32_t *src) {
                           return cdna_legacy_sfu_f32<32>(without_fp_status(flags), m,
                                                          uint32_t(mode), d, src, nullptr);
                         });
    } else {
      uint32_t out[64];
      for (int half = 0; half < 2; ++half) {
        const uint32_t *ah = a + 32 * half;
        uint32_t *dh = out + 32 * half;
        if (exec_mask >> (32 * half)) {
          for (int l = 0; l < 32; ++l) {
            dh[l] = d[32 * half + l];
          }
        }
        if (int err = cdna_legacy_sfu_f32<32>(
                without_fp_status(flags), uint32_t(exec_mask >> (32 * half)),
                dpp_half_wave_instruction_flags(mode, half), dh, ah, nullptr)) {
          return err;
        }
      }
      for (int l = 0; l < 64; ++l) {
        if ((exec_mask >> l) & 1U) {
          d[l] = out[l];
        }
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  if (int error = validate(without_fp_status(flags), mode & ~uint64_t(known), allowed_fp)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool ieee = (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) != 0;
  const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
  const bool omod_active = !ieee && ((mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) != 0);
  uint32_t staged[Lanes];
  uint32_t exceptions = 0;
  for (int lane = 0; lane < Lanes; ++lane) {
    if (!((exec_mask >> lane) & 1U)) {
      continue;
    }
    uint32_t x = a[lane];
    if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      x &= 0x7fffffffU;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      x ^= 0x80000000U;
    }
    const uint32_t mag = x & 0x7fffffffU;
    const bool is_nan = mag > 0x7f800000U;
    const bool is_snan = is_nan && !(x & 0x00400000U);
    if (report && dx10_clamp_off && !clamp && !omod_active && is_snan) {
      exceptions |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
    if (is_nan) {
      staged[lane] = (clamp && !dx10_clamp_off) ? 0U : (ieee ? (x | 0x00400000U) : x);
    } else {
      staged[lane] = (clamp || omod_active) ? 0U : (x & 0x80000000U);
    }
  }
  for (int lane = 0; lane < Lanes; ++lane) {
    if ((exec_mask >> lane) & 1U) {
      d[lane] = staged[lane];
    }
  }
  if (exceptions) {
    *trapsts |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

} // namespace

// CDNA3 (gfx942) and CDNA4 (gfx950) retired the graphics legacy exp/log SFU polynomial:
// finite and +-Inf inputs return signed zero while NaN and TRAPSTS follow IEEE/DX10_CLAMP.
int rj_internal_arith_v_exp_legacy_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<32>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_legacy_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<64>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_legacy_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<32>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_legacy_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<64>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_legacy_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<32, true>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_legacy_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<64, true>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_legacy_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<32, true>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_legacy_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, uint32_t *trapsts) {
  return cdna_legacy_sfu_f32<64, true>(flags, exec_mask, instruction_flags, d, a, trapsts);
}

// MI350X (gfx950) calibrated FP32 SFU entry points.
int rj_internal_arith_v_rcp_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, true, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rcp_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, true, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rcp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, true, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, true, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_rsq_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, false, true>(rj_internal_arith_v_sqrt_f32_w32, flags, exec_mask,
                                                instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, false, true>(rj_internal_arith_v_sqrt_f32_w64, flags, exec_mask,
                                                instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<true, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_exp_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_log_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sin_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, true, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sin_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, true, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_sin_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cos_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w32>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_cos_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, uint32_t *trapsts) {
  return gfx950_math<false, false, false, false>(
      rocjitsu::arith::cdna_numeric_sfu<rj_internal_arith_v_cos_f32_w64>, flags, exec_mask,
      instruction_flags, d, a, trapsts);
}
