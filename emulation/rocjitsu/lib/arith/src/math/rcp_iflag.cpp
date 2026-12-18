// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Reciprocal-with-flags entry points and optional guest FP exception reporting.
// Owns public entry points and their validation/dispatch policy.

// Reciprocal stages follow rocjitsu's transcendental and fp_mode helpers.
// RDNA zero and subnormal inputs can raise INT_DIV0. Suppression depends on the encoded
// modifiers and guest architecture. A suppressed cause preserves existing sticky bits.

#include "math/rcp_iflag.h"
#include "common/alu.h"
#include "common/sdwa_dispatch.h"
#include "common/validation.h"
#include "math/unary.h"
#include "math/unary_exact.h"
#include "math/x86_64/rcp_exact.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
using rocjitsu::arith::FpArch;

// Compute reciprocal and optional guest causes for the selected lanes. Reject invalid controls
// before changing outputs.
template <FpArch Arch, bool Cdna = false, bool Gfx950 = false>
int rcp_iflag(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d, const uint32_t *a,
              uint32_t *excp_flag_user) {
  if ((!Cdna || Gfx950) && exec_mask && !excp_flag_user &&
      rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((mode >> 32) && (!(mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)) ||
                       !rocjitsu::arith::valid_dpp(mode))) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (int error = rocjitsu::arith::validate(
          flags, uint32_t(mode) & ~known,
          RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_IEEE_MODE |
              ((Arch == FpArch::PreGfx12) ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const uint32_t *source = a;
  uint32_t permuted[32];
  if (mode & RJ_INTERNAL_ARITH_DPP8) {
    rocjitsu::arith::dpp8_source(flags, exec_mask, mode, permuted, source);
    source = permuted;
  } else if (mode & RJ_INTERNAL_ARITH_DPP16) {
    exec_mask = rocjitsu::arith::dpp16_source(flags, exec_mask, mode, permuted, source);
    source = permuted;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags);
  const uint32_t prior_exceptions = report ? *excp_flag_user : 0;
  uint32_t generated = 0;
  const bool status_enabled =
      (Cdna && !Gfx950) ||
      (!(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
       (Arch == FpArch::Gfx12 || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                                  !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK))));
  if (report && status_enabled) {
    const uint32_t input_mask = (Cdna && !Gfx950) ? 0x7fffffffU : 0x7f800000U;
    for (uint32_t active = exec_mask; active; active &= active - 1) {
      if (!(source[__builtin_ctz(active)] & input_mask)) {
        generated = RJ_INTERNAL_ARITH_EXCEPTION_INT_DIV0;
        break;
      }
    }
  }
  if constexpr (Arch == FpArch::PreGfx12) {
    // Legacy CDNA also gates OMOD on output-denormal flushing; MI350X VOP3 V_RCP_IFLAG_F32
    // matches RDNA3 and V_RCP_F32, gating OMOD only on IEEE=0.
    if ((flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) ||
        ((Cdna && !Gfx950) && !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
      mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
    }
  }
  if (rocjitsu::arith::is_exact(flags)) {
#if defined(RJ_ARITH_HAVE_X86_64_V3) || defined(RJ_ARITH_HAVE_X86_64_V4)
    // gfx942/gfx12 always quiet NaNs; gfx11 and gfx950 quiet only with IEEE set. OMOD is already
    // applied. Reuse the same integer reciprocal model without reapplying that gating.
    const bool quiet_snan =
        Arch == FpArch::Gfx12 || (Cdna && !Gfx950) || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::rcp_exact_x86_64_v4(flags, exec_mask, uint32_t(mode), d, source, quiet_snan);
      if (rocjitsu::arith::reports_fp_status(flags)) {
        *excp_flag_user = prior_exceptions | generated;
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      rocjitsu::arith::rcp_exact_x86_64_v3(flags, exec_mask, uint32_t(mode), d, source, quiet_snan);
      if (rocjitsu::arith::reports_fp_status(flags)) {
        *excp_flag_user = prior_exceptions | generated;
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
    uint32_t result[32];
    for (int lane = 0; lane < 32; ++lane) {
      result[lane] = rocjitsu::arith::unary_exact_value<rocjitsu::arith::Unary::Rcp>(
          flags, uint32_t(mode), source[lane], (Arch == FpArch::PreGfx12) && (!Cdna || Gfx950));
    }
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[lane] = result[lane];
      }
    }
    if (rocjitsu::arith::reports_fp_status(flags)) {
      *excp_flag_user = prior_exceptions | generated;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::unary_loose_x86_64_v4<rocjitsu::arith::Unary::Rcp>(flags, exec_mask, mode, d,
                                                                        source);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::rcp_iflag_x86_64_v3(flags, exec_mask, mode, d, source);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  unsigned omod = (mode >> 6) & 3;
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t raw = source[lane];
    bool tiny = !(raw & 0x7f800000);
    if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      raw &= 0x7fffffff;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      raw ^= 0x80000000;
    }
    if (tiny) {
      raw &= 0x80000000;
    }
    float value = 1.f / rocjitsu::arith::as_float(raw);
    uint32_t bits = rocjitsu::arith::as_bits(value);
    if (!(bits & 0x7f800000)) {
      bits &= 0x80000000;
    }
    value = rocjitsu::arith::as_float(bits);
    if (omod) {
      if (value == 0) {
        value = 0;
      }
      value *= omod == 1 ? 2 : omod == 2 ? 4 : 0.5f;
    }
    if ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
        !((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
          (rocjitsu::arith::as_bits(value) & 0x7fffffff) > 0x7f800000)) {
      value = !(value > 0) ? 0 : value > 1 ? 1 : value;
    }
    bits = rocjitsu::arith::as_bits(value);
    if (!(bits & 0x7f800000)) {
      bits &= 0x80000000;
    }
    result[lane] = bits;
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Compute reciprocal and optional guest causes for Wave64. Reject invalid controls before
// changing outputs.
template <FpArch Arch, bool Cdna = false, bool Gfx950 = false>
int rcp_iflag_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
                     const uint32_t *a, uint32_t *excp_flag_user) {
  if ((!Cdna || Gfx950) && exec_mask && !excp_flag_user &&
      rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = rcp_iflag<Arch, Cdna, Gfx950>(flags, 0, mode, nullptr, nullptr, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if constexpr (Arch == FpArch::PreGfx12) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
      excp_flag_user = nullptr;
    }
  }

  // Preserve the register's pre-instruction value even when it aliases D.
  uint32_t exceptions = rocjitsu::arith::reports_fp_status(flags) ? *excp_flag_user : 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = mode;
    if (mode & RJ_INTERNAL_ARITH_DPP16) {
      // Each half-wave uses only its own two DPP16 rows.
      uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
      half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                               (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
    }
    uint32_t *dest = d + half * 32;
    const uint32_t *source = a + half * 32;
    if (int error = rcp_iflag<Arch, Cdna, Gfx950>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, dest, source,
            rocjitsu::arith::reports_fp_status(flags) ? &exceptions : nullptr)) {
      return error;
    }
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    *excp_flag_user = exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Preserve the legacy CDNA model without claiming empirical validation on CDNA hardware. Strict
// modes fail before accessing operands or status; accumulates causes.
template <bool Gfx1250, typename Mask>
int cdna_rcp_iflag(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *d, const uint32_t *a,
                   uint32_t *state) {
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  constexpr auto arch = Gfx1250 ? FpArch::Gfx12 : FpArch::PreGfx12;
  if constexpr (sizeof(Mask) == sizeof(uint64_t)) {
    return rcp_iflag_wave64<arch, true>(flags, exec_mask, mode, d, a, state);
  } else {
    return rcp_iflag<arch, true>(flags, exec_mask, mode, d, a, state);
  }
}

template <bool AllowOmod4 = false, typename Mask>
int gfx950_rcp_iflag(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *d, const uint32_t *a,
                     uint32_t *state) {
  const uint64_t core_flags =
      mode & RJ_INTERNAL_ARITH_ALU_SDWA ? flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK : flags;
  const uint64_t semantics = core_flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  uint64_t resolved = core_flags;
  if (int error = rocjitsu::arith::validate_semantics(resolved)) {
    return error;
  }
  const bool sdwa = (mode & RJ_INTERNAL_ARITH_ALU_SDWA) != 0;
  const uint64_t omod = mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  const bool omod_captured =
      !sdwa && (omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 || omod == RJ_INTERNAL_ARITH_ALU_OMOD_HALF ||
                (AllowOmod4 && omod == RJ_INTERNAL_ARITH_ALU_OMOD_4));
  const bool active_omod = omod && !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) &&
                           (!sdwa || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS));
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, mode, d, [&](uint64_t core_mode) {
        const uint64_t check_flags = (core_flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) |
                                     RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
          if (int error = rcp_iflag<FpArch::PreGfx12, true, true>(check_flags, 0, core_mode,
                                                                  nullptr, nullptr, nullptr)) {
            return error;
          }
          return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
        }
        uint64_t call_flags = resolved;
        if (!omod_captured && active_omod) {
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
            if (int error = rcp_iflag<FpArch::PreGfx12, true, true>(check_flags, 0, core_mode,
                                                                    nullptr, nullptr, nullptr)) {
              return error;
            }
            return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
          }
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
            call_flags = (core_flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) |
                         RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
          }
        }
        if constexpr (sizeof(Mask) == sizeof(uint64_t)) {
          return rcp_iflag_wave64<FpArch::PreGfx12, true, true>(call_flags, exec_mask, core_mode, d,
                                                                a, state);
        } else {
          return rcp_iflag<FpArch::PreGfx12, true, true>(call_flags, exec_mask, core_mode, d, a,
                                                         state);
        }
      });
}
} // namespace

// Compute the reciprocal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_rcp_iflag_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *d, const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rcp_iflag<FpArch::PreGfx12>(flags, exec_mask, mode, d, a, trapsts);
}

// Compute the reciprocal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_rcp_iflag_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *d, const uint32_t *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rcp_iflag_wave64<FpArch::PreGfx12>(flags, exec_mask, mode, d, a, trapsts);
}

// Compute the reciprocal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *d, const uint32_t *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rcp_iflag<FpArch::Gfx12>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// Compute the reciprocal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_rcp_iflag_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *d, const uint32_t *a,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rcp_iflag_wave64<FpArch::Gfx12>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// The GFX10 SDWA bridge passes encoded OMOD and CLAMP along with the fixed-rounding core.
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *d, const uint32_t *a, uint32_t *trapsts) {
  // Only Loose keeps the inherited legacy CDNA model; BestEffort prefers the exact RDNA result.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    const uint64_t core_flags =
        mode & RJ_INTERNAL_ARITH_ALU_SDWA ? flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK : flags;
    return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
        flags, exec_mask, mode, d, [&](uint64_t core_mode) {
          return cdna_rcp_iflag<false>(core_flags, exec_mask, core_mode, d, a, trapsts);
        });
  }
  if ((mode & RJ_INTERNAL_ARITH_ALU_SDWA) && (mode >> 32)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return rj_internal_arith_v_rcp_iflag_f32_w32(
      rocjitsu::arith::sdwa_fixed_round_flags(flags, mode), exec_mask,
      mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA), d, a, trapsts);
}

int rj_internal_arith_v_rcp_iflag_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *d, const uint32_t *a, uint32_t *trapsts) {
  // Only Loose keeps the inherited legacy CDNA model; BestEffort prefers the exact RDNA result.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    const uint64_t core_flags =
        mode & RJ_INTERNAL_ARITH_ALU_SDWA ? flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK : flags;
    return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
        flags, exec_mask, mode, d, [&](uint64_t core_mode) {
          return cdna_rcp_iflag<false>(core_flags, exec_mask, core_mode, d, a, trapsts);
        });
  }
  if ((mode & RJ_INTERNAL_ARITH_ALU_SDWA) && (mode >> 32)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return rj_internal_arith_v_rcp_iflag_f32_w64(
      rocjitsu::arith::sdwa_fixed_round_flags(flags, mode), exec_mask,
      mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA), d, a, trapsts);
}

// MI300X (gfx942) calibrated reciprocal-with-flags entry points; Loose retains the inherited CDNA
// output-denormal OMOD gate shared by older CDNA1/CDNA2 profiles.
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *d, const uint32_t *a, uint32_t *state) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    const uint64_t core_flags =
        mode & RJ_INTERNAL_ARITH_ALU_SDWA ? flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK : flags;
    return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
        flags, exec_mask, mode, d, [&](uint64_t core_mode) {
          return cdna_rcp_iflag<false>(core_flags, exec_mask, core_mode, d, a, state);
        });
  }
  return gfx950_rcp_iflag<true>(flags, exec_mask, mode, d, a, state);
}

int rj_internal_arith_v_rcp_iflag_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *d, const uint32_t *a, uint32_t *state) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    const uint64_t core_flags =
        mode & RJ_INTERNAL_ARITH_ALU_SDWA ? flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK : flags;
    return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
        flags, exec_mask, mode, d, [&](uint64_t core_mode) {
          return cdna_rcp_iflag<false>(core_flags, exec_mask, core_mode, d, a, state);
        });
  }
  return gfx950_rcp_iflag<true>(flags, exec_mask, mode, d, a, state);
}

// Evaluate the inherited CDNA reciprocal and signed-zero status policy for active lanes.
int rj_internal_arith_v_rcp_iflag_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *d, const uint32_t *a, uint32_t *state) {
  return cdna_rcp_iflag<true>(flags, exec_mask, mode, d, a, state);
}

int rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *d, const uint32_t *a, uint32_t *state) {
  return gfx950_rcp_iflag(flags, exec_mask, mode, d, a, state);
}

int rj_internal_arith_v_rcp_iflag_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *d, const uint32_t *a, uint32_t *state) {
  return gfx950_rcp_iflag(flags, exec_mask, mode, d, a, state);
}
