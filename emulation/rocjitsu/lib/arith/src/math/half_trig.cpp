// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 sine/cosine with guest input/output modifiers.
// Owns public entry points and their validation/dispatch policy.

#include "common/float_encoding.h"
#include "common/sdwa_dispatch.h"
#include "common/validation.h"
#include "math/sfu_status.h"
#include "math/trig.h"
#include "math/trig_exceptions.h"
#include "math/trig_model.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Apply output modifiers to an already rounded FP16 trig result. Active OMOD
// flushes tiny inputs before scaling and tiny outputs after RNE narrowing.
uint16_t output(uint16_t bits, uint32_t mode, bool preserve_nan) {
  uint32_t magnitude = bits & 0x7fff;
  unsigned scale = (mode >> 6) & 3;
  if (scale && magnitude < 0x7c00) {
    if (magnitude < 0x400) {
      bits = 0;
    } else {
      if (scale == 3) {
        magnitude =
            magnitude < 0x800 ? (magnitude >> 1) + ((magnitude & 3) == 3) : magnitude - 0x400;
      } else {
        magnitude += scale * 0x400;
      }
      // A newly tiny scaled result keeps its sign, unlike a tiny OMOD input.
      bits = uint16_t((bits & 0x8000) | (magnitude < 0x400 ? 0 : magnitude));
    }
  }
  if ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) && (!preserve_nan || (bits & 0x7fff) <= 0x7c00)) {
    if ((bits & 0x8000) || (bits & 0x7fff) > 0x7c00) {
      return 0;
    }
    if (bits > 0x3c00) {
      return 0x3c00;
    }
  }
  return bits;
}

// Evaluate FP16 sine/cosine for the selected lanes. Reject invalid controls before changing
// outputs.
template <bool Cosine, bool Rdna3>
int trig(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
         const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (mode >> 32) {
    // Strict status requires storage for the original nonempty EXEC, including
    // a DPP row or bank mask that suppresses every destination.
    if (exec_mask && rocjitsu::arith::reports_fp_status(flags) && !excp_flag_user) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return trig<Cosine, Rdna3>(flags, exec_mask, uint32_t(mode), d, source, excp_flag_user);
        });
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
                         RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D;
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_IEEE_MODE | (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (!excp_flag_user) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
    if (!(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
        (!Rdna3 || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                    !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)))) {
      return rocjitsu::arith::classify_sfu_wave<true,
                                                rocjitsu::arith::trig::input_causes<16, Cosine>>(
          flags, exec_mask, uint32_t(mode), d[0], a[0], excp_flag_user, [&](uint32_t *out) {
            return trig<Cosine, Rdna3>(numeric_flags, exec_mask, mode, &out, a, nullptr);
          });
    }
    flags = numeric_flags;
  }
  if constexpr (Rdna3) {
    if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
        (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
      mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::half_trig_x86_64_v4(Cosine,
                                         flags | (Rdna3 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE),
                                         exec_mask, uint32_t(mode), d[0], a[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::half_trig_x86_64_v3(Cosine,
                                         flags | (Rdna3 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE),
                                         exec_mask, uint32_t(mode), d[0], a[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  const int a_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  const int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  uint16_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    uint16_t half = uint16_t(a[0][lane] >> a_shift);
    if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      half &= 0x7fff;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      half ^= 0x8000;
    }
    if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && (half & 0x7fff) < 0x400) {
      half &= 0x8000;
    }

    // Evaluate the inherited FP32 model after explicit FP16 input flushing, then round to FP16
    // before output modifiers.
    uint32_t bits = rocjitsu::arith::trig::evaluate(
        rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(half)), Cosine, 3,
        !Rdna3 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
    uint16_t rounded = rocjitsu::arith::float_to_f16(rocjitsu::arith::as_float(bits));
    if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && (rounded & 0x7fff) < 0x400) {
      rounded &= 0x8000;
    }
    result[lane] = output(rounded, mode, flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = (d[0][lane] & ~(0xffffU << d_shift)) | (uint32_t(result[lane]) << d_shift);
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP16 sine/cosine for Wave64. Reject invalid controls before changing outputs.
template <bool Cosine, bool Rdna3>
int trig_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                const uint32_t *const *a, uint32_t *excp_flag_user) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = trig<Cosine, Rdna3>(flags, 0, mode, nullptr, nullptr, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags);
  if (report && !excp_flag_user) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }

  // Delay the global-register write until both halves have consumed their inputs.
  uint32_t exceptions = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = mode;
    if (mode & RJ_INTERNAL_ARITH_DPP16) {
      // Each half-wave uses only its own two DPP16 rows.
      uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
      half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                               (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
    }
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source = a[0] + half * 32;
    if (int error =
            trig<Cosine, Rdna3>(flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags,
                                &dest, &source, report ? &exceptions : nullptr)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

template <typename Call, typename Mask>
int gfx10_half_trig(Call call, uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                    const uint32_t *const *a, uint32_t *status) {
  const bool muted = (mode & RJ_INTERNAL_ARITH_ALU_SDWA) &&
                     (mode & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP));
  if (muted && exec && rocjitsu::arith::reports_fp_status(flags) && !status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t core_flags = (muted ? rocjitsu::arith::without_fp_status(flags) : flags) &
                              ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  return rocjitsu::arith::with_sdwa_half_finalization(flags, exec, mode, d, [&](uint64_t core) {
    return call(core_flags, exec, core, d, a, muted ? nullptr : status);
  });
}

// Resolve inherited half trig behavior without qualifying new target semantics.
int older_half_trig_flags(uint64_t &flags) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  return rocjitsu::arith::validate_semantics(flags);
}
} // namespace

// Compute sine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sin_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig<false, true>(flags, exec_mask, mode, d, a, trapsts);
}

// Compute sine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sin_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig_wave64<false, true>(flags, exec_mask, mode, d, a, trapsts);
}

// Compute sine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sin_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig<false, false>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// Compute sine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sin_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig_wave64<false, false>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// Compute cosine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cos_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig<true, true>(flags, exec_mask, mode, d, a, trapsts);
}

// Compute cosine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cos_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig_wave64<true, true>(flags, exec_mask, mode, d, a, trapsts);
}

// Compute cosine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cos_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig<true, false>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// Compute cosine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_cos_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig_wave64<true, false>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// Older half SIN reuses the inherited mapping and selected-half policy.
int rj_internal_arith_v_sin_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts) {
  if (int error = older_half_trig_flags(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_half_finalization(
      flags, exec_mask, mode, d, [&](uint64_t core_mode) {
        return trig<false, true>(flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Older half SIN reuses the inherited mapping and selected-half policy.
int rj_internal_arith_v_sin_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts) {
  if (int error = older_half_trig_flags(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_half_finalization(
      flags, exec_mask, mode, d, [&](uint64_t core_mode) {
        return trig_wave64<false, true>(flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Older half COS reuses the inherited mapping and selected-half policy.
int rj_internal_arith_v_cos_f16_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts) {
  if (int error = older_half_trig_flags(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_half_finalization(
      flags, exec_mask, mode, d, [&](uint64_t core_mode) {
        return trig<true, true>(flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Older half COS reuses the inherited mapping and selected-half policy.
int rj_internal_arith_v_cos_f16_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           uint32_t *trapsts) {
  if (int error = older_half_trig_flags(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_half_finalization(
      flags, exec_mask, mode, d, [&](uint64_t core_mode) {
        return trig_wave64<true, true>(flags, exec_mask, core_mode, d, a, trapsts);
      });
}

int rj_internal_arith_v_sin_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_half_trig(rj_internal_arith_v_sin_f16_w32, flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_sin_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_half_trig(rj_internal_arith_v_sin_f16_w64, flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_cos_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_half_trig(rj_internal_arith_v_cos_f16_w32, flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_cos_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_half_trig(rj_internal_arith_v_cos_f16_w64, flags, exec_mask, mode, d, a, status);
}
