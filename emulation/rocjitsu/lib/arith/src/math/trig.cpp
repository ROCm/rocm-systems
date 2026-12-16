// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 sine/cosine, modifiers, and exact/loose policy selection.
// Owns public entry points and their validation/dispatch policy.

#include "math/trig.h"
#include "common/sdwa_dispatch.h"
#include "common/validation.h"
#include "math/sfu_status.h"
#include "math/trig_exceptions.h"
#include "math/trig_model.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Scale a finite trig result by an exact power of two with RNE underflow.
// Input magnitude is at most one; no multiplication can overflow.
template <bool Rdna3, bool Cosine>
uint32_t output(uint32_t bits, uint32_t mode, bool preserve_nan) {
  uint32_t magnitude = bits & 0x7fffffff;
  if constexpr (Rdna3) {
    // Borrowed apply_omod_f32: flush before scaling, retaining the sign when
    // halving a normal result into the subnormal range.
    int scale = (mode >> 6) & 3;
    if (scale && magnitude < 0x7f800000) {
      if (magnitude < 0x800000) {
        bits = 0;
      } else if (scale == 3 && magnitude < 0x1000000) {
        bits &= 0x80000000;
      } else {
        bits += scale == 3 ? -0x800000U : scale * 0x800000U;
      }
    }
    magnitude = bits & 0x7fffffff;
  } else if (magnitude < 0x7f800000) {
    int scale = (mode >> 6) & 3;
    if (scale && magnitude < 0x800000) {
      bits = magnitude = 0;
    }
    if (scale == 3) {
      magnitude =
          magnitude < 0x1000000 ? (magnitude >> 1) + ((magnitude & 3) == 3) : magnitude - 0x800000;
    } else {
      for (int i = 0; i < scale; ++i) {
        magnitude = magnitude < 0x800000 ? magnitude * 2 : magnitude + 0x800000;
      }
    }
    bits = (bits & 0x80000000) | magnitude;
  }
  if ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) && (!preserve_nan || magnitude <= 0x7f800000)) {
    if ((bits >> 31) || magnitude > 0x7f800000) {
      return 0;
    }
    if (magnitude > 0x3f800000) {
      return 0x3f800000;
    }
  }
  if constexpr (!Rdna3) {
    if ((mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) && (bits & 0x7fffffff) < 0x800000) {
      // gfx1201 SIN div:2 preserves the sign of a newly underflowing result.
      // COS and values flushed before scaling retain their existing +0 policy.
      return !Cosine && (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) == RJ_INTERNAL_ARITH_ALU_OMOD_HALF
                 ? bits & 0x80000000U
                 : 0;
    }
  }
  return bits;
}

// Evaluate an unmodified wave in linear lane order. A whole-register alias
// is safe because each output depends only on the corresponding input.
template <bool Cosine>
void evaluate_wave([[maybe_unused]] uint64_t flags, uint32_t *d, const uint32_t *a, unsigned denorm,
                   bool quiet_snan) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    if constexpr (Cosine) {
      rocjitsu::arith::cos_exact_x86_64_v4(d, a, denorm, quiet_snan);
    } else {
      rocjitsu::arith::sin_exact_x86_64_v4(d, a, denorm, quiet_snan);
    }
    return;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    if constexpr (Cosine) {
      rocjitsu::arith::cos_exact_x86_64_v3(d, a, denorm, quiet_snan);
    } else {
      rocjitsu::arith::sin_exact_x86_64_v3(d, a, denorm, quiet_snan);
    }
    return;
  }
#endif
  for (int lane = 0; lane < 32; ++lane) {
    d[lane] = rocjitsu::arith::trig::evaluate(a[lane], Cosine, denorm, quiet_snan);
  }
}

// Evaluate FP32 sine/cosine for the selected lanes. Reject invalid controls before changing
// outputs.
template <bool Cosine, bool Rdna3>
int trig(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
         const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return trig<Cosine, Rdna3>(flags, exec_mask, uint32_t(mode), d, source, excp_flag_user);
        });
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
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
      return rocjitsu::arith::classify_sfu_wave<false,
                                                rocjitsu::arith::trig::input_causes<32, Cosine>>(
          flags, exec_mask, uint32_t(mode), d[0], a[0], excp_flag_user, [&](uint32_t *out) {
            return trig<Cosine, Rdna3>(numeric_flags, exec_mask, mode, &out, a, nullptr);
          });
    }
    flags = numeric_flags;
  }
  if constexpr (Rdna3) {
    if ((flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) ||
        (!Cosine && !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
      mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!rocjitsu::arith::is_exact(flags) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::trig_loose_x86_64_v4(Cosine,
                                          flags | (Rdna3 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE),
                                          exec_mask, uint32_t(mode), d[0], a[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (!rocjitsu::arith::is_exact(flags) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::trig_x86_64_v3(Cosine, flags | (Rdna3 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE),
                                    exec_mask, uint32_t(mode), d[0], a[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  // API flags request flushing; the captured model takes preservation bits.
  const unsigned denorm = 3 ^ (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS ? 1 : 0) ^
                          (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS ? 2 : 0);
  const bool quiet_snan = !Rdna3 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  if (exec_mask == UINT32_MAX && !mode) {
    evaluate_wave<Cosine>(flags, d[0], a[0], denorm, quiet_snan);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }

  uint32_t modified[32];
  const uint32_t *input = a[0];
  if (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A)) {
    const uint32_t keep = mode & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0x7fffffff : UINT32_MAX;
    const uint32_t flip = mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? 0x80000000 : 0;
    for (int lane = 0; lane < 32; ++lane) {
      modified[lane] = (input[lane] & keep) ^ flip;
    }
    input = modified;
  }
  uint32_t rounded[32];
  evaluate_wave<Cosine>(flags, rounded, input, denorm, quiet_snan);
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] =
          output<Rdna3, Cosine>(rounded[lane], mode, flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP32 sine/cosine for Wave64. Reject invalid controls before changing outputs.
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

// GFX10 SDWA uses the same turn mapping and output controls as E64. In
// particular, OMOD preserves a signaling NaN when MODE.IEEE is clear.
template <auto Native, auto Inherited, typename Mask>
int gfx10_trig(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a, uint32_t *status) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) <=
      RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return Inherited(flags, exec, mode, d, a, status);
  }
  if ((mode & RJ_INTERNAL_ARITH_ALU_SDWA) && (mode >> 32)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return Native(rocjitsu::arith::sdwa_fixed_round_flags(flags, mode), exec,
                mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA), d, a, status);
}

} // namespace

// Compute sine for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sin_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_sin_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_sin_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_sin_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_cos_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_cos_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_cos_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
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
int rj_internal_arith_v_cos_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return trig_wave64<true, false>(flags, exec_mask, mode, d, a, excp_flag_user);
}

int rj_internal_arith_v_sin_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_trig<rj_internal_arith_v_sin_f32_w32, rj_internal_arith_v_sin_f32_w32_gfx942>(
      flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_sin_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_trig<rj_internal_arith_v_sin_f32_w64, rj_internal_arith_v_sin_f32_w64_gfx942>(
      flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_cos_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_trig<rj_internal_arith_v_cos_f32_w32, rj_internal_arith_v_cos_f32_w32_gfx942>(
      flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_cos_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          uint32_t *status) {
  return gfx10_trig<rj_internal_arith_v_cos_f32_w64, rj_internal_arith_v_cos_f32_w64_gfx942>(
      flags, exec_mask, mode, d, a, status);
}
