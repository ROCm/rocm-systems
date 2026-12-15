// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Division operand rescaling and its per-lane scaling-condition output.
// Owns public entry points and their validation/dispatch policy.

#include "common/validation.h"
#include "fp/div_scale_impl.h"
#include "fp/float_output.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Rescale division operands and produce scaling conditions for the selected lanes. Reject
// invalid controls before changing outputs.
template <int Width, bool Rdna3 = false, bool Cdna = false>
int run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d, uint32_t *condition,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                         RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_OMOD_MASK |
                         RJ_INTERNAL_ARITH_ALU_CLAMP;

  // RDNA3 ignores OMOD with preserved output denormals or IEEE enabled.
  if constexpr (Rdna3) {
    if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
        (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
      mode &= ~RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
    }
  }

  // W7900 (gfx1100) captures match this model with active OMOD as well: the scaled value is
  // rounded first, then OMOD overflows per the guest rounding and flushes denormals to zero.
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
              (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if (!exec_mask) {
    *condition = 0;
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    *condition = rocjitsu::arith::div_scale_x86_64_v4<Width>(exec_mask, mode, d, a, b, c, !Rdna3,
                                                             flags, !Cdna);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    *condition = rocjitsu::arith::div_scale_x86_64_v3<Width>(exec_mask, mode, d, a, b, c, !Rdna3,
                                                             flags, !Cdna);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  using T = typename rocjitsu::arith::IeeeFormat<Width>::Bits;
  T result[32];
  uint32_t output_mask = 0;
  for (int lane = 0; lane < 32; ++lane) {
    T av = a[0][lane], bv = b[0][lane], cv = c[0][lane];
    if constexpr (Width == 64) {
      av |= T(a[1][lane]) << 32;
      bv |= T(b[1][lane]) << 32;
      cv |= T(c[1][lane]) << 32;
    }
    rocjitsu::arith::DivisionScaleResult<Width> scaled =
        rocjitsu::arith::division_scale<Width>(av, bv, cv, mode, !Rdna3, flags, !Cdna);
    result[lane] = scaled.value;
    output_mask |= uint32_t(scaled.post_scale) << lane;
  }
  for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[reg][lane] = uint32_t(result[lane] >> (Width == 64 ? 32 * reg : 0));
      }
    }
  }
  *condition = output_mask & exec_mask;
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Rescale division operands and produce scaling conditions for Wave64. Reject invalid controls
// before changing outputs.
template <int Width, bool Rdna3 = false, bool Cdna = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *const *d,
               uint64_t *condition, const uint32_t *const *a, const uint32_t *const *b,
               const uint32_t *const *c) {
  uint32_t half_condition = 0;
  if (int error = run<Width, Rdna3, Cdna>(flags, 0, mode, nullptr, &half_condition, nullptr,
                                          nullptr, nullptr)) {
    return error;
  }
  uint64_t result_condition = 0;
  if (exec_mask) {
    for (int half = 0; half < 2; ++half) {
      uint32_t *dest[Width / 32];
      const uint32_t *av[Width / 32], *bv[Width / 32], *cv[Width / 32];
      for (int reg = 0; reg < Width / 32; ++reg) {
        dest[reg] = d[reg] + half * 32;
        av[reg] = a[reg] + half * 32;
        bv[reg] = b[reg] + half * 32;
        cv[reg] = c[reg] + half * 32;
      }
      if (int error = run<Width, Rdna3, Cdna>(flags, uint32_t(exec_mask >> (half * 32)), mode, dest,
                                              &half_condition, av, bv, cv)) {
        return error;
      }
      result_condition |= uint64_t(half_condition) << (half * 32);
    }
  }
  // Commit after all operand reads and VGPR writes, including aliased storage.
  // The mask may start at an unaligned byte within aliased VGPR storage.
  // Erase the pointer alignment before the byte copy (also for UBSan).
  __builtin_memcpy(static_cast<void *>(condition), &result_condition, sizeof(result_condition));
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// CDNA keeps ordinary underflow and the quiet-NaN model, ignoring encoded OMOD and CLAMP.
// bit_exact_strict and bit_exact_strict_with_fp_status are not established for these architectures.
template <int Width, int Lanes, typename Mask>
int run_cdna(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d, Mask *condition,
             const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;

  constexpr uint64_t controls = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_OMOD_MASK |
                                RJ_INTERNAL_ARITH_ALU_CLAMP;
  constexpr uint64_t fp = RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                          RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                          RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  if (int error = validate(flags, mode & ~controls, fp)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  mode &= ~(RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP);
  flags &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  if constexpr (Lanes == 32) {
    return run<Width, false, true>(flags, exec_mask, uint32_t(mode), d, condition, a, b, c);
  } else {
    return run_wave64<Width, false, true>(flags, exec_mask, uint32_t(mode), d, condition, a, b, c);
  }
}
} // namespace

// Execute DIV_SCALE_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint32_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F64 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint32_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint64_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F64 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                uint64_t *condition, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F64 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f64_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint32_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, true>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F64 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f64_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint64_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, true>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint32_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, true>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Execute DIV_SCALE_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_div_scale_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          uint64_t *condition, const uint32_t *const *a,
                                          const uint32_t *const *b, const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, true>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Rescale CDNA operands and return active condition bits; preserve inactive VGPR lanes.
int rj_internal_arith_v_div_scale_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_cdna<32, 32>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Rescale CDNA operands and return active condition bits; preserve inactive VGPR lanes.
int rj_internal_arith_v_div_scale_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_cdna<32, 64>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Rescale CDNA operands and return active condition bits; preserve inactive VGPR lanes.
int rj_internal_arith_v_div_scale_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_cdna<64, 32>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

// Rescale CDNA operands and return active condition bits; preserve inactive VGPR lanes.
int rj_internal_arith_v_div_scale_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_cdna<64, 64>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

namespace {
// MI350X (gfx950) matches the RDNA3 non-gradual scale-down window, preserves signaling NaNs,
// gates OMOD on !MODE.IEEE && FLUSH_OUTPUT_DENORMALS, clamps numeric results to [0, 1] under
// CLAMP (with MODE.DX10_CLAMP selecting whether NaN becomes +0.0 or is preserved), and raises no
// architectural TRAPSTS across all captured guest MODE presets. Wave 4A directly captures active
// OMOD under MODE = 0x000 (RTNE); directed-rounding OMOD overflow and asymmetric FP_DENORM
// settings follow the shared Rdna3=true model.
template <int Width, int Lanes, typename Mask>
int run_gfx950(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d, Mask *condition,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;
  if (int error = validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (Lanes == 32) {
    return run<Width, true, false>(flags, exec_mask, uint32_t(mode), d, condition, a, b, c);
  } else {
    return run_wave64<Width, true, false>(flags, exec_mask, uint32_t(mode), d, condition, a, b, c);
  }
}
} // namespace

int rj_internal_arith_v_div_scale_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_gfx950<32, 32>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

int rj_internal_arith_v_div_scale_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_gfx950<32, 64>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

int rj_internal_arith_v_div_scale_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint32_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}

int rj_internal_arith_v_div_scale_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 uint64_t *condition, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return run_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, condition, a, b, c);
}
