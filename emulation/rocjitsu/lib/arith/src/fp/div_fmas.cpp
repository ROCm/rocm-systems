// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Division FMA with conditional scaling and guest rounding/status handling.
// Owns public entry points and their validation/dispatch policy.

#include "fp/div_fmas.h"
#include "common/validation.h"
#include "fp/div_fmas_impl.h"
#include "fp/float_output.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

// Evaluate all source lanes before masked stores, including overlapping VGPRs.
template <int Width>
[[gnu::noinline]] void scalar(uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
                              const uint32_t *const *a, const uint32_t *const *b,
                              const uint32_t *const *c, uint32_t condition, uint32_t *exceptions,
                              bool flush_output, unsigned rounding, bool dx10_clamp_off,
                              bool quiet_nan, bool gradual_before_omod) {
  using T = typename rocjitsu::arith::IeeeFormat<Width>::Bits;
  T result[32];
  for (int lane = 0; lane < 32; ++lane) {
    T av = a[0][lane], bv = b[0][lane], cv = c[0][lane];
    if constexpr (Width == 64) {
      av |= T(a[1][lane]) << 32;
      bv |= T(b[1][lane]) << 32;
      cv |= T(c[1][lane]) << 32;
    }
    result[lane] = rocjitsu::arith::division_fmas<Width>(
        av, bv, cv, (condition >> lane) & 1, mode, ((exec_mask >> lane) & 1) ? exceptions : nullptr,
        rounding, dx10_clamp_off, quiet_nan, flush_output, gradual_before_omod);
  }
  if (flush_output) {
    for (auto &value : result) {
      if (!(value & rocjitsu::arith::IeeeFormat<Width>::infinity)) {
        value &= rocjitsu::arith::IeeeFormat<Width>::sign;
      }
    }
  }
  for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[reg][lane] = uint32_t(result[lane] >> (Width == 64 ? 32 * reg : 0));
      }
    }
  }
}

// Evaluate Loose FMA before an optional power-of-two scale. Input denormals are preserved.
// Conditional scaling stages all sources before writes; native intermediate rounding is allowed.
template <int Width, bool Rdna3>
[[gnu::noinline]] int native_scaled(uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t condition) {
  constexpr auto fma = Width == 32
                           ? (Rdna3 ? rj_arith_v_fma_f32_w32 : rj_arith_v_fma_f32_w32_gfx12)
                           : (Rdna3 ? rj_arith_v_fma_f64_w32 : rj_arith_v_fma_f64_w32_gfx12);
  constexpr auto ldexp = Width == 32
                             ? (Rdna3 ? rj_arith_v_ldexp_f32_w32 : rj_arith_v_ldexp_f32_w32_gfx12)
                             : (Rdna3 ? rj_arith_v_ldexp_f64_w32 : rj_arith_v_ldexp_f64_w32_gfx12);
  uint32_t result[Width / 32][32], exponents[32];
  uint32_t *output[Width / 32];
  const uint32_t *input[Width / 32];
  for (int reg = 0; reg < Width / 32; ++reg) {
    output[reg] = result[reg];
    input[reg] = result[reg];
  }
  constexpr uint32_t output_modifiers = RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP;
  // Fill the temporary for every lane: the SIMD scaling step reads complete vectors.
  const int error = fma(flags & ~RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS, ~0U, mode & ~output_modifiers,
                        output, a, b, c, nullptr);
  if (error) {
    return error;
  }
  for (int lane = 0; lane < 32; ++lane) {
    const unsigned exponent = Width == 32 ? (c[0][lane] >> 23) & 255 : (c[1][lane] >> 20) & 2047;
    const int adjustment = exponent > (Width == 32 ? 127U : 1023U) ? 1 : -1;
    exponents[lane] = (condition >> lane) & 1 ? uint32_t(adjustment * (Width == 32 ? 64 : 128)) : 0;
  }
  const uint32_t *exponent = exponents;
  return ldexp(flags, exec_mask, mode & output_modifiers, d, input, &exponent, nullptr);
}

// Evaluate division FMA with conditional scaling for the selected lanes. Reject invalid
// controls before changing outputs.
template <int Width, bool Rdna3, bool Cdna = false>
int run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
        uint32_t condition, uint32_t *fp_status, bool preserve_compatibility = false) {
  if constexpr (!Cdna) {
    if (rocjitsu::arith::reports_fp_status(flags) &&
        ((mode & RJ_ARITH_ALU_CLAMP) ||
         (Rdna3 && (!(flags & RJ_ARITH_FP_DX10_CLAMP_OFF) || (mode & RJ_ARITH_ALU_OMOD_MASK))))) {
      flags = rocjitsu::arith::without_fp_status(flags);
    }
  }
  // RDNA3 output scaling is disabled with IEEE or preserved output denormals.
  if constexpr (Rdna3) {
    if (!(flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) || (flags & RJ_ARITH_FP_IEEE_MODE)) {
      mode &= ~RJ_ARITH_ALU_OMOD_MASK;
    }
  }
  constexpr uint64_t fp_flags = RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_ARITH_FP_IEEE_MODE |
                                RJ_ARITH_FP_ROUND_MASK | (Rdna3 ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (Cdna && rocjitsu::arith::reports_fp_status(flags) &&
      (Rdna3 || (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) || (flags & RJ_ARITH_FP_ROUND_MASK) ||
       !rocjitsu::arith::is_exact(flags))) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  // The upstream integer model supplies exact results on both GPUs, including RDNA3 active OMOD:
  // W7900 captures round at normal precision, then scale, overflowing per the guest rounding.
  constexpr uint32_t instruction_controls =
      RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_ABS_C | RJ_ARITH_ALU_NEG_A |
      RJ_ARITH_ALU_NEG_B | RJ_ARITH_ALU_NEG_C | RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP;
  if (int error = rocjitsu::arith::validate(flags, mode & ~instruction_controls, fp_flags)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  bool report = rocjitsu::arith::reports_fp_status(flags);
  uint32_t exceptions = 0;
  bool flush_output = flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const bool quiet_nan = Cdna || !Rdna3 || (flags & RJ_ARITH_FP_IEEE_MODE);
  if (!preserve_compatibility && !rocjitsu::arith::is_exact(flags) &&
      !(flags & RJ_ARITH_FP_ROUND_MASK)) {
    // DIV_FMAS ignores input flushing. Reuse native FMA and scaling instead of integer
    // reconstruction; directed guest modes keep the existing arithmetic below.
    const uint64_t native_flags = flags & ~RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
    if (condition) {
      return native_scaled<Width, Rdna3>(native_flags, exec_mask, mode, d, a, b, c, condition);
    }
    constexpr auto fma = Width == 32
                             ? (Rdna3 ? rj_arith_v_fma_f32_w32 : rj_arith_v_fma_f32_w32_gfx12)
                             : (Rdna3 ? rj_arith_v_fma_f64_w32 : rj_arith_v_fma_f64_w32_gfx12);
    return fma(native_flags, exec_mask, mode, d, a, b, c, nullptr);
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (Width == 32 && !Cdna) {
    if (!condition && rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4) &&
        rocjitsu::arith::div_fmas_exact_x86_64_v4(flags, exec_mask, d[0], a[0], b[0], c[0],
                                                  fp_status, mode)) {
      return RJ_ARITH_SUCCESS;
    }
  }
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::div_fmas_x86_64_v4<Width>(exec_mask, mode, d, a, b, c, condition, flags,
                                               report ? fp_status : nullptr, quiet_nan, Cdna);
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    rocjitsu::arith::div_fmas_x86_64_v3<Width>(exec_mask, mode, d, a, b, c, condition, flags,
                                               report ? fp_status : nullptr, quiet_nan, Cdna);
    return RJ_ARITH_SUCCESS;
  }
#endif
  scalar<Width>(exec_mask, mode, d, a, b, c, condition, report ? &exceptions : nullptr,
                flush_output, unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24),
                flags & RJ_ARITH_FP_DX10_CLAMP_OFF, quiet_nan, Cdna);
  if (report) {
    *fp_status |= exceptions;
  }
  return RJ_ARITH_SUCCESS;
}

// Evaluate division FMA with conditional scaling for Wave64. Reject invalid controls before
// changing outputs.
template <int Width, bool Rdna3, bool Cdna = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint64_t condition, uint32_t *fp_status, bool preserve_compatibility = false) {
  if (int error = run<Width, Rdna3, Cdna>(flags, 0, mode, nullptr, nullptr, nullptr, nullptr, 0,
                                          fp_status, preserve_compatibility)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  bool report = rocjitsu::arith::reports_fp_status(flags);

  // Consume both halves before updating a potentially aliased global register.
  uint32_t exceptions = 0;
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest[Width / 32];
    const uint32_t *av[Width / 32], *bv[Width / 32], *cv[Width / 32];
    for (int reg = 0; reg < Width / 32; ++reg) {
      dest[reg] = d[reg] + half * 32;
      av[reg] = a[reg] + half * 32;
      bv[reg] = b[reg] + half * 32;
      cv[reg] = c[reg] + half * 32;
    }
    if (int error =
            run<Width, Rdna3, Cdna>(flags, uint32_t(exec_mask >> (half * 32)), mode, dest, av, bv,
                                    cv, uint32_t(condition >> (half * 32)),
                                    report ? &exceptions : nullptr, preserve_compatibility)) {
      return error;
    }
  }
  if (report) {
    *fp_status |= exceptions;
  }
  return RJ_ARITH_SUCCESS;
}

} // namespace

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c,
                                uint32_t condition, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c,
                                uint32_t condition, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c,
                                uint64_t condition, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c,
                                uint64_t condition, uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, trapsts ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                     : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint32_t condition,
                                      uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, false>(flags, exec_mask, instruction_flags, d, a, b, c, condition, excp_flag_user);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint32_t condition,
                                      uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, false>(flags, exec_mask, instruction_flags, d, a, b, c, condition, excp_flag_user);
}

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint64_t condition,
                                      uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, false>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                               excp_flag_user);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_div_fmas_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint64_t condition,
                                      uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, false>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                               excp_flag_user);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_arith_v_div_fmas_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t condition,
                                       uint32_t *fp_status) {
  const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status,
                             compatibility);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_arith_v_div_fmas_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint64_t condition,
                                       uint32_t *fp_status) {
  const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                                    fp_status, compatibility);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_arith_v_div_fmas_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t condition,
                                        uint32_t *fp_status) {
  const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, false, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status,
                              compatibility);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_arith_v_div_fmas_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t condition,
                                       uint32_t *fp_status) {
  const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status,
                             compatibility);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_arith_v_div_fmas_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint64_t condition,
                                       uint32_t *fp_status) {
  const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                                    fp_status, compatibility);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_arith_v_div_fmas_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c, uint32_t condition,
                                        uint32_t *fp_status) {
  const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, false, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status,
                              compatibility);
}

namespace {

// MI350X (gfx950) DIV_FMAS matches the shared integer model across VCC=0/1; validate controls
// before rejecting mode 3 or uncaptured active OMOD in mode 2.
template <int Width, int Lanes, typename Mask>
int run_gfx950(uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               Mask condition, uint32_t *trapsts) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t check_flags =
      (flags & ~RJ_ARITH_SEMANTICS_MASK) | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  if (int error = run<Width, true>(check_flags, 0, uint32_t(instruction_flags), nullptr, nullptr,
                                   nullptr, nullptr, 0, nullptr)) {
    return error;
  }
  if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  const bool active_omod = (instruction_flags & RJ_ARITH_ALU_OMOD_MASK) &&
                           (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
                           !(flags & RJ_ARITH_FP_IEEE_MODE);
  if (active_omod) {
    if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
      return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
    if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
      flags = (flags & ~RJ_ARITH_SEMANTICS_MASK) | RJ_ARITH_SEMANTICS_LOOSE;
    }
  }
  if constexpr (Lanes == 32) {
    return run<Width, true>(flags, exec_mask, uint32_t(instruction_flags), d, a, b, c, condition,
                            trapsts);
  } else {
    return run_wave64<Width, true>(flags, exec_mask, uint32_t(instruction_flags), d, a, b, c,
                                   condition, trapsts);
  }
}

} // namespace

int rj_arith_v_div_fmas_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t condition,
                                       uint32_t *trapsts) {
  return run_gfx950<32, 32>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

int rj_arith_v_div_fmas_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint64_t condition,
                                       uint32_t *trapsts) {
  return run_gfx950<32, 64>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

int rj_arith_v_div_fmas_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t condition,
                                       uint32_t *trapsts) {
  return run_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

int rj_arith_v_div_fmas_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint64_t condition,
                                       uint32_t *trapsts) {
  return run_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

int rj_arith_v_div_fmas_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint32_t condition,
                                      uint32_t *fp_status) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  const auto execute =
      semantics == RJ_ARITH_SEMANTICS_LOOSE || semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
          ? rj_arith_v_div_fmas_f32_w32_gfx942
          : rj_arith_v_div_fmas_f32_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

int rj_arith_v_div_fmas_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint64_t condition,
                                      uint32_t *fp_status) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  const auto execute =
      semantics == RJ_ARITH_SEMANTICS_LOOSE || semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
          ? rj_arith_v_div_fmas_f32_w64_gfx942
          : rj_arith_v_div_fmas_f32_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

int rj_arith_v_div_fmas_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint32_t condition,
                                      uint32_t *fp_status) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  const auto execute =
      semantics == RJ_ARITH_SEMANTICS_LOOSE || semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
          ? rj_arith_v_div_fmas_f64_w32_gfx942
          : rj_arith_v_div_fmas_f64_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

int rj_arith_v_div_fmas_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c, uint64_t condition,
                                      uint32_t *fp_status) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  const auto execute =
      semantics == RJ_ARITH_SEMANTICS_LOOSE || semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
          ? rj_arith_v_div_fmas_f64_w64_gfx942
          : rj_arith_v_div_fmas_f64_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}
