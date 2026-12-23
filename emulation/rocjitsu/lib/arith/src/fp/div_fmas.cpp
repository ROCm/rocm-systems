// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Division FMA with conditional scaling and guest rounding/status handling.
// Owns public entry points and their validation/dispatch policy.

#include "fp/div_fmas.h"
#include "common/validation.h"
#include "common/vgpr.h"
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
  constexpr auto fma = [] {
    if constexpr (Width == 32) {
      return Rdna3 ? rj_internal_arith_v_fma_f32_w32 : rj_internal_arith_v_fma_f32_w32_gfx12;
    } else {
      return Rdna3 ? rj_internal_arith_v_fma_f64_w32 : rj_internal_arith_v_fma_f64_w32_gfx12;
    }
  }();
  constexpr auto ldexp = [] {
    if constexpr (Width == 32) {
      return Rdna3 ? rj_internal_arith_v_ldexp_f32_w32 : rj_internal_arith_v_ldexp_f32_w32_gfx12;
    } else {
      return Rdna3 ? rj_internal_arith_v_ldexp_f64_w32 : rj_internal_arith_v_ldexp_f64_w32_gfx12;
    }
  }();
  uint32_t result[Width / 32][32], exponents[32];
  uint32_t *output[Width / 32];
  const uint32_t *input[Width / 32];
  for (int reg = 0; reg < Width / 32; ++reg) {
    output[reg] = result[reg];
    input[reg] = result[reg];
  }
  constexpr uint32_t output_modifiers =
      RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  // Fill the temporary for every lane: the SIMD scaling step reads complete vectors.
  const int error = fma(flags & ~RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, ~0U,
                        mode & ~output_modifiers, rocjitsu::arith::vgpr_operand<Width / 32>(output),
                        rocjitsu::arith::vgpr_operand<Width / 32>(a),
                        rocjitsu::arith::vgpr_operand<Width / 32>(b),
                        rocjitsu::arith::vgpr_operand<Width / 32>(c), nullptr);
  if (error) {
    return error;
  }
  for (int lane = 0; lane < 32; ++lane) {
    const unsigned exponent = Width == 32 ? (c[0][lane] >> 23) & 255 : (c[1][lane] >> 20) & 2047;
    const int adjustment = exponent > (Width == 32 ? 127U : 1023U) ? 1 : -1;
    exponents[lane] = (condition >> lane) & 1 ? uint32_t(adjustment * (Width == 32 ? 64 : 128)) : 0;
  }
  return ldexp(flags, exec_mask, mode & output_modifiers,
               rocjitsu::arith::vgpr_operand<Width / 32>(d),
               rocjitsu::arith::vgpr_operand<Width / 32>(input), exponents, nullptr);
}

// Evaluate division FMA with conditional scaling for the selected lanes. Reject invalid
// controls before changing outputs.
template <int Width, bool Rdna3, bool Cdna = false, bool Gfx950 = false>
int run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
        uint32_t condition, uint32_t *fp_status) {
  // CDNA and gfx950 keep their calibrated status gates below; other RDNA targets require
  // storage and suppress status under clamping.
  if (!Cdna && !Gfx950 && exec_mask && !fp_status && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (!Cdna && !Gfx950) {
    if (rocjitsu::arith::reports_fp_status(flags) &&
        ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) ||
         (Rdna3 && (!(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ||
                    (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK))))) {
      flags = rocjitsu::arith::without_fp_status(flags);
    }
  }
  // RDNA3/CDNA4 output scaling is disabled with IEEE or preserved output denormals.
  if constexpr (Rdna3) {
    if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
        (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
      mode &= ~RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
    }
  }
  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                                (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  const bool unmeasured_round = !Gfx950 && (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) != 0;
  if ((Cdna || Gfx950) && rocjitsu::arith::reports_fp_status(flags) &&
      ((Rdna3 && !Gfx950) || (!Gfx950 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) ||
       unmeasured_round || !rocjitsu::arith::is_exact(flags))) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  // The upstream integer model supplies exact results on both GPUs, including RDNA3 active OMOD:
  // W7900 captures round at normal precision, then scale, overflowing per the guest rounding.
  constexpr uint32_t instruction_controls =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
      RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (int error = rocjitsu::arith::validate(flags, mode & ~instruction_controls, fp_flags)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  bool report = rocjitsu::arith::reports_fp_status(flags) &&
                (!Gfx950 || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF));
  if (Gfx950 && report && !fp_status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  uint32_t exceptions = 0;
  bool flush_output = flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const bool quiet_nan = Cdna || !Rdna3 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  if (!rocjitsu::arith::is_exact(flags) && !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) {
    // DIV_FMAS ignores input flushing. Reuse native FMA and scaling instead of integer
    // reconstruction; directed guest modes keep the existing arithmetic below.
    const uint64_t native_flags = flags & ~RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
    if (condition) {
      return native_scaled<Width, Rdna3>(native_flags, exec_mask, mode, d, a, b, c, condition);
    }
    constexpr auto fma = [] {
      if constexpr (Width == 32) {
        return Rdna3 ? rj_internal_arith_v_fma_f32_w32 : rj_internal_arith_v_fma_f32_w32_gfx12;
      } else {
        return Rdna3 ? rj_internal_arith_v_fma_f64_w32 : rj_internal_arith_v_fma_f64_w32_gfx12;
      }
    }();
    return fma(native_flags, exec_mask, mode, rocjitsu::arith::vgpr_operand<Width / 32>(d),
               rocjitsu::arith::vgpr_operand<Width / 32>(a),
               rocjitsu::arith::vgpr_operand<Width / 32>(b),
               rocjitsu::arith::vgpr_operand<Width / 32>(c), nullptr);
  }
  // On RDNA the vector status path covers round-to-nearest without output flushing; other
  // status-reporting unscaled results use the scalar path. gfx950 uses vector status across all
  // four rounding modes when output denormals are preserved, and scalar status when output
  // flushing can raise UNDERFLOW|INEXACT on exact tiny results.
  [[maybe_unused]] const bool vector_status =
      !report || (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) ||
      (!flush_output && (Gfx950 || !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)));
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  // Reporting keeps the inherited exact route and its exception classifier; the quiet
  // semantics use the faster native-FMA backend below.
  if constexpr (Width == 32 && !Cdna) {
    if (report && !condition &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4) &&
        rocjitsu::arith::div_fmas_exact_x86_64_v4(flags, exec_mask, d[0], a[0], b[0], c[0],
                                                  fp_status, mode)) {
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  if (vector_status && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::div_fmas_x86_64_v4<Width>(exec_mask, mode, d, a, b, c, condition, flags,
                                               report ? fp_status : nullptr, quiet_nan, Cdna);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (vector_status && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::div_fmas_x86_64_v3<Width>(exec_mask, mode, d, a, b, c, condition, flags,
                                               report ? fp_status : nullptr, quiet_nan, Cdna);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  scalar<Width>(exec_mask, mode, d, a, b, c, condition, report ? &exceptions : nullptr,
                flush_output, unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24),
                flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, quiet_nan, Cdna);
  if (report) {
    *fp_status |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate division FMA with conditional scaling for Wave64. Reject invalid controls before
// changing outputs.
template <int Width, bool Rdna3, bool Cdna = false, bool Gfx950 = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint64_t condition, uint32_t *fp_status) {
  if (!Cdna && !Gfx950 && exec_mask && !fp_status && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = run<Width, Rdna3, Cdna, Gfx950>(flags, 0, mode, nullptr, nullptr, nullptr,
                                                  nullptr, 0, fp_status)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  bool report = rocjitsu::arith::reports_fp_status(flags) &&
                (!Gfx950 || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF));
  if (Gfx950 && report && !fp_status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }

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
    if (int error = run<Width, Rdna3, Cdna, Gfx950>(
            flags, uint32_t(exec_mask >> (half * 32)), mode, dest, av, bv, cv,
            uint32_t(condition >> (half * 32)), report ? &exceptions : nullptr)) {
      return error;
    }
  }
  if (report) {
    *fp_status |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                         const uint32_t *b, const uint32_t *c, uint32_t condition,
                                         uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition, trapsts);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f64_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint32_t condition,
                                         uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f32_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                         const uint32_t *b, const uint32_t *c, uint64_t condition,
                                         uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                              trapsts);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f64_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         const uint32_t *const *c, uint64_t condition,
                                         uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t condition,
                                               uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, false>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                        excp_flag_user);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t condition,
                                               uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, false>(flags, exec_mask, instruction_flags, d, a, b, c, condition, excp_flag_user);
}

// Execute DIV_FMAS_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint64_t condition,
                                               uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, false>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                               excp_flag_user);
}

// Execute DIV_FMAS_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fmas_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint64_t condition,
                                               uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, false>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                               excp_flag_user);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_internal_arith_v_div_fmas_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t condition,
                                                uint32_t *fp_status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, true, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                             fp_status);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_internal_arith_v_div_fmas_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint64_t condition,
                                                uint32_t *fp_status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<32, true, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                                    fp_status);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_internal_arith_v_div_fmas_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t condition,
                                                 uint32_t *fp_status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32, false, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                              fp_status);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_internal_arith_v_div_fmas_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t condition,
                                                uint32_t *fp_status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_internal_arith_v_div_fmas_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint64_t condition,
                                                uint32_t *fp_status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                                    fp_status);
}

// Evaluate inherited CDNA fused division scaling; FP status is unused.
int rj_internal_arith_v_div_fmas_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t condition,
                                                 uint32_t *fp_status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64, false, true>(flags, exec_mask, instruction_flags, d, a, b, c, condition,
                              fp_status);
}

namespace {
// MI350X (gfx950) DIV_FMAS matches the shared integer model across all 30 MODE presets for
// VCC=0/1, plus captured VCC=0 CLAMP and mul:2 (OMOD_2); validate controls before rejecting
// uncaptured active OMOD or mode-3 combinations.
template <int Width, int Lanes, typename Mask>
int run_gfx950(uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               Mask condition, uint32_t *trapsts) {
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t check_flags =
      (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  if (int error = run<Width, true>(check_flags, 0, uint32_t(instruction_flags), nullptr, nullptr,
                                   nullptr, nullptr, 0, nullptr)) {
    return error;
  }
  const uint64_t omod = instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  const uint64_t round = flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  const bool active_coords = (condition & exec_mask) != 0;
  const bool active_omod = omod && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
                           !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  const bool captured_omod2 = omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 &&
                              !(instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) && !active_coords;
  const bool captured_active_omod =
      captured_omod2 && (!round || (round == RJ_INTERNAL_ARITH_FP_ROUND_ZERO &&
                                    (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)));
  if (active_omod && !captured_active_omod) {
    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
      flags = (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
    }
  }
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    if ((omod && !captured_omod2) ||
        ((instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) && active_coords)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    // DX10_CLAMP=1 and encoded CLAMP/OMOD suppress TRAPSTS on MI350X, even when IEEE or preserved
    // output denormals disable OMOD scaling.
    if (!(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ||
        (instruction_flags & (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK))) {
      flags = rocjitsu::arith::without_fp_status(flags);
    }
  }
  if constexpr (Lanes == 32) {
    return run<Width, true, false, true>(flags, exec_mask, uint32_t(instruction_flags), d, a, b, c,
                                         condition, trapsts);
  } else {
    return run_wave64<Width, true, false, true>(flags, exec_mask, uint32_t(instruction_flags), d, a,
                                                b, c, condition, trapsts);
  }
}
} // namespace

int rj_internal_arith_v_div_fmas_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t condition,
                                                uint32_t *trapsts) {
  return run_gfx950<32, 32>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                            trapsts);
}

int rj_internal_arith_v_div_fmas_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint64_t condition,
                                                uint32_t *trapsts) {
  return run_gfx950<32, 64>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, condition,
                            trapsts);
}

int rj_internal_arith_v_div_fmas_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t condition,
                                                uint32_t *trapsts) {
  return run_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

int rj_internal_arith_v_div_fmas_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint64_t condition,
                                                uint32_t *trapsts) {
  return run_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, a, b, c, condition, trapsts);
}

int rj_internal_arith_v_div_fmas_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t condition,
                                               uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fmas_f32_w32_gfx942
                           : rj_internal_arith_v_div_fmas_f32_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

int rj_internal_arith_v_div_fmas_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint64_t condition,
                                               uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fmas_f32_w64_gfx942
                           : rj_internal_arith_v_div_fmas_f32_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

int rj_internal_arith_v_div_fmas_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t condition,
                                               uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fmas_f64_w32_gfx942
                           : rj_internal_arith_v_div_fmas_f64_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}

int rj_internal_arith_v_div_fmas_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint64_t condition,
                                               uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fmas_f64_w64_gfx942
                           : rj_internal_arith_v_div_fmas_f64_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, condition, fp_status);
}
