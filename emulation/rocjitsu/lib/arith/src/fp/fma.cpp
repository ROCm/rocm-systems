// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx11/gfx12 FP32 FMA with guest modifiers, rounding, and DPP routing.
// Owns public entry points and their validation/dispatch policy.

#include "common/alu.h"
#include "common/simd.h"
#include "common/validation.h"
#include "fp/fma_exceptions.h"
#include "fp/fma_scalar.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Exact FMA, including source modifiers, output scaling, CLAMP and DX9 rules.
// Sources may overlap the destination. Requires the default host FP environment.
template <bool Rdna3, bool Dx9Zero>
[[gnu::noinline]] int fma_exact(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c) {
  if constexpr (Dx9Zero) {
    flags |=
        RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::fma_exact_x86_64_v4(flags, exec_mask, instruction_flags, d[0], a[0], b[0],
                                         c[0], Dx9Zero, Rdna3);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3) &&
      !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) {
    rocjitsu::arith::fma_exact_x86_64_v3(flags, exec_mask, instruction_flags, d[0], a[0], b[0],
                                         c[0], Dx9Zero, Rdna3);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = rocjitsu::arith::fma_instruction_value(a[0][lane], b[0][lane], c[0][lane], flags,
                                                          instruction_flags, Rdna3, Dx9Zero);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP32 fused multiply-add for the selected lanes. Requires validated controls;
// preserve inactive destination lanes.
template <bool Rdna3, bool Dx9Zero = false>
int fma(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  if constexpr (Rdna3) {
    // DX9 forces output flushing even when the guest requests preserved denormals.
    uint64_t output_flags = flags | (Dx9Zero ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
    instruction_flags =
        uint32_t(rocjitsu::arith::rdna3_output_modifiers(output_flags, instruction_flags));
  }

  if (rocjitsu::arith::is_exact(flags)) {
    return fma_exact<Rdna3, Dx9Zero>(flags, exec_mask, instruction_flags, d, a, b, c);
  }

#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    if constexpr (Dx9Zero) {
      rocjitsu::arith::fma_dx9_zero_x86_64_v4(flags, exec_mask, instruction_flags, d[0], a[0], b[0],
                                              c[0]);
    } else {
      rocjitsu::arith::fma_x86_64_v4(flags, exec_mask, instruction_flags, d[0], a[0], b[0], c[0]);
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    if constexpr (Dx9Zero) {
      rocjitsu::arith::fma_dx9_zero_x86_64_v3(flags, exec_mask, instruction_flags, d[0], a[0], b[0],
                                              c[0]);
    } else {
      rocjitsu::arith::fma_x86_64_v3(flags, exec_mask, instruction_flags, d[0], a[0], b[0], c[0]);
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif

  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    const uint64_t input_flags = flags | (Dx9Zero ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
    float x = rocjitsu::arith::as_float(
        rocjitsu::arith::alu_input_bits(a[0][lane], instruction_flags, input_flags));
    float y = rocjitsu::arith::as_float(
        rocjitsu::arith::alu_input_bits(b[0][lane], instruction_flags >> 1, input_flags));
    float z = rocjitsu::arith::as_float(
        rocjitsu::arith::alu_input_bits(c[0][lane], instruction_flags >> 2, input_flags));

    if constexpr (Dx9Zero) {
      if (x == 0 || y == 0) {
        x = 0;
        y = 1;
      }
    }
    float value = __builtin_fmaf(x, y, z);
    if (Dx9Zero || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      value = rocjitsu::arith::flush_denorm_f32(value);
    }
    value = rocjitsu::arith::scale_omod_f32(value, instruction_flags);
    uint32_t bits = rocjitsu::arith::as_bits(value);
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      bits = rocjitsu::arith::clamp_f32_bits(bits, flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
    }
    result[lane] = bits;
  }

  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Validate and evaluate FP32 FMA, including supported DPP source routing; errors preserve D.
template <bool Rdna3 = false, bool Dx9Zero = false>
int fma_with_dpp(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
                 const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                 uint32_t *excp_flag_user = nullptr) {
  if (int error = rocjitsu::arith::validate(
          flags, uint32_t(instruction_flags) & ~rocjitsu::arith::kFma32InstructionFlags,
          rocjitsu::arith::kFmaGuestFpFlags | (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if (!Rdna3 && !Dx9Zero && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                        [&](uint32_t selected, const uint32_t *const *source) {
                                          return fma_with_dpp<Rdna3, Dx9Zero>(
                                              flags, selected, uint32_t(instruction_flags), d,
                                              source, b, c, excp_flag_user);
                                        });
  }
  const bool report = !Dx9Zero && rocjitsu::arith::reports_fp_status(flags);
  if constexpr (Rdna3) {
    if (report) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t causes = 0;
  if constexpr (!Rdna3 && !Dx9Zero) {
    if (report) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          causes |= rocjitsu::arith::fma_exceptions_f32(a[0][lane], b[0][lane], c[0][lane], flags,
                                                        uint32_t(instruction_flags));
        }
      }
    }
  }
  const int error = fma<Rdna3, Dx9Zero>(rocjitsu::arith::without_fp_status(flags), exec_mask,
                                        uint32_t(instruction_flags), d, a, b, c);
  if (!error && report) {
    *excp_flag_user |= causes;
  }
  return error;
}

// Keep the scalar scratch space and integer FMA work off the SIMD dispatch path.
template <rocjitsu::arith::FmaOperands Operands, bool Rdna3>
[[gnu::noinline]] int literal_fma_scalar(uint64_t flags, uint32_t exec_mask, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         uint32_t literal) {
  bool exact = rocjitsu::arith::is_exact(flags);
  uint32_t result[32];
  float k = rocjitsu::arith::as_float(literal);
  if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
    k = rocjitsu::arith::flush_denorm_f32(k);
  }
  for (int lane = 0; lane < 32; ++lane) {
    float x = rocjitsu::arith::as_float(a[0][lane]), y = rocjitsu::arith::as_float(b[0][lane]);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = rocjitsu::arith::flush_denorm_f32(x);
      y = rocjitsu::arith::flush_denorm_f32(y);
    }
    if (exact) {
      result[lane] = (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral)
                         ? rocjitsu::arith::fma_value_f32(rocjitsu::arith::as_bits(x),
                                                          rocjitsu::arith::as_bits(k),
                                                          rocjitsu::arith::as_bits(y), flags, Rdna3)
                         : rocjitsu::arith::fma_value_f32(
                               rocjitsu::arith::as_bits(x), rocjitsu::arith::as_bits(y),
                               rocjitsu::arith::as_bits(k), flags, Rdna3);
      continue;
    }
    float value = (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral)
                      ? __builtin_fmaf(x, k, y)
                      : __builtin_fmaf(x, y, k);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
      value = rocjitsu::arith::flush_denorm_f32(value);
    }
    result[lane] = rocjitsu::arith::as_bits(value);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP32 fused multiply-add for the selected lanes. Reject invalid controls before
// changing outputs.
template <rocjitsu::arith::FmaOperands Operands, bool Rdna3 = false>
int literal_fma(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, uint32_t literal,
                uint32_t *excp_flag_user = nullptr) {
  static_assert(Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral ||
                Operands == rocjitsu::arith::FmaOperands::AddLiteral);
  if (int error = rocjitsu::arith::validate(
          flags, instruction_flags,
          rocjitsu::arith::kFmaGuestFpFlags | (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags);
  if constexpr (Rdna3) {
    if (report) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  if (!Rdna3 && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t causes = 0;
  if constexpr (!Rdna3) {
    if (report) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          const uint32_t bv =
              (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral) ? literal : b[0][lane];
          const uint32_t cv =
              (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral) ? b[0][lane] : literal;
          causes |= rocjitsu::arith::fma_exceptions_f32(a[0][lane], bv, cv, flags, 0);
        }
      }
    }
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  [[maybe_unused]] bool exact = rocjitsu::arith::is_exact(numeric_flags);
#if defined(RJ_ARITH_HAVE_X86_64_V3) || defined(RJ_ARITH_HAVE_X86_64_V4)
  if (exact && rocjitsu::arith::cpu_level_at_least(numeric_flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    uint32_t broadcast[32];
    for (auto &value : broadcast) {
      value = literal;
    }
    const uint32_t *bb = (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral) ? broadcast
                                                                                     : b[0],
                   *cc = (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral) ? b[0]
                                                                                     : broadcast;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (rocjitsu::arith::cpu_level_at_least(numeric_flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::fma_exact_x86_64_v4(numeric_flags, exec_mask, 0, d[0], a[0], bb, cc, false,
                                           Rdna3);
      if (report) {
        *excp_flag_user |= causes;
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (!(numeric_flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) {
      rocjitsu::arith::fma_exact_x86_64_v3(numeric_flags, exec_mask, 0, d[0], a[0], bb, cc, false,
                                           Rdna3);
      if (report) {
        *excp_flag_user |= causes;
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!exact && rocjitsu::arith::cpu_level_at_least(numeric_flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::literal_fma_x86_64_v4<Operands>(numeric_flags, exec_mask, literal, d[0], a[0],
                                                     b[0]);
    if (report) {
      *excp_flag_user |= causes;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (!exact && rocjitsu::arith::cpu_level_at_least(numeric_flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::literal_fma_x86_64_v3<Operands>(numeric_flags, exec_mask, literal, d[0], a[0],
                                                     b[0]);
    if (report) {
      *excp_flag_user |= causes;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  const int error = literal_fma_scalar<Operands, Rdna3>(numeric_flags, exec_mask, d, a, b, literal);
  if (!error && report) {
    *excp_flag_user |= causes;
  }
  return error;
}

// Evaluate FP32 fused multiply-add for Wave64. Reject invalid controls before changing
// outputs.
template <bool Rdna3, bool Dx9Zero = false>
int fma_wave64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint32_t *excp_flag_user = nullptr) {
  int error = fma_with_dpp<Rdna3, Dx9Zero>(flags, 0, instruction_flags, nullptr, nullptr, nullptr,
                                           nullptr, excp_flag_user);
  if (error || !exec_mask) {
    return error;
  }
  if (!Rdna3 && !Dx9Zero && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const bool report = !Dx9Zero && !Rdna3 && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags =
        rocjitsu::arith::dpp_half_wave_instruction_flags(instruction_flags, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32, *z = c[0] + half * 32;
    uint32_t half_exec_mask = uint32_t(exec_mask >> (half * 32));
    error = fma_with_dpp<Rdna3, Dx9Zero>(flags, half_exec_mask, half_instruction_flags, &dest, &x,
                                         &y, &z, report ? &causes : nullptr);
    if (error) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP32 fused multiply-add for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::FmaOperands Operands, bool Rdna3 = false>
int literal_fma_wave64(uint64_t flags, uint64_t exec_mask, uint32_t instruction_flags,
                       uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                       uint32_t literal, uint32_t *excp_flag_user = nullptr) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = literal_fma<Operands, Rdna3>(flags, 0, instruction_flags, nullptr, nullptr,
                                               nullptr, literal, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!Rdna3 && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const bool report = !Rdna3 && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32;
    if (int error = literal_fma<Operands, Rdna3>(flags, uint32_t(exec_mask >> (half * 32)),
                                                 instruction_flags, &dest, &x, &y, literal,
                                                 report ? &causes : nullptr)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// GFX10 reports ordinary fused arithmetic only with DX10 disabled and no encoded
// output modifier. The numeric API validates controls and computes with guest rounding.
template <rocjitsu::arith::FmaOperands Form, typename Mask, typename Numeric>
int gfx10_fma(uint64_t flags, Mask exec, uint64_t modifiers, [[maybe_unused]] uint32_t *const *d,
              const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
              uint32_t literal, uint32_t *state, Numeric numeric) {
  using namespace rocjitsu::arith;
  if (rocjitsu::arith::missing_fp_status(flags, exec, state)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // These entries describe ordinary instructions. A routed FMAC uses a separate contract.
  if (modifiers >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t numeric_flags = without_fp_status(flags);
  if (!reports_fp_status(flags) || !exec || !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ||
      (modifiers & (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK))) {
    return numeric(numeric_flags, exec);
  }
  if (const int error = numeric(numeric_flags, Mask(0))) {
    return error;
  }
  // The destination can alias any source, including the implicit FMAC accumulator.
  uint32_t causes = 0;
  for (Mask lanes = exec; lanes; lanes &= lanes - 1) {
    const unsigned lane = __builtin_ctzll(lanes);
    const uint32_t y = Form == FmaOperands::MultiplyLiteral ? literal : b[0][lane];
    const uint32_t z = Form == FmaOperands::Registers    ? c[0][lane]
                       : Form == FmaOperands::AddLiteral ? literal
                                                         : b[0][lane];
    causes |= fma_exceptions_f32(a[0][lane], y, z, flags, uint32_t(modifiers));
  }
  const int error = numeric(numeric_flags, exec);
  if (!error) {
    *state |= causes;
  }
  return error;
}

} // namespace

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fma_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user) {
  return fma_with_dpp(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

// Compute fused A*B+C with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_fma_dx9_zero_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  return fma_with_dpp<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmac_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user) {
  // FMAC has no explicit C operand, so its modifiers are invalid.
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fma_with_dpp(flags, exec_mask, instruction_flags, d, a, b, d, excp_flag_user);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmamk_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma<rocjitsu::arith::FmaOperands::MultiplyLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmaak_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *excp_flag_user) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma<rocjitsu::arith::FmaOperands::AddLiteral>(flags, exec_mask, instruction_flags,
                                                               d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fma_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user) {
  return fma_wave64<false>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

// Compute fused A*B+C with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_fma_dx9_zero_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  return fma_wave64<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmac_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user) {
  // FMAC has no explicit C operand, so its modifiers are invalid.
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fma_wave64<false>(flags, exec_mask, instruction_flags, d, a, b, d, excp_flag_user);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmamk_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma_wave64<rocjitsu::arith::FmaOperands::MultiplyLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmaak_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *excp_flag_user) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma_wave64<rocjitsu::arith::FmaOperands::AddLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fma_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    [[maybe_unused]] uint32_t *trapsts) {
  return fma_with_dpp<true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fma_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    [[maybe_unused]] uint32_t *trapsts) {
  return fma_wave64<true, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmac_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  // FMAC has no explicit C operand, so its modifiers are invalid.
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fma_with_dpp<true>(flags, exec_mask, instruction_flags, d, a, b, d);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmac_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  // FMAC has no explicit C operand, so its modifiers are invalid.
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return fma_wave64<true, false>(flags, exec_mask, instruction_flags, d, a, b, d);
}

// Compute fused A*B+C with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_fma_dx9_zero_f32_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c) {
  return fma_with_dpp<true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Compute fused A*B+C with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_fma_dx9_zero_f32_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c) {
  return fma_wave64<true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate fused A*B into D with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_fmac_dx9_zero_f32_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b) {
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                         RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (instruction_flags & ~uint64_t(known)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return rj_internal_arith_v_fma_dx9_zero_f32_w32(flags, exec_mask, instruction_flags, d, a, b, d);
}

// Accumulate fused A*B into D with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_fmac_dx9_zero_f32_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b) {
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                         RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (instruction_flags & ~uint64_t(known)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return rj_internal_arith_v_fma_dx9_zero_f32_w64(flags, exec_mask, instruction_flags, d, a, b, d);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmamk_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t literal,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma<rocjitsu::arith::FmaOperands::MultiplyLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, literal);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmaak_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t literal, [[maybe_unused]] uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma<rocjitsu::arith::FmaOperands::AddLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, literal);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmamk_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t literal,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma_wave64<rocjitsu::arith::FmaOperands::MultiplyLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, literal);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmaak_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t literal, [[maybe_unused]] uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return literal_fma_wave64<rocjitsu::arith::FmaOperands::AddLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, literal);
}

int rj_internal_arith_v_fma_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    using namespace rocjitsu::arith;
    return execute_routed_wave(flags, exec_mask, instruction_flags, a, trapsts,
                               [&](uint32_t lanes, const uint32_t *const *physical) {
                                 return rj_internal_arith_v_fma_f32_w32_gfx10(
                                     flags, lanes, uint32_t(instruction_flags), d, physical, b, c,
                                     trapsts);
                               });
  }
  return gfx10_fma<rocjitsu::arith::FmaOperands::Registers>(
      flags, exec_mask, instruction_flags, d, a, b, c, 0, trapsts,
      [&](uint64_t numeric_flags, uint32_t lanes) {
        return rj_internal_arith_v_fma_f32_w32(numeric_flags, lanes, instruction_flags, d, a, b, c,
                                               nullptr);
      });
}

int rj_internal_arith_v_fma_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    using namespace rocjitsu::arith;
    return execute_routed_wave(flags, exec_mask, instruction_flags, a, trapsts,
                               [&](uint64_t lanes, const uint32_t *const *physical) {
                                 return rj_internal_arith_v_fma_f32_w64_gfx10(
                                     flags, lanes, uint32_t(instruction_flags), d, physical, b, c,
                                     trapsts);
                               });
  }
  return gfx10_fma<rocjitsu::arith::FmaOperands::Registers>(
      flags, exec_mask, instruction_flags, d, a, b, c, 0, trapsts,
      [&](uint64_t numeric_flags, uint64_t lanes) {
        return rj_internal_arith_v_fma_f32_w64(numeric_flags, lanes, instruction_flags, d, a, b, c,
                                               nullptr);
      });
}

int rj_internal_arith_v_fmac_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  // FMAC has no explicit C operand, so its modifiers are invalid on every route.
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (instruction_flags >> 32) {
    return rj_internal_arith_v_fma_f32_w32_gfx10(flags, exec_mask, instruction_flags, d, a, b, d,
                                                 trapsts);
  }
  return gfx10_fma<rocjitsu::arith::FmaOperands::Registers>(
      flags, exec_mask, instruction_flags, d, a, b, d, 0, trapsts,
      [&](uint64_t numeric_flags, uint32_t lanes) {
        return rj_internal_arith_v_fmac_f32_w32(numeric_flags, lanes, instruction_flags, d, a, b,
                                                nullptr);
      });
}

int rj_internal_arith_v_fmac_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *trapsts) {
  // FMAC has no explicit C operand, so its modifiers are invalid on every route.
  if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (instruction_flags >> 32) {
    return rj_internal_arith_v_fma_f32_w64_gfx10(flags, exec_mask, instruction_flags, d, a, b, d,
                                                 trapsts);
  }
  return gfx10_fma<rocjitsu::arith::FmaOperands::Registers>(
      flags, exec_mask, instruction_flags, d, a, b, d, 0, trapsts,
      [&](uint64_t numeric_flags, uint64_t lanes) {
        return rj_internal_arith_v_fmac_f32_w64(numeric_flags, lanes, instruction_flags, d, a, b,
                                                nullptr);
      });
}

int rj_internal_arith_v_fmaak_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *trapsts) {
  return gfx10_fma<rocjitsu::arith::FmaOperands::AddLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, literal, trapsts,
      [&](uint64_t numeric_flags, uint32_t lanes) {
        return rj_internal_arith_v_fmaak_f32_w32(numeric_flags, lanes, instruction_flags, d, a, b,
                                                 literal, nullptr);
      });
}

int rj_internal_arith_v_fmaak_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t literal, uint32_t *trapsts) {
  return gfx10_fma<rocjitsu::arith::FmaOperands::AddLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, literal, trapsts,
      [&](uint64_t numeric_flags, uint64_t lanes) {
        return rj_internal_arith_v_fmaak_f32_w64(numeric_flags, lanes, instruction_flags, d, a, b,
                                                 literal, nullptr);
      });
}

int rj_internal_arith_v_fmamk_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *trapsts) {
  return gfx10_fma<rocjitsu::arith::FmaOperands::MultiplyLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, literal, trapsts,
      [&](uint64_t numeric_flags, uint32_t lanes) {
        return rj_internal_arith_v_fmamk_f32_w32(numeric_flags, lanes, instruction_flags, d, a,
                                                 literal, b, nullptr);
      });
}

int rj_internal_arith_v_fmamk_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t literal,
                                            const uint32_t *const *b, uint32_t *trapsts) {
  return gfx10_fma<rocjitsu::arith::FmaOperands::MultiplyLiteral>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, literal, trapsts,
      [&](uint64_t numeric_flags, uint64_t lanes) {
        return rj_internal_arith_v_fmamk_f32_w64(numeric_flags, lanes, instruction_flags, d, a,
                                                 literal, b, nullptr);
      });
}
