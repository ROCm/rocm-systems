// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx11/gfx12 FP16 FMA with guest rounding and optional FP status.
// Owns public entry points and their validation/dispatch policy.

#include "common/alu.h"
#include "common/simd.h"
#include "common/validation.h"
#include "fp/fma.h"
#include "fp/half_fma_scalar.h"
#include "fp/mixed_fma.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Evaluate FP16 fused multiply-add for the selected lanes. Reject invalid controls before
// changing outputs.
template <rocjitsu::arith::FmaOperands Operands = rocjitsu::arith::FmaOperands::Registers,
          bool Rdna3 = false>
int run(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
        uint32_t *excp_flag_user, uint16_t literal = 0) {
  bool report = rocjitsu::arith::reports_fp_status(flags);
  if (!Rdna3 && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (instruction_flags >> 32) {
    if constexpr (Operands == rocjitsu::arith::FmaOperands::Registers) {
      return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                          [&](uint32_t exec_mask, const uint32_t *const *source) {
                                            return run<Operands, Rdna3>(
                                                flags, exec_mask, uint32_t(instruction_flags), d,
                                                source, b, c, excp_flag_user, literal);
                                          });
    } else {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  const uint32_t known = Operands == rocjitsu::arith::FmaOperands::Registers
                             ? rocjitsu::arith::kFma16InstructionFlags
                             : RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
                                   RJ_INTERNAL_ARITH_ALU_HIGH_D;
  if (int error = rocjitsu::arith::validate(
          flags, instruction_flags & ~known,
          rocjitsu::arith::kFmaGuestFpFlags | (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if constexpr (Rdna3) {
    instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  }
  if (report && rocjitsu::arith::half_fma_reporting_unsupported(flags, Rdna3)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  // Loose uses host nearest rounding.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    const auto execute = [&](uint32_t mode, const uint32_t *x, const uint32_t *y,
                             const uint32_t *z) {
      if (rocjitsu::arith::is_exact(flags) || (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) {
        rocjitsu::arith::half_fma_exact_x86_64_v4(flags, exec_mask, mode, d[0], x, y, z,
                                                  excp_flag_user, Rdna3);
      } else {
        const auto output = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? rocjitsu::arith::MixedFma::High
                                                                : rocjitsu::arith::MixedFma::Low;
        rocjitsu::arith::mixed_fma_loose_x86_64_v4(output, Rdna3, flags, exec_mask,
                                                   mode | RJ_INTERNAL_ARITH_MIX_F16_A |
                                                       RJ_INTERNAL_ARITH_MIX_F16_B |
                                                       RJ_INTERNAL_ARITH_MIX_F16_C,
                                                   d[0], x, y, z);
      }
    };
    if constexpr (Operands == rocjitsu::arith::FmaOperands::Registers) {
      execute(uint32_t(instruction_flags), a[0], b[0], c[0]);
      return RJ_INTERNAL_ARITH_SUCCESS;
    } else {
      // Present the literal as an ordinary SIMD operand; FMAMK moves the original B selector to
      // the addend C slot.
      uint32_t broadcast[32];
      for (auto &value : broadcast) {
        value = literal;
      }
      constexpr bool multiply = Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral;
      uint32_t modifiers = uint32_t(instruction_flags);
      if constexpr (multiply) {
        modifiers = (modifiers & ~RJ_INTERNAL_ARITH_ALU_HIGH_B) |
                    ((modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0);
      }
      execute(modifiers, a[0], multiply ? broadcast : b[0], multiply ? b[0] : broadcast);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::is_exact(flags) && !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) &&
      (!report || (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP)) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    if constexpr (Operands == rocjitsu::arith::FmaOperands::Registers) {
      rocjitsu::arith::half_fma_exact_x86_64_v3(flags, exec_mask, uint32_t(instruction_flags), d[0],
                                                a[0], b[0], c[0], Rdna3);
      return RJ_INTERNAL_ARITH_SUCCESS;
    } else {
      uint32_t broadcast[32];
      for (auto &value : broadcast) {
        value = literal;
      }
      constexpr bool multiply = Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral;
      uint32_t modifiers = uint32_t(instruction_flags);
      if constexpr (multiply) {
        modifiers = (modifiers & ~RJ_INTERNAL_ARITH_ALU_HIGH_B) |
                    ((modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0);
      }
      rocjitsu::arith::half_fma_exact_x86_64_v3(flags, exec_mask, modifiers, d[0], a[0],
                                                multiply ? broadcast : b[0],
                                                multiply ? b[0] : broadcast, Rdna3);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  bool exact = rocjitsu::arith::is_exact(flags);
  if (!exact && !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::half_fma_x86_64_v3<Operands>(
        flags, exec_mask, instruction_flags, d[0], a[0], b[0],
        Operands == rocjitsu::arith::FmaOperands::Registers ? c[0] : nullptr, literal);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  int a_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  int b_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
  int c_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0;
  int d_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  uint32_t exceptions = 0;
  uint16_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    uint16_t x = uint16_t(a[0][lane] >> a_shift), y = uint16_t(b[0][lane] >> b_shift), z;
    if constexpr (Operands == rocjitsu::arith::FmaOperands::MultiplyLiteral) {
      z = y;
      y = literal;
    } else if constexpr (Operands == rocjitsu::arith::FmaOperands::AddLiteral) {
      z = literal;
    } else {
      z = uint16_t(c[0][lane] >> c_shift);
    }
    result[lane] = rocjitsu::arith::half_fma_value<Rdna3>(
        x, y, z, instruction_flags, flags,
        report && ((exec_mask >> lane) & 1) ? &exceptions : nullptr);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = (d[0][lane] & ~(0xffffU << d_shift)) | (uint32_t(result[lane]) << d_shift);
    }
  }
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP16 fused multiply-add for Wave64. Reject invalid controls before changing
// outputs.
template <rocjitsu::arith::FmaOperands Operands = rocjitsu::arith::FmaOperands::Registers,
          bool Rdna3 = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint32_t *excp_flag_user, uint16_t literal = 0) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = run<Operands, Rdna3>(flags, 0, instruction_flags, nullptr, nullptr, nullptr,
                                       nullptr, excp_flag_user, literal)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!Rdna3 && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  bool report = rocjitsu::arith::reports_fp_status(flags);
  uint32_t exceptions = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags =
        rocjitsu::arith::dpp_half_wave_instruction_flags(instruction_flags, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32;
    const uint32_t *z =
        Operands == rocjitsu::arith::FmaOperands::Registers ? c[0] + half * 32 : nullptr;
    if (int error =
            run<Operands, Rdna3>(flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags,
                                 &dest, &x, &y, &z, report ? &exceptions : nullptr, literal)) {
      return error;
    }
  }
  // The global output may alias an upper-half source: update only after all reads.
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Literal forms encode two selected registers and an immediate FP16 constant.
template <bool Multiply, auto Fma, typename Mask>
int literal_fma(uint64_t flags, Mask exec, uint64_t modifiers, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, uint16_t literal,
                uint32_t *status) {
  constexpr uint64_t known =
      RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D;
  if (modifiers & ~known) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if constexpr (Multiply) {
    if (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B) {
      modifiers = (modifiers & ~RJ_INTERNAL_ARITH_ALU_HIGH_B) | RJ_INTERNAL_ARITH_ALU_HIGH_C;
    }
  }
  uint32_t words[sizeof(Mask) * 8];
  for (auto &word : words) {
    word = literal;
  }
  const uint32_t *constant = words;
  return Fma(flags, exec, modifiers, d, a, Multiply ? &constant : b, Multiply ? b : &constant,
             status);
}

} // namespace

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_fma_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_fma_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rj_internal_arith_v_fma_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b, c,
                                                 excp_flag_user);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmac_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user) {
  if (uint32_t(instruction_flags) &
      (RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // FMAC reads the same half of the accumulator that it writes.
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D) {
    instruction_flags |= RJ_INTERNAL_ARITH_ALU_HIGH_C;
  }
  return rj_internal_arith_v_fma_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b, d,
                                                 excp_flag_user);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmamk_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint16_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user) {
  return literal_fma<true, rj_internal_arith_v_fma_f16_w32_gfx1201>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmaak_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint16_t literal, uint32_t *excp_flag_user) {
  return literal_fma<false, rj_internal_arith_v_fma_f16_w32_gfx1201>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_fma_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return run_wave64(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_fma_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rj_internal_arith_v_fma_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b, c,
                                                 excp_flag_user);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmac_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           uint32_t *excp_flag_user) {
  if (uint32_t(instruction_flags) &
      (RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // FMAC reads the same half of the accumulator that it writes.
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D) {
    instruction_flags |= RJ_INTERNAL_ARITH_ALU_HIGH_C;
  }
  return rj_internal_arith_v_fma_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b, d,
                                                 excp_flag_user);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmamk_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint16_t literal,
                                            const uint32_t *const *b, uint32_t *excp_flag_user) {
  return literal_fma<true, rj_internal_arith_v_fma_f16_w64_gfx1201>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_fmaak_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint16_t literal, uint32_t *excp_flag_user) {
  return literal_fma<false, rj_internal_arith_v_fma_f16_w64_gfx1201>(
      flags, exec_mask, instruction_flags, d, a, b, literal, excp_flag_user);
}

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fma_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts) {
  return run<rocjitsu::arith::FmaOperands::Registers, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c, trapsts);
}

// Compute fused A*B+C for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fma_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *trapsts) {
  return run_wave64<rocjitsu::arith::FmaOperands::Registers, true>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmac_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                        [&](uint32_t exec_mask, const uint32_t *const *source) {
                                          return rj_internal_arith_v_fmac_f16_w32(
                                              flags, exec_mask, uint32_t(instruction_flags), d,
                                              source, b, trapsts);
                                        });
  }
  const uint32_t known =
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
      RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
      RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D;
  if (int error = rocjitsu::arith::validate(flags, instruction_flags & ~known,
                                            rocjitsu::arith::kFmaGuestFpFlags |
                                                RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }

  // FMAC reads the same destination half that it overwrites.
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D) {
    instruction_flags |= RJ_INTERNAL_ARITH_ALU_HIGH_C;
  }
  return run<rocjitsu::arith::FmaOperands::Registers, true>(flags, exec_mask, instruction_flags, d,
                                                            a, b, d, trapsts);
}

// Accumulate fused A*B into D for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmac_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, uint32_t *trapsts) {
  if ((instruction_flags >> 32) && !rocjitsu::arith::valid_dpp(instruction_flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint32_t known =
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
      RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
      RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D;
  if (int error = rocjitsu::arith::validate(flags, uint32_t(instruction_flags) & ~known,
                                            rocjitsu::arith::kFmaGuestFpFlags |
                                                RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }

  // FMAC reads the same destination half that it overwrites.
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D) {
    instruction_flags |= RJ_INTERNAL_ARITH_ALU_HIGH_C;
  }
  return run_wave64<rocjitsu::arith::FmaOperands::Registers, true>(
      flags, exec_mask, instruction_flags, d, a, b, d, trapsts);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmamk_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint16_t literal,
                                      const uint32_t *const *b, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<rocjitsu::arith::FmaOperands::MultiplyLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts, literal);
}

// Compute fused A*literal+B for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmamk_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint16_t literal,
                                      const uint32_t *const *b, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<rocjitsu::arith::FmaOperands::MultiplyLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts, literal);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmaak_f16_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint16_t literal, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<rocjitsu::arith::FmaOperands::AddLiteral, true>(flags, exec_mask, instruction_flags, d,
                                                             a, b, nullptr, trapsts, literal);
}

// Compute fused A*B+literal for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_fmaak_f16_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint16_t literal, uint32_t *trapsts) {
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<rocjitsu::arith::FmaOperands::AddLiteral, true>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts, literal);
}
