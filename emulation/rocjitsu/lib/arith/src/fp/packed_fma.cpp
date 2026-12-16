// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Packed FP16 FMA/FMAC with independent low/high operand selectors.
// Owns public entry points and their validation/dispatch policy.

#include "fp/packed_fma.h"
#include "common/alu.h"
#include "common/packed_alu.h"
#include "common/sdwa_output.h"
#include "common/validation.h"
#include "fp/fma.h"
#include "fp/half_fma_scalar.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
static const uint64_t fp_flags = rocjitsu::arith::kFmaGuestFpFlags;

// Evaluate paired FP16 fused multiply-adds for the selected lanes. Reject invalid controls
// before changing outputs.
template <bool Rdna3, bool Accumulate = false, bool Cdna = false>
int run(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
        uint32_t *excp_flag_user) {
  bool report = rocjitsu::arith::reports_fp_status(flags);
  // Promoted FMAC applies ordinary ABS/NEG/CLAMP to both halves; packed FMA
  // instead has independent per-half negation and selectors.
  constexpr uint32_t packed_modifiers =
      RJ_INTERNAL_ARITH_PK_NEG_LO_A | RJ_INTERNAL_ARITH_PK_NEG_LO_B |
      RJ_INTERNAL_ARITH_PK_NEG_LO_C | RJ_INTERNAL_ARITH_PK_NEG_HI_A |
      RJ_INTERNAL_ARITH_PK_NEG_HI_B | RJ_INTERNAL_ARITH_PK_NEG_HI_C | RJ_INTERNAL_ARITH_PK_CLAMP |
      RJ_INTERNAL_ARITH_PK_LO_A_HIGH | RJ_INTERNAL_ARITH_PK_LO_B_HIGH |
      RJ_INTERNAL_ARITH_PK_LO_C_HIGH | RJ_INTERNAL_ARITH_PK_HI_A_LOW |
      RJ_INTERNAL_ARITH_PK_HI_B_LOW | RJ_INTERNAL_ARITH_PK_HI_C_LOW;
  constexpr uint32_t fmac_modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                      RJ_INTERNAL_ARITH_ALU_CLAMP;
  constexpr uint32_t allowed =
      (Accumulate ? fmac_modifiers : packed_modifiers) |
      (Cdna ? RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_SDWA : 0);
  if (int error =
          rocjitsu::arith::validate(flags, instruction_flags & ~allowed,
                                    fp_flags | (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if constexpr (Cdna) {
    static_assert(Rdna3 && Accumulate);
    instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  }
  if (report && rocjitsu::arith::half_fma_reporting_unsupported(flags, Rdna3)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (!Rdna3 && rocjitsu::arith::missing_fp_status(flags, exec_mask, excp_flag_user)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  // Loose uses host nearest rounding.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  uint32_t modes[2];
  if constexpr (Accumulate) {
    modes[0] = instruction_flags;
    modes[1] = modes[0] | RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
               RJ_INTERNAL_ARITH_ALU_HIGH_C;
  } else {
    modes[0] = rocjitsu::arith::packed_half_instruction_flags(instruction_flags, false);
    modes[1] = rocjitsu::arith::packed_half_instruction_flags(instruction_flags, true);
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if ((rocjitsu::arith::is_exact(flags) || (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::packed_fma_exact_x86_64_v4(flags, exec_mask, modes, d[0], a[0], b[0], c[0],
                                                excp_flag_user, Rdna3);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if ((rocjitsu::arith::is_exact(flags) || (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK)) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3) &&
      rocjitsu::arith::packed_fma_exact_x86_64_v3(flags, exec_mask, modes, d[0], a[0], b[0], c[0],
                                                  excp_flag_user, Rdna3)) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!rocjitsu::arith::is_exact(flags) && !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::packed_fma_x86_64_v4<Accumulate>(flags, exec_mask, instruction_flags, d[0],
                                                      a[0], b[0], c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  bool exact = rocjitsu::arith::is_exact(flags);
  if (!exact && !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::packed_fma_x86_64_v3<Accumulate>(flags, exec_mask, instruction_flags, d[0],
                                                      a[0], b[0], c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  const auto output = rocjitsu::arith::sdwa_output_policy(flags, instruction_flags);
  uint32_t exceptions = 0;
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] = 0;
    for (int half = 0; half < 2; ++half) {
      uint32_t m = modes[half] & ~RJ_INTERNAL_ARITH_ALU_SDWA;
      uint16_t x = uint16_t(a[0][lane] >> (m & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
      uint16_t y = uint16_t(b[0][lane] >> (m & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0));
      uint16_t z = uint16_t(c[0][lane] >> (m & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0));
      result[lane] |=
          uint32_t(rocjitsu::arith::half_fma_value<Rdna3>(
              x, y, z, m, flags, report && ((exec_mask >> lane) & 1) ? &exceptions : nullptr))
          << (16 * half);
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) {
      result[lane] = rocjitsu::arith::sdwa_finalize_packed_f16(result[lane], output);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate paired FP16 fused multiply-adds for Wave64. Reject invalid controls before changing
// outputs.
template <bool Rdna3, bool Accumulate = false, bool Cdna = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint32_t *excp_flag_user) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = run<Rdna3, Accumulate, Cdna>(flags, 0, instruction_flags, nullptr, nullptr,
                                               nullptr, nullptr, excp_flag_user)) {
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
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32, *z = c[0] + half * 32;
    if (int error = run<Rdna3, Accumulate, Cdna>(flags, uint32_t(exec_mask >> (half * 32)),
                                                 instruction_flags, &dest, &x, &y, &z,
                                                 report ? &exceptions : nullptr)) {
      return error;
    }
  }
  // Delay the scalar output so it may alias any source, including the upper half.
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// The public promoted FMAC form applies each source sign modifier to both components.
// DPP compact FMAC has independent low/high signs and its own lane-routing contract.
template <auto Fma, auto Compact, typename Mask>
int gfx12_accumulate(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                     const uint32_t *const *a, const uint32_t *const *b, uint32_t *status) {
  if (!mode || mode >> 32) {
    return Compact(flags, exec, mode, d, a, b, status);
  }
  constexpr uint32_t allowed = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                               RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                               RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (mode & ~allowed) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint32_t signs = mode & (RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B);
  const uint32_t packed = signs | (signs << 3) |
                          ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) ? RJ_INTERNAL_ARITH_PK_CLAMP : 0u);
  if (!(mode & (RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B))) {
    return Fma(flags, exec, packed, d, a, b, d, status);
  }
  if (rocjitsu::arith::missing_fp_status(flags, exec, status)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = Fma(flags, Mask{0}, packed, nullptr, nullptr, nullptr, nullptr, status)) {
    return error;
  }
  if (!exec) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t x[sizeof(Mask) * 8]{}, y[sizeof(Mask) * 8]{};
  const uint32_t xmask = (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) ? 0x7fff7fffu : ~0u;
  const uint32_t ymask = (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) ? 0x7fff7fffu : ~0u;
  for (Mask lanes = exec; lanes; lanes &= lanes - 1) {
    const unsigned lane = __builtin_ctzll(lanes);
    x[lane] = a[0][lane] & xmask;
    y[lane] = b[0][lane] & ymask;
  }
  const uint32_t *xp = x, *yp = y;
  return Fma(flags, exec, packed, d, &xp, &yp, d, status);
}

} // namespace

// Compute fused A*B+C with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_fma_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<false>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_pk_fma_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rj_internal_arith_v_pk_fma_f16_w32_gfx1201(flags, exec_mask, instruction_flags, d, a, b, c,
                                                    excp_flag_user);
}

// Accumulate fused A*B into D with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_fmac_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<false, true>(flags, exec_mask, instruction_flags, d, a, b, d, excp_flag_user);
}

int rj_internal_arith_v_pk_fmac_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return gfx12_accumulate<rj_internal_arith_v_pk_fma_f16_w32_gfx1201,
                          rj_internal_arith_v_pk_fmac_f16_w32_gfx1201>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Compute fused A*B+C with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_fma_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<false>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_pk_fma_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *excp_flag_user) {
  return rj_internal_arith_v_pk_fma_f16_w64_gfx1201(flags, exec_mask, instruction_flags, d, a, b, c,
                                                    excp_flag_user);
}

// Accumulate fused A*B into D with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rocjitsu::arith::gfx12_pk_fmac_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<false, true>(flags, exec_mask, instruction_flags, d, a, b, d, excp_flag_user);
}

int rj_internal_arith_v_pk_fmac_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return gfx12_accumulate<rj_internal_arith_v_pk_fma_f16_w64_gfx1201,
                          rj_internal_arith_v_pk_fmac_f16_w64_gfx1201>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Compute fused A*B+C with packed elements for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_pk_fma_f16_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Accumulate fused A*B into D with packed elements for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_pk_fmac_f16_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<true, true>(flags, exec_mask, instruction_flags, d, a, b, d, trapsts);
}

// Compute fused A*B+C with packed elements for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_pk_fma_f16_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Accumulate fused A*B into D with packed elements for selected lanes.
// Return errors before changing outputs; required FP-status reporting is unsupported.
int rj_internal_arith_v_pk_fmac_f16_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<true, true>(flags, exec_mask, instruction_flags, d, a, b, d, trapsts);
}

// Accumulate packed halves with gfx942/gfx950 MODE-gated OMOD.
// Required FP-status reporting is unsupported; errors preserve all outputs.
int rj_internal_arith_v_pk_fmac_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<true, true, true>(flags, exec_mask, instruction_flags, d, a, b, d, trapsts);
}

// Accumulate packed halves with gfx942/gfx950 MODE-gated OMOD.
// Required FP-status reporting is unsupported; errors preserve all outputs.
int rj_internal_arith_v_pk_fmac_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<true, true, true>(flags, exec_mask, instruction_flags, d, a, b, d, trapsts);
}

int rj_internal_arith_v_pk_fma_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts) {
  return rj_internal_arith_v_pk_fma_f16_w32(flags, exec_mask, instruction_flags, d, a, b, c,
                                            trapsts);
}

int rj_internal_arith_v_pk_fma_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts) {
  return rj_internal_arith_v_pk_fma_f16_w64(flags, exec_mask, instruction_flags, d, a, b, c,
                                            trapsts);
}

int rj_internal_arith_v_pk_fmac_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  const bool requested_mode2 =
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = run<true, true, true>(flags, 0, uint32_t(instruction_flags), nullptr, nullptr,
                                        nullptr, nullptr, trapsts)) {
    return error;
  }
  if (requested_mode2 && (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return run<true, true, true>(flags, exec_mask, uint32_t(instruction_flags), d, a, b, d, trapsts);
}

int rj_internal_arith_v_pk_fmac_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  const bool requested_mode2 =
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = run<true, true, true>(flags, 0, uint32_t(instruction_flags), nullptr, nullptr,
                                        nullptr, nullptr, trapsts)) {
    return error;
  }
  if (requested_mode2 && (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return run_wave64<true, true, true>(flags, exec_mask, uint32_t(instruction_flags), d, a, b, d,
                                      trapsts);
}
