// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx1250 dual-slot arithmetic delegates to the ordinary instruction models.
// The decoder owns pair staging and register-bank constraints. FP32 ADD-family
// and FMA slots keep the gfx12 model in strict bit_exact_nan, which the ordinary entries reject.

#include "common/validation.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_dual.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_integer.h"
#include "rj_arith/detail/rj_arith_register.h"

#include <stdint.h>

namespace {

// Reject modifiers absent from the slot encoding before evaluating arithmetic.
// Probe the ordinary instruction with empty EXEC to preserve its error precedence.
template <auto Function, typename... Args>
int execute(uint64_t flags, uint32_t exec_mask, uint64_t modifiers, uint64_t allowed_modifiers,
            Args... args) {
  if (modifiers & ~allowed_modifiers) {
    const int error = Function(flags, 0, 0, args...);
    return error ? error : RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return Function(flags, exec_mask, modifiers, args...);
}

// CDNA5 does not inherit RDNA4 FP status, so reject mode 3 after the gfx12 validation order
// and evaluate the shared numeric body without status storage.
int add_f64_numeric(uint64_t flags, uint32_t exec_mask, uint64_t modifiers, uint32_t *const *d,
                    const uint32_t *const *a, const uint32_t *const *b, uint32_t *) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    const int error = rj_internal_arith_v_add_f64_w32_gfx12(
        rocjitsu::arith::without_fp_status(flags), 0, modifiers, d, a, b, nullptr);
    if (error) {
      return error;
    }
    if (int error =
            rocjitsu::arith::limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN)) {
      return error;
    }
  }
  return rj_internal_arith_v_add_f64_w32_gfx12(flags, exec_mask, modifiers, d, a, b, nullptr);
}

} // namespace

// Add A and B for active lanes, preserving inactive destination words.
int rj_internal_arith_v_dual_add_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user) {
  return execute<add_f64_numeric>(flags, exec_mask, instruction_flags,
                                  RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a,
                                  b, excp_flag_user);
}

// Multiply A and B for active lanes, preserving inactive destination words.
int rj_internal_arith_v_dual_mul_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_mul_f64_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Select the numeric minimum of A and B for active lanes, preserving inactive destination words.
int rj_internal_arith_v_dual_min_num_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_min_num_f64_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Select the numeric maximum of A and B for active lanes, preserving inactive destination words.
int rj_internal_arith_v_dual_max_num_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *const *d,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_max_num_f64_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Compute fused A*B+C for active lanes, preserving inactive destination words.
int rj_internal_arith_v_dual_fma_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c,
                                                 uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_fma_f64_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C, d, a,
      b, c, excp_flag_user);
}

// Execute the decoded ADD slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_add_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_add_f32_w32_gfx12>(
        flags, exec_mask, instruction_flags,
        RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
  }
  return execute<rj_internal_arith_v_add_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded SUB slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_sub_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_sub_f32_w32_gfx12>(
        flags, exec_mask, instruction_flags,
        RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
  }
  return execute<rj_internal_arith_v_sub_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded SUBREV slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_subrev_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                    uint64_t instruction_flags, uint32_t *d,
                                                    const uint32_t *a, const uint32_t *b,
                                                    uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_subrev_f32_w32_gfx12>(
        flags, exec_mask, instruction_flags,
        RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
  }
  return execute<rj_internal_arith_v_subrev_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded MUL slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_mul_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_mul_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded MUL_DX9_ZERO slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                          uint64_t instruction_flags, uint32_t *d,
                                                          const uint32_t *a, const uint32_t *b,
                                                          uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded MIN_NUM slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_min_num_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_min_num_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded MAX_NUM slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_max_num_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t *excp_flag_user) {
  return execute<rj_internal_arith_v_max_num_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded FMAC slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_fmac_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_fmac_f32_w32_gfx12>(
        flags, exec_mask, instruction_flags,
        RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
  }
  return execute<rj_internal_arith_v_fmac_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, excp_flag_user);
}

// Execute the decoded FMA slot with guest FP controls and source negation.
int rj_internal_arith_v_dual_fma_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_fma_f32_w32_gfx12>(
        flags, exec_mask, instruction_flags,
        RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C, d,
        a, b, c, excp_flag_user);
  }
  return execute<rj_internal_arith_v_fma_f32_w32_gfx1250>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C, d, a,
      b, c, excp_flag_user);
}

// Execute the integer SUB_NC_U32 slot; no arithmetic modifiers are encoded.
int rj_internal_arith_v_dual_sub_nc_u32_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, const uint32_t *b) {
  return execute<rj_internal_arith_v_sub_nc_u32_w32>(flags, exec_mask, instruction_flags, 0, d, a,
                                                     b);
}

// Execute the integer LSHRREV_B32 slot; no arithmetic modifiers are encoded.
int rj_internal_arith_v_dual_lshrrev_b32_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b) {
  return execute<rj_internal_arith_v_lshrrev_b32_w32>(flags, exec_mask, instruction_flags, 0, d, a,
                                                      b);
}

// Execute the integer ASHRREV_I32 slot; no arithmetic modifiers are encoded.
int rj_internal_arith_v_dual_ashrrev_i32_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b) {
  return execute<rj_internal_arith_v_ashrrev_i32_w32>(flags, exec_mask, instruction_flags, 0, d, a,
                                                      b);
}

// Execute the integer MIN_I32 slot; no arithmetic modifiers are encoded.
int rj_internal_arith_v_dual_min_i32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                         const uint32_t *b) {
  return execute<rj_internal_arith_v_min_i32_w32>(flags, exec_mask, instruction_flags, 0, d, a, b);
}

// Execute the integer MAX_I32 slot; no arithmetic modifiers are encoded.
int rj_internal_arith_v_dual_max_i32_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                         const uint32_t *b) {
  return execute<rj_internal_arith_v_max_i32_w32>(flags, exec_mask, instruction_flags, 0, d, a, b);
}

// Evaluate BITOP3's encoded truth table with C=0, as specified for BITOP2.
int rj_internal_arith_v_dual_bitop2_b32_w32(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *a, const uint32_t *b) {
  const uint32_t zero[32] = {};
  const uint32_t *c = zero;
  return execute<rj_internal_arith_v_bitop3_b32_w32>(
      flags, exec_mask, instruction_flags, RJ_INTERNAL_ARITH_BITOP3_TABLE_MASK, d, a, b, c);
}

// Select words by condition after the VOPD3 source-sign flips.
int rj_internal_arith_v_dual_cndmask_b32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                     uint64_t instruction_flags, uint32_t *d,
                                                     const uint32_t *a, const uint32_t *b,
                                                     uint32_t condition) {
  return execute<rj_internal_arith_v_cndmask_b32_w32>(
      flags, exec_mask, instruction_flags,
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B, d, a, b, condition);
}

int rj_internal_arith_v_dual_fmaak_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *d,
                                                   const uint32_t *a, const uint32_t *b,
                                                   uint32_t literal, uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_fmaak_f32_w32_gfx12>(flags, exec_mask, instruction_flags, 0,
                                                            d, a, b, literal, excp_flag_user);
  }
  return execute<rj_internal_arith_v_fmaak_f32_w32_gfx1250>(flags, exec_mask, instruction_flags, 0,
                                                            d, a, b, literal, excp_flag_user);
}

int rj_internal_arith_v_dual_fmamk_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *d,
                                                   const uint32_t *a, uint32_t literal,
                                                   const uint32_t *b, uint32_t *excp_flag_user) {
  if (rocjitsu::arith::is_exact(flags) &&
      !((flags & RJ_INTERNAL_ARITH_STRICT) && rocjitsu::arith::reports_fp_status(flags))) {
    flags = rocjitsu::arith::without_fp_status(flags);
    return execute<rj_internal_arith_v_fmamk_f32_w32_gfx12>(flags, exec_mask, instruction_flags, 0,
                                                            d, a, literal, b, excp_flag_user);
  }
  return execute<rj_internal_arith_v_fmamk_f32_w32_gfx1250>(flags, exec_mask, instruction_flags, 0,
                                                            d, a, literal, b, excp_flag_user);
}
