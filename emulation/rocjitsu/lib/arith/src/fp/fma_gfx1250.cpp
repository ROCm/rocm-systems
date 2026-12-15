// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/validation.h"
#include "fp/fma.h"
#include "rj_arith/detail/rj_arith_fp.h"

namespace {
template <auto Operation, typename Mask, typename... Args>
int gfx1250_fma(uint64_t flags, Mask exec_mask, Args... args) {
  using namespace rocjitsu::arith;
  // CDNA5 qualification is pending, so strict numerics are not promised (as for gfx1250 MUL).
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (reports_fp_status(flags)) {
    int error = Operation(without_fp_status(flags), Mask(0), args..., nullptr);
    return error ? error : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return Operation(flags, exec_mask, args..., nullptr);
}
} // namespace

int rj_internal_arith_v_fma_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *) {
  return gfx1250_fma<rocjitsu::arith::gfx12_fma_f16_w32_numeric>(flags, exec_mask,
                                                                 instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_fma_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *) {
  return gfx1250_fma<rocjitsu::arith::gfx12_fma_f16_w64_numeric>(flags, exec_mask,
                                                                 instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_fma_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fma_f32_w32_gfx12>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c);
}

int rj_internal_arith_v_fma_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fma_f32_w64_gfx12>(flags, exec_mask, instruction_flags, d,
                                                            a, b, c);
}

int rj_internal_arith_v_fmac_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fmac_f32_w32_gfx12>(flags, exec_mask, instruction_flags, d,
                                                             a, b);
}

int rj_internal_arith_v_fmac_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fmac_f32_w64_gfx12>(flags, exec_mask, instruction_flags, d,
                                                             a, b);
}

int rj_internal_arith_v_fmamk_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t literal,
                                              const uint32_t *const *b, uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fmamk_f32_w32_gfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, literal, b);
}

int rj_internal_arith_v_fmamk_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t literal,
                                              const uint32_t *const *b, uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fmamk_f32_w64_gfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, literal, b);
}

int rj_internal_arith_v_fmaak_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t literal, uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fmaak_f32_w32_gfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, b, literal);
}

int rj_internal_arith_v_fmaak_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t literal, uint32_t *) {
  return gfx1250_fma<rj_internal_arith_v_fmaak_f32_w64_gfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, b, literal);
}

int rj_internal_arith_v_pk_fma_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *) {
  return gfx1250_fma<rocjitsu::arith::gfx12_pk_fma_f16_w32_numeric>(flags, exec_mask,
                                                                    instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_pk_fma_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *) {
  return gfx1250_fma<rocjitsu::arith::gfx12_pk_fma_f16_w64_numeric>(flags, exec_mask,
                                                                    instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_pk_fmac_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *) {
  return gfx1250_fma<rocjitsu::arith::gfx12_pk_fmac_f16_w32_numeric>(flags, exec_mask,
                                                                     instruction_flags, d, a, b);
}

int rj_internal_arith_v_pk_fmac_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *) {
  return gfx1250_fma<rocjitsu::arith::gfx12_pk_fmac_f16_w64_numeric>(flags, exec_mask,
                                                                     instruction_flags, d, a, b);
}
