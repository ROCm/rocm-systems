// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 unary math, integral rounding, and special-value policies.
// Internal helpers shared by instruction implementations; not part of the public C API.

#pragma once

#include "math/unary.h"

#include <stdint.h>

namespace rocjitsu::arith {

// CDNA callers retain the original numeric-only SQRT policy and validation order.
int cdna_sqrt_f16_w32(uint64_t flags, uint32_t mask, uint64_t mode, uint32_t *const *d,
                      const uint32_t *const *a, uint32_t *status);
int cdna_sqrt_f16_w64(uint64_t flags, uint64_t mask, uint64_t mode, uint32_t *const *d,
                      const uint32_t *const *a, uint32_t *status);

// RCP/RSQ/SQRT use the captured FP32 approximation followed by half narrowing.
template <Unary Op>
constexpr bool half_unary_rcp_rsq_sqrt = Op == Unary::Rcp || Op == Unary::Rsq || Op == Unary::Sqrt;

// Loose FP16 unary arithmetic through FP32, with half selection and modifiers.
// Preserve inactive lanes and the unselected half; D may alias A.
// FractRounding retains the inherited rounded FRACT model; other callers keep Loose arithmetic.
// Requires AVX2 and validated instruction controls.
template <Unary Op, bool GuestDenormals = true, bool FractRounding = false>
void half_unary_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                          const uint32_t *a);

// Loose FP16 roots and EXP/LOG through FP32 SIMD, with selected halves and modifiers.
// Requires v4 and validated controls; preserve inactive lanes and permit D/A overlap.
template <Unary Op>
void half_unary_loose_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                const uint32_t *a);

// Exact FP16 RCP/RSQ/SQRT/EXP/LOG through native FP32 SIMD, with exact
// special-value handling and half narrowing. TRANS ignores guest ROUND, so the
// callers clear it before dispatch. Preserve inactive lanes and the unselected
// half; D may alias A. Requires validated instruction controls.
template <Unary Op>
void half_trans_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                const uint32_t *a, bool quiet_snan);

template <Unary Op>
void half_trans_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                const uint32_t *a, bool quiet_snan);

// Exact FP16 TRUNC/CEIL/FLOOR/RNDNE/FREXP_MANT/FRACT, with half selection and modifiers.
// Preserve inactive lanes and the unselected half; D may alias A.
// Requires x86-64-v4 and validated instruction controls.
template <Unary Op>
void half_unary_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                const uint32_t *a);

} // namespace rocjitsu::arith
