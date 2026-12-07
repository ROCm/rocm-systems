// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 add/subtract/multiply, including packed forms and guest FP status and min/max selection.
// Operation selectors and backend declarations shared by dispatch and SIMD code.

#pragma once

#include "fp/binary.h"

#include <stdint.h>

namespace rocjitsu::arith {

// Numeric cores shared by the qualified Radeon entries and frozen CDNA5 bindings.
using HalfBinaryNumeric32 = int(uint64_t flags, uint32_t exec, uint64_t mode, uint32_t *const *d,
                                const uint32_t *const *a, const uint32_t *const *b,
                                uint32_t *status);
HalfBinaryNumeric32 gfx12_add_f16_w32_numeric;
HalfBinaryNumeric32 gfx12_sub_f16_w32_numeric;
HalfBinaryNumeric32 gfx12_subrev_f16_w32_numeric;
HalfBinaryNumeric32 gfx12_mul_f16_w32_numeric;
HalfBinaryNumeric32 gfx12_pk_add_f16_w32_numeric;
HalfBinaryNumeric32 gfx12_pk_mul_f16_w32_numeric;
using HalfBinaryNumeric64 = int(uint64_t flags, uint64_t exec, uint64_t mode, uint32_t *const *d,
                                const uint32_t *const *a, const uint32_t *const *b,
                                uint32_t *status);
HalfBinaryNumeric64 gfx12_add_f16_w64_numeric;
HalfBinaryNumeric64 gfx12_sub_f16_w64_numeric;
HalfBinaryNumeric64 gfx12_subrev_f16_w64_numeric;
HalfBinaryNumeric64 gfx12_mul_f16_w64_numeric;
HalfBinaryNumeric64 gfx12_pk_add_f16_w64_numeric;
HalfBinaryNumeric64 gfx12_pk_mul_f16_w64_numeric;

#if defined(RJ_ARITH_HAVE_X86_64_V4)
// Select FP16 operands with validated controls, preserving inactive lanes and unselected halves.
void selection_f16_x86_64_v4(Binary op, bool packed, uint64_t flags, uint32_t exec_mask,
                             uint32_t mode, uint32_t *d, const uint32_t *a, const uint32_t *b);
#endif

// Output stages inherited by CDNA Compatibility; RDNA uses unbounded-exponent tininess.
struct HalfOutputPolicy {
  bool rounded_tininess = false;
  bool scale_before_rounding = false;
  bool negative_invalid_qnan = false;
};

// Evaluate FP16 binary arithmetic. Preserve destination lanes outside exec_mask.
// exact preserves intermediate FP16 rounding; preserve_input_snan retains
// selected input NaN bits unless that result is clamped.
// Requires the named CPU features and validated instruction controls.
template <Binary Op, bool Packed = false>
void half_binary_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                           uint32_t *d, const uint32_t *a, const uint32_t *b, bool exact,
                           bool preserve_input_snan, HalfOutputPolicy output = {});

// Exact ordinary ADD/SUB/SUBREV/MUL and packed ADD/MUL without output modifiers. Accumulate
// active-lane causes in the existing AVX2 numeric pass. Special operands and exponent boundaries
// use scalar repair.
uint32_t half_binary_status_x86_64_v3(Binary op, uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                      uint32_t *d, const uint32_t *a, const uint32_t *b, bool rdna3,
                                      bool packed);

// Ordinary/packed arithmetic with guest rounding, requiring AVX-512-v4.
// Preserve inactive/unselected storage; Compatibility retains the inherited output stages.
template <Binary Op, bool Packed = false>
void half_binary_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                           uint32_t *d, const uint32_t *a, const uint32_t *b, bool exact,
                           bool preserve_input_snan, HalfOutputPolicy output = {});

} // namespace rocjitsu::arith
