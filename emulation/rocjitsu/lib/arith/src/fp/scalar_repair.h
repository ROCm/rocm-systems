// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Baseline-ISA FMA and division repair entry points for target-specific SIMD backends.
// Keep scalar model definitions out of SIMD translation units so linker
// COMDAT selection cannot redirect baseline calls to a higher ISA.

#pragma once

#include "fp/binary.h"
#include "fp/mixed_fma.h"

#include <stdint.h>

namespace rocjitsu::arith {

// Return one FP32 FMA lane under validated instruction and guest controls.
uint32_t repair_fma_f32(uint32_t a, uint32_t b, uint32_t c, uint64_t flags,
                        uint32_t instruction_flags, bool rdna3, bool dx9_zero);

// Classify an exceptional FP32 FMA lane while the SIMD backend retains the other lanes.
uint32_t repair_fma_f32_status(uint32_t a, uint32_t b, uint32_t c, uint64_t flags,
                               uint32_t modifiers);

// Evaluate a single exceptional FP32 binary lane, preserving guest NaN, rounding and status rules.
uint32_t repair_binary_f32(Binary op, uint32_t a, uint32_t b, uint64_t flags, uint32_t mode,
                           bool rdna3, uint32_t &causes);

// Return one selected FP16 FMA lane, accumulating status when requested.
uint16_t repair_fma_f16(uint16_t a, uint16_t b, uint16_t c, uint64_t flags,
                        uint32_t instruction_flags, bool rdna3, uint32_t *status = nullptr);

// Repair one mixed FMA lane from raw operands, preserving the unselected D half.
uint32_t repair_mixed_fma(MixedFma destination, bool rdna3, uint64_t flags,
                          uint32_t instruction_flags, uint32_t a, uint32_t b, uint32_t c,
                          uint32_t d);

// Return the mixed-half model's NaN/infinity result for decoded FP32 inputs.
uint16_t repair_mixed_special(uint32_t a, uint32_t b, uint32_t c);

// Return one DIV_SCALE lane from raw operands under validated instruction and guest controls.
uint32_t repair_div_scale_f32(uint32_t a, uint32_t b, uint32_t c, uint32_t instruction_flags,
                              bool quiet_nan, uint64_t flags);
uint64_t repair_div_scale_f64(uint64_t a, uint64_t b, uint64_t c, uint32_t instruction_flags,
                              bool quiet_nan, uint64_t flags);

} // namespace rocjitsu::arith
