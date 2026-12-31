// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16/FP32 narrowing to FP8/BF8 with nearest or seeded stochastic rounding.
// AVX2 and AVX-512 backend declarations for dispatch.

#pragma once

#include <stdint.h>

namespace rocjitsu::arith {

// Numeric policies inherited from rocjitsu; Gfx950 and Fnuz add CDNA4 and MI300X output-denormal
// flushing. Gfx1250 rounds like Gfx12, but FP16_OVFL also saturates infinities, and FP16 sources
// honor flush_in and round stochastically at FP16 width (only the seed's top bits count). Every
// policy preserves destination bits outside the selected byte or half. Gfx1250 follows Gfx950 so
// the shared RDNA rules stay one range check.
enum class Fp8NarrowPolicy { Gfx12, Gfx950, Gfx1250, Fnuz, Ocp, E5M3 };

// Narrow FP16/FP32 to FP8/BF8. Preserve destination lanes outside exec_mask.
// Half selects FP16 inputs: packed forms read both halves of A and ignore B;
// stochastic forms read the selected A half and seed B; flush_in zeroes FP16 subnormal sources.
// Requires validated controls.
template <bool Bf8, bool Stochastic, bool Half = false>
void fp8_narrow_x86_64_v3(uint32_t exec_mask, uint32_t mode, bool saturate, uint32_t *d,
                          const uint32_t *a, const uint32_t *b, Fp8NarrowPolicy policy,
                          bool flush_out = false, bool flush_in = false);

// Narrow FP16/FP32 to FP8/BF8. Preserve destination lanes outside exec_mask.
// Half selects FP16 inputs: packed forms read both halves of A and ignore B;
// stochastic forms read the selected A half and seed B; flush_in zeroes FP16 subnormal sources.
// Requires validated controls.
template <bool Bf8, bool Stochastic, bool Half = false, bool Gfx12PackedFp8 = false>
void fp8_narrow_x86_64_v4(uint32_t exec_mask, uint32_t mode, bool saturate, uint32_t *d,
                          const uint32_t *a, const uint32_t *b, Fp8NarrowPolicy policy,
                          bool flush_out = false, bool flush_in = false);

} // namespace rocjitsu::arith
