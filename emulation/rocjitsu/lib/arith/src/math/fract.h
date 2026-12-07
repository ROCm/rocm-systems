// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FRACT backends shared by the validated arithmetic entry points.
#pragma once

#include <stdint.h>

namespace rocjitsu::arith {

// Numeric cores shared by the qualified Radeon entries and frozen CDNA5 bindings.
using FractNumeric32 = int(uint64_t flags, uint32_t exec, uint64_t mode, uint32_t *const *d,
                           const uint32_t *const *a, uint32_t *status);
FractNumeric32 gfx12_fract_f16_w32_numeric;
FractNumeric32 gfx12_fract_f32_w32_numeric;
using FractNumeric64 = int(uint64_t flags, uint64_t exec, uint64_t mode, uint32_t *const *d,
                           const uint32_t *const *a, uint32_t *status);
FractNumeric64 gfx12_fract_f16_w64_numeric;
FractNumeric64 gfx12_fract_f32_w64_numeric;

// Compute capped fractional parts with validated guest controls and the selected NaN policy.
// Preserve inactive lanes and aliased source and destination registers.
void fract_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
                     const uint32_t *const *a, bool quiet_snan);

// Compute selected numeric lanes and return their combined incremental causes.
uint32_t fract_f32_status_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                    const uint32_t *a);

uint32_t fract_f32_status_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                    const uint32_t *a);

uint32_t fract_f16_status_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                    const uint32_t *a);

uint32_t fract_f16_status_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                    const uint32_t *a);

} // namespace rocjitsu::arith
