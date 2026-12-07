// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Conversions between FP32 and signed/unsigned 32-bit integers.
// Operation selectors and AVX2/AVX-512 backend declarations.

#pragma once

#include <stdint.h>

namespace rocjitsu::arith {

enum class Conversion32 {
  SignedToFloat,
  UnsignedToFloat,
  FloatToSigned,
  FloatToUnsigned,
  Nearest,
  Floor
};

// Convert FP32 and 32-bit integers. Preserve destination lanes outside exec_mask.
// When fp_status is non-null, accumulate unsuppressed active-lane causes into *fp_status.
// Requires the named CPU features and validated instruction controls.
template <Conversion32 Op>
void conversion32_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, uint32_t *fp_status = nullptr);

// Convert FP32 and 32-bit integers. Preserve destination lanes outside exec_mask.
// When fp_status is non-null, accumulate unsuppressed active-lane causes into *fp_status.
// Requires the named CPU features and validated instruction controls.
template <Conversion32 Op>
void conversion32_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, uint32_t *fp_status = nullptr);

} // namespace rocjitsu::arith
