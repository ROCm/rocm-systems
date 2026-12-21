// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 three-input minimum, maximum, median, and combined selections, ordinary and packed.
// SIMD backend declarations; instruction policy is shared in minmax.h.

#pragma once

#include "fp/minmax.h"

#include <stdint.h>

namespace rocjitsu::arith {

// Select among three FP16 values. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <Minmax3 Op>
void half_minmax3_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, const uint32_t *b, const uint32_t *c);

// Evaluate packed FP16 ternary min/max directly on 16-bit halfwords, preserving inactive lanes.
// canonical_nan replaces every NaN result with the quiet default before clamping.
// lanes is the guest wave size, 32 or 64; d, a, b, and c hold that many words.
#if defined(RJ_ARITH_HAVE_X86_64_V4)
void packed_minmax3_f16_x86_64_v4(bool maximum, bool propagate, bool canonical_nan, int lanes,
                                  uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *d,
                                  const uint32_t *a, const uint32_t *b, const uint32_t *c);
#endif

#if defined(RJ_ARITH_HAVE_X86_64_V3)
void packed_minmax3_f16_x86_64_v3(bool maximum, bool propagate, bool canonical_nan, int lanes,
                                  uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *d,
                                  const uint32_t *a, const uint32_t *b, const uint32_t *c);
#endif

} // namespace rocjitsu::arith
