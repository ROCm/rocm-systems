// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Raw word transport compiled only for x86-64-v3.
#include "backends.h"
#define RJ_ARRAY_DOMAIN x86_64_v3
#define RJ_ARRAY_BITS 256
#include "transport_simd.h"

// Specialize the common unfiltered copy without a per-vector bit-mask branch.
void rj_array_copy_u32_x86_64_v3(uint32_t *d, const uint32_t *s, int count, uint32_t bits) {
  if (bits == UINT32_MAX) {
    return rocjitsu::array::x86_64_v3::copy<false>(d, s, count, bits);
  }
  return rocjitsu::array::x86_64_v3::copy<true>(d, s, count, bits);
}

// Whole-element selection uses contiguous copy/merge; other masks access only selected words.
void rj_array_copy_masked_u32_x86_64_v3(uint32_t *d, const uint32_t *s, int count, uint64_t mask,
                                        uint32_t bits) {
  return rocjitsu::array::x86_64_v3::copy_selected(d, s, count, mask, bits);
}
