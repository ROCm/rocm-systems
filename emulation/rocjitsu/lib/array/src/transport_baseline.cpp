// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Portable, bounded references for raw word copies and selected-bit publication.
#include "backends.h"
namespace rocjitsu::array::baseline {
#include "trailing.h"
} // namespace rocjitsu::array::baseline

// Copy and filter words; exact source/destination aliasing is allowed.
void rj_array_copy_u32_baseline(uint32_t *d, const uint32_t *s, int count, uint32_t bits) {
  for (int i = 0; i < count; ++i) {
    d[i] = s[i] & bits;
  }
}

// Access only selected elements, including on the read-modify-write path.
void rj_array_copy_masked_u32_baseline(uint32_t *d, const uint32_t *s, int count, uint64_t mask,
                                       uint32_t bits) {
  // Dense copies stream forward. Sparse copies visit selected bits in the same order.
  if (mask == (count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1)) {
    for (int i = 0; i < count; ++i) {
      d[i] = (d[i] & ~bits) | (s[i] & bits);
    }
    return;
  }
  for (; mask; mask &= mask - 1) {
    const int i = rocjitsu::array::baseline::trailing(mask);
    d[i] = (d[i] & ~bits) | (s[i] & bits);
  }
}
