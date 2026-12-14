// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Portable, bounded references for per-lane address calculation and window tests.
#include "backends.h"

namespace rocjitsu::array::baseline {
#include "trailing.h"

static inline uint64_t full_mask(int count) {
  return count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
}
} // namespace rocjitsu::array::baseline

// Compute bias + zero-extended offsets[i] for selected lanes only.
void rj_array_lane_addresses_u32_baseline(uint64_t *destination, const uint32_t *offsets, int count,
                                          uint64_t mask, uint64_t bias) {
  if (mask == rocjitsu::array::baseline::full_mask(count)) {
    for (int i = 0; i < count; ++i) {
      destination[i] = bias + offsets[i];
    }
    return;
  }
  for (; mask; mask &= mask - 1) {
    const int i = rocjitsu::array::baseline::trailing(mask);
    destination[i] = bias + offsets[i];
  }
}

// Compute bias + int64(int32(offsets[i])) * scale for selected lanes only.
void rj_array_lane_addresses_s32_baseline(uint64_t *destination, const uint32_t *offsets, int count,
                                          uint64_t mask, uint64_t bias, uint32_t scale) {
  const int64_t factor = static_cast<int64_t>(scale);
  if (mask == rocjitsu::array::baseline::full_mask(count)) {
    for (int i = 0; i < count; ++i) {
      const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(offsets[i])) * factor;
      destination[i] = bias + static_cast<uint64_t>(offset);
    }
    return;
  }
  for (; mask; mask &= mask - 1) {
    const int i = rocjitsu::array::baseline::trailing(mask);
    const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(offsets[i])) * factor;
    destination[i] = bias + static_cast<uint64_t>(offset);
  }
}

// Compute bias + ((uint64(hi[i]) << 32) | lo[i]) for selected lanes only.
void rj_array_lane_addresses_u64_baseline(uint64_t *destination, const uint32_t *lo,
                                          const uint32_t *hi, int count, uint64_t mask,
                                          uint64_t bias) {
  if (mask == rocjitsu::array::baseline::full_mask(count)) {
    for (int i = 0; i < count; ++i) {
      destination[i] = bias + ((uint64_t{hi[i]} << 32) | lo[i]);
    }
    return;
  }
  for (; mask; mask &= mask - 1) {
    const int i = rocjitsu::array::baseline::trailing(mask);
    destination[i] = bias + ((uint64_t{hi[i]} << 32) | lo[i]);
  }
}

// Test selected lanes against the 4 GiB window without touching inactive lanes.
uint64_t rj_array_lanes_in_window_u64_baseline(const uint64_t *addresses, int count, uint64_t mask,
                                               uint64_t keep, uint64_t base) {
  uint64_t hits = 0;
  if (mask == rocjitsu::array::baseline::full_mask(count)) {
    for (int i = 0; i < count; ++i) {
      hits |= static_cast<uint64_t>((((addresses[i] & keep) - base) >> 32) == 0) << i;
    }
    return hits;
  }
  for (; mask; mask &= mask - 1) {
    const int i = rocjitsu::array::baseline::trailing(mask);
    hits |= static_cast<uint64_t>((((addresses[i] & keep) - base) >> 32) == 0) << i;
  }
  return hits;
}
