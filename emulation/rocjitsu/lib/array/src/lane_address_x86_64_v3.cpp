// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Per-lane address kernels compiled only for x86-64-v3.
#include "backends.h"
#define RJ_ARRAY_DOMAIN x86_64_v3
#define RJ_ARRAY_BITS 256
#include "lane_address_simd.h"

void rj_array_lane_addresses_u32_x86_64_v3(uint64_t *destination, const uint32_t *offsets,
                                           int count, uint64_t mask, uint64_t bias) {
  return rocjitsu::array::x86_64_v3::lane_addresses_u32(destination, offsets, count, mask, bias);
}

void rj_array_lane_addresses_s32_x86_64_v3(uint64_t *destination, const uint32_t *offsets,
                                           int count, uint64_t mask, uint64_t bias,
                                           uint32_t scale) {
  if (scale == 1) {
    return rocjitsu::array::x86_64_v3::lane_addresses_s32<true>(destination, offsets, count, mask,
                                                                bias, scale);
  }
  return rocjitsu::array::x86_64_v3::lane_addresses_s32<false>(destination, offsets, count, mask,
                                                               bias, scale);
}

void rj_array_lane_addresses_u64_x86_64_v3(uint64_t *destination, const uint32_t *lo,
                                           const uint32_t *hi, int count, uint64_t mask,
                                           uint64_t bias) {
  return rocjitsu::array::x86_64_v3::lane_addresses_u64(destination, lo, hi, count, mask, bias);
}

uint64_t rj_array_lanes_in_window_u64_x86_64_v3(const uint64_t *addresses, int count, uint64_t mask,
                                                uint64_t keep, uint64_t base) {
  if (keep == UINT64_MAX) {
    return rocjitsu::array::x86_64_v3::lanes_in_window_u64<true>(addresses, count, mask, keep,
                                                                 base);
  }
  return rocjitsu::array::x86_64_v3::lanes_in_window_u64<false>(addresses, count, mask, keep, base);
}
