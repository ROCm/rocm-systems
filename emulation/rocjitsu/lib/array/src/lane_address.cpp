// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Baseline validation and runtime selection for per-lane address calculations.
#include "dispatch.h"

namespace {
inline uint64_t clip_lane_mask(int count, uint64_t mask) {
  if (count <= 0 || !mask) {
    return 0;
  }
  return mask & (count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1);
}
} // namespace

// Clip element selection once, then compute unsigned 32-bit lane offsets.
void rj_internal_array_lane_addresses_u32(uint64_t cpu_flags, uint64_t *destination,
                                          const uint32_t *offsets, int count, uint64_t element_mask,
                                          uint64_t bias) {
  const uint64_t mask = clip_lane_mask(count, element_mask);
  if (!mask) {
    return;
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_lane_addresses_u32_x86_64_v4(destination, offsets, count, mask, bias);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_lane_addresses_u32_x86_64_v3(destination, offsets, count, mask, bias);
  }
#endif
  (void)level;
  return rj_array_lane_addresses_u32_baseline(destination, offsets, count, mask, bias);
}

// Clip element selection once, then compute signed scaled 32-bit lane offsets.
void rj_internal_array_lane_addresses_s32(uint64_t cpu_flags, uint64_t *destination,
                                          const uint32_t *offsets, int count, uint64_t element_mask,
                                          uint64_t bias, uint32_t scale) {
  const uint64_t mask = clip_lane_mask(count, element_mask);
  if (!mask) {
    return;
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_lane_addresses_s32_x86_64_v4(destination, offsets, count, mask, bias, scale);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_lane_addresses_s32_x86_64_v3(destination, offsets, count, mask, bias, scale);
  }
#endif
  (void)level;
  return rj_array_lane_addresses_s32_baseline(destination, offsets, count, mask, bias, scale);
}

// Clip element selection once, then combine 32-bit lo/hi lane pairs with bias.
void rj_internal_array_lane_addresses_u64(uint64_t cpu_flags, uint64_t *destination,
                                          const uint32_t *lo, const uint32_t *hi, int count,
                                          uint64_t element_mask, uint64_t bias) {
  const uint64_t mask = clip_lane_mask(count, element_mask);
  if (!mask) {
    return;
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_lane_addresses_u64_x86_64_v4(destination, lo, hi, count, mask, bias);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_lane_addresses_u64_x86_64_v3(destination, lo, hi, count, mask, bias);
  }
#endif
  (void)level;
  return rj_array_lane_addresses_u64_baseline(destination, lo, hi, count, mask, bias);
}

// Clip element selection once, then filter selected lanes inside the 4 GiB window.
uint64_t rj_internal_array_lanes_in_window_u64(uint64_t cpu_flags, const uint64_t *addresses,
                                               int count, uint64_t element_mask, uint64_t keep,
                                               uint64_t base) {
  const uint64_t mask = clip_lane_mask(count, element_mask);
  if (!mask) {
    return 0;
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_lanes_in_window_u64_x86_64_v4(addresses, count, mask, keep, base);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_lanes_in_window_u64_x86_64_v3(addresses, count, mask, keep, base);
  }
#endif
  (void)level;
  return rj_array_lanes_in_window_u64_baseline(addresses, count, mask, keep, base);
}
