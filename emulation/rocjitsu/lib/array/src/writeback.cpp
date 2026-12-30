// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Lane-major writeback dispatch; no CPU queries here.
#include "dispatch.h"

void rj_internal_array_writeback_lanes(uint64_t cpu_flags, uint32_t format,
                                       uint32_t *const *destinations, const uint8_t *source,
                                       int count, uint64_t element_mask, uint32_t flags) {
  if (count <= 0 || !element_mask) {
    return;
  }
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  element_mask &= full;
  if (!element_mask) {
    return;
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_writeback_lanes_x86_64_v4(format, destinations, source, count, element_mask,
                                              flags);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_writeback_lanes_x86_64_v3(format, destinations, source, count, element_mask,
                                              flags);
  }
#endif
  (void)level;
  return rj_array_writeback_lanes_baseline(format, destinations, source, count, element_mask,
                                           flags);
}

void rj_internal_array_gather_b128(uint64_t cpu_flags, uint32_t *const *destinations,
                                   const uint8_t *source, const uint64_t *offsets, int count) {
  if (count <= 0) {
    return;
  }
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (count % 8 == 0 && (cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_gather_b128_x86_64_v3(destinations, source, offsets, count);
  }
#endif
  (void)cpu_flags;
  rj_array_gather_b128_baseline(destinations, source, offsets, count);
}
