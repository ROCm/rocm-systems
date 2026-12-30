// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU selection for finding a witness without materializing a temporary bitset.
#include "dispatch.h"

// Return the lowest witness bit from a compiled backend within the requested tier.
int64_t rj_internal_array_first_intersection_u64(uint64_t cpu_flags, const uint64_t *a,
                                                 const uint64_t *b, const uint64_t *excluded,
                                                 int count) {
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_first_intersection_x86_64_v4(a, b, excluded, count);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_first_intersection_x86_64_v3(a, b, excluded, count);
  }
#endif
  (void)level;
  return rj_array_first_intersection_baseline(a, b, excluded, count);
}

// Return the lowest witness bit from a compiled backend within the requested tier.
int64_t rj_internal_array_first_difference_u64(uint64_t cpu_flags, const uint64_t *a,
                                               const uint64_t *b, int count) {
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;

#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_first_difference_x86_64_v3(a, b, count);
  }
#endif
  (void)level;
  return rj_array_first_difference_baseline(a, b, count);
}
