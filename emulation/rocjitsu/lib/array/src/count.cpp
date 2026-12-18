// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Runtime population-count selection, with no CPU detection on the call path.
#include "dispatch.h"

// Select the compiled implementation of count bits within the requested tier.
uint64_t rj_internal_array_count_bits_u64(uint64_t cpu_flags, const uint64_t *a, int count) {
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_ZEN4)
  if (level >= RJ_INTERNAL_CPU_X86_64_ZEN4) {
    return rj_array_count_bits_x86_64_zen4(a, count);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_count_bits_x86_64_v3(a, count);
  }
#endif
  (void)level;
  return rj_array_count_bits_baseline(a, count);
}
