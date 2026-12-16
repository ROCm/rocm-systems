// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Select the free-bit-run search without CPU probing or storage conversions.
#include "dispatch.h"

// Select a word-parallel search; the result is a logical bit index.
int64_t rj_internal_array_find_zero_run_u64(uint64_t cpu_flags, const uint64_t *words,
                                            int bit_count, int search_start, int length,
                                            int alignment) {
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if ((cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_find_zero_run_x86_64_v4(words, bit_count, search_start, length, alignment);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if ((cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_find_zero_run_x86_64_v3(words, bit_count, search_start, length, alignment);
  }
#endif
  (void)cpu_flags;
  return rj_array_find_zero_run_baseline(words, bit_count, search_start, length, alignment);
}
