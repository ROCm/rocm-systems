// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Select whole-bitset dataflow updates without probing CPU features.
#include "dispatch.h"

// Keep the common fixed-size update in registers; all other lengths remain valid.
bool rj_internal_array_update_liveness_u64(uint64_t cpu_flags, uint64_t *live_in,
                                           uint64_t *live_out, const uint64_t *kill,
                                           const uint64_t *gen, const uint64_t *const *successors,
                                           int successor_count, int word_count) {
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (word_count == 35 && (cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_update_liveness_x86_64_v4(live_in, live_out, kill, gen, successors,
                                              successor_count);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (word_count == 35 && (cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_update_liveness_x86_64_v3(live_in, live_out, kill, gen, successors,
                                              successor_count);
  }
#endif
  (void)cpu_flags;
  return rj_array_update_liveness_baseline(live_in, live_out, kill, gen, successors,
                                           successor_count, word_count);
}
