// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Whole-array dispatch for raw register-word transport; no CPU queries here.
#include "dispatch.h"

// Select a compiled copy implementation without exposing a vector-sized API.
void rj_internal_array_copy_u32(uint64_t cpu_flags, uint32_t *d, const uint32_t *s, int count,
                                uint32_t bits) {
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_copy_u32_x86_64_v4(d, s, count, bits);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_copy_u32_x86_64_v3(d, s, count, bits);
  }
#endif
  (void)level;
  return rj_array_copy_u32_baseline(d, s, count, bits);
}

// Clip element selection once, then publish only the selected words/bits.
void rj_internal_array_copy_masked_u32(uint64_t cpu_flags, uint32_t *d, const uint32_t *s,
                                       int count, uint64_t mask, uint32_t bits) {
  if (!mask) {
    return;
  }
  mask &= count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  if (!mask || !bits || d == s) {
    return;
  }
  // Overlap can feed an earlier write into a later source: retain index ordering.
  const uintptr_t destination = reinterpret_cast<uintptr_t>(d);
  const uintptr_t source = reinterpret_cast<uintptr_t>(s);
  const uintptr_t bytes = static_cast<uintptr_t>(count) * sizeof(uint32_t);
  if (destination < source + bytes && source < destination + bytes) {
    return rj_array_copy_masked_u32_baseline(d, s, count, mask, bits);
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_copy_masked_u32_x86_64_v4(d, s, count, mask, bits);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_copy_masked_u32_x86_64_v3(d, s, count, mask, bits);
  }
#endif
  (void)level;
  return rj_array_copy_masked_u32_baseline(d, s, count, mask, bits);
}
