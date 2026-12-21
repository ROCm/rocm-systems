// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Restrict host capabilities to the arithmetic backends present in this build.
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

// Select the highest compiled arithmetic tier within the detected/requested cap.
uint64_t rj_internal_arith_limit_cpu_flags(uint64_t detected_flags, uint64_t max_level) {
  const uint64_t detected_level = detected_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
  [[maybe_unused]] const uint64_t limit = detected_level < max_level ? detected_level : max_level;
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16) || defined(RJ_ARITH_HAVE_AVX512VNNI)
  if (limit >= RJ_INTERNAL_CPU_X86_64_ZEN4) {
    return detected_flags;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (limit >= RJ_INTERNAL_CPU_X86_64_V4) {
    return RJ_INTERNAL_CPU_X86_64_V4;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (limit >= RJ_INTERNAL_CPU_X86_64_V3) {
    return RJ_INTERNAL_CPU_X86_64_V3;
  }
#endif
  return RJ_INTERNAL_CPU_BASELINE;
}
