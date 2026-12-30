// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Baseline validation and runtime selection for the bounded stride scan.
#include "dispatch.h"

// Limit the scan to representable addresses. Only a possible wrap needs division.
int rj_internal_array_strided_prefix_u64(uint64_t cpu_flags, const uint64_t *values, int count,
                                         uint32_t stride) {
  if (count <= 1) {
    return count;
  }
  // Short spans cost less to scan here than to dispatch to a wider kernel.
  if (count < 8) {
    for (int i = 1; i < count; ++i) {
      if (values[i - 1] > UINT64_MAX - stride || values[i] != values[i - 1] + stride) {
        return i;
      }
    }
    return count;
  }
  const uint64_t extent = uint64_t(count - 1) * stride;
  if (values[0] > UINT64_MAX - extent) {
    count = 1 + static_cast<int>((UINT64_MAX - values[0]) / stride);
  }
  const uint64_t level = cpu_flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    return rj_array_stride_x86_64_v4(values, count, stride);
  }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    return rj_array_stride_x86_64_v3(values, count, stride);
  }
#endif
  (void)level;
  return rj_array_stride_baseline(values, count, stride);
}
