// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Host-supported requests; dispatch witnesses separately verify compiled fallbacks.
#pragma once
#include <rj_cpu/rj_cpu.h>
#include <vector>

namespace array_test {
// Query once and enumerate named levels, independently of future feature bits.
inline const std::vector<uint64_t> &levels() {
  static const auto result = [] {
    const uint64_t host = rj_internal_cpu_init_flags(nullptr) & RJ_INTERNAL_CPU_LEVEL_MASK;
    std::vector<uint64_t> result;
    for (uint64_t level : {RJ_INTERNAL_CPU_BASELINE, RJ_INTERNAL_CPU_X86_64_V3,
                           RJ_INTERNAL_CPU_X86_64_V4, RJ_INTERNAL_CPU_X86_64_ZEN4}) {
      if (level > host) {
        break;
      }
      result.push_back(level);
    }
    return result;
  }();
  return result;
}
} // namespace array_test
