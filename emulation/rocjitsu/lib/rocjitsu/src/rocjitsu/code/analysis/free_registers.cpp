// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/free_registers.h"

#include <cstddef>

namespace rocjitsu {

namespace free_register_detail {
// Search occupied or cross-word candidates after the caller's single-word test.
std::optional<uint16_t> search_words(const RegisterSet &unavailable, RegClass cls, uint8_t count,
                                     size_t first, uint16_t base_alignment, uint32_t bound,
                                     uint64_t cpu_flags) {
  const auto words = unavailable.class_words(cls);
  if (bound <= words.size() * 64) {
    const int64_t found =
        rj_internal_array_find_zero_run_u64(cpu_flags, words.data(), static_cast<int>(bound),
                                            static_cast<int>(first), count, base_alignment);
    return found < 0 ? std::nullopt : std::optional<uint16_t>(static_cast<uint16_t>(found));
  }
  // Widened to size_t before the bound test so a run ending at the top of the
  // 16-bit index space cannot wrap into a false fit.
  for (size_t base = first; base + count <= bound; base += base_alignment) {
    if (!unavailable.intersects({cls, static_cast<uint16_t>(base), count})) {
      return static_cast<uint16_t>(base);
    }
  }
  return std::nullopt;
}
} // namespace free_register_detail

std::optional<uint16_t> find_free_sgpr(const RegisterSet &unavailable, uint32_t bound,
                                       uint16_t search_start, uint64_t cpu_flags) {
  return find_free_run(unavailable, RegClass::SGPR, /*count=*/1, search_start,
                       /*base_alignment=*/1, bound, cpu_flags);
}

std::optional<uint16_t> find_free_sgpr_pair(const RegisterSet &unavailable, uint32_t bound,
                                            uint16_t search_start, uint64_t cpu_flags) {
  return find_free_run(unavailable, RegClass::SGPR, /*count=*/2, search_start,
                       /*base_alignment=*/2, bound, cpu_flags);
}

} // namespace rocjitsu
