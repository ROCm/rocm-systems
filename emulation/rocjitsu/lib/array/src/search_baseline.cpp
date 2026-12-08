// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Find free aligned runs with bounded bitset arithmetic.
#include "backends.h"

namespace rocjitsu::array::baseline {
#include "search_impl.h"
} // namespace rocjitsu::array::baseline

// Keep every callable search helper in its own compilation tier.
int64_t rj_array_find_zero_run_baseline(const uint64_t *words, int bits, int start, int length,
                                        int alignment) {
  return rocjitsu::array::baseline::find_zero_run_scalar(words, bits, start, length, alignment);
}
