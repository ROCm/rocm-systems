// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Find the first intersection or difference, optionally excluding already-ready bits.
#include "backends.h"
namespace rocjitsu::array::baseline {
#include "bitset_words.h"
} // namespace rocjitsu::array::baseline

// Find the first visible overlap; a null exclusion selects the cheaper binary scan.
int64_t rj_array_first_intersection_baseline(const uint64_t *a, const uint64_t *b,
                                             const uint64_t *excluded, int count) {
  using namespace rocjitsu::array::baseline;
  return excluded ? first_in_words<false, true>(a, b, excluded, 0, count)
                  : first_in_words<false, false>(a, b, nullptr, 0, count);
}
// Find the first unequal bit without allocating or constructing an XOR array.
int64_t rj_array_first_difference_baseline(const uint64_t *a, const uint64_t *b, int count) {
  return rocjitsu::array::baseline::first_in_words<true, false>(a, b, nullptr, 0, count);
}
