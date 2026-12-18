// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Population count for baseline word arrays.
#include "backends.h"

// Compute count bits without reading or writing past count.
uint64_t rj_array_count_bits_baseline(const uint64_t *a, int count) {
  uint64_t sum = 0;
  // Each byte holds 0..8. Sixteen words fit before the byte counters need widening.
  auto count_bytes = [](uint64_t word) {
    uint64_t x = word;
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return x;
  };
  int i = 0;
  for (; i <= count - 16; i += 16) {
    uint64_t bytes = 0;
    for (int j = 0; j < 16; ++j) {
      bytes += count_bytes(a[i + j]);
    }
    // Adjacent bytes sum to at most 256, and the four pairs total at most 1024.
    const uint64_t pairs = (bytes & 0x00ff00ff00ff00ffULL) + ((bytes >> 8) & 0x00ff00ff00ff00ffULL);
    sum += (pairs * 0x0001000100010001ULL) >> 48;
  }
  for (; i < count; ++i) {
    sum += (count_bytes(a[i]) * 0x0101010101010101ULL) >> 56;
  }
  return sum;
}
