// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared search control flow. Include inside an ISA-qualified namespace; the
// shared inline definitions never acquire a symbol common to different tiers.

#include "bitset_words.h"

// Avoid erosion work for fully occupied words in the scalar reference/tail.
static inline int skip_full_words(const uint64_t *words, int i, int count) {
  while (i < count && words[i] == UINT64_MAX) {
    ++i;
  }
  return i;
}

// A long run cannot begin at or before the last occupied bit in its first
// conflicting word. Jump past that bit rather than rejecting starts one by one.
static inline int run_last_occupied(uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
  return 63 - __builtin_clzll(bits);
#else
  int n = 0;
  while ((bits >>= 1) != 0) {
    ++n;
  }
  return n;
#endif
}

// One bit per aligned candidate start within a word.
static inline uint64_t aligned_starts(int alignment) {
  static constexpr uint64_t masks[] = {UINT64_MAX,
                                       0x5555555555555555ULL,
                                       0x1111111111111111ULL,
                                       0x0101010101010101ULL,
                                       0x0001000100010001ULL,
                                       0x0000000100000001ULL,
                                       1};
  return masks[trailing(static_cast<uint64_t>(alignment))];
}

// Both fallback exits in each SIMD backend share this bounded scalar search.
[[gnu::noinline]] static int64_t find_zero_run_scalar(const uint64_t *words, int bits, int start,
                                                      int length, int alignment) {
  if (length > bits || start > bits - length) {
    return -1;
  }
  const int last = bits - length;
  // Widen before alignment so even a large valid power of two cannot overflow.
  int64_t candidate = (int64_t(start) + alignment - 1) & -int64_t(alignment);
  if (length <= 64 && alignment <= 64) {
    const int last_word = last / 64;
    int word = static_cast<int>(candidate / 64);
    // One bit per allowed start within a word; alignment divides 64.
    const uint64_t aligned = aligned_starts(alignment);
    while (word <= last_word) {
      word = skip_full_words(words, word, last_word + 1);
      if (word > last_word) {
        break;
      }
      uint64_t lo = ~words[word];
      const uint64_t next = word + 1 < (bits + int64_t(63)) / 64 ? ~words[word + 1] : 0;
      uint64_t hi = next;
      // Intersect starts with starts step bits later, carrying across the word
      // boundary through hi. Grow the represented run length geometrically.
      for (int span = 1; span < length; span *= 2) {
        const int step = span < length - span ? span : length - span;
        lo &= (lo >> step) | (hi << (64 - step));
        hi &= hi >> step;
      }
      lo &= aligned;
      if (int64_t(word) * 64 < candidate) {
        lo &= UINT64_MAX << (candidate % 64);
      }
      if (word == last_word && last % 64 != 63) {
        lo &= (1ULL << (last % 64 + 1)) - 1;
      }
      if (lo != 0) {
        return int64_t(word) * 64 + trailing(lo);
      }
      ++word;
    }
    return -1;
  }
  // Long tuples: skip past the last occupied bit in the first conflicting word.
  while (candidate <= last) {
    int64_t blocked = -1;
    const int end = static_cast<int>(candidate + length);
    for (int i = static_cast<int>(candidate / 64); i <= (end - 1) / 64; ++i) {
      uint64_t occupied = words[i];
      if (i == candidate / 64) {
        occupied &= UINT64_MAX << (candidate % 64);
      }
      if (i == (end - 1) / 64 && end % 64 != 0) {
        occupied &= (1ULL << (end % 64)) - 1;
      }
      if (occupied != 0) {
        blocked = int64_t(i) * 64 + run_last_occupied(occupied);
        break;
      }
    }
    if (blocked < 0) {
      return candidate;
    }
    candidate = (blocked + alignment) & -int64_t(alignment);
  }
  return -1;
}
