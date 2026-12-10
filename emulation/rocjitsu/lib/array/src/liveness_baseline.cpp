// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Scalar dataflow reference for arbitrary word-array lengths and exact aliases.
#include "backends.h"

// Each word depends only on the same word of the inputs, including aliased ones.
bool rj_array_update_liveness_baseline(uint64_t *live_in, uint64_t *live_out, const uint64_t *kill,
                                       const uint64_t *gen, const uint64_t *const *successors,
                                       int successor_count, int word_count) {
  // Hoist the successor count out of the word loop for exits and short joins.
  const auto update = [&]<int fixed_count>() {
    const int sources = fixed_count >= 0 ? fixed_count : successor_count;
    uint64_t differs = 0;
    for (int i = 0; i < word_count; ++i) {
      uint64_t out = 0;
      for (int s = 0; s < sources; ++s) {
        out |= successors[s][i];
      }
      const uint64_t in = (out & ~kill[i]) | gen[i];
      differs |= live_in[i] ^ in;
      live_out[i] = out;
      live_in[i] = in;
    }
    return differs != 0;
  };
  switch (successor_count) {
  case 0:
    return update.template operator()<0>();
  case 1:
    return update.template operator()<1>();
  case 2:
    return update.template operator()<2>();
  case 4:
    return update.template operator()<4>();
  default:
    return update.template operator()<-1>();
  }
}
