/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* Host-only coverage of the PIPE copy-ILP site selection. Build directly with
 * c++ -std=c++17 -I../src pipe_copy_ilp_test.cc -o /tmp/pipe_copy_ilp_test
 * or use the Make/CMake target pipe_copy_ilp_test. */
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#include "reshard_pipe_copy_ilp.h"

#define CHECK(condition) do { \
  if (!(condition)) { \
    std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
    std::exit(1); \
  } \
} while (0)

int main() {
  const int pack = STAGING_PIPE_COPY_SITE_TRAINER_PACK;
  const int allSites = STAGING_PIPE_COPY_SITE_TRAINER_PACK | STAGING_PIPE_COPY_SITE_RDMA_UNPACK |
                       STAGING_PIPE_COPY_SITE_LSA_UNPACK | STAGING_PIPE_COPY_SITE_RING_FORWARD;
  CHECK(allSites == 15);

  // Unset: only a wave32 call with a replicated destination serializes, and only the trainer pack.
  CHECK(reshardPipeNoCopyIlpMask(-1, true, 32) == pack);
  CHECK(reshardPipeNoCopyIlpMask(-1, false, 32) == 0);
  CHECK(reshardPipeNoCopyIlpMask(-1, true, 64) == 0);
  CHECK(reshardPipeNoCopyIlpMask(-1, false, 64) == 0);
  CHECK(reshardPipeNoCopyIlpMask(-1, true, 0) == 0);

  // An explicit value, including 0, overrides the per-call choice on every device.
  for (int warpSize : {32, 64}) {
    for (bool fanout : {false, true}) {
      CHECK(reshardPipeNoCopyIlpMask(0, fanout, warpSize) == 0);
      for (int mask = 1; mask <= allSites; mask++) {
        CHECK(reshardPipeNoCopyIlpMask(mask, fanout, warpSize) == mask);
      }
    }
  }

  static_assert(reshardPipeNoCopyIlpMask(-1, true, 32) == STAGING_PIPE_COPY_SITE_TRAINER_PACK, "constexpr rule");
  std::printf("pipe_copy_ilp_test: OK\n");
  return 0;
}
