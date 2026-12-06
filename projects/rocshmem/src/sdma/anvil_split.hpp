/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#ifndef LIBRARY_SRC_SDMA_ANVIL_SPLIT_HPP_
#define LIBRARY_SRC_SDMA_ANVIL_SPLIT_HPP_

// Splitting a large put across pooled SDMA queues once pod peers share queues, so an all-to-all
// loads every queue with the same bytes. Ported from RCCL's gin_anvil_sdma_put_policy.h (#17213).

#include <hip/hip_runtime.h>

#include <cstddef>

namespace sdma_anvil {

// Most queues one split put spans. At 4 hosts x 4 GPUs (16 ranks, 12 queues) 3 balances every
// queue; RCCL measured 6 or 12 pieces over the same queues slower.
constexpr int kMaxSplitParts = 4;

// Piece boundaries are rounded to this so no piece starts mid-page.
constexpr size_t kSplitAlignBytes = 4096;

struct SplitPiece {
  size_t offset;
  size_t bytes;
};

// The i-th (0-based, i < parts) of `parts` pieces tiling [0, bytes). Pieces are
// ceil(bytes / parts) rounded up to kSplitAlignBytes, so trailing pieces of a small put can be
// empty; callers skip them.
__host__ __device__ inline SplitPiece splitPartAt(size_t bytes, size_t parts, size_t i) {
  SplitPiece s{0, 0};
  if (parts == 0) return s;
  size_t chunk = (bytes + parts - 1) / parts;
  chunk = (chunk + kSplitAlignBytes - 1) / kSplitAlignBytes * kSplitAlignBytes;
  s.offset = i * chunk < bytes ? i * chunk : bytes;
  const size_t rem = bytes - s.offset;
  s.bytes = rem > chunk ? chunk : rem;
  return s;
}

// How many ranks `peer` is ahead of `rank`, in [0, nRanks).
__host__ __device__ inline int splitRel(int peer, int rank, int nRanks) {
  return ((peer - rank) % nRanks + nRanks) % nRanks;
}

// Pool index of piece `part` of a put from `rank` to `peer`. Counting peers from the sender, not by
// absolute peer, keeps the queues of one round on distinct receivers.
__host__ __device__ inline int splitQueueIndex(int peer, int rank, int nRanks, int queues,
                                               int part) {
  const int rel = splitRel(peer, rank, nRanks);
  return static_cast<int>((static_cast<long long>(part) * nRanks + rel) % queues);
}

// Each piece posts in ceil(nRanks / queues) sub-rounds, the put rel ranks ahead in sub-round
// rel / queues, so the lanes of one wave fill each queue in the same rel order on every sender.
__host__ __device__ inline int splitPostRounds(int nRanks, int queues) {
  return (nRanks + queues - 1) / queues;
}

__host__ __device__ inline int splitPostRound(int peer, int rank, int nRanks, int queues) {
  return splitRel(peer, rank, nRanks) / queues;
}

// Tail of piece 0 that the put rel < queues ranks ahead posts last on the same queue (rel / queues
// of the piece, page-aligned), so a sender's queues don't cross piece boundaries together. 0 for
// rel >= queues.
__host__ __device__ inline size_t splitStaggerBytes(int peer, int rank, int nRanks, int queues,
                                                    size_t pieceBytes) {
  const int rel = splitRel(peer, rank, nRanks);
  if (queues <= 0 || rel >= queues) return 0;
  return pieceBytes / static_cast<size_t>(queues) * static_cast<size_t>(rel) / kSplitAlignBytes *
         kSplitAlignBytes;
}

}  // namespace sdma_anvil

#endif  // LIBRARY_SRC_SDMA_ANVIL_SPLIT_HPP_
