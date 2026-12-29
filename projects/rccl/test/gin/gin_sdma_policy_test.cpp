/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host unit tests for the pure GIN Anvil-SDMA put-segmentation and split math in
// projects/rccl/src/include/nccl_device/gin/anvil_sdma/gin_anvil_sdma_put_policy.h.
// These validate the exact loop that ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>
// drives on device -- the header is compiled here as plain host C++
// (GIN_SDMA_HOST_ONLY drops the __host__ __device__ attributes), and the same
// ginPutLeadBytes / ginPutLeadSegmentCount / ginPutLeadSegmentAt and ginSplit*
// functions are called by the SDMA backend Put, so exercising them here
// exercises the real segmentation code with no GPU.
//
// Invariants asserted for every transfer size:
//   * no segment exceeds the 128 MiB single-copy cap (kGinPutSegBytes),
//   * the segments tile [0, bytes) contiguously and sum back to bytes,
//   * exactly one segment is flagged final (it alone carries the SignalInc),
//   * the final flag lands on the last segment.

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#define GIN_SDMA_HOST_ONLY 1
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_put_policy.h"

using namespace gin_sdma;

namespace {

constexpr size_t kMiB = 1024ull * 1024;
constexpr size_t kGiB = 1024ull * kMiB;

// The clamp the backend Put actually uses: 128 MiB (min of the reliability and
// correctness limits). Kept in lockstep with the header so a future change to
// either constant is caught here.
TEST(GinPutSeg, SegLimitIsMinOfBothCaps) {
  EXPECT_EQ(kGinPutSegBytes, kGinSdmaSafeCopyBytes);
  EXPECT_LE(kGinPutSegBytes, kGinPutMaxBytes);
  EXPECT_EQ(kGinPutSegBytes, 128ull * kMiB);
  // The 128 MiB cap must divide 1 GiB so a 1 GiB descriptor limit is a whole
  // number of safe copies, and be 32 B aligned for the SDMA copy descriptor.
  EXPECT_EQ(kGinPutMaxBytes % kGinPutSegBytes, 0u);
  EXPECT_EQ(kGinPutSegBytes % 32u, 0u);
}

// Re-derive the whole segmentation for `bytes` and assert every invariant.
void checkSegmentation(size_t bytes) {
  const size_t maxSeg = kGinPutSegBytes;
  const size_t n = ginPutSegmentCount(bytes, maxSeg);

  // Non-empty transfers => ceil(bytes/maxSeg); a zero transfer still issues one
  // (empty) put so its trailing signal fires.
  const size_t expectedN = (bytes == 0) ? 1 : (bytes + maxSeg - 1) / maxSeg;
  ASSERT_EQ(n, expectedN) << "bytes=" << bytes;
  ASSERT_GE(n, 1u) << "bytes=" << bytes;

  size_t sum = 0;
  size_t expectedOffset = 0;
  int finalCount = 0;
  for (size_t i = 0; i < n; ++i) {
    const PutSegment s = ginPutSegmentAt(bytes, maxSeg, i);

    // No segment exceeds the cap.
    EXPECT_LE(s.bytes, maxSeg) << "bytes=" << bytes << " i=" << i;

    // Segments tile [0, bytes) contiguously with no gaps or overlaps.
    EXPECT_EQ(s.offset, expectedOffset) << "bytes=" << bytes << " i=" << i;
    expectedOffset += s.bytes;

    // Only the last segment is final.
    if (s.isFinal) ++finalCount;
    EXPECT_EQ(s.isFinal, (i == n - 1)) << "bytes=" << bytes << " i=" << i;

    // Interior segments are exactly full (only the tail may be short).
    if (i + 1 < n) {
      EXPECT_EQ(s.bytes, maxSeg) << "bytes=" << bytes << " i=" << i;
    }

    sum += s.bytes;
  }

  // Exactly one signal is carried, and the segments reconstruct the transfer.
  EXPECT_EQ(finalCount, 1) << "bytes=" << bytes;
  EXPECT_EQ(sum, bytes) << "bytes=" << bytes;
  EXPECT_EQ(expectedOffset, bytes) << "bytes=" << bytes;
}

// The sizes called out in review: the 128 MiB cap boundary, the 1 GiB 30-bit
// truncation boundary, and the 2 GiB total hang repro (256 MiB/peer at 8 ranks).
TEST(GinPutSeg, CoversBoundarySizes) {
  const size_t sizes[] = {
      0,
      1,
      128 * kMiB,          // exactly one segment (at the cap)
      128 * kMiB + 1,      // just over: 2 segments (1 B tail)
      256 * kMiB,          // 2 segments; the size that HUNG as a single put
      1 * kGiB,            // 8 segments; the 30-bit single-descriptor max
      1 * kGiB + 1,        // 9 segments; just past the correctness boundary
      2 * kGiB,            // 16 segments; the original 2 GiB-total hang repro
  };
  for (size_t b : sizes) checkSegmentation(b);
}

// Segment counts for the documented boundaries (128 MiB cap).
TEST(GinPutSeg, SegmentCounts) {
  EXPECT_EQ(ginPutSegmentCount(0, kGinPutSegBytes), 1u);
  EXPECT_EQ(ginPutSegmentCount(1, kGinPutSegBytes), 1u);
  EXPECT_EQ(ginPutSegmentCount(128 * kMiB, kGinPutSegBytes), 1u);
  EXPECT_EQ(ginPutSegmentCount(128 * kMiB + 1, kGinPutSegBytes), 2u);
  EXPECT_EQ(ginPutSegmentCount(256 * kMiB, kGinPutSegBytes), 2u);
  EXPECT_EQ(ginPutSegmentCount(1 * kGiB, kGinPutSegBytes), 8u);
  EXPECT_EQ(ginPutSegmentCount(2 * kGiB, kGinPutSegBytes), 16u);
}

// A dense scan around each cap multiple catches off-by-one tiling errors.
TEST(GinPutSeg, DenseScanAroundCapMultiples) {
  const size_t maxSeg = kGinPutSegBytes;
  for (size_t k = 0; k <= 18; ++k) {
    const size_t base = k * maxSeg;
    for (long d = -2; d <= 2; ++d) {
      if (base == 0 && d < 0) continue;  // no negative sizes
      checkSegmentation(base + (size_t)d);
    }
  }
}

// maxSeg == 0 is a caller error; guard returns 0 (no puts) rather than dividing.
TEST(GinPutSeg, ZeroCapIsGuarded) {
  EXPECT_EQ(ginPutSegmentCount(1 * kGiB, 0), 0u);
}

// Pieces tile [0,bytes) in order, start on kGinSplitAlignBytes, and only trailing pieces are empty.
TEST(GinSplitPut, PiecesTileThePut) {
  const size_t sizes[] = {1, 4095, 4096, 4097, 3 * 4096 - 1, 4 * kMiB, 4 * kMiB + 1, 64 * kMiB / 3, 1 * kGiB + 7};
  for (size_t bytes : sizes) {
    for (size_t parts = 1; parts <= 4; ++parts) {
      size_t next = 0;
      bool sawEmpty = false;
      for (size_t i = 0; i < parts; ++i) {
        const PutSegment p = ginSplitPartAt(bytes, parts, i);
        EXPECT_EQ(p.offset, next) << bytes << "/" << parts << " piece " << i;
        EXPECT_EQ(p.offset % kGinSplitAlignBytes == 0 || p.offset == bytes, true);
        if (p.bytes == 0) sawEmpty = true;
        EXPECT_FALSE(sawEmpty && p.bytes != 0) << "non-empty piece after an empty one";
        EXPECT_EQ(p.isFinal, p.offset + p.bytes >= bytes);
        next = p.offset + p.bytes;
      }
      EXPECT_EQ(next, bytes) << bytes << "/" << parts;
    }
  }
  EXPECT_EQ(ginSplitPartAt(4 * kMiB, 3, 0).bytes, 1400832u);
  EXPECT_EQ(ginSplitPartAt(4 * kMiB, 0, 0).bytes, 0u);
}

// Over an all-to-all (every rank puts to every rank), the pieces load each pooled queue equally
// when parts = queues / gcd(nRanks, queues), and the pieces of one put land on distinct queues.
TEST(GinSplitPut, AllToAllLoadsEveryQueueEqually) {
  const struct {
    int nRanks;
    int queues;
    int parts;
  } cases[] = {{16, 12, 3}, {6, 4, 2}, {9, 6, 2}, {13, 12, 12}, {24, 16, 2}};
  for (const auto& c : cases) {
    for (int rank = 0; rank < c.nRanks; ++rank) {
      std::vector<int> load(c.queues, 0);
      for (int peer = 0; peer < c.nRanks; ++peer) {
        std::vector<bool> used(c.queues, false);
        for (int s = 0; s < c.parts; ++s) {
          const int q = ginSplitQueueIndex(peer, rank, c.nRanks, c.queues, s);
          ASSERT_GE(q, 0);
          ASSERT_LT(q, c.queues);
          EXPECT_FALSE(used[q]) << "rank " << rank << " peer " << peer << " reuses queue " << q;
          used[q] = true;
          ++load[q];
        }
      }
      for (int q = 0; q < c.queues; ++q) {
        EXPECT_EQ(load[q], c.nRanks * c.parts / c.queues) << c.nRanks << " ranks, queue " << q;
      }
    }
  }
}

// Capped below queues / gcd, the busiest queue still carries at most one piece more than the average.
TEST(GinSplitPut, CappedPiecesStayNearlyBalanced) {
  const int nRanks = 13, queues = 12, parts = 4;
  std::vector<int> load(queues, 0);
  for (int peer = 0; peer < nRanks; ++peer) {
    for (int s = 0; s < parts; ++s) ++load[ginSplitQueueIndex(peer, 0, nRanks, queues, s)];
  }
  for (int q = 0; q < queues; ++q) {
    EXPECT_GE(load[q], nRanks * parts / queues);
    EXPECT_LE(load[q], nRanks * parts / queues + 1);
  }
}

// Every sender uses the same pool index for piece s of its put to the peer rel ranks ahead, so
// queues that drain in step carry pieces for distinct receivers instead of converging on a few.
TEST(GinSplitPut, OneRoundSpreadsOverReceivers) {
  const int nRanks = 16, queues = 12, parts = 3;
  for (int rel = 0; rel < nRanks; ++rel) {
    for (int s = 0; s < parts; ++s) {
      std::vector<int> senders(nRanks, 0);
      for (int rank = 0; rank < nRanks; ++rank) {
        const int peer = (rank + rel) % nRanks;
        EXPECT_EQ(ginSplitQueueIndex(peer, rank, nRanks, queues, s), (rel + s * nRanks) % queues);
        ++senders[peer];
      }
      for (int p = 0; p < nRanks; ++p) EXPECT_EQ(senders[p], 1);
    }
  }
  EXPECT_EQ(ginSplitQueueIndex(15, 0, 16, 12, 0), 3);
  EXPECT_EQ(ginSplitQueueIndex(0, 5, 16, 12, 1), (11 + 16) % 12);
}

// Within one sub-round, the pieces s of a sender's puts land on distinct queues, so lanes posting
// together never race for a ring, and every peer is posted in exactly one sub-round.
TEST(GinSplitPut, RelCountsRanksAheadOfTheSender) {
  EXPECT_EQ(ginSplitRel(5, 5, 16), 0);
  EXPECT_EQ(ginSplitRel(6, 5, 16), 1);
  EXPECT_EQ(ginSplitRel(4, 5, 16), 15) << "wraps past the last rank";
  EXPECT_EQ(ginSplitRel(0, 15, 16), 1);
  EXPECT_EQ(ginSplitRel(0, 1, 4), 3);
}

TEST(GinSplitPut, OneSubRoundPostsToDistinctQueues) {
  const struct {
    int nRanks;
    int queues;
    int parts;
    int rounds;
  } cases[] = {{16, 12, 3, 2}, {6, 4, 2, 2}, {9, 6, 2, 2}, {13, 12, 4, 2}, {24, 16, 2, 2}, {4, 3, 3, 2}};
  for (const auto& c : cases) {
    ASSERT_EQ(ginSplitPostRounds(c.nRanks, c.queues), c.rounds) << c.nRanks << "/" << c.queues;
    for (int rank = 0; rank < c.nRanks; ++rank) {
      for (int s = 0; s < c.parts; ++s) {
        std::vector<std::vector<bool>> used(c.rounds, std::vector<bool>(c.queues, false));
        for (int peer = 0; peer < c.nRanks; ++peer) {
          const int r = ginSplitPostRound(peer, rank, c.nRanks, c.queues);
          ASSERT_GE(r, 0);
          ASSERT_LT(r, c.rounds);
          const int q = ginSplitQueueIndex(peer, rank, c.nRanks, c.queues, s);
          EXPECT_FALSE(used[r][q]) << c.nRanks << " ranks, rank " << rank << " peer " << peer << " piece " << s
                                   << " shares queue " << q << " in sub-round " << r;
          used[r][q] = true;
        }
      }
    }
  }
  EXPECT_EQ(ginSplitPostRound(1, 1, 16, 12), 0);
  EXPECT_EQ(ginSplitPostRound(0, 4, 16, 12), 1) << "12 ranks ahead";
  EXPECT_EQ(ginSplitPostRound(3, 4, 16, 12), 1) << "15 ranks ahead";
}

// Posting part by part and sub-round by sub-round, queue rel opens with piece 0 of the put to the
// peer rel ranks ahead. Leaving that piece's stagger share for later shortens each queue's opening
// copy by a different amount, so a sender's queues cross piece boundaries at distinct points.
TEST(GinSplitPut, StaggerShiftsEveryQueuesOpeningCopy) {
  const struct {
    int nRanks;
    int queues;
    int parts;
  } cases[] = {{16, 12, 3}, {6, 4, 2}, {9, 6, 2}, {13, 12, 4}, {24, 16, 2}, {4, 3, 3}};
  const size_t bytes = 1 * kGiB;
  for (const auto& c : cases) {
    for (int rank = 0; rank < c.nRanks; ++rank) {
      std::vector<int> opener(c.queues, -1);
      std::vector<size_t> opening(c.queues, 0);
      for (int s = 0; s < c.parts; ++s) {
        const size_t piece = ginSplitPartAt(bytes, c.parts, s).bytes;
        for (int round = 0; round < ginSplitPostRounds(c.nRanks, c.queues); ++round) {
          for (int peer = 0; peer < c.nRanks; ++peer) {
            if (ginSplitPostRound(peer, rank, c.nRanks, c.queues) != round) continue;
            const int q = ginSplitQueueIndex(peer, rank, c.nRanks, c.queues, s);
            if (opener[q] >= 0) continue;
            opener[q] = (peer - rank + c.nRanks) % c.nRanks;
            opening[q] = piece - (s == 0 ? ginSplitStaggerBytes(peer, rank, c.nRanks, c.queues, piece) : 0);
          }
        }
      }
      for (int q = 0; q < c.queues; ++q) {
        EXPECT_EQ(opener[q], q) << c.nRanks << " ranks, rank " << rank << ": queue " << q << " opens with rel "
                                << opener[q];
        for (int o = 0; o < q; ++o) {
          EXPECT_NE(opening[q], opening[o]) << c.nRanks << " ranks, rank " << rank << ": queues " << o << " and " << q;
        }
      }
    }
  }
}

// The share is rel / queues of the piece, rounded down to kGinSplitAlignBytes, and 0 for rel 0 and
// for peers posted in a later sub-round.
TEST(GinSplitPut, StaggerShareIsRelOverQueues) {
  const size_t piece = 12 * kGinSplitAlignBytes;
  for (int rel = 0; rel < 16; ++rel) {
    const size_t share = ginSplitStaggerBytes(rel, 0, 16, 12, piece);
    EXPECT_EQ(share, rel < 12 ? static_cast<size_t>(rel) * kGinSplitAlignBytes : 0u) << "rel " << rel;
  }
  EXPECT_EQ(ginSplitStaggerBytes(2, 1, 4, 3, 3 * kGinSplitAlignBytes), kGinSplitAlignBytes) << "rel 1";
  EXPECT_EQ(ginSplitStaggerBytes(3, 1, 4, 3, 3 * kGinSplitAlignBytes), 2 * kGinSplitAlignBytes) << "rel 2";
  EXPECT_EQ(ginSplitStaggerBytes(2, 1, 4, 3, kGinSplitAlignBytes), 0u) << "rounds below one page";
  EXPECT_EQ(ginSplitStaggerBytes(0, 4, 16, 12, piece), 0u) << "12 ranks ahead";
  const size_t big = 89478485;
  for (int rel = 1; rel < 12; ++rel) {
    const size_t share = ginSplitStaggerBytes(rel, 0, 16, 12, big);
    EXPECT_EQ(share % kGinSplitAlignBytes, 0u) << "rel " << rel;
    EXPECT_LE(share, big / 12 * rel) << "rel " << rel;
    EXPECT_GT(share + kGinSplitAlignBytes, big / 12 * rel) << "rel " << rel;
  }
}

// The segments of a `bytes` put whose first segment gives up `lead` bytes: the first is maxSeg - lead
// (or the whole put), the rest are full but the last, they tile the put, and only the last is final.
std::vector<PutSegment> leadSegments(size_t bytes, size_t lead) {
  const size_t maxSeg = kGinPutSegBytes;
  const size_t n = ginPutLeadSegmentCount(bytes, maxSeg, lead);
  std::vector<PutSegment> segs;
  size_t offset = 0;
  for (size_t i = 0; i < n; ++i) {
    const PutSegment s = ginPutLeadSegmentAt(bytes, maxSeg, lead, i);
    EXPECT_EQ(s.offset, offset) << "bytes=" << bytes << " lead=" << lead << " i=" << i;
    EXPECT_LE(s.bytes, i == 0 ? maxSeg - lead : maxSeg) << "bytes=" << bytes << " lead=" << lead << " i=" << i;
    if (i + 1 < n) EXPECT_EQ(s.bytes, i == 0 ? maxSeg - lead : maxSeg) << "bytes=" << bytes << " lead=" << lead;
    EXPECT_EQ(s.isFinal, i + 1 == n) << "bytes=" << bytes << " lead=" << lead << " i=" << i;
    offset += s.bytes;
    segs.push_back(s);
  }
  EXPECT_EQ(offset, bytes) << "bytes=" << bytes << " lead=" << lead;
  return segs;
}

// No lead leaves the segments exactly as ginPutSegmentCount / ginPutSegmentAt cut them.
TEST(GinPutSeg, NoLeadMatchesPlainSegments) {
  for (const size_t bytes : {size_t{0}, size_t{1}, 128 * kMiB, 128 * kMiB + 1, 341 * kMiB, 2 * kGiB + 3}) {
    const std::vector<PutSegment> segs = leadSegments(bytes, 0);
    ASSERT_EQ(segs.size(), ginPutSegmentCount(bytes, kGinPutSegBytes)) << bytes;
    for (size_t i = 0; i < segs.size(); ++i) {
      const PutSegment s = ginPutSegmentAt(bytes, kGinPutSegBytes, i);
      EXPECT_EQ(segs[i].offset, s.offset) << bytes << " " << i;
      EXPECT_EQ(segs[i].bytes, s.bytes) << bytes << " " << i;
      EXPECT_EQ(segs[i].isFinal, s.isFinal) << bytes << " " << i;
    }
  }
}

// A lead shortens only the first segment, and the put still tiles around every cap multiple.
TEST(GinPutSeg, LeadShortensOnlyTheFirstSegment) {
  const size_t maxSeg = kGinPutSegBytes;
  for (const size_t lead : {size_t{4096}, maxSeg / 4, maxSeg / 2, maxSeg - 4096}) {
    for (size_t k = 1; k <= 4; ++k) {
      for (long d = -2; d <= 2; ++d) leadSegments(k * maxSeg + static_cast<size_t>(d), lead);
    }
    const std::vector<PutSegment> segs = leadSegments(2 * maxSeg, lead);
    ASSERT_EQ(segs.size(), 3u) << lead;
    EXPECT_EQ(segs[0].bytes, maxSeg - lead);
    EXPECT_EQ(segs[1].bytes, maxSeg);
    EXPECT_EQ(segs[2].bytes, lead);
    // bytes + lead a whole number of segments: the put ends on a full segment, with no empty copy.
    for (size_t k = 2; k <= 4; ++k) {
      const std::vector<PutSegment> whole = leadSegments(k * maxSeg - lead, lead);
      ASSERT_EQ(whole.size(), k) << "lead=" << lead << " k=" << k;
      EXPECT_EQ(whole.back().bytes, maxSeg) << "lead=" << lead << " k=" << k;
    }
  }
  const std::vector<PutSegment> exact = leadSegments(maxSeg + maxSeg / 4, maxSeg / 4);
  ASSERT_EQ(exact.size(), 2u);
  EXPECT_EQ(exact[0].bytes, 3 * maxSeg / 4);
  EXPECT_EQ(exact[1].bytes, maxSeg / 2);
}

// The lead is rel / nRanks of a segment, rounded down to kGinPutLeadAlignBytes, and only for puts
// of more than one segment.
TEST(GinPutSeg, LeadIsRelOverRanksOfASegment) {
  const size_t maxSeg = kGinPutSegBytes;
  const size_t big = 341 * kMiB;
  EXPECT_EQ(ginPutLeadBytes(big, maxSeg, /*peer=*/1, /*rank=*/0, /*nRanks=*/2), maxSeg / 2);
  EXPECT_EQ(ginPutLeadBytes(big, maxSeg, 1, 2, 4), 3 * maxSeg / 4);  // 3 ranks ahead, wrapping
  EXPECT_EQ(ginPutLeadBytes(big, maxSeg, 5, 5, 8), 0u);
  EXPECT_EQ(ginPutLeadBytes(maxSeg, maxSeg, 1, 0, 2), 0u);
  EXPECT_EQ(ginPutLeadBytes(64 * kMiB, maxSeg, 1, 0, 2), 0u);
  EXPECT_EQ(ginPutLeadBytes(maxSeg + 1, maxSeg, 1, 0, 2), maxSeg / 2);
  EXPECT_EQ(ginPutLeadBytes(big, maxSeg, 1, 0, 0), 0u);
  for (int rel = 0; rel < 12; ++rel) {
    const size_t lead = ginPutLeadBytes(big, maxSeg, (3 + rel) % 12, 3, 12);
    EXPECT_EQ(lead % kGinPutLeadAlignBytes, 0u) << rel;
    EXPECT_LE(lead, maxSeg / 12 * rel) << rel;
    EXPECT_LT(maxSeg / 12 * rel - lead, kGinPutLeadAlignBytes) << rel;
  }
}

// One sender's equal puts open with a different first segment on every queue, so no two of its
// queues cross a segment boundary at once.
TEST(GinPutSeg, LeadGivesEveryPeerADifferentFirstSegment) {
  const size_t maxSeg = kGinPutSegBytes;
  for (const int nRanks : {2, 3, 4, 8, 12, 16, 64}) {
    for (const size_t bytes : {maxSeg + 1, 341 * kMiB, 1 * kGiB}) {
      const int rank = nRanks / 3;
      std::vector<size_t> firsts;
      for (int peer = 0; peer < nRanks; ++peer) {
        const size_t lead = ginPutLeadBytes(bytes, maxSeg, peer, rank, nRanks);
        ASSERT_LT(lead, maxSeg);
        firsts.push_back(leadSegments(bytes, lead)[0].bytes);
      }
      for (int a = 0; a < nRanks; ++a) {
        for (int b = a + 1; b < nRanks; ++b) {
          EXPECT_NE(firsts[a], firsts[b]) << "nRanks=" << nRanks << " bytes=" << bytes << " peers " << a << "," << b;
        }
      }
    }
  }
}

}  // namespace
