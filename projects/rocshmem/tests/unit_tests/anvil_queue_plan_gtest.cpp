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

#include <map>
#include <set>

#include "gtest/gtest.h"
#include "../src/sdma/anvil_queue_plan.hpp"

using namespace sdma_anvil;

namespace {

constexpr uint32_t kMi450Engines = 12;

std::vector<uint64_t> keys(int n) {
  std::vector<uint64_t> k;
  for (int i = 0; i < n; i++) k.push_back(1000 + 7 * static_cast<uint64_t>(i));
  return k;
}

std::map<uint64_t, int> gpusPerQueue(const std::unordered_map<uint64_t, uint64_t>& plan) {
  std::map<uint64_t, int> count;
  for (const auto& p : plan) ++count[p.second];
  return count;
}

}  // namespace

TEST(AnvilQueuePlan, UnknownEngineCountGivesEveryRemoteGpuItsOwnQueue) {
  const auto plan = planRemoteQueues(keys(12), 4, 1, 0);
  ASSERT_EQ(plan.size(), 12u);
  for (const auto& p : plan) EXPECT_EQ(p.first, p.second);
}

TEST(AnvilQueuePlan, LayoutsThatFitAreUnchanged) {
  // 3 hosts x 4 GPUs: 4 local + 8 remote queues on 12 engines.
  const auto plan3x4 = planRemoteQueues(keys(8), 4, 1, kMi450Engines);
  for (const auto& p : plan3x4) EXPECT_EQ(p.first, p.second);
  // 4 hosts x 3 GPUs: 3 local + 9 remote queues on 12 engines.
  const auto plan4x3 = planRemoteQueues(keys(9), 3, 1, kMi450Engines);
  for (const auto& p : plan4x3) EXPECT_EQ(p.first, p.second);
}

TEST(AnvilQueuePlan, FourHostsOfFourShareRemoteQueuesEvenly) {
  // 4 local + 12 remote would be 16 queues on 12 engines: 8 remote queues, 4 carry two GPUs.
  const auto plan = planRemoteQueues(keys(12), 4, 1, kMi450Engines);
  ASSERT_EQ(plan.size(), 12u);
  const auto count = gpusPerQueue(plan);
  EXPECT_EQ(count.size(), 8u);
  int shared = 0;
  for (const auto& c : count) {
    EXPECT_LE(c.second, 2);
    if (c.second == 2) shared++;
  }
  EXPECT_EQ(shared, 4);
  // A queue is always named by a GPU that owns it.
  for (const auto& p : plan) EXPECT_EQ(plan.at(p.second), p.second);
}

TEST(AnvilQueuePlan, PlanDoesNotDependOnInputOrder) {
  auto forward = keys(12);
  auto reversed = forward;
  std::reverse(reversed.begin(), reversed.end());
  EXPECT_EQ(planRemoteQueues(forward, 4, 1, kMi450Engines),
            planRemoteQueues(reversed, 4, 1, kMi450Engines));
}

TEST(AnvilQueuePlan, ChannelsCountAgainstTheEngines) {
  // 2 channels: 12 engines fit 6 queue sets, 4 of them local, so 2 remote sets.
  const auto plan = planRemoteQueues(keys(4), 4, 2, kMi450Engines);
  EXPECT_EQ(gpusPerQueue(plan).size(), 2u);
}

TEST(AnvilQueuePlan, AtLeastOneRemoteSetWhenLocalQueuesFillTheEngines) {
  EXPECT_EQ(remoteQueueSets(12, 4, 1, kMi450Engines), 1);
  EXPECT_EQ(remoteQueueSets(16, 4, 1, kMi450Engines), 1);
  const auto plan = planRemoteQueues(keys(4), 12, 1, kMi450Engines);
  EXPECT_EQ(gpusPerQueue(plan).size(), 1u);
}

TEST(AnvilQueuePlan, DuplicateKeysArePlacedOnce) {
  std::vector<uint64_t> k = {5, 5, 9};
  const auto plan = planRemoteQueues(k, 0, 1, kMi450Engines);
  EXPECT_EQ(plan.size(), 2u);
}

namespace {

// Pod slot handles after sharing: 4 local queues, then remote GPUs on queueOf's owners.
std::vector<const void*> handlesFor(int local, int remote, const std::vector<int>& ownerOfRemote) {
  static char q[64];
  std::vector<const void*> h;
  for (int i = 0; i < local; i++) h.push_back(&q[i]);
  for (int r = 0; r < remote; r++) h.push_back(&q[local + ownerOfRemote[r]]);
  return h;
}

}  // namespace

TEST(AnvilSplitPlan, NoSplitWhenEveryPeerHasItsOwnQueue) {
  std::vector<int> owner(8);
  for (int r = 0; r < 8; r++) owner[r] = r;
  std::vector<int> slots;
  EXPECT_EQ(planSplitPut(handlesFor(4, 8, owner), 12, 1, slots), 1);
  EXPECT_TRUE(slots.empty());
}

TEST(AnvilSplitPlan, FourHostsOfFourSplitInThreeOverTwelveQueues) {
  // 12 remote GPUs on 8 queues: 0-7 own, 8-11 join 0-3.
  std::vector<int> owner(12);
  for (int r = 0; r < 12; r++) owner[r] = r < 8 ? r : r - 8;
  std::vector<int> slots;
  EXPECT_EQ(planSplitPut(handlesFor(4, 12, owner), 16, 1, slots), 3);
  ASSERT_EQ(slots.size(), 12u);
  for (int i = 0; i < 12; i++) EXPECT_EQ(slots[static_cast<size_t>(i)], i);
}

TEST(AnvilSplitPlan, NoSplitWithSeveralChannels) {
  std::vector<int> owner(12);
  for (int r = 0; r < 12; r++) owner[r] = r < 8 ? r : r - 8;
  std::vector<int> slots;
  EXPECT_EQ(planSplitPut(handlesFor(4, 12, owner), 16, 2, slots), 1);
}

TEST(AnvilSplitPlan, PartsAreCapped) {
  // 7 distinct queues for 16 ranks: 7 / gcd(16, 7) = 7, capped at kMaxSplitParts.
  std::vector<int> owner(12);
  for (int r = 0; r < 12; r++) owner[r] = r % 3;
  std::vector<int> slots;
  EXPECT_EQ(planSplitPut(handlesFor(4, 12, owner), 16, 1, slots), kMaxSplitParts);
}

// A pod whose queue count divides its peers still leaves the remote sets carrying more peers than
// the local queues, so puts split in two and the pool spreads them over every queue.
TEST(AnvilSplitPlan, UnevenQueuesThatDivideThePeersSplitInTwo) {
  const struct {
    int hosts;
    int expect;
  } cases[] = {
      {6, 2},  // 24 PEs: 4 local queues of 1, 20 remote GPUs on 8 sets
      {8, 3},  // 32 PEs: Q / gcd as before
      {9, 2},  // 36 PEs: 4 local queues of 1, 32 remote GPUs on 8 sets of 4
  };
  for (const auto& c : cases) {
    const int nRanks = 4 * c.hosts;
    std::vector<int> owner;
    for (int r = 0; r < nRanks - 4; r++) owner.push_back(r % 8);
    std::vector<int> slots;
    EXPECT_EQ(planSplitPut(handlesFor(4, nRanks - 4, owner), nRanks, 1, slots), c.expect)
        << nRanks << " PEs";
    EXPECT_EQ(slots, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})) << nRanks << " PEs";
  }
}

TEST(AnvilSplitPieces, PiecesTileThePutOnPageBoundaries) {
  const size_t bytes = (64u << 20) + 12345;
  size_t covered = 0;
  for (size_t i = 0; i < 3; i++) {
    const SplitPiece p = splitPartAt(bytes, 3, i);
    EXPECT_EQ(p.offset, covered);
    if (i + 1 < 3) EXPECT_EQ(p.bytes % kSplitAlignBytes, 0u);
    covered += p.bytes;
  }
  EXPECT_EQ(covered, bytes);
  // A put smaller than parts pages leaves trailing pieces empty.
  EXPECT_EQ(splitPartAt(4096, 3, 1).bytes, 0u);
}

TEST(AnvilSplitPieces, EveryQueueCarriesTheSameNumberOfPieces) {
  // 16 ranks, 12 queues, 3 parts: each sender's 48 pieces land 4 per queue.
  for (int rank = 0; rank < 16; rank++) {
    std::vector<int> perQueue(12, 0);
    for (int peer = 0; peer < 16; peer++) {
      for (int part = 0; part < 3; part++) perQueue[splitQueueIndex(peer, rank, 16, 12, part)]++;
    }
    for (int n : perQueue) EXPECT_EQ(n, 4);
  }
}

TEST(AnvilSplitPieces, OneRoundTargetsDistinctQueues) {
  for (int part = 0; part < 3; part++) {
    for (int round = 0; round < splitPostRounds(16, 12); round++) {
      std::set<int> queues;
      int posts = 0;
      for (int peer = 0; peer < 16; peer++) {
        if (splitPostRound(peer, 5, 16, 12) != round) continue;
        queues.insert(splitQueueIndex(peer, 5, 16, 12, part));
        posts++;
      }
      EXPECT_EQ(static_cast<int>(queues.size()), posts);
    }
  }
}

TEST(AnvilSplitPieces, StaggerIsPageAlignedAndOnlyForTheFirstRound) {
  const size_t piece = 32u << 20;
  EXPECT_EQ(splitStaggerBytes(3, 3, 16, 12, piece), 0u);
  for (int rel = 1; rel < 12; rel++) {
    const size_t t = splitStaggerBytes(rel, 0, 16, 12, piece);
    EXPECT_EQ(t % kSplitAlignBytes, 0u);
    EXPECT_LT(t, piece);
    EXPECT_GT(t, splitStaggerBytes(rel - 1, 0, 16, 12, piece));
  }
  EXPECT_EQ(splitStaggerBytes(12, 0, 16, 12, piece), 0u);
}
