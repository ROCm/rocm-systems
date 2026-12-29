/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host unit tests for projects/rccl/src/include/gin/gin_anvil_queue_plan.h: how many SDMA queue
// sets the GIN Anvil factory gives GPUs on other hosts, and which GPUs share a set. The factory
// test (GinAnvilSdmaFactory_test.cpp) checks the same plan against real queues on one GPU; these
// cover the layouts it cannot build there.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

#include "gin/gin_anvil_queue_plan.h"

namespace {

struct QueueSetsCase {
  int local;
  int remote;
  int channels;
  uint32_t engines;
  int expected;
};

TEST(GinAnvilQueuePlan, RemoteQueueSets) {
  const QueueSetsCase cases[] = {
      {1, 15, 1, 0, 15},   // engine count unknown: no sharing
      {4, 0, 1, 12, 0},    // no remote GPUs
      {3, 9, 1, 12, 9},    // 4P12G fits
      {4, 8, 1, 12, 8},    // 3P12G fits
      {4, 12, 1, 12, 8},   // 4P16G: 12 engines less 4 local sets
      {4, 68, 1, 12, 8},   // 18P72G: still 8, local sets are not shared
      {1, 15, 1, 12, 11},  // the factory test's layout
      {1, 15, 1, 16, 15},  // fits on a GPU with 16 engines
      {4, 12, 2, 12, 2},   // two channels: 6 sets of engines less 4 local
      {4, 12, 4, 12, 1},   // local sets alone overfill the engines
      {12, 3, 1, 12, 1},
  };
  for (const QueueSetsCase& c : cases) {
    EXPECT_EQ(ginAnvilRemoteQueueSets(c.local, c.remote, c.channels, c.engines), c.expected)
        << "local=" << c.local << " remote=" << c.remote << " channels=" << c.channels
        << " engines=" << c.engines;
  }
}

std::vector<uint64_t> gpuKeys(int n) {
  std::vector<uint64_t> keys;
  for (int i = 0; i < n; ++i) keys.push_back(0x1000 + 0x11 * static_cast<uint64_t>(i));
  return keys;
}

std::map<uint64_t, int> gpusPerSet(const std::unordered_map<uint64_t, uint64_t>& shareOf) {
  std::map<uint64_t, int> count;
  for (const auto& placed : shareOf) ++count[placed.second];
  return count;
}

// 4P16G: 4 local and 12 remote GPUs on 12 engines. The 8 smallest keys own a set each and the other
// 4 GPUs join the 4 smallest, whatever order the communicator lists them in.
TEST(GinAnvilQueuePlan, SharesInKeyOrderPastTheEngineCount) {
  const std::vector<uint64_t> keys = gpuKeys(12);
  std::vector<uint64_t> listed = {keys[7], keys[2], keys[11], keys[0], keys[9], keys[4],
                                  keys[1], keys[10], keys[6], keys[3], keys[8], keys[5]};
  std::unordered_map<uint64_t, uint64_t> shareOf;
  EXPECT_EQ(ginAnvilPlanRemoteQueues(listed, 4, 1, 12, shareOf), 8);
  ASSERT_EQ(shareOf.size(), 12u);
  for (int i = 0; i < 8; ++i) EXPECT_EQ(shareOf.at(keys[i]), keys[i]) << "gpu " << i;
  for (int i = 8; i < 12; ++i) EXPECT_EQ(shareOf.at(keys[i]), keys[i - 8]) << "gpu " << i;

  std::reverse(listed.begin(), listed.end());
  std::unordered_map<uint64_t, uint64_t> reversed;
  EXPECT_EQ(ginAnvilPlanRemoteQueues(listed, 4, 1, 12, reversed), 8);
  EXPECT_EQ(reversed, shareOf);
}

TEST(GinAnvilQueuePlan, EveryGpuOwnsASetWhenTheyFit) {
  const std::vector<uint64_t> keys = gpuKeys(9);
  std::unordered_map<uint64_t, uint64_t> shareOf;
  EXPECT_EQ(ginAnvilPlanRemoteQueues(keys, 3, 1, 12, shareOf), 9);
  for (uint64_t k : keys) EXPECT_EQ(shareOf.at(k), k);

  std::unordered_map<uint64_t, uint64_t> unknown;
  EXPECT_EQ(ginAnvilPlanRemoteQueues(gpuKeys(15), 1, 1, 0, unknown), 15);
}

// 18P72G: 4 local and 68 remote GPUs on 12 engines. Local GPUs keep a set each, so the 68 remote
// GPUs fill 8 sets rather than 6 GPUs per engine: the 4 smallest keys' sets carry 9, the rest 8.
TEST(GinAnvilQueuePlan, SeventyTwoGpusSpreadOverEightRemoteSets) {
  const std::vector<uint64_t> keys = gpuKeys(68);
  std::unordered_map<uint64_t, uint64_t> shareOf;
  EXPECT_EQ(ginAnvilPlanRemoteQueues(keys, 4, 1, 12, shareOf), 8);
  ASSERT_EQ(shareOf.size(), 68u);
  const std::map<uint64_t, int> count = gpusPerSet(shareOf);
  ASSERT_EQ(count.size(), 8u);
  for (int i = 0; i < 8; ++i) EXPECT_EQ(count.at(keys[i]), i < 4 ? 9 : 8) << "set " << i;
}

// A 32-GPU all-gather, as 4 hosts of 8 GPUs or 8 hosts of 4, on 16 engines (MI450) and on 12. Done
// directly, its communicator fills every engine by itself, which leaves no engine for armed puts.
// Done in two levels, the cross-host communicator, created after the per-host one, adds one set
// per remote GPU.
TEST(GinAnvilQueuePlan, ThirtyTwoGpuAllGatherLayouts) {
  struct Case {
    int perHost;
    uint32_t engines;
    int directSets;
    int crossHostSets;
  };
  const Case cases[] = {{8, 16, 8, 3}, {8, 12, 4, 3}, {4, 16, 12, 7}, {4, 12, 8, 7}};
  for (const Case& c : cases) {
    const int hosts = 32 / c.perHost;
    std::unordered_map<uint64_t, uint64_t> direct;
    const int sets = ginAnvilPlanRemoteQueues(gpuKeys(32 - c.perHost), c.perHost, 1, c.engines, direct);
    EXPECT_EQ(sets, c.directSets) << c.perHost << " per host, " << c.engines << " engines";
    EXPECT_EQ(c.perHost + sets, static_cast<int>(c.engines)) << c.perHost << " per host";

    std::unordered_map<uint64_t, uint64_t> crossHost;
    EXPECT_EQ(ginAnvilPlanRemoteQueues(gpuKeys(hosts - 1), c.perHost, 1, c.engines, crossHost), c.crossHostSets)
        << c.perHost << " per host, " << c.engines << " engines";
  }
}

// A later communicator over some of the same GPUs, listed in another order, keeps their sets,
// including a GPU that only shares one.
TEST(GinAnvilQueuePlan, LaterCommunicatorKeepsEarlierPlacements) {
  const std::vector<uint64_t> keys = gpuKeys(12);
  std::unordered_map<uint64_t, uint64_t> shareOf;
  ginAnvilPlanRemoteQueues(keys, 4, 1, 12, shareOf);
  const std::unordered_map<uint64_t, uint64_t> before = shareOf;

  EXPECT_EQ(ginAnvilPlanRemoteQueues({keys[10], keys[3], keys[2]}, 1, 1, 12, shareOf), 2);
  EXPECT_EQ(shareOf, before);
  EXPECT_EQ(shareOf.at(keys[10]), keys[2]);
}

// Sets held for earlier communicators count against the engines, so a communicator that would fit
// on its own still joins them once they fill the engines.
TEST(GinAnvilQueuePlan, EarlierSetsCountAgainstTheEngines) {
  const std::vector<uint64_t> keys = gpuKeys(16);
  std::unordered_map<uint64_t, uint64_t> shareOf;
  EXPECT_EQ(ginAnvilPlanRemoteQueues(std::vector<uint64_t>(keys.begin(), keys.begin() + 11), 1, 1, 12, shareOf),
            11);

  EXPECT_EQ(ginAnvilPlanRemoteQueues(std::vector<uint64_t>(keys.begin() + 11, keys.end()), 1, 1, 12, shareOf), 5);
  EXPECT_EQ(gpusPerSet(shareOf).size(), 11u);
  for (int i = 11; i < 16; ++i) EXPECT_EQ(shareOf.at(keys[i]), keys[i - 11]) << "gpu " << i;
}

// A new GPU past the engine count joins the set carrying the fewest GPUs, the smallest key first.
TEST(GinAnvilQueuePlan, NewGpuJoinsTheLeastSharedSet) {
  const std::vector<uint64_t> keys = gpuKeys(13);
  std::unordered_map<uint64_t, uint64_t> shareOf;
  ginAnvilPlanRemoteQueues(std::vector<uint64_t>(keys.begin(), keys.begin() + 12), 4, 1, 12, shareOf);

  ginAnvilPlanRemoteQueues({keys[12]}, 4, 1, 12, shareOf);
  EXPECT_EQ(shareOf.at(keys[12]), keys[4]);
  const std::map<uint64_t, int> count = gpusPerSet(shareOf);
  EXPECT_EQ(count.size(), 8u);
  for (const auto& set : count) EXPECT_LE(set.second, 2) << "set " << std::hex << set.first;
}

// A queue table over nRanks slots where slot r uses queue owner[r] (-1 = no queue).
std::vector<const void*> queueTable(const std::vector<int>& owner) {
  std::vector<const void*> table;
  for (int q : owner) table.push_back(q < 0 ? nullptr : reinterpret_cast<const void*>(uintptr_t(0x1000 + 0x100 * q)));
  return table;
}

// 4P16G: 4 local GPUs plus 12 remote GPUs on 8 queues, so 16 ranks on 12 queues and 3 pieces per
// put. Each distinct queue is named by the first slot that uses it.
TEST(GinAnvilSplitPut, SharedQueuesSplitOverQueuesOverGcd) {
  std::vector<int> owner;
  for (int r = 0; r < 4; ++r) owner.push_back(r);
  for (int r = 0; r < 12; ++r) owner.push_back(4 + r % 8);
  std::vector<int> slots;
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 16, 1, 64, slots), 3);
  EXPECT_EQ(slots, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
}

TEST(GinAnvilSplitPut, PiecesPerPutTable) {
  const struct {
    int nRanks;
    int queues;
    int expect;
  } cases[] = {
    {12, 12, 1},  // 4P12G: a queue per rank
    {16, 8, 1},   // queues divide the ranks
    {16, 12, 3},  // 4P16G
    {13, 12, 4},  // 12 capped at kGinAnvilMaxSplitSegments
    {6, 4, 2},
    {9, 6, 2},
    {2, 1, 1},  // one queue: nothing to split over
  };
  for (const auto& c : cases) {
    std::vector<int> owner;
    for (int r = 0; r < c.nRanks; ++r) owner.push_back(r % c.queues);
    std::vector<int> slots;
    EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), c.nRanks, 1, 64, slots), c.expect)
      << c.nRanks << " ranks on " << c.queues << " queues";
    EXPECT_EQ(slots.size(), c.expect > 1 ? size_t(c.queues) : 0u);
  }
}

// A pod whose queue count divides its ranks still leaves the remote sets carrying more ranks than the
// local queues, so puts split in two and the pool spreads them over every queue.
TEST(GinAnvilSplitPut, UnevenQueuesThatDivideTheRanksSplitInTwo) {
  const struct {
    int hosts;
    int expect;
  } cases[] = {
    {6, 2},  // 6P24G: 4 local queues of 1, 20 remote GPUs on 8 sets
    {8, 3},  // 8P32G: 32 ranks on 12 queues, Q / gcd as before
    {9, 2},  // 9P36G: 4 local queues of 1, 32 remote GPUs on 8 sets of 4
    {18, 2},  // 18P72G: 4 local queues of 1, 68 remote GPUs on 8 sets of 8 or 9
  };
  for (const auto& c : cases) {
    const int nRanks = 4 * c.hosts;
    std::vector<int> owner;
    for (int r = 0; r < 4; ++r) owner.push_back(r);
    for (int r = 0; r < nRanks - 4; ++r) owner.push_back(4 + r % 8);
    std::vector<int> slots;
    EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), nRanks, 1, 64, slots), c.expect) << nRanks << " ranks";
    EXPECT_EQ(slots, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})) << nRanks << " ranks";
  }
}

// A queue first used past rank 63 has its dirty bit in the second word of a two-word mask, so the plan
// keeps it at 128 bits and drops the split at 64.
TEST(GinAnvilSplitPut, SlotPastTheFirstMaskWord) {
  std::vector<int> owner;
  for (int r = 0; r < 71; ++r) owner.push_back(r % 2);
  owner.push_back(2);
  std::vector<int> slots;
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 72, 1, 128, slots), 2);
  EXPECT_EQ(slots, (std::vector<int>{0, 1, 71}));
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 72, 1, 64, slots), 1);
  EXPECT_TRUE(slots.empty());
}

// Ranks without a queue (IPC only) are not pooled, but still count as ranks.
TEST(GinAnvilSplitPut, RanksWithoutAQueueAreNotPooled) {
  std::vector<int> owner = {0, -1, 1, 2, 0};
  std::vector<int> slots;
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 5, 1, 64, slots), 3);
  EXPECT_EQ(slots, (std::vector<int>{0, 2, 3}));
}

// The dirty bit of a pooled queue is its slot, which only holds with one channel and inside the mask.
TEST(GinAnvilSplitPut, NoSplitWhenTheSlotIsNotTheDirtyBit) {
  std::vector<int> owner;
  for (int r = 0; r < 16; ++r) owner.push_back(r % 12);
  std::vector<int> slots = {7};
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 16, 2, 64, slots), 1);
  EXPECT_TRUE(slots.empty());
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 16, 1, 11, slots), 1);
  EXPECT_TRUE(slots.empty());
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable(owner), 16, 1, 12, slots), 3);
}

TEST(GinAnvilSplitPut, ShortTableIsNotSplit) {
  std::vector<int> slots;
  EXPECT_EQ(ginAnvilPlanSplitPut(queueTable({0, 1, 2}), 4, 1, 64, slots), 1);
  EXPECT_TRUE(slots.empty());
  EXPECT_EQ(ginAnvilPlanSplitPut({}, 1, 1, 64, slots), 1);
}

}  // namespace
