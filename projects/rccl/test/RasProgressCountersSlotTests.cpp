/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Which progress-counter slot each operation lands in, and how many completions it adds.
//
// The generic kernel counts work in profiler() (src/device/common.h) at STOP/FINI, on one channel per work so
// that a work spread over several channels counts once:
//   - collectives: on the work's first channel (work->channelLo),
//   - batched Broadcast (ncclDevWorkTypeBcast): every work of the batch, on channel 0,
//   - P2P: on the channel equal to work->channelBase.
// The slot is the ncclFunc_t of the task (enqueue.cc addWorkBatchToPlan(..., progressSlot, ...)); every P2P work
// uses the synthetic slot NCCL_PROGRESS_P2P_COUNTER_INDEX. So the expected value of every test below is the
// number of works the rank completes, which follows from the enqueue code, not from what a run printed.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <functional>
#include <map>

#include "common/RasProgressCountersHelpers.hpp"

namespace RcclUnitTesting {
namespace {

using namespace RasCounters;
using Rank = RankSet::Rank;

constexpr size_t kCount = 1 << 20;       // floats per message: 4 MiB, several channels
constexpr size_t kSmallCount = 1 << 10;  // 4 KiB: one channel
constexpr size_t kLargeP2pCount = 1 << 22; // 16 MiB per peer: every channel of the pair

// How many GPUs the multi-rank cases use: all of them, up to a full node.
int RankCount() { return std::min(VisibleGpus(), 8); }

using PostFn = std::function<ncclResult_t(Rank& r, int rank, int nRanks, int op)>;
using ExpectedFn = std::function<uint64_t(int rank, int nRanks)>;

// Posts `opsPerGroup` copies of `post` per rank inside one group, `groups` times, drains, and checks that every
// rank's device block holds exactly `expectedPerRank(rank)` completions in `slot` and nothing else.
void RunSlotCase(size_t bufElems, int groups, int opsPerGroup, const PostFn& post, int slot,
                 const ExpectedFn& expectedPerRank) {
  const int n = RankCount();
  RankSet rs;
  ASSERT_NO_FATAL_FAILURE(rs.Init(n, bufElems * n, bufElems * n));
  for (int g = 0; g < groups; g++) {
    ASSERT_NO_FATAL_FAILURE(rs.Group([&](Rank& r, int i) {
      for (int op = 0; op < opsPerGroup; op++) EXPECT_EQ(post(r, i, n, op), ncclSuccess);
    }));
  }
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  for (int i = 0; i < n; i++) {
    ExpectOnlySlot(ReadDevice(rs[i].comm), slot, expectedPerRank(i, n), "rank " + std::to_string(i));
  }
}

ExpectedFn Same(uint64_t v) {
  return [v](int, int) { return v; };
}

ncclResult_t PostAllReduce(Rank& r, size_t count) {
  return ncclAllReduce(r.send, r.recv, count, ncclFloat, ncclSum, r.comm, r.stream);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// Collectives on the generic kernel. A collective is one work spread over several channels; it counts once, on
// its first channel (channelLo), in the slot of its own ncclFunc_t.
// ---------------------------------------------------------------------------------------------------------------

RAS_ISOLATED_TEST(RasProgressCountersSlots, AllReduceCountsInItsSlot, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 1, 1, [](Rank& r, int, int, int) { return PostAllReduce(r, kCount); }, ncclFuncAllReduce,
              Same(1));
})

RAS_ISOLATED_TEST(RasProgressCountersSlots, AllGatherCountsInItsSlot, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclAllGather(r.send, r.recv, kCount, ncclFloat, r.comm, r.stream);
  }, ncclFuncAllGather, Same(1));
})

RAS_ISOLATED_TEST(RasProgressCountersSlots, ReduceScatterCountsInItsSlot, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclReduceScatter(r.send, r.recv, kCount, ncclFloat, ncclSum, r.comm, r.stream);
  }, ncclFuncReduceScatter, Same(1));
})

RAS_ISOLATED_TEST(RasProgressCountersSlots, ReduceCountsInItsSlot, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclReduce(r.send, r.recv, kCount, ncclFloat, ncclSum, /*root=*/0, r.comm, r.stream);
  }, ncclFuncReduce, Same(1));
})

// Plain Broadcast is a regular collective unless NCCL_ALLGATHERV_ENABLE batches it (enqueue.cc, default 0).
RAS_ISOLATED_TEST(RasProgressCountersSlots, BroadcastCountsInItsSlot, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclBroadcast(r.send, r.recv, kCount, ncclFloat, /*root=*/0, r.comm, r.stream);
  }, ncclFuncBroadcast, Same(1));
})

// With NCCL_ALLGATHERV_ENABLE=1 broadcasts from different roots of one group are batched into one work batch of
// ncclDevWorkTypeBcast works (scheduler/allgatherv_sched.cc), published in the ncclFuncAllGatherV slot. Each
// of the three works of a batch is counted, once, on channel 0.
RAS_ISOLATED_TEST(RasProgressCountersSlots, BatchedBroadcastCountsEachWorkInTheAllGatherVSlot, 3,
                  CountersEnv({{"NCCL_ALLGATHERV_ENABLE", "1"}}), []() {
  constexpr int kRoots = 3;
  RunSlotCase(kCount, 1, kRoots, [](Rank& r, int, int, int op) {
    return ncclBroadcast(r.send, r.recv, kCount, ncclFloat, /*root=*/op % kRoots, r.comm, r.stream);
  }, ncclFuncAllGatherV, Same(kRoots));
})

// Several ops of one type in one group share a work batch on each channel: each work still counts once.
RAS_ISOLATED_TEST(RasProgressCountersSlots, GroupedAllReducesCountEveryWork, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 1, 3, [](Rank& r, int, int, int) { return PostAllReduce(r, kCount); }, ncclFuncAllReduce,
              Same(3));
})

// Separate launches add up.
RAS_ISOLATED_TEST(RasProgressCountersSlots, SeparateLaunchesAccumulate, 2, CountersEnv(), []() {
  RunSlotCase(kCount, 3, 1, [](Rank& r, int, int, int) { return PostAllReduce(r, kCount); }, ncclFuncAllReduce,
              Same(3));
})

// A work large enough for many channels is counted by one of them (channelLo), not by each.
RAS_ISOLATED_TEST(RasProgressCountersSlots, LargeAllReduceCountsOncePerOpNotPerChannel, 2, CountersEnv(), []() {
  constexpr size_t kLarge = 16 << 20; // 64 MiB of float
  RankSet rs;
  const int n = RankCount();
  ASSERT_NO_FATAL_FAILURE(rs.Init(n, kLarge, kLarge));
  ASSERT_GT(rs[0].comm->nChannels, 1) << "need a multi-channel communicator for this case to mean anything";
  for (int op = 0; op < 2; op++) {
    ASSERT_NO_FATAL_FAILURE(
      rs.Group([&](Rank& r, int) { EXPECT_EQ(PostAllReduce(r, kLarge), ncclSuccess); }));
  }
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  for (int i = 0; i < n; i++) {
    ExpectOnlySlot(ReadDevice(rs[i].comm), ncclFuncAllReduce, 2, "rank " + std::to_string(i));
  }
})

// Different collectives of one group land in their own slots.
RAS_ISOLATED_TEST(RasProgressCountersSlots, MixedCollectivesCountInSeparateSlots, 2, CountersEnv(), []() {
  const int n = RankCount();
  RankSet rs;
  ASSERT_NO_FATAL_FAILURE(rs.Init(n, kCount * n, kCount * n));
  ASSERT_NO_FATAL_FAILURE(rs.Group([&](Rank& r, int) {
    EXPECT_EQ(PostAllReduce(r, kCount), ncclSuccess);
    EXPECT_EQ(ncclAllGather(r.send, r.recv, kCount, ncclFloat, r.comm, r.stream), ncclSuccess);
    EXPECT_EQ(ncclAllGather(r.send, r.recv, kCount, ncclFloat, r.comm, r.stream), ncclSuccess);
  }));
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  for (int i = 0; i < n; i++) {
    ExpectSlots(ReadDevice(rs[i].comm), {{ncclFuncAllReduce, 1}, {ncclFuncAllGather, 2}},
                "rank " + std::to_string(i));
  }
})

// ---------------------------------------------------------------------------------------------------------------
// P2P. Every ncclDevWorkP2p is one send/recv pair of one round of comm->p2pSchedule (enqueue.cc
// scheduleP2pTasksToPlan): round r pairs "send to schedule[r].sendRank" with "recv from schedule[r].recvRank",
// and a round in which the rank has neither is skipped. Round 0 is the rank itself. So with all-to-all traffic
// to the n-1 peers a rank runs n-1 works, and the collectives lowered to P2P run:
//   AlltoAll: a send and a recv per rank, self included  -> n works on every rank,
//   Gather:   non-root one send to the root; root n recvs (its own contribution included) -> 1 / n,
//   Scatter:  the mirror image of Gather -> 1 / n.
// Each work counts once, in the P2P slot, on the channel equal to its channelBase.
//
// KNOWN BUG (these cases fail until it is fixed): channelBase is the raw round index in RCCL, but on at most two
// nodes the work runs on the channels (base * p2pnChannelsPerPeer + part) & (p2pnChannels - 1)
// (ncclP2pChannelForPart), which do not contain channel `base` for most rounds. The channel that equals
// channelBase then never runs the work, so nobody counts it. With p2pnChannelsPerPeer == 1, part 0 is channel `base`
// and they pass; gfx942 and gfx950 double it on a single node, so it is at least 2 there.
// ---------------------------------------------------------------------------------------------------------------

namespace {

ncclResult_t SendRecvAllPeers(Rank& r, int rank, int n, size_t count) {
  for (int peer = 0; peer < n; peer++) {
    if (peer == rank) continue;
    ncclResult_t res = ncclSend(r.send + peer * count, count, ncclFloat, peer, r.comm, r.stream);
    if (res != ncclSuccess) return res;
    res = ncclRecv(r.recv + peer * count, count, ncclFloat, peer, r.comm, r.stream);
    if (res != ncclSuccess) return res;
  }
  return ncclSuccess;
}

} // namespace

// Control that passes today: a rank sending to itself runs round 0, whose base is 0 and is always one of its
// channels, whatever the communicator size.
RAS_ISOLATED_TEST(RasProgressCountersP2p, SelfSendOnAMultiRankCommCountsOnce, 2, CountersEnv(), []() {
  RunSlotCase(kSmallCount, 1, 1, [](Rank& r, int rank, int, int) {
    ncclResult_t res = ncclSend(r.send, kSmallCount, ncclFloat, rank, r.comm, r.stream);
    return res != ncclSuccess ? res : ncclRecv(r.recv, kSmallCount, ncclFloat, rank, r.comm, r.stream);
  }, kP2pSlot, Same(1));
})

RAS_ISOLATED_TEST(RasProgressCountersP2p, SendRecvToEveryPeerSmallMessageCountsOneWorkPerPeer, 2,
                  CountersEnv(), []() {
  RunSlotCase(kSmallCount, 1, 1, [](Rank& r, int rank, int n, int) { return SendRecvAllPeers(r, rank, n, kSmallCount); },
              kP2pSlot, [](int, int n) { return uint64_t(n - 1); });
})

RAS_ISOLATED_TEST(RasProgressCountersP2p, SendRecvToEveryPeerLargeMessageCountsOneWorkPerPeer, 2,
                  CountersEnv(), []() {
  RunSlotCase(kLargeP2pCount, 1, 1,
              [](Rank& r, int rank, int n, int) { return SendRecvAllPeers(r, rank, n, kLargeP2pCount); }, kP2pSlot,
              [](int, int n) { return uint64_t(n - 1); });
})

RAS_ISOLATED_TEST(RasProgressCountersP2p, AlltoAllSmallMessageCountsOneWorkPerPeerAndSelf, 2, CountersEnv(), []() {
  RunSlotCase(kSmallCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclAlltoAll(r.send, r.recv, kSmallCount, ncclFloat, r.comm, r.stream);
  }, kP2pSlot, [](int, int n) { return uint64_t(n); });
})

RAS_ISOLATED_TEST(RasProgressCountersP2p, AlltoAllLargeMessageCountsOneWorkPerPeerAndSelf, 2, CountersEnv(), []() {
  RunSlotCase(kLargeP2pCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclAlltoAll(r.send, r.recv, kLargeP2pCount, ncclFloat, r.comm, r.stream);
  }, kP2pSlot, [](int, int n) { return uint64_t(n); });
})

RAS_ISOLATED_TEST(RasProgressCountersP2p, GatherCountsOneWorkOnLeavesAndOnePerRankOnTheRoot, 2, CountersEnv(), []() {
  RunSlotCase(kLargeP2pCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclGather(r.send, r.recv, kLargeP2pCount, ncclFloat, /*root=*/0, r.comm, r.stream);
  }, kP2pSlot, [](int rank, int n) { return rank == 0 ? uint64_t(n) : uint64_t(1); });
})

RAS_ISOLATED_TEST(RasProgressCountersP2p, ScatterCountsOneWorkOnLeavesAndOnePerRankOnTheRoot, 2, CountersEnv(), []() {
  RunSlotCase(kLargeP2pCount, 1, 1, [](Rank& r, int, int, int) {
    return ncclScatter(r.send, r.recv, kLargeP2pCount, ncclFloat, /*root=*/0, r.comm, r.stream);
  }, kP2pSlot, [](int rank, int n) { return rank == 0 ? uint64_t(n) : uint64_t(1); });
})

} // namespace RcclUnitTesting
