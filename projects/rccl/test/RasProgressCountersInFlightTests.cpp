/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Counters while work is in flight, aborted, or replayed from a hipGraph.
//
// profiler() (src/device/common.h) sets a channel's collOpActive bit when the work starts and clears it, and
// publishes the count and timestamp, when it finishes, unless the kernel is aborting. The monitor thread
// mirrors the block to the host every NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS, which is how a watchdog sees a
// hung collective: a bit set in the mirror for a long time and a count that does not move.
//
// To hold work in flight with one thread, every case first runs the same kind of work on all ranks (the runtime
// connection of a communicator needs every peer, so it must be done by a group call), and then posts the next
// one on rank 0 alone. Its kernel starts, marks its channels active and spins waiting for peers that were
// never launched.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

#include "common/RasProgressCountersHelpers.hpp"

namespace RcclUnitTesting {
namespace {

using namespace RasCounters;
using Rank = RankSet::Rank;

constexpr size_t kCount = 1 << 20;

int RankCount() { return std::min(VisibleGpus(), 4); }

bool AnyActive(const Block& b) {
  for (int c = 0; c < MAXCHANNELS; c++) {
    if (b.collOpActive[c] != 0) return true;
  }
  return false;
}

// profiler() START marks a channel with the bit of the batch's slot and nothing else.
void ExpectActiveOnlyIn(const Block& b, int slot, const std::string& who) {
  SCOPED_TRACE(who + ":" + Describe(b));
  for (int c = 0; c < MAXCHANNELS; c++) {
    if (b.collOpActive[c] != 0) EXPECT_EQ(b.collOpActive[c], 1ull << slot) << "channel " << c;
  }
}

// An AllReduce on every rank in one group, drained: counts one AllReduce everywhere and connects the comm.
void WarmUp(RankSet& rs) {
  ASSERT_NO_FATAL_FAILURE(rs.Group([](Rank& r, int) {
    EXPECT_EQ(ncclAllReduce(r.send, r.recv, kCount, ncclFloat, ncclSum, r.comm, r.stream), ncclSuccess);
  }));
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  ExpectOnlySlot(ReadDevice(rs[0].comm), ncclFuncAllReduce, 1, "after warm-up, rank 0");
}

} // namespace

// While a collective runs the mirror shows its channels active and does not count it yet; once it finishes the
// bits clear and the count and timestamp appear, on the device and in the mirror.
RAS_ISOLATED_TEST(RasProgressCountersInFlight, ActiveBitsAreVisibleInTheMirrorWhileACollectiveRuns, 2,
                  CountersEnv(), []() {
  const int n = RankCount();
  RankSet rs;
  ASSERT_NO_FATAL_FAILURE(rs.Init(n, kCount, kCount));
  ASSERT_NO_FATAL_FAILURE(WarmUp(rs));
  ASSERT_TRUE(WaitForMirror(rs[0].comm, ReadDevice(rs[0].comm))) << "mirror never caught up with the warm-up";

  // Rank 0 alone: the kernel starts and waits for the other ranks.
  rs.AbortOnExit(true);
  ASSERT_EQ(hipSetDevice(rs[0].dev), hipSuccess);
  ASSERT_EQ(ncclAllReduce(rs[0].send, rs[0].recv, kCount, ncclFloat, ncclSum, rs[0].comm, rs[0].stream),
            ncclSuccess);
  ASSERT_TRUE(WaitFor([&] { return AnyActive(ReadMirror(rs[0].comm)); }))
    << "no channel became active in the mirror: " << Describe(ReadMirror(rs[0].comm));
  ExpectActiveOnlyIn(ReadMirror(rs[0].comm), ncclFuncAllReduce, "AllReduce in flight, rank 0 mirror");
  EXPECT_EQ(ReadMirror(rs[0].comm).completedWorkCount[ncclFuncAllReduce], 1u)
    << "an unfinished collective must not be counted: " << Describe(ReadMirror(rs[0].comm));
  EXPECT_EQ(hipStreamQuery(rs[0].stream), hipErrorNotReady) << "the collective finished too early to be in flight";

  // Release it: the other ranks join.
  for (int i = 1; i < n; i++) {
    ASSERT_EQ(hipSetDevice(rs[i].dev), hipSuccess);
    ASSERT_EQ(ncclAllReduce(rs[i].send, rs[i].recv, kCount, ncclFloat, ncclSum, rs[i].comm, rs[i].stream),
              ncclSuccess);
  }
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  rs.AbortOnExit(false);
  for (int i = 0; i < n; i++) {
    const Block dev = ReadDevice(rs[i].comm);
    ExpectOnlySlot(dev, ncclFuncAllReduce, 2, "rank " + std::to_string(i));
    EXPECT_TRUE(WaitForMirror(rs[i].comm, dev)) << "rank " << i << " mirror: " << Describe(ReadMirror(rs[i].comm));
  }
})

// The same for P2P, whose channels are marked with the synthetic P2P slot: rank 0 posts a recv from rank 1 alone,
// so its kernel starts and waits for the send. The send is posted before anything is checked, so a failed check
// never leaves the kernel spinning. Whether the finished recv (round 1) is counted is left to
// RasProgressCountersP2p.SendRecvToEveryPeer*.
RAS_ISOLATED_TEST(RasProgressCountersInFlight, ActiveBitsAreVisibleInTheMirrorWhileAP2pRecvWaits, 2, CountersEnv(),
                  []() {
  RankSet rs;
  ASSERT_NO_FATAL_FAILURE(rs.Init(2, kCount, kCount));
  // Both directions in one group: connecting the pair needs both ranks.
  ASSERT_NO_FATAL_FAILURE(rs.Group([](Rank& r, int i) {
    EXPECT_EQ(ncclSend(r.send, kCount, ncclFloat, 1 - i, r.comm, r.stream), ncclSuccess);
    EXPECT_EQ(ncclRecv(r.recv, kCount, ncclFloat, 1 - i, r.comm, r.stream), ncclSuccess);
  }));
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  const Block before = ReadDevice(rs[0].comm);
  ASSERT_TRUE(WaitForMirror(rs[0].comm, before)) << "mirror never caught up with the warm-up";
  ASSERT_EQ(hipSetDevice(rs[0].dev), hipSuccess);
  ASSERT_EQ(hipMemset(rs[0].recv, 0, kCount * sizeof(float)), hipSuccess);

  ASSERT_EQ(ncclRecv(rs[0].recv, kCount, ncclFloat, 1, rs[0].comm, rs[0].stream), ncclSuccess);
  Block held{};
  const bool active = WaitFor([&] {
    held = ReadMirror(rs[0].comm);
    return AnyActive(held);
  });
  const hipError_t query = hipStreamQuery(rs[0].stream);

  ASSERT_EQ(hipSetDevice(rs[1].dev), hipSuccess);
  ASSERT_EQ(ncclSend(rs[1].send, kCount, ncclFloat, 0, rs[1].comm, rs[1].stream), ncclSuccess);
  ASSERT_NO_FATAL_FAILURE(rs.Drain());

  EXPECT_TRUE(active) << "no channel became active in the mirror: " << Describe(held);
  ExpectActiveOnlyIn(held, kP2pSlot, "P2P recv in flight, rank 0 mirror");
  EXPECT_EQ(held.completedWorkCount[kP2pSlot], before.completedWorkCount[kP2pSlot])
    << "an unfinished P2P work must not be counted: " << Describe(held);
  EXPECT_EQ(query, hipErrorNotReady) << "the recv finished too early to be in flight";
  std::vector<float> received(kCount);
  ASSERT_EQ(hipSetDevice(rs[0].dev), hipSuccess);
  ASSERT_EQ(hipMemcpy(received.data(), rs[0].recv, kCount * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_TRUE(std::all_of(received.begin(), received.end(), [](float v) { return v == 1.0f; }))
    << "the released recv delivered the wrong data";
  for (int i = 0; i < 2; i++) {
    const Block dev = ReadDevice(rs[i].comm);
    for (int c = 0; c < MAXCHANNELS; c++) {
      EXPECT_EQ(dev.collOpActive[c], 0u) << "rank " << i << " channel " << c << " still active:" << Describe(dev);
    }
    EXPECT_TRUE(WaitForMirror(rs[i].comm, dev)) << "rank " << i << " mirror: " << Describe(ReadMirror(rs[i].comm));
  }
})

// A collective whose kernel is aborted never finishes: it must stay counted as not done, and its channels stay
// marked active, which is what a watchdog uses to tell an aborted hang from an idle communicator.
// ncclCommRevoke aborts in-flight kernels but keeps the communicator memory readable.
RAS_ISOLATED_TEST(RasProgressCountersInFlight, AbortedCollectiveStaysActiveAndUncounted, 2, CountersEnv(), []() {
  const int n = RankCount();
  RankSet rs;
  ASSERT_NO_FATAL_FAILURE(rs.Init(n, kCount, kCount));
  ASSERT_NO_FATAL_FAILURE(WarmUp(rs));

  // Rank 0's AllReduce never finishes, so from here on the communicators are only ever aborted.
  rs.AbortOnExit(true);
  ASSERT_EQ(hipSetDevice(rs[0].dev), hipSuccess);
  ASSERT_EQ(ncclAllReduce(rs[0].send, rs[0].recv, kCount, ncclFloat, ncclSum, rs[0].comm, rs[0].stream),
            ncclSuccess);
  ASSERT_TRUE(WaitFor([&] { return AnyActive(ReadMirror(rs[0].comm)); }))
    << "the collective never became active: " << Describe(ReadMirror(rs[0].comm));

  // Abort the hung kernel. The status of the aborted stream is the kernel's business, not the counters'.
  ASSERT_EQ(ncclCommRevoke(rs[0].comm, NCCL_REVOKE_DEFAULT), ncclSuccess);
  (void)hipStreamSynchronize(rs[0].stream);

  const Block dev = ReadDevice(rs[0].comm);
  EXPECT_EQ(dev.completedWorkCount[ncclFuncAllReduce], 1u) << "the aborted AllReduce was counted:" << Describe(dev);
  EXPECT_TRUE(AnyActive(dev)) << "the aborted AllReduce's channels were released:" << Describe(dev);
  // The abort must not leave the host mirror disagreeing with the device either.
  EXPECT_TRUE(WaitForMirror(rs[0].comm, dev)) << "mirror: " << Describe(ReadMirror(rs[0].comm));
  // Tear down with abort, not destroy: with rank 0 revoked, a plain ncclCommDestroy of the surviving ranks
  // never returned (observed: the isolated child hit its timeout), and the communicator is hung by design.
  for (int i = 0; i < n; i++) {
    ASSERT_EQ(hipSetDevice(rs[i].dev), hipSuccess);
    EXPECT_EQ(ncclCommAbort(rs[i].comm), ncclSuccess);
    rs.Forget(i);
  }
})

// ---------------------------------------------------------------------------------------------------------------
// hipGraph: capturing a collective runs nothing, so it counts nothing; every replay of the graph runs the kernel
// once, so counts exactly once more.
// ---------------------------------------------------------------------------------------------------------------

RAS_ISOLATED_TEST(RasProgressCountersInFlight, GraphReplaysCountOncePerLaunchAndCaptureCountsNothing, 2,
                  CountersEnv(), []() {
  constexpr int kReplays = 3;
  const int n = RankCount();
  RankSet rs;
  ASSERT_NO_FATAL_FAILURE(rs.Init(n, kCount, kCount));
  ASSERT_NO_FATAL_FAILURE(WarmUp(rs)); // connect eagerly: a connection cannot be made while capturing

  std::vector<hipGraph_t> graph(n, nullptr);
  std::vector<hipGraphExec_t> exec(n, nullptr);
  struct Cleanup {
    std::vector<hipGraph_t>& g;
    std::vector<hipGraphExec_t>& e;
    ~Cleanup() {
      for (size_t i = 0; i < g.size(); i++) {
        if (e[i]) (void)hipGraphExecDestroy(e[i]);
        if (g[i]) (void)hipGraphDestroy(g[i]);
      }
    }
  } cleanup{graph, exec};

  for (int i = 0; i < n; i++) {
    ASSERT_EQ(hipSetDevice(rs[i].dev), hipSuccess);
    ASSERT_EQ(hipStreamBeginCapture(rs[i].stream, hipStreamCaptureModeThreadLocal), hipSuccess);
  }
  ASSERT_NO_FATAL_FAILURE(rs.Group([](Rank& r, int) {
    EXPECT_EQ(ncclAllReduce(r.send, r.recv, kCount, ncclFloat, ncclSum, r.comm, r.stream), ncclSuccess);
  }));
  for (int i = 0; i < n; i++) {
    ASSERT_EQ(hipSetDevice(rs[i].dev), hipSuccess);
    ASSERT_EQ(hipStreamEndCapture(rs[i].stream, &graph[i]), hipSuccess);
    ASSERT_EQ(hipGraphInstantiate(&exec[i], graph[i], nullptr, nullptr, 0), hipSuccess);
  }
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  for (int i = 0; i < n; i++) {
    ExpectOnlySlot(ReadDevice(rs[i].comm), ncclFuncAllReduce, 1, "after capture, rank " + std::to_string(i));
  }

  for (int rep = 0; rep < kReplays; rep++) {
    for (int i = 0; i < n; i++) {
      ASSERT_EQ(hipSetDevice(rs[i].dev), hipSuccess);
      ASSERT_EQ(hipGraphLaunch(exec[i], rs[i].stream), hipSuccess);
    }
  }
  ASSERT_NO_FATAL_FAILURE(rs.Drain());
  for (int i = 0; i < n; i++) {
    const Block dev = ReadDevice(rs[i].comm);
    ExpectOnlySlot(dev, ncclFuncAllReduce, 1 + kReplays, "after replays, rank " + std::to_string(i));
    EXPECT_TRUE(WaitForMirror(rs[i].comm, dev)) << "rank " << i << " mirror: " << Describe(ReadMirror(rs[i].comm));
  }
})

} // namespace RcclUnitTesting
