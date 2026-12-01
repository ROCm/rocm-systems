/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// With RAS on and NCCL_PROGRESS_COUNTERS=1, the kernel counts completed work per slot and the monitor mirrors it
// into hostCountersBlock. Every test uses one-rank communicators (self send/recv) on one GPU.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "comm.h"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/RasProgressCountersHelpers.hpp"

namespace RcclUnitTesting {
namespace {

constexpr int kOps = 3;
constexpr size_t kCount = 1 << 20; // floats per message: 4 MiB, enough to split a send to self across channels

// Sends to self kOps times: one-rank collectives are plain copies, so this is how one rank reaches the kernel.
void sendRecvToSelf(ncclComm_t* comm) {
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ncclUniqueId id;
  ASSERT_EQ(ncclGetUniqueId(&id), ncclSuccess);
  ASSERT_EQ(ncclCommInitRank(comm, 1, id, 0), ncclSuccess);
  std::vector<float> sent(kCount, 1.5f), received(kCount);
  float *sendBuf = nullptr, *recvBuf = nullptr;
  hipStream_t stream;
  ASSERT_EQ(hipMalloc(&sendBuf, kCount * sizeof(float)), hipSuccess);
  ASSERT_EQ(hipMalloc(&recvBuf, kCount * sizeof(float)), hipSuccess);
  ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
  ASSERT_EQ(hipMemcpy(sendBuf, sent.data(), kCount * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(hipMemsetAsync(recvBuf, 0, kCount * sizeof(float), stream), hipSuccess);
  for (int op = 0; op < kOps; op++) {
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    ASSERT_EQ(ncclSend(sendBuf, kCount, ncclFloat, 0, *comm, stream), ncclSuccess);
    ASSERT_EQ(ncclRecv(recvBuf, kCount, ncclFloat, 0, *comm, stream), ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
  }
  ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
  ASSERT_EQ(hipMemcpy(received.data(), recvBuf, kCount * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_TRUE(received == sent) << "send/recv to self delivered the wrong data";
  (void)hipStreamDestroy(stream);
  (void)hipFree(sendBuf);
  (void)hipFree(recvBuf);
}

} // namespace

TEST(RasProgressCounters, CountSelfSendRecv) {
  RAS_SKIP_UNLESS_GPUS(1); // in the parent: a GTEST_SKIP inside the isolated child scores as a pass
  RUN_ISOLATED_TEST_WITH_ENV("RasProgressCounters.CountSelfSendRecv", []() {
    ncclComm_t comm = nullptr;
    ASSERT_NO_FATAL_FAILURE(sendRecvToSelf(&comm));
    ASSERT_NE(comm->deviceCountersBlock, nullptr) << "NCCL_PROGRESS_COUNTERS=1 allocated no device counters";
    ASSERT_NE(comm->hostCountersBlock, nullptr) << "NCCL_PROGRESS_COUNTERS=1 allocated no host mirror";
    ASSERT_GT(comm->p2pnChannelsPerPeer, 1) << "a send to self fits one channel, so over-counting would go unseen";

    // The stream has drained, so the device block is final; the monitor copies it to the host mirror
    // every NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS.
    ncclProgressCountersBlock counters;
    ASSERT_EQ(hipMemcpy(&counters, comm->deviceCountersBlock, sizeof(counters), hipMemcpyDeviceToHost), hipSuccess);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (memcmp(comm->hostCountersBlock, &counters, sizeof(counters)) != 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    bool mirrored = memcmp(comm->hostCountersBlock, &counters, sizeof(counters)) == 0;
    ASSERT_EQ(ncclCommDestroy(comm), ncclSuccess);

    // Send/recv counts in the synthetic P2P slot, once per op: of the channels the work runs on, only the one equal
    // to its channelBase counts it. Self send/recv is round 0, whose base 0 is also the channel of part 0 (rounds
    // above 0: RasProgressCountersP2p).
    constexpr int p2p = NCCL_PROGRESS_P2P_COUNTER_INDEX;
    EXPECT_EQ(counters.completedWorkCount[p2p], uint64_t(kOps)) << "P2P completions not counted";
    EXPECT_NE(counters.completedTimeNs[p2p], 0u) << "P2P completion not timestamped";
    for (int slot = 0; slot < p2p; slot++) EXPECT_EQ(counters.completedWorkCount[slot], 0u) << "slot " << slot;
    for (int c = 0; c < MAXCHANNELS; c++) EXPECT_EQ(counters.collOpActive[c], 0u) << "channel " << c << " active";
    EXPECT_TRUE(mirrored) << "the monitor did not copy the device counters into hostCountersBlock";
  }, {{"NCCL_RAS_ENABLE", "1"}, {"NCCL_PROGRESS_COUNTERS", "1"}, {"NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS", "50"}});
}

// The same work with NCCL_PROGRESS_COUNTERS unset: counters are opt-in, so the communicator allocates
// none and the kernel runs without them.
TEST(RasProgressCounters, DisabledByDefault) {
  RAS_SKIP_UNLESS_GPUS(1); // in the parent: a GTEST_SKIP inside the isolated child scores as a pass
  RUN_ISOLATED_TEST_WITH_ENV("RasProgressCounters.DisabledByDefault", []() {
    ncclComm_t comm = nullptr;
    ASSERT_NO_FATAL_FAILURE(sendRecvToSelf(&comm));
    EXPECT_EQ(comm->deviceCountersBlock, nullptr);
    EXPECT_EQ(comm->hostCountersBlock, nullptr);
    ASSERT_EQ(ncclCommDestroy(comm), ncclSuccess);
  }, {{"NCCL_RAS_ENABLE", "1"}});
}

// ---------------------------------------------------------------------------------------------------------------
// Tests below share one rank-0 communicator per object and read the counters straight from the device block
// after each stream drain. They add to the two tests above: gating, timestamps and several comms per device.
// ---------------------------------------------------------------------------------------------------------------

namespace {

using namespace RasCounters;

// A one-rank communicator on one GPU. Each Op() is one group of a send to self and the matching recv, which is
// one P2P work in round 0 (base 0), the one P2P shape a one-rank communicator can run on the generic kernel.
class SelfComm {
 public:
  ~SelfComm() { Destroy(); }

  void Init(int dev) {
    dev_ = dev;
    ASSERT_EQ(hipSetDevice(dev), hipSuccess);
    ncclUniqueId id;
    ASSERT_EQ(ncclGetUniqueId(&id), ncclSuccess);
    ASSERT_EQ(ncclCommInitRank(&comm, 1, id, 0), ncclSuccess);
    sent_.assign(kCount, 1.5f);
    ASSERT_EQ(hipStreamCreate(&stream_), hipSuccess);
    ASSERT_EQ(hipMalloc(&send_, kCount * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&recv_, kCount * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemcpy(send_, sent_.data(), kCount * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
  }

  void Op() {
    ASSERT_EQ(hipSetDevice(dev_), hipSuccess);
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    ASSERT_EQ(ncclSend(send_, kCount, ncclFloat, 0, comm, stream_), ncclSuccess);
    ASSERT_EQ(ncclRecv(recv_, kCount, ncclFloat, 0, comm, stream_), ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
  }

  // Waits for the stream and checks the data the ops moved.
  void Sync() {
    ASSERT_EQ(hipSetDevice(dev_), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    std::vector<float> received(kCount);
    ASSERT_EQ(hipMemcpy(received.data(), recv_, kCount * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_TRUE(received == sent_) << "send/recv to self delivered the wrong data";
  }

  void Destroy() {
    if (stream_ != nullptr) {
      (void)hipSetDevice(dev_);
      (void)hipStreamSynchronize(stream_);
    }
    if (comm != nullptr) (void)ncclCommDestroy(comm);
    comm = nullptr;
    if (send_ != nullptr) (void)hipFree(send_);
    if (recv_ != nullptr) (void)hipFree(recv_);
    if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
    send_ = recv_ = nullptr;
    stream_ = nullptr;
  }

  ncclComm_t comm = nullptr;

 private:
  int dev_ = 0;
  hipStream_t stream_ = nullptr;
  float* send_ = nullptr;
  float* recv_ = nullptr;
  std::vector<float> sent_;
};

uint64_t HostSteadyNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
    .count();
}

constexpr std::chrono::milliseconds kSleep{500};

} // namespace

// NCCL_RAS_ENABLE=0 gates the whole feature even though NCCL_PROGRESS_COUNTERS=1 asks for it (init.cc
// devCommSetup): no device block, no host mirror, no clock calibration, and the communicator still works.
RAS_ISOLATED_TEST(RasProgressCounters, GatedOffWhenRasIsDisabled, 1,
                  CountersEnv({{"NCCL_RAS_ENABLE", "0"}}), []() {
  SelfComm sc;
  ASSERT_NO_FATAL_FAILURE(sc.Init(0));
  ASSERT_NO_FATAL_FAILURE(sc.Op());
  ASSERT_NO_FATAL_FAILURE(sc.Sync()); // also checks the data the kernel moved
  EXPECT_EQ(sc.comm->deviceCountersBlock, nullptr);
  EXPECT_EQ(sc.comm->hostCountersBlock, nullptr);
  EXPECT_EQ(sc.comm->gpuTimerOffsetNs, 0) << "the GPU clock is calibrated only for communicators with counters";
})

// init.cc progressCounterCalibrateGpuTimer: with counters on, devCommSetup stores the CPU-minus-GPU clock offset.
RAS_ISOLATED_TEST(RasProgressCounters, GpuTimerOffsetIsCalibratedWhenCountersAreEnabled, 1, CountersEnv(), []() {
  SelfComm sc;
  ASSERT_NO_FATAL_FAILURE(sc.Init(0));
  ASSERT_NE(sc.comm->deviceCountersBlock, nullptr);
  EXPECT_NE(sc.comm->gpuTimerOffsetNs, 0);
})

// completedTimeNs is documented (and named) as nanoseconds on the GPU timer: two completions a known host time
// apart must be that far apart in completedTimeNs. The host sleep is a lower bound for the gap (sleep_for never
// returns early and the second op runs after it); 3x leaves room for a slow launch on a loaded node.
// KNOWN BUG: on AMD the kernel stores raw wall_clock64() ticks (100 MHz on gfx942), so the gap is ~10x short.
RAS_ISOLATED_TEST(RasProgressCounters, CompletionTimestampDeltaIsInNanoseconds, 1, CountersEnv(), []() {
  SelfComm sc;
  ASSERT_NO_FATAL_FAILURE(sc.Init(0));
  ASSERT_NO_FATAL_FAILURE(sc.Op());
  ASSERT_NO_FATAL_FAILURE(sc.Sync());
  const uint64_t first = ReadDevice(sc.comm).completedTimeNs[kP2pSlot];
  ASSERT_NE(first, 0u);
  std::this_thread::sleep_for(kSleep);
  ASSERT_NO_FATAL_FAILURE(sc.Op());
  ASSERT_NO_FATAL_FAILURE(sc.Sync());
  const uint64_t second = ReadDevice(sc.comm).completedTimeNs[kP2pSlot];
  ASSERT_GT(second, first);
  const uint64_t sleepNs = std::chrono::duration_cast<std::chrono::nanoseconds>(kSleep).count();
  EXPECT_GE(second - first, sleepNs * 9 / 10) << "the gap between completions is shorter than the host sleep";
  EXPECT_LE(second - first, sleepNs * 3) << "the gap between completions is far longer than the host sleep";
})

// gpuTimerOffsetNs exists so that completedTimeNs + gpuTimerOffsetNs is a time on the host steady clock
// (init.cc: offset = host midpoint - GPU timer). A completion read right after the stream drains must map to
// within 100 ms of the host clock now: the drain-to-read latency is microseconds and the calibration error is
// the launch round trip. The comm idles for 500 ms first so that a GPU clock that does not tick in
// nanoseconds drifts visibly away from the host clock between calibration and the op.
// KNOWN BUG: ticks are mixed with nanoseconds in the calibration, so the mapped time runs ~10x slow.
RAS_ISOLATED_TEST(RasProgressCounters, CompletionTimeMapsToTheHostClock, 1, CountersEnv(), []() {
  SelfComm sc;
  ASSERT_NO_FATAL_FAILURE(sc.Init(0));
  std::this_thread::sleep_for(kSleep);
  ASSERT_NO_FATAL_FAILURE(sc.Op());
  ASSERT_NO_FATAL_FAILURE(sc.Sync());
  const int64_t completion = (int64_t)ReadDevice(sc.comm).completedTimeNs[kP2pSlot];
  const int64_t hostNow = (int64_t)HostSteadyNs();
  const int64_t mapped = completion + sc.comm->gpuTimerOffsetNs;
  EXPECT_LE(std::llabs(hostNow - mapped), 100 * 1000 * 1000)
    << "completion maps " << (hostNow - mapped) / 1e6 << " ms away from the host clock";
})

// Two communicators on one device share the monitor's worker for that device, and each mirror reflects its own
// communicator's device block.
RAS_ISOLATED_TEST(RasProgressCounters, CommsOnOneDeviceCountAndMirrorSeparately, 1, CountersEnv(), []() {
  SelfComm a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0));
  ASSERT_NO_FATAL_FAILURE(b.Init(0));
  ASSERT_NE(a.comm->deviceCountersBlock, b.comm->deviceCountersBlock);
  for (int i = 0; i < 2; i++) ASSERT_NO_FATAL_FAILURE(a.Op());
  for (int i = 0; i < 5; i++) ASSERT_NO_FATAL_FAILURE(b.Op());
  ASSERT_NO_FATAL_FAILURE(a.Sync());
  ASSERT_NO_FATAL_FAILURE(b.Sync());
  const Block devA = ReadDevice(a.comm), devB = ReadDevice(b.comm);
  ExpectOnlySlot(devA, kP2pSlot, 2, "comm A");
  ExpectOnlySlot(devB, kP2pSlot, 5, "comm B");
  EXPECT_TRUE(WaitForMirror(a.comm, devA)) << "mirror A: " << Describe(ReadMirror(a.comm));
  EXPECT_TRUE(WaitForMirror(b.comm, devB)) << "mirror B: " << Describe(ReadMirror(b.comm));
})

// Destroying one communicator of a device unregisters only that one: the worker keeps mirroring the other.
RAS_ISOLATED_TEST(RasProgressCounters, DestroyingOneCommLeavesTheOthersMirrorWorking, 1, CountersEnv(), []() {
  SelfComm a, b;
  ASSERT_NO_FATAL_FAILURE(a.Init(0));
  ASSERT_NO_FATAL_FAILURE(b.Init(0));
  ASSERT_NO_FATAL_FAILURE(a.Op());
  for (int i = 0; i < 2; i++) ASSERT_NO_FATAL_FAILURE(b.Op());
  ASSERT_NO_FATAL_FAILURE(a.Sync());
  ASSERT_NO_FATAL_FAILURE(b.Sync());
  ASSERT_TRUE(WaitForMirror(b.comm, ReadDevice(b.comm)));
  a.Destroy();
  for (int i = 0; i < 3; i++) ASSERT_NO_FATAL_FAILURE(b.Op());
  ASSERT_NO_FATAL_FAILURE(b.Sync());
  const Block devB = ReadDevice(b.comm);
  ExpectOnlySlot(devB, kP2pSlot, 5, "comm B");
  EXPECT_TRUE(WaitForMirror(b.comm, devB)) << "mirror B: " << Describe(ReadMirror(b.comm));
})

} // namespace RcclUnitTesting
