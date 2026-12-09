/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ProfilerApiEventRank: group/collective/P2P API and kernel-launch event descriptors must carry
// the rank of the communicator they were issued on, not rank 0 (NVIDIA/nccl#2300).
// ProfilerNetPluginEvents: with a v6+ plugin, NetPlugin no longer switches on ProxyOp/ProxyStep events.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <functional>
#include <string>
#include <unordered_map>

#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "nccl_common.h"
#include "nccl_profiler.h"

namespace {

constexpr uint64_t kApiEvents =
    ncclProfileGroupApi | ncclProfileCollApi | ncclProfileP2pApi | ncclProfileKernelLaunch;

// Event types seen from a non-zero rank's context, and those reported with a rank other than
// the one that context was created for.
std::atomic<uint64_t> seenOnNonZeroRank{0}, wrongRank{0};

// The mask init() hands RCCL, the word RCCL gave it, and the proxy events started so far.
std::atomic<int> initMask{static_cast<int>(kApiEvents)};
std::atomic<int*> maskPtr{nullptr};
std::atomic<uint64_t> proxyEvents{0};

ncclResult_t rankStartEvent(void* context, void** eHandle, ncclProfilerEventDescr_v7_t* eDescr) {
  const int rank = *static_cast<int*>(context);
  if (eDescr->type & (ncclProfileProxyOp | ncclProfileProxyStep)) proxyEvents++;
  const uint64_t type = eDescr->type & kApiEvents;
  *eHandle = context;
  if (rank != 0) seenOnNonZeroRank |= type;
  if (eDescr->rank != rank) wrongRank |= type;
  return ncclSuccess;
}

} // namespace

// Loaded in-process via NCCL_PROFILER_PLUGIN=STATIC_PLUGIN; exported in test/CMakeLists.txt.
// Not const: HIP makes a const global an implicit __constant__, and the device pass then fails
// to link against these host-only callbacks.
extern "C" __attribute__((visibility("default"))) ncclProfiler_v7_t ncclProfiler_v7 = {
    "RankCheck",
    [](void** context, uint64_t, int* eActivationMask, const char*, int, int, int rank, ncclDebugLogger_t) {
      *context = new int(rank);
      *eActivationMask = initMask.load();
      maskPtr = eActivationMask;
      return ncclSuccess;
    },
    rankStartEvent, [](void*) { return ncclSuccess; },
    [](void*, ncclProfilerEventState_v7_t, ncclProfilerEventStateArgs_v7_t*) { return ncclSuccess; },
    [](void* context) { delete static_cast<int*>(context); return ncclSuccess; }};

namespace RcclUnitTesting {
namespace {

constexpr int kRanks = 2;
constexpr char kSkipFileEnv[] = "RCCL_UT_PROFILER_EVENTS_SKIP_FILE";

struct CollectiveResources {
  ncclComm_t comms[kRanks] = {};
  hipStream_t streams[kRanks] = {};
  float* buffers[kRanks] = {};
  bool completed = false;

  void Initialize(size_t count) {
    ASSERT_EQ(ncclCommInitAll(comms, kRanks, nullptr), ncclSuccess);
    for (int rank = 0; rank < kRanks; ++rank) {
      ASSERT_EQ(hipSetDevice(rank), hipSuccess);
      ASSERT_EQ(hipStreamCreate(&streams[rank]), hipSuccess);
      ASSERT_EQ(hipMalloc(&buffers[rank], count * sizeof(float)), hipSuccess);
      ASSERT_EQ(hipMemset(buffers[rank], 0, count * sizeof(float)), hipSuccess);
    }
  }

  void Synchronize() {
    for (int rank = 0; rank < kRanks; ++rank) {
      ASSERT_EQ(hipSetDevice(rank), hipSuccess);
      ASSERT_EQ(hipStreamSynchronize(streams[rank]), hipSuccess);
    }
  }

  void AllReduce(size_t count) {
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(ncclAllReduce(buffers[rank], buffers[rank], count, ncclFloat, ncclSum,
                             comms[rank], streams[rank]), ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    ASSERT_FALSE(::testing::Test::HasFailure());
    ASSERT_NO_FATAL_FAILURE(Synchronize());
  }

  ~CollectiveResources() {
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(hipSetDevice(rank), hipSuccess);
      if (comms[rank]) {
        EXPECT_EQ(completed ? ncclCommDestroy(comms[rank]) : ncclCommAbort(comms[rank]), ncclSuccess);
      }
    }
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(hipSetDevice(rank), hipSuccess);
      if (streams[rank]) EXPECT_EQ(hipStreamDestroy(streams[rank]), hipSuccess);
      if (buffers[rank]) EXPECT_EQ(hipFree(buffers[rank]), hipSuccess);
    }
  }
};

void RunIsolated(const std::string& name, const std::function<void()>& body,
                 std::unordered_map<std::string, std::string> environment = {}) {
  const std::string skipFile = "/tmp/rccl_ut_profiler_events_skip_" + std::to_string(getpid());
  std::remove(skipFile.c_str());
  environment[kSkipFileEnv] = skipFile;
  environment["NCCL_PROFILER_PLUGIN"] = "STATIC_PLUGIN";
  RUN_ISOLATED_TEST_WITH_ENV(name, [body]() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < kRanks) {
      SkipOrHandToParent(kSkipFileEnv, "requires at least 2 GPUs");
      return;
    }
    body();
  }, environment);
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) GTEST_SKIP() << reason;
}

}

// Isolated because the profiler plugin is loaded once per process, at the first communicator.
TEST(ProfilerApiEventRank, ApiEventsCarryCommRank) {
  RunIsolated("ProfilerApiEventRank.ApiEventsCarryCommRank", []() {
    constexpr size_t kCount = 1024;
    {
      CollectiveResources resources;
      ASSERT_NO_FATAL_FAILURE(resources.Initialize(3 * kCount));
      // Highest rank first, so the outermost group API event is opened on rank 1's communicator.
      ASSERT_EQ(ncclGroupStart(), ncclSuccess);
      for (int rank = kRanks - 1; rank >= 0; --rank) {
        const int peer = kRanks - 1 - rank;
        EXPECT_EQ(ncclAllReduce(resources.buffers[rank], resources.buffers[rank], kCount, ncclFloat, ncclSum,
                               resources.comms[rank], resources.streams[rank]), ncclSuccess);
        EXPECT_EQ(ncclSend(resources.buffers[rank] + kCount, kCount, ncclFloat, peer,
                          resources.comms[rank], resources.streams[rank]), ncclSuccess);
        EXPECT_EQ(ncclRecv(resources.buffers[rank] + 2 * kCount, kCount, ncclFloat, peer,
                          resources.comms[rank], resources.streams[rank]), ncclSuccess);
      }
      ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
      ASSERT_FALSE(::testing::Test::HasFailure());
      // Both streams first: rank 1's kernels can still reach rank 0's buffer after rank 0's stream is done.
      ASSERT_NO_FATAL_FAILURE(resources.Synchronize());
      resources.completed = true;
    }

    // Without this the rank check below would also pass for events that never arrived.
    ASSERT_EQ(seenOnNonZeroRank.load(), kApiEvents) << "API event types seen from rank 1 (bitmask)";
    EXPECT_EQ(wrongRank.load(), 0u) << "API event types reported with the wrong rank (bitmask)";
  });
}

// NetPlugin alone must not start ProxyOp/ProxyStep events; asking for ProxyOp afterwards proves the
// collective did run through the net proxy, so the first check is not vacuous.
TEST(ProfilerNetPluginEvents, NetPluginMaskStartsNoProxyEvents) {
  RunIsolated("ProfilerNetPluginEvents.NetPluginMaskStartsNoProxyEvents", []() {
    constexpr size_t kCount = 1 << 20;
    initMask = ncclProfileNetPlugin;
    uint64_t netOnly = 0;
    {
      CollectiveResources resources;
      ASSERT_NO_FATAL_FAILURE(resources.Initialize(kCount));
      ASSERT_NE(maskPtr.load(), nullptr) << "RCCL did not load the in-binary profiler";
      ASSERT_NO_FATAL_FAILURE(resources.AllReduce(kCount));
      netOnly = proxyEvents.load();
      // RCCL reads the mask through this pointer on every operation.
      __atomic_store_n(maskPtr.load(), ncclProfileNetPlugin | ncclProfileProxyOp, __ATOMIC_RELAXED);
      ASSERT_NO_FATAL_FAILURE(resources.AllReduce(kCount));
      resources.completed = true;
    }
    const uint64_t withProxyOp = proxyEvents.load() - netOnly;
    ASSERT_GT(withProxyOp, 0u) << "no ProxyOp events: the allreduce did not use the net transport";
    EXPECT_EQ(netOnly, 0u) << "ProxyOp/ProxyStep events started for a NetPlugin-only mask";
  }, {{"NCCL_P2P_DISABLE", "1"}, {"NCCL_SHM_DISABLE", "1"}});
}

} // namespace RcclUnitTesting
