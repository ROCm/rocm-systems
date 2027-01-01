/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ProfilerApiEventRank: group/collective/P2P API and kernel-launch event descriptors must carry
// the rank of the communicator they were issued on, not rank 0 (NVIDIA/nccl#2300).
// ProfilerNetPluginEvents: with a v6+ plugin, NetPlugin no longer switches on ProxyOp/ProxyStep events.
// ProfilerBatchedBroadcast: a broadcast batched through the AllGatherV path keeps its profiler
// activation mask, user tag and API event handles when it collapses into a regular collective task.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>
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
std::atomic<int> initMask{static_cast<int>(kApiEvents | ncclProfileColl)};
std::atomic<int*> maskPtr{nullptr};
std::atomic<uint64_t> proxyEvents{0};

// Handed out for every GroupApi event, so a KernelLaunch event can name its parent, and for every
// Broadcast CollApi event, so a Broadcast Coll event can name its.
int groupApiHandle;
std::atomic<int> groupStarts{0}, groupStops{0}, collApiStarts{0}, collApiWrongParent{0};
int bcastCollApiHandle;
std::atomic<int> bcastColl{0}, bcastCollWrongParent{0}, bcastCollWrongTag{0};
std::atomic<int> kernelLaunch{0}, kernelLaunchNoParent{0}, kernelLaunchWrongParent{0};

// Carried on the broadcast through ncclBroadcastConfig. NCCL reserves tags with the MSB set.
constexpr uint64_t kBcastUserTag = 0x0123456789abcdefull;

ncclResult_t rankStartEvent(void* context, void** eHandle, ncclProfilerEventDescr_v7_t* eDescr) {
  const int rank = *static_cast<int*>(context);
  if (eDescr->type & (ncclProfileProxyOp | ncclProfileProxyStep)) proxyEvents++;
  const uint64_t type = eDescr->type & kApiEvents;
  *eHandle = context;
  if (rank != 0) seenOnNonZeroRank |= type;
  if (eDescr->rank != rank) wrongRank |= type;
  if (eDescr->type == ncclProfileGroupApi) {
    ++groupStarts;
    *eHandle = &groupApiHandle;
  } else if (eDescr->type == ncclProfileKernelLaunch) {
    // The plan takes this parent from the task's groupApiEventHandle, so a task that lost that
    // handle in the pool reports null here rather than failing outright.
    ++kernelLaunch;
    if (eDescr->parentObj == nullptr) ++kernelLaunchNoParent;
    else if (eDescr->parentObj != &groupApiHandle) ++kernelLaunchWrongParent;
  } else if (eDescr->type == ncclProfileCollApi) {
    ++collApiStarts;
    if (eDescr->parentObj != &groupApiHandle) ++collApiWrongParent;
    if (strcmp(eDescr->collApi.func, "Broadcast") == 0) *eHandle = &bcastCollApiHandle;
  } else if (eDescr->type == ncclProfileColl && strcmp(eDescr->coll.func, "Broadcast") == 0) {
    ++bcastColl;
    if (eDescr->parentObj != &bcastCollApiHandle) ++bcastCollWrongParent;
    if (eDescr->coll.userTag != kBcastUserTag) ++bcastCollWrongTag;
  }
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
    rankStartEvent,
    [](void* handle) {
      if (handle == &groupApiHandle) ++groupStops;
      return ncclSuccess;
    },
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

TEST(ProfilerApiEventRank, NestedGroupKeepsBothCallsUnderOneGroup) {
  RunIsolated("ProfilerApiEventRank.NestedGroupKeepsBothCallsUnderOneGroup", []() {
    constexpr size_t kCount = 1024;
    initMask = ncclProfileGroupApi | ncclProfileCollApi;
    CollectiveResources resources;
    ASSERT_NO_FATAL_FAILURE(resources.Initialize(kCount));
    ASSERT_NE(maskPtr.load(), nullptr) << "RCCL did not load the in-binary profiler";
    groupStarts = groupStops = collApiStarts = collApiWrongParent = 0;

    // One AllReduce call per rank on the same host thread. The inner group must not stop the outer event.
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    EXPECT_EQ(ncclAllReduce(resources.buffers[0], resources.buffers[0], kCount, ncclFloat, ncclSum,
                            resources.comms[0], resources.streams[0]), ncclSuccess);
    EXPECT_EQ(ncclGroupStart(), ncclSuccess);
    EXPECT_EQ(ncclGroupEnd(), ncclSuccess);
    const int startsAfterInner = groupStarts.load();
    const int stopsAfterInner = groupStops.load();
    EXPECT_EQ(ncclAllReduce(resources.buffers[1], resources.buffers[1], kCount, ncclFloat, ncclSum,
                            resources.comms[1], resources.streams[1]), ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    ASSERT_FALSE(::testing::Test::HasFailure());
    ASSERT_NO_FATAL_FAILURE(resources.Synchronize());
    resources.completed = true;

    EXPECT_EQ(startsAfterInner, 1);
    EXPECT_EQ(stopsAfterInner, 0);
    EXPECT_EQ(groupStarts.load(), 1);
    EXPECT_EQ(groupStops.load(), 1);
    EXPECT_EQ(collApiStarts.load(), 2);
    EXPECT_EQ(collApiWrongParent.load(), 0);
  }, {{"NCCL_ALGO", "Ring"}});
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

// NCCL_ALLGATHERV_ENABLE batches the broadcast and one root turns it back into a Broadcast task;
// NCCL_ALGO=Ring keeps it off the DDA path that skips enqueue.
TEST(ProfilerBatchedBroadcast, CollEventKeepsApiParent) {
  RunIsolated("ProfilerBatchedBroadcast.CollEventKeepsApiParent", []() {
    constexpr size_t kCount = 1024;
    // Only userProfilerTag carries meaning here, so coll.userTag below can only come from the
    // batched task. CTAPolicy has to be spelled out even though it names the comm default:
    // collTaskAppend admits a config onto the batched path only when it is schedule-neutral, and
    // that test compares config.CTAPolicy against the comm's before anything resolves
    // NCCL_CONFIG_UNDEF_INT to it. Left unset, this broadcast would take the regular path, where
    // the task is given its tag and handles directly and the copies under test never run. The
    // comm's own policy comes from NCCL_CTA_POLICY, which the env map below pins to the same
    // value so that the caller's environment cannot move the comm away from this one.
    ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
    config.userProfilerTag = kBcastUserTag;
    config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
    {
      CollectiveResources resources;
      ASSERT_NO_FATAL_FAILURE(resources.Initialize(kCount));
      ASSERT_EQ(ncclGroupStart(), ncclSuccess);
      for (int rank = 0; rank < kRanks; ++rank) {
        EXPECT_EQ(ncclBroadcastConfig(resources.buffers[rank], resources.buffers[rank], kCount, ncclFloat,
                                     0, resources.comms[rank], resources.streams[rank], &config), ncclSuccess);
      }
      ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
      ASSERT_FALSE(::testing::Test::HasFailure());
      ASSERT_NO_FATAL_FAILURE(resources.Synchronize());
      resources.completed = true;
    }

    EXPECT_EQ(bcastColl.load(), kRanks) << "Broadcast Coll events (one per rank expected)";
    EXPECT_EQ(bcastCollWrongParent.load(), 0) << "Broadcast Coll events not parented to the Broadcast CollApi event";
    EXPECT_EQ(bcastCollWrongTag.load(), 0) << "Broadcast Coll events that lost the call's userProfilerTag";
    // The plan parents its KernelLaunch event on the task's groupApiEventHandle, so a task that
    // reached the plan without one reports a null parent instead of no event.
    ASSERT_GT(kernelLaunch.load(), 0) << "no KernelLaunch events arrived";
    EXPECT_EQ(kernelLaunchNoParent.load(), 0) << "KernelLaunch events with a null parent (lost groupApiEventHandle)";
    EXPECT_EQ(kernelLaunchWrongParent.load(), 0) << "KernelLaunch events parented to something other than the GroupApi event";
  }, {{"NCCL_ALLGATHERV_ENABLE", "1"}, {"NCCL_ALGO", "Ring"},
      {"NCCL_CTA_POLICY", "0"}});
}

} // namespace RcclUnitTesting
