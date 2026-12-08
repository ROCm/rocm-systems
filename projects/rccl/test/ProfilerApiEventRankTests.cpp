/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ProfilerApiEventRank: group/collective/P2P API and kernel-launch event descriptors must carry
// the rank of the communicator they were issued on, not rank 0 (NVIDIA/nccl#2300).
// ProfilerBatchedBroadcast: a broadcast batched through the AllGatherV path keeps its profiler
// activation mask, user tag and API event handles when it collapses into a regular collective task.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <atomic>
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

// Handed out for every GroupApi event, so a KernelLaunch event can name its parent, and for every
// Broadcast CollApi event, so a Broadcast Coll event can name its.
int groupApiHandle;
int bcastCollApiHandle;
std::atomic<int> bcastColl{0}, bcastCollWrongParent{0}, bcastCollWrongTag{0};
std::atomic<int> kernelLaunch{0}, kernelLaunchNoParent{0}, kernelLaunchWrongParent{0};

// Carried on the broadcast through ncclBroadcastConfig. NCCL reserves tags with the MSB set.
constexpr uint64_t kBcastUserTag = 0x0123456789abcdefull;

ncclResult_t rankStartEvent(void* context, void** eHandle, ncclProfilerEventDescr_v7_t* eDescr) {
  const int rank = *static_cast<int*>(context);
  const uint64_t type = eDescr->type & kApiEvents;
  *eHandle = context;
  if (rank != 0) seenOnNonZeroRank |= type;
  if (eDescr->rank != rank) wrongRank |= type;
  if (eDescr->type == ncclProfileGroupApi) {
    *eHandle = &groupApiHandle;
  } else if (eDescr->type == ncclProfileKernelLaunch) {
    // The plan takes this parent from the task's groupApiEventHandle, so a task that lost that
    // handle in the pool reports null here rather than failing outright.
    ++kernelLaunch;
    if (eDescr->parentObj == nullptr) ++kernelLaunchNoParent;
    else if (eDescr->parentObj != &groupApiHandle) ++kernelLaunchWrongParent;
  } else if (eDescr->type == ncclProfileCollApi && strcmp(eDescr->collApi.func, "Broadcast") == 0) {
    *eHandle = &bcastCollApiHandle;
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
      *eActivationMask = static_cast<int>(kApiEvents | ncclProfileColl);
      return ncclSuccess;
    },
    rankStartEvent, [](void*) { return ncclSuccess; },
    [](void*, ncclProfilerEventState_v7_t, ncclProfilerEventStateArgs_v7_t*) { return ncclSuccess; },
    [](void* context) { delete static_cast<int*>(context); return ncclSuccess; }};

namespace RcclUnitTesting {

namespace {

constexpr int kRanks = 2;

// The parent scores a GTEST_SKIP in its isolated child as a pass, so the child hands its skip back
// through this file.
constexpr char kSkipFileEnv[] = "RCCL_UT_PROFILER_API_SKIP_FILE";

// In the child: whether two GPUs are visible; if not, the skip goes to the parent.
bool hasTwoGpus() {
  int n = 0;
  if (hipGetDeviceCount(&n) == hipSuccess && n >= kRanks) return true;
  SkipOrHandToParent(kSkipFileEnv, "requires at least 2 GPUs");
  return false;
}

// Two communicators over the first two GPUs, each with a stream and a zeroed buffer of
// floatsPerRank floats. Void so that it can ASSERT; call it under ASSERT_NO_FATAL_FAILURE.
struct TwoRankComms {
  ncclComm_t comms[kRanks] = {};
  hipStream_t streams[kRanks] = {};
  float* bufs[kRanks] = {};

  void SetUp(size_t floatsPerRank) {
    ASSERT_EQ(ncclCommInitAll(comms, kRanks, nullptr), ncclSuccess);
    for (int r = 0; r < kRanks; ++r) {
      ASSERT_EQ(hipSetDevice(r), hipSuccess);
      ASSERT_EQ(hipStreamCreate(&streams[r]), hipSuccess);
      ASSERT_EQ(hipMalloc(&bufs[r], floatsPerRank * sizeof(float)), hipSuccess);
      ASSERT_EQ(hipMemset(bufs[r], 0, floatsPerRank * sizeof(float)), hipSuccess);
    }
  }

  // Both streams first: one rank's kernels can still reach another rank's buffer after that
  // rank's stream is done.
  void TearDown() {
    for (int r = 0; r < kRanks; ++r) {
      ASSERT_EQ(hipStreamSynchronize(streams[r]), hipSuccess);
    }
    for (int r = 0; r < kRanks; ++r) {
      ASSERT_EQ(ncclCommDestroy(comms[r]), ncclSuccess);
      ASSERT_EQ(hipStreamDestroy(streams[r]), hipSuccess);
      ASSERT_EQ(hipFree(bufs[r]), hipSuccess);
    }
  }
};

// Runs body in an isolated child and raises here a skip the child handed back.
void runIsolated(const std::string& name, const std::function<void()>& body,
                 std::unordered_map<std::string, std::string> env) {
  const std::string skipFile = "/tmp/rccl_ut_profiler_api_skip_" + std::to_string(getpid());
  std::remove(skipFile.c_str());
  env.emplace(kSkipFileEnv, skipFile);
  RUN_ISOLATED_TEST_WITH_ENV(name, body, env);
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) GTEST_SKIP() << reason;
}

} // namespace

// Isolated because the profiler plugin is loaded once per process, at the first communicator.
TEST(ProfilerApiEventRank, ApiEventsCarryCommRank) {
  runIsolated("ProfilerApiEventRank.ApiEventsCarryCommRank", []() {
    if (!hasTwoGpus()) return;
    constexpr size_t kCount = 1024;
    TwoRankComms fx;
    ASSERT_NO_FATAL_FAILURE(fx.SetUp(3 * kCount));
    // Highest rank first, so the outermost group API event is opened on rank 1's communicator.
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int r = kRanks - 1; r >= 0; --r) {
      const int peer = kRanks - 1 - r;
      ASSERT_EQ(ncclAllReduce(fx.bufs[r], fx.bufs[r], kCount, ncclFloat, ncclSum, fx.comms[r], fx.streams[r]),
                ncclSuccess);
      ASSERT_EQ(ncclSend(fx.bufs[r] + kCount, kCount, ncclFloat, peer, fx.comms[r], fx.streams[r]), ncclSuccess);
      ASSERT_EQ(ncclRecv(fx.bufs[r] + 2 * kCount, kCount, ncclFloat, peer, fx.comms[r], fx.streams[r]), ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    ASSERT_NO_FATAL_FAILURE(fx.TearDown());

    // Without this the rank check below would also pass for events that never arrived.
    ASSERT_EQ(seenOnNonZeroRank.load(), kApiEvents) << "API event types seen from rank 1 (bitmask)";
    EXPECT_EQ(wrongRank.load(), 0u) << "API event types reported with the wrong rank (bitmask)";
  }, {{"NCCL_PROFILER_PLUGIN", "STATIC_PLUGIN"}});
}

// NCCL_ALLGATHERV_ENABLE batches the broadcast and one root turns it back into a Broadcast task;
// NCCL_ALGO=Ring keeps it off the DDA path that skips enqueue.
TEST(ProfilerBatchedBroadcast, CollEventKeepsApiParent) {
  runIsolated("ProfilerBatchedBroadcast.CollEventKeepsApiParent", []() {
    if (!hasTwoGpus()) return;
    constexpr size_t kCount = 1024;
    TwoRankComms fx;
    ASSERT_NO_FATAL_FAILURE(fx.SetUp(kCount));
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
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int r = 0; r < kRanks; ++r) {
      ASSERT_EQ(ncclBroadcastConfig(fx.bufs[r], fx.bufs[r], kCount, ncclFloat, /*root=*/0, fx.comms[r],
                                    fx.streams[r], &config),
                ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    ASSERT_NO_FATAL_FAILURE(fx.TearDown());

    EXPECT_EQ(bcastColl.load(), kRanks) << "Broadcast Coll events (one per rank expected)";
    EXPECT_EQ(bcastCollWrongParent.load(), 0) << "Broadcast Coll events not parented to the Broadcast CollApi event";
    EXPECT_EQ(bcastCollWrongTag.load(), 0) << "Broadcast Coll events that lost the call's userProfilerTag";
    // The plan parents its KernelLaunch event on the task's groupApiEventHandle, so a task that
    // reached the plan without one reports a null parent instead of no event.
    ASSERT_GT(kernelLaunch.load(), 0) << "no KernelLaunch events arrived";
    EXPECT_EQ(kernelLaunchNoParent.load(), 0) << "KernelLaunch events with a null parent (lost groupApiEventHandle)";
    EXPECT_EQ(kernelLaunchWrongParent.load(), 0) << "KernelLaunch events parented to something other than the GroupApi event";
  }, {{"NCCL_PROFILER_PLUGIN", "STATIC_PLUGIN"}, {"NCCL_ALLGATHERV_ENABLE", "1"}, {"NCCL_ALGO", "Ring"},
      {"NCCL_CTA_POLICY", "0"}});
}

} // namespace RcclUnitTesting
