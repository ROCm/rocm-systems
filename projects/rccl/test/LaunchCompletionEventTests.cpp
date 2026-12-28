/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// launchCompletionEvent: HIP has no launch-completion attribute, so RCCL records the event just before the kernel.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/ResourceGuards.hpp"

namespace RcclUnitTesting {
namespace {

constexpr size_t kCount = 4096;
constexpr int kMaxCalls = 2;
constexpr float kScalar = 2.0f;
constexpr auto kHoldLimit = std::chrono::seconds(60);
constexpr auto kPollLimit = std::chrono::seconds(30);

struct Rank {
  RCCLTestGuards::NcclCommAutoGuard comm{nullptr};
  RCCLTestGuards::HipStreamAutoGuard streams[kMaxCalls];
  RCCLTestGuards::DeviceBufferAutoGuard buf{nullptr};
  RCCLTestGuards::HipEventAutoGuard event{nullptr};
  ncclRedOp_t op = ncclSum;
};

// PreMulSum makes even one rank launch a kernel; with ncclSum one rank only copies, and copies record no event.
void setUpRanks(std::vector<Rank>& ranks, int nRanks) {
  std::vector<ncclComm_t> comms(nRanks, nullptr);
  std::vector<int> devs(nRanks);
  std::iota(devs.begin(), devs.end(), 0);
  ASSERT_EQ(ncclCommInitAll(comms.data(), nRanks, devs.data()), ncclSuccess);
  ranks.resize(nRanks);
  float scalar = kScalar;
  for (int r = 0; r < nRanks; ++r) {
    Rank& k = ranks[r];
    k.comm.set(comms[r]);
    ASSERT_EQ(hipSetDevice(r), hipSuccess);
    for (auto& stream : k.streams) {
      ASSERT_EQ(hipStreamCreateWithFlags(stream.ptr(), hipStreamNonBlocking), hipSuccess);
    }
    ASSERT_EQ(hipEventCreateWithFlags(k.event.ptr(), hipEventDisableTiming), hipSuccess);
    ASSERT_EQ(hipMalloc(k.buf.ptr(), kMaxCalls * kCount * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(k.buf.get(), 0, kMaxCalls * kCount * sizeof(float)), hipSuccess);
    ASSERT_EQ(ncclRedOpCreatePreMulSum(&k.op, &scalar, ncclFloat, ncclScalarHostImmediate, k.comm.get()),
              ncclSuccess);
  }
}

// Call i allreduces slice i in place on streams[i % nStreams], with the event if i < eventCalls. First error wins.
ncclResult_t groupedAllReduce(std::vector<Rank>& ranks, int calls, int eventCalls, int nStreams = 1) {
  ncclResult_t res = ncclGroupStart();
  for (int i = 0; i < calls; ++i) {
    for (Rank& k : ranks) {
      ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
      config.launchCompletionEvent = i < eventCalls ? k.event.get() : nullptr;
      float* slice = static_cast<float*>(k.buf.get()) + i * kCount;
      if (res == ncclSuccess) {
        res = ncclAllReduceConfig(slice, slice, kCount, ncclFloat, k.op, k.comm.get(), k.streams[i % nStreams].get(),
                                  &config);
      }
    }
  }
  ncclResult_t end = ncclGroupEnd();
  return res != ncclSuccess ? res : end;
}

// Connection setup and kernel loading happen here, not while streams are held.
void warmUp(std::vector<Rank>& ranks, int nStreams) {
  ASSERT_EQ(groupedAllReduce(ranks, kMaxCalls, /*eventCalls=*/0, nStreams), ncclSuccess);
  for (Rank& k : ranks) {
    for (int s = 0; s < nStreams; ++s) ASSERT_EQ(hipStreamSynchronize(k.streams[s].get()), hipSuccess);
    ASSERT_EQ(hipEventQuery(k.event.get()), hipSuccess) << "an event never recorded reports complete";
  }
}

void holdUntilOpen(void* open) {
  auto deadline = std::chrono::steady_clock::now() + kHoldLimit;
  while (!static_cast<std::atomic<bool>*>(open)->load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Holds streams until release() or destruction. One flag opens them all: HIP may run host functions on one thread.
class StreamHold {
public:
  ~StreamHold() { release(); }
  hipError_t add(hipStream_t stream) {
    held_.push_back(stream);
    return hipLaunchHostFunc(stream, holdUntilOpen, &open_);
  }
  void release() {
    open_ = true;
    for (hipStream_t stream : held_) (void)hipStreamSynchronize(stream);
    held_.clear();
  }

private:
  std::atomic<bool> open_{false};
  std::vector<hipStream_t> held_;
};

// Polls until event leaves hipErrorNotReady or kPollLimit passes.
hipError_t waitForEvent(hipEvent_t event) {
  auto deadline = std::chrono::steady_clock::now() + kPollLimit;
  hipError_t err;
  while ((err = hipEventQuery(event)) == hipErrorNotReady && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return err;
}

// With every stream held each event must stay pending; without eventInConfig the test records it (the control).
void runHeldAllReduce(int nRanks, int nStreams, bool eventInConfig) {
  std::vector<Rank> ranks;
  ASSERT_NO_FATAL_FAILURE(setUpRanks(ranks, nRanks));
  ASSERT_NO_FATAL_FAILURE(warmUp(ranks, nStreams));
  {
    StreamHold hold;
    for (Rank& k : ranks) {
      for (int s = 0; s < nStreams; ++s) ASSERT_EQ(hold.add(k.streams[s].get()), hipSuccess);
    }
    ASSERT_EQ(groupedAllReduce(ranks, nStreams, eventInConfig ? 1 : 0, nStreams), ncclSuccess);
    for (Rank& k : ranks) {
      if (!eventInConfig) {
        ASSERT_EQ(hipEventRecord(k.event.get(), k.streams[0].get()), hipSuccess);
      }
      EXPECT_EQ(hipEventQuery(k.event.get()), hipErrorNotReady)
        << nRanks << " rank(s), " << nStreams << " stream(s): the event is not behind the held streams";
    }
  }
  for (Rank& k : ranks) EXPECT_EQ(hipEventQuery(k.event.get()), hipSuccess) << nRanks << " rank(s)";
}

// Only rank 1 is held, so rank 0's kernel waits on its peer: rank 0's event completes only if it precedes the kernel.
void runPeerHeldAllReduce(int nStreams) {
  std::vector<Rank> ranks;
  ASSERT_NO_FATAL_FAILURE(setUpRanks(ranks, 2));
  ASSERT_NO_FATAL_FAILURE(warmUp(ranks, nStreams));
  RCCLTestGuards::HipStreamAutoGuard side{nullptr};
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipStreamCreateWithFlags(side.ptr(), hipStreamNonBlocking), hipSuccess);
  StreamHold hold;
  // Held side work keeps rank 0's event pending until NCCL records it again, so a missing record fails too.
  ASSERT_EQ(hold.add(side.get()), hipSuccess);
  ASSERT_EQ(hipEventRecord(ranks[0].event.get(), side.get()), hipSuccess);
  for (int s = 0; s < nStreams; ++s) ASSERT_EQ(hold.add(ranks[1].streams[s].get()), hipSuccess);
  ASSERT_EQ(groupedAllReduce(ranks, nStreams, /*eventCalls=*/1, nStreams), ncclSuccess);
  EXPECT_EQ(waitForEvent(ranks[0].event.get()), hipSuccess)
    << nStreams << " stream(s): rank 0's event was recorded after its kernel, which waits on held rank 1, or never";
  for (int s = 0; s < nStreams; ++s) {
    EXPECT_EQ(hipStreamQuery(ranks[0].streams[s].get()), hipErrorNotReady) << "rank 0's kernel finished without rank 1";
  }
  hold.release();
  for (Rank& k : ranks) {
    for (int s = 0; s < nStreams; ++s) EXPECT_EQ(hipStreamSynchronize(k.streams[s].get()), hipSuccess);
    EXPECT_EQ(hipEventQuery(k.event.get()), hipSuccess) << nStreams << " stream(s)";
  }
}

// Sets slice 0 of rank r's buffer to r + 1, after the work already queued on its first stream.
void fillRanks(std::vector<Rank>& ranks) {
  for (size_t r = 0; r < ranks.size(); ++r) {
    std::vector<float> host(kCount, static_cast<float>(r + 1));
    hipStream_t stream = ranks[r].streams[0].get();
    ASSERT_EQ(hipMemcpyAsync(ranks[r].buf.get(), host.data(), kCount * sizeof(float), hipMemcpyHostToDevice, stream),
              hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
  }
}

// After one allreduce over fillRanks' values, every rank's slice 0 holds kScalar * (1 + 2 + ... + nRanks).
void expectReduced(std::vector<Rank>& ranks) {
  size_t n = ranks.size();
  float expected = kScalar * n * (n + 1) / 2;
  for (Rank& k : ranks) {
    std::vector<float> host(kCount);
    ASSERT_EQ(hipStreamSynchronize(k.streams[0].get()), hipSuccess);
    ASSERT_EQ(hipMemcpy(host.data(), k.buf.get(), kCount * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(std::count(host.begin(), host.end(), expected), static_cast<std::ptrdiff_t>(kCount))
      << n << " rank(s): elements equal to " << expected;
  }
}

int gpuCount() {
  int n = 0;
  return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}

// The parent scores a GTEST_SKIP in its isolated child as a pass, so the child hands its skip back through this file.
constexpr char kSkipFileEnv[] = "RCCL_UT_LAUNCH_EVENT_SKIP_FILE";

// In the child: whether n GPUs are visible; if not, the skip goes to the parent.
bool hasGpus(int n) {
  if (gpuCount() >= n) return true;
  SkipOrHandToParent(kSkipFileEnv, n == 1 ? "requires at least one GPU" : "requires at least two GPUs");
  return false;
}

// Runs body in an isolated child and raises here a skip the child handed back.
void runIsolated(const std::string& name, const std::function<void()>& body) {
  const std::string skipFile = "/tmp/rccl_ut_launch_event_skip_" + std::to_string(getpid());
  std::remove(skipFile.c_str());
  RUN_ISOLATED_TEST_WITH_ENV(name, body, {{kSkipFileEnv, skipFile}});
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) GTEST_SKIP() << reason;
}

} // namespace

// One rank takes ncclLaunchOneRank; two ranks take ncclLaunchKernel with one stream, then with two streams per comm.
TEST(LaunchCompletionEvent, RecordedOnCollectiveStream) {
  runIsolated("LaunchCompletionEvent.RecordedOnCollectiveStream", []() {
    if (!hasGpus(1)) return;
    for (int n = 1; n <= std::min(gpuCount(), 2); ++n) ASSERT_NO_FATAL_FAILURE(runHeldAllReduce(n, 1, true));
    if (gpuCount() >= 2) ASSERT_NO_FATAL_FAILURE(runHeldAllReduce(2, 2, true));
  });
}

TEST(LaunchCompletionEvent, RecordedBeforeKernel) {
  runIsolated("LaunchCompletionEvent.RecordedBeforeKernel", []() {
    if (!hasGpus(2)) return;
    for (int nStreams = 1; nStreams <= kMaxCalls; ++nStreams) {
      ASSERT_NO_FATAL_FAILURE(runPeerHeldAllReduce(nStreams));
    }
  });
}

TEST(LaunchCompletionEvent, SecondEventInGroupIsInvalidUsage) {
  runIsolated("LaunchCompletionEvent.SecondEventInGroupIsInvalidUsage", []() {
    if (!hasGpus(1)) return;
    for (int n = 1; n <= std::min(gpuCount(), 2); ++n) {
      std::vector<Rank> ranks;
      ASSERT_NO_FATAL_FAILURE(setUpRanks(ranks, n));
      EXPECT_EQ(groupedAllReduce(ranks, 2, /*eventCalls=*/2), ncclInvalidUsage)
        << n << " rank(s): a group takes at most one launch-completion event per communicator";
      // The rejection must leave the communicators usable; an aborted one would leave the data unreduced.
      ASSERT_NO_FATAL_FAILURE(fillRanks(ranks));
      EXPECT_EQ(groupedAllReduce(ranks, 1, /*eventCalls=*/1), ncclSuccess) << n << " rank(s)";
      ASSERT_NO_FATAL_FAILURE(expectReduced(ranks));
    }
  });
}

// One rank with ncclSum launches no kernel (a no-op in place, a copy out of place), and only kernel launches record.
TEST(LaunchCompletionEvent, OneRankCopyRecordsNoEvent) {
  runIsolated("LaunchCompletionEvent.OneRankCopyRecordsNoEvent", []() {
    if (!hasGpus(1)) return;
    std::vector<Rank> ranks;
    ASSERT_NO_FATAL_FAILURE(setUpRanks(ranks, 1));
    Rank& k = ranks[0];
    float* buf = static_cast<float*>(k.buf.get());
    hipStream_t stream = k.streams[0].get();
    ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
    config.launchCompletionEvent = k.event.get();
    StreamHold hold;
    ASSERT_EQ(hold.add(stream), hipSuccess);
    for (float* send : {buf, buf + kCount}) {
      ASSERT_EQ(ncclAllReduceConfig(send, buf, kCount, ncclFloat, ncclSum, k.comm.get(), stream, &config), ncclSuccess);
      EXPECT_EQ(hipEventQuery(k.event.get()), hipSuccess)
        << (send == buf ? "in place" : "out of place") << ": the event was recorded though no kernel was launched";
    }
    EXPECT_EQ(hipStreamQuery(stream), hipErrorNotReady) << "the stream was not held, so the check proves nothing";
  });
}

// The held-stream flow with no event in the config: an event the test records after the collective also stays pending.
TEST(LaunchCompletionEvent, ControlTestRecordedEvent) {
  runIsolated("LaunchCompletionEvent.ControlTestRecordedEvent", []() {
    if (!hasGpus(1)) return;
    for (int n = 1; n <= std::min(gpuCount(), 2); ++n) ASSERT_NO_FATAL_FAILURE(runHeldAllReduce(n, 1, false));
  });
}

} // namespace RcclUnitTesting
