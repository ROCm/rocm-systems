/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipGraphLaunch hipGraphLaunch
 * @{
 * @ingroup GraphTest
 * Tests for the HW queues used by the internal streams of a graph. Streams may share HW queues,
 * but a graph branch must not be queued behind an unrelated task when that can be avoided.
 * The queue limit is read at HIP init, hence CMake runs the tests with GPU_MAX_HW_QUEUES set.
 */

#include <hip_test_common.hh>

#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

namespace {

constexpr int kChain = 24;  // Long enough to keep the graph on several streams

// Runs until the host sets the flag
__global__ void WaitForHostKernel(volatile int* flag) {
  while (*flag == 0) {
  }
}

__global__ void AddKernel(int* out, int value) { *out += value; }

__global__ void BusyKernel(int* out, int loops) {
  volatile int count = 0;
  for (int i = 0; i < loops; ++i) count += 1;
  *out += count - loops;
}

__global__ void JoinKernel(int* data) { data[2] += data[0] + data[1]; }

// Counts a meeting if the kernel in the other branch starts before this one gives up
__global__ void MeetKernel(int* mine, int* other, int* meetings) {
  const int round = *mine + 1;
  __atomic_store_n(mine, round, __ATOMIC_SEQ_CST);
  for (int i = 0; i < 200000; ++i) {
    if (__atomic_load_n(other, __ATOMIC_SEQ_CST) >= round) {
      *meetings += 1;
      break;
    }
  }
}

bool FinishesInTime(hipStream_t stream) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (std::chrono::steady_clock::now() < deadline) {
    const hipError_t status = hipStreamQuery(stream);
    if (status == hipSuccess) return true;
    REQUIRE(status == hipErrorNotReady);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

// Captures a fork and join of two kernel chains
hipGraphExec_t CreateForkJoin(hipStream_t main, hipStream_t branch, int* data) {
  hipEvent_t fork, join;
  HIP_CHECK(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
  HIP_CHECK(hipEventCreateWithFlags(&join, hipEventDisableTiming));

  hipGraph_t graph;
  HIP_CHECK(hipStreamBeginCapture(main, hipStreamCaptureModeGlobal));
  AddKernel<<<1, 1, 0, main>>>(data, 1);
  HIP_CHECK(hipEventRecord(fork, main));
  HIP_CHECK(hipStreamWaitEvent(branch, fork, 0));
  for (int i = 0; i < kChain; ++i) {
    AddKernel<<<1, 1, 0, main>>>(data, 1);
    AddKernel<<<1, 1, 0, branch>>>(data + 1, 1);
  }
  HIP_CHECK(hipEventRecord(join, branch));
  HIP_CHECK(hipStreamWaitEvent(main, join, 0));
  JoinKernel<<<1, 1, 0, main>>>(data);
  HIP_CHECK(hipStreamEndCapture(main, &graph));

  hipGraphExec_t exec;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(fork));
  HIP_CHECK(hipEventDestroy(join));
  return exec;
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Occupies another stream with a kernel which runs until the host releases it, then launches
 *    a graph with two branches. The launch stream isn't blocked, so the graph must finish before
 *    the release and produce the right result.
 * Test source
 * ------------------------
 *  - unit/graph/hipGraphQueueSelection.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.17
 */
TEST_CASE("Unit_hipGraphLaunch_NotBlockedByUnrelatedStream", "[graph][queue_selection][level_2]") {
  constexpr int kGraphs = 8;  // Internal streams of the graphs cover all HW queues

  hipStream_t main, branch, other;
  HIP_CHECK(hipStreamCreateWithFlags(&main, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&branch, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&other, hipStreamNonBlocking));
  hipEvent_t ready;
  HIP_CHECK(hipEventCreateWithFlags(&ready, hipEventDisableTiming));

  int* data;
  HIP_CHECK(hipMalloc(&data, 3 * sizeof(int)));
  int* flag;
  HIP_CHECK(hipHostMalloc(&flag, sizeof(int), hipHostMallocCoherent));
  volatile int* release = flag;

  std::vector<hipGraphExec_t> graphs;
  for (int i = 0; i < kGraphs; ++i) graphs.push_back(CreateForkJoin(main, branch, data));
  for (auto graph : graphs) HIP_CHECK(hipGraphLaunch(graph, main));
  HIP_CHECK(hipStreamSynchronize(main));

  int checked = 0;
  int blocked = 0;
  for (int i = 0; i < kGraphs; ++i) {
    HIP_CHECK(hipMemsetAsync(data, 0, 3 * sizeof(int), main));
    HIP_CHECK(hipStreamSynchronize(main));
    *release = 0;
    // The launch stream has work when the other stream gets its HW queue, so they don't share one
    BusyKernel<<<1, 1, 0, main>>>(data, 20000);
    HIP_CHECK(hipEventRecord(ready, main));
    HIP_CHECK(hipStreamWaitEvent(other, ready, 0));
    WaitForHostKernel<<<1, 1, 0, other>>>(flag);

    // Sharing would be legal, but then the graph can't finish either
    AddKernel<<<1, 1, 0, main>>>(data, 0);
    const bool main_runs = FinishesInTime(main);
    HIP_CHECK(hipGraphLaunch(graphs[i], main));
    if (main_runs) {
      ++checked;
      if (!FinishesInTime(main)) ++blocked;
    }

    *release = 1;
    HIP_CHECK(hipStreamSynchronize(other));

    int result[3];
    HIP_CHECK(hipMemcpyAsync(result, data, sizeof(result), hipMemcpyDeviceToHost, main));
    HIP_CHECK(hipStreamSynchronize(main));
    INFO("graph " << i);
    REQUIRE(result[0] == kChain + 1);
    REQUIRE(result[1] == kChain);
    REQUIRE(result[2] == 2 * kChain + 1);
  }
  INFO(blocked << " of " << checked << " graphs waited for the unrelated stream");
  REQUIRE(checked > 0);
  CHECK(blocked == 0);

  for (auto graph : graphs) HIP_CHECK(hipGraphExecDestroy(graph));
  HIP_CHECK(hipHostFree(flag));
  HIP_CHECK(hipFree(data));
  HIP_CHECK(hipEventDestroy(ready));
  for (auto stream : {main, branch, other}) HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 *  - Makes the launch stream wait for a kernel of another stream and launches a graph with two
 *    branches meanwhile. The kernel can't delay the graph any further, so the branches must
 *    still run at the same time.
 * Test source
 * ------------------------
 *  - unit/graph/hipGraphQueueSelection.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.17
 */
TEST_CASE("Unit_hipGraphLaunch_BranchesOverlapAfterWait", "[graph][queue_selection][level_2]") {
  constexpr int kLaunches = 16;

  hipStream_t main, branch, other;
  HIP_CHECK(hipStreamCreateWithFlags(&main, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&branch, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&other, hipStreamNonBlocking));
  hipEvent_t fork, join, done, last;
  for (auto event : {&fork, &join, &done, &last}) {
    HIP_CHECK(hipEventCreateWithFlags(event, hipEventDisableTiming));
  }

  int *meetings, *flags;
  HIP_CHECK(hipMalloc(&meetings, 2 * sizeof(int)));
  HIP_CHECK(hipMemsetAsync(meetings, 0, 2 * sizeof(int), main));
  HIP_CHECK(hipStreamSynchronize(main));
  HIP_CHECK(hipHostMalloc(&flags, 64 * sizeof(int), hipHostMallocCoherent));
  std::fill(flags, flags + 64, 0);
  volatile int* release = flags;

  hipGraph_t graph;
  HIP_CHECK(hipStreamBeginCapture(main, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipEventRecord(fork, main));
  HIP_CHECK(hipStreamWaitEvent(branch, fork, 0));
  MeetKernel<<<1, 1, 0, main>>>(flags + 16, flags + 32, meetings);
  MeetKernel<<<1, 1, 0, branch>>>(flags + 32, flags + 16, meetings + 1);
  HIP_CHECK(hipEventRecord(join, branch));
  HIP_CHECK(hipStreamWaitEvent(main, join, 0));
  HIP_CHECK(hipStreamEndCapture(main, &graph));
  hipGraphExec_t exec;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));

  for (int i = 0; i < kLaunches; ++i) {
    *release = 0;
    WaitForHostKernel<<<1, 1, 0, other>>>(flags);
    HIP_CHECK(hipEventRecord(done, other));
    HIP_CHECK(hipStreamWaitEvent(main, done, 0));
    HIP_CHECK(hipEventRecord(last, other));  // Not waited for, but takes no time
    HIP_CHECK(hipGraphLaunch(exec, main));
    *release = 1;
    HIP_CHECK(hipStreamSynchronize(main));
    HIP_CHECK(hipStreamSynchronize(other));
  }

  int result[2];
  HIP_CHECK(hipMemcpyAsync(result, meetings, sizeof(result), hipMemcpyDeviceToHost, main));
  HIP_CHECK(hipStreamSynchronize(main));
  CHECK(result[0] == kLaunches);
  CHECK(result[1] == kLaunches);

  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipHostFree(flags));
  HIP_CHECK(hipFree(meetings));
  for (auto event : {fork, join, done, last}) HIP_CHECK(hipEventDestroy(event));
  for (auto stream : {main, branch, other}) HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 *  - Launches a graph repeatedly without waiting, while other streams come and go with work of
 *    different length. The internal stream changes HW queues between replays in flight, which
 *    must not reorder them.
 * Test source
 * ------------------------
 *  - unit/graph/hipGraphQueueSelection.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.17
 */
TEST_CASE("Unit_hipGraphLaunch_ReplayOrderAcrossQueues", "[graph][queue_selection][level_2]") {
  constexpr int kRounds = 40;
  constexpr int kReplays = 16;
  constexpr int kStreams = 4;

  hipStream_t main, branch;
  HIP_CHECK(hipStreamCreateWithFlags(&main, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&branch, hipStreamNonBlocking));
  std::vector<hipStream_t> others(kStreams);
  for (auto& stream : others) HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  int *data, *scratch;
  HIP_CHECK(hipMalloc(&data, 3 * sizeof(int)));
  HIP_CHECK(hipMalloc(&scratch, kStreams * sizeof(int)));
  HIP_CHECK(hipMemsetAsync(data, 0, 3 * sizeof(int), main));
  hipGraphExec_t graph = CreateForkJoin(main, branch, data);

  int expected[3] = {0, 0, 0};
  for (int round = 0; round < kRounds; ++round) {
    for (int i = 0; i < kReplays; ++i) {
      const int busy = (round + i) % kStreams;
      for (int k = 0; k < 8 * busy; ++k) {
        AddKernel<<<1, 1, 0, others[busy]>>>(scratch + busy, 1);
      }
      HIP_CHECK(hipGraphLaunch(graph, main));
      expected[0] += kChain + 1;
      expected[1] += kChain;
      expected[2] += expected[0] + expected[1];  // Depends on the order of the replays
    }
    HIP_CHECK(hipStreamSynchronize(main));
    int result[3];
    HIP_CHECK(hipMemcpyAsync(result, data, sizeof(result), hipMemcpyDeviceToHost, main));
    HIP_CHECK(hipStreamSynchronize(main));
    INFO("round " << round);
    for (int i = 0; i < 3; ++i) REQUIRE(result[i] == expected[i]);
  }

  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipGraphExecDestroy(graph));
  HIP_CHECK(hipFree(scratch));
  HIP_CHECK(hipFree(data));
  for (auto stream : others) HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipStreamDestroy(branch));
  HIP_CHECK(hipStreamDestroy(main));
}

/**
 * End doxygen group GraphTest.
 * @}
 */
