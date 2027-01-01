/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <vector>

/**
 * @addtogroup hipGraphExecDestroy hipGraphExecDestroy
 * @{
 * @ingroup GraphTest
 * `hipGraphExecDestroy(hipGraphExec_t graphExec)` -
 * Destroys an executable graph
 */

/**
 * Test Description
 * ------------------------
 *    - Test to verify API behavior with invalid arguments:
 *        -# GraphExec is nullptr
 *        -# GraphExec is uninitialized
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Negative_Parameters) {
  SECTION("Pass hipGraphExecDestroy with nullptr") {
    HIP_CHECK_ERROR(hipGraphExecDestroy(nullptr), hipErrorInvalidValue);
  }

  SECTION("Pass hipGraphExecDestroy with un-initilze structure") {
    hipGraphExec_t graph_exec{};
    HIP_CHECK_ERROR(hipGraphExecDestroy(graph_exec), hipErrorInvalidValue);
  }
}

/**
 * Test Description
 * ------------------------
 *    - Basic positive test for hipGraphExecDestroy
 *    - create an executable graph and then destroy it
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_Basic) {
  hipGraph_t graph;
  hipGraphExec_t graphExec;
  hipStream_t streamForGraph;
  hipGraphNode_t memsetNode;

  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipStreamCreate(&streamForGraph));

  char* devData;
  HIP_CHECK(hipMalloc(&devData, 1024));
  hipMemsetParams memsetParams{};
  memset(&memsetParams, 0, sizeof(memsetParams));
  memsetParams.dst = reinterpret_cast<void*>(devData);
  memsetParams.value = 0;
  memsetParams.pitch = 0;
  memsetParams.elementSize = sizeof(char);
  memsetParams.width = 1024;
  memsetParams.height = 1;
  HIP_CHECK(hipGraphAddMemsetNode(&memsetNode, graph, nullptr, 0, &memsetParams));

  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  REQUIRE(graphExec != nullptr);
  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));

  HIP_CHECK(hipFree(devData));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
}

namespace {

__global__ void graphExecDestroyDelayKernel(uint64_t waitCycles) {
  const uint64_t start = clock64();
  while (clock64() - start < waitCycles) {
  }
}

struct UserObjectSignal {
  std::mutex mutex;
  std::condition_variable cv;
  bool destroyed = false;
};

void onUserObjectDestroy(void* data) {
  auto* state = static_cast<UserObjectSignal*>(data);
  {
    std::scoped_lock lock(state->mutex);
    state->destroyed = true;
  }
  state->cv.notify_all();
}

hipGraph_t buildMultiBranchGraph(uint64_t* waitCycles, int levels = 2, int width = 4,
                                 std::vector<hipGraphNode_t>* leafNodes = nullptr) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipKernelNodeParams params{};
  params.func = reinterpret_cast<void*>(graphExecDestroyDelayKernel);
  params.gridDim = dim3(1);
  params.blockDim = dim3(1);
  void* args[] = {waitCycles};
  params.kernelParams = args;

  std::vector<hipGraphNode_t> prev;
  for (int level = 0; level < levels; ++level) {
    std::vector<hipGraphNode_t> cur;
    cur.reserve(width);
    for (int w = 0; w < width; ++w) {
      hipGraphNode_t node = nullptr;
      HIP_CHECK(hipGraphAddKernelNode(&node, graph, prev.empty() ? nullptr : prev.data(),
                                      prev.size(), &params));
      cur.push_back(node);
    }
    prev = std::move(cur);
  }
  if (leafNodes != nullptr) {
    *leafNodes = std::move(prev);
  }
  return graph;
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *    - Verify destroying a multi-branch executable graph while launches are still
 *      in flight completes cleanly and invokes retained user-object destructors
 *      without requiring a subsequent HIP API call.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.3
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_InFlightMultiStream) {
  int clockRateKhz = 0;
  HIP_CHECK(hipDeviceGetAttribute(&clockRateKhz, hipDeviceAttributeClockRate, 0));
  // ~5 ms per kernel node so launches remain in flight when hipGraphExecDestroy runs.
  uint64_t waitCycles = static_cast<uint64_t>(clockRateKhz) * 5;

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  hipGraph_t graph = buildMultiBranchGraph(&waitCycles);

  UserObjectSignal signal;
  hipUserObject_t userObj = nullptr;
  HIP_CHECK(hipUserObjectCreate(&userObj, &signal, onUserObjectDestroy, 1,
                                hipUserObjectNoDestructorSync));
  HIP_CHECK(hipGraphRetainUserObject(graph, userObj, 1, 0));

  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));

  constexpr int kLaunches = 4;
  for (int i = 0; i < kLaunches; ++i) {
    HIP_CHECK(hipGraphLaunch(graphExec, stream));
  }
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipUserObjectRelease(userObj, 1));

  {
    std::unique_lock lock(signal.mutex);
    const bool completed =
        signal.cv.wait_for(lock, std::chrono::seconds(10), [&]() { return signal.destroyed; });
    REQUIRE(completed);
  }

  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 *    - Verify destroying a multi-branch executable graph while launches are in flight
 *      interoperates cleanly with hipDeviceGraphMemTrim(), hipDeviceReset(), and
 *      cross-device instantiation.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.3
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_InFlightTrimAndReset) {
  int clockRateKhz = 0;
  HIP_CHECK(hipDeviceGetAttribute(&clockRateKhz, hipDeviceAttributeClockRate, 0));
  uint64_t waitCycles = static_cast<uint64_t>(clockRateKhz) * 2;

  SECTION("In-flight destroy followed by hipDeviceGraphMemTrim") {
    int memPoolSupport = 0;
    HIP_CHECK(hipDeviceGetAttribute(&memPoolSupport, hipDeviceAttributeMemoryPoolsSupported, 0));
    if (!memPoolSupport) {
      HIP_SKIP_TEST("Runtime doesn't support Memory Pool. Skip the test case.");
    }

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    std::vector<hipGraphNode_t> leaves;
    hipGraph_t graph = buildMultiBranchGraph(&waitCycles, 2, 4, &leaves);

    hipMemAccessDesc accessDesc{};
    accessDesc.location.type = hipMemLocationTypeDevice;
    accessDesc.location.id = 0;
    accessDesc.flags = hipMemAccessFlagsProtReadWrite;

    hipMemAllocNodeParams allocParams{};
    allocParams.bytesize = 4096;
    allocParams.poolProps.allocType = hipMemAllocationTypePinned;
    allocParams.poolProps.location.type = hipMemLocationTypeDevice;
    allocParams.poolProps.location.id = 0;
    allocParams.accessDescs = &accessDesc;
    allocParams.accessDescCount = 1;

    hipGraphNode_t allocNode = nullptr;
    HIP_CHECK(
        hipGraphAddMemAllocNode(&allocNode, graph, leaves.data(), leaves.size(), &allocParams));
    REQUIRE(allocParams.dptr != nullptr);

    hipGraphNode_t freeNode = nullptr;
    HIP_CHECK(hipGraphAddMemFreeNode(&freeNode, graph, &allocNode, 1, allocParams.dptr));

    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphDestroy(graph));

    HIP_CHECK(hipGraphLaunch(graphExec, stream));
    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipDeviceGraphMemTrim(0));
    HIP_CHECK(hipStreamDestroy(stream));
  }

  SECTION("In-flight destroy followed by hipDeviceReset") {
    HIP_CHECK(hipSetDevice(0));
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    hipGraph_t graph = buildMultiBranchGraph(&waitCycles);
    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphDestroy(graph));

    HIP_CHECK(hipGraphLaunch(graphExec, stream));
    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipDeviceReset());

    // Confirm device 0 remains usable after reset.
    hipStream_t postResetStream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&postResetStream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamSynchronize(postResetStream));
    HIP_CHECK(hipStreamDestroy(postResetStream));
  }

  SECTION("Cross-device instantiate and in-flight destroy followed by reset") {
    if (HipTest::getDeviceCount() < 2) {
      HIP_SKIP_TEST("Requires at least 2 devices.");
    }

    HIP_CHECK(hipSetDevice(0));
    hipStream_t stream0 = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream0, hipStreamNonBlocking));
    hipGraph_t graph = buildMultiBranchGraph(&waitCycles);

    HIP_CHECK(hipSetDevice(1));
    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipGraphLaunch(graphExec, stream0));
    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipStreamSynchronize(stream0));
    HIP_CHECK(hipDeviceGraphMemTrim(0));
    HIP_CHECK(hipDeviceReset());
  }
}

/**
 * End doxygen group GraphTest.
 * @}
 */
