/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <vector>

namespace {

__global__ void incrementKernel(unsigned int* counters, int index) {
  atomicAdd(&counters[index], 1u);
}

size_t freeDeviceMemory() {
  size_t free_bytes = 0, total_bytes = 0;
  HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
  return free_bytes;
}

}  // namespace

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

/**
 * Test Description
 * ------------------------
 *    - Instantiates, launches, synchronizes and destroys a graph with independent branches,
 *      in a loop. Destroying the exec right after the synchronize usually leaves its last
 *      reference to the launch completion callback.
 *    - Device memory must not grow over the loop: each destroyed exec releases the internal
 *      streams it ran the branches on.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_LaunchedBranchedGraph_NoMemoryGrowth) {
  constexpr int kNodes = 20;
  constexpr int kWarmupIterations = 20;
  constexpr int kIterations = 200;
  constexpr size_t kMaxGrowthBytes = 64 * 1024 * 1024;

  unsigned int* counters = nullptr;
  HIP_CHECK(hipMalloc(&counters, kNodes * sizeof(unsigned int)));
  HIP_CHECK(hipMemset(counters, 0, kNodes * sizeof(unsigned int)));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  // Each odd node depends on the node before it: ten independent branches of two kernels.
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t prev = nullptr;
  for (int i = 0; i < kNodes; ++i) {
    int index = i;
    void* args[] = {&counters, &index};
    hipKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(incrementKernel);
    params.gridDim = dim3(1);
    params.blockDim = dim3(1);
    params.kernelParams = args;
    const bool chained = (i % 2) == 1;
    hipGraphNode_t node = nullptr;
    HIP_CHECK(hipGraphAddKernelNode(&node, graph, chained ? &prev : nullptr, chained ? 1 : 0,
                                    &params));
    prev = node;
  }

  auto launchAndDestroy = [&]() {
    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graphExec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipGraphExecDestroy(graphExec));
  };

  // Warm up one-off allocations away from the measurement.
  for (int i = 0; i < kWarmupIterations; ++i) {
    launchAndDestroy();
  }
  HIP_CHECK(hipDeviceSynchronize());
  const size_t free_before = freeDeviceMemory();

  for (int i = 0; i < kIterations; ++i) {
    launchAndDestroy();
  }
  HIP_CHECK(hipDeviceSynchronize());
  const size_t free_after = freeDeviceMemory();

  const size_t growth = (free_before > free_after) ? (free_before - free_after) : 0;
  INFO("device memory growth over " << kIterations << " iterations: " << growth << " bytes");
  REQUIRE(growth <= kMaxGrowthBytes);

  std::vector<unsigned int> host_counters(kNodes);
  HIP_CHECK(hipMemcpy(host_counters.data(), counters, kNodes * sizeof(unsigned int),
                      hipMemcpyDeviceToHost));
  for (int i = 0; i < kNodes; ++i) {
    INFO("node " << i);
    REQUIRE(host_counters[i] == kWarmupIterations + kIterations);
  }

  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(counters));
}

/**
 * End doxygen group GraphTest.
 * @}
 */
