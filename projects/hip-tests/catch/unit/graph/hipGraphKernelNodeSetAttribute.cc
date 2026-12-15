/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_kernels.hh>

#include <hip/hip_cooperative_groups.h>

#define THREADS_PER_BLOCK 512

namespace {
constexpr std::array<hipAccessProperty, 3> kAccessProperties{
    hipAccessPropertyNormal, hipAccessPropertyStreaming, hipAccessPropertyPersisting};
}  // anonymous namespace

static bool CompareAccessPolicyWindow(const hipKernelNodeAttrValue& lhs,
                                      const hipKernelNodeAttrValue& rhs) {
  return lhs.accessPolicyWindow.base_ptr == rhs.accessPolicyWindow.base_ptr &&
         lhs.accessPolicyWindow.num_bytes == rhs.accessPolicyWindow.num_bytes &&
         lhs.accessPolicyWindow.hitRatio == rhs.accessPolicyWindow.hitRatio &&
         lhs.accessPolicyWindow.hitProp == rhs.accessPolicyWindow.hitProp &&
         lhs.accessPolicyWindow.missProp == rhs.accessPolicyWindow.missProp;
}

HIP_TEST_CASE(Unit_hipGraphKernelNodeSetAttribute_Positive_AccessPolicyWindow) {
  constexpr int N = 1024;

  const auto hit_prop = GENERATE(from_range(begin(kAccessProperties), end(kAccessProperties)));
  const auto miss_prop = GENERATE(from_range(begin(kAccessProperties), end(kAccessProperties) - 1));

  int *A_d, *B_d, *C_d;
  HIP_CHECK(hipMalloc(&A_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&B_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&C_d, sizeof(int) * N));

  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipKernelNodeParams node_params{};
  node_params.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  node_params.gridDim = dim3(N / THREADS_PER_BLOCK, 1, 1);
  node_params.blockDim = dim3(THREADS_PER_BLOCK, 1, 1);

  size_t N_elem{N};
  void* kernel_params[] = {&A_d, &B_d, &C_d, reinterpret_cast<void*>(&N_elem)};
  node_params.kernelParams = reinterpret_cast<void**>(kernel_params);

  hipGraphNode_t graph_node;
  HIP_CHECK(hipGraphAddKernelNode(&graph_node, graph, nullptr, 0, &node_params));

  int max_window_size;
  HIP_CHECK(
      hipDeviceGetAttribute(&max_window_size, hipDeviceAttributeAccessPolicyMaxWindowSize, 0));

  hipKernelNodeAttrValue node_attribute_1;
  node_attribute_1.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(A_d);
  node_attribute_1.accessPolicyWindow.num_bytes =
      std::min<unsigned long>(static_cast<unsigned long>(max_window_size), sizeof(int) * N);
  node_attribute_1.accessPolicyWindow.hitRatio = 0.6;
  node_attribute_1.accessPolicyWindow.hitProp = hit_prop;
  node_attribute_1.accessPolicyWindow.missProp = miss_prop;

  HIP_CHECK(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributeAccessPolicyWindow,
                                           &node_attribute_1));

  hipKernelNodeAttrValue node_attribute_2;
  HIP_CHECK(hipGraphKernelNodeGetAttribute(graph_node, hipKernelNodeAttributeAccessPolicyWindow,
                                           &node_attribute_2));

  REQUIRE(CompareAccessPolicyWindow(node_attribute_1, node_attribute_2));

  HIP_CHECK(hipGraphDestroy(graph));

  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
}

HIP_TEST_CASE(Unit_hipGraphKernelNodeSetAttribute_Positive_Cooperative) {
  CHECK_COOPERATIVE_LAUNCH_SUPPORT

  constexpr int N = 1024;

  int *A_d, *B_d, *C_d;
  HIP_CHECK(hipMalloc(&A_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&B_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&C_d, sizeof(int) * N));

  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipKernelNodeParams node_params{};
  node_params.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  node_params.gridDim = dim3(N / THREADS_PER_BLOCK, 1, 1);
  node_params.blockDim = dim3(THREADS_PER_BLOCK, 1, 1);

  size_t N_elem{N};
  void* kernel_params[] = {&A_d, &B_d, &C_d, reinterpret_cast<void*>(&N_elem)};
  node_params.kernelParams = reinterpret_cast<void**>(kernel_params);

  hipGraphNode_t graph_node;
  HIP_CHECK(hipGraphAddKernelNode(&graph_node, graph, nullptr, 0, &node_params));

  hipKernelNodeAttrValue node_attribute_1;
  node_attribute_1.cooperative = 2;

  HIP_CHECK(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributeCooperative,
                                           &node_attribute_1));

  hipKernelNodeAttrValue node_attribute_2;
  HIP_CHECK(hipGraphKernelNodeGetAttribute(graph_node, hipKernelNodeAttributeCooperative,
                                           &node_attribute_2));

  REQUIRE(node_attribute_1.cooperative == node_attribute_2.cooperative);

  HIP_CHECK(hipGraphDestroy(graph));

  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
}

// Each block publishes a value, the grid synchronizes, then each block reads its neighbour's
// value. The result is only correct when the launch is cooperative.
static __global__ void GridSyncNeighbourKernel(int* slots, int* out) {
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  if (threadIdx.x == 0) {
    slots[blockIdx.x] = blockIdx.x + 1;
  }
  grid.sync();
  if (threadIdx.x == 0) {
    out[blockIdx.x] = slots[(blockIdx.x + 1) % gridDim.x];
  }
}

// A node marked cooperative after it was added must be launched cooperatively.
HIP_TEST_CASE(Unit_hipGraphKernelNodeSetAttribute_Cooperative_GridSync) {
  CHECK_COOPERATIVE_LAUNCH_SUPPORT

  constexpr int kBlocks = 4;
  constexpr int kThreads = 64;
  constexpr size_t kBytes = kBlocks * sizeof(int);

  int *slots_d, *out_d;
  HIP_CHECK(hipMalloc(&slots_d, kBytes));
  HIP_CHECK(hipMalloc(&out_d, kBytes));
  HIP_CHECK(hipMemset(slots_d, 0, kBytes));
  HIP_CHECK(hipMemset(out_d, 0, kBytes));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  void* kernel_params[] = {&slots_d, &out_d};
  hipKernelNodeParams node_params{};
  node_params.func = reinterpret_cast<void*>(GridSyncNeighbourKernel);
  node_params.gridDim = dim3(kBlocks, 1, 1);
  node_params.blockDim = dim3(kThreads, 1, 1);
  node_params.kernelParams = kernel_params;

  hipGraphNode_t graph_node;
  HIP_CHECK(hipGraphAddKernelNode(&graph_node, graph, nullptr, 0, &node_params));

  hipKernelNodeAttrValue node_attribute{};
  node_attribute.cooperative = 1;
  HIP_CHECK(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributeCooperative,
                                           &node_attribute));

  hipGraphExec_t graph_exec;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  std::array<int, kBlocks> out_h{};
  HIP_CHECK(hipMemcpy(out_h.data(), out_d, kBytes, hipMemcpyDeviceToHost));
  for (int block = 0; block < kBlocks; ++block) {
    REQUIRE(out_h[block] == ((block + 1) % kBlocks) + 1);
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));

  HIP_CHECK(hipFree(slots_d));
  HIP_CHECK(hipFree(out_d));
}

static __global__ void CooperativeNoopKernel() {}

static dim3 OversizedCooperativeGrid() {
  constexpr int kThreads = 64;
  int blocks_per_sm = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, CooperativeNoopKernel,
                                                         kThreads, 0));
  int sm_count = 0;
  HIP_CHECK(hipDeviceGetAttribute(&sm_count, hipDeviceAttributeMultiprocessorCount, 0));
  const dim3 grid(2 * blocks_per_sm * sm_count + 1);
  HIP_CHECK_ERROR(hipLaunchCooperativeKernel(reinterpret_cast<void*>(CooperativeNoopKernel), grid,
                                             dim3(kThreads), nullptr, 0, nullptr),
                  hipErrorCooperativeLaunchTooLarge);
  return grid;
}

static hipGraphNode_t AddNoopNode(hipGraph_t graph, dim3 grid) {
  hipKernelNodeParams params{};
  params.func = reinterpret_cast<void*>(CooperativeNoopKernel);
  params.gridDim = grid;
  params.blockDim = dim3(64);
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&node, graph, nullptr, 0, &params));
  return node;
}

static int Cooperative(hipGraphNode_t node) {
  hipKernelNodeAttrValue value{};
  HIP_CHECK(hipGraphKernelNodeGetAttribute(node, hipKernelNodeAttributeCooperative, &value));
  return value.cooperative;
}

// CUDA takes (dst, src); HIP takes (src, dst). The NVIDIA wrapper forwards the arguments as given.
static hipError_t CopyAttributesTo(hipGraphNode_t dst, hipGraphNode_t src) {
#if HT_AMD
  return hipGraphKernelNodeCopyAttributes(src, dst);
#else
  return hipGraphKernelNodeCopyAttributes(dst, src);
#endif
}

// An oversized grid is rejected when the cooperative attribute is set or copied onto the node, and
// the node stays non-cooperative.
HIP_TEST_CASE(Unit_hipGraphKernelNodeSetAttribute_Negative_Cooperative_OversizedGrid) {
  CHECK_COOPERATIVE_LAUNCH_SUPPORT

  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  const hipGraphNode_t node = AddNoopNode(graph, OversizedCooperativeGrid());
  const hipGraphNode_t source = AddNoopNode(graph, dim3(1));

  hipKernelNodeAttrValue value{};
  value.cooperative = 1;
  HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(node, hipKernelNodeAttributeCooperative, &value),
                  hipErrorCooperativeLaunchTooLarge);
  REQUIRE(Cooperative(node) == 0);

  HIP_CHECK(hipGraphKernelNodeSetAttribute(source, hipKernelNodeAttributeCooperative, &value));
  HIP_CHECK_ERROR(CopyAttributesTo(node, source), hipErrorInvalidValue);
  REQUIRE(Cooperative(node) == 0);

  HIP_CHECK(hipGraphDestroy(graph));
}

// Priority enum: High = -1, Normal = 0, Low = 1. Values outside [-1, 1] are invalid.
HIP_TEST_CASE(Unit_hipGraphKernelNodeSetAttribute_Priority) {
  constexpr int N = 1024;

  HIP_CHECK(hipSetDevice(0));

  int *A_d, *B_d, *C_d;
  HIP_CHECK(hipMalloc(&A_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&B_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&C_d, sizeof(int) * N));

  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipKernelNodeParams node_params{};
  node_params.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  node_params.gridDim = dim3(N / THREADS_PER_BLOCK, 1, 1);
  node_params.blockDim = dim3(THREADS_PER_BLOCK, 1, 1);

  size_t N_elem{N};
  void* kernel_params[] = {&A_d, &B_d, &C_d, reinterpret_cast<void*>(&N_elem)};
  node_params.kernelParams = reinterpret_cast<void**>(kernel_params);

  hipGraphNode_t graph_node;
  HIP_CHECK(hipGraphAddKernelNode(&graph_node, graph, nullptr, 0, &node_params));

  SECTION("valid priority: High (-1)") {
    hipKernelNodeAttrValue node_attribute{};
    node_attribute.priority = -1;
    HIP_CHECK(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributePriority,
                                             &node_attribute));
  }

  SECTION("valid priority: Normal (0)") {
    hipKernelNodeAttrValue node_attribute{};
    node_attribute.priority = 0;
    HIP_CHECK(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributePriority,
                                             &node_attribute));
  }

  SECTION("valid priority: Low (1)") {
    hipKernelNodeAttrValue node_attribute{};
    node_attribute.priority = 1;
    HIP_CHECK(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributePriority,
                                             &node_attribute));
  }

  SECTION("out-of-range priority: below High (-2)") {
    hipKernelNodeAttrValue node_attribute{};
    node_attribute.priority = -2;
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributePriority,
                                                   &node_attribute),
                    hipErrorInvalidValue);
  }

  SECTION("out-of-range priority: above Low (2)") {
    hipKernelNodeAttrValue node_attribute{};
    node_attribute.priority = 2;
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(graph_node, hipKernelNodeAttributePriority,
                                                   &node_attribute),
                    hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphDestroy(graph));

  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
}

HIP_TEST_CASE(Unit_hipGraphKernelNodeSetAttribute_Negative_Parameters) {
  constexpr int N = 1024;

  int *A_d, *B_d, *C_d;
  HIP_CHECK(hipMalloc(&A_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&B_d, sizeof(int) * N));
  HIP_CHECK(hipMalloc(&C_d, sizeof(int) * N));

  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipKernelNodeParams node_params{};
  node_params.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  node_params.gridDim = dim3(N / THREADS_PER_BLOCK, 1, 1);
  node_params.blockDim = dim3(THREADS_PER_BLOCK, 1, 1);

  size_t N_elem{N};
  void* kernel_params[] = {&A_d, &B_d, &C_d, reinterpret_cast<void*>(&N_elem)};
  node_params.kernelParams = reinterpret_cast<void**>(kernel_params);

  hipGraphNode_t graph_node;
  HIP_CHECK(hipGraphAddKernelNode(&graph_node, graph, nullptr, 0, &node_params));

  int max_window_size;
  HIP_CHECK(
      hipDeviceGetAttribute(&max_window_size, hipDeviceAttributeAccessPolicyMaxWindowSize, 0));

  hipKernelNodeAttrValue node_attribute;
  node_attribute.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(A_d);
  node_attribute.accessPolicyWindow.num_bytes =
      std::min<unsigned long>(static_cast<unsigned long>(max_window_size), sizeof(int) * N);
  node_attribute.accessPolicyWindow.hitRatio = 0.6;
  node_attribute.accessPolicyWindow.hitProp = hipAccessPropertyPersisting;
  node_attribute.accessPolicyWindow.missProp = hipAccessPropertyStreaming;

  SECTION("node == nullptr") {
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        nullptr, hipKernelNodeAttributeAccessPolicyWindow, &node_attribute),
                    hipErrorInvalidValue);
  }

  SECTION("node is not a kernel node") {
    hipGraphNode_t empty_node;
    HIP_CHECK(hipGraphAddEmptyNode(&empty_node, graph, nullptr, 0));
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        empty_node, hipKernelNodeAttributeAccessPolicyWindow, &node_attribute),
                    hipErrorInvalidValue);
  }

  SECTION("invalid attribute") {
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(graph_node, static_cast<hipKernelNodeAttrID>(-1),
                                                   &node_attribute),
                    hipErrorInvalidValue);
  }

#if HT_AMD  // segfaults on NVIDIA
  SECTION("value == nullptr") {
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        graph_node, hipKernelNodeAttributeAccessPolicyWindow, nullptr),
                    hipErrorInvalidValue);
  }
#endif

  SECTION("accessPolicyWindow.num_bytes > accessPolicyMaxWindowSize") {
    node_attribute.accessPolicyWindow.num_bytes = max_window_size + 1;
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        graph_node, hipKernelNodeAttributeAccessPolicyWindow, &node_attribute),
                    hipErrorInvalidValue);
  }

  SECTION("accessPolicyWindow.hitRatio < 0") {
    node_attribute.accessPolicyWindow.hitRatio = -0.6;
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        graph_node, hipKernelNodeAttributeAccessPolicyWindow, &node_attribute),
                    hipErrorInvalidValue);
  }

  SECTION("accessPolicyWindow.hitRatio > 1.0") {
    node_attribute.accessPolicyWindow.hitRatio = 1.1;
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        graph_node, hipKernelNodeAttributeAccessPolicyWindow, &node_attribute),
                    hipErrorInvalidValue);
  }

  SECTION("accessPolicyWindow.missProp == hipAccessPropertyPersisting") {
    node_attribute.accessPolicyWindow.missProp = hipAccessPropertyPersisting;
    HIP_CHECK_ERROR(hipGraphKernelNodeSetAttribute(
                        graph_node, hipKernelNodeAttributeAccessPolicyWindow, &node_attribute),
                    hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphDestroy(graph));

  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
}
