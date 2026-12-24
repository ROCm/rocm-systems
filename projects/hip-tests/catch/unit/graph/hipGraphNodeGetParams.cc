/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>

#include <cstring>

/**
 * @addtogroup hipGraphNodeGetParams hipGraphNodeGetParams
 * @{
 * @ingroup GraphTest
 * `hipError_t hipGraphNodeGetParams(hipGraphNode_t node, hipGraphNodeParams* nodeParams);`
 * - Returns a graph node's type and parameters through the generic hipGraphNodeParams.
 */

#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= 13020)

static __global__ void AddOneKernel(int* data) { *data += 1; }

#if HT_AMD
static __device__ int deviceSymbol;
#endif

static void HostCallback(void* user_data) { static_cast<void>(user_data); }

namespace {

hipGraphNodeParams GetParams(hipGraphNode_t node) {
  hipGraphNodeParams params{};
  HIP_CHECK(hipGraphNodeGetParams(node, &params));
  return params;
}

}  // anonymous namespace

/**
 * Test Description
 * ------------------------
 * - For each node type hipGraphNodeParams describes, hipGraphNodeGetParams reports the type and
 *   the parameters the node was created with.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphNodeGetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphNodeGetParams_Positive_NodeTypes) {
  constexpr size_t kBytes = 256;
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  int* device_buffer = nullptr;
  int* second_buffer = nullptr;
  HIP_CHECK(hipMalloc(&device_buffer, kBytes));
  HIP_CHECK(hipMalloc(&second_buffer, kBytes));
  hipGraphNode_t node = nullptr;

  SECTION("Kernel") {
    void* kernel_args[] = {&device_buffer};
    hipKernelNodeParams kernel_params{};
    kernel_params.func = reinterpret_cast<void*>(AddOneKernel);
    kernel_params.gridDim = dim3(1);
    kernel_params.blockDim = dim3(1);
    kernel_params.kernelParams = kernel_args;
    HIP_CHECK(hipGraphAddKernelNode(&node, graph, nullptr, 0, &kernel_params));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeKernel);
    REQUIRE(params.kernel.func == kernel_params.func);
    REQUIRE(params.kernel.gridDim.x == 1);
    REQUIRE(params.kernel.blockDim.x == 1);
  }

  SECTION("3D memcpy") {
    hipMemcpy3DParms copy_params{};
    copy_params.srcPtr = make_hipPitchedPtr(second_buffer, kBytes, kBytes, 1);
    copy_params.dstPtr = make_hipPitchedPtr(device_buffer, kBytes, kBytes, 1);
    copy_params.extent = make_hipExtent(kBytes, 1, 1);
    copy_params.kind = hipMemcpyDeviceToDevice;
    HIP_CHECK(hipGraphAddMemcpyNode(&node, graph, nullptr, 0, &copy_params));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeMemcpy);
    REQUIRE(params.memcpy.copyParams.srcPtr.ptr == second_buffer);
    REQUIRE(params.memcpy.copyParams.dstPtr.ptr == device_buffer);
    REQUIRE(params.memcpy.copyParams.extent.width == kBytes);
    REQUIRE(params.memcpy.copyParams.kind == hipMemcpyDeviceToDevice);
  }

#if HT_AMD
  // The NVIDIA backend does not promise how it describes a 1D copy, or that the description
  // can be set back.
  SECTION("1D memcpy is described as a linear 3D copy") {
    HIP_CHECK(hipGraphAddMemcpyNode1D(&node, graph, nullptr, 0, device_buffer, second_buffer,
                                      kBytes, hipMemcpyDeviceToDevice));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeMemcpy);
    const hipMemcpy3DParms& copy_params = params.memcpy.copyParams;
    REQUIRE(copy_params.srcArray == nullptr);
    REQUIRE(copy_params.dstArray == nullptr);
    REQUIRE(copy_params.srcPtr.ptr == second_buffer);
    REQUIRE(copy_params.dstPtr.ptr == device_buffer);
    REQUIRE(copy_params.extent.width == kBytes);
    REQUIRE(copy_params.extent.height == 1);
    REQUIRE(copy_params.extent.depth == 1);
    REQUIRE(copy_params.kind == hipMemcpyDeviceToDevice);

    // The description is one hipGraphNodeSetParams accepts back.
    hipGraphNodeParams round_trip = params;
    HIP_CHECK(hipGraphNodeSetParams(node, &round_trip));
  }
#endif  // HT_AMD

  SECTION("Memset") {
    hipMemsetParams memset_params{};
    memset_params.dst = device_buffer;
    memset_params.value = 7;
    memset_params.elementSize = 1;
    memset_params.width = kBytes;
    memset_params.height = 1;
    HIP_CHECK(hipGraphAddMemsetNode(&node, graph, nullptr, 0, &memset_params));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeMemset);
    REQUIRE(params.memset.dst == device_buffer);
    REQUIRE(params.memset.value == 7);
    REQUIRE(params.memset.width == kBytes);
  }

  SECTION("Host") {
    int user_data = 0;
    hipHostNodeParams host_params{};
    host_params.fn = HostCallback;
    host_params.userData = &user_data;
    HIP_CHECK(hipGraphAddHostNode(&node, graph, nullptr, 0, &host_params));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeHost);
    REQUIRE(reinterpret_cast<void*>(params.host.fn) == reinterpret_cast<void*>(HostCallback));
    REQUIRE(params.host.userData == &user_data);
  }

  SECTION("Child graph") {
    hipGraph_t child = nullptr;
    HIP_CHECK(hipGraphCreate(&child, 0));
    HIP_CHECK(hipGraphAddChildGraphNode(&node, graph, nullptr, 0, child));
    hipGraph_t embedded = nullptr;
    HIP_CHECK(hipGraphChildGraphNodeGetGraph(node, &embedded));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeGraph);
    REQUIRE(params.graph.graph == embedded);
    // A query reports Invalid rather than the creation-time ownership, so the params can't be
    // fed straight back into a create call with the node's own graph.
    REQUIRE(params.graph.ownership == hipGraphChildGraphOwnershipInvalid);
    HIP_CHECK(hipGraphDestroy(child));
  }

  SECTION("Moved child graph") {
    hipGraph_t child = nullptr;
    HIP_CHECK(hipGraphCreate(&child, 0));
    hipGraphNodeParams add_params{};
    add_params.type = hipGraphNodeTypeGraph;
    add_params.graph.graph = child;
    add_params.graph.ownership = hipGraphChildGraphOwnershipMove;
    // The parent owns and destroys the moved graph, so `child` is not destroyed here.
    HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &add_params));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeGraph);
    REQUIRE(params.graph.graph == child);
    REQUIRE(params.graph.ownership == hipGraphChildGraphOwnershipInvalid);
  }

  SECTION("Event record and wait") {
    hipEvent_t event = nullptr;
    HIP_CHECK(hipEventCreate(&event));
    HIP_CHECK(hipGraphAddEventRecordNode(&node, graph, nullptr, 0, event));
    hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeEventRecord);
    REQUIRE(params.eventRecord.event == event);
    HIP_CHECK(hipGraphAddEventWaitNode(&node, graph, nullptr, 0, event));
    params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeWaitEvent);
    REQUIRE(params.eventWait.event == event);
    HIP_CHECK(hipEventDestroy(event));
  }

  SECTION("Memory allocation and free") {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipMemAllocNodeParams alloc_params{};
    alloc_params.poolProps.allocType = hipMemAllocationTypePinned;
    alloc_params.poolProps.location.type = hipMemLocationTypeDevice;
    alloc_params.poolProps.location.id = device;
    alloc_params.bytesize = kBytes;
    hipGraphNode_t alloc_node = nullptr;
    HIP_CHECK(hipGraphAddMemAllocNode(&alloc_node, graph, nullptr, 0, &alloc_params));
    hipGraphNodeParams params = GetParams(alloc_node);
    REQUIRE(params.type == hipGraphNodeTypeMemAlloc);
    REQUIRE(params.alloc.bytesize == kBytes);
    REQUIRE(params.alloc.dptr == alloc_params.dptr);

    HIP_CHECK(hipGraphAddMemFreeNode(&node, graph, &alloc_node, 1, alloc_params.dptr));
    params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeMemFree);
    REQUIRE(params.free.dptr == alloc_params.dptr);
  }

  SECTION("Empty") {
    HIP_CHECK(hipGraphAddEmptyNode(&node, graph, nullptr, 0));
    REQUIRE(GetParams(node).type == hipGraphNodeTypeEmpty);
  }

#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= 13050)
  SECTION("Batch memcpy") {
    void* dsts[] = {device_buffer};
    void* srcs[] = {second_buffer};
    size_t sizes[] = {kBytes};
    hipMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    size_t attrs_idx = 0;
    hipGraphNodeParams add_params{};
    add_params.type = hipGraphNodeTypeMemcpyBatch;
    add_params.memcpyBatch.count = 1;
    add_params.memcpyBatch.dsts = dsts;
    add_params.memcpyBatch.srcs = srcs;
    add_params.memcpyBatch.sizes = sizes;
    add_params.memcpyBatch.attrs = &attr;
    add_params.memcpyBatch.attrsIdxs = &attrs_idx;
    add_params.memcpyBatch.numAttrs = 1;
    HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &add_params));
    const hipGraphNodeParams params = GetParams(node);
    REQUIRE(params.type == hipGraphNodeTypeMemcpyBatch);
    REQUIRE(params.memcpyBatch.count == 1);
    REQUIRE(params.memcpyBatch.dsts[0] == device_buffer);
    REQUIRE(params.memcpyBatch.srcs[0] == second_buffer);
    REQUIRE(params.memcpyBatch.sizes[0] == kBytes);
  }
#endif

  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(device_buffer));
  HIP_CHECK(hipFree(second_buffer));
}

/**
 * Test Description
 * ------------------------
 * - hipGraphNodeGetParams rejects a null output pointer and an invalid node with
 *   hipErrorInvalidValue, and returns hipErrorNotSupported for nodes hipGraphNodeParams cannot
 *   describe, leaving the output untouched.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphNodeGetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphNodeGetParams_Negative_Parameters) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t empty_node = nullptr;
  HIP_CHECK(hipGraphAddEmptyNode(&empty_node, graph, nullptr, 0));
  hipGraphNodeParams params{};

  SECTION("Null output") {
    HIP_CHECK_ERROR(hipGraphNodeGetParams(empty_node, nullptr), hipErrorInvalidValue);
  }

  SECTION("Null node") {
    HIP_CHECK_ERROR(hipGraphNodeGetParams(nullptr, &params), hipErrorInvalidValue);
  }

#if HT_AMD
  // The NVIDIA backend describes a symbol copy as an ordinary memcpy node.
  SECTION("Memcpy from a symbol") {
    int* device_buffer = nullptr;
    HIP_CHECK(hipMalloc(&device_buffer, sizeof(int)));
    hipGraphNode_t symbol_node = nullptr;
    HIP_CHECK(hipGraphAddMemcpyNodeFromSymbol(&symbol_node, graph, nullptr, 0, device_buffer,
                                              &HIP_SYMBOL(deviceSymbol), sizeof(int), 0,
                                              hipMemcpyDeviceToDevice));
    params.type = hipGraphNodeTypeHost;
    HIP_CHECK_ERROR(hipGraphNodeGetParams(symbol_node, &params), hipErrorNotSupported);
    REQUIRE(params.type == hipGraphNodeTypeHost);
    HIP_CHECK(hipFree(device_buffer));
  }
#endif  // HT_AMD

  static_cast<void>(hipGetLastError());
  HIP_CHECK(hipGraphDestroy(graph));
}

#endif

/**
* End doxygen group GraphTest.
* @}
*/
