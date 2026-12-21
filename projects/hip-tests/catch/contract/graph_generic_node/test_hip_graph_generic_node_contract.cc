/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <contract_cleanup.hh>

namespace {
constexpr size_t kByteCount = 64;

hipMemsetParams MakeByteMemsetParams(void* device_ptr, unsigned int value) {
  hipMemsetParams params{};
  params.dst = device_ptr;
  params.value = value;
  params.pitch = kByteCount;
  params.elementSize = sizeof(uint8_t);
  params.width = kByteCount;
  params.height = 1;
  return params;
}

// Wraps a byte-memset in the unified generic node parameter structure.
hipGraphNodeParams MakeMemsetNodeParams(void* device_ptr, unsigned int value) {
  hipGraphNodeParams params{};
  params.type = hipGraphNodeTypeMemset;
  // hipGraphNodeParams::memset is hipMemsetParams on AMD, but on the NVIDIA
  // backend it maps to cudaMemsetParamsV2 while hipMemsetParams maps to the V1
  // struct - two distinct types, so a whole-struct assignment does not compile
  // there. Copy the shared fields individually, which is portable on both
  // backends; V2's extra ctx field stays zero-initialized (current context).
  const hipMemsetParams memset_params = MakeByteMemsetParams(device_ptr, value);
  params.memset.dst = memset_params.dst;
  params.memset.pitch = memset_params.pitch;
  params.memset.value = memset_params.value;
  params.memset.elementSize = memset_params.elementSize;
  params.memset.width = memset_params.width;
  params.memset.height = memset_params.height;
  return params;
}

// Instantiates and launches the graph once, then reads the first byte of the
// device buffer back to the host so the memset effect can be asserted.
uint8_t LaunchAndReadFirstByte(hipGraph_t graph, void* device_ptr) {
  hipGraphExec_t exec = nullptr;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipGraphLaunch(exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  uint8_t host = 0;
  HIP_CHECK(hipMemcpy(&host, device_ptr, sizeof(host), hipMemcpyDeviceToHost));

  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipGraphExecDestroy(exec));
  return host;
}
}  // namespace

// @asserts: hipGraphAddNode - a memset node added via the generic entry point reports its type and launches the requested byte value
HIP_TEST_CASE(Contract_GraphGenericNode_HipGraphAddNode_AddMemsetNode_LaunchesExpectedValue) {
  hip::contract::ContractCleanup cleanup;
  void* device_ptr = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;

  HIP_CHECK(hipMalloc(&device_ptr, kByteCount));
  cleanup.Add([device_ptr] { (void)hipFree(device_ptr); });
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  // A memset node added through the generic hipGraphAddNode entry point must
  // behave exactly like one added through the typed hipGraphAddMemsetNode
  // entry point: launching the graph writes the requested byte value.
  hipGraphNodeParams params = MakeMemsetNodeParams(device_ptr, 0x5A);
  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &params));

  // The added node reports the generic memset type it was created with.
  hipGraphNodeType type{};
  HIP_CHECK(hipGraphNodeGetType(node, &type));
  REQUIRE(type == hipGraphNodeTypeMemset);

  REQUIRE(LaunchAndReadFirstByte(graph, device_ptr) == 0x5A);
}

// @asserts: hipGraphNodeSetParams - re-parameterizing a node before instantiation makes the launched graph reflect the updated value
HIP_TEST_CASE(Contract_GraphGenericNode_HipGraphNodeSetParams_Default_UpdatesValueBeforeInstantiate) {
  hip::contract::ContractCleanup cleanup;
  void* device_ptr = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;

  HIP_CHECK(hipMalloc(&device_ptr, kByteCount));
  cleanup.Add([device_ptr] { (void)hipFree(device_ptr); });
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  // Create the node with one value, then re-parameterize it through the generic
  // pre-instantiation setter. The launched graph must reflect the updated value.
  hipGraphNodeParams initial = MakeMemsetNodeParams(device_ptr, 0x11);
  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &initial));

  hipGraphNodeParams updated = MakeMemsetNodeParams(device_ptr, 0x22);
  HIP_CHECK(hipGraphNodeSetParams(node, &updated));

  REQUIRE(LaunchAndReadFirstByte(graph, device_ptr) == 0x22);
}

// @asserts: hipGraphExecNodeSetParams - updating an instantiated node's params takes effect on the next launch without re-instantiating
HIP_TEST_CASE(Contract_GraphGenericNode_HipGraphExecNodeSetParams_Default_UpdatesValueAfterInstantiate) {
  hip::contract::ContractCleanup cleanup;
  void* device_ptr = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;

  HIP_CHECK(hipMalloc(&device_ptr, kByteCount));
  cleanup.Add([device_ptr] { (void)hipFree(device_ptr); });
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  hipGraphNodeParams initial = MakeMemsetNodeParams(device_ptr, 0x33);
  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &initial));

  hipGraphExec_t exec = nullptr;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  cleanup.Add([exec] { (void)hipGraphExecDestroy(exec); });

  // Re-parameterize the already-instantiated node through the generic
  // executable-graph setter. The next launch must use the updated value, so the
  // update takes effect without re-instantiating the graph.
  hipGraphNodeParams updated = MakeMemsetNodeParams(device_ptr, 0x44);
  HIP_CHECK(hipGraphExecNodeSetParams(exec, node, &updated));

  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  HIP_CHECK(hipGraphLaunch(exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  uint8_t host = 0;
  HIP_CHECK(hipMemcpy(&host, device_ptr, sizeof(host), hipMemcpyDeviceToHost));
  REQUIRE(host == 0x44);
}

// BACKEND-DIFF: the NVIDIA backend provides hipGraphNodeGetParams from toolkit 13.2 and the batch
// memcpy node from 13.5, and requires an attribute for every copy in a batch. Older toolkits
// compile these cases out.
#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= 13020)
// @asserts: hipGraphNodeGetParams - reports the type and parameters a generic-API node was created with
HIP_TEST_CASE(Contract_GraphGenericNode_HipGraphNodeGetParams_MemsetNode_RoundTripsParams) {
  hip::contract::ContractCleanup cleanup;
  void* device_ptr = nullptr;
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipMalloc(&device_ptr, kByteCount));
  cleanup.Add([device_ptr] { (void)hipFree(device_ptr); });
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  hipGraphNodeParams node_params = MakeMemsetNodeParams(device_ptr, 0x5A);
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));

  hipGraphNodeParams retrieved{};
  HIP_CHECK(hipGraphNodeGetParams(node, &retrieved));
  REQUIRE(retrieved.type == hipGraphNodeTypeMemset);
  REQUIRE(retrieved.memset.dst == device_ptr);
  REQUIRE(retrieved.memset.value == 0x5A);
  REQUIRE(retrieved.memset.elementSize == sizeof(uint8_t));
  REQUIRE(retrieved.memset.width == kByteCount);
  REQUIRE(retrieved.memset.height == 1);
}
#endif

#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= 13050)
// @asserts: hipGraphAddNode - a batch memcpy node added via the generic entry point reports its batch and launches every copy
HIP_TEST_CASE(Contract_GraphGenericNode_HipGraphAddNode_AddMemcpyBatchNode_LaunchesEveryCopy) {
  constexpr size_t kNumCopies = 2;
  hip::contract::ContractCleanup cleanup;
  std::array<void*, kNumCopies> dsts{};
  std::array<void*, kNumCopies> srcs{};
  std::array<size_t, kNumCopies> sizes{};
  for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
    HIP_CHECK(hipMalloc(&dsts[copy_idx], kByteCount));
    HIP_CHECK(hipMalloc(&srcs[copy_idx], kByteCount));
    void* dst = dsts[copy_idx];
    void* src = srcs[copy_idx];
    cleanup.Add([dst, src] {
      (void)hipFree(dst);
      (void)hipFree(src);
    });
    HIP_CHECK(hipMemset(dst, 0, kByteCount));
    HIP_CHECK(hipMemset(src, static_cast<int>(0x30 + copy_idx), kByteCount));
    sizes[copy_idx] = kByteCount;
  }
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  hipMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  size_t attrs_idx = 0;
  hipGraphNodeParams node_params{};
  node_params.type = hipGraphNodeTypeMemcpyBatch;
  node_params.memcpyBatch.count = kNumCopies;
  node_params.memcpyBatch.dsts = dsts.data();
  node_params.memcpyBatch.srcs = srcs.data();
  node_params.memcpyBatch.sizes = sizes.data();
  node_params.memcpyBatch.attrs = &attr;
  node_params.memcpyBatch.attrsIdxs = &attrs_idx;
  node_params.memcpyBatch.numAttrs = 1;
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));

  hipGraphNodeParams retrieved{};
  HIP_CHECK(hipGraphNodeGetParams(node, &retrieved));
  REQUIRE(retrieved.type == hipGraphNodeTypeMemcpyBatch);
  REQUIRE(retrieved.memcpyBatch.count == kNumCopies);

  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  cleanup.Add([exec] { (void)hipGraphExecDestroy(exec); });
  HIP_CHECK(hipGraphLaunch(exec, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
    uint8_t host = 0;
    HIP_CHECK(hipMemcpy(&host, dsts[copy_idx], sizeof(host), hipMemcpyDeviceToHost));
    REQUIRE(host == static_cast<uint8_t>(0x30 + copy_idx));
  }
}
#endif

// BACKEND-DIFF: hipExtMemcpyBatchAsync and its graph node are AMD extensions with no NVIDIA
// counterpart.
#if HT_AMD
// @asserts: hipGraphAddNode - an extended batch memcpy node added via the generic entry point reports its batch and launches every copy
HIP_TEST_CASE(Contract_GraphGenericNode_HipGraphAddNode_AddExtMemcpyBatchNode_LaunchesEveryCopy) {
  constexpr size_t kNumCopies = 2;
  hip::contract::ContractCleanup cleanup;
  std::array<void*, kNumCopies> dsts{};
  std::array<void*, kNumCopies> srcs{};
  std::array<size_t, kNumCopies> sizes{};
  for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
    HIP_CHECK(hipMalloc(&dsts[copy_idx], kByteCount));
    HIP_CHECK(hipMalloc(&srcs[copy_idx], kByteCount));
    void* dst = dsts[copy_idx];
    void* src = srcs[copy_idx];
    cleanup.Add([dst, src] {
      (void)hipFree(dst);
      (void)hipFree(src);
    });
    HIP_CHECK(hipMemset(dst, 0, kByteCount));
    HIP_CHECK(hipMemset(src, static_cast<int>(0x50 + copy_idx), kByteCount));
    sizes[copy_idx] = kByteCount;
  }
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  hipGraphNodeParams node_params{};
  node_params.type = hipGraphNodeTypeExtMemcpyBatch;
  node_params.extMemcpyBatch.dsts = dsts.data();
  node_params.extMemcpyBatch.srcs = srcs.data();
  node_params.extMemcpyBatch.sizes = sizes.data();
  node_params.extMemcpyBatch.count = kNumCopies;
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));

  hipGraphNodeParams retrieved{};
  HIP_CHECK(hipGraphNodeGetParams(node, &retrieved));
  REQUIRE(retrieved.type == hipGraphNodeTypeExtMemcpyBatch);
  REQUIRE(retrieved.extMemcpyBatch.count == kNumCopies);

  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  cleanup.Add([exec] { (void)hipGraphExecDestroy(exec); });
  HIP_CHECK(hipGraphLaunch(exec, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
    uint8_t host = 0;
    HIP_CHECK(hipMemcpy(&host, dsts[copy_idx], sizeof(host), hipMemcpyDeviceToHost));
    REQUIRE(host == static_cast<uint8_t>(0x50 + copy_idx));
  }
}
#endif  // HT_AMD
