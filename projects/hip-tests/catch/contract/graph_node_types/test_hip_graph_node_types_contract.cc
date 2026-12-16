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
}

// @asserts: hipGraphNodeGetType - an empty node reports node type hipGraphNodeTypeEmpty
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphNodeGetType_Default_EmptyNodeReportsEmpty) {
  hip::contract::ContractCleanup cleanup;
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  hipGraphNodeType node_type{};

  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipGraphAddEmptyNode(&node, graph, nullptr, 0));

  HIP_CHECK(hipGraphNodeGetType(node, &node_type));
  REQUIRE(node_type == hipGraphNodeTypeEmpty);
}

// @asserts: hipGraphNodeGetType - a memcpy node reports node type hipGraphNodeTypeMemcpy
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphNodeGetType_Default_MemcpyNodeReportsMemcpy) {
  hip::contract::ContractCleanup cleanup;
  std::array<uint8_t, kByteCount> host{};
  void* device_ptr = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  hipGraphNodeType node_type{};

  HIP_CHECK(hipMalloc(&device_ptr, host.size()));
  cleanup.Add([device_ptr] { (void)hipFree(device_ptr); });
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipGraphAddMemcpyNode1D(&node, graph, nullptr, 0, device_ptr, host.data(), host.size(),
                                    hipMemcpyHostToDevice));

  HIP_CHECK(hipGraphNodeGetType(node, &node_type));
  REQUIRE(node_type == hipGraphNodeTypeMemcpy);
}

// @asserts: hipGraphNodeGetType - a memset node reports node type hipGraphNodeTypeMemset
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphNodeGetType_Default_MemsetNodeReportsMemset) {
  hip::contract::ContractCleanup cleanup;
  void* device_ptr = nullptr;
  hipMemsetParams params{};
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  hipGraphNodeType node_type{};

  HIP_CHECK(hipMalloc(&device_ptr, kByteCount));
  cleanup.Add([device_ptr] { (void)hipFree(device_ptr); });
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });

  params.dst = device_ptr;
  params.value = 0x1f;
  params.pitch = kByteCount;
  params.elementSize = sizeof(uint8_t);
  params.width = kByteCount;
  params.height = 1;

  HIP_CHECK(hipGraphAddMemsetNode(&node, graph, nullptr, 0, &params));

  HIP_CHECK(hipGraphNodeGetType(node, &node_type));
  REQUIRE(node_type == hipGraphNodeTypeMemset);
}

// @asserts: hipGraphAddDependencies - adding a dependency creates one edge and one dependency on the target node
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphAddDependencies_Default_CreatesEdge) {
  hip::contract::ContractCleanup cleanup;
  hipGraph_t graph = nullptr;
  hipGraphNode_t from = nullptr;
  hipGraphNode_t to = nullptr;
  size_t edge_count = 0;
  size_t dependency_count = 0;

  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipGraphAddEmptyNode(&from, graph, nullptr, 0));
  HIP_CHECK(hipGraphAddEmptyNode(&to, graph, nullptr, 0));

  HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  REQUIRE(edge_count == 0);

  HIP_CHECK(hipGraphAddDependencies(graph, &from, &to, 1));

  HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  REQUIRE(edge_count == 1);

  HIP_CHECK(hipGraphNodeGetDependencies(to, nullptr, &dependency_count));
  REQUIRE(dependency_count == 1);
}

// @asserts: hipGraphRemoveDependencies - removing a previously added dependency clears the edge back to zero
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphRemoveDependencies_Default_ClearsEdge) {
  hip::contract::ContractCleanup cleanup;
  hipGraph_t graph = nullptr;
  hipGraphNode_t from = nullptr;
  hipGraphNode_t to = nullptr;
  size_t edge_count = 0;

  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipGraphAddEmptyNode(&from, graph, nullptr, 0));
  HIP_CHECK(hipGraphAddEmptyNode(&to, graph, nullptr, 0));

  HIP_CHECK(hipGraphAddDependencies(graph, &from, &to, 1));
  HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  REQUIRE(edge_count == 1);

  HIP_CHECK(hipGraphRemoveDependencies(graph, &from, &to, 1));

  HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  REQUIRE(edge_count == 0);
}

// @asserts: hipGraphAddDependencies_v2 - adding a dependency with default (all-zero) edge data
// creates one edge, same as the v1 API
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphAddDependenciesV2_DefaultEdgeData_CreatesEdge) {
  hip::contract::ContractCleanup cleanup;
  hipGraph_t graph = nullptr;
  hipGraphNode_t from = nullptr;
  hipGraphNode_t to = nullptr;
  hipGraphEdgeData edge_data{};
  size_t edge_count = 0;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipGraphAddEmptyNode(&from, graph, nullptr, 0));
  HIP_CHECK(hipGraphAddEmptyNode(&to, graph, nullptr, 0));

  SECTION("positive") {
    HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
    REQUIRE(edge_count == 0);

    HIP_CHECK(hipGraphAddDependencies_v2(graph, &from, &to, &edge_data, 1));

    HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
    REQUIRE(edge_count == 1);
  }

  SECTION("negative - wrong type") {
    edge_data.type = hipGraphDependencyTypeProgrammatic;
    // this was not supported at the time of this writing
    HIP_CHECK_ERROR(hipGraphAddDependencies_v2(graph, &from, &to, &edge_data, 1),
                    hipErrorInvalidValue);
    // consume sticky error
    std::ignore = hipGetLastError();
  }

  SECTION("negative - unsupported from_port type") {
    edge_data.from_port = hipGraphKernelNodePortProgrammatic;
    HIP_CHECK_ERROR(hipGraphAddDependencies_v2(graph, &from, &to, &edge_data, 1),
                    hipErrorInvalidValue);
    // consume sticky error
    std::ignore = hipGetLastError();
  }

  SECTION("negative - wrong to_port type") {
    // to_port must always be zero i.e. hipGraphKernelNodePortDefault
    edge_data.to_port = 1;
    HIP_CHECK_ERROR(hipGraphAddDependencies_v2(graph, &from, &to, &edge_data, 1),
                    hipErrorInvalidValue);
    // consume sticky error
    std::ignore = hipGetLastError();
  }
}

// @asserts: hipGraphRemoveDependencies_v2 - removing a previously added dependency with default
// (all-zero) edge data clears the edge back to zero, same as the v1 API
HIP_TEST_CASE(Contract_GraphNodeTypes_HipGraphRemoveDependenciesV2_DefaultEdgeData_ClearsEdge) {
  hip::contract::ContractCleanup cleanup;
  hipGraph_t graph = nullptr;
  hipGraphNode_t from = nullptr;
  hipGraphNode_t to = nullptr;
  hipGraphEdgeData edge_data{};
  size_t edge_count = 0;

  HIP_CHECK(hipGraphCreate(&graph, 0));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipGraphAddEmptyNode(&from, graph, nullptr, 0));
  HIP_CHECK(hipGraphAddEmptyNode(&to, graph, nullptr, 0));

  HIP_CHECK(hipGraphAddDependencies_v2(graph, &from, &to, &edge_data, 1));
  HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  REQUIRE(edge_count == 1);

  HIP_CHECK(hipGraphRemoveDependencies_v2(graph, &from, &to, &edge_data, 1));

  // this must be a no-op
  HIP_CHECK(hipGraphRemoveDependencies_v2(graph, &from, &to, &edge_data, 0));

  HIP_CHECK(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  REQUIRE(edge_count == 0);
}
