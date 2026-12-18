/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */


#include <hip_test_checkers.hh>
#include <hip_test_common.hh>

#include <vector>

namespace {
constexpr size_t kNestedN = 1024;
constexpr size_t kNestedBytes = kNestedN * sizeof(int);

// Returns a graph holding a single memset of dst to value.
hipGraph_t CreateMemsetGraph(int* dst, int value) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipMemsetParams memsetParams = {};
  memsetParams.dst = dst;
  memsetParams.value = value;
  memsetParams.elementSize = sizeof(int);
  memsetParams.width = kNestedN;
  memsetParams.height = 1;
  memsetParams.pitch = kNestedBytes;
  hipGraphNode_t memsetNode = nullptr;
  HIP_CHECK(hipGraphAddMemsetNode(&memsetNode, graph, nullptr, 0, &memsetParams));
  return graph;
}

// Returns a graph holding a single child graph node that embeds childGraph.
hipGraph_t CreateGraphWithChild(hipGraph_t childGraph, hipGraphNode_t* childNode = nullptr) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddChildGraphNode(&node, graph, nullptr, 0, childGraph));
  if (childNode != nullptr) {
    *childNode = node;
  }
  return graph;
}

// Returns the only node of graph.
hipGraphNode_t GetOnlyNode(hipGraph_t graph) {
  size_t numNodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &numNodes));
  REQUIRE(numNodes == 1);
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphGetNodes(graph, &node, &numNodes));
  return node;
}

// Instantiates and launches graph, then checks every element of dst equals expected.
void LaunchAndVerify(hipGraph_t graph, int* dst, int expected) {
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  std::vector<int> result(kNestedN, 0);
  HIP_CHECK(hipMemcpy(result.data(), dst, kNestedBytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < kNestedN; i++) {
    REQUIRE(result[i] == expected);
  }
  HIP_CHECK(hipGraphExecDestroy(graphExec));
}
}  // namespace

/**
 * @addtogroup hipGraphNodeSetParams hipGraphNodeSetParams
 * @{
 * @ingroup GraphTest
 * `hipGraphNodeSetParams(hipGraphNode_t  node,
 * hipGraphNodeParams *nodeParams)` -
 * Updates parameters of a graph’s node
 */
/**
 * Test Description
 * ------------------------
 *    - Verify API behavior with invalid arguments:
 *      -# node is nullptr
 *      -# nodeParams is nullptr
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphNodeSetParams_Negative_Parameters) {
  hipGraph_t graph;
  hipGraphExec_t graphExec;
  hipGraphNode_t node;
  hipGraphNodeParams node_params = {};
  char* A_d;
  char* A_h;
  size_t N = 10;
  size_t Nbytes = N * sizeof(char);

  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  node_params.type = hipGraphNodeTypeMemset;
  node_params.memset.dst = A_d;
  node_params.memset.elementSize = sizeof(char);
  node_params.memset.width = N;
  node_params.memset.height = 1;
  node_params.memset.pitch = N;
  node_params.memset.value = 99;

  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  A_h = reinterpret_cast<char*>(malloc(Nbytes));
  HIP_CHECK(hipMemcpy(A_h, A_d, Nbytes, hipMemcpyDeviceToHost));
  hipGraphNodeParams node_params2 = {};
  node_params2.type = hipGraphNodeTypeMemset;
  node_params2.memset.dst = A_d;
  node_params2.memset.elementSize = sizeof(char);
  node_params2.memset.width = N;
  node_params2.memset.height = 1;
  node_params2.memset.pitch = N;
  node_params2.memset.value = 110;

  SECTION("node == nullptr") {
    HIP_CHECK_ERROR(hipGraphNodeSetParams(nullptr, &node_params2), hipErrorInvalidValue);
  }

  SECTION("nodeParams == nullptr") {
    HIP_CHECK_ERROR(hipGraphNodeSetParams(node, nullptr), hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(A_d));
  free(A_h);
}

/**
 * Test Description
 * ------------------------
 *    - This will verify the new node param values are successfully
 * copied to graph node
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphNodeSetParams_Positive) {
  hipGraph_t graph;
  hipGraphExec_t graphExec;
  hipGraphNode_t node;
  hipGraphNodeParams node_params = {};
  char *A_d, *A_h = nullptr;
  size_t N = 10;
  size_t Nbytes = N * sizeof(char);

  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  node_params.type = hipGraphNodeTypeMemset;
  node_params.memset.dst = A_d;
  node_params.memset.elementSize = sizeof(char);
  node_params.memset.width = N;
  node_params.memset.height = 1;
  node_params.memset.pitch = N;
  node_params.memset.value = 99;

  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  A_h = reinterpret_cast<char*>(malloc(Nbytes));
  HIP_CHECK(hipMemcpy(A_h, A_d, Nbytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < N; i++) {
    REQUIRE(A_h[i] == 99);
  }
  HIP_CHECK(hipGraphExecDestroy(graphExec));

  hipGraphNodeParams node_params2 = {};
  node_params2.type = hipGraphNodeTypeMemset;
  node_params2.memset.dst = A_d;
  node_params2.memset.elementSize = sizeof(char);
  node_params2.memset.width = N;
  node_params2.memset.height = 1;
  node_params2.memset.pitch = N;
  node_params2.memset.value = 110;

  HIP_CHECK(hipGraphNodeSetParams(node, &node_params2));
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  HIP_CHECK(hipMemcpy(A_h, A_d, Nbytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < N; i++) {
    REQUIRE(A_h[i] == 110);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(A_d));
  free(A_h);
}

/**
 * Test Description
 * ------------------------
 *    - Verify hipGraphNodeSetParams on a child graph node of a graph that is
 * still being built (not instantiated):
 *      -# the call succeeds for a child graph with the same topology
 *      -# the new child graph parameters are used by a later instantiate
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphNodeSetParams_Positive_ChildGraph) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr int kInitialValue = 11;
  constexpr int kUpdatedValue = 22;

  int* A_d = nullptr;
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  std::vector<int> A_h(N, 0);

  // Two child graphs with the same topology, a single memset node, and different values.
  auto createChildGraph = [&](int value) {
    hipGraph_t childGraph = nullptr;
    HIP_CHECK(hipGraphCreate(&childGraph, 0));
    hipMemsetParams memsetParams = {};
    memsetParams.dst = A_d;
    memsetParams.value = value;
    memsetParams.elementSize = sizeof(int);
    memsetParams.width = N;
    memsetParams.height = 1;
    memsetParams.pitch = Nbytes;
    hipGraphNode_t memsetNode = nullptr;
    HIP_CHECK(hipGraphAddMemsetNode(&memsetNode, childGraph, nullptr, 0, &memsetParams));
    return childGraph;
  };
  hipGraph_t childGraph1 = createChildGraph(kInitialValue);
  hipGraph_t childGraph2 = createChildGraph(kUpdatedValue);

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t childGraphNode = nullptr;
  SECTION("Node added with hipGraphAddChildGraphNode") {
    HIP_CHECK(hipGraphAddChildGraphNode(&childGraphNode, graph, nullptr, 0, childGraph1));
  }
  SECTION("Node added with hipGraphAddNode") {
    hipGraphNodeParams addParams = {};
    addParams.type = hipGraphNodeTypeGraph;
    addParams.graph.graph = childGraph1;
    HIP_CHECK(hipGraphAddNode(&childGraphNode, graph, nullptr, 0, &addParams));
  }

  // Update the child graph node before the parent graph is instantiated.
  hipGraphNodeParams nodeParams = {};
  nodeParams.type = hipGraphNodeTypeGraph;
  nodeParams.graph.graph = childGraph2;
  HIP_CHECK(hipGraphNodeSetParams(childGraphNode, &nodeParams));

  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  HIP_CHECK(hipMemcpy(A_h.data(), A_d, Nbytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < N; i++) {
    REQUIRE(A_h[i] == kUpdatedValue);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphDestroy(childGraph1));
  HIP_CHECK(hipGraphDestroy(childGraph2));
  HIP_CHECK(hipFree(A_d));
}

/**
 * Test Description
 * ------------------------
 *    - Verify hipGraphNodeSetParams on a child graph node whose child graph itself holds a
 * child graph node (two levels of nesting), in a graph that is not instantiated:
 *      -# on the node of the original graph
 *      -# on the matching node of a graph copied with hipGraphClone
 *    - The innermost memset value of the replacement graph must be used by a later launch.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphNodeSetParams_Positive_NestedChildGraph) {
  constexpr int kInitialValue = 11;
  constexpr int kUpdatedValue = 22;

  int* A_d = nullptr;
  HIP_CHECK(hipMalloc(&A_d, kNestedBytes));

  // inner*: memset graphs. middle*: one child graph node embedding inner*.
  hipGraph_t inner1 = CreateMemsetGraph(A_d, kInitialValue);
  hipGraph_t inner2 = CreateMemsetGraph(A_d, kUpdatedValue);
  hipGraph_t middle1 = CreateGraphWithChild(inner1);
  hipGraph_t middle2 = CreateGraphWithChild(inner2);
  hipGraphNode_t outerNode = nullptr;
  hipGraph_t graph = CreateGraphWithChild(middle1, &outerNode);

  hipGraphNodeParams nodeParams = {};
  nodeParams.type = hipGraphNodeTypeGraph;
  nodeParams.graph.graph = middle2;

  SECTION("Original graph") {
    HIP_CHECK(hipGraphNodeSetParams(outerNode, &nodeParams));
    LaunchAndVerify(graph, A_d, kUpdatedValue);
  }
  SECTION("Cloned graph") {
    hipGraph_t clonedGraph = nullptr;
    HIP_CHECK(hipGraphClone(&clonedGraph, graph));
    hipGraphNode_t clonedOuterNode = nullptr;
    HIP_CHECK(hipGraphNodeFindInClone(&clonedOuterNode, outerNode, clonedGraph));
    HIP_CHECK(hipGraphNodeSetParams(clonedOuterNode, &nodeParams));
    LaunchAndVerify(clonedGraph, A_d, kUpdatedValue);
    // The original graph is unaffected by an update to its clone.
    LaunchAndVerify(graph, A_d, kInitialValue);
    HIP_CHECK(hipGraphDestroy(clonedGraph));
  }

  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphDestroy(middle1));
  HIP_CHECK(hipGraphDestroy(middle2));
  HIP_CHECK(hipGraphDestroy(inner1));
  HIP_CHECK(hipGraphDestroy(inner2));
  HIP_CHECK(hipFree(A_d));
}

/**
 * End doxygen group GraphTest.
 * @}
 */
