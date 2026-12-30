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
 * @addtogroup hipGraphExecNodeSetParams hipGraphExecNodeSetParams
 * @{
 * @ingroup GraphTest
 * `hipGraphExecNodeSetParams(hipGraphExec_t  graphExec, hipGraphNode_t  node,
 * hipGraphNodeParams *nodeParams)` -
 * Updates parameters of a created node on executable graph
 */

/**
 * Test Description
 * ------------------------
 *    - Verify API behavior with invalid arguments:
 *      -# gGraphExec is nullptr
 *      -# node is nullptr
 *      -# nodeParams is nullptr
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphExecNodeSetParams_Negative_Parameters) {
  hipGraph_t graph;
  hipGraphExec_t graphExec;
  hipGraphNode_t node;
  hipGraphNodeParams node_params = {};
  char* A_d;
  size_t Nbytes = 10 * sizeof(char);

  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  node_params.type = hipGraphNodeTypeMemset;
  node_params.memset.dst = A_d;
  node_params.memset.elementSize = sizeof(char);
  node_params.memset.width = 10;
  node_params.memset.height = 1;
  node_params.memset.pitch = 10;
  node_params.memset.value = 99;

  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));

  SECTION("hGraphExec == nullptr") {
    HIP_CHECK_ERROR(hipGraphExecNodeSetParams(nullptr, node, &node_params), hipErrorInvalidValue);
  }

  SECTION("node == nullptr") {
    HIP_CHECK_ERROR(hipGraphExecNodeSetParams(graphExec, nullptr, &node_params),
                    hipErrorInvalidValue);
  }

  SECTION("node params == nullptr") {
    HIP_CHECK_ERROR(hipGraphExecNodeSetParams(graphExec, node, nullptr), hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(A_d));
}
/**
 * Test Description
 * ------------------------
 *    - This will verify the new node param values are successfully
 * copied to graph node, after launching graphExec
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphExecNodeSetParams_Positive) {
  hipGraph_t graph;
  hipGraphExec_t graphExec;
  hipGraphNode_t node;
  hipGraphNodeParams node_params = {};
  char *A_d = nullptr, *A_h = nullptr;
  size_t Nbytes = 10 * sizeof(char);

  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  node_params.type = hipGraphNodeTypeMemset;
  node_params.memset.dst = A_d;
  node_params.memset.elementSize = sizeof(char);
  node_params.memset.width = 10;
  node_params.memset.height = 1;
  node_params.memset.pitch = 10;
  node_params.memset.value = 99;

  HIP_CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &node_params));
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  A_h = reinterpret_cast<char*>(malloc(Nbytes));
  HIP_CHECK(hipMemcpy(A_h, A_d, Nbytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < 10; i++) {
    REQUIRE(A_h[i] == 99);
  }

  hipGraphNodeParams node_params2 = {};
  node_params2.type = hipGraphNodeTypeMemset;
  node_params2.memset.dst = A_d;
  node_params2.memset.elementSize = sizeof(char);
  node_params2.memset.width = 10;
  node_params2.memset.height = 1;
  node_params2.memset.pitch = 10;
  node_params2.memset.value = 110;

  HIP_CHECK(hipGraphExecNodeSetParams(graphExec, node, &node_params2));
  HIP_CHECK(hipGraphLaunch(graphExec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  HIP_CHECK(hipMemcpy(A_h, A_d, Nbytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < 10; i++) {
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
 *    - Verify hipGraphExecNodeSetParams on a memset node two levels deep in child graphs.
 * The node handle is taken from the graph that was instantiated, walking down with
 * hipGraphChildGraphNodeGetGraph:
 *      -# graph instantiated directly
 *      -# graph copied with hipGraphClone, then instantiated
 *    - The new memset value must be used by the next launch of the executable graph.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipGraphExecNodeSetParams_Positive_NestedChildGraph) {
  constexpr int kInitialValue = 11;
  constexpr int kUpdatedValue = 33;

  int* A_d = nullptr;
  HIP_CHECK(hipMalloc(&A_d, kNestedBytes));

  hipGraph_t inner = CreateMemsetGraph(A_d, kInitialValue);
  hipGraph_t middle = CreateGraphWithChild(inner);
  hipGraph_t graph = CreateGraphWithChild(middle);

  hipGraph_t clonedGraph = nullptr;
  hipGraph_t sourceGraph = graph;
  SECTION("Original graph") {}
  SECTION("Cloned graph") {
    HIP_CHECK(hipGraphClone(&clonedGraph, graph));
    sourceGraph = clonedGraph;
  }

  // Walk sourceGraph -> middle child graph -> inner child graph -> memset node.
  hipGraph_t embeddedMiddle = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(GetOnlyNode(sourceGraph), &embeddedMiddle));
  hipGraph_t embeddedInner = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(GetOnlyNode(embeddedMiddle), &embeddedInner));
  hipGraphNode_t memsetNode = GetOnlyNode(embeddedInner);

  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, sourceGraph, nullptr, nullptr, 0));
  std::vector<int> result(kNestedN, 0);
  auto launchAndVerify = [&](int expected) {
    HIP_CHECK(hipGraphLaunch(graphExec, 0));
    HIP_CHECK(hipStreamSynchronize(0));
    HIP_CHECK(hipMemcpy(result.data(), A_d, kNestedBytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kNestedN; i++) {
      REQUIRE(result[i] == expected);
    }
  };
  launchAndVerify(kInitialValue);

  hipGraphNodeParams nodeParams = {};
  nodeParams.type = hipGraphNodeTypeMemset;
  nodeParams.memset.dst = A_d;
  nodeParams.memset.value = kUpdatedValue;
  nodeParams.memset.elementSize = sizeof(int);
  nodeParams.memset.width = kNestedN;
  nodeParams.memset.height = 1;
  nodeParams.memset.pitch = kNestedBytes;
  HIP_CHECK(hipGraphExecNodeSetParams(graphExec, memsetNode, &nodeParams));
  launchAndVerify(kUpdatedValue);

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  if (clonedGraph != nullptr) {
    HIP_CHECK(hipGraphDestroy(clonedGraph));
  }
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphDestroy(middle));
  HIP_CHECK(hipGraphDestroy(inner));
  HIP_CHECK(hipFree(A_d));
}

/**
 * End doxygen group GraphTest.
 * @}
 */
