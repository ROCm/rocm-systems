/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
  Testcase Scenarios of hipGraphExecChildGraphNodeSetParams API:

  Functional Scenarios:
  1. Create child graph, Instantiate the graph and update the child graph
     using hipGraphExecChildGraphNodeSetParams API
  2. Create child graph with topology, Instantiate the graph
     and update the child graph
     using hipGraphExecChildGraphNodeSetParams API

  Negative Scenarios:
  1. Pass nullptr to child graph
  2. Pass nullptr to graphnode
  3. Pass nullptr to graphExec
  4. Pass uninitialized graph node
  5. Pass orginial graph node instead of child graph node
  6. Change topology of child graph node

  Testcase Scenarios of updating nodes inside a child graph through the parent graphExec:

  Functional Scenarios:
  1. Update an embedded memset node using hipGraphExecMemsetNodeSetParams
  2. Update an embedded memcpy node using hipGraphExecMemcpyNodeSetParams1D
  3. Update an embedded kernel node using hipGraphExecKernelNodeSetParams
  4. Update an embedded memset node using the generic hipGraphExecNodeSetParams
  5. Update a node nested two child graphs deep, and both nesting levels together

  Negative Scenarios:
  1. Pass the caller's own child graph nodes instead of the embedded ones
  2. Pass an embedded child graph node belonging to an unrelated parent graph

  Testcase Scenarios of child graph node ownership MOVE (AMD only):

  Functional Scenarios:
  1. Move a child graph into the parent and confirm the parent holds the caller's graph
  2. Update the moved child's memset, memcpy and kernel nodes through the parent's
     graphExec using the caller's own node handles, individually and together
  3. Query the moved graph and still see its nodes

  Negative Scenarios:
  1. A moved graph cannot be destroyed, instantiated, re-parented or passed to
     hipGraphExecUpdate independently
 **/

#include <vector>

#include <hip_test_common.hh>
#include <hip_test_checkers.hh>
#include <hip_test_kernels.hh>

#include "graph_tests_common.hh"


HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_Negative) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  hipGraph_t graph, childgraph1, childgraph2;
  hipGraphExec_t graphExec;
  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr};
  int *A_h{nullptr}, *B_h{nullptr}, *C_h{nullptr};
  HipTest::initArrays<int>(&A_d, &B_d, &C_d, &A_h, &B_h, &C_h, N, false);
  HIP_CHECK(hipGraphCreate(&graph, 0));
  std::vector<hipGraphNode_t> childdependencies;
  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));
  HIP_CHECK(hipGraphCreate(&childgraph1, 0));
  HIP_CHECK(hipGraphCreate(&childgraph2, 0));
  hipGraphNode_t memcpyH2D_A, memcpyH2D_B, memcpyD2H_A, memcpyH2D_B_child, childGraphNode1;
  HIP_CHECK(hipMemcpy(C_d, C_h, Nbytes, hipMemcpyHostToDevice));

  // Adding MemcpyNode to graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_A, graph, nullptr, 0, A_d, A_h, Nbytes,
                                    hipMemcpyHostToDevice));

  // Adding memcpyNode to childgraph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_B, childgraph1, nullptr, 0, B_d, A_d, Nbytes,
                                    hipMemcpyDeviceToDevice));

  // Adding childnode to graph
  HIP_CHECK(hipGraphAddChildGraphNode(&childGraphNode1, graph, nullptr, 0, childgraph1));

  // Adding memcpynode to graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H_A, graph, nullptr, 0, B_h, B_d, Nbytes,
                                    hipMemcpyDeviceToHost));
  HIP_CHECK(hipGraphAddDependencies(graph, &memcpyH2D_A, &childGraphNode1, 1));
  HIP_CHECK(hipGraphAddDependencies(graph, &childGraphNode1, &memcpyD2H_A, 1));

  // Adding memcpynode to new childgraph which is used to update the
  // childgraph node
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_B_child, childgraph2, nullptr, 0, B_d, C_d, Nbytes,
                                    hipMemcpyDeviceToDevice));

  // Instantiate and launch the graph
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  SECTION("Pass nullptr to graphExec") {
    REQUIRE(hipGraphExecChildGraphNodeSetParams(nullptr, childGraphNode1, childgraph2) ==
            hipErrorInvalidValue);
  }
  SECTION("Pass nullptr to child graph node") {
    REQUIRE(hipGraphExecChildGraphNodeSetParams(graphExec, nullptr, childgraph2) ==
            hipErrorInvalidValue);
  }
  SECTION("Pass nullptr to child graph") {
    REQUIRE(hipGraphExecChildGraphNodeSetParams(graphExec, childGraphNode1, nullptr) ==
            hipErrorInvalidValue);
  }
  SECTION("Passing parent graph instead of child graph") {
    REQUIRE(hipGraphExecChildGraphNodeSetParams(graphExec, childGraphNode1, graph) != hipSuccess);
  }
  SECTION("Updating the child graph topology") {
    hipGraphNode_t newnode;
    HIP_CHECK(hipGraphAddMemcpyNode1D(&newnode, childgraph2, nullptr, 0, B_d, C_d, Nbytes,
                                      hipMemcpyDeviceToDevice));
    HIP_CHECK(hipGraphAddDependencies(childgraph2, &memcpyH2D_B_child, &newnode, 1));

    REQUIRE(hipGraphExecChildGraphNodeSetParams(graphExec, childGraphNode1, childgraph2) !=
            hipSuccess);
  }

  HipTest::freeArrays<int>(A_d, B_d, C_d, A_h, B_h, C_h, false);
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(childgraph1));
  HIP_CHECK(hipGraphDestroy(childgraph2));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
}

/*
   This testcase verifies the following scenario
   Create graph, add child node to graph, Instantiate the graph
   and update the child graph node with a new graph
   using hipGraphExecChildGraphNodeSetParams API
   and execute it
   */
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_BasicFunc) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  hipGraph_t graph, childgraph1, childgraph2;
  hipGraphExec_t graphExec;
  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr};
  int *A_h{nullptr}, *B_h{nullptr}, *C_h{nullptr};
  HipTest::initArrays<int>(&A_d, &B_d, &C_d, &A_h, &B_h, &C_h, N, false);
  HIP_CHECK(hipGraphCreate(&graph, 0));
  std::vector<hipGraphNode_t> childdependencies;
  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));
  HIP_CHECK(hipGraphCreate(&childgraph1, 0));
  HIP_CHECK(hipGraphCreate(&childgraph2, 0));
  hipGraphNode_t memcpyH2D_A, memcpyH2D_B, memcpyD2H_A, memcpyH2D_B_child, childGraphNode1;
  HIP_CHECK(hipMemcpy(C_d, C_h, Nbytes, hipMemcpyHostToDevice));

  // Adding MemcpyNode to graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_A, graph, nullptr, 0, A_d, A_h, Nbytes,
                                    hipMemcpyHostToDevice));

  // Adding memcpyNode to childgraph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_B, childgraph1, nullptr, 0, B_d, A_d, Nbytes,
                                    hipMemcpyDeviceToDevice));

  // Adding childnode to graph
  HIP_CHECK(hipGraphAddChildGraphNode(&childGraphNode1, graph, nullptr, 0, childgraph1));

  // Adding memcpynode to graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H_A, graph, nullptr, 0, B_h, B_d, Nbytes,
                                    hipMemcpyDeviceToHost));
  HIP_CHECK(hipGraphAddDependencies(graph, &memcpyH2D_A, &childGraphNode1, 1));
  HIP_CHECK(hipGraphAddDependencies(graph, &childGraphNode1, &memcpyD2H_A, 1));

  // Adding memcpynode to new childgraph which is used to update the
  // childgraph node
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_B_child, childgraph2, nullptr, 0, B_d, C_d, Nbytes,
                                    hipMemcpyDeviceToDevice));

  // Instantiate and launch the graph
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  // Update the childgraph node
  HIP_CHECK(hipGraphExecChildGraphNodeSetParams(graphExec, childGraphNode1, childgraph2));

  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));

  // Verify graph execution result
  for (unsigned int i = 0; i < N; i++) {
    if (B_h[i] != C_h[i]) {
      WARN("Validation failed " << B_h[i] << "\t" << C_h[i]);
      REQUIRE(false);
    }
  }

  HipTest::freeArrays<int>(A_d, B_d, C_d, A_h, B_h, C_h, false);
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(childgraph1));
  HIP_CHECK(hipGraphDestroy(childgraph2));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
}

/*
   This testcase verifies the following scenario
   Create graph, Create child graph with a topology and
   add child node to graph, Instantiate the graph
   and update the child graph node with a new graph
   using hipGraphExecChildGraphNodeSetParams API
   and execute it
   */
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_ChildTopology) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr auto blocksPerCU = 6;  // to hide latency
  size_t NElem{N};
  constexpr auto threadsPerBlock = 256;
  hipGraph_t graph, childgraph1, childgraph2;
  hipGraphExec_t graphExec;
  hipKernelNodeParams kernelNodeParams{};
  hipGraphNode_t kernel_vecAdd;
  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr};
  int *A_h{nullptr}, *B_h{nullptr}, *C_h{nullptr};
  HipTest::initArrays(&A_d, &B_d, &C_d, &A_h, &B_h, &C_h, N, false);
  unsigned blocks = HipTest::setNumBlocks(blocksPerCU, threadsPerBlock, N);
  std::vector<hipGraphNode_t> childdependencies, childdependencies1;

  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t memcpyH2D_A, memcpyH2D_B, memcpyH2D_C, childGraphNode1, memcpyD2H_A, memcpyD2D_AB;
  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));
  HIP_CHECK(hipGraphCreate(&childgraph1, 0));
  HIP_CHECK(hipGraphCreate(&childgraph2, 0));

  // Adding memcpy node to graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_A, graph, nullptr, 0, A_d, A_h, Nbytes,
                                    hipMemcpyHostToDevice));

  // Adding memcpy node to child graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2D_AB, childgraph1, nullptr, 0, B_d, A_d, Nbytes,
                                    hipMemcpyDeviceToDevice));
  childdependencies.push_back(memcpyD2D_AB);

  // Adding memcpy node to child graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_B, childgraph1, childdependencies.data(),
                                    childdependencies.size(), B_d, B_h, Nbytes,
                                    hipMemcpyHostToDevice));

  // Adding memcpy node to child graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_C, childgraph1, childdependencies.data(),
                                    childdependencies.size(), C_d, C_h, Nbytes,
                                    hipMemcpyHostToDevice));

  childdependencies.clear();
  childdependencies.push_back(memcpyH2D_B);
  childdependencies.push_back(memcpyH2D_C);

  void* kernelArgs2[] = {&B_d, &C_d, &A_d, reinterpret_cast<void*>(&NElem)};
  kernelNodeParams.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  kernelNodeParams.gridDim = dim3(blocks);
  kernelNodeParams.blockDim = dim3(threadsPerBlock);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs2);
  kernelNodeParams.extra = nullptr;

  // Adding kernel node to child graph
  HIP_CHECK(hipGraphAddKernelNode(&kernel_vecAdd, childgraph1, childdependencies.data(),
                                  childdependencies.size(), &kernelNodeParams));

  // Adding child node to graph
  HIP_CHECK(hipGraphAddChildGraphNode(&childGraphNode1, graph, nullptr, 0, childgraph1));

  // Adding memcpy node to graph
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H_A, graph, nullptr, 0, A_h, A_d, Nbytes,
                                    hipMemcpyDeviceToHost));


  HIP_CHECK(hipGraphAddDependencies(graph, &memcpyH2D_A, &childGraphNode1, 1));
  HIP_CHECK(hipGraphAddDependencies(graph, &childGraphNode1, &memcpyD2H_A, 1));

  // Creating another child graph for updating parameters with the same topology
  // and passing the new child graph to hipGraphExecChildGraphNodeSetParams API
  hipGraphNode_t memcpyD2D_AB1, memcpyH2D_B1, memcpyH2D_C1, kernel_vecAdd1;
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2D_AB1, childgraph2, nullptr, 0, B_d, A_d, Nbytes,
                                    hipMemcpyDeviceToDevice));
  childdependencies.clear();
  childdependencies.push_back(memcpyD2D_AB1);
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_B1, childgraph2, childdependencies.data(),
                                    childdependencies.size(), B_d, B_h, Nbytes,
                                    hipMemcpyHostToDevice));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_C1, childgraph2, childdependencies.data(),
                                    childdependencies.size(), C_d, B_h, Nbytes,
                                    hipMemcpyHostToDevice));

  childdependencies.clear();
  childdependencies.push_back(memcpyH2D_B1);
  childdependencies.push_back(memcpyH2D_C1);

  void* kernelArgs21[] = {&B_d, &C_d, &A_d, reinterpret_cast<void*>(&NElem)};
  kernelNodeParams.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  kernelNodeParams.gridDim = dim3(blocks);
  kernelNodeParams.blockDim = dim3(threadsPerBlock);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs21);
  kernelNodeParams.extra = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&kernel_vecAdd1, childgraph2, childdependencies.data(),
                                  childdependencies.size(), &kernelNodeParams));

  // Instantiate and launch the graph
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  HIP_CHECK(hipGraphExecChildGraphNodeSetParams(graphExec, childGraphNode1, childgraph2));

  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));

  // Verify child graph execution result
  HipTest::checkVectorADD(B_h, B_h, A_h, N);

  HipTest::freeArrays(A_d, B_d, C_d, A_h, B_h, C_h, false);
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(childgraph1));
  HIP_CHECK(hipGraphDestroy(childgraph2));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
}

/*
   Update individual nodes *inside* a child graph through the parent's executable graph,
   using the node handles of the graph embedded in the parent's child graph node
   (obtained with hipGraphChildGraphNodeGetGraph).

   parent:  memcpyH2D_A (A_h->A_d)   memcpyH2D_S (S_h->S_d)
                           \            /
                          childGraphNode
                                 |
                          memcpyD2H (D_d->result_h)

   child:   memset (B_d=val)        memcpyD2D (A_d->C_d)
                           \            /
                   kernel vectorADD(B_d, C_d, D_d)

   One section per hipGraphExec*NodeSetParams entry point. Catch2 re-runs the setup for
   each section, so every section starts from the same baseline D_d = kMemsetVal0 + A_h.
   Each section checks what the device computed: an update that resolved but rewrote
   nothing would still return hipSuccess.
 */
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_UpdateEmbeddedNodes) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr auto blocksPerCU = 6;
  constexpr auto threadsPerBlock = 256;
  constexpr int kMemsetVal0 = 5;
  constexpr int kMemsetVal1 = 11;
  constexpr int kMemsetVal2 = 23;
  size_t NElem{N};
  unsigned blocks = HipTest::setNumBlocks(blocksPerCU, threadsPerBlock, N);

  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr}, *D_d{nullptr}, *S_d{nullptr};
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  HIP_CHECK(hipMalloc(&B_d, Nbytes));
  HIP_CHECK(hipMalloc(&C_d, Nbytes));
  HIP_CHECK(hipMalloc(&D_d, Nbytes));
  HIP_CHECK(hipMalloc(&S_d, Nbytes));

  std::vector<int> A_h(N), S_h(N), result_h(N), expected(N);
  for (size_t i = 0; i < N; ++i) {
    A_h[i] = static_cast<int>(i) + 1;
    S_h[i] = static_cast<int>(i) + 1000;
  }

  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));

  // Child graph: two roots joining on the kernel.
  hipGraph_t childGraph;
  HIP_CHECK(hipGraphCreate(&childGraph, 0));

  hipMemsetParams memsetParams{};
  memsetParams.dst = B_d;
  memsetParams.elementSize = sizeof(int);
  memsetParams.width = N;
  memsetParams.height = 1;
  memsetParams.pitch = 0;
  memsetParams.value = kMemsetVal0;

  hipGraphNode_t childMemset, childMemcpy, childKernel;
  HIP_CHECK(hipGraphAddMemsetNode(&childMemset, childGraph, nullptr, 0, &memsetParams));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&childMemcpy, childGraph, nullptr, 0, C_d, A_d, Nbytes,
                                    hipMemcpyDeviceToDevice));

  void* kernelArgs[] = {&B_d, &C_d, &D_d, reinterpret_cast<void*>(&NElem)};
  hipKernelNodeParams kernelNodeParams{};
  kernelNodeParams.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  kernelNodeParams.gridDim = dim3(blocks);
  kernelNodeParams.blockDim = dim3(threadsPerBlock);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs);
  kernelNodeParams.extra = nullptr;

  std::vector<hipGraphNode_t> childDeps{childMemset, childMemcpy};
  HIP_CHECK(hipGraphAddKernelNode(&childKernel, childGraph, childDeps.data(), childDeps.size(),
                                  &kernelNodeParams));

  // Parent graph: two roots joining on the child node.
  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t memcpyH2D_A, memcpyH2D_S, childGraphNode, memcpyD2H;
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_A, graph, nullptr, 0, A_d, A_h.data(), Nbytes,
                                    hipMemcpyHostToDevice));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_S, graph, nullptr, 0, S_d, S_h.data(), Nbytes,
                                    hipMemcpyHostToDevice));

  std::vector<hipGraphNode_t> parentDeps{memcpyH2D_A, memcpyH2D_S};
  HIP_CHECK(hipGraphAddChildGraphNode(&childGraphNode, graph, parentDeps.data(), parentDeps.size(),
                                      childGraph));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H, graph, &childGraphNode, 1, result_h.data(), D_d,
                                    Nbytes, hipMemcpyDeviceToHost));

  hipGraphExec_t graphExec;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + A_h[i];
  HipTest::checkTest(expected.data(), result_h.data(), N);

  // The parent holds a clone of the caller's graph, not the caller's graph itself.
  hipGraph_t embeddedGraph = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(childGraphNode, &embeddedGraph));
  REQUIRE(embeddedGraph != nullptr);
  REQUIRE(embeddedGraph != childGraph);

  hipGraphNode_t embMemset = GraphGetUniqueNodeOfType(embeddedGraph, hipGraphNodeTypeMemset);
  hipGraphNode_t embMemcpy = GraphGetUniqueNodeOfType(embeddedGraph, hipGraphNodeTypeMemcpy);
  hipGraphNode_t embKernel = GraphGetUniqueNodeOfType(embeddedGraph, hipGraphNodeTypeKernel);

  SECTION("Update embedded memset node with hipGraphExecMemsetNodeSetParams") {
    memsetParams.value = kMemsetVal1;
    HIP_CHECK(hipGraphExecMemsetNodeSetParams(graphExec, embMemset, &memsetParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal1 + A_h[i];
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update embedded memcpy node with hipGraphExecMemcpyNodeSetParams1D") {
    // Switch the source from A_d to S_d; the kind must stay DeviceToDevice.
    HIP_CHECK(hipGraphExecMemcpyNodeSetParams1D(graphExec, embMemcpy, C_d, S_d, Nbytes,
                                                hipMemcpyDeviceToDevice));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + S_h[i];
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update embedded kernel node with hipGraphExecKernelNodeSetParams") {
    // Only the arguments change: both inputs become B_d, so D_d = 2 * kMemsetVal0.
    void* kernelArgsUpdated[] = {&B_d, &B_d, &D_d, reinterpret_cast<void*>(&NElem)};
    kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgsUpdated);
    HIP_CHECK(hipGraphExecKernelNodeSetParams(graphExec, embKernel, &kernelNodeParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + kMemsetVal0;
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update embedded memset node with generic hipGraphExecNodeSetParams") {
    hipGraphNodeParams nodeParams{};
    nodeParams.type = hipGraphNodeTypeMemset;
    nodeParams.memset.dst = B_d;
    nodeParams.memset.elementSize = sizeof(int);
    nodeParams.memset.width = N;
    nodeParams.memset.height = 1;
    nodeParams.memset.pitch = 0;
    nodeParams.memset.value = kMemsetVal2;
    HIP_CHECK(hipGraphExecNodeSetParams(graphExec, embMemset, &nodeParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal2 + A_h[i];
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Caller's own child graph node handles are rejected") {
    // The child was cloned on add, so these nodes are not part of the parent graph.
    HIP_CHECK_ERROR(hipGraphExecMemsetNodeSetParams(graphExec, childMemset, &memsetParams),
                    hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipGraphExecMemcpyNodeSetParams1D(graphExec, childMemcpy, C_d, S_d, Nbytes,
                                                      hipMemcpyDeviceToDevice),
                    hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipGraphExecKernelNodeSetParams(graphExec, childKernel, &kernelNodeParams),
                    hipErrorInvalidValue);

    // The rejected updates must not have disturbed the graph.
    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(childGraph));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
  HIP_CHECK(hipFree(D_d));
  HIP_CHECK(hipFree(S_d));
}

/*
   Update a node two levels deep through the parent's executable graph.

   parent:      memcpyH2D_A (A_h->A_d) -> outerChildNode -> memcpyD2H (C_d->result_h)
   outerChild:  memset (B_d=val) -> innerChildNode
   innerChild:  kernel vectorADD(A_d, B_d, C_d)

   A one-level child only recurses into ResolveClonedNode once before hitting the
   graphExec's own node map, so it does not cover the multi-level walk or the chained
   per-child lookups. Here the innermost kernel is reached by calling
   hipGraphChildGraphNodeGetGraph twice, and the packet rewrite has to land on the
   innermost child graph node rather than the outer one.
 */
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_UpdateNestedChildGraphNodes) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr auto blocksPerCU = 6;
  constexpr auto threadsPerBlock = 256;
  constexpr int kMemsetVal0 = 7;
  constexpr int kMemsetVal1 = 19;
  size_t NElem{N};
  unsigned blocks = HipTest::setNumBlocks(blocksPerCU, threadsPerBlock, N);

  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr};
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  HIP_CHECK(hipMalloc(&B_d, Nbytes));
  HIP_CHECK(hipMalloc(&C_d, Nbytes));

  std::vector<int> A_h(N), result_h(N), expected(N);
  for (size_t i = 0; i < N; ++i) A_h[i] = static_cast<int>(i) + 1;

  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));

  // Innermost graph: one kernel, C_d = A_d + B_d.
  hipGraph_t innerGraph;
  HIP_CHECK(hipGraphCreate(&innerGraph, 0));

  void* kernelArgs[] = {&A_d, &B_d, &C_d, reinterpret_cast<void*>(&NElem)};
  hipKernelNodeParams kernelNodeParams{};
  kernelNodeParams.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  kernelNodeParams.gridDim = dim3(blocks);
  kernelNodeParams.blockDim = dim3(threadsPerBlock);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs);
  kernelNodeParams.extra = nullptr;

  hipGraphNode_t innerKernel;
  HIP_CHECK(hipGraphAddKernelNode(&innerKernel, innerGraph, nullptr, 0, &kernelNodeParams));

  // Outer child graph: memset feeding the nested child graph node.
  hipGraph_t outerGraph;
  HIP_CHECK(hipGraphCreate(&outerGraph, 0));

  hipMemsetParams memsetParams{};
  memsetParams.dst = B_d;
  memsetParams.elementSize = sizeof(int);
  memsetParams.width = N;
  memsetParams.height = 1;
  memsetParams.pitch = 0;
  memsetParams.value = kMemsetVal0;

  hipGraphNode_t outerMemset, innerChildNode;
  HIP_CHECK(hipGraphAddMemsetNode(&outerMemset, outerGraph, nullptr, 0, &memsetParams));
  HIP_CHECK(hipGraphAddChildGraphNode(&innerChildNode, outerGraph, &outerMemset, 1, innerGraph));

  // Parent graph.
  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t memcpyH2D_A, outerChildNode, memcpyD2H;
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_A, graph, nullptr, 0, A_d, A_h.data(), Nbytes,
                                    hipMemcpyHostToDevice));
  HIP_CHECK(hipGraphAddChildGraphNode(&outerChildNode, graph, &memcpyH2D_A, 1, outerGraph));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H, graph, &outerChildNode, 1, result_h.data(), C_d,
                                    Nbytes, hipMemcpyDeviceToHost));

  hipGraphExec_t graphExec;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  for (size_t i = 0; i < N; ++i) expected[i] = A_h[i] + kMemsetVal0;
  HipTest::checkTest(expected.data(), result_h.data(), N);

  // Walk down two levels of embedded graphs.
  hipGraph_t embeddedOuter = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(outerChildNode, &embeddedOuter));
  REQUIRE(embeddedOuter != outerGraph);

  hipGraphNode_t embeddedInnerChildNode =
      GraphGetUniqueNodeOfType(embeddedOuter, hipGraphNodeTypeGraph);
  hipGraph_t embeddedInner = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(embeddedInnerChildNode, &embeddedInner));
  REQUIRE(embeddedInner != innerGraph);

  SECTION("Update kernel node at nesting depth two") {
    hipGraphNode_t embeddedKernel = GraphGetUniqueNodeOfType(embeddedInner, hipGraphNodeTypeKernel);
    // Both inputs become B_d, so C_d = 2 * kMemsetVal0 and no longer depends on A_d.
    void* kernelArgsUpdated[] = {&B_d, &B_d, &C_d, reinterpret_cast<void*>(&NElem)};
    kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgsUpdated);
    HIP_CHECK(hipGraphExecKernelNodeSetParams(graphExec, embeddedKernel, &kernelNodeParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + kMemsetVal0;
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update memset node at nesting depth one of the same graph") {
    hipGraphNode_t embeddedMemset = GraphGetUniqueNodeOfType(embeddedOuter, hipGraphNodeTypeMemset);
    memsetParams.value = kMemsetVal1;
    HIP_CHECK(hipGraphExecMemsetNodeSetParams(graphExec, embeddedMemset, &memsetParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = A_h[i] + kMemsetVal1;
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update both nesting levels") {
    hipGraphNode_t embeddedKernel = GraphGetUniqueNodeOfType(embeddedInner, hipGraphNodeTypeKernel);
    hipGraphNode_t embeddedMemset = GraphGetUniqueNodeOfType(embeddedOuter, hipGraphNodeTypeMemset);

    memsetParams.value = kMemsetVal1;
    HIP_CHECK(hipGraphExecMemsetNodeSetParams(graphExec, embeddedMemset, &memsetParams));
    void* kernelArgsUpdated[] = {&B_d, &B_d, &C_d, reinterpret_cast<void*>(&NElem)};
    kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgsUpdated);
    HIP_CHECK(hipGraphExecKernelNodeSetParams(graphExec, embeddedKernel, &kernelNodeParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal1 + kMemsetVal1;
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphDestroy(outerGraph));
  HIP_CHECK(hipGraphDestroy(innerGraph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
}

/*
   An embedded child graph node handle belonging to a different parent graph must not
   resolve against this graphExec.

   This is a different rejection path from passing the caller's own child graph nodes.
   Those belong to a plain graph, so the lookup fails immediately when it cannot treat
   their parent as a child graph node. A foreign embedded node does have a child graph
   node as its parent, so the lookup recurses, misses, and has to terminate cleanly
   instead of resolving to the wrong node.
 */
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_NodeFromUnrelatedGraphRejected) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr auto blocksPerCU = 6;
  constexpr auto threadsPerBlock = 256;
  constexpr int kMemsetVal = 3;
  size_t NElem{N};
  unsigned blocks = HipTest::setNumBlocks(blocksPerCU, threadsPerBlock, N);

  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr};
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  HIP_CHECK(hipMalloc(&B_d, Nbytes));
  HIP_CHECK(hipMalloc(&C_d, Nbytes));

  std::vector<int> A_h(N), result_h(N), expected(N);
  for (size_t i = 0; i < N; ++i) A_h[i] = static_cast<int>(i) + 1;

  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));

  hipMemsetParams memsetParams{};
  memsetParams.dst = B_d;
  memsetParams.elementSize = sizeof(int);
  memsetParams.width = N;
  memsetParams.height = 1;
  memsetParams.pitch = 0;
  memsetParams.value = kMemsetVal;

  void* kernelArgs[] = {&A_d, &B_d, &C_d, reinterpret_cast<void*>(&NElem)};
  hipKernelNodeParams kernelNodeParams{};
  kernelNodeParams.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  kernelNodeParams.gridDim = dim3(blocks);
  kernelNodeParams.blockDim = dim3(threadsPerBlock);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs);
  kernelNodeParams.extra = nullptr;

  // Builds parent -> child(memset -> kernel) -> D2H and instantiates it.
  auto buildPipeline = [&](hipGraph_t* childGraph, hipGraph_t* parentGraph,
                           hipGraphNode_t* childNode, hipGraphExec_t* exec, int* resultHost) {
    HIP_CHECK(hipGraphCreate(childGraph, 0));
    hipGraphNode_t cMemset, cKernel;
    HIP_CHECK(hipGraphAddMemsetNode(&cMemset, *childGraph, nullptr, 0, &memsetParams));
    HIP_CHECK(hipGraphAddKernelNode(&cKernel, *childGraph, &cMemset, 1, &kernelNodeParams));

    HIP_CHECK(hipGraphCreate(parentGraph, 0));
    hipGraphNode_t h2d, d2h;
    HIP_CHECK(hipGraphAddMemcpyNode1D(&h2d, *parentGraph, nullptr, 0, A_d, A_h.data(), Nbytes,
                                      hipMemcpyHostToDevice));
    HIP_CHECK(hipGraphAddChildGraphNode(childNode, *parentGraph, &h2d, 1, *childGraph));
    HIP_CHECK(hipGraphAddMemcpyNode1D(&d2h, *parentGraph, childNode, 1, resultHost, C_d, Nbytes,
                                      hipMemcpyDeviceToHost));
    HIP_CHECK(hipGraphInstantiate(exec, *parentGraph, nullptr, nullptr, 0));
  };

  hipGraph_t childGraphA, graphA, childGraphB, graphB;
  hipGraphNode_t childNodeA, childNodeB;
  hipGraphExec_t graphExecA, graphExecB;
  std::vector<int> resultB(N);

  buildPipeline(&childGraphA, &graphA, &childNodeA, &graphExecA, result_h.data());
  buildPipeline(&childGraphB, &graphB, &childNodeB, &graphExecB, resultB.data());

  HIP_CHECK(hipGraphLaunch(graphExecA, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  for (size_t i = 0; i < N; ++i) expected[i] = A_h[i] + kMemsetVal;
  HipTest::checkTest(expected.data(), result_h.data(), N);

  // Nodes of graphB's embedded child graph: valid nodes, wrong graphExec.
  hipGraph_t embeddedB = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(childNodeB, &embeddedB));
  hipGraphNode_t foreignMemset = GraphGetUniqueNodeOfType(embeddedB, hipGraphNodeTypeMemset);
  hipGraphNode_t foreignKernel = GraphGetUniqueNodeOfType(embeddedB, hipGraphNodeTypeKernel);

  HIP_CHECK_ERROR(hipGraphExecMemsetNodeSetParams(graphExecA, foreignMemset, &memsetParams),
                  hipErrorInvalidValue);
  HIP_CHECK_ERROR(hipGraphExecKernelNodeSetParams(graphExecA, foreignKernel, &kernelNodeParams),
                  hipErrorInvalidValue);

  // graphB's own top level child graph node is equally foreign to graphExecA.
  HIP_CHECK_ERROR(hipGraphExecChildGraphNodeSetParams(graphExecA, childNodeB, childGraphA),
                  hipErrorInvalidValue);

  // The rejected updates must not have disturbed either graph.
  HIP_CHECK(hipGraphLaunch(graphExecA, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  HipTest::checkTest(expected.data(), result_h.data(), N);

  HIP_CHECK(hipGraphLaunch(graphExecB, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  HipTest::checkTest(expected.data(), resultB.data(), N);

  HIP_CHECK(hipGraphExecDestroy(graphExecA));
  HIP_CHECK(hipGraphExecDestroy(graphExecB));
  HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipGraphDestroy(graphB));
  HIP_CHECK(hipGraphDestroy(childGraphA));
  HIP_CHECK(hipGraphDestroy(childGraphB));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
}

/*
   Child graph node ownership MOVE: the parent takes the caller's graph itself rather than
   cloning it, so the caller's own node handles become nodes of the parent's tree and stay
   usable for per-node updates against the parent's executable graph.

   parent:  memcpyH2D_A (A_h->A_d)   memcpyH2D_S (S_h->S_d)
                           \            /
                       movedChildNode (ownership = Move)
                                 |
                          memcpyD2H (D_d->result_h)

   child:   memset (B_d=val)        memcpyD2D (A_d->C_d)
                           \            /
                   kernel vectorADD(B_d, C_d, D_d)

   The moved graph is owned by the parent and must not be destroyed by the test: it is
   released when the parent graph is destroyed.
 */
// Child graph node ownership was introduced in CUDA 12.9. Older CUDA has neither the
// ownership enum nor the 'ownership' member of cudaChildGraphNodeParams, so this test
// cannot be compiled there at all.
#if HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_MovedChildGraphOwnership) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr auto blocksPerCU = 6;
  constexpr auto threadsPerBlock = 256;
  constexpr int kMemsetVal0 = 5;
  constexpr int kMemsetVal1 = 11;
  size_t NElem{N};
  unsigned blocks = HipTest::setNumBlocks(blocksPerCU, threadsPerBlock, N);

  int *A_d{nullptr}, *B_d{nullptr}, *C_d{nullptr}, *D_d{nullptr}, *S_d{nullptr};
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  HIP_CHECK(hipMalloc(&B_d, Nbytes));
  HIP_CHECK(hipMalloc(&C_d, Nbytes));
  HIP_CHECK(hipMalloc(&D_d, Nbytes));
  HIP_CHECK(hipMalloc(&S_d, Nbytes));

  std::vector<int> A_h(N), S_h(N), result_h(N), expected(N);
  for (size_t i = 0; i < N; ++i) {
    A_h[i] = static_cast<int>(i) + 1;
    S_h[i] = static_cast<int>(i) + 1000;
  }

  hipStream_t streamForGraph;
  HIP_CHECK(hipStreamCreate(&streamForGraph));

  // The child graph whose ownership is handed to the parent. Its node handles are kept
  // and used directly for the exec updates below.
  hipGraph_t childGraph;
  HIP_CHECK(hipGraphCreate(&childGraph, 0));

  hipMemsetParams memsetParams{};
  memsetParams.dst = B_d;
  memsetParams.elementSize = sizeof(int);
  memsetParams.width = N;
  memsetParams.height = 1;
  memsetParams.pitch = 0;
  memsetParams.value = kMemsetVal0;

  hipGraphNode_t childMemset, childMemcpy, childKernel;
  HIP_CHECK(hipGraphAddMemsetNode(&childMemset, childGraph, nullptr, 0, &memsetParams));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&childMemcpy, childGraph, nullptr, 0, C_d, A_d, Nbytes,
                                    hipMemcpyDeviceToDevice));

  void* kernelArgs[] = {&B_d, &C_d, &D_d, reinterpret_cast<void*>(&NElem)};
  hipKernelNodeParams kernelNodeParams{};
  kernelNodeParams.func = reinterpret_cast<void*>(HipTest::vectorADD<int>);
  kernelNodeParams.gridDim = dim3(blocks);
  kernelNodeParams.blockDim = dim3(threadsPerBlock);
  kernelNodeParams.sharedMemBytes = 0;
  kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgs);
  kernelNodeParams.extra = nullptr;

  std::vector<hipGraphNode_t> childDeps{childMemset, childMemcpy};
  HIP_CHECK(hipGraphAddKernelNode(&childKernel, childGraph, childDeps.data(), childDeps.size(),
                                  &kernelNodeParams));

  // Parent graph.
  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t memcpyH2D_A, memcpyH2D_S, movedChildNode, memcpyD2H;
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_A, graph, nullptr, 0, A_d, A_h.data(), Nbytes,
                                    hipMemcpyHostToDevice));
  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyH2D_S, graph, nullptr, 0, S_d, S_h.data(), Nbytes,
                                    hipMemcpyHostToDevice));

  // Move the child graph into the parent.
  hipGraphNodeParams childNodeParams{};
  childNodeParams.type = hipGraphNodeTypeGraph;
  childNodeParams.graph.graph = childGraph;
  childNodeParams.graph.ownership = hipGraphChildGraphOwnershipMove;
  std::vector<hipGraphNode_t> parentDeps{memcpyH2D_A, memcpyH2D_S};
  HIP_CHECK(hipGraphAddNode(&movedChildNode, graph, parentDeps.data(), parentDeps.size(),
                            &childNodeParams));

  HIP_CHECK(hipGraphAddMemcpyNode1D(&memcpyD2H, graph, &movedChildNode, 1, result_h.data(), D_d,
                                    Nbytes, hipMemcpyDeviceToHost));

  // Under MOVE the parent holds the caller's graph itself, not a copy of it.
  hipGraph_t embeddedGraph = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(movedChildNode, &embeddedGraph));
  REQUIRE(embeddedGraph == childGraph);

  hipGraphExec_t graphExec;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));
  for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + A_h[i];
  HipTest::checkTest(expected.data(), result_h.data(), N);

  SECTION("Update moved child memset node with the caller's own handle") {
    memsetParams.value = kMemsetVal1;
    HIP_CHECK(hipGraphExecMemsetNodeSetParams(graphExec, childMemset, &memsetParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal1 + A_h[i];
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update moved child memcpy node with the caller's own handle") {
    HIP_CHECK(hipGraphExecMemcpyNodeSetParams1D(graphExec, childMemcpy, C_d, S_d, Nbytes,
                                                hipMemcpyDeviceToDevice));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + S_h[i];
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update moved child kernel node with the caller's own handle") {
    void* kernelArgsUpdated[] = {&B_d, &B_d, &D_d, reinterpret_cast<void*>(&NElem)};
    kernelNodeParams.kernelParams = reinterpret_cast<void**>(kernelArgsUpdated);
    HIP_CHECK(hipGraphExecKernelNodeSetParams(graphExec, childKernel, &kernelNodeParams));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal0 + kMemsetVal0;
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Update every moved child node in one pass") {
    memsetParams.value = kMemsetVal1;
    HIP_CHECK(hipGraphExecMemsetNodeSetParams(graphExec, childMemset, &memsetParams));
    HIP_CHECK(hipGraphExecMemcpyNodeSetParams1D(graphExec, childMemcpy, C_d, S_d, Nbytes,
                                                hipMemcpyDeviceToDevice));

    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    for (size_t i = 0; i < N; ++i) expected[i] = kMemsetVal1 + S_h[i];
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  SECTION("Queries on the moved graph still see its nodes") {
    size_t numNodes = 0;
    HIP_CHECK(hipGraphGetNodes(childGraph, nullptr, &numNodes));
    REQUIRE(numNodes == 3);
  }

  SECTION("Nodes added through the moved graph are not lost") {
    // The caller's handle is the graph the child node holds, so an added node joins the
    // child graph itself.
    size_t before = 0;
    HIP_CHECK(hipGraphGetNodes(childGraph, nullptr, &before));
    hipGraphNode_t addedNode = nullptr;
    HIP_CHECK(hipGraphAddEmptyNode(&addedNode, childGraph, nullptr, 0));
    REQUIRE(addedNode != nullptr);
    size_t after = 0;
    HIP_CHECK(hipGraphGetNodes(childGraph, nullptr, &after));
    REQUIRE(after == before + 1);
  }

  SECTION("Nodes added to the parent do not leak into the moved graph") {
    // The mirror of the case above: a node added to the parent is a sibling of the child
    // node, not a member of the moved graph.
    size_t childBefore = 0, parentBefore = 0;
    HIP_CHECK(hipGraphGetNodes(childGraph, nullptr, &childBefore));
    HIP_CHECK(hipGraphGetNodes(graph, nullptr, &parentBefore));

    hipGraphNode_t siblingNode = nullptr;
    HIP_CHECK(hipGraphAddEmptyNode(&siblingNode, graph, nullptr, 0));

    size_t childAfter = 0, parentAfter = 0;
    HIP_CHECK(hipGraphGetNodes(childGraph, nullptr, &childAfter));
    HIP_CHECK(hipGraphGetNodes(graph, nullptr, &parentAfter));
    REQUIRE(childAfter == childBefore);
    REQUIRE(parentAfter == parentBefore + 1);
  }

  SECTION("A clone of the parent does not share ownership of the moved graph") {
    // The clone copies the child's contents into a graph of its own; it must not share the
    // caller's moved graph object, or destroying the clone and the original would free that
    // object twice.
    hipGraph_t clonedParent = nullptr;
    HIP_CHECK(hipGraphClone(&clonedParent, graph));
    REQUIRE(clonedParent != nullptr);

    size_t clonedNodes = 0;
    HIP_CHECK(hipGraphGetNodes(clonedParent, nullptr, &clonedNodes));
    REQUIRE(clonedNodes > 0);

    // Destroying the clone must leave the original and its moved child intact; the
    // original is torn down by this test's normal cleanup, which is the second free.
    HIP_CHECK(hipGraphDestroy(clonedParent));
    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
  }

  SECTION("Dependencies can be edited through the moved graph") {
    // The caller's node handles still belong to the caller's graph, which the child node now
    // holds, so the membership checks in these APIs pass. childMemset and childMemcpy are
    // siblings feeding childKernel, so no edge exists between them yet.
    size_t before = 0;
    HIP_CHECK(hipGraphGetEdges(childGraph, nullptr, nullptr, &before));

    HIP_CHECK(hipGraphAddDependencies(childGraph, &childMemset, &childMemcpy, 1));
    size_t afterAdd = 0;
    HIP_CHECK(hipGraphGetEdges(childGraph, nullptr, nullptr, &afterAdd));
    REQUIRE(afterAdd == before + 1);

    HIP_CHECK(hipGraphRemoveDependencies(childGraph, &childMemset, &childMemcpy, 1));
    size_t afterRemove = 0;
    HIP_CHECK(hipGraphGetEdges(childGraph, nullptr, nullptr, &afterRemove));
    REQUIRE(afterRemove == before);
  }

  SECTION("Cloning the moved graph copies its nodes") {
    // The caller's handle is the moved graph itself, so the clone copies its three nodes.
    hipGraph_t clonedGraph = nullptr;
    HIP_CHECK(hipGraphClone(&clonedGraph, childGraph));
    size_t numNodes = 0;
    HIP_CHECK(hipGraphGetNodes(clonedGraph, nullptr, &numNodes));
    REQUIRE(numNodes == 3);
    // The clone is independent: it is not owned by the parent and destroys on its own.
    HIP_CHECK(hipGraphDestroy(clonedGraph));
  }

  SECTION("The moved graph cannot be used independently") {
    // What matters here is that each operation is rejected. The two runtimes disagree on
    // which code to use: AMD reports hipErrorInvalidValue throughout, while CUDA reports
    // hipErrorNotSupported for instantiation and re-parenting (and hipErrorInvalidValue
    // for destroy and exec update), so those cases accept either.

    // Owned by the parent now: destroyed with it, not on its own.
    HIP_CHECK_ERROR(hipGraphDestroy(childGraph), hipErrorInvalidValue);

    hipGraphExec_t strayExec = nullptr;
    HIP_CHECK_ERRORS(hipGraphInstantiate(&strayExec, childGraph, nullptr, nullptr, 0),
                     hipErrorInvalidValue, hipErrorNotSupported);
    HIP_CHECK_ERRORS(hipGraphInstantiateWithFlags(&strayExec, childGraph, 0),
                     hipErrorInvalidValue, hipErrorNotSupported);

    hipGraph_t otherParent = nullptr;
    HIP_CHECK(hipGraphCreate(&otherParent, 0));
    hipGraphNode_t strayNode = nullptr;
    HIP_CHECK_ERRORS(hipGraphAddChildGraphNode(&strayNode, otherParent, nullptr, 0, childGraph),
                     hipErrorInvalidValue, hipErrorNotSupported);
    hipGraphNodeParams strayParams{};
    strayParams.type = hipGraphNodeTypeGraph;
    strayParams.graph.graph = childGraph;
    strayParams.graph.ownership = hipGraphChildGraphOwnershipMove;
    HIP_CHECK_ERRORS(hipGraphAddNode(&strayNode, otherParent, nullptr, 0, &strayParams),
                     hipErrorInvalidValue, hipErrorNotSupported);
    HIP_CHECK(hipGraphDestroy(otherParent));

    hipGraphNode_t errorNode = nullptr;
    hipGraphExecUpdateResult updateResult;
    HIP_CHECK_ERROR(hipGraphExecUpdate(graphExec, childGraph, &errorNode, &updateResult),
                    hipErrorInvalidValue);

    // None of the rejections disturbed the graph.
    HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
    HIP_CHECK(hipStreamSynchronize(streamForGraph));
    HipTest::checkTest(expected.data(), result_h.data(), N);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  // Destroys the moved child graph too; childGraph must not be destroyed separately.
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
  HIP_CHECK(hipFree(A_d));
  HIP_CHECK(hipFree(B_d));
  HIP_CHECK(hipFree(C_d));
  HIP_CHECK(hipFree(D_d));
  HIP_CHECK(hipFree(S_d));
}
#endif  // HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)

/*
   Ownership MOVE hands the parent the caller's graph object itself, so it is legal only
   for a standalone graph that no node already owns, and only when that graph does not
   already contain the destination. Both rejected shapes would otherwise corrupt the tree:

     - Moving a node's embedded graph (what hipGraphChildGraphNodeGetGraph returns for a
       cloned child) would give one node two owners, so destroying both parents frees it
       twice.
     - Moving a graph into something it already contains would make it transitively
       contain itself, recursing without bound when instantiate clones the tree.
 */
#if HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_MovedChildGraphOwnershipNegative) {
  SECTION("Move rejected for a bad dependency leaves the parent unchanged") {
    hipGraph_t childGraph, parent, otherGraph;
    HIP_CHECK(hipGraphCreate(&childGraph, 0));
    HIP_CHECK(hipGraphCreate(&parent, 0));
    HIP_CHECK(hipGraphCreate(&otherGraph, 0));

    hipGraphNode_t childEmpty, parentEmpty, foreignDep;
    HIP_CHECK(hipGraphAddEmptyNode(&childEmpty, childGraph, nullptr, 0));
    HIP_CHECK(hipGraphAddEmptyNode(&parentEmpty, parent, nullptr, 0));
    // A dependency from a different graph than the one being added to is invalid.
    HIP_CHECK(hipGraphAddEmptyNode(&foreignDep, otherGraph, nullptr, 0));

    hipGraphNodeParams moveParams{};
    moveParams.type = hipGraphNodeTypeGraph;
    moveParams.graph.graph = childGraph;
    moveParams.graph.ownership = hipGraphChildGraphOwnershipMove;
    hipGraphNode_t movedNode = nullptr;
    HIP_CHECK_ERROR(hipGraphAddNode(&movedNode, parent, &foreignDep, 1, &moveParams),
                    hipErrorInvalidValue);

    // No partly added child node was left behind: the parent still has only its own node,
    // and it can still be cloned and instantiated.
    size_t parentNodes = 0;
    HIP_CHECK(hipGraphGetNodes(parent, nullptr, &parentNodes));
    REQUIRE(parentNodes == 1);
    hipGraph_t clonedParent = nullptr;
    HIP_CHECK(hipGraphClone(&clonedParent, parent));
    HIP_CHECK(hipGraphDestroy(clonedParent));
    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, parent, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphExecDestroy(graphExec));

    // The caller kept its graph.
    HIP_CHECK(hipGraphDestroy(childGraph));
    HIP_CHECK(hipGraphDestroy(parent));
    HIP_CHECK(hipGraphDestroy(otherGraph));
  }

  SECTION("Move of a graph already embedded in a cloned child node is rejected") {
    hipGraph_t childGraph, parentA, parentB;
    HIP_CHECK(hipGraphCreate(&childGraph, 0));
    HIP_CHECK(hipGraphCreate(&parentA, 0));
    HIP_CHECK(hipGraphCreate(&parentB, 0));

    hipGraphNode_t childEmpty;
    HIP_CHECK(hipGraphAddEmptyNode(&childEmpty, childGraph, nullptr, 0));

    hipGraphNode_t clonedChildNode;
    HIP_CHECK(hipGraphAddChildGraphNode(&clonedChildNode, parentA, nullptr, 0, childGraph));

    // For a cloned child this is the node's own graph, not the caller's handle.
    hipGraph_t embeddedGraph = nullptr;
    HIP_CHECK(hipGraphChildGraphNodeGetGraph(clonedChildNode, &embeddedGraph));
    REQUIRE(embeddedGraph != nullptr);
    REQUIRE(embeddedGraph != childGraph);

    hipGraphNodeParams moveParams{};
    moveParams.type = hipGraphNodeTypeGraph;
    moveParams.graph.graph = embeddedGraph;
    moveParams.graph.ownership = hipGraphChildGraphOwnershipMove;

    hipGraphNode_t movedNode;
    HIP_CHECK_ERRORS(hipGraphAddNode(&movedNode, parentB, nullptr, 0, &moveParams),
                    hipErrorInvalidValue, hipErrorNotSupported);

    // The rejection left ownership untouched: parentA still owns the embedded node, so
    // tearing both parents down must not free it twice.
    HIP_CHECK(hipGraphDestroy(parentB));
    HIP_CHECK(hipGraphDestroy(parentA));
    HIP_CHECK(hipGraphDestroy(childGraph));
  }

  // Both of these sections segfault on cuda at hipGraphAddNode call.
  #if HT_AMD
  SECTION("Move of a graph into its own descendant is rejected") {
    hipGraph_t outer, inner;
    HIP_CHECK(hipGraphCreate(&outer, 0));
    HIP_CHECK(hipGraphCreate(&inner, 0));

    hipGraphNode_t innerEmpty;
    HIP_CHECK(hipGraphAddEmptyNode(&innerEmpty, inner, nullptr, 0));

    hipGraphNode_t childNode;
    HIP_CHECK(hipGraphAddChildGraphNode(&childNode, outer, nullptr, 0, inner));

    hipGraph_t embeddedInner = nullptr;
    HIP_CHECK(hipGraphChildGraphNodeGetGraph(childNode, &embeddedInner));
    REQUIRE(embeddedInner != nullptr);

    // outer already contains embeddedInner, so moving outer underneath it would make
    // outer contain itself.
    hipGraphNodeParams moveParams{};
    moveParams.type = hipGraphNodeTypeGraph;
    moveParams.graph.graph = outer;
    moveParams.graph.ownership = hipGraphChildGraphOwnershipMove;

    hipGraphNode_t cycleNode;
    HIP_CHECK_ERROR(hipGraphAddNode(&cycleNode, embeddedInner, nullptr, 0, &moveParams),
                    hipErrorInvalidValue);

    // outer is still instantiable, so the rejected call did not disturb it.
    hipGraphExec_t graphExec;
    HIP_CHECK(hipGraphInstantiate(&graphExec, outer, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphExecDestroy(graphExec));

    HIP_CHECK(hipGraphDestroy(outer));
    HIP_CHECK(hipGraphDestroy(inner));
  }

  SECTION("Move of a graph into itself is rejected") {
    hipGraph_t graph;
    HIP_CHECK(hipGraphCreate(&graph, 0));

    hipGraphNode_t emptyNode;
    HIP_CHECK(hipGraphAddEmptyNode(&emptyNode, graph, nullptr, 0));

    hipGraphNodeParams moveParams{};
    moveParams.type = hipGraphNodeTypeGraph;
    moveParams.graph.graph = graph;
    moveParams.graph.ownership = hipGraphChildGraphOwnershipMove;

    hipGraphNode_t selfNode;
    HIP_CHECK_ERROR(hipGraphAddNode(&selfNode, graph, nullptr, 0, &moveParams),
                    hipErrorInvalidValue);

    HIP_CHECK(hipGraphDestroy(graph));
  }

  SECTION("A destroyed graph handle is rejected before the ownership check reads it") {
    // Create everything first, so no new graph can take the destroyed graph's address.
    hipGraph_t parent, validGraph, staleGraph;
    HIP_CHECK(hipGraphCreate(&parent, 0));
    HIP_CHECK(hipGraphCreate(&validGraph, 0));
    hipGraphExec_t graphExec;
    HIP_CHECK(hipGraphInstantiate(&graphExec, validGraph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphCreate(&staleGraph, 0));
    HIP_CHECK(hipGraphDestroy(staleGraph));

    hipGraphNode_t childNode;
    HIP_CHECK_ERROR(hipGraphAddChildGraphNode(&childNode, parent, nullptr, 0, staleGraph),
                    hipErrorInvalidValue);
    hipGraphExec_t staleExec;
    HIP_CHECK_ERROR(hipGraphInstantiate(&staleExec, staleGraph, nullptr, nullptr, 0),
                    hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipGraphInstantiateWithFlags(&staleExec, staleGraph, 0),
                    hipErrorInvalidValue);
    hipGraphInstantiateParams instantiateParams{};
    HIP_CHECK_ERROR(hipGraphInstantiateWithParams(&staleExec, staleGraph, &instantiateParams),
                    hipErrorInvalidValue);
    hipGraphNode_t errorNode;
    hipGraphExecUpdateResult updateResult;
    HIP_CHECK_ERROR(hipGraphExecUpdate(graphExec, staleGraph, &errorNode, &updateResult),
                    hipErrorInvalidValue);

    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipGraphDestroy(validGraph));
    HIP_CHECK(hipGraphDestroy(parent));
  }

  // HIP limitation: a graph cannot be both a stream's capture graph and a moved child graph.
  SECTION("Move of a graph an active capture records into is rejected") {
    const bool captureToGraph = GENERATE(false, true);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    hipGraph_t parent, captureGraph = nullptr;
    HIP_CHECK(hipGraphCreate(&parent, 0));
    if (captureToGraph) {
      HIP_CHECK(hipGraphCreate(&captureGraph, 0));
      HIP_CHECK(hipStreamBeginCaptureToGraph(stream, captureGraph, nullptr, nullptr, 0,
                                             hipStreamCaptureModeGlobal));
    } else {
      HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
      hipStreamCaptureStatus captureStatus;
      HIP_CHECK(hipStreamGetCaptureInfo_v2(stream, &captureStatus, nullptr, &captureGraph));
    }

    hipGraphNodeParams moveParams{};
    moveParams.type = hipGraphNodeTypeGraph;
    moveParams.graph.graph = captureGraph;
    moveParams.graph.ownership = hipGraphChildGraphOwnershipMove;
    hipGraphNode_t childNode;
    HIP_CHECK_ERROR(hipGraphAddNode(&childNode, parent, nullptr, 0, &moveParams),
                    hipErrorInvalidValue);
    size_t numNodes = 0;
    HIP_CHECK(hipGraphGetNodes(parent, nullptr, &numNodes));
    REQUIRE(numNodes == 0);

    // The capture is unaffected, and once it has ended the graph can be moved.
    hipGraph_t captured = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &captured));
    REQUIRE(captured == captureGraph);
    HIP_CHECK(hipGraphAddNode(&childNode, parent, nullptr, 0, &moveParams));

    HIP_CHECK(hipGraphDestroy(parent));
    HIP_CHECK(hipStreamDestroy(stream));
  }

  SECTION("Capture into a moved graph is rejected") {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    hipGraph_t parent, childGraph;
    HIP_CHECK(hipGraphCreate(&parent, 0));
    HIP_CHECK(hipGraphCreate(&childGraph, 0));

    hipGraphNodeParams moveParams{};
    moveParams.type = hipGraphNodeTypeGraph;
    moveParams.graph.graph = childGraph;
    moveParams.graph.ownership = hipGraphChildGraphOwnershipMove;
    hipGraphNode_t childNode;
    HIP_CHECK(hipGraphAddNode(&childNode, parent, nullptr, 0, &moveParams));

    HIP_CHECK_ERROR(hipStreamBeginCaptureToGraph(stream, childGraph, nullptr, nullptr, 0,
                                                 hipStreamCaptureModeGlobal),
                    hipErrorInvalidValue);
    hipStreamCaptureStatus captureStatus = hipStreamCaptureStatusActive;
    HIP_CHECK(hipStreamIsCapturing(stream, &captureStatus));
    REQUIRE(captureStatus == hipStreamCaptureStatusNone);

    // The parent, which still owns the moved graph, is usable.
    hipGraphExec_t graphExec;
    HIP_CHECK(hipGraphInstantiate(&graphExec, parent, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipGraphDestroy(parent));
    HIP_CHECK(hipStreamDestroy(stream));
  }
  #endif  // HT_AMD
}
#endif  // HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)

/*
   Ownership MOVE at more than one level, and removal of a moved child node.

   outer:  movedMiddleNode (move of middle)
   middle: movedInnerNode  (move of inner)
   inner:  memset (A_d = value)

   Each graph object stays the caller's handle after the move, so the innermost memset handle
   can update the outer graph's executable graph directly, two levels down.
*/
#if HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_MovedChildGraphNested) {
  constexpr size_t N = 1024;
  constexpr size_t Nbytes = N * sizeof(int);
  constexpr int kInitialValue = 7;
  constexpr int kUpdatedValue = 9;

  int* A_d = nullptr;
  HIP_CHECK(hipMalloc(&A_d, Nbytes));
  std::vector<int> result(N, 0);
  auto verify = [&](int expected) {
    HIP_CHECK(hipMemcpy(result.data(), A_d, Nbytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < N; ++i) {
      REQUIRE(result[i] == expected);
    }
  };

  hipMemsetParams memsetParams{};
  memsetParams.dst = A_d;
  memsetParams.elementSize = sizeof(int);
  memsetParams.width = N;
  memsetParams.height = 1;
  memsetParams.value = kInitialValue;

  auto moveInto = [](hipGraph_t parent, hipGraph_t child) {
    hipGraphNodeParams params{};
    params.type = hipGraphNodeTypeGraph;
    params.graph.graph = child;
    params.graph.ownership = hipGraphChildGraphOwnershipMove;
    hipGraphNode_t node = nullptr;
    HIP_CHECK(hipGraphAddNode(&node, parent, nullptr, 0, &params));
    return node;
  };

  hipGraph_t inner, middle, outer;
  HIP_CHECK(hipGraphCreate(&inner, 0));
  HIP_CHECK(hipGraphCreate(&middle, 0));
  HIP_CHECK(hipGraphCreate(&outer, 0));
  hipGraphNode_t innerMemset = nullptr;
  HIP_CHECK(hipGraphAddMemsetNode(&innerMemset, inner, nullptr, 0, &memsetParams));
  hipGraphNode_t movedInnerNode = moveInto(middle, inner);
  hipGraphNode_t movedMiddleNode = moveInto(outer, middle);

  // Each level holds the caller's own graph object.
  hipGraph_t embedded = nullptr;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(movedMiddleNode, &embedded));
  REQUIRE(embedded == middle);
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(movedInnerNode, &embedded));
  REQUIRE(embedded == inner);

  SECTION("Update the innermost node through the outer exec") {
    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, outer, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graphExec, 0));
    HIP_CHECK(hipStreamSynchronize(0));
    verify(kInitialValue);

    memsetParams.value = kUpdatedValue;
    HIP_CHECK(hipGraphExecMemsetNodeSetParams(graphExec, innerMemset, &memsetParams));
    HIP_CHECK(hipGraphLaunch(graphExec, 0));
    HIP_CHECK(hipStreamSynchronize(0));
    verify(kUpdatedValue);
    HIP_CHECK(hipGraphExecDestroy(graphExec));
  }

  SECTION("Both moved graphs are owned by their parents") {
    HIP_CHECK_ERROR(hipGraphDestroy(inner), hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipGraphDestroy(middle), hipErrorInvalidValue);
    hipGraphExec_t strayExec = nullptr;
    HIP_CHECK_ERRORS(hipGraphInstantiate(&strayExec, inner, nullptr, nullptr, 0),
                     hipErrorInvalidValue, hipErrorNotSupported);
  }

#if HT_AMD
  // Not run on CUDA: whether removing a node frees the graph moved into it is not documented.
  SECTION("Destroying a moved child node frees the graph moved into it") {
    hipGraphNode_t outerMemset = nullptr;
    memsetParams.value = kUpdatedValue;
    HIP_CHECK(hipGraphAddMemsetNode(&outerMemset, outer, nullptr, 0, &memsetParams));
    // Frees middle, and with it inner, which middle owns.
    HIP_CHECK(hipGraphDestroyNode(movedMiddleNode));
    size_t outerNodes = 0;
    HIP_CHECK(hipGraphGetNodes(outer, nullptr, &outerNodes));
    REQUIRE(outerNodes == 1);

    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graphExec, outer, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graphExec, 0));
    HIP_CHECK(hipStreamSynchronize(0));
    verify(kUpdatedValue);
    HIP_CHECK(hipGraphExecDestroy(graphExec));
  }
#endif  // HT_AMD

  // Destroys middle and inner too; they must not be destroyed separately.
  HIP_CHECK(hipGraphDestroy(outer));
  HIP_CHECK(hipFree(A_d));
}
#endif  // HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)

#if HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)
static __global__ void IncrementCounterKernel(int* counter) { atomicAdd(counter, 1); }

// Launches graph once on stream and returns how many times the captured kernels ran.
static int LaunchAndCountRuns(hipGraph_t graph, hipStream_t stream, int* counter) {
  HIP_CHECK(hipMemset(counter, 0, sizeof(int)));
  hipGraphExec_t graph_exec;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  int runs = 0;
  HIP_CHECK(hipMemcpy(&runs, counter, sizeof(int), hipMemcpyDeviceToHost));
  return runs;
}

/**
 * Test Description
 * ------------------------
 *    - Two independent captures, A and B, run at once with B's graph nested in A's graph:
 * either B's capture graph is moved into a child graph node of A's capture graph, or B
 * captures into the embedded graph of a child graph node of A's capture graph. Ending B and
 * then A returns a graph of A that runs B's captured work through its child graph node.
 * On AMD, tearing A down first, by an invalidated capture or by destroying its stream, leaves
 * B's graph alive: B keeps recording, ends normally and gets back a standalone graph that it
 * can launch and destroy. CUDA frees B's graph along with A's and then crashes, so it runs
 * only the case that ends B first.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecChildGraphNodeSetParams.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExecChildGraphNodeSetParams_NestedCaptureGraphs) {
  enum class Teardown { kEndBFirst, kInvalidateA, kDestroyStreamA };
#if HT_AMD
  const Teardown teardown =
      GENERATE(Teardown::kEndBFirst, Teardown::kInvalidateA, Teardown::kDestroyStreamA);
#else
  const Teardown teardown = Teardown::kEndBFirst;
#endif
  hipStream_t stream_a, stream_b;
  HIP_CHECK(hipStreamCreate(&stream_a));
  HIP_CHECK(hipStreamCreate(&stream_b));
  int* counter = nullptr;
  HIP_CHECK(hipMalloc(&counter, sizeof(int)));

  hipGraph_t graph_a = nullptr, graph_b = nullptr, source = nullptr;
  HIP_CHECK(hipGraphCreate(&graph_a, 0));
  HIP_CHECK(hipStreamBeginCaptureToGraph(stream_a, graph_a, nullptr, nullptr, 0,
                                         hipStreamCaptureModeRelaxed));
  hipGraphNode_t child_node;
  SECTION("B's capture graph moved into A's capture graph") {
    HIP_CHECK(hipGraphCreate(&graph_b, 0));
    HIP_CHECK(hipStreamBeginCaptureToGraph(stream_b, graph_b, nullptr, nullptr, 0,
                                           hipStreamCaptureModeRelaxed));
    hipGraphNodeParams move_params{};
    move_params.type = hipGraphNodeTypeGraph;
    move_params.graph.graph = graph_b;
    move_params.graph.ownership = hipGraphChildGraphOwnershipMove;
    HIP_CHECK(hipGraphAddNode(&child_node, graph_a, nullptr, 0, &move_params));
  }
  SECTION("B captures into an embedded graph of A's capture graph") {
    HIP_CHECK(hipGraphCreate(&source, 0));
    HIP_CHECK(hipGraphAddChildGraphNode(&child_node, graph_a, nullptr, 0, source));
    HIP_CHECK(hipGraphChildGraphNodeGetGraph(child_node, &graph_b));
    HIP_CHECK(hipStreamBeginCaptureToGraph(stream_b, graph_b, nullptr, nullptr, 0,
                                           hipStreamCaptureModeRelaxed));
  }
  IncrementCounterKernel<<<1, 1, 0, stream_b>>>(counter);
  HIP_CHECK(hipGetLastError());

  hipGraph_t captured_a = nullptr, captured_b = nullptr;
  if (teardown == Teardown::kEndBFirst) {
    HIP_CHECK(hipStreamEndCapture(stream_b, &captured_b));
    REQUIRE(captured_b == graph_b);
    HIP_CHECK(hipStreamEndCapture(stream_a, &captured_a));
    REQUIRE(captured_a == graph_a);
    // B's graph is still A's child graph, so launching A runs B's kernel.
    REQUIRE(LaunchAndCountRuns(captured_a, stream_b, counter) == 1);
    HIP_CHECK(hipGraphDestroy(captured_a));
  } else {
    if (teardown == Teardown::kInvalidateA) {
      // Synchronizing a capturing stream is not allowed, and invalidates the capture.
      REQUIRE(hipStreamSynchronize(stream_a) != hipSuccess);
      REQUIRE(hipStreamEndCapture(stream_a, &captured_a) == hipErrorStreamCaptureInvalidated);
      REQUIRE(captured_a == nullptr);
    } else {
      HIP_CHECK(hipStreamDestroy(stream_a));
      stream_a = nullptr;
    }
    (void)hipGetLastError();

    // A's graph is gone, but B's graph outlived it: B keeps recording and ends normally.
    IncrementCounterKernel<<<1, 1, 0, stream_b>>>(counter);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamEndCapture(stream_b, &captured_b));
    REQUIRE(captured_b == graph_b);
    size_t num_nodes = 0;
    HIP_CHECK(hipGraphGetNodes(captured_b, nullptr, &num_nodes));
    REQUIRE(num_nodes == 2);
    REQUIRE(LaunchAndCountRuns(captured_b, stream_b, counter) == 2);
    // No node owns it any more, so the caller destroys it.
    HIP_CHECK(hipGraphDestroy(captured_b));
  }

  if (source != nullptr) {
    HIP_CHECK(hipGraphDestroy(source));
  }
  HIP_CHECK(hipFree(counter));
  if (stream_a != nullptr) {
    HIP_CHECK(hipStreamDestroy(stream_a));
  }
  HIP_CHECK(hipStreamDestroy(stream_b));
}
#endif  // HT_AMD || (HT_NVIDIA && CUDA_VERSION >= 12090)
