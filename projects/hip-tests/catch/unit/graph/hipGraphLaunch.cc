/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_checkers.hh>

/**
 * @addtogroup hipGraphLaunch hipGraphLaunch
 * @{
 * @ingroup GraphTest
 * `hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream)` -
 * Launches an executable graph in a stream
 */

static void HostFunctionSetToZero(void* arg) {
  int* test_number = (int*)arg;
  (*test_number) = 0;
}

static void HostFunctionAddOne(void* arg) {
  int* test_number = (int*)arg;
  (*test_number) += 1;
}

/* create an executable graph that will set an integer pointed to by 'number' to one*/
static void CreateTestExecutableGraph(hipGraphExec_t* graph_exec, int* number) {
  hipGraph_t graph;
  hipGraphNode_t node_error;

  hipGraphNode_t node_set_zero;
  hipHostNodeParams params_set_to_zero = {HostFunctionSetToZero, number};

  hipGraphNode_t node_add_one;
  hipHostNodeParams params_set_add_one = {HostFunctionAddOne, number};

  HIP_CHECK(hipGraphCreate(&graph, 0));

  HIP_CHECK(hipGraphAddHostNode(&node_set_zero, graph, nullptr, 0, &params_set_to_zero));
  HIP_CHECK(hipGraphAddHostNode(&node_add_one, graph, &node_set_zero, 1, &params_set_add_one));

  HIP_CHECK(hipGraphInstantiate(graph_exec, graph, &node_error, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));
}

static void HipGraphLaunch_Positive_Simple(hipStream_t stream) {
  int number = 5;

  hipGraphExec_t graph_exec;
  CreateTestExecutableGraph(&graph_exec, &number);

  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(number == 1);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
}


// Device-side malloc makes the kernel take the hidden heap argument.
static __global__ void HiddenHeapKernel(int* out) {
  int* p = static_cast<int*>(malloc(4 * sizeof(int)));
  if (p != nullptr) {
    p[0] = 42;
    out[0] = p[0];
    free(p);
  } else {
    out[0] = -1;
  }
}

static __global__ void NoHeapKernel(int* out) { out[0] = 1; }

static hipKernelNodeParams HiddenHeapNodeParams(void* func, void** args) {
  hipKernelNodeParams params{};
  params.func = func;
  params.gridDim = dim3(1, 1, 1);
  params.blockDim = dim3(1, 1, 1);
  params.kernelParams = args;
  return params;
}

static hipGraph_t CreateKernelGraph(void* func, void** args, hipGraphNode_t* node = nullptr) {
  hipGraph_t graph;
  hipGraphNode_t kernel_node;
  hipKernelNodeParams params = HiddenHeapNodeParams(func, args);
  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipGraphAddKernelNode(&kernel_node, graph, nullptr, 0, &params));
  if (node != nullptr) {
    *node = kernel_node;
  }
  return graph;
}

static void LaunchAndVerifyHiddenHeap(hipGraphExec_t graph_exec, int* out) {
  HIP_CHECK(hipMemset(out, 0, sizeof(*out)));
  HIP_CHECK(hipGraphLaunch(graph_exec, hipStreamPerThread));
  HIP_CHECK(hipStreamSynchronize(hipStreamPerThread));
  int result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
  REQUIRE(result == 42);
}

/**
 * Test Description
 * ------------------------
 *    - Basic positive test for hipGraphLaunch
 *        -# stream as a created stream
 *        -# with stream as hipStreamPerThread
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphLaunch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphLaunch_Positive) {
  SECTION("stream as a created stream") {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HipGraphLaunch_Positive_Simple(stream);
    HIP_CHECK(hipStreamDestroy(stream));
  }

  SECTION("with stream as hipStreamPerThread") {
    HipGraphLaunch_Positive_Simple(hipStreamPerThread);
  }
}

/**
 * Test Description
 * ------------------------
 *    - Negative parameter test for hipGraphLaunch
 *        -# graphExec is nullptr and stream is a created stream
 *        -# graphExec is nullptr and stream is hipStreamPerThread
 *        -# graphExec is an empty object
 *        -# graphExec is destroyed before calling hipGraphLaunch
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphLaunch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphLaunch_Negative_Parameters) {
  SECTION("graphExec is nullptr and stream is a created stream") {
    hipStream_t stream;
    hipError_t ret;
    HIP_CHECK(hipStreamCreate(&stream));
    ret = hipGraphLaunch(nullptr, stream);
    HIP_CHECK(hipStreamDestroy(stream));
    REQUIRE(ret == hipErrorInvalidValue);
  }

  SECTION("graphExec is nullptr and stream is hipStreamPerThread") {
    HIP_CHECK_ERROR(hipGraphLaunch(nullptr, hipStreamPerThread), hipErrorInvalidValue);
  }

  SECTION("graphExec is an empty object") {
    hipGraphExec_t graph_exec{};
    HIP_CHECK_ERROR(hipGraphLaunch(graph_exec, hipStreamPerThread), hipErrorInvalidValue);
  }

  SECTION("graphExec is destroyed") {
    int number = 5;
    hipGraphExec_t graph_exec;
    CreateTestExecutableGraph(&graph_exec, &number);
    HIP_CHECK(hipGraphLaunch(graph_exec, hipStreamPerThread));
    HIP_CHECK(hipStreamSynchronize(hipStreamPerThread));
    REQUIRE(number == 1);
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK_ERROR(hipGraphLaunch(graph_exec, hipStreamPerThread), hipErrorInvalidValue);
  }
}

/**
 * Test Description
 * ------------------------
 *    - The device heap is initialized once per device, but every graph with a kernel that uses
 *      it must request that initialization. Graph A, which is instantiated but never launched,
 *      must not stop graph B from doing so.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphLaunch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 *    - Run in a fresh process: an earlier use of the device heap hides the failure.
 */
HIP_TEST_CASE(Unit_hipGraphLaunch_Positive_HiddenHeap_UnlaunchedFirstGraph) {
  int* out;
  HIP_CHECK(hipMalloc(&out, sizeof(int)));
  void* args[] = {&out};

  hipGraph_t graph_a = CreateKernelGraph(reinterpret_cast<void*>(HiddenHeapKernel), args);
  hipGraph_t graph_b = CreateKernelGraph(reinterpret_cast<void*>(HiddenHeapKernel), args);
  hipGraphExec_t exec_a, exec_b;
  HIP_CHECK(hipGraphInstantiate(&exec_a, graph_a, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphInstantiate(&exec_b, graph_b, nullptr, nullptr, 0));

  LaunchAndVerifyHiddenHeap(exec_b, out);

  HIP_CHECK(hipGraphExecDestroy(exec_a));
  HIP_CHECK(hipGraphExecDestroy(exec_b));
  HIP_CHECK(hipGraphDestroy(graph_a));
  HIP_CHECK(hipGraphDestroy(graph_b));
  HIP_CHECK(hipFree(out));
}

/**
 * Test Description
 * ------------------------
 *    - A kernel with a hidden heap that is only in a child graph must be initialized when the
 *      parent graph is launched.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphLaunch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 *    - Run in a fresh process: an earlier use of the device heap hides the failure.
 */
HIP_TEST_CASE(Unit_hipGraphLaunch_Positive_HiddenHeap_ChildGraph) {
  int* out;
  HIP_CHECK(hipMalloc(&out, sizeof(int)));
  void* args[] = {&out};

  hipGraph_t child = CreateKernelGraph(reinterpret_cast<void*>(HiddenHeapKernel), args);
  hipGraph_t parent;
  hipGraphNode_t child_node;
  hipGraphExec_t exec;
  HIP_CHECK(hipGraphCreate(&parent, 0));
  HIP_CHECK(hipGraphAddChildGraphNode(&child_node, parent, nullptr, 0, child));
  HIP_CHECK(hipGraphInstantiate(&exec, parent, nullptr, nullptr, 0));

  LaunchAndVerifyHiddenHeap(exec, out);

  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(parent));
  HIP_CHECK(hipGraphDestroy(child));
  HIP_CHECK(hipFree(out));
}

/**
 * Test Description
 * ------------------------
 *    - Launching a graph must initialize the device heap when only the second kernel
 *      in a captured batch requires it.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphLaunch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 *    - Run in a fresh process: an earlier use of the device heap hides the failure.
 *    - Use an optimized build to detect the regression. At -O0 the compiler may emit
 *      a hidden heap argument even for NoHeapKernel.
 */
HIP_TEST_CASE(Unit_hipGraphLaunch_Positive_HiddenHeap_SameBatch) {
  int* out;
  HIP_CHECK(hipMalloc(&out, sizeof(int)));
  void* args[] = {&out};
  hipGraphNode_t first, second;
  hipGraph_t graph = CreateKernelGraph(reinterpret_cast<void*>(NoHeapKernel), args, &first);
  auto params = HiddenHeapNodeParams(reinterpret_cast<void*>(HiddenHeapKernel), args);
  HIP_CHECK(hipGraphAddKernelNode(&second, graph, &first, 1, &params));

  hipGraphExec_t exec;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  LaunchAndVerifyHiddenHeap(exec, out);

  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(out));
}

static hipGraphNode_t GetOnlyChildNode(hipGraphNode_t graph_node) {
  hipGraph_t embedded;
  HIP_CHECK(hipGraphChildGraphNodeGetGraph(graph_node, &embedded));
  hipGraphNode_t node;
  size_t count = 1;
  HIP_CHECK(hipGraphGetNodes(embedded, &node, &count));
  REQUIRE(count == 1);
  return node;
}

static void RunNestedHiddenHeapGraph(bool update_kernel) {
  int* out;
  HIP_CHECK(hipMalloc(&out, sizeof(int)));
  void* args[] = {&out};
  void* func = reinterpret_cast<void*>(update_kernel ? NoHeapKernel : HiddenHeapKernel);
  hipGraph_t grandchild = CreateKernelGraph(func, args);
  hipGraph_t child, root;
  hipGraphNode_t grandchild_node, child_node;
  HIP_CHECK(hipGraphCreate(&child, 0));
  HIP_CHECK(hipGraphAddChildGraphNode(&grandchild_node, child, nullptr, 0, grandchild));
  HIP_CHECK(hipGraphCreate(&root, 0));
  HIP_CHECK(hipGraphAddChildGraphNode(&child_node, root, nullptr, 0, child));
  hipGraphExec_t exec;
  HIP_CHECK(hipGraphInstantiate(&exec, root, nullptr, nullptr, 0));

  if (update_kernel) {
    // Adding a child clones its graph. Update the kernel embedded in the root's copy.
    hipGraphNode_t kernel = GetOnlyChildNode(GetOnlyChildNode(child_node));
    auto params = HiddenHeapNodeParams(reinterpret_cast<void*>(HiddenHeapKernel), args);
    HIP_CHECK(hipGraphExecKernelNodeSetParams(exec, kernel, &params));
  }
  LaunchAndVerifyHiddenHeap(exec, out);

  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(root));
  HIP_CHECK(hipGraphDestroy(child));
  HIP_CHECK(hipGraphDestroy(grandchild));
  HIP_CHECK(hipFree(out));
}

// Run each case in a fresh process so an initialized device heap cannot mask a failure.
HIP_TEST_CASE(Unit_hipGraphLaunch_Positive_HiddenHeap_NestedChildGraph) {
  RunNestedHiddenHeapGraph(/*update_kernel=*/false);
}

HIP_TEST_CASE(Unit_hipGraphLaunch_Positive_HiddenHeap_NestedChildGraphUpdate) {
  RunNestedHiddenHeapGraph(/*update_kernel=*/true);
}

/**
 * End doxygen group GraphTest.
 * @}
 */

static __global__ void incrementForCaptureLaunch(int* out) { *out += 1; }

/**
 * Test Description
 * ------------------------
 *    - ROCM-36553: hipGraphLaunch on a capturing stream is rejected and invalidates the capture.
 */
HIP_TEST_CASE(Unit_hipGraphLaunch_Negative_CapturingStream) {
  const auto mode = GENERATE(hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal,
                             hipStreamCaptureModeRelaxed);
  int* data = nullptr;
  HIP_CHECK(hipMalloc(&data, sizeof(int)));
  HIP_CHECK(hipMemset(data, 0, sizeof(int)));
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  incrementForCaptureLaunch<<<1, 1, 0, stream>>>(data);
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  hipGraph_t outer = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, mode));
  HIP_CHECK_ERROR(hipGraphLaunch(exec, stream), hipErrorStreamCaptureUnsupported);
  HIP_CHECK_ERROR(hipGraphLaunch(exec, stream), hipErrorStreamCaptureInvalidated);
  HIP_CHECK_ERROR(hipStreamEndCapture(stream, &outer), hipErrorStreamCaptureInvalidated);
  (void)hipGetLastError();
  int result = -1;
  HIP_CHECK(hipMemcpy(&result, data, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(result == 0);

  // The stream is usable again once the invalidated capture has ended.
  HIP_CHECK(hipGraphLaunch(exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipMemcpy(&result, data, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(result == 1);

  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(data));
}
