/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

/**
 * @addtogroup hipGraphExtMemcpyBatchNode hipGraphExtMemcpyBatchNode
 * @{
 * @ingroup GraphTest
 * Extended batch memcpy graph nodes (#hipGraphNodeTypeExtMemcpyBatch):
 * - hipGraphAddNode, hipGraphNodeGetParams, hipGraphNodeSetParams, hipGraphExecNodeSetParams
 *   and hipGraphExecUpdate with hipExtMemcpyBatchNodeParams
 * - recording of hipExtMemcpyBatchAsync during stream capture
 */

static __global__ void EmptyKernel() { return; }

namespace {

constexpr size_t kNumCopies = 4;
constexpr size_t kElems = 1024;
constexpr size_t kBytes = kElems * sizeof(int);

// A batch of device destinations fed from distinct host sources, held together so a test can
// build node parameters and check the results without repeating the bookkeeping.
class BatchBuffers {
 public:
  explicit BatchBuffers(int seed) : seed_(seed), host_(kNumCopies) {
    for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
      host_[copy_idx].resize(kElems);
      std::iota(host_[copy_idx].begin(), host_[copy_idx].end(), seed + copy_idx * kElems);

      void* device = nullptr;
      HIP_CHECK(hipMalloc(&device, kBytes));
      HIP_CHECK(hipMemset(device, 0, kBytes));
      dsts_.push_back(device);
      srcs_.push_back(host_[copy_idx].data());
      sizes_.push_back(kBytes);
    }
  }

  ~BatchBuffers() {
    for (void* device : dsts_) {
      static_cast<void>(hipFree(device));
    }
  }

  BatchBuffers(const BatchBuffers&) = delete;
  BatchBuffers& operator=(const BatchBuffers&) = delete;

  hipExtMemcpyBatchNodeParams Params() {
    hipExtMemcpyBatchNodeParams params{};
    params.dsts = dsts_.data();
    params.srcs = srcs_.data();
    params.sizes = sizes_.data();
    params.count = kNumCopies;
    return params;
  }

  void ClearDevice() {
    for (void* device : dsts_) {
      HIP_CHECK(hipMemset(device, 0, kBytes));
    }
  }

  void VerifyCopied() const {
    std::vector<int> readback(kElems);
    for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
      HIP_CHECK(hipMemcpy(readback.data(), dsts_[copy_idx], kBytes, hipMemcpyDeviceToHost));
      INFO("copy index " << copy_idx << " of batch seeded with " << seed_);
      REQUIRE(readback == host_[copy_idx]);
    }
  }

  void VerifyUntouched() const {
    std::vector<int> readback(kElems);
    for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
      HIP_CHECK(hipMemcpy(readback.data(), dsts_[copy_idx], kBytes, hipMemcpyDeviceToHost));
      INFO("copy index " << copy_idx << " of batch seeded with " << seed_);
      REQUIRE(readback == std::vector<int>(kElems, 0));
    }
  }

  void** dsts() { return dsts_.data(); }
  void** srcs() { return srcs_.data(); }
  size_t* sizes() { return sizes_.data(); }

 private:
  int seed_;
  std::vector<std::vector<int>> host_;
  std::vector<void*> dsts_;
  std::vector<void*> srcs_;
  std::vector<size_t> sizes_;
};

// The node is reached through the generic node APIs. These wrap them with the argument order the
// tests use; a null batch is passed on as a null hipGraphNodeParams.
hipGraphNodeParams ExtBatchNodeParams(const hipExtMemcpyBatchNodeParams& batch) {
  hipGraphNodeParams params{};
  params.type = hipGraphNodeTypeExtMemcpyBatch;
  params.extMemcpyBatch = batch;
  return params;
}

hipError_t AddExtBatchNode(hipGraphNode_t* node, hipGraph_t graph,
                           const hipGraphNode_t* dependencies, size_t num_dependencies,
                           const hipExtMemcpyBatchNodeParams* batch) {
  if (batch == nullptr) {
    return hipGraphAddNode(node, graph, dependencies, num_dependencies, nullptr);
  }
  hipGraphNodeParams params = ExtBatchNodeParams(*batch);
  return hipGraphAddNode(node, graph, dependencies, num_dependencies, &params);
}

hipError_t GetExtBatchParams(hipGraphNode_t node, hipExtMemcpyBatchNodeParams* batch) {
  if (batch == nullptr) {
    return hipGraphNodeGetParams(node, nullptr);
  }
  hipGraphNodeParams params{};
  hipError_t status = hipGraphNodeGetParams(node, &params);
  if (status == hipSuccess) {
    REQUIRE(params.type == hipGraphNodeTypeExtMemcpyBatch);
    *batch = params.extMemcpyBatch;
  }
  return status;
}

hipError_t SetExtBatchParams(hipGraphNode_t node, const hipExtMemcpyBatchNodeParams* batch) {
  if (batch == nullptr) {
    return hipGraphNodeSetParams(node, nullptr);
  }
  hipGraphNodeParams params = ExtBatchNodeParams(*batch);
  return hipGraphNodeSetParams(node, &params);
}

hipError_t ExecSetExtBatchParams(hipGraphExec_t graph_exec, hipGraphNode_t node,
                                 const hipExtMemcpyBatchNodeParams* batch) {
  hipGraphNodeParams params = ExtBatchNodeParams(*batch);
  return hipGraphExecNodeSetParams(graph_exec, node, &params);
}

size_t GetNodeCount(hipGraph_t graph) {
  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  return num_nodes;
}

hipGraphNode_t GetOnlyNode(hipGraph_t graph) {
  size_t num_nodes = 1;
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphGetNodes(graph, &node, &num_nodes));
  return node;
}

hipGraphNode_t FindBatchNode(hipGraph_t graph) {
  size_t num_nodes = GetNodeCount(graph);
  std::vector<hipGraphNode_t> nodes(num_nodes);
  HIP_CHECK(hipGraphGetNodes(graph, nodes.data(), &num_nodes));
  for (hipGraphNode_t candidate : nodes) {
    hipGraphNodeType node_type;
    HIP_CHECK(hipGraphNodeGetType(candidate, &node_type));
    if (node_type == hipGraphNodeTypeExtMemcpyBatch) return candidate;
  }
  return nullptr;
}

hipKernelNodeParams EmptyKernelNodeParams() {
  hipKernelNodeParams params{};
  params.func = reinterpret_cast<void*>(EmptyKernel);
  params.gridDim = dim3(1, 1, 1);
  params.blockDim = dim3(1, 1, 1);
  params.sharedMemBytes = 0;
  params.kernelParams = nullptr;
  params.extra = nullptr;
  return params;
}

// The supported ways of getting a batch into a graph. All must produce an equivalent node, so
// tests that care about node behaviour rather than construction run against each.
enum class BuildMethod { kExplicitNode, kCaptureExtMemcpyBatchAsync };

const char* ToString(BuildMethod method) {
  switch (method) {
    case BuildMethod::kExplicitNode:
      return "hipGraphAddNode";
    case BuildMethod::kCaptureExtMemcpyBatchAsync:
      return "stream capture of hipExtMemcpyBatchAsync";
  }
  return "unknown";
}

// Issues the batch on a capturing stream through the API the build method names.
void RecordBatchOnStream(const hipExtMemcpyBatchNodeParams& params, hipStream_t stream) {
  HIP_CHECK(hipExtMemcpyBatchAsync(params.dsts, params.srcs, params.sizes, params.sizesDst,
                                   params.waits, params.signals, params.count, params.attrs,
                                   params.attrsIdxs, params.numAttrs, stream));
}

// Builds a single-node graph holding the given batch, either by adding the node directly or by
// capturing an equivalent batch memcpy call. Returns the graph and its lone node.
void BuildBatchGraph(BuildMethod method, const hipExtMemcpyBatchNodeParams& params,
                     hipGraph_t* graph, hipGraphNode_t* node) {
  if (method == BuildMethod::kExplicitNode) {
    HIP_CHECK(hipGraphCreate(graph, 0));
    HIP_CHECK(AddExtBatchNode(node, *graph, nullptr, 0, &params));
  } else {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    RecordBatchOnStream(params, stream);
    HIP_CHECK(hipStreamEndCapture(stream, graph));
    HIP_CHECK(hipStreamDestroy(stream));
    *node = GetOnlyNode(*graph);
  }

  REQUIRE(GetNodeCount(*graph) == 1);
  hipGraphNodeType node_type;
  HIP_CHECK(hipGraphNodeGetType(*node, &node_type));
  REQUIRE(node_type == hipGraphNodeTypeExtMemcpyBatch);
}

}  // anonymous namespace

/**
 * Test Description
 * ------------------------
 * - Adds a batch of copies as a single node, verifies the node type, and checks that launching
 *   the instantiated graph performs every copy in the batch.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_Basic) {
  // The whole batch must collapse into one node rather than one node per copy, whichever way the
  // graph is built.
  const auto method = GENERATE(BuildMethod::kExplicitNode, BuildMethod::kCaptureExtMemcpyBatchAsync);
  INFO("graph built with " << ToString(method));

  BatchBuffers buffers(/*seed=*/1);
  std::vector<void*> dsts(buffers.dsts(), buffers.dsts() + kNumCopies);
  std::vector<void*> srcs(buffers.srcs(), buffers.srcs() + kNumCopies);
  std::vector<size_t> sizes(buffers.sizes(), buffers.sizes() + kNumCopies);
  hipExtMemcpyBatchNodeParams params = buffers.Params();
  params.dsts = dsts.data();
  params.srcs = srcs.data();
  params.sizes = sizes.data();

  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  BuildBatchGraph(method, params, &graph, &node);

  // The node must own a copy of the parameter arrays, so the launches below have to work after
  // the caller's arrays are overwritten.
  std::fill(dsts.begin(), dsts.end(), nullptr);
  std::fill(srcs.begin(), srcs.end(), nullptr);
  std::fill(sizes.begin(), sizes.end(), 0);

  // Capture must defer the work rather than perform it.
  buffers.VerifyUntouched();

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  buffers.VerifyCopied();

  buffers.ClearDevice();
  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  buffers.VerifyCopied();

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Verifies the negative cases of hipGraphAddNode with extended batch memcpy node parameters.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Negative_Parameters) {
  BatchBuffers buffers(/*seed=*/2);
  hipExtMemcpyBatchNodeParams params = buffers.Params();

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;

  SECTION("Node as null pointer") {
    HIP_CHECK_ERROR(AddExtBatchNode(nullptr, graph, nullptr, 0, &params),
                    hipErrorInvalidValue);
  }

  SECTION("Graph as null pointer") {
    HIP_CHECK_ERROR(AddExtBatchNode(&node, nullptr, nullptr, 0, &params),
                    hipErrorInvalidValue);
  }

  SECTION("Node params as null pointer") {
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, nullptr),
                    hipErrorInvalidValue);
  }

  SECTION("Dependencies as null pointer with non-zero count") {
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 1, &params),
                    hipErrorInvalidValue);
  }

  SECTION("Copy count is zero") {
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.count = 0;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Destination array as null pointer") {
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.dsts = nullptr;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Source array as null pointer") {
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.srcs = nullptr;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Size array as null pointer") {
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.sizes = nullptr;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("A single destination entry is null") {
    std::vector<void*> dsts(buffers.dsts(), buffers.dsts() + kNumCopies);
    dsts[kNumCopies - 1] = nullptr;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.dsts = dsts.data();
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("A single copy size is zero") {
    std::vector<size_t> sizes(buffers.sizes(), buffers.sizes() + kNumCopies);
    sizes[1] = 0;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.sizes = sizes.data();
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Attributes array as null pointer with non-zero count") {
    size_t attrs_idx = 0;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.attrs = nullptr;
    invalid.attrsIdxs = &attrs_idx;
    invalid.numAttrs = 1;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("First attribute index does not start at zero") {
    hipExtMemcpyAttributes attrs{};
    attrs.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    size_t attrs_idx = 1;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.attrs = &attrs;
    invalid.attrsIdxs = &attrs_idx;
    invalid.numAttrs = 1;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("More attributes than copies") {
    std::vector<hipExtMemcpyAttributes> attrs(kNumCopies + 1);
    std::vector<size_t> attrs_idxs(kNumCopies + 1);
    std::iota(attrs_idxs.begin(), attrs_idxs.end(), 0);
    for (auto& attr : attrs) attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.attrs = attrs.data();
    invalid.attrsIdxs = attrs_idxs.data();
    invalid.numAttrs = attrs.size();
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Reserved attribute field is non-zero") {
    hipExtMemcpyAttributes attrs{};
    attrs.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    attrs.reserved[0] = 1;
    size_t attrs_idx = 0;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.attrs = &attrs;
    invalid.attrsIdxs = &attrs_idx;
    invalid.numAttrs = 1;
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Destination sizes on entries that are not swaps") {
    std::vector<size_t> sizes_dst(kNumCopies, kBytes);
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.sizesDst = sizes_dst.data();
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Wait with a comparison but no address") {
    std::vector<hipExtMemcpyWait> waits(kNumCopies);
    waits[0].compareOp = hipExtMemcpyWaitEq;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.waits = waits.data();
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  SECTION("Signal with an unknown operation") {
    std::vector<hipExtMemcpySignal> signals(kNumCopies);
    signals[0].addr = params.dsts[0];
    signals[0].signalOp = hipExtMemcpySignalSub + 1;
    hipExtMemcpyBatchNodeParams invalid = params;
    invalid.signals = signals.data();
    HIP_CHECK_ERROR(AddExtBatchNode(&node, graph, nullptr, 0, &invalid),
                    hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Verifies that hipGraphNodeGetParams returns the batch the node was created with, and that
 *   hipGraphNodeSetParams retargets the node before instantiation.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_GetSetParams) {
  BatchBuffers original(/*seed=*/3);
  BatchBuffers replacement(/*seed=*/4);
  hipExtMemcpyBatchNodeParams params = original.Params();

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddExtBatchNode(&node, graph, nullptr, 0, &params));

  hipExtMemcpyBatchNodeParams readback{};
  HIP_CHECK(GetExtBatchParams(node, &readback));
  REQUIRE(readback.count == kNumCopies);
  REQUIRE(readback.sizesDst == nullptr);
  REQUIRE(readback.waits == nullptr);
  REQUIRE(readback.signals == nullptr);
  for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
    INFO("copy index " << copy_idx);
    REQUIRE(readback.dsts[copy_idx] == original.dsts()[copy_idx]);
    REQUIRE(readback.srcs[copy_idx] == original.srcs()[copy_idx]);
    REQUIRE(readback.sizes[copy_idx] == original.sizes()[copy_idx]);
  }

  hipExtMemcpyBatchNodeParams updated = replacement.Params();
  HIP_CHECK(SetExtBatchParams(node, &updated));
  HIP_CHECK(GetExtBatchParams(node, &readback));
  REQUIRE(readback.dsts[0] == replacement.dsts()[0]);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  replacement.VerifyCopied();
  original.VerifyUntouched();

  SECTION("Get params on a null node") {
    HIP_CHECK_ERROR(GetExtBatchParams(nullptr, &readback), hipErrorInvalidValue);
  }

  SECTION("Get params into a null pointer") {
    HIP_CHECK_ERROR(GetExtBatchParams(node, nullptr), hipErrorInvalidValue);
  }

  SECTION("Set params from a null pointer") {
    HIP_CHECK_ERROR(SetExtBatchParams(node, nullptr), hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Verifies that hipGraphExecNodeSetParams retargets an instantiated graph, and
 *   that changing the number of copies is rejected because the batch size is fixed at
 *   instantiation.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_ExecNodeSetParams) {
  BatchBuffers original(/*seed=*/5);
  BatchBuffers replacement(/*seed=*/6);
  hipExtMemcpyBatchNodeParams params = original.Params();

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddExtBatchNode(&node, graph, nullptr, 0, &params));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  hipExtMemcpyBatchNodeParams updated = replacement.Params();
  HIP_CHECK(ExecSetExtBatchParams(graph_exec, node, &updated));
  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  replacement.VerifyCopied();
  original.VerifyUntouched();

  SECTION("Changing the copy count is rejected") {
    hipExtMemcpyBatchNodeParams resized = replacement.Params();
    resized.count = kNumCopies - 1;
    HIP_CHECK_ERROR(ExecSetExtBatchParams(graph_exec, node, &resized),
                    hipErrorInvalidValue);
  }

  SECTION("Null exec graph is rejected") {
    HIP_CHECK_ERROR(ExecSetExtBatchParams(nullptr, node, &updated),
                    hipErrorInvalidValue);
  }

  SECTION("Null node is rejected") {
    HIP_CHECK_ERROR(ExecSetExtBatchParams(graph_exec, nullptr, &updated),
                    hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Verifies that hipGraphExecUpdate propagates a retargeted batch node into an already
 *   instantiated graph, and reports a parameter change when the batch size differs.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_ExecUpdate) {
  BatchBuffers original(/*seed=*/7);
  BatchBuffers replacement(/*seed=*/8);
  hipExtMemcpyBatchNodeParams params = original.Params();

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddExtBatchNode(&node, graph, nullptr, 0, &params));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  // Retargeting the graph node alone must not disturb the already instantiated exec.
  hipExtMemcpyBatchNodeParams updated = replacement.Params();
  HIP_CHECK(SetExtBatchParams(node, &updated));
  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  original.VerifyCopied();
  replacement.VerifyUntouched();

  original.ClearDevice();
  hipGraphNode_t error_node = nullptr;
  hipGraphExecUpdateResult update_result = hipGraphExecUpdateSuccess;
  HIP_CHECK(hipGraphExecUpdate(graph_exec, graph, &error_node, &update_result));
  REQUIRE(update_result == hipGraphExecUpdateSuccess);

  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  replacement.VerifyCopied();
  original.VerifyUntouched();

  SECTION("A resized batch is reported as a parameter change") {
    hipExtMemcpyBatchNodeParams resized = replacement.Params();
    resized.count = kNumCopies - 1;
    HIP_CHECK(SetExtBatchParams(node, &resized));
    HIP_CHECK_ERROR(hipGraphExecUpdate(graph_exec, graph, &error_node, &update_result),
                    hipErrorGraphExecUpdateFailure);
    REQUIRE(update_result == hipGraphExecUpdateErrorParametersChanged);
    REQUIRE(error_node == node);
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Places an empty kernel before and after the batch so the node has to link into a dependency
 *   chain rather than stand alone, and checks the chain is identical whether it is built with
 *   hipGraphAddNode or recorded with hipStreamBeginCapture/hipStreamEndCapture.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_KernelDependencies) {
  const auto method = GENERATE(BuildMethod::kExplicitNode, BuildMethod::kCaptureExtMemcpyBatchAsync);
  INFO("graph built with " << ToString(method));

  BatchBuffers buffers(/*seed=*/9);
  BatchBuffers replacement(/*seed=*/10);
  hipExtMemcpyBatchNodeParams params = buffers.Params();

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  hipGraph_t graph = nullptr;

  if (method != BuildMethod::kExplicitNode) {
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    EmptyKernel<<<1, 1, 0, stream>>>();
    RecordBatchOnStream(params, stream);
    EmptyKernel<<<1, 1, 0, stream>>>();
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
  } else {
    HIP_CHECK(hipGraphCreate(&graph, 0));
    hipKernelNodeParams kernel_params = EmptyKernelNodeParams();
    hipGraphNode_t before = nullptr;
    hipGraphNode_t batch = nullptr;
    hipGraphNode_t after = nullptr;
    HIP_CHECK(hipGraphAddKernelNode(&before, graph, nullptr, 0, &kernel_params));
    HIP_CHECK(AddExtBatchNode(&batch, graph, &before, 1, &params));
    HIP_CHECK(hipGraphAddKernelNode(&after, graph, &batch, 1, &kernel_params));
  }

  // Empty kernel, batch, empty kernel: the batch is still a single node no matter how many
  // copies it carries.
  REQUIRE(GetNodeCount(graph) == 3);
  hipGraphNode_t batch_node = FindBatchNode(graph);
  REQUIRE(batch_node != nullptr);

  size_t num_dependencies = 0;
  HIP_CHECK(hipGraphNodeGetDependencies(batch_node, nullptr, &num_dependencies));
  REQUIRE(num_dependencies == 1);
  size_t num_dependents = 0;
  HIP_CHECK(hipGraphNodeGetDependentNodes(batch_node, nullptr, &num_dependents));
  REQUIRE(num_dependents == 1);

  // Building the graph must defer the work rather than perform it.
  buffers.VerifyUntouched();

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  buffers.VerifyCopied();

  // A node sitting between two kernels must still be updatable.
  hipExtMemcpyBatchNodeParams updated = replacement.Params();
  HIP_CHECK(ExecSetExtBatchParams(graph_exec, batch_node, &updated));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  replacement.VerifyCopied();

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - Broadcasts one source buffer to a destination on every reachable peer GPU plus one local
 *   device-to-device destination, all within a single batch node, and confirms the source can
 *   then be swapped through hipGraphExecUpdate.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 *    - Multi-device
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_BroadcastPeerToPeer) {
  const auto method = GENERATE(BuildMethod::kExplicitNode, BuildMethod::kCaptureExtMemcpyBatchAsync);
  INFO("graph built with " << ToString(method));

  int num_gpus = 0;
  HIP_CHECK(hipGetDeviceCount(&num_gpus));
  if (num_gpus < 2) HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);

  HIP_CHECK(hipSetDevice(0));
  std::vector<int> pattern(kElems);
  std::iota(pattern.begin(), pattern.end(), 0x1000);
  std::vector<int> second_pattern(kElems);
  std::iota(second_pattern.begin(), second_pattern.end(), 0x2000);

  int* src = nullptr;
  int* second_src = nullptr;
  int* local_dst = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&src), kBytes));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&second_src), kBytes));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&local_dst), kBytes));
  HIP_CHECK(hipMemcpy(src, pattern.data(), kBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(second_src, second_pattern.data(), kBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(local_dst, 0, kBytes));

  // One destination per peer that device 0 can reach directly.
  std::vector<int> peer_devices;
  std::vector<int*> peer_dsts;
  for (int peer = 1; peer < num_gpus; ++peer) {
    int can_access = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&can_access, 0, peer));
    if (!can_access) continue;

    HIP_CHECK(hipSetDevice(peer));
    int* peer_dst = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&peer_dst), kBytes));
    HIP_CHECK(hipMemset(peer_dst, 0, kBytes));
    // hipMemset is asynchronous and nothing orders this device against the graph launched on
    // device 0, so finish it here before device 0 writes the same buffer.
    HIP_CHECK(hipStreamSynchronize(nullptr));
    peer_devices.push_back(peer);
    peer_dsts.push_back(peer_dst);
  }
  HIP_CHECK(hipSetDevice(0));
  if (peer_devices.empty()) {
    HIP_CHECK(hipFree(src));
    HIP_CHECK(hipFree(second_src));
    HIP_CHECK(hipFree(local_dst));
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
    return;
  }
  for (int peer : peer_devices) {
    hipError_t status = hipDeviceEnablePeerAccess(peer, 0);
    if (status != hipErrorPeerAccessAlreadyEnabled) {
      HIP_CHECK(status);
    }
  }

  // Same source for every entry: one local device-to-device copy plus one peer copy each.
  std::vector<void*> dsts{local_dst};
  std::vector<size_t> sizes(1 + peer_dsts.size(), kBytes);
  for (int* peer_dst : peer_dsts) {
    dsts.push_back(peer_dst);
  }
  std::vector<void*> srcs(dsts.size(), src);
  std::vector<void*> second_srcs(dsts.size(), second_src);

  hipExtMemcpyBatchNodeParams params{};
  params.dsts = dsts.data();
  params.srcs = srcs.data();
  params.sizes = sizes.data();
  params.count = dsts.size();

  // A broadcast of any width stays a single node, however the graph was built.
  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  BuildBatchGraph(method, params, &graph, &node);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));

  auto verify_destination = [](int device, int* ptr, const std::vector<int>& expected) {
    HIP_CHECK(hipSetDevice(device));
    std::vector<int> readback(kElems);
    HIP_CHECK(hipMemcpy(readback.data(), ptr, kBytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipSetDevice(0));
    INFO("destination on device " << device);
    REQUIRE(readback == expected);
  };

  verify_destination(0, local_dst, pattern);
  for (size_t peer_idx = 0; peer_idx < peer_dsts.size(); ++peer_idx) {
    verify_destination(peer_devices[peer_idx], peer_dsts[peer_idx], pattern);
  }

  // Retarget the broadcast at a different source and push it through hipGraphExecUpdate.
  hipExtMemcpyBatchNodeParams updated = params;
  updated.srcs = second_srcs.data();
  HIP_CHECK(SetExtBatchParams(node, &updated));
  hipGraphNode_t error_node = nullptr;
  hipGraphExecUpdateResult update_result = hipGraphExecUpdateSuccess;
  HIP_CHECK(hipGraphExecUpdate(graph_exec, graph, &error_node, &update_result));
  REQUIRE(update_result == hipGraphExecUpdateSuccess);

  HIP_CHECK(hipGraphLaunch(graph_exec, 0));
  HIP_CHECK(hipStreamSynchronize(0));
  verify_destination(0, local_dst, second_pattern);
  for (size_t peer_idx = 0; peer_idx < peer_dsts.size(); ++peer_idx) {
    verify_destination(peer_devices[peer_idx], peer_dsts[peer_idx], second_pattern);
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(src));
  HIP_CHECK(hipFree(second_src));
  HIP_CHECK(hipFree(local_dst));
  for (size_t peer_idx = 0; peer_idx < peer_dsts.size(); ++peer_idx) {
    HIP_CHECK(hipSetDevice(peer_devices[peer_idx]));
    HIP_CHECK(hipFree(peer_dsts[peer_idx]));
  }
  HIP_CHECK(hipSetDevice(0));
}

/**
 * Test Description
 * ------------------------
 * - Records an asymmetric swap (sizes[0] > sizesDst[0]) as a batch node and checks the launched
 *   graph swaps the first sizesDst[0] bytes and copies the rest of the source over the
 *   destination, the same result hipExtMemcpyBatchAsync gives on a stream.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_AsymmetricSwap) {
  const auto method =
      GENERATE(BuildMethod::kExplicitNode, BuildMethod::kCaptureExtMemcpyBatchAsync);
  INFO("graph built with " << ToString(method));

  constexpr size_t kSrcBytes = 8192;
  constexpr size_t kDstBytes = 4096;
  constexpr int kSrcValue = 42;
  constexpr int kDstValue = 99;
  constexpr size_t kTotalElems = kSrcBytes / sizeof(int);
  constexpr size_t kSwappedElems = kDstBytes / sizeof(int);

  void* src = nullptr;
  void* dst = nullptr;
  HIP_CHECK(hipMalloc(&src, kSrcBytes));
  HIP_CHECK(hipMalloc(&dst, kSrcBytes));

  void* dsts[] = {dst};
  void* srcs[] = {src};
  size_t sizes[] = {kSrcBytes};
  size_t sizes_dst[] = {kDstBytes};
  size_t attrs_idxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpSwap;

  // Swap support is a device property, so probe it on a stream before building any graph.
  hipError_t probe_status = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizes_dst, nullptr, nullptr,
                                                   1, &attr, attrs_idxs, 1, nullptr);
  if (probe_status == hipErrorNotSupported) {
    HIP_CHECK(hipFree(src));
    HIP_CHECK(hipFree(dst));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
    return;
  }
  HIP_CHECK(probe_status);
  HIP_CHECK(hipStreamSynchronize(nullptr));

  const std::vector<int> src_fill(kTotalElems, kSrcValue);
  const std::vector<int> dst_fill(kTotalElems, kDstValue);
  HIP_CHECK(hipMemcpy(src, src_fill.data(), kSrcBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dst, dst_fill.data(), kSrcBytes, hipMemcpyHostToDevice));

  hipExtMemcpyBatchNodeParams params{};
  params.dsts = dsts;
  params.srcs = srcs;
  params.sizes = sizes;
  params.sizesDst = sizes_dst;
  params.count = 1;
  params.attrs = &attr;
  params.attrsIdxs = attrs_idxs;
  params.numAttrs = 1;

  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  BuildBatchGraph(method, params, &graph, &node);

  hipExtMemcpyBatchNodeParams readback{};
  HIP_CHECK(GetExtBatchParams(node, &readback));
  REQUIRE(readback.sizesDst != nullptr);
  REQUIRE(readback.sizesDst[0] == kDstBytes);
  REQUIRE(readback.attrs[0].flags == hipMemcpyFlagExtOpSwap);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));

  std::vector<int> src_result(kTotalElems);
  std::vector<int> dst_result(kTotalElems);
  HIP_CHECK(hipMemcpy(src_result.data(), src, kSrcBytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(dst_result.data(), dst, kSrcBytes, hipMemcpyDeviceToHost));

  // The swapped head takes the other side's values; the source tail is copied, not swapped.
  const std::vector<int> expected_src_head(kSwappedElems, kDstValue);
  const std::vector<int> expected_src_tail(kTotalElems - kSwappedElems, kSrcValue);
  REQUIRE(std::equal(expected_src_head.begin(), expected_src_head.end(), src_result.begin()));
  REQUIRE(std::equal(expected_src_tail.begin(), expected_src_tail.end(),
                     src_result.begin() + kSwappedElems));
  REQUIRE(dst_result == std::vector<int>(kTotalElems, kSrcValue));

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(src));
  HIP_CHECK(hipFree(dst));
}

/**
 * Test Description
 * ------------------------
 * - Records a two-entry batch where entry 0 signals a counter after its copy and entry 1 waits
 *   on that counter before copying entry 0's destination onward. Checks the node keeps the waits
 *   and signals, that each launch delivers the data through both hops, and that the signal is
 *   applied once per launch.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_WaitSignal) {
  const auto method =
      GENERATE(BuildMethod::kExplicitNode, BuildMethod::kCaptureExtMemcpyBatchAsync);
  INFO("graph built with " << ToString(method));

  constexpr int kNumLaunches = 2;
  void* src = nullptr;
  void* staging = nullptr;
  void* dst = nullptr;
  uint64_t* counter = nullptr;
  HIP_CHECK(hipMalloc(&src, kBytes));
  HIP_CHECK(hipMalloc(&staging, kBytes));
  HIP_CHECK(hipMalloc(&dst, kBytes));
  HIP_CHECK(hipMalloc(&counter, sizeof(uint64_t)));
  std::vector<int> pattern(kElems);
  std::iota(pattern.begin(), pattern.end(), 11);
  HIP_CHECK(hipMemcpy(src, pattern.data(), kBytes, hipMemcpyHostToDevice));

  void* dsts[] = {staging, dst};
  void* srcs[] = {src, staging};
  size_t sizes[] = {kBytes, kBytes};
  hipExtMemcpySignal signals[2] = {};
  signals[0].addr = counter;
  signals[0].data = 1;
  signals[0].signalOp = hipExtMemcpySignalAdd;
  // A 32-bit mask keeps the compare within one dword, which every wait-capable device polls.
  hipExtMemcpyWait waits[2] = {};
  waits[1].addr = counter;
  waits[1].value = 1;
  waits[1].mask = 0xffffffffull;
  waits[1].compareOp = hipExtMemcpyWaitGe;

  // Wait/signal support is a device property, so probe it on a stream before building any graph.
  HIP_CHECK(hipMemset(counter, 0, sizeof(uint64_t)));
  hipError_t probe_status = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, waits, signals, 2,
                                                   nullptr, nullptr, 0, nullptr);
  if (probe_status == hipErrorNotSupported) {
    HIP_CHECK(hipFree(src));
    HIP_CHECK(hipFree(staging));
    HIP_CHECK(hipFree(dst));
    HIP_CHECK(hipFree(counter));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
    return;
  }
  HIP_CHECK(probe_status);
  HIP_CHECK(hipStreamSynchronize(nullptr));
  HIP_CHECK(hipMemset(counter, 0, sizeof(uint64_t)));

  hipExtMemcpyBatchNodeParams params{};
  params.dsts = dsts;
  params.srcs = srcs;
  params.sizes = sizes;
  params.waits = waits;
  params.signals = signals;
  params.count = 2;

  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  BuildBatchGraph(method, params, &graph, &node);

  hipExtMemcpyBatchNodeParams readback{};
  HIP_CHECK(GetExtBatchParams(node, &readback));
  REQUIRE(readback.waits != nullptr);
  REQUIRE(readback.signals != nullptr);
  REQUIRE(std::memcmp(readback.waits, waits, sizeof(waits)) == 0);
  REQUIRE(std::memcmp(readback.signals, signals, sizeof(signals)) == 0);

  // Clearing the caller's arrays drops the signal from them, so the counter only advances if the
  // node kept its own copy.
  std::memset(waits, 0, sizeof(waits));
  std::memset(signals, 0, sizeof(signals));

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  std::vector<int> readback_data(kElems);
  for (int launch = 1; launch <= kNumLaunches; ++launch) {
    INFO("launch " << launch);
    HIP_CHECK(hipMemset(staging, 0, kBytes));
    HIP_CHECK(hipMemset(dst, 0, kBytes));
    HIP_CHECK(hipGraphLaunch(graph_exec, nullptr));
    HIP_CHECK(hipStreamSynchronize(nullptr));

    HIP_CHECK(hipMemcpy(readback_data.data(), dst, kBytes, hipMemcpyDeviceToHost));
    REQUIRE(readback_data == pattern);
    uint64_t counter_value = 0;
    HIP_CHECK(hipMemcpy(&counter_value, counter, sizeof(uint64_t), hipMemcpyDeviceToHost));
    REQUIRE(counter_value == static_cast<uint64_t>(launch));
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipFree(src));
  HIP_CHECK(hipFree(staging));
  HIP_CHECK(hipFree(dst));
  HIP_CHECK(hipFree(counter));
}

/**
 * Test Description
 * ------------------------
 * - Adds a batch node with hipGraphAddNode to the graph a stream is capturing into,
 *   behind the captured work. The node is a manually added node, so ending the capture succeeds
 *   and the launched graph performs the batch.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExtMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphExtMemcpyBatchNode_Positive_IntoCapturingGraph) {
  BatchBuffers buffers(/*seed=*/9);
  hipExtMemcpyBatchNodeParams params = buffers.Params();

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  hipLaunchKernelGGL(EmptyKernel, dim3(1), dim3(1), 0, stream);

  hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
  hipGraph_t capture_graph = nullptr;
  const hipGraphNode_t* capture_deps = nullptr;
  size_t num_capture_deps = 0;
  HIP_CHECK(hipStreamGetCaptureInfo_v2(stream, &capture_status, nullptr, &capture_graph,
                                       &capture_deps, &num_capture_deps));
  REQUIRE(capture_status == hipStreamCaptureStatusActive);

  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddExtBatchNode(&node, capture_graph, capture_deps, num_capture_deps,
                                          &params));
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  REQUIRE(FindBatchNode(graph) == node);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  buffers.VerifyCopied();

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
* End doxygen group GraphTest.
* @}
*/
