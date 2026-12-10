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
 * @addtogroup hipGraphMemcpyBatchNode hipGraphMemcpyBatchNode
 * @{
 * @ingroup GraphTest
 * Batch memcpy graph nodes (#hipGraphNodeTypeMemcpyBatch):
 * - hipGraphAddNode, hipGraphNodeGetParams, hipGraphNodeSetParams, hipGraphExecNodeSetParams
 *   and hipGraphExecUpdate with hipMemcpyBatchNodeParams
 * - recording of hipMemcpyBatchAsync during stream capture
 */

#if HT_AMD || (defined(CUDA_VERSION) && CUDA_VERSION >= 13050)

static __global__ void EmptyKernel() { return; }

namespace {

constexpr size_t kNumCopies = 4;
constexpr size_t kElems = 1024;
constexpr size_t kBytes = kElems * sizeof(int);

// A batch of device destinations fed from distinct sources, held together so a test can build
// node parameters and check the results without repeating the bookkeeping. Sources are pageable
// host memory, or device memory when device_sources is set. Every copy is stream ordered through
// one attribute, since the NVIDIA backend requires an attribute for each copy.
class BatchBuffers {
 public:
  BatchBuffers(int seed, bool device_sources = false)
      : seed_(seed), device_sources_(device_sources), host_(kNumCopies) {
    stream_order_attr_.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
      host_[copy_idx].resize(kElems);
      std::iota(host_[copy_idx].begin(), host_[copy_idx].end(), seed + copy_idx * kElems);

      void* device_dst = nullptr;
      HIP_CHECK(hipMalloc(&device_dst, kBytes));
      HIP_CHECK(hipMemset(device_dst, 0, kBytes));
      dsts_.push_back(device_dst);
      if (device_sources) {
        void* device_src = nullptr;
        HIP_CHECK(hipMalloc(&device_src, kBytes));
        HIP_CHECK(hipMemcpy(device_src, host_[copy_idx].data(), kBytes, hipMemcpyHostToDevice));
        srcs_.push_back(device_src);
      } else {
        srcs_.push_back(host_[copy_idx].data());
      }
      sizes_.push_back(kBytes);
    }
  }

  ~BatchBuffers() {
    for (void* device_dst : dsts_) {
      static_cast<void>(hipFree(device_dst));
    }
    if (device_sources_) {
      for (void* device_src : srcs_) {
        static_cast<void>(hipFree(device_src));
      }
    }
  }

  BatchBuffers(const BatchBuffers&) = delete;
  BatchBuffers& operator=(const BatchBuffers&) = delete;

  hipMemcpyBatchNodeParams Params() {
    hipMemcpyBatchNodeParams params{};
    params.count = kNumCopies;
    params.dsts = dsts_.data();
    params.srcs = srcs_.data();
    params.sizes = sizes_.data();
    params.attrs = &stream_order_attr_;
    params.attrsIdxs = &stream_order_attr_idx_;
    params.numAttrs = 1;
    return params;
  }

  void ClearDevice() {
    for (void* device_dst : dsts_) {
      HIP_CHECK(hipMemset(device_dst, 0, kBytes));
    }
  }

  void VerifyCopied(size_t copy_idx) const {
    std::vector<int> readback(kElems);
    HIP_CHECK(hipMemcpy(readback.data(), dsts_[copy_idx], kBytes, hipMemcpyDeviceToHost));
    INFO("copy index " << copy_idx << " of batch seeded with " << seed_);
    REQUIRE(readback == host_[copy_idx]);
  }

  void VerifyUntouched(size_t copy_idx) const {
    std::vector<int> readback(kElems);
    HIP_CHECK(hipMemcpy(readback.data(), dsts_[copy_idx], kBytes, hipMemcpyDeviceToHost));
    INFO("copy index " << copy_idx << " of batch seeded with " << seed_);
    REQUIRE(readback == std::vector<int>(kElems, 0));
  }

  void VerifyCopied() const {
    for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) VerifyCopied(copy_idx);
  }

  void VerifyUntouched() const {
    for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) VerifyUntouched(copy_idx);
  }

  void** dsts() { return dsts_.data(); }
  void** srcs() { return srcs_.data(); }
  size_t* sizes() { return sizes_.data(); }

 private:
  int seed_;
  bool device_sources_;
  std::vector<std::vector<int>> host_;
  std::vector<void*> dsts_;
  std::vector<void*> srcs_;
  std::vector<size_t> sizes_;
  hipMemcpyAttributes stream_order_attr_{};
  size_t stream_order_attr_idx_ = 0;
};

size_t GetNodeCount(hipGraph_t graph) {
  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  return num_nodes;
}

hipGraphNode_t FindBatchNode(hipGraph_t graph) {
  size_t num_nodes = GetNodeCount(graph);
  std::vector<hipGraphNode_t> nodes(num_nodes);
  HIP_CHECK(hipGraphGetNodes(graph, nodes.data(), &num_nodes));
  for (hipGraphNode_t candidate : nodes) {
    hipGraphNodeType node_type;
    HIP_CHECK(hipGraphNodeGetType(candidate, &node_type));
    if (node_type == hipGraphNodeTypeMemcpyBatch) return candidate;
  }
  return nullptr;
}

hipGraphNodeParams BatchNodeParams(const hipMemcpyBatchNodeParams& batch) {
  hipGraphNodeParams params{};
  params.type = hipGraphNodeTypeMemcpyBatch;
  params.memcpyBatch = batch;
  return params;
}

hipError_t AddBatchNode(hipGraphNode_t* node, hipGraph_t graph,
                        const hipMemcpyBatchNodeParams& batch,
                        const hipGraphNode_t* dependencies = nullptr, size_t num_dependencies = 0) {
  hipGraphNodeParams params = BatchNodeParams(batch);
  return hipGraphAddNode(node, graph, dependencies, num_dependencies, &params);
}

// The supported ways of getting a batch into a graph. Both must produce an equivalent node.
enum class BuildMethod { kAddNode, kCapture };

const char* ToString(BuildMethod method) {
  return method == BuildMethod::kAddNode ? "hipGraphAddNode"
                                         : "stream capture of hipMemcpyBatchAsync";
}

// Builds a single-node graph holding the given batch. Returns the graph and its lone node.
void BuildBatchGraph(BuildMethod method, const hipMemcpyBatchNodeParams& batch, hipGraph_t* graph,
                     hipGraphNode_t* node) {
  if (method == BuildMethod::kAddNode) {
    HIP_CHECK(hipGraphCreate(graph, 0));
    HIP_CHECK(AddBatchNode(node, *graph, batch));
  } else {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    size_t fail_idx = 0;
    HIP_CHECK(hipMemcpyBatchAsync(batch.dsts, batch.srcs, batch.sizes, batch.count, batch.attrs,
                                  batch.attrsIdxs, batch.numAttrs, &fail_idx, stream));
#if HT_AMD
    // A captured call reports failIdx as a direct call does. The NVIDIA backend reports no
    // failIdx.
    REQUIRE(fail_idx == SIZE_MAX);
#endif
    HIP_CHECK(hipStreamEndCapture(stream, graph));
    HIP_CHECK(hipStreamDestroy(stream));
    *node = FindBatchNode(*graph);
  }
  REQUIRE(GetNodeCount(*graph) == 1);
  REQUIRE(*node != nullptr);
}

void LaunchAndWait(hipGraphExec_t graph_exec) {
  HIP_CHECK(hipGraphLaunch(graph_exec, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
}

}  // anonymous namespace

/**
 * Test Description
 * ------------------------
 * - Adds a batch as a single hipGraphNodeTypeMemcpyBatch node, through hipGraphAddNode or by
 *   capturing hipMemcpyBatchAsync, and checks that launching the graph performs every copy,
 *   including after the caller's arrays are overwritten.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_Basic) {
  const auto method = GENERATE(BuildMethod::kAddNode, BuildMethod::kCapture);
  INFO("graph built with " << ToString(method));
#if HT_AMD
  // Attributes are optional on AMD; without any, every copy is stream ordered.
  const bool with_attributes = GENERATE(true, false);
#else
  const bool with_attributes = true;
#endif
  INFO("with attributes: " << with_attributes);

  BatchBuffers buffers(/*seed=*/1);
  std::vector<void*> dsts(buffers.dsts(), buffers.dsts() + kNumCopies);
  std::vector<void*> srcs(buffers.srcs(), buffers.srcs() + kNumCopies);
  std::vector<size_t> sizes(buffers.sizes(), buffers.sizes() + kNumCopies);
  hipMemcpyBatchNodeParams batch = buffers.Params();
  batch.dsts = dsts.data();
  batch.srcs = srcs.data();
  batch.sizes = sizes.data();
  if (!with_attributes) {
    batch.attrs = nullptr;
    batch.attrsIdxs = nullptr;
    batch.numAttrs = 0;
  }

  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  BuildBatchGraph(method, batch, &graph, &node);

  // The node must own a copy of the parameter arrays, so the launches below have to work after
  // the caller's arrays are overwritten.
  std::fill(dsts.begin(), dsts.end(), nullptr);
  std::fill(srcs.begin(), srcs.end(), nullptr);
  std::fill(sizes.begin(), sizes.end(), 0);

  // Capture must defer the work rather than perform it.
  buffers.VerifyUntouched();

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  LaunchAndWait(graph_exec);
  buffers.VerifyCopied();

  buffers.ClearDevice();
  LaunchAndWait(graph_exec);
  buffers.VerifyCopied();

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - hipGraphNodeGetParams reports the node type and the batch the node holds, for both build
 *   methods, with arrays owned by the node.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_GetParams) {
  const auto method = GENERATE(BuildMethod::kAddNode, BuildMethod::kCapture);
  INFO("graph built with " << ToString(method));

  BatchBuffers buffers(/*seed=*/2, /*device_sources=*/true);
  hipMemcpyAttributes attrs[2]{};
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderAny;
  size_t attrs_idxs[2] = {0, 2};
  hipMemcpyBatchNodeParams batch = buffers.Params();
  batch.attrs = attrs;
  batch.attrsIdxs = attrs_idxs;
  batch.numAttrs = 2;

  hipGraph_t graph = nullptr;
  hipGraphNode_t node = nullptr;
  BuildBatchGraph(method, batch, &graph, &node);

  hipGraphNodeParams readback{};
  HIP_CHECK(hipGraphNodeGetParams(node, &readback));
  REQUIRE(readback.type == hipGraphNodeTypeMemcpyBatch);
  const hipMemcpyBatchNodeParams& reported = readback.memcpyBatch;
  REQUIRE(reported.count == kNumCopies);
  REQUIRE(reported.dsts != batch.dsts);
  for (size_t copy_idx = 0; copy_idx < kNumCopies; ++copy_idx) {
    INFO("copy index " << copy_idx);
    REQUIRE(reported.dsts[copy_idx] == batch.dsts[copy_idx]);
    REQUIRE(reported.srcs[copy_idx] == batch.srcs[copy_idx]);
    REQUIRE(reported.sizes[copy_idx] == batch.sizes[copy_idx]);
  }
  REQUIRE(reported.numAttrs == 2);
  REQUIRE(reported.attrs[0].srcAccessOrder == hipMemcpySrcAccessOrderStream);
  REQUIRE(reported.attrs[1].srcAccessOrder == hipMemcpySrcAccessOrderAny);
  REQUIRE(reported.attrsIdxs[0] == 0);
  REQUIRE(reported.attrsIdxs[1] == 2);
#if HT_AMD
  // The NVIDIA backend may fill in fields the caller left unset, such as the context.
  REQUIRE(std::memcmp(reported.attrs, attrs, sizeof(attrs)) == 0);
  REQUIRE(reported.ctx == nullptr);
#endif

  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Captures hipMemcpyBatchAsync on a stream that joined another stream's capture, between two
 *   kernels, and checks the batch lands as one node with the kernels on either side of it.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_CaptureJoinedStream) {
  BatchBuffers buffers(/*seed=*/3);
  hipStream_t origin = nullptr;
  hipStream_t side = nullptr;
  hipEvent_t fork = nullptr;
  hipEvent_t join = nullptr;
  HIP_CHECK(hipStreamCreate(&origin));
  HIP_CHECK(hipStreamCreate(&side));
  HIP_CHECK(hipEventCreate(&fork));
  HIP_CHECK(hipEventCreate(&join));

  HIP_CHECK(hipStreamBeginCapture(origin, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipEventRecord(fork, origin));
  HIP_CHECK(hipStreamWaitEvent(side, fork, 0));
  hipLaunchKernelGGL(EmptyKernel, dim3(1), dim3(1), 0, side);
  const hipMemcpyBatchNodeParams batch = buffers.Params();
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpyBatchAsync(batch.dsts, batch.srcs, batch.sizes, batch.count, batch.attrs,
                                batch.attrsIdxs, batch.numAttrs, &fail_idx, side));
  hipLaunchKernelGGL(EmptyKernel, dim3(1), dim3(1), 0, side);
  HIP_CHECK(hipEventRecord(join, side));
  HIP_CHECK(hipStreamWaitEvent(origin, join, 0));
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamEndCapture(origin, &graph));

  hipGraphNode_t batch_node = FindBatchNode(graph);
  REQUIRE(batch_node != nullptr);
  size_t num_dependencies = 0;
  HIP_CHECK(hipGraphNodeGetDependencies(batch_node, nullptr, &num_dependencies));
  REQUIRE(num_dependencies == 1);
  hipGraphNode_t dependency = nullptr;
  HIP_CHECK(hipGraphNodeGetDependencies(batch_node, &dependency, &num_dependencies));
  hipGraphNodeType dependency_type;
  HIP_CHECK(hipGraphNodeGetType(dependency, &dependency_type));
  REQUIRE(dependency_type == hipGraphNodeTypeKernel);
  size_t num_dependents = 0;
  HIP_CHECK(hipGraphNodeGetDependentNodes(batch_node, nullptr, &num_dependents));
  REQUIRE(num_dependents == 1);
  hipGraphNode_t dependent = nullptr;
  HIP_CHECK(hipGraphNodeGetDependentNodes(batch_node, &dependent, &num_dependents));
  hipGraphNodeType dependent_type;
  HIP_CHECK(hipGraphNodeGetType(dependent, &dependent_type));
  REQUIRE(dependent_type == hipGraphNodeTypeKernel);

  buffers.VerifyUntouched();
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, origin));
  HIP_CHECK(hipStreamSynchronize(origin));
  buffers.VerifyCopied();

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(join));
  HIP_CHECK(hipEventDestroy(fork));
  HIP_CHECK(hipStreamDestroy(side));
  HIP_CHECK(hipStreamDestroy(origin));
}

/**
 * Test Description
 * ------------------------
 * - A size of 0 disables a copy in a node: its destination is left alone, even with null
 *   pointers, and a batch with every copy disabled launches as a no-op. Updating the size back
 *   through hipGraphExecNodeSetParams re-enables the copy.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_DisabledCopies) {
  BatchBuffers buffers(/*seed=*/4, /*device_sources=*/true);
  std::vector<void*> dsts(buffers.dsts(), buffers.dsts() + kNumCopies);
  std::vector<void*> srcs(buffers.srcs(), buffers.srcs() + kNumCopies);
  std::vector<size_t> sizes(kNumCopies, kBytes);
  sizes[1] = 0;
  sizes[3] = 0;
  dsts[3] = nullptr;
  srcs[3] = nullptr;
  hipMemcpyBatchNodeParams batch = buffers.Params();
  batch.dsts = dsts.data();
  batch.srcs = srcs.data();
  batch.sizes = sizes.data();

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddBatchNode(&node, graph, batch));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  LaunchAndWait(graph_exec);
  buffers.VerifyCopied(0);
  buffers.VerifyUntouched(1);
  buffers.VerifyCopied(2);
  buffers.VerifyUntouched(3);

  // Re-enable copy 1 on the instantiated node.
  sizes[1] = kBytes;
  hipGraphNodeParams update = BatchNodeParams(batch);
  HIP_CHECK(hipGraphExecNodeSetParams(graph_exec, node, &update));
  buffers.ClearDevice();
  LaunchAndWait(graph_exec);
  buffers.VerifyCopied(1);
  buffers.VerifyUntouched(3);

  // Every copy disabled.
  std::fill(sizes.begin(), sizes.end(), 0);
  update = BatchNodeParams(batch);
  HIP_CHECK(hipGraphExecNodeSetParams(graph_exec, node, &update));
  buffers.ClearDevice();
  LaunchAndWait(graph_exec);
  buffers.VerifyUntouched();

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

#if HT_AMD
/**
 * Test Description
 * ------------------------
 * - A disabled copy on an attribute boundary does not leave the previous attribute in force: with
 *   attrsIdxs {0, 2}, a swap attribute starting at copy 2 and copy 2 disabled, copy 3 swaps while
 *   copies 0 and 1 copy.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_DisabledCopyAtAttributeBoundary) {
  // Swap support is a device property that a node may only report when it is launched, so probe
  // it on a stream with scratch buffers first.
  void* probe_a = nullptr;
  void* probe_b = nullptr;
  HIP_CHECK(hipMalloc(&probe_a, kBytes));
  HIP_CHECK(hipMalloc(&probe_b, kBytes));
  void* probe_dsts[] = {probe_a};
  void* probe_srcs[] = {probe_b};
  size_t probe_sizes[] = {kBytes};
  hipMemcpyAttributes swap_attr{};
  swap_attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  swap_attr.flags = hipMemcpyFlagExtOpSwap;
  size_t probe_attrs_idx = 0;
  size_t probe_fail_idx = 0;
  const hipError_t probe_status =
      hipMemcpyBatchAsync(probe_dsts, probe_srcs, probe_sizes, 1, &swap_attr, &probe_attrs_idx, 1,
                          &probe_fail_idx, nullptr);
  if (probe_status == hipSuccess) {
    HIP_CHECK(hipStreamSynchronize(nullptr));
  }
  HIP_CHECK(hipFree(probe_a));
  HIP_CHECK(hipFree(probe_b));
  if (probe_status == hipErrorNotSupported) {
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
    return;
  }
  HIP_CHECK(probe_status);

  BatchBuffers buffers(/*seed=*/13, /*device_sources=*/true);
  std::vector<size_t> sizes(kNumCopies, kBytes);
  sizes[2] = 0;
  hipMemcpyAttributes attrs[2]{};
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[1].flags = hipMemcpyFlagExtOpSwap;
  size_t attrs_idxs[2] = {0, 2};
  hipMemcpyBatchNodeParams batch = buffers.Params();
  batch.sizes = sizes.data();
  batch.attrs = attrs;
  batch.attrsIdxs = attrs_idxs;
  batch.numAttrs = 2;

  // Copy 3's destination holds its own pattern, so a swap is told apart from a copy.
  const std::vector<int> dst_pattern(kElems, -1);
  HIP_CHECK(hipMemcpy(buffers.dsts()[3], dst_pattern.data(), kBytes, hipMemcpyHostToDevice));

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddBatchNode(&node, graph, batch));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  LaunchAndWait(graph_exec);

  buffers.VerifyCopied(0);
  buffers.VerifyCopied(1);
  buffers.VerifyUntouched(2);
  // A swap leaves copy 3's source holding the destination's old contents.
  std::vector<int> readback(kElems);
  HIP_CHECK(hipMemcpy(readback.data(), buffers.srcs()[3], kBytes, hipMemcpyDeviceToHost));
  REQUIRE(readback == dst_pattern);
  buffers.VerifyCopied(3);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}
#endif  // HT_AMD

/**
 * Test Description
 * ------------------------
 * - hipGraphNodeSetParams retargets the node before instantiation, and may change the batch's
 *   shape there, since nothing has been instantiated from it yet.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_NodeSetParams) {
  BatchBuffers original(/*seed=*/5);
  BatchBuffers replacement(/*seed=*/6);
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddBatchNode(&node, graph, original.Params()));

  hipMemcpyBatchNodeParams smaller = replacement.Params();
  smaller.count = 2;
  hipGraphNodeParams update = BatchNodeParams(smaller);
  HIP_CHECK(hipGraphNodeSetParams(node, &update));
  hipGraphNodeParams readback{};
  HIP_CHECK(hipGraphNodeGetParams(node, &readback));
  REQUIRE(readback.memcpyBatch.count == 2);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  LaunchAndWait(graph_exec);
  original.VerifyUntouched();
  replacement.VerifyCopied(0);
  replacement.VerifyCopied(1);
  replacement.VerifyUntouched(2);
  replacement.VerifyUntouched(3);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - hipGraphExecNodeSetParams updates an instantiated node's pointers and sizes, and rejects a
 *   change to the count, the attributes or the context with hipErrorInvalidValue, leaving the
 *   node as it was.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_ExecNodeSetParams) {
  BatchBuffers original(/*seed=*/7);
  BatchBuffers replacement(/*seed=*/8);
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddBatchNode(&node, graph, original.Params()));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  SECTION("New pointers take effect on the next launch") {
    hipGraphNodeParams update = BatchNodeParams(replacement.Params());
    HIP_CHECK(hipGraphExecNodeSetParams(graph_exec, node, &update));
    LaunchAndWait(graph_exec);
    replacement.VerifyCopied();
    original.VerifyUntouched();
  }

  SECTION("A different count is rejected") {
    hipMemcpyBatchNodeParams shrunk = replacement.Params();
    shrunk.count = kNumCopies - 1;
    hipGraphNodeParams update = BatchNodeParams(shrunk);
    HIP_CHECK_ERROR(hipGraphExecNodeSetParams(graph_exec, node, &update), hipErrorInvalidValue);
    LaunchAndWait(graph_exec);
    original.VerifyCopied();
  }

  SECTION("New attributes are rejected") {
    hipMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderAny;
    size_t attrs_idx = 0;
    hipMemcpyBatchNodeParams with_attrs = replacement.Params();
    with_attrs.attrs = &attr;
    with_attrs.attrsIdxs = &attrs_idx;
    with_attrs.numAttrs = 1;
    hipGraphNodeParams update = BatchNodeParams(with_attrs);
    HIP_CHECK_ERROR(hipGraphExecNodeSetParams(graph_exec, node, &update), hipErrorInvalidValue);
  }

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - hipGraphExecUpdate applies new pointers from an updated graph, and reports a batch whose
 *   count changed as hipGraphExecUpdateErrorParametersChanged.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_ExecUpdate) {
  BatchBuffers original(/*seed=*/9);
  BatchBuffers replacement(/*seed=*/10);
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddBatchNode(&node, graph, original.Params()));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  hipGraph_t updated_graph = nullptr;
  HIP_CHECK(hipGraphCreate(&updated_graph, 0));
  hipGraphNode_t updated_node = nullptr;
  hipGraphNode_t error_node = nullptr;
  hipGraphExecUpdateResult update_result = hipGraphExecUpdateSuccess;

  SECTION("New pointers are applied") {
    HIP_CHECK(AddBatchNode(&updated_node, updated_graph, replacement.Params()));
    HIP_CHECK(hipGraphExecUpdate(graph_exec, updated_graph, &error_node, &update_result));
    REQUIRE(update_result == hipGraphExecUpdateSuccess);
    LaunchAndWait(graph_exec);
    replacement.VerifyCopied();
    original.VerifyUntouched();
  }

  SECTION("A different count is a parameter change") {
    hipMemcpyBatchNodeParams shrunk = replacement.Params();
    shrunk.count = kNumCopies - 1;
    HIP_CHECK(AddBatchNode(&updated_node, updated_graph, shrunk));
    HIP_CHECK_ERROR(hipGraphExecUpdate(graph_exec, updated_graph, &error_node, &update_result),
                    hipErrorGraphExecUpdateFailure);
    REQUIRE(update_result == hipGraphExecUpdateErrorParametersChanged);
    REQUIRE(error_node == updated_node);
  }

  HIP_CHECK(hipGraphDestroy(updated_graph));
  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 * - Invalid batch node parameters are rejected by hipGraphAddNode and hipGraphNodeSetParams. On
 *   AMD, hipMemcpyBatchAsync on a capturing stream also rejects what it rejects on any other
 *   stream, without recording a node or ending the capture.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Negative_Parameters) {
  BatchBuffers buffers(/*seed=*/11);
  const hipMemcpyBatchNodeParams valid = buffers.Params();
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;

  SECTION("Zero count") {
    hipMemcpyBatchNodeParams invalid = valid;
    invalid.count = 0;
    HIP_CHECK_ERROR(AddBatchNode(&node, graph, invalid), hipErrorInvalidValue);
  }

#if HT_AMD
  SECTION("Zero count on a capturing stream") {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(buffers.dsts(), buffers.srcs(), buffers.sizes(), 0,
                                        nullptr, nullptr, 0, &fail_idx, stream),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == SIZE_MAX);
    hipGraph_t captured = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &captured));
    HIP_CHECK(hipGraphDestroy(captured));
    HIP_CHECK(hipStreamDestroy(stream));
  }

  SECTION("Null source pointer on an enabled copy") {
    std::vector<void*> srcs(buffers.srcs(), buffers.srcs() + kNumCopies);
    srcs[2] = nullptr;
    hipMemcpyBatchNodeParams invalid = valid;
    invalid.srcs = srcs.data();
    HIP_CHECK_ERROR(AddBatchNode(&node, graph, invalid), hipErrorInvalidValue);
  }

  SECTION("Execution context") {
    hipMemcpyBatchNodeParams invalid = valid;
    invalid.ctx = reinterpret_cast<hipExecutionCtx_t>(0x1);
    HIP_CHECK_ERROR(AddBatchNode(&node, graph, invalid), hipErrorNotSupported);
  }
#endif  // HT_AMD

  SECTION("Null destination array") {
    hipMemcpyBatchNodeParams invalid = valid;
    invalid.dsts = nullptr;
    HIP_CHECK_ERROR(AddBatchNode(&node, graph, invalid), hipErrorInvalidValue);
  }

  SECTION("More attributes than copies") {
    std::vector<hipMemcpyAttributes> attrs(kNumCopies + 1);
    std::vector<size_t> attrs_idxs(kNumCopies + 1);
    std::iota(attrs_idxs.begin(), attrs_idxs.end(), 0);
    hipMemcpyBatchNodeParams invalid = valid;
    invalid.attrs = attrs.data();
    invalid.attrsIdxs = attrs_idxs.data();
    invalid.numAttrs = attrs.size();
    HIP_CHECK_ERROR(AddBatchNode(&node, graph, invalid), hipErrorInvalidValue);
  }

  SECTION("First attribute index does not start at zero") {
    hipMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    size_t attrs_idx = 1;
    hipMemcpyBatchNodeParams invalid = valid;
    invalid.attrs = &attr;
    invalid.attrsIdxs = &attrs_idx;
    invalid.numAttrs = 1;
    HIP_CHECK_ERROR(AddBatchNode(&node, graph, invalid), hipErrorInvalidValue);
  }

  SECTION("Batch parameters on a node of another type") {
    hipGraphNode_t empty_node = nullptr;
    HIP_CHECK(hipGraphAddEmptyNode(&empty_node, graph, nullptr, 0));
    hipGraphNodeParams update = BatchNodeParams(valid);
    HIP_CHECK_ERROR(hipGraphNodeSetParams(empty_node, &update), hipErrorInvalidValue);
  }

#if HT_AMD
  SECTION("Zero size on a capturing stream") {
    std::vector<size_t> sizes(kNumCopies, kBytes);
    sizes[0] = 0;
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    size_t fail_idx = SIZE_MAX;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(buffers.dsts(), buffers.srcs(), sizes.data(), kNumCopies,
                                        nullptr, nullptr, 0, &fail_idx, stream),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == 0);
    hipGraph_t captured = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &captured));
    REQUIRE(FindBatchNode(captured) == nullptr);
    HIP_CHECK(hipGraphDestroy(captured));
    HIP_CHECK(hipStreamDestroy(stream));
  }

  SECTION("Attribute count beyond the copy count on a capturing stream") {
    hipMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    size_t attrs_idx = 0;
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(buffers.dsts(), buffers.srcs(), buffers.sizes(),
                                        kNumCopies, &attr, &attrs_idx, SIZE_MAX, &fail_idx,
                                        stream),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == SIZE_MAX);
    hipGraph_t captured = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &captured));
    REQUIRE(FindBatchNode(captured) == nullptr);
    HIP_CHECK(hipGraphDestroy(captured));
    HIP_CHECK(hipStreamDestroy(stream));
  }
#endif  // HT_AMD

  static_cast<void>(hipGetLastError());
  HIP_CHECK(hipGraphDestroy(graph));
}

#if HT_AMD
/**
 * Test Description
 * ------------------------
 * - hipGraphDebugDotPrint with hipGraphDebugDotFlagsMemcpyBatchNodeParams writes the batch
 *   node and its copies.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphMemcpyBatchNode.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipGraphMemcpyBatchNode_Positive_DebugDotPrint) {
  BatchBuffers buffers(/*seed=*/12);
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(AddBatchNode(&node, graph, buffers.Params()));

  const char* path = "hipGraphMemcpyBatchNode_DebugDotPrint.dot";
  HIP_CHECK(hipGraphDebugDotPrint(graph, path, hipGraphDebugDotFlagsMemcpyBatchNodeParams));
  FILE* dot_file = fopen(path, "r");
  REQUIRE(dot_file != nullptr);
  std::string contents;
  char chunk[512];
  size_t num_read = 0;
  while ((num_read = fread(chunk, 1, sizeof(chunk), dot_file)) > 0) {
    contents.append(chunk, num_read);
  }
  fclose(dot_file);
  remove(path);
  REQUIRE(contents.find("MEMCPY_BATCH_NODE") != std::string::npos);
  REQUIRE(contents.find(std::to_string(kNumCopies) + " copies") != std::string::npos);
  REQUIRE(contents.find("[3]") != std::string::npos);

  HIP_CHECK(hipGraphDestroy(graph));
}
#endif  // HT_AMD

#endif

/**
* End doxygen group GraphTest.
* @}
*/
