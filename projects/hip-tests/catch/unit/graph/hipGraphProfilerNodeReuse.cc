/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip/amd_detail/hip_profiler_ext.h>

#include <cstdint>
#include <cstring>
#include <vector>

/**
 * Regression test for #18262.
 *
 * The built-in profiler fills per-node grid/block dims and kernel args for
 * graph launch dispatch records from the node table captured at
 * hipGraphInstantiate time. A graph that launches the same kernel twice with
 * different dimensions and arguments must report each dispatch record's own
 * node values — not the first matching node's values for both records.
 */

namespace {

constexpr int kMagic1 = 101;
constexpr int kMagic2 = 202;
constexpr uint32_t kGridX1 = 3;
constexpr uint32_t kBlockX1 = 32;
constexpr uint32_t kGridX2 = 7;
constexpr uint32_t kBlockX2 = 64;
constexpr size_t kOutElems = kGridX2 * kBlockX2;  // largest node's coverage

__global__ void graphReuseKernel(float* out, int magic) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  out[idx] = static_cast<float>(magic);
}

// One dispatch GPU op extracted from a hipGraphLaunch profiler record.
struct DispatchOpInfo {
  uint32_t grid_x;
  uint32_t block_x;
  std::vector<uint8_t> args;  // copy of the packed kernel args blob
};

// Extract the uint32 values of every 4-byte kernel parameter from a packed
// {uint32 size; value[size]} blob. Parameters of other sizes (e.g. the
// leading 8-byte pointer) are skipped, not fatal.
std::vector<uint32_t> ExtractParamValues(const std::vector<uint8_t>& blob) {
  std::vector<uint32_t> values;
  size_t off = 0;
  while (off + sizeof(uint32_t) <= blob.size()) {
    uint32_t size = 0;
    std::memcpy(&size, blob.data() + off, sizeof(size));
    if (size == 0 || off + sizeof(uint32_t) + size > blob.size()) break;
    if (size == sizeof(uint32_t)) {
      uint32_t value = 0;
      std::memcpy(&value, blob.data() + off + sizeof(uint32_t), sizeof(value));
      values.push_back(value);
    }
    off += sizeof(uint32_t) + size;
  }
  return values;
}

bool HasParams(const DispatchOpInfo& op, int magic) {
  for (uint32_t v : ExtractParamValues(op.args)) {
    if (static_cast<int>(v) == magic) return true;
  }
  return false;
}

// Collect every dispatch op of every hipGraphLaunch record captured by the
// built-in profiler.
void CollectGraphLaunchDispatches(std::vector<std::vector<DispatchOpInfo>>& launches) {
  const hipApiRecordExt* const* chunks = nullptr;
  size_t chunk_count = 0;
  size_t chunk_size  = 0;
  size_t total       = 0;
  HIP_CHECK(hipProfilerGetRecordsExt(&chunks, &chunk_count, &chunk_size, &total));
  for (size_t c = 0; c < chunk_count && c * chunk_size < total; ++c) {
    size_t n = (total - c * chunk_size < chunk_size) ? total - c * chunk_size : chunk_size;
    for (size_t i = 0; i < n; ++i) {
      const hipApiRecordExt* r = &chunks[c][i];
      if (!r->api_name || strncmp(r->api_name, "hipGraphLaunch", 14) != 0) continue;
      if (!r->has_gpu_activity) continue;
      std::vector<DispatchOpInfo> ops;
      // The embedded gpu field holds op[0] and gpu_op_count holds the record
      // total; gpu.next is the head of the spill chain holding ops 2..N.
      // (Per hip_profiler_ext.h: "gpu.gpu_op_count gives the total count; for
      // graph launches with more than one op, gpu.next is the head of the
      // spill linked list (ops 2..N).")
      const hipGpuActivityExt* g = &r->gpu;
      for (uint32_t k = 0; g && k < r->gpu.gpu_op_count; ++k, g = g->next) {
        if (g->op == HIP_OP_DISPATCH_EXT) {
          DispatchOpInfo op;
          op.grid_x  = g->grid_x;
          op.block_x = g->block_x;
          if (g->kernel_args && g->kernel_args_size > 0) {
            op.args.assign(g->kernel_args, g->kernel_args + g->kernel_args_size);
          }
          ops.push_back(std::move(op));
        }
      }
      if (!ops.empty()) launches.push_back(std::move(ops));
    }
  }
}

// Build a graph with two nodes of the same kernel, distinct grid/block dims
// and distinct arguments; instantiate it.
// The profiler must already be enabled when this runs: the built-in profiler
// captures each kernel node's dims/args inside the hipGraphInstantiate
// interceptor, so instantiating before hipProfilerEnableExt leaves the exec
// with no captured node table and graph dispatch records report no dims/args.
void CreateTestExecutableGraph(hipGraphExec_t* graph_exec, float* out_d) {
  hipGraph_t graph;
  HIP_CHECK(hipGraphCreate(&graph, 0));

  int magic1 = kMagic1;
  int magic2 = kMagic2;
  void* args1[] = {static_cast<void*>(&out_d), static_cast<void*>(&magic1)};
  void* args2[] = {static_cast<void*>(&out_d), static_cast<void*>(&magic2)};

  hipKernelNodeParams kp1{};
  kp1.func         = reinterpret_cast<void*>(graphReuseKernel);
  kp1.gridDim      = dim3(kGridX1, 1, 1);
  kp1.blockDim     = dim3(kBlockX1, 1, 1);
  kp1.sharedMemBytes = 0;
  kp1.kernelParams = args1;

  hipKernelNodeParams kp2{};
  kp2.func         = reinterpret_cast<void*>(graphReuseKernel);
  kp2.gridDim      = dim3(kGridX2, 1, 1);
  kp2.blockDim     = dim3(kBlockX2, 1, 1);
  kp2.sharedMemBytes = 0;
  kp2.kernelParams = args2;

  hipGraphNode_t node1, node2;
  HIP_CHECK(hipGraphAddKernelNode(&node1, graph, nullptr, 0, &kp1));
  HIP_CHECK(hipGraphAddKernelNode(&node2, graph, &node1, 1, &kp2));
  HIP_CHECK(hipGraphInstantiate(graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Regression test for #18262: with the built-in profiler enabled, build a
 *    HIP graph that launches the same kernel twice with different
 *    grid/block dimensions and arguments, launch the instantiated graph
 *    several times (sequentially and concurrently across two streams), and
 *    verify through hipProfilerGetRecordsExt that every graph launch record
 *    reports both nodes' own grid/block dims and kernel args instead of
 *    duplicating the first node's values.
 * Test source
 * ------------------------
 *  - unit/graph/hipGraphProfilerNodeReuse.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipGraph_ProfilerGraphNodeReuse_18262) {
  float* out_d = nullptr;
  HIP_CHECK(hipMalloc(&out_d, kOutElems * sizeof(float)));

  // Enable the profiler BEFORE building/instantiating the graph so the
  // instantiate interceptor captures the kernel nodes' dims/args (#18262).
  uint64_t start_id = 0;
  HIP_CHECK(hipProfilerEnableExt(&start_id, 0));

  hipGraphExec_t graph_exec = nullptr;
  CreateTestExecutableGraph(&graph_exec, out_d);

  constexpr int kSeqLaunches   = 3;
  constexpr int kConcLaunches  = 2;

  hipStream_t stream_a = nullptr;
  hipStream_t stream_b = nullptr;
  HIP_CHECK(hipStreamCreate(&stream_a));
  HIP_CHECK(hipStreamCreate(&stream_b));

  // Sequential launches on one stream.
  for (int i = 0; i < kSeqLaunches; ++i) {
    HIP_CHECK(hipGraphLaunch(graph_exec, stream_a));
    HIP_CHECK(hipStreamSynchronize(stream_a));
  }

  // Concurrent launches of the same exec across two streams.
  for (int i = 0; i < kConcLaunches; ++i) {
    HIP_CHECK(hipGraphLaunch(graph_exec, stream_a));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream_b));
  }
  HIP_CHECK(hipStreamSynchronize(stream_a));
  HIP_CHECK(hipStreamSynchronize(stream_b));

  uint64_t end_id = 0;
  HIP_CHECK(hipProfilerDisableExt(&end_id));  // drains before returning

  std::vector<std::vector<DispatchOpInfo>> launches;
  CollectGraphLaunchDispatches(launches);

  INFO("graph launch records with dispatch ops: " << launches.size());
  REQUIRE(launches.size() >=
          static_cast<size_t>(kSeqLaunches + kConcLaunches));

  // Every launch record must report both nodes' own values: one dispatch with
  // node 1's dims/args and one with node 2's. Before the fix both ops in a
  // record carried the first node's dims and args.
  for (const auto& ops : launches) {
    bool seen_node1 = false;
    bool seen_node2 = false;
    for (const auto& op : ops) {
      if (op.grid_x == kGridX1 && op.block_x == kBlockX1) {
        INFO("node1 dispatch: grid_x=" << op.grid_x << " block_x=" << op.block_x);
        REQUIRE(HasParams(op, kMagic1));
        seen_node1 = true;
      } else if (op.grid_x == kGridX2 && op.block_x == kBlockX2) {
        INFO("node2 dispatch: grid_x=" << op.grid_x << " block_x=" << op.block_x);
        REQUIRE(HasParams(op, kMagic2));
        seen_node2 = true;
      }
    }
    REQUIRE(seen_node1);
    REQUIRE(seen_node2);
  }

  HIP_CHECK(hipStreamDestroy(stream_a));
  HIP_CHECK(hipStreamDestroy(stream_b));
  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipFree(out_d));
}