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
// A one-row, one-layer extent keeps the batch 3D copy a simple contiguous byte
// run, so the host-visible result can be compared against the source directly.
constexpr size_t kBytes = 256;

std::array<uint8_t, kBytes> MakePattern(uint8_t seed) {
  std::array<uint8_t, kBytes> pattern{};
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = static_cast<uint8_t>(seed + i);
  }
  return pattern;
}

// Fills a pointer operand describing a contiguous kBytes run at ptr located on
// the given memory-location type. rowLength/layerHeight mirror the extent so a
// single row and layer are described, matching the byte-scaled extent below.
hipMemcpy3DOperand PointerOperand(void* ptr, const hipExtent& extent,
                                  hipMemLocationType location) {
  hipMemcpy3DOperand operand{};
  operand.type = hipMemcpyOperandTypePointer;
  operand.op.ptr.ptr = ptr;
  operand.op.ptr.rowLength = extent.width;
  operand.op.ptr.layerHeight = extent.height;
  operand.op.ptr.locHint.type = location;
  operand.op.ptr.locHint.id = 0;
  return operand;
}

hipMemcpy3DBatchOp PointerCopyOp(void* dst, hipMemLocationType dst_location, void* src,
                                 hipMemLocationType src_location, const hipExtent& extent) {
  hipMemcpy3DBatchOp op{};
  op.src = PointerOperand(src, extent, src_location);
  op.dst = PointerOperand(dst, extent, dst_location);
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;
  return op;
}
}  // namespace

// @asserts: hipMemcpy3DBatchAsync - a batch of ordered host->device->host pointer copies round-trips bytes after stream sync
HIP_TEST_CASE(Contract_MemBatchCopy3D_HipMemcpy3DBatchAsync_HostDeviceHostRoundTrip_IsVisibleAfterSync) {
  hip::contract::ContractCleanup cleanup;
  const auto src = MakePattern(0x42);
  std::array<uint8_t, kBytes> host_out{};

  void* dev_ptr = nullptr;
  hipStream_t stream = nullptr;

  HIP_CHECK(hipMalloc(&dev_ptr, kBytes));
  cleanup.Add([dev_ptr] { (void)hipFree(dev_ptr); });
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  // Two pointer-to-pointer copies issued as one batch: host source to the device
  // buffer, then the device buffer back to a separate host destination. After the
  // stream is synchronized the final host buffer must hold the original bytes,
  // proving the batch honored both copies in order. The extent width is
  // byte-scaled with a single row and layer, so the copy is a contiguous kBytes
  // run (matching the in-tree unit-test setup for this API).
  const hipExtent extent = make_hipExtent(kBytes, 1, 1);
  hipMemcpy3DBatchOp ops[2] = {
      PointerCopyOp(dev_ptr, hipMemLocationTypeDevice, const_cast<uint8_t*>(src.data()),
                    hipMemLocationTypeHost, extent),
      PointerCopyOp(host_out.data(), hipMemLocationTypeHost, dev_ptr, hipMemLocationTypeDevice,
                    extent),
  };

  // failIdx is not asserted on: the NVIDIA backend drops this out-parameter on
  // CUDA 13+ (the wrapper zeroes it and does not forward it to CUDA), so its
  // contents are not portable. flags must be zero (reserved).
  size_t fail_index = 0;
  const hipError_t status = hipMemcpy3DBatchAsync(2, ops, &fail_index, 0, stream);
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST("Batch 3D memcpy is not supported by this device/runtime path.");
  }
  HIP_CHECK(status);
  HIP_CHECK(hipStreamSynchronize(stream));

  REQUIRE(host_out == src);
}

// @asserts: hipMemcpy3DBatchAsync - a batch with zero operations is rejected with a non-success status
HIP_TEST_CASE(Contract_MemBatchCopy3D_HipMemcpy3DBatchAsync_ZeroOps_IsRejected) {
  hip::contract::ContractCleanup cleanup;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  // A batch with zero operations is invalid input and must be rejected rather
  // than silently succeeding. Any pre-existing sticky error is cleared first, and
  // the sticky error left by the rejection is cleared afterward, so neither leaks
  // into later tests. The exact code is backend-specific, so only a non-success
  // status is required (the documented code is hipErrorInvalidValue).
  HIP_CHECK(hipGetLastError());
  hipMemcpy3DBatchOp ops[1] = {};
  size_t fail_index = 0;
  const hipError_t status = hipMemcpy3DBatchAsync(0, ops, &fail_index, 0, stream);
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST("Batch 3D memcpy is not supported by this device/runtime path.");
  }
  REQUIRE(status != hipSuccess);
  (void)hipGetLastError();
}

// @asserts: hipMemcpy3DBatchAsync - a positive op count with a null operation list is rejected with a non-success status
HIP_TEST_CASE(Contract_MemBatchCopy3D_HipMemcpy3DBatchAsync_NullOpList_IsRejected) {
  hip::contract::ContractCleanup cleanup;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  // A non-zero operation count with a null operation list is invalid input and
  // must be rejected. The op count is positive so the null-list check is reached
  // rather than short-circuited by a zero count.
  HIP_CHECK(hipGetLastError());
  size_t fail_index = 0;
  const hipError_t status = hipMemcpy3DBatchAsync(1, nullptr, &fail_index, 0, stream);
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST("Batch 3D memcpy is not supported by this device/runtime path.");
  }
  REQUIRE(status != hipSuccess);
  (void)hipGetLastError();
}

// @asserts: hipMemcpy3DBatchAsync - a non-zero value in the reserved flags parameter is rejected even with a valid op list
HIP_TEST_CASE(Contract_MemBatchCopy3D_HipMemcpy3DBatchAsync_NonZeroFlags_IsRejected) {
  hip::contract::ContractCleanup cleanup;
  const auto src = MakePattern(0x42);

  void* dev_ptr = nullptr;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipMalloc(&dev_ptr, kBytes));
  cleanup.Add([dev_ptr] { (void)hipFree(dev_ptr); });
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  // The flags parameter is reserved and must be zero. The op list itself is a
  // valid host-to-device copy (the same operand the positive test issues), so a
  // rejection here isolates the reserved-flag contract rather than conflating it
  // with an invalid operation.
  HIP_CHECK(hipGetLastError());
  const hipExtent extent = make_hipExtent(kBytes, 1, 1);
  hipMemcpy3DBatchOp ops[1] = {
      PointerCopyOp(dev_ptr, hipMemLocationTypeDevice, const_cast<uint8_t*>(src.data()),
                    hipMemLocationTypeHost, extent),
  };
  size_t fail_index = 0;
  const hipError_t status = hipMemcpy3DBatchAsync(1, ops, &fail_index, 0x1, stream);
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST("Batch 3D memcpy is not supported by this device/runtime path.");
  }
  REQUIRE(status != hipSuccess);
  (void)hipGetLastError();
}

// BACKEND-DIFF: these two cases pin what HIP on AMD records when the copy is captured: one memcpy
// node per operation, each depending on the work captured before the call, and no capture of a
// DuringApiCall copy. The graph CUDA records for cudaMemcpy3DBatchAsync is not checked here;
// parity would need the same node shape and error code from CUDA.
#if HT_AMD
// @asserts: hipMemcpy3DBatchAsync - on a capturing stream each operation is recorded as a memcpy node that depends on the work captured before the call
HIP_TEST_CASE(Contract_MemBatchCopy3D_HipMemcpy3DBatchAsync_CapturingStream_RecordsMemcpyNodePerOpAfterPriorWork) {
  hip::contract::ContractCleanup cleanup;
  const auto pattern = MakePattern(0x24);

  void* first_src = nullptr;
  void* second_src = nullptr;
  void* first_dst = nullptr;
  void* second_dst = nullptr;
  hipStream_t stream = nullptr;
  for (void** ptr : {&first_src, &second_src, &first_dst, &second_dst}) {
    HIP_CHECK(hipMalloc(ptr, kBytes));
    void* allocated = *ptr;
    cleanup.Add([allocated] { (void)hipFree(allocated); });
  }
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  HIP_CHECK(hipMemcpy(second_src, pattern.data(), kBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(first_dst, 0, kBytes));
  HIP_CHECK(hipMemset(second_dst, 0, kBytes));

  // A memset captured before the batch writes the first source, so the first copy only gives the
  // memset value if its node runs after the memset node.
  const hipExtent extent = make_hipExtent(kBytes, 1, 1);
  hipMemcpy3DBatchOp ops[2] = {
      PointerCopyOp(first_dst, hipMemLocationTypeDevice, first_src, hipMemLocationTypeDevice,
                    extent),
      PointerCopyOp(second_dst, hipMemLocationTypeDevice, second_src, hipMemLocationTypeDevice,
                    extent),
  };
  size_t fail_index = 0;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipMemsetAsync(first_src, 0x5a, kBytes, stream));
  const hipError_t status = hipMemcpy3DBatchAsync(2, ops, &fail_index, 0, stream);
  hipGraph_t graph = nullptr;
  const hipError_t end_status = hipStreamEndCapture(stream, &graph);
  if (graph != nullptr) {
    cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  }
  if (status == hipErrorNotSupported) {
    (void)hipGetLastError();
    HIP_SKIP_TEST("Batch 3D memcpy is not supported by this device/runtime path.");
  }
  HIP_CHECK(status);
  HIP_CHECK(end_status);
  REQUIRE(graph != nullptr);

  // The memset is the only root; the two batch nodes are memcpy nodes that depend on it alone.
  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  REQUIRE(num_nodes == 3);
  size_t num_roots = 0;
  HIP_CHECK(hipGraphGetRootNodes(graph, nullptr, &num_roots));
  REQUIRE(num_roots == 1);
  hipGraphNode_t root = nullptr;
  HIP_CHECK(hipGraphGetRootNodes(graph, &root, &num_roots));
  hipGraphNodeType root_type;
  HIP_CHECK(hipGraphNodeGetType(root, &root_type));
  REQUIRE(root_type == hipGraphNodeTypeMemset);
  size_t num_dependents = 0;
  HIP_CHECK(hipGraphNodeGetDependentNodes(root, nullptr, &num_dependents));
  REQUIRE(num_dependents == 2);
  hipGraphNode_t dependents[2] = {};
  HIP_CHECK(hipGraphNodeGetDependentNodes(root, dependents, &num_dependents));
  for (hipGraphNode_t node : dependents) {
    hipGraphNodeType node_type;
    HIP_CHECK(hipGraphNodeGetType(node, &node_type));
    REQUIRE(node_type == hipGraphNodeTypeMemcpy);
    size_t num_dependencies = 0;
    HIP_CHECK(hipGraphNodeGetDependencies(node, nullptr, &num_dependencies));
    REQUIRE(num_dependencies == 1);
  }

  // A launch runs the copies after the memset.
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  cleanup.Add([graph_exec] { (void)hipGraphExecDestroy(graph_exec); });
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  std::array<uint8_t, kBytes> first_out{};
  std::array<uint8_t, kBytes> second_out{};
  HIP_CHECK(hipMemcpy(first_out.data(), first_dst, kBytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(second_out.data(), second_dst, kBytes, hipMemcpyDeviceToHost));
  std::array<uint8_t, kBytes> memset_value{};
  memset_value.fill(0x5a);
  REQUIRE(first_out == memset_value);
  REQUIRE(second_out == pattern);
}

// @asserts: hipMemcpy3DBatchAsync - a DuringApiCall operation on a capturing stream returns hipErrorStreamCaptureUnsupported and invalidates the capture
HIP_TEST_CASE(Contract_MemBatchCopy3D_HipMemcpy3DBatchAsync_DuringApiCallOnCapturingStream_ReturnsCaptureUnsupportedAndInvalidates) {
  hip::contract::ContractCleanup cleanup;
  void* src = nullptr;
  void* dst = nullptr;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipMalloc(&src, kBytes));
  cleanup.Add([src] { (void)hipFree(src); });
  HIP_CHECK(hipMalloc(&dst, kBytes));
  cleanup.Add([dst] { (void)hipFree(dst); });
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  // A DuringApiCall source may be reused as soon as the call returns, so a graph launch could not
  // read it: the call fails and the capture can no longer be ended into a graph.
  HIP_CHECK(hipGetLastError());
  const hipExtent extent = make_hipExtent(kBytes, 1, 1);
  hipMemcpy3DBatchOp ops[1] = {
      PointerCopyOp(dst, hipMemLocationTypeDevice, src, hipMemLocationTypeDevice, extent),
  };
  ops[0].srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  size_t fail_index = 0;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  const hipError_t status = hipMemcpy3DBatchAsync(1, ops, &fail_index, 0, stream);
  hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
  HIP_CHECK(hipStreamIsCapturing(stream, &capture_status));
  hipGraph_t graph = nullptr;
  const hipError_t end_status = hipStreamEndCapture(stream, &graph);
  if (graph != nullptr) {
    cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  }
  (void)hipGetLastError();
  REQUIRE(status == hipErrorStreamCaptureUnsupported);
  REQUIRE(capture_status == hipStreamCaptureStatusInvalidated);
  REQUIRE(end_status == hipErrorStreamCaptureInvalidated);
  REQUIRE(graph == nullptr);
}
#endif  // HT_AMD
