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
constexpr size_t kWidth = 8;
constexpr size_t kHeight = 4;
constexpr size_t kDepth = 2;
constexpr size_t kByteCount = kWidth * kHeight * kDepth;

std::array<uint8_t, kByteCount> MakePattern(uint8_t seed) {
  std::array<uint8_t, kByteCount> pattern{};
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = static_cast<uint8_t>(seed + i);
  }
  return pattern;
}

int CurrentDevice() {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  return device;
}

int DeviceCount() {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  return count;
}

bool TryMalloc3D(hipPitchedPtr* device_ptr, hipExtent extent) {
  const hipError_t status = hipMalloc3D(device_ptr, extent);
  if (status == hipSuccess) {
    return true;
  }
  if (status == hipErrorOutOfMemory || status == hipErrorNotSupported) {
    return false;
  }
  HIP_CHECK(status);
  return false;
}
}  // namespace

// @asserts: hipMemcpyPeer - a same-device (degenerate) 1D peer copy transfers bytes like an ordinary device-to-device copy
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpyPeer_SelfDevice1D_CopiesBytes) {
  // A peer copy where the source and destination device are the same device is
  // a valid degenerate case: it must behave like an ordinary device-to-device
  // copy. This keeps the positive contract runnable on a single-GPU host.
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const auto src = MakePattern(0x11);
  std::array<uint8_t, kByteCount> dst{};

  int* device_src = nullptr;
  int* device_dst = nullptr;
  HIP_CHECK(hipMalloc(&device_src, kByteCount));
  cleanup.Add([device_src] { (void)hipFree(device_src); });
  HIP_CHECK(hipMalloc(&device_dst, kByteCount));
  cleanup.Add([device_dst] { (void)hipFree(device_dst); });
  HIP_CHECK(hipMemcpy(device_src, src.data(), kByteCount, hipMemcpyHostToDevice));

  HIP_CHECK(hipMemcpyPeer(device_dst, device, device_src, device, kByteCount));

  HIP_CHECK(hipMemcpy(dst.data(), device_dst, kByteCount, hipMemcpyDeviceToHost));
  REQUIRE(dst == src);
}

// @asserts: hipMemcpyPeerAsync - a same-device async 1D peer copy is complete and visible after the stream is synchronized
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpyPeerAsync_SelfDevice1DAsync_CopiesBytesAfterSync) {
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const auto src = MakePattern(0x22);
  std::array<uint8_t, kByteCount> dst{};

  int* device_src = nullptr;
  int* device_dst = nullptr;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipMalloc(&device_src, kByteCount));
  cleanup.Add([device_src] { (void)hipFree(device_src); });
  HIP_CHECK(hipMalloc(&device_dst, kByteCount));
  cleanup.Add([device_dst] { (void)hipFree(device_dst); });
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  HIP_CHECK(hipMemcpy(device_src, src.data(), kByteCount, hipMemcpyHostToDevice));

  // The async self-peer copy must complete and be visible after the stream is
  // synchronized.
  HIP_CHECK(hipMemcpyPeerAsync(device_dst, device, device_src, device, kByteCount, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipMemcpy(dst.data(), device_dst, kByteCount, hipMemcpyDeviceToHost));
  REQUIRE(dst == src);
}

// @asserts: hipMemcpy3DPeer - a same-device 3D peer copy round-trips a pitched extent like an ordinary same-device 3D copy
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpy3DPeer_SelfDevice3D_CopiesExtent) {
  // The 3D peer copy with matching source and destination device must round-trip
  // a pitched extent like an ordinary same-device 3D copy.
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const auto src = MakePattern(0x33);
  std::array<uint8_t, kByteCount> dst{};

  hipPitchedPtr device_src{};
  hipPitchedPtr device_dst{};
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  if (!TryMalloc3D(&device_src, extent)) {
    HIP_SKIP_TEST("hipMalloc3D is not supported by this device/runtime path.");
  }
  cleanup.Add([p0 = device_src.ptr] { (void)hipFree(p0); });
  if (!TryMalloc3D(&device_dst, extent)) {
    HIP_SKIP_TEST("hipMalloc3D is not supported by this device/runtime path.");
  }
  cleanup.Add([p0 = device_dst.ptr] { (void)hipFree(p0); });

  // Seed the source pitched allocation via a host->device 3D copy.
  hipMemcpy3DParms up{};
  up.srcPtr = make_hipPitchedPtr(const_cast<uint8_t*>(src.data()), kWidth, kWidth, kHeight);
  up.dstPtr = device_src;
  up.extent = extent;
  up.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&up));

  hipMemcpy3DPeerParms peer{};
  peer.srcPtr = device_src;
  peer.srcDevice = device;
  peer.dstPtr = device_dst;
  peer.dstDevice = device;
  peer.extent = extent;
  HIP_CHECK(hipMemcpy3DPeer(&peer));

  // Read the destination back and confirm the bytes survived the peer copy.
  hipMemcpy3DParms down{};
  down.srcPtr = device_dst;
  down.dstPtr = make_hipPitchedPtr(dst.data(), kWidth, kWidth, kHeight);
  down.extent = extent;
  down.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&down));

  REQUIRE(dst == src);
}

// @asserts: hipMemcpyPeerAsync - on a capturing stream the copy is recorded as a graph node rather than executed, and the node performs the copy on every graph launch
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpyPeerAsync_StreamCapture_IsRecordedNotExecuted) {
  // Work issued on a capturing stream must be recorded into the graph rather than
  // executed, and the recorded node must still do the copy on every launch.
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const auto src = MakePattern(0x55);
  const std::array<uint8_t, kByteCount> untouched{};
  std::array<uint8_t, kByteCount> dst{};

  uint8_t* device_src = nullptr;
  uint8_t* device_dst = nullptr;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipMalloc(&device_src, kByteCount));
  cleanup.Add([device_src] { (void)hipFree(device_src); });
  HIP_CHECK(hipMalloc(&device_dst, kByteCount));
  cleanup.Add([device_dst] { (void)hipFree(device_dst); });
  // Capture cannot be started on the null stream.
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  HIP_CHECK(hipMemcpy(device_src, src.data(), kByteCount, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(device_dst, 0, kByteCount));
  HIP_CHECK(hipDeviceSynchronize());

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipMemcpyPeerAsync(device_dst, device, device_src, device, kByteCount, stream));
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipDeviceSynchronize());

  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  REQUIRE(num_nodes == 1);

  hipGraphNode_t node = nullptr;
  size_t one = 1;
  HIP_CHECK(hipGraphGetNodes(graph, &node, &one));
  hipGraphNodeType node_type{};
  HIP_CHECK(hipGraphNodeGetType(node, &node_type));
  REQUIRE(node_type == hipGraphNodeTypeMemcpy);

  HIP_CHECK(hipMemcpy(dst.data(), device_dst, kByteCount, hipMemcpyDeviceToHost));
  REQUIRE(dst == untouched);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  cleanup.Add([graph_exec] { (void)hipGraphExecDestroy(graph_exec); });

  for (int launch = 0; launch < 2; ++launch) {
    HIP_CHECK(hipMemset(device_dst, 0, kByteCount));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    dst.fill(0);
    HIP_CHECK(hipMemcpy(dst.data(), device_dst, kByteCount, hipMemcpyDeviceToHost));
    INFO("graph launch #" << launch);
    REQUIRE(dst == src);
  }
}

// @asserts: hipMemcpyPeerAsync - a cross-device peer copy on a capturing stream is recorded as a graph node and copies across devices when the graph is launched
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpyPeerAsync_StreamCaptureCrossDevice_IsRecordedNotExecuted) {
  // The same contract with the operands on different devices, which is what a peer
  // copy exists for.
  hip::contract::ContractCleanup cleanup;
  if (DeviceCount() < 2) {
    HIP_SKIP_TEST("A cross-device peer copy needs at least two devices.");
  }
  const int entry_device = CurrentDevice();
  const int src_device = 0;
  const int dst_device = 1;
  const auto src = MakePattern(0x66);
  const std::array<uint8_t, kByteCount> untouched{};
  std::array<uint8_t, kByteCount> dst{};

  uint8_t* device_src = nullptr;
  uint8_t* device_dst = nullptr;
  hipStream_t stream = nullptr;

  cleanup.Add([entry_device] { (void)hipSetDevice(entry_device); });
  HIP_CHECK(hipSetDevice(src_device));
  HIP_CHECK(hipMalloc(&device_src, kByteCount));
  cleanup.Add([device_src] {
    (void)hipSetDevice(src_device);
    (void)hipFree(device_src);
  });
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  HIP_CHECK(hipMemcpy(device_src, src.data(), kByteCount, hipMemcpyHostToDevice));

  HIP_CHECK(hipSetDevice(dst_device));
  HIP_CHECK(hipMalloc(&device_dst, kByteCount));
  cleanup.Add([device_dst] {
    (void)hipSetDevice(dst_device);
    (void)hipFree(device_dst);
  });
  HIP_CHECK(hipMemset(device_dst, 0, kByteCount));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipSetDevice(src_device));
  HIP_CHECK(hipDeviceSynchronize());

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipMemcpyPeerAsync(device_dst, dst_device, device_src, src_device, kByteCount, stream));
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipDeviceSynchronize());

  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  REQUIRE(num_nodes == 1);

  HIP_CHECK(hipSetDevice(dst_device));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(dst.data(), device_dst, kByteCount, hipMemcpyDeviceToHost));
  REQUIRE(dst == untouched);

  HIP_CHECK(hipSetDevice(src_device));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  cleanup.Add([graph_exec] { (void)hipGraphExecDestroy(graph_exec); });
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipSetDevice(dst_device));
  HIP_CHECK(hipDeviceSynchronize());
  dst.fill(0);
  HIP_CHECK(hipMemcpy(dst.data(), device_dst, kByteCount, hipMemcpyDeviceToHost));
  REQUIRE(dst == src);
}

// @asserts: hipMemcpy3DPeerAsync - a same-device async 3D peer copy round-trips the extent once the stream is synchronized
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpy3DPeerAsync_SelfDevice3DAsync_CopiesExtentAfterSync) {
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const auto src = MakePattern(0x44);
  std::array<uint8_t, kByteCount> dst{};

  hipPitchedPtr device_src{};
  hipPitchedPtr device_dst{};
  hipStream_t stream = nullptr;
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  if (!TryMalloc3D(&device_src, extent)) {
    HIP_SKIP_TEST("hipMalloc3D is not supported by this device/runtime path.");
  }
  cleanup.Add([p0 = device_src.ptr] { (void)hipFree(p0); });
  if (!TryMalloc3D(&device_dst, extent)) {
    HIP_SKIP_TEST("hipMalloc3D is not supported by this device/runtime path.");
  }
  cleanup.Add([p0 = device_dst.ptr] { (void)hipFree(p0); });
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  hipMemcpy3DParms up{};
  up.srcPtr = make_hipPitchedPtr(const_cast<uint8_t*>(src.data()), kWidth, kWidth, kHeight);
  up.dstPtr = device_src;
  up.extent = extent;
  up.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&up));

  hipMemcpy3DPeerParms peer{};
  peer.srcPtr = device_src;
  peer.srcDevice = device;
  peer.dstPtr = device_dst;
  peer.dstDevice = device;
  peer.extent = extent;
  HIP_CHECK(hipMemcpy3DPeerAsync(&peer, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  hipMemcpy3DParms down{};
  down.srcPtr = device_dst;
  down.dstPtr = make_hipPitchedPtr(dst.data(), kWidth, kWidth, kHeight);
  down.extent = extent;
  down.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&down));

  REQUIRE(dst == src);
}

// @asserts: hipMemcpy3DPeerAsync - on a capturing stream the 3D peer copy is recorded as a graph node rather than executed, and the node performs the copy when the graph is launched
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpy3DPeerAsync_StreamCapture_IsRecordedNotExecuted) {
  // The 3D peer copy must honour stream capture the same way the 1D one does.
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const auto src = MakePattern(0x77);
  const std::array<uint8_t, kByteCount> untouched{};
  std::array<uint8_t, kByteCount> dst{};

  hipPitchedPtr device_src{};
  hipPitchedPtr device_dst{};
  hipStream_t stream = nullptr;
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  if (!TryMalloc3D(&device_src, extent)) {
    HIP_SKIP_TEST("hipMalloc3D is not supported by this device/runtime path.");
  }
  cleanup.Add([p0 = device_src.ptr] { (void)hipFree(p0); });
  if (!TryMalloc3D(&device_dst, extent)) {
    HIP_SKIP_TEST("hipMalloc3D is not supported by this device/runtime path.");
  }
  cleanup.Add([p0 = device_dst.ptr] { (void)hipFree(p0); });
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  // Seed the source, and zero the destination so an eager copy is detectable.
  hipMemcpy3DParms up{};
  up.srcPtr = make_hipPitchedPtr(const_cast<uint8_t*>(src.data()), kWidth, kWidth, kHeight);
  up.dstPtr = device_src;
  up.extent = extent;
  up.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&up));

  hipMemcpy3DParms zero{};
  zero.srcPtr = make_hipPitchedPtr(const_cast<uint8_t*>(untouched.data()), kWidth, kWidth, kHeight);
  zero.dstPtr = device_dst;
  zero.extent = extent;
  zero.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&zero));
  HIP_CHECK(hipDeviceSynchronize());

  hipMemcpy3DPeerParms peer{};
  peer.srcPtr = device_src;
  peer.srcDevice = device;
  peer.dstPtr = device_dst;
  peer.dstDevice = device;
  peer.extent = extent;

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  HIP_CHECK(hipMemcpy3DPeerAsync(&peer, stream));
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  cleanup.Add([graph] { (void)hipGraphDestroy(graph); });
  HIP_CHECK(hipDeviceSynchronize());

  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  REQUIRE(num_nodes == 1);

  hipMemcpy3DParms down{};
  down.srcPtr = device_dst;
  down.dstPtr = make_hipPitchedPtr(dst.data(), kWidth, kWidth, kHeight);
  down.extent = extent;
  down.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&down));
  REQUIRE(dst == untouched);

  // Launching the graph must perform the copy.
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  cleanup.Add([graph_exec] { (void)hipGraphExecDestroy(graph_exec); });
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  dst.fill(0);
  HIP_CHECK(hipMemcpy3D(&down));
  REQUIRE(dst == src);
}

// @asserts: hipMemcpyPeer - rejects an out-of-range device ordinal and leaves a matching sticky last error that clears once consumed
HIP_TEST_CASE(Contract_PeerCopy_HipMemcpyPeer_InvalidDevice_IsRejected) {
  // A peer copy naming an out-of-range device ordinal must not silently succeed.
  // The exact error code is backend-specific, so only a non-success status is
  // required. Buffers are valid so the rejection is attributable to the device
  // ordinal rather than a null pointer.
  hip::contract::ContractCleanup cleanup;
  const int device = CurrentDevice();
  const int invalid_device = DeviceCount();  // one past the last valid ordinal

  int* device_src = nullptr;
  int* device_dst = nullptr;
  HIP_CHECK(hipMalloc(&device_src, kByteCount));
  cleanup.Add([device_src] { (void)hipFree(device_src); });
  HIP_CHECK(hipMalloc(&device_dst, kByteCount));
  cleanup.Add([device_dst] { (void)hipFree(device_dst); });

  HIP_CHECK(hipGetLastError());
  const hipError_t status =
      hipMemcpyPeer(device_dst, device, device_src, invalid_device, kByteCount);
  REQUIRE(status != hipSuccess);
  // The rejected copy sets a sticky last error matching the returned status;
  // consume it, then confirm the error state is clear.
  HIP_CHECK_ERROR(hipGetLastError(), status);
  HIP_CHECK(hipGetLastError());
}
