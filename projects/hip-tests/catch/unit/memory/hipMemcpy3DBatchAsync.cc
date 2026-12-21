/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>
#include <resource_guards.hh>
#include "batch_source_lifetime_common.hh"
#include "stream_copy_gate.hh"

namespace {
hipMemcpy3DBatchOp MakePointerToPointerOp(void* source, void* destination, hipExtent extent) {
  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = source;
  op.dst.type = hipMemcpyOperandTypePointer;
  op.dst.op.ptr.ptr = destination;
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;
  return op;
}

hipMemcpy3DBatchOp MakeArrayToArrayOp(hipArray_t source, hipArray_t destination, hipExtent extent) {
  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypeArray;
  op.src.op.array.array = source;
  op.dst.type = hipMemcpyOperandTypeArray;
  op.dst.op.array.array = destination;
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;
  return op;
}
}  // namespace

/**
 * @addtogroup hipMemcpy3DBatchAsync hipMemcpy3DBatchAsync
 * @{
 * @ingroup MemoryTest
 * `hipError_t hipMemcpy3DBatchAsync(size_t numOps, hipMemcpy3DBatchOp* opList,
 * size_t* failIdx, unsigned long long flags, hipStream_t stream)`
 */

/**
 * Test Description
 * ------------------------
 * - A pointer-to-pointer copy of a 4x3x2 uint32 volume whose extent width counts bytes, with
 *   tightly packed layers or with source and destination layer heights of 4 and 5 rows: after
 *   stream sync, the destination layers match the source layers and the destination layer padding
 *   is unchanged.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_PointerToPointer_MatchesSourceAfterSync) {
  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  const size_t layer_padding = GENERATE(0, 1);
  INFO("layer_padding: " << layer_padding);
  const size_t source_layer_height = kHeight + layer_padding;
  const size_t destination_layer_height = kHeight + 2 * layer_padding;
  const size_t source_count = kWidth * source_layer_height * kDepth;
  const size_t destination_count = kWidth * destination_layer_height * kDepth;
  const size_t source_bytes = source_count * sizeof(uint32_t);
  const size_t destination_bytes = destination_count * sizeof(uint32_t);
  std::vector<uint32_t> pattern(source_count);
  for (uint32_t i = 0; i < source_count; ++i) {
    pattern[i] = 0x11000000u + i;
  }
  std::vector<uint32_t> expected(destination_count, 0xFFFFFFFFu);
  for (size_t z = 0; z < kDepth; ++z) {
    std::copy_n(pattern.begin() + z * kWidth * source_layer_height, kWidth * kHeight,
                expected.begin() + z * kWidth * destination_layer_height);
  }
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint32_t> source(LinearAllocs::hipMalloc, source_bytes);
  LinearAllocGuard<uint32_t> destination(LinearAllocs::hipMalloc, destination_bytes);
  HIP_CHECK(hipMemcpy(source.ptr(), pattern.data(), source_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(destination.ptr(), 0xFF, destination_bytes));

  hipMemcpy3DBatchOp op = MakePointerToPointerOp(
      source.ptr(), destination.ptr(), make_hipExtent(kWidth * sizeof(uint32_t), kHeight, kDepth));
  op.src.op.ptr.layerHeight = source_layer_height;
  op.dst.op.ptr.layerHeight = destination_layer_height;

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint32_t> copied(destination_count);
  HIP_CHECK(hipMemcpy(copied.data(), destination.ptr(), destination_bytes, hipMemcpyDeviceToHost));
  REQUIRE(copied == expected);
}

/**
 * Test Description
 * ------------------------
 * - A pointer-to-array copy of a 4x3x2 uint32 volume whose extent width counts array elements:
 *   after stream sync, the array matches the source.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_PointerToArray_MatchesSourceAfterSync) {
  CHECK_IMAGE_SUPPORT

  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  constexpr size_t kElementCount = kWidth * kHeight * kDepth;
  constexpr size_t kRowBytes = kWidth * sizeof(uint32_t);
  constexpr size_t kVolumeBytes = kElementCount * sizeof(uint32_t);
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  std::vector<uint32_t> pattern(kElementCount);
  for (uint32_t i = 0; i < kElementCount; ++i) {
    pattern[i] = 0x11000000u + i;
  }
  const std::vector<uint32_t> untouched(kElementCount, 0xFFFFFFFFu);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint32_t> source(LinearAllocs::hipMalloc, kVolumeBytes);
  ArrayAllocGuard<uint32_t> destination(extent);
  HIP_CHECK(hipMemcpy(source.ptr(), pattern.data(), kVolumeBytes, hipMemcpyHostToDevice));
  hipMemcpy3DParms fill{};
  fill.srcPtr =
      make_hipPitchedPtr(const_cast<uint32_t*>(untouched.data()), kRowBytes, kRowBytes, kHeight);
  fill.dstArray = destination.ptr();
  fill.extent = extent;
  fill.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&fill));

  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = source.ptr();
  op.dst.type = hipMemcpyOperandTypeArray;
  op.dst.op.array.array = destination.ptr();
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint32_t> copied(kElementCount);
  hipMemcpy3DParms read{};
  read.srcArray = destination.ptr();
  read.dstPtr = make_hipPitchedPtr(copied.data(), kRowBytes, kRowBytes, kHeight);
  read.extent = extent;
  read.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&read));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - An array-to-pointer copy of a 4x3x2 uint32 volume whose extent width counts array elements:
 *   after stream sync, the destination matches the array.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_ArrayToPointer_MatchesSourceAfterSync) {
  CHECK_IMAGE_SUPPORT

  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  constexpr size_t kElementCount = kWidth * kHeight * kDepth;
  constexpr size_t kRowBytes = kWidth * sizeof(uint32_t);
  constexpr size_t kVolumeBytes = kElementCount * sizeof(uint32_t);
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  std::vector<uint32_t> pattern(kElementCount);
  for (uint32_t i = 0; i < kElementCount; ++i) {
    pattern[i] = 0x11000000u + i;
  }
  StreamGuard stream(Streams::created);
  ArrayAllocGuard<uint32_t> source(extent);
  LinearAllocGuard<uint32_t> destination(LinearAllocs::hipMalloc, kVolumeBytes);
  hipMemcpy3DParms fill{};
  fill.srcPtr = make_hipPitchedPtr(pattern.data(), kRowBytes, kRowBytes, kHeight);
  fill.dstArray = source.ptr();
  fill.extent = extent;
  fill.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&fill));
  HIP_CHECK(hipMemset(destination.ptr(), 0xFF, kVolumeBytes));

  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypeArray;
  op.src.op.array.array = source.ptr();
  op.dst.type = hipMemcpyOperandTypePointer;
  op.dst.op.ptr.ptr = destination.ptr();
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint32_t> copied(kElementCount);
  HIP_CHECK(hipMemcpy(copied.data(), destination.ptr(), kVolumeBytes, hipMemcpyDeviceToHost));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - An array-to-array copy of a 4x3x2 uint32 volume whose extent width counts array elements:
 *   after stream sync, the destination array matches the source array.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_ArrayToArray_MatchesSourceAfterSync) {
  CHECK_IMAGE_SUPPORT

  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  constexpr size_t kElementCount = kWidth * kHeight * kDepth;
  constexpr size_t kRowBytes = kWidth * sizeof(uint32_t);
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  std::vector<uint32_t> pattern(kElementCount);
  for (uint32_t i = 0; i < kElementCount; ++i) {
    pattern[i] = 0x11000000u + i;
  }
  const std::vector<uint32_t> untouched(kElementCount, 0xFFFFFFFFu);
  StreamGuard stream(Streams::created);
  ArrayAllocGuard<uint32_t> source(extent);
  ArrayAllocGuard<uint32_t> destination(extent);
  hipMemcpy3DParms fill_source{};
  fill_source.srcPtr = make_hipPitchedPtr(pattern.data(), kRowBytes, kRowBytes, kHeight);
  fill_source.dstArray = source.ptr();
  fill_source.extent = extent;
  fill_source.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&fill_source));
  hipMemcpy3DParms fill_destination{};
  fill_destination.srcPtr =
      make_hipPitchedPtr(const_cast<uint32_t*>(untouched.data()), kRowBytes, kRowBytes, kHeight);
  fill_destination.dstArray = destination.ptr();
  fill_destination.extent = extent;
  fill_destination.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&fill_destination));

  hipMemcpy3DBatchOp op = MakeArrayToArrayOp(source.ptr(), destination.ptr(), extent);

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint32_t> copied(kElementCount);
  hipMemcpy3DParms read{};
  read.srcArray = destination.ptr();
  read.dstPtr = make_hipPitchedPtr(copied.data(), kRowBytes, kRowBytes, kHeight);
  read.extent = extent;
  read.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&read));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - Two copies in one batch, from a buffer of each linear allocation kind to device memory and from
 *   device memory to a buffer of the same kind: after stream sync, both destinations match the
 *   source pattern.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_AllocationKinds_MatchesSourceAfterSync) {
  const auto allocation =
      GENERATE(LinearAllocs::malloc, LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc,
               LinearAllocs::hipMallocManaged, LinearAllocs::hipMalloc);
  INFO("allocation: " << to_string(allocation));
  if (allocation == LinearAllocs::mallocAndRegister) {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    int host_register = 0;
    HIP_CHECK(
        hipDeviceGetAttribute(&host_register, hipDeviceAttributeHostRegisterSupported, device));
    if (host_register == 0) {
      HIP_SKIP_TEST(HipTest::SkipReason::kHostPinnedMemoryUnsupported);
    }
  }
  if (allocation == LinearAllocs::hipMallocManaged) {
    CHECK_MANAGED_MEMORY_SUPPORT
  }

  const std::vector<uint8_t> pattern = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
                                        0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE, 0x0F};
  const std::vector<uint8_t> untouched(pattern.size(), 0xFF);
  const hipExtent extent = make_hipExtent(4, 2, 2);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(allocation, pattern.size());
  LinearAllocGuard<uint8_t> device_destination(LinearAllocs::hipMalloc, pattern.size());
  LinearAllocGuard<uint8_t> device_source(LinearAllocs::hipMalloc, pattern.size());
  LinearAllocGuard<uint8_t> destination(allocation, pattern.size());
  uint8_t* const source_ptr =
      allocation == LinearAllocs::hipMalloc ? source.ptr() : source.host_ptr();
  uint8_t* const destination_ptr =
      allocation == LinearAllocs::hipMalloc ? destination.ptr() : destination.host_ptr();
  HIP_CHECK(hipMemcpy(source_ptr, pattern.data(), pattern.size(), hipMemcpyDefault));
  HIP_CHECK(hipMemcpy(destination_ptr, untouched.data(), pattern.size(), hipMemcpyDefault));
  HIP_CHECK(hipMemcpy(device_source.ptr(), pattern.data(), pattern.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(device_destination.ptr(), 0xFF, pattern.size()));

  hipMemcpy3DBatchOp ops[] = {
      MakePointerToPointerOp(source_ptr, device_destination.ptr(), extent),
      MakePointerToPointerOp(device_source.ptr(), destination_ptr, extent)};

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(2, ops, &fail_idx, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint8_t> device_copied(pattern.size());
  std::vector<uint8_t> copied(pattern.size());
  HIP_CHECK(hipMemcpy(device_copied.data(), device_destination.ptr(), pattern.size(),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(copied.data(), destination_ptr, pattern.size(), hipMemcpyDefault));
  REQUIRE(device_copied == pattern);
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A tight copy from device 1 memory to device 0 memory on a device 0 stream, with device 0 peer
 *   access to device 1 enabled, for a 7-byte width and a DWORD-aligned 16-byte width: after stream
 *   sync, the destination matches the source.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 * - Multi-device
 * - Peer access supported
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_PeerDeviceCopy_MatchesSourceAfterSync) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  constexpr int kDestinationDevice = 0;
  constexpr int kSourceDevice = 1;
  int can_access_peer = 0;
  HIP_CHECK(hipDeviceCanAccessPeer(&can_access_peer, kDestinationDevice, kSourceDevice));
  if (can_access_peer == 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
  }

  const size_t width = GENERATE(7, 16);
  INFO("width: " << width);
  constexpr size_t kHeight = 5;
  constexpr size_t kDepth = 3;
  const size_t kVolumeBytes = width * kHeight * kDepth;
  constexpr int kUntouched = 0xFF;

  int original_device = 0;
  HIP_CHECK(hipGetDevice(&original_device));
  HIP_CHECK(hipSetDevice(kDestinationDevice));
  const hipError_t enable_status = hipDeviceEnablePeerAccess(kSourceDevice, 0);
  if (enable_status != hipErrorPeerAccessAlreadyEnabled) {
    HIP_CHECK(enable_status);
  }
  static_cast<void>(hipGetLastError());

  std::vector<uint8_t> pattern(kVolumeBytes);
  for (size_t byte = 0; byte < kVolumeBytes; ++byte) {
    pattern[byte] = static_cast<uint8_t>(0x21 + byte);
  }

  std::vector<uint8_t> copied(kVolumeBytes);
  {
    HIP_CHECK(hipSetDevice(kSourceDevice));
    LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kVolumeBytes);
    HIP_CHECK(hipMemcpy(source.ptr(), pattern.data(), kVolumeBytes, hipMemcpyHostToDevice));

    HIP_CHECK(hipSetDevice(kDestinationDevice));
    LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kVolumeBytes);
    HIP_CHECK(hipMemset(destination.ptr(), kUntouched, kVolumeBytes));
    StreamGuard stream(Streams::created);

    hipMemcpy3DBatchOp op = MakePointerToPointerOp(source.ptr(), destination.ptr(),
                                                   make_hipExtent(width, kHeight, kDepth));

    HIP_CHECK(hipStreamSynchronize(stream.stream()));
    HIP_CHECK(hipGetLastError());
    size_t fail_idx = 0;
    HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
    HIP_CHECK(hipMemcpy(copied.data(), destination.ptr(), kVolumeBytes, hipMemcpyDeviceToHost));
  }
  if (enable_status == hipSuccess) {
    HIP_CHECK(hipDeviceDisablePeerAccess(kSourceDevice));
  }
  HIP_CHECK(hipSetDevice(original_device));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - On the null stream and on a created stream, with the stream blocked, copies that write the
 *   batch sources are queued before the batch and copies that read the batch destinations are
 *   queued after it. After unblocking and stream sync, the later copies hold the values the earlier
 *   copies wrote.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_Stream_OrdersBatchBetweenPriorAndLaterWork) {
  const auto stream_type = GENERATE(Streams::nullstream, Streams::created);
  const std::vector<uint8_t> first_pattern = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87};
  const std::vector<uint8_t> second_pattern = {0x90, 0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07};
  const hipExtent extent = make_hipExtent(4, 2, 1);
  StreamGuard stream(stream_type);
  LinearAllocGuard<uint8_t> first_produced(LinearAllocs::hipMalloc, first_pattern.size());
  LinearAllocGuard<uint8_t> second_produced(LinearAllocs::hipMalloc, second_pattern.size());
  LinearAllocGuard<uint8_t> first_source(LinearAllocs::hipMalloc, first_pattern.size());
  LinearAllocGuard<uint8_t> second_source(LinearAllocs::hipMalloc, second_pattern.size());
  LinearAllocGuard<uint8_t> first_destination(LinearAllocs::hipMalloc, first_pattern.size());
  LinearAllocGuard<uint8_t> second_destination(LinearAllocs::hipMalloc, second_pattern.size());
  LinearAllocGuard<uint8_t> first_witness(LinearAllocs::hipMalloc, first_pattern.size());
  LinearAllocGuard<uint8_t> second_witness(LinearAllocs::hipMalloc, second_pattern.size());
  HIP_CHECK(hipMemcpy(first_produced.ptr(), first_pattern.data(), first_pattern.size(),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(second_produced.ptr(), second_pattern.data(), second_pattern.size(),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(first_source.ptr(), 0x11, first_pattern.size()));
  HIP_CHECK(hipMemset(second_source.ptr(), 0x11, second_pattern.size()));
  HIP_CHECK(hipMemset(first_witness.ptr(), 0x33, first_pattern.size()));
  HIP_CHECK(hipMemset(second_witness.ptr(), 0x33, second_pattern.size()));

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  // Holding the stream makes a batch that skips stream order read the sources before the
  // producing copies run, instead of relying on those copies finishing first by chance.
  HipTest::BlockingContext blocker{stream.stream()};
  blocker.block_stream();
  HIP_CHECK(hipMemcpyAsync(first_source.ptr(), first_produced.ptr(), first_pattern.size(),
                           hipMemcpyDeviceToDevice, stream.stream()));
  HIP_CHECK(hipMemcpyAsync(second_source.ptr(), second_produced.ptr(), second_pattern.size(),
                           hipMemcpyDeviceToDevice, stream.stream()));

  hipMemcpy3DBatchOp ops[] = {
      MakePointerToPointerOp(first_source.ptr(), first_destination.ptr(), extent),
      MakePointerToPointerOp(second_source.ptr(), second_destination.ptr(), extent)};
  size_t fail_idx = 0;
  const hipError_t batch_status = hipMemcpy3DBatchAsync(2, ops, &fail_idx, 0, stream.stream());
  HIP_CHECK(hipMemcpyAsync(first_witness.ptr(), first_destination.ptr(), first_pattern.size(),
                           hipMemcpyDeviceToDevice, stream.stream()));
  HIP_CHECK(hipMemcpyAsync(second_witness.ptr(), second_destination.ptr(), second_pattern.size(),
                           hipMemcpyDeviceToDevice, stream.stream()));
  blocker.unblock_stream();
  HIP_CHECK(batch_status);
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint8_t> first_copied(first_pattern.size());
  std::vector<uint8_t> second_copied(second_pattern.size());
  HIP_CHECK(hipMemcpy(first_copied.data(), first_witness.ptr(), first_pattern.size(),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(second_copied.data(), second_witness.ptr(), second_pattern.size(),
                      hipMemcpyDeviceToHost));
  REQUIRE(first_copied == first_pattern);
  REQUIRE(second_copied == second_pattern);
}

/**
 * Test Description
 * ------------------------
 * - A copy between two pinned host buffers or two pageable host buffers: the destination matches
 *   the source when hipMemcpy3DBatchAsync returns, before any stream sync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_HostToHost_IsVisibleOnReturn) {
  const auto host_allocation = GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::malloc);
  const std::vector<uint8_t> pattern = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87};
  const hipExtent extent = make_hipExtent(4, 2, 1);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(host_allocation, pattern.size());
  LinearAllocGuard<uint8_t> destination(host_allocation, pattern.size());
  std::copy(pattern.begin(), pattern.end(), source.host_ptr());
  std::fill_n(destination.host_ptr(), pattern.size(), static_cast<uint8_t>(0xFF));

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  hipMemcpy3DBatchOp op = MakePointerToPointerOp(source.host_ptr(), destination.host_ptr(), extent);
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  const std::vector<uint8_t> copied(destination.host_ptr(),
                                    destination.host_ptr() + pattern.size());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A pageable host to device copy with srcAccessOrder Any, with the source unchanged until after
 *   stream sync: after stream sync, the destination matches the source.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_Any_MatchesSourceAfterSync) {
  const std::vector<uint8_t> pattern = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87};
  const hipExtent extent = make_hipExtent(4, 2, 1);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::malloc, pattern.size());
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, pattern.size());
  std::copy(pattern.begin(), pattern.end(), source.host_ptr());
  HIP_CHECK(hipMemset(destination.ptr(), 0xFF, pattern.size()));

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  hipMemcpy3DBatchOp op = MakePointerToPointerOp(source.host_ptr(), destination.ptr(), extent);
  op.srcAccessOrder = hipMemcpySrcAccessOrderAny;
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint8_t> copied(pattern.size());
  HIP_CHECK(hipMemcpy(copied.data(), destination.ptr(), pattern.size(), hipMemcpyDeviceToHost));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A copy from a stack array to device memory with srcAccessOrder DuringApiCall, followed by an
 *   overwrite of the stack array right after the call returns: after stream sync, the destination
 *   holds the values from before the overwrite.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_IgnoresSourceWritesAfterReturn) {
  const std::vector<uint8_t> pattern = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87};
  uint8_t source[8];
  const hipExtent extent = make_hipExtent(4, 2, 1);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, pattern.size());
  std::copy(pattern.begin(), pattern.end(), source);
  HIP_CHECK(hipMemset(destination.ptr(), 0xFF, pattern.size()));

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  hipMemcpy3DBatchOp op = MakePointerToPointerOp(source, destination.ptr(), extent);
  op.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  size_t fail_idx = 0;
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()));
  std::fill_n(source, pattern.size(), static_cast<uint8_t>(0xAB));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint8_t> copied(pattern.size());
  HIP_CHECK(hipMemcpy(copied.data(), destination.ptr(), pattern.size(), hipMemcpyDeviceToHost));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A batch whose flags argument is 1 instead of 0 returns hipErrorInvalidValue and sets failIdx to
 *   SIZE_MAX.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_NonZeroFlags_SetsFailIdxToSizeMax) {
  constexpr size_t kCopyBytes = 256;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kCopyBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kCopyBytes);

  hipMemcpy3DBatchOp op =
      MakePointerToPointerOp(source.ptr(), destination.ptr(), make_hipExtent(kCopyBytes, 1, 1));

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 1, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == SIZE_MAX);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A batch with a count of 1 and a null operation list returns hipErrorInvalidValue and sets
 *   failIdx to SIZE_MAX.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_NullOpList_SetsFailIdxToSizeMax) {
  StreamGuard stream(Streams::created);

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(1, nullptr, &fail_idx, 0, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == SIZE_MAX);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A two-operation batch whose second operation has srcAccessOrder Invalid returns
 *   hipErrorInvalidValue and sets failIdx to 1.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_InvalidSrcAccessOrder_ReportsThatOp) {
  constexpr size_t kCopyBytes = 256;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source_0(LinearAllocs::hipMalloc, kCopyBytes);
  LinearAllocGuard<uint8_t> destination_0(LinearAllocs::hipMalloc, kCopyBytes);
  LinearAllocGuard<uint8_t> source_1(LinearAllocs::hipMalloc, kCopyBytes);
  LinearAllocGuard<uint8_t> destination_1(LinearAllocs::hipMalloc, kCopyBytes);
  const hipExtent extent = make_hipExtent(kCopyBytes, 1, 1);

  hipMemcpy3DBatchOp ops[] = {MakePointerToPointerOp(source_0.ptr(), destination_0.ptr(), extent),
                              MakePointerToPointerOp(source_1.ptr(), destination_1.ptr(), extent)};
  ops[1].srcAccessOrder = hipMemcpySrcAccessOrderInvalid;

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(2, ops, &fail_idx, 0, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == 1);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A two-operation batch whose second operation has a zero width, height, or depth returns
 *   hipErrorInvalidValue and sets failIdx to 1.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_ZeroExtent_IsRejected) {
  const int zero_axis = GENERATE(0, 1, 2);
  constexpr size_t kBytes = 16;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);

  hipMemcpy3DBatchOp ops[2]{};
  ops[0] = MakePointerToPointerOp(source.ptr(), destination.ptr(), make_hipExtent(4, 2, 2));
  ops[1] = ops[0];
  if (zero_axis == 0) {
    ops[1].extent.width = 0;
  } else if (zero_axis == 1) {
    ops[1].extent.height = 0;
  } else {
    ops[1].extent.depth = 0;
  }

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(2, ops, &fail_idx, 0, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == 1);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A copy of width 4 with a source or destination rowLength of 3 returns hipErrorInvalidValue and
 *   sets failIdx to 0.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_RowLengthShorterThanWidth_IsRejected) {
  constexpr size_t kBytes = 256;
  constexpr size_t kShortRowLength = 3;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);

  hipMemcpy3DBatchOp op =
      MakePointerToPointerOp(source.ptr(), destination.ptr(), make_hipExtent(4, 2, 1));
  SECTION("Source rowLength") { op.src.op.ptr.rowLength = kShortRowLength; }
  SECTION("Destination rowLength") { op.dst.op.ptr.rowLength = kShortRowLength; }

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 7;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == 0);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A copy of height 3 with a source or destination layerHeight of 2 returns hipErrorInvalidValue
 *   and sets failIdx to 0.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_LayerHeightShorterThanHeight_IsRejected) {
  constexpr size_t kBytes = 256;
  constexpr size_t kShortLayerHeight = 2;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);

  hipMemcpy3DBatchOp op =
      MakePointerToPointerOp(source.ptr(), destination.ptr(), make_hipExtent(4, 3, 2));
  SECTION("Source layerHeight") { op.src.op.ptr.layerHeight = kShortLayerHeight; }
  SECTION("Destination layerHeight") { op.dst.op.ptr.layerHeight = kShortLayerHeight; }

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 7;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == 0);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A copy from a uint8 array to a uint32 array returns hipErrorInvalidValue and sets failIdx to 0.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_MismatchedArrayElementSize_ReportsThatOp) {
  CHECK_IMAGE_SUPPORT

  const hipExtent extent = make_hipExtent(4, 2, 1);
  StreamGuard stream(Streams::created);
  ArrayAllocGuard<uint8_t> source(extent);
  ArrayAllocGuard<uint32_t> destination(extent);

  hipMemcpy3DBatchOp op = MakeArrayToArrayOp(source.ptr(), destination.ptr(), extent);

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 7;
  HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream()),
                  hipErrorInvalidValue);
  REQUIRE(fail_idx == 0);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A copy from an 8192-byte malloc buffer whose first 4096 bytes are registered returns
 *   hipErrorInvalidValue.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_PartiallyRegisteredHostSource_IsRejected) {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  int host_register = 0;
  HIP_CHECK(
      hipDeviceGetAttribute(&host_register, hipDeviceAttributeHostRegisterSupported, device));
  if (host_register == 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kHostPinnedMemoryUnsupported);
  }

  constexpr size_t kRegisteredBytes = 4096;
  constexpr size_t kSourceBytes = 2 * kRegisteredBytes;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::malloc, kSourceBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kSourceBytes);
  std::fill_n(source.host_ptr(), kSourceBytes, static_cast<uint8_t>(0x5A));
  HIP_CHECK(hipHostRegister(source.host_ptr(), kRegisteredBytes, hipHostRegisterDefault));

  hipMemcpy3DBatchOp op = MakePointerToPointerOp(source.host_ptr(), destination.ptr(),
                                                 make_hipExtent(kSourceBytes, 1, 1));

  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGetLastError());
  size_t fail_idx = 0;
  const hipError_t status = hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipHostUnregister(source.host_ptr()));
  static_cast<void>(hipGetLastError());
  REQUIRE(status == hipErrorInvalidValue);
}


/**
 * Test Description
 * ------------------------
 * - DuringApiCall snapshots only the requested rows and layers of pageable,
 *   registered and pinned interior pointers, even while the stream is blocked.
 *   Pointer and array destinations retain all surrounding padding.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_StridesAndDeferredDispatch) {
  const auto allocation =
      GENERATE(LinearAllocs::malloc, LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  HipTest::requireBatchAllocationSupport(allocation);
  const bool to_array = GENERATE(false, true);
  if (to_array) {
    CHECK_IMAGE_SUPPORT
  }
  constexpr size_t kWidth = 7;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  constexpr size_t kSourcePrefix = 17;
  constexpr size_t kSourceRow = 16;
  constexpr size_t kSourceHeight = 5;
  const size_t destination_prefix = to_array ? 0 : 11;
  const size_t destination_row = to_array ? 11 : 19;
  const size_t destination_height = to_array ? 5 : 6;
  const size_t destination_depth = to_array ? 3 : kDepth;
  const size_t destination_size = destination_prefix +
                                  destination_row * destination_height * destination_depth +
                                  (to_array ? 0 : 13);
  LinearAllocGuard<uint8_t> source(allocation, kSourcePrefix + kSourceRow * kSourceHeight * kDepth);
  std::fill_n(source.host_ptr(), kSourcePrefix + kSourceRow * kSourceHeight * kDepth,
              uint8_t{0xAB});
  std::vector<uint8_t> expected(destination_size, 0xF8);
  for (size_t z = 0; z < kDepth; ++z) {
    for (size_t y = 0; y < kHeight; ++y) {
      for (size_t x = 0; x < kWidth; ++x) {
        const uint8_t value = 7 + z * 50 + y * 10 + x;
        source.host_ptr()[kSourcePrefix + (z * kSourceHeight + y) * kSourceRow + x] = value;
        const size_t dst =
            destination_prefix +
            ((z + (to_array ? 1 : 0)) * destination_height + y + (to_array ? 1 : 0)) *
                destination_row +
            x + (to_array ? 2 : 0);
        expected[dst] = value;
      }
    }
  }
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, destination_size);
  HIP_CHECK(hipMemset(destination.ptr(), 0xF8, destination_size));
  hipArray_t array = nullptr;
  if (to_array) {
    auto channel = hipCreateChannelDesc<uint8_t>();
    HIP_CHECK(hipMalloc3DArray(
        &array, &channel, make_hipExtent(destination_row, destination_height, destination_depth),
        0));
    std::vector<uint8_t> poison(destination_size, 0xF8);
    hipMemcpy3DParms seed{};
    seed.srcPtr =
        make_hipPitchedPtr(poison.data(), destination_row, destination_row, destination_height);
    seed.dstArray = array;
    seed.extent = make_hipExtent(destination_row, destination_height, destination_depth);
    seed.kind = hipMemcpyHostToDevice;
    HIP_CHECK(hipMemcpy3D(&seed));
  }
  HIP_CHECK(hipDeviceSynchronize());
  const bool device_alias = allocation == LinearAllocs::mallocAndRegister && GENERATE(false, true);
  auto* src_ptr = (device_alias ? source.ptr() : source.host_ptr()) + kSourcePrefix;
  auto op = MakePointerToPointerOp(src_ptr, destination.ptr() + destination_prefix,
                                   make_hipExtent(kWidth, kHeight, kDepth));
  op.src.op.ptr.rowLength = kSourceRow;
  op.src.op.ptr.layerHeight = kSourceHeight;
  op.dst.op.ptr.rowLength = destination_row;
  op.dst.op.ptr.layerHeight = destination_height;
  op.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  if (to_array) {
    op.dst = {};
    op.dst.type = hipMemcpyOperandTypeArray;
    op.dst.op.array.array = array;
    op.dst.op.array.offset = {2, 1, 1};
  }
  HipTest::StreamCopyGate gate(stream.stream());
  size_t fail_idx = 0;
  const hipError_t result = hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream());
  std::fill_n(source.host_ptr(), kSourcePrefix + kSourceRow * kSourceHeight * kDepth,
              uint8_t{0xAB});
  gate.release();
  HIP_CHECK(result);
  REQUIRE_FALSE(gate.timed_out());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> actual(destination_size);
  if (to_array) {
    hipMemcpy3DParms read{};
    read.srcArray = array;
    read.dstPtr =
        make_hipPitchedPtr(actual.data(), destination_row, destination_row, destination_height);
    read.extent = make_hipExtent(destination_row, destination_height, destination_depth);
    read.kind = hipMemcpyDeviceToHost;
    HIP_CHECK(hipMemcpy3D(&read));
    HIP_CHECK(hipFreeArray(array));
  } else {
    HIP_CHECK(hipMemcpy(actual.data(), destination.ptr(), actual.size(), hipMemcpyDeviceToHost));
  }
  REQUIRE(actual == expected);
}


/**
 * Test Description
 * ------------------------
 * - DuringApiCall packs 1D array layers with independent source row/layer
 *   strides and preserves every destination texel outside the cropped copy.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_LayeredSourceStrides) {
  CHECK_IMAGE_SUPPORT
  const auto allocation =
      GENERATE(LinearAllocs::malloc, LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  HipTest::requireBatchAllocationSupport(allocation);
  const size_t source_height = GENERATE(size_t{1}, size_t{3});
  constexpr size_t kWidth = 7;
  constexpr size_t kLayers = 6;
  constexpr size_t kSourceRow = 16;
  constexpr size_t kPrefix = 17;
  constexpr size_t kDestinationWidth = 11;
  constexpr size_t kDestinationLayers = 9;
  const size_t source_slice = kSourceRow * source_height;
  const size_t source_base = kPrefix + source_slice + (source_height > 1 ? kSourceRow : 0);
  const size_t source_size = kPrefix + source_slice * 8;
  LinearAllocGuard<uint8_t> source(allocation, source_size);
  std::fill_n(source.host_ptr(), source_size, uint8_t{0xAB});
  std::vector<uint8_t> expected(kDestinationWidth * kDestinationLayers, 0xF8);
  for (size_t layer = 0; layer < kLayers; ++layer) {
    for (size_t x = 0; x < kWidth; ++x) {
      const uint8_t value = 7 + layer * 23 + x;
      source.host_ptr()[source_base + layer * source_slice + x] = value;
      expected[(layer + 2) * kDestinationWidth + x + 2] = value;
    }
  }
  auto channel = hipCreateChannelDesc<uint8_t>();
  hipArray_t array = nullptr;
  HIP_CHECK(hipMalloc3DArray(
      &array, &channel, make_hipExtent(kDestinationWidth, 0, kDestinationLayers), hipArrayLayered));
  std::vector<uint8_t> poison(expected.size(), 0xF8);
  hipMemcpy3DParms seed{};
  seed.srcPtr = make_hipPitchedPtr(poison.data(), kDestinationWidth, kDestinationWidth, 1);
  seed.dstArray = array;
  seed.extent = make_hipExtent(kDestinationWidth, 1, kDestinationLayers);
  seed.kind = hipMemcpyHostToDevice;
  HIP_CHECK(hipMemcpy3D(&seed));
  HIP_CHECK(hipDeviceSynchronize());
  StreamGuard stream(Streams::created);
  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = source.host_ptr() + source_base;
  op.src.op.ptr.rowLength = kSourceRow;
  op.src.op.ptr.layerHeight = source_height;
  op.dst.type = hipMemcpyOperandTypeArray;
  op.dst.op.array.array = array;
  op.dst.op.array.offset = {2, 0, 2};
  op.extent = make_hipExtent(kWidth, 1, kLayers);
  op.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  size_t fail_idx = 0;
  HipTest::StreamCopyGate gate(stream.stream());
  const hipError_t result = hipMemcpy3DBatchAsync(1, &op, &fail_idx, 0, stream.stream());
  std::fill_n(source.host_ptr(), source_size, uint8_t{0xAB});
  gate.release();
  HIP_CHECK(result);
  REQUIRE_FALSE(gate.timed_out());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> actual(expected.size());
  hipMemcpy3DParms read{};
  read.srcArray = array;
  read.dstPtr = make_hipPitchedPtr(actual.data(), kDestinationWidth, kDestinationWidth, 1);
  read.extent = make_hipExtent(kDestinationWidth, 1, kDestinationLayers);
  read.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&read));
  HIP_CHECK(hipFreeArray(array));
  REQUIRE(actual == expected);
}

/**
 * Test Description
 * ------------------------
 * - Reject zero depth and an interior host source too short for two array elements.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_InvalidSpan) {
  CHECK_IMAGE_SUPPORT
  HipTest::requireBatchAllocationSupport(LinearAllocs::mallocAndRegister);
  LinearAllocGuard<uint8_t> source(LinearAllocs::mallocAndRegister, 4096);
  StreamGuard stream(Streams::created);
  auto channel = hipCreateChannelDesc<uint32_t>();
  hipArray_t array = nullptr;
  HIP_CHECK(hipMalloc3DArray(&array, &channel, make_hipExtent(2, 2, 2), 0));
  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = source.host_ptr() + 4094;
  op.src.op.ptr.rowLength = 8;
  op.src.op.ptr.layerHeight = 1;
  op.dst.type = hipMemcpyOperandTypeArray;
  op.dst.op.array.array = array;
  op.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  for (size_t depth : {size_t{0}, size_t{1}}) {
    op.extent = make_hipExtent(2, 1, depth);
    size_t failed = SIZE_MAX;
    HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(1, &op, &failed, 0, stream.stream()),
                    hipErrorInvalidValue);
    REQUIRE(failed == 0);
    static_cast<void>(hipGetLastError());
  }
  HIP_CHECK(hipFreeArray(array));
}

/**
 * Test Description
 * ------------------------
 * - Registered and pinned sources copied into managed or pinned destinations
 *   are captured during the call without waiting for blocked prior stream work.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_HostAccessibleDestinations) {
  const auto source = GENERATE(LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  const auto destination = GENERATE(LinearAllocs::hipMallocManaged, LinearAllocs::hipHostMalloc);
  HipTest::checkBatchSourceLifetime(source, destination, 2048, false, 0, true);
}

#if HT_AMD
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_GridLimits) {
  // Cross the gfx12 workgroup limits for narrow, tall and chunked rectangles.
  const auto extent = GENERATE(make_hipExtent(4, 1, 262145), make_hipExtent(4, 1048577, 1),
                               make_hipExtent(17, 1, 65537));
  const size_t rows = extent.height * extent.depth;
  const size_t pitch = extent.width + 4;
  LinearAllocGuard<uint8_t> src(LinearAllocs::hipHostMalloc, rows * extent.width);
  LinearAllocGuard<uint8_t> dst(LinearAllocs::hipMalloc, rows * pitch);
  StreamGuard stream(Streams::created);
  std::vector<uint8_t> expected(rows * pitch, 0);
  for (size_t row = 0; row < rows; ++row) {
    const auto value = static_cast<uint8_t>(1 + row % 251);
    std::fill_n(src.host_ptr() + row * extent.width, extent.width, value);
    std::fill_n(expected.data() + row * pitch, extent.width, value);
  }
  auto op = MakePointerToPointerOp(src.host_ptr(), dst.ptr(), extent);
  op.src.op.ptr.rowLength = extent.width;
  op.dst.op.ptr.rowLength = pitch;
  op.src.op.ptr.layerHeight = op.dst.op.ptr.layerHeight = extent.height;
  op.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  size_t failed = 0;
  HIP_CHECK(hipMemsetAsync(dst.ptr(), 0, expected.size(), stream.stream()));
  HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &failed, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> result(expected.size());
  HIP_CHECK(hipMemcpy(result.data(), dst.ptr(), result.size(), hipMemcpyDeviceToHost));
  REQUIRE(std::equal(expected.begin(), expected.end(), result.begin()));
}

// Reuse small snapshots with new CPU contents. Keep each result at a
// distinct offset so the final readback checks every version.
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_ReusedUploads) {
  const bool to_array = GENERATE(false, true);
  if (to_array) {
    CHECK_IMAGE_SUPPORT
  }
  constexpr size_t width = 13, rows = 4, versions = 32;
  const size_t pitch = to_array ? width : width + 4;
  LinearAllocGuard<uint8_t> src(LinearAllocs::hipHostMalloc, rows * width);
  LinearAllocGuard<uint8_t> dst(LinearAllocs::hipMalloc, versions * rows * pitch);
  StreamGuard stream(Streams::created);
  hipArray_t array = nullptr;
  if (to_array) {
    const auto channel = hipCreateChannelDesc<uint8_t>();
    HIP_CHECK(hipMallocArray(&array, &channel, width, versions * rows));
  }
  std::vector<uint8_t> expected(versions * rows * pitch, 0);
  HIP_CHECK(hipMemsetAsync(dst.ptr(), 0, expected.size(), stream.stream()));
  for (size_t i = 0; i < versions; ++i) {
    std::fill_n(src.host_ptr(), rows * width, i + 1);
    for (size_t row = 0; row < rows; ++row) {
      std::fill_n(expected.data() + (i * rows + row) * pitch, width, i + 1);
    }
    auto op = MakePointerToPointerOp(src.host_ptr(), dst.ptr() + i * rows * pitch,
                                     make_hipExtent(width, rows, 1));
    op.dst.op.ptr.rowLength = pitch;
    if (to_array) {
      op.dst = {};
      op.dst.type = hipMemcpyOperandTypeArray;
      op.dst.op.array.array = array;
      op.dst.op.array.offset = {0, i * rows, 0};
    }
    op.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
    size_t failed = 0;
    HIP_CHECK(hipMemcpy3DBatchAsync(1, &op, &failed, 0, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
  }
  std::vector<uint8_t> result(expected.size());
  if (to_array) {
    HIP_CHECK(hipMemcpy2DFromArray(result.data(), pitch, array, 0, 0, width, versions * rows,
                                   hipMemcpyDeviceToHost));
    HIP_CHECK(hipFreeArray(array));
  } else {
    HIP_CHECK(hipMemcpy(result.data(), dst.ptr(), result.size(), hipMemcpyDeviceToHost));
  }
  REQUIRE(result == expected);
}

HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_PackedUploads) {
  constexpr size_t count = 4097;
  constexpr size_t bytes = 3 * 2 * 2;
  constexpr size_t stride = 16;
  LinearAllocGuard<uint8_t> src(LinearAllocs::hipHostMalloc, count * bytes);
  LinearAllocGuard<uint8_t> dst(LinearAllocs::hipMalloc, count * stride);
  StreamGuard stream(Streams::created);
  std::vector<hipMemcpy3DBatchOp> ops(count);
  std::vector<uint8_t> expected(count * stride, 0);
  for (size_t i = 0; i < count; ++i) {
    std::fill_n(src.host_ptr() + i * bytes, bytes, 1 + i % 251);
    std::copy_n(src.host_ptr() + i * bytes, bytes, expected.data() + i * stride);
    ops[i] = MakePointerToPointerOp(src.host_ptr() + i * bytes, dst.ptr() + i * stride,
                                    make_hipExtent(3, 2, 2));
    ops[i].srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  }
  size_t failed = 0;
  HIP_CHECK(hipMemsetAsync(dst.ptr(), 0, expected.size(), stream.stream()));
  HipTest::StreamCopyGate gate(stream.stream());
  const auto status = hipMemcpy3DBatchAsync(count, ops.data(), &failed, 0, stream.stream());
  std::fill_n(src.host_ptr(), count * bytes, 0xFF);
  gate.release();
  HIP_CHECK(status);
  REQUIRE_FALSE(gate.timed_out());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> result(expected.size());
  HIP_CHECK(hipMemcpy(result.data(), dst.ptr(), result.size(), hipMemcpyDeviceToHost));
  REQUIRE(std::equal(expected.begin(), expected.end(), result.begin()));
}
#endif

/**
 * Test Description
 * ------------------------
 * - Several pitched DuringApiCall uploads and stream-ordered device copies
 *   share one batch, including an image destination at a nonzero snapshot offset.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_MixedSourceOrders) {
  const bool to_array = GENERATE(false, true);
  if (to_array) {
    CHECK_IMAGE_SUPPORT
  }
  constexpr size_t kCount = 5;
  constexpr size_t kWidth = 7;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  constexpr size_t kSourcePrefix = 17;
  constexpr size_t kDestinationPrefix = 13;
  constexpr size_t kSourceRow = 11;
  constexpr size_t kSourceHeight = 5;
  constexpr size_t kSourceStride = kSourceRow * kSourceHeight * kDepth;
  constexpr size_t kDestinationRow = 13;
  constexpr size_t kDestinationHeight = 6;
  constexpr size_t kDestinationStride = kDestinationRow * kDestinationHeight * kDepth;
  constexpr size_t kSourceBytes = kCount * kSourceStride + kSourcePrefix;
  constexpr size_t kDestinationBytes = kCount * kDestinationStride + 19;
  LinearAllocGuard<uint8_t> host_source(LinearAllocs::hipHostMalloc, kSourceBytes);
  LinearAllocGuard<uint8_t> stream_source(LinearAllocs::hipMalloc, kSourceBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kDestinationBytes);
  std::vector<uint8_t> expected(kDestinationBytes, 0xF8);
  std::vector<uint8_t> expected_image(kWidth * kHeight * kDepth);
  std::array<hipMemcpy3DBatchOp, kCount> operations{};
  hipArray_t array = nullptr;
  if (to_array) {
    const auto channel = hipCreateChannelDesc<uint8_t>();
    HIP_CHECK(hipMalloc3DArray(&array, &channel, make_hipExtent(kWidth, kHeight, kDepth), 0));
  }
  for (size_t i = 0; i < kCount; ++i) {
    const bool during_call = i % 2 == 0;
    uint8_t* source = (during_call ? host_source.host_ptr() : stream_source.ptr()) + kSourcePrefix +
                      i * kSourceStride;
    operations[i] = MakePointerToPointerOp(
        source, destination.ptr() + kDestinationPrefix + i * kDestinationStride,
        make_hipExtent(kWidth, kHeight, kDepth));
    operations[i].src.op.ptr.rowLength = kSourceRow;
    operations[i].src.op.ptr.layerHeight = kSourceHeight;
    operations[i].dst.op.ptr.rowLength = kDestinationRow;
    operations[i].dst.op.ptr.layerHeight = kDestinationHeight;
    operations[i].srcAccessOrder =
        during_call ? hipMemcpySrcAccessOrderDuringApiCall : hipMemcpySrcAccessOrderStream;
    for (size_t z = 0; z < kDepth; ++z) {
      for (size_t y = 0; y < kHeight; ++y) {
        for (size_t x = 0; x < kWidth; ++x) {
          const uint8_t value =
              during_call
                  ? static_cast<uint8_t>(11 + i * 29 + z * kHeight * kWidth + y * kWidth + x)
                  : static_cast<uint8_t>(0x60 + i);
          host_source.host_ptr()[kSourcePrefix + i * kSourceStride +
                                 (z * kSourceHeight + y) * kSourceRow + x] = value;
          if (to_array && i == 2) {
            expected_image[(z * kHeight + y) * kWidth + x] = value;
          } else {
            expected[kDestinationPrefix + i * kDestinationStride +
                     (z * kDestinationHeight + y) * kDestinationRow + x] = value;
          }
        }
      }
    }
    if (to_array && i == 2) {
      operations[i].dst = {};
      operations[i].dst.type = hipMemcpyOperandTypeArray;
      operations[i].dst.op.array.array = array;
    }
  }
  StreamGuard stream(Streams::created);
  HIP_CHECK(hipMemset(destination.ptr(), 0xF8, kDestinationBytes));
  HIP_CHECK(hipDeviceSynchronize());
  HipTest::StreamCopyGate gate(stream.stream());
  for (size_t i : {size_t{1}, size_t{3}}) {
    HIP_CHECK(hipMemsetAsync(stream_source.ptr() + kSourcePrefix + i * kSourceStride, 0x60 + i,
                             kSourceStride, stream.stream()));
  }
  size_t fail_idx = 0;
  const hipError_t result =
      hipMemcpy3DBatchAsync(kCount, operations.data(), &fail_idx, 0, stream.stream());
  std::fill_n(host_source.host_ptr(), kSourceBytes, uint8_t{0xEE});
  gate.release();
  HIP_CHECK(result);
  REQUIRE_FALSE(gate.timed_out());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> actual(kDestinationBytes);
  HIP_CHECK(hipMemcpy(actual.data(), destination.ptr(), kDestinationBytes, hipMemcpyDeviceToHost));
  REQUIRE(actual == expected);
  if (to_array) {
    std::vector<uint8_t> actual_image(expected_image.size());
    hipMemcpy3DParms copy{};
    copy.srcArray = array;
    copy.dstPtr = make_hipPitchedPtr(actual_image.data(), kWidth, kWidth, kHeight);
    copy.extent = make_hipExtent(kWidth, kHeight, kDepth);
    copy.kind = hipMemcpyDeviceToHost;
    HIP_CHECK(hipMemcpy3D(&copy));
    HIP_CHECK(hipFreeArray(array));
    REQUIRE(actual_image == expected_image);
  }
}


/**
 * Test Description
 * ------------------------
 * - A large batch sharing one read-only source preserves its pre-return bytes
 *   across disjoint destinations without requiring unbounded snapshot storage.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_LargeSharedSource) {
  HipTest::checkBatchLargeSharedSource(false, true);
}


/**
 * Test Description
 * ------------------------
 * - Large distinct host regions remain asynchronous behind prior work.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_LargeDistinctSources) {
  HipTest::checkBatchLargeSharedSource(false, true, false);
}

/**
 * Test Description
 * ------------------------
 * - Queued batches preserve each source version until GPU completion.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_QueuedSourceVersions) {
  HipTest::checkQueuedBatchSources(false, true);
}


#if defined(__linux__) && defined(__HIP_PLATFORM_AMD__)
/**
 * Test Description
 * ------------------------
 * - Snapshot allocation failure returns an error without waiting or enqueuing copies.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_DuringApiCall_AllocationFailure) {
  HipTest::checkBatchAllocationFailure("Unit_hipMemcpy3DBatchAsync_DuringApiCall_AllocationFailure",
                                       false, true);
}
#endif

HIP_TEST_CASE(Unit_hipMemcpy3DBatchAsync_PinnedPlanes) {
  constexpr size_t count = 5, width = 256, height = 8;
  constexpr size_t hostPitch = 384, devicePitch = 512;
  constexpr size_t hostRows = 10, deviceRows = 12;
  constexpr size_t hostStride = hostPitch * hostRows, deviceStride = devicePitch * deviceRows;
  constexpr size_t hostOffset = 16, deviceOffset = 32, guard = 16;
  constexpr size_t snapshotPlane = 2, invalidPlane = 3;
  constexpr size_t hostBytes = hostOffset + count * hostStride + guard;
  constexpr size_t deviceBytes = deviceOffset + count * deviceStride + guard;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> host(LinearAllocs::hipHostMalloc, hostBytes);
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, deviceBytes);
  for (bool snapshot : {false, true}) {
    CAPTURE(snapshot);
    std::array<hipMemcpy3DBatchOp, count> ops{};
    std::vector<uint8_t> source(hostBytes, 0x51), expected(deviceBytes, 0xad), actual(deviceBytes);
    HIP_CHECK(hipMemcpy(device.ptr(), expected.data(), deviceBytes, hipMemcpyHostToDevice));
    for (size_t i = 0; i < count; ++i) {
      const size_t src = hostOffset + i * hostStride;
      const size_t dst = deviceOffset + i * deviceStride;
      ops[i] = MakePointerToPointerOp(host.host_ptr() + src, device.ptr() + dst,
                                      make_hipExtent(width, height, 1));
      ops[i].src.op.ptr.rowLength = hostPitch;
      ops[i].src.op.ptr.layerHeight = hostRows;
      ops[i].dst.op.ptr.rowLength = devicePitch;
      ops[i].dst.op.ptr.layerHeight = deviceRows;
      ops[i].srcAccessOrder =
          snapshot && i == snapshotPlane ? hipMemcpySrcAccessOrderDuringApiCall
                                         : hipMemcpySrcAccessOrderStream;
      for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
          source[src + y * hostPitch + x] = expected[dst + y * devicePitch + x] =
              static_cast<uint8_t>(i * 37 + y * 13 + x);
        }
      }
    }
    std::copy(source.begin(), source.end(), host.host_ptr());
    HipTest::StreamCopyGate gate(stream.stream(), std::chrono::seconds(2));
    size_t fail = 0;
    HIP_CHECK(hipMemcpy3DBatchAsync(count, ops.data(), &fail, 0, stream.stream()));
    REQUIRE(fail == SIZE_MAX);
    if (snapshot) {
      // Only the during-call plane may be overwritten before stream completion.
      constexpr size_t offset = hostOffset + snapshotPlane * hostStride;
      std::fill_n(host.host_ptr() + offset, hostStride, 0xee);
      std::fill_n(source.data() + offset, hostStride, 0xee);
    }
    gate.release();
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
    REQUIRE_FALSE(gate.timed_out());
    HIP_CHECK(hipMemcpy(actual.data(), device.ptr(), deviceBytes, hipMemcpyDeviceToHost));
    CHECK(std::equal(source.begin(), source.end(), host.host_ptr()));
    CHECK(std::equal(expected.begin(), expected.end(), actual.begin()));

    if (!snapshot) {
      // Only the allocation changes. The last plane must reach the new destination.
      LinearAllocGuard<uint8_t> other(LinearAllocs::hipMalloc, deviceBytes);
      std::vector<uint8_t> alternate(deviceBytes, 0x37);
      HIP_CHECK(hipMemcpy(other.ptr(), alternate.data(), deviceBytes, hipMemcpyHostToDevice));
      auto changed = ops;
      constexpr size_t last = deviceOffset + (count - 1) * deviceStride;
      changed.back().dst.op.ptr.ptr = other.ptr() + last;
      // Only the active bytes should change in the second allocation.
      for (size_t y = 0; y < height; ++y) {
        std::copy_n(expected.begin() + last + y * devicePitch, width,
                    alternate.begin() + last + y * devicePitch);
      }
      HIP_CHECK(hipMemcpy3DBatchAsync(count, changed.data(), &fail, 0, stream.stream()));
      REQUIRE(fail == SIZE_MAX);
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      HIP_CHECK(hipMemcpy(actual.data(), other.ptr(), deviceBytes, hipMemcpyDeviceToHost));
      CHECK(actual == alternate);
      HIP_CHECK(hipMemcpy(actual.data(), device.ptr(), deviceBytes, hipMemcpyDeviceToHost));
      CHECK(actual == expected);

      // Keep the layout fixed. A final invalid descriptor prevents submission
      // even if validation misses the earlier out-of-bounds plane.
      constexpr size_t hostSpan = (height - 1) * hostPitch + width;
      constexpr size_t deviceSpan = (height - 1) * devicePitch + width;
      for (bool sourceEnd : {false, true}) {
        for (size_t excess : {0u, 4u}) {
          CAPTURE(sourceEnd, excess);
          auto probe = ops;
          if (sourceEnd) {
            probe[1].src.op.ptr.ptr = host.host_ptr() + (hostBytes - hostSpan + excess);
          } else {
            probe[1].dst.op.ptr.ptr = device.ptr() + (deviceBytes - deviceSpan + excess);
          }
          probe[2].src.op.ptr.rowLength = width - 1;
          HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(3, probe.data(), &fail, 0, stream.stream()),
                          hipErrorInvalidValue);
          CHECK(fail == (excess ? 1u : 2u));
          static_cast<void>(hipGetLastError());
        }
      }
    }

    ops[invalidPlane].src.op.ptr.rowLength = width - 1;
    HIP_CHECK_ERROR(hipMemcpy3DBatchAsync(count, ops.data(), &fail, 0, stream.stream()),
                    hipErrorInvalidValue);
    CHECK(fail == invalidPlane);
    static_cast<void>(hipGetLastError());
  }
}

/**
 * End doxygen group MemoryTest.
 * @}
 */
