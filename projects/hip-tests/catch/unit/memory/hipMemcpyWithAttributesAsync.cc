/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>
#include <resource_guards.hh>

namespace {
constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kGiB = size_t{1} << 30;
constexpr size_t kGuard = 4096;
constexpr unsigned char kSentinel = 0xA5;

hipMemcpyAttributes MakeAttr(hipMemcpySrcAccessOrder order = hipMemcpySrcAccessOrderStream) {
  hipMemcpyAttributes attr{};
  attr.srcAccessOrder = order;
  attr.flags = hipMemcpyFlagDefault;
  return attr;
}

std::vector<uint8_t> MakePattern(size_t bytes, uint8_t seed) {
  std::vector<uint8_t> pattern(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    pattern[i] = static_cast<uint8_t>(seed + i * 7);
  }
  return pattern;
}

__global__ void FillPattern(unsigned char* buf, size_t n, unsigned int salt) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    buf[i] = static_cast<unsigned char>((i * 2654435761u) >> 13) ^ static_cast<unsigned char>(salt);
  }
}

// Counts bytes of dst that differ from src inside [dst_off, dst_off + len) or from the
// sentinel outside of it.
__global__ void CountMismatches(const unsigned char* src, size_t src_off, const unsigned char* dst,
                                size_t dst_off, size_t len, size_t total, unsigned long long* bad) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const bool in_range = i >= dst_off && i < dst_off + len;
    const unsigned char expected = in_range ? src[src_off + (i - dst_off)] : kSentinel;
    if (dst[i] != expected) {
      atomicAdd(bad, 1ull);
    }
  }
}

// Copies `size` bytes device to device with the API at the given offsets, then verifies the
// copied range and the guard bytes around it on the device. Skips when free memory is short.
void LargeDeviceCopy(size_t size, size_t src_off, size_t dst_off) {
  const size_t total = size + 2 * kGuard;
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  INFO("size " << size << " src_off " << src_off << " dst_off " << dst_off << " free " << free_mem);
  if (free_mem < 2 * total + 64 * kMiB) {
    HIP_SKIP_TEST("Not enough free device memory");
  }

  StreamGuard stream(Streams::created);
  LinearAllocGuard<unsigned char> src(LinearAllocs::hipMalloc, total);
  LinearAllocGuard<unsigned char> dst(LinearAllocs::hipMalloc, total);
  LinearAllocGuard<unsigned long long> bad(LinearAllocs::hipMalloc, sizeof(unsigned long long));

  FillPattern<<<1024, 256>>>(src.ptr(), total, static_cast<unsigned int>(size));
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemset(dst.ptr(), kSentinel, total));
  HIP_CHECK(hipMemset(bad.ptr(), 0, sizeof(unsigned long long)));
  HIP_CHECK(hipDeviceSynchronize());

  hipMemcpyAttributes attr = MakeAttr();
  HIP_CHECK(hipMemcpyWithAttributesAsync(dst.ptr() + dst_off, src.ptr() + src_off, size, &attr,
                                         stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  CountMismatches<<<4096, 256>>>(src.ptr(), src_off, dst.ptr(), dst_off, size, total, bad.ptr());
  HIP_CHECK(hipGetLastError());
  unsigned long long bad_h = 0;
  HIP_CHECK(hipMemcpy(&bad_h, bad.ptr(), sizeof(bad_h), hipMemcpyDeviceToHost));
  REQUIRE(bad_h == 0);
}
}  // namespace

/**
 * @addtogroup hipMemcpyWithAttributesAsync hipMemcpyWithAttributesAsync
 * @{
 * @ingroup MemoryTest
 * `hipError_t hipMemcpyWithAttributesAsync(void* dst, const void* src, size_t size,
 * hipMemcpyAttributes* attr, hipStream_t stream)`
 */

/**
 * Test Description
 * ------------------------
 * - Host to device, device to host, device to device and pinned host to device copies of an odd
 *   number of bytes: after stream sync, the destination matches the source.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpyWithAttributesAsync_Directions_MatchesSourceAfterSync) {
  constexpr size_t kBytes = 64 * 1024 + 3;
  enum class Direction { HostToDevice, DeviceToHost, DeviceToDevice, PinnedToDevice };
  const Direction direction = GENERATE(Direction::HostToDevice, Direction::DeviceToHost,
                                       Direction::DeviceToDevice, Direction::PinnedToDevice);
  INFO("direction: " << static_cast<int>(direction));
  const std::vector<uint8_t> pattern = MakePattern(kBytes, 0x31);
  std::vector<uint8_t> result(kBytes, 0);

  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> device_a(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> device_b(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> pinned(LinearAllocs::hipHostMalloc, kBytes);
  hipMemcpyAttributes attr = MakeAttr();

  switch (direction) {
    case Direction::HostToDevice:
      HIP_CHECK(hipMemcpyWithAttributesAsync(device_a.ptr(), pattern.data(), kBytes, &attr,
                                             stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      HIP_CHECK(hipMemcpy(result.data(), device_a.ptr(), kBytes, hipMemcpyDeviceToHost));
      break;
    case Direction::DeviceToHost:
      HIP_CHECK(hipMemcpy(device_a.ptr(), pattern.data(), kBytes, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpyWithAttributesAsync(result.data(), device_a.ptr(), kBytes, &attr,
                                             stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      break;
    case Direction::DeviceToDevice:
      HIP_CHECK(hipMemcpy(device_a.ptr(), pattern.data(), kBytes, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpyWithAttributesAsync(device_b.ptr(), device_a.ptr(), kBytes, &attr,
                                             stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      HIP_CHECK(hipMemcpy(result.data(), device_b.ptr(), kBytes, hipMemcpyDeviceToHost));
      break;
    case Direction::PinnedToDevice:
      std::copy(pattern.begin(), pattern.end(), pinned.host_ptr());
      HIP_CHECK(hipMemcpyWithAttributesAsync(device_a.ptr(), pinned.host_ptr(), kBytes, &attr,
                                             stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      HIP_CHECK(hipMemcpy(result.data(), device_a.ptr(), kBytes, hipMemcpyDeviceToHost));
      break;
  }
  REQUIRE(result == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A host to device copy with each valid source access order (stream, during API call, any)
 *   matches the source after stream sync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpyWithAttributesAsync_SrcAccessOrders_MatchesSourceAfterSync) {
  constexpr size_t kBytes = 4096 + 1;
  const hipMemcpySrcAccessOrder order =
      GENERATE(hipMemcpySrcAccessOrderStream, hipMemcpySrcAccessOrderDuringApiCall,
               hipMemcpySrcAccessOrderAny);
  INFO("srcAccessOrder: " << order);
  const std::vector<uint8_t> pattern = MakePattern(kBytes, 0x5A);
  std::vector<uint8_t> result(kBytes, 0);

  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, kBytes);
  hipMemcpyAttributes attr = MakeAttr(order);
  HIP_CHECK(hipMemcpyWithAttributesAsync(device.ptr(), pattern.data(), kBytes, &attr,
                                         stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipMemcpy(result.data(), device.ptr(), kBytes, hipMemcpyDeviceToHost));
  REQUIRE(result == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A copy enqueued between a stream-ordered fill and a stream-ordered read-back on the same
 *   stream sees the fill and is seen by the read-back.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpyWithAttributesAsync_Stream_OrdersCopyBetweenPriorAndLaterWork) {
  constexpr size_t kBytes = 1 * kMiB;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);
  std::vector<uint8_t> result(kBytes, 0);

  HIP_CHECK(hipMemset(destination.ptr(), 0, kBytes));
  HIP_CHECK(hipMemsetAsync(source.ptr(), 0x7E, kBytes, stream.stream()));
  hipMemcpyAttributes attr = MakeAttr();
  HIP_CHECK(hipMemcpyWithAttributesAsync(destination.ptr(), source.ptr(), kBytes, &attr,
                                         stream.stream()));
  HIP_CHECK(hipMemcpyAsync(result.data(), destination.ptr(), kBytes, hipMemcpyDeviceToHost,
                           stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  REQUIRE(result == std::vector<uint8_t>(kBytes, 0x7E));
}

/**
 * Test Description
 * ------------------------
 * - A null destination, null source, zero size or null attribute returns hipErrorInvalidValue,
 *   and an invalid source access order is rejected.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpyWithAttributesAsync_Negative_Parameters) {
  constexpr size_t kBytes = 256;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);
  hipMemcpyAttributes attr = MakeAttr();

  SECTION("null destination") {
    HIP_CHECK_ERROR(hipMemcpyWithAttributesAsync(nullptr, source.ptr(), kBytes, &attr,
                                                 stream.stream()),
                    hipErrorInvalidValue);
  }
  SECTION("null source") {
    HIP_CHECK_ERROR(hipMemcpyWithAttributesAsync(destination.ptr(), nullptr, kBytes, &attr,
                                                 stream.stream()),
                    hipErrorInvalidValue);
  }
  SECTION("zero size") {
    HIP_CHECK_ERROR(hipMemcpyWithAttributesAsync(destination.ptr(), source.ptr(), 0, &attr,
                                                 stream.stream()),
                    hipErrorInvalidValue);
  }
  SECTION("null attribute") {
    HIP_CHECK_ERROR(hipMemcpyWithAttributesAsync(destination.ptr(), source.ptr(), kBytes, nullptr,
                                                 stream.stream()),
                    hipErrorInvalidValue);
  }
  SECTION("invalid source access order") {
    hipMemcpyAttributes bad_attr = MakeAttr(hipMemcpySrcAccessOrderInvalid);
    HIP_CHECK_ERROR(hipMemcpyWithAttributesAsync(destination.ptr(), source.ptr(), kBytes,
                                                 &bad_attr, stream.stream()),
                    hipErrorInvalidValue);
  }
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - Device to device copies of 4 GiB plus an odd number of bytes, at aligned and unaligned
 *   source and destination offsets: the copied range matches the source and the guard bytes on
 *   both sides are untouched. Sizes and offsets past 2^32 catch 32-bit truncation.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyWithAttributesAsync.cc
 * Test requirements
 * ------------------------
 * - About 8 GiB of free device memory; skipped otherwise.
 */
HIP_TEST_CASE(Unit_hipMemcpyWithAttributesAsync_Large_DeviceToDevice) {
  const size_t size = GENERATE(4 * kGiB + 5, 4 * kGiB + 4096);
  const auto offsets =
      GENERATE(std::make_pair<size_t, size_t>(0, 0), std::make_pair<size_t, size_t>(3, 17));
  LargeDeviceCopy(size, offsets.first, offsets.second);
}

/**
 * Test Description
 * ------------------------
 * - A device to device copy between two buffers that together take about 90% of the free device
 *   memory: the copied range matches the source and the guard bytes are untouched.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpyWithAttributesAsync_NearCapacity_DeviceToDevice) {
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  // Each buffer is 45% of free memory, rounded down to a page, less the guard bytes.
  const size_t per_buffer = (free_mem / 100 * 45) & ~size_t{4095};
  if (per_buffer <= 2 * kGuard + 4096) {
    HIP_SKIP_TEST("Not enough free device memory");
  }
  LargeDeviceCopy(per_buffer - 2 * kGuard - 1, 1, 0);
}

/**
 * End doxygen group hipMemcpyWithAttributesAsync.
 * @}
 */
