/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Large-size and near-capacity tests for the linear copy APIs: hipMemcpy, hipMemcpyAsync,
hipMemcpyWithStream, hipMemcpyHtoD, hipMemcpyDtoH, hipMemcpyDtoD (and their Async forms),
hipMemcpyPeer and hipMemcpyPeerAsync.

The large cases copy more than 4 GiB, so size and offset arithmetic that is truncated to 32 bits
is detected. The near-capacity cases copy between buffers that together use about 80% of free
device memory. The destination range starts a guard distance into its allocation, and the guard
bytes on both sides must be unchanged after the copy.
*/

#include <cstring>

#include <hip_test_common.hh>
#include <large_memory_common.hh>
#include <resource_guards.hh>

namespace {
using large_memory::kGiB;
using large_memory::kGuard;
using large_memory::kSentinel;

// 4 GiB + 5: an odd size past 2^32, so neither the size nor the last offsets fit in 32 bits.
constexpr size_t kLargeBytes = 4 * kGiB + 5;
// Source and destination offsets that are not a multiple of any copy granularity.
constexpr size_t kSrcOffset = 3;
constexpr size_t kDstOffset = 17;

// The ways each direction can be copied: the generic APIs with a kind, and the APIs that are
// specific to one direction (hipMemcpyHtoD, hipMemcpyDtoH, hipMemcpyDtoD).
enum class LinearApi { kMemcpy, kMemcpyAsync, kMemcpyWithStream, kDirectional, kDirectionalAsync };

const char* ApiName(LinearApi api, hipMemcpyKind kind) {
  switch (api) {
    case LinearApi::kMemcpy:
      return "hipMemcpy";
    case LinearApi::kMemcpyAsync:
      return "hipMemcpyAsync";
    case LinearApi::kMemcpyWithStream:
      return "hipMemcpyWithStream";
    case LinearApi::kDirectional:
      return kind == hipMemcpyHostToDevice   ? "hipMemcpyHtoD"
             : kind == hipMemcpyDeviceToHost ? "hipMemcpyDtoH"
                                             : "hipMemcpyDtoD";
    case LinearApi::kDirectionalAsync:
      return kind == hipMemcpyHostToDevice   ? "hipMemcpyHtoDAsync"
             : kind == hipMemcpyDeviceToHost ? "hipMemcpyDtoHAsync"
                                             : "hipMemcpyDtoDAsync";
  }
  return "unknown";
}

// Copies with the given API and waits for the copy to complete.
void LinearCopy(LinearApi api, hipMemcpyKind kind, void* dst, const void* src, size_t bytes,
                hipStream_t stream) {
  void* const src_mut = const_cast<void*>(src);
  switch (api) {
    case LinearApi::kMemcpy:
      HIP_CHECK(hipMemcpy(dst, src, bytes, kind));
      return;
    case LinearApi::kMemcpyAsync:
      HIP_CHECK(hipMemcpyAsync(dst, src, bytes, kind, stream));
      break;
    case LinearApi::kMemcpyWithStream:
      HIP_CHECK(hipMemcpyWithStream(dst, src, bytes, kind, stream));
      return;
    // The directional APIs take hipDeviceptr_t, which is an integer (CUdeviceptr) on NVIDIA, and
    // their host source is non-const there.
    case LinearApi::kDirectional:
      if (kind == hipMemcpyHostToDevice) {
        HIP_CHECK(hipMemcpyHtoD(reinterpret_cast<hipDeviceptr_t>(dst), src_mut, bytes));
      } else if (kind == hipMemcpyDeviceToHost) {
        HIP_CHECK(hipMemcpyDtoH(dst, reinterpret_cast<hipDeviceptr_t>(src_mut), bytes));
      } else {
        HIP_CHECK(hipMemcpyDtoD(reinterpret_cast<hipDeviceptr_t>(dst),
                                reinterpret_cast<hipDeviceptr_t>(src_mut), bytes));
      }
      return;
    case LinearApi::kDirectionalAsync:
      if (kind == hipMemcpyHostToDevice) {
        HIP_CHECK(hipMemcpyHtoDAsync(reinterpret_cast<hipDeviceptr_t>(dst), src_mut, bytes, stream));
      } else if (kind == hipMemcpyDeviceToHost) {
        HIP_CHECK(hipMemcpyDtoHAsync(dst, reinterpret_cast<hipDeviceptr_t>(src_mut), bytes, stream));
      } else {
        HIP_CHECK(hipMemcpyDtoDAsync(reinterpret_cast<hipDeviceptr_t>(dst),
                                     reinterpret_cast<hipDeviceptr_t>(src_mut), bytes, stream));
      }
      break;
  }
  HIP_CHECK(hipStreamSynchronize(stream));
}

// Fills `bytes` of device memory with the pattern for `salt`.
void FillDevice(unsigned char* buf, size_t bytes, unsigned int salt) {
  large_memory::FillPattern<<<4096, 256>>>(buf, bytes, salt);
  HIP_CHECK(hipGetLastError());
}

// Returns the number of bytes of the device buffer dst (`total` bytes) that differ from the
// expected contents after copying `len` bytes from source offset src_start to dst_start.
unsigned long long CountDeviceMismatches(const unsigned char* dst, size_t total, size_t dst_start,
                                         size_t len, size_t src_start, unsigned int salt) {
  large_memory::MismatchCounter bad;
  large_memory::CountLinearMismatches<<<4096, 256>>>(dst, total, dst_start, len, src_start, salt,
                                                     bad.ptr());
  HIP_CHECK(hipGetLastError());
  return bad.Read();
}

// Copies `len` bytes device to device with `api`, from offset src_start of a `src_total`-byte
// buffer into a `dst_total`-byte buffer at dst_start, and checks the whole destination.
void CheckDeviceToDevice(LinearApi api, size_t src_total, size_t dst_total, size_t src_start,
                         size_t dst_start, size_t len) {
  INFO(ApiName(api, hipMemcpyDeviceToDevice) << " len " << len << " src_start " << src_start
                                             << " dst_start " << dst_start);
  large_memory::RequireFreeDeviceMemory(src_total + dst_total);
  large_memory::SkippingDeviceAlloc src(src_total);
  large_memory::SkippingDeviceAlloc dst(dst_total);
  StreamGuard stream(Streams::created);
  const auto salt = static_cast<unsigned int>(len);

  FillDevice(src.ptr(), src_total, salt);
  HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_total));
  HIP_CHECK(hipDeviceSynchronize());

  LinearCopy(api, hipMemcpyDeviceToDevice, dst.ptr() + dst_start, src.ptr() + src_start, len,
             stream.stream());

  REQUIRE(CountDeviceMismatches(dst.ptr(), dst_total, dst_start, len, src_start, salt) == 0);
}
}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Copies 4 GiB + 5 bytes within one device with each device-to-device copy API, at aligned
 *    offsets and at unaligned source and destination offsets. Verifies on the device that the
 *    copied range matches the source and that the guard bytes on both sides are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpyLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyLarge_DeviceToDevice) {
  const LinearApi api =
      GENERATE(LinearApi::kMemcpy, LinearApi::kMemcpyAsync, LinearApi::kMemcpyWithStream,
               LinearApi::kDirectional, LinearApi::kDirectionalAsync);
  const bool unaligned = GENERATE(false, true);
  const size_t src_start = unaligned ? kSrcOffset : 0;
  const size_t dst_start = kGuard + (unaligned ? kDstOffset : 0);
  CheckDeviceToDevice(api, src_start + kLargeBytes, dst_start + kLargeBytes + kGuard, src_start,
                      dst_start, kLargeBytes);
}

/**
 * Test Description
 * ------------------------
 *  - Copies 4 GiB + 5 bytes from pageable and from pinned host memory to the device, at
 *    unaligned offsets, with each host-to-device copy API. Verifies on the device that the
 *    copied range matches the source and that the guard bytes on both sides are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpyLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyLarge_HostToDevice) {
  const LinearApi api =
      GENERATE(LinearApi::kMemcpy, LinearApi::kMemcpyAsync, LinearApi::kMemcpyWithStream,
               LinearApi::kDirectional, LinearApi::kDirectionalAsync);
  const bool pinned = GENERATE(false, true);
  INFO(ApiName(api, hipMemcpyHostToDevice) << " pinned " << pinned);
  const size_t src_total = kSrcOffset + kLargeBytes;
  const size_t dst_start = kGuard + kDstOffset;
  const size_t dst_total = dst_start + kLargeBytes + kGuard;
  const auto salt = static_cast<unsigned int>(kLargeBytes);

  large_memory::RequireFreeHostMemory(src_total);
  large_memory::RequireFreeDeviceMemory(dst_total);
  large_memory::SkippingHostAlloc src(src_total, pinned);
  large_memory::SkippingDeviceAlloc dst(dst_total);
  StreamGuard stream(Streams::created);

  large_memory::FillHostPattern(src.ptr(), src_total, salt);
  HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_total));
  HIP_CHECK(hipDeviceSynchronize());

  LinearCopy(api, hipMemcpyHostToDevice, dst.ptr() + dst_start, src.ptr() + kSrcOffset,
             kLargeBytes, stream.stream());

  REQUIRE(CountDeviceMismatches(dst.ptr(), dst_total, dst_start, kLargeBytes, kSrcOffset, salt) ==
          0);
}

/**
 * Test Description
 * ------------------------
 *  - Copies 4 GiB + 5 bytes from the device to pageable and to pinned host memory, at
 *    unaligned offsets, with each device-to-host copy API. Verifies on the host that the
 *    copied range matches the source and that the guard bytes on both sides are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpyLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyLarge_DeviceToHost) {
  const LinearApi api =
      GENERATE(LinearApi::kMemcpy, LinearApi::kMemcpyAsync, LinearApi::kMemcpyWithStream,
               LinearApi::kDirectional, LinearApi::kDirectionalAsync);
  const bool pinned = GENERATE(false, true);
  INFO(ApiName(api, hipMemcpyDeviceToHost) << " pinned " << pinned);
  const size_t src_total = kSrcOffset + kLargeBytes;
  const size_t dst_start = kGuard + kDstOffset;
  const size_t dst_total = dst_start + kLargeBytes + kGuard;
  const auto salt = static_cast<unsigned int>(kLargeBytes);

  large_memory::RequireFreeDeviceMemory(src_total);
  large_memory::RequireFreeHostMemory(dst_total);
  large_memory::SkippingDeviceAlloc src(src_total);
  large_memory::SkippingHostAlloc dst(dst_total, pinned);
  StreamGuard stream(Streams::created);

  FillDevice(src.ptr(), src_total, salt);
  std::memset(dst.ptr(), kSentinel, dst_total);
  HIP_CHECK(hipDeviceSynchronize());

  LinearCopy(api, hipMemcpyDeviceToHost, dst.ptr() + dst_start, src.ptr() + kSrcOffset,
             kLargeBytes, stream.stream());

  REQUIRE(large_memory::CountHostLinearMismatches(dst.ptr(), dst_total, dst_start, kLargeBytes,
                                                  kSrcOffset, salt) == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Copies 4 GiB + 5 bytes between every ordered pair of the first two devices with
 *    hipMemcpyPeer and hipMemcpyPeerAsync, at unaligned offsets. Verifies on the destination
 *    device that the copied range matches the source and that the guard bytes are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpyLarge.cc
 * Test requirements
 * ------------------------
 *  - Multi-device
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyPeerLarge_DeviceToDevice) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  const bool use_async = GENERATE(false, true);
  const auto devices = GENERATE(std::make_pair(0, 1), std::make_pair(1, 0));
  const int src_device = devices.first;
  const int dst_device = devices.second;
  INFO((use_async ? "hipMemcpyPeerAsync" : "hipMemcpyPeer")
       << " src_device " << src_device << " dst_device " << dst_device);
  const size_t src_total = kSrcOffset + kLargeBytes;
  const size_t dst_start = kGuard + kDstOffset;
  const size_t dst_total = dst_start + kLargeBytes + kGuard;
  const auto salt = static_cast<unsigned int>(kLargeBytes);

  large_memory::CurrentDeviceGuard device_guard;
  HIP_CHECK(hipSetDevice(src_device));
  large_memory::RequireFreeDeviceMemory(src_total);
  large_memory::SkippingDeviceAlloc src(src_total);
  FillDevice(src.ptr(), src_total, salt);
  HIP_CHECK(hipDeviceSynchronize());
  StreamGuard stream(Streams::created);

  HIP_CHECK(hipSetDevice(dst_device));
  large_memory::RequireFreeDeviceMemory(dst_total);
  large_memory::SkippingDeviceAlloc dst(dst_total);
  HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_total));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipSetDevice(src_device));
  if (use_async) {
    HIP_CHECK(hipMemcpyPeerAsync(dst.ptr() + dst_start, dst_device, src.ptr() + kSrcOffset,
                                 src_device, kLargeBytes, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
  } else {
    HIP_CHECK(hipMemcpyPeer(dst.ptr() + dst_start, dst_device, src.ptr() + kSrcOffset, src_device,
                            kLargeBytes));
  }

  HIP_CHECK(hipSetDevice(dst_device));
  REQUIRE(CountDeviceMismatches(dst.ptr(), dst_total, dst_start, kLargeBytes, kSrcOffset, salt) ==
          0);
}

/**
 * Test Description
 * ------------------------
 *  - Copies within one device, with each device-to-device copy API, between two buffers that
 *    together use about 80% of free device memory, at unaligned offsets. Verifies on the device
 *    that the copied range matches the source and that the guard bytes are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpyLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyLarge_NearCapacity_DeviceToDevice) {
  const LinearApi api =
      GENERATE(LinearApi::kMemcpy, LinearApi::kMemcpyAsync, LinearApi::kMemcpyWithStream,
               LinearApi::kDirectional, LinearApi::kDirectionalAsync);
  const size_t buffer_bytes = large_memory::NearCapacityBufferBytes(2);
  const size_t dst_start = kGuard + kDstOffset;
  const size_t len = buffer_bytes - dst_start - kGuard;
  CheckDeviceToDevice(api, buffer_bytes, buffer_bytes, kSrcOffset, dst_start, len);
}

/**
 * Test Description
 * ------------------------
 *  - Copies between the first two devices with hipMemcpyPeer and hipMemcpyPeerAsync, using a
 *    buffer on each device sized to about 80% of that device's free memory, at unaligned
 *    offsets. Verifies on the destination device that the copied range matches the source and
 *    that the guard bytes are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpyLarge.cc
 * Test requirements
 * ------------------------
 *  - Multi-device
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpyPeerLarge_NearCapacity) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  const bool use_async = GENERATE(false, true);
  INFO((use_async ? "hipMemcpyPeerAsync" : "hipMemcpyPeer"));
  constexpr int kSrcDevice = 0;
  constexpr int kDstDevice = 1;

  large_memory::CurrentDeviceGuard device_guard;
  HIP_CHECK(hipSetDevice(kSrcDevice));
  const size_t src_total = large_memory::NearCapacityBufferBytes(1);
  HIP_CHECK(hipSetDevice(kDstDevice));
  const size_t dst_total = large_memory::NearCapacityBufferBytes(1);
  const size_t dst_start = kGuard + kDstOffset;
  const size_t len = std::min(src_total - kSrcOffset, dst_total - dst_start - kGuard);
  const auto salt = static_cast<unsigned int>(len);
  INFO("len " << len);

  HIP_CHECK(hipSetDevice(kSrcDevice));
  large_memory::SkippingDeviceAlloc src(src_total);
  FillDevice(src.ptr(), src_total, salt);
  HIP_CHECK(hipDeviceSynchronize());
  StreamGuard stream(Streams::created);

  HIP_CHECK(hipSetDevice(kDstDevice));
  large_memory::SkippingDeviceAlloc dst(dst_total);
  HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_total));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipSetDevice(kSrcDevice));
  if (use_async) {
    HIP_CHECK(hipMemcpyPeerAsync(dst.ptr() + dst_start, kDstDevice, src.ptr() + kSrcOffset,
                                 kSrcDevice, len, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
  } else {
    HIP_CHECK(hipMemcpyPeer(dst.ptr() + dst_start, kDstDevice, src.ptr() + kSrcOffset, kSrcDevice,
                            len));
  }

  HIP_CHECK(hipSetDevice(kDstDevice));
  REQUIRE(CountDeviceMismatches(dst.ptr(), dst_total, dst_start, len, kSrcOffset, salt) == 0);
}
