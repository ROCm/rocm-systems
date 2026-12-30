/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <vector>

#include "memcpy2d_tests_common.hh"

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>
#include <resource_guards.hh>
#include <utils.hh>

HIP_TEST_CASE(Unit_hipMemcpy2D_Positive_Basic) {
  constexpr bool async = false;

  SECTION("Device to Host") { Memcpy2DDeviceToHostShell<async>(hipMemcpy2D); }

  SECTION("Device to Device") {
    SECTION("Peer access enabled") { Memcpy2DDeviceToDeviceShell<async, true>(hipMemcpy2D); }
  }

  SECTION("Host to Device") { Memcpy2DHostToDeviceShell<async>(hipMemcpy2D); }

  SECTION("Host to Host") { Memcpy2DHostToHostShell<async>(hipMemcpy2D); }
}

HIP_TEST_CASE(Unit_hipMemcpy2D_Positive_Synchronization_Behavior) {
  HIP_CHECK(hipDeviceSynchronize());

  SECTION("Host to Device") { Memcpy2DHtoDSyncBehavior(hipMemcpy2D, true); }

  SECTION("Device to Host") {
    Memcpy2DDtoHPageableSyncBehavior(hipMemcpy2D, true);
    Memcpy2DDtoHPinnedSyncBehavior(hipMemcpy2D, true);
  }

  SECTION("Device to Device") {
    Memcpy2DDtoDSyncBehavior(hipMemcpy2D, false);
  }

#if HT_NVIDIA  // Disabled on AMD due to defect - EXSWHTEC-232
  SECTION("Host to Host") { Memcpy2DHtoHSyncBehavior(hipMemcpy2D, true); }
#endif
}

HIP_TEST_CASE(Unit_hipMemcpy2D_Positive_Parameters) {
  constexpr bool async = false;
  Memcpy2DZeroWidthHeight<async>(hipMemcpy2D);
}

HIP_TEST_CASE(Unit_hipMemcpy2D_Negative_Parameters) {
  constexpr size_t cols = 128;
  constexpr size_t rows = 128;

  constexpr auto NegativeTests = [](void* dst, size_t dpitch, const void* src, size_t spitch,
                                    size_t width, size_t height, hipMemcpyKind kind) {
    SECTION("dst == nullptr") {
      HIP_CHECK_ERROR(hipMemcpy2D(nullptr, dpitch, src, spitch, width, height, kind),
                      hipErrorInvalidValue);
    }

    SECTION("src == nullptr") {
      HIP_CHECK_ERROR(hipMemcpy2D(dst, dpitch, nullptr, spitch, width, height, kind),
                      hipErrorInvalidValue);
    }

    SECTION("dpitch < width") {
      HIP_CHECK_ERROR(hipMemcpy2D(dst, width - 1, src, spitch, width, height, kind),
                      hipErrorInvalidPitchValue);
    }

    SECTION("spitch < width") {
      HIP_CHECK_ERROR(hipMemcpy2D(dst, dpitch, src, width - 1, width, height, kind),
                      hipErrorInvalidPitchValue);
    }

    SECTION("dpitch > max pitch") {
      int attr = 0;
      HIP_CHECK(hipDeviceGetAttribute(&attr, hipDeviceAttributeMaxPitch, 0));
      HIP_CHECK_ERROR(
          hipMemcpy2D(dst, static_cast<size_t>(attr) + 1, src, spitch, width, height, kind),
          hipErrorInvalidValue);
    }

    SECTION("spitch > max pitch") {
      int attr = 0;
      HIP_CHECK(hipDeviceGetAttribute(&attr, hipDeviceAttributeMaxPitch, 0));
      HIP_CHECK_ERROR(
          hipMemcpy2D(dst, dpitch, src, static_cast<size_t>(attr) + 1, width, height, kind),
          hipErrorInvalidValue);
    }

#if HT_NVIDIA  // Disabled on AMD due to defect - EXSWHTEC-234
    SECTION("Invalid MemcpyKind") {
      HIP_CHECK_ERROR(
          hipMemcpy2D(dst, dpitch, src, spitch, width, height, static_cast<hipMemcpyKind>(-1)),
          hipErrorInvalidMemcpyDirection);
    }
#endif
  };

  SECTION("Host to Device") {
    LinearAllocGuard2D<int> device_alloc(cols, rows);
    LinearAllocGuard<int> host_alloc(LinearAllocs::hipHostMalloc, device_alloc.pitch() * rows);
    NegativeTests(device_alloc.ptr(), device_alloc.pitch(), host_alloc.ptr(), device_alloc.pitch(),
                  device_alloc.width(), device_alloc.height(), hipMemcpyHostToDevice);
  }

  SECTION("Device to Host") {
    LinearAllocGuard2D<int> device_alloc(cols, rows);
    LinearAllocGuard<int> host_alloc(LinearAllocs::hipHostMalloc, device_alloc.pitch() * rows);
    NegativeTests(host_alloc.ptr(), device_alloc.pitch(), device_alloc.ptr(), device_alloc.pitch(),
                  device_alloc.width(), device_alloc.height(), hipMemcpyDeviceToHost);
  }

  SECTION("Host to Host") {
    LinearAllocGuard<int> src_alloc(LinearAllocs::hipHostMalloc, cols * rows * sizeof(int));
    LinearAllocGuard<int> dst_alloc(LinearAllocs::hipHostMalloc, cols * rows * sizeof(int));
    NegativeTests(dst_alloc.ptr(), cols * sizeof(int), src_alloc.ptr(), cols * sizeof(int),
                  cols * sizeof(int), rows, hipMemcpyHostToHost);
  }

  SECTION("Device to Device") {
    LinearAllocGuard2D<int> src_alloc(cols, rows);
    LinearAllocGuard2D<int> dst_alloc(cols, rows);
    NegativeTests(dst_alloc.ptr(), dst_alloc.pitch(), src_alloc.ptr(), src_alloc.pitch(),
                  dst_alloc.width(), dst_alloc.height(), hipMemcpyDeviceToDevice);
  }
}

/*
 * Device-to-device copies whose source and destination start at byte offsets with no common
 * alignment, with pitches that aren't multiples of 16, sized from 1 KiB per compute unit up, where
 * the runtime copies 16-byte chunks with unaligned loads. Checks every byte of the destination
 * allocation against a host reference, including the padding between rows.
 */
HIP_TEST_CASE(Unit_hipMemcpy2D_Positive_UnalignedDeviceToDevice) {
  int computeUnits = 0;
  HIP_CHECK(hipDeviceGetAttribute(&computeUnits, hipDeviceAttributeMultiprocessorCount, 0));
  const size_t width = GENERATE(17, 1000, 4097);
  const size_t scale = GENERATE(1, 4);
  const auto offsets = GENERATE(table<size_t, size_t>({{7, 11}, {0, 13}, {5, 0}}));
  const size_t srcOffset = std::get<0>(offsets);
  const size_t dstOffset = std::get<1>(offsets);
  const size_t height = scale * computeUnits * 1024 / width + 1;
  const size_t srcPitch = width + 3;
  const size_t dstPitch = width + 21;
  const size_t srcSize = srcOffset + srcPitch * height + 32;
  const size_t dstSize = dstOffset + dstPitch * height + 32;
  constexpr uint8_t paddingVal = 0x3C;

  std::vector<uint8_t> src_h(srcSize);
  for (size_t i = 0; i < srcSize; i++) {
    src_h[i] = static_cast<uint8_t>(i * 131 + (i >> 9));
  }
  LinearAllocGuard<uint8_t> src_d(LinearAllocs::hipMalloc, srcSize);
  LinearAllocGuard<uint8_t> dst_d(LinearAllocs::hipMalloc, dstSize);
  HIP_CHECK(hipMemcpy(src_d.ptr(), src_h.data(), srcSize, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dst_d.ptr(), paddingVal, dstSize));

  HIP_CHECK(hipMemcpy2D(dst_d.ptr() + dstOffset, dstPitch, src_d.ptr() + srcOffset, srcPitch, width,
                        height, hipMemcpyDeviceToDevice));

  std::vector<uint8_t> dst_h(dstSize);
  HIP_CHECK(hipMemcpy(dst_h.data(), dst_d.ptr(), dstSize, hipMemcpyDeviceToHost));
  std::vector<uint8_t> expected(dstSize, paddingVal);
  for (size_t row = 0; row < height; row++) {
    std::copy_n(src_h.begin() + srcOffset + row * srcPitch, width,
                expected.begin() + dstOffset + row * dstPitch);
  }
  const auto mismatch = std::mismatch(dst_h.begin(), dst_h.end(), expected.begin());
  INFO("width " << width << " height " << height << " offsets " << srcOffset << "/" << dstOffset
                << ": first mismatch at byte " << (mismatch.first - dst_h.begin()));
  REQUIRE(mismatch.first == dst_h.end());
}

HIP_TEST_CASE(Unit_hipMemcpy2D_Capture) {

  constexpr size_t width = 16;
  constexpr size_t height = 16;

  LinearAllocGuard2D<int> device_alloc(width, height);
  LinearAllocGuard<int> host_alloc(LinearAllocs::hipHostMalloc, device_alloc.pitch() * width);

  hipError_t memcpy_err = hipSuccess;
  BEGIN_CAPTURE_SYNC(memcpy_err, false);
  HIP_CHECK_ERROR(
      hipMemcpy2D(device_alloc.ptr(), device_alloc.pitch(), host_alloc.ptr(), device_alloc.pitch(),
                  device_alloc.width(), device_alloc.height(), hipMemcpyHostToDevice),
      memcpy_err);
  END_CAPTURE_SYNC(memcpy_err);
}

/**
 * Test Description
 * ------------------------
 *  - A tall, one-byte-wide host<->device rect has pitches that aren't dword aligned. The SDMA
 *    rect copy can't take those; the copy must still be correct. Checks the data both ways.
 *    Performance_hipMemcpy2D_NarrowTallHostRect bounds the time.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpy2D.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpy2D_Positive_NarrowTallHostRect) {
  constexpr size_t kHeight = 1 << 20;
  constexpr size_t kHostPitch = 1;
  constexpr size_t kDevPitch = 3;
  const hipMemcpyKind kind = GENERATE(hipMemcpyHostToDevice, hipMemcpyDeviceToHost);

  LinearAllocGuard<uint8_t> host_src(LinearAllocs::hipHostMalloc, kHeight * kHostPitch);
  LinearAllocGuard<uint8_t> host_dst(LinearAllocs::hipHostMalloc, kHeight * kHostPitch);
  LinearAllocGuard<uint8_t> dev(LinearAllocs::hipMalloc, kHeight * kDevPitch);
  for (size_t i = 0; i < kHeight; i++) {
    host_src.host_ptr()[i] = static_cast<uint8_t>(i * 13 + 1);
    host_dst.host_ptr()[i] = 0;
  }

  if (kind == hipMemcpyDeviceToHost) {
    HIP_CHECK(hipMemcpy2D(dev.ptr(), kDevPitch, host_src.host_ptr(), kHostPitch, 1, kHeight,
                          hipMemcpyHostToDevice));
  }
  if (kind == hipMemcpyHostToDevice) {
    HIP_CHECK(hipMemcpy2D(dev.ptr(), kDevPitch, host_src.host_ptr(), kHostPitch, 1, kHeight,
                          hipMemcpyHostToDevice));
  } else {
    HIP_CHECK(hipMemcpy2D(host_dst.host_ptr(), kHostPitch, dev.ptr(), kDevPitch, 1, kHeight,
                          hipMemcpyDeviceToHost));
  }
  if (kind == hipMemcpyHostToDevice) {
    HIP_CHECK(hipMemcpy2D(host_dst.host_ptr(), kHostPitch, dev.ptr(), kDevPitch, 1, kHeight,
                          hipMemcpyDeviceToHost));
  }

  for (size_t i = 0; i < kHeight; i++) {
    if (host_dst.host_ptr()[i] != host_src.host_ptr()[i]) {
      INFO("row " << i);
      REQUIRE(host_dst.host_ptr()[i] == host_src.host_ptr()[i]);
    }
  }
}

namespace {

// The rects below reach tens of GiB, so the destination is checked on the device rather
// than copied back to the host.
__global__ void CountRectMismatches(const uint8_t* buf, size_t total, size_t pitch, size_t width,
                                    uint8_t row_expected, uint8_t gap_expected,
                                    unsigned long long* mismatches) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  unsigned long long local = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const uint8_t expected =
        ((pitch == width) || ((i % pitch) < width)) ? row_expected : gap_expected;
    if (buf[i] != expected) ++local;
  }
  if (local != 0) {
    atomicAdd(mismatches, local);
  }
}

// LinearAllocGuard fails the test when hipMalloc fails, but a rect that fits in the free
// memory hipMemGetInfo reports can still exceed the largest allocation available.
template <typename T> struct DeviceBuffer {
  T* ptr = nullptr;
  ~DeviceBuffer() { static_cast<void>(hipFree(ptr)); }
  bool Allocate(size_t bytes) { return hipMalloc(&ptr, bytes) == hipSuccess; }
};

void CheckWideRectCopy(size_t width, size_t height, size_t gap) {
  constexpr uint8_t kSrcFill = 0xAB;
  constexpr uint8_t kDstFill = 0x11;

  // Leave room for the verification kernel to launch. hipMalloc can report success for a
  // rect that does not leave any, and the launch then fails instead.
  constexpr size_t kHeadroom = size_t{1} << 30;

  const size_t pitch = width + gap;
  const size_t bytes = pitch * height;

  size_t free_bytes = 0;
  HIP_CHECK(hipMemGetInfo(&free_bytes, nullptr));
  if ((free_bytes < kHeadroom) || (bytes > (free_bytes - kHeadroom) / 2)) {
    HIP_SKIP_TEST("not enough free device memory for a rect this wide");
    return;
  }

  DeviceBuffer<uint8_t> src, dst;
  DeviceBuffer<unsigned long long> mismatches;
  if (!src.Allocate(bytes) || !dst.Allocate(bytes) ||
      !mismatches.Allocate(sizeof(unsigned long long))) {
    HIP_SKIP_TEST("device cannot allocate two buffers for a rect this wide");
    return;
  }

  HIP_CHECK(hipMemset(src.ptr, kSrcFill, bytes));
  HIP_CHECK(hipMemset(dst.ptr, kDstFill, bytes));
  HIP_CHECK(hipMemset(mismatches.ptr, 0, sizeof(unsigned long long)));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(
      hipMemcpy2D(dst.ptr, pitch, src.ptr, pitch, width, height, hipMemcpyDeviceToDevice));
  HIP_CHECK(hipDeviceSynchronize());

  CountRectMismatches<<<4096, 256>>>(dst.ptr, bytes, pitch, width, kSrcFill, kDstFill,
                                     mismatches.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  unsigned long long host_mismatches = 0;
  HIP_CHECK(hipMemcpy(&host_mismatches, mismatches.ptr, sizeof(host_mismatches),
                      hipMemcpyDeviceToHost));

  INFO("width " << width << " height " << height << " pitch " << pitch << ": "
                << host_mismatches << " of " << bytes << " destination bytes are wrong");
  REQUIRE(host_mismatches == 0);
}

}  // namespace

/*
 * Device-to-device copies whose rows hold 2^32 elements or more, at each of the three element
 * sizes the runtime picks from the width and pitch alignment, and whose row count reaches 2^32.
 * The dispatch grid is 32 bit per dimension, so these wrapped and copied a fraction of the rect
 * while still returning hipSuccess. Checks every byte of the destination on the device, including
 * the padding between rows.
 */
HIP_TEST_CASE(Unit_hipMemcpy2D_Positive_RowOver4GiElements) {
  constexpr size_t kGi = size_t{1} << 30;

  SECTION("1-byte elements, 4 GiB + 1 row") { CheckWideRectCopy(4 * kGi + 1, 1, 0); }

  SECTION("4-byte elements, 16 GiB + 4 row") { CheckWideRectCopy(16 * kGi + 4, 1, 0); }

  SECTION("16-byte elements, 64 GiB + 16 row") { CheckWideRectCopy(64 * kGi + 16, 1, 0); }

  // Too many rows for the per-row chunking to cover the slice, which falls back to the
  // one-work-item-per-element grid.
  SECTION("4 GiB + 1 row, 16 rows") { CheckWideRectCopy(4 * kGi + 1, 16, 0); }

  SECTION("4 GiB + 1 row, 16 rows, padded pitch") { CheckWideRectCopy(4 * kGi + 1, 16, 4096); }

  SECTION("1-byte row, 2^32 rows") { CheckWideRectCopy(1, size_t{1} << 32, 0); }
}
