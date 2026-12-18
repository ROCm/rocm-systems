/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>
#include <resource_guards.hh>
#include <utils.hh>
#include "memcpyBatchAsync_common.hh"
#include "batch_source_lifetime_common.hh"
#include "stream_copy_gate.hh"

/**
 * @addtogroup hipMemcpyBatchAsync hipMemcpyBatchAsync
 * @{
 * @ingroup MemoryTest
 * `hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes,
 * size_t count, hipMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
 * size_t* failIdx, hipStream_t stream __dparm(0))`
 *
 * Perform a batch of 1D copies.
 */

namespace {

constexpr size_t kOneKiB = 1024;
constexpr size_t kSmallCopySize = 4 * kOneKiB;
constexpr size_t kMediumCopySize = 32 * kOneKiB;
constexpr size_t kLargeCopySize = 512 * kOneKiB;
constexpr int kPatternValue = 0x42;

struct BatchConfig {
  size_t copy_count;
  size_t copy_size;
};

enum class PointerPattern {
  kBasePointers,
  kOffsetPointers,
  kUnalignedPointers,
  kBroadcastSource,
};

std::vector<std::pair<int, int>> GetPeerAccessibleDevicePairs() {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  const int device_count = HipTest::getDeviceCount();
  std::vector<std::pair<int, int>> peer_pairs;
  for (int src_device = 0; src_device < device_count; ++src_device) {
    for (int dst_device = 0; dst_device < device_count; ++dst_device) {
      if (src_device == dst_device) {
        continue;
      }
      int can_access_peer = 0;
      HIP_CHECK(hipDeviceCanAccessPeer(&can_access_peer, src_device, dst_device));
      if (can_access_peer != 0) {
        peer_pairs.emplace_back(src_device, dst_device);
      }
    }
  }

  if (peer_pairs.empty()) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
  }
  return peer_pairs;
}

std::vector<LinearAllocGuard<int>> AllocateBatchBuffers(LinearAllocs allocation_type,
                                                        const BatchConfig& config,
                                                        size_t extra_bytes = 0) {
  std::vector<LinearAllocGuard<int>> allocations;

  for (size_t i = 0; i < config.copy_count; ++i) {
    allocations.emplace_back(allocation_type, config.copy_size + extra_bytes);
  }

  return allocations;
}

std::vector<void*> MakeBatchPtrs(std::vector<LinearAllocGuard<int>>& allocations,
                                 size_t offset_bytes = 0) {
  std::vector<void*> ptrs;

  for (LinearAllocGuard<int>& allocation : allocations) {
    ptrs.push_back(static_cast<void*>(reinterpret_cast<char*>(allocation.ptr()) + offset_bytes));
  }

  return ptrs;
}

void FillDeviceBuffers(const std::vector<void*>& ptrs, size_t copy_size, int value) {
  const size_t copy_elements = copy_size / sizeof(int);
  std::vector<int> source(copy_elements);

  for (size_t i = 0; i < ptrs.size(); ++i) {
    std::fill(source.begin(), source.end(), value + static_cast<int>(i));
    HIP_CHECK(hipMemcpy(ptrs[i], source.data(), copy_size, hipMemcpyHostToDevice));
  }
}

void FillHostBuffers(std::vector<LinearAllocGuard<int>>& buffers, size_t copy_size,
                     int value = kPatternValue) {
  const size_t copy_elements = copy_size / sizeof(int);

  for (size_t i = 0; i < buffers.size(); ++i) {
    std::fill_n(buffers[i].host_ptr(), copy_elements, value + static_cast<int>(i));
  }
}

void VerifyArrayFromBothEnds(const int* values, size_t copy_elements, int expected,
                             size_t copy_index) {
  for (size_t offset = 0; offset < (copy_elements + 1) / 2; ++offset) {
    const size_t front_index = offset;
    const size_t back_index = copy_elements - 1 - offset;

    if (values[front_index] != expected) {
      INFO("Array failure at copy index " << copy_index << ", element " << front_index);
      REQUIRE(values[front_index] == expected);
    }

    if (front_index != back_index && values[back_index] != expected) {
      INFO("Array failure at copy index " << copy_index << ", element " << back_index);
      REQUIRE(values[back_index] == expected);
    }
  }
}

void VerifyDeviceBuffers(const std::vector<void*>& ptrs, size_t copy_size,
                         int expected = kPatternValue, bool add_index = true) {
  const size_t copy_elements = copy_size / sizeof(int);
  std::vector<int> result(copy_elements);

  for (size_t i = 0; i < ptrs.size(); ++i) {
    HIP_CHECK(hipMemcpy(result.data(), ptrs[i], copy_size, hipMemcpyDeviceToHost));
    const int value = expected + (add_index ? static_cast<int>(i) : 0);
    VerifyArrayFromBothEnds(result.data(), copy_elements, value, i);
  }
}

void VerifyHostBuffers(std::vector<LinearAllocGuard<int>>& buffers, size_t copy_size,
                       int expected = kPatternValue) {
  const size_t copy_elements = copy_size / sizeof(int);

  for (size_t i = 0; i < buffers.size(); ++i) {
    VerifyArrayFromBothEnds(buffers[i].host_ptr(), copy_elements, expected + static_cast<int>(i),
                            i);
  }
}

}  // namespace

/**
 * Test Description
 * ------------------------
 * - Verifies API-level negative validation for hipMemcpyBatchAsync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Negative) {
  constexpr size_t kCount = 3;

  StreamGuard stream_guard(Streams::created);
  std::array<LinearAllocGuard<int>, kCount> src_allocs;
  std::array<LinearAllocGuard<int>, kCount> dst_allocs;
  std::array<void*, kCount> src_ptrs{};
  std::array<void*, kCount> dst_ptrs{};
  std::array<size_t, kCount> sizes{};

  for (size_t i = 0; i < kCount; ++i) {
    src_allocs[i] = LinearAllocGuard<int>(LinearAllocs::hipMalloc, kSmallCopySize);
    dst_allocs[i] = LinearAllocGuard<int>(LinearAllocs::hipMalloc, kSmallCopySize);
    src_ptrs[i] = src_allocs[i].ptr();
    dst_ptrs[i] = dst_allocs[i].ptr();
    sizes[i] = kSmallCopySize;
  }

  size_t attrs_idxs[1] = {0};

  SECTION("Null destination array") {
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(nullptr, src_ptrs.data(), sizes.data(), kCount, nullptr,
                                        attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Null source array") {
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), nullptr, sizes.data(), kCount, nullptr,
                                        attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Null sizes array") {
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), nullptr, kCount, nullptr,
                                        attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Zero count") {
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), 0, nullptr,
                                        attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Null destination element") {
    dst_ptrs[1] = nullptr;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Null source element") {
    src_ptrs[1] = nullptr;
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, &fail_idx, stream_guard.stream()),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == 1);
  }

  SECTION("Zero size first copy") {
    sizes[0] = 0;
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, &fail_idx, stream_guard.stream()),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == 0);
  }

  SECTION("Zero size middle copy") {
    sizes[1] = 0;
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, &fail_idx, stream_guard.stream()),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == 1);
  }

  SECTION("Zero size last copy") {
    sizes[2] = 0;
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, &fail_idx, stream_guard.stream()),
                    hipErrorInvalidValue);
    REQUIRE(fail_idx == 2);
  }

  SECTION("Null fail index on zero size") {
    sizes[1] = 0;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Source range exceeds allocation") {
    src_ptrs[1] = static_cast<void*>(src_allocs[1].ptr() + 1);
    sizes[1] = kSmallCopySize;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("Destination range exceeds allocation") {
    dst_ptrs[1] = static_cast<void*>(dst_allocs[1].ptr() + 1);
    sizes[1] = kSmallCopySize;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        nullptr, attrs_idxs, 0, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies attribute array validation for hipMemcpyBatchAsync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Attrs_Negative) {
  constexpr size_t kCount = 2;
  BatchConfig config{kCount, kSmallCopySize};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);
  std::array<hipMemcpyAttributes, 3> attrs{
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault},
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault},
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault},
  };
  std::array<size_t, 3> attrs_idxs{0, 1, 2};

  SECTION("Null attrs with nonzero numAttrs") {
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(
        hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, nullptr,
                            attrs_idxs.data(), 1, &fail_idx, stream_guard.stream()),
        hipErrorInvalidValue);
    REQUIRE(fail_idx == SIZE_MAX);  // batch-wide error
  }

  SECTION("Null attrsIdxs with nonzero numAttrs") {
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount,
                                        attrs.data(), nullptr, 1, nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  SECTION("First attrsIdxs entry is not zero") {
    attrs_idxs[0] = 1;
    HIP_CHECK_ERROR(
        hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, attrs.data(),
                            attrs_idxs.data(), 1, nullptr, stream_guard.stream()),
        hipErrorInvalidValue);
  }

  SECTION("numAttrs exceeds count") {
    HIP_CHECK_ERROR(
        hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, attrs.data(),
                            attrs_idxs.data(), kCount + 1, nullptr, stream_guard.stream()),
        hipErrorInvalidValue);
  }

  SECTION("attrsIdxs is not monotonic") {
    attrs_idxs[1] = 0;
    HIP_CHECK_ERROR(
        hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, attrs.data(),
                            attrs_idxs.data(), 2, nullptr, stream_guard.stream()),
        hipErrorInvalidValue);
  }

  SECTION("attrsIdxs entry is out of range") {
    attrs_idxs[1] = kCount;
    HIP_CHECK_ERROR(
        hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, attrs.data(),
                            attrs_idxs.data(), 2, nullptr, stream_guard.stream()),
        hipErrorInvalidValue);
  }

  SECTION("Invalid source access order") {
    attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderInvalid;
    HIP_CHECK_ERROR(
        hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, attrs.data(),
                            attrs_idxs.data(), 1, nullptr, stream_guard.stream()),
        hipErrorInvalidValue);
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies D2D batch copies across generated copy sizes, counts, pointer
 * patterns, and copy flags.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2D_Functional) {
  const size_t copy_count = GENERATE(1, 8);
  const size_t copy_size = GENERATE(kSmallCopySize, kMediumCopySize, kLargeCopySize);
  const PointerPattern pointer_pattern =
      GENERATE(PointerPattern::kBasePointers, PointerPattern::kOffsetPointers,
               PointerPattern::kUnalignedPointers, PointerPattern::kBroadcastSource);
#if HT_AMD
  const hipMemcpyFlags flag = GENERATE(hipMemcpyFlagDefault, hipMemcpyFlagExtPreferCE);
#else
  const hipMemcpyFlags flag = hipMemcpyFlagDefault;
#endif
  const size_t offset_bytes = pointer_pattern == PointerPattern::kOffsetPointers      ? sizeof(int)
                              : pointer_pattern == PointerPattern::kUnalignedPointers ? 1
                                                                                      : 0;

  BatchConfig config{copy_count, copy_size};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> src =
      AllocateBatchBuffers(LinearAllocs::hipMalloc, config, offset_bytes);
  std::vector<LinearAllocGuard<int>> dst =
      AllocateBatchBuffers(LinearAllocs::hipMalloc, config, offset_bytes);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src, offset_bytes);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst, offset_bytes);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);
  size_t attrs_idxs[1] = {0};
  hipMemcpyAttributes attr{
      hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag)};

  if (pointer_pattern == PointerPattern::kBroadcastSource) {
    FillDeviceBuffers(src_ptrs, copy_size, kPatternValue);
    void* broadcast_src = src_ptrs.front();
    std::fill(src_ptrs.begin(), src_ptrs.end(), broadcast_src);
  } else {
    FillDeviceBuffers(src_ptrs, copy_size, kPatternValue);
  }

  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, &attr,
                                attrs_idxs, 1, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  if (pointer_pattern == PointerPattern::kBroadcastSource) {
    VerifyDeviceBuffers(dst_ptrs, copy_size, kPatternValue, false);
  } else {
    VerifyDeviceBuffers(dst_ptrs, copy_size);
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies H2D batch copies across generated host source allocation types,
 * copy counts, and copy sizes.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_H2D_Functional) {
  const LinearAllocs host_alloc_type = GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc);
  const size_t copy_count = GENERATE(1, 8);
  const size_t copy_size = GENERATE(kSmallCopySize, kMediumCopySize, kLargeCopySize);

  BatchConfig config{copy_count, copy_size};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(host_alloc_type, config);
  std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);

  FillHostBuffers(src, copy_size);

  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, nullptr,
                                nullptr, 0, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  VerifyDeviceBuffers(dst_ptrs, copy_size);
}

namespace {
__global__ void CopyIntsKernel(int* out, const int* in, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    out[i] = in[i];
  }
}
}  // namespace

/**
 * Test Description
 * ------------------------
 * - A single-op batch (one SDMA completion signal) must still order later work on the stream:
 *   a kernel reading the H2D destination, an event recorded after a D2H batch, and stream sync.
 *   Work is queued behind a delay kernel so the copies are still pending when it is issued.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_SingleOp_OrdersLaterWork) {
  constexpr size_t kCount = (4u << 20) / sizeof(int);
  constexpr size_t kBytes = kCount * sizeof(int);
  // The launch checks below read the sticky last error; drop one left by an earlier test
  static_cast<void>(hipGetLastError());
  StreamGuard stream_guard(Streams::created);
  const hipStream_t stream = stream_guard.stream();
  LinearAllocGuard<int> host_src(LinearAllocs::hipHostMalloc, kBytes);
  LinearAllocGuard<int> host_dst(LinearAllocs::hipHostMalloc, kBytes);
  LinearAllocGuard<int> dev_a(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<int> dev_b(LinearAllocs::hipMalloc, kBytes);
  for (size_t i = 0; i < kCount; i++) host_src.host_ptr()[i] = static_cast<int>(i * 7 + 1);
  std::fill_n(host_dst.host_ptr(), kCount, 0);
  HIP_CHECK(hipMemset(dev_b.ptr(), 0, kBytes));

  hipEvent_t done;
  HIP_CHECK(hipEventCreate(&done));
  for (int iter = 0; iter < 3; iter++) {
    LaunchDelayKernel(std::chrono::milliseconds(50), stream);
    void* h2d_dst[] = {dev_a.ptr()};
    void* h2d_src[] = {host_src.host_ptr()};
    size_t sizes[] = {kBytes};
    HIP_CHECK(hipMemcpyBatchAsync(h2d_dst, h2d_src, sizes, 1, nullptr, nullptr, 0, nullptr,
                                  stream));
    CopyIntsKernel<<<256, 256, 0, stream>>>(dev_b.ptr(), dev_a.ptr(), kCount);
    HIP_CHECK(hipGetLastError());
    void* d2h_dst[] = {host_dst.host_ptr()};
    void* d2h_src[] = {dev_b.ptr()};
    HIP_CHECK(hipMemcpyBatchAsync(d2h_dst, d2h_src, sizes, 1, nullptr, nullptr, 0, nullptr,
                                  stream));
    HIP_CHECK(hipEventRecord(done, stream));
    HIP_CHECK(hipEventSynchronize(done));
    for (size_t i = 0; i < kCount; i++) {
      if (host_dst.host_ptr()[i] != static_cast<int>(i * 7 + 1)) {
        INFO("iter " << iter << " index " << i);
        REQUIRE(host_dst.host_ptr()[i] == static_cast<int>(i * 7 + 1));
      }
    }
    std::fill_n(host_dst.host_ptr(), kCount, 0);
    HIP_CHECK(hipMemsetAsync(dev_b.ptr(), 0, kBytes, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  HIP_CHECK(hipEventDestroy(done));
}

/**
 * Test Description
 * ------------------------
 * - Verifies that pageable H2D source access is complete before
 * hipMemcpyBatchAsync returns when srcAccessOrder is DuringApiCall.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_H2D_Pageable_DuringApiCall_SourceAccess) {
  constexpr size_t copy_count = 8;
  constexpr size_t copy_size = kLargeCopySize;
  constexpr int kOriginalValue = 17;
  constexpr int kAlteredValue = 23;
  BatchConfig config{copy_count, copy_size};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::malloc, config);
  std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);
  size_t attrs_idxs[1] = {0};
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderDuringApiCall, {}, {}, hipMemcpyFlagDefault};

  FillHostBuffers(src, copy_size, kOriginalValue);

  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, &attr,
                                attrs_idxs, 1, nullptr, stream_guard.stream()));
  FillHostBuffers(src, copy_size, kAlteredValue);
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  VerifyDeviceBuffers(dst_ptrs, copy_size, kOriginalValue);
  VerifyHostBuffers(src, copy_size, kAlteredValue);
}

/**
 * Test Description
 * ------------------------
 * - Verifies that pageable H2D source access observes previous same-stream
 * writes to the source when srcAccessOrder is Stream.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_H2D_Pageable_Stream_SourceAccess) {
  constexpr size_t copy_count = 1;
  size_t copy_size = GENERATE(kSmallCopySize, kLargeCopySize);
  constexpr int kStreamProducedValue = 47;
  BatchConfig config{copy_count, copy_size};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> producer =
      AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::malloc, config);
  std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);
  size_t attrs_idxs[1] = {0};
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault};

  FillDeviceBuffers(MakeBatchPtrs(producer), copy_size, kStreamProducedValue);

  for (size_t i = 0; i < copy_count; ++i) {
    HIP_CHECK(hipMemcpyAsync(src_ptrs[i], producer[i].ptr(), copy_size, hipMemcpyDeviceToHost,
                             stream_guard.stream()));
  }
  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, &attr,
                                attrs_idxs, 1, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  VerifyDeviceBuffers(dst_ptrs, copy_size, kStreamProducedValue);
}

/**
 * Test Description
 * ------------------------
 * - Verifies D2H batch copies across generated host destination allocation
 * types, copy counts, and copy sizes.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2H_Functional) {
  const LinearAllocs host_alloc_type = GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc);
  const size_t copy_count = GENERATE(1, 8);
  const size_t copy_size = GENERATE(kSmallCopySize, kMediumCopySize, kLargeCopySize);

  BatchConfig config{copy_count, copy_size};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
  std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(host_alloc_type, config);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);

  FillDeviceBuffers(src_ptrs, copy_size, kPatternValue);

  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, nullptr,
                                nullptr, 0, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  VerifyHostBuffers(dst, copy_size);
}

/**
 * Test Description
 * ------------------------
 * - A batch of 64 pageable (malloc) entries, H2D and D2H interleaved, with mixed and odd sizes
 *   from 1 KB to 64 KB plus a few larger ones. The small entries go through the stream's staging
 *   buffer and fill more than one staging chunk; the larger ones take the per-entry path. The
 *   stream is created after five others, so it shares a pooled HW queue. The batch is queued
 *   behind a delay kernel and a memset of the D2H sources, so the D2H entries must wait for
 *   earlier stream work.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Pageable_MixedChunks) {
  constexpr size_t kEntries = 64;
  constexpr size_t kSizes[] = {kOneKiB + 3,        4 * kOneKiB,       12 * kOneKiB + 5,
                               32 * kOneKiB,       48 * kOneKiB + 17, 64 * kOneKiB,
                               40 * kOneKiB + 1,   200 * kOneKiB + 9};
  std::vector<StreamGuard> other_streams;
  for (int i = 0; i < 5; i++) other_streams.emplace_back(Streams::created);
  StreamGuard stream_guard(Streams::created);
  const hipStream_t stream = stream_guard.stream();

  std::vector<size_t> sizes(kEntries);
  std::vector<std::vector<uint8_t>> host(kEntries);
  std::vector<void*> dev(kEntries);
  std::vector<void*> dsts(kEntries);
  std::vector<void*> srcs(kEntries);
  auto is_h2d = [](size_t i) { return (i % 3) != 1; };
  auto h2d_byte = [](size_t i, size_t j) { return static_cast<uint8_t>(i * 31 + j * 7 + 1); };
  auto d2h_byte = [](size_t i, int iter) { return static_cast<uint8_t>(0x80 + i + iter); };
  for (size_t i = 0; i < kEntries; i++) {
    sizes[i] = kSizes[(i * 5) % std::size(kSizes)];
    host[i].resize(sizes[i]);
    HIP_CHECK(hipMalloc(&dev[i], sizes[i]));
    dsts[i] = is_h2d(i) ? dev[i] : host[i].data();
    srcs[i] = is_h2d(i) ? static_cast<void*>(host[i].data()) : dev[i];
  }

  for (int iter = 0; iter < 3; iter++) {
    for (size_t i = 0; i < kEntries; i++) {
      if (is_h2d(i)) {
        for (size_t j = 0; j < sizes[i]; j++) host[i][j] = h2d_byte(i, j + iter);
        HIP_CHECK(hipMemset(dev[i], 0, sizes[i]));
      } else {
        std::fill(host[i].begin(), host[i].end(), 0);
      }
    }
    LaunchDelayKernel(std::chrono::milliseconds(20), stream);
    for (size_t i = 0; i < kEntries; i++) {
      if (!is_h2d(i)) HIP_CHECK(hipMemsetAsync(dev[i], d2h_byte(i, iter), sizes[i], stream));
    }
    HIP_CHECK(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kEntries, nullptr,
                                  nullptr, 0, nullptr, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    for (size_t i = 0; i < kEntries; i++) {
      INFO("iter " << iter << " entry " << i << " size " << sizes[i]);
      if (is_h2d(i)) {
        std::vector<uint8_t> back(sizes[i]);
        HIP_CHECK(hipMemcpy(back.data(), dev[i], sizes[i], hipMemcpyDeviceToHost));
        for (size_t j = 0; j < sizes[i]; j++) {
          if (back[j] != h2d_byte(i, j + iter)) REQUIRE(back[j] == h2d_byte(i, j + iter));
        }
      } else {
        for (size_t j = 0; j < sizes[i]; j++) {
          if (host[i][j] != d2h_byte(i, iter)) REQUIRE(host[i][j] == d2h_byte(i, iter));
        }
      }
    }
  }
  for (void* p : dev) HIP_CHECK(hipFree(p));
}

/**
 * Test Description
 * ------------------------
 * - Batch entries between hipMalloc memory and a hipMemMap'd (VMM) range on the same device,
 *   both directions, at sizes the staged pageable path would take. VMM memory has no host
 *   mapping, so it must not be mistaken for pageable host memory.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Vmm_DeviceMemory) {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  int vmm = 0;
  HIP_CHECK(
      hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, device));
  if (vmm == 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kVmmUnsupported);
  }

  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  size_t granularity = 0;
  HIP_CHECK(hipMemGetAllocationGranularity(&granularity, &prop,
                                           hipMemAllocationGranularityRecommended));
  const size_t vmm_size = std::max(granularity, 256 * kOneKiB);
  void* vmm_ptr = nullptr;
  HIP_CHECK(hipMemAddressReserve(&vmm_ptr, vmm_size, 0, nullptr, 0));
  hipMemGenericAllocationHandle_t handle{};
  HIP_CHECK(hipMemCreate(&handle, vmm_size, &prop, 0));
  HIP_CHECK(hipMemMap(vmm_ptr, vmm_size, 0, handle, 0));
  hipMemAccessDesc desc{};
  desc.location.type = hipMemLocationTypeDevice;
  desc.location.id = device;
  desc.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(vmm_ptr, vmm_size, &desc, 1));

  const size_t copy_size = GENERATE(4 * kOneKiB, 64 * kOneKiB);
  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<uint8_t> dev_a(LinearAllocs::hipMalloc, copy_size);
  LinearAllocGuard<uint8_t> dev_b(LinearAllocs::hipMalloc, copy_size);
  uint8_t* vmm_bytes = static_cast<uint8_t*>(vmm_ptr);
  HIP_CHECK(hipMemset(dev_a.ptr(), 0x5a, copy_size));
  HIP_CHECK(hipMemset(vmm_bytes + copy_size, 0xa5, copy_size));
  HIP_CHECK(hipMemset(vmm_bytes, 0, copy_size));
  HIP_CHECK(hipMemset(dev_b.ptr(), 0, copy_size));

  // hipMalloc -> VMM and VMM -> hipMalloc in one batch
  void* dsts[] = {vmm_bytes, dev_b.ptr()};
  void* srcs[] = {dev_a.ptr(), vmm_bytes + copy_size};
  size_t sizes[] = {copy_size, copy_size};
  HIP_CHECK(hipMemcpyBatchAsync(dsts, srcs, sizes, 2, nullptr, nullptr, 0, nullptr,
                                stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  std::vector<uint8_t> back(copy_size);
  HIP_CHECK(hipMemcpy(back.data(), vmm_bytes, copy_size, hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 0x5a; }));
  HIP_CHECK(hipMemcpy(back.data(), dev_b.ptr(), copy_size, hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 0xa5; }));

  HIP_CHECK(hipMemUnmap(vmm_ptr, vmm_size));
  HIP_CHECK(hipMemRelease(handle));
  HIP_CHECK(hipMemAddressFree(vmm_ptr, vmm_size));
}

/**
 * Test Description
 * ------------------------
 * - Verifies H2H batch copies across independently generated source and
 * destination host allocation types and copy counts.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_H2H_Functional) {
  const LinearAllocs src_alloc_type = GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc);
  const LinearAllocs dst_alloc_type = GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc);
  const size_t copy_count = GENERATE(1, 8);
  const size_t copy_size = kSmallCopySize;

  BatchConfig config{copy_count, copy_size};
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(src_alloc_type, config);
  std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(dst_alloc_type, config);
  std::vector<void*> src_ptrs = MakeBatchPtrs(src);
  std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
  std::vector<size_t> sizes(config.copy_count, config.copy_size);

  FillHostBuffers(src, copy_size);

  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, nullptr,
                                nullptr, 0, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  VerifyHostBuffers(dst, copy_size);
}

/**
 * Test Description
 * ------------------------
 * - Verifies one batch containing H2D, D2D, D2H, and H2H copies.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Mixed_Functional) {
  constexpr size_t copy_size = kMediumCopySize;
  const size_t copy_elements = copy_size / sizeof(int);

  if (HipTest::getDeviceCount() < 3) {
    HIP_SKIP_TEST("Test requires at least three GPUs.");
  }

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);

  LinearAllocGuard<int> h2d_src(LinearAllocs::malloc, copy_size);
  LinearAllocGuard<int> h2d_dst(LinearAllocs::hipMalloc, copy_size);

  HIP_CHECK(hipSetDevice(1));
  LinearAllocGuard<int> d2d_src(LinearAllocs::hipMalloc, copy_size);
  LinearAllocGuard<int> d2d_dst(LinearAllocs::hipMalloc, copy_size);

  HIP_CHECK(hipSetDevice(2));
  LinearAllocGuard<int> d2h_src(LinearAllocs::hipMalloc, copy_size);

  LinearAllocGuard<int> d2h_dst(LinearAllocs::malloc, copy_size);
  LinearAllocGuard<int> h2h_src(LinearAllocs::malloc, copy_size);
  LinearAllocGuard<int> h2h_dst(LinearAllocs::malloc, copy_size);

  HIP_CHECK(hipSetDevice(0));
  std::array<void*, 4> src_ptrs{h2d_src.ptr(), d2d_src.ptr(), d2h_src.ptr(), h2h_src.ptr()};
  std::array<void*, 4> dst_ptrs{h2d_dst.ptr(), d2d_dst.ptr(), d2h_dst.ptr(), h2h_dst.ptr()};
  std::array<size_t, 4> sizes{copy_size, copy_size, copy_size, copy_size};

  std::fill_n(h2d_src.host_ptr(), copy_elements, kPatternValue);
  std::fill_n(h2h_src.host_ptr(), copy_elements, kPatternValue + 3);
  std::vector<int> source(copy_elements);
  std::fill(source.begin(), source.end(), kPatternValue + 1);
  HIP_CHECK(hipMemcpy(d2d_src.ptr(), source.data(), copy_size, hipMemcpyHostToDevice));
  std::fill(source.begin(), source.end(), kPatternValue + 2);
  HIP_CHECK(hipMemcpy(d2h_src.ptr(), source.data(), copy_size, hipMemcpyHostToDevice));

  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), sizes.size(),
                                nullptr, nullptr, 0, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  std::vector<int> result(copy_elements);
  HIP_CHECK(hipMemcpy(result.data(), h2d_dst.ptr(), copy_size, hipMemcpyDeviceToHost));
  VerifyArrayFromBothEnds(result.data(), copy_elements, kPatternValue, 0);
  HIP_CHECK(hipMemcpy(result.data(), d2d_dst.ptr(), copy_size, hipMemcpyDeviceToHost));
  VerifyArrayFromBothEnds(result.data(), copy_elements, kPatternValue + 1, 1);
  VerifyArrayFromBothEnds(d2h_dst.host_ptr(), copy_elements, kPatternValue + 2, 2);
  VerifyArrayFromBothEnds(h2h_dst.host_ptr(), copy_elements, kPatternValue + 3, 3);
}

/**
 * Test Description
 * ------------------------
 * - Verifies default stream behavior, same-stream ordering, and event
 * dependency ordering for hipMemcpyBatchAsync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Stream) {
  constexpr size_t kCount = 2;
  constexpr size_t kCopyElements = kSmallCopySize / sizeof(int);
  BatchConfig config{kCount, kSmallCopySize};
  std::vector<size_t> sizes(config.copy_count, config.copy_size);

  SECTION("Default stream") {
    std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
    std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
    std::vector<void*> src_ptrs = MakeBatchPtrs(src);
    std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);
    FillDeviceBuffers(src_ptrs, kSmallCopySize, kPatternValue);

    HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, nullptr,
                                  nullptr, 0, nullptr, nullptr));
    HIP_CHECK(hipStreamSynchronize(nullptr));

    VerifyDeviceBuffers(dst_ptrs, kSmallCopySize);
  }

  SECTION("Ordering after prior kernel on same stream") {
    StreamGuard stream_guard(Streams::created);
    std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
    std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
    std::vector<void*> src_ptrs = MakeBatchPtrs(src);
    std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);

    static_cast<void>(hipGetLastError());
    for (size_t i = 0; i < kCount; ++i) {
      VectorSet<<<1, 256, 0, stream_guard.stream()>>>(
          static_cast<int*>(src_ptrs[i]), kPatternValue + static_cast<int>(i), kCopyElements);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, nullptr,
                                  nullptr, 0, nullptr, stream_guard.stream()));
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

    VerifyDeviceBuffers(dst_ptrs, kSmallCopySize);
  }

  SECTION("Ordering via event dependency") {
    StreamGuard producer_stream(Streams::created);
    StreamGuard copy_stream(Streams::created);
    EventsGuard events(1);
    std::vector<LinearAllocGuard<int>> src = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
    std::vector<LinearAllocGuard<int>> dst = AllocateBatchBuffers(LinearAllocs::hipMalloc, config);
    std::vector<void*> src_ptrs = MakeBatchPtrs(src);
    std::vector<void*> dst_ptrs = MakeBatchPtrs(dst);

    static_cast<void>(hipGetLastError());
    for (size_t i = 0; i < kCount; ++i) {
      VectorSet<<<1, 256, 0, producer_stream.stream()>>>(
          static_cast<int*>(src_ptrs[i]), kPatternValue + static_cast<int>(i), kCopyElements);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(events[0], producer_stream.stream()));
    HIP_CHECK(hipStreamWaitEvent(copy_stream.stream(), events[0], 0));
    HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), kCount, nullptr,
                                  nullptr, 0, nullptr, copy_stream.stream()));
    HIP_CHECK(hipStreamSynchronize(copy_stream.stream()));

    VerifyDeviceBuffers(dst_ptrs, kSmallCopySize);
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies peer-to-peer batches across peer-accessible device pairs.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_P2P_Functional) {
  const std::vector<std::pair<int, int>> peer_pairs = GetPeerAccessibleDevicePairs();
  const int stream_device = peer_pairs.front().first;
#if HT_AMD
  const hipMemcpyFlags flag = GENERATE(hipMemcpyFlagDefault, hipMemcpyFlagExtPreferCE);
#else
  const hipMemcpyFlags flag = hipMemcpyFlagDefault;
#endif

  constexpr size_t copy_size = kSmallCopySize;
  constexpr size_t batch_count = 2;
  const size_t total_copy_count = peer_pairs.size() * batch_count;
  std::vector<LinearAllocGuard<int>> src_allocations;
  std::vector<LinearAllocGuard<int>> dst_allocations;
  std::vector<void*> src_ptrs;
  std::vector<void*> dst_ptrs;
  std::vector<size_t> sizes(total_copy_count, copy_size);
  hipMemcpyAttributes attr{
      hipMemcpySrcAccessOrderStream, {}, {}, static_cast<unsigned int>(flag)};
  size_t attrs_idxs[1] = {0};

  EnablePeerAccess(peer_pairs);
  for (const auto& [src_device, dst_device] : peer_pairs) {
    for (size_t i = 0; i < batch_count; ++i) {
      HIP_CHECK(hipSetDevice(src_device));
      src_allocations.emplace_back(LinearAllocs::hipMalloc, copy_size);
      src_ptrs.push_back(src_allocations.back().ptr());

      HIP_CHECK(hipSetDevice(dst_device));
      dst_allocations.emplace_back(LinearAllocs::hipMalloc, copy_size);
      dst_ptrs.push_back(dst_allocations.back().ptr());
    }
  }

  HIP_CHECK(hipSetDevice(stream_device));
  StreamGuard stream_guard(Streams::created);
  FillDeviceBuffers(src_ptrs, copy_size, kPatternValue);
  HIP_CHECK(hipSetDevice(stream_device));
  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), sizes.size(), &attr,
                                attrs_idxs, 1, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  VerifyDeviceBuffers(dst_ptrs, copy_size);
  DisablePeerAccess(peer_pairs);
  HIP_CHECK(hipSetDevice(stream_device));
}

#if HT_AMD
/**
 * For each batch entry, the contents of two buffers are exchanged using
 * hipMemcpyFlagExtOpSwap across generated per-side allocation types, copy counts, and sizes.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Swap) {
  const size_t count = GENERATE(2, 3, 8);
  const size_t size_in_bytes = GENERATE(as<size_t>{}, 1, 63, 4096);
  const LinearAllocs allocTypeA =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const LinearAllocs allocTypeB =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  CAPTURE(count, size_in_bytes, allocTypeA, allocTypeB);

  const hipError_t expectedError = getSwapExpectedReturn(allocTypeA, allocTypeB);

  std::vector<std::vector<unsigned char>> initialValuesA(
      count, std::vector<unsigned char>(size_in_bytes, 10));
  std::vector<std::vector<unsigned char>> initialValuesB(
      count, std::vector<unsigned char>(size_in_bytes, 4));
  std::vector<void*> swapPtrsA(count);
  std::vector<void*> swapPtrsB(count);
  std::vector<LinearAllocGuard<unsigned char>> allocations;

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  for (size_t i = 0; i < count; ++i) {
    LinearAllocGuard<unsigned char> allocB(allocTypeB, size_in_bytes);
    swapPtrsB[i] = allocB.ptr();
    allocations.push_back(std::move(allocB));
    fillBuffer(swapPtrsB[i], initialValuesB[i], allocTypeB);

    LinearAllocGuard<unsigned char> allocA(allocTypeA, size_in_bytes);
    swapPtrsA[i] = allocA.ptr();
    allocations.push_back(std::move(allocA));
    fillBuffer(swapPtrsA[i], initialValuesA[i], allocTypeA);
  }

  std::vector<size_t> sizes(count, size_in_bytes);
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtOpSwap};
  size_t attrs_idxs[1] = {0};
  size_t fail_index = 0;

  HIP_CHECK_ERROR(hipMemcpyBatchAsync(swapPtrsA.data(), swapPtrsB.data(), sizes.data(), count,
                                      &attr, attrs_idxs, 1, &fail_index, stream_guard.stream()),
                  expectedError);

  // Unsupported allocation/device combinations are asserted to fail above; only the supported
  // combinations reach a real exchange worth verifying.
  if (expectedError == hipSuccess) {
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    for (size_t i = 0; i < count; ++i) {
      requireBufferEquals(swapPtrsA[i], initialValuesB[i], allocTypeA);
      requireBufferEquals(swapPtrsB[i], initialValuesA[i], allocTypeB);
    }
  }
}

/**
 * A misaligned swap is rejected, reported through failIdx, and nothing in the batch runs.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Swap_Misaligned) {
  constexpr size_t kSizeInBytes = 4096;
  constexpr size_t kMisalignment = 16;  // Below every swap granularity.
  const bool misalignA = GENERATE(true, false);
  const bool misalignB = GENERATE(true, false);
  if (!misalignA && !misalignB) {
    return;
  }
  CAPTURE(misalignA, misalignB);

  const hipError_t expectedError =
      getSwapExpectedReturn(LinearAllocs::hipMalloc, LinearAllocs::hipMalloc) == hipSuccess
          ? hipErrorInvalidValue
          : hipErrorNotSupported;

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  const std::vector<unsigned char> initialValuesA(kSizeInBytes + kMisalignment, 10);
  const std::vector<unsigned char> initialValuesB(kSizeInBytes + kMisalignment, 4);
  LinearAllocGuard<unsigned char> allocA(LinearAllocs::hipMalloc, initialValuesA.size());
  LinearAllocGuard<unsigned char> allocB(LinearAllocs::hipMalloc, initialValuesB.size());
  fillBuffer(allocA.ptr(), initialValuesA, LinearAllocs::hipMalloc);
  fillBuffer(allocB.ptr(), initialValuesB, LinearAllocs::hipMalloc);

  // A valid copy ahead of the swap, so failIdx must point past it.
  const std::vector<unsigned char> initialValuesCopy(kSizeInBytes, 7);
  LinearAllocGuard<unsigned char> copySrc(LinearAllocs::hipMalloc, kSizeInBytes);
  LinearAllocGuard<unsigned char> copyDst(LinearAllocs::hipMalloc, kSizeInBytes);
  HIP_CHECK(hipMemset(copySrc.ptr(), 1, kSizeInBytes));
  fillBuffer(copyDst.ptr(), initialValuesCopy, LinearAllocs::hipMalloc);

  void* dsts[2] = {copyDst.ptr(), allocA.ptr() + (misalignA ? kMisalignment : 0)};
  void* srcs[2] = {copySrc.ptr(), allocB.ptr() + (misalignB ? kMisalignment : 0)};
  size_t sizes[2] = {kSizeInBytes, kSizeInBytes};
  hipMemcpyAttributes attrs[2] = {{hipMemcpySrcAccessOrderStream, {}, {}, 0},
                                  {hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtOpSwap}};
  size_t attrs_idxs[2] = {0, 1};
  size_t fail_idx = 0;

  HIP_CHECK_ERROR(hipMemcpyBatchAsync(dsts, srcs, sizes, 2, attrs, attrs_idxs, 2, &fail_idx,
                                      stream_guard.stream()),
                  expectedError);
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  // An unsupported swap is rejected for the whole batch, not for one entry.
  REQUIRE(fail_idx == (expectedError == hipErrorInvalidValue ? 1 : SIZE_MAX));
  requireBufferEquals(copyDst.ptr(), initialValuesCopy, LinearAllocs::hipMalloc);
  requireBufferEquals(allocA.ptr(), initialValuesA, LinearAllocs::hipMalloc);
  requireBufferEquals(allocB.ptr(), initialValuesB, LinearAllocs::hipMalloc);
}

/**
 * Swaps a range at an offset into each buffer; only that range is exchanged.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Swap_Offsets) {
  constexpr size_t kAllocSize = 8192;
  constexpr size_t kSwapSize = 4096;
  const LinearAllocs allocTypeB = GENERATE(LinearAllocs::hipMalloc, LinearAllocs::hipHostMalloc);
  const auto [offsetA, offsetB] = GENERATE(table<size_t, size_t>(
      {{0x0, 0x0}, {0x40, 0x40}, {0x0, 0x100}, {0x80, 0x180}, {0x0, 0x40}, {0xc0, 0x40}}));
  CAPTURE(allocTypeB, offsetA, offsetB);

  HIP_CHECK(hipSetDevice(0));
  if (getSwapExpectedReturn(LinearAllocs::hipMalloc, allocTypeB) != hipSuccess) {
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
    return;
  }

  std::vector<unsigned char> initialA(kAllocSize);
  std::vector<unsigned char> initialB(kAllocSize);
  for (size_t i = 0; i < kAllocSize; ++i) {
    initialA[i] = static_cast<unsigned char>(i ^ (i >> 8));
    initialB[i] = static_cast<unsigned char>(~(i ^ (i >> 8)));
  }

  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<unsigned char> allocA(LinearAllocs::hipMalloc, kAllocSize);
  LinearAllocGuard<unsigned char> allocB(allocTypeB, kAllocSize);
  fillBuffer(allocA.ptr(), initialA, LinearAllocs::hipMalloc);
  fillBuffer(allocB.ptr(), initialB, allocTypeB);

  void* dsts[] = {allocA.ptr() + offsetA};
  void* srcs[] = {allocB.ptr() + offsetB};
  size_t sizes[] = {kSwapSize};
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtOpSwap};
  size_t attrs_idxs[1] = {0};

  HIP_CHECK(hipMemcpyBatchAsync(dsts, srcs, sizes, 1, &attr, attrs_idxs, 1, nullptr,
                                stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  std::vector<unsigned char> expectedA = initialA;
  std::vector<unsigned char> expectedB = initialB;
  std::copy_n(initialB.begin() + offsetB, kSwapSize, expectedA.begin() + offsetA);
  std::copy_n(initialA.begin() + offsetA, kSwapSize, expectedB.begin() + offsetB);
  requireBufferEquals(allocA.ptr(), expectedA, LinearAllocs::hipMalloc);
  requireBufferEquals(allocB.ptr(), expectedB, allocTypeB);
}

// Batched multicast copy: one shared source, multiple destinations.
static void RunMulticastCopyTest(size_t count, size_t size_in_bytes, LinearAllocs srcAllocType,
                                 LinearAllocs dstAllocType) {
  std::vector<unsigned char> initialValues(size_in_bytes, 10);
  std::vector<void*> srcPtrs(count);
  std::vector<void*> dstPtrs(count);
  std::vector<LinearAllocGuard<unsigned char>> allocations;

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<unsigned char> srcAlloc(srcAllocType, size_in_bytes);
  void* srcMem = srcAlloc.ptr();
  fillBuffer(srcMem, initialValues, srcAllocType);
  allocations.push_back(std::move(srcAlloc));

  for (size_t i = 0; i < count; ++i) {
    srcPtrs[i] = srcMem;
    LinearAllocGuard<unsigned char> dstAlloc(dstAllocType, size_in_bytes);
    dstPtrs[i] = dstAlloc.ptr();
    allocations.push_back(std::move(dstAlloc));
  }

  std::vector<size_t> sizes(count, size_in_bytes);
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault};
  size_t attrs_idxs[1] = {0};
  size_t fail_index = 0;
  HIP_CHECK(hipMemcpyBatchAsync(dstPtrs.data(), srcPtrs.data(), sizes.data(), count, &attr,
                                attrs_idxs, 1, &fail_index, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  for (size_t i = 0; i < count; ++i) {
    requireBufferEquals(dstPtrs[i], initialValues, dstAllocType);
  }
}

/**
 * Batched multicast copy: one shared source, multiple destinations.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Multicast) {
  const size_t count = GENERATE(2, 3, 8);
  const size_t size_in_bytes = GENERATE(as<size_t>{}, 1, 63, 4096);
  const LinearAllocs allocTypeSrc =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const LinearAllocs allocTypeDst =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  CAPTURE(count, size_in_bytes, allocTypeSrc, allocTypeDst);

  RunMulticastCopyTest(count, size_in_bytes, allocTypeSrc, allocTypeDst);
}

/**
 * Batched multicast copy with large per-operation size.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Multicast_Large) {
  const size_t count = GENERATE(2, 3, 8);
  const LinearAllocs allocTypeSrc =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const LinearAllocs allocTypeDst =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const size_t size_in_bytes = 1024 * 1024;
  CAPTURE(count, size_in_bytes, allocTypeSrc, allocTypeDst);

  RunMulticastCopyTest(count, size_in_bytes, allocTypeSrc, allocTypeDst);
}

/**
 * Batch D2D copies where most entries share one source (multicast-friendly) but one entry uses a
 * different source, e.g. srcA, srcA, srcA, srcB, srcA, srcA, srcA. Validates correctness when the
 * batch cannot be lowered to a single multicast operation.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2D_MixedMulticastSources) {
  constexpr int k_count = 7;
  const size_t size_in_bytes = 4096;

  HIP_CHECK(hipSetDevice(0));
  std::vector<unsigned char> pattern_a(size_in_bytes, 10);
  std::vector<unsigned char> pattern_b(size_in_bytes, 4);

  LinearAllocGuard<unsigned char> srcAllocA(LinearAllocs::hipMalloc, size_in_bytes);
  LinearAllocGuard<unsigned char> srcAllocB(LinearAllocs::hipMalloc, size_in_bytes);
  void* const srcMemA = srcAllocA.ptr();
  void* const srcMemB = srcAllocB.ptr();

  std::vector<LinearAllocGuard<unsigned char>> allocations;
  allocations.push_back(std::move(srcAllocA));
  allocations.push_back(std::move(srcAllocB));

  fillBuffer(srcMemA, pattern_a, LinearAllocs::hipMalloc);
  fillBuffer(srcMemB, pattern_b, LinearAllocs::hipMalloc);

  std::vector<void*> dst_ptrs;
  for (int i = 0; i < k_count; ++i) {
    LinearAllocGuard<unsigned char> dstAlloc(LinearAllocs::hipMalloc, size_in_bytes);
    HIP_CHECK(hipMemset(dstAlloc.ptr(), 0, size_in_bytes));
    dst_ptrs.push_back(dstAlloc.ptr());
    allocations.push_back(std::move(dstAlloc));
  }

  std::vector<void*> src_ptrs = {srcMemA, srcMemA, srcMemA, srcMemB, srcMemA, srcMemA, srcMemA};
  std::vector<size_t> sizes(k_count, size_in_bytes);

  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault};
  size_t attrs_idxs[1] = {0};

  StreamGuard stream_guard(Streams::created);

  size_t fail_index = 0;
  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), k_count, &attr,
                                attrs_idxs, 1, &fail_index, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  for (int i = 0; i < k_count; ++i) {
    const std::vector<unsigned char>& expected = (i == 3) ? pattern_b : pattern_a;
    requireBufferEquals(dst_ptrs[i], expected, LinearAllocs::hipMalloc);
  }
}

static void RunIndirectCopyTest(unsigned int flags, size_t count, size_t size_in_bytes,
                                LinearAllocs alloc_type_src, LinearAllocs alloc_type_dst) {
  const bool is_indirect_src = flags & hipMemcpyFlagExtOpIndirectSrc;
  const bool is_indirect_dst = flags & hipMemcpyFlagExtOpIndirectDst;
  const hipError_t expected_error = getIndirectExpectedReturn(alloc_type_src, alloc_type_dst);

  IndirectCopyBuffers buffers =
      makeIndirectCopyBuffers(count, size_in_bytes, alloc_type_src, alloc_type_dst);

  for (size_t i = 0; i < count; ++i) {
    if (is_indirect_src) {
      buffers.batch_src_ptrs[i] =
          addPointerSlot(buffers.slots, buffers.src_ptrs[i], alloc_type_src);
    }

    if (is_indirect_dst) {
      buffers.batch_dst_ptrs[i] =
          addPointerSlot(buffers.slots, buffers.dst_ptrs[i], alloc_type_dst);
    }
  }

  StreamGuard stream_guard(Streams::created);
  std::vector<size_t> sizes(count, size_in_bytes);
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, flags};
  size_t attrs_idxs[1] = {0};

  HIP_CHECK_ERROR(hipMemcpyBatchAsync(buffers.batch_dst_ptrs.data(), buffers.batch_src_ptrs.data(),
                                      sizes.data(), count, &attr, attrs_idxs, 1, nullptr,
                                      stream_guard.stream()),
                  expected_error);

  // Unsupported allocation combinations are asserted to fail above; only the supported ones move
  // data worth verifying.
  if (expected_error == hipSuccess) {
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    for (size_t i = 0; i < count; ++i) {
      requireBufferEquals(buffers.dst_ptrs[i], buffers.initial_values[i], alloc_type_dst);
    }
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies batched copies that reach their buffers through pointer slots across generated
 * indirect flag combinations, copy counts, sizes and per-side allocation types.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_IndirectCopy) {
  const unsigned int flags =
      GENERATE(as<unsigned int>{}, hipMemcpyFlagExtOpIndirectSrc, hipMemcpyFlagExtOpIndirectDst,
               hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst);
  const size_t count = GENERATE(1, 3, 8);
  const size_t size_in_bytes = GENERATE(as<size_t>{}, 1, 63, 4096);
  const LinearAllocs alloc_type_src =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const LinearAllocs alloc_type_dst =
      GENERATE(LinearAllocs::malloc, LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  CAPTURE(flags, count, size_in_bytes, alloc_type_src, alloc_type_dst);

  RunIndirectCopyTest(flags, count, size_in_bytes, alloc_type_src, alloc_type_dst);
}

/**
 * Test Description
 * ------------------------
 * - Verifies that hipMemcpyBatchAsync rejects the ExtOp attribute combinations that no device
 * accepts: swap paired with an indirect flag in one entry, and a pointer slot too small to hold a
 * pointer.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_ExtOp_Negative) {
  constexpr size_t kSizeInBytes = 4096;

  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<unsigned char> src(LinearAllocs::hipHostMalloc, kSizeInBytes);
  LinearAllocGuard<unsigned char> dst(LinearAllocs::hipMalloc, kSizeInBytes);

  std::array<void*, 1> src_ptrs{src.ptr()};
  std::array<void*, 1> dst_ptrs{dst.ptr()};
  std::array<size_t, 1> sizes{kSizeInBytes};
  std::array<hipMemcpyAttributes, 1> attrs{
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault}};
  std::array<size_t, 1> attrs_idxs{0};

  SECTION("Swap combined with indirect in one attribute entry") {
    const unsigned int indirect_flags =
        GENERATE(as<unsigned int>{}, hipMemcpyFlagExtOpIndirectSrc, hipMemcpyFlagExtOpIndirectDst,
                 hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst);
    attrs[0].flags = hipMemcpyFlagExtOpSwap | indirect_flags;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(),
                                        dst_ptrs.size(), attrs.data(), attrs_idxs.data(),
                                        attrs.size(), nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }

  // An indirect side is range-checked against sizeof(void*) rather than against the copy size, so
  // this is rejected for holding less than a pointer even though it is smaller than the copy too.
  SECTION("Pointer slot smaller than a pointer") {
    LinearAllocGuard<unsigned char> short_slot(LinearAllocs::hipHostMalloc, sizeof(void*) / 2);
    src_ptrs[0] = short_slot.ptr();
    attrs[0].flags = hipMemcpyFlagExtOpIndirectSrc;
    HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(),
                                        dst_ptrs.size(), attrs.data(), attrs_idxs.data(),
                                        attrs.size(), nullptr, stream_guard.stream()),
                    hipErrorInvalidValue);
  }
}

/**
 * An indirect copy larger than a single SDMA packet can carry is rejected up front.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Indirect_TooLarge) {
  constexpr size_t kSizeInBytes = size_t{1} << 30;  // One byte over the SDMA limit.

  const hipError_t expectedError =
      getIndirectExpectedReturn(LinearAllocs::hipMalloc, LinearAllocs::hipMalloc) == hipSuccess
          ? hipErrorInvalidValue
          : hipErrorNotSupported;

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  // Both sides indirect, so only the pointer slots are range-checked and allocated.
  LinearAllocGuard<unsigned char> srcSlot(LinearAllocs::hipMalloc, sizeof(void*));
  LinearAllocGuard<unsigned char> dstSlot(LinearAllocs::hipMalloc, sizeof(void*));
  HIP_CHECK(hipMemset(srcSlot.ptr(), 0, sizeof(void*)));
  HIP_CHECK(hipMemset(dstSlot.ptr(), 0, sizeof(void*)));

  void* srcPtr = srcSlot.ptr();
  void* dstPtr = dstSlot.ptr();
  size_t size = kSizeInBytes;
  constexpr unsigned int kFlags = hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, kFlags};
  size_t attrs_idxs[1] = {0};
  size_t fail_idx = 1;

  HIP_CHECK_ERROR(hipMemcpyBatchAsync(&dstPtr, &srcPtr, &size, 1, &attr, attrs_idxs, 1, &fail_idx,
                                      stream_guard.stream()),
                  expectedError);
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  REQUIRE(fail_idx == (expectedError == hipErrorInvalidValue ? 0 : SIZE_MAX));
}

/**
 * With SDMA disabled ROCr rejects indirect copies; the shader fallback must not copy the pointer
 * slot in their place. Runs the child test case in a process with HSA_ENABLE_SDMA=0.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Indirect_SdmaDisabled) {
  if (getIndirectExpectedReturn(LinearAllocs::hipMalloc, LinearAllocs::hipMalloc) != hipSuccess) {
    HIP_SKIP_TEST("SDMA indirect copies are not supported on this device.");
  }

  hip::SpawnProc proc(getSelfExePath());
  proc.setEnv("HSA_ENABLE_SDMA", "0");
  REQUIRE(proc.run("Unit_hipMemcpyBatchAsync_Indirect_SdmaDisabled_Child") == 0);
}

/**
 * Child of Unit_hipMemcpyBatchAsync_Indirect_SdmaDisabled, not meant to run on its own.
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Indirect_SdmaDisabled_Child) {
  const char* enableSdma = std::getenv("HSA_ENABLE_SDMA");
  if (enableSdma == nullptr || std::string(enableSdma) != "0") {
    HIP_SKIP_TEST("Only run by Unit_hipMemcpyBatchAsync_Indirect_SdmaDisabled.");
  }

  constexpr size_t kSizeInBytes = 4096;
  const unsigned int flag = GENERATE(hipMemcpyFlagExtOpIndirectSrc, hipMemcpyFlagExtOpIndirectDst);
  const bool indirectSrc = flag == hipMemcpyFlagExtOpIndirectSrc;
  CAPTURE(indirectSrc);

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  const std::vector<unsigned char> srcValues(kSizeInBytes, 10);
  const std::vector<unsigned char> dstValues(kSizeInBytes, 0);
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  void* src = addBuffer(allocations, srcValues, LinearAllocs::hipMalloc);
  void* dst = addBuffer(allocations, dstValues, LinearAllocs::hipMalloc);

  // As large as the copy, so a linear copy of it stays in bounds; the bytes after the pointer are a
  // canary.
  void* target = indirectSrc ? src : dst;
  std::vector<unsigned char> slotValues(kSizeInBytes, 0xEE);
  std::memcpy(slotValues.data(), &target, sizeof(target));
  void* slot = addBuffer(allocations, slotValues, LinearAllocs::hipMalloc);

  void* srcPtr = indirectSrc ? slot : src;
  void* dstPtr = indirectSrc ? dst : slot;
  size_t size = kSizeInBytes;
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, flag};
  size_t attrs_idxs[1] = {0};

  // The batch fails after the call returns, so only the memory is checked.
  HIP_CHECK(hipMemcpyBatchAsync(&dstPtr, &srcPtr, &size, 1, &attr, attrs_idxs, 1, nullptr,
                                stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  requireBufferEquals(slot, slotValues, LinearAllocs::hipMalloc);
  requireBufferEquals(src, srcValues, LinearAllocs::hipMalloc);
  requireBufferEquals(dst, dstValues, LinearAllocs::hipMalloc);
}

/**
 * Test Description
 * ------------------------
 * Verifies that an indirect copy dereferences its pointer slot on the device when the copy runs,
 * not on the host when hipMemcpyBatchAsync is called. The other indirect tests fill their slots
 * before the call and so pass under either behavior; here the batch is enqueued behind a stream
 * wait and a second stream publishes the real buffer addresses into the slots afterwards, so only
 * a copy that reads its slot at execution time finds them.
 *
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_IndirectCopy_StreamOrderedPointer) {
  int wait_value_supported = 0;
  HIP_CHECK(
      hipDeviceGetAttribute(&wait_value_supported, hipDeviceAttributeCanUseStreamWaitValue, 0));
  if (wait_value_supported == 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kStreamWaitValueUnsupported);
  }

  const size_t count = GENERATE(1, 8);
  const unsigned int flags =
      GENERATE(as<unsigned int>{}, hipMemcpyFlagExtOpIndirectSrc, hipMemcpyFlagExtOpIndirectDst,
               hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst);

  const LinearAllocs alloc_type_src =
      GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const LinearAllocs alloc_type_dst =
      GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  CAPTURE(count, flags, alloc_type_src, alloc_type_dst);

  constexpr size_t kSizeInBytes = 4096;
  constexpr uint64_t kBlocked = 1;
  constexpr uint64_t kReleased = 0;

  const bool is_indirect_src = flags & hipMemcpyFlagExtOpIndirectSrc;
  const bool is_indirect_dst = flags & hipMemcpyFlagExtOpIndirectDst;
  const hipError_t expected_return = getIndirectExpectedReturn(alloc_type_src, alloc_type_dst);

  IndirectCopyBuffers buffers =
      makeIndirectCopyBuffers(count, kSizeInBytes, alloc_type_src, alloc_type_dst);

  const std::vector<unsigned char> decoy_values(kSizeInBytes, 0xCD);
  // Each entry pairs a slot with the real address it must receive once the batch is enqueued.
  std::vector<std::pair<void*, void*>> slots_to_publish;

  for (size_t i = 0; i < count; ++i) {
    // The slots start out pointing at decoys instead of the real buffers, so a slot read taken
    // before the addresses are published gives a wrong result rather than a crash.
    if (is_indirect_src) {
      LinearAllocGuard<unsigned char> decoy(alloc_type_src, kSizeInBytes);
      fillBuffer(decoy.ptr(), decoy_values, alloc_type_src);
      buffers.batch_src_ptrs[i] = addPointerSlot(buffers.slots, decoy.ptr(), alloc_type_src);
      slots_to_publish.emplace_back(buffers.batch_src_ptrs[i], buffers.src_ptrs[i]);
      buffers.allocations.push_back(std::move(decoy));
    }

    if (is_indirect_dst) {
      LinearAllocGuard<unsigned char> decoy(alloc_type_dst, kSizeInBytes);
      buffers.batch_dst_ptrs[i] = addPointerSlot(buffers.slots, decoy.ptr(), alloc_type_dst);
      slots_to_publish.emplace_back(buffers.batch_dst_ptrs[i], buffers.dst_ptrs[i]);
      buffers.allocations.push_back(std::move(decoy));
    }
  }

  StreamGuard copy_stream(Streams::created);
  StreamGuard publish_stream(Streams::created);

  // The value hipStreamWaitValue64 polls has to live in signal memory.
  uint64_t* signal = nullptr;
  HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&signal), sizeof(uint64_t),
                                  hipMallocSignalMemory));
  __atomic_store_n(signal, kBlocked, __ATOMIC_RELEASE);

  std::vector<size_t> sizes(count, kSizeInBytes);
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, flags};
  size_t attrs_idxs[1] = {0};

  // The publishing writes have to be submitted only after hipMemcpyBatchAsync has returned.
  // Submitting them first would let them land before the call, and a slot read at call time would
  // then find the real address anyway. Blocking copy_stream is what keeps the batch from running
  // before writes.
  HIP_CHECK(hipStreamWaitValue64(copy_stream.stream(), signal, kReleased, hipStreamWaitValueEq));

  const hipError_t batch_status =
      hipMemcpyBatchAsync(buffers.batch_dst_ptrs.data(), buffers.batch_src_ptrs.data(),
                          sizes.data(), count, &attr, attrs_idxs, 1, nullptr, copy_stream.stream());

  hipError_t publish_status = hipSuccess;
  for (const auto& [slot, buffer] : slots_to_publish) {
    if (publish_status != hipSuccess) break;
    const uint64_t address = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(buffer));
    publish_status =
        hipStreamWriteValue64(publish_stream.stream(), slot, address, hipStreamWriteValueDefault);
  }
  const hipError_t publish_sync_status = hipStreamSynchronize(publish_stream.stream());

  // Signal memory is host accessible, so releasing from the host cannot fail and cannot throw. The
  // publishing writes have already landed because publish_stream has drained.
  __atomic_store_n(signal, kReleased, __ATOMIC_RELEASE);

  const hipError_t copy_sync_status = hipStreamSynchronize(copy_stream.stream());
  HIP_CHECK(hipFree(signal));

  HIP_CHECK(publish_status);
  HIP_CHECK(publish_sync_status);
  HIP_CHECK(copy_sync_status);
  HIP_CHECK_ERROR(batch_status, expected_return);

  if (expected_return == hipSuccess) {
    for (size_t i = 0; i < count; ++i) {
      requireBufferEquals(buffers.dst_ptrs[i], buffers.initial_values[i], alloc_type_dst);
    }
  }
}

/**
 * Test Description
 * ------------------------
 * Verifies one batch that carries plain copies, swaps and indirect-source copies, each kind under
 * its own attribute entry spanning several copies.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_MixedAttributes_DefaultSwapIndirect) {
  constexpr size_t kSizeInBytes = 4096;
  constexpr size_t kCopiesPerAttr = 2;

  const hipError_t swap_error =
      getSwapExpectedReturn(LinearAllocs::hipMalloc, LinearAllocs::hipHostMalloc);
  const hipError_t indirect_error =
      getIndirectExpectedReturn(LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc);
  const hipError_t expected_error = (swap_error == hipSuccess && indirect_error == hipSuccess)
                                        ? hipSuccess
                                        : hipErrorNotSupported;

  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);

  struct Expectation {
    void* buffer;
    LinearAllocs alloc_type;
    std::vector<unsigned char> contents;
  };

  std::vector<LinearAllocGuard<unsigned char>> allocations;
  std::vector<LinearAllocGuard<void*>> slots;
  std::vector<void*> src_ptrs;
  std::vector<void*> dst_ptrs;
  std::vector<Expectation> expectations;

  const std::vector<unsigned char> zeros(kSizeInBytes, 0);

  for (size_t i = 0; i < kCopiesPerAttr; ++i) {
    const std::vector<unsigned char> pattern(kSizeInBytes, static_cast<unsigned char>(10 + i));
    src_ptrs.push_back(addBuffer(allocations, pattern, LinearAllocs::hipMalloc));
    dst_ptrs.push_back(addBuffer(allocations, zeros, LinearAllocs::hipMalloc));
    expectations.push_back({dst_ptrs.back(), LinearAllocs::hipMalloc, pattern});
  }

  for (size_t i = 0; i < kCopiesPerAttr; ++i) {
    const std::vector<unsigned char> device_pattern(kSizeInBytes,
                                                    static_cast<unsigned char>(20 + i));
    const std::vector<unsigned char> host_pattern(kSizeInBytes, static_cast<unsigned char>(30 + i));
    dst_ptrs.push_back(addBuffer(allocations, device_pattern, LinearAllocs::hipMalloc));
    src_ptrs.push_back(addBuffer(allocations, host_pattern, LinearAllocs::hipHostMalloc));
    expectations.push_back({dst_ptrs.back(), LinearAllocs::hipMalloc, host_pattern});
    expectations.push_back({src_ptrs.back(), LinearAllocs::hipHostMalloc, device_pattern});
  }

  for (size_t i = 0; i < kCopiesPerAttr; ++i) {
    const std::vector<unsigned char> pattern(kSizeInBytes, static_cast<unsigned char>(40 + i));
    void* indirect_src = addBuffer(allocations, pattern, LinearAllocs::hipHostMalloc);
    src_ptrs.push_back(addPointerSlot(slots, indirect_src, LinearAllocs::hipHostMalloc));
    dst_ptrs.push_back(addBuffer(allocations, zeros, LinearAllocs::hipMalloc));
    expectations.push_back({dst_ptrs.back(), LinearAllocs::hipMalloc, pattern});
  }

  std::vector<size_t> sizes(dst_ptrs.size(), kSizeInBytes);
  std::array<hipMemcpyAttributes, 3> attrs{
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault},
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtOpSwap},
      hipMemcpyAttributes{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtOpIndirectSrc},
  };
  std::array<size_t, 3> attrs_idxs{0, kCopiesPerAttr, 2 * kCopiesPerAttr};

  HIP_CHECK_ERROR(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(),
                                      dst_ptrs.size(), attrs.data(), attrs_idxs.data(),
                                      attrs.size(), nullptr, stream_guard.stream()),
                  expected_error);

  if (expected_error == hipSuccess) {
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    for (const Expectation& expectation : expectations) {
      requireBufferEquals(expectation.buffer, expectation.contents, expectation.alloc_type);
    }
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies batches issued back to back on one stream with no synchronization in between, each
 * mixing pinned host-to-device, device-to-pinned host and device-to-device copies. Two device
 * sources each feed two destinations on the copy engines, so those copies alone become two
 * operations, and one more device-to-device copy runs as a shader copy. Every operation of a batch
 * waits on the stream's prior work while the stream's completion signals are reused many times
 * over. The sources alternate between two patterns from batch to batch, so the final contents
 * show that the last batch landed after all the others.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_MixedDirections_BackToBack) {
  if (RunInEachSignalTracker("Unit_hipMemcpyBatchAsync_MixedDirections_BackToBack")) {
    return;
  }
  constexpr size_t kNumPatterns = 2;
  const auto pattern = [](size_t source_idx, size_t pattern_idx) {
    return std::vector<unsigned char>(
        kBackToBackCopySize,
        static_cast<unsigned char>(1 + source_idx * kNumPatterns + pattern_idx));
  };

  // Each source is copied to num_dsts destinations. The copies that prefer the copy engines
  // follow the others, so a second attribute covers them.
  struct SourceCopies {
    LinearAllocs src_type;
    LinearAllocs dst_type;
    size_t num_dsts;
    bool prefer_copy_engine;
  };
  const std::array<SourceCopies, 5> sources{
      {{LinearAllocs::hipHostMalloc, LinearAllocs::hipMalloc, 1, false},
       {LinearAllocs::hipMalloc, LinearAllocs::hipHostMalloc, 1, false},
       {LinearAllocs::hipMalloc, LinearAllocs::hipMalloc, 1, false},
       {LinearAllocs::hipMalloc, LinearAllocs::hipMalloc, 2, true},
       {LinearAllocs::hipMalloc, LinearAllocs::hipMalloc, 2, true}}};

  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  const std::vector<unsigned char> zeros(kBackToBackCopySize, 0);
  std::array<std::vector<void*>, kNumPatterns> batch_srcs;
  std::vector<void*> dst_ptrs;
  std::vector<size_t> dst_source_idxs;
  size_t first_copy_engine_idx = 0;
  for (size_t source_idx = 0; source_idx < sources.size(); ++source_idx) {
    const SourceCopies& source = sources[source_idx];
    if (!source.prefer_copy_engine) {
      first_copy_engine_idx += source.num_dsts;
    }
    std::array<void*, kNumPatterns> src_ptrs;
    for (size_t pattern_idx = 0; pattern_idx < kNumPatterns; ++pattern_idx) {
      src_ptrs[pattern_idx] =
          addBuffer(allocations, pattern(source_idx, pattern_idx), source.src_type);
    }
    for (size_t i = 0; i < source.num_dsts; ++i) {
      dst_ptrs.push_back(addBuffer(allocations, zeros, source.dst_type));
      dst_source_idxs.push_back(source_idx);
      for (size_t pattern_idx = 0; pattern_idx < kNumPatterns; ++pattern_idx) {
        batch_srcs[pattern_idx].push_back(src_ptrs[pattern_idx]);
      }
    }
  }

  std::vector<size_t> sizes(dst_ptrs.size(), kBackToBackCopySize);
  std::array<hipMemcpyAttributes, 2> attrs{
      {{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault},
       {hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtPreferCE}}};
  std::array<size_t, 2> attrs_idxs{0, first_copy_engine_idx};
  HIP_CHECK(hipDeviceSynchronize());

  for (size_t iteration = 0; iteration < kBackToBackIterations; ++iteration) {
    std::vector<void*>& iteration_srcs = batch_srcs[iteration % kNumPatterns];
    HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), iteration_srcs.data(), sizes.data(),
                                  sizes.size(), attrs.data(), attrs_idxs.data(), attrs.size(),
                                  nullptr, stream_guard.stream()));
  }
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  const size_t last_pattern_idx = (kBackToBackIterations - 1) % kNumPatterns;
  for (size_t i = 0; i < dst_ptrs.size(); ++i) {
    INFO("Destination " << i);
    const size_t source_idx = dst_source_idxs[i];
    requireBufferEquals(dst_ptrs[i], pattern(source_idx, last_pattern_idx),
                        sources[source_idx].dst_type);
  }
}

namespace {
// Lets a host function block its stream until the host opens the gate
struct HostFuncGate {
  int open = 0;
  int passed = 0;
};

// A host that never opens the gate must not keep the stream, and the process, stuck for good
constexpr int kGateDeadlineSeconds = 10;

void HoldUntilGateOpens(void* arg) {
  auto* gate = static_cast<HostFuncGate*>(arg);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(kGateDeadlineSeconds);
  while (__atomic_load_n(&gate->open, __ATOMIC_ACQUIRE) == 0 &&
         std::chrono::steady_clock::now() < deadline) {
  }
  __atomic_store_n(&gate->passed, 1, __ATOMIC_RELEASE);
}

// Opens the gate and releases the spinning kernels when the test leaves, also through a failed
// check, so that the streams can drain before their guards destroy them
struct ReleaseOnExit {
  HostFuncGate* gate;
  int* release;
  ~ReleaseOnExit() {
    __atomic_store_n(&gate->open, 1, __ATOMIC_RELEASE);
    __atomic_store_n(release, 1, __ATOMIC_RELEASE);
  }
};
__global__ void NopKernel() {}

// Runs batches whose shader copy waits on the stream's prior work behind other streams' spin
// kernels on the shared hardware queue (see the test cases below). launch_barriers also queues two
// kernels on every other stream before each batch.
void RunQueuedShaderWaitBackToBack(const bool launch_barriers) {
  // More streams than hardware queues, so some stream shares the tested stream's queue
  constexpr size_t kNumSpinStreams = 16;
  constexpr size_t kHeldIteration = 2;
  // Once the stream's signals wrapped around, so the second host function reuses the interrupt
  // signals the first one returned
  constexpr size_t kSecondHostFuncIteration = kHeldIteration + 100;
  // Few enough that the queued batches do not exhaust the stream's signals while held. The
  // barrier variant queues two kernels on every spin stream per batch, which needs fewer still, and
  // more batches than the tracker lets pins wait for a fence (64)
  const size_t kIterations = launch_barriers ? 100 : 200;
  constexpr int kWatchdogSeconds = 10;
  constexpr size_t kNumPatterns = 2;
  const auto pattern = [](size_t copy_idx, size_t pattern_idx) {
    return std::vector<unsigned char>(
        kBackToBackCopySize, static_cast<unsigned char>(1 + copy_idx * kNumPatterns + pattern_idx));
  };
  // The host-to-device copy runs on the copy engines and the device-to-device copy as a shader copy
  // The barrier variant has shader copies only: the consecutive barrier packets of a copy engine
  // copy keep their barrier bit, which retires the waits of the earlier batches
  const std::array<std::pair<LinearAllocs, LinearAllocs>, 2> copies{
      {{launch_barriers ? LinearAllocs::hipMalloc : LinearAllocs::hipHostMalloc,
        LinearAllocs::hipMalloc},
       {LinearAllocs::hipMalloc, LinearAllocs::hipMalloc}}};

  StreamGuard stream_guard(Streams::created);
  std::vector<StreamGuard> spin_streams;
  for (size_t i = 0; i < kNumSpinStreams; ++i) {
    spin_streams.emplace_back(Streams::created);
  }
  LinearAllocGuard<int> release(LinearAllocs::hipHostMalloc, sizeof(int));
  *release.ptr() = 0;
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  const std::vector<unsigned char> zeros(kBackToBackCopySize, 0);
  std::array<std::vector<void*>, kNumPatterns> batch_srcs;
  std::vector<void*> dst_ptrs;
  for (size_t copy_idx = 0; copy_idx < copies.size(); ++copy_idx) {
    for (size_t pattern_idx = 0; pattern_idx < kNumPatterns; ++pattern_idx) {
      batch_srcs[pattern_idx].push_back(
          addBuffer(allocations, pattern(copy_idx, pattern_idx), copies[copy_idx].first));
    }
    dst_ptrs.push_back(addBuffer(allocations, zeros, copies[copy_idx].second));
  }

  std::vector<size_t> sizes(dst_ptrs.size(), kBackToBackCopySize);
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagDefault};
  size_t attrs_idx = 0;
  const long long timeout_ticks =
      static_cast<long long>(kWatchdogSeconds) * 1000000 * SpinTicksPerUs();
  HostFuncGate gate;
  ReleaseOnExit release_on_exit{&gate, release.ptr()};
  HIP_CHECK(hipDeviceSynchronize());

  std::chrono::steady_clock::time_point spin_start;
  for (size_t iteration = 0; iteration < kIterations; ++iteration) {
    if (iteration == kHeldIteration) {
      HIP_CHECK(hipLaunchHostFunc(stream_guard.stream(), HoldUntilGateOpens, &gate));
      spin_start = std::chrono::steady_clock::now();
      for (StreamGuard& spin_stream : spin_streams) {
        WaitForHostReleaseWithTimeout<<<1, 1, 0, spin_stream.stream()>>>(release.ptr(),
                                                                         timeout_ticks);
      }
    }
    if (iteration == kSecondHostFuncIteration) {
      HIP_CHECK(hipLaunchHostFunc(stream_guard.stream(), [](void*) {}, nullptr));
    }
    if (launch_barriers && iteration > kHeldIteration) {
      // The first kernel of a stream after the tested stream's last packet has no barrier bit,
      // since that packet already orders it, and the second keeps it. That barrier packet follows
      // the tested stream's last packet on a shared hardware queue, so the barrier-bit
      // optimization drops the barrier bit of the tested stream's next packet
      for (StreamGuard& spin_stream : spin_streams) {
        NopKernel<<<1, 1, 0, spin_stream.stream()>>>();
        NopKernel<<<1, 1, 0, spin_stream.stream()>>>();
      }
    }
    const hipError_t batch_status = hipMemcpyBatchAsync(
        dst_ptrs.data(), batch_srcs[iteration % kNumPatterns].data(), sizes.data(), sizes.size(),
        &attr, &attrs_idx, 1, nullptr, stream_guard.stream());
    if (iteration == kHeldIteration) {
      // Completes the prior work only after the batch waits on it, then lets the copy engine copy
      // finish before the stream's signals wrap around
      __atomic_store_n(&gate.open, 1, __ATOMIC_RELEASE);
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(kGateDeadlineSeconds);
      while (__atomic_load_n(&gate.passed, __ATOMIC_ACQUIRE) == 0 &&
             std::chrono::steady_clock::now() < deadline) {
      }
      REQUIRE(__atomic_load_n(&gate.passed, __ATOMIC_ACQUIRE) == 1);
    }
    HIP_CHECK(batch_status);
  }
  const double held_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - spin_start).count();
  __atomic_store_n(release.ptr(), 1, __ATOMIC_RELEASE);
  HIP_CHECK(hipGetLastError());
  // A stream that hangs on a re-armed signal fails the check below after the deadline
  const auto sync_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(kWatchdogSeconds);
  hipError_t stream_status = hipStreamQuery(stream_guard.stream());
  while (stream_status == hipErrorNotReady && std::chrono::steady_clock::now() < sync_deadline) {
    std::this_thread::yield();
    stream_status = hipStreamQuery(stream_guard.stream());
  }
  INFO("The stream did not complete within " << kWatchdogSeconds << " s of the release");
  HIP_CHECK(stream_status);
  HIP_CHECK(hipDeviceSynchronize());
  // The spin kernels end by themselves after the watchdog, which releases the held waits early and
  // lets the test pass without the case it is meant to cover
  INFO("The batches were queued for " << held_seconds << " s, more than the spin kernels' "
                                      << kWatchdogSeconds << " s watchdog allows");
  REQUIRE(held_seconds < kWatchdogSeconds);

  const size_t last_pattern_idx = (kIterations - 1) % kNumPatterns;
  for (size_t copy_idx = 0; copy_idx < copies.size(); ++copy_idx) {
    INFO("Copy " << copy_idx);
    requireBufferEquals(dst_ptrs[copy_idx], pattern(copy_idx, last_pattern_idx),
                        copies[copy_idx].second);
  }
}
}  // namespace

/**
 * Test Description
 * ------------------------
 * - Verifies a batch whose shader copy waits on the stream's prior work behind another stream's
 * kernel on the shared hardware queue. Each batch copies pinned host memory to the device on the
 * copy engines and copies within the device as a shader copy, and both wait on the stream's prior
 * work, here a host function that holds it until the batch is enqueued. Kernels spinning on a host
 * flag on many other streams are launched between them, so one lands on the stream's hardware
 * queue ahead of the shader copy's wait and holds that wait queued. The copy engine copy then
 * finishes while the wait is still queued, and about two hundred more batches and another host
 * function follow before the host releases the kernels, so the stream's completion signals are
 * reused several times over meanwhile. The sources alternate between two patterns from batch to
 * batch, so the final contents show that the last batch landed after all the others.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Mixed_QueuedShaderWait_BackToBack) {
  if (RunInEachSignalTracker("Unit_hipMemcpyBatchAsync_Mixed_QueuedShaderWait_BackToBack")) {
    return;
  }
  RunQueuedShaderWaitBackToBack(false);
}

/**
 * Test Description
 * ------------------------
 * - Same as Unit_hipMemcpyBatchAsync_Mixed_QueuedShaderWait_BackToBack with shader copies only,
 * a hundred batches, and two kernels queued on every other stream before each batch. The second
 * kernel keeps its barrier bit and lands on the stream's hardware queue after its last packet, so
 * the barrier-bit optimization clears the barrier bit of the stream's next packet. No packet of
 * the stream then retires the waits of its earlier shader copies, and more of them pile up than
 * the runtime keeps before it forces a barrier bit. The batches must neither hang the stream nor
 * change the copies' results.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Mixed_QueuedShaderWait_OtherStreamBarriers) {
  if (RunInEachSignalTracker("Unit_hipMemcpyBatchAsync_Mixed_QueuedShaderWait_OtherStreamBarriers")) {
    return;
  }
  RunQueuedShaderWaitBackToBack(true);
}

/**
 * Test Description
 * ------------------------
 * - Verifies a large D2D batch through the shader and SDMA copy paths.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2D_LargeBatch) {
  constexpr size_t copy_count = 1024 * 32;
  constexpr size_t copy_size = 64;
  constexpr size_t total_size = copy_count * copy_size;
  constexpr size_t copy_elements = copy_size / sizeof(int);
  const hipMemcpyFlags flag = GENERATE(hipMemcpyFlagDefault, hipMemcpyFlagExtPreferCE);

  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<int> src(LinearAllocs::hipMalloc, total_size);
  LinearAllocGuard<int> dst(LinearAllocs::hipMalloc, total_size);
  std::vector<void*> src_ptrs(copy_count);
  std::vector<void*> dst_ptrs(copy_count);
  std::vector<size_t> sizes(copy_count, copy_size);
  std::vector<int> values(total_size / sizeof(int));
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag)};
  size_t attrs_idx = 0;

  for (size_t i = 0; i < copy_count; ++i) {
    src_ptrs[i] = reinterpret_cast<char*>(src.ptr()) + i * copy_size;
    dst_ptrs[i] = reinterpret_cast<char*>(dst.ptr()) + i * copy_size;
    std::fill_n(values.data() + i * copy_elements, copy_elements,
                kPatternValue + static_cast<int>(i));
  }
  HIP_CHECK(hipMemcpy(src.ptr(), values.data(), total_size, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), copy_count, &attr,
                                &attrs_idx, 1, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  HIP_CHECK(hipMemcpy(values.data(), dst.ptr(), total_size, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < copy_count; ++i) {
    VerifyArrayFromBothEnds(values.data() + i * copy_elements, copy_elements,
                            kPatternValue + static_cast<int>(i), i);
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies that every entry of a batch reaches the right memory object when the batch refers to
 *   more memory objects than the batched lookup caches per call (16). The sets of objects in use
 *   rotate, move on and come back, so cached ranges are replaced and found again. Entries at the
 *   first and last byte of each allocation check the range ends.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2D_ManyMemoryObjects) {
  constexpr size_t kBuffers = 40;
  constexpr size_t kBufferBytes = 4 * kOneKiB;
  constexpr size_t kEntryBytes = 64;
  const hipMemcpyFlags flag = GENERATE(hipMemcpyFlagDefault, hipMemcpyFlagExtPreferCE);

  struct Entry {
    size_t src, src_off, dst, dst_off, size;
  };
  std::vector<Entry> entries;
  std::vector<size_t> dst_cursor(kBuffers, 0);  // next unwritten byte of each destination
  std::vector<size_t> src_cursor(kBuffers, 0);  // next source offset of each source
  const auto add = [&](size_t src, size_t src_off, size_t dst, size_t size) {
    REQUIRE(dst_cursor[dst] + size <= kBufferBytes);
    entries.push_back({src, src_off, dst, dst_cursor[dst], size});
    dst_cursor[dst] += size;
  };
  const auto addNext = [&](size_t src, size_t dst) {
    add(src, src_cursor[src], dst, kEntryBytes);
    src_cursor[src] = (src_cursor[src] + kEntryBytes) % kBufferBytes;
  };

  const auto run = [&]() {
    StreamGuard stream_guard(Streams::created);
    std::vector<std::vector<unsigned char>> src_values(kBuffers);
    std::vector<std::vector<unsigned char>> dst_expected(
        kBuffers, std::vector<unsigned char>(kBufferBytes, 0));
    std::vector<LinearAllocGuard<unsigned char>> allocations;
    std::vector<unsigned char*> src(kBuffers);
    std::vector<unsigned char*> dst(kBuffers);
    for (size_t b = 0; b < kBuffers; ++b) {
      src_values[b].resize(kBufferBytes);
      for (size_t o = 0; o < kBufferBytes; ++o) {
        src_values[b][o] = static_cast<unsigned char>((b * 131 + o * 7) % 251 + 1);
      }
      src[b] = static_cast<unsigned char*>(addBuffer(allocations, src_values[b],
                                                     LinearAllocs::hipMalloc));
      dst[b] = static_cast<unsigned char*>(addBuffer(allocations, dst_expected[b],
                                                     LinearAllocs::hipMalloc));
    }

    const size_t count = entries.size();
    REQUIRE(count > 0);
    std::vector<void*> src_ptrs(count);
    std::vector<void*> dst_ptrs(count);
    std::vector<size_t> sizes(count);
    for (size_t i = 0; i < count; ++i) {
      const Entry& e = entries[i];
      src_ptrs[i] = src[e.src] + e.src_off;
      dst_ptrs[i] = dst[e.dst] + e.dst_off;
      sizes[i] = e.size;
      std::copy_n(src_values[e.src].begin() + e.src_off, e.size,
                  dst_expected[e.dst].begin() + e.dst_off);
    }

    hipMemcpyAttributes attr{hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag)};
    size_t attrs_idx = 0;
    HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), count, &attr,
                                  &attrs_idx, 1, nullptr, stream_guard.stream()));
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    for (size_t b = 0; b < kBuffers; ++b) {
      requireBufferEquals(dst[b], dst_expected[b], LinearAllocs::hipMalloc);
    }
  };

  SECTION("Round robin over all objects") {
    for (size_t i = 0; i < 4 * kBuffers; ++i) addNext(i % kBuffers, (i * 7 + 3) % kBuffers);
    run();
  }
  SECTION("Working set that fits the cache") {
    for (size_t i = 0; i < 400; ++i) addNext(i % 12, 20 + (i * 5) % 12);
    run();
  }
  SECTION("Working set that moves on and comes back") {
    for (const size_t phase : {0, 1, 2, 0}) {
      for (size_t i = 0; i < 80; ++i) {
        addNext(phase * 10 + i % 10, 10 * ((phase + 2) % 4) + i * 3 % 10);
      }
    }
    run();
  }
  SECTION("One source, rotating destinations") {
    for (size_t i = 0; i < 4 * 24; ++i) addNext(0, i % 24);
    run();
  }
  SECTION("First and last bytes of the allocations") {
    for (size_t b = 0; b < kBuffers; ++b) {
      add(b, 0, b, 1);
      add(b, kBufferBytes - 1, b, 1);
      add(b, kBufferBytes - kEntryBytes, (b + 1) % kBuffers, kEntryBytes);
    }
    run();
  }
}

/**
 * Test Description
 * ------------------------
 * - Verifies a batch that becomes more SDMA operations than the device-memory signal ring holds
 *   (16 x ROC_SIGNAL_POOL_SIZE). Each source is copied to two destinations, so every source is
 *   its own broadcast operation.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2D_ManyBroadcasts) {
  // Eight times the ring's 16 x ROC_SIGNAL_POOL_SIZE signals (RetiringSignalTracker::max_signals_):
  // 16384 copies with the default pool of 64.
  const char* poolEnv = std::getenv("ROC_SIGNAL_POOL_SIZE");
  const size_t pool =
      poolEnv != nullptr ? std::clamp<size_t>(std::strtoul(poolEnv, nullptr, 10), 1, 1024) : 64;
  const size_t kSources = 8 * 16 * pool;
  constexpr size_t kDstsPerSource = 2;
  const size_t kCopyCount = kSources * kDstsPerSource;
  constexpr size_t kCopySize = 64;

  StreamGuard stream_guard(Streams::created);
  std::vector<unsigned char> srcValues(kSources * kCopySize);
  std::vector<unsigned char> dstValues(kCopyCount * kCopySize);
  for (size_t i = 0; i < kSources; ++i) {
    std::fill_n(srcValues.begin() + i * kCopySize, kCopySize,
                static_cast<unsigned char>(i % 251 + 1));
  }
  for (size_t i = 0; i < kCopyCount; ++i) {
    std::copy_n(srcValues.begin() + i / kDstsPerSource * kCopySize, kCopySize,
                dstValues.begin() + i * kCopySize);
  }
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  char* src = static_cast<char*>(addBuffer(allocations, srcValues, LinearAllocs::hipMalloc));
  char* dst = static_cast<char*>(addBuffer(
      allocations, std::vector<unsigned char>(dstValues.size(), 0), LinearAllocs::hipMalloc));

  std::vector<void*> srcPtrs(kCopyCount);
  std::vector<void*> dstPtrs(kCopyCount);
  std::vector<size_t> sizes(kCopyCount, kCopySize);
  for (size_t i = 0; i < kCopyCount; ++i) {
    srcPtrs[i] = src + i / kDstsPerSource * kCopySize;
    dstPtrs[i] = dst + i * kCopySize;
  }
  // PreferCE keeps the same-device copies on SDMA, where equal sources become broadcasts.
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtPreferCE};
  size_t attrsIdx = 0;

  HIP_CHECK(hipMemcpyBatchAsync(dstPtrs.data(), srcPtrs.data(), sizes.data(), kCopyCount, &attr,
                                &attrsIdx, 1, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  requireBufferEquals(dst, dstValues, LinearAllocs::hipMalloc);
}

/**
 * Test Description
 * ------------------------
 * - Verifies batches that are the first operation on their stream and mix a shader copy with
 *   SDMA broadcast operations. Every count below ROC_SIGNAL_POOL_SIZE runs, so one of them makes
 *   the device-memory signal ring rearm signals past the stream's prior signal.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_D2D_BroadcastsWithShaderCopy) {
  const char* poolEnv = std::getenv("ROC_SIGNAL_POOL_SIZE");
  const size_t pool =
      poolEnv != nullptr ? std::clamp<size_t>(std::strtoul(poolEnv, nullptr, 10), 1, 1024) : 64;
  if (pool < 2) {
    HIP_SKIP_TEST("ROC_SIGNAL_POOL_SIZE is too small for this test");
  }
  const size_t kMaxSources = pool - 1;
  constexpr size_t kDstsPerSource = 2;
  constexpr size_t kCopySize = 64;

  std::vector<unsigned char> srcValues(kMaxSources * kCopySize);
  std::vector<unsigned char> dstValues(kMaxSources * kDstsPerSource * kCopySize);
  for (size_t i = 0; i < kMaxSources; ++i) {
    std::fill_n(srcValues.begin() + i * kCopySize, kCopySize,
                static_cast<unsigned char>(i % 251 + 1));
  }
  for (size_t i = 0; i < kMaxSources * kDstsPerSource; ++i) {
    std::copy_n(srcValues.begin() + i / kDstsPerSource * kCopySize, kCopySize,
                dstValues.begin() + i * kCopySize);
  }
  const std::vector<unsigned char> shaderValues(kCopySize, 0xa5);
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  char* src = static_cast<char*>(addBuffer(allocations, srcValues, LinearAllocs::hipMalloc));
  char* dst = static_cast<char*>(addBuffer(
      allocations, std::vector<unsigned char>(dstValues.size(), 0), LinearAllocs::hipMalloc));
  void* shaderSrc = addBuffer(allocations, shaderValues, LinearAllocs::hipMalloc);
  void* shaderDst = addBuffer(allocations, std::vector<unsigned char>(kCopySize, 0),
                              LinearAllocs::hipMalloc);

  // PreferCE keeps the broadcasts on SDMA; the last copy has no preference and uses a shader.
  hipMemcpyAttributes attrs[2] = {
      {hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtPreferCE},
      {hipMemcpySrcAccessOrderStream, {}, {}, 0}};

  for (size_t sources = 1; sources <= kMaxSources; ++sources) {
    CAPTURE(sources);
    const size_t broadcastCopies = sources * kDstsPerSource;
    HIP_CHECK(hipMemset(dst, 0, dstValues.size()));
    HIP_CHECK(hipMemset(shaderDst, 0, kCopySize));
    // Pending work on the default stream would give the new stream a prior operation.
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<void*> srcPtrs(broadcastCopies + 1);
    std::vector<void*> dstPtrs(broadcastCopies + 1);
    std::vector<size_t> sizes(broadcastCopies + 1, kCopySize);
    for (size_t i = 0; i < broadcastCopies; ++i) {
      srcPtrs[i] = src + i / kDstsPerSource * kCopySize;
      dstPtrs[i] = dst + i * kCopySize;
    }
    srcPtrs[broadcastCopies] = shaderSrc;
    dstPtrs[broadcastCopies] = shaderDst;
    size_t attrsIdxs[2] = {0, broadcastCopies};

    // The batch must be the stream's first operation.
    StreamGuard stream_guard(Streams::created);
    HIP_CHECK(hipMemcpyBatchAsync(dstPtrs.data(), srcPtrs.data(), sizes.data(), srcPtrs.size(),
                                  attrs, attrsIdxs, 2, nullptr, stream_guard.stream()));
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

    const std::vector<unsigned char> expected(dstValues.begin(),
                                              dstValues.begin() + broadcastCopies * kCopySize);
    requireBufferEquals(dst, expected, LinearAllocs::hipMalloc);
    requireBufferEquals(shaderDst, shaderValues, LinearAllocs::hipMalloc);
  }
}
#endif

namespace {

constexpr size_t kMergeBufBytes = 1024 * kOneKiB;
constexpr int kMergeBufCount = 4;  // 0 and 1: sources, 2 and 3: destinations (on the peer device)

// Peer access between the first accessible device pair, enabled for the scope.
struct PeerScope {
  std::vector<std::pair<int, int>> pairs;
  int src_device = 0;
  int dst_device = 0;
  // `same_device` puts the destinations on the source device, so the copies are intra-device and
  // one GPU is enough.
  explicit PeerScope(bool same_device = false) {
    if (!same_device) {
      pairs.push_back(GetPeerAccessibleDevicePairs().front());
      src_device = pairs.front().first;
      dst_device = pairs.front().second;
      EnablePeerAccess(pairs);
    }
    HIP_CHECK(hipSetDevice(src_device));
  }
  ~PeerScope() {
    if (!pairs.empty()) DisablePeerAccess(pairs);
    static_cast<void>(hipSetDevice(src_device));
  }
};

LinearAllocGuard<uint8_t> AllocOn(int device, size_t bytes) {
  HIP_CHECK(hipSetDevice(device));
  return LinearAllocGuard<uint8_t>(LinearAllocs::hipMalloc, bytes);
}

// One entry of a batch, as buffer indexes and offsets into the four buffers.
struct MergeEntry {
  int src;
  size_t src_off;
  int dst;
  size_t dst_off;
  size_t size;
};

// Mixes the high address bits, so ranges a power of two apart (such as 512 KiB) hold different
// bytes.
uint8_t MergeByte(int buf, size_t i) {
  return static_cast<uint8_t>((i * 2654435761u >> 13) + buf * 17 + 5);
}

// Runs `entries` as one batch and checks every byte of the four allocations against a host model.
// The destination ranges must be disjoint from each other and from every source range.
void RunMergeBatch(const PeerScope& peers, const std::vector<MergeEntry>& entries,
                   std::vector<hipMemcpyAttributes> attrs, std::vector<size_t> attrs_idxs) {
  std::vector<LinearAllocGuard<uint8_t>> bufs;
  std::vector<std::vector<uint8_t>> expected(kMergeBufCount, std::vector<uint8_t>(kMergeBufBytes));
  for (int b = 0; b < kMergeBufCount; ++b) {
    bufs.push_back(AllocOn(b < 2 ? peers.src_device : peers.dst_device, kMergeBufBytes));
    for (size_t i = 0; i < kMergeBufBytes; ++i) {
      expected[b][i] = MergeByte(b, i);
    }
    HIP_CHECK(hipMemcpy(bufs[b].ptr(), expected[b].data(), kMergeBufBytes, hipMemcpyHostToDevice));
  }
  HIP_CHECK(hipSetDevice(peers.src_device));
  StreamGuard stream_guard(Streams::created);

  std::vector<void*> dsts;
  std::vector<void*> srcs;
  std::vector<size_t> sizes;
  for (const MergeEntry& e : entries) {
    srcs.push_back(bufs[e.src].ptr() + e.src_off);
    dsts.push_back(bufs[e.dst].ptr() + e.dst_off);
    sizes.push_back(e.size);
    for (size_t i = 0; i < e.size; ++i) {
      expected[e.dst][e.dst_off + i] = MergeByte(e.src, e.src_off + i);
    }
  }

  size_t fail_idx = ~size_t{0};
  HIP_CHECK(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), entries.size(),
                                attrs.data(), attrs_idxs.data(), attrs.size(), &fail_idx,
                                stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  std::vector<uint8_t> got(kMergeBufBytes);
  for (int b = 0; b < kMergeBufCount; ++b) {
    HIP_CHECK(hipMemcpy(got.data(), bufs[b].ptr(), kMergeBufBytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kMergeBufBytes; ++i) {
      if (got[i] != expected[b][i]) {
        INFO("buffer " << b << ", byte " << i);
        REQUIRE(got[i] == expected[b][i]);
      }
    }
  }
}

}  // namespace

/**
 * Test Description
 * ------------------------
 * - The runtime merges a batch entry into the previous copy when both ranges continue it inside the
 * same two allocations and the attributes match. A merge only changes how many copies are issued,
 * so the data shows whether it was right.
 * - Verifies every byte of four allocations after batches that are adjacent or not in source and
 * destination, cross allocations, interleave allocation pairs, change attributes mid-run, mix
 * sizes, or are randomized, for intra-device and peer-to-peer copies, on the shader and on SDMA.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 *  - Two GPUs with peer access
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries) {
  const PeerScope peers(GENERATE(true, false));  // intra-device first: it needs one GPU
  constexpr size_t kChunk = 64;
  constexpr size_t kChunks = 2560;
#if HT_AMD
  const hipMemcpyFlags flag = GENERATE(hipMemcpyFlagDefault, hipMemcpyFlagExtPreferCE);
#else
  const hipMemcpyFlags flag = hipMemcpyFlagDefault;
#endif
  const std::vector<hipMemcpyAttributes> attrs = {
      {hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag)}};
  const std::vector<size_t> attrs_idxs = {0};

  // `stride_src` and `stride_dst` are the distances between entries: kChunk makes them adjacent.
  const auto chunked = [&](size_t stride_src, size_t stride_dst) {
    std::vector<MergeEntry> entries;
    for (size_t i = 0; i < kChunks; ++i) {
      entries.push_back({0, 1 * kOneKiB + i * stride_src, 2, 3 * kOneKiB + i * stride_dst, kChunk});
    }
    return entries;
  };

  SECTION("Adjacent in source and destination") {
    RunMergeBatch(peers, chunked(kChunk, kChunk), attrs, attrs_idxs);
  }
  SECTION("Adjacent in source, gaps in destination") {
    RunMergeBatch(peers, chunked(kChunk, 2 * kChunk), attrs, attrs_idxs);
  }
  SECTION("Adjacent in destination, gaps in source") {
    RunMergeBatch(peers, chunked(2 * kChunk, kChunk), attrs, attrs_idxs);
  }
  SECTION("Gaps in source and destination") {
    RunMergeBatch(peers, chunked(2 * kChunk, 2 * kChunk), attrs, attrs_idxs);
  }
  SECTION("Adjacent offsets in a different source allocation") {
    // Every seventh entry reads allocation 1 at the offset where the previous entry stopped
    // reading allocation 0.
    std::vector<MergeEntry> entries = chunked(kChunk, kChunk);
    for (size_t i = 3; i < kChunks; i += 7) {
      entries[i].src = 1;
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Adjacent offsets in a different destination allocation") {
    std::vector<MergeEntry> entries = chunked(kChunk, kChunk);
    for (size_t i = 2; i < kChunks; i += 5) {
      entries[i].dst = 3;
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Source and destination in the same allocation") {
    // Sources in the lower half of allocation 1, destinations in its upper half.
    std::vector<MergeEntry> entries;
    for (size_t i = 0; i < kChunks; ++i) {
      entries.push_back({1, i * kChunk, 1, kMergeBufBytes / 2 + i * kChunk, kChunk});
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Entries of different sizes") {
    std::vector<MergeEntry> entries;
    size_t offset = 0;
    const size_t cycle[] = {1, 7, 64, 3, 300, 16};
    for (size_t i = 0; i < kChunks; ++i) {
      const size_t size = cycle[i % std::size(cycle)];
      entries.push_back({0, offset, 2, offset + 100, size});
      offset += size;
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Two allocation pairs interleaved, each adjacent in itself") {
    // Entries alternate between source 0 -> destination 2 and source 1 -> destination 3, so the
    // neighbours of an entry are in the other pair; every second entry continues the one before it.
    std::vector<MergeEntry> entries;
    for (size_t i = 0; i < kChunks; ++i) {
      const int pair = static_cast<int>(i % 2);
      const size_t k = i / 2;
      entries.push_back(
          {pair, 1 * kOneKiB + k * kChunk, 2 + pair, 3 * kOneKiB + k * kChunk, kChunk});
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Interleaved pairs with a gap in one of them") {
    std::vector<MergeEntry> entries;
    for (size_t i = 0; i < kChunks; ++i) {
      const int pair = static_cast<int>(i % 2);
      const size_t k = i / 2;
      entries.push_back({pair, 1 * kOneKiB + k * kChunk * (pair + 1), 2 + pair,
                         3 * kOneKiB + k * kChunk, kChunk});
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Attributes change in the middle of an adjacent run") {
    // The first half uses the first attribute and the second half the second, so the run is cut.
    const std::vector<hipMemcpyAttributes> two_attrs = {
        {hipMemcpySrcAccessOrderAny, {}, {}, hipMemcpyFlagDefault},
        {hipMemcpySrcAccessOrderStream, {}, {}, static_cast<unsigned int>(flag)}};
    RunMergeBatch(peers, chunked(kChunk, kChunk), two_attrs, {0, kChunks / 2});
  }
  SECTION("Attribute records differing only in a flag CopyMetadata does not carry") {
    // PreferOverlapWithCompute is not part of the runtime's copy metadata, so entries of the two
    // records may merge; the data must be right either way.
    const std::vector<hipMemcpyAttributes> two_attrs = {
        {hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag)},
        {hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag) |
                                                 hipMemcpyFlagPreferOverlapWithCompute}};
    RunMergeBatch(peers, chunked(kChunk, kChunk), two_attrs, {0, kChunks / 2});
  }
  SECTION("Small batch, adjacent") {
    std::vector<MergeEntry> entries = chunked(kChunk, kChunk);
    entries.resize(8);
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
  SECTION("Randomized runs") {
    uint32_t state = 12345;
    const auto next = [&state](size_t bound) {
      state = state * 1664525u + 1013904223u;
      return static_cast<size_t>(state >> 8) % bound;
    };
    // Per destination allocation, the next unwritten offset; destinations never overlap.
    size_t cursor[2] = {0, 0};
    std::vector<MergeEntry> entries;
    for (size_t i = 0; i < 4000; ++i) {
      const size_t size = 16 + next(112);
      MergeEntry e{};
      const bool continue_src =
          !entries.empty() && next(100) < 75 &&
          entries.back().src_off + entries.back().size + size <= kMergeBufBytes;
      if (continue_src) {
        e.src = entries.back().src;
        e.src_off = entries.back().src_off + entries.back().size;
      } else {
        e.src = static_cast<int>(next(2));
        e.src_off = next(kMergeBufBytes - size);
      }
      const bool continue_dst = !entries.empty() && next(100) < 75;
      e.dst = continue_dst ? entries.back().dst : static_cast<int>(2 + next(2));
      size_t& cur = cursor[e.dst - 2];
      e.dst_off = cur + (next(2) != 0 ? 0 : 16 + next(48));
      e.size = size;
      cur = e.dst_off + size;
      entries.push_back(e);
    }
    RunMergeBatch(peers, entries, attrs, attrs_idxs);
  }
}

#if HT_AMD  // The swap, indirect and signal operations and the extended attributes are AMD-only
namespace {

constexpr size_t kOpEntry = 64;
constexpr size_t kOpEntries = 512;
constexpr size_t kOpBytes = kOpEntries * kOpEntry;

std::vector<unsigned char> OpPattern(size_t bytes, int seed) {
  std::vector<unsigned char> data(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    data[i] = static_cast<unsigned char>((i * 2654435761u >> 13) + seed * 29 + 3);
  }
  return data;
}

}  // namespace

/**
 * Test Description
 * ------------------------
 * - The runtime merges adjacent copies of a batch, but not swap or indirect entries, nor entries
 * with signals, whose results differ from one longer copy. Verifies, with entries that are adjacent
 * in source and destination, that every entry keeps its own effect: each swap exchanges its range,
 * each indirect entry copies the data its pointer slot refers to, and each signal arrives.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 *  - SDMA support for the operation (the section is skipped otherwise)
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries_Ops) {
  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  const std::vector<unsigned char> first = OpPattern(kOpBytes, 1);
  const std::vector<unsigned char> second = OpPattern(kOpBytes, 2);
  auto* a = static_cast<unsigned char*>(addBuffer(allocations, first, LinearAllocs::hipMalloc));
  auto* b = static_cast<unsigned char*>(addBuffer(allocations, second, LinearAllocs::hipMalloc));
  std::vector<void*> dsts(kOpEntries);
  std::vector<void*> srcs(kOpEntries);
  std::vector<size_t> sizes(kOpEntries, kOpEntry);
  size_t attrs_idx = 0;
  size_t fail_idx = 0;

  SECTION("Swap") {
    for (size_t i = 0; i < kOpEntries; ++i) {
      dsts[i] = a + i * kOpEntry;
      srcs[i] = b + i * kOpEntry;
    }
    hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, hipMemcpyFlagExtOpSwap};
    const hipError_t err = hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kOpEntries,
                                               &attr, &attrs_idx, 1, &fail_idx,
                                               stream_guard.stream());
    if (err == hipErrorNotSupported) HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
    HIP_CHECK(err);
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    requireBufferEquals(a, second, LinearAllocs::hipMalloc);
    requireBufferEquals(b, first, LinearAllocs::hipMalloc);
  }

  SECTION("Indirect source") {
    // Slot i, one entry's stride apart, holds the address of the data of entry i.
    std::vector<unsigned char> slot_bytes(kOpBytes, 0);
    for (size_t i = 0; i < kOpEntries; ++i) {
      unsigned char* target = a + i * kOpEntry;
      std::memcpy(slot_bytes.data() + i * kOpEntry, &target, sizeof(target));
    }
    auto* slots =
        static_cast<unsigned char*>(addBuffer(allocations, slot_bytes, LinearAllocs::hipMalloc));
    for (size_t i = 0; i < kOpEntries; ++i) {
      dsts[i] = b + i * kOpEntry;
      srcs[i] = slots + i * kOpEntry;
    }
    hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {},
                             hipMemcpyFlagExtOpIndirectSrc};
    const hipError_t err = hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kOpEntries,
                                               &attr, &attrs_idx, 1, &fail_idx,
                                               stream_guard.stream());
    if (err == hipErrorNotSupported) HIP_SKIP_TEST(HipTest::SkipReason::kSdmaIndirectUnsupported);
    HIP_CHECK(err);
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    requireBufferEquals(b, first, LinearAllocs::hipMalloc);
  }

  SECTION("Signals") {
    // Every entry adds one to the counter, so a signal lost to a merge shows in the total.
    uint64_t* counter = nullptr;
    HIP_CHECK(hipMalloc(&counter, sizeof(uint64_t)));
    HIP_CHECK(hipMemset(counter, 0, sizeof(uint64_t)));
    std::vector<hipExtMemcpySignal> signals(kOpEntries);
    for (size_t i = 0; i < kOpEntries; ++i) {
      dsts[i] = b + i * kOpEntry;
      srcs[i] = a + i * kOpEntry;
      signals[i].addr = counter;
      signals[i].data = 1;
      signals[i].signalOp = hipExtMemcpySignalAdd;
    }
    hipExtMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    const hipError_t err =
        hipExtMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), nullptr, nullptr,
                               signals.data(), kOpEntries, &attr, &attrs_idx, 1,
                               stream_guard.stream());
    if (err == hipErrorNotSupported) {
      HIP_CHECK(hipFree(counter));
      HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
    }
    HIP_CHECK(err);
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    uint64_t total = 0;
    HIP_CHECK(hipMemcpy(&total, counter, sizeof(total), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(counter));
    REQUIRE(total == kOpEntries);
    requireBufferEquals(b, first, LinearAllocs::hipMalloc);
  }
}

/**
 * Test Description
 * ------------------------
 * - Entries that ask to be issued individually (PreferLinear) or as a broadcast (PreferBroadcast)
 * are not merged. Verifies every byte after a batch of adjacent entries with each of the two
 * attributes, with and without a copy engine preference.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries_IndividualHints) {
  const unsigned int hint = GENERATE(static_cast<unsigned int>(hipMemcpyFlagExtPreferLinear),
                                     static_cast<unsigned int>(hipMemcpyFlagExtPreferBroadcast));
  const unsigned int engine =
      GENERATE(static_cast<unsigned int>(hipMemcpyFlagDefault),
               static_cast<unsigned int>(hipMemcpyFlagExtPreferCE));
  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  const std::vector<unsigned char> data = OpPattern(kOpBytes, 1);
  auto* src = static_cast<unsigned char*>(addBuffer(allocations, data, LinearAllocs::hipMalloc));
  auto* dst = static_cast<unsigned char*>(
      addBuffer(allocations, std::vector<unsigned char>(kOpBytes, 0), LinearAllocs::hipMalloc));
  std::vector<void*> dsts(kOpEntries);
  std::vector<void*> srcs(kOpEntries);
  std::vector<size_t> sizes(kOpEntries, kOpEntry);
  for (size_t i = 0; i < kOpEntries; ++i) {
    dsts[i] = dst + i * kOpEntry;
    srcs[i] = src + i * kOpEntry;
  }
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hint | engine;
  size_t attrs_idx = 0;
  HIP_CHECK(hipExtMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), nullptr, nullptr,
                                   nullptr, kOpEntries, &attr, &attrs_idx, 1,
                                   stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  requireBufferEquals(dst, data, LinearAllocs::hipMalloc);
}

/**
 * Test Description
 * ------------------------
 * - The peer-to-peer copy path depends on the size: up to 1 MiB on the shader, above it on SDMA.
 * Entries merge only when the entry, the copy it extends and the result all take the same path.
 * Verifies every byte after adjacent peer-to-peer entries whose merged size grows past the cutoff.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 *  - Two GPUs with peer access
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries_CrossesCutoff) {
  const size_t chunk = GENERATE(size_t{16} * kOneKiB, size_t{64} * kOneKiB, size_t{200} * kOneKiB);
  constexpr size_t kBytes = 4 * 1024 * kOneKiB;
  const size_t count = kBytes / 2 / chunk;
  const PeerScope peers;
  auto src = AllocOn(peers.src_device, kBytes);
  auto dst = AllocOn(peers.dst_device, kBytes);
  HIP_CHECK(hipSetDevice(peers.src_device));
  StreamGuard stream_guard(Streams::created);
  const std::vector<unsigned char> data = OpPattern(kBytes, 1);
  HIP_CHECK(hipMemcpy(src.ptr(), data.data(), kBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipSetDevice(peers.dst_device));
  HIP_CHECK(hipMemset(dst.ptr(), 0xEE, kBytes));
  HIP_CHECK(hipSetDevice(peers.src_device));

  std::vector<void*> dsts(count);
  std::vector<void*> srcs(count);
  std::vector<size_t> sizes(count, chunk);
  for (size_t i = 0; i < count; ++i) {
    srcs[i] = src.ptr() + i * chunk;
    dsts[i] = dst.ptr() + i * chunk;
  }
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderAny, {}, {}, hipMemcpyFlagDefault};
  size_t attrs_idx = 0;
  HIP_CHECK(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), count, &attr, &attrs_idx, 1,
                                nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  std::vector<unsigned char> expected(kBytes, 0xEE);
  std::copy_n(data.begin(), count * chunk, expected.begin());
  std::vector<unsigned char> got(kBytes);
  HIP_CHECK(hipMemcpy(got.data(), dst.ptr(), kBytes, hipMemcpyDeviceToHost));
  REQUIRE(got == expected);
}

/**
 * Test Description
 * ------------------------
 * - A batch captured from a stream becomes one graph node, which holds the entries after merging.
 * Verifies every byte after launching the graph for batches of adjacent entries, on the shader and
 * on SDMA.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries_Graph) {
  constexpr size_t kEntries = 2560;
  constexpr size_t kBytes = kEntries * kOpEntry;
  const hipMemcpyFlags flag = GENERATE(hipMemcpyFlagDefault, hipMemcpyFlagExtPreferCE);
  HIP_CHECK(hipSetDevice(0));
  StreamGuard stream_guard(Streams::created);
  std::vector<LinearAllocGuard<unsigned char>> allocations;
  const std::vector<unsigned char> data = OpPattern(kBytes, 1);
  auto* src = static_cast<unsigned char*>(addBuffer(allocations, data, LinearAllocs::hipMalloc));
  auto* dst = static_cast<unsigned char*>(
      addBuffer(allocations, std::vector<unsigned char>(kBytes, 0), LinearAllocs::hipMalloc));
  std::vector<void*> dsts(kEntries);
  std::vector<void*> srcs(kEntries);
  std::vector<size_t> sizes(kEntries, kOpEntry);
  for (size_t i = 0; i < kEntries; ++i) {
    srcs[i] = src + i * kOpEntry;
    dsts[i] = dst + i * kOpEntry;
  }
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderAny, {}, {}, static_cast<unsigned int>(flag)};
  size_t attrs_idx = 0;

  HIP_CHECK(hipStreamBeginCapture(stream_guard.stream(), hipStreamCaptureModeRelaxed));
  HIP_CHECK(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kEntries, &attr,
                                &attrs_idx, 1, nullptr, stream_guard.stream()));
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamEndCapture(stream_guard.stream(), &graph));
  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  requireBufferEquals(dst, data, LinearAllocs::hipMalloc);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}
#endif

#if HT_AMD  // CUDA 13+ has no failIdx, and the swap flag is AMD-only
namespace {
constexpr size_t kFailEntry = 64;
constexpr size_t kFailEntries = 2560;
constexpr size_t kFailBytes = kFailEntries * kFailEntry;
}  // namespace

/**
 * Test Description
 * ------------------------
 * - Entries are validated before any copy is enqueued, and a failure reports the entry's own index
 * whatever merging the runtime does.
 * - Verifies, for 2560 peer-to-peer entries adjacent in source and destination, that an invalid
 * entry at several positions fails with its own index, nothing is copied, and the repaired batch
 * copies everything.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 *  - Two GPUs with peer access
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries_FailIdx) {
  const size_t bad =
      GENERATE(size_t{0}, size_t{1}, kFailEntries / 2, kFailEntries - 2, kFailEntries - 1);
  enum class Defect { kZeroSize, kNullDst, kNullSrc, kPastEnd };
  const Defect defect = GENERATE(Defect::kZeroSize, Defect::kNullDst, Defect::kNullSrc,
                                 Defect::kPastEnd);

  const PeerScope peers;
  auto src = AllocOn(peers.src_device, kFailBytes);
  auto dst = AllocOn(peers.dst_device, kFailBytes);
  HIP_CHECK(hipSetDevice(peers.src_device));
  StreamGuard stream_guard(Streams::created);
  hipMemcpyAttributes prefer_ce{hipMemcpySrcAccessOrderAny, {}, {}, hipMemcpyFlagExtPreferCE};
  size_t attrs_idx = 0;
  std::vector<uint8_t> pattern(kFailBytes);
  for (size_t i = 0; i < kFailBytes; ++i) {
    pattern[i] = MergeByte(0, i);
  }
  HIP_CHECK(hipMemcpy(src.ptr(), pattern.data(), kFailBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dst.ptr(), 0xEE, kFailBytes));

  std::vector<void*> srcs(kFailEntries);
  std::vector<void*> dsts(kFailEntries);
  std::vector<size_t> sizes(kFailEntries, kFailEntry);
  for (size_t i = 0; i < kFailEntries; ++i) {
    srcs[i] = src.ptr() + i * kFailEntry;
    dsts[i] = dst.ptr() + i * kFailEntry;
  }
  switch (defect) {
    case Defect::kZeroSize:
      sizes[bad] = 0;
      break;
    case Defect::kNullDst:
      dsts[bad] = nullptr;
      break;
    case Defect::kNullSrc:
      srcs[bad] = nullptr;
      break;
    case Defect::kPastEnd:
      // Starts inside the allocation and runs past its end.
      sizes[bad] = kFailBytes + 1;
      break;
  }

  size_t fail_idx = ~size_t{0};
  HIP_CHECK_ERROR(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kFailEntries,
                                      &prefer_ce, &attrs_idx, 1, &fail_idx,
                                      stream_guard.stream()),
                  hipErrorInvalidValue);
  consumeLastError();
  REQUIRE(fail_idx == bad);

  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  std::vector<uint8_t> got(kFailBytes);
  HIP_CHECK(hipMemcpy(got.data(), dst.ptr(), kFailBytes, hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(got.begin(), got.end(), [](uint8_t b) { return b == 0xEE; }));

  // The same batch with the defect repaired copies everything.
  srcs[bad] = src.ptr() + bad * kFailEntry;
  dsts[bad] = dst.ptr() + bad * kFailEntry;
  sizes[bad] = kFailEntry;
  fail_idx = ~size_t{0};
  HIP_CHECK(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kFailEntries, &prefer_ce,
                                &attrs_idx, 1, &fail_idx, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  HIP_CHECK(hipMemcpy(got.data(), dst.ptr(), kFailBytes, hipMemcpyDeviceToHost));
  REQUIRE(got == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A swap entry with misaligned addresses comes after peer-to-peer entries that merge. The failure
 * reports the swap entry's own index and nothing is copied.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 *  - Two GPUs with peer access
 *  - SDMA swap support (the case is skipped otherwise)
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_AdjacentEntries_FailIdx_Swap) {
  const size_t bad = GENERATE(size_t{1}, kFailEntries / 2, kFailEntries - 1);

  const PeerScope peers;
  auto src = AllocOn(peers.src_device, kFailBytes + 8);
  auto dst = AllocOn(peers.dst_device, kFailBytes + 8);
  HIP_CHECK(hipSetDevice(peers.src_device));
  StreamGuard stream_guard(Streams::created);
  HIP_CHECK(hipMemset(src.ptr(), 0x11, kFailBytes + 8));
  HIP_CHECK(hipMemset(dst.ptr(), 0xEE, kFailBytes + 8));

  // Entries are 64-byte steps from an aligned base; the swap entry is moved one byte off.
  std::vector<void*> srcs(kFailEntries);
  std::vector<void*> dsts(kFailEntries);
  std::vector<size_t> sizes(kFailEntries, kFailEntry);
  for (size_t i = 0; i < kFailEntries; ++i) {
    srcs[i] = src.ptr() + i * kFailEntry;
    dsts[i] = dst.ptr() + i * kFailEntry;
  }
  srcs[bad] = src.ptr() + bad * kFailEntry + 1;
  dsts[bad] = dst.ptr() + bad * kFailEntry + 1;
  sizes[bad] = kFailEntry - 1;

  // PreferCE everywhere except the swap entry.
  hipMemcpyAttributes attrs[3] = {
      {hipMemcpySrcAccessOrderAny, {}, {}, hipMemcpyFlagExtPreferCE},
      {hipMemcpySrcAccessOrderAny, {}, {}, hipMemcpyFlagExtOpSwap},
      {hipMemcpySrcAccessOrderAny, {}, {}, hipMemcpyFlagExtPreferCE}};
  size_t attrs_idxs[3] = {0, bad, bad + 1};
  const size_t num_attrs = bad + 1 < kFailEntries ? 3 : 2;

  size_t fail_idx = ~size_t{0};
  const hipError_t status =
      hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), kFailEntries, attrs, attrs_idxs,
                          num_attrs, &fail_idx, stream_guard.stream());
  consumeLastError();
  if (status == hipErrorNotSupported && fail_idx == ~size_t{0}) {
    HIP_SKIP_TEST("Skipping because SDMA swap is not supported on this device");
  }
  REQUIRE(status == hipErrorInvalidValue);
  REQUIRE(fail_idx == bad);

  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  std::vector<uint8_t> got(kFailBytes + 8);
  HIP_CHECK(hipMemcpy(got.data(), dst.ptr(), kFailBytes + 8, hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(got.begin(), got.end(), [](uint8_t b) { return b == 0xEE; }));
}

#endif  // HT_AMD

#if HT_AMD && !defined(_WIN32)

namespace {

constexpr size_t kKiB = 1024;
constexpr size_t kExternalBytes = 64 * kKiB;

// Buffer views of one external allocation: the inner view sits inside the outer view.
constexpr size_t kOuterOffset = 0;
constexpr size_t kOuterSize = 32 * kKiB;
constexpr size_t kInnerOffset = 8 * kKiB;
constexpr size_t kInnerSize = 8 * kKiB;

uint8_t PatternByte(size_t i) { return static_cast<uint8_t>(i * 7 + 3); }

// Imports a dmabuf of a device allocation as external memory and creates the nested buffer views.
// The views are separate memory objects that overlap in the runtime's global memory-object map.
class NestedViews {
 public:
  NestedViews() = default;
  NestedViews(const NestedViews&) = delete;
  NestedViews& operator=(const NestedViews&) = delete;
  ~NestedViews() {
    static_cast<void>(Release());
  }

  // Frees the views, destroys the external memory, then closes the exported dmabuf descriptor.
  // hipDestroyExternalMemory does not release the mapped buffers (each view has its own global-map
  // entry and is freed with hipFree), and the runtime does not take ownership of the descriptor.
  // Safe to call more than once and after a partly completed Create.
  hipError_t Release() {
    hipError_t result = hipSuccess;
    const auto keep_first_error = [&result](hipError_t err) {
      if (result == hipSuccess) {
        result = err;
      }
    };
    if (inner_ != nullptr) {
      keep_first_error(hipFree(inner_));
      inner_ = nullptr;
    }
    if (outer_ != nullptr) {
      keep_first_error(hipFree(outer_));
      outer_ = nullptr;
    }
    if (ext_mem_ != nullptr) {
      keep_first_error(hipDestroyExternalMemory(ext_mem_));
      ext_mem_ = nullptr;
    }
    if (fd_ >= 0) {
      static_cast<void>(close(fd_));
      fd_ = -1;
    }
    return result;
  }

  // Returns false if the device cannot export or import the allocation.
  bool Create(void* device_alloc) {
    int fd = -1;
    hipError_t err = hipMemGetHandleForAddressRange(&fd, reinterpret_cast<hipDeviceptr_t>(device_alloc),
                                                    kExternalBytes, hipMemRangeHandleTypeDmaBufFd, 0);
    if (err == hipErrorNotSupported) {
      consumeLastError();
      return false;
    }
    HIP_CHECK(err);
    fd_ = fd;

    hipExternalMemoryHandleDesc handle_desc{};
    handle_desc.type = hipExternalMemoryHandleTypeOpaqueFd;
    handle_desc.handle.fd = fd;
    handle_desc.size = kExternalBytes;
    err = hipImportExternalMemory(&ext_mem_, &handle_desc);
    if (err == hipErrorNotSupported) {
      consumeLastError();
      return false;
    }
    HIP_CHECK(err);

    hipExternalMemoryBufferDesc outer_desc{};
    outer_desc.offset = kOuterOffset;
    outer_desc.size = kOuterSize;
    HIP_CHECK(hipExternalMemoryGetMappedBuffer(&outer_, ext_mem_, &outer_desc));
    hipExternalMemoryBufferDesc inner_desc{};
    inner_desc.offset = kInnerOffset;
    inner_desc.size = kInnerSize;
    HIP_CHECK(hipExternalMemoryGetMappedBuffer(&inner_, ext_mem_, &inner_desc));
    return true;
  }

  uint8_t* outer() const { return static_cast<uint8_t*>(outer_); }
  uint8_t* inner() const { return static_cast<uint8_t*>(inner_); }

 private:
  int fd_ = -1;
  hipExternalMemory_t ext_mem_ = nullptr;
  void* outer_ = nullptr;
  void* inner_ = nullptr;
};

struct Copy {
  void* src;
  size_t dst_offset;
  size_t size;
};

}  // namespace

/**
 * Test Description
 * ------------------------
 * - The global memory-object map can hold nested entries: buffer views created by
 * hipExternalMemoryGetMappedBuffer of one external allocation. A pointer inside the inner view
 * belongs to the inner view, so a copy that starts there and runs past the inner view's end is out
 * of bounds, even though it still lies inside the outer view.
 * - Verifies that hipMemcpyBatchAsync reports that error whichever order the entries are in, and
 * that valid copies from both views succeed and move the right data. The result must not depend on
 * whether an earlier entry of the batch resolved to the outer view.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 *  - Linux, with dmabuf export and external memory import support
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_NestedBufferViews) {
  HIP_CHECK(hipSetDevice(0));

  LinearAllocGuard<uint8_t> external(LinearAllocs::hipMalloc, kExternalBytes);
  std::vector<uint8_t> pattern(kExternalBytes);
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = PatternByte(i);
  }
  HIP_CHECK(hipMemcpy(external.ptr(), pattern.data(), kExternalBytes, hipMemcpyHostToDevice));

  NestedViews views;
  if (!views.Create(external.ptr())) {
    HIP_SKIP_TEST("Skipping because dmabuf export or external memory import is not supported");
  }
  REQUIRE(views.inner() == views.outer() + (kInnerOffset - kOuterOffset));

  LinearAllocGuard<uint8_t> dst(LinearAllocs::hipMalloc, kExternalBytes);
  HIP_CHECK(hipMemset(dst.ptr(), 0, kExternalBytes));
  StreamGuard stream_guard(Streams::created);

  // Entirely inside the outer view, before the inner view starts.
  const Copy in_outer{views.outer() + kOuterOffset, 0, 4 * kKiB};
  // Entirely inside the inner view.
  const Copy in_inner{views.inner() + 1 * kKiB, 8 * kKiB, 2 * kKiB};
  // Starts inside the inner view and runs 2 KiB past its end, still inside the outer view.
  const Copy past_inner{views.inner() + 6 * kKiB, 16 * kKiB, 4 * kKiB};

  const auto run = [&](const std::vector<Copy>& copies, size_t* fail_idx) {
    std::vector<void*> dsts;
    std::vector<void*> srcs;
    std::vector<size_t> sizes;
    for (const Copy& c : copies) {
      srcs.push_back(c.src);
      dsts.push_back(dst.ptr() + c.dst_offset);
      sizes.push_back(c.size);
    }
    *fail_idx = ~size_t{0};
    return hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), copies.size(), nullptr,
                               nullptr, 0, fail_idx, stream_guard.stream());
  };

  // The expected content of the destination for a copy: the bytes of the external allocation that
  // the source pointer addresses.
  const auto expect_copied = [&](const Copy& c) {
    const size_t ext_offset = static_cast<size_t>(static_cast<uint8_t*>(c.src) - views.outer()) +
                              kOuterOffset;
    std::vector<uint8_t> got(c.size);
    HIP_CHECK(hipMemcpy(got.data(), dst.ptr() + c.dst_offset, c.size, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < c.size; ++i) {
      INFO("dst offset " << c.dst_offset << " byte " << i);
      REQUIRE(got[i] == PatternByte(ext_offset + i));
    }
  };

  SECTION("Copy past the inner view alone is rejected") {
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(run({past_inner}, &fail_idx), hipErrorInvalidValue);
    consumeLastError();
    REQUIRE(fail_idx == 0);
  }

  SECTION("Copies inside each view succeed, in either order") {
    const bool outer_first = GENERATE(true, false);
    const std::vector<Copy> copies = outer_first ? std::vector<Copy>{in_outer, in_inner}
                                                 : std::vector<Copy>{in_inner, in_outer};
    size_t fail_idx = 0;
    HIP_CHECK(run(copies, &fail_idx));
    HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
    expect_copied(in_outer);
    expect_copied(in_inner);
  }

  SECTION("Copy past the inner view is rejected after an entry in the outer view") {
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(run({in_outer, past_inner}, &fail_idx), hipErrorInvalidValue);
    consumeLastError();
    REQUIRE(fail_idx == 1);
  }

  SECTION("Copy past the inner view is rejected before an entry in the outer view") {
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(run({past_inner, in_outer}, &fail_idx), hipErrorInvalidValue);
    consumeLastError();
    REQUIRE(fail_idx == 0);
  }

  SECTION("Copy past the inner view is rejected after an entry in the inner view") {
    size_t fail_idx = 0;
    HIP_CHECK_ERROR(run({in_inner, past_inner}, &fail_idx), hipErrorInvalidValue);
    consumeLastError();
    REQUIRE(fail_idx == 1);
  }

  // Release the views and the external memory, and check that the views are really gone: before,
  // both pointers are registered device memory; after, the runtime no longer knows them.
  const void* outer_ptr = views.outer();
  const void* inner_ptr = views.inner();
  const auto memory_type_of = [](const void* ptr) {
    hipPointerAttribute_t attributes{};
    HIP_CHECK(hipPointerGetAttributes(&attributes, ptr));
    return attributes.type;
  };
  REQUIRE(memory_type_of(outer_ptr) == hipMemoryTypeDevice);
  REQUIRE(memory_type_of(inner_ptr) == hipMemoryTypeDevice);
  HIP_CHECK(views.Release());
  REQUIRE(memory_type_of(outer_ptr) == hipMemoryTypeUnregistered);
  REQUIRE(memory_type_of(inner_ptr) == hipMemoryTypeUnregistered);
}

#endif  // HT_AMD && !defined(_WIN32)

#if HT_AMD
/**
 * Test Description
 * ------------------------
 * - Verifies that every entry of a batch is copied (or swapped) when the count is around the 65535
 * entries one SDMA batch op holds (1024 for indirect ops). Before the batch was split, 65537
 * entries copied only the first one and still returned success.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_EntryCount) {
  constexpr size_t kEntry = 64;
  constexpr size_t kStride = 2 * kEntry;  // No two entries are adjacent.
  constexpr unsigned int kIndirect = hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;
  const size_t count = GENERATE(as<size_t>{}, 1025, 65535, 65536, 65537, 70000, 131073);
  // PreferCE keeps the copies on SDMA; by default they run on the shader.
  const auto [flags, multicast] = GENERATE(table<unsigned int, bool>(
      {{hipMemcpyFlagExtPreferCE, false}, {hipMemcpyFlagExtPreferCE, true},
       {hipMemcpyFlagExtOpSwap, false}, {hipMemcpyFlagExtOpIndirectSrc, false},
       {hipMemcpyFlagExtOpIndirectDst, false},
       {hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst, false}}));
  CAPTURE(count, flags, multicast);

  if ((flags & hipMemcpyFlagExtOpSwap) &&
      getSwapExpectedReturn(LinearAllocs::hipMalloc, LinearAllocs::hipMalloc) != hipSuccess) {
    HIP_SKIP_TEST("SDMA swap is not supported on this device.");
  }
  if ((flags & kIndirect) &&
      getIndirectExpectedReturn(LinearAllocs::hipMalloc, LinearAllocs::hipMalloc) != hipSuccess) {
    HIP_SKIP_TEST("SDMA indirect copies are not supported on this device.");
  }

  // Buffers start with different non-zero entry bytes between pad bytes that no copy touches, so
  // each buffer is compared whole.
  const size_t total = count * kStride;
  const auto make_pattern = [&](size_t seed) {
    std::vector<unsigned char> pattern(total, 0xEE);
    for (size_t i = 0; i < count; ++i) {
      for (size_t b = 0; b < kEntry; ++b) {
        pattern[i * kStride + b] = static_cast<unsigned char>(1 + (i * 7 + b + seed) % 250);
      }
    }
    return pattern;
  };
  const std::vector<unsigned char> initial_src = make_pattern(0);
  const std::vector<unsigned char> initial_dst = make_pattern(100);
  std::vector<unsigned char> expected_dst = initial_src;
  for (size_t i = 0; multicast && i < count; ++i) {
    std::copy_n(initial_src.begin(), kEntry, expected_dst.begin() + i * kStride);
  }

  HIP_CHECK(hipSetDevice(0));
  LinearAllocGuard<unsigned char> src(LinearAllocs::hipMalloc, total);
  LinearAllocGuard<unsigned char> dst(LinearAllocs::hipMalloc, total);
  fillBuffer(src.ptr(), initial_src, LinearAllocs::hipMalloc);
  fillBuffer(dst.ptr(), initial_dst, LinearAllocs::hipMalloc);

  // An indirect side names a slot holding the real pointer; entry i uses slot i.
  std::vector<void*> src_ptrs(count);
  std::vector<void*> dst_ptrs(count);
  for (size_t i = 0; i < count; ++i) {
    src_ptrs[i] = src.ptr() + (multicast ? 0 : i * kStride);
    dst_ptrs[i] = dst.ptr() + i * kStride;
  }
  LinearAllocGuard<void*> src_slots(LinearAllocs::hipMalloc, count * sizeof(void*));
  LinearAllocGuard<void*> dst_slots(LinearAllocs::hipMalloc, count * sizeof(void*));
  HIP_CHECK(hipMemcpy(src_slots.ptr(), src_ptrs.data(), count * sizeof(void*),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dst_slots.ptr(), dst_ptrs.data(), count * sizeof(void*),
                      hipMemcpyHostToDevice));
  for (size_t i = 0; i < count; ++i) {
    if (flags & hipMemcpyFlagExtOpIndirectSrc) src_ptrs[i] = src_slots.ptr() + i;
    if (flags & hipMemcpyFlagExtOpIndirectDst) dst_ptrs[i] = dst_slots.ptr() + i;
  }

  StreamGuard stream_guard(Streams::created);
  std::vector<size_t> sizes(count, kEntry);
  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, flags};
  size_t attrs_idxs[1] = {0};
  HIP_CHECK(hipMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), count, &attr,
                                attrs_idxs, 1, nullptr, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  requireBufferEquals(dst.ptr(), expected_dst, LinearAllocs::hipMalloc);
  if (flags & hipMemcpyFlagExtOpSwap) {
    requireBufferEquals(src.ptr(), initial_dst, LinearAllocs::hipMalloc);
  }
}
#endif  // HT_AMD

/**
 * Test Description
 * ------------------------
 * - DuringApiCall retains pageable, registered and pinned sources after return,
 *   including large copies queued behind a host-blocked stream.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_BlockedSourceLifetime) {
  const auto allocation =
      GENERATE(LinearAllocs::malloc, LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  const size_t size = GENERATE(size_t{4096}, size_t{1024 * 1024}, size_t{4 * 1024 * 1024});
  HipTest::checkBatchSourceLifetime(allocation, LinearAllocs::hipMalloc, size, false);
}

/**
 * Test Description
 * ------------------------
 * - DuringApiCall retains registered and pinned sources for queued copies into
 *   pinned-host and managed destinations.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_HostAccessibleDestinations) {
  const auto allocation = GENERATE(LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  const auto destination = GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::hipMallocManaged);
  HipTest::checkBatchSourceLifetime(allocation, destination, 2048, false);
}

#if HT_AMD
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_MixedHostUploads) {
  // With two visible GPUs the host context starts on a different device.
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  HipTest::ScopedBatchDevice device(count > 1 ? 1 : 0);
  const auto allocation = GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::mallocAndRegister);
  HipTest::requireBatchAllocationSupport(allocation);
  constexpr size_t bytes = 4 * 1024 * 1024;
  LinearAllocGuard<uint8_t> src(allocation, bytes + 16);
  LinearAllocGuard<uint8_t> dst(LinearAllocs::hipMalloc, bytes + 16);
  StreamGuard stream(Streams::created);
  std::fill_n(src.host_ptr(), bytes + 16, 0x5A);
  void* sources[] = {src.host_ptr(), src.host_ptr() + 16};
  void* destinations[] = {dst.ptr(), dst.ptr() + 16};
  size_t sizes[] = {16, bytes};
  size_t indices[] = {0, 1};
  hipMemcpyAttributes attrs[2]{};
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  size_t failed = 0;
  HipTest::StreamCopyGate gate(stream.stream());
  const auto status = hipMemcpyBatchAsync(destinations, sources, sizes, 2, attrs, indices, 2,
                                          &failed, stream.stream());
  std::fill_n(src.host_ptr(), 16, 0xFF);
  gate.release();
  HIP_CHECK(status);
  REQUIRE_FALSE(gate.timed_out());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> result(bytes + 16);
  HIP_CHECK(hipMemcpy(result.data(), dst.ptr(), result.size(), hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(result.begin(), result.end(), [](uint8_t v) { return v == 0x5A; }));
}
#endif

/**
 * Test Description
 * ------------------------
 * - Mixed host DuringApiCall entries and stream-ordered device entries retain
 *   distinct data and preserve destination padding across a five-operation batch.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_MixedSourceOrders) {
  HipTest::checkBatchMixedSourceOrders(false);
}


/**
 * Test Description
 * ------------------------
 * - A large batch sharing one read-only source preserves its pre-return bytes
 *   across disjoint destinations without requiring unbounded snapshot storage.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_LargeSharedSource) {
  HipTest::checkBatchLargeSharedSource(false, false);
}


/**
 * Test Description
 * ------------------------
 * - Zero attributes selects Stream ordering even when the ignored pointer is
 *   non-null and its unused element contains DuringApiCall.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_ZeroAttributeCountUsesStreamOrder) {
  constexpr size_t kBytes = 2048;
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipHostMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);
  std::fill_n(source.host_ptr(), kBytes, uint8_t{0x11});
  StreamGuard stream(Streams::created);
  HIP_CHECK(hipDeviceSynchronize());
  HipTest::StreamCopyGate gate(stream.stream());
  HIP_CHECK(hipLaunchHostFunc(
      stream.stream(),
      [](void* data) { std::fill_n(static_cast<uint8_t*>(data), kBytes, uint8_t{0x5A}); },
      source.host_ptr()));
  void* src = source.host_ptr();
  void* dst = destination.ptr();
  size_t bytes = kBytes;
  hipMemcpyAttributes ignored{};
  ignored.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  size_t fail_idx = 0;
  const hipError_t result =
      hipMemcpyBatchAsync(&dst, &src, &bytes, 1, &ignored, nullptr, 0, &fail_idx, stream.stream());
  gate.release();
  HIP_CHECK(result);
  REQUIRE_FALSE(gate.timed_out());
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> actual(kBytes);
  HIP_CHECK(hipMemcpy(actual.data(), destination.ptr(), kBytes, hipMemcpyDeviceToHost));
  REQUIRE(actual == std::vector<uint8_t>(kBytes, 0x5A));
}


/**
 * Test Description
 * ------------------------
 * - Large distinct host regions remain asynchronous behind prior work.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_LargeDistinctSources) {
  HipTest::checkBatchLargeSharedSource(false, false, false);
}

/**
 * Test Description
 * ------------------------
 * - Queued batches preserve each source version until GPU completion.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_QueuedSourceVersions) {
  HipTest::checkQueuedBatchSources(false, false);
}


#if defined(__linux__) && defined(__HIP_PLATFORM_AMD__)
/**
 * Test Description
 * ------------------------
 * - Snapshot allocation failure returns an error without waiting or enqueuing copies.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_AllocationFailure) {
  HipTest::checkBatchAllocationFailure("Unit_hipMemcpyBatchAsync_DuringApiCall_AllocationFailure",
                                       false, false);
}

#endif

/**
 * Test Description
 * ------------------------
 * - Keep gate callback state alive when a scope exits before earlier work completes.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_DuringApiCall_GateScopeExit) {
  StreamGuard stream(Streams::withFlags, hipStreamNonBlocking);
  HipTest::StreamCopyGate prior(stream.stream());
  {
    HipTest::StreamCopyGate gate(stream.stream());
  }
  prior.release();
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  REQUIRE_FALSE(prior.timed_out());
}

/**
 * End doxygen group MemoryTest.
 * @}
 */
