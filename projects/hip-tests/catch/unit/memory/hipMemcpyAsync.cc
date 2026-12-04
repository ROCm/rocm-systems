/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>
#include <memcpy1d_tests_common.hh>
#include <resource_guards.hh>
#include <utils.hh>

#include <cstring>

#include "memcpyBatchAsync_common.hh"

HIP_TEST_CASE(Unit_hipMemcpyAsync_Positive_Basic) {
  using namespace std::placeholders;
  const auto stream_type = isQuickLevel()
      ? GENERATE(Streams::created)
      : GENERATE(Streams::nullstream, Streams::perThread, Streams::created);
  const StreamGuard stream_guard(stream_type);
  const hipStream_t stream = stream_guard.stream();

  MemcpyWithDirectionCommonTests<true>(std::bind(hipMemcpyAsync, _1, _2, _3, _4, stream), stream);
}

HIP_TEST_CASE(Unit_hipMemcpyAsync_Positive_Synchronization_Behavior) {
  using namespace std::placeholders;
  HIP_CHECK(hipDeviceSynchronize());

  // This behavior differs on NVIDIA and AMD, on AMD the hipMemcpy calls is synchronous with
  // respect to the host
  SECTION("Host pageable memory to device memory") {
#if HT_NVIDIA
    MemcpyHPageabletoDSyncBehavior(
        std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyHostToDevice, nullptr), false);
#endif
  }

  SECTION("Host pinned memory to device memory") {
    MemcpyHPinnedtoDSyncBehavior(
        std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyHostToDevice, nullptr), false);
  }

  SECTION("Device memory to pageable host memory") {
    MemcpyDtoHPageableSyncBehavior(
        std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyDeviceToHost, nullptr), true);
  }

  SECTION("Device memory to pinned host memory") {
    MemcpyDtoHPinnedSyncBehavior(
        std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyDeviceToHost, nullptr), false);
  }

  SECTION("Device memory to device memory") {
    MemcpyDtoDSyncBehavior(std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyDeviceToDevice, nullptr),
                           false);
  }

  SECTION("Device memory to device Memory No CU") {
    MemcpyDtoDSyncBehavior(
        std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyDeviceToDeviceNoCU, nullptr), false);
  }

  SECTION("Host memory to host memory") {
    MemcpyHtoHSyncBehavior(std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyHostToHost, nullptr),
                           true);
  }
}

HIP_TEST_CASE(Unit_hipMemcpyAsync_Negative_Parameters) {
  using namespace std::placeholders;

  SECTION("Host to device") {
    LinearAllocGuard<int> device_alloc(LinearAllocs::hipMalloc, kPageSize);
    LinearAllocGuard<int> host_alloc(LinearAllocs::hipHostMalloc, kPageSize);

    MemcpyCommonNegativeTests(std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyHostToDevice, nullptr),
                              device_alloc.ptr(), host_alloc.ptr(), kPageSize);

    SECTION("Invalid MemcpyKind") {
      HIP_CHECK_ERROR(hipMemcpyAsync(device_alloc.ptr(), host_alloc.ptr(), kPageSize,
                                     static_cast<hipMemcpyKind>(-1), nullptr),
                      hipErrorInvalidMemcpyDirection);
    }
  }

  SECTION("Device to host") {
    LinearAllocGuard<int> device_alloc(LinearAllocs::hipMalloc, kPageSize);
    LinearAllocGuard<int> host_alloc(LinearAllocs::hipHostMalloc, kPageSize);

    MemcpyCommonNegativeTests(std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyDeviceToHost, nullptr),
                              host_alloc.ptr(), device_alloc.ptr(), kPageSize);

    SECTION("Invalid MemcpyKind") {
      HIP_CHECK_ERROR(hipMemcpyAsync(host_alloc.ptr(), device_alloc.ptr(), kPageSize,
                                     static_cast<hipMemcpyKind>(-1), nullptr),
                      hipErrorInvalidMemcpyDirection);
    }
  }

  SECTION("Host to host") {
    LinearAllocGuard<int> src_alloc(LinearAllocs::hipHostMalloc, kPageSize);
    LinearAllocGuard<int> dst_alloc(LinearAllocs::hipHostMalloc, kPageSize);

    MemcpyCommonNegativeTests(std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyHostToHost, nullptr),
                              dst_alloc.ptr(), src_alloc.ptr(), kPageSize);

    SECTION("Invalid MemcpyKind") {
      HIP_CHECK_ERROR(hipMemcpyAsync(dst_alloc.ptr(), src_alloc.ptr(), kPageSize,
                                     static_cast<hipMemcpyKind>(-1), nullptr),
                      hipErrorInvalidMemcpyDirection);
    }
  }

  SECTION("Device to device") {
    LinearAllocGuard<int> src_alloc(LinearAllocs::hipMalloc, kPageSize);
    LinearAllocGuard<int> dst_alloc(LinearAllocs::hipMalloc, kPageSize);

    MemcpyCommonNegativeTests(
        std::bind(hipMemcpyAsync, _1, _2, _3, hipMemcpyDeviceToDevice, nullptr), dst_alloc.ptr(),
        src_alloc.ptr(), kPageSize);

    SECTION("Invalid MemcpyKind") {
      HIP_CHECK_ERROR(hipMemcpyAsync(src_alloc.ptr(), dst_alloc.ptr(), kPageSize,
                                     static_cast<hipMemcpyKind>(-1), nullptr),
                      hipErrorInvalidMemcpyDirection);
    }
  }
}

HIP_TEST_CASE(Unit_hipMemcpyAsync_Capture) {
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));

  LinearAllocGuard<int> src_alloc(LinearAllocs::hipMalloc, kPageSize);
  LinearAllocGuard<int> dst_alloc(LinearAllocs::hipMalloc, kPageSize);

  GENERATE_CAPTURE();
  BEGIN_CAPTURE(stream);
  HIP_CHECK(
      hipMemcpyAsync(dst_alloc.ptr(), src_alloc.ptr(), kPageSize, hipMemcpyDeviceToDevice, stream));
  END_CAPTURE(stream);

  HIP_CHECK(hipStreamDestroy(stream));
}

/*
 * Regression test for a silently lost host-to-device copy.
 *
 * A small async H2D copy from pageable memory is staged: the runtime memcpy's the source into a
 * pinned staging slot, then a blit shader reads that slot and writes the destination. Slots are
 * bump-allocated and aligned to the cache line size the agent reports through
 * HSA_AMD_AGENT_INFO_CACHELINE_SIZE.
 *
 * KFD reported that size as zero on gfx11 and CLR substituted its 64-byte fallback, while L2
 * tracks 128-byte lines. Two consecutive copies therefore landed in one line.
 *
 * All four of these were needed to reproduce; drop any one and the failure disappears:
 *   - the source is pageable host memory; a pinned source is read directly, with no staging
 *   - the copy is asynchronous
 *   - the copy is smaller than the 128-byte granule, so that two of them share a line;
 *
 * Due to the nature of the regression, the test needs to be probabilistic.
 */
HIP_TEST_CASE(Unit_hipMemcpyAsync_Regression_PageableStaging_ConsecutiveSmallCopies) {
  // Two copies have to share one 128-byte line for the stale read to be reachable; at 128 bytes
  // and above each gets a line of its own and nothing is ever lost.
  constexpr size_t kCopyBytes = 64;

  // Slots are handed out consecutively, so every second copy inherits a line its predecessor
  // already pulled into L2, and only those odd-numbered copies can be lost.
  constexpr int kCopiesPerStream = 32;

  constexpr int kIterations = 500;

  constexpr size_t kBlockBytes = kCopyBytes * kCopiesPerStream;

  LinearAllocGuard<unsigned char> pattern(LinearAllocs::malloc, kCopyBytes);
  LinearAllocGuard<unsigned char> expected(LinearAllocs::malloc, kBlockBytes);
  LinearAllocGuard<unsigned char> readback(LinearAllocs::malloc, kBlockBytes);
  for (size_t i = 0; i < kCopyBytes; ++i) {
    pattern.ptr()[i] = static_cast<unsigned char>(0xA5 + i);
  }
  for (int copy = 0; copy < kCopiesPerStream; ++copy) {
    std::memcpy(expected.ptr() + copy * kCopyBytes, pattern.ptr(), kCopyBytes);
  }

  LinearAllocGuard<unsigned char> device(LinearAllocs::hipMalloc, kBlockBytes);

  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const StreamGuard stream_guard(Streams::created);
    const hipStream_t stream = stream_guard.stream();

    for (int copy = 0; copy < kCopiesPerStream; ++copy) {
      HIP_CHECK(hipMemcpyAsync(device.ptr() + copy * kCopyBytes, pattern.ptr(), kCopyBytes,
                               hipMemcpyDefault, stream));
    }

    // Poison the landing area so a zero readback can only have come from the device.
    std::memset(readback.ptr(), 0xFF, kBlockBytes);
    HIP_CHECK(hipMemcpyAsync(readback.ptr(), device.ptr(), kBlockBytes, hipMemcpyDefault, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    if (std::memcmp(readback.ptr(), expected.ptr(), kBlockBytes) == 0) {
      continue;
    }

    for (size_t byte = 0; byte < kBlockBytes; ++byte) {
      INFO("Iteration " << iteration << ", copy " << byte / kCopyBytes << " of "
                        << kCopiesPerStream << ", byte " << byte % kCopyBytes << ", wrote 0x"
                        << std::hex << static_cast<int>(expected.ptr()[byte]) << ", read 0x"
                        << static_cast<int>(readback.ptr()[byte]));
      REQUIRE(readback.ptr()[byte] == expected.ptr()[byte]);
    }
  }
}

/**
 * With peer access disabled between all devices, a copy with hipMemcpyDefault from device 0 to
 * device 1, on a stream of device 0, device 1, or a third device.
 */
HIP_TEST_CASE(Unit_hipMemcpyAsync_P2P_NoPeerAccess_Copy) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  constexpr int kSrcDevice = 0;
  constexpr int kDstDevice = 1;
  constexpr int kThirdDevice = 2;
  const int stream_device = GENERATE_COPY(kSrcDevice, kDstDevice, kThirdDevice);
  if (stream_device >= HipTest::getDeviceCount()) {
    return;
  }
  const size_t size_in_bytes = GENERATE(as<size_t>{}, 63, kBackToBackCopySize);
  CAPTURE(stream_device, size_in_bytes);

  DisableAllPeerAccess();
  IndirectCopyBuffers buffers = makeIndirectCopyBuffers(
      1, size_in_bytes, LinearAllocs::hipMalloc, LinearAllocs::hipMalloc, kSrcDevice, kDstDevice);

  HIP_CHECK(hipSetDevice(stream_device));
  StreamGuard stream_guard(Streams::created);
  HIP_CHECK(hipMemcpyAsync(buffers.dst_ptrs[0], buffers.src_ptrs[0], size_in_bytes,
                           hipMemcpyDefault, stream_guard.stream()));
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));

  HIP_CHECK(hipSetDevice(kDstDevice));
  requireBufferEquals(buffers.dst_ptrs[0], buffers.initial_values[0], LinearAllocs::hipMalloc);
}
