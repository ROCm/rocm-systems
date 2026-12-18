/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>
#include <hip_test_process.hh>
#include <resource_guards.hh>
#include "batch_source_lifetime_common.hh"
#include "stream_copy_gate.hh"

/**
 * @addtogroup hipExtMemcpyBatchAsync hipExtMemcpyBatchAsync
 * @{
 * @ingroup MemoryTest
 * AMD batch-copy extensions: hipExtMemcpyBatchAsync and the hipMemcpyFlagExtOp* flags.
 */

namespace {

constexpr size_t kSmallCopySize = 4 * 1024;
constexpr int kPatternValue = 0x42;

// Catch2's exit code when every selected test skipped; the SKIP_RETURN_CODE ctest is given.
constexpr int kCatchAllSkipped = 4;

void RequireDeviceFilled(const void* ptr, size_t size, int expected) {
  std::vector<int> result(size / sizeof(int));
  HIP_CHECK(hipMemcpy(result.data(), ptr, size, hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(result.begin(), result.end(), [=](int v) { return v == expected; }));
}

}  // namespace

/**
 * Test Description
 * ------------------------
 * - Verify asymmetric swap: size_a > size_b, with A = srcs[i] (sizes[i]) and
 *   B = dsts[i] (sizesDst[i]). Asymmetric swap decomposes on the CLR side into:
 *   1. Swap min(size_a, size_b) bytes between A and B
 *   2. Copy remaining (size_a - size_b) bytes from A to B
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Swap_Asymmetric) {
  constexpr size_t kSizeA = 8192;  // 8 KB
  constexpr size_t kSizeB = 4096;  // 4 KB (smaller side)
  constexpr int kValA = 42;
  constexpr int kValB = 99;

  // Allocate two device buffers, both large enough for kSizeA
  void* d_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipMalloc(&d_a, kSizeA));
  HIP_CHECK(hipMalloc(&d_b, kSizeA));

  // Fill A entirely with kValA, B entirely with kValB
  std::vector<int> hostA(kSizeA / sizeof(int), kValA);
  std::vector<int> hostB(kSizeA / sizeof(int), kValB);
  HIP_CHECK(hipMemcpy(d_a, hostA.data(), kSizeA, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b, hostB.data(), kSizeA, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_b};
  void* srcs[] = {d_a};
  size_t sizes[] = {kSizeA};
  size_t sizesDst[] = {kSizeB};
  size_t attrsIdxs[] = {0};

  hipExtMemcpyAttributes attr{};
  attr.flags = hipMemcpyFlagExtOpSwap;
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst,
                                          nullptr, nullptr,
                                          1, &attr, attrsIdxs, 1,
                                          stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  // Read back both buffers
  std::vector<int> resultA(kSizeA / sizeof(int));
  std::vector<int> resultB(kSizeA / sizeof(int));
  HIP_CHECK(hipMemcpy(resultA.data(), d_a, kSizeA, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(resultB.data(), d_b, kSizeA, hipMemcpyDeviceToHost));

  size_t swapElems = kSizeB / sizeof(int);  // Elements in the swapped region
  size_t totalElems = kSizeA / sizeof(int);

  // A[0..swapElems-1] = old B values (swapped)
  for (size_t i = 0; i < swapElems; i++) {
    REQUIRE(resultA[i] == kValB);
  }
  // A[swapElems..end] = unchanged (still kValA)
  for (size_t i = swapElems; i < totalElems; i++) {
    REQUIRE(resultA[i] == kValA);
  }

  // B[0..swapElems-1] = old A values (swapped)
  for (size_t i = 0; i < swapElems; i++) {
    REQUIRE(resultB[i] == kValA);
  }
  // B[swapElems..end] = old A tail values (copied from A)
  for (size_t i = swapElems; i < totalElems; i++) {
    REQUIRE(resultB[i] == kValA);
  }

  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - Verify asymmetric swap with multiple attribute ranges.
 *   Two swap entries under separate attributes with different sizes/sizesDst;
 *   each entry is split at its own sizesDst.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Swap_Asymmetric_MultiAttr) {
  // Pair 0: attr[0], swap 8KB A with 4KB B
  // Pair 1: attr[1], swap 4KB A with 2KB B
  constexpr int kValA0 = 10, kValB0 = 20;
  constexpr int kValA1 = 30, kValB1 = 40;
  constexpr size_t kBufSize = 8192;  // all allocations are 8KB

  void *dA0, *dB0, *dA1, *dB1;
  HIP_CHECK(hipMalloc(&dA0, kBufSize));
  HIP_CHECK(hipMalloc(&dB0, kBufSize));
  HIP_CHECK(hipMalloc(&dA1, kBufSize));
  HIP_CHECK(hipMalloc(&dB1, kBufSize));

  // Fill each buffer with its value
  std::vector<int> hA0(kBufSize / sizeof(int), kValA0);
  std::vector<int> hB0(kBufSize / sizeof(int), kValB0);
  std::vector<int> hA1(kBufSize / sizeof(int), kValA1);
  std::vector<int> hB1(kBufSize / sizeof(int), kValB1);
  HIP_CHECK(hipMemcpy(dA0, hA0.data(), kBufSize, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB0, hB0.data(), kBufSize, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dA1, hA1.data(), kBufSize, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB1, hB1.data(), kBufSize, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {dB0, dB1};
  void* srcs[] = {dA0, dA1};
  size_t sizes[] = {8192, 4096};
  size_t sizesDst[] = {4096, 2048};

  hipExtMemcpyAttributes attrs[2] = {};
  attrs[0].flags = hipMemcpyFlagExtOpSwap;
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[1].flags = hipMemcpyFlagExtOpSwap;
  attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderStream;

  size_t attrsIdxs[] = {0, 1};

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst,
                                          nullptr, nullptr,
                                          2, attrs, attrsIdxs, 2,
                                          stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(dA0)); HIP_CHECK(hipFree(dB0));
    HIP_CHECK(hipFree(dA1)); HIP_CHECK(hipFree(dB1));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  // Read back all buffers
  std::vector<int> rA0(kBufSize / sizeof(int));
  std::vector<int> rB0(kBufSize / sizeof(int));
  std::vector<int> rA1(kBufSize / sizeof(int));
  std::vector<int> rB1(kBufSize / sizeof(int));
  HIP_CHECK(hipMemcpy(rA0.data(), dA0, kBufSize, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(rB0.data(), dB0, kBufSize, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(rA1.data(), dA1, kBufSize, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(rB1.data(), dB1, kBufSize, hipMemcpyDeviceToHost));

  // Pair 0: swap 4KB (1024 ints), copy 4KB tail from A0 to B0
  size_t swap0 = 4096 / sizeof(int);
  size_t total = kBufSize / sizeof(int);
  for (size_t i = 0; i < swap0; i++) {
    REQUIRE(rA0[i] == kValB0);   // swapped from B0
    REQUIRE(rB0[i] == kValA0);   // swapped from A0
  }
  for (size_t i = swap0; i < total; i++) {
    REQUIRE(rA0[i] == kValA0);   // unchanged
    REQUIRE(rB0[i] == kValA0);   // tail copied from A0
  }

  // Pair 1: swap 2KB (512 ints), copy 2KB tail from A1 to B1
  size_t swap1 = 2048 / sizeof(int);
  for (size_t i = 0; i < swap1; i++) {
    REQUIRE(rA1[i] == kValB1);   // swapped from B1
    REQUIRE(rB1[i] == kValA1);   // swapped from A1
  }
  for (size_t i = swap1; i < 4096 / sizeof(int); i++) {
    REQUIRE(rA1[i] == kValA1);   // unchanged
    REQUIRE(rB1[i] == kValA1);   // tail copied from A1
  }
  // Beyond sizes[1]: untouched
  for (size_t i = 4096 / sizeof(int); i < total; i++) {
    REQUIRE(rA1[i] == kValA1);   // unchanged
    REQUIRE(rB1[i] == kValB1);   // unchanged
  }

  HIP_CHECK(hipFree(dA0)); HIP_CHECK(hipFree(dB0));
  HIP_CHECK(hipFree(dA1)); HIP_CHECK(hipFree(dB1));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - Verify that hipExtMemcpyBatchAsync with sizesDst = nullptr performs
 *   a full symmetric swap (same as hipMemcpyBatchAsync).
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Swap_NullSizesDst) {
  constexpr size_t kSizeA = 8192;
  constexpr int kValA = 42;
  constexpr int kValB = 99;

  void* d_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipMalloc(&d_a, kSizeA));
  HIP_CHECK(hipMalloc(&d_b, kSizeA));

  std::vector<int> hostA(kSizeA / sizeof(int), kValA);
  std::vector<int> hostB(kSizeA / sizeof(int), kValB);
  HIP_CHECK(hipMemcpy(d_a, hostA.data(), kSizeA, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b, hostB.data(), kSizeA, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_a};
  void* srcs[] = {d_b};
  size_t sizes[] = {kSizeA};
  size_t attrsIdxs[] = {0};

  hipExtMemcpyAttributes attr{};
  // sizesDst = nullptr: full symmetric swap.
  attr.flags = hipMemcpyFlagExtOpSwap;
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr,
                                          nullptr, nullptr,
                                          1, &attr, attrsIdxs, 1,
                                          stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<int> resultA(kSizeA / sizeof(int));
  std::vector<int> resultB(kSizeA / sizeof(int));
  HIP_CHECK(hipMemcpy(resultA.data(), d_a, kSizeA, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(resultB.data(), d_b, kSizeA, hipMemcpyDeviceToHost));

  size_t totalElems = kSizeA / sizeof(int);

  // Full symmetric swap: ALL of A should be kValB, ALL of B should be kValA
  for (size_t i = 0; i < totalElems; i++) {
    REQUIRE(resultA[i] == kValB);
    REQUIRE(resultB[i] == kValA);
  }

  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - Verifies hipExtMemcpyBatchAsync validates hipExtMemcpyAttributes:
 *   1. Unknown flag bits in flags return hipErrorInvalidValue.
 *   2. Swap combined with an indirect flag returns hipErrorInvalidValue.
 *   3. A non-zero reserved field returns hipErrorInvalidValue.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_AttrValidation_Negative) {
  constexpr size_t kNumElements = 1024;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);

  void* d_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipMalloc(&d_a, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_b, kSizeBytes));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_a};
  void* srcs[] = {d_b};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};

  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;

  SECTION("Unknown flag bit") {
    // 0x8 is outside the valid hipMemcpyFlags bit set.
    attr.flags = 0x8;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("Swap combined with indirect") {
    attr.flags = hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectSrc;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("Non-zero reserved field") {
    attr.reserved[0] = 1;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("PreferCE combined with PreferComputeEngine") {
    attr.flags = hipMemcpyFlagExtPreferCE | hipMemcpyFlagExtPreferComputeEngine;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("PreferComputeEngine combined with swap") {
    attr.flags = hipMemcpyFlagExtPreferComputeEngine | hipMemcpyFlagExtOpSwap;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("PreferComputeEngine combined with indirect") {
    attr.flags = hipMemcpyFlagExtPreferComputeEngine | hipMemcpyFlagExtOpIndirectSrc;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("PreferLinear combined with PreferBroadcast") {
    attr.flags = hipMemcpyFlagExtPreferLinear | hipMemcpyFlagExtPreferBroadcast;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("PreferBroadcast combined with swap") {
    attr.flags = hipMemcpyFlagExtPreferBroadcast | hipMemcpyFlagExtOpSwap;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  SECTION("PreferBroadcast combined with indirect") {
    attr.flags = hipMemcpyFlagExtPreferBroadcast | hipMemcpyFlagExtOpIndirectSrc;
    hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                            1, &attr, attrsIdxs, 1, stream);
    REQUIRE(err == hipErrorInvalidValue);
  }

  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - hipMemcpyBatchAsync ignores flag bits outside its original set (unknown bits and the
 *   hipExtMemcpyBatchAsync-only hints), so the copy succeeds and the bytes are correct.
 *   The same unknown bit is rejected by hipExtMemcpyBatchAsync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_LegacyFlags_Ignored) {
  constexpr size_t kNumElements = 1024;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kVal = 37;
  const unsigned int flags = GENERATE(
      0x2u, 0x80000000u, static_cast<unsigned int>(hipMemcpyFlagExtPreferComputeEngine),
      static_cast<unsigned int>(hipMemcpyFlagExtPreferCE | hipMemcpyFlagExtPreferComputeEngine),
      static_cast<unsigned int>(hipMemcpyFlagExtPreferLinear | hipMemcpyFlagExtPreferBroadcast));

  void* d_src = nullptr;
  void* d_dst = nullptr;
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_dst, kSizeBytes));
  std::vector<int> host(kNumElements, kVal);
  HIP_CHECK(hipMemcpy(d_src, host.data(), kSizeBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_dst, 0, kSizeBytes));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_dst};
  void* srcs[] = {d_src};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};
  size_t failIdx = 0;

  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, flags};
  HIP_CHECK(hipMemcpyBatchAsync(dsts, srcs, sizes, 1, &attr, attrsIdxs, 1, &failIdx, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(failIdx == SIZE_MAX);

  std::vector<int> out(kNumElements);
  HIP_CHECK(hipMemcpy(out.data(), d_dst, kSizeBytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < kNumElements; ++i) {
    REQUIRE(out[i] == kVal);
  }

  hipExtMemcpyAttributes extAttr{};
  extAttr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  extAttr.flags = 0x2;
  HIP_CHECK_ERROR(hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr, 1,
                                         &extAttr, attrsIdxs, 1, stream),
                  hipErrorInvalidValue);

  HIP_CHECK(hipFree(d_src));
  HIP_CHECK(hipFree(d_dst));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - hipMemcpyFlagExtPreferComputeEngine routes a linear device-to-device batch onto the shader
 *   copy path (compute engine) instead of SDMA. The copied bytes must be correct.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_PreferComputeEngine_D2D) {
  constexpr size_t kNumElements = 4096;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kValA = 21;
  constexpr int kValB = 73;

  void* d_src_a = nullptr;
  void* d_src_b = nullptr;
  void* d_dst_a = nullptr;
  void* d_dst_b = nullptr;
  HIP_CHECK(hipMalloc(&d_src_a, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_src_b, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_dst_a, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_dst_b, kSizeBytes));

  std::vector<int> host_a(kNumElements, kValA);
  std::vector<int> host_b(kNumElements, kValB);
  HIP_CHECK(hipMemcpy(d_src_a, host_a.data(), kSizeBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_src_b, host_b.data(), kSizeBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_dst_a, d_dst_b};
  void* srcs[] = {d_src_a, d_src_b};
  size_t sizes[] = {kSizeBytes, kSizeBytes};
  size_t attrsIdxs[] = {0};

  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtPreferComputeEngine;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr,
                                          2, &attr, attrsIdxs, 1, stream);
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<int> out_a(kNumElements);
  std::vector<int> out_b(kNumElements);
  HIP_CHECK(hipMemcpy(out_a.data(), d_dst_a, kSizeBytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(out_b.data(), d_dst_b, kSizeBytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < kNumElements; ++i) {
    REQUIRE(out_a[i] == kValA);
    REQUIRE(out_b[i] == kValB);
  }

  HIP_CHECK(hipFree(d_src_a));
  HIP_CHECK(hipFree(d_src_b));
  HIP_CHECK(hipFree(d_dst_a));
  HIP_CHECK(hipFree(d_dst_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - hipMemcpyFlagExtPreferLinear and hipMemcpyFlagExtPreferBroadcast are accepted on a
 *   device-to-device batch where every copy shares the same source. The hints must not
 *   change the result: every destination receives the source bytes.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_PreferLinearBroadcast_D2D) {
  constexpr size_t kNumDsts = 3;
  constexpr size_t kNumElements = 4096;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kVal = 37;

  const unsigned int flag = GENERATE(static_cast<unsigned int>(hipMemcpyFlagExtPreferLinear),
                                     static_cast<unsigned int>(hipMemcpyFlagExtPreferBroadcast));

  void* d_src = nullptr;
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  std::vector<int> host(kNumElements, kVal);
  HIP_CHECK(hipMemcpy(d_src, host.data(), kSizeBytes, hipMemcpyHostToDevice));

  void* dsts[kNumDsts] = {};
  void* srcs[kNumDsts] = {};
  size_t sizes[kNumDsts] = {};
  for (size_t d = 0; d < kNumDsts; ++d) {
    HIP_CHECK(hipMalloc(&dsts[d], kSizeBytes));
    HIP_CHECK(hipMemset(dsts[d], 0, kSizeBytes));
    srcs[d] = d_src;
    sizes[d] = kSizeBytes;
  }

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = flag;

  HIP_CHECK(hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr, kNumDsts,
                                   &attr, attrsIdxs, 1, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<int> out(kNumElements);
  for (size_t d = 0; d < kNumDsts; ++d) {
    HIP_CHECK(hipMemcpy(out.data(), dsts[d], kSizeBytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kNumElements; ++i) {
      REQUIRE(out[i] == kVal);
    }
    HIP_CHECK(hipFree(dsts[d]));
  }

  HIP_CHECK(hipFree(d_src));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - Per-entry wait/signal validation: zero-initialized entries are accepted; out-of-range ops,
 *   NULL or misaligned addresses, stray fields on no-op entries and non-zero reserved fields
 *   return hipErrorInvalidValue. Waits/signals on pageable host memory, on pinned host-to-host
 *   copies, on asymmetric swaps or combined with hipMemcpyFlagExtPreferComputeEngine return
 *   hipErrorNotSupported.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitsSignals_Negative) {
  constexpr size_t kBytes = 1024;

  void* d_a = nullptr;
  void* d_b = nullptr;
  uint64_t* d_flag = nullptr;
  HIP_CHECK(hipMalloc(&d_a, kBytes));
  HIP_CHECK(hipMalloc(&d_b, kBytes));
  HIP_CHECK(hipMalloc(&d_flag, 2 * sizeof(uint64_t)));
  std::vector<char> pageable(kBytes);

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_a};
  void* srcs[] = {d_b};
  size_t sizes[] = {kBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;

  auto call = [&](hipExtMemcpyWait* w, hipExtMemcpySignal* s) {
    return hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, w, s, 1, &attr, attrsIdxs, 1, stream);
  };

  // Zero-initialized entries mean no wait / no signal.
  {
    hipExtMemcpyWait w{};
    hipExtMemcpySignal s{};
    HIP_CHECK(call(&w, &s));
    HIP_CHECK(hipStreamSynchronize(stream));
  }

  SECTION("wait compareOp out of range") {
    hipExtMemcpyWait w{};
    w.addr = d_flag;
    w.compareOp = hipExtMemcpyWaitGt + 1;
    REQUIRE(call(&w, nullptr) == hipErrorInvalidValue);
  }
  SECTION("wait NULL addr") {
    hipExtMemcpyWait w{};
    w.compareOp = hipExtMemcpyWaitEq;
    REQUIRE(call(&w, nullptr) == hipErrorInvalidValue);
  }
  SECTION("wait misaligned addr") {
    hipExtMemcpyWait w{};
    w.addr = reinterpret_cast<char*>(d_flag) + 4;
    w.compareOp = hipExtMemcpyWaitEq;
    REQUIRE(call(&w, nullptr) == hipErrorInvalidValue);
  }
  SECTION("wait none with addr") {
    hipExtMemcpyWait w{};
    w.addr = d_flag;
    REQUIRE(call(&w, nullptr) == hipErrorInvalidValue);
  }
  SECTION("wait reserved non-zero") {
    hipExtMemcpyWait w{};
    w.addr = d_flag;
    w.compareOp = hipExtMemcpyWaitEq;
    w.reserved[3] = 1;
    REQUIRE(call(&w, nullptr) == hipErrorInvalidValue);
  }
  SECTION("signal op out of range") {
    hipExtMemcpySignal s{};
    s.addr = d_flag;
    s.signalOp = hipExtMemcpySignalSub + 1;
    REQUIRE(call(nullptr, &s) == hipErrorInvalidValue);
  }
  SECTION("signal NULL addr") {
    hipExtMemcpySignal s{};
    s.signalOp = hipExtMemcpySignalWrite;
    REQUIRE(call(nullptr, &s) == hipErrorInvalidValue);
  }
  SECTION("signal misaligned addr") {
    hipExtMemcpySignal s{};
    s.addr = reinterpret_cast<char*>(d_flag) + 4;
    s.signalOp = hipExtMemcpySignalWrite;
    REQUIRE(call(nullptr, &s) == hipErrorInvalidValue);
  }
  SECTION("signal none with data") {
    hipExtMemcpySignal s{};
    s.data = 1;
    REQUIRE(call(nullptr, &s) == hipErrorInvalidValue);
  }
  SECTION("signal reserved non-zero") {
    hipExtMemcpySignal s{};
    s.addr = d_flag;
    s.signalOp = hipExtMemcpySignalWrite;
    s.reserved0 = 1;
    REQUIRE(call(nullptr, &s) == hipErrorInvalidValue);
  }
  SECTION("signal on pageable host copy") {
    hipExtMemcpySignal s{};
    s.addr = d_flag;
    s.signalOp = hipExtMemcpySignalWrite;
    dsts[0] = pageable.data();
    REQUIRE(call(nullptr, &s) == hipErrorNotSupported);
  }
  SECTION("signal with prefer compute engine") {
    hipExtMemcpySignal s{};
    s.addr = d_flag;
    s.signalOp = hipExtMemcpySignalWrite;
    attr.flags = hipMemcpyFlagExtPreferComputeEngine;
    REQUIRE(call(nullptr, &s) == hipErrorNotSupported);
  }
  SECTION("signal on pinned host-to-host copy") {
    void* h_a = nullptr;
    void* h_b = nullptr;
    HIP_CHECK(hipHostMalloc(&h_a, kBytes));
    HIP_CHECK(hipHostMalloc(&h_b, kBytes));
    hipExtMemcpySignal s{};
    s.addr = d_flag;
    s.signalOp = hipExtMemcpySignalWrite;
    dsts[0] = h_a;
    srcs[0] = h_b;
    REQUIRE(call(nullptr, &s) == hipErrorNotSupported);
    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipHostFree(h_b));
  }
  SECTION("wait on asymmetric swap") {
    hipExtMemcpyWait w{};
    w.addr = d_flag;
    w.mask = 0xffffffffull;
    w.compareOp = hipExtMemcpyWaitEq;
    size_t sizesDst[] = {kBytes / 2};
    attr.flags = hipMemcpyFlagExtOpSwap;
    REQUIRE(hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst, &w, nullptr, 1, &attr, attrsIdxs,
                                   1, stream) == hipErrorNotSupported);
  }

  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_flag));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - A per-entry signal applies its atomic (write/add/sub) to a device or pinned host word
 *   after the copy; the copy data is correct and entries without a signal leave it alone.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Signal) {
  constexpr size_t kNumElements = 1 << 16;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr uint64_t kInit = 0x100000000ull + 100;
  constexpr uint64_t kData = 7;

  const uint32_t op = GENERATE(static_cast<uint32_t>(hipExtMemcpySignalWrite),
                               static_cast<uint32_t>(hipExtMemcpySignalAdd),
                               static_cast<uint32_t>(hipExtMemcpySignalSub));
  const bool hostCounter = GENERATE(false, true);
  const uint64_t expected = (op == hipExtMemcpySignalWrite) ? kData
                            : (op == hipExtMemcpySignalAdd) ? kInit + kData
                                                            : kInit - kData;
  CAPTURE(op, hostCounter);

  uint64_t* counter = nullptr;
  if (hostCounter) {
    HIP_CHECK(hipHostMalloc(&counter, sizeof(uint64_t), hipHostMallocCoherent));
    *counter = kInit;
  } else {
    HIP_CHECK(hipMalloc(&counter, sizeof(uint64_t)));
    HIP_CHECK(hipMemcpy(counter, &kInit, sizeof(uint64_t), hipMemcpyHostToDevice));
  }

  void* d_src[2] = {};
  void* d_dst[2] = {};
  std::vector<int> host(kNumElements, 0x5a);
  for (int k = 0; k < 2; ++k) {
    HIP_CHECK(hipMalloc(&d_src[k], kSizeBytes));
    HIP_CHECK(hipMalloc(&d_dst[k], kSizeBytes));
    HIP_CHECK(hipMemcpy(d_src[k], host.data(), kSizeBytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_dst[k], 0, kSizeBytes));
  }

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  size_t sizes[] = {kSizeBytes, kSizeBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  hipExtMemcpySignal signals[2] = {};
  signals[0].addr = counter;
  signals[0].data = kData;
  signals[0].signalOp = op;

  hipError_t err = hipExtMemcpyBatchAsync(d_dst, d_src, sizes, nullptr, nullptr, signals, 2, &attr,
                                          attrsIdxs, 1, stream);
  if (err == hipErrorNotSupported) {
    for (int k = 0; k < 2; ++k) {
      HIP_CHECK(hipFree(d_src[k]));
      HIP_CHECK(hipFree(d_dst[k]));
    }
    HIP_CHECK(hostCounter ? hipHostFree(counter) : hipFree(counter));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  uint64_t value = 0;
  if (hostCounter) {
    value = __atomic_load_n(counter, __ATOMIC_ACQUIRE);
  } else {
    HIP_CHECK(hipMemcpy(&value, counter, sizeof(uint64_t), hipMemcpyDeviceToHost));
  }
  REQUIRE(value == expected);

  std::vector<int> out(kNumElements);
  for (int k = 0; k < 2; ++k) {
    HIP_CHECK(hipMemcpy(out.data(), d_dst[k], kSizeBytes, hipMemcpyDeviceToHost));
    REQUIRE(out == host);
    HIP_CHECK(hipFree(d_src[k]));
    HIP_CHECK(hipFree(d_dst[k]));
  }
  if (hostCounter) {
    HIP_CHECK(hipHostFree(counter));
  } else {
    HIP_CHECK(hipFree(counter));
  }
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - The signal is ordered after the copy: the host spins on a pinned counter (without
 *   synchronizing the stream) and, once it changes, the pinned destination is complete.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Signal_AfterCopy) {
  constexpr size_t kNumElements = 16 << 20;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);

  uint64_t* counter = nullptr;
  int* h_dst = nullptr;
  void* d_src = nullptr;
  HIP_CHECK(hipHostMalloc(&counter, sizeof(uint64_t), hipHostMallocCoherent));
  HIP_CHECK(hipHostMalloc(&h_dst, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  *counter = 0;
  std::fill_n(h_dst, kNumElements, 0);
  std::vector<int> host(kNumElements);
  for (size_t i = 0; i < kNumElements; ++i) host[i] = static_cast<int>(i);
  HIP_CHECK(hipMemcpy(d_src, host.data(), kSizeBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {h_dst};
  void* srcs[] = {d_src};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  hipExtMemcpySignal signal{};
  signal.addr = counter;
  signal.data = 1;
  signal.signalOp = hipExtMemcpySignalWrite;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, &signal, 1, &attr,
                                          attrsIdxs, 1, stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipHostFree(counter));
    HIP_CHECK(hipHostFree(h_dst));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (__atomic_load_n(counter, __ATOMIC_ACQUIRE) != 1 &&
         std::chrono::steady_clock::now() < deadline) {
  }
  REQUIRE(__atomic_load_n(counter, __ATOMIC_ACQUIRE) == 1);
  REQUIRE(std::equal(host.begin(), host.end(), h_dst));

  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipHostFree(counter));
  HIP_CHECK(hipHostFree(h_dst));
  HIP_CHECK(hipFree(d_src));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - A per-entry wait holds the copy until a pinned host word satisfies the compare: the
 *   destination and the completion signal stay untouched until the host releases the flag.
 *   Covers a low-dword and a high-dword masked compare.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Wait) {
  constexpr size_t kNumElements = 1 << 16;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);

  const bool highDword = GENERATE(false, true);
  CAPTURE(highDword);
  const uint64_t release = highDword ? (3ull << 32) : 3ull;
  const uint64_t mask = highDword ? 0xffffffff00000000ull : 0xffffffffull;

  uint64_t* flags = nullptr;  // [0] = wait flag, [1] = done counter
  int* h_dst = nullptr;
  void* d_src = nullptr;
  HIP_CHECK(hipHostMalloc(&flags, 2 * sizeof(uint64_t), hipHostMallocCoherent));
  HIP_CHECK(hipHostMalloc(&h_dst, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  flags[0] = 0;
  flags[1] = 0;
  std::fill_n(h_dst, kNumElements, 0);
  std::vector<int> host(kNumElements, 0x3c);
  HIP_CHECK(hipMemcpy(d_src, host.data(), kSizeBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {h_dst};
  void* srcs[] = {d_src};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  hipExtMemcpyWait wait{};
  wait.addr = &flags[0];
  wait.value = release;
  wait.mask = mask;
  wait.compareOp = hipExtMemcpyWaitGe;
  hipExtMemcpySignal signal{};
  signal.addr = &flags[1];
  signal.data = 1;
  signal.signalOp = hipExtMemcpySignalAdd;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, &wait, &signal, 1, &attr,
                                          attrsIdxs, 1, stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipHostFree(flags));
    HIP_CHECK(hipHostFree(h_dst));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);

  // Below the threshold: still blocked.
  __atomic_store_n(&flags[0], release - (highDword ? (1ull << 32) : 1), __ATOMIC_RELEASE);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  CHECK(hipStreamQuery(stream) == hipErrorNotReady);
  CHECK(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == 0);
  CHECK(std::all_of(h_dst, h_dst + kNumElements, [](int v) { return v == 0; }));

  __atomic_store_n(&flags[0], release, __ATOMIC_RELEASE);
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == 1);
  REQUIRE(std::equal(host.begin(), host.end(), h_dst));

  HIP_CHECK(hipHostFree(flags));
  HIP_CHECK(hipHostFree(h_dst));
  HIP_CHECK(hipFree(d_src));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - A full-width (mask 0) equal wait compares all 64 bits: a flag matching only the low or
 *   only the high dword keeps the copy blocked; the full value releases it. Skipped on devices
 *   whose polls compare one dword.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Wait_FullWidth) {
  constexpr size_t kNumElements = 1 << 16;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr uint64_t kRelease = 0x0000000500000007ull;

  uint64_t* flags = nullptr;  // [0] = wait flag, [1] = done counter
  int* h_dst = nullptr;
  void* d_src = nullptr;
  HIP_CHECK(hipHostMalloc(&flags, 2 * sizeof(uint64_t), hipHostMallocCoherent));
  HIP_CHECK(hipHostMalloc(&h_dst, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  flags[0] = 0;
  flags[1] = 0;
  std::fill_n(h_dst, kNumElements, 0);
  std::vector<int> host(kNumElements, 0x4b);
  HIP_CHECK(hipMemcpy(d_src, host.data(), kSizeBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {h_dst};
  void* srcs[] = {d_src};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  hipExtMemcpyWait wait{};
  wait.addr = &flags[0];
  wait.value = kRelease;
  wait.compareOp = hipExtMemcpyWaitEq;
  hipExtMemcpySignal signal{};
  signal.addr = &flags[1];
  signal.data = 1;
  signal.signalOp = hipExtMemcpySignalAdd;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, &wait, &signal, 1, &attr,
                                          attrsIdxs, 1, stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipHostFree(flags));
    HIP_CHECK(hipHostFree(h_dst));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaPoll64Unsupported);
  }
  HIP_CHECK(err);

  // Only one dword matches: still blocked.
  for (const uint64_t partial : {kRelease & 0xffffffffull, kRelease & ~0xffffffffull}) {
    CAPTURE(partial);
    __atomic_store_n(&flags[0], partial, __ATOMIC_RELEASE);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(hipStreamQuery(stream) == hipErrorNotReady);
    CHECK(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == 0);
    CHECK(std::all_of(h_dst, h_dst + kNumElements, [](int v) { return v == 0; }));
  }

  __atomic_store_n(&flags[0], kRelease, __ATOMIC_RELEASE);
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == 1);
  REQUIRE(std::equal(host.begin(), host.end(), h_dst));

  HIP_CHECK(hipHostFree(flags));
  HIP_CHECK(hipHostFree(h_dst));
  HIP_CHECK(hipFree(d_src));
  HIP_CHECK(hipStreamDestroy(stream));
}

// Sleeps for `ticks` wall-clock ticks, records whether the copy already ran, then releases it.
__global__ void waitSignalProducer(uint64_t* waitFlag, const uint64_t* signalWord, const int* dst,
                                   uint64_t ticks, int* early) {
  const uint64_t start = wall_clock64();
  while (wall_clock64() - start < ticks) __builtin_amdgcn_s_sleep(100);
  *early = __hip_atomic_load(signalWord, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0 ||
           dst[0] != 0;
  __hip_atomic_store(waitFlag, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Spins on the copy's signal word (bounded by timeoutTicks), then checks the copied data.
__global__ void waitSignalConsumer(const uint64_t* signalWord, const int* dst, int expected,
                                   size_t n, uint64_t timeoutTicks, int* mismatches,
                                   int* timedOut) {
  const uint64_t start = wall_clock64();
  while (__hip_atomic_load(signalWord, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 1) {
    if (wall_clock64() - start > timeoutTicks) {
      if (threadIdx.x == 0) *timedOut = 1;
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
    if (dst[i] != expected) atomicAdd(mismatches, 1);
  }
}

/**
 * Test Description
 * ------------------------
 * - Kernel producer/consumer around a copy on three streams: the copy waits on a device word
 *   that a kernel stores after a delay, and a second kernel spins on the copy's signal before
 *   reading the destination. The copy must not run before the producer releases it.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitSignal_Kernel) {
  constexpr size_t kNumElements = 1 << 20;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kVal = 0x2d;
  constexpr uint64_t kDelayMs = 50;
  constexpr uint64_t kTimeoutMs = 10000;

  const bool fineGrained = GENERATE(true, false);
  CAPTURE(fineGrained);
  const unsigned int mallocFlags =
      fineGrained ? hipDeviceMallocFinegrained : hipDeviceMallocDefault;

  int clockRateKHz = 0;
  HIP_CHECK(hipDeviceGetAttribute(&clockRateKHz, hipDeviceAttributeWallClockRate, 0));

  uint64_t* flags = nullptr;  // [0] = wait flag, [1] = signal word
  int* d_dst = nullptr;
  int* results = nullptr;  // [0] = early, [1] = mismatches, [2] = consumer timed out
  void* d_src = nullptr;
  HIP_CHECK(
      hipExtMallocWithFlags(reinterpret_cast<void**>(&flags), 2 * sizeof(uint64_t), mallocFlags));
  HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_dst), kSizeBytes, mallocFlags));
  HIP_CHECK(hipMalloc(&results, 3 * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  HIP_CHECK(hipMemset(flags, 0, 2 * sizeof(uint64_t)));
  HIP_CHECK(hipMemset(d_dst, 0, kSizeBytes));
  HIP_CHECK(hipMemset(results, 0, 3 * sizeof(int)));
  std::vector<int> host(kNumElements, kVal);
  HIP_CHECK(hipMemcpy(d_src, host.data(), kSizeBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipDeviceSynchronize());

  hipStream_t copyStream, producerStream, consumerStream;
  HIP_CHECK(hipStreamCreate(&copyStream));
  HIP_CHECK(hipStreamCreate(&producerStream));
  HIP_CHECK(hipStreamCreate(&consumerStream));

  void* dsts[] = {d_dst};
  void* srcs[] = {d_src};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  hipExtMemcpyWait wait{};
  wait.addr = &flags[0];
  wait.value = 1;
  wait.mask = 0xffffffffull;
  wait.compareOp = hipExtMemcpyWaitEq;
  hipExtMemcpySignal signal{};
  signal.addr = &flags[1];
  signal.data = 1;
  signal.signalOp = hipExtMemcpySignalWrite;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, &wait, &signal, 1, &attr,
                                          attrsIdxs, 1, copyStream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipFree(flags));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(results));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipStreamDestroy(copyStream));
    HIP_CHECK(hipStreamDestroy(producerStream));
    HIP_CHECK(hipStreamDestroy(consumerStream));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);
  // Clear any error left by earlier tests so the launch checks below are meaningful.
  static_cast<void>(hipGetLastError());
  // Producer before consumer: if they share a hardware queue the consumer cannot starve it.
  hipLaunchKernelGGL(waitSignalProducer, dim3(1), dim3(1), 0, producerStream, &flags[0], &flags[1],
                     d_dst, static_cast<uint64_t>(clockRateKHz) * kDelayMs, &results[0]);
  HIP_CHECK(hipGetLastError());
  hipLaunchKernelGGL(waitSignalConsumer, dim3(1), dim3(1024), 0, consumerStream, &flags[1], d_dst,
                     kVal, kNumElements, static_cast<uint64_t>(clockRateKHz) * kTimeoutMs,
                     &results[1], &results[2]);
  HIP_CHECK(hipGetLastError());

  HIP_CHECK(hipStreamSynchronize(consumerStream));
  HIP_CHECK(hipStreamSynchronize(producerStream));
  HIP_CHECK(hipStreamSynchronize(copyStream));

  int h_results[3] = {};
  HIP_CHECK(hipMemcpy(h_results, results, sizeof(h_results), hipMemcpyDeviceToHost));
  REQUIRE(h_results[2] == 0);
  REQUIRE(h_results[0] == 0);
  REQUIRE(h_results[1] == 0);
  std::vector<int> out(kNumElements);
  HIP_CHECK(hipMemcpy(out.data(), d_dst, kSizeBytes, hipMemcpyDeviceToHost));
  REQUIRE(out == host);

  HIP_CHECK(hipFree(flags));
  HIP_CHECK(hipFree(d_dst));
  HIP_CHECK(hipFree(results));
  HIP_CHECK(hipFree(d_src));
  HIP_CHECK(hipStreamDestroy(copyStream));
  HIP_CHECK(hipStreamDestroy(producerStream));
  HIP_CHECK(hipStreamDestroy(consumerStream));
}

/**
 * Test Description
 * ------------------------
 * - Wait-only, signal-only and wait+signal on a swap between pinned host and device memory
 *   (not a single linear copy, so the wait and signal are separate commands). Each submission
 *   is held until the host releases its wait, and the swapped data is visible once its signal
 *   lands. A burst of back-to-back submissions follows.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitSignal_Swap) {
  constexpr size_t kNumElements = 1 << 16;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kValA = 0x11;
  constexpr int kValB = 0x22;
  constexpr int kIters = 4;
  constexpr int kBurst = 64;

  const bool hasWait = GENERATE(true, false);
  const bool hasSignal = GENERATE(true, false);
  if (!hasWait && !hasSignal) return;
  CAPTURE(hasWait, hasSignal);

  uint64_t* flags = nullptr;  // [0] = wait flag, [1] = done counter
  int* h_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipHostMalloc(&flags, 2 * sizeof(uint64_t), hipHostMallocCoherent));
  HIP_CHECK(hipHostMalloc(&h_a, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_b, kSizeBytes));
  flags[0] = 0;
  flags[1] = 0;
  std::fill_n(h_a, kNumElements, kValA);
  std::vector<int> hostB(kNumElements, kValB);
  HIP_CHECK(hipMemcpy(d_b, hostB.data(), kSizeBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_b};
  void* srcs[] = {h_a};
  size_t sizes[] = {kSizeBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpSwap;
  hipExtMemcpyWait wait{};
  wait.addr = &flags[0];
  wait.mask = 0xffffffffull;
  wait.compareOp = hipExtMemcpyWaitGe;
  hipExtMemcpySignal signal{};
  signal.addr = &flags[1];
  signal.data = 1;
  signal.signalOp = hipExtMemcpySignalAdd;

  auto submit = [&](uint64_t release) {
    wait.value = release;
    return hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, hasWait ? &wait : nullptr,
                                  hasSignal ? &signal : nullptr, 1, &attr, attrsIdxs, 1, stream);
  };
  // After n swaps the host side holds A when n is even and B when it is odd.
  auto hostIs = [&](int v) {
    return std::all_of(h_a, h_a + kNumElements, [=](int x) { return x == v; });
  };

  for (int i = 0; i < kIters; ++i) {
    hipError_t err = submit(i + 1);
    if (i == 0 && err == hipErrorNotSupported) {
      HIP_CHECK(hipHostFree(flags));
      HIP_CHECK(hipHostFree(h_a));
      HIP_CHECK(hipFree(d_b));
      HIP_CHECK(hipStreamDestroy(stream));
      HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
    }
    HIP_CHECK(err);
    const int before = (i % 2 == 0) ? kValA : kValB;
    const int after = (i % 2 == 0) ? kValB : kValA;
    if (hasWait) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      CHECK(hipStreamQuery(stream) == hipErrorNotReady);
      CHECK(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == 0);
      CHECK(hostIs(before));
      __atomic_store_n(&flags[0], i + 1, __ATOMIC_RELEASE);
    }
    if (hasSignal) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) != 1 &&
             std::chrono::steady_clock::now() < deadline) {
      }
      REQUIRE(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == 1);
      REQUIRE(hostIs(after));
      __atomic_store_n(&flags[1], 0, __ATOMIC_RELEASE);
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    REQUIRE(hostIs(after));
    RequireDeviceFilled(d_b, kSizeBytes, before);
  }

  // Back-to-back submissions; the waits are already satisfied.
  for (int i = 0; i < kBurst; ++i) HIP_CHECK(submit(kIters));
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(__atomic_load_n(&flags[1], __ATOMIC_ACQUIRE) == (hasSignal ? kBurst : 0));
  const bool even = (kIters + kBurst) % 2 == 0;
  REQUIRE(hostIs(even ? kValA : kValB));
  RequireDeviceFilled(d_b, kSizeBytes, even ? kValB : kValA);

  HIP_CHECK(hipHostFree(flags));
  HIP_CHECK(hipHostFree(h_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

__global__ void countMismatches(const int* data, size_t n, int expected, int* mismatches) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    if (data[i] != expected) atomicAdd(mismatches, 1);
  }
}

__global__ void releaseFlags(uint64_t* f0, uint64_t* f1, uint64_t* f2, uint64_t* f3,
                             uint64_t value) {
  for (uint64_t* f : {f0, f1, f2, f3}) {
    __hip_atomic_store(f, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

/**
 * Test Description
 * ------------------------
 * - Two-GPU ping-pong synchronised only by copy waits/signals: each round, each GPU copies its
 *   source into the peer's receive buffer (waiting until the peer has consumed the previous
 *   round, then signalling "ready"), and copies its own receive buffer out (waiting on "ready",
 *   then signalling "consumed"). A kernel checks every received round. The flags live either
 *   on the polling GPU (signals cross xGMI) or on the signalling GPU (polls cross xGMI); the
 *   copies are either separate batches or one two-entry batch.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitSignal_Peer) {
  constexpr int kIters = 8;
  constexpr uint64_t kRescue = 0xffffffffull;

  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  int canAccess01 = 0, canAccess10 = 0;
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess01, 0, 1));
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess10, 1, 0));
  if (!canAccess01 || !canAccess10) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
  }

  const size_t sizeBytes = GENERATE(kSmallCopySize, size_t{16} << 20);
  const bool fineGrained = GENERATE(true, false);
  const bool flagsOnPoller = GENERATE(true, false);
  const bool oneBatch = GENERATE(false, true);
  CAPTURE(sizeBytes, fineGrained, flagsOnPoller, oneBatch);
  const size_t numElements = sizeBytes / sizeof(int);
  const unsigned int mallocFlags =
      fineGrained ? hipDeviceMallocFinegrained : hipDeviceMallocDefault;
  auto pattern = [](int dev, int round) { return ((dev + 1) << 16) | round; };

  for (int dev = 0; dev < 2; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    const hipError_t err = hipDeviceEnablePeerAccess(1 - dev, 0);
    if (err != hipErrorPeerAccessAlreadyEnabled) HIP_CHECK(err);
  }

  struct Side {
    hipStream_t stream;
    int* src;
    int* recv;
    int* out;
    int* mismatches;
    uint64_t* ready;     // recv holds the current round; signalled by the peer, polled here
    uint64_t* consumed;  // recv has been copied out; signalled here, polled by the peer
  };
  Side side[2] = {};
  for (int dev = 0; dev < 2; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    Side& s = side[dev];
    HIP_CHECK(hipStreamCreateWithFlags(&s.stream, hipStreamNonBlocking));
    HIP_CHECK(hipMalloc(&s.src, sizeBytes));
    HIP_CHECK(hipMalloc(&s.recv, sizeBytes));
    HIP_CHECK(hipMalloc(&s.out, sizeBytes));
    HIP_CHECK(hipMalloc(&s.mismatches, sizeof(int)));
    HIP_CHECK(hipMemset(s.mismatches, 0, sizeof(int)));
  }
  for (int dev = 0; dev < 2; ++dev) {
    Side& s = side[dev];
    HIP_CHECK(hipSetDevice(flagsOnPoller ? dev : 1 - dev));
    HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&s.ready), sizeof(uint64_t),
                                    mallocFlags));
    HIP_CHECK(hipMemset(s.ready, 0, sizeof(uint64_t)));
    HIP_CHECK(hipSetDevice(flagsOnPoller ? 1 - dev : dev));
    HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&s.consumed), sizeof(uint64_t),
                                    mallocFlags));
    HIP_CHECK(hipMemset(s.consumed, 0, sizeof(uint64_t)));
  }
  for (int dev = 0; dev < 2; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipDeviceSynchronize());
  }

  auto cleanup = [&]() {
    for (int dev = 0; dev < 2; ++dev) {
      HIP_CHECK(hipSetDevice(dev));
      Side& s = side[dev];
      HIP_CHECK(hipStreamDestroy(s.stream));
      HIP_CHECK(hipFree(s.src));
      HIP_CHECK(hipFree(s.recv));
      HIP_CHECK(hipFree(s.out));
      HIP_CHECK(hipFree(s.mismatches));
      HIP_CHECK(hipFree(s.ready));
      HIP_CHECK(hipFree(s.consumed));
    }
    for (int dev = 0; dev < 2; ++dev) {
      HIP_CHECK(hipSetDevice(dev));
      HIP_CHECK(hipDeviceDisablePeerAccess(1 - dev));
    }
    HIP_CHECK(hipSetDevice(0));
  };
  auto drained = [&]() {
    return hipStreamQuery(side[0].stream) == hipSuccess &&
           hipStreamQuery(side[1].stream) == hipSuccess;
  };
  // Keeps releasing every pending wait (later signals lower the flags again) until both drain.
  auto releaseAndDrain = [&]() {
    HIP_CHECK(hipSetDevice(0));
    hipStream_t rescue;
    HIP_CHECK(hipStreamCreateWithFlags(&rescue, hipStreamNonBlocking));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!drained() && std::chrono::steady_clock::now() < deadline) {
      hipLaunchKernelGGL(releaseFlags, dim3(1), dim3(1), 0, rescue, side[0].ready,
                         side[0].consumed, side[1].ready, side[1].consumed, kRescue);
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipStreamSynchronize(rescue));
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    HIP_CHECK(hipStreamDestroy(rescue));
    REQUIRE(drained());
  };

  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  size_t attrsIdxs[] = {0};
  size_t sizes[] = {sizeBytes, sizeBytes};

  for (int i = 1; i <= kIters; ++i) {
    for (int dev = 0; dev < 2; ++dev) {
      HIP_CHECK(hipSetDevice(dev));
      HIP_CHECK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(side[dev].src),
                                  pattern(dev, i), numElements, side[dev].stream));
    }
    for (int dev = 0; dev < 2; ++dev) {
      Side& s = side[dev];
      Side& peer = side[1 - dev];
      HIP_CHECK(hipSetDevice(dev));
      // [0] = send into the peer, [1] = copy out of our receive buffer.
      void* dsts[] = {peer.recv, s.out};
      void* srcs[] = {s.src, s.recv};
      hipExtMemcpyWait waits[2] = {};
      waits[0].addr = peer.consumed;
      waits[0].value = i - 1;
      waits[1].addr = s.ready;
      waits[1].value = i;
      hipExtMemcpySignal signals[2] = {};
      signals[0].addr = peer.ready;
      signals[1].addr = s.consumed;
      for (int e = 0; e < 2; ++e) {
        waits[e].mask = 0xffffffffull;
        waits[e].compareOp = hipExtMemcpyWaitGe;
        signals[e].data = i;
        signals[e].signalOp = hipExtMemcpySignalWrite;
      }
      hipError_t err = hipSuccess;
      if (oneBatch) {
        err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, waits, signals, 2, &attr,
                                     attrsIdxs, 1, s.stream);
      } else {
        err = hipExtMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], nullptr, &waits[0],
                                     &signals[0], 1, &attr, attrsIdxs, 1, s.stream);
        if (err == hipSuccess) {
          err = hipExtMemcpyBatchAsync(&dsts[1], &srcs[1], &sizes[1], nullptr, &waits[1],
                                       &signals[1], 1, &attr, attrsIdxs, 1, s.stream);
        }
      }
      if (i == 1 && err == hipErrorNotSupported) {
        (void)hipGetLastError();  // Clear it for the checks in releaseAndDrain
        releaseAndDrain();
        cleanup();
        HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
      }
      HIP_CHECK(err);
    }
    for (int dev = 0; dev < 2; ++dev) {
      HIP_CHECK(hipSetDevice(dev));
      hipLaunchKernelGGL(countMismatches, dim3(64), dim3(256), 0, side[dev].stream, side[dev].out,
                         numElements, pattern(1 - dev, i), side[dev].mismatches);
      HIP_CHECK(hipGetLastError());
    }
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  bool done = drained();
  while (!done && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    done = drained();
  }
  if (!done) releaseAndDrain();
  CHECK(done);

  for (int dev = 0; dev < 2; ++dev) {
    CAPTURE(dev);
    HIP_CHECK(hipSetDevice(dev));
    int mismatches = -1;
    uint64_t ready = 0, consumed = 0;
    HIP_CHECK(hipMemcpy(&mismatches, side[dev].mismatches, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&ready, side[dev].ready, sizeof(uint64_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&consumed, side[dev].consumed, sizeof(uint64_t), hipMemcpyDeviceToHost));
    CHECK(mismatches == 0);
    CHECK(ready == kIters);
    CHECK(consumed == kIters);
    std::vector<int> out(numElements);
    HIP_CHECK(hipMemcpy(out.data(), side[dev].out, sizeBytes, hipMemcpyDeviceToHost));
    const int expected = pattern(1 - dev, kIters);
    CHECK(std::all_of(out.begin(), out.end(), [=](int v) { return v == expected; }));
  }

  cleanup();
}

/**
 * Test Description
 * ------------------------
 * - A peer copy with a wait and a signal runs when the topology recommends no SDMA engine for
 *   the peer, as on a partitioned MI300/MI350 or on gfx90a. The engine fallen back to must
 *   still be a P2P engine; a host-facing one is rejected on the executing device, which drops
 *   the whole batch after hipExtMemcpyBatchAsync has returned hipSuccess. The child empties
 *   the recommendation on any machine with HSA_ENABLE_SDMA_RECOMMENDED_ENG=0.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitSignal_Peer_NoRecommendedEngine) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  int canAccess01 = 0, canAccess10 = 0;
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess01, 0, 1));
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess10, 1, 0));
  if (!canAccess01 || !canAccess10) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
  }

  hip::SpawnProc proc(getSelfExePath());
  proc.setEnv("HSA_ENABLE_SDMA_RECOMMENDED_ENG", "0");
  const int status =
      proc.run("Unit_hipExtMemcpyBatchAsync_WaitSignal_Peer_NoRecommendedEngine_Child");
  if (status == kCatchAllSkipped) {
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  REQUIRE(status == 0);
}

/**
 * Child of Unit_hipExtMemcpyBatchAsync_WaitSignal_Peer_NoRecommendedEngine, not meant to run on
 * its own: it needs HSA_ENABLE_SDMA_RECOMMENDED_ENG=0 from the parent.
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitSignal_Peer_NoRecommendedEngine_Child) {
  const char* recEng = std::getenv("HSA_ENABLE_SDMA_RECOMMENDED_ENG");
  if (recEng == nullptr || std::string(recEng) != "0") {
    HIP_SKIP_TEST("Only run by Unit_hipExtMemcpyBatchAsync_WaitSignal_Peer_NoRecommendedEngine.");
  }
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  int canAccess01 = 0, canAccess10 = 0;
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess01, 0, 1));
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess10, 1, 0));
  if (!canAccess01 || !canAccess10) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
  }

  const size_t numElements = kSmallCopySize / sizeof(int);
  for (int dev = 0; dev < 2; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    const hipError_t err = hipDeviceEnablePeerAccess(1 - dev, 0);
    if (err != hipErrorPeerAccessAlreadyEnabled) HIP_CHECK(err);
  }

  HIP_CHECK(hipSetDevice(1));
  int* peerDst = nullptr;
  HIP_CHECK(hipMalloc(&peerDst, kSmallCopySize));
  HIP_CHECK(hipMemset(peerDst, 0, kSmallCopySize));

  HIP_CHECK(hipSetDevice(0));
  int* src = nullptr;
  uint64_t* gate = nullptr;
  uint64_t* signalled = nullptr;
  HIP_CHECK(hipMalloc(&src, kSmallCopySize));
  HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&gate), sizeof(uint64_t),
                                  hipDeviceMallocFinegrained));
  HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&signalled), sizeof(uint64_t),
                                  hipDeviceMallocFinegrained));
  HIP_CHECK(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(src), kPatternValue, numElements));
  HIP_CHECK(hipMemset(gate, 0, sizeof(uint64_t)));
  HIP_CHECK(hipMemset(signalled, 0, sizeof(uint64_t)));
  HIP_CHECK(hipDeviceSynchronize());

  hipStream_t stream, gateStream;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&gateStream, hipStreamNonBlocking));

  auto cleanup = [&]() {
    HIP_CHECK(hipStreamDestroy(gateStream));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(signalled));
    HIP_CHECK(hipFree(gate));
    HIP_CHECK(hipFree(src));
    HIP_CHECK(hipFree(peerDst));
    for (int dev = 0; dev < 2; ++dev) {
      HIP_CHECK(hipSetDevice(dev));
      HIP_CHECK(hipDeviceDisablePeerAccess(1 - dev));
    }
    HIP_CHECK(hipSetDevice(0));
  };

  hipExtMemcpyWait wait{};
  wait.addr = gate;
  wait.value = 1;
  wait.mask = 0xffffffffull;
  wait.compareOp = hipExtMemcpyWaitGe;
  hipExtMemcpySignal signal{};
  signal.addr = signalled;
  signal.data = 1;
  signal.signalOp = hipExtMemcpySignalWrite;
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  size_t attrsIdxs[] = {0};
  size_t sizes[] = {kSmallCopySize};
  void* dsts[] = {peerDst};
  void* srcs[] = {src};

  const hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, &wait, &signal, 1,
                                                &attr, attrsIdxs, 1, stream);
  if (err == hipErrorNotSupported) {
    (void)hipGetLastError();
    cleanup();
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);

  // Nothing opens the gate yet, so a copy that armed its wait cannot have run.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(hipStreamQuery(stream) == hipErrorNotReady);
  (void)hipGetLastError();

  hipLaunchKernelGGL(releaseFlags, dim3(1), dim3(1), 0, gateStream, gate, gate, gate, gate,
                     uint64_t{1});
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(gateStream));

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  bool done = hipStreamQuery(stream) == hipSuccess;
  while (!done && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    done = hipStreamQuery(stream) == hipSuccess;
  }
  (void)hipGetLastError();
  REQUIRE(done);

  uint64_t signalledValue = 0;
  HIP_CHECK(hipMemcpy(&signalledValue, signalled, sizeof(uint64_t), hipMemcpyDeviceToHost));
  CHECK(signalledValue == 1);
  RequireDeviceFilled(peerDst, kSmallCopySize, kPatternValue);

  cleanup();
}

/**
 * Test Description
 * ------------------------
 * - One batch where a swap with a device source waits on a flag that a lower-index
 *   host-to-device entry (copy or swap) signals. The batch completes without a host release.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_WaitSignal_MixedDirection) {
  constexpr size_t kNumElements = 1 << 16;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kValA = 0x11;
  constexpr int kValB = 0x22;
  constexpr int kValC = 0x33;

  const bool producerIsSwap = GENERATE(false, true);
  CAPTURE(producerIsSwap);

  uint64_t* flag = nullptr;
  int* h_a = nullptr;
  int* h_c = nullptr;
  void* d_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipHostMalloc(&flag, sizeof(uint64_t), hipHostMallocCoherent));
  HIP_CHECK(hipHostMalloc(&h_a, kSizeBytes));
  HIP_CHECK(hipHostMalloc(&h_c, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_a, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_b, kSizeBytes));
  *flag = 0;
  std::fill_n(h_a, kNumElements, kValA);
  std::fill_n(h_c, kNumElements, kValC);
  std::vector<int> hostB(kNumElements, kValB);
  HIP_CHECK(hipMemcpy(d_a, hostB.data(), kSizeBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b, hostB.data(), kSizeBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  // Entry 0: host to device, signals. Entry 1: swap with the device as source, waits.
  void* srcs[] = {h_a, d_b};
  void* dsts[] = {d_a, h_c};
  size_t sizes[] = {kSizeBytes, kSizeBytes};
  size_t attrsIdxs[] = {0, 1};
  hipExtMemcpyAttributes attrs[2] = {};
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[0].flags = producerIsSwap ? hipMemcpyFlagExtOpSwap : hipMemcpyFlagExtPreferCE;
  attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[1].flags = hipMemcpyFlagExtOpSwap;
  hipExtMemcpyWait waits[2] = {};
  waits[1].addr = flag;
  waits[1].value = 1;
  waits[1].mask = 0xffffffffull;
  waits[1].compareOp = hipExtMemcpyWaitEq;
  hipExtMemcpySignal signals[2] = {};
  signals[0].addr = flag;
  signals[0].data = 1;
  signals[0].signalOp = hipExtMemcpySignalWrite;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, waits, signals, 2, attrs,
                                          attrsIdxs, 2, stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipHostFree(flag));
    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipHostFree(h_c));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  bool completed = false;
  while (!completed && std::chrono::steady_clock::now() < deadline) {
    completed = hipStreamQuery(stream) == hipSuccess;
  }
  // Release a stuck wait so the stream can drain before the failure is reported.
  if (!completed) __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(completed);

  RequireDeviceFilled(d_a, kSizeBytes, kValA);
  RequireDeviceFilled(d_b, kSizeBytes, kValC);
  REQUIRE(std::all_of(h_c, h_c + kNumElements, [](int x) { return x == kValB; }));
  if (producerIsSwap) {
    REQUIRE(std::all_of(h_a, h_a + kNumElements, [](int x) { return x == kValB; }));
  }

  HIP_CHECK(hipHostFree(flag));
  HIP_CHECK(hipHostFree(h_a));
  HIP_CHECK(hipHostFree(h_c));
  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - One batch where a copy waits on a device flag that a lower-index plain copy from pageable
 *   host memory sets, with and without another waiting copy ahead of that producer. The batch
 *   completes without a host release.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Wait_PageableProducer) {
  constexpr size_t kNumElements = 1 << 14;
  constexpr size_t kSizeBytes = kNumElements * sizeof(int);
  constexpr int kVal = 0x5a;

  const bool leadingWait = GENERATE(false, true);
  CAPTURE(leadingWait);

  uint64_t* d_flags = nullptr;  // [0] set before the batch, [1] set by the pageable producer
  void* d_src = nullptr;
  void* d_dst = nullptr;
  void* d_dst_lead = nullptr;
  HIP_CHECK(hipMalloc(&d_flags, 2 * sizeof(uint64_t)));
  HIP_CHECK(hipMalloc(&d_src, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_dst, kSizeBytes));
  HIP_CHECK(hipMalloc(&d_dst_lead, kSizeBytes));
  const uint64_t initialFlags[2] = {1, 0};
  HIP_CHECK(hipMemcpy(d_flags, initialFlags, sizeof(initialFlags), hipMemcpyHostToDevice));
  std::vector<int> values(kNumElements, kVal);
  HIP_CHECK(hipMemcpy(d_src, values.data(), kSizeBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_dst, 0, kSizeBytes));
  HIP_CHECK(hipMemset(d_dst_lead, 0, kSizeBytes));
  std::vector<uint64_t> pageableOne(1, 1);

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  // [lead: copy waiting on flags[0]], producer: pageable host -> flags[1], copy waiting on flags[1]
  std::vector<void*> srcs, dsts;
  std::vector<size_t> sizes;
  std::vector<hipExtMemcpyWait> waits;
  std::vector<hipExtMemcpyAttributes> attrs;
  auto addEntry = [&](void* src, void* dst, size_t size, uint64_t* waitFlag) {
    srcs.push_back(src);
    dsts.push_back(dst);
    sizes.push_back(size);
    hipExtMemcpyWait wait{};
    hipExtMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    if (waitFlag != nullptr) {
      wait.addr = waitFlag;
      wait.value = 1;
      wait.mask = 0xffffffffull;
      wait.compareOp = hipExtMemcpyWaitEq;
      attr.flags = hipMemcpyFlagExtPreferCE;
    }
    waits.push_back(wait);
    attrs.push_back(attr);
  };
  if (leadingWait) addEntry(d_src, d_dst_lead, kSizeBytes, &d_flags[0]);
  addEntry(pageableOne.data(), &d_flags[1], sizeof(uint64_t), nullptr);
  addEntry(d_src, d_dst, kSizeBytes, &d_flags[1]);
  std::vector<size_t> attrsIdxs(srcs.size());
  std::iota(attrsIdxs.begin(), attrsIdxs.end(), 0);

  auto cleanup = [&]() {
    HIP_CHECK(hipFree(d_flags));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_dst_lead));
    HIP_CHECK(hipStreamDestroy(stream));
  };
  hipError_t err =
      hipExtMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), nullptr, waits.data(), nullptr,
                             srcs.size(), attrs.data(), attrsIdxs.data(), attrs.size(), stream);
  if (err == hipErrorNotSupported) {
    cleanup();
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  bool completed = false;
  while (!completed && std::chrono::steady_clock::now() < deadline) {
    completed = hipStreamQuery(stream) == hipSuccess;
  }
  if (!completed) {
    // Release a stuck wait from another stream so this one can drain before the failure.
    hipStream_t rescue;
    HIP_CHECK(hipStreamCreateWithFlags(&rescue, hipStreamNonBlocking));
    HIP_CHECK(hipMemcpyAsync(&d_flags[1], pageableOne.data(), sizeof(uint64_t),
                             hipMemcpyHostToDevice, rescue));
    HIP_CHECK(hipStreamSynchronize(rescue));
    HIP_CHECK(hipStreamDestroy(rescue));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  CHECK(completed);
  RequireDeviceFilled(d_dst, kSizeBytes, kVal);
  if (leadingWait) RequireDeviceFilled(d_dst_lead, kSizeBytes, kVal);

  cleanup();
}

/**
 * Test Description
 * ------------------------
 * - One batch where a lower-index shader copy sets the flag that more copies than the signal
 *   ring holds wait on. The batch completes without a host release.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Wait_ShaderProducer) {
  constexpr size_t kCopyBytes = 16 * sizeof(int);
  constexpr int kVal = 0x5a;

  // Past the ring's 16 x ROC_SIGNAL_POOL_SIZE signals.
  const char* poolEnv = std::getenv("ROC_SIGNAL_POOL_SIZE");
  const size_t pool =
      poolEnv != nullptr ? std::clamp<size_t>(std::strtoul(poolEnv, nullptr, 10), 1, 1024) : 64;
  const size_t kCopies = 16 * pool + 6;

  uint64_t* d_flags = nullptr;  // [0] wait flag, [1] constant 1
  unsigned char* d_src = nullptr;
  unsigned char* d_dst = nullptr;
  HIP_CHECK(hipMalloc(&d_flags, 2 * sizeof(uint64_t)));
  HIP_CHECK(hipMalloc(&d_src, kCopies * kCopyBytes));
  HIP_CHECK(hipMalloc(&d_dst, kCopies * kCopyBytes));
  const uint64_t initialFlags[2] = {0, 1};
  HIP_CHECK(hipMemcpy(d_flags, initialFlags, sizeof(initialFlags), hipMemcpyHostToDevice));
  const std::vector<int> values(kCopies * kCopyBytes / sizeof(int), kVal);
  HIP_CHECK(hipMemcpy(d_src, values.data(), kCopies * kCopyBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_dst, 0, kCopies * kCopyBytes));
  HIP_CHECK(hipDeviceSynchronize());

  // Producer: a copy with no engine preference (shader path) sets flags[0] from flags[1].
  std::vector<void*> srcs{&d_flags[1]};
  std::vector<void*> dsts{&d_flags[0]};
  std::vector<size_t> sizes{sizeof(uint64_t)};
  std::vector<hipExtMemcpyWait> waits(1);
  std::vector<hipExtMemcpyAttributes> attrs(1);
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  for (size_t i = 0; i < kCopies; ++i) {
    srcs.push_back(d_src + i * kCopyBytes);
    dsts.push_back(d_dst + i * kCopyBytes);
    sizes.push_back(kCopyBytes);
    hipExtMemcpyWait wait{};
    wait.addr = &d_flags[0];
    wait.value = 1;
    wait.mask = 0xffffffffull;
    wait.compareOp = hipExtMemcpyWaitEq;
    waits.push_back(wait);
    hipExtMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    attr.flags = hipMemcpyFlagExtPreferCE;
    attrs.push_back(attr);
  }
  std::vector<size_t> attrsIdxs(srcs.size());
  std::iota(attrsIdxs.begin(), attrsIdxs.end(), 0);

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  auto cleanup = [&]() {
    HIP_CHECK(hipFree(d_flags));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipStreamDestroy(stream));
  };

  // A stuck batch blocks inside the call, so the release comes from another thread.
  std::atomic<bool> completed{false};
  std::atomic<bool> released{false};
  std::thread rescuer([&]() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!completed && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!completed) {
      released = true;
      hipStream_t rescue;
      uint64_t* h_one = nullptr;
      HIP_CHECK_THREAD(hipHostMalloc(&h_one, sizeof(uint64_t)));
      *h_one = 1;
      HIP_CHECK_THREAD(hipStreamCreateWithFlags(&rescue, hipStreamNonBlocking));
      HIP_CHECK_THREAD(
          hipMemcpyAsync(&d_flags[0], h_one, sizeof(uint64_t), hipMemcpyHostToDevice, rescue));
      HIP_CHECK_THREAD(hipStreamSynchronize(rescue));
      HIP_CHECK_THREAD(hipStreamDestroy(rescue));
      HIP_CHECK_THREAD(hipHostFree(h_one));
    }
  });

  const hipError_t err =
      hipExtMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), nullptr, waits.data(), nullptr,
                             srcs.size(), attrs.data(), attrsIdxs.data(), attrs.size(), stream);
  if (err == hipSuccess) {
    while (!released) {
      if (hipStreamQuery(stream) == hipSuccess) {
        completed = true;
        break;
      }
    }
  } else {
    completed = true;
  }
  rescuer.join();
  HIP_CHECK_THREAD_FINALIZE();
  if (err == hipErrorNotSupported) {
    cleanup();
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));
  CHECK(completed);
  RequireDeviceFilled(d_dst, kCopies * kCopyBytes, kVal);

  cleanup();
}

/**
 * Test Description
 * ------------------------
 * - One batch where a copy executing on device 1 sets the flag that more copies on device 0
 *   than the signal ring holds wait on. The batch completes without a host release.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_Wait_OtherDeviceProducer) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  constexpr size_t kCopyBytes = 16 * sizeof(int);
  constexpr int kVal = 0x3c;

  // Past the ring's 16 x ROC_SIGNAL_POOL_SIZE signals.
  const char* poolEnv = std::getenv("ROC_SIGNAL_POOL_SIZE");
  const size_t pool =
      poolEnv != nullptr ? std::clamp<size_t>(std::strtoul(poolEnv, nullptr, 10), 1, 1024) : 64;
  const size_t kCopies = 16 * pool + 6;

  // Flag in pinned host memory so neither device needs peer access.
  uint64_t* flag = nullptr;
  HIP_CHECK(hipHostMalloc(&flag, sizeof(uint64_t)));
  *flag = 0;
  uint64_t* d1_one = nullptr;
  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipMalloc(&d1_one, sizeof(uint64_t)));
  const uint64_t one = 1;
  HIP_CHECK(hipMemcpy(d1_one, &one, sizeof(one), hipMemcpyHostToDevice));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipSetDevice(0));
  unsigned char* d_src = nullptr;
  unsigned char* d_dst = nullptr;
  HIP_CHECK(hipMalloc(&d_src, kCopies * kCopyBytes));
  HIP_CHECK(hipMalloc(&d_dst, kCopies * kCopyBytes));
  const std::vector<int> values(kCopies * kCopyBytes / sizeof(int), kVal);
  HIP_CHECK(hipMemcpy(d_src, values.data(), kCopies * kCopyBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_dst, 0, kCopies * kCopyBytes));
  HIP_CHECK(hipDeviceSynchronize());

  // Producer: device 1 to host, so it executes on device 1.
  std::vector<void*> srcs{d1_one};
  std::vector<void*> dsts{flag};
  std::vector<size_t> sizes{sizeof(uint64_t)};
  std::vector<hipExtMemcpyWait> waits(1);
  std::vector<hipExtMemcpyAttributes> attrs(1);
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  for (size_t i = 0; i < kCopies; ++i) {
    srcs.push_back(d_src + i * kCopyBytes);
    dsts.push_back(d_dst + i * kCopyBytes);
    sizes.push_back(kCopyBytes);
    hipExtMemcpyWait wait{};
    wait.addr = flag;
    wait.value = 1;
    wait.mask = 0xffffffffull;
    wait.compareOp = hipExtMemcpyWaitEq;
    waits.push_back(wait);
    hipExtMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    attr.flags = hipMemcpyFlagExtPreferCE;
    attrs.push_back(attr);
  }
  std::vector<size_t> attrsIdxs(srcs.size());
  std::iota(attrsIdxs.begin(), attrsIdxs.end(), 0);

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  auto cleanup = [&]() {
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipSetDevice(1));
    HIP_CHECK(hipFree(d1_one));
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipHostFree(flag));
  };

  // A stuck batch blocks inside the call, so the release comes from another thread.
  std::atomic<bool> completed{false};
  std::atomic<bool> released{false};
  std::thread rescuer([&]() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!completed && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!completed) {
      released = true;
      __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
    }
  });

  const hipError_t err =
      hipExtMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), nullptr, waits.data(), nullptr,
                             srcs.size(), attrs.data(), attrsIdxs.data(), attrs.size(), stream);
  if (err == hipSuccess) {
    while (!released) {
      if (hipStreamQuery(stream) == hipSuccess) {
        completed = true;
        break;
      }
    }
  } else {
    completed = true;
  }
  rescuer.join();
  if (err == hipErrorNotSupported) {
    cleanup();
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaWaitSignalUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));
  CHECK(completed);
  RequireDeviceFilled(d_dst, kCopies * kCopyBytes, kVal);

  cleanup();
}

/**
 * Test Description
 * ------------------------
 * - Calling on a capturing stream (origin or joined) records the batch as a single
 *   hipGraphNodeTypeExtMemcpyBatch node instead of running it, and launching the captured graph
 *   performs the copy.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_StreamCapture_Positive) {
  constexpr size_t kBytes = 1024;
  constexpr size_t kElems = kBytes / sizeof(int);

  void* d_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipMalloc(&d_a, kBytes));
  HIP_CHECK(hipMalloc(&d_b, kBytes));
  std::vector<int> pattern(kElems);
  std::iota(pattern.begin(), pattern.end(), 7);
  HIP_CHECK(hipMemcpy(d_b, pattern.data(), kBytes, hipMemcpyHostToDevice));

  hipStream_t stream;
  hipStream_t side;
  hipEvent_t fork;
  hipEvent_t join;
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipStreamCreate(&side));
  HIP_CHECK(hipEventCreate(&fork));
  HIP_CHECK(hipEventCreate(&join));

  void* dsts[] = {d_a};
  void* srcs[] = {d_b};
  size_t sizes[] = {kBytes};

  const bool on_joined_stream = GENERATE(false, true);
  INFO((on_joined_stream ? "joined stream" : "origin stream"));
  HIP_CHECK(hipMemset(d_a, 0, kBytes));

  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
  hipStream_t capture_stream = stream;
  if (on_joined_stream) {
    HIP_CHECK(hipEventRecord(fork, stream));
    HIP_CHECK(hipStreamWaitEvent(side, fork, 0));
    capture_stream = side;
  }
  HIP_CHECK(hipExtMemcpyBatchAsync(dsts, srcs, sizes, nullptr, nullptr, nullptr, 1,
                                   nullptr, nullptr, 0, capture_stream));
  if (on_joined_stream) {
    HIP_CHECK(hipEventRecord(join, side));
    HIP_CHECK(hipStreamWaitEvent(stream, join, 0));
  }
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  REQUIRE(graph != nullptr);

  size_t num_nodes = 0;
  HIP_CHECK(hipGraphGetNodes(graph, nullptr, &num_nodes));
  std::vector<hipGraphNode_t> nodes(num_nodes);
  HIP_CHECK(hipGraphGetNodes(graph, nodes.data(), &num_nodes));
  size_t num_batch_nodes = 0;
  for (hipGraphNode_t node : nodes) {
    hipGraphNodeType node_type;
    HIP_CHECK(hipGraphNodeGetType(node, &node_type));
    if (node_type == hipGraphNodeTypeExtMemcpyBatch) ++num_batch_nodes;
  }
  REQUIRE(num_batch_nodes == 1);

  // Capture records the batch without running it.
  std::vector<int> readback(kElems);
  HIP_CHECK(hipMemcpy(readback.data(), d_a, kBytes, hipMemcpyDeviceToHost));
  REQUIRE(readback == std::vector<int>(kElems, 0));

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipMemcpy(readback.data(), d_a, kBytes, hipMemcpyDeviceToHost));
  REQUIRE(readback == pattern);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(join));
  HIP_CHECK(hipEventDestroy(fork));
  HIP_CHECK(hipStreamDestroy(side));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
}

/**
 * Test Description
 * ------------------------
 * - For a swap entry, sizesDst[i] must be non-zero and <= sizes[i]. Both a zero
 *   and an over-large sizesDst return hipErrorInvalidValue, ahead of swap support
 *   and transfer-type checks (device and host-to-host entries).
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_SizesDst_Constraint_Negative) {
  constexpr size_t kBytes = 4096;

  void* d_a = nullptr;
  void* d_b = nullptr;
  HIP_CHECK(hipMalloc(&d_a, kBytes));
  HIP_CHECK(hipMalloc(&d_b, kBytes));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_a};
  void* srcs[] = {d_b};
  size_t sizes[] = {kBytes};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpSwap;

  // Case 1: sizesDst[0] == 0 (invalid for a swap entry).
  size_t sizesDst_zero[] = {0};
  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst_zero,
                                          nullptr, nullptr, 1,
                                          &attr, attrsIdxs, 1, stream);
  REQUIRE(err == hipErrorInvalidValue);

  // Case 2: sizesDst[0] > sizes[0] (invalid for a swap entry).
  size_t sizesDst_big[] = {kBytes * 2};
  err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst_big,
                               nullptr, nullptr, 1,
                               &attr, attrsIdxs, 1, stream);
  REQUIRE(err == hipErrorInvalidValue);

  // Case 3: host-to-host swap entry, which would otherwise be hipErrorNotSupported.
  std::vector<char> h_a(kBytes), h_b(kBytes);
  void* h_dsts[] = {h_a.data()};
  void* h_srcs[] = {h_b.data()};
  err = hipExtMemcpyBatchAsync(h_dsts, h_srcs, sizes, sizesDst_zero,
                               nullptr, nullptr, 1,
                               &attr, attrsIdxs, 1, stream);
  REQUIRE(err == hipErrorInvalidValue);

  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - Asymmetric swap (sizes > sizesDst) between device and pinned host memory.
 *   The first sizesDst bytes are swapped between the two buffers; the srcs-side tail
 *   (sizes - sizesDst) is copied into dsts. Verifies the exchanged head and copied
 *   tail on both operands.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_HD_Swap_Asymmetric) {
  constexpr size_t kSizeA = 8192;
  constexpr size_t kSizeB = 4096;
  constexpr int kValA = 42;
  constexpr int kValB = 99;

  int* h_a = nullptr;             // pinned host (A side)
  void* d_b = nullptr;            // device (B side)
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_a), kSizeA));
  HIP_CHECK(hipMalloc(&d_b, kSizeA));

  const size_t totalElems = kSizeA / sizeof(int);
  for (size_t i = 0; i < totalElems; i++) h_a[i] = kValA;
  std::vector<int> hostB(totalElems, kValB);
  HIP_CHECK(hipMemcpy(d_b, hostB.data(), kSizeA, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_b};   // B = device
  void* srcs[] = {h_a};   // A = pinned host
  size_t sizes[] = {kSizeA};
  size_t sizesDst[] = {kSizeB};
  size_t attrsIdxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpSwap;

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst,
                                          nullptr, nullptr, 1,
                                          &attr, attrsIdxs, 1, stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipFree(d_b));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<int> resultB(totalElems);
  HIP_CHECK(hipMemcpy(resultB.data(), d_b, kSizeA, hipMemcpyDeviceToHost));

  const size_t swapElems = kSizeB / sizeof(int);
  for (size_t i = 0; i < swapElems; i++) {
    REQUIRE(h_a[i] == kValB);      // A head: swapped from B
    REQUIRE(resultB[i] == kValA);  // B head: swapped from A
  }
  for (size_t i = swapElems; i < totalElems; i++) {
    REQUIRE(h_a[i] == kValA);      // A tail: unchanged
    REQUIRE(resultB[i] == kValA);  // B tail: copied from A
  }

  HIP_CHECK(hipHostFree(h_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - A single batch that mixes an asymmetric swap entry with a plain linear-copy entry.
 *   Exercises the asymmetric-swap decomposition (symmetric head swap + linear tail)
 *   alongside an unrelated op in the same submission. The decomposed head-swap and
 *   tail-copy touch disjoint byte ranges (split at sizesDst), so the batch is correct
 *   regardless of intra-batch execution order.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_MixedAsymmetricSwapAndLinear) {
  constexpr size_t kSizeA = 8192;
  constexpr size_t kSizeB = 4096;
  constexpr int kValA = 42;
  constexpr int kValB = 99;
  constexpr int kValSrc = 7;

  int* h_a = nullptr;    // pinned host (swap A side)
  void* d_b = nullptr;   // device (swap B side)
  void* d_lin = nullptr; // device (linear-copy dest)
  int* h_lin = nullptr;  // pinned host (linear-copy src)
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_a), kSizeA));
  HIP_CHECK(hipMalloc(&d_b, kSizeA));
  HIP_CHECK(hipMalloc(&d_lin, kSizeA));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_lin), kSizeA));

  const size_t totalElems = kSizeA / sizeof(int);
  for (size_t i = 0; i < totalElems; i++) {
    h_a[i] = kValA;
    h_lin[i] = kValSrc;
  }
  std::vector<int> hostB(totalElems, kValB);
  HIP_CHECK(hipMemcpy(d_b, hostB.data(), kSizeA, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_lin, 0, kSizeA));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* dsts[] = {d_b, d_lin};
  void* srcs[] = {h_a, h_lin};
  size_t sizes[] = {kSizeA, kSizeA};
  size_t sizesDst[] = {kSizeB, 0};  // entry0 asymmetric; entry1 non-swap => 0
  size_t attrsIdxs[] = {0, 1};
  hipExtMemcpyAttributes attrs[2]{};
  attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[0].flags = hipMemcpyFlagExtOpSwap;
  attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attrs[1].flags = 0;  // plain linear copy

  hipError_t err = hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst,
                                          nullptr, nullptr, 2,
                                          attrs, attrsIdxs, 2, stream);
  if (err == hipErrorNotSupported) {
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_lin));
    HIP_CHECK(hipHostFree(h_lin));
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaSwapUnsupported);
  }
  HIP_CHECK(err);
  HIP_CHECK(hipStreamSynchronize(stream));

  // Entry 0: asymmetric swap. B receives all of A; A's head receives B, A's tail unchanged.
  std::vector<int> resultB(totalElems);
  HIP_CHECK(hipMemcpy(resultB.data(), d_b, kSizeA, hipMemcpyDeviceToHost));
  const size_t swapElems = kSizeB / sizeof(int);
  for (size_t i = 0; i < swapElems; i++) {
    REQUIRE(h_a[i] == kValB);
    REQUIRE(resultB[i] == kValA);
  }
  for (size_t i = swapElems; i < totalElems; i++) {
    REQUIRE(h_a[i] == kValA);
    REQUIRE(resultB[i] == kValA);
  }
  // Entry 1: plain linear copy is unaffected by the decomposed swap.
  std::vector<int> resultLin(totalElems);
  HIP_CHECK(hipMemcpy(resultLin.data(), d_lin, kSizeA, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < totalElems; i++) REQUIRE(resultLin[i] == kValSrc);

  HIP_CHECK(hipHostFree(h_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_lin));
  HIP_CHECK(hipHostFree(h_lin));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 * - A non-zero sizesDst[i] on a non-swap entry is rejected with hipErrorInvalidValue;
 *   sizesDst is only meaningful for swap entries.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_SizesDst_NonSwap_Negative) {
  constexpr size_t kSize = 4096;
  LinearAllocGuard<int> src(LinearAllocs::hipMalloc, kSize);
  LinearAllocGuard<int> dst(LinearAllocs::hipMalloc, kSize);
  StreamGuard stream_guard(Streams::created);

  void* dsts[] = {dst.ptr()};
  void* srcs[] = {src.ptr()};
  size_t sizes[] = {kSize};
  size_t sizesDst[] = {kSize / 2};  // non-zero on a non-swap (default) entry
  size_t attrs_idxs[] = {0};
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = 0;  // no swap

  HIP_CHECK_ERROR(hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizesDst,
                                         nullptr, nullptr, 1,
                                         &attr, attrs_idxs, 1, stream_guard.stream()),
                  hipErrorInvalidValue);
}

/**
 * Test Description
 * ------------------------
 * - Indirect source specified via attrs flags (hipMemcpyFlagExtOpIndirectSrc): srcs[i]
 *   holds a pointer to the real source buffer, read when the copy executes.
 *   Skipped where indirect copy is unsupported.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_IndirectSrc) {
  constexpr size_t copy_size = kSmallCopySize;

  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<int> src(LinearAllocs::hipHostMalloc, copy_size);
  LinearAllocGuard<int> dst(LinearAllocs::hipMalloc, copy_size);
  LinearAllocGuard<char> src_slot(LinearAllocs::hipHostMalloc, sizeof(void*));

  const size_t copy_elements = copy_size / sizeof(int);
  std::fill_n(src.host_ptr(), copy_elements, kPatternValue);

  void* src_ptr = src.ptr();
  std::memcpy(src_slot.ptr(), &src_ptr, sizeof(void*));

  std::vector<void*> dst_ptrs{dst.ptr()};
  std::vector<void*> src_ptrs{src_slot.ptr()};
  std::vector<size_t> sizes{copy_size};
  size_t attrs_idx = 0;
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpIndirectSrc;

  hipError_t status = hipExtMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(),
                                             nullptr, nullptr, nullptr, 1, &attr, &attrs_idx,
                                             1, stream_guard.stream());
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaIndirectUnsupported);
  }
  HIP_CHECK(status);
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  RequireDeviceFilled(dst.ptr(), copy_size, kPatternValue);
}

/**
 * Test Description
 * ------------------------
 * - Indirect destination specified via attrs flags (hipMemcpyFlagExtOpIndirectDst):
 *   dsts[i] holds a pointer to the real destination buffer, read when the copy
 *   executes. Skipped where indirect copy is unsupported.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_IndirectDst) {
  constexpr size_t copy_size = kSmallCopySize;

  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<int> src(LinearAllocs::hipMalloc, copy_size);
  LinearAllocGuard<int> dst(LinearAllocs::hipHostMalloc, copy_size);
  LinearAllocGuard<char> dst_slot(LinearAllocs::hipHostMalloc, sizeof(void*));

  const size_t copy_elements = copy_size / sizeof(int);
  std::vector<int> host_pattern(copy_elements, kPatternValue);
  HIP_CHECK(hipMemcpy(src.ptr(), host_pattern.data(), copy_size, hipMemcpyHostToDevice));
  std::fill_n(dst.host_ptr(), copy_elements, 0);

  void* dst_ptr = dst.ptr();
  std::memcpy(dst_slot.ptr(), &dst_ptr, sizeof(void*));

  std::vector<void*> src_ptrs{src.ptr()};
  std::vector<void*> dst_ptrs{dst_slot.ptr()};
  std::vector<size_t> sizes{copy_size};
  size_t attrs_idx = 0;
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpIndirectDst;

  hipError_t status = hipExtMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(),
                                             nullptr, nullptr, nullptr, 1, &attr, &attrs_idx,
                                             1, stream_guard.stream());
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaIndirectUnsupported);
  }
  HIP_CHECK(status);
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  REQUIRE(std::all_of(dst.host_ptr(), dst.host_ptr() + copy_elements,
                    [](int v) { return v == kPatternValue; }));
}

/**
 * Test Description
 * ------------------------
 * - Both source and destination indirect via attrs flags (hipMemcpyFlagExtOpIndirectSrc |
 *   hipMemcpyFlagExtOpIndirectDst): srcs[i] and dsts[i] each hold a pointer to the
 *   real buffer, read when the copy executes. Skipped where indirect copy is
 *   unsupported.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_IndirectSrcDst) {
  constexpr size_t copy_size = kSmallCopySize;

  StreamGuard stream_guard(Streams::created);
  LinearAllocGuard<int> src(LinearAllocs::hipHostMalloc, copy_size);  // real src (host)
  LinearAllocGuard<int> dst(LinearAllocs::hipMalloc, copy_size);      // real dst (device)
  LinearAllocGuard<char> src_slot(LinearAllocs::hipHostMalloc, sizeof(void*));  // host slot
  LinearAllocGuard<char> dst_slot(LinearAllocs::hipMalloc, sizeof(void*));      // device slot

  const size_t copy_elements = copy_size / sizeof(int);
  std::fill_n(src.host_ptr(), copy_elements, kPatternValue);

  void* src_ptr = src.ptr();
  void* dst_ptr = dst.ptr();
  std::memcpy(src_slot.ptr(), &src_ptr, sizeof(void*));
  HIP_CHECK(hipMemcpy(dst_slot.ptr(), &dst_ptr, sizeof(void*), hipMemcpyHostToDevice));

  std::vector<void*> src_ptrs{src_slot.ptr()};
  std::vector<void*> dst_ptrs{dst_slot.ptr()};
  std::vector<size_t> sizes{copy_size};
  size_t attrs_idx = 0;
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  attr.flags = hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;

  hipError_t status = hipExtMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(),
                                             nullptr, nullptr, nullptr, 1, &attr, &attrs_idx,
                                             1, stream_guard.stream());
  if (status == hipErrorNotSupported) {
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaIndirectUnsupported);
  }
  HIP_CHECK(status);
  HIP_CHECK(hipStreamSynchronize(stream_guard.stream()));
  RequireDeviceFilled(dst.ptr(), copy_size, kPatternValue);
}

/**
 * Test Description
 * ------------------------
 * - Indirect DuringApiCall copies complete prior work and consume both the
 *   host payload and pointer holder before return.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_Indirect) {
  const unsigned flags = GENERATE(hipMemcpyFlagExtOpIndirectSrc, hipMemcpyFlagExtOpIndirectDst,
                                  hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst);
  StreamGuard stream(Streams::created);
  size_t size = kSmallCopySize;
  LinearAllocGuard<int> src(LinearAllocs::hipHostMalloc, size);
  LinearAllocGuard<int> dst(LinearAllocs::hipMalloc, size);
  LinearAllocGuard<char> src_slot(LinearAllocs::hipHostMalloc, sizeof(void*));
  LinearAllocGuard<char> dst_slot(LinearAllocs::hipMalloc, sizeof(void*));
  std::fill_n(src.host_ptr(), size / sizeof(int), kPatternValue);
  void* source = src.ptr();
  void* destination = dst.ptr();
  std::memcpy(src_slot.host_ptr(), &source, sizeof(source));
  HIP_CHECK(hipMemcpy(dst_slot.ptr(), &destination, sizeof(destination), hipMemcpyHostToDevice));
  if (flags & hipMemcpyFlagExtOpIndirectSrc) source = src_slot.ptr();
  if (flags & hipMemcpyFlagExtOpIndirectDst) destination = dst_slot.ptr();
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  attr.flags = flags;
  size_t index = 0;
  HIP_CHECK(hipMemsetAsync(dst.ptr(), 0, size, stream.stream()));
  const auto status = hipExtMemcpyBatchAsync(&destination, &source, &size, nullptr, nullptr,
                                             nullptr, 1, &attr, &index, 1, stream.stream());
  if (status == hipErrorNotSupported) {
    static_cast<void>(hipGetLastError());
    HIP_SKIP_TEST(HipTest::SkipReason::kSdmaIndirectUnsupported);
  }
  HIP_CHECK(status);
  HIP_CHECK(hipStreamQuery(stream.stream()));
  std::fill_n(src.host_ptr(), size / sizeof(int), 0);
  std::memset(src_slot.host_ptr(), 0, sizeof(source));
  RequireDeviceFilled(dst.ptr(), size, kPatternValue);
}

/**
 * Test Description
 * ------------------------
 * - A retained upload crossing the 16-bit batch entry limit copies every entry.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_EntryLimit) {
  constexpr size_t count = 65537;
  std::vector<uint32_t> source(count), actual(count);
  std::vector<void*> sources(count), destinations(count);
  std::vector<size_t> sizes(count, sizeof(uint32_t));
  LinearAllocGuard<uint32_t> dst(LinearAllocs::hipMalloc, count * sizeof(uint32_t));
  StreamGuard stream(Streams::created);
  for (size_t i = 0; i < count; ++i) {
    source[i] = static_cast<uint32_t>(i + 1);
    sources[i] = &source[i];
    destinations[i] = dst.ptr() + i;
  }
  hipExtMemcpyAttributes attr{};
  attr.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  attr.flags = hipMemcpyFlagExtPreferCE;
  size_t index = 0;
  HIP_CHECK(hipExtMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), nullptr,
                                   nullptr, nullptr, count, &attr, &index, 1, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipMemcpy(actual.data(), dst.ptr(), count * sizeof(uint32_t), hipMemcpyDeviceToHost));
  REQUIRE(actual == source);
}

/**
 * Test Description
 * ------------------------
 * - DuringApiCall snapshots preserve CE and compute preferences with blocked
 *   streams and all supported host source allocations.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_BlockedSourceLifetime) {
  const auto allocation =
      GENERATE(LinearAllocs::malloc, LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  const size_t size = GENERATE(size_t{4096}, size_t{1024 * 1024}, size_t{4 * 1024 * 1024});
  const unsigned int engine =
      GENERATE(static_cast<unsigned int>(hipMemcpyFlagExtPreferCE),
               static_cast<unsigned int>(hipMemcpyFlagExtPreferComputeEngine));
  HipTest::checkBatchSourceLifetime(allocation, LinearAllocs::hipMalloc, size, true, engine);
}

/**
 * Test Description
 * ------------------------
 * - DuringApiCall retains sources for queued copies into host-accessible memory.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_HostAccessibleDestinations) {
  const auto allocation = GENERATE(LinearAllocs::mallocAndRegister, LinearAllocs::hipHostMalloc);
  const auto destination = GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::hipMallocManaged);
  const unsigned int engine =
      GENERATE(static_cast<unsigned int>(hipMemcpyFlagExtPreferCE),
               static_cast<unsigned int>(hipMemcpyFlagExtPreferComputeEngine));
  HipTest::checkBatchSourceLifetime(allocation, destination, 2048, true, engine);
}

/**
 * Test Description
 * ------------------------
 * - A batch containing a DuringApiCall swap completes before return, including
 *   prior stream producers and Stream-order entries on either side of the swap.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_HostSwap) {
  constexpr size_t kBytes = 512;
  const size_t swap_index = GENERATE(size_t{0}, size_t{1});
  const size_t linear_index = 1 - swap_index;
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipHostMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> linear_source(LinearAllocs::hipHostMalloc, kBytes);
  LinearAllocGuard<uint8_t> linear_destination(LinearAllocs::hipMalloc, kBytes);
  std::vector<uint8_t> initial_source(kBytes);
  std::vector<uint8_t> initial_destination(kBytes, uint8_t{0x6C});
  std::vector<uint8_t> actual(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    initial_source[i] = static_cast<uint8_t>(i * 13 + 7);
    linear_source.host_ptr()[i] = initial_source[i];
  }
  std::copy(initial_source.begin(), initial_source.end(), source.host_ptr());
  StreamGuard stream(Streams::created);
  HIP_CHECK(hipMemsetAsync(destination.ptr(), 0x6C, kBytes, stream.stream()));
  void* srcs[2]{};
  void* dsts[2]{};
  srcs[swap_index] = source.host_ptr();
  dsts[swap_index] = destination.ptr();
  srcs[linear_index] = linear_source.host_ptr();
  dsts[linear_index] = linear_destination.ptr();
  size_t sizes[2]{kBytes, kBytes};
  size_t sizes_dst[2]{};
  sizes_dst[swap_index] = kBytes;
  size_t attrs_idx[2]{0, 1};
  hipExtMemcpyAttributes attributes[2]{};
  attributes[swap_index].srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  attributes[swap_index].flags = hipMemcpyFlagExtOpSwap;
  attributes[linear_index].srcAccessOrder = hipMemcpySrcAccessOrderStream;
  // The later copy can depend on a host write made after the API returns.
  const bool waiting_suffix = swap_index == 0 && GENERATE(false, true);
  LinearAllocGuard<uint64_t> flag(LinearAllocs::hipHostMalloc, sizeof(uint64_t),
                                  hipHostMallocCoherent);
  hipExtMemcpyWait waits[2]{};
  std::promise<void> returned;
  std::thread release;
  bool timed_out = false;
  if (waiting_suffix) {
    *flag.host_ptr() = 0;
    waits[1].addr = flag.host_ptr();
    waits[1].value = 1;
    waits[1].mask = UINT32_MAX;
    waits[1].compareOp = hipExtMemcpyWaitGe;
    release = std::thread([&] {
      timed_out =
          returned.get_future().wait_for(std::chrono::seconds(15)) == std::future_status::timeout;
      __atomic_store_n(flag.host_ptr(), uint64_t{1}, __ATOMIC_RELEASE);
    });
  }
  const hipError_t result =
      hipExtMemcpyBatchAsync(dsts, srcs, sizes, sizes_dst, waiting_suffix ? waits : nullptr,
                             nullptr, 2, attributes, attrs_idx, 2, stream.stream());
  const bool swapped =
      std::equal(initial_destination.begin(), initial_destination.end(), source.host_ptr());
  const auto pending = hipStreamQuery(stream.stream());
  if (waiting_suffix) {
    returned.set_value();
    release.join();
  }
  if (result == hipErrorNotSupported) {
    static_cast<void>(hipGetLastError());
    HIP_SKIP_TEST((waiting_suffix ? HipTest::SkipReason::kSdmaWaitSignalUnsupported
                                 : HipTest::SkipReason::kSdmaSwapUnsupported));
  }
  HIP_CHECK(result);
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  REQUIRE_FALSE(timed_out);
  REQUIRE(swapped);
  REQUIRE(pending == (waiting_suffix ? hipErrorNotReady : hipSuccess));
  static_cast<void>(hipGetLastError());
  HIP_CHECK(hipMemcpy(actual.data(), destination.ptr(), kBytes, hipMemcpyDeviceToHost));
  REQUIRE(actual == initial_source);
  HIP_CHECK(hipMemcpy(actual.data(), linear_destination.ptr(), kBytes, hipMemcpyDeviceToHost));
  REQUIRE(actual == initial_source);
}

/**
 * Test Description
 * ------------------------
 * - Mixed host DuringApiCall entries and stream-ordered device entries retain
 *   distinct data and preserve destination padding across a five-operation batch.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_MixedSourceOrders) {
  const unsigned int flags =
      GENERATE(0u, static_cast<unsigned int>(hipMemcpyFlagExtPreferCE),
               static_cast<unsigned int>(hipMemcpyFlagExtPreferComputeEngine));
  HipTest::checkBatchMixedSourceOrders(true, flags);
}


/**
 * Test Description
 * ------------------------
 * - A large batch sharing one read-only source preserves its pre-return bytes
 *   across disjoint destinations without requiring unbounded snapshot storage.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_LargeSharedSource) {
  HipTest::checkBatchLargeSharedSource(true, false);
}

/**
 * Test Description
 * ------------------------
 * - Zero attributes selects Stream ordering even when the ignored pointer is
 *   non-null and its unused element contains DuringApiCall.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_ZeroAttributeCountUsesStreamOrder) {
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
  hipExtMemcpyAttributes ignored{};
  ignored.srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
  const hipError_t result = hipExtMemcpyBatchAsync(&dst, &src, &bytes, nullptr, nullptr, nullptr, 1,
                                                   &ignored, nullptr, 0, stream.stream());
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
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_LargeDistinctSources) {
  HipTest::checkBatchLargeSharedSource(true, false, false);
}

/**
 * Test Description
 * ------------------------
 * - Queued batches preserve each source version until GPU completion.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_QueuedSourceVersions) {
  HipTest::checkQueuedBatchSources(true, false);
}


#if defined(__linux__) && defined(__HIP_PLATFORM_AMD__)
/**
 * Test Description
 * ------------------------
 * - Snapshot allocation failure returns an error without waiting or enqueuing copies.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipExtMemcpyBatchAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.1
 */
HIP_TEST_CASE(Unit_hipExtMemcpyBatchAsync_DuringApiCall_AllocationFailure) {
  HipTest::checkBatchAllocationFailure(
      "Unit_hipExtMemcpyBatchAsync_DuringApiCall_AllocationFailure", true, false);
}
#endif

/**
 * End doxygen group hipExtMemcpyBatchAsync.
 * @}
 */
