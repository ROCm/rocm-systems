/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <chrono>
#include <hip_test_common.hh>
#include <utils.hh>

namespace hipStreamDestroyTests {

HIP_TEST_CASE(Unit_hipStreamDestroy_Default) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipStreamDestroy(stream));
}

HIP_TEST_CASE(Unit_hipStreamDestroy_Negative_NullStream) {
  HIP_CHECK_ERROR(hipStreamDestroy(nullptr), hipErrorInvalidResourceHandle);
}

// Behavior check of the AMD runtime, not pertinent for asan
#if HT_AMD && !defined(ENABLE_ADDRESS_SANITIZER)
HIP_TEST_CASE(Unit_hipStreamDestroy_Negative_StaleAfterDeviceReset) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipDeviceReset());
  HIP_CHECK_ERROR(hipStreamDestroy(stream), hipErrorInvalidHandle);

  hipStream_t fresh{};
  HIP_CHECK(hipStreamCreate(&fresh));
  HIP_CHECK(hipStreamSynchronize(fresh));
  HIP_CHECK(hipStreamDestroy(fresh));
}
#endif

template <size_t numDataPoints> void checkDataSet(int* deviceData) {
  HIP_CHECK(hipStreamSynchronize(nullptr));
  std::array<int, numDataPoints> hostData{};
  HIP_CHECK(
      hipMemcpy(hostData.data(), deviceData, sizeof(int) * numDataPoints, hipMemcpyDeviceToHost));
  REQUIRE(std::all_of(std::begin(hostData), std::end(hostData), [](int x) { return x == 1; }));
}

__global__ void setToOne(int* x, size_t size) {
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    x[idx] = 1;
  }
}

HIP_TEST_CASE(Unit_hipStreamDestroy_WithFinishedWork) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));

  constexpr int numDataPoints = 10;
  int* deviceData{};
  HIP_CHECK(hipMalloc(&deviceData, sizeof(int) * numDataPoints));
  HIP_CHECK(hipMemset(deviceData, 0, sizeof(int) * numDataPoints));

  setToOne<<<1, numDataPoints, 0, stream>>>(deviceData, numDataPoints);
  checkDataSet<numDataPoints>(deviceData);
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(deviceData));
}

// hipStreamDestroy should return immediately then clean up the resources when the stream is empty
// of work
#if HT_AMD /* Disabled because frequency based wait is timing out on nvidia platforms */
HIP_TEST_CASE(Unit_hipStreamDestroy_WithPendingWork) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));
  constexpr int numDataPoints = 10;
  int* deviceData{};
  HIP_CHECK(hipMalloc(&deviceData, sizeof(int) * numDataPoints));
  HIP_CHECK(hipMemset(deviceData, 0, sizeof(int) * numDataPoints));

  LaunchDelayKernel(std::chrono::milliseconds(isQuickLevel() ? 50 : 500), stream);
  setToOne<<<1, numDataPoints, 0, stream>>>(deviceData, numDataPoints);
  SECTION("Without stream query") { fprintf(stderr, "Without stream query\n"); }
  SECTION("With stream query") {
    fprintf(stderr, "With stream query\n");
    HIP_CHECK_ERROR(hipStreamQuery(stream), hipErrorNotReady);
    HIP_CHECK_ERROR(hipStreamQuery(nullptr), hipErrorNotReady);
  }
  HIP_CHECK(hipStreamDestroy(stream));
  checkDataSet<numDataPoints>(deviceData);
  HIP_CHECK(hipFree(deviceData));
}

// hipStreamDestroy must return before the queued work finishes, and the work
// must still complete: the deferred destroy path releases the stream only once
// its queue has drained, without blocking the calling thread.
HIP_TEST_CASE(Unit_hipStreamDestroy_ReturnsBeforePendingWorkCompletes) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));

  constexpr auto kDelay = std::chrono::milliseconds(isQuickLevel() ? 100 : 1000);
  LaunchDelayKernel(kDelay, stream);

  const auto start = std::chrono::steady_clock::now();
  HIP_CHECK(hipStreamDestroy(stream));
  const auto elapsed = std::chrono::steady_clock::now() - start;

  // The destroy call must not have waited for the delay kernel to finish.
  // Allow a generous margin for scheduling noise, but far below the kernel's
  // duration so a blocking implementation would fail this check.
  REQUIRE(elapsed < kDelay / 2);

  // The queued work still runs to completion after the stream is destroyed.
  HIP_CHECK(hipDeviceSynchronize());
}

// A create -> launch -> hipStreamDestroy loop with pending work must not
// exhaust HW queues or leak stream resources: each destroyed stream is
// unregistered immediately and reaped once its work drains.
HIP_TEST_CASE(Unit_hipStreamDestroy_DestroyLoopWithPendingWork) {
  constexpr int iterations = isQuickLevel() ? 20 : 200;
  for (int i = 0; i < iterations; ++i) {
    hipStream_t stream{};
    HIP_CHECK(hipStreamCreate(&stream));
    LaunchDelayKernel(std::chrono::milliseconds(isQuickLevel() ? 5 : 20), stream);
    HIP_CHECK(hipStreamDestroy(stream));
  }
  // Everything queued above must complete cleanly.
  HIP_CHECK(hipDeviceSynchronize());
}

// Destroying a stream with pending work immediately followed by hipDeviceReset
// must not hang or crash: the reset waits for the deferred destroys to drain.
HIP_TEST_CASE(Unit_hipStreamDestroy_PendingWorkThenDeviceReset) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));
  LaunchDelayKernel(std::chrono::milliseconds(isQuickLevel() ? 50 : 500), stream);
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipDeviceReset());
}

// After hipStreamDestroy returns, the handle is no longer valid, even while
// the stream's queued work is still draining.
HIP_TEST_CASE(Unit_hipStreamDestroy_HandleInvalidAfterDestroy) {
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));
  LaunchDelayKernel(std::chrono::milliseconds(isQuickLevel() ? 50 : 500), stream);
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK_ERROR(hipStreamDestroy(stream), hipErrorInvalidHandle);
  HIP_CHECK_ERROR(hipStreamSynchronize(stream), hipErrorInvalidHandle);
  HIP_CHECK(hipDeviceSynchronize());
}
#endif
}  // namespace hipStreamDestroyTests
