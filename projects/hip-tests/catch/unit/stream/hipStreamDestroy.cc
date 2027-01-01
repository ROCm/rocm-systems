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
#endif
}  // namespace hipStreamDestroyTests

#if HT_AMD
/**
 * Test Description
 * ------------------------
 *    - ROCM-37092: destroying a capturing stream from another thread does not break the capturing thread.
 */
HIP_TEST_CASE(Unit_hipStreamDestroy_CapturingStreamFromOtherThread) {
  hipStream_t capturing, other;
  hipEvent_t event;
  hipMemPool_t pool;
  HIP_CHECK(hipStreamCreate(&capturing));
  HIP_CHECK(hipStreamCreate(&other));
  HIP_CHECK(hipDeviceGetDefaultMemPool(&pool, 0));
  // Recorded and complete before the capture, so event queries reach the thread's capture list.
  HIP_CHECK(hipEventCreate(&event));
  HIP_CHECK(hipEventRecord(event, other));
  HIP_CHECK(hipEventSynchronize(event));
  HIP_CHECK(hipStreamBeginCapture(capturing, hipStreamCaptureModeThreadLocal));

  hipError_t destroyed = hipErrorUnknown;
  std::thread destroyer([&] { destroyed = hipStreamDestroy(capturing); });
  destroyer.join();
  REQUIRE(destroyed == hipSuccess);

  // Each section makes one of these the first call to look at the capture list.
  SECTION("allocation") {
    void* memory = nullptr;
    HIP_CHECK(hipMalloc(&memory, 256));
    HIP_CHECK(hipFree(memory));
  }
  SECTION("stream") { HIP_CHECK(hipStreamSynchronize(other)); }
  SECTION("event query") { HIP_CHECK(hipEventQuery(event)); }
  SECTION("event synchronize") { HIP_CHECK(hipEventSynchronize(event)); }
  SECTION("memory pool") { HIP_CHECK(hipDeviceSetMemPool(0, pool)); }

  HIP_CHECK(hipEventDestroy(event));
  HIP_CHECK(hipStreamDestroy(other));
}
#endif
