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

__global__ void storeValue(int* out, int index, int value) { out[index] = value; }

// A new stream may reuse resources of a destroyed stream, such as the memory that held its kernel
// arguments. Each stream is destroyed while its kernels still wait behind a delay kernel, and the
// next stream launches right away with different arguments. Every kernel must still store the
// value it was launched with.
HIP_TEST_CASE(Unit_hipStreamDestroy_RecreateWithPendingWork) {
  constexpr int numStreams = 8;
  constexpr int numKernelsPerStream = 64;
  constexpr int numDataPoints = numStreams * numKernelsPerStream;
  int* deviceData{};
  HIP_CHECK(hipMalloc(&deviceData, sizeof(int) * numDataPoints));
  HIP_CHECK(hipMemset(deviceData, 0, sizeof(int) * numDataPoints));

  for (int streamIdx = 0; streamIdx < numStreams; ++streamIdx) {
    hipStream_t stream{};
    HIP_CHECK(hipStreamCreate(&stream));
    LaunchDelayKernel(std::chrono::milliseconds(isQuickLevel() ? 10 : 50), stream);
    for (int kernelIdx = 0; kernelIdx < numKernelsPerStream; ++kernelIdx) {
      const int index = streamIdx * numKernelsPerStream + kernelIdx;
      // Never zero, so a kernel that stored nothing is caught as well
      storeValue<<<1, 1, 0, stream>>>(deviceData, index, index + 1);
    }
    HIP_CHECK(hipStreamDestroy(stream));
  }

  HIP_CHECK(hipDeviceSynchronize());
  std::vector<int> hostData(numDataPoints);
  HIP_CHECK(
      hipMemcpy(hostData.data(), deviceData, sizeof(int) * numDataPoints, hipMemcpyDeviceToHost));
  for (int index = 0; index < numDataPoints; ++index) {
    INFO("stream " << index / numKernelsPerStream << ", kernel " << index % numKernelsPerStream);
    REQUIRE(hostData[index] == index + 1);
  }
  HIP_CHECK(hipFree(deviceData));
}
#endif
}  // namespace hipStreamDestroyTests
