/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <atomic>
#include <chrono>
#include <hip_test_common.hh>
#include <thread>
#include <utils.hh>
#include <vector>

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

__global__ void shortWork(float* x, int iterations) {
  float value = threadIdx.x;
  for (int i = 0; i < iterations; ++i) {
    value = sinf(value) + 1.0f;
  }
  x[threadIdx.x] = value;
}

// Every use of the null stream waits for the blocking streams of the device. Other threads can
// destroy their streams at the same time. The runtime could destroy such a stream twice.
// The test shows that only without direct dispatch, as with PAL on Windows. ROCr always turns
// direct dispatch on, also with AMD_DIRECT_DISPATCH=0, so there it passes with and without the fix.
HIP_TEST_CASE(Unit_hipStreamDestroy_WhileNullStreamIsUsed) {
  constexpr int kNullStreamThreads = 8;
  constexpr int kStreamThreads = 4;
  constexpr int kNumThreadsPerBlock = 64;

  // Create the null stream before the threads start. The first stream of a process compiles the
  // runtime's own kernels, and on another thread that can abort AddressSanitizer builds
  constexpr size_t kSize = sizeof(float) * kNumThreadsPerBlock * kStreamThreads;
  float* data{};
  HIP_CHECK(hipMalloc(&data, kSize));
  HIP_CHECK(hipMemset(data, 0, kSize));
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);

  // HIP_CHECK_THREAD keeps every result, which is too much for these loops. Keep the first error,
  // later ones can be a result of it
  std::atomic<hipError_t> error{hipSuccess};
  const auto running = [&]() {
    return error == hipSuccess && std::chrono::steady_clock::now() < end;
  };
  const auto check = [&](hipError_t result) {
    if (result == hipSuccess) {
      return true;
    }
    hipError_t expected = hipSuccess;
    error.compare_exchange_strong(expected, result);
    return false;
  };

  std::vector<std::thread> threads;
  for (int id = 0; id < kNullStreamThreads; ++id) {
    threads.emplace_back([&]() {
      hipEvent_t event{};
      check(hipEventCreate(&event));
      while (running()) {
        // The event was never recorded, so these calls only wait for the other streams
        for (int i = 0; i < 16; ++i) {
          check(hipStreamWaitEvent(nullptr, event, 0));
        }
        check(hipStreamSynchronize(nullptr));
      }
      check(hipEventDestroy(event));
    });
  }
  for (int id = 0; id < kStreamThreads; ++id) {
    threads.emplace_back([&, id]() {
      float* threadData = data + id * kNumThreadsPerBlock;
      for (int i = 0; running(); ++i) {
        hipStream_t stream{};
        if (!check(hipStreamCreate(&stream))) {
          break;
        }
        shortWork<<<1, kNumThreadsPerBlock, 0, stream>>>(threadData,
                                                         100 + (i * 7 + id * 13) % 50 * 20);
        check(hipGetLastError());
        check(hipStreamDestroy(stream));
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  HIP_CHECK(error.load());
  HIP_CHECK(hipFree(data));
}
}  // namespace hipStreamDestroyTests
