/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <thread>

#define HIP_CHECK(error)                                                                           \
  do {                                                                                             \
    const hipError_t localError = (error);                                                         \
    if (localError != hipSuccess) {                                                                \
      std::fprintf(stderr, "error: '%s' (%d) from %s at %s:%d\n", hipGetErrorString(localError),   \
                   localError, #error, __FILE__, __LINE__);                                        \
      std::fflush(stderr);                                                                         \
      std::_Exit(EXIT_FAILURE);                                                                    \
    }                                                                                              \
  } while (0)

namespace {

constexpr int kDeviceId = 0;
constexpr int kSymbolValue = 42;
constexpr int kKernelValue = 7;

__device__ int deviceSymbol;

__global__ void storeValue(int* output) { *output = kKernelValue; }

}  // namespace

// When two host threads first use the same module on a device, hipMemcpyToSymbol can
// race with a kernel launch. Both operations must succeed and produce the expected values.
int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Expected a launch delay in microseconds.\n");
    return EXIT_FAILURE;
  }
  char* end{};
  errno = 0;
  const long launchDelayUs = std::strtol(argv[1], &end, 10);
  if (end == argv[1] || *end != '\0' || errno == ERANGE || launchDelayUs < 0) {
    std::fprintf(stderr, "Invalid launch delay: '%s'.\n", argv[1]);
    return EXIT_FAILURE;
  }

  HIP_CHECK(hipSetDevice(kDeviceId));
  int* output{};
  HIP_CHECK(hipMalloc(&output, sizeof(*output)));
  HIP_CHECK(hipMemset(output, 0, sizeof(*output)));
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamDefault));

  // Start the clock just before the copy, after the worker has selected its device.
  // If the launcher wakes up late, it should wait only for the remaining delay.
  using Clock = std::chrono::steady_clock;
  std::promise<Clock::time_point> copyStart;
  auto copyStartFuture = copyStart.get_future();
  std::thread copy([&] {
    HIP_CHECK(hipSetDevice(kDeviceId));
    copyStart.set_value(Clock::now());
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(deviceSymbol), &kSymbolValue, sizeof(kSymbolValue)));
  });

  const auto launchAt = copyStartFuture.get() + std::chrono::microseconds(launchDelayUs);
  while (Clock::now() < launchAt) {
    std::this_thread::yield();
  }

  storeValue<<<1, 1, 0, stream>>>(output);
  HIP_CHECK(hipGetLastError());
  copy.join();
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipStreamDestroy(stream));

  int kernelValue{};
  HIP_CHECK(hipMemcpy(&kernelValue, output, sizeof(kernelValue), hipMemcpyDeviceToHost));
  int symbolValue{};
  HIP_CHECK(hipMemcpyFromSymbol(&symbolValue, HIP_SYMBOL(deviceSymbol), sizeof(symbolValue)));
  HIP_CHECK(hipFree(output));

  if (kernelValue != kKernelValue || symbolValue != kSymbolValue) {
    std::fprintf(stderr, "Kernel: got %d, expected %d; symbol: got %d, expected %d.\n", kernelValue,
                 kKernelValue, symbolValue, kSymbolValue);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
