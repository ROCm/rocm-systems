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

namespace {

constexpr int kDeviceId = 0;
constexpr int kSymbolValue = 42;
constexpr int kKernelValue = 7;

__device__ int deviceSymbol;

__global__ void storeValue(int* output) { *output = kKernelValue; }

void check(hipError_t status, const char* operation) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s (%d)\n", operation, hipGetErrorString(status), status);
    std::fflush(stderr);
    // The other thread may still be in HIP, so skip runtime teardown on failure.
    std::_Exit(EXIT_FAILURE);
  }
}

}  // namespace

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

  check(hipSetDevice(kDeviceId), "launcher hipSetDevice");
  int* output{};
  check(hipMalloc(&output, sizeof(*output)), "hipMalloc");
  check(hipMemset(output, 0, sizeof(*output)), "hipMemset");
  hipStream_t stream{};
  check(hipStreamCreateWithFlags(&stream, hipStreamDefault), "hipStreamCreateWithFlags");

  std::promise<void> copyReady;
  auto copyReadyFuture = copyReady.get_future();
  std::thread copy([&] {
    check(hipSetDevice(kDeviceId), "copy worker hipSetDevice");
    copyReady.set_value();
    check(hipMemcpyToSymbol(HIP_SYMBOL(deviceSymbol), &kSymbolValue, sizeof(kSymbolValue)),
          "hipMemcpyToSymbol");
  });
  copyReadyFuture.get();
  // A sleep can round the entire delay sweep to the same timer tick.
  const auto launchAt = std::chrono::steady_clock::now() + std::chrono::microseconds(launchDelayUs);
  while (std::chrono::steady_clock::now() < launchAt) {
    std::this_thread::yield();
  }

  storeValue<<<1, 1, 0, stream>>>(output);
  check(hipGetLastError(), "storeValue launch");
  copy.join();
  check(hipDeviceSynchronize(), "hipDeviceSynchronize");
  check(hipStreamDestroy(stream), "hipStreamDestroy");

  int kernelValue{};
  check(hipMemcpy(&kernelValue, output, sizeof(kernelValue), hipMemcpyDeviceToHost), "hipMemcpy");
  int symbolValue{};
  check(hipMemcpyFromSymbol(&symbolValue, HIP_SYMBOL(deviceSymbol), sizeof(symbolValue)),
        "hipMemcpyFromSymbol");
  check(hipFree(output), "hipFree");

  if (kernelValue != kKernelValue || symbolValue != kSymbolValue) {
    std::fprintf(stderr, "Kernel: got %d, expected %d; symbol: got %d, expected %d.\n", kernelValue,
                 kKernelValue, symbolValue, kSymbolValue);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
