/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Built only for gfx900 and gfx906 (see CMakeLists.txt), so on other GPUs its fat binary has no
// code object for the device.

#include <hip/hip_runtime.h>
#include <iostream>

// Exit codes, also used by Unit_FatBin_NoCompatibleCodeObject_StaticKernel
constexpr int kPassed = 0;
constexpr int kFailed = 1;

__device__ int device_var = 1;
__global__ void Kernel() { device_var = 2; }

int main() {
  const auto* kernel = reinterpret_cast<const void*>(Kernel);
  hipFuncAttributes first_attr{};
  const hipError_t expected_status = hipFuncGetAttributes(&first_attr, kernel);
  std::cout << "First lookup: " << hipGetErrorName(expected_status) << std::endl;
  if (expected_status != hipErrorInvalidImage && expected_status != hipErrorNoBinaryForGpu) {
    return kFailed;
  }
  (void)hipGetLastError();

  // Retry both lookups to catch a failed extraction leaving a partially initialized module.
  constexpr int kLookupAttempts = 2;
  for (int attempt = 0; attempt < kLookupAttempts; ++attempt) {
    hipFuncAttributes attr{};
    const hipError_t attr_status = hipFuncGetAttributes(&attr, kernel);
    std::cout << "hipFuncGetAttributes: " << hipGetErrorName(attr_status) << std::endl;
    if (attr_status != expected_status) {
      return kFailed;
    }
    (void)hipGetLastError();

    void* ptr = nullptr;
    const hipError_t symbol_status = hipGetSymbolAddress(&ptr, HIP_SYMBOL(device_var));
    std::cout << "hipGetSymbolAddress: " << hipGetErrorName(symbol_status) << std::endl;
    if (symbol_status != expected_status) {
      return kFailed;
    }
    (void)hipGetLastError();
  }

  const hipError_t launch_status = hipLaunchKernel(kernel, dim3(1), dim3(1), nullptr, 0, nullptr);
  std::cout << "hipLaunchKernel: " << hipGetErrorName(launch_status) << std::endl;
  if (launch_status != expected_status) {
    return kFailed;
  }
  return kPassed;
}
