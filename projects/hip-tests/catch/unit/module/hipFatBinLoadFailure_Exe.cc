/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

namespace {

__device__ int deviceValue;
__global__ void setValue() { deviceValue = 1; }

thread_local bool countLoads = false;
thread_local unsigned loadAttempts = 0;

}  // namespace

// Only the first load per device fails. A retry would get a valid reader.
extern "C" __attribute__((visibility("default"))) hsa_status_t
hsa_executable_load_agent_code_object(hsa_executable_t executable, hsa_agent_t agent,
                                      hsa_code_object_reader_t reader, const char* options,
                                      hsa_loaded_code_object_t* object) {
  using Load = decltype(&hsa_executable_load_agent_code_object);
  static const auto load =
      reinterpret_cast<Load>(dlsym(RTLD_NEXT, "hsa_executable_load_agent_code_object"));
  if (load == nullptr) {
    std::fprintf(stderr, "Cannot resolve ROCr loader: %s\n", dlerror());
    std::exit(EXIT_FAILURE);
  }
  if (countLoads && ++loadAttempts == 1) {
    reader = {};
  }
  return load(executable, agent, reader, options, object);
}

int main() {
  int deviceCount{};
  if (const auto status = hipGetDeviceCount(&deviceCount); status != hipSuccess) {
    std::fprintf(stderr, "hipGetDeviceCount: %s\n", hipGetErrorName(status));
    return EXIT_FAILURE;
  }

  const auto* kernel = reinterpret_cast<const void*>(setValue);
  bool tested = false;
  for (int device = 0; device < deviceCount; ++device) {
    if (const auto status = hipSetDevice(device); status != hipSuccess) {
      std::fprintf(stderr, "hipSetDevice(%d): %s\n", device, hipGetErrorName(status));
      return EXIT_FAILURE;
    }

    loadAttempts = 0;
    countLoads = true;
    hipFuncAttributes attr{};
    const auto first = hipFuncGetAttributes(&attr, kernel);
    (void)hipGetLastError();
    // A visible GPU may have no compatible image even when another GPU does.
    if (first == hipErrorInvalidKernelFile && loadAttempts == 0) {
      countLoads = false;
      continue;
    }

    void* ptr = nullptr;
    const auto symbolStatus = hipGetSymbolAddress(&ptr, HIP_SYMBOL(deviceValue));
    (void)hipGetLastError();
    const auto retry = hipFuncGetAttributes(&attr, kernel);
    (void)hipGetLastError();
    countLoads = false;
    if (first != hipErrorNoBinaryForGpu || symbolStatus != first || retry != first ||
        loadAttempts != 1) {
      std::fprintf(stderr, "Device %d: first=%s, symbol=%s, retry=%s, loads=%u\n", device,
                   hipGetErrorName(first), hipGetErrorName(symbolStatus), hipGetErrorName(retry),
                   loadAttempts);
      return EXIT_FAILURE;
    }
    tested = true;
  }
  if (!tested) {
    std::fprintf(stderr, "No device reached the ROCr loader\n");
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
