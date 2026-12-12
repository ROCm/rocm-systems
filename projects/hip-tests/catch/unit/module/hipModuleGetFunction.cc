/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_module_common.hh"

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>

HIP_TEST_CASE(Unit_hipModuleGetFunction_Positive_Basic) {
  auto mg = ModuleGuard::InitModule("get_function_module.code");
  hipFunction_t kernel = nullptr;
  HIP_CHECK(hipModuleGetFunction(&kernel, mg.module(), "GlobalKernel"));
  REQUIRE(kernel != nullptr);
}

HIP_TEST_CASE(Unit_hipModuleGetFunction_Negative_Parameters) {
  auto mg = ModuleGuard::InitModule("get_function_module.code");
  hipFunction_t kernel = nullptr;

  SECTION("function == nullptr") {
    HIP_CHECK_ERROR(hipModuleGetFunction(nullptr, mg.module(), "GlobalKernel"),
                    hipErrorInvalidValue);
  }

// Disabled on AMD due to defect - EXSWHTEC-154
#if HT_NVIDIA
  SECTION("module == nullptr") {
    HIP_CHECK_ERROR(hipModuleGetFunction(&kernel, nullptr, "GlobalKernel"),
                    hipErrorInvalidResourceHandle);
  }
#endif

  SECTION("kname == nullptr") {
    HIP_CHECK_ERROR(hipModuleGetFunction(&kernel, mg.module(), nullptr), hipErrorInvalidValue);
  }

// Disabled on AMD due to defect - EXSWHTEC-155
#if HT_NVIDIA
  SECTION("kname == empty string") {
    HIP_CHECK_ERROR(hipModuleGetFunction(&kernel, mg.module(), ""), hipErrorInvalidValue);
  }
#endif

  SECTION("kname == non existent kernel") {
    HIP_CHECK_ERROR(hipModuleGetFunction(&kernel, mg.module(), "NonExistentKernel"),
                    hipErrorNotFound);
  }

  SECTION("kname == __device__ kernel") {
    HIP_CHECK_ERROR(hipModuleGetFunction(&kernel, mg.module(), "DeviceKernel"), hipErrorNotFound);
  }
}

// Test description: A kernel name the module doesn't have is an expected lookup result, not a
// sticky error: hipModuleGetFunction returns hipErrorNotFound, but hipGetLastError stays
// hipSuccess, as in CUDA.
HIP_TEST_CASE(Unit_hipModuleGetFunction_NotFound_KeepsLastErrorClear) {
  auto mg = ModuleGuard::InitModule("get_function_module.code");
  hipFunction_t kernel = nullptr;
  HIP_CHECK(hipGetLastError());

  HIP_CHECK_ERROR(hipModuleGetFunction(&kernel, mg.module(), "NonExistentKernel"),
                  hipErrorNotFound);
#if HT_AMD
  // The per-call error still reports the failure.
  HIP_CHECK_ERROR(hipExtGetLastError(), hipErrorNotFound);
#endif
  HIP_CHECK(hipPeekAtLastError());
  HIP_CHECK(hipGetLastError());
}

// hipModuleGetFunction queries the supplied module, not the current device. Switching devices must
// not change the function handle returned for that module.
HIP_TEST_CASE(Unit_hipModuleGetFunction_DiffDevice) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  int original_device = 0;
  HIP_CHECK(hipGetDevice(&original_device));
  HIP_CHECK(hipSetDevice((original_device + 1) % device_count));
  auto mg = ModuleGuard::InitModule("get_function_module.code");
  hipFunction_t load_device_kernel = nullptr;
  HIP_CHECK(hipModuleGetFunction(&load_device_kernel, mg.module(), "GlobalKernel"));
  REQUIRE(load_device_kernel != nullptr);

  HIP_CHECK(hipSetDevice(original_device));
  hipFunction_t other_device_kernel = nullptr;
  HIP_CHECK(hipModuleGetFunction(&other_device_kernel, mg.module(), "GlobalKernel"));
  REQUIRE(other_device_kernel == load_device_kernel);
}
