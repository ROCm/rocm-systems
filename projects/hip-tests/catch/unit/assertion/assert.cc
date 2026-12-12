/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// This translation unit tests device assertions even in Release builds.
// Undefine NDEBUG before the HIP headers choose their assert implementation.
#undef NDEBUG

#include <cstdlib>
#include <hip_test_common.hh>
#include <csetjmp>
#include <csignal>
#include "hip/hip_runtime_api.h"
#include "hip_test_context.hh"

/**
 * @addtogroup assert assert
 * @{
 * @ingroup DeviceLanguageTest
 * `void assert(int expression)` -
 * Stops the kernel execution if expression is equal to zero.
 */

__global__ void AssertPassKernel(int* x) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  *x = tid;
  // expected always to be true
  assert(tid >= 0);
}

__global__ void AssertFailKernel(int* x) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  *x = tid;
  // expected to fail for the even thread indices
  assert(tid % 2 == 1);
}

bool isAbortOnErrorEnabled() {
  std::string abort_on_error_env = TestContext::getEnvVar("HIP_SKIP_ABORT_ON_GPU_ERROR");

  if (!abort_on_error_env.empty()) {
    try {
      return !std::stoi(abort_on_error_env);
    } catch (const std::invalid_argument&) {
      return true;
    } catch (const std::out_of_range&) {
      return true;
    }
  }
  return false;
}

/**
 * Test Description
 * ------------------------
 *  - Launches kernels with asserts that have an expression equal to 1.
 *  - Expects that SIGABRT is not raised and kernels have executed successfully.
 * Test source
 * ------------------------
 *  - unit/assertion/assert.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_Assert_Positive_Basic_KernelPass) {

#if HT_AMD
  if (isAbortOnErrorEnabled()) {
    HIP_SKIP_TEST("Test incompatible with aborts enabled through HIP_SKIP_ABORT_ON_GPU_ERROR.");
  }
#endif

  const int num_blocks = 2;
  const int num_threads = 16;
  int* d_a;
  HIP_CHECK(hipMalloc(&d_a, sizeof(int)));

  AssertPassKernel<<<num_blocks, num_threads, 0, 0>>>(d_a);

  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipFree(d_a));
}

/**
 * Test Description
 * ------------------------
 *  - Launches kernels with asserts that have an expression equal to 0.
 *  - Test is skipped on AMD if HIP_SKIP_ABORT_ON_GPU_ERROR=0 to avoid call to std::abort() which
 * cannot safely be handled by the test.
 *  - Expects that `hipErrorAssert` is returned from `hipDeviceSynchronize` on NVIDIA.
 *  - Expects that `hipErrorLaunchFailure` is returned from `hipDeviceSynchronize` on AMD. HSA error
 * codes don't have enough granularity to distinguish between assertions and other failures.
 * Test source
 * ------------------------
 *  - unit/assertion/assert.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_Assert_Positive_Basic_KernelFail) {

#if HT_AMD
  if (isAbortOnErrorEnabled()) {
    HIP_SKIP_TEST("Test incompatible with aborts enabled through HIP_SKIP_ABORT_ON_GPU_ERROR.");
  }
#endif

  // ROCclr aborts on GPU exceptions when core dumps are enabled, even if
  // HIP_SKIP_ABORT_ON_GPU_ERROR allows the error to be returned to the caller.
  DISABLE_CORE_DUMPS();

  const int num_blocks = 2;
  const int num_threads = 16;
  int* d_a;
  HIP_CHECK(hipMalloc(&d_a, sizeof(int)));

  AssertFailKernel<<<num_blocks, num_threads, 0, 0>>>(d_a);

#if HT_AMD
  HIP_CHECK_ERROR(hipDeviceSynchronize(), hipErrorLaunchFailure);
  HIP_CHECK_ERROR(hipFree(d_a), hipErrorLaunchFailure);
#else
  HIP_CHECK_ERROR(hipDeviceSynchronize(), hipErrorAssert);
  HIP_CHECK_ERROR(hipFree(d_a), hipErrorAssert);
#endif

  RESTORE_CORE_DUMPS();
}

/**
 * End doxygen group DeviceLanguageTest.
 * @}
 */
