/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */
#include "execution_control_common.hh"

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>
#include <resource_guards.hh>
#include <utils.hh>

namespace {
__global__ void mark_last_block(int* flag) {
  if (blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1 && blockIdx.z == gridDim.z - 1) {
    *flag = 1;
  }
}

// Launches a grid and checks that its last workgroup ran.
void LaunchAndCheckLastBlock(const dim3 grid) {
  LinearAllocGuard<int> flag_dev(LinearAllocs::hipMalloc, sizeof(int));
  HIP_CHECK(hipMemset(flag_dev.ptr(), 0, sizeof(int)));
  int* flag_ptr = flag_dev.ptr();
  void* kernel_args[1] = {&flag_ptr};
  HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(mark_last_block), grid, dim3{1, 1, 1},
                            kernel_args, 0, nullptr));
  int flag = 0;
  HIP_CHECK(hipMemcpy(&flag, flag_dev.ptr(), sizeof(flag), hipMemcpyDefault));
  REQUIRE(flag == 1);
}
}  // namespace

HIP_TEST_CASE(Unit_hipLaunchKernel_Positive_Basic) {
  SECTION("Kernel with no arguments") {
    HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, 1},
                              nullptr, 0, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
  }

  SECTION("Kernel with arguments using kernelParams") {
    LinearAllocGuard<int> result_dev(LinearAllocs::hipMalloc, sizeof(int));
    HIP_CHECK(hipMemset(result_dev.ptr(), 0, sizeof(*result_dev.ptr())));
    int* result_ptr = result_dev.ptr();
    void* kernel_args[1] = {&result_ptr};
    HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel_42), dim3{1, 1, 1}, dim3{1, 1, 1},
                              kernel_args, 0, nullptr));
    int result = 0;
    HIP_CHECK(hipMemcpy(&result, result_dev.ptr(), sizeof(result), hipMemcpyDefault));
    REQUIRE(result == 42);
  }
}

// Verifies a kernel launch returns before the kernel has run.
//
// AMD only because StreamGate uses HIP exclusive APIs
#if HT_AMD
HIP_TEST_CASE(Unit_hipLaunchKernel_Positive_Synchronization_Behavior) {
  CHECK_STREAM_WAIT_VALUE_SUPPORT

  HipTest::StreamGate gate{nullptr};
  hipStream_t kernel_stream{nullptr};

  HIP_CHECK(gate.gate());
  REQUIRE(gate.is_blocked());

  HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, 1}, nullptr,
                            0, kernel_stream));
  const hipError_t query_while_gated = hipStreamQuery(kernel_stream);

  gate.release();
  HIP_CHECK(hipDeviceSynchronize());

  REQUIRE(query_while_gated == hipErrorNotReady);
  REQUIRE(hipStreamQuery(kernel_stream) == hipSuccess);
}
#endif  // HT_AMD

HIP_TEST_CASE(Unit_hipLaunchKernel_Positive_Parameters) {
  SECTION("blockDim.x == maxBlockDimX") {
    const unsigned int x = GetDeviceAttribute(hipDeviceAttributeMaxBlockDimX, 0);
    HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{x, 1, 1},
                              nullptr, 0, nullptr));
  }

  SECTION("blockDim.y == maxBlockDimY") {
    const unsigned int y = GetDeviceAttribute(hipDeviceAttributeMaxBlockDimY, 0);
    HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{y, 1, 1},
                              nullptr, 0, nullptr));
  }

  SECTION("blockDim.z == maxBlockDimZ") {
    const unsigned int z = GetDeviceAttribute(hipDeviceAttributeMaxBlockDimZ, 0);
    HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{z, 1, 1},
                              nullptr, 0, nullptr));
  }

  // gfx12 has 16 bits for the workgroup id in Y/Z: 65536 workgroups is the largest valid grid.
  if (IsGfx12()) {
    SECTION("gfx12: gridDim.y == 65536") { LaunchAndCheckLastBlock(dim3{1, 65536, 1}); }
    SECTION("gfx12: gridDim.z == 65536") { LaunchAndCheckLastBlock(dim3{1, 1, 65536}); }
  }
}

HIP_TEST_CASE(Unit_hipLaunchKernel_Negative_Parameters) {
  SECTION("f == nullptr") {
    HIP_CHECK_ERROR(hipLaunchKernel(nullptr, dim3{1, 1, 1}, dim3{1, 1, 1}, nullptr, 0, nullptr),
                    hipErrorInvalidDeviceFunction);
  }

  SECTION("f is not a kernel") {
    static int not_a_kernel = 0;
    HIP_CHECK_ERROR(hipLaunchKernel(&not_a_kernel, dim3{1, 1, 1}, dim3{1, 1, 1}, nullptr, 0,
                                    nullptr),
                    hipErrorInvalidDeviceFunction);
  }

  SECTION("gridDim.x == 0") {
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{0, 1, 1}, dim3{1, 1, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("gridDim.y == 0") {
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 0, 1}, dim3{1, 1, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("gridDim.z == 0") {
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 0}, dim3{1, 1, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  // gfx12 has 16 bits for the workgroup id in Y/Z; larger grids must not launch silently truncated.
  if (IsGfx12()) {
    SECTION("gfx12: gridDim.y == 65537") {
      HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 65537, 1},
                                      dim3{1, 1, 1}, nullptr, 0, nullptr),
                      hipErrorInvalidConfiguration);
      (void)hipGetLastError();
    }
    SECTION("gfx12: gridDim.z == 65537") {
      HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 65537},
                                      dim3{1, 1, 1}, nullptr, 0, nullptr),
                      hipErrorInvalidConfiguration);
      (void)hipGetLastError();
    }
  }

  SECTION("blockDim.x == 0") {
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{0, 1, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("blockDim.y == 0") {
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 0, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("blockDim.z == 0") {
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, 0},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("blockDim.x > maxBlockDimX") {
    const unsigned int x = GetDeviceAttribute(hipDeviceAttributeMaxBlockDimX, 0) + 1u;
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{x, 1, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("blockDim.y > maxBlockDimY") {
    const unsigned int y = GetDeviceAttribute(hipDeviceAttributeMaxBlockDimY, 0) + 1u;
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, y, 1},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("blockDim.z > maxBlockDimZ") {
    const unsigned int z = GetDeviceAttribute(hipDeviceAttributeMaxBlockDimZ, 0) + 1u;
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, z},
                                    nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("blockDim.x * blockDim.y * blockDim.z > maxThreadsPerBlock") {
    const unsigned int max = GetDeviceAttribute(hipDeviceAttributeMaxThreadsPerBlock, 0);
    const unsigned int dim = std::ceil(std::cbrt(max));
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1},
                                    dim3{dim, dim, dim}, nullptr, 0, nullptr),
                    hipErrorInvalidConfiguration);
  }

  SECTION("sharedMemBytes > maxSharedMemoryPerBlock") {
    const unsigned int max = GetDeviceAttribute(hipDeviceAttributeMaxSharedMemoryPerBlock, 0) + 1u;
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, 1},
                                    nullptr, max, nullptr),
                    hipErrorInvalidValue);
  }

#if HT_AMD
  SECTION("Invalid stream") {
    hipStream_t stream = reinterpret_cast<hipStream_t>(0xDEADBEEF);
    HIP_CHECK_ERROR(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, 1},
                                    nullptr, 0, stream),
                    hipErrorInvalidValue);
  }
#endif
}

HIP_TEST_CASE(Unit_hipLaunchKernel_Verify_Capture) {
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  GENERATE_CAPTURE();
  BEGIN_CAPTURE(stream);
  HIP_CHECK(hipLaunchKernel(reinterpret_cast<void*>(kernel), dim3{1, 1, 1}, dim3{1, 1, 1}, nullptr,
                            0, stream));
  END_CAPTURE(stream);

  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipStreamDestroy(stream));
}
