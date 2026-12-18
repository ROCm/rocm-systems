/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <cstdlib>
#include <vector>

// An image forced into system memory must still allocate above 4GB-16MB. PAL infers
// the image is CPU visible when every preferred heap is, and the kernel refuses a lockable system
// memory allocation past that size. Needs REMOTE_ALLOC=1 to place the array in system memory.
HIP_TEST_CASE(Stress_hipMallocArray_SysMemAboveMdlLimit) {
  constexpr size_t kWidth = 16384;  // 16384 x 16384 float4 = 4 GiB, just over the limit
  constexpr size_t kHeight = 16384;
  constexpr size_t kRowBytes = kWidth * sizeof(float4);

  // Without REMOTE_ALLOC the array lands in the carve-out and the system memory path is untested.
  const char* remoteAlloc = std::getenv("REMOTE_ALLOC");
  if ((remoteAlloc == nullptr) || (remoteAlloc[0] != '1')) {
    HIP_SKIP_TEST("REMOTE_ALLOC=1 is required to place the array in system memory.");
  }

  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  if (props.integrated == 0) {
    HIP_SKIP_TEST("carve-out downgrade only applies to integrated GPUs.");
  }

  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  if (freeMem < kRowBytes * kHeight) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }

  hipArray_t array{nullptr};
  hipChannelFormatDesc desc = hipCreateChannelDesc<float4>();
  HIP_CHECK(hipMallocArray(&array, &desc, kWidth, kHeight, 0));
  REQUIRE(array != nullptr);

  // Allocation alone does not prove the array is usable without a CPU mapping, so round-trip a row.
  std::vector<char> out(kRowBytes, 0x5A), back(kRowBytes, 0);
  HIP_CHECK(hipMemcpy2DToArray(array, 0, kHeight - 1, out.data(), kRowBytes, kRowBytes, 1,
                               hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy2DFromArray(back.data(), kRowBytes, array, 0, kHeight - 1, kRowBytes, 1,
                                 hipMemcpyDeviceToHost));
  REQUIRE(back == out);

  HIP_CHECK(hipFreeArray(array));
}
