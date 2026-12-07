/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <vector>

namespace {
constexpr size_t kOneMb = size_t{1} << 20;

enum class Kind { Device, Host };

hipError_t allocate(Kind kind, void** ptr, size_t size) {
  return kind == Kind::Device ? hipMalloc(ptr, size)
                              : hipHostMalloc(ptr, size, hipHostMallocMapped);
}

hipError_t release(Kind kind, void* ptr) {
  return kind == Kind::Device ? hipFree(ptr) : hipHostFree(ptr);
}

void overCommitReturnsOutOfMemory(Kind kind, size_t chunk) {
#ifndef _WIN32
  HIP_SKIP_TEST("Windows APU only");
#else
  if (isQuickLevel()) {
    HIP_SKIP_TEST("Exhausts GPU memory; not run at level_0");
  }
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  if (!prop.integrated) {
    HIP_SKIP_TEST("dGPU --- APU over-commit test does not apply");
  }
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));

  char* probe = nullptr;
  HIP_CHECK(hipMalloc(&probe, kOneMb));
  std::vector<void*> buffers;
  hipError_t err = hipSuccess;
  for (size_t i = 0; i <= totalMem / chunk; ++i) {
    void* ptr = nullptr;
    err = allocate(kind, &ptr, chunk);
    if (err != hipSuccess) {
      break;
    }
    buffers.push_back(ptr);
    HIP_CHECK(hipMemset(probe, static_cast<int>(i & 0xff), kOneMb));
    HIP_CHECK(hipDeviceSynchronize());
  }
  (void)hipGetLastError();
  INFO("Allocated " << buffers.size() << " x " << chunk << " bytes, last error " << err);

  HIP_CHECK(hipMemset(probe, 0x5a, kOneMb));
  HIP_CHECK(hipDeviceSynchronize());
  for (void* ptr : buffers) {
    HIP_CHECK(release(kind, ptr));
  }
  HIP_CHECK(hipFree(probe));
  REQUIRE(err == hipErrorOutOfMemory);

  void* retry = nullptr;
  HIP_CHECK(allocate(kind, &retry, chunk));
  HIP_CHECK(hipMemset(retry, 0, chunk));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(release(kind, retry));
#endif
}
}  // namespace

/**
 * Test Description
 * ------------------------
 * - Windows APU only. Allocates device memory in fixed steps until hipMalloc fails, running
 *   GPU work after each allocation. The allocation must fail with hipErrorOutOfMemory instead
 *   of a later GPU operation failing, and the process must still run GPU work and allocate
 *   after the memory is freed.
 * Test source
 * ------------------------
 * - stress/memory/hipMemApuOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipMalloc_APU_OverCommit_ReturnsOutOfMemory) {
  overCommitReturnsOutOfMemory(Kind::Device, GENERATE(256 * kOneMb, 16 * kOneMb));
}

/**
 * Test Description
 * ------------------------
 * - Windows APU only. Allocates mapped host memory in fixed steps until hipHostMalloc fails,
 *   running GPU work after each allocation. The allocation must fail with hipErrorOutOfMemory
 *   instead of a later GPU operation failing, and the process must still run GPU work and
 *   allocate after the memory is freed. The 1 MiB step uses the suballocator.
 * Test source
 * ------------------------
 * - stress/memory/hipMemApuOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipHostMalloc_APU_OverCommit_ReturnsOutOfMemory) {
  overCommitReturnsOutOfMemory(Kind::Host, GENERATE(256 * kOneMb, kOneMb));
}
