/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <cstdlib>
#include <vector>

namespace {
constexpr size_t kOneMb = size_t{1} << 20;

enum class Kind { Device, Host, Registered };

hipError_t allocate(Kind kind, void** ptr, size_t size) {
  switch (kind) {
    case Kind::Device:
      return hipMalloc(ptr, size);
    case Kind::Host:
      return hipHostMalloc(ptr, size, hipHostMallocMapped);
    default: {
      void* host = std::malloc(size);
      if (host == nullptr) {
        return hipErrorOutOfMemory;
      }
      hipError_t err = hipHostRegister(host, size, hipHostRegisterMapped);
      if (err != hipSuccess) {
        std::free(host);
        return err;
      }
      *ptr = host;
      return hipSuccess;
    }
  }
}

hipError_t release(Kind kind, void* ptr) {
  switch (kind) {
    case Kind::Device:
      return hipFree(ptr);
    case Kind::Host:
      return hipHostFree(ptr);
    default: {
      hipError_t err = hipHostUnregister(ptr);
      std::free(ptr);
      return err;
    }
  }
}

void overCommitReturnsOutOfMemory(Kind kind, size_t chunk, bool fillCache = false) {
#ifndef _WIN32
  HIP_SKIP_TEST("Windows APU only");
#else
  if (isQuickLevel()) {
    HIP_SKIP_TEST("Exhausts GPU memory; not run at level_0");
  }
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, device));
  if (!prop.integrated) {
    HIP_SKIP_TEST("dGPU --- APU over-commit test does not apply");
  }
  if (fillCache) {
    std::vector<void*> cached;
    for (int i = 0; i < 6; ++i) {
      void* ptr = nullptr;
      HIP_CHECK(hipMalloc(&ptr, 128 * kOneMb));
      cached.push_back(ptr);
    }
    for (void* ptr : cached) {
      HIP_CHECK(hipFree(ptr));
    }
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
  REQUIRE(err == (kind == Kind::Registered ? hipErrorInvalidValue : hipErrorOutOfMemory));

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

/**
 * Test Description
 * ------------------------
 * - Windows APU only. Registers malloc'd host memory with hipHostRegister in fixed steps until
 *   registration fails, running GPU work after each step. Registration must fail (HIP reports
 *   any registration failure as hipErrorInvalidValue) instead of a later GPU operation failing,
 *   and the process must still run GPU work and register memory after the memory is
 *   unregistered.
 * Test source
 * ------------------------
 * - stress/memory/hipMemApuOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipHostRegister_APU_OverCommit_ReturnsOutOfMemory) {
  overCommitReturnsOutOfMemory(Kind::Registered, GENERATE(256 * kOneMb, 16 * kOneMb));
}

/**
 * Test Description
 * ------------------------
 * - Windows APU only. Allocates and frees device buffers first, so the runtime keeps freed
 *   memory resident in its resource cache, then allocates device or mapped host memory in
 *   steps that cannot reuse the cached buffers until allocation fails. The allocation must
 *   fail with hipErrorOutOfMemory instead of a later GPU operation failing, and the process
 *   must still run GPU work and allocate after the memory is freed.
 * Test source
 * ------------------------
 * - stress/memory/hipMemApuOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipMalloc_APU_OverCommit_CachedMemory_ReturnsOutOfMemory) {
  overCommitReturnsOutOfMemory(GENERATE(Kind::Device, Kind::Host), 256 * kOneMb, true);
}
