/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <vector>

namespace {
constexpr size_t kOneMb = size_t{1} << 20;
constexpr size_t kThreads = 256;

// Touch every byte of the allocation so physical pages are committed and
// real OOM is detectable on all platforms.
__global__ void touchAlloc(char* ptr, char val, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ptr[i] = val;
}

// Allocates in chunks and touches every byte via GPU kernel until the
// allocator or a submission fails, or cap bytes are held.
// Asserts that the exit error is hipErrorOutOfMemory or hipSuccess only —
// never hipErrorLaunchFailure (719) or any other sticky device error.
void exhaustNoLaunchFailure(bool host, size_t chunk, size_t cap) {
  if (isQuickLevel()) HIP_SKIP_TEST("Exhausts GPU memory; not run at level_0");

  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, device));
  if (!prop.integrated) HIP_SKIP_TEST("APU only: dGPU may spill beyond dedicated VRAM");

  std::vector<void*> held;
  size_t heldBytes = 0;
  hipError_t err = hipSuccess;

  while (heldBytes < cap) {
    void* ptr = nullptr;
    err = host ? hipHostMalloc(&ptr, chunk, hipHostMallocMapped)
               : hipMalloc(&ptr, chunk);
    if (err != hipSuccess) break;
    held.push_back(ptr);
    heldBytes += chunk;

    char* devPtr = nullptr;
    if (host) {
      HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&devPtr), ptr, 0));
    } else {
      devPtr = static_cast<char*>(ptr);
    }

    const size_t blocks = (chunk + kThreads - 1) / kThreads;
    touchAlloc<<<blocks, kThreads>>>(devPtr, static_cast<char>(held.size() & 0xff), chunk);
    err = hipDeviceSynchronize();
    if (err != hipSuccess) break;
  }

  INFO("Held " << held.size() << " x " << (chunk / kOneMb)
               << " MiB, exit: " << hipGetErrorName(err));

  // OOM (clean exhaustion) or Success (cap reached) are both acceptable.
  // Anything else — especially hipErrorLaunchFailure (719) — is a failure.
  REQUIRE((err == hipErrorOutOfMemory || err == hipSuccess));

  for (void* ptr : held)
    host ? static_cast<void>(hipHostFree(ptr)) : static_cast<void>(hipFree(ptr));
}
}  // namespace

/**
 * Test Description
 * ------------------------
 * - APU only. Allocates device memory in chunks and touches every byte via GPU
 *   kernel after each allocation. Validates that the loop exits with
 *   hipErrorOutOfMemory or hipSuccess — never hipErrorLaunchFailure (719).
 *   On Windows APU without the PAL fix, 719 appears and this test fails.
 * Test source
 * ------------------------
 * - stress/memory/hipMemOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipMalloc_Exhaust_NoLaunchFailure) {
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  exhaustNoLaunchFailure(false,
                         GENERATE(kOneMb, 32 * kOneMb, 64 * kOneMb, 256 * kOneMb,
                                  size_t{1} << 30),
                         totalMem + (size_t{4} << 30));
}

/**
 * Test Description
 * ------------------------
 * - APU only. Allocates mapped host memory in chunks and touches every byte via
 *   GPU kernel after each allocation. Validates that the loop exits with
 *   hipErrorOutOfMemory or hipSuccess — never hipErrorLaunchFailure (719).
 *   The 1 MiB step exercises the suballocator. On Windows APU without the PAL
 *   fix, 719 appears and this test fails.
 * Test source
 * ------------------------
 * - stress/memory/hipMemOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipHostMalloc_Exhaust_NoLaunchFailure) {
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  exhaustNoLaunchFailure(true,
                         GENERATE(kOneMb, 32 * kOneMb, 64 * kOneMb, 256 * kOneMb,
                                  size_t{1} << 30),
                         totalMem + (size_t{4} << 30));
}
