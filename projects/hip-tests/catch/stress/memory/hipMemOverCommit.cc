/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Memory exhaustion stress tests.
//
// When GPU memory is exhausted, HIP must return hipErrorOutOfMemory from the
// allocator before any GPU submission fails. On Windows APU without the fix,
// allocation succeeds past the memory limit and the next GPU submission fails
// with STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE (hipErrorLaunchFailure, 719)
// which then sticks for the lifetime of the process. The test reproduces this
// and validates that the error at loop exit is hipErrorOutOfMemory.

#include <hip_test_common.hh>

#include <vector>

namespace {
constexpr size_t kOneMb = size_t{1} << 20;

// Touch one byte of the allocation so the GPU actually accesses it.
__global__ void touchAlloc(char* ptr, char val) { *ptr = val; }

void exhaustReturnsOOM(bool host, size_t chunk, size_t cap) {
  if (isQuickLevel()) HIP_SKIP_TEST("Exhausts GPU memory; not run at level_0");
#ifndef _WIN32
  if (host) HIP_SKIP_TEST("hipHostMalloc exhaustion test is Windows APU only");
#endif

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

    // Run a kernel using the allocation. For mapped host memory, get the
    // device-side pointer; for device memory, use the pointer directly.
    char* devPtr = nullptr;
    if (host) {
      HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&devPtr), ptr, 0));
    } else {
      devPtr = static_cast<char*>(ptr);
    }
    touchAlloc<<<1, 1>>>(devPtr, static_cast<char>(held.size() & 0xff));
    err = hipDeviceSynchronize();
    if (err != hipSuccess) break;
  }

  INFO("Held " << held.size() << " x " << (chunk / kOneMb)
               << " MiB before exit, error: " << hipGetErrorName(err));

  // If the loop exited due to any error, it must be OOM from the allocator —
  // not a GPU submission error (719). On platforms where host memory is not
  // exhausted within the cap, err is hipSuccess and no assertion is needed.
  if (err != hipSuccess) REQUIRE(err == hipErrorOutOfMemory);

  for (void* ptr : held)
    host ? static_cast<void>(hipHostFree(ptr)) : static_cast<void>(hipFree(ptr));
}
}  // namespace

/**
 * Test Description
 * ------------------------
 * - Allocates device memory in chunks and runs a GPU kernel on each allocation
 *   until hipMalloc fails. Validates that the loop exits with hipErrorOutOfMemory
 *   from the allocator, not hipErrorLaunchFailure (719) from a GPU submission.
 *   On Windows APU without the PAL fix, 719 appears and this test fails.
 *   On Linux, the allocator returns OOM cleanly and the test passes.
 * Test source
 * ------------------------
 * - stress/memory/hipMemOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipMalloc_Exhaust_ReturnsOOM) {
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  exhaustReturnsOOM(false,
                    GENERATE(kOneMb, 32 * kOneMb, 64 * kOneMb, 256 * kOneMb,
                             size_t{1} << 30),
                    2 * totalMem);
}

/**
 * Test Description
 * ------------------------
 * - Allocates mapped host memory in chunks and runs a GPU kernel on each
 *   allocation until hipHostMalloc fails. Validates that the loop exits with
 *   hipErrorOutOfMemory from the allocator, not hipErrorLaunchFailure (719)
 *   from a GPU submission. The 1 MiB step exercises the suballocator.
 *   On Windows APU without the PAL fix, 719 appears and this test fails.
 *   On Linux, the allocator returns OOM cleanly and the test passes.
 * Test source
 * ------------------------
 * - stress/memory/hipMemOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipHostMalloc_Exhaust_ReturnsOOM) {
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  exhaustReturnsOOM(true,
                    GENERATE(kOneMb, 32 * kOneMb, 64 * kOneMb, 256 * kOneMb,
                             size_t{1} << 30),
                    2 * totalMem);
}
