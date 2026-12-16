/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Memory exhaustion stress tests.
//
// When GPU memory is exhausted, HIP must return hipErrorOutOfMemory from the
// allocator. GPU submissions must remain healthy throughout — a sticky device
// error (e.g. STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE / hipErrorLaunchFailure
// 719 on Windows APU) must never surface instead of a clean OOM.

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

// Allocates in chunks until the allocator fails (or cap is reached), submitting
// a GPU memset after each step. Asserts that:
//   1. GPU submissions stay healthy after every allocation (no sticky 719).
//   2. The allocator returns hipErrorOutOfMemory when memory is exhausted.
//   3. The device remains healthy after the OOM.
//   4. A fresh allocation and GPU work succeed after releasing all memory.
//
// cap: upper bound on total bytes to allocate before the loop terminates.
// On integrated GPUs the full memory range is exercised; on discrete GPUs
// host allocations use system RAM (unbounded), so cap limits the run.
void exhaustReturnsOOM(Kind kind, size_t chunk, size_t cap) {
  if (isQuickLevel()) HIP_SKIP_TEST("Exhausts GPU memory; not run at level_0");

  // Small device buffer used only for GPU health checks.
  char* probe = nullptr;
  HIP_CHECK(hipMalloc(&probe, kOneMb));

  std::vector<void*> held;
  hipError_t allocErr = hipSuccess;
  size_t heldBytes = 0;

  while (heldBytes < cap) {
    void* ptr = nullptr;
    allocErr = allocate(kind, &ptr, chunk);
    if (allocErr != hipSuccess) break;
    held.push_back(ptr);
    heldBytes += chunk;

    // GPU submission must never fail with a sticky error regardless of platform.
    hipError_t submitErr = hipMemset(probe, static_cast<int>(held.size() & 0xff), kOneMb);
    if (submitErr == hipSuccess) submitErr = hipDeviceSynchronize();
    REQUIRE(submitErr != hipErrorLaunchFailure);
    HIP_CHECK(submitErr);
  }

  INFO("Allocated " << held.size() << " x " << (chunk / kOneMb)
                    << " MiB, failure: " << hipGetErrorName(allocErr));

  if (allocErr != hipSuccess) {
    // Memory exhaustion must surface as OOM from the allocator, not a GPU submit.
    REQUIRE(allocErr == hipErrorOutOfMemory);
  }

  // Device must still be healthy after OOM (or after cap is reached).
  HIP_CHECK(hipMemset(probe, 0x5a, kOneMb));
  HIP_CHECK(hipDeviceSynchronize());

  for (void* ptr : held) HIP_CHECK(release(kind, ptr));

  // After releasing, fresh allocation and GPU work must succeed.
  void* retry = nullptr;
  HIP_CHECK(allocate(kind, &retry, chunk));
  HIP_CHECK(hipMemset(probe, 0, kOneMb));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(release(kind, retry));

  HIP_CHECK(hipFree(probe));
}

size_t deviceCap() {
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  return totalMem;
}

// For host (pinned) allocations on a discrete GPU, system RAM is effectively
// unbounded — cap at reported GPU total to keep the test bounded.
size_t hostCap() {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, device));
  if (prop.integrated) return deviceCap();  // APU: shared pool, fully meaningful
  size_t freeMem = 0, totalMem = 0;
  HIP_CHECK(hipMemGetInfo(&freeMem, &totalMem));
  return totalMem;  // dGPU: cap host run at VRAM total to avoid exhausting system RAM
}
}  // namespace

/**
 * Test Description
 * ------------------------
 * - Allocates device memory in chunks until hipMalloc fails, submitting GPU
 *   work after each allocation. Validates that failure is hipErrorOutOfMemory
 *   from the allocator (not a sticky GPU submission error such as
 *   hipErrorLaunchFailure 719). Verifies device health and re-allocation succeed
 *   after free.
 * Test source
 * ------------------------
 * - stress/memory/hipMemOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipMalloc_Exhaust_ReturnsOOM) {
  exhaustReturnsOOM(Kind::Device,
                    GENERATE(kOneMb, 32 * kOneMb, 64 * kOneMb, 256 * kOneMb,
                             size_t{1} << 30),
                    deviceCap());
}

/**
 * Test Description
 * ------------------------
 * - Allocates mapped host memory in chunks until hipHostMalloc fails, submitting
 *   GPU work after each allocation. Validates that failure is hipErrorOutOfMemory
 *   from the allocator (not a sticky GPU submission error such as
 *   hipErrorLaunchFailure 719). The 1 MiB step exercises the suballocator. On
 *   discrete GPUs the run is capped at GPU total memory to avoid exhausting
 *   system RAM. Verifies device health and re-allocation succeed after free.
 * Test source
 * ------------------------
 * - stress/memory/hipMemOverCommit.cc
 */
HIP_TEST_CASE(Stress_hipHostMalloc_Exhaust_ReturnsOOM) {
  exhaustReturnsOOM(Kind::Host,
                    GENERATE(kOneMb, 32 * kOneMb, 64 * kOneMb, 256 * kOneMb,
                             size_t{1} << 30),
                    hostCap());
}
