// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <cstdint>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

// The external HSA runtime keeps process-lifetime allocations and has uninstrumented locks.
extern "C" const char *__lsan_default_suppressions() { return "leak:libhsa-runtime64.so\n"; }
extern "C" const char *__tsan_default_suppressions() {
  return "called_from_lib:libhsa-runtime64.so\n";
}

namespace {

constexpr uint32_t kScratchValue = 0x1234abcdu;

struct ScratchResult {
  uint64_t wave_base;
  uint64_t pointer;
  uint32_t value;
};

__global__ void read_other_wave_scratch(ScratchResult *result) {
  __shared__ uint64_t published;
  volatile uint32_t slot;
  if (threadIdx.x == 0) {
    slot = kScratchValue;
    uint64_t base;
    asm volatile("s_mov_b64 %0, src_flat_scratch_base_lo" : "=s"(base));
    published = reinterpret_cast<uintptr_t>(&slot);
    result->wave_base = base;
    result->pointer = published;
  }
  __syncthreads();
  if (threadIdx.x == 32) {
    uint32_t value;
    asm volatile("flat_load_b32 %0, %1\n\ts_wait_loadcnt 0"
                 : "=v"(value)
                 : "v"(published)
                 : "memory");
    result->value = value;
  }
  // Keep the writer's scratch live until the reader has consumed it.
  __syncthreads();
}

TEST(HipGfx1250PrivatePointerTest, ReadsAnotherWavesScratch) {
  ScratchResult *device = nullptr;
  ASSERT_EQ(hipMalloc(&device, sizeof(*device)), hipSuccess);
  read_other_wave_scratch<<<1, 64>>>(device);
  const hipError_t status = hipDeviceSynchronize();
  ASSERT_EQ(status, hipSuccess) << hipGetErrorString(status);

  ScratchResult result{};
  ASSERT_EQ(hipMemcpy(&result, device, sizeof(result), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(hipFree(device), hipSuccess);
  EXPECT_EQ(result.value, kScratchValue);
  // In lane zero the compiler adds only the stack slot's byte offset to the base.
  constexpr uint64_t kPrivateAperture = uint64_t{1} << 60;
  EXPECT_EQ(result.wave_base >> 58, kPrivateAperture >> 58);
  ASSERT_GE(result.pointer, result.wave_base);
  EXPECT_LT(result.pointer - result.wave_base, 8u);
}

} // namespace

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  (void)hipDeviceReset();
  return result;
}
