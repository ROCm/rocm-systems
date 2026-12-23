/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Kernels of the armed channels (gin_anvil_armed.cc). Built as its own fat object (DeviceLinker.cmake).

#ifdef ENABLE_ROCSHMEM_GIN

#if defined(__HIPCC__) || defined(__CUDACC__)

#include "gin/gin_anvil_armed_device.h"
#include "nccl_device/gin/anvil_sdma/sdma/anvil_device.hpp"

#include <hip/hip_runtime.h>

namespace gin_anvil {
namespace armed {

// 2 s of the 100 MHz constant clock.
constexpr uint64_t kDrainLimitCycles = 200000000ull;

__global__ void drainKernel(sdma_anvil::SdmaQueueDeviceHandle* q, uint64_t end, int* drained) {
  const uint64_t t0 = wall_clock64();
  while (!q->isFlushed(end)) {
    if (wall_clock64() - t0 > kDrainLimitCycles) {
      __scoped_atomic_store_n(drained, 0, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      return;
    }
  }
  __scoped_atomic_store_n(drained, 1, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

int waitQueueDrained(void* queueHandle, uint64_t end) {
  int* drained = nullptr;
  hipStream_t s = nullptr;
  int result = -1;
  if (hipHostMalloc((void**)&drained, sizeof(int), hipHostMallocCoherent | hipHostMallocMapped) == hipSuccess &&
      hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess) {
    *drained = -1;
    drainKernel<<<1, 1, 0, s>>>(static_cast<sdma_anvil::SdmaQueueDeviceHandle*>(queueHandle), end, drained);
    if (hipStreamSynchronize(s) == hipSuccess) result = *drained;
  }
  if (s) (void)hipStreamDestroy(s);
  if (drained) (void)hipHostFree(drained);
  return result;
}

}  // namespace armed
}  // namespace gin_anvil

#endif  // __HIPCC__ || __CUDACC__

#endif  // ENABLE_ROCSHMEM_GIN
