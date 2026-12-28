/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Probe for ipcPut: its 128-byte loop must batch eight 16-byte stores without spilling to scratch.
#include <hip/hip_runtime.h>
// From the source tree: the build tree stages this header only with ENABLE_ROCSHMEM_GIN=ON.
#include "../../../src/include/nccl_device/gin/anvil_sdma/gin_anvil_ipc_copy.h"

extern "C" __global__ void GinAnvilIpcPutProbe(void* dst, const void* src, size_t bytes) {
  nccl::gin::anvil::ipcPut(dst, src, bytes);
}

// The sub-128 B tail in a loop, so the loop metrics see it. Each iteration waits once, for the
// previous one's stores, but the compiler puts that wait on every path into the loop body, and
// the count is per path. So each probe has one path: 0 to 7 chunks and a 1 to 15 byte remainder,
// or 1 to 7 chunks and none (0 chunks and no remainder stores nothing).
extern "C" __global__ void GinAnvilIpcPutTailProbe(char* dst, const char* src, size_t bytes, int n) {
  for (int i = 0; i < n; i++) {
    nccl::gin::anvil::ipcPut(dst + i * 128, src + i * 128, (bytes & 127) | 1);
  }
}

extern "C" __global__ void GinAnvilIpcPutChunksProbe(char* dst, const char* src, size_t bytes, int n) {
  for (int i = 0; i < n; i++) {
    nccl::gin::anvil::ipcPut(dst + i * 128, src + i * 128, (bytes & 0x70) | 0x10);
  }
}

// The same with the pointers Put and Get pass: loaded as integers (resolveRemotePeerVa), so the
// compiler cannot tell they are global and emits flat loads and stores.
extern "C" __global__ void GinAnvilIpcPutFlatProbe(const uintptr_t* ptrs, size_t bytes) {
  nccl::gin::anvil::ipcPut(reinterpret_cast<void*>(ptrs[0]), reinterpret_cast<const void*>(ptrs[1]), bytes);
}

extern "C" __global__ void GinAnvilIpcPutFlatTailProbe(const uintptr_t* ptrs, size_t bytes, int n) {
  for (int i = 0; i < n; i++) {
    nccl::gin::anvil::ipcPut(reinterpret_cast<char*>(ptrs[0]) + i * 128,
                             reinterpret_cast<const char*>(ptrs[1]) + i * 128, (bytes & 127) | 1);
  }
}

extern "C" __global__ void GinAnvilIpcPutFlatChunksProbe(const uintptr_t* ptrs, size_t bytes, int n) {
  for (int i = 0; i < n; i++) {
    nccl::gin::anvil::ipcPut(reinterpret_cast<char*>(ptrs[0]) + i * 128,
                             reinterpret_cast<const char*>(ptrs[1]) + i * 128, (bytes & 0x70) | 0x10);
  }
}

// The GIN put's wave copy (ncclGinApi_PutCoop): each lane its own chunks, with a runtime lane count.
extern "C" __global__ void GinAnvilIpcPutLanesProbe(void* dst, const void* src, size_t bytes, int nLanes) {
  nccl::gin::anvil::ipcPutLanes(dst, src, bytes, (int)threadIdx.x, nLanes);
}

// The same with the pointers PutCoop passes, loaded as integers.
extern "C" __global__ void GinAnvilIpcPutLanesFlatProbe(const uintptr_t* ptrs, size_t bytes, int nLanes) {
  nccl::gin::anvil::ipcPutLanes(reinterpret_cast<void*>(ptrs[0]), reinterpret_cast<const void*>(ptrs[1]), bytes,
                                (int)threadIdx.x, nLanes);
}
