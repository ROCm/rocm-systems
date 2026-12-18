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
