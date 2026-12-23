/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>

// No bounds check on purpose: the work-items of a partial last work-group must not run, and the
// guard region around the grid shows whether they did. Built without uniform work-group size
// so that the runtime accepts a global size that is not a multiple of the work-group size.
extern "C" __global__ void mark_ker(int* out, unsigned* executed, unsigned strideX,
                                    unsigned strideY, unsigned localX, unsigned localY,
                                    unsigned localZ) {
  // blockDim of the partial last work-group is its remainder, so the work-group size is an argument
  const size_t x = threadIdx.x + static_cast<size_t>(localX) * blockIdx.x;
  const size_t y = threadIdx.y + static_cast<size_t>(localY) * blockIdx.y;
  const size_t z = threadIdx.z + static_cast<size_t>(localZ) * blockIdx.z;
  out[(z * strideY + y) * strideX + x] = 0x1234;
  atomicAdd(executed, 1u);
}
