// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

/// vector_add that also reads two globals through s_getpc chains: a __device__ global, which the
/// linker places in .data after .text, and a __constant__ table in .rodata before .text. Patching
/// grows .text and moves .data, so the global's chain only reads 1000 if patch() rebases it.
/// tests/dbi/hsa_dbi_nop_asm_test.cpp repeats both values in its expected output.

__device__ float rj_pc_global = 1000.0f;
__constant__ float rj_pc_table[4] = {1.0f, 2.0f, 3.0f, 4.0f};

extern "C" __global__ void vector_add(const float *__restrict__ A, const float *__restrict__ B,
                                      float *__restrict__ C, unsigned N) {
  constexpr unsigned BLOCK_SIZE = 64;
  unsigned gid = blockIdx.x * BLOCK_SIZE + threadIdx.x;

  if (gid < N)
    C[gid] = A[gid] + B[gid] + rj_pc_global + rj_pc_table[gid & 3];
}
