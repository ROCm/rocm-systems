/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Owner-side cache-line priming of legacy IPC P2P buffers (used by p2p.cc).
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include <stdint.h>
#include <algorithm>
#include "checks.h"
#include "bitops.h"
#include "p2p.h"

// One load per 64 B covers every cache line on all supported architectures
// (the gfx9 L2 line is 128 B).
static constexpr size_t kP2pPrimeStrideBytes = 64;
static constexpr int kP2pPrimeThreads = 256;
static constexpr size_t kP2pPrimeMaxBlocks = 256;

__global__ void p2pPrimeBufferKernel(const uint8_t* buff, size_t size, size_t nLines) {
  uint32_t acc = 0;
  for (size_t line = blockIdx.x * (size_t)blockDim.x + threadIdx.x; line < nLines;
       line += (size_t)blockDim.x * gridDim.x) {
    // Plain cacheable loads (non-temporal loads and DMA reads do not help). A last line too short for a word is
    // read byte-wise.
    size_t off = line * kP2pPrimeStrideBytes;
    acc ^= off + sizeof(uint32_t) <= size ? *reinterpret_cast<const uint32_t*>(buff + off) : buff[off];
  }
  // Keep the loads without storing anything.
  asm volatile("" : : "v"(acc));
}

ncclResult_t ncclP2pPrimeBuffer(const void* buff, size_t size, cudaStream_t stream) {
  if (buff == nullptr || size == 0) return ncclSuccess;
  size_t nLines = DIVUP(size, kP2pPrimeStrideBytes);
  int blocks = (int)std::min(kP2pPrimeMaxBlocks, (size_t)DIVUP(nLines, (size_t)kP2pPrimeThreads));
  p2pPrimeBufferKernel<<<blocks, kP2pPrimeThreads, 0, stream>>>((const uint8_t*)buff, size, nLines);
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}
