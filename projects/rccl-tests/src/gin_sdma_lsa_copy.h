/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// LSA direct-store copy shared by the -D 3 AllGather and Broadcast kernels: one rank
// stores a local buffer at the same offset of every LSA peer's recv window. These
// collectives only move bytes, so the word width follows the collective, architecture
// and alignment, not the element type, with a byte copy for buffers that are not 4-byte
// aligned.
#ifndef GIN_SDMA_LSA_COPY_H_
#define GIN_SDMA_LSA_COPY_H_

#include <cstdint>
#include "nccl_device.h"

namespace gin_sdma {

// The words travel as floating-point types, which only move bits here. An integer or
// char store may alias the window fields ncclGetLsaPointer() reads, so the compiler
// reloads them after every store; that made a 4-byte copy up to 2.7x slower on gfx950.
template <typename W>
__device__ void lsaCopyWords(const char* src, ncclWindow_t recvwin, size_t recvoffset, size_t dstOff, size_t bytes, int lsaRanks, int tid, int nthreads) {
  const W* s = (const W*)src;
  const size_t n = bytes / sizeof(W);
  for (size_t i = tid; i < n; i += nthreads) {
    const W v = s[i];
    for (int lp = 0; lp < lsaRanks; lp++) {
      ((W*)((char*)ncclGetLsaPointer(recvwin, recvoffset, lp) + dstOff))[i] = v;
    }
  }
}

// Stores bytes from src at recvoffset + dstOff in each of the first lsaRanks LSA peers'
// recvwin, in words of up to MaxWord bytes (4 or 8) when src, bytes and every destination
// allow it. When src is this rank's own destination (in place), the store rewrites src
// with itself. On gfx950 the 4-byte fallback slows the 8-byte loop beside it: an 8-byte
// copy of doubles is up to 7% slower than one without the fallback.
template <int MaxWord>
__device__ void lsaStoreToPeers(const char* src, ncclWindow_t recvwin, size_t recvoffset, size_t dstOff, size_t bytes, int lsaRanks, int tid, int nthreads) {
  static_assert(MaxWord == 4 || MaxWord == 8, "MaxWord must be 4 or 8");
  // Every peer pointer has this rank's alignment, but checking only its own makes the
  // gfx950 AllGather copy up to 8% slower.
  uintptr_t align = (uintptr_t)src | bytes;
  for (int lp = 0; lp < lsaRanks; lp++) {
    align |= (uintptr_t)ncclGetLsaPointer(recvwin, recvoffset, lp) + dstOff;
  }
  if constexpr (MaxWord == 8) {
    if ((align & 7) == 0) {
      lsaCopyWords<double>(src, recvwin, recvoffset, dstOff, bytes, lsaRanks, tid, nthreads);
      return;
    }
  }
  if ((align & 3) == 0) {
    lsaCopyWords<float>(src, recvwin, recvoffset, dstOff, bytes, lsaRanks, tid, nthreads);
  } else {
    lsaCopyWords<char>(src, recvwin, recvoffset, dstOff, bytes, lsaRanks, tid, nthreads);
  }
}

}  // namespace gin_sdma

#endif  // GIN_SDMA_LSA_COPY_H_
