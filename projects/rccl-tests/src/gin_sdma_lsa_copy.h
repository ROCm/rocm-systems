/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// LSA direct-store copy shared by the -D 3 AllGather and Broadcast kernels.
#ifndef GIN_SDMA_LSA_COPY_H_
#define GIN_SDMA_LSA_COPY_H_

#include <cstdint>

#include "nccl_device.h"

namespace gin_sdma {

// W is a floating-point type: integer and char stores may alias the window fields
// ncclGetLsaPointer() reads, which forces a reload of them after every store.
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
// recvwin, in the widest word from MaxWord down to MinWord that alignment allows.
// src, bytes and every destination must already be MinWord-aligned.
template <int MaxWord, int MinWord = 1>
__device__ void lsaStoreToPeers(const char* src, ncclWindow_t recvwin, size_t recvoffset, size_t dstOff, size_t bytes, int lsaRanks, int tid, int nthreads) {
  static_assert(MaxWord == 4 || MaxWord == 8, "MaxWord must be 4 or 8");
  static_assert(MinWord == 1 || MinWord == 2, "MinWord must be 1 or 2");
  // Every peer has this rank's alignment, but checking only its own is slower on gfx950.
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
  } else if constexpr (MinWord == 2) {
    lsaCopyWords<_Float16>(src, recvwin, recvoffset, dstOff, bytes, lsaRanks, tid, nthreads);
  } else {
    lsaCopyWords<char>(src, recvwin, recvoffset, dstOff, bytes, lsaRanks, tid, nthreads);
  }
}

}  // namespace gin_sdma

#endif  // GIN_SDMA_LSA_COPY_H_
