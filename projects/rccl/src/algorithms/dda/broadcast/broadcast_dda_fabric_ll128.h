/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL128-protocol one-shot broadcast for the DDA path. Same protocol as the LL
 * tier (root push, all-to-all start tokens), with the payload in register-packed
 * LL128 slices. Line length follows the arch (kDdaLL128ArchLineElems).
 *
 * Bank layout (8B words): [nRanks token lines, padded to whole slices][data slices].
 * Rank r's token is the flag word of line r. Every LL128 tier keeps its lines
 * aligned to the bank and its flag in the last word of each line, so that word
 * only ever holds an LL128 flag: payload another tier left in the bank cannot
 * pass for a token.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_ll128.h"

namespace dda::common {

// Token region in 8B words: one LL128 line per rank, padded to whole slices.
constexpr size_t ddaLL128BcTokenWords(int nRanks, size_t lineWords, size_t sliceWords) {
  return ((size_t)nRanks * lineWords + sliceWords - 1) / sliceWords * sliceWords;
}

// Data slices one bank holds after the token region.
constexpr size_t ddaLL128BcSlotSlices(size_t bankSize, int nRanks, size_t lineWords, size_t sliceWords) {
  const size_t words = bankSize / sizeof(uint64_t);
  const size_t tok = ddaLL128BcTokenWords(nRanks, lineWords, sliceWords);
  return words > tok ? (words - tok) / sliceWords : 0;
}

// Posts a token: the flag word of `line`, stored as the line's last 16B with the payload word before it zeroed.
__device__ __forceinline__ void ddaLL128BcPostToken(uint64_t* line, int lineWords, uint32_t flag32) {
  ddaLLStoreLineB128(reinterpret_cast<uint32_t*>(line + lineWords - 2), 0u, 0u, flag32, flag32);
}

// Waits until the flag word of `line` holds flag32 in both halves. Returns false if the comm abort flag is set.
__device__ __forceinline__ bool ddaLL128BcWaitToken(const uint64_t* line, int lineWords, uint32_t flag32,
                                                    DdaKernelParams params) {
  const uint32_t* tail = reinterpret_cast<const uint32_t*>(line + lineWords - 2);
  uint32_t d0, d1, f0, f1;
  int spins = 0;
  do {
    ddaLLLoadLineB128(tail, d0, d1, f0, f1);
    if (f0 == flag32 && f1 == flag32) return true;
  } while (!params.abortSpinTick(spins));
  return false;
}

// A block's warps take consecutive slices (a "group"). Root grid: (nRanks-1)
// peer columns x blocks per peer, as in AllGather LL128. Non-root grid: blocks x 1.
template <bool kAligned>
__launch_bounds__(512)
  __global__ void ddaBroadcastFabricLL128(char* const* __restrict__ peerScratch, // nRanks scratch bases
                                          char* __restrict__ recvbuff, const char* __restrict__ sendbuff,
                                          size_t bytes, // multiple of 16
                                          int selfRank, int nRanks, int root,
                                          uint32_t* __restrict__ epochDev, int epochLen, size_t bankSize,
                                          DdaKernelParams params) {
  constexpr int kLine = kDdaLL128ArchLineElems;
  constexpr int kWarp = kDdaLL128ArchWarp;
  constexpr int kSliceBytes = kDdaLL128DataBytesPerSliceL<kLine, kWarp>;
  constexpr size_t kSliceWords = kDdaLL128WireWordsPerSliceW<kWarp>;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int lane = tid % kWarp;
  const int warp = tid / kWarp;
  const int nwarps = nthreads / kWarp;
  const bool flagLane = ddaLL128IsFlagLane<kLine>(lane);
  const int flatBlockId = blockIdx.x * gridDim.y + blockIdx.y;
  const int total = gridDim.x * gridDim.y;

  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;
  const size_t bankWords = (size_t)(flag32 & 1u) * (bankSize / sizeof(uint64_t));
  const size_t dataWords = bankWords + ddaLL128BcTokenWords(nRanks, kLine, kSliceWords);
  const size_t slices = ddaLL128SlicesL<kLine, kWarp>(bytes);
  const size_t nGroups = (slices + nwarps - 1) / nwarps;

  uint64_t* selfBase = reinterpret_cast<uint64_t*>(peerScratch[selfRank]);
  const uint64_t* selfTok = selfBase + bankWords;  // line p holds peer p's token
  const int8_t* src = reinterpret_cast<const int8_t*>(sendbuff);
  int8_t* dst = reinterpret_cast<int8_t*>(recvbuff);

  // A wait saw the abort flag: skip the remaining waits, still publish the epoch.
  bool aborted = false;

  if (selfRank == root) {
    const int peer = (root + 1 + (int)blockIdx.x) % nRanks;
    for (size_t g = blockIdx.y; g < nGroups; g += gridDim.y) {
      const size_t s = g * nwarps + warp;
      if (s >= slices) continue;
      const size_t rem = bytes - s * kSliceBytes;
      uint64_t regs[kDdaLL128WordsPerThread] = {};
      ddaLL128LoadRegsBatched<int8_t, kLine, kAligned, kWarp>(regs, src + s * kSliceBytes,
                                                      rem < kSliceBytes ? (int)rem : kSliceBytes, lane, flagLane);
      uint64_t* wire = reinterpret_cast<uint64_t*>(peerScratch[peer]) + dataWords + s * kSliceWords + 2 * lane;
      ddaLL128StoreWire<kWarp>(wire, regs, flag, flagLane);
    }

    if (sendbuff != recvbuff) {
      for (size_t i = (size_t)flatBlockId * nthreads + tid; i < (bytes >> 4); i += (size_t)total * nthreads) {
        uint64_t lo, hi;
        ddaLL128UserLoad16B<kAligned>(src + 16 * i, lo, hi);
        ddaLL128UserStore16B<kAligned>(dst + 16 * i, lo, hi);
      }
    }

    if (blockIdx.y == 0 && tid == 0) {
      aborted = !ddaLL128BcWaitToken(selfTok + (size_t)peer * kLine, kLine, flag32, params);
    }
  } else {
    if (flatBlockId == 0) {
      for (int p = tid; p < nRanks; p += nthreads) {
        if (p == selfRank) continue;
        uint64_t* tok = reinterpret_cast<uint64_t*>(peerScratch[p]) + bankWords + (size_t)selfRank * kLine;
        ddaLL128BcPostToken(tok, kLine, flag32);
      }
    }

    for (size_t g = flatBlockId; g < nGroups; g += total) {
      const size_t s = g * nwarps + warp;
      if (s >= slices) continue;
      uint64_t* wire = selfBase + dataWords + s * kSliceWords + 2 * lane;
      uint64_t vr[kDdaLL128WordsPerThread];
#if RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS
      const bool landed = ddaLL128PollWireBatched<kLine, kWarp>(wire, vr, flag, lane, params);
#else
      const bool landed = ddaLL128PollWire<kLine, kWarp>(wire, vr, flag, lane, params);
#endif
      if (!landed) {
        aborted = true;
        break;
      }
      const size_t rem = bytes - s * kSliceBytes;
      ddaLL128StoreRegs<int8_t, kLine, kAligned, kWarp>(dst + s * kSliceBytes, vr,
                                                       rem < kSliceBytes ? (int)rem : kSliceBytes, lane, flagLane);
      ddaLL128ClearWire<kWarp>(wire);
    }

    if (!aborted && flatBlockId == 0) {
      for (int p = tid; p < nRanks; p += nthreads) {
        if (p == selfRank || p == root) continue;
        if (!ddaLL128BcWaitToken(selfTok + (size_t)p * kLine, kLine, flag32, params)) {
          aborted = true;
          break;
        }
      }
    }
  }

  ddaLL128WaitStores();
  __syncthreads();
  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, total, flag32);
}

} // namespace dda::common
