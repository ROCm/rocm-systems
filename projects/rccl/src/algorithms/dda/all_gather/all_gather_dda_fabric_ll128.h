/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL128-protocol all-gather device kernel for the DDA fabric path (gfx1250).
 * A warp owns one 2 KiB slice: eight uint64 registers per lane. Each warp sends
 * its slices to every peer, kDdaLL128AGFanout peers at a time.
 * No GPU barrier; staging uses comm->ddaScratch reached via comm->ddaPeerPtrsDev.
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

// Slot geometry, derived from the scratch bank the host picked. The bank splits
// evenly across ranks and the per-rank stride is floored to a whole number of
// slices, so a slot always begins on a slice boundary and the 16B wire accesses
// stay aligned however nRanks divides the bank.
constexpr size_t ddaLL128AgSlotWords(size_t bankSize, int nRanks) {
  return ddaLL128SlotWords(bankSize, nRanks, 1);
}

// Peers a warp sends to before draining its stores. More peers take another batch.
constexpr int kDdaLL128AGFanout = 8;

// LL128 all-gather on a 1D grid of slices. Each warp sends its slices to every peer in fanout batches,
// then polls, since polling inside a send batch can deadlock.
template <typename T, int NRANKS_CT>
#if defined(USE_ROCM)
__launch_bounds__(1024)
#endif
  __global__ void ddaAllGatherFabricLL128(T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: nRanks scratch bases
                                          T* __restrict__ recvbuff, // local user output
                                          const T* __restrict__ sendbuff, // local user input
                                          size_t perRankBytes, // per-rank payload; multiple of 16
                                          int selfRank, int nRanksRt,
                                          uint32_t* __restrict__ epochDev, // per-block LL epoch cells
                                          int epochLen, // number of cells in epochDev
                                          size_t slicesTotal, // slices this call uses
                                          size_t bankSize, // scratch bank size (from host)
                                          DdaKernelParams params) {

  const int nRanks = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const int nPeers = nRanks - 1;

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int lane = tid % kDdaLL128Warp;
  const int warp = tid / kDdaLL128Warp;
  const int nwarps = nthreads / kDdaLL128Warp;
  const bool flagLane = ddaLL128IsFlagLane(lane);

  const int flatBlockId = (int)blockIdx.x;
  const int total = (int)gridDim.x;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;
  const size_t slotWords = ddaLL128AgSlotWords(bankSize, nRanks);
  // Bank 1 sits at bankSize rather than right after the slots, so every DDA LL
  // tier sharing this scratch and epoch counter banks at the same byte offsets.
  const uint64_t bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));

  // Slices stride by warp across the whole grid. Every warp covers all peers.
  const size_t gwarp = (size_t)blockIdx.x * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)gridDim.x * (size_t)nwarps;

  const int8_t* srcBytes = reinterpret_cast<const int8_t*>(sendbuff);
  const uint64_t selfSlot = (uint64_t)selfRank * (uint64_t)slotWords;

  // Phase 1: push each slice to every remote peer, kDdaLL128AGFanout peers per batch.
  for (int batch = 0; batch < nPeers; batch += kDdaLL128AGFanout) {
    for (size_t s = gwarp; s < slicesTotal; s += wstride) {
      const size_t dataByte = s * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = perRankBytes - dataByte;
      const int eltInSlice =
        rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      uint64_t regs[kDdaLL128WordsPerThread];
      ddaLL128LoadRegsBatched<int8_t>(regs, srcBytes + dataByte, eltInSlice, lane, flagLane);
#pragma unroll
      for (int p = 0; p < kDdaLL128AGFanout; ++p) {
        const int peerOff = batch + p;
        if (peerOff < nPeers) {
          const int peer = (selfRank + peerOff + 1) % nRanks;
          uint64_t* scatterSlot =
            reinterpret_cast<uint64_t*>(peerScratch[peer]) + bankWords + selfSlot;
          ddaLL128StoreWire(scatterSlot + s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane, regs, flag,
                            flagLane);
        }
      }
    }
    ddaLL128WaitStores();
  }

  // Local copy sendbuff -> recvbuff[selfRank].
  {
    v4u_gptr s4 = (v4u_gptr)sendbuff;
    v4u_gptr d4 = (v4u_gptr)(reinterpret_cast<char*>(recvbuff) + (size_t)selfRank * perRankBytes);
    const size_t nVec = perRankBytes >> 4; // 16B chunks
    const size_t gtid = (size_t)flatBlockId * (size_t)nthreads + (size_t)tid;
    const size_t stride = (size_t)total * (size_t)nthreads;
    for (size_t i = gtid; i < nVec; i += stride) {
      d4[i] = s4[i];
    }
  }

  // Phase 2: poll the same slices from every peer and unpack.
  bool aborted = false;
  for (int batch = 0; batch < nPeers && !aborted; batch += kDdaLL128AGFanout) {
    for (size_t s = gwarp; s < slicesTotal && !aborted; s += wstride) {
      const size_t dataByte = s * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = perRankBytes - dataByte;
      const int eltInSlice =
        rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      // One peer at a time: the spin waits for that peer's flag.
#pragma unroll 1
      for (int p = 0; p < kDdaLL128AGFanout; ++p) {
        const int peerOff = batch + p;
        if (peerOff < nPeers) {
          const int peer = (selfRank + peerOff + 1) % nRanks;
          const uint64_t* gatherSlot = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords +
                                       (uint64_t)peer * (uint64_t)slotWords;
          int8_t* dstBytes = reinterpret_cast<int8_t*>(recvbuff) + (size_t)peer * perRankBytes;
          uint64_t vr[kDdaLL128WordsPerThread];
          if (!ddaLL128PollWireBatched(gatherSlot + s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane, vr, flag,
                                       lane, params)) {
            aborted = true; // not return: every thread must reach the __syncthreads below
            break;
          }
          ddaLL128StoreRegs<int8_t>(dstBytes + dataByte, vr, eltInSlice, lane, flagLane);
        }
      }
    }
  }
  ddaLL128WaitStores();
  __syncthreads();
  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, total, flag32);
}

} // namespace dda::common
