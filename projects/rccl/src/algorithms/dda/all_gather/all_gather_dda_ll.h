/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL-protocol all-gather device kernel for the DDA path, shared by the fabric (gfx1250) and the single-node IPC
 * (gfx942, gfx950) launchers. Each 16-byte line holds 8 bytes of payload and two 4-byte flags; the flags carry
 * cross-rank sync, so no GPU barrier is needed. Staging uses the LL-region peer table: the main DDA scratch on
 * fabric, or the separate LL region after the Simple scratch on IPC.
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

namespace dda::common {

// Packets one per-rank slot holds, derived from the scratch bank the host picked
// rather than a fixed constant, so the tier's reach follows the allocation.
//
// Both the kernel and the eligibility check call this, so the size the host
// admits is exactly the geometry the kernel addresses.
constexpr size_t ddaLLAgSlotPkts(size_t bankSize, int nRanks) {
  return ddaLLSlotPkts(bankSize, sizeof(LLPacket16) * (size_t)nRanks, 16);
}

// LL all-gather kernel. 2D grid: grid.x == nRanks selects the peer (column b
// owns peer b); grid.y == blocksPerPeer splits that peer's packets into gridDim.y
// contiguous chunks (chunk == blockIdx.y). grid.y == 1 is one block per peer.
//
// The self column copies sendbuff -> recvbuff[self] locally; other columns
// scatter this rank's chunk into peer b's slot, then poll their own slot b for
// peer b's chunk. Threads split the chunk's packet range.
//
// kInPlace: sendbuff is recvbuff's self slot. The kernel then reads its payload through recvbuff, skips the self copy
// and never dereferences sendbuff, so every access to the user buffer is based on recvbuff and __restrict__ holds.
template <typename T, int NRANKS_CT, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllGatherFabricLL(T* const* __restrict__ peerScratch,    // DdaLLRegion: nRanks LL region bases
                                       T* __restrict__ recvbuff,              // local user output
                                       const T* __restrict__ sendbuff,        // local user input; unread in place
                                       size_t perRankBytes,                   // per-rank payload; multiple of 16
                                       int selfRank, int nRanksRt,
                                       uint32_t* __restrict__ epochDev,       // per-block LL epoch cells
                                       int epochLen,                          // number of cells in epochDev
                                       size_t bankSize,                     // LL bank size (DdaLLRegion)
                                       DdaKernelParams params) {

  const int nRanks = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const int peer = blockIdx.x;             // grid.x == nRanks: one column/peer
  if (peer >= nRanks) return;              // safety if grid.x > nRanks
  const int chunk = blockIdx.y;            // grid.y == blocksPerPeer
  const int nChunks = gridDim.y;           // >= 1
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const size_t nPk = perRankBytes >> 3;    // 8 payload bytes per packet
  const size_t slot = ddaLLAgSlotPkts(bankSize, nRanks);

  // Flat block id + total launched blocks. tid 0 reads our own epoch cell (all
  // cells hold the same value) and derives this launch's flag on the device, so
  // nothing is baked into a HIP graph capture. bank = flag & 1, and bank 1 sits
  // at bankSize rather than right after the slots, so every DDA LL tier sharing
  // this scratch and epoch counter puts its banks at the same byte offsets.
  const int flatBlockId = blockIdx.x * gridDim.y + blockIdx.y;
  const int total = gridDim.x * gridDim.y;
  const uint32_t flag = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const size_t bankOffsetPkts = (size_t)(flag & 1u) * (bankSize / sizeof(LLPacket16));

  // This block's packet range [pkBegin, pkEnd); [0, nPk) when nChunks == 1.
  const size_t pkPerChunk = (nPk + (size_t)nChunks - 1) / (size_t)nChunks;
  const size_t pkBegin = (size_t)chunk * pkPerChunk;
  size_t pkEnd = pkBegin + pkPerChunk;
  if (pkEnd > nPk) pkEnd = nPk;

  if (peer == selfRank) {
    if (kInPlace) {
      // In place the payload already sits in recvbuff[self]; there is nothing to copy.
      ddaSetLLEpoch(epochDev, epochLen, flatBlockId, total, flag);
      return;
    }
    // self column: local copy sendbuff -> recvbuff[self].
    const uint4* s4 = reinterpret_cast<const uint4*>(sendbuff);
    uint4* d4 = reinterpret_cast<uint4*>(reinterpret_cast<char*>(recvbuff) + (size_t)selfRank * perRankBytes);
    const size_t nVec = perRankBytes >> 4; // number of 16B chunks
    // split the copy across this peer's blocks too.
    const size_t vecPerChunk = (nVec + (size_t)nChunks - 1) / (size_t)nChunks;
    const size_t vBegin = (size_t)chunk * vecPerChunk;
    size_t vEnd = vBegin + vecPerChunk;
    if (vEnd > nVec) vEnd = nVec;
    for (size_t i = vBegin + tid; i < vEnd; i += nthreads) {
      const uint4* p = &s4[i];
      uint4 v;
      v.x = __builtin_nontemporal_load(&p->x);
      v.y = __builtin_nontemporal_load(&p->y);
      v.z = __builtin_nontemporal_load(&p->z);
      v.w = __builtin_nontemporal_load(&p->w);
      uint4* q = &d4[i];
      __builtin_nontemporal_store(v.x, &q->x);
      __builtin_nontemporal_store(v.y, &q->y);
      __builtin_nontemporal_store(v.z, &q->z);
      __builtin_nontemporal_store(v.w, &q->w);
    }
  } else {
    // scatter: write my payload into peer's slot (== selfRank).
    // In place the payload is recvbuff[self], read through recvbuff.
    const char* const in = kInPlace ? reinterpret_cast<const char*>(recvbuff) + (size_t)selfRank * perRankBytes :
                                      reinterpret_cast<const char*>(sendbuff);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(in);
    LLPacket16* dst = reinterpret_cast<LLPacket16*>(peerScratch[peer]) + (size_t)selfRank * slot + bankOffsetPkts;
    for (size_t pk = pkBegin + tid; pk < pkEnd; pk += nthreads) {
      ddaLLStoreLineB128(reinterpret_cast<uint32_t*>(&dst[pk]), sw[2 * pk], flag, sw[2 * pk + 1], flag);
    }

    // gather: poll my slot for peer, unpack into recvbuff[peer].
    volatile LLPacket16* src =
      reinterpret_cast<LLPacket16*>(peerScratch[selfRank]) + bankOffsetPkts + (size_t)peer * slot;
    uint32_t* out = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(recvbuff) + (size_t)peer * perRankBytes);
    for (size_t pk = pkBegin + tid; pk < pkEnd; pk += nthreads) {
      uint32_t d0, f0, d1, f1;
      if (!ddaLLWaitLineFlags(&src[pk], flag, params, d0, f0, d1, f1)) {
        break; // poll is the outermost loop; the ddaSetLLEpoch below still runs
      }
      out[2 * pk] = d0;
      out[2 * pk + 1] = d1;
    }
  }

  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, total, flag);
}

} // namespace dda::common
