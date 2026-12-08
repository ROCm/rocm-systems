/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DPX Broadcast LL128 — Variant A: All-warps staging + DPX parity-split all-gather.
 *
 * Same root/rootSib phases as Kernel B (all-warps staging + cut-through).
 * Non-root uses DPX parity-split: SU warps → same-parity peers (scale-up),
 * SI warps → sibling relay (scale-in), gather + cross-parity relay.
 *
 * Env: RCCL_DDA_BC_FORCE_DPX_A=1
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
// Shared functions (ddaDpxAB*) are in dpx_b.h, included before this file.
// Parity helpers (dpxParityPeerRank etc.) are in dpx_v1.h, also included before.

namespace dda::common {

// ---------------------------------------------------------------------------
// Non-root SU: fan out own chunk to same-parity non-root peers (scale-up)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxANonRootFanOutSU(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    const uint64_t* __restrict__ myScatter,
    int selfRank, int selfChunkIdx, int selfParity,
    int nRanks, int minCoRoot,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int warpsPerPeer, int peersPerBlock,
    int warp, int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int suWarp     = warp;
  const int peerIdx    = suWarp / warpsPerPeer;
  const int warpInPeer = suWarp % warpsPerPeer;

  const int globalPeerIdx = (int)blockIdx.x * peersPerBlock + peerIdx;
  const int suTargetCount = nRanks / 2 - 2; // same-parity non-roots excluding self
  if (globalPeerIdx >= suTargetCount) return;

  const int selfIdxInParity = selfRank < minCoRoot ? selfRank / 2 : selfRank / 2 - 1;
  const int adjustedIdx = globalPeerIdx < selfIdxInParity ? globalPeerIdx : globalPeerIdx + 1;
  const int tgtRank = dpxParityPeerRank(adjustedIdx, selfParity, minCoRoot, nRanks);

  uint64_t* tgtGather = reinterpret_cast<uint64_t*>(peerScratch[tgtRank]) + gatherOff +
                        (uint64_t)selfRank * slotWireWords;

  const size_t gwarp_su = (size_t)blockIdx.y * (size_t)warpsPerPeer + (size_t)warpInPeer;
  const size_t wstride_su = (size_t)gridDim.y * (size_t)warpsPerPeer;

  for (size_t s = gwarp_su; s < chunkSlices; s += wstride_su) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, flag, lane, params))
      break;
    ddaLL128StoreWire(tgtGather + wireOff, vr, flag, flagLane);
    if (globalPeerIdx == 0) {
      const size_t dOff = ((size_t)selfChunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
      const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      if (elt > 0) ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    }
  }
}

// ---------------------------------------------------------------------------
// Non-root SI: relay own chunk to in-package sibling (scale-in)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxANonRootRelaySI(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    const uint64_t* __restrict__ myScatter,
    int selfRank, int sibling, int selfChunkIdx,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int suWarpsPerBlock, int siWarpsPerBlock,
    int warp, int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int siWarp = warp - suWarpsPerBlock;
  uint64_t* sibGather = reinterpret_cast<uint64_t*>(peerScratch[sibling]) + gatherOff +
                        (uint64_t)selfRank * slotWireWords;

  const size_t gwarp_si = (size_t)blockIdx.y * (size_t)siWarpsPerBlock + (size_t)siWarp;
  const size_t wstride_si = (size_t)gridDim.y * (size_t)siWarpsPerBlock;

  for (size_t s = gwarp_si; s < chunkSlices; s += wstride_si) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, flag, lane, params))
      break;
    ddaLL128StoreWire(sibGather + wireOff, vr, flag, flagLane);
    const size_t dOff = ((size_t)selfChunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0) ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
  }
}

// ---------------------------------------------------------------------------
// Non-root gather: poll gather slots, relay same-parity to sibling
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxANonRootGather(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int sibling, int selfParity, int selfChunkIdx,
    int nRanks, int minCoRoot,
    int nwarps, int warp,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int nGatherPeers = nRanks - 2 - 1; // all non-roots except self
  const size_t peerWarp = (size_t)blockIdx.x * (size_t)nwarps + (size_t)warp;
  const size_t totalPeerWarps = (size_t)gridDim.x * (size_t)nwarps;

  for (int pi = (int)peerWarp; pi < nGatherPeers; pi += (int)totalPeerWarps) {
    const int adjustedPi = pi < selfChunkIdx ? pi : pi + 1;
    const int r = adjustedPi < minCoRoot ? adjustedPi : adjustedPi + 2;
    const int peerChunkIdx = dpxRankToCol(r, minCoRoot);
    const bool isSameParity = ((r % 2) == selfParity);

    const uint64_t* myGather =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + gatherOff +
      (uint64_t)r * slotWireWords;
    uint64_t* sibRelay = nullptr;
    if (isSameParity)
      sibRelay = reinterpret_cast<uint64_t*>(peerScratch[sibling]) + gatherOff +
                 (uint64_t)r * slotWireWords;

    for (size_t s = (size_t)blockIdx.y; s < chunkSlices; s += (size_t)gridDim.y) {
      const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
      const size_t dOff = ((size_t)peerChunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
      const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;

      uint64_t vr[kDdaLL128WordsPerThread];
      if (!ddaLL128PollWireBatched(myGather + wireOff, vr, flag, lane, params))
        break;
      if (elt > 0) ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
      if (sibRelay) ddaLL128StoreWire(sibRelay + wireOff, vr, flag, flagLane);
      ddaLL128ClearWire(const_cast<uint64_t*>(myGather) + wireOff, lane);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel A
// ---------------------------------------------------------------------------

template <int NRANKS_CT>
__launch_bounds__(512)
__global__ void ddaBroadcastFabricLL128DpxA(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int selfRank, int nRanksRt, int root,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t totalSlices,
    size_t chunkSlices,
    size_t bankSize,
    DdaKernelParams params,
    int warpsPerPeer,
    int suWarpsPerBlock,
    int siWarpsPerBlock,
    int peersPerBlock) {

  const int nRanks   = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const int nNonRoot = nRanks - 2;
  const int rootLocal = root % 2;
  const int rootSib   = root - rootLocal + (1 - rootLocal);
  const int minCoRoot = root < rootSib ? root : rootSib;
  const bool isRoot    = (selfRank == root);
  const bool isRootSib = (selfRank == rootSib);

  const int tid = threadIdx.x;
  const int lane = tid % kDdaLL128Warp;
  const int warp = tid / kDdaLL128Warp;
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const bool flagLane = ddaLL128IsFlagLane(lane);
  const bool isSU = (warp < suWarpsPerBlock);

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int totalBlk = (int)(gridDim.x * gridDim.y);
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;

  const uint64_t bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
  const size_t slotWireWords = chunkSlices * (size_t)kDdaLL128WireWordsPerSlice;
  const uint64_t gatherOff = bankWords + slotWireWords;

  if (isRoot) {
    // Phase 1: stage rootSib-parity M/2 (scale-in, ALL warps)
    ddaDpxABRootStageToSib(peerScratch, sendbuff, totalBytes,
                           nRanks, root, rootSib, minCoRoot,
                           chunkSlices, gatherOff, slotWireWords,
                           warp, nwarps, flatBlockId, totalBlk,
                           lane, flagLane, flag);
#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    // Phase 2: scatter root-parity M/2 (scale-up, ALL warps)
    ddaDpxABRootScatter(peerScratch, sendbuff, totalBytes,
                        nRanks, root, minCoRoot,
                        chunkSlices, bankWords,
                        warp, nwarps, flatBlockId, totalBlk,
                        lane, flagLane, flag);
    // Phase 4: deferred exchange root-parity M/2 to rootSib (scale-in, ALL warps)
    ddaDpxABRootDeferredExchange(peerScratch, sendbuff, totalBytes,
                                 nRanks, root, rootSib, minCoRoot,
                                 chunkSlices, gatherOff, slotWireWords,
                                 warp, nwarps, flatBlockId, totalBlk,
                                 lane, flagLane, flag);
#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    // Phase 5: recvbuf + completion
    ddaDpxABRootRecvbufCopy(recvbuff, sendbuff, totalBytes,
                            warp, nwarps, flatBlockId, totalBlk, lane, flagLane);
    ddaDpxABRootCompletionPoll(peerScratch, selfRank, nNonRoot, minCoRoot,
                               warp, nwarps, flatBlockId, totalBlk,
                               gatherOff, slotWireWords, lane, flag, params);
  }
  else if (isRootSib) {
    // Phase 2: cut-through (ALL warps)
    ddaDpxABRootSibCutThrough(peerScratch, recvbuff, totalBytes,
                              selfRank, nRanks, minCoRoot,
                              chunkSlices, bankWords, gatherOff, slotWireWords,
                              warp, nwarps, flatBlockId, totalBlk,
                              lane, flagLane, flag, params);
    // Phase 5: deferred receive (ALL warps)
    ddaDpxABRootSibDeferredRecv(peerScratch, recvbuff, totalBytes,
                                selfRank, nRanks, root, minCoRoot,
                                chunkSlices, gatherOff, slotWireWords,
                                warp, nwarps, flatBlockId, totalBlk,
                                lane, flagLane, flag, params);
  }
  else {
    // Phase 3: DPX parity-split all-gather
    const int selfChunkIdx = dpxRankToCol(selfRank, minCoRoot);
    const int selfParity = selfRank % 2;
    const int sibling = selfRank ^ 1;
    const uint64_t* myScatter =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords;

    if (isSU) {
      ddaDpxANonRootFanOutSU(peerScratch, recvbuff, totalBytes, myScatter,
                             selfRank, selfChunkIdx, selfParity,
                             nRanks, minCoRoot, chunkSlices,
                             gatherOff, slotWireWords,
                             warpsPerPeer, peersPerBlock,
                             warp, lane, flagLane, flag, params);
    } else {
      ddaDpxANonRootRelaySI(peerScratch, recvbuff, totalBytes, myScatter,
                            selfRank, sibling, selfChunkIdx, chunkSlices,
                            gatherOff, slotWireWords,
                            suWarpsPerBlock, siWarpsPerBlock,
                            warp, lane, flagLane, flag, params);
    }

    ddaDpxANonRootGather(peerScratch, recvbuff, totalBytes,
                         selfRank, sibling, selfParity, selfChunkIdx,
                         nRanks, minCoRoot, nwarps, warp, chunkSlices,
                         gatherOff, slotWireWords,
                         lane, flagLane, flag, params);

    ddaDpxABNonRootCompletion(peerScratch, selfRank, root,
                              warp, nwarps, flatBlockId,
                              gatherOff, slotWireWords, lane, flagLane, flag);
  }

#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
  __syncthreads();
  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, totalBlk, flag32);
}

} // namespace dda::common
