/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DPX Broadcast LL128 — Variant B: All-warps staging + SPX-style all-gather.
 *
 * Phase 1: Root → rootSib staging (ALL warps, rootSib-parity M/2, scale-in)
 * Phase 2: Root scatter (ALL warps, root-parity M/2, scale-up)
 *          rootSib cut-through (ALL warps, poll staging → forward, scale-up)
 * Phase 3: Non-root SPX-style all-gather (ALL warps, all non-root peers)
 * Phase 4: Root → rootSib deferred exchange (ALL warps, root-parity M/2, scale-in)
 * Phase 5: Root recvbuf + completion poll; rootSib deferred receive
 *
 * Env: RCCL_DDA_BC_FORCE_DPX_B=1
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

// ---------------------------------------------------------------------------
// Helper: map targetIdx (0..N-4) to rank, skipping minCoRoot, minCoRoot+1, selfRank
// ---------------------------------------------------------------------------

__device__ __forceinline__ int dpxBTargetRank(int targetIdx, int minCoRoot, int selfRank) {
  int r = targetIdx;
  if (selfRank < minCoRoot) {
    if (r >= selfRank) r++;
    if (r >= minCoRoot) r++;
    if (r >= minCoRoot + 1) r++;
  } else {
    if (r >= minCoRoot) r++;
    if (r >= minCoRoot + 1) r++;
    if (r >= selfRank) r++;
  }
  return r;
}

// ---------------------------------------------------------------------------
// Shared Phase 1: Root stages rootSib-parity M/2 to rootSib (ALL warps)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootStageToSib(
    int8_t* const* __restrict__ peerScratch,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int nRanks, int root, int rootSib, int minCoRoot,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    int lane, bool flagLane, uint64_t flag) {

  const int siParity = (root % 2) ^ 1;
  const int nSiPeers = dpxParityPeerCount(siParity, minCoRoot, nRanks);
  const size_t totalWork = (size_t)nSiPeers * chunkSlices;
  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;

  for (size_t wi = gwarp; wi < totalWork; wi += wstride) {
    const int pi = (int)(wi / chunkSlices);
    const size_t s = wi % chunkSlices;
    const int peer = dpxParityPeerRank(pi, siParity, minCoRoot, nRanks);
    const int chunkIdx = dpxRankToCol(peer, minCoRoot);

    uint64_t* dst = reinterpret_cast<uint64_t*>(peerScratch[rootSib]) + gatherOff +
                    (uint64_t)peer * slotWireWords;
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff = ((size_t)chunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;

    uint64_t regs[kDdaLL128WordsPerThread];
    if (elt > 0) ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, lane, flagLane);
    else for (int u = 0; u < kDdaLL128WordsPerThread; ++u) regs[u] = 0;
    ddaLL128StoreWire(dst + wireOff, regs, flag, flagLane);
  }
}

// ---------------------------------------------------------------------------
// Shared Phase 2 (root): Scatter root-parity M/2 to non-roots (ALL warps)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootScatter(
    int8_t* const* __restrict__ peerScratch,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int nRanks, int root, int minCoRoot,
    size_t chunkSlices, uint64_t bankWords,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    int lane, bool flagLane, uint64_t flag) {

  const int suParity = root % 2;
  const int nSuPeers = dpxParityPeerCount(suParity, minCoRoot, nRanks);
  const size_t totalWork = (size_t)nSuPeers * chunkSlices;
  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;

  for (size_t wi = gwarp; wi < totalWork; wi += wstride) {
    const int pi = (int)(wi / chunkSlices);
    const size_t s = wi % chunkSlices;
    const int peer = dpxParityPeerRank(pi, suParity, minCoRoot, nRanks);
    const int chunkIdx = dpxRankToCol(peer, minCoRoot);

    uint64_t* dst = reinterpret_cast<uint64_t*>(peerScratch[peer]) + bankWords;
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff = ((size_t)chunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;

    uint64_t regs[kDdaLL128WordsPerThread];
    if (elt > 0) ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, lane, flagLane);
    else for (int u = 0; u < kDdaLL128WordsPerThread; ++u) regs[u] = 0;
    ddaLL128StoreWire(dst + wireOff, regs, flag, flagLane);
  }
}

// ---------------------------------------------------------------------------
// Shared Phase 2 (rootSib): Cut-through poll + forward (ALL warps)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootSibCutThrough(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int nRanks, int minCoRoot,
    size_t chunkSlices,
    uint64_t bankWords, uint64_t gatherOff, size_t slotWireWords,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int sibParity = selfRank % 2;
  const int nSibPeers = dpxParityPeerCount(sibParity, minCoRoot, nRanks);
  const size_t totalWork = (size_t)nSibPeers * chunkSlices;
  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;

  for (size_t wi = gwarp; wi < totalWork; wi += wstride) {
    const int pi = (int)(wi / chunkSlices);
    const size_t s = wi % chunkSlices;
    const int peer = dpxParityPeerRank(pi, sibParity, minCoRoot, nRanks);
    const int chunkIdx = dpxRankToCol(peer, minCoRoot);

    const uint64_t* src = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + gatherOff +
                          (uint64_t)peer * slotWireWords;
    uint64_t* dst = reinterpret_cast<uint64_t*>(peerScratch[peer]) + bankWords;

    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(src + wireOff, vr, flag, lane, params))
      break;
    ddaLL128StoreWire(dst + wireOff, vr, flag, flagLane);
    ddaLL128ClearWire(const_cast<uint64_t*>(src) + wireOff, lane);

    const size_t dOff = ((size_t)chunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
  }
}

// ---------------------------------------------------------------------------
// Shared Phase 4: Root deferred exchange (ALL warps, root-parity M/2 to rootSib)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootDeferredExchange(
    int8_t* const* __restrict__ peerScratch,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int nRanks, int root, int rootSib, int minCoRoot,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    int lane, bool flagLane, uint64_t flag) {

  const int suParity = root % 2;
  const int nSuPeers = dpxParityPeerCount(suParity, minCoRoot, nRanks);
  const size_t totalWork = (size_t)nSuPeers * chunkSlices;
  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;

  for (size_t wi = gwarp; wi < totalWork; wi += wstride) {
    const int pi = (int)(wi / chunkSlices);
    const size_t s = wi % chunkSlices;
    const int peer = dpxParityPeerRank(pi, suParity, minCoRoot, nRanks);
    const int chunkIdx = dpxRankToCol(peer, minCoRoot);

    uint64_t* dst = reinterpret_cast<uint64_t*>(peerScratch[rootSib]) + gatherOff +
                    (uint64_t)peer * slotWireWords;
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff = ((size_t)chunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;

    uint64_t regs[kDdaLL128WordsPerThread];
    if (elt > 0) ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, lane, flagLane);
    else for (int u = 0; u < kDdaLL128WordsPerThread; ++u) regs[u] = 0;
    ddaLL128StoreWire(dst + wireOff, regs, flag, flagLane);
  }
}

// ---------------------------------------------------------------------------
// Shared Phase 5 (rootSib): Poll deferred exchange, write recvbuf, clear
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootSibDeferredRecv(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int nRanks, int root, int minCoRoot,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int rootParity = root % 2;
  const int nRootPeers = dpxParityPeerCount(rootParity, minCoRoot, nRanks);
  const size_t totalWork = (size_t)nRootPeers * chunkSlices;
  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;

  for (size_t wi = gwarp; wi < totalWork; wi += wstride) {
    const int pi = (int)(wi / chunkSlices);
    const size_t s = wi % chunkSlices;
    const int peer = dpxParityPeerRank(pi, rootParity, minCoRoot, nRanks);
    const int chunkIdx = dpxRankToCol(peer, minCoRoot);

    const uint64_t* src = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + gatherOff +
                          (uint64_t)peer * slotWireWords;
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff = ((size_t)chunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;

    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(src + wireOff, vr, flag, lane, params))
      break;
    if (elt > 0) ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    ddaLL128ClearWire(const_cast<uint64_t*>(src) + wireOff, lane);
  }
}

// ---------------------------------------------------------------------------
// Shared: Root deferred recvbuf copy (ALL warps, local)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootRecvbufCopy(
    int8_t* __restrict__ recvbuff,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    int lane, bool flagLane) {

  if (sendbuff == reinterpret_cast<const int8_t*>(recvbuff)) return;
  const size_t totalDataSlices = (totalBytes + (size_t)kDdaLL128DataBytesPerSlice - 1)
                                 / (size_t)kDdaLL128DataBytesPerSlice;
  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;
  for (size_t s = gwarp; s < totalDataSlices; s += wstride) {
    const size_t dOff = s * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0) {
      uint64_t regs[kDdaLL128WordsPerThread];
      ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, lane, flagLane);
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, regs, elt, lane, flagLane);
    }
  }
}

// ---------------------------------------------------------------------------
// Shared: Root completion poll for non-roots (ALL warps, flat stride)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABRootCompletionPoll(
    int8_t* const* __restrict__ peerScratch,
    int selfRank, int nNonRoot, int minCoRoot,
    int warp, int nwarps, int flatBlockId, int totalBlk,
    uint64_t gatherOff, size_t slotWireWords,
    int lane, uint64_t flag,
    DdaKernelParams params) {

  const size_t gwarp = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)totalBlk * (size_t)nwarps;

  for (size_t pi = gwarp; pi < (size_t)nNonRoot; pi += wstride) {
    const int peer = (int)pi < minCoRoot ? (int)pi : (int)pi + 2;
    const uint64_t* slot = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + gatherOff +
                           (uint64_t)peer * slotWireWords;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (ddaLL128PollWireBatched(slot + 2 * lane, vr, flag, lane, params))
      ddaLL128ClearWire(const_cast<uint64_t*>(slot) + 2 * lane, lane);
  }
}

// ---------------------------------------------------------------------------
// Shared: Non-root completion — 1 padding slice to root
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxABNonRootCompletion(
    int8_t* const* __restrict__ peerScratch,
    int selfRank, int root,
    int warp, int nwarps, int flatBlockId,
    uint64_t gatherOff, size_t slotWireWords,
    int lane, bool flagLane, uint64_t flag) {

  const size_t gwarp_p = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  if (gwarp_p != 0) return;

  uint64_t padding[kDdaLL128WordsPerThread];
  for (int u = 0; u < kDdaLL128WordsPerThread; ++u) padding[u] = 0;

  uint64_t* rootGather = reinterpret_cast<uint64_t*>(peerScratch[root]) + gatherOff +
                         (uint64_t)selfRank * slotWireWords;
  ddaLL128StoreWire(rootGather + 2 * lane, padding, flag, flagLane);
}

// ---------------------------------------------------------------------------
// Kernel B: Non-root SPX-style fan-out (all warps → N-3 non-root peers)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxBNonRootForward(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    size_t chunkSlices,
    int selfRank, int selfCol, int minCoRoot,
    int nNonRoot,
    uint64_t bankWords, uint64_t gatherOff, size_t slotWireWords,
    int nwarps, int warp, int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const uint64_t* myScatter =
    reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords;
  const int nTargets = nNonRoot - 1; // N-3: other non-roots excluding self
  const int col = (int)blockIdx.x;

  // Map col to target non-root (skip both co-roots + self)
  const int tgtIdx = col < nTargets ? col : -1;
  if (tgtIdx < 0) return;
  const int tgtRank = dpxBTargetRank(tgtIdx, minCoRoot, selfRank);

  uint64_t* tgtGather = reinterpret_cast<uint64_t*>(peerScratch[tgtRank]) + gatherOff +
                        (uint64_t)selfRank * slotWireWords;

  const size_t gwarp_r = (size_t)blockIdx.y * (size_t)nwarps + (size_t)warp;
  const size_t wstride_r = (size_t)gridDim.y * (size_t)nwarps;

  for (size_t s = gwarp_r; s < chunkSlices; s += wstride_r) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, flag, lane, params))
      break;
    ddaLL128StoreWire(tgtGather + wireOff, vr, flag, flagLane);
    // Write own chunk to recvbuff (first col only to avoid redundancy)
    if (col == 0) {
      const size_t dOff = (size_t)selfCol * chunkSlices * (size_t)kDdaLL128DataBytesPerSlice
                         + s * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
      const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      if (elt > 0) ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel B: Non-root SPX-style gather (all warps, from N-3 non-root peers)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxBNonRootGather(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int selfCol, int minCoRoot,
    int nNonRoot,
    uint64_t gatherOff, size_t slotWireWords,
    int nwarps, int warp, size_t chunkSlices,
    int lane, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int nTargets = nNonRoot - 1;
  const int col = (int)blockIdx.x;
  if (col >= nTargets) return;

  const int peer = dpxBTargetRank(col, minCoRoot, selfRank);
  const int peerChunkIdx = dpxRankToCol(peer, minCoRoot);

  const uint64_t* myGather =
    reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + gatherOff +
    (uint64_t)peer * slotWireWords;

  const size_t gwarp = (size_t)blockIdx.y * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)gridDim.y * (size_t)nwarps;

  for (size_t s = gwarp; s < chunkSlices; s += wstride) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff = ((size_t)peerChunkIdx * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
    const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;

    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myGather + wireOff, vr, flag, lane, params))
      break;
    if (elt > 0) ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    ddaLL128ClearWire(const_cast<uint64_t*>(myGather) + wireOff, lane);
  }
}

// ---------------------------------------------------------------------------
// Kernel B
// ---------------------------------------------------------------------------

template <int NRANKS_CT>
__launch_bounds__(512)
__global__ void ddaBroadcastFabricLL128DpxB(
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
    DdaKernelParams params) {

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

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int totalBlk = (int)(gridDim.x * gridDim.y);
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;

  const uint64_t bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
  const size_t slotWireWords = chunkSlices * (size_t)kDdaLL128WireWordsPerSlice;
  const uint64_t gatherOff = bankWords + slotWireWords;

  if (isRoot) {
    // Phase 1: stage rootSib-parity M/2 to rootSib (scale-in)
    ddaDpxABRootStageToSib(peerScratch, sendbuff, totalBytes,
                           nRanks, root, rootSib, minCoRoot,
                           chunkSlices, gatherOff, slotWireWords,
                           warp, nwarps, flatBlockId, totalBlk,
                           lane, flagLane, flag);
    // Phase 2: scatter root-parity M/2 to non-roots (scale-up)
    ddaDpxABRootScatter(peerScratch, sendbuff, totalBytes,
                        nRanks, root, minCoRoot,
                        chunkSlices, bankWords,
                        warp, nwarps, flatBlockId, totalBlk,
                        lane, flagLane, flag);
    // Phase 4: deferred exchange root-parity M/2 to rootSib (scale-in)
    ddaDpxABRootDeferredExchange(peerScratch, sendbuff, totalBytes,
                                 nRanks, root, rootSib, minCoRoot,
                                 chunkSlices, gatherOff, slotWireWords,
                                 warp, nwarps, flatBlockId, totalBlk,
                                 lane, flagLane, flag);
    // Phase 5: recvbuf copy + completion poll
    ddaDpxABRootRecvbufCopy(recvbuff, sendbuff, totalBytes,
                            warp, nwarps, flatBlockId, totalBlk, lane, flagLane);
    ddaDpxABRootCompletionPoll(peerScratch, selfRank, nNonRoot, minCoRoot,
                               warp, nwarps, flatBlockId, totalBlk,
                               gatherOff, slotWireWords, lane, flag, params);
  }
  else if (isRootSib) {
    // Phase 2: cut-through poll staging + forward to peers
    ddaDpxABRootSibCutThrough(peerScratch, recvbuff, totalBytes,
                              selfRank, nRanks, minCoRoot,
                              chunkSlices, bankWords, gatherOff, slotWireWords,
                              warp, nwarps, flatBlockId, totalBlk,
                              lane, flagLane, flag, params);
    // Phase 5: poll deferred exchange from root
    ddaDpxABRootSibDeferredRecv(peerScratch, recvbuff, totalBytes,
                                selfRank, nRanks, root, minCoRoot,
                                chunkSlices, gatherOff, slotWireWords,
                                warp, nwarps, flatBlockId, totalBlk,
                                lane, flagLane, flag, params);
  }
  else {
    const int selfCol = dpxRankToCol(selfRank, minCoRoot);
    // Phase 3: SPX-style fan-out + gather
    ddaDpxBNonRootForward(peerScratch, recvbuff, totalBytes, chunkSlices,
                          selfRank, selfCol, minCoRoot, nNonRoot,
                          bankWords, gatherOff, slotWireWords,
                          nwarps, warp, lane, flagLane, flag, params);
    ddaDpxBNonRootGather(peerScratch, recvbuff, totalBytes,
                         selfRank, selfCol, minCoRoot, nNonRoot,
                         gatherOff, slotWireWords,
                         nwarps, warp, chunkSlices, lane, flagLane, flag, params);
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
