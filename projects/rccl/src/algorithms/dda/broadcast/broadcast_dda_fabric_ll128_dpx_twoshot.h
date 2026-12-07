/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DPX-aware LL128 two-shot broadcast kernel v2 for the DDA fabric path
 * (gfx1250 partition mode).
 *
 * Root: warp-specialized scatter (50/50 SU/SI), direct to all peers.
 *       SU warps → same-parity peers, SI warps → opposite-parity peers.
 *       No staging, no forwarding. rootSib is a regular non-root.
 * Non-root: parity-aware allgather with configurable SU/SI split.
 *           SU fan-out to same-parity + rootSib, SI relay to sibling.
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

// ---------------------------------------------------------------------------
// Geometry: N-1 chunking (same as SPX)
// ---------------------------------------------------------------------------

constexpr size_t ddaLL128BcDpxChunkSlices(size_t totalSlices, int nRanks) {
  const int nPeers = nRanks - 1;
  if (nPeers < 1) return totalSlices;
  return (totalSlices + (size_t)nPeers - 1) / (size_t)nPeers;
}

constexpr size_t ddaLL128BcDpxSlotSlices(size_t bankSize, int nRanks, size_t totalSlices) {
  const size_t cs = ddaLL128BcDpxChunkSlices(totalSlices, nRanks);
  const size_t bankSlices = bankSize / (size_t)kDdaLL128WireBytesPerSlice;
  return (bankSlices / (size_t)(nRanks + 1) >= cs) ? cs : 0;
}

// Host-side geometry for non-root warp specialization
struct DpxWsGeom {
  int suWarps, siWarps, peersPerBlock, warpsPerPeer, gridWidth, bpp;
};

inline DpxWsGeom ddaDpxWsGeom(int nwarps, int warpsPerPeer, int scaleInPct,
                               int nSameParityPeers, int budget) {
  int siRaw  = nwarps * scaleInPct / 100;
  if (siRaw < 1) siRaw = 1;
  int suRaw  = nwarps - siRaw;
  int ppb    = suRaw / warpsPerPeer;
  if (ppb > nSameParityPeers && nSameParityPeers > 0) ppb = nSameParityPeers;
  if (ppb < 1) ppb = 1;
  int wpp    = suRaw / ppb;
  if (wpp < 1) wpp = 1;
  int suWarps = ppb * wpp;
  int siWarps = nwarps - suWarps;
  if (siWarps < 1) { siWarps = 1; suWarps = nwarps - 1; ppb = nSameParityPeers > 0 ? nSameParityPeers : 1; wpp = suWarps / ppb; if (wpp < 1) wpp = 1; suWarps = ppb * wpp; siWarps = nwarps - suWarps; }
  int gw = (nSameParityPeers + ppb - 1) / ppb;
  if (gw < 1) gw = 1;
  int bpp = budget / gw;
  if (bpp < 1) bpp = 1;
  return {suWarps, siWarps, ppb, wpp, gw, bpp};
}

// ---------------------------------------------------------------------------
// Peer mapping (skip only root, same as SPX)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int v2PeerToCol(int rank, int root) {
  return rank < root ? rank : rank - 1;
}
__device__ __forceinline__ int v2ColToPeer(int col, int root) {
  return col < root ? col : col + 1;
}
__device__ __forceinline__ int v2ParityPeerCount(int nRanks, int root, int parity) {
  return (parity == root % 2) ? nRanks / 2 - 1 : nRanks / 2;
}
__device__ __forceinline__ int v2ParityPeerRank(int idx, int parity, int root, int /*nRanks*/) {
  if (parity != root % 2) return parity + 2 * idx;
  const int skipIdx = root / 2;
  return parity + 2 * (idx < skipIdx ? idx : idx + 1);
}

// ---------------------------------------------------------------------------
// Root scatter by parity: direct to peers of given parity. No staging.
// Called once by SU warps (same-parity) and once by SI warps (opposite-parity).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaV2RootScatterByParity(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int nRanks, int root,
    size_t chunkSlices,
    uint64_t bankWords,
    int parity, int nParityPeers,
    int localWarp, int warpsInGroup,
    int lane, bool flagLane, uint64_t flag) {

  int wpp = warpsInGroup / nParityPeers;
  if (wpp < 1) wpp = 1;
  int ppb = warpsInGroup / wpp;
  if (ppb > nParityPeers) ppb = nParityPeers;
  if (ppb < 1) ppb = 1;
  wpp = warpsInGroup / ppb;

  const int peerIdx    = localWarp / wpp;
  const int warpInPeer = localWarp % wpp;
  const int globalPeerIdx = (int)blockIdx.x * ppb + peerIdx;
  if (globalPeerIdx >= nParityPeers) return;

  const int peer = v2ParityPeerRank(globalPeerIdx, parity, root, nRanks);
  const int col  = v2PeerToCol(peer, root);
  uint64_t* scatterDst = reinterpret_cast<uint64_t*>(peerScratch[peer]) + bankWords;

  const size_t gwarp   = (size_t)blockIdx.y * (size_t)wpp + (size_t)warpInPeer;
  const size_t wstride = (size_t)gridDim.y * (size_t)wpp;

  for (size_t s = gwarp; s < chunkSlices; s += wstride) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff    = ((size_t)col * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice
                             ? (int)rem : kDdaLL128DataBytesPerSlice;
    uint64_t regs[kDdaLL128WordsPerThread];
    if (elt > 0)
      ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, lane, flagLane);
    else
      for (int u = 0; u < kDdaLL128WordsPerThread; ++u) regs[u] = 0;
    ddaLL128StoreWire(scatterDst + wireOff, regs, flag, flagLane);
    // EXPERIMENT: recvbuff write deferred to after scatter phase
  }
}

// ---------------------------------------------------------------------------
// Root completion poll
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaV2RootCompletionPoll(
    int8_t* const* __restrict__ peerScratch,
    int selfRank, int nPeers, int nwarps,
    uint64_t bankWords,
    int lane, int warp, uint64_t flag,
    DdaKernelParams params) {

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int totalBlk    = (int)(gridDim.x * gridDim.y);
  const size_t gwarp_c   = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
  const size_t wstride_c = (size_t)totalBlk * (size_t)nwarps;

  for (size_t pi = gwarp_c; pi < (size_t)nPeers; pi += wstride_c) {
    const uint64_t* myScatterComp =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords +
      (uint64_t)pi * (uint64_t)kDdaLL128WireWordsPerSlice;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (ddaLL128PollWireBatched(myScatterComp + 2 * lane, vr, flag, lane, params))
      ddaLL128ClearWire(const_cast<uint64_t*>(myScatterComp) + 2 * lane, lane);
  }
}

// ---------------------------------------------------------------------------
// Non-root SU fan-out: same-parity peers + rootSib (if cross-parity)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootFanOutSU(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    const uint64_t* __restrict__ myScatter,
    int selfRank, int selfCol, int selfParity,
    int nRanks, int root, int rootSib,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int warpsPerPeer, int peersPerBlock,
    int lane, int warp, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int peerIdx    = warp / warpsPerPeer;
  const int warpInPeer = warp % warpsPerPeer;
  const int globalPeerIdx = (int)blockIdx.x * peersPerBlock + peerIdx;

  const int sameParityExclSelf = v2ParityPeerCount(nRanks, root, selfParity) - 1;
  const bool addRootSib = (selfParity != rootSib % 2);
  const int suTargetCount = sameParityExclSelf + (addRootSib ? 1 : 0);
  if (globalPeerIdx >= suTargetCount) return;

  int tgtRank;
  if (addRootSib && globalPeerIdx >= sameParityExclSelf) {
    tgtRank = rootSib;
  } else {
    const int selfIdxInParity = (selfRank < root) ? selfRank / 2
                              : (root % 2 == selfParity) ? selfRank / 2 - 1 : selfRank / 2;
    const int adjustedIdx = globalPeerIdx < selfIdxInParity ? globalPeerIdx : globalPeerIdx + 1;
    tgtRank = v2ParityPeerRank(adjustedIdx, selfParity, root, nRanks);
  }

  uint64_t* tgtGather = reinterpret_cast<uint64_t*>(peerScratch[tgtRank]) + gatherOff +
                         (uint64_t)selfRank * slotWireWords;

  const size_t gwarp   = (size_t)blockIdx.y * (size_t)warpsPerPeer + (size_t)warpInPeer;
  const size_t wstride = (size_t)gridDim.y * (size_t)warpsPerPeer;

  for (size_t s = gwarp; s < chunkSlices; s += wstride) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, flag, lane, params))
      break;
    ddaLL128StoreWire(tgtGather + wireOff, vr, flag, flagLane);
    // Only write recvbuff for the first peer to avoid redundant writes
    if (globalPeerIdx == 0) {
      const size_t dOff = ((size_t)selfCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem  = totalBytes > dOff ? totalBytes - dOff : 0;
      const int    elt  = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      if (elt > 0)
        ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    }
  }
}

// ---------------------------------------------------------------------------
// Non-root SI relay: own chunk to sibling
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootRelaySI(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    const uint64_t* __restrict__ myScatter,
    int selfRank, int selfCol, int root,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int suWarpsPerBlock, int siWarpsPerBlock,
    int lane, int warp, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int siWarp  = warp - suWarpsPerBlock;
  const int sibling = selfRank ^ 1;
  const bool sibIsRoot = (sibling == root);

  uint64_t* sibGather = reinterpret_cast<uint64_t*>(peerScratch[sibling]) + gatherOff +
                         (uint64_t)selfRank * slotWireWords;

  const size_t gwarp   = (size_t)blockIdx.y * (size_t)siWarpsPerBlock + (size_t)siWarp;
  const size_t wstride = (size_t)gridDim.y * (size_t)siWarpsPerBlock;

  for (size_t s = gwarp; s < chunkSlices; s += wstride) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, flag, lane, params))
      break;
    if (!sibIsRoot)
      ddaLL128StoreWire(sibGather + wireOff, vr, flag, flagLane);
    const size_t dOff = ((size_t)selfCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem  = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt  = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
  }
}

// ---------------------------------------------------------------------------
// Non-root gather SU: cross-parity peers, recvbuff only (no sibRelay).
// Uses warpsPerPeer distribution (matching fan-out) so all SU warps share
// slice work instead of assigning 1 warp per peer.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootGatherSU(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int selfParity, int selfCol,
    int nRanks, int root, int suWarps,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int lane, int warp, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int crossParity = selfParity ^ 1;
  const int nCrossPeers = v2ParityPeerCount(nRanks, root, crossParity);

  // Compute gather-specific warp distribution based on cross-parity peer count
  int gatherWpp = suWarps / nCrossPeers;
  if (gatherWpp < 1) gatherWpp = 1;
  int gatherPpb = suWarps / gatherWpp;
  if (gatherPpb > nCrossPeers) gatherPpb = nCrossPeers;
  if (gatherPpb < 1) gatherPpb = 1;
  gatherWpp = suWarps / gatherPpb;

  const int peerIdx    = warp / gatherWpp;
  const int warpInPeer = warp % gatherWpp;
  const int globalPeerIdx = (int)blockIdx.x * gatherPpb + peerIdx;
  if (globalPeerIdx >= nCrossPeers) return;

  const int r = v2ParityPeerRank(globalPeerIdx, crossParity, root, nRanks);
  const int peerCol = v2PeerToCol(r, root);

  const uint64_t* myGather = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) +
                              gatherOff + (uint64_t)r * slotWireWords;

  const size_t gwarp   = (size_t)blockIdx.y * (size_t)gatherWpp + (size_t)warpInPeer;
  const size_t wstride = (size_t)gridDim.y * (size_t)gatherWpp;

  for (size_t s = gwarp; s < chunkSlices; s += wstride) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff    = ((size_t)peerCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myGather + wireOff, vr, flag, lane, params))
      break;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    ddaLL128ClearWire(const_cast<uint64_t*>(myGather) + wireOff, lane);
  }
}

// ---------------------------------------------------------------------------
// Non-root gather SI: same-parity peers, recvbuff + sibRelay.
// Uses siWarpsPerBlock distribution (matching SI relay) so all SI warps
// share slice work per peer.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootGatherSI(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int selfParity, int selfCol,
    int nRanks, int root,
    int suWarpsPerBlock, int siWarpsPerBlock,
    size_t chunkSlices,
    uint64_t gatherOff, size_t slotWireWords,
    int lane, int warp, bool flagLane, uint64_t flag,
    DdaKernelParams params) {

  const int siWarp = warp - suWarpsPerBlock;
  const int sibling = selfRank ^ 1;
  const bool sibIsRoot = (sibling == root);

  const int nSameAll = v2ParityPeerCount(nRanks, root, selfParity);
  const int selfIdxInParity = (selfRank < root) ? selfRank / 2
                            : (root % 2 == selfParity) ? selfRank / 2 - 1 : selfRank / 2;
  const int nSamePeers = nSameAll - 1;

  int siWarpsPerPeer = siWarpsPerBlock / nSamePeers;
  if (siWarpsPerPeer < 1) siWarpsPerPeer = 1;
  const int siPeersPerBlock = siWarpsPerBlock / siWarpsPerPeer;
  const int siPeerIdx    = siWarp / siWarpsPerPeer;
  const int siWarpInPeer = siWarp % siWarpsPerPeer;
  const int globalSiPeerIdx = (int)blockIdx.x * siPeersPerBlock + siPeerIdx;
  if (globalSiPeerIdx >= nSamePeers) return;

  const int adjustedPi = globalSiPeerIdx < selfIdxInParity ? globalSiPeerIdx : globalSiPeerIdx + 1;
  const int r = v2ParityPeerRank(adjustedPi, selfParity, root, nRanks);
  const int peerCol = v2PeerToCol(r, root);

  const uint64_t* myGather = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) +
                              gatherOff + (uint64_t)r * slotWireWords;
  uint64_t* sibRelay = nullptr;
  if (!sibIsRoot)
    sibRelay = reinterpret_cast<uint64_t*>(peerScratch[sibling]) + gatherOff +
               (uint64_t)r * slotWireWords;

  const size_t gwarp   = (size_t)blockIdx.y * (size_t)siWarpsPerPeer + (size_t)siWarpInPeer;
  const size_t wstride = (size_t)gridDim.y * (size_t)siWarpsPerPeer;

  for (size_t s = gwarp; s < chunkSlices; s += wstride) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane;
    const size_t dOff    = ((size_t)peerCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myGather + wireOff, vr, flag, lane, params))
      break;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, lane, flagLane);
    if (sibRelay)
      ddaLL128StoreWire(sibRelay + wireOff, vr, flag, flagLane);
    ddaLL128ClearWire(const_cast<uint64_t*>(myGather) + wireOff, lane);
  }
}

// ---------------------------------------------------------------------------
// Non-root completion
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootCompletion(
    int8_t* const* __restrict__ peerScratch,
    int selfRank, int root,
    uint64_t bankWords,
    int lane, int warp, bool flagLane, uint64_t flag) {

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int nwarps = (int)(blockDim.x / kDdaLL128Warp);
  if ((size_t)flatBlockId * nwarps + warp != 0) return;

  uint64_t padding[kDdaLL128WordsPerThread];
  for (int u = 0; u < kDdaLL128WordsPerThread; ++u) padding[u] = 0;

  const int selfCol = v2PeerToCol(selfRank, root);
  uint64_t* rootScatter = reinterpret_cast<uint64_t*>(peerScratch[root]) + bankWords +
                           (uint64_t)selfCol * (uint64_t)kDdaLL128WireWordsPerSlice;
  ddaLL128StoreWire(rootScatter + 2 * lane, padding, flag, flagLane);
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

template <int NRANKS_CT>
__launch_bounds__(512)
__global__ void ddaBroadcastFabricLL128DpxTwoShot(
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

  const int nRanks = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const int nPeers = nRanks - 1;
  const bool isRoot = (selfRank == root);

  const int tid      = threadIdx.x;
  const int lane     = tid % kDdaLL128Warp;
  const int warp     = tid / kDdaLL128Warp;
  const int nwarps   = (int)(blockDim.x / kDdaLL128Warp);
  const bool flagLane = ddaLL128IsFlagLane(lane);

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int totalBlk    = (int)(gridDim.x * gridDim.y);
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag   = ((uint64_t)flag32 << 32) | (uint64_t)flag32;

  const uint64_t bankWords   = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
  const size_t slotWireWords = chunkSlices * (size_t)kDdaLL128WireWordsPerSlice;
  const uint64_t gatherOff   = bankWords + slotWireWords;

  if (isRoot) {
    // =================================================================
    // ROOT: 50/50 warp-specialized scatter, direct to all peers.
    // =================================================================
    const int rootSuWarps = nwarps / 2;
    const int rootSiWarps = nwarps - rootSuWarps;
    const int suParity = root % 2;
    const int siParity = suParity ^ 1;
    const int nSuPeers = v2ParityPeerCount(nRanks, root, suParity);
    const int nSiPeers = v2ParityPeerCount(nRanks, root, siParity);

    if (warp < rootSuWarps) {
      ddaV2RootScatterByParity(peerScratch, recvbuff, sendbuff, totalBytes,
                               nRanks, root, chunkSlices, bankWords,
                               suParity, nSuPeers, warp, rootSuWarps,
                               lane, flagLane, flag);
    } else {
      ddaV2RootScatterByParity(peerScratch, recvbuff, sendbuff, totalBytes,
                               nRanks, root, chunkSlices, bankWords,
                               siParity, nSiPeers, warp - rootSuWarps, rootSiWarps,
                               lane, flagLane, flag);
    }

    // EXPERIMENT: deferred recvbuff write — all warps copy sendbuff → recvbuff
    // after scatter completes, so the copy does not compete with remote stores.
    if (sendbuff != reinterpret_cast<const int8_t*>(recvbuff)) {
      const size_t totalDataSlices = (totalBytes + (size_t)kDdaLL128DataBytesPerSlice - 1)
                                     / (size_t)kDdaLL128DataBytesPerSlice;
      const size_t gwarp_rv = (size_t)flatBlockId * (size_t)nwarps + (size_t)warp;
      const size_t wstride_rv = (size_t)totalBlk * (size_t)nwarps;
      for (size_t s = gwarp_rv; s < totalDataSlices; s += wstride_rv) {
        const size_t dOff = s * (size_t)kDdaLL128DataBytesPerSlice;
        const size_t rem = totalBytes > dOff ? totalBytes - dOff : 0;
        const int elt = rem < (size_t)kDdaLL128DataBytesPerSlice
                          ? (int)rem : kDdaLL128DataBytesPerSlice;
        if (elt > 0) {
          uint64_t rv[kDdaLL128WordsPerThread];
          ddaLL128LoadRegsBatched<int8_t>(rv, sendbuff + dOff, elt, lane, flagLane);
          ddaLL128StoreRegs<int8_t>(recvbuff + dOff, rv, elt, lane, flagLane);
        }
      }
    }

    ddaV2RootCompletionPoll(peerScratch, selfRank, nPeers, nwarps,
                            bankWords, lane, warp, flag, params);

  } else {
    // =================================================================
    // NON-ROOT (including rootSib): parity-aware allgather.
    // =================================================================
    const int selfCol    = v2PeerToCol(selfRank, root);
    const int selfParity = selfRank % 2;
    const int rootSib    = root ^ 1;
    const bool isSU      = (warp < suWarpsPerBlock);

    const uint64_t* myScatter =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords;

    if (isSU) {
      ddaDpxV2NonRootFanOutSU(peerScratch, recvbuff, totalBytes, myScatter,
                              selfRank, selfCol, selfParity,
                              nRanks, root, rootSib, chunkSlices,
                              gatherOff, slotWireWords,
                              warpsPerPeer, peersPerBlock,
                              lane, warp, flagLane, flag, params);
    } else {
      ddaDpxV2NonRootRelaySI(peerScratch, recvbuff, totalBytes, myScatter,
                             selfRank, selfCol, root, chunkSlices,
                             gatherOff, slotWireWords,
                             suWarpsPerBlock, siWarpsPerBlock,
                             lane, warp, flagLane, flag, params);
    }

    if (isSU) {
      ddaDpxV2NonRootGatherSU(peerScratch, recvbuff, totalBytes,
                              selfRank, selfParity, selfCol,
                              nRanks, root, suWarpsPerBlock, chunkSlices,
                              gatherOff, slotWireWords,
                              lane, warp, flagLane, flag, params);
    } else {
      ddaDpxV2NonRootGatherSI(peerScratch, recvbuff, totalBytes,
                              selfRank, selfParity, selfCol,
                              nRanks, root,
                              suWarpsPerBlock, siWarpsPerBlock, chunkSlices,
                              gatherOff, slotWireWords,
                              lane, warp, flagLane, flag, params);
    }

    ddaDpxV2NonRootCompletion(peerScratch, selfRank, root,
                              bankWords, lane, warp, flagLane, flag);
  }

#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
  __syncthreads();
  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, totalBlk, flag32);
}

} // namespace dda::common
