/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DPX-aware LL128 two-shot broadcast kernel v2 for the DDA fabric path
 * (gfx1250 partition mode, hasMloPart == true, scaleInSize == 2).
 *
 * v2 design changes from v1:
 *   - N-1 chunking (rootSib is a peer, gets its own chunk)
 *   - Root SU path: 1 store per slice (no Phase 1c double-write)
 *   - rootSib is a full non-root that participates in allgather
 *   - Even non-roots add rootSib to SU fan-out target set
 *
 * See dpx_v2_design_docs.md for the full design specification.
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
// Geometry helpers (v2: N-1 chunking, same as SPX)
// ---------------------------------------------------------------------------

constexpr size_t ddaLL128BcDpxChunkSlices(size_t totalSlices, int nRanks) {
  const int nPeers = nRanks - 1;
  if (nPeers < 1) return totalSlices;
  size_t cs = (totalSlices + (size_t)nPeers - 1) / (size_t)nPeers;
  return cs < 1 ? 1 : cs;
}

constexpr size_t ddaLL128BcDpxSlotSlices(size_t bankSize, int nRanks, size_t totalSlices) {
  const size_t cs = ddaLL128BcDpxChunkSlices(totalSlices, nRanks);
  const size_t bankSlices = bankSize / (size_t)kDdaLL128WireBytesPerSlice;
  return (bankSlices / (size_t)(nRanks + 1) >= cs) ? cs : 0;
}

// ---------------------------------------------------------------------------
// Host-side geometry (unchanged from v1)
// ---------------------------------------------------------------------------

struct DpxWsGeom {
  int suWarps;
  int siWarps;
  int peersPerBlock;
  int warpsPerPeer;
  int gridWidth;
  int bpp;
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
// v2 peer mapping helpers (skip only root, like SPX)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int v2ColToPeer(int col, int root) {
  return col < root ? col : col + 1;
}

__device__ __forceinline__ int v2PeerToCol(int rank, int root) {
  return rank < root ? rank : rank - 1;
}

__device__ __forceinline__ int v2ParityPeerCount(int nRanks, int root, int parity) {
  return (parity == root % 2) ? nRanks / 2 - 1 : nRanks / 2;
}

__device__ __forceinline__ int v2ParityPeerRank(int idx, int parity, int root, int /*nRanks*/) {
  if (parity != root % 2) {
    return parity + 2 * idx;
  }
  const int skipIdx = root / 2;
  return parity + 2 * (idx < skipIdx ? idx : idx + 1);
}

// ---------------------------------------------------------------------------
// Shared state passed to device functions.
// ---------------------------------------------------------------------------

struct DpxKernelState {
  int rootSib;
  int root;
  int warp;
  int lane;
  bool flagLane;
  uint64_t flag;
  uint64_t bankWords;
  uint64_t gatherOff;
  size_t slotWireWords;
};

// ---------------------------------------------------------------------------
// Root SU: scatter to same-parity non-root peers (1 store per slice).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2RootScatterSU(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int nRanks, int root,
    size_t chunkSlices,
    int warpsPerPeer,
    int peersPerBlock,
    const DpxKernelState& st) {

  const int suParity = root % 2;
  const int suWarp     = st.warp;
  const int peerIdx    = suWarp / warpsPerPeer;
  const int warpInPeer = suWarp % warpsPerPeer;

  const int globalPeerIdx = (int)blockIdx.x * peersPerBlock + peerIdx;
  const int nSuPeers = v2ParityPeerCount(nRanks, root, suParity);
  if (globalPeerIdx >= nSuPeers) return;

  const int peer = v2ParityPeerRank(globalPeerIdx, suParity, root, nRanks);
  const int col  = v2PeerToCol(peer, root);

  uint64_t* scatterDst = reinterpret_cast<uint64_t*>(peerScratch[peer]) + st.bankWords;

  const size_t gwarp_su   = (size_t)blockIdx.y * (size_t)warpsPerPeer + (size_t)warpInPeer;
  const size_t wstride_su = (size_t)gridDim.y * (size_t)warpsPerPeer;

  for (size_t s = gwarp_su; s < chunkSlices; s += wstride_su) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
    const size_t dOff    = ((size_t)col * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice
                             ? (int)rem : kDdaLL128DataBytesPerSlice;
    uint64_t regs[kDdaLL128WordsPerThread];
    if (elt > 0)
      ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, st.lane, st.flagLane);
    else
      for (int u = 0; u < kDdaLL128WordsPerThread; ++u) regs[u] = 0;
    ddaLL128StoreWire(scatterDst + wireOff, regs, st.flag, st.flagLane);
    if (elt > 0 && sendbuff != reinterpret_cast<const int8_t*>(recvbuff))
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, regs, elt, st.lane, st.flagLane);
  }
#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Root SI: deliver rootSib's own chunk + stage odd-parity peer chunks.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2RootScatterSI(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    const int8_t* __restrict__ sendbuff,
    size_t totalBytes,
    int nRanks, int root,
    size_t chunkSlices,
    int suWarpsPerBlock,
    int siWarpsPerBlock,
    const DpxKernelState& st) {

  const int siParity = (root % 2) ^ 1;
  const int nSiPeers = v2ParityPeerCount(nRanks, root, siParity);
  const int siWarp = st.warp - suWarpsPerBlock;

  const int totalSiInRow = (int)gridDim.x * siWarpsPerBlock;
  int siWarpsPerPeer = totalSiInRow > nSiPeers ? totalSiInRow / nSiPeers : 1;
  if (siWarpsPerPeer > siWarpsPerBlock) siWarpsPerPeer = siWarpsPerBlock;
  const int siPeersPerBlock = siWarpsPerBlock / siWarpsPerPeer;
  const int piLocal    = siWarp / siWarpsPerPeer;
  const int warpInPeer = siWarp % siWarpsPerPeer;
  const int totalSiPeersPerRow = (int)gridDim.x * siPeersPerBlock;

  for (int pi = (int)blockIdx.x * siPeersPerBlock + piLocal;
       pi < nSiPeers; pi += totalSiPeersPerRow) {
    const int peer = v2ParityPeerRank(pi, siParity, root, nRanks);
    const int col  = v2PeerToCol(peer, root);

    uint64_t* dst;
    if (st.lane == 0 && blockIdx.x == 0 && blockIdx.y == 0 && st.warp == suWarpsPerBlock)
      printf("V2_ROOT_SI peer=%d col=%d isRootSib=%d\n", peer, col, peer==st.rootSib?1:0);
    if (peer == st.rootSib) {
      dst = reinterpret_cast<uint64_t*>(peerScratch[st.rootSib]) + st.bankWords;
    } else {
      dst = reinterpret_cast<uint64_t*>(peerScratch[st.rootSib]) + st.gatherOff +
            (uint64_t)peer * st.slotWireWords;
    }

    const size_t gwarp_si   = (size_t)blockIdx.y * (size_t)siWarpsPerPeer + (size_t)warpInPeer;
    const size_t wstride_si = (size_t)gridDim.y * (size_t)siWarpsPerPeer;
    for (size_t s = gwarp_si; s < chunkSlices; s += wstride_si) {
      const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
      const size_t dOff    = ((size_t)col * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
      const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice
                               ? (int)rem : kDdaLL128DataBytesPerSlice;
      uint64_t regs[kDdaLL128WordsPerThread];
      if (elt > 0)
        ddaLL128LoadRegsBatched<int8_t>(regs, sendbuff + dOff, elt, st.lane, st.flagLane);
      else
        for (int u = 0; u < kDdaLL128WordsPerThread; ++u) regs[u] = 0;
      ddaLL128StoreWire(dst + wireOff, regs, st.flag, st.flagLane);
      if (elt > 0 && sendbuff != reinterpret_cast<const int8_t*>(recvbuff))
        ddaLL128StoreRegs<int8_t>(recvbuff + dOff, regs, elt, st.lane, st.flagLane);
    }
  }
  if (st.lane == 0 && blockIdx.x == 0 && blockIdx.y == 0)
    printf("V2_ROOT_SI_DONE warp=%d nSiPeers=%d\n", st.warp, v2ParityPeerCount(nRanks, root, (root%2)^1));
#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// RootSib SU: cut-through forward staged chunks to rootSib-parity peers.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2RootSibForwardSU(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int nRanks, int root,
    size_t chunkSlices,
    int warpsPerPeer,
    int peersPerBlock,
    DdaKernelParams params,
    const DpxKernelState& st) {

  const int sibParity = selfRank % 2;
  const int suWarp     = st.warp;
  const int peerIdx    = suWarp / warpsPerPeer;
  const int warpInPeer = suWarp % warpsPerPeer;

  const int globalPeerIdx = (int)blockIdx.x * peersPerBlock + peerIdx;
  // rootSib-parity non-root peers EXCLUDING rootSib itself
  const int nForwardPeers = v2ParityPeerCount(nRanks, root, sibParity) - 1;
  if (globalPeerIdx >= nForwardPeers) return;

  // Enumerate rootSib-parity non-roots, skip rootSib
  const int sibIdxInParity = selfRank < root ? selfRank / 2 : selfRank / 2 - (root % 2 == sibParity ? 1 : 0);
  int adjustedIdx = globalPeerIdx < sibIdxInParity ? globalPeerIdx : globalPeerIdx + 1;
  // But rootSib is already excluded from root... hmm, let me think.
  // v2ParityPeerRank enumerates parity-p non-roots (skipping root only).
  // For rootSib's parity: the set includes rootSib itself.
  // We want to skip rootSib (self) in the forward targets.
  // selfIdxInParity: rootSib's position in its parity sequence (excluding root).
  const int selfIdxInParity2 = (selfRank < root) ? selfRank / 2
                             : (root % 2 == sibParity) ? selfRank / 2 - 1 : selfRank / 2;
  adjustedIdx = globalPeerIdx < selfIdxInParity2 ? globalPeerIdx : globalPeerIdx + 1;
  const int peer = v2ParityPeerRank(adjustedIdx, sibParity, root, nRanks);
  const int col  = v2PeerToCol(peer, root);

  const uint64_t* stagingSrc =
    reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + st.gatherOff +
    (uint64_t)peer * st.slotWireWords;
  uint64_t* scatterDst = reinterpret_cast<uint64_t*>(peerScratch[peer]) + st.bankWords;
  if (st.lane == 0 && blockIdx.x == 0 && blockIdx.y == 0 && st.warp == 0)
    printf("V2_SIBFWD peer=%d nFwd=%d staging=%p scatter=%p\n", peer, nForwardPeers, (void*)stagingSrc, (void*)scatterDst);

  const size_t gwarp_su   = (size_t)blockIdx.y * (size_t)warpsPerPeer + (size_t)warpInPeer;
  const size_t wstride_su = (size_t)gridDim.y * (size_t)warpsPerPeer;

  for (size_t s = gwarp_su; s < chunkSlices; s += wstride_su) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(stagingSrc + wireOff, vr, st.flag, st.lane, params))
      break;
    ddaLL128StoreWire(scatterDst + wireOff, vr, st.flag, st.flagLane);
    ddaLL128ClearWire(const_cast<uint64_t*>(stagingSrc) + wireOff, st.lane);

    const size_t dOff = ((size_t)col * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem  = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt  = rem < (size_t)kDdaLL128DataBytesPerSlice
                          ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, st.lane, st.flagLane);
  }
}

// ---------------------------------------------------------------------------
// RootSib SI: receive own chunk from root's SI delivery.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2RootSibReceiveOwnChunk(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int root,
    size_t chunkSlices,
    int suWarpsPerBlock,
    int siWarpsPerBlock,
    DdaKernelParams params,
    const DpxKernelState& st) {

  const int siWarp = st.warp - suWarpsPerBlock;
  const int selfCol = v2PeerToCol(selfRank, root);

  const uint64_t* myScatter =
    reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + st.bankWords;
  if (st.lane == 0 && blockIdx.x == 0 && blockIdx.y == 0)
    printf("V2_SIBRECV warp=%d selfCol=%d scatter=%p\n", st.warp, selfCol, (void*)myScatter);

  const size_t gwarp_si   = (size_t)blockIdx.y * (size_t)siWarpsPerBlock + (size_t)siWarp;
  const size_t wstride_si = (size_t)gridDim.y * (size_t)siWarpsPerBlock;

  for (size_t s = gwarp_si; s < chunkSlices; s += wstride_si) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
    const size_t dOff    = ((size_t)selfCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice
                             ? (int)rem : kDdaLL128DataBytesPerSlice;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, st.flag, st.lane, params))
      break;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, st.lane, st.flagLane);
  }
}

// ---------------------------------------------------------------------------
// Root completion poll: poll scatter slot for padding from N-1 non-roots.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2RootCompletionPoll(
    int8_t* const* __restrict__ peerScratch,
    int selfRank, int root, int nPeers,
    int nwarps,
    DdaKernelParams params,
    const DpxKernelState& st) {

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int totalBlk    = (int)(gridDim.x * gridDim.y);
  const size_t gwarp_c   = (size_t)flatBlockId * (size_t)nwarps + (size_t)st.warp;
  const size_t wstride_c = (size_t)totalBlk * (size_t)nwarps;

  for (size_t pi = gwarp_c; pi < (size_t)nPeers; pi += wstride_c) {
    const int col = (int)pi;
    const uint64_t* myScatterComp =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + st.bankWords +
      (uint64_t)col * (uint64_t)kDdaLL128WireWordsPerSlice;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (ddaLL128PollWireBatched(myScatterComp + 2 * st.lane, vr, st.flag, st.lane, params))
      ddaLL128ClearWire(const_cast<uint64_t*>(myScatterComp) + 2 * st.lane, st.lane);
  }
}

// ---------------------------------------------------------------------------
// Non-root SU: fan out own chunk to same-parity peers + rootSib.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootFanOutSU(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    const uint64_t* __restrict__ myScatter,
    int selfRank, int selfCol, int selfParity,
    int nRanks, int root,
    size_t chunkSlices,
    int warpsPerPeer,
    int peersPerBlock,
    DdaKernelParams params,
    const DpxKernelState& st) {

  const int suWarp     = st.warp;
  const int peerIdx    = suWarp / warpsPerPeer;
  const int warpInPeer = suWarp % warpsPerPeer;

  const int globalPeerIdx = (int)blockIdx.x * peersPerBlock + peerIdx;

  // Target count: same-parity non-roots excluding self + rootSib (if cross-parity)
  const int sameParityExclSelf = v2ParityPeerCount(nRanks, root, selfParity) - 1;
  const bool addRootSib = (selfParity != st.rootSib % 2);
  const int suTargetCount = sameParityExclSelf + (addRootSib ? 1 : 0);

  if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
    printf("V2_FAN[%d] parity=%d sameExcl=%d addSib=%d suTgt=%d\n",
           selfRank, selfParity, sameParityExclSelf, addRootSib?1:0, suTargetCount);
  if (globalPeerIdx >= suTargetCount) return;

  int tgtRank;
  if (addRootSib && globalPeerIdx >= sameParityExclSelf) {
    tgtRank = st.rootSib;
  } else {
    const int selfIdxInParity = (selfRank < root) ? selfRank / 2
                              : (root % 2 == selfParity) ? selfRank / 2 - 1 : selfRank / 2;
    const int adjustedIdx = globalPeerIdx < selfIdxInParity ? globalPeerIdx : globalPeerIdx + 1;
    tgtRank = v2ParityPeerRank(adjustedIdx, selfParity, root, nRanks);
  }

  if (st.lane == 0 && blockIdx.x == 0 && blockIdx.y == 0 && st.warp == 0)
    printf("V2_FAN_TGT[%d] warp=%d tgt=%d globalIdx=%d\n", selfRank, st.warp, tgtRank, globalPeerIdx);
  uint64_t* tgtGather =
    reinterpret_cast<uint64_t*>(peerScratch[tgtRank]) + st.gatherOff +
    (uint64_t)selfRank * st.slotWireWords;

  const size_t gwarp_su   = (size_t)blockIdx.y * (size_t)warpsPerPeer + (size_t)warpInPeer;
  const size_t wstride_su = (size_t)gridDim.y * (size_t)warpsPerPeer;

  for (size_t s = gwarp_su; s < chunkSlices; s += wstride_su) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, st.flag, st.lane, params))
      break;
    ddaLL128StoreWire(tgtGather + wireOff, vr, st.flag, st.flagLane);

    const size_t dOff = ((size_t)selfCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem  = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt  = rem < (size_t)kDdaLL128DataBytesPerSlice
                          ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, st.lane, st.flagLane);
  }
}

// ---------------------------------------------------------------------------
// Non-root SI: relay own chunk to in-package sibling.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootRelaySI(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    const uint64_t* __restrict__ myScatter,
    int selfRank, int sibling, int selfCol,
    size_t chunkSlices,
    int suWarpsPerBlock,
    int siWarpsPerBlock,
    DdaKernelParams params,
    const DpxKernelState& st) {

  const int siWarp = st.warp - suWarpsPerBlock;

  // For rootSib: sibling = root. Root has all data. Send padding only (1 slice).
  // For other non-roots: relay full chunk to sibling's gather slot.
  const bool sibIsRoot = (sibling == st.root);

  uint64_t* sibGather =
    reinterpret_cast<uint64_t*>(peerScratch[sibling]) + st.gatherOff +
    (uint64_t)selfRank * st.slotWireWords;

  const size_t gwarp_si   = (size_t)blockIdx.y * (size_t)siWarpsPerBlock + (size_t)siWarp;
  const size_t wstride_si = (size_t)gridDim.y * (size_t)siWarpsPerBlock;

  for (size_t s = gwarp_si; s < chunkSlices; s += wstride_si) {
    const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
    uint64_t vr[kDdaLL128WordsPerThread];
    if (!ddaLL128PollWireBatched(myScatter + wireOff, vr, st.flag, st.lane, params))
      break;
    if (!sibIsRoot)
      ddaLL128StoreWire(sibGather + wireOff, vr, st.flag, st.flagLane);

    const size_t dOff = ((size_t)selfCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
    const size_t rem  = totalBytes > dOff ? totalBytes - dOff : 0;
    const int    elt  = rem < (size_t)kDdaLL128DataBytesPerSlice
                          ? (int)rem : kDdaLL128DataBytesPerSlice;
    if (elt > 0)
      ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, st.lane, st.flagLane);
  }
}

// ---------------------------------------------------------------------------
// Non-root gather: poll gather slots from all non-root peers.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootGather(
    int8_t* const* __restrict__ peerScratch,
    int8_t* __restrict__ recvbuff,
    size_t totalBytes,
    int selfRank, int sibling, int selfParity, int selfCol,
    int nRanks, int root, int nwarps,
    size_t chunkSlices,
    DdaKernelParams params,
    const DpxKernelState& st) {

  const int nPeers = nRanks - 1;
  const int nGatherPeers = nPeers - 1;
  const size_t peerWarp       = (size_t)blockIdx.x * (size_t)nwarps + (size_t)st.warp;
  const size_t totalPeerWarps = (size_t)gridDim.x * (size_t)nwarps;

  const bool sibIsRoot = (sibling == root);

  for (int pi = (int)peerWarp; pi < nGatherPeers; pi += (int)totalPeerWarps) {
    const int adjustedPi = pi < selfCol ? pi : pi + 1;
    const int r = v2ColToPeer(adjustedPi, root);
    const int peerCol = v2PeerToCol(r, root);
    const bool isSameParity = ((r % 2) == selfParity);

    const uint64_t* myGather =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + st.gatherOff +
      (uint64_t)r * st.slotWireWords;

    uint64_t* sibRelay = nullptr;
    if (isSameParity && !sibIsRoot) {
      sibRelay = reinterpret_cast<uint64_t*>(peerScratch[sibling]) + st.gatherOff +
                 (uint64_t)r * st.slotWireWords;
    }

    for (size_t s = (size_t)blockIdx.y; s < chunkSlices; s += (size_t)gridDim.y) {
      const size_t wireOff = s * (size_t)kDdaLL128WireWordsPerSlice + 2 * st.lane;
      const size_t dOff    = ((size_t)peerCol * chunkSlices + s) * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem     = totalBytes > dOff ? totalBytes - dOff : 0;
      const int    elt     = rem < (size_t)kDdaLL128DataBytesPerSlice
                               ? (int)rem : kDdaLL128DataBytesPerSlice;
      uint64_t vr[kDdaLL128WordsPerThread];
      if (!ddaLL128PollWireBatched(myGather + wireOff, vr, st.flag, st.lane, params))
        break;
      if (elt > 0)
        ddaLL128StoreRegs<int8_t>(recvbuff + dOff, vr, elt, st.lane, st.flagLane);
      if (sibRelay)
        ddaLL128StoreWire(sibRelay + wireOff, vr, st.flag, st.flagLane);
      ddaLL128ClearWire(const_cast<uint64_t*>(myGather) + wireOff, st.lane);
    }
  }
}

// ---------------------------------------------------------------------------
// Non-root completion: write padding to root's scatter slot.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ddaDpxV2NonRootCompletion(
    int8_t* const* __restrict__ peerScratch,
    int selfRank, int root,
    const DpxKernelState& st) {

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int nwarps = (int)(blockDim.x / kDdaLL128Warp);
  const size_t gwarp_p = (size_t)flatBlockId * (size_t)nwarps + (size_t)st.warp;
  if (gwarp_p != 0) return;

  uint64_t padding[kDdaLL128WordsPerThread];
  for (int u = 0; u < kDdaLL128WordsPerThread; ++u) padding[u] = 0;

  const int selfCol = v2PeerToCol(selfRank, root);
  uint64_t* rootScatter =
    reinterpret_cast<uint64_t*>(peerScratch[root]) + st.bankWords +
    (uint64_t)selfCol * (uint64_t)kDdaLL128WireWordsPerSlice;
  ddaLL128StoreWire(rootScatter + 2 * st.lane, padding, st.flag, st.flagLane);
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

  const int nRanks   = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const int nPeers   = nRanks - 1;

  const int rootLocal = root % 2;
  const int rootSib   = root - rootLocal + (1 - rootLocal);

  const bool isRoot    = (selfRank == root);
  const bool isRootSib = (selfRank == rootSib);

  const int tid      = threadIdx.x;
  const int nthreads = blockDim.x;
  const int lane     = tid % kDdaLL128Warp;
  const int warp     = tid / kDdaLL128Warp;
  const int nwarps   = nthreads / kDdaLL128Warp;
  const bool flagLane = ddaLL128IsFlagLane(lane);

  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int totalBlk    = (int)(gridDim.x * gridDim.y);

  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag   = ((uint64_t)flag32 << 32) | (uint64_t)flag32;

  const uint64_t bankWords   = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
  const size_t slotWireWords = chunkSlices * (size_t)kDdaLL128WireWordsPerSlice;
  const uint64_t gatherOff   = bankWords + slotWireWords;

  const bool isSU = (warp < suWarpsPerBlock);

  const DpxKernelState st = {rootSib, root, warp, lane, flagLane,
                             flag, bankWords, gatherOff, slotWireWords};

  const int selfParity = selfRank % 2;
  const int sibling    = selfRank ^ 1;

  if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
    printf("V2_E[%d] root=%d rootSib=%d cs=%zu nPeers=%d flag=%u grid=%d,%d\n",
           selfRank, root, rootSib, (size_t)chunkSlices, nPeers, flag32, (int)gridDim.x, (int)gridDim.y);

  // =========================================================================
  // ROOT path
  // =========================================================================
  if (isRoot) {
    if (isSU) {
      ddaDpxV2RootScatterSU(peerScratch, recvbuff, sendbuff, totalBytes,
                            nRanks, root, chunkSlices, warpsPerPeer, peersPerBlock, st);
    } else {
      ddaDpxV2RootScatterSI(peerScratch, recvbuff, sendbuff, totalBytes,
                            nRanks, root, chunkSlices, suWarpsPerBlock, siWarpsPerBlock, st);
    }

    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
      printf("V2_R[%d] scatter_done\n", selfRank);
    ddaDpxV2RootCompletionPoll(peerScratch, selfRank, root, nPeers,
                               nwarps, params, st);
  }

  // =========================================================================
  // ROOTSIB path: scatter phase (forward + receive), then allgather as non-root
  // =========================================================================
  else if (isRootSib) {
    const int selfCol = v2PeerToCol(selfRank, root);
    const uint64_t* myScatter =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords;

    // --- Scatter phase ---
    if (isSU) {
      ddaDpxV2RootSibForwardSU(peerScratch, recvbuff, totalBytes,
                               selfRank, nRanks, root, chunkSlices,
                               warpsPerPeer, peersPerBlock, params, st);
    } else {
      ddaDpxV2RootSibReceiveOwnChunk(peerScratch, recvbuff, totalBytes,
                                      selfRank, root, chunkSlices,
                                      suWarpsPerBlock, siWarpsPerBlock, params, st);
    }

    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
      printf("V2_S[%d] scatter_done, entering allgather\n", selfRank);
    // --- Allgather phase (same as any non-root) ---
    if (isSU) {
      ddaDpxV2NonRootFanOutSU(peerScratch, recvbuff, totalBytes, myScatter,
                              selfRank, selfCol, selfParity,
                              nRanks, root, chunkSlices,
                              warpsPerPeer, peersPerBlock, params, st);
    } else {
      ddaDpxV2NonRootRelaySI(peerScratch, recvbuff, totalBytes, myScatter,
                             selfRank, sibling, selfCol, chunkSlices,
                             suWarpsPerBlock, siWarpsPerBlock, params, st);
    }

    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
      printf("V2_S[%d] allgather fanout done, entering gather nGatherPeers=%d\n", selfRank, nPeers-1);
    ddaDpxV2NonRootGather(peerScratch, recvbuff, totalBytes,
                          selfRank, sibling, selfParity, selfCol,
                          nRanks, root, nwarps, chunkSlices, params, st);

    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
      printf("V2_S[%d] gather done\n", selfRank);
    ddaDpxV2NonRootCompletion(peerScratch, selfRank, root, st);
    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
      printf("V2_N[%d] done\n", selfRank);
  }

  // =========================================================================
  // NON-ROOT path (ranks other than root and rootSib)
  // =========================================================================
  else {
    const int selfCol = v2PeerToCol(selfRank, root);
    const uint64_t* myScatter =
      reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords;

    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
      printf("V2_N[%d] entering fanout\n", selfRank);
    // --- Fan-out with warp specialization ---
    if (isSU) {
      ddaDpxV2NonRootFanOutSU(peerScratch, recvbuff, totalBytes, myScatter,
                              selfRank, selfCol, selfParity,
                              nRanks, root, chunkSlices,
                              warpsPerPeer, peersPerBlock, params, st);
    } else {
      ddaDpxV2NonRootRelaySI(peerScratch, recvbuff, totalBytes, myScatter,
                             selfRank, sibling, selfCol, chunkSlices,
                             suWarpsPerBlock, siWarpsPerBlock, params, st);
    }

    ddaDpxV2NonRootGather(peerScratch, recvbuff, totalBytes,
                          selfRank, sibling, selfParity, selfCol,
                          nRanks, root, nwarps, chunkSlices, params, st);

    ddaDpxV2NonRootCompletion(peerScratch, selfRank, root, st);
  }

  if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0)
    printf("V2_F[%d]\n", selfRank);
#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
  __syncthreads();
  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, totalBlk, flag32);
}

} // namespace dda::common
