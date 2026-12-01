/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/alltoall/alltoall_dda_fabric_tdm.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "tdm/tdmCopy.h"

namespace dda::common {

// Peer-phased schedule: the nRanks - 1 peer offsets go to `groups` (= K) groups; group g takes g + 1, g + 1 + groups...

// Phases (offsets) of group g; it owns that many offset slots and sets of blocksPerPeer push and drain blocks.
__host__ __device__ constexpr int ddaA2ATdmPhases(int nRanks, int groups, int g) {
  return (nRanks - 2 - g) / groups + 1;
}

// First offset slot of group g: the phases of groups 0 .. g - 1.
__host__ __device__ constexpr int ddaA2ATdmPhaseFirstSlot(int nRanks, int groups, int g) {
  const int perGroup = (nRanks - 1) / groups;
  const int extra = (nRanks - 1) % groups;
  return g * perGroup + (g < extra ? g : extra);
}

// Group that owns offset slot `slot` (0 <= slot < nRanks - 1).
__host__ __device__ constexpr int ddaA2ATdmPhaseGroup(int nRanks, int groups, int slot) {
  const int perGroup = (nRanks - 1) / groups;
  const int extra = (nRanks - 1) % groups;
  const int bigSlots = extra * (perGroup + 1);
  return slot < bigSlots ? slot / (perGroup + 1) : extra + (slot - bigSlots) / perGroup;
}

// Offset that group g pushes in phase q. A push block streams one peer at a time; groups do not sync between phases.
__host__ __device__ constexpr int ddaA2ATdmPhaseOffset(int groups, int g, int q) {
  return g + 1 + q * groups;
}

#if TDM_SUPPORTED
// Entry wait: `from` posted at least this launch's epoch in this slot. epochWaitPiece wants epoch + 2 + piece, so pass
// epoch - 2u (exact wrap).
__device__ __forceinline__ void ddaA2ATdmPhasedWaitEntry(FabricGpuBarrier& barrier, int from,
                                                         FabricGpuBarrier::FlagType epoch) {
  barrier.epochWaitPiece(barrier.epochFlagFrom(from), epoch - 2u, 0);
}

// One block of the peer-phased push. Arguments, grid, tiles, LDS windows and scratch slots match
// ddaAllToAllFabricTdmPushPeer. Needs drain > 0 and epoch flags.
template <int TileBytes, int UnrollPeers>
__device__ __forceinline__ void ddaA2ATdmPushPeerPhasedBody(uint8_t* const* __restrict__ peerScratch,
                                                            uint8_t* __restrict__ recvbuff,
                                                            const uint8_t* __restrict__ sendbuff, size_t bytesPerRank,
                                                            int selfRank, int nRanks, int blocksPerPeer,
                                                            unsigned pieces, unsigned drain, int groups,
                                                            FabricGpuBarrier& barrier) {
  extern __shared__ __attribute__((aligned(128))) uint8_t ddaA2ATdmPhasedSmem[];
  // TDM descriptors live in SGPRs, so the wave id that selects the LDS window must be wave-uniform.
  const int warp = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / warpSize));
  const size_t warps = blockDim.x / warpSize;
  uint8_t* window = ddaA2ATdmPhasedSmem + static_cast<size_t>(warp) * kDdaA2ATdmWindowBytes;

  const size_t nTiles = (bytesPerRank + TileBytes - 1) / TileBytes;
  const unsigned pushBlocks = static_cast<unsigned>(nRanks * blocksPerPeer);
  // Group 0 has the most phases. Every value this launch posts is at most epoch + 1 + span, below the next epoch.
  const unsigned span = static_cast<unsigned>(ddaA2ATdmPhases(nRanks, groups, 0)) * pieces;

  // Pieces of an identity whose waves stride over `stride` tiles, as the default kernel cuts them.
  size_t perPiece = 1;
  size_t nPieces = 1;
  auto cutPieces = [&](size_t stride) {
    const size_t nRounds = (nTiles + stride - 1) / stride;
    perPiece = (nRounds + pieces - 1) / pieces;
    nPieces = (nRounds + perPiece - 1) / perPiece;
  };
  auto pieceBegin = [&](size_t first, size_t stride, size_t p) { return first + p * perPiece * stride; };

  // Deadlock-free with every block resident: drain blocks wait only for pieces, push blocks only for entries, and
  // every push block posts its entries before its first wait.
  const FabricGpuBarrier::FlagType epoch = barrier.epochBegin();
  if (blockIdx.x >= pushBlocks) {
    // Drain block i of group g follows its phases, copying identities i, i + phases * drain, ... out of own scratch.
    const unsigned idx = blockIdx.x - pushBlocks;
    const int g = ddaA2ATdmPhaseGroup(nRanks, groups, static_cast<int>(idx / drain));
    const int firstSlot = ddaA2ATdmPhaseFirstSlot(nRanks, groups, g);
    const int phases = ddaA2ATdmPhases(nRanks, groups, g);
    const unsigned i = idx - static_cast<unsigned>(firstSlot) * drain;
    const unsigned lanes = static_cast<unsigned>(phases) * drain;
    const unsigned ids = static_cast<unsigned>(phases * blocksPerPeer);
    const int srcBlock0 = blocksPerPeer + firstSlot * blocksPerPeer;
    const size_t stride = static_cast<size_t>(ids) * warps * UnrollPeers;
    cutPieces(stride);
    for (int q = 0; q < phases; ++q) {
      const int r = ddaA2ATdmPhaseOffset(groups, g, q);
      const int fromRank = (selfRank - r + nRanks) % nRanks;
      const size_t fromOff = static_cast<size_t>(fromRank) * bytesPerRank;
      for (size_t p = 0; p < nPieces; ++p) {
        for (unsigned j = i; j < ids; j += lanes) {
          barrier.epochWaitPiece(barrier.epochFlagFrom(fromRank, srcBlock0 + static_cast<int>(j)), epoch,
                                 static_cast<unsigned>(q) * pieces + static_cast<unsigned>(p));
          const size_t jFirst = (static_cast<size_t>(j) * warps + warp) * UnrollPeers;
          ddaA2ATdmPeerCopy<kDdaA2ATdmSysPolicy, kDdaA2ATdmDevPolicy, TileBytes, UnrollPeers>(
              window, recvbuff + fromOff, peerScratch[selfRank] + fromOff, pieceBegin(jFirst, stride, p),
              pieceBegin(jFirst, stride, p + 1), stride, nTiles, bytesPerRank);
        }
      }
    }
    barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>();
    barrier.epochEnd(epoch, span);
    return;
  }

  if (blockIdx.x < static_cast<unsigned>(blocksPerPeer)) {
    // Group 0 of the default kernel: this rank's own chunk through its own scratch slot, drained by the same block.
    const size_t stride = static_cast<size_t>(blocksPerPeer) * warps * UnrollPeers;
    const size_t first = (static_cast<size_t>(blockIdx.x) * warps + warp) * UnrollPeers;
    cutPieces(stride);
    const size_t selfOff = static_cast<size_t>(selfRank) * bytesPerRank;
    uint8_t* const slot = peerScratch[selfRank] + selfOff;
    for (size_t p = 0; p <= nPieces; ++p) {
      if (p < nPieces) {
        ddaA2ATdmPeerCopy<kDdaA2ATdmDevPolicy, kDdaA2ATdmSysPolicy, TileBytes, UnrollPeers>(
            window, slot, sendbuff + selfOff, pieceBegin(first, stride, p), pieceBegin(first, stride, p + 1), stride,
            nTiles, bytesPerRank);
      }
      if (p > 0) {
        barrier.epochWaitPiece(barrier.epochFlagFrom(selfRank), epoch, static_cast<unsigned>(p - 1));
        ddaA2ATdmPeerCopy<kDdaA2ATdmSysPolicy, kDdaA2ATdmDevPolicy, TileBytes, UnrollPeers>(
            window, recvbuff + selfOff, slot, pieceBegin(first, stride, p - 1), pieceBegin(first, stride, p), stride,
            nTiles, bytesPerRank);
      }
      if (p < nPieces) {
        barrier.epochPostPiece(selfRank, epoch, static_cast<unsigned>(p));
      }
    }
  } else {
    // Push block j of group g plays identity j per phase's peer in turn; phase q's piece p is index q * pieces + p.
    const unsigned t = blockIdx.x - static_cast<unsigned>(blocksPerPeer);
    const int g = ddaA2ATdmPhaseGroup(nRanks, groups, static_cast<int>(t / static_cast<unsigned>(blocksPerPeer)));
    const int firstSlot = ddaA2ATdmPhaseFirstSlot(nRanks, groups, g);
    const int phases = ddaA2ATdmPhases(nRanks, groups, g);
    const size_t j = t - static_cast<unsigned>(firstSlot * blocksPerPeer);
    const size_t stride = static_cast<size_t>(phases * blocksPerPeer) * warps * UnrollPeers;
    const size_t first = (j * warps + warp) * UnrollPeers;
    cutPieces(stride);
    // Every entry (the launch's epoch) goes out before the first piece, so a slot shared with a piece only rises.
    for (int q = 0; q < phases; ++q) {
      barrier.epochPost((selfRank - ddaA2ATdmPhaseOffset(groups, g, q) + nRanks) % nRanks, epoch);
    }
    const size_t selfOff = static_cast<size_t>(selfRank) * bytesPerRank;
    for (int q = 0; q < phases; ++q) {
      const int peer = (selfRank + ddaA2ATdmPhaseOffset(groups, g, q)) % nRanks;
      // peer started this launch, so earlier kernels' reads of its scratch are done. Posts never wait on later phases.
      ddaA2ATdmPhasedWaitEntry(barrier, peer, epoch);
      uint8_t* const dst = peerScratch[peer] + selfOff;
      const uint8_t* const src = sendbuff + static_cast<size_t>(peer) * bytesPerRank;
      for (size_t p = 0; p < nPieces; ++p) {
        ddaA2ATdmPeerCopy<kDdaA2ATdmDevPolicy, kDdaA2ATdmSysPolicy, TileBytes, UnrollPeers>(
            window, dst, src, pieceBegin(first, stride, p), pieceBegin(first, stride, p + 1), stride, nTiles,
            bytesPerRank);
        barrier.epochPostPiece(peer, epoch, static_cast<unsigned>(q) * pieces + static_cast<unsigned>(p));
      }
    }
  }

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>();
  barrier.epochEnd(epoch, span);
}
#endif

// Peer-phased TDM push: ddaAllToAllFabricTdmPushPeer's launch plus `groups`, which must match on all ranks.
template <int TileBytes, int UnrollPeers>
__global__ void __launch_bounds__(kDdaA2ATdmMaxWarpsPerBlock* kDdaA2ATdmWave)
ddaAllToAllFabricTdmPushPeerPhased(uint8_t* const* __restrict__ peerScratch, uint8_t* __restrict__ recvbuff,
                                   const uint8_t* __restrict__ sendbuff, size_t bytesPerRank, int selfRank, int nRanks,
                                   int blocksPerPeer, unsigned pieces, unsigned drain, FabricGpuBarrier barrier,
                                   int groups) {
  static_assert(TileBytes * UnrollPeers == kDdaA2ATdmWindowBytes, "tiles must fill one wave window");
  static_assert(TileBytes % kDdaA2ATdmAlign == 0, "tiles must be whole 256 B rows");
  static_assert(UnrollPeers < 10, "tdm unroll must be less than 10");
#if TDM_SUPPORTED
  ddaA2ATdmPushPeerPhasedBody<TileBytes, UnrollPeers>(peerScratch, recvbuff, sendbuff, bytesPerRank, selfRank, nRanks,
                                                      blocksPerPeer, pieces, drain, groups, barrier);
#else
  // Only dispatched on gfx1250; every other arch still has to compile this kernel.
  (void)peerScratch;
  (void)recvbuff;
  (void)sendbuff;
  (void)bytesPerRank;
  (void)selfRank;
  (void)nRanks;
  (void)blocksPerPeer;
  (void)pieces;
  (void)drain;
  (void)barrier;
  (void)groups;
  __builtin_trap();
#endif
}

} // namespace dda::common
