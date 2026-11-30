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

// Peer-phased schedule of the peer-major TDM push (groups = K of RCCL_DDA_A2A_TDM_PEERS_IN_FLIGHT, 0 < K < nRanks - 1).
// The nRanks - 1 non-self offsets are dealt to `groups` groups: group g takes offsets g + 1, g + 1 + groups, ... one
// after the other (its phases). Offset slots number the offsets group by group, so group g owns the slots
// [ddaA2ATdmPhaseFirstSlot(g), + ddaA2ATdmPhases(g)) and gets as many blocksPerPeer push blocks (and drain blocks) as
// it has phases: the grid and the work per block stay the default kernel's. Every rank derives the same schedule, and
// each push block writes to one peer at a time, so a rank targets about `groups` peers at once and each destination
// hears from about `groups` sources. The blocks of a group are not synchronized between phases: not a hard cap.

// Phases (offsets) of group g.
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

// Offset that group g pushes in phase q.
__host__ __device__ constexpr int ddaA2ATdmPhaseOffset(int groups, int g, int q) {
  return g + 1 + q * groups;
}

#if TDM_SUPPORTED
// Entry wait of the peer-phased push: rank `from` posted at least the launch's epoch in this block's slot (a later
// piece of its may already be there). epochWaitPiece waits for epoch + 2 + piece, so piece 0 of epoch - 2 asks for the
// epoch itself (unsigned wrap is exact); FabricGpuBarrier stays as it is.
__device__ __forceinline__ void ddaA2ATdmPhasedWaitEntry(FabricGpuBarrier& barrier, int from,
                                                         FabricGpuBarrier::FlagType epoch) {
  barrier.epochWaitPiece(barrier.epochFlagFrom(from), epoch - 2u, 0);
}

// The work of one block of the peer-phased push for rank selfRank: every argument but `groups` is the default kernel's
// (ddaAllToAllFabricTdmPushPeer), and so are the grid (nRanks * blocksPerPeer push blocks, then drain * (nRanks - 1)
// drain blocks), the tiles, the LDS windows, the scratch slots and the results. Needs drain > 0 and epoch flags.
// - Blocks [0, blocksPerPeer) are the default kernel's group 0: own chunk to own scratch and back to recvbuff.
// - Push block j of group g (ids = phases * blocksPerPeer blocks) plays identity j of each of the group's offsets in
//   turn: its waves take UnrollPeers tiles from (j * warps + warp) * UnrollPeers on, stride ids * warps * UnrollPeers,
//   cut into pieces as the default does. It posts every piece in its own flag slot, piece p of phase q as piece index
//   q * pieces + p, so one slot carries all of its phases in increasing order and every value stays below the next
//   launch's epoch (epochEnd gets span = maxPhases * pieces, so the next launch's epoch is epoch + span + 2).
// - Entry: at start a push block posts the launch's epoch (the lowest value of the launch) to the source rank of every
//   phase, then waits only for the peer of each phase to have posted it. A post never waits, so no rank waits for
//   another rank's later phase. An entry and a piece that share a slot (2k = nRanks, or k + k' = nRanks across phases)
//   stay ordered because every entry is posted before the block's first piece.
// - Drain block i of group g (phases * drain blocks) follows the same phases, waiting for each identity's pieces in
//   the source's push block slot (identities i, i + phases * drain, ...) and copying them out of this rank's scratch.
// Deadlock-free with every block resident (as the default kernel): drain blocks only wait for piece posts, push blocks
// only for entries, which every block posts before its first wait, and no push block waits for a drain block.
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
  // Every value this launch posts is below epoch + 2 + maxPhases * pieces (group 0 has the most phases).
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

  const FabricGpuBarrier::FlagType epoch = barrier.epochBegin();
  if (blockIdx.x >= pushBlocks) {
    // Drain block i of group g.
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
    // Push block j of group g.
    const unsigned t = blockIdx.x - static_cast<unsigned>(blocksPerPeer);
    const int g = ddaA2ATdmPhaseGroup(nRanks, groups, static_cast<int>(t / static_cast<unsigned>(blocksPerPeer)));
    const int firstSlot = ddaA2ATdmPhaseFirstSlot(nRanks, groups, g);
    const int phases = ddaA2ATdmPhases(nRanks, groups, g);
    const size_t j = t - static_cast<unsigned>(firstSlot * blocksPerPeer);
    const size_t stride = static_cast<size_t>(phases * blocksPerPeer) * warps * UnrollPeers;
    const size_t first = (j * warps + warp) * UnrollPeers;
    cutPieces(stride);
    // Entries of every phase first: the launch's epoch, so a later piece in the same slot still raises the value.
    for (int q = 0; q < phases; ++q) {
      barrier.epochPost((selfRank - ddaA2ATdmPhaseOffset(groups, g, q) + nRanks) % nRanks, epoch);
    }
    const size_t selfOff = static_cast<size_t>(selfRank) * bytesPerRank;
    for (int q = 0; q < phases; ++q) {
      const int peer = (selfRank + ddaA2ATdmPhaseOffset(groups, g, q)) % nRanks;
      // peer started this launch, so every earlier kernel's reads of its scratch are done.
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

// Peer-phased peer-major TDM push (RCCL_DDA_A2A_TDM_PEERS_IN_FLIGHT): ddaAllToAllFabricTdmPushPeer's launch with
// `groups` appended; see ddaA2ATdmPushPeerPhasedBody. All ranks must launch it with the same groups.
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
