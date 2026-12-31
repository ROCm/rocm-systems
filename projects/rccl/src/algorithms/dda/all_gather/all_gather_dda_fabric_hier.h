/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical DDA all-gather for the fabric/VMM path, after agHierPush
 * (src/device/symmetric/all_gather.cuh).
 *
 * The ranks form nGroups devices of scaleIn consecutive ranks. A rank's rail is the ranks with its partition
 * index on every device; its siblings are the other ranks of its device. Each rank pushes its chunk to every
 * rail peer and to its siblings, and forwards each rail chunk it receives to its siblings, so a chunk crosses
 * into each device once. Blocks of card offset 0 copy the own chunk; a block of card offset g splits into pusher
 * warps (to the rail peer g devices ahead) and forwarder warps (from the rail peer g devices behind).
 *
 * User buffers are not registered, so every remote write lands in the receiver's scratch at the owner's slot
 * and the receiver copies it to recvbuff. A receive larger than the scratch runs in rounds that alternate
 * between its two halves.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "nccl_device/coop.h"

#include <utility>

namespace dda::common {

// Most ranks per physical device the kernel handles; DPX has two.
constexpr int kDdaAgHierMaxScaleIn = 4;
// 16 B loads each thread keeps in flight.
constexpr int kDdaAgHierUnroll = 8;

// How the blocks split over the nGroups devices, as ncclSymkAgHierG0Blocks / ncclSymkAgHierGroupBlocks: group 0
// copies with whole blocks where a pushing group forwards with half of each, so it gets about half as many blocks
// as each pushing group, and at least one.
__host__ __device__ constexpr int ddaAgHierG0Blocks(int nBlocks, int nGroups) {
  const int n = nBlocks / (2 * nGroups - 1);
  return n > 1 ? n : 1;
}
__host__ __device__ constexpr int ddaAgHierGroupBlocks(int nBlocks, int nGroups) {
  const int n = (nBlocks - ddaAgHierG0Blocks(nBlocks, nGroups)) / (nGroups - 1);
  return n > 1 ? n : 1;
}

// Spins until `word` reaches `value`. One thread calls it. The comparison is on the signed difference, like the
// barrier's own epoch waits, so it stays correct when the epoch counter wraps.
__device__ __forceinline__ void agHierWait(uint32_t* abortFlag, FabricGpuBarrier::FlagType* word,
                                           FabricGpuBarrier::FlagType value) {
  cuda::atomic_ref<FabricGpuBarrier::FlagType> ref(*word);
  uint32_t steps = 0;
  while (static_cast<int32_t>(ref.load(cuda::memory_order_relaxed) - value) < 0) {
    if (nccl::utility::testAbort(abortFlag, steps)) break;
  }
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
}

// Spins until this block's flag reaches `value` on every other rank of the package. One thread calls it.
__device__ __forceinline__ void agHierWaitPackage(uint32_t* abortFlag, const FabricGpuBarrier& barrier, int scaleIn,
                                                 int local, int card, FabricGpuBarrier::FlagType value) {
  for (int r = 0; r < scaleIn; r++) {
    if (r == local) continue;
    agHierWait(abortFlag, const_cast<FabricGpuBarrier::FlagType*>(barrier.epochFlagFrom(card * scaleIn + r)), value);
  }
}

// One 16 B line of a user buffer. kAligned=false reads and writes it at any address (the lines of scratch are always
// aligned). Whether a rank's user buffers are aligned never reaches the wire, so ranks may differ.
template <bool kAligned>
__device__ __forceinline__ uint4 ddaAgHierLoadLine(const uint4* src) {
  if constexpr (kAligned) {
    return *src;
  } else {
    uint4 v;
    __builtin_memcpy(&v, src, sizeof(v));
    return v;
  }
}

template <bool kAligned>
__device__ __forceinline__ void ddaAgHierStoreLine(uint4* dst, uint4 v) {
  if constexpr (kAligned) {
    *dst = v;
  } else {
    __builtin_memcpy(dst, &v, sizeof(v));
  }
}

// Loads 16 B lines lo, lo + stride, ... < hi of src, then hands each line to store. kSrcAligned=false loads from a
// user buffer at any address.
// Groups of kDdaAgHierUnroll lines are loaded before any of them is stored. Plain loads: a scratch line written by
// another GPU is read only after the leader's system-scope acquire of its flag and the block-scope sync that follows.
template <bool kSrcAligned, typename Store>
__device__ __forceinline__ void ddaAgHierScatter(const uint4* src, size_t lo, size_t hi, size_t stride, Store store) {
  constexpr int kUnroll = kDdaAgHierUnroll;
  size_t i = lo;
  for (; i + (kUnroll - 1) * stride < hi; i += kUnroll * stride) {
    uint4 v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) v[u] = ddaAgHierLoadLine<kSrcAligned>(src + i + u * stride);
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) store(i + u * stride, v[u]);
  }
  for (; i < hi; i += stride) store(i, ddaAgHierLoadLine<kSrcAligned>(src + i));
}

// count is the per-rank chunk in elements, a multiple of 16 B. It goes in rounds of windowLines 16 B lines; round r
// uses scratch bank r % 2, which holds one windowLines slot per rank. A rank writes its own slot to every rail peer
// and sibling and forwards each rail slot it receives to its siblings; its own slot is never written. A single round
// uses bank 0 only, so windowLines may be the whole chunk when nRanks slots of it fit the scratch.
//
// Units and chunks depend only on windowLines, the grid and maxChunkLines, so block b of every rank runs the same
// units in the same order and the flags pair blocks of equal index; bank reuse is therefore per block. Every other
// rank reads what a rank writes, so after round r a block posts release r to every other rank, and before round r
// it waits for release r - 2 from each. Piece flag values run on across units and rounds (seq), and each flag slot
// has one writer:
//   offset 0: chunk i is copied to recvbuff and the siblings, then seq + i is posted to each sibling;
//   offset g: pushers write chunk i to the rail peer g ahead and post seq + i to it; forwarders wait for seq + i
//             from the rail peer g behind, copy the chunk to recvbuff and the siblings, and post seq + i to each
//             sibling.
// The drain of the siblings' chunk i - 1 from this rank's scratch overlaps chunk i's transfer. Every wait is on
// an earlier post, so the waits cannot form a cycle.
//
// kAligned says this rank's sendbuff and recvbuff are 16 B aligned; false accesses them at any address. It picks only
// this rank's user-buffer accesses, never the tier, the wire or the flags, so ranks may differ.
template <typename T, bool kAligned = true>
__launch_bounds__(256)
  // recvbuff and sendbuff are not __restrict__: an in-place call passes sendbuff == recvbuff + selfRank * count.
  __global__ void ddaAllGatherFabricHier(T* const* __restrict__ ipcbuffs, T* recvbuff, const T* sendbuff,
                                         size_t count, int selfRank, int nRanks,
                                         int scaleIn, size_t maxChunkLines, size_t windowLines,
                                         FabricGpuBarrier barrier) {
  using FlagType = FabricGpuBarrier::FlagType;

  const size_t nLines = count * sizeof(T) / sizeof(uint4);
  const size_t nRounds = (nLines + windowLines - 1) / windowLines;
  const int nBlocks = static_cast<int>(gridDim.x);
  const int block = static_cast<int>(blockIdx.x);
  const int nGroups = nRanks / scaleIn;
  const int card = selfRank / scaleIn;
  const int local = selfRank - card * scaleIn;
  // Card `delta` steps from this one, wrapped.
  auto cardAt = [&](int delta) {
    int c = card + delta;
    if (c >= nGroups) c -= nGroups;
    else if (c < 0) c += nGroups;
    return c;
  };
  // Sibling d (1 <= d < scaleIn) is the rank d partitions after this one on its device.
  auto sibling = [&](int d) {
    int l = local + d;
    if (l >= scaleIn) l -= scaleIn;
    return card * scaleIn + l;
  };

  const int nG0Blocks = ddaAgHierG0Blocks(nBlocks, nGroups);
  const int nGroupBlocks = ddaAgHierGroupBlocks(nBlocks, nGroups);
  // Units below nUnitRows hold a block of every group, the rest a block of each pushing group.
  const int nUnitRows = nGroups * nG0Blocks;
  const int nUnits = nG0Blocks + (nGroups - 1) * nGroupBlocks;

  // Half of each block pushes and half forwards in a unit of card offset g, threads numbered over the half.
  // WARP_SIZE, not warpSize: ncclCoopWarpSpan counts warps the same way (32 on gfx1250).
  const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
  const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const int nHalfWarps = static_cast<int>(blockDim.x) / WARP_SIZE / 2;
  const bool pusher = warp < nHalfWarps;
  const bool forwarder = !pusher && warp < 2 * nHalfWarps;
  const int ht = (pusher ? warp : warp - nHalfWarps) * WARP_SIZE + lane;
  const int htn = nHalfWarps * WARP_SIZE;
  // Same half-block barrier as agHierPush. Ids 0 and 1 are this block's two halves.
  ncclCoopWarpSpan half{/*warp0=*/pusher ? 0 : nHalfWarps, /*nWarps=*/nHalfWarps, /*id=*/pusher ? 0 : 1};

  // Chunk size and count of a window for units of nUnitBlocks blocks, chunks a multiple of align lines so the
  // threads split them evenly.
  auto chunking = [&](int nUnitBlocks, size_t align) -> std::pair<size_t, size_t> {
    const size_t perBlock = (windowLines + nUnitBlocks - 1) / nUnitBlocks;
    size_t nBlockChunksMax = (perBlock + maxChunkLines - 1) / maxChunkLines;
    if (nBlockChunksMax == 0) nBlockChunksMax = 1;
    const size_t want = nBlockChunksMax * nUnitBlocks;
    const size_t chunkLines = ((windowLines + want - 1) / want + align - 1) / align * align;
    return {chunkLines, (windowLines + chunkLines - 1) / chunkLines};
  };
  const std::pair<size_t, size_t> g0Chunking = chunking(nG0Blocks, blockDim.x);
  const std::pair<size_t, size_t> gChunking = chunking(nGroupBlocks, static_cast<size_t>(htn));
  const size_t g0ChunkLines = g0Chunking.first;
  const size_t g0Chunks = g0Chunking.second;
  const size_t gChunkLines = gChunking.first;
  const size_t gChunks = gChunking.second;
  auto blockChunks = [](int groupBlock, int nUnitBlocks, size_t nChunks) -> unsigned {
    return static_cast<size_t>(groupBlock) < nChunks ?
             static_cast<unsigned>((nChunks - groupBlock + nUnitBlocks - 1) / nUnitBlocks) :
             0u;
  };
  // Upper bound on any block's posts, the same for every block, so epochEnd advances every epoch cell alike.
  const unsigned g0Max = static_cast<unsigned>((g0Chunks + nG0Blocks - 1) / nG0Blocks);
  const unsigned gMax = static_cast<unsigned>((gChunks + nGroupBlocks - 1) / nGroupBlocks);
  const unsigned seqBound = static_cast<unsigned>(nRounds) *
                            static_cast<unsigned>((nUnits + nBlocks - 1) / nBlocks) * (g0Max > gMax ? g0Max : gMax);

  uint4* const recvLines = reinterpret_cast<uint4*>(recvbuff);
  // In place, sendbuff already is this rank's slot of recvbuff, so the own chunk is not copied there again. Only that
  // slot aliases sendbuff; every other slot of recvbuff is written from scratch, and sendbuff is never written.
  const bool inPlace = (sendbuff == recvbuff + static_cast<size_t>(selfRank) * count);
  const uint4* const selfScratch = reinterpret_cast<const uint4*>(ipcbuffs[selfRank]);
  auto scratchOf = [&](int rank) { return reinterpret_cast<uint4*>(ipcbuffs[rank]); };

  const FlagType epoch = barrier.epochBegin();
  // The rail peers and the siblings: the ranks this rank writes to, and the only ranks that write to it.
  const int nPeers = nGroups - 1 + scaleIn - 1;
  auto peerOf = [&](int i) {
    return i < nGroups - 1 ? cardAt(i + 1) * scaleIn + local : sibling(i - (nGroups - 1) + 1);
  };
  // This rank's reads of its scratch in the previous collective must be done before a peer overwrites it. Entering
  // is posted to the writers here; as in agHierPush, each unit waits for the ranks it writes to only when it first
  // writes them. Piece posts reuse the same slots, so the posts land before any piece post of this block.
  barrier.epochSignalPeers(nPeers, peerOf, epoch);
  // Zeros the LDS slots ncclCoopWarpSpan::sync uses, and its __syncthreads orders the entry posts above.
  ncclCoopNamedBarrierInit();
  // Every other rank: the readers of what this rank writes within a launch, and the writers of what it reads.
  auto otherRank = [&](int i) { return i < selfRank ? i : i + 1; };
  unsigned seq = 0;

  for (size_t round = 0; round < nRounds; ++round) {
    // The bank this round writes was read in round - 2; every rank reading it must have released it.
    if (round >= 2) barrier.epochWaitReleased(nRanks - 1, otherRank, epoch, static_cast<unsigned>(round - 2));

    const size_t roundLo = round * windowLines;
    const size_t roundLines = nLines - roundLo < windowLines ? nLines - roundLo : windowLines;
    const size_t bank = (round & 1) * static_cast<size_t>(nRanks) * windowLines;
    const uint4* const sendLines = reinterpret_cast<const uint4*>(sendbuff) + roundLo;
    // Where the round's lines of rank `owner` go in scratch and in recvbuff.
    auto scratchSlot = [&](int owner) { return bank + static_cast<size_t>(owner) * windowLines; };
    auto recvSlot = [&](int owner) { return static_cast<size_t>(owner) * nLines + roundLo; };
    const size_t ownScratch = scratchSlot(selfRank);
    const size_t ownRecv = recvSlot(selfRank);

    // Stores one line into recvbuff at recvOff (unless writeRecv is false) and into every sibling's scratch at
    // scratchOff.
    auto storeRecvAndSiblings = [&](size_t recvOff, size_t scratchOff, size_t line, uint4 v, bool writeRecv) {
      if (writeRecv) ddaAgHierStoreLine<kAligned>(recvLines + recvOff + line, v);
#pragma unroll
      for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
        if (d < scaleIn) scratchOf(sibling(d))[scratchOff + line] = v;
      }
    };
    for (int unit = block; unit < nUnits; unit += nBlocks) {
      // 0 for this rank's own device, g for the rail peer g devices ahead (pushers) or behind (forwarders). It is a
      // card offset, not a device index.
      const int cardOffset = unit < nUnitRows ? unit % nGroups : 1 + (unit - nUnitRows) % (nGroups - 1);
      const int groupBlock = unit < nUnitRows ? unit / nGroups : nG0Blocks + (unit - nUnitRows) / (nGroups - 1);

      if (cardOffset == 0) {
        const unsigned n = blockChunks(groupBlock, nG0Blocks, g0Chunks);
        const int t = static_cast<int>(threadIdx.x);
        const int tn = static_cast<int>(blockDim.x);
        auto range = [&](unsigned i) -> std::pair<size_t, size_t> {
          const size_t lo = (static_cast<size_t>(i) * nG0Blocks + groupBlock) * g0ChunkLines;
          return {lo, lo + g0ChunkLines < roundLines ? lo + g0ChunkLines : roundLines};
        };
        // The unit writes only into the siblings, so it waits for those to enter the launch.
        if (round == 0) {
          if (t == 0) agHierWaitPackage(barrier.abortFlag(), barrier, scaleIn, local, card, epoch);
          __syncthreads();
        }
        // Chunk i's stores go out first. The siblings' chunk i - 1 is copied out of scratch while they are in flight,
        // and only then does the block sync and post chunk i.
        for (unsigned i = 0; i <= n; ++i) {
          if (i < n) {
            auto [lo, hi] = range(i);
            ddaAgHierScatter<kAligned>(sendLines, lo + t, hi, tn,
                                    [&](size_t line, uint4 v) {
                                      storeRecvAndSiblings(ownRecv, ownScratch, line, v, !inPlace);
                                    });
          }
          if (i > 0) {
            auto [lo, hi] = range(i - 1);
            if (t == 0) agHierWaitPackage(barrier.abortFlag(), barrier, scaleIn, local, card, epoch + 2 + (seq + i - 1));
            __syncthreads();
#pragma unroll
            for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
              if (d < scaleIn) {
                const int sib = sibling(d);
                const uint4* const src = selfScratch + scratchSlot(sib);
                uint4* const dst = recvLines + recvSlot(sib);
                ddaAgHierScatter<true>(src, lo + t, hi, tn,
                                       [&](size_t line, uint4 v) { ddaAgHierStoreLine<kAligned>(dst + line, v); });
              }
            }
          }
          if (i < n) {
            // Every wave drains its own remote stores before the block sync, so thread 0's flag post follows them all.
            barrier.drainWaveWrites();
            __syncthreads();
            if (t == 0) {
              cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll
              for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
                if (d < scaleIn) barrier.epochStorePieceRelaxed(sibling(d), epoch, seq + i);
              }
            }
          }
        }
        seq += n;
        __syncthreads();
        continue;
      }

      const unsigned n = blockChunks(groupBlock, nGroupBlocks, gChunks);
      auto range = [&](unsigned i) -> std::pair<size_t, size_t> {
        const size_t lo = (static_cast<size_t>(i) * nGroupBlocks + groupBlock) * gChunkLines;
        return {lo, lo + gChunkLines < roundLines ? lo + gChunkLines : roundLines};
      };
      if (pusher) {
        const int to = cardAt(cardOffset) * scaleIn + local;
        uint4* const toSlot = scratchOf(to) + ownScratch;
        // The pushers write only into `to`, so they wait for that rank alone to enter the launch.
        if (round == 0) {
          if (ht == 0 && n > 0) {
            agHierWait(barrier.abortFlag(), const_cast<FlagType*>(barrier.epochFlagFrom(to)), epoch);
          }
          half.sync();
        }
        for (unsigned i = 0; i < n; ++i) {
          auto [lo, hi] = range(i);
          ddaAgHierScatter<kAligned>(sendLines, lo + ht, hi, htn, [&](size_t line, uint4 v) { toSlot[line] = v; });
          // Orders every pusher warp's stores before the leader's system-scope flag post.
          half.sync();
          if (ht == 0) barrier.epochStorePiece(to, epoch, seq + i);
        }
      } else if (forwarder) {
        const int fromCard = cardAt(-cardOffset);
        const int from = fromCard * scaleIn + local;
        const uint4* const fromSrc = selfScratch + scratchSlot(from);
        const size_t fromScratch = scratchSlot(from);
        const size_t fromRecv = recvSlot(from);
        // The forwarders write only into the siblings, so they wait for those to enter the launch.
        if (round == 0) {
          if (ht == 0 && n > 0) agHierWaitPackage(barrier.abortFlag(), barrier, scaleIn, local, card, epoch);
          half.sync();
        }
        // The siblings' chunk i - 1 is drained from this rank's scratch while the rail peer is still storing chunk i,
        // and the wait for chunk i starts when that drain is done.
        for (unsigned i = 0; i <= n; ++i) {
          if (i > 0) {
            auto [lo, hi] = range(i - 1);
            if (ht == 0) {
              agHierWaitPackage(barrier.abortFlag(), barrier, scaleIn, local, card, epoch + 2 + (seq + i - 1));
            }
            half.sync();
#pragma unroll
            for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
              if (d < scaleIn) {
                const int sib = sibling(d);
                const int owner = fromCard * scaleIn + (sib - card * scaleIn);
                const uint4* const src = selfScratch + scratchSlot(owner);
                uint4* const dst = recvLines + recvSlot(owner);
                ddaAgHierScatter<true>(src, lo + ht, hi, htn,
                                       [&](size_t line, uint4 v) { ddaAgHierStoreLine<kAligned>(dst + line, v); });
              }
            }
          }
          if (i < n) {
            auto [lo, hi] = range(i);
            if (ht == 0) {
              agHierWait(barrier.abortFlag(), const_cast<FlagType*>(barrier.epochFlagFrom(from)), epoch + 2 + (seq + i));
            }
            half.sync();
            // The chunk is in this rank's scratch. Remote-write it to the siblings' scratch, at the slot of its owner,
            // and copy it to recvbuff.
            ddaAgHierScatter<true>(fromSrc, lo + ht, hi, htn, [&](size_t line, uint4 v) {
              storeRecvAndSiblings(fromRecv, fromScratch, line, v, /*writeRecv=*/true);
            });
            // Orders every forwarder warp's stores before the leader's system-scope release fence and flag posts.
            half.sync();
            if (ht == 0) {
              cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll
              for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
                if (d < scaleIn) barrier.epochStorePieceRelaxed(sibling(d), epoch, seq + i);
              }
            }
          }
        }
      }
      seq += n;
      __syncthreads();
    }

    // Done reading this round's bank, here and in the siblings: the writers may reuse it two rounds on.
    if (round + 2 < nRounds) {
      barrier.epochPostReleased(nRanks - 1, otherRank, epoch, static_cast<unsigned>(round));
    }
  }

  // Close with every rank this rank writes to: none may exit while this rank still reads what it wrote, since its
  // next DDA kernel may write this scratch without an entry handshake (the LL tiers), and no release covers the
  // last two rounds. The close piece is above every piece post (epoch + 2 + piece, piece < seqBound) and, with
  // epochEnd's extra step, below the next launch's epoch.
  __syncthreads();
  const unsigned closePiece = seqBound;
  for (int i = static_cast<int>(threadIdx.x); i < nPeers; i += static_cast<int>(blockDim.x)) {
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
    barrier.epochStorePieceRelaxed(peerOf(i), epoch, closePiece);
  }
  for (int i = static_cast<int>(threadIdx.x); i < nPeers; i += static_cast<int>(blockDim.x)) {
    agHierWait(barrier.abortFlag(), const_cast<FlagType*>(barrier.epochFlagFrom(peerOf(i))), epoch + 2 + closePiece);
  }
  __syncthreads();
  barrier.epochEnd(epoch, seqBound + 1);
}

} // namespace dda::common
