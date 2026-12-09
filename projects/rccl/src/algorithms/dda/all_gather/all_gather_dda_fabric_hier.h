/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Three-level hierarchical DDA all-gather for the fabric/VMM path, after agHierPush
 * (src/device/symmetric/all_gather.cuh).
 *
 * The ranks form nNodes nodes of nodeRanks consecutive ranks. A node holds nDevs physical devices of scaleIn
 * consecutive ranks (the partitions of a device, 2 in DPX), so rank = node * nodeRanks + dev * scaleIn + part. Three
 * domains connect a rank to its peers:
 *   rail      the ranks with its (dev, part) on every other node (inter-node);
 *   scale-up  the ranks with its part on the other devices of its node;
 *   scale-in  the other partitions of its device.
 * A chunk reaches every rank in three allgathers, each forwarding what the previous one delivered:
 *   1. rail:      the owner pushes its chunk to its rail peers;
 *   2. scale-up:  each rank that holds a chunk of its part-plane (its own, or one from the rail) writes it to its
 *                 scale-up peers;
 *   3. scale-in:  each rank writes every chunk of its part-plane (its own, from the rail, or from the scale-up) to its
 *                 scale-in peers.
 * Every chunk crosses to each remote node once, to the rank at the same (dev, part), and into each device once.
 *
 * A unit moves the chunks of one source node: unit group g is the node g behind this one. Group 0 is the own node
 * (the own chunk, with no rail hop), where whole blocks copy the own chunk. A group-g block splits into pusher warps
 * (own chunk to the rail peer g nodes ahead) and forwarder warps (chunk from the rail peer g nodes behind). Both
 * then run the same two forwarding stages on each chunk i:
 *   A  the chunk of this rank's (dev, part) of the source node (own, or the one the rail peer pushed) is copied to
 *      recvbuff and written to the scale-up and scale-in peers' scratch; the peers' chunk A is drained from this
 *      rank's scratch: copied to recvbuff, and the scale-up peers' chunks are written on to the scale-in peers;
 *   B  the chunks the scale-in peers wrote on in stage A are drained from this rank's scratch to recvbuff.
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

// How the blocks split over the nNodes source nodes, as ncclSymkAgHierG0Blocks / ncclSymkAgHierGroupBlocks: group 0
// copies with whole blocks where a pushing group forwards with half of each, so it gets about half as many blocks
// as each pushing group, and at least one. On one node every block is group 0.
__host__ __device__ constexpr int ddaAgHierG0Blocks(int nBlocks, int nNodes) {
  const int n = nBlocks / (2 * nNodes - 1);
  return n > 1 ? n : 1;
}
__host__ __device__ constexpr int ddaAgHierGroupBlocks(int nBlocks, int nNodes) {
  if (nNodes <= 1) return 1;
  const int n = (nBlocks - ddaAgHierG0Blocks(nBlocks, nNodes)) / (nNodes - 1);
  return n > 1 ? n : 1;
}

// Where a rank sits, and its peers in the three domains.
struct DdaAgHierTopo {
  int nNodes;     // nRanks / nodeRanks
  int nDevs;      // devices per node: nodeRanks / scaleIn
  int scaleIn;    // ranks (partitions) per device
  int nodeRanks;  // ranks per node
  int node;       // this rank's node, its device within the node, and its partition within the device
  int dev;
  int part;

  __host__ __device__ int rankAt(int n, int d, int p) const { return n * nodeRanks + d * scaleIn + p; }
  // The node, device or partition `delta` steps on, wrapped; |delta| is below the count.
  __host__ __device__ int nodeAt(int delta) const {
    const int n = node + delta;
    return n >= nNodes ? n - nNodes : (n < 0 ? n + nNodes : n);
  }
  __host__ __device__ int devAt(int delta) const {
    const int d = dev + delta;
    return d >= nDevs ? d - nDevs : (d < 0 ? d + nDevs : d);
  }
  __host__ __device__ int partAt(int delta) const {
    const int p = part + delta;
    return p >= scaleIn ? p - scaleIn : (p < 0 ? p + scaleIn : p);
  }
  // The rank on the node `g` ahead (g > 0) or behind (g < 0), the same device and partition.
  __host__ __device__ int railPeer(int g) const { return rankAt(nodeAt(g), dev, part); }
  // The rank `h` devices on (1 <= h < nDevs), the same node and partition.
  __host__ __device__ int scaleUpPeer(int h) const { return rankAt(node, devAt(h), part); }
  // The rank `d` partitions on (1 <= d < scaleIn), the same device.
  __host__ __device__ int scaleInPeer(int d) const { return rankAt(node, dev, partAt(d)); }
  // Every rank this rank writes to, and the only ranks that write to it: the rail peers, then the scale-up peers,
  // then the scale-in peers.
  __host__ __device__ int nPeers() const { return nNodes - 1 + nDevs - 1 + scaleIn - 1; }
  __host__ __device__ int peerAt(int i) const {
    if (i < nNodes - 1) return railPeer(i + 1);
    i -= nNodes - 1;
    if (i < nDevs - 1) return scaleUpPeer(i + 1);
    return scaleInPeer(i - (nDevs - 1) + 1);
  }
};

__host__ __device__ constexpr DdaAgHierTopo ddaAgHierTopo(int rank, int nRanks, int scaleIn, int nodeRanks) {
  const int inNode = rank % nodeRanks;
  return DdaAgHierTopo{nRanks / nodeRanks, nodeRanks / scaleIn, scaleIn, nodeRanks,
                       rank / nodeRanks,   inNode / scaleIn,    inNode % scaleIn};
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

// Spins until this block's flag reaches `value` on every scale-in peer. One thread calls it.
__device__ __forceinline__ void agHierWaitScaleIn(uint32_t* abortFlag, const FabricGpuBarrier& barrier,
                                                  const DdaAgHierTopo& topo, FabricGpuBarrier::FlagType value) {
  for (int d = 1; d < topo.scaleIn; ++d) {
    agHierWait(abortFlag, const_cast<FabricGpuBarrier::FlagType*>(barrier.epochFlagFrom(topo.scaleInPeer(d))), value);
  }
}

// The same on every scale-up peer.
__device__ __forceinline__ void agHierWaitScaleUp(uint32_t* abortFlag, const FabricGpuBarrier& barrier,
                                                  const DdaAgHierTopo& topo, FabricGpuBarrier::FlagType value) {
  for (int h = 1; h < topo.nDevs; ++h) {
    agHierWait(abortFlag, const_cast<FabricGpuBarrier::FlagType*>(barrier.epochFlagFrom(topo.scaleUpPeer(h))), value);
  }
}

// Posts `piece` to every scale-in peer (and, when ScaleUp, every scale-up peer) behind one system-scope release
// fence. One thread calls it, after the stores of the piece are done.
template <bool ScaleUp>
__device__ __forceinline__ void agHierPost(FabricGpuBarrier& barrier, const DdaAgHierTopo& topo,
                                           FabricGpuBarrier::FlagType epoch, unsigned piece) {
  cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
  if constexpr (ScaleUp) {
    for (int h = 1; h < topo.nDevs; ++h) barrier.epochStorePieceRelaxed(topo.scaleUpPeer(h), epoch, piece);
  }
  for (int d = 1; d < topo.scaleIn; ++d) barrier.epochStorePieceRelaxed(topo.scaleInPeer(d), epoch, piece);
}

// Loads 16 B lines lo, lo + stride, ... < hi of src, then hands each line to store.
// Groups of kDdaAgHierUnroll lines are loaded before any of them is stored. SysLoad: src is scratch written by
// another GPU, read with system-scope loads.
template <bool SysLoad, typename Store>
__device__ __forceinline__ void ddaAgHierScatter(const uint4* src, size_t lo, size_t hi, size_t stride, Store store) {
  constexpr int kUnroll = kDdaAgHierUnroll;
  auto load = [&](size_t line, uint4& v) {
    if constexpr (SysLoad) {
      ddaLLLoadLineB128(reinterpret_cast<const uint32_t*>(src + line), v.x, v.y, v.z, v.w);
    } else {
      v = src[line];
    }
  };
  size_t i = lo;
  for (; i + (kUnroll - 1) * stride < hi; i += kUnroll * stride) {
    uint4 v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) load(i + u * stride, v[u]);
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) store(i + u * stride, v[u]);
  }
  for (; i < hi; i += stride) {
    uint4 v;
    load(i, v);
    store(i, v);
  }
}

// count is the per-rank chunk in elements, a multiple of 16 B. It goes in rounds of windowLines 16 B lines; round r
// uses scratch bank r % 2, which holds one windowLines slot per rank. Every rank's chunk reaches this rank's scratch
// once, from the one peer that delivers it, and its own slot is never written. A single round uses bank 0 only, so
// windowLines may be the whole chunk when nRanks slots of it fit the scratch.
//
// Units and chunks depend only on windowLines, the grid and maxChunkLines, so block b of every rank runs the same
// units in the same order and the flags pair blocks of equal index; bank reuse is therefore per block. Every peer
// reads what a rank writes, so after round r a block posts release r to every peer, and before round r it waits for
// release r - 2 from each. Piece flag values run on across units and rounds (seq), each flag slot has one writer,
// and the values a writer posts to one slot only rise. A unit of n chunks uses the values seq ... seq + 2n - 1:
//   rail:           the pusher posts seq + 2i to the rail peer once chunk i is in its scratch;
//   stage A:        chunk i is written to the scale-up and scale-in peers, then seq + 2i is posted to each;
//   stage A drain:  the peers' chunk i is copied out of this scratch and the scale-up peers' written on to the
//                   scale-in peers, then seq + 2i + 1 is posted to each scale-in peer;
//   stage B drain:  the scale-in peers' chunk i written on is copied out, after seq + 2i + 1 from each.
// In iteration s a block does stage A of chunk s, the A drain of chunk s - 1 and the B drain of chunk s - 2, so the
// drains overlap the next chunk's transfer. The A drain posts before stage A of the same iteration, which keeps the
// scale-in values rising: ... 2s - 1 (A drain of s - 1), 2s (stage A of s), 2s + 1 ... Every wait is on a post made
// in an earlier iteration (or by a pusher), so the waits cannot form a cycle.
template <typename T>
__launch_bounds__(512)
  // recvbuff and sendbuff are not __restrict__: an in-place call passes sendbuff == recvbuff + selfRank * count.
  __global__ void ddaAllGatherFabricHier(T* const* __restrict__ ipcbuffs, T* recvbuff, const T* sendbuff,
                                         size_t count, int selfRank, int nRanks,
                                         int scaleIn, int nodeRanks, size_t maxChunkLines, size_t windowLines,
                                         FabricGpuBarrier barrier) {
  using FlagType = FabricGpuBarrier::FlagType;

  const size_t nLines = count * sizeof(T) / sizeof(uint4);
  const size_t nRounds = (nLines + windowLines - 1) / windowLines;
  const int nBlocks = static_cast<int>(gridDim.x);
  const int block = static_cast<int>(blockIdx.x);
  const DdaAgHierTopo topo = ddaAgHierTopo(selfRank, nRanks, scaleIn, nodeRanks);
  const int nNodes = topo.nNodes;

  const int nG0Blocks = ddaAgHierG0Blocks(nBlocks, nNodes);
  const int nGroupBlocks = ddaAgHierGroupBlocks(nBlocks, nNodes);
  // Units below nUnitRows hold a block of every group, the rest a block of each pushing group.
  const int nUnitRows = nNodes * nG0Blocks;
  const int nUnits = nG0Blocks + (nNodes - 1) * nGroupBlocks;

  // Half of each block pushes and half forwards in a group-g unit, threads numbered over the half.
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
  // Upper bound on any block's posts, the same for every block, so epochEnd advances every epoch cell alike. A chunk
  // uses two values.
  const unsigned g0Max = static_cast<unsigned>((g0Chunks + nG0Blocks - 1) / nG0Blocks);
  const unsigned gMax = static_cast<unsigned>((gChunks + nGroupBlocks - 1) / nGroupBlocks);
  const unsigned seqBound = 2u * static_cast<unsigned>(nRounds) *
                            static_cast<unsigned>((nUnits + nBlocks - 1) / nBlocks) * (g0Max > gMax ? g0Max : gMax);

  uint4* const recvLines = reinterpret_cast<uint4*>(recvbuff);
  // In place, sendbuff already is this rank's slot of recvbuff, so the own chunk is not copied there again. Only that
  // slot aliases sendbuff; every other slot of recvbuff is written from scratch, and sendbuff is never written.
  const bool inPlace = (sendbuff == recvbuff + static_cast<size_t>(selfRank) * count);
  const uint4* const selfScratch = reinterpret_cast<const uint4*>(ipcbuffs[selfRank]);
  auto scratchOf = [&](int rank) { return reinterpret_cast<uint4*>(ipcbuffs[rank]); };

  const FlagType epoch = barrier.epochBegin();
  // The rail, scale-up and scale-in peers: the ranks this rank writes to, and the only ranks that write to it.
  const int nPeers = topo.nPeers();
  auto peerOf = [&](int i) { return topo.peerAt(i); };
  // This rank's reads of its scratch in the previous collective must be done before a peer overwrites it. Entering
  // is posted to the writers here; as in agHierPush, each unit waits for the ranks it writes to only when it first
  // writes them. Piece posts reuse the same slots, so the posts land before any piece post of this block.
  barrier.epochSignalPeers(nPeers, peerOf, epoch);
  // Zeros the LDS slots ncclCoopWarpSpan::sync uses, and its __syncthreads orders the entry posts above.
  ncclCoopNamedBarrierInit();
  unsigned seq = 0;

  for (size_t round = 0; round < nRounds; ++round) {
    // The bank this round writes was read in round - 2; every peer reading it must have released it.
    if (round >= 2) barrier.epochWaitReleased(nPeers, peerOf, epoch, static_cast<unsigned>(round - 2));

    const size_t roundLo = round * windowLines;
    const size_t roundLines = nLines - roundLo < windowLines ? nLines - roundLo : windowLines;
    const size_t bank = (round & 1) * static_cast<size_t>(nRanks) * windowLines;
    const uint4* const sendLines = reinterpret_cast<const uint4*>(sendbuff) + roundLo;
    // Where the round's lines of rank `owner` go in scratch and in recvbuff.
    auto scratchSlot = [&](int owner) { return bank + static_cast<size_t>(owner) * windowLines; };
    auto recvSlot = [&](int owner) { return static_cast<size_t>(owner) * nLines + roundLo; };
    const size_t ownScratch = scratchSlot(selfRank);
    const size_t ownRecv = recvSlot(selfRank);

    // Stage A store: one line, owned by `owner`, goes into recvbuff at recvOff (unless writeRecv is false) and into
    // the scratch slot at scratchOff of every scale-up peer and every scale-in peer.
    auto storeRecvAndPeers = [&](size_t recvOff, size_t scratchOff, size_t line, uint4 v, bool writeRecv) {
      if (writeRecv) recvLines[recvOff + line] = v;
      for (int h = 1; h < topo.nDevs; ++h) scratchOf(topo.scaleUpPeer(h))[scratchOff + line] = v;
#pragma unroll
      for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
        if (d < scaleIn) scratchOf(topo.scaleInPeer(d))[scratchOff + line] = v;
      }
    };
    // The same into the scale-in peers only.
    auto storeScaleIn = [&](size_t scratchOff, size_t line, uint4 v) {
#pragma unroll
      for (int d = 1; d < kDdaAgHierMaxScaleIn; ++d) {
        if (d < scaleIn) scratchOf(topo.scaleInPeer(d))[scratchOff + line] = v;
      }
    };
    // Stage A drain of lines [lo, hi), threads tid of nth, for the chunks of node srcNode that the peers wrote into
    // this scratch: the scale-up peers' go to recvbuff and on to the scale-in peers, the scale-in peers' to recvbuff.
    auto drainA = [&](int srcNode, size_t lo, size_t hi, int tid, int nth) {
      for (int h = 1; h < topo.nDevs; ++h) {
        const int owner = topo.rankAt(srcNode, topo.devAt(h), topo.part);
        const uint4* const src = selfScratch + scratchSlot(owner);
        uint4* const dst = recvLines + recvSlot(owner);
        const size_t slot = scratchSlot(owner);
        ddaAgHierScatter<true>(src, lo + tid, hi, nth, [&](size_t line, uint4 v) {
          dst[line] = v;
          storeScaleIn(slot, line, v);
        });
      }
      for (int d = 1; d < scaleIn; ++d) {
        const int owner = topo.rankAt(srcNode, topo.dev, topo.partAt(d));
        const uint4* const src = selfScratch + scratchSlot(owner);
        uint4* const dst = recvLines + recvSlot(owner);
        ddaAgHierScatter<true>(src, lo + tid, hi, nth, [&](size_t line, uint4 v) { dst[line] = v; });
      }
    };
    // Stage B drain: the chunks of node srcNode that each scale-in peer wrote on from its scale-up peers.
    auto drainB = [&](int srcNode, size_t lo, size_t hi, int tid, int nth) {
      for (int d = 1; d < scaleIn; ++d) {
        for (int h = 1; h < topo.nDevs; ++h) {
          const int owner = topo.rankAt(srcNode, topo.devAt(h), topo.partAt(d));
          const uint4* const src = selfScratch + scratchSlot(owner);
          uint4* const dst = recvLines + recvSlot(owner);
          ddaAgHierScatter<true>(src, lo + tid, hi, nth, [&](size_t line, uint4 v) { dst[line] = v; });
        }
      }
    };

    for (int unit = block; unit < nUnits; unit += nBlocks) {
      const int group = unit < nUnitRows ? unit % nNodes : 1 + (unit - nUnitRows) % (nNodes - 1);
      const int groupBlock = unit < nUnitRows ? unit / nNodes : nG0Blocks + (unit - nUnitRows) / (nNodes - 1);
      // The node whose chunks this unit moves: this one for group 0, else g behind.
      const int srcNode = topo.nodeAt(-group);

      if (group == 0) {
        const unsigned n = blockChunks(groupBlock, nG0Blocks, g0Chunks);
        const int t = static_cast<int>(threadIdx.x);
        const int tn = static_cast<int>(blockDim.x);
        auto range = [&](unsigned i) -> std::pair<size_t, size_t> {
          const size_t lo = (static_cast<size_t>(i) * nG0Blocks + groupBlock) * g0ChunkLines;
          return {lo, lo + g0ChunkLines < roundLines ? lo + g0ChunkLines : roundLines};
        };
        // The unit writes only into the scale-up and scale-in peers, so it waits for those to enter the launch.
        if (round == 0) {
          if (t == 0) {
            agHierWaitScaleUp(barrier.abortFlag(), barrier, topo, epoch);
            agHierWaitScaleIn(barrier.abortFlag(), barrier, topo, epoch);
          }
          __syncthreads();
        }
        for (unsigned s = 0; s < n + 2; ++s) {
          // Chunk s's stores go out first; the drains below overlap them.
          if (s < n) {
            auto [lo, hi] = range(s);
            ddaAgHierScatter<false>(sendLines, lo + t, hi, tn,
                                    [&](size_t line, uint4 v) {
                                      storeRecvAndPeers(ownRecv, ownScratch, line, v, !inPlace);
                                    });
          }
          // Drain the peers' chunk s - 1 out of this scratch and write the scale-up peers' on to the scale-in peers.
          if (s >= 1 && s <= n) {
            auto [lo, hi] = range(s - 1);
            if (t == 0) {
              agHierWaitScaleUp(barrier.abortFlag(), barrier, topo, epoch + 2 + (seq + 2 * (s - 1)));
              agHierWaitScaleIn(barrier.abortFlag(), barrier, topo, epoch + 2 + (seq + 2 * (s - 1)));
            }
            __syncthreads();
            drainA(srcNode, lo, hi, t, tn);
            // Every wave drains its own remote stores before the block sync, so thread 0's flag post follows them all.
            barrier.drainWaveWrites();
            __syncthreads();
            if (t == 0) agHierPost<false>(barrier, topo, epoch, seq + 2 * (s - 1) + 1);
          }
          // Drain the chunks the scale-in peers wrote on for chunk s - 2.
          if (s >= 2) {
            auto [lo, hi] = range(s - 2);
            if (t == 0) agHierWaitScaleIn(barrier.abortFlag(), barrier, topo, epoch + 2 + (seq + 2 * (s - 2) + 1));
            __syncthreads();
            drainB(srcNode, lo, hi, t, tn);
          }
          if (s < n) {
            barrier.drainWaveWrites();
            __syncthreads();
            if (t == 0) agHierPost<true>(barrier, topo, epoch, seq + 2 * s);
          }
        }
        seq += 2 * n;
        __syncthreads();
        continue;
      }

      const unsigned n = blockChunks(groupBlock, nGroupBlocks, gChunks);
      auto range = [&](unsigned i) -> std::pair<size_t, size_t> {
        const size_t lo = (static_cast<size_t>(i) * nGroupBlocks + groupBlock) * gChunkLines;
        return {lo, lo + gChunkLines < roundLines ? lo + gChunkLines : roundLines};
      };
      if (pusher) {
        const int to = topo.railPeer(group);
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
          ddaAgHierScatter<false>(sendLines, lo + ht, hi, htn, [&](size_t line, uint4 v) { toSlot[line] = v; });
          // Orders every pusher warp's stores before the leader's system-scope flag post.
          half.sync();
          if (ht == 0) barrier.epochStorePiece(to, epoch, seq + 2 * i);
        }
      } else if (forwarder) {
        const int from = topo.railPeer(-group);
        const uint4* const fromSrc = selfScratch + scratchSlot(from);
        const size_t fromScratch = scratchSlot(from);
        const size_t fromRecv = recvSlot(from);
        // The forwarders write only into the scale-up and scale-in peers, so they wait for those to enter the launch.
        if (round == 0) {
          if (ht == 0 && n > 0) {
            agHierWaitScaleUp(barrier.abortFlag(), barrier, topo, epoch);
            agHierWaitScaleIn(barrier.abortFlag(), barrier, topo, epoch);
          }
          half.sync();
        }
        // The peers' chunk s - 1 is drained from this rank's scratch while the rail peer is still storing chunk s,
        // and the wait for chunk s starts when that drain is done.
        for (unsigned s = 0; s < n + 2; ++s) {
          if (s >= 1 && s <= n) {
            auto [lo, hi] = range(s - 1);
            if (ht == 0) {
              agHierWaitScaleUp(barrier.abortFlag(), barrier, topo, epoch + 2 + (seq + 2 * (s - 1)));
              agHierWaitScaleIn(barrier.abortFlag(), barrier, topo, epoch + 2 + (seq + 2 * (s - 1)));
            }
            half.sync();
            drainA(srcNode, lo, hi, ht, htn);
            // Orders every forwarder warp's stores before the leader's system-scope release fence and flag posts.
            half.sync();
            if (ht == 0) agHierPost<false>(barrier, topo, epoch, seq + 2 * (s - 1) + 1);
          }
          if (s >= 2) {
            auto [lo, hi] = range(s - 2);
            if (ht == 0) agHierWaitScaleIn(barrier.abortFlag(), barrier, topo, epoch + 2 + (seq + 2 * (s - 2) + 1));
            half.sync();
            drainB(srcNode, lo, hi, ht, htn);
          }
          if (s < n) {
            auto [lo, hi] = range(s);
            if (ht == 0) {
              agHierWait(barrier.abortFlag(), const_cast<FlagType*>(barrier.epochFlagFrom(from)),
                         epoch + 2 + (seq + 2 * s));
            }
            half.sync();
            // The chunk is in this rank's scratch. Remote-write it to the scale-up and scale-in peers' scratch, at the
            // slot of its owner, and copy it to recvbuff.
            ddaAgHierScatter<true>(fromSrc, lo + ht, hi, htn, [&](size_t line, uint4 v) {
              storeRecvAndPeers(fromRecv, fromScratch, line, v, /*writeRecv=*/true);
            });
            // Orders every forwarder warp's stores before the leader's system-scope release fence and flag posts.
            half.sync();
            if (ht == 0) agHierPost<true>(barrier, topo, epoch, seq + 2 * s);
          }
        }
      }
      seq += 2 * n;
      __syncthreads();
    }

    // Done reading this round's bank, here and in the peers: the writers may reuse it two rounds on.
    if (round + 2 < nRounds) {
      barrier.epochPostReleased(nPeers, peerOf, epoch, static_cast<unsigned>(round));
    }
  }

  // Close with every peer this rank writes to: none may exit while this rank still reads what it wrote, since its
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
