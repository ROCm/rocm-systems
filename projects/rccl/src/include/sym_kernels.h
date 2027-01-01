/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_SYM_KERNELS_H_
#define NCCL_SYM_KERNELS_H_
#include "nccl.h"
#include "nccl_device.h"
#include "nccl_common.h"
#include "device.h"
#if !defined(NCCL_OS_WINDOWS)
#include "../device/symmetric/gin_scratch.h"
#else
#include "nccl_device/gin_win_stub.h"
#endif

////////////////////////////////////////////////////////////////////////////////
// ncclSymk[Foo]: Specialized symmetric kernels and shared dispatch machinery
// ncclGenk[Foo]: General Ring/Tree kernels built on the device API
// cuda::memory_order is provided on HIP by hip_compat.h, pulled in transitively via nccl_device.h above.
#define NCCL_MEM_ORDER_RELAXED cuda::memory_order_relaxed
#define NCCL_MEM_ORDER_RELEASE cuda::memory_order_release

#define NCCL_SYM_KERNEL_CELL_SIZE 1024 // no less than 16 bytes minimal cell size

constexpr int ncclSymkMaxBlocks = 64;
constexpr int ncclSymkMaxThreads = 256;
constexpr int ncclSymkLLMaxEltSize = 8;
constexpr int ncclGenkRingMaxWorkerWarps = ncclSymkMaxThreads / WARP_SIZE;
constexpr int ncclGenkRingSlicesPerChunk = 2;
// Simple Ring groups its FIFO slots into two slices per chunk.
constexpr size_t ncclGenkRingSimpleChannelSize = 1 << 22;
constexpr int ncclGenkRingSimpleFifoSlices = 2 * ncclGenkRingSlicesPerChunk;
constexpr int ncclGenkRingLLFifoSlices = ncclFlowFifoSlots;
constexpr int ncclGenkRingLL128FifoSlices = ncclFlowFifoSlots;
constexpr int ncclGenkTreeMaxWorkerWarps = ncclSymkMaxThreads / WARP_SIZE;
constexpr int ncclGenkTreeParts = 2;
constexpr int ncclGenkTreeFifoSlices = ncclFlowFifoSlots;
constexpr int ncclGenkTreeConnectionsPerPart = 3;
constexpr int ncclGenkRingConnections = 1;
constexpr int ncclGenkTreeConnections = ncclGenkTreeParts * ncclGenkTreeConnectionsPerPart;
constexpr size_t ncclGenkTreeSimpleSliceBytes = 1 << 19;
constexpr size_t ncclGenkTreeSimpleChannelSize =
  ncclGenkTreeSimpleSliceBytes * ncclGenkTreeFifoSlices * ncclGenkTreeConnections;
constexpr size_t ncclGenkRingLLChunkPayloadBytes = NCCL_LL_LINES_PER_THREAD * ncclSymkMaxThreads * sizeof(uint64_t);
constexpr size_t ncclGenkTreeLLChunkPayloadBytes = ncclGenkRingLLChunkPayloadBytes;
constexpr size_t ncclGenkRingLLChannelWireBytes =
  NCCL_LL_LINES_PER_THREAD * ncclSymkMaxThreads * ncclFlowFifoSlots * sizeof(ncclLLFifoLine);
constexpr size_t ncclGenkTreeLLChannelWireBytes =
  NCCL_LL_LINES_PER_THREAD * ncclSymkMaxThreads * ncclFlowFifoSlots * ncclGenkTreeConnections * sizeof(ncclLLFifoLine);
// Ring and Tree use the same LL128 wire slot size.
constexpr size_t ncclGenkLL128SlotSize = 256 << 10;
constexpr size_t ncclGenkRingLL128ChunkPayloadBytes =
  ncclGenkLL128SlotSize * NCCL_LL128_DATAELEMS / NCCL_LL128_LINEELEMS;
constexpr size_t ncclGenkTreeLL128ChunkPayloadBytes = ncclGenkRingLL128ChunkPayloadBytes;
constexpr size_t ncclGenkRingLL128ChannelWireBytes = ncclGenkLL128SlotSize * ncclFlowFifoSlots;
constexpr size_t ncclGenkTreeLL128ChannelWireBytes =
  ncclGenkLL128SlotSize * ncclFlowFifoSlots * ncclGenkTreeConnections;
// General kernels use a dedicated device communicator whose selected GIN backend matches this mask.
constexpr unsigned ncclGenkGinBackendMask = 1u << (unsigned)NCCL_NET_DEVICE_GIN_PROXY;

// AlltoAll LL work is expressed as canonical 8B payload lines. Warps own
// domain-specific peer-local chunks and chunks are assigned round-robin over the
// complete grid, so CTA boundaries do not constrain peer or domain ownership.
constexpr size_t ncclSymkAlltoAllLLPayloadBytesPerLine = 8;
constexpr size_t ncclSymkAlltoAllLLWireBytesPerLine = 16;
constexpr size_t ncclSymkAlltoAllLLScratchAlignment = 128;
constexpr size_t ncclSymkAlltoAllLLMaxPayloadBytes = 1 << 20;
constexpr int ncclSymkAlltoAllLLReceivePlaneCount = 2;
constexpr int ncclSymkAlltoAllLLSendPlaneCount = 2;
constexpr int ncclSymkAlltoAllLLProvisionPlaneCount =
  ncclSymkAlltoAllLLReceivePlaneCount + ncclSymkAlltoAllLLSendPlaneCount;
constexpr int ncclSymkAlltoAllLLLsaLinesPerWarp = WARP_SIZE;
constexpr size_t ncclSymkAlltoAllLLGinSingleChunkMaxPayloadBytes = 2 << 10;
constexpr int ncclSymkAlltoAllLLGinMaxLinesPerWarp = 512;

// The fixed scratch allocation contains one global state followed by two
// receive planes and two GIN send-staging planes. Receive planes cover every
// non-self peer, while send planes only cover GIN peers because LSA publishes
// directly to remote receive scratch. Both alternate by epoch, so operation k
// can leave its GIN reads in flight while operation k+1 uses the other send
// plane.
struct ncclSymkAlltoAllLLScratchHandle {
  ncclDevResourceHandle bufHandle;
  uint32_t receivePlaneBytes;
  uint32_t sendPlaneBytes;
};

struct alignas(128) ncclSymkAlltoAllLLScratchState {
  // One epoch advances per AlltoAll_LL invocation and is shared by every CTA.
  // publishedEpoch is zero while idle, one while a CTA is publishing, and the
  // active LL flag otherwise. Epochs zero and one are never used as LL flags.
  uint32_t epoch;
  uint32_t publishedEpoch;
  uint32_t completedCtas;
  // Rollover-only local grid rendezvous. CTA 0 publishes resetReady after the
  // pre-reset world barrier; resetCompletedCtas lets it wait for every CTA's
  // disjoint clear before entering the post-reset world barrier.
  uint32_t resetReady;
  uint32_t resetCompletedCtas;
};
static_assert(sizeof(ncclSymkAlltoAllLLScratchState) == ncclSymkAlltoAllLLScratchAlignment,
              "Keep the global scratch state 128B aligned");

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLReceivePlaneOffset(uint32_t epoch, size_t receivePlaneBytes) {
  return (epoch & 1) * receivePlaneBytes;
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLSendPlaneOffset(uint32_t epoch, size_t receivePlaneBytes,
                                                                       size_t sendPlaneBytes) {
  return ncclSymkAlltoAllLLReceivePlaneCount * receivePlaneBytes + (epoch & 1) * sendPlaneBytes;
}

constexpr __host__ __device__ int ncclSymkAlltoAllLLLineCount(size_t payloadBytes) {
  return (int)(((payloadBytes > 0 ? payloadBytes : 1) + ncclSymkAlltoAllLLPayloadBytesPerLine - 1) /
               ncclSymkAlltoAllLLPayloadBytesPerLine);
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLWireBytes(size_t payloadBytes) {
  return (size_t)ncclSymkAlltoAllLLLineCount(payloadBytes) * ncclSymkAlltoAllLLWireBytesPerLine;
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLTotalLineCount(int worldRanks, size_t payloadBytes) {
  return worldRanks > 1 ? (size_t)(worldRanks - 1) * ncclSymkAlltoAllLLLineCount(payloadBytes) : 0;
}

// For small payloads, one chunk covers the exact LL-rounded peer payload. At
// larger sizes, grow power-of-two, whole-warp chunks while retaining at least
// two chunks per peer.
// The 512-line automatic cap preserves enough independent GPU packing and GIN
// posting work as payloads grow.
constexpr __host__ __device__ int ncclSymkAlltoAllLLGinLinesPerWarp(size_t payloadBytes) {
  int linesPerPeer = ncclSymkAlltoAllLLLineCount(payloadBytes);
  if (payloadBytes <= ncclSymkAlltoAllLLGinSingleChunkMaxPayloadBytes) return linesPerPeer;

  int linesPerWarp = WARP_SIZE;
  while (linesPerWarp < ncclSymkAlltoAllLLGinMaxLinesPerWarp && 2 * linesPerWarp < linesPerPeer) {
    linesPerWarp *= 2;
  }
  return linesPerWarp;
}

constexpr __host__ __device__ int ncclSymkAlltoAllLLChunksPerPeer(size_t payloadBytes, int linesPerWarp) {
  return (ncclSymkAlltoAllLLLineCount(payloadBytes) + linesPerWarp - 1) / linesPerWarp;
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLChunkCount(int peerCount, size_t payloadBytes,
                                                                  int linesPerWarp) {
  return peerCount > 0 ? (size_t)peerCount * ncclSymkAlltoAllLLChunksPerPeer(payloadBytes, linesPerWarp) : 0;
}

// LSA keeps small chunks for NVLink store parallelism while GIN uses larger
// chunks to reduce put posting. Their chunk counts share one global warp pool.
constexpr __host__ __device__ int ncclSymkAlltoAllLLUsefulWarpCount(int lsaPeerCount, int ginPeerCount,
                                                                    size_t payloadBytes, int lsaLinesPerWarp,
                                                                    int ginLinesPerWarp, int warpsPerBlock) {
  size_t chunks = ncclSymkAlltoAllLLChunkCount(lsaPeerCount, payloadBytes, lsaLinesPerWarp) +
                  ncclSymkAlltoAllLLChunkCount(ginPeerCount, payloadBytes, ginLinesPerWarp);
  size_t maxWarps = (size_t)ncclSymkMaxBlocks * warpsPerBlock;
  return (int)(chunks == 0 ? 1 : chunks < maxWarps ? chunks : maxWarps);
}

constexpr __host__ __device__ int ncclSymkAlltoAllLLBlockCount(int lsaPeerCount, int ginPeerCount, size_t payloadBytes,
                                                               int lsaLinesPerWarp, int ginLinesPerWarp,
                                                               int warpsPerBlock) {
  int warps = ncclSymkAlltoAllLLUsefulWarpCount(lsaPeerCount, ginPeerCount, payloadBytes, lsaLinesPerWarp,
                                                ginLinesPerWarp, warpsPerBlock);
  return (warps + warpsPerBlock - 1) / warpsPerBlock;
}

constexpr __host__ __device__ int ncclSymkAlltoAllLLSelectedBlockCount(
  int lsaPeerCount, int ginPeerCount, size_t payloadBytes, int lsaLinesPerWarp, int ginLinesPerWarp, int warpsPerBlock,
  int residentBlockLimit, int resolvedBlockLimit, int userBlockLimit) {
  int limit = residentBlockLimit > 0 ? residentBlockLimit : 1;
  if (resolvedBlockLimit > 0 && resolvedBlockLimit < limit) limit = resolvedBlockLimit;
  if (userBlockLimit > 0 && userBlockLimit < limit) limit = userBlockLimit;
  int automaticBlocks = ncclSymkAlltoAllLLBlockCount(lsaPeerCount, ginPeerCount, payloadBytes, lsaLinesPerWarp,
                                                     ginLinesPerWarp, warpsPerBlock);
  return automaticBlocks < limit ? automaticBlocks : limit;
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLRequiredPeerPlaneBytes(int peerCount, size_t payloadBytes) {
  size_t bytes = peerCount > 0 ? (size_t)peerCount * ncclSymkAlltoAllLLWireBytes(payloadBytes) : 0;
  return (bytes + ncclSymkAlltoAllLLScratchAlignment - 1) & ~(ncclSymkAlltoAllLLScratchAlignment - 1);
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLRequiredReceivePlaneBytes(int worldRanks, size_t payloadBytes) {
  return ncclSymkAlltoAllLLRequiredPeerPlaneBytes(worldRanks > 1 ? worldRanks - 1 : 0, payloadBytes);
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLRequiredSendPlaneBytes(int worldRanks, int lsaRanks,
                                                                              size_t payloadBytes) {
  return ncclSymkAlltoAllLLRequiredPeerPlaneBytes(worldRanks > lsaRanks ? worldRanks - lsaRanks : 0, payloadBytes);
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLRequiredScratchBytes(int worldRanks, int lsaRanks,
                                                                            size_t payloadBytes) {
  return sizeof(ncclSymkAlltoAllLLScratchState) +
         ncclSymkAlltoAllLLReceivePlaneCount * ncclSymkAlltoAllLLRequiredReceivePlaneBytes(worldRanks, payloadBytes) +
         ncclSymkAlltoAllLLSendPlaneCount *
           ncclSymkAlltoAllLLRequiredSendPlaneBytes(worldRanks, lsaRanks, payloadBytes);
}

// Preserve a topology-independent payload provision by treating the configured
// budget as four worst-case planes. The actual allocation compacts GIN send
// planes according to the topology and can therefore be smaller than the budget.
constexpr __host__ __device__ size_t ncclSymkAlltoAllLLPlaneCapacityForBudget(size_t scratchBytes) {
  if (scratchBytes <= sizeof(ncclSymkAlltoAllLLScratchState)) return 0;
  size_t planeBytes = (scratchBytes - sizeof(ncclSymkAlltoAllLLScratchState)) / ncclSymkAlltoAllLLProvisionPlaneCount;
  return planeBytes & ~(ncclSymkAlltoAllLLScratchAlignment - 1);
}

constexpr __host__ __device__ size_t ncclSymkAlltoAllLLRequiredScratchBudgetBytes(int worldRanks, size_t payloadBytes) {
  return sizeof(ncclSymkAlltoAllLLScratchState) +
         ncclSymkAlltoAllLLProvisionPlaneCount * ncclSymkAlltoAllLLRequiredReceivePlaneBytes(worldRanks, payloadBytes);
}

constexpr __host__ __device__ bool ncclSymkAlltoAllLLScratchFits(int worldRanks, size_t payloadBytes,
                                                                 size_t scratchBytes) {
  return payloadBytes != 0 && ncclSymkAlltoAllLLRequiredReceivePlaneBytes(worldRanks, payloadBytes) <=
                                ncclSymkAlltoAllLLPlaneCapacityForBudget(scratchBytes);
}

// Map a compact remote-peer offset to its direct world peer. LSA is the
// inner factor of world, so (worldRank / lsaRanks, lsaRank) are the group/lane
// coordinates. Applying opposite deltas at the receiver makes the mapping its
// own inverse for a given offset.
constexpr __host__ __device__ int ncclSymkAlltoAllLLRemotePeer(int worldRank, int worldRanks, int lsaRank, int lsaRanks,
                                                               int remotePeerOffset, bool sendNotRecv) {
  int sign = sendNotRecv ? 1 : -1;
  int lsaGroupCount = worldRanks / lsaRanks;
  int groupDelta = 1 + remotePeerOffset / lsaRanks;
  int laneDelta = remotePeerOffset % lsaRanks;
  int peerGroup = worldRank / lsaRanks + sign * groupDelta;
  int peerLane = lsaRank + sign * laneDelta;
  if (peerGroup < 0) peerGroup += lsaGroupCount;
  if (peerGroup >= lsaGroupCount) peerGroup -= lsaGroupCount;
  if (peerLane < 0) peerLane += lsaRanks;
  if (peerLane >= lsaRanks) peerLane -= lsaRanks;
  return peerGroup * lsaRanks + peerLane;
}

// Max blocks for the hierarchical LSA AllGather kernel.
constexpr int ncclSymkAgHierMaxBlocks = 72;
// Largest chunk a block of the hierarchical LSA AllGather pushes.
constexpr size_t ncclSymkAgHierMaxChunkBytes = 256 << 10;

// AllGather_HierLsaST block count. nBytes is per rank.
constexpr int ncclSymkAgHierBlocksForSize(int nRanks, size_t nBytes) {
  if (size_t(nRanks) * nBytes >= (size_t(1) << 30)) return ncclSymkAgHierMaxBlocks;
  return 64;
}

// Max blocks for the hierarchical TDM AllGather kernel.
constexpr int ncclSymkAgHierTmaMaxBlocks = 48;

// Max blocks for the hierarchical LSA ReduceScatter and AllReduce kernels.
constexpr int ncclSymkHierMaxBlocks = 96;

// Widest hierarchical AllReduce launch; also its __launch_bounds__.
constexpr int ncclSymkHierArMaxThreads = 512;

// How the hierarchical LSA AllGather kernel splits nBlocks over nGroups packages. Group 0 copies with
// whole blocks where a pushing group forwards with half of each, so it gets about half as many blocks
// as each pushing group, and at least one.
constexpr __host__ __device__ int ncclSymkAgHierG0Blocks(int nBlocks, int nGroups) {
  int n = nBlocks / (2 * nGroups - 1);
  return n > 1 ? n : 1;
}
constexpr __host__ __device__ int ncclSymkAgHierGroupBlocks(int nBlocks, int nGroups) {
  int n = (nBlocks - ncclSymkAgHierG0Blocks(nBlocks, nGroups)) / (nGroups - 1);
  return n > 1 ? n : 1;
}
// Chunk size: the bytes a block pushes to each other package per round. Small launches use this one, since a
// bigger chunk would leave their blocks too few rounds to overlap.
constexpr size_t ncclSymkHierMinChunkBytes = 64 << 10;
// Chunk size of big launches. Twice the small one, so a launch does half as many flag handshakes.
constexpr size_t ncclSymkHierMaxChunkBytes = 2 * ncclSymkHierMinChunkBytes;
// Bytes per block at which a launch switches from the min to the max chunk size, so that a block always gets
// several rounds of the max chunk to overlap.
constexpr size_t ncclSymkHierChunkSwitchBlockBytes = 4 * ncclSymkHierMaxChunkBytes;
// Alignment of the landing slots. Every slot is a whole number of chunks past the first, so with chunks that
// are multiples of it, no slot, warp tile or store crosses a 4 KiB page.
constexpr size_t ncclSymkHierSlotsAlign = 4 << 10;
// Per-rank budget for the landing slots, which grow with the package count: ncclSymkHierRows() blocks
// times two rounds in flight times one slot per other package. Within it the chunk is
// ncclSymkHierMaxChunkBytes, which at the default 96 rows holds up to 11 packages; beyond that the chunk
// shrinks to fit.
constexpr size_t ncclSymkHierSlotsMaxBytes = 256 << 20;
// Flags a block of it keeps: a ready count from each other package, the block's round count, a credit
// count from each other package, then an allgather ready count (AllReduce only) from each other package.
constexpr __host__ __device__ int ncclSymkHierFlagsPerBlock(int nGroups) {
  return 3 * nGroups;
}

// Where the three-level AllReduce keeps its flags in a block's row, for nGroups packages of which nNodeGroups share
// each node. Each field is the first of a run with one flag per node peer (other packages of the node) or
// rail peer (other nodes). A run that would cover word nGroups - 1, the round count all the hierarchical kernels
// share, starts past it instead. They fit within ncclSymkHierFlagsPerBlock.
struct ncclSymkHierThreeLevelFlagLayout {
  int nodeReady; // Node peers' partial sums landed in our node slots.
  int nodeCredit; // Node peers summed what we stored to their node slots.
  int railReady; // Rail peers' node sums landed in our rail slots.
  int railCredit; // Rail peers read our node sums from their rail slots.
  int railAgReady; // Rail peers' finished pieces landed in our output.
  int nodeAgOwn; // Node peers' finished pieces landed in our output.
  int nodeAgRail; // The pieces node peers got from their rail peers landed in our output.
  int end; // One past the last flag used.

  constexpr __host__ __device__ ncclSymkHierThreeLevelFlagLayout(int nodeReady, int nodeCredit, int railReady,
                                                                 int railCredit, int railAgReady, int nodeAgOwn,
                                                                 int nodeAgRail, int end)
    : nodeReady(nodeReady), nodeCredit(nodeCredit), railReady(railReady), railCredit(railCredit),
      railAgReady(railAgReady), nodeAgOwn(nodeAgOwn), nodeAgRail(nodeAgRail), end(end) {}
};
// Places a run of n flags at or after *at, past the shared round count, and returns its first flag.
constexpr __host__ __device__ int ncclSymkHierThreeLevelFlagRun(int nGroups, int* at, int n) {
  if (*at <= nGroups - 1 && nGroups - 1 < *at + n) *at = nGroups;
  int first = *at;
  *at += n;
  return first;
}
constexpr __host__ __device__ ncclSymkHierThreeLevelFlagLayout ncclSymkHierThreeLevelFlags(int nGroups,
                                                                                           int nNodeGroups) {
  int nodePeers = nNodeGroups - 1;
  int railPeers = nGroups / nNodeGroups - 1;
  int at = 0;
  // Braced initialization runs left to right, so the runs are placed in field order.
  return ncclSymkHierThreeLevelFlagLayout{
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, nodePeers),
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, nodePeers),
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, railPeers),
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, railPeers),
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, railPeers),
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, nodePeers),
    ncclSymkHierThreeLevelFlagRun(nGroups, &at, railPeers > 0 ? nodePeers : 0),
    at};
}

// Rank of our counterpart on node n's package q in the three-level AllReduce, which owns that rank's piece:
// world rank from rank = comm.rank, LSA rank from rank = comm.lsaRank. rail spans our counterparts on every node,
// nodeX those on our node's packages.
constexpr __host__ __device__ int ncclSymkHierOwner(int rank, ncclTeam rail, ncclTeam nodeX, int n, int q) {
  return rank + (n - rail.rank) * rail.stride + (q - nodeX.rank) * nodeX.stride;
}

// Slot indices within a three-level round's nGroups - 1 slots: node peer s's sums for node n's pieces, then rail peer
// s's node sum.
constexpr __host__ __device__ int ncclSymkHierNodeSlot(int nNodes, int s, int n) {
  return s * nNodes + n;
}
constexpr __host__ __device__ int ncclSymkHierRailSlot(int nNodes, int nNodePeers, int s) {
  return nNodePeers * nNodes + s;
}

// Splits nWarps between nRoles concurrent roles in proportion to weight (weights below 1 count as 1), at least one warp
// each, in role order; role rest takes the warps the others leave. nWarps must be at least nRoles.
constexpr __host__ __device__ void ncclSymkHierWarpCounts(int nWarps, int nRoles, int const* weight, int rest,
                                                          int* count) {
  int all = 0;
  for (int i = 0; i < nRoles; i++) all += weight[i] > 1 ? weight[i] : 1;
  int left = nWarps, unset = nRoles - 1;
  for (int i = 0; i < nRoles; i++) {
    if (i == rest) continue;
    unset--;
    int const w = weight[i] > 1 ? weight[i] : 1;
    int share = (2 * nWarps * w + all) / (2 * all);
    if (share < 1) share = 1;
    int const cap = left - unset - 1;
    count[i] = share < cap ? share : cap;
    left -= count[i];
  }
  count[rest] = left;
}

// One block's row of hierPushFlags. Words [0, nGroups) are the push flags; group 0 raises none, so its
// word keeps the block's chunk count across launches. The rest count launches: the close word those
// whose local copy and forwards this block has finished, the arrive word those this rank has entered,
// and target word g those entered by the rank this block pushes to for group g.
constexpr __host__ __device__ int ncclSymkAgHierCloseWord(int nGroups) {
  return nGroups;
}
constexpr __host__ __device__ int ncclSymkAgHierArriveWord(int nGroups) {
  return nGroups + 1;
}
constexpr __host__ __device__ int ncclSymkAgHierTargetWord(int nGroups, int group) {
  return nGroups + 2 + group;
}
constexpr __host__ __device__ int ncclSymkAgHierFlagStride(int nGroups) {
  return 2 * nGroups + 2;
}

// [RCCL] Launch width for the GIN and Tma symmetric kernels. The rest default to ncclSymkMaxThreads.
// This was tuned for TDM, so if you need to change it, please add a constexpr function that 
// selects an appropriate value for the architecture and method of transfer (TDM or non-TDM).
constexpr int ncclSymkWarpsPerBlock = 16;

// Widest LL block the gfx950 symmetric kernels launch, worth 5 to 10% at the sizes where it removes an
// epoch, since an LL epoch carries one element per thread. This bounds the shared slot buffer the
// host allocates; the kernels take their slot stride from blockDim.
constexpr int ncclSymkGfx950LLThreads = 512;

constexpr __host__ __device__ int ncclSymkLLMaxSlots(int eltSize = ncclSymkLLMaxEltSize) {
  return ncclSymkMaxThreads * ncclSymkLLMaxEltSize / eltSize;
}

enum ncclSymkKernelId {
  ncclSymkKernelId_AllReduce_AGxLL_R,
  ncclSymkKernelId_AllReduce_AGxLLMC_R,
  ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST,
  ncclSymkKernelId_AllReduce_RSxLD_AGxST,
  ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC,

  ncclSymkKernelId_AllGather_LL,
  ncclSymkKernelId_AllGather_LLMC,
  ncclSymkKernelId_AllGather_TmaST,
  ncclSymkKernelId_AllGather_ST,
  ncclSymkKernelId_AllGather_TmaSTMC,
  ncclSymkKernelId_AllGather_STMC,
  ncclSymkKernelId_AllGather_RailRing_LsaSTMC,

  ncclSymkKernelId_ReduceScatter_LL,
  ncclSymkKernelId_ReduceScatter_TmaLD,
  ncclSymkKernelId_ReduceScatter_LD,
  ncclSymkKernelId_ReduceScatter_LDMC,
  ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD,
  ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC,

  // Append Genk IDs so the original Symk tuning bits remain unchanged.
  ncclSymkKernelId_AllReduce_Ring_Simple,
  ncclSymkKernelId_AllReduce_Tree_Simple,
  ncclSymkKernelId_AllGather_Ring_Simple,
  ncclSymkKernelId_ReduceScatter_Ring_Simple,

  ncclSymkKernelId_Broadcast_Ring_Simple,
  ncclSymkKernelId_Reduce_Ring_Simple,

  ncclSymkKernelId_AllReduce_Ring_LL,
  ncclSymkKernelId_AllReduce_Tree_LL,
  ncclSymkKernelId_AllGather_Ring_LL,
  ncclSymkKernelId_ReduceScatter_Ring_LL,
  ncclSymkKernelId_Broadcast_Ring_LL,
  ncclSymkKernelId_Reduce_Ring_LL,

  ncclSymkKernelId_AllReduce_Ring_LL128,
  ncclSymkKernelId_AllReduce_Tree_LL128,
  ncclSymkKernelId_AllGather_Ring_LL128,
  ncclSymkKernelId_ReduceScatter_Ring_LL128,
  ncclSymkKernelId_Broadcast_Ring_LL128,
  ncclSymkKernelId_Reduce_Ring_LL128,

  // Append new kernels so existing tuning IDs remain stable.
  ncclSymkKernelId_AlltoAll_LL,

  // RCCL's own kernels follow NCCL's, so NCCL's kernels have the same ids, tuning ids and algorithm-registry bits as
  // upstream NCCL. Add RCCL kernels at the end of this list.
  ncclSymkKernelId_AllGather_RailRing_LsaST,
  ncclSymkKernelId_AllGather_HierLsaST,
  ncclSymkKernelId_AllGather_HierLsaTmaST,
  ncclSymkKernelId_ReduceScatter_HierLsaLDST,
  ncclSymkKernelId_AllReduce_Hier2LsaLDST,
  ncclSymkKernelId_AllReduce_Hier3LsaLDST,

  ncclSymkKernelId_Count
};

using ncclSymkKernelMask = uint64_t;
static_assert(ncclSymkKernelId_Count <= 8 * sizeof(ncclSymkKernelMask), "Symmetric kernel mask is too small");

constexpr char const* ncclSymKernelStr[] = {
  // Must align with enum ncclSymkKernelId definition in src/include/sym_kernels.h
  "AllReduce_AGxLL_R", "AllReduce_AGxLLMC_R", "AllReduce_RSxTmaLD_AGxTmaST", "AllReduce_RSxLD_AGxST",
  "AllReduce_RSxLDMC_AGxSTMC", "AllGather_LL", "AllGather_LLMC", "AllGather_TmaST", "AllGather_ST", "AllGather_TmaSTMC",
  "AllGather_STMC", "AllGather_RailRing_LsaSTMC", "ReduceScatter_LL", "ReduceScatter_TmaLD", "ReduceScatter_LD",
  "ReduceScatter_LDMC", "ReduceScatter_RailA2A_LsaLD", "ReduceScatter_RailA2A_LsaLDMC",
  // Genk kernels
  "AllReduce_Ring_Simple", "AllReduce_Tree_Simple", "AllGather_Ring_Simple", "ReduceScatter_Ring_Simple",
  "Broadcast_Ring_Simple", "Reduce_Ring_Simple", "AllReduce_Ring_LL", "AllReduce_Tree_LL", "AllGather_Ring_LL",
  "ReduceScatter_Ring_LL", "Broadcast_Ring_LL", "Reduce_Ring_LL", "AllReduce_Ring_LL128", "AllReduce_Tree_LL128",
  "AllGather_Ring_LL128", "ReduceScatter_Ring_LL128", "Broadcast_Ring_LL128", "Reduce_Ring_LL128", "AlltoAll_LL",
  // RCCL kernels, which follow NCCL's
  "AllGather_RailRing_LsaST", "AllGather_HierLsaST", "AllGather_HierLsaTmaST", "ReduceScatter_HierLsaLDST",
  "AllReduce_Hier2LsaLDST", "AllReduce_Hier3LsaLDST"
};

// Per-channel view of the finalized topology ring for this rank. index is this rank's position in the ring when rank
// zero is assigned index zero; prev, next, and userRanks entries are world ranks. userRanks is ordered from this rank,
// so userRanks[0] is self, userRanks[1] is next, and userRanks[nRanks-1] is prev.
struct ncclGenkRing {
  int prev;
  int next;
  int index;
  int const* userRanks;
};

// Per-channel view of the finalized topology tree for this rank: at most one LSA child and two GIN children. All
// peers are world ranks. Indices identify the fixed ncclFlowProcessor FIFO and state used at both ends of an edge.
// A -1 entry is unused.
struct ncclGenkTree {
  int upLsa;
  int upGin;
  int upIndex;
  int downLsa;
  int downLsaIndex;
  int downGin[2];
  int downGinIndices[2];
};

// Device state for the general Ring/Tree kernels built on ncclFlowProcessor.
struct ncclGenkDevComm {
  struct ncclDevComm devComm;
#if !defined(NCCL_OS_WINDOWS)
  ncclGinSignal_t ginSignal0;
  // GIN send staging is packed by active logical CTA channel: Ring buffers first, then Tree buffers.
  // Each mask marks channels with a staging buffer.
  ncclDevResourceHandle ginFlowBuffer;
  uint64_t ringGinChannelMask;
  uint64_t treeGinChannelMask;
  static_assert(ncclSymkMaxBlocks <= sizeof(ringGinChannelMask) * 8);
  static_assert(ncclSymkMaxBlocks <= sizeof(treeGinChannelMask) * 8);
#endif
  // Resources in devComm's window.
  ncclDevResourceHandle ringBuffer;
  ncclDevResourceHandle treeBuffer;
  ncclDevResourceHandle ringLLBuffer;
  ncclDevResourceHandle treeLLBuffer;
  ncclDevResourceHandle ringLL128Buffer;
  ncclDevResourceHandle treeLL128Buffer;
  ncclDevResourceHandle connState; // Ring states followed by Tree states.
  // Profiler counters (host-pinned), indexed by channel id and per-channel entry.
  // workPhases holds per-phase timestamps published behind a fence.
  struct ncclDevProfiler* workStarted;
  struct ncclDevProfiler* workCompleted;
  struct ncclDevProfilerPhases* workPhases;
  int nResourceChannels; // Per-channel FIFOs, connection states, and signals allocated at initialization.
  int nRingChannels; // Distinct ring topologies before copyChannels expansion.
  int nTreeChannels; // Distinct tree topologies before copyChannels expansion.
  int nTreeSearchChannels; // Tree channels before double-tree expansion.
  struct ncclGenkRing* rings;
  struct ncclGenkTree* trees;
};

// Device state for the specialized symmetric kernels.
struct ncclSymkDevComm {
  struct ncclDevComm devComm;
  struct ncclLLA2AHandle lsaLLA2A;
  struct ncclGinOutboxHandle ginOutbox;
  struct ncclGinInboxA2AHandle ginInboxRail;
  struct ncclSymkAlltoAllLLScratchHandle alltoAllLLScratch;
  struct ncclGinSyncHandle ginSyncHandle;
  ncclDevResourceHandle rsGinAccumBuf;
  uint32_t rsGinAccumBytesPerBlock;
  // Ranks sharing one physical device, so a hierarchical kernel can tell the on-package half of the
  // LSA team from the cross-package half. 0 when the comm does not decompose that way.
  int hierScaleInSize;
  // Ranks sharing one host, a whole number of packages, so the three-level AllReduce can tell the in-node half of
  // the cross-package traffic from the rails between nodes. 0 when the comm does not decompose that way.
  int hierNodeSize;
  // Per block of the hierarchical AllGather, a row of flags, one per package group, that the pushing
  // block on another rank raises after each chunk.
  ncclDevResourceHandle hierPushFlags;
  // 0 selects ncclSymkAgHierMaxChunkBytes.
  uint32_t hierMaxChunkBytes;
  // Per block of the hierarchical ReduceScatter and AllReduce, two rounds of landing slots, one for each
  // other package, that the same block on that package's counterpart rank stores partial sums into.
  ncclDevResourceHandle hierSlotsBuf;
  // Per block of the hierarchical ReduceScatter and AllReduce, the flags that pace those slots: counterparts
  // raise a ready count when a round's sums land, and owners raise a credit count once they have read them.
  ncclDevResourceHandle hierFlagsBuf;
  // Chunk size: bytes of partial sums a block sends each other package per round.
  uint32_t hierChunkSize;
  // Whether the hierarchical kernels split their warps into concurrent roles, or run every role on all
  // warps in turn.
  bool hierPipeline;
  // Profiler counters (host-pinned), indexed by channel id and per-channel entry.
  // workPhases holds per-phase timestamps published behind a fence.
  struct ncclDevProfiler* workStarted;
  struct ncclDevProfiler* workCompleted;
  struct ncclDevProfilerPhases* workPhases;
};

struct ncclSymkState {
  bool initialized;
  bool genkInitStarted;
  bool genkInitialized;
  bool hasLsaMultimem;
  bool ginBackendUnsupported;
  int maxGinInboxBlocks;
  int alltoAllLLMaxResidentCtas;
  // ncclSymkHierRows() at init, so the most blocks any hierarchical launch may use.
  int hierMaxBlocks;
#if !defined(NCCL_OS_WINDOWS)
  struct {
    ncclDevResourceHandle bufHandle;
    ncclGinSignal_t signal0;
  } genkGinFlow;
#endif
  struct ncclSymkDevComm kcomm;
  struct ncclGenkDevComm genkComm;
  uint32_t alltoAllLLProvisionBytes;
};

struct ncclSymkChannelWorkRange {
  uint16_t workHi; // inclusive index of my ending work
  uint16_t fracHi; // 16-bit fraction in (0.0, 1.0] indicating where my part ends
};

// 16 bytes aligned
struct alignas(16) ncclSymkDevWork {
  uint64_t redOpArg; // must be collectively uniform
  size_t nElts;
  struct ncclWindow_vidmem *inputWin, *outputWin;
  size_t inputOff, outputOff; // these = origUserOffset + cbdPartOffset
  int rootRank;
  uint64_t sChannelId:16, nChannels:16, padding:32;
};

// Device-side profiling requested for a launch; KernelPhase implies KernelCh. Only the
// symmetric kernels stamp phases, and they read these bits at runtime.
enum ncclDevProfilerMode : uint8_t {
  ncclDevProfilerModeNone = 0,
  ncclDevProfilerModeKernelCh = 1 << 0,
  ncclDevProfilerModeKernelPhase = 1 << 1,
};

struct alignas(16) ncclSymkDevWorkArgs {
  struct ncclSymkDevComm kcomm;
  int nMaxChannels;
  int maxDynamicSmem;
  // int, not uint8_t: masking a narrower field in the symmetric-kernel prologue misaligns their hot loops.
  int profilerMode; // ncclDevProfilerMode bits; nonzero means profilerWorkCounters[nMaxChannels] follows
  // [RCCL] Member forms of the shared trailing-data helpers below (ncclSymkDevWorkArgsSize,
  // ncclSymkGetProfilerCounters, ncclSymkGetWorkRange, ncclSymkGetWorks), same layout; kept for RCCL host tests.
  __host__ static constexpr size_t calcArgsSize(int nChannels, int nWorks, bool profiler = false) {
    return alignUp(sizeof(struct ncclSymkDevWorkArgs), 16) +
           (profiler ? alignUp(nChannels * sizeof(uint64_t), 16) : size_t(0)) +
           alignUp(nChannels * sizeof(struct ncclSymkChannelWorkRange), 16) + nWorks * sizeof(struct ncclSymkDevWork);
  }
  __host__ __device__ uint64_t* getProfilerCounters() const {
    return (uint64_t*)((uint8_t*)this + alignUp(sizeof(struct ncclSymkDevWorkArgs), 16));
  }
  __host__ __device__ struct ncclSymkChannelWorkRange* getWorkRange() const {
    size_t off = alignUp(sizeof(struct ncclSymkDevWorkArgs), 16);
    if (profilerMode) off += alignUp(nMaxChannels * sizeof(uint64_t), 16);
    return (struct ncclSymkChannelWorkRange*)((uint8_t*)this + off);
  }
  __host__ __device__ struct ncclSymkDevWork* getWorks(int nChannels) const {
    return (struct ncclSymkDevWork*)((uint8_t*)this->getWorkRange() +
                                     alignUp(nChannels * sizeof(struct ncclSymkChannelWorkRange), 16));
  }
};

struct alignas(16) ncclGenkDevWorkArgs {
  struct ncclGenkDevComm kcomm;
  int nMaxChannels;
  int maxDynamicSmem;
  uint8_t profilerMode; // ncclDevProfilerMode bits; nonzero means profilerWorkCounters[nMaxChannels] follows
  int minChunkPayloadBytes;
};

// Both kernel families use the same variable-length trailing data layout:
//   if profilerMode: uint64_t profilerWorkCounters[nMaxChannels] (aligned to 16)
//   ncclSymkChannelWorkRange[nChannels] (aligned to 16)
//   ncclSymkDevWork[nWorks]
template <typename Args>
__host__ constexpr size_t ncclSymkDevWorkArgsSize(int nChannels, int nWorks, bool profiler = false) {
  return alignUp(sizeof(Args), 16) + (profiler ? alignUp(nChannels * sizeof(uint64_t), 16) : size_t(0)) +
         alignUp(nChannels * sizeof(struct ncclSymkChannelWorkRange), 16) + nWorks * sizeof(struct ncclSymkDevWork);
}

template <typename Args>
__host__ __device__ uint64_t* ncclSymkGetProfilerCounters(Args const* args) {
  return (uint64_t*)((uint8_t*)args + alignUp(sizeof(Args), 16));
}

template <typename Args>
__host__ __device__ struct ncclSymkChannelWorkRange* ncclSymkGetWorkRange(Args const* args) {
  size_t off = alignUp(sizeof(Args), 16);
  if (args->profilerMode) off += alignUp(args->nMaxChannels * sizeof(uint64_t), 16);
  return (struct ncclSymkChannelWorkRange*)((uint8_t*)args + off);
}

template <typename Args>
__host__ __device__ struct ncclSymkDevWork* ncclSymkGetWorks(Args const* args, int nChannels) {
  return (struct ncclSymkDevWork*)((uint8_t*)ncclSymkGetWorkRange(args) +
                                   alignUp(nChannels * sizeof(struct ncclSymkChannelWorkRange), 16));
}

union ncclSymkDevWorkArgs4K {
  struct ncclSymkDevWorkArgs args;
  char buf4K[4096];
};

union ncclGenkDevWorkArgs4K {
  struct ncclGenkDevWorkArgs args;
  char buf4K[4096];
};

typedef enum {
  ncclSymSendNonregRecvNonreg = 0,
  ncclSymSendNonregRecvReg = 1,
  ncclSymSendRegRecvNonreg = 2,
  ncclSymSendRegRecvReg = 3,
  ncclNumSymRegTypes = 4
} ncclSymRegType_t;

// We assume ncclComm contains a field: `ncclSymkState symkState`
ncclResult_t ncclSymkInitOnce(struct ncclComm* comm);
ncclResult_t ncclGenkInitStart(struct ncclComm* comm, bool* needGenkDevComm);
ncclResult_t ncclGenkInitEnd(struct ncclComm* comm);
ncclResult_t ncclSymkFinalize(struct ncclComm* comm);

bool ncclSymkAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                       size_t nElts);
bool ncclSymkAlltoAllLLForced(struct ncclComm* comm);
ncclSymkKernelMask ncclSymkMask(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                                size_t nElts, bool symAligned16B = true, bool ginWindowsUnregistered = false);
// Whether the hierarchical LSA kernels can run on this arch and partition mode.
bool ncclSymkHierAvailable(struct ncclComm* comm);
// Packages the hierarchical LSA kernels span on this comm, or 0 where they can't run.
int ncclSymkHierGroups(struct ncclComm* comm);
// NCCL_SYM_HIER_CTAS clamped to MAXCHANNELS, or 0 where unset.
int ncclSymkHierCtas();
// NCCL_SYM_HIER_CHUNK_BYTES clamped to 1 GiB, or 0 where unset.
size_t ncclSymkHierChunkBytes();
int64_t ncclParamSymHierPipeline();
// The most blocks a launch of a hierarchical kernel may use: NCCL_SYM_HIER_CTAS where set, else the kernel's own
// cap. The TDM AllGather never exceeds its cap. 0 for kernels that are not hierarchical.
inline int ncclSymkHierMaxBlocksLimit(enum ncclSymkKernelId kernelId) {
  int ctas = ncclSymkHierCtas();
  switch (kernelId) {
  case ncclSymkKernelId_AllGather_HierLsaST:
    return ctas > 0 ? ctas : ncclSymkAgHierMaxBlocks;
  case ncclSymkKernelId_AllGather_HierLsaTmaST:
    return ctas > 0 && ctas < ncclSymkAgHierTmaMaxBlocks ? ctas : ncclSymkAgHierTmaMaxBlocks;
  case ncclSymkKernelId_ReduceScatter_HierLsaLDST:
  case ncclSymkKernelId_AllReduce_Hier2LsaLDST:
  case ncclSymkKernelId_AllReduce_Hier3LsaLDST:
    return ctas > 0 ? ctas : ncclSymkHierMaxBlocks;
  default:
    return 0;
  }
}
// Rows of the hierarchical kernels' per-block flags and slots: the most blocks any of their launches may use.
inline int ncclSymkHierRows() {
  static_assert(ncclSymkHierMaxBlocks >= ncclSymkAgHierMaxBlocks && ncclSymkHierMaxBlocks >= ncclSymkAgHierTmaMaxBlocks,
                "the ReduceScatter and AllReduce cap bounds every hierarchical kernel");
  return ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_ReduceScatter_HierLsaLDST);
}
// Launch settings of a hierarchical kernel that moves nBytes in total over nBlocks blocks (0 if not yet known).
// Fields a kernel does not tune keep the communicator's defaults, except threads, which is 0 for those. False when
// the kernel does not apply: not hierarchical, or outside gfx1250 partition mode where it needs that.
struct ncclSymkHierTuning {
  int blocks; // Before the caller clamps it to its bounds. AllGather returns the blocks its groups can use.
  int threads; // 0 = keep the default width.
  bool pipeline;
  uint32_t chunkBytes; // Capped by what the communicator's slots hold.
};
bool ncclSymkHierLaunchTuning(struct ncclComm* comm, enum ncclSymkKernelId kernelId, size_t nBytes, int nBlocks,
                              struct ncclSymkHierTuning* tuning);

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
bool ncclSymkIsGfx950(struct ncclComm* comm);
bool ncclSymkIsGfx1250(struct ncclComm* comm);
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// Block width the gfx950 symmetric kernels launch at, split out of the symmetric tuning model so the
// size bands can be unit tested. Returns ncclSymkMaxThreads for any collective without width bands.
int ncclSymkGfx950BlockThreads(ncclFunc_t coll, bool isLL, int nRanks, size_t nBytes);
// Whether AllGather should take the store kernel over LL on gfx950, where the shared cost model
// keeps LL well past the point the store kernel overtakes it.
bool ncclSymkGfx950AllGatherPrefersStore(int nRanks, size_t nBytes);
// Whether AllGather should take the store kernel over LL on gfx1250 in partition mode.
bool ncclSymkGfx1250AllGatherPrefersStore(int nRanks, size_t nBytes);
// Whether AllGather should take the hierarchical kernel over the store kernel on gfx1250 in partition
// mode, which the shared cost model never does.
bool ncclSymkGfx1250AllGatherPrefersHier(int nRanks, size_t nBytes);
// On gfx1250 in partition mode ReduceScatter prefers the hierarchical kernel over LL above this many bus bytes.
constexpr size_t ncclSymkGfx1250RsLLMaxBytes = 1 << 20;
#endif

ncclResult_t ncclSymkMakeDevWork(struct ncclComm* comm, struct ncclTaskColl* task, struct ncclSymkDevWork* outDevWork);
bool ncclSymkTmaAvailable(struct ncclComm* comm);
// NCCL_SYM_TMA_ENABLE=2: take the DMA-staged kernel regardless of predicted time or message size.
bool ncclSymkTmaForced(struct ncclComm* comm);
bool ncclSymkTmaDeepEligible(struct ncclComm* comm, ncclSymkKernelId k, size_t nBytes, int nBlocks);

// Generated by src/device/symmetric/generate.py
extern int const ncclSymkKernelCount;
extern void* ncclSymkKernelList[/*ncclSymkKernelCount*/];
// Instrumented variants, indexed identically to ncclSymkKernelList. Selected
// (instead of ncclSymkKernelList) only when kernel-channel profiling is active.
extern void* ncclSymkKernelListProfile[/*ncclSymkKernelCount*/];
extern int ncclSymkKernelRequirements[/*ncclSymkKernelCount*/];
extern int ncclSymkKernelMaxDynamicSmem[/*ncclSymkKernelCount*/]; // initialized by ncclInitKernelsForDevice()
extern int ncclSymkKernelMaxThreads[/*ncclSymkKernelCount*/]; // initialized by ncclInitKernelsForDevice()
int ncclSymkGetKernelIndex(ncclSymkKernelId kernelId, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty);
int ncclSymkKernelMaxWarps(ncclSymkKernelId kernelId, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty);

// Generated by src/device/general/generate.py
extern int const ncclGenkKernelCount;
extern void* ncclGenkKernelList[/*ncclGenkKernelCount*/];
extern void* ncclGenkKernelListProfile[/*ncclGenkKernelCount*/];
extern int ncclGenkKernelRequirements[/*ncclGenkKernelCount*/];
extern int ncclGenkKernelMaxDynamicSmem[/*ncclGenkKernelCount*/];
int ncclGenkGetKernelIndex(ncclSymkKernelId kernelId, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty);

const char* ncclSymkKernelIdToString(int kernelId);
ncclResult_t ncclGetSymRegType(struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin,
                               ncclSymRegType_t* winRegType);
bool rcclSymkKernelIdIsLL(int kernelId);
bool rcclSymkKernelIdIsTma(int kernelId);

ncclSymkKernelMask ncclSymkLLKernelMask();
ncclSymkKernelMask ncclSymkDynamicSmemKernelMask();
ncclSymkKernelMask ncclSymkTmaKernelMask();
ncclSymkKernelMask ncclSymkGinKernelMask();
ncclSymkKernelMask ncclSymkLsaKernelMask();
ncclSymkKernelMask ncclGenkKernelMask();
ncclSymkKernelMask ncclSymkAGKernelMask();
ncclSymkKernelMask ncclSymkARKernelMask();
ncclSymkKernelMask ncclSymkRSKernelMask();
ncclSymkKernelMask ncclSymkNonGenkKernelMask();
size_t ncclSymkRsGinChunkBytes();

constexpr int ncclSymkAllGather_RailRing_ChunkSize = 1 << 20;

constexpr int ncclSymkMinWarpsPerBlock = 4;
constexpr int ncclSymkBytePerPack = 16;
constexpr __host__ __device__ int ncclSymkGetBytesPerChunk(int nWarps, int unrollPacks,
                                                           int bytePerPack = ncclSymkBytePerPack) {
  return nWarps * unrollPacks * WARP_SIZE * bytePerPack;
}

// SM kernel unroll packs
constexpr int ncclSymkUnrollPacks = 4;
constexpr int ncclSymkBytePerChunk = ncclSymkGetBytesPerChunk(ncclSymkMinWarpsPerBlock, ncclSymkUnrollPacks);

// TMA kernel unroll packs, by element size.
//
// [RCCL] The reduce deep loops carry acc0[UnrollPacks] of T plus acc1[UnrollPacks] of the
// accumulator, and AccPack is BytePack<ncclSymkBytePerPack * sizeof(Acc) / sizeof(T)> with
// Acc always float -- so a narrower T makes each accumulator pack WIDER: 32 B/pack at f32,
// 48 B at 2-byte types, 80 B at 1-byte. A single pack count therefore cannot suit all of
// them; at 16 packs everything below f32 spills the register file. Scaling the count the
// other way holds the per-lane accumulator footprint roughly flat (~512 B), so each type
// gets the widest tile it can actually hold.
constexpr __host__ __device__ int ncclSymkDeepUnrollPacks(int eltSize) {
  return eltSize >= 4 ? 16 : eltSize == 2 ? 8 : 4;
}
constexpr __host__ __device__ int ncclSymkDeepBytePerChunk(int eltSize) {
  return ncclSymkGetBytesPerChunk(ncclSymkMinWarpsPerBlock, ncclSymkDeepUnrollPacks(eltSize));
}
// [RCCL] ncclSymkTmaDeepEligible() has no datatype, so it bars on the widest chunk any
// element size produces. That is the safe direction: a narrower type's chunk is smaller,
// so it needs fewer bytes to fill one, and the picker only ever asks for more than
// necessary. The deep loops below still size themselves from their own sizeof(T).
constexpr int ncclSymkDeepMaxUnrollPacks = ncclSymkDeepUnrollPacks(4);
constexpr int ncclSymkDeepMaxBytePerChunk = ncclSymkDeepBytePerChunk(4);

// ReduceScatter LD/TmaLD small chunks use ordinary loads. Keep the kernel and
// host model on these shared sizes; kernel changes also require model validation.
// [RCCL] Chunk sizes scale with WARP_SIZE, which is 32 in the host pass and 64 on gfx9
// devices, so host and device values differ. Host users must rescale by comm->WarpSize
// (see tuning/sym_model/lsa_a2a.cc).
constexpr int ncclSymkSmallBytePerPack = 4;
constexpr int ncclSymkSmallUnrollPacks = 4;
constexpr int ncclSymkSmallBytePerChunk =
  ncclSymkGetBytesPerChunk(ncclSymkMinWarpsPerBlock, ncclSymkSmallUnrollPacks, ncclSymkSmallBytePerPack);

// Multimem bcast deep loop (single warp). A pure relay with no accumulators, so it takes
// the widest tile regardless of type.
constexpr int ncclSymkMultimemDeepBytePerChunk = ncclSymkGetBytesPerChunk(1, ncclSymkDeepMaxUnrollPacks);

// Spread concurrent MC operations across different addresses to avoid contention.
constexpr int ncclSymkMcPerRankOffsetBytes = 32 * 1024 * 1024;
static_assert(ncclSymkMcPerRankOffsetBytes % ncclSymkMultimemDeepBytePerChunk == 0);

// Large-tile TMA deep loop (AllGather: 16 B relatively aligned, store side 256 B). AllGather stages a
// tile it never reduces, so it carries no accumulator and can take double the packs without register pressure.
constexpr int ncclSymkAlign256BDeepUnrollPacks = 32;
constexpr int ncclSymkAlign256BDeepBytePerChunk =
  ncclSymkGetBytesPerChunk(ncclSymkMinWarpsPerBlock, ncclSymkAlign256BDeepUnrollPacks);

// [RCCL] Core asserts for TDM-powered kernels.  Do not remove the static asserts.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
constexpr int ncclSymkTileSmemBudget = 320 << 10; // gfx1250 has 320KiB of LDS
static_assert(ncclSymkWarpsPerBlock * ncclTmaShmemScratchWarpSize() <= ncclSymkTileSmemBudget,
              "async-tile staging windows do not fit gfx1250's per-block LDS budget");
static_assert(ncclSymkWarpsPerBlock == 16, "TDM symmetric kernels expect a 16-warp launch");
#endif

int64_t ncclParamSymGenkEnable();
#endif
