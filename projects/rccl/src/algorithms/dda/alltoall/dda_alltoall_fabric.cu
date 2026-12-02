/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/alltoall/dda_alltoall.h"

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/alltoall/alltoall_dda_fabric.h"
#include "algorithms/dda/alltoall/alltoall_dda_fabric_tdm.h"
#include "algorithms/dda/alltoall/alltoall_dda_fabric_tdm_phased_launch.h"
#include "archinfo.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "param.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>

// Push model: each rank writes its chunks into peers' scratch instead of reading from them.
// Env: RCCL_DDA_A2A_PUSH, 1 (default) = push, 0 = pull (stage sendbuff into the own scratch, peers read it).
// RCCL_DDA_A2A_TDM: 1 (default) moves that exchange through the tensor data mover on gfx1250 (8 KiB tiles, any
// alignment); otherwise, or with 0, the vector push runs.
RCCL_PARAM(DdaA2APush, "DDA_A2A_PUSH", 1);
RCCL_PARAM(DdaA2ATdm, "DDA_A2A_TDM", 1);
// RCCL_DDA_A2A_PUSH_PEER=1 (default, with RCCL_DDA_A2A_PUSH=1): peer-major push.
// Each block works on a single peer and the grid is nRanks * blocksPerPeer. Out of place only.
RCCL_PARAM(DdaA2APushPeer, "DDA_A2A_PUSH_PEER", 1);
// RCCL_DDA_A2A_PUSH_PEER_PIECES: 0 (default) or negative = automatic; 1 = a single piece (no pipelining).
// Values > 1 request that many pieces (capped at 64) for both vector and TDM peer-major pushes.
RCCL_PARAM(DdaA2APushPeerPieces, "DDA_A2A_PUSH_PEER_PIECES", 0);
// RCCL_DDA_A2A_PUSH_PEER_DRAIN: D > 0 requests D dedicated drain blocks per non-self source offset.
// 0 disables dedicated drains. -1 (default): TDM reserves about half the block budget for drains; vector uses 0.
// Dedicated drains copy received data from local scratch to recvbuff. All ranks must use the same value.
// Forced to 0 with RCCL_DDA_A2A_PUSH_PEER_EPOCH=0 (see ddaAllToAllFabricPeerDrain).
RCCL_PARAM(DdaA2APushPeerDrain, "DDA_A2A_PUSH_PEER_DRAIN", -1);
// RCCL_DDA_A2A_TDM_PEERS_IN_FLIGHT: about K peers at a time; -1 (default) = the gfx1250 default, 0 = off, K > 0 = K.
// All ranks must use the same value.
RCCL_PARAM(DdaA2ATdmPeersInFlight, "DDA_A2A_TDM_PEERS_IN_FLIGHT", -1);

namespace {

using nccl_dda_detail::DdaFabricBarrierState;

// Single source of the launch geometry: grid/block for a byte payload. The
// kernel is instantiated for int8_t, so `bytes` is the per-block element count.
static inline std::pair<dim3, dim3> ddaAllToAllFabricGeom(ncclComm* comm, size_t bytes) {
  return dda::common::getGridAndBlockDims(bytes, 1, comm->ddaFabricMaxBlocks);
}

// Automatic pieces: one per MiB of the chunk per peer, clamped to 1..maxPieces (vector: 16, TDM: 32).
// Positive RCCL_DDA_A2A_PUSH_PEER_PIECES overrides this, capped at 64; 1 disables piece pipelining.
static inline unsigned ddaAllToAllFabricPeerPieces(size_t chunkBytes, unsigned maxPieces) {
  const int64_t forced = rcclParamDdaA2APushPeerPieces();
  if (forced > 0) return static_cast<unsigned>(std::min<int64_t>(forced, 64));
  return static_cast<unsigned>(std::clamp<size_t>(chunkBytes >> 20, 1, maxPieces));
}

struct DdaA2APeerGeom {
  dim3 grid;
  dim3 block;
  int blocksPerPeer;
};

// Peer-major grid: nRanks * blocksPerPeer blocks of up to kMaxWaves 32-thread waves (the vector push uses 8 waves,
// 256 threads: that keeps small messages fast and 512 is slower below ~64 MB). `waves` is the number of waves of work
// for ONE peer's chunk. blocksPerPeer is capped so the grid stays inside the barrier's flag allocation. The result
// depends only on that, nRanks and the init-time cap, so every rank gets the same grid. Returns blocksPerPeer == 0
// when there are more peers than blocks. balanceRounds (TDM): a wave does `rounds` rounds of work, so take the fewest
// blocks that still need only as many rounds as the cap would, instead of a last round that few blocks share.
// reserved: blocks left out of the cap for the drain blocks.
static inline DdaA2APeerGeom ddaAllToAllFabricPeerGeom(ncclComm* comm, size_t waves, size_t kMaxWaves,
                                                       bool balanceRounds = false, size_t reserved = 0) {
  constexpr size_t kWave = 32;
  const size_t maxBlocks = static_cast<size_t>(comm->ddaFabricMaxBlocks);
  const size_t cap = (maxBlocks > reserved ? maxBlocks - reserved : 0) / static_cast<size_t>(comm->nRanks);
  if (cap == 0) return {dim3(1), dim3(1), 0};
  waves = std::max<size_t>(1, waves);
  size_t bpp = (waves + kMaxWaves - 1) / kMaxWaves;
  bpp = std::max<size_t>(1, std::min(bpp, cap));
  if (balanceRounds) {
    const size_t rounds = (waves + cap * kMaxWaves - 1) / (cap * kMaxWaves);
    bpp = std::max<size_t>(1, std::min(cap, (waves + rounds * kMaxWaves - 1) / (rounds * kMaxWaves)));
  }
  const size_t wavesPerBlock = std::min(kMaxWaves, (waves + bpp - 1) / bpp);
  return {dim3(static_cast<unsigned>(bpp * comm->nRanks)), dim3(static_cast<unsigned>(wavesPerBlock * kWave)),
          static_cast<int>(bpp)};
}

// Drain blocks per source offset: D > 0 as given (at most 64), 0 none, < 0 selects the kernel's default.
// TDM auto reserves about half the barrier block budget for drains across nRanks - 1 source offsets; vector uses none.
// The result depends only on the CVAR, kernel type, nRanks and init-time cap, so all ranks get the same value.
// Forced to 0 with RCCL_DDA_A2A_PUSH_PEER_EPOCH=0 (deadlocks with drain blocks); the caller limits it to blocksPerPeer.
static inline unsigned ddaAllToAllFabricPeerDrain(ncclComm* comm, bool tdm) {
  const int64_t param = rcclParamDdaA2APushPeerDrain();
  unsigned drain = 0;
  if (param >= 0) {
    drain = static_cast<unsigned>(std::min<int64_t>(param, 64));
  } else if (tdm && comm->nRanks >= 2) {
    const size_t half = static_cast<size_t>(comm->ddaFabricMaxBlocks) / 2;
    drain = static_cast<unsigned>(std::min<size_t>(half / static_cast<size_t>(comm->nRanks - 1), 64));
  }
  if (drain > 0 && !comm->ddaFabricBarrierState->barrierHost.epochFlags()) {
    INFO(NCCL_COLL,
         "DDA fabric AllToAll: drain blocks forced to 0 (instead of %u): RCCL_DDA_A2A_PUSH_PEER_EPOCH=0 deadlocks "
         "with drain blocks",
         drain);
    return 0;
  }
  return drain;
}

// The default K is half the ranks; below this floor (under 8 ranks) the default stays off.
constexpr int64_t kA2ATdmDefaultMinPeersInFlight = 4;
// The default stays off below this total AllToAll size (nRanks x bytes per peer).
constexpr size_t kA2ATdmDefaultMinTotalBytes = size_t{128} << 20;

// K peers in flight of the peer-major TDM push, 0 = the default kernel. Default: nRanks / 2 on gfx1250 if K >= 4
// and the total is >= 128 MiB.
static inline int ddaAllToAllFabricTdmPeersInFlight(ncclComm* comm, size_t bytesPerPeer, unsigned drain,
                                                    bool epochFlags) {
  const int64_t nRanks = comm->nRanks;
  // An explicit knob wins with no floors (for A/B runs): 0 is off, K > 0 is K.
  int64_t k = rcclParamDdaA2ATdmPeersInFlight();
  if (k < 0) {
    const bool gfx1250 = comm->archName != nullptr && IsArchMatch(comm->archName, "gfx1250");
    k = gfx1250 ? nRanks / 2 : 0;
    // The default also needs at least 128 MiB in total; smaller calls keep the default kernel.
    const size_t totalBytes = bytesPerPeer * static_cast<size_t>(nRanks);
    if (k < kA2ATdmDefaultMinPeersInFlight || totalBytes < kA2ATdmDefaultMinTotalBytes) {
      k = 0;
    }
  }
  // The phased kernel needs 0 < K < nRanks - 1, drain blocks and epoch flags; every input is equal on all ranks.
  if (k <= 0 || k >= nRanks - 1 || drain == 0 || !epochFlags) {
    return 0;
  }
  return static_cast<int>(k);
}

// The kernels keep the <TileBytes, UnrollPeers> template so other tile shapes can be instantiated again later.
constexpr int kA2ATdmTileBytes = dda::common::kDdaA2ATdmTileBytes;
constexpr int kA2ATdmUnrollPeers = dda::common::kDdaA2ATdmWindowBytes / kA2ATdmTileBytes;

// One warp per window of UnrollPeers tiles. The block count stays inside the
// barrier's flag allocation.
static inline std::pair<dim3, dim3> ddaAllToAllFabricTdmGeom(ncclComm* comm, size_t bytesPerRank, int tileBytes) {
  const size_t unrollPeers = dda::common::kDdaA2ATdmWindowBytes / tileBytes;
  const size_t tilesPerPeer = (bytesPerRank + tileBytes - 1) / tileBytes;
  const size_t warpsNeeded =
      dda::common::divRoundUp(tilesPerPeer * static_cast<size_t>(comm->nRanks), unrollPeers);
  const uint32_t blocks = dda::common::calcBlockCount(warpsNeeded, dda::common::kDdaA2ATdmMaxWarpsPerBlock,
                                                      comm->ddaFabricMaxBlocks);
  const uint32_t warpsPerBlock =
      std::min<uint32_t>(dda::common::kDdaA2ATdmMaxWarpsPerBlock, dda::common::divRoundUp(warpsNeeded, blocks));
  return {dim3(blocks), dim3(warpsPerBlock * dda::common::kDdaA2ATdmWave)};
}

static bool ddaAllToAllFabricTdmEligible(ncclComm* comm, const void* sendbuff, const void* recvbuff,
                                         size_t bytesPerRank) {
  if (!rcclParamDdaA2ATdm() || !TDM_TOOLCHAIN_AVAILABLE || comm->archName == nullptr ||
      !IsArchMatch(comm->archName, "gfx1250")) {
    return false;
  }
  // Out of place only (see ddaAllToAllFabricTdmPush); in-place calls take the vector all-peer push, where one thread
  // moves an offset for every peer.
  if (sendbuff == recvbuff) {
    INFO(NCCL_COLL, "DDA fabric AllToAll: TDM push does not support in-place buffers; using the vector push");
    return false;
  }
  // Any alignment: the TDM transfers peel an unaligned head and tail (Aligned=false).
  (void)bytesPerRank;
  return true;
}

// Opt this instantiation into the full dynamic LDS once per device; each launch then asks for only what it needs.
// The static is per template instantiation, so each tile shape is set up independently.
// TODO: move this to ncclDdaFabricCommInit (like ncclInitKernelsForDevice) so it fails at init, not at launch.
template <auto Kernel>
static ncclResult_t ddaAllToAllFabricTdmPrepare() {
  static std::atomic<uint64_t> doneDevs{0};
  int dev = 0;
  CUDACHECK(cudaGetDevice(&dev));
  // Devices past 64 are not cached and set the attribute on every call.
  const uint64_t devBit = dev < 64 ? uint64_t{1} << dev : 0;
  if (doneDevs.load(std::memory_order_acquire) & devBit) return ncclSuccess;
  int maxSmem = 0;
  CUDACHECK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (dda::common::kDdaA2ATdmMaxSmemBytes > maxSmem) return ncclInvalidUsage;
  CUDACHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 dda::common::kDdaA2ATdmMaxSmemBytes));
  doneDevs.fetch_or(devBit, std::memory_order_release);
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclAllToAllDdaFabricTyped(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                               cudaStream_t stream) {
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaFabricBarrierState == nullptr) {
    return ncclInvalidUsage;
  }

  const int nRanks = comm->nRanks;
  const size_t totalBytes = count * nRanks;
  if (totalBytes > comm->ddaScratchBytes) {
    WARN("DDA fabric alltoall: total %zu bytes exceeds comm scratch %zu bytes", totalBytes,
         comm->ddaScratchBytes);
    return ncclInvalidArgument;
  }

  // Use the block cap chosen at init (barrier flag buffer is sized for it);
  // count is already the byte count (kernel instantiated for int8_t).
  auto gridBlock = ddaAllToAllFabricGeom(comm, count);
  const auto& grid = gridBlock.first;
  const auto& block = gridBlock.second;

  auto* barrierState = static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState);
  dda::common::FabricGpuBarrier barrierHost = barrierState->barrierHost;

  void* peerPtrsDev = comm->ddaPeerPtrsDev;
  T** d_ipcbuffs = reinterpret_cast<T**>(peerPtrsDev);

  const char* unroll = (nRanks == 4 || nRanks == 8) ? " (unrolled)" : " (runtime)";
  if (rcclParamDdaA2APush() && rcclParamDdaA2APushPeer() && sendbuff == recvbuff) {
    INFO(NCCL_COLL, "DDA fabric AllToAll: peer-major push does not support in-place buffers; using the all-peer push");
  }
  // Peer-major TDM push (RCCL_DDA_A2A_PUSH_PEER=1 with RCCL_DDA_A2A_TDM=1): each block works on exactly one peer.
  // Out of place only, like the vector peer-major push. Falls through to the all-peer TDM push when there are more
  // peers than blocks.
  if (rcclParamDdaA2APush() && rcclParamDdaA2APushPeer() && sendbuff != recvbuff &&
      ddaAllToAllFabricTdmEligible(comm, sendbuff, recvbuff, count)) {
    constexpr int tileBytes = kA2ATdmTileBytes;
    const size_t tilesPerWave = dda::common::kDdaA2ATdmWindowBytes / tileBytes;
    const size_t tiles = (count + tileBytes - 1) / tileBytes;
    unsigned drain = ddaAllToAllFabricPeerDrain(comm, /*tdm=*/true);
    const DdaA2APeerGeom pg = ddaAllToAllFabricPeerGeom(comm, (tiles + tilesPerWave - 1) / tilesPerWave,
                                                        dda::common::kDdaA2ATdmMaxWarpsPerBlock,
                                                        /*balanceRounds=*/true,
                                                        static_cast<size_t>(drain) * (nRanks - 1));
    if (pg.blocksPerPeer > 0) {
      drain = std::min<unsigned>(drain, static_cast<unsigned>(pg.blocksPerPeer));
      const dim3 peerGrid(pg.grid.x + drain * (nRanks - 1));
      const int smemBytes = (pg.block.x / dda::common::kDdaA2ATdmWave) * dda::common::kDdaA2ATdmWindowBytes;
      const uint8_t* sendBytes = static_cast<const uint8_t*>(sendbuff);
      uint8_t* recvBytes = static_cast<uint8_t*>(recvbuff);
      uint8_t* const* scratch = reinterpret_cast<uint8_t* const*>(d_ipcbuffs);
      const int inFlight = ddaAllToAllFabricTdmPeersInFlight(comm, count, drain, barrierHost.epochFlags());
      const ncclResult_t prep =
          inFlight > 0 ? dda::common::ddaAllToAllFabricTdmPhasedPrepare()
                       : ddaAllToAllFabricTdmPrepare<
                             dda::common::ddaAllToAllFabricTdmPushPeer<kA2ATdmTileBytes, kA2ATdmUnrollPeers>>();
      if (prep == ncclSuccess) {
        const unsigned pieces = ddaAllToAllFabricPeerPieces(count, 32);
        INFO(NCCL_COLL,
             "DDA fabric AllToAll: launching peer-major TDM push kernel: nRanks=%d count=%zu tile=%d grid=%u "
             "block=%u blocksPerPeer=%d smem=%d pieces=%u drain=%u peersInFlight=%d",
             nRanks, count, tileBytes, peerGrid.x, pg.block.x, pg.blocksPerPeer, smemBytes, pieces, drain, inFlight);
        const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
        if (inFlight > 0) {
          // The peer-phased kernel lives in its own TU (dda_alltoall_fabric_tdm_phased.cu), not instantiated here.
          dda::common::ddaAllToAllFabricTdmPhasedLaunch(peerGrid, pg.block, smemBytes, stream, stopEvent, scratch,
                                                        recvBytes, sendBytes, count, comm->rank, nRanks,
                                                        pg.blocksPerPeer, pieces, drain, barrierHost, inFlight);
        } else {
          hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabricTdmPushPeer<kA2ATdmTileBytes, kA2ATdmUnrollPeers>),
                                peerGrid, pg.block, smemBytes, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                                scratch, recvBytes, sendBytes, count, comm->rank, nRanks, pg.blocksPerPeer, pieces,
                                drain, barrierHost);
        }
        CUDACHECK(cudaGetLastError());
        return ncclSuccess;
      }
    }
  }

  if (rcclParamDdaA2APush() && ddaAllToAllFabricTdmEligible(comm, sendbuff, recvbuff, count)) {
    constexpr int tileBytes = kA2ATdmTileBytes;
    auto tdmGridBlock = ddaAllToAllFabricTdmGeom(comm, count, tileBytes);
    const auto& tdmGrid = tdmGridBlock.first;
    const auto& tdmBlock = tdmGridBlock.second;
    const int warpsPerBlock = tdmBlock.x / dda::common::kDdaA2ATdmWave;
    const int smemBytes = warpsPerBlock * dda::common::kDdaA2ATdmWindowBytes;
    const uint8_t* sendBytes = static_cast<const uint8_t*>(sendbuff);
    uint8_t* recvBytes = static_cast<uint8_t*>(recvbuff);
    uint8_t* const* scratch = reinterpret_cast<uint8_t* const*>(d_ipcbuffs);

    const ncclResult_t prep =
        ddaAllToAllFabricTdmPrepare<dda::common::ddaAllToAllFabricTdmPush<kA2ATdmTileBytes, kA2ATdmUnrollPeers>>();
    if (prep == ncclSuccess) {
      INFO(NCCL_COLL,
           "DDA fabric AllToAll: launching TDM push kernel: nRanks=%d count=%zu tile=%d grid=%u block=%u smem=%d",
           nRanks, count, tileBytes, tdmGrid.x, tdmBlock.x, smemBytes);
      const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
      hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabricTdmPush<kA2ATdmTileBytes, kA2ATdmUnrollPeers>), tdmGrid,
                            tdmBlock, smemBytes, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, scratch,
                            recvBytes, sendBytes, count, comm->rank, nRanks, barrierHost);
      CUDACHECK(cudaGetLastError());
      return ncclSuccess;
    }
    INFO(NCCL_COLL, "DDA fabric AllToAll: TDM push unavailable (smem %d), using the vector push", smemBytes);
  }
  // Peer-major push: each block works on exactly one peer. Out of place only: a block drains into recvbuff slots
  // that other blocks of this rank may still be reading from sendbuff, so in-place calls take the all-peer push.
  if (rcclParamDdaA2APush() && rcclParamDdaA2APushPeer() && sendbuff != recvbuff) {
    const size_t vecWaves = (count * sizeof(T) / sizeof(uint4) + 31) / 32;
    unsigned drain = ddaAllToAllFabricPeerDrain(comm, /*tdm=*/false);
    const DdaA2APeerGeom pg = ddaAllToAllFabricPeerGeom(comm, vecWaves, 8, /*balanceRounds=*/false,
                                                        static_cast<size_t>(drain) * (nRanks - 1));
    if (pg.blocksPerPeer > 0) {
      drain = std::min<unsigned>(drain, static_cast<unsigned>(pg.blocksPerPeer));
      const dim3 peerGrid(pg.grid.x + drain * (nRanks - 1));
      const unsigned pieces = ddaAllToAllFabricPeerPieces(count * sizeof(T), 16);
      INFO(NCCL_COLL,
           "DDA fabric AllToAll: launching peer-major push kernel: nRanks=%d count=%zu grid=%u block=%u "
           "blocksPerPeer=%d pieces=%u drain=%u",
           nRanks, count, peerGrid.x, pg.block.x, pg.blocksPerPeer, pieces, drain);
      const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
      hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabricPushPeer<T>), peerGrid, pg.block, 0, stream,
                            /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff),
                            count, static_cast<const T*>(sendbuff), comm->rank, nRanks, pg.blocksPerPeer, pieces,
                            drain, barrierHost);
      CUDACHECK(cudaGetLastError());
      return ncclSuccess;
    }
    INFO(NCCL_COLL, "DDA fabric AllToAll: peer-major push needs %d blocks, only %zu allowed; using the all-peer push",
         nRanks, static_cast<size_t>(comm->ddaFabricMaxBlocks));
  }

  if (rcclParamDdaA2APush()) {
    INFO(NCCL_COLL, "DDA fabric AllToAll: launching push kernel: nRanks=%d count=%zu grid=%u block=%u%s", nRanks,
         count, grid.x, block.x, unroll);

    const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
    const T* sendPtr = static_cast<const T*>(sendbuff);
    T* recvPtr = static_cast<T*>(recvbuff);
    switch (nRanks) {
    case 4:
      hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabricPush<T, 4>), grid, block, 0, stream, /*startEvent=*/nullptr,
                            stopEvent, /*flags=*/0, d_ipcbuffs, recvPtr, count, sendPtr, comm->rank, nRanks,
                            barrierHost);
      break;
    case 8:
      hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabricPush<T, 8>), grid, block, 0, stream, /*startEvent=*/nullptr,
                            stopEvent, /*flags=*/0, d_ipcbuffs, recvPtr, count, sendPtr, comm->rank, nRanks,
                            barrierHost);
      break;
    default:
      hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabricPush<T, 0>), grid, block, 0, stream, /*startEvent=*/nullptr,
                            stopEvent, /*flags=*/0, d_ipcbuffs, recvPtr, count, sendPtr, comm->rank, nRanks,
                            barrierHost);
      break;
    }
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }

  INFO(NCCL_COLL, "DDA fabric AllToAll: launching kernel: nRanks=%d count=%zu grid=%u block=%u%s", nRanks, count,
       grid.x, block.x, unroll);

  // Stage sendbuff into this rank's scratch before the peer exchange. A single
  // host-launched cudaMemcpyAsync avoids the per-block in-kernel copy race on
  // the fabric path.
  CUDACHECK(cudaMemcpyAsync(comm->ddaScratch, sendbuff, totalBytes, cudaMemcpyDeviceToDevice, stream));

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  switch (nRanks) {
  case 4:
    hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabric<T, 4>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff), count, comm->rank, nRanks,
                          barrierHost);
    break;
  case 8:
    hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabric<T, 8>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff), count, comm->rank, nRanks,
                          barrierHost);
    break;
  default:
    hipExtLaunchKernelGGL((dda::common::ddaAllToAllFabric<T, 0>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff), count, comm->rank, nRanks,
                          barrierHost);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclAllToAllDdaFabricEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                   ncclDataType_t datatype) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // Fabric path: requires its own handler + barrier state. Fabric handle
  // exchange works across nodes within an MNNVL clique.
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaFabricBarrierState == nullptr) {
    return false;
  }
  if (comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  size_t totalCount = count * comm->nRanks;
  size_t need = totalCount * ncclTypeSize(datatype);
  if (need > comm->ddaScratchBytes) {
    return false;
  }

  // Check for data size divisible by 16 (kernel does 16-byte vectorized loads)
  if ((count * ncclTypeSize(datatype)) % 16) {
    return false;
  }

  return true;
}

uint32_t ncclAllToAllDdaFabricBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const auto grid = ddaAllToAllFabricGeom(comm, count * ncclTypeSize(datatype)).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllToAllDdaFabric(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                   ncclComm* comm, cudaStream_t stream) {
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return ncclInvalidArgument;
  }
  int typeSize = ncclTypeSize(datatype);
  return ncclAllToAllDdaFabricTyped<int8_t>(sendbuff, recvbuff, count * typeSize, comm, stream);
}
