/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Where the DDA LL tiers stage their lines: the fabric accessors serve the fabric launchers (gfx1250), the IPC ones the
 * single-node IPC launchers (AllReduce, ReduceScatter, AllGather and AlltoAll on gfx942/gfx950; Broadcast on any arch).
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#ifndef DDA_LL_REGION_H_
#define DDA_LL_REGION_H_

#include <algorithm>
#include <cstddef>

#include "algorithms/dda/dda_init_detail.h"
#include "archinfo.h"
#include "comm.h"

namespace nccl_dda_detail {

// The comm runs DDA on the single-node IPC handler, not on the fabric one, which wins when both are set. For the
// selectors and the dispatch; each LL launcher serves one transport and takes its region below.
inline bool ddaLLOnIpc(const ncclComm* comm) {
  return comm->ddaFabricMemHandler == nullptr && comm->ddaIpcMemHandler != nullptr;
}

// What a fabric LL tier needs: the fabric handler, its scratch and the peer table.
inline bool ddaFabricLLRegionReady(const ncclComm* comm) {
  return comm->ddaFabricMemHandler != nullptr && comm->ddaScratch != nullptr && comm->ddaPeerPtrsDev != nullptr;
}

// What an AllReduce, ReduceScatter, AllGather or AlltoAll IPC LL tier needs: the IPC handler and no fabric one
// (ddaLLOnIpc), scratch, the peer table, the LL epoch cells, the 8-rank single-node comm and gfx942/gfx950, the
// arches whose selectors key the IPC LL caps (gfx1250 selects by its fabric caps). Broadcast has its own check.
inline bool ddaIpcLLRegionReady(const ncclComm* comm) {
  if (!ddaLLOnIpc(comm) || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  const bool ipcArch = IsArchMatch(comm->archName, "gfx942") || IsArchMatch(comm->archName, "gfx950");
  return ipcArch && comm->ddaLLEpochDev != nullptr && comm->ddaLLEpochLen > 0 && comm->nNodes == 1 &&
         comm->nRanks == kDdaNranks;
}

// Rank r's LL lines: two banks of `bank` bytes from peers[r], bank = flag & 1.
struct DdaLLRegion {
  void** peers;
  size_t bank;
};

// Fabric: the whole scratch.
inline DdaLLRegion ddaFabricLLRegion(const ncclComm* comm) {
  return {static_cast<void**>(comm->ddaPeerPtrsDev), dda::common::ddaBankSize(comm->ddaScratchBytes)};
}

// IPC: the region at the scratch top, peer-table entries [kDdaNranks, 2 * kDdaNranks).
inline DdaLLRegion ddaIpcLLRegion(const ncclComm* comm) {
  return {static_cast<void**>(comm->ddaPeerPtrsDev) + kDdaNranks,
          dda::common::ddaBankSize(dda::common::kDdaIpcLLRegionBytes)};
}

// Grid of an IPC LL launch over unitBytes, a thread per packet: within the IPC Simple grid for those bytes, or
// wideBlocks when set (a table wide window, rcclDdaIpcLLWideBlocks), and the epoch cells, and capBlocks when set.
inline unsigned ddaIpcLLBlocks(const ncclComm* comm, size_t unitBytes, unsigned threads, uint32_t capBlocks = 0,
                               uint32_t wideBlocks = 0) {
  const size_t grid = wideBlocks > 0 ? wideBlocks : ddaIpcSimpleGeom(unitBytes, 1).first.x;
  const size_t cells = (size_t)std::max(comm->ddaLLEpochLen, 1);
  const size_t budget = dda::common::ddaCapBlocks(std::min(grid, cells), capBlocks);
  const size_t need = ((unitBytes >> 3) + threads - 1) / threads;
  return (unsigned)std::max<size_t>(std::min(need, budget), 1);
}

// Rows per peer column of an IPC LL block-per-peer launch, capped by wideBlocks, kDdaLLAgMaxBlocksPerPeer and the
// epoch cells; at least 1.
inline unsigned ddaIpcLLPeerRows(const ncclComm* comm, size_t unitBytes, unsigned threads, uint32_t wideBlocks) {
  const size_t cols = (size_t)std::max(comm->nRanks, 1);
  const size_t cells = (size_t)std::max(comm->ddaLLEpochLen, 1);
  const size_t wanted = ((unitBytes >> 3) + threads - 1) / threads;
  const size_t rows = std::min({wanted, (size_t)wideBlocks / cols, (size_t)kDdaLLAgMaxBlocksPerPeer, cells / cols});
  return (unsigned)std::max<size_t>(rows, 1);
}

} // namespace nccl_dda_detail

#endif // DDA_LL_REGION_H_
