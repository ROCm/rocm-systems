/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA fabric all-to-all.
 * Personalized analogue of dda_all_gather_fabric_ll.cu; reuses the codepath-
 * agnostic ddaAllToAllFabricLL kernel from alltoall_dda_ll.h, through the launch it
 * shares with the IPC launcher (dda_alltoall_ipc_ll.cu) in dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/alltoall/dda_alltoall.h"

#include "algorithms/dda/alltoall/alltoall_dda_ll.h"
#include "comm.h"
#include "algorithms/dda/dda_init_detail.h" // nccl_dda_detail::kDdaLLAgMaxBlocksPerPeer
#include "debug.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "algorithms/dda/dda_ll_launch.h"
#include "algorithms/dda/dda_ll_region.h"
#include "rccl_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

using dda::common::ddaLLBlocksPerPeer;
using dda::common::ddaLLPeerSlotPkts;
using dda::common::kDdaLLMaxBytes;
using nccl_dda_detail::kDdaLLAgMaxBlocksPerPeer;

// Single source of the launch geometry: grid.x = peer (nRanks), grid.y = the
// per-peer packet split; 256 threads/block, so 256 pkts/block is one packet per thread.
static inline std::pair<dim3, dim3> ddaAllToAllFabricLLGeom(ncclComm* comm, size_t perChunkBytes) {
  const unsigned threads = 256;
  // A gather block polls a slot written by a peer block of another index, so the whole grid must be
  // co-resident: blocks per peer are capped at the comm-wide CU budget's share. A peer always keeps
  // one block, so past nRanks > ddaFabricMaxBlocks the grid is nRanks blocks, above the budget.
  const unsigned blocksPerPeer =
    ddaLLBlocksPerPeer(perChunkBytes, comm->nRanks, (size_t)kDdaLLAgMaxBlocksPerPeer,
                       (size_t)std::max(comm->ddaFabricMaxBlocks, 0));
  return std::make_pair(dim3((unsigned)comm->nRanks, blocksPerPeer), dim3(threads));
}

} // namespace

bool ncclAllToAllDdaFabricLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                     ncclDataType_t datatype) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (!nccl_dda_detail::ddaFabricLLRegionReady(comm)) {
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

  const size_t perChunkBytes = count * ncclTypeSize(datatype);
  // Payload is staged as 8-byte LL packets; each 16B store covers 2 packets.
  if (perChunkBytes % 16 != 0) {
    return false;
  }
  // expand from 8B to 16B
  if (perChunkBytes * 2 > kDdaLLMaxBytes) {
    return false;
  }
  // One packet carries 8B of payload, so each peer's chunk has to fit the slot the bank gives it.
  if ((perChunkBytes >> 3) > ddaLLPeerSlotPkts(nccl_dda_detail::ddaFabricLLRegion(comm).bank, comm->nRanks)) {
    return false;
  }

  return true;
}

uint32_t ncclAllToAllDdaFabricLLBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const auto grid = ddaAllToAllFabricLLGeom(comm, count * ncclTypeSize(datatype)).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllToAllDdaFabricLL(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                     ncclComm* comm, cudaStream_t stream) {
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return ncclInvalidArgument;
  }
  // All-to-all moves raw bytes, so the per-peer count scales to bytes, like ncclAllToAllDdaFabric.
  const size_t perChunkBytes = count * ncclTypeSize(datatype);
  const auto gridBlock = ddaAllToAllFabricLLGeom(comm, perChunkBytes);
  const nccl_dda_detail::DdaLLLaunch launch{gridBlock.first, gridBlock.second,
                                            nccl_dda_detail::ddaFabricLLRegion(comm)};

  INFO(NCCL_COLL, "DDA fabric AllToAll LL: nRanks=%d perChunkBytes=%zu grid=%ux%u block=%u (block-per-peer, bpp=%d)",
       comm->nRanks, perChunkBytes, launch.grid.x, launch.grid.y, launch.block.x, (int)launch.grid.y);

  return nccl_dda_detail::ddaAllToAllLLLaunch(sendbuff, recvbuff, perChunkBytes, comm, launch, stream);
}
