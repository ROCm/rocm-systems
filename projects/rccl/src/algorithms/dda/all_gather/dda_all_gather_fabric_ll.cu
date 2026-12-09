/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA fabric all-gather. The kernel launch is shared with the IPC
 * launcher (dda_all_gather_ipc_ll.cu) through dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/all_gather/dda_all_gather.h"

#include "algorithms/dda/all_gather/all_gather_dda_ll.h"
#include "comm.h"
#include "rccl_common.h"
#include "algorithms/dda/dda_init_detail.h" // nccl_dda_detail::kDdaLLAgMaxBlocksPerPeer
#include "algorithms/dda/dda_ll_launch.h"
#include "debug.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "algorithms/dda/dda_ll_region.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

using dda::common::ddaLLAgSlotPkts;
using nccl_dda_detail::kDdaLLAgMaxBlocksPerPeer;

// Adaptive block-per-peer fan-out. One block per peer for small messages
// larger ones split a peer's packet range across blocksPerPeer blocks
//
//   blocksPerPeer = clamp(ceil(nPk / kDdaLLAgPktsPerBlock), 1, cap)
//
// 256 pkts/block is one packet per thread at 256 threads.
constexpr size_t kDdaLLAgPktsPerBlock = 256;

// Blocks per peer for a given per-rank payload.
static inline int ddaLLAgBlocksPerPeer(size_t perRankBytes) {
  const size_t nPk = perRankBytes >> 3; // 8 payload bytes per packet
  if (nPk <= kDdaLLAgPktsPerBlock) {
    return 1;
  }
  size_t bpp = (nPk + kDdaLLAgPktsPerBlock - 1) / kDdaLLAgPktsPerBlock;
  if (bpp > (size_t)kDdaLLAgMaxBlocksPerPeer) {
    bpp = (size_t)kDdaLLAgMaxBlocksPerPeer;
  }
  return (int)bpp;
}

// Single source of the launch geometry: grid.x = peer (nRanks), grid.y = the
// per-peer packet split; 256 threads/block.
static inline std::pair<dim3, dim3> ddaAllGatherFabricLLGeom(ncclComm* comm, size_t perRankBytes) {
  const unsigned threads = 256;
  const int blocksPerPeer = ddaLLAgBlocksPerPeer(perRankBytes);
  return std::make_pair(dim3((unsigned)comm->nRanks, (unsigned)blocksPerPeer), dim3(threads));
}

} // namespace

bool ncclAllGatherDdaFabricLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t sendcount,
                                      ncclDataType_t datatype) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (!nccl_dda_detail::ddaFabricLLRegionReady(comm)) {
    return false;
  }
  if (sendcount == 0) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t perRankBytes = sendcount * ncclTypeSize(datatype);
  if (perRankBytes % 16 != 0) {
    return false;
  }

  if (perRankBytes * (size_t)comm->nRanks > rcclDdaLLThreshold(comm, ncclFuncAllGather)) {
    return false;
  }
  // One packet carries 8B of payload, so this rank's contribution has to fit the
  // slot the bank gives each rank. A bank too small for one packet per rank takes
  // the tier out entirely.
  if ((perRankBytes >> 3) > ddaLLAgSlotPkts(nccl_dda_detail::ddaFabricLLRegion(comm).bank, comm->nRanks)) {
    return false;
  }

  return true;
}

uint32_t ncclAllGatherDdaFabricLLBlocks(ncclComm* comm, size_t sendcount, ncclDataType_t datatype) {
  const auto grid = ddaAllGatherFabricLLGeom(comm, sendcount * ncclTypeSize(datatype)).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllGatherDdaFabricLL(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                                      ncclComm* comm, cudaStream_t stream) {
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return ncclInvalidArgument;
  }
  // AllGather is a pure copy, so the payload moves as raw bytes, like ncclAllGatherDdaFabric.
  const size_t perRankBytes = sendcount * ncclTypeSize(datatype);
  const auto gridBlock = ddaAllGatherFabricLLGeom(comm, perRankBytes);
  const nccl_dda_detail::DdaLLLaunch launch{gridBlock.first, gridBlock.second,
                                            nccl_dda_detail::ddaFabricLLRegion(comm)};

  INFO(NCCL_COLL, "DDA fabric AllGather LL: nRanks=%d perRankBytes=%zu grid=%ux%u block=%u (block-per-peer, bpp=%u)",
       comm->nRanks, perRankBytes, launch.grid.x, launch.grid.y, launch.block.x, launch.grid.y);

  return nccl_dda_detail::ddaAllGatherLLLaunch(sendbuff, recvbuff, perRankBytes, comm, launch, stream);
}
