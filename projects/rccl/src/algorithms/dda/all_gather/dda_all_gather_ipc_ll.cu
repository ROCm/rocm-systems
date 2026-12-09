/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA all-gather on the single-node IPC handler (gfx942, gfx950), in
 * the table's wide window. The kernel launch is shared with the fabric launcher through dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/all_gather/dda_all_gather.h"

#include "algorithms/dda/all_gather/all_gather_dda_ll.h"
#include "algorithms/dda/dda_ll_launch.h"
#include "algorithms/dda/dda_ll_region.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "comm.h"
#include "debug.h"
#include "rccl_common.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

// Single source of the launch geometry: grid.x = peer (nRanks), grid.y = the rows within the wide window's blocks
// (nccl_dda_detail::ddaIpcLLPeerRows); kDdaSimpleThreads threads/block.
std::pair<dim3, dim3> ddaAllGatherIpcLLGeom(ncclComm* comm, size_t perRankBytes) {
  const unsigned threads = dda::common::kDdaSimpleThreads;
  const uint32_t wide = rcclDdaIpcLLWideBlocks(comm, ncclFuncAllGather, perRankBytes * (size_t)comm->nRanks);
  const unsigned rows = nccl_dda_detail::ddaIpcLLPeerRows(comm, perRankBytes, threads, wide);
  return std::make_pair(dim3((unsigned)comm->nRanks, rows), dim3(threads));
}

} // namespace

bool ncclAllGatherDdaIpcLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t sendcount,
                                   ncclDataType_t datatype) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // The IPC LL region. Nothing below reads the buffers, so every rank decides alike.
  if (!nccl_dda_detail::ddaIpcLLRegionReady(comm)) {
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

  // Only in the wide window, the sizes its grid is set for.
  const size_t totalBytes = perRankBytes * (size_t)comm->nRanks;
  if (rcclDdaIpcLLWideBlocks(comm, ncclFuncAllGather, totalBytes) == 0) {
    return false;
  }
  // One packet carries 8B of payload, so this rank's contribution has to fit the slot the bank gives each rank.
  if ((perRankBytes >> 3) >
      dda::common::ddaLLAgSlotPkts(nccl_dda_detail::ddaIpcLLRegion(comm).bank, comm->nRanks)) {
    return false;
  }

  return true;
}

uint32_t ncclAllGatherDdaIpcLLBlocks(ncclComm* comm, size_t sendcount, ncclDataType_t datatype) {
  const auto grid = ddaAllGatherIpcLLGeom(comm, sendcount * ncclTypeSize(datatype)).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllGatherDdaIpcLL(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                                   ncclComm* comm, cudaStream_t stream) {
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return ncclInvalidArgument;
  }
  // AllGather is a pure copy, so the payload moves as raw bytes.
  const size_t perRankBytes = sendcount * ncclTypeSize(datatype);
  const auto gridBlock = ddaAllGatherIpcLLGeom(comm, perRankBytes);
  const nccl_dda_detail::DdaLLLaunch launch{gridBlock.first, gridBlock.second, nccl_dda_detail::ddaIpcLLRegion(comm)};

  INFO(NCCL_COLL, "DDA IPC AllGather LL: nRanks=%d perRankBytes=%zu grid=%ux%u block=%u (block-per-peer, bpp=%u)",
       comm->nRanks, perRankBytes, launch.grid.x, launch.grid.y, launch.block.x, launch.grid.y);

  return nccl_dda_detail::ddaAllGatherLLLaunch(sendbuff, recvbuff, perRankBytes, comm, launch, stream);
}
