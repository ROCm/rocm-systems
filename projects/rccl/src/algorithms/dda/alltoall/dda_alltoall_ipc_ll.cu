/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA all-to-all on the single-node IPC handler (gfx942, gfx950), in
 * the table's wide window, in place too. The kernel launch is shared with the fabric launcher through dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/alltoall/dda_alltoall.h"

#include "algorithms/dda/alltoall/alltoall_dda_ll.h"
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
std::pair<dim3, dim3> ddaAllToAllIpcLLGeom(ncclComm* comm, size_t perChunkBytes) {
  const unsigned threads = dda::common::kDdaSimpleThreads;
  const uint32_t wide = rcclDdaIpcLLWideBlocks(comm, ncclFuncAlltoAll, perChunkBytes * (size_t)comm->nRanks);
  const unsigned rows = nccl_dda_detail::ddaIpcLLPeerRows(comm, perChunkBytes, threads, wide);
  return std::make_pair(dim3((unsigned)comm->nRanks, rows), dim3(threads));
}

} // namespace

bool ncclAllToAllDdaIpcLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                  ncclDataType_t datatype) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // The IPC LL region. Nothing below reads the buffers or checks in place, so every rank decides alike.
  if (!nccl_dda_detail::ddaIpcLLRegionReady(comm)) {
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
  if (perChunkBytes * 2 > dda::common::kDdaLLMaxBytes) {
    return false;
  }
  // Only in the wide window, the sizes its grid is set for.
  if (rcclDdaIpcLLWideBlocks(comm, ncclFuncAlltoAll, perChunkBytes * (size_t)comm->nRanks) == 0) {
    return false;
  }
  // One packet carries 8B of payload, so each peer's chunk has to fit the slot the bank gives it.
  if ((perChunkBytes >> 3) >
      dda::common::ddaLLPeerSlotPkts(nccl_dda_detail::ddaIpcLLRegion(comm).bank, comm->nRanks)) {
    return false;
  }

  return true;
}

uint32_t ncclAllToAllDdaIpcLLBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const auto grid = ddaAllToAllIpcLLGeom(comm, count * ncclTypeSize(datatype)).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllToAllDdaIpcLL(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                  ncclComm* comm, cudaStream_t stream) {
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return ncclInvalidArgument;
  }
  // All-to-all moves raw bytes, so the per-peer count scales to bytes.
  const size_t perChunkBytes = count * ncclTypeSize(datatype);
  const auto gridBlock = ddaAllToAllIpcLLGeom(comm, perChunkBytes);
  const nccl_dda_detail::DdaLLLaunch launch{gridBlock.first, gridBlock.second, nccl_dda_detail::ddaIpcLLRegion(comm)};

  INFO(NCCL_COLL, "DDA IPC AllToAll LL: nRanks=%d perChunkBytes=%zu grid=%ux%u block=%u (block-per-peer, bpp=%d)",
       comm->nRanks, perChunkBytes, launch.grid.x, launch.grid.y, launch.block.x, (int)launch.grid.y);

  return nccl_dda_detail::ddaAllToAllLLLaunch(sendbuff, recvbuff, perChunkBytes, comm, launch, stream);
}
