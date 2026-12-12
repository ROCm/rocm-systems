/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA broadcast on the single-node IPC handler, on any arch (no arch
 * gate). The geometry and the kernel launch are shared with the fabric launcher through dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/broadcast/dda_broadcast.h"

#include "algorithms/dda/broadcast/broadcast_dda_ll.h"
#include "algorithms/dda/dda_ll_launch.h"
#include "algorithms/dda/dda_ll_region.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "comm.h"
#include "debug.h"
#include "rccl_common.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

bool ncclBroadcastDdaIpcLLEligible(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  if (comm == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->ddaIpcMemHandler == nullptr) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  const size_t bytes = count * ncclTypeSize(datatype);
  if (bytes % 16 != 0) {
    return false;
  }
  if (bytes > rcclDdaLLThreshold(comm, ncclFuncBroadcast)) {
    return false;
  }
  if ((bytes >> 3) > dda::common::ddaLLBcSlotPkts(nccl_dda_detail::ddaIpcLLRegion(comm).bank, comm->nRanks)) {
    return false;
  }
  // Both the root and the non-root grid must fit the epoch cells.
  const dim3 r = nccl_dda_detail::ddaLLBcGrid(comm, /*isRoot=*/true, bytes);
  const dim3 n = nccl_dda_detail::ddaLLBcGrid(comm, /*isRoot=*/false, bytes);
  const long most = (long)r.x * r.y > (long)n.x ? (long)r.x * r.y : (long)n.x;
  return comm->ddaLLEpochDev != nullptr && most <= (long)comm->ddaLLEpochLen;
}

uint32_t ncclBroadcastDdaIpcLLBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const dim3 g = nccl_dda_detail::ddaLLBcGrid(comm, /*isRoot=*/true, count * ncclTypeSize(datatype));
  return g.x * g.y;
}

ncclResult_t ncclBroadcastDdaIpcLL(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                   int root, ncclComm* comm, cudaStream_t stream) {
  const size_t bytes = count * ncclTypeSize(datatype);
  const bool isRoot = comm->rank == root;
  const nccl_dda_detail::DdaLLLaunch launch{nccl_dda_detail::ddaLLBcGrid(comm, isRoot, bytes),
                                            dim3(nccl_dda_detail::ddaLLBcThreads(comm)),
                                            nccl_dda_detail::ddaIpcLLRegion(comm)};
  const bool aligned = nccl_dda_detail::ddaLLBcAligned(sendbuff, recvbuff, isRoot);

  INFO(NCCL_COLL, "DDA IPC Broadcast LL: nRanks=%d root=%d bytes=%zu grid=%ux%u block=%u aligned=%d", comm->nRanks,
       root, bytes, launch.grid.x, launch.grid.y, launch.block.x, (int)aligned);

  return nccl_dda_detail::ddaBroadcastLLLaunch(sendbuff, recvbuff, bytes, root, aligned, comm, launch, stream);
}
