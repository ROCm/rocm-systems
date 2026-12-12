/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA reduce-scatter on the single-node IPC handler (gfx942, gfx950).
 * Always the shard kernel, never the spread one; the kernel launch is shared with the fabric launcher through
 * dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/dda_ll_launch.h"
#include "algorithms/dda/dda_ll_region.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_ll.h"
#include "comm.h"
#include "debug.h"
#include "rccl_common.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

// The grid ncclReduceScatterDdaIpcLLBlocks reports: ddaIpcLLBlocks, on the table's wide grid inside its window. Past
// the window, where an env-raised RCCL_DDA_IPC_LL_THRESHOLD keeps RS on LL, it is the IPC Simple grid again, as below
// the window.
dim3 ddaReduceScatterIpcLLGrid(const ncclComm* comm, size_t shardBytes) {
  const uint32_t wide = rcclDdaIpcLLWideBlocks(comm, ncclFuncReduceScatter, shardBytes * (size_t)comm->nRanks);
  return dim3(nccl_dda_detail::ddaIpcLLBlocks(comm, shardBytes, dda::common::kDdaSimpleThreads, /*capBlocks=*/0,
                                              wide));
}

template <typename T>
ncclResult_t ncclReduceScatterDdaIpcLLTyped(const void* sendbuff, void* recvbuff, size_t recvcount, ncclComm* comm,
                                            cudaStream_t stream) {
  const size_t bytes = recvcount * sizeof(T); // per-rank shard bytes
  const size_t nPk = bytes >> 3;              // 8 payload bytes per packet

  // The IPC LL region; bank 1 starts at its bank size, matching the other LL tiers there.
  const nccl_dda_detail::DdaLLLaunch launch{ddaReduceScatterIpcLLGrid(comm, bytes),
                                            dim3(dda::common::kDdaSimpleThreads),
                                            nccl_dda_detail::ddaIpcLLRegion(comm)};

  INFO(NCCL_COLL, "DDA IPC ReduceScatter LL: nRanks=%d shardBytes=%zu nPk=%zu grid=%u block=%u bankSize=%zu",
       comm->nRanks, bytes, nPk, launch.grid.x, launch.block.x, launch.region.bank);

  return nccl_dda_detail::ddaReduceScatterLLLaunch<T>(sendbuff, recvbuff, recvcount, comm, launch, stream);
}

} // namespace

bool ncclReduceScatterDdaIpcLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                       ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // The IPC LL region. Nothing below reads the buffers, so every rank decides alike.
  if (!nccl_dda_detail::ddaIpcLLRegionReady(comm)) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (recvcount == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t bytes = recvcount * ncclTypeSize(datatype); // per-rank shard

  if (bytes % 16 != 0) {
    return false;
  }
  // Slot holds kDdaLLRsMaxBytes of payload (stride = cap/8 packets).
  if (bytes > dda::common::kDdaLLRsMaxBytes) {
    return false;
  }
  // The shard fits the per-rank slot of the 4 MiB LL bank (dda::common::ddaLLRsSlotPkts).
  return (bytes >> 3) <= dda::common::ddaLLRsSlotPkts(nccl_dda_detail::ddaIpcLLRegion(comm).bank, comm->nRanks);
}

uint32_t ncclReduceScatterDdaIpcLLBlocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype) {
  return ddaReduceScatterIpcLLGrid(comm, recvcount * ncclTypeSize(datatype)).x;
}

ncclResult_t ncclReduceScatterDdaIpcLL(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                       ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaIpcLLTyped<float>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat16:
    return ncclReduceScatterDdaIpcLLTyped<half>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaIpcLLTyped<bf16>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat8e4m3:
    return ncclReduceScatterDdaIpcLLTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat8e5m2:
    return ncclReduceScatterDdaIpcLLTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, recvcount, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
