/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL-protocol DDA all-reduce on the single-node IPC handler (gfx942, gfx950). IPC
 * runs the LL one-shot only; the kernel launch is shared with the fabric launcher through dda_ll_launch.h.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/all_reduce/dda_all_reduce.h"

#include "algorithms/dda/all_reduce/all_reduce_dda_ll.h"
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

// Single source of the LL one-shot geometry, shared by the launcher and ncclAllReduceDdaIpcLLBlocks: a thread per
// 8-byte packet in kDdaSimpleThreads-wide blocks, in the IPC Simple grid (nccl_dda_detail::ddaIpcLLBlocks). `cap`
// lowers the blocks and the threads.
std::pair<dim3, dim3> ddaArIpcLLGeom(const ncclComm* comm, size_t bytes, rcclDdaLaunchCap cap) {
  const unsigned threads = dda::common::ddaCapThreads(dda::common::kDdaSimpleThreads, cap.threads);
  return std::make_pair(dim3(nccl_dda_detail::ddaIpcLLBlocks(comm, bytes, threads, cap.blocks)), dim3(threads));
}

template <typename T>
ncclResult_t ncclAllReduceDdaIpcLLTyped(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                        cudaStream_t stream, rcclDdaLaunchCap cap) {
  const size_t bytes = count * sizeof(T);
  const size_t nPk = bytes >> 3; // 8 payload bytes per packet (for logging)

  // The IPC LL region, under the epoch counter every LL tier shares, so bank = flag & 1 never aliases.
  const auto geom = ddaArIpcLLGeom(comm, bytes, cap);
  const nccl_dda_detail::DdaLLLaunch launch{geom.first, geom.second, nccl_dda_detail::ddaIpcLLRegion(comm)};

  INFO(NCCL_COLL, "DDA IPC AllReduce LL: nRanks=%d bytes=%zu nPk=%zu grid=%u block=%u", comm->nRanks, bytes, nPk,
       launch.grid.x, launch.block.x);

  return nccl_dda_detail::ddaAllReduceLLLaunch<T>(sendbuff, recvbuff, count, comm, launch, stream);
}

} // namespace

bool ncclAllReduceDdaIpcLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                   ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (count * ncclTypeSize(datatype) > rcclDdaLLOneShotThreshold(comm)) {
    return false;
  }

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
  if (count == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t bytes = count * ncclTypeSize(datatype);

  if (bytes % 16 != 0) {
    return false;
  }
  // One packet carries 8B of payload, so the whole message has to fit the slot the bank gives each rank.
  if ((bytes >> 3) > dda::common::ddaLLArSlotPkts(nccl_dda_detail::ddaIpcLLRegion(comm).bank, comm->nRanks)) {
    return false;
  }

  return true;
}

ncclResult_t ncclAllReduceDdaIpcLL(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                   ncclRedOp_t op, ncclComm* comm, cudaStream_t stream, rcclDdaLaunchCap cap) {
  const size_t bytes = count * ncclTypeSize(datatype);

  // Callers gate on ncclAllReduceDdaIpcLLEligible, so a message it does not claim means the caller skipped it.
  if (!ncclAllReduceDdaIpcLLEligible(comm, sendbuff, recvbuff, count, datatype, op)) {
    WARN("ncclAllReduceDdaIpcLL called for a message the LL one-shot does not claim: count=%zu datatype=%d bytes=%zu",
         count, (int)datatype, bytes);
    return ncclInternalError;
  }

  INFO(NCCL_COLL,
       "AllReduce: taking DDA LL one-shot path: transport=IPC nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
       comm->nRanks, comm->nNodes, count, (int)datatype, bytes);
  switch (datatype) {
  case ncclFloat32:
    return ncclAllReduceDdaIpcLLTyped<float>(sendbuff, recvbuff, count, comm, stream, cap);
  case ncclFloat16:
    return ncclAllReduceDdaIpcLLTyped<half>(sendbuff, recvbuff, count, comm, stream, cap);
  case ncclBfloat16:
    return ncclAllReduceDdaIpcLLTyped<bf16>(sendbuff, recvbuff, count, comm, stream, cap);
  case ncclFloat8e4m3:
    return ncclAllReduceDdaIpcLLTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, count, comm, stream, cap);
  case ncclFloat8e5m2:
    return ncclAllReduceDdaIpcLLTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, count, comm, stream, cap);
  default:
    return ncclInvalidArgument;
  }
}

uint32_t ncclAllReduceDdaIpcLLBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype, rcclDdaLaunchCap cap) {
  const dim3 grid = ddaArIpcLLGeom(comm, count * ncclTypeSize(datatype), cap).first;
  return grid.x * grid.y;
}
