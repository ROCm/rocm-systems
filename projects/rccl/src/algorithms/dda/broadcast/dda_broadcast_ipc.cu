/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/broadcast/dda_broadcast.h"
#include "algorithms/dda/dda_init_detail.h"
#include "checks.h"
#include "comm.h"
#include "rccl_common.h"
#include <hip/hip_ext.h>

RCCL_PARAM(DdaIpcBcThreads, "DDA_IPC_BC_THREADS", 0);

namespace {

template <bool kBanked>
__global__ void ddaBroadcastIpcSimple(const int8_t* send, int8_t* recv, size_t bytes, int rank, int root,
                                      int8_t* const* peers, dda::common::IpcGpuBarrier barrier) {
  int8_t* const stage = barrier.stagingBuffers<kBanked>(peers)[root];
  const size_t start = (blockDim.x * blockIdx.x + threadIdx.x) * sizeof(uint4);
  const size_t end = bytes;
  const size_t stride = gridDim.x * blockDim.x * sizeof(uint4);

  if (rank == root) {
    dda::common::copyFromSrcToDest(send, stage, start, end, stride);
  }
  bool aborted = false;
  barrier.syncOnSameBlockIdx<true, true, kBanked>(aborted);
  if (rank != root || recv != send) {
    dda::common::copyFromSrcToDest(stage, recv, start, end, stride);
  }
  barrier.syncAfterPeerReads<kBanked>(aborted);
}

} // namespace

bool ncclBroadcastDdaIpcEligible(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const int width = ncclTypeSize(datatype);
  return comm && comm->nNodes == 1 && comm->nRanks == nccl_dda_detail::kDdaNranks &&
         comm->ddaIpcMemHandler && comm->ddaIpcBarrierState && comm->ddaScratch && comm->ddaPeerPtrsDev &&
         width > 0 && count > 0 && count <= comm->ddaScratchBytes / width;
}

uint32_t ncclBroadcastDdaIpcBlocks(ncclComm*, size_t count, ncclDataType_t datatype) {
  return nccl_dda_detail::ddaIpcSimpleGeom(count * ncclTypeSize(datatype), 1).first.x;
}

ncclResult_t ncclBroadcastDdaIpc(const void* send, void* recv, size_t count, ncclDataType_t datatype,
                                 int root, ncclComm* comm, cudaStream_t stream) {
  const size_t bytes = count * ncclTypeSize(datatype);
  auto geom = nccl_dda_detail::ddaIpcSimpleGeom(bytes, 1);
  const int64_t threads = rcclParamDdaIpcBcThreads();
  if (threads >= 64 && threads <= kDdaBcMaxThreads && threads % 64 == 0) {
    geom.second.x = static_cast<unsigned>(threads);
  }
  const auto* state = static_cast<nccl_dda_detail::DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  bool banked = true;
  auto peers = nccl_dda_detail::ddaIpcStagingTable(state, reinterpret_cast<int8_t**>(comm->ddaPeerPtrsDev),
                                                   bytes, &banked);
  hipExtLaunchKernelGGL((banked ? &ddaBroadcastIpcSimple<true> : &ddaBroadcastIpcSimple<false>),
                        geom.first, geom.second, 0, stream, nullptr,
                        rcclTakeAddonStopEvent(comm), 0, static_cast<const int8_t*>(send), static_cast<int8_t*>(recv),
                        bytes, comm->rank, root, peers, state->barrierHost);
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}
