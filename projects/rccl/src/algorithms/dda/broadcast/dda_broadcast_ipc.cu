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

namespace {

// One 16B line of a user buffer: a vector access when this rank's buffers are 16B aligned, else bytewise.
template <bool kAligned>
__device__ __forceinline__ uint4 ddaBcLoadLine(const int8_t* src) {
  if constexpr (kAligned) {
    return *reinterpret_cast<const uint4*>(src);
  } else {
    uint4 v;
    __builtin_memcpy(&v, src, sizeof(v));
    return v;
  }
}

template <bool kAligned>
__device__ __forceinline__ void ddaBcStoreLine(int8_t* dst, uint4 v) {
  if constexpr (kAligned) {
    *reinterpret_cast<uint4*>(dst) = v;
  } else {
    __builtin_memcpy(dst, &v, sizeof(v));
  }
}

// The root stages its buffer in its own staging, then every rank copies it out. bytes is a multiple of 16
// (ncclBroadcastDdaIpcEligible), so no line runs past the user buffers. kAligned is per rank and only picks
// how a thread touches the user buffers; the lines each thread moves are the same, so blocks pair up across ranks.
template <bool kBanked, bool kAligned>
__global__ void ddaBroadcastIpcSimple(const int8_t* send, int8_t* recv, size_t bytes, int rank, int root,
                                      int8_t* const* peers, const dda::common::IpcGpuBarrier barrier) {
  bool aborted = false;  // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  int8_t* const stage = barrier.stagingBuffers<kBanked>(peers)[root];
  const size_t start = (static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x) * sizeof(uint4);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x * sizeof(uint4);

  if (rank == root) {
    for (size_t i = start; i < bytes; i += stride) {
      *reinterpret_cast<uint4*>(stage + i) = ddaBcLoadLine<kAligned>(send + i);
    }
  }
  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, kBanked>(aborted);
  if (rank != root || recv != send) {
    for (size_t i = start; i < bytes; i += stride) {
      ddaBcStoreLine<kAligned>(recv + i, *reinterpret_cast<const uint4*>(stage + i));
    }
  }
  // Peers finish reading the root's staging before its next call reuses it; a banked call skips it.
  barrier.syncAfterPeerReads<kBanked>(aborted);
}

// Grid and block: the IPC Simple grid for the message, or the arch table's rule.
std::pair<dim3, dim3> ddaBroadcastIpcGeom(const ncclComm* comm, size_t bytes) {
  return nccl_dda_detail::ddaIpcTunedGeom(rcclDdaIpcGeomTable(comm), ncclFuncBroadcast, bytes,
                                          nccl_dda_detail::ddaIpcSimpleGeom(bytes, 1));
}

} // namespace

// Reads no buffer pointers, so every rank decides alike.
bool ncclBroadcastDdaIpcEligible(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  if (comm == nullptr || comm->nNodes != 1 || comm->nRanks != nccl_dda_detail::kDdaNranks) {
    return false;
  }
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaIpcBarrierState == nullptr || comm->ddaScratch == nullptr ||
      comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  const int width = ncclTypeSize(datatype);
  if (width <= 0 || count == 0 || count > comm->ddaScratchBytes / width) {
    return false;
  }
  // The kernel moves whole 16B lines.
  return (count * width) % sizeof(uint4) == 0;
}

uint32_t ncclBroadcastDdaIpcBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  return ddaBroadcastIpcGeom(comm, count * ncclTypeSize(datatype)).first.x;
}

ncclResult_t ncclBroadcastDdaIpc(const void* send, void* recv, size_t count, ncclDataType_t datatype, int root,
                                 ncclComm* comm, cudaStream_t stream) {
  const size_t bytes = count * ncclTypeSize(datatype);
  const auto geom = ddaBroadcastIpcGeom(comm, bytes);
  const auto* state = static_cast<nccl_dda_detail::DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  bool banked = false;
  int8_t** const peers =
    nccl_dda_detail::ddaIpcStagingTable(state, reinterpret_cast<int8_t**>(comm->ddaPeerPtrsDev), bytes, &banked);
  // A non-root rank never reads send.
  const uintptr_t addrs =
    reinterpret_cast<uintptr_t>(recv) | (comm->rank == root ? reinterpret_cast<uintptr_t>(send) : 0);
  const bool aligned = addrs % sizeof(uint4) == 0;
  auto kernel = banked ? (aligned ? &ddaBroadcastIpcSimple<true, true> : &ddaBroadcastIpcSimple<true, false>) :
                         (aligned ? &ddaBroadcastIpcSimple<false, true> : &ddaBroadcastIpcSimple<false, false>);
  hipExtLaunchKernelGGL(kernel, geom.first, geom.second, 0, stream, /*startEvent=*/nullptr,
                        rcclTakeAddonStopEvent(comm), /*flags=*/0, static_cast<const int8_t*>(send),
                        static_cast<int8_t*>(recv), bytes, comm->rank, root, peers, state->barrierHost);
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}
