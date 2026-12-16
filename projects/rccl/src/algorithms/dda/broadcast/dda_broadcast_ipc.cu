/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launchers + eligibility for the DDA Broadcast over IPC: the Simple one-shot, and the two-phase kernel with its
 * pipelined form.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/broadcast/dda_broadcast.h"
#include "algorithms/dda/broadcast/broadcast_dda_ipc.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/device/CollCommon.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "rccl_common.h"
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

using dda::common::ddaUserLoadLine;
using dda::common::ddaUserStoreLine;
using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::kDdaNranks;

static_assert(kDdaBcIpcGranuleBytes == static_cast<size_t>(kDdaNranks) * sizeof(uint4), "one 16 B unit per rank");

constexpr size_t kDdaBcIpcPipeSweepBytes = kDdaBcIpcPipeThreads * sizeof(uint4);
// Sub-slice: 1/8 of an owner's share per step, long enough to outlast a step's barrier, short enough to pipeline.
constexpr size_t kDdaBcIpcPipeStepsPerShare = 8;
constexpr size_t kDdaBcIpcPipeMinSubBytes = 384 * 1024;
constexpr size_t kDdaBcIpcPipeMaxSubBytes = 1280 * 1024;
constexpr int kDdaBcIpcPipeOwners = kDdaNranks - 1;

bool ddaBcUsesPipe(const ncclComm* comm, size_t bytes) {
  const size_t minBytes = rcclDdaBcIpcPipeMinBytes(comm);
  return minBytes != 0 && bytes >= minBytes;
}

// Rounded up to whole block sweeps.
size_t ddaBcIpcPipeSubBytes(size_t bytes) {
  const size_t perOwner = (bytes + kDdaBcIpcPipeOwners - 1) / kDdaBcIpcPipeOwners;
  const size_t sub = std::clamp<size_t>((perOwner + kDdaBcIpcPipeStepsPerShare - 1) / kDdaBcIpcPipeStepsPerShare,
                                        kDdaBcIpcPipeMinSubBytes, kDdaBcIpcPipeMaxSubBytes);
  return (sub + kDdaBcIpcPipeSweepBytes - 1) / kDdaBcIpcPipeSweepBytes * kDdaBcIpcPipeSweepBytes;
}

// The root stages its buffer in its own staging, then every rank copies it out. bytes is a multiple of 16
// (ncclBroadcastDdaIpcEligible), so no line runs past the user buffers. kAligned is per rank and only picks
// how a thread touches the user buffers; the lines each thread moves are the same, so blocks pair up across ranks.
template <bool kBanked, bool kAligned>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaBroadcastIpcSimple(const int8_t* send, int8_t* recv, size_t bytes, int rank, int root,
                                        int8_t* const* peers, const dda::common::IpcGpuBarrier barrier) {
  bool aborted = false;  // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  int8_t* const stage = barrier.stagingBuffers<kBanked>(peers)[root];
  const size_t start = (static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x) * sizeof(uint4);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x * sizeof(uint4);

  if (rank == root) {
    for (size_t i = start; i < bytes; i += stride) {
      *reinterpret_cast<uint4*>(stage + i) = ddaUserLoadLine<kAligned>(send + i);
    }
  }
  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, kBanked>(aborted);
  if (rank != root || recv != send) {
    for (size_t i = start; i < bytes; i += stride) {
      ddaUserStoreLine<kAligned>(recv + i, *reinterpret_cast<const uint4*>(stage + i));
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

// The two-phase kernel runs the default IPC Simple grid of one slice (bytes / nRanks), as the IPC all-gather does.
std::pair<dim3, dim3> ddaBroadcastIpc2PhaseGeom(size_t sliceBytes) {
  return nccl_dda_detail::ddaIpcSimpleGeom(sliceBytes, 1);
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

// ddaBroadcastIpc2Phase runs the IPC all-gather grid at one slice (bytes / nRanks) per rank. Every input is
// rank-uniform; per-rank buffer alignment only picks the kernel variant.
bool ncclBroadcastDdaIpc2PhaseEligible(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  if (comm == nullptr || comm->ddaIpcMemHandler == nullptr || comm->ddaScratch == nullptr ||
      comm->ddaPeerPtrsDev == nullptr || comm->ddaIpcBarrierState == nullptr) {
    return false;
  }
  if (comm->nNodes != 1 || comm->nRanks != kDdaNranks || count == 0) {
    return false;
  }
  const size_t bytes = count * ncclTypeSize(datatype);
  return bytes % kDdaBcIpcGranuleBytes == 0 && bytes <= comm->ddaScratchBytes;
}

uint32_t ncclBroadcastDdaIpc2PhaseBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const size_t bytes = count * ncclTypeSize(datatype);
  if (ddaBcUsesPipe(comm, bytes)) {
    return kDdaBcIpcPipeBlocks;
  }
  const auto grid = ddaBroadcastIpc2PhaseGeom(bytes / kDdaNranks).first;
  return grid.x * grid.y;
}

ncclResult_t ncclBroadcastDdaIpc2Phase(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                       int root, ncclComm* comm, cudaStream_t stream) {
  if (!ncclBroadcastDdaIpc2PhaseEligible(comm, count, datatype) || root < 0 || root >= comm->nRanks) {
    return ncclInvalidUsage;
  }
  using T = int8_t;
  using Kernel = decltype(&dda::common::ddaBroadcastIpc2Phase<T, kDdaNranks, true, true>);
  // [sendbuff aligned][recvbuff aligned]; a non-root never reads sendbuff.
  static constexpr Kernel kKernels[2][2] = {
    {dda::common::ddaBroadcastIpc2Phase<T, kDdaNranks, false, false>,
     dda::common::ddaBroadcastIpc2Phase<T, kDdaNranks, false, true>},
    {dda::common::ddaBroadcastIpc2Phase<T, kDdaNranks, true, false>,
     dda::common::ddaBroadcastIpc2Phase<T, kDdaNranks, true, true>}};
  const bool sendAligned = comm->rank != root || reinterpret_cast<uintptr_t>(sendbuff) % sizeof(uint4) == 0;
  const bool recvAligned = reinterpret_cast<uintptr_t>(recvbuff) % sizeof(uint4) == 0;
  auto* barrierState = static_cast<DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  T** ipcbuffs = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  const size_t bytes = count * ncclTypeSize(datatype);
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  if (ddaBcUsesPipe(comm, bytes)) {
    using PipeKernel = decltype(&dda::common::ddaBroadcastIpcPipe<kDdaNranks, true, true>);
    // [sendbuff aligned][recvbuff aligned], as kKernels.
    static constexpr PipeKernel kPipeKernels[2][2] = {
      {dda::common::ddaBroadcastIpcPipe<kDdaNranks, false, false>,
       dda::common::ddaBroadcastIpcPipe<kDdaNranks, false, true>},
      {dda::common::ddaBroadcastIpcPipe<kDdaNranks, true, false>,
       dda::common::ddaBroadcastIpcPipe<kDdaNranks, true, true>}};
    const size_t subBytes = ddaBcIpcPipeSubBytes(bytes);
    INFO(NCCL_COLL,
         "DDA Broadcast IPC pipelined: nRanks=%d root=%d bytes=%zu grid=%u block=%u subBytes=%zu sendAligned=%d "
         "recvAligned=%d",
         comm->nRanks, root, bytes, kDdaBcIpcPipeBlocks, kDdaBcIpcPipeThreads, subBytes, static_cast<int>(sendAligned),
         static_cast<int>(recvAligned));
    hipExtLaunchKernelGGL(kPipeKernels[sendAligned][recvAligned], dim3(kDdaBcIpcPipeBlocks),
                          dim3(kDdaBcIpcPipeThreads), 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                          ipcbuffs, static_cast<T*>(recvbuff), bytes, subBytes, static_cast<const T*>(sendbuff),
                          comm->rank, root, barrierState->barrierHost);
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }
  const size_t sliceBytes = bytes / kDdaNranks;
  const auto gridBlock = ddaBroadcastIpc2PhaseGeom(sliceBytes);

  INFO(NCCL_COLL,
       "DDA Broadcast IPC 2-phase: nRanks=%d root=%d bytes=%zu grid=%ux%u block=%u sendAligned=%d recvAligned=%d",
       comm->nRanks, root, bytes, gridBlock.first.x, gridBlock.first.y, gridBlock.second.x,
       static_cast<int>(sendAligned), static_cast<int>(recvAligned));

  hipExtLaunchKernelGGL(kKernels[sendAligned][recvAligned], gridBlock.first, gridBlock.second, 0, stream,
                        /*startEvent=*/nullptr, stopEvent, /*flags=*/0, ipcbuffs, static_cast<T*>(recvbuff),
                        sliceBytes, static_cast<const T*>(sendbuff), comm->rank, root, barrierState->barrierHost);
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}
