/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "algorithms/dda/dda_init_detail.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>

namespace {

using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::kDdaNranks;

// Grid and block: sized from the per-rank shard each rank reduces, or the arch table's rule for the total.
static inline std::pair<dim3, dim3> ddaReduceScatterIpcGeom(const ncclComm* comm, size_t recvcount, int typeSize) {
  return nccl_dda_detail::ddaIpcTunedGeom(rcclDdaIpcGeomTable(comm), ncclFuncReduceScatter,
                                          recvcount * typeSize * kDdaNranks,
                                          nccl_dda_detail::ddaIpcSimpleGeom(recvcount, typeSize));
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaIpcTyped(const void* sendbuff, void* recvbuff, size_t recvcount, ncclComm* comm,
                                                 cudaStream_t stream) {
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaIpcBarrierState == nullptr) {
    return ncclInvalidUsage;
  }

  const size_t totalCount = recvcount * comm->nRanks;
  if (totalCount * sizeof(T) > comm->ddaScratchBytes) {
    WARN("DDA IPC reduce-scatter: total element count %zu needs %zu bytes; comm scratch is %zu bytes", totalCount,
         totalCount * sizeof(T), comm->ddaScratchBytes);
    return ncclInvalidArgument;
  }

  auto gridBlock = ddaReduceScatterIpcGeom(comm, recvcount, sizeof(T));
  const auto& grid = gridBlock.first;
  const auto& block = gridBlock.second;

  auto* barrierState = static_cast<DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  dda::common::IpcGpuBarrier barrierHost = barrierState->barrierHost;

  void* peerPtrsDev = comm->ddaPeerPtrsDev;
  T** d_ipcbuffs = reinterpret_cast<T**>(peerPtrsDev);

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  const bool copyInKernel =
    dda::common::ddaReduceScatterIpcStaging(recvcount, sizeof(T)) == dda::common::DdaRsIpcStaging::InKernel;
  if (!copyInKernel) {
    CUDACHECK(cudaMemcpyAsync(comm->ddaScratch, sendbuff, totalCount * sizeof(T), cudaMemcpyDeviceToDevice, stream));
  }
  // This rank's instance: aligned when the buffers its kernel touches are; the host copy reads sendbuff at any address.
  const bool aligned = dda::common::ddaUserBuffers16ByteAligned(copyInKernel ? sendbuff : recvbuff, recvbuff);
  dda::common::ddaPickAligned(aligned, [&](auto a) {
    constexpr bool kAligned = decltype(a)::value;
    if (copyInKernel) {
      // In-kernel staging of every shard: banked whenever the whole input fits a bank.
      bool banked = false;
      T** buffs = nccl_dda_detail::ddaIpcStagingTable(barrierState, d_ipcbuffs, totalCount * sizeof(T), &banked);
      hipExtLaunchKernelGGL((banked ? &dda::common::ddaReduceScatterIpc<T, kDdaNranks, false, true, true, kAligned>
                                    : &dda::common::ddaReduceScatterIpc<T, kDdaNranks, false, true, false, kAligned>),
                            grid, block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, buffs,
                            static_cast<T*>(recvbuff), recvcount, static_cast<const T*>(sendbuff), comm->rank,
                            barrierHost);
    } else {
      hipExtLaunchKernelGGL((dda::common::ddaReduceScatterIpc<T, kDdaNranks, false, false, false, kAligned>), grid,
                            block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs,
                            static_cast<T*>(recvbuff), recvcount, static_cast<const T*>(sendbuff), comm->rank,
                            barrierHost);
    }
  });
  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclReduceScatterDdaIpcEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                     ncclDataType_t datatype, ncclRedOp_t op) {
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaIpcBarrierState == nullptr) {
    return false;
  }
  if (recvcount == 0) {
    return false;
  }
  if (comm->nNodes != 1) {
    return false;
  }
  if (comm->nRanks != nccl_dda_detail::kDdaNranks) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (datatype != ncclFloat32 && datatype != ncclFloat16 && datatype != ncclBfloat16) {
    return false;
  }

  size_t totalCount = recvcount * comm->nRanks;
  size_t need = totalCount * ncclTypeSize(datatype);
  if (need > comm->ddaScratchBytes) {
    return false;
  }

  // Check 16-byte alignment for total data
  if ((totalCount * ncclTypeSize(datatype)) % 16) {
    return false;
  }

  // Check per-rank byte alignment
  if ((recvcount * ncclTypeSize(datatype)) % 16) {
    return false;
  }

  // No buffer pointer is read, so every rank decides alike; the launch picks each rank's aligned or unaligned kernel.
  return true;
}

ncclResult_t ncclReduceScatterDdaIpc(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                     ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaIpcTyped<float>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat16:
    return ncclReduceScatterDdaIpcTyped<half>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaIpcTyped<bf16>(sendbuff, recvbuff, recvcount, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
