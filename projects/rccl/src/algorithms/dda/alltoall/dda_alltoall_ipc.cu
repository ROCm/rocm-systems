/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/alltoall/dda_alltoall.h"

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/alltoall/alltoall_dda.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "algorithms/dda/dda_init_detail.h"
#include "rccl_arch_thresholds.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

namespace {

using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::ddaMaxNBlocksForScratch;
using nccl_dda_detail::kDdaNranks;

// Single source of the launch geometry: grid/block for a byte payload (the
// kernel is instantiated for int8_t). The grid is sized from the per-rank-pair
// chunk, not the whole message, unless the arch table has a rule for the total.
static inline std::pair<dim3, dim3> ddaAllToAllIpcGeom(const ncclComm* comm, size_t bytes) {
  return nccl_dda_detail::ddaIpcTunedGeom(rcclDdaIpcGeomTable(comm), ncclFuncAlltoAll, bytes * kDdaNranks,
                                          dda::common::getGridAndBlockDims(bytes, 1, ddaMaxNBlocksForScratch()));
}

template <typename T>
static ncclResult_t ncclAllToAllDdaIpcTyped(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                            cudaStream_t stream) {
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaIpcBarrierState == nullptr) {
    return ncclInvalidUsage;
  }

  const size_t totalBytes = count * comm->nRanks;
  if (totalBytes > comm->ddaScratchBytes) {
    WARN("DDA IPC alltoall: total %zu bytes exceeds comm scratch %zu bytes", totalBytes,
         comm->ddaScratchBytes);
    return ncclInvalidArgument;
  }

  auto gridBlock = ddaAllToAllIpcGeom(comm, count);
  const auto& grid = gridBlock.first;
  const auto& block = gridBlock.second;

  auto* barrierState = static_cast<DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  dda::common::IpcGpuBarrier barrierHost = barrierState->barrierHost;

  void* peerPtrsDev = comm->ddaPeerPtrsDev;
  T** d_ipcbuffs = reinterpret_cast<T**>(peerPtrsDev);

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  const size_t kernelCopyMaxBytes =
    comm->archThresholds != nullptr ? comm->archThresholds->ddaA2aIpcKernelCopyMaxBytes : 0;
  const bool copyInKernel =
    dda::common::ddaAlltoAllIpcStagesInKernel(count * sizeof(T), totalBytes, kernelCopyMaxBytes);
  if (!copyInKernel) {
    CUDACHECK(cudaMemcpyAsync(comm->ddaScratch, sendbuff, totalBytes, cudaMemcpyDeviceToDevice, stream));
  }
  // This rank's instance: aligned when the buffers its kernel touches are; the host copy reads sendbuff at any address.
  const bool aligned = dda::common::ddaUserBuffers16ByteAligned(copyInKernel ? sendbuff : recvbuff, recvbuff);
  dda::common::ddaPickAligned(aligned, [&](auto a) {
    constexpr bool kAligned = decltype(a)::value;
    if (copyInKernel) {
      // In-kernel staging of the whole send buffer: banked whenever it fits a bank. In place the staging copy reads
      // through recvbuff (alltoall_dda.h); the host-copied kernel never reads sendbuff.
      bool banked = false;
      T** buffs = nccl_dda_detail::ddaIpcStagingTable(barrierState, d_ipcbuffs, totalBytes, &banked);
      const bool inPlace = sendbuff == recvbuff;
      auto kernel =
        banked ? (inPlace ? &dda::common::ddaAllToAllIpc<T, kDdaNranks, false, true, true, kAligned, true>
                          : &dda::common::ddaAllToAllIpc<T, kDdaNranks, false, true, true, kAligned>)
               : (inPlace ? &dda::common::ddaAllToAllIpc<T, kDdaNranks, false, true, false, kAligned, true>
                          : &dda::common::ddaAllToAllIpc<T, kDdaNranks, false, true, false, kAligned>);
      hipExtLaunchKernelGGL(kernel, grid, block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, buffs,
                            static_cast<T*>(recvbuff), count, static_cast<const T*>(sendbuff), comm->rank, barrierHost);
    } else {
      hipExtLaunchKernelGGL((dda::common::ddaAllToAllIpc<T, kDdaNranks, false, false, false, kAligned>), grid, block, 0,
                            stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs,
                            static_cast<T*>(recvbuff), count, static_cast<const T*>(sendbuff), comm->rank,
                            barrierHost);
    }
  });
  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclAllToAllDdaIpcEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                ncclDataType_t datatype) {
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaIpcBarrierState == nullptr) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (comm->nNodes != 1) {
    return false;
  }
  if (comm->nRanks != nccl_dda_detail::kDdaNranks) {
    return false;
  }
  if (datatype != ncclFloat32 && datatype != ncclFloat16 && datatype != ncclBfloat16) {
    return false;
  }

  size_t totalCount = count * comm->nRanks;
  size_t need = totalCount * ncclTypeSize(datatype);
  if (need > comm->ddaScratchBytes) {
    return false;
  }

  // Check for data size divisible by 16
  if ((count * ncclTypeSize(datatype)) % 16) {
    return false;
  }

  // No buffer pointer is read, so every rank decides alike; the launch picks each rank's aligned or unaligned kernel.

  return true;
}

uint32_t ncclAllToAllDdaIpcBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const auto grid = ddaAllToAllIpcGeom(comm, count * ncclTypeSize(datatype)).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllToAllDdaIpc(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                ncclComm* comm, cudaStream_t stream) {
  if (datatype != ncclFloat32 && datatype != ncclFloat16 && datatype != ncclBfloat16) {
    return ncclInvalidArgument;
  }
  int typeSize = ncclTypeSize(datatype);
  return ncclAllToAllDdaIpcTyped<int8_t>(sendbuff, recvbuff, count * typeSize, comm, stream);
}
