/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/all_reduce/dda_all_reduce.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

#include "algorithms/dda/all_reduce/all_reduce_dda.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "param.h"
#include "rccl_common.h"

// Overrides the arch table's ddaArTreeKernelCopyMaxBytes. -1 (unset) reads the table; 0 and other negatives disable.
RCCL_PARAM(DdaArTreeKernelCopyMaxBytes, "DDA_AR_TREE_KERNEL_COPY_MAX_BYTES", kDdaThresholdUnset);
// Override the arch table's push geometry (ddaArIpcPushBlockBytes, ddaArIpcPushMaxBlocks); <= 0 reads the table.
RCCL_PARAM(DdaArIpcPushBlockBytes, "DDA_AR_IPC_PUSH_BLOCK_BYTES", 0);
RCCL_PARAM(DdaArIpcPushMaxBlocks, "DDA_AR_IPC_PUSH_MAX_BLOCKS", 0);

namespace {

using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::kDdaNranks;

/** Flat below this size; tree above (see ddaAllReduceFlatIpc / ddaAllReduceTreeIpc). */
constexpr size_t kDdaFlatTreeThresholdBytes = 1ULL << 18;

// Single source of the launch geometry: grid/block for `count` elements of
// `typeSize` bytes, capped by the scratch-derived block count, or the arch table's rule.
static inline std::pair<dim3, dim3> ddaAllReduceIpcGeom(const ncclComm* comm, size_t count, int typeSize) {
  return nccl_dda_detail::ddaIpcTunedGeom(rcclDdaIpcGeomTable(comm), ncclFuncAllReduce, count * typeSize,
                                          nccl_dda_detail::ddaIpcSimpleGeom(count, typeSize));
}

// Largest tree message the kernel copies in: the env var unless unset (other negatives are 0), else the arch table.
static inline size_t ddaAllReduceTreeIpcKernelCopyMaxBytes(const ncclComm* comm) {
  const int64_t user = rcclParamDdaArTreeKernelCopyMaxBytes();
  if (user != kDdaThresholdUnset) {
    return user > 0 ? static_cast<size_t>(user) : 0;
  }
  return rcclDdaIpcArTreeKernelCopyMaxBytes(comm);
}

// The store-only two-shot runs from the push tier's minimum size up when every rank has a push buffer that fits the
// message and each rank's slice is whole 16-byte vectors.
static inline bool ddaAllReduceIpcUsePush(const ncclComm* comm, size_t count, size_t typeSize) {
  if (comm == nullptr) {
    return false;
  }
  const auto* state = static_cast<const DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  const size_t minBytes = rcclDdaIpcArPushMinBytes(comm);
  const size_t bytes = count * typeSize;
  return minBytes != 0 && bytes >= minBytes && nccl_dda_detail::ddaIpcPushFits(state, bytes) &&
         count % kDdaNranks == 0 && (count / kDdaNranks * typeSize) % 16 == 0;
}

// One 512-thread block per ddaArIpcPushBlockBytes of message, at most ddaArIpcPushMaxBlocks: every block adds a
// store barrier round per call, so small messages want few blocks.
static inline std::pair<dim3, dim3> ddaAllReduceIpcPushGeom(const ncclComm* comm, size_t bytes) {
  const rcclArchThresholds* table = comm->archThresholds;
  const int64_t userBlockBytes = rcclParamDdaArIpcPushBlockBytes();
  const int64_t userMaxBlocks = rcclParamDdaArIpcPushMaxBlocks();
  size_t blockBytes = userBlockBytes > 0 ? static_cast<size_t>(userBlockBytes)
                                         : (table != nullptr ? table->ddaArIpcPushBlockBytes : 0);
  size_t maxBlocks = userMaxBlocks > 0 ? static_cast<size_t>(userMaxBlocks)
                                       : (table != nullptr ? table->ddaArIpcPushMaxBlocks : 0);
  if (blockBytes == 0) blockBytes = bytes;
  maxBlocks = std::min<size_t>(std::max<size_t>(maxBlocks, 1), nccl_dda_detail::ddaMaxNBlocksForScratch());
  const size_t blocks = std::min(std::max<size_t>((bytes + blockBytes - 1) / blockBytes, 1), maxBlocks);
  return {dim3(static_cast<unsigned>(blocks)), dim3(dda::common::kDdaSimpleThreads)};
}

template <typename T>
static ncclResult_t ncclAllReduceDdaIpcTyped(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                             cudaStream_t stream) {
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaIpcBarrierState == nullptr) {
    return ncclInvalidUsage;
  }
  if (count * sizeof(T) > comm->ddaScratchBytes) {
    WARN("DDA IPC allreduce: element count %zu needs %zu bytes; comm scratch is %zu bytes", count, count * sizeof(T),
         comm->ddaScratchBytes);
    return ncclInvalidArgument;
  }

  const size_t sizeBytes = count * sizeof(T);
  const unsigned threads = 512;
  const bool wantTree = sizeBytes > kDdaFlatTreeThresholdBytes;
  const bool treeOk = wantTree && (count % static_cast<size_t>(kDdaNranks) == 0);

  if (wantTree && !treeOk) {
    INFO(NCCL_ALL, "DDA IPC: size %zu B > 256KB but count %zu not divisible by %d; using flat kernel", sizeBytes, count,
         kDdaNranks);
  }

  auto gridBlock = ddaAllReduceIpcGeom(comm, count, sizeof(T));
  const auto& grid = gridBlock.first;
  const auto& block = gridBlock.second;

  auto* barrierState = static_cast<DdaIpcBarrierState*>(comm->ddaIpcBarrierState);
  dda::common::IpcGpuBarrier barrierHost = barrierState->barrierHost;

  void* peerPtrsDev = comm->ddaPeerPtrsDev;
  T** d_ipcbuffs = reinterpret_cast<T**>(peerPtrsDev);

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // Every kernel takes the same arguments; only the instantiation differs.
  auto launch = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, grid, block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs,
                          static_cast<T*>(recvbuff), count, static_cast<const T*>(sendbuff), comm->rank, barrierHost,
                          nullptr);
  };
  // kInPlace kernels read through recvbuff (see all_reduce_dda.h); the host-copied tree never reads sendbuff.
  const bool inPlace = sendbuff == recvbuff;
  const bool treeCopyInKernel =
    treeOk && dda::common::ddaAllReduceTreeIpcStagesInKernel(sizeBytes, ddaAllReduceTreeIpcKernelCopyMaxBytes(comm));
  if (ddaAllReduceIpcUsePush(comm, count, sizeof(T))) {
    const auto pushGeom = ddaAllReduceIpcPushGeom(comm, sizeBytes);
    const bool pushAligned = dda::common::ddaUserBuffers16ByteAligned(inPlace ? recvbuff : sendbuff, recvbuff);
    dda::common::ddaPickAligned(pushAligned, [&](auto a) {
      constexpr bool kAligned = decltype(a)::value;
      auto* kernel = inPlace ? &dda::common::ddaAllReduceTwoShotPushIpc<T, kDdaNranks, true, kAligned>
                             : &dda::common::ddaAllReduceTwoShotPushIpc<T, kDdaNranks, false, kAligned>;
      hipExtLaunchKernelGGL(kernel, pushGeom.first, pushGeom.second, 0, stream, /*startEvent=*/nullptr, stopEvent,
                            /*flags=*/0, static_cast<T**>(barrierState->pushPeerPtrsDev), static_cast<T*>(recvbuff),
                            count, static_cast<const T*>(sendbuff), comm->rank, barrierHost);
    });
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }
  // This rank's instance: aligned when the buffers its kernel touches are; the host copy reads sendbuff at any address.
  const bool kernelReadsSend = !inPlace && (treeCopyInKernel || !treeOk);
  const bool aligned = dda::common::ddaUserBuffers16ByteAligned(kernelReadsSend ? sendbuff : recvbuff, recvbuff);
  if (treeOk && !treeCopyInKernel) {
    CUDACHECK(cudaMemcpyAsync(comm->ddaScratch, sendbuff, count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
  }
  dda::common::ddaPickAligned(aligned, [&](auto a) {
    constexpr bool kAligned = decltype(a)::value;
    if (treeCopyInKernel) {
      if (inPlace) {
        launch(&dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, false, /*kCopyInKernel=*/true, true, kAligned>);
      } else {
        launch(&dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, false, /*kCopyInKernel=*/true, false, kAligned>);
      }
    } else if (treeOk) {
      launch(&dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, false, /*kCopyInKernel=*/false, false, kAligned>);
    } else {
      // The flat kernel stages its whole input in the kernel, so it is banked whenever the message fits a bank.
      bool banked = false;
      d_ipcbuffs = nccl_dda_detail::ddaIpcStagingTable(barrierState, d_ipcbuffs, sizeBytes, &banked);
      if (inPlace) {
        launch(banked ? &dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false, true, true, kAligned>
                      : &dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false, true, false, kAligned>);
      } else {
        launch(banked ? &dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false, false, true, kAligned>
                      : &dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false, false, false, kAligned>);
      }
    }
  });

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclAllReduceDdaIpcEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                 ncclDataType_t datatype, ncclRedOp_t op) {
  if (comm == nullptr) {
    return false;
  }
  // IPC path: requires its own handler + barrier state, a single node, and
  // exactly kDdaNranks ranks (the IPC kernels fix the rank count at compile
  // time).
  if (comm->ddaIpcMemHandler == nullptr || comm->ddaIpcBarrierState == nullptr) {
    return false;
  }
  if (comm->nNodes != 1) {
    return false;
  }
  if (comm->nRanks != kDdaNranks) {
    return false;
  }
  // Checks shared by both DDA all-reduce backends.
  if (comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (count == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (datatype != ncclFloat32 && datatype != ncclFloat16 && datatype != ncclBfloat16) {
    return false;
  }
  const size_t bytes = count * ncclTypeSize(datatype);
  if (bytes > comm->ddaScratchBytes) {
    return false;
  }
  if (bytes % 16) {
    // The DDA kernels move whole 16-byte lines.
    return false;
  }
  // No buffer pointer is read, so every rank decides alike; the launch picks each rank's aligned or unaligned kernel.
  if (bytes > kDdaFlatTreeThresholdBytes) {
    if (count % comm->nRanks || ((count / comm->nRanks) * ncclTypeSize(datatype)) % 16) {
      // Two-shot/tree path: each rank reduces count/nRanks elements, so that
      // per-rank slice must also be 16-byte aligned.
      return false;
    }
  }
  return true;
}

uint32_t ncclAllReduceDdaIpcBlocks(ncclComm* comm, size_t count, ncclDataType_t datatype) {
  const size_t typeSize = ncclTypeSize(datatype);
  const auto grid = ddaAllReduceIpcUsePush(comm, count, typeSize) ? ddaAllReduceIpcPushGeom(comm, count * typeSize).first
                                                                  : ddaAllReduceIpcGeom(comm, count, typeSize).first;
  return grid.x * grid.y;
}

ncclResult_t ncclAllReduceDdaIpc(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                 ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclAllReduceDdaIpcTyped<float>(sendbuff, recvbuff, count, comm, stream);
  case ncclFloat16:
    return ncclAllReduceDdaIpcTyped<half>(sendbuff, recvbuff, count, comm, stream);
  case ncclBfloat16:
    return ncclAllReduceDdaIpcTyped<bf16>(sendbuff, recvbuff, count, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
