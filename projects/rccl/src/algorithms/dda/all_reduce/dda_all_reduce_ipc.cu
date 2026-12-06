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
#include "archinfo.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "param.h"
#include "rccl_common.h"

// Overrides the arch table's ddaArTreeKernelCopyMaxBytes. -1 (unset) reads the table; 0 and other negatives disable.
RCCL_PARAM(DdaArTreeKernelCopyMaxBytes, "DDA_AR_TREE_KERNEL_COPY_MAX_BYTES", kDdaThresholdUnset);

namespace {

using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::kDdaNranks;

/** Flat below this size; tree above (see ddaAllReduceFlatIpc / ddaAllReduceTreeIpc). */
constexpr size_t kDdaFlatTreeThresholdBytes = 1ULL << 18;

static inline bool ddaAllReduceIpcUsesTree(size_t count, int typeSize) {
  return count * typeSize > kDdaFlatTreeThresholdBytes && count % static_cast<size_t>(kDdaNranks) == 0;
}

// gfx950 tree block caps by per-rank slice bytes (8 ranks, measured with bf16 on MI350X). A block covers 8 KiB of
// the slice per pass, and the fastest grid depends on how the slice splits into passes, not on the most blocks.
struct DdaArIpcBlockStep {
  size_t maxSliceBytes;
  uint32_t maxBlocks;
  bool evenPasses; // spread the slice evenly over the fewest passes maxBlocks allows
};
constexpr DdaArIpcBlockStep kGfx950ArIpcTreeSteps[] = {
  {288u << 10, 48, false}, // <= 2.25 MiB messages: one pass
  {352u << 10, 24, false},
  {464u << 10, 32, false},
  {512u << 10, 40, false},
  {SIZE_MAX, 24, true},
};
// The flat kernel runs one pass up to its 256 KiB ceiling.
constexpr uint32_t kGfx950ArIpcFlatMaxBlocks = 32;

constexpr bool ddaArIpcGridsFitTheBarrier() {
  for (const DdaArIpcBlockStep& step : kGfx950ArIpcTreeSteps) {
    if (step.maxBlocks > DDA_IPC_AR_MAXBLOCKS) return false;
  }
  return kGfx950ArIpcFlatMaxBlocks <= DDA_IPC_AR_MAXBLOCKS;
}
static_assert(ddaArIpcGridsFitTheBarrier(), "the IPC barrier is sized for DDA_IPC_AR_MAXBLOCKS");

static inline size_t ddaAllReduceIpcMaxBlocks(const ncclComm* comm, bool tree, size_t gridCount, int typeSize) {
  if (comm == nullptr || comm->archName == nullptr || !IsArchMatch(comm->archName, "gfx950")) {
    return DDA_IPC_MAXBLOCKS;
  }
  if (!tree) {
    return kGfx950ArIpcFlatMaxBlocks;
  }
  const size_t sliceBytes = gridCount * typeSize;
  const DdaArIpcBlockStep* step = kGfx950ArIpcTreeSteps;
  while (sliceBytes > step->maxSliceBytes) ++step;
  if (!step->evenPasses) {
    return step->maxBlocks;
  }
  const size_t need = dda::common::getGridAndBlockDims(gridCount, typeSize, SIZE_MAX).first.x;
  const size_t passes = (need + step->maxBlocks - 1) / step->maxBlocks;
  return (need + passes - 1) / passes;
}

// Single source of the launch geometry: grid/block for `count` elements of `typeSize` bytes.
// The tree kernel strides only this rank's count/kDdaNranks slice, so its grid is sized on the slice;
// a full-count grid leaves blocks idle that still pay for every barrier.
static inline std::pair<dim3, dim3> ddaAllReduceIpcGeom(const ncclComm* comm, size_t count, int typeSize) {
  const bool tree = ddaAllReduceIpcUsesTree(count, typeSize);
  const size_t gridCount = tree ? count / kDdaNranks : count;
  const size_t maxBlocks = ddaAllReduceIpcMaxBlocks(comm, tree, gridCount, typeSize);
  return dda::common::getGridAndBlockDims(gridCount, typeSize, maxBlocks);
}

// Largest tree message the kernel copies in: the env var unless unset (other negatives are 0), else the arch table.
static inline size_t ddaAllReduceTreeIpcKernelCopyMaxBytes(const ncclComm* comm) {
  const int64_t user = rcclParamDdaArTreeKernelCopyMaxBytes();
  if (user != kDdaThresholdUnset) {
    return user > 0 ? static_cast<size_t>(user) : 0;
  }
  return rcclDdaIpcArTreeKernelCopyMaxBytes(comm);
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
  const bool treeOk = ddaAllReduceIpcUsesTree(count, sizeof(T));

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
  if (treeCopyInKernel) {
    if (inPlace) {
      launch(
        dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, /*hasAcc=*/false, /*kCopyInKernel=*/true, /*kInPlace=*/true>);
    } else {
      launch(dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, /*hasAcc=*/false, /*kCopyInKernel=*/true>);
    }
  } else if (treeOk) {
    CUDACHECK(cudaMemcpyAsync(comm->ddaScratch, sendbuff, count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    launch(dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, /*hasAcc=*/false>);
  } else if (inPlace) {
    launch(dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, /*hasAcc=*/false, /*kInPlace=*/true>);
  } else {
    launch(dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, /*hasAcc=*/false>);
  }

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
    // 16-byte alignment: the DDA kernels do 16-byte vectorized loads.
    return false;
  }
  if (!dda::common::ddaUserBuffers16ByteAligned(sendbuff, recvbuff)) {
    return false;
  }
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
  const auto grid = ddaAllReduceIpcGeom(comm, count, ncclTypeSize(datatype)).first;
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
