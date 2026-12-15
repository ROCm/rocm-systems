/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Derived from Meta torchcomms comms/common/algorithms/all_reduce/all_reduce_dda.cuh.
 * Adapted for alltoall collective operation.
 * Includes use *.h names so RCCL hipify output (src/include/...) resolves correctly.
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "algorithms/dda/device/CollCommon.h"

namespace dda::common {

// kStagingCopyInKernel: the kernel copies sendbuff into its scratch first; otherwise the host copied it before launch.
// kBanked (kStagingCopyInKernel only): stage in this call's staging bank, no trailing barrier; ipcbuffs then holds
// both banks' peer pointers. kAligned as in ddaAllReduceFlatIpc.
// kInPlace: sendbuff == recvbuff. The kernel then reads its input through recvbuff and never dereferences sendbuff, so
// every access to the user buffer is based on recvbuff and __restrict__ on both pointers holds. Without
// kStagingCopyInKernel the kernel never reads sendbuff and needs no kInPlace form.
template <typename T, int NRANKS, bool hasAcc, bool kStagingCopyInKernel = false, bool kBanked = false,
          bool kAligned = true, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllToAllIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                 const T* __restrict__ sendbuff, int selfRank, const IpcGpuBarrier barrier) {
  static_assert(kStagingCopyInKernel || !kBanked, "a copy before the launch cannot follow the device-side bank");
  static_assert(kStagingCopyInKernel || !kInPlace, "only the in-kernel staging copy reads sendbuff");
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  T* const* bufs = barrier.stagingBuffers<kBanked>(ipcbuffs);
  // use uint4 to do 16-byte loads to maximize memory efficiency
  // We assume that count % countPerThread == 0. This assumption is enforced
  // before kernel launch
  // TODO: we should be able to deal with left over as well
  const size_t countPerRank = count;
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;

  const auto idxStart = gtIdx * countPerThread;
  const auto idxEnd = countPerRank;
  const auto idxStride = gridDim.x * blockDim.x * countPerThread;

  if constexpr (kStagingCopyInKernel) {
    // Fuse the sendbuff -> scratch copy into the kernel (see ddaAlltoAllIpcStagesInKernel). Block b stages the slot
    // indices block b of every peer reads, so the same-block barrier holds at any grid.
    // The barrier below syncs the block before any thread writes recvbuff, so in place each input is read first.
    const T* const src = kInPlace ? recvbuff : sendbuff;
    stageShards<T, NRANKS, kAligned>(src, bufs[selfRank], count, idxStart, idxStride);
    barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, kBanked>(
      barrierAborted);
  } else {
    // Host enqueued cudaMemcpyAsync into ddaScratch before launch. It writes only the payload below ddaScratchBytes,
    // which excludes the two staging banks at the top (ddaIpcPayloadBytes), so it never overwrites a bank that peers of
    // an earlier banked call may still read. Unbanked calls that stage in the payload end with the trailing barrier.
    barrier.syncOnSameBlockIdx<false /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);
  }

  for (size_t idx = idxStart; idx < idxEnd; idx += idxStride) {
    if constexpr (kStagingCopyInKernel) {
      uint4 v[NRANKS];
#pragma unroll
      for (int r = 0; r < NRANKS; ++r) {
        v[r] = reinterpret_cast<const uint4*>(&bufs[r][idx + static_cast<size_t>(selfRank) * idxEnd])[0];
      }
#pragma unroll
      for (int r = 0; r < NRANKS; ++r) {
        if constexpr (kAligned) {
          *reinterpret_cast<uint4*>(&recvbuff[idx + static_cast<size_t>(r) * idxEnd]) = v[r];
        } else {
          ddaUserStoreLine<false>(&recvbuff[idx + static_cast<size_t>(r) * idxEnd], v[r]);
        }
      }
      continue;
    }
#pragma unroll NRANKS
    for (int r = 0; r < NRANKS; ++r) {
      int srcRank = r;
      size_t srcIdx = idx + selfRank * idxEnd;
      size_t destIdx = idx + r * idxEnd;
      if constexpr (kAligned) {
        *reinterpret_cast<uint4*>(&recvbuff[destIdx]) = reinterpret_cast<const uint4*>(&bufs[srcRank][srcIdx])[0];
      } else {
        ddaUserStoreLine<false>(&recvbuff[destIdx], reinterpret_cast<const uint4*>(&bufs[srcRank][srcIdx])[0]);
      }
    }
  }

  // Peers finish reading this rank's staging buffer before its next call reuses it; a banked call skips it.
  barrier.syncAfterPeerReads<kBanked>(barrierAborted);
}

} // namespace dda::common
