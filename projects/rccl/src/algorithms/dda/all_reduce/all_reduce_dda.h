/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Derived from Meta torchcomms comms/common/algorithms/all_reduce/all_reduce_dda.cuh.
 * Includes use *.h names so RCCL hipify output (src/include/...) resolves correctly.
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "algorithms/dda/device/CollCommon.h"

namespace dda::common {

// NRANKS semantics match the fabric kernels and the CollCommon helpers:
//   - NRANKS  > 0 : compile-time clique size; the peer loop is fully unrolled.
//                   nRanksRuntime is ignored.
//   - NRANKS == 0 : runtime fallback; the clique size comes from nRanksRuntime and
//                   the peer loop is partially unrolled 8-wide. One instantiation
//                   then covers every clique size instead of one kernel per count.
//
// kInPlace: sendbuff == recvbuff. The kernel then reads its input through recvbuff and never dereferences sendbuff, so
// every access to the user buffer is based on recvbuff and __restrict__ on both pointers holds.
template <typename T, int NRANKS, bool hasAcc, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceFlatIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                      const T* __restrict__ sendbuff, int selfRank, int nRanksRuntime,
                                      const IpcGpuBarrier barrier, const T* __restrict__ acc) {
  const int nRanks = (NRANKS > 0) ? NRANKS : nRanksRuntime;
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;

  const auto idxStart = gtIdx * countPerThread;
  const auto idxEnd = count;
  const auto idxStride = gridDim.x * blockDim.x * countPerThread;

  const T* const src = kInPlace ? recvbuff : sendbuff;
  copyFromSrcToDest<T>(src, ipcbuffs[selfRank], idxStart, idxEnd, idxStride);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, NRANKS>(barrierAborted, nRanks);

  // pattern=2: full reduce into recvbuff (one-shot, not scatter)
  reduceScatter<T, NRANKS, hasAcc>(ipcbuffs, recvbuff, acc, selfRank, nRanks, idxStart, idxEnd, idxStride, 2);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */, NRANKS>(barrierAborted, nRanks);
}

// kCopyInKernel: the kernel copies sendbuff into its scratch first.
// Otherwise the host copied it before the launch and barrier 1 only acquires.
// kInPlace as in ddaAllReduceFlatIpc. Without kCopyInKernel the kernel never reads sendbuff and needs no kInPlace form.
template <typename T, int NRANKS, bool hasAcc, bool kCopyInKernel = false, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceTreeIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                      const T* __restrict__ sendbuff, int selfRank, int nRanksRuntime,
                                      const IpcGpuBarrier barrier, const T* __restrict__ acc) {
  static_assert(kCopyInKernel || !kInPlace, "only the kernel-copy tree reads sendbuff");
  const int nRanks = (NRANKS > 0) ? NRANKS : nRanksRuntime;
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  const size_t countPerRank = count / nRanks;
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;

  const auto idxStart = gtIdx * countPerThread;
  const auto idxEnd = countPerRank;
  const size_t idxStride = gridDim.x * blockDim.x * countPerThread;

  // NRANKS > 0 fully unrolls the slot copy; the runtime kernel unrolls it 8-wide, like reduceScatter/allGather.
  constexpr int kSlotUnroll = (NRANKS > 0) ? NRANKS : 8;
  if constexpr (kCopyInKernel) {
    const T* const src = kInPlace ? recvbuff : sendbuff;
    // Every rank launches the same grid, so block b copies exactly the slots block b of every rank reads below.
    for (size_t idx = idxStart; idx < idxEnd; idx += idxStride) {
#pragma unroll kSlotUnroll
      for (int s = 0; s < nRanks; ++s) {
        const size_t slotIdx = idx + static_cast<size_t>(s) * countPerRank;
        *reinterpret_cast<uint4*>(&ipcbuffs[selfRank][slotIdx]) = reinterpret_cast<const uint4*>(&src[slotIdx])[0];
      }
    }
    barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, NRANKS>(barrierAborted, nRanks);
  } else {
    barrier.syncOnSameBlockIdx<false /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, NRANKS>(barrierAborted, nRanks);
  }

  reduceScatter<T, NRANKS, hasAcc>(ipcbuffs, ipcbuffs[selfRank], acc, selfRank, nRanks, idxStart, idxEnd, idxStride, 1);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, NRANKS>(barrierAborted, nRanks);

  allGather<T, NRANKS>(ipcbuffs, recvbuff, selfRank, nRanks, idxStart, idxEnd, idxStride, true);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */, NRANKS>(barrierAborted, nRanks);
}

} // namespace dda::common
