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

// kBanked: stage in this call's staging bank, no trailing barrier; ipcbuffs then holds both banks' peer pointers.
// kInPlace: sendbuff == recvbuff. The kernel then reads its input through recvbuff and never dereferences sendbuff, so
// every access to the user buffer is based on recvbuff and __restrict__ on both pointers holds.
template <typename T, int NRANKS, bool hasAcc, bool kInPlace = false, bool kBanked = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceFlatIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                      const T* __restrict__ sendbuff, int selfRank, const IpcGpuBarrier barrier,
                                      const T* __restrict__ acc) {
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  T* const* bufs = barrier.stagingBuffers<kBanked>(ipcbuffs);
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;

  const auto idxStart = gtIdx * countPerThread;
  const auto idxEnd = count;
  const auto idxStride = gridDim.x * blockDim.x * countPerThread;

  const T* const src = kInPlace ? recvbuff : sendbuff;
  copyFromSrcToDest<T>(src, bufs[selfRank], idxStart, idxEnd, idxStride);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, kBanked>(
    barrierAborted);

  // pattern=2: full reduce into recvbuff (one-shot, not scatter)
  reduceScatter<T, NRANKS, hasAcc>(bufs, recvbuff, acc, selfRank, NRANKS, idxStart, idxEnd, idxStride, 2);

  // Peers finish reading this rank's staging buffer before its next call reuses it; a banked call skips it.
  barrier.syncAfterPeerReads<kBanked>(barrierAborted);
}

// kCopyInKernel: the kernel copies sendbuff into its scratch first.
// Otherwise the host copied it before the launch and barrier 1 only acquires.
// kInPlace as in ddaAllReduceFlatIpc. Without kCopyInKernel the kernel never reads sendbuff and needs no kInPlace form.
template <typename T, int NRANKS, bool hasAcc, bool kCopyInKernel = false, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceTreeIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                      const T* __restrict__ sendbuff, int selfRank, const IpcGpuBarrier barrier,
                                      const T* __restrict__ acc) {
  static_assert(kCopyInKernel || !kInPlace, "only the kernel-copy tree reads sendbuff");
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  const size_t countPerRank = count / NRANKS;
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;

  const auto idxStart = gtIdx * countPerThread;
  const auto idxEnd = countPerRank;
  const size_t idxStride = gridDim.x * blockDim.x * countPerThread;

  if constexpr (kCopyInKernel) {
    const T* const src = kInPlace ? recvbuff : sendbuff;
    // Every rank launches the same grid, so block b copies exactly the slots block b of every rank reads below.
    for (size_t idx = idxStart; idx < idxEnd; idx += idxStride) {
#pragma unroll NRANKS
      for (int s = 0; s < NRANKS; ++s) {
        const size_t slotIdx = idx + static_cast<size_t>(s) * countPerRank;
        *reinterpret_cast<uint4*>(&ipcbuffs[selfRank][slotIdx]) = reinterpret_cast<const uint4*>(&src[slotIdx])[0];
      }
    }
    barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);
  } else {
    barrier.syncOnSameBlockIdx<false /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);
  }

  reduceScatter<T, NRANKS, hasAcc>(ipcbuffs, ipcbuffs[selfRank], acc, selfRank, NRANKS, idxStart, idxEnd, idxStride, 1);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);

  allGather<T, NRANKS>(ipcbuffs, recvbuff, selfRank, NRANKS, idxStart, idxEnd, idxStride, true);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>(barrierAborted);
}

// Two-shot that only stores to peers. Over PCIe, concurrent peer loads are several times slower than peer stores
// below a few MiB, so each rank stores slice s of its input into slot selfRank of rank s's push buffer, reduces its
// own slice from its local buffer, and stores the result into slot selfRank of every peer's gather region. ipcbuffs
// are the fine-grained push buffers (nccl_dda_detail::kDdaIpcPushBufferBytes): [0, count) scatter slots,
// [count, 2 * count) gather slots, and the store-barrier flags at flagOffset.
// Barrier 0 orders this call's stores after every peer left the previous kernel on the comm. A rank's buffer is
// next stored to by a peer only after that peer passed the following call's barrier 0, which this rank reaches after
// its final local copy, so no trailing barrier is needed. Block b's call counter gives this call's three barrier
// values.
template <typename T, int NRANKS, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceTwoShotPushIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                             const T* __restrict__ sendbuff, int selfRank, const IpcGpuBarrier barrier,
                                             size_t flagOffset) {
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  const size_t countPerRank = count / NRANKS;
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;
  const size_t idxStart = gtIdx * countPerThread;
  const size_t idxStride = gridDim.x * blockDim.x * countPerThread;
  const T* const src = kInPlace ? recvbuff : sendbuff;
  T* const self = ipcbuffs[selfRank];

  uint32_t* flags[NRANKS];
#pragma unroll
  for (int r = 0; r < NRANKS; ++r) {
    flags[r] = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(ipcbuffs[r]) + flagOffset);
  }
  uint32_t* const callCounter = flags[selfRank] + kIpcStoreFlagSlots + blockIdx.x;
  __shared__ uint32_t callBaseShared;
  if (threadIdx.x == 0) {
    callBaseShared = *callCounter;
  }
  __syncthreads();
  const uint32_t callBase = callBaseShared;

  barrier.syncByStores<false /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(flags, callBase + 1,
                                                                                            barrierAborted);

  for (size_t idx = idxStart; idx < countPerRank; idx += idxStride) {
#pragma unroll NRANKS
    for (int i = 0; i < NRANKS; ++i) {
      const int dst = (selfRank + i) % NRANKS;
      *reinterpret_cast<uint4*>(&ipcbuffs[dst][selfRank * countPerRank + idx]) =
        reinterpret_cast<const uint4*>(&src[dst * countPerRank + idx])[0];
    }
  }

  barrier.syncByStores<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(flags, callBase + 2,
                                                                                           barrierAborted);

  for (size_t idx = idxStart; idx < countPerRank; idx += idxStride) {
    uint4 sum = reinterpret_cast<const uint4*>(&self[idx])[0];
#pragma unroll NRANKS
    for (int r = 1; r < NRANKS; ++r) {
      sum = vecElementAdd<T>(sum, reinterpret_cast<const uint4*>(&self[r * countPerRank + idx])[0]);
    }
    *reinterpret_cast<uint4*>(&recvbuff[selfRank * countPerRank + idx]) = sum;
#pragma unroll NRANKS
    for (int i = 1; i < NRANKS; ++i) {
      const int dst = (selfRank + i) % NRANKS;
      *reinterpret_cast<uint4*>(&ipcbuffs[dst][count + selfRank * countPerRank + idx]) = sum;
    }
  }

  barrier.syncByStores<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(flags, callBase + 3,
                                                                                           barrierAborted);

  for (size_t idx = idxStart; idx < countPerRank; idx += idxStride) {
#pragma unroll NRANKS
    for (int i = 1; i < NRANKS; ++i) {
      const int r = (selfRank + i) % NRANKS;
      *reinterpret_cast<uint4*>(&recvbuff[r * countPerRank + idx]) =
        reinterpret_cast<const uint4*>(&self[count + r * countPerRank + idx])[0];
    }
  }
  if (threadIdx.x == 0) {
    *callCounter = callBase + 3;
  }
}

} // namespace dda::common
