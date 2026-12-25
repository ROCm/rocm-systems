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
// kAligned: this rank's user buffers are 16 B aligned; else they are touched at their elements' alignment
// (ddaUserLoadLine). Picked per rank at launch; both instances move the same lines and pair up in the barrier.
template <typename T, int NRANKS, bool hasAcc, bool kInPlace = false, bool kBanked = false, bool kAligned = true>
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
  copyFromSrcToDest<T, kAligned>(src, bufs[selfRank], idxStart, idxEnd, idxStride);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */, kBanked>(
    barrierAborted);

  // pattern=2: full reduce into recvbuff (one-shot, not scatter)
  reduceScatter<T, NRANKS, hasAcc, /*kBatchPeers=*/true, kAligned>(bufs, recvbuff, acc, selfRank, NRANKS, idxStart,
                                                                   idxEnd, idxStride, 2);

  // Peers finish reading this rank's staging buffer before its next call reuses it; a banked call skips it.
  barrier.syncAfterPeerReads<kBanked>(barrierAborted);
}

// kCopyInKernel: the kernel copies sendbuff into its scratch first.
// Otherwise the host copied it before the launch and barrier 1 only acquires.
// kInPlace and kAligned as in ddaAllReduceFlatIpc. Without kCopyInKernel the kernel never reads sendbuff and needs no
// kInPlace form.
template <typename T, int NRANKS, bool hasAcc, bool kCopyInKernel = false, bool kInPlace = false, bool kAligned = true>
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
        if constexpr (kAligned) {
          *reinterpret_cast<uint4*>(&ipcbuffs[selfRank][slotIdx]) = reinterpret_cast<const uint4*>(&src[slotIdx])[0];
        } else {
          *reinterpret_cast<uint4*>(&ipcbuffs[selfRank][slotIdx]) = ddaUserLoadLine<false>(&src[slotIdx]);
        }
      }
    }
    barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);
  } else {
    barrier.syncOnSameBlockIdx<false /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);
  }

  reduceScatter<T, NRANKS, hasAcc>(ipcbuffs, ipcbuffs[selfRank], acc, selfRank, NRANKS, idxStart, idxEnd, idxStride, 1);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);

  allGather<T, NRANKS, /*kBatchPeers=*/false, kAligned>(ipcbuffs, recvbuff, selfRank, NRANKS, idxStart, idxEnd,
                                                        idxStride, true);

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>(barrierAborted);
}

// Two-shot that only stores to peers. Over PCIe, concurrent peer loads are several times slower than peer stores
// below a few MiB, so each rank stores slice s of its input into slot selfRank of rank s's push buffer, reduces its
// own slice from its local buffer, and stores the result into slot selfRank of every peer's gather region. ipcbuffs
// are the fine-grained push buffers (nccl_dda_detail::kDdaIpcPushBufferBytes): [0, count) scatter slots,
// [count, 2 * count) gather slots.
// Barrier 0 orders this call's stores after every peer left the previous kernel on the comm. A rank's buffer is
// next stored to by a peer only after that peer passed the following call's barrier 0, which this rank reaches after
// its final local copy, so no trailing barrier is needed. bf16 sums in fp32 and rounds once, as the flat kernel does.
// kInPlace and kAligned as in ddaAllReduceFlatIpc.
template <typename T, int NRANKS, bool kInPlace = false, bool kAligned = true>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceTwoShotPushIpc(T* const* __restrict__ ipcbuffs, T* __restrict__ recvbuff, size_t count,
                                             const T* __restrict__ sendbuff, int selfRank, const IpcGpuBarrier barrier) {
  bool barrierAborted = false; // sticky abort state, see IpcGpuBarrier::syncOnSameBlockIdx
  const size_t countPerRank = count / NRANKS;
  constexpr auto countPerThread = sizeof(uint4) / sizeof(T);
  const auto gtIdx = blockDim.x * blockIdx.x + threadIdx.x;
  const size_t idxStart = gtIdx * countPerThread;
  const size_t idxStride = gridDim.x * blockDim.x * countPerThread;
  const T* const src = kInPlace ? recvbuff : sendbuff;
  T* const self = ipcbuffs[selfRank];

  barrier.syncOnSameBlockIdx<false /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);

  for (size_t idx = idxStart; idx < countPerRank; idx += idxStride) {
#pragma unroll NRANKS
    for (int i = 0; i < NRANKS; ++i) {
      const int dst = (selfRank + i) % NRANKS;
      *reinterpret_cast<uint4*>(&ipcbuffs[dst][selfRank * countPerRank + idx]) =
        ddaUserLoadLine<kAligned>(&src[dst * countPerRank + idx]);
    }
  }

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);

  for (size_t idx = idxStart; idx < countPerRank; idx += idxStride) {
    uint4 vals[NRANKS];
#pragma unroll
    for (int r = 0; r < NRANKS; ++r) {
      vals[r] = reinterpret_cast<const uint4*>(&self[r * countPerRank + idx])[0];
    }
    uint4 sum;
    if constexpr (std::is_same<T, bf16>::value) {
      sum = ddaSumBf16LinesFp32<NRANKS>(vals);
    } else {
      sum = vals[0];
#pragma unroll
      for (int r = 1; r < NRANKS; ++r) {
        sum = vecElementAdd<T>(sum, vals[r]);
      }
    }
    ddaUserStoreLine<kAligned>(&recvbuff[selfRank * countPerRank + idx], sum);
#pragma unroll NRANKS
    for (int i = 1; i < NRANKS; ++i) {
      const int dst = (selfRank + i) % NRANKS;
      *reinterpret_cast<uint4*>(&ipcbuffs[dst][count + selfRank * countPerRank + idx]) = sum;
    }
  }

  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>(barrierAborted);

  for (size_t idx = idxStart; idx < countPerRank; idx += idxStride) {
#pragma unroll NRANKS
    for (int i = 1; i < NRANKS; ++i) {
      const int r = (selfRank + i) % NRANKS;
      ddaUserStoreLine<kAligned>(&recvbuff[r * countPerRank + idx],
                                 reinterpret_cast<const uint4*>(&self[count + r * countPerRank + idx])[0]);
    }
  }
}

} // namespace dda::common
