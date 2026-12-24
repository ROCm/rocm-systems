/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Derived from Meta torchcomms comms/common/IpcGpuBarrier.cuh.
 * Bootstrap/IPC adapted to ncclIpcMemHandler (void* bootstrap).
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cuda.h>
#include <array>
#include <memory>

#include "algorithms/dda/device/dda_kernel_params.h"
#include "algorithms/dda/device/device_buffer.h"
#include "algorithms/dda/ipc/ipc_mem_handler.h"

namespace dda::common {

namespace {

template <std::memory_order Sem>
__device__ __forceinline__ uint32_t cas(uint32_t* addr, uint32_t compare, uint32_t val) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> ref(*addr);
  ref.compare_exchange_strong(compare, val, ::cuda::std::memory_order(Sem));
  return compare;
#elif defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
  __atomic_compare_exchange_n(addr, &compare, val, false, static_cast<int>(Sem), __ATOMIC_RELAXED);
  return compare;
#endif
}

template <std::memory_order Sem>
__device__ __forceinline__ bool putFlag(uint32_t* addr, DdaKernelParams params) {
  int spins = 0;
  while (cas<Sem>(addr, 0, 1) != 0) {
    if (params.abortSpinTick(spins)) return false;
  }
  return true;
}

template <std::memory_order Sem>
__device__ __forceinline__ bool waitFlag(uint32_t* addr, DdaKernelParams params) {
  int spins = 0;
  while (cas<Sem>(addr, 1, 0) != 1) {
    if (params.abortSpinTick(spins)) return false;
  }
  return true;
}

constexpr int NRANKS = 8;

} // namespace

// Control words in a small zeroed buffer of the owning rank, never IPC-exported: the staging bank call count and
// arrivals, then from kIpcEpochWordBase one barrier epoch per block.
constexpr int kIpcStagingBankCallWord = 0;
constexpr int kIpcStagingBankArrivedWord = 1;
constexpr int kIpcEpochWordBase = 16;
constexpr int kIpcEpochMaxBlocks = 48;
constexpr size_t kIpcBarrierCtlBytes = 256;
static_assert(kIpcBarrierCtlBytes >= (kIpcEpochWordBase + kIpcEpochMaxBlocks) * sizeof(uint32_t));

__host__ __device__ constexpr int ipcStagingBankOfCall(uint32_t call) {
  return static_cast<int>(call & 1u);
}

// The last block to reach a banked call's first barrier bumps the call counter; every block has read it by then.
__host__ __device__ constexpr bool ipcStagingBankLastArrival(uint32_t arrivedBefore, uint32_t nBlocks) {
  return arrivedBefore + 1 == nBlocks;
}

// One slot per (sender rank, sender block). Only that sender writes it, with its barrier epochs, which only grow.
class DeviceMailbox {
public:
  using FlagType = uint32_t;
  static __host__ std::pair<std::unique_ptr<DeviceBuffer>, DeviceMailbox> mallocAndInit(int nRanks, int nBlocks);

  DeviceMailbox() = default;

  __host__ DeviceMailbox(int nRanks, int nBlocks, void* flagsBuf);

  // kRelease orders the sender's earlier writes before the post. Exchange publishes the epoch with an atomic RMW.
  template <bool kRelease>
  __device__ inline void postEpoch(int senderRank, int senderBlock, uint32_t epoch, bool exchange) const {
    FlagType* const slot = flags_ + getFlagIdx(senderRank, senderBlock);
    constexpr int order = kRelease ? __ATOMIC_RELEASE : __ATOMIC_RELAXED;
    if (exchange) {
      (void)__scoped_atomic_exchange_n(slot, epoch, order, __MEMORY_SCOPE_SYSTEM);
    } else {
      __scoped_atomic_store_n(slot, epoch, order, __MEMORY_SCOPE_SYSTEM);
    }
  }

  // Polls until the sender's epoch reaches `epoch` (wrap-safe), or false on abort. kAcquire orders later reads.
  template <bool kAcquire>
  __device__ inline bool waitEpoch(int senderRank, int senderBlock, uint32_t epoch, DdaKernelParams params) const {
    FlagType* const slot = flags_ + getFlagIdx(senderRank, senderBlock);
    int spins = 0;
    while (static_cast<int32_t>(pollWord(slot) - epoch) < 0) {
      if (params.abortSpinTick(spins)) {
        return false;
      }
    }
    if constexpr (kAcquire) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    return true;
  }

private:
  int nBlocks_;
  FlagType* flags_;

  // Reads a slot with an RMW: polling loads slow the peers' bulk reads of a large message, an RMW poll does not.
  __device__ static inline FlagType pollWord(FlagType* slot) {
    return __scoped_atomic_fetch_add(slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }

  __device__ inline int getFlagIdx(int rank, int block) const {
    return block * NRANKS + rank;
  }
};

class IpcGpuBarrier;

struct IpcGpuBarrierResources {
  bool initialized = false;
  std::unique_ptr<ncclIpcMemHandler> ipcMemHandler;
  std::unique_ptr<DeviceBuffer> selfMailboxBuf;
  std::unique_ptr<DeviceBuffer> barrierCtlBuf;
};

class IpcGpuBarrier {
public:
  using FlagType = DeviceMailbox::FlagType;
  __host__ IpcGpuBarrier() = default;
  __host__ void setExchangeEpoch(bool enabled) { exchangeEpoch_ = enabled; }

  static __host__ std::pair<std::unique_ptr<IpcGpuBarrierResources>, IpcGpuBarrier> mallocAndInit(
    int nRanks, int nBlocks, int selfRank, void* bootstrap, DdaKernelParams params);

  // `aborted` is the caller-held sticky abort state of this block: false at kernel
  // start and passed to every barrier of the kernel. Once any signaling lane gives
  // up a barrier on abort, the block signals no later barrier, so a late peer cannot
  // pair its earlier flag with this block's next one and read data this rank never
  // finished producing. The signaling lanes all sit in wave 0, so it is uniform
  // across them.
  //
  // It is held by the caller, not by this object, on purpose. Kernels take the
  // barrier by value; writing a member of a by-value kernel argument makes the
  // compiler copy the whole object (mailbox table included) to per-lane scratch at
  // every launch, because allMailboxes_ is indexed per lane. Keeping the barrier
  // const lets it be read straight from the kernarg segment.
  //
  // kStagingBankArrive (first barrier of a banked call): lane 0 counts the block in after every wave read the call
  // counter; the last block bumps it.
  //
  // Block b counts its barriers in its epoch word. Every rank launches the same grid and runs the same barriers per
  // block, so barrier n of block b posts epoch n on every rank, and a rank passes once each peer's slot reaches it.
  template <bool hasPreviousMemAccess, bool hasSubsequentMemAccess, bool kStagingBankArrive = false>
  __device__ __forceinline__ void syncOnSameBlockIdx(bool& aborted) const {
    static_assert(hasPreviousMemAccess || hasSubsequentMemAccess);
    static_assert(!kStagingBankArrive || hasPreviousMemAccess, "the arrival must follow every wave's counter read");

    // Release on the post only if this block wrote before; acquire after the wait only if it reads after.
    if constexpr (hasPreviousMemAccess) {
      __syncthreads();
    }
    uint32_t arrivedBefore = ~0u;
    if (threadIdx.x < NRANKS && !aborted) {
      const int peerRank = threadIdx.x;
      FlagType* const epochWord = barrierCtl_ + kIpcEpochWordBase + blockIdx.x;
      const uint32_t epoch = __scoped_atomic_load_n(epochWord, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u;
      allMailboxes_[peerRank].postEpoch<hasPreviousMemAccess>(selfRank_, blockIdx.x, epoch, exchangeEpoch_);
      if constexpr (kStagingBankArrive) {
        if (peerRank == 0) {
          // Relaxed: each used counter read fed a staging store before the barrier, so it returned before this arrival.
          arrivedBefore = __scoped_atomic_fetch_add(barrierCtl_ + kIpcStagingBankArrivedWord, 1u, __ATOMIC_RELAXED,
                                                    __MEMORY_SCOPE_DEVICE);
        }
      }
      const bool arrived =
        allMailboxes_[selfRank_].waitEpoch<hasSubsequentMemAccess>(peerRank, blockIdx.x, epoch, params_);
      aborted = __any(!arrived);
      // Every signaling lane stores the same epoch, so its next barrier reads back its own write.
      __scoped_atomic_store_n(epochWord, epoch, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    if constexpr (kStagingBankArrive) {
      if (threadIdx.x == 0 && ipcStagingBankLastArrival(arrivedBefore, gridDim.x)) {
        // RMWs keep an overlapping call's arrivals. Two banked kernels in flight on a comm break its banks for good.
        FlagType* const ctl = barrierCtl_;
        __scoped_atomic_fetch_sub(ctl + kIpcStagingBankArrivedWord, gridDim.x, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_fetch_add(ctl + kIpcStagingBankCallWord, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      }
    }
    if constexpr (hasSubsequentMemAccess) {
      __syncthreads();
    }
  }

  // Banked: bufs holds staging bank 0's peer pointers, then bank 1's; the call counter picks this call's bank.
  template <bool kBanked, typename T>
  __device__ __forceinline__ T* const* stagingBuffers(T* const* bufs) const {
    if constexpr (kBanked) {
      const uint32_t call = __scoped_atomic_load_n(barrierCtl_ + kIpcStagingBankCallWord, __ATOMIC_RELAXED,
                                                   __MEMORY_SCOPE_DEVICE);
      return bufs + NRANKS * ipcStagingBankOfCall(call);
    } else {
      return bufs;
    }
  }

  // Ends an in-kernel staged call. A banked call skips it: its bank is next written two banked calls later, past
  // barrier 1 of the one between.
  template <bool kBanked>
  __device__ __forceinline__ void syncAfterPeerReads(bool& aborted) const {
    if constexpr (!kBanked) {
      syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>(aborted);
    }
  }

private:
  int nBlocks_{-1};
  int selfRank_{-1};
  std::array<DeviceMailbox, NRANKS> allMailboxes_;
  DdaKernelParams params_{};
  FlagType* barrierCtl_{nullptr};
  bool exchangeEpoch_{false};

  __host__ IpcGpuBarrier(int nRanks, int nBlocks, int selfRank, const std::array<DeviceMailbox, NRANKS>& allMailboxes,
                         DdaKernelParams params, FlagType* barrierCtl);
};

} // namespace dda::common
