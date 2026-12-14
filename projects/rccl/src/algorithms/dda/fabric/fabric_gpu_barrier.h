/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Runtime (nRanks-flexible) GPU barrier for the DDA fabric/VMM path.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cuda.h>
#include <cstdint>
#include <memory>

#include "algorithms/dda/device/dda_kernel_params.h"
#include "algorithms/dda/device/device_buffer.h"
#include "algorithms/dda/fabric/fabric_mem_handler.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"

struct ncclMemManager;

namespace dda::common {

// Upper bound on the number of ranks the fabric DDA path supports (DPX).
// Note: LL scratch scales as 2 * nRanks * 16 MiB; at 144 ranks this is ~4.5 GiB per GPU.
constexpr int kDdaMaxNranks = 144;

class FabricGpuBarrier;

struct FabricGpuBarrierResources {
  std::unique_ptr<ncclFabricMemHandler> fabricMemHandler;
  // This rank's own flag buffer (VMM-backed when available).
  std::unique_ptr<DeviceBuffer> selfFlagBuf;
  // Device-resident array of nRanks flag-buffer pointers (FlagType*[nRanks]).
  std::unique_ptr<DeviceBuffer> peerFlagsDev;
};

class FabricGpuBarrier {
public:
  using FlagType = uint32_t;

  __host__ FabricGpuBarrier() = default;

  // Allocates this rank's flag buffer, exchanges peer flag-buffer pointers via
  // fabric shareable handles and builds a device-resident pointer table.
  static __host__ std::pair<std::unique_ptr<FabricGpuBarrierResources>, FabricGpuBarrier> mallocAndInit(
    int nRanks, int nBlocks, int selfRank, void* bootstrap, struct ncclMemManager* manager, DdaKernelParams params);

  template <bool hasPreviousMemAccess, bool hasSubsequentMemAccess>
  __device__ __forceinline__ void syncOnSameBlockIdx() {
    enum class MemFenceType {
      RELEASE_ACQUIRE,
      RELEASE_ONLY,
      ACQUIRE_ONLY,
    };

    static_assert(hasPreviousMemAccess || hasSubsequentMemAccess);

    constexpr MemFenceType fenceType =
      hasPreviousMemAccess && hasSubsequentMemAccess ?
        MemFenceType::RELEASE_ACQUIRE :
        (!hasPreviousMemAccess ? MemFenceType::ACQUIRE_ONLY : MemFenceType::RELEASE_ONLY);

    if constexpr (hasPreviousMemAccess) {
      __syncthreads();
    }
    // Each thread handles one or more peers in a strided loop so the barrier
    // stays correct when blockDim.x < nRanks_. A small count can launch as few
    // as 64 threads while a clique may have up to kDdaMaxNranks ranks; with a
    // single thread per peer, peers with rank >= blockDim.x would never be
    // signaled or waited on, hanging the barrier. Every rank walks peers in the
    // same increasing order, so the interleaved signal/wait cannot deadlock.
    FlagType* selfBuf = peerFlags_[selfRank_];
    bool gaveUp = false;
    for (int peerRank = threadIdx.x; !aborted_ && peerRank < nRanks_; peerRank += blockDim.x) {
      FlagType* peerBuf = peerFlags_[peerRank];
      bool signaled = false;

      // Signal the peer that this rank reached the barrier for this block.
      if constexpr (fenceType == MemFenceType::ACQUIRE_ONLY) {
        signaled = putFlag<std::memory_order_relaxed>(peerBuf + getFlagIdx(selfRank_, blockIdx.x), params_);
      } else {
        signaled = putFlag<std::memory_order_release>(peerBuf + getFlagIdx(selfRank_, blockIdx.x), params_);
      }
      if (!signaled) {
        gaveUp = true;
        break;
      }

      // Wait for the peer's signal in this rank's own buffer.
      bool arrived = false;
      if constexpr (fenceType == MemFenceType::RELEASE_ONLY) {
        arrived = waitFlag<std::memory_order_relaxed>(selfBuf + getFlagIdx(peerRank, blockIdx.x), params_);
      } else {
        arrived = waitFlag<std::memory_order_acquire>(selfBuf + getFlagIdx(peerRank, blockIdx.x), params_);
      }
      if (!arrived) {
        gaveUp = true;
        break;
      }
    }
    // With nRanks_ <= warpSize every signaling lane is in wave 0, so a wave vote
    // suffices; larger cliques span waves and need the block-wide vote.
    const bool singleWave = nRanks_ <= warpSize;
    if (singleWave) {
      aborted_ = __any(aborted_ || gaveUp);
    }
    if constexpr (hasSubsequentMemAccess) {
      if (singleWave) {
        __syncthreads();
      } else {
        aborted_ = __syncthreads_or(aborted_ || gaveUp);
      }
    }
  }

  // Waits until every store this wave has issued has completed, so a system-scope store has reached its destination.
  // No block sync: a warp group that posts on its own pairs this with a sync of its own waves.
  static __device__ __forceinline__ void drainWaveWrites() {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    asm volatile("s_wait_loadcnt 0x0\n\ts_wait_storecnt 0x0" ::: "memory");
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
#else
    __threadfence_system();
#endif
  }

  // drainWaveWrites, then syncs the block so every wave's stores are done.
  __device__ __forceinline__ void orderDestWrites() {
    drainWaveWrites();
    __builtin_amdgcn_s_barrier();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
  }

  // Two-rank form of syncOnSameBlockIdx<true, true>: posts this rank's flag into dstRank's slot for block dstBlock
  // and waits for srcRank's flag in this rank's slot for this block. A flag slot holds one token, consumed by its
  // wait, so every post must be matched by exactly one wait within the same kernel.
  __device__ __forceinline__ void signalWaitPeer(int dstRank, int srcRank, int dstBlock) {
    // Every wave drains its own stores, then the block syncs so thread 0 only posts once all of them are done.
    orderDestWrites();
    if (threadIdx.x == 0) {
      putFlag<std::memory_order_release>(peerFlags_[dstRank] + getFlagIdx(selfRank_, dstBlock), params_);
      waitFlag<std::memory_order_acquire>(peerFlags_[selfRank_] + getFlagIdx(srcRank, blockIdx.x), params_);
    }
    __syncthreads();
  }

  // The two halves of signalWaitPeer, for pipelined callers that post several pieces. A flag slot holds one token and
  // a post waits until the previous token has been consumed, so every post must be matched by exactly one wait on
  // the receiving rank within the same kernel.
  __device__ __forceinline__ void postPeer(int dstRank, int dstBlock) {
    orderDestWrites();
    if (threadIdx.x == 0) {
      putFlag<std::memory_order_release>(peerFlags_[dstRank] + getFlagIdx(selfRank_, dstBlock), params_);
    }
  }
  // srcBlock: the block of rank srcRank whose token is consumed (a drain block waits for the push block it serves).
  __device__ __forceinline__ void waitPeer(int srcRank, int srcBlock) {
    if (threadIdx.x == 0) {
      waitFlag<std::memory_order_acquire>(peerFlags_[selfRank_] + getFlagIdx(srcRank, srcBlock), params_);
    }
    __syncthreads();
  }
  __device__ __forceinline__ void waitPeer(int srcRank) { waitPeer(srcRank, static_cast<int>(blockIdx.x)); }

  // Epoch flags of the peer-major push alltoall (own region; the toggle flags are untouched): a post stores a growing
  // value and never waits, a wait polls for at least a value, so every wave can poll one slot. A block's launch uses
  // epoch .. epoch + pieces + 1 (entry posts epoch, piece p posts epoch + 2 + p); epoch is the block's cell, advanced by
  // epochEnd, so it survives CUDA graph replays. Scratch accesses are system-scope: no fence besides orderDestWrites().
  __device__ __forceinline__ FlagType epochBegin() const { return epochCell()[blockIdx.x] + 1; }

  __device__ __forceinline__ uint32_t* abortFlag() const { return const_cast<uint32_t*>(params_.flag); }

  // Must be called by every thread of the block after its last use of the epoch flags. Every launch advances all the
  // cells (cell e is written by block e % gridDim.x), so the cells stay equal across block indices, which a drain block
  // needs: it waits on flags posted by other block indices.
  __device__ __forceinline__ void epochEnd(FlagType epoch, unsigned pieces) {
    __syncthreads();
    const FlagType next = epoch + pieces + 1;
    for (int e = static_cast<int>(blockIdx.x + threadIdx.x * gridDim.x); e < nBlocks_;
         e += static_cast<int>(blockDim.x * gridDim.x)) {
      epochCell()[e] = next;
    }
  }

  // Entry handshake: posts epoch to rank `to` and waits for rank `from` to post at least epoch.
  __device__ __forceinline__ void epochSignalWait(int to, int from, FlagType epoch) {
    orderDestWrites();
    if (threadIdx.x == 0) {
      __scoped_atomic_store_n(peerFlags_[to] + getEpochFlagIdx(selfRank_, blockIdx.x), epoch, __ATOMIC_RELEASE,
                              __MEMORY_SCOPE_SYSTEM);
      const FlagType* flag = epochFlagFrom(from);
      int spins = 0;
      while (static_cast<int32_t>(__scoped_atomic_load_n(flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - epoch) < 0) {
        if (params_.abortSpinTick(spins)) break;
      }
    }
    __syncthreads();
  }

  // The post half of epochSignalWaitPeers: posts epoch to every peerOf(i), i < nPeers, and does not wait. A caller
  // waits for a peer's epoch before it first writes to that peer.
  template <typename PeerOf>
  __device__ __forceinline__ void epochSignalPeers(int nPeers, PeerOf peerOf, FlagType epoch) {
    for (int i = threadIdx.x; i < nPeers; i += blockDim.x) {
      __scoped_atomic_store_n(peerFlags_[peerOf(i)] + getEpochFlagIdx(selfRank_, blockIdx.x), epoch, __ATOMIC_RELEASE,
                              __MEMORY_SCOPE_SYSTEM);
    }
  }

  // Entry handshake with nPeers ranks, peerOf(i) for i < nPeers, each of which handshakes with this rank too: posts
  // epoch to all of them, then waits for all. Every post precedes every wait, so it cannot deadlock.
  template <typename PeerOf>
  __device__ __forceinline__ void epochSignalWaitPeers(int nPeers, PeerOf peerOf, FlagType epoch) {
    for (int i = threadIdx.x; i < nPeers; i += blockDim.x) {
      __scoped_atomic_store_n(peerFlags_[peerOf(i)] + getEpochFlagIdx(selfRank_, blockIdx.x), epoch, __ATOMIC_RELEASE,
                              __MEMORY_SCOPE_SYSTEM);
    }
    for (int i = threadIdx.x; i < nPeers; i += blockDim.x) {
      const FlagType* flag = epochFlagFrom(peerOf(i));
      int spins = 0;
      while (static_cast<int32_t>(__scoped_atomic_load_n(flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - epoch) < 0) {
        if (params_.abortSpinTick(spins)) break;
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __syncthreads();
  }

  // Posts value to rank `to` once every store of the block has completed.
  __device__ __forceinline__ void epochPost(int to, FlagType value) {
    orderDestWrites();
    if (threadIdx.x == 0) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      __scoped_atomic_store_n(peerFlags_[to] + getEpochFlagIdx(selfRank_, blockIdx.x), value, __ATOMIC_RELAXED,
                              __MEMORY_SCOPE_SYSTEM);
    }
  }
  // Piece `piece` of a launch is posted as epoch + 2 + piece. Every thread calls epochWaitPiece and polls the slot
  // itself (`ready` is epochFlagFrom(source)), so a wave continues as soon as the piece is there, with no block-wide sync.
  __device__ __forceinline__ void epochPostPiece(int to, FlagType epoch, unsigned piece) {
    epochPost(to, epoch + 2 + piece);
  }
  // epochPostPiece without the store drain, for a block posting one piece to several ranks: call orderDestWrites()
  // once, then this for each rank.
  __device__ __forceinline__ void epochPostPieceDrained(int to, FlagType epoch, unsigned piece) {
    if (threadIdx.x == 0) epochStorePiece(to, epoch, piece);
  }
  // The store of epochPostPieceDrained from whichever single thread calls it, for a warp group that drains its own
  // stores (drainWaveWrites plus a sync of its waves) and posts from its leader.
  __device__ __forceinline__ void epochStorePiece(int to, FlagType epoch, unsigned piece) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    epochStorePieceRelaxed(to, epoch, piece);
  }
  // epochStorePiece without the fence, for a thread posting one piece to several ranks: one system-scope release
  // fence, then this for each rank.
  __device__ __forceinline__ void epochStorePieceRelaxed(int to, FlagType epoch, unsigned piece) {
    __scoped_atomic_store_n(peerFlags_[to] + getEpochFlagIdx(selfRank_, blockIdx.x), epoch + 2 + piece,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
  // epochWaitPiece for one wave: lane 0 polls and the wave goes on alone. Every lane must call it; the wavefront
  // fences publish lane 0's acquire to the other lanes.
  __device__ __forceinline__ void epochWaitPieceWave(const FlagType* ready, FlagType epoch, unsigned piece) const {
    if (threadIdx.x % warpSize == 0) {
      const FlagType want = epoch + 2 + piece;
      int spins = 0;
      while (static_cast<int32_t>(__scoped_atomic_load_n(ready, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - want) < 0) {
        if (params_.abortSpinTick(spins)) break;
      }
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  }

  __device__ __forceinline__ void epochWaitPiece(const FlagType* ready, FlagType epoch, unsigned piece) {
    if (threadIdx.x == 0) {
      const FlagType want = epoch + 2 + piece;
      int spins = 0;
      while (static_cast<int32_t>(__scoped_atomic_load_n(ready, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - want) < 0) {
        if (params_.abortSpinTick(spins)) break;
      }
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    __syncthreads();
  }

  // Release flags, for kernels that reuse a scratch region within a launch: a reader posts epoch + round when its
  // block is done reading round `round`, and a writer waits for that before overwriting the region. They have their
  // own slots, apart from the piece posts, and stay below the next launch's epoch while rounds < pieces + 2.
  template <typename PeerOf>
  __device__ __forceinline__ void epochPostReleased(int nPeers, PeerOf peerOf, FlagType epoch, unsigned round) {
    orderDestWrites();
    for (int i = threadIdx.x; i < nPeers; i += blockDim.x) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      __scoped_atomic_store_n(peerFlags_[peerOf(i)] + getReleaseFlagIdx(selfRank_, blockIdx.x), epoch + round,
                              __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }
  // Waits until every peerOf(i), i < nPeers, has posted at least epoch + round to this block.
  template <typename PeerOf>
  __device__ __forceinline__ void epochWaitReleased(int nPeers, PeerOf peerOf, FlagType epoch, unsigned round) {
    const FlagType want = epoch + round;
    for (int i = threadIdx.x; i < nPeers; i += blockDim.x) {
      const FlagType* flag = peerFlags_[selfRank_] + getReleaseFlagIdx(peerOf(i), blockIdx.x);
      int spins = 0;
      while (static_cast<int32_t>(__scoped_atomic_load_n(flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - want) < 0) {
        if (params_.abortSpinTick(spins)) break;
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __syncthreads();
  }

  // The slot rank `from` posts to from this block index, in this rank's buffer. Every wave polls it.
  __device__ __forceinline__ const FlagType* epochFlagFrom(int from) const {
    return epochFlagFrom(from, static_cast<int>(blockIdx.x));
  }
  // The slot rank `from` posts to from its block `fromBlock`.
  __device__ __forceinline__ const FlagType* epochFlagFrom(int from, int fromBlock) const {
    return peerFlags_[selfRank_] + getEpochFlagIdx(from, fromBlock);
  }

  // ---- The flag calls of the peer-major pushes ----------------------------------------------------------------------
  // Two schemes behind the same three calls, chosen on the host with setEpochFlags (RCCL_DDA_A2A_PUSH_PEER_EPOCH):
  //   epoch (default): monotonic epoch flags, a post never waits (epochSignalWait / epochPostPiece / epochWaitPiece);
  //   CAS: one-token flags, a post waits until the previous token was consumed (signalWaitPeer / postPeer / waitPeer).
  // All ranks must use the same scheme. The kernels still bracket the launch with epochBegin / epochEnd; in the CAS
  // scheme those only touch the epoch cell and are harmless.
  __host__ void setEpochFlags(bool on) { useEpoch_ = on; }
  __host__ bool epochFlags() const { return useEpoch_; }

  // Entry handshake of block b: posts to rank `to` and waits for rank `from`.
  __device__ __forceinline__ void signalWait(int to, int from, FlagType epoch) {
    if (useEpoch_) {
      epochSignalWait(to, from, epoch);
    } else {
      signalWaitPeer(to, from, static_cast<int>(blockIdx.x));
    }
  }
  // Posts piece `piece` to rank `to` once every store of the block has completed.
  __device__ __forceinline__ void postPeer(int to, FlagType epoch, unsigned piece) {
    if (useEpoch_) {
      epochPostPiece(to, epoch, piece);
    } else {
      postPeer(to, static_cast<int>(blockIdx.x));
    }
  }
  // Waits until rank `from` has posted piece `piece` to this block.
  __device__ __forceinline__ void waitPeer(int from, FlagType epoch, unsigned piece) {
    waitPeer(from, epoch, piece, static_cast<int>(blockIdx.x));
  }
  // fromBlock: the block of rank from that posted (a drain block passes the push block it serves).
  __device__ __forceinline__ void waitPeer(int from, FlagType epoch, unsigned piece, int fromBlock) {
    if (useEpoch_) {
      epochWaitPiece(epochFlagFrom(from, fromBlock), epoch, piece);
    } else {
      waitPeer(from, fromBlock);
    }
  }
private:
  int nBlocks_{-1};
  int selfRank_{-1};
  int nRanks_{-1};
  FlagType** peerFlags_{nullptr};
  DdaKernelParams params_{};
  // Sticky for the rest of the kernel and uniform across the signaling lanes; see IpcGpuBarrier::aborted_.
  bool aborted_{false};
  bool useEpoch_{true};

  __host__ FabricGpuBarrier(int nBlocks, int selfRank, int nRanks, FlagType** peerFlags, DdaKernelParams params)
    : nBlocks_(nBlocks), selfRank_(selfRank), nRanks_(nRanks), peerFlags_(peerFlags), params_(params) {}

  __device__ inline int getFlagIdx(int rank, int block) {
    return block * nRanks_ + rank;
  }

  // Buffer layout: [0, n * b) toggle flags, [n * b, 2 * n * b) epoch flags, then b epoch cells, then n * b release
  // flags (n ranks, b blocks).
  __device__ inline int getEpochFlagIdx(int rank, int block) const {
    return nBlocks_ * nRanks_ + block * nRanks_ + rank;
  }
  __device__ inline FlagType* epochCell() const {
    return peerFlags_[selfRank_] + 2 * nBlocks_ * nRanks_;
  }
  __device__ inline int getReleaseFlagIdx(int rank, int block) const {
    return 2 * nBlocks_ * nRanks_ + nBlocks_ + block * nRanks_ + rank;
  }
};

} // namespace dda::common
