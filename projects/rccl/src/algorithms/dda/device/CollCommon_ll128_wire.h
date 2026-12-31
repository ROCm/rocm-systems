/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Wire context for the LL128-protocol DDA kernels: the wave identity, the
 * launch's epoch flag and scratch bank, slot addressing, the slice walk and the
 * epoch commit. The collective kernels keep only their schedule.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_ll128.h"

namespace dda::common {

// How a kernel derives its warp index.
enum DdaLL128WarpIx : int {
  kDdaLL128WarpPerLane = 0,   // tid / warp, per lane
  kDdaLL128WarpUniformArch,   // wave-uniform on gfx1250 (compile-time), per lane elsewhere
  kDdaLL128WarpUniformWave,   // wave-uniform where a warp is one wave (wavefront size check)
};

template <int WARPIX, int kWarp>
__device__ __forceinline__ int ddaLL128WarpIndex() {
  const int warp = (int)threadIdx.x / kWarp;
  if constexpr (WARPIX == kDdaLL128WarpUniformArch) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    return __builtin_amdgcn_readfirstlane(warp);
#else
    return warp;
#endif
  } else if constexpr (WARPIX == kDdaLL128WarpUniformWave) {
    return __builtin_amdgcn_wavefrontsize() == kWarp ? __builtin_amdgcn_readfirstlane(warp) : warp;
  } else {
    return warp;
  }
}

// Payload bytes in slice s of a `bytes`-long payload: a whole slice, or the partial last one.
template <int kLineElems = kDdaLL128LineElems, int kWarp = kDdaLL128Warp>
__device__ __forceinline__ int ddaLL128SliceBytes(size_t bytes, size_t s) {
  constexpr int kSliceBytes = kDdaLL128DataBytesPerSliceL<kLineElems, kWarp>;
  const size_t rem = bytes - s * (size_t)kSliceBytes;
  return rem < (size_t)kSliceBytes ? (int)rem : kSliceBytes;
}

// Rank of peer index i after `rank`, wrapping at nRanks: i = 0 is the next rank. 0 <= rank, i < nRanks.
// rank + 1 + i is below 2 * nRanks, so one subtract wraps it: no divide in the runtime-rank kernels.
__host__ __device__ __forceinline__ constexpr int ddaLL128PeerRank(int rank, int i, int nRanks) {
  const int r = rank + 1 + i;
  return r >= nRanks ? r - nRanks : r;
}
static_assert(ddaLL128PeerRank(0, 0, 4) == 1 && ddaLL128PeerRank(3, 0, 4) == 0 && ddaLL128PeerRank(2, 3, 4) == 2,
              "ddaLL128PeerRank must match (rank + 1 + i) % nRanks");

// One (slice, peer) unit of a walk that spreads every slice's nRanks - 1 sends or receives over the warps.
struct DdaLL128PeerItem {
  size_t slice;
  int peer;
};

// One thread's view of an LL128 launch.
template <int kLineElems = kDdaLL128LineElems, int kWarp = kDdaLL128Warp>
struct DdaLL128Ctx {
  static constexpr int kSliceBytes = kDdaLL128DataBytesPerSliceL<kLineElems, kWarp>;
  static constexpr size_t kSliceWords = (size_t)kDdaLL128WireWordsPerSliceW<kWarp>;

  int lane;      // lane within the warp
  int warp;      // warp within the block
  int nwarps;    // warps per block
  bool flagLane; // this lane carries a line's flag word

  int self;   // this rank
  int nRanks; // ranks in the communicator

  int block;  // flat block index
  int blocks; // blocks in the grid

  uint32_t flag32;    // this block's epoch; its low bit picks the bank
  uint64_t flag;      // flag32 in both halves of a wire word
  size_t slotWords;   // per-sender slot stride
  uint64_t bankWords; // offset of the active bank

  uint32_t* epochDev;
  int epochLen;

  // Slot that `sender` writes in `owner`'s scratch, `base` words into it.
  template <typename T>
  __device__ __forceinline__ uint64_t* slot(T* const* peerScratch, int owner, int sender, uint64_t base) const {
    return reinterpret_cast<uint64_t*>(peerScratch[owner]) + base + (uint64_t)sender * (uint64_t)slotWords;
  }
  // Same, in the active bank's first staging area.
  template <typename T>
  __device__ __forceinline__ uint64_t* slot(T* const* peerScratch, int owner, int sender) const {
    return slot(peerScratch, owner, sender, bankWords);
  }

  // My slot in `peer`'s scratch, which I write, and `peer`'s slot in mine, which I read.
  template <typename T>
  __device__ __forceinline__ uint64_t* sendSlot(T* const* peerScratch, int peer) const {
    return slot(peerScratch, peer, self);
  }
  template <typename T>
  __device__ __forceinline__ uint64_t* sendSlot(T* const* peerScratch, int peer, uint64_t base) const {
    return slot(peerScratch, peer, self, base);
  }
  template <typename T>
  __device__ __forceinline__ uint64_t* recvSlot(T* const* peerScratch, int peer) const {
    return slot(peerScratch, self, peer);
  }
  template <typename T>
  __device__ __forceinline__ uint64_t* recvSlot(T* const* peerScratch, int peer, uint64_t base) const {
    return slot(peerScratch, self, peer, base);
  }

  // Rank of my peer index i: i = 0 is the rank after me. 0 <= i < nRanks - 1.
  __device__ __forceinline__ int peer(int i) const {
    return ddaLL128PeerRank(self, i, nRanks);
  }
  // Item i of the (slice, peer) walk: slice i / (nRanks - 1), peer index i % (nRanks - 1).
  __device__ __forceinline__ DdaLL128PeerItem peerItem(size_t i) const {
    const size_t s = i / (size_t)(nRanks - 1);
    return {s, peer((int)(i - s * (size_t)(nRanks - 1)))};
  }

  // Slice walk of a warp in grid row `row` of `rows`: first slice and stride.
  __device__ __forceinline__ size_t sliceFirst(unsigned row) const {
    return (size_t)row * (size_t)nwarps + (size_t)warp;
  }
  __device__ __forceinline__ size_t sliceStride(unsigned rows) const {
    return (size_t)rows * (size_t)nwarps;
  }

  // This lane's first wire word of slice s in `slot`.
  template <typename P>
  __device__ __forceinline__ P* line(P* slot, size_t s) const {
    return slot + s * kSliceWords + 2 * lane;
  }

  // Publishes regs as this lane's words of slice s in `slot`, with the cooperative stores.
  __device__ __forceinline__ void push(uint64_t* slot, size_t s,
                                       const uint64_t (&regs)[kDdaLL128WordsPerThread]) const {
    ddaLL128StoreWire<kWarp>(line(slot, s), regs, flag, flagLane);
  }
  // The same through the WIRE writer (DdaLL128Wire): stageFill once per payload, stagePush once per destination
  // slot, and ddaLL128StageDrain<WIRE>() before the commit. With the cooperative writer stagePush is push.
  template <int WIRE>
  __device__ __forceinline__ void stageFill(DdaLL128Stage& st,
                                            const uint64_t (&regs)[kDdaLL128WordsPerThread]) const {
    ddaLL128StageFill<WIRE>(st, regs, flag, flagLane, lane);
  }
  template <int WIRE>
  __device__ __forceinline__ void stagePush(DdaLL128Stage& st, uint64_t* slot, size_t s,
                                            const uint64_t (&regs)[kDdaLL128WordsPerThread]) const {
    ddaLL128StagePush<WIRE>(st, slot + s * kSliceWords, regs, flag, flagLane, lane);
  }

  // Polls this lane's words of slice s in `slot` into vr. Returns false on abort.
  // poll: the build's default. pollReread: flags checked as they load, payload re-read without cooperative loads.
  // pollBatched: every load before any flag check, no re-read; needs cooperative loads.
  __device__ __forceinline__ bool poll(const uint64_t* slot, size_t s, uint64_t (&vr)[kDdaLL128WordsPerThread],
                                       DdaKernelParams params) const {
    return ddaLL128PollWireArch<kLineElems, kWarp>(line(slot, s), vr, flag, lane, params);
  }
  __device__ __forceinline__ bool pollReread(const uint64_t* slot, size_t s, uint64_t (&vr)[kDdaLL128WordsPerThread],
                                             DdaKernelParams params) const {
    return ddaLL128PollWire<kLineElems, kWarp>(line(slot, s), vr, flag, lane, params);
  }
  __device__ __forceinline__ bool pollBatched(const uint64_t* slot, size_t s, uint64_t (&vr)[kDdaLL128WordsPerThread],
                                              DdaKernelParams params) const {
    return ddaLL128PollWireBatched<kLineElems, kWarp>(line(slot, s), vr, flag, lane, params);
  }
  // Polls kBatch peers' copies of one slice together; slices[k] is the slice's first wire word in peer k's slot.
  template <int kBatch>
  __device__ __forceinline__ bool pollPeers(const uint64_t* const (&slices)[kBatch], const bool (&valid)[kBatch],
                                            uint64_t (&vr)[kBatch][kDdaLL128WordsPerThread],
                                            DdaKernelParams params) const {
    return ddaLL128PollWirePeers(slices, valid, 2 * lane, flag, flagLane, params, vr);
  }

  // Publishes the epoch to every cell this block owns.
  __device__ __forceinline__ void commit() const {
    ddaSetLLEpoch(epochDev, epochLen, block, blocks, flag32);
  }
};

// Reads this block's epoch and derives the flag, the bank and the slot stride. nStagingAreas as ddaLL128SlotWords.
template <int WARPIX = kDdaLL128WarpPerLane, int kLineElems = kDdaLL128LineElems, int kWarp = kDdaLL128Warp>
__device__ __forceinline__ DdaLL128Ctx<kLineElems, kWarp> ddaLL128CtxInit(uint32_t* epochDev, int epochLen,
                                                                             size_t bankSize, int selfRank,
                                                                             int nRanks, int nStagingAreas,
                                                                             int block, int blocks) {
  DdaLL128Ctx<kLineElems, kWarp> w;
  w.lane = (int)threadIdx.x % kWarp;
  w.warp = ddaLL128WarpIndex<WARPIX, kWarp>();
  w.nwarps = (int)blockDim.x / kWarp;
  w.flagLane = ddaLL128IsFlagLane<kLineElems>(w.lane);
  w.self = selfRank;
  w.nRanks = nRanks;
  w.block = block;
  w.blocks = blocks;
  w.flag32 = ddaGetLLEpochInc(epochDev, block, 1);
  w.flag = ((uint64_t)w.flag32 << 32) | (uint64_t)w.flag32;
  w.slotWords = ddaLL128SlotWords(bankSize, nRanks, nStagingAreas);
  // Bank 1 sits at bankSize rather than right after the slots, so every DDA LL
  // tier sharing this scratch and epoch counter banks at the same byte offsets.
  w.bankWords = (uint64_t)(w.flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
  w.epochDev = epochDev;
  w.epochLen = epochLen;
  return w;
}

} // namespace dda::common
