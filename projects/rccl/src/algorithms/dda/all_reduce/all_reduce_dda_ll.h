/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL-protocol all-reduce device kernel for the DDA path. Each 16-byte line
 * holds 8 bytes of payload and two 4-byte flags; the flags carry cross-rank
 * sync, so no GPU barrier is needed. Staging uses the LL region
 * (nccl_dda_detail::ddaLLRegion): the scratch on fabric; on IPC the top
 * kDdaIpcLLRegionBytes of the scratch, peer-table entries [kDdaNranks, 2*kDdaNranks).
 *
 * This is the all-reduce analogue of all_gather_dda_fabric_ll.h. The kernel is
 * codepath-agnostic (it only needs the peer LL region table), so the same kernel
 * backs the fabric and the IPC launches in dda_all_reduce_fabric_ll.cu.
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

namespace dda::common {

// Grid-stride passes of the send buffer the LL one-shot prefetches per thread before its epoch barrier.
constexpr int kDdaLLArPrefetchPasses = 4;

// Packets one per-rank slot holds, derived from the scratch bank the host picked
// rather than a fixed constant, so the tier's reach follows the allocation. A
// packet is 16B and the slot is floored to a whole 16 of them, so the slot base
// stays aligned for any nRanks.
//
// Both the kernel and the eligibility check call this, so the size the host
// admits is exactly the geometry the kernel addresses.
constexpr size_t ddaLLArSlotPkts(size_t bankSize, int nRanks) {
  return ddaLLSlotPkts(bankSize, sizeof(LLPacket16) * (size_t)nRanks, 16);
}

// AllReduce one-shot only: folds packet pk of ranks 0..nRanks-1 in rank order, self from (s0, s1); false if aborted.
template <typename T, int kB>
__device__ __forceinline__ bool ddaLLFoldRanksInOrder(const LLPacket16* myBase, size_t slot, size_t pk, int nRanks,
                                                      int selfRank, uint32_t s0, uint32_t s1, uint32_t flag,
                                                      DdaKernelParams params, uint32_t& acc0, uint32_t& acc1) {
  for (int base = 0; base < nRanks; base += kB) {
    const uint32_t* line[kB];
    uint32_t d0[kB], d1[kB];
    uint32_t mask = 0;
#pragma unroll
    for (int i = 0; i < kB; ++i) {
      const int peer = base + i;
      const bool polled = peer < nRanks && peer != selfRank;
      line[i] = polled ? reinterpret_cast<const uint32_t*>(myBase + (size_t)peer * slot + pk) : nullptr;
      mask |= polled ? 1u << i : 0u;
    }
    if (!ddaLLWaitLineFlagsBatched(line, mask, flag, params, d0, d1)) {
      return false;
    }
#pragma unroll
    for (int i = 0; i < kB; ++i) {
      const int peer = base + i;
      if (peer < nRanks) {
        const uint32_t e0 = peer == selfRank ? s0 : d0[i];
        const uint32_t e1 = peer == selfRank ? s1 : d1[i];
        if (peer == 0) {
          acc0 = e0;
          acc1 = e1;
        } else {
          ddaLLAddPayload<T>(acc0, acc1, e0, e1);
        }
      }
    }
  }
  return true;
}

// LL flat all-reduce kernel. 1D grid over packets (8B payload each).
//
// Phase 1 (publish): rank selfRank writes its full sendbuff into every peer's
// scratch at slot selfRank, as LL lines carrying the epoch flag.
// Phase 2 (reduce): rank selfRank polls its own scratch slot for each other
// rank (waiting on the flag), and sums those with its own sendbuff into
// recvbuff. The flag polling provides the cross-rank ordering, so no GPU
// barrier is used.
//
// Scratch is double-buffered: bank = epoch & 1, selected via bankOffsetPkts.
// Self does not round-trip through scratch; its contribution is read directly
// from sendbuff in the reduce.
//
// kInPlace: sendbuff == recvbuff. The kernel then reads its input through recvbuff and never dereferences sendbuff, so
// every access to the user buffer is based on recvbuff and __restrict__ on both pointers holds.
template <typename T, int NRANKS_CT, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceFlatLL(T* const* __restrict__ peerScratch,    // ddaLLRegion: nRanks LL region bases
                                     T* __restrict__ recvbuff,              // local user output
                                     const T* __restrict__ sendbuff,        // local user input
                                     size_t count,                          // full-message element count
                                     int selfRank, int nRanksRt,
                                     uint32_t* __restrict__ epochDev,       // per-block LL epoch cells (all LL tiers)
                                     int epochLen,                          // number of cells in epochDev
                                     size_t bankSize,                       // LL bank size (ddaLLRegion)
                                     DdaKernelParams params) {

  const int nRanks = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const size_t bytes = count * sizeof(T);
  const size_t nPk = bytes >> 3;           // 8 payload bytes per packet
  const size_t slot = ddaLLArSlotPkts(bankSize, nRanks);

  const T* const src = kInPlace ? recvbuff : sendbuff;
  // The grid strides over the whole message, so a thread's first passes are what it publishes right after the barrier.
  ddaLLPrefetchSend(src, (size_t)blockIdx.x * blockDim.x + threadIdx.x, (size_t)gridDim.x * blockDim.x,
                    kDdaLLArPrefetchPasses, nPk);
  const uint32_t flag = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const size_t bankOffsetPkts = (size_t)(flag & 1u) * (bankSize / sizeof(LLPacket16));

  const size_t gtid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;

  const uint32_t* in = reinterpret_cast<const uint32_t*>(src);
  uint32_t* out = reinterpret_cast<uint32_t*>(recvbuff);

  // Phase 1: publish my payload into every peer's slot[selfRank].
  for (size_t pk = gtid; pk < nPk; pk += stride) {
    const uint32_t d0 = in[2 * pk];
    const uint32_t d1 = in[2 * pk + 1];

#pragma unroll
    for (int r = 1; r < nRanks; ++r) {
      const int peer = (selfRank + r) % nRanks;
      LLPacket16* dst = reinterpret_cast<LLPacket16*>(peerScratch[peer]) + bankOffsetPkts + (size_t)selfRank * slot;
      ddaLLStoreLineB128(reinterpret_cast<uint32_t*>(&dst[pk]), d0, flag, d1, flag);
    }
  }

  // Phase 2: poll my slots for the other ranks and fold every rank's payload in
  // rank order, so each rank rounds the same partial sums and all get the same
  // result. My own payload comes straight from sendbuff.
  // An abort leaves the loop rather than returning, so every thread reaches the epoch bump.
  const LLPacket16* myBase = reinterpret_cast<const LLPacket16*>(peerScratch[selfRank]) + bankOffsetPkts;
  constexpr int kB = ddaLLRecvBatch(NRANKS_CT);
  for (size_t pk = gtid; pk < nPk; pk += stride) {
    uint32_t acc0 = 0, acc1 = 0;
    if (!ddaLLFoldRanksInOrder<T, kB>(myBase, slot, pk, nRanks, selfRank, in[2 * pk], in[2 * pk + 1], flag, params,
                                      acc0, acc1)) {
      break;
    }
    out[2 * pk] = acc0;
    out[2 * pk + 1] = acc1;
  }

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag);
}

} // namespace dda::common
