/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL-protocol reduce-scatter device kernel for the DDA path, shared by the fabric (gfx1250) and the single-node IPC
 * (gfx942, gfx950) launchers. Each 16-byte line holds 8 bytes of payload and two 4-byte flags; the
 * flags carry cross-rank sync, so no GPU barrier is needed. Staging uses the LL
 * region (nccl_dda_detail::ddaLLRegion): the scratch on fabric; on IPC the top
 * kDdaIpcLLRegionBytes of the scratch, peer-table entries [kDdaNranks, 2*kDdaNranks).
 *
 * Reduce-scatter combines the personalized scatter of all-to-all with the fold
 * of all-reduce: rank selfRank owns output shard selfRank, so recvbuff[i] =
 * sum over ranks r of sendbuff_r[selfRank*recvcount + i]. Phase 1 scatters this
 * rank's per-peer chunk (sendbuff[peer]) into peer's slot; phase 2 folds every
 * incoming chunk (plus this rank's own self-chunk) into recvbuff. Only the
 * per-peer publish source and the reduce seed differ from all_reduce_dda_ll.h.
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

// Per-shard payload cap, enforced by eligibility. All ranks derive one slot
// stride (ddaLLRsSlotPkts). One bank is nRanks slots with the
// 8B payload expanded to 16B: 8 MiB at 1 MiB/rank and 4 ranks.
constexpr size_t kDdaLLRsMaxBytes = 1ULL*1024*1024;         // 1 MiB per-rank (= 4 MiB total at 4 ranks)
constexpr size_t kDdaLLRsSlotStridePkts = kDdaLLRsMaxBytes / 8;   // 131072

// Bytes in one bank: nRanks slots at the fixed stride.
constexpr size_t ddaLLRsBankBytes(int nRanks) {
  return (size_t)nRanks * kDdaLLRsSlotStridePkts * sizeof(LLPacket16);
}

// Per-rank slot stride: the fixed one, or the bank's per-rank share when smaller (the 4 MiB IPC LL bank).
constexpr size_t ddaLLRsSlotPkts(size_t bankSize, int nRanks) {
  const size_t bankSlot = ddaLLPeerSlotPkts(bankSize, nRanks);
  return bankSlot < kDdaLLRsSlotStridePkts ? bankSlot : kDdaLLRsSlotStridePkts;
}

// Packet offset of this epoch's bank. Odd epochs start at bankSize, where the
// other LL tiers sharing this scratch put bank 1.
constexpr size_t ddaLLRsBankOffsetPkts(uint32_t flag, size_t bankSize) {
  return (size_t)(flag & 1u) * (bankSize / sizeof(LLPacket16));
}

// Phase-2 reads in flight at once. Each peer keeps two data words and two
// flags, so 4 stays in registers; 8 matches the send batch but costs twice
// the temporary values.
constexpr int kDdaLLRsRecvBatch = 4;

// LL reduce-scatter kernel. 1D grid over packets (8B payload each) of the
// per-rank shard (recvcount elements).
//
// Phase 1 (scatter): rank selfRank writes its chunk-for-peer (sendbuff[peer])
// into peer's scratch at slot selfRank, as LL lines carrying the epoch flag.
// Phase 2 (reduce): rank selfRank seeds the accumulator with its own self-chunk
// (sendbuff[selfRank]), polls its own scratch slot for each other rank (waiting
// on the flag), and sums those into recvbuff. Flag polling provides cross-rank
// ordering, so no GPU barrier is used. Scratch is double-buffered: bank = flag & 1.
//
// kInPlace: recvbuff is sendbuff's self chunk. The kernel then reads that chunk through recvbuff and only the peer
// chunks, which nothing writes, through sendbuff, so __restrict__ on both pointers holds.
template <typename T, int NRANKS_CT, bool kInPlace = false>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaReduceScatterFabricLL(T* const* __restrict__ peerScratch, // ddaLLRegion: nRanks LL region bases
                                           T* __restrict__ recvbuff, // local user output (recvcount elems)
                                           const T* __restrict__ sendbuff, // local user input (recvcount*nRanks)
                                           size_t recvcount, // per-rank shard element count
                                           int selfRank, int nRanksRt,
                                           uint32_t* __restrict__ epochDev, // per-block LL epoch cells
                                           int epochLen, // number of cells in epochDev
                                           size_t bankSize, // LL bank size (ddaLLRegion)
                                           DdaKernelParams params) {

  const int nRanks = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const size_t bytes = recvcount * sizeof(T);
  const size_t nPk = bytes >> 3; // 8 payload bytes per packet
  const size_t slot = ddaLLRsSlotPkts(bankSize, nRanks);
  const size_t chunkWords = nPk * 2; // uint32 words per shard chunk

#if (defined(__gfx1250__) || defined(__gfx1250_strict__)) && __has_builtin(__builtin_amdgcn_global_prefetch)
  // Prefetch the send chunks into L2 before the epoch barrier, one 128B line per 16 lanes; th 1 walks page tables.
  if ((threadIdx.x & 15) == 0 && (size_t)blockIdx.x * blockDim.x + threadIdx.x < nPk) {
    const size_t lineOff = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const char* base = reinterpret_cast<const char*>(sendbuff) + lineOff;
    const char* selfLine =
      kInPlace ? reinterpret_cast<const char*>(recvbuff) + lineOff : base + (size_t)selfRank * bytes;
    for (int r = 0; r < nRanks; ++r) {
      const char* line = r == selfRank ? selfLine : base + (size_t)r * bytes;
      __builtin_amdgcn_global_prefetch((const __attribute__((address_space(1))) void*)line, 0x11);
    }
  }
#endif
  const uint32_t flag = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const size_t bankOffsetPkts = ddaLLRsBankOffsetPkts(flag, bankSize);

  const size_t gtid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;

  const uint32_t* in = reinterpret_cast<const uint32_t*>(sendbuff);
  uint32_t* out = reinterpret_cast<uint32_t*>(recvbuff);

  // Phase 1: scatter sendbuff[peer] into peer's slot[self]. Gather loads before stores.
  for (size_t pk = gtid; pk < nPk; pk += stride) {
    for (int base = 1; base < nRanks; base += kDdaLLPeerBatch) {
      uint32_t d0[kDdaLLPeerBatch], d1[kDdaLLPeerBatch];
#pragma unroll
      for (int i = 0; i < kDdaLLPeerBatch; ++i) {
        const int r = base + i;
        if (r < nRanks) {
          const int peer = (selfRank + r) % nRanks;
          const uint32_t* inPeer = in + (size_t)peer * chunkWords;
          d0[i] = inPeer[2 * pk];
          d1[i] = inPeer[2 * pk + 1];
        }
      }
#pragma unroll
      for (int i = 0; i < kDdaLLPeerBatch; ++i) {
        const int r = base + i;
        if (r < nRanks) {
          const int peer = (selfRank + r) % nRanks;
          LLPacket16* dst = reinterpret_cast<LLPacket16*>(peerScratch[peer]) + bankOffsetPkts + (size_t)selfRank * slot;
          ddaLLStoreLineB128(reinterpret_cast<uint32_t*>(&dst[pk]), d0[i], flag, d1[i], flag);
        }
      }
    }
  }

  // Phase 2: seed with my self-chunk, poll my slots for the others, reduce.
  // Each pass issues every read of a peer group before any flag is tested, so
  // those remote reads stay in flight together. The group is read again until
  // every line is fresh.
  const uint32_t* inSelf = kInPlace ? out : in + (size_t)selfRank * chunkWords;
  LLPacket16* myBase = reinterpret_cast<LLPacket16*>(peerScratch[selfRank]) + bankOffsetPkts;
  for (size_t pk = gtid; pk < nPk; pk += stride) {
    uint32_t acc0 = inSelf[2 * pk];
    uint32_t acc1 = inSelf[2 * pk + 1];
    for (int base = 1; base < nRanks; base += kDdaLLRsRecvBatch) {
      uint32_t d0[kDdaLLRsRecvBatch], f0[kDdaLLRsRecvBatch];
      uint32_t d1[kDdaLLRsRecvBatch], f1[kDdaLLRsRecvBatch];
      // Read the batch until every line is fresh; the first pass is the first read, each pass one abort spin tick.
      int spins = 0;
      while (true) {
        // Each pass reads every line, sharing one wait; a fresh line cannot change before this call ends.
#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS
        asm volatile("" ::: "memory");
        v4u got[kDdaLLRsRecvBatch];
#pragma unroll
        for (int i = 0; i < kDdaLLRsRecvBatch; ++i) {
          if (base + i < nRanks) {
            const int peer = (selfRank + base + i) % nRanks;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(myBase + (size_t)peer * slot + pk);
            got[i] = __builtin_amdgcn_global_load_b128((v4u_gptr)src, RCCL_SYSTEM_SYNCSCOPE);
          }
        }
        // Keep every load above this point so the flag tests cannot sink one between them.
        asm volatile("" ::: "memory");
#pragma unroll
        for (int i = 0; i < kDdaLLRsRecvBatch; ++i) {
          if (base + i < nRanks) {
            d0[i] = got[i][0];
            f0[i] = got[i][1];
            d1[i] = got[i][2];
            f1[i] = got[i][3];
          }
        }
#else
#pragma unroll
        for (int i = 0; i < kDdaLLRsRecvBatch; ++i) {
          if (base + i < nRanks) {
            const int peer = (selfRank + base + i) % nRanks;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(myBase + (size_t)peer * slot + pk);
            ddaLLLoadLineB128(src, d0[i], f0[i], d1[i], f1[i]);
          }
        }
        // Keep every load above this point so none sinks past the flag tests or out of the loop.
        asm volatile("" ::: "memory");
#endif
        bool fresh = true;
#pragma unroll
        for (int i = 0; i < kDdaLLRsRecvBatch; ++i) {
          if (base + i < nRanks && (f0[i] != flag || f1[i] != flag)) {
            fresh = false;
          }
        }
        if (fresh) {
          break;
        }
        if (params.abortSpinTick(spins)) {
          ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag);
          return;
        }
      }
#pragma unroll
      for (int i = 0; i < kDdaLLRsRecvBatch; ++i) {
        if (base + i < nRanks) {
          ddaLLAddPayload<T>(acc0, acc1, d0[i], d1[i]);
        }
      }
    }
    out[2 * pk] = acc0;
    out[2 * pk + 1] = acc1;
  }

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag);
}

} // namespace dda::common
