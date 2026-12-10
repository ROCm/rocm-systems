/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL128-protocol all-gather device kernel for the DDA fabric path (gfx1250).
 * A warp owns one 2 KiB slice: eight uint64 registers per lane. Each block sends
 * its slices to a group of up to kDdaLL128AGFanout peers.
 * No GPU barrier; staging uses comm->ddaScratch reached via comm->ddaPeerPtrsDev.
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
#include "device/uniform.h"

namespace dda::common {

// Slot geometry, derived from the scratch bank the host picked. The bank splits
// evenly across ranks and the per-rank stride is floored to a whole number of
// slices, so a slot always begins on a slice boundary and the 16B wire accesses
// stay aligned however nRanks divides the bank.
constexpr size_t ddaLL128AgSlotWords(size_t bankSize, int nRanks) {
  return ddaLL128SlotWords(bankSize, nRanks, 1);
}

// Most peers one block serves. The launcher picks the group size, up to this, to fill the block budget.
constexpr int kDdaLL128AGFanout = 8;

// Peers a warp polls at once. Half of ReduceScatter's 8, since this kernel's launch bound allows twice the threads.
constexpr int kDdaLL128AGPollBatch = 4;

// Copies sendbuff to this rank's output slot, 16 B a thread over the whole grid. In place there is nothing to copy.
// kAligned=false reads and writes the user buffers at any address.
template <bool kAligned, typename T>
__device__ __forceinline__ void ddaLL128AGLocalCopy(T* recvbuff, const T* sendbuff, size_t perRankBytes, int selfRank,
                                                    int flatBlockId, int total) {
  char* localRecv = reinterpret_cast<char*>(recvbuff) + (size_t)selfRank * perRankBytes;
  if (reinterpret_cast<const char*>(sendbuff) == localRecv) {
    return;
  }
  const size_t nVec = perRankBytes >> 4; // 16B chunks
  const size_t gtid = (size_t)flatBlockId * (size_t)blockDim.x + (size_t)threadIdx.x;
  const size_t stride = (size_t)total * (size_t)blockDim.x;
  if constexpr (kAligned) {
    v4u_gptr s4 = (v4u_gptr)sendbuff;
    v4u_gptr d4 = (v4u_gptr)localRecv;
    for (size_t i = gtid; i < nVec; i += stride) {
      d4[i] = s4[i];
    }
  } else {
    const char* src = reinterpret_cast<const char*>(sendbuff);
    for (size_t i = gtid; i < nVec; i += stride) {
      uint64_t lo, hi;
      ddaLL128UserLoad16B<false>(src + 16 * i, lo, hi);
      ddaLL128UserStore16B<false>(localRecv + 16 * i, lo, hi);
    }
  }
}

// Poll kN consecutive peers of a group together, recvFirst - base first, and unpack their copies of one slice.
// Returns false on abort.
template <int kN, bool kAligned>
__device__ __forceinline__ bool ddaLL128AgPollPeers(const uint64_t* gatherBase, size_t slotWords, size_t sliceWire,
                                                    int recvFirst, int base, int nRanks, int8_t* dstBytes,
                                                    size_t perRankBytes, size_t dataByte, int eltInSlice, int lane,
                                                    bool flagLane, uint64_t flag, DdaKernelParams params) {
  int peers[kN];
  bool valid[kN];
  const uint64_t* lines[kN];
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    const int q = recvFirst - (base + k);
    peers[k] = q < 0 ? q + nRanks : q;
    valid[k] = true;
    lines[k] = gatherBase + (uint64_t)peers[k] * (uint64_t)slotWords + sliceWire;
  }
  uint64_t vr[kN][kDdaLL128WordsPerThread];
  if (!ddaLL128WaitBatch(lines, valid, 2 * lane, flag, flagLane, params, vr)) {
    return false;
  }
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    ddaLL128StoreRegs<int8_t, kDdaLL128LineElems, kAligned>(dstBytes + (size_t)peers[k] * perRankBytes + dataByte,
                                                            vr[k], eltInSlice, lane, flagLane);
  }
  return true;
}

// LL128 all-gather on a 1D grid of rows, one per peer group, whose blocks split the slices. A block sends its slices to
// its group, then polls the group that sends to this rank, so blocks at one position pair up across ranks.
template <typename T, int NRANKS_CT, bool kAligned = true>
#if defined(USE_ROCM)
__launch_bounds__(1024)
#endif
  __global__ void ddaAllGatherFabricLL128(T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: nRanks scratch bases
                                          T* __restrict__ recvbuff, // local user output
                                          const T* __restrict__ sendbuff, // local user input
                                          size_t perRankBytes, // per-rank payload; multiple of 16
                                          int selfRank, int nRanksRt,
                                          uint32_t* __restrict__ epochDev, // per-block LL epoch cells
                                          int epochLen, // number of cells in epochDev
                                          size_t slicesTotal, // slices this call uses
                                          size_t bankSize, // scratch bank size (from host)
                                          int peersPerBlock, // group size, 1 to kDdaLL128AGFanout
                                          DdaKernelParams params) {

  const int nRanks = NRANKS_CT ? NRANKS_CT : nRanksRt;
  const int nPeers = nRanks - 1;
  const int nGroups = (nPeers + peersPerBlock - 1) / peersPerBlock;
  // Block b is column b / rows of row b % rows, a row per group up to one per block. The first gridDim.x % rows rows
  // take one more column, so the grid fills the block budget.
  const int rows = nGroups < (int)gridDim.x ? nGroups : (int)gridDim.x;
  const int row = (int)blockIdx.x % rows;
  const int col = (int)blockIdx.x / rows;
  const int cols = (int)gridDim.x / rows + (row < (int)gridDim.x % rows ? 1 : 0);

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int lane = tid % kDdaLL128Warp;
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  // Wave32: a warp is one wave, so its index is wave-uniform and slice and scratch line addresses stay scalar.
  const int warp = __builtin_amdgcn_readfirstlane(tid / kDdaLL128Warp);
#else
  const int warp = tid / kDdaLL128Warp;
#endif
  const int nwarps = nthreads / kDdaLL128Warp;
  const bool flagLane = ddaLL128IsFlagLane(lane);

  const int flatBlockId = (int)blockIdx.x;
  const int total = (int)gridDim.x;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  const uint64_t flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;
  const size_t slotWords = ddaLL128AgSlotWords(bankSize, nRanks);
  // Bank 1 sits at bankSize rather than right after the slots, so every DDA LL
  // tier sharing this scratch and epoch counter banks at the same byte offsets.
  const uint64_t bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));

  // Slices stripe across one row's blocks first, so each takes one before any takes a second. A row covers every slice
  // for its groups.
  const size_t gwarp = (size_t)warp * (size_t)cols + (size_t)col;
  const size_t wstride = (size_t)cols * (size_t)nwarps;

  const int8_t* srcBytes = reinterpret_cast<const int8_t*>(sendbuff);
  const uint64_t selfSlot = (uint64_t)selfRank * (uint64_t)slotWords;
  const uint64_t* gatherBase = reinterpret_cast<const uint64_t*>(peerScratch[selfRank]) + bankWords;
  int8_t* dstBytes = reinterpret_cast<int8_t*>(recvbuff);
  // A fixed-rank instance polls at most its peers in one batch.
  constexpr int kPollBatch =
    NRANKS_CT && NRANKS_CT - 1 < kDdaLL128AGPollBatch ? NRANKS_CT - 1 : kDdaLL128AGPollBatch;

  // A row takes its groups in turn, sending each before polling it. Group g goes to ranks selfRank + 1 + off and is
  // polled from ranks selfRank - 1 - off, whose group g holds this rank, so a poll never waits on a later send.
  bool aborted = false;
  for (int grp = row; grp < nGroups && !aborted; grp += rows) {
    const int first = grp * peersPerBlock;
    const int n = nPeers - first < peersPerBlock ? nPeers - first : peersPerBlock;
    // The group's slot bases and first poll peer once per group, so no slice divides by nRanks.
    uint64_t* scatterSlot[kDdaLL128AGFanout];
#pragma unroll
    for (int p = 0; p < kDdaLL128AGFanout; ++p) {
      scatterSlot[p] = nullptr;
      if (p < n) {
        const int peer = (selfRank + first + p + 1) % nRanks;
        scatterSlot[p] = wave::uniform(reinterpret_cast<uint64_t*>(peerScratch[peer]) + bankWords + selfSlot);
      }
    }
    const int recvFirst = (selfRank + nRanks - 1 - first) % nRanks;

    // Send: load each slice once and store it to every peer of the group.
    for (size_t s = gwarp; s < slicesTotal; s += wstride) {
      const size_t dataByte = s * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = perRankBytes - dataByte;
      const int eltInSlice =
        rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      uint64_t regs[kDdaLL128WordsPerThread];
      ddaLL128LoadRegsBatched<int8_t, kDdaLL128LineElems, kAligned>(regs, srcBytes + dataByte, eltInSlice, lane,
                                                                    flagLane);
#pragma unroll
      for (int p = 0; p < kDdaLL128AGFanout; ++p) {
        if (p < n) {
          ddaLL128StoreWire(scatterSlot[p] + s * (size_t)kDdaLL128WireWordsPerSlice + 2 * lane, regs, flag,
                            flagLane);
        }
      }
    }

    // Local copy sendbuff -> recvbuff[selfRank], once per block while its first group's stores land.
    if (grp == row) {
      ddaLL128AGLocalCopy<kAligned>(recvbuff, sendbuff, perRankBytes, selfRank, flatBlockId, total);
    }

    // Poll: the group's copies of each slice, up to kPollBatch peers at once and no more than are left, then unpack.
    for (size_t s = gwarp; s < slicesTotal && !aborted; s += wstride) {
      const size_t dataByte = s * (size_t)kDdaLL128DataBytesPerSlice;
      const size_t rem = perRankBytes - dataByte;
      const int eltInSlice =
        rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
      const size_t sliceWire = s * (size_t)kDdaLL128WireWordsPerSlice;
      for (int base = 0; base < n; base += kPollBatch) {
        const int left = n - base;
        bool landed;
        if (left >= kPollBatch) {
          landed = ddaLL128AgPollPeers<kPollBatch, kAligned>(gatherBase, slotWords, sliceWire, recvFirst, base, nRanks,
                                                             dstBytes, perRankBytes, dataByte, eltInSlice, lane,
                                                             flagLane, flag, params);
        } else if (left == 1) {
          landed = ddaLL128AgPollPeers<1, kAligned>(gatherBase, slotWords, sliceWire, recvFirst, base, nRanks, dstBytes,
                                                    perRankBytes, dataByte, eltInSlice, lane, flagLane, flag, params);
        } else if (left == 2) {
          landed = ddaLL128AgPollPeers<2, kAligned>(gatherBase, slotWords, sliceWire, recvFirst, base, nRanks, dstBytes,
                                                    perRankBytes, dataByte, eltInSlice, lane, flagLane, flag, params);
        } else {
          landed = ddaLL128AgPollPeers<3, kAligned>(gatherBase, slotWords, sliceWire, recvFirst, base, nRanks, dstBytes,
                                                    perRankBytes, dataByte, eltInSlice, lane, flagLane, flag, params);
        }
        if (!landed) {
          aborted = true; // not return: every thread must reach ddaSetLLEpoch below
          break;
        }
      }
    }
  }
  ddaSetLLEpoch(epochDev, epochLen, flatBlockId, total, flag32);
}

} // namespace dda::common
