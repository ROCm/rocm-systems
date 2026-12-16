/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Device body of the AllGather -D 3 LL128 tier (all_gather.cu). The wire format is the
// gfx1250 register-packed layout of RCCL's fabric LL128 AllGather
// (algorithms/dda/device/CollCommon_ll128.h): a 32-lane warp moves a 2 KiB slice of
// sixteen 128-byte lines, each 15 data words and a flag word, and 8 lanes store or load
// a line in one cooperative atomic access, so a line whose flag matches holds its data.
// gfx1250 only: without the builtins the body traps, and the host, which probes the
// device code for them, never selects the tier.
// Include after nccl_device.h and nccl_device/rccl_ptr.h.

#ifndef RCCL_TESTS_ALLGATHER_LL128_H_
#define RCCL_TESTS_ALLGATHER_LL128_H_

#include <cstddef>
#include <cstdint>

#include "gin_sdma_allgather_policy.h"

namespace ag_ll128 {

constexpr int kWarp = gin_sdma_allgather::kAllGatherLL128Warp;
constexpr int kWords = gin_sdma_allgather::kAllGatherLL128WordsPerThread;
constexpr int kPairs = kWords / 2;
constexpr int kWireWordsPerSlice = kWarp * kWords;
constexpr int kDataBytesPerSlice = (int)gin_sdma_allgather::kAllGatherLL128DataBytesPerSlice;
static_assert(kWireWordsPerSlice * 8 == (int)gin_sdma_allgather::kAllGatherLL128WireBytesPerSlice,
              "slice geometry");

using gin_sdma_allgather::allGatherLL128ChunkIx;
using gin_sdma_allgather::allGatherLL128IsFlagLane;

#if RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS
__device__ __forceinline__ void wireStore(uint64_t* dst, uint64_t lo, uint64_t hi) {
  union {
    v4i v;
    uint64_t w[2];
  } u;
  u.w[0] = lo;
  u.w[1] = hi;
  __builtin_amdgcn_cooperative_atomic_store_8x16B((v4i_gptr)dst, u.v, __ATOMIC_RELAXED, RCCL_SYSTEM_SYNCSCOPE);
}

__device__ __forceinline__ void wireLoad(const uint64_t* src, uint64_t& lo, uint64_t& hi) {
  union {
    v4i v;
    uint64_t w[2];
  } u;
  u.v = __builtin_amdgcn_cooperative_atomic_load_8x16B((v4i_gptr) const_cast<uint64_t*>(src), __ATOMIC_RELAXED,
                                                       RCCL_SYSTEM_SYNCSCOPE);
  lo = u.w[0];
  hi = u.w[1];
}

// One slice's payload (bytes of it, a multiple of 16) into this lane's registers. Every
// load is issued before the flag-lane shuffle; loads a lane does not need stay in bounds.
__device__ __forceinline__ void loadRegs(uint64_t (&r)[kWords], const char* src, int bytes, int lane, bool flagLane) {
#pragma unroll
  for (int g = 0; g < kPairs; g++) {
    const int ix = allGatherLL128ChunkIx(g, (flagLane && g % 2 == 1) ? lane - 1 : lane);
    const uint4 v = *(const uint4*)(src + (ix * 16 < bytes ? ix * 16 : 0));
    r[2 * g] = ((uint64_t)v.y << 32) | v.x;
    r[2 * g + 1] = ((uint64_t)v.w << 32) | v.z;
  }
#if __has_builtin(__builtin_amdgcn_sched_barrier)
  __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
  for (int g = 1; g < kPairs; g += 2) {
    if (flagLane) r[2 * g] = r[2 * g - 1];
  }
}

__device__ __forceinline__ void storeWire(uint64_t* wire, const uint64_t (&r)[kWords], uint64_t flag, bool flagLane) {
#pragma unroll
  for (int u = 0; u < kWords; u += 2) wireStore(wire + u * kWarp, r[u], flagLane ? flag : r[u + 1]);
}

// Spins until every line of the slice carries `flag`; the cooperative loads make the
// data read with a matching flag whole.
__device__ __forceinline__ void pollWire(const uint64_t* wire, uint64_t (&v)[kWords], uint64_t flag, bool flagLane) {
  bool again;
  do {
    again = false;
#pragma unroll
    for (int u = 0; u < kWords; u += 2) wireLoad(wire + u * kWarp, v[u], v[u + 1]);
#pragma unroll
    for (int u = 0; u < kWords; u += 2) again |= flagLane && v[u + 1] != flag;
  } while (__any(again));
}

__device__ __forceinline__ void storeRegs(char* dst, uint64_t (&r)[kWords], int bytes, int lane, bool flagLane) {
#pragma unroll
  for (int g = 1; g < kPairs; g += 2) {
    if (flagLane) r[2 * g - 1] = r[2 * g];
  }
#pragma unroll
  for (int g = 0; g < kPairs; g++) {
    const int ix = allGatherLL128ChunkIx(g, lane);
    if ((!flagLane || g % 2 == 0) && ix * 16 < bytes) {
      *(uint4*)(dst + ix * 16) = make_uint4((uint32_t)r[2 * g], (uint32_t)(r[2 * g] >> 32), (uint32_t)r[2 * g + 1],
                                            (uint32_t)(r[2 * g + 1] >> 32));
    }
  }
}
#endif

// AllGather on a (peerCtas, blocksPerPeer) grid. Column c serves peers (rank + 1 + p) %
// nRanks for p = c, c + peerCtas, ... < nRanks - 1: it pushes this rank's chunk into this
// rank's slot in each of those peers' staging buffers, then unpacks each peer's slot in
// the local buffer into the receive window, a warp a slice. Every push precedes every
// poll, so a column serving several peers never waits on a peer that waits on it. One
// epoch, kept per CTA in the buffer's cells, flags every line of a launch and picks its
// bank. Every rank runs the same LL128 launches, so the epochs agree, and the two banks
// are reuse-safe: a rank reaches launch N + 2 only after receiving launch N + 1 from
// every peer, which each peer sends only after finishing launch N.
__device__ __forceinline__ void allGatherBody(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin,
                                              size_t recvoffset, size_t chunkBytes, size_t slotBytes,
                                              const ncclDevComm& devComm, ncclDevResourceHandle buf) {
#if RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS
  const int nRanks = devComm.nRanks;
  const int rank = devComm.rank;
  const int lane = (int)threadIdx.x % kWarp;
  const int warp = (int)threadIdx.x / kWarp;
  const int nwarps = (int)blockDim.x / kWarp;
  const bool flagLane = allGatherLL128IsFlagLane(lane);
  const int flat = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int total = (int)(gridDim.x * gridDim.y);
  const size_t bankBytes = (size_t)nRanks * slotBytes;

  char* local = (char*)ncclGetResourceBufferLocalPointer(devComm, buf);
  uint32_t* epochs = (uint32_t*)(local + 2 * bankBytes);
  uint32_t epoch = epochs[flat] + 1;
  if (epoch == 0) epoch = 2;  // 0 is the zeroed buffer's flag; keep the bank parity
  __syncthreads();            // every thread reads the cell before it is rewritten below
  const uint64_t flag = ((uint64_t)epoch << 32) | epoch;
  const size_t bank = (size_t)(epoch & 1) * bankBytes;

  const char* src = (const char*)ncclGetLocalPointer(sendwin, sendoffset);
  char* recv = (char*)ncclGetLocalPointer(recvwin, recvoffset);

  const size_t slices = gin_sdma_allgather::allGatherLL128Slices(chunkBytes);
  const size_t gwarp = (size_t)blockIdx.y * nwarps + warp;
  const size_t wstride = (size_t)gridDim.y * nwarps;
  auto sliceBytes = [&](size_t s) {
    const size_t rem = chunkBytes - s * kDataBytesPerSlice;
    return rem < (size_t)kDataBytesPerSlice ? (int)rem : kDataBytesPerSlice;
  };

  for (int p = (int)blockIdx.x; p < nRanks - 1; p += (int)gridDim.x) {
    const int peer = (rank + 1 + p) % nRanks;
    uint64_t* scatter =
      (uint64_t*)((char*)ncclGetResourceBufferLsaPointer(devComm, buf, peer) + bank + (size_t)rank * slotBytes);
    for (size_t s = gwarp; s < slices; s += wstride) {
      uint64_t r[kWords];
      loadRegs(r, src + s * kDataBytesPerSlice, sliceBytes(s), lane, flagLane);
      storeWire(scatter + s * kWireWordsPerSlice + 2 * lane, r, flag, flagLane);
    }
  }

  char* self = recv + (size_t)rank * chunkBytes;
  if (self != src) {
    const size_t n = chunkBytes / sizeof(uint4);
    for (size_t i = (size_t)flat * blockDim.x + threadIdx.x; i < n; i += (size_t)total * blockDim.x)
      ((uint4*)self)[i] = ((const uint4*)src)[i];
  }

  for (int p = (int)blockIdx.x; p < nRanks - 1; p += (int)gridDim.x) {
    const int peer = (rank + 1 + p) % nRanks;
    const uint64_t* gather = (const uint64_t*)(local + bank + (size_t)peer * slotBytes);
    char* dst = recv + (size_t)peer * chunkBytes;
    for (size_t s = gwarp; s < slices; s += wstride) {
      uint64_t v[kWords];
      pollWire(gather + s * kWireWordsPerSlice + 2 * lane, v, flag, flagLane);
      storeRegs(dst + s * kDataBytesPerSlice, v, sliceBytes(s), lane, flagLane);
    }
  }

  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  // Cell e belongs to CTA e % total, so every cell carries this launch's epoch whatever
  // the next launch's grid.
  for (int e = flat + (int)threadIdx.x * total; e < gin_sdma_allgather::kAllGatherLL128CtasMax;
       e += total * (int)blockDim.x)
    epochs[e] = epoch;
#else
  __builtin_trap();
#endif
}

}  // namespace ag_ll128

#endif  // RCCL_TESTS_ALLGATHER_LL128_H_
