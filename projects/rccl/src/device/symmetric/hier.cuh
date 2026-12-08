// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Slot and flag steps shared by the hierarchical ReduceScatter and AllReduce.

#ifndef NCCL_DEVICE_SYMMETRIC_HIER_H_
#define NCCL_DEVICE_SYMMETRIC_HIER_H_

#include "sym_kernels.h"
#if defined(__HIP_PLATFORM_AMD__)
#include "symmetric/symk.h"
#include "symmetric/data_ops.h"
#else
#include "symk.cuh"
#include "data_ops.cuh"
#endif

// LSA rank of the package rank i places up from ours, so copy 0 is our own.
static __device__ __forceinline__ int hierCopyLsa(ncclDevComm const& comm, ncclTeam scaleIn, int i) {
  int r = scaleIn.rank + i;
  if (r >= scaleIn.nRanks) r -= scaleIn.nRanks;
  return ncclTeamRankToLsa(comm, scaleIn, r);
}

// Rank of scaleUp s + 1 places up from ours: where our s-th send goes, and whose credits we wait on.
static __device__ __forceinline__ int hierPeerUp(ncclTeam scaleUp, int s) {
  int r = scaleUp.rank + 1 + s;
  return r >= scaleUp.nRanks ? r - scaleUp.nRanks : r;
}

// Rank of scaleUp s + 1 places down from ours: whose send lands in our s-th slot.
static __device__ __forceinline__ int hierPeerDown(ncclTeam scaleUp, int s) {
  int r = scaleUp.rank - 1 - s;
  return r < 0 ? r + scaleUp.nRanks : r;
}

// This block's slots for a round on the given LSA rank, nGroups - 1 chunks. Rounds alternate between two sets
// so senders can store a round while the owners' finishers still read the one before.
static __device__ char* hierSlotsLsa(ncclDevComm const& comm, ncclDevResourceHandle slotsBuf, int nGroups, int lsaPeer,
                                     uint64_t round, size_t chunkBytes) {
  size_t roundBytes = size_t(nGroups - 1) * chunkBytes;
  return (char*)ncclGetResourceBufferLsaPointer(comm, slotsBuf, lsaPeer) + (2 * blockIdx.x + (round & 1)) * roundBytes;
}
// The same on the given rank of scaleUp, one slot per other package.
static __device__ char* hierSlots(ncclDevComm const& comm, ncclTeam scaleUp, ncclDevResourceHandle slotsBuf, int peer,
                                  uint64_t round, size_t chunkBytes) {
  return hierSlotsLsa(comm, slotsBuf, scaleUp.nRanks, ncclTeamRankToLsa(comm, scaleUp, peer), round, chunkBytes);
}

// How the hierarchical kernels run reduceBatch: non-temporal loads through the global aperture, the
// packages' slots written side by side, and each group of sources in flight together.
struct hierBatchMode : ReduceBatchMode {
  using SrcSpace = GMemApertureNtTag;
  static constexpr bool Interleave = true;
  static constexpr bool Overlap = true;
};

// The same for copies, whose source is the piece just written, so it stays cached.
struct hierCopyMode : hierBatchMode {
  using SrcSpace = GMemApertureTag;
};

// A sender's part of a round: for each other package, sums our package's copies of the block its
// counterpart of us owns and stores that into our slot there.
template <typename T, typename Red>
static __device__ void hierReduceSend(ncclDevComm const& comm, ncclTeam scaleIn, ncclTeam scaleUp, Red red,
                                      ncclCoopWarpSpan role, ncclSymPtr<T> input, size_t nAllElts,
                                      ncclDevResourceHandle slotsBuf, uint64_t round, int nElts, size_t chunkBytes,
                                      bool aligned) {
  // A pointer getter so the window is read before the loops: ncclSymPtr re-reads it after every store.
  ncclLsaPointerGetter<T> inputLsa(input);
  reduceBatch</*PostOp=*/false, hierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/scaleUp.nRanks - 1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/
    [&] __device__(int s) -> T* {
      return (T*)(hierSlots(comm, scaleUp, slotsBuf, hierPeerUp(scaleUp, s), round, chunkBytes) + s * chunkBytes);
    },
    red, /*nSrcs=*/scaleIn.nRanks,
    /*getSrc=*/
    [&] __device__(int s, int i) -> T* {
      return inputLsa(hierCopyLsa(comm, scaleIn, i)) +
             ncclTeamRankToWorld(comm, scaleUp, hierPeerUp(scaleUp, s)) * nAllElts;
    },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// A finisher's part of a round: sums our package's copies of our own block with the sums the other
// packages stored into our slots, and writes that to output with the post-op applied.
template <typename T, typename Red>
static __device__ void hierReduceFinish(ncclDevComm const& comm, ncclTeam scaleIn, ncclTeam scaleUp, Red red,
                                        ncclCoopWarpSpan role, ncclSymPtr<T> input, size_t nAllElts, char const* slots,
                                        T* output, int nElts, size_t chunkBytes, bool aligned) {
  ncclLsaPointerGetter<T> blockLsa(input + comm.rank * nAllElts);
  size_t const slotElts = chunkBytes / sizeof(T);
  reduceBatch</*PostOp=*/true, hierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/[&] __device__(int) -> T* { return output; }, red, /*nSrcs=*/scaleIn.nRanks + scaleUp.nRanks - 1,
    /*getSrc=*/
    [&] __device__(int, int i) -> T* {
      return i < scaleIn.nRanks ? blockLsa(hierCopyLsa(comm, scaleIn, i)) :
                                  (T*)slots + size_t(i - scaleIn.nRanks) * slotElts;
    },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// This block's row of the flags buffer, sized for nGroups packages, on the given LSA rank.
static __device__ uint64_t* hierFlagRowLsa(ncclDevComm const& comm, ncclDevResourceHandle flagsBuf, int nGroups,
                                           int lsaPeer) {
  return (uint64_t*)ncclGetResourceBufferLsaPointer(comm, flagsBuf, lsaPeer) +
         blockIdx.x * ncclSymkHierFlagsPerBlock(nGroups);
}

// Raises flag base + s on the rank of team s + 1 places up from ours (Up) or down from ours (!Up), for each
// other rank of team, in rows sized for nGroups packages, after a system-scope release.
template <bool Up>
static __device__ void hierRaise(ncclDevComm const& comm, ncclTeam team, ncclDevResourceHandle flagsBuf, int nGroups,
                                 int base, uint64_t value) {
  cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
  NVCC_PRAGMA_UNROLL_DISABLED
  for (int s = 0; s < team.nRanks - 1; s++) {
    int peer = Up ? hierPeerUp(team, s) : hierPeerDown(team, s);
    cuda::atomic_ref<uint64_t>(hierFlagRowLsa(comm, flagsBuf, nGroups, ncclTeamRankToLsa(comm, team, peer))[base + s])
      .store(value, cuda::memory_order_relaxed);
  }
}

// Raises flag base + s on the rank of scaleUp s + 1 places up from ours, after a system-scope release.
static __device__ void hierRaiseUp(ncclDevComm const& comm, ncclTeam scaleUp, ncclDevResourceHandle flagsBuf, int base,
                                   uint64_t value) {
  hierRaise</*Up=*/true>(comm, scaleUp, flagsBuf, scaleUp.nRanks, base, value);
}

// Raises flag base + s on the rank of scaleUp s + 1 places down from ours, after a system-scope release.
static __device__ void hierRaiseDown(ncclDevComm const& comm, ncclTeam scaleUp, ncclDevResourceHandle flagsBuf,
                                     int base, uint64_t value) {
  hierRaise</*Up=*/false>(comm, scaleUp, flagsBuf, scaleUp.nRanks, base, value);
}

// Spins until each of the n flags starting at flags reaches target, then orders the caller's later
// accesses after what their raisers did before raising them.
static __device__ void hierWaitFlags(ncclDevComm const& comm, uint64_t* flags, int n, uint64_t target) {
  uint32_t steps = 0;
  NVCC_PRAGMA_UNROLL_DISABLED
  for (int s = 0; s < n; s++) {
    cuda::atomic_ref<uint64_t> flag(flags[s]);
    while (flag.load(cuda::memory_order_relaxed) < target) {
      if (nccl::utility::testAbort(comm.abortFlag, steps)) return;
    }
  }
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
}

#endif // NCCL_DEVICE_SYMMETRIC_HIER_H_
