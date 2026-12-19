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

template <bool PostOp, typename Mode = hierBatchMode, typename Red, typename GetDst, typename GetSrc>
static __device__ __forceinline__ void hierReduceBatch(ncclCoopWarpSpan role, Red red, bool inPlace, int nBatch,
                                                       int nElts, bool aligned, int nSrcs, GetDst getDst,
                                                       GetSrc getSrc) {
  reduceBatch<PostOp, Mode>(
    role, inPlace, nBatch, nElts, GMemApertureTag(), /*dstAlignMin=*/16, getDst, red, nSrcs, getSrc,
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// Batched copy: a one-source reduceBatch, exact through Red's accumulator.
template <typename T, typename Red, typename GetDst, typename GetSrc>
static __device__ __forceinline__ void hierCopyBatch(ncclCoopWarpSpan role, Red red, int nBatch, int nElts,
                                                     bool aligned, GetDst getDst, GetSrc getSrc) {
  hierReduceBatch</*PostOp=*/false, hierCopyMode>(role, red, /*inPlace=*/false, nBatch, nElts, aligned, /*nSrcs=*/1,
                                                  getDst,
                                                  /*getSrc=*/[&] __device__(int b, int) -> T* { return getSrc(b); });
}

// The rail of the two-level kernels: just us.
static __device__ __forceinline__ ncclTeam hierNoRail() {
  return ncclTeam{1, 0, 0};
}

// Pieces from ours to that of our counterpart on rail rank r.
static __device__ __forceinline__ ptrdiff_t hierRailOff(ncclTeam rail, int r) {
  return ptrdiff_t(r - rail.rank) * rail.stride;
}

// Offset in output of the round's part of the piece owned by the rank of team s + 1 places down from ours.
static __device__ __forceinline__ size_t hierPeerPieceOff(ncclDevComm const& comm, ncclTeam team, int s,
                                                          size_t pieceElts, size_t lo) {
  return ncclTeamRankToWorld(comm, team, hierPeerDown(team, s)) * pieceElts + lo;
}

// Stores n elements at off in our output to the same place on every other rank of team.
template <typename T, typename Red>
static __device__ __forceinline__ void hierStoreToTeam(ncclDevComm const& comm, ncclTeam team, Red red,
                                                       ncclCoopWarpSpan role, ncclLsaPointerGetter<T>& outLsa,
                                                       T* outLocal, size_t off, int n, bool aligned) {
  hierCopyBatch<T>(
    role, red, /*nBatch=*/team.nRanks - 1, n, aligned,
    /*getDst=*/[&] __device__(int s) -> T* { return outLsa(hierCopyLsa(comm, team, 1 + s)) + off; },
    /*getSrc=*/[&] __device__(int) -> T* { return outLocal + off; });
}

// A sender's part of a round: for each other rank of scaleUp and each rank of rail, sums our package's copies of the
// piece owned by our counterpart on that rail rank and scaleUp rank, and stores that into our slot on the latter.
template <typename T, typename Red>
static __device__ __forceinline__ void hierReduceSend(ncclDevComm const& comm, ncclTeam scaleIn, ncclTeam scaleUp,
                                                      ncclTeam rail, Red red, ncclCoopWarpSpan role,
                                                      ncclSymPtr<T> input, size_t nAllElts,
                                                      ncclDevResourceHandle slotsBuf, uint64_t round, int nElts,
                                                      size_t chunkBytes, bool aligned) {
  int const nGroups = scaleUp.nRanks * rail.nRanks;
  size_t const slotElts = chunkBytes / sizeof(T);
  // A pointer getter so the window is read before the loops: ncclSymPtr re-reads it after every store.
  ncclLsaPointerGetter<T> inputLsa(input);
  hierReduceBatch</*PostOp=*/false>(
    role, red, /*inPlace=*/false, /*nBatch=*/(scaleUp.nRanks - 1) * rail.nRanks, nElts, aligned,
    /*nSrcs=*/scaleIn.nRanks,
    /*getDst=*/
    [&] __device__(int b) -> T* {
      int const s = b / rail.nRanks;
      int const lsaPeer = ncclTeamRankToLsa(comm, scaleUp, hierPeerUp(scaleUp, s));
      return (T*)hierSlotsLsa(comm, slotsBuf, nGroups, lsaPeer, round, chunkBytes) +
             ncclSymkHierNodeSlot(rail.nRanks, s, b % rail.nRanks) * slotElts;
    },
    /*getSrc=*/
    [&] __device__(int b, int i) -> T* {
      int const owner =
        ncclSymkHierOwner(comm.rank, rail, scaleUp, b % rail.nRanks, hierPeerUp(scaleUp, b / rail.nRanks));
      return inputLsa(hierCopyLsa(comm, scaleIn, i)) + size_t(owner) * nAllElts;
    });
}

// A finisher's part of a round: for each rank of rail, sums our package's copies of the piece our counterpart there
// owns with the sums the other scaleUp ranks stored into our slots, and writes that to output, which points at our
// own piece.
template <bool PostOp, typename T, typename Red>
static __device__ __forceinline__ void hierReduceFinish(ncclDevComm const& comm, ncclTeam scaleIn, ncclTeam scaleUp,
                                                        ncclTeam rail, Red red, ncclCoopWarpSpan role,
                                                        ncclSymPtr<T> input, size_t nAllElts, char const* slots,
                                                        T* output, int nElts, size_t chunkBytes, bool aligned) {
  ncclLsaPointerGetter<T> blockLsa(input + comm.rank * nAllElts);
  size_t const slotElts = chunkBytes / sizeof(T);
  hierReduceBatch<PostOp>(
    role, red, /*inPlace=*/false, /*nBatch=*/rail.nRanks, nElts, aligned,
    /*nSrcs=*/scaleIn.nRanks + scaleUp.nRanks - 1,
    /*getDst=*/[&] __device__(int m) -> T* { return output + hierRailOff(rail, m) * ptrdiff_t(nAllElts); },
    /*getSrc=*/
    [&] __device__(int m, int i) -> T* {
      return i < scaleIn.nRanks ?
               blockLsa(hierCopyLsa(comm, scaleIn, i)) + hierRailOff(rail, m) * ptrdiff_t(nAllElts) :
               (T*)slots + ncclSymkHierNodeSlot(rail.nRanks, i - scaleIn.nRanks, m) * slotElts;
    });
}

// A rail sender's part of a round: for each other rank of rail, stores our sum of the piece our counterpart there
// owns, from sums (which points at our own piece), into our rail slot there.
template <typename T, typename Red>
static __device__ __forceinline__ void hierRailSend(ncclDevComm const& comm, ncclTeam scaleUp, ncclTeam rail, Red red,
                                                    ncclCoopWarpSpan role, T* sums, size_t nAllElts,
                                                    ncclDevResourceHandle slotsBuf, uint64_t round, int nElts,
                                                    size_t chunkBytes, bool aligned) {
  int const nGroups = scaleUp.nRanks * rail.nRanks;
  size_t const slotElts = chunkBytes / sizeof(T);
  hierCopyBatch<T>(
    role, red, /*nBatch=*/rail.nRanks - 1, nElts, aligned,
    /*getDst=*/
    [&] __device__(int s) -> T* {
      int const lsaPeer = ncclTeamRankToLsa(comm, rail, hierPeerUp(rail, s));
      return (T*)hierSlotsLsa(comm, slotsBuf, nGroups, lsaPeer, round, chunkBytes) +
             ncclSymkHierRailSlot(rail.nRanks, scaleUp.nRanks - 1, s) * slotElts;
    },
    /*getSrc=*/
    [&] __device__(int s) -> T* { return sums + hierRailOff(rail, hierPeerUp(rail, s)) * ptrdiff_t(nAllElts); });
}

// A rail finisher's part of a round: adds the sums our rail peers stored into our rail slots to output, which holds
// our sum of our own piece, with the post-op applied.
template <typename T, typename Red>
static __device__ __forceinline__ void hierRailReduce(ncclTeam scaleUp, ncclTeam rail, Red red, ncclCoopWarpSpan role,
                                                      char const* slots, T* output, int nElts, size_t chunkBytes,
                                                      bool aligned) {
  size_t const slotElts = chunkBytes / sizeof(T);
  hierReduceBatch</*PostOp=*/true>(
    role, red, /*inPlace=*/true, /*nBatch=*/1, nElts, aligned, /*nSrcs=*/rail.nRanks - 1,
    /*getDst=*/[&] __device__(int) -> T* { return output; },
    /*getSrc=*/
    [&] __device__(int, int j) -> T* {
      return (T*)slots + ncclSymkHierRailSlot(rail.nRanks, scaleUp.nRanks - 1, j) * slotElts;
    });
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
