/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_COMMON_KERNEL_H_
#define NCCL_COMMON_KERNEL_H_

#include "device.h"
#include "common.h"
#include "op128.h"
#include "nccl_device/utility.h"
#include "reduce_kernel.h"
#include "tdm/tdmCopy.h"
#include <cstdio>
#include <cstdint>

#include <hip/hip_runtime.h>

#define __syncwarp()

// Define min for ssize_t
inline __device__ int min(int a, ssize_t b) {
  return (a < b) ? a : b;
}

inline __device__ int loadInt(int* ptr) {
  int v;
  v = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  return v;
}

inline __device__ ssize_t loadSsize(ssize_t* ptr) {
  ssize_t v;
  v = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  return v;
}

// Stores one warp's hunk (Unroll packs per lane, a warp of packs apart) from dst. With RCCL_SIMPLE_BUFFER_STORE,
// 16-byte packs go out as buffer stores where the lanes allow (op128.h waveStore16).
template <int Unroll, int BytePerPack>
__device__ __forceinline__ void stGlobalHunk(uintptr_t dst, BytePack<BytePerPack> const (&vals)[Unroll]) {
#if RCCL_SIMPLE_BUFFER_STORE
  if constexpr (BytePerPack == 16) {
    WaveStore16 w;
    if (waveStore16Begin(dst, w)) {
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        waveStore16(w, u * WARP_SIZE * BytePerPack, vals[u]);
      }
      return;
    }
  }
#endif
#pragma unroll Unroll
  for (int u = 0; u < Unroll; u++) {
    st_global<BytePerPack>(dst, vals[u]);
    dst += WARP_SIZE * BytePerPack;
  }
}

template <typename RedFn, typename T, int Unroll, int BytePerPack, int MultimemSrcs, int MinSrcs, int MaxSrcs,
          int MultimemDsts, int MinDsts, int MaxDsts, int PreOpSrcs, typename IntBytes, typename SrcPtrFn,
          typename DstPtrFn>
__device__ __forceinline__ static void reduceCopyPacks(int nThreads, int& thread, uint64_t redArg, bool postOp,
                                                       int nSrcs, SrcPtrFn const& srcPtrFn, int nDsts,
                                                       DstPtrFn const& dstPtrFn, IntBytes& nBytesBehind,
                                                       IntBytes& nBytesAhead) {
  static_assert(std::is_signed<IntBytes>::value, "IntBytes must be a signed integral type.");
  // if (BytePerPack == 0) __trap();

  // A hunk is the amount of contiguous data a warp consumes per loop iteration
  // assuming all threads partake.
  constexpr int BytePerHunk = Unroll * WARP_SIZE * BytePerPack;
  int nWarps = nThreads / WARP_SIZE;
  int warp = thread / WARP_SIZE;
  int lane = thread % WARP_SIZE;

  // This thread's initial position.
  IntBytes threadBytesBehind = nBytesBehind + (warp * BytePerHunk + lane * BytePerPack);
  IntBytes threadBytesAhead = nBytesAhead - (warp * BytePerHunk + lane * BytePerPack);
  // Number of hunks to be consumed over all warps.
  IntBytes nHunksAhead = nBytesAhead / (BytePerHunk + !BytePerHunk);
  // Advance collective position.
  nBytesBehind += nHunksAhead * BytePerHunk;
  nBytesAhead -= nHunksAhead * BytePerHunk;
  if (Unroll == 1 && BytePerPack <= nBytesAhead) {
    // Only Unroll=1 can do partial hunks (where not all threads partake).
    nHunksAhead += 1;
    nBytesBehind += nBytesAhead - (nBytesAhead % (BytePerPack + !BytePerPack));
    nBytesAhead = nBytesAhead % (BytePerPack + !BytePerPack);
  }
  nHunksAhead -= warp;

  RedFn redFn(redArg);
  uintptr_t minSrcs[MinSrcs + !MinSrcs];
  uintptr_t minDsts[MinDsts + !MinDsts];
#pragma unroll
  for (int s = 0; s < MinSrcs; s++) {
    minSrcs[s] = cvta_to_global(srcPtrFn(s)) + threadBytesBehind;
  }

#pragma unroll
  for (int d = 0; d < MinDsts; d++) {
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    minDsts[d] = cvta_to_global(dstPtrFn(d)) + threadBytesBehind;
  }

  // We dictate loop termination condition according to whether partial hunks
  // can be handled or not.
  while (Unroll == 1 ? (BytePerPack <= threadBytesAhead) : (0 < nHunksAhead)) {
    BytePack<BytePerPack> acc[Unroll];

    // minSrcs[0] cannot be nullptr so we always process it
    {
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        if (0 < MultimemSrcs) {
          // applyLoadMultimem uses relaxed semantics for same reason we use volatile below.
          acc[u] = applyLoadMultimem<RedFn, BytePerPack>(redFn, minSrcs[0]);
        } else {
          // Use volatile loads in case credits are polled for with volatile (instead of acquire).
          acc[u] = ld_volatile_global<BytePerPack>(minSrcs[0]);
          if (0 < PreOpSrcs) acc[u] = applyPreOp(redFn, acc[u]);
        }
        minSrcs[0] += WARP_SIZE * BytePerPack;
      }
    }

#pragma unroll Unroll
    for (int s = 1; s < MinSrcs; s++) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_begin]
      BytePack<BytePerPack> tmp[Unroll];
      // coverity[dead_error_line]
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        if (s < MultimemSrcs) {
          // applyLoadMultimem uses relaxed semantics for same reason we use volatile below.
          // coverity[dead_error_line]
          tmp[u] = applyLoadMultimem<RedFn, BytePerPack>(redFn, minSrcs[s]);
        } else {
          // Use volatile loads in case credits are polled for with volatile (instead of acquire).
          tmp[u] = ld_volatile_global<BytePerPack>(minSrcs[s]);
        }
        minSrcs[s] += WARP_SIZE * BytePerPack;
      }
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        // coverity[dead_error_line]
        acc[u] = applyReduce(redFn, acc[u], tmp[u]);
      }
    }

    for (int s = MinSrcs; (MinSrcs < MaxSrcs) && (s < MaxSrcs) && (s < nSrcs); s++) {
      uintptr_t src = cvta_to_global(srcPtrFn(s)) + threadBytesBehind;
      BytePack<BytePerPack> tmp[Unroll];
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        // Use volatile loads in case credits are polled for with volatile (instead of acquire).
        tmp[u] = ld_volatile_global<BytePerPack>(src);
        src += WARP_SIZE * BytePerPack;
      }
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        acc[u] = applyReduce(redFn, acc[u], tmp[u]);
      }
    }

    if (postOp) {
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) acc[u] = applyPostOp(redFn, acc[u]);
    }

#pragma unroll Unroll
    for (int d = 0; d < MinDsts; d++) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_condition]
      if (d < MultimemDsts) {
#pragma unroll Unroll
        // coverity[dead_error_begin]
        for (int u = 0; u < Unroll; u++) {
          multimem_st_global(minDsts[d], acc[u]);
          minDsts[d] += WARP_SIZE * BytePerPack;
        }
      } else {
        stGlobalHunk<Unroll, BytePerPack>(minDsts[d], acc);
        minDsts[d] += Unroll * WARP_SIZE * BytePerPack;
      }
    }
    for (int d = MinDsts; (MinDsts < MaxDsts) && (d < MaxDsts) && (d < nDsts); d++) {
      stGlobalHunk<Unroll, BytePerPack>(cvta_to_global(dstPtrFn(d)) + threadBytesBehind, acc);
    }

    nWarps = nThreads / WARP_SIZE;
#pragma unroll
    for (int s = 0; s < MinSrcs; s++) {
      minSrcs[s] += (nWarps - 1) * BytePerHunk;
    }
#pragma unroll
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    for (int d = 0; d < MinDsts; d++) {
      minDsts[d] += (nWarps - 1) * BytePerHunk;
    }
    threadBytesBehind += nWarps * BytePerHunk;
    threadBytesAhead -= nWarps * BytePerHunk;
    nHunksAhead -= nWarps;
  }

  nWarps = nThreads / WARP_SIZE;
  warp = thread / WARP_SIZE;
  lane = thread % WARP_SIZE;
  // The last loop iteration could have been partial, i.e. not taken by all
  // threads. The threads that weren't included need an extra subtraction to
  // make the value warp uniform.
  if (Unroll == 1 && nHunksAhead > 0) nHunksAhead -= nWarps;
  // Rotate warps so the warp which got the least work here will be warp 0.
  // This effectively assigns: warp = (warp-nHunks+nWarps)%nWarps;
  warp = -nHunksAhead;
  thread = warp * WARP_SIZE + lane;
}

template <typename RedFn, typename SrcPtrFn, typename IntBytes, int MultimemSrcs, int MinSrcs, int MaxSrcs,
          int PreOpSrcs, int Unroll, int BytePerPack>
__device__ __forceinline__ void loadSources(const RedFn& redFn, const SrcPtrFn& srcPtrFn, IntBytes& globalOffset,
                                            uintptr_t* minSrcs, BytePack<BytePerPack> buff[MaxSrcs + !MaxSrcs][Unroll],
                                            int nSrcs) {
#pragma unroll Unroll
  for (int s = 0; s < MinSrcs; s++) {
#pragma unroll Unroll
    for (int u = 0; u < Unroll; u++) {
      if (s < MultimemSrcs) {
        buff[s][u] = applyLoadMultimem<RedFn, BytePerPack>(redFn, minSrcs[s]);
      } else {
        buff[s][u] = ld_volatile_global<BytePerPack>(minSrcs[s]);
      }
      minSrcs[s] += WARP_SIZE * BytePerPack;
    }
  }
  for (int s = MinSrcs; (MinSrcs < MaxSrcs) && (s < MaxSrcs) && (s < nSrcs); s++) {
    uintptr_t src = cvta_to_global(srcPtrFn(s)) + globalOffset;
#pragma unroll Unroll
    for (int u = 0; u < Unroll; u++) {
      buff[s][u] = ld_volatile_global<BytePerPack>(src);
      src += WARP_SIZE * BytePerPack;
    }
  }
}

template <typename RedFn, typename DstPtrFn, typename IntBytes, int MultimemDsts, int MinSrcs, int MaxSrcs, int MinDsts,
          int MaxDsts, int PreOpSrcs, int Unroll, int BytePerPack>
__device__ __forceinline__ void reduceAndStore(RedFn redFn, BytePack<BytePerPack> buff[MaxSrcs + !MaxSrcs][Unroll],
                                               uintptr_t* minDsts, bool postOp, int nDsts, DstPtrFn const& dstPtrFn,
                                               IntBytes tailThreadBytesBehind, int nSrcs) {
  for (int s = 0; s < MinSrcs; s++) {
#pragma unroll Unroll
    for (int u = 0; u < Unroll; u++) {
      if (s < PreOpSrcs) buff[s][u] = applyPreOp(redFn, buff[s][u]);
      if (s > 0) buff[0][u] = applyReduce(redFn, buff[0][u], buff[s][u]);
    }
  }
  for (int s = MinSrcs; (MinSrcs < MaxSrcs) && (s < MaxSrcs) && (s < nSrcs); s++) {
#pragma unroll Unroll
    for (int u = 0; u < Unroll; u++) {
      if (s < PreOpSrcs) buff[s][u] = applyPreOp(redFn, buff[s][u]);
      buff[0][u] = applyReduce(redFn, buff[0][u], buff[s][u]);
    }
  }
  if (postOp) {
#pragma unroll Unroll
    for (int u = 0; u < Unroll; u++) buff[0][u] = applyPostOp(redFn, buff[0][u]);
  }

#pragma unroll Unroll
  for (int d = 0; d < MinDsts; d++) {
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_condition]
    if (d < MultimemDsts) {
#pragma unroll Unroll
      // coverity[dead_error_begin]
      for (int u = 0; u < Unroll; u++) {
        multimem_st_global(minDsts[d], buff[0][u]);
        minDsts[d] += WARP_SIZE * BytePerPack;
      }
    } else {
      stGlobalHunk<Unroll, BytePerPack>(minDsts[d], buff[0]);
      minDsts[d] += Unroll * WARP_SIZE * BytePerPack;
    }
  }
  for (int d = MinDsts; (MinDsts < MaxDsts) && (d < MaxDsts) && (d < nDsts); d++) {
    stGlobalHunk<Unroll, BytePerPack>(cvta_to_global(dstPtrFn(d)) + tailThreadBytesBehind, buff[0]);
  }
}

template <typename RedFn, typename T, int Unroll, int BytePerPack, int MultimemSrcs, int MinSrcs, int MaxSrcs,
          int MultimemDsts, int MinDsts, int MaxDsts, int PreOpSrcs, typename IntBytes, typename SrcPtrFn,
          typename DstPtrFn>
__device__ __forceinline__ static void reduceCopyPacksPipelined(int nThreads, int& thread, uint64_t redArg, bool postOp,
                                                                int nSrcs, SrcPtrFn const& srcPtrFn, int nDsts,
                                                                DstPtrFn const& dstPtrFn, IntBytes& nBytesBehind,
                                                                IntBytes& nBytesAhead) {
  static_assert(std::is_signed<IntBytes>::value, "IntBytes must be a signed integral type.");
  static_assert(MinSrcs <= MaxSrcs, "MinSrcs must be less than or equal to MaxSrcs.");
  // if (BytePerPack == 0) __trap();

  // A hunk is the amount of contiguous data a warp consumes per loop iteration
  // assuming all threads partake.
  constexpr int BytePerHunk = Unroll * WARP_SIZE * BytePerPack;
  int nWarps = nThreads / WARP_SIZE;
  int warp = thread / WARP_SIZE;
  int lane = thread % WARP_SIZE;

  // This thread's initial position.
  IntBytes threadBytesBehind = nBytesBehind + (warp * BytePerHunk + lane * BytePerPack);
  IntBytes threadBytesAhead = nBytesAhead - (warp * BytePerHunk + lane * BytePerPack);
  // Number of hunks to be consumed over all warps.
  IntBytes nHunksAhead = nBytesAhead / (BytePerHunk + !BytePerHunk);
  // Advance collective position.
  nBytesBehind += nHunksAhead * BytePerHunk;
  nBytesAhead -= nHunksAhead * BytePerHunk;
  if (Unroll == 1 && BytePerPack <= nBytesAhead) {
    // Only Unroll=1 can do partial hunks (where not all threads partake).
    nHunksAhead += 1;
    nBytesBehind += nBytesAhead - (nBytesAhead % (BytePerPack + !BytePerPack));
    nBytesAhead = nBytesAhead % (BytePerPack + !BytePerPack);
  }
  nHunksAhead -= warp;

  RedFn redFn(redArg);
  uintptr_t minSrcs[MinSrcs + !MinSrcs];
  uintptr_t minDsts[MinDsts + !MinDsts];
#pragma unroll
  for (int s = 0; s < MinSrcs; s++) {
    minSrcs[s] = cvta_to_global(srcPtrFn(s)) + threadBytesBehind;
  }

#pragma unroll
  for (int d = 0; d < MinDsts; d++) {
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    minDsts[d] = cvta_to_global(dstPtrFn(d)) + threadBytesBehind;
  }
  BytePack<BytePerPack> acc1[MaxSrcs + !MaxSrcs][Unroll];
  BytePack<BytePerPack> acc2[MaxSrcs + !MaxSrcs][Unroll];
  bool tailProcess = false;
  IntBytes tailThreadBytesBehind;
  // We dictate loop termination condition according to whether partial hunks
  // can be handled or not.
  while (Unroll == 1 ? (BytePerPack <= threadBytesAhead) : (0 < nHunksAhead)) {
    // load sources into acc1
    loadSources<RedFn, SrcPtrFn, IntBytes, MultimemSrcs, MinSrcs, MaxSrcs, PreOpSrcs, Unroll, BytePerPack>(
      redFn, srcPtrFn, threadBytesBehind, minSrcs, acc1, nSrcs);

    if (tailProcess) {
      reduceAndStore<RedFn, DstPtrFn, IntBytes, MultimemDsts, MinSrcs, MaxSrcs, MinDsts, MaxDsts, PreOpSrcs, Unroll,
                     BytePerPack>(redFn, acc2, minDsts, postOp, nDsts, dstPtrFn, tailThreadBytesBehind, nSrcs);

#pragma unroll
      for (int d = 0; d < MinDsts; d++) {
        minDsts[d] += (nWarps - 1) * BytePerHunk;
      }
    }

#pragma unroll
    for (int s = 0; s < MinSrcs; s++) {
      minSrcs[s] += (nWarps - 1) * BytePerHunk;
    }
    threadBytesAhead -= nWarps * BytePerHunk;
    nHunksAhead -= nWarps;
    tailProcess = Unroll == 1 ? (BytePerPack <= threadBytesAhead) : (0 < nHunksAhead);

    tailThreadBytesBehind = threadBytesBehind;
    threadBytesBehind += nWarps * BytePerHunk;
    if (tailProcess) {
      loadSources<RedFn, SrcPtrFn, IntBytes, MultimemSrcs, MinSrcs, MaxSrcs, PreOpSrcs, Unroll, BytePerPack>(
        redFn, srcPtrFn, threadBytesBehind, minSrcs, acc2, nSrcs);
    }
    reduceAndStore<RedFn, DstPtrFn, IntBytes, MultimemDsts, MinSrcs, MaxSrcs, MinDsts, MaxDsts, PreOpSrcs, Unroll,
                   BytePerPack>(redFn, acc1, minDsts, postOp, nDsts, dstPtrFn, tailThreadBytesBehind, nSrcs);

    if (tailProcess) {
#pragma unroll
      for (int d = 0; d < MinDsts; d++) {
        minDsts[d] += (nWarps - 1) * BytePerHunk;
      }
#pragma unroll
      for (int s = 0; s < MinSrcs; s++) {
        minSrcs[s] += (nWarps - 1) * BytePerHunk;
      }
      tailThreadBytesBehind = threadBytesBehind;
      threadBytesBehind += nWarps * BytePerHunk;
      threadBytesAhead -= nWarps * BytePerHunk;
      nHunksAhead -= nWarps;
    }
  }

  if (tailProcess) {
    reduceAndStore<RedFn, DstPtrFn, IntBytes, MultimemDsts, MinSrcs, MaxSrcs, MinDsts, MaxDsts, PreOpSrcs, Unroll,
                   BytePerPack>(redFn, acc2, minDsts, postOp, nDsts, dstPtrFn, tailThreadBytesBehind, nSrcs);
  }
  nWarps = nThreads / WARP_SIZE;
  warp = thread / WARP_SIZE;
  lane = thread % WARP_SIZE;
  // The last loop iteration could have been partial, i.e. not taken by all
  // threads. The threads that weren't included need an extra subtraction to
  // make the value warp uniform.
  if (Unroll == 1 && nHunksAhead > 0) nHunksAhead -= nWarps;
  // Rotate warps so the warp which got the least work here will be warp 0.
  // This effectively assigns: warp = (warp-nHunks+nWarps)%nWarps;
  warp = -nHunksAhead;
  thread = warp * WARP_SIZE + lane;
}

template <typename RedFn, typename T, int Unroll, int BytePerPack, int MultimemSrcs, int MinSrcs, int MaxSrcs,
          int MultimemDsts, int MinDsts, int MaxDsts, int PreOpSrcs, typename IntBytes, typename SrcPtrFn,
          typename DstPtrFn, typename AccPtrFn>
__device__ __forceinline__ void reduceCopyPacksWithBias(int nThreads, int& thread, uint64_t redArg, bool postOp,
                                                        int nSrcs, SrcPtrFn const& srcPtrFn, int nDsts,
                                                        DstPtrFn const& dstPtrFn, IntBytes& nBytesBehind,
                                                        IntBytes& nBytesAhead, AccPtrFn const& accPtrFn) {
  static_assert(std::is_signed<IntBytes>::value, "IntBytes must be a signed integral type.");
  // if (BytePerPack == 0) __trap();

  // A hunk is the amount of contiguous data a warp consumes per loop iteration
  // assuming all threads partake.
  constexpr int BytePerHunk = Unroll * WARP_SIZE * BytePerPack;
  int nWarps = nThreads / WARP_SIZE;
  int warp = thread / WARP_SIZE;
  int lane = thread % WARP_SIZE;

  // This thread's initial position.
  IntBytes threadBytesBehind = nBytesBehind + (warp * BytePerHunk + lane * BytePerPack);
  IntBytes threadBytesAhead = nBytesAhead - (warp * BytePerHunk + lane * BytePerPack);
  // Number of hunks to be consumed over all warps.
  IntBytes nHunksAhead = nBytesAhead / (BytePerHunk + !BytePerHunk);
  // Advance collective position.
  nBytesBehind += nHunksAhead * BytePerHunk;
  nBytesAhead -= nHunksAhead * BytePerHunk;
  if (Unroll == 1 && BytePerPack <= nBytesAhead) {
    // Only Unroll=1 can do partial hunks (where not all threads partake).
    nHunksAhead += 1;
    nBytesBehind += nBytesAhead - (nBytesAhead % (BytePerPack + !BytePerPack));
    nBytesAhead = nBytesAhead % (BytePerPack + !BytePerPack);
  }
  nHunksAhead -= warp;

  RedFn redFn(redArg);
  uintptr_t minSrcs[MinSrcs + !MinSrcs];
  uintptr_t minDsts[MinDsts + !MinDsts];
  uintptr_t accPtr = cvta_to_global(accPtrFn()) + threadBytesBehind;
  BytePack<BytePerPack> bias[Unroll];

#pragma unroll
  for (int s = 0; s < MinSrcs; s++) {
    minSrcs[s] = cvta_to_global(srcPtrFn(s)) + threadBytesBehind;
  }

#pragma unroll
  for (int d = 0; d < MinDsts; d++) {
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    minDsts[d] = cvta_to_global(dstPtrFn(d)) + threadBytesBehind;
  }

  // We dictate loop termination condition according to whether partial hunks
  // can be handled or not.
  while (Unroll == 1 ? (BytePerPack <= threadBytesAhead) : (0 < nHunksAhead)) {
    BytePack<BytePerPack> acc[Unroll];

    // minSrcs[0] cannot be nullptr so we always process it
    {
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        if (0 < MultimemSrcs) {
          // applyLoadMultimem uses relaxed semantics for same reason we use volatile below.
          acc[u] = applyLoadMultimem<RedFn, BytePerPack>(redFn, minSrcs[0]);
        } else {
          // Use volatile loads in case credits are polled for with volatile (instead of acquire).
          acc[u] = ld_volatile_global<BytePerPack>(minSrcs[0]);
            // coverity[dead_error_condition]
          bias[u] = ld_volatile_global<BytePerPack>(accPtr);
          accPtr += WARP_SIZE * BytePerPack;
          if (0 < PreOpSrcs) acc[u] = applyPreOp(redFn, acc[u]);
        }
        minSrcs[0] += WARP_SIZE * BytePerPack;
      }
    }

#pragma unroll Unroll
    for (int s = 1; s < MinSrcs; s++) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_begin]
      BytePack<BytePerPack> tmp[Unroll];
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        if (s < MultimemSrcs) {
          // applyLoadMultimem uses relaxed semantics for same reason we use volatile below.
          // coverity[dead_error_line]
          tmp[u] = applyLoadMultimem<RedFn, BytePerPack>(redFn, minSrcs[s]);
        } else {
          // Use volatile loads in case credits are polled for with volatile (instead of acquire).
          tmp[u] = ld_volatile_global<BytePerPack>(minSrcs[s]);
        }
        minSrcs[s] += WARP_SIZE * BytePerPack;
      }
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        // coverity[dead_error_line]
        if (s < PreOpSrcs) tmp[u] = applyPreOp(redFn, tmp[u]);
        acc[u] = applyReduce(redFn, acc[u], tmp[u]);
      }
    }

    for (int s = MinSrcs; (MinSrcs < MaxSrcs) && (s < MaxSrcs) && (s < nSrcs); s++) {
      uintptr_t src = cvta_to_global(srcPtrFn(s)) + threadBytesBehind;
      BytePack<BytePerPack> tmp[Unroll];
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        // Use volatile loads in case credits are polled for with volatile (instead of acquire).
        tmp[u] = ld_volatile_global<BytePerPack>(src);
        src += WARP_SIZE * BytePerPack;
      }
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        if (s < PreOpSrcs) tmp[u] = applyPreOp(redFn, tmp[u]);
        acc[u] = applyReduce(redFn, acc[u], tmp[u]);
      }
    }

    if (postOp) {
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) acc[u] = applyPostOp(redFn, acc[u]);
    }

#pragma unroll Unroll
    for (int d = 0; d < MinDsts; d++) {
#pragma unroll Unroll
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_begin]
      for (int u = 0; u < Unroll; u++) {
        // coverity[dead_error_condition]
        if (d < MultimemDsts) {
          multimem_st_global(minDsts[d], acc[u]);
        } else {
          if (d == 0) st_global<BytePerPack>(minDsts[d], applyReduce(redFn, acc[u], bias[u]));
          else st_global<BytePerPack>(minDsts[d], acc[u]);
        }
        minDsts[d] += WARP_SIZE * BytePerPack;
      }
    }
    for (int d = MinDsts; (MinDsts < MaxDsts) && (d < MaxDsts) && (d < nDsts); d++) {
      uintptr_t dstPtr = cvta_to_global(dstPtrFn(d));
      uintptr_t dst = dstPtr + threadBytesBehind;
#pragma unroll Unroll
      for (int u = 0; u < Unroll; u++) {
        st_global<BytePerPack>(dst, acc[u]);
        dst += WARP_SIZE * BytePerPack;
      }
    }

    nWarps = nThreads / WARP_SIZE;
#pragma unroll
    for (int s = 0; s < MinSrcs; s++) {
      minSrcs[s] += (nWarps - 1) * BytePerHunk;
    }
#pragma unroll
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    for (int d = 0; d < MinDsts; d++) {
      minDsts[d] += (nWarps - 1) * BytePerHunk;
    }
    accPtr += (nWarps - 1) * BytePerHunk;
    threadBytesBehind += nWarps * BytePerHunk;
    threadBytesAhead -= nWarps * BytePerHunk;
    nHunksAhead -= nWarps;
  }

  nWarps = nThreads / WARP_SIZE;
  warp = thread / WARP_SIZE;
  lane = thread % WARP_SIZE;
  // The last loop iteration could have been partial, i.e. not taken by all
  // threads. The threads that weren't included need an extra subtraction to
  // make the value warp uniform.
  if (Unroll == 1 && nHunksAhead > 0) nHunksAhead -= nWarps;
  // Rotate warps so the warp which got the least work here will be warp 0.
  // This effectively assigns: warp = (warp-nHunks+nWarps)%nWarps;
  warp = -nHunksAhead;
  thread = warp * WARP_SIZE + lane;
}

// System scope is required for peer visibility; non-temporal keeps remote data out of local caches.
static constexpr CachePolicy kRcclTdmPolicy = createCachePolicy(TemporalHint::NT, MemScope::SYS);

#include "tdm/tdmReduce.h"

template <int Unroll, int useAcc, typename RedFn, typename T, int MultimemSrcs, int MinSrcs, int MaxSrcs,
          int MultimemDsts, int MinDsts, int MaxDsts, int PreOpSrcs, typename IntBytes, int Pipeline,
          int EnableTdmReduce = 0, typename SrcPtrFn, typename DstPtrFn, typename AccPtrFn>
__device__ __forceinline__ void reduceCopy(int thread, int nThreads, uint64_t redArg, bool postOp, int nSrcs,
                                           SrcPtrFn const& srcPtrFn, int nDsts, DstPtrFn const& dstPtrFn,
                                           IntBytes nElts, AccPtrFn const& accPtrFn) {
  static_assert(MultimemSrcs <= MinSrcs && MultimemDsts <= MinDsts,
                "Multimem pointers cannot exceed respective Min values.");
  // int nWarps = nThreads/WARP_SIZE;
  // int warp = thread/WARP_SIZE;
  // If a multimem src is present then our biggest pack size is limited to what
  // is supported for this redfn/type.
  constexpr int BigPackSize = (MultimemSrcs == 0) ? 16 : LoadMultimem_BigPackSize<RedFn>::BigPackSize;

  if (MaxDsts == 0) return;
  if (MinDsts == 0 && nDsts == 0) return;

  IntBytes nBytesBehind = 0;
  IntBytes nBytesAhead = nElts * sizeof(T);
  // bool useAcc = accPtrFn() != nullptr;
  // For Dword or larger reads or writes, the two LSBs of the byte-address are ignored, thus forcing Dword
  // alignment.
  constexpr int AlignedPathPackSize = 4;
  constexpr int NativeScalarUnroll = Unroll * (16 / sizeof(T)) / 2;
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  // Larger pack loops make LLVM register allocation scale pathologically on gfx1250.
  // Limit the helper's work quantum; its outer loop still consumes all requested bytes.
  constexpr int ScalarUnroll = (useAcc && NativeScalarUnroll > 64) ? 64 : NativeScalarUnroll;
  constexpr int CopyUnroll = ScalarUnroll * 2 / (16 / sizeof(T));
#else
  constexpr int ScalarUnroll = NativeScalarUnroll;
  constexpr int CopyUnroll = Unroll;
#endif
  static_assert(useAcc || ScalarUnroll == NativeScalarUnroll,
                "ScalarUnroll must remain unchanged when the bias path is disabled.");
  static_assert(useAcc || CopyUnroll == Unroll,
                "CopyUnroll must remain unchanged when the bias path is disabled.");
  static_assert(CopyUnroll * (16 / sizeof(T)) / 2 == ScalarUnroll,
                "CopyUnroll must reproduce ScalarUnroll.");

#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  // gfx1250 pure copy path (one source, one destination, no accumulator): size-adaptive hunks (see the
  // tail passes below). Reductions are not gated in: they show no gain from the passes and the extra
  // instantiations would grow the device code by about 50%.
  constexpr bool kTailLadder = !useAcc && !Pipeline && MinSrcs == 1 && MaxSrcs == 1 && MinDsts == 1 && MaxDsts == 1;
#else
  constexpr bool kTailLadder = false;
#endif
  if NCCL_IF_CONSTEXPR (BigPackSize > sizeof(T)) {
    // Check that all pointers are AlignedPathPackSize aligned.
    // nSrcs/nDsts never exceed WARP_SIZE, so one check per lane covers all pointers.
    int lane = thread % WARP_SIZE;
    bool aligned = true;
    if (lane < nSrcs) aligned &= 0 == cvta_to_global(srcPtrFn(lane)) % AlignedPathPackSize;
    if (lane < nDsts) aligned &= 0 == cvta_to_global(dstPtrFn(lane)) % AlignedPathPackSize;
    if constexpr (useAcc) aligned &= 0 == cvta_to_global(accPtrFn()) % AlignedPathPackSize;
    aligned = !(__any(!aligned));
    if (aligned) {
#if TDM_SUPPORTED && ENABLE_TDM_SIMPLE
      if constexpr (EnableTdmReduce && !useAcc && !Pipeline && MultimemSrcs == 0 && MultimemDsts == 0) {
        if (canUseTdmReduce<RedFn, PreOpSrcs>(thread, nThreads, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn,
                                              nBytesAhead)) {
          reduceCopyTdm<RedFn, T, MaxSrcs, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn,
                                                               nDsts, dstPtrFn, /*&*/ nBytesBehind,
                                                               /*&*/ nBytesAhead);
          if (nBytesAhead == 0) return;
        }
      }
#endif
#if defined(__gfx90a__)
      if constexpr (useAcc)
        reduceCopyPacksWithBias<RedFn, T, ((MinSrcs > 1) ? 2 : Unroll), BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs,
                                MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
          nThreads, thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, nBytesBehind, nBytesAhead, accPtrFn);
      else if constexpr (Pipeline)
        reduceCopyPacksPipelined<RedFn, T, ((MinSrcs > 1) ? 2 : Unroll), BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs,
                                 MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
          nThreads, thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, nBytesBehind, nBytesAhead);
      else
        reduceCopyPacks<RedFn, T, ((MinSrcs > 1) ? 2 : Unroll), BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs,
                        MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(nThreads, thread, redArg, postOp, nSrcs, srcPtrFn,
                                                                   nDsts, dstPtrFn, nBytesBehind, nBytesAhead);
#else
      if constexpr (useAcc)
        reduceCopyPacksWithBias<RedFn, T, CopyUnroll*((MinSrcs == 1 && MinDsts == 1) ? 2 : 1), BigPackSize,
                                MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
          nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind,
          /*&*/ nBytesAhead, accPtrFn);
      else if constexpr (Pipeline)
        reduceCopyPacksPipelined<RedFn, T, CopyUnroll*((MinSrcs == 1 && MinDsts == 1) ? 2 : 1), BigPackSize,
                                 MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
          nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind,
          /*&*/ nBytesAhead);
      else if constexpr (!kTailLadder) {
        reduceCopyPacks<RedFn, T, CopyUnroll*((MinSrcs == 1 && MinDsts == 1) ? 2 : 1), BigPackSize, MultimemSrcs,
                        MinSrcs, MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
          nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind,
          /*&*/ nBytesAhead);
      } else {
        // Main pass, gated like the tail passes below (see kTailLadder).
        constexpr int MainUnroll = CopyUnroll * ((MinSrcs == 1 && MinDsts == 1) ? 2 : 1);
        if (nBytesAhead >= (IntBytes)(nThreads / WARP_SIZE) * (MainUnroll * WARP_SIZE * BigPackSize)) {
          reduceCopyPacks<RedFn, T, MainUnroll, BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts, MinDsts,
                          MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts,
                                              dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead);
        }
      }
#endif
      if (nBytesAhead == 0) return;

#if defined(__gfx1250__) || defined(__gfx1250_strict__)
      if constexpr (kTailLadder) {
        // Descending hunk sizes below the main pass. A pass runs only if every worker warp gets at
        // least one hunk, so small copies are spread over all warps (one round) instead of one warp
        // doing a whole 32 KiB hunk, and the remainder shrinks to a few latency-bound rounds instead
        // of one 512 B round per warp.
        int const nWarps = nThreads / WARP_SIZE;
        auto tailPass = [&](auto unrollC) {
          constexpr int U = decltype(unrollC)::value;
          if (nBytesAhead >= (IntBytes)nWarps * (U * WARP_SIZE * BigPackSize)) {
            reduceCopyPacks<RedFn, T, U, BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts, MinDsts, MaxDsts,
                            PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn,
                                       /*&*/ nBytesBehind, /*&*/ nBytesAhead);
          }
        };
        tailPass(std::integral_constant<int, 16>{});
        tailPass(std::integral_constant<int, 8>{});
        tailPass(std::integral_constant<int, 4>{});
        tailPass(std::integral_constant<int, 2>{});
        if (nBytesAhead == 0) return;
      }
#endif

      if constexpr (useAcc)
        reduceCopyPacksWithBias<RedFn, T, /*Unroll=*/1, BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts,
                                MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn,
                                                             nDsts, dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead,
                                                             accPtrFn);
      else if constexpr (Pipeline)
        reduceCopyPacksPipelined<RedFn, T, /*Unroll=*/1, BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts,
                                 MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn,
                                                              nDsts, dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead);
      else
        reduceCopyPacks<RedFn, T, /*Unroll=*/1, BigPackSize, MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts, MinDsts,
                        MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn,
                                            /*&*/ nBytesBehind, /*&*/ nBytesAhead);

      if (nBytesAhead == 0) return;
    }
  }

/*
 * For gfx90a,
 * Before we had `Unroll/2*(16/sizeof(T))/2`, which does not work with unroll=1
 * as unroll=1; `Unroll/2` = 0, which results in the above expression to 0, and is not supported
 * This was reformulated to `(Unroll*4 + sizeof(T) - 1)/sizeof(T)`
 *
 * Before: `Unroll/2*(16/sizeof(T))/2`
 *         sizeof(T)
 * unroll  1   2   4   8
 *   4     16  8   4   2
 *   2     8   4   2   1
 *   1     0   0   0   0
 *
 * After: `(Unroll*4 + sizeof(T) - 1)/sizeof(T)`
 *         sizeof(T)
 * unroll  1   2   4   8
 *   4     16  8   4   2
 *   2     8   4   2   1
 *   1     4   2   1   1
 */
#if defined(__gfx90a__)
  if (MinSrcs > 1) {
    if constexpr (useAcc)
      reduceCopyPacksWithBias<RedFn, T, (Unroll * 4 + sizeof(T) - 1) / sizeof(T), sizeof(T), MultimemSrcs, MinSrcs,
                              MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
        nThreads, thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, nBytesBehind, nBytesAhead, accPtrFn);
    else if constexpr (Pipeline)
      reduceCopyPacksPipelined<RedFn, T, (Unroll * 4 + sizeof(T) - 1) / sizeof(T), sizeof(T), MultimemSrcs, MinSrcs,
                               MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
        nThreads, thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, nBytesBehind, nBytesAhead);
    else
      reduceCopyPacks<RedFn, T, (Unroll * 4 + sizeof(T) - 1) / sizeof(T), sizeof(T), MultimemSrcs, MinSrcs, MaxSrcs,
                      MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(nThreads, thread, redArg, postOp, nSrcs, srcPtrFn,
                                                                 nDsts, dstPtrFn, nBytesBehind, nBytesAhead);
  } else {
    if constexpr (useAcc)
      reduceCopyPacksWithBias<RedFn, T, Unroll * (16 / sizeof(T)) / 2, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs,
                              MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg,
                                                                                  postOp, nSrcs, srcPtrFn, nDsts,
                                                                                  dstPtrFn, /*&*/ nBytesBehind,
                                                                                  /*&*/ nBytesAhead, accPtrFn);
    else if constexpr (Pipeline)
      reduceCopyPacksPipelined<RedFn, T, Unroll * (16 / sizeof(T)) / 2, /*BytePerPack=*/sizeof(T), MultimemSrcs,
                               MinSrcs, MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
        nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind,
        /*&*/ nBytesAhead);
    else
      reduceCopyPacks<RedFn, T, Unroll * (16 / sizeof(T)) / 2, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs,
                      MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs,
                                                                          srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind,
                                                                          /*&*/ nBytesAhead);
  }
#else
  if constexpr (useAcc)
    reduceCopyPacksWithBias<RedFn, T, ScalarUnroll, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs,
                            MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp,
                                                                                nSrcs, srcPtrFn, nDsts, dstPtrFn,
                                                                                /*&*/ nBytesBehind, /*&*/ nBytesAhead,
                                                                                accPtrFn);
  else if constexpr (Pipeline)
    reduceCopyPacksPipelined<RedFn, T, ScalarUnroll, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs, MaxSrcs,
                             MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
      nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead);
  else
    reduceCopyPacks<RedFn, T, ScalarUnroll, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts,
                    MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts,
                                                dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead);

#endif
  if (nBytesAhead == 0) return;

  if constexpr (useAcc)
    reduceCopyPacksWithBias<RedFn, T, /*Unroll=*/1, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs, MaxSrcs,
                            MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs,
                                                                       srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind,
                                                                       /*&*/ nBytesAhead, accPtrFn);
  else if constexpr (Pipeline)
    reduceCopyPacksPipelined<RedFn, T, /*Unroll=*/1, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs, MaxSrcs,
                             MultimemDsts, MinDsts, MaxDsts, PreOpSrcs>(
      nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts, dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead);
  else
    reduceCopyPacks<RedFn, T, /*Unroll=*/1, /*BytePerPack=*/sizeof(T), MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts,
                    MinDsts, MaxDsts, PreOpSrcs>(nThreads, /*&*/ thread, redArg, postOp, nSrcs, srcPtrFn, nDsts,
                                                 dstPtrFn, /*&*/ nBytesBehind, /*&*/ nBytesAhead);
}

#if TDM_SUPPORTED && ENABLE_TDM_SIMPLE
// Does this slice qualify for the TDM mover? Pure gating, no side effects.
template <int useAcc, typename RedFn, typename T, int MultimemSrcs, int MultimemDsts, int PreOpSrcs, int Pipeline,
          typename IntBytes>
__device__ __forceinline__ bool canUseTdm(int thread, int nThreads, bool postOp, int nSrcs, void** srcPtrs,
                                          int nDsts, void** dstPtrs, IntBytes nElts) {
  // No multimem, accumulation or pipelining, and PreOp only when it is the identity.
  if (MultimemSrcs || MultimemDsts || useAcc || Pipeline) return false;
  if (PreOpSrcs && !Apply_PreOp<RedFn, 1>::IsIdentity) return false;
  if (!ncclShmem.comm.tdmSimpleEnable) return false;

  // One source, one or two destinations, no postOp.
  if (nSrcs != 1 || (nDsts != 1 && nDsts != 2) || postOp) return false;

  // Every global address must reach the mover's direct path.
  if (srcPtrs[0] == nullptr || ((uintptr_t)srcPtrs[0] & (RCCL_TDM_ALIGN - 1))) return false;
  for (int dst = 0; dst < nDsts; dst++) {
    if (dstPtrs[dst] == nullptr || ((uintptr_t)dstPtrs[dst] & (RCCL_TDM_ALIGN - 1))) return false;
  }

  // The team entry point takes block warp indices, and the tensor op needs a converged wave.
  int base = threadIdx.x - thread;
  return ((base | nThreads) & (WARP_SIZE - 1)) == 0;
}
#endif

template <int useAcc, typename RedFn, typename T, int MultimemSrcs, int MultimemDsts, int PreOpSrcs, int Pipeline,
          typename IntBytes>
__device__ __forceinline__ bool tryTdmCopy(int thread, int nThreads, bool postOp, int nSrcs, void** srcPtrs,
                                           int nDsts, void** dstPtrs, IntBytes nElts) {
#if TDM_SUPPORTED && ENABLE_TDM_SIMPLE
  if (!canUseTdm<useAcc, RedFn, T, MultimemSrcs, MultimemDsts, PreOpSrcs, Pipeline>(
        thread, nThreads, postOp, nSrcs, srcPtrs, nDsts, dstPtrs, nElts))
    return false;

  static_assert(RCCL_TDM_STAGE_BYTES_PER_WARP >= tdm::MIN_COPY_LDS_BYTES, "TDM staging below the copy's minimum");
  // WARP_SIZE is a compile-time power of two, so these exact divisions compile to shifts.
  uint32_t w0 = (threadIdx.x - thread) / WARP_SIZE, w1 = w0 + nThreads / WARP_SIZE;
  size_t bytes = (size_t)nElts * sizeof(T);
  for (int dst = 0; dst < nDsts; dst++) {
    tdm::tdmCopyByTeam<kRcclTdmPolicy>(dstPtrs[dst], srcPtrs[0], bytes, ncclTdmStageForWarp(w0),
                                       (size_t)(w1 - w0) * RCCL_TDM_STAGE_BYTES_PER_WARP, w0, w1);
  }
  return true;
#else
  return false;
#endif
}

template <int Unroll, int useAcc, typename RedFn, typename T, int MultimemSrcs, int MinSrcs, int MaxSrcs,
          int MultimemDsts, int MinDsts, int MaxDsts, int PreOpSrcs, int Pipeline = 0, int EnableTdmReduce = 0,
          typename IntBytes>
__device__ __forceinline__ void reduceCopy(int thread, int nThreads, uint64_t redArg, bool postOp, int nSrcs,
                                           void** srcPtrs, int nDsts, void** dstPtrs, IntBytes nElts,
                                           void* accPtr = nullptr) {
  if ((!EnableTdmReduce || !tdmReduceTakesCopy(nDsts)) &&
      tryTdmCopy<useAcc, RedFn, T, MultimemSrcs, MultimemDsts, PreOpSrcs, Pipeline>(thread, nThreads, postOp, nSrcs,
                                                                                     srcPtrs, nDsts, dstPtrs, nElts))
    return;
  reduceCopy<Unroll, useAcc, RedFn, T, MultimemSrcs, MinSrcs, MaxSrcs, MultimemDsts, MinDsts, MaxDsts, PreOpSrcs,
             IntBytes, Pipeline, EnableTdmReduce>(
    thread, nThreads, redArg, postOp, nSrcs, [=] __device__(int i) { return srcPtrs[i]; }, nDsts,
    [=] __device__(int i) { return dstPtrs[i]; }, nElts, [=] __device__() { return accPtr; });
}

#endif // COMMON_KERNEL_H_