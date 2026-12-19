/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "nccl_device.h"
#if defined(__HIP_PLATFORM_AMD__)
#include "symmetric/kernel.h"
#include "symmetric/symk.h"
#include "symmetric/hier.h"
#else
#include "kernel.cuh"
#include "symk.cuh"
#include "hier.cuh"
#endif
#include <stdio.h>

template <int BytePerPack, int UnrollPacks, int UnrollPeers, typename T, bool EnableTma, typename Red>
static __device__ __forceinline__ void allreduceDeep(ncclSymkArgsHandler const& handler, int tn, int t, bool waitNeeded,
                                                     ncclLsaBarrierSession<ncclCoopCta>& bar, Red red,
                                                     ncclSymPtr<char> input, ncclSymPtr<char> output, int32_t nIters) {
  using Pack = BytePack<BytePerPack>;
  using Acc = typename Red::EltType;
  using AccPack = BytePack<BytePerPack * sizeof(Acc) / sizeof(T)>;

  int wn = tn / WARP_SIZE;
  int w = t / WARP_SIZE;
  int lane = t % WARP_SIZE;
  int const& rank = handler.comm.rank;
  int const& nRanks = handler.comm.nRanks;

  ncclSymPtr<Pack> inpPacks = (ncclSymPtr<Pack>)input + intptr_t(w) * UnrollPacks * WARP_SIZE +
                              (
#if NCCL_SYMK_ASYNC_TILE
                                EnableTma ? 0 :
#endif
                                            lane);

  ncclSymPtr<Pack> outPacks = (ncclSymPtr<Pack>)output + intptr_t(w) * UnrollPacks * WARP_SIZE +
                              (
#if NCCL_SYMK_ASYNC_TILE
                                EnableTma ? 0 :
#endif
                                            lane);
  ncclSymkWorldPointerGetter<Pack> inpPeer(inpPacks, handler.comm);
  ncclSymkWorldPointerGetter<Pack> outPeer(outPacks, handler.comm);

  Pack acc0[UnrollPacks];

#if NCCL_SYMK_ASYNC_TILE
  int lw = threadIdx.x / WARP_SIZE;
  using tmaSmemStruct_t = tmaSmemStruct<Pack, UnrollPacks, UnrollPeers>;
  tmaSmemStruct_t* tmaSmem = ncclSymkTileSmem<tmaSmemStruct_t>(lw);
  constexpr size_t tilePack = UnrollPacks * WARP_SIZE;
  constexpr size_t tileSize = tilePack * BytePerPack;
  size_t tmaSize = 0;

  if NCCL_IF_CONSTEXPR (EnableTma) {
    ncclSymkTileBarInit(&tmaSmem->bar, /*arrivers=*/WARP_SIZE, lane);
  }
#endif

  nIters -= w;
  if (0 < nIters) {
#if NCCL_SYMK_ASYNC_TILE
    if NCCL_IF_CONSTEXPR (EnableTma) {
      ncclSymkTileLoad(tmaSmem->buff[0], inpPeer(rank), tileSize, tmaSmem->bar, tmaSize, lane);
    } else
#endif
    {
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < UnrollPacks; u++) {
        acc0[u] = inpPeer(rank)[u * WARP_SIZE];
      }
    }
  }

  if (waitNeeded) bar.wait(ncclCoopCta(), cuda::memory_order_acquire);

  if (0 < nIters) {
    while (true) {
      AccPack acc1[UnrollPacks];
      int r = rank;
      if (++r == nRanks) r = 0;
      {
        Pack tmp1[UnrollPacks];
#if NCCL_SYMK_ASYNC_TILE
        if NCCL_IF_CONSTEXPR (EnableTma) {
          ncclSymkTileLoad(tmaSmem->buff[1], inpPeer(r), tileSize, tmaSmem->bar, tmaSize, lane);
          ncclSymkTileLoadWait</*Arrivers=*/WARP_SIZE>(tmaSmem->bar, tmaSize, lane);
        } else
#endif
        {
          NVCC_PRAGMA_UNROLL_AUTO
          for (int u = 0; u < UnrollPacks; u++) {
            tmp1[u] = inpPeer(r)[u * WARP_SIZE];
          }
        }
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPacks; u++) {
#if NCCL_SYMK_ASYNC_TILE
          if NCCL_IF_CONSTEXPR (EnableTma) {
            acc0[u] = tmaSmem->buff[0][lane + WARP_SIZE * u];
            tmp1[u] = tmaSmem->buff[1][lane + WARP_SIZE * u];
          }
#endif
          acc1[u] = applyReduce(red, applyCast<T, Acc>(acc0[u]), applyCast<T, Acc>(tmp1[u]));
        }
      }

      if (++r == nRanks) r = 0;

      int dr = 2;
      NVCC_PRAGMA_UNROLL(2)
      for (int partial = 0; partial <= 1; partial++) {
        NVCC_PRAGMA_UNROLL_DISABLED
        for (int i = 0; partial ? i < 1 : (dr + UnrollPeers <= nRanks); partial ? i++ : (dr += UnrollPeers)) {
          if (partial && dr == nRanks) break;

          Pack tmp1[UnrollPeers][UnrollPacks];
#if NCCL_SYMK_ASYNC_TILE
          if NCCL_IF_CONSTEXPR (EnableTma) {
            // The next batch reloads these same tiles, so hold until every lane has
            // finished reducing out of them.
            __syncwarp();
          }
#endif

          NVCC_PRAGMA_UNROLL_AUTO
          for (int ur = 0; ur < UnrollPeers - partial; ur++) {
            if (partial && ur != 0 && dr + ur == nRanks) break;
#if NCCL_SYMK_ASYNC_TILE
            if NCCL_IF_CONSTEXPR (EnableTma) {
              ncclSymkTileLoad(tmaSmem->buff[ur], inpPeer(r), tileSize, tmaSmem->bar, tmaSize, lane);
            } else
#endif
            {
              NVCC_PRAGMA_UNROLL(UnrollPacks)
              for (int u = 0; u < UnrollPacks; u++) {
                tmp1[ur][u] = inpPeer(r)[u * WARP_SIZE];
              }
            }
            if (++r == nRanks) r = 0;
          }
#if NCCL_SYMK_ASYNC_TILE
          if NCCL_IF_CONSTEXPR (EnableTma) {
            ncclSymkTileLoadWait</*Arrivers=*/WARP_SIZE>(tmaSmem->bar, tmaSize, lane);
          }
#endif
          NVCC_PRAGMA_UNROLL_AUTO
          for (int ur = 0; ur < UnrollPeers - partial; ur++) {
            if (partial && ur != 0 && dr + ur == nRanks) break;
            NVCC_PRAGMA_UNROLL(UnrollPacks)
            for (int u = 0; u < UnrollPacks; u++) {
#if NCCL_SYMK_ASYNC_TILE
              if NCCL_IF_CONSTEXPR (EnableTma) {
                tmp1[ur][u] = tmaSmem->buff[ur][lane + WARP_SIZE * u];
              }
#endif
              acc1[u] = applyReduce(red, acc1[u], applyCast<T, Acc>(tmp1[ur][u]));
            }
          }
        }
      }

      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < UnrollPacks; u++) {
#if NCCL_SYMK_ASYNC_TILE
        if NCCL_IF_CONSTEXPR (EnableTma) {
          tmaSmem->buff[0][lane + WARP_SIZE * u] = applyCast<Acc, T>(acc1[u]);
        } else
#endif
        {
          acc0[u] = applyCast<Acc, T>(acc1[u]);
        }
      }

#if NCCL_SYMK_ASYNC_TILE
      if NCCL_IF_CONSTEXPR (EnableTma) {
        // Publish the lanes' reduced tile to the engine that is about to read it.
        ncclSymkTileFenceSmem();
      }
#endif

      dr = 0;
      r = rank;
      NVCC_PRAGMA_UNROLL(2)
      for (int partial = 0; partial <= 1; partial++) {
        NVCC_PRAGMA_UNROLL_DISABLED
        for (int i = 0; partial ? i < 1 : (dr + UnrollPeers <= nRanks); partial ? i++ : (dr += UnrollPeers)) {
          NVCC_PRAGMA_UNROLL_AUTO
          for (int ur = 0; ur < UnrollPeers - partial; ur++) {
            if (partial && dr + ur == nRanks) break;
#if NCCL_SYMK_ASYNC_TILE
            if NCCL_IF_CONSTEXPR (EnableTma) {
              ncclSymkTileStore(outPeer(r), tmaSmem->buff[0], tileSize, lane);
            } else
#endif
            {
              NVCC_PRAGMA_UNROLL(UnrollPacks)
              for (int u = 0; u < UnrollPacks; u++) {
                outPeer(r)[u * WARP_SIZE] = acc0[u];
              }
            }
            if (++r == nRanks) r = 0;
          }
        }
      }
#if NCCL_SYMK_ASYNC_TILE
      if NCCL_IF_CONSTEXPR (EnableTma) {
        // Drain every peer's store before the next iteration refills the tile.
        ncclSymkTileStoreWait(lane);
        __syncwarp();
      }
#endif

      inpPacks += intptr_t(wn) * UnrollPacks * WARP_SIZE;
      outPacks += intptr_t(wn) * UnrollPacks * WARP_SIZE;
      inpPeer.advance(intptr_t(wn) * UnrollPacks * WARP_SIZE);
      outPeer.advance(intptr_t(wn) * UnrollPacks * WARP_SIZE);
      nIters -= wn;
      if (nIters <= 0) break;

#if NCCL_SYMK_ASYNC_TILE
      // Load data for next iteration.
      if NCCL_IF_CONSTEXPR (EnableTma) {
        ncclSymkTileLoad(tmaSmem->buff[0], inpPeer(rank), tileSize, tmaSmem->bar, tmaSize, lane);
      } else
#endif
      {
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPacks; u++) {
          acc0[u] = inpPeer(rank)[u * WARP_SIZE];
        }
      }
    }
  }
}

template <int UnrollPeers, typename Red, typename T>
static __device__ __forceinline__ void allreduceEnds(ncclSymkArgsHandler const& handler, int tn, int t, Red red,
                                                     ncclSymPtr<T> input, ncclSymPtr<T> output, size_t nElts,
                                                     uint32_t nPreElts, size_t nSufElts) {
  using Acc = typename Red::EltType;

  int const& rank = handler.comm.rank;
  int const& nRanks = handler.comm.nRanks;

  ncclSymPtr<BytePack<sizeof(T)>> inpPacks = (ncclSymPtr<BytePack<sizeof(T)>>)input;
  ncclSymPtr<BytePack<sizeof(T)>> outPacks = (ncclSymPtr<BytePack<sizeof(T)>>)output;
  ncclSymkWorldPointerGetter<BytePack<sizeof(T)>> inpPeer(inpPacks, handler.comm);
  ncclSymkWorldPointerGetter<BytePack<sizeof(T)>> outPeer(outPacks, handler.comm);

  NVCC_PRAGMA_UNROLL_DISABLED
  for (size_t i = t; i < nPreElts + nSufElts; i += tn) {
    size_t elt = i < nPreElts ? i : nElts - nSufElts - nPreElts + i;
    BytePack<sizeof(T)> acc0 = inpPeer(rank)[elt];
    BytePack<sizeof(Acc)> acc1;
    BytePack<sizeof(T)> tmp[UnrollPeers];
    int dr = 1;
    int r = rank + 1;
    if (nRanks == r) r = 0;
    bool first = true;

    NVCC_PRAGMA_UNROLL(2)
    for (int partial = 0; partial <= 1; partial++) {
      NVCC_PRAGMA_UNROLL_DISABLED
      for (int j = 0; partial ? j < 1 : (dr + UnrollPeers <= nRanks); partial ? j++ : (dr += UnrollPeers)) {
        if (partial && dr == nRanks) break;

        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPeers - partial; u++) {
          if (partial && u != 0 && dr + u == nRanks) break;
          tmp[u] = inpPeer(r)[elt];
          r += 1;
          if (r == nRanks) r = 0;
        }
        if (first) {
          first = false;
          acc1 = applyCast<T, Acc>(acc0);
        }
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPeers - partial; u++) {
          if (partial && u != 0 && dr + u == nRanks) break;
          acc1 = applyReduce(red, acc1, applyCast<T, Acc>(tmp[u]));
        }
      }
    }

    acc0 = applyCast<Acc, T>(acc1);
    dr = 0;
    r = rank;
    NVCC_PRAGMA_UNROLL(2)
    for (int partial = 0; partial <= 1; partial++) {
      NVCC_PRAGMA_UNROLL_DISABLED
      for (int j = 0; partial ? j < 1 : (dr + UnrollPeers <= nRanks); partial ? j++ : (dr += UnrollPeers)) {
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPeers - partial; u++) {
          if (partial && dr + u == nRanks) break;
          outPeer(r)[elt] = acc0;
          r += 1;
          if (r == nRanks) r = 0;
        }
      }
    }
  }
}

template <typename Red, typename T, bool EnableTma>
static __device__ void allreduce(ncclSymkArgsHandler const& handler, int tn, int t, int nBlocks, bool waitNeeded,
                                 ncclLsaBarrierSession<ncclCoopCta>& bar, Red red, ncclSymPtr<T> input,
                                 ncclSymPtr<T> output, size_t nElts) {
  int const& nRanks = handler.comm.nRanks;
  size_t nBytes = nElts * sizeof(T);

#if defined(__gfx950__)
  // Engage on a floor instead of trimming, so the partial final wave is kept rather than handed to
  // the per-element tail. A floor of one warp per block cost 8% at 512 KB, two gained 8% at 1 MB.
  constexpr int MinEngagedWarpPerBlock = 2;
  uint32_t const chunkFloor = uint32_t(MinEngagedWarpPerBlock * nRanks * nBlocks) / ncclSymkMinWarpsPerBlock;
#else
  int const& nRanks_rcp32 = handler.nRanks_rcp32;
  uint32_t nBlocks_rcp32 = nccl::utility::idivRcp32_upto64(nBlocks);
  uint32_t nRanks_nBlocks_rcp32 = nccl::utility::imulRcp32(nRanks, nRanks_rcp32, nBlocks, nBlocks_rcp32);
  uint32_t const chunkFloor = 1;
#endif

  // True only where the deep loop really stages through a TDM engine.
  constexpr bool AsyncTile = ncclSymkAsyncTile && EnableTma;

  uint32_t nPreBytes = (16u - input.offset) % 16u;
  nPreBytes = min((size_t)nPreBytes, nBytes);
  uintptr_t cursor = nPreBytes;

  if ((input.offset - output.offset) % 16 == 0) {
#if defined(__gfx950__)
    // Dropping to one pack cuts BytePerChunk to a quarter, which a 64-wide wavefront needs to keep
    // iterations per warp in range at 8 MB. One pack per peer also lets UnrollPeers batch them all.
    constexpr int UnrollPacksPlain = 1, UnrollPeers = 8;
#else
    constexpr int UnrollPacksPlain = ncclSymkUnrollPacks, UnrollPeers = 2;
#endif
    constexpr int BytePerPack = ncclSymkBytePerPack,
                  UnrollPacks = AsyncTile ? ncclSymkDeepUnrollPacks(sizeof(T)) : UnrollPacksPlain;

    // Derived from UnrollPacks so the two cannot disagree: a chunk wider than what allreduceDeep()
    // reduces would leave the difference unreduced.
    constexpr int BytePerChunk = ncclSymkGetBytesPerChunk(ncclSymkMinWarpsPerBlock, UnrollPacks);
    uint32_t chunks = (nBytes - cursor) / BytePerChunk;
#if !defined(__gfx950__)
    chunks -= imodFast32(chunks, nRanks * nBlocks, nRanks_nBlocks_rcp32);
#endif
    if (chunks >= chunkFloor) {
      uintptr_t cursorAfter = cursor + uintptr_t(chunks) * BytePerChunk;
      allreduceDeep<BytePerPack, UnrollPacks, UnrollPeers, T, EnableTma>(handler, tn, t, waitNeeded, bar, red,
                                                                         (ncclSymPtr<char>)input + cursor,
                                                                         (ncclSymPtr<char>)output + cursor,
                                                                         chunks * ncclSymkMinWarpsPerBlock);
      cursor = cursorAfter;
      waitNeeded = false;
    }
  }

  if (sizeof(T) == 4 || (sizeof(T) < 4 && (input.offset - output.offset) % 4 == 0)) {
#if defined(__gfx950__)
    // Only reached by 16-byte misaligned buffers, since the tier above shares this chunk size.
    constexpr int UnrollPeers = 8;
#else
    constexpr int UnrollPeers = 4;
#endif
    constexpr int BytePerPack = 4, UnrollPacks = 4;
    constexpr int BytePerChunk = ncclSymkMinWarpsPerBlock * UnrollPacks * WARP_SIZE * BytePerPack;
    uint32_t chunks = (nBytes - cursor) / BytePerChunk;
#if !defined(__gfx950__)
    chunks -= imodFast32(chunks, nRanks * nBlocks, nRanks_nBlocks_rcp32);
#endif
    if (chunks >= chunkFloor) {
      uintptr_t cursorAfter = cursor + uintptr_t(chunks) * BytePerChunk;
      allreduceDeep<(sizeof(T) <= BytePerPack ? BytePerPack : 0), UnrollPacks, UnrollPeers, T, /*EnableTma*/ false>(
        handler, tn, t, waitNeeded, bar, red, (ncclSymPtr<char>)input + cursor, (ncclSymPtr<char>)output + cursor,
        chunks * ncclSymkMinWarpsPerBlock);
      cursor = cursorAfter;
      waitNeeded = false;
    }
  }

  if (waitNeeded) bar.wait(ncclCoopCta(), cuda::memory_order_acquire);

  constexpr int UnrollPeers = 8;
  size_t nSufElts = (nBytes - cursor) / sizeof(T);
  allreduceEnds<UnrollPeers>(handler, tn, t, red, input, output, nElts, nPreBytes / sizeof(T), nSufElts);
}

template <bool EnableProfiler, template <typename> typename Red, typename T, bool EnableTma>
__device__ __forceinline__ void ncclSymkRun_AllReduce_RSxLD_AGxST_impl(ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  ncclLsaBarrierSession<ncclCoopCta> bar{ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x};

  Red<typename ncclSymkAccumType<Red, T, /*nvls=*/false>::Type> red(handler.devWork->redOpArg);

  int const& rank = handler.comm.rank;
  int const& nRanks = handler.comm.nRanks;

  bar.arrive(ncclCoopCta(), cuda::memory_order_relaxed);
  if NCCL_IF_CONSTEXPR (EnableProfiler) {
    // Finish the opening barrier here so AFTER_OPEN marks the end of the peer sync.
    // Same barrier ops as the default variant (which fuses the wait into allreduce),
    // so the two stay barrier-compatible when peers disagree on profiling.
    bar.wait(ncclCoopCta(), cuda::memory_order_acquire);
    ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);
  }

  bool waitNeeded = !EnableProfiler;
  handler.forEachWork<T>([&] __device__(int block, int nBlocks, size_t nElts, size_t nAllElts, ncclSymPtr<T> input,
                                        ncclSymPtr<T> output, uint64_t /*redOpArg*/) {
        // Threads numbered globally such that we round robin warps by rank then block.
    int gt = flattenIx(threadIdx.x % WARP_SIZE, WARP_SIZE, rank, nRanks, block, nBlocks, threadIdx.x / WARP_SIZE,
                       blockDim.x / WARP_SIZE);
    int gtn = nRanks * nBlocks * blockDim.x;

    allreduce<decltype(red), T, EnableTma>(handler, gtn, gt, nBlocks, waitNeeded, bar, red, input, output, nElts);

    waitNeeded = false;
  });

  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);
  bar.sync(ncclCoopCta(), cuda::memory_order_release);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_RSxLD_AGxST(ncclSymkDevWorkArgs const* args) {
  ncclSymkRun_AllReduce_RSxLD_AGxST_impl<EnableProfiler, Red, T, /*EnableTma=*/false>(args);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_RSxTmaLD_AGxTmaST(ncclSymkDevWorkArgs const* args) {
  ncclSymkRun_AllReduce_RSxLD_AGxST_impl<EnableProfiler, Red, T, /*EnableTma=*/true>(args);
}

// The rounds of the hierarchical AllReduce: the message splits into one piece per rank, a block's share of the
// message maps to the same share of every piece, and each round takes up to roundElts of it. runRound gets
// (input, outLocal, outLsa, pieceElts, lo, nElts, round, aligned). The elements past the last whole pack per
// rank go last, unless tail is false. Returns the block's round count.
template <typename T, typename Red, typename RoundFn>
static __device__ __forceinline__ uint64_t arHierRounds(ncclSymkArgsHandler& handler, Red red, size_t roundElts,
                                        RoundFn runRound, bool tail = true) {
  constexpr size_t PackElts = ncclSymkBytePerPack / sizeof(T);
  int const& rank = handler.comm.rank;
  int const& nRanks = handler.comm.nRanks;
  uint16_t workLo, workHi;
  size_t indexLo, indexHi;
  handler.getWorkRange<T>(blockIdx.x, workLo, indexLo, workHi, indexHi);
  uint64_t round = 0;
  NVCC_PRAGMA_UNROLL_DISABLED
  for (int w = workLo; w <= workHi; w++) {
    ncclSymkDevWork const& dw = handler.devWork[w];
    ncclSymPtr<T> input(dw.inputWin, dw.inputOff);
    ncclSymPtr<T> output(dw.outputWin, dw.outputOff);
    T* outLocal = output.localPtr();
    ncclLsaPointerGetter<T> outLsa(output);
    size_t const nElts = dw.nElts;
    size_t const pieceElts = nElts / nRanks / PackElts * PackElts;
    size_t lo = w > workLo ? 0 : indexLo;
    size_t hi = w < workHi ? nElts : indexHi;
    bool ownsEnd = hi == nElts;
    lo = min(lo / nRanks / PackElts * PackElts, pieceElts);
    hi = min(hi / nRanks / PackElts * PackElts, pieceElts);
    bool aligned = (dw.inputOff | dw.outputOff) % ncclSymkBytePerPack == 0;

    NVCC_PRAGMA_UNROLL_DISABLED
    for (; lo < hi; lo += roundElts, round++) {
      runRound(input, outLocal, outLsa, pieceElts, lo, int(min(roundElts, hi - lo)), round, aligned);
    }

    // Each tail element is read and written by one rank only, so this is safe in place.
    if (tail && ownsEnd) {
      allreduceEnds</*UnrollPeers=*/8>(handler, nRanks * blockDim.x, rank * blockDim.x + threadIdx.x, red, input,
                                       output, nElts, /*nPreElts=*/0, /*nSufElts=*/nElts - nRanks * pieceElts);
    }
  }
  return round;
}

// Splits the block's warps between NRoles concurrent roles by weight, the loads and stores each role does per element
// (ncclSymkHierWarpCounts), and sets this warp's role.
template <int NRoles, int Rest>
static __device__ __forceinline__ void arHierSplitWarps(int const (&weight)[NRoles], int& roleId,
                                                        ncclCoopWarpSpan& role) {
  int count[NRoles];
  ncclSymkHierWarpCounts(blockDim.x / WARP_SIZE, NRoles, weight, Rest, count);
  int const warp = threadIdx.x / WARP_SIZE;
  int first = 0, n = 0;
  NVCC_PRAGMA_UNROLL(NRoles)
  for (int i = 0; i < NRoles; i++) {
    if (warp < first + count[i]) {
      roleId = i;
      n = count[i];
      break;
    }
    first += count[i];
  }
  role = ncclCoopWarpSpan(first, n, roleId);
}

// Opens a hierarchical AllReduce launch. Call it after the setup: setup done after the barrier needs more registers.
template <bool EnableProfiler>
static __device__ __forceinline__ void arHierOpen(ncclSymkDevWorkArgs const* args,
                                                  ncclLsaBarrierSession<ncclCoopCta>& bar) {
  ncclCoopNamedBarrierInit();
  bar.sync(ncclCoopCta(), cuda::memory_order_acquire);
  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);
}

// LSA rank of the node allgather's destination d: our node peers, then our package peers.
static __device__ __forceinline__ int arHierAgPeerLsa(ncclDevComm const& comm, ncclTeam nodeX, ncclTeam pkg, int d) {
  int const nNodePeers = nodeX.nRanks - 1;
  return d < nNodePeers ? hierCopyLsa(comm, nodeX, 1 + d) : hierCopyLsa(comm, pkg, 1 + d - nNodePeers);
}

// Three-level AllReduce over nodes of packages: reduce-scatter within each node, AllReduce across the nodes on each
// rail (the ranks with our place in their node), then allgather within each node. Every load stays in our package;
// everything crossing packages is a store. A rank handles only the pieces of its own place in a package; its package
// peers handle the rest. Each phase has two roles; with the pipeline they run concurrently on their own warps, each on
// its own round, and without it every warp takes both in turn.
template <bool EnableProfiler, typename T, typename Red>
static __device__ __forceinline__ uint64_t arHierThreeLevel(ncclSymkDevWorkArgs const* args,
                                                            ncclSymkArgsHandler& handler,
                                                            ncclLsaBarrierSession<ncclCoopCta>& bar, Red red,
                                                            uint64_t* flags, uint64_t seq) {
  size_t const chunkBytes = args->kcomm.hierChunkSize;
  ncclDevComm const& comm = handler.comm;

  int const& rank = comm.rank;
  ncclTeam lsa = ncclTeamLsa(comm);
  // Our package, our counterparts on our node's packages, and our counterparts on every node.
  ncclTeam pkg = ncclTeamInnerFactor(lsa, args->kcomm.hierScaleInSize);
  ncclTeam nodeX = ncclTeamOuterFactor(ncclTeamInnerFactor(lsa, args->kcomm.hierNodeSize), pkg.nRanks);
  ncclTeam rail = ncclTeamOuterFactor(lsa, args->kcomm.hierNodeSize);
  int const nGroups = lsa.nRanks / pkg.nRanks;
  int const nNodes = rail.nRanks;
  int const nNodePeers = nodeX.nRanks - 1;
  int const nRailPeers = nNodes - 1;
  int const nFwd = pkg.nRanks - 1;
  int const nOut = nNodePeers + nFwd;
  ncclSymkHierThreeLevelFlagLayout const fl = ncclSymkHierThreeLevelFlags(nGroups, nodeX.nRanks);
  ncclDevResourceHandle slotsBuf = args->kcomm.hierSlotsBuf;
  ncclDevResourceHandle flagsBuf = args->kcomm.hierFlagsBuf;

  int const nWarps = blockDim.x / WARP_SIZE;
  bool const pipeline = args->kcomm.hierPipeline && nWarps >= 2;
  int roleId = 0;
  ncclCoopWarpSpan role(0, nWarps, 0);

  int const P = pkg.nRanks;
  if (pipeline) {
    arHierSplitWarps<2, /*Rest=*/1>({(P + 1) * nNodePeers * nNodes, (P + nNodePeers) * nNodes}, roleId, role);
  }
  arHierOpen<EnableProfiler>(args, bar);
  uint64_t const nRounds = arHierRounds<T>(
    handler, red, chunkBytes / sizeof(T),
    [&] __device__(ncclSymPtr<T> input, T* outLocal, ncclLsaPointerGetter<T>&, size_t pieceElts, size_t lo, int n,
                   uint64_t round, bool aligned) {
      uint64_t const done = seq + round + 1;
      bool const leader = role.thread_rank() == 0;
      if (!pipeline || roleId == 0) {
        // Node reduce-scatter into the owners' slots. A slot set is reused every other round.
        if (round >= 2) {
          if (leader) hierWaitFlags(comm, flags + fl.nodeCredit, nNodePeers, seq + round - 1);
          role.sync();
        }
        hierReduceSend<T>(comm, pkg, nodeX, rail, red, role, input + lo, pieceElts, slotsBuf, round, n, chunkBytes,
                          aligned);
        role.sync();
        if (leader) hierRaise</*Up=*/true>(comm, nodeX, flagsBuf, nGroups, fl.nodeReady, done);
      }
      if (!pipeline || roleId == 1) {
        // Node sums of every rail's piece in our column, into our output.
        char const* slots = hierSlotsLsa(comm, slotsBuf, nGroups, comm.lsaRank, round, chunkBytes);
        if (leader) hierWaitFlags(comm, flags + fl.nodeReady, nNodePeers, done);
        role.sync();
        hierReduceFinish</*PostOp=*/false, T>(comm, pkg, nodeX, rail, red, role, input + lo, pieceElts, slots,
                                              outLocal + rank * pieceElts + lo, n, chunkBytes, aligned);
        role.sync();
        if (leader) hierRaise</*Up=*/false>(comm, nodeX, flagsBuf, nGroups, fl.nodeCredit, done);
      }
    },
    /*tail=*/false);
  // The next phase's warps read what this one's other role wrote to our output. The phases don't overlap so each gets
  // the whole slot budget; overlapping them per round splits the slots between node and rail traffic and is slower.
  ncclCoopCta().sync();

  // On one node the node sums are already the result.
  if (nRailPeers > 0) {
    if (pipeline) arHierSplitWarps<2, /*Rest=*/1>({2 * nRailPeers, 1 + 3 * nRailPeers}, roleId, role);
    arHierRounds<T>(
      handler, red, chunkBytes / sizeof(T),
      [&] __device__(ncclSymPtr<T>, T* outLocal, ncclLsaPointerGetter<T>& outLsa, size_t pieceElts, size_t lo, int n,
                     uint64_t round, bool aligned) {
        uint64_t const done = seq + round + 1;
        bool const leader = role.thread_rank() == 0;
        size_t const myOff = rank * pieceElts + lo;
        if (!pipeline || roleId == 0) {
          // Rail reduce-scatter of our node sums into the owners' rail slots.
          if (round >= 2) {
            if (leader) hierWaitFlags(comm, flags + fl.railCredit, nRailPeers, seq + round - 1);
            role.sync();
          }
          hierRailSend<T>(comm, nodeX, rail, red, role, outLocal + myOff, pieceElts, slotsBuf, round, n, chunkBytes,
                          aligned);
          role.sync();
          if (leader) hierRaise</*Up=*/true>(comm, rail, flagsBuf, nGroups, fl.railReady, done);
        }
        if (!pipeline || roleId == 1) {
          // Finish our piece, then store it to our rail peers.
          char const* slots = hierSlotsLsa(comm, slotsBuf, nGroups, comm.lsaRank, round, chunkBytes);
          if (leader) hierWaitFlags(comm, flags + fl.railReady, nRailPeers, done);
          role.sync();
          hierRailReduce<T>(nodeX, rail, red, role, slots, outLocal + myOff, n, chunkBytes, aligned);
          role.sync();
          if (leader) hierRaise</*Up=*/false>(comm, rail, flagsBuf, nGroups, fl.railCredit, done);
          hierStoreToTeam<T>(comm, rail, red, role, outLsa, outLocal, myOff, n, aligned);
          role.sync();
          if (leader) hierRaise</*Up=*/true>(comm, rail, flagsBuf, nGroups, fl.railAgReady, done);
        }
      },
      /*tail=*/false);
    ncclCoopCta().sync();
  }

  if (pipeline) {
    arHierSplitWarps<2, /*Rest=*/1>({2 * nOut, 2 * nRailPeers * nOut + 2 * nNodePeers * nNodes * nFwd}, roleId, role);
  }
  arHierRounds<T>(
    handler, red, chunkBytes / sizeof(T),
    [&] __device__(ncclSymPtr<T>, T* outLocal, ncclLsaPointerGetter<T>& outLsa, size_t pieceElts, size_t lo, int n,
                   uint64_t round, bool aligned) {
      uint64_t const done = seq + round + 1;
      bool const leader = role.thread_rank() == 0;
      if (!pipeline || roleId == 0) {
        // Node allgather of our finished piece, to our node and package peers.
        size_t const myOff = rank * pieceElts + lo;
        hierCopyBatch<T>(
          role, red, /*nBatch=*/nOut, n, aligned,
          /*getDst=*/[&] __device__(int d) -> T* { return outLsa(arHierAgPeerLsa(comm, nodeX, pkg, d)) + myOff; },
          /*getSrc=*/[&] __device__(int) -> T* { return outLocal + myOff; });
        role.sync();
        if (leader) hierRaise</*Up=*/true>(comm, nodeX, flagsBuf, nGroups, fl.nodeAgOwn, done);
      }
      if (!pipeline || roleId == 1) {
        // Relay the pieces our rail peers finished to our node and package peers, then the pieces our node peers got
        // from their rail peers to our package peers.
        if (leader) hierWaitFlags(comm, flags + fl.railAgReady, nRailPeers, done);
        role.sync();
        hierCopyBatch<T>(
          role, red, /*nBatch=*/nRailPeers * nOut, n, aligned,
          /*getDst=*/
          [&] __device__(int b) -> T* {
            return outLsa(arHierAgPeerLsa(comm, nodeX, pkg, b % nOut)) +
                   hierPeerPieceOff(comm, rail, b / nOut, pieceElts, lo);
          },
          /*getSrc=*/
          [&] __device__(int b) -> T* { return outLocal + hierPeerPieceOff(comm, rail, b / nOut, pieceElts, lo); });
        role.sync();
        if (leader) {
          if (nRailPeers > 0) hierRaise</*Up=*/true>(comm, nodeX, flagsBuf, nGroups, fl.nodeAgRail, done);
          hierWaitFlags(comm, flags + fl.nodeAgOwn, nNodePeers, done);
          if (nRailPeers > 0) hierWaitFlags(comm, flags + fl.nodeAgRail, nNodePeers, done);
        }
        role.sync();
        auto nodeOff = [&] __device__(int p) -> size_t {
          return ncclSymkHierOwner(rank, rail, nodeX, p % nNodes, hierPeerDown(nodeX, p / nNodes)) * pieceElts + lo;
        };
        hierCopyBatch<T>(
          role, red, /*nBatch=*/nNodePeers * nNodes * nFwd, n, aligned,
          /*getDst=*/
          [&] __device__(int b) -> T* { return outLsa(hierCopyLsa(comm, pkg, 1 + b % nFwd)) + nodeOff(b / nFwd); },
          /*getSrc=*/[&] __device__(int b) -> T* { return outLocal + nodeOff(b / nFwd); });
      }
    },
    /*tail=*/true);
  return nRounds;
}

// Two-level AllReduce: the hierarchical ReduceScatter's send and finish over one piece per rank, then
// ST each reduced piece to the other packages and forward it within the package. When pipelined, sender,
// finisher and forwarder warps run concurrently, each on its own round.
template <bool EnableProfiler, typename T, typename Red>
static __device__ __forceinline__ uint64_t arHierTwoLevel(ncclSymkDevWorkArgs const* args,
                                                          ncclSymkArgsHandler& handler,
                                                          ncclLsaBarrierSession<ncclCoopCta>& bar, Red red,
                                                          uint64_t* flags, uint64_t seq) {
  size_t const chunkBytes = args->kcomm.hierChunkSize;
  ncclDevComm const& comm = handler.comm;

  int const& rank = comm.rank;
  ncclTeam lsa = ncclTeamLsa(comm);
  ncclTeam scaleIn = ncclTeamInnerFactor(lsa, args->kcomm.hierScaleInSize);
  ncclTeam scaleUp = ncclTeamOuterFactor(lsa, args->kcomm.hierScaleInSize);
  int nPeers = scaleUp.nRanks - 1;
  ncclDevResourceHandle slotsBuf = args->kcomm.hierSlotsBuf;
  ncclDevResourceHandle flagsBuf = args->kcomm.hierFlagsBuf;
  uint64_t* ready = flags;
  uint64_t* credit = flags + scaleUp.nRanks;
  uint64_t* agReady = flags + 2 * scaleUp.nRanks;

  int nFwd = scaleIn.nRanks - 1;

  // Without the pipeline every warp takes the three roles in turn.
  bool pipeline = args->kcomm.hierPipeline;
  int nWarps = blockDim.x / WARP_SIZE;
  int roleId = 0;
  ncclCoopWarpSpan role(0, nWarps, 0);
  if (pipeline) {
    int sendW = (scaleIn.nRanks + 1) * nPeers;
    int finishW = 2 * (scaleIn.nRanks + scaleUp.nRanks) - 1;
    int fwdW = scaleIn.nRanks * nPeers;
    arHierSplitWarps<3, /*Rest=*/1>({sendW, finishW, fwdW}, roleId, role);
  }
  bool leader = role.thread_rank() == 0;

  arHierOpen<EnableProfiler>(args, bar);
  return arHierRounds<T>(
    handler, red, chunkBytes / sizeof(T),
    [&] __device__(ncclSymPtr<T> input, T* outLocal, ncclLsaPointerGetter<T>& outLsa, size_t pieceElts, size_t lo,
                   int n, uint64_t round, bool aligned) {
      uint64_t const done = seq + round + 1;
      size_t const myOff = rank * pieceElts + lo;
      if (!pipeline || roleId == 0) {
        // Scale-in reduce-scatter into the owners' slots. A slot set is reused every other round.
        if (round >= 2) {
          if (leader) hierWaitFlags(comm, credit, nPeers, seq + round - 1);
          role.sync();
        }
        hierReduceSend<T>(comm, scaleIn, scaleUp, hierNoRail(), red, role, input + lo, pieceElts, slotsBuf, round, n,
                          chunkBytes, aligned);
        role.sync();
        if (leader) hierRaiseUp(comm, scaleUp, flagsBuf, /*base=*/0, done);
      }
      if (!pipeline || roleId == 1) {
        // Scale-up reduce-scatter into our output, then store our piece to our counterparts and package peers.
        char const* slots = hierSlots(comm, scaleUp, slotsBuf, scaleUp.rank, round, chunkBytes);
        if (leader) hierWaitFlags(comm, ready, nPeers, done);
        role.sync();
        hierReduceFinish</*PostOp=*/true, T>(comm, scaleIn, scaleUp, hierNoRail(), red, role, input + lo, pieceElts,
                                             slots, outLocal + myOff, n, chunkBytes, aligned);
        role.sync();
        if (leader) hierRaiseDown(comm, scaleUp, flagsBuf, /*base=*/scaleUp.nRanks, done);
        hierStoreToTeam<T>(comm, scaleUp, red, role, outLsa, outLocal, myOff, n, aligned);
        role.sync();
        if (leader) hierRaiseUp(comm, scaleUp, flagsBuf, /*base=*/2 * scaleUp.nRanks, done);
        hierStoreToTeam<T>(comm, scaleIn, red, role, outLsa, outLocal, myOff, n, aligned);
      }
      if (!pipeline || roleId == 2) {
        // Scale-in allgather of our counterparts' pieces once they land.
        if (leader) hierWaitFlags(comm, agReady, nPeers, done);
        role.sync();
        hierCopyBatch<T>(
          role, red, /*nBatch=*/nPeers * nFwd, n, aligned,
          /*getDst=*/
          [&] __device__(int b) -> T* {
            return outLsa(hierCopyLsa(comm, scaleIn, 1 + b % nFwd)) +
                   hierPeerPieceOff(comm, scaleUp, b / nFwd, pieceElts, lo);
          },
          /*getSrc=*/
          [&] __device__(int b) -> T* { return outLocal + hierPeerPieceOff(comm, scaleUp, b / nFwd, pieceElts, lo); });
      }
    });
}

// One launch of the hierarchical AllReduce over Levels levels: package, node and rail (3), or package and every other
// package (2). Each block's round count in its flag row carries over between the hierarchical kernels' launches.
template <int Levels, bool EnableProfiler, template <typename> typename Red, typename T>
static __device__ __forceinline__ void arHierRun(ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  ncclDevComm const& comm = handler.comm;
  ncclLsaBarrierSession<ncclCoopCta> bar{ncclCoopCta(), comm, ncclTeamTagLsa(), blockIdx.x};
  Red<typename ncclSymkAccumType<Red, T, /*nvls=*/false>::Type> red(handler.devWork->redOpArg);
  int const nGroups = ncclTeamLsa(comm).nRanks / args->kcomm.hierScaleInSize;
  uint64_t* flags = (uint64_t*)ncclGetResourceBufferLocalPointer(comm, args->kcomm.hierFlagsBuf) +
                    blockIdx.x * ncclSymkHierFlagsPerBlock(nGroups);
  uint64_t const seq = flags[nGroups - 1];

  uint64_t nRounds;
  if NCCL_IF_CONSTEXPR (Levels == 3) {
    nRounds = arHierThreeLevel<EnableProfiler, T>(args, handler, bar, red, flags, seq);
  } else {
    nRounds = arHierTwoLevel<EnableProfiler, T>(args, handler, bar, red, flags, seq);
  }
  if (threadIdx.x == 0) flags[nGroups - 1] = seq + nRounds;

  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);
  bar.sync(ncclCoopCta(), cuda::memory_order_release);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_Hier2LsaLDST(ncclSymkDevWorkArgs const* args) {
  arHierRun</*Levels=*/2, EnableProfiler, Red, T>(args);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_Hier3LsaLDST(ncclSymkDevWorkArgs const* args) {
  arHierRun</*Levels=*/3, EnableProfiler, Red, T>(args);
}

template <typename Red, typename T>
static __device__ void allreduceMultimem(int tn, int t, Red red, T* input, T* output, size_t nElts) {
  uintptr_t inputUptr = reinterpret_cast<uintptr_t>(input);
  uintptr_t outputUptr = reinterpret_cast<uintptr_t>(output);
  size_t nBytes = nElts * sizeof(T);

  constexpr int BytePerPack = LoadMultimem_BigPackSize<Red>::BigPackSize;
  uint32_t nPreBytes = (BytePerPack - inputUptr) % BytePerPack;
  nPreBytes = min((size_t)nPreBytes, nBytes);
  uintptr_t nSufBytes;

  if (alignof(T) == BytePerPack || (inputUptr - outputUptr) % BytePerPack == 0) {
    constexpr int UnrollPacks = 16 * 8 / BytePerPack;
    constexpr int BytePerChunk = UnrollPacks * WARP_SIZE * BytePerPack;
    uintptr_t cursor = nPreBytes;
    int nChunks = (nBytes - cursor) / BytePerChunk;
    uintptr_t cursorAfter = cursor + uintptr_t(nChunks) * BytePerChunk;
    nSufBytes = nBytes - cursorAfter;
    cursor += (t / WARP_SIZE) * UnrollPacks * WARP_SIZE * BytePerPack;
    cursor += (t % WARP_SIZE) * BytePerPack;
    int nIters = nChunks - t / WARP_SIZE;
    NVCC_PRAGMA_UNROLL_DISABLED
    while (0 < nIters) {
      BytePack<BytePerPack> tmp[UnrollPacks];
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < UnrollPacks; u++) {
        tmp[u] = applyLoadMultimem<Red, BytePerPack>(red, inputUptr + cursor + u * WARP_SIZE * BytePerPack);
      }
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < UnrollPacks; u++) {
        multimem_st_global(outputUptr + cursor + u * WARP_SIZE * BytePerPack, tmp[u]);
      }
      cursor += tn * UnrollPacks * BytePerPack;
      nIters -= tn / WARP_SIZE;
    }
  } else {
    nPreBytes = 0;
    nSufBytes = nBytes;
  }

  // Get the prefix+suffix element one at a time.
  NVCC_PRAGMA_UNROLL(4)
  for (uintptr_t i = t * sizeof(T); i < nPreBytes + nSufBytes; i += tn * sizeof(T)) {
    uintptr_t cursor = i < nPreBytes ? i : nBytes - nSufBytes + (i - nPreBytes);
    BytePack<sizeof(T)> val = applyLoadMultimem<Red, sizeof(T)>(red, inputUptr + cursor);
    multimem_st_global(outputUptr + cursor, val);
  }
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_RSxLDMC_AGxSTMC(ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  ncclLsaBarrierSession<ncclCoopCta> bar{ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x, /*multimem=*/true};

  Red<typename ncclSymkAccumType<Red, T, /*nvls=*/true>::Type> red(handler.devWork->redOpArg);

  int const& rank = handler.comm.rank;
  int const& nRanks = handler.comm.nRanks;
  auto const& multimem = handler.comm.lsaMultimem;

  bar.sync(ncclCoopCta(), cuda::memory_order_acquire);
  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);

  handler.forEachWork<T>([&] __device__(int block, int nBlocks, size_t nElts, size_t nAllElts, ncclSymPtr<T> input,
                                        ncclSymPtr<T> output, uint64_t /*redOpArg*/) {
        // Threads numbered globally such that we round robin warps by rank then block.
    int gt = flattenIx(threadIdx.x % WARP_SIZE, WARP_SIZE, rank, nRanks, block, nBlocks, threadIdx.x / WARP_SIZE,
                       blockDim.x / WARP_SIZE);
    int gtn = nRanks * nBlocks * blockDim.x;

    allreduceMultimem(gtn, gt, red, input.multimemPtr(multimem), output.multimemPtr(multimem), nElts);
  });

  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);
  bar.sync(ncclCoopCta(), cuda::memory_order_release);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_AGxLL_R_impl(ncclSymkDevWorkArgs const* args, bool multimem) {
  ncclSymkArgsHandler handler{args};
  ncclLLA2ASession<ncclCoopCta> lla2a(ncclCoopCta(), handler.comm, ncclTeamLsa(handler.comm), handler.lsaLLA2A,
                                      blockIdx.x, ncclSymkMaxThreads, multimem, handler.comm.lsaMultimem);

  int const& rank = handler.comm.rank;
  int const& nRanks = handler.comm.nRanks;
  using Acc = typename ncclSymkAccumType<Red, T, /*nvls=*/false>::Type;
  Red<Acc> red(handler.devWork->redOpArg);

  using Pack = BytePack<8>;
  using AccPack = BytePack<8 * sizeof(Acc) / sizeof(T)>;
  constexpr int EltPerPack = 8 / sizeof(T);

  handler.singleWork<T>([&] __device__(int nElts, int nAllElts, ncclSymPtr<T> inputPtr, ncclSymPtr<T> outputPtr) {
    int nPacks = divUp(nElts, EltPerPack);

    T* input = (T*)inputPtr.localPtr();
    T* output = (T*)outputPtr.localPtr();

    bool packAligned = 8 <= alignof(T) || (nElts * sizeof(T) | (uintptr_t)input | (uintptr_t)output) % 8 == 0;

    ncclCoopCta cta;
    int t = threadIdx.x;
    int tn = blockDim.x;
    // LL fuses the peer sync into the first epoch, so AFTER_OPEN is stamped once, at the
    // first endEpoch below (see ncclDevProfilerPhases in device.h); BEGIN marks the start.
    [[maybe_unused]] bool profilerPhase1Done = false;

    if (__builtin_expect(packAligned, true)) {
      NVCC_PRAGMA_UNROLL_DISABLED
      while (0 < nPacks) {
        if (t < nPacks) {
          int nIterPacks = min(nPacks, tn);
          Pack inp = loadPack<Pack>((Pack*)input, t, nPacks);
          lla2a.bcast(/*slot=*/nIterPacks * rank + t, inp);
          AccPack out = lla2a.template recvReduce</*Unroll=*/8, Pack>(
            /*slotStart=*/t, /*slotCount=*/nRanks, /*slotStride=*/nIterPacks,
            /*eltToAcc=*/[&] __device__(Pack x) -> AccPack { return applyCast<T, Acc>(x); },
            /*reduce=*/[&] __device__(AccPack a, AccPack b) -> AccPack { return applyReduce(red, a, b); });
          storePack((Pack*)output, t, nPacks, applyCast<Acc, T>(out));
        }
        lla2a.endEpoch(cta);
        if NCCL_IF_CONSTEXPR (EnableProfiler) {
          if (!profilerPhase1Done) {
            ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);
            profilerPhase1Done = true;
          }
        }

        input += tn * EltPerPack;
        output += tn * EltPerPack;
        nPacks -= tn;
      }
    } else {
      NVCC_PRAGMA_UNROLL_DISABLED
      while (0 < nElts) {
        if (t * EltPerPack < nElts) {
          int nIterPacks = min(nPacks, tn);
          Pack inp = loadPack<Pack>(input, t * EltPerPack, nElts);
          lla2a.bcast(/*slot=*/nIterPacks * rank + t, inp);
          AccPack out = lla2a.template recvReduce</*Unroll=*/8, Pack>(
            /*slotStart=*/t, /*slotCount=*/nRanks, /*slotStride=*/nIterPacks,
            /*eltToAcc=*/[&] __device__(Pack x) -> AccPack { return applyCast<T, Acc>(x); },
            /*reduce=*/[&] __device__(AccPack a, AccPack b) -> AccPack { return applyReduce(red, a, b); });
          storePack(output, t * EltPerPack, nElts, applyCast<Acc, T>(out));
        }
        lla2a.endEpoch(cta);
        if NCCL_IF_CONSTEXPR (EnableProfiler) {
          if (!profilerPhase1Done) {
            ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);
            profilerPhase1Done = true;
          }
        }

        input += tn * EltPerPack;
        output += tn * EltPerPack;
        nElts -= tn * EltPerPack;
        nPacks -= tn;
      }
    }
    if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);
  });
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_AGxLL_R(ncclSymkDevWorkArgs const* args) {
  ncclSymkRun_AllReduce_AGxLL_R_impl<EnableProfiler, Red, T>(args, /*multimem=*/false);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_AGxLLMC_R(ncclSymkDevWorkArgs const* args) {
  ncclSymkRun_AllReduce_AGxLL_R_impl<EnableProfiler, Red, T>(args, /*multimem=*/true);
}
