/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/
// Modification Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef NCCL_DEVICE_SYMMETRIC_SYMK_H_
#define NCCL_DEVICE_SYMMETRIC_SYMK_H_

#include "sym_kernels.h"
#include "bitops.h"
#include "collectives.h"
#if defined(__HIP_PLATFORM_AMD__)
#include "../work.h"
#else
#include "../work.cuh"
#endif
#include "../common_kernel.h"
#if defined(__HIP_PLATFORM_AMD__)
// [RCCL] common.h and common_kernel.h define __syncwarp() empty for the collective primitives. The
// symmetric TDM paths need HIP's wave fence and barrier, as they had before 2.32.6 added this include.
#undef __syncwarp
#endif
#if !defined(NCCL_OS_WINDOWS)
#include "gin_scratch.h"
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13010
#include <cuda/std/ranges>
#endif

////////////////////////////////////////////////////////////////////////////////
// Async tile staging: NVIDIA TMA and AMD gfx1250 TDM
//
// The deep loops in all_gather/all_reduce/reduce_scatter can move a tile through
// the warp's shared-memory scratch with a DMA engine instead of per-lane vector
// loads. NVIDIA drives that with TMA, gfx1250 with the Tensor Data Mover. The two
// engines disagree on who issues a transfer and on how completion is observed:
//
//                 NVIDIA (sm_100+)               AMD gfx1250
//   issue         one thread; the descriptor     the whole warp; the descriptor
//                 is built per-thread            lives in SGPRs, so the
//                                                arguments must be wave-uniform
//   completion    a shared-memory mbarrier       the per-wave TENSORcnt, so only
//                 carrying a byte count, which   the warp that issued a transfer
//                 any thread may wait on         can drain it, and no shared
//                                                object is involved
//
// The ncclSymkTile* wrappers below absorb that difference. Every one of them is
// called by the WHOLE warp with wave-uniform arguments and narrows to a single
// thread internally where the hardware wants that, so the loops keep one shape.
// The `tma` names below (tmaSmemStruct, EnableTma, ...) now denote the async-tile
// path on either vendor; they match the ncclSymkKernelId_*Tma* kernel names.
////////////////////////////////////////////////////////////////////////////////
#if defined(__HIP_PLATFORM_AMD__)
#include "tdm/tdmCopy.h"
// TDM_SUPPORTED is a device-pass constant: gfx1250, a compiler carrying the
// builtin, and an SDK shipping the descriptor header. Every other arch, and the
// host pass, keep the vector path.
#define NCCL_SYMK_TILE_TMA 0
#define NCCL_SYMK_TILE_TDM TDM_SUPPORTED
#else
#define NCCL_SYMK_TILE_TMA (__CUDA_ARCH__ >= 1000)
#define NCCL_SYMK_TILE_TDM 0
#endif
#define NCCL_SYMK_ASYNC_TILE (NCCL_SYMK_TILE_TMA || NCCL_SYMK_TILE_TDM)
// The macro's answer as a constant expression, for the tiling arithmetic around the #if blocks:
// EnableTma names a kernel that CAN stage tiles, this says whether the pass has an engine.
#if NCCL_SYMK_ASYNC_TILE
constexpr bool ncclSymkAsyncTile = true;
#else
constexpr bool ncclSymkAsyncTile = false;
#endif

// CCCL headers declare constants referenced by host registration, so NVIDIA includes them in the
// host pass as well as on sm_100+. AMD has no CCCL; gfx1250 stages tiles through tdm/tdmCopy.h.
#if !defined(__HIP_PLATFORM_AMD__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000)
#include <cuda/barrier>
#include <cuda/ptx>
#endif

#if NCCL_SYMK_ASYNC_TILE
#if NCCL_SYMK_TILE_TMA
namespace ptx = cuda::ptx;

using ncclSymkTileBar = cuda::barrier<cuda::thread_scope_block>;
#else
// TDM completion is a per-wave counter, so gfx1250 needs no shared-memory
// barrier. The empty type keeps tmaSmemStruct's layout common to both paths.
struct ncclSymkTileBar {};

// Tiles are streamed once and read back by a peer, not by this GPU, so keep them
// out of the local caches. Matches kRcclTdmPolicy on the SIMPLE TDM path.
static constexpr CachePolicy kNcclSymkTilePolicy = createCachePolicy(TemporalHint::NT, MemScope::SYS);
#endif

// The line TDM's head peel targets. Staging windows are held here so a tile whose global side is
// already 128 B-aligned can skip the peel outright (TileAligned below).
constexpr int ncclSymkTileLine = 128;

template <typename Pack, int UnrollPacks, int UnrollPeers = 1>
struct tmaSmemStruct {
  alignas(16) Pack buff[UnrollPeers][UnrollPacks * WARP_SIZE];
  ncclSymkTileBar bar;
};

// Arm the staging barrier. `arrivers` is how many lanes will arrive on it, which
// differs by loop: the all-gather deep loop stages from lane 0 alone, the reduce
// loops stage across the whole warp. TDM has no barrier to arm.
static __device__ __forceinline__ void ncclSymkTileBarInit(ncclSymkTileBar* bar, int arrivers, int lane) {
#if NCCL_SYMK_TILE_TMA
  if (lane == 0) init(bar, arrivers);
#else
  (void)bar, (void)arrivers, (void)lane;
#endif
}

// Start a global -> shared transfer of `bytes` into the warp's tile, leaving it in
// flight. `pending` accumulates the bytes the next barrier arrival has to account
// for; TDM counts its own transfers, so it is left alone there.
//
// TileAligned says the caller knows `global` is ncclSymkTileLine-aligned, which lets TDM drop its
// head peel; measured worth ~7% on the staged copy. Pass it only where the tier guarantees it.
template <bool TileAligned = false>
static __device__ __forceinline__ void ncclSymkTileLoad(void* smem, void const* global, size_t bytes,
                                                        ncclSymkTileBar& bar, size_t& pending, int lane) {
#if NCCL_SYMK_TILE_TMA
  if (lane == 0) {
    cuda::device::memcpy_async_tx((char*)smem, (char const*)global, cuda::aligned_size_t<16>(bytes), bar);
    pending += bytes;
  }
#else
  (void)bar, (void)pending, (void)lane;
  tdm::asyncLoadToLDS<SyncPolicy::Async, kNcclSymkTilePolicy, TileAligned>((uint8_t const*)global, (uint8_t*)smem,
                                                                          bytes);
#endif
}

// Wait for the loads this warp started to land in shared memory. `Arrivers` must
// match what ncclSymkTileBarInit() armed the barrier with.
template <int Arrivers>
static __device__ __forceinline__ void ncclSymkTileLoadWait(ncclSymkTileBar& bar, size_t& pending, int lane) {
#if NCCL_SYMK_TILE_TMA
  if (Arrivers != 1 || lane == 0) {
    ncclSymkTileBar::arrival_token token = cuda::device::barrier_arrive_tx(bar, 1, pending);
    bar.wait(std::move(token));
  }
  pending = 0;
#else
  (void)bar, (void)pending, (void)lane;
  tdm::tdmWait();
#endif
}

// Start a shared -> global transfer of `bytes` out of the warp's tile, leaving it
// in flight. Several of these may be issued back to back (one per peer) before a
// single ncclSymkTileStoreWait(); they all read the tile, so they cannot conflict.
// TileAligned carries the same meaning as on ncclSymkTileLoad(), for `global`.
template <bool TileAligned = false>
static __device__ __forceinline__ void ncclSymkTileStore(void* global, void const* smem, size_t bytes, int lane) {
#if NCCL_SYMK_TILE_TMA
  if (lane == 0) ptx::cp_async_bulk(ptx::space_global, ptx::space_shared, global, smem, bytes);
#else
  (void)lane;
  tdm::asyncStoreFromLDS<SyncPolicy::Async, kNcclSymkTilePolicy, TileAligned>((uint8_t const*)smem, (uint8_t*)global,
                                                                             bytes);
#endif
}

// Drain the stores this warp started, so its tile can be refilled.
static __device__ __forceinline__ void ncclSymkTileStoreWait(int lane) {
#if NCCL_SYMK_TILE_TMA
  if (lane == 0) {
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
  }
#else
  (void)lane;
  tdm::tdmWait();
#endif
}

// Publish the lanes' ordinary shared-memory writes to the DMA engine that is about
// to read them out of the tile.
static __device__ __forceinline__ void ncclSymkTileFenceSmem() {
#if NCCL_SYMK_TILE_TMA
  ptx::fence_proxy_async(ptx::space_shared);
#else
  __threadfence_block();
#endif
  __syncwarp();
}
#endif // NCCL_SYMK_ASYNC_TILE

// Warp-span barrier: a hardware named barrier on gfx1250, ncclCoopWarpSpan's LDS spin elsewhere.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__)) && \
  __has_builtin(__builtin_amdgcn_s_barrier_init) && __has_builtin(__builtin_amdgcn_s_barrier_join) && \
  __has_builtin(__builtin_amdgcn_s_barrier_signal_var)
#define NCCL_SYMK_NAMED_BARRIERS 1
#else
#define NCCL_SYMK_NAMED_BARRIERS 0
#endif

#if NCCL_SYMK_NAMED_BARRIERS
// Named barriers are allocated to a kernel in groups of four, so four cost no more than one.
constexpr int ncclSymkNamedBarrierCount = 4;

// Toolchains put the barrier ID in address bits [9:4] or [5:0]; always index through this.
static __device__ __forceinline__ __amdgpu_named_workgroup_barrier_t* ncclSymkNamedBarrier(int id) {
  __shared__ __amdgpu_named_workgroup_barrier_t bars[ncclSymkNamedBarrierCount];
  if (((uintptr_t)&bars[0] >> 4) & 0x3f) return &bars[id];
  return (__amdgpu_named_workgroup_barrier_t*)((char*)bars + id);
}
#endif

// Ends in a block-wide sync, so every span may sync once it returns.
static __device__ __forceinline__ void ncclSymkWarpSpanInit() {
#if NCCL_SYMK_NAMED_BARRIERS
  // LLVM requires an init before first use; the count is overridden by every signal.
  if (threadIdx.x < WARP_SIZE) {
    for (int b = 0; b < ncclSymkNamedBarrierCount; b++) __builtin_amdgcn_s_barrier_init(ncclSymkNamedBarrier(b), 1);
  }
  ncclCoopCta().sync();
#else
  ncclCoopNamedBarrierInit();
#endif
}

// Warps [warp0, warp0 + nWarps). id must be unique among concurrent spans and below
// ncclSymkNamedBarrierCount on gfx1250.
struct ncclSymkWarpSpan {
  ncclCoopWarpSpan span;

  __device__ __forceinline__ ncclSymkWarpSpan(int warp0, int nWarps, int id) : span(warp0, nWarps, id) {}

  __device__ __forceinline__ int thread_rank() const { return span.thread_rank(); }
  __device__ __forceinline__ int size() const { return span.size(); }
  __device__ __forceinline__ int num_threads() const { return span.num_threads(); }

  __device__ __forceinline__ void sync() {
#if NCCL_SYMK_NAMED_BARRIERS
    if (span.nWarps <= 1) {
      cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_block);
      return;
    }
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_block);
    // The signal sets the expected wave count.
    __builtin_amdgcn_s_barrier_join(ncclSymkNamedBarrier(span.id));
    __builtin_amdgcn_s_barrier_signal_var(ncclSymkNamedBarrier(span.id), span.nWarps);
    __builtin_amdgcn_s_barrier_wait(1);
    cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_block);
#else
    span.sync();
#endif
  }
};

// HIP has no __isShared() (used only as a __builtin_assume hint); map it to the AMDGCN builtin.
#if defined(__HIP_PLATFORM_AMD__) && !defined(NCCL_SYMK_HAVE_ISSHARED)
#define NCCL_SYMK_HAVE_ISSHARED 1
static __device__ __forceinline__ bool __isShared(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
  return __builtin_amdgcn_is_shared((void*)p);
#else
  // __builtin_amdgcn_is_shared is a device-only intrinsic; host pass only needs a stub for the __builtin_assume hint.
  (void)p;
  return true;
#endif
}
#endif

template <bool val>
struct BoolTag {
  static constexpr bool value = val;
};

// A cheap approximation of std::decay
template <typename T>
struct ncclDecayType {
  using Type = T;
};
template <typename T>
struct ncclDecayType<T&> {
  using Type = T;
};
template <typename T>
struct ncclDecayType<T&&> {
  using Type = T;
};
template <typename T>
struct ncclDecayType<T const> {
  using Type = T;
};
template <typename T>
struct ncclDecayType<T volatile> {
  using Type = T;
};

template <typename T>
using ncclDecayType_t = typename ncclDecayType<T>::Type;

// flattenIx(pos0, dim0, pos1, dim1, pos2, dim2, ...)
// Given a position vector `pos` in a rectangular index space with lengths in the `dim`
// vector, flatten that down to a linear index. The fastest moving dimension is given first.
__device__ __forceinline__ int flattenIx() {
  return 0;
}

template <typename Int0, typename Int1, typename... Ints>
static __device__ Int0 flattenIx(Int0 pos, Int1 size, Ints... more) {
  return pos + size * flattenIx(more...);
}

template <typename T>
static __device__ void partitionElts(unsigned nParts, unsigned part, size_t* nElts, ncclSymPtr<T>* inPtr,
                                     ncclSymPtr<T>* outPtr) {
  constexpr int eltPerB16 = 16 / sizeof(T);
  size_t nB16 = (*nElts + eltPerB16 - 1) / eltPerB16;
  size_t beginB16 = part * (nB16 / nParts) + min(part, uint32_t(nB16 % nParts));
  *inPtr += beginB16 * eltPerB16;
  *outPtr += beginB16 * eltPerB16;
  if (part < nParts - 1) {
    nB16 = nB16 / nParts + (part < nB16 % nParts ? 1 : 0);
    *nElts = nB16 * eltPerB16;
  } else {
    *nElts = *nElts - beginB16 * eltPerB16;
  }
}

namespace {
struct ncclSymkArgsHandler : ncclSymkWorkArgsHandler {
  ncclLLA2AHandle const& lsaLLA2A;
  ncclGinOutboxHandle const& ginOutbox;
  ncclGinInboxA2AHandle const& ginInboxRail;
  ncclSymkAlltoAllLLScratchHandle const& alltoAllLLScratch;
  ncclGinSyncHandle const& ginSyncHandle;
  ncclDevResourceHandle rsGinAccumBuf;
  uint32_t rsGinAccumBytesPerBlock;

  __device__ ncclSymkArgsHandler(ncclSymkDevWorkArgs const* args)
    : ncclSymkWorkArgsHandler(args->kcomm.devComm, ncclSymkGetWorkRange(args),
                              ncclSymkGetWorks(args, args->nMaxChannels)),
      lsaLLA2A(args->kcomm.lsaLLA2A), ginOutbox(args->kcomm.ginOutbox), ginInboxRail(args->kcomm.ginInboxRail),
      alltoAllLLScratch(args->kcomm.alltoAllLLScratch), ginSyncHandle(args->kcomm.ginSyncHandle),
      rsGinAccumBuf(args->kcomm.rsGinAccumBuf), rsGinAccumBytesPerBlock(args->kcomm.rsGinAccumBytesPerBlock) {}
};
} // namespace

template <template <typename> typename Red, typename T, bool nvls>
struct ncclSymkAccumType {
  using Type = T;
};

// Only Red's whose opArg is invariant w.r.t. the datatype can have a different
// accumulator type. At the moment this excludes integer min/max, sumpostdiv,
// and premulsum.
template <>
struct ncclSymkAccumType<FuncSum, __half, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, __half, false> {
  using Type = float;
};
#if defined(__CUDA_BF16_TYPES_EXIST__)
template <>
struct ncclSymkAccumType<FuncSum, __nv_bfloat16, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, __nv_bfloat16, false> {
  using Type = float;
};
#endif
#if defined(__CUDA_FP8_TYPES_EXIST__)
template <>
struct ncclSymkAccumType<FuncSum, __nv_fp8_e4m3, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSum, __nv_fp8_e5m2, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, __nv_fp8_e4m3, false> {
  using Type = __half;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, __nv_fp8_e5m2, false> {
  using Type = __half;
};
#endif
#if defined(__HIP_PLATFORM_AMD__)
// [RCCL] The upstream bf16/fp8 specializations above are gated behind
// __CUDA_{BF16,FP8}_TYPES_EXIST__ and keyed on CUDA type names; re-key them on the
// RCCL device types. bf16 and fp8 both reduce in a float accumulator: the fp8
// software type used on non-fp8 arches (e.g. gfx908) has no __half conversion, so
// fp8 accumulates in float (which casts cleanly on every arch).
template <>
struct ncclSymkAccumType<FuncSum, hip_bfloat16, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSum, rccl_float8, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSum, rccl_bfloat8, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, hip_bfloat16, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, rccl_float8, false> {
  using Type = float;
};
template <>
struct ncclSymkAccumType<FuncSumPostDiv, rccl_bfloat8, false> {
  using Type = float;
};
#endif

// Accumulator type held in smem for GIN algos.
template <template <typename> typename Red, typename T>
struct ncclSymkGinAccumType {
  using Type = T;
};

template <>
struct ncclSymkGinAccumType<FuncSum, __half> {
  using Type = float;
};
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, __half> {
  using Type = float;
};
#if defined(__CUDA_BF16_TYPES_EXIST__)
template <>
struct ncclSymkGinAccumType<FuncSum, __nv_bfloat16> {
  using Type = float;
};
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, __nv_bfloat16> {
  using Type = float;
};
#endif

#if defined(__CUDA_FP8_TYPES_EXIST__)
// fp8 types accumulate in fp16. Multimem algo sends fp8 on wire because it's
// impossible to get fp16 accumulator from switch. Non-multimem sends fp16 to
// give users a higher precision alternative.
template <>
struct ncclSymkGinAccumType<FuncSum, __nv_fp8_e4m3> {
  using Type = __half;
};
template <>
struct ncclSymkGinAccumType<FuncSum, __nv_fp8_e5m2> {
  using Type = __half;
};
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, __nv_fp8_e4m3> {
  using Type = __half;
};
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, __nv_fp8_e5m2> {
  using Type = __half;
};
#endif

#if defined(__HIP_PLATFORM_AMD__)
// [RCCL] avg reduces in float on ROCm: raw bf16/fp8 have no FuncSumPostDiv, but FuncSumPostDiv<float> does.
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, hip_bfloat16> {
  using Type = float;
};
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, rccl_float8> {
  using Type = float;
};
template <>
struct ncclSymkGinAccumType<FuncSumPostDiv, rccl_bfloat8> {
  using Type = float;
};
#endif

#if NCCL_SYMK_ASYNC_TILE
// This warp's tile staging window in the block's dynamic LDS. That the grant covers one per warp is
// checked by ncclSymmetricTaskScheduler(), since the warp count is a launch parameter.
template <typename SmemStruct>
static __device__ __forceinline__ SmemStruct* ncclSymkTileSmem(int lw) {
  constexpr int smemSizePerWarp = ncclTmaShmemScratchWarpSize();
  static_assert(sizeof(SmemStruct) <= smemSizePerWarp, "staged tile does not fit its per-warp LDS window");
  // Declaring the scratch on the line puts every window there: buff sits at offset 0 of the struct
  // and the per-warp stride is a multiple of the line, so no per-window rounding is needed.
  static_assert(smemSizePerWarp % ncclSymkTileLine == 0, "Required");
  extern __shared__ __align__(ncclSymkTileLine) char smemScratch[];
  return reinterpret_cast<SmemStruct*>(smemScratch + lw * smemSizePerWarp);
}

// Round-trip one tile global -> shared -> global. Called by the whole warp with
// wave-uniform arguments.
static __device__ __forceinline__ void tmaLoadStoreMc(char* dest, char* smem, char const* source, size_t size,
                                                      ncclSymkTileBar& bar, int lane) {
  size_t pending = 0;
  ncclSymkTileLoad(smem, source, size, bar, pending, lane);
  ncclSymkTileLoadWait</*Arrivers=*/1>(bar, pending, lane);
  ncclSymkTileStore(dest, smem, size, lane);
  ncclSymkTileStoreWait(lane);
}
#endif

// TODO: move this into data_ops.cuh
template <typename T, bool EnableTma = false>
static __device__ void bcastMultimem(ncclSymkArgsHandler& handler, int tn, int t, ncclSymPtr<T> input,
                                     ncclSymPtr<T> output, size_t nElts, uint32_t rank = 0) {
  size_t nBytes = nElts * sizeof(T);
  uintptr_t inputUptr = reinterpret_cast<uintptr_t>(input.localPtr());
  uintptr_t outputUptr = reinterpret_cast<uintptr_t>(output.multimemPtr(handler.comm.lsaMultimem));
  uint32_t alignment = uint32_t(inputUptr - outputUptr);
  uint32_t nPreBytes =
#if NCCL_SYMK_ASYNC_TILE
    (EnableTma && alignment % 256 == 0) ? (256 - input.offset) % 256 :
#endif
                                          (16 - input.offset) % 16;

  nPreBytes = min((size_t)nPreBytes, nBytes);
  uintptr_t nSufBytes;

#if NCCL_SYMK_ASYNC_TILE
  int lane = t % WARP_SIZE;
  int lw = threadIdx.x / WARP_SIZE;
#endif

  if (alignment % 16 == 0) {
    constexpr int BytePerPack = ncclSymkBytePerPack, UnrollPacks = ncclSymkDeepMaxUnrollPacks;
    constexpr int BytePerChunk = ncclSymkMultimemDeepBytePerChunk;
    uint32_t nChunks = (nBytes - nPreBytes) / BytePerChunk;
    uintptr_t cursorAfter = nPreBytes + uintptr_t(nChunks) * BytePerChunk;

#if NCCL_SYMK_ASYNC_TILE
    // Initialize share memory pointer and barrier
    constexpr size_t tileSize = UnrollPacks * WARP_SIZE * BytePerPack;
    using tmaSmemStruct_t = tmaSmemStruct<BytePack<BytePerPack>, UnrollPacks>;
    tmaSmemStruct_t* tmaSmem = ncclSymkTileSmem<tmaSmemStruct_t>(lw);
    if NCCL_IF_CONSTEXPR (EnableTma) {
      ncclSymkTileBarInit(&tmaSmem->bar, /*arrivers=*/1, lane);
    }
#endif

    nSufBytes = nBytes - cursorAfter;
    size_t nMainBytes = nBytes - nPreBytes - nSufBytes;

    // Ranks use offset multipliers 0 1 3 2 4 5 7 6 etc. This ensures proper address distribution even if
    // each rank has only 64MiB to process.
    uint32_t startOffsetMultiplier = rank ^ ((rank >> 1) & 1);
    size_t startBytes = nMainBytes > 0 ? (size_t)startOffsetMultiplier * ncclSymkMcPerRankOffsetBytes % nMainBytes : 0;
    uintptr_t wrapAt = cursorAfter + (t % WARP_SIZE) * BytePerPack;
    uintptr_t cursor = nPreBytes + uintptr_t(startBytes / BytePerChunk) * BytePerChunk;
    cursor += (t / WARP_SIZE) * UnrollPacks * WARP_SIZE * BytePerPack;
    cursor += (t % WARP_SIZE) * BytePerPack;
    int nIters = (int)nChunks - (int)(t / WARP_SIZE);
    NVCC_PRAGMA_UNROLL_DISABLED
    while (0 < nIters) {
      if (cursor >= wrapAt) cursor -= nMainBytes;
#if NCCL_SYMK_ASYNC_TILE
      if NCCL_IF_CONSTEXPR (EnableTma) {
        // The vector path gives every lane its own slot in the tile; a DMA
        // descriptor is wave-uniform, so back that slot out to the tile base.
        uintptr_t tileCursor = cursor - uintptr_t(lane) * BytePerPack;
        tmaLoadStoreMc((char*)(outputUptr + tileCursor), (char*)tmaSmem->buff[0], (char const*)(inputUptr + tileCursor),
                       tileSize, tmaSmem->bar, lane);
      } else
#endif
      {
        BytePack<BytePerPack> tmp[UnrollPacks];
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPacks; u++) {
          tmp[u] = *reinterpret_cast<BytePack<BytePerPack>*>(inputUptr + cursor + u * WARP_SIZE * BytePerPack);
        }
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < UnrollPacks; u++) {
          multimem_st_global(outputUptr + cursor + u * WARP_SIZE * BytePerPack, tmp[u]);
        }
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
    BytePack<sizeof(T)> val = *reinterpret_cast<BytePack<sizeof(T)>*>(inputUptr + cursor);
    multimem_st_global(outputUptr + cursor, val);
  }
}

extern __shared__ ulong2 ncclSymkSmem[];

static __device__ void ncclSymkSmemPartition_help(int bumper) {}
template <typename T, typename... More>
static __device__ void ncclSymkSmemPartition_help(int bumper, T** ptr, int size, More... more) {
  T* ans = reinterpret_cast<T*>(ncclSymkSmem + bumper);
  __builtin_assume(__isShared(ans)); // Let compiler know this is shared memory (reinterpret_cast obscured as much).
  __builtin_assume_aligned(ans, sizeof(ulong2));
  *ptr = ans;
  bumper += (size * sizeof(T) + sizeof(ulong2) - 1) / sizeof(ulong2);
  ncclSymkSmemPartition_help(bumper, more...);
}

template <typename... Arg>
static __device__ void ncclSymkSmemPartition(Arg... args) {
  ncclSymkSmemPartition_help(/*bumper=*/0, args...);
}

////////////////////////////////////////////////////////////////////////////////
// Extensions to nccl_device.h needed to help compiler make good SASS:
////////////////////////////////////////////////////////////////////////////////

template <typename T>
struct ncclLsaPointerGetter {
  void* base;
  uint32_t stride4G;
  __device__ ncclLsaPointerGetter(ncclSymPtr<T> ptr) {
    base = (char*)nccl::utility::loadConst(&ptr.window->lsaFlatBase);
    base = (char*)base + ptr.offset;
    stride4G = nccl::utility::loadConst(&ptr.window->stride4G);
  }
  __device__ T* operator()(int lsaPeer) const {
    return (T*)nccl::utility::add4G(base, lsaPeer * stride4G);
  }
};

// [RCCL] World-rank peer pointers for the single-LSA-team kernels (ReduceScatter LD, AllReduce RSxLD),
// read from the window once. ncclSymPtr::peerPtr(world, r) resolves every peer through the window's
// lsaPeerDelta4G table since 2.32.6: a chain of dependent global loads per peer and iteration, which
// the compiler cannot hoist past the loops' stores. These kernels run only when the world is one LSA
// team, whose ranks are consecutive, so a world rank is an LSA rank shifted by (lsaRank - rank).
// [RCCL] ReloadPerCall re-reads base/stride per call instead of caching them: in the TDM deep loop,
// holding them live costs the registers the compiler otherwise uses to overlap the LDS reads.
template <typename T, bool ReloadPerCall = false>
struct ncclSymkWorldPointerGetter {
  ncclWindow_t window;
  size_t offset;
  void* base;
  uint32_t stride4G;
  int lsaShift;
  __device__ ncclSymkWorldPointerGetter(ncclSymPtr<T> ptr, ncclDevComm const& comm) {
    window = ptr.window;
    offset = ptr.offset;
    lsaShift = comm.lsaRank - comm.rank;
    if NCCL_IF_CONSTEXPR (!ReloadPerCall) {
      base = (char*)nccl::utility::loadConst(&ptr.window->lsaFlatBase) + ptr.offset;
      stride4G = nccl::utility::loadConst(&ptr.window->stride4G);
    }
  }
  __device__ T* operator()(int worldPeer) const {
    if NCCL_IF_CONSTEXPR (ReloadPerCall) {
      char* b = (char*)nccl::utility::loadConst(&window->lsaFlatBase) + offset;
      return (T*)nccl::utility::add4G(b, (worldPeer + lsaShift) * nccl::utility::loadConst(&window->stride4G));
    }
    return (T*)nccl::utility::add4G(base, (worldPeer + lsaShift) * stride4G);
  }
  __device__ void advance(intptr_t nElts) {
    if NCCL_IF_CONSTEXPR (ReloadPerCall) {
      offset += nElts * sizeof(T);
    } else {
      base = (T*)base + nElts;
    }
  }
};
#endif // NCCL_DEVICE_SYMMETRIC_SYMK_H_
