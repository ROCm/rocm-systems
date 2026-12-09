/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_GIN_DEVICE_COMMON_H_
#define _NCCL_GIN_DEVICE_COMMON_H_

#include <stdint.h>
#include "../net_device.h"
#include "../utility.h"
#include "gin_device_host_common.h"
#include "gin_tile.h"
#include "../coop.h"

#if CUDA_VERSION >= 12080 && __CUDA_ARCH__ >= 900
#define NCCL_GIN_HAS_FENCE_ACQUIRE_RELEASE_PTX 1
#endif

#ifndef NCCL_GIN_PROXY_ENABLE
#define NCCL_GIN_PROXY_ENABLE 1
#endif

#ifndef NCCL_GIN_GPI_ENABLE
#if CUDA_VERSION >= 12020 && __CUDA_ARCH__ >= 700
#define NCCL_GIN_GPI_ENABLE 1
#else
#define NCCL_GIN_GPI_ENABLE 0
#endif
#endif

#ifndef NCCL_GIN_GDAKI_ENABLE
#if defined(__HIP_PLATFORM_AMD__)
#define NCCL_GIN_GDAKI_ENABLE 0
#elif CUDA_VERSION >= 12020 && __CUDA_ARCH__ >= 700
#define NCCL_GIN_GDAKI_ENABLE 1
#else
#define NCCL_GIN_GDAKI_ENABLE 0
#endif
#endif

#ifndef NCCL_GIN_EFA_GDA_ENABLE
#if defined(__HIP_PLATFORM_AMD__)
#define NCCL_GIN_EFA_GDA_ENABLE 0
#elif CUDA_VERSION >= 12020 && __CUDA_ARCH__ >= 700
#define NCCL_GIN_EFA_GDA_ENABLE 1
#else
#define NCCL_GIN_EFA_GDA_ENABLE 0
#endif
#endif

// NCCL_GIN_*_AVAILABLE comes from the build (see rccl_gin_config.h); the C++17
// clause additionally keeps the backend off for a C++14 consumer.
#include "nccl_device/gin/rccl_gin_config.h"

#ifndef NCCL_GIN_ROCSHMEM_GDA_ENABLE
#if defined(__HIP_PLATFORM_AMD__) && __cplusplus >= 201703L && NCCL_GIN_ROCSHMEM_GDA_AVAILABLE
#define NCCL_GIN_ROCSHMEM_GDA_ENABLE 1
#else
#define NCCL_GIN_ROCSHMEM_GDA_ENABLE 0
#endif
#endif

#ifndef NCCL_GIN_ANVIL_SDMA_ENABLE
#if defined(__HIP_PLATFORM_AMD__) && __cplusplus >= 201703L && NCCL_GIN_ANVIL_SDMA_AVAILABLE
#define NCCL_GIN_ANVIL_SDMA_ENABLE 1
#else
#define NCCL_GIN_ANVIL_SDMA_ENABLE 0
#endif
#endif

// Test seam for the system-scope fence issued by the HIP GIN Put/PutValue
// templates. Expands to the real fence in production (zero cost); unit tests
// may override it (before including a backend header) to observe that the
// fence branch ran.
#ifndef NCCL_GIN_THREADFENCE_SYSTEM
#define NCCL_GIN_THREADFENCE_SYSTEM() __threadfence_system()
#endif

enum ncclGinOptFlags {
  ncclGinOptFlagsDefault = 0,
  ncclGinOptFlagsMaySkipCreditCheck = (1 << 0),
  ncclGinOptFlagsAggregateRequests = (1 << 1),
};

#define NCCL_GIN_BACKEND_MASK_ALL \
  (((NCCL_GIN_PROXY_ENABLE) ? 1u : 0u) << (unsigned)NCCL_NET_DEVICE_GIN_PROXY | \
   ((NCCL_GIN_GDAKI_ENABLE) ? 1u : 0u) << (unsigned)NCCL_NET_DEVICE_GIN_GDAKI | \
   ((NCCL_GIN_GPI_ENABLE) ? 1u : 0u) << (unsigned)NCCL_NET_DEVICE_GIN_GPI | \
   ((NCCL_GIN_EFA_GDA_ENABLE) ? 1u : 0u) << (unsigned)NCCL_NET_DEVICE_GIN_EFA_GDA | \
   ((NCCL_GIN_ROCSHMEM_GDA_ENABLE) ? 1u : 0u) << (unsigned)NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA | \
   ((NCCL_GIN_ANVIL_SDMA_ENABLE) ? 1u : 0u) << (unsigned)NCCL_NET_DEVICE_GIN_ANVIL_SDMA)

#ifdef __CUDACC__
// Resource sharing mode for a given ncclGin instance.
// This mode is selected at construction time and is carried by the ncclGin
// object, then copied into ncclGinCtx for each call. It is not stored as
// persistent per-context state in the communicator (i.e., different ncclGin
// instantiations that target the same contextIndex may use different modes).
enum ncclGinResourceSharingMode : uint8_t {
  NCCL_GIN_RESOURCE_SHARING_GPU = 0,
  NCCL_GIN_RESOURCE_SHARING_CTA = 1,
  NCCL_GIN_RESOURCE_SHARING_THREAD = 2,
};

struct ncclGinCtx {
  unsigned backendMask;
  ncclNetDeviceType backend;
  int rank;
  int nRanks;
  void* handle;
  int contextId;
  uint8_t resourceSharingMode;
};

template <unsigned backendMask>
struct ncclGinCtx_M : ncclGinCtx {};

struct ncclGinDescriptorSmem {
  alignas(64) char space[128];
};

enum ncclGinSignalType {
  NCCL_GIN_SIGNAL_TYPE_NONE,
  NCCL_GIN_SIGNAL_TYPE_VA,
  NCCL_GIN_SIGNAL_TYPE_INDEXED,
};

struct ncclGinSignalDescriptor {
  ncclGinSignalType type;
  union {
    struct {
      ncclGinWindow_t signalWindow;
      size_t signalOffset;
      ncclWindow_t ncclWindow;
    } vaSignal;
    struct {
      ncclGinSignal_t signalId;
    } indexedSignal;
  };
  bool isStrong;
};
#endif // __CUDACC__

#ifdef __CUDACC__

template <ncclNetDeviceType backend>
struct ncclGinApi_Wait {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, ncclGinRequest_t& outRequest, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::memory_order ord, uint32_t* abortFlag);
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx, ncclGinRequest_t& outRequest, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_FlushAsync {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, uint32_t peer, ncclGinRequest_t* outRequest, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_Get {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, Coop coop, int peer, ncclGinWindow_t remoteWin, size_t remoteOff,
                                      ncclGinWindow_t localWin, size_t localOff, size_t bytes, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags = ncclGinOptFlagsDefault);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_Put {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin,
                                      size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasCounter, ncclGinCounter_t counterId, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::thread_scope required,
                                      cuda::thread_scope given, uint32_t optFlags = ncclGinOptFlagsDefault);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_PutValue {
  template <typename Coop, typename T>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff, T srcData,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::thread_scope required, cuda::thread_scope given,
                                      uint32_t optFlags = ncclGinOptFlagsDefault);
};

// Tile put/get (ncclGin::putTile / getTile). Unlike the other ops these
// primary templates carry a generic implementation, used by every backend that
// does not specialize them: thread 0 of the Coop issues one ncclGinApi_Put/Get
// per contiguous run of the tile. The remote signal and local counter ride on
// the last run only (same contract as the multi-segment put), and the release
// fence requested by the caller is applied to the first run.
//
// All Coop threads enter call(); a specialization may use them to parallelize.
// Offsets are byte offsets of the tile origin within the backend windows.
template <ncclNetDeviceType backend, typename Coop>
NCCL_DEVICE_INLINE void ncclGinPutTileGeneric(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin,
                                              size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff,
                                              const ncclGinTileDesc& tile, ncclGinSignalDescriptor signal,
                                              ncclGinSignalOp_t signalOp, uint64_t signalOpArg, bool hasCounter,
                                              ncclGinCounter_t counterId, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::thread_scope required,
                                              cuda::thread_scope given, uint32_t optFlags) {
  if (coop.thread_rank() != 0) return;
  const size_t nRuns = ncclGinTileNumRuns(tile);
  const bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;
  if (nRuns == 0) {
    // Empty tile: still deliver the completion actions.
    if (hasSignal || hasCounter) {
      ncclGinApi_Put<backend>::call(ctx, ncclCoopThread(), peer, /*hasWins=*/false, nullptr, 0, nullptr, 0, 0, signal,
                                    signalOp, signalOpArg, hasCounter, counterId, hasDescriptor, descriptor, required,
                                    given, optFlags);
    }
    return;
  }
  ncclGinSignalDescriptor noSignal = signal;
  noSignal.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  cuda::thread_scope runRequired = required;
  for (size_t r = 0; r < nRuns; r++) {
    size_t dRun, sRun;
    ncclGinTileRunAt(tile, r, &dRun, &sRun);
    const bool last = (r + 1 == nRuns);
    ncclGinApi_Put<backend>::call(ctx, ncclCoopThread(), peer, /*hasWins=*/true, dstWin, dstOff + dRun, srcWin,
                                  srcOff + sRun, tile.unitBytes, last ? signal : noSignal, signalOp, signalOpArg,
                                  last ? hasCounter : false, counterId, hasDescriptor, descriptor, runRequired, given,
                                  optFlags);
    runRequired = cuda::thread_scope_thread;
  }
}

// tile.dstStride describes the local side, tile.srcStride the remote side.
template <ncclNetDeviceType backend, typename Coop>
NCCL_DEVICE_INLINE void ncclGinGetTileGeneric(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin,
                                              size_t remoteOff, ncclGinWindow_t localWin, size_t localOff,
                                              const ncclGinTileDesc& tile, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, uint32_t optFlags) {
  if (coop.thread_rank() != 0) return;
  const size_t nRuns = ncclGinTileNumRuns(tile);
  for (size_t r = 0; r < nRuns; r++) {
    size_t lRun, rRun;
    ncclGinTileRunAt(tile, r, &lRun, &rRun);
    ncclGinApi_Get<backend>::call(ctx, ncclCoopThread(), peer, remoteWin, remoteOff + rRun, localWin, localOff + lRun,
                                  tile.unitBytes, hasDescriptor, descriptor, optFlags);
  }
}

template <ncclNetDeviceType backend>
struct ncclGinApi_PutTile {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                      ncclGinWindow_t srcWin, size_t srcOff, const ncclGinTileDesc& tile,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasCounter, ncclGinCounter_t counterId,
                                      bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::thread_scope required, cuda::thread_scope given,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    ncclGinPutTileGeneric<backend>(ctx, coop, peer, dstWin, dstOff, srcWin, srcOff, tile, signal, signalOp,
                                   signalOpArg, hasCounter, counterId, hasDescriptor, descriptor, required, given,
                                   optFlags);
  }
};

template <ncclNetDeviceType backend>
struct ncclGinApi_GetTile {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin,
                                      size_t remoteOff, ncclGinWindow_t localWin, size_t localOff,
                                      const ncclGinTileDesc& tile, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags = ncclGinOptFlagsDefault) {
    ncclGinGetTileGeneric<backend>(ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, tile, hasDescriptor,
                                   descriptor, optFlags);
  }
};

struct ncclGinOffsetPtr {
  uint64_t* ptr;
  uint64_t offset;
};

template <ncclNetDeviceType backend>
struct ncclGinApi_GetSignalPtr {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx, int peer, ncclGinSignal_t signalId);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_GetCounterPtr {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx, int peer, ncclGinCounter_t counterId);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_ResetSignal {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, ncclGinSignalDescriptor signal);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_ResetCounter {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, ncclGinCounter_t counterId);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_Flush {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, Coop, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::memory_order ord, uint32_t* abortFlag);
  template <typename Coop>
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx, Coop, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                              cuda::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles);
};

// Whether the backend supports strong signals. If false, flush+weakSignal must have the same guarantees
// as strong signals (required by the barrier implementation)
template <ncclNetDeviceType backend>
struct ncclGinApi_SupportsStrongSignal {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx);
};

// Reports whether the backend flushes all previously-received puts on any received signal. Dispatched
// per backend so each backend owns the answer.
template <ncclNetDeviceType backend>
struct ncclGinApi_FlushesAllPutsOnAnySignal {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx);
};

template <ncclNetDeviceType backend>
struct ncclGinApi_BarrierOptions {
  NCCL_DEVICE_INLINE static ncclGinBarrierOptions_t call(ncclGinCtx);
};
#endif

#ifdef __CUDACC__
template <template <ncclNetDeviceType> typename ApiFn, typename... Arg>
NCCL_DEVICE_INLINE static decltype(auto) ncclGinCallImpl(unsigned beMask, ncclGinCtx ctx, Arg&&... arg) {
  bool singleton = (beMask & (beMask - 1)) == 0;  // Only one bit set
  switch (singleton ? __popc(beMask - 1) : (int)ctx.backend) {
#if NCCL_GIN_PROXY_ENABLE
  case (int)NCCL_NET_DEVICE_GIN_PROXY:
    if (!(1 & (beMask >> (int)NCCL_NET_DEVICE_GIN_PROXY))) __builtin_unreachable();
    return ApiFn<NCCL_NET_DEVICE_GIN_PROXY>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
#if NCCL_GIN_GDAKI_ENABLE
  case (int)NCCL_NET_DEVICE_GIN_GDAKI:
    if (!(1 & (beMask >> (int)NCCL_NET_DEVICE_GIN_GDAKI))) __builtin_unreachable();
    return ApiFn<NCCL_NET_DEVICE_GIN_GDAKI>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
#if NCCL_GIN_GPI_ENABLE
  case (int)NCCL_NET_DEVICE_GIN_GPI:
    if (!(1 & (beMask >> (int)NCCL_NET_DEVICE_GIN_GPI))) __builtin_unreachable();
    return ApiFn<NCCL_NET_DEVICE_GIN_GPI>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
#if NCCL_GIN_EFA_GDA_ENABLE
  case (int)NCCL_NET_DEVICE_GIN_EFA_GDA:
    if (!(1 & (beMask >> (int)NCCL_NET_DEVICE_GIN_EFA_GDA))) __builtin_unreachable();
    return ApiFn<NCCL_NET_DEVICE_GIN_EFA_GDA>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
#if NCCL_GIN_ROCSHMEM_GDA_ENABLE
  case (int)NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA:
    if (!(1 & (beMask >> (int)NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA))) __builtin_unreachable();
    return ApiFn<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  case (int)NCCL_NET_DEVICE_GIN_ANVIL_SDMA:
    if (!(1 & (beMask >> (int)NCCL_NET_DEVICE_GIN_ANVIL_SDMA))) __builtin_unreachable();
    return ApiFn<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
  default:
    __builtin_unreachable();
  }
}

template <template <ncclNetDeviceType> typename ApiFn, typename... Arg>
NCCL_DEVICE_INLINE static decltype(auto) ncclGinCall(ncclGinCtx ctx, Arg&&... arg) {
  return ncclGinCallImpl<ApiFn>(ctx.backendMask, ctx, static_cast<Arg&&>(arg)...);
}

template <template <ncclNetDeviceType> typename ApiFn, unsigned beMask, typename... Arg>
NCCL_DEVICE_INLINE static decltype(auto) ncclGinCall(ncclGinCtx_M<beMask> ctx, Arg&&... arg) {
  return ncclGinCallImpl<ApiFn>(beMask, ctx, static_cast<Arg&&>(arg)...);
}
#endif

#endif
