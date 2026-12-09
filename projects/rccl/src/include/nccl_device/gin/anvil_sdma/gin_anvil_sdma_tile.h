/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Anvil SDMA (GIN_TYPE=7) specializations of ncclGinApi_PutTile / GetTile.
//
// Path selection per call:
//   * contiguous or empty tile        -> the regular Put/Get (keeps fused signal etc.)
//   * NCCL_GIN_ANVIL_SDMA_TILE=0      -> generic per-run Put/Get loop
//   * total bytes <= sdmaThreshold,
//     or no SDMA queue                -> IPC load/store, spread over the Coop
//   * otherwise                       -> SDMA. LINEAR_LARGE_SUB_WINDOW packets
//                                        (one per 2-D/3-D box, banded at
//                                        kGinPutSegBytes), or with
//                                        NCCL_GIN_ANVIL_SDMA_TILE_SUBWINDOW=0
//                                        one linear copy per contiguous run
//                                        (runs <= sdmaThreshold use IPC).
// Packets are striped across the Coop threads; the per-peer queue handle is
// multi-producer. Completion (fence, signal, counter) is issued once by Coop
// thread 0 after a coop.sync(), so it orders every packet and store of the tile.

#ifndef _NCCL_DEVICE_GIN_ANVIL_SDMA_TILE_H_
#define _NCCL_DEVICE_GIN_ANVIL_SDMA_TILE_H_

#include "../gin_tile.h"

namespace nccl {
namespace gin {
namespace anvil {
namespace detail {

NCCL_DEVICE_INLINE bool tileUseSubWindow(ncclGinAnvilSdmaGPUContext* rsCtx) {
  return (loadConst(&rsCtx->tileDisable) & NCCL_GIN_ANVIL_SDMA_TILE_DISABLE_SUBWINDOW) == 0;
}

// Post the SDMA work for a tile from all Coop threads. Returns true if this
// thread's Coop posted at least one packet (identical on every thread).
template <typename Coop>
NCCL_DEVICE_INLINE bool postSdmaTile(Coop coop, ::sdma_anvil::SdmaQueueDeviceHandle* handle, char* dst,
                                     const char* src, const ncclGinTileDesc& tile, bool useSubWindow,
                                     bool agentFence = true) {
  const size_t rank = coop.thread_rank();
  const size_t nThreads = coop.size();
  if (useSubWindow) {
    ncclGinTileSubWinPlan plan;
    if (ncclGinTileSubWinPlanMake(&plan, tile, gin_sdma::kGinPutSegBytes)) {
      if (agentFence && rank < plan.count) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      for (size_t i = rank; i < plan.count; i += nThreads) {
        const ncclGinTileSubWin w = ncclGinTileSubWinAt(plan, i);
        ::sdma_anvil::SubWindow sw;
        sw.rectX = w.rectX;
        sw.rectY = w.rectY;
        sw.rectZ = w.rectZ;
        sw.srcPitch = w.srcPitch;
        sw.dstPitch = w.dstPitch;
        sw.srcSlicePitch = w.srcSlicePitch;
        sw.dstSlicePitch = w.dstSlicePitch;
        ::sdma_anvil::putSubWindow(*handle, dst + w.dstOff, src + w.srcOff, sw);
      }
      return plan.count > 0;
    }
  }
  // Linear: one copy per contiguous run, each split at kGinPutSegBytes.
  const size_t nRuns = ncclGinTileNumRuns(tile);
  const size_t segMax = gin_sdma::kGinPutSegBytes;
  const size_t segsPerRun = gin_sdma::ginPutSegmentCount(tile.unitBytes, segMax);
  const size_t nItems = nRuns * segsPerRun;
  if (agentFence && rank < nItems) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  for (size_t it = rank; it < nItems; it += nThreads) {
    size_t dOff, sOff;
    ncclGinTileRunAt(tile, it / segsPerRun, &dOff, &sOff);
    const gin_sdma::PutSegment seg = gin_sdma::ginPutSegmentAt(tile.unitBytes, segMax, it % segsPerRun);
    ::sdma_anvil::put(*handle, dst + dOff + seg.offset, const_cast<char*>(src + sOff + seg.offset), seg.bytes);
  }
  return nItems > 0;
}

// True when the tile should be moved with IPC loads/stores.
NCCL_DEVICE_INLINE bool tileUseIpc(ncclGinAnvilSdmaGPUContext* rsCtx, const ncclGinTileDesc& tile,
                                   ::sdma_anvil::SdmaQueueDeviceHandle* handle) {
  if (handle == nullptr) return true;
  // Per-run linear SDMA: honor the per-transfer threshold for each run.
  if (!tileUseSubWindow(rsCtx) && tile.unitBytes <= loadConst(&rsCtx->sdmaThreshold)) return true;
  return false;
}

}  // namespace detail
}  // namespace anvil
}  // namespace gin
}  // namespace nccl

template <>
struct ncclGinApi_PutTile<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                      ncclGinWindow_t srcWin, size_t srcOff, const ncclGinTileDesc& tile,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasCounter, ncclGinCounter_t counterId,
                                      bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::thread_scope required, cuda::thread_scope given,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    using namespace nccl::gin::anvil::detail;
    using nccl::gin::anvil::ipcCopyTile;
    using nccl::utility::loadConst;
    constexpr ncclNetDeviceType kBackend = NCCL_NET_DEVICE_GIN_ANVIL_SDMA;

    ncclGinAnvilSdmaGPUContext* rsCtx = anvilGpuCtx(ctx);
    if (!anvilCtxValid(rsCtx)) return;

    // Contiguous / empty tiles are plain puts: keep every Put optimization.
    if (ncclGinTileIsContiguous(tile) || ncclGinTileEmpty(tile)) {
      if (coop.thread_rank() == 0) {
        const bool hasWins = !ncclGinTileEmpty(tile);
        if (hasWins || signal.type != NCCL_GIN_SIGNAL_TYPE_NONE || hasCounter) {
          ncclGinApi_Put<kBackend>::call(ctx, ncclCoopThread(), peer, hasWins, dstWin, dstOff, srcWin, srcOff,
                                         tile.unitBytes, signal, signalOp, signalOpArg, hasCounter, counterId,
                                         hasDescriptor, descriptor, required, given, optFlags);
        }
      }
      return;
    }
    if (loadConst(&rsCtx->tileDisable) & NCCL_GIN_ANVIL_SDMA_TILE_DISABLE_NATIVE) {
      ncclGinPutTileGeneric<kBackend>(ctx, coop, peer, dstWin, dstOff, srcWin, srcOff, tile, signal, signalOp,
                                      signalOpArg, hasCounter, counterId, hasDescriptor, descriptor, required, given,
                                      optFlags);
      return;
    }

    const int blockId = blockIdx.x + blockIdx.y * gridDim.x;
    // See ncclGinApi_Put: a caller that only guaranteed a weaker scope needs a
    // system fence. Every thread fences its own prior stores.
    if ((required == cuda::thread_scope_system) && (given < required)) {
      NCCL_GIN_THREADFENCE_SYSTEM();
    }

    ncclGinAnvilSdmaMemHandle* dstMh = (ncclGinAnvilSdmaMemHandle*)dstWin;
    ncclGinAnvilSdmaMemHandle* srcMh = (ncclGinAnvilSdmaMemHandle*)srcWin;
    char* srcAddr = reinterpret_cast<char*>(loadConst(&srcMh->baseAddr) + srcOff);
    char* dstAddr = static_cast<char*>(resolveRemotePeerVa(rsCtx, dstMh, peer, dstOff));
    if (dstAddr == nullptr) {
      void* dstSym = reinterpret_cast<void*>(loadConst(&dstMh->baseAddr) + dstOff);
      dstAddr = static_cast<char*>(
        ginAnvilResolvePeerVa(dstSym, peer, loadConst(&rsCtx->ipcTable), loadConst(&rsCtx->ipcTableCount)));
    }

    ::sdma_anvil::SdmaQueueDeviceHandle* handle = nullptr;
    bool issuedSdma = false;
    if (dstAddr != nullptr && srcAddr != nullptr) {
      if (ncclGinTileBytes(tile) > loadConst(&rsCtx->sdmaThreshold)) handle = queueHandle(rsCtx, peer, blockId);
      if (tileUseIpc(rsCtx, tile, handle)) {
        ipcCopyTile(coop, dstAddr, srcAddr, tile);
      } else {
        issuedSdma = postSdmaTile(coop, handle, dstAddr, srcAddr, tile, tileUseSubWindow(rsCtx),
                                  needAgentReleaseFence(required, given));
      }
    }
    // All packets are submitted / all stores released before the completion.
    coop.sync();
    if (coop.thread_rank() == 0) {
      if (issuedSdma) markSdmaDirty(rsCtx, peer, loadConst(&rsCtx->numChannels), effectiveChannel(rsCtx, blockId));
      emitPutCompletion(rsCtx, peer, blockId, &handle, issuedSdma, signal, signalOp, signalOpArg, hasCounter,
                        counterId);
    }
  }
};

template <>
struct ncclGinApi_GetTile<NCCL_NET_DEVICE_GIN_ANVIL_SDMA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin,
                                      size_t remoteOff, ncclGinWindow_t localWin, size_t localOff,
                                      const ncclGinTileDesc& tile, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags = ncclGinOptFlagsDefault) {
    using namespace nccl::gin::anvil::detail;
    using nccl::gin::anvil::ipcCopyTile;
    using nccl::utility::loadConst;
    constexpr ncclNetDeviceType kBackend = NCCL_NET_DEVICE_GIN_ANVIL_SDMA;

    if (ncclGinTileEmpty(tile)) return;
    ncclGinAnvilSdmaGPUContext* rsCtx = anvilGpuCtx(ctx);
    if (!anvilCtxValid(rsCtx)) return;

    if (ncclGinTileIsContiguous(tile)) {
      ncclGinApi_Get<kBackend>::call(ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, tile.unitBytes,
                                     hasDescriptor, descriptor, optFlags);
      return;
    }
    if (loadConst(&rsCtx->tileDisable) & NCCL_GIN_ANVIL_SDMA_TILE_DISABLE_NATIVE) {
      ncclGinGetTileGeneric<kBackend>(ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, tile, hasDescriptor,
                                      descriptor, optFlags);
      return;
    }

    const int blockId = blockIdx.x + blockIdx.y * gridDim.x;
    ncclGinAnvilSdmaMemHandle* remoteMh = (ncclGinAnvilSdmaMemHandle*)remoteWin;
    ncclGinAnvilSdmaMemHandle* localMh = (ncclGinAnvilSdmaMemHandle*)localWin;
    if (remoteMh == nullptr || localMh == nullptr) return;
    char* remoteSrc = static_cast<char*>(resolveRemotePeerVa(rsCtx, remoteMh, peer, remoteOff));
    char* localDst = reinterpret_cast<char*>(loadConst(&localMh->baseAddr) + localOff);
    // Same contract as ncclGinApi_Get: never report success over a stale buffer.
    if (remoteSrc == nullptr || localDst == nullptr) __builtin_trap();

    ::sdma_anvil::SdmaQueueDeviceHandle* handle = nullptr;
    if (ncclGinTileBytes(tile) > loadConst(&rsCtx->sdmaThreshold)) handle = queueHandle(rsCtx, peer, blockId);
    bool issuedSdma = false;
    if (tileUseIpc(rsCtx, tile, handle)) {
      ipcCopyTile(coop, localDst, remoteSrc, tile);
    } else {
      issuedSdma = postSdmaTile(coop, handle, localDst, remoteSrc, tile, tileUseSubWindow(rsCtx));
    }
    coop.sync();
    if (coop.thread_rank() == 0 && issuedSdma) {
      markSdmaDirty(rsCtx, peer, loadConst(&rsCtx->numChannels), effectiveChannel(rsCtx, blockId));
    }
  }
};

#endif  // _NCCL_DEVICE_GIN_ANVIL_SDMA_TILE_H_
