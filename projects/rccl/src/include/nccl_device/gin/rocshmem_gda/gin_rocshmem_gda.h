/*************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _NCCL_DEVICE_GIN_ROCSHMEM_GDA_H_
#define _NCCL_DEVICE_GIN_ROCSHMEM_GDA_H_

#include "../gin_device_common.h"
#include "gin_rocshmem_device_host_common_gda.h"
#include "gda/queue_pair_provider.hpp"


namespace nccl {
namespace gin {
namespace rocshmem_gda {
namespace detail {
NCCL_DEVICE_INLINE ncclGinRocshmemGdaGPUContext* gdaGpuCtx(ncclGinCtx ctx) {
  return &reinterpret_cast<ncclGinRocshmemGdaGPUContext*>(ctx.handle)[ctx.contextId];
}

struct GdaSignalTarget {
  uintptr_t raddr;
  uint32_t rkey;
};

// Remote cell a signal increments on peer. vaSignal and indexedSignal share a
// union, so the descriptor type must pick the field that is read.
NCCL_DEVICE_INLINE GdaSignalTarget gdaSignalTarget(ncclGinRocshmemGdaGPUContext* rsCtx, int peer,
                                                   const ncclGinSignalDescriptor& signal) {
  using nccl::utility::loadConst;
  if (signal.type == NCCL_GIN_SIGNAL_TYPE_VA) {
    ncclGinRocshmemGdaMemHandle* mh = (ncclGinRocshmemGdaMemHandle*)signal.vaSignal.signalWindow;
    return {loadConst(loadConst(&mh->remote_vas) + peer) + signal.vaSignal.signalOffset,
            loadConst(loadConst(&mh->rkeys) + peer)};
  }
  return {loadConst(loadConst(&rsCtx->signal_raddrs) + peer) + sizeof(uint64_t) * signal.indexedSignal.signalId,
          loadConst(loadConst(&rsCtx->signal_rkeys) + peer)};
}

// Adds `add` to `signal` on `peer` after the work already on qp: an RDMA atomic, or a write-only signal total.
template <bool threadSafe>
NCCL_DEVICE_INLINE void postSignal(ncclGinRocshmemGdaGPUContext* rsCtx, rocshmem::QueuePair* qp, int peer,
                                   const ncclGinSignalDescriptor& signal, uint64_t add,
                                   const rocshmem::ActiveWFInfo& wf_info) {
  using nccl::utility::loadConst;
  using rocshmem::PostOpt, rocshmem::RingDB, rocshmem::ThreadSafe;
  if (!loadConst(&rsCtx->writeOnly)) {
    auto target = gdaSignalTarget(rsCtx, peer, signal);
    qp->atomic_add(target.raddr, target.rkey, add, wf_info, PostOpt{RingDB<true>, ThreadSafe<threadSafe>});
    return;
  }
  // A VA signal is one cell in a window, with no slot per sender (the plugin warns when this mode is on).
  if (signal.type != NCCL_GIN_SIGNAL_TYPE_INDEXED) __builtin_trap();
  static_assert(rocshmem::QueuePair::can_inline<rocshmem::QueuePair::OpCode::RDMA_WRITE>(sizeof(uint64_t)),
                "a write-only signal total must inline into the WQE");
  const uint32_t id = signal.indexedSignal.signalId;
  const int rank = loadConst(&rsCtx->rank);
  const int nRanks = loadConst(&rsCtx->nRanks);
  uint64_t* sent = loadConst(&rsCtx->signalSent) + (size_t)peer * loadConst(&rsCtx->nSignals) + id;
  const uintptr_t raddr = loadConst(loadConst(&rsCtx->signal_raddrs) + peer) +
                          sizeof(uint64_t) * ((size_t)id * (size_t)nRanks + (size_t)rank);
  const uint32_t rkey = loadConst(loadConst(&rsCtx->signal_rkeys) + peer);
  // Takes this rank's new total for (peer, signal) and writes it into its slot; lkey 0: put_nbi copies it inline.
  auto postTotal = [&](const rocshmem::ActiveWFInfo& wf) {
    uint64_t total = __scoped_atomic_load_n(sent, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + add;
    __scoped_atomic_store_n(sent, total, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    qp->put_nbi(raddr, rkey, reinterpret_cast<uintptr_t>(&total), 0, sizeof(total), wf,
                PostOpt{RingDB<true>, ThreadSafe<threadSafe>});
  };
  if NCCL_IF_CONSTEXPR (!threadSafe) {
    postTotal(wf_info);
    return;
  }
  // Under the peer's lock, so totals reach the slot in increasing order. Lock, post and release all sit in the
  // branch that won the lock: a lane holding it must not wait at a reconvergence point for lanes of its wavefront
  // spinning on locks other wavefronts hold. wf_info is rebuilt for the lanes that won.
  uint32_t* lock = loadConst(&rsCtx->signalLocks) + peer;
  for (bool done = false; !done;) {
    uint32_t expected = 0;
    if (__scoped_atomic_compare_exchange_n(lock, &expected, 1u, /*weak=*/false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED,
                                           __MEMORY_SCOPE_DEVICE)) {
      rocshmem::ActiveWFInfo held = wf_info;
      held.update(peer, wf_info.scope);
      postTotal(held);
      __scoped_atomic_store_n(lock, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      done = true;
    } else {
      __builtin_amdgcn_s_sleep(1);
    }
  }
}
}  // namespace detail

// On ionic the completion check compares 24-bit sequence numbers, so Wait must poll before 2^23 more WQEs
// complete on the queue pair past target, or it stops seeing the request finish.
struct ncclGinRocshmemGdaRequest {
  uint64_t target;
  int peer;
};
static_assert(sizeof(ncclGinRocshmemGdaRequest) <= sizeof(ncclGinRequest_t),
              "ncclGinRocshmemGdaRequest must fit in ncclGinRequest_t");

NCCL_DEVICE_INLINE rocshmem::QueuePair* peerQp(ncclGinCtx ctx, int peer) {
  using nccl::utility::loadConst;
  ncclGinRocshmemGdaGPUContext* rsCtx = detail::gdaGpuCtx(ctx);
  return loadConst(loadConst(&rsCtx->qps) + peer);
}

// Only a load, so lanes sharing a queue pair can call it without grouping.
NCCL_DEVICE_INLINE uint64_t quietTarget(ncclGinCtx ctx, int peer) {
  return peerQp(ctx, peer)->cq_target();
}

// Polls instead of calling quiet(), which also waits for work posted after target and can't return on abort.
// Each lane polls its own queue pair, since lanes with the same peer can hold different GIN contexts.
template <bool HasTimeout>
NCCL_DEVICE_INLINE ncclResult_t quietPeer(ncclGinCtx ctx, int peer, uint64_t target, uint32_t* abortFlag,
                                          uint64_t startCycle, uint64_t timeoutCycles) {
  using nccl::utility::testAbort;
  rocshmem::QueuePair* qp = peerQp(ctx, peer);
  uint32_t steps = 0;
  while (!qp->poll_cq_once(target)) {
    if NCCL_IF_CONSTEXPR (HasTimeout) {
      if (clock64() - startCycle >= timeoutCycles) return ncclTimeout;
    }
    if (testAbort(abortFlag, steps)) return ncclSuccess;
  }
  return ncclSuccess;
}

}  // namespace rocshmem_gda
}  // namespace gin
}  // namespace nccl

template <>
struct ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  template <bool threadSafe, typename Coop>
  NCCL_DEVICE_INLINE static void callImpl(ncclGinCtx ctx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin,
                                          size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                          ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                          uint64_t signalOpArg, bool hasCounter, ncclGinCounter_t counterId,
                                          cuda::thread_scope required, cuda::thread_scope given) {
    using nccl::utility::loadConst;
    using rocshmem::PostOpt, rocshmem::RingDB, rocshmem::ThreadSafe;
    bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;

    coop.sync();
    if (coop.thread_rank() == 0) {
      ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
      rocshmem::QueuePair* qp = loadConst(loadConst(&rsCtx->qps) + peer);
      rocshmem::ActiveWFInfo wf_info(peer, rocshmem::ThreadScope::thread);

      // HIP thread_scope (hip_compat.h): system is the MAX value, so a caller that
      // only guaranteed a weaker scope has given < required -> add a system fence.
      if ((required == cuda::thread_scope_system) && (given < required)) {
        NCCL_GIN_THREADFENCE_SYSTEM();
      }

      // Skip zero-length RDMA writes (0-byte put_nbi can stall quiet()/flush() -> deadlock); signal still delivered, matching native rocSHMEM/PROXY.
      if (hasWins && bytes != 0) {
        ncclGinRocshmemGdaMemHandle* dstMh = (ncclGinRocshmemGdaMemHandle*)dstWin;
        ncclGinRocshmemGdaMemHandle* srcMh = (ncclGinRocshmemGdaMemHandle*)srcWin;

        uintptr_t dstAddr = loadConst(loadConst(&dstMh->remote_vas) + peer) + dstOff;
        uintptr_t srcAddr = loadConst(&srcMh->local_va) + srcOff;
        uint32_t dstRkey = loadConst(loadConst(&dstMh->rkeys) + peer);
        uint32_t srcLkey = loadConst(&srcMh->lkey);

        // GIN API design prevents us from determining at compile-time whether we have a signal
        if (hasSignal) {
          qp->put_nbi(dstAddr, dstRkey, srcAddr, srcLkey, bytes, wf_info,
                      PostOpt{RingDB<false>, ThreadSafe<threadSafe>});
        } else {
          qp->put_nbi(dstAddr, dstRkey, srcAddr, srcLkey, bytes, wf_info,
                      PostOpt{RingDB<true>, ThreadSafe<threadSafe>});
        }
      }

      if (hasSignal) {
        if (signalOp == ncclGinSignalInc) signalOpArg = 1;
        nccl::gin::rocshmem_gda::detail::postSignal<threadSafe>(rsCtx, qp, peer, signal, signalOpArg, wf_info);
      } else if (hasCounter) {
        qp->quiet(wf_info);
      }

      if (hasCounter) {
        atomicAdd((unsigned long long*)&loadConst(&rsCtx->counters)[counterId], 1ULL);
      }
    }
    coop.sync();
  }

  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin,
                                      size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasCounter, ncclGinCounter_t counterId, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::thread_scope required,
                                      cuda::thread_scope given, uint32_t optFlags = ncclGinOptFlagsDefault) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)optFlags;
    // THREAD == exclusive QP ownership -> safe to drop the SQ lock. GPU and CTA
    // sharing both keep the lock (rocSHMEM only has agent-scope locks; there is no
    // cheaper CTA-scope variant to exploit yet).
    if ((ncclGinResourceSharingMode)ctx.resourceSharingMode == NCCL_GIN_RESOURCE_SHARING_THREAD) {
      callImpl<false>(ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, signal, signalOp, signalOpArg,
                      hasCounter, counterId, required, given);
    } else {
      callImpl<true>(ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, signal, signalOp, signalOpArg,
                     hasCounter, counterId, required, given);
    }
  }
};

template <>
struct ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  template <bool threadSafe, typename Coop, typename T>
  NCCL_DEVICE_INLINE static void callImpl(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                          T srcVal, ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                          uint64_t signalOpArg, cuda::thread_scope required, cuda::thread_scope given) {
    using nccl::utility::loadConst;
    using rocshmem::PostOpt, rocshmem::RingDB, rocshmem::ThreadSafe;
    bool hasSignal = signal.type != NCCL_GIN_SIGNAL_TYPE_NONE;

    coop.sync();
    if (coop.thread_rank() == 0) {
      ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
      rocshmem::QueuePair* qp = loadConst(loadConst(&rsCtx->qps) + peer);
      rocshmem::ActiveWFInfo wf_info(peer, rocshmem::ThreadScope::thread);

      ncclGinRocshmemGdaMemHandle* dstMh = (ncclGinRocshmemGdaMemHandle*)dstWin;
      uintptr_t dstAddr = loadConst(loadConst(&dstMh->remote_vas) + peer) + dstOff;
      uintptr_t srcAddr = reinterpret_cast<uintptr_t>(&srcVal);
      uint32_t dstRkey = loadConst(loadConst(&dstMh->rkeys) + peer);

      // HIP thread_scope (hip_compat.h): system is the MAX value, so a caller that
      // only guaranteed a weaker scope has given < required -> add a system fence.
      if ((required == cuda::thread_scope_system) && (given < required)) {
        NCCL_GIN_THREADFENCE_SYSTEM();
      }

      // lkey=0: put_nbi copies srcVal inline into the WQE
      // (inline_threshold >= sizeof(T)), so no registered MR is needed.
      static_assert(rocshmem::QueuePair::can_inline<rocshmem::QueuePair::OpCode::RDMA_WRITE>(sizeof(T)),
                    "ncclGin::putValue must inline srcVal into WQE");
      // GIN API design prevents us from determining at compile-time whether we have a signal
      if (hasSignal) {
        qp->put_nbi(dstAddr, dstRkey, srcAddr, 0, sizeof(T), wf_info, PostOpt{RingDB<false>, ThreadSafe<threadSafe>});
      } else {
        qp->put_nbi(dstAddr, dstRkey, srcAddr, 0, sizeof(T), wf_info, PostOpt{RingDB<true>, ThreadSafe<threadSafe>});
      }

      if (hasSignal) {
        if (signalOp == ncclGinSignalInc) signalOpArg = 1;
        nccl::gin::rocshmem_gda::detail::postSignal<threadSafe>(rsCtx, qp, peer, signal, signalOpArg, wf_info);
      }
    }
    coop.sync();
  }

  template <typename Coop, typename T>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                      T srcVal, ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::thread_scope required, cuda::thread_scope given,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)optFlags;
    if ((ncclGinResourceSharingMode)ctx.resourceSharingMode == NCCL_GIN_RESOURCE_SHARING_THREAD) {
      callImpl<false>(ctx, coop, peer, dstWin, dstOff, srcVal, signal, signalOp, signalOpArg, required, given);
    } else {
      callImpl<true>(ctx, coop, peer, dstWin, dstOff, srcVal, signal, signalOp, signalOpArg, required, given);
    }
  }
};

template <>
struct ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinCounter_t counterId) {
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    return {nccl::utility::loadConst(&rsCtx->counters) + counterId, 0};
  }
};

template <>
struct ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinCounter_t counterId) {
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    nccl::utility::loadConst(&rsCtx->counters)[counterId] = 0;
  }
};

// With write-only signals, ptr is the signal's first slot and offset its sum at the last reset.
template <>
struct ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinSignal_t signalId) {
    using nccl::utility::loadConst;
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    if (!loadConst(&rsCtx->writeOnly)) return {loadConst(&rsCtx->signals) + signalId, 0};
    uint64_t base = __scoped_atomic_load_n(loadConst(&rsCtx->signalBase) + signalId, __ATOMIC_RELAXED,
                                           __MEMORY_SCOPE_DEVICE);
    return {loadConst(&rsCtx->signals) + (size_t)signalId * (size_t)loadConst(&rsCtx->nRanks), base};
  }
};

// With write-only signals, a signal is the sum of its slots, one per sender. The slots are loaded relaxed so the
// loads overlap, and one fence after them gives the order `ord` asked for, instead of one per slot.
template <>
struct ncclGinApi_LoadSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static uint64_t call(ncclGinCtx ctx, ncclGinOffsetPtr sig, cuda::memory_order ord) {
    using nccl::utility::loadConst;
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    if (!loadConst(&rsCtx->writeOnly)) return cuda::atomic_ref<uint64_t>{*sig.ptr}.load(ord);
    const int nRanks = loadConst(&rsCtx->nRanks);
    uint64_t sum = 0;
#pragma unroll 4
    for (int r = 0; r < nRanks; r++) sum += cuda::atomic_ref<uint64_t>{sig.ptr[r]}.load(cuda::memory_order_relaxed);
    if (ord != cuda::memory_order_relaxed) cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
    return sum;
  }
};

template <>
struct ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinSignalDescriptor signal) {
    using nccl::utility::loadConst;
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    if (signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED && loadConst(&rsCtx->writeOnly)) {
      // Senders keep counting from their totals, so a reset records the current sum instead of zeroing slots.
      const ncclGinSignal_t id = signal.indexedSignal.signalId;
      auto sig = ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ctx, id);
      uint64_t sum =
        ncclGinApi_LoadSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA>::call(ctx, sig, cuda::memory_order_relaxed);
      __scoped_atomic_store_n(loadConst(&rsCtx->signalBase) + id, sum, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    } else if (signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED) {
      loadConst(&rsCtx->signals)[signal.indexedSignal.signalId] = 0;
    } else if (signal.type == NCCL_GIN_SIGNAL_TYPE_VA) {
      ncclGinRocshmemGdaMemHandle* mh = (ncclGinRocshmemGdaMemHandle*)signal.vaSignal.signalWindow;
      *reinterpret_cast<uint64_t*>(loadConst(&mh->local_va) + signal.vaSignal.signalOffset) = 0;
    }
  }
};

template <>
struct ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::memory_order ord, uint32_t* abortFlag) {
    (void)hasDescriptor;
    (void)descriptor;
    using nccl::gin::rocshmem_gda::quietPeer;
    using nccl::gin::rocshmem_gda::quietTarget;
#pragma unroll 1
    for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size()) {
      (void)quietPeer</*HasTimeout=*/false>(ctx, peer, quietTarget(ctx, peer), abortFlag, 0, 0);
    }
    cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
  }
  template <typename Coop>
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx ctx, Coop coop, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    (void)hasDescriptor;
    (void)descriptor;
    using nccl::gin::rocshmem_gda::quietPeer;
    using nccl::gin::rocshmem_gda::quietTarget;
    uint64_t startCycle = clock64();
#pragma unroll 1
    for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size()) {
      ncclResult_t ret =
        quietPeer</*HasTimeout=*/true>(ctx, peer, quietTarget(ctx, peer), abortFlag, startCycle, timeoutCycles);
      if (ret != ncclSuccess) return ret;
    }
    cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
    return ncclSuccess;
  }
};

template <>
struct ncclGinApi_Get<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx, Coop, int, ncclGinWindow_t, size_t, ncclGinWindow_t, size_t, size_t,
                                      bool, ncclGinDescriptorSmem*, uint32_t = ncclGinOptFlagsDefault) {
    __builtin_trap();
  }
};

template <>
struct ncclGinApi_FlushAsync<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, int peer, ncclGinRequest_t* outRequest, bool,
                                      ncclGinDescriptorSmem*, uint32_t) {
    auto* request = reinterpret_cast<nccl::gin::rocshmem_gda::ncclGinRocshmemGdaRequest*>(outRequest);
    request->peer = peer;
    request->target = nccl::gin::rocshmem_gda::quietTarget(ctx, peer);
  }
};

template <>
struct ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinRequest_t& request, bool, ncclGinDescriptorSmem*,
                                      cuda::memory_order ord, uint32_t* abortFlag) {
    auto& req = reinterpret_cast<nccl::gin::rocshmem_gda::ncclGinRocshmemGdaRequest&>(request);
    (void)nccl::gin::rocshmem_gda::quietPeer</*HasTimeout=*/false>(ctx, req.peer, req.target, abortFlag, 0, 0);
    cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
  }
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx ctx, ncclGinRequest_t& request, bool, ncclGinDescriptorSmem*,
                                              cuda::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles) {
    auto& req = reinterpret_cast<nccl::gin::rocshmem_gda::ncclGinRocshmemGdaRequest&>(request);
    ncclResult_t ret = nccl::gin::rocshmem_gda::quietPeer</*HasTimeout=*/true>(ctx, req.peer, req.target, abortFlag,
                                                                               clock64(), timeoutCycles);
    cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
    return ret;
  }
};

// A signal does not order earlier Puts; keep the per-peer flush.
template <>
struct ncclGinApi_FlushesAllPutsOnAnySignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx) {
    return false;
  }
};

// Mirrors ginRocshmemGdaGetGinProperties()'s supportsStrongSignals on the host side.
template <>
struct ncclGinApi_SupportsStrongSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx) {
    return true;
  }
};

// Mirrors ginRocshmemGdaGetGinProperties()'s barrierOptions on the host side.
template <>
struct ncclGinApi_BarrierOptions<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static ncclGinBarrierOptions_t call(ncclGinCtx) {
    return NCCL_GIN_BARRIER_DEFAULT;
  }
};

#endif /* _NCCL_DEVICE_GIN_ROCSHMEM_GDA_H_ */
