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

// Runs fn on one active lane at a time. Lanes posting to different peers otherwise hold
// half-done posts on several QPs while one lane spins on another, and two such waves deadlock.
// Kept in every sharing mode: the spin strands the wave's other lanes, with or without the SQ lock.
template <typename Fn>
NCCL_DEVICE_INLINE void forEachLaneSerially(Fn&& fn) {
  for (uint64_t lanes = __builtin_amdgcn_read_exec(); lanes; lanes &= lanes - 1) {
    if (__lane_id() == (unsigned)__builtin_ctzll(lanes)) fn();
  }
}

NCCL_DEVICE_INLINE bool tryLockWave(rocshmem::QueuePair* qp) {
#if defined(GDA_MUX) || (defined(GDA_MLX5) && !defined(GDA_IONIC) && !defined(GDA_BNXT))
  return qp->try_lock_wave();
#else
  (void)qp;
  return false;
#endif
}

// All lanes post at once only if each got its SQ lock without waiting, else one at a time.
template <bool threadSafe, typename Post>
NCCL_DEVICE_INLINE void postLanes(rocshmem::QueuePair* qp, Post&& post) {
  if (threadSafe && tryLockWave(qp)) {
    post(std::false_type{});
    qp->unlock();
  } else {
    forEachLaneSerially([&]() { post(std::bool_constant<threadSafe>{}); });
  }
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
    if (coop.thread_rank() == 0)
      nccl::gin::rocshmem_gda::postLanes<threadSafe>(nccl::gin::rocshmem_gda::peerQp(ctx, peer), [&](auto locking) {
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
                      PostOpt{RingDB<false>, ThreadSafe<decltype(locking)::value>});
        } else {
          qp->put_nbi(dstAddr, dstRkey, srcAddr, srcLkey, bytes, wf_info,
                      PostOpt{RingDB<true>, ThreadSafe<decltype(locking)::value>});
        }
      }

      if (hasSignal) {
        if (signalOp == ncclGinSignalInc) signalOpArg = 1;
        auto target = nccl::gin::rocshmem_gda::detail::gdaSignalTarget(rsCtx, peer, signal);
        qp->atomic_add(target.raddr, target.rkey, signalOpArg, wf_info, PostOpt{RingDB<true>, ThreadSafe<decltype(locking)::value>});
        if (hasCounter) {
          atomicAdd((unsigned long long*)&loadConst(&rsCtx->counters)[counterId], 1ULL);
        }
      }
    });
    /* quiet() waits for a completion, so running it in the pass above would hold the
     * wave there until this lane's put lands and cost one round trip per lane. Every
     * lane has posted by here, so the waits overlap. */
    if (hasCounter && !hasSignal && coop.thread_rank() == 0)
      nccl::gin::rocshmem_gda::forEachLaneSerially([&]() {
        ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
        rocshmem::QueuePair* qp = loadConst(loadConst(&rsCtx->qps) + peer);
        qp->quiet(rocshmem::ActiveWFInfo(peer, rocshmem::ThreadScope::thread));
        atomicAdd((unsigned long long*)&loadConst(&rsCtx->counters)[counterId], 1ULL);
      });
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
    if (coop.thread_rank() == 0)
      nccl::gin::rocshmem_gda::postLanes<threadSafe>(nccl::gin::rocshmem_gda::peerQp(ctx, peer), [&](auto locking) {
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
        qp->put_nbi(dstAddr, dstRkey, srcAddr, 0, sizeof(T), wf_info, PostOpt{RingDB<false>, ThreadSafe<decltype(locking)::value>});
      } else {
        qp->put_nbi(dstAddr, dstRkey, srcAddr, 0, sizeof(T), wf_info, PostOpt{RingDB<true>, ThreadSafe<decltype(locking)::value>});
      }

      if (hasSignal) {
        if (signalOp == ncclGinSignalInc) signalOpArg = 1;
        auto target = nccl::gin::rocshmem_gda::detail::gdaSignalTarget(rsCtx, peer, signal);
        qp->atomic_add(target.raddr, target.rkey, signalOpArg, wf_info, PostOpt{RingDB<true>, ThreadSafe<decltype(locking)::value>});
      }
    });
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

template <>
struct ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinSignal_t signalId) {
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    return {nccl::utility::loadConst(&rsCtx->signals) + signalId, 0};
  }
};

template <>
struct ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinSignalDescriptor signal) {
    using nccl::utility::loadConst;
    ncclGinRocshmemGdaGPUContext* rsCtx = nccl::gin::rocshmem_gda::detail::gdaGpuCtx(ctx);
    if (signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED) {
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
