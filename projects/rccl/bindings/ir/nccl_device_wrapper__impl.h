/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/
#ifndef _NCCL_DEVICE_WRAPPER__IMPL_H_
#define _NCCL_DEVICE_WRAPPER__IMPL_H_

/*
 * NCCL Device API force instantiation and C style APIs for LLVM IR generation
 */

// nccl_device_wrapper.h must come first: it installs the bitcode-build linkage override
// (always_inline, external) that the device-API definitions in nccl_device.h
// below are then compiled with, so the library emits real symbols.
#include "nccl_device_wrapper.h"
// The bitcode library is device-only: suppress "nccl_device/host.h" by
// pre-defining its include guard, so the host entrypoints never enter this TU.
#define _NCCL_DEVICE_HOST_H_
#include "nccl_device.h"
#ifdef NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER
#error "nccl_device/host.h leaked in: its include guard was renamed, update the #define above"
#endif
// [RCCL] util.h moved to src/ upstream; this file stays at the bindings/ir root.
#include "src/util.h"
#include <new>
#if NCCL_GIN_ANVIL_SDMA_ENABLE
// [RCCL] Experimental armed puts, exported below as ncclGinArmed*_P.
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h"
#endif

/* ---- FLYDSL_GIN_COMPAT_2327: legacy GIN C wrappers (removed upstream in
 * the NCCL v2.32.6 merge) re-provided as file-local forwarders onto the
 * native ncclGin methods. Bodies mirror bindings/ir/src/gin.h (ncclIrGin*).
 * static + no extern "C": these are NOT exported; only the _P shims are. */
#if defined(__CUDACC__) || defined(__HIPCC__)
struct ncclFlyGinRemote {
  ncclGinSignalDescriptor signal;
  ncclGinSignalOp_t op;
  uint64_t arg;
};
static __device__ __forceinline__ ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin const&,
                                                                                      ncclFlyGinRemote a) {
  return a.signal;
}
static __device__ __forceinline__ ncclGinSignalOp_t ncclGin_getSignalOp(ncclFlyGinRemote a) {
  return a.op;
}
static __device__ __forceinline__ uint64_t ncclGin_getSignalOpArg(ncclFlyGinRemote a) {
  return a.arg;
}
struct ncclFlyGinLocal {
  bool isCounter;
  ncclGinCounter_t counter;
};
static __device__ __forceinline__ bool ncclGin_isCounter(ncclFlyGinLocal a) {
  return a.isCounter;
}
static __device__ __forceinline__ ncclGinCounter_t ncclGin_getCounterId(ncclGin const&, ncclFlyGinLocal a) {
  return a.counter;
}

static __device__ __forceinline__ ncclFlyGinRemote ncclFlyRemote(
  ncclGin_C const* net, bool isSignal, ncclGinSignal_t signalId, ncclGinSignalOp_t op, uint64_t arg) {
  ncclFlyGinRemote r{};
  r.signal.type = isSignal ? NCCL_GIN_SIGNAL_TYPE_INDEXED : NCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    r.signal.indexedSignal.signalId = signalId;
    r.signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  r.op = op;
  r.arg = arg;
  return r;
}

static __device__ inline void ncclGin_C_init(ncclGin_C* net, unsigned backendMask, ncclDevComm const& comm, int ctx) {
  ::new (net) ncclGin_C(comm, backendMask, ctx, NCCL_GIN_RESOURCE_SHARING_GPU);
}
static __device__ inline void ncclGin_C_initWithResourceSharingMode(
  ncclGin_C* net, unsigned backendMask, ncclDevComm const& comm, int ctx, ncclGinResourceSharingMode rsm) {
  ::new (net) ncclGin_C(comm, backendMask, ctx, rsm);
}
static __device__ inline uint64_t ncclGinReadSignal(ncclGin_C* net, ncclGinSignal_t s, int bits,
                                                    cuda::memory_order ord) {
  return static_cast<ncclGin const&>(*net).readSignal(s, bits, ord);
}
static __device__ inline uint64_t ncclGinReadCounter(ncclGin_C* net, ncclGinCounter_t c, int bits,
                                                     cuda::memory_order ord) {
  return static_cast<ncclGin const&>(*net).readCounter(c, bits, ord);
}
static __device__ inline void ncclGinResetSignal(ncclGin_C* net, ncclGinSignal_t s) {
  static_cast<ncclGin const&>(*net).resetSignal(s);
}
static __device__ inline void ncclGinResetCounter(ncclGin_C* net, ncclGinCounter_t c) {
  static_cast<ncclGin const&>(*net).resetCounter(c);
}
static __device__ inline void ncclGinFlush(ncclGin_C* net, ncclCoopAny coop, cuda::memory_order ord) {
  static_cast<ncclGin const&>(*net).flush(coop, ord);
}
static __device__ inline void ncclGinWaitSignal(ncclGin_C* net, ncclCoopAny coop, ncclGinSignal_t s, uint64_t least,
                                                int bits, cuda::memory_order ord) {
  static_cast<ncclGin const&>(*net).waitSignal(coop, s, least, bits, ord);
}
static __device__ inline void ncclGinWaitCounter(ncclGin_C* net, ncclCoopAny coop, ncclGinCounter_t c, uint64_t least,
                                                 int bits, cuda::memory_order ord) {
  static_cast<ncclGin const&>(*net).waitCounter(coop, c, least, bits, ord);
}
static __device__ inline uint64_t* ncclGinGetSignalShadowPtr(ncclGin_C* net, ncclGinSignal_t s) {
  return static_cast<ncclGin const&>(*net).getSignalShadowPtr(s);
}
static __device__ inline void ncclGinPut(ncclGin_C* net, ncclTeam team, int peer, ncclWindow_t dstWin, size_t dstOffset,
                                         ncclWindow_t srcWin, size_t srcOffset, size_t bytes, bool isSignal,
                                         ncclGinSignal_t signalId, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                         bool isCounter, ncclGinCounter_t counterId, ncclCoopAny coop,
                                         bool isDescriptor, ncclGinDescriptorSmem* descriptor,
                                         cuda::thread_scope givenRelease, cuda::thread_scope requiredRelease) {
  (void)isDescriptor;
  (void)descriptor;  /* callers always pass false/nullptr */
  static_cast<ncclGin const&>(*net).put(team, peer, dstWin, dstOffset, srcWin, srcOffset, bytes,
                                        ncclFlyRemote(net, isSignal, signalId, signalOp, signalOpArg),
                                        ncclFlyGinLocal{isCounter, counterId}, coop, ncclGin_None{}, givenRelease,
                                        requiredRelease);
}
static __device__ inline void ncclGinPutValue(ncclGin_C* net, ncclTeam team, int peer, ncclWindow_t dstWin,
                                              size_t dstOffset, uint64_t value, size_t size, bool isSignal,
                                              ncclGinSignal_t signalId, ncclGinSignalOp_t signalOp,
                                              uint64_t signalOpArg, ncclCoopAny coop, bool isDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::thread_scope givenRelease,
                                              cuda::thread_scope requiredRelease) {
  (void)isDescriptor;
  (void)descriptor;
  auto const& g = static_cast<ncclGin const&>(*net);
  auto ra = ncclFlyRemote(net, isSignal, signalId, signalOp, signalOpArg);
  // Any other size sends nothing: writing 8 bytes instead would overwrite the peer's memory past the value.
  switch (size) {
  case 1:
    g.putValue(team, peer, dstWin, dstOffset, (uint8_t)value, ra, coop, ncclGin_None{}, givenRelease, requiredRelease);
    break;
  case 2:
    g.putValue(team, peer, dstWin, dstOffset, (uint16_t)value, ra, coop, ncclGin_None{}, givenRelease, requiredRelease);
    break;
  case 4:
    g.putValue(team, peer, dstWin, dstOffset, (uint32_t)value, ra, coop, ncclGin_None{}, givenRelease, requiredRelease);
    break;
  case 8:
    g.putValue(team, peer, dstWin, dstOffset, (uint64_t)value, ra, coop, ncclGin_None{}, givenRelease, requiredRelease);
    break;
  default:
    break;
  }
}
static __device__ inline void ncclGinSignal(ncclGin_C* net, ncclTeam team, int peer, bool isSignal,
                                            ncclGinSignal_t signalId, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                            ncclCoopAny coop, bool isDescriptor, ncclGinDescriptorSmem* descriptor,
                                            cuda::thread_scope givenRelease, cuda::thread_scope requiredRelease) {
  (void)isDescriptor;
  (void)descriptor;
  static_cast<ncclGin const&>(*net).signal(team, peer, ncclFlyRemote(net, isSignal, signalId, signalOp, signalOpArg),
                                           coop, ncclGin_None{}, givenRelease, requiredRelease);
}
#endif /* FLYDSL_GIN_COMPAT_2327 */

#if defined(__CUDACC__) || defined(__HIPCC__)
/* Session size and alignment getters */
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE size_t ncclLsaBarrierSession_C_size() { return sizeof(ncclLsaBarrierSession_C); }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE size_t ncclGinBarrierSession_C_size() { return sizeof(ncclGinBarrierSession_C); }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE size_t ncclBarrierSession_C_size()    { return sizeof(ncclBarrierSession_C); }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE size_t ncclLsaBarrierSession_C_alignof() { return alignof(ncclLsaBarrierSession_C); }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE size_t ncclGinBarrierSession_C_alignof() { return alignof(ncclGinBarrierSession_C); }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE size_t ncclBarrierSession_C_alignof()    { return alignof(ncclBarrierSession_C); }

/* ncclDevComm field accessors */
NCCL_IR_EXPORT int                  ncclDevComm_Rank(ncclDevComm const* comm)                 { return comm->rank; }
NCCL_IR_EXPORT int                  ncclDevComm_NRanks(ncclDevComm const* comm)               { return comm->nRanks; }
NCCL_IR_EXPORT int                  ncclDevComm_LsaRank(ncclDevComm const* comm)              { return comm->lsaRank; }
NCCL_IR_EXPORT int                  ncclDevComm_LsaSize(ncclDevComm const* comm)              { return comm->lsaSize; }
/* Bindings copy the host ncclDevComm into device memory by their own struct
   layout; this lets them check that layout is not smaller than RCCL's. */
NCCL_IR_EXPORT unsigned long long   ncclDevComm_sizeof()                                      { return (unsigned long long)sizeof(ncclDevComm); }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE ncclLsaBarrierHandle ncclDevComm_LsaBarrier(ncclDevComm const* comm)            { return comm->lsaBarrier; }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE ncclGinBarrierHandle ncclDevComm_RailGinBarrier(ncclDevComm const* comm)        { return comm->railGinBarrier; }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE ncclLsaBarrierHandle ncclDevComm_HybridLsaBarrier(ncclDevComm const* comm)      { return comm->hybridLsaBarrier; }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE ncclGinBarrierHandle ncclDevComm_HybridRailGinBarrier(ncclDevComm const* comm)  { return comm->hybridRailGinBarrier; }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE ncclGinBarrierHandle ncclDevComm_WorldGinBarrier(ncclDevComm const* comm)       { return comm->worldGinBarrier; }
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE ncclMultimemHandle   ncclDevComm_LsaMultimem(ncclDevComm const* comm)           { return comm->lsaMultimem; }

NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void* ncclGetPeerPointerTeam(ncclWindow_t w, size_t offset, ncclTeam tm, int peer) {
    return ncclGetPeerPointer(w, offset, tm, peer);
}

/* coop */
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclCoopAnyInitThread(ncclCoopAny* coop) {
    ::new (coop) ncclCoopAny(ncclCoopThread());
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclCoopAnyInitWarp(ncclCoopAny* coop) {
    ::new (coop) ncclCoopAny(ncclCoopWarp());
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclCoopAnyInitLanes(ncclCoopAny* coop, ncclCoopMask_t lane_mask) {
    ::new (coop) ncclCoopAny(ncclCoopLanes(lane_mask));
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclCoopAnyInitWarpSpan(
    ncclCoopAny* coop, int warp0, int nWarps, int id, void* barrierLds) {
    ::new (coop) ncclCoopAny(
        ncclCoopWarpSpan(warp0, nWarps, id, static_cast<ncclCoopNamedBarrierSlot*>(barrierLds)));
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclCoopAnyInitCta(ncclCoopAny* coop) {
    ::new (coop) ncclCoopAny(ncclCoopCta());
}

NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE int ncclCoopThreadRank(const ncclCoopAny* coop) {
    return coop->thread_rank();
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE int ncclCoopSize(const ncclCoopAny* coop) {
    return coop->size();
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE int ncclCoopNumThreads(const ncclCoopAny* coop) {
    return coop->num_threads();
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclCoopSync(const ncclCoopAny* coop) {
    const_cast<ncclCoopAny*>(coop)->sync();
}

/* lsa barrier session */
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclLsaBarrierSessionInit(
    ncclLsaBarrierSession_C* session,
    ncclCoopAny coop,
    ncclDevComm const& comm,
    ncclTeam team,
    ncclLsaBarrierHandle handle,
    uint32_t index,
    bool multimem,
    ncclMultimemHandle mmHandle) {
    ::new (&(session->bar)) ncclLsaBarrierSession<ncclCoopAny>(coop, comm, team, handle, index, multimem, mmHandle);
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE
void ncclLsaBarrierSessionArrive(ncclLsaBarrierSession_C* session, ncclCoopAny coop, cuda::memory_order order) {
    session->bar.arrive(coop, order);
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE
void ncclLsaBarrierSessionWait(ncclLsaBarrierSession_C* session, ncclCoopAny coop, cuda::memory_order order) {
    session->bar.wait(coop, order);
}
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE
void ncclLsaBarrierSessionSync(ncclLsaBarrierSession_C* session, ncclCoopAny coop, cuda::memory_order order) {
    session->bar.sync(coop, order);
}
NCCL_IR_EXPORT
void ncclLsaBarrierSessionDestroy(ncclLsaBarrierSession_C* session) {
    using Session = ncclLsaBarrierSession<ncclCoopAny>;
    session->bar.~Session();
}

/* GIN barrier session */
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclGinBarrierSessionInit(
    ncclGinBarrierSession_C* session,
    ncclCoopAny coop,
    ncclGin_C const* net,
    ncclTeam team,
    ncclGinBarrierHandle handle,
    uint32_t index) {
    ::new (&(session->bar)) ncclGinBarrierSession<ncclCoopAny>(coop, static_cast<ncclGin const&>(*net), team, handle, index);
}

NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclGinBarrierSessionInitAllContexts(
    ncclGinBarrierSession_C* session,
    ncclCoopAny coop,
    ncclDevComm const& comm,
    ncclTeam team,
    ncclGinBarrierHandle handle,
    uint32_t index) {
    ::new (&(session->bar)) ncclGinBarrierSession<ncclCoopAny>(coop, ncclGinAllContexts(comm), team, handle, index);
}

NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclGinBarrierSessionSync(
    ncclGinBarrierSession_C* session,
    ncclCoopAny coop,
    cuda::memory_order order,
    ncclGinFenceLevel fence) {
    session->bar.sync(coop, order, fence);
}
NCCL_IR_EXPORT
void ncclGinBarrierSessionDestroy(ncclGinBarrierSession_C* session) {
    using Session = ncclGinBarrierSession<ncclCoopAny>;
    session->bar.~Session();
}

/* Barrier Session*/
NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclBarrierSessionInit(
    ncclBarrierSession_C* session,
    ncclCoopAny coop,
    ncclTeam innerTeam,
    ncclTeam outerTeam,
    ncclGin_C const* net,
    ncclLsaBarrierHandle const innerBarHandle,
    ncclGinBarrierHandle const outerBarHandle,
    uint32_t index,
    bool multimem, ncclMultimemHandle const innerMmHandle) {
    ::new (&(session->bar)) ncclBarrierSession<ncclCoopAny>(coop, innerTeam, outerTeam, static_cast<ncclGin const&>(*net),
           innerBarHandle, outerBarHandle, index, multimem, innerMmHandle);
}

NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclBarrierSessionSync(
    ncclBarrierSession_C* session,
    ncclCoopAny coop,
    cuda::memory_order order,
    ncclGinFenceLevel fence) {
    session->bar.sync(coop, order, fence);
}
NCCL_IR_EXPORT
void ncclBarrierSessionDestroy(ncclBarrierSession_C* session) {
    using Session = ncclBarrierSession<ncclCoopAny>;
    session->bar.~Session();
}

// ReduceCopy APIs
#define NCCL_IR_DEFINE_ncclLsaReduceSum(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclLsaReduceSum_##suffix( \
      ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset, \
      type* dst, size_t count, ncclTeam team) { \
    ncclLsaReduceSum<type, ncclCoopAny, size_t>( \
        coop, srcWindow, srcOffset, dst, count, team); \
  }
#define NCCL_IR_DEFINE_ncclMultimemReduceSum(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclMultimemReduceSum_##suffix( \
      ncclCoopAny coop, type* mcSrc, type* dst, size_t count) { \
    ncclMultimemReduceSum<type, ncclCoopAny, size_t>( \
        coop, mcSrc, dst, count); \
  }
#define NCCL_IR_DEFINE_ncclLsaCopy(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclLsaCopy_##suffix( \
      ncclCoopAny coop, type* src, ncclWindow_t dstWindow, \
      size_t dstOffset, size_t count, ncclTeam team) { \
    ncclLsaCopy<type, ncclCoopAny, size_t>( \
        coop, src, dstWindow, dstOffset, count, team); \
  }
#define NCCL_IR_DEFINE_ncclMultimemCopy(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclMultimemCopy_##suffix( \
      ncclCoopAny coop, type* src, type* mcDst, size_t count) { \
    ncclMultimemCopy<type, ncclCoopAny, size_t>( \
        coop, src, mcDst, count); \
  }
#define NCCL_IR_DEFINE_ncclLsaReduceSumCopy(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclLsaReduceSumCopy_##suffix( \
      ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset, \
      ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team) { \
    ncclLsaReduceSumCopy<type, ncclCoopAny, size_t>( \
        coop, srcWindow, srcOffset, dstWindow, dstOffset, count, team); \
  }
#define NCCL_IR_DEFINE_ncclMultimemReduceSumCopy(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclMultimemReduceSumCopy_##suffix( \
      ncclCoopAny coop, type* mcSrc, type* mcDst, size_t count) { \
    ncclMultimemReduceSumCopy<type, ncclCoopAny, size_t>( \
        coop, mcSrc, mcDst, count); \
  }
#define NCCL_IR_DEFINE_ncclLocalReduceSumCopy(suffix, type) \
  NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclLocalReduceSumCopy_##suffix( \
      ncclCoopAny coop, int nSrc, type* srcBase, size_t srcDispl, \
      int nDst, type* dstBase, size_t dstDispl, size_t count) { \
    ncclLocalReduceSumCopy<type, ncclCoopAny, size_t>( \
        coop, nSrc, srcBase, srcDispl, nDst, dstBase, dstDispl, count); \
  }

NCCL_IR_DEFINE_API_ALL_TYPES(ncclLsaReduceSum)
NCCL_IR_DEFINE_API_MULTIMEM_TYPES(ncclMultimemReduceSum)
NCCL_IR_DEFINE_API_ALL_TYPES(ncclLsaCopy)
NCCL_IR_DEFINE_API_MULTIMEM_TYPES(ncclMultimemCopy)
NCCL_IR_DEFINE_API_ALL_TYPES(ncclLsaReduceSumCopy)
NCCL_IR_DEFINE_API_MULTIMEM_TYPES(ncclMultimemReduceSumCopy)
NCCL_IR_DEFINE_API_ALL_TYPES(ncclLocalReduceSumCopy)
/* ---- pointer-taking shims (_P) ----
 *
 * Dereference and forward. `order` crosses as an int because cuda::memory_order
 * is an enum class with no fixed FFI spelling; the two values the upstream
 * kernel uses are RELEASE(3) and ACQUIRE(2), matching libcu++'s ordering.
 */
static __device__ inline cuda::memory_order ncclIrOrder(int o) {
  switch (o) {
  case 0:
    return cuda::memory_order_relaxed;
  case 2:
    return cuda::memory_order_acquire;
  case 3:
    return cuda::memory_order_release;
  case 4:
    return cuda::memory_order_acq_rel;
  case 5:
    return cuda::memory_order_seq_cst;
  default:
    return cuda::memory_order_seq_cst;
  }
}

/* Every shim that takes a team flattens it as {nRanks, rank, stride}, the field
 * order of struct ncclTeam (core.h) and of the FlyDSL op table, and builds it
 * here, so IR_test's A3 and B7e lock the order for all of them. Building the
 * team with rank and nRanks swapped still releases a barrier at 2 ranks; at 3
 * or 4 ranks exactly two ranks clear it and the rest hang. */
static __device__ inline ncclTeam ncclIrTeam(int nRanks, int rank, int stride) {
  ncclTeam team;
  team.nRanks = nRanks;
  team.rank = rank;
  team.stride = stride;
  return team;
}

NCCL_IR_EXPORT void ncclLsaBarrierSessionArrive_P(ncclLsaBarrierSession_C* session, const ncclCoopAny* coop,
                                                  int order) {
  session->bar.arrive(*coop, ncclIrOrder(order));
}

NCCL_IR_EXPORT void ncclLsaBarrierSessionWait_P(ncclLsaBarrierSession_C* session, const ncclCoopAny* coop, int order) {
  session->bar.wait(*coop, ncclIrOrder(order));
}

NCCL_IR_EXPORT void ncclLsaBarrierSessionSync_P(ncclLsaBarrierSession_C* session, const ncclCoopAny* coop, int order) {
  session->bar.sync(*coop, ncclIrOrder(order));
}

/* ---- barrier handle, out-pointer form ----
 *
 * ncclDevComm_LsaBarrier() is not exported and returns the handle by value.
 * These write it through an out-pointer instead.
 */
NCCL_IR_EXPORT void ncclDevComm_LsaBarrier_P(ncclDevComm const* comm, ncclLsaBarrierHandle* out) {
  *out = comm->lsaBarrier;
}

NCCL_IR_EXPORT size_t ncclLsaBarrierHandle_sizeof() {
  return sizeof(ncclLsaBarrierHandle);
}

/* Session init taking the handle by pointer, so Python never mirrors the
 * struct layout -- it just allocates ncclLsaBarrierSession_C_size() bytes of
 * device scratch, aligned to ncclLsaBarrierSession_C_alignof(). */
NCCL_IR_EXPORT void ncclLsaBarrierSessionInitH_P(ncclLsaBarrierSession_C* session, const ncclCoopAny* coop,
                                                 const ncclDevComm* comm, int teamNRanks, int teamRank, int teamStride,
                                                 const ncclLsaBarrierHandle* handle, uint32_t index) {
  ::new (&(session->bar)) ncclLsaBarrierSession<ncclCoopAny>(
    *coop, *comm, ncclIrTeam(teamNRanks, teamRank, teamStride), *handle, index, /*multimem=*/false,
    ncclMultimemHandle{});
}

/* ---- multimem accessors (added for the FlyDSL binding) ----------------
 * ncclMultimemHandle is { void* mcBasePtr }: a single pointer. Flattening
 * it to a uint64 keeps every one of these scalar-only, which is what any
 * C-ABI FFI can express. The stock entry points take or return the struct
 * by value and are therefore unbindable.
 */
NCCL_IR_EXPORT void ncclDevComm_LsaMultimem_P(ncclDevComm const* comm, unsigned long long* outMcBasePtr) {
  /* Read the field directly: ncclDevComm_LsaMultimem is not exported, and a
     call to it leaves an undefined symbol that MLIR's ModuleToObject aborts
     on with no diagnostic. */
  *outMcBasePtr = (unsigned long long)(uintptr_t)comm->lsaMultimem.mcBasePtr;
}
/* No ncclGet{,Lsa}MultimemPointer shims: no AMD target has multimem, so they
 * would return an unmapped multicast address. */

/* ---- resource-buffer pointer accessors (FlyDSL binding) ---------------
 * core.h declares these with C++ linkage; each takes ncclDevComm by
 * REFERENCE and one takes an ncclTeam by value, so none are callable from a
 * scalar FFI. These wrappers take a pointer and flatten the aggregates.
 */
NCCL_IR_EXPORT void* ncclGetResourceBufferLocalPointer_X(ncclDevComm const* comm, unsigned int handle) {
  return ncclGetResourceBufferLocalPointer(*comm, (ncclDevResourceHandle)handle);
}

NCCL_IR_EXPORT void* ncclGetResourceBufferLsaPointer_X(ncclDevComm const* comm, unsigned int handle, int peer) {
  return ncclGetResourceBufferLsaPointer(*comm, (ncclDevResourceHandle)handle, peer);
}

NCCL_IR_EXPORT void* ncclGetResourceBufferPeerPointer_X(ncclDevComm const* comm, unsigned int handle, int teamNRanks,
                                                        int teamRank, int teamStride, int peer) {
  return ncclGetResourceBufferPeerPointer(*comm, (ncclDevResourceHandle)handle,
                                          ncclIrTeam(teamNRanks, teamRank, teamStride), peer);
}
/* No ncclGetResourceBuffer{,Lsa}MultimemPointer shims: core.h builds those on
 * CUDA only (no AMD target has multimem, so they would return an unmapped
 * multicast address). */

/* ---- GIN layer 1: context, signals, counters, flush (FlyDSL binding) ----
 * What makes the C++ API and its by-value wrappers unbindable is
 * ncclCoopAny / ncclTeam passed BY VALUE and cuda:: enums. These shims
 * take pointers and plain ints instead.
 *
 * ncclGin_C holds `ncclDevComm const&`, so it is NOT trivially
 * default-constructible -- the caller allocates ncclGin_C_sizeof() bytes,
 * aligned to ncclGin_C_alignof(), and ncclGin_C_init_P placement-news into
 * them, exactly as the barrier session shims do. Under-aligned storage faults
 * on the 8-byte load of the leading ncclDevComm reference.
 */
NCCL_IR_EXPORT unsigned long long ncclGin_C_sizeof() {
  return (unsigned long long)sizeof(ncclGin_C);
}
NCCL_IR_EXPORT unsigned long long ncclGin_C_alignof() {
  return (unsigned long long)alignof(ncclGin_C);
}

/* Read back what the constructor derived. ResetSignal indexes
   ((ncclGinProxyGpuCtx_t*)handle)[contextId] with no validity check
   (gin_proxy.h:396), so these four values decide whether it faults. */
NCCL_IR_EXPORT unsigned int ncclGin_C_connectionId_P(ncclGin_C const* net) {
  return (unsigned int)net->connectionId;
}
NCCL_IR_EXPORT unsigned int ncclGin_C_contextId_P(ncclGin_C const* net) {
  return (unsigned int)net->contextId;
}
NCCL_IR_EXPORT unsigned long long ncclGin_C_ginHandle_P(ncclGin_C const* net) {
  return (unsigned long long)(uintptr_t)net->_ginHandle;
}
NCCL_IR_EXPORT unsigned long long ncclGin_C_signalShadows_P(ncclGin_C const* net) {
  return (unsigned long long)(uintptr_t)net->_signalShadows;
}

/* Upstream's 04_gin_ops passes resource_sharing_mode=GPU explicitly
   (gin_device_common.h:86 -> GPU=0, CTA=1, THREAD=2). The plain
   ncclGin_C_init constructor defaults it; this exposes the explicit form so
   a caller can match the upstream sequence exactly. */
NCCL_IR_EXPORT void ncclGin_C_initRSM_P(ncclGin_C* net, unsigned int backendMask, ncclDevComm const* comm,
                                        int contextIndex, int resourceSharingMode) {
  ncclGin_C_initWithResourceSharingMode(net, backendMask, *comm, contextIndex,
                                        (ncclGinResourceSharingMode)resourceSharingMode);
}

/* The GIN backends compiled into this bitcode; ncclGinCallImpl treats any other backend as unreachable. */
NCCL_IR_EXPORT unsigned int ncclGin_BackendMaskAll() {
  return (unsigned int)NCCL_GIN_BACKEND_MASK_ALL;
}

NCCL_IR_EXPORT void ncclGin_C_init_P(ncclGin_C* net, unsigned int backendMask, ncclDevComm const* comm,
                                     int contextIndex) {
  ncclGin_C_init(net, backendMask, *comm, contextIndex);
}

NCCL_IR_EXPORT unsigned long long ncclGinReadSignal_P(ncclGin_C* net, unsigned int signal, int bits, int ord) {
  return (unsigned long long)ncclGinReadSignal(net, (ncclGinSignal_t)signal, bits, ncclIrOrder(ord));
}

NCCL_IR_EXPORT unsigned long long ncclGinReadCounter_P(ncclGin_C* net, unsigned int counter, int bits, int ord) {
  return (unsigned long long)ncclGinReadCounter(net, (ncclGinCounter_t)counter, bits, ncclIrOrder(ord));
}

NCCL_IR_EXPORT void ncclGinResetSignal_P(ncclGin_C* net, unsigned int signal) {
  ncclGinResetSignal(net, (ncclGinSignal_t)signal);
}

NCCL_IR_EXPORT void ncclGinResetCounter_P(ncclGin_C* net, unsigned int counter) {
  ncclGinResetCounter(net, (ncclGinCounter_t)counter);
}

NCCL_IR_EXPORT void ncclGinFlush_P(ncclGin_C* net, ncclCoopAny const* coop, int ord) {
  ncclGinFlush(net, *coop, ncclIrOrder(ord));
}

NCCL_IR_EXPORT void ncclGinWaitSignal_P(ncclGin_C* net, ncclCoopAny const* coop, unsigned int signal,
                                        unsigned long long least, int bits, int ord) {
  ncclGinWaitSignal(net, *coop, (ncclGinSignal_t)signal, (uint64_t)least, bits, ncclIrOrder(ord));
}

NCCL_IR_EXPORT void ncclGinWaitCounter_P(ncclGin_C* net, ncclCoopAny const* coop, unsigned int counter,
                                         unsigned long long least, int bits, int ord) {
  ncclGinWaitCounter(net, *coop, (ncclGinCounter_t)counter, (uint64_t)least, bits, ncclIrOrder(ord));
}

NCCL_IR_EXPORT unsigned long long ncclGinGetSignalShadowPtr_P(ncclGin_C* net, unsigned int signal) {
  return (unsigned long long)(uintptr_t)ncclGinGetSignalShadowPtr(net, (ncclGinSignal_t)signal);
}

/* ---- GIN layer 2: data movement -------------------------------------- *
 * PutValue / Put / Signal take ncclTeam and ncclCoopAny by value and two
 * cuda::thread_scope enums. Flatten the structs and pass the scopes and the
 * signal op as int. The field order of struct ncclTeam (core.h) is {nRanks, rank, stride}.
 *
 * Scopes: 0=thread, 1=block, 2=device, 3=system (HIP's numbering, not
 * libcu++'s, where system is 0). An unknown givenRelease is thread and an
 * unknown requiredRelease is system, so that no fence the call may need is
 * skipped: claiming an unknown given scope as system would skip the release
 * fence.
 * Signal ops: 0=inc, 1=add; any other value is inc.
 */
static __device__ inline cuda::thread_scope ncclIrScope(int s, cuda::thread_scope unknown) {
  switch (s) {
  case 0:
    return cuda::thread_scope_thread;
  case 1:
    return cuda::thread_scope_block;
  case 2:
    return cuda::thread_scope_device;
  case 3:
    return cuda::thread_scope_system;
  default:
    return unknown;
  }
}
static __device__ inline cuda::thread_scope ncclIrGivenScope(int s) {
  return ncclIrScope(s, cuda::thread_scope_thread);
}
static __device__ inline cuda::thread_scope ncclIrRequiredScope(int s) {
  return ncclIrScope(s, cuda::thread_scope_system);
}

static __device__ inline ncclGinSignalOp_t ncclIrSignalOp(int op) {
  return op == 1 ? ncclGinSignalAdd : ncclGinSignalInc;
}

NCCL_IR_EXPORT void ncclGinPutValue_P(ncclGin_C* net, int teamNRanks, int teamRank, int teamStride, int peer,
                                      ncclWindow_t dstWin, unsigned long long dstOffset, unsigned long long value,
                                      unsigned long long size, int isSignal, unsigned int signalId, int signalOp,
                                      unsigned long long signalOpArg, ncclCoopAny const* coop, int givenRelease,
                                      int requiredRelease) {
  ncclGinPutValue(net, ncclIrTeam(teamNRanks, teamRank, teamStride), peer, dstWin, (size_t)dstOffset, (uint64_t)value,
                  (size_t)size, isSignal != 0, (ncclGinSignal_t)signalId, ncclIrSignalOp(signalOp),
                  (uint64_t)signalOpArg, *coop, false, nullptr, ncclIrGivenScope(givenRelease),
                  ncclIrRequiredScope(requiredRelease));
}

NCCL_IR_EXPORT void ncclGinPut_P(ncclGin_C* net, int teamNRanks, int teamRank, int teamStride, int peer,
                                 ncclWindow_t dstWin, unsigned long long dstOffset, ncclWindow_t srcWin,
                                 unsigned long long srcOffset, unsigned long long bytes, int isSignal,
                                 unsigned int signalId, int signalOp, unsigned long long signalOpArg, int isCounter,
                                 unsigned int counterId, ncclCoopAny const* coop, int givenRelease,
                                 int requiredRelease) {
  ncclGinPut(net, ncclIrTeam(teamNRanks, teamRank, teamStride), peer, dstWin, (size_t)dstOffset, srcWin,
             (size_t)srcOffset, (size_t)bytes, isSignal != 0, (ncclGinSignal_t)signalId, ncclIrSignalOp(signalOp),
             (uint64_t)signalOpArg, isCounter != 0, (ncclGinCounter_t)counterId, *coop, false, nullptr,
             ncclIrGivenScope(givenRelease), ncclIrRequiredScope(requiredRelease));
}

NCCL_IR_EXPORT void ncclGinSignal_P(ncclGin_C* net, int teamNRanks, int teamRank, int teamStride, int peer,
                                    int isSignal, unsigned int signalId, int signalOp, unsigned long long signalOpArg,
                                    ncclCoopAny const* coop, int givenRelease, int requiredRelease) {
  ncclGinSignal(net, ncclIrTeam(teamNRanks, teamRank, teamStride), peer, isSignal != 0, (ncclGinSignal_t)signalId,
                ncclIrSignalOp(signalOp), (uint64_t)signalOpArg, *coop, false, nullptr, ncclIrGivenScope(givenRelease),
                ncclIrRequiredScope(requiredRelease));
}

/* [RCCL] Armed puts (gin_anvil_sdma_armed.h). The header's device functions
 * already return 0 off gfx1250; without the Anvil SDMA backend they are not
 * compiled, so these return 0 themselves. */
NCCL_IR_EXPORT unsigned long long ncclGinArmedPost_P(ncclGin_C* net, void* channel, ncclWindow_t dstWin,
                                                    unsigned long long dstOffset, ncclWindow_t srcWin,
                                                    unsigned long long srcOffset, unsigned long long bytes,
                                                    unsigned int signalId) {
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  return rcclGinArmedPost(*net, (ncclGinAnvilArmedChannel_t)channel, dstWin, (size_t)dstOffset, srcWin,
                          (size_t)srcOffset, (size_t)bytes, ncclGin_SignalInc{(ncclGinSignal_t)signalId});
#else
  (void)net, (void)channel, (void)dstWin, (void)dstOffset, (void)srcWin, (void)srcOffset, (void)bytes,
      (void)signalId;
  return 0;
#endif
}

NCCL_IR_EXPORT unsigned long long ncclGinArmedSend_P(void* channel) {
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  return rcclGinArmedSend((ncclGinAnvilArmedChannel_t)channel);
#else
  (void)channel;
  return 0;
#endif
}

NCCL_IR_EXPORT int ncclGinArmedDone_P(void* channel, unsigned long long seq) {
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  return rcclGinArmedDone((ncclGinAnvilArmedChannel_t)channel, (uint64_t)seq) ? 1 : 0;
#else
  (void)channel, (void)seq;
  return 0;
#endif
}

NCCL_IR_EXPORT int ncclGinArmedSendMany_P(void* const* channels, int n, unsigned long long* seqs) {
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  return rcclGinArmedSendMany((const ncclGinAnvilArmedChannel_t*)channels, n, (uint64_t*)seqs);
#else
  (void)channels;
  if (seqs != nullptr) {
    for (int i = 0; i < n; ++i) seqs[i] = 0;
  }
  return 0;
#endif
}

NCCL_IR_EXPORT void* ncclGinArmedGroupChannel_P(void* group, int i) {
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  return rcclGinArmedGroupChannel((ncclGinAnvilArmedGroup_t)group, i);
#else
  (void)group, (void)i;
  return nullptr;
#endif
}

NCCL_IR_EXPORT unsigned long long ncclGinArmedGroupSend_P(void* group) {
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  return rcclGinArmedGroupSend((ncclGinAnvilArmedGroup_t)group);
#else
  (void)group;
  return 0;
#endif
}

/* Team accessors: a put needs the WORLD team, which the kernel cannot
   build without reading the devcomm. Return the three flattened fields. */
NCCL_IR_EXPORT int ncclDevComm_WorldTeam_NRanks_P(ncclDevComm const* comm) {
  return (int)ncclTeamWorld(*comm).nRanks;
}
NCCL_IR_EXPORT int ncclDevComm_WorldTeam_Rank_P(ncclDevComm const* comm) {
  return (int)ncclTeamWorld(*comm).rank;
}
NCCL_IR_EXPORT int ncclDevComm_WorldTeam_Stride_P(ncclDevComm const* comm) {
  return (int)ncclTeamWorld(*comm).stride;
}

/* ---- GIN + composite barrier sessions ---------------------------------- *
 * All the stock entry points take coop/gin/team/handles by value. These take
 * pointers and flatten ncclTeam into {nRanks, rank, stride} (core.h) and
 * ncclGinBarrierHandle into {signal0, unused} (gin_barrier__types.h).
 *
 * Sessions are NOT copyable (barrier.h:31): give each thread its own storage.
 */

NCCL_IR_EXPORT void ncclGinBarrierSessionInit_P(ncclGinBarrierSession_C* session, ncclCoopAny const* coop,
                                                ncclGin_C const* net, int teamNRanks, int teamRank, int teamStride,
                                                unsigned int handleSignal0, unsigned int handleUnused,
                                                unsigned int index) {
  ncclGinBarrierHandle handle;
  handle.signal0 = (ncclGinSignal_t)handleSignal0;
  handle.unused = (ncclDevResourceHandle_t)handleUnused;
  /* Call the C++ API directly rather than the by-value wrapper: routing
     through it keeps a %"struct.ncclCoopAny::Storage"-by-value function
     alive in the bitcode, which AMDGPU codegen cannot lower. Body mirrors
     ncclGinBarrierSessionInit above. */
  ::new (&(session->bar)) ncclGinBarrierSession<ncclCoopAny>(
    *coop, reinterpret_cast<ncclGin const&>(*net), ncclIrTeam(teamNRanks, teamRank, teamStride), handle, index);
}

NCCL_IR_EXPORT void ncclGinBarrierSessionSync_P(ncclGinBarrierSession_C* session, ncclCoopAny const* coop, int order,
                                                unsigned int fence) {
  session->bar.sync(*coop, ncclIrOrder(order), (ncclGinFenceLevel)fence);
}

NCCL_IR_EXPORT void ncclBarrierSessionInit_P(ncclBarrierSession_C* session, ncclCoopAny const* coop, int innerNRanks,
                                             int innerRank, int innerStride, int outerNRanks, int outerRank,
                                             int outerStride, ncclGin_C const* net,
                                             ncclLsaBarrierHandle const* innerBar, unsigned int outerSignal0,
                                             unsigned int outerUnused, unsigned int index) {
  ncclGinBarrierHandle outerBar;
  outerBar.signal0 = (ncclGinSignal_t)outerSignal0;
  outerBar.unused = (ncclDevResourceHandle_t)outerUnused;
  ::new (&(session->bar)) ncclBarrierSession<ncclCoopAny>(
    *coop, ncclIrTeam(innerNRanks, innerRank, innerStride), ncclIrTeam(outerNRanks, outerRank, outerStride),
    reinterpret_cast<ncclGin const&>(*net), *innerBar, outerBar, index);
}

/* World hybrid barrier, as upstream's ncclIrBarrierSessionInitWorld: the
   ncclTeamTagWorld constructor takes the LSA, rail and dense GIN teams and the
   hybrid barrier handles from the devcomm. Init_P above has no dense GIN
   barrier: with the Put fence and a ginContextStride other than the rail
   team's (FULL or CUSTOM_STRIDE GIN with more than one GPU per node),
   selectBarrierAlgo picks no GIN barrier for it. No AMD target has multimem,
   so the session is built without it. */
NCCL_IR_EXPORT void ncclBarrierSessionInitWorld_P(ncclBarrierSession_C* session, ncclCoopAny const* coop,
                                                  ncclGin_C const* net, unsigned int index) {
  ::new (&(session->bar)) ncclBarrierSession<ncclCoopAny>(*coop, ncclTeamTagWorld{},
                                                          reinterpret_cast<ncclGin const&>(*net), index,
                                                          /*multimem=*/false);
}

NCCL_IR_EXPORT void ncclBarrierSessionSync_P(ncclBarrierSession_C* session, ncclCoopAny const* coop, int order,
                                             unsigned int fence) {
  session->bar.sync(*coop, ncclIrOrder(order), (ncclGinFenceLevel)fence);
}

/* Handle accessors: these live in the devcomm and are otherwise unreachable
   (same class as the LSA barrier handle). Flattened to two out-pointers. */
NCCL_IR_EXPORT void ncclDevComm_WorldGinBarrier_P(ncclDevComm const* comm, unsigned int* outSignal0,
                                                  unsigned int* outUnused) {
  *outSignal0 = (unsigned int)comm->worldGinBarrier.signal0;
  *outUnused = (unsigned int)comm->worldGinBarrier.unused;
}
NCCL_IR_EXPORT void ncclDevComm_RailGinBarrier_P(ncclDevComm const* comm, unsigned int* outSignal0,
                                                 unsigned int* outUnused) {
  *outSignal0 = (unsigned int)comm->railGinBarrier.signal0;
  *outUnused = (unsigned int)comm->railGinBarrier.unused;
}
NCCL_IR_EXPORT void ncclDevComm_HybridRailGinBarrier_P(ncclDevComm const* comm, unsigned int* outSignal0,
                                                       unsigned int* outUnused) {
  *outSignal0 = (unsigned int)comm->hybridRailGinBarrier.signal0;
  *outUnused = (unsigned int)comm->hybridRailGinBarrier.unused;
}
NCCL_IR_EXPORT void ncclDevComm_HybridLsaBarrier_P(ncclDevComm const* comm, ncclLsaBarrierHandle* out) {
  *out = comm->hybridLsaBarrier;
}

#endif //  __CUDACC__

#endif // _NCCL_DEVICE_WRAPPER__IMPL_H_
