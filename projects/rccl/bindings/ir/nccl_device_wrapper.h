/*************************************************************************
 * Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Adapted from NVIDIA NCCL ir/nccl_device_wrapper.h (v2.29.2-1).
 *
 * See LICENSE.txt for more license information
 ************************************************************************/
#ifndef _NCCL_DEVICE_WRAPPER_H_
#define _NCCL_DEVICE_WRAPPER_H_

/*
 * RCCL Device API C-style wrapper functions.
 *
 * Public surface for the LLVM IR / bitcode artifact (librccl_device.bc).
 * Each entry point is an extern "C" __device__ thunk that downstream code
 * generators (Triton, MLIR, custom JITs, etc.) can call into without
 * recompiling RCCL from source. The thunks themselves are defined in the
 * companion translation unit nccl_device_wrapper__impl.h, which clang
 * compiles to bitcode under -D__clang_llvm_bitcode_lib__.
 *
 * Sectioning of this header (mirrored in __impl.h):
 *   [A] Always-on    — APIs whose RCCL prerequisites already exist.
 *   [B] Always-on    — APIs that take ncclCoopAny by value.
 *   [C] Always-on    — GIN + composite barrier APIs (ncclGin*,
 *                      ncclGinBarrierSession, composite ncclBarrierSession,
 *                      ncclGinFenceLevel). Enabled now that the NCCL
 *                      v2.29.x GIN sync landed these primitives in RCCL.
 */

/*
 * Declaration/type-only view of the NCCL Device API for LLVM IR users.
 *
 * This header intentionally excludes nccl_device/impl/xxx__funcs.h so user IR
 * bitcode can resolve NCCL Device API implementations from libnccl_device.bc.
 */

/*
 * Emit __activemask() as an inline-asm device function (a call, not a statement
 * expression, so it is usable in every context the native headers need).
 * Clang's version returns __nvvm_activemask(), which libNVVM 13.3.27 fails to
 * lower: the PTX calls an .extern llvm.nvvm.activemask that ptxas rejects.
 *
 * Must precede the NCCL and cooperative_groups includes below so all call sites
 * expand. Device pass only: CUDA declares __activemask in the host pass.
 */
#if defined(__clang__) && defined(__CUDA_ARCH__)
__attribute__((device)) __attribute__((always_inline)) static unsigned ncclIrActivemask() {
  unsigned mask;
  asm volatile("activemask.b32 %0;" : "=r"(mask));
  return mask;
}
#undef __activemask
#define __activemask ncclIrActivemask
#endif

/*
 * Production's __forceinline__ (__inline__ __attribute__((always_inline))) is
 * linkonce_odr and emits no symbol. Drop __inline__ so the device API has
 * external linkage: the bitcode lib emits symbols that consumers resolve from
 * libnccl_device.bc. Must precede the API includes below.
 */
#include "nccl_device/utility.h"
#undef NCCL_DEVICE_INLINE
#undef NCCL_HOST_DEVICE_INLINE

/* __NCCL_DEVICE_LTOIR_LIB__ modifies the bitcode-library build; coop.h LDS and NCCL_IR_EXPORT need __clang_llvm_bitcode_lib__. */
#if defined(__NCCL_DEVICE_LTOIR_LIB__) && !defined(__clang_llvm_bitcode_lib__)
#error "__NCCL_DEVICE_LTOIR_LIB__ must be defined together with __clang_llvm_bitcode_lib__, not instead of it. \
Without __clang_llvm_bitcode_lib__: (1) coop.h falls back to a function-local LDS barrier array that the AMDGPU \
group-segment sizing cannot see (lld 'local memory global used by non-kernel function', or HSA exception 0x1016 \
at runtime), and (2) NCCL_IR_EXPORT drops `used, retain`, so opt's internalize pass has no @llvm.used root set \
and internalizes the entire public API. Add -D__clang_llvm_bitcode_lib__ to the LTO IR compile line."
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__NCCL_DEVICE_LTOIR_LIB__)
/* No __inline_hint__ on AMDGPU; deferral comes from -disable-llvm-passes (see bindings/ir/Makefile). */
#define NCCL_DEVICE_INLINE __device__
#define NCCL_HOST_DEVICE_INLINE __host__ __device__
#elif defined(__clang_llvm_bitcode_lib__)
#define NCCL_DEVICE_INLINE __device__ __attribute__((always_inline))
#define NCCL_HOST_DEVICE_INLINE __host__ __device__ __attribute__((always_inline))
#else
// Consumer hipcc compile (IR_test.exe): hip_compat sets NCCL_DEVICE_COMPILE
// for both host and device passes, so coop.h bodies are parsed on the host
// pass. They must stay __device__ or HIP rejects __popcll/__syncthreads.
// NVIDIA's empty define is fine on CUDA; HIP device builtins are host-invisble.
#if defined(__HIPCC__)
#define NCCL_DEVICE_INLINE __device__
#define NCCL_HOST_DEVICE_INLINE __host__ __device__ inline __attribute__((always_inline))
#else
#define NCCL_DEVICE_INLINE
#define NCCL_HOST_DEVICE_INLINE inline __attribute__((always_inline))
#endif
#endif
#endif

#include "nccl_device/coop.h"
#include "nccl_device/core.h"
#include "nccl_device/ll_a2a.h"
#include "nccl_device/lsa_barrier.h"
#include "nccl_device/gin_barrier.h"
#include "nccl_device/barrier.h"
#include "nccl_device/ptr.h"
#include "nccl_device/reduce_copy.h"

#include "nccl_device/impl/core__types.h"
#include "nccl_device/impl/comm__types.h"
#include "nccl_device/impl/ll_a2a__types.h"
#include "nccl_device/impl/lsa_barrier__types.h"
#include "nccl_device/impl/gin__types.h"
#include "nccl_device/impl/gin_barrier__types.h"
#include "nccl_device/impl/barrier__types.h"
#include "nccl_device/impl/ptr__types.h"
#include "nccl_device/impl/reduce_copy__types.h"

/* ------------------------------------------------------------------------
 * NCCL_IR_EXPORT: full attribute set for an exported C-ABI thunk in the
 * bitcode artifact.
 *
 *   - `extern "C"`              : unmangled symbol name in the .bc.
 *   - `__device__`              : HIP device function.
 *   - `__attribute__((used))`   : prevent clang -O1 from DCE'ing the body
 *                                 when there is no caller in this TU.
 *   - NO `always_inline`/`inline` : the thunks are the public ABI; they
 *                                 must retain external linkage so opt's
 *                                 `internalize` pass keeps them on the
 *                                 public-api list. With `always_inline`
 *                                 (as `NCCL_DEVICE_INLINE` expands to in
 *                                 bitcode mode), clang's GlobalOpt
 *                                 downgrades the thunk to `internal`
 *                                 linkage before opt even runs.
 *
 * Callees of the thunk (e.g. ncclGetPeerPointer from core__funcs.h) still
 * carry `NCCL_DEVICE_INLINE` and therefore still inline into the thunk
 * body; this macro only controls the linkage of the thunk itself.
 * ----------------------------------------------------------------------*/
#ifndef NCCL_IR_EXPORT
  #ifdef __clang_llvm_bitcode_lib__
    /* Building the bitcode artifact: applied to the definitions in
     * nccl_device_wrapper__impl.h. Three attributes are needed:
     *   `used`                -> @llvm.compiler.used : block compiler-driven DCE.
     *   `retain`              -> @llvm.used          : block clang -O1 GlobalOpt
     *                                                  from downgrading linkage
     *                                                  to `internal`. Without it
     *                                                  the thunk arrives at opt
     *                                                  already internal and the
     *                                                  public-api-list cannot
     *                                                  promote it back.
     *   `visibility("default")` -> visible to AMDGPU lld at object-level link.
     *                              HIP-Clang defaults `__device__` symbols to
     *                              `hidden` visibility, which is fine for
     *                              `llvm-link`-style consumers but causes
     *                              `undefined hidden symbol` errors when
     *                              downstream apps let the driver handle
     *                              the bitcode link (the more common case).
     */
    #define NCCL_IR_EXPORT extern "C" __device__ \
        __attribute__((used, retain, visibility("default")))
  #else
    /* Downstream consumer use of this header: applied to declarations
     * only. Must be `extern "C" __device__` so a __global__ kernel can
     * call the thunk directly; the body is supplied at link time by
     * linking librccl_device.bc into the device-side image. */
    #define NCCL_IR_EXPORT extern "C" __device__
  #endif

#endif

/* [RCCL] NCCL_IR_EXTERN_C used to come from nccl_device/utility.h; upstream
 * dropped IR linkage decorators from the native device headers, so this
 * wrapper keeps its own definition. */
#ifndef NCCL_IR_EXTERN_C
  #ifdef __clang_llvm_bitcode_lib__
    #define NCCL_IR_EXTERN_C extern "C"
  #else
    #define NCCL_IR_EXTERN_C
  #endif
#endif

/* ========================================================================
 * [A] Always-on APIs
 *
 * Prerequisites already in RCCL today:
 *   - ncclGetPeerPointer(ncclWindow_t, size_t, ncclTeam, int)
 *     (src/include/nccl_device/impl/core__funcs.h)
 * ======================================================================*/

/* Session struct size and alignment getters
 *
 * Used by the Python device API to allocate session storage with the correct
 * size and alignment via llvm.alloca, without duplicating the C++ struct
 * layout in Python. The Init shims placement-new the session into that
 * storage; under-aligned storage faults on the session's 8-byte members.
 */
NCCL_IR_EXPORT size_t ncclLsaBarrierSession_C_size();
NCCL_IR_EXPORT size_t ncclGinBarrierSession_C_size();
NCCL_IR_EXPORT size_t ncclBarrierSession_C_size();
NCCL_IR_EXPORT size_t ncclLsaBarrierSession_C_alignof();
NCCL_IR_EXPORT size_t ncclGinBarrierSession_C_alignof();
NCCL_IR_EXPORT size_t ncclBarrierSession_C_alignof();

/* ncclDevComm field accessors
 *
 * ncclDevComm is a public C struct: C++ callers should read its fields, and for
 * them these accessors are deprecated. The NCCL_IR_EXPORT ones stay, for
 * bindings that cannot read the struct.
 */
NCCL_IR_EXPORT int                               ncclDevComm_Rank(ncclDevComm const* comm);
NCCL_IR_EXPORT int                               ncclDevComm_NRanks(ncclDevComm const* comm);
NCCL_IR_EXPORT int                               ncclDevComm_LsaRank(ncclDevComm const* comm);
NCCL_IR_EXPORT int                               ncclDevComm_LsaSize(ncclDevComm const* comm);
NCCL_IR_EXPORT unsigned long long                ncclDevComm_sizeof();
NCCL_IR_EXTERN_C __device__ ncclLsaBarrierHandle ncclDevComm_LsaBarrier(ncclDevComm const* comm);
NCCL_IR_EXTERN_C __device__ ncclGinBarrierHandle ncclDevComm_RailGinBarrier(ncclDevComm const* comm);
NCCL_IR_EXTERN_C __device__ ncclLsaBarrierHandle ncclDevComm_HybridLsaBarrier(ncclDevComm const* comm);
NCCL_IR_EXTERN_C __device__ ncclGinBarrierHandle ncclDevComm_HybridRailGinBarrier(ncclDevComm const* comm);
NCCL_IR_EXTERN_C __device__ ncclGinBarrierHandle ncclDevComm_WorldGinBarrier(ncclDevComm const* comm);
NCCL_IR_EXTERN_C __device__ ncclMultimemHandle   ncclDevComm_LsaMultimem(ncclDevComm const* comm);

/* Peer pointer API */
NCCL_IR_EXPORT void* ncclGetPeerPointerTeam(
    ncclWindow_t w, size_t offset, ncclTeam tm, int peer);


/* ========================================================================
 * [B] APIs that depend on ncclCoopAny
 *
 * Underlying templated RCCL types:
 *   - ncclLsaBarrierSession<Coop>  (src/include/nccl_device/mem_barrier.h)
 *   - ncclLsaBarrierHandle, ncclMultimemHandle, ncclDevComm, ncclTeam
 *
 * Memory-order parameter: cuda::memory_order (HIP aliases provided by
 * hip_compat.h in nccl_device/utility.h).
 * ======================================================================*/

/* Struct definitions */
struct ncclLsaBarrierSession_C {
  ncclLsaBarrierSession<ncclCoopAny> bar;
};

/* ---- pointer-taking shims (_P) ----
 *
 * The by-value ncclCoopAny parameter on the barrier family cannot cross a
 * scalar FFI. These take it by pointer instead; semantics are identical.
 * Mirrors upstream NVIDIA/nccl 4682d4f2, which makes the same change by
 * introducing ncclIrCoop const*.
 */
NCCL_IR_EXPORT void ncclLsaBarrierSessionInitH_P(ncclLsaBarrierSession_C* session,
                                                 const ncclCoopAny* coop,
                                                 const ncclDevComm* comm,
                                                 int teamNRanks, int teamRank, int teamStride,
                                                 const ncclLsaBarrierHandle* handle,
                                                 uint32_t index);
NCCL_IR_EXPORT void ncclLsaBarrierSessionArrive_P(ncclLsaBarrierSession_C* session,
                                                  const ncclCoopAny* coop, int order);
NCCL_IR_EXPORT void ncclLsaBarrierSessionWait_P(ncclLsaBarrierSession_C* session,
                                                const ncclCoopAny* coop, int order);
NCCL_IR_EXPORT void ncclLsaBarrierSessionSync_P(ncclLsaBarrierSession_C* session,
                                                const ncclCoopAny* coop, int order);

/* Coop initialization and utility */
NCCL_IR_EXPORT void ncclCoopAnyInitThread(ncclCoopAny* coop);
NCCL_IR_EXPORT void ncclCoopAnyInitWarp(ncclCoopAny* coop);
NCCL_IR_EXPORT void ncclCoopAnyInitLanes(ncclCoopAny* coop, ncclCoopMask_t lane_mask);
NCCL_IR_EXPORT void ncclCoopAnyInitWarpSpan(ncclCoopAny* coop, int warp0, int nWarps, int id, void* barrierLds);
NCCL_IR_EXPORT void ncclCoopAnyInitCta(ncclCoopAny* coop);

NCCL_IR_EXPORT int  ncclCoopThreadRank(const ncclCoopAny* coop);
NCCL_IR_EXPORT int  ncclCoopSize(const ncclCoopAny* coop);
NCCL_IR_EXPORT int  ncclCoopNumThreads(const ncclCoopAny* coop);
NCCL_IR_EXPORT void ncclCoopSync(const ncclCoopAny* coop);

/* LSA Barrier Session APIs */
NCCL_IR_EXPORT void ncclLsaBarrierSessionInit(
    ncclLsaBarrierSession_C* session,
    ncclCoopAny coop,
    ncclDevComm const& comm,
    ncclTeam team,
    ncclLsaBarrierHandle handle,
    uint32_t index,
    bool multimem = false,
    ncclMultimemHandle mmHandle = {});

NCCL_IR_EXPORT
void ncclLsaBarrierSessionArrive(ncclLsaBarrierSession_C* session,
                                 ncclCoopAny coop,
                                 cuda::memory_order order);
NCCL_IR_EXPORT
void ncclLsaBarrierSessionWait(ncclLsaBarrierSession_C* session,
                               ncclCoopAny coop,
                               cuda::memory_order order);
NCCL_IR_EXPORT
void ncclLsaBarrierSessionSync(ncclLsaBarrierSession_C* session,
                               ncclCoopAny coop,
                               cuda::memory_order order);


/* ========================================================================
 * [C] GIN + composite Barrier Session APIs
 *
 * Underlying RCCL primitives (present since the NCCL v2.29.x GIN sync):
 *   - ncclGin (ncclGin_C below), ncclGinBarrierSession<Coop>, ncclGinBarrierHandle,
 *     ncclGinFenceLevel         (nccl_device/gin.h, gin_barrier.h)
 *   - ncclBarrierSession<Coop>   (composite inner-LSA + outer-GIN barrier;
 *                                 nccl_device/barrier.h)
 *
 * All of these take ncclCoopAny, which is unconditionally available. The
 * shared device headers gate these templates on the upstream __CUDACC__,
 * which hipify rewrites to __HIPCC__ in the staged copy this bitcode build
 * consumes (true under clang -x hip), so no shared-header change is needed
 * to enable them here.
 * ======================================================================*/

/* [RCCL] ncclGin_C used to live in nccl_device/gin.h; upstream removed it
 * along with the runtime backend mask and now drives the native ALL-mask
 * ncclGin directly. Keep the IR-facing name here as a thin ncclGin with the
 * same layout. backendMask_ is retained for source compatibility only: the
 * dispatch is always NCCL_GIN_BACKEND_MASK_ALL. */
struct ncclGin_C : ncclGin {
  NCCL_DEVICE_INLINE ncclGin_C(ncclDevComm const& comm_, unsigned backendMask_, int contextIndex,
                               ncclGinResourceSharingMode resourceSharingMode_ = NCCL_GIN_RESOURCE_SHARING_GPU)
      : ncclGin(comm_, contextIndex, resourceSharingMode_) { (void)backendMask_; }
};

/* Struct definitions */
struct ncclGinBarrierSession_C {
  ncclGinBarrierSession<ncclCoopAny> bar;
};

struct ncclBarrierSession_C {
  ncclBarrierSession<ncclCoopAny> bar;
};
// Finalize the placement-new object and persist its epoch for the next session on this handle and index.
// Must be called by every thread of the coop passed to Init, while the ncclDevComm passed to Init is
// alive. Does not free storage.
NCCL_IR_EXPORT
void ncclLsaBarrierSessionDestroy(ncclLsaBarrierSession_C* session);

/* GIN Barrier Session APIs */
NCCL_IR_EXPORT void ncclGinBarrierSessionInit(
    ncclGinBarrierSession_C* session,
    ncclCoopAny coop,
    ncclGin_C const* net,
    ncclTeam team,
    ncclGinBarrierHandle handle,
    uint32_t index);

// All-contexts variant of session-init: rail/world/etc. signal/wait happens on context 0,
// fence iterates every GIN context on the comm.
NCCL_IR_EXPORT void ncclGinBarrierSessionInitAllContexts(
    ncclGinBarrierSession_C* session,
    ncclCoopAny coop,
    ncclDevComm const& comm,
    ncclTeam team,
    ncclGinBarrierHandle handle,
    uint32_t index);

NCCL_IR_EXPORT void ncclGinBarrierSessionSync(
    ncclGinBarrierSession_C* session,
    ncclCoopAny coop,
    cuda::memory_order order,
    ncclGinFenceLevel fence = ncclGinFenceLevel::Put | ncclGinFenceLevel::Get);
// Finalize the placement-new object. Currently a no-op -- the underlying destructor is
// empty -- but required for lifetime symmetry with Init. Does not free storage.
NCCL_IR_EXPORT
void ncclGinBarrierSessionDestroy(ncclGinBarrierSession_C* session);

/* Composite (LSA + GIN) Barrier Session APIs */
NCCL_IR_EXPORT void ncclBarrierSessionInit(
    ncclBarrierSession_C* session,
    ncclCoopAny coop,
    ncclTeam innerTeam,
    ncclTeam outerTeam,
    ncclGin_C const* net,
    ncclLsaBarrierHandle const innerBarHandle,
    ncclGinBarrierHandle const outerBarHandle,
    uint32_t index,
    bool multimem = false,
    ncclMultimemHandle const innerMmHandle = {});

NCCL_IR_EXPORT void ncclBarrierSessionSync(
    ncclBarrierSession_C* session,
    ncclCoopAny coop,
    cuda::memory_order order,
    ncclGinFenceLevel fence = ncclGinFenceLevel::Put | ncclGinFenceLevel::Get);
// Finalize all nested sessions and persist the inner LSA epoch. Must be called by every thread of the coop
// passed to Init, while the ncclDevComm the ncclGin_C was built from is alive. Does not free storage.
NCCL_IR_EXPORT
void ncclBarrierSessionDestroy(ncclBarrierSession_C* session);

/* Pointer-taking shims (_P) for the GIN and composite sessions: ncclTeam is
 * flattened to {nRanks, rank, stride} and ncclGinBarrierHandle to
 * {signal0, unused}; `order` is a libcu++ memory_order value. */
NCCL_IR_EXPORT void ncclGinBarrierSessionInit_P(ncclGinBarrierSession_C* session,
                                                ncclCoopAny const* coop,
                                                ncclGin_C const* net,
                                                int teamNRanks, int teamRank, int teamStride,
                                                unsigned int handleSignal0, unsigned int handleUnused,
                                                unsigned int index);
NCCL_IR_EXPORT void ncclGinBarrierSessionSync_P(ncclGinBarrierSession_C* session,
                                                ncclCoopAny const* coop, int order, unsigned int fence);
/* Init_P builds the inner LSA and outer GIN barriers on the teams given, and
 * no dense GIN barrier. A sync with the Put fence therefore synchronizes the
 * GIN peers only when the devcomm's ginContextStride equals the rail team's
 * stride (lsaSize): a RAIL connection, a CUSTOM_STRIDE of lsaSize, or one GPU
 * per node. With more than one GPU per node, a FULL connection's sync runs no
 * barrier at all, and a CUSTOM_STRIDE below lsaSize runs only the LSA barrier,
 * so ranks on other nodes are not synchronized. Use InitWorld_P for a world
 * barrier. */
NCCL_IR_EXPORT void ncclBarrierSessionInit_P(ncclBarrierSession_C* session,
                                             ncclCoopAny const* coop,
                                             int innerNRanks, int innerRank, int innerStride,
                                             int outerNRanks, int outerRank, int outerStride,
                                             ncclGin_C const* net,
                                             ncclLsaBarrierHandle const* innerBar,
                                             unsigned int outerSignal0, unsigned int outerUnused,
                                             unsigned int index);
/* The world hybrid barrier (ncclTeamTagWorld): the LSA, rail and dense GIN
 * barriers, so a sync with the Put fence synchronizes every rank on a FULL,
 * RAIL or CUSTOM_STRIDE connection. The devcomm needs barrierCount > index. */
NCCL_IR_EXPORT void ncclBarrierSessionInitWorld_P(ncclBarrierSession_C* session,
                                                  ncclCoopAny const* coop,
                                                  ncclGin_C const* net,
                                                  unsigned int index);
NCCL_IR_EXPORT void ncclBarrierSessionSync_P(ncclBarrierSession_C* session,
                                             ncclCoopAny const* coop, int order, unsigned int fence);

/* Barrier handles, the world team and the LSA multimem base, read from the
 * devcomm and written through out-pointers or returned as scalars. */
NCCL_IR_EXPORT void ncclDevComm_LsaBarrier_P(ncclDevComm const* comm, ncclLsaBarrierHandle* out);
NCCL_IR_EXPORT void ncclDevComm_HybridLsaBarrier_P(ncclDevComm const* comm, ncclLsaBarrierHandle* out);
NCCL_IR_EXPORT size_t ncclLsaBarrierHandle_sizeof();
NCCL_IR_EXPORT void ncclDevComm_WorldGinBarrier_P(ncclDevComm const* comm, unsigned int* outSignal0,
                                                  unsigned int* outUnused);
NCCL_IR_EXPORT void ncclDevComm_RailGinBarrier_P(ncclDevComm const* comm, unsigned int* outSignal0,
                                                 unsigned int* outUnused);
NCCL_IR_EXPORT void ncclDevComm_HybridRailGinBarrier_P(ncclDevComm const* comm, unsigned int* outSignal0,
                                                       unsigned int* outUnused);
NCCL_IR_EXPORT int ncclDevComm_WorldTeam_NRanks_P(ncclDevComm const* comm);
NCCL_IR_EXPORT int ncclDevComm_WorldTeam_Rank_P(ncclDevComm const* comm);
NCCL_IR_EXPORT int ncclDevComm_WorldTeam_Stride_P(ncclDevComm const* comm);
NCCL_IR_EXPORT void ncclDevComm_LsaMultimem_P(ncclDevComm const* comm, unsigned long long* outMcBasePtr);

/* Resource-buffer pointers: the devcomm by pointer, ncclTeam flattened to
 * {nRanks, rank, stride}. */
NCCL_IR_EXPORT void* ncclGetResourceBufferLocalPointer_X(ncclDevComm const* comm, unsigned int handle);
NCCL_IR_EXPORT void* ncclGetResourceBufferLsaPointer_X(ncclDevComm const* comm, unsigned int handle, int peer);
NCCL_IR_EXPORT void* ncclGetResourceBufferPeerPointer_X(ncclDevComm const* comm, unsigned int handle, int teamNRanks,
                                                        int teamRank, int teamStride, int peer);

/* GIN context: the caller allocates ncclGin_C_sizeof() bytes aligned to
 * ncclGin_C_alignof(), and an init shim constructs the context in them.
 * backendMask is ignored: the context always dispatches to every backend in
 * ncclGin_BackendMaskAll(). Pass that value. */
NCCL_IR_EXPORT unsigned long long ncclGin_C_sizeof();
NCCL_IR_EXPORT unsigned long long ncclGin_C_alignof();
NCCL_IR_EXPORT void ncclGin_C_init_P(ncclGin_C* net, unsigned int backendMask, ncclDevComm const* comm,
                                     int contextIndex);
NCCL_IR_EXPORT void ncclGin_C_initRSM_P(ncclGin_C* net, unsigned int backendMask, ncclDevComm const* comm,
                                        int contextIndex, int resourceSharingMode);
NCCL_IR_EXPORT unsigned int ncclGin_BackendMaskAll();
NCCL_IR_EXPORT unsigned int ncclGin_C_connectionId_P(ncclGin_C const* net);
NCCL_IR_EXPORT unsigned int ncclGin_C_contextId_P(ncclGin_C const* net);
NCCL_IR_EXPORT unsigned long long ncclGin_C_ginHandle_P(ncclGin_C const* net);
NCCL_IR_EXPORT unsigned long long ncclGin_C_signalShadows_P(ncclGin_C const* net);

/* GIN signals, counters and flush. `ord` is a libcu++ memory_order value. */
NCCL_IR_EXPORT unsigned long long ncclGinReadSignal_P(ncclGin_C* net, unsigned int signal, int bits, int ord);
NCCL_IR_EXPORT unsigned long long ncclGinReadCounter_P(ncclGin_C* net, unsigned int counter, int bits, int ord);
NCCL_IR_EXPORT void ncclGinResetSignal_P(ncclGin_C* net, unsigned int signal);
NCCL_IR_EXPORT void ncclGinResetCounter_P(ncclGin_C* net, unsigned int counter);
NCCL_IR_EXPORT void ncclGinFlush_P(ncclGin_C* net, ncclCoopAny const* coop, int ord);
NCCL_IR_EXPORT void ncclGinWaitSignal_P(ncclGin_C* net, ncclCoopAny const* coop, unsigned int signal,
                                        unsigned long long least, int bits, int ord);
NCCL_IR_EXPORT void ncclGinWaitCounter_P(ncclGin_C* net, ncclCoopAny const* coop, unsigned int counter,
                                         unsigned long long least, int bits, int ord);
NCCL_IR_EXPORT unsigned long long ncclGinGetSignalShadowPtr_P(ncclGin_C* net, unsigned int signal);

/* GIN data movement. ncclTeam is flattened to {nRanks, rank, stride}. Signal
 * ops: 0=inc, 1=add. Scopes: 0=thread, 1=block, 2=device, 3=system (HIP's
 * numbering, not libcu++'s). Out-of-range values fall back to inc, to thread
 * for givenRelease and to system for requiredRelease, so that no fence the
 * call may need is skipped. PutValue's size is 1, 2, 4 or 8; with any other
 * size the call does nothing: it sends neither the value nor its signal, and
 * neither fences nor synchronizes the coop.
 * Signals are strong or weak as the devcomm was created: with
 * ncclDevCommRequirements::ginStrongSignalsRequired (the default) a signal
 * becomes visible only after every earlier put on this context to the same peer
 * has settled; without it, a signal covers only the put that carries it. */
NCCL_IR_EXPORT void ncclGinPutValue_P(ncclGin_C* net, int teamNRanks, int teamRank, int teamStride, int peer,
                                      ncclWindow_t dstWin, unsigned long long dstOffset, unsigned long long value,
                                      unsigned long long size, int isSignal, unsigned int signalId, int signalOp,
                                      unsigned long long signalOpArg, ncclCoopAny const* coop, int givenRelease,
                                      int requiredRelease);
NCCL_IR_EXPORT void ncclGinPut_P(ncclGin_C* net, int teamNRanks, int teamRank, int teamStride, int peer,
                                 ncclWindow_t dstWin, unsigned long long dstOffset, ncclWindow_t srcWin,
                                 unsigned long long srcOffset, unsigned long long bytes, int isSignal,
                                 unsigned int signalId, int signalOp, unsigned long long signalOpArg, int isCounter,
                                 unsigned int counterId, ncclCoopAny const* coop, int givenRelease,
                                 int requiredRelease);
NCCL_IR_EXPORT void ncclGinSignal_P(ncclGin_C* net, int teamNRanks, int teamRank, int teamStride, int peer,
                                    int isSignal, unsigned int signalId, int signalOp, unsigned long long signalOpArg,
                                    ncclCoopAny const* coop, int givenRelease, int requiredRelease);

/* [RCCL] Experimental armed puts on the GIN Anvil SDMA backend, gfx1250 only
 * (nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h). `channel` is the
 * ncclGinAnvilArmedChannel_t that ncclGinAnvilArmedChannelCreate returned.
 * Post queues a put plus a SignalInc of `signalId` on the channel's peer and
 * returns its sequence number; Send releases the next posted put and returns
 * its sequence number; Done is nonzero once put `seq` has completed. Off
 * gfx1250, or in a bitcode built without the Anvil SDMA backend, Post and Send
 * return 0 and Done returns 0.
 *
 * SendMany sends the next posted put on each of `n` channels, read from the
 * device array `channels`, with one fence; unless `seqs` is null it stores the
 * sequence number sent on each (or 0) in `seqs[i]`, and it returns the number
 * sent. `group` is the ncclGinAnvilArmedGroup_t that
 * ncclGinAnvilArmedGroupCreate returned: GroupChannel returns member `i`, or
 * null, to post on as any channel; GroupSend sends the next round, one put on
 * every member, with one store, and returns the round or 0. Off gfx1250, or
 * without the Anvil SDMA backend, SendMany and GroupSend send nothing and
 * return 0. */
NCCL_IR_EXPORT unsigned long long ncclGinArmedPost_P(ncclGin_C* net, void* channel, ncclWindow_t dstWin,
                                                    unsigned long long dstOffset, ncclWindow_t srcWin,
                                                    unsigned long long srcOffset, unsigned long long bytes,
                                                    unsigned int signalId);
NCCL_IR_EXPORT unsigned long long ncclGinArmedSend_P(void* channel);
NCCL_IR_EXPORT int ncclGinArmedDone_P(void* channel, unsigned long long seq);
NCCL_IR_EXPORT int ncclGinArmedSendMany_P(void* const* channels, int n, unsigned long long* seqs);
NCCL_IR_EXPORT void* ncclGinArmedGroupChannel_P(void* group, int i);
NCCL_IR_EXPORT unsigned long long ncclGinArmedGroupSend_P(void* group);

/* ReduceCopy APIs */
#if defined(__HIPCC__)
/* [RCCL] This header is not hipified: spell bf16 the HIP way. RCCL's device
 * ReduceSum/Copy has no fp8 support, so the F8E4M3/F8E5M2 entry points are CUDA-only. */
#include <hip/hip_bf16.h>
#define NCCL_IR_BF16_T __hip_bfloat16
#else
#define NCCL_IR_BF16_T __nv_bfloat16
#endif
NCCL_IR_EXPORT void ncclLsaReduceSum_I8(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    int8_t* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_U8(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    uint8_t* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_I32(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    int32_t* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_U32(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    uint32_t* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_I64(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    int64_t* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_U64(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    uint64_t* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_F16(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    half* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_F32(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    float* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_F64(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    double* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_BF16(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    NCCL_IR_BF16_T* dst, size_t count, ncclTeam team);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclLsaReduceSum_F8E4M3(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    __nv_fp8_e4m3* dst, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSum_F8E5M2(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    __nv_fp8_e5m2* dst, size_t count, ncclTeam team);
#endif

NCCL_IR_EXPORT void ncclMultimemReduceSum_I32(
    ncclCoopAny coop, int32_t* mcSrc, int32_t* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_U32(
    ncclCoopAny coop, uint32_t* mcSrc, uint32_t* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_I64(
    ncclCoopAny coop, int64_t* mcSrc, int64_t* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_U64(
    ncclCoopAny coop, uint64_t* mcSrc, uint64_t* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_F16(
    ncclCoopAny coop, half* mcSrc, half* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_F32(
    ncclCoopAny coop, float* mcSrc, float* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_F64(
    ncclCoopAny coop, double* mcSrc, double* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_BF16(
    ncclCoopAny coop, NCCL_IR_BF16_T* mcSrc, NCCL_IR_BF16_T* dst, size_t count);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclMultimemReduceSum_F8E4M3(
    ncclCoopAny coop, __nv_fp8_e4m3* mcSrc, __nv_fp8_e4m3* dst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSum_F8E5M2(
    ncclCoopAny coop, __nv_fp8_e5m2* mcSrc, __nv_fp8_e5m2* dst, size_t count);
#endif

NCCL_IR_EXPORT void ncclLsaCopy_I8(
    ncclCoopAny coop, int8_t* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_U8(
    ncclCoopAny coop, uint8_t* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_I32(
    ncclCoopAny coop, int32_t* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_U32(
    ncclCoopAny coop, uint32_t* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_I64(
    ncclCoopAny coop, int64_t* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_U64(
    ncclCoopAny coop, uint64_t* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_F16(
    ncclCoopAny coop, half* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_F32(
    ncclCoopAny coop, float* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_F64(
    ncclCoopAny coop, double* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_BF16(
    ncclCoopAny coop, NCCL_IR_BF16_T* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclLsaCopy_F8E4M3(
    ncclCoopAny coop, __nv_fp8_e4m3* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaCopy_F8E5M2(
    ncclCoopAny coop, __nv_fp8_e5m2* src, ncclWindow_t dstWindow,
    size_t dstOffset, size_t count, ncclTeam team);
#endif

NCCL_IR_EXPORT void ncclMultimemCopy_I32(
    ncclCoopAny coop, int32_t* src, int32_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_U32(
    ncclCoopAny coop, uint32_t* src, uint32_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_I64(
    ncclCoopAny coop, int64_t* src, int64_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_U64(
    ncclCoopAny coop, uint64_t* src, uint64_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_F16(
    ncclCoopAny coop, half* src, half* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_F32(
    ncclCoopAny coop, float* src, float* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_F64(
    ncclCoopAny coop, double* src, double* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_BF16(
    ncclCoopAny coop, NCCL_IR_BF16_T* src, NCCL_IR_BF16_T* mcDst, size_t count);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclMultimemCopy_F8E4M3(
    ncclCoopAny coop, __nv_fp8_e4m3* src, __nv_fp8_e4m3* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemCopy_F8E5M2(
    ncclCoopAny coop, __nv_fp8_e5m2* src, __nv_fp8_e5m2* mcDst, size_t count);
#endif

NCCL_IR_EXPORT void ncclLsaReduceSumCopy_I8(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_U8(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_I32(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_U32(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_I64(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_U64(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_F16(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_F32(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_F64(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_BF16(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_F8E4M3(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
NCCL_IR_EXPORT void ncclLsaReduceSumCopy_F8E5M2(
    ncclCoopAny coop, ncclWindow_t srcWindow, size_t srcOffset,
    ncclWindow_t dstWindow, size_t dstOffset, size_t count, ncclTeam team);
#endif

NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_I32(
    ncclCoopAny coop, int32_t* mcSrc, int32_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_U32(
    ncclCoopAny coop, uint32_t* mcSrc, uint32_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_I64(
    ncclCoopAny coop, int64_t* mcSrc, int64_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_U64(
    ncclCoopAny coop, uint64_t* mcSrc, uint64_t* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_F16(
    ncclCoopAny coop, half* mcSrc, half* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_F32(
    ncclCoopAny coop, float* mcSrc, float* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_F64(
    ncclCoopAny coop, double* mcSrc, double* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_BF16(
    ncclCoopAny coop, NCCL_IR_BF16_T* mcSrc, NCCL_IR_BF16_T* mcDst, size_t count);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_F8E4M3(
    ncclCoopAny coop, __nv_fp8_e4m3* mcSrc, __nv_fp8_e4m3* mcDst, size_t count);
NCCL_IR_EXPORT void ncclMultimemReduceSumCopy_F8E5M2(
    ncclCoopAny coop, __nv_fp8_e5m2* mcSrc, __nv_fp8_e5m2* mcDst, size_t count);
#endif

NCCL_IR_EXPORT void ncclLocalReduceSumCopy_I8(
    ncclCoopAny coop, int nSrc, int8_t* srcBase, size_t srcDispl,
    int nDst, int8_t* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_U8(
    ncclCoopAny coop, int nSrc, uint8_t* srcBase, size_t srcDispl,
    int nDst, uint8_t* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_I32(
    ncclCoopAny coop, int nSrc, int32_t* srcBase, size_t srcDispl,
    int nDst, int32_t* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_U32(
    ncclCoopAny coop, int nSrc, uint32_t* srcBase, size_t srcDispl,
    int nDst, uint32_t* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_I64(
    ncclCoopAny coop, int nSrc, int64_t* srcBase, size_t srcDispl,
    int nDst, int64_t* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_U64(
    ncclCoopAny coop, int nSrc, uint64_t* srcBase, size_t srcDispl,
    int nDst, uint64_t* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_F16(
    ncclCoopAny coop, int nSrc, half* srcBase, size_t srcDispl,
    int nDst, half* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_F32(
    ncclCoopAny coop, int nSrc, float* srcBase, size_t srcDispl,
    int nDst, float* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_F64(
    ncclCoopAny coop, int nSrc, double* srcBase, size_t srcDispl,
    int nDst, double* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_BF16(
    ncclCoopAny coop, int nSrc, NCCL_IR_BF16_T* srcBase, size_t srcDispl,
    int nDst, NCCL_IR_BF16_T* dstBase, size_t dstDispl, size_t count);
#if !defined(__HIPCC__)
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_F8E4M3(
    ncclCoopAny coop, int nSrc, __nv_fp8_e4m3* srcBase, size_t srcDispl,
    int nDst, __nv_fp8_e4m3* dstBase, size_t dstDispl, size_t count);
NCCL_IR_EXPORT void ncclLocalReduceSumCopy_F8E5M2(
    ncclCoopAny coop, int nSrc, __nv_fp8_e5m2* srcBase, size_t srcDispl,
    int nDst, __nv_fp8_e5m2* dstBase, size_t dstDispl, size_t count);
#endif

#endif  /* _NCCL_DEVICE_WRAPPER_H_ */
