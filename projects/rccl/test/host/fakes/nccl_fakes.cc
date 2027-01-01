/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Reusable stubs for the NCCL (`nccl*`) symbols the micro-test binary
// references but doesn't define, so it links without librccl.so. Not
// p2p-specific; see nccl_fakes.h for the controllable-seam philosophy.

#include <cstdarg>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include "nccl.h"
#include "alloc.h"        // ncclCuMemEnable
#include "debug.h"        // ncclDebugLog, ncclDebugLevelMask, ...
#include "param.h"        // ncclLoadParam
#include "rocmwrap.h"     // ncclCuMemHandleType
#include "utils.h"        // busIdToInt64
#include "graph.h"        // ncclTopoCheckP2p / Net / GetLinkType
#include "proxy.h"        // ncclProxy* family
#include "register.h"     // ncclRegLocalIsValid
#include "shm.h"          // ncclShm*
#include "comm.h"         // ncclCommGraphRegister / Deregister
#include "strongstream.h" // ncclStrongStream*
#include "mem_manager.h"  // ncclMemTrack / ncclMemUntrack / ncclDynMemMarkExportToPeer
#include "ipcsocket.h"

#include <algorithm>
#include <functional>
#include <string>

#include "nccl_fakes.h"   // controllable seam hooks

#include <type_traits>

// Signature-drift watchdog: assert each hook still matches the production
// symbol it shadows (templates + macro live in fakes/signature-drift.h).
#include "signature-drift.h"
#include "fail_loud.h"

ASSERT_HOOK_MATCHES_PROD(g_proxyConnect,              ncclProxyConnect);
ASSERT_HOOK_MATCHES_PROD(g_proxyCallBlocking,         ncclProxyCallBlocking);
ASSERT_HOOK_MATCHES_PROD(g_proxyClientQueryFdBlocking, ncclProxyClientQueryFdBlocking);
ASSERT_HOOK_MATCHES_PROD(g_proxyClientBatchQueryFdBlocking, ncclProxyClientBatchQueryFdBlocking);
ASSERT_HOOK_MATCHES_PROD(g_strongStreamAcquire,       ncclStrongStreamAcquire);
ASSERT_HOOK_MATCHES_PROD(g_strongStreamRelease,       ncclStrongStreamRelease);
ASSERT_HOOK_MATCHES_PROD(g_ncclStreamWaitStream,      ncclStreamWaitStream);
// ncclCuMemEnable: header declares `int ncclCuMemEnable()` (rocmwrap.h).
ASSERT_HOOK_MATCHES_PROD(g_cuMemEnable,               ncclCuMemEnable);
ASSERT_HOOK_MATCHES_PROD(g_regLocalIsValid,           ncclRegLocalIsValid);
ASSERT_HOOK_MATCHES_PROD(g_commGraphRegister,         ncclCommGraphRegister);
ASSERT_HOOK_MATCHES_PROD(g_commGraphDeregister,       ncclCommGraphDeregister);
ASSERT_HOOK_MATCHES_PROD(g_memTrackImportFromPeer,    ncclMemTrackImportFromPeer);
ASSERT_HOOK_MATCHES_PROD(g_memTrack,                  ncclMemTrack);
ASSERT_HOOK_MATCHES_PROD(g_memMarkCached,              ncclMemMarkCached);
ASSERT_HOOK_MATCHES_PROD(g_memUntrackDynamic,         ncclMemUntrackDynamic);
ASSERT_HOOK_MATCHES_PROD(g_memUntrackPersist,         ncclMemUntrackPersist);
ASSERT_HOOK_MATCHES_PROD(g_dynMemMarkExportToPeer,    ncclDynMemMarkExportToPeer);
ASSERT_HOOK_MATCHES_PROD(g_shmImportShareableBuffer,  ncclShmImportShareableBuffer);
ASSERT_HOOK_MATCHES_PROD(g_shmIpcClose,               ncclShmIpcClose);

#undef ASSERT_HOOK_MATCHES_PROD

// ---------------------------------------------------------------------------
// Trivial globals
// ---------------------------------------------------------------------------

hipMemAllocationHandleType ncclCuMemHandleType =
    hipMemHandleTypePosixFileDescriptor;

// ---------------------------------------------------------------------------
// Logging / param infrastructure
// ---------------------------------------------------------------------------

uint32_t            ncclDebugLevelMask = 0; // NCCL_LOG_NONE
uint64_t            ncclDebugMask    = 0;
thread_local int    ncclDebugNoWarn  = 0;

static void DefaultNcclDebugLog(ncclDebugLogLevel, unsigned long, const char* filefunc, int line, const char* msg)
{
    std::fprintf(stderr, "[fake] %s:%d %s\n", filefunc ? filefunc : "?", line, msg);
}

std::function<void(ncclDebugLogLevel, unsigned long, const char*, int, const char*)> g_ncclDebugLog =
    DefaultNcclDebugLog;

void ncclDebugLog(ncclDebugLogLevel level,
                             unsigned long     flags,
                             const char*       filefunc,
                             int               line,
                             const char*       fmt,
                             ...)
{
    // debug.cc demotes a WARN raised under NOWARN to INFO.
    if (ncclDebugNoWarn != 0 && level == NCCL_LOG_WARN) level = NCCL_LOG_INFO;
    std::va_list ap;
    va_start(ap, fmt);
    std::va_list again;
    va_copy(again, ap);
    std::string msg(std::max(0, std::vsnprintf(nullptr, 0, fmt, ap)), '\0');
    std::vsnprintf(&msg[0], msg.size() + 1, fmt, again);
    va_end(again);
    va_end(ap);
    g_ncclDebugLog(level, flags, filefunc, line, msg.c_str());
}

// src/debug.cc, same owner as the logging symbols above. A no-op rather than a
// recorder: the name is cosmetic, so nothing a microtest asserts can depend on it.
// Weak, like the pthread_t overload below, so a suite that wants to observe the
// name (bootstrap_micro_fakes.cc) can define its own copy and still link.
__attribute__((weak)) void ncclSetThreadName(std::thread& /*thread*/, const char* /*fmt*/, ...) {}

// src/debug.cc's pthread_t overload; the hook gets the name as production would set it. Default: no-op,
// like production at its NCCL_SET_THREAD_NAME=0 default. Weak so a suite with its own copy still links.
static void DefaultSetThreadName(pthread_t, const char*) {}
std::function<void(pthread_t, const char*)> g_ncclSetThreadName = DefaultSetThreadName;
__attribute__((weak)) void ncclSetThreadName(pthread_t thread, const char* fmt, ...) {
    char name[NCCL_THREAD_NAMELEN];
    std::va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    g_ncclSetThreadName(thread, name);
}

// ncclLoadParam itself is owned solely by env_fakes.cc -- see the comment there.

// Default returns deftVal verbatim -- preserves the pre-hook contract that
// every param sits at its compile-time default.
static int64_t DefaultLoadParam(const char* /*env*/, int64_t deftVal)
{
    return deftVal;
}

std::function<int64_t(const char*, int64_t)> g_loadParam = DefaultLoadParam;

// --- ncclParam<T> runtime (src/param/param.cc, src/param/param_registry.cc) ---
// DEFINE_NCCL_PARAM objects in the compiled production units (e.g. net_ib/connect.cc) register
// themselves and load their value through ncclParamEnvPluginGet. Weak, so a binary that links the
// real param runtime keeps it. Every read is uncached and routed through g_loadParam under the
// key without its "NCCL_" prefix, the same name NCCL_PARAM passes, so tests flip these params
// exactly like the NCCL_PARAM ones; unset (g_loadParam returns the sentinel) yields the default.
__attribute__((weak)) ncclResult_t ncclParamRegistry::add(std::string /*key*/, ncclParamInfo_t /*info*/,
                                                          ncclParamInterface* /*param*/) {
    return ncclSuccess;
}
extern "C" __attribute__((weak)) bool ncclParamIsCacheDisabled(const char* /*key*/) { return true; }
extern "C" __attribute__((weak)) const char* ncclParamEnvPluginGet(const char* key, bool /*envInit*/) {
    constexpr int64_t unset = INT64_MIN;
    const char* name = strncmp(key, "NCCL_", 5) == 0 ? key + 5 : key;
    int64_t value = g_loadParam(name, unset);
    if (value == unset) return nullptr;
    static thread_local char buf[32];
    snprintf(buf, sizeof(buf), "%lld", (long long)value);
    return buf;
}

// ---------------------------------------------------------------------------
// Seams worth controlling from tests (return failure by default)
// ---------------------------------------------------------------------------

// --- Controllable seam: ncclCuMemEnable ---------------------------------
// Default returns 0 (the historical stub behaviour) -- existing tests
// keep flowing into the legacy-IPC arm. Tests for the cuMem*-export arm
// install a hook returning 1.
static int DefaultCuMemEnable() { return 0; }
std::function<int()> g_cuMemEnable = DefaultCuMemEnable;
int ncclCuMemEnable() { return g_cuMemEnable(); }

// --- Controllable seam: ncclProxyClientQueryFdBlocking -------------------
// The cuMem* POSIX_FD arm of ipcRegisterBuffer calls this to ship the
// exported fd to the remote proxy and get an imported-fd handle back.
// Default returns ncclSystemError so unexpected calls fail loudly.
static ncclResult_t DefaultProxyClientQueryFdBlocking(
    struct ncclComm*, struct ncclProxyConnector*, int, int*)
{
    return ncclSystemError;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclProxyConnector*,
                           int, int*)>
    g_proxyClientQueryFdBlocking = DefaultProxyClientQueryFdBlocking;

// --- Controllable seams: ncclProxyConnect / ncclProxyCallBlocking --------
// Default behaviour is the old stub: return ncclSystemError. Happy-path
// tests install a hook that succeeds and writes a canned rmtRegAddr into
// respBuff for ncclProxyMsgRegister.
static ncclResult_t DefaultProxyConnect(struct ncclComm*, int, int, int,
                                        struct ncclProxyConnector*)
{
    return ncclSystemError;
}

static ncclResult_t DefaultProxyCallBlocking(struct ncclComm*,
                                             struct ncclProxyConnector*,
                                             int, void*, int, void*, int)
{
    return ncclSystemError;
}

std::function<ncclResult_t(struct ncclComm*, int, int, int,
                           struct ncclProxyConnector*)>
    g_proxyConnect = DefaultProxyConnect;

std::function<ncclResult_t(struct ncclComm*, struct ncclProxyConnector*,
                           int, void*, int, void*, int)>
    g_proxyCallBlocking = DefaultProxyCallBlocking;

ncclResult_t ncclProxyConnect(struct ncclComm*           comm,
                              int                        transport,
                              int                        send,
                              int                        proxyRank,
                              struct ncclProxyConnector* proxyConn)
{
    return g_proxyConnect(comm, transport, send, proxyRank, proxyConn);
}

ncclResult_t ncclProxyCallBlocking(struct ncclComm*           comm,
                                   struct ncclProxyConnector* proxyConn,
                                   int                        type,
                                   void*                      reqBuff,
                                   int                        reqSize,
                                   void*                      respBuff,
                                   int                        respSize)
{
    return g_proxyCallBlocking(comm, proxyConn, type, reqBuff, reqSize,
                               respBuff, respSize);
}

// A seam rather than a fixed return: the dev_runtime suite's symmetric-memory
// export path needs a real fd to hand on. The default is the previous fixed
// ncclSystemError, so nothing that relied on it failing changed.
static ncclResult_t DefaultNcclProxyClientGetFdBlocking(struct ncclComm*, int, void*, int*)
{
    return ncclSystemError;
}
std::function<ncclResult_t(struct ncclComm*, int, void*, int*)>
    g_ncclProxyClientGetFdBlocking = DefaultNcclProxyClientGetFdBlocking;

ncclResult_t ncclProxyClientGetFdBlocking(struct ncclComm* comm, int rank, void* handle,
                                          int* convertedFd)
{
    return g_ncclProxyClientGetFdBlocking(comm, rank, handle, convertedFd);
}


ncclResult_t ncclProxyClientQueryFdBlocking(struct ncclComm*           comm,
                                            struct ncclProxyConnector* proxyConn,
                                            int                        localFd,
                                            int*                       rmtFd)
{
    return g_proxyClientQueryFdBlocking(comm, proxyConn, localFd, rmtFd);
}

#ifndef RCCL_NCCL_FAKES_OMIT_IPC_FD_CLOSE
int ncclIpcFdClose(ncclIpcFd fd) { return ::close(fd); }
#endif

// --- Controllable seam: ncclRegLocalIsValid -----------------------------
// Default preserves the old stub: report the record as not locally valid
// (so the register-family no-op arm is the default). Tests that drive the
// delegate-when-valid arm install a hook returning true.
static ncclResult_t DefaultRegLocalIsValid(struct ncclReg*, bool* isValid)
{
    if (isValid) *isValid = false;
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclReg*, bool*)>
    g_regLocalIsValid = DefaultRegLocalIsValid;

ncclResult_t ncclRegLocalIsValid(struct ncclReg* reg, bool* isValid)
{
    return g_regLocalIsValid(reg, isValid);
}

static ncclResult_t DefaultShmImportShareableBuffer(struct ncclComm*, int, ncclShmIpcDesc_t*, void**, void**,
                                                    ncclShmIpcDesc_t*)
{
    return ncclSystemError;
}
std::function<ncclResult_t(struct ncclComm*, int, ncclShmIpcDesc_t*, void**, void**, ncclShmIpcDesc_t*)>
    g_shmImportShareableBuffer = DefaultShmImportShareableBuffer;
ncclResult_t ncclShmImportShareableBuffer(struct ncclComm*  comm,
                                          int               proxyRank,
                                          ncclShmIpcDesc_t* desc,
                                          void**            hptr,
                                          void**            dptr,
                                          ncclShmIpcDesc_t* descOut)
{
    return g_shmImportShareableBuffer(comm, proxyRank, desc, hptr, dptr, descOut);
}

static ncclResult_t DefaultShmIpcClose(ncclShmIpcDesc_t*)
{
    return ncclSuccess;
}
std::function<ncclResult_t(ncclShmIpcDesc_t*)> g_shmIpcClose = DefaultShmIpcClose;
ncclResult_t ncclShmIpcClose(ncclShmIpcDesc_t* desc)
{
    return g_shmIpcClose(desc);
}

// src/plugin/profiler.cc, which has no fakes file yet. plugin/net.cc only hands its address to a plugin's init.
ncclResult_t ncclProfilerCallback(void**, int, void*, int64_t, void*)
{
    FailLoudUnfaked("nccl_fakes", "ncclProfilerCallback");
}

// ---------------------------------------------------------------------------
// Topology / graph helpers
// ---------------------------------------------------------------------------

// --- Controllable seam: ncclTopoCheckP2p ----------------------------------
// Default preserves the old stub: report no p2p, no read, no intermediate
// hop, no cuda-p2p, and success. Tests exercising p2pCanConnect's topology
// branches install a hook to report p2p-capable / an intermediate rank / etc.
static ncclResult_t DefaultTopoCheckP2p(int /*rank1*/, int /*rank2*/, int* p2p,
                                 int* read, int* intermediateRank, int* cudaP2p,
                                 int* /*isCrossClique*/)
{
    if (p2p)              *p2p              = 0;
    if (read)             *read             = 0;
    if (intermediateRank) *intermediateRank = -1;
    if (cudaP2p)          *cudaP2p          = 0;
    return ncclSuccess;
}
std::function<ncclResult_t(int, int, int*, int*, int*, int*, int*)>
    g_ncclTopoCheckP2p = DefaultTopoCheckP2p;

// rccl-UnitTestsMicroGraphDev links the real src/graph/paths.cc and search.cc, which define these.
#ifndef RCCL_NCCL_FAKES_OMIT_GRAPH
ncclResult_t ncclTopoCheckP2p(struct ncclComm*       /*comm*/,
                              struct ncclTopoSystem* /*system*/,
                              int                    rank1,
                              int                    rank2,
                              int*                   p2p,
                              int*                   read,
                              int*                   intermediateRank,
                              int*                   cudaP2p,
                              int*                   isCrossClique)
{
    // Default the cross-clique flag to 0 before the hook runs, so hooks that do
    // not care leave it 0 (production reads an otherwise-uninitialised local);
    // a hook that drives the cross-clique arm overwrites it.
    if (isCrossClique) *isCrossClique = 0;
    return g_ncclTopoCheckP2p(rank1, rank2, p2p, read, intermediateRank, cudaP2p, isCrossClique);
}
#endif

// --- Controllable seam: ncclTopoCheckNet ----------------------------------
// Default preserves the old stub: report NET is not better (net = 0).
static ncclResult_t DefaultTopoCheckNet(int /*rank1*/, int /*rank2*/, int* net)
{
    if (net) *net = 0;
    return ncclSuccess;
}
std::function<ncclResult_t(int, int, int*)>
    g_ncclTopoCheckNet = DefaultTopoCheckNet;

#ifndef RCCL_NCCL_FAKES_OMIT_GRAPH
ncclResult_t ncclTopoCheckNet(struct ncclTopoSystem* /*system*/,
                              int                    rank1,
                              int                    rank2,
                              int*                   net)
{
    return g_ncclTopoCheckNet(rank1, rank2, net);
}
#endif

// --- Controllable seam: ncclCommGraphRegister ---------------------------
// Default preserves the old stub: fail with a null handle. Graph-register
// tests install a hook that succeeds and hands back a canned ncclReg*.
static ncclResult_t DefaultCommGraphRegister(struct ncclComm*, void*, size_t,
                                             void** handle)
{
    if (handle) *handle = nullptr;
    return ncclSystemError;
}
std::function<ncclResult_t(struct ncclComm*, void*, size_t, void**)>
    g_commGraphRegister = DefaultCommGraphRegister;

ncclResult_t ncclCommGraphRegister(struct ncclComm* comm,
                                   void*            buff,
                                   size_t           size,
                                   void**           handle)
{
    return g_commGraphRegister(comm, buff, size, handle);
}

// --- Controllable seam: ncclCommGraphDeregister -------------------------
// Default preserves the old stub: succeed. The graph-register-failure and
// cleanup-callback tests install a hook to observe that the deregister ran
// against the expected comm/record.
static ncclResult_t DefaultCommGraphDeregister(struct ncclComm*, struct ncclReg*)
{
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclReg*)>
    g_commGraphDeregister = DefaultCommGraphDeregister;

ncclResult_t ncclCommGraphDeregister(struct ncclComm* comm,
                                     struct ncclReg*  reg)
{
    return g_commGraphDeregister(comm, reg);
}

// --- Controllable seam: ncclShmAllocateShareableBuffer ------------------
// The CE-memcpy arm of p2pSendProxySetup allocates its peer SHM segment
// through this. Default fails so unexpected call sites surface loudly; the
// CE proxy-setup test installs a hook that succeeds and hands back backing
// storage for the host/device SHM pointers.
static ncclResult_t DefaultShmAllocateShareableBuffer(size_t, bool, void*,
                                                      void**, void**)
{
    return ncclSystemError;
}
std::function<ncclResult_t(size_t, bool, void*, void**, void**)>
    g_shmAllocateShareableBuffer = DefaultShmAllocateShareableBuffer;

ncclResult_t ncclShmAllocateShareableBuffer(size_t            size,
                                            bool              legacy,
                                            ncclShmIpcDesc_t* desc,
                                            void**            hptr,
                                            void**            dptr)
{
    return g_shmAllocateShareableBuffer(size, legacy, desc, hptr, dptr);
}

// --- Controllable seam: ncclStrongStreamAcquire ---------------------------
// Default behaviour preserves the old stub: succeed, hand back a null
// hipStream_t. Tests that want to drive failure into the
// devPeerRmtAddrs-allocation block override g_strongStreamAcquire in their
// fixture SetUp().
static ncclResult_t DefaultStrongStreamAcquire(struct ncclCudaGraph,
                                               struct ncclStrongStream*,
                                               bool,
                                               hipStream_t* stream)
{
    if (stream) *stream = nullptr;
    return ncclSuccess;
}

std::function<ncclResult_t(struct ncclCudaGraph,
                           struct ncclStrongStream*,
                           bool,
                           hipStream_t*)>
    g_strongStreamAcquire = DefaultStrongStreamAcquire;

ncclResult_t ncclStrongStreamAcquire(struct ncclCudaGraph graph,
                                     struct ncclStrongStream* ss,
                                     bool                 concurrent,
                                     hipStream_t*         stream)
{
    return g_strongStreamAcquire(graph, ss, concurrent, stream);
}

static ncclResult_t DefaultStrongStreamRelease(struct ncclCudaGraph, struct ncclStrongStream*, bool)
{
    return ncclSuccess;
}

std::function<ncclResult_t(struct ncclCudaGraph, struct ncclStrongStream*, bool)>
    g_strongStreamRelease = DefaultStrongStreamRelease;

ncclResult_t ncclStrongStreamRelease(struct ncclCudaGraph     graph,
                                     struct ncclStrongStream* ss,
                                     bool                     concurrent)
{
    return g_strongStreamRelease(graph, ss, concurrent);
}

static ncclResult_t DefaultStreamWaitStream(hipStream_t, hipStream_t, hipEvent_t)
{
    return ncclSuccess;
}

std::function<ncclResult_t(hipStream_t, hipStream_t, hipEvent_t)> g_ncclStreamWaitStream =
    DefaultStreamWaitStream;

ncclResult_t ncclStreamWaitStream(hipStream_t a, hipStream_t b, hipEvent_t ev)
{
    return g_ncclStreamWaitStream(a, b, ev);
}


// ---------------------------------------------------------------------------
// Memory-manager tracking stubs.
//
// The rebased p2p.cc reaches ncclCuMem{Alloc,Free} and the shareable-buffer
// import/export paths in alloc.h, which now route allocations through the
// ncclMemManager tracking layer. None of the microtests exercise real HIP
// allocation (the ncclCudaCallocAsync macro is shimmed away), so these are
// pure no-ops, except ncclMemTrack / ncclMemUntrackDynamic, which the DDA tests drive as seams.
// ---------------------------------------------------------------------------

// --- Controllable seam: ncclMemTrack ------------------------------------
static ncclResult_t DefaultMemTrack(struct ncclMemManager*, void*, size_t, hipMemGenericAllocationHandle_t,
                                    hipMemAllocationHandleType, ncclMemType_t)
{
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclMemManager*, void*, size_t, hipMemGenericAllocationHandle_t,
                           hipMemAllocationHandleType, ncclMemType_t)>
    g_memTrack = DefaultMemTrack;

ncclResult_t ncclMemTrack(struct ncclMemManager*          manager,
                          void*                           ptr,
                          size_t                          size,
                          hipMemGenericAllocationHandle_t handle,
                          hipMemAllocationHandleType      handleType,
                          ncclMemType_t                   memType)
{
    return g_memTrack(manager, ptr, size, handle, handleType, memType);
}

static void DefaultMemMarkCached(struct ncclMemManager*, void*) {}
std::function<void(struct ncclMemManager*, void*)> g_memMarkCached = DefaultMemMarkCached;

void ncclMemMarkCached(struct ncclMemManager* manager, void* ptr)
{
    g_memMarkCached(manager, ptr);
}

// --- Controllable seam: ncclMemTrackImportFromPeer ----------------------
// ncclP2pImportShareableBuffer's cuMem arm records the mapped remote buffer
// through this before returning success. Default succeeds; the import test
// installs a hook to observe that the cuMem arm reached the tracking call
// (mock-style: no public state carries the record).
static ncclResult_t DefaultMemTrackImportFromPeer(
    struct ncclMemManager*, void*, size_t, hipMemGenericAllocationHandle_t,
    hipMemAllocationHandleType, ncclMemType_t, int, int, void*)
{
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclMemManager*, void*, size_t,
                           hipMemGenericAllocationHandle_t,
                           hipMemAllocationHandleType, ncclMemType_t, int, int,
                           void*)>
    g_memTrackImportFromPeer = DefaultMemTrackImportFromPeer;

ncclResult_t ncclMemTrackImportFromPeer(struct ncclMemManager* manager,
                                        void*                           ptr,
                                        size_t                          size,
                                        hipMemGenericAllocationHandle_t handle,
                                        hipMemAllocationHandleType      handleType,
                                        ncclMemType_t                   memType,
                                        int                             ownerRank,
                                        int                             ownerDev,
                                        void*                           ownerPtr)
{
    return g_memTrackImportFromPeer(manager, ptr, size, handle, handleType,
                                    memType, ownerRank, ownerDev, ownerPtr);
}

ncclResult_t ncclMemUntrack(struct ncclMemManager* /*manager*/,
                            void*                  /*ptr*/,
                            size_t                 /*size*/)
{
    return ncclSuccess;
}

// --- Controllable seam: ncclMemUntrackDynamic ---------------------------
static ncclResult_t DefaultMemUntrackDynamic(struct ncclMemManager*, void*, struct ncclMemUntrackInfo* info)
{
    if (info) {
        info->memType = ncclMemPersist;
        info->dynMemState = ncclDynMemStateActive;
        info->dynMemSize = 0;
    }
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclMemManager*, void*, struct ncclMemUntrackInfo*)> g_memUntrackDynamic =
    DefaultMemUntrackDynamic;

ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager* manager, void* ptr, struct ncclMemUntrackInfo* info)
{
    return g_memUntrackDynamic(manager, ptr, info);
}

// --- Controllable seam: ncclMemUntrackPersist --------------------------
static ncclResult_t DefaultMemUntrackPersist(struct ncclMemManager*, void*, size_t)
{
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclMemManager*, void*, size_t)> g_memUntrackPersist = DefaultMemUntrackPersist;

ncclResult_t ncclMemUntrackPersist(struct ncclMemManager* manager, void* ptr, size_t size)
{
    return g_memUntrackPersist(manager, ptr, size);
}

// --- Controllable seam: ncclDynMemMarkExportToPeer ----------------------
// ncclP2pAllocateShareableBuffer's cuMem arm marks a freshly-allocated
// buffer for export only when it has a manager, a real peer, and a
// non-persistent memtype. Default succeeds; the alloc tests install a hook
// to observe whether that gating decision fired (mock-style).
static ncclResult_t DefaultDynMemMarkExportToPeer(struct ncclMemManager*,
                                                  void*, int)
{
    return ncclSuccess;
}
std::function<ncclResult_t(struct ncclMemManager*, void*, int)>
    g_dynMemMarkExportToPeer = DefaultDynMemMarkExportToPeer;

ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager,
                                        void*                  ptr,
                                        int                    peerRank)
{
    return g_dynMemMarkExportToPeer(manager, ptr, peerRank);
}

// Batch fd-query variant added upstream for multi-segment registration.
// The POSIX_FD, cross-process arm of ipcHandleMultiSegmentRegistration ships
// every exported segment fd to the remote proxy and gets an imported-fd
// handle per segment back. Default returns ncclSystemError so unexpected
// call sites fail loudly; tests driving that arm install a hook that
// succeeds and fills the imported-fd array.
static ncclResult_t DefaultProxyClientBatchQueryFdBlocking(
    struct ncclComm*, struct ncclProxyConnector*, int*, int*, int)
{
    return ncclSystemError;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclProxyConnector*,
                           int*, int*, int)>
    g_proxyClientBatchQueryFdBlocking = DefaultProxyClientBatchQueryFdBlocking;

ncclResult_t ncclProxyClientBatchQueryFdBlocking(struct ncclComm*           comm,
                                                 struct ncclProxyConnector* proxyConn,
                                                 int*                       localFds,
                                                 int*                       rmtFds,
                                                 int                        numSegments)
{
    return g_proxyClientBatchQueryFdBlocking(comm, proxyConn, localFds, rmtFds,
                                             numSegments);
}

// NCCL_PARAM(MultiSegmentRegister, ...) generated symbol. Defaults to 0 so the
// `multiSegment && ... ncclParamMultiSegmentRegister()` guard in p2p.cc
// keeps the single-segment path the microtests exercise; g_loadParam can flip it.
int64_t ncclParamMultiSegmentRegister() { return g_loadParam("MULTI_SEGMENT_REGISTER", 0); }

// ---------------------------------------------------------------------------
// Reset
// ---------------------------------------------------------------------------

void ResetNcclFakes()
{
    g_ncclDebugLog                 = DefaultNcclDebugLog;
    g_ncclProxyClientGetFdBlocking = DefaultNcclProxyClientGetFdBlocking;
    g_strongStreamAcquire          = DefaultStrongStreamAcquire;
    g_strongStreamRelease          = DefaultStrongStreamRelease;
    g_ncclStreamWaitStream         = DefaultStreamWaitStream;
    g_proxyConnect                 = DefaultProxyConnect;
    g_proxyCallBlocking            = DefaultProxyCallBlocking;
    g_loadParam                    = DefaultLoadParam;
    g_cuMemEnable                  = DefaultCuMemEnable;
    g_proxyClientQueryFdBlocking   = DefaultProxyClientQueryFdBlocking;
    g_proxyClientBatchQueryFdBlocking = DefaultProxyClientBatchQueryFdBlocking;
    g_memTrackImportFromPeer       = DefaultMemTrackImportFromPeer;
    g_memTrack                     = DefaultMemTrack;
    g_memMarkCached                = DefaultMemMarkCached;
    g_memUntrackDynamic            = DefaultMemUntrackDynamic;
    g_memUntrackPersist            = DefaultMemUntrackPersist;
    g_dynMemMarkExportToPeer       = DefaultDynMemMarkExportToPeer;
    g_ncclTopoCheckP2p             = DefaultTopoCheckP2p;
    g_ncclTopoCheckNet             = DefaultTopoCheckNet;
    g_regLocalIsValid              = DefaultRegLocalIsValid;
    g_shmAllocateShareableBuffer   = DefaultShmAllocateShareableBuffer;
    g_shmImportShareableBuffer     = DefaultShmImportShareableBuffer;
    g_shmIpcClose                  = DefaultShmIpcClose;
    g_commGraphRegister            = DefaultCommGraphRegister;
    g_commGraphDeregister          = DefaultCommGraphDeregister;
    ncclCuMemHandleType            = hipMemHandleTypePosixFileDescriptor;
    g_ncclSetThreadName            = DefaultSetThreadName;
}

// ppc64le TOC references survive --gc-sections, so rome_models.cc's
// extern topoPathTypeStr[] needs a definition even when the code path is dead.
// Weak so that tests linking topo_stubs.cc (which has a strong definition) win.
#if defined(__powerpc64__) || defined(__PPC64__)
#ifndef RCCL_NCCL_FAKES_OMIT_GRAPH
#include "graph.h"
__attribute__((weak)) const char* topoPathTypeStr[] = {"LOC", "XGMI", "NVB", "C2C", "PIX", "PXB", "P2C", "PXN", "PHB", "SYS", "NET", "DIS"};
#endif
#endif
