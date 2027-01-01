/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * No-op host stubs for the dev_runtime micro-test binary.
 *
 * dev_runtime.cc is #included whole into dev-runtime-test.cc, which leaves
 * undefined references to everything the translation unit calls but does not
 * define. These inert host-side definitions let the binary link without
 * librccl.so or a GPU. Real headers are included so every signature is checked
 * against the real declaration rather than hand-transcribed.
 *************************************************************************/

#include "comm.h"
#include "bootstrap.h"
#include "argcheck.h"
#include "group.h"
#include "param.h"
#include "proxy.h"
#include "sym_kernels.h"
#include "allocator.h"
#include "utils.h"
#include "cudawrap.h"
#include "dev_runtime_internal.h"
#include "gin/gin_host.h"
#ifdef ENABLE_ROCSHMEM_GIN
#include "gin/gin_host_anvil_sdma.h"
#endif
#include "rma/rma_proxy.h"
#include "nccl_device/core_tmp.h"
#include "nccl_device/lsa_barrier.h"
#include "nccl_device/gin_barrier.h"

#include "fakes/dev_runtime_micro_fakes.h"
#include "fakes/fail_loud.h"
#include "fakes/hip_fakes.h"   // shared HIP seams + InstallHipVmmEmulator()
#include "fakes/mgmt_task_enq_fakes.h"  // ResetMgmtTaskEnqFakes()
#include "fakes/nccl_device_core_fakes.h"  // ncclTeam* accessors + ResetNcclDeviceCoreFakes()
#include "fakes/nccl_fakes.h"  // g_ncclProxyClientGetFdBlocking, ResetNcclFakes()
#include "signature-drift.h"

#include <fcntl.h>
#include <sys/mman.h>

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>

// ---------------------------------------------------------------------------
// Globals the translation unit references.
// ---------------------------------------------------------------------------
// Use POSIX-FD handles so the single-rank success path takes the no-export /
// reuse-local branch in symMemory{Export,ImportAndMap}SegmentHandle (no real
// shareable-handle export/import needed).


// devcomm compat tables (defined in devcomm/devcomm_v*.cc in the real build).
// Binaries that need v22902, v22907 and v23204 compile their sources for real; the
// rest only need to exist for getNcclVersionCompat's table to link.
struct ncclDevCommCompat ncclDevCommCompat_v23000 = {};
struct ncclDevCommCompat ncclDevCommCompat_v23100 = {};

// ---------------------------------------------------------------------------
// Debug / error.
// ---------------------------------------------------------------------------
const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }

// ---------------------------------------------------------------------------
// Bootstrap.
// ---------------------------------------------------------------------------
static ncclResult_t DefaultAllGather(void*, void*, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, void*, int)> g_devrBootstrapAllGather = DefaultAllGather;

ncclResult_t bootstrapAllGather(void* bs, void* buf, int bytes) { return g_devrBootstrapAllGather(bs, buf, bytes); }
// Seam: ncclDevrWindowRegisterInGroup and ncclDevrCommCreateInternal both
// NCCLCHECKGOTO this, so their closing-barrier failure arms are only reachable
// by driving it.
static ncclResult_t DefaultBootstrapBarrier(void*, int, int, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, int, int, int)> g_devrBootstrapBarrier = DefaultBootstrapBarrier;

ncclResult_t bootstrapBarrier(void* b, int rank, int nRanks, int tag) {
  return g_devrBootstrapBarrier(b, rank, nRanks, tag);
}
// Seams: symMemoryMapLsaTeam NCCLCHECKGOTOs both of these, so their failure
// arms are only reachable by driving them.
static ncclResult_t DefaultIntraNodeBarrier(void*, int*, int, int, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, int*, int, int, int)> g_devrBootstrapIntraNodeBarrier = DefaultIntraNodeBarrier;

ncclResult_t bootstrapIntraNodeBarrier(void* bs, int* ranks, int self, int size, int tag) {
  return g_devrBootstrapIntraNodeBarrier(bs, ranks, self, size, tag);
}

static ncclResult_t DefaultIntraNodeAllGather(void*, int*, int, int, void*, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, int*, int, int, void*, int)> g_devrBootstrapIntraNodeAllGather =
    DefaultIntraNodeAllGather;

ncclResult_t bootstrapIntraNodeAllGather(void* bs, int* ranks, int self, int size, void* buf, int bytes) {
  return g_devrBootstrapIntraNodeAllGather(bs, ranks, self, size, buf, bytes);
}

static ncclResult_t DefaultBootstrapSend(void*, int, int, void*, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, int, int, void*, int)> g_devrBootstrapSend = DefaultBootstrapSend;
ASSERT_HOOK_MATCHES_PROD(g_devrBootstrapSend, bootstrapSend);

ncclResult_t bootstrapSend(void* bs, int peer, int tag, void* data, int size) {
  return g_devrBootstrapSend(bs, peer, tag, data, size);
}

static ncclResult_t DefaultBootstrapRecv(void*, int, int, void*, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, int, int, void*, int)> g_devrBootstrapRecv = DefaultBootstrapRecv;
ASSERT_HOOK_MATCHES_PROD(g_devrBootstrapRecv, bootstrapRecv);

ncclResult_t bootstrapRecv(void* bs, int peer, int tag, void* data, int size) {
  return g_devrBootstrapRecv(bs, peer, tag, data, size);
}

// ---------------------------------------------------------------------------
// Public registration API.
// ---------------------------------------------------------------------------
// Seams: ncclDevrWindowRegisterInGroup takes a local registration up front and
// releases it on every failure path, which is only observable by counting.
static ncclResult_t DefaultCommRegister(const ncclComm_t, void*, size_t, void** handle) {
  if (handle) *handle = reinterpret_cast<void*>(0x1234);
  return ncclSuccess;
}
std::function<ncclResult_t(const ncclComm_t, void*, size_t, void**)> g_devrNcclCommRegister = DefaultCommRegister;

ncclResult_t ncclCommRegister(const ncclComm_t comm, void* ptr, size_t size, void** handle) {
  return g_devrNcclCommRegister(comm, ptr, size, handle);
}

static ncclResult_t DefaultCommDeregister(const ncclComm_t, void*) { return ncclSuccess; }
std::function<ncclResult_t(const ncclComm_t, void*)> g_devrNcclCommDeregister = DefaultCommDeregister;

ncclResult_t ncclCommDeregister(const ncclComm_t comm, void* handle) {
  return g_devrNcclCommDeregister(comm, handle);
}
// Seam: ncclDevCommDestroy releases its resource window through the public
// wrapper, so the branch is only observable by counting.
static ncclResult_t DefaultCommWindowDeregister(ncclComm_t, ncclWindow_t) { return ncclSuccess; }
std::function<ncclResult_t(ncclComm_t, ncclWindow_t)> g_devrNcclCommWindowDeregister = DefaultCommWindowDeregister;

ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win) {
  return g_devrNcclCommWindowDeregister(comm, win);
}

// ---------------------------------------------------------------------------
// Group state machine.
// ---------------------------------------------------------------------------

// group.cc's thread-local group state, which group.h's inline helpers read, for binaries without group.cc.
#ifndef RCCL_DEV_RUNTIME_MICRO_FAKES_OMIT_GROUP_STATE
thread_local int ncclGroupDepth = 0;
thread_local ncclResult_t ncclGroupError = ncclSuccess;
#endif

// Emitted by init.cc, which this binary does not link, so the redirected
// NCCL_PARAM in dev_runtime.cc does not cover it. Routed through g_loadParam
// like the params dev_runtime.cc owns, so a test can drive the NCCL_WIN_ENABLE=0
// opt-out in ncclCommWindowRegister_impl.
int64_t ncclParamWinEnable() { return g_loadParam("WIN_ENABLE", 1); }

// ---------------------------------------------------------------------------
// Proxy.
// ---------------------------------------------------------------------------
// The real proxy hands back an fd the caller owns and closes. Returning -1
// would make the SYSCHECK on close() in symMemoryImportAndMapSegmentHandle fail
// and read like an import bug, so hand out a real descriptor the code can close.


// ---------------------------------------------------------------------------
// Space allocator.
// ---------------------------------------------------------------------------
void         ncclSpaceConstruct(struct ncclSpace*) {}
void         ncclSpaceDestruct(struct ncclSpace*) {}
// Seams: symMemoryObtain NCCLCHECKGOTOs the alloc, and its rollback is only
// observable through the matching free.
static ncclResult_t DefaultSpaceAlloc(struct ncclSpace*, int64_t, int64_t, int, int64_t* outOffset) {
  if (outOffset) *outOffset = 0;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclSpace*, int64_t, int64_t, int, int64_t*)> g_devrSpaceAlloc = DefaultSpaceAlloc;

ncclResult_t ncclSpaceAlloc(struct ncclSpace* sp, int64_t total, int64_t size, int align, int64_t* outOffset) {
  return g_devrSpaceAlloc(sp, total, size, align, outOffset);
}

static ncclResult_t DefaultSpaceFree(struct ncclSpace*, int64_t, int64_t) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclSpace*, int64_t, int64_t)> g_devrSpaceFree = DefaultSpaceFree;

ncclResult_t ncclSpaceFree(struct ncclSpace* sp, int64_t offset, int64_t size) {
  return g_devrSpaceFree(sp, offset, size);
}

// ---------------------------------------------------------------------------
// Shadow pool.
// ---------------------------------------------------------------------------
void         ncclShadowPoolConstruct(struct ncclShadowPool*) {}
ncclResult_t ncclShadowPoolDestruct(struct ncclShadowPool*, hipStream_t) { return ncclSuccess; }
// The real pool hands out a device object plus a host shadow of it. Here one
// zeroed host buffer stands in for both, so ToHost is the identity: callers
// that write through the host pointer (allocAndPopulateSegmentWindows) get real
// storage rather than the nullptr the previous stub returned.
// Live allocations, so a freed handle stops resolving. Without this the fake
// hands a freed pointer back from ToHost and callers that decode a stale handle
// read through it -- the real pool drops the mapping on free.
static std::set<void*>& ShadowPoolLive() {
  static std::set<void*> live;
  return live;
}

static ncclResult_t DefaultShadowPoolAlloc(struct ncclShadowPool*, size_t size, void** outDevObj, void** outHostObj,
                                           hipStream_t) {
  void* p = calloc(1, size != 0 ? size : 1);
  if (p == nullptr) return ncclSystemError;
  ShadowPoolLive().insert(p);
  if (outDevObj) *outDevObj = p;
  if (outHostObj) *outHostObj = p;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclShadowPool*, size_t, void**, void**, hipStream_t)> g_devrShadowPoolAlloc =
    DefaultShadowPoolAlloc;

ncclResult_t ncclShadowPoolAlloc(struct ncclShadowPool* pool, size_t size, void** outDevObj, void** outHostObj,
                                 hipStream_t stream) {
  return g_devrShadowPoolAlloc(pool, size, outDevObj, outHostObj, stream);
}

static ncclResult_t DefaultShadowPoolFree(struct ncclShadowPool*, void* devObj, hipStream_t) {
  ShadowPoolLive().erase(devObj);
  free(devObj);
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclShadowPool*, void*, hipStream_t)> g_devrShadowPoolFree = DefaultShadowPoolFree;

ncclResult_t ncclShadowPoolFree(struct ncclShadowPool* pool, void* devObj, hipStream_t stream) {
  return g_devrShadowPoolFree(pool, devObj, stream);
}

static ncclResult_t DefaultShadowPoolToHost(struct ncclShadowPool*, void* devObj, void** outHostObj) {
  if (ShadowPoolLive().count(devObj) == 0) return ncclInternalError;  // freed or never ours, as in allocator.cc
  if (outHostObj) *outHostObj = devObj;  // same buffer, see above
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclShadowPool*, void*, void**)> g_devrShadowPoolToHost = DefaultShadowPoolToHost;

ncclResult_t ncclShadowPoolToHost(struct ncclShadowPool* pool, void* devObj, void** outHostObj) {
  return g_devrShadowPoolToHost(pool, devObj, outHostObj);
}

// ---------------------------------------------------------------------------
// Intrusive address map.
// ---------------------------------------------------------------------------
// Seam: the window-map insert is NCCLCHECKGOTO'd at the deepest rollback in
// ncclDevrWindowRegisterInGroup, so that unwind needs this to be drivable.
static ncclResult_t DefaultIntruAddressMapInsert(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t,
                                                void*) {
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t, void*)>
    g_devrIntruAddressMapInsert = DefaultIntruAddressMapInsert;

ncclResult_t ncclIntruAddressMapInsert_untyped(struct ncclIntruAddressMap_untyped* m, int a, int b, int c,
                                               uintptr_t k, void* v) {
  return g_devrIntruAddressMapInsert(m, a, b, c, k, v);
}
// Seam: findCommAndHostWindowFromDeviceWindow resolves a device window through
// this map, so every public pointer accessor needs it to answer.
static ncclResult_t DefaultIntruAddressMapFind(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t,
                                               void** out) {
  if (out) *out = nullptr;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t, void**)>
    g_devrIntruAddressMapFind = DefaultIntruAddressMapFind;

ncclResult_t ncclIntruAddressMapFind_untyped(struct ncclIntruAddressMap_untyped* map, int a, int b, int c,
                                             uintptr_t key, void** out) {
  return g_devrIntruAddressMapFind(map, a, b, c, key, out);
}
ncclResult_t ncclIntruAddressMapRemove_untyped(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t) {
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Memory stack spill lives in utils_fakes.cc, which owns src/misc/utils.cc's
// symbols and now links into this binary alongside this file. That version
// builds a reclaimable hunk chain rather than leaking each spill, so
// ncclMemoryStackDestruct (also there) actually frees them.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// GIN host.
// ---------------------------------------------------------------------------
ncclResult_t ncclGetGinType(struct ncclComm*, ncclGinType_t* ginType) {
  if (ginType) *ginType = NCCL_GIN_TYPE_NONE;
  return ncclSuccess;
}
ncclResult_t ncclGetRailedGinType(struct ncclComm*, ncclGinType_t* ginType) {
  if (ginType) *ginType = NCCL_GIN_TYPE_NONE;
  return ncclSuccess;
}
// Seam: ncclDevrCommCreateInternal latches GIN only after this succeeds.
static ncclResult_t DefaultGinConnectOnce(struct ncclComm*) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclComm*)> g_devrGinConnectOnce = DefaultGinConnectOnce;

ncclResult_t ncclGinConnectOnce(struct ncclComm* comm) { return g_devrGinConnectOnce(comm); }
// Seam: reached only for a devComm that requests a GIN connection.
// ncclDevrCommCreateInternal calls this after swapping the thread into relaxed
// stream-capture mode. The default succeeds; a test that needs GIN setup to fail
// installs its own so the capture-mode restore can be observed.
static ncclResult_t DefaultGinDevCommSetup(struct ncclComm*, struct ncclDevCommRequirements const*,
                                           struct ncclDevResourceRequirements*, struct ncclGinBarrierReq const*, int,
                                           struct ncclDevComm* devComm, uint32_t, struct ncclDevCommCompat const*) {
  devComm->ginContextCount = 1;
  devComm->ginHandles[0] = reinterpret_cast<void*>(0xACE);
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclDevCommRequirements const*,
                           struct ncclDevResourceRequirements*, struct ncclGinBarrierReq const*, int,
                           struct ncclDevComm*, uint32_t, struct ncclDevCommCompat const*)>
    g_devrGinDevCommSetup = DefaultGinDevCommSetup;
ASSERT_HOOK_MATCHES_PROD(g_devrGinDevCommSetup, ncclGinDevCommSetup);

ncclResult_t ncclGinDevCommSetup(struct ncclComm* comm, struct ncclDevCommRequirements const* reqs,
                                 struct ncclDevResourceRequirements* resReqs,
                                 struct ncclGinBarrierReq const* barrierReqs, int nBarrierReqs,
                                 struct ncclDevComm* devComm, uint32_t deviceCodeVersion,
                                 struct ncclDevCommCompat const* devCompat) {
  return g_devrGinDevCommSetup(comm, reqs, resReqs, barrierReqs, nBarrierReqs, devComm, deviceCodeVersion,
                               devCompat);
}

static ncclResult_t DefaultGinDevCommFree(struct ncclComm*, struct ncclDevComm const*) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclComm*, struct ncclDevComm const*)> g_devrGinDevCommFree = DefaultGinDevCommFree;
ncclResult_t ncclGinDevCommFree(struct ncclComm* comm, struct ncclDevComm const* devComm) {
  return g_devrGinDevCommFree(comm, devComm);
}
void ncclGinDevCommClearFields(struct ncclDevComm* devComm) {
  devComm->ginContextCount = 0;
  for (auto& handle : devComm->ginHandles) handle = nullptr;
}
#ifdef ENABLE_ROCSHMEM_GIN
// Only referenced from ncclDevrCommCreateInternal's SDMA signal-binding block,
// which is itself behind ENABLE_ROCSHMEM_GIN. Copied from develop's
// test/DevRuntimeTestsStubs.cc (#10388), which still backs rccl-UnitTestsDevRuntime.
ncclResult_t ncclGinAnvilBindResourceWindowSignals(struct ncclComm*, void*, size_t, int, int) {
  return ncclSuccess;
}
#endif
// Seams: symMemoryRegisterGin NCCLCHECKs both, and its rollback path is only
// observable through the deregister count.
static ncclResult_t DefaultGinRegister(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS],
                                       ncclGinWindow_t[NCCL_GIN_MAX_CONNECTIONS],
                                       uint32_t[NCCL_GIN_MAX_ACTIVE_BACKENDS], int, bool, int) {
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS],
                           ncclGinWindow_t[NCCL_GIN_MAX_CONNECTIONS], uint32_t[NCCL_GIN_MAX_ACTIVE_BACKENDS], int,
                           bool, int)>
    g_devrGinRegister = DefaultGinRegister;

ncclResult_t ncclGinRegister(struct ncclComm* comm, void* addr, size_t size,
                             void* hostWins[NCCL_GIN_MAX_CONNECTIONS],
                             ncclGinWindow_t devWins[NCCL_GIN_MAX_CONNECTIONS],
                             uint32_t ginWinGenerations[NCCL_GIN_MAX_ACTIVE_BACKENDS], int winFlags,
                             bool multiSegment, int memType) {
  return g_devrGinRegister(comm, addr, size, hostWins, devWins, ginWinGenerations, winFlags, multiSegment, memType);
}

static ncclResult_t DefaultGinRegisterMultiSeg(struct ncclComm* comm, void* addr, size_t size,
                                               void* hostWins[NCCL_GIN_MAX_CONNECTIONS],
                                               ncclGinWindow_t devWins[NCCL_GIN_MAX_CONNECTIONS],
                                               uint32_t gens[NCCL_GIN_MAX_ACTIVE_BACKENDS], int winFlags,
                                               bool multiSegment, int memType) {
  return g_devrGinRegister(comm, addr, size, hostWins, devWins, gens, winFlags, multiSegment, memType);
}
std::function<ncclResult_t(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS],
                           ncclGinWindow_t[NCCL_GIN_MAX_CONNECTIONS], uint32_t[NCCL_GIN_MAX_ACTIVE_BACKENDS], int,
                           bool, int)>
    g_devrGinRegisterMultiSeg = DefaultGinRegisterMultiSeg;

ncclResult_t rcclGinRegisterMultiSeg(struct ncclComm* comm, void* addr, size_t size,
                                     void* hostWins[NCCL_GIN_MAX_CONNECTIONS],
                                     ncclGinWindow_t devWins[NCCL_GIN_MAX_CONNECTIONS],
                                     uint32_t ginWinGenerations[NCCL_GIN_MAX_ACTIVE_BACKENDS], int winFlags,
                                     int memType) {
  return g_devrGinRegisterMultiSeg(comm, addr, size, hostWins, devWins, ginWinGenerations, winFlags, true, memType);
}

static ncclResult_t DefaultGinDeregister(struct ncclComm*, void*[NCCL_GIN_MAX_CONNECTIONS],
                                         uint32_t const[NCCL_GIN_MAX_ACTIVE_BACKENDS]) {
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, void*[NCCL_GIN_MAX_CONNECTIONS],
                           uint32_t const[NCCL_GIN_MAX_ACTIVE_BACKENDS])>
    g_devrGinDeregister = DefaultGinDeregister;

ncclResult_t ncclGinDeregister(struct ncclComm* comm, void* hostWins[NCCL_GIN_MAX_CONNECTIONS],
                               uint32_t const ginWinGenerations[NCCL_GIN_MAX_ACTIVE_BACKENDS]) {
  return g_devrGinDeregister(comm, hostWins, ginWinGenerations);
}

// ---------------------------------------------------------------------------
// RMA proxy.
// ---------------------------------------------------------------------------
// Seams: symMemoryRegisterRma NCCLCHECKs both.
static ncclResult_t DefaultRmaProxyConnectOnce(struct ncclComm*) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclComm*)> g_devrRmaProxyConnectOnce = DefaultRmaProxyConnectOnce;

ncclResult_t ncclRmaProxyConnectOnce(struct ncclComm* comm) { return g_devrRmaProxyConnectOnce(comm); }

static ncclResult_t DefaultRmaProxyRegister(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS]) {
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS])> g_devrRmaProxyRegister =
    DefaultRmaProxyRegister;

ncclResult_t ncclRmaProxyRegister(struct ncclComm* comm, void* addr, size_t size,
                                  void* hostWins[NCCL_GIN_MAX_CONNECTIONS]) {
  return g_devrRmaProxyRegister(comm, addr, size, hostWins);
}

static ncclResult_t DefaultRmaProxyRegisterMultiSeg(struct ncclComm* comm, void* addr, size_t size,
                                                    void* hostWins[NCCL_GIN_MAX_CONNECTIONS]) {
  return g_devrRmaProxyRegister(comm, addr, size, hostWins);
}
std::function<ncclResult_t(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS])>
    g_devrRmaProxyRegisterMultiSeg = DefaultRmaProxyRegisterMultiSeg;

ncclResult_t rcclRmaProxyRegisterMultiSeg(struct ncclComm* comm, void* addr, size_t size,
                                          void* hostWins[NCCL_GIN_MAX_CONNECTIONS]) {
  return g_devrRmaProxyRegisterMultiSeg(comm, addr, size, hostWins);
}

static ncclResult_t DefaultRmaProxyDeregister(struct ncclComm*, void*[NCCL_GIN_MAX_CONNECTIONS]) {
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, void*[NCCL_GIN_MAX_CONNECTIONS])> g_devrRmaProxyDeregister =
    DefaultRmaProxyDeregister;

ncclResult_t ncclRmaProxyDeregister(struct ncclComm* comm, void* wins[NCCL_GIN_MAX_CONNECTIONS]) {
  return g_devrRmaProxyDeregister(comm, wins);
}

// ---------------------------------------------------------------------------
// devr internal helpers (defined elsewhere in the real build).
// ---------------------------------------------------------------------------
static ncclResult_t DefaultPopulateSegmentSizes(struct ncclDevrMemory*, int) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclDevrMemory*, int)> g_devrPopulateSegmentSizes = DefaultPopulateSegmentSizes;

ncclResult_t ncclDevrPopulateSegmentSizes(struct ncclDevrMemory* mem, int numSegments) {
  return g_devrPopulateSegmentSizes(mem, numSegments);
}
static ncclResult_t DefaultDevrAllocAndPopulateSegmentWindows(struct ncclDevrState*, struct ncclDevrMemory*,
                                                              hipStream_t, struct ncclSegmentWindow** out) {
  if (out) *out = nullptr;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclDevrState*, struct ncclDevrMemory*, hipStream_t, struct ncclSegmentWindow**)>
    g_devrAllocAndPopulateSegmentWindows = DefaultDevrAllocAndPopulateSegmentWindows;

ncclResult_t ncclDevrAllocAndPopulateSegmentWindows(struct ncclDevrState* devr, struct ncclDevrMemory* mem,
                                                    hipStream_t stream, struct ncclSegmentWindow** out) {
  return g_devrAllocAndPopulateSegmentWindows(devr, mem, stream, out);
}

// The segment cross-rank layout check and the GIN segment-info build, both
// reached from symMemoryRegisterGin and both real in dev_runtime_segments.cc.
// dev-runtime-test.cc compiles that source and routes these seams to it, so
// the no-op defaults here only serve the other binaries linking this file,
// which never enable GIN and so never reach either call.
static ncclResult_t DefaultVerifySegmentLayouts(struct ncclDevrMemory*, struct ncclComm*) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclDevrMemory*, struct ncclComm*)> g_devrVerifySegmentLayouts =
    DefaultVerifySegmentLayouts;

ncclResult_t ncclDevrVerifySegmentLayouts(struct ncclDevrMemory* mem, struct ncclComm* comm) {
  return g_devrVerifySegmentLayouts(mem, comm);
}

static ncclResult_t DefaultBuildGinSegmentInfos(struct ncclDevrMemory*) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclDevrMemory*)> g_devrBuildGinSegmentInfos = DefaultBuildGinSegmentInfos;

ncclResult_t ncclDevrBuildGinSegmentInfos(struct ncclDevrMemory* mem) { return g_devrBuildGinSegmentInfos(mem); }

// Real body lives in dev_runtime_segments.cc. dev-runtime-test.cc compiles that
// file as RealDevrCheckRegistrationSupport so this seam stays injectable; the
// fixture points the hook at the real body.
static ncclResult_t DefaultCheckRegistrationSupport(void*, size_t, struct ncclComm*, bool, int) { return ncclSuccess; }
std::function<ncclResult_t(void*, size_t, struct ncclComm*, bool, int)> g_devrCheckRegistrationSupport =
    DefaultCheckRegistrationSupport;

ncclResult_t ncclDevrCheckRegistrationSupport(void* userPtr, size_t userSize, struct ncclComm* comm,
                                              bool hasSysmemSegment, int winFlags) {
  return g_devrCheckRegistrationSupport(userPtr, userSize, comm, hasSysmemSegment, winFlags);
}

// The host-side ncclTeam* accessors live in fakes/nccl_device_core_fakes.cc; this
// file's Reset chains theirs.

// ---------------------------------------------------------------------------
// CFT logical endpoints (real in cft_dev_runtime.cc).
// ---------------------------------------------------------------------------
// Sizes first: ncclDevrInitOnce stores both into devrState, so the default
// mirrors the real computeCftSizes on ROCm (gpuCftSupport == 0, no logical endpoints):
// both sizes are 1, matching DevRuntimeTestsStubs.cc and cft_dev_runtime.cc:128-136.
static ncclResult_t DefaultComputeCftSizes(struct ncclComm* /*comm*/, int* cftSize, int* cftMcSize) {
  *cftSize = 1;
  *cftMcSize = 1;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, int*, int*)> g_devrComputeCftSizes = DefaultComputeCftSizes;
ncclResult_t computeCftSizes(struct ncclComm* comm, int* cftSize, int* cftMcSize) {
  return g_devrComputeCftSizes(comm, cftSize, cftMcSize);
}
ASSERT_HOOK_MATCHES_PROD(g_devrComputeCftSizes, computeCftSizes);

// The bind/obtain half. Every call site is guarded by a live logical-endpoint
// id or an explicit CFT request, and a zero-initialised comm has neither, so
// these are link satisfiers on paths most suites never reach. Success rather
// than ::abort() so a CFT test fails on its own assertion instead of taking the
// whole binary down. symBindTeamLe is a seam (g_devrSymBindTeamLe) so
// SymMemoryObtainCftTest can see which endpoints symMemoryObtain binds.
static ncclResult_t DefaultSymBindTeamLe(struct ncclComm*, struct ncclDevrMemory*, ncclCftLeId) { return ncclSuccess; }
std::function<ncclResult_t(struct ncclComm*, struct ncclDevrMemory*, ncclCftLeId)> g_devrSymBindTeamLe =
    DefaultSymBindTeamLe;
ncclResult_t symBindTeamLe(struct ncclComm* comm, struct ncclDevrMemory* mem, ncclCftLeId le) {
  return g_devrSymBindTeamLe(comm, mem, le);
}
ASSERT_HOOK_MATCHES_PROD(g_devrSymBindTeamLe, symBindTeamLe);
ncclResult_t symUnbindTeamLe(struct ncclComm*, struct ncclDevrMemory*, ncclCftLeId) { return ncclSuccess; }
static ncclResult_t DefaultSymTeamObtainLe(struct ncclComm*, struct ncclDevrTeam*, struct ncclDevrState*, bool*,
                                           bool) {
  return ncclSuccess;
}
DevrSymTeamObtainLeFn g_devrSymTeamObtainUcLe = DefaultSymTeamObtainLe;
DevrSymTeamObtainLeFn g_devrSymTeamObtainMcLe = DefaultSymTeamObtainLe;
ncclResult_t symTeamObtainUcLe(struct ncclComm* comm, struct ncclDevrTeam* t, struct ncclDevrState* devr,
                               bool* needBarrier, bool counted) {
  return g_devrSymTeamObtainUcLe(comm, t, devr, needBarrier, counted);
}
ncclResult_t symTeamObtainMcLe(struct ncclComm* comm, struct ncclDevrTeam* t, struct ncclDevrState* devr,
                               bool* needBarrier, bool counted) {
  return g_devrSymTeamObtainMcLe(comm, t, devr, needBarrier, counted);
}
ASSERT_HOOK_MATCHES_PROD(g_devrSymTeamObtainUcLe, symTeamObtainUcLe);
ASSERT_HOOK_MATCHES_PROD(g_devrSymTeamObtainMcLe, symTeamObtainMcLe);

// ---------------------------------------------------------------------------
// Barrier requirement builders (host variants).
// ---------------------------------------------------------------------------
// ncclDevrCommCreateInternal assigns .next after each builder returns. The
// fields it then reads off these stack objects are bufferAlign, bufferSize,
// and the outBufferHandle / outGinSignalStart / outGinCounterStart pointers.
// Zero them so that walk does not store through an uninitialized pointer.
static void ZeroDevResourceReq(ncclDevResourceRequirements_t* req) {
  if (req != nullptr) *req = ncclDevResourceRequirements{};
}
extern "C" ncclResult_t ncclLsaBarrierCreateRequirement(ncclTeam_t, int, ncclLsaBarrierHandle_t*,
                                                        ncclDevResourceRequirements_t* req) {
  ZeroDevResourceReq(req);
  return ncclSuccess;
}
extern "C" ncclResult_t ncclGinBarrierCreateRequirement(ncclComm_t, ncclTeam_t, int, ncclGinBarrierHandle_t*,
                                                        ncclDevResourceRequirements_t* req) {
  ZeroDevResourceReq(req);
  return ncclSuccess;
}
extern "C" ncclResult_t ncclCftBarrierCreateRequirement(ncclTeam_t, int, ncclCftBarrierHandle_t*,
                                                        ncclDevResourceRequirements_t* req) {
  ZeroDevResourceReq(req);
  return ncclSuccess;
}

// ncclRmaProxyEnabled is not faked here: the binaries that reach it link the real
// predicate (rma.cc), so a fake would be a duplicate. Tests drive its terms instead of
// its answer.

#undef ASSERT_HOOK_MATCHES_PROD

// ---------------------------------------------------------------------------
// Params are not cached here (see fakes/dev_runtime_micro_fakes.h), so the default just
// hands back the value the NCCL_PARAM declaration was written with.

void ResetDevRuntimeMicroFakes() {
  // The HIP surface now lives in fakes/hip_fakes.cc, shared with the other
  // micro suites. Reset it to the fail-loud defaults, then install the working
  // host-memory VMM this suite needs -- dev_runtime.cc's symmetric-memory paths
  // cannot run at all against a reserve that returns hipErrorInvalidValue.
  ResetHipFakes();
  InstallHipVmmEmulator();
  ResetNcclFakes();
  // symMemoryExportSegmentHandle hands the fd on to a real close(), so it must
  // be a genuine descriptor; the shared default reports failure instead.
  g_ncclProxyClientGetFdBlocking = [](struct ncclComm*, int, void*, int* fd) {
    if (fd) *fd = open("/dev/null", O_RDONLY);
    return ncclSuccess;
  };
  g_devrBootstrapIntraNodeBarrier               = DefaultIntraNodeBarrier;
  g_devrBootstrapIntraNodeAllGather             = DefaultIntraNodeAllGather;
  g_devrBootstrapAllGather                      = DefaultAllGather;
  g_devrBootstrapSend                           = DefaultBootstrapSend;
  g_devrBootstrapRecv                           = DefaultBootstrapRecv;
  g_devrGinConnectOnce                          = DefaultGinConnectOnce;
  g_devrGinDevCommSetup                         = DefaultGinDevCommSetup;
  g_devrGinDevCommFree                          = DefaultGinDevCommFree;
  ResetMgmtTaskEnqFakes();
  g_devrGinRegister                             = DefaultGinRegister;
  g_devrGinRegisterMultiSeg                     = DefaultGinRegisterMultiSeg;
  g_devrGinDeregister                           = DefaultGinDeregister;
  g_devrRmaProxyConnectOnce                     = DefaultRmaProxyConnectOnce;
  g_devrRmaProxyRegister                        = DefaultRmaProxyRegister;
  g_devrRmaProxyRegisterMultiSeg                = DefaultRmaProxyRegisterMultiSeg;
  g_devrSpaceAlloc                              = DefaultSpaceAlloc;
  g_devrSpaceFree                               = DefaultSpaceFree;
  g_devrPopulateSegmentSizes                = DefaultPopulateSegmentSizes;
  g_devrShadowPoolAlloc                         = DefaultShadowPoolAlloc;
  g_devrShadowPoolFree                          = DefaultShadowPoolFree;
  g_devrShadowPoolToHost                        = DefaultShadowPoolToHost;
  g_devrIntruAddressMapFind                     = DefaultIntruAddressMapFind;
  g_devrBootstrapBarrier                        = DefaultBootstrapBarrier;
  g_devrIntruAddressMapInsert                   = DefaultIntruAddressMapInsert;
  g_devrNcclCommWindowDeregister                = DefaultCommWindowDeregister;
  ResetNcclDeviceCoreFakes();
  g_devrComputeCftSizes                         = DefaultComputeCftSizes;
  g_devrSymBindTeamLe                           = DefaultSymBindTeamLe;
  g_devrSymTeamObtainUcLe                       = DefaultSymTeamObtainLe;
  g_devrSymTeamObtainMcLe                       = DefaultSymTeamObtainLe;
  g_devrNcclCommRegister                        = DefaultCommRegister;
  g_devrNcclCommDeregister                      = DefaultCommDeregister;
  g_devrRmaProxyDeregister                      = DefaultRmaProxyDeregister;
  g_devrAllocAndPopulateSegmentWindows      = DefaultDevrAllocAndPopulateSegmentWindows;
  g_devrVerifySegmentLayouts                = DefaultVerifySegmentLayouts;
  g_devrBuildGinSegmentInfos                = DefaultBuildGinSegmentInfos;
  g_devrCheckRegistrationSupport            = DefaultCheckRegistrationSupport;

  // Not a hook either, but 12 tests assign it directly to steer the
  // POSIX-FD-vs-shareable-handle split in symMemory{Export,ImportAndMap}
  // SegmentHandle, and nothing put it back. Restore the value declared at the
  // top of this file.

  // The liveness set is state, not a hook, but it is just as capable of
  // outliving a test: anything that installs a non-freeing g_devrShadowPoolFree
  // leaves its entries behind, and DefaultShadowPoolToHost keeps honouring
  // them for the rest of the process. Clearing it keeps the header's "a test
  // cannot leak behaviour into the next one" true rather than nearly true.
  //
  // Frees, not just clears: this set is the single owner of every buffer
  // DefaultShadowPoolAlloc handed out and DefaultShadowPoolFree did not take
  // back. Fixtures must not free these themselves -- doing both is a double
  // free, and doing neither is what LeakSanitizer reports at exit.
  for (void* p : ShadowPoolLive()) free(p);
  ShadowPoolLive().clear();
}
