/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * No-op host stubs for the rccl-UnitTestsDevRuntime micro-test binary.
 *
 * dev_runtime.cc is #included whole into gin_teardown_test.cpp, which leaves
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
#include "ipcsocket.h"
#include "cudawrap.h"
#include "alloc.h"
#include "p2p.h"
#include "dev_runtime_internal.h"
#include "enqueue.h"
#include "enqueue/mgmt_task_enq.h"
#include "gin/gin_host.h"
#ifdef ENABLE_ROCSHMEM_GIN
#include "gin/gin_host_anvil_sdma.h"
#endif
#include "rma/rma.h"
#include "rma/rma_proxy.h"
#include "rma/rma_ce.h"
#include "nccl_device/core_tmp.h"
#include "nccl_device/core.h"
#include "nccl_device/cft_barrier.h"
#include "nccl_device/lsa_barrier.h"
#include "nccl_device/gin_barrier.h"

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

// Count hipMemAddressFree for skip-on vs skip-off finalize tests.
int rcclTestHipMemAddressFreeCount = 0;
int rcclTestHipMemMapCount = 0;
int rcclTestHipMemUnmapCount = 0;

// ---------------------------------------------------------------------------
// Globals the translation unit references.
// ---------------------------------------------------------------------------
uint32_t                     ncclDebugLevelMask = 0;
uint64_t                     ncclDebugMask  = 0;
thread_local int             ncclDebugNoWarn = 0;
// Use POSIX-FD handles so the single-rank success path takes the no-export /
// reuse-local branch in symMemory{Export,ImportAndMap}SegmentHandle (no real
// shareable-handle export/import needed).
hipMemAllocationHandleType   ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;

// This host-only binary always exercises the fake VMM implementation below.
int ncclCuMemEnable() { return 1; }

thread_local int             ncclGroupDepth = 0;
thread_local ncclResult_t    ncclGroupError = ncclSuccess;
thread_local struct ncclComm* ncclGroupCommHead[ncclGroupTaskTypeNum] = {};
thread_local int             ncclGroupBlocking = 0;

// devcomm compat tables (defined in devcomm/devcomm_v*.cc in the real build).
struct ncclDevCommCompat ncclDevCommCompat_v22902 = {};
struct ncclDevCommCompat ncclDevCommCompat_v22907 = {};
struct ncclDevCommCompat ncclDevCommCompat_v23000 = {};
struct ncclDevCommCompat ncclDevCommCompat_v23100 = {};
struct ncclDevCommCompat ncclDevCommCompat_v23204 = {};

// ---------------------------------------------------------------------------
// Debug / error.
// ---------------------------------------------------------------------------
void ncclDebugLog(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}
const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }

// ---------------------------------------------------------------------------
// Bootstrap.
// ---------------------------------------------------------------------------
ncclResult_t bootstrapAllGather(void*, void*, int) { return ncclSuccess; }
ncclResult_t bootstrapBarrier(void*, int, int, int) { return ncclSuccess; }
ncclResult_t bootstrapIntraNodeBarrier(void*, int*, int, int, int) { return ncclSuccess; }
ncclResult_t bootstrapIntraNodeAllGather(void*, int*, int, int, void*, int) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// Arg checks / comm readiness.
// ---------------------------------------------------------------------------
ncclResult_t PtrCheck(const void*, const char*, const char*) { return ncclSuccess; }
ncclResult_t CommCheck(struct ncclComm*, const char*, const char*) { return ncclSuccess; }
ncclResult_t ncclCommEnsureReady(ncclComm_t) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// Public registration API.
// ---------------------------------------------------------------------------
ncclResult_t ncclCommRegister(const ncclComm_t, void*, size_t, void**) { return ncclSuccess; }
ncclResult_t ncclCommDeregister(const ncclComm_t, void*) { return ncclSuccess; }
ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// Group state machine.
// ---------------------------------------------------------------------------
ncclResult_t ncclGroupStartInternal() { return ncclSuccess; }
ncclResult_t ncclGroupEndInternal(ncclSimInfo_t*) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// Param loader / enqueue rearch gate.
// ---------------------------------------------------------------------------
int64_t ncclLoadParam(char const* env, int64_t deftVal, int64_t, int64_t* cache, int8_t* noCache) {
  const char* value = env == nullptr ? nullptr : getenv(env);
  int64_t loaded = value == nullptr ? deftVal : strtoll(value, nullptr, 0);
  if (cache) *cache = loaded;
  if (noCache) *noCache = 0;
  return loaded;
}
int64_t ncclParamEnqueueRearchEnable() { return 0; }

// Emitted by init.cc in the real build; dev_runtime.cc only declares it extern.
// Returns the NCCL_PARAM default so window registration is not opted out.
int64_t ncclParamWinEnable() { return 1; }
// Emitted by rocmwrap.cc; NCCL_PARAM default, so host VMM GIN is not failed closed.
int64_t ncclParamDmaBufEnable() { return 1; }
// Emitted by transport/generic.cc; NCCL_PARAM default, so multi-segment GIN windows register.
int64_t ncclParamMultiSegmentRegister() { return 1; }

// Defined in rocmwrap.cc in the real build; referenced by common/EnvVars.cpp's
// GPU probe. This binary never needs cuMem, so report it unsupported.
int ncclCuMemRuntimeSupported() { return 0; }

// ---------------------------------------------------------------------------
// Proxy / mgmt task enqueue.
// ---------------------------------------------------------------------------
ncclResult_t ncclProxyClientGetFdBlocking(struct ncclComm*, int, void*, int*) { return ncclSuccess; }
// NCCL 2.32: dev_runtime.cc closes imported fds through ncclIpcFdClose (os/linux_ipcsocket.cc).
int ncclIpcFdClose(ncclIpcFd fd) { return close(fd); }
// Defined in rocmwrap.cc in the real build. A plain export stands in for a runtime that mints a fresh fd.
ncclResult_t ncclCuMemExportPosixFdQuiet(ncclIpcFd* fd, hipMemGenericAllocationHandle_t handle) {
  *fd = -1;
  return hipMemExportToShareableHandle(fd, handle, hipMemHandleTypePosixFileDescriptor, 0) == hipSuccess
           ? ncclSuccess
           : ncclUnhandledCudaError;
}
ncclResult_t ncclMgmtTaskEnqueue(struct ncclAsyncJob*, ncclResult_t (*)(struct ncclAsyncJob*), void (*)(void*),
                                 struct ncclComm*) {
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Symmetric kernels / RMA.
// ---------------------------------------------------------------------------
ncclResult_t ncclSymkInitOnce(struct ncclComm*) { return ncclSuccess; }
bool ncclRmaProxyEnabled(struct ncclComm*) { return false; }
int64_t ncclParamRMADisable() { return 0; }
ncclResult_t ncclRmaCeInit(struct ncclComm*) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// Space allocator.
// ---------------------------------------------------------------------------
void         ncclSpaceConstruct(struct ncclSpace*) {}
void         ncclSpaceDestruct(struct ncclSpace*) {}
ncclResult_t ncclSpaceAlloc(struct ncclSpace*, int64_t, int64_t, int, int64_t* outOffset) {
  if (outOffset) *outOffset = 0;
  return ncclSuccess;
}
ncclResult_t ncclSpaceFree(struct ncclSpace*, int64_t, int64_t) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// cuMem allocation tracking / peer import. windowRegisterNonSym's cuMem branch
// reaches these helpers. ncclCuMemEnable() above stays on for the fake VMM path.
// ---------------------------------------------------------------------------
struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};
ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager*, void*, struct ncclMemUntrackInfo*) { return ncclSuccess; }
ncclResult_t ncclMemUntrackPersist(struct ncclMemManager*, void*, size_t) { return ncclSuccess; }
ncclResult_t ncclP2pImportShareableBuffer(struct ncclComm*, int, size_t, ncclIpcDesc*, void** devMemPtr, void*,
                                          ncclMemType_t) {
  if (devMemPtr) *devMemPtr = nullptr;
  return ncclInternalError;
}

// ---------------------------------------------------------------------------
// Shadow pool.
// ---------------------------------------------------------------------------
void         ncclShadowPoolConstruct(struct ncclShadowPool*) {}
ncclResult_t ncclShadowPoolDestruct(struct ncclShadowPool*, hipStream_t) { return ncclSuccess; }
ncclResult_t ncclShadowPoolAlloc(struct ncclShadowPool*, size_t size, void** outDevObj, void** outHostObj, hipStream_t) {
  // One buffer for both views, leaked like allocateSpilled. A null host header
  // is what windowRegisterNonSym memsets; this binary does not link a real pool.
  if (size == 0) {
    if (outDevObj) *outDevObj = nullptr;
    if (outHostObj) *outHostObj = nullptr;
    return ncclSuccess;
  }
  void* p = calloc(1, size);
  if (p == nullptr) return ncclSystemError;
  if (outDevObj) *outDevObj = p;
  if (outHostObj) *outHostObj = p;
  return ncclSuccess;
}
ncclResult_t ncclShadowPoolFree(struct ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; }
ncclResult_t ncclShadowPoolToHost(struct ncclShadowPool*, void*, void** outHostObj) {
  if (outHostObj) *outHostObj = nullptr;
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Intrusive address map.
// ---------------------------------------------------------------------------
ncclResult_t ncclIntruAddressMapInsert_untyped(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t, void*) {
  return ncclSuccess;
}
ncclResult_t ncclIntruAddressMapFind_untyped(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t, void** out) {
  if (out) *out = nullptr;
  return ncclSuccess;
}
ncclResult_t ncclIntruAddressMapRemove_untyped(struct ncclIntruAddressMap_untyped*, int, int, int, uintptr_t) {
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Memory stack spill (must return real memory to avoid a crash if ever hit).
// ---------------------------------------------------------------------------
void* ncclMemoryStack::allocateSpilled(struct ncclMemoryStack*, size_t size, size_t align) {
  void* p = nullptr;
  if (align < sizeof(void*)) align = sizeof(void*);
  if (posix_memalign(&p, align, size) != 0) return nullptr;
  return p;  // intentionally leaked; process is short-lived
}

// ---------------------------------------------------------------------------
// GIN host.
// ---------------------------------------------------------------------------
static int devRuntimeTestGinRegisterFail = 0;
static struct ncclDevrMemory* ginRegisterMemHeadAtCall = nullptr;

extern "C" void DevRuntimeTests_SetGinRegisterFail(int fail) {
  devRuntimeTestGinRegisterFail = fail;
  ginRegisterMemHeadAtCall = nullptr;
}
extern "C" struct ncclDevrMemory* DevRuntimeTests_GinRegisterMemHeadAtCall() { return ginRegisterMemHeadAtCall; }
ncclResult_t ncclGetGinType(struct ncclComm*, ncclGinType_t* ginType) {
  if (ginType) *ginType = NCCL_GIN_TYPE_NONE;
  return ncclSuccess;
}
ncclResult_t ncclGetRailedGinType(struct ncclComm*, ncclGinType_t* ginType) {
  if (ginType) *ginType = NCCL_GIN_TYPE_NONE;
  return ncclSuccess;
}
ncclResult_t ncclGinConnectOnce(struct ncclComm*) { return ncclSuccess; }
ncclResult_t ncclGinDevCommSetup(struct ncclComm*, struct ncclDevCommRequirements const*,
                                 struct ncclDevResourceRequirements*, struct ncclGinBarrierReq const*, int,
                                 struct ncclDevComm*, uint32_t, struct ncclDevCommCompat const*) {
  return ncclSuccess;
}
ncclResult_t ncclGinDevCommFree(struct ncclComm*, struct ncclDevComm const*) { return ncclSuccess; }
void ncclGinDevCommClearFields(struct ncclDevComm*) {}
ncclResult_t ncclGinRegister(struct ncclComm* comm, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS],
                             ncclGinWindow_t[NCCL_GIN_MAX_CONNECTIONS],
                             uint32_t[NCCL_GIN_MAX_ACTIVE_BACKENDS], int, bool, int) {
  ginRegisterMemHeadAtCall = comm ? comm->devrState.memHead : nullptr;
  if (devRuntimeTestGinRegisterFail) return ncclInternalError;
  return ncclSuccess;
}
ncclResult_t rcclGinRegisterMultiSeg(struct ncclComm* comm, void* address, size_t size,
                                     void* hostWins[NCCL_GIN_MAX_CONNECTIONS],
                                     ncclGinWindow_t devWins[NCCL_GIN_MAX_CONNECTIONS],
                                     uint32_t gens[NCCL_GIN_MAX_ACTIVE_BACKENDS], int winFlags, int memType) {
  return ncclGinRegister(comm, address, size, hostWins, devWins, gens, winFlags, true, memType);
}
ncclResult_t ncclGinDeregister(struct ncclComm*, void*[NCCL_GIN_MAX_CONNECTIONS],
                               uint32_t const[NCCL_GIN_MAX_ACTIVE_BACKENDS]) {
  return ncclSuccess;
}
#ifdef ENABLE_ROCSHMEM_GIN
ncclResult_t ncclGinAnvilBindResourceWindowSignals(struct ncclComm*, void*, size_t, int, int) {
  return ncclSuccess;
}
#endif

// ---------------------------------------------------------------------------
// RMA proxy.
// ---------------------------------------------------------------------------
ncclResult_t ncclRmaProxyConnectOnce(struct ncclComm*) { return ncclSuccess; }
ncclResult_t ncclRmaProxyRegister(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS]) {
  return ncclSuccess;
}
ncclResult_t rcclRmaProxyRegisterMultiSeg(struct ncclComm*, void*, size_t, void*[NCCL_GIN_MAX_CONNECTIONS]) {
  return ncclSuccess;
}
ncclResult_t ncclRmaProxyDeregister(struct ncclComm*, void*[NCCL_GIN_MAX_CONNECTIONS]) { return ncclSuccess; }

// ---------------------------------------------------------------------------
// CFT / LE helpers pulled in via #include of hipified dev_runtime.cc.
// ---------------------------------------------------------------------------
// Real computeCftSizes on ROCm (gpuCftSupport == 0, no logical endpoints) with
// NCCL_CFT_{UC,MC}_TEAM_SIZE unset: both sizes are 1.
ncclResult_t computeCftSizes(struct ncclComm* /*comm*/, int* cftSize, int* cftMcSize) {
  *cftSize = *cftMcSize = 1;
  return ncclSuccess;
}
ncclResult_t symBindTeamLe(struct ncclComm*, struct ncclDevrMemory*, ncclCftLeId) { return ncclSuccess; }
ncclResult_t symUnbindTeamLe(struct ncclComm*, struct ncclDevrMemory*, ncclCftLeId) { return ncclSuccess; }
ncclResult_t symTeamObtainUcLe(struct ncclComm*, struct ncclDevrTeam*, struct ncclDevrState*, bool* needBarrier,
                               bool /*counted*/) {
  if (needBarrier) *needBarrier = false;
  return ncclSuccess;
}
ncclResult_t symTeamObtainMcLe(struct ncclComm*, struct ncclDevrTeam*, struct ncclDevrState*, bool* needBarrier,
                               bool /*counted*/) {
  if (needBarrier) *needBarrier = false;
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Team accessors (host variants).
// ---------------------------------------------------------------------------
extern "C" ncclTeam_t ncclTeamWorld(ncclComm_t) { return ncclTeam_t{}; }
extern "C" ncclTeam_t ncclTeamLsa(ncclComm_t) { return ncclTeam_t{}; }
extern "C" ncclTeam_t ncclTeamRail(ncclComm_t) { return ncclTeam_t{}; }
extern "C" ncclTeam_t ncclTeamCft(ncclComm_t, ncclCftTeamMode_t) { return ncclTeam_t{}; }
extern "C" ncclTeam_t ncclTeamCftMultimem(ncclComm_t) { return ncclTeam_t{}; }

// ---------------------------------------------------------------------------
// Barrier requirement builders (host variants).
// ---------------------------------------------------------------------------
extern "C" ncclResult_t ncclLsaBarrierCreateRequirement(ncclTeam_t, int, ncclLsaBarrierHandle_t*,
                                                        ncclDevResourceRequirements_t*) {
  return ncclSuccess;
}
extern "C" ncclResult_t ncclGinBarrierCreateRequirement(ncclComm_t, ncclTeam_t, int, ncclGinBarrierHandle_t*,
                                                        ncclDevResourceRequirements_t*) {
  return ncclSuccess;
}
extern "C" ncclResult_t ncclCftBarrierCreateRequirement(ncclTeam_t, int, ncclCftBarrierHandle_t*,
                                                        ncclDevResourceRequirements_t*) {
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Fake HIP VMM driver API, backed by ordinary host memory.
//
// dev_runtime.cc drives the CUDA/HIP driver VMM API (hipMemAddressReserve /
// hipMemMap / ...) which needs a real GPU. Here we replace just those calls
// with host-memory equivalents so symMemoryObtain runs to completion on a plain
// CPU. HIDDEN visibility is essential: it satisfies dev_runtime's references
// without exporting these names, so libamdhip64's own internal calls still bind
// to the real driver (no process-wide interposition).
// ---------------------------------------------------------------------------
#define HIP_FAKE /* default visibility: this binary does not link librccl */

// A reserved VA range: mirror the real cuMemAddressReserve semantics with an
// uncommitted anonymous mapping (MAP_NORESERVE). This makes multi-GB flat-VA
// reservations cheap and never dereferenced (all cuMemMap/SetAccess are no-ops),
// so no physical memory is committed.
HIP_FAKE hipError_t hipMemAddressReserve(void** ptr, size_t size, size_t, void*, unsigned long long) {
  // The real driver rejects a zero-size reservation; a zero here would be a bug
  // in the code under test, so surface it rather than silently substituting one.
  assert(size != 0);
  void* p = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return hipErrorOutOfMemory;
  *ptr = p;
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemAddressFree(void* devPtr, size_t size) {
  assert(size != 0);
  rcclTestHipMemAddressFreeCount++;
  munmap(devPtr, size);
  return hipSuccess;
}

HIP_FAKE hipError_t hipGetDevice(int* device) {
  if (device) *device = 0;
  return hipSuccess;
}

HIP_FAKE hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_t* prop, int) {
  if (prop == nullptr) return hipErrorInvalidValue;
  *prop = hipDeviceProp_t{};
  const char* arch = std::getenv("RCCL_TEST_GCN_ARCH");
  if (arch == nullptr || arch[0] == '\0') arch = "gfx900";
  std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s", arch);
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle, size_t, const hipMemAllocationProp*,
                                 unsigned long long) {
  if (handle) *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemGetAllocationGranularity(size_t* granularity, const hipMemAllocationProp*,
                                                   hipMemAllocationGranularity_flags) {
  if (granularity) *granularity = 4096;
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemGetAllocationPropertiesFromHandle(hipMemAllocationProp* prop,
                                                           hipMemGenericAllocationHandle_t) {
  if (prop) {
    *prop = hipMemAllocationProp{};
    prop->location.type = hipMemLocationTypeDevice;
    const char* loc = std::getenv("RCCL_TEST_VMM_LOCATION");
    if (loc != nullptr && std::strcmp(loc, "host") == 0) {
#if !defined(__HIP_PLATFORM_AMD__) || NCCL_CUMEM_HOST_GATE
      prop->location.type = hipMemLocationTypeHost;
#else
      prop->location.type = static_cast<hipMemLocationType>(2);
#endif
    }
  }
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemExportToShareableHandle(void*, hipMemGenericAllocationHandle_t,
                                                  hipMemAllocationHandleType, unsigned long long) {
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemImportFromShareableHandle(hipMemGenericAllocationHandle_t* handle, void*,
                                                    hipMemAllocationHandleType) {
  if (handle) *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemMap(void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
  rcclTestHipMemMapCount++;
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemSetAccess(void*, size_t, const hipMemAccessDesc*, size_t) { return hipSuccess; }
HIP_FAKE hipError_t hipMemUnmap(void*, size_t) {
  rcclTestHipMemUnmapCount++;
  return hipSuccess;
}
HIP_FAKE hipError_t hipMemRelease(hipMemGenericAllocationHandle_t) { return hipSuccess; }
HIP_FAKE hipError_t hipMemRetainAllocationHandle(hipMemGenericAllocationHandle_t* handle, void*) {
  if (handle) *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  return hipSuccess;
}
HIP_FAKE hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute, hipDeviceptr_t) {
  if (data == nullptr) return hipErrorInvalidValue;
  if (attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
    hipMemoryType memType = hipMemoryTypeDevice;
    const char* loc = std::getenv("RCCL_TEST_VMM_LOCATION");
    if (loc != nullptr && std::strcmp(loc, "host") == 0) memType = hipMemoryTypeHost;
    *static_cast<hipMemoryType*>(data) = memType;
    return hipSuccess;
  }
  if (attribute == HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE) {
    *static_cast<int*>(data) = 1;
    return hipSuccess;
  }
  return hipErrorInvalidValue;
}
HIP_FAKE hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
  if (pbase) *pbase = dptr;
  if (psize) {
    const char* sz = std::getenv("RCCL_TEST_VMM_SEGMENT_SIZE");
    // Host tests map one 4096-byte segment per LSA rank unless a test overrides
    // the reported VMM range size explicitly.
    *psize = (sz != nullptr && sz[0] != '\0') ? static_cast<size_t>(std::strtoull(sz, nullptr, 0)) : 4096;
  }
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// Fake HIP runtime stream API. ncclDevrFinalize creates/synchronizes/destroys
// throwaway streams for its teardown bookkeeping; none carry real work on the
// host, so a non-null opaque handle and success returns are sufficient.
// ---------------------------------------------------------------------------
HIP_FAKE hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, hipMemcpyKind, hipStream_t) {
  // The shadow stub uses one buffer for host and device, so this is a no-op
  // copy. The real entry faults on the fake stream this binary creates.
  if (dst != nullptr && src != nullptr && dst != src && size > 0) std::memcpy(dst, src, size);
  return hipSuccess;
}
HIP_FAKE hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
  if (stream) *stream = reinterpret_cast<hipStream_t>(0x1);
  return hipSuccess;
}
HIP_FAKE hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
HIP_FAKE hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
HIP_FAKE hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* mode) {
  if (mode) *mode = hipStreamCaptureModeRelaxed;
  return hipSuccess;
}
