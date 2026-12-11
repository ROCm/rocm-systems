/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Controllable HIP seams for the micro-test fakes layer.
//
// The micro-test binary does not link the real HIP runtime (see
// hip_fakes.cc for why). These std::function hooks are the handful of HIP
// calls the unit-under-test drives on its happy path; the macro shims in
// p2p-test.cc route the p2p.cc call sites through them. Tests install
// per-test behaviour by overwriting a hook (see the ScopedHook helper in
// p2p-test.cc) and ResetHipFakes() restores the defaults.
//
// Defaults return hipErrorInvalidValue so any call site a test doesn't
// explicitly opt into surfaces the unexpected call as
// ncclUnhandledCudaError via CUCHECKGOTO.

#ifndef RCCL_TEST_HOST_HIP_FAKES_H_
#define RCCL_TEST_HOST_HIP_FAKES_H_

#include <cstddef>
#include <cstdint>
#include <vector>
#include <functional>

#include <hip/hip_runtime_api.h>
#include <hip/hip_runtime.h>

#include "nccl.h"

// hipMemGetAddressRange / hipIpcGetMemHandle
extern std::function<hipError_t(hipDeviceptr_t* /*pbase*/, std::size_t* /*psize*/,
                                hipDeviceptr_t /*dptr*/)>
    g_hipMemGetAddressRange;
extern std::function<hipError_t(hipIpcMemHandle_t* /*handle*/, void* /*devPtr*/)>
    g_hipIpcGetMemHandle;

// hipMemRetainAllocationHandle / hipMemExportToShareableHandle /
// hipMemRelease: the three HIP runtime entry points the cuMem*-export arm
// of ipcRegisterBuffer calls.
//
// Defaults return hipErrorInvalidValue so unexpected call sites surface
// via CUCHECKGOTO; tests that want a happy path install a hook that
// returns hipSuccess (and, for Retain, hands back a sentinel handle).
extern std::function<hipError_t(hipMemGenericAllocationHandle_t* /*handle*/,
                                void* /*addr*/)>
    g_hipMemRetainAllocationHandle;
extern std::function<hipError_t(void* /*shareableHandle*/,
                                hipMemGenericAllocationHandle_t /*handle*/,
                                hipMemAllocationHandleType /*handleType*/,
                                unsigned long long /*flags*/)>
    g_hipMemExportToShareableHandle;
extern std::function<hipError_t(hipMemGenericAllocationHandle_t /*handle*/)>
    g_hipMemRelease;

// hipPointerGetAttribute: on HIP_VERSION >= 71260540 the fresh-registration
// arm of ipcRegisterBuffer queries legacy-IPC capability
// (HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE) through this call
// instead of consulting ncclParamLegacyCudaRegister(). The default returns
// hipSuccess and reports the buffer as NOT legacy-capable (writes 0), which
// keeps the cuMem and nothing-works arms reachable.
extern std::function<hipError_t(void* /*data*/,
                                hipPointer_attribute /*attribute*/,
                                hipDeviceptr_t /*ptr*/)>
    g_hipPointerGetAttribute;

// g_hipPointerGetAttribute recipes. The pointer is `type` memory and, where HIP asks, legacy-IPC capable or not;
// other attributes succeed untouched.
inline auto ForceMemoryType(hipMemoryType type, bool legacyIpcCapable = false) {
    return [=](void* data, hipPointer_attribute attribute, hipDeviceptr_t) -> hipError_t {
        if (data && attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) *static_cast<hipMemoryType*>(data) = type;
        if (data && attribute == HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE)
            *static_cast<int*>(data) = legacyIpcCapable ? 1 : 0;
        return hipSuccess;
    };
}
// Legacy-IPC-capable device memory.
inline auto ForceLegacyIpcCapable() { return ForceMemoryType(hipMemoryTypeDevice, /*legacyIpcCapable=*/true); }

// Device model + inventory seams. Defaults succeed with plausible values.
extern std::function<hipError_t(int* /*version*/)> g_hipRuntimeGetVersion;
extern std::function<hipError_t(int* /*version*/)> g_hipDriverGetVersion;
extern std::function<hipError_t(hipDeviceProp_t* /*prop*/, int /*device*/)>
    g_hipGetDeviceProperties;
extern std::function<hipError_t(void** /*ptr*/, std::size_t /*size*/,
                                unsigned /*flags*/)>
    g_hipExtMallocWithFlags;
extern std::function<hipError_t(void** /*ptr*/, std::size_t /*size*/,
                                unsigned /*flags*/)>
    g_hipHostMalloc;
// Defaults to hipErrorInvalidValue with *ptr = nullptr, the fail-loud floor's behaviour.
extern std::function<hipError_t(void** /*ptr*/, std::size_t /*size*/)> g_hipMalloc;
// Same floor as g_hipMalloc.
extern std::function<hipError_t(void** /*ptr*/, std::size_t /*size*/, unsigned /*flags*/)>
    g_hipMallocManaged;
extern std::function<hipError_t(void* /*ptr*/)> g_hipFree;
extern std::function<hipError_t(void* /*ptr*/)> g_hipHostFree;
// Pinning of caller-owned host memory. Register and GetDevicePointer default to hipErrorInvalidValue, the fail-loud
// floor, so an unhooked caller takes its hipHostMalloc fallback. Unregister defaults to hipSuccess.
extern std::function<hipError_t(void* /*hostPtr*/, std::size_t /*size*/, unsigned /*flags*/)> g_hipHostRegister;
extern std::function<hipError_t(void* /*hostPtr*/)> g_hipHostUnregister;
extern std::function<hipError_t(void** /*devPtr*/, void* /*hostPtr*/, unsigned /*flags*/)> g_hipHostGetDevicePointer;
extern int g_deviceCount;
extern int g_currentDevice;
extern std::function<hipError_t(int* /*dev*/)> g_hipGetDevice;
extern std::function<hipError_t(int /*dev*/)> g_hipSetDevice;
// Defaults to device 0 and hipSuccess, as the plain stub did.
extern std::function<hipError_t(hipDevice_t* /*device*/, int /*ordinal*/)> g_hipDeviceGet;
extern std::function<hipError_t(int* /*count*/)> g_hipGetDeviceCount;
// Defaults to hipSuccess: the DDA alltoall TDM path raises its kernels' dynamic LDS limit through this.
extern std::function<hipError_t(const void* /*func*/, hipFuncAttribute /*attr*/, int /*value*/)>
    g_hipFuncSetAttribute;
// Defaults to hipErrorInvalidValue with *canAccessPeer = 0, the fail-loud floor's behaviour.
extern std::function<hipError_t(int* /*canAccessPeer*/, int /*dev1*/, int /*dev2*/)> g_hipDeviceCanAccessPeer;
// Both default to hipErrorInvalidValue, the fail-loud floor.
extern std::function<hipError_t(int /*peerDevice*/, unsigned int /*flags*/)> g_hipDeviceEnablePeerAccess;
extern std::function<hipError_t(int /*peerDevice*/)> g_hipDeviceDisablePeerAccess;

// Deep-path result seams. Default to hipErrorInvalidValue so any call a test
// hasn't opted into surfaces as an unexpected call; set to hipSuccess to enable
// the happy path, or leave one at the error value to exercise a specific
// CUDACHECK early-return. g_hipWarpSize backs
// hipDeviceGetAttribute(hipDeviceAttributeWarpSize).
extern std::function<hipError_t(int* /*pi*/, hipDeviceAttribute_t /*attr*/, int /*dev*/)> g_hipDeviceGetAttribute;
extern std::function<hipError_t(hipLimit_t /*limit*/, size_t /*value*/)> g_hipDeviceSetLimit;
extern hipError_t g_hipDeviceGetAttributeResult;
extern hipError_t g_hipDeviceGetPCIBusIdResult;
// Backs hipDeviceGetPCIBusId. Default returns a fixed bus string gated on
// g_hipDeviceGetPCIBusIdResult; install a hook to make the string encode the
// device index (drives busIdToCudaDev's per-device resolution).
extern std::function<hipError_t(char* /*pciBusId*/, int /*len*/, int /*device*/)>
    g_hipDeviceGetPCIBusId;
// Backs hipDeviceGetByPCIBusId. The default fails, as for a BDF this process cannot see.
extern std::function<hipError_t(int* /*device*/, const char* /*pciBusId*/)> g_hipDeviceGetByPCIBusId;
extern hipError_t g_hipEventCreateResult;
extern hipError_t g_hipMemPoolResult;
extern hipError_t g_hipStreamCreateResult;
extern hipError_t g_hipAsyncOpsResult;
extern int g_hipWarpSize;
// Backs hipDeviceGetAttribute(hipDeviceAttributeDirectManagedMemAccessFromHost); 1 is the MI300A answer.
extern int g_hipDirectManagedMemAccess;
extern int g_hipMemoryPoolsSupported;     // hipDeviceAttributeMemoryPoolsSupported (default 1)
// A call count alone cannot tell one device copy's operands from another's, so record them per call.
extern int g_hipMemcpyAsyncCalls;
struct HipMemcpyAsyncRecord {
    void*         dst;
    const void*   src;
    size_t        bytes;
    hipMemcpyKind kind;
    hipStream_t   stream;
};
extern std::vector<HipMemcpyAsyncRecord> g_hipMemcpyAsyncArgs;

// --- VMM / IPC / stream seams -------------------------------------------
// The driver-level surface dev_runtime.cc builds symmetric memory on, plus the
// stream and copy calls its teardown paths use. These were plain stubs until
// the dev_runtime suite needed to drive their failure arms; every default below
// is the stub's old return verbatim, so nothing that relied on the fail-loud
// floor changed. A suite that wants working memory installs
// InstallHipVmmEmulator() instead of hooking them one by one.
extern std::function<hipError_t(void** /*ptr*/, size_t /*size*/, size_t /*alignment*/,
                                void* /*addr*/, unsigned long long /*flags*/)>
    g_hipMemAddressReserve;
extern std::function<hipError_t(void* /*ptr*/, size_t /*size*/)> g_hipMemAddressFree;
extern std::function<hipError_t(hipMemGenericAllocationHandle_t* /*handle*/, size_t /*size*/,
                                const hipMemAllocationProp* /*prop*/, unsigned long long /*flags*/)>
    g_hipMemCreate;
extern std::function<hipError_t(size_t* /*granularity*/, const hipMemAllocationProp* /*prop*/,
                                hipMemAllocationGranularity_flags /*flags*/)>
    g_hipMemGetAllocationGranularity;
extern std::function<hipError_t(hipMemAllocationProp* /*prop*/, hipMemGenericAllocationHandle_t /*handle*/)>
    g_hipMemGetAllocationPropertiesFromHandle;
extern std::function<hipError_t(hipMemGenericAllocationHandle_t* /*handle*/, void* /*shareable*/,
                                hipMemAllocationHandleType /*type*/)>
    g_hipMemImportFromShareableHandle;
extern std::function<hipError_t(void* /*ptr*/, size_t /*size*/, size_t /*offset*/,
                                hipMemGenericAllocationHandle_t /*handle*/, unsigned long long /*flags*/)>
    g_hipMemMap;
extern std::function<hipError_t(void* /*ptr*/, size_t /*size*/, const hipMemAccessDesc* /*desc*/,
                                size_t /*count*/)>
    g_hipMemSetAccess;
extern std::function<hipError_t(void* /*ptr*/, size_t /*size*/)> g_hipMemUnmap;

extern std::function<hipError_t(void** /*ptr*/, hipIpcMemHandle_t /*handle*/, unsigned /*flags*/)>
    g_hipIpcOpenMemHandle;
extern std::function<hipError_t(void* /*ptr*/)> g_hipIpcCloseMemHandle;

extern std::function<hipError_t(void* /*dst*/, const void* /*src*/, size_t /*bytes*/,
                                hipMemcpyKind /*kind*/)>
    g_hipMemcpy;
// The wrapper records into g_hipMemcpyAsyncCalls / g_hipMemcpyAsyncArgs before
// calling this, so installing a hook does not cost a test that recording.
extern std::function<hipError_t(void* /*dst*/, const void* /*src*/, size_t /*bytes*/,
                                hipMemcpyKind /*kind*/, hipStream_t /*stream*/)>
    g_hipMemcpyAsync;
extern std::function<hipError_t(void* /*dst*/, int /*value*/, size_t /*bytes*/, hipStream_t /*stream*/)>
    g_hipMemsetAsync;
// Synchronous memset. The default really writes (std::memset) and returns
// hipSuccess -- the allocation seams hand out std::malloc'd host memory, so a
// buffer production zeroes is genuinely zero when a test reads it back.
extern std::function<hipError_t(void* /*dst*/, int /*value*/, size_t /*bytes*/)> g_hipMemset;
// The DMA-BUF export, where CMake's hipMemGetHandleForAddressRange probe found it (rocmwrap.h's
// NCCL_CUMEM_DMABUF_EXPORT_PROBE). The default fails with hipErrorInvalidValue.
#if defined(RCCL_CUMEM_DMABUF_EXPORT_SUPPORTED)
extern std::function<hipError_t(void* /*handle*/, hipDeviceptr_t /*ptr*/, size_t /*size*/,
                                hipMemRangeHandleType /*type*/, unsigned long long /*flags*/)>
    g_hipMemGetHandleForAddressRange;
#endif

// Stream-ordered pool calls (allocator.cc's shadow pool). Alloc/free default to hipErrorInvalidValue;
// create follows g_hipMemPoolResult and destroy succeeds, as the plain stubs did.
extern std::function<hipError_t(hipMemPool_t* /*pool*/, const hipMemPoolProps* /*props*/)> g_hipMemPoolCreate;
extern std::function<hipError_t(hipMemPool_t /*pool*/)> g_hipMemPoolDestroy;
extern std::function<hipError_t(void** /*ptr*/, size_t /*size*/, hipMemPool_t /*pool*/, hipStream_t /*stream*/)>
    g_hipMallocFromPoolAsync;
extern std::function<hipError_t(void* /*ptr*/, hipStream_t /*stream*/)> g_hipFreeAsync;
extern std::function<hipError_t(void)> g_hipDeviceSynchronize;

// Default range is [0, 0]; priority-stream creation follows g_hipStreamCreateResult.
extern std::function<hipError_t(int* /*least*/, int* /*greatest*/)> g_hipDeviceGetStreamPriorityRange;
extern std::function<hipError_t(hipStream_t* /*stream*/, unsigned /*flags*/, int /*priority*/)>
    g_hipStreamCreateWithPriority;

// mnnvl.cc's FABRIC probe reads the export error's text through this. Defaults to the stub text and hipSuccess.
extern std::function<hipError_t(hipError_t /*error*/, const char** /*str*/)> g_hipDrvGetErrorString;

// The FABRIC handle type (p2p.h spells it 0x8 where HIP lacks it) and the VMM allocation type alloc.h requests.
#ifdef HIP_FABRIC_API
const hipMemAllocationHandleType kFabricHandle = hipMemHandleTypeFabric;
#else
const hipMemAllocationHandleType kFabricHandle = (hipMemAllocationHandleType)0x8;
#endif
#if defined(HIP_VMM_UNCACHED_MEMORY)
constexpr hipMemAllocationType kVmmType = hipMemAllocationTypeUncached;
#else
constexpr hipMemAllocationType kVmmType = hipMemAllocationTypePinned;
#endif

extern std::function<hipError_t(hipStream_t* /*stream*/, unsigned /*flags*/)> g_hipStreamCreateWithFlags;
extern std::function<hipError_t(hipStream_t /*stream*/)> g_hipStreamSynchronize;
extern std::function<hipError_t(hipStream_t /*stream*/)> g_hipStreamDestroy;
extern std::function<hipError_t(hipStreamCaptureMode* /*mode*/)> g_hipThreadExchangeStreamCaptureMode;
extern std::function<hipError_t(void)> g_hipGetLastError;
// hipExtLaunchKernel (what hipExtLaunchKernelGGL calls). The default aborts: an unhooked launch is a broken test.
extern std::function<hipError_t(const void* /*function*/, dim3 /*grid*/, dim3 /*block*/, void** /*args*/,
                                size_t /*sharedMemBytes*/, hipStream_t /*stream*/, hipEvent_t /*startEvent*/,
                                hipEvent_t /*stopEvent*/, int /*flags*/)>
    g_hipExtLaunchKernel;
// The <<<>>> launch path. Same fail-loud default as g_hipExtLaunchKernel.
extern std::function<hipError_t(const void* /*fn*/, dim3 /*grid*/, dim3 /*block*/, void** /*args*/,
                                size_t /*shmem*/, hipStream_t /*stream*/)>
    g_hipLaunchKernel;
#ifdef HIP_CLUSTER_LAUNCH
// Workgroup-cluster (CGA) occupancy queries and attribute launch. Defaults abort: unhooked is a broken test.
extern std::function<hipError_t(int* /*clusterSize*/, const void* /*f*/, const hipLaunchConfig_t* /*config*/)>
    g_hipOccupancyMaxPotentialClusterSize;
extern std::function<hipError_t(int* /*numClusters*/, const void* /*f*/, const hipLaunchConfig_t* /*config*/)>
    g_hipOccupancyMaxActiveClusters;
extern std::function<hipError_t(const HIP_LAUNCH_CONFIG* /*config*/, hipFunction_t /*f*/, void** /*params*/,
                                void** /*extra*/)>
    g_hipDrvLaunchKernelEx;
extern std::function<hipError_t(hipFuncAttributes* /*attr*/, const void* /*func*/)> g_hipFuncGetAttributes;
extern std::function<hipError_t(hipFunction_t* /*functionPtr*/, const void* /*symbolPtr*/)> g_hipGetFuncBySymbol;
#endif

// Event-record seam. The default delegates to g_hipAsyncOpsResult so the CE
// proxy-progress tests keep the existing behaviour, but exposing it as a hook
// lets a test drive hipEventRecord independently of the shared async-ops seam.
extern std::function<hipError_t(hipEvent_t /*event*/, hipStream_t /*stream*/)> g_hipEventRecord;

// Opt-in record->query fidelity. When true, hipEventQuery reports hipErrorNotReady
// for any event that has not been recorded via hipEventRecord, modelling the
// async publish-ordering the CE proxy relies on (a copy's completion event must
// be recorded before the query is allowed to see the copy as done). Off by
// default so existing tests keep the simple g_hipAsyncOpsResult behaviour.
extern bool g_hipEventQueryRequiresRecord;

// Install a working host-memory stand-in for the VMM surface: mmap-backed
// reserve/free (honouring the requested alignment), succeeding map/unmap/
// create/import, and copies that actually copy.
//
// Opt-in rather than the default because the fail-loud defaults above are what
// make an unstubbed call surface, and four suites depend on that. A unit whose
// code under test must allocate real memory to run at all -- dev_runtime.cc's
// symmetric-memory paths -- calls this from its fixture SetUp.
// ResetHipFakes() puts the fail-loud defaults back.
void InstallHipVmmEmulator();
// Cross-stream ordering seams, defaulting to hipErrorInvalidValue as the stubs
// they replaced did. std::function, not a result global: rma.cc calls each twice
// around its launch pair, so the arms need per-call control.
extern std::function<hipError_t(hipEvent_t /*event*/, hipStream_t /*stream*/)>
    g_hipEventRecord;
extern std::function<hipError_t(hipStream_t /*stream*/, hipEvent_t /*event*/,
                                unsigned int /*flags*/)>
    g_hipStreamWaitEvent;
extern std::function<hipError_t(hipEvent_t /*event*/)> g_hipEventSynchronize;

extern std::function<hipError_t(hipStream_t /*stream*/, unsigned int /*count*/,
                                hipStreamBatchMemOpParams* /*params*/, unsigned int /*flags*/)>
    g_hipStreamBatchMemOp;
extern std::function<hipError_t(hipStream_t /*stream*/, void* /*ptr*/,
                                std::uint64_t /*value*/, unsigned int /*flags*/)>
    g_hipStreamWriteValue64;
extern std::function<hipError_t(hipStream_t /*stream*/, void* /*ptr*/,
                                std::uint64_t /*value*/, unsigned int /*flags*/,
                                std::uint64_t /*mask*/)>
    g_hipStreamWaitValue64;
#ifdef CE_BATCH_ASYNC_SUPPORTED
extern std::function<hipError_t(void** /*dsts*/, void** /*srcs*/, size_t* /*sizes*/, size_t /*count*/,
                                hipMemcpyAttributes* /*attrs*/, size_t* /*attrsIdxs*/, size_t /*numAttrs*/,
                                size_t* /*failIdx*/, hipStream_t /*stream*/)>
    g_hipMemcpyBatchAsync;
#endif

// Restore the HIP controllable seams above to their defaults. Called by
// ResetP2pFakes(); exposed for tests that only touch HIP hooks.
void ResetHipFakes();

#endif  // RCCL_TEST_HOST_HIP_FAKES_H_
