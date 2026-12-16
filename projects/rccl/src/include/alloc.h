/*************************************************************************
 * Copyright (c) 2019-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_ALLOC_H_
#define NCCL_ALLOC_H_

#include "nccl.h"
#include "checks.h"
#include "bitops.h"
#include "utils.h"
#include "p2p.h"
#include "mem_manager.h"
#include <sys/mman.h>
struct ncclComm;
#include "os.h"
#include <memory>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include "rccl_vars.h"
#include <atomic>
#include <mutex>

#if CUDART_VERSION >= 11030
#include <cuda.h>
#include "cudawrap.h"
#endif

// Every AMD build defines this, including host-only. rocmwrap.h then provides
// NCCL_CUMEM_HOST_GATE for the host-alloc gate below.
#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include "rocmwrap.h"
#endif

#if defined(NCCL_OS_LINUX)
#include <unistd.h>
#endif

// Global flag to detect process shutdown. Set by atexit handler before
// HIP runtime static destructors run. This prevents use-after-free crashes
// when RCCL proxy threads try to free GPU memory during process exit.
inline std::atomic<bool>& rcclShutdownFlag() {
  static std::atomic<bool> flag{false};
  return flag;
}

inline void rcclShutdownHandler() {
  rcclShutdownFlag().store(true, std::memory_order_release);
}

inline void rcclRegisterShutdownHandler() {
  static std::once_flag once;
  std::call_once(once, []() { atexit(rcclShutdownHandler); });
}

// RCCL workaround (gfx950 / gfx1250): hipMemUnmap on cuMem VMM *peer* allocations
// can deadlock or double-free in the HSA busy-wait during ncclCommDestroy teardown.
// To avoid that we skip ONLY the peer-aperture teardown in ncclCuMemFreeAddr (the
// cuMemUnmap + cuMemAddressFree of the peer-mapped VA range), leaking just that
// VA aperture (the OS reclaims it at process exit). The owner's physical handle
// (ncclCuMemFree -> cuMemRelease) and ordinary buffers (ncclCudaFree -> cudaFree)
// still free normally, so long-lived processes do not grow memory on every
// ncclCommDestroy. Auto-enabled on gfx950 and gfx1250 (ROCM-30633); override with
// NCCL_CUMEM_SKIP_FREE=0 (force off) or =1 (force on).
//
// Separate site: ncclDevrFinalize may skip owner-local cuMemAddressFree of the
// LSA flat VA reservation (lsaFlatBase). Temporary gfx1250-only workaround
// (ROCM-30633): leftover peer maps can hang or double-free AddressFree, and this
// is the only reclaim site, so a process that creates/destroys device-API comms
// in a loop will not recover that VA until exit. MI355 (gfx950) still
// AddressFrees this reservation with skip-free auto-on. NCCL_CUMEM_SKIP_FREE
// =0/1 still overrides both helpers below.
inline bool rcclSkipCuMemFreeFromArch(const hipDeviceProp_t& prop) {
  return strstr(prop.gcnArchName, "gfx950") != nullptr ||
         strstr(prop.gcnArchName, "gfx1250") != nullptr;
}

inline bool rcclSkipLsaFlatAddressFreeFromArch(const hipDeviceProp_t& prop) {
  return strstr(prop.gcnArchName, "gfx1250") != nullptr;
}

inline bool rcclQueryDeviceProp(hipDeviceProp_t* prop) {
  *prop = hipDeviceProp_t{};
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return false;
  if (hipGetDeviceProperties(prop, dev) != hipSuccess) return false;
  return true;
}

// Shared NCCL_CUMEM_SKIP_FREE parse + memoization; ArchPred is the only difference.
template <bool (*ArchPred)(const hipDeviceProp_t&)>
inline bool rcclSkipCuMemFreeIfArch() {
  static const bool skip = []() {
    const char* e = getenv("NCCL_CUMEM_SKIP_FREE");
    if (e) return atoi(e) != 0;
    hipDeviceProp_t prop;
    if (!rcclQueryDeviceProp(&prop)) return false;
    return ArchPred(prop);
  }();
  return skip;
}

inline bool rcclSkipCuMemFree() {
  return rcclSkipCuMemFreeIfArch<rcclSkipCuMemFreeFromArch>();
}

inline bool rcclSkipLsaFlatAddressFree() {
  return rcclSkipCuMemFreeIfArch<rcclSkipLsaFlatAddressFreeFromArch>();
}

// Whether communication buffers are allocated uncached (extended-scope fine-grained, MTYPE UC for remote agents).
// gfx942/gfx950 map ordinary peer and host memory MTYPE NC, so their kernels need UC mappings to see remote writes.
// gfx1250 does not use MTYPE NC: its L2s are hardware-coherent (MTYPE RW) or bypassed (UC), and the compiler's
// memory model relies on that (no L2 writeback or invalidate at system scope), so the uncached flags add nothing.
// gfx1250-strict matches too: its compiler does write back and invalidate L2 at agent and system scope, and the local
// L2 holds no peer or host lines with or without the uncached flags, so they add nothing there either.
// RCCL_UNCACHED_MEMORY=1 restores uncached allocations on gfx1250; =0 is only safe on gfx1250.
inline bool rcclUncachedMemoryFromArch(const hipDeviceProp_t& prop) {
  return strstr(prop.gcnArchName, "gfx1250") == nullptr;
}

inline bool rcclUseUncachedMemory() {
  static const bool use = []() {
    const char* e = getenv("RCCL_UNCACHED_MEMORY");
    hipDeviceProp_t prop;
    bool use = e ? atoi(e) != 0 : (!rcclQueryDeviceProp(&prop) || rcclUncachedMemoryFromArch(prop));
    INFO(NCCL_INIT | NCCL_ALLOC, "Communication buffers are %s%s", use ? "uncached" : "cacheable (no uncached flags)",
         e ? " (RCCL_UNCACHED_MEMORY)" : "");
    return use;
  }();
  return use;
}

#if defined(HIP_UNCACHED_MEMORY)
inline unsigned int rcclDeviceMallocUncachedFlag() {
  return rcclUseUncachedMemory() ? hipDeviceMallocUncached : hipDeviceMallocFinegrained;
}
#endif

#if defined(HIP_HOST_UNCACHED_MEMORY)
inline unsigned int rcclHostMallocUncachedFlag() {
  return rcclUseUncachedMemory() ? hipHostMallocUncached : 0;
}

inline unsigned int rcclHostRegisterUncachedFlag() {
  return rcclUseUncachedMemory() ? hipExtHostRegisterUncached : 0;
}
#endif

#if defined(HIP_VMM_UNCACHED_MEMORY)
inline hipMemAllocationType rcclVmmAllocationType() {
  return rcclUseUncachedMemory() ? hipMemAllocationTypeUncached : hipMemAllocationTypePinned;
}
#endif
uint64_t clockNano(); // from utils.h with which we have a circular dependency

template <typename T>
constexpr size_t ncclSizeOfT() {
  return sizeof(T);
}
template <>
constexpr size_t ncclSizeOfT<void>() {
  return 1;
}

// C++14-compatible wrapper that captures function pointers through template parameters.
template <typename FunctionPtr, FunctionPtr Function>
struct ncclDeleterWrapper {
  template <typename... Args>
  constexpr auto operator()(Args&&... args) const {
    return Function(std::forward<Args>(args)...);
  }
}; // struct ncclDeleterWrapper

using ncclDeleterFree = ncclDeleterWrapper<decltype(&std::free), std::free>;
template <typename T>
using ncclUniquePtr = std::unique_ptr<T, ncclDeleterFree>;
template <typename T>
using ncclUniqueArrayPtr = std::unique_ptr<T[], ncclDeleterFree>;

// Side streams are cached per (busId, priority) and reference counted by the
// number of active "allocation scopes" (comm init and P2P connect bursts,
// including lazy connect). The stream is created on the first acquire of a
// given (busId, priority) and destroyed - releasing its scarce GPU hardware
// queue - when the last scope for that key exits. This keeps allocations within
// a burst churn-free while ensuring no side stream persists (and holds a HW
// queue) through the steady-state collective phase.
struct ncclSideStreamKey {
  int64_t busId;
  int priority;
  bool operator==(const ncclSideStreamKey& o) const {
    return busId == o.busId && priority == o.priority;
  }
};
struct ncclSideStreamKeyHash {
  size_t operator()(const ncclSideStreamKey& k) const {
    return std::hash<int64_t>()(k.busId) ^ (std::hash<int>()(k.priority) << 1);
  }
};

struct ncclSideStream {
  cudaStream_t stream;
  uint64_t refCount;
};

inline std::unordered_map<ncclSideStreamKey, ncclSideStream, ncclSideStreamKeyHash> sideStream;
inline pthread_mutex_t sideStreamLock = PTHREAD_MUTEX_INITIALIZER;

extern ncclResult_t getBusId(int cudaDev, int64_t* busId);

// Clamp a requested stream priority into the device-supported range.
// greatest is the most-prioritized (numerically smallest) value.
static inline int ncclClampStreamPriority(int priority) {
  int least = 0, greatest = 0;
  cudaError_t err = cudaDeviceGetStreamPriorityRange(&least, &greatest);
  if (err != cudaSuccess) {
    // Fall back to priority 0 rather than leaving an out-of-range value. This
    // path does not go through CUDACHECK/rcclCudaErrorHandler, so log here.
    WARN("cudaDeviceGetStreamPriorityRange failed: '%s'; defaulting side-stream "
         "priority clamp to 0",
         cudaGetErrorString(err));
    return 0;
  }
  if (priority < greatest) priority = greatest;
  if (priority > least) priority = least;
  return priority;
}

// Acquire a scoped, refcounted, priority-keyed side stream for this device.
static inline ncclResult_t ncclSideStreamAcquire(int cudaDev, int priority = 0) {
  ncclResult_t res = ncclSuccess;
  int64_t busId;
  NCCLCHECK(getBusId(cudaDev, &busId));
  priority = ncclClampStreamPriority(priority);
  ncclSideStreamKey key{busId, priority};
  pthread_mutex_lock(&sideStreamLock);
  if (auto it = sideStream.find(key); it != sideStream.end()) {
    it->second.refCount++;
    INFO(NCCL_ALLOC, "Side stream %p dev %d busid %lx prio %d inc count to %ld", it->second.stream, cudaDev, busId,
         priority, it->second.refCount);
  } else {
    cudaStream_t stream;
    // cudaStreamCreateWithPriority can fail for OOM, invalid value, init/driver
    // errors, etc. — not only cudaErrorStreamCaptureInvalidated. CUDACHECKGOTO
    // logs the HIP string via rcclCudaErrorHandler; add operation context here.
    CUDACHECKGOTO(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority), res, fail);
    sideStream.emplace(key, ncclSideStream{stream, 1});
    INFO(NCCL_ALLOC, "Created side stream %p dev %d busid %lx prio %d", stream, cudaDev, busId, priority);
  }
fail:
  if (res != ncclSuccess)
    WARN("ncclSideStreamAcquire: cudaStreamCreateWithPriority failed for "
         "dev %d busid %lx prio %d (see HIP failure above)",
         cudaDev, busId, priority);
  pthread_mutex_unlock(&sideStreamLock);
  return res;
}

// Release a previously-acquired side stream. Destroys it (freeing the HW queue)
// when the last scope for this (busId, priority) exits.
static inline ncclResult_t ncclSideStreamRelease(int cudaDev, int priority = 0) {
  ncclResult_t res = ncclSuccess;
  int64_t busId;
  NCCLCHECK(getBusId(cudaDev, &busId));
  priority = ncclClampStreamPriority(priority);
  ncclSideStreamKey key{busId, priority};
  pthread_mutex_lock(&sideStreamLock);
  if (auto it = sideStream.find(key); it != sideStream.end()) {
    if (--it->second.refCount == 0) {
      // Drop the map entry before destroy so a CUDACHECKGOTO failure cannot
      // leave a refCount==0 zombie that getSideStream would still return.
      // If destroy itself fails, the HW queue may leak until process exit, but
      // that is preferable to handing out a dead/half-released stream later.
      cudaStream_t stream = it->second.stream;
      INFO(NCCL_ALLOC, "Destroyed side stream %p dev %d busid %lx prio %d", stream, cudaDev, busId, priority);
      sideStream.erase(it);
      CUDACHECKGOTO(cudaStreamDestroy(stream), res, fail);
    } else {
      INFO(NCCL_ALLOC, "Side stream %p dev %d busid %lx prio %d dec count to %ld", it->second.stream, cudaDev, busId,
           priority, it->second.refCount);
    }
  } else {
    WARN("Side stream of dev %d busid %lx prio %d was not found for release", cudaDev, busId, priority);
  }
fail:
  if (res != ncclSuccess)
    WARN("ncclSideStreamRelease: cudaStreamDestroy failed for "
         "dev %d busid %lx prio %d (see HIP failure above)",
         cudaDev, busId, priority);
  pthread_mutex_unlock(&sideStreamLock);
  return res;
}

// Return the cached side stream for the current device+priority, or nullptr if
// no scope is currently active (caller then uses a local fallback stream).
static inline ncclResult_t getSideStream(cudaStream_t* stream, int priority = 0) {
  int cudaDev;
  int64_t busId;
  CUDACHECK(cudaGetDevice(&cudaDev));
  NCCLCHECK(getBusId(cudaDev, &busId));
  priority = ncclClampStreamPriority(priority);
  pthread_mutex_lock(&sideStreamLock);
  if (auto it = sideStream.find(ncclSideStreamKey{busId, priority}); it != sideStream.end()) {
    *stream = it->second.stream;
  } else {
    *stream = nullptr;
  }
  pthread_mutex_unlock(&sideStreamLock);
  return ncclSuccess;
}

// RAII helper: hold a side-stream scope for the duration of an allocation-heavy
// phase (e.g. transport pre-connect). All ncclCudaCalloc/ncclCudaMemcpy in the
// phase - including those issued on the proxy thread for the same device while
// the calling thread blocks - reuse the one pooled stream, then the HW queue is
// freed on scope exit. The pool is keyed by (busId, priority), so cross-thread
// reuse for the same device and priority works without merging priorities.
struct ncclSideStreamScope {
  int dev;
  int prio;
  bool active;
  explicit ncclSideStreamScope(int cudaDev, int priority = 0) : dev(cudaDev), prio(priority), active(false) {
    if (ncclSideStreamAcquire(dev, prio) == ncclSuccess) active = true;
  }
  ~ncclSideStreamScope() {
    if (active) ncclSideStreamRelease(dev, prio);
  }
  ncclSideStreamScope(const ncclSideStreamScope&) = delete;
  ncclSideStreamScope& operator=(const ncclSideStreamScope&) = delete;
};

#if CUDART_VERSION >= 12020 || NCCL_CUMEM_HOST_GATE

static inline ncclResult_t ncclCuMemHostAlloc(void** ptr, CUmemGenericAllocationHandle* handlep, size_t size) {
  ncclResult_t result = ncclSuccess;
  size_t granularity = 0;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  CUmemGenericAllocationHandle handle;
  int cudaDev;
#if !defined(__HIP_PLATFORM_AMD__)
  CUdevice currentDev;
  int cpuNumaNodeId = -1;
#else
  int cpuNumaNodeId = 0;
#endif
  CUmemAllocationHandleType type = ncclCuMemHandleType;
  bool handleCreated = false;
  bool addressReserved = false;
  bool mapped = false;

  CUDACHECK(cudaGetDevice(&cudaDev));
#if !defined(__HIP_PLATFORM_AMD__)
  CUCHECK(cuDeviceGet(&currentDev, cudaDev));
  CUCHECK(cuDeviceGetAttribute(&cpuNumaNodeId, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
  if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
#endif
#if defined(__HIP_PLATFORM_AMD__)
  // CLR rejects HostNuma; only Device or Host are accepted.
  prop.location.type = hipMemLocationTypeHost;
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = type; // So it can be exported
  // HIP/CLR requires host id to be 0. cpuNumaNodeId can exceed GPU count and fail.
  prop.location.id = 0;             // ignored on the Host path
#else
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = type; // So it can be exported
  prop.location.id = cpuNumaNodeId;
#endif
  CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Allocate the physical memory on the device */
  CUCHECKGOTO(cuMemCreate(&handle, size, &prop, 0), result, fail);
  handleCreated = true;
  /* Reserve a virtual address range */
  CUCHECKGOTO(cuMemAddressReserve((CUdeviceptr*)ptr, size, granularity, 0, 0), result, fail);
  addressReserved = true;
  /* Map the virtual address range to the physical allocation */
  CUCHECKGOTO(cuMemMap((CUdeviceptr)*ptr, size, 0, handle, 0), result, fail);
  mapped = true;
  /* Now allow RW access to the newly mapped memory for local GPU */
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1), result, fail);

  /* Now allow RW access to the newly mapped memory from the CPU */
#if defined(__HIP_PLATFORM_AMD__)
  // CLR rejects HostNuma here too; mirror the Host fallback used at allocation.
  accessDesc.location.type = hipMemLocationTypeHost;
  accessDesc.location.id = 0;
#else
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  accessDesc.location.id = cpuNumaNodeId;
#endif
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1), result, fail);

  if (handlep) *handlep = handle;
  INFO(NCCL_ALLOC, "CUMEM Host Alloc Size %zi pointer %p handle %p numa %d dev %d granularity %ld", size, *ptr,
       (void*)(uintptr_t)handle, cpuNumaNodeId, cudaDev, granularity);
  return result;
fail:
  WARN("ncclCuMemHostAlloc failed (size %zu, dev %d): cleaning up partial allocation", size, cudaDev);
  if (mapped) (void)cuMemUnmap((CUdeviceptr)*ptr, size);
  if (addressReserved) (void)cuMemAddressFree((CUdeviceptr)*ptr, size);
  if (handleCreated) (void)cuMemRelease(handle);
  *ptr = nullptr;
  return result;
}
#define ncclCuMemHostAlloc(ptr, handlep, size) \
  ncclCuMemHostAllocDebug((ptr), (handlep), (size), __FILE__, __LINE__, __func__)

static inline ncclResult_t ncclCuMemHostFree(void* ptr) {
  if (ptr == NULL) return ncclSuccess;
  ncclResult_t result = ncclSuccess;
  CUmemGenericAllocationHandle handle;
  // ROCM-2696: Proper initialization of base and size is required for cuMemGetAddressRange
  // base is dereferenced in cuMemGetAddressRange without checking for nullptr
  CUdeviceptr base = nullptr;
  size_t size = 0;
  CUCHECK(cuMemRetainAllocationHandle(&handle, ptr));
  CUCHECK(cuMemRelease(handle));
  CUCHECK(cuMemGetAddressRange(&base, &size, (CUdeviceptr)ptr));
  TRACE(NCCL_ALLOC, "CUMEM Host Free Size %zi pointer %p handle %p", size, ptr, (void*)(uintptr_t)handle);
  CUCHECK(cuMemUnmap((CUdeviceptr)ptr, size));
  CUCHECK(cuMemRelease(handle));
  CUCHECK(cuMemAddressFree((CUdeviceptr)ptr, size));
  return result;
}

#else /* CUDART_VERSION >= 12020 || NCCL_CUMEM_HOST_GATE */

static inline ncclResult_t ncclCuMemHostAllocDebug(void** ptr, void* handlep, size_t size, const char* file, int line,
                                                   const char* callerFunc) {
  (void)ptr;
  (void)handlep;
  (void)size;
  (void)file;
  (void)line;
  (void)callerFunc;
  WARN("CUMEM Host is not supported prior to CUDA 12.2");
  return ncclInternalError;
}
#define ncclCuMemHostAlloc(ptr, handlep, size) \
  ncclCuMemHostAllocDebug((ptr), (handlep), (size), __FILE__, __LINE__, __func__)

static inline ncclResult_t ncclCuMemHostFree(void* ptr) {
  WARN("CUMEM Host is not supported prior to CUDA 12.2");
  return ncclInternalError;
}

#endif  /* CUDART_VERSION >= 12020 || NCCL_CUMEM_HOST_GATE */

template <typename T>
ncclResult_t ncclCudaHostCallocDebug(T** ptr, size_t nelem, const char* filefunc, int line) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  *ptr = nullptr;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  if (nelem > 0) {
#if defined(HIP_HOST_UNCACHED_MEMORY)
    CUDACHECKGOTO(hipHostMalloc(ptr, nelem * ncclSizeOfT<T>(), cudaHostAllocMapped | rcclHostMallocUncachedFlag()),
                  result, finish);
#else
    CUDACHECKGOTO(hipHostMalloc(ptr, nelem * ncclSizeOfT<T>(), cudaHostAllocMapped), result, finish);
#endif
    memset(*ptr, 0, nelem * ncclSizeOfT<T>());
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr && nelem > 0) WARN("Failed to CUDA host alloc %ld bytes", nelem * ncclSizeOfT<T>());
  INFO(NCCL_ALLOC, "%s:%d Cuda Host Alloc Size %ld pointer %p", filefunc, line, nelem * ncclSizeOfT<T>(), *ptr);
  return result;
}

static inline ncclResult_t ncclCudaHostFree(void* ptr) {
  if (ptr == NULL) return ncclSuccess;
  // Check if process is shutting down to avoid use-after-free in HIP runtime
  if (rcclShutdownFlag().load(std::memory_order_acquire)) {
    INFO(NCCL_ALLOC, "ncclCudaHostFree: Skipping free (process shutdown) pointer %p", ptr);
    return ncclSuccess;
  }
  CUDACHECK(cudaFreeHost(ptr));
  return ncclSuccess;
}

#define ncclCudaHostCalloc(...) ncclCudaHostCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
ncclResult_t ncclCallocDebug(T** ptr, size_t nelem, const char* file, int line, const char* callerFunc,
                             bool logHostAlloc) {
  if (nelem > 0) {
    T* p = (T*)malloc(nelem * ncclSizeOfT<T>());
    if (p == NULL) {
      WARN("Failed to malloc %ld bytes", nelem * ncclSizeOfT<T>());
      return ncclSystemError;
    }
    // INFO(NCCL_ALLOC, "%s:%d malloc Size %ld pointer %p", filefunc, line, nelem*ncclSizeOfT<T>(), p);
    memset((void*)p, 0, nelem * ncclSizeOfT<T>());
    *ptr = p;
    if (logHostAlloc)
      INFO_LOC_FN(NCCL_ALLOC_HOST, file, line, callerFunc, "Host Calloc Size %ld pointer %p", nelem * ncclSizeOfT<T>(),
                  p);
  } else {
    *ptr = NULL;
  }
  return ncclSuccess;
}

template <typename T>
ncclResult_t ncclCallocDebug(ncclUniquePtr<T>& ptr, size_t nelem, const char* file, int line, const char* callerFunc,
                             bool logHostAlloc) {
  typename ncclUniquePtr<T>::pointer p = nullptr;
  ncclResult_t result = ncclCallocDebug(&p, nelem, file, line, callerFunc, logHostAlloc);
  ptr.reset(p);
  return result;
}

template <typename T>
ncclResult_t ncclCallocDebug(ncclUniqueArrayPtr<T>& ptr, size_t nelem, const char* file, int line,
                             const char* callerFunc, bool logHostAlloc) {
  typename ncclUniqueArrayPtr<T>::pointer p = nullptr;
  ncclResult_t result = ncclCallocDebug(&p, nelem, file, line, callerFunc, logHostAlloc);
  ptr.reset(p);
  return result;
}

#define ncclCalloc(...) ncclCallocDebug(__VA_ARGS__, __FILE__, __LINE__, __func__, true)
/* Quiet calloc/realloc skip NCCL_ALLOC_HOST INFO on very high-churn host paths only. */
#define ncclCallocQuiet(...) ncclCallocDebug(__VA_ARGS__, __FILE__, __LINE__, __func__, false)

template <typename T>
ncclResult_t ncclReallocDebug(T** ptr, size_t oldNelem, size_t nelem, const char* file, int line,
                              const char* callerFunc, bool logHostAlloc) {
  T* oldp = *ptr;
  if (nelem < oldNelem || (oldp == NULL && oldNelem > 0)) return ncclInternalError;
  if (nelem == oldNelem) return ncclSuccess;

  T* p = (T*)malloc(nelem * ncclSizeOfT<T>());
  if (p == NULL) {
    WARN("Failed to malloc %ld bytes", nelem * ncclSizeOfT<T>());
    return ncclSystemError;
  }
  if (oldp && oldNelem) memcpy(p, oldp, oldNelem * ncclSizeOfT<T>());
  free(oldp);
  memset(p + oldNelem, 0, (nelem - oldNelem) * ncclSizeOfT<T>());
  *ptr = (T*)p;
  INFO(NCCL_ALLOC, "Mem Realloc old size %ld, new size %ld pointer %p", oldNelem * ncclSizeOfT<T>(),
       nelem * ncclSizeOfT<T>(), *ptr);
  return ncclSuccess;
}
#define ncclRealloc(ptr, oldNelem, nelem) \
  ncclReallocDebug((ptr), (oldNelem), (nelem), __FILE__, __LINE__, __func__, true)
#define ncclReallocQuiet(ptr, oldNelem, nelem) \
  ncclReallocDebug((ptr), (oldNelem), (nelem), __FILE__, __LINE__, __func__, false)

struct __attribute__((aligned(64))) allocationTracker {
  union {
    struct {
      uint64_t totalAlloc;
      uint64_t totalAllocSize;
    };
    char align[64];
  };
};
static_assert(sizeof(struct allocationTracker) == 64, "allocationTracker must be size of 64 bytes");
#define MAX_ALLOC_TRACK_NGPU 128
extern struct allocationTracker allocTracker[];

// Per-device GPU memory RCCL has allocated or mapped. ncclCuMemAlloc / ncclCuMemFree,
// ncclCuMemAllocAddr / ncclCuMemFreeAddr and the ncclCuda* helpers already update it;
// direct cuMemCreate, cuMemMap and hipExtMalloc sites must pair these two calls.
static inline void ncclAllocTrack(int dev, size_t bytes, const char* tag) {
  if ((unsigned)dev >= MAX_ALLOC_TRACK_NGPU) return;
  __atomic_fetch_add(&allocTracker[dev].totalAlloc, 1, __ATOMIC_RELAXED);
  __atomic_fetch_add(&allocTracker[dev].totalAllocSize, (uint64_t)bytes, __ATOMIC_RELAXED);
  INFO(NCCL_ALLOC, "%s: Memory used = %ld on device = %d", tag, allocTracker[dev].totalAllocSize, dev);
}

static inline void ncclAllocUntrack(int dev, size_t bytes, const char* tag) {
  if ((unsigned)dev >= MAX_ALLOC_TRACK_NGPU) return;
  __atomic_fetch_add(&allocTracker[dev].totalAlloc, (uint64_t)-1, __ATOMIC_RELAXED);
  __atomic_fetch_add(&allocTracker[dev].totalAllocSize, (uint64_t)(-(int64_t)bytes), __ATOMIC_RELAXED);
  INFO(NCCL_ALLOC, "%s: Memory used = %ld on device = %d", tag, allocTracker[dev].totalAllocSize, dev);
}

#if ROCM_VERSION >= 70000

#include "rocmwrap.h"

// [RCCL] Helper introduced upstream in NCCL 2.29.7 -- maps a virtual address
// range to a physical allocation and grants RW access on the given device.
// Used by mem_manager.cc and the per-allocator helpers below.
static inline ncclResult_t ncclCuMemMapAndSetAccess(void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                                                    int cudaDev) {
  ncclResult_t result = ncclSuccess;
  CUCHECK(cuMemMap((CUdeviceptr)ptr, size, 0, handle, 0));
  CUmemAccessDesc accessDesc = {};
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECK(cuMemSetAccess((CUdeviceptr)ptr, size, &accessDesc, 1));
  return result;
}

// ncclCuMemAllocAddr takes memory handle and size and returns the mapped address pointer
static inline ncclResult_t ncclCuMemAllocAddr(void** ptr, CUmemGenericAllocationHandle* handleIn, size_t size) {
  ncclResult_t result = ncclSuccess;
  size_t granularity = 0;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  int cudaDev;
  bool addressReserved = false;
  bool mapped = false;
  CUDACHECK(cudaGetDevice(&cudaDev));
  CUCHECK(cuMemGetAllocationPropertiesFromHandle(&prop, *handleIn));
  CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Reserve a virtual address range */
  CUCHECKGOTO(cuMemAddressReserve((CUdeviceptr*)ptr, size, granularity, 0, 0), result, fail);
  addressReserved = true;
  /* Map the virtual address range to the physical allocation */
  CUCHECKGOTO(cuMemMap((CUdeviceptr)*ptr, size, 0, *handleIn, 0), result, fail);
  mapped = true;
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1), result, fail);
  TRACE(NCCL_ALLOC, "CuMem Map Size %zu pointer %p handle %p", size, *ptr, (void*)(uintptr_t)*handleIn);
  ncclAllocTrack(cudaDev, size, "ncclCuMemAllocAddr");
  return result;
fail:
  WARN("ncclCuMemAllocAddr failed (size %zu, dev %d): cleaning up partial allocation", size, cudaDev);
  if (mapped) (void)cuMemUnmap((CUdeviceptr)*ptr, size);
  if (addressReserved) (void)cuMemAddressFree((CUdeviceptr)*ptr, size);
  *ptr = nullptr;
  return result;
}

static inline ncclResult_t ncclCuMemFreeAddr(void* ptr, struct ncclMemManager* manager, int numSegments = 1) {
  if (ptr == NULL) return ncclSuccess;
  // Check if process is shutting down to avoid use-after-free in HIP runtime.
  // gfx950/gfx1250 (rcclSkipCuMemFree): hipMemUnmap on cuMem VMM *peer* apertures can
  // deadlock in the HSA busy-wait during ncclCommDestroy. GIN-SDMA device tests
  // allocate symmetric windows and hit this on teardown; skipping only the peer
  // VA unmap here lets the run finish (OS reclaims at exit). Owner handle release
  // (ncclCuMemFree) and ordinary buffers are unaffected — see rcclSkipCuMemFree().
  if (rcclShutdownFlag().load(std::memory_order_acquire) || rcclSkipCuMemFree()) {
    INFO(NCCL_ALLOC, "ncclCuMemFreeAddr: Skipping free (%s) pointer %p", rcclSkipCuMemFree() ? "NCCL_CUMEM_SKIP_FREE" : "process shutdown", ptr);
    return ncclSuccess;
  }

  // RCCL: Skip if Suspend already unmapped this VA. The reservation is kept by Suspend and
  // will be released by ncclMemManagerDestroy walking the entry list.
  if (ncclMemEntryAlreadyReleased(manager, ptr)) {
    INFO(NCCL_ALLOC, "ncclCuMemFreeAddr: %p already released by Suspend", ptr);
    return ncclSuccess;
  }

  ncclResult_t result = ncclSuccess;
  size_t totalSize = 0;
  struct ncclMemUntrackInfo info = {};

  // Untrack the dynamic entry (if any) first, so we can tell whether the memory was already released
  // by a suspend.  In that case the cuMem release functions below would fail, so we must skip them.
  if (manager != nullptr) {
    NCCLCHECKGOTO(ncclMemUntrackDynamic(manager, ptr, &info), result, fail);
  }

  if (info.memType != ncclMemPersist && info.dynMemState == ncclDynMemStateReleased) {
    // Suspended dynamic memory: physical backing already released.
    totalSize = info.dynMemSize;
  } else {
    // Unmap for each segment for active dynamic memory and persistent memory.
    for (int segment = 0; segment < numSegments; segment++) {
      size_t segmentSize = 0;
      // ROCM-2696: Proper initialization of base and size is required for cuMemGetAddressRange
      // base is dereferenced in cuMemGetAddressRange without checking for nullptr
      CUdeviceptr base = nullptr;
      // RCCL: cast through char* before pointer arithmetic
      CUCHECKGOTO(cuMemGetAddressRange(&base, &segmentSize, (CUdeviceptr)((char*)ptr + totalSize)), result, fail);
      CUCHECKGOTO(cuMemUnmap((CUdeviceptr)((char*)ptr + totalSize), segmentSize), result, fail);
      totalSize += segmentSize;
    }
    // Untrack persistent memory.
    if (manager != nullptr && info.memType == ncclMemPersist) {
      NCCLCHECKGOTO(ncclMemUntrackPersist(manager, ptr, totalSize), result, fail);
    }
  }

fail:
  CUCHECK(cuMemAddressFree((CUdeviceptr)ptr, totalSize));

  int dev;
  CUDACHECK(hipGetDevice(&dev));
  ncclAllocUntrack(dev, totalSize, "ncclCuMemFreeAddr");
  return result;
}

static inline ncclResult_t ncclCuMemAlloc(void** ptr, CUmemGenericAllocationHandle* handlep,
                                          CUmemAllocationHandleType type, size_t size,
                                          struct ncclMemManager* manager = nullptr,
                                          ncclMemType_t memType = ncclMemPersist) {
  ncclResult_t result = ncclSuccess;
  size_t granularity = 0;
  CUdevice currentDev;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  CUmemGenericAllocationHandle handle;
  int cudaDev;
  int flag = 0;
  bool handleCreated = false;
  bool addressReserved = false;
  bool mapped = false;
  CUDACHECK(cudaGetDevice(&cudaDev));
  CUCHECK(cuDeviceGet(&currentDev, cudaDev));
#if defined(HIP_VMM_UNCACHED_MEMORY)
  prop.type = rcclVmmAllocationType();
#else
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#endif
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.requestedHandleTypes = type;
  prop.location.id = currentDev;
#if defined(__HIP_PLATFORM_AMD__)
  // ROCM-2550: Use cuDeviceGetAttribute to check if RDMA support is available
  // TODO: Remove once ROCM-2550 is fixed and uncomment the commented code below.
  // Always enable gpuDirectRDMACapable: the non-RDMA VMM code path in
  // HIP crashes (SIGSEGV in hipMemMap) after many allocations.
  flag = 1;
  prop.allocFlags.gpuDirectRDMACapable = flag;
  // // Query device to see if RDMA support is available
  // CUCHECK(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, currentDev));
  // if (flag) prop.allocFlags.gpuDirectRDMACapable = 1;
#endif
  CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Allocate the physical memory on the device */
  CUCHECKGOTO(cuMemCreate(&handle, size, &prop, 0), result, fail);
  handleCreated = true;
  /* Reserve a virtual address range */
  CUCHECKGOTO(cuMemAddressReserve((CUdeviceptr*)ptr, size, granularity, 0, 0), result, fail);
  addressReserved = true;
  /* Map the virtual address range to the physical allocation */
  CUCHECKGOTO(cuMemMap((CUdeviceptr)*ptr, size, 0, handle, 0), result, fail);
  mapped = true;
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = currentDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1), result, fail);
  if (handlep) *handlep = handle;
  // ROCM-20370 Workaround: hsa_amd_vmem_map writes internal bookkeeping metadata
  // into the user-visible buffer after the kernel driver's SDMA clear,
  // leaving non-zero residue at specific offsets. Zero it now so that
  // structures like ncclSendMem/ncclRecvMem (head, tail, ptrExchange,
  // redOpArgExchange) start at zero. Use a non-blocking stream with
  // relaxed capture mode so this is safe when called from the proxy
  // thread during graph capture on the main thread.
  {
    cudaStreamCaptureMode capMode = cudaStreamCaptureModeRelaxed;
    CUDACHECKGOTO(cudaThreadExchangeStreamCaptureMode(&capMode), result, fail);
    // Reuse the pooled side stream when an allocation scope is active (comm
    // init / P2P connect burst) so this per-allocation zeroing does not churn a
    // scarce GPU hardware queue via create/destroy on every VMM allocation.
    // Fall back to a private non-blocking stream when no scope is active.
    cudaStream_t sidestream = nullptr, zeroStream = nullptr;
    NCCLCHECKGOTO(getSideStream(&sidestream), result, restoreCapMode);
    zeroStream = sidestream;
    if (sidestream == nullptr) {
      CUDACHECKGOTO(cudaStreamCreateWithFlags(&zeroStream, cudaStreamNonBlocking), result, restoreCapMode);
    }
    CUDACHECKGOTO(cudaMemsetAsync(*ptr, 0, size, zeroStream), result, destroyStream);
    CUDACHECKGOTO(cudaStreamSynchronize(zeroStream), result, destroyStream);
  destroyStream:
    if (sidestream == nullptr) {
      CUDACHECK(cudaStreamDestroy(zeroStream));
    }
  restoreCapMode:
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&capMode));
    if (result != ncclSuccess) goto fail;
  }
  TRACE(NCCL_ALLOC, "CuMem Alloc Size %zu pointer %p handle %p", size, *ptr, (void*)(uintptr_t)handle);

  /* Track allocation in memory manager */
  if (manager != nullptr) {
    NCCLCHECKGOTO(ncclMemTrack(manager, *ptr, size, handle, type, memType), result, fail);
  }

  ncclAllocTrack(cudaDev, size, "ncclCuMemAlloc");
  return result;
fail:
  WARN("ncclCuMemAlloc failed (size %zu, dev %d): cleaning up partial allocation", size, cudaDev);
  if (mapped) (void)cuMemUnmap((CUdeviceptr)*ptr, size);
  if (addressReserved) (void)cuMemAddressFree((CUdeviceptr)*ptr, size);
  if (handleCreated) (void)cuMemRelease(handle);
  *ptr = nullptr;
  return result;
}

static inline ncclResult_t ncclCuMemFree(void* ptr, struct ncclMemManager* manager, int numSegments = 1) {
  if (ptr == NULL) return ncclSuccess;
  // Check if process is shutting down to avoid use-after-free in HIP runtime.
  // NOTE: the gfx950/gfx1250 rcclSkipCuMemFree() workaround is intentionally NOT
  // applied here -- this releases the owner's physical handle (cuMemRelease), which
  // does not hit the peer-unmap deadlock; skipping it would leak physical memory.
  // The skip is confined to the peer aperture unmap in ncclCuMemFreeAddr.
  if (rcclShutdownFlag().load(std::memory_order_acquire)) {
    INFO(NCCL_ALLOC, "ncclCuMemFree: Skipping free (process shutdown) pointer %p", ptr);
    return ncclSuccess;
  }

  // RCCL: skip only tracked entries already torn down by Suspend; persistent
  // and other untracked pointers must still be freed here.
  if (ncclMemEntryAlreadyReleased(manager, ptr)) {
    INFO(NCCL_ALLOC, "ncclCuMemFree: %p already released by Suspend", ptr);
    return ncclSuccess;
  }

  ncclResult_t result = ncclSuccess;
  size_t totalSize = 0;
  struct ncclMemUntrackInfo info = {};

  // Untrack the dynamic entry (if any) first, so we can tell whether the memory was already released
  // by a suspend.  In that case the cuMem release functions below would fail, so we must skip them.
  if (manager != nullptr) {
    NCCLCHECKGOTO(ncclMemUntrackDynamic(manager, ptr, &info), result, fail);
  }

  if (info.memType != ncclMemPersist && info.dynMemState == ncclDynMemStateReleased) {
    // Suspended dynamic memory: physical backing already released.
    totalSize = info.dynMemSize;
  } else {
    // Unmap and release physical memory handles for each segment for active dynamic memory and persistent memory.
    for (int segment = 0; segment < numSegments; segment++) {
      CUmemGenericAllocationHandle handle;
      size_t segmentSize = 0;
      CUCHECKGOTO(cuMemRetainAllocationHandle(&handle, (void*)((char*)ptr + totalSize)), result, fail);
      CUCHECKGOTO(cuMemRelease(handle), result, fail);
      // ROCM-2696: Proper initialization of base and size is required for cuMemGetAddressRange
      // base is dereferenced in cuMemGetAddressRange without checking for nullptr
      CUdeviceptr base = nullptr;
      // RCCL: cast through char* before pointer arithmetic
      CUCHECKGOTO(cuMemGetAddressRange(&base, &segmentSize, (CUdeviceptr)((char*)ptr + totalSize)), result, fail);
      TRACE(NCCL_ALLOC, "CuMem Free Size %zu pointer %p handle %p segment %d numSegments %d", segmentSize, ptr,
            (void*)(uintptr_t)handle, segment, numSegments);
      CUCHECKGOTO(cuMemUnmap((CUdeviceptr)((char*)ptr + totalSize), segmentSize), result, fail);
      CUCHECKGOTO(cuMemRelease(handle), result, fail);
      totalSize += segmentSize;
    }
    // Untrack persistent memory.
    if (manager != nullptr && info.memType == ncclMemPersist) {
      NCCLCHECKGOTO(ncclMemUntrackPersist(manager, ptr, totalSize), result, fail);
    }
  }

fail:
  CUCHECK(cuMemAddressFree((CUdeviceptr)ptr, totalSize));

  int dev;
  CUDACHECK(hipGetDevice(&dev));
  ncclAllocUntrack(dev, totalSize, "ncclCuMemFree");
  return result;
}

// RCCL: whether the cuMem allocation mapped at ptr lives in host memory.
static inline ncclResult_t rcclCuMemIsSysmemSegment(CUdeviceptr ptr, bool* isSysmem) {
  ncclResult_t result = ncclSuccess;
  CUmemGenericAllocationHandle handle;
  CUmemAllocationProp prop;
  *isSysmem = false;
  CUCHECK(cuMemRetainAllocationHandle(&handle, (void*)ptr));
  CUCHECKGOTO(cuMemGetAllocationPropertiesFromHandle(&prop, handle), result, exit);
#if defined(__HIP_PLATFORM_AMD__)
#if NCCL_CUMEM_HOST_GATE
  // HIP rejects HostNuma. Host segments use hipMemLocationTypeHost on native
  // ROCm 7.12 and the 7.0.2.x backport.
  *isSysmem = prop.location.type == hipMemLocationTypeHost;
#endif
#else
  *isSysmem = prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
#endif
exit:
  CUCHECK(cuMemRelease(handle));
  return result;
}

// Get the base and size of all segments that span a given user buffer
static inline ncclResult_t ncclCuMemGetAddressRange(CUdeviceptr userBuff, size_t userBuffSize,
                                                    CUdeviceptr* mappedPtrBase, size_t* totalMappedBufferSize,
                                                    int* numSegments, bool* hasSysmemSegment = nullptr) {
  *totalMappedBufferSize = 0;
  *mappedPtrBase = 0;
  if (numSegments) *numSegments = 0;
  CUdeviceptr userBuffStart = userBuff;
  CUdeviceptr userBuffEnd = (CUdeviceptr)((char*)userBuffStart + userBuffSize);
  CUdeviceptr mappedPtrEnd = userBuffStart;
  CUdeviceptr baseSend;
  size_t baseSendSize;

  if (hasSysmemSegment != nullptr) {
    *hasSysmemSegment = false;
  }

  while ((char*)mappedPtrEnd < (char*)userBuffEnd) {
    CUCHECK(cuMemGetAddressRange(&baseSend, &baseSendSize, mappedPtrEnd));

    if (hasSysmemSegment != nullptr && *hasSysmemSegment == false) {
      NCCLCHECK(rcclCuMemIsSysmemSegment(mappedPtrEnd, hasSysmemSegment));
    }

    if (*totalMappedBufferSize == 0) {
      // Workaround for CPU backed buffers since baseSend can be 0 in some CUDA driver versions
      if (baseSend == 0) {
        *mappedPtrBase = userBuffStart;
      } else {
        *mappedPtrBase = baseSend;
      }
    }
    *totalMappedBufferSize += baseSendSize;
    // Workaround for CPU backed buffers since baseSend can be 0 in some CUDA driver versions
    if (baseSend == 0) {
      mappedPtrEnd = (CUdeviceptr)((char*)mappedPtrEnd + baseSendSize);
    } else {
      mappedPtrEnd = (CUdeviceptr)((char*)baseSend + baseSendSize);
    }

    if (numSegments) *numSegments = *numSegments + 1;
  }
  return ncclSuccess;
}

#else

extern int ncclCuMemEnable();

static inline ncclResult_t ncclCuMemAlloc(void** ptr, void* handlep, int type, size_t size,
                                          struct ncclMemManager* manager, ncclMemType_t memType = ncclMemPersist) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}
static inline ncclResult_t ncclCuMemFree(void* ptr, struct ncclMemManager* manager, int numSegments = 1) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}

static inline ncclResult_t ncclCuMemAllocAddr(void** ptr, CUmemGenericAllocationHandle* handleIn, size_t size) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}

static inline ncclResult_t ncclCuMemFreeAddr(void* ptr, struct ncclMemManager* manager, int numSegments = 1) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}

static inline ncclResult_t ncclCuMemGetAddressRange(CUdeviceptr userBuff, size_t userBuffSize,
                                                    CUdeviceptr* mappedPtrBase, size_t* totalMappedBufferSize,
                                                    int* numSegments, bool* hasSysmemSegment = nullptr) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}

static inline ncclResult_t rcclCuMemIsSysmemSegment(CUdeviceptr ptr, bool* isSysmem) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}

static inline ncclResult_t ncclCuMemMapAndSetAccess(void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                                                    int cudaDev) {
  WARN("CUMEM requires ROCM_VERSION >= 7.0.0");
  return ncclInternalError;
}
#endif

template <typename T>
ncclResult_t ncclCudaMallocDebug(T** ptr, size_t nelem, const char* filefunc, int line, struct ncclMemManager* manager,
                                 ncclMemType_t memType = ncclMemPersist, unsigned int flags = hipDeviceMallocDefault) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  // ncclCuMemAlloc updates allocTracker itself; only the hipExtMalloc path is counted here.
  bool useCuMem = false;
  *ptr = nullptr;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  useCuMem = ncclCuMemEnable();
  if (nelem > 0) {
    if (useCuMem) {
      NCCLCHECKGOTO(ncclCuMemAlloc((void**)ptr, NULL, ncclCuMemHandleType, nelem * ncclSizeOfT<T>(), manager, memType),
                    result, finish);
    } else {
      CUDACHECKGOTO(hipExtMallocWithFlags((void**)ptr, nelem * ncclSizeOfT<T>(), flags), result, finish);
    }
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr && nelem > 0) WARN("Failed to CUDA malloc %ld bytes", nelem * ncclSizeOfT<T>());
  else if (*ptr != nullptr && !useCuMem) {
    int dev;
    CUDACHECK(hipGetDevice(&dev));
    ncclAllocTrack(dev, nelem * ncclSizeOfT<T>(), "ncclCudaMallocDebug");
  }
  INFO(NCCL_ALLOC, "%s:%d Cuda Alloc Size %ld pointer %p flags %d", filefunc, line, nelem * ncclSizeOfT<T>(), *ptr,
       flags);
  return result;
}
#define ncclCudaMalloc(ptr, nelem, ...) ncclCudaMallocDebug(ptr, nelem, __FILE__, __LINE__, ##__VA_ARGS__)

// [RCCL] Optional work queued after the legacy (non-cuMem) zeroing memset, before its synchronize (p2p.cc priming).
typedef ncclResult_t (*ncclCallocPostZeroFn)(const void* ptr, size_t size, cudaStream_t stream);

template <typename T>
ncclResult_t ncclCudaCallocDebug(T** ptr, size_t nelem, const char* filefunc, int line, struct ncclMemManager* manager,
                                 ncclMemType_t memType = ncclMemPersist, unsigned int flags = hipDeviceMallocDefault,
                                 bool forceLegacy = false, ncclCallocPostZeroFn postZero = nullptr) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  *ptr = nullptr;
  // ncclCuMemAlloc updates allocTracker itself; only the hipExtMalloc path is counted here.
  bool useCuMem = false;

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  useCuMem = ncclCuMemEnable() && !forceLegacy;
  if (nelem > 0) {
    if (useCuMem) {
      // ncclCuMemAlloc already zeroes the buffer (ROCM-20370 residue scrub),
      // reusing the pooled side stream, so no extra memset/stream is needed.
      NCCLCHECKGOTO(ncclCuMemAlloc((void**)ptr, NULL, ncclCuMemHandleType, nelem * ncclSizeOfT<T>(), manager, memType),
                    result, finish);
    } else {
      // Need a side stream so as not to interfere with graph capture.
      cudaStream_t stream, sidestream;
      NCCLCHECK(getSideStream(&sidestream));
      stream = sidestream;
      if (sidestream == nullptr) CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      CUDACHECKGOTO(hipExtMallocWithFlags((void**)ptr, nelem * ncclSizeOfT<T>(), flags), result, finish);
      CUDACHECKGOTO(cudaMemsetAsync(*ptr, 0, nelem * ncclSizeOfT<T>(), stream), result, finish);
      if (postZero != nullptr) {
        result = postZero(*ptr, nelem * ncclSizeOfT<T>(), stream);
        if (result != ncclSuccess) {
          (void)cudaStreamSynchronize(stream);
          (void)cudaFree(*ptr);
          *ptr = nullptr;
          if (sidestream == nullptr) (void)cudaStreamDestroy(stream);
          goto finish;
        }
      }
      CUDACHECKGOTO(cudaStreamSynchronize(stream), result, finish);
      if (sidestream == nullptr) CUDACHECKGOTO(cudaStreamDestroy(stream), result, finish);
    }
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr && nelem > 0) WARN("Failed to CUDA calloc %ld bytes", nelem * ncclSizeOfT<T>());
  else if (*ptr != nullptr && !useCuMem) {
    int dev;
    CUDACHECK(hipGetDevice(&dev));
    ncclAllocTrack(dev, nelem * ncclSizeOfT<T>(), "ncclCudaCallocDebug");
  }
  INFO(NCCL_ALLOC, "%s:%d Cuda Alloc Size %ld pointer %p flags %d", filefunc, line, nelem * ncclSizeOfT<T>(), *ptr,
       flags);
  return result;
}
#define ncclCudaCalloc(ptr, nelem, ...) ncclCudaCallocDebug(ptr, nelem, __FILE__, __LINE__, ##__VA_ARGS__)

// [RCCL] Upstream NCCL 2.29 added a `struct ncclMemManager*` parameter to
// the *Debug helpers (and a defaulted ncclMemType_t). RCCL's variants here
// keep the original `flags` overload (used heavily across the codebase) and
// add a manager/memType overload that simply ignores both values: the
// manager-driven tracking lives in mem_manager.cc and isn't wired through
// the HIP allocator path yet. This way new upstream call sites compile
// without forcing every old AMD call site to change.
template <typename T>
ncclResult_t ncclCudaMallocDebug(const char* filefunc, int line, T** ptr, size_t nelem,
                                 struct ncclMemManager* /*manager*/, ncclMemType_t /*memType*/ = ncclMemPersist) {
  return ncclCudaMallocDebug(filefunc, line, ptr, nelem);
}

template <typename T>
ncclResult_t ncclCudaCallocDebug(const char* filefunc, int line, T** ptr, size_t nelem,
                                 struct ncclMemManager* /*manager*/, ncclMemType_t /*memType*/ = ncclMemPersist) {
  return ncclCudaCallocDebug(filefunc, line, ptr, nelem);
}

template <typename T>
ncclResult_t ncclCudaCallocAsyncDebug(T** ptr, size_t nelem, hipStream_t stream, const char* filefunc, int line,
                                      struct ncclMemManager* manager, ncclMemType_t memType = ncclMemPersist,
                                      unsigned int flags = hipDeviceMallocDefault) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  *ptr = nullptr;
  // ncclCuMemAlloc updates allocTracker itself; only the hipExtMalloc path is counted here.
  bool useCuMem = false;

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  useCuMem = ncclCuMemEnable();
  if (nelem > 0) {
    if (useCuMem) {
      // ncclCuMemAlloc already zeroes the buffer (ROCM-20370 residue scrub),
      // reusing the pooled side stream, so no extra memset is needed.
      NCCLCHECKGOTO(ncclCuMemAlloc((void**)ptr, NULL, ncclCuMemHandleType, nelem * ncclSizeOfT<T>(), manager, memType),
                    result, finish);
    } else {
      CUDACHECKGOTO(hipExtMallocWithFlags((void**)ptr, nelem * ncclSizeOfT<T>(), flags), result, finish);
      CUDACHECKGOTO(cudaMemsetAsync(*ptr, 0, nelem * ncclSizeOfT<T>(), stream), result, finish);
    }
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr && nelem > 0) WARN("Failed to CUDA calloc async %ld bytes", nelem * ncclSizeOfT<T>());
  else if (*ptr != nullptr && !useCuMem) {
    int dev;
    CUDACHECK(hipGetDevice(&dev));
    ncclAllocTrack(dev, nelem * ncclSizeOfT<T>(), "ncclCudaCallocAsyncDebug");
  }
  INFO(NCCL_ALLOC, "%s:%d Cuda Alloc Size %ld pointer %p flags %d", filefunc, line, nelem * ncclSizeOfT<T>(), *ptr,
       flags);
  return result;
}
#define ncclCudaCallocAsync(ptr, nelem, stream, ...) \
  ncclCudaCallocAsyncDebug(ptr, nelem, stream, __FILE__, __LINE__, ##__VA_ARGS__)

// [RCCL] Manager/memType overload for ncclCudaCallocAsyncDebug; see the note
// above ncclCudaMallocDebug for rationale.
template <typename T>
ncclResult_t ncclCudaCallocAsyncDebug(const char* filefunc, int line, T** ptr, size_t nelem, hipStream_t stream,
                                      struct ncclMemManager* /*manager*/, ncclMemType_t /*memType*/ = ncclMemPersist) {
  return ncclCudaCallocAsyncDebug(filefunc, line, ptr, nelem, stream);
}

template <typename T>
ncclResult_t ncclCudaMemcpy(T* dst, T* src, size_t nelem) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  // Need a side stream so as not to interfere with graph capture.
  cudaStream_t stream, sidestream;
  NCCLCHECK(getSideStream(&sidestream));
  stream = sidestream;
  if (sidestream == nullptr) CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), result, finish);
  NCCLCHECKGOTO(ncclCudaMemcpyAsync(dst, src, nelem, stream), result, finish);
  CUDACHECKGOTO(cudaStreamSynchronize(stream), result, finish);
  if (sidestream == nullptr) CUDACHECKGOTO(cudaStreamDestroy(stream), result, finish);
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
ncclResult_t ncclCudaMemcpyAsync(T* dst, T* src, size_t nelem, cudaStream_t stream) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  CUDACHECKGOTO(cudaMemcpyAsync(dst, src, nelem * ncclSizeOfT<T>(), cudaMemcpyDefault, stream), result, finish);
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  return result;
}

static inline ncclResult_t ncclCudaMemsetSync(void* ptr, int value, size_t size, cudaStream_t stream) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  CUDACHECKGOTO(cudaMemsetAsync(ptr, value, size, stream), result, finish);
  CUDACHECKGOTO(cudaStreamSynchronize(stream), result, finish);
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
ncclResult_t ncclCudaFree(T* ptr, struct ncclMemManager* manager, int numSegments = 1, bool forceLegacy = false) {
  if (ptr == NULL) return ncclSuccess;

  // Check if process is shutting down. The atexit handler sets this flag
  // BEFORE HIP runtime static destructors run, so we can safely skip the free.
  // The OS will reclaim all memory when the process exits anyway.
  // NOTE: the gfx950/gfx1250 rcclSkipCuMemFree() workaround is intentionally NOT
  // applied here -- ordinary buffers (cudaFree) and the VMM handle release
  // (ncclCuMemFree) must free normally so long-lived processes do not leak on
  // every ncclCommDestroy. The peer-unmap deadlock is dodged in ncclCuMemFreeAddr.
  if (rcclShutdownFlag().load(std::memory_order_acquire)) {
    INFO(NCCL_ALLOC, "ncclCudaFree: Skipping free (process shutdown) pointer %p", ptr);
    return ncclSuccess;
  }

  // RCCL: skip only tracked entries already torn down by Suspend; persistent
  // and other untracked pointers must still be freed here.
  if (ncclMemEntryAlreadyReleased(manager, (void*)ptr)) {
    INFO(NCCL_ALLOC, "ncclCudaFree: %p already released by Suspend", (void*)ptr);
    return ncclSuccess;
  }

  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  // ncclCuMemFree updates allocTracker itself; only the cudaFree path is counted here.
  bool useCuMem = ncclCuMemEnable() && !forceLegacy;
  TRACE(NCCL_ALLOC, "Cuda Free pointer %p", ptr);

  // get the size of the allocation for tracking
  {
    CUdeviceptr baseAddress;
    size_t retrievedSize;

    CUDACHECK(cuMemGetAddressRange(&baseAddress, &retrievedSize, ptr));

    if (!useCuMem && ptr == baseAddress) {
      int dev;
      CUDACHECK(hipGetDevice(&dev));
      ncclAllocUntrack(dev, retrievedSize, "ncclCudaFree");
    }
  }

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  if (useCuMem) {
    NCCLCHECKGOTO(ncclCuMemFree((void*)ptr, manager, numSegments), result, finish);
  } else {
    if (numSegments > 1) {
      result = ncclUnhandledCudaError;
      goto finish;
    } else {
      CUDACHECKGOTO(cudaFree(ptr), result, finish);
    }
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  return result;
}

// Allocate memory to be potentially ibv_reg_mr'd. This needs to be
// allocated on separate pages as those pages will be marked DONTFORK
// and if they are shared, that could cause a crash in a child process
inline ncclResult_t ncclIbMallocDebug(void** ptr, size_t size, const char* file, int line, const char* callerFunc) {
  if (size > 0) {
    void* p = NULL;
    size_t page_size = ncclOsGetPageSize();
#if defined(NCCL_OS_LINUX)
    size_t size_aligned = ROUNDUP(size, page_size);
    int ret = posix_memalign(&p, page_size, size_aligned);
    if (ret != 0) return ncclSystemError;
#elif defined(NCCL_OS_WINDOWS)
    size_t size_aligned = ROUNDUP(size, page_size);
    p = _aligned_malloc(size_aligned, page_size);
    if (p == NULL) return ncclSystemError;
#endif
    if (p != NULL) {
      memset(p, 0, size);
    }
    *ptr = p;
  } else {
    *ptr = NULL;
  }
  INFO_LOC_FN(NCCL_ALLOC, file, line, callerFunc, "Ib Alloc Size %ld pointer %p", size, *ptr);
  return ncclSuccess;
}
#define ncclIbMalloc(...) ncclIbMallocDebug(__VA_ARGS__, __FILE__, __LINE__, __func__)

#endif
