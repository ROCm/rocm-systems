/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "checks.h"
#include "comm.h"
#include "graph.h"
#include "utils.h"
#include "shm.h"
#include "graph.h"
#include "graph/topo.h"
#include "shmutils.h"
#include "p2p.h"
#include "transport.h"
#include "mem_manager.h"
#include "shm.h"
#include "register_inline.h"
#include <atomic>

enum p2pType {
  P2P_DIRECT,
  P2P_INTERMEDIATE,
  P2P_IPC,
  P2P_CUMEM
};

struct ncclP2pBuff {
  void* directPtr;
  size_t size;
  ncclIpcDesc ipcDesc;
  int forceLegacyIpc;
};

struct ncclP2pRequest {
  size_t size;
  size_t simpleSize;
  int refcount;
  int peerRank;
  bool directMap;
  int forceLegacyIpc;
  int useCe;
};

struct p2pRecvProxyResp {
  struct ncclP2pBuff p2pBuff;
  struct ncclP2pBuff simpleBuff;
};

struct p2pConnectInfo {
  int rank;
  int read;
  struct ncclP2pBuff p2pBuff;
  // Used by CE memcpy (useCe=true) or split cached SIMPLE FIFO (useCe=false, simpleBuff.size > 0)
  union {
    ncclShmIpcDesc_t desc;
    struct ncclP2pBuff simpleBuff;
  };
};
static_assert(sizeof(struct p2pConnectInfo) <= CONNECT_SIZE, "p2pConnectInfo is too large");

struct p2pIpcExpInfo {
  ncclIpcDesc ipcDesc;
  bool legacyIpcCap;
  ncclIpcFd impFd;
  size_t size;
  uintptr_t offset;
  // RCCL: per segment, set by the requester for a cuMem export; selects impFd or ipcDesc.cuDesc on import.
  CUmemAllocationHandleType handleType;
};

struct p2pShm {
  struct ncclSendMem sendMem;
  struct ncclRecvMem recvMem;
};
struct p2pShmProxyInfo {
  // Shared memory between proxy and receiving GPU
  struct p2pShm* shm;
  struct p2pShm* devShm;
  ncclShmIpcDesc_t desc;

  // Intermediate step for sender
  struct ncclRecvMem* ceRecvMem;
  char* ceDevBuff;

  // Receiver buffer
  char* recvFifo;

  // Used by CE memcpy progress only
  uint64_t step;
  cudaStream_t stream;
  cudaEvent_t events[NCCL_STEPS];
};
static_assert(sizeof(p2pConnectInfo) <= CONNECT_SIZE, "P2P Connect info is too large");

struct p2pResources {
  enum p2pType type;
  union {
    struct ncclSendMem* sendDevMem;
    struct ncclRecvMem* recvDevMem;
  };
  void* sendMemIpc;
  int sendMemSameProc;
  void* recvMemIpc;
  int recvMemSameProc;
  void* simpleDevBuff;
  void* simpleMemIpc;
  int simpleMemSameProc;
  // CE memcpy support
  bool useCe;
  bool forceLegacyIpc;
  struct p2pShmProxyInfo proxyInfo;
  struct p2pShm* shm;
  struct p2pShm* devShm;
  int shmSize;
  ncclShmHandle_t handle;
  ncclShmIpcDesc_t desc;
  uint32_t* next_hdp_reg;  // Next GPU in ring (for p2p transport use only)
};

// cuMem API and split cached SIMPLE FIFO proxy tracking
struct p2pCuMemProxyInfo {
  struct ncclP2pBuff p2pBuff;
  struct ncclP2pBuff simpleBuff;
};

#include <sys/types.h>

NCCL_PARAM(LegacyCudaRegister, "LEGACY_CUDA_REGISTER", 0);
#define NCCL_P2P_MAX_PHYSICAL_SEGMENTS 8192

/* Convert a PCI busId string into a local cudaDev device index (cf. CUDA_VISIBLE_DEVICES) */
static int busIdToCudaDev(int64_t busId) {
  int ndev;
  if (!CUDASUCCESS(cudaGetDeviceCount(&ndev))) return -1;
  for (int i = 0; i < ndev; i++) {
    char devBusIdStr[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    if (!CUDASUCCESS(cudaDeviceGetPCIBusId(devBusIdStr, NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE, i))) return -1;
    int64_t devBusId;
    NCCLCHECK(busIdToInt64(devBusIdStr, &devBusId));
    if (busId == devBusId) return i;
  }
  // BusId was not found in our locally visible CUDA devices
  return -1;
}

// CE memcpy support
NCCL_PARAM(P2pUseCudaMemcpy, "P2P_USE_CUDA_MEMCPY", 0);
NCCL_PARAM(P2pCeChunkSize, "P2P_CE_CHUNK_SIZE", 4 * 1024 * 1024);
static int useMemcpy = 0;
static void initCeOperation();

extern int64_t ncclParamMNNVLEnable();

static size_t p2pSimpleStepSize(int cudaArch, const int* buffSizes, bool useCe) {
  size_t defaultStep = buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  return useCe ? rcclP2pCeStepSizePolicy(cudaArch, useMemcpy, ncclParamP2pCeChunkSize(), defaultStep) : defaultStep;
}

static size_t p2pBuffSize(int cudaArch, const int* buffSizes, int proto, bool useCe) {
  return proto == NCCL_PROTO_SIMPLE && useCe ? NCCL_STEPS * p2pSimpleStepSize(cudaArch, buffSizes, useCe) :
                                               buffSizes[proto];
}

/* Determine if two peers can communicate through p2p */
ncclResult_t p2pCanConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* info1,
                           struct ncclPeerInfo* info2) {
  initCeOperation();
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (!info1->hasFineGrain || !info2->hasFineGrain) {
    TRACE(NCCL_P2P, "p2pCanConnect rank%d->rank%d: ret=0 hasFineGrain info1=%d info2=%d", info1->rank, info2->rank,
          info1->hasFineGrain, info2->hasFineGrain);
    *ret = 0;
    return ncclSuccess;
  }
#endif

  // Check topology / p2p level.
  int intermediateRank;
  int isCrossClique;
  NCCLCHECK(ncclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, ret, NULL, &intermediateRank, NULL,
                             &isCrossClique));
  if (*ret == 0) return ncclSuccess;
  if (intermediateRank != -1) return ncclSuccess;

  // Cross-clique MNNVL is preferred because its peer is absent from this rank's topology.
  if (!isCrossClique) {
    int useNet = 0;
    NCCLCHECK(ncclTopoCheckNet(comm->topo, info1->rank, info2->rank, &useNet));
    if (useNet) {
      *ret = 0;
      return ncclSuccess;
    }
  }

  if (info1->hostHash != comm->peerInfo[comm->rank].hostHash || info1->hostHash != info2->hostHash) {
    // If either peer is non-local then we are done.
    return ncclSuccess;
  }

  // Convert the peer's busId into a local cudaDev index (cf. CUDA_VISIBLE_DEVICES)
  int cudaDev1 = busIdToCudaDev(info1->busId);
  int cudaDev2 = busIdToCudaDev(info2->busId);
  if (cudaDev1 == -1 || cudaDev2 == -1) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || CUDART_VERSION >= 10010
    // CUDA 10.1 and later can use P2P with invisible devices.
    return ncclSuccess;
#else
    // Peer's CUDA device is not visible in this process : we can't communicate with it.
    *ret = 0;
    return ncclSuccess;
#endif
  }

  // Check that CUDA can do P2P
  int p2p;
  if (cudaDev1 == cudaDev2) {
    // This is useful for multi-rank GPUs. cudaDeviceCanAccessPeer would indicate that it is not allowed.
    p2p = 1;
  } else if (!CUDASUCCESS(cudaDeviceCanAccessPeer(&p2p, cudaDev1, cudaDev2))) {
    INFO(NCCL_INIT | NCCL_P2P, "peer query failed between dev %d(=%lx) and dev %d(=%lx)", cudaDev1, info1->busId,
         cudaDev2, info2->busId);
    *ret = 0;
    return ncclSuccess;
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
  // This will always fail when using NCCL_CUMEM_ENABLE=1
  if (p2p != 0 && !ncclCuMemEnable()) {
    // Cached result of the legacyIPC detection
    static int legacyIPC = -1;
    if (legacyIPC >= 0) {
      *ret = legacyIPC;
      return ncclSuccess;
    }
    // Check that legacy IPC support is available (WSL WAR)
    char* dummy;
    cudaIpcMemHandle_t ipc;
    NCCLCHECK(ncclCudaMalloc(&dummy, CUDA_IPC_MIN, comm->memManager, ncclMemOffload));
    if (!CUDASUCCESS(cudaIpcGetMemHandle(&ipc, dummy))) {
      INFO(NCCL_INIT | NCCL_P2P, "Legacy IPC not supported");
      *ret = 0;
    }
    NCCLCHECK(ncclCudaFree(dummy, comm->memManager));
    legacyIPC = *ret;
    return ncclSuccess;
  }
#endif

  if (p2p == 0) {
    INFO(NCCL_INIT | NCCL_P2P, "Could not enable P2P between dev %d(=%lx) and dev %d(=%lx)", cudaDev1, info1->busId,
         cudaDev2, info2->busId);
    *ret = 0;
    return ncclSuccess;
  }
  return ncclSuccess;
}

#define TRACE_DUMP_IPC(DEVIPC) \
  do { \
    unsigned long* devIpc = (unsigned long*)(DEVIPC); \
    TRACE(P2P, "IPC: %016lx %016lx %016lx %016lx", devIpc[0], devIpc[1], devIpc[2], devIpc[3]); \
    TRACE(P2P, "IPC: %016lx %016lx %016lx %016lx", devIpc[4], devIpc[5], devIpc[6], devIpc[7]); \
  } while (0)

// gfx950: the owning GPU reads every line once so a legacy IPC buffer on reused VRAM serves no stale data.
// RCCL_P2P_PRIME: -1 = gfx950 only (default), 0 = off, 1 = all archs.
RCCL_PARAM(P2pPrime, "P2P_PRIME", -1);
static constexpr int kP2pPrimeMaxDevs = 64;

static bool p2pPrimeLegacyIpcEnabled() {
  int64_t param = rcclParamP2pPrime();
  if (param >= 0) return param != 0;
  // Per-device cache of the architecture check: 0 = unknown, 1 = off, 2 = on.
  static int8_t archEnabled[kP2pPrimeMaxDevs] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return true;
  int8_t cached = (dev >= 0 && dev < kP2pPrimeMaxDevs) ? __atomic_load_n(&archEnabled[dev], __ATOMIC_RELAXED) : 0;
  if (cached != 0) return cached == 2;
  hipDeviceProp_t prop;
  if (!rcclQueryDeviceProp(&prop)) return true;
  // TODO: the root cause is below RCCL: GPU L2 lines of freed local VRAM are not written back and invalidated,
  // so they can survive into the next allocation. The fix belongs in the kernel driver (amdgpu/KFD); once a
  // driver release with it lands, also gate this on the driver version (prime only on drivers without the fix).
  bool enabled = IsArchMatch(prop.gcnArchName, "gfx950");
  if (dev >= 0 && dev < kP2pPrimeMaxDevs) __atomic_store_n(&archEnabled[dev], (int8_t)(enabled ? 2 : 1), __ATOMIC_RELAXED);
  return enabled;
}

// RCCL_P2P_CACHED_SIMPLE_FIFO: -1 = auto (gfx1200/gfx1201 non-XGMI), 0 = off, 1 = on.
RCCL_PARAM(P2pCachedSimpleFifo, "P2P_CACHED_SIMPLE_FIFO", -1);

static bool p2pCachedSimpleFifoEnabled(struct ncclComm* comm, struct ncclPeerInfo* myInfo,
                                       struct ncclPeerInfo* peerInfo) {
  if (comm->topo == nullptr || comm->archName == nullptr) return false;
  // The peer writes this FIFO, so it must write its cache back before it publishes the tail.
  if (!peerInfo->cachedSimpleFifoWriter) return false;
  bool isXGMI = false;
  if (ncclTopoGetLinkType(comm->topo, myInfo->nvmlDev, peerInfo->nvmlDev, &isXGMI) != ncclSuccess) return false;
  return rcclUseCachedP2pSimpleFifo(comm->archName, isXGMI, comm->cheapPostSendFenceOff,
                                    rcclParamP2pCachedSimpleFifo());
}

// Drop the references p2pAllocateShareableBuffer retained for same-process importers that will never map them.
static void p2pReleaseRetainedHandles(ncclIpcDesc* ipcDesc, int count) {
#if ROCM_VERSION >= 70000
  CUmemGenericAllocationHandle handle;
  memcpy(&handle, &ipcDesc->memHandle, sizeof(handle));
  for (int r = 0; r < count; ++r) CUCHECKIGNORE(cuMemRelease(handle));
#endif
}

// cuMem API support
static ncclResult_t p2pAllocateShareableBuffer(size_t size, int refcount, ncclIpcDesc* ipcDesc, void** ptr,
                                               int peerRank, struct ncclMemManager* manager, ncclMemType_t memtype,
                                               bool forceLegacyIpc, bool skipLegacyIpcExport = false,
                                               bool cached = false) {
  if (ncclCuMemEnable() && !forceLegacyIpc) {
#if ROCM_VERSION >= 70000
    CUmemAllocationHandleType type = ncclCuMemHandleType;

    // cuMem API support
    CUmemGenericAllocationHandle handle;
    ncclResult_t ret = ncclSuccess;
    int retained = 0;
    NCCLCHECK(ncclCuMemAlloc(ptr, &handle, type, size, manager, memtype, cached));
    if (manager != nullptr && peerRank >= 0 && memtype != ncclMemPersist) {
      NCCLCHECKGOTO(ncclDynMemMarkExportToPeer(manager, *ptr, peerRank), ret, fail);
    }
    if (type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // Return the native cuMem handle for later Export/Import via UDS
      memcpy(&ipcDesc->cuDesc.data, &handle, sizeof(handle));
    } else {
      CUCHECKGOTO(cuMemExportToShareableHandle(&ipcDesc->cuDesc, handle, type, 0), ret, fail);
#ifdef ENABLE_TRACE
      unsigned char* hbytes = (unsigned char*)&ipcDesc->cuDesc;
      static_assert(sizeof(ipcDesc->cuDesc) == 64, "cuDesc size changed — update handle byte-dump indices");
      TRACE(
        NCCL_P2P,
        "ncclP2pAllocateShareableBuffer: exported handle[0..31]= %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x "
        "%02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x type=%d",
        hbytes[0], hbytes[1], hbytes[2], hbytes[3], hbytes[4], hbytes[5], hbytes[6], hbytes[7], hbytes[8], hbytes[9],
        hbytes[10], hbytes[11], hbytes[12], hbytes[13], hbytes[14], hbytes[15], hbytes[16], hbytes[17], hbytes[18],
        hbytes[19], hbytes[20], hbytes[21], hbytes[22], hbytes[23], hbytes[24], hbytes[25], hbytes[26], hbytes[27],
        hbytes[28], hbytes[29], hbytes[30], hbytes[31], (int)type);
      TRACE(NCCL_P2P,
            "ncclP2pAllocateShareableBuffer: exported handle[32..63]= %02x%02x%02x%02x %02x%02x%02x%02x "
            "%02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x",
            hbytes[32], hbytes[33], hbytes[34], hbytes[35], hbytes[36], hbytes[37], hbytes[38], hbytes[39], hbytes[40],
            hbytes[41], hbytes[42], hbytes[43], hbytes[44], hbytes[45], hbytes[46], hbytes[47], hbytes[48], hbytes[49],
            hbytes[50], hbytes[51], hbytes[52], hbytes[53], hbytes[54], hbytes[55], hbytes[56], hbytes[57], hbytes[58],
            hbytes[59], hbytes[60], hbytes[61], hbytes[62], hbytes[63]);
#endif
    }
    if (refcount) {
      memcpy(&ipcDesc->memHandle, &handle, sizeof(handle));
      for (; retained < refcount; ++retained) CUCHECKGOTO(cuMemRetainAllocationHandle(&handle, *ptr), ret, fail);
    }
  fail:
    if (ret != ncclSuccess) {
      p2pReleaseRetainedHandles(ipcDesc, retained);
      ncclCudaFree(*ptr, manager);
      *ptr = nullptr;
      return ret;
    }
#else
    return ncclInternalError;
#endif
  } else {
    // Allocate a CUDA buffer and generate an IPC handle for it
    ncclCallocPostZeroFn prime = p2pPrimeLegacyIpcEnabled() ? ncclP2pPrimeBuffer : nullptr;
#if defined(HIP_UNCACHED_MEMORY)
    unsigned int allocFlags = cached ? hipDeviceMallocDefault : hipDeviceMallocUncached;
#else
    unsigned int allocFlags = cached ? hipDeviceMallocDefault : hipDeviceMallocFinegrained;
#endif
    NCCLCHECK(ncclCudaCalloc((char**)ptr, size, manager, memtype, allocFlags,
                             /*forceLegacy=*/forceLegacyIpc, prime));
    // Intra-process P2P/direct mappings consume directPtr and do not need a
    // legacy IPC handle. Exporting one invalidates peer access on Windows MCDM.
    if (!skipLegacyIpcExport) {
      cudaError_t res = cudaIpcGetMemHandle(&ipcDesc->devIpc, *ptr);
      if (res != cudaSuccess) {
        WARN("cudaIpcGetMemHandle failed : %s", cudaGetErrorString(res));
        ncclCudaFree(*ptr, manager, /*numSegments=*/1, /*forceLegacy=*/forceLegacyIpc);
        CUDACHECK(res);
      }
    }
  }
  INFO_LOC(NCCL_P2P | NCCL_ALLOC, "Allocated shareable buffer %p size %zu ipcDesc %p", *ptr, size, ipcDesc);

  return ncclSuccess;
}

ncclResult_t ncclP2pAllocateShareableBuffer(size_t size, int directMap, ncclIpcDesc* ipcDesc, void** ptr, int peerRank,
                                            struct ncclMemManager* manager, ncclMemType_t memtype,
                                            bool skipLegacyIpcExport) {
  return p2pAllocateShareableBuffer(size, directMap, ipcDesc, ptr, peerRank, manager, memtype,
                                    /*forceLegacyIpc=*/false, skipLegacyIpcExport);
}

ncclResult_t ncclP2pFreeShareableBuffer(ncclIpcDesc* ipcDesc) {
  return ncclSuccess;
}

// Legacy-IPC export of a buffer allocated like p2pAllocateShareableBuffer's. hipIpcGetMemHandle fails for this
// memory under HSA_ENABLE_IPC_MODE_LEGACY=1 when the kernel driver has no legacy KFD IPC ioctls (only
// amdgpu-dkms has them). If the probe buffer can't be allocated, P2P keeps its previous behavior.
// rcclProbeP2pBufferExport's result; -1 until probed. The IPC mode is per process, so one probe serves every comm (two
// threads may both probe the first time).
static std::atomic<int> rcclP2pBufferExportCache{-1};

static bool rcclProbeP2pBufferExport() {
  void* ptr = nullptr;
#if defined(HIP_UNCACHED_MEMORY)
  if (hipExtMallocWithFlags(&ptr, CUDA_IPC_MIN, hipDeviceMallocUncached) != hipSuccess) {
#else
  if (hipExtMallocWithFlags(&ptr, CUDA_IPC_MIN, hipDeviceMallocFinegrained) != hipSuccess) {
#endif
    (void)hipGetLastError();
    return true;
  }
  hipIpcMemHandle_t handle;
  hipError_t res = hipIpcGetMemHandle(&handle, ptr);
  if (res != hipSuccess) {
    (void)hipGetLastError();
    INFO(NCCL_INIT | NCCL_P2P, "hipIpcGetMemHandle failed on a P2P buffer (%s): no P2P between processes",
         hipGetErrorString(res));
  }
  (void)hipFree(ptr);
  return res == hipSuccess;
}

bool rcclCanExportP2pBuffer() {
#if defined(NCCL_OS_WINDOWS)
  return true;
#else
  // With cuMem, P2P buffers export through cuMem. The copy-engine staging buffers that force legacy IPC fall back to
  // cuMem when that export fails (p2pProxyAllocateShareableBuffer).
  if (ncclCuMemEnable()) return true;
  int canExport = rcclP2pBufferExportCache.load(std::memory_order_relaxed);
  if (canExport < 0) {
    canExport = rcclProbeP2pBufferExport();
    rcclP2pBufferExportCache.store(canExport, std::memory_order_relaxed);
  }
  return canExport;
#endif
}

void rcclFillPeerAccess(int cudaDev, struct ncclPeerInfo* info) {
  info->nPeerAccessBusIds = 0;
  info->peerAccessListsReachable = false;
  int ndev;
  if (!CUDASUCCESS(cudaGetDeviceCount(&ndev))) return;
  int nReachable = 0, nUnreachable = 0;
  int64_t reachable[RCCL_MAX_PEER_ACCESS_LIST], unreachable[RCCL_MAX_PEER_ACCESS_LIST];
  for (int dev = 0; dev < ndev; dev++) {
    if (dev == cudaDev) continue;
    char busIdStr[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    int64_t busId;
    if (!CUDASUCCESS(cudaDeviceGetPCIBusId(busIdStr, NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE, dev)) ||
        busIdToInt64(busIdStr, &busId) != ncclSuccess || busId == info->busId)
      continue;
    // A failed query counts as no access, as in p2pCanConnect.
    int canAccess = 0;
    bool reach = CUDASUCCESS(cudaDeviceCanAccessPeer(&canAccess, cudaDev, dev)) && canAccess;
    int& n = reach ? nReachable : nUnreachable;
    if (n < RCCL_MAX_PEER_ACCESS_LIST) (reach ? reachable : unreachable)[n] = busId;
    n++;
  }
  if (nUnreachable == 0) return;
  if (nUnreachable <= RCCL_MAX_PEER_ACCESS_LIST || nReachable <= RCCL_MAX_PEER_ACCESS_LIST) {
    info->peerAccessListsReachable = nUnreachable > RCCL_MAX_PEER_ACCESS_LIST;
    info->nPeerAccessBusIds = info->peerAccessListsReachable ? nReachable : nUnreachable;
    memcpy(info->peerAccessBusIds, info->peerAccessListsReachable ? reachable : unreachable,
           info->nPeerAccessBusIds * sizeof(int64_t));
  } else {
    info->nPeerAccessBusIds = -1;
    WARN("GPU %d (busId %lx): %d GPUs with and %d without peer access are too many to list; P2P to all is disabled",
         cudaDev, info->busId, nReachable, nUnreachable);
  }
  INFO(NCCL_INIT | NCCL_P2P, "GPU %d (busId %lx) has no peer access to %d visible GPU(s)", cudaDev, info->busId,
       nUnreachable);
}

static ncclResult_t p2pImportShareableBuffer(struct ncclComm* comm, int peer, size_t size, ncclIpcDesc* ipcDesc,
                                             void** devMemPtr, void* ownerPtr, ncclMemType_t memType,
                                             bool forceLegacyIpc, bool cached = false) {
  if (ncclCuMemEnable() && !forceLegacyIpc) {
#if ROCM_VERSION >= 70000
    // cuMem API support
    CUdeviceptr dptr = 0;
    CUmemAllocationHandleType type = ncclCuMemHandleType;
    CUmemGenericAllocationHandle handle;
    ncclCuDesc* cuDesc = &ipcDesc->cuDesc;
    CUmemAllocationProp prop = {};
    size_t granularity = 0;

#if defined(HIP_VMM_UNCACHED_MEMORY)
    prop.type = cached ? CU_MEM_ALLOCATION_TYPE_PINNED : hipMemAllocationTypeUncached;
#else
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#endif
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = type;
    prop.location.id = comm->cudaDev;
    CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    ALIGN_SIZE(size, granularity);

    // Import and map the remote memory descriptor to the local GPU
    if (type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // UDS fd support
      ncclIpcFd fd = NCCL_INVALID_IPC_FD;
      // Send cuMem handle to remote for conversion to an fd
      NCCLCHECK(ncclProxyClientGetFdBlocking(comm, peer, &cuDesc->data, &fd));
      INFO(NCCL_P2P, "UDS converted handle 0x%lx to fd %lld on remote peer %d", *(uint64_t*)&cuDesc->data,
           (long long)fd, peer);
      // For POSIX_FD, pass the fd value (not a pointer to fd) cast as void*
      ncclResult_t ret = ncclSuccess;
      CUCHECKGOTO(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)fd, type), ret, closeFd);
    closeFd:
      SYSCHECK(ncclIpcFdClose(fd), "close");
      NCCLCHECK(ret);
    } else {
#ifdef ENABLE_TRACE
      // Log handle bytes to verify correct data received cross-node
      unsigned char* hbytes = (unsigned char*)cuDesc;
      static_assert(sizeof(*cuDesc) == 64, "cuDesc size changed — update handle byte-dump indices");
      TRACE(
        NCCL_P2P,
        "ncclP2pImportShareableBuffer: handle[0..31]= %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x "
        "%02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x type=%d dev=%d size=%zu",
        hbytes[0], hbytes[1], hbytes[2], hbytes[3], hbytes[4], hbytes[5], hbytes[6], hbytes[7], hbytes[8], hbytes[9],
        hbytes[10], hbytes[11], hbytes[12], hbytes[13], hbytes[14], hbytes[15], hbytes[16], hbytes[17], hbytes[18],
        hbytes[19], hbytes[20], hbytes[21], hbytes[22], hbytes[23], hbytes[24], hbytes[25], hbytes[26], hbytes[27],
        hbytes[28], hbytes[29], hbytes[30], hbytes[31], (int)type, comm->cudaDev, size);
      TRACE(NCCL_P2P,
            "ncclP2pImportShareableBuffer: handle[32..63]= %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x "
            "%02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x",
            hbytes[32], hbytes[33], hbytes[34], hbytes[35], hbytes[36], hbytes[37], hbytes[38], hbytes[39], hbytes[40],
            hbytes[41], hbytes[42], hbytes[43], hbytes[44], hbytes[45], hbytes[46], hbytes[47], hbytes[48], hbytes[49],
            hbytes[50], hbytes[51], hbytes[52], hbytes[53], hbytes[54], hbytes[55], hbytes[56], hbytes[57], hbytes[58],
            hbytes[59], hbytes[60], hbytes[61], hbytes[62], hbytes[63]);
#endif
      CUCHECK(cuMemImportFromShareableHandle(&handle, (void*)cuDesc, type));
    }
    CUCHECK(cuMemAddressReserve(&dptr, size, /* alignment */ 0, /* addr */ 0, /* flags */ 0));
    CUCHECK(cuMemMap(dptr, size, /* offset */ 0, handle, /* flags */ 0));

    TRACE(NCCL_P2P, "Imported shareable buffer size %zu handle %p dptr %p", size, (void*)(uintptr_t)handle,
          (void*)dptr);

    // Allow access by the local GPU
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = comm->cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUCHECK(cuMemSetAccess(dptr, size, &accessDesc, 1));
    TRACE(NCCL_P2P, "Set Access for %p size %zu on dev %d", (void*)dptr, size, accessDesc.location.id);

    *devMemPtr = (void*)dptr;
    // Freed through ncclCudaFree / ncclCuMemFree, which subtract the mapped size.
    ncclAllocTrack(comm->cudaDev, size, "ncclP2pImportShareableBuffer");

    // Track imported buffer
    NCCLCHECK(ncclMemTrackImportFromPeer(comm->memManager, (void*)dptr, size, handle, type, memType, peer,
                                         comm->peerInfo[peer].cudaDev, ownerPtr));
#else
    return ncclInternalError;
#endif
  } else {
    // Legacy CUDA IPC
    CUDACHECK(cudaIpcOpenMemHandle(devMemPtr, ipcDesc->devIpc, cudaIpcMemLazyEnablePeerAccess));
  }

  INFO_LOC(NCCL_P2P, "Imported shareable buffer device %d size %zu ptr %p", comm->cudaDev, size, *devMemPtr);

  return ncclSuccess;
}

ncclResult_t ncclP2pImportShareableBuffer(struct ncclComm* comm, int peer, size_t size, ncclIpcDesc* ipcDesc,
                                          void** devMemPtr, void* ownerPtr, ncclMemType_t memType) {
  return p2pImportShareableBuffer(comm, peer, size, ipcDesc, devMemPtr, ownerPtr, memType,
                                  /*forceLegacyIpc=*/false);
}

// Setting this to non zero causes P2P to use Reads rather than Writes
NCCL_PARAM(P2pReadEnable, "P2P_READ_ENABLE", -2);
NCCL_PARAM(P2pDirectDisable, "P2P_DIRECT_DISABLE", 0);

#define P2P_SAME_PID(MYINFO, PEERINFO) \
  ((MYINFO->hostHash == PEERINFO->hostHash) && (MYINFO->pidHash == PEERINFO->pidHash))

static ncclResult_t p2pGetInfo(struct ncclComm* comm, struct ncclPeerInfo* info1, struct ncclPeerInfo* info2, int* read,
                               int* intermediateRank) {
  int p2p;
  // Queries the topology to see if the GPUs are Ampere and
  // connected via NVLink, if so we enable P2P Read by default
  NCCLCHECK(ncclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, &p2p, read, intermediateRank, NULL));

  int readEnable = ncclParamP2pReadEnable();
  if (readEnable != -2) *read = readEnable;
  return ncclSuccess;
}

static ncclResult_t p2pMap(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, struct ncclPeerInfo* myInfo,
                           struct ncclPeerInfo* peerInfo, struct ncclP2pBuff* p2pBuff, void** devMem, void** ipcPtr,
                           bool cached = false) {
  if (P2P_SAME_PID(myInfo, peerInfo)) {
    if (peerInfo->cudaDev != myInfo->cudaDev) {
      // Same PID different GPUs, enable P2P access
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
      if (!ncclCuMemEnable()) {
        // Legacy CUDA IPC
        cudaError_t err = cudaDeviceEnablePeerAccess(peerInfo->cudaDev, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
        } else if (err != cudaSuccess) {
          WARN("failed to peer with device %d(=%lx): %d %s", peerInfo->cudaDev, peerInfo->busId, err,
               cudaGetErrorString(err));
          return ncclInternalError;
        }
        *devMem = p2pBuff->directPtr;
        *ipcPtr = NULL;
      } else {
        // CUMEM -- cuMemSetAccess will be invoked by ncclCuMemAllocAddr
        // for intra-process ranks, we should map memHandle of the peers to increase refcount.
        // Otherwise, if peers abort and free the buffer, the rank can suffer invalid access.
        NCCLCHECK(ncclCuMemAllocAddr(devMem, &p2pBuff->ipcDesc.memHandle, p2pBuff->size));
        CUCHECK(cuMemRelease(p2pBuff->ipcDesc.memHandle));
        *ipcPtr = *devMem;

        // Track as imported peer memory for dynamic memory management.
        // Pass handle=0 since we already released the reference above; suspend shouldn't release again.
        NCCLCHECK(ncclMemTrackImportFromPeer(comm->memManager, *devMem, p2pBuff->size, 0, ncclCuMemHandleType,
                                             ncclMemOffload, peerInfo->rank, peerInfo->cudaDev, p2pBuff->directPtr));
      }
#else
      // RCCL keeps the device-wide peer grant under cuMem as well. Upstream skips it there to avoid
      // ATS munmap invalidation cost on NVIDIA; dropping it has not been validated on ROCm.
      // Legacy CUDA IPC
      cudaError_t err = cudaDeviceEnablePeerAccess(peerInfo->cudaDev, 0);
      if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
      } else if (err != cudaSuccess) {
        WARN("failed to peer with device %d(=%lx): %d %s", peerInfo->cudaDev, peerInfo->busId, err,
             cudaGetErrorString(err));
        return ncclInternalError;
      }
      if (ncclCuMemEnable() && !p2pBuff->forceLegacyIpc) {
#if ROCM_VERSION >= 70000
        // for intra-process ranks, we should map memHandle of the peers to increase refcount.
        // Otherwise, if peers abort and free the buffer, the rank can suffer invalid access.
        NCCLCHECK(ncclCuMemAllocAddr(devMem, &p2pBuff->ipcDesc.memHandle, p2pBuff->size));
        CUCHECK(cuMemRelease(p2pBuff->ipcDesc.memHandle));
        *ipcPtr = *devMem;

        // Track as imported peer memory for dynamic memory management.
        // Pass handle=0 since we already released the reference above; suspend shouldn't release again.
        NCCLCHECK(ncclMemTrackImportFromPeer(comm->memManager, *devMem, p2pBuff->size, 0, ncclCuMemHandleType,
                                             ncclMemOffload, peerInfo->rank, peerInfo->cudaDev, p2pBuff->directPtr));
#endif
      } else {
        *devMem = p2pBuff->directPtr;
        *ipcPtr = NULL;
      }
#endif
    } else {
      *devMem = p2pBuff->directPtr;
      *ipcPtr = NULL;
    }
  } else {
    // Different PID
    // Pass p2pBuff->directPtr as ownerPtr for P2P handle exchange during restore
    NCCLCHECK(p2pImportShareableBuffer(comm, peerInfo->rank, p2pBuff->size, &p2pBuff->ipcDesc, devMem,
                                       p2pBuff->directPtr, ncclMemOffload, p2pBuff->forceLegacyIpc, cached));
    *ipcPtr = *devMem;
  }
  return ncclSuccess;
}

/* Send: Create and return connect structures for this peer to connect to me */
ncclResult_t p2pSendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                          struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* send,
                          int channelId, int connIndex) {
  struct p2pResources* resources;
  struct ncclP2pRequest req;
  NCCLCHECK(ncclCalloc(&resources, 1));
  send->transportResources = resources;
  int useRead, intermediateRank;
  NCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));
  bool useCe =
    rcclP2pUseCeForConnection(useMemcpy, connIndex) && intermediateRank == -1 && myInfo->hostHash == peerInfo->hostHash;
  resources->useCe = send->useCe = useCe;
  // Cross-process SDMA copies into a cuMem/VMM import take a slow fallback path. Keep cuMem
  // enabled globally, but use the legacy IPC mapping for this CE staging buffer.
  resources->forceLegacyIpc = useCe && ncclCuMemEnable() && !P2P_SAME_PID(myInfo, peerInfo);
  if (useCe) useRead = 0;

  resources->next_hdp_reg = 0;
  bool isXGMI;
  if (ncclTopoGetLinkType(comm->topo, myInfo->nvmlDev, peerInfo->nvmlDev, &isXGMI) != ncclSuccess) {
    INFO(NCCL_INIT | NCCL_P2P, "Ring %02d : %d -> %d failed to get link type and hop count", channelId, myInfo->rank,
         peerInfo->rank);
    return ncclInternalError;
  }
  if (!isXGMI && !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx90a") &&
      !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") &&
      !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") &&
      !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) {
    CUDACHECK(hipDeviceGetAttribute((int*)&resources->next_hdp_reg, hipDeviceAttributeHdpMemFlushCntl,
                                    peerInfo->cudaDev));
    TRACE(NCCL_INIT | NCCL_P2P, "Ring %02d : %d -> %d HDP %p", channelId, myInfo->rank, peerInfo->rank,
          resources->next_hdp_reg);
  }

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct ncclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;
  const char* useReadStr = info->read ? "/read" : "";

  int sendSize = sizeof(struct ncclSendMem);
  // For P2P Read the SIMPLE buffer is tagged on the end of the ncclSendMem structure
  if (info->read) sendSize += comm->buffSizes[NCCL_PROTO_SIMPLE];
  ALIGN_SIZE(sendSize, CUDA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && ncclParamP2pDirectDisable() == 0 && !useCe) {
      resources->type = P2P_DIRECT;
      INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%lx] -> %d[%lx] via P2P/direct pointer%s comm %p nRanks %02d",
           channelId, connIndex, myInfo->rank, myInfo->busId, peerInfo->rank, peerInfo->busId, useReadStr, comm,
           comm->nRanks);
    } else {
      // cuMem API support
      if (ncclCuMemEnable() && !resources->forceLegacyIpc) {
        resources->type = P2P_CUMEM;
        const char* MNNVL = comm->MNNVL ? "MNNVL" : "CUMEM";
        INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%x] -> %d[%x] via P2P/CUMEM%s%s%s comm %p nRanks %02d",
             channelId, connIndex, myInfo->rank, myInfo->cudaDev, peerInfo->rank, peerInfo->cudaDev, MNNVL, useReadStr,
             useCe ? "/CE" : "", comm, comm->nRanks);
        ;
      } else {
        // Legacy CUDA IPC
        resources->type = P2P_IPC;
        INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%lx] -> %d[%lx] via P2P/IPC%s%s comm %p nRanks %02d",
             channelId, connIndex, myInfo->rank, myInfo->busId, peerInfo->rank, peerInfo->busId, useReadStr,
             useCe ? "/CE" : "", comm, comm->nRanks);
      }
    }
    send->conn.flags |= info->read ? NCCL_P2P_READ : NCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
    INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%lx] -> %d[%lx] via P2P/indirect/%d[%lx]%s comm %p nRanks %02d",
         channelId, connIndex, myInfo->rank, myInfo->busId, peerInfo->rank, peerInfo->busId, intermediateRank,
         comm->peerInfo[intermediateRank].busId, useReadStr, comm, comm->nRanks);
  }
  if (!useCe) {
    send->conn.flags |= NCCL_GPU_PRODUCER;
  }

  memset(&req, '\0', sizeof(req));
  req.size = sendSize;
  req.directMap = resources->type == P2P_DIRECT;
  req.refcount = 0;
  req.peerRank = peerInfo->rank;  // Track which peer will import this buffer
  req.forceLegacyIpc = resources->forceLegacyIpc;
  req.useCe = useCe;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) &&
      (comm->peerInfo[info->rank].cudaDev != peerInfo->cudaDev)) {
    req.refcount++;
  }
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].cudaDev != myInfo->cudaDev)) {
    req.refcount++;
  }
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_P2P, 1, info->rank, &send->proxyConn));
  if (useCe) {
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(req), &resources->proxyInfo,
                                    sizeof(struct p2pShmProxyInfo)));
    memcpy(&info->desc, &resources->proxyInfo.desc, sizeof(ncclShmIpcDesc_t));
  } else {
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                    &info->p2pBuff, sizeof(struct ncclP2pBuff)));
    NCCLCHECK(p2pMap(comm, &send->proxyConn, myInfo, comm->peerInfo + info->rank, &info->p2pBuff,
                     (void**)&resources->sendDevMem, &resources->sendMemIpc));
    resources->sendMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  }

  return ncclSuccess;
}

/* Create and return connect structures for this peer to connect to me */
ncclResult_t p2pRecvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                          struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* recv,
                          int channelId, int connIndex) {
  struct p2pResources* resources;
  struct ncclP2pRequest req;
  NCCLCHECK(ncclCalloc(&resources, 1));
  recv->transportResources = resources;
  int useRead, intermediateRank;
  NCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));
  bool useCe =
    rcclP2pUseCeForConnection(useMemcpy, connIndex) && intermediateRank == -1 && myInfo->hostHash == peerInfo->hostHash;
  resources->useCe = recv->useCe = useCe;
  // Must match p2pSendSetup: both ends describe and free the staging buffer by the same policy.
  resources->forceLegacyIpc = useCe && ncclCuMemEnable() && !P2P_SAME_PID(myInfo, peerInfo);

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct ncclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;

  bool splitSimpleFifo = !info->read && !useCe && p2pCachedSimpleFifoEnabled(comm, myInfo, peerInfo);
  int recvSize = sizeof(struct ncclRecvMem);
  size_t simpleSize = 0;
  // For P2P Read the SIMPLE buffer is tagged on the end of the ncclSendMem structure
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == NCCL_PROTO_SIMPLE) continue;
    size_t bsz = p2pBuffSize(comm->cudaArch, comm->buffSizes, p, useCe);
    if (splitSimpleFifo && p == NCCL_PROTO_SIMPLE) {
      simpleSize = bsz;
    } else {
      recvSize += bsz;
    }
  }
  ALIGN_SIZE(recvSize, CUDA_IPC_MIN);
  if (simpleSize > 0) ALIGN_SIZE(simpleSize, CUDA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && ncclParamP2pDirectDisable() == 0 && !useCe) {
      resources->type = P2P_DIRECT;
    } else {
      if (ncclCuMemEnable() && !resources->forceLegacyIpc) {
        // cuMem API support
        resources->type = P2P_CUMEM;
        TRACE(NCCL_INIT | NCCL_P2P, "Ring %02d : %d[%d] <- %d[%d] via P2P/CUMEM", channelId, myInfo->rank,
              myInfo->cudaDev, peerInfo->rank, peerInfo->cudaDev);
      } else {
        // Legacy CUDA IPC
        resources->type = P2P_IPC;
      }
    }
    recv->conn.flags |= info->read ? NCCL_P2P_READ : NCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
  }
  if (!useCe) {
    recv->conn.flags |= NCCL_GPU_PRODUCER;
  }

  memset(&req, '\0', sizeof(req));
  req.size = recvSize;
  req.simpleSize = simpleSize;
  req.directMap = resources->type == P2P_DIRECT;
  req.refcount = 0;
  req.peerRank = peerInfo->rank;  // Track which peer will import this buffer
  req.forceLegacyIpc = resources->forceLegacyIpc;
  req.useCe = useCe;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) &&
      (comm->peerInfo[info->rank].cudaDev != peerInfo->cudaDev)) {
    req.refcount++;
  }
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].cudaDev != myInfo->cudaDev)) {
    req.refcount++;
  }
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_P2P, 0, info->rank, &recv->proxyConn));
  if (simpleSize > 0) {
    struct p2pRecvProxyResp resp = {};
    NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                    &resp, sizeof(resp)));
    info->p2pBuff = resp.p2pBuff;
    info->simpleBuff = resp.simpleBuff;
  } else {
    if (!useCe) memset(&info->simpleBuff, 0, sizeof(info->simpleBuff));
    NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                    &info->p2pBuff, sizeof(struct ncclP2pBuff)));
  }
  resources->forceLegacyIpc = info->p2pBuff.forceLegacyIpc;
  if (useCe && ncclCuMemEnable() && !resources->forceLegacyIpc) resources->type = P2P_CUMEM;

  NCCLCHECK(p2pMap(comm, &recv->proxyConn, myInfo, comm->peerInfo + info->rank, &info->p2pBuff,
                   (void**)&resources->recvDevMem, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  if (simpleSize > 0) {
    NCCLCHECK(p2pMap(comm, &recv->proxyConn, myInfo, comm->peerInfo + info->rank, &info->simpleBuff,
                     &resources->simpleDevBuff, &resources->simpleMemIpc, /*cached=*/true));
    resources->simpleMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
    if (channelId == 0 && connIndex == 0) {
      INFO(NCCL_INIT | NCCL_P2P, "P2P cached Simple FIFO enabled (size=%zu) for %d <- %d",
           simpleSize, myInfo->rank, peerInfo->rank);
    }
  }
  return ncclSuccess;
}

/* Connect/Send to this peer */
static ncclResult_t p2pSendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                   struct ncclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  struct ncclRecvMem* remDevMem = NULL;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  resources->forceLegacyIpc = info->p2pBuff.forceLegacyIpc;
  if (resources->useCe && ncclCuMemEnable() && !resources->forceLegacyIpc) resources->type = P2P_CUMEM;

  NCCLCHECK(p2pMap(comm, &send->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->p2pBuff,
                   (void**)&remDevMem, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));
  if (!resources->useCe && info->simpleBuff.size > 0) {
    NCCLCHECK(p2pMap(comm, &send->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->simpleBuff,
                     &resources->simpleDevBuff, &resources->simpleMemIpc, /*cached=*/true));
    resources->simpleMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));
  }

  char* buff = (char*)(remDevMem + 1);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == NCCL_PROTO_SIMPLE) {
      /* For P2P Read the SIMPLE buffer is local (ncclSendMem) */
      if (resources->sendDevMem == NULL) return ncclInternalError; // We should not use read + memcpy
      send->conn.buffs[p] = (char*)(resources->sendDevMem + 1);
    } else if (p == NCCL_PROTO_SIMPLE && resources->simpleDevBuff != NULL) {
      send->conn.buffs[p] = (char*)resources->simpleDevBuff;
    } else {
      send->conn.buffs[p] = buff;
      buff += p2pBuffSize(comm->cudaArch, comm->buffSizes, p, resources->useCe);
    }
  }
  if (resources->useCe && (size_t)(buff - (char*)remDevMem) > info->p2pBuff.size) {
    WARN("P2P CE buffer size mismatch: sender needs %zu bytes but receiver mapped %zu",
         (size_t)(buff - (char*)remDevMem), info->p2pBuff.size);
    return ncclInvalidUsage;
  }
  send->conn.stepSize = p2pSimpleStepSize(comm->cudaArch, comm->buffSizes, resources->useCe);

  if (resources->useCe) {
    send->conn.tail = &resources->proxyInfo.ceRecvMem->tail;
    send->conn.connFifo = resources->proxyInfo.ceRecvMem->connFifo;
    send->conn.head = &resources->proxyInfo.devShm->sendMem.head;
    // Send SIMPLE buff to proxy, and replace it by local buffer
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgConnect, &send->conn.buffs[NCCL_PROTO_SIMPLE],
                                    sizeof(void*), NULL, 0));
    send->conn.buffs[NCCL_PROTO_SIMPLE] = resources->proxyInfo.ceDevBuff;
  } else {
    send->conn.tail = &remDevMem->tail;
    send->conn.head = &resources->sendDevMem->head;
    send->conn.ptrExchange = &resources->sendDevMem->ptrExchange;
    send->conn.redOpArgExchange = resources->sendDevMem->redOpArgExchange;
  }
  // We must assign the proxyConn's proxyProgress property for proper checking at enqueue-time
  send->proxyConn.proxyProgress = resources->useCe ? p2pTransport.send.proxyProgress : NULL;
  return ncclSuccess;
}

/* Connect/Recv from this peer */
ncclResult_t p2pRecvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                            struct ncclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  struct ncclSendMem* remDevMem = NULL;

  if (resources->useCe) {
    // Attach to peer's SHM segment
    NCCLCHECK(ncclShmImportShareableBuffer(comm, info->rank, &info->desc, (void**)&resources->shm,
                                           (void**)&resources->devShm, &resources->desc));

    recv->conn.tail = &resources->devShm->recvMem.tail;
    recv->conn.head = &resources->devShm->sendMem.head;
  } else {
    NCCLCHECK(p2pMap(comm, &recv->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->p2pBuff,
                     (void**)&remDevMem, &resources->sendMemIpc));
    resources->sendMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));

    struct ncclRecvMem* devMem = resources->recvDevMem;
    recv->conn.tail = &devMem->tail;
    recv->conn.head = &remDevMem->head;
    recv->conn.ptrExchange = &remDevMem->ptrExchange;
    recv->conn.redOpArgExchange = remDevMem->redOpArgExchange;
  }
  recv->conn.stepSize = p2pSimpleStepSize(comm->cudaArch, comm->buffSizes, resources->useCe);

  char* buff = (char*)(resources->recvDevMem + 1);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == NCCL_PROTO_SIMPLE) {
      if (remDevMem == NULL) return ncclInternalError; // We should not use read + memcpy
      /* For P2P Read the SIMPLE buffer is remote (ncclSendMem) */
      recv->conn.buffs[p] = (char*)(remDevMem + 1);
    } else if (p == NCCL_PROTO_SIMPLE && resources->simpleDevBuff != NULL) {
      recv->conn.buffs[p] = (char*)resources->simpleDevBuff;
    } else {
      recv->conn.buffs[p] = buff;
      buff += p2pBuffSize(comm->cudaArch, comm->buffSizes, p, resources->useCe);
    }
  }
  return ncclSuccess;
}

ncclResult_t p2pSendFree(struct ncclComm* comm, struct ncclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  // RCCL: check if the communicator was provided
  struct ncclMemManager* mgr = comm ? comm->memManager : nullptr;
  if (resources) {
    if (ncclCuMemEnable() && !resources->forceLegacyIpc) {
      // cuMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->sendMemIpc, mgr));
        } else {
          NCCLCHECK(ncclCudaFree(resources->sendMemIpc, mgr));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->recvMemIpc, mgr));
        } else {
          NCCLCHECK(ncclCudaFree(resources->recvMemIpc, mgr));
        }
      }

      if (resources->simpleMemIpc) {
        if (resources->simpleMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->simpleMemIpc, mgr));
        } else {
          NCCLCHECK(ncclCudaFree(resources->simpleMemIpc, mgr));
        }
      }
    } else {
      if (resources->sendMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->recvMemIpc));
      if (resources->simpleMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->simpleMemIpc));
    }
    free(resources);
  }
  return ncclSuccess;
}

ncclResult_t p2pRecvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  // RCCL: check if the communicator was provided
  struct ncclMemManager* mgr = comm ? comm->memManager : nullptr;
  if (resources) {
    if (ncclCuMemEnable() && !resources->forceLegacyIpc) {
      // cuMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->sendMemIpc, mgr));
        } else {
          NCCLCHECK(ncclCudaFree(resources->sendMemIpc, mgr));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->recvMemIpc, mgr));
        } else {
          NCCLCHECK(ncclCudaFree(resources->recvMemIpc, mgr));
        }
      }

      if (resources->simpleMemIpc) {
        if (resources->simpleMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->simpleMemIpc, mgr));
        } else {
          NCCLCHECK(ncclCudaFree(resources->simpleMemIpc, mgr));
        }
      }
    } else {
      if (resources->sendMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->recvMemIpc));
      if (resources->simpleMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->simpleMemIpc));
    }
    if (resources->useCe) NCCLCHECK(ncclShmIpcClose(&resources->desc));
    free(resources);
  }
  return ncclSuccess;
}

static ncclResult_t p2pProxyAllocateShareableBuffer(size_t size, int refcount, struct ncclP2pBuff* p2pBuff,
                                                    int peerRank, struct ncclMemManager* memManager,
                                                    bool forceLegacyIpc, bool* actualLegacyIpc,
                                                    bool skipLegacyIpcExport = false, bool cached = false) {
  *actualLegacyIpc = forceLegacyIpc;
  ncclResult_t ret = p2pAllocateShareableBuffer(size, refcount, &p2pBuff->ipcDesc, &p2pBuff->directPtr, peerRank,
                                                memManager, ncclMemOffload, forceLegacyIpc, skipLegacyIpcExport,
                                                cached);
  if (ret != ncclSuccess && forceLegacyIpc && ncclCuMemEnable()) {
    WARN("Legacy IPC allocation failed for P2P CE staging; falling back to cuMem/VMM");
    memset(&p2pBuff->ipcDesc, 0, sizeof(p2pBuff->ipcDesc));
    p2pBuff->directPtr = nullptr;
    ret = p2pAllocateShareableBuffer(size, refcount, &p2pBuff->ipcDesc, &p2pBuff->directPtr, peerRank, memManager,
                                     ncclMemOffload, /*forceLegacyIpc=*/false, skipLegacyIpcExport, cached);
    if (ret == ncclSuccess) *actualLegacyIpc = false;
  }
  return ret;
}

static ncclResult_t p2pSendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (reqSize != sizeof(struct ncclP2pRequest)) return ncclInternalError;
  struct ncclP2pRequest* req = (struct ncclP2pRequest*)reqBuff;
  if (req->useCe) {
    // CE memcpy support
    struct p2pShmProxyInfo* proxyInfo;
    size_t shmSize;

    if (respSize != sizeof(struct p2pShmProxyInfo)) return ncclInternalError;
    NCCLCHECK(ncclCalloc(&proxyInfo, 1));
    connection->transportResources = proxyInfo;
    connection->needsProxyProgress = 1;

    size_t ceBufferSize = p2pBuffSize(proxyState->cudaArch, proxyState->buffSizes, NCCL_PROTO_SIMPLE, true);
#if defined(HIP_UNCACHED_MEMORY)
    NCCLCHECK(ncclCudaCalloc(&proxyInfo->ceDevBuff, ceBufferSize, proxyState->memManager, ncclMemPersist,
                             hipDeviceMallocUncached));
#else
    NCCLCHECK(ncclCudaCalloc(&proxyInfo->ceDevBuff, ceBufferSize, proxyState->memManager, ncclMemPersist,
                             hipDeviceMallocFinegrained));
#endif

    // Create a SHM segment for the peer to attach to
    shmSize = sizeof(struct ncclSendMem) + sizeof(struct ncclRecvMem);
    NCCLCHECK(ncclShmAllocateShareableBuffer(shmSize, !proxyState->cuMemHostEnabled, &proxyInfo->desc,
                                             (void**)&proxyInfo->shm, (void**)&proxyInfo->devShm));

    NCCLCHECK(ncclCudaHostCalloc(&proxyInfo->ceRecvMem, 1));
    memcpy(respBuff, proxyInfo, sizeof(struct p2pShmProxyInfo));
  } else {
    int size = req->size;
    if (respSize != sizeof(struct ncclP2pBuff)) return ncclInternalError;
    struct ncclP2pBuff* p2pBuff = (struct ncclP2pBuff*)respBuff;
    bool actualLegacyIpc;
    NCCLCHECK(p2pProxyAllocateShareableBuffer(size, req->refcount, p2pBuff, req->peerRank, proxyState->memManager,
                                              req->forceLegacyIpc, &actualLegacyIpc, req->directMap));
    p2pBuff->size = size;
    p2pBuff->forceLegacyIpc = actualLegacyIpc;
    connection->p2pForceLegacyIpc = actualLegacyIpc;
    if (ncclCuMemEnable() && !actualLegacyIpc) {
      // cuMem API support
      struct p2pCuMemProxyInfo* proxyInfo;
      NCCLCHECK(ncclCalloc(&proxyInfo, 1));
      memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
      connection->transportResources = proxyInfo;
    } else {
      connection->transportResources = p2pBuff->directPtr;
    }
  }
  *done = 1;
  return ncclSuccess;
}

static void p2pProxyFreeBuff(struct ncclP2pBuff* buff, bool forceLegacyIpc, struct ncclMemManager* mgr) {
  if (buff->directPtr == nullptr) return;
  if (ncclCuMemEnable() && !forceLegacyIpc) {
    ncclP2pFreeShareableBuffer(&buff->ipcDesc);
    ncclCudaFree(buff->directPtr, mgr);
  } else {
    // Do not check return code as CUDA may have already shut down
    ncclCudaFree(buff->directPtr, mgr, /*numSegments=*/1, /*forceLegacy=*/forceLegacyIpc);
  }
}

static ncclResult_t p2pRecvProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct ncclP2pRequest* req = (struct ncclP2pRequest*)reqBuff;
  if (reqSize != sizeof(struct ncclP2pRequest)) return ncclInternalError;
  int size = req->size;
  const bool splitSimple = req->simpleSize > 0;
  if (splitSimple) {
    if (respSize != sizeof(struct p2pRecvProxyResp)) return ncclInternalError;
  } else {
    if (respSize != sizeof(struct ncclP2pBuff)) return ncclInternalError;
  }
  struct ncclP2pBuff* p2pBuff = splitSimple ? &((struct p2pRecvProxyResp*)respBuff)->p2pBuff
                                            : (struct ncclP2pBuff*)respBuff;
  // Allocated before the device buffers so that no failure can leave them untracked.
  struct p2pCuMemProxyInfo* splitInfo = nullptr;
  if (splitSimple) NCCLCHECK(ncclCalloc(&splitInfo, 1));
  bool actualLegacyIpc;
  ncclResult_t ret = p2pProxyAllocateShareableBuffer(size, req->refcount, p2pBuff, req->peerRank,
                                                     proxyState->memManager, req->forceLegacyIpc, &actualLegacyIpc,
                                                     req->directMap);
  if (ret != ncclSuccess) {
    free(splitInfo);
    return ret;
  }
  p2pBuff->size = size;
  p2pBuff->forceLegacyIpc = actualLegacyIpc;
  connection->p2pForceLegacyIpc = actualLegacyIpc;
  connection->p2pSplitSimple = splitSimple ? 1 : 0;

  if (splitSimple) {
    struct ncclP2pBuff* simpleBuff = &((struct p2pRecvProxyResp*)respBuff)->simpleBuff;
    memset(simpleBuff, 0, sizeof(*simpleBuff));
    bool simpleLegacyIpc;
    ret = p2pProxyAllocateShareableBuffer(req->simpleSize, req->refcount, simpleBuff, req->peerRank,
                                          proxyState->memManager, actualLegacyIpc, &simpleLegacyIpc, req->directMap,
                                          /*cached=*/true);
    if (ret != ncclSuccess) {
      if (ncclCuMemEnable() && !actualLegacyIpc) p2pReleaseRetainedHandles(&p2pBuff->ipcDesc, req->refcount);
      p2pProxyFreeBuff(p2pBuff, actualLegacyIpc, proxyState->memManager);
      connection->p2pSplitSimple = 0;
      free(splitInfo);
      return ret;
    }
    simpleBuff->size = req->simpleSize;
    simpleBuff->forceLegacyIpc = simpleLegacyIpc;
    splitInfo->p2pBuff = *p2pBuff;
    splitInfo->simpleBuff = *simpleBuff;
    connection->transportResources = splitInfo;
  } else if (ncclCuMemEnable() && !actualLegacyIpc) {
    // cuMem API support
    struct p2pCuMemProxyInfo* proxyInfo;
    NCCLCHECK(ncclCalloc(&proxyInfo, 1));
    memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
    connection->transportResources = proxyInfo;
  } else {
    connection->transportResources = p2pBuff->directPtr;
  }
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t p2pSendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                        void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;

  if (reqSize != sizeof(void*)) return ncclInternalError;
  proxyInfo->recvFifo = *((char**)reqBuff);

  // Per-connection CE proxy streams stall SDMA completions cross-process (AICOMRCCL-4050),
  // so every CE connection of this proxy thread runs its copies on one shared non-blocking
  // stream, created lazily and torn down when the last connection goes away.
  if (proxyState->p2pCeStreamRefs == 0) {
    CUDACHECK(cudaStreamCreateWithFlags(&proxyState->p2pCeStream, cudaStreamNonBlocking));
  }
  proxyState->p2pCeStreamRefs++;
  proxyInfo->stream = proxyState->p2pCeStream;
  for (int i = 0; i < NCCL_STEPS; i++) {
    CUDACHECK(cudaEventCreate(proxyInfo->events + i));
  }
  connection->proxyAppendPtr = &connection->proxyAppend;
  return ncclSuccess;
}

static ncclResult_t p2pDeregisterMemHandle(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                           struct ncclIpcImpInfo* ipcInfo) {
  if (ipcInfo->legacyIpcCap) {
    CUDACHECK(cudaIpcCloseMemHandle((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset)));
  } else {
    if (connection->sameProcess) {
      NCCLCHECK(ncclCuMemFreeAddr((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset), proxyState->memManager,
                                  ipcInfo->numSegments));
    } else {
      NCCLCHECK(ncclCudaFree((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset), nullptr, ipcInfo->numSegments));
    }
  }
  return ncclSuccess;
}

static ncclResult_t p2pSendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  ncclResult_t ret = ncclSuccess;
  while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
    struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
    p2pDeregisterMemHandle(connection, proxyState, (struct ncclIpcImpInfo*)memHandle->handle);
    free(memHandle->handle);
    free(memHandle);
  }

  // CE memcpy support
  if (connection->needsProxyProgress) {
    struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      NCCLCHECK(ncclShmIpcClose(&proxyInfo->desc));
      NCCLCHECK(ncclCudaHostFree(proxyInfo->ceRecvMem));
      NCCLCHECK(ncclCudaFree(proxyInfo->ceDevBuff, proxyState->memManager));
      if (proxyInfo->stream != nullptr) {
        if (proxyState->p2pCeStreamRefs <= 0 || proxyInfo->stream != proxyState->p2pCeStream) {
          WARN("P2P CE shared stream state mismatch: refs=%d proxy stream=%p connection stream=%p",
               proxyState->p2pCeStreamRefs, proxyState->p2pCeStream, proxyInfo->stream);
          ret = ncclInternalError;
        } else if (--proxyState->p2pCeStreamRefs == 0) {
          CUDACHECK(cudaStreamDestroy(proxyState->p2pCeStream));
          proxyState->p2pCeStream = nullptr;
        }
      }
      for (int i = 0; i < NCCL_STEPS; i++) {
        if (proxyInfo->events[i] != nullptr) CUDACHECK(cudaEventDestroy(proxyInfo->events[i]));
      }
      free(proxyInfo);
    }
  } else {
    if (ncclCuMemEnable() && !connection->p2pForceLegacyIpc) {
      // cuMem API support
      struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
      if (proxyInfo) {
        struct ncclP2pBuff* p2pBuff = &proxyInfo->p2pBuff;
        ncclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
        ncclCudaFree(p2pBuff->directPtr, proxyState->memManager);
        free(proxyInfo);
      }
    } else {
      // Do not check return code as CUDA may have already shut down
      ncclCudaFree(connection->transportResources, proxyState->memManager, /*numSegments=*/1,
                   /*forceLegacy=*/connection->p2pForceLegacyIpc);
    }
  }
  return ret;
}

static ncclResult_t p2pRecvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
    struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
    p2pDeregisterMemHandle(connection, proxyState, (struct ncclIpcImpInfo*)memHandle->handle);
    free(memHandle->handle);
    free(memHandle);
  }

  if (connection->p2pSplitSimple) {
    struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      p2pProxyFreeBuff(&proxyInfo->p2pBuff, connection->p2pForceLegacyIpc, proxyState->memManager);
      if (proxyInfo->simpleBuff.size > 0) {
        p2pProxyFreeBuff(&proxyInfo->simpleBuff, proxyInfo->simpleBuff.forceLegacyIpc, proxyState->memManager);
      }
      free(proxyInfo);
    }
  } else if (ncclCuMemEnable() && !connection->p2pForceLegacyIpc) {
    struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      p2pProxyFreeBuff(&proxyInfo->p2pBuff, /*forceLegacyIpc=*/false, proxyState->memManager);
      free(proxyInfo);
    }
  } else {
    // Do not check return code as CUDA may have already shut down
    ncclCudaFree(connection->transportResources, proxyState->memManager, /*numSegments=*/1,
                 /*forceLegacy=*/connection->p2pForceLegacyIpc);
  }
  return ncclSuccess;
}

// CE memcpy support
static ncclResult_t p2pSendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*)(sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int stepSize = p2pSimpleStepSize(proxyState->cudaArch, proxyState->buffSizes, true);
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*)(sub->connection->transportResources);
      if (p != NCCL_PROTO_SIMPLE) { // Only Simple uses cudaMemcpy
        resources->step = sub->base + sub->nsteps;
        args->done++;
        continue;
      }
      if (sub->transmitted < sub->done + NCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
        volatile struct ncclConnFifo* connFifo = resources->ceRecvMem->connFifo;
        volatile uint64_t* recvTail = &resources->ceRecvMem->tail;
        // Check GPU has sent everything
        if ((*recvTail > sub->base + sub->transmitted)) {
          int size = connFifo[buffSlot].size;
          CUDACHECK(cudaMemcpyAsync(resources->recvFifo + buffSlot * stepSize,
                                    resources->ceDevBuff + buffSlot * stepSize, size, cudaMemcpyDeviceToDevice,
                                    resources->stream));
          CUDACHECK(cudaEventRecord(resources->events[buffSlot], resources->stream));
          sub->transmitted += args->sliceSteps;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        cudaError_t res = CUDACLEARERROR(cudaEventQuery(resources->events[buffSlot]));
        if (res != cudaErrorNotReady) CUDACHECK(res);
        if (res == cudaSuccess) {
          sub->done += args->sliceSteps;
          // Notify SHM
          resources->shm->recvMem.tail = sub->base + sub->done;
        }
        if (sub->done == sub->nsteps) {
          resources->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = ncclProxyOpNone;
    }
  }
  return ncclSuccess;
}

// RCCL: false when the properties query fails; callers then leave the buffer unregistered for this peer.
static bool p2pShareableHandleType(CUmemGenericAllocationHandle handle, CUmemAllocationHandleType* type) {
  CUmemAllocationProp prop = {};
  if (CUPFN(cuMemGetAllocationPropertiesFromHandle(&prop, handle)) != CUDA_SUCCESS) {
    // RCCL: HIP keeps the failed query as the thread's last error
    (void)cudaGetLastError();
    return false;
  }
  *type = rcclShareableHandleType(prop);
  return true;
}

// RCCL: exports a POSIX fd for the proxy and closes it again on every path; the caller keeps the handle.
static ncclResult_t p2pQueryPosixFd(ncclComm* comm, ncclProxyConnector* proxyConn, CUmemGenericAllocationHandle handle,
                                    ncclIpcFd* impFd) {
  ncclResult_t ret = ncclSuccess;
  ncclIpcFd expFd = NCCL_INVALID_IPC_FD;
  CUCHECKGOTO(cuMemExportToShareableHandle(&expFd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0), ret, exit);
  NCCLCHECKGOTO(ncclProxyClientQueryFdBlocking(comm, proxyConn, expFd, impFd), ret, exit);
exit:
  if (expFd != NCCL_INVALID_IPC_FD && ncclIpcFdClose(expFd) != 0 && ret == ncclSuccess) {
    WARN("Call to close failed: %s", strerror(errno));
    ret = ncclSystemError;
  }
  return ret;
}

// RCCL: a POSIX fd only travels over the proxy's local socket.
static bool p2pPeerSharesHost(struct ncclComm* comm, int peerRank) {
  return comm->peerInfo[peerRank].hostHash == comm->peerInfo[comm->rank].hostHash;
}

ncclResult_t ipcHandleMultiSegmentRegistration(CUdeviceptr userBuff, size_t userBuffSize, ncclComm* comm,
                                               struct ncclProxyConnector* proxyConn, size_t* totalMappedBufferSize,
                                               int* numSegments, struct p2pIpcExpInfo** ipcInfos) {
  ncclResult_t ret = ncclSuccess;
  *totalMappedBufferSize = 0;
  *numSegments = 0;
  CUdeviceptr userBuffStart = userBuff;
  CUdeviceptr userBuffEnd = (CUdeviceptr)((char*)userBuffStart + userBuffSize);
  CUdeviceptr mappedPtrEnd = userBuffStart;
  CUdeviceptr tmpBase;
  size_t tmpBaseSize;
  CUmemGenericAllocationHandle* segmentHandles = nullptr;
  ncclIpcFd* expFds = nullptr;
  ncclIpcFd* impFds = nullptr;
  ncclIpcFd* posixExpFds = nullptr;
  ncclIpcFd* posixImpFds = nullptr;
  int capacity = 2;
  const bool peerSharesHost = p2pPeerSharesHost(comm, proxyConn->rank);
  *ipcInfos = nullptr;
  // Minimum of two segments in this codepath
  NCCLCHECK(ncclCalloc(ipcInfos, capacity));
  // RCCL: segments pick their own handle type, so any of them may need an fd.
  NCCLCHECKGOTO(ncclCalloc(&expFds, capacity), ret, fail);
  for (int idx = 0; idx < capacity; idx++) {
    expFds[idx] = NCCL_INVALID_IPC_FD;
  }
  NCCLCHECKGOTO(ncclCalloc(&segmentHandles, capacity), ret, fail);

  while (mappedPtrEnd < userBuffEnd) {
    int segment = *numSegments;
    if (segment == capacity) {
      capacity = capacity * 2;
      NCCLCHECKGOTO(ncclRealloc(ipcInfos, segment, capacity), ret, fail);
      NCCLCHECKGOTO(ncclRealloc(&expFds, segment, capacity), ret, fail);
      for (int idx = segment; idx < capacity; idx++) {
        expFds[idx] = NCCL_INVALID_IPC_FD;
      }
      NCCLCHECKGOTO(ncclRealloc(&segmentHandles, segment, capacity), ret, fail);
    }
    struct p2pIpcExpInfo* ipcInfo = *ipcInfos + segment;
    CUCHECKGOTO(cuMemGetAddressRange(&tmpBase, &tmpBaseSize, mappedPtrEnd), ret, fail);
    ipcInfo->size = tmpBaseSize;
    CUCHECKGOTO(cuMemRetainAllocationHandle(&segmentHandles[segment], (void*)tmpBase), ret, fail);
    // Increment numSegments here so that retained handles are released if exporting a segment fails
    *numSegments = *numSegments + 1;
    if (*numSegments > NCCL_P2P_MAX_PHYSICAL_SEGMENTS) {
      INFO(NCCL_REG,
           "Number of segments exceeded maximum number of supported physical segments for p2p (%d). Skipping "
           "multi-segment registration.",
           NCCL_P2P_MAX_PHYSICAL_SEGMENTS);
      ret = ncclInternalError;
      goto fail;
    }
    if (proxyConn->sameProcess) {
      memcpy(&ipcInfo->ipcDesc.memHandle, &segmentHandles[segment], sizeof(CUmemGenericAllocationHandle));
    } else {
      if (!p2pShareableHandleType(segmentHandles[segment], &ipcInfo->handleType)) {
        INFO(NCCL_REG, "Multi-segment IPC: cannot query the handle types of segment %d; skipping registration",
             segment);
        goto fail;
      }
      if (ipcInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        if (!peerSharesHost) {
          // Same as a failed single-segment export: leave the buffer unregistered for this peer.
          INFO(NCCL_REG, "Multi-segment IPC: segment %d is POSIX fd only and peer rank %d is on another host; "
                         "skipping registration", segment, proxyConn->rank);
          goto fail;
        }
        CUCHECKGOTO(cuMemExportToShareableHandle(&expFds[segment], segmentHandles[segment],
                                                 CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                    ret, fail);
      } else {
        CUCHECKGOTO(cuMemExportToShareableHandle(&ipcInfo->ipcDesc.cuDesc.handle, segmentHandles[segment],
                                                 ipcInfo->handleType, 0),
                    ret, fail);
      }
    }

    *totalMappedBufferSize += tmpBaseSize;
    mappedPtrEnd = (CUdeviceptr)((char*)tmpBase + tmpBaseSize);
  }

  NCCLCHECKGOTO(ncclCalloc(&impFds, *numSegments), ret, fail);
  if (!proxyConn->sameProcess) {
    // RCCL: query only the POSIX segments' fds, in one batch, then scatter the imported fds back by segment.
    int numPosix = 0;
    NCCLCHECKGOTO(ncclCalloc(&posixExpFds, *numSegments), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&posixImpFds, *numSegments), ret, fail);
    for (int segment = 0; segment < *numSegments; segment++) {
      if ((*ipcInfos)[segment].handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        posixExpFds[numPosix++] = expFds[segment];
      }
    }
    // RCCL: on failure the fds already returned live in the proxy process and cannot be closed from here.
    if (numPosix > 0) {
      NCCLCHECKGOTO(ncclProxyClientBatchQueryFdBlocking(comm, proxyConn, posixExpFds, posixImpFds, numPosix), ret,
                    fail);
    }
    for (int segment = 0, idx = 0; segment < *numSegments; segment++) {
      if ((*ipcInfos)[segment].handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        impFds[segment] = posixImpFds[idx++];
      }
    }
  }
  for (int segment = 0; segment < *numSegments; segment++) {
    struct p2pIpcExpInfo* ipcInfo = *ipcInfos + segment;
    if (!proxyConn->sameProcess && ipcInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      ipcInfo->impFd = impFds[segment];
      ncclIpcFdClose(expFds[segment]);
      expFds[segment] = NCCL_INVALID_IPC_FD;
    }
    CUCHECKGOTO(cuMemRelease(segmentHandles[segment]), ret, fail);
  }

  TRACE(NCCL_REG, "Populated multi-segment IPC infos. totalMappedBufferSize : %zu, Num segments : %d",
        *totalMappedBufferSize, *numSegments);

exit:
  free(expFds);
  free(impFds);
  free(posixExpFds);
  free(posixImpFds);
  free(segmentHandles);
  return ret;
fail:
  if (ipcInfos && *ipcInfos) {
    free(*ipcInfos);
    *ipcInfos = nullptr;
  }
  for (int segment = 0; segment < *numSegments; segment++) {
    if (expFds != nullptr && expFds[segment] != NCCL_INVALID_IPC_FD) {
      ncclIpcFdClose(expFds[segment]);
      expFds[segment] = NCCL_INVALID_IPC_FD;
    }
    CUCHECKIGNORE(cuMemRelease(segmentHandles[segment]));
  }
  goto exit;
}

static ncclResult_t ipcRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers,
                                      ncclIpcRegType type, struct ncclReg* regRecord, int* regBufFlag,
                                      uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut, bool* isLegacyIpc) {
  ncclResult_t ret = ncclSuccess;
  struct p2pIpcExpInfo* ipcInfo = nullptr;
  struct ncclIpcRegInfo* newInfo = NULL;
  uintptr_t* peerRmtAddrs = NULL;
  int legacyIpcCap = 0;
  size_t baseSize = 0;
  size_t totalMappedSize = 0;
  void* baseAddr = NULL;
  bool needUpdate = false;
  // For cross-clique P2P, use peerRank as index and nRanks for array size
  int ipcIndexSize = comm->p2pCrossClique ? comm->nRanks : comm->localRanks;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (isLegacyIpc) *isLegacyIpc = false;
  if (regRecord && type != NCCL_IPC_COLLECTIVE && nPeers != 1) {
    WARN("P2P IPC registration expected 1 peer, got %d", nPeers);
    ret = ncclInternalError;
    goto fail;
  }
  if (regRecord) {
    // buffer was registered by users, we need to start to register or reuse it
    int peerIndex = -1;

    // Allocate or resize ipcInfos array if needed
    if (regRecord->ipcInfos == NULL || regRecord->ipcInfosSize < ipcIndexSize) {
      NCCLCHECKGOTO(ncclRealloc(&regRecord->ipcInfos, regRecord->ipcInfosSize, ipcIndexSize), ret, fail);
      regRecord->ipcInfosSize = ipcIndexSize;
    }

    for (int p = 0; p < nPeers; p++) {
      int peerRank = peerRanks[p];
      if (peerRank < 0 || peerRank >= comm->nRanks) {
        WARN("rank %d invalid IPC peerRank %d nRanks %d", comm->rank, peerRank, comm->nRanks);
        ret = ncclInternalError;
        goto fail;
      }
      // For cross-clique P2P, use peerRank directly to avoid localRank conflicts between cliques
      peerIndex = comm->p2pCrossClique ? peerRank : comm->rankToLocalRank[peerRank];
      if (peerIndex < 0 || peerIndex >= ipcIndexSize) {
        WARN("rank %d invalid IPC peerIndex %d for peerRank %d ipcIndexSize %d ipcInfosSize %d p2pCrossClique %d",
             comm->rank, peerIndex, peerRank, ipcIndexSize, regRecord->ipcInfosSize, comm->p2pCrossClique);
        ret = ncclInternalError;
        goto fail;
      }
      if (regRecord->ipcInfos[peerIndex]) {
        // We already have IPC info for this peer, no need to register it, we can reuse it
        *regBufFlag = 1;
        if (regRecord->regIpcAddrs.devPeerRmtAddrsStale) needUpdate = true;
        if (isLegacyIpc) *isLegacyIpc = regRecord->ipcInfos[peerIndex]->impInfo.legacyIpcCap;
        INFO(NCCL_REG,
             "rank %d - IPC reuse buffer %p size %zu (baseAddr %p size %zu numSegments %d) to peer %d regAddr %p",
             comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr,
             regRecord->ipcInfos[peerIndex]->impInfo.numSegments, peerRank,
             regRecord->ipcInfos[peerIndex]->impInfo.rmtRegAddr);
      } else {
        // Register buffer with peerLocalRank
        struct ncclProxyConnector* proxyConn = NULL;
        int numSegments = 1;
        bool multiSegment = false;

        // Register the whole record, not just the segment under userbuff, so a
        // later reuse of this import for a different segment stays in bounds.
        void* regBeg = (void*)regRecord->begAddr;
        size_t regSize = (size_t)(regRecord->endAddr - regRecord->begAddr);

        if (baseAddr == NULL) {
          CUCHECKGOTO(cuMemGetAddressRange((CUdeviceptr*)&baseAddr, &baseSize, (CUdeviceptr)regBeg), ret, fail);
#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
          CUCHECKGOTO(cuPointerGetAttribute((void*)&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                                            (CUdeviceptr)baseAddr),
                      ret, fail);
#else
          // Legacy CUDA IPC support
          if (ncclParamLegacyCudaRegister()) {
            legacyIpcCap = 1;
          }
#endif
        }

        if ((uint64_t)baseAddr + baseSize < (uint64_t)regBeg + regSize) multiSegment = true;
        if (multiSegment && (!ncclCuMemEnable() || !ncclParamMultiSegmentRegister())) goto exit;

        if (!multiSegment) {
          NCCLCHECKGOTO(ncclCalloc(&ipcInfo, 1), ret, fail);
          totalMappedSize = baseSize;
        }

        if (comm->gproxyConn[peerRank].initialized == false) {
          NCCLCHECKGOTO(ncclProxyConnect(comm, TRANSPORT_P2P, 1, peerRank, &comm->gproxyConn[peerRank]), ret, fail);
        }
        proxyConn = &comm->gproxyConn[peerRank];

        // Get the mem handle for that buffer. It may have been allocated through cudaMalloc in which case we'll
        // get the CUDA legacy mem handle, or through cuMem*.
        if (ncclCuMemEnable()) {
#if ROCM_VERSION >= 70000
          if (multiSegment) {
            NCCLCHECKGOTO(ipcHandleMultiSegmentRegistration((CUdeviceptr)regBeg, regSize, comm, proxyConn,
                                                            &totalMappedSize, &numSegments, &ipcInfo),
                          ret, fail);
            // RCCL: no infos without an error means this peer cannot import a segment; stay unregistered.
            if (ipcInfo == nullptr) goto fail;
          } else {
            CUmemGenericAllocationHandle handle;
            if (CUPROBE(cuMemRetainAllocationHandle(&handle, baseAddr)) != CUDA_SUCCESS) {
              // RCCL: HIP keeps this expected failure for a cudaMalloc buffer as the thread's last error
              (void)cudaGetLastError();
              // if cuMem* export fails, retry legacy export
              if (comm->directMode || !ncclParamLegacyCudaRegister()) goto fail;
              if (cudaError_t err = cudaIpcGetMemHandle(&ipcInfo->ipcDesc.devIpc, baseAddr); err != cudaSuccess) {
                (void)cudaGetLastError();
                INFO(NCCL_REG, "IPC: cudaIpcGetMemHandle of buffer %p failed: %s; leaving it unregistered", userbuff,
                     cudaGetErrorString(err));
                goto fail;
              }
              ipcInfo->legacyIpcCap = true;
              if (isLegacyIpc) *isLegacyIpc = true;
            } else {
              ipcInfo->legacyIpcCap = false;
              if (isLegacyIpc) *isLegacyIpc = false;
              // cuMem* export to file descriptor or fabric handle
              if (proxyConn->sameProcess) {
                memcpy(&ipcInfo->ipcDesc.memHandle, &handle, sizeof(CUmemGenericAllocationHandle));
              } else {
                if (!p2pShareableHandleType(handle, &ipcInfo->handleType)) {
                  INFO(NCCL_REG, "IPC: cannot query the handle types of buffer %p; skipping", userbuff);
                  CUCHECKGOTO(cuMemRelease(handle), ret, fail);
                  goto fail;
                }
                if (ipcInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
                  if (!p2pPeerSharesHost(comm, peerRank)) {
                    // RCCL: same as a failed export below: leave the buffer unregistered for this peer.
                    INFO(NCCL_REG, "IPC: buffer %p is POSIX fd only and peer rank %d is on another host; skipping",
                         userbuff, peerRank);
                    CUCHECKGOTO(cuMemRelease(handle), ret, fail);
                    goto fail;
                  }
                  ret = p2pQueryPosixFd(comm, proxyConn, handle, &ipcInfo->impFd);
                  if (ret != ncclSuccess) {
                    CUCHECKIGNORE(cuMemRelease(handle));
                    goto fail;
                  }
                } else {
                  // Allow this to silently fail for cases where the user buff cannot be registered
                  if (CUPFN(cuMemExportToShareableHandle(&ipcInfo->ipcDesc.cuDesc.handle, handle,
                                                         ipcInfo->handleType, 0)) != CUDA_SUCCESS) {
                    // RCCL: HIP keeps the failed export as the thread's last error
                    (void)cudaGetLastError();
                    CUCHECKGOTO(cuMemRelease(handle), ret, fail);
                    goto fail;
                  }
                }
              }
              CUCHECKGOTO(cuMemRelease(handle), ret, fail);
            }
          }
#endif
        } else if (legacyIpcCap) {
          // legacy export
          if (comm->directMode || !ncclParamLegacyCudaRegister()) goto fail;
          // The export fails in some IPC modes (see rcclCanExportP2pBuffer); leave the buffer unregistered.
          if (cudaError_t err = cudaIpcGetMemHandle(&ipcInfo->ipcDesc.devIpc, baseAddr); err != cudaSuccess) {
            (void)cudaGetLastError();
            INFO(NCCL_REG, "IPC: cudaIpcGetMemHandle of buffer %p failed: %s; leaving it unregistered", userbuff,
                 cudaGetErrorString(err));
            goto fail;
          }
          ipcInfo->legacyIpcCap = true;
          if (isLegacyIpc) *isLegacyIpc = true;
        } else {
          // nothing works, just return
          goto fail;
        }

        void* rmtRegAddr = NULL;
        if (!multiSegment) {
          ipcInfo->size = totalMappedSize;
        }
        ipcInfo->offset = regRecord->begAddr - (uintptr_t)baseAddr;
        // Allocate the bookkeeping before the proxy imports the buffer: a failure after the import
        // would leave the peer's mapping with no record to deregister it.
        if (regRecord->regIpcAddrs.hostPeerRmtAddrs == NULL) {
          NCCLCHECKGOTO(ncclCalloc(&regRecord->regIpcAddrs.hostPeerRmtAddrs, ipcIndexSize), ret, fail);
        }
        NCCLCHECKGOTO(ncclCalloc(&newInfo, 1), ret, fail);
        // Now ipcInfo contains all necessary registration info. Start to register buffer on proxy side
        // and get the remote register address back.
        if (proxyConn) {
          INFO(NCCL_REG,
               "rank %d - IPC registering buffer %p size %zu (baseAddr %p totalSize %zu numSegments %d) to peer %d",
               comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, totalMappedSize, numSegments, peerRank);
          NCCLCHECKGOTO(ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgRegister, ipcInfo,
                                              sizeof(p2pIpcExpInfo) * numSegments, &rmtRegAddr, sizeof(void*)),
                        ret, fail);
        }
        if (rmtRegAddr) {
          if (regRecord->ipcInfos[peerIndex] != NULL) {
            WARN("IPC registration already exists for peerRank %d peerIndex %d", peerRank, peerIndex);
            ret = ncclInternalError;
            goto fail;
          }
          regRecord->state |= IPC_REG_COMPLETE;
          newInfo->peerRank = peerRank;
          newInfo->baseAddr = baseAddr;
          newInfo->impInfo.rmtRegAddr = rmtRegAddr;
          newInfo->impInfo.offset = ipcInfo->offset;
          newInfo->impInfo.legacyIpcCap = ipcInfo->legacyIpcCap;
          newInfo->impInfo.numSegments = numSegments;
          newInfo->ipcProxyconn = proxyConn;
          regRecord->ipcInfos[peerIndex] = newInfo;
          newInfo = NULL; // owned by regRecord from here on
          regRecord->regIpcAddrs.hostPeerRmtAddrs[peerIndex] = (uintptr_t)rmtRegAddr;
          regRecord->regIpcAddrs.devPeerRmtAddrsStale = true;
          needUpdate = true;
          *regBufFlag = 1;
          INFO(NCCL_REG,
               "rank %d - IPC register buffer %p size %zu (baseAddr %p totalSize %zu numSegments %d) to peer %d "
               "regAddr %p offsetOut %ld",
               comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, totalMappedSize, numSegments, peerRank,
               rmtRegAddr, (uintptr_t)userbuff - regRecord->begAddr);
        }
        free(newInfo);
        newInfo = NULL;
        free(ipcInfo);
        ipcInfo = nullptr;
      }
    }

    if (*regBufFlag) {
      if (needUpdate) {
        cudaStream_t hostStream, deviceStream;
        NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream),
                      ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream),
                      ret, fail);
        if (regRecord->regIpcAddrs.devPeerRmtAddrs == NULL) {
          NCCLCHECKGOTO(ncclCudaCallocAsync(&regRecord->regIpcAddrs.devPeerRmtAddrs, ipcIndexSize, hostStream,
                                            comm->memManager),
                        ret, fail);
        }
        NCCLCHECKGOTO(ncclCudaMemcpyAsync(regRecord->regIpcAddrs.devPeerRmtAddrs,
                                          regRecord->regIpcAddrs.hostPeerRmtAddrs, ipcIndexSize, hostStream),
                      ret, fail);
        NCCLCHECKGOTO(ncclStreamWaitStream(deviceStream, hostStream, comm->sharedRes->scratchEvent), ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->hostStream, /*concurrent=*/false),
                      ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->deviceStream, /*concurrent=*/false),
                      ret, fail);
        regRecord->regIpcAddrs.devPeerRmtAddrsStale = false;
      }
      if (type == NCCL_IPC_COLLECTIVE) {
        // for collective, store registered remote buffers into dev memory for future reference
        peerRmtAddrs = regRecord->regIpcAddrs.devPeerRmtAddrs;
      } else {
        // p2p always returns remote addr here since remote buffer addr is passed in ncclDevWorkP2p struct
        peerRmtAddrs = (uintptr_t*)regRecord->regIpcAddrs.hostPeerRmtAddrs[peerIndex];
      }
      *offsetOut = (uintptr_t)userbuff - regRecord->begAddr;
      *peerRmtAddrsOut = peerRmtAddrs;
    }
  }
exit:
  free(ipcInfo);
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  free(newInfo);
  INFO(NCCL_REG, "rank %d failed to IPC register userbuff %p buffSize %ld nPeers %d isLegacyIpc %d", comm->rank,
       userbuff, buffSize, nPeers, isLegacyIpc ? *isLegacyIpc : -1);
  goto exit;
}

ncclResult_t ncclIpcLocalRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks,
                                        int nPeers, ncclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut,
                                        uintptr_t** peerRmtAddrsOut) {
  ncclResult_t ret = ncclSuccess;
  struct ncclReg* regRecord = NULL;
  bool isValid = false;
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    NCCLCHECKGOTO(ncclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      NCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag,
                                      offsetOut, peerRmtAddrsOut, NULL),
                    ret, fail);
    }
  }

exit:
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

struct ncclIpcCleanupCallback {
  struct ncclCommCallback base;
  struct ncclComm* comm;
  struct ncclReg* reg;
};

static ncclResult_t cleanupIpc(struct ncclComm* comm, struct ncclCommCallback* cb) {
  struct ncclIpcCleanupCallback* obj = (struct ncclIpcCleanupCallback*)cb;
  NCCLCHECK(ncclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return ncclSuccess;
}

ncclResult_t ncclIpcGraphRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks,
                                        int nPeers, ncclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut,
                                        uintptr_t** peerRmtAddrsOut, void* cleanupQueuePtr, int* nCleanupQueueElts) {
  ncclResult_t ret = ncclSuccess;
  void* baseAddr = nullptr;
  size_t baseSize = 0;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue =
    reinterpret_cast<struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>*>(cleanupQueuePtr);
  bool isLegacyIpc = false;
  struct ncclReg* regRecord = NULL;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&baseAddr, &baseSize, NULL),
                  ret, fail);
    NCCLCHECKGOTO(ncclCommGraphRegister(comm, baseAddr, baseSize, (void**)&regRecord), ret, fail);
    NCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag, offsetOut,
                                    peerRmtAddrsOut, &isLegacyIpc),
                  ret, fail);
    if (*regBufFlag) {
      struct ncclIpcCleanupCallback* record;
      NCCLCHECKGOTO(ncclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupIpc;
      record->comm = comm;
      record->reg = regRecord;
      if (isLegacyIpc) {
        ncclIntruQueueEnqueue(&comm->legacyRegCleanupQueue, (struct ncclCommCallback*)record);
      } else {
        ncclIntruQueueEnqueue(cleanupQueue, (struct ncclCommCallback*)record);
        if (nCleanupQueueElts) *nCleanupQueueElts += 1;
      }
    } else {
      NCCLCHECKGOTO(ncclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }

exit:
  // coverity[leaked_storage:FALSE] => normally, addrsRecord is added to the cleanupQueue
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

ncclResult_t ncclIpcDeregBuffer(struct ncclComm* comm, struct ncclIpcRegInfo* regInfo) {
  NCCLCHECK(ncclProxyCallBlocking(comm, regInfo->ipcProxyconn, ncclProxyMsgDeregister, &regInfo->impInfo,
                                  sizeof(struct ncclIpcImpInfo), NULL, 0));
  INFO(NCCL_REG, "rank %d - IPC deregistered buffer %p peer %d ipc remote buffer %p", comm->rank, regInfo->baseAddr,
       regInfo->peerRank, regInfo->impInfo.rmtRegAddr);
  return ncclSuccess;
}

static ncclResult_t p2pProxyRegister(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pIpcExpInfo* ipcExpInfo = (struct p2pIpcExpInfo*)reqBuff;
  void* regAddr = NULL;
  // Offset already added to regAddr; fail: subtracts it to recover the mapping base.
  uintptr_t regAddrOffset = 0;
  ncclResult_t ret = ncclSuccess;
  if (reqSize % sizeof(struct p2pIpcExpInfo) != 0) {
    WARN("Invalid P2P IPC register request size %d, expected multiple of %zu", reqSize, sizeof(struct p2pIpcExpInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid P2P IPC register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  int numSegments = reqSize / sizeof(struct p2pIpcExpInfo);
  bool* mapped = nullptr;
  bool* imported = nullptr;
  struct proxyMemHandle* memHandle = nullptr;
  struct ncclIpcImpInfo* ipcInfo = nullptr;
#if ROCM_VERSION >= 70000
  CUmemGenericAllocationHandle* segmentHandles = nullptr;
#endif
  size_t totalSize = 0;
  NCCLCHECKGOTO(ncclCalloc(&mapped, numSegments), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&imported, numSegments), ret, fail);
#if ROCM_VERSION >= 70000
  NCCLCHECKGOTO(ncclCalloc(&segmentHandles, numSegments), ret, fail);
#endif
  for (int segment = 0; segment < numSegments; segment++) {
    totalSize += ipcExpInfo[segment].size;
  }

  INFO(
    NCCL_REG,
    "Proxy rank %d register reqBuff %p size %ld offset %ld legacyIpcCap %d sameProcess %d totalSize %zu numSegments %d",
    proxyState->tpRank, reqBuff, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap,
    connection->sameProcess, totalSize, numSegments);

  // request peer passes all necessary buffer info to import. The proxy thread would register
  // the buffer locally and return register addr back
  if (ipcExpInfo->legacyIpcCap) {
    // legacy import
    CUDACHECKGOTO(cudaIpcOpenMemHandle(&regAddr, ipcExpInfo->ipcDesc.devIpc, cudaIpcMemLazyEnablePeerAccess), ret,
                  fail);
    regAddrOffset = ipcExpInfo->offset;
    regAddr = (void*)((uintptr_t)regAddr + regAddrOffset);
  } else {
#if ROCM_VERSION >= 70000
    CUCHECKGOTO(cuMemAddressReserve((CUdeviceptr*)&regAddr, totalSize, /* alignment */ 0, /* addr */ 0, /* flags */ 0),
                ret, fail);
    size_t offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      // cuMem import
      if (connection->sameProcess) {
        // if proxy is same process as request peer, we just need to map the handle.
        memcpy(&segmentHandles[segment], &ipcExpInfo[segment].ipcDesc.memHandle, sizeof(CUmemGenericAllocationHandle));
      } else {
        // RCCL: the requester records each segment's handle type.
        const CUmemAllocationHandleType type = ipcExpInfo[segment].handleType;
        if (type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
          CUCHECKGOTO(cuMemImportFromShareableHandle(&segmentHandles[segment],
                                                     (void*)(uintptr_t)ipcExpInfo[segment].impFd, type),
                      ret, fail);
          // Must be set before the fd close below can jump to fail:, which releases only imported handles.
          imported[segment] = true;
          SYSCHECKGOTO(ncclIpcFdClose(ipcExpInfo[segment].impFd), "close", ret, fail);
        } else {
          CUCHECKGOTO(cuMemImportFromShareableHandle(&segmentHandles[segment],
                                                     (void*)&ipcExpInfo[segment].ipcDesc.cuDesc, type),
                      ret, fail);
          imported[segment] = true;
        }
      }
      // A same-process handle is borrowed from the requester, which keeps its own reference, so it is never
      // marked imported and fail: does not release it.
      CUCHECKGOTO(cuMemMap((CUdeviceptr)((char*)regAddr + offset), ipcExpInfo[segment].size, /* offset */ 0,
                           segmentHandles[segment], /* flags */ 0),
                  ret, fail);
      offset += ipcExpInfo[segment].size;
      mapped[segment] = true;
    }
    // Allow access by the local GPU across the whole VA range
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = proxyState->cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)regAddr, totalSize, &accessDesc, 1), ret, fail);
    regAddrOffset = ipcExpInfo[0].offset;
    regAddr = (void*)((uintptr_t)regAddr + regAddrOffset);
#endif
  }
  INFO(
    NCCL_REG,
    "Proxy rank %d register success regAddr %p totalSize %zu offset %ld legacyIpcCap %d sameProcess %d numSegments %d",
    proxyState->tpRank, regAddr, totalSize, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap, connection->sameProcess,
    numSegments);

exit:
  if (regAddr) {
    NCCLCHECKGOTO(ncclCalloc(&memHandle, 1), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&ipcInfo, 1), ret, fail);
    ipcInfo->rmtRegAddr = regAddr;
    ipcInfo->offset = ipcExpInfo[0].offset;
    ipcInfo->legacyIpcCap = ipcExpInfo->legacyIpcCap;
    ipcInfo->numSegments = numSegments;
    memHandle->handle = (void*)ipcInfo;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
    // Counted once the record is queued: p2pDeregisterMemHandle frees a cuMem import through
    // ncclCuMemFreeAddr / ncclCudaFree, which subtract the mapped size. Legacy IPC is not counted.
    if (!ipcExpInfo->legacyIpcCap) ncclAllocTrack(proxyState->cudaDev, totalSize, "p2pProxyRegister");
  }
  memcpy(respBuff, (void*)&regAddr, sizeof(void*));
  *done = 1;
  free(mapped);
  free(imported);
#if ROCM_VERSION >= 70000
  free(segmentHandles);
#endif
  return ret;
fail:
  regAddr = regAddr ? (void*)((uintptr_t)regAddr - regAddrOffset) : NULL;
  if (ipcExpInfo->legacyIpcCap) {
    if (regAddr) CUDACHECKIGNORE(cudaIpcCloseMemHandle(regAddr));
  } else {
#if ROCM_VERSION >= 70000
    size_t offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      if (mapped && mapped[segment]) {
        // See note above: hipify makes CUdeviceptr a void*, hence the char* cast.
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)((char*)regAddr + offset), ipcExpInfo[segment].size));
      }
      if (imported && imported[segment]) {
        CUCHECKIGNORE(cuMemRelease(segmentHandles[segment]));
      } else if (!connection->sameProcess &&
                 ipcExpInfo[segment].handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        // RCCL: the requester cannot close this process's fds, so close those this call did not import.
        (void)ncclIpcFdClose(ipcExpInfo[segment].impFd);
      }
      offset += ipcExpInfo[segment].size;
    }
    if (regAddr) CUCHECKIGNORE(cuMemAddressFree((CUdeviceptr)regAddr, totalSize));
#endif
  }
  free(ipcInfo);
  free(memHandle);
  ipcInfo = nullptr;
  memHandle = nullptr;
  regAddr = NULL;
  goto exit;
}

static bool p2pHandleCmp(struct proxyMemHandle* a, struct proxyMemHandle* b) {
  struct ncclIpcImpInfo* ipcInfoA = (struct ncclIpcImpInfo*)a->handle;
  struct ncclIpcImpInfo* ipcInfoB = (struct ncclIpcImpInfo*)b->handle;
  return ipcInfoA->rmtRegAddr == ipcInfoB->rmtRegAddr && ipcInfoA->offset == ipcInfoB->offset &&
         ipcInfoA->legacyIpcCap == ipcInfoB->legacyIpcCap && ipcInfoA->numSegments == ipcInfoB->numSegments;
}

static ncclResult_t p2pProxyDeregister(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, int* done) {
  ncclResult_t ret = ncclSuccess;
  struct ncclIpcImpInfo* ipcInfo = (struct ncclIpcImpInfo*)reqBuff;
  if (reqSize != sizeof(struct ncclIpcImpInfo)) {
    WARN("Invalid P2P IPC deregister request size %d, expected %zu", reqSize, sizeof(struct ncclIpcImpInfo));
    return ncclInternalError;
  }

  struct proxyMemHandle memHandle = {};
  struct proxyMemHandle* deletedHandle;
  memHandle.handle = (void*)ipcInfo;
  deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, p2pHandleCmp);
  free(deletedHandle->handle);
  free(deletedHandle);

  NCCLCHECKGOTO(p2pDeregisterMemHandle(connection, proxyState, ipcInfo), ret, fail);

exit:
  *done = 1;
  return ret;
fail:
  goto exit;
}

struct ncclTransport p2pTransport = {"P2P",
                                     p2pCanConnect,
                                     {p2pSendSetup, p2pSendConnect, p2pSendFree, NULL, p2pSendProxySetup, NULL,
                                      p2pSendProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister},
                                     {p2pRecvSetup, p2pRecvConnect, p2pRecvFree, NULL, p2pRecvProxySetup, NULL,
                                      p2pRecvProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister}};

static void initCeOperation() {
  static int init = 0;
  if (!init) {
    useMemcpy = ncclParamP2pUseCudaMemcpy();
    if (useMemcpy) {
      p2pTransport.send.proxyConnect = p2pSendProxyConnect;
      p2pTransport.send.proxyProgress = p2pSendProxyProgress;
    }
    init = 1;
  }
}

bool ncclP2pUsesMemcpy() {
  initCeOperation();
  return useMemcpy != 0;
}
