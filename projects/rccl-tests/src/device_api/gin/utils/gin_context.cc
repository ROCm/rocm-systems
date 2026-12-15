#include "gin_context.h"
#include "common.h"

#include <cuda.h>

static ncclResult_t ncclTestGinHostAlloc(void** ptr, size_t size) {
#if defined(__HIP_PLATFORM_AMD__) || CUDART_VERSION >= 12020
  size_t granularity = 0;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  CUmemGenericAllocationHandle handle;
  int cudaDev, cpuNumaNodeId = -1;

  CUDACHECK(cudaGetDevice(&cudaDev));
#if defined(__HIP_PLATFORM_AMD__)
  // CLR rejects HostNuma locations and accepts only host id 0, as in RCCL's ncclCuMemHostAlloc.
  const CUmemLocationType hostLocationType = hipMemLocationTypeHost;
  cpuNumaNodeId = 0;
#else
  const CUmemLocationType hostLocationType = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  CUdevice currentDev;
  CUCHECK(cuDeviceGet(&currentDev, cudaDev));
  CUCHECK(cuDeviceGetAttribute(&cpuNumaNodeId, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
  if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
#endif

  prop.location.type = hostLocationType;
  prop.location.id = cpuNumaNodeId;
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));

  size = ((size + granularity - 1) / granularity) * granularity;
  CUCHECK(cuMemCreate(&handle, size, &prop, 0));
  CUCHECK(cuMemAddressReserve((CUdeviceptr*)ptr, size, granularity, 0, 0));
  CUCHECK(cuMemMap((CUdeviceptr)*ptr, size, 0, handle, 0));

  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECK(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1));

  accessDesc.location.type = hostLocationType;
  accessDesc.location.id = cpuNumaNodeId;
  CUCHECK(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1));

  return ncclSuccess;
#else /* CUDART_VERSION >= 12020 */
  (void)ptr;
  (void)size;
  return ncclSystemError;
#endif /* CUDART_VERSION >= 12020 */
}

static ncclResult_t ncclTestGinHostFree(void* ptr) {
#if defined(__HIP_PLATFORM_AMD__) || CUDART_VERSION >= 12020
  if (ptr == nullptr) return ncclSuccess;

  CUmemGenericAllocationHandle handle;
  CUdeviceptr base;
  size_t size = 0;

  CUCHECK(cuMemRetainAllocationHandle(&handle, ptr));
  CUCHECK(cuMemRelease(handle));
  // HIP dereferences the base pointer without a null check (ROCM-2696).
  CUCHECK(cuMemGetAddressRange(&base, &size, (CUdeviceptr)ptr));
  CUCHECK(cuMemUnmap((CUdeviceptr)ptr, size));
  CUCHECK(cuMemRelease(handle));
  CUCHECK(cuMemAddressFree((CUdeviceptr)ptr, size));
  return ncclSuccess;
#else /* CUDART_VERSION >= 12020 */
  (void)ptr;
  return ncclSystemError;
#endif /* CUDART_VERSION >= 12020 */
}

/*
 * The build only produces these benchmarks against headers new enough for the
 * GIN requirements below, so this guards the remaining case the build system
 * cannot see: a library older than those headers loaded at run time.
 */
static int checkNcclVersion(void) {
  int runtimeVersion = 0;
  NCCLCHECK_FATAL(ncclGetVersion(&runtimeVersion));
  if (runtimeVersion < NCCL_VERSION(2, 30, 7)) {
    fprintf(stderr,
            "Incompatible NCCL versions. nccl-tests was compiled with NCCL %d, but is "
            "running with NCCL %d. The GIN device API is not compatible with versions "
            "before 2.30.7.\n",
            NCCL_VERSION_CODE, runtimeVersion);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  return runtimeVersion;
}

#ifdef NCCL_GIN_BACKEND_MASK_ALL
/*
 * RCCL compiles only the GIN backends in NCCL_GIN_BACKEND_MASK_ALL into the
 * benchmark kernels, and a context of any other backend is dispatched as one
 * of those and faults on the device, so reject it here instead.
 */
static void checkGinBackendCompiled(ncclComm_t comm) {
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCLCHECK_FATAL(ncclCommQueryProperties(comm, &props));
  if (props.ginType == NCCL_GIN_TYPE_NONE) {
    fprintf(stderr, "Error: GIN is not enabled on this communicator.\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  if (!((NCCL_GIN_BACKEND_MASK_ALL >> (unsigned)props.ginType) & 1u)) {
    fprintf(stderr,
            "Error: the communicator uses GIN type %d (NCCL_GIN_TYPE), but these benchmarks were built "
            "without that backend (compiled-in backend mask 0x%x).\n",
            (int)props.ginType, (unsigned)(NCCL_GIN_BACKEND_MASK_ALL));
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}
#endif

size_t ncclTestGinMaxBufferBytes(void) {
  return 20ULL * (1ULL << 31);
}

void ncclTestGinDevCommCreate(ncclComm_t comm, const ginArgs_t* args, ginContext_t* ctx) {
  const int runtimeVersion = checkNcclVersion();
#ifdef NCCL_GIN_BACKEND_MASK_ALL
  checkGinBackendCompiled(comm);
#endif
  int windowFlags = NCCL_WIN_DEFAULT;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 32, 3)
  if (runtimeVersion >= NCCL_VERSION(2, 32, 3)) windowFlags = NCCL_WIN_GIN_ONLY;
#else
  (void)runtimeVersion;
#endif

  ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.ginContextCount = args->numCtas;
  reqs.ginQueueDepth = args->queueDepth;
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  reqs.ginSignalCount = 1;
  reqs.ginCounterCount = 1;
  reqs.ginStrongSignalsRequired = args->ginStrongSignal;
  reqs.ginVaSignalsRequired = false;
  NCCLCHECK_FATAL(ncclDevCommCreate(comm, &reqs, &ctx->dcomm));

  if (args->localMemoryType == ncclGinMemoryHost || args->remoteMemoryType == ncclGinMemoryHost) {
    NCCLCHECK_FATAL(ncclTestGinHostAlloc(&ctx->hostBuf, args->maxBytes));
    NCCLCHECK_FATAL(ncclCommWindowRegister(comm, ctx->hostBuf, args->maxBytes, &ctx->hostBufWindow, windowFlags));
  }

  if (args->localMemoryType == ncclGinMemoryDevice || args->remoteMemoryType == ncclGinMemoryDevice) {
    NCCLCHECK_FATAL(ncclMemAlloc(&ctx->devBuf, args->maxBytes));
    NCCLCHECK_FATAL(ncclCommWindowRegister(comm, ctx->devBuf, args->maxBytes, &ctx->devBufWindow, windowFlags));
  }
}

void ncclTestGinDevCommDestroy(ncclComm_t comm, ginContext_t* ctx) {
  NCCLCHECK_FATAL(ncclDevCommDestroy(comm, &ctx->dcomm));

  if (ctx->devBufWindow != nullptr) NCCLCHECK_FATAL(ncclCommWindowDeregister(comm, ctx->devBufWindow));
  if (ctx->devBuf != nullptr) NCCLCHECK_FATAL(ncclMemFree(ctx->devBuf));

  if (ctx->hostBufWindow != nullptr) NCCLCHECK_FATAL(ncclCommWindowDeregister(comm, ctx->hostBufWindow));
  if (ctx->hostBuf != nullptr) NCCLCHECK_FATAL(ncclTestGinHostFree(ctx->hostBuf));
}
