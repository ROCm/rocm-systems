/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "nccl.h"
#include "debug.h"
#include "rocmwrap.h"
#include "archinfo.h"
#include "kernel_config.h"
#include "hsa/hsa.h"
#include "param.h"
#include "bootstrap.h"

#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/utsname.h>
#include <atomic>
#include <fstream>
#include <mutex>

#define DECLARE_ROCM_PFN(symbol) PFN_##symbol pfn_##symbol = nullptr

// DMA-BUF feature gate: stays NULL when the platform does not support DMA-BUF.
// hsa_init/hsa_shut_down/hsa_system_get_info/hsa_status_string are called directly via the
// hsa-runtime64 library librccl links against (no dlopen/dlsym).
DECLARE_ROCM_PFN(hsa_amd_portable_export_dmabuf);
NCCL_PARAM(DmaBufEnable, "DMABUF_ENABLE", 1);
RCCL_PARAM(ForceEnableDMABUF, "FORCE_ENABLE_DMABUF", 0);

static uint16_t version_major, version_minor;

int ncclCudaDriverVersionCache = -1;
bool ncclCudaLaunchBlocking = false;

static pthread_once_t initOnceControl = PTHREAD_ONCE_INIT;
static ncclResult_t initResult;
static bool rocrRefHeld = false;

// This env var (NCCL_CUMEM_ENABLE) toggles cuMem API usage
NCCL_PARAM(CuMemEnable, "CUMEM_ENABLE", -2);
NCCL_PARAM(CuMemHostEnable, "CUMEM_HOST_ENABLE", -1);
// Handle type used for cuMemCreate()
CUmemAllocationHandleType ncclCuMemHandleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

static int ncclCuMemSupported = 0;

static int ncclGetKernelVersionCode() {
  struct utsname u;
  int major = 0, minor = 0;

  if (uname(&u) != 0) return -1;
  sscanf(u.release, "%d.%d", &major, &minor);
  INFO(NCCL_INIT, "Kernel version %d.%d", major, minor);

  return NCCL_KERNEL_VERSION_CODE(major, minor);
}

// Runtime probe: run the cuMem VMM cycle + register.cc pointer queries once; some ROCm builds advertise cuMem but reject the ops at runtime. Returns 1 if all succeed, 0 otherwise; never fatal.
static int ncclCuMemFunctionalProbe(CUdevice dev, int devOrdinal) {
  size_t granularity = 0;
  CUmemGenericAllocationHandle handle = 0;
  CUdeviceptr ptr = 0;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  int ok = 0;
  bool created = false, reserved = false, mapped = false;

  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = devOrdinal;
  prop.requestedHandleTypes = ncclCuMemHandleType;
#if defined(__HIP_PLATFORM_AMD__)
  // Match the buffers net.cc exports (alloc.h, mem_manager.cc).
  prop.allocFlags.gpuDirectRDMACapable = 1;
#endif

  // Smallest legal allocation: one granularity unit.
  if (CUPROBE(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)) != hipSuccess ||
      granularity == 0)
    goto done;

  if (CUPROBE(cuMemCreate(&handle, granularity, &prop, 0)) != hipSuccess)
    goto done; // 7.0.2.x without the backport fails here
  created = true;

  if (CUPROBE(cuMemAddressReserve(&ptr, granularity, granularity, 0, 0)) != hipSuccess) goto cleanup;
  reserved = true;

  if (CUPROBE(cuMemMap(ptr, granularity, 0, handle, 0)) != hipSuccess) goto cleanup;
  mapped = true;

  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = devOrdinal;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (CUPROBE(cuMemSetAccess(ptr, granularity, &accessDesc, 1)) != hipSuccess) goto cleanup;

  // register.cc queries: a 7.0.2.x build without LEGACY_IPC support keeps cuMem off rather than failing registration.
  {
    CUdeviceptr base = 0;
    size_t baseSize = 0;
    CUmemorytype memType;
    int legacyIpcCap = 0;
    if (CUPROBE(cuMemGetAddressRange(&base, &baseSize, ptr)) != hipSuccess) goto cleanup;
    if (CUPROBE(cuPointerGetAttribute(&memType, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ptr)) != hipSuccess) goto cleanup;
#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
    if (CUPROBE(cuPointerGetAttribute((void*)&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, base)) !=
        hipSuccess)
      goto cleanup;
#else
    (void)legacyIpcCap;
#endif
  }

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
  // Net transport exports every cuMem buffer as DMA-BUF; a host that cannot must keep cuMem off.
  {
    int dmaBufFd = -1;
    if (rcclHipProbe(ncclCuMemGetDmaBufFd(&dmaBufFd, ptr, granularity, 0)) != hipSuccess || dmaBufFd < 0) goto cleanup;
    close(dmaBufFd);
  }
#endif

  ok = 1;

cleanup:
  if (mapped) CUCHECKIGNORE(cuMemUnmap(ptr, granularity));
  if (reserved) CUCHECKIGNORE(cuMemAddressFree(ptr, granularity));
  if (created) CUCHECKIGNORE(cuMemRelease(handle));
done:
  if (!ok) INFO(NCCL_INIT, "cuMem functional probe failed on device %d; disabling cuMem", devOrdinal);
  return ok;
}

// Returns 1 when the platform can run the cuMem VMM path at runtime.
// When requireGfx1250ForAutoEnable is set, also enforces the gfx1250 gate used
// by NCCL_CUMEM_ENABLE=-2 auto-detect; NCCL_CUMEM_ENABLE=1 bypasses that gate.
static int ncclCuMemCapabilityCheck(int requireGfx1250ForAutoEnable) {
  CUdevice currentDev;
  int cudaDev;
  int cudaDriverVersion;
  int flag = 0;
  int supported = 1;
  ncclResult_t ret = ncclSuccess;
  char gcnArch[256] = "unknown";

  CUDACHECKGOTO(cudaGetDevice(&cudaDev), ret, error);
  if (requireGfx1250ForAutoEnable) {
    if (GetGcnArchName(cudaDev, gcnArch) != 0 || !IsArchMatch(gcnArch, "gfx1250")) {
      INFO(NCCL_INIT, "cuMem auto-enable is limited to gfx1250 (detected %s); set NCCL_CUMEM_ENABLE=1 to override",
           gcnArch);
      return 0;
    }
  }

  CUDACHECKGOTO(cudaDriverGetVersion(&cudaDriverVersion), ret, error);
  {
    // Block scope prevents the goto in CUDACHECKGOTO from jumping over the bool initialization.
    bool cuMemSupported = NCCL_CUMEM_VERSION_SUPPORTED(cudaDriverVersion);
    if (!cuMemSupported) {
      WARN("cuMem support requires ROCm >= 7.12 or the 7.0.2.x backport (found %d)", cudaDriverVersion);
      supported = 0;
    }
  }
  if (CUPFN(cuMemCreate) == NULL) supported = 0;
  CUCHECKGOTO(cuDeviceGet(&currentDev, cudaDev), ret, error);
  // Query device to see if CUMEM VMM support is available
  CUCHECKGOTO(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, currentDev), ret,
              error);
  if (!flag) {
    WARN("cuMem support requires VMM RDMA support");
    supported = 0;
  }

  // Cheap gates passed — confirm the driver actually implements the VMM path at runtime.
  if (supported && !ncclCuMemFunctionalProbe(currentDev, cudaDev)) supported = 0;

  // Kernel < 6.8 only costs performance. Log from the check that decides: auto-detect for -2, runtime for force-on.
  if (supported) {
    const int param = ncclParamCuMemEnable();
    const bool decides = requireGfx1250ForAutoEnable ? param == -2 : param > 0;
    if (decides && !NCCL_CUMEM_KERNEL_PERF_RECOMMENDED(ncclGetKernelVersionCode()))
      WARN("cuMem on Linux kernel < 6.8 may not be performant; kernel >= 6.8 is recommended");
  }

  return supported;
error:
  return (ret == ncclSuccess);
}

// Determine whether CUMEM & VMM RDMA is supported on this platform
int ncclIsCuMemSupported() {
  return ncclCuMemCapabilityCheck(/*requireGfx1250ForAutoEnable=*/1);
}

// Runtime cuMem capability without the gfx1250 auto-enable gate. Used when
// NCCL_CUMEM_ENABLE=1 forces the VMM path on non-gfx1250 platforms.
// Memoized because ncclCuMemEnable() calls this on every allocation and the
// check runs a full VMM create/map/unmap cycle.
#if defined(__GNUC__)
__attribute__((visibility("default")))
#endif
int ncclCuMemRuntimeSupported() {
  static std::once_flag once;
  static int supported = 0;
  std::call_once(once, []() { supported = ncclCuMemCapabilityCheck(/*requireGfx1250ForAutoEnable=*/0); });
  return supported;
}

int ncclCuMemEnable() {
#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
  // NCCL_CUMEM_ENABLE=-2 means auto-detect CUMEM support
  int param = ncclParamCuMemEnable();
  if (param == 0) return 0;
  // Force-on still needs the runtime check: without working VMM/DMA-BUF export (e.g. 5.15) cuMem paths SIGSEGV.
  if (param > 0) return ncclCuMemRuntimeSupported();
  return param == -2 && ncclCuMemSupported;
#else
  if (ncclParamCuMemEnable() > 0)
    WARN(
      "NCCL_CUMEM_ENABLE=1 is set but cuMem VMM APIs are unavailable in this build (HIP_VERSION=%d); disabling cuMem",
      HIP_VERSION);
  return 0;
#endif
}

static int ncclCumemHostEnable = -1;
int ncclCuMemHostEnable() {
  if (ncclCumemHostEnable != -1) return ncclCumemHostEnable;
#if !NCCL_CUMEM_HOST_GATE
  ncclCumemHostEnable = 0;
  return ncclCumemHostEnable;
#else
  ncclResult_t ret = ncclSuccess;
  int cudaDriverVersion;
  int paramValue = -1;
  int cudaDev;
  CUDACHECKGOTO(cudaDriverGetVersion(&cudaDriverVersion), ret, error);
  if (!NCCL_CUMEM_HOST_VERSION_SUPPORTED(cudaDriverVersion)) {
    ncclCumemHostEnable = 0;
  } else {
    paramValue = ncclParamCuMemHostEnable();
    if (paramValue != -1) ncclCumemHostEnable = paramValue;
    else ncclCumemHostEnable = NCCL_CUMEM_HOST_VERSION_SUPPORTED(cudaDriverVersion) ? 1 : 0;
    if (ncclCumemHostEnable) {
      // Verify that host allocations actually work.  Docker in particular is known to disable "get_mempolicy",
      // causing such allocations to fail (this can be fixed by invoking Docker with "--cap-add SYS_NICE").
      CUmemAllocationProp prop = {};
      size_t granularity = 0;
      size_t size;
      CUmemGenericAllocationHandle handle;
      CUDACHECK(cudaGetDevice(&cudaDev));
      // HIP rejects HostNuma; probe with Host to match alloc.h's ncclCuMemHostAlloc.
      prop.location.type = hipMemLocationTypeHost;
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop.requestedHandleTypes = ncclCuMemHandleType;
      // HIP/CLR requires host id to be 0. cpuNumaNodeId can exceed GPU count and fail.
      prop.location.id = 0;  // ignored on the Host path
      CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
      size = 1;
      ALIGN_SIZE(size, granularity);
      if (CUPROBE(cuMemCreate(&handle, size, &prop, 0)) != CUDA_SUCCESS) {
        INFO(NCCL_INIT, "cuMem host allocations do not appear to be working; falling back to a /dev/shm/ based "
                        "implementation. This could be due to the container runtime disabling NUMA support. "
                        "To disable this warning, set NCCL_CUMEM_HOST_ENABLE=0");
        ncclCumemHostEnable = 0;
      } else {
        CUCHECK(cuMemRelease(handle));
      }
    }
  }
  return ncclCumemHostEnable;
error:
  return (ret == ncclSuccess);
#endif
}

static void initOnceFunc() {
  do {
    char* val = getenv("CUDA_LAUNCH_BLOCKING");
    ncclCudaLaunchBlocking = val != nullptr && val[0] != 0 && !(val[0] == '0' && val[1] == 0);
  } while (0);

  bool dmaBufSupport = false;
  hsa_status_t res;

  /*
   * The HSA (ROCr) runtime is directly linked into librccl via
   * hsa-runtime64::hsa-runtime64; its entry points are resolved by the dynamic
   * loader through librccl's RPATH (the same one that resolves libamdhip64).
   * No dlopen/dlsym and no library-name string are needed here.
   */
  res = hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, &version_major);
  if (res != 0) {
    WARN("hsa_system_get_info failed with %d", res);
    goto error;
  }
  res = hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MINOR, &version_minor);
  if (res != 0) {
    WARN("hsa_system_get_info failed with %d", res);
    goto error;
  }

  INFO(NCCL_INIT, "ROCr version %d.%d", version_major, version_minor);

  // if (hsaDriverVersion < ROCR_DRIVER_MIN_VERSION) {
  // WARN("ROCr Driver version found is %d. Minimum requirement is %d", hsaDriverVersion, ROCR_DRIVER_MIN_VERSION);
  // Silently ignore version check mismatch for backwards compatibility
  // goto error;
  //}

  // Determine whether we support the cuMem APIs or not
  // Skip the probe when cuMem is disabled: a driver that stalls in VMM calls (e.g. hipMemSetAccess) would hang init.
  ncclCuMemSupported = (ncclParamCuMemEnable() == 0) ? 0 : ncclIsCuMemSupported();

  /* DMA-BUF support */
  // ROCm support
  if (rcclParamForceEnableDMABUF()) {
    dmaBufSupport = 1;
    WARN("DMA_BUF Support is force enabled, so explicitly setting RCCL_FORCE_ENABLE_DMABUF=1");
  } else if (ncclCuMemEnable() && ncclParamDmaBufEnable() == 0) {
    dmaBufSupport = 1;
    WARN("NCCL_CUMEM_ENABLE is set but NCCL_DMABUF_ENABLE is not. Forcefully enabling DMA-BUF for hipMem.");
  } else if (ncclParamDmaBufEnable() == 0) {
    INFO(NCCL_INIT, "Dmabuf feature disabled without NCCL_DMABUF_ENABLE=1");
    goto error;
  }

  // ROCr checks
  res = hsa_system_get_info((hsa_system_info_t)0x204, &dmaBufSupport);
  if (res != HSA_STATUS_SUCCESS || !dmaBufSupport) {
    INFO(NCCL_INIT, "Current version of ROCm does not support dmabuf feature.");
    goto error;
  } else if (hsa_amd_portable_export_dmabuf == nullptr) {
    // The capability query advertised DMA-BUF, but the weakly-linked entry point
    // did not resolve (ROCr runtime too old to export it). Disable the feature
    // cleanly rather than leaving an inconsistent gate.
    INFO(NCCL_INIT, "ROCr runtime does not export hsa_amd_portable_export_dmabuf; disabling DMA-BUF.");
    goto error;
  } else {
    // Arm the DMA-BUF feature gate with the resolved HSA symbol.
    pfn_hsa_amd_portable_export_dmabuf = hsa_amd_portable_export_dmabuf;
  }

  // check OS kernel support
  if (!rcclParamForceEnableDMABUF()) {
    const char* kernel_opt1 = "CONFIG_DMABUF_MOVE_NOTIFY=y";
    const char* kernel_opt2 = "CONFIG_PCI_P2PDMA=y";
    char kernel_conf_file[128];
    char buf[256];
    int found_opt1 = 0;
    int found_opt2 = 0;

    std::string content;
    if (ncclKernelConfigReadFirstAvailable(&content, kernel_conf_file, sizeof(kernel_conf_file))) {
      found_opt1 = ncclKernelConfigContentHasOption(content, kernel_opt1);
      found_opt2 = ncclKernelConfigContentHasOption(content, kernel_opt2);
      if (found_opt1) INFO(NCCL_INIT, "%s in %s", kernel_opt1, kernel_conf_file);
      if (found_opt2) INFO(NCCL_INIT, "%s in %s", kernel_opt2, kernel_conf_file);

      if (!found_opt1 || !found_opt2) {
        dmaBufSupport = 0;
        INFO(NCCL_INIT, "CONFIG_DMABUF_MOVE_NOTIFY and CONFIG_PCI_P2PDMA should be set for DMA_BUF in %s",
             kernel_conf_file);
        INFO(NCCL_INIT, "DMA_BUF_SUPPORT Failed due to OS kernel support");
        goto error;
      }

      INFO(NCCL_INIT, "DMA_BUF Support Enabled");
    } else {
      // Fallback: check /proc/kallsyms for DMA-BUF and P2PDMA kernel symbols.
      // Works inside Docker containers where /boot/config-* is unavailable.
      INFO(NCCL_INIT, "Could not open kernel conf file, trying /proc/kallsyms fallback");
      FILE* kallsyms = fopen("/proc/kallsyms", "r");
      if (kallsyms) {
        while (fgets(buf, sizeof(buf), kallsyms) != NULL) {
          if (!found_opt1 && strstr(buf, "dma_buf_move_notify") != NULL) found_opt1 = 1;
          if (!found_opt2 && strstr(buf, "pci_p2pdma") != NULL) found_opt2 = 1;
          if (found_opt1 && found_opt2) break;
        }
        fclose(kallsyms);
        if (found_opt1 && found_opt2) {
          INFO(NCCL_INIT, "DMA_BUF Support Enabled via /proc/kallsyms (dma_buf_move_notify + pci_p2pdma)");
        } else {
          dmaBufSupport = 0;
          INFO(NCCL_INIT, "DMA_BUF_SUPPORT Failed: missing kernel symbols in /proc/kallsyms");
          goto error;
        }
      } else {
        dmaBufSupport = 0;
        INFO(NCCL_INIT, "Could not open /proc/kallsyms");
      }
    }
  }
  /*
   * hsa_init() is reference counted: every successful call must be matched by
   * hsa_shut_down(), or ROCr stays loaded until process exit. Its GPU-mapped
   * host buffers are then torn down by exit_mmap, which evicts every queue of
   * the process on every GPU. rocmLibraryFini() drops this reference.
   */
  if (hsa_init() == HSA_STATUS_SUCCESS) rocrRefHeld = true;

  initResult = ncclSuccess;
  return;

error:
  initResult = ncclSystemError;
}

ncclResult_t rocmLibraryInit() {
  pthread_once(&initOnceControl, initOnceFunc);
  return initResult;
}

/* Confirms fd still names a live dmabuf. It cannot confirm that it is the dmabuf
 * backing handle: the driver exposes no handle-to-fd identity, and proxyGetFd()
 * receives a handle without an allocation size to compare against. A runtime that
 * cached an fd number since reused for an unrelated dmabuf would pass this, so the
 * check only rules out a number that no longer names a dmabuf at all. */
static bool ncclFdIsDmabuf(int fd) {
  char path[64], link[64];
  // /proc/self/fd stops resolving once the main thread exits, while fds stay live for other threads.
  // Kernels before 3.17 have no /proc/thread-self.
  snprintf(path, sizeof(path), "/proc/thread-self/fd/%d", fd);
  ssize_t n = readlink(path, link, sizeof(link) - 1);
  if (n <= 0) {
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    n = readlink(path, link, sizeof(link) - 1);
  }
  if (n <= 0) return false;
  link[n] = '\0';
  return strncmp(link, "/dmabuf:", 8) == 0 || strncmp(link, "anon_inode:dmabuf", 17) == 0;
}

/* Whether the runtime hands out a fresh fd per export or always returns one fd it
 * owns is a property of the runtime, not of an allocation, so the double-export
 * probe runs once and every later export reuses the verdict. Without this a
 * well-behaved runtime pays an extra export and close on every proxyGetFd() and
 * registration segment. */
enum CuMemExportFdBehaviour { cuMemExportFdUnknown = 0, cuMemExportFdFresh, cuMemExportFdCached };
static std::atomic<int> cuMemExportFdBehaviour{cuMemExportFdUnknown};

// The runtime closes its cached fd when the allocation is released, so the caller gets a dup it may close.
static ncclResult_t dupRuntimeCachedFd(int cached, int* fd) {
  if (!ncclFdIsDmabuf(cached)) {
    WARN("cuMem export returned stale runtime-cached fd %d", cached);
    return ncclSystemError;
  }
  int dupFd = fcntl(cached, F_DUPFD_CLOEXEC, 0);
  if (dupFd < 0) {
    WARN("fcntl(F_DUPFD_CLOEXEC) of runtime-cached fd %d failed: %s", cached, strerror(errno));
    return ncclSystemError;
  }
  INFO(NCCL_ALLOC, "cuMem export returned runtime-cached fd %d, using dup %d", cached, dupFd);
  *fd = dupFd;
  return ncclSuccess;
}

static ncclResult_t cuMemExportPosixFd(ncclIpcFd* fd, CUmemGenericAllocationHandle handle, bool warnOnExportFailure) {
  int a = -1;
  *fd = NCCL_INVALID_IPC_FD;
  hipError_t exportRes = cuMemExportToShareableHandle(&a, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
  if (exportRes != hipSuccess) {
    if (warnOnExportFailure) CUCHECK(exportRes);
    (void)hipGetLastError();
    return ncclUnhandledCudaError;
  }
  if (a < 0) {
    if (warnOnExportFailure) WARN("cuMem export succeeded but returned invalid fd %d", a);
    return ncclSystemError;
  }

  int behaviour = cuMemExportFdBehaviour.load(std::memory_order_relaxed);
  if (behaviour == cuMemExportFdUnknown) {
    int b = -1;
    // While a is open, a runtime that creates a new fd per export cannot return the same number again.
    hipError_t res = cuMemExportToShareableHandle(&b, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    if (res != hipSuccess) {
      // A runtime that caches the fd allocates nothing on a repeat export, so a failure here, such as
      // EMFILE with a holding the last free slot, means a is ours. The next export probes again.
      (void)hipGetLastError();
      INFO(NCCL_ALLOC, "cuMem export probe failed (%d), handing out fd %d without a verdict", (int)res, a);
      *fd = a;
      return ncclSuccess;
    }
    if (b < 0) {
      // Without a second fd the probe cannot tell whether a is ours or the runtime's, so a is neither
      // handed out nor closed, and the next export probes again.
      if (warnOnExportFailure) {
        WARN("cuMem export probe succeeded but returned invalid fd %d, not handing out fd %d", b, a);
      } else {
        INFO(NCCL_ALLOC, "cuMem export probe succeeded but returned invalid fd %d, not handing out fd %d", b, a);
      }
      return ncclSystemError;
    }
    behaviour = (a != b) ? cuMemExportFdFresh : cuMemExportFdCached;
    cuMemExportFdBehaviour.store(behaviour, std::memory_order_relaxed);
    if (behaviour == cuMemExportFdFresh) (void)close(b);
  }

  if (behaviour == cuMemExportFdFresh) {
    *fd = a;
    return ncclSuccess;
  }
  return dupRuntimeCachedFd(a, fd);
}

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
bool ncclIsCuMemPtr(CUdeviceptr ptr) {
  // Retaining a hipMalloc pointer segfaults before HIP 7.14, and 7.0.1 answers this query with hipErrorNotSupported
  // for every pointer, so only memory that HIP reports as not legacy is retained.
  int legacyIpcCap = 1;
  if (CUPROBE(cuPointerGetAttribute((void*)&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, ptr)) !=
        hipSuccess ||
      legacyIpcCap) {
    return false;
  }
  CUmemGenericAllocationHandle handle;
  if (CUPROBE(cuMemRetainAllocationHandle(&handle, (void*)ptr)) != hipSuccess) return false;
  CUCHECKIGNORE(cuMemRelease(handle));
  return true;
}

bool ncclCuMemRangeStartsMapping(CUdeviceptr ptr, size_t size) {
  CUdeviceptr base = 0;
  size_t baseSize = 0;
  if (CUPROBE(cuMemGetAddressRange(&base, &baseSize, ptr)) != hipSuccess) return false;
  return base == ptr && size <= baseSize;
}

/* A cuMem allocation's DMA-BUF fd is the one its POSIX export returns, so it shares that export's verdict.
 * Any other device memory gets a fresh fd per export on every runtime, and it says nothing about the verdict. */
hipError_t ncclCuMemGetDmaBufFd(int* fd, CUdeviceptr ptr, size_t size, unsigned long long flags) {
  int a = -1;
  *fd = -1;
  hipError_t res = cuMemGetHandleForAddressRange((void*)&a, ptr, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, flags);
  if (res != hipSuccess) return res;
  if (a < 0) {
    WARN("DMA-BUF export succeeded but returned invalid fd %d", a);
    return hipErrorInvalidValue;
  }
  if (!ncclIsCuMemPtr(ptr)) {
    *fd = a;
    return hipSuccess;
  }

  int behaviour = cuMemExportFdBehaviour.load(std::memory_order_relaxed);
  if (behaviour == cuMemExportFdUnknown) {
    int b = -1;
    if (cuMemGetHandleForAddressRange((void*)&b, ptr, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, flags) != hipSuccess) {
      (void)hipGetLastError();
      INFO(NCCL_ALLOC, "cuMem DMA-BUF export probe failed, handing out fd %d without a verdict", a);
      *fd = a;
      return hipSuccess;
    }
    if (b < 0) {
      // As in cuMemExportPosixFd: a may be the runtime's, so it is neither handed out nor closed.
      WARN("cuMem DMA-BUF export probe succeeded but returned invalid fd %d, not handing out fd %d", b, a);
      return hipErrorInvalidValue;
    }
    behaviour = (a != b) ? cuMemExportFdFresh : cuMemExportFdCached;
    cuMemExportFdBehaviour.store(behaviour, std::memory_order_relaxed);
    if (behaviour == cuMemExportFdFresh) (void)close(b);
  }

  if (behaviour == cuMemExportFdFresh) {
    *fd = a;
    return hipSuccess;
  }
  return dupRuntimeCachedFd(a, fd) == ncclSuccess ? hipSuccess : hipErrorInvalidValue;
}
#endif

ncclResult_t ncclCuMemExportPosixFd(ncclIpcFd* fd, CUmemGenericAllocationHandle handle) {
  return cuMemExportPosixFd(fd, handle, /*warnOnExportFailure=*/true);
}

ncclResult_t ncclCuMemExportPosixFdQuiet(ncclIpcFd* fd, CUmemGenericAllocationHandle handle) {
  return cuMemExportPosixFd(fd, handle, /*warnOnExportFailure=*/false);
}

// librccl depends on libamdhip64, so this runs before HIP's own teardown and
// leaves HIP holding the last ROCr reference.
__attribute__((destructor)) static void rocmLibraryFini() {
  if (rocrRefHeld) {
    rocrRefHeld = false;
    hsa_shut_down();
  }
}
