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
#include <sys/utsname.h>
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
    if (CUPROBE(cuMemGetHandleForAddressRange((void*)&dmaBufFd, ptr, granularity, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                              0)) != hipSuccess ||
        dmaBufFd < 0)
      goto cleanup;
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

#if NCCL_CUMEM_HOST_GATE
// Maps a probe handle and grants the device and HostNuma access ncclCuMemHostAlloc grants, then undoes both.
static hipError_t rcclCuMemHostProbeMap(CUmemGenericAllocationHandle handle, size_t size, size_t granularity,
                                        int cudaDev, int cpuNumaNodeId) {
  CUdeviceptr ptr = 0;
  CUmemAccessDesc accessDesc = {};
  hipError_t err = CUPROBE(cuMemAddressReserve(&ptr, size, granularity, 0, 0));
  if (err != hipSuccess) return err;
  err = CUPROBE(cuMemMap(ptr, size, 0, handle, 0));
  if (err == hipSuccess) {
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    err = CUPROBE(cuMemSetAccess(ptr, size, &accessDesc, 1));
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    accessDesc.location.id = cpuNumaNodeId;
    if (err == hipSuccess) err = CUPROBE(cuMemSetAccess(ptr, size, &accessDesc, 1));
    hipError_t unmapErr = CUPROBE(cuMemUnmap(ptr, size));
    if (err == hipSuccess) err = unmapErr;
  }
  hipError_t freeErr = CUPROBE(cuMemAddressFree(ptr, size));
  return err == hipSuccess ? freeErr : err;
}

// Probes host cuMem on cudaDev's host NUMA node, the node ncclCuMemHostAlloc uses for that device.
static int rcclCuMemHostProbe(int cudaDev) {
  ncclResult_t ret = ncclSuccess;
  int cudaDriverVersion;
  int paramValue = -1;
  int enable = 0;
  CUDACHECKGOTO(cudaDriverGetVersion(&cudaDriverVersion), ret, error);
  if (NCCL_CUMEM_HOST_VERSION_SUPPORTED(cudaDriverVersion)) {
    paramValue = ncclParamCuMemHostEnable();
    enable = paramValue != -1 ? paramValue : 1;
    if (enable) {
      // Verify that host allocations actually work.  Docker in particular is known to disable "get_mempolicy",
      // causing such allocations to fail (this can be fixed by invoking Docker with "--cap-add SYS_NICE").
      CUmemAllocationProp prop = {};
      size_t granularity = 0;
      size_t size;
      CUmemGenericAllocationHandle handle;
      int cpuNumaNodeId = -1;
      // ncclCuMemHostAlloc fails without the node, so a failed query disables host cuMem like a failed probe.
      if (CUPROBE(hipDeviceGetAttribute(&cpuNumaNodeId, hipDeviceAttributeHostNumaId, cudaDev)) != hipSuccess) {
        INFO(NCCL_INIT, "cuMem host allocations disabled: host NUMA node query failed for device %d", cudaDev);
        return 0;
      }
      if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
      // Probe the HostNuma location ncclCuMemHostAlloc uses; a runtime that declares it but rejects it falls back.
      prop.location.type = hipMemLocationTypeHostNuma;
#if defined(HIP_VMM_UNCACHED_MEMORY)
      prop.type = hipMemAllocationTypeUncached;
#else
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#endif
      prop.requestedHandleTypes = ncclCuMemHandleType;
      prop.location.id = cpuNumaNodeId;
      hipError_t probe = CUPROBE(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
      if (probe == hipSuccess) {
        size = 1;
        ALIGN_SIZE(size, granularity);
        probe = CUPROBE(cuMemCreate(&handle, size, &prop, 0));
        // A runtime can accept the create and reject the mapping or access every host cuMem allocation needs.
        if (probe == hipSuccess) {
          probe = rcclCuMemHostProbeMap(handle, size, granularity, cudaDev, cpuNumaNodeId);
          if (probe != hipSuccess) (void)CUPROBE(cuMemRelease(handle));
        }
      }
      if (probe != hipSuccess) {
        INFO(NCCL_INIT, "cuMem host allocations do not appear to be working (HostNuma id %d, device %d); falling "
                        "back to a /dev/shm/ based implementation. This could be due to the container runtime "
                        "disabling NUMA support. To disable this warning, set NCCL_CUMEM_HOST_ENABLE=0",
             cpuNumaNodeId, cudaDev);
        enable = 0;
      } else {
        INFO(NCCL_INIT, "cuMem host probe passed with HostNuma id %d (device %d)", cpuNumaNodeId, cudaDev);
        if (CUPROBE(cuMemRelease(handle)) != hipSuccess) enable = 0;
      }
    }
  }
  return enable;
error:
  return 0;
}

// Per device, as each device allocates on its own host NUMA node: 0 unprobed, 1 off, 2 on.
static int rcclCuMemHostProbeCache[NCCL_MAX_LOCAL_RANKS] = {};
#endif

int ncclCuMemHostEnable() {
#if !NCCL_CUMEM_HOST_GATE
  return 0;
#else
  int cudaDev;
  if (cudaGetDevice(&cudaDev) != cudaSuccess || cudaDev < 0 || cudaDev >= NCCL_MAX_LOCAL_RANKS) return 0;
  int state = COMPILER_ATOMIC_LOAD(&rcclCuMemHostProbeCache[cudaDev], std::memory_order_relaxed);
  if (state != 0) return state == 2;
  // Published once the probe finishes, so a concurrent caller never sees 2 while the probe can still fail.
  int enable = rcclCuMemHostProbe(cudaDev) ? 1 : 0;
  COMPILER_ATOMIC_STORE(&rcclCuMemHostProbeCache[cudaDev], enable ? 2 : 1, std::memory_order_relaxed);
  return enable;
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
  ncclCuMemSupported = ncclIsCuMemSupported();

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

// librccl depends on libamdhip64, so this runs before HIP's own teardown and
// leaves HIP holding the last ROCr reference.
__attribute__((destructor)) static void rocmLibraryFini() {
  if (rocrRefHeld) {
    rocrRefHeld = false;
    hsa_shut_down();
  }
}
