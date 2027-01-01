/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "nccl.h"
#include "alloc.h"
#include "channel.h"
#include "nvmlwrap.h"
#include "gdrwrap.h"
#include "bootstrap.h"
#include "transport.h"
#include "p2p.h"
#include "group.h"
#include "net.h"
#include "coll_net.h"
#if defined(NCCL_OS_WINDOWS)
#include "gin/gin_host_win_stub.h"
#else
#include "gin.h"
#endif
#include "rma.h"
#include "diagnostics.h"
#include "enqueue.h"
#include "hier_host.h"
#include "graph.h"
#include "graph/topo.h"
#include "argcheck.h"
#include "device.h"
#include "collectives.h"
#include "sym_kernels.h"
#include "ras.h"
#include "progress_monitor.h"
#include "profiler.h"
#include "mnnvl.h"
#include <fcntl.h>
#include <unistd.h>
#include <hip/hip_runtime.h>
#include <string.h>
#include <errno.h>
#include <assert.h>
#include <dlfcn.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include "graph/topo.h"
#include "graph/rome_topo_consensus.h"
#include "bootstrap_agree.h"
#include <chrono>
#include <algorithm>
#include <vector>
#include "graph/xml.h"
#include "archinfo.h"
#include "param.h"
#include "nvtx_payload_schemas.h"
#include "utils.h"
#include <atomic>
#include <mutex>
#include <unordered_map>
#include "ce_coll.h"
#include "nvtx.h"
#include "env.h"
#include "rma/rma.h"
#include "tuning.h"

#include <cinttypes>

// [RCCL]
#include "git_version.h"
#include "rccl_vars.h"
#include "hip_rocm_version_info.h"
#include "rccl_graph_gen.h"
// #include <hsa/hsa_ext_amd.h>
#ifdef USE_AMDSMI
#include "amdsmi_wrap.h"
#else
#include "rocm_smi_wrap.h"
#endif
#include "rccl_common.h"
// [/RCCL]

#ifdef ENABLE_ROCSHMEM
#include <rocshmem/rocshmem.hpp>
#define NUM_SYM_BUF 2
#endif

#include "latency_profiler/CollTrace.h"
#include "latency_profiler/CollTraceFunc.h"
#include "algorithms/dda/all_reduce/dda_all_reduce.h"
#include "algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h"
#include "algorithms/dda/ipc/ipc_init.h"
#include "algorithms/dda/fabric/fabric_init.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include "kernel_config.h"

#ifndef STR2
#define STR2(v) #v
#endif

#ifndef STR
#define STR(v) STR2(v)
#endif

#if CUDART_VERSION >= 9020 || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define NCCL_GROUP_CUDA_STREAM 0 // CGMD: CUDA 9.2,10.X Don't need to use an internal CUDA stream
#else
#define NCCL_GROUP_CUDA_STREAM 1 // CGMD: CUDA 9.0,9.1 Need to use an internal CUDA stream
#endif

#define TEMP_BUFF_SIZE (16 * 1024 * 1024) // Define Size for Temporary Buffer for Direct RS

using namespace rccl;

const char* ncclFuncStr[NCCL_NUM_FUNCTIONS + 4] = {"Broadcast", "Reduce", "AllGather", "ReduceScatter", "AllReduce",
                                                   "AlltoAllPivot", "AlltoAllGda", "AlltoAllvGda",
                                                   "SendRecv"}; // Increased numFunc by 1 for AlltollvGda
const char* ncclAlgoStr[NCCL_NUM_ALGORITHMS] = {"Tree",     "Ring", "CollNetDirect", "CollNetChain", "NVLS",
                                                "NVLSTree", "PAT"};
const char* ncclProtoStr[NCCL_NUM_PROTOCOLS] = {"LL", "LL128", "Simple"};
const char* ncclDevRedOpStr[ncclNumDevRedOps] = {"Sum", "Prod", "MinMax", "PreMulSum", "SumPostDiv"};
const char* ncclTypeStr[ncclNumTypes] = {"_i8", "_u8", "_i32", "_u32", "_i64", "_u64", "_f16", "_f32", "_f64", "_b16"};

NCCL_PARAM(GroupCudaStream, "GROUP_CUDA_STREAM", NCCL_GROUP_CUDA_STREAM);

NCCL_PARAM(CheckPointers, "CHECK_POINTERS", 0);
NCCL_PARAM(CommBlocking, "COMM_BLOCKING", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(RuntimeConnect, "RUNTIME_CONNECT", 0);
// When enabled (default), defer PAT QP creation until PAT is first selected by an AG/RS; NCCL_PAT_LAZY_INIT=0 restores eager connect at init.
NCCL_PARAM(PatLazyInit, "PAT_LAZY_INIT", 1);
// When enabled (default), PAT ReduceScatter and AllGather share one connection set.
// RCCL_PAT_SHARED_QPS=0 restores a separate set per collective. The value must be identical on
// every rank, otherwise peers disagree on direction and the first PAT collective hangs.
RCCL_PARAM(PatSharedQps, "PAT_SHARED_QPS", 1);
NCCL_PARAM(WinEnable, "WIN_ENABLE", 1);
NCCL_PARAM(CollnetEnable, "COLLNET_ENABLE", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(CtaPolicy, "CTA_POLICY", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(NvlsChannels, "NVLS_NCHANNELS", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(NumRmaCtx, "NUM_RMA_CTX", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(RmaEagerInit, "RMA_EAGER_INIT", NCCL_CONFIG_UNDEF_INT);
// temporary override for the RMA-context stride
NCCL_PARAM(RmaRankStride, "RMA_RANK_STRIDE", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(MaxP2pPeers, "P2P_MAX_PEERS", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(SetCpuStackSize, "SET_CPU_STACK_SIZE", 1);
NCCL_PARAM(MultiRankGpuEnable, "MULTI_RANK_GPU_ENABLE", 0);
NCCL_PARAM(LaunchOrderImplicit, "LAUNCH_ORDER_IMPLICIT", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(P2pDisable, "P2P_DISABLE", 0);
// Opt-in: enables GPU-resident NCCL progress counters when RAS is enabled. When disabled,
// counter buffers remain null and profiler() skips progress-counter updates.
NCCL_PARAM(ProgressCountersEnable, "PROGRESS_COUNTERS", 0);
// A partition reaches the NIC and xGMI over the physical device's paths, so GIN is as available
// to it as to the whole GPU — same reasoning as NCCL_NET_GDR_MLOPART for GDR. Tri-state because
// only the single-node case has been validated:
//   -1 (default) admit a partitioned communicator on one node; refuse across nodes.
//    0 refuse every partitioned communicator (pre-parameter behaviour).
//    1 admit on any node count (multi-node is opt-in: unvalidated, and it also reaches the
//      hierarchical CE path gated by ncclHierCeAllowed).
NCCL_PARAM(GinMloPart, "GIN_MLOPART", -1);

extern int64_t ncclParamPatEnable();
extern int64_t ncclParamRasDiagnostics();
extern int64_t ncclParamDiagnostics();
extern int64_t ncclParamRasEnable();
extern int64_t ncclParamP2pLL128Enable();
extern int64_t ncclParamTreeCompact();
extern int64_t ncclParamSymCTAs();

// Whether this communicator may use GIN. MI300X CPX stamps mloPart on every partition, so without
// NCCL_GIN_MLOPART every CPX rank would turn GIN off and fall back to a path that can't export its
// buffers (AICOMRCCL-2387). Takes the whole comm, not the loose bools, so the call site can't
// transpose cuMemGdrSupport and hasMloPart.
static bool ginGateAllows(uint64_t ginTypeBitMask, const struct ncclComm* comm) {
  if (ginTypeBitMask == 0 || !comm->cuMemGdrSupport) return false;
  if (!comm->hasMloPart) return true;
  int64_t mloPart = ncclParamGinMloPart();
  if (mloPart == 0) return false;
  if (mloPart > 0) return true;
  return comm->nNodes <= 1;
}

// GIN connection type once ncclGinSetDefaultBackend has run. That can drop every active backend
// (Anvil SDMA alone on a multi-host communicator outside a vmm fabric pod), and FULL or RAIL with none left would make
// query and connect report a backend that is gone.
static ncclGinConnectionType_t ginConnectionType(const struct ncclComm* comm, bool globalCrossNicSupport) {
  if (!comm->ginState.supported) return NCCL_GIN_CONNECTION_NONE;
  if (globalCrossNicSupport) return NCCL_GIN_CONNECTION_FULL;
  if (comm->contiguousRanksPerHost != INT_MAX) return NCCL_GIN_CONNECTION_RAIL;
  return NCCL_GIN_CONNECTION_NONE;
}

static bool ctaPolicyIsValid(int ctaPolicy) {
  int availCtaPolicies[3] = {NCCL_CTA_POLICY_DEFAULT, NCCL_CTA_POLICY_EFFICIENCY, NCCL_CTA_POLICY_ZERO};
  int maxPolicy = 0;
  for (int i = 0; i < 3; ++i) {
    maxPolicy |= availCtaPolicies[i];
  }
  return ctaPolicy >= 0 && ctaPolicy <= maxPolicy;
}

static int ctaPolicyEnv = NCCL_CONFIG_UNDEF_INT;
static std::once_flag onceEnvCtaPolicy;
static void getEnvCtaPolicyOnce() {
  const char* env = ncclGetEnv("NCCL_CTA_POLICY");
  if (env == NULL) return;

  // support the old CTA Policy assignment (only valid for 0-9)
  if (isdigit(env[0])) {
    switch (env[0]) {
    case '0':
      ctaPolicyEnv = NCCL_CTA_POLICY_DEFAULT;
      break;
    case '1':
      ctaPolicyEnv = NCCL_CTA_POLICY_EFFICIENCY;
      break;
    case '2':
      ctaPolicyEnv = NCCL_CTA_POLICY_ZERO;
      break;
    default:
      INFO(NCCL_ENV, "Unknown CTA policy; the legacy usage of NCCL_CTA_POLICY only supports the value of 0 (DEFAULT), "
                     "1 (EFFICIENCY), or 2 (ZERO). Using DEFAULT instead.");
    };
  } else {
    // newer way allows the user to combine the modes
    char* str = strdup(env);
    char* savePtr = NULL;
    char* token = strtok_r(str, "|", &savePtr);
    while (token) {
      int tokenPolicy = NCCL_CONFIG_UNDEF_INT;
      if (strcasecmp(token, "DEFAULT") == 0) tokenPolicy = NCCL_CTA_POLICY_DEFAULT;
      else if (strcasecmp(token, "EFFICIENCY") == 0) tokenPolicy = NCCL_CTA_POLICY_EFFICIENCY;
      else if (strcasecmp(token, "ZERO") == 0) tokenPolicy = NCCL_CTA_POLICY_ZERO;
      else INFO(NCCL_ENV, "Unknown CTA policy %s passed as environment variable. Ignoring.", token);
      if (tokenPolicy != NCCL_CONFIG_UNDEF_INT) {
        if (ctaPolicyEnv == NCCL_CONFIG_UNDEF_INT) ctaPolicyEnv = tokenPolicy;
        else ctaPolicyEnv |= tokenPolicy;
      }
      token = strtok_r(NULL, "|", &savePtr);
    }
    if (ctaPolicyEnv == NCCL_CONFIG_UNDEF_INT) {
      INFO(NCCL_ENV, "No valid CTA policies found in NCCL_CTA_POLICY=%s.", env);
    } else {
      INFO(NCCL_ENV, "Parsed environment variable NCCL_CTA_POLICY=%s to %d", env, ctaPolicyEnv);
    }
    free(str);
  }
}

struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};

#ifdef ENABLE_ROCSHMEM
RCCL_PARAM(RocshmemThreshold, "ROCSHMEM_THRESHOLD", (size_t)(262144));
RCCL_PARAM(RocshmemEnabled, "ROCSHMEM_ENABLE", 1);
std::unordered_map<ncclComm_t, rocshmem::rocshmem_team_t> ncclCommToRshmemTeam;
#endif

// RCCL_CHEAP_POST_SEND_FENCE_OFF: 0 = arch-tuned auto (default; cheap fence on for gfx942/gfx1250, off for gfx950),
//   1 = force cheap fence off (__threadfence_system), 2 = force cheap fence on (override auto, e.g. re-enable on gfx950)
//   Applies to Simple. LL128 honors it only on gfx1250 and otherwise always uses the full fence.
RCCL_PARAM(CheapPostSendFenceOff, "CHEAP_POST_SEND_FENCE_OFF", 0);

#if ENABLE_TDM_SIMPLE
// Off by default; the mover path is still under evaluation.
RCCL_PARAM(TdmSimpleEnable, "TDM_SIMPLE_ENABLE", 0);
// Independent of TDM_SIMPLE_ENABLE, which covers only copy-shaped slices.
RCCL_PARAM(TdmSimpleReduceEnable, "TDM_SIMPLE_REDUCE_ENABLE", 0);
#endif

#if ENABLE_TDM_PRIM_LL128
// Off by default; opt in with RCCL_TDM_LL128_ENABLE=1 on gfx1250.
RCCL_PARAM(TdmLl128Enable, "TDM_LL128_ENABLE", 0);
#endif

/**
 * Used on gfx1151 (StrixHalo) and gfx117x to set the nChannels for ncclTopoPreset before determining number of nodes.
 */
RCCL_PARAM(InitChannels, "INIT_CHANNELS", -1);

// Returns the process-wide NCCL_CTA_POLICY env override, or NCCL_CONFIG_UNDEF_INT when the env var
// is unset or held no valid token. A UNDEF result means no env override was applied, so per-call and
// comm-level policy stand.
int ncclGetEnvCtaPolicy() {
  std::call_once(onceEnvCtaPolicy, getEnvCtaPolicyOnce);
  return ctaPolicyEnv;
}

static ncclResult_t commReclaim(struct ncclAsyncJob* job_);

// GDRCOPY support: Off by default
NCCL_PARAM(GdrCopyEnable, "GDRCOPY_ENABLE", 0);
NCCL_PARAM(IgnoreNetMismatch, "IGNORE_NET_MISMATCH", 1);
NCCL_PARAM(IgnoreCollNetMismatch, "IGNORE_COLLNET_MISMATCH", 0);

// GDRCOPY support
gdr_t ncclGdrCopy = NULL;

ncclResult_t initGdrCopy() {
  if (ncclParamGdrCopyEnable() == 1) {
    ncclGdrCopy = ncclGdrInit();
    if (ncclGdrCopy == NULL && ncclGdrInternalDmaBufRequired()) {
      WARN("NCCL_GDRCOPY_USE_INTERNAL_DMABUF=1 but NCCL internal DMA-BUF mmap backend could not initialize");
      return ncclSystemError;
    }
  }
  return ncclSuccess;
}

// [RCCL] Upstream NCCL 2.29 moved the CPU stack-size handling into
// ncclOsInitialize() (see src/os/linux.cc); we delegate to that here so the
// rest of init.cc can keep calling setCpuStackSize() unchanged.
static ncclResult_t setCpuStackSize() {
  return ncclOsInitialize();
}

static ncclResult_t initResult = ncclSuccess;
static std::once_flag initOnceFlag;

ncclResult_t checkHsaEnvSetting() {
  // get user-specified value for `HSA_NO_SCRATCH_RECLAIM`
  const char* hsaScratchEnv = getenv("HSA_NO_SCRATCH_RECLAIM");

  int hipRuntimeVersion = 0;
  // hipVer is an integer e.g., 6.2.41133 -> 60241133
  CUDACHECK(hipRuntimeGetVersion(&hipRuntimeVersion));

  const int firmwareVersion = getFirmwareVersion();

  hipDeviceProp_t devProp;
  // use GPU0 should be good enough
  CUDACHECK(hipGetDeviceProperties(&devProp, 0));

  INFO(NCCL_INIT, "Hipruntime version: %d, firmware version: %d", hipRuntimeVersion, firmwareVersion);
  if (!validHsaScratchEnvSetting(hsaScratchEnv, hipRuntimeVersion, firmwareVersion, devProp.gcnArchName)) {
    WARN("HSA_NO_SCRATCH_RECLAIM=1 must be set to avoid performance degradation with the current HIP configuration. "
         "(Runtime version:%d, GPU Firmware version:%d)",
         hipRuntimeVersion, firmwareVersion);
  }
  return ncclSuccess;
}

// Fail the job if build flag HIP_HOST_UNCACHED_MEMORY is not set on mi350x
ncclResult_t checkHostUncacheMemSetting(struct ncclComm* comm) {
#if defined(HIP_HOST_UNCACHED_MEMORY)
  return ncclSuccess;
#else
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950")) {
    ERROR("Build flag HIP_HOST_UNCACHED_MEMORY must be set to avoid memory corruption on mi350x");
    return ncclSystemError;
  }
  return ncclSuccess;
#endif
}

static void initOnceFunc() {
  NCCLCHECKGOTO(checkHsaEnvSetting(), initResult, exit);
  initEnv();
  // [RCCL] setCpuStackSize() is RCCL's wrapper around upstream's ncclOsInitialize().
  NCCLCHECKGOTO(setCpuStackSize(), initResult, exit);
  // [RCCL] bootstrapRoot() raises this only in the process that hosts the root thread. Best effort.
  (void)ncclOsSetFilesLimit();
  NCCLCHECKGOTO(initGdrCopy(), initResult, exit);
  // Always initialize bootstrap network
  NCCLCHECKGOTO(bootstrapNetInit(), initResult, exit);

#ifndef NVTX_NO_IMPL
  initNvtxRegisteredEnums();
#endif
exit:;
}

static ncclResult_t ncclInit() {
  // Register atexit handler to detect process shutdown. This must happen
  // early so the handler runs BEFORE HIP runtime static destructors.
  rcclRegisterShutdownHandler();

  char strValue[2048];
  NCCLCHECK(ncclOsTopoGetStrFromSys("/proc/sys/kernel", "numa_balancing", strValue, sizeof(strValue)));
  if (strcmp(strValue, "1") == 0)
    WARN("NUMA auto balancing enabled which can lead to variability in the RCCL performance! Disable by \"sudo sysctl "
         "kernel.numa_balancing=0\"");
  NCCLCHECK(ncclOsTopoGetStrFromSys("/proc", "version", strValue, sizeof(strValue)));
  char *verStr, *state;
  verStr = strtok_r(strValue, " ", &state);
  for (int i = 0; i < 2 && verStr != NULL; i++) {
    verStr = strtok_r(NULL, " ", &state);
  }
  // A failed read is reported as "" and ncclSuccess. Fewer than three tokens also leaves
  // verStr NULL, and strstr(NULL) would SIGSEGV. This runs before call_once, so the failure
  // is not latched.
  if (verStr == NULL) {
    WARN("Could not read kernel version from /proc/version");
    return ncclSystemError;
  }
  INFO(NCCL_INIT, "Kernel version: %s", verStr);
  if (strstr(verStr, "cray") == NULL) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) ecx = 0; // cpuid not supported
#else
    unsigned int ecx = 0;
#endif
    NCCLCHECK(ncclOsTopoGetStrFromSys("/sys/devices/virtual/dmi/id", "bios_version", strValue, sizeof(strValue)));
    // Check BIOS string and hypervisor presence on ecx bit 31
    if (strncmp("Hyper-V UEFI Release", strValue, 20) != 0 && (ecx & (1u << 31)) == 0) {
      char cmdline[2048] = {0};
      const char* cmdlinePtr = NULL;
      FILE* file = fopen("/proc/cmdline", "r");
      if (file != NULL) {
        size_t len = fread(cmdline, 1, sizeof(cmdline) - 1, file);
        if (len > 0 && ferror(file) == 0) {
          cmdline[len] = '\0';
          cmdlinePtr = cmdline;
        }
        fclose(file);
      }
      if (!ncclIommuPassthroughOk(cmdlinePtr))
        WARN("Missing \"iommu=pt\" from kernel command line which can lead to system instablity or hang!");
    }
#ifndef HIP_UNCACHED_MEMORY
    char* env = getenv("HSA_FORCE_FINE_GRAIN_PCIE");
    if (env == NULL || strcmp(env, "1") != 0)
      WARN("Missing \"HSA_FORCE_FINE_GRAIN_PCIE=1\" from environment which can lead to low RCCL performance, system "
           "instablity or hang!");
#endif
  }
  std::call_once(initOnceFlag, initOnceFunc);
  return initResult;
}

static ncclResult_t envInitResult = ncclSuccess;
static std::once_flag envInitOnceFlag;

static void envInitOnceFunc() {
  NCCLCHECKGOTO(ncclEnvPluginInit(), envInitResult, exit);
exit:;
}

ncclResult_t ncclInitEnv() {
  std::call_once(envInitOnceFlag, envInitOnceFunc);
  return envInitResult;
}

NCCL_API(ncclResult_t, ncclGetVersion, int* version);
ncclResult_t ncclGetVersion_impl(int* version) {
  Recorder::instance().record("GetVersion");
  if (version == NULL) return ncclInvalidArgument;
  *version = NCCL_VERSION_CODE;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetUniqueId, ncclUniqueId* out);
ncclResult_t ncclGetUniqueId_impl(ncclUniqueId* out) {
  NCCLCHECK(ncclInitEnv());
  NCCLCHECK(ncclInit());
  NCCLCHECK(PtrCheck(out, "GetUniqueId", "out"));
  struct ncclBootstrapHandle handle;
  NCCLCHECK(bootstrapGetUniqueId(&handle, NULL));
  // ncclUniqueId and bootstrapHandle don't have the same size and alignment
  // reset to 0 to avoid undefined data
  memset(out, 0, sizeof(*out));
  // copy to avoid alignment mismatch
  memcpy(out, &handle, sizeof(handle));
  (void)Recorder::instance().record(rrGetUniqueId, -1, -1, out);
  TRACE_CALL("ncclGetUniqueId(0x%llx)", (unsigned long long)getHash(out->internal, NCCL_UNIQUE_ID_BYTES));
  return ncclSuccess;
}

// Prevent compiler from optimizing out these operations
#if defined(_MSC_VER)
#define NCCL_NO_OPTIMIZE
#elif defined(__clang__)
#define NCCL_NO_OPTIMIZE __attribute__((optnone))
#else
#define NCCL_NO_OPTIMIZE __attribute__((optimize("O0")))
#endif

void NCCL_NO_OPTIMIZE commPoison(ncclComm_t comm) {
  // Important that this does not trash intraComm0.
  comm->rank = comm->cudaDev = comm->busId = comm->nRanks = -1;
  comm->startMagic = comm->endMagic = 0;
}

RCCL_PARAM_DECLARE(EnableProxyTrace);
RCCL_PARAM(EnableProxyTrace, "ENABLE_PROXY_TRACE", 0);

extern int64_t ncclParamLaunchOrderImplicit();

#undef NCCL_NO_OPTIMIZE

static ncclResult_t ncclDestructorFnFree(struct ncclDestructor* dtor) {
  free(dtor->obj);
  return ncclSuccess;
}
void ncclCommPushFree(struct ncclComm* comm, void* obj) {
  struct ncclDestructor* dtor = ncclMemoryStackAlloc<struct ncclDestructor>(&comm->memPermanent);
  dtor->fn = ncclDestructorFnFree;
  dtor->obj = obj;
  dtor->comm = comm;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static ncclResult_t ncclDestructorFnCudaFree(struct ncclDestructor* dtor) {
  NCCLCHECK(ncclCudaFree(dtor->obj, dtor->comm->memManager));
  return ncclSuccess;
}
void ncclCommPushCudaFree(struct ncclComm* comm, void* obj) {
  struct ncclDestructor* dtor = ncclMemoryStackAlloc<struct ncclDestructor>(&comm->memPermanent);
  dtor->fn = ncclDestructorFnCudaFree;
  dtor->obj = obj;
  dtor->comm = comm;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static ncclResult_t ncclDestructorFnCudaHostFree(struct ncclDestructor* dtor) {
  NCCLCHECK(ncclCudaHostFree(dtor->obj));
  return ncclSuccess;
}
void ncclCommPushCudaHostFree(struct ncclComm* comm, void* obj) {
  struct ncclDestructor* dtor = ncclMemoryStackAlloc<struct ncclDestructor>(&comm->memPermanent);
  dtor->fn = ncclDestructorFnCudaHostFree;
  dtor->obj = obj;
  dtor->comm = comm;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static ncclResult_t ncclDestructorFnCudaGdrFree(struct ncclDestructor* dtor) {
  NCCLCHECK(ncclGdrCudaFree(dtor->obj, dtor->comm->memManager));
  return ncclSuccess;
}
void ncclCommPushCudaGdrFree(struct ncclComm* comm, void* handle) {
  struct ncclDestructor* dtor = ncclMemoryStackAlloc<struct ncclDestructor>(&comm->memPermanent);
  dtor->fn = ncclDestructorFnCudaGdrFree;
  dtor->obj = handle;
  dtor->comm = comm;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static ncclResult_t commFree(ncclComm_t comm) {
  int abort = 0;
  ncclResult_t ret = ncclSuccess;
  /* commFree() should not involve any sync among ranks. */
  if (comm == NULL) return ncclSuccess;

  NCCLCHECK(rcclDirectA2aAllReduceCommFini(comm));
  NCCLCHECK(ncclCeFinalize(comm));
  NCCLCHECK(ncclRmaCeFinalize(comm));

  // AlltoAllv staging is allocated for single-node CE and multi-node hier CE.
  if (comm->localSizes != nullptr) {
    NCCLCHECK(ncclMemFree(comm->localSizes));
    comm->localSizes = nullptr;
  }
  if (comm->gatheredSizes != nullptr) {
    NCCLCHECK(ncclMemFree(comm->gatheredSizes));
    comm->gatheredSizes = nullptr;
  }
  // tempBuff is allocated per-communicator for direct ReduceScatter on gfx950.
  // It is owned by the communicator; free it during communicator teardown.
  if (comm->tempBuff) {
    NCCLCHECK(ncclCudaFree(comm->tempBuff, comm->memManager));
    comm->tempBuff = nullptr;
  }

  // [RCCL] fp8 widened ReduceScatter scratch (see rcclFp8RsWidenScratch).
  NCCLCHECK(rcclFp8RsWidenReleaseScratch(comm));

  // Free hierarchical AG/RS resources
  if (comm->hierarchicalTempBuffer) {
    NCCLCHECK(ncclCudaFree(comm->hierarchicalTempBuffer, comm->memManager));
    comm->hierarchicalTempBuffer = nullptr;
  }
  if (comm->hierarchicalIntraComm) {
    NCCLCHECK(ncclCommDestroy(comm->hierarchicalIntraComm));
    comm->hierarchicalIntraComm = nullptr;
  }
  if (comm->hierarchicalInterComm) {
    NCCLCHECK(ncclCommDestroy(comm->hierarchicalInterComm));
    comm->hierarchicalInterComm = nullptr;
  }
  comm->hierarchicalCommsInitialized = false;
  NCCLCHECK(rcclHostHierTeardown(comm));

  if (comm->symmetricSupport) {
    ncclResult_t finalizeResult = ncclSymkFinalize(comm);
    if (ret == ncclSuccess) ret = finalizeResult;
  }
  // Self-guarded no-op if the GIN-SDMA path was never used. Must precede ncclDevrFinalize.
  NCCLCHECK(ncclGinAllGatherFinalize(comm));
  NCCLCHECK(ncclGinA2AFinalize(comm));
  NCCLCHECK(ncclGinAllReduceFinalize(comm));

  // RCCL: !symmetricSupport comms still init devrState via the non-sym window-register path (dev_runtime.cc), so finalize unconditionally to free lsaRankList.
  NCCLCHECK(ncclDevrFinalize(comm));
  NCCLCHECK(ncclRasCommFini(comm));

  /* in commReclaim, we have guaranteed only last rank which calls ncclCommDestroy() will
   * free all intra-process communicators; therefore, we only need to focus on local
   * resource cleanup in commFree(). */
  if (comm->proxyState && comm->proxyRefCountOld == 0 && comm->proxyState->thread.joinable()) {
    comm->proxyState->thread.join();
    if (comm->proxyState->threadUDS.joinable()) {
      // UDS support
      comm->proxyState->threadUDS.join();
    }
  }

  // Free any pending suspend/resume tasks
  while (!ncclIntruQueueEmpty(&comm->suspendTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->suspendTaskQueue);
    free(task);
  }
  while (!ncclIntruQueueEmpty(&comm->resumeTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->resumeTaskQueue);
    free(task);
  }

  if (comm->memPool) CUDACHECK(cudaMemPoolDestroy(comm->memPool));

  delete[] comm->userRedOps;

  free(comm->connectSend);
  free(comm->connectRecv);

  ncclProfilerProxyTraceDumpIfAny(comm->profilerContext);

  free(comm->peerInfo);
  if (comm->topo) ncclTopoFree(comm->topo);
  if (comm->nodeRanks) {
    for (int n = 0; n < comm->nNodes; n++) free(comm->nodeRanks[n].localRankToRank);
    free(comm->nodeRanks);
  }
  free(comm->rankToNode);
  free(comm->rankToLocalRank);
  free(comm->collNetHeads);
  free(comm->clique.ranks);

  if (ncclDdaUseFabricPath(comm)) {
    NCCLCHECK(ncclDdaFabricCommFini(comm));
  } else {
    NCCLCHECK(ncclDdaIpcCommFini(comm));
  }

  if (comm->bootstrap) NCCLCHECK(bootstrapClose(comm->bootstrap));

  for (int channel = 0; channel < MAXCHANNELS; channel++)
    NCCLCHECK(freeChannel(comm->channels + channel, comm->nRanks, 1, comm->localRanks, comm));

  if (comm->doneEvent != NULL) CUDACHECK(hipEventDestroy(comm->doneEvent));

  // GIN may use proxy. We need to finalize it before destroying the proxy.
  // closeColl and last-ref plugin-finalize errors are recorded in ret and returned
  // after the sharedRes frees. The first recorded error wins. ncclRmaProxyFinalize
  // still returns immediately: a proxy failure aborts the rest of commFree.
  NCCLCHECKIGNORE(ncclGinHostFinalize(comm), ret);
  NCCLCHECK(ncclRmaProxyFinalize(comm));

  int sharedResRefCount = 0;
  if (comm->sharedRes) {
    sharedResRefCount = ncclAtomicRefCountDecrement(&comm->sharedRes->refCount);
    if (sharedResRefCount == 0) {
      // Last-ref plugin finalize. Keep ret when an earlier step already
      // failed; otherwise record this error. The sharedRes frees below still run.
      NCCLCHECKIGNORE(ncclGinFinalize(comm), ret);
      for (int c = 0; c < MAXCHANNELS; c++) {
        if (comm->sharedRes->peers[c]) free(comm->sharedRes->peers[c]);
        if (comm->sharedRes->devPeers[c]) ncclCudaFree(comm->sharedRes->devPeers[c], comm->memManager);
      }
      free(comm->sharedRes->tpRankToLocalRank);
      NCCLCHECK(ncclStrongStreamDestruct(&comm->sharedRes->hostStream));
      NCCLCHECK(ncclStrongStreamDestruct(&comm->sharedRes->deviceStream));
      NCCLCHECK(ncclUncapturedStreamPoolDestroy(&comm->sharedRes->uncapturedStreamPool));
      if (comm->sharedRes->launchEvent) CUDACHECK(cudaEventDestroy(comm->sharedRes->launchEvent));
      if (comm->sharedRes->scratchEvent) CUDACHECK(cudaEventDestroy(comm->sharedRes->scratchEvent));
      NCCLCHECK(ncclProxyDestroy(comm));
      // sharedRes is allocated with ncclCalloc (malloc); free() it here to avoid mismatch.
      free(comm->sharedRes);
    }
  }

  // Must run before the destructor loop frees the host-pinned workStarted/workCompleted/workPhases
  // the profiler thread polls, and before the free(comm->abortFlag) it loads through pt->abortFlag.
  NCCLCHECK(ncclProfilerThreadDestroy(comm));

  struct ncclDestructor* dtor = comm->destructorHead;
  while (dtor != nullptr) {
    ncclResult_t dtorResult = dtor->fn(dtor);
    if (ret == ncclSuccess) ret = dtorResult;
    dtor = dtor->next;
  }

  ncclMemoryStackDestruct(&comm->memScoped);
  ncclMemoryStackDestruct(&comm->memPermanent);

  abort = COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire);
  if (ncclAtomicRefCountDecrement(comm->abortFlagRefCount) == 0) {
    free(comm->abortFlag);
    NCCLCHECK(ncclCudaHostFree((void*)comm->abortFlagDev));
    free(comm->abortFlagRefCount);
  }
  free((void*)comm->config.netName);

  free(comm->topParentRanks);
  free(comm->topParentLocalRanks);
  free(comm->gproxyConn);
  free(comm->archName);

  NCCLCHECK(ncclRegCleanup(comm));

#if CUDART_VERSION >= 12010
  // Release the shared NVLS MC group only after the registration cache is cleaned.
  NCCLCHECK(ncclNvlsFree(comm));
#endif

  // Safety net: release the side stream if init failed/aborted before it was
  // released on the normal init-completion path. No-op after normal success.
  if (comm->sideStreamAcquired) {
    NCCLCHECK(ncclSideStreamRelease(comm->cudaDev, comm->sideStreamPriority));
    comm->sideStreamAcquired = false;
  }

  // Destroy dynamic memory manager only after all device memory has been released. RCCL previously
  // deferred this to just after the destructor loop; upstream's slot here is strictly later and still
  // satisfies that requirement (all ncclCudaFree callers have run by now).
  NCCLCHECK(ncclMemManagerDestroy(comm));

  TRACE_CALL("%s(%p)", (abort ? "ncclCommAbort" : "ncclCommDestroy"), comm);
  INFO(NCCL_DESTROY, "comm %p rank %d nranks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - %s COMPLETE", comm,
       comm->rank, comm->nRanks, comm->cudaDev, comm->busId, comm->commHash, abort ? "Abort" : "Destroy");

  commPoison(comm); // poison comm before free to avoid comm reuse.
  NCCLCHECK(ncclProfilerPluginFinalize(comm));
  if (sharedResRefCount == 0) {
    NCCLCHECK(ncclNetFinalize(comm));
    NCCLCHECK(ncclRmaFinalize(comm));
  }
  if (comm->context) {
    ncclCudaContextDrop(comm->context);
    INFO(NCCL_INIT, "cudaDev %d context tracking destroyed", comm->cudaDev);
  }
  free(comm);

  return ret;
}

ncclResult_t ncclUncapturedStreamPoolAcquire(struct ncclUncapturedStreamPool* pool, cudaStream_t* stream) {
  ncclResult_t ret = ncclSuccess;
  struct ncclUncapturedStreamPoolNode* tail = nullptr;
  for (struct ncclUncapturedStreamPoolNode* node = pool->head; node != nullptr; node = node->next) {
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(node->stream, &status));
    if (status == cudaStreamCaptureStatusNone) {
      *stream = node->stream;
      return ncclSuccess;
    }
    tail = node;
  }

  struct ncclUncapturedStreamPoolNode* node = nullptr;
  NCCLCHECK(ncclCalloc(&node, 1));
  CUDACHECKGOTO(cudaStreamCreateWithFlags(&node->stream, cudaStreamNonBlocking), ret, fail);
  if (tail == nullptr) {
    pool->head = node;
  } else {
    tail->next = node;
  }
  *stream = node->stream;
  return ncclSuccess;

fail:
  free(node);
  return ret;
}

ncclResult_t ncclUncapturedStreamPoolDestroy(struct ncclUncapturedStreamPool* pool) {
  while (pool->head != nullptr) {
    struct ncclUncapturedStreamPoolNode* node = pool->head;
    pool->head = node->next;
    CUDACHECK(cudaStreamDestroy(node->stream));
    free(node);
  }
  return ncclSuccess;
}

RCCL_PARAM(P2pNetDisable, "P2P_NET_DISABLE", 1);
RCCL_PARAM(PivotAlltoallEnable, "PIVOT_ALLTOALL_ENABLE", 1);
RCCL_PARAM(LL128ForceEnable, "LL128_FORCE_ENABLE", 0);
NCCL_PARAM(AggChannelSize, "AGG_CHANNEL_SIZE", -2);
NCCL_PARAM(DisableGraphHelper, "GRAPH_HELPER_DISABLE", 0);
// GDRCOPY support: FIFO_ENABLE when enabled locates a workFifo in CUDA memory
NCCL_PARAM(GdrCopyFifoEnable, "GDRCOPY_FIFO_ENABLE", 1);
#define NCCL_WORK_FIFO_BYTES_DEFAULT (1 << 22)
NCCL_PARAM(WorkFifoBytes, "WORK_FIFO_BYTES", NCCL_WORK_FIFO_BYTES_DEFAULT);
NCCL_PARAM(WorkArgsBytes, "WORK_ARGS_BYTES", INT64_MAX);
enum ncclLaunchMode ncclParamLaunchMode;

// Detect DMA-BUF support
static ncclResult_t dmaBufSupported(struct ncclComm* comm) {
  if (comm->ncclNet->regMrDmaBuf == NULL || rocmLibraryInit() != ncclSuccess) return ncclInternalError;
#if CUDA_VERSION >= 11070
  int flag = 0;
  CUdevice dev;
  int cudaDriverVersion;
  CUDACHECK(cudaDriverGetVersion(&cudaDriverVersion));
  if (CUPFN(cuDeviceGet) == NULL || cudaDriverVersion < 11070) return ncclInternalError;
  CUCHECK(cuDeviceGet(&dev, comm->cudaDev));
  // Query device to see if DMA-BUF support is available
  (void)CUPFN(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev));
  if (flag == 0) return ncclInternalError;
  INFO(NCCL_INIT, "DMA-BUF is available on GPU device %d", comm->cudaDev);
  return ncclSuccess;
#else
  return pfn_hsa_amd_portable_export_dmabuf != NULL ? ncclSuccess : ncclInternalError;
#endif
  return ncclInternalError;
}

ncclResult_t ncclCommEnsureReady(ncclComm_t comm) {
  /* comm must be ready, or error will be reported */
  ncclResult_t ret = ncclSuccess;
  if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) {
    // Claim the link so only one thread ever reaps it, and so the comm is left
    // without a pointer to a job that abort may destroy.
    struct ncclGroupJob* groupJob =
      COMPILER_ATOMIC_EXCHANGE(&comm->groupJob, static_cast<struct ncclGroupJob*>(nullptr), std::memory_order_acq_rel);
    ncclGroupJobAbort(groupJob);
  } else {
    NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
    if (ret == ncclInProgress) {
      WARN("Attempt to use communicator before the previous operation returned ncclSuccess");
      ret = ncclInvalidArgument;
      goto exit;
    }
    /* if ret is not ncclInProgress, we just keep it. */
  }

exit:
  return ret;
}

RCCL_PARAM(InjectFaults, "INJECT_FAULTS", 0);

static ncclResult_t commAlloc(struct ncclComm* comm, struct ncclComm* parent, int ndev, int rank) {
  if (ndev < 1) {
    WARN("invalid device count (%d) requested", ndev);
    return ncclInvalidArgument;
  }
  if (rank >= ndev || rank < 0) {
    WARN("rank %d exceeds ndev=%d", rank, ndev);
    return ncclInvalidArgument;
  }

  ncclMemoryStackConstruct(&comm->memPermanent);
  ncclMemoryStackConstruct(&comm->memScoped);
  comm->destructorHead = nullptr;

  comm->ddaIpcMemHandler = nullptr;
  comm->ddaScratch = nullptr;
  comm->ddaScratchBytes = 0;
  comm->ddaScratchIsVmm = false;
  comm->ddaPeerPtrsDev = nullptr;
  comm->ddaPeerPtrsHost = nullptr;
  comm->ddaRegionLL = {};
  comm->ddaRegionLL128 = {};
  comm->ddaFabricScratchBase = nullptr;
  comm->ddaFabricScratchTotalBytes = 0;
  comm->ddaIpcBarrierState = nullptr;
  comm->ddaFabricBarrierState = nullptr;
  comm->ddaFabricMemHandler = nullptr;
  comm->ddaFabricMaxBlocks = 0;
  comm->ddaLLEpochDev = nullptr;
  comm->ddaLLEpochLen = 0;
  comm->directA2aScratch = nullptr;
  comm->directA2aScratchBytes = 0;
  comm->directA2aMaxBytes = 0;
  comm->directA2aOneShotBytes = 0;
  comm->directA2aGraph = false;

  comm->rank = rank;
  comm->nRanks = ndev;
  comm->pxnDisable = RCCL_VALUE_UNSET;
  comm->p2pNetChunkSize = RCCL_VALUE_UNSET;

  comm->hierarchicalIntraComm = nullptr;
  comm->hierarchicalInterComm = nullptr;
  comm->hierarchicalEligible = false;
  comm->hierarchicalLazyCalls = 0;
  comm->hierarchicalCommsInitialized = false;
  comm->hierarchicalTempBuffer = nullptr;
  comm->hostHier = nullptr;
  comm->hostHierState = rcclHostHierUnprobed;
  // Enable PAT for interComm hierarchical collectives
  comm->forcePatEnable = (parent != nullptr) ? parent->forcePatEnable : false;
  comm->patSharedQps = rcclParamPatSharedQps() != 0;

  // Try to create a CUDA object right away. If there is something wrong with
  // the device we're on (failure cause #1) , better know it early.
  CUDACHECK(cudaGetDevice(&comm->cudaDev));
  comm->compCap = ncclCudaCompCap();

  if (parent == NULL || !parent->shareResources) {
    struct ncclSharedResources* sharedRes = NULL;
    NCCLCHECK(ncclCalloc(&sharedRes, 1));
    sharedRes->owner = comm;
    sharedRes->refCount = 1;
    comm->sharedRes = sharedRes;
    sharedRes->uncapturedStreamPool.head = nullptr;
    sharedRes->tpNRanks = comm->nRanks;
    NCCLCHECK(ncclCalloc(&sharedRes->tpRankToLocalRank, comm->nRanks));
    NCCLCHECK(ncclStrongStreamConstruct(&sharedRes->deviceStream));
    NCCLCHECK(ncclStrongStreamConstruct(&sharedRes->hostStream));
    CUDACHECK(cudaEventCreateWithFlags(&sharedRes->launchEvent, cudaEventDisableTiming));
    CUDACHECK(cudaEventCreateWithFlags(&sharedRes->scratchEvent, cudaEventDisableTiming));
    NCCLCHECK(ncclNetInit(comm));
    NCCLCHECK(ncclRmaInit(comm));
    NCCLCHECK(ncclGinInit(comm));
  } else {
    comm->sharedRes = parent->sharedRes;
    ncclAtomicRefCountIncrement(&parent->sharedRes->refCount);
    NCCLCHECK(ncclNetInitFromParent(comm, parent));
    NCCLCHECK(ncclRmaInitFromParent(comm, parent));
    NCCLCHECK(ncclGinInitFromParent(comm, parent));
  }

  INFO(NCCL_INIT, "Using network %s", comm->ncclNet->name);

  if (parent && parent->shareResources) {
    if (parent->ncclNet != comm->ncclNet) {
      WARN("Split shares resources, but parent comm netName %s is different from child comm netName %s",
           parent->ncclNet->name, comm->ncclNet->name);
      return ncclInvalidUsage;
    }
  }
  // Try to create a CUDA object right away. If there is something wrong with
  // the device we're on (failure cause #1) , better know it early.
  hipEvent_t doneEvent;
  CUDACHECK(hipEventCreateWithFlags(&doneEvent, hipEventDisableTiming));

  comm->doneEvent = doneEvent;
  comm->lastStreamTag = 0;
  comm->addonStopEvent = nullptr;

  // RCCL: acquire a scoped side stream for init-time allocations. It is
  // released once init completes (see ncclCommInitRankFunc) so it does not hold
  // a scarce GPU hardware queue through the steady-state collective phase.
  comm->sideStreamPriority = 0;
  NCCLCHECK(ncclSideStreamAcquire(comm->cudaDev, comm->sideStreamPriority));
  comm->sideStreamAcquired = true;

  NCCLCHECK(ncclCudaContextTrack(&comm->context, comm->config.launchOrderImplicit, comm->commHash));
  INFO(NCCL_INIT, "cudaDev %d context tracking created", comm->cudaDev);

  NCCLCHECK(getBusId(comm->cudaDev, &comm->busId));
  char busId[] = "0000:00:00.0";
  NCCLCHECK(int64ToBusId(comm->busId, busId));

#ifdef USE_AMDSMI
  NCCLCHECK(amd_smi_init());
  NCCLCHECK(amd_smi_getDeviceIndexByPciBusId(busId, (unsigned int*)&comm->nvmlDev));
  // Opt-in via RCCL_FABRIC_TELEMETRY_ENABLE, and a no-op otherwise. Only this
  // comm's own device is sampled, so a rank does not report on GPUs it never uses.
  // commHash is assigned before commAlloc on both init paths, and rank at the top of
  // this function, so both are set here.
  NCCLCHECK(amd_smi_fabricTelemetryAcquire((uint32_t)comm->nvmlDev, comm->commHash, comm->rank,
                                           &comm->fabricTelemetryAcquired));
#else
  NCCLCHECK(rocm_smi_init());
  NCCLCHECK(rocm_smi_getDeviceIndexByPciBusId(busId, (unsigned int*)&comm->nvmlDev));
#endif
  TRACE(NCCL_INIT, "comm %p rank %d nranks %d cudaDev %d busId %lx compCap %d", comm, rank, ndev, comm->cudaDev,
        comm->busId, comm->compCap);

  comm->dmaBufSupport = (dmaBufSupported(comm) == ncclSuccess) ? true : false;
  // RCCL: only IB-MSEG registers one MR per segment for fd -1; split comms resolve the same net here.
  comm->rcclMultiSegNet = rcclMultiSegOn(comm->ncclNet == &ncclNetIbMseg);
  // RCCL: a child comm takes the parent's RMA flag; a non-shared split re-inits RMA later but picks the same backend.
  comm->rcclMultiSegRma =
      parent ? parent->rcclMultiSegRma : rcclMultiSegOn(comm->rmaState.rmaProxyState.ncclRma == &IbMsegRmaIbProxy);

  // Initialize memory manager
  if (parent && parent->shareResources && parent->memManager) {
    // Share parent's memory manager
    comm->memManager = parent->memManager;
    ncclAtomicRefCountIncrement(&comm->memManager->refCount);
    INFO(NCCL_INIT, "MemManager: Shared from parent, refCount=%d", comm->memManager->refCount);
  } else {
    // Create new memory manager
    NCCLCHECK(ncclMemManagerInit(comm));
  }

  if (rcclParamInjectFaults() != 0) {
#ifdef ENABLE_FAULT_INJECTION
    comm->faults = rcclParamInjectFaults();
    if (comm->rank == 0) INFO(NCCL_INIT, "Enabled RCCL faults injection with value 0x%lx", comm->faults);
#else
    WARN("Ignore faults injection of value 0x%lx as RCCL is not compiled to support it", rcclParamInjectFaults());
#endif
  }

  memset(comm->collNetSupportMatrix, 0, sizeof(comm->collNetSupportMatrix));

  ncclMemoryPoolConstruct(&comm->memPool_ncclKernelPlan);
  ncclMemoryPoolConstruct(&comm->memPool_ncclProxyOp);
  ncclMemoryPoolConstruct(&comm->memPool_ncclRawTask);

  comm->preconnectNext = reinterpret_cast<struct ncclComm*>(0x1);

  static_assert(MAXCHANNELS <= sizeof(*comm->connectSend) * 8,
                "comm->connectSend must have enough bits for all channels");
  static_assert(MAXCHANNELS <= sizeof(*comm->connectRecv) * 8,
                "comm->connectRecv must have enough bits for all channels");
  NCCLCHECK(ncclCalloc(&comm->connectSend, comm->nRanks * NCCL_MAX_CONNS));
  NCCLCHECK(ncclCalloc(&comm->connectRecv, comm->nRanks * NCCL_MAX_CONNS));

  // Mark channels as non initialized.
  for (int c = 0; c < MAXCHANNELS; c++) comm->channels[c].id = -1;
  // for bcast: init the ringTasks and min/max bcast peer
  comm->ringTasks = ncclMemoryStackAlloc<void*>(&comm->memPermanent, comm->nRanks);
  comm->planner.bcast_info.minBcastPeer = INT_MAX;
  comm->planner.bcast_info.maxBcastPeer = INT_MIN;

  CUDACHECK(hipDeviceGetAttribute(&comm->WarpSize, hipDeviceAttributeWarpSize, comm->cudaDev));
  if (comm->topParentRanks == NULL) {
    NCCLCHECK(ncclCalloc(&comm->topParentRanks, comm->nRanks));
    for (int i = 0; i < comm->nRanks; ++i) comm->topParentRanks[i] = i;
  }

  ncclIntruQueueMpscConstruct(&comm->callbackQueue);
  ncclIntruQueueConstruct(&comm->legacyRegCleanupQueue);
  ncclIntruQueueConstruct(&comm->ceInitTaskQueue);
  ncclIntruQueueConstruct(&comm->suspendTaskQueue);
  ncclIntruQueueConstruct(&comm->resumeTaskQueue);
  ncclIntruQueueConstruct(&comm->rawTaskQueue.genericQueue);
  ncclIntruQueueConstruct(&comm->rawTaskQueue.bcastQueue);
  ncclIntruQueueConstruct(&comm->classifiedTaskQueues.symTaskQueue);
  ncclIntruQueueConstruct(&comm->classifiedTaskQueues.legacyTaskQueue);
  ncclIntruQueueConstruct(&comm->classifiedTaskQueues.allgathervTaskQueue);
  ncclIntruQueueConstruct(&comm->classifiedTaskQueues.p2pTaskQueue);
  ncclIntruQueueConstruct(&comm->classifiedTaskQueues.rmaTaskQueue);
  ncclIntruQueueConstruct(&comm->classifiedTaskQueues.ceTaskQueue);
  ncclIntruQueueConstruct(&comm->mgmtTaskQueue);

  comm->regCache.pageSize = ncclOsGetPageSize();

  {
    int memoryPoolsSupported = 0;
    CUDACHECK(cudaDeviceGetAttribute(&memoryPoolsSupported, cudaDevAttrMemoryPoolsSupported, comm->cudaDev));
    if (memoryPoolsSupported) {
      cudaMemPoolProps props = {};
      props.allocType = cudaMemAllocationTypePinned;
      props.handleTypes = cudaMemHandleTypeNone;
      props.location.type = cudaMemLocationTypeDevice;
      props.location.id = comm->cudaDev;
      props.maxSize = ncclOsGetCommMempoolMaxSize();
      CUDACHECK(cudaMemPoolCreate(&comm->memPool, &props));
      uint64_t releaseThreshold = ~uint64_t(0);
      CUDACHECK(cudaMemPoolSetAttribute(comm->memPool, cudaMemPoolAttrReleaseThreshold, &releaseThreshold));
    } else {
      INFO(NCCL_INIT, "CUDA memory pools are not supported on device %d; using synchronous allocations", comm->cudaDev);
    }
  }

  ncclIntruQueueConstruct(&comm->eventCallbackQueue);

  return ncclSuccess;
}

// Scale of the device globaltimer() to nanoseconds. On AMD that is wall_clock64(), which ticks at the device's
// wall-clock rate; if the rate is unavailable the counters keep working with timestamps in raw ticks.
static struct ncclGpuTimerScale progressCounterGpuTimerScale(int cudaDev) {
  struct ncclGpuTimerScale scale = {1, 0};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  const int rateKHz = GetDeviceWallClockRateInKhz(cudaDev);
  if (rateKHz <= 0) {
    INFO(NCCL_RAS,
         "NCCL progress counters: GPU wall-clock rate unavailable on cudaDev %d; completion timestamps are in raw "
         "GPU timer ticks",
         cudaDev);
    return scale;
  }
  const uint32_t nsPerMs = 1000000;
  scale.nsPerTick = nsPerMs / (uint32_t)rateKHz;
  scale.nsPerTickFrac = (uint32_t)(((uint64_t)(nsPerMs % (uint32_t)rateKHz) << 32) / (uint32_t)rateKHz);
#endif
  return scale;
}

static int64_t progressCounterCalibrateGpuTimer(struct ncclComm* comm, cudaStream_t deviceStream,
                                                struct ncclGpuTimerScale scale) {
  if (comm->cudaDev < 0 || comm->cudaDev >= kRasMaxCudaDevices) return 0;

  // Cache the CPU/GPU timer offset per device. Failed calibrations are retried.
  static std::mutex mutex;
  static int64_t offsets[kRasMaxCudaDevices] = {};
  int64_t offsetNs;
  {
    std::lock_guard<std::mutex> lock(mutex);
    offsetNs = offsets[comm->cudaDev];
  }
  if (offsetNs != 0) return offsetNs;

  // The kernel records globaltimer() between two clockNano() reads; scale it like the completion timestamps.
  extern __global__ void ncclProgressCounterCaptureGpuTime(uint64_t* out);
  bool measured = false;
  uint64_t* dGpuTicks = nullptr;
  uint64_t hGpuTicks = 0;
  if (ncclCudaCalloc(&dGpuTicks, 1, comm->memManager) == ncclSuccess) {
    // Drain earlier initialization work before starting the CPU/GPU clock
    // bracket. Otherwise its queueing delay would bias the midpoint estimate.
    if (cudaStreamSynchronize(deviceStream) == cudaSuccess) {
      int64_t cpu0 = (int64_t)clockNano();
      void* kArgs[] = {&dGpuTicks};
      cudaError_t kerr =
        cudaLaunchKernel((void*)ncclProgressCounterCaptureGpuTime, dim3(1), dim3(1), kArgs, 0, deviceStream);
      if (kerr == cudaSuccess &&
          cudaMemcpyAsync(&hGpuTicks, dGpuTicks, sizeof(uint64_t), cudaMemcpyDeviceToHost, deviceStream) ==
            cudaSuccess &&
          cudaStreamSynchronize(deviceStream) == cudaSuccess) {
        int64_t cpu1 = (int64_t)clockNano();
        offsetNs = ((cpu0 + cpu1) / 2) - (int64_t)ncclGpuTimerTicksToNs(hGpuTicks, scale);
        measured = true;
      }
    }
    ncclCudaFree(dGpuTicks, comm->memManager);
  }
  if (measured) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (offsets[comm->cudaDev] == 0) offsets[comm->cudaDev] = offsetNs;
      offsetNs = offsets[comm->cudaDev];
    }
    TRACE(NCCL_RAS, "NCCL progress-counter clock calibration: cudaDev %d gpuTimerOffsetNs=%ld nsPerTick=%u+%u/2^32",
          comm->cudaDev, (long)offsetNs, scale.nsPerTick, scale.nsPerTickFrac);
  } else {
    INFO(NCCL_RAS,
         "NCCL progress-counter clock calibration failed on cudaDev %d; progress-counter age tracking disabled for "
         "this communicator",
         comm->cudaDev);
  }
  return offsetNs;
}

static ncclResult_t devCommSetup(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  int nRanks = comm->nRanks;
  struct ncclKernelCommAndChannels tmpCommAndChans;
  struct ncclKernelCommAndChannels* devCommAndChans = NULL;
  // struct ncclNvmlCCStatus ccStatus; //unused variable - compiler warning
  bool ccEnable = false;
  cudaStream_t deviceStream;

  memset(&tmpCommAndChans, '\0', sizeof(tmpCommAndChans));
  NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode), &comm->sharedRes->deviceStream,
                                        /*concurrent=*/false, &deviceStream),
                ret, fail);
  NCCLCHECKGOTO(ncclCudaCallocAsync(&devCommAndChans, 1, deviceStream, comm->memManager), ret, fail);
  ncclCommPushCudaFree(comm, devCommAndChans);
  NCCLCHECKGOTO(ncclCudaCallocAsync(&tmpCommAndChans.comm.rankToLocalRank, comm->nRanks, deviceStream,
                                    comm->memManager),
                ret, fail);
  ncclCommPushCudaFree(comm, tmpCommAndChans.comm.rankToLocalRank);
  NCCLCHECKGOTO(ncclCudaMemcpyAsync(tmpCommAndChans.comm.rankToLocalRank, comm->rankToLocalRank, comm->nRanks,
                                    deviceStream),
                ret, fail);
  comm->devComm = &devCommAndChans->comm;
  tmpCommAndChans.comm.rank = comm->rank;
  tmpCommAndChans.comm.nRanks = nRanks;
  tmpCommAndChans.comm.node = comm->node;
  tmpCommAndChans.comm.nNodes = comm->nNodes;
  tmpCommAndChans.comm.abortFlag = comm->abortFlagDev;
  tmpCommAndChans.comm.isAllNvlink = comm->isAllNvlink;
  tmpCommAndChans.comm.p2pnChannelsPerPeer = comm->p2pnChannelsPerPeer;
  tmpCommAndChans.comm.cheapPostSendFenceOff = comm->cheapPostSendFenceOff;
#if ENABLE_TDM_SIMPLE
  tmpCommAndChans.comm.tdmSimpleEnable = comm->tdmSimpleEnable;
  tmpCommAndChans.comm.tdmSimpleReduceEnable = comm->tdmSimpleReduceEnable;
#endif
#if ENABLE_TDM_PRIM_LL128
  tmpCommAndChans.comm.tdmLl128Enable = comm->tdmLl128Enable;
#endif
  tmpCommAndChans.comm.patSharedQps = comm->patSharedQps ? 1 : 0;
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    tmpCommAndChans.comm.buffSizes[p] = comm->buffSizes[p];
  }
  tmpCommAndChans.comm.p2pLl128BuffSize = comm->p2pLl128BuffSize;
  tmpCommAndChans.comm.p2pChunkSize = comm->p2pChunkSize;
  tmpCommAndChans.comm.p2pChannelShiftSize = comm->p2pChannelShiftSize;
  tmpCommAndChans.comm.p2pCrossClique = comm->p2pCrossClique;
  tmpCommAndChans.comm.channels = &devCommAndChans->channels[0];

  comm->workArgsBytes = std::min<size_t>(ncclParamWorkArgsBytes(), ncclMaxKernelArgsSize(comm->cudaArch));

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  memset(&ccStatus, 0, sizeof(ccStatus));
  ccEnable = (ncclSuccess == ncclNvmlGetCCStatus(&ccStatus)) &&
             (ccStatus.CCEnabled || ccStatus.multiGpuProtectedPCIE || ccStatus.multiGpuNVLE);
  comm->ccEnable = ccEnable;
  if (ccEnable) {
    comm->workFifoBytes = 0;
  } else {
    comm->workFifoBytes = ncclParamWorkFifoBytes();
    if (0 != (comm->workFifoBytes & (comm->workFifoBytes - 1))) {
      ATTN("NCCL_WORK_FIFO_BYTES=%d is being ignored because it is not a power of 2", comm->workFifoBytes);
      comm->workFifoBytes = NCCL_WORK_FIFO_BYTES_DEFAULT;
    }
    comm->workFifoBytes = std::min(comm->workFifoBytes, 1u << 30);
  }
#else
  comm->workFifoBytes = ncclParamWorkFifoBytes();
  if (0 != (comm->workFifoBytes & (comm->workFifoBytes - 1))) {
    WARN("NCCL_WORK_FIFO_BYTES=%d is being ignored because it is not a power of 2.", comm->workFifoBytes);
    comm->workFifoBytes = NCCL_WORK_FIFO_BYTES_DEFAULT;
  }
  comm->workFifoBytes = std::min(comm->workFifoBytes, 1u << 30);
#endif

  if (comm->rank == 0) {
    INFO(NCCL_INIT, "CC %s, workFifoBytes %d", ccEnable ? "On" : "Off", comm->workFifoBytes);
  }

  if (ncclGdrCopy != NULL && ncclParamGdrCopyFifoEnable() == 1 && comm->workFifoBytes > 0) {
    // The workFifoBuf lives in GDR mapped CUDA memory.
    NCCLCHECKGOTO(ncclGdrCudaCalloc(&comm->workFifoBuf, &comm->workFifoBufDev, comm->workFifoBytes,
                                    &comm->workFifoBufGdrHandle, comm->memManager),
                  ret, fail);
    ncclCommPushCudaGdrFree(comm, comm->workFifoBufGdrHandle);
  } else {
    // The workFifoBuf lives in cudaHost memory.
    comm->workFifoBufGdrHandle = nullptr;
    NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->workFifoBuf, comm->workFifoBytes), ret, fail);
    ncclCommPushCudaHostFree(comm, comm->workFifoBuf);
    comm->workFifoBufDev = comm->workFifoBuf;
  }

  comm->workFifoProduced = 0;
  comm->workFifoProducedLastRecorded = 0;
  comm->workFifoConsumed = 0;

  // Alloc profiler counters for the kernel
  NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->profiler.workStarted, MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->profiler.workCompleted, MAXCHANNELS), ret, fail);
  tmpCommAndChans.comm.workStarted = comm->profiler.workStarted;
  tmpCommAndChans.comm.workCompleted = comm->profiler.workCompleted;
  ncclCommPushCudaHostFree(comm, comm->profiler.workStarted);
  ncclCommPushCudaHostFree(comm, comm->profiler.workCompleted);
  // Dedicated sym profiler buffers (ncclProfilerCommState); reach the device via the
  // sym kcomm (ncclSymkInit), not tmpCommAndChans.
  NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->profiler.symWorkStarted, MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->profiler.symWorkCompleted, MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->profiler.symWorkPhases, MAXCHANNELS), ret, fail);
  ncclCommPushCudaHostFree(comm, comm->profiler.symWorkStarted);
  ncclCommPushCudaHostFree(comm, comm->profiler.symWorkCompleted);
  ncclCommPushCudaHostFree(comm, comm->profiler.symWorkPhases);

  // Allocate device counters and their pinned host mirror when enabled.
  comm->gpuTimerOffsetNs = 0;
  if (ncclParamRasEnable() == 1 && ncclParamProgressCountersEnable() != 0) {
    // Allocate this communicator's pinned host counter mirror.
    NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->hostCountersBlock, 1), ret, fail);
    ncclCommPushCudaHostFree(comm, comm->hostCountersBlock);
    // Allocate this communicator's device counter block.
    NCCLCHECKGOTO(ncclCudaCallocAsync(&comm->deviceCountersBlock, 1, deviceStream, comm->memManager), ret, fail);
    ncclCommPushCudaFree(comm, comm->deviceCountersBlock);
    tmpCommAndChans.comm.progressCounters = comm->deviceCountersBlock;
    tmpCommAndChans.comm.progressTimerScale = progressCounterGpuTimerScale(comm->cudaDev);
    // Capture a CPU/GPU clock offset for optional timestamp consumers,
    // calibrated once per device per process.
    comm->gpuTimerOffsetNs =
      progressCounterCalibrateGpuTimer(comm, deviceStream, tmpCommAndChans.comm.progressTimerScale);
  } else {
    TRACE(NCCL_RAS, "NCCL progress counters disabled (NCCL_RAS_ENABLE != 1 or NCCL_PROGRESS_COUNTERS != 1)");
  }

  if (comm->denseToUserRank != nullptr) {
    NCCLCHECKGOTO(ncclCudaCallocAsync(&tmpCommAndChans.comm.denseToUserRank, nRanks, deviceStream, comm->memManager),
                  ret, fail);
    ncclCommPushCudaFree(comm, tmpCommAndChans.comm.denseToUserRank);
    NCCLCHECKGOTO(ncclCudaMemcpyAsync(tmpCommAndChans.comm.denseToUserRank, comm->denseToUserRank, nRanks,
                                      deviceStream),
                  ret, fail);
  }

  for (int c = 0; c < MAXCHANNELS; c++) {
    tmpCommAndChans.channels[c].peers = comm->channels[c].devPeers;
    tmpCommAndChans.channels[c].ring = comm->channels[c].ring;
    tmpCommAndChans.channels[c].ring.userRanks = comm->channels[c].devRingUserRanks;
    tmpCommAndChans.channels[c].tree = comm->channels[c].tree;
    tmpCommAndChans.channels[c].collnetChain = comm->channels[c].collnetChain;
    tmpCommAndChans.channels[c].collnetDirect = comm->channels[c].collnetDirect;
    tmpCommAndChans.channels[c].binTree = comm->channels[c].binTree;
    tmpCommAndChans.channels[c].nvls = comm->channels[c].nvls;

    if (comm->channels[c].ring.userRanks != nullptr) {
      NCCLCHECKGOTO(ncclCudaMemcpyAsync(tmpCommAndChans.channels[c].ring.userRanks, comm->channels[c].ring.userRanks,
                                        nRanks, deviceStream),
                    ret, fail);
    }
  }

#ifdef ENABLE_FAULT_INJECTION
  tmpCommAndChans.comm.faults = comm->faults;
#endif

  NCCLCHECKGOTO(ncclCudaMemcpyAsync(devCommAndChans, &tmpCommAndChans, 1, deviceStream), ret, fail);
exit:
  NCCLCHECK(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode), &comm->sharedRes->deviceStream,
                                    /*concurrent=*/false));
  NCCLCHECK(ncclStrongStreamSynchronize(&comm->sharedRes->deviceStream));
  return ret;
fail:
  goto exit;
}

// Pre-process the string so that running "strings" on the lib can quickly reveal the version.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define VERSION_STRING "RCCL version : " STR(NCCL_MAJOR) "." STR(NCCL_MINOR) "." STR(NCCL_PATCH) NCCL_SUFFIX
#define HIP_VERSION_STRING "HIP version  : " HIP_BUILD_INFO
#define ROCM_VERSION_STRING "ROCm version : " ROCM_BUILD_INFO
#define VERSION_STRING_EXTENDED HIP_VERSION_STRING "\n" ROCM_VERSION_STRING
#else
#define VERSION_STRING "NCCL version " STR(NCCL_MAJOR) "." STR(NCCL_MINOR) "." STR(NCCL_PATCH) NCCL_SUFFIX
#define VERSION_STRING_EXTENDED "CUDA version " STR(CUDA_MAJOR) "." STR(CUDA_MINOR)
#endif
static void showVersion() {
  // Retrieve Hostname info
  char hostBuf[HOST_NAME_MAX + 1] = {};
  std::string hostInfo = (gethostname(hostBuf, sizeof(hostBuf) - 1) == 0) ? hostBuf : "Unknown";

  // Retrieve librccl path
  Dl_info pathInfo;
  std::string libPathInfo = dladdr((void*)ncclCommInitRank, &pathInfo) ? pathInfo.dli_fname : "Unknown";

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // Query the active HIP/ROCm runtime to report alongside the compile-time
  // versions when they differ.
  VersionInfo hipRt{};
  int hipRuntimeVer = 0;
  if (hipRuntimeGetVersion(&hipRuntimeVer) == hipSuccess) hipRt = decodeHipVer(hipRuntimeVer);
  const VersionInfo hipCt = {true, HIP_VERSION_MAJOR, HIP_VERSION_MINOR, HIP_VERSION_PATCH};

  VersionInfo rocmRt{}, rocmCt{};
#if ROCM_VERSION >= 60000
  // getROCmVersion() is provided by librocm-core.
  unsigned int rocmMajor = 0, rocmMinor = 0, rocmPatch = 0;
  if (getROCmVersion(&rocmMajor, &rocmMinor, &rocmPatch) == VerSuccess)
    rocmRt = VersionInfo{true, rocmMajor, rocmMinor, rocmPatch};
  rocmCt = VersionInfo{true, ROCM_VERSION_MAJOR, ROCM_VERSION_MINOR, ROCM_VERSION_PATCH};
#endif

  std::string extendedInfo = fmtExtVer(HIP_VERSION_STRING, hipRt, hipCt, ROCM_VERSION_STRING, rocmRt, rocmCt);
#else
  std::string extendedInfo = VERSION_STRING_EXTENDED;
#endif

  std::string versionInfo = fmt::format("{}-{}\n{}\n{:<12} : {}\n{:>12} : {}", VERSION_STRING, rcclGitHash,
                                        extendedInfo, "Hostname", hostInfo, "Librccl path", libPathInfo);

  // Print at VERSION level unless INFO logging is enabled (NCCL_DEBUG levels are now a bitmask).
  uint32_t levelMask = COMPILER_ATOMIC_LOAD(&ncclDebugLevelMask, std::memory_order_acquire);
  if ((levelMask & (1u << NCCL_LOG_INFO)) == 0) {
    VERSION("%s", versionInfo.c_str());
  } else {
    INFO(NCCL_ALL, "%s", versionInfo.c_str());
  }
}

NCCL_PARAM(MNNVLUUID, "MNNVL_UUID", -1);
NCCL_PARAM(MNNVLCliqueId, "MNNVL_CLIQUE_ID", -1);
NCCL_PARAM(MNNVLCrossClique, "MNNVL_CROSS_CLIQUE", 0);
// MNNVL: Flag to indicate whether to enable Multi-Node NVLink
NCCL_PARAM(MNNVLEnable, "MNNVL_ENABLE", 2);

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
static const char* mnnvlDegradedBwStr(unsigned int healthMask) {
  switch (NVML_GPU_FABRIC_HEALTH_GET(healthMask, _DEGRADED_BW)) {
  case NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_NOT_SUPPORTED:
    return "not-supported";
  case NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_TRUE:
    return "true";
  case NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_FALSE:
    return "false";
  default:
    return "unknown";
  }
}
#endif

// RCCL_TUNING_PARTITION_MODE: the gfx1250 tuning table this rank asks for. "auto" (or unset)
// follows the compute-partition mode the GPU reports; "SPX" / "DPX" force one. It only picks
// tuning thresholds. Any mode other than DPX (CPX, or none reported) asks for SPX. An invalid
// value is reported once and treated as "auto".
static rcclTuningPartition rcclTuningPartitionRequest(const char* computePartition) {
  const char* mode = ncclGetEnv("RCCL_TUNING_PARTITION_MODE");
  if (mode != nullptr && mode[0] != '\0' && strcasecmp(mode, "auto") != 0) {
    if (strcasecmp(mode, "SPX") == 0) return RCCL_TUNING_PARTITION_SPX;
    if (strcasecmp(mode, "DPX") == 0) return RCCL_TUNING_PARTITION_DPX;
    static std::once_flag invalidModeOnce;
    std::call_once(invalidModeOnce, [mode] {
      ATTN("Invalid value %s for RCCL_TUNING_PARTITION_MODE (expected auto, SPX or DPX), using auto", mode);
    });
  }
  return computePartition != nullptr && strcasecmp(computePartition, "DPX") == 0 ? RCCL_TUNING_PARTITION_DPX
                                                                                  : RCCL_TUNING_PARTITION_SPX;
}

// Ranks pick algorithms on their own, so every rank of a comm must read the same table: DPX only
// when all of them ask for it, SPX otherwise. *mixed reports ranks that disagree.
static rcclTuningPartition rcclTuningPartitionForComm(const struct ncclPeerInfo* peers, int nRanks, bool* mixed) {
  int nDpx = 0;
  for (int i = 0; i < nRanks; i++) nDpx += peers[i].tuningPartition == RCCL_TUNING_PARTITION_DPX;
  *mixed = nDpx > 0 && nDpx < nRanks;
  return nDpx == nRanks ? RCCL_TUNING_PARTITION_DPX : RCCL_TUNING_PARTITION_SPX;
}

// Re-picks comm->archThresholds once every rank's request is known (after AllGather1).
static void rcclSetTuningPartition(struct ncclComm* comm) {
  bool mixed = false;
  const rcclTuningPartition partition = rcclTuningPartitionForComm(comm->peerInfo, comm->nRanks, &mixed);
  comm->archThresholds = rcclGetArchThresholds(comm->archName, partition);
  if (comm->rank != 0 || !IsArchMatch(comm->archName, "gfx1250")) return;
  if (mixed) {
    ATTN("gfx1250 tuning table: ranks ask for different tables (RCCL_TUNING_PARTITION_MODE or GPU partition mode), "
         "using SPX on every rank");
  }
  INFO(NCCL_INIT | NCCL_TUNING, "gfx1250 tuning table: %s", partition == RCCL_TUNING_PARTITION_DPX ? "DPX" : "SPX");
}

// [RCCL] What this rank shares with its parent goes into its AllGather1 info, so ranks of an ncclCommGrow that
// have no parent (or none sharing resources) reach the same decisions.
static void rcclFillSharedParentInfo(struct ncclPeerInfo* info, struct ncclComm* parent) {
  if (parent == nullptr || !parent->shareResources) return;
  info->ibGdrFlushFlag = info->ibGdrFlushFlag && parent->ibGdrFlushFlag;
  info->sharedLl128BuffSize = parent->buffSizes[NCCL_PROTO_LL128];
  info->sharedP2pLl128BuffSize = parent->p2pLl128BuffSize;
}

// [RCCL] comm->p2pBlocked / p2pAllBlocked from the AllGather1 info, so every rank reaches the same answer.
static void rcclP2pBlocked(const struct ncclPeerInfo* peerInfo, int nranks, bool* some, bool* all) {
  *some = *all = false;
  bool anyLimited = false;
  for (int i = 0; i < nranks && !anyLimited; i++) {
    const struct ncclPeerInfo* p = peerInfo + i;
    anyLimited = !p->hasIpcExport || p->nPeerAccessBusIds != 0 || p->peerAccessListsReachable;
  }
  if (!anyLimited) return;
  int pairs = 0, blocked = 0;
  for (int i = 0; i < nranks; i++) {
    const struct ncclPeerInfo* a = peerInfo + i;
    for (int j = i + 1; j < nranks; j++) {
      const struct ncclPeerInfo* b = peerInfo + j;
      if (b->hostHash != a->hostHash || b->shmDev != a->shmDev) continue;
      pairs++;
      blocked += rcclP2pPairBlocked(a, b);
    }
  }
  *some = blocked > 0;
  *all = pairs > 0 && blocked == pairs;
}

// Every rank sets up its net receives and picks algorithms on its own, so RCCL_IB_GDR_FLUSH_FLAG is on
// for a comm only when every rank can use it. A net context shared with the parent keeps the parent's
// decision; the net proxy applies this comm's decision to each of its receives.
static void rcclSetIbGdrFlushFlag(struct ncclComm* comm, struct ncclComm* parent) {
  int nCapable = 0;
  for (int i = 0; i < comm->nRanks; i++) nCapable += comm->peerInfo[i].ibGdrFlushFlag;
  comm->ibGdrFlushFlag = nCapable == comm->nRanks;
  const struct rcclIbGdrFlushOps* gdrFlush = rcclIbGdrFlushOpsFor(comm->ncclNet);
  if (gdrFlush && !(parent && comm->netContext == parent->netContext)) {
    gdrFlush->setFlag(comm->netContext, comm->ibGdrFlushFlag);
  }
  if (comm->rank == 0 && nCapable > 0 && !comm->ibGdrFlushFlag) {
    ATTN("RCCL_IB_GDR_FLUSH_FLAG: %d of %d ranks can use it, using the RDMA read flush on every rank", nCapable,
         comm->nRanks);
  }
  INFO(NCCL_INIT | NCCL_NET, "RCCL_IB_GDR_FLUSH_FLAG %s for this comm", comm->ibGdrFlushFlag ? "enabled" : "disabled");
}

static ncclResult_t fillInfo(struct ncclComm* comm, struct ncclPeerInfo* info, uint64_t commHash) {
  cudaDeviceProp prop;
  info->rank = comm->rank;
  info->rasDiagGeneration = 0;
  if (comm->rank == 0 && comm->rasRegistered && ncclParamRasDiagnostics()) {
    // Repeated shrinks can have the same communicator hash while both children are alive.
    static std::atomic<uint32_t> nextGeneration{1};
    do {
      info->rasDiagGeneration = nextGeneration.fetch_add(1, std::memory_order_relaxed);
    } while (info->rasDiagGeneration == 0);
  }
  info->cudaDev = comm->cudaDev;
  info->nvmlDev = comm->nvmlDev;
  info->version = NCCL_VERSION_CODE;
  // RCCL does not build misc/git_version.cc; fingerprint RCCL's own git hash string instead.
  info->gitVersionHash = (uint32_t)getHash(rcclGitHash, strlen(rcclGitHash));
  info->hostHash = getHostHash() + commHash;
  info->pidHash = getPidHash() + commHash;
  info->cuMemSupport = ncclCuMemEnable();
  info->cuMemHostSupport = info->cuMemSupport && ncclCuMemHostEnable();
  info->fabricHandleSupport = 0;
  CUdevice currentDev;
  CUCHECK(cuDeviceGet(&currentDev, comm->cudaDev));
  NCCLCHECK(ncclGpuGetCliqueIds(currentDev, &info->cftUnicastCliqueId, &info->cftMulticastCliqueId));
  // Ignore the error when CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED is unavailable.
  (void)CUPFN(cuDeviceGetAttribute(&info->fabricHandleSupport, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                                   currentDev));
  // ROCm reports unsupported optional attributes through HIP's sticky
  // last-error state even though this probe is intentionally non-fatal.
  (void)hipGetLastError();
  CUDACHECK(cudaGetDeviceProperties(&prop, comm->cudaDev));
  info->totalGlobalMem = ROUNDUP(prop.totalGlobalMem, (1ULL << 32));
  // The proxy writes the GDR flush flags through the CPU mapping of fine-grained VRAM (gfx942/gfx950).
  const struct rcclIbGdrFlushOps* gdrFlush = rcclIbGdrFlushOpsFor(comm->ncclNet);
  info->ibGdrFlushFlag = gdrFlush && gdrFlush->localSupport() &&
                         (IsArchMatch(prop.gcnArchName, "gfx942") || IsArchMatch(prop.gcnArchName, "gfx950"));
  NCCLCHECK(ncclCudaDriverVersion(&info->cudaDriverVersion));
  const char* mlopartStr = strstr(prop.name, "MLOPart");
  info->mloPart = mlopartStr ? atoi(mlopartStr + strlen("MLOPart")) : NCCL_TOPO_UNDEF;

  // Get the device MAJOR:MINOR of /dev/shm so we can use that
  // information to decide whether we can use SHM for inter-process
  // communication in a container environment
#if defined(NCCL_OS_WINDOWS)
  // On Windows, shared memory uses file mapping objects, not /dev/shm
  // Set shmDev to 0 as it's not applicable on Windows
  info->shmDev = 0;
#elif defined(NCCL_OS_LINUX)
  struct stat statbuf;
  SYSCHECK(stat("/dev/shm", &statbuf), "stat");
  info->shmDev = statbuf.st_dev;
#endif
  info->busId = comm->busId;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // HIP names do not contain "MLOPart". DPX/XCP/CPX logical GPUs are exposed as PCI function .N of
  // one physical device. Use that function as the partition index so ranks share the physical
  // function-0 PCI node (see ncclTopoFillGpu) with distinct overlay DEV ids. Whether the device is
  // partitioned at all is a property of the hardware, not of this BDF: an unpartitioned GPU and CPX
  // partition 0 are both function 0 with an accelerator class, so read the mode from sysfs and
  // leave mloPart undefined on an unpartitioned GPU, which must not get the DEV overlay (it breaks
  // Rome gpuId matching and disables GIN/GDR).
  // The partition mode lives on the physical device. A CPX alias at .1-.7 is usually absent
  // from sysfs entirely, so ask function 0 rather than our own BDF.
  char physBusIdStr[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
  char partition[MAX_STR_LEN];
  partition[0] = '\0';
  if (int64ToBusId(info->busId & ~0xfLL, physBusIdStr) == ncclSuccess) {
    (void)ncclOsGetPciDeviceComputePartitionByBusId(physBusIdStr, partition, sizeof(partition));
  }
  info->tuningPartition = rcclTuningPartitionRequest(partition);
  if (info->mloPart == NCCL_TOPO_UNDEF) {
    int fn = (int)(info->busId & 0xf);
    if (fn < NCCL_TOPO_MLOPART_DEV_MAX) {
      char busIdStr[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
      // A partitioned device makes every function a partition, function 0 included: partition 0 is
      // a partition, not an unpartitioned GPU, and must carry index 0 so all of a device's
      // partitions share one DEV overlay group. An empty string means the platform does not report
      // a mode, which is not the same as SPX, so it falls through to the class probe below.
      int partitioned = partition[0] != '\0' && strcmp(partition, "SPX") != 0;
      if (partitioned) {
        info->mloPart = fn;
        INFO(NCCL_INIT, "MLOPart: physical device %s is in %s mode, this rank is partition %d", physBusIdStr, partition,
             fn);
      } else if (fn > 0) {
        // No usable partition mode. Fall back to the shape a HIP alias has: a function that is not
        // a GPU in sysfs. This cannot see partition 0, which is why it is only the fallback.
        char deviceClass[MAX_STR_LEN];
        deviceClass[0] = '\0';
        if (int64ToBusId(info->busId, busIdStr) == ncclSuccess) {
          (void)ncclOsGetPciDeviceClassByBusId(busIdStr, deviceClass, sizeof(deviceClass));
          int isGpu = strncmp(deviceClass, PCI_ACCELERATOR_CLASS, strlen(PCI_ACCELERATOR_CLASS)) == 0 ||
                      strncmp(deviceClass, "0x03", 4) == 0;
          if (!isGpu) {
            info->mloPart = fn;
          }
        }
      }
    }
  }
#endif
  CUCHECK(cuDeviceGetUuid((CUuuid*)&info->gpuUuid, currentDev));

  // detect if fine grained memory is available on this GPU
  int* ptr;
#if defined(HIP_UNCACHED_MEMORY)
  if (hipExtMallocWithFlags((void**)&ptr, sizeof(int), hipDeviceMallocUncached) == hipSuccess) {
#else
  if (hipExtMallocWithFlags((void**)&ptr, sizeof(int), hipDeviceMallocFinegrained) == hipSuccess) {
#endif
    CUDACHECK(hipFree(ptr));
    info->hasFineGrain = true;
    // GPU supports GDR if DMABUF is supported
    if (dmaBufSupported(comm) == ncclSuccess) info->gdrSupport = 1;
    else NCCLCHECK(ncclGpuGdrSupport(comm, &info->gdrSupport));
  } else {
    info->hasFineGrain = false;
    info->gdrSupport = 0;
  }
  comm->hasFineGrain = info->hasFineGrain;
  info->hasIpcExport = rcclCanExportP2pBuffer();
  rcclFillPeerAccess(comm->cudaDev, info);

  NCCLCHECK(ncclGpuCftSupport(comm, &info->gpuCftSupport, &info->gpuCftMulticastSupport, &info->gpuCftCountedSupport));
  info->comm = comm;
  info->cudaCompCap = comm->minCompCap = comm->maxCompCap = comm->compCap;

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  // MNNVL support
  {
    // MNNVL: Request the fabric UUID and partition info
    char busId[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    nvmlDevice_t nvmlDev;
    NCCLCHECK(int64ToBusId(info->busId, busId));
    NCCLCHECK(ncclNvmlDeviceGetHandleByPciBusId(busId, &nvmlDev));
    info->fabricInfo.state = NVML_GPU_FABRIC_STATE_NOT_SUPPORTED;
    (void)ncclNvmlDeviceGetGpuFabricInfoV(nvmlDev, &info->fabricInfo);
    if (info->fabricInfo.state != NVML_GPU_FABRIC_STATE_NOT_SUPPORTED) {
      unsigned long uuid0 = 0;
      unsigned long uuid1 = 0;
      if (ncclParamMNNVLUUID() != -1) {
        unsigned long temp_uuid0 = (unsigned long)ncclParamMNNVLUUID();
        unsigned long temp_uuid1 = (unsigned long)ncclParamMNNVLUUID();
        memcpy(info->fabricInfo.clusterUuid, &temp_uuid0, sizeof(temp_uuid0));
        memcpy(info->fabricInfo.clusterUuid + sizeof(temp_uuid0), &temp_uuid1, sizeof(temp_uuid1));
      }
      memcpy(&uuid0, info->fabricInfo.clusterUuid, sizeof(uuid0));
      memcpy(&uuid1, info->fabricInfo.clusterUuid + sizeof(uuid0), sizeof(uuid1));
      if (ncclParamMNNVLCliqueId() == -2) {
        nvmlPlatformInfo_t platformInfo = {0};
        NCCLCHECK(ncclNvmlDeviceGetPlatformInfo(nvmlDev, &platformInfo));
        INFO(NCCL_INIT, "MNNVL rack serial %s slot %d tray %d hostId %d peerType %d moduleId %d",
             platformInfo.chassisSerialNumber, platformInfo.slotNumber, platformInfo.trayIndex, platformInfo.hostId,
             platformInfo.peerType, platformInfo.moduleId);
        // Use a hash of the Rack serial number to partition the NVLD clique
        info->fabricInfo.cliqueId = getHash(platformInfo.chassisSerialNumber, sizeof(platformInfo.chassisSerialNumber));
      } else if (ncclParamMNNVLCliqueId() != -1) {
        info->fabricInfo.cliqueId = ncclParamMNNVLCliqueId();
      }
      INFO(NCCL_INIT, "MNNVL busId 0x%lx fabric UUID %lx.%lx cliqueId 0x%x state %d healthMask 0x%x degradedBw %s",
           info->busId, uuid0, uuid1, info->fabricInfo.cliqueId, info->fabricInfo.state, info->fabricInfo.healthMask,
           mnnvlDegradedBwStr(info->fabricInfo.healthMask));
      if (info->fabricInfo.state == NVML_GPU_FABRIC_STATE_COMPLETED &&
          NVML_GPU_FABRIC_HEALTH_TEST(info->fabricInfo.healthMask, _DEGRADED_BW, _TRUE)) {
        ATTN("MNNVL busId 0x%lx NVLink fabric health reports DEGRADED_BANDWIDTH (healthMask 0x%x)", info->busId,
             info->fabricInfo.healthMask);
      }
    }
  }
#else
  char busId[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
  NCCLCHECK(int64ToBusId(info->busId, busId));
  uint32_t deviceIndex = -1;
  (void)amd_smi_getDeviceIndexByPciBusId(busId, &deviceIndex);
  if (deviceIndex != -1) {
    info->fabricInfo.fabricSupported = false;
    (void)amd_smi_getFabricDeviceInfo(deviceIndex, &info->fabricInfo);
    if (info->fabricInfo.fabricSupported) {
      // Apply AMD MNNVL env overrides only for MNNVL-capable ranks; fabric state is validated
      // later across all ranks in ncclMnnvlCheck().
      const bool allowMnnvlOverrides =
        ncclParamMNNVLEnable() != 0 && ncclCuMemEnable() && info->fabricHandleSupport;
      if (allowMnnvlOverrides) {
        if (ncclParamMNNVLUUID() != -1) {
          uint64_t temp_uuid0 = (uint64_t)ncclParamMNNVLUUID();
          uint64_t temp_uuid1 = (uint64_t)ncclParamMNNVLUUID();
          memcpy(info->fabricInfo.clusterUuid, &temp_uuid0, sizeof(temp_uuid0));
          memcpy(info->fabricInfo.clusterUuid + sizeof(temp_uuid0), &temp_uuid1, sizeof(temp_uuid1));
        }
        // On AMD, -2 is not applicable (NV-only rack-hash semantics), so only
        // apply explicit non-negative user clique IDs here.
        if (ncclParamMNNVLCliqueId() >= 0) {
          info->fabricInfo.cliqueId = (uint32_t)ncclParamMNNVLCliqueId();
        }
      }
      uint64_t uuid0 = 0;
      uint64_t uuid1 = 0;
      memcpy(&uuid0, info->fabricInfo.clusterUuid, sizeof(uuid0));
      memcpy(&uuid1, info->fabricInfo.clusterUuid + sizeof(uuid0), sizeof(uuid1));
      INFO(NCCL_INIT,
           "UALoE-enabled (aka MNNVL) device busId 0x%lx fabricType %d state %d acceleratorId %d bandwidth %u Mb/s "
           "latency %u ns UUID %lx.%lx ppodSize %u cliqueId %u clique size %u",
           info->busId, info->fabricInfo.fabricType, info->fabricInfo.state, info->fabricInfo.acceleratorId,
           info->fabricInfo.bandwidth, info->fabricInfo.latency, uuid0, uuid1, info->fabricInfo.ppodSize,
           info->fabricInfo.cliqueId, info->fabricInfo.vpodSize);
    }
  }
#endif

  // Peer capability flags (upstream v2.30 fillInfo additions) consumed by the
  // AllGather1 loop to derive globalGinSupport / globalRmaProxySupport.
  NCCLCHECK(ncclTopoCheckCrossNicSupport(&info->crossNicSupport));
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
  NCCLCHECK(ncclCuMemGdrSupport(comm->cudaDev, &info->cuMemGdrSupport));
#else
  // CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED has no ROCm
  // equivalent (cf. the commented-out probe in alloc.h / allocator.cc); treat
  // cuMem-VMM GDR as available on AMD and let the GIN / gdrSupport gates decide.
  info->cuMemGdrSupport = true;
#endif
  info->supportedGinTypeBitMask = 0;
  for (int i = 0; !comm->ginState.finalized && i < comm->ginState.numActiveBackends; i++) {
    info->supportedGinTypeBitMask |= BIT(comm->ginState.backends[i].ginType);
  }
  info->rmaPluginAvailable = (comm->rmaState.rmaProxyState.ncclRma != nullptr);
  info->rmaRankStride = (int)ncclParamRmaRankStride();

  return ncclSuccess;
}

static ncclResult_t setupChannel(struct ncclComm* comm, int channelId, int rank, int nranks, int* ringRanks) {
  TRACE(NCCL_INIT, "rank %d nranks %d", rank, nranks);
  NCCLCHECK(initChannel(comm, channelId));

  struct ncclRing* ring = &comm->channels[channelId].ring;
  // Find our ring-distance from rank zero and reorganize ranks to start with rank.
  int ixZero = 0, ixRank = 0;
  for (int i = 0; i < nranks; i++) {
    if (ringRanks[i] == 0) ixZero = i;
    if (ringRanks[i] == rank) ixRank = i;
  }
  ring->index = (ixRank - ixZero + nranks) % nranks;
  for (int i = 0; i < nranks; i++) {
    ring->userRanks[i] = ringRanks[(i + ixRank) % nranks];
    ring->rankToIndex[ring->userRanks[i]] = i;
  }
  return ncclSuccess;
}
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
#define DEFAULT_LL_BUFFSIZE \
  (NCCL_LL_LINES_PER_THREAD * NCCL_LL_MAX_NTHREADS * NCCL_STEPS * sizeof(union ncclLLFifoLine))
#define DEFAULT_LL128_BUFFSIZE (NCCL_LL128_ELEMS_PER_THREAD * NCCL_LL128_MAX_NTHREADS * NCCL_STEPS * sizeof(uint64_t))
#define DEFAULT_BUFFSIZE (1 << 22) /* 4MiB */
#endif
NCCL_PARAM(BuffSize, "BUFFSIZE", -2);
NCCL_PARAM(LlBuffSize, "LL_BUFFSIZE", -2);
NCCL_PARAM(Ll128BuffSize, "LL128_BUFFSIZE", -2);

// RCCL: for multi-node gfx942/gfx950 the P2P_NET_CHUNKSIZE default is replaced by rcclSetP2pNetChunkSize()
// in src/rccl_wrap.cc unless the user sets NCCL_P2P_NET_CHUNKSIZE.
#define DEFAULT_P2P_NET_CHUNKSIZE (1 << 17) /* 128 kB */
#define DEFAULT_P2P_PCI_CHUNKSIZE (1 << 17) /* 128 kB */
#define DEFAULT_P2P_NVL_CHUNKSIZE (1 << 19) /* 512 kB */

NCCL_PARAM(P2pNetChunkSize, "P2P_NET_CHUNKSIZE", -2);
NCCL_PARAM(P2pPciChunkSize, "P2P_PCI_CHUNKSIZE", -2);
NCCL_PARAM(P2pNvlChunkSize, "P2P_NVL_CHUNKSIZE", -2);

ncclResult_t ncclComputeBuffSizes(struct ncclComm* comm) {
  int64_t envs[NCCL_NUM_PROTOCOLS] = {ncclParamLlBuffSize(), ncclParamLl128BuffSize(), ncclParamBuffSize()};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  int defaults[NCCL_NUM_PROTOCOLS];
  rcclSetDefaultBuffSizes(comm, defaults);
#else
  int defaults[NCCL_NUM_PROTOCOLS] = {DEFAULT_LL_BUFFSIZE, DEFAULT_LL128_BUFFSIZE, DEFAULT_BUFFSIZE};
#endif
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    comm->buffSizes[p] = envs[p] != -2 ? envs[p] : defaults[p];
  }
  comm->p2pLl128BuffSize = comm->buffSizes[NCCL_PROTO_LL128];
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (envs[NCCL_PROTO_LL128] == -2) rcclScaleCollLl128BuffSize(comm);
#endif
  // A rank sharing its parent's proxy must use the LL128 sizes that proxy sized and strides its net buffers with,
  // and every other rank must match them: the sizes set connection strides and algorithm choices (an ncclCommGrow
  // mixes such ranks with new ranks that have no parent). Take this rank's own, else the lowest rank's.
  if (comm->peerInfo) {
    const ncclPeerInfo* self = comm->peerInfo + comm->rank;
    const ncclPeerInfo* shared = self->sharedLl128BuffSize > 0 ? self : nullptr;
    for (int r = 0; shared == nullptr && r < comm->nRanks; r++) {
      if (comm->peerInfo[r].sharedLl128BuffSize > 0) shared = comm->peerInfo + r;
    }
    if (shared) {
      comm->buffSizes[NCCL_PROTO_LL128] = shared->sharedLl128BuffSize;
      comm->p2pLl128BuffSize = shared->sharedP2pLl128BuffSize;
    }
  }

#if ENABLE_TDM_SIMPLE
  // FIFO slot k sits at k*(buffSizes/NCCL_STEPS), so the step must be a RCCL_TDM_ALIGN
  // multiple for every slot to hit TDM's direct path. No-op at the 4MiB default.
  if (comm->tdmSimpleEnable || comm->tdmSimpleReduceEnable) {
    int64_t simple = comm->buffSizes[NCCL_PROTO_SIMPLE];
    int64_t aligned = ROUNDUP(simple, (int64_t)(NCCL_STEPS * RCCL_TDM_ALIGN));
    if (simple > 0 && aligned != simple && aligned <= INT_MAX) {
      INFO(NCCL_INIT, "Rounded SIMPLE buffer %ld -> %ld so every FIFO slot is %d-byte aligned", simple, aligned,
           RCCL_TDM_ALIGN);
      comm->buffSizes[NCCL_PROTO_SIMPLE] = (int)aligned;
    }
  }
#endif
  if (comm->nNodes > 1) {
    // RCCL: gfx942/gfx950 pick an nRanks-dependent default unless NCCL_P2P_NET_CHUNKSIZE is set.
    rcclSetP2pNetChunkSize(comm, comm->p2pChunkSize);
    if (comm->p2pChunkSize <= RCCL_VALUE_INVALID) {
      int ratio = 1;
#if !defined(__HIP_PLATFORM_AMD__)
      // [RCCL] NVIDIA GBx/Rubin scaling only: AMD compCap values (e.g. gfx1250 -> 125) overlap these ranges.
      // GBx platforms only have 4 GPUs per host, which reduces the aggregation factor.
      // Account for only 4 GPUs per host instead of 8 on x86.
      if (comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM && comm->minCompCap >= 100) ratio = 2;
      // Account for split across two NICs.
      if (comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM && RUBIN_AND_LATER(comm->minCompCap)) ratio *= 2;
#endif

      comm->p2pChunkSize =
        ncclParamP2pNetChunkSize() > 0 ? ncclParamP2pNetChunkSize() : ratio * DEFAULT_P2P_NET_CHUNKSIZE;
    }
  } else if (comm->isAllNvlink) {
    comm->p2pChunkSize = ncclParamP2pNvlChunkSize() > 0 ? ncclParamP2pNvlChunkSize() : DEFAULT_P2P_NVL_CHUNKSIZE;
  } else {
    comm->p2pChunkSize = ncclParamP2pPciChunkSize() > 0 ? ncclParamP2pPciChunkSize() : DEFAULT_P2P_PCI_CHUNKSIZE;
  }

  // Make sure P2P chunksize is not larger than coll chunksize.
  if (comm->p2pChunkSize * NCCL_STEPS > comm->buffSizes[NCCL_PROTO_SIMPLE]) {
    INFO(NCCL_INIT, "P2P require buffer size %d is larger than Simple Buffer Size %d, reducing P2P Chunksize to %d",
         comm->p2pChunkSize * NCCL_STEPS, comm->buffSizes[NCCL_PROTO_SIMPLE],
         comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS);
    comm->p2pChunkSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  }

  if (comm->sharedRes->owner != comm) {
    /* make sure split comm p2pChunkSize won't exceed shared p2pChunkSize. */
    comm->p2pChunkSize = std::min(comm->p2pChunkSize, comm->sharedRes->tpP2pChunkSize);
  } else {
    comm->sharedRes->tpP2pChunkSize = comm->p2pChunkSize;
  }

  INFO(NCCL_INIT, "P2P Chunksize set to %d", comm->p2pChunkSize);
  INFO(NCCL_INIT, "Simple Buffer Size set to %d", comm->buffSizes[NCCL_PROTO_SIMPLE]);
  return ncclSuccess;
}

NCCL_PARAM(GraphDumpFileRank, "GRAPH_DUMP_FILE_RANK", 0);
NCCL_PARAM(CollNetNodeThreshold, "COLLNET_NODE_THRESHOLD", 2);
NCCL_PARAM(NvbPreconnect, "NVB_PRECONNECT", 0);
NCCL_PARAM(AllocP2pNetLLBuffers, "ALLOC_P2P_NET_LL_BUFFERS", 0);
#ifdef ENABLE_WARP_SPEED
extern int64_t rcclParamWarpSpeedForceEnable();
extern int64_t rcclParamWarpSpeedAutoMode();
#endif
#define TIMER_INIT_TOTAL 0
#define TIMER_INIT_KERNELS 1
#define TIMER_INIT_BOOTSTRAP 2
#define TIMER_INIT_ALLGATHER 3
#define TIMER_INIT_TOPO 4
#define TIMER_INIT_GRAPHS 5
#define TIMER_INIT_CONNECT 6
#define TIMER_INIT_ALLOC 7
#define TIMERS_INIT_COUNT 8

extern int64_t ncclParamWinStride();

static ncclResult_t initNvlDomainInfo(struct ncclComm* comm) {
  // Initialize NVLink domain info
  comm->nvlDomainInfo.nNvlDomains = comm->nNodes;
  comm->nvlDomainInfo.minRanksPerNvlDomain = comm->minLocalRanks;
  comm->nvlDomainInfo.maxRanksPerNvlDomain = comm->maxLocalRanks;

  TRACE(NCCL_INIT, "NVLink domains: %d domains, min ranks per domain: %d, max ranks per domain: %d", comm->nNodes,
        comm->nvlDomainInfo.minRanksPerNvlDomain, comm->nvlDomainInfo.maxRanksPerNvlDomain);

  return ncclSuccess;
}

// [RCCL] True when one UALink LSA team holds every rank on more than one host (tray) and the arch table has an
// AllGather TDM window. Across trays AllGather symk then runs only through that window.
static bool commSpansTrays(const struct ncclComm* comm, bool isOneLsaTeam) {
  const rcclArchThresholds* table = comm->archThresholds;
  return comm->MNNVL && isOneLsaTeam && comm->topo->nHosts > 1 && table != nullptr &&
         table->symTdmMinR2[ncclFuncAllGather] != 0;
}

// True when every host has the same number of ranks and those partitions sum to nranks.
static bool uniformRanksPerHost(const struct ncclComm* comm, int nranks) {
  int ranksPerHost = -1;
  int total = 0;
  for (int i = 0; i < nranks; i++) {
    uint64_t h = comm->peerInfo[i].hostHash;
    bool lowestRankOnHost = true;
    for (int j = 0; j < i; j++) {
      if (comm->peerInfo[j].hostHash == h) {
        lowestRankOnHost = false;
        break;
      }
    }
    if (!lowestRankOnHost) continue;
    int cnt = 0;
    for (int j = 0; j < nranks; j++) {
      if (comm->peerInfo[j].hostHash == h) cnt++;
    }
    total += cnt;
    if (ranksPerHost < 0) ranksPerHost = cnt;
    else if (cnt != ranksPerHost) return false;
  }
  return total == nranks && ranksPerHost > 0;
}

// [RCCL] Resolve the host-RMA network strides: the base (rail) stride, the user context stride and whether host
// RMA is on. Pulled out of initTransportsRank so test/host can drive every arm, including RCCL's fallback that
// turns host RMA off when the derived default stride does not fit (upstream fails init there).
// crossNicDemoted: the cross-rail probe switched this comm to rail strides (see rcclCrossNicDecide).
static ncclResult_t rcclResolveRmaStrides(struct ncclComm* comm, bool globalRmaPluginSupport,
                                          bool globalCrossNicSupport, bool crossNicDemoted = false) {
  comm->rmaBaseStride = 0;
  comm->rmaBaseStride_rcp32 = 0;
  comm->rmaUserCtxStride = 0;

  // baseStride calculation
  if (globalRmaPluginSupport && comm->cuMemGdrSupport) {
    if (globalCrossNicSupport) {
      // if crossNice enabled, we can reach any other rank. So the baseStride is 1.
      comm->rmaBaseStride = 1;
    } else if (comm->contiguousRanksPerHost != INT_MAX) {
      comm->rmaBaseStride = comm->contiguousRanksPerHost;
    }
  }
  if (comm->rmaBaseStride > 0) comm->rmaBaseStride_rcp32 = idivRcp32((uint32_t)comm->rmaBaseStride);
  // host RMA only makes sense when we have a nonzero baseStride
  comm->globalRmaProxySupport = (comm->rmaBaseStride != 0);

  // contextStride calculation
  {
    int defaultUserStride = globalCrossNicSupport ? 1 : computeLsaTeamSize(comm);
    int64_t envUserStride = ncclParamRmaRankStride();
    comm->rmaUserCtxStride =
      envUserStride != NCCL_CONFIG_UNDEF_INT ?
        (int)envUserStride :
        defaultUserStride;      // contextStride is either set by environment variable OR comes from default

    if (comm->globalRmaProxySupport && comm->config.numRmaCtx > 0) {
      if (comm->rmaUserCtxStride <= 0 || comm->nRanks % comm->rmaUserCtxStride != 0 ||
          comm->rmaUserCtxStride % comm->rmaBaseStride != 0) {
        if (envUserStride != NCCL_CONFIG_UNDEF_INT && crossNicDemoted) {
          // [RCCL] The user's stride fit full-mesh, but the cross-rail probe moved this comm to rail strides.
          // The probe must not fail init, so run without host RMA instead.
          WARN("NCCL_RMA_RANK_STRIDE=%d does not fit rail baseStride %d (nRanks %d) after the cross-rail probe "
               "selected rail mode; disabling host RMA (set NCCL_CROSS_NIC=0 and a multiple of %d to keep it)",
               comm->rmaUserCtxStride, comm->rmaBaseStride, comm->nRanks, comm->rmaBaseStride);
          comm->globalRmaProxySupport = false;
        } else if (envUserStride == NCCL_CONFIG_UNDEF_INT) {
          // [RCCL] The default stride is derived, not asked for (for example an LSA team smaller than a node with
          // NCCL_CROSS_NIC=0), and every rank derives the same one: run without host RMA instead of failing init.
          // WARN, not INFO: a user who expects host RMA must be able to see why it is off.
          WARN("Default RMA user context stride %d does not fit nRanks %d and baseStride %d; disabling host RMA "
               "(set NCCL_RMA_RANK_STRIDE to choose a stride)",
               comm->rmaUserCtxStride, comm->nRanks, comm->rmaBaseStride);
          comm->globalRmaProxySupport = false;
        } else {
          WARN("Invalid RMA user context stride %d (nRanks=%d, baseStride=%d)", comm->rmaUserCtxStride, comm->nRanks,
               comm->rmaBaseStride);
          return ncclInvalidArgument;
        }
      }

      // Same NCCL_RMA_RANK_STRIDE on every rank (carried in AllGather1 peerInfo).
      // The default (env unset) is computed locally from already-agreed state.
      for (int i = 0; i < comm->nRanks; i++) {
        if (comm->peerInfo[i].rmaRankStride != comm->peerInfo[comm->rank].rmaRankStride) {
          WARN("RMA_RANK_STRIDE mismatch: rank %d has %d, rank %d has %d", comm->rank,
               comm->peerInfo[comm->rank].rmaRankStride, i, comm->peerInfo[i].rmaRankStride);
          return ncclInvalidArgument;
        }
      }
    }

    // at this point in the code, we now have a validated Base Stride (comm->rmaBaseStride) and User/Context Stride (comm->rmaUserCtxStride)!
    // [RCCL] Unless the default stride did not fit above: then networkRmaSupport is 0 and userCtxStride is unused.
    INFO(NCCL_INIT,
         "Rank %d RMA strides: baseStride %d userCtxStride %d defaultUserStride %d networkRmaSupport %d "
         "(crossNic %d contiguousRanksPerHost %d numRmaCtx %d)",
         comm->rank, comm->rmaBaseStride, comm->rmaUserCtxStride, defaultUserStride, comm->globalRmaProxySupport,
         globalCrossNicSupport, comm->contiguousRanksPerHost, comm->config.numRmaCtx);
  }
  return ncclSuccess;
}

NCCL_PARAM(GroupSize, "P2P_SCHEDULE_GROUP_SIZE", NCCL_MAX_DEV_WORK_P2P_PER_BATCH);

static ncclResult_t ncclP2pSchedule(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclNodeRanks* nodeRanks = comm->nodeRanks;
  int groupSize = (comm->nNodes > 1) ? ncclParamGroupSize() : comm->maxLocalRanks;
  for (int node = 0; node < comm->nNodes; node++) {
    int localRanks = nodeRanks[node].localRanks;
    if (localRanks % groupSize != 0 || localRanks < groupSize) groupSize = gcd(groupSize, nodeRanks[node].localRanks);
  }
  // p2pChannelShiftSize is set by rcclCommSetP2pShiftSize() before this function;
  // do not overwrite the RCCL-specific channel mapping (defaults to bit-reversal = -1).

  int local = comm->localRank % groupSize;
  int group = comm->localRank / groupSize;
  int nGroups = comm->nRanks / groupSize;
  int nGroupsPow2 = pow2Up(nGroups);

  int *groupToNode = nullptr, *groupToLocal = nullptr, *cumulativeNetRecvCounts = nullptr;
  int groupCount = 0;
  uint32_t groupRound = 0, groupDelta = 0;
  int round = 0;
  int scheduleGroup = 0;
  int nGroupsPerEpoch = 0;
  bool pxnEnabled = comm->nNodes > 1 && ncclPxnDisable(comm) == 0;
  // localRanks can span hosts on MNNVL, while PXN aggregation is host-local.
  int gpusPerHost = 0;
  for (int i = 0; i < comm->localRanks; i++) {
    int rank = comm->localRankToRank[i];
    if (comm->peerInfo[rank].hostHash == comm->peerInfo[comm->rank].hostHash) gpusPerHost++;
  }
  int netPeersPerGroup = pxnEnabled ? divUp(groupSize, gpusPerHost) : groupSize;
  NCCLCHECK(ncclCalloc(&groupToNode, nGroups));                     // node hosting the group
  NCCLCHECKGOTO(ncclCalloc(&groupToLocal, nGroups), ret, cleanup); // local offset of the group
  for (int n = 0; n < comm->nNodes; ++n) {
    if (0 != comm->nodeRanks[n].localRanks % groupSize) {
      WARN("nLocals = %d should be a diviser of the number of ranks in node %d = %d", groupSize, n,
           comm->nodeRanks[n].localRanks);
      ret = ncclInternalError;
      goto cleanup;
    }
    int nGroupsInNode = comm->nodeRanks[n].localRanks / groupSize;
    for (int g = 0; g < nGroupsInNode; ++g) {
      groupToLocal[groupCount] = g * groupSize;
      groupToNode[groupCount] = n;
      groupCount++;
    }
    if (n < comm->node) group += nGroupsInNode;
  }
  if (groupCount != nGroups) {
    WARN("Group creation failed: %d vs %d", groupCount, nGroups);
    ret = ncclInternalError;
    goto cleanup;
  }
  INFO(NCCL_GRAPH, "%s: group size used is %d", __func__, groupSize);

  NCCLCHECKGOTO(ncclCalloc(&cumulativeNetRecvCounts, nGroups + 1), ret, cleanup);
  // When enumerating peer deltas we use the quadratic formula (x*x+x)/2 mod N.
  // Since that formula only produces valid permutations when N is a pow of 2,
  // we let N = pow2Up(n) and filter out results greater-eq to n.
  // Example sequence for 16 ranks: 0, 1, 3, 6, 10, 15, 5, 12, 4, 13, 7, 2, 14, 11, 9, 8
  do {
    if (groupDelta < nGroups) {
      int sendGroup = (group + groupDelta) % nGroups;
      int recvGroup = (group - groupDelta + nGroups) % nGroups;
      int sendNode = groupToNode[sendGroup];
      int recvNode = groupToNode[recvGroup];
      int recvRank = nodeRanks[recvNode].localRankToRank[groupToLocal[recvGroup] + local];
      int peerIndex;
      // Classify the receive group using one representative rank. A group using NET
      // contributes one peer per estimated source host with PXN, or one per rank otherwise.
      bool usesNet = ncclTopoRankToIndex(comm->topo, recvRank, &peerIndex, false) != ncclSuccess;
      cumulativeNetRecvCounts[scheduleGroup + 1] =
        cumulativeNetRecvCounts[scheduleGroup] + (usesNet ? netPeersPerGroup : 0);
      scheduleGroup++;
      for (int delta = 0; delta < groupSize; delta++) {
        int sendLocal = groupToLocal[sendGroup] + (local + delta) % groupSize;
        int recvLocal = groupToLocal[recvGroup] + (local - delta + groupSize) % groupSize;
        comm->p2pSchedule[round].sendRank = nodeRanks[sendNode].localRankToRank[sendLocal];
        comm->p2pSchedule[round].recvRank = nodeRanks[recvNode].localRankToRank[recvLocal];
        round += 1;
      }
    }
    groupRound += 1;
    groupDelta = (groupDelta + groupRound) & (nGroupsPow2 - 1);
  } while (groupRound != nGroupsPow2);

  if (round != comm->nRanks) {
    WARN("P2p schedule creation has bugs.");
    ret = ncclInternalError;
    goto cleanup;
  }
  nGroupsPerEpoch = std::max(1, comm->p2pnChannels / comm->p2pnChannelsPerPeer);
  comm->p2pA2aMinPeers = INT_MAX;
  comm->p2pA2aMaxPeers = 0;
  for (int begin = 0; begin < nGroups; begin += nGroupsPerEpoch) {
    int end = std::min(begin + nGroupsPerEpoch, nGroups);
    int peers = cumulativeNetRecvCounts[end] - cumulativeNetRecvCounts[begin];
    if (peers == 0) continue;
    comm->p2pA2aMinPeers = std::min(comm->p2pA2aMinPeers, peers);
    comm->p2pA2aMaxPeers = std::max(comm->p2pA2aMaxPeers, peers);
  }
  if (comm->p2pA2aMinPeers == INT_MAX) comm->p2pA2aMinPeers = 0;
  TRACE(NCCL_INIT,
        "%s: MNNVL %d nodes %d ranks %d, rank %d node %d local ranks %d, NVL domain range [%d-%d], group %d, "
        "group size used is %d, groups %d, GPUs/host %d, PXN %d, NET recv peers/group %d, P2P channels %d, "
        "channels/peer %d configured %d, groups/epoch %d, total NET peers %d, A2A NET peer range [%d-%d]",
        __func__, comm->MNNVL, comm->nNodes, comm->nRanks, comm->rank, comm->node, comm->localRanks,
        comm->minLocalRanks, comm->maxLocalRanks, group, groupSize, nGroups, gpusPerHost, pxnEnabled, netPeersPerGroup,
        comm->p2pnChannels, comm->p2pnChannelsPerPeer, comm->config.nChannelsPerNetPeer, nGroupsPerEpoch,
        cumulativeNetRecvCounts[nGroups], comm->p2pA2aMinPeers, comm->p2pA2aMaxPeers);

cleanup:
  free(groupToNode);
  free(groupToLocal);
  free(cumulativeNetRecvCounts);
  return ret;
}

#ifdef ENABLE_WARP_SPEED
static bool willEnableWarpSpeed(struct ncclComm* parent, struct ncclComm* comm, int nNodes) {
  return rcclParamWarpSpeedForceEnable() > 0 || ((!parent || comm->isGrow) && rcclCanUseWarpSpeedAuto(comm, nNodes));
}
#endif

// [RCCL] Only enter the extra bootstrap collective if rank 0 advertised an init-time report.
static ncclResult_t startInitRasDiagnostics(struct ncclComm* comm) {
  if (comm->peerInfo[0].rasDiagGeneration == 0) {
    if (comm->rank == 0 && ncclParamRasDiagnostics() && ncclParamRasEnable() != 1)
      (void)ncclRunRasDiagnostics(comm); // Print the usual RAS-disabled message.
    return ncclSuccess;
  }
  bool queued = comm->rank == 0 && ncclRunRasDiagnostics(comm) == ncclSuccess;
  if (comm->nRanks > 1)
    NCCLCHECK(bootstrapBroadcast(comm->bootstrap, comm->rank, comm->nRanks, 0, &queued, sizeof(queued)));
  if (queued && comm->rasRegistered) ncclRasCommExpectDiagnostics(comm);
  return ncclSuccess;
}

// [RCCL] With NCCL_CROSS_NIC=2 (auto), send one cross-rail RDMA message per rank before GIN/RMA pick
// full-mesh; all ranks agree, and any error or timeout selects rail (AICOMRCCL-4084).
NCCL_PARAM(CrossNicProbe, "CROSS_NIC_PROBE", 1);
NCCL_PARAM(CrossNicProbeTimeoutMs, "CROSS_NIC_PROBE_TIMEOUT_MS", 5000);

#define RCCL_XNIC_PROBE_TAG 0x7843

// Probe outcome, ordered so a min-reduction across ranks keeps the worst one.
enum rcclXnicProbeStatus : int {
  rcclXnicProbeHardFail = 0,  // a completion error: the fabric rejected a cross-rail transfer
  rcclXnicProbeSoftFail = 1,  // timeout, abort or a setup error: unproven, but not evidence of rail-only
  rcclXnicProbeOk = 2,
};

// Per-process memory of earlier probes, so later communicators skip the probe and its timeout.
// A hard failure means the fabric is rail-only for every host set. Success and soft failure are
// kept per host set: a split communicator can span different nodes, and a timeout on one host set
// says nothing about another. On a rail-only fabric that drops cross-rail sends without a
// completion error within the deadline, the soft entry keeps later comms from waiting again.
static bool rcclXnicProbeRailOnly = false;
static std::mutex rcclXnicProbeCacheMutex;
static std::vector<uint64_t> rcclXnicProbeReachableHostSets;
static std::vector<uint64_t> rcclXnicProbeUnreachableHostSets;

struct rcclXnicProbeInfo {
  char handle[NCCL_NET_HANDLE_MAXSIZE];
  int dev;
  int valid;
};

// Hash of the communicator's distinct hosts; identical on every rank (peerInfo is agreed).
static uint64_t rcclXnicHostSetKey(const struct ncclComm* comm) {
  std::vector<uint64_t> hosts(comm->nRanks);
  for (int r = 0; r < comm->nRanks; r++) hosts[r] = comm->peerInfo[r].hostHash;
  std::sort(hosts.begin(), hosts.end());
  hosts.erase(std::unique(hosts.begin(), hosts.end()), hosts.end());
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint64_t v : hosts) h = (h ^ v) * 0x100000001b3ull;
  return h;
}

// Rank on the next node, with a different local net device, that `rank` sends its probe to; -1 if none.
// Same rail is approximated as "same local net device index" (rail k = local NIC k on every node).
static int rcclXnicProbeTarget(const struct rcclXnicProbeInfo* info, int rank, int cr, int nNodes) {
  if (!info[rank].valid) return -1;
  int node = rank / cr, local = rank % cr, nextNode = (node + 1) % nNodes;
  for (int k = 1; k < cr; k++) {
    int t = nextNode * cr + (local + k) % cr;
    if (info[t].valid && info[t].dev != info[rank].dev) return t;
  }
  return -1;
}

// Runs the probe on every rank and returns the agreed (worst) status. Never fails because the
// fabric is unreachable; only bootstrap or allocation errors are returned.
static ncclResult_t rcclCrossNicProbe(struct ncclComm* comm, int* agreedStatus, int* failedTarget) {
  *agreedStatus = rcclXnicProbeOk;
  *failedTarget = -1;
  const int cr = comm->contiguousRanksPerHost;
  const int nNodes = comm->nRanks / cr;
  struct rcclXnicProbeInfo* info = NULL;
  void* lComm = NULL;
  void* sComm = NULL;
  void** rComms = NULL;
  void** rReqs = NULL;
  void** rMh = NULL;
  void* sReq = NULL;
  void* sMh = NULL;
  int* recvBufs = NULL;
  int nIn = 0, nAccepted = 0, nRecvDone = 0, target = -1;
  int sendBuf = comm->rank;
  int status = rcclXnicProbeOk;
  bool sendDone = false;
  ncclResult_t ret = ncclSuccess;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ncclParamCrossNicProbeTimeoutMs());
  // Timeout and abort are soft: they do not prove the fabric is rail-only.
  auto stopSoft = [&]() {
    return COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) ||
           std::chrono::steady_clock::now() > deadline;
  };

  NCCLCHECKGOTO(ncclCalloc(&info, comm->nRanks), ret, exit);
  {
    struct rcclXnicProbeInfo* me = info + comm->rank;
    int64_t netId;
    me->valid = (ncclTopoGetLocalNet(comm->topo, comm->rank, 0, &netId, &me->dev) == ncclSuccess);
    if (me->valid) {
      ncclResult_t r;
      NOWARN(r = comm->ncclNet->listen(comm->netContext, me->dev, me->handle, &lComm), NCCL_NET);
      if (r != ncclSuccess) {
        me->valid = 0;
        lComm = NULL;
      }
    }
  }
  // Every rank takes part in the allgather and the final agreement, whatever happens locally.
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, info, sizeof(*info)), ret, exit);

  target = rcclXnicProbeTarget(info, comm->rank, cr, nNodes);
  for (int r = 0; r < comm->nRanks; r++) {
    if (rcclXnicProbeTarget(info, r, cr, nNodes) == comm->rank) nIn++;
  }
  if (nIn > 0) {
    NCCLCHECKGOTO(ncclCalloc(&rComms, nIn), ret, exit);
    NCCLCHECKGOTO(ncclCalloc(&rReqs, nIn), ret, exit);
    NCCLCHECKGOTO(ncclCalloc(&rMh, nIn), ret, exit);
    NCCLCHECKGOTO(ncclCalloc(&recvBufs, nIn), ret, exit);
  }

  // Connect and accept until everything is up or the deadline passes.
  while (status == rcclXnicProbeOk && ((target >= 0 && sComm == NULL) || nAccepted < nIn)) {
    ncclResult_t r = ncclSuccess;
    if (target >= 0 && sComm == NULL) {
      NOWARN(r = comm->ncclNet->connect(comm->netContext, info[comm->rank].dev, info[target].handle, &sComm, NULL),
             NCCL_NET);
      if (r != ncclSuccess) {
        sComm = NULL;
        status = rcclXnicProbeSoftFail;
        break;
      }
    }
    if (nAccepted < nIn && lComm) {
      NOWARN(r = comm->ncclNet->accept(lComm, rComms + nAccepted, NULL), NCCL_NET);
      if (r != ncclSuccess) {
        status = rcclXnicProbeSoftFail;
        break;
      }
      if (rComms[nAccepted]) nAccepted++;
    }
    if (stopSoft()) status = rcclXnicProbeSoftFail;
  }

  // One small host-memory message each way. Only an error from test() (a completion error) is hard.
  if (status == rcclXnicProbeOk) {
    ncclResult_t r = ncclSuccess;
    if (sComm) {
      NOWARN(r = comm->ncclNet->regMr(sComm, &sendBuf, sizeof(sendBuf), NCCL_PTR_HOST, &sMh), NCCL_NET);
      if (r != ncclSuccess) {
        sMh = NULL;
        status = rcclXnicProbeSoftFail;
      }
    }
    for (int i = 0; status == rcclXnicProbeOk && i < nAccepted; i++) {
      NOWARN(r = comm->ncclNet->regMr(rComms[i], recvBufs + i, sizeof(int), NCCL_PTR_HOST, rMh + i), NCCL_NET);
      if (r != ncclSuccess) {
        rMh[i] = NULL;
        status = rcclXnicProbeSoftFail;
      }
    }
    sendDone = (sComm == NULL);
    while (status == rcclXnicProbeOk && (!sendDone || nRecvDone < nAccepted)) {
      if (!sendDone) {
        if (sReq == NULL) {
          NOWARN(r = comm->ncclNet->isend(sComm, &sendBuf, sizeof(sendBuf), RCCL_XNIC_PROBE_TAG, sMh, NULL, &sReq),
                 NCCL_NET);
          if (r != ncclSuccess) {
            status = rcclXnicProbeSoftFail;
            break;
          }
        }
        if (sReq) {
          int done = 0;
          NOWARN(r = comm->ncclNet->test(sReq, &done, NULL), NCCL_NET);
          if (r != ncclSuccess) {
            status = rcclXnicProbeHardFail;
            break;
          }
          if (done) {
            sendDone = true;
            sReq = NULL;
          }
        }
      }
      for (int i = 0; i < nAccepted && status == rcclXnicProbeOk; i++) {
        if (rComms[i] == NULL) continue;  // already received and closed
        if (rReqs[i] == NULL) {
          void* data = recvBufs + i;
          size_t size = sizeof(int);
          int tag = RCCL_XNIC_PROBE_TAG;
          NOWARN(r = comm->ncclNet->irecv(rComms[i], 1, &data, &size, &tag, rMh + i, NULL, rReqs + i), NCCL_NET);
          if (r != ncclSuccess) {
            status = rcclXnicProbeSoftFail;
            break;
          }
        }
        if (rReqs[i]) {
          int done = 0;
          NOWARN(r = comm->ncclNet->test(rReqs[i], &done, NULL), NCCL_NET);
          if (r != ncclSuccess) {
            status = rcclXnicProbeHardFail;
            break;
          }
          if (done) {
            rReqs[i] = NULL;
            nRecvDone++;
            NOWARN(comm->ncclNet->deregMr(rComms[i], rMh[i]), NCCL_NET);
            rMh[i] = NULL;
            NOWARN(comm->ncclNet->closeRecv(rComms[i]), NCCL_NET);
            rComms[i] = NULL;
          }
        }
      }
      if (status == rcclXnicProbeOk && stopSoft()) status = rcclXnicProbeSoftFail;
    }
  }
  if (status != rcclXnicProbeOk && target >= 0) *failedTarget = target;

  // Reached by every rank, whatever its local outcome, within about the deadline.
  NCCLCHECKGOTO(ncclBootstrapAllReduceMin(comm, &status), ret, exit);
  *agreedStatus = status;

exit:
  // Requests that never completed are abandoned; closing their comms releases them.
  if (sComm) {
    if (sMh) NOWARN(comm->ncclNet->deregMr(sComm, sMh), NCCL_NET);
    NOWARN(comm->ncclNet->closeSend(sComm), NCCL_NET);
  }
  for (int i = 0; i < nAccepted; i++) {
    if (rComms[i] == NULL) continue;
    if (rMh[i]) NOWARN(comm->ncclNet->deregMr(rComms[i], rMh[i]), NCCL_NET);
    NOWARN(comm->ncclNet->closeRecv(rComms[i]), NCCL_NET);
  }
  if (lComm) NOWARN(comm->ncclNet->closeListen(lComm), NCCL_NET);
  free(recvBufs);
  free(rMh);
  free(rReqs);
  free(rComms);
  free(info);
  return ret;
}

// Decides whether GIN/RMA may keep full-mesh connectivity. `ginOrRmaWanted` and every field read
// here are agreed across ranks; per-process settings only enter through the agreement on `mode`,
// so every rank that reaches the agreement also leaves it with the same answer.
// Clears *crossNicSupport when the fabric is (or was found to be) rail-only.
static ncclResult_t rcclCrossNicDecide(struct ncclComm* comm, bool ginOrRmaWanted, bool* crossNicSupport,
                                       bool* demoted) {
  *demoted = false;
  if (!*crossNicSupport || !ginOrRmaWanted || !comm->cuMemSupport || comm->nNodes <= 1 ||
      comm->contiguousRanksPerHost == INT_MAX || comm->contiguousRanksPerHost <= 1 ||
      comm->nRanks % comm->contiguousRanksPerHost != 0) {
    return ncclSuccess;
  }
  // 0: some rank set NCCL_CROSS_NIC or turned the probe off. 1: some rank already found the fabric
  // rail-only, or this host set unreachable. 2: probe. 3: every rank already saw this host set reachable.
  const uint64_t key = rcclXnicHostSetKey(comm);
  int mode = 2;
  if (!ncclTopoCrossNicIsAuto() || ncclParamCrossNicProbe() == 0) {
    mode = 0;
  } else {
    std::lock_guard<std::mutex> lock(rcclXnicProbeCacheMutex);
    auto has = [key](const std::vector<uint64_t>& v) { return std::find(v.begin(), v.end(), key) != v.end(); };
    if (rcclXnicProbeRailOnly || has(rcclXnicProbeUnreachableHostSets)) {
      mode = 1;
    } else if (std::find(rcclXnicProbeReachableHostSets.begin(), rcclXnicProbeReachableHostSets.end(), key) !=
               rcclXnicProbeReachableHostSets.end()) {
      mode = 3;
    }
  }
  NCCLCHECK(ncclBootstrapAllReduceMin(comm, &mode));
  if (mode == 0 || mode == 3) return ncclSuccess;
  if (mode == 1) {
    *crossNicSupport = false;
    *demoted = true;
    INFO(NCCL_INIT | NCCL_NET, "Cross-NIC probe: skipped, an earlier probe found cross-rail RDMA unreachable; "
         "using rail-connected GIN/RMA");
    return ncclSuccess;
  }

  int status = rcclXnicProbeOk, failedTarget = -1;
  auto t0 = std::chrono::steady_clock::now();
  NCCLCHECK(rcclCrossNicProbe(comm, &status, &failedTarget));
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (status == rcclXnicProbeOk) {
    std::lock_guard<std::mutex> lock(rcclXnicProbeCacheMutex);
    rcclXnicProbeReachableHostSets.push_back(key);
    INFO(NCCL_INIT | NCCL_NET, "Cross-NIC probe: cross-rail RDMA reachable (%.1f ms); keeping full-mesh GIN/RMA", ms);
    return ncclSuccess;
  }
  *crossNicSupport = false;
  *demoted = true;
  {
    std::lock_guard<std::mutex> lock(rcclXnicProbeCacheMutex);
    if (status == rcclXnicProbeHardFail) rcclXnicProbeRailOnly = true;
    rcclXnicProbeUnreachableHostSets.push_back(key);
  }
  if (failedTarget >= 0) {
    INFO(NCCL_INIT | NCCL_NET, "Cross-NIC probe: rank %d could not reach rank %d on a different rail", comm->rank,
         failedTarget);
  }
  if (comm->rank == 0) {
    WARN("NCCL_CROSS_NIC is unset and the cross-rail probe %s after %.0f ms; using rail-connected GIN/RMA. "
         "Set NCCL_CROSS_NIC=0 on rail-only fabrics (NIC k reaches only NIC k on other nodes) to skip the probe; "
         "CQE errors just above come from it.",
         status == rcclXnicProbeHardFail ? "failed" : "did not complete", ms);
  }
  return ncclSuccess;
}

static ncclResult_t initTransportsRank(struct ncclComm* comm, struct ncclComm* parent,
                                       uint64_t timers[TIMERS_INIT_COUNT]) {
  // We use 2 AllGathers
  // 1. { peerInfo, comm, compCap}
  // 2. { nChannels, graphInfo, topoRanks }
  ncclResult_t ret = ncclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int nNodes = 1;
  ncclAffinity affinitySave = {};
  struct ncclTopoGraph* ringGraph = &comm->graphs[NCCL_ALGO_RING];
  struct ncclTopoGraph* treeGraph = &comm->graphs[NCCL_ALGO_TREE];
  struct ncclTopoGraph* collNetChainGraph = &comm->graphs[NCCL_ALGO_COLLNET_CHAIN];
  struct ncclTopoGraph* collNetDirectGraph = &comm->graphs[NCCL_ALGO_COLLNET_DIRECT];
  struct ncclTopoGraph* nvlsGraph = &comm->graphs[NCCL_ALGO_NVLS];
  struct ncclTopoGraph* graphs[NCCL_NUM_ALGORITHMS] = {treeGraph, ringGraph, collNetDirectGraph, collNetChainGraph,
                                                       nvlsGraph, nvlsGraph, treeGraph};

  struct graphInfo {
    int pattern;
    int nChannels;
    int sameChannels;
    float bwIntra;
    float bwInter;
    int typeIntra;
    int typeInter;
    int crossNic;
  };

  struct allGatherInfo {
    struct graphInfo graphInfo[NCCL_NUM_ALGORITHMS];
    struct ncclTopoRanks topoRanks;
    int cpuArch;
    int cpuVendor;
    int localRanks;
    int nc;
    int romeTopoModelIdx;
    int treeCompact;
    // CE ReduceScatter per-chunk mode and resolved staging-slot count. Ranks that
    // disagree size peer windows differently and can SDMA past them.
    int ceReducePerChunk;
    int ceReduceNumStagingSlots;
    bool blocking;
    // [RCCL] fp8 ReduceScatter widening limits, agreed across ranks below (rcclAgreeFp8RsWiden), and whether this
    // opted-in rank failed to allocate its scratch.
    int64_t fp8RsWidenMinRanks;
    int64_t fp8RsWidenScratchMb;
    bool fp8RsWidenScratchFailed;
    bool pivotA2AEnabled;
    bool ll128Enabled;
    char hostname[128];
    int p2pnChannelsPerPeer;
    int p2pMaxPeers;
    float minNetBw;
    int maxDevsPerNic;
    int localNetDeviceCount;
    int localNetCountByBw;
    float localNetBw;
    int localCollNetCount;
    int isAllNvlink;
    bool nicFused;
    int minCTAs;
    int maxCTAs;
    int64_t symCtas;
    int symHierCtas;
    int64_t symHierChunkBytes;
    int64_t symHierPipeline;
  };

  int nChannelsOrig;
  struct allGatherInfo* allGather3Data = NULL;
  struct ncclTopoRanks** allTopoRanks = NULL;
  int *nodesFirstRank = NULL, *nodesTreePatterns = NULL;
  int* rings = NULL;
  int* nvbPeers = NULL;
  struct ncclProxyConnector proxyConn;
  int* pxnPeers = NULL;
  int64_t* localBusIds = NULL;
  int* topParentLocalRanks = NULL;
  int p2pLevel = -1;
  bool globalNicFused = false;
  uint64_t globalGinTypeBitMask = UINT64_MAX;
  bool globalCrossNicSupport = true;
  bool crossNicDemoted;  // set by rcclCrossNicDecide
  bool globalRmaPluginSupport = true;
  bool isOneLsaTeams = false;
  bool cuMemHostEnabled = true;

  int localNetDeviceCount = 0;
  int localNetCountByBw = 0;
  float localNetBw = 0.0f;
  int localCollNetCount = 0;
  int minLocalNetCount = INT_MAX;
  int maxLocalNetCount = 0;
  int minLocalCollNetCount = INT_MAX;
  int maxLocalCollNetCount = 0;
  int currentHostSize = 0;
  uint64_t prevHostHash = 0;

  timers[TIMER_INIT_ALLGATHER] = clockNano();
  // AllGather1 - begin
  NCCLCHECKGOTO(ncclCalloc(&comm->peerInfo, nranks + 1), ret, fail); // Extra rank to represent CollNet root
  NCCLCHECKGOTO(fillInfo(comm, comm->peerInfo + rank, comm->commHash), ret, fail);
  rcclFillSharedParentInfo(comm->peerInfo + rank, parent);
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, comm->peerInfo, sizeof(struct ncclPeerInfo)), ret, fail);
  COMPILER_ATOMIC_STORE(&comm->peerInfoValid, true, std::memory_order_release);
  rcclP2pBlocked(comm->peerInfo, nranks, &comm->p2pBlocked, &comm->p2pAllBlocked);

  comm->cuMemSupport = 1;
  comm->cuMemGdrSupport = 1;
  comm->gpuCftSupport = comm->peerInfo[0].gpuCftSupport;
  comm->gpuCftMulticastSupport = comm->peerInfo[0].gpuCftMulticastSupport;
  comm->gpuCftCountedSupport = comm->peerInfo[0].gpuCftCountedSupport;
  comm->minDriverVersion = comm->peerInfo[0].cudaDriverVersion;
  comm->contiguousRanksPerHost = 0;
  currentHostSize = 0;
  prevHostHash = comm->peerInfo[0].hostHash;
  for (int i = 0; i < nranks; i++) {
    // "Contiguous" host size detection: ranks are only considered on the same "contiguous" host if they are
    // adjacent and have the same host hash.
    if (comm->peerInfo[i].hostHash != prevHostHash) {
      if (comm->contiguousRanksPerHost == 0) {
        comm->contiguousRanksPerHost = currentHostSize;
      } else if (currentHostSize != comm->contiguousRanksPerHost) {
        comm->contiguousRanksPerHost = INT_MAX;
      }
      prevHostHash = comm->peerInfo[i].hostHash;
      currentHostSize = 1;
    } else {
      currentHostSize++;
    }
    if (i == nranks - 1) {
      if (comm->contiguousRanksPerHost == 0) {
        comm->contiguousRanksPerHost = currentHostSize;
      } else if (currentHostSize != comm->contiguousRanksPerHost) {
        comm->contiguousRanksPerHost = INT_MAX;
      }
    }

    if (comm->peerInfo[i].version != comm->peerInfo[rank].version) {
      WARN("Mismatched NCCL version detected : rank %d version %d rank %d version %d", i, comm->peerInfo[i].version,
           rank, comm->peerInfo[rank].version);
      ret = ncclInvalidUsage;
      goto fail;
    }
    if (comm->peerInfo[i].hostHash != comm->peerInfo[rank].hostHash) nNodes++;
    if (!comm->peerInfo[i].cuMemSupport) comm->cuMemSupport = 0;
    cuMemHostEnabled &= comm->peerInfo[i].cuMemHostSupport;
    if (comm->peerInfo[i].gpuCftSupport < comm->gpuCftSupport) {
      comm->gpuCftSupport = comm->peerInfo[i].gpuCftSupport;
    }
    comm->gpuCftMulticastSupport &= comm->peerInfo[i].gpuCftMulticastSupport;
    comm->gpuCftCountedSupport &= comm->peerInfo[i].gpuCftCountedSupport;
    // NVIDIA MLOPart names set mloPart != UNDEF only on real partitions.
    // HIP fillInfo also stamps mloPart=0 on every physical function-0 GPU as a
    // topo overlay hint; that is not an MLO partition and must not suppress
    // GIN / symmetricSupport (otherwise multi-node CE window register falls
    // into windowRegisterNonSym and hipIpcGetMemHandle fails on cuMem).
    if (comm->peerInfo[i].mloPart != NCCL_TOPO_UNDEF) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
      int fn = (int)(comm->peerInfo[i].busId & 0xf);
      if (!(comm->peerInfo[i].mloPart == 0 && fn == 0))
#endif
        comm->hasMloPart = true;
    }
    for (int j = 0; j < i; j++) {
      // NVML device is agnostic to MloPart being used. On NVIDIA MLOPart, each partition has a different GPU UUID.
      comm->hasMultiRankNvml |= (comm->peerInfo[i].hostHash == comm->peerInfo[j].hostHash) &&
                                (comm->peerInfo[i].nvmlDev == comm->peerInfo[j].nvmlDev);
      // The UUID alone does not identify a partition on AMD. hipDeviceGetUuid returns ROCr's
      // HSA_AMD_AGENT_INFO_UUID, which is KFD's per-device unique_id, so all 8 CPX partitions of one
      // MI300X OAM report one UUID. busId separates them: HIP reports the KFD location_id function
      // (0000:1b:00.0-.7), unique per partition. Two ranks really on one partition still match both
      // terms and are still refused, which is what NCCL_MULTI_RANK_GPU_ENABLE=1 gives up wholesale.
      if (!ncclParamMultiRankGpuEnable() && (comm->peerInfo[i].hostHash == comm->peerInfo[j].hostHash) &&
          (comm->peerInfo[i].busId == comm->peerInfo[j].busId) &&
          memcmp(&comm->peerInfo[i].gpuUuid, &comm->peerInfo[j].gpuUuid, sizeof(cudaUUID_t)) == 0) {
        WARN("Multiple Ranks are using the same GPU/Partition. Set NCCL_MULTI_RANK_GPU_ENABLE=1 to enable this "
             "configuration.");
        return ncclInvalidUsage;
      }
    }
    globalGinTypeBitMask &= comm->peerInfo[i].supportedGinTypeBitMask;
    globalCrossNicSupport &= comm->peerInfo[i].crossNicSupport;
    globalRmaPluginSupport &= comm->peerInfo[i].rmaPluginAvailable;
    comm->cuMemGdrSupport &= comm->peerInfo[i].cuMemGdrSupport;
    comm->minDriverVersion = std::min(comm->peerInfo[i].cudaDriverVersion, comm->minDriverVersion);
  }
  // child communicators may share the proxy state, thus only its owner initializes the agreed mode
  if (comm->sharedRes->owner == comm) comm->sharedRes->proxyState->cuMemHostEnabled = cuMemHostEnabled;
  if (rank == 0) {
    for (int i = 1; i < nranks; i++) {
      if (comm->peerInfo[0].gitVersionHash != comm->peerInfo[i].gitVersionHash) {
        ATTN("Mismatched RCCL git versions detected: rank 0 fingerprint 0x%08x, rank %d fingerprint 0x%08x",
             comm->peerInfo[0].gitVersionHash, i, comm->peerInfo[i].gitVersionHash);
        break;
      }
    }
  }
  rcclSetTuningPartition(comm);
  rcclSetIbGdrFlushFlag(comm, parent);

  // AllGather1 - end
  timers[TIMER_INIT_ALLGATHER] = clockNano() - timers[TIMER_INIT_ALLGATHER];

  // Check for MNNVL support
  NCCLCHECKGOTO(ncclGetUserP2pLevel(&p2pLevel), ret, fail);
  {
    const int mnnvlEnable = ncclParamMNNVLEnable();
    const bool isGfx1250 = comm->archName && IsArchMatch(comm->archName, "gfx1250");
    // Auto (default=2): multi-node, or single-node gfx1250
    const bool mnnvlAutoScope = (nNodes > 1 || isGfx1250) && p2pLevel != 0;
    if (mnnvlEnable == 1 || (mnnvlEnable != 0 && mnnvlAutoScope)) {
      NCCLCHECKGOTO(ncclMnnvlCheck(comm), ret, fail);
    }
  }

  do {
    // Compute intra-process ranks
    int intraProcRank0 = -1, intraProcRank = -1, intraProcRanks = 0;

    comm->nvlsRegSupport = 1;
    for (int i = 0; i < nranks; i++) {
      comm->minCompCap = std::min(comm->minCompCap, comm->peerInfo[i].cudaCompCap);
      comm->maxCompCap = std::max(comm->maxCompCap, comm->peerInfo[i].cudaCompCap);
      if ((comm->peerInfo[i].hostHash == comm->peerInfo[rank].hostHash) &&
          (comm->peerInfo[i].pidHash == comm->peerInfo[rank].pidHash)) {
        // Rank is in same process
        if (intraProcRanks == 0) intraProcRank0 = i;
        if (i == rank) intraProcRank = intraProcRanks;
        intraProcRanks++;
        if (intraProcRank0 == rank && rank != i) {
          comm->peerInfo[i].comm->intraNext = comm->intraNext;
          comm->intraNext = comm->peerInfo[i].comm;
        }
      }

      if (comm->nvlsRegSupport) {
        for (int j = i + 1; j < nranks; j++) {
          if (comm->peerInfo[i].hostHash == comm->peerInfo[j].hostHash &&
              comm->peerInfo[i].pidHash == comm->peerInfo[j].pidHash) {
            comm->nvlsRegSupport = 0;
            break;
          }
        }
      }
    }

    // Buffer Registration is not supported with MNNVL
    if (comm->MNNVL) comm->nvlsRegSupport = 0;
    else if (ncclParamSingleProcMemRegEnable()) comm->nvlsRegSupport = 1;

    TRACE(NCCL_INIT, "pidHash[%d] %lx intraProcRank %d intraProcRanks %d intraProcRank0 %d", rank,
          comm->peerInfo[rank].pidHash, intraProcRank, intraProcRanks, intraProcRank0);
    if (intraProcRank == -1 || intraProcRank0 == -1 || comm->peerInfo[intraProcRank0].comm == NULL) {
      WARN("Failed to determine intra proc ranks rank %d hostHash %lx pidHash %lx intraProcRank %d intraProcRanks %d "
           "intraProcRank0 %d",
           rank, comm->peerInfo[rank].hostHash, comm->peerInfo[rank].pidHash, intraProcRank, intraProcRanks,
           intraProcRank0);
      ret = ncclInternalError;
      goto fail;
    }
    struct ncclComm* comm0 = comm->peerInfo[intraProcRank0].comm;
    if (intraProcRank == 0 && comm != comm0) {
      WARN("Intra-process rank 0 communicator mismatch: comm %p intraComm0 %p", comm, comm0);
      ret = ncclInternalError;
      goto fail;
    }
    comm->intraComm0 = comm0;
    comm->intraRank = intraProcRank;
    comm->intraRanks = intraProcRanks;
    comm->intraBarrierPhase = 0;
    comm->intraBarrierCounter = 0;
    comm->intraBarrierGate = 0;
  } while (0);

  timers[TIMER_INIT_TOPO] = clockNano();

  // Dump XML if requested by user
  const char* dumpXmlFile;
  dumpXmlFile = ncclGetEnv("NCCL_TOPO_DUMP_FILE");
  if (dumpXmlFile) {
    NCCLCHECKGOTO(ncclTopoGetSystem(comm, NULL, dumpXmlFile), ret, fail);
  }
  // Topo detection / System graph creation
  NCCLCHECKGOTO(ncclTopoGetSystem(comm, &comm->topo), ret, fail);
  comm->topo->tuning = rcclGetTuningIndexForArch(comm->archName);
  INFO(NCCL_INIT, "Tuning index set to: %d", comm->topo->tuning);
  // save nRanks to ncclTopoSystem as indicator of multi-node
  comm->topo->nRanks = comm->nRanks;
  // init netGdrLevel
  comm->topo->netGdrLevel = -2;
  // init Pivot A2A related fields
  comm->topo->pivotA2AEnabled = false;
  comm->topo->pivotA2ANumBiRings = 0;
  // LL128
  comm->topo->ll128Enabled = false;
  // Topology hint if tree has been defined by model or User
  comm->topo->treeDefined = false;
  // Compute paths between GPUs and NICs
  NCCLCHECKGOTO(ncclTopoComputePaths(comm->topo, comm), ret, fail);

  // Remove inaccessible GPUs and unused NICs
  NCCLCHECKGOTO(ncclTopoTrimSystem(comm->topo, comm), ret, fail);
  // Recompute paths after trimming
  NCCLCHECKGOTO(ncclTopoComputePaths(comm->topo, comm), ret, fail);
  // Init search
  NCCLCHECKGOTO(ncclTopoSearchInit(comm->topo), ret, fail);
  // Decide on comm's CPU architecture.
  NCCLCHECKGOTO(ncclTopoComputeCommCPU(comm), ret, fail);
  // Print final topology
  NCCLCHECKGOTO(ncclTopoPrint(comm->topo), ret, fail);
  timers[TIMER_INIT_TOPO] = clockNano() - timers[TIMER_INIT_TOPO];

  // Set Affinity to a CPU local the our GPU, so that all memory we allocate
  // on the host is local.
  NCCLCHECKGOTO(ncclTopoGetCpuAffinity(comm->topo, comm->rank, &comm->cpuAffinity), ret, fail);
  if (ncclOsCpuCount(comm->cpuAffinity)) {
    NCCLCHECKGOTO(ncclOsGetAffinity(&affinitySave), ret, fail);
    NCCLCHECKGOTO(ncclOsSetAffinity(comm->cpuAffinity), ret, fail);
  }

  // Determine local CollNet support
  if (!collNetSupport(comm)) {
    comm->config.collnetEnable = 0;
  }

  NCCLCHECKGOTO(ncclNvlsInit(comm), ret, fail);

  // [RCCL] Compute hostIdx (based on hostHash)
  {
    comm->topo->nHosts = 0;
    for (int r = 0; r < nranks; r++) {
      int isNewHost = 1;
      // Check if this is the first time this hostname has been used
      for (int i = 0; i < r && isNewHost; i++) {
        if (comm->peerInfo[i].hostHash == comm->peerInfo[r].hostHash) {
          isNewHost = 0;
        }
      }
      if (isNewHost) {
        // Check if this is the same hostname associated with this rank
        if (comm->peerInfo[r].hostHash == comm->peerInfo[rank].hostHash) comm->topo->hostIdx = comm->topo->nHosts;
        comm->topo->nHosts++;
      }
    }
  }

  {
    bool nonUniformRanks = !uniformRanksPerHost(comm, nranks);
    bool isGfx1250 = comm->topo->nodes[GPU].count > 0 && IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250");
    comm->topo->skipPresetTopoMatching = nonUniformRanks || isGfx1250;
    if (comm->topo->skipPresetTopoMatching) {
      INFO(NCCL_INIT, "Rome model matching disabled %s", isGfx1250 ? "on gfx1250" : "due to non-uniform ranks per host");
    }
  }

  timers[TIMER_INIT_GRAPHS] = clockNano();
  // Get rings and trees
  memset(ringGraph, 0, sizeof(struct ncclTopoGraph));
  ringGraph->id = 0;
  ringGraph->pattern = NCCL_TOPO_PATTERN_RING;
  ringGraph->minChannels = 1;
  ringGraph->maxChannels = MAXCHANNELS / 2;
  NCCLCHECKGOTO(ncclTopoCompute(comm->topo, ringGraph), ret, fail);
  NCCLCHECKGOTO(ncclTopoPrintGraph(comm->topo, ringGraph), ret, fail);

  {
    const bool isGfx_115x_117x = rcclIsGfx1151Gfx117x(comm->topo->nodes[GPU].nodes[0].gpu.gcn);
    const bool isGfx_110x_120x = IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx110") ||
                                 IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx120");
    const bool p2pDisabled = rcclP2pOff(comm);
    /**
     * Identical with ncclTopoPreset() in connect.cc
     * We prefer intraGraphGen = true in case of p2pDisabled && isGfx_110x_120x for better performance
     */
    const bool intraGraphGen = rcclParamIntraGraphGen() || (p2pDisabled && isGfx_110x_120x);

    if (isGfx_115x_117x || intraGraphGen) {
      /**
       * GFX1151 and GFX117x (1 GPU/node): Uses Walecki + Greedy construction to generate 'nChannels'
       * edge-balanced Hamiltonian rings. For N nodes, N/2 perfect rings are guaranteed;
       * additional channels are balanced via greedy heuristics to saturate Fat-Tree/Clos fabrics.
       * Note: nNodes is only known AFTER bootstrapAllGather (Postset), but nChannels
       * is required during Preset. Therefore, nChannels cannot be auto-calculated
       * based on nNodes at this stage.
       * Recommended: Set nChannels via environment variable (e.g., 6 channels for
       * optimal 4-node load balancing). Missing channel data is backfilled
       * by repairMissingChannels() during Postset.
       *
       * In isGfx_110x_120x, defaultNumChannels = 56 is due to Minimum edge-balanced Hamiltonian
       * cycles in graph K8 (8 GPU case) = 14, and 56 is 14*4.
       */
      int initChannels = (int)rcclParamInitChannels();
      int defaultNumChannels =
        isGfx_115x_117x ? 6 /* 2 X (comm->nNodes - 1) */
                        : ((isGfx_110x_120x && p2pDisabled) ? 56 : ringGraph->nChannels);
      int numChannels = initChannels > 0 ? initChannels : defaultNumChannels;
      ringGraph->minChannels = 1;
      ringGraph->maxChannels = std::min(MAXCHANNELS / 2, numChannels);
      ringGraph->nChannels = std::max(ringGraph->minChannels, std::min(ringGraph->maxChannels, (int32_t)numChannels));
      INFO(NCCL_INIT,
           "intraGraphGen : %d rcclParamInitChannels:%d numChannels : %d ringGraph->minChannels: %d "
           "ringGraph->maxChannels: %d",
           (int)intraGraphGen, initChannels, numChannels, ringGraph->minChannels, ringGraph->maxChannels);
    }
  }
  INFO(NCCL_INIT, "ringGraph->nChannels = %d ", ringGraph->nChannels);

  memset(treeGraph, 0, sizeof(struct ncclTopoGraph));
  treeGraph->id = 1;
  treeGraph->pattern = NCCL_TOPO_PATTERN_BALANCED_TREE;
  treeGraph->minChannels = ringGraph->nChannels;
  treeGraph->maxChannels = ringGraph->nChannels;
  NCCLCHECKGOTO(ncclTopoCompute(comm->topo, treeGraph), ret, fail);
  NCCLCHECKGOTO(ncclTopoPrintGraph(comm->topo, treeGraph), ret, fail);

  memset(collNetChainGraph, 0, sizeof(struct ncclTopoGraph));
  collNetChainGraph->id = 2;
  collNetChainGraph->pattern = NCCL_TOPO_PATTERN_TREE;
  collNetChainGraph->collNet = 1;
  collNetChainGraph->minChannels = ringGraph->nChannels;
  collNetChainGraph->maxChannels = ringGraph->nChannels;

  memset(collNetDirectGraph, 0, sizeof(struct ncclTopoGraph));
  collNetDirectGraph->id = 4;
  collNetDirectGraph->pattern = NCCL_TOPO_PATTERN_COLLNET_DIRECT;
  collNetDirectGraph->collNet = 1;
  collNetDirectGraph->minChannels = 1;
  collNetDirectGraph->maxChannels = MAXCHANNELS;
  if (comm->config.collnetEnable) {
    NCCLCHECKGOTO(ncclTopoCompute(comm->topo, collNetChainGraph), ret, fail);
    NCCLCHECKGOTO(ncclTopoPrintGraph(comm->topo, collNetChainGraph), ret, fail);
    NCCLCHECKGOTO(ncclTopoCompute(comm->topo, collNetDirectGraph), ret, fail);
    NCCLCHECKGOTO(ncclTopoPrintGraph(comm->topo, collNetDirectGraph), ret, fail);
  }

  memset(nvlsGraph, 0, sizeof(struct ncclTopoGraph));
  nvlsGraph->id = 3;
  nvlsGraph->pattern = NCCL_TOPO_PATTERN_NVLS;
  nvlsGraph->minChannels = 1;
  nvlsGraph->maxChannels = MAXCHANNELS;
  if (comm->nvlsSupport) {
    NCCLCHECKGOTO(ncclTopoCompute(comm->topo, nvlsGraph), ret, fail);
    NCCLCHECKGOTO(ncclTopoPrintGraph(comm->topo, nvlsGraph), ret, fail);
  }
  timers[TIMER_INIT_GRAPHS] = clockNano() - timers[TIMER_INIT_GRAPHS];

  bool allXgmi, hasPeerAccess;
  int localDevCount;
  allXgmi = true;
  hasPeerAccess = true;

  if (CUDACLEARERROR(cudaGetDeviceCount(&localDevCount)) != cudaSuccess) {
    WARN("cudaGetDeviceCount failed; treating all peers as non-accessible for "
         "clique setup");
    localDevCount = 0;
  }

  // RCCL: HIP_VISIBLE_DEVICES may differ per rank, so precompute each rank's
  // busId so we compare them later.
  NCCLCHECKGOTO(ncclCalloc(&localBusIds, nranks), ret, fail);
  for (int j = 0; j < nranks; j++) {
    int cudaDevJ = comm->peerInfo[j].cudaDev;
    if (cudaDevJ < 0 || cudaDevJ >= localDevCount || getBusId(cudaDevJ, &localBusIds[j]) != ncclSuccess) {
      localBusIds[j] = -1;
    }
  }

  // Check that all the GPUs have peer access to one another and are XGMI connected
  for (int i = 0; i < nranks && hasPeerAccess; i++) {
    int cudaDev1 = comm->peerInfo[i].cudaDev;
    for (int j = 0; j < nranks; j++) {
      if (i == j) continue;
      int cudaDev2 = comm->peerInfo[j].cudaDev;
      int p2p;

      // RCCL: HIP_VISIBLE_DEVICES may differ per rank, so check that the peer
      // device is visible in this process and that its busId matches.
      if (cudaDev1 < 0 || cudaDev1 >= localDevCount || cudaDev2 < 0 || cudaDev2 >= localDevCount) {
        hasPeerAccess = false;
        break;
      }

      if (localBusIds[j] == -1 || localBusIds[j] != comm->peerInfo[j].busId) {
        hasPeerAccess = false;
        break;
      }

      if (hipDeviceCanAccessPeer(&p2p, cudaDev1, cudaDev2) != hipSuccess || !p2p) {
        hasPeerAccess = false;
        break;
      }

      bool isXGMI;
      // Limit to single intermediate GPU for enabling clique
      NCCLCHECKGOTO(ncclTopoGetLinkType(comm->topo, comm->peerInfo[i].nvmlDev, comm->peerInfo[j].nvmlDev, &isXGMI, 1),
                    ret, fail);
      allXgmi &= isXGMI;
    }
  }
  // Initialize num P2P LL buffers for this communicator. gfx1250 internodal LL128 needs the
  // NET staging buffer even when NCCL_ALLOC_P2P_NET_LL_BUFFERS is unset: ENABLE=1 is the
  // opt-in (any nRanks). Default ENABLE=-1 does not use LL128, so it does not auto-allocate.
  comm->allocP2pNetLLBuffers =
    rcclAllocP2pNetLLBuffers(comm->cudaArch, nNodes, nranks, ncclParamP2pLL128Enable(),
                             ncclParamAllocP2pNetLLBuffers());

  if (comm->rank == ncclParamGraphDumpFileRank()) {
    struct ncclTopoGraph* dumpGraphs[5] = {ringGraph, treeGraph, collNetDirectGraph, collNetChainGraph, nvlsGraph};
    NCCLCHECKGOTO(ncclTopoDumpGraphs(comm->topo, 5, dumpGraphs), ret, fail);
  }

  // Cap maxP2pPeers to nRanks
  if (comm->config.maxP2pPeers != NCCL_CONFIG_UNDEF_INT && comm->config.maxP2pPeers > comm->nRanks) {
    INFO(NCCL_INIT, "Max P2P Peers %d is too high, capping to communicator size %d", comm->config.maxP2pPeers,
         comm->nRanks);
    comm->config.maxP2pPeers = comm->nRanks;
  }
  // Compute nChannels per peer for p2p
  NCCLCHECKGOTO(ncclTopoComputeP2pChannelsPerPeer(comm), ret, fail);

  if ((comm->topo->type & RCCL_TOPO_4P2H_ROME) && (comm->topo->type & RCCL_TOPO_GDR_ALL)) {
    if (rcclParamP2pNetDisable() == 0) {
      if (!(comm->topo->type & RCCL_TOPO_FORCE_INTRA)) comm->p2pNet = 1;
      INFO(NCCL_INIT, "RCCL enabled same node P2P over network");
    } else INFO(NCCL_INIT, "RCCL force disabled same node P2P over network");
  }
  // Because timers[[TIMER_INIT_ALLGATHER] already contains the timing of the first allgather,
  // we temporarily store the start time of the subsequent one in an as-of-yet unused CONNECT timer.
  timers[TIMER_INIT_CONNECT] = clockNano();
  // AllGather3 - begin
  NCCLCHECKGOTO(ncclCalloc(&allGather3Data, nranks), ret, fail);
  int idx;
  // GPU node ids include the MLOPart overlay (and a local-rank-on-DEV field), so they
  // no longer match the raw PCI busId. Look up this rank's GPU node instead.
  NCCLCHECKGOTO(ncclTopoRankToIndex(comm->topo, rank, &idx, /*showWarn=*/true), ret, fail);
  allGather3Data[rank].nc = 2;
  if (comm->topo->nodes[GPU].count == comm->topo->nRanks &&
      IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx906") && allXgmi)
    allGather3Data[rank].nc = 4;
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx908"))
    allGather3Data[rank].nc = std::max(4 / ringGraph->nChannels, 2);
  if (comm->topo->nodes[GPU].count == comm->topo->nRanks && (comm->topo->type & RCCL_TOPO_CR8G))
    allGather3Data[rank].nc = 4;
  if (comm->topo->nodes[GPU].count == comm->topo->nRanks &&
      IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx90a"))
    allGather3Data[rank].nc = 4;
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx90a"))
    allGather3Data[rank].nc = std::max(allGather3Data[rank].nc, 4 / ringGraph->nChannels);
  if (ringGraph->nChannels > MAXCHANNELS / 2) allGather3Data[rank].nc = 1;
  // cheap fence is only safe with cache bypassing load/store availability in kernel.
  comm->cheapPostSendFenceOff = rcclComputeCheapPostSendFenceOff(comm->cudaArch, rcclParamCheapPostSendFenceOff(),
#ifdef HIP_UNCACHED_MEMORY
                                                                 true);
#else
                                                                 false);
#endif
  INFO(NCCL_INIT, "Cheap post-send fence is %s (Simple%s)", comm->cheapPostSendFenceOff ? "OFF" : "ON",
       comm->cudaArch == 1250 ? " and LL128" : "; LL128 always uses the full fence");
#if ENABLE_TDM_SIMPLE
  // gfx1250 only; the mover entry points are deleted elsewhere.
  comm->tdmSimpleEnable =
    rcclParamTdmSimpleEnable() && IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx1250");
  if (comm->tdmSimpleEnable) INFO(NCCL_INIT, "TDM SIMPLE path enabled");
  comm->tdmSimpleReduceEnable =
    rcclParamTdmSimpleReduceEnable() && IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx1250");
  if (comm->tdmSimpleReduceEnable) INFO(NCCL_INIT, "TDM SIMPLE reduce path enabled");
#endif
#if ENABLE_TDM_PRIM_LL128
  comm->tdmLl128Enable =
    rcclParamTdmLl128Enable() && IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx1250");
  if (comm->tdmLl128Enable) INFO(NCCL_INIT, "TDM LL128 path enabled");
#endif
  // RCCL: Only use one slice per primitive on some single node gfx9xx systems, only currently enabled for AllReduce, ReduceScatter, and AllGather
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx942") ||
      IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx950") ||
      IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx1250")) {
    comm->rcclUseOneSlice = nNodes == 1;
  }
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx942")) {
    // Multi-node MI300A
    int managed = 0;
    CUDACHECKGOTO(hipDeviceGetAttribute(&managed, hipDeviceAttributeDirectManagedMemAccessFromHost, 0), ret, fail);
    if (managed && nNodes > 1) {
      // This forces the minimum channels to 24
      allGather3Data[rank].nc = 6;
    } else {
      // MI300X
      if (nranks == 2)
        // NCCL_MIN_NCHANNELS=32
        allGather3Data[rank].nc = 16;
      else if (nranks == 4)
        // NCCL_MIN_NCHANNELS=24
        allGather3Data[rank].nc = 4;
    }
  }
#ifdef ENABLE_WARP_SPEED
  comm->topo->warpSpeedEnabled = willEnableWarpSpeed(parent, comm, nNodes);
#endif

  // For single node communicators that do not uses the full xgmi links per gpu, i.e., nranks < 8
  // Inflate the nChannels a bit to achieve higher b/w.
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx950")) {
    if (nranks == 2 && nNodes == 1) {
      allGather3Data[rank].nc = 16;
    } else if (nranks == 4 && nNodes == 1) {
      allGather3Data[rank].nc = 8;
    } else {
      allGather3Data[rank].nc = 4;
    }
  }

  // gfx1250 defaults to the full pool; ncclTopoPostset caps nc by CU count and NCCL_MAX_NCHANNELS.
  if (IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx1250")) {
    allGather3Data[rank].nc = MAXCHANNELS;
  }

  allGather3Data[rank].pivotA2AEnabled = comm->topo->pivotA2AEnabled && rcclParamPivotAlltoallEnable();
  // Default-enable LL128 on gfx1250 so NCCL_PROTO=LL128 is honored without
  // also requiring RCCL_LL128_FORCE_ENABLE=1.
  comm->topo->ll128Enabled = comm->topo->ll128Enabled || rcclParamLL128ForceEnable() ||
                             IsArchMatch(comm->topo->nodes[GPU].nodes[idx].gpu.gcn, "gfx1250");
  allGather3Data[rank].ll128Enabled = comm->topo->ll128Enabled;

  if (comm->ncclNet && comm->ncclNet->devices) {
    int gpu;
    NCCLCHECKGOTO(comm->ncclNet->devices(&localNetDeviceCount), ret, fail);
    NCCLCHECKGOTO(ncclTopoRankToIndex(comm->topo, comm->rank, &gpu, false), ret, fail);
    NCCLCHECKGOTO(ncclTopoGetLocalNetCountByBw(comm->topo, gpu, &localNetCountByBw, &localNetBw), ret, fail);
    for (int n = 0; n < comm->topo->nodes[NET].count; n++) {
      ncclNetProperties_t props;
      NCCLCHECKGOTO(comm->ncclNet->getProperties(comm->topo->nodes[NET].nodes[n].net.dev, &props), ret, fail);
      allGather3Data[rank].maxDevsPerNic = std::max(allGather3Data[rank].maxDevsPerNic, props.vProps.ndevs);
    }
  }
  if (collNetSupport(comm)) {
    NCCLCHECKGOTO(collNetDevices(comm, &localCollNetCount), ret, fail);
  }
  INFO(NCCL_INIT, "Rank %d: %d Net devices", rank, localNetDeviceCount);
  INFO(NCCL_INIT, "Rank %d: %d CollNet devices", rank, localCollNetCount);

  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    allGather3Data[rank].graphInfo[a].pattern = graphs[a]->pattern;
    allGather3Data[rank].graphInfo[a].nChannels = graphs[a]->nChannels;
    allGather3Data[rank].graphInfo[a].sameChannels = graphs[a]->sameChannels;
    allGather3Data[rank].graphInfo[a].bwIntra = graphs[a]->bwIntra;
    allGather3Data[rank].graphInfo[a].bwInter = graphs[a]->bwInter;
    allGather3Data[rank].graphInfo[a].typeIntra = graphs[a]->typeIntra;
    allGather3Data[rank].graphInfo[a].typeInter = graphs[a]->typeInter;
    allGather3Data[rank].graphInfo[a].crossNic = graphs[a]->crossNic;
  }

  allGather3Data[rank].cpuArch = comm->cpuArch;
  allGather3Data[rank].cpuVendor = comm->cpuVendor;
  allGather3Data[rank].romeTopoModelIdx = comm->topo->romeTopoModelIdx;
  allGather3Data[rank].treeCompact = ncclParamTreeCompact() ? 1 : 0;
  {
    // The layout ncclCeInit would pick if this comm resolves to one node; the
    // comparison below runs only once comm->nNodes is known. With CE ReduceScatter
    // off the per-chunk knobs do not reach the layout.
    const bool ceRsEnabled = rcclParamCeReduceScatter() != 0;
    allGather3Data[rank].ceReducePerChunk =
        ncclCeReduceScatterPerChunkEnabled(ceRsEnabled, (int)rcclParamCeReducePerChunk()) ? 1 : 0;
    allGather3Data[rank].ceReduceNumStagingSlots = (int)ncclCeReduceScatterNumStagingSlots(
        ceRsEnabled, (int)rcclParamCeReducePerChunk(), rcclParamCeReducePerChunkSlots());
  }
  allGather3Data[rank].blocking = comm->config.blocking;
  // [RCCL] fp8 ReduceScatter widening limits. An opted-in rank allocates its scratch here, before the exchange, and
  // reports a failure in it: every rank then turns the path off together, where a failed allocation inside a call
  // would leave its peers waiting in the exchange. The rank keeps its own size, at least the agreed (smallest) one.
  {
    int64_t fp8MinRanks = 0;
    size_t fp8ScratchBytes = 0;
    (void)rcclAgreeFp8RsWiden(
      1, [](int) { return rcclParamFp8RsWidenMinRanks(); }, [](int) { return rcclParamFp8RsWidenScratchMb(); },
      &fp8MinRanks, &fp8ScratchBytes);
    allGather3Data[rank].fp8RsWidenScratchFailed = false;
    if (fp8MinRanks > 0 && nranks >= fp8MinRanks && rcclFp8RsWidenAllocScratch(comm, fp8ScratchBytes) != ncclSuccess) {
      WARN("fp8 ReduceScatter widening: cannot allocate its %zu MiB scratch on rank %d", fp8ScratchBytes >> 20, rank);
      allGather3Data[rank].fp8RsWidenScratchFailed = true;
      (void)cudaGetLastError(); // the failed allocation must not surface in a later, unrelated error check
    }
    allGather3Data[rank].fp8RsWidenMinRanks = rcclParamFp8RsWidenMinRanks();
    allGather3Data[rank].fp8RsWidenScratchMb = rcclParamFp8RsWidenScratchMb();
  }
  (void)getHostName(allGather3Data[rank].hostname, sizeof(allGather3Data[rank].hostname), '\0');
  allGather3Data[rank].p2pnChannelsPerPeer = comm->p2pnChannelsPerPeer;
  allGather3Data[rank].p2pMaxPeers = comm->p2pMaxPeers;
  allGather3Data[rank].minCTAs = comm->config.minCTAs;
  allGather3Data[rank].maxCTAs = comm->config.maxCTAs;
  allGather3Data[rank].symCtas = ncclParamSymCTAs();
  allGather3Data[rank].symHierCtas = ncclSymkHierCtas();
  allGather3Data[rank].symHierChunkBytes = int64_t(ncclSymkHierChunkBytes());
  allGather3Data[rank].symHierPipeline = ncclParamSymHierPipeline();

  allGather3Data[rank].localNetDeviceCount = localNetDeviceCount;
  allGather3Data[rank].localNetCountByBw = localNetCountByBw;
  allGather3Data[rank].localNetBw = localNetBw;
  allGather3Data[rank].localCollNetCount = localCollNetCount;
  NCCLCHECKGOTO(ncclTopoCheckNicFused(comm, &allGather3Data[rank].nicFused), ret, fail);
  NCCLCHECKGOTO(ncclTopoGetMinNetBw(comm->topo, comm->rank, &allGather3Data[rank].minNetBw), ret, fail);

  NCCLCHECKGOTO(ncclTopoPathAllNVLink(comm->topo, &comm->isAllNvlink), ret, fail);
  allGather3Data[rank].isAllNvlink = comm->isAllNvlink;

  comm->nChannels = std::min(treeGraph->nChannels, ringGraph->nChannels);

  // For a 1‑rank job there’s no topology constraint, so ncclTopoCompute drives the ring to its allowed maximum, which results 4 x MAXCHANNELS channels for single rank comms and causes issues.
  if (comm->nRanks == 1) {
    comm->nChannels = treeGraph->nChannels = ringGraph->nChannels = 8;
  }
  NCCLCHECKGOTO(ncclTopoPreset(comm, graphs, &allGather3Data[rank].topoRanks), ret, fail);

  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allGather3Data, sizeof(*allGather3Data)), ret, fail);

  if (uniformRanksPerHost(comm, nranks)) {
    NCCLCHECKGOTO(rcclCheckRomeTopoModelIdxConsensus(
                    nranks, [&](int r) { return allGather3Data[r].romeTopoModelIdx; },
                    [&](int r) { return allGather3Data[r].hostname; },
                    [&](int r) { return comm->peerInfo[r].hostHash; }),
                  ret, fail);
  }

  comm->allRanksBlocking = true;
  // NCCL_TREE_COMPACT changes the inter-node tree shape; ranks that disagree would build mismatched trees and hang
  for (int r = 0; r < nranks; r++) {
    comm->allRanksBlocking &= allGather3Data[r].blocking;
    if (allGather3Data[r].treeCompact != allGather3Data[rank].treeCompact) {
      WARN("NCCL_TREE_COMPACT mismatch: rank %d (%s) has %d, rank %d (%s) has %d; all ranks must set the same value",
           rank, allGather3Data[rank].hostname, allGather3Data[rank].treeCompact, r, allGather3Data[r].hostname,
           allGather3Data[r].treeCompact);
      ret = ncclInvalidUsage;
      goto fail;
    }
  }
  // [RCCL] Every rank must make the same fp8 ReduceScatter widen and chunking decisions. A rank that failed to
  // allocate its scratch turns the path off everywhere.
  {
    int fp8FailedRank = -1;
    for (int r = 0; r < nranks && fp8FailedRank < 0; r++) {
      if (allGather3Data[r].fp8RsWidenScratchFailed) fp8FailedRank = r;
    }
    const bool fp8Agree = rcclAgreeFp8RsWiden(
      nranks, [&](int r) { return allGather3Data[r].fp8RsWidenMinRanks; },
      [&](int r) { return allGather3Data[r].fp8RsWidenScratchMb; }, &comm->fp8RsWidenMinRanks,
      &comm->fp8RsWidenScratchMax);
    if (!fp8Agree) {
      WARN("RCCL_FP8_RS_WIDEN_MIN_RANKS / RCCL_FP8_RS_WIDEN_SCRATCH_MB differ between ranks; every rank uses min "
           "ranks %" PRId64 " and scratch %zu MiB. Set them the same on every rank.",
           comm->fp8RsWidenMinRanks, comm->fp8RsWidenScratchMax >> 20);
    }
    if (fp8FailedRank >= 0 && comm->fp8RsWidenMinRanks > 0) {
      WARN("fp8 ReduceScatter widening: off, rank %d could not allocate its scratch", fp8FailedRank);
      comm->fp8RsWidenMinRanks = 0;
    }
  }
  // The scratch allocated before the exchange is only needed where the path is on.
  if (comm->fp8RsWidenMinRanks == 0 || nranks < comm->fp8RsWidenMinRanks) {
    NCCLCHECKGOTO(rcclFp8RsWidenReleaseScratch(comm), ret, fail);
  }
  // Off by default, so only an opted-in comm logs.
  if (comm->fp8RsWidenMinRanks > 0) {
    INFO(NCCL_INIT, "fp8 ReduceScatter widening: from %" PRId64 " ranks (this comm has %d, so %s), scratch %zu MiB",
         comm->fp8RsWidenMinRanks, nranks, nranks >= comm->fp8RsWidenMinRanks ? "on for eligible calls" : "off",
         comm->fp8RsWidenScratchMax >> 20);
  }

  // The hierarchical kernels pair blocks across ranks by index and chunk, so ranks that size their grid,
  // chunks or pipeline differently hang
  if (ncclSymkHierAvailable(comm)) {
    for (int r = 0; r < nranks; r++) {
      const auto& mine = allGather3Data[rank];
      const auto& peer = allGather3Data[r];
      if (peer.minCTAs != mine.minCTAs || peer.maxCTAs != mine.maxCTAs || peer.symCtas != mine.symCtas ||
          peer.symHierCtas != mine.symHierCtas || peer.symHierChunkBytes != mine.symHierChunkBytes ||
          peer.symHierPipeline != mine.symHierPipeline) {
        WARN("CTA bounds or NCCL_SYM_CTAS/NCCL_SYM_HIER_CTAS/NCCL_SYM_HIER_CHUNK_BYTES/NCCL_SYM_HIER_PIPELINE "
             "mismatch: rank %d (%s) has minCTAs %d maxCTAs %d sym CTAs %lld hier CTAs %d hier chunk %lld "
             "hier pipeline %lld, rank %d (%s) has %d %d %lld %d %lld %lld; all ranks must match",
             rank, mine.hostname, mine.minCTAs, mine.maxCTAs, (long long)mine.symCtas, mine.symHierCtas,
             (long long)mine.symHierChunkBytes, (long long)mine.symHierPipeline, r, peer.hostname, peer.minCTAs,
             peer.maxCTAs, (long long)peer.symCtas, peer.symHierCtas, (long long)peer.symHierChunkBytes,
             (long long)peer.symHierPipeline);
        ret = ncclInvalidUsage;
        goto fail;
      }
    }
  }

  // Determine nNodes, firstRanks, ...
  NCCLCHECKGOTO(ncclCalloc(&nodesFirstRank, nranks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&nodesTreePatterns, nranks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&comm->rankToNode, comm->nRanks), ret, fail);
  comm->minNetCount = INT_MAX;
  comm->minLocalNetBw = allGather3Data[rank].localNetBw;

  for (int r = 0; r < nranks; r++) {
    int node;
    int firstRank = allGather3Data[r].topoRanks.ringRecv[0];
    for (node = 0; node < comm->nNodes && nodesFirstRank[node] != firstRank; node++);
    if (node == comm->nNodes) {
      comm->nNodes++;
      nodesFirstRank[node] = firstRank;
      // Record tree pattern of each node as they can be different depending on sm arch
      nodesTreePatterns[node] = allGather3Data[r].graphInfo[NCCL_ALGO_TREE].pattern;
    }
    comm->rankToNode[r] = node;

    if (comm->cpuArch != allGather3Data[r].cpuArch && comm->cpuArch != NCCL_TOPO_CPU_ARCH_MIXED) {
      comm->cpuArch = NCCL_TOPO_CPU_ARCH_MIXED;
    }
    if (comm->cpuVendor != allGather3Data[r].cpuVendor && comm->cpuVendor != NCCL_TOPO_CPU_VENDOR_MIXED) {
      comm->cpuVendor = NCCL_TOPO_CPU_VENDOR_MIXED;
    }
    minLocalNetCount = std::min(minLocalNetCount, allGather3Data[r].localNetDeviceCount);
    maxLocalNetCount = std::max(maxLocalNetCount, allGather3Data[r].localNetDeviceCount);
    minLocalCollNetCount = std::min(minLocalCollNetCount, allGather3Data[r].localCollNetCount);
    maxLocalCollNetCount = std::max(maxLocalCollNetCount, allGather3Data[r].localCollNetCount);
    if (allGather3Data[r].nicFused) {
      globalNicFused = true;
    }
    if (!allGather3Data[r].isAllNvlink) {
      comm->isAllNvlink = 0;
    }
    comm->minNetCount = std::min(comm->minNetCount, allGather3Data[r].localNetCountByBw);
    comm->minLocalNetBw = std::min(comm->minLocalNetBw, allGather3Data[r].localNetBw);
  }

  // RCCL_CE_REDUCE_PER_CHUNK / RCCL_CE_REDUCE_PER_CHUNK_SLOTS size each rank's CE
  // staging and signal windows whenever ncclCeInit sees comm->nNodes == 1, which
  // MNNVL also reports for multi-host gfx1250. Ranks that disagree write past
  // peers' windows. Gate on the same comm->nNodes so the check and the sizing agree.
  if (comm->nNodes == 1) {
    for (int r = 0; r < nranks; r++) {
      if (allGather3Data[r].ceReducePerChunk != allGather3Data[rank].ceReducePerChunk ||
          allGather3Data[r].ceReduceNumStagingSlots != allGather3Data[rank].ceReduceNumStagingSlots) {
        WARN("RCCL_CE_REDUCE_PER_CHUNK/SLOTS mismatch: rank %d (%s) has perChunk=%d slots=%d, "
             "rank %d (%s) has perChunk=%d slots=%d; all ranks must set the same values",
             rank, allGather3Data[rank].hostname, allGather3Data[rank].ceReducePerChunk,
             allGather3Data[rank].ceReduceNumStagingSlots, r, allGather3Data[r].hostname,
             allGather3Data[r].ceReducePerChunk, allGather3Data[r].ceReduceNumStagingSlots);
        ret = ncclInvalidUsage;
        goto fail;
      }
    }
  }

  if (rank == 0) {
    INFO(NCCL_INIT, "Local Net device counts across ranks: min %d max %d", minLocalNetCount, maxLocalNetCount);
    INFO(NCCL_INIT, "Local CollNet device counts across ranks: min %d max %d", minLocalCollNetCount,
         maxLocalCollNetCount);

    // Check Net device count mismatch
    if (minLocalNetCount != maxLocalNetCount) {
      // Log mismatched ranks first
      for (int r = 0; r < nranks; r++) {
        if (allGather3Data[r].localNetDeviceCount < maxLocalNetCount) {
          INFO(NCCL_INIT, "Rank %d has %d local Net devices (max %d).", r, allGather3Data[r].localNetDeviceCount,
               maxLocalNetCount);
        }
      }
      // Then warn or error based on env var
      if (ncclParamIgnoreNetMismatch()) {
        INFO(NCCL_INIT,
             "Detected mixed local Net device counts across ranks (min %d, max %d). Ignoring due to "
             "NCCL_IGNORE_NET_MISMATCH.",
             minLocalNetCount, maxLocalNetCount);
      } else {
        WARN("Detected mixed local Net device counts across ranks (min %d, max %d). Set NCCL_IGNORE_NET_MISMATCH=1 to "
             "continue.",
             minLocalNetCount, maxLocalNetCount);
        ret = ncclSystemError;
      }
    }

    // Check CollNet device count mismatch
    if (minLocalCollNetCount != maxLocalCollNetCount) {
      // Log mismatched ranks first
      for (int r = 0; r < nranks; r++) {
        if (allGather3Data[r].localCollNetCount < maxLocalCollNetCount) {
          INFO(NCCL_INIT, "Rank %d has %d local CollNet devices (max %d).", r, allGather3Data[r].localCollNetCount,
               maxLocalCollNetCount);
        }
      }
      // Then warn or error based on env var
      if (ncclParamIgnoreCollNetMismatch()) {
        INFO(NCCL_INIT,
             "Detected mixed local CollNet device counts across ranks (min %d, max %d). Ignoring due to "
             "NCCL_IGNORE_COLLNET_MISMATCH.",
             minLocalCollNetCount, maxLocalCollNetCount);
      } else {
        WARN("Detected mixed local CollNet device counts across ranks (min %d, max %d). Set "
             "NCCL_IGNORE_COLLNET_MISMATCH=1 to continue.",
             minLocalCollNetCount, maxLocalCollNetCount);
        ret = ncclSystemError;
      }
    }

    // Abort on Net/CollNet mismatches
    if (ret != ncclSuccess) goto fail;
  }

  // Alert the user to the presence of mixed CPUs. In the past this has caused
  // locks in some collective routines. This may help debug issues in the future.
  if (rank == 0) {
    if (comm->cpuArch == NCCL_TOPO_CPU_ARCH_MIXED) {
      INFO(NCCL_GRAPH, "CPUs with mixed architecture were detected.");
    }
    if (comm->cpuVendor == NCCL_TOPO_CPU_VENDOR_MIXED) {
      INFO(NCCL_GRAPH, "CPUs with mixed vendors were detected.");
    }
  }

  // Now that we know nNodes, alloc nodeRanks and compute localRanks for each node
  NCCLCHECKGOTO(ncclCalloc(&comm->nodeRanks, comm->nNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&comm->rankToLocalRank, comm->nRanks), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) {
    int node = comm->rankToNode[r];
    comm->rankToLocalRank[r] = comm->nodeRanks[node].localRanks;
    comm->nodeRanks[node].localRanks++;
  }
  comm->minLocalRanks = INT_MAX;
  // Allocate ranks arrays for each node
  for (int n = 0; n < comm->nNodes; n++) {
    NCCLCHECKGOTO(ncclCalloc(&comm->nodeRanks[n].localRankToRank, comm->nodeRanks[n].localRanks), ret, fail);
    comm->maxLocalRanks = std::max(comm->maxLocalRanks, comm->nodeRanks[n].localRanks);
    comm->minLocalRanks = std::min(comm->minLocalRanks, comm->nodeRanks[n].localRanks);
    comm->nodeRanks[n].localRanks = 0;
  }
  // And fill the ranks arrays
  for (int r = 0; r < comm->nRanks; r++) {
    int node = comm->rankToNode[r];
    comm->nodeRanks[node].localRankToRank[comm->nodeRanks[node].localRanks++] = r;
  }
  comm->node = comm->rankToNode[rank];
  comm->localRankToRank = comm->nodeRanks[comm->node].localRankToRank;
  comm->localRank = comm->rankToLocalRank[rank];
  comm->localRanks = comm->nodeRanks[comm->node].localRanks;
  // [RCCL] Which path the fp8 ReduceScatter summed in float takes; it needs the node layout above.
  comm->fp8RsWidenTwoLevel = rcclFp8RsWidenTwoLevelAllowed(
    comm->nRanks, comm->minLocalRanks, comm->maxLocalRanks, [&](int r) { return comm->peerInfo[r].hostHash; },
    [&](int r) { return comm->peerInfo[r].pidHash; });

  NCCLCHECKGOTO(initNvlDomainInfo(comm), ret, fail);

  TRACE(NCCL_INIT, "hostHash[%d] %lx localRank %d localRanks %d localRank0 %d", rank, comm->peerInfo[rank].hostHash,
        comm->localRank, comm->localRanks, comm->localRankToRank[0]);
  if (comm->localRank == -1 || comm->localRankToRank[0] == -1 || comm->localRanks == 0) {
    WARN("Failed to determine local ranks rank %d hostHash %lx pidHash %lx localRank %d localRanks %d localRank0 %d",
         rank, comm->peerInfo[rank].hostHash, comm->peerInfo[rank].pidHash, comm->localRank, comm->localRanks,
         comm->localRankToRank[0]);
    ret = ncclInternalError;
    goto fail;
  }

  INFO(NCCL_INIT, "comm %p rank %d nRanks %d nNodes %d localRanks %d localRank %d MNNVL %d", comm, rank, comm->nRanks,
       comm->nNodes, comm->localRanks, comm->localRank, comm->MNNVL);

  // Enable cross-clique P2P when MNNVL is active, parameter allows it, and there
  // are actually multiple cliques in the NVL domain (nvlDomainSize > clique size).
  comm->p2pCrossClique = comm->MNNVL && ncclParamMNNVLCrossClique() && comm->nvlDomainSize > comm->clique.size;
  if (comm->p2pCrossClique) {
    INFO(NCCL_INIT, "Cross-clique P2P enabled: nvlDomainSize=%d cliqueSize=%d", comm->nvlDomainSize, comm->clique.size);
  }

  nChannelsOrig = comm->nChannels;
  comm->minNetBw = allGather3Data[rank].minNetBw;
  comm->maxDevsPerNic = allGather3Data[rank].maxDevsPerNic;
  NCCLCHECKGOTO(ncclCalloc(&allTopoRanks, comm->nRanks), ret, fail);
  int nc;
  nc = allGather3Data[0].nc;
  for (int i = 0; i < nranks; i++) {
    allTopoRanks[i] = &allGather3Data[i].topoRanks;
    nc = std::min(allGather3Data[i].nc, nc);
    // Make sure we align all ranks so that the tuning is consistent across ranks
    comm->topo->pivotA2AEnabled = comm->topo->pivotA2AEnabled && allGather3Data[i].pivotA2AEnabled;
    comm->topo->ll128Enabled = comm->topo->ll128Enabled && allGather3Data[i].ll128Enabled;
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
      graphs[a]->nChannels = std::min(allGather3Data[i].graphInfo[a].nChannels, graphs[a]->nChannels);
      graphs[a]->sameChannels = std::min(allGather3Data[i].graphInfo[a].sameChannels, graphs[a]->sameChannels);
      graphs[a]->bwIntra = std::min(allGather3Data[i].graphInfo[a].bwIntra, graphs[a]->bwIntra);
      graphs[a]->bwInter = std::min(allGather3Data[i].graphInfo[a].bwInter, graphs[a]->bwInter);
      graphs[a]->typeIntra = std::max(allGather3Data[i].graphInfo[a].typeIntra, graphs[a]->typeIntra);
      graphs[a]->typeInter = std::max(allGather3Data[i].graphInfo[a].typeInter, graphs[a]->typeInter);
      graphs[a]->crossNic = std::max(allGather3Data[i].graphInfo[a].crossNic, graphs[a]->crossNic);
    }
    comm->maxTreePattern = std::max(comm->maxTreePattern, allGather3Data[i].graphInfo[NCCL_ALGO_TREE].pattern);
    comm->p2pnChannelsPerPeer = std::min(comm->p2pnChannelsPerPeer, allGather3Data[i].p2pnChannelsPerPeer);
    comm->p2pMaxPeers = std::max(comm->p2pMaxPeers, allGather3Data[i].p2pMaxPeers);
    comm->minNetBw = std::min(comm->minNetBw, allGather3Data[i].minNetBw);
    comm->maxDevsPerNic = std::max(comm->maxDevsPerNic, allGather3Data[i].maxDevsPerNic);
  }
  if (graphs[NCCL_ALGO_COLLNET_CHAIN]->nChannels == 0) comm->config.collnetEnable = 0;
  if (graphs[NCCL_ALGO_NVLS]->nChannels == 0) comm->nvlsSupport = comm->nvlsChannels = 0;

  if (ncclNvlsTransportEnabled(comm)) {
    NCCLCHECKGOTO(ncclNvlsTuning(comm), ret, fail);
  }

  comm->nChannels = treeGraph->nChannels = ringGraph->nChannels =
    (comm->topo->nodes[GPU].count != comm->topo->nRanks && comm->topo->nodes[NET].count) ?
      std::min(treeGraph->nChannels, ringGraph->nChannels) :
      ringGraph->nChannels;
  if (comm->nChannels < nChannelsOrig) {
    // We started duplicating channels during Preset(), so we need to move the
    // duplicated channels since we have removed some.
    for (int i = 0; i < comm->nChannels; i++) {
      memcpy(comm->channels + comm->nChannels + i, comm->channels + nChannelsOrig + i, sizeof(struct ncclChannel));
    }
  }

  // Determine CollNet support after all-gather now that we know nNodes and each node localRanks
  if (comm->config.collnetEnable == 1) {
    int collNetNodeThreshold = ncclParamCollNetNodeThreshold();
    if (comm->nNodes < collNetNodeThreshold) {
      INFO(NCCL_INIT, "Communicator has %d nodes which is less than CollNet node threshold %d, disabling CollNet",
           comm->nNodes, collNetNodeThreshold);
      comm->config.collnetEnable = 0;
    }
  }
  comm->isOneRPN = (comm->maxLocalRanks == 1);

  NCCLCHECKGOTO(ncclCalloc(&rings, nranks * MAXCHANNELS), ret, fail);

  NCCLCHECKGOTO(ncclTopoPostset(comm, nodesFirstRank, nodesTreePatterns, allTopoRanks, rings, graphs, parent, nc), ret,
                fail);
  if (comm->topo->treeDefined) NCCLCHECKGOTO(ncclTreeBasePostset(comm, treeGraph), ret, fail);

  if (ncclNvlsTransportEnabled(comm)) {
    NCCLCHECKGOTO(ncclTransportInitRankMap(comm, comm->channels[0].nvls.nHeads, comm->nvlsHeads), ret, fail);
  }

  // AllGather3 - end
  timers[TIMER_INIT_ALLGATHER] += clockNano() - timers[TIMER_INIT_CONNECT];

  TRACE(NCCL_INIT, "rank %d nranks %d - BUILT %d TREES/RINGS", rank, nranks, comm->nChannels);

  char line[4096];
  line[0] = '\0';
  for (int c = 0; c < comm->nChannels; c++) {
    struct ncclTree* tree = &comm->channels[c].tree;
    snprintf(line + strlen(line), 2047 - strlen(line), " [%d] %d/%d/%d->%d->%d", c, tree->down[0], tree->down[1],
             tree->down[2], rank, tree->up);
    INFO(NCCL_GRAPH, "Ring %d : %d -> %d -> %d comm %p nRanks %02d busId %lx", c, comm->channels[c].ring.prev,
         comm->rank, comm->channels[c].ring.next, comm, comm->nRanks, comm->busId);
  }
  line[4095] = '\0';
  INFO(NCCL_INIT, "Trees%s comm %p nRanks %02d busId %lx", line, comm, comm->nRanks, comm->busId);

  NCCLCHECKGOTO(ncclComputeBuffSizes(comm), ret, fail);

  // Compute nChannels per peer for p2p
  NCCLCHECKGOTO(ncclTopoComputeP2pChannels(comm), ret, fail);
  // RCCL: Determine and set P2P channel shift size for comm
  NCCLCHECKGOTO(rcclCommSetP2pShiftSize(comm), ret, fail);
  /* until now, all info of comm should be known. We can initialize shared resources and
   * map localRanks to top parent local ranks. NOTE: this shareRes init must be put before
   * all proxy operations. */
  if (comm->sharedRes->owner == comm) {
    comm->sharedRes->tpNLocalRanks = comm->localRanks;
    comm->sharedRes->magic = comm->magic;
    comm->sharedRes->tpNChannels = comm->nChannels;
    comm->sharedRes->tpP2pNChannels = comm->p2pnChannels;
    memcpy(comm->sharedRes->tpRankToLocalRank, comm->rankToLocalRank, sizeof(int) * comm->nRanks);
  }
  NCCLCHECKGOTO(ncclCalloc(&topParentLocalRanks, comm->localRanks), ret, fail);
  for (int i = 0; i < comm->localRanks; ++i) {
    int tpRank = comm->topParentRanks[comm->localRankToRank[i]];
    topParentLocalRanks[i] = comm->sharedRes->tpRankToLocalRank[tpRank];
  }
  comm->topParentLocalRanks = topParentLocalRanks;

  // Profiler plugin context has to be initialized before proxy thread
  NCCLCHECKGOTO(ncclProfilerPluginInit(comm), ret, fail);

  NCCLCHECKGOTO(ncclTransportCheckP2pType(comm, &comm->isAllDirectP2p, &comm->directMode, &comm->isAllCudaP2p), ret,
                fail);
  // Launch proxy service thread, after this, the proxy calls can be used.
  if (parent && parent->shareResources) {
    comm->proxyState = parent->sharedRes->proxyState;
    ncclAtomicRefCountIncrement(&parent->sharedRes->proxyState->refCount);
  } else {
    NCCLCHECKGOTO(ncclProxyCreate(comm), ret, fail);
  }
  NCCLCHECKGOTO(ncclCalloc(&comm->gproxyConn, comm->nRanks), ret, fail);

  NCCLCHECKGOTO(startInitRasDiagnostics(comm), ret, fail);
  if (ncclParamDiagnostics()) NCCLCHECKGOTO(ncclRunDiagnostics(comm), ret, fail);

  timers[TIMER_INIT_CONNECT] = clockNano();
  // Build p2p schedule
  comm->p2pSchedule = ncclMemoryStackAlloc<ncclComm::P2pSchedulePair>(&comm->memPermanent, comm->nRanks);
  comm->planner.peers = ncclMemoryStackAlloc<ncclKernelPlanner::Peer>(&comm->memPermanent, comm->nRanks);
  NCCLCHECKGOTO(ncclP2pSchedule(comm), ret, fail);
  // for bcast: init the ringTasks and min/max bcast peer
  comm->ringTasks = ncclMemoryStackAlloc<void*>(&comm->memPermanent, comm->nRanks);
  comm->planner.bcast_info.minBcastPeer = INT_MAX;
  comm->planner.bcast_info.maxBcastPeer = INT_MIN;

  if (comm->config.numRmaCtx > 0) {
    comm->planner.rmaTaskQueues = ncclMemoryStackAlloc<ncclIntruQueue<ncclTaskRma, &ncclTaskRma::next>>(
      &comm->memPermanent, comm->config.numRmaCtx);
    for (int i = 0; i < comm->config.numRmaCtx; i++) {
      ncclIntruQueueConstruct(&comm->planner.rmaTaskQueues[i]);
    }
  } else {
    comm->planner.rmaTaskQueues = NULL;
  }

  comm->runtimeConn = comm->cuMemSupport && ncclParamRuntimeConnect();
  if (comm->runtimeConn) {
    for (int c = 0; c < comm->nChannels; c++) {
      NCCLCHECKGOTO(setupChannel(comm, c, rank, nranks, rings + c * nranks), ret, fail);
    }
    // Attempt to setup NVLS
    NCCLCHECKGOTO(ncclNvlsSetup(comm, parent), ret, fail);
    // Check if we can setup CollNet
    if (comm->config.collnetEnable) ncclCollNetSetup(comm, parent, graphs);
  } else {
    for (int c = 0; c < comm->nChannels; c++) {
      NCCLCHECKGOTO(setupChannel(comm, c, rank, nranks, rings + c * nranks), ret, fail);
    }
    NCCLCHECKGOTO(ncclTransportRingConnect(comm), ret, fail);

    // Connect NET for intranode use
    if (comm->graphs[NCCL_ALGO_RING].nIntraChannels && rcclParamP2pNetDisable() == 0) {
      comm->useIntraNet = 1;
      for (int c = 0; c < comm->nChannels; c++) {
        struct ncclChannel* channel = comm->channels + c;
        if (comm->nRanks == 1) continue;
        NCCLCHECKGOTO(ncclTransportP2pConnect(comm, c, 1, &channel->ring.prev, 1, &channel->ring.next,
                                              NCCL_CONN_IDX_P2P_NET),
                      ret, fail);
      }
      NCCLCHECKGOTO(ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_RING], NCCL_CONN_IDX_P2P_NET), ret, fail);
    }

    // Connect Trees
    NCCLCHECKGOTO(ncclTransportTreeConnect(comm), ret, fail);

    // Attempt to setup NVLS
    NCCLCHECKGOTO(ncclNvlsSetup(comm, parent), ret, fail);
    NCCLCHECKGOTO(ncclNvlsBufferSetup(comm), ret, fail);

    // Ensure that PAT connections are setup up after NVLS (required for multi-RPN PAT)
    // Connect PAT only for communicators with 1 GPU per node and PAT enabled.
    // NOTE: upstream 2.31 dropped the maxLocalRanks == 1 restriction (its PAT is now node-based).
    // RCCL keeps the restriction; when PAT is selected for maxLocalRanks > 1 the lazy-init path
    // (ncclCollPreconnect) still connects it on demand.
    if (comm->maxLocalRanks == 1 && (ncclParamPatEnable() || comm->forcePatEnable)) {
      if (ncclParamPatLazyInit()) {
        // Leave initAlgoChannels[PAT] unset so ncclPrepareTasks() triggers the on-demand connect (see enqueue.cc / group.cc ncclCollPreconnect).
        INFO(NCCL_INIT, "PAT lazy init enabled: deferring PAT QP creation until first PAT collective");
      } else {
        NCCLCHECKGOTO(ncclTransportPatConnect(comm), ret, fail);
        comm->initAlgoChannels[NCCL_ALGO_PAT] = true;
      }
    }

    // And NVLS trees if needed
    NCCLCHECKGOTO(ncclNvlsTreeConnect(comm), ret, fail);

    // Check if we can setup CollNet
    if (comm->config.collnetEnable) {
      ncclCollNetSetup(comm, parent, graphs);
      NCCLCHECKGOTO(ncclCollNetChainBufferSetup(comm), ret, fail);
      if (comm->maxLocalRanks <= NCCL_MAX_DIRECT_ARITY + 1) {
        NCCLCHECKGOTO(ncclCollNetDirectBufferSetup(comm), ret, fail);
      }
    }

    // Connect to local net proxy
    NCCLCHECKGOTO(ncclProxyConnect(comm, TRANSPORT_NET, 1, comm->rank, &proxyConn), ret, fail);
    NCCLCHECKGOTO(ncclProxyCallBlocking(comm, &proxyConn, ncclProxyMsgSharedInit, &comm->p2pnChannels, sizeof(int),
                                        NULL, 0),
                  ret, fail);

    // Then to remote ones when using PXN
    if (ncclPxnDisable(comm) == 0) {
      int nranks;
      NCCLCHECKGOTO(ncclTopoGetPxnRanks(comm, &pxnPeers, &nranks), ret, fail);
      for (int r = 0; r < nranks; r++) {
        NCCLCHECKGOTO(ncclProxyConnect(comm, TRANSPORT_NET, 1, pxnPeers[r], &proxyConn), ret, fail);
        NCCLCHECKGOTO(ncclProxyCallBlocking(comm, &proxyConn, ncclProxyMsgSharedInit, &comm->p2pnChannels, sizeof(int),
                                            NULL, 0),
                      ret, fail);
      }
    }

    if (ncclParamNvbPreconnect()) {
      // Connect p2p when using NVB path
      int nvbNpeers;
      NCCLCHECKGOTO(ncclTopoGetNvbGpus(comm->topo, comm->rank, &nvbNpeers, &nvbPeers), ret, fail);
      for (int r = 0; r < nvbNpeers; r++) {
        int peer = nvbPeers[r];
        int sendRound = 0, recvRound = 0;
        while (comm->p2pSchedule[sendRound].sendRank != peer) sendRound++;
        while (comm->p2pSchedule[recvRound].recvRank != peer) recvRound++;
        int p2pBatchEnable = rcclEffectiveP2pBatchEnable(comm);
        uint8_t sendBase = ncclP2pChannelBaseForRound(comm, sendRound, p2pBatchEnable);
        uint8_t recvBase = ncclP2pChannelBaseForRound(comm, recvRound, p2pBatchEnable);
        for (int c = 0; c < comm->p2pnChannelsPerPeer; c++) {
          int channelId;
          channelId = ncclP2pChannelForPart(comm->p2pnChannels, sendBase, c, comm->p2pnChannelsPerPeer, comm->nNodes,
                                            comm->p2pChannelShiftSize);
          if (comm->channels[channelId].peers[peer]->send[1].connected == 0) {
            comm->connectSend[peer].masks[channelId / 64] |= (1UL << (channelId % 64));
          }
          channelId = ncclP2pChannelForPart(comm->p2pnChannels, recvBase, c, comm->p2pnChannelsPerPeer, comm->nNodes,
                                            comm->p2pChannelShiftSize);
          if (comm->channels[channelId].peers[peer]->recv[1].connected == 0) {
            comm->connectRecv[peer].masks[channelId / 64] |= (1UL << (channelId % 64));
          }
        }
      }

      NCCLCHECKGOTO(ncclTransportP2pSetup(comm, NULL, 1), ret, fail);
    }
  }
  comm->graphs[NCCL_ALGO_PAT] = *graphs[NCCL_ALGO_PAT];
  comm->graphs[NCCL_ALGO_NVLS_TREE] = *graphs[NCCL_ALGO_NVLS_TREE];

  TRACE(NCCL_INIT, "rank %d nranks %d - CONNECTED %d RINGS AND TREES", rank, nranks, comm->nChannels);

  // Initialize tuning subsystem
  NCCLCHECKGOTO(ncclTopoInitTunerConstants(comm), ret, fail);
  NCCLCHECKGOTO(ncclTuningInit(comm), ret, fail);
  // RCCL's collective scheduler (topoGetAlgoInfo) reads the per-comm tuning model
  // in comm->{latencies,bandwidths,maxThreads,threadThresholds}, which the upstream
  // 2.31 tuning context does not populate.
  NCCLCHECKGOTO(ncclTopoTuneModel(comm, comm->minCompCap, comm->maxCompCap, graphs), ret, fail);

  INFO(NCCL_INIT,
       "comm:%p, nRanks:%d, nNodes:%d, coll channels:%d collnet channels:%d, nvls channels:%d, p2p channels:%d, p2p "
       "channels per peer:%d, shiftSize:%d",
       comm, comm->nRanks, comm->nNodes, comm->nChannels, comm->nChannels, comm->nvlsChannels, comm->p2pnChannels,
       comm->p2pnChannelsPerPeer, comm->p2pChannelShiftSize);

  if (comm->intraRank == 0) {
    // Load ncclParamLaunchMode
    const char* str = ncclGetEnv("NCCL_LAUNCH_MODE");
    enum ncclLaunchMode mode, modeOld;
    if (str && strcasecmp(str, "GROUP") == 0) {
      mode = ncclLaunchModeGroup;
    } else {
      mode = ncclLaunchModeParallel;
    }
    // In theory we could be racing with other communicators not associated with
    // this one if the user is connecting to multiple ncclUniqueId's concurrently.
    modeOld = COMPILER_ATOMIC_EXCHANGE(&ncclParamLaunchMode, mode, std::memory_order_relaxed);
    if (modeOld == ncclLaunchModeInvalid && str && str[0] != '\0') {
      INFO(NCCL_ENV, "NCCL_LAUNCH_MODE set by environment to %s",
           mode == ncclLaunchModeParallel ? "PARALLEL" : "GROUP");
    }
  }

  NCCLCHECKGOTO(ncclTopoPathAllDirectNVLink(comm->topo, &comm->isAllDirectNvlink), ret, fail);
  // [RCCL] Before GIN/RMA pick full-mesh, check that cross-rail RDMA works (AICOMRCCL-4084).
  // Plain assignment: this function's gotos may not jump over an initialized declaration.
  crossNicDemoted = false;
  NCCLCHECKGOTO(rcclCrossNicDecide(comm,
                                   ginGateAllows(globalGinTypeBitMask, comm) ||
                                     (globalRmaPluginSupport && comm->cuMemGdrSupport),
                                   &globalCrossNicSupport, &crossNicDemoted),
                ret, fail);

  comm->globalGinSupport = NCCL_GIN_CONNECTION_NONE;
  if (ginGateAllows(globalGinTypeBitMask, comm)) {
    NCCLCHECKGOTO(ncclGinSetDefaultBackend(comm, globalGinTypeBitMask), ret, fail);
    comm->globalGinSupport = ginConnectionType(comm, globalCrossNicSupport);
  }

  // Resolve host-RMA network strides for rail and non-rail cases.
  NCCLCHECKGOTO(rcclResolveRmaStrides(comm, globalRmaPluginSupport, globalCrossNicSupport, crossNicDemoted),
                ret, fail);

  isOneLsaTeams = ncclDevrIsOneLsaTeam(comm);
  comm->spansTrays = commSpansTrays(comm, isOneLsaTeams); // [RCCL]
  comm->symmetricSupport = comm->isAllCudaP2p && ncclParamWinEnable() && ncclCuMemEnable() &&
                           (comm->globalGinSupport != NCCL_GIN_CONNECTION_NONE || isOneLsaTeams);
  // hostRmaSupport must not require symmetricSupport: multi-node GIN proxy RMA
  // (globalRmaProxySupport) has no all-P2P symmetric window, and enqueue.cc has a
  // dedicated non-symmetric hostRma path for it. The numRmaCtx gate is upstream 2.31's.
  comm->hostRmaSupport = comm->config.numRmaCtx > 0 && (isOneLsaTeams || comm->globalRmaProxySupport);
  INFO(NCCL_INIT | NCCL_NET,
       "GIN/RMA support: ginConnection %d hostRma %d symmetric %d (ginTypeMask 0x%lx mloPart %d nNodes %d "
       "nicFused %d crossNic %d railable %d rmaPlugin %d cuMemGdr %d cuMemEnable %d oneLsaTeam %d numRmaCtx %d)",
       comm->globalGinSupport, comm->hostRmaSupport, comm->symmetricSupport, (unsigned long)globalGinTypeBitMask,
       comm->hasMloPart, comm->nNodes, globalNicFused, globalCrossNicSupport, comm->contiguousRanksPerHost != INT_MAX,
       globalRmaPluginSupport, comm->cuMemGdrSupport, ncclCuMemEnable(), isOneLsaTeams, comm->config.numRmaCtx);
  if (comm->hasMloPart && comm->nNodes > 1 && ncclParamGinMloPart() < 0) {
    INFO(NCCL_INIT,
         "NCCL_GIN_MLOPART admits a partitioned communicator on a single node only; set it to 1 to admit this "
         "%d-node one, which no partitioned run has covered yet",
         comm->nNodes);
  }

  comm->ceColl.baseUCSymReadyPtr = NULL;
  comm->ceColl.baseUCSymComplPtr = NULL;
  comm->ceColl.initialized = false;

  // Call devCommSetup before the last barrier, making sure we don't have a thread running in front and starting to
  // launch NCCL kernels before all cuda mem allocation is complete. That could cause a deadlock.
  NCCLCHECKGOTO(devCommSetup(comm), ret, fail);

  // Pre-init the symmetric-kernel runtime now. It allocates device memory
  // (window table / shadow pools) on first use, which HIP forbids during graph
  // capture. Deferring this to the first collective is not safe: some graph
  // users' very first call on a comm is itself captured, with no preceding
  // eager call at all (e.g. rccl-tests' per-size warm-up-for-all-sizes loop
  // begins capture before issuing a single collective), so there is no
  // reliably-eager "first use" moment to hook a lazy trigger into. Doing it
  // here makes the narrower per-collective lazy triggers no-ops.
  //
  // Note: the CE (copy-engine) runtime is intentionally NOT pre-inited here.
  // CE collectives are not graph-capture-safe (hipMemcpyBatchAsync and the
  // cross-rank memop barrier deadlock on graph replay), so CE is instead
  // skipped entirely while a stream is capturing (see taskAppend() in
  // enqueue.cc and ncclAllReduce_impl() in collectives.cc).
  if (comm->symmetricSupport) {
    NCCLCHECKGOTO(ncclSymkInitOnce(comm), ret, fail);
  }

  // After devCommSetup so the host-pinned workStarted/workCompleted buffers exist.
  NCCLCHECKGOTO(ncclProfilerThreadCreate(comm, parent), ret, fail);

  // Eagerly initialize RMA signal setup at comm-init when opted in via NCCL_RMA_EAGER_INIT / config.rmaEagerInit.
  if (comm->config.rmaEagerInit) {
    if (comm->hostRmaSupport) {
      NCCLCHECKGOTO(ncclRmaCeInit(comm), ret, fail);
    }
    if (ncclRmaProxyEnabled(comm)) {
      NCCLCHECKGOTO(ncclRmaProxyConnectOnce(comm), ret, fail);
    }
  }

  timers[TIMER_INIT_CONNECT] = clockNano() - timers[TIMER_INIT_CONNECT];

  /* Local intra-node barrier */
  NCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks,
                                          comm->localRankToRank[0]),
                ret, fail);

  // We should have allocated all buffers, collective fifos, ... we can
  // restore the affinity.
  TRACE(NCCL_INIT, "rank %d nranks %d - DONE", rank, nranks);

exit:
  if (ncclOsCpuCount(comm->cpuAffinity))
    ncclOsSetAffinity(comm->cpuAffinity); // RCCL 2.29.7 behavior: leave calling thread pinned to GPU-local NUMA
  /* If split resource is shared, we are not able to unlink the proxy ops pool here since the child comm can
   * attach the proxy ops pool of parent at any time; otherwise, unlink it here to make sure the pool will be
   * properly cleaned up. */
  if (comm->sharedRes->owner == comm && !comm->shareResources && ret == ncclSuccess && !ncclCuMemEnable()) {
    ncclProxyShmUnlink(comm);
  }
  free(allTopoRanks);
  free(nodesTreePatterns);
  free(nodesFirstRank);
  free(allGather3Data);
  free(rings);
  free(nvbPeers);
  free(pxnPeers);
  free(localBusIds);
  return ret;
fail:
  goto exit;
}

#ifdef USE_INDIRECT_FUNCTION_CALL
NCCL_PARAM(SetStackSize, "SET_STACK_SIZE", 1);
#else
NCCL_PARAM(SetStackSize, "SET_STACK_SIZE", 0);
#endif
RCCL_PARAM(StackSizeOverride, "STACK_SIZE_OVERRIDE", 0);

NCCL_PARAM(CGAClusterSize, "CGA_CLUSTER_SIZE", NCCL_CONFIG_UNDEF_INT);
// Match config max/minCTAs
NCCL_PARAM(MaxCTAs, "MAX_CTAS", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(MinCTAs, "MIN_CTAS", NCCL_CONFIG_UNDEF_INT);

NCCL_PARAM(NChannelsPerNetPeer, "NCHANNELS_PER_NET_PEER", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(NvlinkUtilCentricSchedEnable, "NVLINK_UTIL_CENTRIC_SCHED_ENABLE", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(GraphMixingSupport, "GRAPH_MIXING_SUPPORT", NCCL_CONFIG_UNDEF_INT)

#define NCCL_COMMINIT_FUNCNAME_LEN 128
struct ncclCommInitRankAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  struct ncclComm** newcomm;
  int cudaDev;
  // For ncclCommInitRank
  int nranks, myrank, nId;
  ncclUniqueId* commId;
  // for ncclCommSplit
  struct ncclComm* parent;
  int color, key;
  int childCount;
  // For Shrink
  int* excludeRanksList;
  int excludeRanksCount;
  // name of the function calling
  char funcName[NCCL_COMMINIT_FUNCNAME_LEN];
  // For grow operations
  bool isGrow;
};

struct ncclCommFinalizeAsyncJob {
  struct ncclAsyncJob base;
  ncclComm_t comm;
};

struct ncclCommRevokeAsyncJob {
  struct ncclAsyncJob base;
  ncclComm_t comm;
};

static void ncclCommFinalizeAsyncJobFree(void* _job) {
  struct ncclCommFinalizeAsyncJob* job = (struct ncclCommFinalizeAsyncJob*)_job;
  delete job;
}

NCCL_PARAM(CommSplitShareResources, "COMM_SPLIT_SHARE_RESOURCES", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(CommShrinkShareResources, "COMM_SHRINK_SHARE_RESOURCES", NCCL_CONFIG_UNDEF_INT);

typedef struct {
  int key;
  int color;
} commSplitInfo;
static ncclResult_t commGetSplitInfo(struct ncclComm* comm, struct ncclComm* parent, int color, int key, int* nRanksRet,
                                     int* myRankRet, int* parentRanksRet) {
  int nRanks = 0, myRank = 0;
  ncclResult_t ret = ncclSuccess;

  commSplitInfo* info = NULL;
  NCCLCHECKGOTO(ncclCalloc(&info, parent->nRanks), ret, fail);

  // Compute nRanks, my rank and the ranks (of the original comm) before and after me
  info[parent->rank].color = color;
  info[parent->rank].key = key;
  NCCLCHECKGOTO(bootstrapAllGather(parent->bootstrap, info, sizeof(commSplitInfo)), ret, fail);

  // Negative color does not create a new comm. Return now.
  if (color == NCCL_SPLIT_NOCOLOR) goto exit;

  memset(parentRanksRet, 0xff, sizeof(int) * parent->nRanks);
  for (int i = 0; i < parent->nRanks; i++) {
    if (info[i].color != color) continue;
    // Find where to insert this rank
    int insert = 0;
    while (insert < nRanks && info[parentRanksRet[insert]].key <= info[i].key) insert++;
    // Shift ranks by one after insert
    for (int r = nRanks; r > insert; r--) parentRanksRet[r] = parentRanksRet[r - 1];
    // Insert our rank
    parentRanksRet[insert] = i;
    nRanks++;
  }

  for (int i = 0; i < nRanks; i++) {
    if (parentRanksRet[i] == parent->rank) myRank = i;
  }

  *nRanksRet = nRanks;
  *myRankRet = myRank;

exit:
  free(info);
  return ret;
fail:
  goto exit;
}

static ncclResult_t getParentRanks(int parentRanks, int parentRank, int* excludeRanksList, int excludeRanksCount,
                                   int* nRanksRet, int* myRankRet, int* parentRanksRet) {
  int count = 0, j = 0;
  for (int i = 0; i < parentRanks; i++) {
    // we assume excludeRanksList is sorted
    if (j < excludeRanksCount && excludeRanksList[j] == i) {
      j++;
      continue;
    }
    if (i == parentRank) *myRankRet = count;
    parentRanksRet[count++] = i;
  }
  *nRanksRet = parentRanks - excludeRanksCount;
  return ncclSuccess;
}

static ncclResult_t ncclCommInitRankFunc(struct ncclAsyncJob* job_) {
  struct ncclCommInitRankAsyncJob* job = (struct ncclCommInitRankAsyncJob*)job_;
  ncclComm_t comm = job->comm;
  ncclResult_t res = ncclSuccess;
  int archMajor, archMinor;
  size_t maxLocalSizeBytes = 0;
  int cudaDev = job->cudaDev;
  int* parentRanks = NULL;
  int cudaArch;
  int maxSharedMem = 0;
  double sum_timers = 0;
  uint64_t timers[TIMERS_INIT_COUNT] = {0};
  unsigned long long commIdHash;
  char* archName = NULL;
  int cuCount;
  hipDeviceProp_t devProp;

#ifdef USE_INDIRECT_FUNCTION_CALL
  int64_t stackSize;
#endif

  timers[TIMER_INIT_TOTAL] = clockNano();
  CUDACHECKGOTO(cudaSetDevice(cudaDev), res, fail);
  CUDACHECKGOTO(cudaDeviceGetAttribute(&maxSharedMem, cudaDevAttrMaxSharedMemoryPerBlockOptin, cudaDev), res, fail);
  CUDACHECKGOTO(cudaDeviceGetAttribute(&archMajor, cudaDevAttrComputeCapabilityMajor, cudaDev), res, fail);
  CUDACHECKGOTO(cudaDeviceGetAttribute(&archMinor, cudaDevAttrComputeCapabilityMinor, cudaDev), res, fail);
  cudaArch = 100 * archMajor + 10 * archMinor;

  CUDACHECKGOTO(hipGetDeviceProperties(&devProp, cudaDev), res, fail);
  cuCount = devProp.multiProcessorCount;
  archName = strdup(devProp.gcnArchName);
  if (!archName) {
    res = ncclSystemError;
    WARN("strdup failed for architecture name");
    goto fail;
  }

  timers[TIMER_INIT_KERNELS] = clockNano();
  NCCLCHECKGOTO(ncclInitKernelsForDevice(cudaArch, maxSharedMem, &maxLocalSizeBytes), res, fail);
  // Set the maximum kernel stack size of all kernels to avoid
  // a CUDA memory reconfig on load (c.f. NVSHMEM issue)
#ifdef USE_INDIRECT_FUNCTION_CALL
  if (ncclParamSetStackSize() == 1 && !IsArchMatch(archName, "gfx942") && !IsArchMatch(archName, "gfx950") &&
      !IsArchMatch(archName, "gfx1250")) {
    stackSize = rcclParamStackSizeOverride() ? rcclParamStackSizeOverride() : maxLocalSizeBytes;
    if (stackSize == 0) {
      if (IsArchMatch(archName, "gfx906")) stackSize = 1024;
      else stackSize = 512;
    }
    INFO(NCCL_INIT, "Setting cudaLimitStackSize to %zi maxLocalSizeBytes %zi", stackSize, maxLocalSizeBytes);
    CUDACHECKIGNORE(cudaDeviceSetLimit(cudaLimitStackSize, stackSize));
  }
#endif
  if (maxLocalSizeBytes > 0 && ncclParamSetStackSize() == 1) {
    TRACE(NCCL_INIT, "Setting cudaLimitStackSize to %zu", maxLocalSizeBytes);
    CUDACHECKIGNORE(cudaDeviceSetLimit(cudaLimitStackSize, maxLocalSizeBytes));
  }
  timers[TIMER_INIT_KERNELS] = clockNano() - timers[TIMER_INIT_KERNELS];

  if (job->parent && !job->isGrow) {
    // SPLIT/SHRINK: use bootstrapSplit
    NCCLCHECKGOTO(ncclCalloc(&parentRanks, job->parent->nRanks), res, fail);
    if (job->excludeRanksCount) {
      NCCLCHECKGOTO(getParentRanks(job->parent->nRanks, job->parent->rank, job->excludeRanksList,
                                   job->excludeRanksCount, &job->nranks, &job->myrank, parentRanks),
                    res, fail);
    } else {
      NCCLCHECKGOTO(commGetSplitInfo(comm, job->parent, job->color, job->key, &job->nranks, &job->myrank, parentRanks),
                    res, fail);
      // Negative color does not create a new comm object. We needed to take part in the allgather, but we're done now.
      if (job->color == NCCL_SPLIT_NOCOLOR) {
        // archName was allocated but won't be assigned to comm, so free it here
        free(archName);
        archName = NULL;
        goto exit;
      }
    }
    // child hash obtained from (parent hash, split count, color)
    uint64_t hacc[2] = {1, 1};
    eatHash(hacc, &job->parent->commHash);
    eatHash(hacc, &job->childCount);
    eatHash(hacc, &job->color);
    comm->commHash = digestHash(hacc);
    timers[TIMER_INIT_ALLOC] = clockNano();
    NCCLCHECKGOTO(commAlloc(comm, job->parent, job->nranks, job->myrank), res, fail);
    timers[TIMER_INIT_ALLOC] = clockNano() - timers[TIMER_INIT_ALLOC];
    comm->isGrow = false;
    INFO(NCCL_INIT,
         "%s comm %p rank %d nranks %d cudaDev %d nvmlDev %d busId %lx commId 0x%" PRIx64 " parent %p childCount %d "
         "color %d key %d - Init START",
         job->funcName, comm, comm->rank, comm->nRanks, comm->cudaDev, comm->nvmlDev, comm->busId, comm->commHash,
         job->parent, job->childCount, job->color, job->key);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano();
    NCCLCHECKGOTO(bootstrapSplit(comm->commHash, comm, job->parent, job->color, job->key, parentRanks), res, fail);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano() - timers[TIMER_INIT_BOOTSTRAP];
    // debug info, no commId was used
    commIdHash = 0;
  } else {
    // GROW or NORMAL INIT: use bootstrapInit
    if (job->isGrow) {
      struct ncclBootstrapHandle* growHandle = (struct ncclBootstrapHandle*)job->commId;
      uint64_t baseMagic = growHandle ? growHandle->magic : hashCombine(job->parent->magic, job->parent->childCount);
      comm->commHash = commIdHash = hashCombine(baseMagic, job->nranks);
      INFO(NCCL_INIT, "Rank %d: Generated commHash 0x%lx from baseMagic 0x%lx and newNRanks %d", job->myrank,
           comm->commHash, baseMagic, job->nranks);
    } else {
      // obtain a unique hash using the first commId
      comm->commHash = commIdHash = getHash(job->commId->internal, NCCL_UNIQUE_ID_BYTES);
    }
    timers[TIMER_INIT_ALLOC] = clockNano();
    NCCLCHECKGOTO(commAlloc(comm, NULL, job->nranks, job->myrank), res, fail);
    timers[TIMER_INIT_ALLOC] = clockNano() - timers[TIMER_INIT_ALLOC];

    comm->isGrow = job->isGrow;
    INFO(NCCL_INIT, "[Rank %d] %s comm %p rank %d nranks %d cudaDev %d nvmlDev %d busId %lx commId 0x%llx - Init START",
         job->myrank, job->funcName, comm, comm->rank, comm->nRanks, comm->cudaDev, comm->nvmlDev, comm->busId,
         commIdHash);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano();
    NCCLCHECKGOTO(bootstrapInit(job->nId, (struct ncclBootstrapHandle*)job->commId, comm, job->parent), res, fail);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano() - timers[TIMER_INIT_BOOTSTRAP];
  }
  comm->cudaArch = cudaArch;
  comm->archName = archName;
  comm->cuCount = cuCount;
  // [RCCL] Host mirrors of device side NCCL_LL128_LINEELEMS / NCCL_LL128_DATAELEMS / NCCL_LL128_SHMEM_ELEMS_PER_THREAD
  comm->ll128LineElems = rcclLL128LineElemsFromArch(comm->archName);
  comm->ll128DataElems = rcclLL128DataElemsFromArch(comm->archName);
  comm->ll128ShmemElemsPerThread = rcclLL128ShmemElemsPerThreadFromArch(comm->archName);
  // SPX until initTransportsRank knows every rank's RCCL_TUNING_PARTITION_MODE request (rcclSetTuningPartition).
  comm->archThresholds = rcclGetArchThresholds(comm->archName);
  comm->maxSharedMemOptin = maxSharedMem;

  NCCLCHECKGOTO(initTransportsRank(comm, job->parent, timers), res, fail);

  // Start the NCCL progress counter monitor that refreshes host counter mirrors.
  if (ncclProgressCounterMonitorInit(comm) != ncclSuccess) {
    INFO(NCCL_RAS,
         "NCCL progress counter monitor initialization failed on cudaDev %d; "
         "continuing without progress-counter mirroring",
         comm->cudaDev);
  }

  // Check if using host uncached mem correctly
  NCCLCHECKGOTO(checkHostUncacheMemSetting(comm), res, fail);

  // RCCL: determine and set unroll factor for comm
  NCCLCHECKGOTO(commSetUnrollFactor(comm), res, fail);

#ifdef ENABLE_ROCSHMEM
  if (!job->parent && rcclParamRocshmemEnabled()) {
    INFO(NCCL_INIT, "Initializing rocSHMEM inside of RCCL");
    int ret;
    rocshmem::rocshmem_uniqueid_t rocshmemUniqueId;
    rocshmem::rocshmem_init_attr_t rocshmemAttr;

    if (comm->rank == 0) {
      ret = rocshmem::rocshmem_get_uniqueid(&rocshmemUniqueId);
      if (ret != rocshmem::ROCSHMEM_SUCCESS) {
        ERROR("Error in rocshmem_get_uniqueid, Rocshmem cannot be initialized.");
        res = ncclSystemError;
        goto fail;
      }
    }

    NCCLCHECKGOTO(bootstrapBroadcast(comm->bootstrap, comm->rank, comm->nRanks, 0, &rocshmemUniqueId,
                                     sizeof(rocshmemUniqueId)),
                  res, fail);
    ret = rocshmem::rocshmem_set_attr_uniqueid_args(job->myrank, job->nranks, &rocshmemUniqueId, &rocshmemAttr);
    if (ret != rocshmem::ROCSHMEM_SUCCESS) {
      ERROR("Error in rocshmem_set_attr_uniqueid_args, Rocshmem cannot be initialized.");
      res = ncclSystemError;
      goto fail;
    }

    ret = rocshmem::rocshmem_init_attr(rocshmem::ROCSHMEM_INIT_WITH_UNIQUEID, &rocshmemAttr);
    if (ret != rocshmem::ROCSHMEM_SUCCESS) {
      ERROR("Error in rocshmem_init_attr, Rocshmem cannot be initialized.");
      res = ncclSystemError;
      goto fail;
    }

    const char* inputStr = std::getenv("ROCSHMEM_HEAP_SIZE");
    size_t rocshmemHeapSize = 0;

    try {
      if (inputStr != nullptr) rocshmemHeapSize = std::stoull(inputStr);
    } catch (const std::exception& e) {
      std::cerr << "Error related to ROCSHMEM HEAP SIZE " << inputStr << ": " << e.what() << std::endl;
    }

    if (rocshmemHeapSize <= (size_t)(1073741824)) { // default rocshmem heap size is 1GB
      rocshmemHeapSize = (size_t)(256 * 1024 * 1024); // default size of symmetric allocation 256MB
    } else if (rocshmemHeapSize > (size_t)(2147483648)) {
      rocshmemHeapSize = (size_t)(1024 * 1024 * 1024); // increase symmetric allocation size for heap size > 2GB
    }

    comm->sourceRshmem = (void*)rocshmem::rocshmem_malloc(rocshmemHeapSize);
    comm->destRshmem = (void*)rocshmem::rocshmem_malloc(rocshmemHeapSize);
    INFO(NCCL_INIT, "Symmetric memory allocated: size %zu", rocshmemHeapSize);

    comm->enableRocshmem = rcclParamRocshmemEnabled();
    comm->rocshmemThreshold = rcclParamRocshmemThreshold();
    if (comm->proxyState && comm->nNodes > 1 && (comm->nRanks / comm->nNodes == 8))
      comm->proxyState->rocshmemEnabled = true;
    comm->numSymBuf = NUM_SYM_BUF;
    comm->symId = 0;
    comm->bufThreshold = rocshmemHeapSize / 2;
    // rocshmem::rocshmem_team_t team_reduce_world_dup;
    comm->team_reduce_world_dup = rocshmem::ROCSHMEM_TEAM_INVALID;
    rocshmem::rocshmem_team_split_strided(rocshmem::ROCSHMEM_TEAM_WORLD, 0, 1, job->nranks, nullptr, 0,
                                          &(comm->team_reduce_world_dup));

    ncclCommToRshmemTeam[comm] = comm->team_reduce_world_dup;
    CUDACHECKGOTO(hipDeviceSynchronize(), res, fail);
  }
#endif

  // Allocate Temp Buffer for Direct Reduce Scatter
  if (IsArchMatch(archName, "gfx950")) {
    NCCLCHECKGOTO(ncclCudaMalloc(&(comm->tempBuff), TEMP_BUFF_SIZE, comm->memManager), res, fail);
  }

  NCCLCHECKGOTO(latency_profiler::collTraceInit(comm), res, fail);
  if (!job->parent && !job->isGrow) {
    NCCLCHECKGOTO(rcclDirectA2aAllReduceCommInit(comm), res, fail);
    if (ncclDdaUseFabricPath(comm)) {
      NCCLCHECKGOTO(ncclDdaFabricCommInit(comm), res, fail);
    } else if (comm->nNodes == 1 && comm->nRanks == 8) {
      NCCLCHECKGOTO(ncclDdaIpcCommInit(comm), res, fail);
    }
  }
  // update communicator state
  COMPILER_ATOMIC_STORE(&comm->initState, ncclSuccess, std::memory_order_release);

  // Initialize hierarchical sub-communicators and temp buffers
  if (!job->parent && !comm->isGrow && comm->nNodes >= 8 && comm->maxLocalRanks > 1 &&
      (rcclParamHierarchicalAllGather() == 1 || rcclParamHierarchicalReduceScatter() == 1)) {
    if (comm->minLocalRanks != comm->maxLocalRanks) {
      INFO(NCCL_INIT, "Hierarchical collectives: non-uniform GPU count per node, skipping hierarchical setup");
    } else {
      // Hierarchical Shuffle kernel assumes compact rank ordering.
      // rank R == rankToNode[R] * localRanks + rankToLocalRank[R] for every R.
      const int lr = comm->maxLocalRanks;
      bool compactRanks = true;
      for (int r = 0; r < comm->nRanks; r++) {
        if (comm->rankToNode[r] != r / lr || comm->rankToLocalRank[r] != r % lr) {
          compactRanks = false;
          break;
        }
      }
      if (!compactRanks) {
        INFO(NCCL_INIT, "Hierarchical collectives: non-compact rank ordering, skipping hierarchical algorithms");
      } else {
        comm->hierarchicalEligible = true;
        // Hierarchical ReduceScatter has no lazy trigger.
        if (rcclParamHierarchicalLazyInit() == 1 && rcclParamHierarchicalReduceScatter() != 1) {
          INFO(NCCL_INIT, "Hierarchical collectives: deferring sub-communicator setup to the first eligible AllGather");
        } else {
          NCCLCHECKGOTO(rcclEnsureHierarchicalComms(comm), res, fail);
        }
      }
    }
  }

  // RCCL: init-time allocations are done; release the side stream now so its GPU
  // hardware queue is freed before the steady-state collective phase begins.
  if (comm->sideStreamAcquired) {
    NCCLCHECKGOTO(ncclSideStreamRelease(comm->cudaDev, comm->sideStreamPriority), res, fail);
    comm->sideStreamAcquired = false;
  }
  timers[TIMER_INIT_TOTAL] = clockNano() - timers[TIMER_INIT_TOTAL];

  // Trace this call for replay tool
  if (job->parent) {
    if (job->isGrow) {
      TRACE_CALL("ncclCommGrow(%p, %d, %p)", job->parent, comm->nRanks, comm);
    } else {
      TRACE_CALL("ncclCommSplit(%p, %d, %d, %p, %d, %d)", job->parent, job->color, job->key, comm, comm->rank,
                 comm->nRanks);
    }
    INFO(NCCL_INIT,
         "%s comm %p rank %d nranks %d cudaDev %d nvmlDev %d busId %lx commId 0x%" PRIx64 " parent %p childCount %d "
         "color %d key %d - Init COMPLETE",
         job->funcName, comm, comm->rank, comm->nRanks, comm->cudaDev, comm->nvmlDev, comm->busId, comm->commHash,
         job->parent, job->childCount, job->color, job->key);
  } else {
    // the name for the replay tool is ncclCommInitRank for all the variations
    TRACE_CALL("ncclCommInitRank(%p, %d, 0x%llx, %d, %d)", comm, comm->nRanks, commIdHash, comm->rank, comm->cudaDev);
    INFO(NCCL_INIT, "%s comm %p rank %d nranks %d cudaDev %d nvmlDev %d busId %lx commId 0x%llx - Init COMPLETE",
         job->funcName, comm, comm->rank, comm->nRanks, comm->cudaDev, comm->nvmlDev, comm->busId, commIdHash);
  }
  sum_timers = 0.0;
  for (int it = 1; it < TIMERS_INIT_COUNT; ++it) sum_timers += (timers[it] / 1e9);
  INFO(NCCL_INIT | NCCL_PROFILE,
       "Init timings - %s: rank %d nranks %d total %.2f (kernels %.2f, alloc %.2f, bootstrap %.2f, allgathers %.2f, "
       "topo %.2f, graphs %.2f, "
       "connections %.2f, rest %.2f)",
       job->funcName, comm->rank, comm->nRanks, timers[TIMER_INIT_TOTAL] / 1e9, timers[TIMER_INIT_KERNELS] / 1e9,
       timers[TIMER_INIT_ALLOC] / 1e9, timers[TIMER_INIT_BOOTSTRAP] / 1e9, timers[TIMER_INIT_ALLGATHER] / 1e9,
       timers[TIMER_INIT_TOPO] / 1e9, timers[TIMER_INIT_GRAPHS] / 1e9, timers[TIMER_INIT_CONNECT] / 1e9,
       timers[TIMER_INIT_TOTAL] / 1e9 - sum_timers);
exit:
  if (job->parent) {
    /* unlink child abort flag. */
    COMPILER_ATOMIC_STORE(&job->parent->childAbortFlag, static_cast<uint32_t*>(nullptr), std::memory_order_release);
  }
  if (job->newcomm) {
    /* assign it to user pointer. */
    __atomic_store_n(job->newcomm, comm, __ATOMIC_RELEASE);
  }
  free(parentRanks);
  return res;
fail:
  // archName is assigned to comm->archName before initTransportsRank is called.
  // If failure occurs after that assignment, commFree() will free comm->archName,
  // so freeing archName here as well would be a double free. Null it out so that
  // commFree handles cleanup exclusively.
  if (comm && archName == comm->archName) {
    archName = NULL;
  }
  free(archName);
  if (comm) COMPILER_ATOMIC_STORE(&comm->initState, res, std::memory_order_release);
  goto exit;
}

#define NCCL_CONFIG_DEFAULT(config, field, undef, defvalue, fieldStr, format) \
  if (config->field == undef) { \
    config->field = defvalue; \
  } else { \
    INFO(NCCL_ENV, "Comm config " fieldStr " set to " format, config->field); \
  }

ncclResult_t rcclReserveHierarchicalTempBuffer(struct ncclComm* comm) {
  if (comm->hierarchicalTempBuffer != nullptr) return ncclSuccess;
  const size_t size = rcclHierarchicalTempBufferSize(comm->nNodes, rcclParamHierarchicalAllGather() == 1,
                                                     rcclParamHierarchicalReduceScatter() == 1);
  return ncclCudaMalloc(&comm->hierarchicalTempBuffer, size, comm->memManager);
}

// [RCCL] The fp8 widened ReduceScatter's persistent float scratch (see rccl_common.h).
ncclResult_t rcclFp8RsWidenAllocScratch(struct ncclComm* comm, size_t bytes) {
  char* buf = nullptr;
  NCCLCHECK(ncclCudaMalloc(&buf, bytes, comm->memManager));
  comm->fp8RsWidenScratch = buf;
  comm->fp8RsWidenScratchBytes = bytes;
  return ncclSuccess;
}

ncclResult_t rcclFp8RsWidenScratch(struct ncclComm* comm, size_t bytes, float** scratch) {
  if (comm->fp8RsWidenScratch == nullptr || bytes > comm->fp8RsWidenScratchMax ||
      bytes > comm->fp8RsWidenScratchBytes) {
    WARN("fp8 widened ReduceScatter: needs %zu bytes of scratch, has %zu (agreed %zu)", bytes,
         comm->fp8RsWidenScratchBytes, comm->fp8RsWidenScratchMax);
    return ncclInternalError;
  }
  *scratch = static_cast<float*>(comm->fp8RsWidenScratch);
  return ncclSuccess;
}

ncclResult_t rcclFp8RsWidenReleaseScratch(struct ncclComm* comm) {
  if (comm->fp8RsWidenScratch != nullptr) NCCLCHECK(ncclCudaFree(comm->fp8RsWidenScratch, comm->memManager));
  comm->fp8RsWidenScratch = nullptr;
  comm->fp8RsWidenScratchBytes = 0;
  return ncclSuccess;
}

ncclResult_t rcclEnsureHierarchicalComms(struct ncclComm* comm) {
  if (comm->hierarchicalCommsInitialized || !comm->hierarchicalEligible) return ncclSuccess;

  ncclResult_t res = ncclSuccess;
  const int parentBlocking = comm->config.blocking;
  int node_id = comm->rankToNode[comm->rank];
  int local_rank = comm->rankToLocalRank[comm->rank];
  const char* patEnableEnv = nullptr;
  bool userDisabledPat = false;

  // A non-blocking split can return before the child exists, so split synchronously.
  comm->config.blocking = 1;
  NCCLCHECKGOTO(ncclCommSplit(comm, node_id, local_rank, &comm->hierarchicalIntraComm, NULL), res, exit);
  // honor user input if user explicitly disables PAT
  patEnableEnv = ncclGetEnv("NCCL_PAT_ENABLE");
  userDisabledPat = (patEnableEnv != nullptr) && (std::atoi(patEnableEnv) == 0);
  comm->forcePatEnable = !userDisabledPat && !rcclUseAinic();
  NCCLCHECKGOTO(ncclCommSplit(comm, local_rank, node_id, &comm->hierarchicalInterComm, NULL), res, exit);
  comm->forcePatEnable = false;
  // inherit PXN disable from parent comm
  comm->hierarchicalInterComm->pxnDisable = comm->pxnDisable;
  NCCLCHECKGOTO(rcclReserveHierarchicalTempBuffer(comm), res, exit);
  comm->hierarchicalCommsInitialized = true;
  INFO(NCCL_INIT, "Hierarchical collectives: intraComm (nRanks=%d) and interComm (nRanks=%d) Initialized",
       comm->hierarchicalIntraComm->nRanks, comm->hierarchicalInterComm->nRanks);

exit:
  comm->config.blocking = parentBlocking;
  comm->forcePatEnable = false;
  // Never retried: a failed split can leave peers mid-exchange on the parent's bootstrap.
  if (res != ncclSuccess) comm->hierarchicalEligible = false;
  return res;
}

static ncclResult_t envConfigOverride(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  const char* tmpNetName = comm->config.netName;
  const char* envNetName;
  int blockingEnv;
  int cgaClusterSizeEnv;
  int minCTAsEnv;
  int maxCTAsEnv;
  int splitShareEnv;
  const char* collnetEnableEnv;
  int shrinkShareEnv;
  int nvlsCTAsEnv;
  int nChannelsPerNetPeerEnv;
  int nvlinkUtilCentricSchedEnableEnv;
  int graphMixingSupportEnv;
  int graphStreamOrderingEnv;
  int launchOrderImplicitEnv;
  int numRmaCtxEnv;
  int rmaEagerInitEnv;
  int maxP2pPeersEnv;
  const char* checkModeEnv;

  /* override configuration with env variable. */
  blockingEnv = ncclParamCommBlocking();
  if (blockingEnv == 0 || blockingEnv == 1) comm->config.blocking = blockingEnv;

  cgaClusterSizeEnv = ncclParamCGAClusterSize();
  if (0 <= cgaClusterSizeEnv && cgaClusterSizeEnv <= NCCL_MAX_CGA_CLUSTER_SIZE) {
    if (comm->config.cgaClusterSize != NCCL_CONFIG_UNDEF_INT) {
      INFO(NCCL_ENV, "Comm config cgaClusterSize reset to NCCL_MAX_CGA_CLUSTER_SIZE=%d", cgaClusterSizeEnv);
    }
    comm->config.cgaClusterSize = cgaClusterSizeEnv;
  } else if (cgaClusterSizeEnv > NCCL_MAX_CGA_CLUSTER_SIZE) {
    INFO(NCCL_ENV, "NCCL_CGA_CLUSTER_SIZE value %d is too big. Limiting value to %d.", cgaClusterSizeEnv,
         NCCL_MAX_CGA_CLUSTER_SIZE);
    comm->config.cgaClusterSize = NCCL_MAX_CGA_CLUSTER_SIZE;
  }

  minCTAsEnv = ncclParamMinCTAs();
  if (minCTAsEnv != NCCL_CONFIG_UNDEF_INT) {
    if (minCTAsEnv <= 0) {
      INFO(NCCL_ENV, "NCCL_MIN_CTAS %d is too low, leaving it set at %d", minCTAsEnv, comm->config.minCTAs);
    } else {
      if (comm->config.minCTAs != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config minCTAs reset to NCCL_MIN_CTAS=%d", minCTAsEnv);
      }
      comm->config.minCTAs = minCTAsEnv;
    }
  }

  maxCTAsEnv = ncclParamMaxCTAs();
  if (maxCTAsEnv != NCCL_CONFIG_UNDEF_INT) {
    if (maxCTAsEnv <= 0) {
      INFO(NCCL_ENV, "NCCL_MAX_CTAS %d is too low, leaving it set at %d", maxCTAsEnv, comm->config.maxCTAs);
    } else {
      if (comm->config.maxCTAs != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config maxCTAs reset to NCCL_MAX_CTAS=%d", maxCTAsEnv);
      }
      comm->config.maxCTAs = maxCTAsEnv;
    }
  }

  /* override configuration with env variable. */
  nChannelsPerNetPeerEnv = ncclParamNChannelsPerNetPeer();
  if (nChannelsPerNetPeerEnv != NCCL_CONFIG_UNDEF_INT) {
    if (nChannelsPerNetPeerEnv <= 0) {
      INFO(NCCL_ENV, "NCCL_NCHANNELS_PER_NET_PEER %d is too low, leaving it set at %d", nChannelsPerNetPeerEnv,
           comm->config.nChannelsPerNetPeer);
    } else {
      if (comm->config.nChannelsPerNetPeer != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config nChannelsPerNetPeer reset to NCCL_NCHANNELS_PER_NET_PEER=%d",
             nChannelsPerNetPeerEnv);
      }
      comm->config.nChannelsPerNetPeer = nChannelsPerNetPeerEnv;
    }
  }

  nvlinkUtilCentricSchedEnableEnv = ncclParamNvlinkUtilCentricSchedEnable();
  if (nvlinkUtilCentricSchedEnableEnv != NCCL_CONFIG_UNDEF_INT) {
    if (nvlinkUtilCentricSchedEnableEnv != 0 && nvlinkUtilCentricSchedEnableEnv != 1) {
      INFO(NCCL_ENV, "NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE %d is not valid, leaving it set at %d",
           nvlinkUtilCentricSchedEnableEnv, comm->config.nvlinkCentricSched);
    } else {
      if (comm->config.nvlinkCentricSched != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config nvlinkCentricSched reset to NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE=%d",
             nvlinkUtilCentricSchedEnableEnv);
      }
      comm->config.nvlinkCentricSched = nvlinkUtilCentricSchedEnableEnv;
    }
  }

  graphMixingSupportEnv = ncclParamGraphMixingSupport();
  if (graphMixingSupportEnv != NCCL_CONFIG_UNDEF_INT) {
    if (graphMixingSupportEnv != 0 && graphMixingSupportEnv != 1) {
      INFO(NCCL_ENV, "NCCL_GRAPH_MIXING_SUPPORT %d is not valid, leaving it set at %d", graphMixingSupportEnv,
           comm->config.graphUsageMode);
    } else {
      if (comm->config.graphUsageMode != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config graphUsageMode reset to %d by NCCL_GRAPH_MIXING_SUPPORT=%d",
             graphMixingSupportEnv == 1 ? 2 : 0, graphMixingSupportEnv);
      }
      comm->config.graphUsageMode = graphMixingSupportEnv == 1 ? 2 : 0;
    }
  }

  numRmaCtxEnv = ncclParamNumRmaCtx();
  if (numRmaCtxEnv != NCCL_CONFIG_UNDEF_INT) {
    if (numRmaCtxEnv < 0) {
      INFO(NCCL_ENV, "NCCL_NUM_RMA_CTX %d is too low, leaving it set at %d", numRmaCtxEnv, comm->config.numRmaCtx);
    } else {
      if (numRmaCtxEnv == 0) INFO(NCCL_ENV, "NCCL_NUM_RMA_CTX=0, RMA disabled for this communicator");
      comm->config.numRmaCtx = numRmaCtxEnv;
    }
  }

  rmaEagerInitEnv = ncclParamRmaEagerInit();
  if (rmaEagerInitEnv != NCCL_CONFIG_UNDEF_INT) {
    if (rmaEagerInitEnv != 0 && rmaEagerInitEnv != 1) {
      INFO(NCCL_ENV, "NCCL_RMA_EAGER_INIT %d is not valid, leaving it set at %d", rmaEagerInitEnv,
           comm->config.rmaEagerInit);
    } else {
      comm->config.rmaEagerInit = rmaEagerInitEnv;
    }
  }

  maxP2pPeersEnv = ncclParamMaxP2pPeers();
  if (maxP2pPeersEnv != NCCL_CONFIG_UNDEF_INT) {
    if (maxP2pPeersEnv <= 0) {
      INFO(NCCL_ENV, "NCCL_P2P_MAX_PEERS %d is too low, leaving it set at %d", maxP2pPeersEnv,
           comm->config.maxP2pPeers);
    } else {
      if (comm->config.maxP2pPeers != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config maxP2pPeers reset to NCCL_P2P_MAX_PEERS=%d", maxP2pPeersEnv);
      }
      comm->config.maxP2pPeers = maxP2pPeersEnv;
    }
  }

  graphStreamOrderingEnv = ncclParamGraphStreamOrdering();
  if (graphStreamOrderingEnv != NCCL_CONFIG_UNDEF_INT) {
    if (graphStreamOrderingEnv != 0 && graphStreamOrderingEnv != 1) {
      INFO(NCCL_ENV, "NCCL_GRAPH_STREAM_ORDERING %d is not valid, leaving it set at %d", graphStreamOrderingEnv,
           comm->config.graphStreamOrdering);
    } else {
      if (comm->config.graphStreamOrdering != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config graphStreamOrdering reset to NCCL_GRAPH_STREAM_ORDERING=%d",
             graphStreamOrderingEnv);
      }
      comm->config.graphStreamOrdering = graphStreamOrderingEnv;
    }
  }

  launchOrderImplicitEnv = ncclParamLaunchOrderImplicit();
  if (launchOrderImplicitEnv != NCCL_CONFIG_UNDEF_INT) {
    if (launchOrderImplicitEnv != 0 && launchOrderImplicitEnv != 1) {
      INFO(NCCL_ENV, "NCCL_LAUNCH_ORDER_IMPLICIT %d is not valid, leaving it set at %d", launchOrderImplicitEnv,
           comm->config.launchOrderImplicit);
    } else {
      if (comm->config.launchOrderImplicit != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config launchOrderImplicit reset to NCCL_LAUNCH_ORDER_IMPLICIT=%d",
             launchOrderImplicitEnv);
      }
      comm->config.launchOrderImplicit = launchOrderImplicitEnv;
    }
  }

  envNetName = ncclGetEnv("NCCL_NET");
  if (envNetName) {
    tmpNetName = rcclCanonicalNetName(envNetName);
  }
  if (tmpNetName != NULL) {
    if (comm->config.netName != NCCL_CONFIG_UNDEF_PTR) {
      INFO(NCCL_ENV, "Comm config netName reset to NCCL_NET=%s", tmpNetName);
    }
    int netNameLen = strlen(tmpNetName) + 1;
    comm->config.netName = (char*)malloc(netNameLen);
    if (comm->config.netName == nullptr) {
      WARN("Failed to allocate memory for network name");
      return ncclSystemError;
    }
    memcpy((void*)comm->config.netName, tmpNetName, netNameLen);
    INFO_LOC(NCCL_ALLOC_HOST, "netName buffer Size %d pointer %p", netNameLen, comm->config.netName);
  } else {
    comm->config.netName = NULL;
  }

  splitShareEnv = ncclParamCommSplitShareResources();
  if (splitShareEnv != NCCL_CONFIG_UNDEF_INT) {
    if (comm->config.splitShare != NCCL_CONFIG_UNDEF_INT) {
      INFO(NCCL_ENV, "Comm config splitShare reset to NCCL_COMM_SPLIT_SHARE_RESOURCES=%d", splitShareEnv);
    }
    comm->config.splitShare = splitShareEnv;
  }
  shrinkShareEnv = ncclParamCommShrinkShareResources();
  if (shrinkShareEnv != NCCL_CONFIG_UNDEF_INT) {
    if (comm->config.shrinkShare != NCCL_CONFIG_UNDEF_INT) {
      INFO(NCCL_ENV, "Comm config shrinkShare reset to NCCL_COMM_SHRINK_SHARE_RESOURCES=%d", shrinkShareEnv);
    }
    comm->config.shrinkShare = shrinkShareEnv;
  }

  // NCCL_COLLNET_ENABLE needs to be reloaded each time for comm init
  // since users might change the env on the fly to enable/disable collnet
  collnetEnableEnv = ncclGetEnv("NCCL_COLLNET_ENABLE");
  if (collnetEnableEnv != NULL) {
    int collnetEnableInt = (int)strtol(collnetEnableEnv, NULL, 0);
    if (collnetEnableInt != NCCL_CONFIG_UNDEF_INT) {
      if (comm->config.collnetEnable != NCCL_CONFIG_UNDEF_INT) {
        INFO(NCCL_ENV, "Comm config collnetEnable reset to NCCL_COLLNET_ENABLE=%d", collnetEnableInt);
      }
      comm->config.collnetEnable = collnetEnableInt;
      INFO(NCCL_ENV, "NCCL_COLLNET_ENABLE set by environment to %d.", collnetEnableInt);
    }
  }

  int ctaPolicyEnvVal = ncclGetEnvCtaPolicy();
  if (ctaPolicyEnvVal != NCCL_CONFIG_UNDEF_INT) {
    if (comm->config.CTAPolicy != NCCL_CONFIG_UNDEF_INT) {
      INFO(NCCL_ENV, "Comm config CTAPolicy reset to NCCL_CTA_POLICY=%d", ctaPolicyEnvVal);
    }
    comm->config.CTAPolicy = ctaPolicyEnvVal;
  }

  nvlsCTAsEnv = ncclParamNvlsChannels();
  if (nvlsCTAsEnv != NCCL_CONFIG_UNDEF_INT) {
    if (comm->config.nvlsCTAs != NCCL_CONFIG_UNDEF_INT) {
      INFO(NCCL_ENV, "Comm config nvlsCTAs reset to NCCL_NVLS_NCHANNELS=%d", nvlsCTAsEnv);
    }
    comm->config.nvlsCTAs = nvlsCTAsEnv;
  }

  /* cap channels if needed */
  if (comm->config.minCTAs > MAXCHANNELS) {
    INFO(NCCL_ENV, "minCTAs %d is larger than #channels upper limit %d, cap it to %d", comm->config.minCTAs,
         MAXCHANNELS, MAXCHANNELS);
    comm->config.minCTAs = MAXCHANNELS;
  }

  if (comm->config.maxCTAs > MAXCHANNELS) {
    INFO(NCCL_ENV, "maxCTAs %d is larger than #channels upper limit %d, cap it to %d", comm->config.maxCTAs,
         MAXCHANNELS, MAXCHANNELS);
    comm->config.maxCTAs = MAXCHANNELS;
  }

  if (comm->config.minCTAs > comm->config.maxCTAs) {
    INFO(NCCL_ENV, "minCTAs %d is larger than maxCTAs %d, set both to %d", comm->config.minCTAs, comm->config.maxCTAs,
         comm->config.maxCTAs);
    comm->config.minCTAs = comm->config.maxCTAs;
  }

  if (comm->config.splitShare != 1 && comm->config.splitShare != 0) {
    INFO(NCCL_ENV, "splitShare %d is not a valid value 0/1, set it to 0", comm->config.splitShare);
    comm->config.splitShare = 0;
  }

  if (comm->config.collnetEnable != 1 && comm->config.collnetEnable != 0) {
    INFO(NCCL_ENV, "collnetEnable %d is not a valid value 0/1, set it to 0", comm->config.collnetEnable);
    comm->config.collnetEnable = 0;
  }

  if (!ctaPolicyIsValid(comm->config.CTAPolicy)) {
    INFO(NCCL_ENV, "CTAPolicy %d is not a valid value, set it to %d", comm->config.CTAPolicy, NCCL_CTA_POLICY_DEFAULT);
    comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  }

  if (comm->config.nvlsCTAs != NCCL_CONFIG_UNDEF_INT && comm->config.nvlsCTAs <= 0) {
    INFO(NCCL_ENV, "nvlsCTAs %d is not a valid value, NCCL will decide the default value automatically",
         comm->config.nvlsCTAs);
    comm->config.nvlsCTAs = NCCL_CONFIG_UNDEF_INT;
  }

  // If POLICY_ZERO and POLICY_EFFICIENCY are set in CTAPolicy, unset POLICY_EFFICIENCY.
  if ((comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) && (comm->config.CTAPolicy & NCCL_CTA_POLICY_EFFICIENCY)) {
    ATTN("Both NCCL_CTA_POLICY_ZERO and NCCL_CTA_POLICY_EFFICIENCY are set in CTAPolicy (%d). "
         "Unsetting POLICY_EFFICIENCY",
         comm->config.CTAPolicy);
    comm->config.CTAPolicy &= ~NCCL_CTA_POLICY_EFFICIENCY;
  }

  // read non-config env settings
  comm->checkMode = ncclCheckModeDefault;
  if (ncclParamCheckPointers() == 1) {
    // @deprecated: use NCCL_CHECK_MODE instead
    comm->checkMode = ncclCheckModeDebugLocal;
  }

  checkModeEnv = ncclGetEnv("NCCL_CHECK_MODE");
  if (checkModeEnv) {
    INFO(NCCL_ENV, "NCCL_CHECK_MODE set by environment to %s", checkModeEnv);
    if (strcasecmp(checkModeEnv, "DEBUG_GLOBAL") == 0) {
      comm->checkMode = ncclCheckModeDebugGlobal;
    } else if (strcasecmp(checkModeEnv, "DEBUG_LOCAL") == 0) {
      comm->checkMode = ncclCheckModeDebugLocal;
    }
  }
  return ret;
}

// [RCCL] The graph-mixing fallback, shared by ncclParseCommConfig and copyCommConfig so the two cannot drift apart.
static void rcclGraphMixingFallback(ncclComm_t comm) {
  if (comm->config.graphStreamOrdering == 0 && comm->config.graphUsageMode == 2) {
    INFO(NCCL_INIT, "graphStreamOrdering=0 with graphUsageMode=2 (graph mixing) is not supported; "
                    "falling back to graphStreamOrdering=1 for this communicator");
    comm->config.graphStreamOrdering = 1;
  }
}

static ncclResult_t copyCommConfig(ncclComm_t childComm, ncclComm_t parnet) {
  memcpy(&childComm->config, &parnet->config, sizeof(ncclConfig_t));
  NCCLCHECK(envConfigOverride(childComm));
  // [RCCL] envConfigOverride can turn graphStreamOrdering back to 0, so apply ncclParseCommConfig's fallback too.
  rcclGraphMixingFallback(childComm);
  return ncclSuccess;
}

ncclResult_t ncclParseCommConfig(ncclComm_t comm, ncclConfig_t* config) {
  ncclResult_t ret = ncclSuccess;
  /* config must not be NULL in this function */
  ncclConfig_t defaultConfig = NCCL_CONFIG_INITIALIZER;
  ncclConfig_t internalConfig = NCCL_CONFIG_INITIALIZER;
  ncclConfig_t* internalConfigPtr;
  size_t realSize;

  internalConfig.magic = 0;
  internalConfigPtr = &internalConfig;
  if (config) {
    memcpy((void*)&realSize, (void*)config, sizeof(size_t));
    realSize = realSize > sizeof(ncclConfig_t) ? sizeof(ncclConfig_t) : realSize;
    memcpy((void*)internalConfigPtr, (void*)config, realSize);
    if (internalConfigPtr->magic != NCCL_API_MAGIC) {
      WARN("ncclConfig_t argument not initialized via NCCL_CONFIG_INITIALIZER");
      ret = ncclInvalidArgument;
      goto fail;
    }

    /* check version. */
    if (internalConfigPtr->version < NCCL_VERSION(2, 14, 0)) {
      internalConfigPtr->blocking = defaultConfig.blocking;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 17, 0)) {
      internalConfigPtr->cgaClusterSize = defaultConfig.cgaClusterSize;
      internalConfigPtr->minCTAs = defaultConfig.minCTAs;
      internalConfigPtr->maxCTAs = defaultConfig.maxCTAs;
      internalConfigPtr->netName = defaultConfig.netName;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 25, 0)) {
      internalConfigPtr->trafficClass = defaultConfig.trafficClass;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 27, 0)) {
      internalConfigPtr->collnetEnable = defaultConfig.collnetEnable;
      internalConfigPtr->CTAPolicy = defaultConfig.CTAPolicy;
      internalConfigPtr->shrinkShare = defaultConfig.shrinkShare;
      internalConfigPtr->nvlsCTAs = defaultConfig.nvlsCTAs;
    }
    if (internalConfigPtr->version < NCCL_VERSION(2, 28, 0)) {
      internalConfigPtr->nChannelsPerNetPeer = defaultConfig.nChannelsPerNetPeer;
      internalConfigPtr->nvlinkCentricSched = defaultConfig.nvlinkCentricSched;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 29, 0)) {
      internalConfigPtr->graphUsageMode = defaultConfig.graphUsageMode;
      internalConfigPtr->numRmaCtx = defaultConfig.numRmaCtx;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 30, 0)) {
      internalConfigPtr->maxP2pPeers = defaultConfig.maxP2pPeers;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 30, 5)) {
      internalConfigPtr->graphStreamOrdering = defaultConfig.graphStreamOrdering;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 31, 0)) {
      internalConfigPtr->launchOrderImplicit = defaultConfig.launchOrderImplicit;
      internalConfigPtr->numRmaSig = defaultConfig.numRmaSig;
      internalConfigPtr->rmaEagerInit = defaultConfig.rmaEagerInit;
      internalConfigPtr->hostCftMode = defaultConfig.hostCftMode;
      internalConfigPtr->nvlsHostMode = defaultConfig.nvlsHostMode;
    }
  }

  /* check input config attributes, -1 means user-undefined and we should use default value from NCCL. */
  if (internalConfigPtr->blocking != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->blocking != 0 &&
      internalConfigPtr->blocking != 1) {
    WARN("Invalid config blocking attribute value %d", internalConfigPtr->blocking);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->cgaClusterSize != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->cgaClusterSize < 0) {
    WARN("Invalid config cgaClusterSize attribute value %d", internalConfigPtr->cgaClusterSize);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if ((internalConfigPtr->minCTAs != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->minCTAs <= 0) ||
      (internalConfigPtr->maxCTAs != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->maxCTAs <= 0) ||
      (internalConfigPtr->minCTAs != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->maxCTAs != NCCL_CONFIG_UNDEF_INT &&
       internalConfigPtr->minCTAs > internalConfigPtr->maxCTAs)) {
    WARN("Invalid config min/max channels attribute value %d/%d", internalConfigPtr->minCTAs,
         internalConfigPtr->maxCTAs);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->splitShare != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->splitShare != 0 &&
      internalConfigPtr->splitShare != 1) {
    WARN("Invalid config splitShare attribute value %d", internalConfigPtr->splitShare);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->collnetEnable != NCCL_CONFIG_UNDEF_INT &&
      (internalConfigPtr->collnetEnable < 0 || internalConfigPtr->collnetEnable > 1)) {
    WARN("Invalid config collnetEnable attribute value %d", internalConfigPtr->collnetEnable);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->CTAPolicy != NCCL_CONFIG_UNDEF_INT) {
    if (!ctaPolicyIsValid(internalConfigPtr->CTAPolicy)) {
      WARN("Invalid config policy attribute value %d", internalConfigPtr->CTAPolicy);
      ret = ncclInvalidArgument;
      goto fail;
    }
  }

  if (internalConfigPtr->shrinkShare != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->shrinkShare != 0 &&
      internalConfigPtr->shrinkShare != 1) {
    WARN("Invalid config shrinkShare attribute value %d", internalConfigPtr->shrinkShare);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->nvlsCTAs != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->nvlsCTAs <= 0) {
    WARN("Invalid config nvlsCTAs attribute value %d", internalConfigPtr->nvlsCTAs);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->nChannelsPerNetPeer != NCCL_CONFIG_UNDEF_INT &&
      (internalConfigPtr->nChannelsPerNetPeer <= 0 || internalConfigPtr->nChannelsPerNetPeer > MAXCHANNELS)) {
    WARN("Invalid config nChannelsPerNetPeer attribute value %d", internalConfigPtr->nChannelsPerNetPeer);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->nvlinkCentricSched != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->nvlinkCentricSched != 0 &&
      internalConfigPtr->nvlinkCentricSched != 1) {
    WARN("Invalid config nvlinkCentricSched attribute value %d", internalConfigPtr->nvlinkCentricSched);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->graphUsageMode != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->graphUsageMode != 0 &&
      internalConfigPtr->graphUsageMode != 1 && internalConfigPtr->graphUsageMode != 2) {
    WARN("Invalid config graphUsageMode attribute value %d", internalConfigPtr->graphUsageMode);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->numRmaCtx != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->numRmaCtx < 0) {
    WARN("Invalid config numRmaCtx attribute value %d", internalConfigPtr->numRmaCtx);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->numRmaSig != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->numRmaSig < 0) {
    WARN("Invalid config numRmaSig attribute value %d", internalConfigPtr->numRmaSig);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->maxP2pPeers != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->maxP2pPeers <= 0) {
    WARN("Invalid config maxP2pPeers attribute value %d", internalConfigPtr->maxP2pPeers);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->graphStreamOrdering != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->graphStreamOrdering != 0 &&
      internalConfigPtr->graphStreamOrdering != 1) {
    WARN("Invalid config graphStreamOrdering attribute value %d", internalConfigPtr->graphStreamOrdering);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->launchOrderImplicit != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->launchOrderImplicit != 0 &&
      internalConfigPtr->launchOrderImplicit != 1) {
    WARN("Invalid config launchOrderImplicit attribute value %d", internalConfigPtr->launchOrderImplicit);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->rmaEagerInit != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->rmaEagerInit != 0 &&
      internalConfigPtr->rmaEagerInit != 1) {
    WARN("Invalid config rmaEagerInit attribute value %d", internalConfigPtr->rmaEagerInit);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->hostCftMode != NCCL_CONFIG_UNDEF_INT &&
      (internalConfigPtr->hostCftMode < ncclHostCftEnable || internalConfigPtr->hostCftMode > ncclHostCftFallback)) {
    WARN("Invalid config hostCftMode attribute value %d", internalConfigPtr->hostCftMode);
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->nvlsHostMode != NCCL_CONFIG_UNDEF_INT &&
      internalConfigPtr->nvlsHostMode != ncclNvlsHostModeDisable &&
      (internalConfigPtr->nvlsHostMode < 0 ||
       (internalConfigPtr->nvlsHostMode &
        ~(ncclNvlsHostModeDisableTransport | ncclNvlsHostModeDisableSymmetricMultimem)) != 0)) {
    WARN("Invalid config nvlsHostMode attribute value %d", internalConfigPtr->nvlsHostMode);
    ret = ncclInvalidArgument;
    goto fail;
  }

  /* default config value can be tuned on different platform. */
  NCCL_CONFIG_DEFAULT(internalConfigPtr, blocking, NCCL_CONFIG_UNDEF_INT, 1, "Blocking", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, cgaClusterSize, NCCL_CONFIG_UNDEF_INT, 4, "CGA cluster size", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, minCTAs, NCCL_CONFIG_UNDEF_INT, 1, "Min CTAs", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, maxCTAs, NCCL_CONFIG_UNDEF_INT, MAXCHANNELS, "Max CTAs", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, netName, NCCL_CONFIG_UNDEF_PTR, NULL, "Net name", "%s");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, splitShare, NCCL_CONFIG_UNDEF_INT, 0, "Split share", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, trafficClass, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT, "Traffic class",
                      "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, commName, NCCL_CONFIG_UNDEF_PTR, NULL, "Comm name", "%s");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, collnetEnable, NCCL_CONFIG_UNDEF_INT, 0, "Collnet enable", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, CTAPolicy, NCCL_CONFIG_UNDEF_INT, NCCL_CTA_POLICY_DEFAULT, "CTA policy flags",
                      "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, shrinkShare, NCCL_CONFIG_UNDEF_INT, 0, "shrinkShare", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, nvlsCTAs, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT, "nvlsCTAs", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, nChannelsPerNetPeer, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT,
                      "nChannelsPerNetPeer", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, nvlinkCentricSched, NCCL_CONFIG_UNDEF_INT, 0, "nvlinkCentricSched", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, graphUsageMode, NCCL_CONFIG_UNDEF_INT, 0, "graphUsageMode", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, numRmaCtx, NCCL_CONFIG_UNDEF_INT, 1, "numRmaCtx", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, maxP2pPeers, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT, "maxP2pPeers",
                      "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, graphStreamOrdering, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT,
                      "graphStreamOrdering", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, launchOrderImplicit, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT,
                      "launchOrderImplicit", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, numRmaSig, NCCL_CONFIG_UNDEF_INT, 1, "numRmaSig", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, rmaEagerInit, NCCL_CONFIG_UNDEF_INT, 0, "rmaEagerInit", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, hostCftMode, NCCL_CONFIG_UNDEF_INT, (ncclHostCftMode_t)NCCL_CONFIG_UNDEF_INT,
                      "hostCftMode", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, nvlsHostMode, NCCL_CONFIG_UNDEF_INT, 0, "nvlsHostMode", "%d");

  /* assign config to communicator */
  comm->config.blocking = internalConfigPtr->blocking;
  comm->config.cgaClusterSize = internalConfigPtr->cgaClusterSize;
  comm->config.minCTAs = internalConfigPtr->minCTAs;
  comm->config.maxCTAs = internalConfigPtr->maxCTAs;
  comm->config.netName = internalConfigPtr->netName;
  comm->config.splitShare = internalConfigPtr->splitShare;
  comm->config.trafficClass = internalConfigPtr->trafficClass;
  comm->config.commName = internalConfigPtr->commName;
  comm->config.collnetEnable = internalConfigPtr->collnetEnable;
  comm->config.CTAPolicy = internalConfigPtr->CTAPolicy;
  comm->config.shrinkShare = internalConfigPtr->shrinkShare;
  comm->config.nvlsCTAs = internalConfigPtr->nvlsCTAs;
  comm->config.nChannelsPerNetPeer = internalConfigPtr->nChannelsPerNetPeer;
  comm->config.nvlinkCentricSched = internalConfigPtr->nvlinkCentricSched;
  comm->config.graphUsageMode = internalConfigPtr->graphUsageMode;
  comm->config.numRmaCtx = internalConfigPtr->numRmaCtx;
  comm->config.maxP2pPeers = internalConfigPtr->maxP2pPeers;
  comm->config.graphStreamOrdering = internalConfigPtr->graphStreamOrdering;
  comm->config.launchOrderImplicit = internalConfigPtr->launchOrderImplicit;
  comm->config.numRmaSig = internalConfigPtr->numRmaSig;
  comm->config.rmaEagerInit = internalConfigPtr->rmaEagerInit;
  comm->config.hostCftMode = internalConfigPtr->hostCftMode;
  comm->config.nvlsHostMode = internalConfigPtr->nvlsHostMode;
  NCCLCHECKGOTO(envConfigOverride(comm), ret, fail);

  // Resolve to system default (serialize) if neither user config nor env var set it.
  if (comm->config.graphStreamOrdering == NCCL_CONFIG_UNDEF_INT) comm->config.graphStreamOrdering = 1;

  // Resolve to default (lazy init) if neither user config nor env var set it.
  if (comm->config.rmaEagerInit == NCCL_CONFIG_UNDEF_INT) comm->config.rmaEagerInit = 0;

  // In NCCL 2.31, the default host CFT mode is "Disable".
  if (comm->config.hostCftMode == NCCL_CONFIG_UNDEF_INT) {
    comm->config.hostCftMode = ncclHostCftDisable;
  }

  // Warn and fall back when graphStreamOrdering=0 is combined with graphUsageMode=2 (unsupported).
  rcclGraphMixingFallback(comm); // [RCCL]

exit:
  return ret;
fail:
  goto exit;
}

// The single destructor for every ncclCommInitRankAsyncJob (init, split, shrink and grow).
static void childCommCleanupJob(void* job) {
  struct ncclCommInitRankAsyncJob* initJob = (struct ncclCommInitRankAsyncJob*)job;
  if (initJob->excludeRanksList) free(initJob->excludeRanksList);
  if (initJob->commId) free(initJob->commId);
  delete initJob;
}

static ncclResult_t ncclCommInitRankDev(ncclComm_t* newcomm, int nranks, int nId, ncclUniqueId* commId, int myrank,
                                        int cudaDev, ncclConfig_t* config, const char funcName[]) {
  if (nId <= 0 || nId > nranks) {
    WARN("improper usage of ncclCommInitRank: nId = %d, nranks=%d", nId, nranks);
    return ncclInvalidArgument;
  }
  ncclResult_t res = ncclSuccess;
  const char* commIdEnv = NULL;
  ncclComm_t comm = NULL;
  struct ncclCommInitRankAsyncJob* job = NULL;
  uint32_t levelMask;
  // first call ncclInit, this will setup the environment
  NCCLCHECKGOTO(ncclInit(), res, fail);

  // An NCCL_DEBUG=ERROR level maps to a mask without the VERSION bit, so it stays silent here.
  levelMask = COMPILER_ATOMIC_LOAD(&ncclDebugLevelMask, std::memory_order_acquire);
  if ((levelMask & (1u << NCCL_LOG_INFO)) || ((levelMask & (1u << NCCL_LOG_VERSION)) && myrank == 0)) {
    static std::once_flag once;
    std::call_once(once, showVersion);
  }
  // Make sure the CUDA runtime is initialized.
  CUDACHECKGOTO(cudaFree(NULL), res, fail);

  NCCLCHECKGOTO(PtrCheck(newcomm, "CommInitRank", "newcomm"), res, fail);
  NCCLCHECKGOTO(PtrCheck(config, "CommInitRank", "config"), res, fail);
  NCCLCHECKGOTO(PtrCheck(commId, "CommInitRank", "commId"), res, fail);
  if (nranks < 1 || myrank < 0 || myrank >= nranks) {
    WARN("Invalid rank requested : %d/%d", myrank, nranks);
    res = ncclInvalidArgument;
    goto fail;
  }

  NCCLCHECKGOTO(ncclCalloc(&comm, 1), res, fail);
  NCCLCHECKGOTO(ncclCalloc(&comm->abortFlag, 1), res, fail);
  NCCLCHECKGOTO(ncclCudaHostCalloc(&comm->abortFlagDev, 1), res, fail);
  NCCLCHECKGOTO(ncclCalloc(&comm->abortFlagRefCount, 1), res, fail);
  comm->startMagic = comm->endMagic = NCCL_MAGIC; // Used to detect comm corruption.
  *comm->abortFlagRefCount = 1;
  for (int i = 0; i < ncclGroupTaskTypeNum; i++) {
    comm->groupNext[i] = reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID);
  }
  NCCLCHECKGOTO(ncclParseCommConfig(comm, config), res, fail);
  /* start with ncclInProgress and will be changed to ncclSuccess if init succeeds. */
  comm->initState = ncclInProgress;
  *newcomm = comm;

  NEW_NOTHROW_GOTO(job, ncclCommInitRankAsyncJob, res, fail);
  job->nId = nId;
  job->comm = comm;
  job->nranks = nranks;
  job->myrank = myrank;
  job->cudaDev = cudaDev;
  snprintf(job->funcName, NCCL_COMMINIT_FUNCNAME_LEN, "%s", funcName);
  // need to copy the commIds to allow async commInit and to avoid alignement issues when casting from
  // ncclUNiqueId and ncclBootstrapHandle
  // ncclUniqueIds and ncclBootstrapHandle don't have the same alignment requirements.
  // Therefore the array of Ids coming from the user might not be properly aligned to be cast into a
  // ncclBootstrapHandle
  // copying into allocated memory guarantees that the memory is properly aligned for any objects, removing that issue
  NCCLCHECKGOTO(ncclCalloc(&job->commId, nId), res, fail);
  memcpy(job->commId, commId, nId * NCCL_UNIQUE_ID_BYTES);

  commIdEnv = ncclGetEnv("NCCL_COMM_ID");
  if (commIdEnv && myrank == 0) {
    INFO(NCCL_ENV, "NCCL_COMM_ID set by environment to %s", commIdEnv);
    if (nId > 1) {
      INFO(NCCL_INIT | NCCL_ENV, "NCCL_COMM_ID cannot be used with more than one ncclUniqueId");
      job->nId = 1;
    }
    // start the bootstrap root before bootstrapping, use only the first handle
    NCCLCHECKGOTO(bootstrapCreateRoot((struct ncclBootstrapHandle*)&job->commId[0], true), res, fail);
  }
  if (ncclParamEnqueueRearchEnable()) {
    res = ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, ncclCommInitRankFunc, childCommCleanupJob, comm);
    job = NULL;  // enqueue owns and destroys the job on both success and failure
    NCCLCHECKGOTO(res, res, fail);
  } else {
    res = ncclAsyncLaunch((struct ncclAsyncJob*)job, ncclCommInitRankFunc, NULL, childCommCleanupJob, comm);
    job = NULL;  // launch owns and destroys the job on both success and failure
    NCCLCHECKGOTO(res, res, fail);
  }

exit:
  // for loggin only, not ready for replaying
  // !recording at sink
  NCCLCHECK(Recorder::instance().record(rrCommInitDev, nranks, myrank, commId, comm, cudaDev));
  return ncclGroupErrCheck(res);
fail:
  if (job) childCommCleanupJob(job);
  if (comm) {
    free(comm->abortFlag);
    if (comm->abortFlagDev) (void)ncclCudaHostFree((void*)comm->abortFlagDev);
    free(comm->abortFlagRefCount);
    free((void*)comm->config.netName);
    free(comm);
  }
  if (newcomm) *newcomm = NULL;
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommInitRank, ncclComm_t* newcomm, int nranks, ncclUniqueId commId, int myrank);
ncclResult_t ncclCommInitRank_impl(ncclComm_t* newcomm, int nranks, ncclUniqueId commId, int myrank) {
  ncclResult_t ret = ncclSuccess;
  NCCLCHECK(Recorder::instance().record(rrCommInitRank, nranks, myrank, &commId));
  NCCLCHECK(ncclInitEnv());
  NVTX3_RANGE(NcclNvtxParamsCommInitRank)
  // Load the CUDA driver and dlsym hooks (can fail on old drivers)
  rocmLibraryInit();

  int cudaDev;
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  CUDACHECK(cudaGetDevice(&cudaDev));

  NCCLCHECK(ncclGroupStartInternal());

  NCCLCHECKGOTO(ncclCommInitRankDev(newcomm, nranks, 1, &commId, myrank, cudaDev, &config, __func__), ret, fail);

  NVTX3_RANGE_ADD_PAYLOAD(CommInitRank, NcclNvtxParamsCommInitRankSchema,
                          NVTX3_PAYLOAD((*newcomm)->commHash, nranks, myrank, cudaDev));

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommInitAll, ncclComm_t* comms, int ndev, const int* devlist);
ncclResult_t ncclCommInitAll_impl(ncclComm_t* comms, int ndev, const int* devlist) {
  Recorder::instance().record(comms, ndev, devlist);
  ncclResult_t ret = ncclSuccess;
  int totalnDev;
  int* gpuFlags = NULL;
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  int oldDev = 0;

  NVTX3_RANGE(NcclNvtxParamsCommInitAll);

  // Load the CUDA driver and dlsym hooks (can fail on old drivers)
  rocmLibraryInit();

  CUDACHECK(cudaGetDevice(&oldDev));
  NCCLCHECKGOTO(PtrCheck(comms, "CommInitAll", "comms"), ret, fail);
  if (ndev <= 0) {
    WARN("Invalid device count requested : %d", ndev);
    ret = ncclInvalidArgument;
    goto fail;
  }

  CUDACHECKGOTO(cudaGetDeviceCount(&totalnDev), ret, fail);
  if (devlist) {
    NCCLCHECKGOTO(ncclCalloc(&gpuFlags, totalnDev), ret, fail);
    for (int i = 0; i < ndev; ++i) {
      /* invalid device check. */
      if (devlist[i] < 0 || devlist[i] >= totalnDev) {
        WARN("Invalid device %d (totalnDev=%d)", devlist[i], totalnDev);
        ret = ncclInvalidArgument;
        goto fail;
      }

      /* duplicate device check. */
      if (ncclParamMultiRankGpuEnable() == 0 && gpuFlags[devlist[i]] != 0) {
        ret = ncclInvalidUsage;
        goto fail;
      }

      gpuFlags[devlist[i]] = 1;
    }
    free(gpuFlags);
    gpuFlags = nullptr;
  } else if (ndev > totalnDev) {
    /* [RCCL] without a devlist, rank i uses device i. */
    WARN("Invalid device count requested : %d (totalnDev=%d)", ndev, totalnDev);
    ret = ncclInvalidArgument;
    goto fail;
  }

  ncclUniqueId uniqueId;
  NCCLCHECKGOTO(ncclGetUniqueId(&uniqueId), ret, fail);
  NCCLCHECKGOTO(ncclGroupStartInternal(), ret, fail);
  for (int i = 0; i < ndev; i++) {
    // Ignore return codes .. we need to call ncclGroupEnd to clean up anyway
    int dev = devlist ? devlist[i] : i;
    CUDACHECKGOTO(cudaSetDevice(dev), ret, endGroup);
    ncclCommInitRankDev(comms + i, ndev, 1, &uniqueId, i, dev, &config, __func__);
  }
endGroup:
  if (ret != ncclSuccess) {
    // [RCCL] Record the error so the group end drops the queued init jobs and the thread's group is closed.
    ncclGroupErrCheck(ret);
    (void)ncclGroupEndInternal();
    goto fail;
  }
  NCCLCHECKGOTO(ncclGroupEndInternal(), ret, fail);

  NVTX3_RANGE_ADD_PAYLOAD(CommInitAll, NcclNvtxParamsCommInitAllSchema, NVTX3_PAYLOAD(comms[0]->commHash, ndev));

exit:
  (void)cudaSetDevice(oldDev);
  free(gpuFlags);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCommSetAsyncError(ncclComm_t comm, ncclResult_t nextState) {
  if (nextState < 0 || nextState >= ncclNumResults || comm == NULL) {
    WARN("ncclCommSetAsyncError: error comm %p sets state %d", comm, nextState);
    return ncclInvalidArgument;
  }

  COMPILER_ATOMIC_STORE(&comm->asyncResult, nextState, std::memory_order_release);
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommInitRankConfig, ncclComm_t* comm, int nranks, ncclUniqueId commId, int myrank,
         ncclConfig_t* config);
ncclResult_t ncclCommInitRankConfig_impl(ncclComm_t* newcomm, int nranks, ncclUniqueId commId, int myrank,
                                         ncclConfig_t* config) {
  Recorder::instance().record(rrCommInitRankConfig, nranks, myrank, &commId, config);
  int cudaDev;
  ncclResult_t ret = ncclSuccess;
  ncclConfig_t internalConfig = NCCL_CONFIG_INITIALIZER;
  ncclConfig_t* internalConfigPtr = NULL;

  NCCLCHECK(ncclInitEnv());
  NVTX3_RANGE(NcclNvtxParamsCommInitRankConfig);

  NCCLCHECK(ncclGroupStartInternal());

  rocmLibraryInit();
  CUDACHECK(cudaGetDevice(&cudaDev));

  if (config == NULL) internalConfigPtr = &internalConfig;
  else internalConfigPtr = config;
  NCCLCHECKGOTO(ncclCommInitRankDev(newcomm, nranks, 1, &commId, myrank, cudaDev, internalConfigPtr, __func__), ret,
                fail);

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (newcomm && *newcomm) {
    if (!(*newcomm)->config.blocking) {
      (void)ncclCommGetAsyncError(*newcomm, &ret);
    }
    NVTX3_RANGE_ADD_PAYLOAD(CommInitRankConfig, NcclNvtxParamsCommInitRankSchema,
                            NVTX3_PAYLOAD((*newcomm)->commHash, nranks, myrank, cudaDev));
  }
  return ret;
fail:
  if (newcomm && *newcomm && !(*newcomm)->config.blocking) (void)ncclCommSetAsyncError(*newcomm, ret);
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommInitRankScalable, ncclComm_t* newcomm, int nranks, int myrank, int nId,
         ncclUniqueId* commId, ncclConfig_t* config);
ncclResult_t ncclCommInitRankScalable(ncclComm_t* newcomm, int nranks, int myrank, int nId, ncclUniqueId* commId,
                                      ncclConfig_t* config) {
  NCCLCHECK(ncclInitEnv());
  NVTX3_RANGE(NcclNvtxParamsCommInitRankScalable);

  int cudaDev;
  ncclResult_t ret = ncclSuccess;
  ncclConfig_t internalConfig = NCCL_CONFIG_INITIALIZER;
  ncclConfig_t* internalConfigPtr = NULL;
  NCCLCHECK(ncclGroupStartInternal());

  rocmLibraryInit();
  CUDACHECK(cudaGetDevice(&cudaDev));

  if (config == NULL) internalConfigPtr = &internalConfig;
  else internalConfigPtr = config;
  NCCLCHECKGOTO(ncclCommInitRankDev(newcomm, nranks, nId, commId, myrank, cudaDev, internalConfigPtr, __func__), ret,
                fail);

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (newcomm && *newcomm) {
    if (!(*newcomm)->config.blocking) {
      (void)ncclCommGetAsyncError(*newcomm, &ret);
    }
    NVTX3_RANGE_ADD_PAYLOAD(CommInitRankScalable, NcclNvtxParamsCommInitRankSchema,
                            NVTX3_PAYLOAD((*newcomm)->commHash, nranks, myrank, cudaDev));
  }
  return ret;
fail:
  if (newcomm && *newcomm && !(*newcomm)->config.blocking) (void)ncclCommSetAsyncError(*newcomm, ret);
  goto exit;
}

static ncclResult_t commDestroySync(struct ncclAsyncJob* job_) {
  struct ncclCommFinalizeAsyncJob* job = (struct ncclCommFinalizeAsyncJob*)job_;
  ncclComm_t comm = job->comm;
  ncclResult_t ret = ncclSuccess;
  ncclResult_t proxyStopResult = ncclSuccess;

  // [RCCL] Wait for the init-time RAS diagnostics; an abort skips the wait or ends it.
  if (!COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) ncclRasCommWaitDiagnostics(comm);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  NCCLCHECKGOTO(latency_profiler::collTraceDestroy(comm), ret, fail);
  TRACE(NCCL_DESTROY, "Destroying comm %p rank %d abortFlag %d asyncResult %d", comm, comm->rank,
        (int)COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire), comm->asyncResult);

  if (comm->initState == ncclSuccess) {
    if ((ret = ncclStrongStreamSynchronize(&comm->sharedRes->hostStream)) != ncclSuccess) {
      INFO(NCCL_DESTROY, "commDestroySync: comm 0x%" PRIx64 " rank %d sync hostStream error %d", comm->commHash,
           comm->rank, ret);
    }
    if ((ret = ncclStrongStreamSynchronize(&comm->sharedRes->deviceStream)) != ncclSuccess) {
      INFO(NCCL_DESTROY, "commDestroySync: comm 0x%" PRIx64 " rank %d sync deviceStream error %d", comm->commHash,
           comm->rank, ret);
    }
    // hostStream/deviceStream do not cover addon work on the user stream. With
    // RCCL_ADDON_DONE_EVENT_ORDERING=1, doneEvent (synced in DDA IPC teardown) does.
    // With =0 that record is skipped, so destroy/abort need a device-wide sync here.
    if (rcclParamAddonDoneEventOrdering() == 0) {
      cudaError_t syncErr = hipDeviceSynchronize();
      if (syncErr != cudaSuccess) {
        INFO(NCCL_DESTROY, "commDestroySync: comm 0x%" PRIx64 " rank %d device sync error %s", comm->commHash,
             comm->rank, cudaGetErrorString(syncErr));
        if (ret == ncclSuccess) ret = ncclUnhandledCudaError;
      }
    }
    // [RCCL] The fp8 ReduceScatter summed in float reads its scratch on the user's stream, which the syncs above do
    // not cover. Its launches always record doneEvent last (ForceDoneEventOrdering), so wait for it before commFree
    // releases the scratch. DIRECT_A2A's sum kernel and two-shot copies read directA2aScratch on the user's stream
    // the same way, and record (or fuse) doneEvent last whenever addon ordering is on; with ordering off the device
    // sync just above covers them. Not on abort: doneEvent also follows whatever the user queued before, which may
    // never finish, and an abort must not wait on the user's stream.
    if ((comm->fp8RsWidenScratch != nullptr || comm->directA2aScratch != nullptr) && comm->doneEvent != nullptr &&
        !COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) {
      cudaError_t syncErr = cudaEventSynchronize(comm->doneEvent);
      if (syncErr != cudaSuccess) {
        INFO(NCCL_DESTROY, "commDestroySync: comm 0x%" PRIx64 " rank %d doneEvent sync error %s", comm->commHash,
             comm->rank, cudaGetErrorString(syncErr));
        if (ret == ncclSuccess) ret = ncclUnhandledCudaError;
      }
    }

    int aborting = COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) != 0;
    if (aborting) {
      NCCLCHECKGOTO(ncclCommOrphanPersistentPlans(comm), ret, fail);
    }
    ncclResult_t pollRet = ncclCommPollEventCallbacks(comm, true);
    if (pollRet != ncclSuccess) {
      if (ret == ncclSuccess) ret = pollRet;
      if (!aborting) goto fail;
    }
    pollRet = ncclCommPollCallbacks(comm, false);
    if (pollRet != ncclSuccess) {
      if (ret == ncclSuccess) ret = pollRet;
      if (!aborting) goto fail;
    }
    // And keep polling until all graphs referencing us die.
    if (!aborting) {
      while (comm->localPersistentRefs != 0) {
        NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/true), ret, fail);
      }
    }
    if (comm->localPersistentRefs == 0) ncclCommDropPersistentPlanRefs(comm);
    while (!ncclIntruQueueEmpty(&comm->legacyRegCleanupQueue)) {
      struct ncclCommCallback* cb = ncclIntruQueueDequeue(&comm->legacyRegCleanupQueue);
      if (cb->fn(comm, cb) != ncclSuccess) {
        INFO(NCCL_DESTROY | NCCL_REG, "Legacy IPC cleanup callback failed for comm 0x%" PRIx64 " rank %d",
             comm->commHash, comm->rank);
      }
    }
    // Close imported DDA IPC mappings while commDestroySync is still running
    // concurrently for every local rank. The existing intranode barrier below
    // then guarantees all mappings are closed before serial commFree releases
    // any rank's exported allocations. Revoked comms close in commReclaim.
    ncclResult_t ddaCloseRet = ncclSuccess;
    NCCLCHECKIGNORE(ncclDdaIpcCommClosePeerMappings(comm), ddaCloseRet);
    if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) == 0) {
      // [RCCL] Finalize the host-hierarchical child comms with their parent: commFree then destroys them without
      // entering their host barriers, which ranks destroying finalized comms in different orders would never all reach.
      // Only this comm's own finalize, destroy or setup releases its children, so they stay valid here.
      ncclComm_t hierChildren[2];
      const int nHierChildren = rcclHostHierChildren(comm, hierChildren);
      for (int i = 0; i < nHierChildren; i++) {
        if (hierChildren[i]->finalizeCalled) continue;
        struct ncclCommFinalizeAsyncJob childJob;
        childJob.comm = hierChildren[i];
        const ncclResult_t childRet = commDestroySync((struct ncclAsyncJob*)&childJob);
        hierChildren[i]->finalizeCalled = true;
        if (childRet != ncclSuccess && ret == ncclSuccess) ret = childRet;
      }
      int* hostRanks;
      int hostRank = 0;
      int nHostRanks = 0;
      // Wait for all host-local ranks before stopping the proxy threads, to ensure that PXN connection establishment
      // can complete if some ranks were to try destroying the communicator early.  As an optimization, filter
      // comm->localRanks to the local host only, since on MNNVL systems it can include other hosts, while PXN is
      // strictly host-local.
      NCCLCHECKGOTO(ncclCalloc(&hostRanks, comm->localRanks), ret, fail);
      for (int i = 0; i < comm->localRanks; i++) {
        if (comm->peerInfo[comm->localRankToRank[i]].hostHash == comm->peerInfo[comm->rank].hostHash) {
          if (i == comm->localRank) hostRank = nHostRanks;
          hostRanks[nHostRanks++] = comm->localRankToRank[i];
        }
      }
      ncclResult_t barrierRet = ncclSuccess;
      NCCLCHECKIGNORE(bootstrapIntraNodeBarrier(comm->bootstrap, hostRanks, hostRank, nHostRanks, hostRanks[0]),
                      barrierRet);
      if (barrierRet != ncclSuccess) {
        INFO(NCCL_DESTROY, "comm 0x%" PRIx64 " rank %d intranode barrier error %d", comm->commHash, comm->rank,
             barrierRet);
        if (ret == ncclSuccess) ret = barrierRet;
      }
      free(hostRanks);
    }
  }

  proxyStopResult = ncclProxyStop(comm);
  if (proxyStopResult != ncclSuccess) {
    INFO(NCCL_DESTROY | NCCL_PROXY, "comm 0x%" PRIx64 " rank %d proxy stop error %d", comm->commHash, comm->rank,
         proxyStopResult);
    if (ret == ncclSuccess) ret = proxyStopResult;
  } else if (comm->finalizeCalled) {
    TRACE_CALL("ncclCommFinalize(%p)", comm);
    INFO(NCCL_DESTROY, "comm %p rank %d nranks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - Finalize COMPLETE", comm,
         comm->rank, comm->nRanks, comm->cudaDev, comm->busId, comm->commHash);
  }

exit:
  return ret;
fail:
  goto exit;
}

static ncclResult_t commCleanup(ncclComm_t comm) {
#ifdef USE_AMDSMI
  // This device's last reference frees its telemetry; the session's last device
  // stops the sampler. Guarded by the per-comm flag so a comm that never joined
  // (telemetry disabled, or an init that failed before acquiring) does not
  // unbalance the count.
  //
  // Ahead of everything else because teardown is expected to fail on abort, and
  // every step below can return early -- including the three before commFree, whose
  // only caller this is. Any of them bailing would leave the device in
  // telemetryDevices with the sampler polling a GPU whose comm is gone. This needs
  // only comm->nvmlDev, which commAlloc sets.
  //
  // A comm whose intraComm0 is NULL never reaches commReclaim's teardown at all, so
  // it never reaches here either; the atexit handler is the backstop for that case
  // and for any process that exits with comms still alive.
  if (comm->fabricTelemetryAcquired) {
    NCCLCHECK(amd_smi_fabricTelemetryRelease((uint32_t)comm->nvmlDev));
    comm->fabricTelemetryAcquired = false;
  }
#endif

  CUDACHECK(cudaSetDevice(comm->cudaDev));
  // Stop the counter monitor before freeing counter buffers.
  NCCLCHECK(ncclProgressCounterMonitorDestroy(comm));
  NCCLCHECK(ncclTuningFinalize(comm));
  NCCLCHECK(commFree(comm));

  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommFinalize, ncclComm_t comm);
ncclResult_t ncclCommFinalize_impl(ncclComm_t comm) {
  NCCLCHECK(Recorder::instance().record(rrCommFinalize, comm));
  NVTX3_RANGE(NcclNvtxParamsCommFinalize);

  ncclResult_t ret = ncclSuccess;
  struct ncclCommFinalizeAsyncJob* job = NULL;

  NCCLCHECK(ncclGroupStartInternal());
  if (comm == NULL) goto exit;

  INFO(NCCL_DESTROY, "comm %p rank %d nRanks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - Finalize START", comm,
       comm->rank, comm->nRanks, comm->cudaDev, comm->busId, comm->commHash);

  /* wait comm ready before finalize. */
  NCCLCHECKGOTO(ncclCommEnsureReady(comm), ret, fail);

  /* ncclCommFinalize is invalid on a revoked communicator. */
  if (comm->revokedFlag) {
    WARN("ncclCommFinalize: comm %p has been revoked; use ncclCommDestroy instead", comm);
    ret = ncclInvalidUsage;
    goto fail;
  }

  /* prevent double finalize. */
  if (comm->finalizeCalled) {
    ret = ncclInvalidArgument;
    goto fail;
  }

  /* launch async thread to finalize comm. */
  NEW_NOTHROW_GOTO(job, ncclCommFinalizeAsyncJob, ret, fail);
  job->comm = comm;
  if (ncclParamEnqueueRearchEnable()) {
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, commDestroySync, ncclCommFinalizeAsyncJobFree, comm),
                  ret, fail);
  } else {
    NCCLCHECKGOTO(ncclAsyncLaunch((struct ncclAsyncJob*)job, commDestroySync, nullptr, ncclCommFinalizeAsyncJobFree,
                                  comm),
                  ret, fail);
  }
  // Only once the job is queued; a rejected launch must leave the comm finalizable and destroyable.
  comm->finalizeCalled = true;

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (comm) {
    if (!comm->config.blocking && ret == ncclSuccess) {
      NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
    }
    NVTX3_RANGE_ADD_PAYLOAD(CommFinalize, NcclNvtxParamsCommFinalizeSchema, NVTX3_PAYLOAD(comm->commHash));
  }
  return ret;
fail:
  // Same rule as ncclEnqueueCheck: a synchronous ncclInvalidArgument does not become the async state.
  if (comm && !comm->config.blocking && ret != ncclInvalidArgument) (void)ncclCommSetAsyncError(comm, ret);
  goto exit;
}

static void persistentPlanReaper(ncclComm_t comm) {
  cudaError_t devErr = cudaSetDevice(comm->cudaDev);
  if (devErr != cudaSuccess) {
    WARN("persistentPlanReaper: comm %p rank %d cudaSetDevice(%d) failed", comm, comm->rank, comm->cudaDev);
  }
  while (comm->localPersistentRefs != 0) {
    ncclResult_t ret = ncclCommPollCallbacks(comm, /*waitSome=*/true);
    if (ret != ncclSuccess) {
      WARN("persistentPlanReaper: comm %p rank %d poll error %d", comm, comm->rank, ret);
    }
  }
  uint64_t commHash = comm->commHash;
  int rank = comm->rank;
  ncclCommDropPersistentPlanRefs(comm);
  ncclResult_t ret = ncclSuccess;
  NOWARN(ret = commCleanup(comm), NCCL_DESTROY);
  if (ret != ncclSuccess) {
    ATTN("cleanup comm 0x%" PRIx64 " rank %d failed in destroy/abort, error %d", commHash, rank, ret);
  }
}

static ncclResult_t commReclaim(struct ncclAsyncJob* job_) {
  struct ncclCommFinalizeAsyncJob* job = (struct ncclCommFinalizeAsyncJob*)job_;
  ncclComm_t comm = job->comm;
  ncclResult_t ret = ncclSuccess;

  if (comm->intraComm0 != NULL) {
    int curRankCnt;
    int curRank; /* Debug info */
    int intraRanks = comm->intraRanks;
    ncclComm_t intracomm0 = comm->intraComm0;
    int* finalizeRankCnt = &intracomm0->finalizeRankCnt;

    curRankCnt = COMPILER_ATOMIC_ADD_FETCH(finalizeRankCnt, 1, std::memory_order_acq_rel);
    if (curRankCnt == intraRanks) {
      ncclComm_t curIntraComm;
      ncclComm_t nextIntraComm = intracomm0;
      std::thread* intraThreads = nullptr;
      int nIntraThreads = 0;
      if (curRankCnt > 1) NEW_NOTHROW_GOTO(intraThreads, std::thread[curRankCnt - 1], ret, exit);

      /* this is the last call to ncclCommDestroy/Abort, we need to make sure all comms
       * in the process have been finalized before we free local resources. */
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        nextIntraComm = nextIntraComm->intraNext;

        if (curIntraComm->finalizeCalled == false) {
          // Launch commDestroySync for each rank on a separate thread so that they can complete the intranode barrier.
          auto lbd = [](ncclComm_t curIntraComm, int curRank) {
            struct ncclCommFinalizeAsyncJob job;
            ncclResult_t ret;
            job.comm = curIntraComm;
            // commDestroySync calls cudaSetDevice so we don't need to do it here.
            NOWARN(ret = commDestroySync((struct ncclAsyncJob*)&job), NCCL_DESTROY);
            if (ret != ncclSuccess) {
              ATTN("comm 0x%" PRIx64 " rank %d commDestroySync error %d", curIntraComm->commHash, curRank, ret);
            }
          };
          // Don't launch in the background if this is the last comm (takes care of 1 GPU/process as well).
          if (nextIntraComm) {
            STDTHREADCREATE_GOTO(intraThreads[nIntraThreads], lbd, ret, exit, curIntraComm, curRank);
            // Note: we can't do thread cleanup in case the above fails.  join() would hang (the already launched
            // threads are stuck waiting for their peers) and attempting to delete an active thread object triggers
            // process termination.
            nIntraThreads++;
          } else {
            lbd(curIntraComm, curRank);
          }
        } else if (curIntraComm->revokedFlag) {
          if ((ret = ncclCommOrphanPersistentPlans(curIntraComm)) != ncclSuccess) {
            WARN("commReclaim: reclaiming graph plans failed comm %p (rank = %d) error %d", curIntraComm, curRank,
                 ret);
          }
          if ((ret = ncclCommPollCallbacks(curIntraComm, /*waitSome=*/false)) != ncclSuccess) {
            WARN("commReclaim: polling graph callbacks failed comm %p (rank = %d) error %d", curIntraComm, curRank,
                 ret);
          }
          if (curIntraComm->localPersistentRefs == 0) ncclCommDropPersistentPlanRefs(curIntraComm);
          while (!ncclIntruQueueEmpty(&curIntraComm->legacyRegCleanupQueue)) {
            struct ncclCommCallback* cb = ncclIntruQueueDequeue(&curIntraComm->legacyRegCleanupQueue);
            if (cb->fn(curIntraComm, cb) != ncclSuccess) {
              WARN("commReclaim: legacy IPC cleanup callback failed comm %p (rank = %d) cb %p", curIntraComm, curRank,
                   cb);
            }
          }
          // Revoke skips commDestroySync, so close this rank's DDA IPC imports
          // here, before the serial commCleanup loop below frees any local rank's
          // exported allocations.
          ncclResult_t ddaCloseRet = ncclSuccess;
          NCCLCHECKIGNORE(ncclDdaIpcCommClosePeerMappings(curIntraComm), ddaCloseRet);
        }
      }
      for (int i = 0; i < nIntraThreads; i++) {
        intraThreads[i].join();
      }
      delete[] intraThreads;

      /* free local resources. */
      nextIntraComm = intracomm0;
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        uint64_t commHash = curIntraComm->commHash;
        nextIntraComm = nextIntraComm->intraNext;

        int deferCleanup = curIntraComm->localPersistentRefs != 0;
        if (deferCleanup) {
          std::thread reaperThread;
          try {
            reaperThread = std::thread(persistentPlanReaper, curIntraComm);
          } catch (const std::exception& e) {
            WARN("Thread creation failed: %s", e.what());
            ret = ncclSystemError;
            continue;
          }
          reaperThread.detach();
        } else {
          ncclCommDropPersistentPlanRefs(curIntraComm);
          NOWARN(ret = commCleanup(curIntraComm), NCCL_DESTROY);
          if (ret != ncclSuccess) {
            ATTN("cleanup comm 0x%" PRIx64 " rank %d failed in destroy/abort, error %d", commHash, curRank, ret);
          }
        }
      }
    }
  }
exit:
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommDestroy, ncclComm_t comm);
ncclResult_t ncclCommDestroy_impl(ncclComm_t comm) {
  NCCLCHECK(Recorder::instance().record(rrCommDestroy, comm));
  if (comm == NULL) {
    NCCL_NVTX3_FUNC_RANGE;
    return ncclSuccess;
  }
  INFO(NCCL_INIT, "Memory used = %ld", allocTracker[comm->cudaDev].totalAllocSize);

#ifdef ENABLE_ROCSHMEM
  if (comm->enableRocshmem) {
    rocshmem::rocshmem_free(comm->sourceRshmem);
    rocshmem::rocshmem_free(comm->destRshmem);
    // TODO: subcomm check
    rocshmem::rocshmem_team_t team;
    if (!ncclCommToRshmemTeam.empty()) {
      team = ncclCommToRshmemTeam[comm];
      rocshmem::rocshmem_team_destroy(team);
      ncclCommToRshmemTeam.erase(comm);
    }
    if (ncclCommToRshmemTeam.empty()) {
      rocshmem::rocshmem_finalize();
    }
  }
#endif

  int rank = comm->rank, nranks = comm->nRanks, cudaDev = comm->cudaDev;
  struct ncclCommFinalizeAsyncJob* job = NULL;
  ncclResult_t res = ncclSuccess;

  NVTX3_FUNC_WITH_PARAMS(CommDestroy, NcclNvtxParamsCommInitRank, NVTX3_PAYLOAD(comm->commHash, nranks, rank, cudaDev));

  INFO(NCCL_DESTROY, "comm %p rank %d nRanks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - Destroy START", comm, rank,
       nranks, cudaDev, comm->busId, comm->commHash);
  NCCLCHECK(ncclGroupStartInternal());
  // Try and prevent a double free of the comm struct (user error)
  if (comm->rank == -1 || comm->nRanks == -1 || comm->cudaDev == -1 || comm->busId == -1) {
    WARN("comm %p has already been destroyed", comm);
    return ncclInvalidArgument;
  }

  comm->destroyFlag = 1;
  /* init thread must be joined before we destroy the comm. */
  NCCLCHECK(ncclCommEnsureReady(comm));
  NEW_NOTHROW_GOTO(job, ncclCommFinalizeAsyncJob, res, fail);
  job->comm = comm;
  if (ncclParamEnqueueRearchEnable()) {
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, commReclaim, ncclCommFinalizeAsyncJobFree, comm), res,
                  fail);
  } else {
    NCCLCHECKGOTO(ncclAsyncLaunch((struct ncclAsyncJob*)job, commReclaim, nullptr, ncclCommFinalizeAsyncJobFree, comm),
                  res, fail);
  }

exit:
  ncclGroupErrCheck(res);
  NCCLCHECK(ncclGroupEndInternal());
  return res;
fail:
  goto exit;
}

// A child init can unlink childAbortFlag concurrently, so it is loaded once and only that snapshot is written.
// childAbortFlagDev can go stale, so it is written only while a child is linked.
static void setChildAbortFlags(ncclComm_t comm, uint32_t uval) {
  uint32_t* childAbortFlag = COMPILER_ATOMIC_LOAD(&comm->childAbortFlag, std::memory_order_acquire);
  if (childAbortFlag != nullptr) {
    COMPILER_ATOMIC_STORE(childAbortFlag, uval, std::memory_order_release);
    // Loaded once, like childAbortFlag: a failed child init can clear it between a null check and the store.
    uint32_t* childAbortFlagDev = COMPILER_ATOMIC_LOAD(&comm->childAbortFlagDev, std::memory_order_acquire);
    if (childAbortFlagDev != nullptr) {
      COMPILER_ATOMIC_STORE(childAbortFlagDev, uval, std::memory_order_release);
    }
  }
}

static ncclResult_t setCommAbortFlags(ncclComm_t comm, int value) {
  // Set abort flags
  uint32_t uval = static_cast<uint32_t>(value);
  setChildAbortFlags(comm, uval);
  if (comm->abortFlag != nullptr) COMPILER_ATOMIC_STORE(comm->abortFlag, uval, std::memory_order_release);
  if (comm->abortFlagDev != nullptr) COMPILER_ATOMIC_STORE(comm->abortFlagDev, uval, std::memory_order_release);
  ncclComm_t hierChildren[2];
  rcclHostHierLock(comm);
  const int nHierChildren = rcclHostHierChildren(comm, hierChildren);
  for (int i = 0; i < nHierChildren; i++) (void)setCommAbortFlags(hierChildren[i], value);
  rcclHostHierUnlock(comm);
  return ncclSuccess;
}

// The host-hierarchical children run uncaptured on the user stream, which no deviceStream sync waits for. Every such
// launch records the child's doneEvent, except an addon one with RCCL_ADDON_DONE_EVENT_ORDERING=0, so that case
// synchronizes the device instead. The children's abort flags must stay raised until this returns.
static ncclResult_t syncHostHierChildren(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  ncclComm_t hierChildren[2];
  rcclHostHierLock(comm);
  const int nHierChildren = rcclHostHierChildren(comm, hierChildren);
  if (nHierChildren > 0 && rcclParamAddonDoneEventOrdering() == 0) {
    int savedDev = -1;
    if (cudaGetDevice(&savedDev) != cudaSuccess || cudaSetDevice(comm->cudaDev) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
      ret = ncclUnhandledCudaError;
    }
    if (savedDev >= 0 && savedDev != comm->cudaDev) (void)cudaSetDevice(savedDev);
  } else {
    for (int i = 0; i < nHierChildren; i++) {
      if (hierChildren[i]->doneEvent != nullptr && cudaEventSynchronize(hierChildren[i]->doneEvent) != cudaSuccess) {
        ret = ncclUnhandledCudaError;
      }
    }
  }
  rcclHostHierUnlock(comm);
  return ret;
}

static ncclResult_t commRevokeAsync(struct ncclAsyncJob* job_) {
  struct ncclCommRevokeAsyncJob* job = (struct ncclCommRevokeAsyncJob*)job_;
  ncclComm_t comm = job->comm;
  ncclResult_t res = ncclSuccess;

  NCCLCHECKGOTO(PtrCheck(comm, "CommRevokeAsync", "comm"), res, exit);
  INFO(NCCL_DESTROY, "CommRevokeAsync START comm %p rank %d nRanks %d nNodes %d localRank %d cudaDev %d", comm,
       comm->rank, comm->nRanks, comm->nNodes, comm->localRank, comm->cudaDev);

  NCCLCHECKGOTO(ncclStrongStreamSynchronize(&comm->sharedRes->hostStream), res, exit);
  NCCLCHECKGOTO(ncclStrongStreamSynchronize(&comm->sharedRes->deviceStream), res, exit);
  NCCLCHECKGOTO(syncHostHierChildren(comm), res, exit);

  NCCLCHECKGOTO(ncclCommPollEventCallbacks(comm, /*waitSome=*/true), res, exit);
  NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/false), res, exit);

  {
    ncclResult_t _tmpret = ncclSuccess;
    if ((_tmpret = ncclProxyStop(comm)) != ncclSuccess) {
      INFO(NCCL_DESTROY | NCCL_PROXY, "comm 0x%" PRIx64 " rank %d proxy stop error %d", comm->commHash, comm->rank,
           _tmpret);
    }
    if (comm->proxyState && comm->proxyRefCountOld == 0) {
      if (comm->proxyState->thread.joinable()) {
        comm->proxyState->thread.join();
      }
      if (comm->proxyState->threadUDS.joinable()) {
        comm->proxyState->threadUDS.join();
      }
    }
  }

  if (comm->localPersistentRefs == 0) {
    NCCLCHECKGOTO(setCommAbortFlags(comm, 0), res, exit);
  } else {
    setChildAbortFlags(comm, 0u);
    COMPILER_ATOMIC_STORE(comm->abortFlag, 0u, std::memory_order_release);
  }

exit:
  (void)ncclCommSetAsyncError(comm, res);
  INFO(NCCL_DESTROY, "CommRevokeAsync END comm %p result %d", comm, res);
  return res;
}

NCCL_API(ncclResult_t, ncclCommRevoke, ncclComm_t comm, int revokeFlags);
ncclResult_t ncclCommRevoke_impl(ncclComm_t comm, int revokeFlags) {
  NCCLCHECK(Recorder::instance().record(rrOtherCall, comm));
  NVTX3_RANGE(NcclNvtxParamsCommRevoke);

  ncclResult_t ret = ncclSuccess;
  struct ncclCommRevokeAsyncJob* job = NULL;

  // For now only NCCL_REVOKE_DEFAULT (0) is supported
  if (revokeFlags != NCCL_REVOKE_DEFAULT) {
    return ncclInvalidArgument;
  }
  if (comm == NULL) {
    return ncclInvalidArgument;
  }
  // Disallow revoke if destroy/finalize in progress
  if (comm->destroyFlag || comm->finalizeCalled) {
    return ncclInvalidArgument;
  }
  // Disallow revoke if revoke in progress
  if (__atomic_load_n(&comm->revokedFlag, __ATOMIC_ACQUIRE)) {
    return ncclInvalidArgument;
  }
  INFO(NCCL_DESTROY, "comm %p rank %d nRanks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - Revoke START", comm,
       comm->rank, comm->nRanks, comm->cudaDev, comm->busId, comm->commHash);

  NCCLCHECK(ncclGroupStartInternal());

  // Abort in-flight kernels so commRevokeAsync's stream sync cannot deadlock.
  // finalizeCalled blocks commDestroySync in commReclaim (revoke handles cleanup).
  (void)setCommAbortFlags(comm, 1);
  COMPILER_ATOMIC_STORE(&comm->revokedFlag, 1u, std::memory_order_release);
  (void)ncclCommEnsureReady(comm);
  comm->finalizeCalled = true;

  NCCLCHECKGOTO(ncclCalloc(&job, 1), ret, fail);
  job->comm = comm;
  // RCCL: job is ncclCalloc'd, so the destructor must be free() rather than upstream's
  // ncclCommFinalizeAsyncJobFree() (which deletes a new'd job).
  if (ncclParamEnqueueRearchEnable()) {
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, commRevokeAsync, free, comm), ret, fail);
  } else {
    NCCLCHECKGOTO(ncclAsyncLaunch((struct ncclAsyncJob*)job, commRevokeAsync, NULL, free, comm), ret, fail);
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (comm && !comm->config.blocking) {
    NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
  }
  INFO(NCCL_DESTROY, "comm %p rank %d nRanks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - Revoke COMPLETE, result %d",
       comm, comm->rank, comm->nRanks, comm->cudaDev, comm->busId, comm->commHash, ret);
  return ret;
fail:
  if (comm && !comm->config.blocking) (void)ncclCommSetAsyncError(comm, ret);
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommAbort, ncclComm_t comm);
ncclResult_t ncclCommAbort_impl(ncclComm_t comm) {
  NCCLCHECK(Recorder::instance().record(rrCommAbort, comm));
  NVTX3_RANGE(NcclNvtxParamsCommAbort);

  if (comm == NULL) {
    return ncclSuccess;
  }

  INFO(NCCL_DESTROY, "comm %p rank %d nRanks %d cudaDev %d busId %lx commId 0x%" PRIx64 " - Abort START", comm,
       comm->rank, comm->nRanks, comm->cudaDev, comm->busId, comm->commHash);

  NCCLCHECK(ncclGroupStartInternal());
  // Ask anything that might still be running on the device to quit
  NCCLCHECK(setCommAbortFlags(comm, 1));
  comm->destroyFlag = 1;
  /* init thread must be joined before we destroy the comm,
   * and we should ignore the init error here. */
  (void)ncclCommEnsureReady(comm);

  // once the comm is ready, we can access ranks etc
  int rank = comm->rank, nranks = comm->nRanks, cudaDev = comm->cudaDev;
  struct ncclCommFinalizeAsyncJob* job = NULL;
  ncclResult_t res = ncclSuccess;

  NVTX3_RANGE_ADD_PAYLOAD(CommAbort, NcclNvtxParamsCommInitRankSchema,
                          NVTX3_PAYLOAD(comm->commHash, nranks, rank, cudaDev));

  TRACE(NCCL_INIT, "comm %p rank %d nRanks %d cudaDev %d busId %lx", comm, rank, nranks, cudaDev, comm->busId);

  NEW_NOTHROW_GOTO(job, ncclCommFinalizeAsyncJob, res, fail);
  job->comm = comm;
  if (ncclParamEnqueueRearchEnable()) {
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, commReclaim, ncclCommFinalizeAsyncJobFree, comm), res,
                  fail);
  } else {
    NCCLCHECKGOTO(ncclAsyncLaunch((struct ncclAsyncJob*)job, commReclaim, nullptr, ncclCommFinalizeAsyncJobFree, comm),
                  res, fail);
  }

exit:
  ncclGroupErrCheck(res);
  NCCLCHECK(ncclGroupEndInternal());
  return res;
fail:
  goto exit;
}

// initializing a child communicator (for both split and shrink)
static ncclResult_t ncclCommInitChildComm(ncclComm_t comm, ncclComm_t* newcomm, bool isShrink, int flags, int color,
                                          int key, int* excludeRanksList, int excludeRanksCount, ncclConfig_t* config,
                                          const char* caller) {
  struct ncclCommInitRankAsyncJob* job = NULL;
  struct ncclComm* childComm = NCCL_COMM_NULL;
  ncclResult_t res = ncclSuccess;

  int oldDev;
  /* *newcomm should be NCCL_COMM_NULL until comm split fully complete. */
  if (newcomm) *newcomm = NCCL_COMM_NULL;
  CUDACHECK(cudaGetDevice(&oldDev));
  NCCLCHECKGOTO(PtrCheck(newcomm, caller, "newcomm"), res, exit);
  NCCLCHECKGOTO(CommCheck(comm, caller, "comm"), res, exit);
  NCCLCHECKGOTO(ncclCommEnsureReady(comm), res, exit);
  if (isShrink) {
    NCCLCHECKGOTO(PtrCheck(excludeRanksList, caller, "excludeRanksList"), res, exit);
    NCCLCHECKGOTO(excludeRanksCount > 0 ? ncclSuccess : ncclInvalidArgument, res, exit);
    // excludeRanksList may not be sorted, need to sort it
    qsort(excludeRanksList, excludeRanksCount, sizeof(int), compareInts);
    if (bsearch(&comm->rank, excludeRanksList, excludeRanksCount, sizeof(int), compareInts) != NULL) {
      WARN("excludeRanksList is invalid: Must not exclude self (rank %d)", comm->rank);
      res = ncclInvalidArgument;
      goto exit;
    }
    for (int i = 0; i < excludeRanksCount; i++) {
      if (excludeRanksList[i] < 0 || excludeRanksList[i] >= comm->nRanks) {
        WARN("excludeRanksList is invalid: Rank %d is out-of-bounds", excludeRanksList[i]);
        res = ncclInvalidArgument;
        goto exit;
      }
      if (i > 0 && excludeRanksList[i] == excludeRanksList[i - 1]) {
        WARN("excludeRanksList is invalid: Rank %d is listed more than once", excludeRanksList[i]);
        res = ncclInvalidArgument;
        goto exit;
      }
    }
  }
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), res, exit);

  if (!isShrink && color == NCCL_SPLIT_NOCOLOR) {
    INFO(NCCL_INIT, "Rank %d has color with NCCL_SPLIT_NOCOLOR, not creating a new communicator", comm->rank);
  } else {
    NCCLCHECKGOTO(ncclCalloc(&childComm, 1), res, fail);
    childComm->startMagic = childComm->endMagic = NCCL_MAGIC;
    for (int i = 0; i < ncclGroupTaskTypeNum; i++) {
      childComm->groupNext[i] = reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID);
    }

    // Set the shareResource field, this is used throughout the init and must be reset every time.
    // If we shrink, we only reuse resources if we shrink in the default mode
    comm->shareResources =
      isShrink ? (!(flags & NCCL_SHRINK_ABORT) && comm->config.shrinkShare) : comm->config.splitShare;
    if (__atomic_load_n(&comm->revokedFlag, __ATOMIC_ACQUIRE)) {
      comm->shareResources = false;
    }
    if (comm->shareResources) {
      childComm->abortFlag = comm->abortFlag;
      childComm->abortFlagDev = comm->abortFlagDev;
      childComm->abortFlagRefCount = comm->abortFlagRefCount;
      comm->childAbortFlag = NULL;
      ncclAtomicRefCountIncrement(comm->abortFlagRefCount);
    } else {
      NCCLCHECKGOTO(ncclCalloc(&childComm->abortFlag, 1), res, fail);
      NCCLCHECKGOTO(ncclCudaHostCalloc(&childComm->abortFlagDev, 1), res, fail);
      NCCLCHECKGOTO(ncclCalloc(&childComm->abortFlagRefCount, 1), res, fail);
      /* temporarily used to abort everything during child comm init. */
      comm->childAbortFlagDev = childComm->abortFlagDev;
      COMPILER_ATOMIC_STORE(&comm->childAbortFlag, childComm->abortFlag, std::memory_order_release);
      *childComm->abortFlagRefCount = 1;
    }
    if (config == NULL) {
      NCCLCHECKGOTO(copyCommConfig(childComm, comm), res, fail);
    } else {
      NCCLCHECKGOTO(ncclParseCommConfig(childComm, config), res, fail);
    }

    /* start with ncclInProgress and will be changed to ncclSuccess if init succeeds. */
    childComm->initState = ncclInProgress;
  }

  NEW_NOTHROW_GOTO(job, ncclCommInitRankAsyncJob, res, fail);
  job->comm = childComm;
  job->newcomm = newcomm;
  job->parent = comm;
  job->color = color;
  job->key = key;
  if (excludeRanksList) {
    // need to copy the list of ranks to exclude because the job is async
    job->excludeRanksCount = excludeRanksCount;
    NCCLCHECKGOTO(ncclCalloc(&job->excludeRanksList, excludeRanksCount), res, fail);
    memcpy(job->excludeRanksList, excludeRanksList, excludeRanksCount * sizeof(int));
  } else {
    // each split has to lead to a unique comm, so increment the childCount
    job->childCount = ++comm->childCount;
    job->excludeRanksList = NULL;
  }
  job->cudaDev = comm->cudaDev;
  snprintf(job->funcName, NCCL_COMMINIT_FUNCNAME_LEN, "%s", caller);
  if (ncclParamEnqueueRearchEnable()) {
    res = ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, ncclCommInitRankFunc, childCommCleanupJob, comm);
    job = NULL;  // enqueue owns and destroys the job on both success and failure
    NCCLCHECKGOTO(res, res, fail);
  } else {
    res = ncclAsyncLaunch((struct ncclAsyncJob*)job, ncclCommInitRankFunc, /*undo=*/nullptr,
                          /*destructor=*/childCommCleanupJob, comm);
    job = NULL;  // launch owns and destroys the job on both success and failure
    NCCLCHECKGOTO(res, res, fail);
  }

exit:
  // for loggin only, not ready for replaying
  // TODO: further integrate overloaded record header
  // !recording at sink
  Recorder::instance().record(rrCommSplit, color, key, (ncclUniqueId*)comm, config,
                              newcomm ? *newcomm : NCCL_COMM_NULL);
  (void)cudaSetDevice(oldDev);
  return res;
fail:
  if (job) childCommCleanupJob(job);
  if (childComm) {
    if (comm->shareResources) {
      // Abort flags are shared with (owned by) the parent; do not free them here.
      // Drop the reference taken on the parent's abort flags so the parent can free them at destroy time.
      if (childComm->abortFlagRefCount) (void)ncclAtomicRefCountDecrement(childComm->abortFlagRefCount);
    } else {
      // Child owns these abort flags. Unlink the parent from the flags freed below, but not from another
      // child's: the parent's childAbortFlag/childAbortFlagDev back-pointers may alias this child's flags
      // (set during init), and a later destroy/abort/revoke/shrink of the parent would use them after free.
      if (childComm->abortFlag != nullptr &&
          COMPILER_ATOMIC_LOAD(&comm->childAbortFlag, std::memory_order_acquire) == childComm->abortFlag) {
        COMPILER_ATOMIC_STORE(&comm->childAbortFlag, static_cast<uint32_t*>(nullptr), std::memory_order_release);
        COMPILER_ATOMIC_STORE(&comm->childAbortFlagDev, static_cast<uint32_t*>(nullptr), std::memory_order_release);
      }
      if (childComm->abortFlag) free(childComm->abortFlag);
      if (childComm->abortFlagDev) ncclCudaHostFree(childComm->abortFlagDev);
      if (childComm->abortFlagRefCount) free(childComm->abortFlagRefCount);
    }
    free((void*)childComm->config.netName);
    free(childComm);
  }
  if (newcomm) *newcomm = NULL;
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommShrink, ncclComm_t comm, int* excludeRanksList, int excludeRanksCount,
         ncclComm_t* newcomm, ncclConfig_t* config, int shrinkFlags);
ncclResult_t ncclCommShrink_impl(ncclComm_t comm, int* excludeRanksList, int excludeRanksCount, ncclComm_t* newcomm,
                                 ncclConfig_t* config, int shrinkFlags) {
  NVTX3_RANGE(NcclNvtxParamsCommShrink)
  ncclResult_t res = ncclSuccess;
  NCCLCHECK(ncclGroupStartInternal());
  // Handle error mode by setting abort flags and waiting for kernels to complete and unset the flags
  // to avoid bootstrap issues
  if (shrinkFlags & NCCL_SHRINK_ABORT) {
    // [RCCL] Disable DDA on the parent comm; see ncclComm::ddaDisabledAfterAbort.
    comm->ddaDisabledAfterAbort = true;
    // The abort below also reaches the host-hierarchical child comms, which pick their own algorithms.
    ncclComm_t hierChildren[2];
    const int nHierChildren = rcclHostHierChildren(comm, hierChildren);
    for (int i = 0; i < nHierChildren; i++) hierChildren[i]->ddaDisabledAfterAbort = true;
    NCCLCHECKGOTO(setCommAbortFlags(comm, 1), res, exit);
    NCCLCHECKGOTO(ncclStrongStreamSynchronize(&comm->sharedRes->deviceStream), res, exit);
    NCCLCHECKGOTO(syncHostHierChildren(comm), res, exit);
    if (__atomic_load_n(&comm->revokedFlag, __ATOMIC_ACQUIRE) && comm->localPersistentRefs != 0) {
      setChildAbortFlags(comm, 0u);
      COMPILER_ATOMIC_STORE(comm->abortFlag, 0u, std::memory_order_release);
    } else {
      NCCLCHECKGOTO(setCommAbortFlags(comm, 0), res, exit);
    }
  }
  NCCLCHECKGOTO(ncclCommInitChildComm(comm, newcomm, /*isShrink=*/true, shrinkFlags, /*color=*/0, /*key=*/comm->rank,
                                      excludeRanksList, excludeRanksCount, config, __func__),
                res, exit);

exit:
  (void)ncclGroupErrCheck(res);
  NCCLCHECK(ncclGroupEndInternal());

  if (newcomm && *newcomm) {
    NVTX3_RANGE_ADD_PAYLOAD(CommShrink, NcclNvtxParamsCommShrinkSchema,
                            NVTX3_PAYLOAD(comm->commHash, comm->nRanks, comm->rank, comm->cudaDev, excludeRanksCount));
  }

  return res;
}

NCCL_API(ncclResult_t, ncclCommGetUniqueId, ncclComm_t comm, ncclUniqueId* uniqueId);
ncclResult_t ncclCommGetUniqueId_impl(ncclComm_t comm, ncclUniqueId* uniqueId) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));
  NCCLCHECK(PtrCheck(uniqueId, "CommGetUniqueId", "uniqueId"));

  struct ncclBootstrapHandle growHandle;
  NCCLCHECK(bootstrapGetUniqueId(&growHandle, comm));

  // Broadcast the grow handle to boundary ranks (rank 0 and N-1)
  NCCLCHECK(bcastGrowHandle(&growHandle, comm, /*isRoot=*/true));

  memset(uniqueId, 0, sizeof(ncclUniqueId));
  memcpy(uniqueId, &growHandle, sizeof(growHandle));
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommGrow, ncclComm_t comm, int nRanks, const ncclUniqueId* uniqueId, int rank,
         ncclComm_t* newcomm, ncclConfig_t* config);
ncclResult_t ncclCommGrow_impl(ncclComm_t comm, int nRanks, const ncclUniqueId* uniqueId, int rank, ncclComm_t* newcomm,
                               ncclConfig_t* config) {
  NVTX3_RANGE(NcclNvtxParamsCommGrow)

  if (newcomm == NULL) return ncclInvalidArgument;
  if (nRanks <= 0) {
    WARN("ncclCommGrow: total ranks must be positive, got %d", nRanks);
    return ncclInvalidArgument;
  }
  if (comm && nRanks <= comm->nRanks) {
    WARN("ncclCommGrow: total ranks %d is less than current ranks %d", nRanks, comm->nRanks);
    return ncclInvalidArgument;
  }

  ncclResult_t res = ncclSuccess;
  bool isExistingRank = (comm != NULL);
  struct ncclCommInitRankAsyncJob* job = NULL;
  ncclComm_t newComm = NULL;
  struct ncclBootstrapHandle recvHandle;
  ncclUniqueId recvId;

  *newcomm = NULL; // Initialize output parameter early in case of early errors

  NCCLCHECK(ncclGroupStartInternal());

  if (isExistingRank) {
    NCCLCHECKGOTO(CommCheck(comm, __func__, "comm"), res, exit);
    NCCLCHECKGOTO(ncclCommEnsureReady(comm), res, exit);
    if (rank != -1) {
      WARN("ncclCommGrow: existing ranks must pass rank=-1, got %d", rank);
      res = ncclInvalidArgument;
      goto exit;
    }

    // each grow/shrink/split has to lead to a unique comm->magic value, increment before using to be
    // consistent with ncclCommInitChildComm
    ++comm->childCount;

    uniqueId = NULL;
    // Only boundary ranks (0 and N-1) receive grow handle from coordinator
    if (comm->rank == 0 || comm->rank == comm->nRanks - 1) {
      NCCLCHECKGOTO(bcastGrowHandle(&recvHandle, comm, /*isRoot=*/false), res, exit);
      // verify the magic is the same as the one computed by the root
      if (recvHandle.magic != hashCombine(comm->magic, comm->childCount)) {
        WARN("ncclCommGrow: magic mismatch computed by the root, got %lx expected %lx", recvHandle.magic,
             hashCombine(comm->magic, comm->childCount));
        res = ncclInvalidArgument;
        goto exit;
      }
      // The handle is smaller than the id (static_assert in bootstrap.h), and the job copies
      // a whole id, so copy the handle into a zeroed id rather than casting its address.
      recvId = ncclUniqueId{};
      memcpy(&recvId, &recvHandle, sizeof(recvHandle));
      uniqueId = &recvId;
    }
  } else {
    // New ranks: validate parameters
    if (rank < 0) {
      WARN("ncclCommGrow: new ranks must pass valid rank >= 0, got %d", rank);
      res = ncclInvalidArgument;
      goto exit;
    }
    if (uniqueId == NULL) {
      WARN("ncclCommGrow: new ranks must pass non-NULL uniqueId");
      res = ncclInvalidArgument;
      goto exit;
    }
    if (rank >= nRanks) {
      WARN("ncclCommGrow: new rank %d exceeds total ranks %d", rank, nRanks);
      res = ncclInvalidArgument;
      goto exit;
    }

    // Initialize NCCL and CUDA for new ranks (same sequence as ncclCommInitRank)
    NCCLCHECKGOTO(ncclInitEnv(), res, exit); // Environment plugins
    // [RCCL] HIP doesn't use CUDA driver API loader; skip ncclCudaLibraryInit()
    NCCLCHECKGOTO(ncclInit(), res, exit); // Bootstrap network, CPU stack, GDR
    uint32_t levelMask = COMPILER_ATOMIC_LOAD(&ncclDebugLevelMask, std::memory_order_acquire);
    if ((levelMask & (1u << NCCL_LOG_INFO)) || ((levelMask & (1u << NCCL_LOG_VERSION)) && rank == 0)) {
      static std::once_flag once;
      std::call_once(once, showVersion); // Version display
    }
    CUDACHECKGOTO(cudaFree(NULL), res, exit); // CUDA runtime initialization
  }

  INFO(NCCL_INIT, "ncclCommGrow: %s rank creating new communicator with %d total ranks",
       isExistingRank ? "existing" : "new", nRanks);

  // All ranks allocate a NEW comm structure for the grown communicator
  NCCLCHECKGOTO(ncclCalloc(&newComm, 1), res, fail);
  newComm->startMagic = newComm->endMagic = NCCL_MAGIC;
  for (int i = 0; i < ncclGroupTaskTypeNum; i++) {
    newComm->groupNext[i] = reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID);
  }

  // All ranks allocate fresh resources for grown communicator
  NCCLCHECKGOTO(ncclCalloc(&newComm->abortFlag, 1), res, fail);
  NCCLCHECKGOTO(ncclCudaHostCalloc(&newComm->abortFlagDev, 1), res, fail);
  NCCLCHECKGOTO(ncclCalloc(&newComm->abortFlagRefCount, 1), res, fail);
  *newComm->abortFlagRefCount = 1;

  // Configure the new communicator
  if (isExistingRank && config == NULL) {
    NCCLCHECKGOTO(copyCommConfig(newComm, comm), res, fail);
  } else {
    NCCLCHECKGOTO(ncclParseCommConfig(newComm, config), res, fail);
  }

  newComm->initState = ncclInProgress;
  *newcomm = newComm;

  NEW_NOTHROW_GOTO(job, ncclCommInitRankAsyncJob, res, fail);
  job->nId = (uniqueId != NULL) ? 1 : 0;
  if (job->nId == 1) {
    NCCLCHECKGOTO(ncclCalloc(&job->commId, 1), res, fail);
  }
  snprintf(job->funcName, NCCL_COMMINIT_FUNCNAME_LEN, "ncclCommGrow");

  if (isExistingRank) {
    // Existing rank: new comm, parent is old comm
    job->parent = comm;
    job->cudaDev = comm->cudaDev;
    job->myrank = comm->rank; // Keep same rank in expanded comm
  } else {
    // New rank: new comm, no parent
    int device;
    CUDACHECKGOTO(cudaGetDevice(&device), res, fail);
    job->parent = NULL;
    job->cudaDev = device;
    job->myrank = rank;
  }

  // All ranks use the newly allocated comm
  job->comm = newComm;

  if (job->nId == 1) memcpy(job->commId, uniqueId, sizeof(ncclUniqueId));
  job->nranks = nRanks;
  job->newcomm = newcomm;
  job->isGrow = 1;
  job->color = 0;
  job->key = job->myrank;
  if (ncclParamEnqueueRearchEnable()) {
    res = ncclMgmtTaskEnqueue((struct ncclAsyncJob*)job, ncclCommInitRankFunc, childCommCleanupJob, newComm);
    job = NULL; // enqueue owns and destroys the job on both success and failure
    NCCLCHECKGOTO(res, res, fail);
  } else {
    res = ncclAsyncLaunch((struct ncclAsyncJob*)job, ncclCommInitRankFunc, NULL, childCommCleanupJob, newComm);
    job = NULL; // launch owns and destroys the job on both success and failure
    NCCLCHECKGOTO(res, res, fail);
  }

exit:
  if (*newcomm) {
    uint64_t parentHash = isExistingRank ? comm->commHash : 0;
    NVTX3_RANGE_ADD_PAYLOAD(CommGrow, NcclNvtxParamsCommGrowSchema,
                            NVTX3_PAYLOAD((*newcomm)->commHash, parentHash, nRanks, (*newcomm)->rank,
                                          (*newcomm)->cudaDev));
  }
  (void)ncclGroupErrCheck(res);
  NCCLCHECK(ncclGroupEndInternal());
  return res;

fail:
  if (job) childCommCleanupJob(job);
  // Clean up newly allocated comm on failure. Grow never shares abort flags with
  // the parent, so they are always this comm's own.
  if (newComm) {
    free(newComm->abortFlag);
    if (newComm->abortFlagDev) (void)ncclCudaHostFree((void*)newComm->abortFlagDev);
    free(newComm->abortFlagRefCount);
    free((void*)newComm->config.netName);
    free(newComm);
    if (newcomm) *newcomm = NULL;
  }
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommSplit, ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* config);
ncclResult_t ncclCommSplit_impl(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* config) {
  NVTX3_RANGE(NcclNvtxParamsCommSplit)

  ncclResult_t res = ncclSuccess;
  NCCLCHECK(ncclGroupStartInternal());
  NCCLCHECKGOTO(ncclCommInitChildComm(comm, newcomm, /*isShrink=*/false, /*shrink mode=*/NCCL_SHRINK_DEFAULT, color,
                                      key, NULL, 0, config, __func__),
                res, exit);

exit:
  (void)ncclGroupErrCheck(res);
  NCCLCHECK(ncclGroupEndInternal());

  if (newcomm && *newcomm) {
    NVTX3_RANGE_ADD_PAYLOAD(CommSplit, NcclNvtxParamsCommSplitSchema,
                            NVTX3_PAYLOAD((*newcomm)->commHash, comm->commHash, comm->nRanks, comm->rank, comm->cudaDev,
                                          color, key));
  }

  return res;
}

NCCL_API(const char*, ncclGetErrorString, ncclResult_t code);
const char* ncclGetErrorString_impl(ncclResult_t code) {
  Recorder::instance().record("GetErrorString");
  switch (code) {
  case ncclSuccess:
    return "no error";
  case ncclUnhandledCudaError:
    return "unhandled cuda error (run with NCCL_DEBUG=INFO for details)";
  case ncclSystemError:
    return "unhandled system error (run with NCCL_DEBUG=INFO for details)";
  case ncclInternalError:
    return "internal error - please report this issue to the NCCL developers";
  case ncclInvalidArgument:
    return "invalid argument (run with NCCL_DEBUG=WARN for details)";
  case ncclInvalidUsage:
    return "invalid usage (run with NCCL_DEBUG=WARN for details)";
  case ncclRemoteError:
    return "remote process exited or there was a network error";
  case ncclInProgress:
    return "NCCL operation in progress";
  case ncclTimeout:
    return "timeout";
  default:
    return "unknown result code";
  }
}

/* Returns a human-readable message of the last error that occurred.
 * comm is currently unused and can be set to NULL
 */
NCCL_API(const char*, ncclGetLastError, const ncclComm_t comm);
const char* ncclGetLastError_impl(ncclComm_t comm) {
  Recorder::instance().record("GetLastEror");
  return ncclLastError;
}

NCCL_API(ncclResult_t, ncclCommGetAsyncError, ncclComm_t comm, ncclResult_t* asyncError);
ncclResult_t ncclCommGetAsyncError_impl(ncclComm_t comm, ncclResult_t* asyncError) {
  Recorder::instance().record("GetAsyncError");
  NCCLCHECK(CommCheck(comm, "ncclGetAsyncError", "comm"));
  NCCLCHECK(PtrCheck(asyncError, "ncclGetAsyncError", "asyncError"));

  *asyncError = COMPILER_ATOMIC_LOAD(&comm->asyncResult, std::memory_order_acquire);
  if (*asyncError == ncclSuccess && comm->proxyState) {
    *asyncError = COMPILER_ATOMIC_LOAD(&comm->proxyState->asyncResult, std::memory_order_acquire);
  }

  /* Check gin status */
  if (*asyncError == ncclSuccess && comm->ginState.connected) {
    struct ncclGinState* ginState = &comm->ginState;
    // Gin progress thread status
    if (ginState->proxyThreadsCreated) {
      *asyncError = COMPILER_ATOMIC_LOAD(&comm->ginState.asyncResult, std::memory_order_acquire);
    }
    // Gin side errors, also works when we have no GIN progress thread.
    if (*asyncError == ncclSuccess) {
      bool ginError;
      NCCLCHECK(ncclGinQueryLastError(&comm->ginState, &ginError));
      if (ginError) {
        WARN("GIN Error detected");
        *asyncError = ncclRemoteError;
      }
    }
  }

  /* if there is linked group job, we should complete it. Claiming the link
   * atomically makes exactly one caller the owner of that reference: two
   * threads polling the same comm must not both reach ncclGroupJobComplete,
   * or one can destroy the job while the other is inside std::thread::join. */
  if (*asyncError == ncclSuccess) {
    struct ncclGroupJob* groupJob =
      COMPILER_ATOMIC_EXCHANGE(&comm->groupJob, static_cast<struct ncclGroupJob*>(nullptr), std::memory_order_acq_rel);
    if (groupJob) {
      NCCLCHECK(ncclGroupJobComplete(groupJob));
    }
  }
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommCount, const ncclComm_t comm, int* count);
ncclResult_t ncclCommCount_impl(const ncclComm_t comm, int* count) {
  Recorder::instance().record("CommCount");
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "CommCount", "comm"));
  NCCLCHECK(PtrCheck(count, "CommCount", "count"));

  /* init thread must be joined before we access the attributes of comm. */
  NCCLCHECK(ncclCommEnsureReady(comm));

  *count = comm->nRanks;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommCuDevice, const ncclComm_t comm, int* devid);
ncclResult_t ncclCommCuDevice_impl(const ncclComm_t comm, int* devid) {
  Recorder::instance().record("CuDevice");
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "CommCuDevice", "comm"));
  NCCLCHECK(PtrCheck(devid, "CommCuDevice", "devid"));

  NCCLCHECK(ncclCommEnsureReady(comm));

  *devid = comm->cudaDev;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommUserRank, const ncclComm_t comm, int* rank);
ncclResult_t ncclCommUserRank_impl(const ncclComm_t comm, int* rank) {
  Recorder::instance().record("CommUserRank");
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "CommUserRank", "comm"));
  NCCLCHECK(PtrCheck(rank, "CommUserRank", "rank"));

  NCCLCHECK(ncclCommEnsureReady(comm));

  *rank = comm->rank;
  return ncclSuccess;
}
