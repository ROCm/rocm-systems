/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifdef ENABLE_ROCSHMEM_GIN

/**
 * Built-in GIN plugin for the rocshmem GDA (QueuePair) backend.
 *
 * Follows upstream vtable pattern like GDAKI:
 * - connect() creates QPs and stores qpSet in collComm
 * - regMrSym(collComm) uses qpSet for IB MR registration
 * - createContext(collComm) sets up signals, counters, GPU context
 */

#include "gin/gin_host_rocshmem_gda.h"  // ginRocshmemInitCtx, SetInitContext
#include "comm.h"
#include "bootstrap.h"
#include "nccl_device/gin/rocshmem_gda/gin_rocshmem_device_host_common_gda.h"
#include "gin/gin_rocshmem_gda_factory.h"
#include "gin/gin_type_env.h"
#include "common_cast.h"  // IbCastInitDevices/IbCastDevs/IbCastGetPhysProperties
#include "capability_cast.h"  // IbCastCapProbeDevices/IbCastCapAtomicSupported
#include "param.h"
#include <hip/hip_runtime.h>
#include <mutex>
#include <string.h>

// RCCL env-var parameters for traffic class (defined in transport/net_ib/). NCCL_IB_TC is an
// ncclParam<int32_t> object since 2.32.6; NCCL_PARAM_VAL_AUTO (-1) is its unset value.
extern int64_t ncclParamGinIbTc();
USE_NCCL_PARAM(ncclParamIbTc, int32_t);

// Write-only signals (ncclGinRocshmemGdaGPUContext): 1 always, 0 never, -1 (default) on a NIC that cannot
// complete the loopback FETCH_ADD probe, where an RDMA atomic signal would never land.
RCCL_PARAM(GinGdaWriteOnly, "GIN_GDA_WRITE_ONLY", -1);

// collComm: per-connection state, returned by connect()
struct ginRocshmemGdaCollCtx {
  int nranks;
  int rank;
  struct ncclComm* comm;
  rocshmem_gin_qp_set_t qpSet;
  void** gpu_qp_ptrs;
  bool wantWriteOnly;  // this rank's NIC needs write-only signals; createContext agrees on it
};

// ginCtx: per-connection plugin state returned by createContext(). Holds one
// ncclGinRocshmemGdaGPUContext slot per logical context so AllContexts barriers
// do not alias the same signal stripe (AICOMRCCL-2339).
struct ginRocshmemGdaGinCtx {
  ncclNetDeviceHandle_v11_t* devHandle;
  ncclGinRocshmemGdaGPUContext* gpuCtxDev;
  ncclGinRocshmemGdaGPUContext* gpuCtxHost;
  int nRanks;
  int rank;
  int nContexts;
  int nSignals;
  int nCounters;
  bool hasError;
  uint64_t* signalsBase;
  uint64_t* countersBase;
  // One peer-rkey array for the whole signal MR; every logical context shares it
  // (the MR spans all stripes, so there is no per-context rkey offset).
  uint32_t* signalRkeysDev;
  void* signalMr;
  void* counterMr;
  rocshmem_gin_qp_set_t qpSet;  // borrowed from collComm, not owned
  // Write-only signals: per-context totals, locks and reset sums (stripes, like signalsBase).
  bool writeOnly;
  uint64_t* signalSentBase;
  uint32_t* signalLocksBase;
  uint64_t* signalBaseBase;
};

static void ginRocshmemGdaFreeGinCtx(ginRocshmemGdaGinCtx* ctx) {
  if (!ctx) return;
  if (ctx->signalSentBase) (void)hipFree(ctx->signalSentBase);
  if (ctx->signalLocksBase) (void)hipFree(ctx->signalLocksBase);
  if (ctx->signalBaseBase) (void)hipFree(ctx->signalBaseBase);
  if (ctx->signalMr) rocshmem_gin_dereg_mr(ctx->signalMr);
  if (ctx->counterMr) rocshmem_gin_dereg_mr(ctx->counterMr);
  if (ctx->gpuCtxHost) {
    for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
      if (ctx->gpuCtxHost[contextId].signal_raddrs) (void)hipFree(ctx->gpuCtxHost[contextId].signal_raddrs);
    }
  }
  if (ctx->signalRkeysDev) (void)hipFree(ctx->signalRkeysDev);
  if (ctx->signalsBase) (void)hipFree(ctx->signalsBase);
  if (ctx->countersBase) (void)hipFree(ctx->countersBase);
  if (ctx->gpuCtxDev) (void)hipFree(ctx->gpuCtxDev);
  delete[] ctx->gpuCtxHost;
  free(ctx->devHandle);
  delete ctx;
}

// Host-side memory handle
struct ginRocshmemGdaMemHandle {
  ncclGinRocshmemGdaMemHandle* devHandle;
  void* mr;
  uint32_t* rkeys_dev;
  uintptr_t* remote_vas_dev;
};

struct ginRocshmemGdaListenCtx {
  int dev;
};

// Bootstrap allgather wrapper
static int ginGdaBootstrapAllgather(void* ctx, void* buf, size_t perRankSize) {
  return (bootstrapAllGather(ctx, buf, perRankSize) == ncclSuccess) ? 0 : -1;
}

///////////////////////////////////////////////////////////////////////////////
// Vtable implementations
///////////////////////////////////////////////////////////////////////////////

// Maps each logical GIN device index to its physical IB-CAST device index.
#define GIN_GDA_MAX_DEVS MAX_IB_DEVS
static std::mutex ginGdaDevTableMutex;
static int ginGdaPhysDevIndex[GIN_GDA_MAX_DEVS];
static int ginGdaNDevs = -1;  // -1 = not yet built

// Match GIN-capable NIC names (from the factory) to their IB-CAST device index.
// Idempotent: builds only on first call. Returns the device count.
static int ginRocshmemGdaBuildDevTable() {
  std::lock_guard<std::mutex> lock(ginGdaDevTableMutex);
  if (ginGdaNDevs != -1) return ginGdaNDevs;

  int n = 0;
  char ginNames[GIN_GDA_MAX_DEVS][MAXNAMESIZE];
  int nGin = rocshmem_gin_list_devices(&ginNames[0][0], GIN_GDA_MAX_DEVS, MAXNAMESIZE);
  if (nGin > GIN_GDA_MAX_DEVS) nGin = GIN_GDA_MAX_DEVS;
  for (int g = 0; g < nGin && n < GIN_GDA_MAX_DEVS; g++) {
    for (int d = 0; d < IbCastNDevs; d++) {
      if (strncmp(ginNames[g], IbCastDevs[d].devName, MAXNAMESIZE) == 0) {
        ginGdaPhysDevIndex[n++] = d;
        break;
      }
    }
  }
  ginGdaNDevs = n;
  return n;
}

// Whether IB-CAST device physDev needs write-only signals (RCCL_GIN_GDA_WRITE_ONLY).
static bool ginRocshmemGdaNicNeedsWriteOnly(int physDev) {
  const int64_t mode = rcclParamGinGdaWriteOnly();
  if (mode >= 0) return mode != 0;
  return physDev >= 0 && physDev < IbCastNDevs && !IbCastCapAtomicSupported(&IbCastDevs[physDev]);
}

// Whether some GIN NIC needs write-only signals, so VA signals cannot be offered.
static bool ginRocshmemGdaAnyNicNeedsWriteOnly() {
  std::lock_guard<std::mutex> lock(ginGdaDevTableMutex);
  if (ginGdaNDevs < 0) return rcclParamGinGdaWriteOnly() == 1;
  for (int d = 0; d < ginGdaNDevs; d++) {
    if (ginRocshmemGdaNicNeedsWriteOnly(ginGdaPhysDevIndex[d])) return true;
  }
  return false;
}

static ncclResult_t ginRocshmemGdaInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  if (!ncclGinTypeEnabled(NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA, /*enabledByDefault=*/false)) return ncclInternalError;
  if (rocshmem_gin_probe_devices() <= 0) return ncclInternalError;
  // Populate the IB-CAST device table, then build the GIN-capable subset.
  if (IbCastInitDevices(logFunction, nullptr) != ncclSuccess) return ncclInternalError;
  if (ginRocshmemGdaBuildDevTable() <= 0) {
    IbCastFinalizeDevices();  // balance the ref before bailing
    return ncclInternalError;
  }
  // The FETCH_ADD probe picks write-only signals per NIC. It runs once per device (the IB-CAST net
  // plugin's init runs it too); a failed probe run leaves atomics assumed unsupported.
  if (rcclParamGinGdaWriteOnly() < 0 && IbCastCapProbeDevices() != ncclSuccess) {
    WARN("GIN rocshmem-gda: NIC capability probe failed; signals will be write-only");
  }
  // Allocate init context; bootstrap filled by ncclGinRocshmemSetInitContext
  struct ginRocshmemInitCtx* ictx = new ginRocshmemInitCtx{};
  *ctx = ictx;
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaDevices(int* ndev) {
  std::lock_guard<std::mutex> lock(ginGdaDevTableMutex);
  *ndev = ginGdaNDevs;
  return ncclSuccess;
}

// v14 GIN plugins expose GIN capability flags via getGinProperties. The rocshmem
// GDA backend uses IB atomics for signals (strong, VA-addressable); report both
// as supported (matches the behavior previously injected by the v13->v14 shim).
// Write-only signals keep one slot per sender, which a VA signal (one cell in a
// window) has no room for, so with them a VA signal traps on the device. VA
// signals are still reported: device communicators require them by default
// (NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER), and most never post one.
static ncclResult_t ginRocshmemGdaGetGinProperties(ncclGinProperties_t* ginProps) {
  ginProps->supportsStrongSignals = true;
  ginProps->supportsVASignals = true;
  ginProps->barrierOptions = NCCL_GIN_BARRIER_DEFAULT;
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaGetProperties(int dev, ncclNetProperties_v12_t* props) {
  int physDev;
  {
    std::lock_guard<std::mutex> lock(ginGdaDevTableMutex);
    if (dev < 0 || dev >= ginGdaNDevs) {
      WARN("GIN rocshmem-gda: requested properties for NIC %d, only %d GIN NICs enumerated", dev, ginGdaNDevs);
      return ncclInvalidUsage;
    }
    physDev = ginGdaPhysDevIndex[dev];
  }
  // Report the real per-NIC name + pciPath + topology rail/plane ids from the
  // IB-CAST table so the topology places one GIN node per NIC near its GPU.
  NCCLCHECK(IbCastGetPhysProperties(physDev, props));
  props->ptrSupport = NCCL_PTR_CUDA;
  props->netDeviceType = NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA;
  props->netDeviceVersion = NCCL_GIN_ROCSHMEM_VERSION;
  props->maxP2pBytes = 1ULL << 30;
  props->maxCollBytes = 1ULL << 30;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaListen(void* ctx, int dev, void* handle, void** listenComm) {
  auto* lctx = new ginRocshmemGdaListenCtx;
  lctx->dev = dev;
  *listenComm = lctx;
  memset(handle, 0, NCCL_NET_HANDLE_MAXSIZE);
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                          void** collComm, volatile uint32_t* /*abortFlag*/) {
  struct ginRocshmemInitCtx* ictx = (struct ginRocshmemInitCtx*)ctx;
  auto* cctx = new ginRocshmemGdaCollCtx{};
  cctx->nranks = nranks;
  cctx->rank = rank;
  cctx->comm = ictx->comm;

  // Resolve traffic class: NCCL_GIN_IB_TC > NCCL_IB_TC > host comm config > default 0.
  // The proxy path also has a device-communicator ginTrafficClass rung, but the GDA
  // backend creates its QPs here in connect(), before ginConfig.trafficClass is known
  // (it only reaches createContext()), so that rung cannot be honored on this path.
  int trafficClass = 0;
  if (ncclParamGinIbTc() != -1) {
    trafficClass = static_cast<int>(ncclParamGinIbTc());
  } else if (ncclParamIbTc() != -1) {
    trafficClass = static_cast<int>(ncclParamIbTc());
  } else if (cctx->comm->config.trafficClass != NCCL_CONFIG_UNDEF_INT) {
    trafficClass = cctx->comm->config.trafficClass;
  }

  // Use the device gin_host selected for THIS connection (listen's dev, one per
  // ginComm so multiple local NICs each get their own QP set). The GIN node's
  // net.dev is this backend's own device index, so resolve the NIC name through
  // our getProperties, not comm->ncclNet (a separate dev space).
  const char* preferredNic = nullptr;
  char preferredNicName[128] = {0};
  {
    int ginDev = listenComm ? ((ginRocshmemGdaListenCtx*)listenComm)->dev : -1;
    ncclNetProperties_t props;
    if (ginDev >= 0 && ginRocshmemGdaGetProperties(ginDev, &props) == ncclSuccess && props.name != nullptr) {
      snprintf(preferredNicName, sizeof(preferredNicName), "%s", props.name);
      preferredNic = preferredNicName;
      INFO(NCCL_INIT, "GIN rocshmem-gda: comm rank %d GIN NIC: %s (ginDev %d)",
           cctx->comm->rank, preferredNicName, ginDev);
    }
    // Without a chosen NIC, rocSHMEM picks one, so go by whether any NIC needs it.
    int physDev = -1;
    {
      std::lock_guard<std::mutex> lock(ginGdaDevTableMutex);
      if (ginDev >= 0 && ginDev < ginGdaNDevs) physDev = ginGdaPhysDevIndex[ginDev];
    }
    cctx->wantWriteOnly =
        physDev >= 0 ? ginRocshmemGdaNicNeedsWriteOnly(physDev) : ginRocshmemGdaAnyNicNeedsWriteOnly();
  }

  // Create QPs during connect (like GDAKI creates IB connections in connect)
  int rc = rocshmem_gin_create_qps(nranks, rank, ginGdaBootstrapAllgather, cctx->comm->bootstrap, trafficClass,
                                   preferredNic, &cctx->qpSet, &cctx->gpu_qp_ptrs);
  if (rc != 0) {
    WARN("GIN rocshmem-gda: failed to create QPs");
    delete cctx;
    return ncclSystemError;
  }

  INFO(NCCL_INIT, "GIN rocshmem-gda: QPs created (%d ranks, tc=%d)", nranks, trafficClass);
  *collComm = cctx;
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaCloseListen(void* listenComm) {
  delete (ginRocshmemGdaListenCtx*)listenComm;
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaCloseColl(void* collComm) {
  struct ginRocshmemGdaCollCtx* cctx = (struct ginRocshmemGdaCollCtx*)collComm;
  if (cctx) {
    if (cctx->qpSet) rocshmem_gin_destroy_qps(cctx->qpSet);
    delete cctx;
  }
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaFinalize(void* ctx) {
  delete (ginRocshmemInitCtx*)ctx;
  // Balance the IbCastInitDevices ref taken in init (refcounted; the shared IB-CAST
  // device table survives while the transport still holds a ref).
  IbCastFinalizeDevices();
  return ncclSuccess;
}

///////////////////////////////////////////////////////////////////////////////
// regMrSym: memory registration using QP set from collComm
///////////////////////////////////////////////////////////////////////////////

static ncclResult_t ginRocshmemGdaRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mrFlags,
                                           void** mhandle, void** ginHandle) {
  struct ginRocshmemGdaCollCtx* cctx = (struct ginRocshmemGdaCollCtx*)collComm;
  struct ginRocshmemGdaMemHandle* mh = NULL;

  NCCLCHECK(ncclCalloc(&mh, 1));

  if (hipMalloc(&mh->devHandle, sizeof(ncclGinRocshmemGdaMemHandle)) != hipSuccess) {
    free(mh);
    return ncclSystemError;
  }

  // Register buffer with QP set's PD. Remote atomics are required because a VA
  // signal is an RDMA atomic into a cell of this window.
  uint32_t lkey, rkey;
  if (rocshmem_gin_reg_mr_vmm(cctx->qpSet, data, size, /*atomic=*/1, &mh->mr, &lkey, &rkey) != 0) {
    WARN("GIN rocshmem-gda: MR registration failed for buffer %p size %zu", data, size);
    (void)hipFree(mh->devHandle);
    free(mh);
    return ncclSystemError;
  }

  INFO(NCCL_INIT, "GIN rocshmem-gda: registered addr=%p size=%zu lkey=0x%x rkey=0x%x", data, size, lkey, rkey);

  // Allgather rkeys and base VAs across all peers
  uint32_t* rkeys_buf = (uint32_t*)malloc(sizeof(uint32_t) * cctx->nranks);
  uintptr_t* vas_buf = (uintptr_t*)malloc(sizeof(uintptr_t) * cctx->nranks);
  rkeys_buf[cctx->rank] = rkey;
  vas_buf[cctx->rank] = (uintptr_t)data;

  bootstrapAllGather(cctx->comm->bootstrap, rkeys_buf, sizeof(uint32_t));
  bootstrapAllGather(cctx->comm->bootstrap, vas_buf, sizeof(uintptr_t));

  // Copy rkeys and VAs to GPU arrays
  if (hipMalloc(&mh->rkeys_dev, sizeof(uint32_t) * cctx->nranks) != hipSuccess ||
      hipMalloc(&mh->remote_vas_dev, sizeof(uintptr_t) * cctx->nranks) != hipSuccess) {
    free(rkeys_buf);
    free(vas_buf);
    rocshmem_gin_dereg_mr(mh->mr);
    (void)hipFree(mh->devHandle);
    free(mh);
    return ncclSystemError;
  }

  (void)hipMemcpy(mh->rkeys_dev, rkeys_buf, sizeof(uint32_t) * cctx->nranks, hipMemcpyHostToDevice);
  (void)hipMemcpy(mh->remote_vas_dev, vas_buf, sizeof(uintptr_t) * cctx->nranks, hipMemcpyHostToDevice);

  // Set GPU-side mem handle
  ncclGinRocshmemGdaMemHandle hostMh;
  hostMh.local_va = (uintptr_t)data;
  hostMh.lkey = lkey;
  hostMh.rkeys = mh->rkeys_dev;
  hostMh.remote_vas = mh->remote_vas_dev;

  (void)hipMemcpy(mh->devHandle, &hostMh, sizeof(ncclGinRocshmemGdaMemHandle), hipMemcpyHostToDevice);

  free(rkeys_buf);
  free(vas_buf);

  *mhandle = mh;
  *ginHandle = mh->devHandle;
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset,
                                                 int fd, uint64_t mrFlags, void** mhandle, void** ginHandle) {
  return ginRocshmemGdaRegMrSym(collComm, data, size, type, mrFlags, mhandle, ginHandle);
}

static ncclResult_t ginRocshmemGdaDeregMrSym(void* collComm, void* mhandle) {
  struct ginRocshmemGdaMemHandle* mh = (struct ginRocshmemGdaMemHandle*)mhandle;
  if (!mh) return ncclSuccess;
  if (mh->mr) rocshmem_gin_dereg_mr(mh->mr);
  if (mh->rkeys_dev) (void)hipFree(mh->rkeys_dev);
  if (mh->remote_vas_dev) (void)hipFree(mh->remote_vas_dev);
  if (mh->devHandle) (void)hipFree(mh->devHandle);
  free(mh);
  return ncclSuccess;
}

///////////////////////////////////////////////////////////////////////////////
// createContext: lightweight setup (signals, counters, GPU context)
///////////////////////////////////////////////////////////////////////////////

static ncclResult_t ginRocshmemGdaCreateContext(void* collComm, ncclGinConfig_t* config, void** outGinCtx,
                                                ncclNetDeviceHandle_v11_t** outDevHandle) {
  struct ginRocshmemGdaCollCtx* cctx = (struct ginRocshmemGdaCollCtx*)collComm;
  ncclResult_t ret = ncclSuccess;
  uint32_t* rkeys_buf = nullptr;
  uintptr_t* raddrs_buf = nullptr;
  uintptr_t* perCtxAddrs = nullptr;
  int* writeOnlyVotes = nullptr;
  size_t slotsPerSignal = 1;  // nRanks with write-only signals: one slot per sender

  auto* ctx = new ginRocshmemGdaGinCtx{};
  ctx->nRanks = cctx->nranks;
  ctx->rank = cctx->rank;
  ctx->nContexts = config->nContexts > 0 ? config->nContexts : 1;
  ctx->nSignals = config->nSignals;
  ctx->nCounters = config->nCounters;
  ctx->hasError = false;
  ctx->qpSet = cctx->qpSet;  // borrow, not own
  ctx->signalsBase = nullptr;
  ctx->countersBase = nullptr;
  ctx->signalRkeysDev = nullptr;
  ctx->signalMr = nullptr;
  ctx->counterMr = nullptr;
  ctx->gpuCtxHost = nullptr;
  ctx->gpuCtxDev = nullptr;

  NCCLCHECK(ncclCalloc(&ctx->devHandle, 1));
  ctx->devHandle->netDeviceType = NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA;
  ctx->devHandle->netDeviceVersion = NCCL_GIN_ROCSHMEM_VERSION;
  ctx->devHandle->needsProxyProgress = 0;

  ctx->gpuCtxHost = new ncclGinRocshmemGdaGPUContext[(size_t)ctx->nContexts]{};
  if (hipMalloc(&ctx->gpuCtxDev, (size_t)ctx->nContexts * sizeof(ncclGinRocshmemGdaGPUContext)) != hipSuccess) {
    ret = ncclSystemError;
    goto fail;
  }

  // Every rank must lay out signals the same way, so one NIC that needs write-only signals makes them
  // write-only for the whole communicator (they work on NICs with atomics too).
  writeOnlyVotes = (int*)calloc((size_t)ctx->nRanks, sizeof(int));
  if (!writeOnlyVotes) {
    ret = ncclSystemError;
    goto fail;
  }
  writeOnlyVotes[ctx->rank] = cctx->wantWriteOnly ? 1 : 0;
  NCCLCHECKGOTO(bootstrapAllGather(cctx->comm->bootstrap, writeOnlyVotes, sizeof(int)), ret, fail);
  for (int r = 0; r < ctx->nRanks; r++) ctx->writeOnly |= writeOnlyVotes[r] != 0;
  if (ctx->writeOnly && ctx->rank == 0) {
    WARN("GIN rocshmem-gda: a NIC cannot complete RDMA atomics, so signals are write-only (RCCL_GIN_GDA_WRITE_ONLY); "
         "indexed signals work, a VA signal traps the kernel");
  }
  if (ctx->writeOnly && config->nSignals > 0) {
    slotsPerSignal = (size_t)ctx->nRanks;
    const size_t perCtxSent = (size_t)ctx->nRanks * (size_t)config->nSignals;
    if (hipMalloc(&ctx->signalSentBase, sizeof(uint64_t) * perCtxSent * (size_t)ctx->nContexts) != hipSuccess ||
        hipMalloc(&ctx->signalLocksBase, sizeof(uint32_t) * (size_t)ctx->nRanks * (size_t)ctx->nContexts) !=
            hipSuccess ||
        hipMalloc(&ctx->signalBaseBase, sizeof(uint64_t) * (size_t)config->nSignals * (size_t)ctx->nContexts) !=
            hipSuccess) {
      ret = ncclSystemError;
      goto fail;
    }
    (void)hipMemset(ctx->signalSentBase, 0, sizeof(uint64_t) * perCtxSent * (size_t)ctx->nContexts);
    (void)hipMemset(ctx->signalLocksBase, 0, sizeof(uint32_t) * (size_t)ctx->nRanks * (size_t)ctx->nContexts);
    (void)hipMemset(ctx->signalBaseBase, 0, sizeof(uint64_t) * (size_t)config->nSignals * (size_t)ctx->nContexts);
  }

  // One contiguous signal span for all logical contexts; each slot owns a stripe.
  if (config->nSignals > 0) {
    const size_t signalsBytes =
        sizeof(uint64_t) * (size_t)config->nSignals * slotsPerSignal * (size_t)ctx->nContexts;
    if (hipExtMallocWithFlags((void**)&ctx->signalsBase, signalsBytes, hipDeviceMallocFinegrained) != hipSuccess) {
      ret = ncclSystemError;
      goto fail;
    }
    (void)hipMemset(ctx->signalsBase, 0, signalsBytes);

    uint32_t sigLkey, sigRkey;
    if (rocshmem_gin_reg_mr(cctx->qpSet, ctx->signalsBase, signalsBytes, /*atomic=*/1, &ctx->signalMr, &sigLkey,
                            &sigRkey) != 0) {
      ret = ncclSystemError;
      goto fail;
    }

    rkeys_buf = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)ctx->nRanks);
    raddrs_buf = (uintptr_t*)malloc(sizeof(uintptr_t) * (size_t)ctx->nRanks);
    perCtxAddrs = (uintptr_t*)malloc(sizeof(uintptr_t) * (size_t)ctx->nRanks);
    if (!rkeys_buf || !raddrs_buf || !perCtxAddrs) {
      ret = ncclSystemError;
      goto fail;
    }
    rkeys_buf[ctx->rank] = sigRkey;
    raddrs_buf[ctx->rank] = (uintptr_t)ctx->signalsBase;
    bootstrapAllGather(cctx->comm->bootstrap, rkeys_buf, sizeof(uint32_t));
    bootstrapAllGather(cctx->comm->bootstrap, raddrs_buf, sizeof(uintptr_t));

    // Shared across logical contexts: one MR rkey covers every stripe.
    if (hipMalloc(&ctx->signalRkeysDev, sizeof(uint32_t) * (size_t)ctx->nRanks) != hipSuccess) {
      ret = ncclSystemError;
      goto fail;
    }
    if (hipMemcpy(ctx->signalRkeysDev, rkeys_buf, sizeof(uint32_t) * (size_t)ctx->nRanks, hipMemcpyHostToDevice) !=
        hipSuccess) {
      ret = ncclSystemError;
      goto fail;
    }
  }

  if (config->nCounters > 0) {
    const size_t countersBytes = sizeof(uint64_t) * (size_t)config->nCounters * (size_t)ctx->nContexts;
    if (hipExtMallocWithFlags((void**)&ctx->countersBase, countersBytes, hipDeviceMallocFinegrained) != hipSuccess) {
      ret = ncclSystemError;
      goto fail;
    }
    (void)hipMemset(ctx->countersBase, 0, countersBytes);
  }

  // Populate every GPU-context slot in one loop so fields cannot drift between passes.
  for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
    ncclGinRocshmemGdaGPUContext* gpuCtx = &ctx->gpuCtxHost[contextId];
    gpuCtx->nRanks = ctx->nRanks;
    gpuCtx->rank = ctx->rank;
    gpuCtx->nSignals = config->nSignals;
    gpuCtx->nCounters = config->nCounters;
    gpuCtx->qps = (rocshmem::QueuePair**)cctx->gpu_qp_ptrs;
    gpuCtx->counters =
        ctx->countersBase != nullptr ? ctx->countersBase + (size_t)contextId * (size_t)config->nCounters : nullptr;

    if (config->nSignals > 0) {
      if (hipMalloc(&gpuCtx->signal_raddrs, sizeof(uintptr_t) * (size_t)ctx->nRanks) != hipSuccess) {
        ret = ncclSystemError;
        goto fail;
      }
      const size_t stripeOff = (size_t)contextId * (size_t)config->nSignals * slotsPerSignal * sizeof(uint64_t);
      for (int pe = 0; pe < ctx->nRanks; pe++) perCtxAddrs[pe] = raddrs_buf[pe] + stripeOff;
      if (hipMemcpy(gpuCtx->signal_raddrs, perCtxAddrs, sizeof(uintptr_t) * (size_t)ctx->nRanks,
                    hipMemcpyHostToDevice) != hipSuccess) {
        ret = ncclSystemError;
        goto fail;
      }
      gpuCtx->signal_rkeys = ctx->signalRkeysDev;
      gpuCtx->signals = ctx->signalsBase + (size_t)contextId * (size_t)config->nSignals * slotsPerSignal;
      if (ctx->writeOnly) {
        gpuCtx->writeOnly = 1;
        gpuCtx->signalSent =
            ctx->signalSentBase + (size_t)contextId * (size_t)ctx->nRanks * (size_t)config->nSignals;
        gpuCtx->signalLocks = ctx->signalLocksBase + (size_t)contextId * (size_t)ctx->nRanks;
        gpuCtx->signalBase = ctx->signalBaseBase + (size_t)contextId * (size_t)config->nSignals;
      }
    } else {
      gpuCtx->signals = nullptr;
      gpuCtx->signal_rkeys = nullptr;
      gpuCtx->signal_raddrs = nullptr;
    }
  }
  free(rkeys_buf);
  free(raddrs_buf);
  free(perCtxAddrs);
  free(writeOnlyVotes);
  rkeys_buf = nullptr;
  raddrs_buf = nullptr;
  perCtxAddrs = nullptr;
  writeOnlyVotes = nullptr;

  if (hipMemcpy(ctx->gpuCtxDev, ctx->gpuCtxHost, (size_t)ctx->nContexts * sizeof(ncclGinRocshmemGdaGPUContext),
                hipMemcpyHostToDevice) != hipSuccess) {
    ret = ncclSystemError;
    goto fail;
  }

  ctx->devHandle->handle = ctx->gpuCtxDev;
  ctx->devHandle->size = (size_t)ctx->nContexts * sizeof(ncclGinRocshmemGdaGPUContext);

  *outGinCtx = ctx;
  *outDevHandle = ctx->devHandle;
  INFO(NCCL_INIT, "GIN rocshmem-gda: context created (%d logical contexts, %d signals, %d counters, %s signals)",
       ctx->nContexts, config->nSignals, config->nCounters, ctx->writeOnly ? "write-only" : "atomic");
  return ncclSuccess;

fail:
  free(rkeys_buf);
  free(raddrs_buf);
  free(perCtxAddrs);
  free(writeOnlyVotes);
  ginRocshmemGdaFreeGinCtx(ctx);
  return ret;
}

static ncclResult_t ginRocshmemGdaDestroyContext(void* ginCtx) {
  ginRocshmemGdaFreeGinCtx((ginRocshmemGdaGinCtx*)ginCtx);
  return ncclSuccess;
}

///////////////////////////////////////////////////////////////////////////////
// Progress / error query
///////////////////////////////////////////////////////////////////////////////

static ncclResult_t ginRocshmemGdaGinProgress(void* ginCtx) {
  return ncclSuccess;
}

static ncclResult_t ginRocshmemGdaQueryLastError(void* ginCtx, bool* hasError) {
  *hasError = false;
  return ncclSuccess;
}

///////////////////////////////////////////////////////////////////////////////
// Plugin vtable
///////////////////////////////////////////////////////////////////////////////

__attribute__((visibility("default"))) ncclGin_t ncclGinRocshmemGdaPlugin = {
  .name = "rocshmem-gda",
  .init = ginRocshmemGdaInit,
  .devices = ginRocshmemGdaDevices,
  .getGinProperties = ginRocshmemGdaGetGinProperties,
  .getProperties = ginRocshmemGdaGetProperties,
  .listen = ginRocshmemGdaListen,
  .connect = ginRocshmemGdaConnect,
  .createContext = ginRocshmemGdaCreateContext,
  .regMrSym = ginRocshmemGdaRegMrSym,
  .regMrSymDmaBuf = ginRocshmemGdaRegMrSymDmaBuf,
  .deregMrSym = ginRocshmemGdaDeregMrSym,
  .destroyContext = ginRocshmemGdaDestroyContext,
  .closeColl = ginRocshmemGdaCloseColl,
  .closeListen = ginRocshmemGdaCloseListen,
  .ginProgress = ginRocshmemGdaGinProgress,
  .queryLastError = ginRocshmemGdaQueryLastError,
  .finalize = ginRocshmemGdaFinalize,
};

#endif // ENABLE_ROCSHMEM_GIN
