/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "common_cast.h"
#include "p2p_resiliency_recovery_cast.h"
#include "capability_cast.h"
#include "net_telemetry.h"
#include "qp_sharing.h"
#include "net_ib_cast_inspect.h"
#include "archinfo.h"

#include <hip/hip_runtime.h>

extern int64_t ncclParamIbCastQpsPerConn();
RCCL_PARAM(IbCastQpsPerP2p, "IB_QPS_PER_P2P", 0);
extern int64_t ncclParamIbCastGdrFlushDisable();
// AMD AINIC
RCCL_PARAM(IbCastCtsOffloadEnabled, "CTS_OFFLOAD_ENABLED", -1);
RCCL_PARAM(IbCastP2pDisableCts, "IB_P2P_DISABLE_CTS", 1);
RCCL_PARAM(IbCastMaxMsgSize, "IB_MAX_MSG_SIZE", -1);

bool IbCastAinicRoce = 0;
bool IbCastMultiplaneEnable = false;
bool IbCastOffloadEnabled = 0;
bool IbCastUseInline = 0;
bool IbCastAinicCtsInlineData = 0;
int IbCastGdrFlushDisable = 0;
extern int64_t rcclParamAinicRoce();
extern int64_t ncclParamIbCastUseInline();
extern int64_t rcclParamIbCastUDMAPolicy();
static int IbCastGetNumaNodeFromPath(const char* pciPath);
static ncclResult_t IbCastGetPciRootFromPath(const char* pciPath, char* root, size_t rootLen);

// Forward declaration for the 2-arg pciPathToInt64 defined in src/misc/utils.cc.
// Matches the resolution pattern used by net_ib/init.cc (via common.h).
ncclResult_t pciPathToInt64(char* path, int64_t* id);

NCCL_PARAM(IbCastPciRelaxedOrdering, "IB_PCI_RELAXED_ORDERING", 2);
NCCL_PARAM(IbCastAdaptiveRouting, "IB_ADAPTIVE_ROUTING", -2);
NCCL_PARAM(IbCastDataDirect, "IB_DATA_DIRECT", 1);

// default to 0 to disable ooo rq, if set to 1, ooo rq will be enabled or failed
NCCL_PARAM(IbCastOooRq, "IB_OOO_RQ", 0)

static std::mutex IbCastMutex;

// With ncclNet_v11_t the NCCL core initializes the network plugin per-communicator
// rather than once for all communicators. However, the internal plugin implementation
// still assumes the plugin is initialized only once across all communicators. The ref
// counter makes sure the plugin internally initializes only once. When per communicator
// context support is added to the plugin the ref counter can be removed.
static int netRefCount;

NCCL_PARAM(IbCastDisable, "IB_DISABLE", 0);
NCCL_PARAM(IbCastMergeVfs, "IB_MERGE_VFS", 1);
NCCL_PARAM(IbCastMergeNics, "IB_MERGE_NICS", 1);
NCCL_PARAM(IbCastDevicePciOrder, "IB_DEVICE_PCI_ORDER", 1);

extern int64_t ncclParamIbCastArThreshold();

// Returns 0 if this is the path of two VFs of the same physical device
static int IbCastMatchVfPath(char* path1, char* path2) {
  // Merge multi-port NICs into the same PCI device
  if (ncclParamIbCastMergeVfs()) {
    return strncmp(path1, path2, strlen(path1) - 4) == 0;
  } else {
    return strncmp(path1, path2, strlen(path1) - 1) == 0;
  }
}

static int IbCastCompareDevs(const void* dev1, const void* dev2) {
  // Compare devices using the last component of the PCI path.
  // Note: fullPciPath is never NULL but empty if not found by realpath.
  char* path1 = ((struct ncclIbDev*)dev1)->fullPciPath;
  char* path2 = ((struct ncclIbDev*)dev2)->fullPciPath;

  // if a path is empty, order the devices to the back of the list
  if (strlen(path1) == 0 || strlen(path2) == 0) return strlen(path2) - strlen(path1);

  int64_t id1, id2;
  pciPathToInt64(path1, &id1);
  pciPathToInt64(path2, &id2);

  return (id1 < id2) ? -1 : ((id1 == id2) ? 0 : 1);
}

static ncclResult_t IbCastGetPciPath(char* devName, char** path, char* fullPath) {
  char devicePath[PATH_MAX];
  snprintf(devicePath, PATH_MAX, "/sys/class/infiniband/%s/device", devName);
  char* p = realpath(devicePath, NULL);
  // set fullPath to empty if realpath returned NULL
  snprintf(fullPath, PATH_MAX, "%s", p ? p : "");
  if (p == NULL) {
    WARN("Could not find real path of %s (%s)", devName, devicePath);
  } else {
    // Merge multi-port NICs into the same PCI device
    p[strlen(p) - 1] = '0';
    // Also merge virtual functions (VF) into the same device
    if (ncclParamIbCastMergeVfs()) p[strlen(p) - 3] = p[strlen(p) - 4] = '0';
  }
  if (path) {
    *path = p;
  } else {
    free(p);
  }
  return ncclSuccess;
}

static ncclResult_t IbCastGetRealPort(char* pciPath, int* realPort, int devIdx) {
  *realPort = 0;
  if (pciPath == NULL) return ncclSuccess;
  // Keep the real port aside (the ibv port is always 1 on recent cards)
  // Count only devices before the current device index to assign unique port numbers
  for (int d = 0; d < devIdx; d++) {
    if (IbCastMatchVfPath(pciPath, IbCastDevs[d].pciPath)) (*realPort)++;
  }
  return ncclSuccess;
}

static int ibvWidths[] = {1, 4, 8, 12, 2};
static int ibvSpeeds[] = {
  2500,  /* SDR */
  5000,  /* DDR */
  10000, /* QDR */
  10000, /* FDR10 */
  14000, /* FDR */
  25000, /* EDR */
  50000, /* HDR */
  100000, /* NDR */
  200000  /* XDR */
};

static int firstBitSet(int val, int max) {
  int i = 0;
  while (i < max && ((val & (1 << i)) == 0)) i++;
  return i;
}
static int IbCastWidth(int width) {
  return ibvWidths[firstBitSet(width, sizeof(ibvWidths) / sizeof(int) - 1)];
}
static int IbCastSpeed(int speed) {
  return ibvSpeeds[firstBitSet(speed, sizeof(ibvSpeeds) / sizeof(int) - 1)];
}

extern "C" int ncclIbCastTestSpeed(int speed) { return IbCastSpeed(speed); }

extern "C" ncclResult_t ncclIbCastTestSpeedSource(int dev, int* fromQuery) {
  if (fromQuery == NULL || dev < 0 || dev >= IbCastNDevs) return ncclInvalidArgument;
  *fromQuery = IbCastDevs[dev].speedFromQuery ? 1 : 0;
  return ncclSuccess;
}

extern "C" int ncclIbCastTestGetNDevs(void) { return IbCastNDevs; }

// Determine whether RELAXED_ORDERING is enabled and possible
static int IbCastRelaxedOrderingCapable(void) {
  int roMode = ncclParamIbCastPciRelaxedOrdering();
  ncclResult_t r = ncclInternalError;
  if (roMode == 1 || roMode == 2) {
    // Query IBVERBS_1.8 API - needed for IBV_ACCESS_RELAXED_ORDERING support
    r = wrap_ibv_reg_mr_iova2(NULL, NULL, NULL, 0, 0, 0);
  }
  return r == ncclInternalError ? 0 : 1;
}

static bool ncclMlx5dvDmaBufCapable(ibv_context* context) {
  ncclResult_t res;
  int ibvErrno = 0;
  int mlxErrno = 0;

  struct ibv_pd* pd;
  NCCLCHECKGOTO(wrap_ibv_alloc_pd(&pd, context), res, failure);
  // Sample the ibv probe before the mlx5 call overwrites errno. A missing
  // mlx5dv_reg_dmabuf_mr is ENOSYS and means not data-direct. Kernel DMA-BUF
  // support is ibvErrno. On libibverbs 39 the ibv dummy call sets EBADF itself,
  // so this mlx errno does not reach IbCastDmaBufSupport().
  (void)wrap_direct_ibv_reg_dmabuf_mr(pd, 0ULL /*offset*/, 0ULL /*len*/, 0ULL /*iova*/, -1 /*fd*/, 0 /*flags*/);
  ibvErrno = errno;
  (void)wrap_direct_mlx5dv_reg_dmabuf_mr(pd, 0ULL /*offset*/, 0ULL /*len*/, 0ULL /*iova*/, -1 /*fd*/, 0 /*flags*/,
                                         0 /* mlx5 flags*/);
  mlxErrno = errno;
  NCCLCHECKGOTO(wrap_ibv_dealloc_pd(pd), res, failure);
  errno = ibvErrno;
  if (ibvErrno == EOPNOTSUPP || ibvErrno == EPROTONOSUPPORT) return false;
  // Symbol absent: not a data-direct device. Kernel DMA-BUF support is ibvErrno.
  if (mlxErrno == ENOSYS) return false;
  if (mlxErrno == EOPNOTSUPP || mlxErrno == EPROTONOSUPPORT) return false;
  return true;
failure:
  return false;
}

extern int64_t ncclParamIbCastPrepostReceiveWorkRequests();
extern int64_t ncclParamIbCastReceiverSideMatchingScheme();

static ncclResult_t IbCastQueryOooRqSize(struct ibv_context* ibvCtx, const char* devName, uint32_t* oooRqSize) {
  ncclResult_t ret;
  if (!oooRqSize) return ncclInvalidArgument;
  *oooRqSize = 0;

  if (ncclParamIbCastOooRq() == 0) return ncclSuccess;

  // out-of-order recv prerequisite: device capability
  struct mlx5dv_context dvCtx;
  *oooRqSize = 0;
  dvCtx.comp_mask = MLX5DV_CONTEXT_MASK_OOO_RECV_WRS;
  NCCLCHECKGOTO(wrap_mlx5dv_query_device(ibvCtx, &dvCtx), ret, fail);
  if ((dvCtx.comp_mask & MLX5DV_CONTEXT_MASK_OOO_RECV_WRS) && dvCtx.ooo_recv_wrs_caps.max_rc > 0) {
    *oooRqSize = dvCtx.ooo_recv_wrs_caps.max_rc;
  }

  return ncclSuccess;
fail:
  return ncclInternalError;
}

// NCCL_IB_PLANE_MAX_INDEX must be < 15 as we use int16_t for plane IDs
// Typically 12 user-defined planes + 1 plane for undefined plane IDs
#define NCCL_IB_PLANE_MAX_INDEX 14
#define NCCL_IB_PLANE_VIRT_BIT (0x1 << NCCL_IB_PLANE_MAX_INDEX)
static_assert(NCCL_IB_PLANE_MAX_INDEX < 15, "NCCL_IB_PLANE_MAX_INDEX must be < 15: plane IDs are stored in int16_t and bit 15 is the sign bit");

static ncclResult_t IbCastGetPlaneIndex(int devPlane, int16_t* count, int16_t* planes, int16_t* idx) {
  int16_t p = 0;
  while (p < *count && planes[p] != devPlane) p++;
  if (p == *count) {
    if (p == (NCCL_IB_PLANE_MAX_INDEX - 1)) {
      WARN("NCCL cannot use more than %d plane IDs.", NCCL_IB_PLANE_MAX_INDEX);
      return ncclInvalidUsage;
    }
    if (devPlane != NCCL_NET_ID_UNDEF && (devPlane & NCCL_IB_PLANE_VIRT_BIT)) {
      WARN("NCCL cannot use a plane ID that is %d.", devPlane);
      return ncclInvalidUsage;
    }
    planes[(*count)++] = devPlane;
  }
  *idx = p;
  return ncclSuccess;
}

extern "C" ncclResult_t ncclIbCastTestGetPlaneIndex(int devPlane, int16_t* count, int16_t* planes, int16_t* idx) {
  if (!count || !planes || !idx) return ncclInvalidArgument;
  return IbCastGetPlaneIndex(devPlane, count, planes, idx);
}

ncclResult_t IbCastMakeVDeviceInternal(int* d, ncclNetVDeviceProps_t* props) {
  // NIC fusion is on by default on every fabric, AINIC included; NCCL_IB_MERGE_NICS=0 turns it off.
  if (ncclParamIbCastMergeNics() == 0 && props->ndevs > 1) {
    WARN("NET/IB : Skipping makeVDevice, Please set NCCL_IB_MERGE_NICS=1");
    return ncclInvalidUsage;
  }

  if (props->ndevs == 0) {
    WARN("NET/IB : Can't make virtual NIC with 0 devices");
    return ncclInvalidUsage;
  }

  // Mirrors the guard in ncclIbMakeVDeviceInternal(): bound the count before props->devs[] is indexed.
  if (props->ndevs < 1 || props->ndevs > NCCL_IB_MAX_DEVS_PER_NIC) {
    WARN("NET/IB : Can't make virtual NIC with %d devices, max %d", props->ndevs, NCCL_IB_MAX_DEVS_PER_NIC);
    return ncclInvalidUsage;
  }

  if (IbCastNMergedDevs == MAX_IB_VDEVS) {
    WARN("NET/IB : Cannot allocate any more virtual devices (%d)", MAX_IB_VDEVS);
    return ncclInvalidUsage;
  }

  // Always count up number of merged devices
  ncclIbMergedDev tmp;
  memset(&tmp, 0, sizeof(tmp));
  bool used[MAX_IB_DEVS] = {0};
  tmp.railId = IbCastDevs[props->devs[0]].railId;
  // Set the virtual bit on to avoid collision with physical planes when multiple planes are merged.
  tmp.planeId = (props->ndevs > 1) ? NCCL_IB_PLANE_VIRT_BIT : IbCastDevs[props->devs[0]].planeId;

  for (int i = 0; i < props->ndevs; i++) {
    if (props->devs[i] < 0 || props->devs[i] >= IbCastNDevs) {
      WARN("NET/IB : Cannot use physical device %d, max %d", props->devs[i], IbCastNDevs);
      return ncclInvalidUsage;
    }
    if (used[props->devs[i]]) continue;
    const ncclIbDev* dev = IbCastDevs + props->devs[i];
    if (tmp.vProps.ndevs == NCCL_IB_MAX_DEVS_PER_NIC) return ncclInvalidUsage;
    tmp.vProps.devs[tmp.vProps.ndevs++] = props->devs[i];
    tmp.speed += dev->speed;
    // rail ID of a fused device with different rails is undefined.
    if (dev->railId == NCCL_NET_ID_UNDEF || tmp.railId != dev->railId) tmp.railId = NCCL_NET_ID_UNDEF;
    // Only set the bit if multiple devs are merged, otherwise keep the initial value
    if (props->ndevs > 1) tmp.planeId |= (0x1 << dev->planeIdx);
    // Each successive time, copy the name '+' new name
    if (tmp.vProps.ndevs > 1) {
      size_t off = strlen(tmp.devName);
      snprintf(tmp.devName + off, sizeof(tmp.devName) - off, "+%s", dev->devName);
    // First time, copy the plain name
    } else {
      strncpy(tmp.devName, dev->devName, MAXNAMESIZE - 1);
      tmp.devName[MAXNAMESIZE - 1] = '\0';
    }
    used[props->devs[i]] = true;
  }

  // Check link layers
  const ncclIbDev* dev0 = IbCastDevs + tmp.vProps.devs[0];
  for (int i = 1; i < tmp.vProps.ndevs; i++) {
    const ncclIbDev* dev = IbCastDevs + tmp.vProps.devs[i];
    if (dev->link != dev0->link) {
      WARN("NET/IB : Attempted to merge incompatible devices: [%d]%s:%d/%s and [%d]%s:%d/%s. Try selecting NICs of "
           "only one link type using NCCL_IB_HCA",
           tmp.vProps.devs[0], dev0->devName, dev0->portNum, NCCL_IB_LLSTR(dev0->link), tmp.vProps.devs[i],
           dev->devName, dev->portNum, NCCL_IB_LLSTR(dev->link));
      return ncclInvalidUsage;
    }
  }

  int numa0 = IbCastGetNumaNodeFromPath(dev0->pciPath);
  // format -> 0000:00
  char root0[8];
  IbCastGetPciRootFromPath(dev0->pciPath, root0, sizeof(root0));
  for (int i = 1; i < tmp.vProps.ndevs; i++) {
    const ncclIbDev* dev = IbCastDevs + tmp.vProps.devs[i];
    int numaI = IbCastGetNumaNodeFromPath(dev->pciPath);
    if (numa0 >= 0 && numaI >= 0 && numaI != numa0) {
      WARN("NET/IB : Merging NICs across NUMA nodes (%s numa=%d, %s numa=%d). "
           "This may significantly reduce performance.",
           dev0->devName, numa0, dev->devName, numaI);
      break;
    }

    char root_i[8];
    IbCastGetPciRootFromPath(dev->pciPath, root_i, sizeof(root_i));
    if (strcmp(root_i, root0) != 0) {
      WARN("NET/IB : Merging NICs across PCIe Root Complexes "
           "(%s root=%s, %s root=%s). "
           "GPUDirect RDMA and bandwidth aggregation may be impacted.",
           dev0->devName, root0, dev->devName, root_i);
      break;
    }
  }

  // CTS Offload is not yet compatible with NIC Fusion (NCCL_IB_MERGE_NICS). CTS Inline Data
  // cannot address a fused NIC either: its 32-byte CTS entry carries a single rkey, so data
  // written to any member but the first would use the wrong key. Disable both when a multi-NIC
  // vNIC is created; IB Use Inline stays, since the full CTS entry has one rkey per member.
  // Both flags are process-global.
  if (tmp.vProps.ndevs > 1) {
    if (IbCastOffloadEnabled || IbCastAinicCtsInlineData) {
      INFO(NCCL_INIT | NCCL_NET,
           "NET/IB : NIC Fusion (ndevs=%d) - disabling CTS Offload and CTS Inline Data (a single-rkey CTS entry "
           "cannot address fused NICs)",
           tmp.vProps.ndevs);
      IbCastOffloadEnabled = false;
      IbCastAinicCtsInlineData = false;
    }
  }

  IbCastMergedDevs[IbCastNMergedDevs] = tmp;
  *d = IbCastNMergedDevs++;
  INFO(NCCL_NET, "NET/IB : Made virtual device [%d] name=%s speed=%d ndevs=%d rail=%d plane=%d", *d, tmp.devName,
       tmp.speed, tmp.vProps.ndevs, tmp.railId, tmp.planeId);
  return ncclSuccess;
}

ncclResult_t IbCastMakeVDevice(int* d, ncclNetVDeviceProps_t* props) {
  std::lock_guard<std::mutex> lock(IbCastMutex);
  ncclResult_t res = IbCastMakeVDeviceInternal(d, props);
  return res;
}

ncclResult_t IbCastSetNetAttr(void* ctx, ncclNetAttr_t* netAttr) {
  (void)ctx;
  (void)netAttr;
  return ncclSuccess;
}

const char* ibCastProviderName[] = {
  "None",
  "Mlx5",
};

ncclResult_t IbCastFinalizeDevices(void) {
  // No telemetry flush here: netRefCount reaching 0 is not process exit, and
  // the flush is one-shot. atexit(rcclTelemetryFlush) covers the process.
  --netRefCount;
  if (netRefCount == 0) {
    if (rcclParamIbCastQpSharingValidatePool()) {
      IbCastValidateSharedQpPool();
    }
  }
  return ncclSuccess;
}

extern int64_t IbCastArThreshold;

static bool IbCastGpuIsGfx1250() {
  int dev = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return IsArchMatch(prop.gcnArchName, "gfx1250");
}

// A positive RCCL_IB_MAX_MSG_SIZE explicitly sets the cap, overriding the
// automatic gfx1250 and port limits. When unset or 0, the cap is the smallest
// of the gfx1250 256 MiB limit and the non-zero port max_msg_sz values. The
// result is raised to at least kMinCap (128 MiB; 1 MiB in host unit-test
// builds, so tests can split with small buffers) and rounded down to
// IB_WRITE_CHUNK_ALIGNMENT.
static void IbCastInitMaxPostSendBytes() {
  constexpr uint32_t kGfx1250Cap = 256u * 1024u * 1024u;
#ifdef RCCL_TEST_IB_CAST_SMALL_MIN_CAP
  constexpr uint32_t kMinCap = 1024u * 1024u;
#else
  constexpr uint32_t kMinCap = 128u * 1024u * 1024u;
#endif
  const int64_t requested = rcclParamIbCastMaxMsgSize();
  IbCastMaxPostSendBytes = UINT32_MAX;

  if (requested > 0) {
    INFO(NCCL_ENV, "NET/IB: RCCL_IB_MAX_MSG_SIZE set by environment to %lld", (long long)requested);
    if (requested < (int64_t)kMinCap) {
      WARN("NET/IB: RCCL_IB_MAX_MSG_SIZE=%lld is below the IB-CAST minimum of %u bytes; using %u bytes",
           (long long)requested, kMinCap, kMinCap);
    }
    IbCastMaxPostSendBytes = (uint32_t)std::min(requested, (int64_t)UINT32_MAX);
  } else {
    if (IbCastGpuIsGfx1250()) {
      IbCastMaxPostSendBytes = std::min(IbCastMaxPostSendBytes, kGfx1250Cap);
    }
    for (int i = 0; i < IbCastNDevs; i++) {
      uint32_t portMax = IbCastDevs[i].portAttr.max_msg_sz;
      if (portMax != 0 && portMax < IbCastMaxPostSendBytes) IbCastMaxPostSendBytes = portMax;
    }
  }
  // The floor covers every source, so no data post splits below kMinCap.
  IbCastMaxPostSendBytes = std::max(IbCastMaxPostSendBytes, kMinCap);
  // Round down to the IB_WRITE_CHUNK_ALIGNMENT
  IbCastMaxPostSendBytes -= IbCastMaxPostSendBytes % IB_WRITE_CHUNK_ALIGNMENT;
  INFO(NCCL_ENV, "NET/IB: IB-CAST data posts default to %u bytes",
    IbCastMaxPostSendBytes);
}

ncclResult_t IbCastInitDevices(ncclDebugLogger_t logFunction, ncclProfilerCallback_t profFunction) {
  // Never NCCLCHECKed; telemetry reports its own failures. See net_telemetry.h.
  if (rcclTelemetryInit() != 0) {
    INFO(NCCL_NET, "NET/IB-CAST: telemetry was requested but could not start; continuing without it");
  }
  ncclResult_t ret = ncclSuccess;
  if (netRefCount++) return ret;
  IbCastProfilerFunction = profFunction;
  if (ncclParamIbCastDisable()) return ncclInternalError;
  static int shownIbHcaEnv = 0;
  if (wrap_ibv_symbols() != ncclSuccess) {
    return ncclInternalError;
  }
  if (wrap_mlx5dv_symbols() != ncclSuccess) {
    INFO(NCCL_NET, "NET/IB : Failed to open mlx5dv symbols. Advance features like CX-8 Direct-NIC will be disabled.");
  }
  if (wrap_ionicdv_symbols() != ncclSuccess) {
    WARN("NET/IB-CAST : libionic is missing or lacks ionic_dv_pd_set_udma_mask; IB-CAST is disabled; RCCL tries the "
         "remaining network plugins, if any. Upgrade libionic, or set NCCL_NET=IB.");
    return ncclInternalError;
  }

  // Detect IB cards
  int nIbDevs = 0;
  struct ibv_device** devices = NULL;
  IbCastAinicRoce = rcclUseAinic();
  {
    const char* mapFile = ncclGetEnv("RCCL_MULTIPLANE_MAP_FILE");
    IbCastMultiplaneEnable = IbCastAinicRoce && (mapFile != NULL && mapFile[0] != '\0');
    if (IbCastAinicRoce) IbCastSetUseSqCmb();
  }

  if (IbCastNDevs == -1) {
    std::lock_guard<std::mutex> lock(IbCastMutex);
    wrap_ibv_fork_init();
    if (IbCastNDevs == -1) {
      int nIpIfs = 0;
      IbCastNDevs = 0;
      IbCastNMergedDevs = 0;
      NCCLCHECK(ncclFindInterfaces(IbCastIfName, &IbCastIfAddr, MAX_IF_NAME_SIZE, 1, &nIpIfs));
      if (nIpIfs != 1) {
        WARN("NET/IB : No IP interface found.");
        ret = ncclInternalError;
        goto fail;
      }

      // Check if user defined which IB device:port to use
      const char* userIbEnv = ncclGetEnv("NCCL_IB_HCA");
      if (userIbEnv != NULL && shownIbHcaEnv++ == 0) INFO(NCCL_NET | NCCL_ENV, "NCCL_IB_HCA set to %s", userIbEnv);
      struct netIf userIfs[MAX_IB_DEVS];
      bool searchNot = userIbEnv && userIbEnv[0] == '^';
      if (searchNot) userIbEnv++;
      bool searchExact = userIbEnv && userIbEnv[0] == '=';
      if (searchExact) userIbEnv++;
      int nUserIfs = parseStringList(userIbEnv, userIfs, MAX_IB_DEVS);

      if (ncclSuccess != wrap_ibv_get_device_list(&devices, &nIbDevs)) {
        ret = ncclInternalError;
        goto fail;
      }

      for (int d = 0; d < nIbDevs && IbCastNDevs < MAX_IB_DEVS; d++) {
        struct ibv_context* context = NULL;
        if (ncclSuccess != wrap_ibv_open_device(&context, devices[d]) || context == NULL) {
          WARN("NET/IB : Unable to open device %s", devices[d]->name);
          continue;
        }
        char dataDirectDevicePath[PATH_MAX] = "/sys";
        int devCount = /*undefined*/ -1, devOffset = 0;

        uint32_t oooRqSize = 0;
        enum ncclIbProvider ibProvider = wrap_mlx5dv_is_supported(devices[d]) ? IB_PROVIDER_MLX5 : IB_PROVIDER_NONE;
        if (ibProvider == IB_PROVIDER_MLX5 && ncclParamIbCastOooRq()) {
          NCCLCHECKGOTO(IbCastQueryOooRqSize(context, devices[d]->name, &oooRqSize), ret, fail);
        }

        int nPorts = 0;
        struct ibv_device_attr devAttr;
        memset(&devAttr, 0, sizeof(devAttr));
        if (ncclSuccess != wrap_ibv_query_device(context, &devAttr)) {
          WARN("NET/IB : Unable to query device %s", devices[d]->name);
          if (ncclSuccess != wrap_ibv_close_device(context)) {
            ret = ncclInternalError;
            goto fail;
          }
          continue;
        }
        const uint64_t adapterGuid =
            rcclIbAdapterGuid(devices[d]->ibdev_path, devAttr.sys_image_guid, devAttr.node_guid);
        for (int port_num = 1; port_num <= devAttr.phys_port_cnt; port_num++) {
          struct ibv_port_attr portAttr;
          if (ncclSuccess != wrap_ibv_query_port(context, port_num, &portAttr)) {
            WARN("NET/IB : Unable to query port_num %d", port_num);
            continue;
          }
          if (portAttr.state != IBV_PORT_ACTIVE) continue;
          if (portAttr.link_layer != IBV_LINK_LAYER_INFINIBAND && portAttr.link_layer != IBV_LINK_LAYER_ETHERNET)
            continue;

            // check against user specified HCAs/ports
          int userIfId = -1;
          if (!(matchIfList(devices[d]->name, port_num, userIfs, nUserIfs, searchExact, &userIfId) ^ searchNot)) {
            continue;
          }

            // check for mlx5 data direct support only once for a each device
          if (devCount == -1) {
            devCount = 1;
            devOffset = 0;
            if (ncclParamIbCastDataDirect() > 0 && ibProvider == IB_PROVIDER_MLX5 && ncclMlx5dvDmaBufCapable(context)) {
              int pathLen = strlen(dataDirectDevicePath);
              ncclResult_t res = wrap_mlx5dv_get_data_direct_sysfs_path(context, dataDirectDevicePath + pathLen,
                                                                        sizeof(dataDirectDevicePath) - pathLen);
              if (res == ncclSuccess) {
                // data direct devices are exposed twice: with the C2C + PCIe link and with the data direct link
                devCount = 2;
                // by default only expose the data direct NIC (devOffset = 1), unless set to 2 by the user
                devOffset = (ncclParamIbCastDataDirect() == 2) ? 0 : 1;
                INFO(NCCL_INIT | NCCL_NET, "NET/IB: Data Direct DMA Interface is detected for device %s",
                     devices[d]->name);
              } else if (res == ncclInvalidArgument) {
                TRACE(NCCL_NET, "NET/IB: Device %s does not support Data Direct DMA.", devices[d]->name);
              } else {
                WARN("NET/IB: Error in mlx5dv_get_data_direct_sysfs_path with device %s", devices[d]->name);
                // No port of this device has been recorded yet, so the context is still ours to close.
                (void)wrap_ibv_close_device(context);
                ret = res;
                goto fail;
              }
            }
          }
          for (int dev = devOffset; dev < devCount; ++dev) {
            IbCastDevs[IbCastNDevs].device = d;
            IbCastDevs[IbCastNDevs].ibProvider = ibProvider;
            IbCastDevs[IbCastNDevs].guid = adapterGuid;
            IbCastDevs[IbCastNDevs].portAttr = portAttr;
            IbCastDevs[IbCastNDevs].portNum = port_num;
            IbCastDevs[IbCastNDevs].link = portAttr.link_layer;
            uint64_t querySpeed = 0;
            if (wrap_ibv_query_port_speed(context, port_num, &querySpeed) == ncclSuccess && querySpeed != 0) {
              // ibv_query_port_speed returns speed in granularity of 100 Mbps
              IbCastDevs[IbCastNDevs].speed = querySpeed * 100;
              IbCastDevs[IbCastNDevs].speedFromQuery = true;
            } else {
              // A non-zero active_speed_ex indicates XDR rate (0x100) or higher
              int portSpeed = portAttr.active_speed_ex ? portAttr.active_speed_ex : portAttr.active_speed;
              IbCastDevs[IbCastNDevs].speed = IbCastSpeed(portSpeed) * IbCastWidth(portAttr.active_width);
              IbCastDevs[IbCastNDevs].speedFromQuery = false;
            }
            IbCastDevs[IbCastNDevs].context = context;
            if (IbCastAinicRoce) {
              uint8_t raw = wrap_ionicdv_ctx_get_udma_count(context);
              IbCastDevs[IbCastNDevs].capsProvider.ionic.udmaCount = ncclIbCastNormalizeUdmaCount(raw);
            }
            IbCastDevs[IbCastNDevs].pdRefs = 0;
            IbCastDevs[IbCastNDevs].pd = NULL;
            // for dev==1 (data direct device), pciPath is given by mlx5
            strncpy(IbCastDevs[IbCastNDevs].devName, devices[d]->name, MAXNAMESIZE);
            NCCLCHECKGOTO(IbCastGetPciPath(IbCastDevs[IbCastNDevs].devName,
                                           (dev == 1) ? NULL : &IbCastDevs[IbCastNDevs].pciPath,
                                           IbCastDevs[IbCastNDevs].fullPciPath),
                          ret, fail);
            if (dev == 1) {
              snprintf(IbCastDevs[IbCastNDevs].devName, MAXNAMESIZE, "%s_dma", devices[d]->name);
              NCCLCHECKGOTO(ncclCalloc(&IbCastDevs[IbCastNDevs].pciPath, PATH_MAX), ret, fail);
              strncpy(IbCastDevs[IbCastNDevs].pciPath, dataDirectDevicePath, PATH_MAX);
              IbCastDevs[IbCastNDevs].capsProvider.mlx5.dataDirect = 1;
            }

            IbCastDevs[IbCastNDevs].maxQp = devAttr.max_qp;
            IbCastDevs[IbCastNDevs].maxCqe = devAttr.max_cqe;
            IbCastDevs[IbCastNDevs].oooRqSize = oooRqSize;
            IbCastDevs[IbCastNDevs].udSupported = -1;
            IbCastDevs[IbCastNDevs].rdmaReadSupported = -1;
            IbCastDevs[IbCastNDevs].atomicSupported = -1;
            IbCastDevs[IbCastNDevs].mrCache.capacity = 0;
            IbCastDevs[IbCastNDevs].mrCache.population = 0;
            IbCastDevs[IbCastNDevs].mrCache.slots = NULL;
            NCCLCHECKGOTO(IbCastStatsInit(&IbCastDevs[IbCastNDevs].stats), ret, fail);

            IbCastDevs[IbCastNDevs].railId = (userIfId >= 0) ? userIfs[userIfId].rail : -1;
            IbCastDevs[IbCastNDevs].planeId = (userIfId >= 0) ? userIfs[userIfId].plane : -1;

            // Enable ADAPTIVE_ROUTING by default on IB networks
            // But allow it to be overloaded by an env parameter
            IbCastDevs[IbCastNDevs].ar = (portAttr.link_layer == IBV_LINK_LAYER_INFINIBAND) ? 1 : 0;
            if (ncclParamIbCastAdaptiveRouting() != -2) IbCastDevs[IbCastNDevs].ar = ncclParamIbCastAdaptiveRouting();

            NCCLCHECKGOTO(IbCastGidInfoQuery(context, port_num, &portAttr, &IbCastDevs[IbCastNDevs].gidInfo), ret,
                          fail);

            INFO(NCCL_NET,
                 "NET/IB: [%d] %s:%s:%d/%s provider=%s speed=%d context=%p pciPath=%s ar=%d oooRqSize=%d udmaCount=%u",
                 d, devices[d]->name, devices[d]->dev_name, IbCastDevs[IbCastNDevs].portNum,
                 NCCL_IB_LLSTR(portAttr.link_layer), ibCastProviderName[IbCastDevs[IbCastNDevs].ibProvider],
                 IbCastDevs[IbCastNDevs].speed, context, IbCastDevs[IbCastNDevs].pciPath, IbCastDevs[IbCastNDevs].ar,
                 IbCastDevs[IbCastNDevs].oooRqSize,
                 IbCastAinicRoce ? IbCastDevs[IbCastNDevs].capsProvider.ionic.udmaCount : 0u);

            IbCastNDevs++;
            nPorts++;
          }
        }
        if (nPorts == 0 && ncclSuccess != wrap_ibv_close_device(context)) {
          ret = ncclInternalError;
          goto fail;
        }
      }

      if (devices) {
        // wrap_ibv_free_device_list never fails; clear devices so the fail path cannot free it twice
        wrap_ibv_free_device_list(devices);
        devices = NULL;
      }
    }
    if (IbCastNDevs == 0) {
      INFO(NCCL_INIT | NCCL_NET, "NET/IB : No device found.");
    }
    // Determine whether RELAXED_ORDERING is enabled and possible
    IbCastRelaxedOrderingEnabled = IbCastRelaxedOrderingCapable();

    // Default value for IbCastArThreshold is 8192
    if (ncclParamIbCastArThreshold() != -2) {
      if (ncclParamIbCastOooRq()) {
        INFO(NCCL_NET, "NET/IB: OOO RQ is enabled, AR threshold will be ignored.");
      } else {
        IbCastArThreshold = ncclParamIbCastArThreshold(); // set explicitly by user
      }
    }
    // sort devices to ensure a consistent order across nodes
    if (ncclParamIbCastDevicePciOrder()) qsort(IbCastDevs, IbCastNDevs, sizeof(struct ncclIbDev), IbCastCompareDevs);
    // Start the async-event threads only once IbCastDevs[] has its final, stable device order.
    for (int d = 0; d < IbCastNDevs; d++) {
      IbCastAsyncThread = std::thread(IbCastAsyncThreadMain, IbCastDevs + d);
      ncclSetThreadName(IbCastAsyncThread.native_handle(), "NCCL IbAsync %2d", d);
      IbCastAsyncThread.detach();
    }
    // Once sorted, get the realPort ID, the plane index, and create the virtual devices.
    // Doing it after sorting ensures that devices will have consistent realPort IDs and plane indexes accross ranks.
    char line[2048] = "";
    int16_t uniquePlaneCount = 1, uniquePlaneIds[NCCL_IB_PLANE_MAX_INDEX] = {NCCL_NET_ID_UNDEF};
    for (int d = 0; d < IbCastNDevs; d++) {
      NCCLCHECKGOTO(IbCastGetPlaneIndex(IbCastDevs[d].planeId, &uniquePlaneCount, uniquePlaneIds,
                                        &IbCastDevs[d].planeIdx),
                    ret, fail);
      NCCLCHECKGOTO(IbCastGetRealPort(IbCastDevs[d].pciPath, &IbCastDevs[d].realPort, d), ret, fail);
      snprintf(line + strlen(line), sizeof(line) - strlen(line), " [%d]%s:%d", d, IbCastDevs[d].devName,
               IbCastDevs[d].portNum);
      if (IbCastDevs[d].railId != NCCL_NET_ID_UNDEF) {
        snprintf(line + strlen(line), sizeof(line) - strlen(line), ":%d", IbCastDevs[d].railId);
      } else if (IbCastDevs[d].planeId != NCCL_NET_ID_UNDEF) {
        snprintf(line + strlen(line), sizeof(line) - strlen(line), ":");
      }
      if (IbCastDevs[d].planeId != NCCL_NET_ID_UNDEF) {
        snprintf(line + strlen(line), sizeof(line) - strlen(line), ":%d", IbCastDevs[d].planeId);
      }
      snprintf(line + strlen(line), sizeof(line) - strlen(line), "/%s", NCCL_IB_LLSTR(IbCastDevs[d].link));

      // Register after the sort: the data path books counters under post-sort
      // index d. Registration walks sysfs, so skip it when telemetry is off.
      if (rcclTelemetryOn() && rcclTelemetryRegisterDevice(d, IbCastDevs[d].devName, "IB-CAST") < 0) {
        INFO(NCCL_NET, "NET/IB-CAST: telemetry did not register device %s, its counters are not collected",
             IbCastDevs[d].devName);
      }

      // Add this plain physical device to the list of virtual devices (after sorting)
      int vDev;
      ncclNetVDeviceProps_t vProps = {0};
      vProps.ndevs = 1;
      vProps.devs[0] = d;
      NCCLCHECK(IbCastMakeVDeviceInternal(&vDev, &vProps));
    }
    char addrline[SOCKET_NAME_MAXLEN + 1];
    INFO(NCCL_INIT | NCCL_NET, "NET/IB : Using%s %s; OOB %s:%s", line, IbCastRelaxedOrderingEnabled ? "[RO]" : "",
         IbCastIfName, ncclSocketToString(&IbCastIfAddr, addrline, sizeof(addrline)));

    IbCastQpSharingGlobalEnable = rcclParamIbCastQpSharingEnable() > 0;
    IbCastUseInline = ncclParamIbCastUseInline();
    IbCastGdrFlushDisable = ncclParamIbCastGdrFlushDisable();

    if (IbCastAinicRoce) {
      // for AINIC, these params are defaulted to enabled unless user forces it to disable(0).
      IbCastOffloadEnabled = ((rcclParamIbCastCtsOffloadEnabled() == 0) ? false : true);

      // CTS Offload and CTS Inline are mutually dependent — both must be
      // enabled for either to function. Disable both if either is missing.
      if (IbCastOffloadEnabled && !IbCastUseInline) {
        INFO(NCCL_INIT | NCCL_NET,
             "NET/IB : IB Use Inline is disabled and CTS Offload is enabled - enabling IB Use Inline Data");
        IbCastUseInline = true;
      }
      if (IbCastOffloadEnabled && rcclUseIbCastQpSched()) {
        INFO(NCCL_INIT | NCCL_NET,
             "NET/IB : CAST enabled - disabling CTS Inline Data and CTS Offload (not yet supported with CAST)");
        IbCastOffloadEnabled = false;
        IbCastUseInline = false;
      }
      // flag IbCastAinicCtsInlineData is used specifically to identify UseInline for Ainic
      IbCastAinicCtsInlineData = IbCastUseInline;

      // CTS offload and QP sharing are mutually exclusive. disable CTS offload when QP sharing is enabled
      if (IbCastOffloadEnabled && IbCastQpSharingEnabled()) {
        INFO(NCCL_INIT | NCCL_NET, "NET/IB : QP sharing enabled - disabling CTS Offload (not yet supported with QP sharing)");
        IbCastOffloadEnabled = false;
      }

      INFO(NCCL_INIT | NCCL_NET,
           "NET/IB : AINIC RoCEv2 optimizations enabled: CTS Inline Data: %s; CTS Offload: %s; "
           "IB Use Inline: %s; GDR Flush: %s",
           IbCastAinicCtsInlineData ? "Enabled" : "Disabled", IbCastOffloadEnabled ? "Enabled" : "Disabled",
           IbCastUseInline ? "Enabled" : "Disabled", IbCastGdrFlushDisable ? "Disabled" : "Enabled");

      int64_t udmaPolicy = rcclParamIbCastUDMAPolicy();
      if (!ncclIbCastUDMAPolicyIsValid(udmaPolicy)) {
        WARN("NET/IB : RCCL_IB_UDMA_POLICY=%ld is invalid (must be %d-%d). Using RCCL_IB_UDMA_POLICY=%d.", udmaPolicy,
             (int)ncclIbCastUDMAPolicy::First, (int)ncclIbCastUDMAPolicy::Last,
             (int)ncclIbCastUDMAPolicy::ChannelAffinity);
        udmaPolicy = (int64_t)ncclIbCastUDMAPolicy::ChannelAffinity;
      }
      INFO(NCCL_INIT | NCCL_NET, "NET/IB : AINIC uDMA policy: %ld", udmaPolicy);
    }
  }
exit:
  if (ret == ncclSuccess) ret = IbCastQpSchedInitParms(&castGlobalQpSchedParms);
  if (ret == ncclSuccess && castGlobalQpSchedParms.enable &&
      (ncclParamIbCastResiliencyPortFailover() || ncclParamIbCastResiliencyPortRecovery())) {
    INFO(NCCL_INIT | NCCL_NET, "NET/IB : PORT_FAILOVER/RECOVERY enabled - disabling QP scheduler "
                               "(load balancer integration with resiliency is pending)");
    castGlobalQpSchedParms.enable = false;
  }
  if (ret == ncclSuccess && IbCastQpSharingEnabled() && rcclParamIbCastCommNGroups() < 1) {
    WARN("NET/IB : QP sharing enabled (RCCL_IB_QP_SHARING_ENABLE=1) but RCCL_IB_COMM_NGROUPS=%ld is invalid "
         "(must be >= 1). Disabling QP sharing.",
         rcclParamIbCastCommNGroups());
    IbCastQpSharingGlobalEnable = false;
  }
  if (ret == ncclSuccess && castGlobalQpSchedParms.enable && IbCastQpSharingEnabled()) {
    INFO(NCCL_INIT | NCCL_NET, "NET/IB : QP sharing enabled - disabling QP scheduler");
    castGlobalQpSchedParms.enable = false;
  }
  if (ret == ncclSuccess && IbCastOffloadEnabled &&
      (ncclParamIbCastResiliencyPortFailover() || ncclParamIbCastResiliencyPortRecovery())) {
    INFO(NCCL_INIT | NCCL_NET, "NET/IB : PORT_FAILOVER/RECOVERY enabled - disabling CTS offload, Inline Data "
                               "(not compatible with resiliency)");
    IbCastOffloadEnabled = false;
    IbCastUseInline = false;
    IbCastAinicCtsInlineData = false;
  }
  // After all offload/scheduler mutations so BY_ORDER + failover logs match
  // the scheme comms will actually use (IbCastByOrderRequested reads live).
  if (ret == ncclSuccess && IbCastNDevs > 0) {
    if (IbCastByOrderRequested()) {
      if (ncclParamIbCastResiliencyPortFailover() > 0) {
        WARN("NET/IB: BY_ORDER matching requested (NCCL_IB_RECEIVER_SIDE_MATCHING_SCHEME=%d): disabling resiliency "
             "(port failover and port recovery)", BY_ORDER);
      }
      if (ncclParamIbCastOooRq()) {
        WARN("NET/IB: BY_ORDER matching requested (NCCL_IB_RECEIVER_SIDE_MATCHING_SCHEME=%d):"
             " disabling out-of-order RQ", BY_ORDER);
      }
      // An unset scheme resolves to BY_INDEX once the scheduler is on, so only an explicit
      // SCHEME=BY_ORDER gets here with the scheduler still enabled.
      if (castGlobalQpSchedParms.enable) {
        WARN("NET/IB: BY_ORDER matching requested (NCCL_IB_RECEIVER_SIDE_MATCHING_SCHEME=%d) but the QP "
             "scheduler is enabled: unsupported combination; WRR/split-data are no-ops on BY_ORDER comms "
             "(unset NCCL_IB_RECEIVER_SIDE_MATCHING_SCHEME or set it to %d)",
             BY_ORDER, BY_INDEX);
      }
    } else if (castGlobalQpSchedParms.enable && ncclParamIbCastOooRq()) {
      INFO(NCCL_INIT | NCCL_NET,
           "NET/IB : out-of-order RQ uses ID-based matching (%d): the QP scheduler "
           "skips RTT sampling, so QP weights do not adapt",
           BY_ID);
    }
    IbCastReportMatchingScheme();
  }
  if (ret == ncclSuccess) IbCastInitMaxPostSendBytes();
  return ret;
fail:
  if (devices) wrap_ibv_free_device_list(devices);
  goto exit;
}

ncclResult_t IbCastInit(void** ctx, uint64_t commId, ncclNetCommConfig_t* config, ncclDebugLogger_t logFunction,
                        ncclProfilerCallback_t profFunction) {
  ncclResult_t ret = ncclSuccess;
  ncclNetCommConfig_t* netCommConfig = nullptr;
  // Telemetry is initialized and reported by IbCastInitDevices below.
  // init()/finalize() is a strict pair in the net plugin contract, so any step below that fails
  // must unwind itself via IbCastFinalizeDevices() rather than rely on a caller's finalize().
  NCCLCHECK(IbCastInitDevices(logFunction, profFunction));
  // Probe QPs must use the final IbCastUseInline, like the resiliency QPs. Each probe self-cleans its
  // own QP/MR/CQ/PD on failure, so finalize here is defensive, not unwinding a half-built device.
  if ((ret = IbCastCapProbeDevices()) != ncclSuccess) {
    IbCastFinalizeDevices();
    return ret;
  }
  if ((ret = IbCastPortRecoveryThreadStart()) != ncclSuccess) {
    IbCastFinalizeDevices();
    return ret;
  }
  if ((ret = ncclCalloc(&netCommConfig, 1)) != ncclSuccess) {
    IbCastPortRecoveryThreadStop();
    IbCastFinalizeDevices();
    return ret;
  }
  netCommConfig->trafficClass = config->trafficClass;
  *ctx = (void*)netCommConfig;
  return ret;
}

ncclResult_t IbCastDevices(int* ndev) {
  *ndev = IbCastNMergedDevs;
  return ncclSuccess;
}

ncclResult_t IbCastGetPhysProperties(int dev, ncclNetProperties_t* props) {
  struct ncclIbDev* ibDev = IbCastDevs + dev;
  std::lock_guard<std::mutex> lock(ibDev->mutex);
  props->name = ibDev->devName;
  props->speed = ibDev->speed;
  props->pciPath = ibDev->pciPath;
  props->guid = ibDev->guid;
  props->ptrSupport = NCCL_PTR_HOST;
  if (IbCastGdrSupport() == ncclSuccess) {
    props->ptrSupport |= NCCL_PTR_CUDA; // GDR support via nv_peermem
  }
  props->regIsGlobal = 1;
  if (IbCastDmaBufSupport(dev) == ncclSuccess) {
    props->ptrSupport |= NCCL_PTR_DMABUF; // GDR support via DMA-BUF
  }
  props->forceFlush = 0;
  if (ibDev->ibProvider == IB_PROVIDER_MLX5 && ibDev->capsProvider.mlx5.dataDirect) {
    props->forceFlush = 1;
  }
  props->latency = 0; // Not set
  props->port = ibDev->portNum + ibDev->realPort;
  props->maxComms = ibDev->maxQp;
  // AINIC with CTS offload enabled supports max of 1 recv only.
  if (IbCastOffloadEnabled && !rcclParamIbCastP2pDisableCts()) {
    props->maxRecvs = 1;
  } else {
    props->maxRecvs = NCCL_NET_IB_MAX_RECVS;
  }
  props->netDeviceType = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  props->maxP2pBytes = NCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  props->railId = ibDev->railId;
  props->planeId = ibDev->planeId;
  return ncclSuccess;
}

ncclResult_t IbCastGetProperties(int dev, ncclNetProperties_t* props) {
  if (dev >= IbCastNMergedDevs) {
    WARN("NET/IB : Requested properties for vNic %d, only %d vNics have been created", dev, IbCastNMergedDevs);
    return ncclInvalidUsage;
  }
  struct ncclIbMergedDev* mergedDev = IbCastMergedDevs + dev;
  // Take the rest of the properties from an arbitrary sub-device (should be the same)
  NCCLCHECK(IbCastGetPhysProperties(mergedDev->vProps.devs[0], props));
  props->name = mergedDev->devName;
  props->speed = mergedDev->speed;
  props->railId = mergedDev->railId;
  props->planeId = mergedDev->planeId;
  memcpy(&props->vProps, &mergedDev->vProps, sizeof(ncclNetVDeviceProps_t));
  return ncclSuccess;
}

ncclResult_t IbCastFinalize(void* ctx) {
  free(ctx);
  NCCLCHECK(IbCastPortRecoveryThreadStop());
  return IbCastFinalizeDevices();
}

/**
 * Extract the PCIe root complex (domain:bus) from a Linux sysfs PCI device path.
 *
 * This function scans a sysfs PCI device path (e.g.
 *   "/sys/devices/pci0000:80/0000:80:03.1/0000:81:00.0")
 * and extracts the first occurrence of the PCI root host bridge identifier
 * of the form "pciDDDD:BB", where:
 *   - DDDD is the PCI domain (hex)
 *   - BB   is the PCI bus number (hex)
 *
 * The extracted root is returned as a string formatted as "DDDD:BB".
 *
 * This helper is typically used to determine whether multiple NICs or devices
 * reside under the same PCIe root complex, which is important for validating
 * NIC merging and avoiding cross-root PCIe traffic.
 *
 * @param pciPath  NUL-terminated sysfs PCI device path
 * @param root     Output buffer receiving the "DDDD:BB" PCI root identifier
 * @param rootLen  Size of the output buffer; must be >= 8
 *
 * @return ncclSuccess on success
 * @return ncclInvalidUsage if inputs are invalid or no PCI root is found
 *
 * Notes:
 * - The function scans for the first valid "pciDDDD:BB" pattern in the path.
 * - The loop is bounded by the length of the string and cannot hang.
 * - This function does not allocate memory.
 */
static ncclResult_t IbCastGetPciRootFromPath(const char* pciPath, char* root, size_t rootLen) {
  if (pciPath == NULL || root == NULL || rootLen < 8) {
    return ncclInvalidUsage;
  }
  const char* p = strstr(pciPath, "pci");
  while (p != NULL) {
    int domain, bus;
    int charsRead = 0;
    if (sscanf(p, "pci%4x:%2x%n", &domain, &bus, &charsRead) == 2 && charsRead == 10) {
      snprintf(root, rootLen, "%04x:%02x", domain, bus);
      return ncclSuccess;
    }
    p = strstr(p + 1, "pci");
  }
  return ncclInvalidUsage;
}
/**
 * Determine the NUMA node associated with a PCI device from its sysfs path.
 *
 * This function reads the "numa_node" attribute from a PCI device's sysfs
 * directory (e.g. "<pciPath>/numa_node") and returns the NUMA node ID.
 *
 * Linux sysfs convention:
 *   - A non-negative integer indicates the NUMA node the device is local to
 *   - "-1" indicates that the device has no specific NUMA affinity
 *
 * This helper is used to validate NUMA locality when merging NICs, ensuring
 * that merged devices do not silently span NUMA nodes, which could negatively
 * impact performance.
 *
 * @param pciPath  NUL-terminated sysfs PCI device path
 *
 * @return NUMA node ID (>= 0) on success
 * @return -1 if the NUMA node cannot be determined, the file is missing,
 *         unreadable, or contains invalid data
 *
 * Notes:
 * - Uses open/read instead of stdio to avoid buffering and locale issues.
 * - Uses strtol for robust numeric parsing and overflow detection.
 * - A return value of -1 may indicate either "no NUMA affinity" or an error;
 *   callers should treat it as "unknown or unspecified".
 */
static int IbCastGetNumaNodeFromPath(const char* pciPath) {
  if (pciPath == NULL) {
    return -1;
  }
  char numaPath[PATH_MAX];
  if (snprintf(numaPath, sizeof(numaPath), "%s/numa_node", pciPath) >= PATH_MAX) {
    return -1;
  }

  int fd = open(numaPath, O_RDONLY);
  if (fd < 0) return -1;

  char buf[32];
  ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);

  if (n <= 0) return -1;
  buf[n] = '\0';

  char* endptr;
  errno = 0;
  long numa = strtol(buf, &endptr, 10);
  if (endptr == buf || errno == ERANGE) {
    return -1;
  }
  return (int)numa;
}
