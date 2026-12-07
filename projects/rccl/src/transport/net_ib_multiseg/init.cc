/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "ib_adapter_guid.h"
#include "common_mseg.h"
#include "p2p_resiliency_recovery_mseg.h"
#include "seg_mseg.h"

ncclResult_t pciPathToInt64(char* path, int64_t* id);

extern int64_t ncclParamIbPciRelaxedOrdering();
extern int64_t ncclParamIbAdaptiveRouting();
extern int64_t ncclParamIbDataDirect();

// default to 0 to disable ooo rq, if set to 1, ooo rq will be enabled or failed
extern int64_t ncclParamIbOooRq();

static std::mutex IbMsegMutex;

// With ncclNet_v11_t the NCCL core initializes the network plugin per-communicator
// rather than once for all communicators. However, the internal plugin implementation
// still assumes the plugin is initialized only once across all communicators. The ref
// counter makes sure the plugin internally initializes only once. When per communicator
// context support is added to the plugin the ref counter can be removed.
static int netRefCount;

extern int64_t ncclParamIbDisable();
extern int64_t ncclParamIbMergeVfs();
extern int64_t ncclParamIbMergeNics();
extern int64_t ncclParamIbDevicePciOrder();
// [RCCL] upstream defaults to 1 (CX9 plane ordering); off so fused-vNIC order and names are unchanged (rule #28).
extern int64_t ncclParamIbSortMergeNics();

extern int64_t ncclParamIbArThreshold();

// Returns 1 if this is the path of two VFs of the same physical device
static int IbMsegMatchVfPath(const char* path1, const char* path2) {
  // Merge multi-port NICs into the same PCI device
  if (ncclParamIbMergeVfs()) {
    return strncmp(path1, path2, strlen(path1) - 4) == 0;
  } else {
    return strncmp(path1, path2, strlen(path1) - 1) == 0;
  }
}

/**
 * Assumes PCIe path ends with xxxx:xx:xx.x
 */
static void IbMsegNormalizePciPath(const char* in, char* out, size_t out_size) {
  if (!in || !out || out_size == 0) return;
  // Safe copy with truncation
  size_t len = strnlen(in, out_size - 1);
  memmove(out, in, len);
  out[len] = '\0';
  if (len < 4) return;
  // Merge multi-port NICs (.1/.2/.3 -> .0)
  out[len - 1] = '0';
  // Merge VFs if enabled
  if (ncclParamIbMergeVfs()) {
    out[len - 3] = '0';
    out[len - 4] = '0';
  }
}

/**
 * Extract the PCIe root complex (domain:bus) from a Linux sysfs PCI device path.
 */
static ncclResult_t IbMsegGetPciRootFromPath(const char* pciPath, char* root, size_t rootLen) {
  if (pciPath == NULL || root == NULL || rootLen < 8) {
    return ncclInvalidUsage;
  }
  const char* p = strstr(pciPath, "pci");
  while (p != NULL) {
    int domain, bus;
    int chars_read = 0;
    if (sscanf(p, "pci%4x:%2x%n", &domain, &bus, &chars_read) == 2 && chars_read == 10) {
      snprintf(root, rootLen, "%04x:%02x", domain, bus);
      return ncclSuccess;
    }
    p = strstr(p + 1, "pci");
  }
  return ncclInvalidUsage;
}

/**
 * Determine the NUMA node associated with a PCI device from its sysfs path.
 */
static int IbMsegGetNumaNodeFromPath(const char* pciPath) {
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

static int IbMsegCompareDevs(const void* dev1, const void* dev2) {
  // Compare devices using the last component of the PCI path.
  // Note: fullPciPath is never NULL but empty if not found by realpath.
  char* path1 = ((struct IbMsegDev*)dev1)->fullPciPath;
  char* path2 = ((struct IbMsegDev*)dev2)->fullPciPath;

  // if a path is empty, order the devices to the back of the list
  if (strlen(path1) == 0 || strlen(path2) == 0) return strlen(path2) - strlen(path1);

  int64_t id1, id2;
  pciPathToInt64(path1, &id1);
  pciPathToInt64(path2, &id2);

  return (id1 < id2) ? -1 : ((id1 == id2) ? 0 : 1);
}

static int IbMsegCompareVDevsByPlane(const void* a, const void* b) {
  int idxA = *(const int*)a;
  int idxB = *(const int*)b;
  int16_t planeA = IbMsegDevs[idxA].planeId;
  int16_t planeB = IbMsegDevs[idxB].planeId;
  if (planeA != planeB) return (planeA < planeB) ? -1 : 1;
  // Equal planes tie-break on PCIe BDF, same ordering as in the initial sort
  return IbMsegCompareDevs(&IbMsegDevs[idxA], &IbMsegDevs[idxB]);
}

static ncclResult_t IbMsegGetPciPath(char* devName, char** path, char* fullPath) {
  char devicePath[PATH_MAX];
  snprintf(devicePath, PATH_MAX, "/sys/class/infiniband/%s/device", devName);
  char* p = realpath(devicePath, NULL);
  // set fullPath to the raw real path (used for PCI ordering); empty if realpath returned NULL
  snprintf(fullPath, PATH_MAX, "%s", p ? p : "");
  if (p == NULL) {
    WARN("Could not find real path of %s (%s)", devName, devicePath);
    if (path) *path = p;
  } else {
    // Store the normalized path so multi-port NICs and VFs share the same pciPath,
    // which is what IbMsegMatchVfPath / IbMsegMakeVDeviceInternal rely on.
    char* normalized = (char*)malloc(PATH_MAX);
    if (normalized == NULL) return ncclSystemError;
    IbMsegNormalizePciPath(p, normalized, PATH_MAX);
    free(p);
    if (path) *path = normalized;
  }
  return ncclSuccess;
}

static ncclResult_t IbMsegGetRealPort(char* pciPath, int* realPort, int devIdx) {
  *realPort = 0;
  if (pciPath == NULL) return ncclSuccess;
  // Keep the real port aside (the ibv port is always 1 on recent cards)
  // Count only devices before the current device index to assign unique port numbers
  for (int d = 0; d < devIdx; d++) {
    if (IbMsegMatchVfPath(pciPath, IbMsegDevs[d].pciPath)) (*realPort)++;
  }
  return ncclSuccess;
}

// NCCL_IB_PLANE_MAX_INDEX must be < 15 as we use int16_t for plane IDs
// Typically 12 user-defined planes + 1 plane for undefined plane IDs
#define NCCL_IB_PLANE_MAX_INDEX 14
#define NCCL_IB_PLANE_VIRT_BIT (0x1 << NCCL_IB_PLANE_MAX_INDEX)
static_assert(NCCL_IB_PLANE_MAX_INDEX < 15, "NCCL_IB_PLANE_MAX_INDEX must be < 15: plane IDs are stored in int16_t and bit 15 is the sign bit");

static ncclResult_t IbMsegGetPlaneIndex(int devPlane, int16_t* count, int16_t* planes, int16_t* idx) {
  int16_t p = 0;
  while (p < *count && planes[p] != devPlane) p++;
  if (p == *count) {
    if (p == (NCCL_IB_PLANE_MAX_INDEX - 1)) {
      WARN("NCCL cannot use more than %d user-defined plane IDs.", NCCL_IB_PLANE_MAX_INDEX - 2);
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

static int ibvWidths[] = {1, 4, 8, 12, 2};
static int ibvSpeeds[] = {
  2500,  /* SDR */
  5000,  /* DDR */
  10000, /* QDR */
  10000, /* QDR */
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
static int IbMsegWidth(int width) {
  return ibvWidths[firstBitSet(width, sizeof(ibvWidths) / sizeof(int) - 1)];
}
static int IbMsegSpeed(int speed) {
  return ibvSpeeds[firstBitSet(speed, sizeof(ibvSpeeds) / sizeof(int) - 1)];
}

// Determine whether RELAXED_ORDERING is enabled and possible
static int IbMsegRelaxedOrderingCapable(void) {
  int roMode = ncclParamIbPciRelaxedOrdering();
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
  // so this mlx errno does not reach IbMsegDmaBufSupport().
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

extern int64_t ncclParamIbPrepostReceiveWorkRequests();
extern int64_t ncclParamIbReceiverSideMatchingScheme();

static ncclResult_t IbMsegQueryOooRqSize(struct ibv_context* ibvCtx, const char* devName, uint32_t* oooRqSize) {
  ncclResult_t ret;
  if (!oooRqSize) return ncclInvalidArgument;
  *oooRqSize = 0;

  if (ncclParamIbOooRq() == 0) return ncclSuccess;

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

ncclResult_t IbMsegMakeVDeviceInternal(int* d, ncclNetVDeviceProps_t* props) {
  if (ncclParamIbMergeNics() == 0 && props->ndevs > 1) {
    WARN("NET/IB : Skipping makeVDevice, Please set NCCL_IB_MERGE_NICS=1");
    return ncclInvalidUsage;
  }

  if (props->ndevs == 0) {
    WARN("NET/IB : Can't make virtual NIC with 0 devices");
    return ncclInvalidUsage;
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // RCCL: bound the count before props->devs[] is indexed. A negative ndevs clears every
  // per-device check because the build loop never runs, and an over-limit count reads past the end.
  if (props->ndevs < 1 || props->ndevs > NCCL_IB_MAX_DEVS_PER_NIC) {
    WARN("NET/IB : Can't make virtual NIC with %d devices, max %d", props->ndevs, NCCL_IB_MAX_DEVS_PER_NIC);
    return ncclInvalidUsage;
  }
#endif

  if (IbMsegNMergedDevs == MAX_IB_VDEVS) {
    WARN("NET/IB : Cannot allocate any more virtual devices (%d)", MAX_IB_VDEVS);
    return ncclInvalidUsage;
  }

  ncclNetVDeviceProps_t sortedProps = *props;
  // Sort sub-devices by planeId so sub-device indices align by plane across all merged devices.
  if (ncclParamIbSortMergeNics()) {
    qsort(sortedProps.devs, sortedProps.ndevs, sizeof(int), IbMsegCompareVDevsByPlane);
    props = &sortedProps;
  }

  // Always count up number of merged devices
  IbMsegMergedDev tmp;
  memset(&tmp, 0, sizeof(tmp));
  bool used[MAX_IB_DEVS] = {0};
  tmp.railId = IbMsegDevs[props->devs[0]].railId;
  // Set the virtual bit on to avoid collision with physical planes when multiple planes are merged.
  tmp.planeId = (props->ndevs > 1) ? NCCL_IB_PLANE_VIRT_BIT : IbMsegDevs[props->devs[0]].planeId;

  for (int i = 0; i < props->ndevs; i++) {
    if (props->devs[i] < 0 || props->devs[i] >= IbMsegNDevs) {
      WARN("NET/IB : Cannot use physical device %d, max %d", props->devs[i], IbMsegNDevs);
      return ncclInvalidUsage;
    }
    if (used[props->devs[i]]) continue;
    const IbMsegDev* dev = IbMsegDevs + props->devs[i];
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
  const IbMsegDev* dev0 = IbMsegDevs + tmp.vProps.devs[0];
  for (int i = 1; i < tmp.vProps.ndevs; i++) {
    const IbMsegDev* dev = IbMsegDevs + tmp.vProps.devs[i];
    if (dev->link != dev0->link) {
      WARN("NET/IB : Attempted to merge incompatible devices: [%d]%s:%d/%s and [%d]%s:%d/%s. Try selecting NICs of "
           "only one link type using NCCL_IB_HCA",
           tmp.vProps.devs[0], dev0->devName, dev0->portNum, NCCL_IB_LLSTR(dev0->link), tmp.vProps.devs[i],
           dev->devName, dev->portNum, NCCL_IB_LLSTR(dev->link));
      return ncclInvalidUsage;
    }
  }

  int numa0 = IbMsegGetNumaNodeFromPath(dev0->pciPath);
  // format -> 0000:00
  char root0[8];
  IbMsegGetPciRootFromPath(dev0->pciPath, root0, sizeof(root0));
  for (int i = 1; i < tmp.vProps.ndevs; i++) {
    const IbMsegDev* dev = IbMsegDevs + tmp.vProps.devs[i];
    int numa_i = IbMsegGetNumaNodeFromPath(dev->pciPath);
    if (numa0 >= 0 && numa_i >= 0 && numa_i != numa0) {
      WARN("NET/IB : Merging NICs across NUMA nodes (%s numa=%d, %s numa=%d). "
           "This may significantly reduce performance.",
           dev0->devName, numa0, dev->devName, numa_i);
      break;
    }

    char root_i[8];
    IbMsegGetPciRootFromPath(dev->pciPath, root_i, sizeof(root_i));
    if (strcmp(root_i, root0) != 0) {
      WARN("NET/IB : Merging NICs across PCIe Root Complexes "
           "(%s root=%s, %s root=%s). "
           "GPUDirect RDMA and bandwidth aggregation may be impacted.",
           dev0->devName, root0, dev->devName, root_i);
      break;
    }
  }
  IbMsegMergedDevs[IbMsegNMergedDevs] = tmp;
  *d = IbMsegNMergedDevs++;
  INFO(NCCL_NET, "NET/IB : Made virtual device [%d] name=%s speed=%d ndevs=%d rail=%d plane=%d", *d, tmp.devName,
       tmp.speed, tmp.vProps.ndevs, tmp.railId, tmp.planeId);
  return ncclSuccess;
}

ncclResult_t IbMsegMakeVDevice(int* d, ncclNetVDeviceProps_t* props) {
  std::lock_guard<std::mutex> lock(IbMsegMutex);
  ncclResult_t res = IbMsegMakeVDeviceInternal(d, props);
  return res;
}

ncclResult_t IbMsegSetNetAttr(void* ctx, ncclNetAttr_t* netAttr) {
  (void)ctx;
  (void)netAttr;
  return ncclSuccess;
}

const char* IbMsegProviderName[] = {
  "None",
  "Mlx5",
};

ncclResult_t IbMsegFinalizeDevices(void) {
  netRefCount--;
  return ncclSuccess;
}

#if defined(__aarch64__)
static const bool IbMsegCpuArchAarch64 = true;
#else
static const bool IbMsegCpuArchAarch64 = false;
#endif

static const uint32_t NCCL_IB_MLX_VENDOR_ID = 0x02c9;
static const uint32_t NCCL_IB_CX9_PART_ID = 0x1025;
static const uint32_t NCCL_IB_VF_PART_ID = 0x101e;
static bool IbMsegIsCx9(const struct IbMsegDev* dev) {
  return dev->vendorId == NCCL_IB_MLX_VENDOR_ID &&
         (dev->vendorPartId == NCCL_IB_CX9_PART_ID || dev->vendorPartId == NCCL_IB_VF_PART_ID) &&
         strncmp(dev->fwVer, "82.", 3) == 0;
}
static const int NCCL_IB_VR_SOCKET_COUNT = 2;
static const int NCCL_IB_VR_RAILS_PER_SOCKET = 2;

int IbMsegCx9RailId(enum IbMsegRailPolicy policy, int devId, int nDevs) {
  if (nDevs <= 0 || nDevs % 8) {
    INFO(NCCL_NET | NCCL_ENV,
         "NET/IB: rail policy was set to CX9 but the number of CX9 found (=%d) is not a modulo of 8, ignoring.", nDevs);
    return NCCL_NET_ID_UNDEF;
  }
  int nCx9PerSocket = nDevs / NCCL_IB_VR_SOCKET_COUNT;
  int devIdLocal = devId % nCx9PerSocket;
  int socketRail = (devId / nCx9PerSocket) * NCCL_IB_VR_RAILS_PER_SOCKET;
  if (policy == NCCL_IB_RAIL_POLICY_CX9_ALT) {
    // Alternate layout per socket = [0 1 0 1 ...]
    return socketRail + (devIdLocal % NCCL_IB_VR_RAILS_PER_SOCKET);
  }
  if (policy == NCCL_IB_RAIL_POLICY_CX9_BLOCK) {
    // Block layout per socket = [0 ... 0 1 ... 1]
    int nCx9PerRailPerSocket = nCx9PerSocket / NCCL_IB_VR_RAILS_PER_SOCKET;
    return socketRail + (devIdLocal / nCx9PerRailPerSocket);
  }
  // Flipped layout per socket = [0 1 | 1 0].
  int groupLocalId = std::min(devIdLocal, (nCx9PerSocket - 1) - devIdLocal);
  int nCx9PerRailPerGroup = divUp(nCx9PerSocket, 2) / NCCL_IB_VR_RAILS_PER_SOCKET;
  return socketRail + (groupLocalId / nCx9PerRailPerGroup);
}

static void IbMsegGetRailPolicy(enum IbMsegRailPolicy* policy) {
  static std::once_flag onceFlag;
  static enum IbMsegRailPolicy railPolicy = NCCL_IB_RAIL_POLICY_CX9_FLIP;
  std::call_once(onceFlag, [&]() {
    const char* envStr = ncclGetEnv("NCCL_IB_RAIL_POLICY");
    if (envStr == NULL || envStr[0] == '\0') return;
    if (strcasecmp(envStr, "CX9") == 0 || strcasecmp(envStr, "CX9:FLIP") == 0) {
      railPolicy = NCCL_IB_RAIL_POLICY_CX9_FLIP;
    } else if (strcasecmp(envStr, "CX9:ALT") == 0) {
      railPolicy = NCCL_IB_RAIL_POLICY_CX9_ALT;
    } else if (strcasecmp(envStr, "CX9:BLOCK") == 0) {
      railPolicy = NCCL_IB_RAIL_POLICY_CX9_BLOCK;
    } else if (strcasecmp(envStr, "NONE") == 0) {
      railPolicy = NCCL_IB_RAIL_POLICY_NONE;
    } else {
      INFO(NCCL_ENV | NCCL_NET, "NET/IB: Unrecognized NCCL_IB_RAIL_POLICY=%s, ignoring.", envStr);
      return;
    }
    INFO(NCCL_ENV, "NET/IB: NCCL_IB_RAIL_POLICY set by environment to %s", envStr);
  });
  *policy = railPolicy;
}

// Returns the index of dev in the array of pci paths
static int IbMsegGetPciIndex(int nPaths, const char** pciPaths, struct IbMsegDev* dev) {
  int devId = 0;
  while (devId < nPaths) {
    if (dev->pciPath && pciPaths[devId] && IbMsegMatchVfPath(dev->pciPath, pciPaths[devId])) break;
    devId++;
  }
  return devId;
}

// returns the policy and the total number of devices subject to the policy.
static ncclResult_t IbMsegAutoPolicy(enum IbMsegRailPolicy* policy, int* nDevs) {
  static int count = 0;
  static std::once_flag onceFlag;
  static IbMsegRailPolicy cache = NCCL_IB_RAIL_POLICY_NONE;

  std::call_once(onceFlag, [&]() {
    IbMsegGetRailPolicy(&cache);
    if (IbMsegCpuArchAarch64 && (cache == NCCL_IB_RAIL_POLICY_CX9_BLOCK || cache == NCCL_IB_RAIL_POLICY_CX9_ALT ||
                                 cache == NCCL_IB_RAIL_POLICY_CX9_FLIP)) {
      count = 0;
      const char* devPciPath[MAX_IB_DEVS] = {};
      for (int d = 0; d < IbMsegNDevs; d++) {
        struct IbMsegDev* dev = IbMsegDevs + d;
        if (!IbMsegIsCx9(dev)) continue;
        int devId = IbMsegGetPciIndex(count, devPciPath, dev);
        if (devId == count) devPciPath[count++] = dev->pciPath;
      }
      if (count == 0) cache = NCCL_IB_RAIL_POLICY_NONE;
    }
  });
  *policy = cache;
  *nDevs = count;
  return ncclSuccess;
}

// Attempt to assign a rail and plane ID for devices (after they have been sorted by PCIe path)
static ncclResult_t IbMsegAutoAssignRailPlane(int d, const char** uniquePaths, int* uniqueCount) {
  int nDevs;
  enum IbMsegRailPolicy policy;
  NCCLCHECK(IbMsegAutoPolicy(&policy, &nDevs));
  if (policy == NCCL_IB_RAIL_POLICY_NONE || nDevs == 0) return ncclSuccess;
  struct IbMsegDev* dev = IbMsegDevs + d;
  if ((policy == NCCL_IB_RAIL_POLICY_CX9_ALT || policy == NCCL_IB_RAIL_POLICY_CX9_BLOCK ||
       policy == NCCL_IB_RAIL_POLICY_CX9_FLIP) &&
      IbMsegIsCx9(dev)) {
    // Get the index of the corresponding CX9 device (CX9s are sorted by PCIe path)
    int devId = IbMsegGetPciIndex(*uniqueCount, uniquePaths, dev);
    int railId = IbMsegCx9RailId(policy, devId, nDevs);
    if (railId == NCCL_NET_ID_UNDEF) return ncclSuccess;
    if (devId == *uniqueCount) uniquePaths[(*uniqueCount)++] = dev->pciPath;

    if (dev->railId == NCCL_NET_ID_UNDEF) dev->railId = railId;
  }
  // Regardless of the rail assignment, get the plane ID looking at the devices already assigned to the same rail.
  if (dev->planeId == NCCL_NET_ID_UNDEF) {
    dev->planeId = 0;
    for (int i = 0; i < d; i++) {
      struct IbMsegDev* prevDev = IbMsegDevs + i;
      if (prevDev->railId == dev->railId) (dev->planeId)++;
    }
  }
  return ncclSuccess;
}

extern int64_t IbMsegArThreshold;
ncclResult_t IbMsegInitDevices(ncclDebugLogger_t logFunction, ncclProfilerCallback_t profFunction) {
  ncclResult_t ret = ncclSuccess;
  struct ibv_device** devices = NULL;
  if (netRefCount++) return ret;
  IbMsegProfilerFunction = profFunction;
  if (ncclParamIbDisable()) return ncclInternalError;
  static int shownIbHcaEnv = 0;
  if (wrap_ibv_symbols() != ncclSuccess) {
    return ncclInternalError;
  }
  if (wrap_mlx5dv_symbols() != ncclSuccess) {
    INFO(NCCL_NET, "NET/IB : Failed to open mlx5dv symbols. Advance features like CX-8 Direct-NIC will be disabled.");
  }

  if (IbMsegNDevs == -1) {
    std::lock_guard<std::mutex> lock(IbMsegMutex);
    wrap_ibv_fork_init();
    if (IbMsegNDevs == -1) {
      int nIpIfs = 0;
      IbMsegNDevs = 0;
      IbMsegNMergedDevs = 0;
      NCCLCHECK(ncclFindInterfaces(IbMsegIfName, &IbMsegIfAddr, MAX_IF_NAME_SIZE, 1, &nIpIfs));
      if (nIpIfs != 1) {
        WARN("NET/IB : No IP interface found.");
        ret = ncclInternalError;
        goto fail;
      }

      // Detect IB cards
      int nIbDevs = 0;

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

      for (int d = 0; d < nIbDevs && IbMsegNDevs < MAX_IB_DEVS; d++) {
        struct ibv_context* context = NULL;
        if (ncclSuccess != wrap_ibv_open_device(&context, devices[d]) || context == NULL) {
          WARN("NET/IB : Unable to open device %s", devices[d]->name);
          continue;
        }
        char dataDirectDevicePath[PATH_MAX] = "/sys";
        int devCount = /*undefined*/ -1, devOffset = 0;

        uint32_t oooRqSize = 0;
        enum IbMsegProvider ibProvider = wrap_mlx5dv_is_supported(devices[d]) ? IB_PROVIDER_MLX5 : IB_PROVIDER_NONE;
        if (ibProvider == IB_PROVIDER_MLX5 && ncclParamIbOooRq()) {
          NCCLCHECKGOTO(IbMsegQueryOooRqSize(context, devices[d]->name, &oooRqSize), ret, fail);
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
          if (portAttr.link_layer != IBV_LINK_LAYER_INFINIBAND && portAttr.link_layer != IBV_LINK_LAYER_ETHERNET) {
            continue;
          }

          // check against user specified HCAs/ports
          int userIfId = -1;
          if (!(matchIfList(devices[d]->name, port_num, userIfs, nUserIfs, searchExact, &userIfId) ^ searchNot)) {
            continue;
          }

          // check for mlx5 data direct support only once for a each device
          if (devCount == -1) {
            devCount = 1;
            devOffset = 0;
            if (ncclParamIbDataDirect() > 0 && ibProvider == IB_PROVIDER_MLX5 && ncclMlx5dvDmaBufCapable(context)) {
              int pathLen = strlen(dataDirectDevicePath);
              ncclResult_t res = wrap_mlx5dv_get_data_direct_sysfs_path(context, dataDirectDevicePath + pathLen,
                                                                        sizeof(dataDirectDevicePath) - pathLen);
              if (res == ncclSuccess) {
                // data direct devices are exposed twice: with the C2C + PCIe link and with the data direct link
                devCount = 2;
                // by default only expose the data direct NIC (devOffset = 1), unless set to 2 by the user
                devOffset = (ncclParamIbDataDirect() == 2) ? 0 : 1;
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
            IbMsegDevs[IbMsegNDevs].device = d;
            IbMsegDevs[IbMsegNDevs].ibProvider = ibProvider;
            IbMsegDevs[IbMsegNDevs].guid = adapterGuid;
            IbMsegDevs[IbMsegNDevs].vendorId = devAttr.vendor_id;
            IbMsegDevs[IbMsegNDevs].vendorPartId = devAttr.vendor_part_id;
            // fwVer has the same size as fw_ver: copy it in full and always NUL-terminate.
            memcpy(IbMsegDevs[IbMsegNDevs].fwVer, devAttr.fw_ver, sizeof(IbMsegDevs[IbMsegNDevs].fwVer));
            IbMsegDevs[IbMsegNDevs].fwVer[sizeof(IbMsegDevs[IbMsegNDevs].fwVer) - 1] = '\0';
            IbMsegDevs[IbMsegNDevs].portAttr = portAttr;
            IbMsegDevs[IbMsegNDevs].portNum = port_num;
            IbMsegDevs[IbMsegNDevs].link = portAttr.link_layer;
            // A non-zero active_speed_ex indicates XDR rate (0x100) or higher
            uint64_t querySpeed = 0;
            if (wrap_ibv_query_port_speed(context, port_num, &querySpeed) == ncclSuccess) {
              // ibv_query_port_speed returns speed in granularity of 100 Mbps
              IbMsegDevs[IbMsegNDevs].speed = querySpeed * 100;
            } else {
              int portSpeed = portAttr.active_speed_ex ? portAttr.active_speed_ex : portAttr.active_speed;
              IbMsegDevs[IbMsegNDevs].speed = IbMsegSpeed(portSpeed) * IbMsegWidth(portAttr.active_width);
            }
            COMPILER_ATOMIC_STORE(&IbMsegDevs[IbMsegNDevs].currSpeed, (uint64_t)IbMsegDevs[IbMsegNDevs].speed,
                                  std::memory_order_relaxed);
            IbMsegDevs[IbMsegNDevs].context = context;
            IbMsegDevs[IbMsegNDevs].pdRefs = 0;
            IbMsegDevs[IbMsegNDevs].pd = NULL;
            // for dev==1 (data direct device), pciPath is given by mlx5
            strncpy(IbMsegDevs[IbMsegNDevs].devName, devices[d]->name, MAXNAMESIZE);
            NCCLCHECKGOTO(IbMsegGetPciPath(IbMsegDevs[IbMsegNDevs].devName,
                                           (dev == 1) ? NULL : &IbMsegDevs[IbMsegNDevs].pciPath,
                                           IbMsegDevs[IbMsegNDevs].fullPciPath),
                          ret, fail);
            if (dev == 1) {
              snprintf(IbMsegDevs[IbMsegNDevs].devName, MAXNAMESIZE, "%s_dma", devices[d]->name);
              NCCLCHECKGOTO(ncclCalloc(&IbMsegDevs[IbMsegNDevs].pciPath, PATH_MAX), ret, fail);
              strncpy(IbMsegDevs[IbMsegNDevs].pciPath, dataDirectDevicePath, PATH_MAX);
              IbMsegDevs[IbMsegNDevs].capsProvider.mlx5.dataDirect = 1;
            }

            IbMsegDevs[IbMsegNDevs].maxQp = devAttr.max_qp;
            IbMsegDevs[IbMsegNDevs].maxMr = devAttr.max_mr;
            IbMsegDevs[IbMsegNDevs].oooRqSize = oooRqSize;
            IbMsegDevs[IbMsegNDevs].mrCache.capacity = 0;
            IbMsegDevs[IbMsegNDevs].mrCache.population = 0;
            IbMsegDevs[IbMsegNDevs].mrCache.slots = NULL;
            NCCLCHECKGOTO(IbMsegStatsInit(&IbMsegDevs[IbMsegNDevs].stats), ret, fail);

            IbMsegDevs[IbMsegNDevs].railId = (userIfId >= 0) ? userIfs[userIfId].rail : -1;
            IbMsegDevs[IbMsegNDevs].planeId = (userIfId >= 0) ? userIfs[userIfId].plane : -1;

            // Enable ADAPTIVE_ROUTING by default on IB networks
            // But allow it to be overloaded by an env parameter
            IbMsegDevs[IbMsegNDevs].ar = (portAttr.link_layer == IBV_LINK_LAYER_INFINIBAND) ? 1 : 0;
            if (ncclParamIbAdaptiveRouting() != -2) IbMsegDevs[IbMsegNDevs].ar = ncclParamIbAdaptiveRouting();

            NCCLCHECKGOTO(IbMsegGidInfoQuery(context, port_num, &portAttr, &IbMsegDevs[IbMsegNDevs].gidInfo), ret,
                          fail);

            INFO(NCCL_NET, "NET/IB: [%d] %s:%s:%d/%s provider=%s speed=%d context=%p pciPath=%s ar=%d oooRqSize=%d", d,
                 devices[d]->name, devices[d]->dev_name, IbMsegDevs[IbMsegNDevs].portNum,
                 NCCL_IB_LLSTR(portAttr.link_layer), IbMsegProviderName[IbMsegDevs[IbMsegNDevs].ibProvider],
                 IbMsegDevs[IbMsegNDevs].speed, context, IbMsegDevs[IbMsegNDevs].pciPath, IbMsegDevs[IbMsegNDevs].ar,
                 IbMsegDevs[IbMsegNDevs].oooRqSize);

            IbMsegNDevs++;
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
    if (IbMsegNDevs == 0) {
      INFO(NCCL_INIT | NCCL_NET, "NET/IB : No device found.");
    }
    // Determine whether RELAXED_ORDERING is enabled and possible
    IbMsegRelaxedOrderingEnabled = IbMsegRelaxedOrderingCapable();

    // Default value for IbMsegArThreshold is 8192
    if (ncclParamIbArThreshold() != -2) {
      if (ncclParamIbOooRq()) {
        INFO(NCCL_NET, "NET/IB: OOO RQ is enabled, AR threshold will be ignored.");
      } else {
        IbMsegArThreshold = ncclParamIbArThreshold(); // set explicitly by user
      }
    }
    // sort devices to ensure a consistent order across nodes
    if (ncclParamIbDevicePciOrder()) qsort(IbMsegDevs, IbMsegNDevs, sizeof(struct IbMsegDev), IbMsegCompareDevs);
    // Start the async-event threads only once IbMsegDevs[] has its final, stable device order.
    for (int d = 0; d < IbMsegNDevs; d++) {
      IbMsegAsyncThread = std::thread(IbMsegAsyncThreadMain, IbMsegDevs + d);
      ncclSetThreadName(IbMsegAsyncThread, "NCCL IbAsync %2d", d);
      IbMsegAsyncThread.detach();
    }
    // Once sorted, get the realPort ID, the plane index, and create the virtual devices.
    // Doing it after sorting ensures that devices will have consistent realPort IDs and plane indexes accross ranks.
    char line[2048] = "";
    const char* pciPaths[MAX_IB_DEVS] = {};
    int nPciPaths = 0;
    int16_t uniquePlaneCount = 1, uniquePlaneIds[NCCL_IB_PLANE_MAX_INDEX] = {NCCL_NET_ID_UNDEF};
    for (int d = 0; d < IbMsegNDevs; d++) {
      NCCLCHECKGOTO(IbMsegAutoAssignRailPlane(d, pciPaths, &nPciPaths), ret, fail);
      NCCLCHECKGOTO(IbMsegGetPlaneIndex(IbMsegDevs[d].planeId, &uniquePlaneCount, uniquePlaneIds,
                                        &IbMsegDevs[d].planeIdx),
                    ret, fail);
      NCCLCHECKGOTO(IbMsegGetRealPort(IbMsegDevs[d].pciPath, &IbMsegDevs[d].realPort, d), ret, fail);
      snprintf(line + strlen(line), sizeof(line) - strlen(line), " [%d]%s:%d", d, IbMsegDevs[d].devName,
               IbMsegDevs[d].portNum);
      if (IbMsegDevs[d].railId != NCCL_NET_ID_UNDEF) {
        snprintf(line + strlen(line), sizeof(line) - strlen(line), ":%d", IbMsegDevs[d].railId);
      } else if (IbMsegDevs[d].planeId != NCCL_NET_ID_UNDEF) {
        snprintf(line + strlen(line), sizeof(line) - strlen(line), ":");
      }
      if (IbMsegDevs[d].planeId != NCCL_NET_ID_UNDEF) {
        snprintf(line + strlen(line), sizeof(line) - strlen(line), ":%d", IbMsegDevs[d].planeId);
      }
      snprintf(line + strlen(line), sizeof(line) - strlen(line), "/%s", NCCL_IB_LLSTR(IbMsegDevs[d].link));
      // Add this plain physical device to the list of virtual devices (after sorting)
      int vDev;
      ncclNetVDeviceProps_t vProps = {0};
      vProps.ndevs = 1;
      vProps.devs[0] = d;
      NCCLCHECK(IbMsegMakeVDeviceInternal(&vDev, &vProps));
    }
    char addrline[SOCKET_NAME_MAXLEN + 1];
    INFO(NCCL_INIT | NCCL_NET, "NET/IB : Using%s %s; OOB %s:%s", line, IbMsegRelaxedOrderingEnabled ? "[RO]" : "",
         IbMsegIfName, ncclSocketToString(&IbMsegIfAddr, addrline, sizeof(addrline)));
  }
exit:
  return ret;
fail:
  if (devices) wrap_ibv_free_device_list(devices);
  goto exit;
}

ncclResult_t IbMsegInit(void** ctx, uint64_t commId, ncclNetCommConfig_t* config, ncclDebugLogger_t logFunction,
                        ncclProfilerCallback_t profFunction) {
  ncclResult_t ret = ncclSuccess;
  struct IbMsegNetCtx* netCtx = nullptr;
  NCCLCHECK(IbMsegInitDevices(logFunction, profFunction));
  NCCLCHECK(IbMsegPortRecoveryThreadStart());
  NCCLCHECK(ncclCalloc(&netCtx, 1));
  netCtx->config.trafficClass = config->trafficClass;
  *ctx = (void*)netCtx;
  return ret;
}

ncclResult_t IbMsegDevices(int* ndev) {
  *ndev = IbMsegNMergedDevs;
  return ncclSuccess;
}

ncclResult_t IbMsegGetPhysProperties(int dev, ncclNetProperties_t* props) {
  struct IbMsegDev* ibDev = IbMsegDevs + dev;
  std::lock_guard<std::mutex> lock(ibDev->mutex);
  props->name = ibDev->devName;
  props->speed = ibDev->speed;
  props->pciPath = ibDev->pciPath;
  props->guid = ibDev->guid;
  props->ptrSupport = NCCL_PTR_HOST;
  if (IbMsegGdrSupport() == ncclSuccess) {
    props->ptrSupport |= NCCL_PTR_CUDA; // GDR support via nv_peermem
  }
  props->regIsGlobal = 1;
  if (IbMsegDmaBufSupport(dev) == ncclSuccess) {
    props->ptrSupport |= NCCL_PTR_DMABUF; // GDR support via DMA-BUF
  }
  props->forceFlush = 0;
  props->latency = 0; // Not set
  props->port = ibDev->portNum + ibDev->realPort;
  props->maxComms = ibDev->maxQp;
  props->maxRecvs = NCCL_NET_IB_MAX_RECVS;
  props->netDeviceType = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  props->maxP2pBytes = NCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  props->railId = ibDev->railId;
  props->planeId = ibDev->planeId;
  return ncclSuccess;
}

ncclResult_t IbMsegGetProperties(int dev, ncclNetProperties_t* props) {
  if (dev >= IbMsegNMergedDevs) {
    WARN("NET/IB : Requested properties for vNic %d, only %d vNics have been created", dev, IbMsegNMergedDevs);
    return ncclInvalidUsage;
  }
  struct IbMsegMergedDev* mergedDev = IbMsegMergedDevs + dev;
  // Take the rest of the properties from an arbitrary sub-device (should be the same)
  NCCLCHECK(IbMsegGetPhysProperties(mergedDev->vProps.devs[0], props));
  props->name = mergedDev->devName;
  props->speed = mergedDev->speed;
  props->railId = mergedDev->railId;
  props->planeId = mergedDev->planeId;
  memcpy(&props->vProps, &mergedDev->vProps, sizeof(ncclNetVDeviceProps_t));
  return ncclSuccess;
}

ncclResult_t IbMsegFinalize(void* ctx) {
  free(ctx);
  NCCLCHECK(IbMsegPortRecoveryThreadStop());
  return IbMsegFinalizeDevices();
}
