/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "common.h"

#include "gin/gin_host.h"
#include "gin.h"
#include "utils.h"

#include <arpa/inet.h>
#include <mutex>
#include <unordered_map>
#include <vector>

const int NCCL_GIN_IB_ALLGATHER_TAG = 0xa0;
const int NCCL_GIN_IB_ALLTOALL_TAG = 0xa1;

// Check GDR support for GIN. This is run at init, so we don't know yet whether the GPU will support DMA-BUF.
static ncclResult_t ncclGinIbGdrSupport(bool* gdrSupport, bool gdaki) {
  *gdrSupport = true;
  bool peerMemSupport = gdaki ? ncclIbPeerMemSupport() == ncclSuccess : // GDAKI does not support nv_peer_mem.
                                ncclIbGdrSupport() == ncclSuccess;
  if (peerMemSupport) return ncclSuccess;

  if (ncclIbDmaBufSupport(0) == ncclSuccess) return ncclSuccess;

  *gdrSupport = false;
  INFO(NCCL_NET, "Unable to use GIN: Peermem is not supported, nor DMA-BUF.");
  return ncclSuccess;
}

// Check the current GPU supports GDR for GIN. This is run during connect().
static ncclResult_t ncclGinIbGdrGpuSupport(bool gdaki) {
  bool peerMemSupport = gdaki ? ncclIbPeerMemSupport() == ncclSuccess : // GDAKI does not support nv_peer_mem.
                                ncclIbGdrSupport() == ncclSuccess;
  if (peerMemSupport) return ncclSuccess;

#if !defined(__HIP_PLATFORM_AMD__)
  int cudaDev;
  CUDACHECK(cudaGetDevice(&cudaDev));
  int dmaBufSupportOnDevice = 1;
  CUCHECK(cuDeviceGetAttribute(&dmaBufSupportOnDevice, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, cudaDev));
  if (dmaBufSupportOnDevice == 1) return ncclSuccess;

  WARN("Unable to use GIN: Peermem is not supported, and device %d does not support DMA-BUF.", cudaDev);
  return ncclInvalidUsage;
#else
  if (ncclIbDmaBufSupport(0) == ncclSuccess) return ncclSuccess;

  WARN("Unable to use GIN: Peermem is not supported, nor DMA-BUF.");
  return ncclInvalidUsage;
#endif
}

NCCL_PARAM(GinType, "GIN_TYPE", -1);
NCCL_PARAM(GinIbTc, "GIN_IB_TC", -1);
USE_NCCL_PARAM(ncclParamIbTc, int32_t);

// [RCCL] GDAKI (driver-mode GIN over MLX5) is NVIDIA-only: its device kernels and
// gin_host_gdaki.cc are not built on ROCm (see src/CMakeLists.txt), so guard every
// GDAKI symbol out on HIP. The Proxy path below becomes the RMA_IB_PROXY backend,
// which is what ROCm uses (GIN proxy dispatches over the RMA backend).
#if !defined(__HIP_PLATFORM_AMD__)
static std::mutex ncclGinIbGdakiLockMutex;
static int ncclGinIbGdakiNDevs = -1;
int ncclGinIbGdakiDevIndexes[MAX_IB_DEVS];

ncclResult_t ncclGinIbGdakiInitOnce() {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  if (ncclGinIbGdakiNDevs == -1) {
    int ndevs = 0;
    int64_t ginType = ncclParamGinType();
    if (ginType != -1 && ginType != NCCL_GIN_TYPE_GDAKI) {
      ncclGinIbGdakiNDevs = 0;
      return ncclSuccess;
    }
    for (int i = 0; i < ncclNIbDevs; i++) {
      if (ncclIbDevs[i].ibProvider == IB_PROVIDER_MLX5) {
        ncclGinIbGdakiDevIndexes[ndevs] = i;
        ++ndevs;
      }
    }
    ncclGinIbGdakiNDevs = ndevs;
  }
  return ncclSuccess;
}
#endif // !defined(__HIP_PLATFORM_AMD__)

// True iff device `dev`'s NICs are all MLX5. Returns false for any non-MLX5 or out-of-range device.
// net_ib-internal: the only caller is the IB RMA proxy's getRmaProperties below.
static bool ncclNetIbDevIsMlx5(int dev) {
  if (dev < 0 || dev >= ncclNMergedIbDevs) return false;
  struct ncclIbMergedDev* mDev = &ncclIbMergedDevs[dev];
  if (mDev->vProps.ndevs <= 0) return false;
  for (int i = 0; i < mDev->vProps.ndevs; i++) {
    int phys = mDev->vProps.devs[i];
    if (phys < 0 || phys >= ncclNIbDevs) return false;
    if (ncclIbDevs[phys].ibProvider != IB_PROVIDER_MLX5) return false;
  }
  return true;
}

// Initlialize GDAKI or PROXY backend. ginType can force a particular backend.
// If provided, overwrite ginIb with the backend (generic ginIb case).
ncclResult_t ncclGinIbInitType(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction, int type) {
  NCCLCHECK(ncclIbInitDevices(logFunction, nullptr));
  if (ncclNIbDevs == 0) return ncclInternalError; // Caught in plugin init code, not propagated to user.

#if !defined(__HIP_PLATFORM_AMD__)
  if (type == NCCL_GIN_TYPE_GDAKI) {
    NCCLCHECK(ncclGinIbGdakiInitOnce());
    if (ncclGinIbGdakiNDevs == 0) return ncclInternalError;
  }
#endif // !defined(__HIP_PLATFORM_AMD__)

  bool gdrSupport;
  NCCLCHECK(ncclGinIbGdrSupport(&gdrSupport, type == NCCL_GIN_TYPE_GDAKI));
  if (!gdrSupport) return ncclInternalError;

  struct ncclIbNetCtx* netCtx = nullptr;
  NCCLCHECK(ncclCalloc(&netCtx, 1));
  netCtx->config.trafficClass = NCCL_NET_TRAFFIC_CLASS_UNDEF;
  *ctx = netCtx;
  return ncclSuccess;
}

ncclResult_t ncclGinIbFinalize(void* ctx) {
  free(ctx);
  return ncclIbFinalizeDevices();
}

static inline bool ncclGinIbAborted(volatile uint32_t* abortFlag) {
  return abortFlag && COMPILER_ATOMIC_LOAD(abortFlag, std::memory_order_acquire) != 0;
}

static ncclResult_t ncclGinIbAllGather(struct ncclGinIbCollComm* cComm, void* srcBuf, void* recvBuf, size_t len) {
  ncclResult_t status = ncclSuccess;
  void *rMhandle = NULL, *sMhandle = NULL;
  void *srequest = NULL, *rrequest = NULL;
  int sendDone, recvDone;
  int speer;
  int rpeer;
  int step = 0;
  bool aborted = false;
  void* rbuf;
  int tag;

  NCCLCHECKGOTO(ncclNetIb.regMr(cComm->recvComm, recvBuf, cComm->nranks * len, NCCL_PTR_HOST, &rMhandle), status, out);
  NCCLCHECKGOTO(ncclNetIb.regMr(cComm->sendComm, recvBuf, cComm->nranks * len, NCCL_PTR_HOST, &sMhandle), status, out);

  speer = cComm->rank;
  memcpy((void*)((uintptr_t)recvBuf + speer * len), srcBuf, len);
  for (step = 0; step < cComm->nranks - 1; step++) {
    rpeer = (speer - 1 + cComm->nranks) % cComm->nranks;
    rbuf = (void*)((uintptr_t)recvBuf + rpeer * len);
    tag = NCCL_GIN_IB_ALLGATHER_TAG;
    sendDone = recvDone = 0;

    // post and complete both directions in a single while loop until both send and recv are done
    while (!sendDone || !recvDone) {
      // 1. post send & recv
      if (!srequest && !sendDone) {
        NCCLCHECKGOTO(ncclNetIb.isend(cComm->sendComm, (void*)((uintptr_t)recvBuf + speer * len), len, tag, sMhandle,
                                      NULL, &srequest),
                      status, out);
      }
      if (!rrequest && !recvDone) {
        NCCLCHECKGOTO(ncclNetIb.irecv(cComm->recvComm, 1, &rbuf, &len, &tag, &rMhandle, NULL, &rrequest), status, out);
      }

      // 2. poll completion
      if (rrequest) {
        recvDone = 0;
        NCCLCHECKGOTO(ncclNetIb.test(rrequest, &recvDone, NULL), status, out);
        if (recvDone) {
          rrequest = NULL;
        }
      }
      if (srequest) {
        sendDone = 0;
        NCCLCHECKGOTO(ncclNetIb.test(srequest, &sendDone, NULL), status, out);
        if (sendDone) {
          srequest = NULL;
        }
      }
      if (ncclGinIbAborted(cComm->abortFlag)) {
        aborted = true;
        status = ncclInternalError;
        goto out;
      }
    }
    speer = rpeer;
  }

out:
  if (aborted) {
    INFO(NCCL_NET, "NET/IB/GIN: allgather aborted on rank %d/%d at step %d/%d", cComm->rank, cComm->nranks, step,
         cComm->nranks - 1);
  } else if (status != ncclSuccess) {
    WARN("NET/IB/GIN: allgather failed (res=%d) on rank %d/%d at step %d/%d", status, cComm->rank, cComm->nranks, step,
         cComm->nranks - 1);
  }

  if (rMhandle) ncclNetIb.deregMr(cComm->recvComm, rMhandle);

  if (sMhandle) ncclNetIb.deregMr(cComm->sendComm, sMhandle);

  return status;
}

static ncclResult_t ncclGinIbAllToAll(struct ncclGinIbCollComm* cComm, void* src_buf, void* recv_buf, size_t len) {
  ncclResult_t status = ncclSuccess;

  void* tmp_buf = nullptr;
  NCCLCHECK(ncclIbMalloc((void**)&tmp_buf, cComm->nranks * cComm->nranks * len));
  NCCLCHECKGOTO(cComm->allGather(cComm, src_buf, tmp_buf, cComm->nranks * len), status, out);

  for (int i = 0; i < cComm->nranks; i++) {
    memcpy((void*)((uintptr_t)recv_buf + i * len),
           (void*)((uintptr_t)tmp_buf + i * cComm->nranks * len + cComm->rank * len), len);
  }

out:
  free(tmp_buf);

  return status;
}

ncclResult_t ncclGinIbP2PBarrier(struct ncclGinIbCollComm* cComm) {
  // TODO: move allocation to init or use zero-byte allgather
  int* dummy;
  NCCLCHECK(ncclIbMalloc((void**)&dummy, cComm->nranks * sizeof(int)));
  NCCLCHECK(ncclGinIbAllGather(cComm, dummy + cComm->rank, dummy, sizeof(int)));
  free(dummy);
  return ncclSuccess;
}

ncclResult_t ncclGinIbConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                              volatile uint32_t* abortFlag) {
  struct ncclIbListenComm* lComm = (struct ncclIbListenComm*)listenComm;
  struct ncclGinIbCollComm* cCommArray = nullptr;
  ncclResult_t ret = ncclSuccess;
  int next;

  *collComm = NULL;
  NCCLCHECK(ncclIbMalloc((void**)&cCommArray, sizeof(*cCommArray)));

  struct ncclGinIbCollComm* cComm = cCommArray;
  cComm->ctx = ctx;
  cComm->nranks = nranks;
  cComm->rank = rank;
  cComm->abortFlag = abortFlag;

  next = (cComm->rank + 1) % nranks;
  do {
    if (cComm->sendComm == NULL) {
      NCCLCHECKGOTO(ncclIbConnectImpl(ctx, lComm->dev, handles[next], &cComm->sendComm, NULL, /*nQpsPerDev*/ 1,
                                      ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO ? ncclParamGinIbTc() : ncclParamIbTc()),
                    ret, fail);
    }
    if (cComm->recvComm == NULL) {
      NCCLCHECKGOTO(ncclIbAcceptImpl(lComm, &cComm->recvComm, NULL, /*nQpsPerDev*/ 1), ret, fail);
    }
    if (ncclGinIbAborted(abortFlag)) {
      INFO(NCCL_NET, "NET/IB/GIN: connect aborted on rank %d/%d", rank, nranks);
      ret = ncclInternalError;
      goto fail;
    }
  } while (cComm->sendComm == NULL || cComm->recvComm == NULL);

  cComm->getProperties = (ncclResult_t (*)(int dev, void* props))ncclIbGetProperties;
  cComm->allGather = ncclGinIbAllGather;
  cComm->allToAll = ncclGinIbAllToAll;
  cComm->getGidIndex = ncclIbGetGidIndex;
  cComm->dev = lComm->dev;

  cComm->ib.context = ncclIbDevs[cComm->dev].context;
  cComm->ib.pd = ncclIbDevs[cComm->dev].pd;

  *collComm = cCommArray;
  return ncclSuccess;

fail:
  if (cComm->recvComm) ncclNetIb.closeRecv(cComm->recvComm);
  if (cComm->sendComm) ncclNetIb.closeSend(cComm->sendComm);
  free(cCommArray);
  return ret;
}

static ncclResult_t ncclGinIbWoFree(struct ncclGinIbCollComm* cComm);

ncclResult_t ncclGinIbCloseColl(void* collComm) {
  struct ncclGinIbCollComm* cCommArray = (struct ncclGinIbCollComm*)collComm;
  if (!cCommArray) return ncclSuccess;

  struct ncclGinIbCollComm* cComm = cCommArray;
  NCCLCHECK(ncclGinIbWoFree(cComm));
  if (cComm->recvComm) {
    NCCLCHECK(ncclNetIb.closeRecv(cComm->recvComm));
    cComm->recvComm = NULL;
  }

  if (cComm->sendComm) {
    NCCLCHECK(ncclNetIb.closeSend(cComm->sendComm));
    cComm->sendComm = NULL;
  }

  memset(cComm, 0, sizeof(*cComm));

  free(cCommArray);
  return ncclSuccess;
}

#if !defined(__HIP_PLATFORM_AMD__)
#include "gdaki/gin_host_gdaki.h"

ncclResult_t ncclGinIbGdakiInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  return ncclGinIbInitType(ctx, commId, logFunction, NCCL_GIN_TYPE_GDAKI);
}

ncclResult_t ncclGinIbGdakiDevices(int* ndev) {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  *ndev = ncclGinIbGdakiNDevs;
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiGetGinProperties(ncclGinProperties_t* ginProps) {
  ginProps->supportsStrongSignals = true;
  ginProps->supportsVASignals = true;
  ginProps->barrierOptions = NCCL_GIN_BARRIER_DEFAULT;
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiGetProperties(int dev, ncclNetProperties_t* props) {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  if (dev >= ncclGinIbGdakiNDevs) {
    WARN("NET/IB : Requested properties for GIN GDAKI NIC %d, only %d GIN GDAKI NICs have been created", dev,
         ncclGinIbGdakiNDevs);
    return ncclInvalidUsage;
  }
  NCCLCHECK(ncclIbGetPhysProperties(ncclGinIbGdakiDevIndexes[dev], props));
  props->netDeviceType = NCCL_NET_DEVICE_GIN_GDAKI;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  return ncclNetIb.listen(ctx, ncclGinIbGdakiDevIndexes[dev], opaqueHandle, listenComm);
}

static ncclResult_t ncclGinIbGdakiValidateDeviceSupport(struct ncclGinIbCollComm* cComm) {
  ncclResult_t status = ncclSuccess;
  int* rankSupported = nullptr;
  int localSupported = 1;
  int allSupported = 1;

  if (ncclGinIbGdrGpuSupport(true) != ncclSuccess) localSupported = 0;
  if (ncclGinGdakiCheckDeviceSupport(cComm) != ncclSuccess) localSupported = 0;

  NCCLCHECKGOTO(ncclIbMalloc((void**)&rankSupported, cComm->nranks * sizeof(*rankSupported)), status, out);
  NCCLCHECKGOTO(cComm->allGather(cComm, &localSupported, rankSupported, sizeof(localSupported)), status, out);

  for (int r = 0; r < cComm->nranks; r++) {
    allSupported &= rankSupported[r];
  }

  if (!allSupported) {
    cComm->gdakiUnsupported = true;
  }

out:
  if (rankSupported) free(rankSupported);
  return status;
}

ncclResult_t ncclGinIbGdakiConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                                   volatile uint32_t* abortFlag) {
  NCCLCHECK(ncclGinIbConnect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag));

  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)*collComm;
  cComm->getProperties = (ncclResult_t (*)(int dev, void* props))ncclGinIbGdakiGetProperties;
  NCCLCHECK(ncclGinIbGdakiValidateDeviceSupport(cComm));
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiCreateContext(void* collComm, ncclGinConfig_t* config, void** ginCtx,
                                         ncclNetDeviceHandle_t** devHandle) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;

  if (cComm->gdakiUnsupported) return ncclInvalidUsage;

  if (ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO) config->trafficClass = ncclParamGinIbTc();
  else if (ncclParamIbTc() != NCCL_PARAM_VAL_AUTO) config->trafficClass = ncclParamIbTc();

  NCCLCHECK(ncclGinGdakiCreateContext(cComm, config, ginCtx, devHandle));

  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags,
                                    void** mhandle, void** ginHandle) {
  return ncclGinGdakiRegMrSym((struct ncclGinIbCollComm*)collComm, data, size, type, mr_flags, mhandle, ginHandle);
}

ncclResult_t ncclGinIbGdakiDeregMrSym(void* collComm, void* mhandle) {
  return ncclGinGdakiDeregMrSym((struct ncclGinIbCollComm*)collComm, mhandle);
}

ncclResult_t ncclGinIbGdakiDestroyContext(void* ginCtx) {
  return ncclGinGdakiDestroyContext(ginCtx);
}

ncclResult_t ncclGinIbGdakiProgress(void* collComm) {
  return ncclGinGdakiProgress(collComm);
}

ncclResult_t ncclGinIbGdakiQueryLastError(void* ginCtx, bool* hasError) {
  return ncclGinGdakiQueryLastError(ginCtx, hasError);
}

ncclGin_t ncclGinIbGdaki = {"GIN_IB_GDAKI",
                            ncclGinIbGdakiInit,
                            ncclGinIbGdakiDevices,
                            ncclGinIbGdakiGetGinProperties,
                            ncclGinIbGdakiGetProperties,
                            ncclGinIbGdakiListen,
                            ncclGinIbGdakiConnect,
                            ncclGinIbGdakiCreateContext,
                            ncclGinIbGdakiRegMrSym,
                            NULL, // regMrSymDmaBuf
                            ncclGinIbGdakiDeregMrSym,
                            ncclGinIbGdakiDestroyContext,
                            ncclGinIbCloseColl,
                            ncclIbCloseListen,
                            ncclGinIbGdakiProgress,
                            ncclGinIbGdakiQueryLastError,
                            ncclGinIbFinalize};
#endif // !defined(__HIP_PLATFORM_AMD__)

struct ncclRmaIbProxyMrHandle {
  struct ncclIbMrHandle* mrHandle;
  uintptr_t* base_vas;
  uint32_t* rkeys;
  // Write-only signals: the index of this MR in each rank's ncclGinIbWoCollState::mrs, and the
  // running value of every signal word of this MR that a peer signaled.
  uint32_t* woOrdinals;
  uint32_t woOrdinal;
  std::unordered_map<uint64_t, uint64_t>* woShadow;
};

// Write-only signals (RCCL_GIN_WRITE_ONLY) for NICs that execute only RDMA WRITE and WRITE_WITH_IMM.
// The sender posts a WRITE_WITH_IMM of a {value, key} descriptor into its ring on the target, behind
// the put. The target proxy adds the value to its host copy of the signal and writes the sum into the
// signal word with a loopback RDMA WRITE (RO=0, so it lands after the put), so only the owner ever
// writes a signal word. A ring slot is reused only after the receive posted for it was consumed, and
// the target reposts a receive only after reading the slot, hence more slots than posted receives.
#define NCCL_GIN_WO_RING_SLOTS 512
#define NCCL_GIN_WO_RECVS 64
#define NCCL_GIN_WO_LOOP_SLOTS 256
#define NCCL_GIN_WO_RECV_WR_ID (UINT64_MAX - 2)
#define NCCL_GIN_WO_LOOP_WR_ID (UINT64_MAX - 3)
#define NCCL_GIN_WO_OFFSET_BITS 48
#define NCCL_GIN_WO_MAX_MRS (1u << (64 - NCCL_GIN_WO_OFFSET_BITS))
static_assert(NCCL_GIN_WO_RING_SLOTS > NET_IB_MAX_REQUESTS, "ring must outnumber pre-posted receives");
static_assert(NCCL_GIN_WO_RING_SLOTS > NCCL_GIN_WO_RECVS, "ring must outnumber posted receives");

struct ncclGinIbWoDesc {
  uint64_t value;
  uint64_t key;  // MR ordinal on the target << NCCL_GIN_WO_OFFSET_BITS | signal offset / 8
};

struct ncclGinIbWoCollState {
  std::mutex mutex;
  std::vector<struct ncclRmaIbProxyMrHandle*> mrs;
  // Self connection carrying the signal writes, shared by all contexts so writes to one word stay in order.
  void* loopSend;
  void* loopRecv;
  uint64_t* loopSnap;
  struct ibv_mr* loopSnapMr;
  uint64_t loopPosted;
  uint64_t loopDone;
};

RCCL_PARAM(GinWriteOnly, "GIN_WRITE_ONLY", -1);

static inline bool ncclGinIbWoKey(uint32_t ordinal, uint64_t offset, uint64_t* key) {
  if (ordinal >= NCCL_GIN_WO_MAX_MRS || (offset & 7) || (offset >> (NCCL_GIN_WO_OFFSET_BITS + 3))) return false;
  *key = ((uint64_t)ordinal << NCCL_GIN_WO_OFFSET_BITS) | (offset >> 3);
  return true;
}

static inline void ncclGinIbWoKeyDecode(uint64_t key, uint32_t* ordinal, uint64_t* offset) {
  *ordinal = (uint32_t)(key >> NCCL_GIN_WO_OFFSET_BITS);
  *offset = (key & ((1ULL << NCCL_GIN_WO_OFFSET_BITS) - 1)) << 3;
}

// True if one of the NICs behind dev reports no RDMA atomics.
static ncclResult_t ncclGinIbWoNicLacksAtomics(int dev, int* lacks) {
  *lacks = 0;
  if (dev < 0 || dev >= ncclNMergedIbDevs) return ncclSuccess;
  struct ncclIbMergedDev* mDev = &ncclIbMergedDevs[dev];
  for (int i = 0; i < mDev->vProps.ndevs; i++) {
    struct ibv_device_attr attr;
    memset(&attr, 0, sizeof(attr));
    NCCLCHECK(wrap_ibv_query_device(ncclIbDevs[mDev->vProps.devs[i]].context, &attr));
    if (attr.atomic_cap == IBV_ATOMIC_NONE) *lacks = 1;
  }
  return ncclSuccess;
}

static ncclResult_t ncclGinIbWoDecide(struct ncclGinIbCollComm* cComm, int localNeed, int64_t mode, bool* enable) {
  int* need = NULL;
  ncclResult_t ret = ncclSuccess;
  *enable = false;
  NCCLCHECK(ncclIbMalloc((void**)&need, cComm->nranks * sizeof(int)));
  NCCLCHECKGOTO(cComm->allGather(cComm, &localNeed, need, sizeof(int)), ret, out);
  for (int r = 0; r < cComm->nranks; r++) *enable |= need[r] != 0;
  if (*enable && mode == 0) WARN("NET/IB/GIN: RCCL_GIN_WRITE_ONLY=0 ignored, another rank needs write-only signals");
out:
  free(need);
  return ret;
}

static ncclResult_t ncclGinIbWoLoopClose(struct ncclGinIbWoCollState* wo) {
  if (wo->loopSnapMr) NCCLCHECK(wrap_ibv_dereg_mr(wo->loopSnapMr));
  wo->loopSnapMr = NULL;
  if (wo->loopSend) NCCLCHECK(ncclNetIb.closeSend(wo->loopSend));
  wo->loopSend = NULL;
  if (wo->loopRecv) NCCLCHECK(ncclNetIb.closeRecv(wo->loopRecv));
  wo->loopRecv = NULL;
  free(wo->loopSnap);
  wo->loopSnap = NULL;
  return ncclSuccess;
}

static ncclResult_t ncclGinIbWoFree(struct ncclGinIbCollComm* cComm) {
  if (cComm->wo == NULL) return ncclSuccess;
  ncclResult_t ret = ncclGinIbWoLoopClose(cComm->wo);
  delete cComm->wo;
  cComm->wo = NULL;
  cComm->writeOnly = false;
  return ret;
}

// Runs right after ncclGinIbConnect, so the ring neighbor's connection is already accepted and the
// only connection pending on lComm is this rank's own.
static ncclResult_t ncclGinIbWoConnect(struct ncclGinIbCollComm* cComm, void* handles[],
                                       struct ncclIbListenComm* lComm) {
  int64_t mode = rcclParamGinWriteOnly();
  int localNeed = mode > 0;
  if (mode < 0) NCCLCHECK(ncclGinIbWoNicLacksAtomics(cComm->dev, &localNeed));
  bool enable;
  NCCLCHECK(ncclGinIbWoDecide(cComm, localNeed, mode, &enable));
  if (!enable) return ncclSuccess;

  struct ncclGinIbWoCollState* wo = new ncclGinIbWoCollState();
  cComm->wo = wo;
  cComm->writeOnly = true;
  int tc = ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO ? ncclParamGinIbTc() : ncclParamIbTc();
  do {
    if (wo->loopSend == NULL) {
      NCCLCHECK(ncclIbConnectImpl(cComm->ctx, cComm->dev, handles[cComm->rank], &wo->loopSend, NULL, 1, tc));
    }
    if (wo->loopRecv == NULL) NCCLCHECK(ncclIbAcceptImpl(lComm, &wo->loopRecv, NULL, 1));
    if (ncclGinIbAborted(cComm->abortFlag)) return ncclInternalError;
  } while (wo->loopSend == NULL || wo->loopRecv == NULL);

  struct ncclIbSendComm* loop = (struct ncclIbSendComm*)wo->loopSend;
  NCCLCHECK(ncclIbMalloc((void**)&wo->loopSnap, NCCL_GIN_WO_LOOP_SLOTS * sizeof(uint64_t)));
  NCCLCHECK(wrap_ibv_reg_mr(&wo->loopSnapMr, loop->devs[0].base.pd, wo->loopSnap,
                            NCCL_GIN_WO_LOOP_SLOTS * sizeof(uint64_t), IBV_ACCESS_LOCAL_WRITE));
  if (cComm->rank == 0) {
    INFO(NCCL_INIT | NCCL_NET, "NET/IB/GIN: write-only signals (RDMA WRITE_WITH_IMM, no atomics/reads)%s",
         mode > 0 ? " forced by RCCL_GIN_WRITE_ONLY=1" : ", a NIC reports no RDMA atomics");
  }
  return ncclSuccess;
}

// Adds the MR to the table the target uses to resolve descriptor keys; collective.
static ncclResult_t ncclGinIbWoTrackMr(struct ncclGinIbCollComm* cComm, struct ncclRmaIbProxyMrHandle* mh) {
  struct ncclGinIbWoCollState* wo = cComm->wo;
  mh->woShadow = new std::unordered_map<uint64_t, uint64_t>();
  NCCLCHECK(ncclCalloc(&mh->woOrdinals, cComm->nranks));
  {
    std::lock_guard<std::mutex> lock(wo->mutex);
    size_t slot = 0;
    while (slot < wo->mrs.size() && wo->mrs[slot] != NULL) slot++;
    if (slot >= NCCL_GIN_WO_MAX_MRS) {
      WARN("NET/IB/GIN: more than %u memory regions registered with write-only signals", NCCL_GIN_WO_MAX_MRS);
      return ncclInternalError;
    }
    if (slot == wo->mrs.size()) wo->mrs.push_back(NULL);
    wo->mrs[slot] = mh;
    mh->woOrdinal = (uint32_t)slot;
  }
  NCCLCHECK(cComm->allGather(cComm, &mh->woOrdinal, mh->woOrdinals, sizeof(uint32_t)));
  return ncclSuccess;
}

static void ncclGinIbWoUntrackMr(struct ncclGinIbCollComm* cComm, struct ncclRmaIbProxyMrHandle* mh) {
  if (mh->woShadow == NULL) return;
  {
    std::lock_guard<std::mutex> lock(cComm->wo->mutex);
    if (mh->woOrdinal < cComm->wo->mrs.size() && cComm->wo->mrs[mh->woOrdinal] == mh)
      cComm->wo->mrs[mh->woOrdinal] = NULL;
  }
  delete mh->woShadow;
  mh->woShadow = NULL;
  free(mh->woOrdinals);
  mh->woOrdinals = NULL;
}

ncclResult_t ncclRmaIbProxyInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  return ncclGinIbInitType(ctx, commId, logFunction, ncclParamGinType());
}

ncclResult_t ncclRmaIbProxyGetRmaProperties(void* collComm, ncclRmaProperties_t* rmaProps) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // Relaxed-ordering writes can land after a later signal.
  (void)cComm;
  rmaProps->flushesAllPutsOnAnySignal = false;
#else
  rmaProps->flushesAllPutsOnAnySignal = ncclNetIbDevIsMlx5(cComm->dev);
#endif
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyGetProperties(int dev, ncclNetProperties_t* props) {
  NCCLCHECK(ncclNetIb.getProperties(dev, props));
  props->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                                   volatile uint32_t* abortFlag) {
  // Check the current GPU supports GDR
  NCCLCHECK(ncclGinIbGdrGpuSupport(/*gdaki*/ false));

  // Connect.
  NCCLCHECK(ncclGinIbConnect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag));
  ncclResult_t ret = ncclGinIbWoConnect((struct ncclGinIbCollComm*)*collComm, handles,
                                        (struct ncclIbListenComm*)listenComm);
  if (ret != ncclSuccess) {
    (void)ncclGinIbCloseColl(*collComm);
    *collComm = NULL;
  }
  return ret;
}

#define NCCL_RMA_MAX_IB_WRS_PER_OP 2  // put+Signal (2 wrs)
#define NCCL_RMA_IB_WR_BATCHSIZE 64
NCCL_PARAM(RmaIbWrBatchsize, "RMA_IB_WR_BATCHSIZE", NCCL_RMA_IB_WR_BATCHSIZE);

struct ncclRmaIbProxyWrBatch {
  struct ibv_qp* qp;
  int nWrs;
  struct ibv_send_wr wrs[NCCL_RMA_IB_WR_BATCHSIZE];
  struct ibv_sge sges[NCCL_RMA_IB_WR_BATCHSIZE];
};

struct ncclRmaIbProxyCtx {
  void** fullRecvComm;
  void** fullSendComm;
  int rank, nranks;
  int nContexts;
  int wrBatchsize;
  struct ncclRmaIbProxyWrBatch batch;
  struct ncclGinIbCollComm* cComm;
  bool writeOnly;
  // Write-only signals: rings (nranks * NCCL_GIN_WO_RING_SLOTS, indexed by sender) then send-side
  // descriptors (nranks * NET_IB_MAX_REQUESTS, indexed by target and request).
  struct ncclGinIbWoDesc* woBuf;
  struct ncclRmaIbProxyMrHandle* woMr;
  uint64_t* woSendSeq;
  uint64_t* woRecvSeq;
};

static ncclResult_t ncclRmaIbProxyRegMrSymImpl(struct ncclGinIbCollComm* cComm, void* data, size_t size, int type,
                                               uint64_t offset, int fd, uint64_t mr_flags, bool woTrack,
                                               void** mhandle);
ncclResult_t ncclRmaIbProxyDeregMrSym(void* collComm, void* mhandle);

static ncclResult_t ncclGinIbWoPostRecv(struct ncclIbRecvComm* comm) {
  struct ibv_recv_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = NCCL_GIN_WO_RECV_WR_ID;
  return ncclIbPostRecvWorkRequest(comm->base.qps[0].qp, &wr);
}

static ncclResult_t ncclGinIbWoCreateContext(struct ncclGinIbCollComm* cComm, struct ncclRmaIbProxyCtx* gc) {
  int nranks = cComm->nranks;
  size_t bufBytes = (size_t)nranks * (NCCL_GIN_WO_RING_SLOTS + NET_IB_MAX_REQUESTS) * sizeof(struct ncclGinIbWoDesc);
  NCCLCHECK(ncclIbMalloc((void**)&gc->woBuf, bufBytes));
  NCCLCHECK(ncclRmaIbProxyRegMrSymImpl(cComm, gc->woBuf, bufBytes, NCCL_PTR_HOST, 0, -1, NCCL_NET_MR_FLAG_FORCE_SO,
                                       /*woTrack*/ false, (void**)&gc->woMr));
  NCCLCHECK(ncclCalloc(&gc->woSendSeq, nranks));
  NCCLCHECK(ncclCalloc(&gc->woRecvSeq, nranks));
  for (int p = 0; p < nranks; p++) {
    struct ncclIbRecvComm* rComm = (struct ncclIbRecvComm*)gc->fullRecvComm[p];
    // Pre-posted receives (NET_IB_MAX_REQUESTS of them) are consumed and reposted the same way.
    if (rComm == NULL || rComm->prepostReceiveWorkRequests) continue;
    for (int i = 0; i < NCCL_GIN_WO_RECVS; i++) NCCLCHECK(ncclGinIbWoPostRecv(rComm));
  }
  gc->writeOnly = true;
  return ncclSuccess;
}

static ncclResult_t ncclGinIbWoDestroyContext(struct ncclRmaIbProxyCtx* gc) {
  if (gc->woMr) NCCLCHECK(ncclRmaIbProxyDeregMrSym(gc->cComm, gc->woMr));
  gc->woMr = NULL;
  free(gc->woBuf);
  free(gc->woSendSeq);
  free(gc->woRecvSeq);
  gc->woBuf = NULL;
  gc->woSendSeq = gc->woRecvSeq = NULL;
  return ncclSuccess;
}

static ncclResult_t ncclGinIbWoPollLoop(struct ncclGinIbWoCollState* wo) {
  struct ncclIbSendComm* loop = (struct ncclIbSendComm*)wo->loopSend;
  struct ibv_wc wc[16];
  int n = 0;
  NCCLCHECK(wrap_ibv_poll_cq(loop->devs[0].base.cq, 16, wc, &n));
  for (int i = 0; i < n; i++) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      WARN("NET/IB/GIN: write-only signal write failed: status=%d opcode=%d vendor err %u", wc[i].status,
           wc[i].opcode, wc[i].vendor_err);
      return ncclRemoteError;
    }
    wo->loopDone++;
  }
  return ncclSuccess;
}

// Adds a received signal to its word and writes the new value; caller holds wo->mutex.
static ncclResult_t ncclGinIbWoApply(struct ncclGinIbWoCollState* wo, int localRank, uint64_t key, uint64_t add) {
  uint32_t ordinal;
  uint64_t offset;
  ncclGinIbWoKeyDecode(key, &ordinal, &offset);
  struct ncclRmaIbProxyMrHandle* mh = ordinal < wo->mrs.size() ? wo->mrs[ordinal] : NULL;
  if (mh == NULL) {
    WARN("NET/IB/GIN: write-only signal to unregistered memory region %u (offset %lu)", ordinal, offset);
    return ncclInternalError;
  }
  uint64_t value = ((*mh->woShadow)[offset] += add);

  while (wo->loopPosted - wo->loopDone >= NCCL_GIN_WO_LOOP_SLOTS) NCCLCHECK(ncclGinIbWoPollLoop(wo));
  uint64_t* snap = wo->loopSnap + (wo->loopPosted % NCCL_GIN_WO_LOOP_SLOTS);
  *snap = value;

  struct ibv_sge sge;
  sge.addr = (uintptr_t)snap;
  sge.length = sizeof(uint64_t);
  sge.lkey = wo->loopSnapMr->lkey;
  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = NCCL_GIN_WO_LOOP_WR_ID;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.wr.rdma.remote_addr = mh->base_vas[localRank] + offset;
  wr.wr.rdma.rkey = mh->rkeys[localRank];
  struct ibv_send_wr* bad_wr;
  NCCLCHECK(wrap_ibv_post_send(((struct ncclIbSendComm*)wo->loopSend)->base.qps[0].qp, &wr, &bad_wr));
  wo->loopPosted++;
  return ncclSuccess;
}

static ncclResult_t ncclGinIbWoPollRecvs(struct ncclRmaIbProxyCtx* gc) {
  struct ncclGinIbWoCollState* wo = gc->cComm->wo;
  for (int p = 0; p < gc->nranks; p++) {
    struct ncclIbRecvComm* rComm = (struct ncclIbRecvComm*)gc->fullRecvComm[p];
    if (rComm == NULL) continue;
    struct ibv_wc wc[16];
    int n = 0;
    // Drain the CQ so posted receives are replenished before senders run out of them.
    do {
      NCCLCHECK(wrap_ibv_poll_cq(rComm->devs[0].base.cq, 16, wc, &n));
      for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
          WARN("NET/IB/GIN: write-only signal from rank %d failed: status=%d opcode=%d vendor err %u", p,
               wc[i].status, wc[i].opcode, wc[i].vendor_err);
          return ncclRemoteError;
        }
        if (wc[i].opcode != IBV_WC_RECV_RDMA_WITH_IMM) continue;
        uint64_t seq = gc->woRecvSeq[p]++;
        if (ntohl(wc[i].imm_data) != (uint32_t)seq) {
          WARN("NET/IB/GIN: write-only signal from rank %d out of sequence: got %u, expected %u", p,
               ntohl(wc[i].imm_data), (uint32_t)seq);
          return ncclInternalError;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        struct ncclGinIbWoDesc desc = gc->woBuf[(size_t)p * NCCL_GIN_WO_RING_SLOTS + seq % NCCL_GIN_WO_RING_SLOTS];
        NCCLCHECK(ncclGinIbWoPostRecv(rComm));
        std::lock_guard<std::mutex> lock(wo->mutex);
        NCCLCHECK(ncclGinIbWoApply(wo, gc->rank, desc.key, desc.value));
      }
    } while (n == 16);
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyRmaProgress(void* rmaCtx) {
  struct ncclRmaIbProxyCtx* gc = (struct ncclRmaIbProxyCtx*)rmaCtx;
  if (!gc[0].writeOnly) return ncclSuccess;
  for (int c = 0; c < gc[0].nContexts; c++) NCCLCHECK(ncclGinIbWoPollRecvs(&gc[c]));
  std::lock_guard<std::mutex> lock(gc[0].cComm->wo->mutex);
  return ncclGinIbWoPollLoop(gc[0].cComm->wo);
}

// Fills the signal work request of a put-with-signal: a WRITE_WITH_IMM of the descriptor into this
// rank's ring on the target, in place of the atomic.
static ncclResult_t ncclGinIbWoBuildSignal(struct ncclRmaIbProxyCtx* gc, uint32_t rank, int reqIdx,
                                           struct ncclRmaIbProxyMrHandle* signalMr, uint64_t signalOff,
                                           uint64_t add, struct ibv_send_wr* wr, struct ibv_sge* sge) {
  uint64_t key;
  if (signalMr->woOrdinals == NULL || !ncclGinIbWoKey(signalMr->woOrdinals[rank], signalOff, &key)) {
    WARN("NET/IB/GIN: signal at offset %lu cannot be sent as a write-only signal", signalOff);
    return ncclInternalError;
  }
  struct ncclGinIbWoDesc* desc =
    gc->woBuf + (size_t)gc->nranks * NCCL_GIN_WO_RING_SLOTS + (size_t)rank * NET_IB_MAX_REQUESTS + reqIdx;
  desc->value = add;
  desc->key = key;
  uint64_t seq = gc->woSendSeq[rank]++;
  wr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr->imm_data = htonl((uint32_t)seq);
  wr->wr.rdma.remote_addr = gc->woMr->base_vas[rank] +
                            ((size_t)gc->rank * NCCL_GIN_WO_RING_SLOTS + seq % NCCL_GIN_WO_RING_SLOTS) * sizeof(*desc);
  wr->wr.rdma.rkey = gc->woMr->rkeys[rank];
  sge->addr = (uintptr_t)desc;
  sge->length = sizeof(*desc);
  sge->lkey = gc->woMr->mrHandle->mrs[0]->lkey;
  return ncclSuccess;
}

// Ring the doorbell for the pending chain, if any.
static ncclResult_t ncclRmaIbProxyPostBatch(struct ncclRmaIbProxyCtx* ctx) {
  struct ncclRmaIbProxyWrBatch* batch = &ctx->batch;
  if (batch->nWrs == 0) return ncclSuccess;  // no wrs to post

  // make sure the last wr is signaled and NULL-terminated
  batch->wrs[batch->nWrs - 1].send_flags |= IBV_SEND_SIGNALED;
  batch->wrs[batch->nWrs - 1].next = NULL;

  struct ibv_send_wr* bad_wr;
  NCCLCHECK(wrap_ibv_post_send(batch->qp, &batch->wrs[0], &bad_wr));

  // reset the batch
  batch->nWrs = 0;
  batch->qp = NULL;
  return ncclSuccess;
}

// allocate a slot (memset to 0)
static ncclResult_t ncclRmaIbProxyReserveWrs(struct ncclRmaIbProxyCtx* ctx, struct ibv_qp* qp, int nWrs,
                                             struct ibv_send_wr** wrs, struct ibv_sge** sges) {
  struct ncclRmaIbProxyWrBatch* batch = &ctx->batch;
  if (batch->nWrs && (batch->qp != qp || batch->nWrs + nWrs > ctx->wrBatchsize)) {
    NCCLCHECK(ncclRmaIbProxyPostBatch(ctx));
  }
  batch->qp = qp;
  *wrs = batch->wrs + batch->nWrs;
  *sges = batch->sges + batch->nWrs;
  memset(*wrs, 0, nWrs * sizeof(struct ibv_send_wr));
  memset(*sges, 0, nWrs * sizeof(struct ibv_sge));
  return ncclSuccess;
}

// fill the slot (link the wrs)
static ncclResult_t ncclRmaIbProxyCommitWrs(struct ncclRmaIbProxyCtx* ctx, int nWrs, bool aggregate) {
  struct ncclRmaIbProxyWrBatch* batch = &ctx->batch;
  for (int i = 0; i < nWrs; i++) {
    batch->wrs[batch->nWrs + i].next = batch->wrs + batch->nWrs + i + 1;
  }
  batch->nWrs += nWrs;

  // in case we don't have enough space to fit the next put+signal
  if (!aggregate || batch->nWrs + NCCL_RMA_MAX_IB_WRS_PER_OP > ctx->wrBatchsize) {
    NCCLCHECK(ncclRmaIbProxyPostBatch(ctx));
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyCreateContext(void* collComm, ncclRmaConfig_t* config, void** rmaCtx) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  // Make sure all QP we create use the provided traffic class.
  ncclIbSetTrafficClass(cComm->ctx, config->trafficClass);

  int nranks;
  struct ncclRmaIbProxyCtx* rmaProxyCtx = NULL;
  *rmaCtx = NULL;
  NCCLCHECK(ncclCalloc(&rmaProxyCtx, config->nContexts));
  rmaProxyCtx[0].nContexts = config->nContexts;
  rmaProxyCtx[0].nranks = nranks = cComm->nranks;

  int64_t wrBatchsize = ncclParamRmaIbWrBatchsize();
  if (wrBatchsize < NCCL_RMA_MAX_IB_WRS_PER_OP) {
    wrBatchsize = NCCL_RMA_MAX_IB_WRS_PER_OP;
    INFO(NCCL_INIT, "RMA: NCCL_RMA_IB_WR_BATCHSIZE is less than (%d), setting to %ld", NCCL_RMA_MAX_IB_WRS_PER_OP,
         wrBatchsize);
  }
  if (wrBatchsize > NCCL_RMA_IB_WR_BATCHSIZE) {
    wrBatchsize = NCCL_RMA_IB_WR_BATCHSIZE;
    INFO(NCCL_INIT, "RMA: NCCL_RMA_IB_WR_BATCHSIZE is greater than (%d), setting to %ld", NCCL_RMA_IB_WR_BATCHSIZE,
         wrBatchsize);
  }

  void* lComm = NULL;
  char *handle = NULL, *handles = NULL;
  NCCLCHECKGOTO(ncclIbMalloc((void**)&handles, NCCL_NET_HANDLE_MAXSIZE * cComm->nranks), ret, end);
  handle = handles + NCCL_NET_HANDLE_MAXSIZE * cComm->rank;

  NCCLCHECKGOTO(ncclNetIb.listen(cComm->ctx, cComm->dev, handle, &lComm), ret, end);
  NCCLCHECKGOTO(cComm->allGather(cComm, handle, handles, NCCL_NET_HANDLE_MAXSIZE), ret, end);

  for (int c = 0; c < config->nContexts; c++) {
    struct ncclRmaIbProxyCtx* gc = rmaProxyCtx + c;
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->fullSendComm, sizeof(void*) * nranks), ret, end);
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->fullRecvComm, sizeof(void*) * nranks), ret, end);
    gc->rank = cComm->rank;
    gc->nranks = nranks;
    gc->cComm = cComm;
    gc->wrBatchsize = (int)wrBatchsize;

    // iterate through all ranks and barrier on each round to handle non-uniform peer counts across ranks.
    for (int i = 0; i < nranks; i++) {
      int connectPeer = (cComm->rank + i) % nranks;
      int acceptPeer = (cComm->rank - i + nranks) % nranks;

      // Always connect to self. The self-QP in self-recvComm is used in iFlush.
      bool wantConnect = (connectPeer == cComm->rank);
      bool wantAccept = (acceptPeer == cComm->rank);

      if (config->peerArrayCount > 0) {
        wantConnect |= (bool)bsearch(&connectPeer, config->peerArray, config->peerArrayCount, sizeof(int), compareInts);
        wantAccept |= (bool)bsearch(&acceptPeer, config->peerArray, config->peerArrayCount, sizeof(int), compareInts);
      }

      do {
        if (wantConnect && gc->fullSendComm[connectPeer] == NULL) {
          NCCLCHECKGOTO(ncclIbConnectImpl(cComm->ctx, cComm->dev, handles + NCCL_NET_HANDLE_MAXSIZE * connectPeer,
                                          &gc->fullSendComm[connectPeer], NULL, /*nQpsPerDev*/ 1,
                                          ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO ? ncclParamGinIbTc() :
                                                                                      ncclParamIbTc()),
                        ret, end);
        }
        if (wantAccept && gc->fullRecvComm[acceptPeer] == NULL) {
          NCCLCHECKGOTO(ncclIbAcceptImpl(lComm, &gc->fullRecvComm[acceptPeer], NULL, /*nQpsPerDev*/ 1), ret, end);
        }
        if (ncclGinIbAborted(cComm->abortFlag)) {
          INFO(NCCL_NET, "NET/IB/GIN: proxy context connect aborted on rank %d/%d (peers %d/%d)", cComm->rank, nranks,
               connectPeer, acceptPeer);
          ret = ncclInternalError;
          goto end;
        }
      } while ((wantConnect && gc->fullSendComm[connectPeer] == NULL) ||
               (wantAccept && gc->fullRecvComm[acceptPeer] == NULL));
      NCCLCHECKGOTO(ncclGinIbP2PBarrier(cComm), ret, end);
    }
    if (cComm->writeOnly) {
      NCCLCHECKGOTO(ncclGinIbWoCreateContext(cComm, gc), ret, end);
      // Receives are posted before any peer sends a signal.
      NCCLCHECKGOTO(ncclGinIbP2PBarrier(cComm), ret, end);
    }
  }

end:
  free(handles);
  if (lComm) ncclNetIb.closeListen(lComm);
  if (ret != ncclSuccess) free(rmaProxyCtx);
  else *rmaCtx = rmaProxyCtx;
  return ret;
}

ncclResult_t ncclRmaIbProxyDestroyContext(void* rmaCtx) {
  struct ncclRmaIbProxyCtx* gc = (struct ncclRmaIbProxyCtx*)rmaCtx;
  int nContexts = gc[0].nContexts;
  int nranks = gc[0].nranks;
  for (int c = 0; c < nContexts; c++) {
    NCCLCHECK(ncclRmaIbProxyPostBatch(&gc[c]));
    if (gc[c].fullRecvComm) {
      for (int i = 0; i < nranks; i++) {
        NCCLCHECK(ncclNetIb.closeRecv(gc[c].fullRecvComm[i]));
      }
      free(gc[c].fullRecvComm);
      gc[c].fullRecvComm = NULL;
    }

    if (gc[c].fullSendComm) {
      for (int i = 0; i < nranks; i++) {
        NCCLCHECK(ncclNetIb.closeSend(gc[c].fullSendComm[i]));
      }
      free(gc[c].fullSendComm);
      gc[c].fullSendComm = NULL;
    }
    NCCLCHECK(ncclGinIbWoDestroyContext(&gc[c]));
  }
  return ncclSuccess;
}

static ncclResult_t ncclRmaIbProxyRegMrSymImpl(struct ncclGinIbCollComm* cComm, void* data, size_t size, int type,
                                               uint64_t offset, int fd, uint64_t mr_flags, bool woTrack,
                                               void** mhandle) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaIbProxyMrHandle* rmaMrHandle = NULL;
  NCCLCHECKGOTO(ncclCalloc(&rmaMrHandle, 1), ret, fail);

  NCCLCHECKGOTONOWARN(ncclIbRegMrDmaBufInternal(cComm->recvComm, data, size, type, offset, fd, mr_flags,
                                                (void**)&rmaMrHandle->mrHandle),
                      ret, fail, NCCL_NET);

  NCCLCHECKGOTO(ncclCalloc(&rmaMrHandle->base_vas, cComm->nranks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&rmaMrHandle->rkeys, cComm->nranks), ret, fail);

  NCCLCHECKGOTO(cComm->allGather(cComm, &data, rmaMrHandle->base_vas, sizeof(uintptr_t)), ret, fail);
  NCCLCHECKGOTO(cComm->allGather(cComm, &rmaMrHandle->mrHandle->mrs[0]->rkey, rmaMrHandle->rkeys, sizeof(uint32_t)),
                ret, fail);
  if (woTrack) NCCLCHECKGOTO(ncclGinIbWoTrackMr(cComm, rmaMrHandle), ret, fail);

  *mhandle = rmaMrHandle;

  return ncclSuccess;
fail:
  if (rmaMrHandle) {
    if (woTrack) ncclGinIbWoUntrackMr(cComm, rmaMrHandle);
    if (rmaMrHandle->mrHandle) ncclNetIb.deregMr(cComm->recvComm, rmaMrHandle->mrHandle);
    free(rmaMrHandle->base_vas);
    free(rmaMrHandle->rkeys);
    free(rmaMrHandle);
  }
  return ret;
}

ncclResult_t ncclRmaIbProxyRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                          uint64_t mr_flags, void** mhandle) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  // Signal writes are RO=0 and must not pass the puts into any registered region.
  if (cComm->writeOnly) mr_flags |= NCCL_NET_MR_FLAG_FORCE_SO;
  return ncclRmaIbProxyRegMrSymImpl(cComm, data, size, type, offset, fd, mr_flags, cComm->writeOnly, mhandle);
}

ncclResult_t ncclRmaIbProxyRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags,
                                    void** mhandle) {
  return ncclRmaIbProxyRegMrSymDmaBuf(collComm, data, size, type, 0, -1, mr_flags, mhandle);
}

ncclResult_t ncclRmaIbProxyDeregMrSym(void* collComm, void* mhandle) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  struct ncclRmaIbProxyMrHandle* rmaMrHandle = (struct ncclRmaIbProxyMrHandle*)mhandle;

  ncclGinIbWoUntrackMr(cComm, rmaMrHandle);
  NCCLCHECK(ncclNetIb.deregMr(cComm->recvComm, rmaMrHandle->mrHandle));
  free(rmaMrHandle->base_vas);
  free(rmaMrHandle->rkeys);
  free(rmaMrHandle);
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyCloseColl(void* collComm) {
  free(collComm);
  return ncclSuccess;
}

static ncclResult_t ncclRmaIbProxyGetSendComm(struct ncclRmaIbProxyCtx* rmaProxyCtx, int rank,
                                              struct ncclIbSendComm** commPtr) {
  *commPtr = (struct ncclIbSendComm*)rmaProxyCtx->fullSendComm[rank];
  if (*commPtr == NULL) {
    WARN("RMA: trying to send to non-connected peer %d", rank);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}
static ncclResult_t ncclRmaIbProxyGetRecvComm(struct ncclRmaIbProxyCtx* rmaProxyCtx, int rank,
                                              struct ncclIbRecvComm** commPtr) {
  *commPtr = (struct ncclIbRecvComm*)rmaProxyCtx->fullRecvComm[rank];
  if (*commPtr == NULL) {
    WARN("RMA: trying to send to non-connected peer %d", rank);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIPut(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                uint64_t dstOff, void* dstMhandle, uint32_t rank, uint32_t optFlags, void** request) {
  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];

  struct ncclRmaIbProxyMrHandle* srcMrHandle = (struct ncclRmaIbProxyMrHandle*)srcMhandle;
  struct ncclRmaIbProxyMrHandle* dstMrHandle = (struct ncclRmaIbProxyMrHandle*)dstMhandle;

  void* srcPtr = (void*)(srcMrHandle->base_vas[rmaProxyCtx->rank] + srcOff);
  void* dstPtr = (void*)(dstMrHandle->base_vas[rank] + dstOff);
  uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
  uint32_t rkey = dstMrHandle->rkeys[rank];

  struct ncclIbSendComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetSendComm(rmaProxyCtx, rank, &comm));
  struct ncclIbQp* qp = &comm->base.qps[0];

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = rmaProxyCtx;
  req->type = NCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr* wr;
  struct ibv_sge* sge;

  // reserve empty wr and sge
  NCCLCHECK(ncclRmaIbProxyReserveWrs(rmaProxyCtx, qp->qp, 1, &wr, &sge));

  wr->opcode = IBV_WR_RDMA_WRITE;
  wr->wr_id = req - comm->base.reqs;
  wr->next = NULL;
  wr->wr.rdma.remote_addr = (uint64_t)dstPtr;
  wr->wr.rdma.rkey = rkey;
  wr->sg_list = sge;
  wr->num_sge = 1;

  sge->addr = (uintptr_t)srcPtr;  // Local buffer address
  sge->length = size;  // Size of the transfer
  sge->lkey = lkey;  // Local key

  NCCLCHECK(ncclRmaIbProxyCommitWrs(rmaProxyCtx, 1, optFlags & ncclRmaOptFlagsAggregateRequests));
  ncclIbAddEvent(req, qp->devIndex);

  *request = req;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIGet(void* rmaCtx, int context, uint64_t remoteOffset, void* remoteMhandle, size_t size,
                                uint64_t localOffset, void* localMhandle, uint32_t rank, uint32_t optFlags,
                                void** request) {
  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];
  if (rmaProxyCtx->writeOnly) {
    WARN("NET/IB/GIN: get is not supported with write-only signals (RCCL_GIN_WRITE_ONLY)");
    return ncclInvalidUsage;
  }

  struct ncclRmaIbProxyMrHandle* remoteMrHandle = (struct ncclRmaIbProxyMrHandle*)remoteMhandle;
  struct ncclRmaIbProxyMrHandle* localMrHandle = (struct ncclRmaIbProxyMrHandle*)localMhandle;

  struct ncclIbSendComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetSendComm(rmaProxyCtx, rank, &comm));
  struct ncclIbQp* qp = &comm->base.qps[0];

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = rmaProxyCtx;
  req->type = NCCL_NET_IB_REQ_GIN_IGET;
  req->sock = &comm->base.sock;
  req->iget.rank = rank;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  void* remotePtr = (void*)(remoteMrHandle->base_vas[rank] + remoteOffset);
  void* localPtr = (void*)(localMrHandle->base_vas[rmaProxyCtx->rank] + localOffset);
  uint32_t rkey = remoteMrHandle->rkeys[rank];
  uint32_t lkey = localMrHandle->mrHandle->mrs[0]->lkey;

  struct ibv_send_wr* wr;
  struct ibv_sge* sge;
  NCCLCHECK(ncclRmaIbProxyReserveWrs(rmaProxyCtx, qp->qp, 1, &wr, &sge));

  wr->opcode = IBV_WR_RDMA_READ;
  wr->wr_id = req - comm->base.reqs;
  wr->next = NULL;
  wr->wr.rdma.remote_addr = (uint64_t)remotePtr;
  wr->wr.rdma.rkey = rkey;
  wr->sg_list = sge;
  wr->num_sge = 1;

  sge->addr = (uintptr_t)localPtr;
  sge->length = size;
  sge->lkey = lkey;

  NCCLCHECK(ncclRmaIbProxyCommitWrs(rmaProxyCtx, 1, optFlags & ncclRmaOptFlagsAggregateRequests));

  *request = req;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIPutSignal(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                      uint64_t dstOff, void* dstMhandle, uint32_t rank, uint64_t signalOff,
                                      void* signalMhandle, uint64_t signalValue, uint32_t signalOp, bool isStrongSignal,
                                      uint32_t optFlags, void** request) {
  (void)isStrongSignal;
  if (signalOp != NCCL_NET_SIGNAL_OP_INC && signalOp != NCCL_NET_SIGNAL_OP_ADD) {
    WARN("ncclRmaIbProxyIPutSignal: Unsupported signalOp %u", signalOp);
    return ncclInvalidArgument;
  }

  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];

  struct ncclRmaIbProxyMrHandle* srcMrHandle = (struct ncclRmaIbProxyMrHandle*)srcMhandle;
  struct ncclRmaIbProxyMrHandle* dstMrHandle = (struct ncclRmaIbProxyMrHandle*)dstMhandle;
  struct ncclRmaIbProxyMrHandle* signalMrHandle = (struct ncclRmaIbProxyMrHandle*)signalMhandle;

  struct ncclIbSendComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetSendComm(rmaProxyCtx, rank, &comm));
  struct ncclIbQp* qp = &comm->base.qps[0];
  int devIndex = qp->devIndex;

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = rmaProxyCtx;
  req->type = NCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  // If size is 0, we only need to send the signal. srcMrHandle must be non-NULL
  bool hasPut = size > 0 && dstMrHandle;
  int nWrs = hasPut ? 2 : 1;
  struct ibv_send_wr* wr;
  struct ibv_sge* sge;
  NCCLCHECK(ncclRmaIbProxyReserveWrs(rmaProxyCtx, qp->qp, nWrs, &wr, &sge));
  // The signal is the last work request, whether or not a put precedes it.
  struct ibv_send_wr* signalWr = wr + nWrs - 1;
  struct ibv_sge* signalSge = sge + nWrs - 1;

  if (hasPut) {
    void* srcPtr = (void*)(srcMrHandle->base_vas[rmaProxyCtx->rank] + srcOff);
    void* dstPtr = (void*)(dstMrHandle->base_vas[rank] + dstOff);
    uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
    uint32_t rkey = dstMrHandle->rkeys[rank];

    // PUT
    wr[0].opcode = IBV_WR_RDMA_WRITE;
    wr[0].send_flags = 0; // We only need the CQE from the signal
    wr[0].wr_id = req - comm->base.reqs;
    wr[0].next = signalWr;
    wr[0].wr.rdma.remote_addr = (uint64_t)dstPtr;
    wr[0].wr.rdma.rkey = rkey;
    wr[0].sg_list = &sge[0];
    wr[0].num_sge = 1;

    sge[0].addr = (uintptr_t)srcPtr;  // Local buffer address
    sge[0].length = size;  // Size of the transfer
    sge[0].lkey = lkey;  // Local key
  }

  void* signalPtr = (void*)(signalMrHandle->base_vas[rank] + signalOff);
  uint32_t signalRkey = signalMrHandle->rkeys[rank];

  // SIGNAL
  uint64_t signalAdd = signalOp == NCCL_NET_SIGNAL_OP_INC ? 1 : signalValue;
  signalWr->wr_id = req - comm->base.reqs;  // used for matching completions with request
  signalWr->next = NULL;
  signalWr->sg_list = signalSge;
  signalWr->num_sge = 1;
  if (rmaProxyCtx->writeOnly) {
    ncclResult_t ret = ncclGinIbWoBuildSignal(rmaProxyCtx, rank, (int)(req - comm->base.reqs), signalMrHandle,
                                              signalOff, signalAdd, signalWr, signalSge);
    // Reserved work requests are dropped unless committed.
    if (ret != ncclSuccess) {
      (void)ncclIbFreeRequest(req);
      return ret;
    }
  } else {
    signalWr->opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
    signalWr->wr.atomic.remote_addr = (uint64_t)signalPtr;
    signalWr->wr.atomic.compare_add = signalAdd;
    signalWr->wr.atomic.rkey = signalRkey;

    signalSge->addr = (uintptr_t)&comm->putSignalScratchpad;
    signalSge->length = sizeof(comm->putSignalScratchpad);
    signalSge->lkey = comm->devs[devIndex].putSignalScratchpadMr->lkey;
  }

  // Send the put and the signal in one go
  NCCLCHECK(ncclRmaIbProxyCommitWrs(rmaProxyCtx, nWrs, optFlags & ncclRmaOptFlagsAggregateRequests));
  *request = req;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyTest(void* collComm, void* request, int* done) {
  struct ncclIbRequest* req = (struct ncclIbRequest*)request;
  struct ncclRmaIbProxyCtx* rmaProxyCtx = (struct ncclRmaIbProxyCtx*)req->rmaProxyCtx;
  int rank = req->iput.rank;
  bool isFlush = req->type == NCCL_NET_IB_REQ_FLUSH;
  *done = 0;

  // The caller is already waiting on this op, so a deferred doorbell must not
  // hold it back.
  NCCLCHECK(ncclRmaIbProxyPostBatch(rmaProxyCtx));

  ncclIbNetCommBase* commBase;
  ncclIbNetCommDevBase* devBase;

  uint64_t* completedSeq;
  if (isFlush) {
    struct ncclIbRecvComm* comm = (struct ncclIbRecvComm*)rmaProxyCtx->fullRecvComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
    completedSeq = &comm->ginSeq.completed;
  } else {
    struct ncclIbSendComm* comm = (struct ncclIbSendComm*)rmaProxyCtx->fullSendComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
    completedSeq = &comm->ginSeq.completed;
  }

  if (req->id <= *completedSeq) {
    *done = 1;
    NCCLCHECK(ncclIbFreeRequest(req));
    return ncclSuccess;
  }

  int wrDone = 0;
  struct ibv_wc wc[4];
  NCCLCHECK(wrap_ibv_poll_cq(devBase->cq, 4, wc, &wrDone));
  for (int i = 0; i < wrDone; i++) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      union ncclSocketAddress addr;
      ncclSocketGetAddr(req->sock, &addr);
      char localGidString[INET6_ADDRSTRLEN] = "";
      char remoteGidString[INET6_ADDRSTRLEN] = "";
      const char *localGidStr = NULL, *remoteGidStr = NULL;
      if (devBase->gidInfo.link_layer == IBV_LINK_LAYER_ETHERNET) {
        localGidStr = ibvGetGidStr(&devBase->gidInfo.localGid, localGidString, sizeof(localGidString));
        remoteGidStr = ibvGetGidStr(&commBase->remDevs[0].remoteGid, remoteGidString, sizeof(remoteGidString));
      }

      char line[SOCKET_NAME_MAXLEN + 1];
      char* hcaName = devBase->pd->context->device->name;
      WARN("NET/IB/GIN: Got completion from peer %s with status=%d opcode=%d len=%u vendor err %u (%s)%s%s%s%s hca %s",
           ncclSocketToString(&addr, line, sizeof(line)), wc[i].status, wc[i].opcode, wc[i].byte_len, wc[i].vendor_err,
           ncclIbReqTypeStr[req->type], localGidStr ? " localGid " : "", localGidString,
           remoteGidStr ? " remoteGids" : "", remoteGidString, hcaName);
      printIbWcStatusHint(wc[i].status);
      return ncclRemoteError;
    }

    struct ncclIbRequest* wcReq = commBase->reqs + wc[i].wr_id;

    if (wcReq->id > *completedSeq) *completedSeq = wcReq->id;
  }

    // quick check if we get completion during this poll
  if (req->id <= *completedSeq) {
    *done = 1;
    NCCLCHECK(ncclIbFreeRequest(req));
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIFlush(void* rmaCtx, int context, void* mhandle, uint32_t rank, void** request) {
  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];
  struct ncclRmaIbProxyMrHandle* rmaMrHandle = (struct ncclRmaIbProxyMrHandle*)mhandle;
  struct ncclIbRecvComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetRecvComm(rmaProxyCtx, rank, &comm));
  // Flush only orders gets, which write-only mode rejects.
  if (comm->flushEnabled == 0 || rmaProxyCtx->writeOnly) {
    *request = NULL;
    return ncclSuccess;
  }

  // drain batch before posting the flush
  NCCLCHECK(ncclRmaIbProxyPostBatch(rmaProxyCtx));
  NCCLCHECK(ncclIbCreateFlushQp(comm));
  struct ncclIbQp* qp = &comm->devs[0].gpuFlush.qp;

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->type = NCCL_NET_IB_REQ_FLUSH;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->rmaProxyCtx = rmaProxyCtx;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = req - comm->base.reqs;

  // The flush QP is a loopback (self-connected on the local recv comm), so the
  // RDMA READ target must be locally-registered memory. Use localRank, not rank
  // (the remote peer): rkeys[rank] is the remote's rkey, invalid in the local PD.
  int localRank = rmaProxyCtx->rank;
  void* flushPtr = (void*)(rmaMrHandle->base_vas[localRank]);
  wr.wr.rdma.remote_addr = (uint64_t)flushPtr;
  wr.wr.rdma.rkey = rmaMrHandle->rkeys[localRank];
  wr.sg_list = &comm->devs[qp->devIndex].gpuFlush.sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;

  TRACE(NCCL_NET, "NET/IB: %s: Posting a flush request (req=%p, comm=%p, wr_id=%ld)", __func__, req, req->base,
        wr.wr_id);
  TIME_START(4);
  struct ibv_send_wr* bad_wr;
  NCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &bad_wr));
  TIME_STOP(4);

  TRACE(NCCL_NET, "NET/IB: %s: Flush request posted (req=%p, comm=%p, wr_id=%ld)", __func__, req, req->base, wr.wr_id);

  *request = req;
  return ncclSuccess;
}

// No support for NCCL_IB_SPLIT_DATA_ON_QPS or NCCL_IB_MERGE_NICS
ncclRma_t ncclRmaIbProxy = {"RMA_IB_PROXY",
                            ncclRmaIbProxyInit,
                            ncclIbDevices,
                            ncclRmaIbProxyGetRmaProperties,
                            ncclRmaIbProxyGetProperties,
                            ncclIbListen,
                            ncclRmaIbProxyConnect,
                            ncclRmaIbProxyCreateContext,
                            ncclRmaIbProxyRegMrSym,
                            ncclRmaIbProxyRegMrSymDmaBuf,
                            ncclRmaIbProxyDeregMrSym,
                            ncclRmaIbProxyDestroyContext,
                            ncclGinIbCloseColl,
                            ncclIbCloseListen,
                            ncclRmaIbProxyIPut,
                            ncclRmaIbProxyIPutSignal,
                            ncclRmaIbProxyIGet,
                            ncclRmaIbProxyIFlush,
                            ncclRmaIbProxyTest,
                            ncclRmaIbProxyRmaProgress,
                            NULL,
                            ncclGinIbFinalize};

#include "net_ib_gin_wo_inspect.h"

extern "C" int ncclGinIbWoTestKey(uint32_t ordinal, uint64_t offset, uint32_t* ordinalOut, uint64_t* offsetOut) {
  uint64_t key;
  if (!ncclGinIbWoKey(ordinal, offset, &key)) return 0;
  ncclGinIbWoKeyDecode(key, ordinalOut, offsetOut);
  return 1;
}

namespace {
// In-process fake NIC: writes are queued at post and copied in post order by woFakeDeliver().
struct WoFakeCq {
  struct ibv_cq cq;
  std::vector<struct ibv_wc> q;
};
struct WoFakeQp {
  struct ibv_qp qp;
  WoFakeCq* sendCq;
  WoFakeCq* peerRecvCq;
  int* peerRecvs;
  int* myRecvs;
};
struct WoFakeOp {
  uint64_t dst;
  std::vector<char> data;
  bool imm;
  uint32_t immData;
  WoFakeCq* recvCq;
  int* peerRecvs;
};
struct WoFakeNic {
  int atomics, reads, rnr;
  std::vector<WoFakeOp> pending;
};
WoFakeNic* woFakeNic;

int woFakePostSend(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad) {
  WoFakeQp* fq = (WoFakeQp*)qp;
  for (; wr; wr = wr->next) {
    *bad = wr;
    if (wr->opcode == IBV_WR_RDMA_READ) { woFakeNic->reads++; return EINVAL; }
    if (wr->opcode != IBV_WR_RDMA_WRITE && wr->opcode != IBV_WR_RDMA_WRITE_WITH_IMM) {
      woFakeNic->atomics++;
      return EINVAL;
    }
    WoFakeOp op;
    op.dst = wr->wr.rdma.remote_addr;
    for (int i = 0; i < wr->num_sge; i++) {
      const char* src = (const char*)(uintptr_t)wr->sg_list[i].addr;
      op.data.insert(op.data.end(), src, src + wr->sg_list[i].length);
    }
    op.imm = wr->opcode == IBV_WR_RDMA_WRITE_WITH_IMM;
    op.immData = wr->imm_data;
    op.recvCq = fq->peerRecvCq;
    op.peerRecvs = fq->peerRecvs;
    woFakeNic->pending.push_back(op);
    if (wr->send_flags & IBV_SEND_SIGNALED) {
      struct ibv_wc wc;
      memset(&wc, 0, sizeof(wc));
      wc.wr_id = wr->wr_id;
      wc.status = IBV_WC_SUCCESS;
      wc.opcode = IBV_WC_RDMA_WRITE;
      fq->sendCq->q.push_back(wc);
    }
  }
  *bad = NULL;
  return 0;
}

int woFakePostRecv(struct ibv_qp* qp, struct ibv_recv_wr* wr, struct ibv_recv_wr** bad) {
  for (; wr; wr = wr->next) (*((WoFakeQp*)qp)->myRecvs)++;
  *bad = NULL;
  return 0;
}

int woFakePollCq(struct ibv_cq* cq, int n, struct ibv_wc* wc) {
  WoFakeCq* fc = (WoFakeCq*)cq;
  int done = 0;
  while (done < n && !fc->q.empty()) {
    wc[done++] = fc->q.front();
    fc->q.erase(fc->q.begin());
  }
  return done;
}

void woFakeDeliver() {
  std::vector<WoFakeOp> ops;
  ops.swap(woFakeNic->pending);
  for (auto& op : ops) {
    memcpy((void*)(uintptr_t)op.dst, op.data.data(), op.data.size());
    if (!op.imm) continue;
    if (*op.peerRecvs <= 0) {
      woFakeNic->rnr++;
      continue;
    }
    (*op.peerRecvs)--;
    struct ibv_wc wc;
    memset(&wc, 0, sizeof(wc));
    wc.wr_id = NCCL_GIN_WO_RECV_WR_ID;
    wc.status = IBV_WC_SUCCESS;
    wc.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc.imm_data = op.immData;
    op.recvCq->q.push_back(wc);
  }
}

constexpr int kWoRanks = 3;
constexpr int kWoTarget = 1;

struct WoFakeWorld {
  struct ibv_context ctx;
  struct ibv_mr mr;
  WoFakeNic nic;
  WoFakeCq sendCq[kWoRanks][kWoRanks], recvCq[kWoRanks][kWoRanks], loopCq[kWoRanks];
  WoFakeQp dataQp[kWoRanks][kWoRanks], recvQp[kWoRanks][kWoRanks], loopQp[kWoRanks];
  int recvs[kWoRanks][kWoRanks];
  int loopRecvs;
  struct ncclIbSendComm* send[kWoRanks][kWoRanks];
  struct ncclIbRecvComm* recv[kWoRanks][kWoRanks];
  struct ncclIbSendComm* loop[kWoRanks];
  void* sendSlots[kWoRanks][kWoRanks];
  void* recvSlots[kWoRanks][kWoRanks];
  struct ncclGinIbCollComm cComm[kWoRanks];
  struct ncclRmaIbProxyCtx* gc[kWoRanks];
  struct ncclIbMrHandle ibMr;
  char data[kWoRanks][256];
  uint64_t sig[kWoRanks][8];
  uintptr_t dataVas[kWoRanks], sigVas[kWoRanks], woVas[kWoRanks];
  uint32_t rkeys[kWoRanks];
  uint32_t sigOrdinals[kWoRanks];
  struct ncclRmaIbProxyMrHandle dataMh[kWoRanks], sigMh[kWoRanks], woMh[kWoRanks];
};

void woFakeInitCq(WoFakeWorld* w, WoFakeCq* c) { c->cq.context = &w->ctx; }
void woFakeInitQp(WoFakeWorld* w, WoFakeQp* q, WoFakeCq* sendCq, WoFakeCq* peerRecvCq, int* peerRecvs, int* myRecvs) {
  q->qp.context = &w->ctx;
  q->sendCq = sendCq;
  q->peerRecvCq = peerRecvCq;
  q->peerRecvs = peerRecvs;
  q->myRecvs = myRecvs;
}

ncclResult_t woFakeBuild(WoFakeWorld* w) {
  w->ctx.ops.post_send = woFakePostSend;
  w->ctx.ops.post_recv = woFakePostRecv;
  w->ctx.ops.poll_cq = woFakePollCq;
  w->ibMr.mrs[0] = &w->mr;
  woFakeNic = &w->nic;
  for (int r = 0; r < kWoRanks; r++) {
    w->dataVas[r] = (uintptr_t)w->data[r];
    w->sigVas[r] = (uintptr_t)w->sig[r];
    w->sigOrdinals[r] = r + 1;  // differs per rank, so the sender must use the target's ordinal
  }
  for (int r = 0; r < kWoRanks; r++) {
    woFakeInitCq(w, &w->loopCq[r]);
    woFakeInitQp(w, &w->loopQp[r], &w->loopCq[r], NULL, &w->loopRecvs, NULL);
    for (int p = 0; p < kWoRanks; p++) {
      woFakeInitCq(w, &w->sendCq[r][p]);
      woFakeInitCq(w, &w->recvCq[r][p]);
    }
  }
  for (int r = 0; r < kWoRanks; r++) {
    for (int p = 0; p < kWoRanks; p++) {
      woFakeInitQp(w, &w->dataQp[r][p], &w->sendCq[r][p], &w->recvCq[p][r], &w->recvs[p][r], NULL);
      woFakeInitQp(w, &w->recvQp[r][p], &w->recvCq[r][p], NULL, NULL, &w->recvs[r][p]);
      NCCLCHECK(ncclIbMalloc((void**)&w->send[r][p], sizeof(struct ncclIbSendComm)));
      NCCLCHECK(ncclIbMalloc((void**)&w->recv[r][p], sizeof(struct ncclIbRecvComm)));
      w->send[r][p]->base.vProps.ndevs = 1;
      w->send[r][p]->base.qps[0].qp = &w->dataQp[r][p].qp;
      w->send[r][p]->devs[0].base.cq = &w->sendCq[r][p].cq;
      w->recv[r][p]->base.vProps.ndevs = 1;
      w->recv[r][p]->base.qps[0].qp = &w->recvQp[r][p].qp;
      w->recv[r][p]->devs[0].base.cq = &w->recvCq[r][p].cq;
      w->recv[r][p]->flushEnabled = 1;
      w->sendSlots[r][p] = w->send[r][p];
      w->recvSlots[r][p] = w->recv[r][p];
    }
    NCCLCHECK(ncclIbMalloc((void**)&w->loop[r], sizeof(struct ncclIbSendComm)));
    w->loop[r]->base.qps[0].qp = &w->loopQp[r].qp;
    w->loop[r]->devs[0].base.cq = &w->loopCq[r].cq;

    struct ncclGinIbCollComm* cComm = &w->cComm[r];
    cComm->rank = r;
    cComm->nranks = kWoRanks;
    cComm->writeOnly = true;
    cComm->wo = new ncclGinIbWoCollState();
    cComm->wo->loopSend = w->loop[r];
    NCCLCHECK(ncclIbMalloc((void**)&cComm->wo->loopSnap, NCCL_GIN_WO_LOOP_SLOTS * sizeof(uint64_t)));
    cComm->wo->loopSnapMr = &w->mr;

    NCCLCHECK(ncclCalloc(&w->gc[r], 1));
    struct ncclRmaIbProxyCtx* gc = w->gc[r];
    gc->fullSendComm = w->sendSlots[r];
    gc->fullRecvComm = w->recvSlots[r];
    gc->rank = r;
    gc->nranks = kWoRanks;
    gc->nContexts = 1;
    gc->wrBatchsize = NCCL_RMA_IB_WR_BATCHSIZE;
    gc->cComm = cComm;
    gc->writeOnly = true;
    size_t woBytes = (size_t)kWoRanks * (NCCL_GIN_WO_RING_SLOTS + NET_IB_MAX_REQUESTS) * sizeof(struct ncclGinIbWoDesc);
    NCCLCHECK(ncclIbMalloc((void**)&gc->woBuf, woBytes));
    NCCLCHECK(ncclCalloc(&gc->woSendSeq, kWoRanks));
    NCCLCHECK(ncclCalloc(&gc->woRecvSeq, kWoRanks));
    w->woVas[r] = (uintptr_t)gc->woBuf;
  }
  for (int r = 0; r < kWoRanks; r++) {
    w->dataMh[r] = {&w->ibMr, w->dataVas, w->rkeys, NULL, 0, NULL};
    w->woMh[r] = {&w->ibMr, w->woVas, w->rkeys, NULL, 0, NULL};
    w->sigMh[r] = {&w->ibMr, w->sigVas, w->rkeys, w->sigOrdinals, w->sigOrdinals[r],
                   new std::unordered_map<uint64_t, uint64_t>()};
    w->gc[r]->woMr = &w->woMh[r];
    w->cComm[r].wo->mrs.assign(w->sigOrdinals[r] + 1, NULL);
    w->cComm[r].wo->mrs[w->sigOrdinals[r]] = &w->sigMh[r];
    for (int p = 0; p < kWoRanks; p++) {
      for (int i = 0; i < NCCL_GIN_WO_RECVS; i++) NCCLCHECK(ncclGinIbWoPostRecv(w->recv[r][p]));
    }
  }
  return ncclSuccess;
}

void woFakeFree(WoFakeWorld* w) {
  for (int r = 0; r < kWoRanks; r++) {
    for (int p = 0; p < kWoRanks; p++) {
      free(w->send[r][p]);
      free(w->recv[r][p]);
    }
    free(w->loop[r]);
    if (w->cComm[r].wo) free(w->cComm[r].wo->loopSnap);
    delete w->cComm[r].wo;
    delete w->sigMh[r].woShadow;
    if (w->gc[r]) {
      free(w->gc[r]->woBuf);
      free(w->gc[r]->woSendSeq);
      free(w->gc[r]->woRecvSeq);
      free(w->gc[r]);
    }
  }
  woFakeNic = NULL;
}

ncclResult_t woFakeSignal(WoFakeWorld* w, int from, size_t putOff, size_t putSize, uint64_t sigOff, uint32_t op,
                          uint64_t value) {
  void* req = NULL;
  NCCLCHECK(ncclRmaIbProxyIPutSignal(w->gc[from], 0, putOff, putSize ? &w->dataMh[from] : NULL, putSize, putOff,
                                     putSize ? &w->dataMh[from] : NULL, kWoTarget, sigOff, &w->sigMh[from], value, op,
                                     false, 0, &req));
  int done = 0;
  while (!done) NCCLCHECK(ncclRmaIbProxyTest(NULL, req, &done));
  return ncclSuccess;
}

ncclResult_t woFakeRun(WoFakeWorld* w, struct ncclGinIbWoTestResult* out) {
  memset(w->data[0], 0xA0, 64);
  memset(w->data[2] + 64, 0xA2, 64);
  NCCLCHECK(woFakeSignal(w, 0, 0, 64, 0, NCCL_NET_SIGNAL_OP_INC, 0));
  NCCLCHECK(woFakeSignal(w, 2, 64, 64, 8, NCCL_NET_SIGNAL_OP_ADD, 5));
  NCCLCHECK(woFakeSignal(w, 0, 0, 0, 8, NCCL_NET_SIGNAL_OP_ADD, 7));
  NCCLCHECK(woFakeSignal(w, 0, 0, 0, 0, NCCL_NET_SIGNAL_OP_INC, 0));
  NCCLCHECK(woFakeSignal(w, 1, 0, 0, 0, NCCL_NET_SIGNAL_OP_INC, 0));
  woFakeDeliver();
  out->signalWordWrittenEarly = w->sig[kWoTarget][0] != 0 || w->sig[kWoTarget][1] != 0;
  out->putDataOk = 1;
  for (int i = 0; i < 64; i++) {
    if ((unsigned char)w->data[kWoTarget][i] != 0xA0 || (unsigned char)w->data[kWoTarget][64 + i] != 0xA2)
      out->putDataOk = 0;
  }
  NCCLCHECK(ncclRmaIbProxyRmaProgress(w->gc[kWoTarget]));
  woFakeDeliver();
  out->idSignal = w->sig[kWoTarget][0];
  out->vaSignal = w->sig[kWoTarget][1];

  out->wrapExpected = 2 * NCCL_GIN_WO_RING_SLOTS + 77;
  for (uint64_t i = 0; i < out->wrapExpected; i++) {
    NCCLCHECK(woFakeSignal(w, 2, 0, 0, 16, NCCL_NET_SIGNAL_OP_INC, 0));
    if (i % 32 == 31) {
      woFakeDeliver();
      NCCLCHECK(ncclRmaIbProxyRmaProgress(w->gc[kWoTarget]));
    }
  }
  woFakeDeliver();
  NCCLCHECK(ncclRmaIbProxyRmaProgress(w->gc[kWoTarget]));
  woFakeDeliver();
  out->wrapSignal = w->sig[kWoTarget][2];
  if (w->nic.rnr) {
    WARN("GIN write-only test: %d signals found no posted receive", w->nic.rnr);
    return ncclInternalError;
  }

  void* req = &req;
  out->igetResult = ncclRmaIbProxyIGet(w->gc[0], 0, 0, &w->dataMh[0], 8, 0, &w->dataMh[0], kWoTarget, 0, &req);
  req = &req;
  NCCLCHECK(ncclRmaIbProxyIFlush(w->gc[0], 0, &w->dataMh[0], kWoTarget, &req));
  out->iflushNull = req == NULL;
  return ncclSuccess;
}
}  // namespace

extern "C" ncclResult_t ncclGinIbWoTestSignalPath(struct ncclGinIbWoTestResult* out) {
  memset(out, 0, sizeof(*out));
  WoFakeWorld* w = new WoFakeWorld();
  ncclResult_t ret = woFakeBuild(w);
  if (ret == ncclSuccess) ret = woFakeRun(w, out);
  out->atomicsPosted = w->nic.atomics;
  out->readsPosted = w->nic.reads;
  woFakeFree(w);
  delete w;
  return ret;
}
