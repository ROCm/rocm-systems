/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <atomic>
#include <endian.h>
#include <mutex>
#include <unordered_map>

#include "common_cast.h"
#include "connect_cast.h"

#include "gin/gin_host.h"
#include "gin/gin_signal_batch.h"
#include "gin_cast.h"
#ifdef ENABLE_ROCSHMEM_GIN
#include "gin/gin_anvil_sdma_host_inc.h"
#endif

const int IBCAST_GIN_IB_ALLGATHER_TAG = 0xa0;
const int IBCAST_GIN_IB_ALLTOALL_TAG = 0xa1;

// Check GDR support for GIN. This is run at init, so we don't know yet whether the GPU will support DMA-BUF.
static ncclResult_t IbCastGinIbGdrSupport(bool* gdrSupport, bool gdaki) {
  *gdrSupport = true;
#ifdef RCCL_NET_IB_CAST_ENABLE_GDAKI
  bool peerMemSupport = gdaki ? IbCastPeerMemSupport() == ncclSuccess : // GDAKI does not support nv_peer_mem.
                                IbCastGdrSupport() == ncclSuccess;
#else
  bool peerMemSupport = IbCastGdrSupport() == ncclSuccess;
#endif
  if (peerMemSupport) return ncclSuccess;

  if (IbCastDmaBufSupport(0) == ncclSuccess) return ncclSuccess;

  *gdrSupport = false;
  INFO(NCCL_NET, "Unable to use GIN: Peermem is not supported, nor DMA-BUF.");
  return ncclSuccess;
}

// Check the current GPU supports GDR for GIN. This is run during connect().
static ncclResult_t IbCastGinIbGdrGpuSupport(bool gdaki) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (IbCastDmaBufSupport(0) == ncclSuccess) return ncclSuccess;

  if (IbCastGdrSupport() == ncclSuccess) return ncclSuccess;
  WARN("Unable to use GIN: Peermem is not supported, and DMA-BUF is not available.");
#else
  bool peerMemSupport = gdaki ? IbCastPeerMemSupport() == ncclSuccess : // GDAKI does not support nv_peer_mem.
                                IbCastGdrSupport() == ncclSuccess;
  if (peerMemSupport) return ncclSuccess;

  int cudaDev;
  CUDACHECK(cudaGetDevice(&cudaDev));
  int dmaBufSupportOnDevice = 1;
  CUCHECK(cuDeviceGetAttribute(&dmaBufSupportOnDevice, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, cudaDev));
  if (dmaBufSupportOnDevice == 1) return ncclSuccess;
  WARN("Unable to use GIN: Peermem is not supported, and device %d does not support DMA-BUF.", cudaDev);
#endif
  return ncclInvalidUsage;
}

NCCL_PARAM(CastGinType, "GIN_TYPE", -1);
NCCL_PARAM(CastGinIbTc, "GIN_IB_TC", -1);
RCCL_PARAM(IbCastWriteOnly, "IB_WRITE_ONLY", -1);
extern int64_t ncclParamIbCastTc();

#ifdef RCCL_NET_IB_CAST_ENABLE_GDAKI
static std::mutex IbCastGinGdakiLockMutex;
static int IbCastGinGdakiNDevs = -1;
int IbCastGinGdakiDevIndexes[MAX_IB_DEVS];

ncclResult_t IbCastGinIbGdakiInit() {
  std::lock_guard<std::mutex> lock(IbCastGinGdakiLockMutex);
  if (IbCastGinGdakiNDevs == -1) {
    int ndevs = 0;
    for (int i = 0; i < IbCastNDevs; i++) {
      if (IbCastDevs[i].ibProvider == IB_PROVIDER_MLX5) {
        IbCastGinGdakiDevIndexes[ndevs] = i;
        ++ndevs;
      }
    }
    IbCastGinGdakiNDevs = ndevs;
  }
  return ncclSuccess;
}
#endif // RCCL_NET_IB_CAST_ENABLE_GDAKI

#ifdef RCCL_NET_IB_CAST_ENABLE_GDAKI
extern ncclGin_t IbCastGinIbGdaki;
#endif

// Initialize the IB-CAST backend devices and net comm config. Under the v14
// GIN/RMA split this shared helper is used both by the device-initiated GDAKI GIN
// backend and by the IB-CAST RMA proxy backend (IbCastRmaIbProxy). Proxy GIN over
// IB-CAST is provided generically by ncclGinProxy layered on top of the RMA
// backend, so there is no bespoke IB-CAST GIN proxy vtable anymore.
ncclResult_t IbCastGinIbInitType(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction, int type) {
  NCCLCHECK(IbCastInitDevices(logFunction, nullptr));
  if (IbCastNDevs <= 0) return ncclInternalError; // Caught in plugin init code, not propagated to user.

#ifdef RCCL_NET_IB_CAST_ENABLE_GDAKI
  if (type == NCCL_GIN_TYPE_GDAKI) {
    NCCLCHECK(IbCastGinIbGdakiInit());
    if (IbCastGinGdakiNDevs == 0) return ncclInternalError;
  }
#endif // RCCL_NET_IB_CAST_ENABLE_GDAKI

  bool gdrSupport;
  NCCLCHECK(IbCastGinIbGdrSupport(&gdrSupport, type == NCCL_GIN_TYPE_GDAKI));
  if (!gdrSupport) return ncclInternalError;

  ncclNetCommConfig_t* netCommConfig = nullptr;
  NCCLCHECK(ncclCalloc(&netCommConfig, 1));
  netCommConfig->trafficClass = NCCL_NET_TRAFFIC_CLASS_UNDEF;
  *ctx = netCommConfig;
  return ncclSuccess;
}

ncclResult_t IbCastGinIbFinalize(void* ctx) {
  if (ctx) free(ctx);
  return IbCastFinalizeDevices();
}

// v14 GIN plugins expose GIN capability flags via getGinProperties. IB-CAST's
// IB proxy/GDAKI backends support both strong and VA signals.
ncclResult_t IbCastGinIbGetGinProperties(ncclGinProperties_t* ginProps) {
  ginProps->supportsStrongSignals = true;
  ginProps->supportsVASignals = true;
  ginProps->barrierOptions = NCCL_GIN_BARRIER_DEFAULT;
  return ncclSuccess;
}

static inline bool IbCastGinIbAborted(volatile uint32_t* abortFlag) {
  return abortFlag && COMPILER_ATOMIC_LOAD(abortFlag, std::memory_order_acquire) != 0;
}

static ncclResult_t IbCastGinIbAllGather(struct CastIbGinCollComm* cComm, void* srcBuf, void* recvBuf, size_t len) {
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

  NCCLCHECKGOTO(netIbCast.regMr(cComm->recvComm, recvBuf, cComm->nranks * len, NCCL_PTR_HOST, &rMhandle), status, out);
  NCCLCHECKGOTO(netIbCast.regMr(cComm->sendComm, recvBuf, cComm->nranks * len, NCCL_PTR_HOST, &sMhandle), status, out);

  speer = cComm->rank;
  memcpy((void*)((uintptr_t)recvBuf + speer * len), srcBuf, len);
  for (step = 0; step < cComm->nranks - 1; step++) {
    rpeer = (speer - 1 + cComm->nranks) % cComm->nranks;
    rbuf = (void*)((uintptr_t)recvBuf + rpeer * len);
    tag = IBCAST_GIN_IB_ALLGATHER_TAG;
    sendDone = recvDone = 0;

    // post and complete both directions in a single while loop until both send and recv are done
    while (!sendDone || !recvDone) {
      // 1. post send & recv
      if (!srequest && !sendDone) {
        NCCLCHECKGOTO(netIbCast.isend(cComm->sendComm, (void*)((uintptr_t)recvBuf + speer * len), len, tag, sMhandle,
                                      NULL, &srequest),
                      status, out);
      }
      if (!rrequest && !recvDone) {
        NCCLCHECKGOTO(netIbCast.irecv(cComm->recvComm, 1, &rbuf, &len, &tag, &rMhandle, NULL, &rrequest), status, out);
      }

      // 2. poll completion
      if (rrequest) {
        recvDone = 0;
        NCCLCHECKGOTO(netIbCast.test(rrequest, &recvDone, NULL), status, out);
        if (recvDone) {
          rrequest = NULL;
        }
      }
      if (srequest) {
        sendDone = 0;
        NCCLCHECKGOTO(netIbCast.test(srequest, &sendDone, NULL), status, out);
        if (sendDone) {
          srequest = NULL;
        }
      }
      if (IbCastGinIbAborted(cComm->abortFlag)) {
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

  if (rMhandle) netIbCast.deregMr(cComm->recvComm, rMhandle);

  if (sMhandle) netIbCast.deregMr(cComm->sendComm, sMhandle);

  return status;
}

static ncclResult_t IbCastGinIbAllToAll(struct CastIbGinCollComm* cComm, void* src_buf, void* recv_buf, size_t len) {
  ncclResult_t status = ncclSuccess;

  void* tmp_buf = nullptr;
  NCCLCHECK(ncclIbMalloc((void**)&tmp_buf, cComm->nranks * cComm->nranks * len));
  NCCLCHECKGOTO(cComm->allGather(cComm, src_buf, tmp_buf, cComm->nranks * len), status, out);

  for (int i = 0; i < cComm->nranks; i++) {
    memcpy((void*)((uintptr_t)recv_buf + i * len),
           (void*)((uintptr_t)tmp_buf + i * cComm->nranks * len + cComm->rank * len), len);
  }

out:
  if (tmp_buf) free(tmp_buf);

  return status;
}

ncclResult_t IbCastGinIbP2PBarrier(struct CastIbGinCollComm* cComm) {
  // TODO: move allocation to init or use zero-byte allgather
  int* dummy;
  NCCLCHECK(ncclIbMalloc((void**)&dummy, cComm->nranks * sizeof(int)));
  NCCLCHECK(IbCastGinIbAllGather(cComm, dummy + cComm->rank, dummy, sizeof(int)));
  free(dummy);
  return ncclSuccess;
}

ncclResult_t IbCastGinIbConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                                volatile uint32_t* abortFlag) {
  struct ncclIbListenComm* lComm = (struct ncclIbListenComm*)listenComm;
  struct CastIbGinCollComm* cCommArray = nullptr;
  ncclResult_t ret = ncclSuccess;
  int next;

  *collComm = NULL;
  NCCLCHECK(ncclIbMalloc((void**)&cCommArray, sizeof(*cCommArray)));

  struct CastIbGinCollComm* cComm = cCommArray;
  cComm->ctx = ctx;
  cComm->nranks = nranks;
  cComm->rank = rank;
  cComm->abortFlag = abortFlag;

  next = (cComm->rank + 1) % nranks;
  do {
    if (cComm->sendComm == NULL) {
      NCCLCHECKGOTO(IbCastConnectImpl(ctx, lComm->dev, handles[next], &cComm->sendComm, NULL,
                                      ncclParamCastGinIbTc() != -1 ? ncclParamCastGinIbTc() : ncclParamIbCastTc()),
                    ret, fail);
    }
    if (cComm->recvComm == NULL) NCCLCHECKGOTO(netIbCast.accept(lComm, &cComm->recvComm, NULL), ret, fail);
    if (IbCastGinIbAborted(abortFlag)) {
      INFO(NCCL_NET, "NET/IB/GIN: connect aborted on rank %d/%d", rank, nranks);
      ret = ncclInternalError;
      goto fail;
    }
  } while (cComm->sendComm == NULL || cComm->recvComm == NULL);

  cComm->getProperties = (ncclResult_t (*)(int dev, void* props))IbCastGetProperties;
  cComm->allGather = IbCastGinIbAllGather;
  cComm->allToAll = IbCastGinIbAllToAll;
  cComm->getGidIndex = IbCastGetGidIndex;
  cComm->dev = lComm->dev;

  cComm->ib.context = IbCastDevs[cComm->dev].context;
  cComm->ib.pd = IbCastDevs[cComm->dev].pd;

  *collComm = cCommArray;
  return ncclSuccess;

fail:
  if (cComm->recvComm) netIbCast.closeRecv(cComm->recvComm);
  if (cComm->sendComm) netIbCast.closeSend(cComm->sendComm);
  free(cCommArray);
  return ret;
}

ncclResult_t IbCastGinIbCloseColl(void* collComm) {
  struct CastIbGinCollComm* cCommArray = (struct CastIbGinCollComm*)collComm;
  if (!cCommArray) return ncclSuccess;

  struct CastIbGinCollComm* cComm = cCommArray;
  if (cComm->recvComm) {
    NCCLCHECK(netIbCast.closeRecv(cComm->recvComm));
    cComm->recvComm = NULL;
  }

  if (cComm->sendComm) {
    NCCLCHECK(netIbCast.closeSend(cComm->sendComm));
    cComm->sendComm = NULL;
  }

  memset(cComm, 0, sizeof(*cComm));

  free(cCommArray);
  return ncclSuccess;
}

#ifdef RCCL_NET_IB_CAST_ENABLE_GDAKI
#include "gdaki/gin_host_gdaki.h"

ncclResult_t IbCastGinIbGdakiInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  return IbCastGinIbInitType(ctx, commId, logFunction, NCCL_GIN_TYPE_GDAKI);
}

ncclResult_t IbCastGinIbGdakiDevices(int* ndev) {
  std::lock_guard<std::mutex> lock(IbCastGinGdakiLockMutex);
  *ndev = IbCastGinGdakiNDevs;
  return ncclSuccess;
}

ncclResult_t IbCastGinIbGdakiGetProperties(int dev, ncclNetProperties_t* props) {
  std::lock_guard<std::mutex> lock(IbCastGinGdakiLockMutex);
  if (dev >= IbCastGinGdakiNDevs) {
    WARN("NET/IB : Requested properties for GIN GDAKI NIC %d, only %d GIN GDAKI NICs have been created", dev,
         IbCastGinGdakiNDevs);
    return ncclInvalidUsage;
  }
  NCCLCHECK(IbCastGetPhysProperties(IbCastGinGdakiDevIndexes[dev], props));
  props->netDeviceType = NCCL_NET_DEVICE_GIN_GDAKI;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  return ncclSuccess;
}

ncclResult_t IbCastGinIbGdakiListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  std::lock_guard<std::mutex> lock(IbCastGinGdakiLockMutex);
  return netIbCast.listen(ctx, IbCastGinGdakiDevIndexes[dev], opaqueHandle, listenComm);
}

ncclResult_t IbCastGinIbGdakiConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                     void** collComm, volatile uint32_t* abortFlag) {
  // Check the current GPU supports GDR
  NCCLCHECK(IbCastGinIbGdrGpuSupport(/*gdaki*/ true));

  NCCLCHECK(IbCastGinIbConnect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag));

  struct CastIbGinCollComm* cComm = (struct CastIbGinCollComm*)*collComm;
  cComm->getProperties = (ncclResult_t (*)(int dev, void* props))IbCastGinIbGdakiGetProperties;
  return ncclSuccess;
}

ncclResult_t IbCastGinIbGdakiCreateContext(void* collComm, ncclGinConfig_v14_t* config, void** ginCtx,
                                           ncclNetDeviceHandle_t** devHandle) {
  struct CastIbGinCollComm* cComm = (struct CastIbGinCollComm*)collComm;

  if (ncclParamCastGinIbTc() != -1) config->trafficClass = ncclParamCastGinIbTc();
  else if (ncclParamIbCastTc() != -1) config->trafficClass = ncclParamIbCastTc();

  NCCLCHECK(ncclGinGdakiCreateContext(cComm, config->nSignals, config->nCounters, config->nContexts, config->queueDepth,
                                      config->trafficClass, ginCtx, devHandle));

  return ncclSuccess;
}

ncclResult_t IbCastGinIbGdakiRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags,
                                      void** mhandle, void** ginHandle) {
  return ncclGinGdakiRegMrSym((struct CastIbGinCollComm*)collComm, data, size, type, mr_flags, mhandle, ginHandle);
}

ncclResult_t IbCastGinIbGdakiDeregMrSym(void* collComm, void* mhandle) {
  return ncclGinGdakiDeregMrSym((struct CastIbGinCollComm*)collComm, mhandle);
}

ncclResult_t IbCastGinIbGdakiDestroyContext(void* ginCtx) {
  return ncclGinGdakiDestroyContext(ginCtx);
}

ncclResult_t IbCastGinIbGdakiProgress(void* collComm) {
  return ncclGinGdakiProgress(collComm);
}

ncclResult_t IbCastGinIbGdakiQueryLastError(void* ginCtx, bool* hasError) {
  return ncclGinGdakiQueryLastError(ginCtx, hasError);
}

ncclGin_t IbCastGinIbGdaki = {"GIN_IB_GDAKI",
                              IbCastGinIbGdakiInit,
                              IbCastGinIbGdakiDevices,
                              IbCastGinIbGetGinProperties,
                              IbCastGinIbGdakiGetProperties,
                              IbCastGinIbGdakiListen,
                              IbCastGinIbGdakiConnect,
                              IbCastGinIbGdakiCreateContext,
                              IbCastGinIbGdakiRegMrSym,
                              NULL, // regMrSymDmaBuf
                              IbCastGinIbGdakiDeregMrSym,
                              IbCastGinIbGdakiDestroyContext,
                              IbCastGinIbCloseColl,
                              IbCastCloseListen,
                              IbCastGinIbGdakiProgress,
                              IbCastGinIbGdakiQueryLastError,
                              IbCastGinIbFinalize};
#endif // RCCL_NET_IB_CAST_ENABLE_GDAKI

struct IbCastRmaProxyMrHandle {
  struct ncclIbMrHandle* mrHandle;
  uintptr_t* base_vas;
  uint32_t* rkeys;
  // Every rank's lkey for its own window. A write-only GET carries the target's entry, so the target can post the
  // payload write without looking the window up.
  uint32_t* lkeys;
  int type;
};

enum IbCastGinQueuedKind {
  IBCAST_GIN_QUEUED_PUT,         // data writes, the last one signaled
  IBCAST_GIN_QUEUED_PUT_SIGNAL,  // unsignaled data writes, then a signaled ATOMIC slot
  IBCAST_GIN_QUEUED_GET,         // a GET slot
};

// An operation the caller has handed over, posted now or later from the progress loop (see IbCastRmaSubmitOp).
struct IbCastGinQueuedOp {
  enum IbCastGinQueuedKind kind;
  struct ncclIbRequest* req;
  bool postData;  // PUT_SIGNAL: a payload precedes the slot
  uintptr_t srcAddr;
  uint32_t lkey;
  uint64_t dstAddr;
  uint32_t rkey;
  size_t size;
  struct IbCastGinMailboxSlot slot;  // PUT_SIGNAL and GET
};

struct IbCastGinPeerCtrl {
  uint64_t writePos;
  uint64_t readPos;
  uint64_t lastPublished;
  volatile uint64_t remoteReadPos;
  struct IbCastGinMailboxSlot* rxMailbox;
  struct IbCastGinMailboxSlot* txStaging;
  struct ibv_mr* rxMr;
  struct ibv_mr* txMr;
  struct ibv_mr* readPosMr;
  struct ibv_mr* remoteReadPosMr;
  uint64_t peerMailboxAddr;
  uint32_t peerMailboxRkey;
  uint64_t peerReadPosAddr;
  uint32_t peerReadPosRkey;
  uint32_t outstandingGetData;
  // Target side: get responses whose data is already posted but whose GET_DATA slot has not been sent because the
  // ring toward the origin was full. Flushed by the progress loop; never waited on from inside a handler.
  uint32_t pendingGetData;
  struct ncclIbRequest* getFifo[IBCAST_GIN_MAILBOX_DEPTH];
  int getFifoHead;
  int getFifoCount;
  // Origin side: operations accepted but not posted yet, in issue order. A ring of queueCap entries, grown on demand.
  // Each holds a request, so the request pool bounds it.
  struct IbCastGinQueuedOp* queue;
  uint32_t queueCap;
  uint32_t queueHead;
  uint32_t queueCount;
};

struct IbCastGinWriteOnlyXchg {
  uint64_t mailboxAddr;
  uint64_t readPosAddr;
  uint32_t mailboxRkey;
  uint32_t readPosRkey;
};

ncclResult_t IbCastRmaIbProxyInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  return IbCastGinIbInitType(ctx, commId, logFunction, ncclParamCastGinType());
}

// NCCL 2.32 RMA v16 query. Do not claim that a signal flushes all earlier puts on IB-CAST, so
// GIN barriers keep issuing explicit flushes (pre-2.32 behaviour).
ncclResult_t IbCastRmaIbProxyGetRmaProperties(void* collComm, ncclRmaProperties_t* rmaProps) {
  (void)collComm;
  rmaProps->flushesAllPutsOnAnySignal = false;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyGetProperties(int dev, ncclNetProperties_t* props) {
  NCCLCHECK(netIbCast.getProperties(dev, props));
  props->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                     void** collComm, volatile uint32_t* abortFlag) {
  // Check the current GPU supports GDR
  NCCLCHECK(IbCastGinIbGdrGpuSupport(/*gdaki*/ false));

  // Connect.
  NCCLCHECK(IbCastGinIbConnect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag));

  return ncclSuccess;
}

struct IbCastRmaIbProxyCtx {
  void** fullRecvComm;
  void** fullSendComm;
  int rank, nranks;
  int nContexts;
  bool writeOnly;
  bool readFlush;       // write-only, but this NIC completes RDMA READ: iflush keeps the loopback READ fence
  bool driverFlushNoted;  // the write-only GPU flush that relies on the AINIC driver has been logged once
  ncclResult_t error;   // first write-only progress failure, returned by every later progress and test call
  struct CastIbGinCollComm* cComm;
  struct IbCastGinPeerCtrl* peers;
};

// [RCCL] Each RMA context takes its own top-half chId, which on AINIC offsets its uDMA round-robin so consecutive
// contexts start on different pipelines (see ncclIbCastSelectUDMA); never sent to peer.
static std::atomic<unsigned> ibCastRmaContextChIds{0};

ncclResult_t IbCastRmaIbProxyDestroyContext(void* ginCtx);
static ncclResult_t IbCastRmaProgressContext(struct IbCastRmaIbProxyCtx* gc);
static ncclResult_t IbCastRmaSetupWriteOnly(struct IbCastRmaIbProxyCtx* gc, struct CastIbGinCollComm* cComm);
static void IbCastRmaTeardownWriteOnly(struct IbCastRmaIbProxyCtx* gc);
static int IbCastSignalMode();
static void IbCastSigSdmaRefAdd();
static void IbCastSigSdmaRefRelease();
static bool IbCastRmaLocalWriteOnly(int mergedDev);
static bool IbCastRmaLocalReadWorks(int mergedDev);
static ncclResult_t IbCastRmaAgreeWriteOnly(struct CastIbGinCollComm* cComm, char* handles, bool* writeOnly);
static void IbCastRmaBindWriteOnly();
static void IbCastRmaBindNative();

ncclResult_t IbCastRmaIbProxyCreateContext(void* collComm, ncclRmaConfig_t* config, void** ginCtx) {
  ncclResult_t ret = ncclSuccess;
  struct CastIbGinCollComm* cComm = (struct CastIbGinCollComm*)collComm;
  // Make sure all QP we create use the provided traffic class.
  IbCastSetTrafficClass(cComm->ctx, config->trafficClass);

  int nranks;
  bool writeOnly = false;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = NULL;
  *ginCtx = NULL;
  NCCLCHECK(ncclCalloc(&ginProxyCtx, config->nContexts));
  ginProxyCtx[0].nContexts = config->nContexts;
  ginProxyCtx[0].nranks = nranks = cComm->nranks;

  void* lComm = NULL;
  char *handle = NULL, *handles = NULL;
  NCCLCHECKGOTO(ncclIbMalloc((void**)&handles, NCCL_NET_HANDLE_MAXSIZE * cComm->nranks), ret, end);
  handle = handles + NCCL_NET_HANDLE_MAXSIZE * cComm->rank;

  NCCLCHECKGOTO(netIbCast.listen(cComm->ctx, cComm->dev, handle, &lComm), ret, end);

  // Mark communicator as RMA communicator: 1QP, Flush enabled, no CTS offload.
  // Must be set after listen() which memsets the handle, but before allGather().
  ((struct ncclIbHandle*)handle)->isRMA = true;
  ((struct ncclIbHandle*)handle)->isRmaWriteOnly = IbCastRmaLocalWriteOnly(cComm->dev);

  NCCLCHECKGOTO(cComm->allGather(cComm, handle, handles, NCCL_NET_HANDLE_MAXSIZE), ret, end);

  NCCLCHECKGOTO(IbCastRmaAgreeWriteOnly(cComm, handles, &writeOnly), ret, end);
  if (writeOnly) IbCastRmaBindWriteOnly();

  for (int c = 0; c < config->nContexts; c++) {
    struct IbCastRmaIbProxyCtx* gc = ginProxyCtx + c;
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->fullSendComm, sizeof(void*) * nranks), ret, end);
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->fullRecvComm, sizeof(void*) * nranks), ret, end);
    gc->rank = cComm->rank;
    gc->nranks = nranks;
    gc->writeOnly = writeOnly;
    gc->readFlush = writeOnly && IbCastRmaLocalReadWorks(cComm->dev);
    gc->cComm = cComm;
    ncclNet_ctxt_t chCtxt = {};
    chCtxt.chId =
      (MAXCHANNELS - 1) - (int)(ibCastRmaContextChIds.fetch_add(1, std::memory_order_relaxed) % (MAXCHANNELS / 2));

    // RMA v17 replaces rankStride with a sorted peerArray. Iterate through all ranks and barrier on each round to
    // handle non-uniform peer counts across ranks; always connect to self (the self-QP serves iFlush).
    for (int i = 0; i < nranks; i++) {
      int connectPeer = (cComm->rank + i) % nranks;
      int acceptPeer = (cComm->rank - i + nranks) % nranks;
      bool wantConnect = (connectPeer == cComm->rank);
      bool wantAccept = (acceptPeer == cComm->rank);
      if (config->peerArrayCount > 0) {
        wantConnect |= (bool)bsearch(&connectPeer, config->peerArray, config->peerArrayCount, sizeof(int), compareInts);
        wantAccept |= (bool)bsearch(&acceptPeer, config->peerArray, config->peerArrayCount, sizeof(int), compareInts);
      }
      do {
        if (wantConnect && gc->fullSendComm[connectPeer] == NULL) {
          NCCLCHECKGOTO(IbCastConnectImpl(cComm->ctx, cComm->dev, handles + NCCL_NET_HANDLE_MAXSIZE * connectPeer,
                                          &gc->fullSendComm[connectPeer], (ncclNetDeviceHandle_t**)&chCtxt,
                                          ncclParamCastGinIbTc() != -1 ? ncclParamCastGinIbTc() : ncclParamIbCastTc()),
                        ret, end);
        }
        if (wantAccept && gc->fullRecvComm[acceptPeer] == NULL) {
          NCCLCHECKGOTO(netIbCast.accept(lComm, &gc->fullRecvComm[acceptPeer], (ncclNetDeviceHandle_t**)&chCtxt), ret,
                        end);
        }
        if (IbCastGinIbAborted(cComm->abortFlag)) {
          INFO(NCCL_NET, "NET/IB/GIN: proxy context connect aborted on rank %d/%d (peers %d/%d)", cComm->rank, nranks,
               connectPeer, acceptPeer);
          ret = ncclInternalError;
          goto end;
        }
      } while ((wantConnect && gc->fullSendComm[connectPeer] == NULL) ||
               (wantAccept && gc->fullRecvComm[acceptPeer] == NULL));
      NCCLCHECKGOTO(IbCastGinIbP2PBarrier(cComm), ret, end);
    }
    if (writeOnly) NCCLCHECKGOTO(IbCastRmaSetupWriteOnly(gc, cComm), ret, end);
  }

end:
  free(handles);
  if (lComm) netIbCast.closeListen(lComm);
  if (ret != ncclSuccess) {
    // Close the connections already made and tear down any write-only state (the destroy path does both); the
    // caller never sees this context.
    IbCastRmaIbProxyDestroyContext(ginProxyCtx);
    free(ginProxyCtx);
  } else {
    *ginCtx = ginProxyCtx;
  }
  return ret;
}

ncclResult_t IbCastRmaIbProxyDestroyContext(void* ginCtx) {
  if (ginCtx == NULL) return ncclSuccess;
  struct IbCastRmaIbProxyCtx* gc = (struct IbCastRmaIbProxyCtx*)ginCtx;
  int nContexts = gc[0].nContexts;
  int nranks = gc[0].nranks;
  for (int c = 0; c < nContexts; c++) {
    IbCastRmaTeardownWriteOnly(&gc[c]);
    if (gc[c].fullRecvComm) {
      for (int i = 0; i < nranks; i++) {
        NCCLCHECK(netIbCast.closeRecv(gc[c].fullRecvComm[i]));
      }
      free(gc[c].fullRecvComm);
      gc[c].fullRecvComm = NULL;
    }

    if (gc[c].fullSendComm) {
      for (int i = 0; i < nranks; i++) {
        NCCLCHECK(netIbCast.closeSend(gc[c].fullSendComm[i]));
      }
      free(gc[c].fullSendComm);
      gc[c].fullSendComm = NULL;
    }
  }
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                            uint64_t mr_flags, void** mhandle) {
  struct CastIbGinCollComm* cComm = (struct CastIbGinCollComm*)collComm;
  struct IbCastRmaProxyMrHandle* ginMrHandle;
  NCCLCHECK(ncclCalloc(&ginMrHandle, 1));

  NCCLCHECKNOWARN(IbCastRegMrDmaBufInternal(cComm->recvComm, data, size, type, offset, fd, mr_flags,
                                            (void**)&ginMrHandle->mrHandle),
                  NCCL_NET);

  NCCLCHECK(ncclCalloc(&ginMrHandle->base_vas, cComm->nranks));
  NCCLCHECK(ncclCalloc(&ginMrHandle->rkeys, cComm->nranks));
  NCCLCHECK(ncclCalloc(&ginMrHandle->lkeys, cComm->nranks));

  NCCLCHECK(cComm->allGather(cComm, &data, ginMrHandle->base_vas, sizeof(uintptr_t)));
  NCCLCHECK(cComm->allGather(cComm, &ginMrHandle->mrHandle->mrs[0]->rkey, ginMrHandle->rkeys, sizeof(uint32_t)));
  NCCLCHECK(cComm->allGather(cComm, &ginMrHandle->mrHandle->mrs[0]->lkey, ginMrHandle->lkeys, sizeof(uint32_t)));

  ginMrHandle->type = type;

  *mhandle = ginMrHandle;

  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags,
                                      void** mhandle) {
  return IbCastRmaIbProxyRegMrSymDmaBuf(collComm, data, size, type, 0, -1, mr_flags, mhandle);
}

ncclResult_t IbCastRmaIbProxyDeregMrSym(void* collComm, void* mhandle) {
  struct CastIbGinCollComm* cComm = (struct CastIbGinCollComm*)collComm;
  struct IbCastRmaProxyMrHandle* ginMrHandle = (struct IbCastRmaProxyMrHandle*)mhandle;

  NCCLCHECK(netIbCast.deregMr(cComm->recvComm, ginMrHandle->mrHandle));
  free(ginMrHandle->base_vas);
  free(ginMrHandle->rkeys);
  free(ginMrHandle->lkeys);
  free(ginMrHandle);
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyCloseColl(void* collComm) {
  free(collComm);
  return ncclSuccess;
}

extern ncclRma_t IbCastRmaIbProxy;

static ncclResult_t IbCastPostDataChunks(struct ibv_qp* qp, struct ibv_send_wr* wr_template, uint32_t lkey,
                                         uintptr_t localAddr, uint64_t remoteAddr, size_t size,
                                         int sendFlagsLast, struct ibv_send_wr* tail, uint32_t lastImmBe = 0) {
  struct ibv_send_wr stackWrs[IB_CAST_MAX_STACK_WRS];
  struct ibv_sge stackSges[IB_CAST_MAX_STACK_WRS];
  struct ibv_send_wr* extraWrs = NULL;
  struct ibv_sge* extraSges = NULL;
  struct ibv_send_wr* head = NULL;
  struct ibv_send_wr* prev = NULL;
  struct ibv_send_wr* bad_wr = NULL;
  ncclResult_t ret = ncclSuccess;

  const uint32_t cap = IbCastMaxPostSendBytes;
  // A zero-length iput is still one signaled write, as before the split.
  const size_t nChunks = size == 0 ? 1 : (size / cap) + ((size % cap) != 0);
  if (nChunks > IB_CAST_MAX_STACK_WRS) {
    NCCLCHECKGOTO(ncclCalloc(&extraWrs, nChunks), ret, out);
    NCCLCHECKGOTO(ncclCalloc(&extraSges, nChunks), ret, out);
  } else {
    extraWrs = stackWrs;
    extraSges = stackSges;
  }

  for (size_t i = 0; i < nChunks; i++) {
    struct ibv_send_wr* chunkWr = &extraWrs[i];
    struct ibv_sge* chunkSge = &extraSges[i];
    const uint32_t chunk = size == 0 ? 0 : (uint32_t)std::min((size_t)cap, size);
    size -= chunk;

    *chunkWr = *wr_template;
    chunkSge->addr = localAddr;
    chunkSge->length = chunk;
    chunkSge->lkey = lkey;
    chunkWr->sg_list = chunkSge;
    chunkWr->num_sge = 1;
    chunkWr->send_flags = 0;
    chunkWr->wr.rdma.remote_addr = remoteAddr;
    if (i + 1 == nChunks && lastImmBe) {
      chunkWr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
      chunkWr->imm_data = lastImmBe;
    }
    chunkWr->next = NULL;
    if (prev) prev->next = chunkWr;
    else head = chunkWr;
    prev = chunkWr;
    localAddr += chunk;
    remoteAddr += chunk;
  }
  if (prev) prev->send_flags = sendFlagsLast;
  if (tail) {
    if (prev) prev->next = tail;
    else head = tail;
  }
  ret = wrap_ibv_post_send(qp, head, &bad_wr);
out:
  if (extraWrs != NULL && extraWrs != stackWrs) free(extraWrs);
  if (extraSges != NULL && extraSges != stackSges) free(extraSges);
  return ret;
}

// The GIN ops share this request setup. A get records the peer in iget, everything else in iput; the two are one union.
static ncclResult_t IbCastRmaPrepareGinRequest(struct ncclIbSendComm* comm, struct IbCastRmaIbProxyCtx* ctx, int type,
                                               uint32_t rank, struct ncclIbRequest** out) {
  struct ncclIbRequest* req;
  NCCLCHECK(IbCastGetRequest(&comm->base, &req));
  req->ginProxyCtx = ctx;
  req->type = type;
  req->sock = &comm->base.sock;
  if (type == NCCL_NET_IB_REQ_GIN_IGET) req->iget.rank = rank;
  else req->iput.rank = rank;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) req->devBases[i] = &comm->devs[i].base;
  *out = req;
  return ncclSuccess;
}

// A data RDMA work request: one SGE filled in later by IbCastPostDataChunks, signaled by the caller.
static void IbCastRmaInitRdmaWr(struct ibv_send_wr* wr, enum ibv_wr_opcode opcode, uint64_t wrId, uint32_t rkey) {
  memset(wr, 0, sizeof(*wr));
  wr->opcode = opcode;
  wr->wr_id = wrId;
  wr->wr.rdma.rkey = rkey;
  wr->sg_list = NULL;
  wr->num_sge = 1;
}

ncclResult_t IbCastRmaIbProxyIPut(void* ginCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                  uint64_t dstOff, void* dstMhandle, uint32_t rank, uint32_t optFlags,
                                  void** request) {
  (void)optFlags;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];

  struct IbCastRmaProxyMrHandle* srcMrHandle = (struct IbCastRmaProxyMrHandle*)srcMhandle;
  struct IbCastRmaProxyMrHandle* dstMrHandle = (struct IbCastRmaProxyMrHandle*)dstMhandle;

  void* srcPtr = (void*)(srcMrHandle->base_vas[ginProxyCtx->rank] + srcOff);
  void* dstPtr = (void*)(dstMrHandle->base_vas[rank] + dstOff);
  uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
  uint32_t rkey = dstMrHandle->rkeys[rank];

  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];
  struct ncclIbQp* qp = &comm->base.qps[0];

  struct ncclIbRequest* req;
  NCCLCHECK(IbCastRmaPrepareGinRequest(comm, ginProxyCtx, NCCL_NET_IB_REQ_GIN_IPUT, rank, &req));

  struct ibv_send_wr wr_template;
  IbCastRmaInitRdmaWr(&wr_template, IBV_WR_RDMA_WRITE, req - comm->base.reqs, rkey);

  NCCLCHECK(IbCastPostDataChunks(qp->qp, &wr_template,
                                 lkey, (uintptr_t)srcPtr,
                                 (uint64_t)dstPtr, size,
                                 IBV_SEND_SIGNALED, NULL));
  IbCastAddEvent(req, qp->devIndex);

  *request = req;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyIGet(void* ginCtx, int context, uint64_t remoteOffset, void* remoteMhandle, size_t size,
                                  uint64_t localOffset, void* localMhandle, uint32_t rank, uint32_t optFlags,
                                  void** request) {
  (void)optFlags;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];

  struct IbCastRmaProxyMrHandle* remoteMrHandle = (struct IbCastRmaProxyMrHandle*)remoteMhandle;
  struct IbCastRmaProxyMrHandle* localMrHandle = (struct IbCastRmaProxyMrHandle*)localMhandle;

  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];
  struct ncclIbQp* qp = &comm->base.qps[0];

  struct ncclIbRequest* req;
  NCCLCHECK(IbCastRmaPrepareGinRequest(comm, ginProxyCtx, NCCL_NET_IB_REQ_GIN_IGET, rank, &req));

  void* remotePtr = (void*)(remoteMrHandle->base_vas[rank] + remoteOffset);
  void* localPtr = (void*)(localMrHandle->base_vas[ginProxyCtx->rank] + localOffset);
  uint32_t rkey = remoteMrHandle->rkeys[rank];
  uint32_t lkey = localMrHandle->mrHandle->mrs[0]->lkey;

  struct ibv_send_wr wr_template;
  IbCastRmaInitRdmaWr(&wr_template, IBV_WR_RDMA_READ, req - comm->base.reqs, rkey);

  // Same split as iput: only the last read is signaled. TODO: Potentially optimize this?
  NCCLCHECK(IbCastPostDataChunks(qp->qp, &wr_template,
                                 lkey, (uintptr_t)localPtr,
                                 (uint64_t)remotePtr, size,
                                 IBV_SEND_SIGNALED, NULL));
  IbCastAddEvent(req, qp->devIndex);

  *request = req;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyIPutSignal(void* ginCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                        uint64_t dstOff, void* dstMhandle, uint32_t rank, uint64_t signalOff,
                                        void* signalMhandle, uint64_t signalValue, uint32_t signalOp,
                                        bool isStrongSignal, uint32_t optFlags, void** request) {
  (void)isStrongSignal;
  (void)optFlags;
  if (signalOp != NCCL_NET_SIGNAL_OP_INC && signalOp != NCCL_NET_SIGNAL_OP_ADD) {
    WARN("IbCastRmaIbProxyIPutSignal: Unsupported signalOp %u", signalOp);
    return ncclInvalidArgument;
  }

  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];

  struct IbCastRmaProxyMrHandle* srcMrHandle = (struct IbCastRmaProxyMrHandle*)srcMhandle;
  struct IbCastRmaProxyMrHandle* dstMrHandle = (struct IbCastRmaProxyMrHandle*)dstMhandle;
  struct IbCastRmaProxyMrHandle* signalMrHandle = (struct IbCastRmaProxyMrHandle*)signalMhandle;

  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];
  struct ncclIbQp* qp = &comm->base.qps[0];
  int devIndex = qp->devIndex;

  struct ncclIbRequest* req;
  NCCLCHECK(IbCastRmaPrepareGinRequest(comm, ginProxyCtx, NCCL_NET_IB_REQ_GIN_IPUT, rank, &req));

  struct ibv_send_wr wr[2];
  memset(&wr, 0, sizeof(wr));
  struct ibv_sge signalSge;
  memset(&signalSge, 0, sizeof(signalSge));

  // Size 0 posts only the signal. A size with no destination posts the empty wr[0] instead.
  void* srcPtr = NULL;
  void* dstPtr = NULL;
  uint32_t lkey = 0;
  const bool postData = size > 0 && dstMrHandle;
  if (postData) {
    srcPtr = (void*)(srcMrHandle->base_vas[ginProxyCtx->rank] + srcOff);
    dstPtr = (void*)(dstMrHandle->base_vas[rank] + dstOff);
    lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
    uint32_t rkey = dstMrHandle->rkeys[rank];

    // PUT
    IbCastRmaInitRdmaWr(&wr[0], IBV_WR_RDMA_WRITE, req - comm->base.reqs, rkey);
  }

  void* signalPtr = (void*)(signalMrHandle->base_vas[rank] + signalOff);
  uint32_t signalRkey = signalMrHandle->rkeys[rank];

  // SIGNAL
  wr[1].opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
  wr[1].send_flags = IBV_SEND_SIGNALED;
  wr[1].wr_id = req - comm->base.reqs;  // used for matching completions with request
  wr[1].next = NULL;
  wr[1].wr.atomic.remote_addr = (uint64_t)signalPtr;
  wr[1].wr.atomic.compare_add = signalOp == NCCL_NET_SIGNAL_OP_INC ? 1 : signalValue;
  wr[1].wr.atomic.rkey = signalRkey;
  wr[1].sg_list = &signalSge;
  wr[1].num_sge = 1;

  signalSge.addr = (uintptr_t)&comm->putSignalScratchpad;
  signalSge.length = sizeof(comm->putSignalScratchpad);
  signalSge.lkey = comm->devs[devIndex].putSignalScratchpadMr->lkey;

  if (postData) {
    NCCLCHECK(IbCastPostDataChunks(qp->qp, &wr[0], lkey, (uintptr_t)srcPtr, (uint64_t)dstPtr, size,
                                   0, &wr[1]));
  } else {
    struct ibv_send_wr* bad_wr;
    NCCLCHECK(wrap_ibv_post_send(qp->qp, size > 0 ? &wr[0] : &wr[1], &bad_wr));
  }
  IbCastAddEvent(req, qp->devIndex);
  *request = req;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyTest(void* collComm, void* request, int* done) {
  struct ncclIbRequest* req = (struct ncclIbRequest*)request;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = (struct IbCastRmaIbProxyCtx*)req->ginProxyCtx;
  int rank = req->iput.rank;
  *done = 0;

  if (req->events[0] == 0) {
    *done = 1;
    NCCLCHECK(IbCastFreeRequest(req));
    return ncclSuccess;
  }
  int wrDone = 0;
  struct ibv_wc wc[4];

  ncclIbNetCommBase* commBase;
  ncclIbNetCommDevBase* devBase;
  if (req->type == NCCL_NET_IB_REQ_FLUSH) {
    struct ncclIbRecvComm* comm = (struct ncclIbRecvComm*)ginProxyCtx->fullRecvComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
  } else {
    struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
  }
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
           IbCastReqTypeStr[req->type], localGidStr ? " localGid " : "", localGidString,
           remoteGidStr ? " remoteGids" : "", remoteGidString, hcaName);
      return ncclRemoteError;
    }

    struct ncclIbRequest* wcReq = commBase->reqs + wc[i].wr_id;

    wcReq->events[0]--;
    if (wcReq == req && wcReq->events[0] == 0) {
      *done = 1;
      NCCLCHECK(IbCastFreeRequest(wcReq));
    }
  }
  return ncclSuccess;
}

// GDR visibility fence: loopback RDMA READ of local GPU memory. Write-only mode keeps that READ when this NIC
// completes it (only FETCH_ADD failed, see readFlush). Otherwise it posts no READ, and WRITE_WITH_IMM cannot replace it
// (it cannot snoop shader L2), so RCCL has no fence of its own for a GPU window. A device-to-host copy would not be one
// either: it does not order earlier inbound PCIe writes. On AINIC the driver does the GDR flush, and the GDR flush
// setting (NCCL_GDR_FLUSH_DISABLE, default 1) says to rely on it, the same as the P2P path does, so the flush then
// completes at once and posts nothing. Anywhere else, or when the user asked for the flush back with
// NCCL_GDR_FLUSH_DISABLE=0, there is nothing to rely on and the flush is declined with an error.
static ncclResult_t IbCastRmaWriteOnlyGpuFlushAllowed(struct IbCastRmaIbProxyCtx* ctx) {
  if (!(IbCastAinicRoce && IbCastGdrFlushDisable)) {
    WARN("NET/IB/GIN: iflush of a GPU window is not supported in write-only mode: there is no RDMA READ to fence the "
         "NIC's earlier writes into GPU memory with. Use a NIC that completes RDMA READ, or on AINIC leave "
         "NCCL_GDR_FLUSH_DISABLE at 1 to rely on the driver's GDR flush");
    return ncclInvalidUsage;
  }
  if (!ctx->driverFlushNoted) {
    ctx->driverFlushNoted = true;
    INFO(NCCL_NET, "NET/IB/GIN: write-only mode has no RDMA READ: iflush of a GPU window completes at once and relies on "
                   "the AINIC driver's GDR flush (NCCL_GDR_FLUSH_DISABLE=1)");
  }
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyIFlush(void* ginCtx, int context, void* mhandle, uint32_t rank, void** request) {
  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];
  struct ncclIbRecvComm* comm = (struct ncclIbRecvComm*)ginProxyCtx->fullRecvComm[rank];
  struct IbCastRmaProxyMrHandle* ginMrHandle = (struct IbCastRmaProxyMrHandle*)mhandle;
  struct ncclIbQp* qp = &comm->devs[0].gpuFlush.qp;

  const bool gpuWindow = ginMrHandle->type == NCCL_PTR_CUDA;
  const bool noRead = ginProxyCtx->writeOnly && !(gpuWindow && ginProxyCtx->readFlush);
  // Decided before a request is taken, so a declined flush leaves nothing to release.
  if (noRead && gpuWindow) NCCLCHECK(IbCastRmaWriteOnlyGpuFlushAllowed(ginProxyCtx));

  struct ncclIbRequest* req;
  NCCLCHECK(IbCastGetRequest(&comm->base, &req));
  req->type = NCCL_NET_IB_REQ_FLUSH;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->ginProxyCtx = ginProxyCtx;

  if (noRead) {
    // No WR is posted: the request carries no events and completes on its first test.
    *request = req;
    return ncclSuccess;
  }

  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = req - comm->base.reqs;

  // The flush QP is a loopback (self-connected on the local recv comm), so the
  // RDMA READ target must be locally-registered memory. Use localRank, not rank
  // (the remote peer): rkeys[rank] is the remote's rkey, invalid in the local PD.
  int localRank = ginProxyCtx->rank;
  void* flushPtr = (void*)(ginMrHandle->base_vas[localRank]);
  wr.wr.rdma.remote_addr = (uint64_t)flushPtr;
  wr.wr.rdma.rkey = ginMrHandle->rkeys[localRank];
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

  IbCastAddEvent(req, qp->devIndex);

  TRACE(NCCL_NET, "NET/IB: %s: Flush request posted (req=%p, comm=%p, wr_id=%ld)", __func__, req, req->base, wr.wr_id);

  *request = req;
  return ncclSuccess;
}

// The consumer returns its ring head to the producer every N/4 consumed slots. It is not published per slot or per
// progress pass. Only a producer that sees a full ring waits on this value, and then at least N - N/4 + 1 slots are
// pending, so the consumer always reaches the next threshold and publishes. While traffic is idle at most N/4 - 1
// consumed slots stay unpublished, and nothing waits on them.
#define IBCAST_GIN_READPOS_BATCH (IBCAST_GIN_MAILBOX_DEPTH / 4)
static_assert(IBCAST_GIN_READPOS_BATCH >= 1, "the read-position publish threshold must be at least one slot");

static bool IbCastRmaLocalWriteOnly(int mergedDev) {
  int64_t pref = rcclParamIbCastWriteOnly();
  if (pref == 0) return false;
  if (pref == 1) return true;
  if (mergedDev < 0 || mergedDev >= IbCastNMergedDevs) return false;
  const ncclNetVDeviceProps_t* vProps = &IbCastMergedDevs[mergedDev].vProps;
  for (int i = 0; i < vProps->ndevs; i++) {
    int phys = vProps->devs[i];
    if (phys < 0 || phys >= IbCastNDevs) continue;
    if (IbCastDevs[phys].rdmaReadSupported == 0 || IbCastDevs[phys].atomicSupported == 0) return true;
  }
  return false;
}

// The flush READ is a loopback on this NIC, so only the local probe matters. Unknown counts as not working.
static bool IbCastRmaLocalReadWorks(int mergedDev) {
  if (mergedDev < 0 || mergedDev >= IbCastNMergedDevs) return false;
  const ncclNetVDeviceProps_t* vProps = &IbCastMergedDevs[mergedDev].vProps;
  if (vProps->ndevs <= 0) return false;
  for (int i = 0; i < vProps->ndevs; i++) {
    int phys = vProps->devs[i];
    if (phys < 0 || phys >= IbCastNDevs || IbCastDevs[phys].rdmaReadSupported != 1) return false;
  }
  return true;
}

static ncclResult_t IbCastRmaAgreeWriteOnly(struct CastIbGinCollComm* cComm, char* handles, bool* writeOnly) {
  int nWo = 0, nNat = 0;
  for (int r = 0; r < cComm->nranks; r++) {
    struct ncclIbHandle* h = (struct ncclIbHandle*)(handles + (size_t)r * NCCL_NET_HANDLE_MAXSIZE);
    if (h->isRmaWriteOnly) nWo++;
    else nNat++;
  }
  if (nWo && nNat) {
    WARN("NET/IB/GIN: mixed RCCL_IB_WRITE_ONLY across ranks (%d write-only, %d native); every rank must use the same mode",
         nWo, nNat);
    return ncclInvalidUsage;
  }
  *writeOnly = nWo > 0;
  return ncclSuccess;
}

static struct ibv_pd* IbCastRmaPeerPd(struct IbCastRmaIbProxyCtx* gc, struct CastIbGinCollComm* cComm) {
  if (cComm && cComm->ib.pd) return cComm->ib.pd;
  for (int p = 0; p < gc->nranks; p++) {
    struct ncclIbRecvComm* rComm = (struct ncclIbRecvComm*)gc->fullRecvComm[p];
    if (rComm && rComm->devs[0].base.pd) return rComm->devs[0].base.pd;
  }
  return NULL;
}

static void IbCastRmaTeardownWriteOnly(struct IbCastRmaIbProxyCtx* gc) {
  if (gc->peers == NULL) return;
  for (int p = 0; p < gc->nranks; p++) {
    struct IbCastGinPeerCtrl* peer = &gc->peers[p];
    if (peer->rxMr) (void)wrap_ibv_dereg_mr(peer->rxMr);
    if (peer->txMr) (void)wrap_ibv_dereg_mr(peer->txMr);
    if (peer->readPosMr) (void)wrap_ibv_dereg_mr(peer->readPosMr);
    if (peer->remoteReadPosMr) (void)wrap_ibv_dereg_mr(peer->remoteReadPosMr);
    free(peer->rxMailbox);
    free(peer->txStaging);
    free(peer->queue);
  }
  free(gc->peers);
  gc->peers = NULL;
  IbCastSigSdmaRefRelease();
  gc->writeOnly = false;
  gc->readFlush = false;
}

static ncclResult_t IbCastRmaSetupWriteOnly(struct IbCastRmaIbProxyCtx* gc, struct CastIbGinCollComm* cComm) {
  ncclResult_t ret = ncclSuccess;
  struct ibv_pd* pd = IbCastRmaPeerPd(gc, cComm);
  struct IbCastGinWriteOnlyXchg *mine = NULL, *theirs = NULL;
  if (pd == NULL) {
    WARN("NET/IB/GIN: write-only setup has no protection domain");
    return ncclInternalError;
  }
  NCCLCHECKGOTO(ncclCalloc(&gc->peers, gc->nranks), ret, fail);
  (void)IbCastSignalMode();  // reports the selected mode once
  IbCastSigSdmaRefAdd();  // balanced by IbCastRmaTeardownWriteOnly, which frees gc->peers
  NCCLCHECKGOTO(ncclCalloc(&mine, gc->nranks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&theirs, gc->nranks), ret, fail);
  for (int p = 0; p < gc->nranks; p++) {
    if (gc->fullSendComm[p] == NULL || gc->fullRecvComm[p] == NULL) continue;
    struct IbCastGinPeerCtrl* peer = &gc->peers[p];
    NCCLCHECKGOTO(ncclIbMalloc((void**)&peer->rxMailbox, sizeof(*peer->rxMailbox) * IBCAST_GIN_MAILBOX_DEPTH), ret,
                  fail);
    NCCLCHECKGOTO(ncclIbMalloc((void**)&peer->txStaging, sizeof(*peer->txStaging) * IBCAST_GIN_MAILBOX_DEPTH), ret,
                  fail);
    memset(peer->rxMailbox, 0, sizeof(*peer->rxMailbox) * IBCAST_GIN_MAILBOX_DEPTH);
    memset(peer->txStaging, 0, sizeof(*peer->txStaging) * IBCAST_GIN_MAILBOX_DEPTH);
    NCCLCHECKGOTO(wrap_ibv_reg_mr(&peer->rxMr, pd, peer->rxMailbox, sizeof(*peer->rxMailbox) * IBCAST_GIN_MAILBOX_DEPTH,
                                  IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE),
                  ret, fail);
    NCCLCHECKGOTO(wrap_ibv_reg_mr(&peer->txMr, pd, peer->txStaging, sizeof(*peer->txStaging) * IBCAST_GIN_MAILBOX_DEPTH,
                                  IBV_ACCESS_LOCAL_WRITE),
                  ret, fail);
    NCCLCHECKGOTO(wrap_ibv_reg_mr(&peer->readPosMr, pd, (void*)&peer->readPos, sizeof(peer->readPos),
                                  IBV_ACCESS_LOCAL_WRITE),
                  ret, fail);
    NCCLCHECKGOTO(wrap_ibv_reg_mr(&peer->remoteReadPosMr, pd, (void*)&peer->remoteReadPos, sizeof(peer->remoteReadPos),
                                  IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE),
                  ret, fail);
    mine[p].mailboxAddr = (uint64_t)(uintptr_t)peer->rxMailbox;
    mine[p].mailboxRkey = peer->rxMr->rkey;
    mine[p].readPosAddr = (uint64_t)(uintptr_t)&peer->remoteReadPos;
    mine[p].readPosRkey = peer->remoteReadPosMr->rkey;
  }
  NCCLCHECKGOTO(cComm->allToAll(cComm, mine, theirs, sizeof(*mine)), ret, fail);
  for (int p = 0; p < gc->nranks; p++) {
    if (gc->fullSendComm[p] == NULL || gc->fullRecvComm[p] == NULL) continue;
    gc->peers[p].peerMailboxAddr = theirs[p].mailboxAddr;
    gc->peers[p].peerMailboxRkey = theirs[p].mailboxRkey;
    gc->peers[p].peerReadPosAddr = theirs[p].readPosAddr;
    gc->peers[p].peerReadPosRkey = theirs[p].readPosRkey;
  }
  free(mine);
  free(theirs);
  return ncclSuccess;
fail:
  free(mine);
  free(theirs);
  IbCastRmaTeardownWriteOnly(gc);
  return ret;
}

static ncclResult_t IbCastRmaPostCtrlWrite(struct ncclIbSendComm* comm, uint64_t localAddr, uint32_t lkey, uint32_t len,
                                           uint64_t remoteAddr, uint32_t rkey, uint64_t wrId, uint32_t immBe,
                                           bool signaled) {
  struct ibv_sge sge;
  memset(&sge, 0, sizeof(sge));
  sge.addr = localAddr;
  sge.length = len;
  sge.lkey = lkey;
  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = wrId;
  wr.opcode = immBe ? IBV_WR_RDMA_WRITE_WITH_IMM : IBV_WR_RDMA_WRITE;
  if (immBe) wr.imm_data = immBe;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wr.wr.rdma.remote_addr = remoteAddr;
  wr.wr.rdma.rkey = rkey;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  struct ibv_send_wr* bad_wr;
  return wrap_ibv_post_send(comm->base.qps[0].qp, &wr, &bad_wr);
}

// Credit return: write our ring head (readPos) into the producer's remoteReadPos once IBCAST_GIN_READPOS_BATCH more
// slots have been consumed since the last publish. A failed post leaves lastPublished unchanged, so the next consumed
// slot retries.
static ncclResult_t IbCastRmaPublishReadPos(struct IbCastRmaIbProxyCtx* gc, int peerRank) {
  struct IbCastGinPeerCtrl* peer = &gc->peers[peerRank];
  if ((peer->readPos - peer->lastPublished) < IBCAST_GIN_READPOS_BATCH) return ncclSuccess;
  if (peer->peerReadPosAddr == 0 || peer->readPosMr == NULL) return ncclSuccess;
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)gc->fullSendComm[peerRank];
  if (comm == NULL) return ncclSuccess;
  NCCLCHECK(IbCastRmaPostCtrlWrite(comm, (uint64_t)(uintptr_t)&peer->readPos, peer->readPosMr->lkey, sizeof(uint64_t),
                                   peer->peerReadPosAddr, peer->peerReadPosRkey, NCCL_IB_RECV_WR_ID_DUMMY, 0, true));
  peer->lastPublished = peer->readPos;
  return ncclSuccess;
}

// Signal cells in GPU memory are usually being polled by a kernel that is still running when the CPU applies the
// update. A blocking cudaMemcpy goes through the legacy default stream and is ordered behind that kernel, so the
// kernel waits for the signal and the signal waits for the kernel. Copy on a private non-blocking stream instead.
// One stream per (progress thread, device), created on first use and destroyed when the thread exits.
struct IbCastRmaSignalStreams {
  std::unordered_map<int, cudaStream_t> streams;
  ~IbCastRmaSignalStreams() {
    for (auto& kv : streams) (void)cudaStreamDestroy(kv.second);
  }
};

// Returns the calling thread's private non-blocking stream for 'dev', creating it on first use.
static ncclResult_t IbCastRmaPrivateStream(int dev, cudaStream_t* stream) {
  static thread_local IbCastRmaSignalStreams signalStreams;
  auto it = signalStreams.streams.find(dev);
  if (it == signalStreams.streams.end()) {
    cudaStream_t s;
    CUDACHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    signalStreams.streams.emplace(dev, s);
    *stream = s;
  } else {
    *stream = it->second;
  }
  return ncclSuccess;
}

// RCCL_IB_WRITE_ONLY_SIGNAL_MODE: 0 copy RMW per signal, 1 batched kernel, 2 batched SDMA (falls back to 1).
RCCL_PARAM(IbCastWriteOnlySignalMode, "IB_WRITE_ONLY_SIGNAL_MODE", 0);
#define IBCAST_SIGNAL_MODE_COPY 0
#define IBCAST_SIGNAL_MODE_KERNEL 1
#define IBCAST_SIGNAL_MODE_SDMA 2

// The selected apply mode. 0, 1 and 2 exist: any other value is reported and treated as the default. Mode 2 without
// the SDMA build is reported and treated as 1, the kernel it falls back to anyway. The first call logs the choice.
static int IbCastSignalMode() {
  const int64_t value = rcclParamIbCastWriteOnlySignalMode();
  int mode = IBCAST_SIGNAL_MODE_COPY;
  if (value == IBCAST_SIGNAL_MODE_KERNEL || value == IBCAST_SIGNAL_MODE_SDMA) mode = (int)value;
#ifndef ENABLE_ROCSHMEM_GIN
  if (mode == IBCAST_SIGNAL_MODE_SDMA) mode = IBCAST_SIGNAL_MODE_KERNEL;
#endif
  static std::once_flag logged;
  std::call_once(logged, [&]() {
    if (value != IBCAST_SIGNAL_MODE_COPY && value != IBCAST_SIGNAL_MODE_KERNEL && value != IBCAST_SIGNAL_MODE_SDMA) {
      WARN("NET/IB/GIN: RCCL_IB_WRITE_ONLY_SIGNAL_MODE=%lld is not 0, 1 or 2, using 0", (long long)value);
    }
#ifndef ENABLE_ROCSHMEM_GIN
    if (value == IBCAST_SIGNAL_MODE_SDMA) {
      WARN("NET/IB/GIN: RCCL_IB_WRITE_ONLY_SIGNAL_MODE=2 needs the --rocshmem-gin build, using 1");
    }
#endif
    const char* what = mode == IBCAST_SIGNAL_MODE_SDMA ? "host-driven SDMA adds (mode 2)"
                       : mode == IBCAST_SIGNAL_MODE_KERNEL ? "a batched kernel (mode 1)"
                                                            : "per-signal copies (mode 0)";
    INFO(NCCL_NET, "NET/IB/GIN: write-only signals to GPU memory are applied by %s", what);
  });
  return mode;
}

// Device that owns the cell, or the calling thread's device if HIP does not know the pointer.
static ncclResult_t IbCastRmaCellDevice(uint64_t cellAddr, int* dev) {
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, (void*)(uintptr_t)cellAddr) == cudaSuccess) {
    *dev = attr.device;
  } else {
    (void)cudaGetLastError();
    CUDACHECK(cudaGetDevice(dev));
  }
  return ncclSuccess;
}
struct IbCastSigPending { int dev = -1; int n = 0; IbCastSigBatchArgs args; };
static thread_local IbCastSigPending ibCastSigPending;

#ifdef ENABLE_ROCSHMEM_GIN
// ibCastSigSdmaMutex guards the maps below and is the only lock the progress thread takes (in IbCastSigSdmaSubmit), so it
// is never held across a call that can block on the GPU. ibCastSigSdmaCreateMutex serializes create and destroy, which can.
static std::mutex ibCastSigSdmaMutex;
static std::mutex ibCastSigSdmaCreateMutex;  // lock order: create mutex, then ibCastSigSdmaMutex
static std::unordered_map<int, gin_anvil_sdma_host_inc_t> ibCastSigSdmaCtx;  // device -> context
static std::unordered_map<int, bool> ibCastSigSdmaFailed;                      // device -> create failed once
static int ibCastSigSdmaRefs = 0;

// Creates the device's SDMA context if it does not exist. Called from context setup, never from the progress thread:
// the Anvil queue constructor issues a blocking hipMemcpy, which deadlocks against a kernel that is already running on
// the device and waiting for a signal this thread would apply. The create runs without ibCastSigSdmaMutex for the same
// reason: another device's progress thread must still be able to submit while it waits.
static void IbCastSigSdmaEnsure(int dev) {
  std::lock_guard<std::mutex> createLock(ibCastSigSdmaCreateMutex);
  {
    std::lock_guard<std::mutex> lock(ibCastSigSdmaMutex);
    if (ibCastSigSdmaCtx.count(dev) || ibCastSigSdmaFailed[dev]) return;
  }
  gin_anvil_sdma_host_inc_t h = nullptr;
  const int rc = gin_anvil_sdma_host_inc_create(dev, &h);
  std::lock_guard<std::mutex> lock(ibCastSigSdmaMutex);
  if (rc != 0) {
    ibCastSigSdmaFailed[dev] = true;
    WARN("NET/IB/GIN: SDMA signal scheme unavailable on device %d, using the kernel scheme", dev);
    return;
  }
  ibCastSigSdmaCtx[dev] = h;
  INFO(NCCL_NET, "NET/IB/GIN: write-only signals on device %d are applied by host-driven SDMA atomic adds", dev);
}

static void IbCastSigSdmaRefAdd() {
  {
    std::lock_guard<std::mutex> lock(ibCastSigSdmaMutex);
    ibCastSigSdmaRefs++;
  }
  int dev = -1;
  if (IbCastSignalMode() == IBCAST_SIGNAL_MODE_SDMA && cudaGetDevice(&dev) == cudaSuccess) {
    IbCastSigSdmaEnsure(dev);
  }
}

static void IbCastSigSdmaRefRelease() {
  std::lock_guard<std::mutex> createLock(ibCastSigSdmaCreateMutex);
  std::unordered_map<int, gin_anvil_sdma_host_inc_t> doomed;
  {
    std::lock_guard<std::mutex> lock(ibCastSigSdmaMutex);
    if (--ibCastSigSdmaRefs > 0) return;
    doomed.swap(ibCastSigSdmaCtx);
    ibCastSigSdmaFailed.clear();
    ibCastSigSdmaRefs = 0;
  }
  for (auto& kv : doomed) gin_anvil_sdma_host_inc_destroy(kv.second);
}

// Submits the pending batch through the device's SDMA queue. Returns false when the device has no SDMA context or the
// submit failed before anything was queued, so the caller can fall back to the kernel.
static bool IbCastSigSdmaSubmit(const IbCastSigPending& p) {
  gin_anvil_sdma_host_inc_t h = nullptr;
  {
    std::lock_guard<std::mutex> lock(ibCastSigSdmaMutex);
    auto it = ibCastSigSdmaCtx.find(p.dev);
    if (it == ibCastSigSdmaCtx.end()) return false;
    h = it->second;
  }
  gin_anvil_sdma_inc_t incs[IBCAST_SIG_BATCH_MAX];
  for (int i = 0; i < p.n; i++) {
    incs[i].gpu_addr = (uint64_t*)(uintptr_t)p.args.e[i].addr;
    incs[i].value = p.args.e[i].add;
  }
  uint64_t ticket = 0;
  return gin_anvil_sdma_host_inc_submit(h, incs, (size_t)p.n, &ticket) == 0;
}
#else
static void IbCastSigSdmaRefAdd() {}
static void IbCastSigSdmaRefRelease() {}
#endif

static ncclResult_t IbCastRmaFlushSignalBatch() {
  IbCastSigPending& p = ibCastSigPending;
  if (p.n == 0) return ncclSuccess;
#ifdef ENABLE_ROCSHMEM_GIN
  if (IbCastSignalMode() == IBCAST_SIGNAL_MODE_SDMA && IbCastSigSdmaSubmit(p)) {
    p.n = 0;
    return ncclSuccess;
  }
#endif
  int prevDev = -1;
  CUDACHECK(cudaGetDevice(&prevDev));
  if (p.dev != prevDev) CUDACHECK(cudaSetDevice(p.dev));
  ncclResult_t res = ncclSuccess;
  cudaStream_t stream;
  NCCLCHECKGOTO(IbCastRmaPrivateStream(p.dev, &stream), res, restore);
  {
    int nn = p.n;
    void* kArgs[] = {&p.args, &nn};  // the launch copies the arguments, so the batch can be reused at once
    CUDACHECKGOTO(cudaLaunchKernel((void*)IbCastSigApplyKernel, dim3(1), dim3(IBCAST_SIG_BATCH_MAX), kArgs, 0, stream),
                  res, restore);
  }
restore:
  if (p.dev != prevDev) (void)cudaSetDevice(prevDev);
  p.n = 0;
  return res;
}

static ncclResult_t IbCastRmaBatchSignal(uint64_t cellAddr, uint64_t addend) {
  IbCastSigPending& p = ibCastSigPending;
  int dev = -1;
  NCCLCHECK(IbCastRmaCellDevice(cellAddr, &dev));
  if (p.n > 0 && p.dev != dev) NCCLCHECK(IbCastRmaFlushSignalBatch());
  p.dev = dev;
  // The same cell signalled again within the batch: sum the values into the existing entry.
  for (int i = 0; i < p.n; i++) {
    if (p.args.e[i].addr == cellAddr) {
      p.args.e[i].add += addend;
      return ncclSuccess;
    }
  }
  p.args.e[p.n].addr = cellAddr;
  p.args.e[p.n].add = addend;
  if (++p.n == IBCAST_SIG_BATCH_MAX) NCCLCHECK(IbCastRmaFlushSignalBatch());
  return ncclSuccess;
}

// Mode 0: one copy-based read-modify-write per signal.
static ncclResult_t IbCastRmaCopySignalAdd(uint64_t cellAddr, uint64_t addend) {
  // Serialize the read-modify-write across progress threads: two contexts can signal the same cell.
  static std::mutex signalMutex;
  std::lock_guard<std::mutex> lock(signalMutex);

  void* cell = (void*)(uintptr_t)cellAddr;
  int prevDev = -1;
  CUDACHECK(cudaGetDevice(&prevDev));
  // The progress thread has no device of its own; use the one that owns the cell.
  int dev = prevDev;
  NCCLCHECK(IbCastRmaCellDevice(cellAddr, &dev));
  if (dev != prevDev) CUDACHECK(cudaSetDevice(dev));

  ncclResult_t res = ncclSuccess;
  cudaStream_t stream;
  NCCLCHECKGOTO(IbCastRmaPrivateStream(dev, &stream), res, restore);
  {
    uint64_t tmp = 0;
    CUDACHECKGOTO(cudaMemcpyAsync(&tmp, cell, sizeof(tmp), cudaMemcpyDeviceToHost, stream), res, restore);
    CUDACHECKGOTO(cudaStreamSynchronize(stream), res, restore);
    tmp += addend;
    CUDACHECKGOTO(cudaMemcpyAsync(cell, &tmp, sizeof(tmp), cudaMemcpyHostToDevice, stream), res, restore);
    CUDACHECKGOTO(cudaStreamSynchronize(stream), res, restore);
  }
restore:
  if (dev != prevDev) (void)cudaSetDevice(prevDev);
  return res;
}

static ncclResult_t IbCastRmaCpuSignalAdd(uint64_t cellAddr, uint64_t addend, uint32_t isCuda) {
  if (isCuda) {
    if (IbCastSignalMode() == IBCAST_SIGNAL_MODE_COPY) return IbCastRmaCopySignalAdd(cellAddr, addend);
    return IbCastRmaBatchSignal(cellAddr, addend);
  }
  COMPILER_ATOMIC_FETCH_ADD((uint64_t*)(uintptr_t)cellAddr, addend, std::memory_order_release);
  return ncclSuccess;
}

// The source range and its lkey come from the origin (from our own regMrSym exchange), so there is no lookup here.
// The NIC checks the range against the lkey's MR: a range outside the window, or a window deregistered while the get
// was in flight, fails the payload write with a protection error on our send CQ, as a native READ would at the origin.
static ncclResult_t IbCastRmaHandleGet(struct IbCastRmaIbProxyCtx* gc, int originRank, struct IbCastGinMailboxSlot* slot) {
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)gc->fullSendComm[originRank];
  if (comm == NULL) return ncclInternalError;
  struct ibv_send_wr wr_template;
  IbCastRmaInitRdmaWr(&wr_template, IBV_WR_RDMA_WRITE, NCCL_IB_RECV_WR_ID_DUMMY, slot->dstRkey);
  // The payload goes out as plain writes. The origin learns that it has landed from the GET_DATA slot that follows on
  // the same QP, so RC ordering puts the data first. That slot is sent by IbCastRmaPostPendingGetData, which cannot
  // wait for ring space from inside this handler.
  NCCLCHECK(IbCastPostDataChunks(comm->base.qps[0].qp, &wr_template, slot->srcLkey,
                                 (uintptr_t)slot->srcAddr, slot->dstAddr, slot->size, IBV_SEND_SIGNALED, NULL));
  gc->peers[originRank].pendingGetData++;
  return ncclSuccess;
}

// A completion on the receive CQ means one mailbox slot has arrived, in ring order. What it is comes from the slot.
static ncclResult_t IbCastRmaHandleSlot(struct IbCastRmaIbProxyCtx* gc, int peerRank) {
  struct IbCastGinPeerCtrl* peer = &gc->peers[peerRank];
  struct ncclIbRecvComm* rComm = (struct ncclIbRecvComm*)gc->fullRecvComm[peerRank];
  struct IbCastGinMailboxSlot* slot = &peer->rxMailbox[peer->readPos % IBCAST_GIN_MAILBOX_DEPTH];
  const uint32_t op = slot->op;
  if (op == IBCAST_GIN_OP_ATOMIC) {
    NCCLCHECK(IbCastRmaCpuSignalAdd(slot->cellAddr, slot->addend, slot->isCuda));
  } else if (op == IBCAST_GIN_OP_GET) {
    NCCLCHECK(IbCastRmaHandleGet(gc, peerRank, slot));
  } else if (op == IBCAST_GIN_OP_GET_DATA) {
    if (peer->getFifoCount == 0) {
      WARN("NET/IB/GIN: GET_DATA with no outstanding get from peer %d", peerRank);
      return ncclInternalError;
    }
    struct ncclIbRequest* req = peer->getFifo[peer->getFifoHead];
    peer->getFifoHead = (peer->getFifoHead + 1) % IBCAST_GIN_MAILBOX_DEPTH;
    peer->getFifoCount--;
    if (peer->outstandingGetData) peer->outstandingGetData--;
    if (req && req->events[0] > 0) req->events[0]--;
  } else {
    WARN("NET/IB/GIN: unknown write-only op %u in mailbox slot %lu from peer %d", op,
         (unsigned long)(peer->readPos % IBCAST_GIN_MAILBOX_DEPTH), peerRank);
    return ncclInternalError;
  }
  if (rComm && rComm->base.qps[0].qp)
    NCCLCHECK(IbCastPostRecvWorkRequest(rComm->base.qps[0].qp, &rComm->ibRecvWorkRequest));
  peer->readPos++;
  NCCLCHECK(IbCastRmaPublishReadPos(gc, peerRank));
  return ncclSuccess;
}

static ncclResult_t IbCastRmaPollOneCq(struct IbCastRmaIbProxyCtx* gc, int peerRank, struct ibv_cq* cq, bool recvCq) {
  if (cq == NULL) return ncclSuccess;
  struct ibv_wc wc[4];
  int wrDone = 0;
  NCCLCHECK(wrap_ibv_poll_cq(cq, 4, wc, &wrDone));
  for (int i = 0; i < wrDone; i++) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      WARN("NET/IB/GIN: write-only %s CQE status=%d opcode=%d vendor_err=%u peer=%d", recvCq ? "recv" : "send",
           wc[i].status, wc[i].opcode, wc[i].vendor_err, peerRank);
      return ncclRemoteError;
    }
    if (recvCq && wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
      NCCLCHECK(IbCastRmaHandleSlot(gc, peerRank));
      continue;
    }
    if (wc[i].wr_id == NCCL_IB_RECV_WR_ID_DUMMY) continue;
    // The loopback flush QP shares the recv CQ, so any other completion there is a flush READ of a recv-comm request.
    void* comm = recvCq ? gc->fullRecvComm[peerRank] : gc->fullSendComm[peerRank];
    if (comm == NULL) continue;
    if (wc[i].wr_id >= (uint64_t)NET_IB_MAX_REQUESTS) continue;
    struct ncclIbRequest* reqs =
      recvCq ? ((struct ncclIbRecvComm*)comm)->base.reqs : ((struct ncclIbSendComm*)comm)->base.reqs;
    struct ncclIbRequest* req = reqs + wc[i].wr_id;
    if (req->events[0] > 0) req->events[0]--;
  }
  return ncclSuccess;
}

static ncclResult_t IbCastRmaPostPendingGetData(struct IbCastRmaIbProxyCtx* gc, int peerRank);
static ncclResult_t IbCastRmaPostQueued(struct IbCastRmaIbProxyCtx* gc, int peerRank);

static ncclResult_t IbCastRmaProgressPass(struct IbCastRmaIbProxyCtx* gc) {
  for (int p = 0; p < gc->nranks; p++) {
    if (gc->fullRecvComm[p]) {
      struct ncclIbRecvComm* rComm = (struct ncclIbRecvComm*)gc->fullRecvComm[p];
      NCCLCHECK(IbCastRmaPollOneCq(gc, p, rComm->devs[0].base.cq, true));
    }
    if (gc->fullSendComm[p]) {
      struct ncclIbSendComm* sComm = (struct ncclIbSendComm*)gc->fullSendComm[p];
      NCCLCHECK(IbCastRmaPollOneCq(gc, p, sComm->devs[0].base.cq, false));
      NCCLCHECK(IbCastRmaPostPendingGetData(gc, p));
      NCCLCHECK(IbCastRmaPostQueued(gc, p));
    }
  }
  return ncclSuccess;
}

// A failed pass may have consumed the completion of a request that now never finishes, and the GIN proxy drops what
// rmaProgress returns. So the first failure sticks: every later progress and test call on the context returns it, and
// queryLastError reports it. The latch is deliberate and one-way. Nothing clears gc->error, so the context stays failed
// until it is destroyed; recovering would mean rebuilding it.
static ncclResult_t IbCastRmaProgressContext(struct IbCastRmaIbProxyCtx* gc) {
  if (gc == NULL || gc->peers == NULL) return ncclSuccess;
  if (gc->error != ncclSuccess) return gc->error;
  gc->error = IbCastRmaProgressPass(gc);
  {
    ncclResult_t fr = IbCastRmaFlushSignalBatch();  // apply the GPU signals collected in this pass (none in mode 0)
    if (gc->error == ncclSuccess) gc->error = fr;
  }
  return gc->error;
}

ncclResult_t IbCastRmaIbProxyProgress(void* ginCtx) {
  struct IbCastRmaIbProxyCtx* gc = (struct IbCastRmaIbProxyCtx*)ginCtx;
  if (gc == NULL) return ncclSuccess;
  int nContexts = gc[0].nContexts ? gc[0].nContexts : 1;
  for (int c = 0; c < nContexts; c++) NCCLCHECK(IbCastRmaProgressContext(&gc[c]));
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyQueryLastError(void* ginCtx, bool* hasError) {
  struct IbCastRmaIbProxyCtx* gc = (struct IbCastRmaIbProxyCtx*)ginCtx;
  *hasError = false;
  if (gc == NULL) return ncclSuccess;
  int nContexts = gc[0].nContexts ? gc[0].nContexts : 1;
  for (int c = 0; c < nContexts; c++) *hasError |= gc[c].error != ncclSuccess;
  return ncclSuccess;
}

static bool IbCastRmaMailboxHasRoom(const struct IbCastGinPeerCtrl* peer) {
  return (peer->writePos - peer->remoteReadPos) < IBCAST_GIN_MAILBOX_DEPTH;
}

// Post 'slot' (slot->op already set) to the next ring position toward 'rank'. The immediate only raises a completion
// on the receiver; the receiver reads the operation from the slot. The caller has checked that the ring has room:
// nothing here waits for credit, because a wait would have to run the progress loop of every context from inside a
// post call.
static ncclResult_t IbCastRmaFillAndPostMailbox(struct IbCastRmaIbProxyCtx* gc, int rank,
                                                struct IbCastGinMailboxSlot* slot, uint64_t wrId) {
  struct IbCastGinPeerCtrl* peer = &gc->peers[rank];
  if (!IbCastRmaMailboxHasRoom(peer)) {
    WARN("NET/IB/GIN: mailbox ring toward peer %d is full (writePos %lu, remoteReadPos %lu)", rank,
         (unsigned long)peer->writePos, (unsigned long)peer->remoteReadPos);
    return ncclInternalError;
  }
  uint64_t slotIdx = peer->writePos % IBCAST_GIN_MAILBOX_DEPTH;
  peer->txStaging[slotIdx] = *slot;
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)gc->fullSendComm[rank];
  uint64_t remote = peer->peerMailboxAddr + slotIdx * sizeof(*slot);
  NCCLCHECK(IbCastRmaPostCtrlWrite(comm, (uint64_t)(uintptr_t)&peer->txStaging[slotIdx], peer->txMr->lkey,
                                   sizeof(*slot), remote, peer->peerMailboxRkey, wrId,
                                   htobe32(IBCAST_GIN_IMM_DUMMY), true));
  peer->writePos++;
  return ncclSuccess;
}

// Send the GET_DATA slots that were held back for lack of ring space. Called only from the progress loop, and it
// never waits: it posts while the ring has room and leaves the rest for the next pass, by which time the origin's
// credit may have arrived. The origin keeps consuming independently, so this cannot deadlock. The data writes were
// posted before, and the slot follows on the same QP, so the origin sees the data first.
static ncclResult_t IbCastRmaPostPendingGetData(struct IbCastRmaIbProxyCtx* gc, int peerRank) {
  struct IbCastGinPeerCtrl* peer = &gc->peers[peerRank];
  while (peer->pendingGetData > 0 && IbCastRmaMailboxHasRoom(peer)) {
    struct IbCastGinMailboxSlot slot = {};
    slot.op = IBCAST_GIN_OP_GET_DATA;
    NCCLCHECK(IbCastRmaFillAndPostMailbox(gc, peerRank, &slot, NCCL_IB_RECV_WR_ID_DUMMY));
    peer->pendingGetData--;
  }
  return ncclSuccess;
}

static bool IbCastRmaCanPostNow(const struct IbCastGinPeerCtrl* peer, const struct IbCastGinQueuedOp* op) {
  if (op->kind == IBCAST_GIN_QUEUED_PUT) return true;
  // Held-back GET_DATA slots go first, so new work cannot starve them.
  if (!IbCastRmaMailboxHasRoom(peer) || peer->pendingGetData > 0) return false;
  // getFifo holds IBCAST_GIN_MAILBOX_DEPTH gets.
  return op->kind != IBCAST_GIN_QUEUED_GET || peer->outstandingGetData < IBCAST_GIN_MAILBOX_DEPTH;
}

// The request's events were counted when the operation was accepted, so posting does not touch them.
static ncclResult_t IbCastRmaPostOp(struct IbCastRmaIbProxyCtx* gc, int rank, struct IbCastGinQueuedOp* op) {
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)gc->fullSendComm[rank];
  struct ncclIbQp* qp = &comm->base.qps[0];
  const uint64_t wrId = op->req - comm->base.reqs;
  if (op->kind == IBCAST_GIN_QUEUED_GET) {
    struct IbCastGinPeerCtrl* peer = &gc->peers[rank];
    NCCLCHECK(IbCastRmaFillAndPostMailbox(gc, rank, &op->slot, NCCL_IB_RECV_WR_ID_DUMMY));
    peer->getFifo[(peer->getFifoHead + peer->getFifoCount) % IBCAST_GIN_MAILBOX_DEPTH] = op->req;
    peer->getFifoCount++;
    peer->outstandingGetData++;
    return ncclSuccess;
  }
  const bool isPut = op->kind == IBCAST_GIN_QUEUED_PUT;
  if (isPut || op->postData) {
    struct ibv_send_wr wr_template;
    IbCastRmaInitRdmaWr(&wr_template, IBV_WR_RDMA_WRITE, wrId, op->rkey);
    NCCLCHECK(IbCastPostDataChunks(qp->qp, &wr_template, op->lkey, op->srcAddr, op->dstAddr, op->size,
                                   isPut ? IBV_SEND_SIGNALED : 0, NULL));
  }
  if (isPut) return ncclSuccess;
  return IbCastRmaFillAndPostMailbox(gc, rank, &op->slot, wrId);
}

static ncclResult_t IbCastRmaQueueOp(struct IbCastGinPeerCtrl* peer, const struct IbCastGinQueuedOp* op) {
  if (peer->queueCount == peer->queueCap) {
    uint32_t cap = peer->queueCap ? 2 * peer->queueCap : IBCAST_GIN_MAILBOX_DEPTH;
    struct IbCastGinQueuedOp* grown;
    NCCLCHECK(ncclCalloc(&grown, cap));
    for (uint32_t i = 0; i < peer->queueCount; i++) grown[i] = peer->queue[(peer->queueHead + i) % peer->queueCap];
    free(peer->queue);
    peer->queue = grown;
    peer->queueCap = cap;
    peer->queueHead = 0;
  }
  peer->queue[(peer->queueHead + peer->queueCount) % peer->queueCap] = *op;
  peer->queueCount++;
  return ncclSuccess;
}

// Write-only operations never refuse work. One that cannot go out yet (a full ring toward the peer, a held-back
// GET_DATA, or a full getFifo) is queued, and so is everything after it to the same peer, so each peer sees the
// operations in issue order. The progress loop posts the queue as credit arrives (IbCastRmaPostQueued).
static ncclResult_t IbCastRmaSubmitOp(struct IbCastRmaIbProxyCtx* gc, int rank, struct IbCastGinQueuedOp* op) {
  struct IbCastGinPeerCtrl* peer = &gc->peers[rank];
  if (peer->queueCount == 0 && IbCastRmaCanPostNow(peer, op)) return IbCastRmaPostOp(gc, rank, op);
  return IbCastRmaQueueOp(peer, op);
}

// Called only from the progress loop, after the held-back GET_DATA slots. Posts from the head while the head can go
// out and leaves the rest for a later pass.
static ncclResult_t IbCastRmaPostQueued(struct IbCastRmaIbProxyCtx* gc, int peerRank) {
  struct IbCastGinPeerCtrl* peer = &gc->peers[peerRank];
  while (peer->queueCount > 0) {
    struct IbCastGinQueuedOp* op = &peer->queue[peer->queueHead];
    if (!IbCastRmaCanPostNow(peer, op)) break;
    NCCLCHECK(IbCastRmaPostOp(gc, peerRank, op));
    peer->queueHead = (peer->queueHead + 1) % peer->queueCap;
    peer->queueCount--;
  }
  return ncclSuccess;
}

// A put uses no mailbox slot, but it still waits behind operations queued for the same peer, to keep issue order.
ncclResult_t IbCastRmaIbProxyIPutWriteOnly(void* ginCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                           uint64_t dstOff, void* dstMhandle, uint32_t rank, uint32_t optFlags,
                                           void** request) {
  (void)optFlags;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];
  struct IbCastRmaProxyMrHandle* srcMrHandle = (struct IbCastRmaProxyMrHandle*)srcMhandle;
  struct IbCastRmaProxyMrHandle* dstMrHandle = (struct IbCastRmaProxyMrHandle*)dstMhandle;
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];

  struct IbCastGinQueuedOp op = {};
  op.kind = IBCAST_GIN_QUEUED_PUT;
  op.srcAddr = srcMrHandle->base_vas[ginProxyCtx->rank] + srcOff;
  op.lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
  op.dstAddr = dstMrHandle->base_vas[rank] + dstOff;
  op.rkey = dstMrHandle->rkeys[rank];
  op.size = size;
  NCCLCHECK(IbCastRmaPrepareGinRequest(comm, ginProxyCtx, NCCL_NET_IB_REQ_GIN_IPUT, rank, &op.req));
  IbCastAddEvent(op.req, comm->base.qps[0].devIndex);
  NCCLCHECK(IbCastRmaSubmitOp(ginProxyCtx, rank, &op));
  *request = op.req;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyIPutSignalWriteOnly(void* ginCtx, int context, uint64_t srcOff, void* srcMhandle,
                                                 size_t size, uint64_t dstOff, void* dstMhandle, uint32_t rank,
                                                 uint64_t signalOff, void* signalMhandle, uint64_t signalValue,
                                                 uint32_t signalOp, bool isStrongSignal, uint32_t optFlags,
                                                 void** request) {
  (void)isStrongSignal;
  (void)optFlags;
  if (signalOp != NCCL_NET_SIGNAL_OP_INC && signalOp != NCCL_NET_SIGNAL_OP_ADD) {
    WARN("IbCastRmaIbProxyIPutSignalWriteOnly: Unsupported signalOp %u", signalOp);
    return ncclInvalidArgument;
  }

  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];
  struct IbCastRmaProxyMrHandle* srcMrHandle = (struct IbCastRmaProxyMrHandle*)srcMhandle;
  struct IbCastRmaProxyMrHandle* dstMrHandle = (struct IbCastRmaProxyMrHandle*)dstMhandle;
  struct IbCastRmaProxyMrHandle* signalMrHandle = (struct IbCastRmaProxyMrHandle*)signalMhandle;
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];

  struct IbCastGinQueuedOp op = {};
  op.kind = IBCAST_GIN_QUEUED_PUT_SIGNAL;
  op.postData = size > 0 && dstMrHandle;
  if (op.postData) {
    op.srcAddr = srcMrHandle->base_vas[ginProxyCtx->rank] + srcOff;
    op.lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
    op.dstAddr = dstMrHandle->base_vas[rank] + dstOff;
    op.rkey = dstMrHandle->rkeys[rank];
    op.size = size;
  }
  op.slot.op = IBCAST_GIN_OP_ATOMIC;
  op.slot.cellAddr = signalMrHandle->base_vas[rank] + signalOff;
  op.slot.addend = signalOp == NCCL_NET_SIGNAL_OP_INC ? 1 : signalValue;
  op.slot.signalOp = signalOp;
  op.slot.isCuda = (signalMrHandle->type == NCCL_PTR_CUDA);
  NCCLCHECK(IbCastRmaPrepareGinRequest(comm, ginProxyCtx, NCCL_NET_IB_REQ_GIN_IPUT, rank, &op.req));
  IbCastAddEvent(op.req, comm->base.qps[0].devIndex);
  NCCLCHECK(IbCastRmaSubmitOp(ginProxyCtx, rank, &op));
  *request = op.req;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyIGetWriteOnly(void* ginCtx, int context, uint64_t remoteOffset, void* remoteMhandle,
                                           size_t size, uint64_t localOffset, void* localMhandle, uint32_t rank,
                                           uint32_t optFlags, void** request) {
  (void)optFlags;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = &((struct IbCastRmaIbProxyCtx*)ginCtx)[context];
  struct IbCastRmaProxyMrHandle* remoteMrHandle = (struct IbCastRmaProxyMrHandle*)remoteMhandle;
  struct IbCastRmaProxyMrHandle* localMrHandle = (struct IbCastRmaProxyMrHandle*)localMhandle;
  struct ncclIbSendComm* comm = (struct ncclIbSendComm*)ginProxyCtx->fullSendComm[rank];

  struct IbCastGinQueuedOp op = {};
  op.kind = IBCAST_GIN_QUEUED_GET;
  op.slot.op = IBCAST_GIN_OP_GET;
  op.slot.srcAddr = remoteMrHandle->base_vas[rank] + remoteOffset;
  op.slot.dstAddr = localMrHandle->base_vas[ginProxyCtx->rank] + localOffset;
  op.slot.size = size;
  op.slot.dstRkey = localMrHandle->rkeys[ginProxyCtx->rank];
  op.slot.srcLkey = remoteMrHandle->lkeys[rank];
  NCCLCHECK(IbCastRmaPrepareGinRequest(comm, ginProxyCtx, NCCL_NET_IB_REQ_GIN_IGET, rank, &op.req));
  // Done when the GET_DATA slot arrives (IbCastRmaHandleSlot).
  op.req->events[0] = 1;
  NCCLCHECK(IbCastRmaSubmitOp(ginProxyCtx, rank, &op));
  *request = op.req;
  return ncclSuccess;
}

ncclResult_t IbCastRmaIbProxyTestWriteOnly(void* collComm, void* request, int* done) {
  struct ncclIbRequest* req = (struct ncclIbRequest*)request;
  struct IbCastRmaIbProxyCtx* ginProxyCtx = (struct IbCastRmaIbProxyCtx*)req->ginProxyCtx;
  (void)collComm;
  NCCLCHECK(IbCastRmaProgressContext(ginProxyCtx));
  // Completions are drained only by IbCastRmaProgressContext. The stock Test polls the same CQs and indexes
  // reqs[wr_id]; write-only mode also posts signaled WRs with wr_id == NCCL_IB_RECV_WR_ID_DUMMY (read-position
  // publish, GET data), which would make it decrement events[] far outside the request array.
  *done = 0;
  if (req->events[0] == 0) {
    *done = 1;
    NCCLCHECK(IbCastFreeRequest(req));
  }
  return ncclSuccess;
}

static void IbCastRmaBindWriteOnly() {
  IbCastRmaIbProxy.iput = IbCastRmaIbProxyIPutWriteOnly;
  IbCastRmaIbProxy.iputSignal = IbCastRmaIbProxyIPutSignalWriteOnly;
  IbCastRmaIbProxy.iget = IbCastRmaIbProxyIGetWriteOnly;
  IbCastRmaIbProxy.test = IbCastRmaIbProxyTestWriteOnly;
  IbCastRmaIbProxy.rmaProgress = IbCastRmaIbProxyProgress;
  IbCastRmaIbProxy.queryLastError = IbCastRmaIbProxyQueryLastError;
  INFO(NCCL_NET, "NET/IB/GIN: write-only protocol enabled (RDMA READ/FETCH_ADD emulated with WRITE_WITH_IMM)");
}

static void IbCastRmaBindNative() {
  IbCastRmaIbProxy.iput = IbCastRmaIbProxyIPut;
  IbCastRmaIbProxy.iputSignal = IbCastRmaIbProxyIPutSignal;
  IbCastRmaIbProxy.iget = IbCastRmaIbProxyIGet;
  IbCastRmaIbProxy.test = IbCastRmaIbProxyTest;
  IbCastRmaIbProxy.rmaProgress = NULL;
  IbCastRmaIbProxy.queryLastError = NULL;
}

// No support for NCCL_IB_SPLIT_DATA_ON_QPS or NCCL_IB_MERGE_NICS
// RMA_IB_PROXY: host/proxy-initiated RMA backend for the IB-CAST transport.
// Under the v14 GIN/RMA split, the iput/iputSignal/iget/iflush/test data-path ops
// live in the ncclRma_t vtable (they were part of the old v13 ncclGin_t vtable).
// GIN over IB-CAST is provided by the generic ncclGinProxy layered on top of this
// backend (see gin_host_proxy.cc). rmaProgress and queryLastError are bound in write-only mode.
ncclRma_t IbCastRmaIbProxy = {"RMA_IB_PROXY",
                              IbCastRmaIbProxyInit,
                              IbCastDevices,
                              IbCastRmaIbProxyGetRmaProperties,
                              IbCastRmaIbProxyGetProperties,
                              IbCastListen,
                              IbCastRmaIbProxyConnect,
                              IbCastRmaIbProxyCreateContext,
                              IbCastRmaIbProxyRegMrSym,
                              IbCastRmaIbProxyRegMrSymDmaBuf,
                              IbCastRmaIbProxyDeregMrSym,
                              IbCastRmaIbProxyDestroyContext,
                              IbCastGinIbCloseColl,
                              IbCastCloseListen,
                              IbCastRmaIbProxyIPut,
                              IbCastRmaIbProxyIPutSignal,
                              IbCastRmaIbProxyIGet,
                              IbCastRmaIbProxyIFlush,
                              IbCastRmaIbProxyTest,
                              NULL,
                              NULL,
                              IbCastGinIbFinalize};

static int castTestPollErrorSecond(struct ibv_cq* cq, int num_entries, struct ibv_wc* wc) {
  (void)cq;
  if (num_entries < 2 || wc == NULL) return 0;
  memset(wc, 0, sizeof(*wc) * 2);
  wc[0].status = IBV_WC_SUCCESS;
  wc[0].wr_id = 0;
  wc[1].status = IBV_WC_REM_ACCESS_ERR;
  wc[1].wr_id = 0;
  return 2;
}

extern "C" ncclResult_t ncclIbCastTestRmaProxyErrorCompletion(void) {
  struct ncclIbSendComm* comm = NULL;
  struct ncclSocket* sock = NULL;
  NCCLCHECK(ncclIbMalloc((void**)&comm, sizeof(*comm)));
  if (ncclIbMalloc((void**)&sock, sizeof(*sock)) != ncclSuccess) {
    free(comm);
    return ncclSystemError;
  }
  sock->state = ncclSocketStateReady;

  struct ibv_device device = {};
  struct ibv_context context = {};
  struct ibv_pd pd = {};
  struct ibv_cq cq = {};
  memcpy(device.name, "fake0", 6);
  context.device = &device;
  context.ops.poll_cq = castTestPollErrorSecond;
  pd.context = &context;
  cq.context = &context;

  struct ncclIbNetCommDevBase* devBase = &comm->devs[0].base;
  devBase->cq = &cq;
  devBase->pd = &pd;
  devBase->gidInfo.link_layer = IBV_LINK_LAYER_INFINIBAND;

  struct ncclIbRequest* req = NULL;
  ncclResult_t ret = IbCastGetRequest(&comm->base, &req);
  if (ret != ncclSuccess || req == NULL) {
    free(sock);
    free(comm);
    return ret == ncclSuccess ? ncclInternalError : ret;
  }
  // Slot 0, so the success CQE's wr_id matches this request. events[0] stays
  // above zero across that CQE, and devBases[1] stays NULL: the pre-fix log
  // indexed devBases by the completion index and crashed on the error CQE.
  req->type = NCCL_NET_IB_REQ_GIN_IGET;
  req->events[0] = 2;
  req->sock = sock;
  req->iput.rank = 0;
  void* sendSlot = comm;
  struct IbCastRmaIbProxyCtx proxyCtx = {};
  proxyCtx.fullSendComm = &sendSlot;
  req->ginProxyCtx = &proxyCtx;

  int done = 0;
  ret = IbCastRmaIbProxyTest(NULL, req, &done);
  free(sock);
  free(comm);
  return ret;
}

static int castGinIsendCalls;
static int castGinRecvPolls;
static int castGinRecvPolledBeforeSend;
static int castGinSendPosted;
static char castGinSendReq;
static char castGinRecvReq;

static ncclResult_t castGinFakeRegMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  (void)comm; (void)data; (void)size; (void)type;
  static int mr;
  *mhandle = &mr;
  return ncclSuccess;
}

static ncclResult_t castGinFakeDeregMr(void* comm, void* mhandle) {
  (void)comm; (void)mhandle;
  return ncclSuccess;
}

static ncclResult_t castGinFakeIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle,
                                    void** request) {
  (void)sendComm; (void)data; (void)size; (void)tag; (void)mhandle; (void)phandle;
  if (castGinRecvPolls == 0) {
    // CTS not ready. Give up if nothing ever polls the receive, so the old
    // post-then-wait loop fails the test instead of spinning.
    if (++castGinIsendCalls > 4) return ncclInternalError;
    *request = NULL;
    return ncclSuccess;
  }
  castGinSendPosted = 1;
  *request = &castGinSendReq;
  return ncclSuccess;
}

static ncclResult_t castGinFakeIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
                                    void** phandles, void** request) {
  (void)recvComm; (void)n; (void)data; (void)sizes; (void)tags; (void)mhandles; (void)phandles;
  *request = &castGinRecvReq;
  return ncclSuccess;
}

static ncclResult_t castGinFakeTest(void* request, int* done, int* sizes) {
  (void)sizes;
  if (request == &castGinRecvReq) {
    if (!castGinSendPosted) castGinRecvPolledBeforeSend = 1;
    castGinRecvPolls++;
  }
  *done = 1;
  return ncclSuccess;
}

extern "C" ncclResult_t ncclIbCastTestGinAllGatherPollsRecv(int* recvPolledBeforeSend) {
  if (recvPolledBeforeSend == NULL) return ncclInvalidArgument;
  castGinIsendCalls = 0;
  castGinRecvPolls = 0;
  castGinRecvPolledBeforeSend = 0;
  castGinSendPosted = 0;

  // Save and restore the whole ops table (one struct copy): transiently swaps a
  // few entries for the no-HW allgather, then puts every field back as it was.
  auto savedNet = netIbCast;
  netIbCast.regMr = castGinFakeRegMr;
  netIbCast.deregMr = castGinFakeDeregMr;
  netIbCast.isend = castGinFakeIsend;
  netIbCast.irecv = castGinFakeIrecv;
  netIbCast.test = castGinFakeTest;

  struct CastIbGinCollComm cComm = {};
  cComm.rank = 0;
  cComm.nranks = 2;
  cComm.sendComm = &cComm;
  cComm.recvComm = &cComm;
  int src = 1;
  int recvBuf[2] = {};
  ncclResult_t ret = IbCastGinIbAllGather(&cComm, &src, recvBuf, sizeof(src));

  netIbCast = savedNet;

  *recvPolledBeforeSend = castGinRecvPolledBeforeSend;
  return ret;
}
