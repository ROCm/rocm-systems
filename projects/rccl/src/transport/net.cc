/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "comm.h"
#include "net.h"
#include "graph.h"
#include "proxy.h"
#include "collectives.h"
#include "gdrwrap.h"
#include "rocmwrap.h"
#include "shmutils.h"
#include "p2p.h"
#include "profiler.h"
#include "proxy_diag_counters.h"
#include "transport.h"
#include "shm.h"
#include "compiler.h"
#include <atomic>
#include <assert.h>
#include "graph.h"
#include "graph/topo.h"
#include "nccl_net.h"
#include "register_inline.h"
#include <stdio.h>
#include <glob.h>
#include <dirent.h>
#include <linux/limits.h>
#include <mutex>
#include <optional>

static_assert(sizeof(ncclNetHandle_t) <= CONNECT_SIZE, "NET Connect info is too large");

#define NCCL_NET_MAP_HOSTMEM 0
#define NCCL_NET_MAP_DEVMEM 1
#define NCCL_NET_MAP_SHARED_HOSTMEM 2
#define NCCL_NET_MAP_SHARED_DEVMEM 3
#define NCCL_NET_MAP_GDCMEM 4
#define NCCL_NET_MAP_MEMS 5

#define NCCL_NET_MAP_MASK_DEVMEM 0x40000000
#define NCCL_NET_MAP_MASK_SHARED 0x80000000
#define NCCL_NET_MAP_MASK_USED 0x20000000
#define NCCL_NET_MAP_MASK_OFFSET 0x1fffffff

#define NCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName) ((mapStruct)->offsets.offsetName >> 30)

#define NCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) (((mapStruct)->offsets.offsetName >> 29) == 0)

#define NCCL_NET_MAP_GET_POINTER(mapStruct, cpuOrGpu, offsetName) \
  (NCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) ? \
     NULL : \
     (mapStruct)->mems[NCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName)].cpuOrGpu##Ptr + \
       ((mapStruct)->offsets.offsetName & NCCL_NET_MAP_MASK_OFFSET))

#define NCCL_NET_MAP_DEV_MEM(mapStruct, offsetName) (((mapStruct)->offsets.offsetName & NCCL_NET_MAP_MASK_DEVMEM) != 0)

#define NCCL_NET_MAP_ADD_POINTER(mapStruct, shared, dev, memSize, offsetName) \
  do { \
    int bank = NCCL_NET_MAP_MASK_USED + (dev) * NCCL_NET_MAP_MASK_DEVMEM + (shared) * NCCL_NET_MAP_MASK_SHARED; \
    if ((shared) == 0) { \
      if (dev) { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[NCCL_NET_MAP_DEVMEM].size; \
        (mapStruct)->mems[NCCL_NET_MAP_DEVMEM].size += memSize; \
      } else { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[NCCL_NET_MAP_HOSTMEM].size; \
        (mapStruct)->mems[NCCL_NET_MAP_HOSTMEM].size += memSize; \
      } \
    } else { \
      (mapStruct)->offsets.offsetName = bank; \
    } \
  } while (0);

struct connectMapMem {
  char* gpuPtr;
  char* cpuPtr;
  ssize_t size;
  ncclIpcDesc ipcDesc;
  ncclShmIpcDesc_t attachDesc;
  ncclShmIpcDesc_t createDesc;
  int dmaBufFd;  // DMA-BUF fd for entire allocation (for cuMem VMM)
};

struct connectMap {
  int sameProcess;
  int shared;
  int cudaDev;
  int sharedPoolRank; // Recv only: local rank (in the top parent) whose pool the shared P2P buffers come from
  // First 3 bits of offsets determine the mem bank. 001 is host mem, 011 is dev mem, 101 is shared host mem and 111
  // is shared dev mem.
  struct connectMapMem mems[NCCL_NET_MAP_MEMS];
  // Offsets. 3 MSBs indicate mem bank, 111 indicates NULL.
  struct {
    uint32_t sendMem;
    uint32_t recvMem;
    uint32_t buffs[NCCL_NUM_PROTOCOLS];
  } offsets;
  uint64_t* gdrFlushFlag; // Recv only, valid when sameProcess
  uint64_t* gdrFlushSeq;
};

struct sendNetResources {
  struct connectMap map;
  void* netSendComm;
  struct ncclSendMem* sendMem;
  struct ncclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int netDev;
  enum ncclTopoGdrMode useGdr;
  int useDmaBuf;
  int maxRecvs;
  uint64_t* gdcSync;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  int sameDevice; // proxy and kernel are on the same CUDA device
  char* buffers[NCCL_NUM_PROTOCOLS];
  ssize_t buffSizes[NCCL_NUM_PROTOCOLS];
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  ncclNetDeviceType netDeviceType;
  ncclNetDeviceHandle_t* netDeviceHandle;
  size_t maxP2pBytes;
  volatile uint32_t* curr_hdp_reg; // Curr GPU in ring (for rdma transport use only)
  int isP2p;
};

struct recvNetResources {
  struct connectMap map;
  void* netListenComm;
  void* netRecvComm;
  struct ncclSendMem* sendMem;
  struct ncclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int tpRemoteProxyRank;
  int netDev;
  enum ncclTopoGdrMode useGdr;
  int useDmaBuf;
  enum ncclTopoFlushType needFlush;
  int maxRecvs;
  uint64_t* gdcSync;
  uint64_t* gdcFlush;
  uint64_t* gdrFlushFlag; // GPU waits on this flag instead of the proxy flushing
  const struct rcclIbGdrFlushOps* gdrFlushOps; // the flag's entry points, set with gdrFlushFlag
  // Per-step flag value the GPU waits for, in CPU-writable VRAM so the GPU
  // does not need an extra host memory round trip after reading the tail.
  uint64_t* gdrFlushSeq;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  int sameDevice; // proxy and kernel are on the same CUDA device
  int pxnDev; // Receive-side PXN: device holding the staging buffers (the GPU next to the NIC), -1 when unused
  int pxnRemote; // Receive-side PXN: this proxy serves the receive connection of another local rank
  int sharedPoolRank; // Local rank (in the top parent) that keys the shared P2P receive pool
  char* buffers[NCCL_NUM_PROTOCOLS];
  ssize_t buffSizes[NCCL_NUM_PROTOCOLS];
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  ncclNetDeviceType netDeviceType;
  ncclNetDeviceHandle_t* netDeviceHandle;
  size_t maxP2pBytes;
  volatile uint32_t* curr_hdp_reg; // Curr GPU in ring (for rdma transport use only)
  int isP2p;
};

struct netRegInfo {
  uintptr_t buffer;
  size_t size;
  // Number of physical mapped segments that a buffer spans
  int numSegments;
};

/* Determine if two peers can communicate with NET */
static ncclResult_t canConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* info1,
                               struct ncclPeerInfo* info2) {
  *ret = 1;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
  if (info1->hostHash == info2->hostHash) {
    // If on the same host, check intra-node net is not disabled.
    NCCLCHECK(ncclTopoCheckNet(comm->topo, info1->rank, info2->rank, ret));
  }
#endif
  return ncclSuccess;
}

NCCL_PARAM(NetSharedBuffers, "NET_SHARED_BUFFERS", -2);
NCCL_PARAM(NetSharedComms, "NET_SHARED_COMMS", 1);

#if defined(HIP_CONTIGUOUS_MEMORY)
RCCL_PARAM(NetContiguousMem, "NET_CONTIGUOUS_MEM", 0);
#endif

struct setupReq {
  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int shared;
  int netDev;
  enum ncclTopoGdrMode useGdr;
  enum ncclTopoFlushType needFlush;
  int channelId;
  int connIndex;
  uint32_t* curr_hdp_reg;
  int isP2p;
  int sameDevice; // proxy and kernel are on the same CUDA device
  int gdrFlushFlag; // Recv only: comm->ibGdrFlushFlag, which a net context shared with a parent may not hold
  int pxnDev; // Recv only: device of this process that holds the staging buffers, -1 without receive-side PXN
  int pxnTpLocalRank; // Recv only: local rank (in the top parent) of the GPU behind pxnDev
  int pxnRemote; // Recv only: the request goes to the proxy of the rank that owns the GPU next to the NIC
};

NCCL_PARAM(NetOptionalRecvCompletion, "NET_OPTIONAL_RECV_COMPLETION", 1);

// Send/recv connections get their own LL128 buffer size; collectives may use a larger one.
static int netBuffSize(struct ncclProxyState* proxyState, int isP2p, int p) {
  return p == NCCL_PROTO_LL128 && isP2p ? proxyState->p2pLl128BuffSize : proxyState->buffSizes[p];
}

static rcclIBNicInfo rcclPrimaryNicInfo = {rcclIBNicTypeUnknown, 0, 0};

RCCL_PARAM(AinicRoce, "AINIC_ROCE", -1);
static const char* sysfsIBPath = "/sys/class/infiniband";

static int readIBNicRate(const char* devName) {
  std::string basePath = std::string(sysfsIBPath) + "/" + devName + "/ports/";
  DIR* dir = opendir(basePath.c_str());
  if (dir == NULL) return 0;
  struct dirent* entry;
  int maxRate = 0;
  while ((entry = readdir(dir)) != NULL) {
    if (entry->d_name[0] == '.') continue;
    std::string portPath = basePath + entry->d_name + "/rate";
    std::ifstream portFile(portPath);
    std::string rate;
    if (!std::getline(portFile, rate)) continue;
    char* end = nullptr;
    long val = strtol(rate.c_str(), &end, 10);
    if (end != rate.c_str() && val > 0) {
      maxRate = std::max(maxRate, (int)val);
    }
  }
  closedir(dir);
  return maxRate;
}

static void rcclDetectIBNics() {
#define MAX_VENDOR_LEN 16
#define MAX_IB_DEVS 32
  /* Map of vendor/device pairs to rcclIBNicType:
   Note: Vendor ID should be exact value, device id can be a prefix or a wildcard*/
  std::map<std::pair<std::string, std::string>, rcclIBNicType> vendorNames = {{{"0x15b3", "*"}, rcclIBNicTypeMLX},
                                                                              {{"0x1dd8", "0x10"}, rcclIBNicTypeAINIC},
                                                                              {{"0x14e4", "0x1760"},
                                                                               rcclIBNicTypeBNXT2}};

  int _Nnics[rcclIBNicTypeMax]{};
  int _NicsRate[rcclIBNicTypeMax]{};
  int totalNnics = 0;

  /* NCCL_NET=ROCM-IB forces AINIC mode regardless of detected hardware.
     Keep the literal: rcclCanonicalNetName() folds ROCM-IB into IB-CAST, which
     must not force AINIC mode (see its comment in net.h). */
  const char* envNet = ncclGetEnv("NCCL_NET");
  if (envNet && strcasecmp(envNet, "ROCM-IB") == 0) {
    INFO(NCCL_NET | NCCL_INIT, "RCCL: AINIC mode forced by NCCL_NET=ROCM-IB");
    rcclPrimaryNicInfo.type = rcclIBNicTypeAINIC;
    return;
  }

  /* respect user preference for AINIC */
  if (rcclParamAinicRoce() == 1) {
    INFO(NCCL_NET | NCCL_INIT, "RCCL: AINIC detection: enforced by user settings");
  }

  struct netIf userIfs[MAX_IB_DEVS];
  const char* userIbEnv = ncclGetEnv("NCCL_IB_HCA");
  bool searchNot = userIbEnv && userIbEnv[0] == '^';
  if (searchNot) userIbEnv++;
  if (userIbEnv && (userIbEnv[0] == '=')) userIbEnv++;
  int nUserIfs = parseStringList(userIbEnv, userIfs, MAX_IB_DEVS);

  DIR* dir = opendir(sysfsIBPath);
  if (dir == NULL) {
    INFO(NCCL_NET | NCCL_INIT, "RCCL: No InfiniBand devices found (cannot open %s)", sysfsIBPath);
    rcclPrimaryNicInfo.type = rcclIBNicTypeDefault;
    return;
  }

  struct dirent* entry;
  while ((entry = readdir(dir)) != NULL) {
    bool detected = false;
    if (entry->d_name[0] == '.') continue;
    if (!matchIfList(entry->d_name, -1, userIfs, nUserIfs, false) ^ searchNot) {
      continue;
    }

    std::string basePath = std::string(sysfsIBPath) + "/" + entry->d_name + "/device/";
    std::ifstream vendorFile(basePath + "vendor");
    std::ifstream deviceFile(basePath + "device");
    std::string vendor, device;
    if (!std::getline(vendorFile, vendor) || !std::getline(deviceFile, device)) {
      continue;
    }

    for (const auto& [key, nicType] : vendorNames) {
      const auto& [vendorId, deviceId] = key;
      if (vendorId == vendor && (deviceId == "*" || device.rfind(deviceId, 0) == 0)) {
        /* respect user preference for AINIC */
        if ((nicType == rcclIBNicTypeAINIC) && (rcclParamAinicRoce() == 0)) {
          continue;
        } else if (rcclParamAinicRoce() == 1 && nicType != rcclIBNicTypeAINIC) {
          continue;
        }

        _Nnics[nicType]++;
        totalNnics++;
        detected = true;
        if (_NicsRate[nicType] == 0) {
          _NicsRate[nicType] = readIBNicRate(entry->d_name);
        }
        break;
      }
    }
    if (!detected) {
      /* Unknown vendor/device pair or generic device */
      _Nnics[rcclIBNicTypeDefault]++;
      totalNnics++;
    }
  }
  closedir(dir);

  int maxCount = 0;
  rcclIBNicType primaryNicsType = rcclIBNicTypeDefault;
  for (int i = 0; i < rcclIBNicTypeMax; i++) {
    if (_Nnics[i] > maxCount) {
      maxCount = _Nnics[i];
      primaryNicsType = static_cast<rcclIBNicType>(i);
    }
  }

  INFO(NCCL_NET | NCCL_INIT, "RCCL: Detected %d IB devices, primary type: %d (count: %d)", totalNnics, primaryNicsType,
       maxCount);
  rcclPrimaryNicInfo.type = primaryNicsType;
  rcclPrimaryNicInfo.rate = _NicsRate[primaryNicsType];
  rcclPrimaryNicInfo.count = maxCount;
}

static std::once_flag rcclDetectIBNicsOnce;

bool rcclUseAinic() {
  std::call_once(rcclDetectIBNicsOnce, rcclDetectIBNics);
  return (rcclPrimaryNicInfo.type == rcclIBNicTypeAINIC);
}

rcclIBNicInfo rcclPrimaryNic() {
  std::call_once(rcclDetectIBNicsOnce, rcclDetectIBNics);
  return rcclPrimaryNicInfo;
}

static_assert(sizeof(ncclNetHandle_t) + sizeof(int) <= CONNECT_SIZE,
              "Not large enough ncclConnect to hold ncclNetHandle_t and useGdr flag");

// Common function to initialize network attributes from a ncclComm
static void populateCommNetAttrs(struct ncclComm* comm, struct ncclConnector* conn, ncclNetAttr_t* netAttr) {
  *netAttr = NCCL_NET_ATTR_INIT;
  netAttr->sendCommAttr.minConcurrentPeers = 1;
  netAttr->sendCommAttr.minFlowsPerPeer = 1;

  netAttr->recvCommAttr.minConcurrentPeers = 1;
  netAttr->recvCommAttr.minFlowsPerPeer = 1;

  if (conn->p2pOnly) {
    size_t maxConcPeers = comm->p2pnChannels * NCCL_MAX_DEV_WORK_P2P_PER_BATCH;
    if (comm->nRanks < maxConcPeers) maxConcPeers = comm->nRanks;

    netAttr->sendCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->sendCommAttr.maxFlowsPerPeer = comm->p2pnChannelsPerPeer;
    netAttr->recvCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->recvCommAttr.maxFlowsPerPeer = comm->p2pnChannelsPerPeer;
    netAttr->op =
      BIT(ncclFuncSend) | BIT(ncclFuncRecv) | BIT(ncclFuncAlltoAll) | BIT(ncclFuncScatter) | BIT(ncclFuncGather);
  } else {
    size_t maxConcPeers = (NCCL_MAX_TREE_ARITY - 1) * 2;
    if (comm->nRanks < maxConcPeers) maxConcPeers = comm->nRanks;
    netAttr->sendCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->sendCommAttr.maxFlowsPerPeer = comm->nChannels;
    netAttr->recvCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->recvCommAttr.maxFlowsPerPeer = comm->nChannels;
  }
}

// Apply the netAttr to the netComm
void setNetAttrs(struct ncclProxyState* proxyState, ncclNetAttr_t* netAttr) {
  if (proxyState->ncclNet->setNetAttr) {
    proxyState->ncclNet->setNetAttr(proxyState->netContext, netAttr);
    proxyState->netAttr = *netAttr;
  }
}

void printNetAttrs(ncclNetAttr_t* netAttr, const char* task) {
  const int opBufLen = ncclNumFuncs * 32;
  char opBuf[opBufLen] = "";
  const int algoBufLen = NCCL_NUM_ALGORITHMS * 32;
  char algoBuf[algoBufLen] = "";
  const int protoBufLen = NCCL_NUM_PROTOCOLS * 32;
  char protoBuf[protoBufLen] = "";

  ncclBitsToString(netAttr->op, MASK(ncclNumFuncs), (const char* (*)(int))ncclFuncToString, opBuf, opBufLen, "*");
  ncclBitsToString(netAttr->algo, MASK(NCCL_NUM_ALGORITHMS), ncclAlgoToString, algoBuf, algoBufLen, "*");
  ncclBitsToString(netAttr->proto, MASK(NCCL_NUM_PROTOCOLS), ncclProtoToString, protoBuf, protoBufLen, "*");

  TRACE(NCCL_NET,
        "%s hints, send peers/flows: [%d-%d][%d-%d] recv peers/flows: [%d-%d][%d-%d] op: %s algo: %s proto: %s", task,
        netAttr->sendCommAttr.minConcurrentPeers, netAttr->sendCommAttr.maxConcurrentPeers,
        netAttr->sendCommAttr.minFlowsPerPeer, netAttr->sendCommAttr.maxFlowsPerPeer,
        netAttr->recvCommAttr.minConcurrentPeers, netAttr->recvCommAttr.maxConcurrentPeers,
        netAttr->recvCommAttr.minFlowsPerPeer, netAttr->recvCommAttr.maxFlowsPerPeer, opBuf, algoBuf, protoBuf);
}

// Set the netAttr for a transfer operation
void setXferNetAttrs(struct ncclProxyState* proxyState, struct ncclProxyArgs* args, int send) {
  ncclNetAttr_t netAttr;

  if (!proxyState->ncclNet->setNetAttr) return;

  netAttr = proxyState->netAttr;

  if (send) {
    netAttr.sendCommAttr.maxConcurrentPeers = args->nPeers;
    netAttr.sendCommAttr.minConcurrentPeers = args->minPeers;
    netAttr.sendCommAttr.maxFlowsPerPeer = args->nChannels;
    netAttr.sendCommAttr.minFlowsPerPeer = args->nChannels;
  } else {
    netAttr.recvCommAttr.maxConcurrentPeers = args->nPeers;
    netAttr.recvCommAttr.minConcurrentPeers = args->minPeers;
    netAttr.recvCommAttr.maxFlowsPerPeer = args->nChannels;
    netAttr.recvCommAttr.minFlowsPerPeer = args->nChannels;
  }

  netAttr.op = BIT(args->collAPI);
  // algo/proto are undefined for p2p
  if (args->collAPI < NCCL_NUM_FUNCTIONS) {
    netAttr.algo = BIT(args->algorithm);
    netAttr.proto = BIT(args->protocol);
  }

  if (memcmp(&proxyState->netAttr, &netAttr, sizeof(netAttr))) {
    setNetAttrs(proxyState, &netAttr);
    printNetAttrs(&netAttr, send ? "send" : "recv");
  }
}

// Forward declaration
static ncclResult_t sendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args);

// RCCL: fd -1 goes only to a per-segment plugin (proxyState->rcclMultiSegNet, see transport/rccl_mseg.h).
// False means stage.
static bool rcclNetRegMultiSeg(struct ncclProxyState* proxyState, void* netComm, void* buffer, size_t size, int flags,
                               void** handle) {
  ncclNet_t* net = proxyState->ncclNet;
  if (!proxyState->rcclMultiSegNet || net == NULL || net->regMrDmaBuf == NULL) return false;
  return net->regMrDmaBuf(netComm, buffer, size, NCCL_PTR_CUDA, (uint64_t)(uint32_t)flags, -1, handle) == ncclSuccess;
}

// Returns the flags to be used by a call to cuMemGetHandleForAddressRange.
static inline int getHandleForAddressRangeFlags(ncclTopoGdrMode useGdr) {
  int flags = 0;
#if CUDA_VERSION >= 12080 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  // Force mapping on PCIe on systems with both PCI and C2C attachments.
  if (useGdr == ncclTopoGdrModePci) flags = CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE;
#endif
  return flags;
}

// RCCL: the one multi-segment decision for both proxy register paths. Only a per-segment plugin takes the buffer
// over DMA-BUF; otherwise the handle stays NULL and the buffer stages.
static ncclResult_t rcclNetProxyRegMultiSeg(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                            void* netComm, struct netRegInfo* info, int useDmaBuf,
                                            enum ncclTopoGdrMode useGdr, void* respBuff, int* done) {
  void* handle = NULL;
  bool registered = false;
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  registered = useDmaBuf && ncclCuMemEnable() &&
               rcclNetRegMultiSeg(proxyState, netComm, (void*)info->buffer, info->size,
                                  getHandleForAddressRangeFlags(useGdr), &handle);
#endif
  if (registered) {
    struct proxyMemHandle* memHandle;
    NCCLCHECK(ncclCalloc(&memHandle, 1));
    memHandle->handle = handle;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  } else {
    handle = NULL;
    INFO(NCCL_NET | NCCL_REG,
         "Buffer %p (size %zu, numSegments %d) not registered: it needs DMA-BUF and a net plugin that registers it "
         "per segment", (void*)info->buffer, info->size, info->numSegments);
  }
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return ncclSuccess;
}

/* Determine if we will use this transport for this peer and return connect
 * information for this peer */
static ncclResult_t sendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                              struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                              struct ncclConnector* send, int channelId, int connIndex) {
  struct setupReq req = {0};

  send->conn.shared = req.shared = (graph || connIndex == 0)         ? 0 :
                                   ncclParamNetSharedBuffers() != -2 ? ncclParamNetSharedBuffers() :
                                                                       1;
  req.channelId = channelId;
  req.connIndex = connIndex;
  req.curr_hdp_reg = 0;
  req.netDev = -1;
  // Determine if this is a P2P connection or not based on the graph pointer
  if (graph == NULL) {
    req.isP2p = 1;
  } else {
    req.isP2p = 0;
  }

  int proxyRank = myInfo->rank;
  int64_t netId;
  if (connIndex == NCCL_CONN_IDX_P2P_NET)
    NCCLCHECK(ncclTopoGetIntraNetDev(comm->topo, myInfo->rank, graph, channelId, 1, &netId, &req.netDev));
  if (req.netDev < 0)
    NCCLCHECK(ncclTopoGetNetDev(comm, myInfo->rank, graph, channelId, peerInfo->rank, &netId, &req.netDev, &proxyRank));
  NCCLCHECK(ncclTopoCheckGdr(comm->topo, myInfo->rank, netId, 1, &req.useGdr));
  send->conn.flags |= req.useGdr ? NCCL_DIRECT_NIC : 0;
  if (!req.useGdr && connIndex == 0) comm->useGdr = 0;
  if (proxyRank != myInfo->rank && connIndex == 0) comm->useNetPXN = true;
  if (req.useGdr && !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx90a") &&
      !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx942") &&
      !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx950") &&
      !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx1250")) {
    CUDACHECK(hipDeviceGetAttribute((int*)&req.curr_hdp_reg, hipDeviceAttributeHdpMemFlushCntl, myInfo->cudaDev));
    send->conn.curr_hdp_reg = req.curr_hdp_reg;
  }

  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 1, proxyRank, &send->proxyConn));
  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  req.sameDevice = (comm->peerInfo[proxyRank].cudaDev == comm->cudaDev);
  NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(req), NULL, 0));

  if (proxyRank == myInfo->rank) {
    INFO(NCCL_INIT | NCCL_NET, "Channel %02d/%d : %d[%d] -> %d[%d] [send] via NET/%s/%d%s%s%s comm %p nRanks %02d",
         channelId, connIndex, myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, comm->ncclNet->name,
         req.netDev, req.useGdr ? "/GDRDMA" : "", req.useGdr == ncclTopoGdrModePci ? "(PCI)" : "",
         req.shared ? "/Shared" : "", comm, comm->nRanks);
  } else {
    INFO(NCCL_INIT | NCCL_NET, "Channel %02d/%d : %d[%d] -> %d[%d] [send] via NET/%s/%d(%d)%s%s%s comm %p nRanks %02d",
         channelId, connIndex, myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, comm->ncclNet->name,
         req.netDev, proxyRank, req.useGdr ? "/GDRDMA" : "", req.useGdr == ncclTopoGdrModePci ? "(PCI)" : "",
         req.shared ? "/Shared" : "", comm, comm->nRanks);
  }
  *((int*)connectInfo) = comm->topParentRanks[proxyRank];
  memcpy((uint8_t*)connectInfo + sizeof(ncclNetHandle_t), &req.useGdr, sizeof(int));
  return ncclSuccess;
}

// GDRCOPY support: TAIL_ENABLE When enabled locates the RX proxy tail in CUDA memory
NCCL_PARAM(GdrCopySyncEnable, "GDRCOPY_SYNC_ENABLE", 1);
// GDRCOPY support: FLUSH_ENABLE When enabled uses a PCI-E read to flush GDRDMA buffers
NCCL_PARAM(GdrCopyFlushEnable, "GDRCOPY_FLUSH_ENABLE", 0);

static const char* ncclTopoFlushTypeStr(enum ncclTopoFlushType flush) {
  switch (flush) {
  case ncclTopoFlushNone:
    return "None";
  case ncclTopoFlushAlways:
    return "Always";
  case ncclTopoFlushC2c:
    return "C2c";
  default:
    return "Unknown";
  }
}

// Receive-side PXN (see RCCL_PXN_RECV in env-variables.rst): 1 stages receives on the GPU next to the NIC
// from this process, 2 receives through the proxy of the rank that owns that GPU.
RCCL_PARAM(PxnRecv, "PXN_RECV", 0);

// A receive that is not relayed writes into the receiving GPU. With send-side PXN the topology may answer
// "GDR" for a NIC that cannot address that GPU (rcclTopoRecvGdrUsable); the guard then stages the receive
// in host memory. Unset: on when RCCL_PXN_RECV is set, off otherwise, so that nothing changes while
// RCCL_PXN_RECV is 0. 0: off. 1: on, also with RCCL_PXN_RECV=0.
RCCL_PARAM(PxnRecvGdrGuard, "PXN_RECV_GDR_GUARD", -2);
static bool rcclRecvGdrGuardOn() {
  int64_t guard = rcclParamPxnRecvGdrGuard();
  return guard < 0 ? rcclParamPxnRecv() != 0 : guard != 0;
}

// Makes `dev` the calling thread's current device until leave() or the end of the scope. No-op for dev < 0.
struct rcclScopedDevice {
  int prev = -1;
  ncclResult_t enter(int dev) {
    if (dev < 0) return ncclSuccess;
    int cur;
    CUDACHECK(cudaGetDevice(&cur));
    if (cur == dev) return ncclSuccess;
    CUDACHECK(cudaSetDevice(dev));
    prev = cur;
    return ncclSuccess;
  }
  void leave() {
    if (prev >= 0) (void)cudaSetDevice(prev);
    prev = -1;
  }
  ~rcclScopedDevice() {
    leave();
  }
};

// Finds the device of this process that is the GPU of `rank` (a rank of this node) and that rank's local
// rank in the top parent. *cudaDev stays -1 when the GPU is not visible here.
static ncclResult_t rcclRecvPxnDevice(struct ncclComm* comm, int rank, int* cudaDev, int* tpLocalRank) {
  *cudaDev = -1;
  *tpLocalRank = -1;
  const struct ncclPeerInfo* info = comm->peerInfo + rank;
  if (info->hostHash != comm->peerInfo[comm->rank].hostHash) return ncclSuccess;
  for (int i = 0; i < comm->localRanks; i++) {
    if (comm->localRankToRank[i] == rank) *tpLocalRank = comm->topParentLocalRanks[i];
  }
  if (*tpLocalRank < 0) return ncclSuccess;
  int nDevs = 0;
  CUDACHECK(cudaGetDeviceCount(&nDevs));
  for (int d = 0; d < nDevs; d++) {
    int64_t busId;
    NCCLCHECK(getBusId(d, &busId));
    if (busId != info->busId) continue;
    // Partitions of one GPU share the bus id when the device name carries the partition index (MLOPart).
    // HIP exposes a partition as a PCI function of its own (see fillInfo), so there the bus id alone
    // identifies it and the name has no index to compare.
    cudaDeviceProp prop;
    CUDACHECK(cudaGetDeviceProperties(&prop, d));
    const char* mlopartStr = strstr(prop.name, "MLOPart");
    if (mlopartStr && atoi(mlopartStr + strlen("MLOPart")) != info->mloPart) continue;
    *cudaDev = d;
    return ncclSuccess;
  }
  return ncclSuccess;
}

// Shared receive comms of a P2P connection: one per NIC, remote (proxy) rank and channel. The senders
// open one connection per receiving rank, so receive connections served for another local rank
// (receive-side PXN through this proxy) get a table of their own, keyed by that local rank.
static ncclResult_t recvSharedComms(struct ncclProxyState* proxyState, struct recvNetResources* resources,
                                    struct ncclSharedNetComms** comms) {
  struct ncclProxyProgressState* progressState = &proxyState->progressState;
  struct ncclSharedNetComms** table = progressState->netComms + resources->netDev;
  if (resources->pxnRemote) {
    if (progressState->pxnRecvComms[resources->netDev] == NULL) {
      NCCLCHECK(ncclCalloc(progressState->pxnRecvComms + resources->netDev, proxyState->tpLocalnRanks));
    }
    table = progressState->pxnRecvComms[resources->netDev] + resources->tpLocalRank;
  }
  if (*table == NULL) NCCLCHECK(ncclCalloc(table, proxyState->tpnRanks));
  *comms = *table + resources->tpRemoteProxyRank;
  return ncclSuccess;
}

/* Setup recv connector */
static ncclResult_t recvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                              struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                              struct ncclConnector* recv, int channelId, int connIndex) {
  struct setupReq req = {0};

  recv->conn.shared = req.shared = (graph || connIndex == 0)         ? 0 :
                                   ncclParamNetSharedBuffers() != -2 ? ncclParamNetSharedBuffers() :
                                                                       1;
  req.channelId = channelId;
  req.connIndex = connIndex;
  req.netDev = -1;

  // Use myInfo->rank as the receiver uses its own NIC
  int proxyRank = myInfo->rank;
  int64_t netId;
  if (connIndex == NCCL_CONN_IDX_P2P_NET)
    NCCLCHECK(ncclTopoGetIntraNetDev(comm->topo, myInfo->rank, graph, channelId, 0, &netId, &req.netDev));
  if (req.netDev < 0)
    NCCLCHECK(ncclTopoGetNetDev(comm, myInfo->rank, graph, channelId, /*peerRank=*/myInfo->rank, &netId, &req.netDev,
                                &proxyRank));
  NCCLCHECK(ncclTopoCheckGdr(comm->topo, myInfo->rank, netId, 0, &req.useGdr));

  // Receive-side PXN: stage on the GPU next to the NIC, either from this process or through the proxy
  // of the rank that owns that GPU.
  req.pxnDev = -1;
  req.pxnTpLocalRank = -1;
  req.pxnRemote = 0;
  // A P2P receive is only relayed when the ranks agreed on it during init (pxnRecvUsed): the senders
  // then leave their user buffers unregistered, as this end does (pxnUsed in the enqueue code).
  int64_t pxnRecv = (graph == NULL && !comm->pxnRecvUsed) ? 0 : rcclParamPxnRecv();
  // Relay rank and the GDR mode of the GPU the NIC would then write into.
  int relayRank = proxyRank;
  enum ncclTopoGdrMode relayGdr = req.useGdr;
  if (pxnRecv != 0 && graph == NULL && relayRank == myInfo->rank) {
    // The topology names no relay: send-side PXN is off (NCCL_PXN_DISABLE=1) or only relays sends. The
    // receive side then picks the GPU next to its NIC by itself, which leaves the send path as it is.
    NCCLCHECK(rcclTopoGetRecvPxnRank(comm, myInfo->rank, netId, &relayRank));
    if (relayRank != myInfo->rank) NCCLCHECK(ncclTopoCheckGdr(comm->topo, relayRank, netId, 0, &relayGdr));
  }
  if (pxnRecv == 1 && relayRank != myInfo->rank && relayGdr) {
    NCCLCHECK(rcclRecvPxnDevice(comm, relayRank, &req.pxnDev, &req.pxnTpLocalRank));
    if (req.pxnDev < 0) {
      INFO(NCCL_INIT | NCCL_NET,
           "Channel %02d/%d : receive-side PXN through rank %d not used, its GPU is not visible in this process",
           channelId, connIndex, relayRank);
    } else if (req.pxnDev == comm->cudaDev) {
      // The relay rank runs on the GPU of this rank: nothing to relay.
      req.pxnDev = -1;
    }
    if (req.pxnDev < 0) req.pxnTpLocalRank = -1;
  } else if (pxnRecv == 2 && relayRank != myInfo->rank && relayGdr &&
             comm->peerInfo[relayRank].hostHash == myInfo->hostHash && comm->ncclNetVer != 4) {
    // Net v4 plugins have no non-blocking connect/accept, which a remote proxy needs (see ncclPxnDisable).
    // The op pool of a proxy can only be attached during init (initTransportsRank does it for the relay
    // of every NIC); a relay that was missed then is not used.
    struct ncclProxyOps* relayOps = comm->proxyState->proxyOps;
    if (relayOps != NULL && relayOps[comm->topParentRanks[relayRank]].pool != NULL) {
      req.pxnRemote = 1;
    } else {
      INFO(NCCL_INIT | NCCL_NET,
           "Channel %02d/%d : receive-side PXN through rank %d not used, its proxy was not attached during init",
           channelId, connIndex, relayRank);
      if (comm->pxnRecvFallbacks++ == 0) {
        ATTN("RCCL_PXN_RECV=2: rank %d receives without the relay of rank %d, its proxy was not attached during "
             "init. Further receives of this communicator are reported with NCCL_DEBUG=INFO only.",
             myInfo->rank, relayRank);
      }
    }
  }
  if (req.pxnDev >= 0 || req.pxnRemote) {
    proxyRank = relayRank;
    req.useGdr = relayGdr;
  } else if (req.useGdr && rcclRecvGdrGuardOn()) {
    // Not relayed: the NIC writes into this GPU, so the GDR answer given for a relay GPU does not hold.
    int usable;
    NCCLCHECK(rcclTopoRecvGdrUsable(comm->topo, myInfo->rank, netId, &usable));
    if (!usable) {
      INFO(NCCL_INIT | NCCL_NET,
           "Channel %02d/%d : receive without GPU Direct RDMA, the NIC is in another PCI domain than this GPU",
           channelId, connIndex);
      req.useGdr = ncclTopoGdrModeDisable;
    }
  }
  recv->conn.flags |= req.useGdr ? NCCL_DIRECT_NIC : 0;
  if (!req.useGdr && connIndex == 0) comm->useGdr = 0;

  // Determine whether we need to flush the GDR buffer on recv or not
  if (req.useGdr) {
    int managed;
    // Flush is not needed when the hardware supports direct managed memory access from host
    CUDACHECK(hipDeviceGetAttribute(&managed, hipDeviceAttributeDirectManagedMemAccessFromHost, 0));
    NCCLCHECK(ncclTopoNeedFlush(comm, netId, req.netDev, myInfo->rank, (bool)managed, &req.needFlush));
    // The flush concerns the GPU the NIC writes into. The register address only means something in
    // this process.
    if (!req.pxnRemote) {
      CUDACHECK(hipDeviceGetAttribute((int*)&req.curr_hdp_reg, hipDeviceAttributeHdpMemFlushCntl,
                                      req.pxnDev >= 0 ? req.pxnDev : myInfo->cudaDev));
    }
    recv->conn.curr_hdp_reg = req.curr_hdp_reg;
  }

  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 0, req.pxnRemote ? proxyRank : myInfo->rank, &recv->proxyConn));

  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  req.sameDevice = (comm->peerInfo[proxyRank].cudaDev == comm->cudaDev);
  req.isP2p = graph == NULL ? 1 : 0;
  // The GPU-side flush flag wait needs the flag sequence in the receiving process. A relayed receive does
  // not use the flag: it would live on the staging GPU and be polled from the GPU of this rank, which
  // nothing grants access to under cuMem. The proxy flushes such a receive with an RDMA read instead.
  req.gdrFlushFlag = comm->ibGdrFlushFlag && recv->proxyConn.sameProcess && req.pxnDev < 0 && !req.pxnRemote;
  NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup, &req, sizeof(req), connectInfo,
                                  sizeof(ncclNetHandle_t)));
  memcpy((uint8_t*)connectInfo + sizeof(ncclNetHandle_t), &req.useGdr, sizeof(int));
  enum ncclTopoFlushType logFlush = req.needFlush;
  // recvProxyConnect() later clears needFlush when FORCE_PCIE maps the GDRCopy sync word on PCIe.
  if (req.useGdr && ncclGdrCopy && recv->proxyConn.sameProcess && req.sameDevice && ncclParamGdrCopySyncEnable() &&
      ncclGdcPinFlag(req.needFlush) == GDR_PIN_FLAG_FORCE_PCIE) {
    logFlush = ncclTopoFlushNone;
  }
  char pxnStr[32] = "";
  if (req.pxnDev >= 0) snprintf(pxnStr, sizeof(pxnStr), "(%d)/PXNRECV", proxyRank);
  if (req.pxnRemote) snprintf(pxnStr, sizeof(pxnStr), "(%d)/PXNRECV/proxy", proxyRank);
  INFO(NCCL_INIT | NCCL_NET,
       "Channel %02d/%d : %d[%d] -> %d[%d] [receive] via NET/%s/%d%s%s%s%s%s%s comm %p nRanks %02d", channelId,
       connIndex, peerInfo->rank, peerInfo->nvmlDev, myInfo->rank, myInfo->nvmlDev, comm->ncclNet->name, req.netDev,
       pxnStr, req.useGdr ? "/GDRDMA" : "", req.useGdr == ncclTopoGdrModePci ? "(PCI)" : "",
       req.shared ? "/Shared" : "", req.useGdr ? "/flush=" : "", req.useGdr ? ncclTopoFlushTypeStr(logFlush) : "", comm,
       comm->nRanks);
  return ncclSuccess;
}

static ncclResult_t netMapShm(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, struct connectMapMem* mem) {
  NCCLCHECK(ncclShmImportShareableBuffer(comm, proxyConn->rank, &mem->createDesc, (void**)&mem->cpuPtr,
                                         (void**)&mem->gpuPtr, &mem->attachDesc));
  return ncclSuccess;
}

static ncclResult_t netCreateShm(struct ncclProxyState* proxyState, struct connectMapMem* mem) {
  // The proxy only needs CPU access to this buffer (the sender registers its own mapping).
  NCCLCHECK(ncclShmAllocateShareableBuffer(mem->size, !proxyState->cuMemHostEnabled, &mem->createDesc,
                                           (void**)&mem->cpuPtr, nullptr));
  return ncclSuccess;
}

static ncclResult_t netDumpMap(struct connectMap* map) {
  printf("Dump map same process %d shared %d\n", map->sameProcess, map->shared);
  struct connectMapMem* mem = map->mems + NCCL_NET_MAP_HOSTMEM;
  printf("Mem 0: Host mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems + NCCL_NET_MAP_DEVMEM;
  printf("Mem 1: Vid  mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems + NCCL_NET_MAP_SHARED_HOSTMEM;
  printf("Mem 2: Shared Host mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems + NCCL_NET_MAP_SHARED_DEVMEM;
  printf("Mem 3: Shared Vid mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  printf("SendMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n", map->offsets.sendMem & NCCL_NET_MAP_MASK_USED ? 1 : 0,
         NCCL_NET_MAP_OFFSET_BANK(map, sendMem), map->offsets.sendMem & NCCL_NET_MAP_MASK_OFFSET,
         NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem), NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem));
  printf("RecvMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n", map->offsets.recvMem & NCCL_NET_MAP_MASK_USED ? 1 : 0,
         NCCL_NET_MAP_OFFSET_BANK(map, recvMem), map->offsets.recvMem & NCCL_NET_MAP_MASK_OFFSET,
         NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem), NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem));
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    printf("Proto %d -> Used %d Bank %d Offset %x, cpu %p, gpu %p\n", p,
           map->offsets.buffs[p] & NCCL_NET_MAP_MASK_USED ? 1 : 0, NCCL_NET_MAP_OFFSET_BANK(map, buffs[p]),
           map->offsets.buffs[p] & NCCL_NET_MAP_MASK_OFFSET, NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]),
           NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]));
  }
  printf("End of dump\n");
  return ncclSuccess;
}

struct netSendConnectArgs {
  ncclNetHandle_t handle;
  ncclNetAttr_t netAttr;
};

struct netRecvConnectArgs {
  int proxyRank;
  ncclNetAttr_t netAttr;
};

static ncclResult_t sendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                struct ncclConnector* send) {
  struct connectMap* map = (connectMap*)send->transportResources;
  void* opId;
  int recvUseGdr;

  memcpy(&recvUseGdr, (uint8_t*)connectInfo + sizeof(ncclNetHandle_t), sizeof(int));
  if (!recvUseGdr) send->conn.flags &= ~NCCL_DIRECT_NIC;

  // map isn't allocated thus this op hasn't been submitted yet
  if (!map) {
    // Setup device pointers
    NCCLCHECK(ncclCalloc(&map, 1));
    send->transportResources = map;
    opId = send;
    INFO(NCCL_PROXY, "sendConnect ncclProxyCallAsync opId=%p", opId);
    netSendConnectArgs args = {{}, {}};
    memcpy(&args.handle, connectInfo, sizeof(ncclNetHandle_t));

    populateCommNetAttrs(comm, send, &args.netAttr);

    NCCLCHECK(ncclProxyCallAsync(comm, &send->proxyConn, ncclProxyMsgConnect, &args, sizeof(netSendConnectArgs),
                                 sizeof(struct connectMap), opId));
  } else {
    opId = send;
  }

  ncclResult_t ret;
  ret = ncclPollProxyResponse(comm, &send->proxyConn, map, opId);
  if (ret != ncclSuccess) {
    if (ret != ncclInProgress) {
      free(map);
      send->transportResources = NULL;
    }
    return ret;
  }
  INFO(NCCL_PROXY, "sendConnect ncclPollProxyResponse opId=%p", opId);

  if (map->sameProcess && !ncclCuMemEnable()) {
    if (map->cudaDev != comm->cudaDev) {
      // Enable P2P access for Legacy IPC
      cudaError_t err = cudaDeviceEnablePeerAccess(map->cudaDev, 0);
      if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
      } else if (err != cudaSuccess) {
        WARN("failed to peer with device %d: %d %s", map->cudaDev, err, cudaGetErrorString(err));
        return ncclInternalError;
      }
    }
  } else if (!(map->sameProcess && map->cudaDev == comm->cudaDev)) {
    if (!map->sameProcess) NCCLCHECK(netMapShm(comm, &send->proxyConn, map->mems + NCCL_NET_MAP_HOSTMEM));
    if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
      map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr = NULL;
      // NET transport import: No ownerVA available, mark as Persist (do not release)
      NCCLCHECK(ncclP2pImportShareableBuffer(comm, send->proxyConn.rank, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                             &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                             (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, nullptr, ncclMemPersist));
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = NULL;
    }
    if (map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size) {
      void** sharedDevMemPtr = comm->proxyState->sharedDevMems + send->proxyConn.tpLocalRank;
      if (*sharedDevMemPtr == NULL) {
        map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = NULL;
        // NET transport shared import: No ownerVA, mark as Persist (do not release)
        NCCLCHECK(ncclP2pImportShareableBuffer(comm, send->proxyConn.rank, map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size,
                                               &map->mems[NCCL_NET_MAP_SHARED_DEVMEM].ipcDesc, sharedDevMemPtr, nullptr,
                                               ncclMemPersist));
      }
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = (char*)(*sharedDevMemPtr);
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].cpuPtr = NULL;
    }
  }
  // NCCLCHECK(netDumpMap(map));

  struct ncclSendMem* sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  void* gdcMem = map->mems[NCCL_NET_MAP_GDCMEM].gpuPtr;
  send->conn.head = gdcMem ? (uint64_t*)gdcMem : &sendMem->head;

  struct ncclRecvMem* recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  send->conn.tail = &recvMem->tail;
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  send->conn.connFifo = recvMem->connFifo;
  struct ncclRecvMem* recvMemCpu = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int i = 0; i < NCCL_STEPS; i++) {
    recvMemCpu->connFifo[i].offset = -1;
    recvMemCpu->connFifo[i].mode = map->shared ? NCCL_MODE_OFFSET : NCCL_MODE_NORMAL;
  }

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) send->conn.buffs[p] = NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (send->proxyConn.sameProcess) {
    if (send->proxyConn.connection->netDeviceHandle) {
      send->conn.netDeviceHandle = *send->proxyConn.connection->netDeviceHandle;

      for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) send->conn.mhandles[p] = send->proxyConn.connection->mhandles[p];
    }

    if (send->proxyConn.connection->needsProxyProgress) {
      send->proxyConn.proxyProgress = sendProxyProgress;
    } else {
      send->proxyConn.proxyProgress = NULL;
    }
  } else {
    send->proxyConn.proxyProgress = sendProxyProgress;
  }

  return ncclSuccess;
}

// Forward declare
static ncclResult_t recvProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args);

/* Connect to this peer */
static ncclResult_t recvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                struct ncclConnector* recv) {
  struct connectMap* map = (connectMap*)recv->transportResources;
  void* opId;
  int sendUseGdr;

  memcpy(&sendUseGdr, (uint8_t*)connectInfo + sizeof(ncclNetHandle_t), sizeof(int));
  if (!sendUseGdr) recv->conn.flags &= ~NCCL_DIRECT_NIC;

  if (!map) {
    NCCLCHECK(ncclCalloc(&map, 1));
    recv->transportResources = map;
    // Use recv connector as unique identifier
    opId = recv;
    INFO(NCCL_PROXY, "recvConnect ncclProxyCallAsync opId=%p &recv->proxyConn=%p connectInfo=%p", opId,
         &recv->proxyConn, connectInfo);
    netRecvConnectArgs args = {0};
    args.proxyRank = *((int*)connectInfo);

    populateCommNetAttrs(comm, recv, &args.netAttr);

    NCCLCHECK(ncclProxyCallAsync(comm, &recv->proxyConn, ncclProxyMsgConnect, &args, sizeof(netRecvConnectArgs),
                                 sizeof(struct connectMap), opId));
  } else {
    opId = recv;
  }

  ncclResult_t ret;
  NCCLCHECK(ret = ncclPollProxyResponse(comm, &recv->proxyConn, map, opId));
  if (ret != ncclSuccess) {
    if (ret != ncclInProgress) {
      free(map);
      recv->transportResources = NULL;
    }
    return ret;
  }
  INFO(NCCL_PROXY, "recvConnect ncclPollProxyResponse opId=%p", opId);
  // NCCLCHECK(netDumpMap(map));

  if (map->sameProcess && !ncclCuMemEnable()) {
    if (map->cudaDev != comm->cudaDev) {
      // Receive-side PXN: the staging buffers live on the GPU next to the NIC, the kernel reads them directly.
      cudaError_t err = cudaDeviceEnablePeerAccess(map->cudaDev, 0);
      if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
      } else if (err != cudaSuccess) {
        WARN("failed to peer with device %d: %d %s", map->cudaDev, err, cudaGetErrorString(err));
        return ncclInternalError;
      }
    }
  } else if (!(map->sameProcess && map->cudaDev == comm->cudaDev)) {
    // Receive-side PXN through the proxy of another process: map its control block and staging buffers.
    if (!map->sameProcess) NCCLCHECK(netMapShm(comm, &recv->proxyConn, map->mems + NCCL_NET_MAP_HOSTMEM));
    if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
      map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr = NULL;
      NCCLCHECK(ncclP2pImportShareableBuffer(comm, recv->proxyConn.rank, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                             &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                             (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, nullptr, ncclMemPersist));
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = NULL;
    }
    if (map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size) {
      // One shared receive pool per staging GPU, imported once and kept until the proxy state goes away.
      // Through the proxy of another rank (RCCL_PXN_RECV=2), in this process or not, that is the pool of
      // that proxy: key by the proxy. The own proxy (RCCL_PXN_RECV=1 with cuMem) holds one pool per staging
      // GPU, and a rank that receives through several NICs has several of them: key by the pool.
      int poolRank = recv->proxyConn.rank == comm->rank ? map->sharedPoolRank : recv->proxyConn.tpLocalRank;
      void** sharedDevMemPtr = comm->proxyState->sharedRecvDevMems + poolRank;
      if (*sharedDevMemPtr == NULL) {
        map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = NULL;
        NCCLCHECK(ncclP2pImportShareableBuffer(comm, recv->proxyConn.rank, map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size,
                                               &map->mems[NCCL_NET_MAP_SHARED_DEVMEM].ipcDesc, sharedDevMemPtr, nullptr,
                                               ncclMemPersist));
      }
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = (char*)(*sharedDevMemPtr);
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].cpuPtr = NULL;
    }
  }

  struct ncclSendMem* sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  recv->conn.head = &sendMem->head;

  struct ncclRecvMem* recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  void* gdcMem = map->mems[NCCL_NET_MAP_GDCMEM].gpuPtr;
  recv->conn.tail = gdcMem ? (uint64_t*)gdcMem : &recvMem->tail;
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  recv->conn.connFifo = recvMem->connFifo;
  recv->conn.gdrFlushFlag = map->gdrFlushFlag;
  recv->conn.gdrFlushSeq = map->gdrFlushSeq;
  // Only fuse P2P buffers, continue to allocate dedicated buffers for ring/tree
  struct ncclRecvMem* recvMemCpu = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int i = 0; i < NCCL_STEPS; i++) {
    recvMemCpu->connFifo[i].mode = map->shared ? NCCL_MODE_OFFSET : NCCL_MODE_NORMAL;
  }

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) recv->conn.buffs[p] = NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (recv->proxyConn.sameProcess) {
    if (recv->proxyConn.connection->netDeviceHandle) {
      recv->conn.netDeviceHandle = *recv->proxyConn.connection->netDeviceHandle;

      for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) recv->conn.mhandles[p] = recv->proxyConn.connection->mhandles[p];
    }

    if (recv->proxyConn.connection->needsProxyProgress) {
      recv->proxyConn.proxyProgress = recvProxyProgress;
    } else {
      recv->proxyConn.proxyProgress = NULL;
    }
  } else {
    recv->proxyConn.proxyProgress = recvProxyProgress;
  }

  return ncclSuccess;
}

static ncclResult_t sendFree(struct ncclComm* comm, struct ncclConnector* send) {
  struct connectMap* map = (struct connectMap*)(send->transportResources);
  // RCCL: check if the communicator was provided
  struct ncclMemManager* mgr = comm ? comm->memManager : nullptr;
  if (map) {
    int cudaDev;
    CUDACHECK(cudaGetDevice(&cudaDev));
    if (map->cudaDev != cudaDev && map->mems[NCCL_NET_MAP_DEVMEM].size) {
      if (ncclCuMemEnable()) {
        // cuMem API support
        NCCLCHECK(ncclP2pFreeShareableBuffer(&map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
        NCCLCHECK(ncclCuMemFree(map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, mgr));
      } else {
        // Legacy CUDA IPC support
        CUDACHECK(cudaIpcCloseMemHandle(map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
      }
    }
    if (!map->sameProcess) {
      NCCLCHECK(ncclShmIpcClose(&map->mems[NCCL_NET_MAP_HOSTMEM].attachDesc));
    }
    free(map);
  }

  return ncclSuccess;
}

static ncclResult_t recvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  struct connectMap* map = (struct connectMap*)(recv->transportResources);
  struct ncclMemManager* mgr = comm ? comm->memManager : nullptr;
  if (map) {
    // Receive-side PXN: drop what recvConnect imported, which is the staging bank of a proxy in another
    // process, or with cuMem the bank the own proxy placed on another GPU. The shared pool is released
    // with the proxy state.
    bool imported = !map->sameProcess;
    if (!imported && rcclParamPxnRecv() != 0 && ncclCuMemEnable()) {
      int cudaDev;
      CUDACHECK(cudaGetDevice(&cudaDev));
      imported = map->cudaDev != cudaDev;
    }
    if (imported && map->mems[NCCL_NET_MAP_DEVMEM].size && map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr) {
      if (ncclCuMemEnable()) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
        NCCLCHECK(ncclCuMemFree(map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, mgr));
      } else {
        CUDACHECK(cudaIpcCloseMemHandle(map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
      }
    }
    if (!map->sameProcess) NCCLCHECK(ncclShmIpcClose(&map->mems[NCCL_NET_MAP_HOSTMEM].attachDesc));
    free(map);
  }
  return ncclSuccess;
}

#define NCCL_SHARED_STEPS 16

#if defined(NCCL_OS_LINUX)
// Host-memory shared P2P pools are registered on every NIC that serves a non-GDR P2P connection.
// With 4 KiB pages a 256 MiB pool takes 65,536 NIC page-table entries; AINIC caps them per LIF
// (rdma_npts_per_lif = 1,048,576), so one communicator's pools nearly fill a NIC and the next
// ibv_reg_mr fails with EINVAL. Backing the pool with transparent huge pages lets the MR use
// 2 MiB pages (128 entries per 256 MiB).
RCCL_PARAM(NetSharedHostHugePages, "NET_SHARED_HOST_HUGEPAGES", 1);
static constexpr size_t rcclHugePageSize = 2UL << 20;

static size_t rcclAnonHugeKb(const void* addr) {
  FILE* f = fopen("/proc/self/smaps", "r");
  if (f == NULL) return 0;
  char line[512];
  bool inVma = false;
  size_t kb = 0;
  while (fgets(line, sizeof(line), f)) {
    unsigned long start, end;
    if (sscanf(line, "%lx-%lx ", &start, &end) == 2) {
      if (inVma) break;
      inVma = (uintptr_t)addr >= start && (uintptr_t)addr < end;
    } else if (inVma && sscanf(line, "AnonHugePages: %zu kB", &kb) == 1) {
      break;
    }
  }
  fclose(f);
  return kb;
}

// Backs state->hostBuff with a 2 MiB-aligned anonymous mapping that is registered with the GPU runtime. Returns false
// when the huge-page path is disabled or fails; in that case nothing stays mapped or registered.
static bool sharedHostBuffAllocHuge(struct ncclProxySharedP2p* state) {
  if (!rcclParamNetSharedHostHugePages() || (size_t)state->size < rcclHugePageSize) return false;
  size_t mapSize = ROUNDUP((size_t)state->size, rcclHugePageSize);
  char* raw =
    (char*)mmap(NULL, mapSize + rcclHugePageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    ATTN("NET/Shared host pool: mmap of %zu bytes failed (%s), using hipHostMalloc", mapSize, strerror(errno));
    return false;
  }
  char* ptr = (char*)ROUNDUP((uintptr_t)raw, rcclHugePageSize);
  size_t head = ptr - raw;
  if (head) munmap(raw, head);
  if (rcclHugePageSize - head) munmap(ptr + mapSize, rcclHugePageSize - head);
  if (madvise(ptr, mapSize, MADV_HUGEPAGE) != 0) {
    INFO(NCCL_ALLOC | NCCL_NET, "NET/Shared host pool: madvise(MADV_HUGEPAGE) failed: %s", strerror(errno));
  }
  memset(ptr, 0, mapSize);

  // No CUDACHECK between the mapping and the end of this block: an early return would leak the mapping.
  void* devPtr = NULL;
  bool registered = false;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  cudaError_t err = cudaThreadExchangeStreamCaptureMode(&mode);
  if (err == cudaSuccess) {
#if defined(HIP_HOST_UNCACHED_MEMORY)
    err = cudaHostRegister(ptr, mapSize,
                           cudaHostRegisterPortable | cudaHostRegisterMapped | hipExtHostRegisterUncached);
#else
    err = cudaHostRegister(ptr, mapSize, cudaHostRegisterPortable | cudaHostRegisterMapped);
#endif
    registered = (err == cudaSuccess);
    if (registered) err = cudaHostGetDevicePointer(&devPtr, ptr, 0);
    // Restore the capture mode whether or not the registration succeeded.
    cudaError_t restoreErr = cudaThreadExchangeStreamCaptureMode(&mode);
    if (err == cudaSuccess) err = restoreErr;
  }
  if (err != cudaSuccess) {
    ATTN("NET/Shared host pool: huge-page registration failed (%s), using hipHostMalloc", cudaGetErrorString(err));
    if (registered) (void)cudaHostUnregister(ptr);
    (void)cudaGetLastError();
    munmap(ptr, mapSize);
    return false;
  }
  state->hostBuff = ptr;
  state->hostBuffDev = (char*)devPtr;
  state->hostBuffMapSize = mapSize;
  INFO(NCCL_INIT | NCCL_NET, "NET/Shared host pool %p (dev %p) size %zu: %zu kB on huge pages", ptr, devPtr, mapSize,
       rcclAnonHugeKb(ptr));
  return true;
}

static ncclResult_t sharedHostBuffFreeHuge(struct ncclProxySharedP2p* state) {
  // Same rule as ncclCudaHostFree: at process exit the GPU runtime may already be destroyed, so leave the mapping to
  // the OS instead of calling into it.
  if (rcclShutdownFlag().load(std::memory_order_acquire)) {
    INFO(NCCL_ALLOC, "NET/Shared host pool: skipping free (process shutdown) pointer %p", state->hostBuff);
    return ncclSuccess;
  }
  CUDACHECK(cudaHostUnregister(state->hostBuff));
  munmap(state->hostBuff, state->hostBuffMapSize);
  return ncclSuccess;
}
#else
// Huge-page backing is Linux only; other platforms use hipHostMalloc.
static bool sharedHostBuffAllocHuge(struct ncclProxySharedP2p*) { return false; }
static ncclResult_t sharedHostBuffFreeHuge(struct ncclProxySharedP2p*) { return ncclSuccess; }
#endif  // NCCL_OS_LINUX

static ncclResult_t sharedHostBuffAlloc(struct ncclProxySharedP2p* state) {
  state->hostBuffMapSize = 0;
  if (sharedHostBuffAllocHuge(state)) return ncclSuccess;
  NCCLCHECK(ncclCudaHostCalloc(&state->hostBuff, state->size));
  state->hostBuffDev = state->hostBuff;
  return ncclSuccess;
}

static ncclResult_t sharedHostBuffFree(struct ncclProxySharedP2p* state) {
  if (state->hostBuffMapSize) {
    NCCLCHECK(sharedHostBuffFreeHuge(state));
  } else {
    NCCLCHECK(ncclCudaHostFree(state->hostBuff));
  }
  state->hostBuff = NULL;
  state->hostBuffDev = NULL;
  state->hostBuffMapSize = 0;
  return ncclSuccess;
}

static ncclResult_t sharedNetBuffersInit(struct ncclProxyState* proxyState, int cuda, int tpLocalRank, int type,
                                         int sameProcess, int nChannels, char** gpuPtr, char** cpuPtr, ssize_t* size,
                                         ncclIpcDesc* ipcDesc) {
  if (cuda == 0 && sameProcess == 0) {
    WARN("PXN should not use host buffers for data");
    return ncclInternalError;
  }
  if ((unsigned)tpLocalRank >= (unsigned)proxyState->tpLocalnRanks) {
    WARN("sharedNetBuffersInit: tpLocalRank %d out of range [0,%d)", tpLocalRank, proxyState->tpLocalnRanks);
    return ncclInvalidArgument;
  }
  struct ncclProxyProgressState* progressState = &proxyState->progressState;
  if (progressState->localPeers == NULL) {
    NCCLCHECK(ncclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
  }
  struct ncclProxyPeer** localPeers = progressState->localPeers;
  if (localPeers[tpLocalRank] == NULL) {
    NCCLCHECK(ncclCalloc(localPeers + tpLocalRank, 1));
  }
  struct ncclProxyPeer* peer = localPeers[tpLocalRank];
  struct ncclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  state->refcount++;
  if (state->size == 0) {
    state->size = (ssize_t)nChannels * NCCL_SHARED_STEPS * proxyState->p2pChunkSize;
  }

  if (size) *size = state->size;

  if (cuda && state->cudaBuff == NULL) {
    if (sameProcess == 0 || ncclCuMemEnable()) {
      NCCLCHECK(ncclP2pAllocateShareableBuffer(state->size, 0, &state->ipcDesc, (void**)&state->cudaBuff,
                                               /*peerRank=*/-1, proxyState->memManager));
    } else {
#if defined(HIP_UNCACHED_MEMORY)
#if defined(HIP_CONTIGUOUS_MEMORY)
      NCCLCHECK(ncclCudaCalloc(&state->cudaBuff, state->size, proxyState->memManager, ncclMemPersist,
                               cuda ?
                                 (rcclParamNetContiguousMem() ? hipDeviceMallocContiguous : hipDeviceMallocUncached) :
                                 hipDeviceMallocDefault));
#else
      NCCLCHECK(ncclCudaCalloc(&state->cudaBuff, state->size, proxyState->memManager, ncclMemPersist,
                               cuda ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#endif
#else
      NCCLCHECK(ncclCudaCalloc(&state->cudaBuff, state->size, proxyState->memManager, ncclMemPersist,
                               cuda ? hipDeviceMallocFinegrained : hipDeviceMallocDefault));
#endif
    }
  }
  if (!cuda && state->hostBuff == NULL) {
    NCCLCHECK(sharedHostBuffAlloc(state));
  }
  if (cpuPtr) *cpuPtr = cuda ? state->cudaBuff : state->hostBuff;
  if (gpuPtr) *gpuPtr = (cpuPtr && sameProcess) ? (cuda ? state->cudaBuff : state->hostBuffDev) : NULL;
  if (ipcDesc) memcpy(ipcDesc, &state->ipcDesc, sizeof(state->ipcDesc));
  return ncclSuccess;
}

static ncclResult_t sharedBuffersGet(struct ncclProxyState* proxyState, int channel, int slot, ssize_t* offset,
                                     size_t* size) {
  // Use different pools for different channels and also separate send/recv.
  int globalSlot = (channel * NCCL_SHARED_STEPS) + slot;
  *offset = (ssize_t)proxyState->p2pChunkSize * globalSlot;
  if (size) *size = proxyState->p2pChunkSize;
  return ncclSuccess;
}

static ncclResult_t sharedNetBuffersDestroy(struct ncclProxyState* proxyState, int tpLocalRank, int type,
                                            struct ncclProxyConnection* connection) {
  if ((unsigned)tpLocalRank >= (unsigned)proxyState->tpLocalnRanks) {
    WARN("sharedNetBuffersDestroy: tpLocalRank %d out of range [0,%d)", tpLocalRank, proxyState->tpLocalnRanks);
    return ncclInvalidArgument;
  }
  if (proxyState->progressState.localPeers == NULL) NCCLCHECK(ncclInternalError);
  struct ncclProxyPeer* peer = proxyState->progressState.localPeers[tpLocalRank];
  if (peer == NULL) NCCLCHECK(ncclInternalError);
  struct ncclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  if (state->size == 0) NCCLCHECK(ncclInternalError);
  if (ncclAtomicRefCountDecrement(&state->refcount) == 0) {
    if (state->cudaBuff) {
      if (!connection->sameProcess || ncclCuMemEnable()) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&state->ipcDesc));
      }
      NCCLCHECK(ncclCudaFree(state->cudaBuff, proxyState->memManager));
    }
    if (state->hostBuff) NCCLCHECK(sharedHostBuffFree(state));
  }

  if (peer->send.refcount || peer->recv.refcount) return ncclSuccess;

  free(peer);
  proxyState->progressState.localPeers[tpLocalRank] = NULL;
  for (int r = 0; r < proxyState->tpLocalnRanks; r++) {
    if (proxyState->progressState.localPeers[r]) return ncclSuccess;
  }
  // All peers are freed, free array
  free(proxyState->progressState.localPeers);
  proxyState->progressState.localPeers = NULL;
  return ncclSuccess;
}

static ncclResult_t proxySharedInit(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                    int nChannels) {
  static int is_wsl2 = -1;
  if (is_wsl2 == -1) is_wsl2 = (access("/dev/dxg", F_OK) == -1) ? 0 : 1;
  NCCLCHECK(sharedNetBuffersInit(proxyState, is_wsl2 == 0 ? 1 : 0, connection->tpLocalRank, 0, connection->sameProcess,
                                 nChannels, NULL, NULL, NULL, NULL));
  return ncclSuccess;
}

static ncclResult_t sendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                   void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*)reqBuff;
  if (reqSize != sizeof(struct setupReq)) return ncclInternalError;
  if ((unsigned)req->tpLocalRank >= (unsigned)proxyState->tpLocalnRanks) {
    WARN("sendProxySetup: tpLocalRank %d out of range [0,%d)", req->tpLocalRank, proxyState->tpLocalnRanks);
    return ncclInvalidArgument;
  }

  struct sendNetResources* resources;
  NCCLCHECK(ncclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  resources->curr_hdp_reg = req->curr_hdp_reg;
  resources->isP2p = req->isP2p;
  resources->sameDevice = req->sameDevice;
  ncclNetProperties_t props;
  NCCLCHECK(proxyState->ncclNet->getProperties(req->netDev, &props));
  /* GDR mode selection: RCCL_FORCE_ENABLE_DMABUF=1 forces DMAbuf, otherwise prefer peermem.
   * cuMem/VMM buffers cannot be registered with ibv_reg_mr (causes "Bad address"
   * and corrupts VMM state), so dmabuf must always be used when cuMem is enabled. */
  bool peermemAvailable = (props.ptrSupport & NCCL_PTR_CUDA);
  bool dmabufAvailable = (props.ptrSupport & NCCL_PTR_DMABUF) && proxyState->dmaBufSupport;
  bool forceDmaBuf = rcclParamForceEnableDMABUF();
  if (forceDmaBuf || ncclCuMemEnable()) {
    resources->useDmaBuf = resources->useGdr && dmabufAvailable;
  } else {
    resources->useDmaBuf = resources->useGdr && !peermemAvailable && dmabufAvailable;
  }
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;

  /* point-to-point size limits*/
  resources->maxP2pBytes = props.maxP2pBytes;
  if ((resources->maxP2pBytes == 0) || (resources->maxP2pBytes > NCCL_MAX_NET_SIZE_BYTES)) {
    WARN("sendProxySetup: net plugin returned invalid value for maxP2pBytes %zu \
      [allowed range: %zu - %zu] \n",
         resources->maxP2pBytes, (size_t)0, (size_t)NCCL_MAX_NET_SIZE_BYTES);
    return ncclInternalError;
  }

  // We don't return any data
  if (respSize != 0) return ncclInternalError;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t recvProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                   void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*)reqBuff;
  if (reqSize != sizeof(struct setupReq)) return ncclInternalError;
  if ((unsigned)req->tpLocalRank >= (unsigned)proxyState->tpLocalnRanks) {
    WARN("recvProxySetup: tpLocalRank %d out of range [0,%d)", req->tpLocalRank, proxyState->tpLocalnRanks);
    return ncclInvalidArgument;
  }

  struct recvNetResources* resources;
  NCCLCHECK(ncclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->needFlush = req->needFlush;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  resources->curr_hdp_reg = req->curr_hdp_reg;
  resources->sameDevice = req->sameDevice;
  resources->isP2p = req->isP2p;
  resources->pxnDev = req->pxnDev;
  resources->pxnRemote = req->pxnRemote;
  resources->sharedPoolRank = resources->tpLocalRank;
  if (req->pxnDev >= 0) {
    if ((unsigned)req->pxnTpLocalRank >= (unsigned)proxyState->tpLocalnRanks) {
      WARN("recvProxySetup: receive-side PXN local rank %d out of range [0,%d)", req->pxnTpLocalRank,
           proxyState->tpLocalnRanks);
      return ncclInvalidArgument;
    }
    // One shared receive pool per staging GPU: key it by the local rank that owns that GPU. In this
    // process only the entry of the own local rank is used otherwise.
    resources->sharedPoolRank = req->pxnTpLocalRank;
  }
  if (req->pxnRemote && req->useGdr) {
    // The NIC writes into the GPU of this proxy, whose flush register the client could not resolve.
    CUDACHECK(hipDeviceGetAttribute((int*)&resources->curr_hdp_reg, hipDeviceAttributeHdpMemFlushCntl,
                                    proxyState->cudaDev));
  }
  ncclNetProperties_t props;
  NCCLCHECK(proxyState->ncclNet->getProperties(req->netDev, &props));
  /* GDR mode selection: RCCL_FORCE_ENABLE_DMABUF=1 forces DMAbuf, otherwise prefer peermem.
   * cuMem/VMM buffers cannot be registered with ibv_reg_mr (causes "Bad address"
   * and corrupts VMM state), so dmabuf must always be used when cuMem is enabled. */
  bool peermemAvailable = (props.ptrSupport & NCCL_PTR_CUDA);
  bool dmabufAvailable = (props.ptrSupport & NCCL_PTR_DMABUF) && proxyState->dmaBufSupport;
  bool forceDmaBuf = rcclParamForceEnableDMABUF();
  if (forceDmaBuf || ncclCuMemEnable()) {
    resources->useDmaBuf = resources->useGdr && dmabufAvailable;
  } else {
    resources->useDmaBuf = resources->useGdr && !peermemAvailable && dmabufAvailable;
  }
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;
  /* point-to-point size limits*/
  resources->maxP2pBytes = props.maxP2pBytes;
  if ((resources->maxP2pBytes == 0) || (resources->maxP2pBytes > NCCL_MAX_NET_SIZE_BYTES)) {
    WARN("recvProxySetup: net plugin returned invalid value for maxP2pBytes %zu \
      [allowed range: %zu - %zu] \n",
         resources->maxP2pBytes, (size_t)0, (size_t)NCCL_MAX_NET_SIZE_BYTES);
    return ncclInternalError;
  }

  if (respSize != sizeof(ncclNetHandle_t)) return ncclInternalError;
  NCCLCHECK(proxyState->ncclNet->listen(proxyState->netContext, req->netDev, respBuff, &resources->netListenComm));
  const struct rcclIbGdrFlushOps* gdrFlush = rcclIbGdrFlushOpsFor(proxyState->ncclNet);
  if (gdrFlush) gdrFlush->setListenFlag(resources->netListenComm, req->gdrFlushFlag);
  *done = 1;

  return ncclSuccess;
}

// This function embeds plugin-specific rules given the current versions
static ncclResult_t ncclNetGetDeviceHandle(ncclNetDeviceType type, int version, bool isRecv,
                                           ncclNetDeviceHandle_t** handle) {
  bool needsDeviceHandle = false;

  if (type == NCCL_NET_DEVICE_UNPACK) {
    if (version == NCCL_NET_DEVICE_UNPACK_VERSION && isRecv) {
      needsDeviceHandle = true;
    }
  }

  // Don't re-alloc netDeviceHandles
  if (needsDeviceHandle && (*handle == NULL)) {
    NCCLCHECK(ncclCalloc(handle, 1));
    (*handle)->netDeviceType = type;
    (*handle)->netDeviceVersion = version;
  } else if (!needsDeviceHandle) {
    *handle = NULL;
  }

  return ncclSuccess;
}

static ncclResult_t sendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  ncclNet_ctxt_t ncclNetCtxt = {};
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  bool rcclAinicRoce = rcclUseAinic();
  if (reqSize != sizeof(netSendConnectArgs)) return ncclInternalError;
  ncclResult_t ret = ncclSuccess;
  netSendConnectArgs* req = (netSendConnectArgs*)reqBuff;

  setNetAttrs(proxyState, &req->netAttr);

  NCCLCHECK(ncclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, false /*isRecv*/,
                                   &resources->netDeviceHandle));

  // Only call rcclNetP2pPolicy for ncclNetIb
  if (proxyState->ncclNet == &ncclNetIb) {
    NCCLCHECK(rcclNetP2pPolicy(req->handle, resources->isP2p));
  }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (proxyState->ncclNet == &netIbCast) {
    NCCLCHECK(rcclCastNetP2pPolicy(req->handle, resources->isP2p));
  }
  if (proxyState->ncclNet == &ncclNetIbMseg) {
    NCCLCHECK(IbMsegNetP2pPolicy(req->handle, resources->isP2p)); // RCCL: net_ib_multiseg keeps net_ib's P2P policy
  }
#endif

  if (resources->shared) {
    // Shared buffers
    struct ncclProxyProgressState* progressState = &proxyState->progressState;
    if (progressState->localPeers == NULL) {
      NCCLCHECK(ncclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
    }
    struct ncclProxyPeer** localPeers = progressState->localPeers;
    if (localPeers[resources->tpLocalRank] == NULL) {
      NCCLCHECK(ncclCalloc(localPeers + resources->tpLocalRank, 1));
    }
    connection->proxyAppendPtr = localPeers[resources->tpLocalRank]->send.proxyAppend + resources->channelId;

    if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
      // Connect or reuse connection for a netdev/remote rank.
      if (progressState->netComms[resources->netDev] == NULL) {
        NCCLCHECK(ncclCalloc(progressState->netComms + resources->netDev, proxyState->tpnRanks));
      }
      struct ncclSharedNetComms* comms = progressState->netComms[resources->netDev] + resources->tpRemoteRank;
      // let only one localrank connect to a tpRemoteRank to avoid duplicate connections
      if (comms->activeConnect[resources->channelId] == 0) {
        comms->activeConnect[resources->channelId] = (resources->tpLocalRank + 1);
      }
      if (comms->sendComm[resources->channelId] == NULL &&
          comms->activeConnect[resources->channelId] == (resources->tpLocalRank + 1)) {
        if (rcclAinicRoce) {
          ncclNetCtxt.chId = resources->channelId;
          ret =
            proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                         comms->sendComm + resources->channelId, (ncclNetDeviceHandle_t**)&ncclNetCtxt);
        } else {
          ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                             comms->sendComm + resources->channelId, &resources->netDeviceHandle);
        }
      }
      resources->netSendComm = comms->sendComm[resources->channelId];
      if (comms->sendComm[resources->channelId]) comms->sendRefCount[resources->channelId]++;
    } else {
      if (rcclAinicRoce) {
        ncclNetCtxt.chId = resources->channelId;
        ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                           &resources->netSendComm, (ncclNetDeviceHandle_t**)&ncclNetCtxt);
      } else {
        ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                           &resources->netSendComm, &resources->netDeviceHandle);
      }
    }
  } else {
    // Connect to remote peer
    if (rcclAinicRoce) {
      ncclNetCtxt.chId = resources->channelId;
      ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                         &resources->netSendComm, (ncclNetDeviceHandle_t**)&ncclNetCtxt);
    } else {
      ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                         &resources->netSendComm, &resources->netDeviceHandle);
    }
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  if (ret != ncclSuccess) {
    if (resources->netSendComm) proxyState->ncclNet->closeSend(resources->netSendComm);
    NCCLCHECK(ret);
  }
  if (resources->netSendComm == NULL) {
    *done = 0;
    return ncclInProgress;
  }
  printNetAttrs(&req->netAttr, "send connect");
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  map->shared = resources->shared;
  CUDACHECK(cudaGetDevice(&map->cudaDev));

  if (resources->shared == 0) { // Only allocate dedicated buffers for ring/tree, not for p2p
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, p != NCCL_PROTO_LL && resources->useGdr ? 1 : 0,
                               netBuffSize(proxyState, resources->isP2p, p), buffs[p]);
      resources->buffSizes[p] = netBuffSize(proxyState, resources->isP2p, p);
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? NCCL_NET_MAP_SHARED_DEVMEM : NCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems + bank;
    NCCLCHECK(sharedNetBuffersInit(proxyState, resources->useGdr, resources->tpLocalRank, 0, map->sameProcess,
                                   proxyState->p2pnChannels, &mapMem->gpuPtr, &mapMem->cpuPtr, &mapMem->size,
                                   &mapMem->ipcDesc));
    resources->buffSizes[NCCL_PROTO_SIMPLE] = mapMem->size;

    if (proxyState->allocP2pNetLLBuffers) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*p == NCCL_PROTO_LL*/, proxyState->buffSizes[NCCL_PROTO_LL],
                               buffs[NCCL_PROTO_LL]);
      resources->buffSizes[NCCL_PROTO_LL] = proxyState->buffSizes[NCCL_PROTO_LL];
      // SendRecv uses LL128 (in place of LL) for latency-bound sizes; allocate its staging buffer too.
      // LL128 (unlike LL) lives in device memory when GDR is enabled, matching the collective net path
      // and the proxy's LL128 fast-path (ready = useGdr).
      NCCL_NET_MAP_ADD_POINTER(map, 0, resources->useGdr ? 1 : 0 /*devMem when GDR*/,
                               proxyState->p2pLl128BuffSize, buffs[NCCL_PROTO_LL128]);
      resources->buffSizes[NCCL_PROTO_LL128] = proxyState->p2pLl128BuffSize;
    }

    NCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr ? 1 : 0, mapMem->size, buffs[NCCL_PROTO_SIMPLE]);
  }

  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclSendMem), sendMem);
  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclRecvMem), recvMem);

  map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd = -1; // Initialize to invalid fd
  if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
    // Ring/tree (shared==0) always need dedicated device buffers. Shared p2p connections
    // normally have no dedicated device memory, but when NCCL_ALLOC_P2P_NET_LL_BUFFERS is on
    // the LL128 staging buffer lives here (device memory + GDR, like the collective net path),
    // so the bank must be backed for shared connections too.
    if (resources->shared == 0 || proxyState->allocP2pNetLLBuffers) {
      if (!map->sameProcess || ncclCuMemEnable()) {
        ALIGN_SIZE(map->mems[NCCL_NET_MAP_DEVMEM].size, CUDA_IPC_MIN);
        NCCLCHECK(ncclP2pAllocateShareableBuffer(
          map->mems[NCCL_NET_MAP_DEVMEM].size, 0, &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
          (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, /*peerRank=*/-1, proxyState->memManager));
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
        // Get DMA-BUF fd for cuMem VMM allocations via cuMemGetHandleForAddressRange.
        // Required even when DMA-BUF is globally disabled: ibv_reg_mr on cuMem RDMA
        // memory fails ("Bad address") and corrupts VMM state, so ibv_reg_dmabuf_mr
        // must be used instead.
        if (ncclCuMemEnable()) {
          CUCHECK(cuMemGetHandleForAddressRange(
            (void*)&map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd, (CUdeviceptr)map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr,
            map->mems[NCCL_NET_MAP_DEVMEM].size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
            getHandleForAddressRangeFlags(resources->useGdr)));
        }
#endif
      } else {
#if defined(HIP_UNCACHED_MEMORY)
#if defined(HIP_CONTIGUOUS_MEMORY)
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager, ncclMemPersist,
                                 resources->useGdr ?
                                   (rcclParamNetContiguousMem() ? hipDeviceMallocContiguous : hipDeviceMallocUncached) :
                                   hipDeviceMallocDefault));
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager, ncclMemPersist,
                                 resources->useGdr ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#endif
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager, ncclMemPersist,
                                 resources->useGdr ? hipDeviceMallocFinegrained : hipDeviceMallocDefault));
#endif
      }
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr;
    }
  }
  if (map->sameProcess) {
    NCCLCHECK(ncclCudaHostCalloc(&map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[NCCL_NET_MAP_HOSTMEM].size));
    map->mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr;
  } else {
    NCCLCHECK(netCreateShm(proxyState, map->mems + NCCL_NET_MAP_HOSTMEM));
    void* sendMem = (void*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
    void* recvMem = (void*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
    memset(sendMem, 0, sizeof(struct ncclSendMem));
    memset(recvMem, 0, sizeof(struct ncclRecvMem));
  }
  if (ncclGdrCopy && map->sameProcess && ncclParamGdrCopySyncEnable() && resources->sameDevice) {
    uint64_t *cpuPtr, *gpuPtr;
    NCCLCHECK(ncclGdrCudaCalloc(&cpuPtr, &gpuPtr, 1, &resources->gdrDesc, proxyState->memManager));

    resources->gdcSync = cpuPtr;
    struct connectMapMem* gdcMem = map->mems + NCCL_NET_MAP_GDCMEM;
    gdcMem->cpuPtr = (char*)cpuPtr;
    gdcMem->gpuPtr = (char*)gpuPtr;
    gdcMem->size = sizeof(uint64_t); // sendMem->head
  }

  resources->sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);

  // Don't give credits yet in shared mode.
  (resources->gdcSync ? *resources->gdcSync : resources->sendMem->head) = (map->shared ? -NCCL_STEPS : 0);
  if (resources->gdcSync) wc_store_fence(); // Flush out WC write
  for (int i = 0; i < NCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (resources->buffers[p]) {
      /* DMA-BUF support */
      int type = NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
      if (type == NCCL_PTR_CUDA && resources->useDmaBuf && ncclCuMemEnable()) {
        int bank = NCCL_NET_MAP_OFFSET_BANK(map, buffs[p]);
        if (bank == NCCL_NET_MAP_DEVMEM && map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd >= 0) {
          uint64_t offset = (char*)resources->buffers[p] - map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr;
          NCCLCHECK(proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, resources->buffers[p],
                                                     resources->buffSizes[p], type, offset,
                                                     map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd, &resources->mhandles[p]));
        } else {
          int dmabuf_fd;
          CUCHECK(cuMemGetHandleForAddressRange((void*)&dmabuf_fd, (CUdeviceptr)resources->buffers[p],
                                                resources->buffSizes[p], CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                                getHandleForAddressRangeFlags(resources->useGdr)));
          ncclResult_t dmaBufRegRes =
            proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], type,
                                             0ULL, dmabuf_fd, &resources->mhandles[p]);
          (void)close(dmabuf_fd);
          NCCLCHECK(dmaBufRegRes);
        }
      } else // FALL-THROUGH to the HSA DMA-BUF export path
#endif
#if defined(__HIP_PLATFORM_AMD__)
        if (type == NCCL_PTR_CUDA && resources->useDmaBuf && proxyState->dmaBufSupport &&
            pfn_hsa_amd_portable_export_dmabuf) {
        int dmabuf_fd;
        uint64_t offset;
        HSACHECK(hsa_amd_portable_export_dmabuf((const void*)resources->buffers[p], resources->buffSizes[p], &dmabuf_fd,
                                                &offset));
        ncclResult_t dmaBufRegRes =
          proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], type,
                                           offset, dmabuf_fd, &resources->mhandles[p]);
        (void)close(dmabuf_fd);
        TRACE(NCCL_INIT | NCCL_NET, "hsa_amd_portable_export_dmabuf buffer %p size %d handle %x offset %ld",
              (const void*)resources->buffers[p], resources->buffSizes[p], dmabuf_fd, offset);
        NCCLCHECK(dmaBufRegRes);
      } else // FALL-THROUGH to nv_peermem GDR path
#endif
      {
        NCCLCHECK(proxyState->ncclNet->regMr(resources->netSendComm, resources->buffers[p], resources->buffSizes[p],
                                             NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST,
                                             &resources->mhandles[p]));
      }

      // Copy the mhandle dptr, if implemented
      if (resources->netDeviceHandle && proxyState->ncclNet->getDeviceMr) {
        NCCLCHECK(proxyState->ncclNet->getDeviceMr(resources->netSendComm, resources->mhandles[p],
                                                   &connection->mhandles[p]));
      }
    }
  }

  // NCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return ncclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return ncclSuccess;
}

static ncclResult_t recvProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (reqSize != sizeof(netRecvConnectArgs)) return ncclInternalError;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  netRecvConnectArgs* req = (netRecvConnectArgs*)reqBuff;
  resources->tpRemoteProxyRank = req->proxyRank;
  ncclResult_t ret = ncclSuccess;
  ncclNet_ctxt_t ncclNetCtxt = {};
  bool rcclAinicRoce = rcclUseAinic();

  // Receive-side PXN: everything the NIC writes into (staging buffers, GDR flush scratchpad and flag,
  // allocated by accept()) goes on the GPU next to the NIC.
  rcclScopedDevice pxnScope;
  NCCLCHECK(pxnScope.enter(resources->pxnDev));

  setNetAttrs(proxyState, &req->netAttr);

  NCCLCHECK(ncclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, true /*isRecv*/,
                                   &resources->netDeviceHandle));
  // Finish connection establishment from remote peer
  if (resources->shared) {
    // Shared buffers
    struct ncclProxyProgressState* progressState = &proxyState->progressState;
    if (progressState->localPeers == NULL) {
      NCCLCHECK(ncclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
    }
    struct ncclProxyPeer** localPeers = progressState->localPeers;
    // Operations queue on the entry that holds the shared pool of this connection (the staging GPU with
    // receive-side PXN): the slots of a pool are handed out to one operation per channel at a time, and
    // the connection holds a reference on that entry only.
    if (localPeers[resources->sharedPoolRank] == NULL) {
      NCCLCHECK(ncclCalloc(localPeers + resources->sharedPoolRank, 1));
    }
    connection->proxyAppendPtr = localPeers[resources->sharedPoolRank]->recv.proxyAppend + resources->channelId;

    if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
      // Connect or reuse connection for a netdev/remote rank.
      struct ncclSharedNetComms* comms;
      NCCLCHECK(recvSharedComms(proxyState, resources, &comms));
      // reuse handle to for netdev/remote rank to avoid duplicate connections
      if (comms->activeAccept[resources->channelId] == 0) {
        comms->activeAccept[resources->channelId] = (resources->tpLocalRank + 1);
      }
      // try connecting while comm is null
      if (comms->recvComm[resources->channelId] == NULL &&
          comms->activeAccept[resources->channelId] == (resources->tpLocalRank + 1)) {
        if (rcclAinicRoce) {
          ncclNetCtxt.chId = resources->channelId;
          ret = proxyState->ncclNet->accept(resources->netListenComm, comms->recvComm + resources->channelId,
                                            (ncclNetDeviceHandle_t**)&ncclNetCtxt);
        } else {
          ret = proxyState->ncclNet->accept(resources->netListenComm, comms->recvComm + resources->channelId,
                                            &resources->netDeviceHandle);
        }
      }
      resources->netRecvComm = comms->recvComm[resources->channelId];
      if (comms->recvComm[resources->channelId]) comms->recvRefCount[resources->channelId]++;
    } else {
      if (rcclAinicRoce) {
        ncclNetCtxt.chId = resources->channelId;
        ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm,
                                          (ncclNetDeviceHandle_t**)&ncclNetCtxt);
      } else {
        ret =
          proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
      }
    }
  } else {
    // Connect to remote peer
    if (rcclAinicRoce) {
      ncclNetCtxt.chId = resources->channelId;
      ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm,
                                        (ncclNetDeviceHandle_t**)&ncclNetCtxt);
    } else {
      ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    }
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  NCCLCHECK(ret);
  if (resources->netRecvComm == NULL) {
    *done = 0;
    return ncclInProgress;
  }
  printNetAttrs(&req->netAttr, "recv connect");
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  NCCLCHECK(proxyState->ncclNet->closeListen(resources->netListenComm));

  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  if (map->sameProcess == 0 && !resources->useGdr) {
    WARN("Receive-side PXN through a remote proxy needs GPU Direct RDMA");
    return ncclInternalError;
  }
  map->shared = resources->shared;
  // Device of the buffers below: the staging GPU with receive-side PXN.
  map->cudaDev = resources->pxnDev >= 0 ? resources->pxnDev : proxyState->cudaDev;
  map->sharedPoolRank = resources->sharedPoolRank;
  // A relayed receive allocates on a GPU whose pooled side stream belongs to a communicator that does not wait
  // for this connect, and which could destroy that stream during the allocations below.
  // The relay that serves another rank, of its process or not (RCCL_PXN_RECV=2), holds the stream of its own
  // GPU and creates it when its process has none.
  // A rank that stages on the relay GPU (RCCL_PXN_RECV=1) holds the stream of that GPU only when its process
  // has one, and otherwise allocates on streams of its own: a process without a communicator on the relay GPU
  // must not open a pooled stream there for each of its connects.
  std::optional<ncclSideStreamScope> relayStream;
  std::optional<ncclSideStreamPin> stagingStream;
  if (resources->pxnRemote) {
    relayStream.emplace(map->cudaDev);
  } else if (resources->pxnDev >= 0) {
    stagingStream.emplace(map->cudaDev);
  }

  if (resources->shared == 0) { // Only allocate dedicated buffers for ring/tree, not for p2p
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, resources->useGdr ? 1 : 0, netBuffSize(proxyState, resources->isP2p, p),
                               buffs[p]);
      resources->buffSizes[p] = netBuffSize(proxyState, resources->isP2p, p);
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? NCCL_NET_MAP_SHARED_DEVMEM : NCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems + bank;
    NCCLCHECK(sharedNetBuffersInit(proxyState, resources->useGdr, resources->sharedPoolRank, 1, map->sameProcess,
                                   proxyState->p2pnChannels, &mapMem->gpuPtr, &mapMem->cpuPtr, &mapMem->size,
                                   &mapMem->ipcDesc));
    resources->buffSizes[NCCL_PROTO_SIMPLE] = mapMem->size;
    NCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr ? 1 : 0, mapMem->size, buffs[NCCL_PROTO_SIMPLE]);
  }

  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclSendMem), sendMem);
  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclRecvMem), recvMem);

  // Only P2P (shared) net connections need the LL/LL128 staging buffers. Guarding on
  // resources->shared != 0 keeps ring/tree (shared==0) collective connections from
  // allocating an unused GDR-resident LL128 buffer, which otherwise enlarges their DEVMEM
  // bank and degrades collective GDR performance (e.g. all_reduce). Mirrors the send side.
  if (resources->shared != 0 && proxyState->allocP2pNetLLBuffers) {
    NCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*devMem*/, proxyState->buffSizes[NCCL_PROTO_LL], buffs[NCCL_PROTO_LL]);
    resources->buffSizes[NCCL_PROTO_LL] = proxyState->buffSizes[NCCL_PROTO_LL];
    // SendRecv uses LL128 (in place of LL) for latency-bound sizes; allocate its staging buffer too.
    // LL128 (unlike LL) lives in device memory when GDR is enabled, matching the collective net path
    // and the proxy's LL128 fast-path (ready = useGdr).
    NCCL_NET_MAP_ADD_POINTER(map, 0, resources->useGdr ? 1 : 0 /*devMem when GDR*/,
                             proxyState->p2pLl128BuffSize, buffs[NCCL_PROTO_LL128]);
    resources->buffSizes[NCCL_PROTO_LL128] = proxyState->p2pLl128BuffSize;
  }

  map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd = -1; // Initialize to invalid fd
  if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
    // See sendProxyConnect: shared p2p connections need the dedicated device bank backed when
    // NCCL_ALLOC_P2P_NET_LL_BUFFERS is on so the LL128 staging buffer is valid.
    if (resources->shared == 0 || proxyState->allocP2pNetLLBuffers) {
      if (!map->sameProcess || ncclCuMemEnable()) {
        if (!map->sameProcess) ALIGN_SIZE(map->mems[NCCL_NET_MAP_DEVMEM].size, CUDA_IPC_MIN);
        NCCLCHECK(ncclP2pAllocateShareableBuffer(
          map->mems[NCCL_NET_MAP_DEVMEM].size, 0, &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
          (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, /*peerRank=*/-1, proxyState->memManager));
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
        // Get DMA-BUF fd for cuMem VMM allocations. Required even when DMA-BUF is
        // globally disabled to avoid ibv_reg_mr on VMM memory.
        if (ncclCuMemEnable()) {
          CUCHECK(cuMemGetHandleForAddressRange(
            (void*)&map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd, (CUdeviceptr)map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr,
            map->mems[NCCL_NET_MAP_DEVMEM].size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
            getHandleForAddressRangeFlags(resources->useGdr)));
        }
#endif
      } else {
#if defined(HIP_UNCACHED_MEMORY)
#if defined(HIP_CONTIGUOUS_MEMORY)
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager, ncclMemPersist,
                                 resources->useGdr ?
                                   (rcclParamNetContiguousMem() ? hipDeviceMallocContiguous : hipDeviceMallocUncached) :
                                   hipDeviceMallocDefault));
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager, ncclMemPersist,
                                 resources->useGdr ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#endif
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager, ncclMemPersist,
                                 resources->useGdr ? hipDeviceMallocFinegrained : hipDeviceMallocDefault));
#endif
      }
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr;
    }
  }
  relayStream.reset();
  stagingStream.reset();
  // Control structures (head/tail, FIFO, flush sequence) stay with the receiving GPU.
  pxnScope.leave();
  if (map->sameProcess) {
    NCCLCHECK(ncclCudaHostCalloc(&map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[NCCL_NET_MAP_HOSTMEM].size));
    map->mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr;
  } else {
    NCCLCHECK(netCreateShm(proxyState, map->mems + NCCL_NET_MAP_HOSTMEM));
    memset((void*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem), 0, sizeof(struct ncclSendMem));
    memset((void*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem), 0, sizeof(struct ncclRecvMem));
  }
  if (ncclGdrCopy && /*1==*/map->sameProcess && resources->sameDevice) {
    uint64_t *cpuPtr, *gpuPtr;
    uint32_t gdcFlag = ncclGdcPinFlag(resources->needFlush);
    NCCLCHECK(ncclGdrCudaCalloc(&cpuPtr, &gpuPtr, 2, &resources->gdrDesc, proxyState->memManager, gdcFlag));

    if (ncclParamGdrCopySyncEnable()) {
      // No flush needed if control flow is mapped on the PCIe instead of C2C
      if (gdcFlag == GDR_PIN_FLAG_FORCE_PCIE) resources->needFlush = ncclTopoFlushNone;
      resources->gdcSync = cpuPtr;
      struct connectMapMem* gdcMem = map->mems + NCCL_NET_MAP_GDCMEM;
      gdcMem->cpuPtr = (char*)cpuPtr;
      gdcMem->gpuPtr = (char*)gpuPtr;
      gdcMem->size = sizeof(uint64_t);
    }
    if (ncclParamGdrCopyFlushEnable()) resources->gdcFlush = cpuPtr + 1;
  }

  resources->sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int i = 0; i < NCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (resources->buffers[p]) {
      /* DMA-BUF support */
      int type = NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
      if (type == NCCL_PTR_CUDA && resources->useDmaBuf && ncclCuMemEnable()) {
        int bank = NCCL_NET_MAP_OFFSET_BANK(map, buffs[p]);
        if (bank == NCCL_NET_MAP_DEVMEM && map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd >= 0) {
          uint64_t offset = (char*)resources->buffers[p] - map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr;
          NCCLCHECK(proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, resources->buffers[p],
                                                     resources->buffSizes[p], type, offset,
                                                     map->mems[NCCL_NET_MAP_DEVMEM].dmaBufFd, &resources->mhandles[p]));
        } else {
          int dmabuf_fd;
          CUCHECK(cuMemGetHandleForAddressRange((void*)&dmabuf_fd, (CUdeviceptr)resources->buffers[p],
                                                resources->buffSizes[p], CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                                getHandleForAddressRangeFlags(resources->useGdr)));
          ncclResult_t dmaBufRegRes =
            proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], type,
                                             0ULL, dmabuf_fd, &resources->mhandles[p]);
          (void)close(dmabuf_fd);
          NCCLCHECK(dmaBufRegRes);
        }
      } else // FALL-THROUGH to the HSA DMA-BUF export path
#endif
#if defined(__HIP_PLATFORM_AMD__)
        if (type == NCCL_PTR_CUDA && resources->useDmaBuf && proxyState->dmaBufSupport &&
            pfn_hsa_amd_portable_export_dmabuf) {
        int dmabuf_fd;
        uint64_t offset;
        HSACHECK(hsa_amd_portable_export_dmabuf((const void*)resources->buffers[p], resources->buffSizes[p], &dmabuf_fd,
                                                &offset));
        ncclResult_t dmaBufRegRes =
          proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], type,
                                           offset, dmabuf_fd, &resources->mhandles[p]);
        (void)close(dmabuf_fd);
        TRACE(NCCL_INIT | NCCL_NET, "hsa_amd_portable_export_dmabuf buffer %p size %d handle %x offset %ld",
              (const void*)resources->buffers[p], resources->buffSizes[p], dmabuf_fd, offset);
        NCCLCHECK(dmaBufRegRes);
      } else // FALL-THROUGH to nv_peermem GDR path
#endif
      {
        NCCLCHECK(proxyState->ncclNet->regMr(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p],
                                             NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST,
                                             &resources->mhandles[p]));
      }

      // Copy the mhandle dptr
      if (resources->netDeviceType != NCCL_NET_DEVICE_HOST && proxyState->ncclNet->getDeviceMr) {
        NCCLCHECK(proxyState->ncclNet->getDeviceMr(resources->netRecvComm, resources->mhandles[p],
                                                   &connection->mhandles[p]));
      }
    }
  }

  map->gdrFlushFlag = NULL;
  map->gdrFlushSeq = NULL;
#if defined(__HIP_PLATFORM_AMD__)
  const struct rcclIbGdrFlushOps* gdrFlush = rcclIbGdrFlushOpsFor(proxyState->ncclNet);
  if (gdrFlush && map->sameProcess && resources->useGdr && resources->needFlush && resources->gdcFlush == NULL &&
      gdrFlush->gpuFlag(resources->netRecvComm) != NULL) {
#if defined(HIP_UNCACHED_MEMORY)
    const unsigned int seqFlags = hipDeviceMallocUncached;
#else
    const unsigned int seqFlags = hipDeviceMallocFinegrained;
#endif
    if (hipExtMallocWithFlags((void**)&resources->gdrFlushSeq, NCCL_STEPS * sizeof(uint64_t), seqFlags) == hipSuccess) {
      for (int i = 0; i < NCCL_STEPS; i++) __atomic_store_n(resources->gdrFlushSeq + i, 0, __ATOMIC_RELAXED);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      resources->gdrFlushFlag = gdrFlush->gpuFlag(resources->netRecvComm);
      resources->gdrFlushOps = gdrFlush;
      map->gdrFlushFlag = resources->gdrFlushFlag;
      map->gdrFlushSeq = resources->gdrFlushSeq;
    } else {
      (void)hipGetLastError();
      resources->gdrFlushSeq = NULL;
      INFO(NCCL_NET, "GDR flush flag sequence allocation failed, using RDMA read flush");
    }
  }
#endif

  // NCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return ncclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return ncclSuccess;
}

static ncclResult_t sendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) {
    // NVB Preconnect
    NCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 0, connection));
    return ncclSuccess;
  }

  if (connection->state == connConnected) {
    while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
      struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
      NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, memHandle->handle));
      free(memHandle);
    }

    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (resources->buffers[p]) {
        NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    if (resources->map.sameProcess) {
      NCCLCHECK(ncclCudaHostFree(mems[NCCL_NET_MAP_HOSTMEM].cpuPtr));
    } else {
      NCCLCHECK(ncclShmIpcClose(&mems[NCCL_NET_MAP_HOSTMEM].createDesc));
    }
    // Close cached DMA-BUF fd if it was opened
    if (mems[NCCL_NET_MAP_DEVMEM].dmaBufFd >= 0) {
      (void)close(mems[NCCL_NET_MAP_DEVMEM].dmaBufFd);
      mems[NCCL_NET_MAP_DEVMEM].dmaBufFd = -1;
    }
    NCCLCHECK(ncclCudaFree(mems[NCCL_NET_MAP_DEVMEM].cpuPtr, proxyState->memManager));
    if (!resources->map.sameProcess || ncclCuMemEnable()) {
      // cuMem API support
      if (mems[NCCL_NET_MAP_DEVMEM].size) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (mems[NCCL_NET_MAP_GDCMEM].cpuPtr) NCCLCHECK(ncclGdrCudaFree(resources->gdrDesc, proxyState->memManager));
    if (resources->shared) {
      NCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 0, connection));
      if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
        struct ncclSharedNetComms* comms =
          proxyState->progressState.netComms[resources->netDev] + resources->tpRemoteRank;
        comms->sendRefCount[resources->channelId]--;
        if (comms->sendRefCount[resources->channelId] == 0) {
          NCCLCHECK(proxyState->ncclNet->closeSend(comms->sendComm[resources->channelId]));
        }
      } else {
        NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
      }
    } else {
      NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
    }
  }

  if (resources) free(resources);
  return ncclSuccess;
}

static ncclResult_t recvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) {
    // NVB Preconnect
    NCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 1, connection));
    return ncclSuccess;
  }

  if (connection->state == connConnected) {
    while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
      struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
      NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, memHandle->handle));
      free(memHandle);
    }

    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (resources->buffers[p]) {
        NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    if (resources->map.sameProcess) {
      NCCLCHECK(ncclCudaHostFree(mems[NCCL_NET_MAP_HOSTMEM].cpuPtr));
    } else {
      NCCLCHECK(ncclShmIpcClose(&mems[NCCL_NET_MAP_HOSTMEM].createDesc));
    }
    // Close cached DMA-BUF fd if it was opened
    if (mems[NCCL_NET_MAP_DEVMEM].dmaBufFd >= 0) {
      (void)close(mems[NCCL_NET_MAP_DEVMEM].dmaBufFd);
      mems[NCCL_NET_MAP_DEVMEM].dmaBufFd = -1;
    }
    NCCLCHECK(ncclCudaFree(mems[NCCL_NET_MAP_DEVMEM].cpuPtr, proxyState->memManager));
    if (!resources->map.sameProcess || ncclCuMemEnable()) {
      // cuMem API support
      if (mems[NCCL_NET_MAP_DEVMEM].size) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (mems[NCCL_NET_MAP_GDCMEM].cpuPtr) NCCLCHECK(ncclGdrCudaFree(resources->gdrDesc, proxyState->memManager));
#if defined(__HIP_PLATFORM_AMD__)
    if (resources->gdrFlushSeq) CUDACHECK(hipFree(resources->gdrFlushSeq));
#endif
    if (resources->shared) {
      NCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->sharedPoolRank, 1, connection));
      if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
        struct ncclSharedNetComms* comms;
        NCCLCHECK(recvSharedComms(proxyState, resources, &comms));
        comms->recvRefCount[resources->channelId]--;
        if (comms->recvRefCount[resources->channelId] == 0) {
          NCCLCHECK(proxyState->ncclNet->closeRecv(comms->recvComm[resources->channelId]));
        }
      } else {
        NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
      }
    } else {
      NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
    }
  }

  if (resources) free(resources);
  return ncclSuccess;
}

static_assert(NCCL_STEPS <= NCCL_NET_MAX_REQUESTS, "Not enough net requests to cover for steps");

// Keep this hot loop on a 64-byte boundary.
__attribute__((aligned(64)))
static ncclResult_t sendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  int checkedNetAttr = 0;
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct sendNetResources* resources = (struct sendNetResources*)(sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->transmitted = sub->done = 0;
      ncclProfilerRecordProxyOpEventState(s, args, ncclProfilerProxyOpInProgress_v4);
      if (!sub->reg) sub->sendMhandle = resources->mhandles[args->protocol];
    }
    args->state = ncclProxyOpProgress;
    args->hdp_flushed = 0;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int maxDepth = std::min(NCCL_STEPS, NCCL_SHARED_STEPS / args->nsubs);
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      int postedStepId = sub->posted;
      int transmittedStepId = sub->transmitted;
      int doneStepId = sub->done;
      if (sub->done == sub->nsteps) continue;
      struct sendNetResources* resources = (struct sendNetResources*)(sub->connection->transportResources);
      volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
      int stepSize = resources->buffSizes[p] / NCCL_STEPS;
      char* localBuff = NCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
      // Post buffers to the GPU
      if (sub->posted < sub->nsteps && sub->posted < sub->done + maxDepth) {
        ncclProfilerStartSendProxyStepEvent(s, args, postedStepId);
        int buffSlot = (sub->base + sub->posted) % NCCL_STEPS;
        if (resources->shared) {
          if (!sub->reg) {
            int sharedBuffSlot = sub->posted % maxDepth;
            ssize_t offset;
            NCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot * args->nsubs + s, &offset, NULL));
            __atomic_store_n(&resources->recvMem->connFifo[buffSlot].offset, offset, __ATOMIC_RELAXED);
            std::atomic_thread_fence(std::memory_order_seq_cst);
          }
          volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
          sub->posted += args->sliceSteps;
          *sendHead = sub->base + sub->posted - NCCL_STEPS;
          if (resources->gdcSync) wc_store_fence(); // Flush out WC write
        } else {
          sub->posted += args->sliceSteps;
        }
        ncclProfilerRecordProxyStepEventState(s, args, postedStepId, ncclProfilerProxyStepSendGPUWait);
        ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagPosted, (int64_t)sub->posted, 0,
                                         NCCL_PROXY_DIAG_FLAG_TIMESTAMP);
        args->idle = 0;
        continue;
      }
      // Check whether we received data from the GPU and send it to the network
      if (sub->transmitted < sub->posted && sub->transmitted < sub->done + NCCL_STEPS) {
        int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
        volatile uint64_t* recvTail = &resources->recvMem->tail;
        uint64_t tail = sub->base + sub->transmitted;
        ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagRecvTail, (int64_t)*recvTail, 0, 0);
        ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagTailOrHead, (int64_t)tail, 0, 0);
        ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagFifoSzOrHeadCache, (int64_t)connFifo[buffSlot].size, 0,
                                         0);

        if (connFifo[buffSlot].size != -1 && (*recvTail > tail || p == NCCL_PROTO_LL)) {
          // We have something to receive, let's check if it's completely ready.
          int size = connFifo[buffSlot].size;
          bool shared = (p == NCCL_PROTO_SIMPLE) && resources->shared;
          char* buff = shared ? localBuff + connFifo[buffSlot].offset : localBuff + buffSlot * stepSize;
          int ready = 1;
          if (p == NCCL_PROTO_LL128) {
            ready = resources->useGdr;
            if (!ready) {
              // When data is in sysmem, we need to wait until all flags are correct since the GPU only
              // called threadfence()
              uint64_t flag = sub->base + sub->transmitted + 1;
              int nFifoLines = DIVUP(connFifo[buffSlot].size, sizeof(uint64_t) * proxyState->ll128LineElems);
              volatile uint64_t* lines = (volatile uint64_t*)buff;
              ready = 1;
              for (int i = 0; i < nFifoLines; i++) {
                if (lines[i * proxyState->ll128LineElems + proxyState->ll128DataElems] != flag) {
                  ready = 0;
                  break;
                }
              }
            }
          } else if (p == NCCL_PROTO_LL) {
            uint32_t flag = NCCL_LL_FLAG(sub->base + sub->transmitted + 1);
            int nFifoLines = DIVUP(size, sizeof(union ncclLLFifoLine));
            union ncclLLFifoLine* lines = (union ncclLLFifoLine*)buff;
            for (int i = 0; i < nFifoLines; i++) {
              volatile uint32_t* f1 = &lines[i].flag1;
              volatile uint32_t* f2 = &lines[i].flag2;
              if (f1[0] != flag || f2[0] != flag) {
                ready = 0;
                break;
              }
            }
          } else if (p == NCCL_PROTO_SIMPLE) {
            if (resources->shared) {
              buff = sub->reg ? (char*)sub->sendbuff + sub->transmitted * NCCL_MAX_NET_SIZE :
                                localBuff + resources->recvMem->connFifo[buffSlot].offset;
            } else if (sub->reg) {
              size_t sendSize;
              sub->ringAlgo->getNextSendAddr(sub->transmitted, (uint8_t**)&buff, &sendSize, &sub->sendMhandle);
              if (sendSize != (size_t)size) {
                WARN("NET send buffer size %zu does not match FIFO size %d", sendSize, size);
                return ncclInternalError;
              }
            }
          }
          if (ready) {
            // flush HDP if not done
            if (resources->curr_hdp_reg && args->hdp_flushed < *recvTail) {
              args->hdp_flushed = *recvTail;
              *resources->curr_hdp_reg = 1;
            }
            ncclProfilerRecordProxyStepEventState(s, args, transmittedStepId, ncclProfilerProxyStepSendPeerWait_v4);
            ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagKernelCopyReady,
                                             sub->reg ? 1 : (int64_t)(sub->transmitted + args->sliceSteps), 0, 0);
            // Data is ready, try to send.
            // Coverity complains about the size here as pointing to an out-of-scope temporary.  Which is nonsense,
            // since size is a plain integer.
            // coverity[use_invalid:FALSE]
            void* phandle = &sub->pHandles[DIVUP(transmittedStepId, args->sliceSteps) % NCCL_STEPS];
            if (!checkedNetAttr++) setXferNetAttrs(proxyState, args, 1);
            void** requestPtr = sub->requests + buffSlot;
            // for LL/LL128 protocols, completion event for write operation is not needed on the receiver side as
            // the LL flags are actively polled to detect if full data is received or not, so this hint can be used
            // by network plugin to optimize the transport for LL/LL128
            bool ignoreCompletion = ncclParamNetOptionalRecvCompletion() &&
                                    ((args->protocol == NCCL_PROTO_LL128) || (args->protocol == NCCL_PROTO_LL));
            if (ignoreCompletion) *requestPtr = (void*)NCCL_NET_OPTIONAL_RECV_COMPLETION;
            NCCLCHECK(proxyState->ncclNet->isend(resources->netSendComm, buff, size, resources->tpRank,
                                                 sub->sendMhandle, phandle, requestPtr));
            if (*requestPtr != NULL) {
              ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagKernelCopyReady, 0, 0,
                                               NCCL_PROXY_DIAG_FLAG_TIMESTAMP | NCCL_PROXY_DIAG_FLAG_COUNTER_SKIP);
              TRACE(NCCL_NET,
                    "sendProxy [%ld/%d/%d] Isend posted, req %p, buff %p, size %d, proto %d, myRank %d, channelId %d, "
                    "mhandle %p",
                    sub->transmitted, buffSlot, sub->nsteps, sub->requests[buffSlot], buff, size, p, proxyState->tpRank,
                    sub->channelId, sub->sendMhandle);
              sub->transSize = size;
              sub->transmitted += args->sliceSteps;
              ncclProfilerRecordProxyStepEventState(s, args, transmittedStepId, ncclProfilerProxyStepSendWait);
              ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagTransmitted, (int64_t)sub->transmitted, 0, 0);
              args->idle = 0;
              continue;
            }
          }
        }
      }
      // Check whether the network has completed some send operations.
      if (sub->done < sub->transmitted) {
        int done;
        int size;
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        NCCLCHECK(proxyState->ncclNet->test(sub->requests[buffSlot], &done, &size));
        if (done) {
          // Make sure size is reset to -1 before we update the head.
          connFifo[buffSlot].size = -1;
          std::atomic_thread_fence(std::memory_order_seq_cst);
          TRACE(NCCL_NET, "sendProxy [%ld/%d/%d] request %p done", sub->done, buffSlot, sub->nsteps,
                sub->requests[buffSlot]);
          sub->done += args->sliceSteps;
          ncclProfilerStopProxyStepEvent(s, args, doneStepId);
          ncclProfilerRecordProxyDiagState(s, args, ncclProxyDiagDone, (int64_t)sub->done, 0, 0);
          if (resources->shared == 0) {
            volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
            *sendHead = sub->base + sub->done;
            if (resources->gdcSync) wc_store_fence(); // Flush out WC write
          }
          args->idle = 0;
          if (sub->done == sub->nsteps) {
            args->done++;
            if (sub->ringAlgo && sub->ringAlgo->decRefCount() == 0) delete sub->ringAlgo;
            sub->ringAlgo = NULL;
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      for (int s = 0; s < args->nsubs; s++) {
        ncclProfilerStopProxyOpEvent(s, args);
      }
      args->state = ncclProxyOpNone;
    }
  }
  return ncclSuccess;
}

RCCL_PARAM(NetHdpFlush, "NET_HDP_FLUSH", 0);

// Keep this hot loop on a 64-byte boundary.
__attribute__((aligned(64)))
static ncclResult_t recvProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  int checkedNetAttr = 0;
  if (args->state == ncclProxyOpReady) {
    // Initialize subs and group them by same recvComm.
    void* recvComm;
    int groupSize = 0;
    int maxRecvs = 1;
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      if (groupSize == maxRecvs) {
        groupSize = 0;
      } else if (s > 0) { // Find next sub with the same recvComm
        int next;
        for (next = s; next < args->nsubs; next++) {
          struct recvNetResources* nextRes =
            (struct recvNetResources*)(args->subs[next].connection->transportResources);
          if (nextRes->netRecvComm == recvComm) break;
        }
        if (next == args->nsubs) {
          // Not found
          groupSize = 0;
        } else if (s != next) {
          // We found a sub later with the same recvComm ; swap subs
          struct ncclProxySubArgs temp;
          memcpy(&temp, sub, sizeof(struct ncclProxySubArgs));
          memcpy(sub, args->subs + next, sizeof(struct ncclProxySubArgs));
          memcpy(args->subs + next, &temp, sizeof(struct ncclProxySubArgs));
        }
      }
      groupSize++;
      struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
      maxRecvs = resources->maxRecvs;
      recvComm = resources->netRecvComm;
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->received = sub->transmitted = sub->done = 0;
      sub->regBufferReady = 0;
      for (int i = 0; i < groupSize; i++) sub[-i].groupSize = groupSize;
      ncclProfilerRecordProxyOpEventState(s, args, ncclProfilerProxyOpInProgress_v4);
      if (!sub->reg) sub->recvMhandle = resources->mhandles[args->protocol];
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int maxDepth = std::min(NCCL_STEPS, NCCL_SHARED_STEPS / args->nsubs);
    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      int subCount = 0;
      void* ptrs[NCCL_PROXY_MAX_SUBS];
      size_t sizes[NCCL_PROXY_MAX_SUBS];
      int tags[NCCL_PROXY_MAX_SUBS];
      void* mhandles[NCCL_PROXY_MAX_SUBS];
      void* phandles[NCCL_PROXY_MAX_SUBS];
      for (int i = 0; i < subGroup->groupSize; i++) {
        struct ncclProxySubArgs* sub = subGroup + i;
        int postedStepId = sub->posted;
        if (sub->posted < sub->nsteps) {
          if (sub->posted >= sub->done + maxDepth) {
            subCount = 0;
            break;
          }
          ncclProfilerStartRecvProxyStepEvent(s + i, args, postedStepId);
          struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
          int stepSize = resources->buffSizes[p] / NCCL_STEPS;
          char* localBuff = NCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
          int buffSlot = (sub->base + sub->posted) % NCCL_STEPS;
          volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
          if (p == NCCL_PROTO_SIMPLE) {
            if (resources->shared) {
              if (sub->reg) {
                // Wait until CUDA kernel has started before we access the user buffer directly.
                if (!sub->regBufferReady) {
                  if (connFifo[sub->base % NCCL_STEPS].size == -1) continue;
                  sub->regBufferReady = 1;
                  connFifo[sub->base % NCCL_STEPS].size = -1;
                }
                ptrs[subCount] = sub->recvbuff + sub->posted * NCCL_MAX_NET_SIZE;
                sizes[subCount] =
                  std::min((ssize_t)NCCL_MAX_NET_SIZE, (ssize_t)(sub->nbytes - sub->posted * NCCL_MAX_NET_SIZE));
              } else {
                int sharedBuffSlot = sub->posted % maxDepth;
                ssize_t offset;
                NCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot * args->nsubs + s + i, &offset,
                                           sizes + subCount));
                __atomic_store_n(&connFifo[buffSlot].offset, offset, __ATOMIC_RELAXED);
                ptrs[subCount] = localBuff + offset;
              }
            } else {
              if (sub->reg) {
                if (!sub->regBufferReady) {
                  if (connFifo[sub->base % NCCL_STEPS].size == -1) continue;
                  sub->regBufferReady = 1;
                  connFifo[sub->base % NCCL_STEPS].size = -1;
                }
                sub->ringAlgo->getNextRecvAddr(sub->posted, (uint8_t**)&ptrs[subCount], &sizes[subCount],
                                               &sub->recvMhandle);
              } else {
                ptrs[subCount] = localBuff + buffSlot * stepSize;
                sizes[subCount] = stepSize * args->sliceSteps;
              }
            }
          } else {
            ptrs[subCount] = localBuff + buffSlot * stepSize;
            sizes[subCount] = stepSize * args->sliceSteps;
          }
          // if (sub->nbytes < sizes[subCount]) sizes[subCount] = sub->nbytes;
          tags[subCount] = resources->tpRemoteRank;
          mhandles[subCount] = sub->recvMhandle;
          phandles[subCount] = &sub->pHandles[DIVUP(postedStepId, args->sliceSteps) % NCCL_STEPS];
          subCount++;
        }
      }
      if (subCount) {
        uint64_t step = subGroup->posted;
        struct recvNetResources* resources = (struct recvNetResources*)(subGroup->connection->transportResources);
        void** requestPtr = subGroup->requests + (step % NCCL_STEPS);
        bool ignoreCompletion = ncclParamNetOptionalRecvCompletion() &&
                                ((args->protocol == NCCL_PROTO_LL128) || (args->protocol == NCCL_PROTO_LL)) &&
                                (subCount == 1);
        if (!checkedNetAttr++) setXferNetAttrs(proxyState, args, 0);
        if (ignoreCompletion) *requestPtr = (void*)NCCL_NET_OPTIONAL_RECV_COMPLETION;
        if (resources->gdrFlushFlag) {
          resources->gdrFlushOps->setGpuFlagHint(resources->netRecvComm, p == NCCL_PROTO_SIMPLE);
        }
        NCCLCHECK(proxyState->ncclNet->irecv(resources->netRecvComm, subCount, ptrs, sizes, tags, mhandles, phandles,
                                             requestPtr));
        if (*requestPtr) {
          subGroup->recvRequestsCache[step % NCCL_STEPS] = *requestPtr;
          subGroup->recvRequestsSubCount = subCount;
          for (int i = 0; i < subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;
            int postedStepId = sub->posted;
            TRACE(NCCL_NET,
                  "recvProxy [%ld/%ld/%d] Irecv posted, buff %p, size %ld, myRank %d, channelId %d, mhandle %p",
                  sub->posted, (sub->base + sub->posted) % NCCL_STEPS, sub->nsteps, ptrs[i], sizes[i],
                  proxyState->tpRank, sub->channelId, mhandles[i]);

            sub->posted += args->sliceSteps;
            ncclProfilerRecordProxyStepEventState(s + i, args, postedStepId, ncclProfilerProxyStepRecvWait);
            ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagPosted, (int64_t)sub->posted, 0, 0);
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return ncclSuccess;

    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      if (subGroup->posted > subGroup->received) {
        uint64_t step = subGroup->received;
        int done;
        void* ptrs[NCCL_PROXY_MAX_SUBS];
        int sizes[NCCL_PROXY_MAX_SUBS];
        void* mhandles[NCCL_PROXY_MAX_SUBS];
        for (int i = 0; i < NCCL_PROXY_MAX_SUBS; i++) sizes[i] = 0;
        NCCLCHECK(proxyState->ncclNet->test(subGroup->requests[step % NCCL_STEPS], &done, sizes));
        if (done) {
          int needFlush = 0;
          int totalSize = 0;
          for (int i = 0; i < NCCL_PROXY_MAX_SUBS; i++) totalSize += sizes[i];
          for (int i = 0; i < subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;

            int receivedStepId = sub->received;
            sub->transSize = sizes[i];
            sub->received += args->sliceSteps;
            ncclProfilerRecordProxyStepEventState(s + i, args, receivedStepId, ncclProfilerProxyStepRecvFlushWait);
            ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagReceived, (int64_t)sub->received, 0, 0);
            if (step < sub->nsteps) {
              struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
              if (resources->useGdr) needFlush |= resources->needFlush;
            }
          }
          subGroup->requests[step % NCCL_STEPS] = NULL;
          // Steps that publish nothing (LL/LL128, empty SIMPLE steps) leave the slot holding a value
          // published for an earlier step that already completed, so the GPU's flag wait passes.
          struct recvNetResources* groupRes = (struct recvNetResources*)(subGroup->connection->transportResources);
          bool gpuFlagWait = groupRes->gdrFlushFlag != NULL && p == NCCL_PROTO_SIMPLE;
          for (int i = 0; gpuFlagWait && i < subGroup->groupSize; i++) {
            struct recvNetResources* subRes = (struct recvNetResources*)(subGroup[i].connection->transportResources);
            if (subRes->gdrFlushSeq == NULL) gpuFlagWait = false;
          }
          if (totalSize > 0 && p == NCCL_PROTO_SIMPLE && needFlush) {
            // GDRCOPY support
            struct recvNetResources* resources = (struct recvNetResources*)(subGroup->connection->transportResources);
            if (rcclParamNetHdpFlush() && resources->curr_hdp_reg) {
              static bool once = true;
              *resources->curr_hdp_reg = 0x1;
              std::atomic_thread_fence(std::memory_order_seq_cst);
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: flushed HDP %p", __func__, resources->curr_hdp_reg);
              }
            }
            if (gpuFlagWait) {
              uint64_t flagSeq = resources->gdrFlushOps->gpuFlagSeq(resources->netRecvComm);
              for (int i = 0; i < subGroup->groupSize; i++) {
                struct ncclProxySubArgs* sub = subGroup + i;
                if (step < sub->nsteps) {
                  struct recvNetResources* subRes = (struct recvNetResources*)(sub->connection->transportResources);
                  int buffSlot = (sub->base + sub->received - args->sliceSteps) % NCCL_STEPS;
                  __atomic_store_n(subRes->gdrFlushSeq + buffSlot, flagSeq, __ATOMIC_RELAXED);
                }
              }
              static bool once = true;
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: GDR flush deferred to GPU flag wait", __func__);
              }
            } else if (resources->gdcFlush) {
#if defined(__x86_64__)
              // Force a PCI-E read from GPU memory
              static bool once = true;
              asm volatile("mov (%0), %%eax" ::"l"(resources->gdcFlush) : "%eax");
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: issued GDC flush", __func__);
              }
#else
              // Portable equivalent. seq_cst fence keeps the load inside
              // the volatile read from being reordered ahead of the CQE poll.
              std::atomic_thread_fence(std::memory_order_seq_cst);
              (void)*(volatile uint64_t*)resources->gdcFlush;
#endif
            } else {
              int subCount = 0;
              static bool once = true;
              for (int i = 0; i < subGroup->groupSize; i++) {
                struct ncclProxySubArgs* sub = subGroup + i;
                if (step < sub->nsteps) {
                  struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
                  int stepSize = resources->buffSizes[p] / NCCL_STEPS;
                  char* localBuff = NCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
                  int buffSlot = (sub->base + sub->received - args->sliceSteps) % NCCL_STEPS;
                  if (resources->shared) {
                    ptrs[subCount] = sub->reg ? (char*)sub->recvbuff + step * NCCL_MAX_NET_SIZE :
                                                localBuff + resources->recvMem->connFifo[buffSlot].offset;
                  } else {
                    if (sub->reg) {
                      sub->ringAlgo->getNextRecvAddr(step, (uint8_t**)&ptrs[subCount], NULL, &sub->recvMhandle);
                    } else {
                      ptrs[subCount] = localBuff + buffSlot * stepSize;
                    }
                  }
                  mhandles[subCount] = sub->recvMhandle;
                  subCount++;
                }
              }
              struct recvNetResources* resources = (struct recvNetResources*)(subGroup->connection->transportResources);
              NCCLCHECK(proxyState->ncclNet->iflush(resources->netRecvComm, subCount, ptrs, sizes, mhandles,
                                                    subGroup->requests + (step % NCCL_STEPS)));
              // [Added-comment] iflush has been posted for this subGroup at `step`
              if (subGroup->requests[step % NCCL_STEPS]) {
                for (int i = 0; i < subGroup->groupSize; i++) {
                  struct ncclProxySubArgs* sub = subGroup + i;
                  ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagFlushed, (int64_t)sub->received, 0, 0);
                }
              }
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: issued GDR flush", __func__);
              }
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return ncclSuccess;

    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      if (subGroup->received > subGroup->transmitted) {
        uint64_t step = subGroup->transmitted;
        int done = 1;
        void* request = subGroup->requests[step % NCCL_STEPS];
        if (request) NCCLCHECK(proxyState->ncclNet->test(request, &done, NULL));
        if (done) {
          for (int i = 0; i < subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;
            int transmittedStepId = sub->transmitted;

            sub->transmitted += args->sliceSteps;
            ncclProfilerRecordProxyStepEventState(s + i, args, transmittedStepId, ncclProfilerProxyStepRecvGPUWait);
            ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagTransmitted, (int64_t)sub->transmitted, 0, 0);
            if (step < sub->nsteps) {
              std::atomic_thread_fence(std::memory_order_seq_cst);
              struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
              volatile uint64_t* recvTail = resources->gdcSync ? resources->gdcSync : &resources->recvMem->tail;
              *recvTail = sub->base + sub->transmitted;
              ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagRecvTail, (int64_t)*recvTail, 0, 0);
              if (resources->gdcSync) wc_store_fence(); // Flush out WC write
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return ncclSuccess;

    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      for (int i = 0; i < subGroup->groupSize; i++) {
        struct ncclProxySubArgs* sub = subGroup + i;
        if (sub->done == sub->nsteps) continue;
        if (sub->transmitted > sub->done) {
          struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
          volatile uint64_t* sendHead = &resources->sendMem->head;
          uint64_t done = *sendHead;
          ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagTailOrHead, (int64_t)done, 0, 0);
          ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagFifoSzOrHeadCache,
                                           (int64_t)(sub->base + sub->done), 0, 0);
          while (
            done > sub->base + sub->done &&
            // LL and LL128 can acknowledge 0-bytes send before they even happen. Don't go past what we transmitted.
            sub->transmitted > sub->done) {
            if (subGroup->recvRequestsCache[sub->done % NCCL_STEPS]) {
              // the multirecv requests are only cached in the first sub.
              if (proxyState->ncclNet->irecvConsumed) {
                NCCLCHECK(proxyState->ncclNet->irecvConsumed(resources->netRecvComm, subGroup->recvRequestsSubCount,
                                                             subGroup->recvRequestsCache[sub->done % NCCL_STEPS]));
              }
              subGroup->recvRequestsCache[sub->done % NCCL_STEPS] = NULL;
            }
            int doneStepId = sub->done;
            sub->done += args->sliceSteps;
            ncclProfilerStopProxyStepEvent(s + i, args, doneStepId);
            ncclProfilerRecordProxyDiagState(s + i, args, ncclProxyDiagDone, (int64_t)sub->done, 0, 0);
            args->idle = 0;
            if (sub->done == sub->nsteps) {
              args->done++;
              if (sub->ringAlgo && sub->ringAlgo->decRefCount() == 0) delete sub->ringAlgo;
              sub->ringAlgo = NULL;
              break;
            }
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = ncclProxyOpNone;
      for (int s = 0; s < args->nsubs; s++) {
        ncclProfilerStopProxyOpEvent(s, args);
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclNetDeregBuffer(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, void* handle) {
  NCCLCHECK(ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgDeregister, &handle, sizeof(void*), NULL, 0));
  INFO(NCCL_REG, "rank %d - deregistered net buffer handle %p", comm->rank, handle);
  return ncclSuccess;
}

static ncclResult_t netRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize,
                                      struct ncclConnector** peerConns, int nPeers, struct ncclReg* regRecord,
                                      int* outRegBufFlag, void** outHandle, int numSegments) {
  ncclResult_t ret = ncclSuccess;
  int gdrFlag = 1;

  if (regRecord) {
    for (int p = 0; p < nPeers; ++p) {
      struct ncclConnector* peerConn = peerConns[p];
      struct ncclProxyConnector* peerProxyConn = NULL;
      struct ncclRegNetHandles* netHandle = NULL;
      bool found = false;
      if (peerConn == NULL) continue;
      peerProxyConn = &peerConn->proxyConn;
      netHandle = regRecord->netHandleHead;
      while (netHandle) {
        if (netHandle->proxyConn == peerProxyConn) {
          found = true;
          break;
        }
        netHandle = netHandle->next;
      }
      if (found) {
        *outRegBufFlag = 1;
        outHandle[p] = netHandle->handle;
        INFO(NCCL_REG, "rank %d - NET reuse buffer %p size %ld (baseAddr %p size %ld) handle %p", comm->rank, userbuff,
             buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr, netHandle->handle);
      } else {
        struct netRegInfo info = {regRecord->begAddr, regRecord->endAddr - regRecord->begAddr, numSegments};
        void* handle = NULL;

        if (peerConn->conn.flags & NCCL_DIRECT_NIC) {
          NCCLCHECKGOTO(ncclProxyCallBlocking(comm, peerProxyConn, ncclProxyMsgRegister, &info,
                                              sizeof(struct netRegInfo), &handle, sizeof(void*)),
                        ret, fail);
          if (handle) {
            struct ncclRegNetHandles* netHandle;
            regRecord->state |= NET_REG_COMPLETE;
            NCCLCHECK(ncclCalloc(&netHandle, 1));
            netHandle->handle = handle;
            netHandle->proxyConn = peerProxyConn;
            netHandle->next = regRecord->netHandleHead;
            regRecord->netHandleHead = netHandle;
            outHandle[p] = handle;
            *outRegBufFlag = 1;
            INFO(NCCL_REG, "rank %d - NET register userbuff %p (handle %p), buffSize %ld", comm->rank, userbuff, handle,
                 buffSize);
          } else {
            goto fail;
          }
        } else {
          gdrFlag = 0;
          goto fail;
        }
      }
    }
  }

exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  INFO(NCCL_REG, "rank %d failed to NET register userbuff %p buffSize %ld GDR flag %d", comm->rank, userbuff, buffSize,
       gdrFlag);
  goto exit;
}

ncclResult_t ncclNetLocalRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize,
                                        struct ncclConnector** peerConns, int nPeers, int* outRegBufFlag,
                                        void** outHandle) {
  ncclResult_t ret = ncclSuccess;
  struct ncclReg* regRecord = NULL;
  bool isValid = false;
  void* base = NULL;
  size_t baseSize = 0;

  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    NCCLCHECKGOTO(ncclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      // RCCL: count physical segments and skip NET registration when the switch is off.
      int numSegments = 0;
      NCCLCHECK(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&base, &baseSize,
                                         &numSegments));
      NCCLCHECK(rcclNetRegSegmentCount(comm, regRecord, &numSegments));
      if (numSegments > 1 && !ncclParamMultiSegmentRegister()) goto exit;
      NCCLCHECKGOTO(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord, outRegBufFlag, outHandle,
                                      numSegments),
                    ret, fail);
      if (*outRegBufFlag) rcclNetRegCommit(comm, regRecord, numSegments);
    }
  }

exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  goto exit;
}

struct ncclNetCleanupCallback {
  struct ncclCommCallback base;
  struct ncclComm* comm;
  struct ncclReg* reg;
};

static ncclResult_t cleanupNet(struct ncclComm* comm, struct ncclCommCallback* cb) {
  struct ncclNetCleanupCallback* obj = (struct ncclNetCleanupCallback*)cb;
  NCCLCHECK(ncclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return ncclSuccess;
}

ncclResult_t ncclNetGraphRegisterBuffer(
  ncclComm* comm, const void* userbuff, size_t buffSize, struct ncclConnector** peerConns, int nPeers,
  int* outRegBufFlag, void** outHandle,
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue, int* nCleanupQueueElts) {
  ncclResult_t ret = ncclSuccess;
  struct ncclNetCleanupCallback* record = NULL;
  struct ncclReg* regRecord = NULL;
  void* base = NULL;
  size_t baseSize = 0;

  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    // RCCL: count physical segments and skip graph NET registration when the switch is off.
    int numSegments = 0;
    NCCLCHECK(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&base, &baseSize, &numSegments));
    if (numSegments > 1 && !ncclParamMultiSegmentRegister()) goto exit;
    NCCLCHECKGOTO(ncclCommGraphRegister(comm, base, baseSize, (void**)&regRecord), ret, fail);
    // ncclRegister may reuse a wider record, so count over the whole registration.
    NCCLCHECKGOTO(rcclNetGraphRegSegmentCount(comm, regRecord, &numSegments), ret, fail);
    if (numSegments > 1 && !ncclParamMultiSegmentRegister()) goto exit;
    NCCLCHECKGOTO(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord, outRegBufFlag, outHandle,
                                    numSegments),
                  ret, fail);
    if (*outRegBufFlag) {
      rcclNetRegCommit(comm, regRecord, numSegments);
      NCCLCHECKGOTO(ncclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupNet;
      record->comm = comm;
      record->reg = regRecord;
      ncclIntruQueueEnqueue(cleanupQueue, (struct ncclCommCallback*)record);
      if (nCleanupQueueElts) *nCleanupQueueElts += 1;
    } else {
      NCCLCHECKGOTO(ncclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }
exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  goto exit;
}

static ncclResult_t sendProxyRegBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  void* handle = NULL;
  struct netRegInfo* info = (struct netRegInfo*)reqBuff;
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  // The value of ret is ignored
  ncclResult_t ret;
  bool needReg = true;

  if (reqSize != sizeof(struct netRegInfo)) {
    WARN("Invalid NET register request size %d, expected %zu", reqSize, sizeof(struct netRegInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid NET register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  int numSegments = info->numSegments;
  if (numSegments > 1) {
    return rcclNetProxyRegMultiSeg(connection, proxyState, resources->netSendComm, info, resources->useDmaBuf,
                                   resources->useGdr, respBuff, done);
  }

#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  int dmabuf_fd = -1;
  /* DMA-BUF support */
  if (resources->useDmaBuf && ncclCuMemEnable()) {
    CUCHECKGOTO(cuMemGetHandleForAddressRange((void*)&dmabuf_fd, (CUdeviceptr)info->buffer, info->size,
                                              CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                              getHandleForAddressRangeFlags(resources->useGdr)),
                ret, peermem);
    NCCLCHECKGOTO(proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, (void*)info->buffer, info->size,
                                                   NCCL_PTR_CUDA, 0ULL, dmabuf_fd, &handle),
                  ret, peermem);
    (void)close(dmabuf_fd);
    dmabuf_fd = -1;
    needReg = false;
  }
peermem:
  // A failed cuMem attempt is recoverable here: the fallbacks below register the same
  // buffer, so close the fd it may have left open before they run.
  if (dmabuf_fd != -1) {
    (void)close(dmabuf_fd);
    dmabuf_fd = -1;
  }
#endif
#if defined(__HIP_PLATFORM_AMD__)
  if (needReg && resources->useDmaBuf && pfn_hsa_amd_portable_export_dmabuf) {
    if (ncclHsaRegMrDmaBuf(proxyState->ncclNet->regMrDmaBuf, resources->netSendComm, (void*)info->buffer, info->size,
                           NCCL_PTR_CUDA, &handle)) {
      needReg = false;
    }
  }
#endif
  if (needReg) {
    // Non-dmabuf regMr does not support multiple physical segments
    if (numSegments > 1) {
      INFO(NCCL_NET | NCCL_REG,
           "Buffer %p (size %zu, numSegments %d) not registered as DMABuf is not available. Non-DMABuf registration "
           "currently does not support multiple segments.",
           (void*)info->buffer, info->size, numSegments);
      goto fail;
    } else {
      NCCLCHECKGOTO(proxyState->ncclNet->regMr(resources->netSendComm, (void*)info->buffer, info->size, NCCL_PTR_CUDA,
                                               &handle),
                    ret, fail);
    }
  }

exit:
  if (handle) {
    struct proxyMemHandle* memHandle;
    NCCLCHECK(ncclCalloc(&memHandle, 1));
    memHandle->handle = handle;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  }
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return ncclSuccess;
fail:
  handle = NULL;
  goto exit;
}

static ncclResult_t recvProxyRegBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  void* handle = NULL;
  struct netRegInfo* info = (struct netRegInfo*)reqBuff;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  // The value of ret is ignored
  ncclResult_t ret;
  bool needReg = true;

  if (reqSize != sizeof(struct netRegInfo)) {
    WARN("Invalid NET register request size %d, expected %zu", reqSize, sizeof(struct netRegInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid NET register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  if (resources->pxnDev >= 0 || resources->pxnRemote) {
    // Receive-side PXN: the NIC must write into the staging GPU, not into the user buffer.
    memcpy(respBuff, (void*)&handle, sizeof(void*));
    *done = 1;
    return ncclSuccess;
  }
  int numSegments = info->numSegments;
  if (numSegments > 1) {
    return rcclNetProxyRegMultiSeg(connection, proxyState, resources->netRecvComm, info, resources->useDmaBuf,
                                   resources->useGdr, respBuff, done);
  }

#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  int dmabuf_fd = -1;
  /* DMA-BUF support */
  if (resources->useDmaBuf && ncclCuMemEnable()) {
    CUCHECKGOTO(cuMemGetHandleForAddressRange((void*)&dmabuf_fd, (CUdeviceptr)info->buffer, info->size,
                                              CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                              getHandleForAddressRangeFlags(resources->useGdr)),
                ret, peermem);
    NCCLCHECKGOTO(proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, (void*)info->buffer, info->size,
                                                   NCCL_PTR_CUDA, 0ULL, dmabuf_fd, &handle),
                  ret, peermem);
    (void)close(dmabuf_fd);
    dmabuf_fd = -1;
    needReg = false;
  }
peermem:
  // A failed cuMem attempt is recoverable here: the fallbacks below register the same
  // buffer, so close the fd it may have left open before they run.
  if (dmabuf_fd != -1) {
    (void)close(dmabuf_fd);
    dmabuf_fd = -1;
  }
#endif
#if defined(__HIP_PLATFORM_AMD__)
  if (needReg && resources->useDmaBuf && pfn_hsa_amd_portable_export_dmabuf) {
    if (ncclHsaRegMrDmaBuf(proxyState->ncclNet->regMrDmaBuf, resources->netRecvComm, (void*)info->buffer, info->size,
                           NCCL_PTR_CUDA, &handle)) {
      needReg = false;
    }
  }
#endif
  if (needReg) {
    // Non-dmabuf regMr does not support multiple physical segments
    if (numSegments > 1) {
      INFO(NCCL_NET | NCCL_REG,
           "Buffer %p (size %zu, numSegments %d) not registered as DMABuf is not available. Non-DMABuf registration "
           "currently does not support multiple segments.",
           (void*)info->buffer, info->size, numSegments);
      goto fail;
    } else {
      NCCLCHECKGOTO(proxyState->ncclNet->regMr(resources->netRecvComm, (void*)info->buffer, info->size, NCCL_PTR_CUDA,
                                               &handle),
                    ret, fail);
    }
  }

exit:
  if (handle) {
    struct proxyMemHandle* memHandle;
    NCCLCHECK(ncclCalloc(&memHandle, 1));
    memHandle->handle = handle;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  }
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return ncclSuccess;
fail:
  handle = NULL;
  goto exit;
}

static bool netHandleCmp(struct proxyMemHandle* a, struct proxyMemHandle* b) {
  return a->handle == b->handle;
}

static ncclResult_t sendProxyDeregBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, int* done) {
  void* handle;
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);

  if (reqSize != sizeof(void*)) {
    WARN("Invalid NET deregister request size %d, expected %zu", reqSize, sizeof(void*));
    return ncclInternalError;
  }
  memcpy(&handle, reqBuff, sizeof(void*));
  if (handle) {
    struct proxyMemHandle memHandle = {};
    struct proxyMemHandle* deletedHandle;
    memHandle.handle = handle;
    deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, netHandleCmp);
    free(deletedHandle);
  }
  NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, handle));
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t recvProxyDeregBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, int* done) {
  void* handle;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);

  if (reqSize != sizeof(void*)) {
    WARN("Invalid NET deregister request size %d, expected %zu", reqSize, sizeof(void*));
    return ncclInternalError;
  }
  memcpy(&handle, reqBuff, sizeof(void*));
  if (handle) {
    struct proxyMemHandle memHandle = {};
    struct proxyMemHandle* deletedHandle;
    memHandle.handle = handle;
    deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, netHandleCmp);
    free(deletedHandle);
  }
  NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, handle));
  *done = 1;
  return ncclSuccess;
}

struct ncclTransport netTransport = {
  "NET",
  canConnect,
  {sendSetup, sendConnect, sendFree, proxySharedInit, sendProxySetup, sendProxyConnect, sendProxyFree,
   sendProxyProgress, sendProxyRegBuffer, sendProxyDeregBuffer},
  {recvSetup, recvConnect, recvFree, proxySharedInit, recvProxySetup, recvProxyConnect, recvProxyFree,
   recvProxyProgress, recvProxyRegBuffer, recvProxyDeregBuffer}
};
