/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_COMM_H_
#define NCCL_COMM_H_

// #include "transport.h"
#include "p2p.h"
#include "collectives.h"
#include "nccl_tuner.h"
#include "proxy.h"
#include "strongstream.h"
#include "nccl_net.h"
#include "register.h"
#include "graph.h"
#include "nvmlwrap.h"
#include "amdsmi_wrap.h"
#include "profiler.h"
#include "allocator.h"
#include "dev_runtime.h"
#include "sym_kernels.h"
#include "algorithms/gin/gin_all_gather.h"
#include "algorithms/gin/gin_alltoall.h"
#include "algorithms/gin/gin_all_reduce.h"
#include "ce_coll.h"
#include "rma/rma.h"
#include "argcheck.h"
#include "latency_profiler/CollTrace.h"
#include "rccl_common.h"
#include "recorder.h"
#include "algorithms/dda/dda_init_detail.h"
#include "mem_manager.h"
#include "tuning.h"
#include "enqueue/raw_task.h"
#include "enqueue/task_pretuning.h"
#include "enqueue/task_classify.h"
#include "enqueue/task_posttuning.h"
#include "enqueue/mgmt_task_enq.h"

#ifdef ENABLE_ROCSHMEM
#include <rocshmem/rocshmem.hpp>
#endif

#if defined(NCCL_OS_WINDOWS)
#include "gin/gin_host_win_stub.h"
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define HIPRT_CB
#else
#if CUDART_VERSION < 9000
struct cudaLaunchParams {
  void* func;
  dim3 gridDim;
  dim3 blockDim;
  void** args;
  size_t sharedMem;
  cudaStream_t stream;
};
#endif
#endif

#define CACHE_LINE_SIZE 64
#define MEM_ALIGN 4096
#define CUDA_IPC_MIN 2097152UL

// Channels / LL tuning
#define NCCL_LL_THREAD_THRESHOLD 8
#define NCCL_LL128_THREAD_THRESHOLD 8
#define NCCL_SIMPLE_THREAD_THRESHOLD 64

struct ncclSendMem {
  union {
    struct {
      uint64_t head;
      char pad1[CACHE_LINE_SIZE - sizeof(uint64_t)];
      void* ptrExchange;
      uint64_t redOpArgExchange[2];
      char pad2[CACHE_LINE_SIZE - sizeof(void*) - 2 * sizeof(uint64_t)];
      int offsFifo[NCCL_STEPS];
    };
    char pad3[MEM_ALIGN];
  };
};

struct ncclRecvMem {
  union {
    struct {
      uint64_t tail;
      char pad1[CACHE_LINE_SIZE - sizeof(uint64_t)];
      struct ncclConnFifo connFifo[NCCL_STEPS];
      int flush; // For GDRCopy-based flush
    };
    char pad4[MEM_ALIGN];
  };
};

enum helperThreadState {
  ThreadStart,
  ThreadStop
};

#define NCCL_IPC_POOL_SIZE (2 * NCCL_MAX_LOCAL_RANKS * NCCL_MAX_OPS)

struct ncclUserRedOp {
  int freeNext; // -1=allocated, otherwise index of next free entry in array
  ncclDataType_t datatype;
  ncclDevRedOpFull opFull;
};

struct ncclNodeRanks {
  int localRanks;
  int* localRankToRank;
};

struct cliqueInfo {
  int id;
  int size;
  int* ranks;
};

struct ncclDestructor {
  struct ncclDestructor* next;
  void* obj;
  struct ncclComm* comm;
  ncclResult_t (*fn)(struct ncclDestructor* me);
};

struct ncclCommCallback {
  struct ncclCommCallback* next;
  ncclResult_t (*fn)(struct ncclComm* comm, struct ncclCommCallback* cb);
};
struct ncclCommEventCallback {
  struct ncclCommEventCallback* next;
  cudaEvent_t event;
  ncclResult_t (*fn)(struct ncclComm* comm, struct ncclCommEventCallback* cb);
};

struct ncclUncapturedStreamPoolNode {
  cudaStream_t stream;
  struct ncclUncapturedStreamPoolNode* next;
};

struct ncclUncapturedStreamPool {
  struct ncclUncapturedStreamPoolNode* head;
};

ncclResult_t ncclUncapturedStreamPoolAcquire(struct ncclUncapturedStreamPool* pool, cudaStream_t* stream);
ncclResult_t ncclUncapturedStreamPoolDestroy(struct ncclUncapturedStreamPool* pool);

struct ncclSharedResources {
  int refCount;
  struct ncclComm* owner; /* comm which creates this shared res. */
  struct ncclChannelPeer* peers[MAXCHANNELS];
  struct ncclDevChannelPeer* devPeers[MAXCHANNELS];
  /* P2P operation counter, one per channel */
  uint64_t p2pOpCount[MAXCHANNELS];
  /* Collective operation counter */
  uint64_t collOpCount;
  int tpNRanks;
  int tpNLocalRanks;
  int tpNChannels;
  int tpP2pNChannels;
  int tpP2pChunkSize;
  uint64_t magic;

  // top parent rank to localRank translation table
  int* tpRankToLocalRank;
  // Internal streams
  struct ncclStrongStream deviceStream, hostStream;
  int persistentRefs;
  cudaEvent_t launchEvent, scratchEvent;
  struct ncclUncapturedStreamPool uncapturedStreamPool;

  /* proxy related shared res */
  struct ncclProxyState* proxyState;
};

 /**
 * NOTE: This struct contains pointer members. Shallow copies are only intended during early initialization,
 * before these pointers are populated or before ownership/lifetime of the pointed-to resources matters.
 * Do not treat an initialized ncclChannel as generally safe to shallow copy.
 */
struct ncclChannel {
  struct ncclChannelPeer** peers;
  struct ncclDevChannelPeer** devPeers;
  /* devPeer pointer array used for host side access */
  struct ncclDevChannelPeer** devPeersHostPtr;
  struct ncclRing ring;
  int* devRingUserRanks;
  struct ncclTree tree;

  struct ncclTree collnetChain;
  struct ncclDirect collnetDirect;
  struct ncclTree binTree;
  struct ncclNvls nvls;

  int id; // index of this channel
  uint32_t workFifoProduced; // +1 successor of last used work fifo byte

  /* comm split sharable resources */
  struct ncclChannelPeer* collnetPeers;
  struct ncclDevChannelPeer* collnetDevPeers;
  struct ncclChannelPeer* nvlsPeers;
  struct ncclDevChannelPeer* nvlsDevPeers;
};

struct ncclWorkBatchList {
  struct ncclWorkBatchList* next;
  struct ncclDevWorkBatch batch;
};
struct alignas(16) ncclWorkList {
  struct ncclWorkList* next;
  enum ncclDevWorkType workType;
  int size; // Size of struct following this node
  // ncclDevWorkColl, ncclDevWorkColLReg, ncclDevWorkP2p[]...
};

struct ncclCollnetHandleList {
  struct ncclCollnetHandleList* next;
  void* collnetHandle;
  size_t size;
  const void* buffer;
  struct ncclProxyConnector* proxyconn;
};

struct ncclTaskColl {
  struct ncclTaskColl* next;
  ncclFunc_t func;
  void const* sendbuff;
  void* recvbuff;
  void const* acc;
  size_t count;
  int root;
  ncclDataType_t datatype;
  ncclRedOp_t opHost;
  struct ncclDevRedOpFull opDev;
  int chunkSteps, sliceSteps;
  int minChunkPayloadBytes;
  // Computed later:
  size_t trafficBytes;
#ifdef ENABLE_WARP_SPEED
  int32_t nMaxChannels:16;
  bool useWarpSpeed;
#else
  // 16-bit so MAXCHANNELS=256 fits without sign-bit truncation
  // (an 8-bit signed field caps at 127).
  int32_t nMaxChannels:16;
#endif

  size_t* sizes;

  int32_t nWarps:8;
  int32_t algorithm:8, protocol:8, pipeline:8;
  uint32_t isCollnet:1, isNvls:1, isSymLast:1;
  uint32_t devFuncId:29;
  int regBufType;
  uint64_t opCount;
  cudaEvent_t launchCompletionEvent;
  // number of elements in planner->ipcMemQueue associated with this collective
  int nCleanupQueueElts;

  struct ncclDevrWindow* sendWin;
  struct ncclDevrWindow* recvWin;
  ncclSymRegType_t winRegType;
  rcclSymkExtract symkExtract;
  void*
    ddaUserRecvBuff; // user recvbuff (using DDA staging) or NULL otherwise (if recvbuffer is using symmetric windows)
  size_t ddaCopyBackBytes; // bytes to copy scratch -> user recvbuff
  bool useDda; // true if CE is using DDA staging
  bool ceAllReduceFastPath; // direct receive-window path, set during launch preparation
  void** ddaPeerBases; // host-side table of every rank's DDA scratch base pointer
  void* sendMhandle;
  void* recvMhandle;
  void** sendNetHandles;
  void** recvNetHandles;
  void** srecvNetHandles;
  // index for IPC record lookup
  uintptr_t sendbuffOffset;
  uintptr_t recvbuffOffset;
  uintptr_t* sendbuffRmtAddrs;
  uintptr_t* recvbuffRmtAddrs;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef collApiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  // 16-bit so MAXCHANNELS=256 (512 with ENABLE_WARP_SPEED) fits without wrap-to-zero.
  uint16_t nChannels;
  // Inclusive channel range this task ran on; mirrors devWork->channelLo/Hi.
  // uint16_t: ENABLE_WARP_SPEED widens device channelLo/Hi to 16 bits (MAXCHANNELS=512).
  uint16_t channelLo;
  uint16_t channelHi;

  // Per-collective config related members
  bool aggIsolate; // Whether task needs to be isolated from aggregation because of config options.
                   // Config options related to resource and algorithm usually need the isolation.
  int minCTAs;
  int maxCTAs;
  int nvlsCTAs;
  int cgaClusterSize;
  // Resolved algorithm selection, captured at append time for the same reason.
  rcclTuningMask algMask; // Set bit == algorithm allowed by the filter; empty == automatic (no filter)
  int forceAlgSelection; // 1 (default) == error on unsatisfiable selection; 0 == fall back to automatic
  int CTAPolicy;  // resolved effective CTAPolicy for this task
  // Per-call profiler annotation (0 == untagged), resolved at task-append time and
  // delivered verbatim to profiler plugins.
  uint64_t profilerTag;
};

struct ncclTaskBcast {
  struct ncclTaskBcast* next;
  ncclFunc_t func;
  void* recvbuff;
  const void* sendbuff;
  size_t count;
  ncclDataType_t datatype;
  int root;
  int ringDepth;

  // what computes after...
  int32_t algorithm:8, protocol:8;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef collApiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
  uint64_t profilerTag; // Per-call profiler annotation (0 == untagged)
};

struct ncclTaskP2p {
  struct ncclTaskP2p* next;
  ncclFunc_t func;
  ncclFunc_t collAPI;
  void* buff;
  size_t count;
  ncclDataType_t datatype;
  int root;
  size_t bytes;
  uint64_t opCount;
  bool allowUB;
  int maxCTAs;
  int collOpCount; // Zero for explicit P2P; otherwise identifies the originating collective.
  cudaEvent_t launchCompletionEvent;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef p2pApiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
  uint64_t profilerTag; // Per-call profiler annotation (0 == untagged)
  // Per-direction channels used by this task; read by the profiler to emit and
  // advertise KernelCh per direction (StartTaskEvents / PostPlanWork).
  uint64_t channelMask;
  // Shared by both tasks of an addP2pToPlan() pair; 0 = unassigned.
  uint16_t p2pPairId;
};

struct ncclTaskRma {
  struct ncclTaskRma* next;
  ncclFunc_t func;
  int ctx;
  size_t count;
  ncclDataType_t datatype;
  size_t bytes;

  void const* srcBuff;
  size_t srcWinOffset;
  struct ncclDevrWindow* srcWinHost;

  int peer;
  size_t peerWinOffset;
  struct ncclDevrWindow* peerWinHost;

  // Signal operations
  ncclSignalMode_t signalMode;
  int signalIdx;

  // WaitSignal operations
  int* peers;
  int* nsignals;
  int* signalIdxs;
  int npeers;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef rmaApiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
};

struct ncclKernelPlan {
  // A kernel plan is also a callback that reclaims itself. Hence this must
  // be the first member.
  struct ncclCommCallback reclaimer;

  struct ncclComm* comm;
  struct ncclKernelPlan* next;

  bool persistent; // aka captured in a graph
  bool isHostCbEnq;
  bool isSymColl;
  bool isCeColl;
  bool isRma;
#ifdef ENABLE_WARP_SPEED
  bool warpSpeedPlan;
#endif
  enum ncclDevWorkStorageType workStorageType;
  bool kernelSpecialized;
  int kernelDynSmem; // only for symmetric kernels
  void* kernelFn;
  union {
    struct ncclDevKernelArgs* kernelArgs;
    void* kernelSymArgs;
    struct ncclCeCollArgs* ceCollArgs;
    struct ncclRmaArgs* rmaArgs;
  };
  size_t kernelArgsSize;
  struct channelMasks channelMask;
  bool hasProxyOps; // does any channel have a non-empty proxyOpQueue
  // Any task with ncclProfileKernelCh; gates the captured host callback.
  bool hasProfilerOps;
  // Source of ncclTaskP2p::p2pPairId; incremented per addP2pToPlan() call.
  uint16_t p2pPairCounter;
  int threadPerBlock;
  int cgaClusterSize;  // per-launch CGA cluster size; defaults to comm->config.cgaClusterSize
  cudaEvent_t launchCompletionEvent;

  int collOpCount; // Number of collectives in this plan.
  int nWorkBatches; // Number of work batches.
  int nTasksBcast; // Number of bcast tasks in this plan.
  size_t workBytes; // Sum size of all work (in the fifo) in bytes.
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> workQueue;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next> cleanupQueue;
  void* workBufPersistent;

  struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> p2pTaskQueue;
  struct ncclIntruQueue<struct ncclTaskBcast, &ncclTaskBcast::next> bcastTaskQueue;
  struct ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next> rmaTaskQueueProxy;
  struct ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next> rmaTaskQueueCe;
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collTaskQueue;
  struct ncclIntruQueue<struct ncclProxyOp, &ncclProxyOp::enqNext> proxyOpQueue;

  // Profiler plugin
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef kernelLaunchEventHandle;
  struct ncclProfilerEventRef groupEventHandle;
};

////////////////////////////////////////////////////////////////////////////////
// Roughly sorts ncclTaskColl's by their size descending. This structure is
// self-referential, meaning that pointers it contains internally may point
// into the structure itself. This means that it is NOT memcpy-moveable:

struct ncclTaskCollSorter {
  static constexpr int UnitLog2 = 10; // 1K
  static constexpr size_t UnitSize = 1 << UnitLog2;
  static constexpr int MaxLog2 = 30; // 1GB
  static constexpr size_t MaxSize = 1ull << MaxLog2;
  // Number of bins between powers of 2. For 4 bins, the worst case out-of-order
  // relative magnitude is (5/4)-1 = 25%
  static constexpr int BitsPerPow2 = 2;
  static constexpr int BinsPerPow2 = 1 << BitsPerPow2;
  static constexpr int BinCount = 1 + (MaxLog2 - UnitLog2) * BinsPerPow2;

  struct ncclTaskColl* head;
  struct ncclTaskColl* tail;
  // Least bin such that it and all above are empty.
  int binEdge;
  // Pointer to the pointer to this bin's head node which is either the
  // previous node's `next` field or `head`.
  struct ncclTaskColl** bins[BinCount];
};

inline void ncclTaskCollSorterInsert(struct ncclTaskCollSorter* me, struct ncclTaskColl* x, size_t size) {
  constexpr int UnitLog2 = ncclTaskCollSorter::UnitLog2;
  constexpr size_t MaxSize = ncclTaskCollSorter::MaxSize;
  constexpr int BitsPerPow2 = ncclTaskCollSorter::BitsPerPow2;
  constexpr int BinCount = ncclTaskCollSorter::BinCount;
  // Value is bounded by MaxSize>>UnitLog2 which fits in uint32_t
  int bin = u32fpEncode(static_cast<uint32_t>(std::min(MaxSize, size) >> UnitLog2), BitsPerPow2);
  bin = BinCount - 1 - bin; // descending bin

  if (me->bins[bin] == nullptr) {
    if (me->binEdge <= bin) {
      me->binEdge = bin + 1;
      me->bins[bin] = me->tail ? &me->tail->next : &me->head;
      me->tail = x;
    } else {
      // Find successor non-empty bin after this one.
      int succ = bin + 1;
      while (me->bins[succ] == nullptr) succ++;
      // What was our successor's head's previous is now our head's previous.
      me->bins[bin] = me->bins[succ];
      // The first node we insert is our tail, so that becomes our successor's
      // head's new previous.
      me->bins[succ] = &x->next;
    }
  }
  // Push a new head for this bin.
  x->next = *me->bins[bin];
  *me->bins[bin] = x;
}

inline bool ncclTaskCollSorterEmpty(struct ncclTaskCollSorter* me) {
  return me->head == nullptr;
}

// Reset sorter and return sorted linked list of its coll tasks.
inline struct ncclTaskColl* ncclTaskCollSorterDequeueAll(struct ncclTaskCollSorter* me) {
  struct ncclTaskColl* head = me->head;
  if (head != nullptr) memset(me, 0, sizeof(*me));
  return head;
}

////////////////////////////////////////////////////////////////////////////////

struct ncclCudaStreamList {
  struct ncclCudaStreamList* next;
  cudaStream_t stream;
};

struct ncclKernelPlanner {
  //////////////////////////////////////////////////////////////////////////////
  // State for accumulating tasks between ncclGroupStart/End()
  //////////////////////////////////////////////////////////////////////////////

  struct Peer {
    bool sendSeen, recvSeen;
    bool sendCeSeen, recvCeSeen;
    struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> sendQueue;
    struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> recvQueue;
    struct ncclIntruQueue<struct ncclTaskBcast, &ncclTaskBcast::next> bcastQueue;
  };
  struct ncclTaskCollSorter collSorter;
  struct Peer* peers /*[nRanks]*/;
  int nTasksColl, nTasksP2p, nTasksBcast, nTasksRma;
  int nTasksP2pSend, nTasksP2pRecv;
  int p2pCollOpCount;
  bool p2pCollNeedsIsolation;
  struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> p2pCollTaskQueue;
  int nCollConfigLaunchCompletionEvents; // Original event-bearing collective requests in this group.

  struct {
    int minBcastPeer; /* initialized to INT_MAX */
    int maxBcastPeer; /* initialized to INT_MIN */
    int BcastPeers; /* initialized to 0 */
  } bcast_info;

  bool persistent;
  // The list of user streams aggregated over all tasks present.
  struct ncclCudaStreamList* streams;
  // Keep track of the number of user streams
  int numStreams;
  // The most recent user stream. Ignored if streams==nullptr
  cudaStream_t streamRecent;
  // The graph capturing all user streams or invalid if none. Thus we restrict the
  // user that all streams must be captured in the same graph or not captured
  // at all. Technically we could probably relax this, but that would mean
  // collecting a different `ncclTasks` per graph and one for non-graph.
  struct ncclCudaGraph capturingGraph;

  //////////////////////////////////////////////////////////////////////////////
  // Lists of tasks to be assembled into plans.
  //////////////////////////////////////////////////////////////////////////////

  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collTaskQueue;
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collCeTaskQueue;
  struct ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next>* rmaTaskQueues; // Per-context queue for RMA tasks
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collSymTaskQueue;
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> collWorkQueue;
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> tmpCollWorkQueue;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next> collCleanupQueue;

  //////////////////////////////////////////////////////////////////////////////
  // State for building current (Work-In-Progress) plan:
  //////////////////////////////////////////////////////////////////////////////

  struct WipPlan {
    struct Channel {
      struct {
        int workBytes; // Sum size of work metadata referenced by this batch.
        int nP2ps; // Number of p2p works in this batch
        int nBcasts; // Number of bcast works in this batch
        int p2pEpoch;
        int p2pRounds[NCCL_MAX_DEV_WORK_P2P_PER_BATCH]; // which rounds are present in this batch.
        bool batchP2P; // whether this batch is eligible for batching multiple p2p operations.
      } wipBatch; // work-in-progress batch which will be next tail of workBatchQueue
      int nWorkBatchesP2p; // number of p2p batches for this channel.
      int nWorkBatchesBcast; // number of bcast batches for this channel.
      struct ncclIntruQueue<struct ncclWorkBatchList, &ncclWorkBatchList::next> workBatchQueue;
      struct ncclIntruQueue<struct ncclProxyOp, &ncclProxyOp::enqNext> proxyOpQueue;
    } channels[MAXCHANNELS];
    // Only channels [0, nChannelsUsed) can be non-zero: writers go through rcclWipPlanChannel().
    int nChannelsUsed;
  } wipPlan;

  //////////////////////////////////////////////////////////////////////////////
  // State for launching built plans:
  //////////////////////////////////////////////////////////////////////////////

  // List of kernel plans built form tasks.
  struct ncclIntruQueue<struct ncclKernelPlan, &ncclKernelPlan::next> planQueue;
  // First of the unlaunched kernels in `planQueue`
  struct ncclKernelPlan* unlaunchedPlansHead;
};

// Channel of the plan being built, for writing.
inline ncclKernelPlanner::WipPlan::Channel* rcclWipPlanChannel(struct ncclKernelPlanner* planner, int channelId) {
  if (planner->wipPlan.nChannelsUsed <= channelId) planner->wipPlan.nChannelsUsed = channelId + 1;
  return &planner->wipPlan.channels[channelId];
}

// Zero the plan being built: the channels written since the last reset.
inline void rcclWipPlanReset(struct ncclKernelPlanner* planner) {
  memset(planner->wipPlan.channels, 0, planner->wipPlan.nChannelsUsed * sizeof(planner->wipPlan.channels[0]));
  planner->wipPlan.nChannelsUsed = 0;
}

// Zero the planner, same result as a memset of the whole struct.
inline void rcclPlannerReset(struct ncclKernelPlanner* planner) {
  char* const wipBegin = (char*)&planner->wipPlan;
  char* const wipEnd = (char*)(&planner->wipPlan + 1);
  memset(planner, 0, wipBegin - (char*)planner);
  rcclWipPlanReset(planner);
  memset(wipEnd, 0, (char*)(planner + 1) - wipEnd);
}

#define NCCL_MAGIC 0x0280028002800280 // Nickel atomic number is 28.

#define RCCL_MAX_PEER_ACCESS_LIST 16

struct ncclPeerInfo {
  int rank;
  int cudaDev;
  int nvmlDev;
  int gdrSupport;
  bool hasFineGrain;
  // Whether this process can export a P2P buffer to another process (see ncclTopoCheckP2p).
  bool hasIpcExport;
  // Peer access (hipDeviceCanAccessPeer) of this rank's GPU to the other visible GPUs; a VM with passed-through GPUs
  // has none. Bus IDs of the GPUs it can't reach, or, when peerAccessListsReachable (more of those than fit), of the
  // ones it can; GPUs not listed then count as unreachable. -1: neither fits, treat every other GPU as unreachable.
  int nPeerAccessBusIds;
  bool peerAccessListsReachable;
  int64_t peerAccessBusIds[RCCL_MAX_PEER_ACCESS_LIST];
  uint32_t rasDiagGeneration; // Rank 0 identifies each requested init-time report in the peer allgather.
  uint64_t hostHash;
  uint64_t pidHash;
  dev_t shmDev;
  int64_t busId;
  cudaUUID_t gpuUuid;
  struct ncclComm* comm;
  int cudaCompCap;
  size_t totalGlobalMem;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  amdsmiFabricDeviceInfo fabricInfo;
#else
  // MNNVL support
  nvmlGpuFabricInfoV_t fabricInfo;
#endif
  int cuMemSupport;
  int version;
  // Peer capability flags exchanged via bootstrapAllGather (v2.30 upstream
  // addition). Upstream keeps ncclPeerInfo in transport.h; RCCL keeps it here,
  // so these are appended at the same tail position. Consumed in
  // ncclCommInitRankFunc to derive globalGinSupport / globalRmaProxySupport.
  ncclGinType_t supportedGinType;
  bool crossNicSupport;
  bool rmaPluginAvailable;
  bool cuMemGdrSupport;
  int mloPart; // MLOPart partition index, or -1 if not an MLOPart GPU
  // NCCL 2.31 additions, appended at the same tail position for the same reason.
  int fabricHandleSupport;
  int gpuCftSupport;
  uint32_t supportedGinTypeBitMask;
  // NCCL 2.32 additions, appended at the tail for the same reason.
  int cudaDriverVersion;
  bool gpuCftMulticastSupport;
  bool gpuCftCountedSupport;
  uint32_t gitVersionHash;
  // [RCCL] The rcclTuningPartition this rank asks for (RCCL_TUNING_PARTITION_MODE). The comm
  // uses DPX only when every rank asks for it.
  int tuningPartition;
  // [RCCL] This rank can use RCCL_IB_GDR_FLUSH_FLAG, and so can the parent it shares resources with, if any; the
  // comm uses it only when every rank can.
  bool ibGdrFlushFlag;
  // [RCCL] Collective and send/recv LL128 buffer sizes of the proxy this rank shares with its parent, 0 if it shares
  // none. Every rank of the comm adopts them (computeBuffSizes). Append later fields after these.
  int sharedLl128BuffSize;
  int sharedP2pLl128BuffSize;
  // NCCL 2.32.6 additions, appended at the tail in upstream order.
  int rmaRankStride;
  bool cuMemHostSupport;
  uint32_t cftUnicastCliqueId;
  uint32_t cftMulticastCliqueId;
};

static inline bool rcclListsNoPeerAccess(const struct ncclPeerInfo* info, int64_t busId) {
  if (info->nPeerAccessBusIds < 0) return true;
  // Bounded: rcclP2pBlocked reads a peer's info before the version check rejects one from another build.
  const int n = info->nPeerAccessBusIds < RCCL_MAX_PEER_ACCESS_LIST ? info->nPeerAccessBusIds : RCCL_MAX_PEER_ACCESS_LIST;
  bool listed = false;
  for (int i = 0; i < n && !listed; i++) listed = info->peerAccessBusIds[i] == busId;
  return listed != info->peerAccessListsReachable;
}

// RCCL: whether either of two GPUs on one host reports no peer access to the other.
static inline bool rcclNoPeerAccess(const struct ncclPeerInfo* a, const struct ncclPeerInfo* b) {
  return a->busId != b->busId && (rcclListsNoPeerAccess(a, b->busId) || rcclListsNoPeerAccess(b, a->busId));
}

// RCCL: whether ncclTopoCheckP2p refuses P2P between two ranks of one host (same hostHash and shmDev) for peer access
// or IPC export.
static inline bool rcclP2pPairBlocked(const struct ncclPeerInfo* a, const struct ncclPeerInfo* b) {
  return rcclNoPeerAccess(a, b) || (a->pidHash != b->pidHash && (!a->hasIpcExport || !b->hasIpcExport));
}

typedef enum ncclGroupTaskType {
  ncclGroupTaskTypeCollective = 0,
  ncclGroupTaskTypeSymRegister = 1,
  ncclGroupTaskTypeRawTask = 2,
  ncclGroupTaskTypeMgmtTask = 3,
  ncclGroupTaskTypeNum = 4,
} ncclGroupTaskType_t;

struct ncclCommSymTeams;
class ncclIpcMemHandler;
class ncclFabricMemHandler;

// [RCCL] One sub-range of the DDA scratch. On the fabric path every rank's region
// sits at the same offset in that rank's scratch allocation.
struct ncclDdaScratchRegion {
  void* self;       // this rank's region base; nullptr when bytes == 0
  size_t bytes;     // usable bytes; 0 disables every tier that uses the region
  void* peersDev;   // device void*[nRanks]: every rank's region base; nullptr when bytes == 0
  void** peersHost; // host copy of peersDev; nullptr when bytes == 0
};

// NCCL_CHECK_MODE=DEBUG_LOCAL/DEBUG_GLOBAL
// ncclCheckModeDebugLocal : check the input args/pointers locally, it replaces ncclParamCheckPointers()
// ncclCheckModeDebugGlobal : check the input args globally such as symmetric buffer check, etc.
typedef enum ncclCheckMode {
  ncclCheckModeDefault = 0,
  ncclCheckModeDebugLocal = 1,
  ncclCheckModeDebugGlobal = 2,
} ncclCheckMode_t;

struct rcclHostHier;

struct ncclComm {
  uint64_t startMagic;
  struct ncclMemoryStack memPermanent, memScoped;
  // List of destructors to run when comm is destructed
  struct ncclDestructor* destructorHead;

  struct ncclCudaContext* context;
  struct ncclSharedResources* sharedRes;
  /* map to top parent ranks. */
  int* topParentRanks;
  int* topParentLocalRanks;
  struct ncclChannel channels[MAXCHANNELS];
  struct ncclPeerInfo* peerInfo;
  struct ncclTopoSystem* topo;
  struct ncclProxyConnector* gproxyConn;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next> legacyRegCleanupQueue;
  bool peerInfoValid;
  bool rasRegistered; // Local RAS registration succeeded for this communicator.
  // Init diagnostics state and steady_clock deadlines are protected by rasDiagInitMutex.
  bool rasInitDiagReceived;
  bool rasInitDiagFinished; // The response was sent, or rank 0 finished writing its report.
  int64_t rasInitDiagDeliveryDeadline;
  int64_t rasInitDiagDeadline; // steady_clock ticks, or zero when no wait is armed.
  int minNetCount; // Minimum number of network devices local to a rank
  float minLocalNetBw; // Minimum total network bandwidth local to a GPU
  float minNetBw; // Minimum bw of any network device local to a rank
  int maxDevsPerNic; // Maximum number of physical devices in any merged network device

  ncclNet_t* ncclNet;
  void* netContext;
  void* rmaContext;
  int netPluginIndex;
  int rmaPluginIndex;
  int ncclNetVer;
  ncclNetDeviceType netDeviceType;
  ncclCollNet_t* ncclCollNet;
  void* collNetContext;
  void* bootstrap;
  bool isGrow; // true if this comm is created via ncclCommGrow

  // DDA. The scratch buffer and peer-pointer table below are shared by both the
  // IPC path (ncclDdaIpcCommInit) and the fabric/VMM path (ncclDdaFabricCommInit);
  // only one path is active per comm. On the fabric path they describe only the
  // Simple region of the scratch allocation, which CE-scratch shares; LL and LL128
  // have their own regions (ddaRegion*). The handler and barrier-state pointers are path-specific.
  ncclIpcMemHandler* ddaIpcMemHandler; /* IPC path only */
  ncclFabricMemHandler* ddaFabricMemHandler; /* fabric path only */
  void* ddaScratch;
  size_t ddaScratchBytes;
  void* ddaPeerPtrsDev;
  // Per-protocol scratch regions of the fabric path, owned there. Empty on the IPC path, which runs no LL or LL128
  // tier.
  struct ncclDdaScratchRegion ddaRegionLL;
  struct ncclDdaScratchRegion ddaRegionLL128;
  // The single VMM allocation holding every fabric region; freed at teardown.
  void* ddaFabricScratchBase;
  size_t ddaFabricScratchTotalBytes;
  nccl_dda_detail::DdaIpcBarrierState* ddaIpcBarrierState; /* IPC path only */
  nccl_dda_detail::DdaFabricBarrierState* ddaFabricBarrierState; /* fabric path only */
  int ddaFabricMaxBlocks;
  // Consecutive ranks per physical device for the hierarchical fabric AllGather (2 in DPX); 0 when the comm does not
  // split into two or more equal per-device groups.
  int ddaHierScaleIn;
  // True when ddaScratch is VMM (cuMem) backed (fabric path); selects the
  // matching deallocator at teardown.
  bool ddaScratchIsVmm;
  // Device-resident per-block epoch cells for the LL-protocol DDA collectives,
  uint32_t* ddaLLEpochDev;
  int ddaLLEpochLen;
  // [RCCL] Set by ncclCommShrink(NCCL_SHRINK_ABORT). An abort can leave ranks with
  // different LL epochs and unconsumed barrier mailbox slots, so DDA must not
  // run on this comm again until that state is resynchronized.
  bool ddaDisabledAfterAbort;

  // Standalone gfx1151 DIRECT_A2A receive staging. Each rank owns one
  // contiguous slot per peer; grouped P2P fills the slots before local reduce.
  // Unsafe to run two AllReduce calls concurrently on the same communicator
  // across different streams (no serialization).
  void* directA2aScratch;
  size_t directA2aScratchBytes;
  // Agreed by every rank at CommInit (rcclDirectA2aAgree), so all ranks take the same path for a call.
  size_t directA2aMaxBytes;
  size_t directA2aOneShotBytes;
  bool directA2aGraph;

  // Bitmasks for ncclTransportP2pSetup
  struct channelMasks* connectSend;
  struct channelMasks* connectRecv;
  struct ncclTopoGraph graphs[NCCL_NUM_ALGORITHMS];
  int maxTreePattern;
  bool initAlgoChannels[NCCL_NUM_ALGORITHMS];
  bool runtimeConn; // if dynamic connection is supported
  bool directMode; // if any process manages more than one local rank
  int cuMemSupport;

  uint64_t
    magic; // Magic number for all network communication. Not a security key -- only goal is to detect mismatches.

  uint64_t commHash;
  int rank; // my rank in the communicator
  int nRanks; // number of GPUs in communicator
  int cudaDev; // my cuda device index
  int nvmlDev; // my nvml device index
  int compCap; // compute capability of the GPU
  int minCompCap, maxCompCap; // min/max compute capability in the communicator
  int64_t busId; // my PCI bus ID in int format
  bool sideStreamAcquired; // whether this comm holds a side-stream scope ref
  int sideStreamPriority;  // priority key of the side stream this comm acquired
  bool fabricTelemetryAcquired; // whether this comm holds a fabric telemetry session ref
  ncclAffinity cpuAffinity; // CPU affinity of the GPU
  int WarpSize;
  int cudaArch; // matches __CUDA_ARCH__ of device
  int maxSharedMemOptin; // cudaDevAttrMaxSharedMemoryPerBlockOptin for cudaDev
  int minDriverVersion; // min CUDA driver version
  bool cuMemGdrSupport;  // global cuMem GDR support

  int cpuArch; // architecture - As defined in src/include/graph.h, e.g. x86/arm/ppc/mixed
  int cpuVendor; // vendor - As defined in src/include/graph.h

  int node;
  int nNodes;
  int rcclUseOneSlice; // RCCL: true if this comm is using one slice per primitive
  int cheapPostSendFenceOff; // RCCL: true if cheap post-send fence is disabled
#if ENABLE_TDM_SIMPLE
  int tdmSimpleEnable; // RCCL: route copy-shaped SIMPLE slices through the TDM mover
  int tdmSimpleReduceEnable; // RCCL: route reduction-shaped SIMPLE slices through the TDM mover
#endif
#if ENABLE_TDM_PRIM_LL128
  int tdmLl128Enable; // RCCL: route LL128 user-buffer legs through the async-to-LDS engine
#endif
  int localRank;
  int localRanks;
  int maxLocalRanks;
  int minLocalRanks;
  int* rankToNode;
  int* rankToLocalRank;
  int* localRankToRank;
  // localRanks and localRanktoRank for all nodes
  struct ncclNodeRanks* nodeRanks;

  // Hierarchical AG sub-communicators
  struct ncclComm* hierarchicalIntraComm;
  struct ncclComm* hierarchicalInterComm;
  bool hierarchicalCommsInitialized;
  // Set at init when a hierarchical collective is enabled and the topology permits
  // it; cleared if building the sub-communicators fails. Eligible but not yet
  // initialized means RCCL_HIERARCHICAL_LAZY_INIT deferred them.
  bool hierarchicalEligible;
  // Eligible AllGathers seen while the deferred setup is pending.
  uint64_t hierarchicalLazyCalls;

  // Hierarchical temporary buffer
  // Both hierarchical AG and RS use the same temp buffer,
  // so running them concurrently on same communicator across two streams is unsafe
  void* hierarchicalTempBuffer;

  // Host-hierarchical collectives (hier_host.h). hostHier is allocated when the
  // host layout is first probed and holds the child comms once they are built.
  struct rcclHostHier* hostHier;
  int hostHierState; // rcclHostHierState
  // Held by setCommAbortFlags while it uses the child comms, possibly on another thread, and while the children are
  // unlinked before their release, so a child is never freed under it (rcclHostHierLock).
  int hostHierLock;

  // Force PAT algorithm for this communicator
  bool forcePatEnable;

  // PAT ReduceScatter and AllGather share one connection set; must match on every rank
  bool patSharedQps;

  // MNNVL: Multi-Node NVLink
  int MNNVL; // true when MNNVL is available
  struct cliqueInfo clique; // Our MNNVL clique information
  int cliqueRank; // Our rank within the MNNVL clique
  int contiguousRanksPerHost; // Number contiguous ranks per host. INT_MAX if non-uniform.

  // NVL Domain info
  ncclNvlDomainInfo_v5_t nvlDomainInfo;

  ncclCheckMode_t checkMode;
  bool dmaBufSupport;
  // RCCL: multi-segment registration is on and the comm's net / RMA plugin registers one MR per physical segment.
  bool rcclMultiSegNet;
  bool rcclMultiSegRma;
  bool ccEnable;

  // Counter for tracking CUDA launches (P2P and collectives included)
  uint64_t opCount;
  // Collective operation counter
  uint64_t collOpCount;

  // Channels for collectives
  int nChannels; // connection nChannels
  int collChannels; // enqueue nChannels
  int nvlsChannels; // enqueue nChannels
  int nvlsTreeMaxChunkSize;

  // all nvls heads stored to check if we can splitShare
  int nvlsHeads[MAXCHANNELS];
  // Channels (per peer) for p2p
  int p2pnChannels;
  int p2pnChannelsPerPeer;
  int p2pChannelShiftSize;
  int p2pSchedGroupSize;
  int p2pMaxPeers;
  // A2A NET peer envelope derived from the P2P channel schedule.
  int p2pA2aMinPeers;
  int p2pA2aMaxPeers;

  // Should this comm allocate LL buffers for network P2P connections?
  bool allocP2pNetLLBuffers;

  // Buffer sizes
  int buffSizes[NCCL_NUM_PROTOCOLS];
  // LL128 buffer for send/recv; smaller than buffSizes[NCCL_PROTO_LL128] when collectives use a scaled-up one.
  int p2pLl128BuffSize;
  int p2pChunkSize;
  int nvlsChunkSize;

  // Cross-clique P2P: when true, use global rank for IPC buffer indexing
  bool p2pCrossClique;
  // NVL Domain size: number of ranks in the same NVLink domain (same clusterUuid)
  int nvlDomainSize;

  // Tuner values
  ncclTunerConstants_t tunerConstants;
  ssize_t threadThresholds[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  float latencies[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  float bandwidths[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  int maxThreads[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  uint64_t minMaxLLRange[RCCL_TUNABLE_COLLS][NCCL_NUM_PROTOCOLS - 1][RCCL_PROTOCOL_ENTRY_SIZE];
  uint64_t minMaxChannelThresholds
    [RCCL_TUNABLE_COLLS][RCCL_CHANNELS_TUNABLE_ENTRIES]
    [3]; // for each collective, set for 5 channel-counts: 32,40,48,56,64, the two values for min/max size-threshold
  struct ncclTuningContext_t tuningContext;

  // Per-arch DDA/CE dispatch thresholds -- populated at comm init from rcclGetArchThresholds().
  // NULL on architectures without a dedicated threshold table (falls back to env-var params).
  const struct rcclArchThresholds* archThresholds;
  // Every rank can use RCCL_IB_GDR_FLUSH_FLAG, so net receives use it and tuning may assume it.
  bool ibGdrFlushFlag;

  /* This attribute can indicate the states of communicators and return code of
   * asynchronous NCCL operations. */
  ncclResult_t asyncResult;

  // Flag to ask NCCL kernels to abort
  uint32_t* abortFlag;
  uint32_t* abortFlagDev;
  int* abortFlagRefCount;
  uint32_t* childAbortFlag;
  uint32_t* childAbortFlagDev;
  uint32_t destroyFlag;
  uint32_t revokedFlag;

  // Flags for enable P2P NET
  uint32_t p2pNet;
  uint32_t useIntraNet;
  bool hasFineGrain;
  // RCCL: ranks of one host that can't use P2P with each other (rcclP2pPairBlocked): their GPUs have no peer access,
  // or they are in different processes and one can't export P2P buffers. p2pBlocked: some such pair. p2pAllBlocked:
  // every pair of ranks on a host is one. Same for every rank; read through rcclP2pOffSomewhere / rcclP2pOff.
  bool p2pBlocked;
  bool p2pAllBlocked;

  // Device side of the communicator (for cudaFree's)
  struct ncclKernelComm* devComm; // actually = &ncclKernelCommAndChannels::comm

  uint32_t workArgsBytes; // max size of kernel args
  uint32_t workFifoBytes; // size of workFifoBuf, power of 2
  void* workFifoBuf;
  void* workFifoBufDev;
  void* workFifoBufGdrHandle;

  // Monotonic number of bytes (mod 1<<32) sent to fifo.
  uint32_t workFifoProduced;
  uint32_t workFifoProducedLastRecorded;
  uint32_t workFifoConsumed;

  // Intra-process sync
  struct ncclComm* intraComm0; // leader of intra-process comms (self possible)
  struct ncclComm* intraNext; // next of intra-process comms, intraComm0 is head
  int intraRank;
  int intraRanks;
  uint32_t intraBarrierPhase;
  char intraPad1[64 - sizeof(uint64_t)];
  uint64_t intraBarrierCounter; // only used if this is intraComm0
  char intraPad2[64 - sizeof(uint64_t)];
  uint64_t intraBarrierGate; // only used if this is intraComm0

  struct ncclProxyState* proxyState;
  int proxyRefCountOld; /* store proxy post-atomic-sub refcount */
  // Whether this communicator uses collNet
  bool isOneRPN;
  uint8_t collNetSupportMatrix[4 /*sum,prod,max,min*/][ncclNumTypes];
  int* collNetHeads;
  int collNetHeadsNum;
  int collNetChainSupport;
  // Node-major rank order with transport heads first on each node.
  int* denseToUserRank;
  /* sharable collNet proxy progress resource. */
  struct ncclCollNetSharedRes* collNetSharedRes;

  // NVLink SHARP (NVLS) support
  int nvlsSupport; // NVLS multicast capability, including device runtime use. NCCL_NVLS_ENABLE can override.
  int nvlsRegSupport; // host NVLS user-buffer registration supported
  /* sharable NVLS resource. */
  struct ncclNvlsSharedRes* nvlsResources;

  // pools backed by comm->memPermanent
  struct ncclMemoryPool memPool_ncclTaskBcast;
  struct ncclMemoryPool memPool_ncclTaskColl;
  struct ncclMemoryPool memPool_ncclTaskP2p;
  struct ncclMemoryPool memPool_ncclTaskRma;
  struct ncclMemoryPool memPool_ncclRawTask;
  struct ncclMemoryPool memPool_ncclProxyOp;
  struct ncclMemoryPool memPool_ncclKernelPlan;

  // Next comm in this thread's active ncclGroup[Start|End](). Holds "0x1" when
  // this comm is not yet in a group.
  struct ncclComm* groupNext[ncclGroupTaskTypeNum];
  // Subset of those in groupNext list. Holds 0x1 if not needing preconnect.
  struct ncclComm* preconnectNext;
  int localPersistentRefs;
  int persistentPlanRefsLock;
  struct ncclPersistentPlanRef* persistentPlanRefs;
  struct P2pSchedulePair {
    int sendRank;
    int recvRank;
  }* p2pSchedule;

  struct ncclKernelPlanner planner;
  struct ncclRawTaskQueue rawTaskQueue;
  struct ncclClassifiedTaskQueues classifiedTaskQueues;
  // Queue of management tasks (comm init/destroy/finalize/etc.) enqueued for this
  // comm during a ncclGroup[Start|End]() scope.
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> mgmtTaskQueue;
  bool simulationMode;
  void* ringTasks; // An array of nRanks pointers used in ring sorting rooted collectives (bcast)

  cudaMemPool_t memPool;
  // Queue of events and associated callbacks for cleaning up asynchronous work.
  // Using this is preferable to using CUDA host callbacks because host callbacks
  // won't allow the work following the callback to run until the callback completes,
  // which comes at expense to perf.
  struct ncclIntruQueue<struct ncclCommEventCallback, &ncclCommEventCallback::next> eventCallbackQueue;

  // user-created reduction ops
  int userRedOpCapacity, userRedOpFreeHead;
  ncclUserRedOp* userRedOps;

  // Queue of things for the main thread to do
  int reclaimSteps;
  struct ncclIntruQueueMpsc<struct ncclCommCallback, &ncclCommCallback::next> callbackQueue;

  hipEvent_t doneEvent;
  // Opaque tag identifying the last launch stream, for stream-change detection only; 0 means
  // no launch yet, which keeps "launched on the default stream" distinguishable. Not a
  // hipStream_t: the app may destroy that stream while the comm lives on and HIP gives no
  // notification, so this is compared, never passed to a HIP API.
  //
  // If the handle is recycled onto a new stream, tag equality deliberately skips the wait:
  // hipStreamDestroy defers reuse until the stream's work completes, so a matching tag
  // implies the prior kernel already finished.
  uintptr_t lastStreamTag;
  // The event the addon collective's last kernel carries as its stopEvent, in place of a standalone
  // record. Non-null only between rcclAddonLaunchBegin, which sets it to doneEvent, and
  // rcclTakeAddonStopEvent, which hands it out.
  hipEvent_t addonStopEvent;
  latency_profiler::CollTrace* ctrace;

#ifdef ENABLE_WARP_SPEED
  int warpSpeedChannelMultiplier;
#endif
#ifdef ENABLE_FAULT_INJECTION
  uint64_t faults;
#endif

  ncclConfig_t config;
  bool allRanksBlocking;
  // [RCCL] fp8 widened ReduceScatter (rcclFp8WidenedReduceScatter in collectives.cc). The two limits come from
  // RCCL_FP8_RS_WIDEN_MIN_RANKS and RCCL_FP8_RS_WIDEN_SCRATCH_MB, agreed across ranks at init so that every rank
  // makes the same widen and chunking decisions. An opted-in comm allocates the scratch at init (see
  // rcclFp8RsWidenScratch); fp8RsWidenScratchBytes is this rank's size, at least the agreed fp8RsWidenScratchMax.
  int64_t fp8RsWidenMinRanks;    // 0: widening off
  bool fp8RsWidenTwoLevel;       // two-level path allowed (see rcclFp8RsWidenTwoLevelAllowed), same on every rank
  size_t fp8RsWidenScratchMax;  // bytes
  void* fp8RsWidenScratch;
  size_t fp8RsWidenScratchBytes;
  // initState is to more conveniently reclaim resources when errors happen.
  ncclResult_t initState;
  // flag to indicate if ncclCommFinalize() is called
  bool finalizeCalled;
  // shared structures for finalization
  int finalizeRankCnt;

  // group job to support multi-thread FT
  struct ncclGroupJob* groupJob;

  // Flag indicating if this communicator shares resources with parent or children
  bool shareResources;

  // Tuning plugin
  int tunerPluginLoaded;
  ncclTuner_t* tuner;
  void* tunerContext;

  // Profiler plugin
  void* profilerContext;
  // Host-side collective sequence counters maintained by profiler support and
  // also used by RAS; they are independent of GPU completed-work counters.
  uint64_t seqNumber[NCCL_NUM_FUNCTIONS];
  struct ncclProfilerCommState profiler;

  // RAS GPU-resident counters support
  // Pinned host mirror of the NCCL progress counters.
  struct ncclProgressCountersBlock* hostCountersBlock;
  // Device counters written by kernels.
  struct ncclProgressCountersBlock* deviceCountersBlock;
  // CPU/GPU timer offset cached per device.
  int64_t gpuTimerOffsetNs;
  // Intrusive link in the per-device progress-counter registration list.
  struct ncclComm* nextProgressRegistration;

  // RMA state
  struct ncclRmaState rmaState;
  struct ncclIntruQueue<struct ncclRmaCeInitTask, &ncclRmaCeInitTask::next> rmaCeInitTaskQueue;

  // GIN state
  struct ncclGinState ginState;

  // Debug check
  struct ncclIntruQueue<struct ncclArgsInfo, &ncclArgsInfo::next> argsInfoQueue;

  // CE Collective
  struct ncclCeColl ceColl;
  struct ncclIntruQueue<struct ncclCeInitTask, &ncclCeInitTask::next> ceInitTaskQueue;

  // buffer registration cache
  struct ncclRegCache regCache;
  int isAllNvlink;
  bool isAllDirectP2p; // Subject to NCCL_P2P_LEVEL (for local ranks only).
  bool isAllCudaP2p; // Raw CUDA capability (for local ranks only).
  bool isAllDirectNvlink; // All GPUs are directly connected to each other through NVLink.
  bool spansTrays;        // [RCCL] Across UALink trays, table has an AllGather TDM window: AG symk runs only in it.
  int symmetricSupport;
  int gpuCftSupport;
  bool gpuCftMulticastSupport;
  bool gpuCftCountedSupport;
  bool useNetPXN;
  bool useGdr;
  bool hasMloPart; // if mlopart is used
  bool hasMultiRankNvml; // if multiple ranks are using the NVML device
  bool isMultiRankGpu; // if multiple ranks are sharing the same GPU (bus id) on a node
  ncclGinConnectionType_t globalGinSupport;
  bool globalRmaProxySupport;
  bool hostRmaSupport;

  int rmaBaseStride;      // determined by NIC
  uint32_t rmaBaseStride_rcp32; // idivRcp32(rmaBaseStride) for idivFast32 on the proxy hot path
  int rmaUserCtxStride;   // determined by NVLD/user environment variable

  int childCount;

  struct ncclDevrState devrState; // The symmetric runtime state
  struct ncclSymkState symkState; // The symmetric kernels state (built on previous)
  struct ncclGinAllGatherState ginAllGatherState; // GIN-SDMA allgather state (private devComm)
  struct ncclGinA2AState ginA2AState; // GIN-SDMA alltoall state (private devComm)
  struct ncclGinAllReduceState ginAllReduceState; // GIN-SDMA AllReduce state (private devComm)

  struct ncclMemManager* memManager; // Memory manager
  struct ncclIntruQueue<struct ncclMemManagerTask, &ncclMemManagerTask::next> suspendTaskQueue;
  struct ncclIntruQueue<struct ncclMemManagerTask, &ncclMemManagerTask::next> resumeTaskQueue;

  // unroll factor for comm [RCCL]
  int unroll;
  // custom collective [RCCL]
  bool enableCustColl;
  int
    pxnDisable; // per-comm PXN-disable cache: RCCL_VALUE_UNSET uninit, RCCL_VALUE_INVALID = arch/env override, otherwise 0/1
  int p2pNetChunkSize; // per-comm P2P NET chunk size cache: RCCL_VALUE_UNSET uninit
  // gfx name from hipDeviceProp_t [RCCL] , Memory resource owned by comm allocated in ncclCommInitRankFunc
  char* archName;
  // multiProcessorCount from hipDeviceProp_t [RCCL]
  int cuCount;
  // [RCCL] Host mirrors of device side NCCL_LL128_LINEELEMS / NCCL_LL128_DATAELEMS
  int ll128LineElems;
  int ll128DataElems;
  // [RCCL] Host mirror of device side NCCL_LL128_SHMEM_ELEMS_PER_THREAD
  int ll128ShmemElemsPerThread;

#ifdef ENABLE_ROCSHMEM
  // circular ring buffer in rocshmem symmetric heap
  void* sourceRshmem;
  void* destRshmem;

  rocshmem::rocshmem_team_t team_reduce_world_dup;
  int enableRocshmem;
  int rocshmemThreshold;
  int numSymBuf;
  int symId;
  size_t bufThreshold;
#endif

  // Added for AlltoAllv
  void* localSizes;
  void* gatheredSizes;

  // Direct Reduce Scatter [RCCL]
  bool enableDirectReduceScatter;
  // Temporary Buffer [RCCL]
  void* tempBuff;

  // Heap-allocated per comm (kDdaNranks for IPC, nRanks for fabric), not a fixed
  // array -- fabric's larger nRanks used to overflow a fixed kDdaNranks array here.
  void** ddaPeerPtrsHost;

  uint64_t endMagic;
};

// RCCL: no ranks of a host use P2P with each other, as with NCCL_P2P_DISABLE. gfx110x/gfx120x then generate their
// own rings and skip the P2P channel policy.
inline bool rcclP2pOff(const struct ncclComm* comm) {
  return ncclParamP2pDisable() || comm->p2pAllBlocked;
}

// RCCL: some ranks of a host don't use P2P with each other. gfx120x then uses Simple.
inline bool rcclP2pOffSomewhere(const struct ncclComm* comm) {
  return ncclParamP2pDisable() || comm->p2pBlocked;
}

inline bool ncclNvlsTransportEnabled(const struct ncclComm* comm) {
  return comm->nvlsSupport && !(comm->config.nvlsHostMode & ncclNvlsHostModeDisableTransport);
}

inline bool ncclNvlsSymmetricMultimemEnabled(const struct ncclComm* comm) {
  return comm->nvlsSupport && !(comm->config.nvlsHostMode & ncclNvlsHostModeDisableSymmetricMultimem);
}

static_assert(offsetof(struct ncclComm, startMagic) == 0, "startMagic must be the first field of ncclComm");
static_assert(offsetof(struct ncclComm, endMagic) == sizeof(struct ncclComm) - sizeof(uint64_t),
              "endMagic must be the last field of ncclComm");

enum ncclLaunchMode {
  ncclLaunchModeInvalid = 0,
  ncclLaunchModeParallel,
  ncclLaunchModeGroup
};
extern enum ncclLaunchMode ncclParamLaunchMode;

void ncclCommPushFree(struct ncclComm* comm, void* buf);
void ncclCommPushCudaFree(struct ncclComm* comm, void* buf);
void ncclCommPushCudaHostFree(struct ncclComm* comm, void* buf);
void ncclCommPushCudaGdrFree(struct ncclComm* comm, void* handle);

inline ncclResult_t ncclCommPollCallbacks(struct ncclComm* comm, bool waitSome) {
  ncclResult_t result = ncclSuccess;
  struct ncclCommCallback* cb = ncclIntruQueueMpscDequeueAll(&comm->callbackQueue, waitSome);
  while (cb != nullptr) {
    struct ncclCommCallback* next = cb->next;
    ncclResult_t res1 = cb->fn(comm, cb); // may reclaim memory of cb
    if (res1 != ncclSuccess) result = res1;
    cb = next;
  }
  NCCLCHECK(result);
  return ncclSuccess;
}

enum ncclPersistentPlanRefState {
  ncclPersistentPlanRefLive = 0,
  ncclPersistentPlanRefReleased = 1,
  ncclPersistentPlanRefOrphaned = 2,
};

struct ncclPersistentPlanRef {
  struct ncclPersistentPlanRef* next;
  struct ncclComm* comm;
  struct ncclKernelPlan* planHead;
  int state;
  int refCount;
};

inline void ncclPersistentPlanRefDrop(struct ncclPersistentPlanRef* ref) {
  if (ncclAtomicRefCountDecrement(&ref->refCount) == 0) free(ref);
}

inline void ncclPersistentPlanRefsLock(struct ncclComm* comm) {
  while (COMPILER_ATOMIC_EXCHANGE(&comm->persistentPlanRefsLock, 1, std::memory_order_acquire) != 0) {}
}

inline void ncclPersistentPlanRefsUnlock(struct ncclComm* comm) {
  COMPILER_ATOMIC_STORE(&comm->persistentPlanRefsLock, 0, std::memory_order_release);
}

inline void rcclHostHierLock(struct ncclComm* comm) {
  while (COMPILER_ATOMIC_EXCHANGE(&comm->hostHierLock, 1, std::memory_order_acquire) != 0) {}
}

inline void rcclHostHierUnlock(struct ncclComm* comm) {
  COMPILER_ATOMIC_STORE(&comm->hostHierLock, 0, std::memory_order_release);
}

inline ncclResult_t ncclCommOrphanPersistentPlans(struct ncclComm* comm) {
  ncclPersistentPlanRefsLock(comm);
  for (struct ncclPersistentPlanRef* ref = comm->persistentPlanRefs; ref != nullptr; ref = ref->next) {
    int expected;
    do {
      expected = ncclPersistentPlanRefLive;
    } while (!COMPILER_ATOMIC_COMPARE_EXCHANGE(&ref->state, &expected, (int)ncclPersistentPlanRefOrphaned,
                                               std::memory_order_acq_rel, std::memory_order_acquire) &&
             expected == ncclPersistentPlanRefLive);
  }
  ncclPersistentPlanRefsUnlock(comm);
  return ncclSuccess;
}

inline void ncclCommDropPersistentPlanRefs(struct ncclComm* comm) {
  ncclPersistentPlanRefsLock(comm);
  struct ncclPersistentPlanRef* ref = comm->persistentPlanRefs;
  comm->persistentPlanRefs = nullptr;
  ncclPersistentPlanRefsUnlock(comm);
  while (ref != nullptr) {
    struct ncclPersistentPlanRef* next = ref->next;
    ncclPersistentPlanRefDrop(ref);
    ref = next;
  }
}

inline int ncclCommNMaxChannels(struct ncclComm* comm, int isCollNet, int isNvls) {
  if (isCollNet && isNvls) return std::min(comm->nChannels, comm->nvlsChannels);
  if (isCollNet /* &&!isNvls */) return comm->nChannels;
  if (/* !isCollNet&& */ isNvls) return comm->nvlsChannels;
  /*if ( !isCollNet&& !isNvls)*/ return comm->nChannels;
}

inline ncclResult_t ncclCommPollEventCallbacks(struct ncclComm* comm, bool waitSome) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  while (true) {
    struct ncclCommEventCallback* cb = ncclIntruQueueHead(&comm->eventCallbackQueue);
    if (cb == nullptr) break;
    cudaError_t ok;
    if (waitSome) {
      ok = cudaEventSynchronize(cb->event);
      waitSome = false;
    } else {
      ok = cudaEventQuery(cb->event);
      if (ok == cudaErrorNotReady) break;
    }
    ncclIntruQueueDequeue(&comm->eventCallbackQueue);
    if (ok == cudaSuccess) {
      NCCLCHECKGOTO(cb->fn(comm, cb), result, finish);
    } else {
      CUDACHECKGOTO(ok, result, finish);
    }
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  return ncclSuccess;
}

inline void ncclCommIntraBarrierIn(struct ncclComm* comm, uint32_t x) {
  int phase = comm->intraBarrierPhase;
  if (comm->intraRanks == 1) {
    // Release everyone (just me).
    comm->intraBarrierGate = (uint64_t(x) << 32) | (phase ^ 1);
  } else {
    struct ncclComm* comm0 = comm->intraComm0;
    uint64_t count =
      COMPILER_ATOMIC_ADD_FETCH(&comm0->intraBarrierCounter, (uint64_t(x) << 32) + 1, std::memory_order_release);
    if (uint32_t(count) == uint32_t(comm->intraRanks)) {
      // Reset.
      COMPILER_ATOMIC_STORE(&comm0->intraBarrierCounter, 0ULL, std::memory_order_relaxed);
      // Release everyone.
      COMPILER_ATOMIC_STORE(&comm0->intraBarrierGate, (count >> 32 << 32) | (phase ^ 1), std::memory_order_release);
    }
  }
}

// returns sum of x values contributed to ncclCommIntraBarrierIn(comm, x)
inline uint32_t ncclCommIntraBarrierOut(struct ncclComm* comm) {
  struct ncclComm* comm0 = comm->intraComm0;
  comm->intraBarrierPhase ^= 1;
  uint32_t phase = comm->intraBarrierPhase;
  uint64_t gate = COMPILER_ATOMIC_LOAD(&comm0->intraBarrierGate, std::memory_order_relaxed);
  if ((gate & 1) != phase) {
    uint64_t t0 = clockNano();
    do {
      // Spin vigorously for first 5us.
      if (clockNano() - t0 >= 5 * 1000) std::this_thread::yield();
      gate = COMPILER_ATOMIC_LOAD(&comm0->intraBarrierGate, std::memory_order_relaxed);
    } while ((gate & 1) != phase);
  }
  if (comm->intraRanks != 1) std::atomic_thread_fence(std::memory_order_acquire);
  return gate >> 32;
}

// Scrambles the bits of non-builtin values of ncclRedOp_t according to the
// communicator memory address. Used to catch bugs so that integer handles
// associated with this communicator won't collide with handles of other
// communicatrs. This function is its own inverse.
static inline ncclRedOp_t ncclUserRedOpMangle(ncclComm* comm, ncclRedOp_t op) {
  // Preserve the built-in values.
  if (int(op) < int(ncclNumOps)) return op;
  uint64_t h = reinterpret_cast<uint64_t>(comm);
  h ^= h >> 32;
  h *= 0x9e3779b97f4a7c13u; // Knuth's 64-bit magical hash constant
  h >>= 32; // h is now an excellent 32-bit hash of the comm pointer
  h &= int(ncclMaxRedOp); // ncclMaxRedOp is a power of 2 minus 1
  int op1 = int(h) ^ int(op);
  // Since builtin values are preserved, we also have to preserve their preimage.
  return op1 < int(ncclNumOps) ? op : ncclRedOp_t(op1);
}

// Returns the stop event for the collective's last stream operation. The result is nullptr while
// capturing, and after an earlier launch in the same collective has taken it. Only the launch that
// ends the collective may call this: rcclAddonLaunchEnd reads the cleared field as "a kernel will
// record it" and skips the standalone record.
static inline hipEvent_t rcclTakeAddonStopEvent(struct ncclComm* comm) {
  hipEvent_t stopEvent = comm->addonStopEvent;
  comm->addonStopEvent = nullptr;
  return stopEvent;
}

ncclResult_t ncclCommEnsureReady(ncclComm_t comm);
ncclResult_t ncclCommSetAsyncError(ncclComm_t comm, ncclResult_t nextState);
ncclResult_t ncclComputeBuffSizes(struct ncclComm* comm);
ncclResult_t ncclParseCommConfig(ncclComm_t comm, ncclConfig_t* config);

// Process-wide NCCL_CTA_POLICY env override, or NCCL_CONFIG_UNDEF_INT when unset/invalid.
int ncclGetEnvCtaPolicy();

#endif
