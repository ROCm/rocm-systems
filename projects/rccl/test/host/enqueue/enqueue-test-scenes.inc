/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Scenes and helpers shared by more than one enqueue-test.d/ file. Included into
// enqueue-test.cc's translation unit before every enqueue-test.d/*.inc; see README.md.

namespace {
constexpr ssize_t kBatch = sizeof(struct ncclDevWorkBatch);
ncclKernelPlanBudget MakeBudget(ssize_t in, ssize_t out) {
  ncclKernelPlanBudget b{};
  b.inArgsBytes = in;
  b.outArgsBytes = out;
  return b;
}
}  // namespace

namespace {
// LOAD-BEARING, twice over:
//  1. The protocol loop at :2534 reads `comm->topo->type` for the LL128 XGMI
//     gate, so comm->topo may not be null -- a zero-initialised ncclComm
//     segfaults there rather than failing an assertion.
//  2. ncclTopoSystem is far too large to hold by value in a test fixture: a
//     stack instance overflows and crashes inside the CONSTRUCTOR, before any
//     production code runs. Both it and ncclComm are heap-allocated here.
struct CostComm {
  std::unique_ptr<ncclTopoSystem> topoStorage{new ncclTopoSystem{}};
  std::unique_ptr<ncclComm> commStorage{new ncclComm{}};
  CostComm(int nRanks = 8, int nNodes = 1) {
    ncclComm& comm = *commStorage;
    comm.nRanks = nRanks;
    comm.nNodes = nNodes;
    comm.maxLocalRanks = 8;
    comm.localRanks = 8;
    // XGMI_ALL set: the LL128 gate at :2535 passes, so LL128 cells are filled
    // like every other protocol. Tests that care about the gate clear it.
    topoStorage->type = RCCL_TOPO_XGMI_ALL;
    comm.topo = topoStorage.get();
  }
  ncclComm* get() { return commStorage.get(); }
  ncclTopoSystem& topo() { return *topoStorage; }
};

// A table wrapper that starts fully IGNOREd, like production's initCollCostTable.
struct CostTable {
  float t[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  CostTable() { initCollCostTable((float**)t); }
  float** ptr() { return (float**)t; }
  bool written(int a, int p) const { return t[a][p] != NCCL_ALGO_PROTO_IGNORE; }
  int countWritten() const {
    int n = 0;
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; ++a) {
      for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p) {
        if (t[a][p] != NCCL_ALGO_PROTO_IGNORE) {
          ++n;
        }
      }
    }
    return n;
  }
};

// A general row's mask bit, for the per-call algSelection cases.
constexpr rcclTuningMask GeneralBit(int a, int p) {
  return rcclTuningMask::bit(a * NCCL_NUM_PROTOCOLS + p);
}

ncclTaskColl CostTask(ncclFunc_t f, ncclDataType_t dt = ncclFloat32,
                      ncclDevRedOp_t devOp = ncclDevSum) {
  ncclTaskColl t{};
  t.func = f;
  t.datatype = dt;
  t.opDev.op = devOp;
  // Match the nccl.h.in default (1), so a case relying on 0 has to say so.
  t.forceAlgSelection = 1;
  return t;
}

// Scripts every (algo, proto) pair to a fixed cost, so "was this cell reached?"
// is answerable.
void ScriptAllTimes(float cost) {
  g_topoGetAlgoTime = [cost](struct ncclComm*, int, int, int, size_t, int, float* time) {
    if (time) *time = cost;
    return ncclSuccess;
  };
}
}  // namespace

namespace {
// One place that stamps a topology's single GPU node with an arch string. Every
// fixture that needs one sets the same pair of fields, and a copy that forgets the
// count leaves the gcn string unreachable rather than failing.
void SetSingleGpuArch(ncclTopoSystem* topo, const char* gcn) {
  topo->nodes[GPU].count = 1;
  auto& gpu = topo->nodes[GPU].nodes[0].gpu;
  static_assert(sizeof(gpu.gcn) == GCN_ARCH_NAME_LEN);
  std::memset(gpu.gcn, 0, sizeof(gpu.gcn));
  size_t const length = std::strlen(gcn);
  EXPECT_LT(length, sizeof(gpu.gcn)) << "topology gcn must be normalized before storage";
  if (length < sizeof(gpu.gcn)) std::memcpy(gpu.gcn, gcn, length + 1);
}
}  // namespace

namespace {
// topoGetAlgoInfo needs slightly more comm state than updateCollCostTable: it
// reads archName for the arch-specific overrides and the maxThreads table when
// it converts an algorithm choice into a warp count.
struct AlgoInfoComm {
  // Holds a CostComm for the comm/topo pair, the rank counts and the XGMI_ALL
  // stamp; adds only what topoGetAlgoInfo needs beyond updateCollCostTable.
  //
  // NOT parameterised, deliberately, even though topoGetAlgoInfo reads nRanks and
  // nNodes. CostComm hardcodes maxLocalRanks and localRanks to 8 regardless of
  // nRanks (:1387-1392), so CostComm(64, 8) would describe 64 ranks over 8 nodes
  // with 8 local ranks and one GPU node -- a comm that cannot exist. Exposing a
  // pair of parameters that produce an incoherent fixture is worse than the fixed
  // 8/1 here. Varying either one needs CostComm to derive the local counts first,
  // and that changes what the existing CostComm tests cover (e.g. :1582).
  CostComm base{8, 1};
  AlgoInfoComm() {
    ncclComm* comm = base.get();
    comm->WarpSize = 32;
    SetSingleGpuArch(&base.topo(), "gfx942");
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; ++a) {
      for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p) {
        comm->maxThreads[a][p] = 256;
      }
    }
  }
  ncclComm* get() { return base.get(); }
};
}  // namespace

namespace {
// ncclGroupSimulateEnd estimatedTime: scripts one (algo, proto) cell of the cost model.
constexpr float kChosenModelUs = 25.0f;

void ScriptCellTime(int algo, int proto, float chosen, float other) {
  g_topoGetAlgoTime = [=](struct ncclComm*, int, int a, int p, size_t, int, float* time) {
    if (time) *time = (a == algo && p == proto) ? chosen : other;
    return ncclSuccess;
  };
}
}  // namespace

namespace {
// One param setter for every enqueue test: three GetImplicitOrder tests used to
// re-roll this same lambda with a different key, which risks the copies drifting
// on the `deft` fallback.
void SetParam(const char* key, int64_t v) {
  std::string k(key);
  g_loadParam = [k, v](const char* env, int64_t deft) {
    return std::strcmp(env, k.c_str()) == 0 ? v : deft;
  };
}
}  // namespace

namespace {
// ncclComm is far too large for the stack (see CostComm), and memScoped needs
// real backing memory for ncclMemoryStackAlloc.
struct BatchPlanComm {
  std::unique_ptr<ncclComm> comm{new ncclComm{}};
  std::unique_ptr<ncclKernelPlan> plan{new ncclKernelPlan{}};
  BatchPlanComm(int nNodes = 1, int cudaArch = 942) {
    comm->nNodes = nNodes;
    comm->cudaArch = cudaArch;
    ncclMemoryStackConstruct(&comm->memScoped);
    // memPermanent is load-bearing, not decorative: addProxyOpIfNeeded allocates
    // its queued copy from memPool_ncclProxyOp against &comm->memPermanent. A
    // value-initialised stack has bumper == end == 0, so allocate() falls through
    // to allocateSpilled and mallocs a 64 KiB hunk -- and because topFrame.hunk is
    // null it is never linked into the frame chain, so nothing can reclaim it.
    ncclMemoryStackConstruct(&comm->memPermanent);
  }
  ~BatchPlanComm() {
    ncclMemoryStackDestruct(&comm->memScoped);
    ncclMemoryStackDestruct(&comm->memPermanent);
  }
  ncclComm* c() { return comm.get(); }
  ncclKernelPlan* p() { return plan.get(); }
  ncclKernelPlanner::WipPlan::Channel* chan(int id = 0) {
    return &comm->planner.wipPlan.channels[id];
  }
  // Number of batch nodes currently queued on a channel.
  int queueLength(int id = 0) {
    int n = 0;
    for (auto* node = chan(id)->workBatchQueue.head; node != nullptr; node = node->next) ++n;
    return n;
  }
  ncclDevWorkBatch* tailBatch(int id = 0) {
    auto* t = chan(id)->workBatchQueue.tail;
    return t ? &t->batch : nullptr;
  }
};
}  // namespace

namespace {
void InstallSendRecvDevFuncIds() {
  auto key = [](int reg) -> uint64_t {
    return (uint64_t(ncclFuncSendRecv & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
           (uint64_t(reg & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT);
  };
  ncclDevFuncNameToId[key(0)] = 100;  // legacy LL kernel
  ncclDevFuncNameToId[key(1)] = 101;  // LL128 kernel
}
}  // namespace

namespace {
// addProxyOpIfNeeded enqueues to the op's CHANNEL queue
// (comm->planner.wipPlan.channels[op->channelId].proxyOpQueue) -- NOT to
// plan->proxyOpQueue. finishPlan is what later merges the channel queues into
// the plan. Looking in the wrong queue makes every one of these read "empty".
ncclProxyOp* ChannelProxyHead(BatchPlanComm& bp, int channelId) {
  return ncclIntruQueueHead(&bp.chan(channelId)->proxyOpQueue);
}
bool ChannelProxyEmpty(BatchPlanComm& bp, int channelId) {
  return ncclIntruQueueEmpty(&bp.chan(channelId)->proxyOpQueue);
}
}  // namespace

namespace {
// Minimal comm that satisfies collTaskAppend without entering the Broadcast /
// AllGatherV branch and without GPU allocation.
struct CollTaskComm {
  std::unique_ptr<ncclComm> storage{new ncclComm{}};
  CollTaskComm() {
    storage->nRanks = 4;
    ncclMemoryStackConstruct(&storage->memScoped);
    // memPermanent is load-bearing, not decorative; see BatchPlanComm for why.
    ncclMemoryStackConstruct(&storage->memPermanent);
  }
  ~CollTaskComm() {
    ncclMemoryStackDestruct(&storage->memScoped);
    ncclMemoryStackDestruct(&storage->memPermanent);
  }
  ncclComm* get() { return storage.get(); }
};
}  // namespace

namespace {
// A comm that passes CommCheck + ncclCommEnsureReady. The real argcheck.cc is
// compiled in as an oracle, so these fields must genuinely satisfy it.
struct RedOpComm {
  std::unique_ptr<ncclComm> storage{new ncclComm{}};
  RedOpComm() {
    ncclComm& c = *storage;
    // CommCheck validates startMagic AND endMagic -- the sentinels bracketing
    // the struct, not a single `magic` field.
    c.startMagic = NCCL_MAGIC;
    c.endMagic = NCCL_MAGIC;
    c.rank = 0;
    c.nRanks = 8;
    c.userRedOps = nullptr;
    c.userRedOpCapacity = 0;
    c.userRedOpFreeHead = 0;
    c.initState = ncclSuccess;
    c.finalizeCalled = 0;
  }
  ~RedOpComm() { delete[] storage->userRedOps; }
  ncclComm* get() { return storage.get(); }
};
// Widened direct P2P (RCCL_P2P_DIRECT_MAX_CHANNELS); used by p2p-add-to-plan.inc and p2p-schedule.inc.
// Rank 0 of 4 on one host, 64 channels per peer out of 256, widening to 128. In round 3 it sends
// to rank 3 and receives from rank 1; the widened tile of that round (channels 128-255) overlaps
// its per-peer tile (channels 192-255).
struct WidenedP2pScene {
  static constexpr int kRanks = 4;
  static constexpr int kChannelsPerPeer = 64;
  static constexpr int kP2pChannels = kRanks * kChannelsPerPeer;
  static constexpr int kWideChannels = 128;
  static constexpr int kRound = 3;
  static constexpr int kSendRank = kRound;
  static constexpr int kRecvRank = (kRanks - kRound) % kRanks;

  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/942};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclComm::P2pSchedulePair> rounds = std::vector<ncclComm::P2pSchedulePair>(kRanks);
  std::vector<ncclKernelPlanner::Peer> plannerPeers = std::vector<ncclKernelPlanner::Peer>(kRanks);
  std::vector<ncclChannelPeer> channelPeers = std::vector<ncclChannelPeer>(kRanks);
  std::vector<ncclChannelPeer*> peerSlots = std::vector<ncclChannelPeer*>(kRanks);
  std::vector<ncclChannelPeer> perChannelPeers;
  std::vector<ncclChannelPeer*> perChannelSlots;
  std::vector<ncclPeerInfo> peerInfo = std::vector<ncclPeerInfo>(kRanks);
  std::vector<channelMasks> connectSend = std::vector<channelMasks>(kRanks * NCCL_MAX_CONNS);
  std::vector<channelMasks> connectRecv = std::vector<channelMasks>(kRanks * NCCL_MAX_CONNS);
  ncclTaskP2p send{};
  ncclTaskP2p recv{};
  char sendBuf[8]{};
  char recvBuf[8]{};
  WidenedP2pScene(ncclFunc_t sendApi, ssize_t sendBytes, ncclFunc_t recvApi, ssize_t recvBytes) {
    InstallSendRecvDevFuncIds();
    SetParam("RCCL_P2P_DIRECT_MAX_CHANNELS", kWideChannels);
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = kRanks;
    c->p2pnChannels = kP2pChannels;
    c->p2pnChannelsPerPeer = kChannelsPerPeer;
    c->p2pChannelShiftSize = 0;
    c->p2pChunkSize = 512 << 10;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 4 << 20;
    c->workArgsBytes = sizeof(ncclDevKernelArgs) + kP2pChannels * sizeof(ncclDevWorkBatch);
    SetSingleGpuArch(topo.get(), "gfx942");
    c->topo = topo.get();
    for (int r = 0; r < kRanks; ++r) {
      rounds[r].sendRank = r;
      rounds[r].recvRank = (kRanks - r) % kRanks;
      channelPeers[r].send[1].transportComm = &p2pTransport.send;
      channelPeers[r].recv[1].transportComm = &p2pTransport.recv;
      peerSlots[r] = &channelPeers[r];
    }
    c->p2pSchedule = rounds.data();
    c->planner.peers = plannerPeers.data();
    c->peerInfo = peerInfo.data();
    c->connectSend = connectSend.data();
    c->connectRecv = connectRecv.data();
    for (int type = 0; type < ncclGroupTaskTypeNum; ++type)
      c->groupNext[type] = reinterpret_cast<ncclComm*>(NCCL_COMM_GROUP_INVALID);
    for (int ch = 0; ch < kP2pChannels; ++ch) c->channels[ch].peers = peerSlots.data();

    send.func = ncclFuncSend;
    send.collAPI = sendApi;
    send.root = kSendRank;
    send.bytes = sendBytes;
    send.buff = sendBuf;
    send.maxCTAs = MAXCHANNELS;
    recv.func = ncclFuncRecv;
    recv.collAPI = recvApi;
    recv.root = kRecvRank;
    recv.bytes = recvBytes;
    recv.buff = recvBuf;
    recv.maxCTAs = MAXCHANNELS;
  }
  ~WidenedP2pScene() {
    for (int type = 0; type < ncclGroupTaskTypeNum; ++type) ncclGroupCommHead[type] = nullptr;
  }

  // Every channel shares channelPeers by default, so one connector edit applies to all of them.
  // Preconnect marks connectors per channel (hasSeen), so p2pTaskAppend needs distinct ones.
  void usePerChannelConnectors() {
    perChannelPeers.assign(size_t(kP2pChannels) * kRanks, ncclChannelPeer{});
    perChannelSlots.resize(size_t(kP2pChannels) * kRanks);
    for (int ch = 0; ch < kP2pChannels; ++ch) {
      for (int r = 0; r < kRanks; ++r) {
        ncclChannelPeer& peer = perChannelPeers[size_t(ch) * kRanks + r];
        peer.send[1].transportComm = &p2pTransport.send;
        peer.recv[1].transportComm = &p2pTransport.recv;
        perChannelSlots[size_t(ch) * kRanks + r] = &peer;
      }
      bp.c()->channels[ch].peers = &perChannelSlots[size_t(ch) * kRanks];
    }
  }

  ncclResult_t append(ncclFunc_t func, int peer, size_t bytes) {
    ncclInfo info{};
    info.comm = bp.c();
    info.coll = func;
    info.op = ncclSum;
    info.datatype = ncclInt8;
    info.count = bytes;
    info.chunkSteps = 1;
    info.sliceSteps = 1;
    info.decision.algo = NCCL_ALGO_UNDEF;
    info.recvbuff = func == ncclFuncSend ? static_cast<void*>(sendBuf) : static_cast<void*>(recvBuf);
    info.root = peer;
    return p2pTaskAppend(bp.c(), &info, func, func, info.recvbuff, info.count, info.datatype, peer, /*allowUB=*/true);
  }

  ncclResult_t add(bool* recvFirst = nullptr) {
    struct ncclTaskP2p* tasks[2] = {&recv, &send};
    return addP2pToPlan(bp.c(), bp.p(), /*nChannelsMin=*/kChannelsPerPeer, /*nChannelsMax=*/kChannelsPerPeer, kRound,
                        kSendRank, sendBuf, send.bytes, kRecvRank, recvBuf, recv.bytes, /*sendOpCount=*/0,
                        /*recvOpCount=*/0, tasks, MAXCHANNELS, recvFirst);
  }

  ncclResult_t schedule(ssize_t inArgsBytes) {
    ncclComm* c = bp.c();
    ncclIntruQueueEnqueue(&plannerPeers[kSendRank].sendQueue, &send);
    ncclIntruQueueEnqueue(&plannerPeers[kRecvRank].recvQueue, &recv);
    c->planner.nTasksP2p = 2;
    c->planner.nTasksP2pSend = 1;
    c->planner.nTasksP2pRecv = 1;
    ncclKernelPlanBudget budget = MakeBudget(inArgsBytes, /*out=*/ssize_t(1) << 30);
    int epoch = 0, round = 0;
    return scheduleP2pTasksToPlan(c, &epoch, &round, bp.p(), &budget);
  }

  std::vector<ncclDevWorkP2p*> works() {
    std::vector<ncclDevWorkP2p*> out;
    for (auto* node = bp.p()->workQueue.head; node != nullptr; node = node->next) {
      if (node->workType == ncclDevWorkTypeP2p) out.push_back(reinterpret_cast<ncclDevWorkP2p*>(node + 1));
    }
    return out;
  }
};

}  // namespace

namespace {
struct BatchComm {
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::unique_ptr<ncclComm> comm{new ncclComm{}};
  BatchComm(int nNodes, const char* gcn) {
    comm->nNodes = nNodes;
    comm->topo = topo.get();
    SetSingleGpuArch(topo.get(), gcn);
  }
  ncclComm* get() { return comm.get(); }
};

void SetBatchParam(int64_t v) { SetParam("RCCL_P2P_BATCH_ENABLE", v); }
}  // namespace
