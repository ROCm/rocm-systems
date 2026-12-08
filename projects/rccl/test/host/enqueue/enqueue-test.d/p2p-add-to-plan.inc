/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// addP2pToPlan: per-arch p2p protocol selection, CE routing and LL thresholds.
// Included into enqueue-test.cc's translation unit; see README.md.

// ===========================================================================
// addP2pToPlan (enqueue.cc:1334) -- gfx1250 SendRecv protocol selection.
// GPU SendRecvTests skip off gfx1250, so host CI never reached this planner.
// These tests fake cudaArch=1250 / nRanks=4 and inspect the emitted
// ncclDevWorkP2p plus the kernel funcId (LL vs LL128).
// ===========================================================================

#if !defined(ENABLE_LL128)
#error "rccl-UnitTestsMicroEnqueue must compile ENABLE_LL128 so addP2pToPlan's gfx1250 window is in this binary"
#endif

namespace {

struct Gfx1250AddP2pScene {
  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/1250};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclChannelPeer> peers;
  std::vector<ncclChannelPeer*> peerSlots;
  std::array<ncclPeerInfo, 4> peerInfo{};
  char llBuf[8]{};
  char ll128Buf[8]{};
  char sendMem[8]{};
  char recvMem[8]{};
  ncclTaskP2p recvTask{};
  ncclTaskP2p sendTask{};

  Gfx1250AddP2pScene(int nChannels = 4, int channelsPerPeer = 1) {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = 4;
    c->nNodes = 1;
    c->cudaArch = 1250;
    c->isAllDirectP2p = true;
    c->isAllCudaP2p = true;
    c->peerInfo = peerInfo.data();
    for (auto& peer : peerInfo) {
      peer.hostHash = 1;
      peer.hasFineGrain = true;
    }
    c->p2pnChannels = nChannels;
    c->p2pnChannelsPerPeer = channelsPerPeer;
    c->p2pChannelShiftSize = 0;
    c->p2pChunkSize = 128 << 10;
    c->ll128LineElems = 16;
    c->ll128DataElems = 15;
    c->buffSizes[NCCL_PROTO_LL] = 1 << 20;
    c->buffSizes[NCCL_PROTO_LL128] = 1 << 20;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 1 << 20;
    c->p2pLl128BuffSize = c->buffSizes[NCCL_PROTO_LL128];
    SetSingleGpuArch(topo.get(), "gfx1250");
    topo->ll128Enabled = true;
    c->topo = topo.get();

    peers.resize(nChannels * c->nRanks);
    peerSlots.resize(nChannels * c->nRanks);
    for (int ch = 0; ch < nChannels; ++ch) {
      for (int rank = 0; rank < c->nRanks; ++rank) {
        int slot = ch * c->nRanks + rank;
        peerSlots[slot] = &peers[slot];
        for (int ci = 0; ci < NCCL_MAX_CONNS; ++ci) {
          peers[slot].send[ci].conn.buffs[NCCL_PROTO_LL] = llBuf;
          peers[slot].send[ci].conn.buffs[NCCL_PROTO_LL128] = ll128Buf;
          peers[slot].recv[ci].conn.buffs[NCCL_PROTO_LL] = llBuf;
          peers[slot].recv[ci].conn.buffs[NCCL_PROTO_LL128] = ll128Buf;
        }
      }
      c->channels[ch].peers = &peerSlots[ch * c->nRanks];
    }

    recvTask.collAPI = ncclFuncRecv;
    recvTask.func = ncclFuncRecv;
    recvTask.root = 1;
    sendTask.collAPI = ncclFuncSend;
    sendTask.func = ncclFuncSend;
    sendTask.root = 1;
  }

  ncclResult_t add(ssize_t sendBytes, ssize_t recvBytes) {
    struct ncclTaskP2p* tasks[2] = {&recvTask, &sendTask};
    int channelsPerPeer = bp.c()->p2pnChannelsPerPeer;
    return addP2pToPlan(bp.c(), bp.p(), /*nChannelsMin=*/channelsPerPeer, /*nChannelsMax=*/channelsPerPeer,
                        /*p2pRound=*/0,
                        /*sendRank=*/1, sendMem, sendBytes, /*recvRank=*/1, recvMem, recvBytes,
                        /*sendOpCount=*/0, /*recvOpCount=*/0, tasks);
  }

  ncclConnector* Conn(int channel, bool send, int connIndex = 1) {
    int slot = channel * bp.c()->nRanks + 1;
    return send ? &peers[slot].send[connIndex] : &peers[slot].recv[connIndex];
  }

  int p2pWorkCount() {
    int n = 0;
    for (auto* node = bp.p()->workQueue.head; node != nullptr; node = node->next) {
      if (node->workType == ncclDevWorkTypeP2p) ++n;
    }
    return n;
  }

  ncclDevWorkP2p* p2pWork() {
    for (auto* node = bp.p()->workQueue.head; node != nullptr; node = node->next) {
      if (node->workType == ncclDevWorkTypeP2p) return reinterpret_cast<ncclDevWorkP2p*>(node + 1);
    }
    return nullptr;
  }
};

struct ScopedP2pCeEnv {
  const char* saved = std::getenv("NCCL_P2P_USE_CUDA_MEMCPY");
  std::string old = saved == nullptr ? "" : saved;
  bool hadOld = saved != nullptr;

  ScopedP2pCeEnv() { setenv("NCCL_P2P_USE_CUDA_MEMCPY", "1", 1); }
  ~ScopedP2pCeEnv() {
    if (hadOld) setenv("NCCL_P2P_USE_CUDA_MEMCPY", old.c_str(), 1);
    else unsetenv("NCCL_P2P_USE_CUDA_MEMCPY");
  }
};

// Single-node all-XGMI gfx942/gfx950 legacy-LL gate. cudaArch is 100*major+10*minor,
// so gfx942 is 940; BatchPlanComm's default 942 does not enter the branch.
// p2pChunkSize is the single-node default (512 KiB), so the SIMPLE estimate is 1
// channel at or below 64 KiB/peer. nChannelsMax is 1 on purpose: the bug is the
// protocol choice, not how many channels the LL recompute would then stripe.
struct Gfx94P2pLlOpts {
  int cudaArch = 940;
  int nNodes = 1;
  int isAllNvlink = 1;
  bool ll128OptIn = false;
  int p2pChunkSize = 1 << 19;
};

struct Gfx94P2pLlScene {
  BatchPlanComm bp;
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclChannelPeer> peers;
  std::vector<ncclChannelPeer*> peerSlots;
  char llBuf[8]{};
  char ll128Buf[8]{};
  char sendMem[8]{};
  char recvMem[8]{};

  explicit Gfx94P2pLlScene(Gfx94P2pLlOpts opts) : bp(opts.nNodes, opts.cudaArch) {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = 2;
    c->nNodes = opts.nNodes;
    c->maxLocalRanks = 2;  // nNodes > 1 divides the P2P channel base by this
    c->cudaArch = opts.cudaArch;
    c->isAllNvlink = opts.isAllNvlink;
    c->allocP2pNetLLBuffers = opts.ll128OptIn;
    c->ll128LineElems = 8;
    c->ll128DataElems = 7;
    c->p2pnChannels = 1;
    c->p2pnChannelsPerPeer = 1;
    c->p2pChannelShiftSize = 0;
    c->p2pChunkSize = opts.p2pChunkSize;
    c->buffSizes[NCCL_PROTO_LL] = 1 << 20;
    c->buffSizes[NCCL_PROTO_LL128] = 1 << 20;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 1 << 20;
    SetSingleGpuArch(topo.get(), opts.cudaArch == 950 ? "gfx950" : "gfx942");
    topo->ll128Enabled = opts.ll128OptIn;
    c->topo = topo.get();

    peers.resize(2);
    peerSlots.resize(2);
    for (int i = 0; i < 2; ++i) {
      peerSlots[i] = &peers[i];
      for (int ci = 0; ci < NCCL_MAX_CONNS; ++ci) {
        peers[i].send[ci].conn.buffs[NCCL_PROTO_LL] = peers[i].recv[ci].conn.buffs[NCCL_PROTO_LL] = llBuf;
        peers[i].send[ci].conn.buffs[NCCL_PROTO_LL128] = peers[i].recv[ci].conn.buffs[NCCL_PROTO_LL128] = ll128Buf;
      }
    }
    c->channels[0].peers = peerSlots.data();
  }

  ncclResult_t add(ssize_t bytes) {
    struct ncclTaskP2p* tasks[2] = {nullptr, nullptr};
    return addP2pToPlan(bp.c(), bp.p(), /*nChannelsMin=*/1, /*nChannelsMax=*/1, /*p2pRound=*/0,
                        /*sendRank=*/1, sendMem, bytes, /*recvRank=*/1, recvMem, bytes,
                        /*sendOpCount=*/0, /*recvOpCount=*/0, tasks);
  }

  ncclDevWorkP2p* p2pWork() {
    for (auto* node = bp.p()->workQueue.head; node != nullptr; node = node->next) {
      if (node->workType == ncclDevWorkTypeP2p) return reinterpret_cast<ncclDevWorkP2p*>(node + 1);
    }
    return nullptr;
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx1250Enable1Mixed2KiB8KiB_OneLl128WorkItem) {
  // Argus hang: 2 KiB + 8 KiB used to be LL+LL128 and split into recv-then-send.
  // ENABLE=1 windows start at 0, so both dirs stay LL128 in one work item.
  SetParam("P2P_LL128_ENABLE", 1);
  Gfx1250AddP2pScene sc;
  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/8192, /*recvBytes=*/2048));
  EXPECT_EQ(1, sc.p2pWorkCount()) << "mixed round must not split into two work items";
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(1, work->sendProtoLL);
  EXPECT_EQ(1, work->recvProtoLL);
  auto* batch = sc.bp.tailBatch();
  ASSERT_NE(nullptr, batch);
  EXPECT_EQ(ncclDevFuncId_P2p(true), batch->funcId) << "ENABLE=1 in-window uses the LL128 kernel";
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_ScaledCollectiveLl128Buffer_P2pStepKeepsTheP2pSize) {
  // With the 4x collective LL128 buffer, send/recv LL128 steps must still come from p2pLl128BuffSize: the net
  // transport allocates send/recv LL128 buffers at that size.
  SetParam("P2P_LL128_ENABLE", 1);
  Gfx1250AddP2pScene sc;
  ncclComm* c = sc.bp.c();
  c->p2pLl128BuffSize = 1 << 20;
  c->buffSizes[NCCL_PROTO_LL128] = 4 << 20;
  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/8192, /*recvBytes=*/8192));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  ASSERT_EQ(1, work->sendProtoLL);
  ASSERT_EQ(1, work->recvProtoLL);
  auto dataChunk = [&](int buffSize) {
    return u32fp8Decode(u32fp8Encode((uint32_t)(buffSize / NCCL_STEPS / c->ll128LineElems * c->ll128DataElems)));
  };
  ASSERT_NE(dataChunk(1 << 20), dataChunk(4 << 20));
  EXPECT_EQ(dataChunk(1 << 20), u32fp8Decode(work->sendChunkSize_u32fp8));
  EXPECT_EQ(dataChunk(1 << 20), u32fp8Decode(work->recvChunkSize_u32fp8));
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx1250Default2KiB_UsesLegacyLlKernel) {
  // Default ENABLE=-1: below P2P_LL_THRESHOLD stays legacy LL, not LL128.
  SetParam("P2P_LL128_ENABLE", -1);
  Gfx1250AddP2pScene sc;
  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/2048, /*recvBytes=*/2048));
  EXPECT_EQ(1, sc.p2pWorkCount());
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(1, work->sendProtoLL);
  EXPECT_EQ(1, work->recvProtoLL);
  auto* batch = sc.bp.tailBatch();
  ASSERT_NE(nullptr, batch);
  EXPECT_EQ(ncclDevFuncId_P2p(false), batch->funcId) << "default must not select the LL128 kernel";
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx1250Enable1AboveCap_UsesSimple) {
  // 4-rank cap is 1 MiB. Above it ENABLE=1 is SIMPLE (protoLL=0) and the LL kernel.
  SetParam("P2P_LL128_ENABLE", 1);
  Gfx1250AddP2pScene sc;
  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/(1 << 20) + 1, /*recvBytes=*/(1 << 20) + 1));
  EXPECT_EQ(1, sc.p2pWorkCount());
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(0, work->sendProtoLL);
  EXPECT_EQ(0, work->recvProtoLL);
  auto* batch = sc.bp.tailBatch();
  ASSERT_NE(nullptr, batch);
  EXPECT_EQ(ncclDevFuncId_P2p(false), batch->funcId);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_DirectCeUsesExplicitConnectorAndMinimumStepAcrossParts) {
  ScopedP2pCeEnv ce;
  SetParam("P2P_LL128_ENABLE", 0);
  Gfx1250AddP2pScene sc(/*nChannels=*/4, /*channelsPerPeer=*/2);
  constexpr int kCeStep = 2 << 20;
  constexpr ssize_t kBytes = ssize_t(64) << 20;
  for (int ch = 0; ch < 2; ++ch) {
    auto* send = sc.Conn(ch, /*send=*/true, NCCL_CONN_IDX_P2P_CE);
    auto* recv = sc.Conn(ch, /*send=*/false, NCCL_CONN_IDX_P2P_CE);
    send->useCe = recv->useCe = true;
    send->conn.stepSize = recv->conn.stepSize = ch == 0 ? 4 << 20 : kCeStep;
    send->proxyConn.proxyProgress =
      reinterpret_cast<decltype(send->proxyConn.proxyProgress)>(0x1);
  }
  g_proxySaveOpJustInquire = true;

  ASSERT_EQ(ncclSuccess, sc.add(kBytes, kBytes));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  ASSERT_EQ(2, work->nSendChannels);
  ASSERT_EQ(2, work->nRecvChannels);
  EXPECT_EQ(kCeStep, u32fp8Decode(work->sendChunkSize_u32fp8));
  EXPECT_EQ(kCeStep, u32fp8Decode(work->recvChunkSize_u32fp8));

  for (int ch = 0; ch < 2; ++ch) {
    int sendOps = 0, recvOps = 0;
    for (ncclProxyOp* op = ChannelProxyHead(sc.bp, ch); op != nullptr; op = op->enqNext) {
      if (op->pattern == ncclPatternSend) {
        sendOps++;
        EXPECT_EQ(kCeStep, op->chunkSize);
        EXPECT_EQ(16, op->nsteps);
      } else if (op->pattern == ncclPatternRecv) {
        recvOps++;
        EXPECT_EQ(kCeStep, op->chunkSize);
        EXPECT_EQ(16, op->nsteps);
      }
    }
    EXPECT_EQ(1, sendOps) << ch;
    EXPECT_EQ(1, recvOps) << ch;
  }
}

// NCCL 2.32.6: an AlltoAll pair hands the comm's NET receive-peer envelope to every proxy op as separate
// min/max hints, instead of one task-count estimate for both.
TEST_F(EnqueueMicrotest, AddP2pToPlan_AlltoAllProxyOpsCarryA2aPeerEnvelope) {
  SetParam("P2P_LL128_ENABLE", 0);
  Gfx1250AddP2pScene sc;
  sc.bp.c()->p2pA2aMinPeers = 2;
  sc.bp.c()->p2pA2aMaxPeers = 6;
  sc.sendTask.collAPI = ncclFuncAlltoAll;
  sc.recvTask.collAPI = ncclFuncAlltoAll;
  g_proxySaveOpJustInquire = true;

  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/8192, /*recvBytes=*/8192));
  int nOps = 0;
  for (int ch = 0; ch < sc.bp.c()->p2pnChannels; ++ch) {
    for (ncclProxyOp* op = ChannelProxyHead(sc.bp, ch); op != nullptr; op = op->enqNext) {
      ++nOps;
      EXPECT_EQ(6, op->nPeers) << "channel " << ch << " pattern " << op->pattern;
      EXPECT_EQ(2, op->minPeers) << "channel " << ch << " pattern " << op->pattern;
    }
  }
  EXPECT_GE(nOps, 2) << "expected at least one send and one recv proxy op";
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_FeatureOnLoweredCollectiveStaysOnKernelConnector) {
  ScopedP2pCeEnv ce;
  SetParam("P2P_LL128_ENABLE", 0);
  Gfx1250AddP2pScene sc;
  sc.sendTask.collAPI = ncclFuncAlltoAll;
  sc.recvTask.collAPI = ncclFuncAlltoAll;
  constexpr int kKernelStep = 128 << 10;
  sc.Conn(0, /*send=*/true)->conn.stepSize = kKernelStep;
  sc.Conn(0, /*send=*/false)->conn.stepSize = kKernelStep;
  sc.Conn(0, /*send=*/true, NCCL_CONN_IDX_P2P_CE)->conn.stepSize = 4 << 20;
  sc.Conn(0, /*send=*/false, NCCL_CONN_IDX_P2P_CE)->conn.stepSize = 4 << 20;

  ASSERT_EQ(NCCL_CONN_IDX_P2P_CE, rcclP2pTaskConnIndex(sc.bp.c(), ncclFuncSend, /*peer=*/1));
  ASSERT_EQ(1, rcclP2pTaskConnIndex(sc.bp.c(), ncclFuncAlltoAll, /*peer=*/1));
  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/64 << 20, /*recvBytes=*/64 << 20));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(kKernelStep, u32fp8Decode(work->sendChunkSize_u32fp8));
  EXPECT_EQ(kKernelStep, u32fp8Decode(work->recvChunkSize_u32fp8));
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_MixedDirectSendCollectiveRecvUsesDirectionLocalConnectors) {
  ScopedP2pCeEnv ce;
  SetParam("P2P_LL128_ENABLE", 0);
  Gfx1250AddP2pScene sc;
  sc.recvTask.collAPI = ncclFuncAlltoAll;
  constexpr int kCeStep = 4 << 20;
  constexpr int kKernelStep = 128 << 10;
  auto* send = sc.Conn(0, /*send=*/true, NCCL_CONN_IDX_P2P_CE);
  send->useCe = true;
  send->conn.stepSize = kCeStep;
  sc.Conn(0, /*send=*/false)->conn.stepSize = kKernelStep;

  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/64 << 20, /*recvBytes=*/64 << 20));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(NCCL_CONN_IDX_P2P_CE, work->sendConnIndex);
  EXPECT_EQ(1, work->recvConnIndex);
  EXPECT_EQ(kCeStep, u32fp8Decode(work->sendChunkSize_u32fp8));
  EXPECT_EQ(kKernelStep, u32fp8Decode(work->recvChunkSize_u32fp8));
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_CopyEngineClampsGlobalChunkToConnectorStep) {
  ScopedP2pCeEnv ce;
  SetParam("P2P_LL128_ENABLE", 0);
  SetParam("CHUNK_SIZE", 32 << 20);
  Gfx1250AddP2pScene sc;
  constexpr int kCeStep = 4 << 20;
  for (bool send : {false, true}) {
    auto* conn = sc.Conn(0, send, NCCL_CONN_IDX_P2P_CE);
    conn->useCe = true;
    conn->conn.stepSize = kCeStep;
  }

  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/64 << 20, /*recvBytes=*/64 << 20));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(kCeStep, u32fp8Decode(work->sendChunkSize_u32fp8));
  EXPECT_EQ(kCeStep, u32fp8Decode(work->recvChunkSize_u32fp8));
}

TEST_F(EnqueueMicrotest, P2pTaskConnIndex_CopyEngineRequiresLocalDirectPeer) {
  ScopedP2pCeEnv ce;
  Gfx1250AddP2pScene sc;
  ncclComm* comm = sc.bp.c();
  EXPECT_EQ(NCCL_CONN_IDX_P2P_CE, rcclP2pTaskConnIndex(comm, ncclFuncSend, /*peer=*/1));

  comm->isAllDirectP2p = false;
  EXPECT_EQ(1, rcclP2pTaskConnIndex(comm, ncclFuncSend, /*peer=*/1));

  comm->isAllDirectP2p = true;
  comm->peerInfo[1].hostHash = 2;
  EXPECT_EQ(1, rcclP2pTaskConnIndex(comm, ncclFuncSend, /*peer=*/1));
  comm->peerInfo[1].hostHash = 1;
  comm->peerInfo[1].hasFineGrain = false;
  EXPECT_EQ(1, rcclP2pTaskConnIndex(comm, ncclFuncSend, /*peer=*/1));
  EXPECT_EQ(1, rcclP2pTaskConnIndex(comm, ncclFuncSend, /*peer=*/comm->rank));
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_FeatureOnP2pNetKeepsTheFullPeerTile) {
  ScopedP2pCeEnv ce;
  SetParam("P2P_LL128_ENABLE", 0);
  Gfx1250AddP2pScene sc(/*nChannels=*/32, /*channelsPerPeer=*/32);
  sc.bp.c()->p2pNet = 1;

  ASSERT_EQ(ncclSuccess, sc.add(/*sendBytes=*/64 << 20, /*recvBytes=*/64 << 20));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(32, work->nSendChannels);
  EXPECT_EQ(32, work->nRecvChannels);
}

TEST_F(EnqueueMicrotest, P2pReservationChannels_UsesCeCapButKeepsP2pNetTile) {
  ScopedP2pCeEnv ce;
  Gfx1250AddP2pScene sc(/*nChannels=*/64, /*channelsPerPeer=*/64);
  sc.sendTask.bytes = sc.recvTask.bytes = 64 << 20;
  EXPECT_EQ(16, rcclP2pReservationChannels(sc.bp.c(), &sc.recvTask, &sc.sendTask));

  sc.bp.c()->p2pNet = 1;
  EXPECT_EQ(64, rcclP2pReservationChannels(sc.bp.c(), &sc.recvTask, &sc.sendTask));
}

TEST_F(EnqueueMicrotest, HostStreamPlanCallback_AbortOrRevokeReturns_DestroyStillRuns) {
  ScopedHook startGroup(g_profilerStartGroupEvent, [](struct ncclKernelPlan*) { return ncclSuccess; });
  ncclComm comm{};
  uint32_t abortFlag = 0;
  comm.abortFlag = &abortFlag;
  ncclKernelPlan plan{};
  plan.persistent = 1;
  plan.comm = &comm;

  abortFlag = 1;
  hostStreamPlanCallback(&plan);
  EXPECT_EQ(0, startGroup.calls);

  abortFlag = 0;
  comm.revokedFlag = 1;
  hostStreamPlanCallback(&plan);
  EXPECT_EQ(0, startGroup.calls);

  comm.revokedFlag = 0;
  comm.destroyFlag = 1;
  hostStreamPlanCallback(&plan);
  EXPECT_EQ(1, startGroup.calls);

  ncclKernelPlan eager{};
  eager.comm = &comm;
  abortFlag = 1;
  hostStreamPlanCallback(&eager);
  EXPECT_EQ(2, startGroup.calls);
}

TEST_F(EnqueueMicrotest, PersistentDestructor_LiveRef_ReclaimsAndOrphanDoesNotEnqueueAgain) {
  ncclComm comm{};
  ncclKernelPlan plan{};
  ncclPersistentPlanRef ref{};
  ref.comm = &comm;
  ref.planHead = &plan;
  ref.state = ncclPersistentPlanRefLive;
  ref.refCount = 2;
  comm.persistentPlanRefs = &ref;

  persistentDestructor(&ref);
  EXPECT_EQ(ncclPersistentPlanRefReleased, ref.state);
  EXPECT_EQ(1, ref.refCount);
  ncclCommCallback* cb = ncclIntruQueueMpscDequeueAll(&comm.callbackQueue, false);
  ASSERT_NE(nullptr, cb);
  EXPECT_EQ(&plan.reclaimer, cb);
  EXPECT_EQ(nullptr, cb->next);

  ncclCommOrphanPersistentPlans(&comm);
  EXPECT_EQ(nullptr, ncclIntruQueueMpscDequeueAll(&comm.callbackQueue, false));
}

TEST_F(EnqueueMicrotest, PersistentDestructor_OrphanedRef_StillReclaims) {
  ncclComm comm{};
  ncclKernelPlan plan{};
  ncclPersistentPlanRef ref{};
  ref.comm = &comm;
  ref.planHead = &plan;
  ref.state = ncclPersistentPlanRefLive;
  ref.refCount = 2;
  comm.persistentPlanRefs = &ref;

  ncclCommOrphanPersistentPlans(&comm);
  EXPECT_EQ(ncclPersistentPlanRefOrphaned, ref.state);
  EXPECT_EQ(nullptr, ncclIntruQueueMpscDequeueAll(&comm.callbackQueue, false));

  persistentDestructor(&ref);
  EXPECT_EQ(ncclPersistentPlanRefOrphaned, ref.state);
  EXPECT_EQ(1, ref.refCount);
  ncclCommCallback* cb = ncclIntruQueueMpscDequeueAll(&comm.callbackQueue, false);
  ASSERT_NE(nullptr, cb);
  EXPECT_EQ(&plan.reclaimer, cb);
}

TEST_F(EnqueueMicrotest, AddPersistentPlanRef_DropsNonLiveRefsAndKeepsLiveOnes) {
  ncclComm comm{};
  auto* stale = static_cast<ncclPersistentPlanRef*>(calloc(1, sizeof(ncclPersistentPlanRef)));
  auto* live = static_cast<ncclPersistentPlanRef*>(calloc(1, sizeof(ncclPersistentPlanRef)));
  ASSERT_NE(nullptr, stale);
  ASSERT_NE(nullptr, live);
  stale->state = ncclPersistentPlanRefReleased;
  stale->refCount = 2;
  live->state = ncclPersistentPlanRefLive;
  live->refCount = 2;
  live->next = stale;
  comm.persistentPlanRefs = live;

  ncclPersistentPlanRef* registered = nullptr;
  g_cudaGraphAddDestructor = [&](ncclCudaGraph, hipHostFn_t, void* arg) {
    registered = static_cast<ncclPersistentPlanRef*>(arg);
    return ncclSuccess;
  };

  ncclKernelPlan plan{};
  ASSERT_EQ(ncclSuccess, addPersistentPlanRef(&comm, ncclCudaGraph{}, &plan));
  ASSERT_EQ(registered, comm.persistentPlanRefs);
  EXPECT_EQ(live, registered->next);
  EXPECT_EQ(nullptr, live->next);
  EXPECT_EQ(1, stale->refCount);
  EXPECT_EQ(2, live->refCount);
  EXPECT_EQ(2, registered->refCount);
  EXPECT_EQ(ncclPersistentPlanRefLive, registered->state);

  ncclPersistentPlanRefDrop(stale);
  ncclPersistentPlanRefDrop(live);
  ncclPersistentPlanRefDrop(live);
  ncclPersistentPlanRefDrop(registered);
  ncclPersistentPlanRefDrop(registered);
}

// Pin the numeric cutoff through the redirected ncclParamP2pLLThreshold (g_loadParam,
// no cache). Whether the user set NCCL_P2P_LL_THRESHOLD is a separate ncclGetEnv
// read: the widen applies when that name is absent or empty, so an explicit 4096
// stays on the stock per-channel rule even though the number matches the default.
void PinP2pLlThreshold(bool userSet) {
  if (userSet) SetMicroEnv("NCCL_P2P_LL_THRESHOLD", "4096");
  else SetMicroEnvAbsent("NCCL_P2P_LL_THRESHOLD");
  SetParam("P2P_LL_THRESHOLD", 4096);
}

void ExpectGfx94RecvProtoLL(Gfx94P2pLlOpts opts, ssize_t bytes, int protoLL) {
  Gfx94P2pLlScene sc(opts);
  ASSERT_EQ(ncclSuccess, sc.add(bytes)) << "arch=" << opts.cudaArch << " bytes=" << bytes;
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work) << "arch=" << opts.cudaArch << " bytes=" << bytes;
  EXPECT_EQ(protoLL, int(work->recvProtoLL)) << "arch=" << opts.cudaArch << " bytes=" << bytes;
  EXPECT_EQ(protoLL, int(work->sendProtoLL)) << "arch=" << opts.cudaArch << " bytes=" << bytes;
}

void ExpectGfx94RecvProtoLL(int cudaArch, ssize_t bytes, int protoLL) {
  Gfx94P2pLlOpts opts;
  opts.cudaArch = cudaArch;
  ExpectGfx94RecvProtoLL(opts, bytes, protoLL);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx94UnsetLlThreshold_WidensLlThrough64KiB) {
  PinP2pLlThreshold(/*userSet=*/false);
  const struct {
    ssize_t bytes;
    int protoLL;
  } cases[] = {
      {16 << 10, 1}, {32 << 10, 1}, {64 << 10, 1}, {(64 << 10) + 1, 0},
      {128 << 10, 0}, {256 << 10, 0}, {512 << 10, 0},
  };
  for (const auto& c : cases) ExpectGfx94RecvProtoLL(940, c.bytes, c.protoLL);
  // gfx950 shares the gate. 942 is not 100*9+10*4, so the default BatchPlanComm
  // arch must stay SIMPLE at 16 KiB.
  ExpectGfx94RecvProtoLL(950, 16 << 10, 1);
  ExpectGfx94RecvProtoLL(942, 16 << 10, 0);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx94UserLlThreshold_KeepsPerChannelRule) {
  PinP2pLlThreshold(/*userSet=*/true);
  ExpectGfx94RecvProtoLL(940, 16 << 10, 0);
  ExpectGfx94RecvProtoLL(950, 16 << 10, 0);
}

// NCCL_P2P_LL_THRESHOLD= is present but empty. ncclLoadParam uses the default, so
// the widen still applies. A nullptr-only check would treat this as user-set.
TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx94EmptyLlThreshold_Widens) {
  SetMicroEnv("NCCL_P2P_LL_THRESHOLD", "");
  SetParam("P2P_LL_THRESHOLD", 4096);
  ExpectGfx94RecvProtoLL(940, 16 << 10, 1);
}

// 32 KiB is inside the widen (stock cutoff is 4 KiB). Each gate that is off must
// stay SIMPLE; dropping nNodes, isAllNvlink, or !useLL128OptIn would pick LL.
TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx94WidenGates_StaySimple) {
  PinP2pLlThreshold(/*userSet=*/false);
  // nNodes > 1 takes the channel base through rcclParamPxnOptQpUsage, which the
  // host fake aborts on. PXN disabled is the production default and skips that
  // call. The widen still requires a single node.
  {
    ScopedHook pxnDisable(g_pxnDisable, [](struct ncclComm*) { return 1; });
    Gfx94P2pLlOpts multiNode;
    multiNode.nNodes = 2;
    ExpectGfx94RecvProtoLL(multiNode, 32 << 10, 0);
  }
  Gfx94P2pLlOpts pcie;
  pcie.isAllNvlink = 0;
  ExpectGfx94RecvProtoLL(pcie, 32 << 10, 0);
  Gfx94P2pLlOpts ll128;
  ll128.ll128OptIn = true;
  ExpectGfx94RecvProtoLL(ll128, 32 << 10, 0);
}

// The default 512 KiB chunk makes p2pChunkSize/8 equal the 64 KiB cap, so either
// operand of the min would pass. A smaller chunk stops at chunk/8. A larger one
// stays at the cap.
TEST_F(EnqueueMicrotest, AddP2pToPlan_Gfx94ChunkSize_BoundsTheWiden) {
  PinP2pLlThreshold(/*userSet=*/false);
  Gfx94P2pLlOpts small;
  small.p2pChunkSize = 256 << 10;
  ExpectGfx94RecvProtoLL(small, 32 << 10, 1);
  ExpectGfx94RecvProtoLL(small, (32 << 10) + 1, 0);
  Gfx94P2pLlOpts large;
  large.p2pChunkSize = 1 << 20;
  ExpectGfx94RecvProtoLL(large, 64 << 10, 1);
  ExpectGfx94RecvProtoLL(large, (64 << 10) + 1, 0);
  ExpectGfx94RecvProtoLL(large, 128 << 10, 0);
}

// AlltoAll NET receive-peer hint envelope (enqueue.cc:1864), the cases either side of
// AddP2pToPlan_AlltoAllProxyOpsCarryA2aPeerEnvelope above: it pins that an AlltoAll round
// carries the envelope, these pin which half of the round decides and that a non-AlltoAll
// round carries nothing.

namespace {

struct A2aNetHintScene {
  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/942};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclChannelPeer> peers;
  std::vector<ncclChannelPeer*> peerSlots;
  char llBuf[8]{};
  char sendMem[8]{};
  char recvMem[8]{};
  ncclTaskP2p recvTask{};
  ncclTaskP2p sendTask{};

  A2aNetHintScene(ncclFunc_t recvCollAPI, ncclFunc_t sendCollAPI, int minPeers, int maxPeers) {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = 2;
    c->nNodes = 1;
    c->maxLocalRanks = 2;
    c->p2pnChannels = 1;
    c->p2pnChannelsPerPeer = 1;
    c->p2pChannelShiftSize = 0;
    c->p2pChunkSize = 1 << 19;
    c->buffSizes[NCCL_PROTO_LL] = 1 << 20;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 1 << 20;
    c->p2pA2aMinPeers = minPeers;
    c->p2pA2aMaxPeers = maxPeers;
    SetSingleGpuArch(topo.get(), "gfx942");
    c->topo = topo.get();

    peers.resize(2);
    peerSlots.resize(2);
    for (int i = 0; i < 2; ++i) {
      peerSlots[i] = &peers[i];
      for (int ci = 0; ci < NCCL_MAX_CONNS; ++ci) {
        peers[i].send[ci].conn.buffs[NCCL_PROTO_LL] = peers[i].recv[ci].conn.buffs[NCCL_PROTO_LL] = llBuf;
      }
    }
    c->channels[0].peers = peerSlots.data();

    // p2pTaskAppend (enqueue.cc:4308) always sets func to Send/Recv and carries the API in
    // collAPI, so func must stay Send/Recv here. Setting it to the API too would let a gate
    // that reads func instead of collAPI pass every test below.
    recvTask.collAPI = recvCollAPI;
    recvTask.func = ncclFuncRecv;
    recvTask.root = 1;
    sendTask.collAPI = sendCollAPI;
    sendTask.func = ncclFuncSend;
    sendTask.root = 1;
    // The queued ops are what the test reads; without this the transport declines them all.
    g_proxySaveOpJustInquire = true;
  }

  ncclResult_t add(ssize_t bytes = 1 << 20) {
    struct ncclTaskP2p* tasks[2] = {&recvTask, &sendTask};
    return addP2pToPlan(bp.c(), bp.p(), /*nChannelsMin=*/1, /*nChannelsMax=*/1, /*p2pRound=*/0,
                        /*sendRank=*/1, sendMem, bytes, /*recvRank=*/1, recvMem, bytes,
                        /*sendOpCount=*/0, /*recvOpCount=*/0, tasks);
  }

  // Channel 0 is the only part; addP2pToPlan queues recv (dir 0) then send (dir 1).
  std::vector<ncclProxyOp*> Ops() {
    std::vector<ncclProxyOp*> ops;
    for (ncclProxyOp* op = ChannelProxyHead(bp, 0); op != nullptr; op = op->enqNext) ops.push_back(op);
    return ops;
  }
};

void ExpectA2aEnvelope(ncclFunc_t recvCollAPI, ncclFunc_t sendCollAPI, int expectMin, int expectMax) {
  A2aNetHintScene sc(recvCollAPI, sendCollAPI, /*minPeers=*/2, /*maxPeers=*/5);
  ASSERT_EQ(ncclSuccess, sc.add());
  std::vector<ncclProxyOp*> ops = sc.Ops();
  ASSERT_EQ(2u, ops.size()) << "one proxy op per direction";
  for (size_t dir = 0; dir < ops.size(); ++dir) {
    EXPECT_EQ(expectMin, ops[dir]->minPeers) << (dir == 0 ? "recv" : "send");
    EXPECT_EQ(expectMax, ops[dir]->nPeers) << (dir == 0 ? "recv" : "send");
  }
}

}  // namespace

// Control: SendRecv leaves the hint unset, so the plugin keeps the per-comm envelope
// populateCommNetAttrs installed at connect time instead of a per-transfer AlltoAll one.
TEST_F(EnqueueMicrotest, AddP2pToPlan_SendRecv_ProxyOpsLeaveThePeerEnvelopeUndefined) {
  ExpectA2aEnvelope(ncclFuncSend, ncclFuncSend, NCCL_NET_ATTR_UNDEF, NCCL_NET_ATTR_UNDEF);
}

// The gate reads the SEND task (p2pTasks[1]). A round whose send half is not AlltoAll gets no envelope even
// though its recv half is: the two halves of a p2p round are independent tasks and need not agree.
TEST_F(EnqueueMicrotest, AddP2pToPlan_AlltoAllOnTheRecvHalfOnly_LeavesThePeerEnvelopeUndefined) {
  ExpectA2aEnvelope(ncclFuncAlltoAll, ncclFuncSend, NCCL_NET_ATTR_UNDEF, NCCL_NET_ATTR_UNDEF);
}

// The other half of that asymmetry: the send task alone decides, so an AlltoAll send half carries the
// envelope even when the recv half is a plain Recv. A gate that required both halves to be AlltoAll
// would pass the two controls above and AddP2pToPlan_AlltoAllProxyOpsCarryA2aPeerEnvelope, and fail
// only this one.
TEST_F(EnqueueMicrotest, AddP2pToPlan_AlltoAllOnTheSendHalfOnly_ProxyOpsCarryThePeerEnvelope) {
  ExpectA2aEnvelope(ncclFuncSend, ncclFuncAlltoAll, /*expectMin=*/2, /*expectMax=*/5);
}

// Protocol-specific channel planning end to end (enqueue.cc:1662, :1691, :1780). The plan the
// emitted ncclDevWorkP2p carries is the one made after the protocol is known, from that
// protocol's step size. The legacy-LL tests above pin nChannelsMax at 1, where every plan
// collapses to one channel and the step size cannot matter, so these open the channel bound.

namespace {

// Same gfx940 single-node all-XGMI setup as Gfx94P2pLlScene, with the channel bound
// opened up and enough per-channel peer slots to back it.
struct Gfx94P2pLlChannelScene {
  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/940};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclChannelPeer> peers;
  std::vector<ncclChannelPeer*> peerSlots;
  char llBuf[8]{};
  char sendMem[8]{};
  char recvMem[8]{};
  static constexpr int kChannels = 8;
  static constexpr int kRanks = 2;

  Gfx94P2pLlChannelScene() {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = kRanks;
    c->nNodes = 1;
    c->maxLocalRanks = kRanks;
    c->cudaArch = 940;
    c->isAllNvlink = 1;
    c->p2pnChannels = kChannels;
    c->p2pnChannelsPerPeer = kChannels;
    c->p2pChannelShiftSize = 0;
    c->p2pChunkSize = 1 << 19;                 // simple step 512 KiB
    c->buffSizes[NCCL_PROTO_LL] = 1 << 20;     // legacy-LL FIFO step 128 KiB (buff / NCCL_STEPS)
    c->buffSizes[NCCL_PROTO_LL128] = 1 << 20;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 1 << 20;
    SetSingleGpuArch(topo.get(), "gfx942");
    c->topo = topo.get();

    peers.resize(kChannels * kRanks);
    peerSlots.resize(kChannels * kRanks);
    for (int ch = 0; ch < kChannels; ++ch) {
      for (int r = 0; r < kRanks; ++r) {
        int slot = ch * kRanks + r;
        peerSlots[slot] = &peers[slot];
        for (int ci = 0; ci < NCCL_MAX_CONNS; ++ci) {
          peers[slot].send[ci].conn.buffs[NCCL_PROTO_LL] = llBuf;
          peers[slot].recv[ci].conn.buffs[NCCL_PROTO_LL] = llBuf;
        }
      }
      c->channels[ch].peers = &peerSlots[ch * kRanks];
    }
  }

  ncclResult_t add(ssize_t bytes, int nChannelsMin, int nChannelsMax) {
    struct ncclTaskP2p* tasks[2] = {nullptr, nullptr};
    return addP2pToPlan(bp.c(), bp.p(), nChannelsMin, nChannelsMax, /*p2pRound=*/0,
                        /*sendRank=*/1, sendMem, bytes, /*recvRank=*/1, recvMem, bytes,
                        /*sendOpCount=*/0, /*recvOpCount=*/0, tasks);
  }

  ncclDevWorkP2p* p2pWork() {
    for (auto* node = bp.p()->workQueue.head; node != nullptr; node = node->next) {
      if (node->workType == ncclDevWorkTypeP2p) return reinterpret_cast<ncclDevWorkP2p*>(node + 1);
    }
    return nullptr;
  }
};
}  // namespace

// 64 KiB sits at the top of the gfx940 widened LL window, so legacy LL is selected. The emitted plan
// must then be the LL-step plan, not the SIMPLE-step one the first guess produced.
TEST_F(EnqueueMicrotest, AddP2pToPlan_LlSelected_EmittedChannelsFollowTheLlStepNotTheSimpleStep) {
  PinP2pLlThreshold(/*userSet=*/false);
  constexpr ssize_t kBytes = 64 << 10;
  constexpr int kMin = 4, kMax = 8;

  Gfx94P2pLlChannelScene sc;
  const int simpleStep = sc.bp.c()->p2pChunkSize;
  const int llStep = sc.bp.c()->buffSizes[NCCL_PROTO_LL] / NCCL_STEPS;
  // The two plans this size can produce. If these ever coincide the test proves nothing, so pin it.
  const int simplePlan = computeP2pChannels(kBytes, kMin, kMax, simpleStep, /*nNodes=*/1);
  const int llPlan = computeP2pChannels(kBytes, kMin, kMax, llStep, /*nNodes=*/1);
  ASSERT_EQ(1, simplePlan);
  ASSERT_EQ(4, llPlan) << "the LL step must give a different plan or this case is vacuous";

  ASSERT_EQ(ncclSuccess, sc.add(kBytes, kMin, kMax));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);

  EXPECT_EQ(1, int(work->recvProtoLL)) << "precondition: this size must select legacy LL";
  EXPECT_EQ(1, int(work->sendProtoLL));
  EXPECT_EQ(llPlan, int(work->nRecvChannels));
  EXPECT_EQ(llPlan, int(work->nSendChannels));
}

// Control at the same channel bounds, one byte above the widened window: SIMPLE is selected and the
// emitted plan is the SIMPLE-step one. Without this, a plan frozen at the LL count would still pass above.
TEST_F(EnqueueMicrotest, AddP2pToPlan_SimpleSelected_EmittedChannelsFollowTheSimpleStep) {
  PinP2pLlThreshold(/*userSet=*/false);
  constexpr ssize_t kBytes = (64 << 10) + 1;
  constexpr int kMin = 4, kMax = 8;

  Gfx94P2pLlChannelScene sc;
  ASSERT_EQ(ncclSuccess, sc.add(kBytes, kMin, kMax));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);

  EXPECT_EQ(0, int(work->recvProtoLL)) << "precondition: one byte over the window must drop to SIMPLE";
  EXPECT_EQ(computeP2pChannels(kBytes, kMin, kMax, sc.bp.c()->p2pChunkSize, /*nNodes=*/1),
            int(work->nRecvChannels));
}

// ===========================================================================
// Widened direct P2P (RCCL_P2P_DIRECT_MAX_CHANNELS). Each direction of a round
// uses the per-peer tile or the whole widened tile, chosen from its own size,
// so both ends of a transfer pick the same channels whatever else is grouped.
// ===========================================================================

TEST_F(EnqueueMicrotest, AddP2pToPlan_WidenedSendWithPerPeerRecv_SplitsWidenedWorkFirst) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(2u, works.size()) << "one work has a single channel stride, so the tiles need two works";
  EXPECT_EQ(WidenedP2pScene::kWideChannels, works[0]->nSendChannels);
  EXPECT_EQ(0, works[0]->nRecvChannels);
  EXPECT_EQ(0, works[1]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[1]->nRecvChannels);
  EXPECT_EQ(0u, works[1]->sendBytes);
  EXPECT_EQ(WidenedP2pScene::kWideChannels + WidenedP2pScene::kChannelsPerPeer, sc.bp.p()->nWorkBatches);
  // On channels both tiles use, every rank runs the widened work first, so the peer that
  // receives the widened transfer waits on the same order.
  for (int part = 0; part < WidenedP2pScene::kChannelsPerPeer; ++part) {
    int ch = ncclP2pChannelForPart(WidenedP2pScene::kP2pChannels, WidenedP2pScene::kRound, part,
                                   WidenedP2pScene::kChannelsPerPeer, 1, 0);
    ASSERT_EQ(2, sc.bp.queueLength(ch)) << "channel " << ch;
    EXPECT_EQ(0u, sc.bp.chan(ch)->workBatchQueue.head->batch.offsetBase) << "channel " << ch;
  }
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_ShmDirectionStaysPerPeerAndDoesNotTouchWideBatch) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
  constexpr int kOverlapChannel = 128;
  addWorkBatchToPlan(sc.bp.c(), sc.bp.p(), kOverlapChannel, ncclDevWorkTypeP2p, ncclDevFuncId_P2p(false),
                     NCCL_PROGRESS_P2P_COUNTER_INDEX, /*workOffset=*/0, /*p2pRound=*/1,
                     /*batchP2P=*/false, /*wideP2P=*/true);
  sc.channelPeers[WidenedP2pScene::kSendRank].send[1].proxyConn.proxyProgress =
    reinterpret_cast<decltype(sc.channelPeers[0].send[1].proxyConn.proxyProgress)>(0x1);
  sc.channelPeers[WidenedP2pScene::kSendRank].send[1].transportComm = &shmTransport.send;

  ASSERT_EQ(ncclSuccess, sc.add());

  EXPECT_EQ(1, sc.bp.queueLength(kOverlapChannel))
    << "a proxied direction must stay on the per-peer tile and leave the widened batch untouched";
  auto works = sc.works();
  ASSERT_EQ(1u, works.size());
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nSendChannels);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_ShmRecvWithoutProxyProgressStaysPerPeer) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  sc.channelPeers[WidenedP2pScene::kRecvRank].recv[1].transportComm = &shmTransport.recv;

  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(2u, works.size());
  EXPECT_EQ(WidenedP2pScene::kWideChannels, works[0]->nSendChannels);
  EXPECT_EQ(0, works[0]->nRecvChannels);
  EXPECT_EQ(0, works[1]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[1]->nRecvChannels);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_SplitRound_RecordsEachWorkForTheProfiler) {
  ScopedHook profiler(g_profilerPluginLoaded, [] { return true; });  // pair ids and masks are profiler-only
  // KernelCh steps are counted per work and channel: the two works of a split round need their own
  // pair ids, in emission order, and channel masks that reach past channel 63.
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
  bool recvFirst = true;
  ASSERT_EQ(ncclSuccess, sc.add(&recvFirst));
  EXPECT_FALSE(recvFirst);
  EXPECT_EQ(1, sc.send.p2pPairId);
  EXPECT_EQ(2, sc.recv.p2pPairId);
  EXPECT_EQ(WidenedP2pScene::kWideChannels, countOneBits(sc.send.channelMask));
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, countOneBits(sc.recv.channelMask));
  EXPECT_EQ(~uint64_t(0), sc.send.channelMask.masks[3]) << "the widened tile of round 3 is channels 128-255";
  EXPECT_EQ(0u, sc.send.channelMask.masks[0]);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_WidenedRecvWithPerPeerSend_SplitsWidenedWorkFirst) {
  WidenedP2pScene sc(ncclFuncAlltoAll, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(2u, works.size());
  EXPECT_EQ(WidenedP2pScene::kWideChannels, works[0]->nRecvChannels);
  EXPECT_EQ(0, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[1]->nSendChannels);
  EXPECT_EQ(0, works[1]->nRecvChannels);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_BothDirectionsWidened_StayOneWork) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(1u, works.size());
  EXPECT_EQ(WidenedP2pScene::kWideChannels, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kWideChannels, works[0]->nRecvChannels);
  EXPECT_EQ(WidenedP2pScene::kWideChannels, sc.bp.p()->nWorkBatches);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_WidenedCountBetweenTiles_FallsBackToPerPeerTile) {
  // 6 MiB asks for 96 channels, which is neither tile.
  WidenedP2pScene sc(ncclFuncSend, ssize_t(6) << 20, ncclFuncAlltoAll, ssize_t(1) << 30);
  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(1u, works.size()) << "both directions are back on the per-peer tile";
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nRecvChannels);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_TransferBelowWideTile_PlansAsWithoutWidening) {
  // 2 MiB never reaches the widened tile, so it keeps the per-peer bounds, nChannelsMin included,
  // and the protocol choice that depends on them, exactly as with widening off.
  auto sendChannels = [](int64_t directMaxChannels) {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(2) << 20, ncclFuncRecv, ssize_t(2) << 20);
    SetParam("RCCL_P2P_DIRECT_MAX_CHANNELS", directMaxChannels);
    struct ncclTaskP2p* tasks[2] = {&sc.recv, &sc.send};
    EXPECT_EQ(ncclSuccess, addP2pToPlan(sc.bp.c(), sc.bp.p(), /*nChannelsMin=*/16, WidenedP2pScene::kChannelsPerPeer,
                                        WidenedP2pScene::kRound, WidenedP2pScene::kSendRank, sc.sendBuf, sc.send.bytes,
                                        WidenedP2pScene::kRecvRank, sc.recvBuf, sc.recv.bytes, /*sendOpCount=*/0,
                                        /*recvOpCount=*/0, tasks, MAXCHANNELS, nullptr));
    auto works = sc.works();
    EXPECT_EQ(1u, works.size());
    return works.empty() ? -1 : int(works[0]->nSendChannels);
  };
  EXPECT_EQ(16, sendChannels(0));
  EXPECT_EQ(16, sendChannels(WidenedP2pScene::kWideChannels));
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_WideTileThreshold_OneByteEitherSide) {
  // On one node the 512 KiB step makes the minimum part 64 KiB, so a send widens once it needs 128
  // parts: 127 * 64 KiB stays on the 64-channel per-peer tile and one byte more takes 128 channels.
  auto widestSend = [](ssize_t sendBytes) {
    WidenedP2pScene sc(ncclFuncSend, sendBytes, ncclFuncAlltoAll, ssize_t(1) << 30);
    EXPECT_EQ(ncclSuccess, sc.add());
    int widest = 0;
    for (auto* work : sc.works()) widest = std::max(widest, int(work->nSendChannels));
    return widest;
  };
  const ssize_t threshold = ssize_t(127) * (64 << 10);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, widestSend(threshold));
  EXPECT_EQ(WidenedP2pScene::kWideChannels, widestSend(threshold + 1));
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_PeerOnAnotherHost_IsNotWidened) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  sc.peerInfo[WidenedP2pScene::kSendRank].hostHash = 1;
  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(2u, works.size()) << "only the receive from the same-host peer is widened";
  EXPECT_EQ(WidenedP2pScene::kWideChannels, works[0]->nRecvChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[1]->nSendChannels);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_P2pDisabledFallbackIsNotWidened) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  SetParam("P2P_DISABLE", 1);

  ASSERT_EQ(ncclSuccess, sc.add());
  auto works = sc.works();
  ASSERT_EQ(1u, works.size());
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nRecvChannels);
}

TEST_F(EnqueueMicrotest, AddP2pToPlan_MixedApiSelfTransfer_UsesOnePerPeerTile) {
  ScopedHook profiler(g_profilerPluginLoaded, [] { return true; });  // pair ids and masks are profiler-only
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
  sc.send.root = 0;
  sc.recv.root = 0;
  struct ncclTaskP2p* tasks[2] = {&sc.recv, &sc.send};

  ASSERT_EQ(ncclSuccess,
            addP2pToPlan(sc.bp.c(), sc.bp.p(), WidenedP2pScene::kChannelsPerPeer,
                         WidenedP2pScene::kChannelsPerPeer, /*p2pRound=*/0,
                         /*sendRank=*/0, sc.sendBuf, sc.send.bytes,
                         /*recvRank=*/0, sc.recvBuf, sc.recv.bytes,
                         /*sendOpCount=*/0, /*recvOpCount=*/0, tasks));

  auto works = sc.works();
  ASSERT_EQ(1u, works.size());
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nRecvChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, countOneBits(sc.send.channelMask));
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, countOneBits(sc.recv.channelMask));
}
