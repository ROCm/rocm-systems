/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// scheduleP2pTasksToPlan: self pairs, round budgets and per-round kernel-argument fitting.
// Included into enqueue-test.cc's translation unit; see README.md.

namespace {
// Rank 0 of two with one p2p task queued to itself; round 0 pairs rank 0 with itself.
struct SelfP2pScene {
  CollTaskComm cc;
  std::vector<ncclKernelPlanner::Peer> peers{2};
  std::vector<std::remove_pointer_t<decltype(ncclComm::p2pSchedule)>> schedule{2};
  ncclTaskP2p task{};
  ncclKernelPlan plan{};
  ncclKernelPlanBudget budget{};
  SelfP2pScene() {
    ncclComm* c = cc.get();
    c->nRanks = 2;
    c->p2pnChannels = 2;
    c->p2pnChannelsPerPeer = 1;
    c->planner.peers = peers.data();
    c->planner.nTasksP2p = 1;
    schedule[1] = {1, 1};
    c->p2pSchedule = schedule.data();
    plan.kernelSpecialized = true;
  }
  ncclResult_t Run(std::string* log) {
    int epoch = 0;
    int round = 0;
    ncclResult_t rc = ncclSuccess;
    *log = RcclUnitTesting::CaptureLog([&] { rc = scheduleP2pTasksToPlan(cc.get(), &epoch, &round, &plan, &budget); });
    return rc;
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_UnpairedSelfSendOrRecv_IsInvalidUsage) {
  for (bool send : {true, false}) {
    SelfP2pScene sc;
    ncclIntruQueueEnqueue(send ? &sc.peers[0].sendQueue : &sc.peers[0].recvQueue, &sc.task);
    std::string log;
    EXPECT_EQ(ncclInvalidUsage, sc.Run(&log));
    const char* warn = send ? "Trying to send to self without a matching recv"
                            : "Trying to recv to self without a matching send";
    EXPECT_TRUE(RcclUnitTesting::LogHas(log, warn)) << log;
  }
}

namespace {
// Rank 0 of one with a grouped send+recv to itself, the world-size-1 all_to_all shape (ROCM-33800).
struct SelfPairBudgetScene {
  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/1250};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclKernelPlanner::Peer> peers{1};
  std::vector<std::remove_pointer_t<decltype(ncclComm::p2pSchedule)>> schedule{1};
  char sendBuf[64]{};
  char recvBuf[64]{};
  ncclTaskP2p sendTask{};
  ncclTaskP2p recvTask{};
  ncclKernelPlanBudget budget{};

  explicit SelfPairBudgetScene(int channelsPerPeer, bool inPlace = false) {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = 1;
    c->p2pnChannels = channelsPerPeer;
    c->p2pnChannelsPerPeer = channelsPerPeer;
    c->p2pChunkSize = 128 << 10;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 1 << 20;
    c->workArgsBytes = ncclMaxKernelArgsSize();
    c->workFifoBytes = 1 << 20;
    SetSingleGpuArch(topo.get(), "gfx1250");
    c->topo = topo.get();
    c->planner.peers = peers.data();
    schedule[0] = {0, 0};
    c->p2pSchedule = schedule.data();
    initTask(&sendTask, ncclFuncSend, sendBuf);
    initTask(&recvTask, ncclFuncRecv, inPlace ? sendBuf : recvBuf);
    ncclIntruQueueEnqueue(&peers[0].sendQueue, &sendTask);
    ncclIntruQueueEnqueue(&peers[0].recvQueue, &recvTask);
    c->planner.nTasksP2p = 2;
    c->planner.nTasksP2pSend = 1;
    c->planner.nTasksP2pRecv = 1;
    bp.p()->kernelSpecialized = true;
    budget.inArgsBytes = c->workArgsBytes - sizeof(struct ncclDevKernelArgs);
    budget.outArgsBytes = c->workFifoBytes / 2;
  }
  // Splits into one 16 KiB minimum part per channel at 256 channels; the host path never reads the buffers.
  static constexpr size_t kBytes = 4 << 20;
  static void initTask(ncclTaskP2p* task, ncclFunc_t func, char* buf) {
    task->func = func;
    task->collAPI = func;
    task->buff = buf;
    task->bytes = kBytes;
    task->maxCTAs = MAXCHANNELS;  // p2pTaskAppend's default for a plain send/recv
  }
  ncclResult_t Schedule(std::string* log) {
    int epoch = 0;
    int round = 0;
    ncclResult_t rc = ncclSuccess;
    *log = RcclUnitTesting::CaptureLog(
        [&] { rc = scheduleP2pTasksToPlan(bp.c(), &epoch, &round, bp.p(), &budget); });
    return rc;
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_SelfPair256ChannelsDefaultArgs_SchedulesInOnePlan) {
  SelfPairBudgetScene sc(/*channelsPerPeer=*/256);
  std::string log;
  ASSERT_EQ(ncclSuccess, sc.Schedule(&log)) << log;
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p) << "the pair must leave the planner in this plan";
  EXPECT_EQ(ssize_t(sizeof(struct ncclDevWorkP2p)), ssize_t(sc.bp.p()->workBytes));
  EXPECT_EQ(256, sc.bp.p()->nWorkBatches) << "one batch per channel part";
}

TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_RoundDoesNotFitEmptyPlan_IsInvalidUsage) {
  SelfPairBudgetScene sc(/*channelsPerPeer=*/256);
  sc.budget.inArgsBytes = 255 * kBatch;  // one batch short of a full round
  std::string log;
  EXPECT_EQ(ncclInvalidUsage, sc.Schedule(&log));
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "does not fit an empty kernel plan")) << log;
  EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p);
}

TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_RoundExactlyFillsEmptyPlan_Schedules) {
  SelfPairBudgetScene sc(/*channelsPerPeer=*/256);
  sc.budget.inArgsBytes = 256 * kBatch;  // exactly one batch per channel
  std::string log;
  ASSERT_EQ(ncclSuccess, sc.Schedule(&log)) << log;
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
  EXPECT_EQ(256, sc.bp.p()->nWorkBatches);
}

TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_RoundDoesNotFitPartialPlan_DefersToNextPlan) {
  SelfPairBudgetScene sc(/*channelsPerPeer=*/256);
  sc.bp.p()->nWorkBatches = 1;  // earlier work already in this plan
  sc.budget.inArgsBytes = 256 * kBatch;
  std::string log;
  EXPECT_EQ(ncclSuccess, sc.Schedule(&log)) << log;
  EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p) << "the round waits for a fresh plan";
}

// ---------------------------------------------------------------------------
// Part count, channel stride and round base on a single-node MLOPart comm whose halving loop
// (paths.cc) took the per-peer count from 16 to 4. The device keeps the halved count as its
// channel stride; only gather places the unhalved count as parts (ROCM-33716).
// ---------------------------------------------------------------------------
namespace {
constexpr int kHalvedStride = 4;
constexpr int kUnhalvedParts = 16;
constexpr int kHalvedScale = kUnhalvedParts / kHalvedStride;

void SetHalvedMloPart(ncclComm* c) {
  c->nNodes = 1;
  c->hasMloPart = true;
  c->p2pnChannelsPerPeer = kHalvedStride;
  c->p2pnChannelsPerPeerBase = kUnhalvedParts;
}
}  // namespace

TEST_F(EnqueueMicrotest, P2pPartCount_HalvedMloPart_GatherKeepsTheUnhalvedCount) {
  CollTaskComm cc;
  SetHalvedMloPart(cc.get());
  EXPECT_EQ(kUnhalvedParts, rcclP2pPartCount(cc.get(), ncclFuncGather));
  EXPECT_EQ(kHalvedScale, rcclP2pBaseScale(cc.get(), ncclFuncGather));
  EXPECT_EQ(kUnhalvedParts, rcclP2pTaskParts(cc.get(), ncclFuncGather, /*peer=*/1));
}

// Grouped send/recv to many peers behaves like alltoall, and its per-peer count is not known per
// rank, so send/recv takes the halved stride like alltoall does.
TEST_F(EnqueueMicrotest, P2pPartCount_HalvedMloPart_SendRecvTakeTheHalvedStride) {
  CollTaskComm cc;
  SetHalvedMloPart(cc.get());
  for (ncclFunc_t f : {ncclFuncSend, ncclFuncRecv, ncclFuncSendRecv}) {
    EXPECT_EQ(kHalvedStride, rcclP2pPartCount(cc.get(), f)) << "collAPI=" << int(f);
    EXPECT_EQ(1, rcclP2pBaseScale(cc.get(), f)) << "collAPI=" << int(f);
    EXPECT_EQ(kHalvedStride, rcclP2pTaskParts(cc.get(), f, /*peer=*/1)) << "collAPI=" << int(f);
  }
}

TEST_F(EnqueueMicrotest, P2pPartCount_HalvedMloPart_AllToAllFamilyAndScatterKeepTheHalvedStride) {
  CollTaskComm cc;
  SetHalvedMloPart(cc.get());
  for (ncclFunc_t f : {ncclFuncAlltoAll, ncclFuncAlltoAllv, ncclFuncScatter}) {
    EXPECT_EQ(kHalvedStride, rcclP2pPartCount(cc.get(), f)) << "collAPI=" << int(f);
    EXPECT_EQ(1, rcclP2pBaseScale(cc.get(), f)) << "collAPI=" << int(f);
  }
}

TEST_F(EnqueueMicrotest, P2pPartCount_NotHalved_EveryCollectiveUsesThePerPeerCount) {
  // Each condition switches the exemption off on its own, so a comm the loop did not halve behaves
  // exactly as before the Base count existed.
  struct Case {
    const char* what;
    void (*mutate)(ncclComm*);
  } cases[] = {
    {"not MLOPart", [](ncclComm* c) { c->hasMloPart = false; }},
    {"multi-node", [](ncclComm* c) { c->nNodes = 2; }},
    {"loop did not halve", [](ncclComm* c) { c->p2pnChannelsPerPeerBase = c->p2pnChannelsPerPeer; }},
    {"Base never set", [](ncclComm* c) { c->p2pnChannelsPerPeerBase = 0; }},
  };
  for (const Case& cs : cases) {
    CollTaskComm cc;
    SetHalvedMloPart(cc.get());
    cs.mutate(cc.get());
    for (ncclFunc_t f : {ncclFuncGather, ncclFuncSend, ncclFuncRecv, ncclFuncSendRecv, ncclFuncAlltoAll,
                         ncclFuncAlltoAllv, ncclFuncScatter}) {
      EXPECT_EQ(kHalvedStride, rcclP2pPartCount(cc.get(), f)) << cs.what << " collAPI=" << int(f);
      EXPECT_EQ(1, rcclP2pBaseScale(cc.get(), f)) << cs.what << " collAPI=" << int(f);
    }
  }
}

TEST_F(EnqueueMicrotest, P2pWorkBase_HalvedMloPart_GatherRoundIsScaledAndAllToAllRoundIsNot) {
  SetBatchParam(-1);
  CollTaskComm cc;
  SetHalvedMloPart(cc.get());
  ncclTaskP2p gather{}, a2a{};
  gather.collAPI = ncclFuncGather;
  a2a.collAPI = ncclFuncAlltoAll;
  const int round = 3;
  // Tasks are {recv, send}; a missing direction does not take part and follows the other one.
  ncclTaskP2p* gatherRecv[2] = {&gather, nullptr};
  ncclTaskP2p* gatherSend[2] = {nullptr, &gather};
  ncclTaskP2p* gatherBoth[2] = {&gather, &gather};
  ncclTaskP2p* a2aBoth[2] = {&a2a, &a2a};
  for (int dir = 0; dir < 2; dir++) {
    EXPECT_EQ(round * kHalvedScale, rcclP2pWorkBase(cc.get(), round, gatherRecv, dir)) << dir;
    EXPECT_EQ(round * kHalvedScale, rcclP2pWorkBase(cc.get(), round, gatherSend, dir)) << dir;
    EXPECT_EQ(round * kHalvedScale, rcclP2pWorkBase(cc.get(), round, gatherBoth, dir)) << dir;
    EXPECT_EQ(round, rcclP2pWorkBase(cc.get(), round, a2aBoth, dir)) << dir;
  }
}

// Gather or send/recv paired with scatter, alltoall or alltoallv in one round. Each direction keeps
// the base of its own collective, so the two ends of a message agree: the end that only sends a
// gather message and the end that receives it in a pair with a scatter message pick the same base.
TEST_F(EnqueueMicrotest, P2pWorkBase_HalvedMloPart_MixedPairKeepsEachDirectionsOwnBase) {
  SetBatchParam(-1);
  CollTaskComm cc;
  SetHalvedMloPart(cc.get());
  ncclTaskP2p gather{}, scatter{};
  gather.collAPI = ncclFuncGather;
  scatter.collAPI = ncclFuncScatter;
  const int round = 3;
  ncclTaskP2p* root[2] = {&gather, &scatter};  // recv the gather, send the scatter
  ncclTaskP2p* leafGather[2] = {nullptr, &gather};    // the end of the gather message
  ncclTaskP2p* leafScatter[2] = {&scatter, nullptr};  // the end of the scatter message
  EXPECT_EQ(round * kHalvedScale, rcclP2pWorkBase(cc.get(), round, root, /*dir=*/0));
  EXPECT_EQ(round, rcclP2pWorkBase(cc.get(), round, root, /*dir=*/1));
  EXPECT_EQ(rcclP2pWorkBase(cc.get(), round, root, 0), rcclP2pWorkBase(cc.get(), round, leafGather, 1));
  EXPECT_EQ(rcclP2pWorkBase(cc.get(), round, root, 1), rcclP2pWorkBase(cc.get(), round, leafScatter, 0));

  // User send/recv next to alltoallv: both take the stride, so both use the unscaled round.
  ncclTaskP2p send{}, a2av{};
  send.collAPI = ncclFuncSend;
  a2av.collAPI = ncclFuncAlltoAllv;
  ncclTaskP2p* mixed[2] = {&a2av, &send};
  EXPECT_EQ(round, rcclP2pWorkBase(cc.get(), round, mixed, 0));
  EXPECT_EQ(round, rcclP2pWorkBase(cc.get(), round, mixed, 1));
}

TEST_F(EnqueueMicrotest, P2pWorkBase_NotHalved_IsTheRoundForEveryCollective) {
  SetBatchParam(-1);
  CollTaskComm cc;
  SetHalvedMloPart(cc.get());
  cc.get()->hasMloPart = false;
  ncclTaskP2p gather{}, a2a{};
  gather.collAPI = ncclFuncGather;
  a2a.collAPI = ncclFuncAlltoAll;
  ncclTaskP2p* tasks[2] = {&gather, &a2a};
  for (int dir = 0; dir < 2; dir++) EXPECT_EQ(5, rcclP2pWorkBase(cc.get(), /*p2pRound=*/5, tasks, dir)) << dir;
}

// The work of such a pair carries one base per direction, runs on the union of the two direction's
// channels, and keeps the alltoall direction within its own (smaller) block.
TEST_F(EnqueueMicrotest, AddP2pToPlan_HalvedMloPartMixedPair_PlacesEachDirectionFromItsOwnBase) {
  SetBatchParam(-1);
  Gfx1250AddP2pScene sc(/*nChannels=*/64, /*channelsPerPeer=*/kHalvedStride);
  ncclComm* c = sc.bp.c();
  SetHalvedMloPart(c);
  sc.recvTask.collAPI = ncclFuncGather;  // recv from the gather: 16 parts, scaled base
  sc.sendTask.collAPI = ncclFuncScatter;  // send of the scatter: the 4-part stride, unscaled base
  constexpr int kRound = 3;
  constexpr ssize_t kBytes = ssize_t(64) << 20;
  g_proxySaveOpJustInquire = true;
  struct ncclTaskP2p* tasks[2] = {&sc.recvTask, &sc.sendTask};
  ASSERT_EQ(ncclSuccess, addP2pToPlan(c, sc.bp.p(), /*nChannelsMin=*/kHalvedStride, /*nChannelsMax=*/kUnhalvedParts,
                                      kRound, /*sendRank=*/1, sc.sendMem, kBytes, /*recvRank=*/1, sc.recvMem, kBytes,
                                      /*sendOpCount=*/0, /*recvOpCount=*/0, tasks));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(kRound, work->channelBase);
  EXPECT_EQ(kRound * kHalvedScale, work->recvChannelBase);
  EXPECT_EQ(kHalvedStride, work->nSendChannels);
  EXPECT_EQ(kUnhalvedParts, work->nRecvChannels);

  uint64_t expected = 0;
  for (int part = 0; part < kHalvedStride; part++) {
    expected |= uint64_t(1) << ncclP2pChannelForPart(64, kRound, part, kHalvedStride, 1, 0);
  }
  for (int part = 0; part < kUnhalvedParts; part++) {
    expected |= uint64_t(1) << ncclP2pChannelForPart(64, kRound * kHalvedScale, part, kHalvedStride, 1, 0);
  }
  EXPECT_EQ(expected, sc.bp.p()->channelMask.masks[0]);
  // One batch per channel of the union: 16 gather channels plus 4 disjoint scatter channels.
  EXPECT_EQ(kUnhalvedParts + kHalvedStride, sc.bp.p()->nWorkBatches);
  // Each channel's proxy ops follow the direction that owns it: recv ops on the gather block only, send ops
  // on the scatter block only, each with its own direction's part count.
  uint64_t recvBlock = 0, sendBlock = 0;
  for (int part = 0; part < kUnhalvedParts; part++) {
    recvBlock |= uint64_t(1) << ncclP2pChannelForPart(64, kRound * kHalvedScale, part, kHalvedStride, 1, 0);
  }
  for (int part = 0; part < kHalvedStride; part++) {
    sendBlock |= uint64_t(1) << ncclP2pChannelForPart(64, kRound, part, kHalvedStride, 1, 0);
  }
  for (int ch = 0; ch < 64; ch++) {
    int sendOps = 0, recvOps = 0;
    for (ncclProxyOp* op = ChannelProxyHead(sc.bp, ch); op != nullptr; op = op->enqNext) {
      if (op->pattern == ncclPatternSend) {
        sendOps++;
        EXPECT_EQ(kHalvedStride, op->nChannels) << "channel " << ch;
      } else if (op->pattern == ncclPatternRecv) {
        recvOps++;
        EXPECT_EQ(kUnhalvedParts, op->nChannels) << "channel " << ch;
      }
    }
    EXPECT_EQ((sendBlock >> ch) & 1, uint64_t(sendOps)) << "send ops on channel " << ch;
    EXPECT_EQ((recvBlock >> ch) & 1, uint64_t(recvOps)) << "recv ops on channel " << ch;
  }
  // The device sizes the pool from nP2pChannelsLog2 (sendrecv.h), so 64 channels must read back as 6.
  EXPECT_EQ(6, work->nP2pChannelsLog2);
  // The device sees the same parts on each channel it was given: it inverts the mapping with the pool size
  // from the work item and the base of the direction (send: channelBase, recv: recvChannelBase).
  const int devicePool = 1 << work->nP2pChannelsLog2;
  for (int part = 0; part < kHalvedStride; part++) {
    int ch = ncclP2pChannelForPart(64, work->channelBase, part, kHalvedStride, 1, 0);
    EXPECT_EQ(part, ncclP2pChannelToPart(devicePool, work->channelBase, ch, kHalvedStride, 1, 0));
  }
  for (int part = 0; part < kUnhalvedParts; part++) {
    int ch = ncclP2pChannelForPart(64, work->recvChannelBase, part, kHalvedStride, 1, 0);
    EXPECT_EQ(part, ncclP2pChannelToPart(devicePool, work->recvChannelBase, ch, kHalvedStride, 1, 0));
  }
}

// Same direction bases in the plain (unmixed) case: one base for both, as before.
TEST_F(EnqueueMicrotest, AddP2pToPlan_HalvedMloPartUniformPair_BothDirectionsShareTheBase) {
  SetBatchParam(-1);
  Gfx1250AddP2pScene sc(/*nChannels=*/64, /*channelsPerPeer=*/kHalvedStride);
  ncclComm* c = sc.bp.c();
  SetHalvedMloPart(c);
  sc.recvTask.collAPI = ncclFuncGather;
  sc.sendTask.collAPI = ncclFuncGather;
  constexpr int kRound = 2;
  constexpr ssize_t kBytes = ssize_t(64) << 20;
  struct ncclTaskP2p* tasks[2] = {&sc.recvTask, &sc.sendTask};
  ASSERT_EQ(ncclSuccess, addP2pToPlan(c, sc.bp.p(), kUnhalvedParts, kUnhalvedParts, kRound, 1, sc.sendMem, kBytes, 1,
                                      sc.recvMem, kBytes, 0, 0, tasks));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(kRound * kHalvedScale, work->channelBase);
  EXPECT_EQ(work->channelBase, work->recvChannelBase);
  EXPECT_EQ(kUnhalvedParts, work->nSendChannels);
  EXPECT_EQ(kUnhalvedParts, work->nRecvChannels);
}

// A self pair on a halved comm: the gather send places the 16 unhalved parts and the alltoallv recv
// the 4-part stride. The self copy (sendrecv.h isCopy) writes each send part into the recv part on the
// same channel, so both directions must split the bytes into the same parts on the same channels: one
// part count and one base. Otherwise the recv part on a channel past the stride gets the send bytes.
TEST_F(EnqueueMicrotest, AddP2pToPlan_HalvedMloPartSelfPair_BothDirectionsSplitTheSamePartsOnTheSameChannels) {
  SetBatchParam(-1);
  Gfx1250AddP2pScene sc(/*nChannels=*/64, /*channelsPerPeer=*/kHalvedStride);
  ncclComm* c = sc.bp.c();
  SetHalvedMloPart(c);
  c->rank = 0;
  sc.sendTask.collAPI = ncclFuncGather;
  sc.recvTask.collAPI = ncclFuncAlltoAllv;
  constexpr int kRound = 3;
  constexpr ssize_t kBytes = ssize_t(64) << 20;
  struct ncclTaskP2p* tasks[2] = {&sc.recvTask, &sc.sendTask};
  ASSERT_EQ(ncclSuccess, addP2pToPlan(c, sc.bp.p(), /*nChannelsMin=*/kHalvedStride, /*nChannelsMax=*/kUnhalvedParts,
                                      kRound, /*sendRank=*/0, sc.sendMem, kBytes, /*recvRank=*/0, sc.recvMem, kBytes,
                                      /*sendOpCount=*/0, /*recvOpCount=*/0, tasks));
  auto* work = sc.p2pWork();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(kHalvedStride, work->nSendChannels);
  EXPECT_EQ(work->nSendChannels, work->nRecvChannels);
  EXPECT_EQ(work->channelBase, work->recvChannelBase);
  EXPECT_EQ(kRound * kHalvedScale, work->channelBase);
}

// A pair capped by maxCTAs places at most maxCTAs parts, so it must reserve no more batches than
// that, on any comm. Reserving the full part count made such a pair fail on a plan it fits.
TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_MaxCtasBelowPerPeer_ReservesOnlyTheChannelsItPlaces) {
  SelfPairBudgetScene sc(/*channelsPerPeer=*/8);
  sc.sendTask.maxCTAs = 2;
  sc.recvTask.maxCTAs = 2;
  sc.budget.inArgsBytes = 2 * kBatch;  // exactly the batches the pair places
  std::string log;
  ASSERT_EQ(ncclSuccess, sc.Schedule(&log)) << log;
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
  EXPECT_EQ(2, sc.bp.p()->nWorkBatches);
}

// Gather places the unhalved count on a halved comm; the same pair as alltoall places the stride.
TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_HalvedMloPart_GatherPlacesTheUnhalvedPartsAndAllToAllTheStride) {
  struct Case {
    ncclFunc_t collAPI;
    int expectedBatches;
  } cases[] = {{ncclFuncGather, kUnhalvedParts}, {ncclFuncAlltoAll, kHalvedStride}};
  for (const Case& cs : cases) {
    SetBatchParam(-1);
    SelfPairBudgetScene sc(/*channelsPerPeer=*/kHalvedStride);
    ncclComm* c = sc.bp.c();
    SetHalvedMloPart(c);
    c->p2pnChannels = 64;
    sc.sendTask.collAPI = cs.collAPI;
    sc.recvTask.collAPI = cs.collAPI;
    sc.budget.inArgsBytes = cs.expectedBatches * kBatch;  // exactly what the pair places
    std::string log;
    ASSERT_EQ(ncclSuccess, sc.Schedule(&log)) << "collAPI=" << int(cs.collAPI) << " " << log;
    EXPECT_EQ(0, c->planner.nTasksP2p);
    EXPECT_EQ(cs.expectedBatches, sc.bp.p()->nWorkBatches) << "collAPI=" << int(cs.collAPI);
  }
}


// A mixed pair runs on the union of its two directions' channel blocks. On a halved comm a gather's
// block (scaled base) and a scatter's (unscaled base) can be disjoint, so the pair places more
// batches than either direction's part count. Rank 0, round 3, stride 4, Base 16: the gather
// receive takes channels 48..63 and the scatter send channels 12..15, 20 channels in all.
namespace {
struct MixedPairScheduleScene {
  Gfx1250AddP2pScene sc{/*nChannels=*/64, /*channelsPerPeer=*/kHalvedStride};
  std::vector<ncclKernelPlanner::Peer> peers{4};
  std::vector<std::remove_pointer_t<decltype(ncclComm::p2pSchedule)>> schedule{4};
  ncclKernelPlanBudget budget{};
  static constexpr int kRound = 3;

  MixedPairScheduleScene(ncclFunc_t recvColl, ncclFunc_t sendColl) {
    ncclComm* c = sc.bp.c();
    SetHalvedMloPart(c);
    c->workArgsBytes = ncclMaxKernelArgsSize();
    c->workFifoBytes = 1 << 20;
    c->planner.peers = peers.data();
    schedule[kRound] = {/*sendRank=*/1, /*recvRank=*/1};
    c->p2pSchedule = schedule.data();
    sc.recvTask.collAPI = recvColl;
    sc.sendTask.collAPI = sendColl;
    for (ncclTaskP2p* task : {&sc.recvTask, &sc.sendTask}) {
      task->bytes = ssize_t(64) << 20;
      task->maxCTAs = MAXCHANNELS;
    }
    sc.recvTask.buff = sc.recvMem;
    sc.sendTask.buff = sc.sendMem;
    ncclIntruQueueEnqueue(&peers[1].sendQueue, &sc.sendTask);
    ncclIntruQueueEnqueue(&peers[1].recvQueue, &sc.recvTask);
    c->planner.nTasksP2p = 2;
    c->planner.nTasksP2pSend = 1;
    c->planner.nTasksP2pRecv = 1;
    sc.bp.p()->kernelSpecialized = true;
    budget.inArgsBytes = c->workArgsBytes - sizeof(struct ncclDevKernelArgs);
    budget.outArgsBytes = c->workFifoBytes / 2;
  }
  ncclResult_t Schedule(std::string* log) {
    int epoch = 0;
    int round = kRound;
    ncclResult_t rc = ncclSuccess;
    *log = RcclUnitTesting::CaptureLog(
        [&] { rc = scheduleP2pTasksToPlan(sc.bp.c(), &epoch, &round, sc.bp.p(), &budget); });
    return rc;
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_HalvedMloPartGatherScatterPair_ReservesTheUnionOfBothBlocks) {
  SetBatchParam(-1);
  constexpr int kUnionBatches = kUnhalvedParts + kHalvedStride;
  {
    // One batch short of the union: the reservation must refuse it, not place 20 batches in room for 19.
    MixedPairScheduleScene sc(ncclFuncGather, ncclFuncScatter);
    sc.budget.inArgsBytes = (kUnionBatches - 1) * kBatch;
    std::string log;
    EXPECT_EQ(ncclInvalidUsage, sc.Schedule(&log));
    EXPECT_TRUE(RcclUnitTesting::LogHas(log, "does not fit an empty kernel plan")) << log;
    EXPECT_EQ(2, sc.sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(0, sc.sc.bp.p()->nWorkBatches);
  }
  {
    MixedPairScheduleScene sc(ncclFuncGather, ncclFuncScatter);
    sc.budget.inArgsBytes = kUnionBatches * kBatch;  // exactly the batches the pair places
    std::string log;
    ASSERT_EQ(ncclSuccess, sc.Schedule(&log)) << log;
    EXPECT_EQ(0, sc.sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(kUnionBatches, sc.sc.bp.p()->nWorkBatches);
  }
  {
    // A plan that already holds a batch has no room for the union either, so the round waits.
    MixedPairScheduleScene sc(ncclFuncGather, ncclFuncScatter);
    sc.sc.bp.p()->nWorkBatches = 1;
    sc.budget.inArgsBytes = kUnionBatches * kBatch;
    std::string log;
    EXPECT_EQ(ncclSuccess, sc.Schedule(&log)) << log;
    EXPECT_EQ(2, sc.sc.bp.c()->planner.nTasksP2p) << "the round waits for a fresh plan";
  }
}

// The same pair from one collective on both ends keeps one block per direction, so it still reserves
// only that block: the union adds nothing there.
TEST_F(EnqueueMicrotest, ScheduleP2pTasksToPlan_HalvedMloPartUniformPair_ReservesOneBlock) {
  SetBatchParam(-1);
  struct Case {
    ncclFunc_t collAPI;
    int expectedBatches;
  } cases[] = {{ncclFuncGather, kUnhalvedParts}, {ncclFuncScatter, kHalvedStride}};
  for (const Case& cs : cases) {
    MixedPairScheduleScene sc(cs.collAPI, cs.collAPI);
    sc.budget.inArgsBytes = cs.expectedBatches * kBatch;
    std::string log;
    ASSERT_EQ(ncclSuccess, sc.Schedule(&log)) << "collAPI=" << int(cs.collAPI) << " " << log;
    EXPECT_EQ(0, sc.sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(cs.expectedBatches, sc.sc.bp.p()->nWorkBatches) << "collAPI=" << int(cs.collAPI);
  }
}

// The reservation helper itself: union for a peer pair, one block of the smaller part count for a self pair,
// and each direction bounded by pairChannelsMax.
TEST_F(EnqueueMicrotest, P2pPairReservationChannels_HalvedMloPart_UnionForPeerPairOneBlockForSelfPair) {
  SetBatchParam(-1);
  Gfx1250AddP2pScene sc(/*nChannels=*/64, /*channelsPerPeer=*/kHalvedStride);
  ncclComm* c = sc.bp.c();
  SetHalvedMloPart(c);
  sc.recvTask.collAPI = ncclFuncGather;
  sc.sendTask.collAPI = ncclFuncScatter;
  constexpr int kRound = 3;
  EXPECT_EQ(kUnhalvedParts + kHalvedStride,
            rcclP2pPairReservationChannels(c, &sc.recvTask, &sc.sendTask, kRound, kUnhalvedParts, /*selfPair=*/false));
  EXPECT_EQ(kHalvedStride,
            rcclP2pPairReservationChannels(c, &sc.recvTask, &sc.sendTask, kRound, kUnhalvedParts, /*selfPair=*/true));
  // Capped to 8 parts per direction: 8 gather channels from base 12, 4 scatter channels from base 3.
  EXPECT_EQ(8 + kHalvedStride,
            rcclP2pPairReservationChannels(c, &sc.recvTask, &sc.sendTask, kRound, 8, /*selfPair=*/false));
  // A lone direction reserves its own parts, and never less than one.
  EXPECT_EQ(kUnhalvedParts,
            rcclP2pPairReservationChannels(c, &sc.recvTask, nullptr, kRound, kUnhalvedParts, /*selfPair=*/false));
  EXPECT_EQ(1, rcclP2pPairReservationChannels(c, nullptr, nullptr, kRound, kUnhalvedParts, /*selfPair=*/false));
}


TEST_F(EnqueueMicrotest, LaunchPrepare_P2pRoundNeverFits_ReturnsErrorInsteadOfSpinning) {
  SelfPairBudgetScene sc(/*channelsPerPeer=*/256);
  sc.bp.c()->workArgsBytes = sizeof(struct ncclDevKernelArgs) + 255 * kBatch;
  ncclResult_t rc = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { rc = ncclLaunchPrepare(sc.bp.c()); });
  EXPECT_EQ(ncclInvalidUsage, rc);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "does not fit an empty kernel plan")) << log;
}

TEST_F(EnqueueMicrotest, LaunchPrepare_InPlaceSelfPairOnly_ReturnsEmptyPlanToPool) {
  // An in-place self pair with P2P batching off is consumed without work, leaving an empty plan.
  SelfPairBudgetScene sc(/*channelsPerPeer=*/1, /*inPlace=*/true);
  ASSERT_EQ(ncclSuccess, ncclLaunchPrepare(sc.bp.c()));
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
  EXPECT_NE(nullptr, sc.bp.c()->memPool_ncclKernelPlan.head) << "the empty plan must go back to the pool";
}

// ===========================================================================
// scheduleP2pTasksToPlan -- per-round kernel-argument budget.
// A round emits one work item and at most one new batch per channel. Reserving
// more than that moved the last round of a 4-rank, 64-channel-per-peer AllToAll
// into a second kernel launch.
// ===========================================================================

namespace {
struct AllToAllPlanScene {
  static constexpr int kRanks = 4;
  static constexpr int kChannelsPerPeer = 64;
  static constexpr int kP2pChannels = kRanks * kChannelsPerPeer;

  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/942};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclComm::P2pSchedulePair> rounds = std::vector<ncclComm::P2pSchedulePair>(kRanks);
  std::vector<ncclKernelPlanner::Peer> plannerPeers = std::vector<ncclKernelPlanner::Peer>(kRanks);
  std::vector<ncclChannelPeer> channelPeers = std::vector<ncclChannelPeer>(kRanks);
  std::vector<ncclChannelPeer*> peerSlots = std::vector<ncclChannelPeer*>(kRanks);
  std::vector<ncclTaskP2p> sends = std::vector<ncclTaskP2p>(kRanks);
  std::vector<ncclTaskP2p> recvs = std::vector<ncclTaskP2p>(kRanks);
  std::vector<char> sendBufs = std::vector<char>(kRanks);
  std::vector<char> recvBufs = std::vector<char>(kRanks);

  AllToAllPlanScene() {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = kRanks;
    c->p2pnChannels = kP2pChannels;
    c->p2pnChannelsPerPeer = kChannelsPerPeer;
    c->p2pChannelShiftSize = 0;
    c->p2pChunkSize = 512 << 10;
    c->buffSizes[NCCL_PROTO_SIMPLE] = 4 << 20;
    SetSingleGpuArch(topo.get(), "gfx942");
    c->topo = topo.get();

    for (int round = 0; round < kRanks; ++round) {
      rounds[round].sendRank = round;
      rounds[round].recvRank = (kRanks - round) % kRanks;
    }
    c->p2pSchedule = rounds.data();
    c->planner.peers = plannerPeers.data();
    for (int peer = 0; peer < kRanks; ++peer) peerSlots[peer] = &channelPeers[peer];
    for (int ch = 0; ch < kP2pChannels; ++ch) c->channels[ch].peers = peerSlots.data();

    for (int peer = 0; peer < kRanks; ++peer) {
      for (ncclTaskP2p* t : {&sends[peer], &recvs[peer]}) {
        t->collAPI = ncclFuncAlltoAll;
        t->bytes = size_t(1) << 30;
        t->maxCTAs = MAXCHANNELS;
      }
      sends[peer].func = ncclFuncSend;
      sends[peer].buff = &sendBufs[peer];
      recvs[peer].func = ncclFuncRecv;
      recvs[peer].buff = &recvBufs[peer];
      ncclIntruQueueEnqueue(&plannerPeers[peer].sendQueue, &sends[peer]);
      ncclIntruQueueEnqueue(&plannerPeers[peer].recvQueue, &recvs[peer]);
    }
    c->planner.nTasksP2p = 2 * kRanks;
    c->planner.nTasksP2pSend = kRanks;
    c->planner.nTasksP2pRecv = kRanks;
  }

  ncclResult_t schedule(ssize_t inArgsBytes, ssize_t outArgsBytes = ssize_t(1) << 30) {
    ncclKernelPlanBudget budget = MakeBudget(inArgsBytes, outArgsBytes);
    int epoch = 0, round = 0;
    return scheduleP2pTasksToPlan(bp.c(), &epoch, &round, bp.p(), &budget);
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, ScheduleP2p_FourRoundsOf64Channels_FitOneKernelLaunch) {
  AllToAllPlanScene sc;
  const ssize_t inArgs = ssize_t(ncclMaxKernelArgsSize(sc.bp.c()->cudaArch)) - ssize_t(sizeof(struct ncclDevKernelArgs));
  ASSERT_GE(inArgs, ssize_t(AllToAllPlanScene::kP2pChannels) * kBatch)
      << "precondition: the kernel-argument budget holds one batch per channel";
  ASSERT_EQ(ncclSuccess, sc.schedule(inArgs));
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p) << "every AllToAll round must land in the first plan";
  EXPECT_EQ(AllToAllPlanScene::kP2pChannels, sc.bp.p()->nWorkBatches);
}

TEST_F(EnqueueMicrotest, ScheduleP2p_ReservesExactlyOneBatchPerChannelForTheNextRound) {
  // Three rounds use 192 batches. The fourth needs 64 more: one batch short must
  // defer it to the next plan, an exact fit must not.
  const int used = 3 * AllToAllPlanScene::kChannelsPerPeer;
  {
    AllToAllPlanScene sc;
    ASSERT_EQ(ncclSuccess, sc.schedule((used + AllToAllPlanScene::kChannelsPerPeer - 1) * kBatch));
    EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p) << "the fourth round's send and recv must wait";
    EXPECT_EQ(used, sc.bp.p()->nWorkBatches);
  }
  {
    AllToAllPlanScene sc;
    ASSERT_EQ(ncclSuccess, sc.schedule((used + AllToAllPlanScene::kChannelsPerPeer) * kBatch));
    EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(used + AllToAllPlanScene::kChannelsPerPeer, sc.bp.p()->nWorkBatches);
  }
}

TEST_F(EnqueueMicrotest, ScheduleP2p_ReservesExactlyOneWorkItemForTheNextRound) {
  const ssize_t inArgs = AllToAllPlanScene::kP2pChannels * kBatch;
  const ssize_t work = sizeof(struct ncclDevWorkP2p);
  {
    AllToAllPlanScene sc;
    ASSERT_EQ(ncclSuccess, sc.schedule(inArgs, 4 * work - 1));
    EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p) << "the fourth round's send and recv must wait";
    EXPECT_EQ(3 * work, sc.bp.p()->workBytes);
  }
  {
    AllToAllPlanScene sc;
    ASSERT_EQ(ncclSuccess, sc.schedule(inArgs, 4 * work));
    EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(4 * work, sc.bp.p()->workBytes);
  }
}
