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

// ===========================================================================
// Widened direct P2P (RCCL_P2P_DIRECT_MAX_CHANNELS). Each direction of a round
// uses the per-peer tile or the whole widened tile, chosen from its own size,
// so both ends of a transfer pick the same channels whatever else is grouped.
// ===========================================================================

TEST_F(EnqueueMicrotest, ScheduleP2p_SplitRound_QueuesTasksInWorkOrder) {
  ScopedHook profiler(g_profilerPluginLoaded, [] { return true; });  // pair ids and masks are profiler-only
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
    ASSERT_EQ(ncclSuccess, sc.schedule(512 * kBatch));
    ncclTaskP2p* first = ncclIntruQueueHead(&sc.bp.p()->p2pTaskQueue);
    ASSERT_EQ(&sc.send, first) << "the widened send is emitted first";
    ASSERT_EQ(&sc.recv, first->next);
    EXPECT_LT(sc.send.p2pPairId, sc.recv.p2pPairId);
  }
  {
    WidenedP2pScene sc(ncclFuncAlltoAll, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
    ASSERT_EQ(ncclSuccess, sc.schedule(512 * kBatch));
    ncclTaskP2p* first = ncclIntruQueueHead(&sc.bp.p()->p2pTaskQueue);
    ASSERT_EQ(&sc.recv, first) << "the widened receive is emitted first";
    ASSERT_EQ(&sc.send, first->next);
    EXPECT_LT(sc.recv.p2pPairId, sc.send.p2pPairId);
  }
}

// A split round after an earlier round in the same plan reorders only its own two tasks.
TEST_F(EnqueueMicrotest, ScheduleP2p_SplitRoundAfterAnEarlierRound_QueuesTasksInWorkOrder) {
  ScopedHook profiler(g_profilerPluginLoaded, [] { return true; });
  WidenedP2pScene sc(ncclFuncAlltoAll, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  ncclComm* c = sc.bp.c();
  // Round 1 sends to rank 1 and stays on the per-peer tile.
  char earlyBuf[8]{};
  ncclTaskP2p early = sc.send;
  early.collAPI = ncclFuncSend;
  early.root = 1;
  early.bytes = 1 << 20;
  early.buff = earlyBuf;
  ncclIntruQueueEnqueue(&sc.plannerPeers[1].sendQueue, &early);
  ncclIntruQueueEnqueue(&sc.plannerPeers[WidenedP2pScene::kSendRank].sendQueue, &sc.send);
  ncclIntruQueueEnqueue(&sc.plannerPeers[WidenedP2pScene::kRecvRank].recvQueue, &sc.recv);
  c->planner.nTasksP2p = 3;
  c->planner.nTasksP2pSend = 2;
  c->planner.nTasksP2pRecv = 1;
  ncclKernelPlanBudget budget = MakeBudget(512 * kBatch, /*out=*/ssize_t(1) << 30);
  int epoch = 0, round = 0;
  ASSERT_EQ(ncclSuccess, scheduleP2pTasksToPlan(c, &epoch, &round, sc.bp.p(), &budget));

  ncclTaskP2p* first = ncclIntruQueueHead(&sc.bp.p()->p2pTaskQueue);
  ASSERT_EQ(&early, first) << "the earlier round stays first";
  ASSERT_EQ(&sc.recv, first->next) << "the split round emits its widened receive first";
  ASSERT_EQ(&sc.send, first->next->next);
  EXPECT_EQ(nullptr, sc.send.next);
  EXPECT_EQ(&sc.send, sc.bp.p()->p2pTaskQueue.tail);
  EXPECT_EQ(3, sc.bp.p()->p2pTaskQueue.nElems);
}

TEST_F(EnqueueMicrotest, ScheduleP2p_WidenedSendRecvToEveryPeer_WithRoomForEveryRound_SharesBatchesInOneLaunch) {
  // ncclSend/ncclRecv to every peer, self included, as PyTorch all_to_all issues it. The self round
  // keeps a 64-channel tile. Non-self rounds widen, and overlapping widened rounds share batches.
  constexpr int kRanks = WidenedP2pScene::kRanks;
  constexpr ssize_t kBytes = ssize_t(256) << 20;
  WidenedP2pScene sc(ncclFuncSend, kBytes, ncclFuncRecv, kBytes);
  std::vector<ncclTaskP2p> sends(kRanks), recvs(kRanks);
  std::vector<char> bufs(2 * kRanks);
  ncclComm* c = sc.bp.c();
  for (int peer = 0; peer < kRanks; ++peer) {
    sends[peer] = sc.send;
    sends[peer].root = peer;
    sends[peer].buff = &bufs[2 * peer];
    recvs[peer] = sc.recv;
    recvs[peer].root = peer;
    recvs[peer].buff = &bufs[2 * peer + 1];
    ncclIntruQueueEnqueue(&sc.plannerPeers[peer].sendQueue, &sends[peer]);
    ncclIntruQueueEnqueue(&sc.plannerPeers[peer].recvQueue, &recvs[peer]);
  }
  c->planner.nTasksP2p = 2 * kRanks;
  c->planner.nTasksP2pSend = kRanks;
  c->planner.nTasksP2pRecv = kRanks;
  // A budget with room for every round, larger than the default 5 KiB arguments (see
  // ScheduleP2p_WidenedSendRecvToEveryPeer_DefaultBudgetSplitsTheLaunch). Sharing keeps it at 320 batches.
  ncclKernelPlanBudget budget = MakeBudget(512 * kBatch, /*out=*/ssize_t(1) << 30);
  int epoch = 0, round = 0;
  ASSERT_EQ(ncclSuccess, scheduleP2pTasksToPlan(c, &epoch, &round, sc.bp.p(), &budget));
  EXPECT_EQ(0, c->planner.nTasksP2p) << "every round must land in the first plan";
  EXPECT_EQ(320, sc.bp.p()->nWorkBatches);
  auto works = sc.works();
  ASSERT_EQ(size_t(kRanks), works.size());
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nRecvChannels);
}

TEST_F(EnqueueMicrotest, ScheduleP2p_WidenedSendRecvToEveryPeer_DefaultBudgetSplitsTheLaunch) {
  // The same group needs 320 batches, but the default kernel arguments hold 316. Two widened works at
  // most share a batch, so the first plan takes the self round and one widened round and the other two
  // widened rounds wait for the next launch.
  constexpr int kRanks = WidenedP2pScene::kRanks;
  constexpr ssize_t kBytes = ssize_t(256) << 20;
  WidenedP2pScene sc(ncclFuncSend, kBytes, ncclFuncRecv, kBytes);
  std::vector<ncclTaskP2p> sends(kRanks), recvs(kRanks);
  std::vector<char> bufs(2 * kRanks);
  ncclComm* c = sc.bp.c();
  for (int peer = 0; peer < kRanks; ++peer) {
    sends[peer] = sc.send;
    sends[peer].root = peer;
    sends[peer].buff = &bufs[2 * peer];
    recvs[peer] = sc.recv;
    recvs[peer].root = peer;
    recvs[peer].buff = &bufs[2 * peer + 1];
    ncclIntruQueueEnqueue(&sc.plannerPeers[peer].sendQueue, &sends[peer]);
    ncclIntruQueueEnqueue(&sc.plannerPeers[peer].recvQueue, &recvs[peer]);
  }
  c->planner.nTasksP2p = 2 * kRanks;
  c->planner.nTasksP2pSend = kRanks;
  c->planner.nTasksP2pRecv = kRanks;
  // As ncclLaunchPrepare derives it from the default kernel-argument storage.
  const ssize_t defaultInArgsBytes = ssize_t(ncclMaxKernelArgsSize()) - ssize_t(sizeof(ncclDevKernelArgs));
  ncclKernelPlanBudget budget = MakeBudget(defaultInArgsBytes, /*out=*/ssize_t(1) << 30);
  int epoch = 0, round = 0;
  ASSERT_EQ(ncclSuccess, scheduleP2pTasksToPlan(c, &epoch, &round, sc.bp.p(), &budget));
  EXPECT_EQ(2u, sc.works().size());
  EXPECT_EQ(192, sc.bp.p()->nWorkBatches);
  EXPECT_EQ(4, c->planner.nTasksP2p) << "two widened rounds wait for the next launch";
}

TEST_F(EnqueueMicrotest, ScheduleP2p_BelowWideTileToEveryPeer_ReservesAsWithoutWidening) {
  // 4 MiB with a 512 KiB step never reaches the widened tile, so every round reserves and emits the
  // per-peer tile: all four rounds fit the default budget in 256 batches, as with widening off.
  auto schedule = [](int64_t directMaxChannels, int* batches, int* waiting) {
    constexpr int kRanks = WidenedP2pScene::kRanks;
    constexpr ssize_t kBytes = ssize_t(4) << 20;
    WidenedP2pScene sc(ncclFuncSend, kBytes, ncclFuncRecv, kBytes);
    SetParam("RCCL_P2P_DIRECT_MAX_CHANNELS", directMaxChannels);
    std::vector<ncclTaskP2p> sends(kRanks), recvs(kRanks);
    std::vector<char> bufs(2 * kRanks);
    ncclComm* c = sc.bp.c();
    for (int peer = 0; peer < kRanks; ++peer) {
      sends[peer] = sc.send;
      sends[peer].root = peer;
      sends[peer].buff = &bufs[2 * peer];
      recvs[peer] = sc.recv;
      recvs[peer].root = peer;
      recvs[peer].buff = &bufs[2 * peer + 1];
      ncclIntruQueueEnqueue(&sc.plannerPeers[peer].sendQueue, &sends[peer]);
      ncclIntruQueueEnqueue(&sc.plannerPeers[peer].recvQueue, &recvs[peer]);
    }
    c->planner.nTasksP2p = 2 * kRanks;
    c->planner.nTasksP2pSend = kRanks;
    c->planner.nTasksP2pRecv = kRanks;
    const ssize_t defaultInArgsBytes = ssize_t(ncclMaxKernelArgsSize()) - ssize_t(sizeof(ncclDevKernelArgs));
    ncclKernelPlanBudget budget = MakeBudget(defaultInArgsBytes, /*out=*/ssize_t(1) << 30);
    int epoch = 0, round = 0;
    EXPECT_EQ(ncclSuccess, scheduleP2pTasksToPlan(c, &epoch, &round, sc.bp.p(), &budget));
    *batches = sc.bp.p()->nWorkBatches;
    *waiting = c->planner.nTasksP2p;
  };
  int offBatches = -1, offWaiting = -1, onBatches = -1, onWaiting = -1;
  schedule(0, &offBatches, &offWaiting);
  schedule(WidenedP2pScene::kWideChannels, &onBatches, &onWaiting);
  EXPECT_EQ(0, offWaiting);
  EXPECT_EQ(256, offBatches);
  EXPECT_EQ(offWaiting, onWaiting) << "no round waits for another launch";
  EXPECT_EQ(offBatches, onBatches);
}

TEST_F(EnqueueMicrotest, ScheduleP2p_SplitRound_ReservesBothTiles) {
  // The split round needs 128 + 64 batches: one short cannot fit an empty plan, while an exact fit schedules.
  const int needed = WidenedP2pScene::kWideChannels + WidenedP2pScene::kChannelsPerPeer;
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
    ASSERT_EQ(ncclInvalidUsage, sc.schedule((needed - 1) * kBatch));
    EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(0, sc.bp.p()->nWorkBatches);
  }
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
    ASSERT_EQ(ncclSuccess, sc.schedule(needed * kBatch));
    EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(needed, sc.bp.p()->nWorkBatches);
  }
}

TEST_F(EnqueueMicrotest, ScheduleP2p_UnequalTinyDirectionsKeepOneNarrowWork) {
  WidenedP2pScene sc(ncclFuncSend, /*sendBytes=*/1, ncclFuncRecv, /*recvBytes=*/2);
  sc.bp.p()->nWorkBatches = 320;

  ASSERT_EQ(ncclSuccess, sc.schedule(508 * kBatch));
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
  EXPECT_EQ(321, sc.bp.p()->nWorkBatches);
  ASSERT_EQ(1u, sc.works().size());
}

TEST_F(EnqueueMicrotest, ScheduleP2p_UnequalPotentiallyWideDirectionsReserveSplit) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(4) << 20);
  sc.bp.p()->nWorkBatches = 317;

  ASSERT_EQ(ncclSuccess, sc.schedule(508 * kBatch));
  EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p) << "the split round must wait for a fresh plan";
  EXPECT_EQ(317, sc.bp.p()->nWorkBatches);
}

// A widened direction of 2 GiB or more still reserves its widened tile, so the split round waits for
// a fresh plan instead of being admitted on a truncated (2 GiB) or zero (4 GiB) channel count.
TEST_F(EnqueueMicrotest, ScheduleP2p_WidenedDirectionFromTwoGiB_StillReservesSplit) {
  for (ssize_t sendBytes : {ssize_t(2) << 30, ssize_t(4) << 30}) {
    WidenedP2pScene sc(ncclFuncSend, sendBytes, ncclFuncRecv, ssize_t(4) << 20);
    sc.bp.p()->nWorkBatches = 317;

    ASSERT_EQ(ncclSuccess, sc.schedule(508 * kBatch)) << "sendBytes=" << sendBytes;
    EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p) << "sendBytes=" << sendBytes;
    EXPECT_EQ(317, sc.bp.p()->nWorkBatches) << "sendBytes=" << sendBytes;
  }
}

TEST_F(EnqueueMicrotest, ScheduleP2p_EqualSizeMixedNetP2p_ReservesBothTiles) {
  // Both direct tasks have a 128-channel policy cap and equal sizes, but the send connector is
  // NET and is reduced to the 64-channel per-peer tile inside addP2pToPlan. The receive remains
  // widened, so the round emits two works and needs 64 + 128 batches.
  const int needed = WidenedP2pScene::kWideChannels + WidenedP2pScene::kChannelsPerPeer;
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
    sc.channelPeers[WidenedP2pScene::kSendRank].send[1].transportComm = &netTransport.send;
    ASSERT_EQ(ncclInvalidUsage, sc.schedule((needed - 1) * kBatch));
    EXPECT_EQ(2, sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(0, sc.bp.p()->nWorkBatches);
  }
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
    sc.channelPeers[WidenedP2pScene::kSendRank].send[1].transportComm = &netTransport.send;
    ASSERT_EQ(ncclSuccess, sc.schedule(needed * kBatch));
    EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
    EXPECT_EQ(needed, sc.bp.p()->nWorkBatches);
    ASSERT_EQ(2u, sc.works().size());
  }
}

TEST_F(EnqueueMicrotest, ScheduleP2p_EqualSizeMixedProxyP2p_ReservesBothTiles) {
  // As with NET, an SHM direction stays on the per-peer tile while
  // the direct direction widens, so the scheduler must reserve both works.
  const int needed = WidenedP2pScene::kWideChannels + WidenedP2pScene::kChannelsPerPeer;
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
    sc.channelPeers[WidenedP2pScene::kSendRank].send[1].proxyConn.proxyProgress =
      reinterpret_cast<decltype(sc.channelPeers[0].send[1].proxyConn.proxyProgress)>(0x1);
    sc.channelPeers[WidenedP2pScene::kSendRank].send[1].transportComm = &shmTransport.send;
    ASSERT_EQ(ncclInvalidUsage, sc.schedule((needed - 1) * kBatch));
  }
  {
    WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
    sc.channelPeers[WidenedP2pScene::kSendRank].send[1].proxyConn.proxyProgress =
      reinterpret_cast<decltype(sc.channelPeers[0].send[1].proxyConn.proxyProgress)>(0x1);
    sc.channelPeers[WidenedP2pScene::kSendRank].send[1].transportComm = &shmTransport.send;
    ASSERT_EQ(ncclSuccess, sc.schedule(needed * kBatch));
    EXPECT_EQ(needed, sc.bp.p()->nWorkBatches);
    ASSERT_EQ(2u, sc.works().size());
  }
}

TEST_F(EnqueueMicrotest, ScheduleP2p_UnequalSizeShmDirectionsKeepNormalReservation) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(2) << 30);
  sc.channelPeers[WidenedP2pScene::kSendRank].send[1].transportComm = &shmTransport.send;
  sc.channelPeers[WidenedP2pScene::kSendRank].send[1].proxyConn.proxyProgress =
    reinterpret_cast<decltype(sc.channelPeers[0].send[1].proxyConn.proxyProgress)>(0x1);
  sc.channelPeers[WidenedP2pScene::kRecvRank].recv[1].transportComm = &shmTransport.recv;

  ASSERT_EQ(ncclSuccess, sc.schedule(WidenedP2pScene::kChannelsPerPeer * kBatch));
  EXPECT_EQ(0, sc.bp.c()->planner.nTasksP2p);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, sc.bp.p()->nWorkBatches);
  ASSERT_EQ(1u, sc.works().size());
}

TEST_F(EnqueueMicrotest, ScheduleP2p_MaxCtasBelowWideTileKeepsPerPeerStride) {
  WidenedP2pScene sc(ncclFuncSend, ssize_t(1) << 30, ncclFuncRecv, ssize_t(1) << 30);
  sc.send.maxCTAs = 96;
  sc.recv.maxCTAs = 96;

  ASSERT_EQ(ncclSuccess, sc.schedule(WidenedP2pScene::kChannelsPerPeer * kBatch));
  auto works = sc.works();
  ASSERT_EQ(1u, works.size());
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nSendChannels);
  EXPECT_EQ(WidenedP2pScene::kChannelsPerPeer, works[0]->nRecvChannels);
}

TEST_F(EnqueueMicrotest, ScheduleP2p_MaxCtasCapUsesPerPeerMappingAcrossRounds) {
  WidenedP2pScene sc(ncclFuncAlltoAll, ssize_t(1) << 30, ncclFuncAlltoAll, ssize_t(1) << 30);
  ncclTaskP2p send1 = sc.send, recv1 = sc.recv, send2 = sc.send, recv2 = sc.recv;
  send1.root = 1;
  recv1.root = 3;
  send2.root = recv2.root = 2;
  for (ncclTaskP2p* task : {&send1, &recv1, &send2, &recv2}) task->maxCTAs = 32;
  ncclIntruQueueEnqueue(&sc.plannerPeers[1].sendQueue, &send1);
  ncclIntruQueueEnqueue(&sc.plannerPeers[3].recvQueue, &recv1);
  ncclIntruQueueEnqueue(&sc.plannerPeers[2].sendQueue, &send2);
  ncclIntruQueueEnqueue(&sc.plannerPeers[2].recvQueue, &recv2);
  ncclComm* comm = sc.bp.c();
  comm->planner.nTasksP2p = 4;
  comm->planner.nTasksP2pSend = 2;
  comm->planner.nTasksP2pRecv = 2;
  ncclKernelPlanBudget budget = MakeBudget(256 * kBatch, /*out=*/ssize_t(1) << 30);
  int epoch = 0, round = 0;

  ASSERT_EQ(ncclSuccess, scheduleP2pTasksToPlan(comm, &epoch, &round, sc.bp.p(), &budget));
  EXPECT_EQ(2, comm->planner.nTasksP2p) << "round two must wait because its real per-peer tile exceeds maxCTAs";
  EXPECT_EQ(32, sc.bp.p()->nWorkBatches);
}
