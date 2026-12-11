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
// Rank 0 of a 4-rank, single-node gfx942 communicator. Round r sends to rank r and receives from rank -r.
struct P2pPlanComm {
  static constexpr int kRanks = 4;

  BatchPlanComm bp{/*nNodes=*/1, /*cudaArch=*/942};
  std::unique_ptr<ncclTopoSystem> topo{new ncclTopoSystem{}};
  std::vector<ncclComm::P2pSchedulePair> rounds = std::vector<ncclComm::P2pSchedulePair>(kRanks);
  std::vector<ncclKernelPlanner::Peer> plannerPeers = std::vector<ncclKernelPlanner::Peer>(kRanks);
  std::vector<ncclChannelPeer> channelPeers = std::vector<ncclChannelPeer>(kRanks);
  std::vector<ncclChannelPeer*> peerSlots = std::vector<ncclChannelPeer*>(kRanks);

  P2pPlanComm(int p2pChannels, int channelsPerPeer) {
    InstallSendRecvDevFuncIds();
    ncclComm* c = bp.c();
    c->rank = 0;
    c->nRanks = kRanks;
    c->p2pnChannels = p2pChannels;
    c->p2pnChannelsPerPeer = channelsPerPeer;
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
    for (int slot = 0; slot < kRanks; ++slot) peerSlots[slot] = &channelPeers[slot];
    for (int ch = 0; ch < p2pChannels; ++ch) c->channels[ch].peers = peerSlots.data();
  }
};

struct AllToAllPlanScene : P2pPlanComm {
  static constexpr int kChannelsPerPeer = 64;
  static constexpr int kP2pChannels = kRanks * kChannelsPerPeer;

  std::vector<ncclTaskP2p> sends = std::vector<ncclTaskP2p>(kRanks);
  std::vector<ncclTaskP2p> recvs = std::vector<ncclTaskP2p>(kRanks);
  std::vector<char> sendBufs = std::vector<char>(kRanks);
  std::vector<char> recvBufs = std::vector<char>(kRanks);

  AllToAllPlanScene() : P2pPlanComm(kP2pChannels, kChannelsPerPeer) {
    ncclComm* c = bp.c();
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

// One send from rank 0 to rank `peer`, which runs in round `peer`.
struct PairSendPlanScene : P2pPlanComm {
  ncclTaskP2p send{};
  char sendBuf[8]{};
  int p2pChannels;

  PairSendPlanScene(int channelsPerPeer, int maxP2pPeers, ssize_t bytes, int p2pChannels = 128, int peer = 1)
      : P2pPlanComm(p2pChannels, channelsPerPeer), p2pChannels(p2pChannels) {
    ncclComm* c = bp.c();
    c->p2pMaxPeers = maxP2pPeers;
    send.func = ncclFuncSend;
    send.collAPI = ncclFuncSend;
    send.root = peer;
    send.bytes = bytes;
    send.buff = sendBuf;
    send.maxCTAs = MAXCHANNELS;
    ncclIntruQueueEnqueue(&plannerPeers[peer].sendQueue, &send);
    c->planner.nTasksP2p = 1;
    c->planner.nTasksP2pSend = 1;
  }

  // The one work the send becomes.
  ncclDevWorkP2p* work() {
    ncclKernelPlanBudget budget = MakeBudget(p2pChannels * kBatch, /*out=*/ssize_t(1) << 30);
    int epoch = 0, round = 0;
    EXPECT_EQ(ncclSuccess, scheduleP2pTasksToPlan(bp.c(), &epoch, &round, bp.p(), &budget));
    for (auto* node = bp.p()->workQueue.head; node != nullptr; node = node->next) {
      if (node->workType == ncclDevWorkTypeP2p) return reinterpret_cast<ncclDevWorkP2p*>(node + 1);
    }
    return nullptr;
  }
  int sendChannels() {
    ncclDevWorkP2p* w = work();
    return w ? w->nSendChannels : -1;
  }
};
}  // namespace

// NCCL_P2P_MAX_PEERS=1 on 4 ranks gives one peer the whole 128-channel pool. That count is also the
// minimum, so a 16 MiB send spans it instead of starting from the 32 channels a 4-way split leaves.
TEST_F(EnqueueMicrotest, ScheduleP2p_PeerLimitBelowRanks_KeepsThePerPeerCountAsTheMinimum) {
  EXPECT_EQ(128, PairSendPlanScene(/*channelsPerPeer=*/128, /*maxP2pPeers=*/1, ssize_t(16) << 20).sendChannels());
  // A 1 MiB send still stops at one 64 KiB minimum part per channel.
  EXPECT_EQ(16, PairSendPlanScene(128, 1, ssize_t(1) << 20).sendChannels());
}

// Without a peer limit below the communicator size, the minimum stays the pool split across every rank.
TEST_F(EnqueueMicrotest, ScheduleP2p_NoPeerLimit_SplitsTheMinimumAcrossEveryRank) {
  EXPECT_EQ(32, PairSendPlanScene(/*channelsPerPeer=*/128, /*maxP2pPeers=*/4, ssize_t(16) << 20).sendChannels());
}

// On a 256-channel pool the per-peer count is capped at 128 (see ncclTopoComputeP2pChannels). Round 3 then
// maps its parts past the end of the pool, and nP2pChannels stores the pool as zero, so the pool helper the
// device decode uses must read it as 256. This runs the helper on the host only.
TEST_F(EnqueueMicrotest, ScheduleP2p_PeerLimitOn256ChannelPool_PoolHelperDecodesEveryPart) {
  PairSendPlanScene sc(/*channelsPerPeer=*/128, /*maxP2pPeers=*/1, ssize_t(16) << 20, /*p2pChannels=*/256,
                       /*peer=*/3);
  ncclDevWorkP2p* work = sc.work();
  ASSERT_NE(nullptr, work);
  ASSERT_EQ(128, work->nSendChannels);
  ASSERT_EQ(0, work->nP2pChannels) << "precondition: a 256-channel pool is stored as zero";
  ASSERT_EQ(256, ncclP2pWorkPoolChannels(work));
  for (int part = 0; part < work->nSendChannels; ++part) {
    int channel = ncclP2pChannelForPart(256, work->channelBase, part, 128, /*nNodes=*/1, /*shiftSize=*/-1);
    EXPECT_EQ(part, ncclP2pChannelToPart(ncclP2pWorkPoolChannels(work), work->channelBase, channel, 128,
                                         /*nNodes=*/1, /*shiftSize=*/-1))
      << "part " << part << " on channel " << channel;
  }
}

// A 16 KiB step makes 2 KiB the minimum part, so a 64 KiB send would span all 32 per-peer channels. Parts are
// aligned to 4 KiB, which leaves only 16 of them with data, and an empty part would hang over the network.
TEST_F(EnqueueMicrotest, ScheduleP2p_SmallStep_UsesOnlyChannelsWithData) {
  PairSendPlanScene sc(/*channelsPerPeer=*/32, /*maxP2pPeers=*/1, ssize_t(64) << 10);
  sc.bp.c()->p2pChunkSize = 16 << 10;
  ncclDevWorkP2p* work = sc.work();
  ASSERT_NE(nullptr, work);
  EXPECT_EQ(16, work->nSendChannels);
  size_t partBeg, partEnd;
  ncclP2pPartBounds(work->nSendChannels, work->nSendChannels - 1, work->sendBytes, &partBeg, &partEnd);
  EXPECT_LT(partBeg, partEnd) << "the last part must carry data";
}

// A zero-byte send still runs on one channel.
TEST_F(EnqueueMicrotest, ScheduleP2p_ZeroBytes_KeepsOneChannel) {
  EXPECT_EQ(1, PairSendPlanScene(/*channelsPerPeer=*/32, /*maxP2pPeers=*/1, /*bytes=*/0).sendChannels());
}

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
