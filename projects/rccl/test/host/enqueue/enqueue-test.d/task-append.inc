/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Task append: collTaskAppend, ceCollTaskAppend, rawTaskAppend, ncclCeInitJob, rmaTaskAppend, capture checks.
// Included into enqueue-test.cc's translation unit; see README.md.

// ===========================================================================
// collTaskAppend -- symkExtract tag (enqueue.cc:3508-3511)
//
// collTaskAppend is static inside enqueue.cc and in scope here via the
// ENQUEUE_CC_PATH textual include. The two cases below pin that a
// non-symmetric decision writes RCCL_SYMK_EXTRACT_DENY and RCCL_SYMMETRIC
// writes RCCL_SYMK_EXTRACT_ALLOW. A third case pins decisionValid=false →
// RCCL_SYMK_EXTRACT_NONE. The consumer (ncclMakeSymmetricTaskList) is a
// fail-loud stub in test/host/fakes/sched_stubs.cc and is not reachable here;
// only the tag written onto the task is checked.
// ===========================================================================

static ncclInfo MakeCollInfo(ncclComm* comm, bool decisionValid, int algo) {
  ncclInfo info{};
  info.comm          = comm;
  info.coll          = ncclFuncAllReduce;
  info.op            = ncclSum;
  info.datatype      = ncclFloat32;
  info.count         = static_cast<size_t>(comm->nRanks);
  info.chunkSteps    = 1;
  info.sliceSteps    = 1;
  info.decisionValid = decisionValid;
  info.decision.algo = algo;
  return info;
}

TEST_F(EnqueueMicrotest, CollTaskAppend_NonSymmetricDecision_WritesDeny) {
  // decisionValid=true, algo != RCCL_SYMMETRIC → symkExtract must be DENY so
  // ncclMakeSymmetricTaskList does not extract the task even when buffers are
  // registered.
  CollTaskComm cc;
  ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/true, NCCL_ALGO_RING);
  ncclDevRedOpFull opDev{};
  ASSERT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  ASSERT_EQ(1, cc.get()->planner.nTasksColl);
  const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(RCCL_SYMK_EXTRACT_DENY, t->symkExtract);
}

TEST_F(EnqueueMicrotest, CollTaskAppend_SymmetricDecision_WritesAllow) {
  // decisionValid=true, algo == RCCL_SYMMETRIC → symkExtract must be ALLOW so
  // ncclMakeSymmetricTaskList can extract the task.
  CollTaskComm cc;
  ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/true, RCCL_SYMMETRIC);
  ncclDevRedOpFull opDev{};
  ASSERT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  ASSERT_EQ(1, cc.get()->planner.nTasksColl);
  const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(RCCL_SYMK_EXTRACT_ALLOW, t->symkExtract);
}

TEST_F(EnqueueMicrotest, CollTaskAppend_TdmWindowDecision_WritesAllowTdmOnly) {
  // A symmetric decision the AllGather TDM window admitted extracts only with a TDM kernel.
  CollTaskComm cc;
  ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/true, RCCL_SYMMETRIC);
  info.decision.symkTdmOnly = true;
  ncclDevRedOpFull opDev{};
  ASSERT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(RCCL_SYMK_EXTRACT_ALLOW_TDM_ONLY, t->symkExtract);
}

TEST_F(EnqueueMicrotest, CollTaskAppend_NonSymmetricDecisionWithTdmOnly_WritesDeny) {
  // symkTdmOnly means nothing once another path won the decision.
  CollTaskComm cc;
  ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/true, NCCL_ALGO_RING);
  info.decision.symkTdmOnly = true;
  ncclDevRedOpFull opDev{};
  ASSERT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(RCCL_SYMK_EXTRACT_DENY, t->symkExtract);
}

TEST_F(EnqueueMicrotest, CollTaskAppend_NoDecision_WritesNone) {
  // decisionValid=false → symkExtract must stay NONE so the extractor uses
  // window inspection rather than a stale/absent selector result.
  CollTaskComm cc;
  ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/false, NCCL_ALGO_RING);
  ncclDevRedOpFull opDev{};
  ASSERT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  ASSERT_EQ(1, cc.get()->planner.nTasksColl);
  const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(RCCL_SYMK_EXTRACT_NONE, t->symkExtract);
}

// ===========================================================================
// ceCollTaskAppend -- deferred CE staging setup (ROCM-32044)
// ===========================================================================

// Comm ready for ceCollTaskAppend: CE initialized, out of every group; leaves the thread's group heads clean.
struct CeAppendScene {
  CollTaskComm cc;
  CeAppendScene() {
    ClearGroupHeads();
    for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
      cc.get()->groupNext[type] = reinterpret_cast<ncclComm*>(NCCL_COMM_GROUP_INVALID);
    }
    cc.get()->ceColl.initialized = true;
  }
  ~CeAppendScene() { ClearGroupHeads(); }
  static void ClearGroupHeads() {
    for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
      ncclGroupCommHead[type] = nullptr;
    }
  }
  ncclResult_t Append(ncclFunc_t func) {
    ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/true, RCCL_CE_REGISTERED);
    info.coll = func;
    return ceCollTaskAppend(cc.get(), &info, nullptr, nullptr, nullptr, nullptr, ncclDevRedOpFull{});
  }
  bool JoinedSymRegister() { return ncclGroupCommHead[ncclGroupTaskTypeSymRegister] == cc.get(); }
};

TEST_F(EnqueueMicrotest, CeCollTaskAppend_AllReduceWithoutStaging_MarksPendingAndJoinsSymRegister) {
  CeAppendScene scene;
  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllReduce));
  EXPECT_TRUE(scene.cc.get()->ceColl.stagingPending);
  EXPECT_TRUE(scene.JoinedSymRegister());
  EXPECT_FALSE(ncclIntruQueueEmpty(&scene.cc.get()->planner.collCeTaskQueue));
}

TEST_F(EnqueueMicrotest, CeCollTaskAppend_AllReduceAlreadyPending_StillJoinsSymRegister) {
  CeAppendScene scene;
  scene.cc.get()->ceColl.stagingPending = true;  // left by a group that failed before its SymRegister job ran
  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllReduce));
  EXPECT_TRUE(scene.cc.get()->ceColl.stagingPending);
  EXPECT_TRUE(scene.JoinedSymRegister());
}

TEST_F(EnqueueMicrotest, CeCollTaskAppend_AllReduceWithStaging_QueuesNoSetup) {
  CeAppendScene scene;
  uint8_t staging = 0;
  scene.cc.get()->ceColl.ceARTmpBuf = &staging;
  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllReduce));
  EXPECT_FALSE(scene.cc.get()->ceColl.stagingPending);
  EXPECT_FALSE(scene.JoinedSymRegister());
}

TEST_F(EnqueueMicrotest, CeCollTaskAppend_AllGather_QueuesNoSetup) {
  CeAppendScene scene;
  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllGather));
  EXPECT_FALSE(scene.cc.get()->ceColl.stagingPending);
  EXPECT_FALSE(scene.JoinedSymRegister());
}

// ROCM-36597: a per-call algSelection names kernel rows only, never a Copy Engine method, so as in NCCL it keeps
// the call off RCCL's automatic CE routes. CTA policy ZERO is the explicit CE request and still wins, as in NCCL.
// One case per CE route a config call (no rcclSelect* decision) can take.

// rcclAllGatherCeRegisteredWindow seam (rccl_wrap_fakes.cc; the default fails loud). Declared here because
// rccl_wrap_fakes.h cannot name ncclSymRegType_t without pulling in sym_kernels.h.
extern std::function<bool(const ncclComm*, size_t, ncclSymRegType_t, bool)> g_rcclAllGatherCeRegisteredWindow;

namespace {
enum class CePath { kArRegisteredWindow, kArTwoShot, kAgRegisteredWindow, kScratch, kCtaPolicyZero };
const char* CePathName(CePath p) {
  switch (p) {
  case CePath::kArRegisteredWindow: return "AllReduce registered window";
  case CePath::kArTwoShot: return "AllReduce 2-shot";
  case CePath::kAgRegisteredWindow: return "AllGather registered window";
  case CePath::kScratch: return "scratch";
  default: return "CTA policy ZERO";
  }
}
// Opens exactly one CE route for a 4-rank, single-node comm and returns the collective that takes it.
ncclFunc_t OpenCePath(CePath path, ncclComm* comm) {
  static char scratch[64];
  static uint8_t symReady;
  comm->nNodes = 1;
  switch (path) {
  case CePath::kArRegisteredWindow:  // forced CE AllReduce on registered windows; 2-shot window closed
    g_ceAvailableValue = true;
    g_rcclCeArGraphSafe = true;
    g_rcclForceCeAllReduceEnabledValue = true;
    g_rcclCeArNonRegCap = [](const ncclComm*) { return size_t(0); };
    g_rcclCeAr2ShotMin = [](const ncclComm*) { return size_t(0); };
    return ncclFuncAllReduce;
  case CePath::kArTwoShot:  // forced CE AllReduce on unregistered buffers inside the 2-shot window
    g_rcclCeArGraphSafe = true;
    g_rcclForceCeAllReduceEnabledValue = true;
    g_rcclCeArNonRegCap = [](const ncclComm*) { return size_t(1) << 20; };
    g_rcclCeAr2ShotMin = [](const ncclComm*) { return size_t(0); };
    g_ceImplemented = true;
    comm->symmetricSupport = 1;
    comm->ceColl.baseUCSymReadyPtr = &symReady;  // CE already set up: no init task to queue
    return ncclFuncAllReduce;
  case CePath::kAgRegisteredWindow:  // the registered-window AllGather size heuristic
    g_ceAvailableValue = true;
    g_rcclAllGatherCeRegisteredWindow = [](const ncclComm*, size_t, ncclSymRegType_t, bool) { return true; };
    return ncclFuncAllGather;
  case CePath::kScratch:  // forced CE scratch into the DDA scratch buffer
    g_rcclForceCeScratchEnabledValue = true;
    g_ceScratchAvailableValue = true;
    comm->ddaScratch = scratch;
    comm->ddaScratchBytes = sizeof(scratch);
    return ncclFuncAllGather;
  default:  // CTA policy ZERO with CE available
    comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
    g_ceAvailableValue = true;
    return ncclFuncAllGather;
  }
}
}  // namespace

TEST_F(EnqueueMicrotest, TaskAppend_PerCallSelection_KeepsTheCallOffAutomaticCopyEngineRoutes) {
  // Without a selection the call takes CE. With one it is appended as a kernel collective, where getAlgoInfo
  // applies the selection, except under CTA policy ZERO. An env-forced function (NCCL_ALGO/NCCL_PROTO/
  // NCCL_SYM_KERNEL) ignores the selection, so CE stays open.
  struct {
    const char* name;
    bool selected;
    bool envForced;
  } const modes[] = {{"no selection", false, false},
                     {"RING_SIMPLE", true, false},
                     {"RING_SIMPLE on an env-forced function", true, true}};
  for (CePath path : {CePath::kArRegisteredWindow, CePath::kArTwoShot, CePath::kAgRegisteredWindow, CePath::kScratch,
                      CePath::kCtaPolicyZero}) {
    for (const auto& m : modes) {
      ResetRcclWrapFakes();
      ResetCeFakes();
      CeAppendScene scene;
      ncclComm* comm = scene.cc.get();
      const ncclFunc_t func = OpenCePath(path, comm);
      comm->tuningContext.forced[func] = m.envForced;
      const bool selected = m.selected;
      ScopedHook mask(g_collConfigGetAlgMask, [selected](const ncclCollConfig_t*, ncclFunc_t, rcclTuningMask* out) {
        *out = selected ? GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE) : rcclTuningMask();
        return ncclSuccess;
      });
      ncclInfo info = MakeCollInfo(comm, /*decisionValid=*/false, NCCL_ALGO_RING);
      info.coll = func;
      const bool ce = !m.selected || m.envForced || path == CePath::kCtaPolicyZero;
      const std::string what = std::string(CePathName(path)) + ", " + m.name;
      ASSERT_EQ(ncclSuccess, taskAppend(comm, &info)) << what;
      EXPECT_EQ(ce, !ncclIntruQueueEmpty(&comm->planner.collCeTaskQueue)) << what;
      EXPECT_EQ(ce ? 0 : 1, comm->planner.nTasksColl) << what;
    }
  }
}

// ===========================================================================
// rawTaskAppend / ncclCeInitJob (the NCCL_ENQUEUE_REARCH_ENABLE=1 path), then argument validation arms.
// ===========================================================================

namespace {
const hipStream_t kRawStream = reinterpret_cast<hipStream_t>(0x5100);

struct RawTaskScene : CeAppendScene {
  RawTaskScene() {
    cc.get()->config.numRmaCtx = 2;
    cc.get()->config.numRmaSig = 3;
  }
  ncclInfo Info(ncclFunc_t func) {
    ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/false, NCCL_ALGO_RING);
    info.coll = func;
    info.stream = kRawStream;
    return info;
  }
  ncclResult_t Append(ncclInfo& info, std::string* log = nullptr) {
    ncclResult_t rc = ncclSuccess;
    std::string captured = RcclUnitTesting::CaptureLog([&] { rc = rawTaskAppend(cc.get(), &info); });
    if (log != nullptr) {
      *log = captured;
    }
    return rc;
  }
  ncclRawTask* Generic() { return ncclIntruQueueHead(&cc.get()->rawTaskQueue.genericQueue); }
  ncclRawTask* Bcast() { return ncclIntruQueueHead(&cc.get()->rawTaskQueue.bcastQueue); }
  bool JoinedRawTaskGroup() { return ncclGroupCommHead[ncclGroupTaskTypeRawTask] == cc.get(); }
};
}  // namespace

TEST_F(EnqueueMicrotest, RawTaskAppend_SendAndRecv_CopyTheP2pArgsAndJoinTheRawTaskGroup) {
  for (ncclFunc_t func : {ncclFuncSend, ncclFuncRecv}) {
    RawTaskScene sc;
    double buf = 0;
    ncclInfo info = sc.Info(func);
    info.recvbuff = &buf;
    info.count = 10;
    info.datatype = ncclFloat64;
    info.root = 3;
    ASSERT_EQ(ncclSuccess, sc.Append(info));
    ncclRawTask* t = sc.Generic();
    ASSERT_NE(nullptr, t);
    EXPECT_EQ(ncclTaskKindSendRecv, t->kind);
    EXPECT_EQ(func, t->sendRecv.func);
    EXPECT_EQ(func, t->sendRecv.collAPI);
    EXPECT_EQ(&buf, t->sendRecv.buff);
    EXPECT_EQ(10u, t->sendRecv.count);
    EXPECT_EQ(ncclFloat64, t->sendRecv.datatype);
    EXPECT_EQ(3, t->sendRecv.peer);
    EXPECT_EQ(80u, t->sendRecv.bytes);
    EXPECT_EQ(kRawStream, t->sendRecv.stream);
    EXPECT_TRUE(sc.JoinedRawTaskGroup());
  }
}

TEST_F(EnqueueMicrotest, RawTaskAppend_PutSignalAndSignal_CopyEveryArgument) {
  RawTaskScene sc;
  int src = 0;
  ncclInfo info = sc.Info(ncclFuncPutSignal);
  info.sendbuff = &src;
  info.count = 7;
  info.datatype = ncclInt32;
  info.root = 2;
  info.peerWin = reinterpret_cast<ncclWindow_t>(0x7700);
  info.peerWinOffset = 48;
  info.sigIdx = 2;
  info.ctx = 1;
  info.flags = 5;
  ASSERT_EQ(ncclSuccess, sc.Append(info));
  ncclRawTask* t = sc.Generic();
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(ncclTaskKindRma, t->kind);
  EXPECT_EQ(ncclFuncPutSignal, t->rma.func);
  const ncclRawTaskPutSignal& put = t->rma.rmaOp.putSignal;
  EXPECT_EQ(&src, put.localbuff);
  EXPECT_EQ(7u, put.count);
  EXPECT_EQ(ncclInt32, put.datatype);
  EXPECT_EQ(2, put.peer);
  EXPECT_EQ(info.peerWin, put.peerWin);
  EXPECT_EQ(48u, put.peerWinOffset);
  EXPECT_EQ(2, put.sigIdx);
  EXPECT_EQ(1, put.ctx);
  EXPECT_EQ(5u, put.flags);
  EXPECT_EQ(kRawStream, put.stream);
  EXPECT_TRUE(sc.JoinedRawTaskGroup());
  RawTaskScene sigScene;
  ncclInfo sigInfo = sigScene.Info(ncclFuncSignal);
  sigInfo.count = 0;
  sigInfo.root = 3;
  sigInfo.sigIdx = 1;
  sigInfo.ctx = 1;
  sigInfo.flags = 6;
  ASSERT_EQ(ncclSuccess, sigScene.Append(sigInfo));
  ASSERT_NE(nullptr, sigScene.Generic());
  EXPECT_EQ(ncclFuncSignal, sigScene.Generic()->rma.func);
  const ncclRawTaskSignal& sig = sigScene.Generic()->rma.rmaOp.signal;
  EXPECT_EQ(3, sig.peer);
  EXPECT_EQ(1, sig.sigIdx);
  EXPECT_EQ(1, sig.ctx);
  EXPECT_EQ(6u, sig.flags);
  EXPECT_EQ(kRawStream, sig.stream);
}

TEST_F(EnqueueMicrotest, RawTaskAppend_BadRmaContextOrSignalCount_IsRejectedBeforeQueueing) {
  struct {
    ncclFunc_t func;
    int ctx;
    size_t count;
    std::string warn;
  } const cases[] = {{ncclFuncPutSignal, -1, 0, "invalid context -1 (must be in [0, 2))"},
                     {ncclFuncPutSignal, 2, 0, "invalid context 2 (must be in [0, 2))"},
                     {ncclFuncSignal, 2, 0, "invalid context 2 (must be in [0, 2))"},
                     {ncclFuncSignal, 0, 1, "ncclSignal: count must be 0"}};
  for (const auto& c : cases) {
    RawTaskScene sc;
    ncclInfo info = sc.Info(c.func);
    info.ctx = c.ctx;
    info.count = c.count;
    std::string log;
    EXPECT_EQ(ncclInvalidArgument, sc.Append(info, &log)) << c.warn;
    EXPECT_TRUE(RcclUnitTesting::LogHas(log, c.warn.c_str())) << log;
    EXPECT_EQ(nullptr, sc.Generic());
    EXPECT_FALSE(sc.JoinedRawTaskGroup());
  }
}

TEST_F(EnqueueMicrotest, RawTaskAppend_WaitSignal_DeepCopiesTheDescriptors) {
  RawTaskScene sc;
  ncclWaitSignalDesc_t descs[2] = {{/*opCnt=*/1, /*peer=*/3, /*sigIdx=*/2, /*ctx=*/1}, {4, 0, 0, 0}};
  ncclInfo info = sc.Info(ncclFuncWaitSignal);
  info.nDesc = 2;
  info.signalDescs = descs;
  ASSERT_EQ(ncclSuccess, sc.Append(info));
  ncclRawTask* t = sc.Generic();
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(ncclTaskKindRma, t->kind);
  EXPECT_EQ(ncclFuncWaitSignal, t->rma.func);
  const ncclRawTaskWaitSignal& wait = t->rma.rmaOp.waitSignal;
  EXPECT_EQ(2, wait.nDesc);
  EXPECT_EQ(kRawStream, wait.stream);
  ASSERT_NE(descs, wait.signalDescs);
  EXPECT_EQ(0, std::memcmp(descs, wait.signalDescs, sizeof(descs)));
  descs[1].opCnt = 9;
  EXPECT_EQ(4, wait.signalDescs[1].opCnt);
  EXPECT_TRUE(sc.JoinedRawTaskGroup());
}

namespace {
struct BadWaitSignal {
  int nDesc;
  bool nullDescs;
  ncclWaitSignalDesc_t second;
  const char* warn;
};

// The bad descriptor sits second, behind a valid one, so the per-descriptor loop must reach it.
const BadWaitSignal kBadWaitSignals[] = {
    {0, false, {1, 0, 0, 0}, "ncclWaitSignal: invalid arguments"},
    {-1, false, {1, 0, 0, 0}, "ncclWaitSignal: invalid arguments"},
    {2, true, {1, 0, 0, 0}, "ncclWaitSignal: invalid arguments"},
    {2, false, {0, 0, 0, 0}, "descriptor 1 has invalid opCnt 0"},
    {2, false, {1, 0, 3, 0}, "descriptor 1 has invalid sigIdx 3 (must be in [0, 3))"},
    {2, false, {1, 0, -1, 0}, "descriptor 1 has invalid sigIdx -1"},
    {2, false, {1, 0, 0, 2}, "descriptor 1 has invalid context 2 (must be in [0, 2))"},
    {2, false, {1, 0, 0, -1}, "descriptor 1 has invalid context -1"},
    {2, false, {1, 4, 0, 0}, "descriptor 1 has invalid peer 4 (must be in [0, 4))"},
    {2, false, {1, -1, 0, 0}, "descriptor 1 has invalid peer -1"},
};

void PointAtBadWaitSignal(const BadWaitSignal& c, ncclWaitSignalDesc_t (&descs)[2], ncclInfo* info) {
  descs[0] = {1, 1, 1, 1};
  descs[1] = c.second;
  info->coll = ncclFuncWaitSignal;
  info->nDesc = c.nDesc;
  info->signalDescs = c.nullDescs ? nullptr : descs;
}
}  // namespace

TEST_F(EnqueueMicrotest, RawTaskAppend_WaitSignalWithABadDescriptor_IsRejected) {
  for (const BadWaitSignal& c : kBadWaitSignals) {
    RawTaskScene sc;
    ncclWaitSignalDesc_t descs[2];
    ncclInfo info = sc.Info(ncclFuncWaitSignal);
    PointAtBadWaitSignal(c, descs, &info);
    std::string log;
    EXPECT_EQ(ncclInvalidArgument, sc.Append(info, &log)) << c.warn;
    EXPECT_TRUE(RcclUnitTesting::LogHas(log, c.warn)) << log;
    EXPECT_EQ(nullptr, sc.Generic()) << c.warn;
  }
}

TEST_F(EnqueueMicrotest, RawTaskAppend_Collective_CopiesItsArgumentsIntoTheGenericQueue) {
  RawTaskScene sc;
  float send = 0;
  float recv = 0;
  float bias = 0;
  ncclInfo info = sc.Info(ncclFuncAllReduce);
  info.sendbuff = &send;
  info.recvbuff = &recv;
  info.acc = &bias;
  info.count = 12;
  info.root = 2;
  info.op = ncclProd;
  sc.cc.get()->opCount = 7;
  ASSERT_EQ(ncclSuccess, sc.Append(info));
  ncclRawTask* t = sc.Generic();
  ASSERT_NE(nullptr, t);
  EXPECT_EQ(ncclTaskKindColl, t->kind);
  EXPECT_EQ(ncclFuncAllReduce, t->coll.func);
  EXPECT_EQ(&send, t->coll.sendbuff);
  EXPECT_EQ(&recv, t->coll.recvbuff);
  EXPECT_EQ(12u, t->coll.count);
  EXPECT_EQ(2, t->coll.root);
  EXPECT_EQ(ncclFloat32, t->coll.datatype);
  EXPECT_EQ(ncclProd, t->coll.opHost);
  EXPECT_EQ(ncclDevProd, t->coll.opDev.op);
  EXPECT_EQ(kRawStream, t->coll.stream);
  EXPECT_EQ(&bias, t->coll.acc);
  EXPECT_EQ(7u, t->coll.opCount);
  EXPECT_TRUE(sc.JoinedRawTaskGroup());
}

TEST_F(EnqueueMicrotest, RawTaskAppend_BroadcastGoesToTheBcastQueueAndAnEmptyCollectiveIsDropped) {
  RawTaskScene sc;
  ncclInfo info = sc.Info(ncclFuncBroadcast);
  info.root = 1;
  ASSERT_EQ(ncclSuccess, sc.Append(info));
  EXPECT_EQ(nullptr, sc.Generic());
  ASSERT_NE(nullptr, sc.Bcast());
  EXPECT_EQ(1, sc.Bcast()->coll.root);

  RawTaskScene empty;
  ncclInfo none = empty.Info(ncclFuncAllReduce);
  none.count = 0;
  ASSERT_EQ(ncclSuccess, empty.Append(none));
  EXPECT_EQ(nullptr, empty.Generic());
  EXPECT_FALSE(empty.JoinedRawTaskGroup());
}

TEST_F(EnqueueMicrotest, RawTaskAppend_SingleRankCollective_LaunchesInPlaceOfQueueing) {
  RawTaskScene sc;
  sc.cc.get()->nRanks = 1;
  float send = 0;
  float recv = 0;
  float bias = 0;
  ncclInfo info = sc.Info(ncclFuncAllReduce);
  info.sendbuff = &send;
  info.recvbuff = &recv;
  info.acc = &bias;
  info.count = 5;
  ScopedHook launch(g_ncclLaunchOneRank, [&](void* dst, void const* src, size_t n, ncclDevRedOpFull op,
                                             ncclDataType_t, hipStream_t stream, hipEvent_t, void const* acc) {
    EXPECT_EQ(&recv, dst);
    EXPECT_EQ(&send, src);
    EXPECT_EQ(5u, n);
    EXPECT_EQ(ncclDevSum, op.op);
    EXPECT_EQ(kRawStream, stream);
    EXPECT_EQ(&bias, acc);
    return ncclSuccess;
  });
  ASSERT_EQ(ncclSuccess, sc.Append(info));
  EXPECT_EQ(1, launch.calls);
  EXPECT_EQ(nullptr, sc.Generic());
  EXPECT_FALSE(sc.JoinedRawTaskGroup());
}

TEST_F(EnqueueMicrotest, RawTaskAppend_Fp8ReductionBelowSm90_IsRejectedButFp8CopiesAreNot) {
  struct {
    ncclFunc_t func;
    int minCompCap;
    bool rejected;
  } const cases[] = {{ncclFuncAllReduce, 89, true}, {ncclFuncReduce, 89, true}, {ncclFuncReduceScatter, 89, true},
                     {ncclFuncAllGather, 89, false}, {ncclFuncAllReduce, 90, false}};
  for (ncclDataType_t fp8 : {ncclFloat8e4m3, ncclFloat8e5m2}) {
    for (const auto& c : cases) {
      RawTaskScene sc;
      sc.cc.get()->minCompCap = c.minCompCap;
      ncclInfo info = sc.Info(c.func);
      info.datatype = fp8;
      std::string log;
      EXPECT_EQ(c.rejected ? ncclInvalidArgument : ncclSuccess, sc.Append(info, &log)) << c.func << " " << fp8;
      EXPECT_EQ(c.rejected, RcclUnitTesting::LogHas(log, "FP8 reduction support begins with sm90")) << log;
      EXPECT_EQ(c.rejected, sc.Generic() == nullptr) << c.func << " " << fp8;
    }
  }
}

TEST_F(EnqueueMicrotest, TaskAppend_RearchEnabled_RoutesSendThroughTheRawTaskQueue) {
  SetParam("ENQUEUE_REARCH_ENABLE", 1);
  RawTaskScene sc;
  ncclInfo info = sc.Info(ncclFuncSend);
  info.count = 4;
  info.root = 1;
  ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info));
  ASSERT_NE(nullptr, sc.Generic());
  EXPECT_EQ(ncclTaskKindSendRecv, sc.Generic()->kind);
  EXPECT_EQ(1, sc.Generic()->sendRecv.peer);
  EXPECT_EQ(0, sc.cc.get()->planner.nTasksP2p);
}

namespace {
// CE not yet initialized and the rearch path on, so ceCollTaskAppend hands its init job to the management queue.
// The hook mirrors ncclMgmtTaskEnqueue's ownership: it keeps the job on success and frees it on failure.
struct RearchCeInitScene : CeAppendScene {
  ncclAsyncJob* job = nullptr;
  ncclResult_t (*jobFn)(ncclAsyncJob*) = nullptr;
  void (*jobFree)(void*) = nullptr;
  ncclComm* jobComm = nullptr;
  ncclResult_t enqueueResult = ncclSuccess;
  ScopedHook<ncclResult_t(ncclAsyncJob*, ncclResult_t (*)(ncclAsyncJob*), void (*)(void*), ncclComm*)> enqueue{
      g_ncclMgmtTaskEnqueue,
      [this](ncclAsyncJob* j, ncclResult_t (*fn)(ncclAsyncJob*), void (*d)(void*), ncclComm* comm) {
        job = j;
        jobFn = fn;
        jobFree = d;
        jobComm = comm;
        if (enqueueResult != ncclSuccess && d != nullptr) {
          d(j);
        }
        return enqueueResult;
      }};
  RearchCeInitScene() {
    SetParam("ENQUEUE_REARCH_ENABLE", 1);
    cc.get()->ceColl.initialized = false;
    cc.get()->cudaDev = 5;
  }
  ~RearchCeInitScene() {
    if (jobFree != nullptr && enqueueResult == ncclSuccess) {
      jobFree(job);
    }
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, CeCollTaskAppend_RearchUninitialized_EnqueuesTheCeInitJobOnce) {
  RearchCeInitScene scene;
  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllGather));
  EXPECT_EQ(1, scene.enqueue.calls);
  EXPECT_EQ(scene.cc.get(), scene.jobComm);
  ASSERT_NE(nullptr, scene.job);
  EXPECT_TRUE(scene.cc.get()->ceColl.initialized);
  EXPECT_TRUE(ncclIntruQueueEmpty(&scene.cc.get()->ceInitTaskQueue));
  EXPECT_FALSE(ncclIntruQueueEmpty(&scene.cc.get()->planner.collCeTaskQueue));

  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllGather));
  EXPECT_EQ(1, scene.enqueue.calls) << "an initialized CE must not enqueue a second init job";
}

TEST_F(EnqueueMicrotest, CeInitJob_SetsTheDeviceThenInitializesCeAndClearsInitializedOnFailure) {
  struct {
    hipError_t setDevice;
    ncclResult_t ceInit;
    ncclResult_t rc;
    int ceInitCalls;
  } const cases[] = {{hipSuccess, ncclSuccess, ncclSuccess, 1},
                     {hipSuccess, ncclSystemError, ncclSystemError, 1},
                     {hipErrorInvalidDevice, ncclSuccess, ncclUnhandledCudaError, 0}};
  for (const auto& c : cases) {
    RearchCeInitScene scene;
    ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllGather));
    int device = -1;
    ScopedHook setDevice(g_hipSetDevice, [&](int dev) {
      device = dev;
      return c.setDevice;
    });
    ScopedHook ceInit(g_ncclCeInit, [&](ncclComm* comm) {
      EXPECT_EQ(5, device) << "the device is set before CE init";
      EXPECT_EQ(scene.cc.get(), comm);
      return c.ceInit;
    });
    EXPECT_EQ(c.rc, scene.jobFn(scene.job));
    EXPECT_EQ(c.ceInitCalls, ceInit.calls);
    EXPECT_EQ(c.rc == ncclSuccess, scene.cc.get()->ceColl.initialized);
  }
}

TEST_F(EnqueueMicrotest, CeCollTaskAppend_RearchEnqueueFailure_LeavesCeUninitializedAndQueuesNoTask) {
  RearchCeInitScene scene;
  scene.enqueueResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, scene.Append(ncclFuncAllGather));
  EXPECT_EQ(1, scene.enqueue.calls);
  EXPECT_FALSE(scene.cc.get()->ceColl.initialized);
  EXPECT_TRUE(ncclIntruQueueEmpty(&scene.cc.get()->planner.collCeTaskQueue));
}

namespace {
constexpr int kRmaRegistered = 0x100;
ncclWindow_t const kPeerWinHandle = reinterpret_cast<ncclWindow_t>(0x9900);

// A PutSignal that passes every check; each case breaks exactly one input.
struct RmaArgsScene : RawTaskScene {
  ncclDevrWindow peerWin{};
  ncclDevrWindow srcWin{};
  ncclWindow_vidmem peerVidmem{};
  char srcBuf[64]{};
  ScopedHook<ncclResult_t(ncclShadowPool*, void*, void**)> toHost{
      g_shadowPoolToHost, [this](ncclShadowPool*, void* dev, void** host) {
        *host = dev == kPeerWinHandle ? &peerVidmem : nullptr;
        return ncclSuccess;
      }};
  ScopedHook<bool(int, ncclDevrRegisterCapability)> regEnabled{
      g_devrWinRegEnabled,
      [](int flags, ncclDevrRegisterCapability cap) { return cap == ncclDevrRegisterRma && (flags & kRmaRegistered); }};
  ScopedHook<ncclResult_t(ncclComm*, void const*, ncclDevrWindow**)> findWindow{
      g_devrFindWindow, [this](ncclComm*, void const* ptr, ncclDevrWindow** win) {
        *win = (ptr >= srcBuf && ptr < srcBuf + sizeof(srcBuf)) ? &srcWin : nullptr;
        return ncclSuccess;
      }};
  std::vector<ncclIntruQueue<ncclTaskRma, &ncclTaskRma::next>> rmaQueues{2};
  ncclInfo info;
  RmaArgsScene() : info(Info(ncclFuncPutSignal)) {
    cc.get()->hostRmaSupport = true;
    cc.get()->planner.rmaTaskQueues = rmaQueues.data();
    for (auto& queue : rmaQueues) {
      ncclIntruQueueConstruct(&queue);
    }
    peerVidmem.winHost = &peerWin;
    peerWin.size = 4096;
    peerWin.winFlags = kRmaRegistered;
    srcWin.userPtr = srcBuf;
    srcWin.winFlags = kRmaRegistered | NCCL_WIN_COLL_SYMMETRIC;
    info.peerWin = kPeerWinHandle;
    info.sendbuff = srcBuf + 8;
    info.count = 0;
  }
  ncclResult_t Run(std::string* log) {
    ncclResult_t rc = ncclSuccess;
    *log = RcclUnitTesting::CaptureLog([&] { rc = rmaTaskAppend(cc.get(), &info); });
    return rc;
  }
};

struct BadRmaCase {
  const char* warn;
  std::function<void(RmaArgsScene&)> breakIt;
  ncclResult_t rc = ncclInvalidArgument;
  int findWindowCalls = -1;
};
}  // namespace

TEST_F(EnqueueMicrotest, RmaTaskAppend_ValidPutSignal_QueuesOneTaskOnItsContext) {
  for (int symmetric : {0, 1}) {
    RmaArgsScene sc;
    sc.cc.get()->symmetricSupport = symmetric;
    sc.info.count = 4;
    sc.info.root = 2;
    sc.info.ctx = 1;
    sc.info.sigIdx = 2;
    sc.info.peerWinOffset = 64;
    std::string log;
    ASSERT_EQ(ncclSuccess, sc.Run(&log)) << log;
    EXPECT_TRUE(ncclIntruQueueEmpty(&sc.rmaQueues[0]));
    ncclTaskRma* t = ncclIntruQueueHead(&sc.rmaQueues[1]);
    ASSERT_NE(nullptr, t);
    EXPECT_EQ(nullptr, t->next);
    EXPECT_EQ(ncclFuncPutSignal, t->func);
    EXPECT_EQ(static_cast<const void*>(sc.srcBuf + 8), t->srcBuff);
    EXPECT_EQ(8u, t->srcWinOffset);
    EXPECT_EQ(&sc.srcWin, t->srcWinHost);
    EXPECT_EQ(4u, t->count);
    EXPECT_EQ(ncclFloat32, t->datatype);
    EXPECT_EQ(16u, t->bytes);
    EXPECT_EQ(1, t->ctx);
    EXPECT_EQ(2, t->signalIdx);
    EXPECT_EQ(2, t->peer);
    EXPECT_EQ(64u, t->peerWinOffset);
    EXPECT_EQ(&sc.peerWin, t->peerWinHost);
    EXPECT_EQ(NCCL_SIGNAL, t->signalMode);
    EXPECT_EQ(1, sc.cc.get()->planner.nTasksRma);
    EXPECT_EQ(sc.cc.get(), ncclGroupCommHead[ncclGroupTaskTypeCollective]);
  }
}

TEST_F(EnqueueMicrotest, RmaTaskAppend_ValidWaitSignal_QueuesOneTaskPerContext) {
  RmaArgsScene sc;
  ScopedHook rmaReady(g_rmaInitialized, [](ncclComm*) { return true; });
  ncclWaitSignalDesc_t descs[3] = {{/*opCnt=*/2, /*peer=*/1, /*sigIdx=*/0, /*ctx=*/1},
                                   {5, 3, 2, 0},
                                   {7, 2, 1, 1}};
  sc.info.coll = ncclFuncWaitSignal;
  sc.info.nDesc = 3;
  sc.info.signalDescs = descs;
  std::string log;
  ASSERT_EQ(ncclSuccess, sc.Run(&log)) << log;
  EXPECT_EQ(2, sc.cc.get()->planner.nTasksRma);
  struct {
    int ctx;
    std::vector<int> peers;
    std::vector<int> nsignals;
    std::vector<int> signalIdxs;
  } const want[] = {{0, {3}, {5}, {2}}, {1, {1, 2}, {2, 7}, {0, 1}}};
  for (const auto& w : want) {
    ncclTaskRma* t = ncclIntruQueueHead(&sc.rmaQueues[w.ctx]);
    ASSERT_NE(nullptr, t) << w.ctx;
    EXPECT_EQ(nullptr, t->next) << w.ctx;
    EXPECT_EQ(ncclFuncWaitSignal, t->func);
    EXPECT_EQ(w.ctx, t->ctx);
    EXPECT_EQ(NCCL_SIGNAL, t->signalMode);
    ASSERT_EQ(static_cast<int>(w.peers.size()), t->npeers) << w.ctx;
    EXPECT_EQ(w.peers, std::vector<int>(t->peers, t->peers + t->npeers)) << w.ctx;
    EXPECT_EQ(w.nsignals, std::vector<int>(t->nsignals, t->nsignals + t->npeers)) << w.ctx;
    EXPECT_EQ(w.signalIdxs, std::vector<int>(t->signalIdxs, t->signalIdxs + t->npeers)) << w.ctx;
  }
}

TEST_F(EnqueueMicrotest, RmaTaskAppend_EachInvalidArgument_IsRejectedWithItsOwnWarning) {
  const char* const kNeedsRma = "ncclPutSignal requires a window registered for RMA";
  const BadRmaCase cases[] = {
      {"host RMA is not supported", [](RmaArgsScene& s) { s.cc.get()->hostRmaSupport = false; }},
      {"Context 2 is invalid (must be in [0, 2))", [](RmaArgsScene& s) { s.info.ctx = 2; }},
      {"Context -1 is invalid", [](RmaArgsScene& s) { s.info.ctx = -1; }},
      {"Signal index 3 is invalid (must be in [0, 3))", [](RmaArgsScene& s) { s.info.sigIdx = 3; }},
      {"Signal index -1 is invalid", [](RmaArgsScene& s) { s.info.sigIdx = -1; }},
      {"Flags 1 is invalid (must be 0)", [](RmaArgsScene& s) { s.info.flags = 1; }},
      {"ncclPutSignal: peerWin is NULL", [](RmaArgsScene& s) { s.info.peerWin = nullptr; }},
      {kNeedsRma, [](RmaArgsScene& s) { s.peerWin.winFlags = 0; }, ncclInvalidArgument, 0},
      {"ncclPutSignal: srcBuff is NULL", [](RmaArgsScene& s) { s.info.sendbuff = nullptr; }},
      {"peerWinOffset 4096 is greater than peerWin size 4096", [](RmaArgsScene& s) { s.info.peerWinOffset = 4096; }},
      {"srcBuff is not inside a registered ncclWindow", [](RmaArgsScene& s) { s.info.sendbuff = &s; }},
      {"srcWinHost is not in a valid symmetric window",
       [](RmaArgsScene& s) {
         s.cc.get()->symmetricSupport = 1;
         s.srcWin.winFlags = kRmaRegistered;
       }},
      {kNeedsRma, [](RmaArgsScene& s) { s.srcWin.winFlags = 0; }, ncclInvalidArgument, 1},
      {"multiple physical cuMem segments",
       [](RmaArgsScene& s) {
         s.cc.get()->symmetricSupport = 1;
         g_devrWindowIsMultiSegmentValue = true;
       }},
      {"host-backed cuMem segments",
       [](RmaArgsScene& s) {
         s.cc.get()->symmetricSupport = 1;
         g_devrWindowHasSysmemSegmentValue = true;
       }},
      {"ncclSignal: count must be 0",
       [](RmaArgsScene& s) {
         s.info.coll = ncclFuncSignal;
         s.info.count = 1;
       }},
      {"called before RMA is initialized", [](RmaArgsScene& s) { s.info.coll = ncclFuncSignal; }, ncclInvalidUsage},
  };
  for (const BadRmaCase& c : cases) {
    RmaArgsScene sc;
    c.breakIt(sc);
    std::string log;
    EXPECT_EQ(c.rc, sc.Run(&log)) << c.warn;
    EXPECT_TRUE(RcclUnitTesting::LogHas(log, c.warn)) << c.warn << "\nactual log:\n" << log;
    EXPECT_EQ(nullptr, ncclGroupCommHead[ncclGroupTaskTypeCollective]) << c.warn;
    if (c.findWindowCalls >= 0) {
      EXPECT_EQ(c.findWindowCalls, sc.findWindow.calls) << c.warn;
    }
    g_devrWindowIsMultiSegmentValue = false;
    g_devrWindowHasSysmemSegmentValue = false;
  }
}

TEST_F(EnqueueMicrotest, RmaTaskAppend_WaitSignalWithABadDescriptor_IsRejected) {
  for (const BadWaitSignal& c : kBadWaitSignals) {
    RmaArgsScene sc;
    ncclWaitSignalDesc_t descs[2];
    PointAtBadWaitSignal(c, descs, &sc.info);
    std::string log;
    EXPECT_EQ(ncclInvalidArgument, sc.Run(&log)) << c.warn;
    EXPECT_TRUE(RcclUnitTesting::LogHas(log, c.warn)) << log;
  }
}

TEST_F(EnqueueMicrotest, PlannerSetCapturingGraph_StreamsFromDifferentGraphs_AreRejected) {
  const hipStream_t kCaptured = reinterpret_cast<hipStream_t>(0xA2);
  ScopedHook graphs(g_cudaGetCapturingGraph, [&](ncclCudaGraph* graph, hipStream_t stream, int mode) {
    *graph = ncclCudaGraphNone(mode);
    if (stream == kCaptured) {
      graph->graph = reinterpret_cast<hipGraph_t>(0xB0);
      graph->graphId = 7;
    }
    return ncclSuccess;
  });
  RawTaskScene sc;
  ncclGroupCommJoin(sc.cc.get(), ncclGroupTaskTypeCollective);
  ncclInfo info = sc.Info(ncclFuncAllReduce);
  for (uintptr_t uncaptured : {0xA1, 0xA3}) {
    info.stream = reinterpret_cast<hipStream_t>(uncaptured);
    ASSERT_EQ(ncclSuccess, ncclPlannerSetCapturingGraph(sc.cc.get(), &info));
  }
  EXPECT_EQ(2, sc.cc.get()->planner.numStreams);

  info.stream = kCaptured;
  ncclResult_t rc = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { rc = ncclPlannerSetCapturingGraph(sc.cc.get(), &info); });
  EXPECT_EQ(ncclInvalidUsage, rc);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "must either be all uncaptured or all captured by the same graph")) << log;
  EXPECT_EQ(2, sc.cc.get()->planner.numStreams);
  EXPECT_FALSE(ncclCudaGraphValid(sc.cc.get()->planner.capturingGraph));
}

namespace {
constexpr int kAppendRanks = 4;
constexpr int kAppendRank = 1;
constexpr int kAppendPeer = 2;  // round 1 as a send target and round 3 as a recv source
constexpr int kAppendSendRound = 1;
constexpr int kAppendRecvRound = 3;
constexpr int kAppendChannels = 64;
constexpr int kAppendStride = 4;
constexpr int kAppendBase = 16;
constexpr int kAppendConnIndex = 1;

// A halved single-node MLOPart comm (Base 16, stride 4) with the schedule, channel and connect state that
// p2pTaskAppend's preconnect walks, so the channels it claims can be read back off the connect masks.
struct P2pAppendScene : CeAppendScene {
  std::vector<std::remove_pointer_t<decltype(ncclComm::p2pSchedule)>> schedule;
  std::vector<ncclKernelPlanner::Peer> peers;
  std::vector<struct channelMasks> connectSend;
  std::vector<struct channelMasks> connectRecv;
  std::vector<ncclChannelPeer> channelPeers;
  std::vector<ncclChannelPeer*> peerSlots;
  float buffer[256] = {};

  P2pAppendScene()
    : schedule(kAppendRanks),
      peers(kAppendRanks),
      connectSend(kAppendRanks * NCCL_MAX_CONNS),
      connectRecv(kAppendRanks * NCCL_MAX_CONNS),
      channelPeers(static_cast<size_t>(kAppendChannels) * kAppendRanks),
      peerSlots(static_cast<size_t>(kAppendChannels) * kAppendRanks) {
    ncclComm* c = cc.get();
    c->rank = kAppendRank;
    c->nRanks = kAppendRanks;
    c->nNodes = 1;
    c->hasMloPart = true;
    c->p2pnChannels = kAppendChannels;
    c->p2pnChannelsPerPeer = kAppendStride;
    c->p2pnChannelsPerPeerBase = kAppendBase;
    c->p2pChannelShiftSize = 0;
    c->config.maxCTAs = NCCL_CONFIG_UNDEF_INT;
    for (int round = 0; round < kAppendRanks; round++) {
      schedule[round].sendRank = (kAppendRank + round) % kAppendRanks;
      schedule[round].recvRank = (kAppendRank - round + kAppendRanks) % kAppendRanks;
    }
    c->p2pSchedule = schedule.data();
    c->planner.peers = peers.data();
    c->connectSend = connectSend.data();
    c->connectRecv = connectRecv.data();
    for (int channelId = 0; channelId < kAppendChannels; channelId++) {
      for (int peer = 0; peer < kAppendRanks; peer++) {
        size_t slot = static_cast<size_t>(channelId) * kAppendRanks + peer;
        peerSlots[slot] = &channelPeers[slot];
      }
      c->channels[channelId].peers = &peerSlots[static_cast<size_t>(channelId) * kAppendRanks];
    }
    c->preconnectNext = reinterpret_cast<ncclComm*>(0x1);  // ncclGroupCommPreconnect only acts on this value
    ncclMemoryPoolConstruct(&c->memPool_ncclTaskP2p);
  }
  ~P2pAppendScene() { ncclGroupCommPreconnectHead = nullptr; }

  ncclResult_t Append(bool isSendNotRecv, ncclFunc_t collAPI) {
    ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/false, NCCL_ALGO_RING);
    info.stream = kRawStream;
    info.collConfig.maxCTAs = NCCL_CONFIG_UNDEF_INT;
    return p2pTaskAppend(cc.get(), &info, isSendNotRecv ? ncclFuncSend : ncclFuncRecv, collAPI, buffer, 256,
                         ncclFloat32, kAppendPeer, /*allowUB=*/false);
  }
  bool Seen(bool isSendNotRecv) {
    return isSendNotRecv ? peers[kAppendPeer].sendSeen : peers[kAppendPeer].recvSeen;
  }
  std::vector<int> Claimed(bool isSendNotRecv) {
    const struct channelMasks& mask = (isSendNotRecv ? connectSend : connectRecv)[kAppendPeer + CHANNEL_MASK_OFFSET(
                                                                                    kAppendRanks, kAppendConnIndex)];
    std::vector<int> channelIds;
    for (int channelId = 0; channelId < MAXCHANNELS; channelId++) {
      if (mask.masks[channelId / 64] & (1ULL << (channelId % 64))) channelIds.push_back(channelId);
    }
    return channelIds;
  }
  ncclConnector& Conn(bool isSendNotRecv, int channelId) {
    ncclChannelPeer& peer = channelPeers[static_cast<size_t>(channelId) * kAppendRanks + kAppendPeer];
    return isSendNotRecv ? peer.send[kAppendConnIndex] : peer.recv[kAppendConnIndex];
  }
};
}  // namespace

// On a halved single-node comm alltoall takes the stride (4 parts, base = round) and gather takes Base
// (16 parts, base = round * 4), so one peer needs both blocks. The side must not be marked seen after the
// alltoall, or the gather would skip its blocks.
TEST_F(EnqueueMicrotest, P2pTaskAppend_HalvedMloPart_AlltoAllThenGatherToOnePeer_ConnectsBothBlocks) {
  for (bool isSendNotRecv : {true, false}) {
    P2pAppendScene sc;
    const int round = isSendNotRecv ? kAppendSendRound : kAppendRecvRound;
    std::vector<int> alltoallChannels;
    std::vector<int> gatherChannels;
    for (int part = 0; part < kAppendStride; part++) alltoallChannels.push_back(round * kAppendStride + part);
    for (int part = 0; part < kAppendBase; part++) gatherChannels.push_back(round * kAppendBase + part);
    std::vector<int> bothBlocks = alltoallChannels;
    bothBlocks.insert(bothBlocks.end(), gatherChannels.begin(), gatherChannels.end());

    ASSERT_EQ(ncclSuccess, sc.Append(isSendNotRecv, ncclFuncAlltoAll));
    EXPECT_FALSE(sc.Seen(isSendNotRecv)) << "side " << isSendNotRecv;
    EXPECT_EQ(alltoallChannels, sc.Claimed(isSendNotRecv)) << "side " << isSendNotRecv;
    EXPECT_EQ(sc.cc.get(), ncclGroupCommPreconnectHead) << "side " << isSendNotRecv;

    ASSERT_EQ(ncclSuccess, sc.Append(isSendNotRecv, ncclFuncGather));
    EXPECT_FALSE(sc.Seen(isSendNotRecv)) << "side " << isSendNotRecv;
    EXPECT_EQ(bothBlocks, sc.Claimed(isSendNotRecv)) << "side " << isSendNotRecv;
    for (int channelId : bothBlocks) {
      EXPECT_EQ(1, sc.Conn(isSendNotRecv, channelId).hasSeen)
        << "side " << isSendNotRecv << " channel " << channelId;
    }
  }
}

// ===========================================================================
// graphUsageMode warning -- collTaskAppend, p2pTaskAppend and ceCollTaskAppend log it, profiler.cc does not
// ===========================================================================

namespace {
const hipStream_t kGraphUsageCapturedStream = reinterpret_cast<hipStream_t>(0xC1);
const hipStream_t kGraphUsagePlainStream = reinterpret_cast<hipStream_t>(0xC2);

size_t CountOccurrences(const std::string& log, const std::string& needle) {
  size_t n = 0;
  for (size_t pos = log.find(needle); pos != std::string::npos; pos = log.find(needle, pos + needle.size())) ++n;
  return n;
}

enum class GraphUsageApi { Coll, P2p, CeColl };

const GraphUsageApi kGraphUsageApis[] = {GraphUsageApi::Coll, GraphUsageApi::P2p, GraphUsageApi::CeColl};

const char* GraphUsageApiName(GraphUsageApi api) {
  switch (api) {
  case GraphUsageApi::Coll: return "collTaskAppend";
  case GraphUsageApi::P2p: return "p2pTaskAppend";
  case GraphUsageApi::CeColl: return "ceCollTaskAppend";
  }
  return "";
}

// Runs one API-level append on a comm configured with `mode` and returns what it logged.
std::string AppendUnderGraphUsageMode(GraphUsageApi api, int mode, bool captured) {
  ScopedHook graphs(g_cudaGetCapturingGraph, [](ncclCudaGraph* graph, hipStream_t stream, int graphMode) {
    *graph = ncclCudaGraphNone(graphMode);
    if (stream == kGraphUsageCapturedStream) {
      graph->graph = reinterpret_cast<hipGraph_t>(0xB0);
      graph->graphId = 7;
    }
    return ncclSuccess;
  });
  CollTaskComm plain;
  CeAppendScene ce;  // ceCollTaskAppend needs CE initialized and the comm out of every group
  ncclComm* comm = api == GraphUsageApi::CeColl ? ce.cc.get() : plain.get();
  comm->config.graphUsageMode = mode;
  std::vector<ncclKernelPlanner::Peer> peers(comm->nRanks);
  comm->planner.peers = peers.data();  // rank == peer below, so only the send queue is touched
  ncclInfo info = MakeCollInfo(comm, /*decisionValid=*/false, NCCL_ALGO_RING);
  info.stream = captured ? kGraphUsageCapturedStream : kGraphUsagePlainStream;
  const RcclUnitTesting::ScopedDebugLogging infoOn(NCCL_LOG_INFO, ~0ULL);
  ncclResult_t rc = ncclInternalError;
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    switch (api) {
    case GraphUsageApi::Coll: rc = collTaskAppend(comm, &info, ncclDevRedOpFull{}); break;
    case GraphUsageApi::P2p: {
      float buf = 0;
      rc = p2pTaskAppend(comm, &info, ncclFuncSend, ncclFuncSend, &buf, 1, ncclFloat32, /*peer=*/comm->rank,
                         /*allowUB=*/false);
      break;
    }
    case GraphUsageApi::CeColl:
      info.coll = ncclFuncAllGather;
      rc = ceCollTaskAppend(comm, &info, nullptr, nullptr, nullptr, nullptr, ncclDevRedOpFull{});
      break;
    }
  });
  EXPECT_EQ(ncclSuccess, rc);
  switch (api) {
  case GraphUsageApi::Coll: EXPECT_EQ(1, comm->planner.nTasksColl); break;
  case GraphUsageApi::P2p: EXPECT_EQ(1, comm->planner.nTasksP2p); break;
  case GraphUsageApi::CeColl: EXPECT_FALSE(ncclIntruQueueEmpty(&comm->planner.collCeTaskQueue)); break;
  }
  EXPECT_EQ(captured, ncclCudaGraphValid(comm->planner.capturingGraph));
  return log;
}
}  // namespace

TEST_F(EnqueueMicrotest, TaskAppend_CapturedGraphWithGraphUsageModeZero_LogsTheViolationOnce) {
  for (GraphUsageApi api : kGraphUsageApis) {
    SCOPED_TRACE(GraphUsageApiName(api));
    const std::string log = AppendUnderGraphUsageMode(api, /*mode=*/0, /*captured=*/true);
    EXPECT_EQ(1u, CountOccurrences(log, "graphUsageMode is set to 0 but the user is capturing graphs")) << log;
  }
}

TEST_F(EnqueueMicrotest, TaskAppend_GraphUsageModeNonZeroOrNoCapture_LogsNoViolation) {
  struct Case {
    int mode;
    bool captured;
  };
  for (GraphUsageApi api : kGraphUsageApis) {
    for (Case c : {Case{1, true}, Case{2, true}, Case{0, false}}) {
      SCOPED_TRACE(::testing::Message() << GraphUsageApiName(api) << " mode=" << c.mode << " captured=" << c.captured);
      const std::string log = AppendUnderGraphUsageMode(api, c.mode, c.captured);
      EXPECT_FALSE(RcclUnitTesting::LogHas(log, "graphUsageMode")) << log;
    }
  }
}

// ===========================================================================
// taskAppend -- collectives lowered to per-peer Send/Recv tasks
// ===========================================================================

namespace {
// Single-node comm on which every fan-out reaches p2pTaskAppend for each peer: a planner slot and
// a schedule round per peer, a channel-0 connector per rank, and connect masks.
struct FanoutScene {
  static constexpr size_t kCount = 4;  // int32 elements per peer
  CollTaskComm cc;
  std::vector<ncclKernelPlanner::Peer> peers;
  std::vector<std::remove_pointer_t<decltype(ncclComm::p2pSchedule)>> schedule;
  std::vector<ncclChannelPeer> channelPeers;
  std::vector<ncclChannelPeer*> channelPeerSlots;
  std::vector<channelMasks> connectSend, connectRecv;
  std::vector<int32_t> bigA, bigB, small;
  int savedMask = ncclProfilerEventMask;

  explicit FanoutScene(int nRanks, int rank = 0) {
    ncclComm* comm = cc.get();
    comm->nRanks = nRanks;
    comm->rank = rank;
    comm->nNodes = 1;
    comm->maxLocalRanks = nRanks;
    peers.resize(nRanks);
    schedule.resize(nRanks);
    channelPeers.resize(nRanks);
    channelPeerSlots.resize(nRanks);
    connectSend.resize(static_cast<size_t>(nRanks) * NCCL_MAX_CONNS);
    connectRecv.resize(static_cast<size_t>(nRanks) * NCCL_MAX_CONNS);
    for (int r = 0; r < nRanks; ++r) {
      schedule[r].sendRank = r;
      schedule[r].recvRank = r;
      channelPeerSlots[r] = &channelPeers[r];
    }
    comm->planner.peers = peers.data();
    comm->p2pSchedule = schedule.data();
    comm->p2pnChannels = 1;
    comm->p2pnChannelsPerPeer = 1;
    comm->channels[0].peers = channelPeerSlots.data();
    comm->connectSend = connectSend.data();
    comm->connectRecv = connectRecv.data();
    for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
      comm->groupNext[type] = reinterpret_cast<ncclComm*>(NCCL_COMM_GROUP_INVALID);
    }
    ClearGroupHeads();
    bigA.assign(nRanks * kCount, 0);
    bigB.assign(nRanks * kCount, 0);
    small.assign(kCount, 0);
  }
  ~FanoutScene() {
    ClearGroupHeads();
    ncclProfilerEventMask = savedMask;
  }
  static void ClearGroupHeads() {
    for (int type = 0; type < ncclGroupTaskTypeNum; ++type) ncclGroupCommHead[type] = nullptr;
  }

  // `root` is the root of Gather and Scatter.
  ncclInfo Info(ncclFunc_t coll, bool inPlace, int root = 0) {
    ncclInfo info{};
    info.comm = cc.get();
    info.coll = coll;
    info.root = root;
    info.datatype = ncclInt32;
    info.op = ncclSum;
    info.count = kCount;
    info.chunkSteps = 1;
    info.sliceSteps = 1;
    int32_t* ownBlock = bigA.data() + cc.get()->rank * kCount;
    switch (coll) {
    case ncclFuncAlltoAll:
      info.sendbuff = bigA.data();
      info.recvbuff = inPlace ? bigA.data() : bigB.data();
      break;
    case ncclFuncAllGather:
    case ncclFuncGather:
      info.useDirect = coll == ncclFuncAllGather;
      info.recvbuff = bigA.data();
      info.sendbuff = inPlace ? ownBlock : small.data();
      break;
    case ncclFuncScatter:
      info.sendbuff = bigA.data();
      info.recvbuff = inPlace ? ownBlock : small.data();
      break;
    case ncclFuncReduceScatter:
      info.useDirect = true;
      info.sendbuff = bigA.data();
      info.recvbuff = inPlace ? ownBlock : small.data();
      break;
    default:
      ADD_FAILURE() << "not a fan-out: " << coll;
    }
    return info;
  }

  int ExpectedTasks(ncclFunc_t coll, bool inPlace, bool batching, int root = 0) const {
    int n = cc.storage->nRanks;
    bool rooted = coll == ncclFuncGather || coll == ncclFuncScatter;
    if (rooted && cc.storage->rank != root) return 1;
    int all = rooted ? n + 1 : 2 * n;
    return inPlace && !batching ? all - 2 : all;
  }

  // Every queued task as (send, peer, buffer), sorted.
  using Task = std::tuple<bool, int, const void*>;
  std::vector<Task> QueuedTasks() const {
    std::vector<Task> tasks;
    const ncclComm* comm = cc.storage.get();
    for (int peer = 0; peer < comm->nRanks; ++peer) {
      for (bool send : {false, true}) {
        const auto& q = send ? comm->planner.peers[peer].sendQueue : comm->planner.peers[peer].recvQueue;
        for (const ncclTaskP2p* t = q.head; t != nullptr; t = t->next) {
          EXPECT_EQ(peer, t->root);
          tasks.emplace_back(send, peer, t->buff);
        }
      }
    }
    std::sort(tasks.begin(), tasks.end());
    return tasks;
  }
};

// What the profiler hooks saw, in order.
struct FanoutEvent {
  enum Kind { kCollApiStart, kP2pApiStart, kCollApiStop } kind;
  ncclFunc_t func;
};
}  // namespace

TEST_F(EnqueueMicrotest, TaskAppend_Fanout_BracketsEveryP2pApiEventInOneCollApiEvent) {
  for (ncclFunc_t coll : {ncclFuncAlltoAll, ncclFuncAllGather, ncclFuncGather, ncclFuncScatter}) {
    for (bool inPlace : {false, true}) {
      for (bool batching : {false, true}) {
        FanoutScene sc(/*nRanks=*/4);
        ncclProfilerEventMask = NCCL_PROFILER_P2P_COLL_API_MASK;
        SetBatchParam(batching ? 1 : 0);
        std::vector<FanoutEvent> log;
        ScopedHook start(g_profilerStartP2pCollApiEvent, [&](ncclInfo* info, bool, bool* started) {
          log.push_back({FanoutEvent::kCollApiStart, info->coll});
          *started = true;
          return ncclSuccess;
        });
        ScopedHook p2pApi(g_profilerStartP2pApiEvent, [&](ncclInfo* info, bool) {
          log.push_back({FanoutEvent::kP2pApiStart, info->coll});
          return ncclSuccess;
        });
        ScopedHook stop(g_profilerStopCollApiEvent, [&]() {
          log.push_back({FanoutEvent::kCollApiStop, ncclFuncSend});
          return ncclSuccess;
        });
        ncclInfo info = sc.Info(coll, inPlace);
        const std::string what = std::string(ncclFuncToString(coll)) + (inPlace ? " in place" : " out of place") +
                                  (batching ? ", batching on" : ", batching off");
        ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info)) << what;

        const int tasks = sc.ExpectedTasks(coll, inPlace, batching);
        EXPECT_EQ(tasks, sc.cc.get()->planner.nTasksP2p) << what;
        ASSERT_EQ(static_cast<size_t>(tasks) + 2, log.size()) << what;
        EXPECT_EQ(FanoutEvent::kCollApiStart, log.front().kind) << what;
        EXPECT_EQ(coll, log.front().func) << what << ": the CollApi event names the call, not Send/Recv";
        for (size_t i = 1; i + 1 < log.size(); ++i) {
          EXPECT_EQ(FanoutEvent::kP2pApiStart, log[i].kind) << what << " event " << i;
          EXPECT_TRUE(log[i].func == ncclFuncSend || log[i].func == ncclFuncRecv) << what << " event " << i;
        }
        EXPECT_EQ(FanoutEvent::kCollApiStop, log.back().kind) << what;
      }
    }
  }
}

TEST_F(EnqueueMicrotest, TaskAppend_Fanout_NoBracketUnlessAPluginTakesCollApiAndP2pApi) {
  for (int mask : {0, int(ncclProfileColl | ncclProfileP2p), int(ncclProfileCollApi | ncclProfileP2p),
                   int(ncclProfileP2pApi | ncclProfileColl)}) {
    FanoutScene sc(/*nRanks=*/4);
    ncclProfilerEventMask = mask;
    ScopedHook start(g_profilerStartP2pCollApiEvent, [](ncclInfo*, bool, bool* started) {
      *started = true;
      return ncclSuccess;
    });
    ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
    ncclInfo info = sc.Info(ncclFuncAlltoAll, /*inPlace=*/false);
    ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info)) << mask;
    EXPECT_EQ(0, start.calls) << mask;
    EXPECT_EQ(0, stop.calls) << mask;
    EXPECT_EQ(8, sc.cc.get()->planner.nTasksP2p) << mask << ": the tasks are posted regardless";
  }
}

TEST_F(EnqueueMicrotest, TaskAppend_FanoutFailingMidway_StillStopsItsCollApiEvent) {
  FanoutScene sc(/*nRanks=*/4);
  ncclProfilerEventMask = NCCL_PROFILER_P2P_COLL_API_MASK;
  ScopedHook start(g_profilerStartP2pCollApiEvent, [](ncclInfo*, bool, bool* started) {
    *started = true;
    return ncclSuccess;
  });
  int p2pApiCalls = 0;
  ScopedHook p2pApi(g_profilerStartP2pApiEvent, [&](ncclInfo*, bool) {
    return ++p2pApiCalls == 3 ? ncclInternalError : ncclSuccess;
  });
  ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
  ncclInfo info = sc.Info(ncclFuncAlltoAll, /*inPlace=*/false);
  EXPECT_EQ(ncclInternalError, taskAppend(sc.cc.get(), &info));
  EXPECT_EQ(1, start.calls);
  EXPECT_EQ(1, stop.calls) << "left open, a plugin would take the thread's next Send/Recv as part of this call";
}

TEST_F(EnqueueMicrotest, TaskAppend_FanoutTheProfilerDidNotStart_IsNotStopped) {
  FanoutScene sc(/*nRanks=*/4);
  ncclProfilerEventMask = NCCL_PROFILER_P2P_COLL_API_MASK;
  ScopedHook start(g_profilerStartP2pCollApiEvent, [](ncclInfo*, bool, bool* started) {
    *started = false;  // e.g. the only plugin taking CollApi lacks P2pApi
    return ncclSuccess;
  });
  ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
  ncclInfo info = sc.Info(ncclFuncScatter, /*inPlace=*/false);
  ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info));
  EXPECT_EQ(1, start.calls);
  EXPECT_EQ(0, stop.calls) << "stopping would hit a stale handle in the thread's API state";
}

// Off rank 0 and off the root, each task still goes to the right peer with the right block: the
// self-block offsets and the non-root branches only differ from rank 0's there.
TEST_F(EnqueueMicrotest, TaskAppend_Fanout_PostsEachPeerItsOwnBlockAtAnyRank) {
  constexpr int kRanks = 4, kRank = 2;
  for (ncclFunc_t coll : {ncclFuncAlltoAll, ncclFuncAllGather, ncclFuncGather, ncclFuncScatter}) {
    const bool rooted = coll == ncclFuncGather || coll == ncclFuncScatter;
    for (int root : rooted ? std::vector<int>{1, kRank} : std::vector<int>{0}) {
      for (bool inPlace : {false, true}) {
        for (bool batching : {false, true}) {
          FanoutScene sc(kRanks, kRank);
          SetBatchParam(batching ? 1 : 0);
          ncclInfo info = sc.Info(coll, inPlace, root);
          const char* send = static_cast<const char*>(info.sendbuff);
          const char* recv = static_cast<const char*>(info.recvbuff);
          const size_t block = FanoutScene::kCount * sizeof(int32_t);
          const bool skipSelf = inPlace && !batching && (!rooted || root == kRank);
          std::vector<FanoutScene::Task> want;
          for (int r = 0; r < kRanks; ++r) {
            if (r == kRank && skipSelf) continue;
            switch (coll) {
            case ncclFuncAlltoAll:
              want.emplace_back(true, r, send + r * block);
              want.emplace_back(false, r, recv + r * block);
              break;
            case ncclFuncAllGather:
              want.emplace_back(true, r, send);
              want.emplace_back(false, r, recv + r * block);
              break;
            case ncclFuncGather:
              if (r == root) want.emplace_back(true, r, send);
              if (root == kRank) want.emplace_back(false, r, recv + r * block);
              break;
            default:  // Scatter
              if (root == kRank) want.emplace_back(true, r, send + r * block);
              if (r == root) want.emplace_back(false, r, recv);
              break;
            }
          }
          std::sort(want.begin(), want.end());
          const std::string what = std::string(ncclFuncToString(coll)) + " root " + std::to_string(root) +
                                   (inPlace ? " in place" : " out of place") +
                                   (batching ? ", batching on" : ", batching off");
          ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info)) << what;
          EXPECT_EQ(want, sc.QueuedTasks()) << what;
          EXPECT_EQ(sc.ExpectedTasks(coll, inPlace, batching, root), sc.cc.get()->planner.nTasksP2p) << what;
        }
      }
    }
  }
}

// A plugin keeps a captured call alive for its replays, so the fan-out must report capture.
TEST_F(EnqueueMicrotest, TaskAppend_Fanout_ReportsWhetherTheCallIsCaptured) {
  for (bool captured : {false, true}) {
    FanoutScene sc(/*nRanks=*/4);
    ncclProfilerEventMask = NCCL_PROFILER_P2P_COLL_API_MASK;
    ScopedHook graphs(g_cudaGetCapturingGraph, [&](ncclCudaGraph* graph, hipStream_t, int mode) {
      *graph = ncclCudaGraphNone(mode);
      if (captured) {
        graph->graph = reinterpret_cast<hipGraph_t>(0xB0);
        graph->graphId = 7;
      }
      return ncclSuccess;
    });
    std::vector<bool> reported;
    ScopedHook start(g_profilerStartP2pCollApiEvent, [&](ncclInfo*, bool isGraphCaptured, bool* started) {
      reported.push_back(isGraphCaptured);
      *started = true;
      return ncclSuccess;
    });
    ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
    ncclInfo info = sc.Info(ncclFuncAlltoAll, /*inPlace=*/false);
    ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info)) << captured;
    EXPECT_EQ(std::vector<bool>{captured}, reported);
  }
}

TEST_F(EnqueueMicrotest, TaskAppend_DirectReduceScatter_PostsItsTasksWithoutACollApiEvent) {
  FanoutScene sc(/*nRanks=*/4);
  ncclProfilerEventMask = NCCL_PROFILER_P2P_COLL_API_MASK;
  ScopedHook start(g_profilerStartP2pCollApiEvent, [](ncclInfo*, bool, bool* started) {
    *started = true;
    return ncclSuccess;
  });
  ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
  ncclInfo info = sc.Info(ncclFuncReduceScatter, /*inPlace=*/false);
  ASSERT_EQ(ncclSuccess, taskAppend(sc.cc.get(), &info));
  EXPECT_EQ(0, start.calls) << "its reduce phase is a regular collective that reports the call";
  EXPECT_EQ(0, stop.calls);
  EXPECT_EQ(8, sc.cc.get()->planner.nTasksP2p);
}

// collTaskAppend and ceCollTaskAppend stop the CollApi event they start, error returns included.
TEST_F(EnqueueMicrotest, CollTaskAppend_StopsItsCollApiEventOnSuccessAndOnError) {
  for (bool fail : {false, true}) {
    CollTaskComm cc;
    ncclInfo info = MakeCollInfo(cc.get(), /*decisionValid=*/false, NCCL_ALGO_RING);
    // As for a per-call algSelection that forceAlgSelection cannot let go of.
    ScopedHook algMask(g_collConfigGetAlgMask, [&](const ncclCollConfig_t*, ncclFunc_t, rcclTuningMask* mask) {
      *mask = rcclTuningMask();
      return fail ? ncclInvalidArgument : ncclSuccess;
    });
    ScopedHook start(g_profilerStartCollApiEvent, [](ncclInfo*, bool) { return ncclSuccess; });
    ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
    EXPECT_EQ(fail ? ncclInvalidArgument : ncclSuccess, collTaskAppend(cc.get(), &info, ncclDevRedOpFull{}));
    EXPECT_EQ(1, algMask.calls) << fail;
    EXPECT_EQ(1, start.calls) << fail;
    EXPECT_EQ(1, stop.calls) << (fail ? "left open by the error return" : "not stopped");
  }
}

TEST_F(EnqueueMicrotest, CeCollTaskAppend_StopsItsCollApiEvent) {
  CeAppendScene scene;
  ScopedHook start(g_profilerStartCollApiEvent, [](ncclInfo*, bool) { return ncclSuccess; });
  ScopedHook stop(g_profilerStopCollApiEvent, []() { return ncclSuccess; });
  ASSERT_EQ(ncclSuccess, scene.Append(ncclFuncAllGather));
  EXPECT_EQ(1, start.calls);
  EXPECT_EQ(1, stop.calls);
}
