/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ncclPrepareTasks, including the direct-AllGather costing it does for ncclGroupSimulateEnd.
// Included into enqueue-test.cc's translation unit; see README.md.

// ===========================================================================
// ncclGroupSimulateEnd estimatedTime: Direct AllGather is lowered to per-peer
// sends, so no collective task is costed. ncclPrepareTasks still costs it, and
// does not overwrite a non-negative estimate.
// ===========================================================================

namespace {
// Empty collective sorter, one send queue. ncclPrepareTasks reaches
// rcclSimulateDirectAllGather without scheduling a collective. The fast-path
// hook aborts unless a test installs it; ncclPrepareTasks calls it unconditionally.
struct DirectAllGatherScene {
  AlgoInfoComm cc;
  std::vector<ncclKernelPlanner::Peer> peers;
  ncclTaskP2p p2p{};
  bool algoNeedConnect[NCCL_NUM_ALGORITHMS] = {};
  bool needConnect = false;
  bool needGenkDevComm = false;

  DirectAllGatherScene() : peers(static_cast<size_t>(cc.get()->nRanks)) {
    ncclComm* comm = cc.get();
    comm->planner.peers = peers.data();
    comm->planner.capturingGraph = ncclCudaGraphNone(comm->config.graphUsageMode);
    comm->symmetricSupport = false;
    g_rcclSetCeAllReduceFastPath = [](struct ncclComm*) {};
  }

  void enqueue(ncclFunc_t collAPI, size_t count) {
    p2p = ncclTaskP2p{};
    p2p.collAPI = collAPI;
    p2p.count = count;
    p2p.datatype = ncclFloat32;
    ncclIntruQueueEnqueue(&peers[0].sendQueue, &p2p);
  }

  ncclResult_t run(ncclSimInfo_t* sim) {
    return ncclPrepareTasks(cc.get(), algoNeedConnect, &needConnect, &needGenkDevComm, sim);
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, PrepareTasks_DirectAllGather_ReportsCostModelTime) {
  DirectAllGatherScene scene;
  constexpr size_t count = 1024;
  scene.enqueue(ncclFuncAllGather, count);
  // getAlgoInfo costs count * nRanks for AllGather. A wrong func or count must
  // not still report this time.
  const size_t nBytes =
    ncclTypeSize(ncclFloat32) * ncclFuncMaxSendRecvCount(ncclFuncAllGather, scene.cc.get()->nRanks, count);
  g_topoGetAlgoTime = [=](struct ncclComm*, int coll, int, int, size_t bytes, int, float* time) {
    if (time) *time = (coll == ncclFuncAllGather && bytes == nBytes) ? kChosenModelUs : NCCL_ALGO_PROTO_IGNORE;
    return ncclSuccess;
  };
  ncclSimInfo_t sim = NCCL_SIM_INFO_INITIALIZER;

  ASSERT_EQ(ncclSuccess, scene.run(&sim));
  EXPECT_FLOAT_EQ(kChosenModelUs, sim.estimatedTime)
      << "a direct AllGather never creates a collective task; the simulation still has to cost it";
}

TEST_F(EnqueueMicrotest, PrepareTasks_DirectAllGather_LeavesANonNegativeEstimate) {
  // A collective earlier in the group would already have stored a time, including
  // a literal 0. Direct AllGather must not overwrite either.
  for (float already : {0.0f, 7.0f}) {
    DirectAllGatherScene scene;
    scene.enqueue(ncclFuncAllGather, 1024);
    ScriptCellTime(NCCL_ALGO_TREE, NCCL_PROTO_LL, kChosenModelUs, kChosenModelUs);
    ncclSimInfo_t sim = NCCL_SIM_INFO_INITIALIZER;
    sim.estimatedTime = already;

    ASSERT_EQ(ncclSuccess, scene.run(&sim)) << already;
    EXPECT_FLOAT_EQ(already, sim.estimatedTime) << already;
  }
}

TEST_F(EnqueueMicrotest, PrepareTasks_NonAllGatherSend_LeavesEstimateUnset) {
  DirectAllGatherScene scene;
  scene.enqueue(ncclFuncReduceScatter, 1024);
  ScriptCellTime(NCCL_ALGO_TREE, NCCL_PROTO_LL, kChosenModelUs, kChosenModelUs);
  ncclSimInfo_t sim = NCCL_SIM_INFO_INITIALIZER;

  ASSERT_EQ(ncclSuccess, scene.run(&sim));
  EXPECT_FLOAT_EQ(NCCL_UNDEF_FLOAT, sim.estimatedTime);
}

TEST_F(EnqueueMicrotest, PrepareTasks_ZeroCountAllGather_LeavesEstimateUnset) {
  DirectAllGatherScene scene;
  scene.enqueue(ncclFuncAllGather, 0);
  ScriptCellTime(NCCL_ALGO_TREE, NCCL_PROTO_LL, kChosenModelUs, kChosenModelUs);
  ncclSimInfo_t sim = NCCL_SIM_INFO_INITIALIZER;

  ASSERT_EQ(ncclSuccess, scene.run(&sim));
  EXPECT_FLOAT_EQ(NCCL_UNDEF_FLOAT, sim.estimatedTime);
}

TEST_F(EnqueueMicrotest, PrepareTasks_NullSimInfo_Succeeds) {
  // A real launch passes a null simulation. The direct-AllGather costing must not run.
  DirectAllGatherScene scene;
  scene.enqueue(ncclFuncAllGather, 1024);
  ASSERT_EQ(ncclSuccess, scene.run(nullptr));
}

// ===========================================================================
// AllReduce aggregation and the bias pointer (ROCM-36596)
//
// ncclPrepareTasks tunes consecutive tasks of similar size as one. acc is the
// bias buffer of ncclAllReduceWithBias, nullptr for ncclAllReduce, and selects
// both the kernel and the value it adds. Each call must keep its own, whatever
// it is grouped with. These tests do not pin which tasks may share a batch,
// except that plain AllReduces still do.
// ===========================================================================

namespace {
constexpr int kPlainAllReduceKernel = 200;
constexpr int kBiasAllReduceKernel = 201;

// A group of float32 sum AllReduces, appended by the production collTaskAppend so that
// the planner's own sorter decides which task leads a batch. Ring/Simple always wins
// tuning, and only its plain and bias kernels exist. A task is named by its recvbuff.
struct GroupedAllReduceScene {
  AlgoInfoComm cc;
  bool algoNeedConnect[NCCL_NUM_ALGORITHMS] = {};
  bool needConnect = false;
  bool needGenkDevComm = false;
  std::vector<size_t> tunedBytes;  // message size of each tuning decision
  // Only the addresses are used.
  float biasA = 0;
  float biasB = 0;
  float recvFirst = 0;
  float recvSecond = 0;

  GroupedAllReduceScene() {
    ncclComm* comm = cc.get();
    comm->nChannels = 4;
    comm->planner.capturingGraph = ncclCudaGraphNone(comm->config.graphUsageMode);
    ncclMemoryStackConstruct(&comm->memScoped);
    ncclMemoryStackConstruct(&comm->memPermanent);  // collTaskAppend allocates its tasks here
    g_rcclSetCeAllReduceFastPath = [](struct ncclComm*) {};
    g_ncclRegisterCollNvlsBuffers = [](struct ncclComm*, struct ncclTaskColl*, void**, void**, ncclCommCallbackQueue*,
                                       bool*) { return ncclSuccess; };
    g_topoGetAlgoTime = [this](struct ncclComm*, int, int algo, int proto, size_t nBytes, int, float* time) {
      const bool chosen = algo == NCCL_ALGO_RING && proto == NCCL_PROTO_SIMPLE;
      if (chosen) tunedBytes.push_back(nBytes);
      *time = chosen ? 1.0f : 1000.0f;
      return ncclSuccess;
    };
    ncclDevFuncNameToId[kernelKey(/*acc=*/0)] = kPlainAllReduceKernel;
    ncclDevFuncNameToId[kernelKey(/*acc=*/1)] = kBiasAllReduceKernel;
  }
  ~GroupedAllReduceScene() {
    ncclMemoryStackDestruct(&cc.get()->memScoped);
    ncclMemoryStackDestruct(&cc.get()->memPermanent);
  }

  // Mirrors ncclDevFuncId's general-collective key (device.h).
  static uint64_t kernelKey(int acc) {
    return (uint64_t(ncclFuncAllReduce) << RCCL_COLL_SHIFT) | (uint64_t(NCCL_ALGO_RING) << RCCL_ALGO_SHIFT) |
           (uint64_t(NCCL_PROTO_SIMPLE) << RCCL_PROTO_SHIFT) | (uint64_t(ncclDevSum) << RCCL_REDOP_SHIFT) |
           (uint64_t(ncclFloat32) << RCCL_DTYPE_SHIFT) | (uint64_t(acc) << RCCL_ACC_SHIFT);
  }

  // ncclAllReduce when acc is nullptr, ncclAllReduceWithBias otherwise.
  void append(float* recvbuff, size_t count, const void* acc, int ctaPolicy = NCCL_CTA_POLICY_DEFAULT) {
    ncclInfo info{};
    info.comm = cc.get();
    info.coll = ncclFuncAllReduce;
    info.op = ncclSum;
    info.datatype = ncclFloat32;
    info.count = count;
    info.recvbuff = recvbuff;
    info.chunkSteps = 1;
    info.sliceSteps = 1;
    info.acc = acc;
    info.collConfig.CTAPolicy = ctaPolicy;
    ncclDevRedOpFull opDev{};
    opDev.op = ncclDevSum;
    ASSERT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  }

  void prepare() {
    ASSERT_EQ(ncclSuccess,
              ncclPrepareTasks(cc.get(), algoNeedConnect, &needConnect, &needGenkDevComm, /*simInfo=*/nullptr));
  }

  void expectAcc(const char* call, const float* recvbuff, const void* acc) {
    for (ncclTaskColl* task = ncclIntruQueueHead(&cc.get()->planner.collTaskQueue); task != nullptr;
         task = task->next) {
      if (task->recvbuff != recvbuff) continue;
      EXPECT_EQ(acc, task->acc) << call << " must keep the bias pointer it was called with (nullptr if plain)";
      EXPECT_EQ(acc != nullptr ? kBiasAllReduceKernel : kPlainAllReduceKernel, task->devFuncId)
        << call << " must run the " << (acc != nullptr ? "bias" : "plain") << " kernel";
      return;
    }
    ADD_FAILURE() << call << " is missing from the prepared tasks";
  }
};

constexpr size_t kGroupedCount = 4096;
}  // namespace

TEST_F(EnqueueMicrotest, PrepareTasks_LoneBiasAllReduce_KeepsItsBias) {
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, &scene.biasA));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the bias AllReduce", &scene.recvFirst, &scene.biasA);
}

TEST_F(EnqueueMicrotest, PrepareTasks_TwoPlainAllReduces_AreTunedTogetherWithoutBias) {
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, nullptr));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, nullptr));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the first plain AllReduce", &scene.recvFirst, nullptr);
  scene.expectAcc("the second plain AllReduce", &scene.recvSecond, nullptr);
  EXPECT_EQ(std::vector<size_t>{2 * kGroupedCount * sizeof(float)}, scene.tunedBytes)
    << "plain AllReduces of one size must still be aggregated into one tuning decision";
}

TEST_F(EnqueueMicrotest, PrepareTasks_TwoAllReducesSharingOneBias_BothKeepIt) {
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, &scene.biasA));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, &scene.biasA));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the first bias AllReduce", &scene.recvFirst, &scene.biasA);
  scene.expectAcc("the second bias AllReduce", &scene.recvSecond, &scene.biasA);
}

TEST_F(EnqueueMicrotest, PrepareTasks_PlainAndBiasFourTimesApart_EachKeepsItsOwn) {
  // 4x is the first size that ends a batch, so these two are never aggregated.
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, nullptr));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, 4 * kGroupedCount, &scene.biasA));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the plain AllReduce", &scene.recvFirst, nullptr);
  scene.expectAcc("the 4x larger bias AllReduce", &scene.recvSecond, &scene.biasA);
}

TEST_F(EnqueueMicrotest, PrepareTasks_PlainAndIsolatedBias_EachKeepsItsOwn) {
  // A per-call CTAPolicy other than the comm's sets aggIsolate, which ends a batch.
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, nullptr));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, &scene.biasA, NCCL_CTA_POLICY_EFFICIENCY));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the plain AllReduce", &scene.recvFirst, nullptr);
  scene.expectAcc("the isolated bias AllReduce", &scene.recvSecond, &scene.biasA);
}

TEST_F(EnqueueMicrotest, PrepareTasks_PlainThenBias_EachKeepsItsOwn) {
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, nullptr));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, &scene.biasA));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the plain AllReduce", &scene.recvFirst, nullptr);
  scene.expectAcc("the bias AllReduce", &scene.recvSecond, &scene.biasA);
}

TEST_F(EnqueueMicrotest, PrepareTasks_BiasThenPlain_EachKeepsItsOwn) {
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, &scene.biasA));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, nullptr));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the bias AllReduce", &scene.recvFirst, &scene.biasA);
  scene.expectAcc("the plain AllReduce", &scene.recvSecond, nullptr);
}

TEST_F(EnqueueMicrotest, PrepareTasks_LargerBiasThenPlain_EachKeepsItsOwn) {
  // Tasks are taken smallest first, so the plain call leads although it was enqueued second.
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, 2 * kGroupedCount, &scene.biasA));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, nullptr));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the larger bias AllReduce", &scene.recvFirst, &scene.biasA);
  scene.expectAcc("the plain AllReduce", &scene.recvSecond, nullptr);
}

TEST_F(EnqueueMicrotest, PrepareTasks_TwoDifferentBiases_EachKeepsItsOwn) {
  // Both run the bias kernel, so only the pointer can tell them apart.
  GroupedAllReduceScene scene;
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvFirst, kGroupedCount, &scene.biasA));
  ASSERT_NO_FATAL_FAILURE(scene.append(&scene.recvSecond, kGroupedCount, &scene.biasB));

  ASSERT_NO_FATAL_FAILURE(scene.prepare());

  scene.expectAcc("the AllReduce with bias A", &scene.recvFirst, &scene.biasA);
  scene.expectAcc("the AllReduce with bias B", &scene.recvSecond, &scene.biasB);
}

TEST_F(EnqueueMicrotest, PrepareTasks_BiasBatching_DoesNotDependOnPointerIdentity) {
  // Bias pointers are local to each rank: if one rank reuses a buffer and another uses two,
  // comparing acc pointers directly would form different batches per rank and can deadlock
  // by selecting different algorithms or protocols.
  GroupedAllReduceScene shared;
  ASSERT_NO_FATAL_FAILURE(shared.append(&shared.recvFirst, kGroupedCount, &shared.biasA));
  ASSERT_NO_FATAL_FAILURE(shared.append(&shared.recvSecond, kGroupedCount, &shared.biasA));
  ASSERT_NO_FATAL_FAILURE(shared.prepare());

  GroupedAllReduceScene distinct;
  ASSERT_NO_FATAL_FAILURE(distinct.append(&distinct.recvFirst, kGroupedCount, &distinct.biasA));
  ASSERT_NO_FATAL_FAILURE(distinct.append(&distinct.recvSecond, kGroupedCount, &distinct.biasB));
  ASSERT_NO_FATAL_FAILURE(distinct.prepare());

  EXPECT_EQ(shared.tunedBytes, distinct.tunedBytes)
    << "ranks with shared vs distinct bias pointers must form identical tuning batches";
}
