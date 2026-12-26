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
// ncclPrepareTasks looks up the chosen kernel's device-function id. A build can
// leave the kernel out (ONLY_FUNCS); the group must then fail with
// ncclInvalidUsage.
// ===========================================================================

namespace {
// One collective task, costed so that Ring LL wins.
void EnqueueRingLLTask(DirectAllGatherScene* scene, ncclTaskColl* task) {
  ncclComm* comm = scene->cc.get();
  task->count = 1;
  task->trafficBytes = task->count * ncclFuncTrafficPerByte(task->func, comm->nRanks);
  ncclTaskCollSorterInsert(&comm->planner.collSorter, task, task->trafficBytes);
  comm->planner.nTasksColl = 1;
  comm->nChannels = 1;  // divisor of the per-channel task estimate
  ScriptCellTime(NCCL_ALGO_RING, NCCL_PROTO_LL, kChosenModelUs, NCCL_ALGO_PROTO_IGNORE);
}

// The generated table's key for a Ring LL kernel (device.h ncclDevFuncId), pipeline and reg 0.
uint64_t RingLLDevFuncKey(int coll, int devRedOp, int type, int acc) {
  return (uint64_t(coll & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
         (uint64_t(NCCL_ALGO_RING & RCCL_FUNC_ID_MASK) << RCCL_ALGO_SHIFT) |
         (uint64_t(NCCL_PROTO_LL & RCCL_FUNC_ID_MASK) << RCCL_PROTO_SHIFT) |
         (uint64_t(devRedOp & RCCL_FUNC_ID_MASK) << RCCL_REDOP_SHIFT) |
         (uint64_t(type & RCCL_FUNC_ID_MASK) << RCCL_DTYPE_SHIFT) |
         (uint64_t(acc & RCCL_FUNC_ID_MASK) << RCCL_ACC_SHIFT);
}

// An id that needs more than 16 of devFuncId's 29 bits, so a narrowing store would show.
constexpr int kLookedUpDevFuncId = 0x123456;
}  // namespace

TEST_F(EnqueueMicrotest, PrepareTasks_KernelMissingFromBuild_IsInvalidUsage) {
  DirectAllGatherScene scene;
  // ncclAvg on float: ReduceScatter Ring LL PreMulSum f32.
  ncclTaskColl task = CostTask(ncclFuncReduceScatter, ncclFloat32, ncclDevPreMulSum);
  EnqueueRingLLTask(&scene, &task);
  ASSERT_TRUE(ncclDevFuncNameToId.empty()) << "the generated table must not hold this kernel";
  // Should the lookup let the task through, the arch check records its id and refuses, so this fails on the
  // assertion below instead of aborting in the buffer registration this harness does not fake.
  g_rcclIsArchSupportedForFunc = false;

  EXPECT_EQ(ncclInvalidUsage, scene.run(nullptr));
  EXPECT_EQ(UINT32_MAX, g_rcclIsArchSupportedForFuncDevFuncId) << "the group must stop at the failed lookup";
}

// The id found in the table is the one the task carries on. The arch check is the first reader; making it
// refuse stops ncclPrepareTasks before the buffer registration this harness does not fake.
TEST_F(EnqueueMicrotest, PrepareTasks_StoresTheLookedUpDevFuncId) {
  DirectAllGatherScene scene;
  ncclTaskColl task = CostTask(ncclFuncReduceScatter, ncclFloat32, ncclDevPreMulSum);
  EnqueueRingLLTask(&scene, &task);
  ncclDevFuncNameToId[RingLLDevFuncKey(ncclFuncReduceScatter, ncclDevPreMulSum, ncclFloat32, /*acc=*/0)] =
    kLookedUpDevFuncId;
  g_rcclIsArchSupportedForFunc = false;

  EXPECT_EQ(ncclInvalidUsage, scene.run(nullptr));
  EXPECT_EQ(uint32_t(kLookedUpDevFuncId), g_rcclIsArchSupportedForFuncDevFuncId);
}

// An AllReduce with an accumulator uses the acc=1 kernel; the table holds only that one.
TEST_F(EnqueueMicrotest, PrepareTasks_AllReduceWithAccLooksUpTheAccKernel) {
  DirectAllGatherScene scene;
  ncclTaskColl task = CostTask(ncclFuncAllReduce, ncclFloat32, ncclDevSum);
  float accumulator = 0.0f;
  task.acc = &accumulator;
  EnqueueRingLLTask(&scene, &task);
  ncclDevFuncNameToId[RingLLDevFuncKey(ncclFuncAllReduce, ncclDevSum, ncclFloat32, /*acc=*/1)] = kLookedUpDevFuncId;
  g_rcclIsArchSupportedForFunc = false;

  EXPECT_EQ(ncclInvalidUsage, scene.run(nullptr));
  EXPECT_EQ(uint32_t(kLookedUpDevFuncId), g_rcclIsArchSupportedForFuncDevFuncId)
    << "the acc=1 kernel was not the one looked up";
}
