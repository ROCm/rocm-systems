/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests; the UUT is #include'd. Hipify prepends one line, so hipified N is source N-1.

#include <gtest/gtest.h>

#include <climits>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "TaskPrepScene.h"
#include "fakes/bootstrap_stubs.h"

#include TASK_POSTTUNING_CC_PATH

namespace {

constexpr int kTrafficRanks = 4;
constexpr int kWideTrafficRanks = 7;
constexpr int kAllReduceTrafficPerByte = 2;
constexpr int kSingleTrafficPerByte = 1;
constexpr int kSingleStep = 1;
constexpr unsigned char kPoison = 0xA5;
constexpr int kQueuedArgs = 3;
constexpr int kFailingArgsIndex = 2;
constexpr uintptr_t kArgsSendBase = 0x71000;
constexpr uintptr_t kArgsRecvBase = 0x82000;
constexpr float kRunningTotalUs = 40.5f;
constexpr float kFirstTunedTimeUs = 3.25f;
constexpr float kSecondTunedTimeUs = 8.75f;
constexpr float kInvalidEntryTimeUs = 500.0f;
constexpr float kAllGatherVTimeUs = 250.0f;
constexpr float kNoTimeUs = 0.0f;
constexpr float kIgnoredEstimateUs = NCCL_TUNING_IGNORE;
constexpr int kInvalidTuning = 0;
constexpr int kNeverTunedEntries = 3;
constexpr int kCommMinCTAs = 2;
constexpr int kCommMaxCTAs = 16;
constexpr int kCommNvlsCTAs = 6;
constexpr int kCommCgaClusterSize = 3;
constexpr int kSourceEnv = 7;
constexpr int kSourcePerCall = 5;
constexpr int kSourceComm = 2;
constexpr int kResetMinCTAs = 1;
constexpr int kMaxCtasEnv = 9;
constexpr int kMaxCtasPerCallBelowComm = 5;
constexpr int kMaxCtasPerCallAboveComm = 20;
constexpr int kMaxCtasEnvAboveComm = 24;
constexpr int kRejectedMaxCtas = 0;
constexpr int kRawRoot = 3;
constexpr uint64_t kRawScalarArg = 0x5A5A5A5A5A5A5A5Aull;
constexpr int kProfilerEventMask = 0x2A;
constexpr uint32_t kStampedDevFuncId = 37;
constexpr uint32_t kUnwrittenDevFuncId = 0;
constexpr int kTunedMaxChannels = 9;
constexpr int kTunedWarps = 6;
// Mirrors the ALGBIT(5) on algorithm_registry.cc's RING_SIMPLE row of algRegistry.
constexpr rcclTuningMask kRingSimpleAlgBit = rcclTuningMask::bit(5);
constexpr rcclTuningMask kAutomaticAlgMask{};
constexpr int kLlTrafficMultiplier = 4;
constexpr int kSingleNode = 1;
constexpr int kMultiNode = 2;
constexpr int kUnsetChannels = 0;
constexpr char kUnknownAlgSelection[] = "NOT_AN_ALGORITHM";
constexpr char kRingSimpleAlgSelection[] = "RING_SIMPLE";
constexpr char kAllReduceOnlyAlgSelection[] = "TREE_SIMPLE";

struct ncclTaskColl TaskPostTuning_PoisonedColl(ncclFunc_t func) {
  struct ncclTaskColl task;
  std::memset(&task, kPoison, sizeof(task));
  task.func = func;
  return task;
}

void TaskPostTuning_ConstructQueues(struct ncclClassifiedTaskQueues* ctq) {
  for (TaskTuningInfoQueue* queue : {&ctq->symTaskQueue, &ctq->legacyTaskQueue, &ctq->allgathervTaskQueue,
                                     &ctq->p2pTaskQueue, &ctq->rmaTaskQueue, &ctq->ceTaskQueue}) {
    ncclIntruQueueConstruct(queue);
  }
}

struct ncclTaskTuningInfo* TaskPostTuning_Tuned(TaskPrepScene* scene, float timeUs) {
  struct ncclTaskTuningInfo* tInfo = scene->NewTuningInfo(scene->NewColl(ncclFuncAllReduce));
  tInfo->tuningOut.valid = kTunedValid;
  tInfo->tuningOut.timeUs = timeUs;
  return tInfo;
}

struct ncclTaskTuningInfo* TaskPostTuning_Untuned(TaskPrepScene* scene) {
  return scene->NewTuningInfo(scene->NewColl(ncclFuncAllReduce));
}

struct ncclArgsInfo* TaskPostTuning_NewArgsInfo(struct ncclComm* comm, const void* sendbuff, void* recvbuff) {
  struct ncclArgsInfo* argsInfo = static_cast<struct ncclArgsInfo*>(::calloc(1, sizeof(struct ncclArgsInfo)));
  argsInfo->info.coll = ncclFuncAllReduce;
  argsInfo->info.opName = "TaskPostTuningMicrotest";
  argsInfo->info.comm = comm;
  argsInfo->info.sendbuff = sendbuff;
  argsInfo->info.recvbuff = recvbuff;
  argsInfo->info.count = kCount;
  argsInfo->info.datatype = ncclFloat32;
  return argsInfo;
}

// Owns whatever production did not drain, because postTuneTasksDebug frees only the entries it dequeues.
class TaskPostTuning_ArgsInfoQueue {
 public:
  explicit TaskPostTuning_ArgsInfoQueue(TaskPrepScene* scene) : comm_(scene->comm()) {
    ncclIntruQueueConstruct(&comm_->argsInfoQueue);
  }

  ~TaskPostTuning_ArgsInfoQueue() {
    while (!ncclIntruQueueEmpty(&comm_->argsInfoQueue)) {
      ::free(ncclIntruQueueDequeue(&comm_->argsInfoQueue));
    }
  }

  TaskPostTuning_ArgsInfoQueue(const TaskPostTuning_ArgsInfoQueue&) = delete;
  TaskPostTuning_ArgsInfoQueue& operator=(const TaskPostTuning_ArgsInfoQueue&) = delete;

  void Enqueue(int index) {
    struct ncclArgsInfo* argsInfo = TaskPostTuning_NewArgsInfo(comm_, TaskPrep_Addr(kArgsSendBase + index),
                                                               TaskPrep_Addr(kArgsRecvBase + index));
    ncclIntruQueueEnqueue(&comm_->argsInfoQueue, argsInfo);
    buffers_.push_back(argsInfo->info.sendbuff);
    buffers_.push_back(argsInfo->info.recvbuff);
  }

  const std::vector<const void*>& buffers() const { return buffers_; }

 private:
  struct ncclComm* comm_;
  std::vector<const void*> buffers_;
};

using TaskPostTuning_FreeRawFn = ncclResult_t (*)(struct ncclComm*, struct ncclTaskTuningInfo*);

void TaskPostTuning_ExpectRawReturnedToPool(TaskPostTuning_FreeRawFn freeRaw) {
  TaskPrepScene scene;
  struct ncclRawTask* raw = scene.NewColl(ncclFuncAllReduce);
  struct ncclTaskTuningInfo* tInfo = scene.NewTuningInfo(raw);

  ASSERT_EQ(ncclSuccess, freeRaw(scene.comm(), tInfo));

  EXPECT_EQ(nullptr, tInfo->raw);
  EXPECT_EQ(raw, scene.NewRaw(ncclTaskKindColl));
}

void TaskPostTuning_ExpectClearedRawIsNoOp(TaskPostTuning_FreeRawFn freeRaw) {
  TaskPrepScene scene;
  struct ncclRawTask* untouched = scene.NewColl(ncclFuncAllReduce);
  struct ncclTaskTuningInfo* tInfo = scene.NewTuningInfo(untouched);
  tInfo->raw = nullptr;

  ASSERT_EQ(ncclSuccess, freeRaw(scene.comm(), tInfo));

  EXPECT_EQ(nullptr, tInfo->raw);
  EXPECT_NE(untouched, scene.NewRaw(ncclTaskKindColl));
}

using TaskPostTuning_TrafficFn = int (*)(ncclFunc_t, int);

// NCCL 2.32.6 event handles are per-plugin ncclProfilerEventRef slots; a cleared handle has every slot null.
bool TaskPostTuning_IsNullEventRef(const ncclProfilerEventRef& ref) {
  for (void* h : ref.h)
    if (h != nullptr) return false;
  return true;
}

void TaskPostTuning_ExpectAllReduceTraffic(TaskPostTuning_TrafficFn traffic) {
  EXPECT_EQ(kAllReduceTrafficPerByte, traffic(ncclFuncAllReduce, kTrafficRanks));
  EXPECT_EQ(kAllReduceTrafficPerByte, traffic(ncclFuncAllReduce, kWideTrafficRanks));
}

void TaskPostTuning_ExpectPerRankTraffic(TaskPostTuning_TrafficFn traffic) {
  for (ncclFunc_t func : {ncclFuncAllGather, ncclFuncReduceScatter}) {
    EXPECT_EQ(kTrafficRanks, traffic(func, kTrafficRanks)) << "func " << func;
    EXPECT_EQ(kWideTrafficRanks, traffic(func, kWideTrafficRanks)) << "func " << func;
  }
}

// AlltoAll and AlltoAllvGda are excluded and pinned on their own: they count every byte once per rank.
void TaskPostTuning_ExpectSingleTraffic(TaskPostTuning_TrafficFn traffic) {
  for (int func = 0; func < ncclNumFuncs; func++) {
    if (func == ncclFuncAllReduce || func == ncclFuncAllGather || func == ncclFuncReduceScatter ||
        func == ncclFuncAlltoAll || func == ncclFuncAlltoAllvGda) {
      continue;
    }
    EXPECT_EQ(kSingleTrafficPerByte, traffic(static_cast<ncclFunc_t>(func), kTrafficRanks)) << "func " << func;
  }
}

void TaskPostTuning_ExpectAlltoAllTraffic(TaskPostTuning_TrafficFn traffic) {
  for (ncclFunc_t func : {ncclFuncAlltoAll, ncclFuncAlltoAllvGda}) {
    EXPECT_EQ(kTrafficRanks, traffic(func, kTrafficRanks)) << "func " << func;
    EXPECT_EQ(kWideTrafficRanks, traffic(func, kWideTrafficRanks)) << "func " << func;
  }
}

std::function<int64_t(const char*, int64_t)> TaskPostTuning_ParamOverride(const char* wanted, int64_t value) {
  return [wanted, value](const char* env, int64_t deft) -> int64_t {
    return std::strcmp(env, wanted) == 0 ? value : deft;
  };
}

// Mirrors ncclDevFuncId's general-collective key (device.h); neither AllReduce nor AllGather take the
// special-cased Broadcast/SendRecv branches.
uint64_t TaskPostTuning_DevFuncKey(int coll, int devRedOp, int type, int algo, int proto) {
  return (static_cast<uint64_t>(coll & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
         (static_cast<uint64_t>(algo & RCCL_FUNC_ID_MASK) << RCCL_ALGO_SHIFT) |
         (static_cast<uint64_t>(proto & RCCL_FUNC_ID_MASK) << RCCL_PROTO_SHIFT) |
         (static_cast<uint64_t>(devRedOp & RCCL_FUNC_ID_MASK) << RCCL_REDOP_SHIFT) |
         (static_cast<uint64_t>(type & RCCL_FUNC_ID_MASK) << RCCL_DTYPE_SHIFT);
}

// LL128 AllReduce/AllGather/Broadcast resolve the non-registered variant (reg 2) until registration is known.
void TaskPostTuning_StampDevFuncId(int algo, int proto, int devRedOp = ncclDevSum,
                                  ncclFunc_t func = ncclFuncAllReduce, ncclDataType_t datatype = ncclFloat32) {
  const int regMode = ncclDevFuncIsLL128RegVariant(func, proto) ? 2 : 0;
  ncclDevFuncNameToId[TaskPostTuning_DevFuncKey(func, devRedOp, datatype, algo, proto) |
                      (static_cast<uint64_t>(regMode & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT)] = kStampedDevFuncId;
}

void TaskPostTuning_SetTunerOutput(struct ncclTuningResult_t* out, int algo, int proto) {
  out->valid = kTunedValid;
  out->timeUs = kTunedTimeUs;
  out->algo = algo;
  out->proto = proto;
  out->maxChannels = kTunedMaxChannels;
  out->nWarps = kTunedWarps;
}

// One raw coll task, a poisoned destination, and a comm whose CTA config carries valid values throughout.
class TaskPostTuning_CollFill {
 public:
  explicit TaskPostTuning_CollFill(ncclFunc_t func = ncclFuncAllReduce, ncclDataType_t datatype = ncclFloat32)
    : tInfo_(scene_.NewTuningInfo(scene_.NewColl(func, datatype))) {
    const ncclCollConfig_t unsetConfig = NCCL_COLLCONFIG_INITIALIZER;
    std::memset(&task_, kPoison, sizeof(task_));
    tInfo_->raw->coll.collConfig = unsetConfig;
    scene_.comm()->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
    scene_.comm()->config.minCTAs = kCommMinCTAs;
    scene_.comm()->config.maxCTAs = kCommMaxCTAs;
    scene_.comm()->config.nvlsCTAs = kCommNvlsCTAs;
    scene_.comm()->config.cgaClusterSize = kCommCgaClusterSize;
  }

  struct ncclComm* comm() { return scene_.comm(); }
  struct ncclRawTaskColl* raw() { return &tInfo_->raw->coll; }
  ncclCollConfig_t* config() { return &tInfo_->raw->coll.collConfig; }
  struct ncclTuningResult_t* tuningOut() { return &tInfo_->tuningOut; }
  struct ncclTaskColl* task() { return &task_; }

  ncclResult_t Run() { return fillCollTaskFromRaw(comm(), tInfo_, &task_); }
  ncclResult_t RunApplyTuning() { return applyTuningToCollTask(comm(), tInfo_, &task_); }

 private:
  TaskPrepScene scene_;
  struct ncclTaskTuningInfo* tInfo_;
  struct ncclTaskColl task_;
};

struct TaskPostTuning_ConfigOption {
  const char* env;
  int ncclCollConfig_t::*perCall;
  int ncclConfig_t::*comm;
  int ncclTaskColl::*task;
  int lowerBound;
  int upperBound;
};

const TaskPostTuning_ConfigOption kTaskPostTuning_ConfigOptions[] = {
  {"MIN_CTAS", &ncclCollConfig_t::minCTAs, &ncclConfig_t::minCTAs, &ncclTaskColl::minCTAs, 1, MAXCHANNELS},
  {"NVLS_NCHANNELS", &ncclCollConfig_t::nvlsCTAs, &ncclConfig_t::nvlsCTAs, &ncclTaskColl::nvlsCTAs, 1, MAXCHANNELS},
  {"CGA_CLUSTER_SIZE", &ncclCollConfig_t::cgaClusterSize, &ncclConfig_t::cgaClusterSize,
   &ncclTaskColl::cgaClusterSize, 0, NCCL_MAX_CGA_CLUSTER_SIZE},
};

// The comm's CTA cap is maxed so that no probe value can trip the separate min > max reset.
int TaskPostTuning_ResolvedConfigOption(const TaskPostTuning_ConfigOption& option, int64_t envValue,
                                        int perCallValue, int commValue) {
  TaskPostTuning_CollFill fill;
  ScopedHook param(g_loadParam, TaskPostTuning_ParamOverride(option.env, envValue));
  fill.comm()->config.maxCTAs = MAXCHANNELS;
  (fill.comm()->config).*option.comm = commValue;
  fill.config()->*option.perCall = perCallValue;
  EXPECT_EQ(ncclSuccess, fill.Run()) << option.env;
  return fill.task()->*option.task;
}

// maxCTAs clamps its per-call value by the comm cap before the bounds check, so it needs its own resolver.
int TaskPostTuning_ResolvedMaxCtas(int64_t envValue, int perCallValue) {
  TaskPostTuning_CollFill fill;
  ScopedHook param(g_loadParam, TaskPostTuning_ParamOverride("MAX_CTAS", envValue));
  fill.config()->maxCTAs = perCallValue;
  EXPECT_EQ(ncclSuccess, fill.Run());
  return fill.task()->maxCTAs;
}

class TaskPostTuningMicrotest : public TaskPrepFakesFixture {};

// NCCL 2.32.6 collapsed task_posttuning.cc's two private copies (ncclFuncTrafficPerByte and
// postTuningFuncTrafficPerByte) into src/channel.cc's shared ncclFuncTrafficPerByte. fakes/channel_fakes.cc
// compiles the real channel.cc body of it (initChannel & co. stay faked); these pin it to the shared arms.
TEST_F(TaskPostTuningMicrotest, FuncTrafficPerByte_AllReduce_CountsEveryByteTwiceWhateverTheRankCount) {
  TaskPostTuning_ExpectAllReduceTraffic(ncclFuncTrafficPerByte);
}

TEST_F(TaskPostTuningMicrotest, FuncTrafficPerByte_AllGatherAndReduceScatter_CountEveryByteOncePerRank) {
  TaskPostTuning_ExpectPerRankTraffic(ncclFuncTrafficPerByte);
}

TEST_F(TaskPostTuningMicrotest, FuncTrafficPerByte_EveryOtherFunc_CountsEveryByteOnce) {
  TaskPostTuning_ExpectSingleTraffic(ncclFuncTrafficPerByte);
}

TEST_F(TaskPostTuningMicrotest, FuncTrafficPerByte_AlltoAllAndAlltoAllvGda_CountEveryByteOncePerRank) {
  TaskPostTuning_ExpectAlltoAllTraffic(ncclFuncTrafficPerByte);
}

// ALLREDUCE_, ALLGATHER_ and REDUCESCATTER_CHUNKSTEPS are all equal, so these arms are not separable by value.
TEST_F(TaskPostTuningMicrotest, SetChunkSteps_PipelinedColls_TakeTheirOwnChunkAndSliceConstants) {
  struct ncclTaskColl allReduce = TaskPostTuning_PoisonedColl(ncclFuncAllReduce);
  struct ncclTaskColl allGather = TaskPostTuning_PoisonedColl(ncclFuncAllGather);
  struct ncclTaskColl reduceScatter = TaskPostTuning_PoisonedColl(ncclFuncReduceScatter);
  TaskPrepScene scene;

  postTuningSetChunkSteps(scene.comm(), &allReduce);
  postTuningSetChunkSteps(scene.comm(), &allGather);
  postTuningSetChunkSteps(scene.comm(), &reduceScatter);

  EXPECT_EQ(ALLREDUCE_CHUNKSTEPS, allReduce.chunkSteps);
  EXPECT_EQ(ALLREDUCE_SLICESTEPS, allReduce.sliceSteps);
  EXPECT_EQ(ALLGATHER_CHUNKSTEPS, allGather.chunkSteps);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, allGather.sliceSteps);
  EXPECT_EQ(REDUCESCATTER_CHUNKSTEPS, reduceScatter.chunkSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, reduceScatter.sliceSteps);
  EXPECT_EQ(ncclFuncAllReduce, allReduce.func);
}

TEST_F(TaskPostTuningMicrotest, SetChunkSteps_BroadcastAndUnpipelinedFuncs_TakeASingleChunkAndSlice) {
  struct ncclTaskColl broadcast = TaskPostTuning_PoisonedColl(ncclFuncBroadcast);
  TaskPrepScene scene;

  postTuningSetChunkSteps(scene.comm(), &broadcast);

  EXPECT_EQ(BROADCAST_CHUNKSTEPS, broadcast.chunkSteps);
  EXPECT_EQ(BROADCAST_SLICESTEPS, broadcast.sliceSteps);
  for (ncclFunc_t func : {ncclFuncReduce, ncclFuncSend, ncclFuncAlltoAll, ncclFuncAllGatherV, ncclFuncPutSignal}) {
    struct ncclTaskColl task = TaskPostTuning_PoisonedColl(func);
    postTuningSetChunkSteps(scene.comm(), &task);
    EXPECT_EQ(kSingleStep, task.chunkSteps) << "func " << func;
    EXPECT_EQ(kSingleStep, task.sliceSteps) << "func " << func;
  }
}

TEST_F(TaskPostTuningMicrotest, SymFreeTuningInfoRaw_RawStillHeld_ReturnsItToThePoolAndClearsThePointer) {
  TaskPostTuning_ExpectRawReturnedToPool(postTuneSymFreeTuningInfoRaw);
}

TEST_F(TaskPostTuningMicrotest, SymFreeTuningInfoRaw_RawAlreadyCleared_ReturnsNothingToThePool) {
  TaskPostTuning_ExpectClearedRawIsNoOp(postTuneSymFreeTuningInfoRaw);
}

TEST_F(TaskPostTuningMicrotest, RmaFreeTuningInfoRaw_RawStillHeld_ReturnsItToThePoolAndClearsThePointer) {
  TaskPostTuning_ExpectRawReturnedToPool(postTuneRmaFreeTuningInfoRaw);
}

TEST_F(TaskPostTuningMicrotest, RmaFreeTuningInfoRaw_RawAlreadyCleared_ReturnsNothingToThePool) {
  TaskPostTuning_ExpectClearedRawIsNoOp(postTuneRmaFreeTuningInfoRaw);
}

TEST_F(TaskPostTuningMicrotest, CeFreeTuningInfoRaw_RawStillHeld_ReturnsItToThePoolAndClearsThePointer) {
  TaskPostTuning_ExpectRawReturnedToPool(postTuneCeFreeTuningInfoRaw);
}

TEST_F(TaskPostTuningMicrotest, CeFreeTuningInfoRaw_RawAlreadyCleared_ReturnsNothingToThePool) {
  TaskPostTuning_ExpectClearedRawIsNoOp(postTuneCeFreeTuningInfoRaw);
}

TEST_F(TaskPostTuningMicrotest, SymTasksLazyInit_EmptyQueue_LeavesSymmetricKernelsUninitialized) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ScopedHook initOnce(g_symkInitOnce, [](struct ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, postTuneSymTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(0, initOnce.calls);
}

TEST_F(TaskPostTuningMicrotest, SymTasksLazyInit_QueuedTasks_InitializesSymmetricKernelsForThatComm) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));
  struct ncclComm* seen = nullptr;
  ScopedHook initOnce(g_symkInitOnce, [&seen](struct ncclComm* comm) {
    seen = comm;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, postTuneSymTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(1, initOnce.calls);
  EXPECT_EQ(scene.comm(), seen);
}

TEST_F(TaskPostTuningMicrotest, SymTasksLazyInit_InitFails_PropagatesTheFailure) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));
  ScopedHook initOnce(g_symkInitOnce, [](struct ncclComm*) { return ncclSystemError; });

  EXPECT_EQ(ncclSystemError, postTuneSymTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(1, initOnce.calls);
}

// Copy-engine tasks are dead even with the rearch gate on: the tuning mask omits NCCL_TUNING_MASK_CE.
TEST_F(TaskPostTuningMicrotest, CeTasksLazyInit_EmptyQueue_LeavesTheCopyEngineUninitialized) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ScopedHook ceInit(g_ncclCeInit, [](struct ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, postTuneCeTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(0, ceInit.calls);
}

TEST_F(TaskPostTuningMicrotest, CeTasksLazyInit_QueuedTasksAndUninitializedEngine_InitializesItForThatComm) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));
  scene.comm()->ceColl.initialized = false;
  struct ncclComm* seen = nullptr;
  ScopedHook ceInit(g_ncclCeInit, [&seen](struct ncclComm* comm) {
    seen = comm;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, postTuneCeTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(1, ceInit.calls);
  EXPECT_EQ(scene.comm(), seen);
}

TEST_F(TaskPostTuningMicrotest, CeTasksLazyInit_QueuedTasksAndInitializedEngine_DoesNotInitializeAgain) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));
  scene.comm()->ceColl.initialized = true;
  ScopedHook ceInit(g_ncclCeInit, [](struct ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, postTuneCeTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(0, ceInit.calls);
}

TEST_F(TaskPostTuningMicrotest, CeTasksLazyInit_InitFails_PropagatesTheFailure) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));
  scene.comm()->ceColl.initialized = false;
  ScopedHook ceInit(g_ncclCeInit, [](struct ncclComm*) { return ncclSystemError; });

  EXPECT_EQ(ncclSystemError, postTuneCeTasksLazyInit(scene.comm(), &queue));

  EXPECT_EQ(1, ceInit.calls);
}

TEST_F(TaskPostTuningMicrotest, TasksDebug_QueuedArgs_CheckEachInQueueOrderAndDrainTheQueue) {
  TaskPrepScene scene;
  TaskPostTuning_ArgsInfoQueue queued(&scene);
  std::vector<const void*> checked;
  ScopedHook findWindow(g_devrFindWindow,
                        [&checked](struct ncclComm*, void const* ptr, struct ncclDevrWindow** out) {
                          checked.push_back(ptr);
                          *out = nullptr;
                          return ncclSuccess;
                        });
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void*, int) { return ncclSuccess; });
  for (int index = 0; index < kQueuedArgs; index++) {
    queued.Enqueue(index);
  }

  EXPECT_EQ(ncclSuccess, postTuneTasksDebug(scene.comm()));

  EXPECT_EQ(queued.buffers(), checked);
  EXPECT_EQ(kQueuedArgs, allGather.calls);
  EXPECT_TRUE(ncclIntruQueueEmpty(&scene.comm()->argsInfoQueue));
}

TEST_F(TaskPostTuningMicrotest, TasksDebug_CheckFailsMidQueue_PropagatesAndLeavesTheRestQueued) {
  TaskPrepScene scene;
  TaskPostTuning_ArgsInfoQueue queued(&scene);
  int checks = 0;
  ScopedHook findWindow(g_devrFindWindow, [](struct ncclComm*, void const*, struct ncclDevrWindow** out) {
    *out = nullptr;
    return ncclSuccess;
  });
  ScopedHook allGather(g_bootstrapAllGather, [&checks](void*, void*, int) -> ncclResult_t {
    return ++checks == kFailingArgsIndex ? ncclInvalidUsage : ncclSuccess;
  });
  for (int index = 0; index < kQueuedArgs; index++) {
    queued.Enqueue(index);
  }
  struct ncclArgsInfo* survivor = ncclIntruQueueHead(&scene.comm()->argsInfoQueue)->next->next;

  EXPECT_EQ(ncclInvalidUsage, postTuneTasksDebug(scene.comm()));

  EXPECT_EQ(kFailingArgsIndex, checks);
  EXPECT_EQ(survivor, ncclIntruQueueHead(&scene.comm()->argsInfoQueue));
}

TEST_F(TaskPostTuningMicrotest, TasksDebug_EmptyQueue_ChecksNothing) {
  TaskPrepScene scene;
  TaskPostTuning_ArgsInfoQueue queued(&scene);
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void*, int) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, postTuneTasksDebug(scene.comm()));

  EXPECT_EQ(0, allGather.calls);
  EXPECT_TRUE(ncclIntruQueueEmpty(&scene.comm()->argsInfoQueue));
}

TEST_F(TaskPostTuningMicrotest, AccumulateTime_TunedEntries_AddEveryEstimateToTheRunningTotal) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Tuned(&scene, kFirstTunedTimeUs));
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Tuned(&scene, kSecondTunedTimeUs));

  float totalTimeUs = kRunningTotalUs;
  postTuningAccumulateTime(&queue, &totalTimeUs);

  EXPECT_FLOAT_EQ(kRunningTotalUs + kFirstTunedTimeUs + kSecondTunedTimeUs, totalTimeUs);
}

TEST_F(TaskPostTuningMicrotest, AccumulateTime_EmptyQueue_LeavesTheRunningTotalUnchanged) {
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);

  float totalTimeUs = kRunningTotalUs;
  postTuningAccumulateTime(&queue, &totalTimeUs);

  EXPECT_FLOAT_EQ(kRunningTotalUs, totalTimeUs);
}

TEST_F(TaskPostTuningMicrotest, AccumulateTime_EntriesMarkedInvalid_ContributeNothing) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  struct ncclTaskTuningInfo* invalid = TaskPostTuning_Tuned(&scene, kInvalidEntryTimeUs);
  invalid->tuningOut.valid = kInvalidTuning;
  ncclIntruQueueEnqueue(&queue, invalid);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Tuned(&scene, kFirstTunedTimeUs));

  float totalTimeUs = kRunningTotalUs;
  postTuningAccumulateTime(&queue, &totalTimeUs);

  EXPECT_FLOAT_EQ(kRunningTotalUs + kFirstTunedTimeUs, totalTimeUs);
}

// postTuningAccumulateTime's valid guard reads the untuned valid = -1 sentinel as true; fixing it turns this red.
TEST_F(TaskPostTuningMicrotest, AccumulateTime_NeverTunedEntries_CurrentlySubtractTheIgnoreSentinelPerEntry) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  for (int i = 0; i < kNeverTunedEntries; i++) {
    ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));
  }

  float totalTimeUs = kRunningTotalUs;
  postTuningAccumulateTime(&queue, &totalTimeUs);

  EXPECT_FLOAT_EQ(kRunningTotalUs + kNeverTunedEntries * kIgnoredEstimateUs, totalTimeUs);
}

TEST_F(TaskPostTuningMicrotest, AccumulateTime_MixedTunedAndNeverTunedEntries_CurrentlyOffsetTheTunedEstimate) {
  TaskPrepScene scene;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Tuned(&scene, kFirstTunedTimeUs));
  ncclIntruQueueEnqueue(&queue, TaskPostTuning_Untuned(&scene));

  float totalTimeUs = kRunningTotalUs;
  postTuningAccumulateTime(&queue, &totalTimeUs);

  EXPECT_FLOAT_EQ(kRunningTotalUs + kFirstTunedTimeUs + kIgnoredEstimateUs, totalTimeUs);
}

TEST_F(TaskPostTuningMicrotest, Simulation_TunedEntries_SumEveryAccumulatedQueueIntoTheEstimate) {
  TaskPrepScene scene;
  struct ncclClassifiedTaskQueues ctq;
  TaskPostTuning_ConstructQueues(&ctq);
  TaskTuningInfoQueue* accumulated[] = {&ctq.symTaskQueue, &ctq.legacyTaskQueue, &ctq.p2pTaskQueue,
                                        &ctq.rmaTaskQueue, &ctq.ceTaskQueue};
  float expected = 0.0f;
  float timeUs = kFirstTunedTimeUs;
  for (TaskTuningInfoQueue* queue : accumulated) {
    ncclIntruQueueEnqueue(queue, TaskPostTuning_Tuned(&scene, timeUs));
    expected += timeUs;
    timeUs *= 2.0f;
  }

  ncclSimInfo_t sim = PoisonedSimInfo();
  EXPECT_EQ(ncclSuccess, ncclTaskPostTuning(scene.comm(), &ctq, &sim));

  EXPECT_FLOAT_EQ(expected, sim.estimatedTime);
}

TEST_F(TaskPostTuningMicrotest, Simulation_AllQueuesEmpty_ReportsNoEstimatedTime) {
  TaskPrepScene scene;
  struct ncclClassifiedTaskQueues ctq;
  TaskPostTuning_ConstructQueues(&ctq);

  ncclSimInfo_t sim = PoisonedSimInfo();
  EXPECT_EQ(ncclSuccess, ncclTaskPostTuning(scene.comm(), &ctq, &sim));

  EXPECT_FLOAT_EQ(kNoTimeUs, sim.estimatedTime);
}

TEST_F(TaskPostTuningMicrotest, Simulation_TunedAllGatherVEntry_DoesNotReachTheEstimate) {
  TaskPrepScene scene;
  struct ncclClassifiedTaskQueues ctq;
  TaskPostTuning_ConstructQueues(&ctq);
  ncclIntruQueueEnqueue(&ctq.allgathervTaskQueue, TaskPostTuning_Tuned(&scene, kAllGatherVTimeUs));
  ncclIntruQueueEnqueue(&ctq.legacyTaskQueue, TaskPostTuning_Tuned(&scene, kFirstTunedTimeUs));

  ncclSimInfo_t sim = PoisonedSimInfo();
  EXPECT_EQ(ncclSuccess, ncclTaskPostTuning(scene.comm(), &ctq, &sim));

  EXPECT_FLOAT_EQ(kFirstTunedTimeUs, sim.estimatedTime);
}

// postTuningAccumulateTime's valid guard reads the untuned valid = -1 sentinel as true; fixing it turns this red.
TEST_F(TaskPostTuningMicrotest, Simulation_NeverTunedP2pAndRmaEntries_CurrentlyOffsetTheTunedTotal) {
  TaskPrepScene scene;
  struct ncclClassifiedTaskQueues ctq;
  TaskPostTuning_ConstructQueues(&ctq);
  ncclIntruQueueEnqueue(&ctq.p2pTaskQueue, TaskPostTuning_Untuned(&scene));
  ncclIntruQueueEnqueue(&ctq.p2pTaskQueue, TaskPostTuning_Untuned(&scene));
  ncclIntruQueueEnqueue(&ctq.rmaTaskQueue, TaskPostTuning_Untuned(&scene));
  ncclIntruQueueEnqueue(&ctq.legacyTaskQueue, TaskPostTuning_Tuned(&scene, kFirstTunedTimeUs));

  ncclSimInfo_t sim = PoisonedSimInfo();
  EXPECT_EQ(ncclSuccess, ncclTaskPostTuning(scene.comm(), &ctq, &sim));

  EXPECT_FLOAT_EQ(kFirstTunedTimeUs + kNeverTunedEntries * kIgnoredEstimateUs, sim.estimatedTime);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_AllReduce_CopiesTheRawFieldsAndDerivesTheDependentOnes) {
  TaskPostTuning_CollFill fill;
  ncclProfilerEventMask = kProfilerEventMask;
  fill.raw()->root = kRawRoot;
  fill.raw()->opHost = ncclProd;
  fill.raw()->opDev.op = ncclDevProd;
  fill.raw()->opDev.scalarArg = kRawScalarArg;

  ASSERT_EQ(ncclSuccess, fill.Run());

  const struct ncclTaskColl* task = fill.task();
  EXPECT_EQ(ncclFuncAllReduce, task->func);
  EXPECT_EQ(fill.raw()->sendbuff, task->sendbuff);
  EXPECT_EQ(fill.raw()->recvbuff, task->recvbuff);
  EXPECT_EQ(kCount, task->count);
  EXPECT_EQ(kRawRoot, task->root);
  EXPECT_EQ(ncclFloat32, task->datatype);
  EXPECT_EQ(ncclProd, task->opHost);
  EXPECT_EQ(ncclDevProd, task->opDev.op);
  EXPECT_EQ(kRawScalarArg, task->opDev.scalarArg);
  EXPECT_EQ(kCount * sizeof(float) * kAllReduceTrafficPerByte, task->trafficBytes);
  EXPECT_EQ(ALLREDUCE_CHUNKSTEPS, task->chunkSteps);
  EXPECT_EQ(ALLREDUCE_SLICESTEPS, task->sliceSteps);
  EXPECT_EQ(kProfilerEventMask, task->eActivationMask);
  EXPECT_TRUE(TaskPostTuning_IsNullEventRef(task->groupApiEventHandle));
  EXPECT_TRUE(TaskPostTuning_IsNullEventRef(task->collApiEventHandle));
  EXPECT_EQ(1, task->forceAlgSelection);
  EXPECT_EQ(kAutomaticAlgMask, task->algMask);
  EXPECT_FALSE(task->aggIsolate);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_PoisonedDestination_ClearsTheFieldsTheRawDoesNotSupply) {
  TaskPostTuning_CollFill fill;

  ASSERT_EQ(ncclSuccess, fill.Run());

  const struct ncclTaskColl* task = fill.task();
  EXPECT_EQ(nullptr, task->next);
  EXPECT_EQ(nullptr, task->acc);
  EXPECT_EQ(nullptr, task->sizes);
  EXPECT_EQ(0u, task->opCount);
  EXPECT_EQ(0, task->regBufType);
  EXPECT_EQ(0u, task->nChannels);
  EXPECT_EQ(nullptr, task->sendWin);
  EXPECT_EQ(nullptr, task->recvWin);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_AllGather_RescalesTheCountToBytesAndSwitchesToInt8) {
  TaskPostTuning_CollFill fill(ncclFuncAllGather);

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kCount * sizeof(float), fill.task()->count);
  EXPECT_EQ(ncclInt8, fill.task()->datatype);
  EXPECT_EQ(kCount * sizeof(float) * kRanks, fill.task()->trafficBytes);
  EXPECT_EQ(kCount, fill.raw()->count);
  EXPECT_EQ(ncclFloat32, fill.raw()->datatype);
}

// Built at a wider datatype, so an element size hardcoded to four bytes halves the rescaled count.
TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_Broadcast_RescalesTheCountToBytesAndCountsEachByteOnce) {
  TaskPostTuning_CollFill fill(ncclFuncBroadcast, ncclFloat64);

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kCount * sizeof(double), fill.task()->count);
  EXPECT_EQ(ncclInt8, fill.task()->datatype);
  EXPECT_EQ(kCount * sizeof(double) * kSingleTrafficPerByte, fill.task()->trafficBytes);
  EXPECT_EQ(BROADCAST_CHUNKSTEPS, fill.task()->chunkSteps);
  EXPECT_EQ(ncclFloat64, fill.raw()->datatype);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_RawCarriesAccAndOpCount_CopiesBoth) {
  constexpr uint64_t kRawOpCount = 41;
  TaskPostTuning_CollFill fill;
  int acc = 0;
  fill.raw()->acc = &acc;
  fill.raw()->opCount = kRawOpCount;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(&acc, fill.task()->acc);
  EXPECT_EQ(kRawOpCount, fill.task()->opCount);
}

// The ring Simple kernels pick their slicing from rcclUseOneSlice, whatever steps the API entry passed.
TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_SingleNodeRingCollective_TakesTheKernelsOneSliceSteps) {
  static char kGfx950[] = "gfx950";
  static char kGfx942[] = "gfx942";
  const struct {
    char* arch;
    int chunkSteps;
  } kArchs[] = {{kGfx950, 1}, {kGfx942, ALLREDUCE_CHUNKSTEPS}};
  for (const auto& arch : kArchs) {
    for (ncclFunc_t func : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter}) {
      TaskPostTuning_CollFill fill(func);
      fill.comm()->rcclUseOneSlice = 1;
      fill.comm()->archName = arch.arch;

      ASSERT_EQ(ncclSuccess, fill.Run()) << arch.arch << " func " << func;

      EXPECT_EQ(arch.chunkSteps, fill.task()->chunkSteps) << arch.arch << " func " << func;
      EXPECT_EQ(arch.chunkSteps, fill.task()->sliceSteps) << arch.arch << " func " << func;
    }
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_MultiNodeOrBroadcast_KeepsTheDefaultSteps) {
  static char kGfx950[] = "gfx950";
  TaskPostTuning_CollFill multiNode;
  multiNode.comm()->archName = kGfx950;
  ASSERT_EQ(ncclSuccess, multiNode.Run());
  EXPECT_EQ(ALLREDUCE_CHUNKSTEPS, multiNode.task()->chunkSteps);
  EXPECT_EQ(ALLREDUCE_SLICESTEPS, multiNode.task()->sliceSteps);

  TaskPostTuning_CollFill broadcast(ncclFuncBroadcast);
  broadcast.comm()->rcclUseOneSlice = 1;
  broadcast.comm()->archName = kGfx950;
  ASSERT_EQ(ncclSuccess, broadcast.Run());
  EXPECT_EQ(BROADCAST_CHUNKSTEPS, broadcast.task()->chunkSteps);
  EXPECT_EQ(BROADCAST_SLICESTEPS, broadcast.task()->sliceSteps);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ReduceScatter_KeepsTheElementCountAndScalesTrafficByRank) {
  TaskPostTuning_CollFill fill(ncclFuncReduceScatter);

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kCount, fill.task()->count);
  EXPECT_EQ(ncclFloat32, fill.task()->datatype);
  EXPECT_EQ(kCount * sizeof(float) * kRanks, fill.task()->trafficBytes);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_PerCallCtaPolicy_OverridesTheCommPolicyAndIsolatesTheTask) {
  TaskPostTuning_CollFill fill;
  fill.config()->CTAPolicy = NCCL_CTA_POLICY_ZERO;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, fill.task()->CTAPolicy);
  EXPECT_TRUE(fill.task()->aggIsolate);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_PerCallCtaPolicyAsksForZeroAndEfficiency_KeepsOnlyZero) {
  TaskPostTuning_CollFill fill;
  fill.config()->CTAPolicy = NCCL_CTA_POLICY_ZERO | NCCL_CTA_POLICY_EFFICIENCY;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, fill.task()->CTAPolicy);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_EnvCtaPolicyOverride_IgnoresThePerCallPolicyAndDoesNotIsolate) {
  TaskPostTuning_CollFill fill;
  g_envCtaPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  fill.comm()->config.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  fill.config()->CTAPolicy = NCCL_CTA_POLICY_ZERO;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, fill.task()->CTAPolicy);
  EXPECT_FALSE(fill.task()->aggIsolate);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_UnsetPerCallCtaPolicy_InheritsTheCommPolicyAndDoesNotIsolate) {
  TaskPostTuning_CollFill fill;
  fill.comm()->config.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, fill.task()->CTAPolicy);
  EXPECT_FALSE(fill.task()->aggIsolate);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_PerCallConfigBoundsTheCtaCount_IsolatesTheTaskFromAggregation) {
  TaskPostTuning_CollFill fill;
  fill.config()->minCTAs = kSourcePerCall;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_TRUE(fill.task()->aggIsolate);
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, fill.task()->CTAPolicy);
}

// ncclParseCollConfig never pairs size = 0 with a set minCTAs; the pair separates the size gate from the reads.
TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_NoPerCallConfigAtAll_LeavesTheTaskAggregatable) {
  TaskPostTuning_CollFill fill;
  fill.config()->size = 0;
  fill.config()->minCTAs = kSourcePerCall;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_FALSE(fill.task()->aggIsolate);
  EXPECT_EQ(kSourcePerCall, fill.task()->minCTAs);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ConfigOptionEnvInBounds_WinsOverThePerCallAndCommValues) {
  for (const TaskPostTuning_ConfigOption& option : kTaskPostTuning_ConfigOptions) {
    EXPECT_EQ(kSourceEnv, TaskPostTuning_ResolvedConfigOption(option, kSourceEnv, kSourcePerCall, kSourceComm))
      << option.env;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ConfigOptionEnvAtEitherBound_IsAccepted) {
  for (const TaskPostTuning_ConfigOption& option : kTaskPostTuning_ConfigOptions) {
    EXPECT_EQ(option.lowerBound,
              TaskPostTuning_ResolvedConfigOption(option, option.lowerBound, kSourcePerCall, kSourceComm))
      << option.env;
    EXPECT_EQ(option.upperBound,
              TaskPostTuning_ResolvedConfigOption(option, option.upperBound, kSourcePerCall, kSourceComm))
      << option.env;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ConfigOptionEnvOutOfBounds_FallsBackToThePerCallValue) {
  for (const TaskPostTuning_ConfigOption& option : kTaskPostTuning_ConfigOptions) {
    EXPECT_EQ(kSourcePerCall,
              TaskPostTuning_ResolvedConfigOption(option, option.lowerBound - 1, kSourcePerCall, kSourceComm))
      << option.env;
    EXPECT_EQ(kSourcePerCall,
              TaskPostTuning_ResolvedConfigOption(option, option.upperBound + 1, kSourcePerCall, kSourceComm))
      << option.env;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ConfigOptionPerCallInBounds_WinsOverTheCommValue) {
  for (const TaskPostTuning_ConfigOption& option : kTaskPostTuning_ConfigOptions) {
    EXPECT_EQ(kSourcePerCall, TaskPostTuning_ResolvedConfigOption(option, NCCL_CONFIG_UNDEF_INT, kSourcePerCall,
                                                                  kSourceComm))
      << option.env;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ConfigOptionPerCallOutOfBounds_FallsBackToTheCommValue) {
  for (const TaskPostTuning_ConfigOption& option : kTaskPostTuning_ConfigOptions) {
    EXPECT_EQ(kSourceComm, TaskPostTuning_ResolvedConfigOption(option, NCCL_CONFIG_UNDEF_INT, option.lowerBound - 1,
                                                               kSourceComm))
      << option.env;
    EXPECT_EQ(kSourceComm, TaskPostTuning_ResolvedConfigOption(option, NCCL_CONFIG_UNDEF_INT, option.upperBound + 1,
                                                               kSourceComm))
      << option.env;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_ConfigOptionUnsetEverywhere_TakesTheCommValue) {
  for (const TaskPostTuning_ConfigOption& option : kTaskPostTuning_ConfigOptions) {
    EXPECT_EQ(kSourceComm, TaskPostTuning_ResolvedConfigOption(option, NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT,
                                                               kSourceComm))
      << option.env;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_MaxCtas_PrefersTheEnvThenThePerCallValueClampedByTheComm) {
  struct Case {
    int64_t env;
    int perCall;
    int expected;
  };
  const Case kCases[] = {
    {kMaxCtasEnv, kMaxCtasPerCallBelowComm, kMaxCtasEnv},
    // The env value is bounds-checked against MAXCHANNELS alone, so the comm cap must not clamp it.
    {kMaxCtasEnvAboveComm, kMaxCtasPerCallBelowComm, kMaxCtasEnvAboveComm},
    {MAXCHANNELS + 1, kMaxCtasPerCallBelowComm, kMaxCtasPerCallBelowComm},
    {NCCL_CONFIG_UNDEF_INT, kMaxCtasPerCallBelowComm, kMaxCtasPerCallBelowComm},
    {NCCL_CONFIG_UNDEF_INT, kMaxCtasPerCallAboveComm, kCommMaxCTAs},
    {NCCL_CONFIG_UNDEF_INT, kRejectedMaxCtas, kCommMaxCTAs},
    {NCCL_CONFIG_UNDEF_INT, NCCL_CONFIG_UNDEF_INT, kCommMaxCTAs},
  };

  for (const Case& testCase : kCases) {
    EXPECT_EQ(testCase.expected, TaskPostTuning_ResolvedMaxCtas(testCase.env, testCase.perCall))
      << "env " << testCase.env << " perCall " << testCase.perCall;
  }
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_MinCtasAboveMaxCtas_ResetsMinCtasToOne) {
  TaskPostTuning_CollFill fill;
  fill.comm()->config.minCTAs = kCommMaxCTAs + 1;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kResetMinCTAs, fill.task()->minCTAs);
  EXPECT_EQ(kCommMaxCTAs, fill.task()->maxCTAs);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_MinCtasEqualToMaxCtas_LeavesMinCtasAlone) {
  TaskPostTuning_CollFill fill;
  fill.comm()->config.minCTAs = kCommMaxCTAs;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kCommMaxCTAs, fill.task()->minCTAs);
  EXPECT_EQ(kCommMaxCTAs, fill.task()->maxCTAs);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_RecognisedAlgSelection_NarrowsTheTaskAlgMaskAndIsolatesTheTask) {
  TaskPostTuning_CollFill fill;
  fill.config()->algSelection = kRingSimpleAlgSelection;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kRingSimpleAlgBit, fill.task()->algMask);
  EXPECT_TRUE(fill.task()->aggIsolate);
  EXPECT_EQ(1, fill.task()->forceAlgSelection);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_UnparsableAlgSelectionForcedOn_FailsWithoutNarrowingTheMask) {
  TaskPostTuning_CollFill fill;
  fill.config()->algSelection = kUnknownAlgSelection;

  EXPECT_EQ(ncclInvalidArgument, fill.Run());

  EXPECT_EQ(kAutomaticAlgMask, fill.task()->algMask);
  EXPECT_EQ(ncclFuncAllReduce, fill.task()->func);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_UnparsableAlgSelectionForcedOff_FallsBackToAutomaticSelection) {
  TaskPostTuning_CollFill fill;
  fill.config()->algSelection = kUnknownAlgSelection;
  fill.config()->forceAlgSelection = 0;

  ASSERT_EQ(ncclSuccess, fill.Run());

  EXPECT_EQ(kAutomaticAlgMask, fill.task()->algMask);
  EXPECT_EQ(0, fill.task()->forceAlgSelection);
}

TEST_F(TaskPostTuningMicrotest, FillCollTaskFromRaw_AlgSelectionValidForAnotherCollective_FailsForThisCollective) {
  TaskPostTuning_CollFill fill(ncclFuncAllGather);
  fill.config()->algSelection = kAllReduceOnlyAlgSelection;

  EXPECT_EQ(ncclInvalidArgument, fill.Run());

  EXPECT_EQ(kAutomaticAlgMask, fill.task()->algMask);
  EXPECT_EQ(ncclFuncAllGather, fill.task()->func);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_ValidTunerOutput_AppliesItAndResolvesTheDeviceFunction) {
  TaskPostTuning_CollFill fill;
  fill.raw()->opDev.op = ncclDevProd;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  TaskPostTuning_StampDevFuncId(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE, ncclDevProd);

  ASSERT_EQ(ncclSuccess, fill.RunApplyTuning());

  const struct ncclTaskColl* task = fill.task();
  EXPECT_EQ(NCCL_ALGO_RING, task->algorithm);
  EXPECT_EQ(NCCL_PROTO_SIMPLE, task->protocol);
  EXPECT_EQ(kTunedMaxChannels, task->nMaxChannels);
  EXPECT_EQ(kTunedWarps, task->nWarps);
  EXPECT_EQ(kStampedDevFuncId, task->devFuncId);
  EXPECT_EQ(0u, task->isNvls);
  EXPECT_EQ(0u, task->isCollnet);
  EXPECT_EQ(kCount * sizeof(float) * kAllReduceTrafficPerByte, task->trafficBytes);
}

// fillCollTaskFromRaw rewrites AllGather's datatype to ncclInt8, so task->datatype diverges from
// raw->datatype here; devFuncId must key off the former or this stamped id is never found.
TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_AllGather_ResolvesTheDeviceFunctionFromTheRewrittenDatatype) {
  TaskPostTuning_CollFill fill(ncclFuncAllGather, ncclFloat32);
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  TaskPostTuning_StampDevFuncId(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE, ncclDevSum, ncclFuncAllGather, ncclInt8);

  ASSERT_EQ(ncclSuccess, fill.RunApplyTuning());

  EXPECT_EQ(ncclInt8, fill.task()->datatype);
  EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_EveryAlgorithm_SetsTheNvlsAndCollnetFlagsThatAlgorithmNeeds) {
  const struct {
    int algo;
    int nNodes;
    bool isOneRPN;
    unsigned isNvls;
    unsigned isCollnet;
  } kCases[] = {
    {NCCL_ALGO_NVLS, kSingleNode, true, 1u, 0u},
    {NCCL_ALGO_NVLS, kMultiNode, true, 1u, 1u},
    {NCCL_ALGO_NVLS_TREE, kSingleNode, true, 1u, 0u},
    {NCCL_ALGO_NVLS_TREE, kMultiNode, true, 1u, 0u},
    {NCCL_ALGO_PAT, kSingleNode, true, 0u, 0u},
    {NCCL_ALGO_PAT, kMultiNode, false, 1u, 0u},
    // Holds nNodes at one while isOneRPN flips, so reading the rank count here instead cannot pass.
    {NCCL_ALGO_PAT, kSingleNode, false, 1u, 0u},
    {NCCL_ALGO_COLLNET_CHAIN, kMultiNode, true, 0u, 1u},
    {NCCL_ALGO_COLLNET_DIRECT, kMultiNode, true, 0u, 1u},
    {NCCL_ALGO_TREE, kMultiNode, true, 0u, 0u},
    {NCCL_ALGO_RING, kSingleNode, false, 0u, 0u},
  };

  for (const auto& testCase : kCases) {
    // Cleared per row, so a key mix-up between two algorithms both in the table cannot read a stale entry.
    ncclDevFuncNameToId.clear();
    TaskPostTuning_CollFill fill;
    fill.comm()->nNodes = testCase.nNodes;
    fill.comm()->isOneRPN = testCase.isOneRPN;
    TaskPostTuning_SetTunerOutput(fill.tuningOut(), testCase.algo, NCCL_PROTO_SIMPLE);
    TaskPostTuning_StampDevFuncId(testCase.algo, NCCL_PROTO_SIMPLE);

    ASSERT_EQ(ncclSuccess, fill.RunApplyTuning()) << "algo " << testCase.algo;

    EXPECT_EQ(testCase.isNvls, fill.task()->isNvls)
      << "algo " << testCase.algo << " nNodes " << testCase.nNodes << " isOneRPN " << testCase.isOneRPN;
    EXPECT_EQ(testCase.isCollnet, fill.task()->isCollnet)
      << "algo " << testCase.algo << " nNodes " << testCase.nNodes << " isOneRPN " << testCase.isOneRPN;
    EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId) << "algo " << testCase.algo;
  }
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_LatencyProtocol_QuadruplesTheTrafficEstimate) {
  TaskPostTuning_CollFill fill;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_LL);
  TaskPostTuning_StampDevFuncId(NCCL_ALGO_RING, NCCL_PROTO_LL);

  ASSERT_EQ(ncclSuccess, fill.RunApplyTuning());

  EXPECT_EQ(kCount * sizeof(float) * kAllReduceTrafficPerByte * kLlTrafficMultiplier, fill.task()->trafficBytes);
  EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_EveryOtherProtocol_LeavesTheTrafficEstimateAlone) {
  for (int proto : {NCCL_PROTO_LL128, NCCL_PROTO_SIMPLE}) {
    TaskPostTuning_CollFill fill;
    TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, proto);
    TaskPostTuning_StampDevFuncId(NCCL_ALGO_RING, proto);

    ASSERT_EQ(ncclSuccess, fill.RunApplyTuning()) << "proto " << proto;

    EXPECT_EQ(kCount * sizeof(float) * kAllReduceTrafficPerByte, fill.task()->trafficBytes) << "proto " << proto;
    EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId) << "proto " << proto;
  }
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_TunerMarkedTheEntryInvalid_ReportsAnInternalError) {
  TaskPostTuning_CollFill fill;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  fill.tuningOut()->valid = kInvalidTuning;

  EXPECT_EQ(ncclInternalError, fill.RunApplyTuning());

  EXPECT_EQ(ncclFuncAllReduce, fill.task()->func);
  EXPECT_EQ(kUnsetChannels, fill.task()->nMaxChannels);
  EXPECT_EQ(kUnwrittenDevFuncId, fill.task()->devFuncId);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_FillRejectsTheConfig_PropagatesWithoutApplyingTheTunerOutput) {
  TaskPostTuning_CollFill fill;
  fill.config()->algSelection = kUnknownAlgSelection;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);

  EXPECT_EQ(ncclInvalidArgument, fill.RunApplyTuning());

  EXPECT_EQ(kUnsetChannels, fill.task()->nMaxChannels);
  EXPECT_EQ(kUnwrittenDevFuncId, fill.task()->devFuncId);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_TuningEntryLeftAtItsInitValue_ReportsAnInternalError) {
  TaskPostTuning_CollFill fill;

  EXPECT_EQ(ncclInternalError, fill.RunApplyTuning());
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_NoKernelBuiltForTheTuning_ReportsInvalidUsage) {
  TaskPostTuning_CollFill fill;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);

  EXPECT_EQ(ncclInvalidUsage, fill.RunApplyTuning());
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_AllReduceWithAcc_SelectsTheAccKernel) {
  TaskPostTuning_CollFill fill;
  int acc = 0;
  fill.raw()->acc = &acc;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  ncclDevFuncNameToId[TaskPostTuning_DevFuncKey(ncclFuncAllReduce, ncclDevSum, ncclFloat32, NCCL_ALGO_RING,
                                                NCCL_PROTO_SIMPLE) |
                      (static_cast<uint64_t>(1) << RCCL_ACC_SHIFT)] = kStampedDevFuncId;

  ASSERT_EQ(ncclSuccess, fill.RunApplyTuning());

  EXPECT_EQ(&acc, fill.task()->acc);
  EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_PipelinedCollective_SelectsThePipelinedKernel) {
  TaskPostTuning_CollFill fill;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  size_t pipeliningBytes = 0;
  ScopedHook pipelining(g_rcclSetPipelining, [&](struct ncclComm*, size_t const& nBytes, struct ncclTaskColl* task) {
    pipeliningBytes = nBytes;
    task->pipeline = 1;
  });
  ncclDevFuncNameToId[TaskPostTuning_DevFuncKey(ncclFuncAllReduce, ncclDevSum, ncclFloat32, NCCL_ALGO_RING,
                                                NCCL_PROTO_SIMPLE) |
                      (static_cast<uint64_t>(1) << RCCL_PIPELINE_SHIFT)] = kStampedDevFuncId;

  ASSERT_EQ(ncclSuccess, fill.RunApplyTuning());

  EXPECT_EQ(1, pipelining.calls);
  EXPECT_EQ(kCount * sizeof(float), pipeliningBytes);
  EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId);
}

TEST_F(TaskPostTuningMicrotest, ApplyTuningToCollTask_ArchCannotRunTheKernel_ReportsInvalidUsage) {
  TaskPostTuning_CollFill fill;
  TaskPostTuning_SetTunerOutput(fill.tuningOut(), NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  TaskPostTuning_StampDevFuncId(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  g_rcclIsArchSupportedForFunc = false;

  EXPECT_EQ(ncclInvalidUsage, fill.RunApplyTuning());

  EXPECT_EQ(kStampedDevFuncId, fill.task()->devFuncId);
}

constexpr bool kIsSend = true;
constexpr bool kIsRecv = false;
constexpr int kP2pRank = 1;
constexpr int kP2pPeer = 2;
constexpr int kP2pSendRound = 1;
constexpr int kP2pRecvRound = 3;
constexpr int kP2pChannels = 8;
constexpr int kP2pChannelsPerPeer = 2;
constexpr int kWideP2pChannels = 128;
constexpr int kWideP2pChannelsPerPeer = 64;
constexpr int kStraddlingP2pChannelsPerPeer = 48;
constexpr int kP2pConnIndex = 1;
constexpr int kUnusedConnIndex = 0;
constexpr int kNoChannelShift = 0;
constexpr int kScheduleSpare = 4;
constexpr int kNoScheduledRank = -1;
constexpr int kConnected = 1;
constexpr int kNotConnected = 0;
constexpr size_t kP2pBytes = kCount * sizeof(float);
constexpr int kRegistrationGranted = 1;
constexpr int kRegistrationDeclined = 0;
constexpr int kPxnEnabled = 0;
constexpr int kPxnDisabled = 1;
constexpr int kBatchDisabled = 0;
constexpr int kTwoLocalRanks = 2;
constexpr int kOneLocalRank = 1;
constexpr int kNoP2pAccess = 0;
constexpr int kProxyInThisProcess = 1;
constexpr int kProxyInAnotherProcess = 0;
constexpr int kP2pSetupConnIndex = 1;
constexpr uint8_t kPoisonedBase = 0xEE;
constexpr int kUnscaledBase = 1;
constexpr int kGatherBaseScale = 4;

bool TaskPostTuning_AllBytesAre(const unsigned char* p, std::size_t n, unsigned char v) {
  for (std::size_t i = 0; i < n; i++) {
    if (p[i] != v) {
      return false;
    }
  }
  return true;
}

std::vector<int> TaskPostTuning_SingleNodeChannels(int base, int nParts, int nChannels) {
  std::vector<int> channelIds;
  for (int part = 0; part < nParts; part++) {
    channelIds.push_back((base * nParts + part) & (nChannels - 1));
  }
  return channelIds;
}

::testing::AssertionResult TaskPostTuning_MaskHasExactly(const struct channelMasks& mask,
                                                         const std::vector<int>& channelIds) {
  struct channelMasks expected = {};
  for (int channelId : channelIds) {
    expected.masks[channelId / CHANNELS_PER_MASK_WORD] |= 1ULL << (channelId % CHANNELS_PER_MASK_WORD);
  }
  for (int word = 0; word < MAXCHANNELS / CHANNELS_PER_MASK_WORD; word++) {
    if (mask.masks[word] != expected.masks[word]) {
      return ::testing::AssertionFailure()
             << "masks[" << word << "] = " << mask.masks[word] << ", expected " << expected.masks[word];
    }
  }
  return ::testing::AssertionSuccess();
}

constexpr ncclFunc_t kLoweredCollectiveApis[] = {ncclFuncAlltoAll, ncclFuncScatter, ncclFuncGather};

bool TaskPostTuning_IsLoweredCollectiveApi(int collAPI) {
  for (ncclFunc_t lowered : kLoweredCollectiveApis) {
    if (collAPI == lowered) {
      return true;
    }
  }
  return false;
}

// The schedule is the full permutation init.cc:1498-1503 builds; the spare rounds hold no rank at all.
class TaskPostTuning_P2pScene {
 public:
  explicit TaskPostTuning_P2pScene(int nP2pChannels = kP2pChannels, int nChannelsPerPeer = kP2pChannelsPerPeer)
    : scene_(kRanks, kP2pRank),
      schedule_(kRanks + kScheduleSpare),
      planPeers_(kRanks),
      connectSend_(kRanks * NCCL_MAX_CONNS),
      connectRecv_(kRanks * NCCL_MAX_CONNS),
      channelPeers_(static_cast<size_t>(nP2pChannels) * kRanks),
      peerSlots_(static_cast<size_t>(nP2pChannels) * kRanks) {
    struct ncclComm* comm = scene_.comm();
    for (int round = 0; round < kRanks + kScheduleSpare; round++) {
      schedule_[round].sendRank = round < kRanks ? (kP2pRank + round) % kRanks : kNoScheduledRank;
      schedule_[round].recvRank = round < kRanks ? (kP2pRank - round + kRanks) % kRanks : kNoScheduledRank;
    }
    comm->p2pSchedule = schedule_.data();
    comm->planner.peers = planPeers_.data();
    comm->connectSend = connectSend_.data();
    comm->connectRecv = connectRecv_.data();
    comm->p2pnChannels = nP2pChannels;
    comm->p2pnChannelsPerPeer = nChannelsPerPeer;
    comm->p2pChannelShiftSize = kNoChannelShift;
    for (int channelId = 0; channelId < nP2pChannels; channelId++) {
      for (int peer = 0; peer < kRanks; peer++) {
        peerSlots_[Slot(channelId, peer)] = &channelPeers_[Slot(channelId, peer)];
      }
      comm->channels[channelId].peers = &peerSlots_[Slot(channelId, 0)];
    }
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskP2p);
  }

  struct ncclComm* comm() { return scene_.comm(); }
  TaskPrepScene* scene() { return &scene_; }
  ncclComm::P2pSchedulePair& ScheduleAt(int round) { return schedule_[round]; }
  struct ncclChannelPeer& ChannelPeer(int channelId, int peer) { return channelPeers_[Slot(channelId, peer)]; }
  struct ncclConnector* Send(int channelId, int peer, int connIndex = kP2pConnIndex) {
    return &ChannelPeer(channelId, peer).send[connIndex];
  }
  struct ncclConnector* Recv(int channelId, int peer, int connIndex = kP2pConnIndex) {
    return &ChannelPeer(channelId, peer).recv[connIndex];
  }

  struct ncclConnector* Conn(bool isSendNotRecv, int channelId, int peer) {
    return isSendNotRecv ? Send(channelId, peer) : Recv(channelId, peer);
  }

  const struct channelMasks& connectSend(int peer) const { return connectSend_[peer]; }
  const struct channelMasks& connectRecv(int peer) const { return connectRecv_[peer]; }
  const struct channelMasks& connectForIndex(bool isSendNotRecv, int peer, int connIndex) const {
    const auto& masks = isSendNotRecv ? connectSend_ : connectRecv_;
    return masks[peer + CHANNEL_MASK_OFFSET(kRanks, connIndex)];
  }

  const struct channelMasks& connect(bool isSendNotRecv, int peer) const {
    return isSendNotRecv ? connectSend_[peer] : connectRecv_[peer];
  }

  bool& Seen(bool isSendNotRecv, int peer) {
    return isSendNotRecv ? planPeers_[peer].sendSeen : planPeers_[peer].recvSeen;
  }
  bool& CeSeen(bool isSendNotRecv, int peer) {
    return isSendNotRecv ? planPeers_[peer].sendCeSeen : planPeers_[peer].recvCeSeen;
  }

  std::vector<int> Channels(bool isSendNotRecv) {
    return TaskPostTuning_SingleNodeChannels(isSendNotRecv ? kP2pSendRound : kP2pRecvRound,
                                             comm()->p2pnChannelsPerPeer, comm()->p2pnChannels);
  }

 private:
  size_t Slot(int channelId, int peer) const { return static_cast<size_t>(channelId) * kRanks + peer; }

  TaskPrepScene scene_;
  std::vector<ncclComm::P2pSchedulePair> schedule_;
  std::vector<ncclKernelPlanner::Peer> planPeers_;
  std::vector<struct channelMasks> connectSend_;
  std::vector<struct channelMasks> connectRecv_;
  std::vector<struct ncclChannelPeer> channelPeers_;
  std::vector<struct ncclChannelPeer*> peerSlots_;
};

TEST_F(TaskPostTuningMicrotest, P2pChannelBase_SendSide_TakesTheRoundThatSchedulesThePeerAsASendTarget) {
  TaskPostTuning_P2pScene p2p;
  uint8_t base = kPoisonedBase;

  ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), kP2pPeer, kIsSend, kUnscaledBase, &base));

  EXPECT_EQ(kP2pSendRound, base);
}

TEST_F(TaskPostTuningMicrotest, P2pChannelBase_RecvSide_TakesTheRoundThatSchedulesThePeerAsARecvSource) {
  TaskPostTuning_P2pScene p2p;
  uint8_t base = kPoisonedBase;

  ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), kP2pPeer, kIsRecv, kUnscaledBase, &base));

  EXPECT_EQ(kP2pRecvRound, base);
}

TEST_F(TaskPostTuningMicrotest, P2pChannelBase_ScaledCollective_MultipliesTheRoundByTheScale) {
  TaskPostTuning_P2pScene p2p;
  uint8_t sendBase = kPoisonedBase;
  uint8_t recvBase = kPoisonedBase;

  ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), kP2pPeer, kIsSend, kGatherBaseScale, &sendBase));
  ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), kP2pPeer, kIsRecv, kGatherBaseScale, &recvBase));

  EXPECT_EQ(kP2pSendRound * kGatherBaseScale, sendBase);
  EXPECT_EQ(kP2pRecvRound * kGatherBaseScale, recvBase);
}

TEST_F(TaskPostTuningMicrotest, P2pChannelBase_EveryPeerInTheSchedule_ResolvesToItsOwnRoundOnEachSide) {
  TaskPostTuning_P2pScene p2p;

  for (int peer = 0; peer < kRanks; peer++) {
    uint8_t sendBase = kPoisonedBase;
    uint8_t recvBase = kPoisonedBase;

    ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), peer, kIsSend, kUnscaledBase, &sendBase))
      << "peer " << peer;
    ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), peer, kIsRecv, kUnscaledBase, &recvBase))
      << "peer " << peer;

    EXPECT_EQ((peer - kP2pRank + kRanks) % kRanks, sendBase) << "peer " << peer;
    EXPECT_EQ((kP2pRank - peer + kRanks) % kRanks, recvBase) << "peer " << peer;
  }
}

// Known single-node limit: nNodes is 1, so the returned value, nNodes and p2pChannelShiftSize stay unobservable.
TEST_F(TaskPostTuningMicrotest, P2pChannelBase_AnyPeer_AsksThisCommForItsEffectiveBatchSetting) {
  TaskPostTuning_P2pScene p2p;
  struct ncclComm* seen = nullptr;
  ScopedHook batchEnable(g_rcclEffectiveP2pBatchEnable, [&seen](struct ncclComm* comm) {
    seen = comm;
    return kBatchDisabled;
  });
  uint8_t base = kPoisonedBase;

  ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), kP2pPeer, kIsSend, kUnscaledBase, &base));

  EXPECT_EQ(1, batchEnable.calls);
  EXPECT_EQ(p2p.comm(), seen);
  EXPECT_EQ(kP2pSendRound, base);
}

// Harness-only schedule: init.cc:1498-1503 builds p2pSchedule as a full permutation, so production always matches.
TEST_F(TaskPostTuningMicrotest, P2pChannelBase_HandBuiltScheduleOmittingThePeer_ScansPastTheRankCount) {
  TaskPostTuning_P2pScene p2p;
  const int kSpareRound = kRanks + kScheduleSpare - 1;
  p2p.ScheduleAt(kP2pSendRound).sendRank = kP2pRank;
  p2p.ScheduleAt(kSpareRound).sendRank = kP2pPeer;
  uint8_t base = kPoisonedBase;

  ASSERT_EQ(ncclSuccess, postTuneP2pChannelBase(p2p.comm(), kP2pPeer, kIsSend, kUnscaledBase, &base));

  EXPECT_EQ(kSpareRound, base);
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_PeerOutsideTheCommunicator_RejectsItAndMarksNothing) {
  TaskPostTuning_P2pScene p2p;

  // postTuneP2pTasks shares one accumulator across the queue, so a no-op peer must neither set nor clear it.
  for (int peer : {-1, kRanks}) {
    bool needPreconnect = false;

    EXPECT_EQ(ncclInvalidArgument, postTuneP2pRecordPreconnect(p2p.comm(), peer, kIsSend, ncclFuncSendRecv, &needPreconnect))
      << "peer " << peer;

    EXPECT_FALSE(needPreconnect) << "peer " << peer;
    needPreconnect = true;

    EXPECT_EQ(ncclInvalidArgument, postTuneP2pRecordPreconnect(p2p.comm(), peer, kIsSend, ncclFuncSendRecv, &needPreconnect))
      << "peer " << peer;

    EXPECT_TRUE(needPreconnect) << "peer " << peer;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_PeerIsThisRank_SucceedsWithoutRecordingTheSide) {
  TaskPostTuning_P2pScene p2p;
  bool needPreconnect = false;

  EXPECT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pRank, kIsSend, ncclFuncSendRecv, &needPreconnect));

  EXPECT_FALSE(needPreconnect);
  EXPECT_FALSE(p2p.comm()->planner.peers[kP2pRank].sendSeen);
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectSend(kP2pRank), {}));
  needPreconnect = true;

  EXPECT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pRank, kIsSend, ncclFuncSendRecv, &needPreconnect));

  EXPECT_TRUE(needPreconnect);
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_FreshSendPeer_ClaimsItsSendChannelsAndLeavesTheRecvSideAlone) {
  TaskPostTuning_P2pScene p2p;
  const std::vector<int> sendChannels = p2p.Channels(kIsSend);
  bool needPreconnect = false;

  ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, kIsSend, ncclFuncSendRecv, &needPreconnect));

  EXPECT_TRUE(needPreconnect);
  EXPECT_TRUE(p2p.comm()->planner.peers[kP2pPeer].sendSeen);
  EXPECT_FALSE(p2p.comm()->planner.peers[kP2pPeer].recvSeen);
  for (int channelId : sendChannels) {
    EXPECT_EQ(kConnected, p2p.Send(channelId, kP2pPeer)->hasSeen) << "channel " << channelId;
    EXPECT_EQ(kConnected, p2p.Send(channelId, kP2pPeer)->p2pOnly) << "channel " << channelId;
    EXPECT_EQ(kNotConnected, p2p.Recv(channelId, kP2pPeer)->hasSeen) << "channel " << channelId;
    EXPECT_EQ(kNotConnected, p2p.ChannelPeer(channelId, kP2pPeer).send[kUnusedConnIndex].hasSeen)
      << "channel " << channelId;
  }
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectSend(kP2pPeer), sendChannels));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectRecv(kP2pPeer), {}));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectSend(kP2pRank), {}));
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_CopyEngineUsesDedicatedSeenStateMaskAndCap) {
  TaskPostTuning_P2pScene p2p;
  ScopedHook connIndex(g_rcclP2pTaskConnIndex,
                       [](ncclComm*, ncclFunc_t, int) { return NCCL_CONN_IDX_P2P_CE; });
  ScopedHook taskParts(g_rcclP2pTaskParts, [](ncclComm*, ncclFunc_t, int) { return 1; });
  bool needPreconnect = false;

  ASSERT_EQ(ncclSuccess,
            postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, kIsSend, ncclFuncSend, &needPreconnect));

  std::vector<int> ceChannels = p2p.Channels(kIsSend);
  ceChannels.resize(1);
  EXPECT_TRUE(needPreconnect);
  EXPECT_TRUE(p2p.CeSeen(kIsSend, kP2pPeer));
  EXPECT_FALSE(p2p.Seen(kIsSend, kP2pPeer));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(
    p2p.connectForIndex(kIsSend, kP2pPeer, NCCL_CONN_IDX_P2P_CE), ceChannels));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectSend(kP2pPeer), {}));
  for (int channelId : ceChannels) {
    EXPECT_EQ(kConnected, p2p.Send(channelId, kP2pPeer, NCCL_CONN_IDX_P2P_CE)->hasSeen);
    EXPECT_EQ(kNotConnected, p2p.Send(channelId, kP2pPeer, kP2pConnIndex)->hasSeen);
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_CopyEngineCapDoesNotNarrowP2pNetMask) {
  TaskPostTuning_P2pScene p2p;
  p2p.comm()->p2pNet = 1;
  ScopedHook connIndex(g_rcclP2pTaskConnIndex,
                       [](ncclComm*, ncclFunc_t, int) { return NCCL_CONN_IDX_P2P_CE; });
  ScopedHook taskParts(g_rcclP2pTaskParts, [](ncclComm*, ncclFunc_t, int) { return 1; });
  bool needPreconnect = false;

  ASSERT_EQ(ncclSuccess,
            postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, kIsSend, ncclFuncSend, &needPreconnect));

  std::vector<int> ceChannels = p2p.Channels(kIsSend);
  ceChannels.resize(1);
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(
    p2p.connectForIndex(kIsSend, kP2pPeer, NCCL_CONN_IDX_P2P_CE), ceChannels));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(
    p2p.connectForIndex(kIsSend, kP2pPeer, NCCL_CONN_IDX_P2P_NET), p2p.Channels(kIsSend)));
  for (int channelId : p2p.Channels(kIsSend)) {
    EXPECT_EQ(kConnected, p2p.Send(channelId, kP2pPeer, NCCL_CONN_IDX_P2P_NET)->p2pOnly);
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_FreshRecvPeer_ClaimsItsRecvChannelsAndLeavesTheSendSideAlone) {
  TaskPostTuning_P2pScene p2p;
  const std::vector<int> recvChannels = p2p.Channels(kIsRecv);
  bool needPreconnect = false;

  ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, kIsRecv, ncclFuncSendRecv, &needPreconnect));

  EXPECT_TRUE(needPreconnect);
  EXPECT_TRUE(p2p.comm()->planner.peers[kP2pPeer].recvSeen);
  EXPECT_FALSE(p2p.comm()->planner.peers[kP2pPeer].sendSeen);
  for (int channelId : recvChannels) {
    EXPECT_EQ(kConnected, p2p.Recv(channelId, kP2pPeer)->hasSeen) << "channel " << channelId;
    EXPECT_EQ(kConnected, p2p.Recv(channelId, kP2pPeer)->p2pOnly) << "channel " << channelId;
    EXPECT_EQ(kNotConnected, p2p.Send(channelId, kP2pPeer)->hasSeen) << "channel " << channelId;
    EXPECT_EQ(kNotConnected, p2p.ChannelPeer(channelId, kP2pPeer).recv[kUnusedConnIndex].hasSeen)
      << "channel " << channelId;
  }
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectRecv(kP2pPeer), recvChannels));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectSend(kP2pPeer), {}));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectRecv(kP2pRank), {}));
}

// Scatter with fewer parts than p2pnChannelsPerPeer claims only its own channels and leaves the side
// unseen, so a later task to the same peer that uses every part still claims the rest.
TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_ScatterWithFewerParts_ClaimsItsPartsAndLeavesTheRestForLater) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p;
    p2p.comm()->p2pNet = 1;
    ScopedHook scatterParts(g_rcclP2pTaskParts, [](struct ncclComm* comm, ncclFunc_t collAPI, int) {
      return collAPI == ncclFuncScatter ? 1 : comm->p2pnChannelsPerPeer;
    });
    const std::vector<int> channels = p2p.Channels(isSendNotRecv);
    ASSERT_EQ(2u, channels.size());
    bool needPreconnect = false;

    ASSERT_EQ(ncclSuccess,
              postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncScatter, &needPreconnect));

    EXPECT_TRUE(needPreconnect);
    EXPECT_FALSE(p2p.Seen(isSendNotRecv, kP2pPeer));
    EXPECT_EQ(kConnected, p2p.Conn(isSendNotRecv, channels[0], kP2pPeer)->hasSeen);
    EXPECT_EQ(kNotConnected, p2p.Conn(isSendNotRecv, channels[1], kP2pPeer)->hasSeen);
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), {channels[0]}));
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(
      p2p.connectForIndex(isSendNotRecv, kP2pPeer, NCCL_CONN_IDX_P2P_NET), {channels[0]}));
    EXPECT_EQ(kConnected,
              (isSendNotRecv ? p2p.Send(channels[0], kP2pPeer, NCCL_CONN_IDX_P2P_NET) :
                               p2p.Recv(channels[0], kP2pPeer, NCCL_CONN_IDX_P2P_NET))
                ->p2pOnly);

    // The full-part task adds only the channel the Scatter left out.
    ASSERT_EQ(ncclSuccess,
              postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect));

    EXPECT_TRUE(p2p.Seen(isSendNotRecv, kP2pPeer));
    EXPECT_EQ(kConnected, p2p.Conn(isSendNotRecv, channels[1], kP2pPeer)->hasSeen);
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), channels));
  }
}

// Halved single-node comm (Base 16, stride 4): alltoall takes the stride (4 parts, base = round) and gather
// takes Base (16 parts, base = round * 4), so the same peer needs both blocks. A halved comm must not mark
// the side seen after the alltoall, or the gather would skip its blocks.
TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_HalvedMloPart_AlltoAllThenGatherToOnePeer_ConnectsBothBlocks) {
  constexpr int kHalvedStride = 4;
  constexpr int kHalvedBase = 16;
  constexpr int kHalvedChannels = 64;
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p(kHalvedChannels, kHalvedStride);
    struct ncclComm* comm = p2p.comm();
    comm->nNodes = 1;
    comm->hasMloPart = true;
    comm->p2pnChannelsPerPeerBase = kHalvedBase;
    const int round = isSendNotRecv ? kP2pSendRound : kP2pRecvRound;
    std::vector<int> alltoallChannels;
    std::vector<int> gatherChannels;
    for (int part = 0; part < kHalvedStride; part++) alltoallChannels.push_back(round * kHalvedStride + part);
    for (int part = 0; part < kHalvedBase; part++) gatherChannels.push_back(round * kHalvedBase + part);
    std::vector<int> bothBlocks = alltoallChannels;
    bothBlocks.insert(bothBlocks.end(), gatherChannels.begin(), gatherChannels.end());
    bool needPreconnect = false;

    ASSERT_EQ(ncclSuccess,
              postTuneP2pRecordPreconnect(comm, kP2pPeer, isSendNotRecv, ncclFuncAlltoAll, &needPreconnect));
    EXPECT_TRUE(needPreconnect) << "side " << isSendNotRecv;
    EXPECT_FALSE(p2p.Seen(isSendNotRecv, kP2pPeer)) << "side " << isSendNotRecv;
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), alltoallChannels))
      << "side " << isSendNotRecv;

    needPreconnect = false;
    ASSERT_EQ(ncclSuccess,
              postTuneP2pRecordPreconnect(comm, kP2pPeer, isSendNotRecv, ncclFuncGather, &needPreconnect));
    EXPECT_TRUE(needPreconnect) << "side " << isSendNotRecv;
    EXPECT_FALSE(p2p.Seen(isSendNotRecv, kP2pPeer)) << "side " << isSendNotRecv;
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), bothBlocks))
      << "side " << isSendNotRecv;
    for (int channelId : bothBlocks) {
      EXPECT_EQ(kConnected, p2p.Conn(isSendNotRecv, channelId, kP2pPeer)->hasSeen)
        << "side " << isSendNotRecv << " channel " << channelId;
    }
  }
}

// Production duplicates the loop body per side, so each of these runs on the recv copy as well as the send one.
TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_PeerAlreadyRecordedOnThatSide_ClaimsNoChannel) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p;
    p2p.Seen(isSendNotRecv, kP2pPeer) = true;
    bool needPreconnect = false;

    EXPECT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_FALSE(needPreconnect) << "isSendNotRecv " << isSendNotRecv;
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), {}))
      << "isSendNotRecv " << isSendNotRecv;
    for (int channelId : p2p.Channels(isSendNotRecv)) {
      EXPECT_EQ(kNotConnected, p2p.Conn(isSendNotRecv, channelId, kP2pPeer)->hasSeen) << "channel " << channelId;
    }
    needPreconnect = true;

    EXPECT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_TRUE(needPreconnect) << "isSendNotRecv " << isSendNotRecv;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_PeerRecordedOnTheOtherSideOnly_StillClaimsThisSide) {
  TaskPostTuning_P2pScene p2p;
  p2p.comm()->planner.peers[kP2pPeer].recvSeen = true;
  bool needPreconnect = false;

  ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, kIsSend, ncclFuncSendRecv, &needPreconnect));

  EXPECT_TRUE(needPreconnect);
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connectSend(kP2pPeer),
                                            p2p.Channels(kIsSend)));
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_SomeChannelsAlreadyConnected_RequestsOnlyTheRemainingOnes) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p;
    const std::vector<int> channels = p2p.Channels(isSendNotRecv);
    p2p.Conn(isSendNotRecv, channels.front(), kP2pPeer)->hasSeen = kConnected;
    bool needPreconnect = false;

    ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_TRUE(needPreconnect) << "isSendNotRecv " << isSendNotRecv;
    EXPECT_EQ(kNotConnected, p2p.Conn(isSendNotRecv, channels.front(), kP2pPeer)->p2pOnly);
    EXPECT_EQ(kConnected, p2p.Conn(isSendNotRecv, channels.back(), kP2pPeer)->p2pOnly);
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), {channels.back()}))
      << "isSendNotRecv " << isSendNotRecv;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_EveryChannelAlreadyConnected_RecordsTheSideWithoutAskingForSetup) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p;
    for (int channelId : p2p.Channels(isSendNotRecv)) {
      p2p.Conn(isSendNotRecv, channelId, kP2pPeer)->hasSeen = kConnected;
    }
    bool needPreconnect = false;

    ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_FALSE(needPreconnect) << "isSendNotRecv " << isSendNotRecv;
    EXPECT_TRUE(p2p.Seen(isSendNotRecv, kP2pPeer)) << "isSendNotRecv " << isSendNotRecv;
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), {}))
      << "isSendNotRecv " << isSendNotRecv;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_CallerAlreadyNeedsSetup_KeepsTheFlagSetWhenNothingIsClaimed) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p;
    for (int channelId : p2p.Channels(isSendNotRecv)) {
      p2p.Conn(isSendNotRecv, channelId, kP2pPeer)->hasSeen = kConnected;
    }
    bool needPreconnect = true;

    ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_TRUE(needPreconnect) << "isSendNotRecv " << isSendNotRecv;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_ChannelsBeyondTheFirstMaskWord_SetBitsInTheirOwnWord) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p(kWideP2pChannels, kWideP2pChannelsPerPeer);
    const std::vector<int> channels = p2p.Channels(isSendNotRecv);
    bool needPreconnect = false;

    ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_LE(CHANNELS_PER_MASK_WORD, channels.front()) << "isSendNotRecv " << isSendNotRecv;
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), channels))
      << "isSendNotRecv " << isSendNotRecv;
  }
}

// 64 parts over 128 channels lands on a whole all-ones word, so only a partial word pins the bit index too.
TEST_F(TaskPostTuningMicrotest, P2pRecordPreconnect_ChannelRangeStraddlingAMaskWord_SetsBitsAtTheirOwnOffsets) {
  for (bool isSendNotRecv : {kIsSend, kIsRecv}) {
    TaskPostTuning_P2pScene p2p(kWideP2pChannels, kStraddlingP2pChannelsPerPeer);
    const std::vector<int> channels = p2p.Channels(isSendNotRecv);
    bool needPreconnect = false;

    ASSERT_EQ(ncclSuccess, postTuneP2pRecordPreconnect(p2p.comm(), kP2pPeer, isSendNotRecv, ncclFuncSendRecv, &needPreconnect))
      << "isSendNotRecv " << isSendNotRecv;

    EXPECT_NE(0, channels.front() % CHANNELS_PER_MASK_WORD) << "isSendNotRecv " << isSendNotRecv;
    EXPECT_TRUE(TaskPostTuning_MaskHasExactly(p2p.connect(isSendNotRecv, kP2pPeer), channels))
      << "isSendNotRecv " << isSendNotRecv;
  }
}

class TaskPostTuning_P2pFill {
 public:
  explicit TaskPostTuning_P2pFill(ncclFunc_t func = ncclFuncSend, int peer = kP2pPeer)
    : tInfo_(p2p_.scene()->NewTuningInfo(p2p_.scene()->NewSendRecv(func, peer))) {
    std::memset(&task_, kPoison, sizeof(task_));
  }

  struct ncclComm* comm() { return p2p_.comm(); }
  struct ncclRawTaskSendRecv* raw() { return &tInfo_->raw->sendRecv; }
  struct ncclTaskP2p* task() { return &task_; }
  ncclResult_t Run() { return fillP2pTaskFromRaw(comm(), tInfo_, &task_); }

  bool TaskUntouched() const {
    return TaskPostTuning_AllBytesAre(reinterpret_cast<const unsigned char*>(&task_), sizeof(task_), kPoison);
  }

 private:
  TaskPostTuning_P2pScene p2p_;
  struct ncclTaskTuningInfo* tInfo_;
  struct ncclTaskP2p task_;
};

TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_SendAndRecv_CopyTheRawFieldsAndAllowUserBuffers) {
  for (ncclFunc_t func : {ncclFuncSend, ncclFuncRecv}) {
    TaskPostTuning_P2pFill fill(func);
    ncclProfilerEventMask = kProfilerEventMask;
    fill.raw()->collAPI = ncclFuncBroadcast;
    // The 0xA5 poison already reads true for a bool, so the write is only observable from a seeded false.
    fill.task()->allowUB = false;

    ASSERT_EQ(ncclSuccess, fill.Run()) << "func " << func;

    const struct ncclTaskP2p* task = fill.task();
    EXPECT_EQ(func, task->func) << "func " << func;
    EXPECT_EQ(ncclFuncBroadcast, task->collAPI) << "func " << func;
    EXPECT_EQ(fill.raw()->buff, task->buff) << "func " << func;
    EXPECT_EQ(kCount, task->count) << "func " << func;
    EXPECT_EQ(ncclFloat32, task->datatype) << "func " << func;
    EXPECT_EQ(kP2pPeer, task->root) << "func " << func;
    EXPECT_EQ(kP2pBytes, task->bytes) << "func " << func;
    EXPECT_TRUE(task->allowUB) << "func " << func;
    EXPECT_EQ(kProfilerEventMask, task->eActivationMask) << "func " << func;
    EXPECT_TRUE(TaskPostTuning_IsNullEventRef(task->groupApiEventHandle)) << "func " << func;
    EXPECT_TRUE(TaskPostTuning_IsNullEventRef(task->p2pApiEventHandle)) << "func " << func;
  }
}

TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_LoweredCollectiveApis_ForbidUserBuffers) {
  for (ncclFunc_t collAPI : kLoweredCollectiveApis) {
    TaskPostTuning_P2pFill fill;
    fill.raw()->collAPI = collAPI;

    ASSERT_EQ(ncclSuccess, fill.Run()) << "collAPI " << collAPI;

    EXPECT_FALSE(fill.task()->allowUB) << "collAPI " << collAPI;
    EXPECT_EQ(collAPI, fill.task()->collAPI) << "collAPI " << collAPI;
  }
}

TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_EveryOtherCollectiveApi_AllowsUserBuffers) {
  for (int collAPI = 0; collAPI < ncclNumFuncs; collAPI++) {
    if (TaskPostTuning_IsLoweredCollectiveApi(collAPI)) {
      continue;
    }
    TaskPostTuning_P2pFill fill;
    fill.raw()->collAPI = static_cast<ncclFunc_t>(collAPI);
    fill.task()->allowUB = false;

    ASSERT_EQ(ncclSuccess, fill.Run()) << "collAPI " << collAPI;

    EXPECT_TRUE(fill.task()->allowUB) << "collAPI " << collAPI;
  }
}

TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_PeerOutsideTheCommunicator_RejectsItWithoutWritingTheTask) {
  for (int peer : {-1, kRanks}) {
    TaskPostTuning_P2pFill fill(ncclFuncSend, peer);

    EXPECT_EQ(ncclInvalidArgument, fill.Run()) << "peer " << peer;

    EXPECT_TRUE(fill.TaskUntouched()) << "peer " << peer;
  }
}

// Widening either peer guard from < 0 to <= 0 would reject peer 0 too; none of these accepted values is 0 elsewhere.
TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_AcceptedPeerExtremes_IsAcceptedAndRootedAtThatPeer) {
  for (int peer : {0, kP2pRank, kRanks - 1}) {
    TaskPostTuning_P2pFill fill(ncclFuncSend, peer);

    ASSERT_EQ(ncclSuccess, fill.Run()) << "peer " << peer;

    EXPECT_EQ(peer, fill.task()->root) << "peer " << peer;
  }
}

TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_FuncIsNeitherSendNorRecv_ReportsAnInternalErrorAndWritesNothing) {
  TaskPostTuning_P2pFill fill(ncclFuncAllReduce);

  EXPECT_EQ(ncclInternalError, fill.Run());

  EXPECT_TRUE(fill.TaskUntouched());
}

// Only a raw that fails both guards discriminates their order: the peer check runs first.
TEST_F(TaskPostTuningMicrotest, FillP2pTaskFromRaw_BadPeerAndBadFunc_ReportsThePeerFirst) {
  TaskPostTuning_P2pFill fill(ncclFuncAllReduce, -1);

  EXPECT_EQ(ncclInvalidArgument, fill.Run());

  EXPECT_TRUE(fill.TaskUntouched());
}

struct TaskPostTuning_NetRegistrationLog {
  std::vector<struct ncclConnector*> conns;
  struct ncclComm* comm = nullptr;
  void* buff = nullptr;
  size_t bytes = 0;
  ncclCommCallbackQueue* cleanupQueue = nullptr;
};

struct TaskPostTuning_IpcRegistrationLog {
  struct ncclComm* comm = nullptr;
  void* buff = nullptr;
  size_t bytes = 0;
  int peer = kNoScheduledRank;
  ncclCommCallbackQueue* cleanupQueue = nullptr;
};

ncclRegisterP2pNetBufferFn TaskPostTuning_RecordNetRegistration(TaskPostTuning_NetRegistrationLog* log, int regFlag,
                                                                ncclResult_t result) {
  return [log, regFlag, result](struct ncclComm* comm, void* buff, size_t bytes, struct ncclConnector* conn,
                                int* regFlagOut, void** handle, ncclCommCallbackQueue* cleanupQueue) {
    log->conns.push_back(conn);
    log->comm = comm;
    log->buff = buff;
    log->bytes = bytes;
    log->cleanupQueue = cleanupQueue;
    *regFlagOut = regFlag;
    *handle = nullptr;
    return result;
  };
}

ncclRegisterP2pIpcBufferFn TaskPostTuning_RecordIpcRegistration(TaskPostTuning_IpcRegistrationLog* log,
                                                                ncclResult_t result) {
  return [log, result](struct ncclComm* comm, void* buff, size_t bytes, int peer, int* regFlagOut, void** regAddr,
                       ncclCommCallbackQueue* cleanupQueue) {
    log->comm = comm;
    log->buff = buff;
    log->bytes = bytes;
    log->peer = peer;
    log->cleanupQueue = cleanupQueue;
    *regFlagOut = kRegistrationGranted;
    *regAddr = nullptr;
    return result;
  };
}

class TaskPostTuning_P2pRegister {
 public:
  explicit TaskPostTuning_P2pRegister(bool isSendNotRecv = kIsSend)
    : isSendNotRecv_(isSendNotRecv), channels_(p2p_.Channels(isSendNotRecv)) {
    task_ = {};
    task_.func = isSendNotRecv ? ncclFuncSend : ncclFuncRecv;
    task_.root = kP2pPeer;
    task_.buff = buffer_;
    task_.bytes = kP2pBytes;
    task_.allowUB = true;
  }

  struct ncclComm* comm() { return p2p_.comm(); }
  struct ncclTaskP2p* task() { return &task_; }
  struct ncclConnector* conn(int part) { return p2p_.Conn(isSendNotRecv_, channels_[part], kP2pPeer); }
  int parts() const { return static_cast<int>(channels_.size()); }

  std::vector<struct ncclConnector*> AllConns() {
    std::vector<struct ncclConnector*> conns;
    for (int part = 0; part < parts(); part++) {
      conns.push_back(conn(part));
    }
    return conns;
  }

  void UseNetworkTransport() {
    // Pins the PXN gate off so it is not an accidental default; PXN-specific tests override it afterward.
    comm()->isAllNvlink = 0;
    for (int channelId = 0; channelId < kP2pChannels; channelId++) {
      for (int peer = 0; peer < kRanks; peer++) {
        struct ncclConnector* connector = p2p_.Conn(isSendNotRecv_, channelId, peer);
        connector->transportComm = isSendNotRecv_ ? &netTransport.send : &netTransport.recv;
        connector->proxyConn.sameProcess = kProxyInThisProcess;
        connector->conn.flags = NCCL_DIRECT_NIC;
      }
    }
  }

  void UseIpcTransport(int flags) {
    for (int part = 0; part < parts(); part++) {
      conn(part)->conn.flags = flags;
    }
  }

  ncclResult_t Run(int protocol = NCCL_PROTO_SIMPLE) {
    return postTuneP2pRegisterBuffer(p2p_.comm(), &task_, isSendNotRecv_, protocol);
  }

 private:
  TaskPostTuning_P2pScene p2p_;
  bool isSendNotRecv_;
  std::vector<int> channels_;
  struct ncclTaskP2p task_;
  char buffer_[kP2pBytes] = {};
};

// Owns the log and the hook so each net site is one line; log_ is declared first so it outlives the hook.
class TaskPostTuning_P2pNetRegister : public TaskPostTuning_P2pRegister {
 public:
  explicit TaskPostTuning_P2pNetRegister(bool isSendNotRecv = kIsSend, int regFlag = kRegistrationGranted,
                                         ncclResult_t result = ncclSuccess)
    : TaskPostTuning_P2pRegister(isSendNotRecv),
      hook_(g_ncclRegisterP2pNetBuffer, TaskPostTuning_RecordNetRegistration(&log_, regFlag, result)) {
    UseNetworkTransport();
  }

  const TaskPostTuning_NetRegistrationLog& log() const { return log_; }
  int calls() const { return hook_.calls; }

 private:
  TaskPostTuning_NetRegistrationLog log_;
  ScopedHook<ncclResult_t(struct ncclComm*, void*, size_t, struct ncclConnector*, int*, void**,
                          ncclCommCallbackQueue*)>
    hook_;
};

// The IPC sibling of TaskPostTuning_P2pNetRegister; log_ is declared first so it outlives the hook.
class TaskPostTuning_P2pIpcRegister : public TaskPostTuning_P2pRegister {
 public:
  explicit TaskPostTuning_P2pIpcRegister(int flags, ncclResult_t result = ncclSuccess)
    : hook_(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&log_, result)) {
    UseIpcTransport(flags);
  }

  const TaskPostTuning_IpcRegistrationLog& log() const { return log_; }
  int calls() const { return hook_.calls; }

 private:
  TaskPostTuning_IpcRegistrationLog log_;
  ScopedHook<ncclResult_t(struct ncclComm*, void*, size_t, int, int*, void**, ncclCommCallbackQueue*)> hook_;
};

// Untuned tasks carry NCCL_PROTO_UNDEF, so these protocol branches are reachable only by calling the seam directly.
TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_ProtocolIsNotSimple_RegistersNothing) {
  for (int protocol : {NCCL_PROTO_UNDEF, NCCL_PROTO_LL, NCCL_PROTO_LL128}) {
    TaskPostTuning_P2pNetRegister reg;

    EXPECT_EQ(ncclSuccess, reg.Run(protocol)) << "protocol " << protocol;

    EXPECT_EQ(0, reg.calls()) << "protocol " << protocol;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_TaskIsNotEligible_RegistersNothing) {
  const struct {
    const char* name;
    void (*apply)(struct ncclTaskP2p*);
  } kIneligible[] = {
    {"allowUB", [](struct ncclTaskP2p* task) { task->allowUB = false; }},
    {"bytes", [](struct ncclTaskP2p* task) { task->bytes = 0; }},
    {"buff", [](struct ncclTaskP2p* task) { task->buff = nullptr; }},
    {"self", [](struct ncclTaskP2p* task) { task->root = kP2pRank; }},
  };

  for (const auto& ineligible : kIneligible) {
    TaskPostTuning_P2pNetRegister reg;
    ineligible.apply(reg.task());

    EXPECT_EQ(ncclSuccess, reg.Run()) << ineligible.name;

    EXPECT_EQ(0, reg.calls()) << ineligible.name;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_DirectNicSendConnection_RegistersTheBufferOnEveryPartConnection) {
  TaskPostTuning_P2pNetRegister reg;

  ASSERT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(reg.parts(), reg.calls());
  EXPECT_EQ(reg.AllConns(), reg.log().conns);
  EXPECT_EQ(reg.comm(), reg.log().comm);
  EXPECT_EQ(reg.task()->buff, reg.log().buff);
  EXPECT_EQ(kP2pBytes, reg.log().bytes);
  EXPECT_EQ(&reg.comm()->planner.collCleanupQueue, reg.log().cleanupQueue);
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_DirectNicRecvConnection_RegistersOnTheRecvRoundsConnections) {
  TaskPostTuning_P2pNetRegister reg(kIsRecv);

  ASSERT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(reg.parts(), reg.calls());
  EXPECT_EQ(reg.AllConns(), reg.log().conns);
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_FirstPartDeclinesRegistration_LeavesTheRemainingPartsUnregistered) {
  TaskPostTuning_P2pNetRegister reg(kIsSend, kRegistrationDeclined);

  ASSERT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(1, reg.calls());
  EXPECT_EQ(std::vector<struct ncclConnector*>{reg.conn(0)}, reg.log().conns);
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_NetRegistrationFails_PropagatesTheFailure) {
  TaskPostTuning_P2pNetRegister reg(kIsSend, kRegistrationGranted, ncclSystemError);

  EXPECT_EQ(ncclSystemError, reg.Run());

  EXPECT_EQ(1, reg.calls());
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_NetworkConnectionWithoutDirectNic_RegistersNothing) {
  TaskPostTuning_P2pNetRegister reg;
  reg.conn(0)->conn.flags = NCCL_P2P_WRITE | NCCL_P2P_READ;
  TaskPostTuning_IpcRegistrationLog ipcLog;
  ScopedHook ipc(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&ipcLog, ncclSuccess));

  EXPECT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(0, reg.calls());
  EXPECT_EQ(0, ipc.calls);
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_NetworkProxyInAnotherProcess_RegistersNothing) {
  TaskPostTuning_P2pNetRegister reg;
  reg.conn(0)->proxyConn.sameProcess = kProxyInAnotherProcess;

  EXPECT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(0, reg.calls());
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_PxnCarriesTheTransfer_RegistersNothing) {
  TaskPostTuning_P2pNetRegister reg;
  reg.comm()->isAllNvlink = 1;
  reg.comm()->maxLocalRanks = kTwoLocalRanks;
  ScopedHook pxn(g_pxnDisable, [](struct ncclComm*) { return kPxnEnabled; });

  EXPECT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(0, reg.calls());
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_PxnCannotCarryTheTransfer_RegistersEveryPartConnection) {
  const struct {
    const char* missing;
    int pxnDisabled;
    int isAllNvlink;
    int maxLocalRanks;
  } kNoPxn[] = {
    {"pxn disabled", kPxnDisabled, 1, kTwoLocalRanks},
    {"no nvlink", kPxnEnabled, 0, kTwoLocalRanks},
    {"single local rank", kPxnEnabled, 1, kOneLocalRank},
  };

  for (const auto& testCase : kNoPxn) {
    TaskPostTuning_P2pNetRegister reg;
    reg.comm()->isAllNvlink = testCase.isAllNvlink;
    reg.comm()->maxLocalRanks = testCase.maxLocalRanks;
    const int pxnDisabled = testCase.pxnDisabled;
    ScopedHook pxn(g_pxnDisable, [pxnDisabled](struct ncclComm*) { return pxnDisabled; });

    ASSERT_EQ(ncclSuccess, reg.Run()) << testCase.missing;

    EXPECT_EQ(reg.parts(), reg.calls()) << testCase.missing;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_PeerToPeerConnection_RegistersTheBufferOnceForThatPeer) {
  for (int flags : {NCCL_P2P_WRITE, NCCL_P2P_READ, NCCL_P2P_WRITE | NCCL_P2P_READ}) {
    TaskPostTuning_P2pIpcRegister reg(flags);

    ASSERT_EQ(ncclSuccess, reg.Run()) << "flags " << flags;

    EXPECT_EQ(1, reg.calls()) << "flags " << flags;
    EXPECT_EQ(reg.comm(), reg.log().comm) << "flags " << flags;
    EXPECT_EQ(reg.task()->buff, reg.log().buff) << "flags " << flags;
    EXPECT_EQ(kP2pBytes, reg.log().bytes) << "flags " << flags;
    EXPECT_EQ(kP2pPeer, reg.log().peer) << "flags " << flags;
    EXPECT_EQ(&reg.comm()->planner.collCleanupQueue, reg.log().cleanupQueue) << "flags " << flags;
  }
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_ConnectionWithoutPeerToPeerAccess_RegistersNothing) {
  TaskPostTuning_P2pIpcRegister reg(kNoP2pAccess);

  EXPECT_EQ(ncclSuccess, reg.Run());

  EXPECT_EQ(0, reg.calls());
}

TEST_F(TaskPostTuningMicrotest, P2pRegisterBuffer_PeerToPeerRegistrationFails_PropagatesTheFailure) {
  TaskPostTuning_P2pIpcRegister reg(NCCL_P2P_WRITE, ncclInvalidUsage);

  EXPECT_EQ(ncclInvalidUsage, reg.Run());

  EXPECT_EQ(1, reg.calls());
}

class TaskPostTuning_P2pDrive {
 public:
  TaskPostTuning_P2pDrive() { ncclIntruQueueConstruct(&queue_); }

  struct ncclTaskTuningInfo* Add(ncclFunc_t func, int peer) {
    struct ncclTaskTuningInfo* tInfo = p2p_.scene()->NewTuningInfo(p2p_.scene()->NewSendRecv(func, peer));
    ncclIntruQueueEnqueue(&queue_, tInfo);
    return tInfo;
  }

  void MarkEveryChannelConnected() {
    for (int channelId = 0; channelId < kP2pChannels; channelId++) {
      for (int peer = 0; peer < kRanks; peer++) {
        p2p_.Send(channelId, peer)->hasSeen = kConnected;
        p2p_.Recv(channelId, peer)->hasSeen = kConnected;
      }
    }
  }

  std::vector<struct ncclTaskP2p*> Queued(int peer, bool isSendNotRecv) {
    struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next>* queue =
      isSendNotRecv ? &comm()->planner.peers[peer].sendQueue : &comm()->planner.peers[peer].recvQueue;
    std::vector<struct ncclTaskP2p*> tasks;
    for (struct ncclTaskP2p* task = ncclIntruQueueHead(queue); task != nullptr; task = task->next) {
      tasks.push_back(task);
    }
    return tasks;
  }

  TaskPostTuning_P2pScene* scene() { return &p2p_; }
  struct ncclComm* comm() { return p2p_.comm(); }
  ncclResult_t Run() { return postTuneP2pTasks(p2p_.comm(), &queue_); }

 private:
  TaskPostTuning_P2pScene p2p_;
  TaskTuningInfoQueue queue_;
};

// Owns the transport-setup hook so each drain site is one line, the way TaskPostTuning_P2pNetRegister owns its.
class TaskPostTuning_P2pSetupDrive : public TaskPostTuning_P2pDrive {
 public:
  explicit TaskPostTuning_P2pSetupDrive(ncclResult_t result = ncclSuccess)
    : hook_(g_ncclTransportP2pSetup,
            [result](struct ncclComm*, struct ncclTopoGraph*, int, bool*) { return result; }) {}

  int setupCalls() const { return hook_.calls; }

 private:
  ScopedHook<ncclResult_t(struct ncclComm*, struct ncclTopoGraph*, int, bool*)> hook_;
};

TEST_F(TaskPostTuningMicrotest, P2pTasks_EmptyQueue_ConnectsNothingAndEnqueuesNothing) {
  TaskPostTuning_P2pSetupDrive drive;

  EXPECT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(0, drive.setupCalls());
  EXPECT_EQ(0, drive.comm()->planner.nTasksP2p);
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_FreshPeers_ConnectsOnceThenEnqueuesEachTaskOnItsOwnPeerQueue) {
  TaskPostTuning_P2pDrive drive;
  struct ncclComm* seenComm = nullptr;
  int seenConnIndex = 0;
  ScopedHook setup(g_ncclTransportP2pSetup, [&](struct ncclComm* comm, struct ncclTopoGraph* graph, int connIndex,
                                                bool* needsProxy) {
    seenComm = comm;
    seenConnIndex = connIndex;
    EXPECT_EQ(nullptr, graph);
    EXPECT_EQ(nullptr, needsProxy);
    return ncclSuccess;
  });
  struct ncclTaskTuningInfo* firstSend = drive.Add(ncclFuncSend, kP2pPeer);
  struct ncclTaskTuningInfo* recv = drive.Add(ncclFuncRecv, kP2pPeer);
  struct ncclTaskTuningInfo* secondSend = drive.Add(ncclFuncSend, kP2pPeer);
  // The two sends are otherwise field-identical, so only a distinct size pins the tail-insertion order.
  firstSend->raw->sendRecv.bytes = kP2pBytes / 2;

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, setup.calls);
  EXPECT_EQ(drive.comm(), seenComm);
  EXPECT_EQ(kP2pSetupConnIndex, seenConnIndex);
  const std::vector<struct ncclTaskP2p*> sent = drive.Queued(kP2pPeer, kIsSend);
  const std::vector<struct ncclTaskP2p*> received = drive.Queued(kP2pPeer, kIsRecv);
  ASSERT_EQ(2u, sent.size());
  ASSERT_EQ(1u, received.size());
  EXPECT_EQ(ncclFuncSend, sent[0]->func);
  EXPECT_EQ(ncclFuncSend, sent[1]->func);
  EXPECT_EQ(ncclFuncRecv, received[0]->func);
  EXPECT_EQ(kP2pBytes / 2, sent[0]->bytes);
  EXPECT_EQ(kP2pBytes, sent[1]->bytes);
  EXPECT_EQ(3, drive.comm()->planner.nTasksP2p);
  EXPECT_EQ(2, drive.comm()->planner.nTasksP2pSend);
  EXPECT_EQ(1, drive.comm()->planner.nTasksP2pRecv);
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectSend(kP2pPeer), drive.scene()->Channels(kIsSend)));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectRecv(kP2pPeer), drive.scene()->Channels(kIsRecv)));
  EXPECT_EQ(nullptr, firstSend->raw);
  EXPECT_EQ(nullptr, recv->raw);
  EXPECT_EQ(nullptr, secondSend->raw);
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_SeparatePeers_ClaimTheirOwnSendChannelsAndQueues) {
  TaskPostTuning_P2pSetupDrive drive;
  const int kOtherPeer = 3;
  drive.Add(ncclFuncSend, kP2pPeer);
  drive.Add(ncclFuncSend, kOtherPeer);

  ASSERT_EQ(ncclSuccess, drive.Run());

  ASSERT_EQ(1u, drive.Queued(kP2pPeer, kIsSend).size());
  ASSERT_EQ(1u, drive.Queued(kOtherPeer, kIsSend).size());
  EXPECT_EQ(kP2pPeer, drive.Queued(kP2pPeer, kIsSend)[0]->root);
  EXPECT_EQ(kOtherPeer, drive.Queued(kOtherPeer, kIsSend)[0]->root);
  EXPECT_EQ(2, drive.comm()->planner.nTasksP2p);
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectSend(kP2pPeer), drive.scene()->Channels(kIsSend)));
  // Peer 3 rounds to its own disjoint channel pair, which one base derived for the whole queue would miss.
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(
    drive.scene()->connectSend(kOtherPeer),
    TaskPostTuning_SingleNodeChannels((kOtherPeer - kP2pRank + kRanks) % kRanks, kP2pChannelsPerPeer,
                                      kP2pChannels)));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectRecv(kP2pPeer), {}));
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectRecv(kOtherPeer), {}));
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_EveryChannelAlreadyConnected_SkipsTransportSetupAndStillEnqueues) {
  TaskPostTuning_P2pSetupDrive drive;
  drive.MarkEveryChannelConnected();
  drive.Add(ncclFuncSend, kP2pPeer);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(0, drive.setupCalls());
  EXPECT_EQ(1u, drive.Queued(kP2pPeer, kIsSend).size());
  EXPECT_EQ(1, drive.comm()->planner.nTasksP2p);
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_TransportSetupFails_PropagatesWithoutEnqueueingAnyTask) {
  TaskPostTuning_P2pSetupDrive drive(ncclSystemError);
  struct ncclTaskTuningInfo* tInfo = drive.Add(ncclFuncSend, kP2pPeer);

  EXPECT_EQ(ncclSystemError, drive.Run());

  EXPECT_EQ(1, drive.setupCalls());
  EXPECT_TRUE(drive.Queued(kP2pPeer, kIsSend).empty());
  EXPECT_EQ(0, drive.comm()->planner.nTasksP2p);
  EXPECT_NE(nullptr, tInfo->raw);
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_PeerOutsideTheCommunicator_RejectsTheGroupBeforeConnecting) {
  TaskPostTuning_P2pSetupDrive drive;
  drive.Add(ncclFuncSend, kP2pPeer);
  drive.Add(ncclFuncSend, kRanks);

  EXPECT_EQ(ncclInvalidArgument, drive.Run());

  EXPECT_EQ(0, drive.setupCalls());
  EXPECT_EQ(0, drive.comm()->planner.nTasksP2p);
  EXPECT_TRUE(drive.Queued(kP2pPeer, kIsSend).empty());
  // The rejection is not atomic: the earlier peer's preconnect is already committed to the comm.
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectSend(kP2pPeer),
                                            drive.scene()->Channels(kIsSend)));
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_LaterTaskIsMalformed_PropagatesAfterEnqueueingTheEarlierOne) {
  TaskPostTuning_P2pSetupDrive drive;
  drive.Add(ncclFuncSend, kP2pPeer);
  drive.Add(ncclFuncAllReduce, kP2pPeer);

  EXPECT_EQ(ncclInternalError, drive.Run());

  EXPECT_EQ(1u, drive.Queued(kP2pPeer, kIsSend).size());
  EXPECT_EQ(1, drive.comm()->planner.nTasksP2p);
  // The malformed raw is not a send, so the preconnect pass claimed its recv channels before the rejection.
  EXPECT_EQ(1, drive.setupCalls());
  EXPECT_TRUE(TaskPostTuning_MaskHasExactly(drive.scene()->connectRecv(kP2pPeer),
                                            drive.scene()->Channels(kIsRecv)));
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_UntunedTasks_CarryNoProtocolAndNeverReachBufferRegistration) {
  TaskPostTuning_P2pSetupDrive drive;
  TaskPostTuning_NetRegistrationLog netLog;
  TaskPostTuning_IpcRegistrationLog ipcLog;
  ScopedHook net(g_ncclRegisterP2pNetBuffer,
                 TaskPostTuning_RecordNetRegistration(&netLog, kRegistrationGranted, ncclSuccess));
  ScopedHook ipc(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&ipcLog, ncclSuccess));
  for (int channelId : drive.scene()->Channels(kIsSend)) {
    drive.scene()->Send(channelId, kP2pPeer)->conn.flags = NCCL_P2P_WRITE;
  }
  struct ncclTaskTuningInfo* tInfo = drive.Add(ncclFuncSend, kP2pPeer);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(NCCL_PROTO_UNDEF, tInfo->tuningOut.proto);
  EXPECT_EQ(0, net.calls);
  EXPECT_EQ(0, ipc.calls);
  EXPECT_EQ(1u, drive.Queued(kP2pPeer, kIsSend).size());
}

// Reaches postTuneP2pRegisterBuffer through the drain, so deleting that call turns it red.
TEST_F(TaskPostTuningMicrotest, P2pTasks_TunedToSimple_RegistersTheBufferForThePeer) {
  TaskPostTuning_P2pSetupDrive drive;
  TaskPostTuning_IpcRegistrationLog ipcLog;
  ScopedHook ipc(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&ipcLog, ncclSuccess));
  for (int channelId : drive.scene()->Channels(kIsSend)) {
    drive.scene()->Send(channelId, kP2pPeer)->conn.flags = NCCL_P2P_WRITE;
  }
  struct ncclTaskTuningInfo* tInfo = drive.Add(ncclFuncSend, kP2pPeer);
  tInfo->tuningOut.proto = NCCL_PROTO_SIMPLE;

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, ipc.calls);
  EXPECT_EQ(kP2pPeer, ipcLog.peer);
}

// Only the recv connectors carry the flag, so a drain hardcoding isSendNotRecv would register nothing.
TEST_F(TaskPostTuningMicrotest, P2pTasks_TunedRecvToSimple_RegistersOnTheRecvSideConnector) {
  TaskPostTuning_P2pSetupDrive drive;
  TaskPostTuning_IpcRegistrationLog ipcLog;
  ScopedHook ipc(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&ipcLog, ncclSuccess));
  for (int channelId : drive.scene()->Channels(kIsRecv)) {
    drive.scene()->Recv(channelId, kP2pPeer)->conn.flags = NCCL_P2P_WRITE;
  }
  struct ncclTaskTuningInfo* tInfo = drive.Add(ncclFuncRecv, kP2pPeer);
  tInfo->tuningOut.proto = NCCL_PROTO_SIMPLE;

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, ipc.calls);
  EXPECT_EQ(kP2pPeer, ipcLog.peer);
  EXPECT_EQ(1u, drive.Queued(kP2pPeer, kIsRecv).size());
}

TEST_F(TaskPostTuningMicrotest, P2pTasks_BufferRegistrationFails_PropagatesWithoutEnqueueingTheTask) {
  TaskPostTuning_P2pSetupDrive drive;
  TaskPostTuning_IpcRegistrationLog ipcLog;
  ScopedHook ipc(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&ipcLog, ncclSystemError));
  for (int channelId : drive.scene()->Channels(kIsSend)) {
    drive.scene()->Send(channelId, kP2pPeer)->conn.flags = NCCL_P2P_WRITE;
  }
  struct ncclTaskTuningInfo* tInfo = drive.Add(ncclFuncSend, kP2pPeer);
  tInfo->tuningOut.proto = NCCL_PROTO_SIMPLE;

  EXPECT_EQ(ncclSystemError, drive.Run());

  EXPECT_EQ(1, ipc.calls);
  EXPECT_EQ(0, drive.comm()->planner.nTasksP2p);
  EXPECT_TRUE(drive.Queued(kP2pPeer, kIsSend).empty());
}

// Proves registration runs per task, keyed by that task's own tuningOut.proto: hoisting the call out of the
// loop, or reusing the head task's proto for every task, would also register the untuned peer or skip peer 3.
TEST_F(TaskPostTuningMicrotest, P2pTasks_MixedTunedAndUntunedTasks_RegistersOnlyThePeerTunedToSimple) {
  TaskPostTuning_P2pSetupDrive drive;
  const int kOtherPeer = 3;
  TaskPostTuning_IpcRegistrationLog ipcLog;
  ScopedHook ipc(g_ncclRegisterP2pIpcBuffer, TaskPostTuning_RecordIpcRegistration(&ipcLog, ncclSuccess));
  for (int channelId : drive.scene()->Channels(kIsSend)) {
    drive.scene()->Send(channelId, kP2pPeer)->conn.flags = NCCL_P2P_WRITE;
  }
  drive.scene()->Send(4, kOtherPeer)->conn.flags = NCCL_P2P_WRITE;
  drive.Add(ncclFuncSend, kP2pPeer);
  struct ncclTaskTuningInfo* tuned = drive.Add(ncclFuncSend, kOtherPeer);
  tuned->tuningOut.proto = NCCL_PROTO_SIMPLE;

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, ipc.calls);
  EXPECT_EQ(kOtherPeer, ipcLog.peer);
  EXPECT_EQ(2, drive.comm()->planner.nTasksP2p);
}

constexpr int kNumRmaCtx = 4;
constexpr int kNumRmaSig = 6;
constexpr int kRmaCtx = 2;
constexpr int kRmaFirstCtx = 0;
constexpr int kRmaLastCtx = kNumRmaCtx - 1;
constexpr size_t kRmaChunkSize = 1ull << 30;
constexpr size_t kRmaChunkElements = kRmaChunkSize / sizeof(float);
constexpr int kRmaSigIdx = 3;
constexpr int kRmaPeer = 1;
constexpr int kPreexistingRmaTasks = 5;
constexpr int kNoSignalsConfigured = 0;
constexpr int kSupportedDriverVersion = 12050;
constexpr int kUnsupportedDriverVersion = 12049;
constexpr unsigned int kRejectedRmaFlags = 1u;
constexpr uintptr_t kRmaSrcWindowBase = 0x90000000ull;
constexpr size_t kRmaSrcWindowSize = 1ull << 20;
constexpr size_t kRmaSrcOffset = 0x400;
constexpr size_t kRmaPeerWindowSize = 1ull << 21;
constexpr size_t kRmaPeerWinOffset = 0x800;
constexpr size_t kRmaCount = 64;
constexpr int kRmaOpCount = 3;
constexpr int kNoOperationsWaitedFor = 0;

ncclWaitSignalDesc_t TaskPostTuning_WaitDesc(int peer, int sigIdx, int ctx) {
  ncclWaitSignalDesc_t desc = {};
  desc.opCnt = kRmaOpCount;
  desc.peer = peer;
  desc.sigIdx = sigIdx;
  desc.ctx = ctx;
  return desc;
}

// Every gate ahead of the func-specific checks is satisfied here, so a test only has to break one.
class TaskPostTuning_RmaScene {
 public:
  TaskPostTuning_RmaScene() : rmaQueues_(kNumRmaCtx) {
    struct ncclComm* comm = scene_.comm();
    comm->hostRmaSupport = true;
    comm->config.numRmaCtx = kNumRmaCtx;
    comm->config.numRmaSig = kNumRmaSig;
    comm->planner.nTasksRma = kPreexistingRmaTasks;
    comm->planner.rmaTaskQueues = rmaQueues_.data();
    for (int ctx = 0; ctx < kNumRmaCtx; ctx++) {
      ncclIntruQueueConstruct(&rmaQueues_[ctx]);
    }
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskRma);
    ncclCudaDriverVersionCache = kSupportedDriverVersion;
    ncclProfilerEventMask = kProfilerEventMask;
    peerShadow_.winHost = &peerWindow_;
    peerWindow_.size = kRmaPeerWindowSize;
    srcWindow_.userPtr = TaskPrep_Addr(kRmaSrcWindowBase);
    srcWindow_.size = kRmaSrcWindowSize;
    srcWindow_.winFlags = NCCL_WIN_COLL_SYMMETRIC;
    g_shadowPoolToHost = [this](struct ncclShadowPool*, void* devObj, void** outHostObj) {
      shadowRequest_ = devObj;
      *outHostObj = &peerShadow_;
      return ncclSuccess;
    };
    g_devrFindWindow = [this](struct ncclComm*, void const* ptr, struct ncclDevrWindow** window) {
      findWindowRequest_ = ptr;
      *window = &srcWindow_;
      return ncclSuccess;
    };
    g_rmaInitialized = [](struct ncclComm*) { return true; };
  }

  struct ncclComm* comm() { return scene_.comm(); }
  struct ncclDevrWindow* srcWindow() { return &srcWindow_; }
  struct ncclDevrWindow* peerWindow() { return &peerWindow_; }
  const void* shadowRequest() const { return shadowRequest_; }
  const void* findWindowRequest() const { return findWindowRequest_; }

  struct ncclRawTaskRma PutSignal() {
    struct ncclRawTaskRma raw = {};
    raw.func = ncclFuncPutSignal;
    raw.rmaOp.putSignal.localbuff = TaskPrep_Addr(kRmaSrcWindowBase + kRmaSrcOffset);
    raw.rmaOp.putSignal.count = kRmaCount;
    raw.rmaOp.putSignal.datatype = ncclFloat32;
    raw.rmaOp.putSignal.peer = kRmaPeer;
    raw.rmaOp.putSignal.peerWin = &peerHandle_;
    raw.rmaOp.putSignal.peerWinOffset = kRmaPeerWinOffset;
    raw.rmaOp.putSignal.sigIdx = kRmaSigIdx;
    raw.rmaOp.putSignal.ctx = kRmaCtx;
    return raw;
  }

  struct ncclRawTaskRma Signal() {
    struct ncclRawTaskRma raw = {};
    raw.func = ncclFuncSignal;
    raw.rmaOp.signal.peer = kRmaPeer;
    raw.rmaOp.signal.sigIdx = kRmaSigIdx;
    raw.rmaOp.signal.ctx = kRmaCtx;
    return raw;
  }

  struct ncclRawTaskRma WaitSignal(std::vector<ncclWaitSignalDesc_t>* descs) {
    struct ncclRawTaskRma raw = {};
    raw.func = ncclFuncWaitSignal;
    raw.rmaOp.waitSignal.nDesc = static_cast<int>(descs->size());
    raw.rmaOp.waitSignal.signalDescs = descs->data();
    return raw;
  }

  ncclResult_t Run(const struct ncclRawTaskRma& raw) { return postTuneRmaTaskAppend(comm(), &raw); }

  std::vector<struct ncclTaskRma*> Tasks(int ctx) {
    std::vector<struct ncclTaskRma*> tasks;
    for (struct ncclTaskRma* task = ncclIntruQueueHead(&rmaQueues_[ctx]); task != nullptr; task = task->next) {
      tasks.push_back(task);
    }
    return tasks;
  }

  TaskTuningInfoQueue* TuningQueue() { return &tuningQueue_; }

  struct ncclTaskTuningInfo* EnqueueForDrain(const struct ncclRawTaskRma& raw) {
    struct ncclRawTask* rawTask = scene_.NewRaw(ncclTaskKindRma);
    rawTask->rma = raw;
    struct ncclTaskTuningInfo* tInfo = scene_.NewTuningInfo(rawTask);
    ncclIntruQueueEnqueue(&tuningQueue_, tInfo);
    return tInfo;
  }

  int AppendedTaskCount() { return comm()->planner.nTasksRma - kPreexistingRmaTasks; }

 private:
  TaskPrepScene scene_;
  std::vector<ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next>> rmaQueues_;
  TaskTuningInfoQueue tuningQueue_ = {};
  struct ncclWindow_vidmem peerHandle_ = {};
  struct ncclWindow_vidmem peerShadow_ = {};
  struct ncclDevrWindow peerWindow_ = {};
  struct ncclDevrWindow srcWindow_ = {};
  const void* shadowRequest_ = nullptr;
  const void* findWindowRequest_ = nullptr;
};

::testing::AssertionResult TaskPostTuning_NoRmaTasksAppended(TaskPostTuning_RmaScene* rma) {
  if (rma->AppendedTaskCount() != 0) {
    return ::testing::AssertionFailure() << "planner.nTasksRma moved by " << rma->AppendedTaskCount();
  }
  for (int ctx = 0; ctx < kNumRmaCtx; ctx++) {
    if (!rma->Tasks(ctx).empty()) {
      return ::testing::AssertionFailure() << "rmaTaskQueues[" << ctx << "] holds " << rma->Tasks(ctx).size();
    }
  }
  return ::testing::AssertionSuccess();
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_FuncIsNotAnRmaOp_ReportsAnInternalErrorBeforeAnyCommCheck) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->hostRmaSupport = false;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.func = ncclFuncAllReduce;

  EXPECT_EQ(ncclInternalError, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_HostRmaUnsupported_RejectsEveryRmaFuncAndAppendsNothing) {
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  for (int func = 0; func < 3; func++) {
    TaskPostTuning_RmaScene rma;
    rma.comm()->hostRmaSupport = false;
    const struct ncclRawTaskRma raw =
      func == 0 ? rma.PutSignal() : (func == 1 ? rma.Signal() : rma.WaitSignal(&descs));

    EXPECT_EQ(ncclInvalidArgument, rma.Run(raw)) << "func index " << func;
    EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma)) << "func index " << func;
  }
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_DriverBelowTheRmaMinimum_IsIgnoredOnHip) {
  // The CUDA 12.5 driver gate is HIP-elided in postTuneRmaTaskAppend, and this
  // binary always defines __HIP_PLATFORM_AMD__, so a too-old cache must not reject.
  TaskPostTuning_RmaScene rma;
  ncclCudaDriverVersionCache = kUnsupportedDriverVersion;

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalIndexBelowZero_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.sigIdx = -1;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalIndexAtTheConfiguredCount_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.sigIdx = kNumRmaSig;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalIndexAtTheTopOfTheRange_IsAccepted) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.sigIdx = kNumRmaSig - 1;

  EXPECT_EQ(ncclSuccess, rma.Run(raw));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_ContextBelowZero_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.ctx = -1;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_ContextAtTheConfiguredCount_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.ctx = kNumRmaCtx;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// Signal() and PutSignal() otherwise always use kRmaCtx, so a predicate narrowed to
// ctx >= numRmaCtx - 1 would still leave the reject tests above green.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_ContextAtTheTopOfTheRange_IsAccepted) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.ctx = kRmaLastCtx;

  EXPECT_EQ(ncclSuccess, rma.Run(raw));
  EXPECT_EQ(1, rma.AppendedTaskCount());
  ASSERT_EQ(1u, rma.Tasks(kRmaLastCtx).size());
  EXPECT_EQ(kRmaLastCtx, rma.Tasks(kRmaLastCtx)[0]->ctx);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_NoSignalsConfigured_RejectsWaitSignalOnItsImplicitIndex) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->config.numRmaSig = kNoSignalsConfigured;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, 0, kRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalCarriesFlags_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.flags = kRejectedRmaFlags;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalCarriesFlags_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.flags = kRejectedRmaFlags;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalOverlappingAFlagBearingUnion_IgnoresTheFlags) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.flags = kRejectedRmaFlags;
  raw.func = ncclFuncWaitSignal;
  raw.rmaOp.waitSignal.nDesc = static_cast<int>(descs.size());
  raw.rmaOp.waitSignal.signalDescs = descs.data();

  EXPECT_EQ(ncclSuccess, rma.Run(raw));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalBeforeRmaInit_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  ScopedHook initialized(g_rmaInitialized, [](struct ncclComm*) { return false; });

  EXPECT_EQ(ncclInvalidUsage, rma.Run(rma.Signal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalBeforeRmaInit_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  ScopedHook initialized(g_rmaInitialized, [](struct ncclComm*) { return false; });

  EXPECT_EQ(ncclInvalidUsage, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalBeforeRmaInit_IsAcceptedBecauseItsWindowTriggersInit) {
  TaskPostTuning_RmaScene rma;
  ScopedHook initialized(g_rmaInitialized, [](struct ncclComm*) { return false; });

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalAfterRmaInit_AsksThisCommWhetherRmaIsInitialized) {
  TaskPostTuning_RmaScene rma;
  struct ncclComm* asked = nullptr;
  ScopedHook initialized(g_rmaInitialized, [&](struct ncclComm* comm) {
    asked = comm;
    return true;
  });

  ASSERT_EQ(ncclSuccess, rma.Run(rma.Signal()));

  EXPECT_EQ(1, initialized.calls);
  EXPECT_EQ(rma.comm(), asked);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalPeerWindowIsNull_RejectsItWithoutResolvingAShadow) {
  TaskPostTuning_RmaScene rma;
  ScopedHook shadow(g_shadowPoolToHost, [](struct ncclShadowPool*, void*, void**) { return ncclSuccess; });
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.peerWin = nullptr;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_EQ(0, shadow.calls);
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalShadowLookupFails_PropagatesTheFailure) {
  TaskPostTuning_RmaScene rma;
  ScopedHook shadow(g_shadowPoolToHost, [](struct ncclShadowPool*, void*, void**) { return ncclSystemError; });

  EXPECT_EQ(ncclSystemError, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalSourceBufferIsNull_RejectsItWithoutSearchingForAWindow) {
  TaskPostTuning_RmaScene rma;
  ScopedHook find(g_devrFindWindow, [](struct ncclComm*, void const*, struct ncclDevrWindow** window) {
    *window = nullptr;
    return ncclSuccess;
  });
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.localbuff = nullptr;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_EQ(0, find.calls);
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalWindowSearchFails_PropagatesTheFailure) {
  TaskPostTuning_RmaScene rma;
  ScopedHook find(g_devrFindWindow, [](struct ncclComm*, void const*, struct ncclDevrWindow** window) {
    *window = nullptr;
    return ncclSystemError;
  });

  EXPECT_EQ(ncclSystemError, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalSourceIsOutsideEveryWindow_RejectsTheTask) {
  TaskPostTuning_RmaScene rma;
  ScopedHook find(g_devrFindWindow, [](struct ncclComm*, void const*, struct ncclDevrWindow** window) {
    *window = nullptr;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalAccepted_ResolvesThePeerHandleAndTheSourceBufferItWasGiven) {
  TaskPostTuning_RmaScene rma;
  const struct ncclRawTaskRma raw = rma.PutSignal();

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  EXPECT_EQ(raw.rmaOp.putSignal.peerWin, rma.shadowRequest());
  EXPECT_EQ(raw.rmaOp.putSignal.localbuff, rma.findWindowRequest());
}

// The task counter alone cannot tell a right field assignment from a wrong one, so read the task back.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalAccepted_FilesTheRequestedFieldsOnItsOwnContextQueue) {
  TaskPostTuning_RmaScene rma;

  ASSERT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  const struct ncclTaskRma& task = *rma.Tasks(kRmaCtx)[0];
  EXPECT_EQ(ncclFuncPutSignal, task.func);
  EXPECT_EQ(kRmaCtx, task.ctx);
  EXPECT_EQ(kRmaSigIdx, task.signalIdx);
  EXPECT_EQ(kRmaPeer, task.peer);
  EXPECT_EQ(kRmaCount, task.count);
  EXPECT_EQ(kRmaCount * sizeof(float), task.bytes);
  EXPECT_EQ(ncclFloat32, task.datatype);
  EXPECT_EQ(NCCL_SIGNAL, task.signalMode);
  EXPECT_EQ(kRmaPeerWinOffset, task.peerWinOffset);
  EXPECT_EQ(TaskPrep_Addr(kRmaSrcWindowBase + kRmaSrcOffset), task.srcBuff);
  EXPECT_EQ(kRmaSrcOffset, task.srcWinOffset);
  EXPECT_EQ(rma.srcWindow(), task.srcWinHost);
  EXPECT_EQ(rma.peerWindow(), task.peerWinHost);
  EXPECT_EQ(kProfilerEventMask, task.eActivationMask);
  for (int ctx = 0; ctx < kNumRmaCtx; ctx++) {
    EXPECT_EQ(ctx == kRmaCtx ? 1u : 0u, rma.Tasks(ctx).size()) << "ctx " << ctx;
  }
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// 64 floats keep numChunks at 1, so only a count past the 1GB chunk size reaches the splitting block.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalPastTheChunkSize_SplitsWithTheSignalOnTheLastChunkOnly) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.count = kRmaChunkElements + kRmaCount;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  const std::vector<struct ncclTaskRma*> tasks = rma.Tasks(kRmaCtx);
  ASSERT_EQ(2u, tasks.size());
  EXPECT_EQ(kRmaChunkSize, tasks[0]->bytes);
  EXPECT_EQ(kRmaChunkElements, tasks[0]->count);
  EXPECT_EQ(kRmaPeerWinOffset, tasks[0]->peerWinOffset);
  EXPECT_EQ(NCCL_SIGNAL_NONE, tasks[0]->signalMode);
  EXPECT_EQ(kRmaCount * sizeof(float), tasks[1]->bytes);
  EXPECT_EQ(kRmaCount, tasks[1]->count);
  EXPECT_EQ(kRmaPeerWinOffset + kRmaChunkSize, tasks[1]->peerWinOffset);
  EXPECT_EQ(NCCL_SIGNAL, tasks[1]->signalMode);
  EXPECT_EQ(2, rma.AppendedTaskCount());
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this red.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalSourceWindowIsMultiSegment_CurrentlyRejectsTheTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclDevrWindow* src = rma.srcWindow();
  ScopedHook multi(g_devrWindowIsMultiSegment,
                   [src](struct ncclDevrWindow* window) { return window == src; });

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this green.
TEST_F(TaskPostTuningMicrotest, DISABLED_RmaTaskAppend_PutSignalSourceWindowIsMultiSegmentOnANonSymmetricComm_IgnoresIt) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->symmetricSupport = 0;
  struct ncclDevrWindow* src = rma.srcWindow();
  ScopedHook multi(g_devrWindowIsMultiSegment,
                   [src](struct ncclDevrWindow* window) { return window == src; });

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this red.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalPeerWindowIsMultiSegment_CurrentlyRejectsTheTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclDevrWindow* peer = rma.peerWindow();
  ScopedHook multi(g_devrWindowIsMultiSegment,
                   [peer](struct ncclDevrWindow* window) { return window == peer; });

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this green.
TEST_F(TaskPostTuningMicrotest, DISABLED_RmaTaskAppend_PutSignalPeerWindowIsMultiSegmentOnANonSymmetricComm_IgnoresIt) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->symmetricSupport = 0;
  struct ncclDevrWindow* peer = rma.peerWindow();
  ScopedHook multi(g_devrWindowIsMultiSegment,
                   [peer](struct ncclDevrWindow* window) { return window == peer; });

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this red.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalSourceWindowHasAHostBackedSegment_CurrentlyRejectsTheTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclDevrWindow* src = rma.srcWindow();
  ScopedHook sysmem(g_devrWindowHasSysmemSegment,
                    [src](struct ncclDevrWindow* window) { return window == src; });

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this green.
TEST_F(TaskPostTuningMicrotest,
       DISABLED_RmaTaskAppend_PutSignalSourceWindowHasAHostBackedSegmentOnANonSymmetricComm_IgnoresIt) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->symmetricSupport = 0;
  struct ncclDevrWindow* src = rma.srcWindow();
  ScopedHook sysmem(g_devrWindowHasSysmemSegment,
                    [src](struct ncclDevrWindow* window) { return window == src; });

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this red.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalPeerWindowHasAHostBackedSegment_CurrentlyRejectsTheTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclDevrWindow* peer = rma.peerWindow();
  ScopedHook sysmem(g_devrWindowHasSysmemSegment,
                    [peer](struct ncclDevrWindow* window) { return window == peer; });

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this green.
TEST_F(TaskPostTuningMicrotest,
       DISABLED_RmaTaskAppend_PutSignalPeerWindowHasAHostBackedSegmentOnANonSymmetricComm_IgnoresIt) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->symmetricSupport = 0;
  struct ncclDevrWindow* peer = rma.peerWindow();
  ScopedHook sysmem(g_devrWindowHasSysmemSegment,
                    [peer](struct ncclDevrWindow* window) { return window == peer; });

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this red.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalSourceWindowWithoutTheSymmetricFlag_CurrentlyRejectsIt) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->symmetricSupport = 0;
  rma.srcWindow()->winFlags = 0;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.PutSignal()));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// The legacy twin gates this reject on comm->symmetricSupport; the scene leaves it 0, so restoring that
// gate here turns this green.
TEST_F(TaskPostTuningMicrotest, DISABLED_RmaTaskAppend_PutSignalSourceWindowOnANonSymmetricComm_IgnoresTheFlag) {
  TaskPostTuning_RmaScene rma;
  rma.comm()->symmetricSupport = 0;
  rma.srcWindow()->winFlags = 0;

  EXPECT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// enqueue.cc:4000 bounds-checks peerWinOffset against the peer window size; the rearch copy drops that
// check, so adding it turns this red.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalPeerOffsetPastTheWindowEnd_CurrentlyAppendsTheTaskAnyway) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.peerWinOffset = kRmaPeerWindowSize;

  EXPECT_EQ(ncclSuccess, rma.Run(raw));
  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  EXPECT_EQ(kRmaPeerWindowSize, rma.Tasks(kRmaCtx)[0]->peerWinOffset);
}

// enqueue.cc:4000 bounds-checks peerWinOffset against the peer window size; the rearch copy drops that
// check, so adding it turns this green.
TEST_F(TaskPostTuningMicrotest, DISABLED_RmaTaskAppend_PutSignalPeerOffsetPastTheWindowEnd_RejectsTheTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.peerWinOffset = kRmaPeerWindowSize;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalWithoutADescriptorArray_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  struct ncclRawTaskRma raw = rma.WaitSignal(&descs);
  raw.rmaOp.waitSignal.signalDescs = nullptr;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalWithZeroDescriptors_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  struct ncclRawTaskRma raw = rma.WaitSignal(&descs);
  raw.rmaOp.waitSignal.nDesc = 0;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(raw));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorWaitsForNoOperation_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  descs[0].opCnt = kNoOperationsWaitedFor;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// opCnt <= 0 covers both arms; the sibling above only drives the == 0 half.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorOpCountBelowZero_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};
  descs[0].opCnt = -1;

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// Both edges of the context range carry a descriptor, so a scan that clips either end loses a task.
// The last context also carries a second descriptor, reaching k == 1 in the grouping loop so a swap of
// nsignals/signalIdxs, or an npeers taken from nDesc instead of the per-context count, would show.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorsWaitForOneOperationOnTheEdgeContexts_AreAccepted) {
  TaskPostTuning_RmaScene rma;
  const int kSecondPeer = 3;
  const int kSecondSigIdx = 1;
  const int kSecondOpCount = 7;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaFirstCtx),
                                             TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaLastCtx),
                                             TaskPostTuning_WaitDesc(kSecondPeer, kSecondSigIdx, kRmaLastCtx)};
  descs[0].opCnt = 1;
  descs[1].opCnt = 1;
  descs[2].opCnt = kSecondOpCount;

  EXPECT_EQ(ncclSuccess, rma.Run(rma.WaitSignal(&descs)));
  for (int ctx = 0; ctx < kNumRmaCtx; ctx++) {
    EXPECT_EQ(ctx == kRmaFirstCtx || ctx == kRmaLastCtx ? 1u : 0u, rma.Tasks(ctx).size()) << "ctx " << ctx;
  }
  const struct ncclTaskRma& lastCtxTask = *rma.Tasks(kRmaLastCtx)[0];
  ASSERT_EQ(2, lastCtxTask.npeers);
  EXPECT_EQ(kRmaPeer, lastCtxTask.peers[0]);
  EXPECT_EQ(kSecondPeer, lastCtxTask.peers[1]);
  EXPECT_EQ(1, lastCtxTask.nsignals[0]);
  EXPECT_EQ(kSecondOpCount, lastCtxTask.nsignals[1]);
  EXPECT_EQ(kRmaSigIdx, lastCtxTask.signalIdxs[0]);
  EXPECT_EQ(kSecondSigIdx, lastCtxTask.signalIdxs[1]);
  EXPECT_EQ(2, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorContextBelowZero_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, -1)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorContextAtTheConfiguredCount_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kNumRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorPeerBelowZero_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(-1, kRmaSigIdx, kRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorPeerAtTheRankCount_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(rma.comm()->nRanks, kRmaSigIdx, kRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorSignalIndexBelowZero_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, -1, kRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorSignalIndexAtTheCount_RejectsTheTaskAndAppendsNothing) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kNumRmaSig, kRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalLaterDescriptorIsInvalid_RejectsTheWholeTask) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx),
                                             TaskPostTuning_WaitDesc(kRmaPeer, kNumRmaSig, kRmaCtx)};

  EXPECT_EQ(ncclInvalidArgument, rma.Run(rma.WaitSignal(&descs)));
  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}


constexpr size_t kRmaNoChunkOffset = 0;
constexpr size_t kRmaTailBytes = sizeof(float);
constexpr int kRmaOtherCtx = 1;
constexpr int kRmaOtherPeer = 3;
constexpr int kRmaOtherSigIdx = 1;
constexpr int kRmaOtherOpCount = 7;
constexpr int kNoSignalIndex = 0;
constexpr int kNoPeer = 0;

void TaskPostTuning_ExpectPutChunk(TaskPostTuning_RmaScene* rma, const struct ncclTaskRma& task,
                                   ncclDataType_t datatype, size_t chunkOffset, size_t chunkBytes,
                                   ncclSignalMode_t signalMode) {
  SCOPED_TRACE(chunkOffset);
  EXPECT_EQ(ncclFuncPutSignal, task.func);
  EXPECT_EQ(TaskPrep_Addr(kRmaSrcWindowBase + kRmaSrcOffset + chunkOffset), task.srcBuff);
  EXPECT_EQ(kRmaSrcOffset + chunkOffset, task.srcWinOffset);
  EXPECT_EQ(rma->srcWindow(), task.srcWinHost);
  EXPECT_EQ(chunkBytes, task.bytes);
  EXPECT_EQ(chunkBytes / ncclTypeSize(datatype), task.count);
  EXPECT_EQ(datatype, task.datatype);
  EXPECT_EQ(kRmaCtx, task.ctx);
  EXPECT_EQ(kRmaSigIdx, task.signalIdx);
  EXPECT_EQ(kRmaPeer, task.peer);
  EXPECT_EQ(kRmaPeerWinOffset + chunkOffset, task.peerWinOffset);
  EXPECT_EQ(rma->peerWindow(), task.peerWinHost);
  EXPECT_EQ(signalMode, task.signalMode);
  EXPECT_EQ(nullptr, task.peers);
  EXPECT_EQ(nullptr, task.nsignals);
  EXPECT_EQ(nullptr, task.signalIdxs);
  EXPECT_EQ(0, task.npeers);
  EXPECT_EQ(kProfilerEventMask, task.eActivationMask);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalBelowTheChunkSize_MaterializesOneSignallingTaskFromTheRaw) {
  TaskPostTuning_RmaScene rma;

  ASSERT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  TaskPostTuning_ExpectPutChunk(&rma, *rma.Tasks(kRmaCtx)[0], ncclFloat32, kRmaNoChunkOffset,
                                kRmaCount * sizeof(float), NCCL_SIGNAL);
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalOfAWiderDatatype_ScalesTheByteCountAndRecoversTheElementCount) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.datatype = ncclFloat64;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  EXPECT_EQ(kRmaCount * sizeof(double), rma.Tasks(kRmaCtx)[0]->bytes);
  EXPECT_EQ(kRmaCount, rma.Tasks(kRmaCtx)[0]->count);
  EXPECT_EQ(ncclFloat64, rma.Tasks(kRmaCtx)[0]->datatype);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalWithoutAnyData_StillEmitsOneSignallingTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.count = 0;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  EXPECT_EQ(0u, rma.Tasks(kRmaCtx)[0]->bytes);
  EXPECT_EQ(0u, rma.Tasks(kRmaCtx)[0]->count);
  EXPECT_EQ(NCCL_SIGNAL, rma.Tasks(kRmaCtx)[0]->signalMode);
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalExactlyAtTheChunkSize_StaysASingleSignallingTask) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.count = kRmaChunkElements;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  TaskPostTuning_ExpectPutChunk(&rma, *rma.Tasks(kRmaCtx)[0], ncclFloat32, kRmaNoChunkOffset, kRmaChunkSize,
                                NCCL_SIGNAL);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalOneElementPastTheChunkSize_SplitsWithTheSignalOnTheLastChunk) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.count = kRmaChunkElements + 1;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  const std::vector<struct ncclTaskRma*> tasks = rma.Tasks(kRmaCtx);
  ASSERT_EQ(2u, tasks.size());
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[0], ncclFloat32, kRmaNoChunkOffset, kRmaChunkSize, NCCL_SIGNAL_NONE);
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[1], ncclFloat32, kRmaChunkSize, kRmaTailBytes, NCCL_SIGNAL);
  EXPECT_EQ(2, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalAtTwiceTheChunkSize_SplitsIntoTwoFullChunks) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.count = 2 * kRmaChunkElements;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  const std::vector<struct ncclTaskRma*> tasks = rma.Tasks(kRmaCtx);
  ASSERT_EQ(2u, tasks.size());
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[0], ncclFloat32, kRmaNoChunkOffset, kRmaChunkSize, NCCL_SIGNAL_NONE);
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[1], ncclFloat32, kRmaChunkSize, kRmaChunkSize, NCCL_SIGNAL);
}

// Two chunks never use the chunk index as a multiplier; only a third chunk separates chunkIdx * chunkSize
// from a constant stride.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalPastTwiceTheChunkSize_OffsetsEachChunkByItsOwnIndex) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.PutSignal();
  raw.rmaOp.putSignal.count = 2 * kRmaChunkElements + 1;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  const std::vector<struct ncclTaskRma*> tasks = rma.Tasks(kRmaCtx);
  ASSERT_EQ(3u, tasks.size());
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[0], ncclFloat32, kRmaNoChunkOffset, kRmaChunkSize, NCCL_SIGNAL_NONE);
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[1], ncclFloat32, kRmaChunkSize, kRmaChunkSize, NCCL_SIGNAL_NONE);
  TaskPostTuning_ExpectPutChunk(&rma, *tasks[2], ncclFloat32, 2 * kRmaChunkSize, kRmaTailBytes, NCCL_SIGNAL);
  EXPECT_EQ(3, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_Signal_MaterializesOneZeroByteTaskWithoutAnyWindow) {
  TaskPostTuning_RmaScene rma;

  ASSERT_EQ(ncclSuccess, rma.Run(rma.Signal()));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  const struct ncclTaskRma& task = *rma.Tasks(kRmaCtx)[0];
  EXPECT_EQ(ncclFuncSignal, task.func);
  EXPECT_EQ(kRmaCtx, task.ctx);
  EXPECT_EQ(kRmaPeer, task.peer);
  EXPECT_EQ(kRmaSigIdx, task.signalIdx);
  EXPECT_EQ(NCCL_SIGNAL, task.signalMode);
  EXPECT_EQ(0u, task.bytes);
  EXPECT_EQ(0u, task.count);
  EXPECT_EQ(nullptr, task.srcBuff);
  EXPECT_EQ(nullptr, task.srcWinHost);
  EXPECT_EQ(nullptr, task.peerWinHost);
  EXPECT_EQ(kProfilerEventMask, task.eActivationMask);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_SignalOnAnotherContext_QueuesOnThatContextsQueueOnly) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma raw = rma.Signal();
  raw.rmaOp.signal.ctx = kRmaOtherCtx;

  ASSERT_EQ(ncclSuccess, rma.Run(raw));

  EXPECT_TRUE(rma.Tasks(kRmaCtx).empty());
  ASSERT_EQ(1u, rma.Tasks(kRmaOtherCtx).size());
  EXPECT_EQ(kRmaOtherCtx, rma.Tasks(kRmaOtherCtx)[0]->ctx);
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_PutSignalThenSignalOnOneContext_QueueInAppendOrder) {
  TaskPostTuning_RmaScene rma;

  ASSERT_EQ(ncclSuccess, rma.Run(rma.PutSignal()));
  ASSERT_EQ(ncclSuccess, rma.Run(rma.Signal()));

  const std::vector<struct ncclTaskRma*> tasks = rma.Tasks(kRmaCtx);
  ASSERT_EQ(2u, tasks.size());
  EXPECT_EQ(ncclFuncPutSignal, tasks[0]->func);
  EXPECT_EQ(ncclFuncSignal, tasks[1]->func);
}

// kRmaPeer equals kRmaCtx, so this descriptor names a different peer: filing by the wrong field must show.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalOneDescriptor_MaterializesOneTaskOnThatDescriptorsContext) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaOtherPeer, kRmaSigIdx, kRmaCtx)};

  ASSERT_EQ(ncclSuccess, rma.Run(rma.WaitSignal(&descs)));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  const struct ncclTaskRma& task = *rma.Tasks(kRmaCtx)[0];
  EXPECT_EQ(ncclFuncWaitSignal, task.func);
  EXPECT_EQ(kRmaCtx, task.ctx);
  EXPECT_EQ(NCCL_SIGNAL, task.signalMode);
  EXPECT_EQ(kNoSignalIndex, task.signalIdx);
  EXPECT_EQ(kNoPeer, task.peer);
  EXPECT_EQ(0u, task.count);
  EXPECT_EQ(0u, task.bytes);
  EXPECT_EQ(nullptr, task.srcBuff);
  EXPECT_EQ(nullptr, task.srcWinHost);
  EXPECT_EQ(nullptr, task.peerWinHost);
  ASSERT_EQ(1, task.npeers);
  EXPECT_EQ(kRmaOtherPeer, task.peers[0]);
  EXPECT_EQ(kRmaOpCount, task.nsignals[0]);
  EXPECT_EQ(kRmaSigIdx, task.signalIdxs[0]);
  EXPECT_EQ(kProfilerEventMask, task.eActivationMask);
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorsSharingAContext_CollapseIntoOneTaskInOrder) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx),
                                             TaskPostTuning_WaitDesc(kRmaOtherPeer, kRmaOtherSigIdx, kRmaCtx)};
  descs[1].opCnt = kRmaOtherOpCount;

  ASSERT_EQ(ncclSuccess, rma.Run(rma.WaitSignal(&descs)));

  ASSERT_EQ(1u, rma.Tasks(kRmaCtx).size());
  const struct ncclTaskRma& task = *rma.Tasks(kRmaCtx)[0];
  ASSERT_EQ(2, task.npeers);
  EXPECT_EQ(kRmaPeer, task.peers[0]);
  EXPECT_EQ(kRmaOtherPeer, task.peers[1]);
  EXPECT_EQ(kRmaOpCount, task.nsignals[0]);
  EXPECT_EQ(kRmaOtherOpCount, task.nsignals[1]);
  EXPECT_EQ(kRmaSigIdx, task.signalIdxs[0]);
  EXPECT_EQ(kRmaOtherSigIdx, task.signalIdxs[1]);
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

// The two descriptors sit on the edges of the context range, so the contexts in between stay descriptor-free.
TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalDescriptorsAcrossContexts_EmitOneTaskPerContextQueue) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaFirstCtx),
                                             TaskPostTuning_WaitDesc(kRmaOtherPeer, kRmaOtherSigIdx, kRmaLastCtx)};

  ASSERT_EQ(ncclSuccess, rma.Run(rma.WaitSignal(&descs)));

  ASSERT_EQ(1u, rma.Tasks(kRmaFirstCtx).size());
  ASSERT_EQ(1u, rma.Tasks(kRmaLastCtx).size());
  ASSERT_EQ(1, rma.Tasks(kRmaFirstCtx)[0]->npeers);
  ASSERT_EQ(1, rma.Tasks(kRmaLastCtx)[0]->npeers);
  EXPECT_EQ(kRmaPeer, rma.Tasks(kRmaFirstCtx)[0]->peers[0]);
  EXPECT_EQ(kRmaOtherPeer, rma.Tasks(kRmaLastCtx)[0]->peers[0]);
  EXPECT_TRUE(rma.Tasks(kRmaOtherCtx).empty());
  EXPECT_TRUE(rma.Tasks(kRmaCtx).empty());
  EXPECT_EQ(2, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTaskAppend_WaitSignalContextsWithoutADescriptor_GetNoTaskAtAll) {
  TaskPostTuning_RmaScene rma;
  std::vector<ncclWaitSignalDesc_t> descs = {TaskPostTuning_WaitDesc(kRmaPeer, kRmaSigIdx, kRmaCtx)};

  ASSERT_EQ(ncclSuccess, rma.Run(rma.WaitSignal(&descs)));

  for (int ctx = 0; ctx < kNumRmaCtx; ctx++) {
    EXPECT_EQ(ctx == kRmaCtx ? 1u : 0u, rma.Tasks(ctx).size()) << "ctx " << ctx;
  }
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTasks_EmptyQueue_AppendsNothing) {
  TaskPostTuning_RmaScene rma;

  ASSERT_EQ(ncclSuccess, postTuneRmaTasks(rma.comm(), rma.TuningQueue()));

  EXPECT_TRUE(TaskPostTuning_NoRmaTasksAppended(&rma));
}

// Both entries target one context queue, so a reversed drain would land them in the wrong order there.
TEST_F(TaskPostTuningMicrotest, RmaTasks_QueuedEntries_AppendEachInQueueOrderThenDrainAndReleaseEveryRaw) {
  TaskPostTuning_RmaScene rma;
  struct ncclTaskTuningInfo* first = rma.EnqueueForDrain(rma.PutSignal());
  struct ncclTaskTuningInfo* last = rma.EnqueueForDrain(rma.Signal());

  ASSERT_EQ(ncclSuccess, postTuneRmaTasks(rma.comm(), rma.TuningQueue()));

  EXPECT_TRUE(ncclIntruQueueEmpty(rma.TuningQueue()));
  EXPECT_EQ(nullptr, first->raw);
  EXPECT_EQ(nullptr, last->raw);
  const std::vector<struct ncclTaskRma*> tasks = rma.Tasks(kRmaCtx);
  ASSERT_EQ(2u, tasks.size());
  EXPECT_EQ(ncclFuncPutSignal, tasks[0]->func);
  EXPECT_EQ(kRmaCount, tasks[0]->count);
  EXPECT_EQ(ncclFuncSignal, tasks[1]->func);
  EXPECT_EQ(0u, tasks[1]->count);
  EXPECT_EQ(2, rma.AppendedTaskCount());
}

TEST_F(TaskPostTuningMicrotest, RmaTasks_AppendFailsMidQueue_PropagatesAndLeavesTheRestQueued) {
  TaskPostTuning_RmaScene rma;
  struct ncclRawTaskRma malformed = rma.PutSignal();
  malformed.func = ncclFuncAllReduce;
  struct ncclTaskTuningInfo* first = rma.EnqueueForDrain(rma.PutSignal());
  struct ncclTaskTuningInfo* failing = rma.EnqueueForDrain(malformed);
  struct ncclTaskTuningInfo* untouched = rma.EnqueueForDrain(rma.Signal());

  EXPECT_EQ(ncclInternalError, postTuneRmaTasks(rma.comm(), rma.TuningQueue()));

  EXPECT_EQ(nullptr, first->raw);
  EXPECT_NE(nullptr, failing->raw);
  EXPECT_EQ(std::vector<struct ncclTaskTuningInfo*>{untouched}, QueueTasks(rma.TuningQueue()));
  EXPECT_NE(nullptr, untouched->raw);
  EXPECT_EQ(1, rma.AppendedTaskCount());
}

constexpr int kLegacyRoot = 5;
constexpr int kLegacyWarps = 11;
constexpr uint64_t kLegacyScalarArg = 0x3C3C3C3C3C3C3C3Cull;
constexpr uintptr_t kLegacySendOffset = 0x1100;
constexpr uintptr_t kLegacyRecvOffset = 0x2200;
constexpr uintptr_t kLegacySendBase = 0x9A000;
constexpr uintptr_t kLegacyRecvBase = 0xB4000;
constexpr uintptr_t kLegacySendRmtAddr = 0xC5000;
constexpr uintptr_t kLegacyRecvRmtAddr = 0xD6000;
constexpr uintptr_t kLegacyRegSendBase = 0xE7000;
constexpr uintptr_t kLegacyRegRecvBase = 0xF8000;
constexpr uintptr_t kLegacyAccBase = 0x1A2000;
constexpr uint64_t kLegacyOpCount = 0x424242ull;
constexpr int kLegacyUseOneSlice = 1;
constexpr size_t kLegacyDrsCount = 0x5050;
constexpr int kLegacyDrsRank = 2;
constexpr uintptr_t kLegacyDrsTempBuffBase = 0x2B3000;
// rccl_wrap_fakes.cc:204's default; the scene's nNodes == 1 skips every node-count clamp below it.
constexpr uint32_t kLegacyDrsLimitBytes = 8388608u;
constexpr int kKernelChannelActivation = ncclProfileKernelCh;
constexpr int kOtherEventActivation = ~ncclProfileKernelCh;
constexpr bool kRegistrationNeedsConnect = true;
constexpr bool kRegistrationNeedsNoConnect = false;
constexpr unsigned kFlagSet = 1u;
constexpr unsigned kFlagClear = 0u;
constexpr int kRegisteredUserBuffer = 1;
constexpr uint32_t kRegisteredDevFuncId = 64;
constexpr uint32_t kUnregisteredDevFuncId = 65;

struct TaskPostTuning_CollRegistrationLog {
  struct ncclComm* comm = nullptr;
  struct ncclTaskColl* task = nullptr;
  void** regBufSend = nullptr;
  void** regBufRecv = nullptr;
  ncclCommCallbackQueue* cleanupQueue = nullptr;
  bool needConnectOnEntry = false;
  int calls = 0;
};

ncclRegisterCollBuffersFn TaskPostTuning_RecordCollRegistration(TaskPostTuning_CollRegistrationLog* log,
                                                                bool needConnectOut,
                                                                ncclResult_t result = ncclSuccess) {
  return [log, needConnectOut, result](struct ncclComm* comm, struct ncclTaskColl* task, void** regBufSend,
                                       void** regBufRecv, ncclCommCallbackQueue* cleanupQueue, bool* needConnect) {
    log->comm = comm;
    log->task = task;
    log->regBufSend = regBufSend;
    log->regBufRecv = regBufRecv;
    log->cleanupQueue = cleanupQueue;
    log->needConnectOnEntry = *needConnect;
    log->calls += 1;
    *needConnect = needConnectOut;
    return result;
  };
}

class TaskPostTuning_LegacyRegister {
 public:
  TaskPostTuning_LegacyRegister() {
    std::memset(&task_, kPoison, sizeof(task_));
    std::memset(regBufSend_, 0, sizeof(regBufSend_));
    std::memset(regBufRecv_, 0, sizeof(regBufRecv_));
    ncclIntruQueueConstruct(&scene_.comm()->planner.collCleanupQueue);
  }

  struct ncclComm* comm() { return scene_.comm(); }
  struct ncclTaskColl* task() { return &task_; }
  void** regBufSend() { return regBufSend_; }
  void** regBufRecv() { return regBufRecv_; }
  bool regNeedConnect() const { return regNeedConnect_; }

  ncclResult_t RunColl() {
    return postTuneLegacyRegisterCollBuffers(comm(), &task_, regBufSend_, regBufRecv_, &regNeedConnect_);
  }

  ncclResult_t RunNvls() {
    return postTuneLegacyRegisterNvlsCollBuffers(comm(), &task_, regBufSend_, regBufRecv_, &regNeedConnect_);
  }

 private:
  TaskPrepScene scene_;
  struct ncclTaskColl task_;
  void* regBufSend_[NCCL_MAX_LOCAL_RANKS];
  void* regBufRecv_[NCCL_MAX_LOCAL_RANKS];
  bool regNeedConnect_ = false;
};

TEST_F(TaskPostTuningMicrotest, LegacyRegisterCollBuffers_AnyTask_AsksForConnectThenDelegatesToTheCollRegistrar) {
  TaskPostTuning_LegacyRegister reg;
  TaskPostTuning_CollRegistrationLog coll;
  TaskPostTuning_CollRegistrationLog nvls;
  ScopedHook collHook(g_ncclRegisterCollBuffers,
                      TaskPostTuning_RecordCollRegistration(&coll, kRegistrationNeedsConnect));
  ScopedHook nvlsHook(g_ncclRegisterCollNvlsBuffers,
                      TaskPostTuning_RecordCollRegistration(&nvls, kRegistrationNeedsConnect));

  ASSERT_EQ(ncclSuccess, reg.RunColl());

  EXPECT_EQ(1, coll.calls);
  EXPECT_EQ(0, nvls.calls);
  EXPECT_TRUE(coll.needConnectOnEntry);
  EXPECT_EQ(reg.comm(), coll.comm);
  EXPECT_EQ(reg.task(), coll.task);
  EXPECT_EQ(reg.regBufSend(), coll.regBufSend);
  EXPECT_EQ(reg.regBufRecv(), coll.regBufRecv);
  EXPECT_EQ(&reg.comm()->planner.collCleanupQueue, coll.cleanupQueue);
  EXPECT_TRUE(reg.regNeedConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRegisterCollBuffers_RegistrarFails_PropagatesTheFailure) {
  TaskPostTuning_LegacyRegister reg;
  TaskPostTuning_CollRegistrationLog coll;
  ScopedHook collHook(g_ncclRegisterCollBuffers,
                      TaskPostTuning_RecordCollRegistration(&coll, kRegistrationNeedsConnect, ncclInvalidUsage));

  EXPECT_EQ(ncclInvalidUsage, reg.RunColl());

  EXPECT_EQ(1, coll.calls);
}

TEST_F(TaskPostTuningMicrotest, LegacyRegisterNvlsCollBuffers_AnyTask_AsksForConnectThenDelegatesToTheNvlsRegistrar) {
  TaskPostTuning_LegacyRegister reg;
  TaskPostTuning_CollRegistrationLog coll;
  TaskPostTuning_CollRegistrationLog nvls;
  ScopedHook collHook(g_ncclRegisterCollBuffers,
                      TaskPostTuning_RecordCollRegistration(&coll, kRegistrationNeedsConnect));
  ScopedHook nvlsHook(g_ncclRegisterCollNvlsBuffers,
                      TaskPostTuning_RecordCollRegistration(&nvls, kRegistrationNeedsNoConnect));

  ASSERT_EQ(ncclSuccess, reg.RunNvls());

  EXPECT_EQ(1, nvls.calls);
  EXPECT_EQ(0, coll.calls);
  EXPECT_TRUE(nvls.needConnectOnEntry);
  EXPECT_EQ(reg.comm(), nvls.comm);
  EXPECT_EQ(reg.task(), nvls.task);
  EXPECT_EQ(reg.regBufSend(), nvls.regBufSend);
  EXPECT_EQ(reg.regBufRecv(), nvls.regBufRecv);
  EXPECT_EQ(&reg.comm()->planner.collCleanupQueue, nvls.cleanupQueue);
  EXPECT_FALSE(reg.regNeedConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRegisterNvlsCollBuffers_RegistrarFails_PropagatesTheFailure) {
  TaskPostTuning_LegacyRegister reg;
  TaskPostTuning_CollRegistrationLog nvls;
  ScopedHook nvlsHook(g_ncclRegisterCollNvlsBuffers,
                      TaskPostTuning_RecordCollRegistration(&nvls, kRegistrationNeedsConnect, ncclInvalidUsage));

  EXPECT_EQ(ncclInvalidUsage, reg.RunNvls());

  EXPECT_EQ(1, nvls.calls);
}

const struct ncclDevWorkColl* TaskPostTuning_WorkColl(const struct ncclWorkList* node) {
  return reinterpret_cast<const struct ncclDevWorkColl*>(node + 1);
}

const struct ncclDevWorkCollReg* TaskPostTuning_WorkCollReg(const struct ncclWorkList* node) {
  return reinterpret_cast<const struct ncclDevWorkCollReg*>(node + 1);
}

// The task carries a distinct pattern in every field the work node copies, so a crossed store dies.
class TaskPostTuning_LegacyWork {
 public:
  TaskPostTuning_LegacyWork() {
    ncclIntruQueueConstruct(&workQueue_);
    std::memset(&task_, 0, sizeof(task_));
    std::memset(regBufSend_, 0, sizeof(regBufSend_));
    std::memset(regBufRecv_, 0, sizeof(regBufRecv_));
    task_.func = ncclFuncAllReduce;
    task_.sendbuff = TaskPrep_Addr(kLegacySendBase);
    task_.recvbuff = TaskPrep_Addr(kLegacyRecvBase);
    task_.acc = TaskPrep_Addr(kLegacyAccBase);
    task_.opCount = kLegacyOpCount;
    task_.sendbuffOffset = kLegacySendOffset;
    task_.recvbuffOffset = kLegacyRecvOffset;
    task_.sendbuffRmtAddrs = &sendRmtAddr_;
    task_.recvbuffRmtAddrs = &recvRmtAddr_;
    task_.root = kLegacyRoot;
    task_.nWarps = kLegacyWarps;
    task_.opDev.scalarArg = kLegacyScalarArg;
    task_.opDev.scalarArgIsPtr = true;
    task_.algorithm = NCCL_ALGO_RING;
    task_.eActivationMask = kKernelChannelActivation;
    regBufSend_[0] = TaskPrep_Addr(kLegacyRegSendBase);
    regBufRecv_[0] = TaskPrep_Addr(kLegacyRegRecvBase);
    scene_.comm()->isOneRPN = true;
    scene_.comm()->rcclUseOneSlice = kLegacyUseOneSlice;
  }

  struct ncclComm* comm() { return scene_.comm(); }
  struct ncclTaskColl* task() { return &task_; }
  void** regBufSend() { return regBufSend_; }
  void** regBufRecv() { return regBufRecv_; }

  ncclResult_t Run() {
    return postTuneLegacyEnqueueCollWork(comm(), &comm()->planner, &task_, regBufSend_, regBufRecv_, &workQueue_);
  }

  std::vector<struct ncclWorkList*> Nodes() {
    std::vector<struct ncclWorkList*> nodes;
    for (struct ncclWorkList* node = ncclIntruQueueHead(&workQueue_); node != nullptr; node = node->next) {
      nodes.push_back(node);
    }
    return nodes;
  }

  const struct ncclDevWorkColl* OnlyColl() {
    static const struct ncclDevWorkColl kNoWork = {};
    const std::vector<struct ncclWorkList*> nodes = Nodes();
    EXPECT_EQ(1u, nodes.size());
    if (nodes.size() != 1u) return &kNoWork;
    EXPECT_EQ(ncclDevWorkTypeColl, nodes[0]->workType);
    return TaskPostTuning_WorkColl(nodes[0]);
  }

 private:
  TaskPrepScene scene_;
  struct ncclTaskColl task_;
  void* regBufSend_[NCCL_MAX_LOCAL_RANKS];
  void* regBufRecv_[NCCL_MAX_LOCAL_RANKS];
  uintptr_t sendRmtAddr_ = kLegacySendRmtAddr;
  uintptr_t recvRmtAddr_ = kLegacyRecvRmtAddr;
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> workQueue_;
};

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_UnregisteredTask_MarshalsEveryFieldIntoAPlainCollWorkNode) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });

  ASSERT_EQ(ncclSuccess, work.Run());

  const std::vector<struct ncclWorkList*> nodes = work.Nodes();
  ASSERT_EQ(1u, nodes.size());
  EXPECT_EQ(ncclDevWorkTypeColl, nodes[0]->workType);
  EXPECT_EQ(static_cast<int>(sizeof(struct ncclDevWorkColl)), nodes[0]->size);
  const struct ncclDevWorkColl* devWork = TaskPostTuning_WorkColl(nodes[0]);
  EXPECT_EQ(TaskPrep_Addr(kLegacySendBase), devWork->sendbuff);
  EXPECT_EQ(TaskPrep_Addr(kLegacyRecvBase), devWork->recvbuff);
  EXPECT_EQ(kLegacySendOffset, devWork->sendbuffOffset);
  EXPECT_EQ(kLegacyRecvOffset, devWork->recvbuffOffset);
  ASSERT_NE(nullptr, devWork->sendbuffRmtAddrs);
  ASSERT_NE(nullptr, devWork->recvbuffRmtAddrs);
  EXPECT_EQ(kLegacySendRmtAddr, *devWork->sendbuffRmtAddrs);
  EXPECT_EQ(kLegacyRecvRmtAddr, *devWork->recvbuffRmtAddrs);
  EXPECT_EQ(static_cast<uint32_t>(kLegacyRoot), devWork->root);
  EXPECT_EQ(static_cast<uint32_t>(kLegacyWarps), devWork->nWarps);
  EXPECT_EQ(kLegacyScalarArg, devWork->redOpArg);
  EXPECT_EQ(kFlagSet, devWork->redOpArgIsPtr);
  EXPECT_EQ(kFlagClear, devWork->regUsed);
  EXPECT_EQ(kFlagClear, devWork->netRegUsed);
  EXPECT_EQ(kFlagClear, devWork->profilerEnabled);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_UnregisteredTask_CopiesAccRcclUseOneSliceAndOpCount) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });

  ASSERT_EQ(ncclSuccess, work.Run());

  const struct ncclDevWorkColl* devWork = work.OnlyColl();
  EXPECT_EQ(TaskPrep_Addr(kLegacyAccBase), devWork->acc);
  EXPECT_EQ(kFlagSet, devWork->rcclUseOneSlice);
  EXPECT_EQ(kLegacyOpCount, devWork->opCount);
}

// enqueue.cc:519-538 also marshals the Direct ReduceScatter group when comm->enableDirectReduceScatter is
// set; task_posttuning.cc has no equivalent, so these fields stay at devWork's zero-initialized defaults.
// Porting the fields alone sums unwritten tempBuff slices: rawTaskAppend does not lower useDirect to Send/Recv.
TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_DirectReduceScatterEnabled_CurrentlyDropsEveryField) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.task()->func = ncclFuncReduceScatter;
  work.task()->count = kLegacyDrsCount;
  work.comm()->enableDirectReduceScatter = true;
  work.comm()->rank = kLegacyDrsRank;
  work.comm()->tempBuff = TaskPrep_Addr(kLegacyDrsTempBuffBase);

  ASSERT_EQ(ncclSuccess, work.Run());

  const struct ncclDevWorkColl* devWork = work.OnlyColl();
  EXPECT_EQ(kFlagClear, devWork->enableDirectReduceScatter);
  EXPECT_EQ(0u, devWork->directReduceScatterLimitBytes);
  EXPECT_EQ(nullptr, devWork->tempBuff);
  EXPECT_EQ(0, devWork->currentRank);
  EXPECT_EQ(0u, devWork->count);
}

TEST_F(TaskPostTuningMicrotest, DISABLED_LegacyEnqueueCollWork_DirectReduceScatterEnabled_MarshalsEveryField) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.task()->func = ncclFuncReduceScatter;
  work.task()->count = kLegacyDrsCount;
  work.comm()->enableDirectReduceScatter = true;
  work.comm()->rank = kLegacyDrsRank;
  work.comm()->tempBuff = TaskPrep_Addr(kLegacyDrsTempBuffBase);

  ASSERT_EQ(ncclSuccess, work.Run());

  const struct ncclDevWorkColl* devWork = work.OnlyColl();
  EXPECT_TRUE(devWork->enableDirectReduceScatter);
  EXPECT_EQ(kLegacyDrsLimitBytes, devWork->directReduceScatterLimitBytes);
  EXPECT_EQ(TaskPrep_Addr(kLegacyDrsTempBuffBase), devWork->tempBuff);
  EXPECT_EQ(kLegacyDrsRank, devWork->currentRank);
  EXPECT_EQ(kLegacyDrsCount, devWork->count);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_SingleNodeComm_MarksTheWorkSingleNode) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.comm()->nNodes = kSingleNode;

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(kFlagSet, work.OnlyColl()->oneNode);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_MultiNodeComm_LeavesTheWorkMarkedMultiNode) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.comm()->nNodes = kMultiNode;

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(kFlagClear, work.OnlyColl()->oneNode);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_NonNvlsAlgorithm_TakesTheCommsOneRanksPerNodeFlag) {
  for (int algo : {NCCL_ALGO_RING, NCCL_ALGO_TREE, NCCL_ALGO_PAT, NCCL_ALGO_COLLNET_DIRECT}) {
    TaskPostTuning_LegacyWork work;
    ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
    work.task()->algorithm = algo;

    ASSERT_EQ(ncclSuccess, work.Run()) << "algo " << algo;

    EXPECT_EQ(kFlagSet, work.OnlyColl()->isOneRPN) << "algo " << algo;
  }
}

// isOneRPN is hardwired true in the harness, so this is the only case reading comm->isOneRPN rather than a literal.
TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_NonNvlsAlgorithmWithIsOneRPNFalse_ClearsTheFlag) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.comm()->isOneRPN = false;

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(kFlagClear, work.OnlyColl()->isOneRPN);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_NvlsAlgorithms_LeaveTheOneRanksPerNodeFlagUnset) {
  for (int algo : {NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE}) {
    TaskPostTuning_LegacyWork work;
    ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
    work.task()->algorithm = algo;

    ASSERT_EQ(ncclSuccess, work.Run()) << "algo " << algo;

    EXPECT_TRUE(work.comm()->isOneRPN) << "algo " << algo;
    EXPECT_EQ(kFlagClear, work.OnlyColl()->isOneRPN) << "algo " << algo;
  }
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_NetRegisteredBuffer_MarksOnlyTheNetRegistrationFlag) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.task()->regBufType = NCCL_NET_REG_BUFFER;

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(kFlagSet, work.OnlyColl()->netRegUsed);
  EXPECT_EQ(kFlagClear, work.OnlyColl()->regUsed);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_IpcRegisteredBuffer_MarksOnlyTheLocalRegistrationFlag) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.task()->regBufType = NCCL_IPC_REG_BUFFER;

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(kFlagSet, work.OnlyColl()->regUsed);
  EXPECT_EQ(kFlagClear, work.OnlyColl()->netRegUsed);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_ProfilerLoadedAndKernelChannelsRequested_EnablesProfiling) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return true; });

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(1, profiler.calls);
  EXPECT_EQ(kFlagSet, work.OnlyColl()->profilerEnabled);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_ProfilerAbsentOrKernelChannelsUnrequested_LeavesProfilingOff) {
  const struct {
    bool loaded;
    int activationMask;
  } kCases[] = {{false, kKernelChannelActivation}, {true, kOtherEventActivation}, {false, kOtherEventActivation}};

  for (const auto& testCase : kCases) {
    TaskPostTuning_LegacyWork work;
    ScopedHook profiler(g_profilerPluginLoaded, [&testCase] { return testCase.loaded; });
    work.task()->eActivationMask = testCase.activationMask;

    ASSERT_EQ(ncclSuccess, work.Run()) << "loaded " << testCase.loaded;

    EXPECT_EQ(kFlagClear, work.OnlyColl()->profilerEnabled) << "loaded " << testCase.loaded;
  }
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_NvlsRegisteredBuffer_EmitsARegWorkNodeCarryingTheFirstBuffers) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  work.task()->regBufType = NCCL_NVLS_REG_BUFFER;

  ASSERT_EQ(ncclSuccess, work.Run());

  const std::vector<struct ncclWorkList*> nodes = work.Nodes();
  ASSERT_EQ(1u, nodes.size());
  EXPECT_EQ(ncclDevWorkTypeCollReg, nodes[0]->workType);
  EXPECT_EQ(static_cast<int>(sizeof(struct ncclDevWorkCollReg)), nodes[0]->size);
  const struct ncclDevWorkCollReg* workReg = TaskPostTuning_WorkCollReg(nodes[0]);
  EXPECT_EQ(TaskPrep_Addr(kLegacyRegSendBase), workReg->dnInputs[0]);
  EXPECT_EQ(TaskPrep_Addr(kLegacyRegRecvBase), workReg->dnOutputs[0]);
  EXPECT_EQ(TaskPrep_Addr(kLegacySendBase), workReg->coll.sendbuff);
  EXPECT_EQ(TaskPrep_Addr(kLegacyRecvBase), workReg->coll.recvbuff);
  EXPECT_EQ(kFlagSet, workReg->coll.regUsed);
  EXPECT_EQ(kFlagClear, workReg->coll.netRegUsed);
  EXPECT_EQ(nullptr, workReg->upOutputs[0]);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_SeveralTasks_AppendEachWorkNodeInCallOrder) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });

  ASSERT_EQ(ncclSuccess, work.Run());
  work.task()->regBufType = NCCL_NVLS_REG_BUFFER;
  ASSERT_EQ(ncclSuccess, work.Run());
  work.task()->regBufType = NCCL_REGULAR_BUFFER;
  work.task()->root = kLegacyRoot + 1;
  ASSERT_EQ(ncclSuccess, work.Run());

  const std::vector<struct ncclWorkList*> nodes = work.Nodes();
  ASSERT_EQ(3u, nodes.size());
  EXPECT_EQ(ncclDevWorkTypeColl, nodes[0]->workType);
  EXPECT_EQ(ncclDevWorkTypeCollReg, nodes[1]->workType);
  EXPECT_EQ(ncclDevWorkTypeColl, nodes[2]->workType);
  EXPECT_EQ(static_cast<uint32_t>(kLegacyRoot), TaskPostTuning_WorkColl(nodes[0])->root);
  EXPECT_EQ(static_cast<uint32_t>(kLegacyRoot + 1), TaskPostTuning_WorkColl(nodes[2])->root);
}

// TaskPostTuning_LegacyWork always stamps a non-null acc on an AllReduce task, so a faithful port of
// enqueue.cc:550 (accFlag = task->acc != nullptr) always resolves accFlag = 1 here.
constexpr int kLegacyAccFlagSet = 1;

uint64_t TaskPostTuning_RegVariantDevFuncKey(int algo, int proto, int regMode) {
  return TaskPostTuning_DevFuncKey(ncclFuncAllReduce, ncclDevSum, ncclFloat32, algo, proto) |
         (static_cast<uint64_t>(kLegacyAccFlagSet & RCCL_FUNC_ID_MASK) << RCCL_ACC_SHIFT) |
         (static_cast<uint64_t>(regMode & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT);
}

TEST_F(TaskPostTuningMicrotest, LegacyEnqueueCollWork_RegisteredLl128Collective_ReselectsTheRegisteredFunction) {
  TaskPostTuning_LegacyWork work;
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  ncclDevFuncNameToId[TaskPostTuning_RegVariantDevFuncKey(NCCL_ALGO_RING, NCCL_PROTO_LL128, kRegisteredUserBuffer)] =
    kRegisteredDevFuncId;
  work.task()->datatype = ncclFloat32;
  work.task()->protocol = NCCL_PROTO_LL128;
  work.task()->regBufType = NCCL_IPC_REG_BUFFER;
  work.task()->devFuncId = kUnregisteredDevFuncId;

  ASSERT_EQ(ncclSuccess, work.Run());

  EXPECT_EQ(kRegisteredDevFuncId, work.task()->devFuncId);
}

::testing::AssertionResult TaskPostTuning_FlagsSetExactly(const bool* flags, std::initializer_list<int> algos) {
  for (int algo = 0; algo < NCCL_NUM_ALGORITHMS; algo++) {
    const bool expected = std::find(algos.begin(), algos.end(), algo) != algos.end();
    if (flags[algo] != expected) {
      return ::testing::AssertionFailure() << "flags[" << algo << "] = " << flags[algo];
    }
  }
  return ::testing::AssertionSuccess();
}

class TaskPostTuning_AlgoConnect {
 public:
  TaskPostTuning_AlgoConnect() {
    std::memset(algoNeedConnect_, 0, sizeof(algoNeedConnect_));
    scene_.comm()->runtimeConn = true;
  }

  struct ncclComm* comm() { return scene_.comm(); }
  const bool* requested() const { return algoNeedConnect_; }
  const bool* initialized() { return scene_.comm()->initAlgoChannels; }
  bool needConnect() const { return needConnect_; }
  void SetNeedConnect(bool value) { needConnect_ = value; }

  ncclResult_t Run(int algorithm, bool regNeedConnect) {
    return postTuneLegacyRecordAlgoNeedConnect(comm(), algorithm, regNeedConnect, algoNeedConnect_, &needConnect_);
  }

 private:
  TaskPrepScene scene_;
  bool algoNeedConnect_[NCCL_NUM_ALGORITHMS];
  bool needConnect_ = false;
};

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_RuntimeConnectionDisabled_RecordsNothing) {
  TaskPostTuning_AlgoConnect connect;
  connect.comm()->runtimeConn = false;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_RING, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {}));
  EXPECT_FALSE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_AlgorithmAlreadyInitialized_RecordsNothing) {
  TaskPostTuning_AlgoConnect connect;
  connect.comm()->initAlgoChannels[NCCL_ALGO_RING] = true;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_RING, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {NCCL_ALGO_RING}));
  EXPECT_FALSE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_FreshNonNvlsAlgorithm_MarksItInitializedAndAsksToConnect) {
  for (int algo : {NCCL_ALGO_TREE, NCCL_ALGO_RING, NCCL_ALGO_COLLNET_DIRECT, NCCL_ALGO_COLLNET_CHAIN}) {
    TaskPostTuning_AlgoConnect connect;

    ASSERT_EQ(ncclSuccess, connect.Run(algo, kRegistrationNeedsNoConnect)) << "algo " << algo;

    EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {algo})) << "algo " << algo;
    EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {algo})) << "algo " << algo;
    EXPECT_TRUE(connect.needConnect()) << "algo " << algo;
  }
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_NvlsWithoutARegistrationNeedingConnect_RecordsNothing) {
  TaskPostTuning_AlgoConnect connect;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_NVLS, kRegistrationNeedsNoConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {}));
  EXPECT_FALSE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_NvlsWithARegistrationNeedingConnect_RecordsIt) {
  TaskPostTuning_AlgoConnect connect;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_NVLS, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {NCCL_ALGO_NVLS}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {NCCL_ALGO_NVLS}));
  EXPECT_TRUE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_NvlsTreeNeedingConnect_AlsoPromotesPlainNvls) {
  TaskPostTuning_AlgoConnect connect;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_NVLS_TREE, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE}));
  EXPECT_TRUE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_NvlsTreeWithoutARegistrationNeedingConnect_DoesNotPromotePlainNvls) {
  TaskPostTuning_AlgoConnect connect;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_NVLS_TREE, kRegistrationNeedsNoConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {NCCL_ALGO_NVLS_TREE}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {NCCL_ALGO_NVLS_TREE}));
  EXPECT_TRUE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_NvlsTreeWhenPlainNvlsIsInitialized_DoesNotRePromoteIt) {
  TaskPostTuning_AlgoConnect connect;
  connect.comm()->initAlgoChannels[NCCL_ALGO_NVLS] = true;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_NVLS_TREE, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {NCCL_ALGO_NVLS_TREE}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE}));
  EXPECT_TRUE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_CallerNeedsConnect_KeepsTheFlagWhenNothingIsRecorded) {
  TaskPostTuning_AlgoConnect connect;
  connect.SetNeedConnect(true);

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_NVLS, kRegistrationNeedsNoConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {}));
  EXPECT_TRUE(connect.needConnect());
}

// PAT connects on demand with runtimeConn off (NCCL_PAT_LAZY_INIT=1), as the legacy enqueue path does.
TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_PatWithoutARuntimeConnection_AsksToConnect) {
  TaskPostTuning_AlgoConnect connect;
  connect.comm()->runtimeConn = false;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_PAT, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {NCCL_ALGO_PAT}));
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.initialized(), {NCCL_ALGO_PAT}));
  EXPECT_TRUE(connect.needConnect());
}

TEST_F(TaskPostTuningMicrotest, LegacyRecordAlgoNeedConnect_PatAlreadyInitialized_RecordsNothing) {
  TaskPostTuning_AlgoConnect connect;
  connect.comm()->runtimeConn = false;
  connect.comm()->initAlgoChannels[NCCL_ALGO_PAT] = true;

  ASSERT_EQ(ncclSuccess, connect.Run(NCCL_ALGO_PAT, kRegistrationNeedsConnect));

  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(connect.requested(), {}));
  EXPECT_FALSE(connect.needConnect());
}

struct TaskPostTuning_PreconnectLog {
  struct ncclComm* comm = nullptr;
  bool requested[NCCL_NUM_ALGORITHMS] = {};
  int collTasksAtCall = -1;
  size_t workNodesAtCall = 0;
  int calls = 0;
};

class TaskPostTuning_LegacyDrive {
 public:
  explicit TaskPostTuning_LegacyDrive(ncclResult_t preconnectResult = ncclSuccess)
    : preconnectHook_(g_ncclCollPreconnect, RecordPreconnect(preconnectResult)),
      // The preconnect swaps the capture mode; the fake's default fails it, so answer permissively here.
      captureModeHook_(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; }) {
    ncclIntruQueueConstruct(&queue_);
    ncclIntruQueueConstruct(&scene_.comm()->planner.collCleanupQueue);
    ncclIntruQueueConstruct(&scene_.comm()->planner.collTaskQueue);
    ncclIntruQueueConstruct(&scene_.comm()->planner.collWorkQueue);
    ncclMemoryPoolConstruct(&scene_.comm()->memPool_ncclTaskColl);
    scene_.comm()->runtimeConn = true;
  }

  struct ncclTaskTuningInfo* Add(int algo) {
    const ncclCollConfig_t unsetConfig = NCCL_COLLCONFIG_INITIALIZER;
    struct ncclRawTask* raw = scene_.NewColl(ncclFuncAllReduce);
    raw->coll.collConfig = unsetConfig;
    struct ncclTaskTuningInfo* tInfo = scene_.NewTuningInfo(raw);
    TaskPostTuning_SetTunerOutput(&tInfo->tuningOut, algo, NCCL_PROTO_SIMPLE);
    TaskPostTuning_StampDevFuncId(algo, NCCL_PROTO_SIMPLE);
    ncclIntruQueueEnqueue(&queue_, tInfo);
    return tInfo;
  }

  struct ncclComm* comm() { return scene_.comm(); }
  TaskTuningInfoQueue* queue() { return &queue_; }
  ncclResult_t Run() { return postTuneLegacyTasks(comm(), &queue_); }
  const TaskPostTuning_PreconnectLog& preconnect() const { return preconnect_; }

  std::vector<struct ncclTaskColl*> Tasks() {
    std::vector<struct ncclTaskColl*> tasks;
    for (struct ncclTaskColl* task = ncclIntruQueueHead(&comm()->planner.collTaskQueue); task != nullptr;
         task = task->next) {
      tasks.push_back(task);
    }
    return tasks;
  }

  std::vector<struct ncclWorkList*> WorkNodes() {
    std::vector<struct ncclWorkList*> nodes;
    for (struct ncclWorkList* node = ncclIntruQueueHead(&comm()->planner.collWorkQueue); node != nullptr;
         node = node->next) {
      nodes.push_back(node);
    }
    return nodes;
  }

 private:
  // Owns the log and the hook so each drive site is one line, the way TaskPostTuning_P2pNetRegister owns its.
  std::function<ncclResult_t(struct ncclComm*, bool*)> RecordPreconnect(ncclResult_t result) {
    return [this, result](struct ncclComm* comm, bool* algoNeedConnect) {
      preconnect_.comm = comm;
      std::memcpy(preconnect_.requested, algoNeedConnect, sizeof(preconnect_.requested));
      preconnect_.collTasksAtCall = this->comm()->planner.nTasksColl;
      preconnect_.workNodesAtCall = WorkNodes().size();
      preconnect_.calls += 1;
      return result;
    };
  }

  TaskPrepScene scene_;
  TaskTuningInfoQueue queue_;
  TaskPostTuning_PreconnectLog preconnect_;
  ScopedHook<ncclResult_t(struct ncclComm*, bool*)> preconnectHook_;
  ScopedHook<hipError_t(hipStreamCaptureMode*)> captureModeHook_;
};

// The registrars and the profiler answer permissively so a test only has to break the arm it is about.
class TaskPostTuning_LegacyHooks {
 public:
  explicit TaskPostTuning_LegacyHooks(bool nvlsNeedsConnect = kRegistrationNeedsConnect,
                                      ncclResult_t nvlsResult = ncclSuccess)
    : coll_(g_ncclRegisterCollBuffers, TaskPostTuning_RecordCollRegistration(&collLog_, kRegistrationNeedsConnect)),
      nvls_(g_ncclRegisterCollNvlsBuffers,
           TaskPostTuning_RecordCollRegistration(&nvlsLog_, nvlsNeedsConnect, nvlsResult)),
      profiler_(g_profilerPluginLoaded, [] { return false; }) {}

  int collCalls() const { return collLog_.calls; }
  int nvlsCalls() const { return nvlsLog_.calls; }
  const TaskPostTuning_CollRegistrationLog& collLog() const { return collLog_; }
  const TaskPostTuning_CollRegistrationLog& nvlsLog() const { return nvlsLog_; }

 private:
  TaskPostTuning_CollRegistrationLog collLog_;
  TaskPostTuning_CollRegistrationLog nvlsLog_;
  ScopedHook<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, void**, void**, ncclCommCallbackQueue*, bool*)> coll_;
  ScopedHook<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, void**, void**, ncclCommCallbackQueue*, bool*)> nvls_;
  ScopedHook<bool()> profiler_;
};

TEST_F(TaskPostTuningMicrotest, LegacyTasks_EmptyQueue_ConnectsNothingAndMaterializesNothing) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(0, drive.preconnect().calls);
  EXPECT_EQ(0, hooks.collCalls());
  EXPECT_EQ(0, hooks.nvlsCalls());
  EXPECT_EQ(0, drive.comm()->planner.nTasksColl);
  EXPECT_TRUE(drive.Tasks().empty());
  EXPECT_TRUE(drive.WorkNodes().empty());
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_MixedAlgorithms_MaterializeEveryNvlsEntryAheadOfThePlainOnes) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  drive.Add(NCCL_ALGO_NVLS);
  drive.Add(NCCL_ALGO_TREE);
  drive.Add(NCCL_ALGO_NVLS_TREE);

  ASSERT_EQ(ncclSuccess, drive.Run());

  const std::vector<int> expected = {NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE, NCCL_ALGO_RING, NCCL_ALGO_TREE};
  const std::vector<struct ncclTaskColl*> tasks = drive.Tasks();
  std::vector<int> algorithms;
  for (const struct ncclTaskColl* task : tasks) algorithms.push_back(task->algorithm);
  EXPECT_EQ(expected, algorithms);
  EXPECT_EQ(4u, drive.WorkNodes().size());
  EXPECT_EQ(4, drive.comm()->planner.nTasksColl);
  for (const struct ncclTaskColl* task : tasks) {
    EXPECT_EQ(kStampedDevFuncId, task->devFuncId);
  }
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_NvlsEntries_RegisterThroughTheNvlsRegistrarOnly) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_NVLS);
  drive.Add(NCCL_ALGO_NVLS_TREE);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(2, hooks.nvlsCalls());
  EXPECT_EQ(0, hooks.collCalls());
}

// The NVLS pass alone reaches the preconnect gate; no plain entry is queued to mask a dropped needConnect.
TEST_F(TaskPostTuningMicrotest, LegacyTasks_NvlsEntries_ConnectTheNvlsAlgorithmsTheyNeeded) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_NVLS);
  drive.Add(NCCL_ALGO_NVLS_TREE);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(drive.preconnect().requested, {NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE}));
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_PlainEntries_RegisterThroughTheCollRegistrarOnly) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  drive.Add(NCCL_ALGO_PAT);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(2, hooks.collCalls());
  EXPECT_EQ(0, hooks.nvlsCalls());
  EXPECT_EQ(drive.comm(), hooks.collLog().comm);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(drive.preconnect().requested, {NCCL_ALGO_RING, NCCL_ALGO_PAT}));
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_ConnectRequested_PreconnectsOnceAfterTheNvlsPassAndBeforeThePlainPass) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  drive.Add(NCCL_ALGO_NVLS_TREE);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_EQ(drive.comm(), drive.preconnect().comm);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(drive.preconnect().requested,
                                             {NCCL_ALGO_RING, NCCL_ALGO_NVLS, NCCL_ALGO_NVLS_TREE}));
  EXPECT_EQ(1, drive.preconnect().collTasksAtCall);
  EXPECT_EQ(1u, drive.preconnect().workNodesAtCall);
  EXPECT_EQ(2, drive.comm()->planner.nTasksColl);
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_NoRuntimeConnection_SkipsPreconnectAndStillMaterializesEveryTask) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.comm()->runtimeConn = false;
  drive.Add(NCCL_ALGO_NVLS);
  drive.Add(NCCL_ALGO_RING);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(0, drive.preconnect().calls);
  EXPECT_EQ(2, drive.comm()->planner.nTasksColl);
}

// task_posttuning.cc:732 gates preconnect on needConnect, not comm->runtimeConn (true here); a lone NVLS
// entry that declines connect keeps needConnect false, so substituting runtimeConn would fire this anyway.
TEST_F(TaskPostTuningMicrotest, LegacyTasks_NvlsRegistrationDeclinesConnectAlone_SkipsPreconnect) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks(kRegistrationNeedsNoConnect);
  drive.Add(NCCL_ALGO_NVLS);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(0, drive.preconnect().calls);
  EXPECT_EQ(1, drive.comm()->planner.nTasksColl);
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_NvlsRegistrationDeclinesConnect_LeavesTheNvlsEntryUnrecorded) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks(kRegistrationNeedsNoConnect);
  drive.Add(NCCL_ALGO_NVLS);
  drive.Add(NCCL_ALGO_RING);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(drive.preconnect().requested, {NCCL_ALGO_RING}));
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_PreconnectFails_PropagatesBeforeMaterializingThePlainEntries) {
  TaskPostTuning_LegacyDrive drive(ncclSystemError);
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_NVLS);
  struct ncclTaskTuningInfo* plain = drive.Add(NCCL_ALGO_RING);

  EXPECT_EQ(ncclSystemError, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_EQ(0, hooks.collCalls());
  EXPECT_EQ(1, drive.comm()->planner.nTasksColl);
  EXPECT_NE(nullptr, plain->raw);
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_PatWithoutARuntimeConnection_ConnectsPatOnFirstUse) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.comm()->runtimeConn = false;
  drive.Add(NCCL_ALGO_PAT);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(drive.preconnect().requested, {NCCL_ALGO_PAT}));
  EXPECT_TRUE(drive.comm()->initAlgoChannels[NCCL_ALGO_PAT]);
}

// The preconnect swaps to relaxed capture mode, as group.cc does, so a first PAT call inside a graph capture works.
TEST_F(TaskPostTuningMicrotest, LegacyTasks_Preconnect_RunsUnderRelaxedCaptureModeAndRestoresTheCallersMode) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  std::vector<hipStreamCaptureMode> requested;
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [&](hipStreamCaptureMode* m) {
    requested.push_back(*m);
    *m = hipStreamCaptureModeGlobal;
    return hipSuccess;
  });
  int swapsAtPreconnect = -1;
  ScopedHook preconnect(g_ncclCollPreconnect, [&](struct ncclComm*, bool*) {
    swapsAtPreconnect = mode.calls.load();
    return ncclSuccess;
  });

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, swapsAtPreconnect);
  const std::vector<hipStreamCaptureMode> expected = {hipStreamCaptureModeRelaxed, hipStreamCaptureModeGlobal};
  EXPECT_EQ(expected, requested);
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_PreconnectFails_StillRestoresTheCallersCaptureMode) {
  TaskPostTuning_LegacyDrive drive(ncclSystemError);
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  std::vector<hipStreamCaptureMode> requested;
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [&](hipStreamCaptureMode* m) {
    requested.push_back(*m);
    *m = hipStreamCaptureModeGlobal;
    return hipSuccess;
  });

  EXPECT_EQ(ncclSystemError, drive.Run());

  const std::vector<hipStreamCaptureMode> expected = {hipStreamCaptureModeRelaxed, hipStreamCaptureModeGlobal};
  EXPECT_EQ(expected, requested);
}

// The restore result is ignored once the preconnect has failed, so the transport error is the one reported.
TEST_F(TaskPostTuningMicrotest, LegacyTasks_PreconnectAndRestoreBothFail_ReturnsThePreconnectError) {
  TaskPostTuning_LegacyDrive drive(ncclSystemError);
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode* m) {
    const bool restoring = (*m != hipStreamCaptureModeRelaxed);
    *m = hipStreamCaptureModeGlobal;
    return restoring ? hipErrorInvalidValue : hipSuccess;
  });

  EXPECT_EQ(ncclSystemError, drive.Run());

  EXPECT_EQ(2, mode.calls.load());
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_RestoreFailsAfterASuccessfulPreconnect_ReportsTheRestoreFailure) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode* m) {
    const bool restoring = (*m != hipStreamCaptureModeRelaxed);
    *m = hipStreamCaptureModeGlobal;
    return restoring ? hipErrorInvalidValue : hipSuccess;
  });

  EXPECT_EQ(ncclUnhandledCudaError, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_CallerAlreadyRelaxed_DoesNotSwapBack) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  drive.Add(NCCL_ALGO_RING);
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode* m) {
    *m = hipStreamCaptureModeRelaxed;
    return hipSuccess;
  });

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, mode.calls.load());
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_NvlsRegistrationFails_PropagatesWithoutEnqueueingItsWork) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks(kRegistrationNeedsConnect, ncclInvalidUsage);
  drive.Add(NCCL_ALGO_NVLS);

  EXPECT_EQ(ncclInvalidUsage, drive.Run());

  EXPECT_EQ(0, drive.preconnect().calls);
  EXPECT_EQ(0, drive.comm()->planner.nTasksColl);
  EXPECT_TRUE(drive.WorkNodes().empty());
}

// Mirrors LegacyTasks_PlainEntryConfigIsRejected below, but on the NVLS pass (task_posttuning.cc:718):
// no other test forces applyTuningToCollTask to fail there, so that NCCLCHECK could be deleted unnoticed.
TEST_F(TaskPostTuningMicrotest, LegacyTasks_NvlsEntryConfigIsRejected_PropagatesFromTheNvlsPass) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  struct ncclTaskTuningInfo* rejected = drive.Add(NCCL_ALGO_NVLS);
  rejected->raw->coll.collConfig.algSelection = kUnknownAlgSelection;

  EXPECT_EQ(ncclInvalidArgument, drive.Run());

  EXPECT_EQ(0, drive.preconnect().calls);
  EXPECT_EQ(0, hooks.nvlsCalls());
  EXPECT_EQ(0, drive.comm()->planner.nTasksColl);
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_PlainEntryConfigIsRejected_PropagatesFromThePlainPass) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  struct ncclTaskTuningInfo* rejected = drive.Add(NCCL_ALGO_RING);
  rejected->raw->coll.collConfig.algSelection = kUnknownAlgSelection;

  EXPECT_EQ(ncclInvalidArgument, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_EQ(0, hooks.collCalls());
  EXPECT_EQ(0, drive.comm()->planner.nTasksColl);
}

// Mirrors LegacyTasks_NvlsRegistrationFails above, but on the plain pass (task_posttuning.cc:748):
// no other test forces the coll registrar itself to fail there, so that NCCLCHECK could be deleted unnoticed.
TEST_F(TaskPostTuningMicrotest, LegacyTasks_PlainRegistrationFails_PropagatesWithoutEnqueueingItsWork) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_CollRegistrationLog collLog;
  ScopedHook coll(g_ncclRegisterCollBuffers,
                  TaskPostTuning_RecordCollRegistration(&collLog, kRegistrationNeedsConnect, ncclInvalidUsage));
  drive.Add(NCCL_ALGO_RING);

  EXPECT_EQ(ncclInvalidUsage, drive.Run());

  EXPECT_EQ(1, drive.preconnect().calls);
  EXPECT_EQ(0, drive.comm()->planner.nTasksColl);
  EXPECT_TRUE(drive.WorkNodes().empty());
}

TEST_F(TaskPostTuningMicrotest, LegacyTasks_QueuedEntries_ReleaseEveryRawAndStayOnTheQueue) {
  TaskPostTuning_LegacyDrive drive;
  TaskPostTuning_LegacyHooks hooks;
  struct ncclTaskTuningInfo* nvls = drive.Add(NCCL_ALGO_NVLS);
  struct ncclTaskTuningInfo* plain = drive.Add(NCCL_ALGO_RING);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(nvls, ncclIntruQueueHead(drive.queue()));
  EXPECT_EQ(plain, nvls->next);
  EXPECT_EQ(nullptr, nvls->raw);
  EXPECT_EQ(nullptr, plain->raw);
}

constexpr int kAgvRank = 1;
constexpr int kAgvOwnRoot = kAgvRank;
constexpr int kAgvFirstRoot = 0;
constexpr int kAgvMidRoot = 2;
constexpr int kAgvLastRoot = 3;
constexpr size_t kAgvFirstCount = 24;
constexpr size_t kAgvOwnCount = 48;
constexpr size_t kAgvMidCount = 80;
constexpr size_t kAgvLastCount = 112;
constexpr size_t kAgvNoCount = 0;
constexpr uintptr_t kAgvSendBase = 0x120000;
constexpr uintptr_t kAgvRecvBase = 0x240000;
constexpr uint32_t kAgvBroadcastDevFuncId = 51;
constexpr int kCollnetAvailable = 1;
constexpr int kNoNvlsSupport = 0;
constexpr int kOneTaskPerChannel = 1;
constexpr int kUnsetResourceCap = 0;
constexpr int kNoBcastPeers = 0;

// ncclDevFuncId keys a Broadcast on coll, proto and reg only; LL128 takes the non-registered variant (reg 2).
uint64_t TaskPostTuning_BroadcastDevFuncKey(int proto) {
  const int regMode = ncclDevFuncIsLL128RegVariant(ncclFuncBroadcast, proto) ? 2 : 0;
  return (static_cast<uint64_t>(ncclFuncBroadcast & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
         (static_cast<uint64_t>(proto & RCCL_FUNC_ID_MASK) << RCCL_PROTO_SHIFT) |
         (static_cast<uint64_t>(regMode & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT);
}

// The bcast peer range starts at the sentinels init.cc:872 uses, so a min/max update is not a no-op.
class TaskPostTuning_AgvScene {
 public:
  explicit TaskPostTuning_AgvScene(ncclResult_t preconnectResult = ncclSuccess)
    : planPeers_(kRanks), scene_(kRanks, kAgvRank),
      preconnectHook_(g_ncclCollPreconnect, RecordPreconnect(preconnectResult)),
      // The preconnect swaps the capture mode; the fake's default fails it, so answer permissively here.
      captureModeHook_(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; }) {
    struct ncclComm* comm = scene_.comm();
    comm->planner.peers = planPeers_.data();
    comm->planner.bcast_info.minBcastPeer = INT_MAX;
    comm->planner.bcast_info.maxBcastPeer = INT_MIN;
    comm->runtimeConn = true;
    comm->config.minCTAs = kCommMinCTAs;
    comm->config.maxCTAs = kCommMaxCTAs;
    comm->config.nvlsCTAs = kCommNvlsCTAs;
    comm->config.cgaClusterSize = kCommCgaClusterSize;
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskColl);
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskBcast);
    ncclIntruQueueConstruct(&comm->planner.collTaskQueue);
    ncclIntruQueueConstruct(&comm->planner.collWorkQueue);
    ncclIntruQueueConstruct(&comm->planner.collCleanupQueue);
    tInfo_ = scene_.NewTuningInfo(scene_.NewAllGatherV());
    agv()->sendbuff = TaskPrep_Addr(kAgvSendBase);
    for (int root = 0; root < kRanks; root++) {
      agv()->recvbuff[root] = TaskPrep_Addr(kAgvRecvBase + root);
      agv()->counts[root] = kAgvNoCount;
    }
  }

  struct ncclComm* comm() { return scene_.comm(); }
  TaskPrepScene* scene() { return &scene_; }
  struct ncclTaskTuningInfo* tInfo() { return tInfo_; }
  struct ncclRawTaskAllGatherV* agv() { return &tInfo_->raw->allGatherV; }
  struct ncclKernelPlanner* planner() { return &comm()->planner; }

  const TaskPostTuning_PreconnectLog& preconnect() const { return preconnect_; }

  ncclResult_t RunBroadcastTask(int root) { return postTuneAllGatherVEnqueueBroadcastTask(comm(), agv(), root); }
  ncclResult_t RunBcastTasks() { return postTuneAllGatherVEnqueueBcastTasks(comm(), tInfo_); }

  std::vector<struct ncclTaskColl*> CollTasks() {
    std::vector<struct ncclTaskColl*> tasks;
    for (struct ncclTaskColl* task = ncclIntruQueueHead(&planner()->collTaskQueue); task != nullptr;
         task = task->next) {
      tasks.push_back(task);
    }
    return tasks;
  }

  std::vector<struct ncclTaskBcast*> BcastTasks(int peer) {
    std::vector<struct ncclTaskBcast*> tasks;
    for (struct ncclTaskBcast* task = ncclIntruQueueHead(&planner()->peers[peer].bcastQueue); task != nullptr;
         task = task->next) {
      tasks.push_back(task);
    }
    return tasks;
  }

  size_t WorkNodes() {
    size_t nodes = 0;
    for (struct ncclWorkList* node = ncclIntruQueueHead(&planner()->collWorkQueue); node != nullptr;
         node = node->next) {
      nodes += 1;
    }
    return nodes;
  }

  struct ncclTaskBcast* OnlyBcast(int peer) {
    const std::vector<struct ncclTaskBcast*> tasks = BcastTasks(peer);
    EXPECT_EQ(1u, tasks.size());
    return tasks.empty() ? nullptr : tasks[0];
  }

  const struct ncclTaskColl* OnlyColl() {
    static const struct ncclTaskColl kNoTask = {};
    const std::vector<struct ncclTaskColl*> tasks = CollTasks();
    EXPECT_EQ(1u, tasks.size());
    if (tasks.size() != 1u) return &kNoTask;
    return tasks[0];
  }

 private:
  // Owns the log and the hook so each drive site is one line, the way TaskPostTuning_LegacyDrive owns its.
  std::function<ncclResult_t(struct ncclComm*, bool*)> RecordPreconnect(ncclResult_t result) {
    return [this, result](struct ncclComm* comm, bool* algoNeedConnect) {
      preconnect_.comm = comm;
      std::memcpy(preconnect_.requested, algoNeedConnect, sizeof(preconnect_.requested));
      preconnect_.collTasksAtCall = static_cast<int>(CollTasks().size());
      preconnect_.workNodesAtCall = WorkNodes();
      preconnect_.calls += 1;
      return result;
    };
  }

  // Declared before scene_ so it outlives ~TaskPrepScene, matching TaskPrepScene.h:214's own reasoning.
  std::vector<ncclKernelPlanner::Peer> planPeers_;
  TaskPrepScene scene_;
  struct ncclTaskTuningInfo* tInfo_;
  TaskPostTuning_PreconnectLog preconnect_;
  ScopedHook<ncclResult_t(struct ncclComm*, bool*)> preconnectHook_;
  ScopedHook<hipError_t(hipStreamCaptureMode*)> captureModeHook_;
};

struct TaskPostTuning_AlgoInfoLog {
  struct ncclComm* comm = nullptr;
  struct ncclTaskColl* task = nullptr;
  int collNetSupport = -1;
  int nvlsSupport = -1;
  int nTasksPerChannel = -1;
  ncclSimInfo_t* simInfo = PoisonedSimInfoAddress();
  int calls = 0;

  static ncclSimInfo_t* PoisonedSimInfoAddress() { return reinterpret_cast<ncclSimInfo_t*>(kAgvSendBase); }
};

// The selector and the registrar answer permissively so a test only has to break the arm it is about.
class TaskPostTuning_AgvHooks {
 public:
  explicit TaskPostTuning_AgvHooks(int algo = NCCL_ALGO_RING, int proto = NCCL_PROTO_SIMPLE,
                                   ncclResult_t algoResult = ncclSuccess)
    : algoInfo_(g_ncclGetAlgoInfo,
                [this, algo, proto, algoResult](struct ncclComm* comm, struct ncclTaskColl* task, int collNetSupport,
                                                int nvlsSupport, int nTasksPerChannel, ncclSimInfo_t* simInfo) {
                  algoLog_.comm = comm;
                  algoLog_.task = task;
                  algoLog_.collNetSupport = collNetSupport;
                  algoLog_.nvlsSupport = nvlsSupport;
                  algoLog_.nTasksPerChannel = nTasksPerChannel;
                  algoLog_.simInfo = simInfo;
                  algoLog_.calls += 1;
                  task->algorithm = algo;
                  task->protocol = proto;
                  return algoResult;
                }),
      coll_(g_ncclRegisterCollBuffers, TaskPostTuning_RecordCollRegistration(&collLog_, kRegistrationNeedsConnect)),
      profiler_(g_profilerPluginLoaded, [] { return false; }) {
    ncclDevFuncNameToId[TaskPostTuning_BroadcastDevFuncKey(proto)] = kAgvBroadcastDevFuncId;
  }

  const TaskPostTuning_AlgoInfoLog& algoLog() const { return algoLog_; }
  const TaskPostTuning_CollRegistrationLog& collLog() const { return collLog_; }

 private:
  TaskPostTuning_AlgoInfoLog algoLog_;
  TaskPostTuning_CollRegistrationLog collLog_;
  ScopedHook<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int, int, int, ncclSimInfo_t*)> algoInfo_;
  ScopedHook<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, void**, void**, ncclCommCallbackQueue*, bool*)> coll_;
  ScopedHook<bool()> profiler_;
};

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnsureRingConnected_NoRuntimeConnection_LeavesTheRingUnmarkedAndConnectsNothing) {
  TaskPostTuning_AgvScene agv;
  agv.comm()->runtimeConn = false;

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVEnsureRingConnected(agv.comm()));

  EXPECT_EQ(0, agv.preconnect().calls);
  EXPECT_FALSE(agv.comm()->initAlgoChannels[NCCL_ALGO_RING]);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnsureRingConnected_RingAlreadyInitialized_ConnectsNothing) {
  TaskPostTuning_AgvScene agv;
  agv.comm()->initAlgoChannels[NCCL_ALGO_RING] = true;

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVEnsureRingConnected(agv.comm()));

  EXPECT_EQ(0, agv.preconnect().calls);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnsureRingConnected_FreshRing_MarksItInitializedAndConnectsOnlyTheRing) {
  TaskPostTuning_AgvScene agv;

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVEnsureRingConnected(agv.comm()));

  EXPECT_EQ(1, agv.preconnect().calls);
  EXPECT_EQ(agv.comm(), agv.preconnect().comm);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(agv.preconnect().requested, {NCCL_ALGO_RING}));
  EXPECT_TRUE(agv.comm()->initAlgoChannels[NCCL_ALGO_RING]);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnsureRingConnected_CalledAgainAfterMarkingTheRing_ConnectsOnlyOnce) {
  TaskPostTuning_AgvScene agv;

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVEnsureRingConnected(agv.comm()));
  ASSERT_EQ(ncclSuccess, postTuneAllGatherVEnsureRingConnected(agv.comm()));

  EXPECT_EQ(1, agv.preconnect().calls);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnsureRingConnected_FreshRing_ConnectsUnderRelaxedCaptureMode) {
  TaskPostTuning_AgvScene agv;
  std::vector<hipStreamCaptureMode> requested;
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [&](hipStreamCaptureMode* m) {
    requested.push_back(*m);
    *m = hipStreamCaptureModeGlobal;
    return hipSuccess;
  });
  int swapsAtPreconnect = -1;
  ScopedHook preconnect(g_ncclCollPreconnect, [&](struct ncclComm*, bool*) {
    swapsAtPreconnect = mode.calls.load();
    return ncclSuccess;
  });

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVEnsureRingConnected(agv.comm()));

  EXPECT_EQ(1, swapsAtPreconnect);
  const std::vector<hipStreamCaptureMode> expected = {hipStreamCaptureModeRelaxed, hipStreamCaptureModeGlobal};
  EXPECT_EQ(expected, requested);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnsureRingConnected_PreconnectFails_PropagatesWithTheRingAlreadyMarked) {
  TaskPostTuning_AgvScene agv(ncclSystemError);

  EXPECT_EQ(ncclSystemError, postTuneAllGatherVEnsureRingConnected(agv.comm()));

  EXPECT_EQ(1, agv.preconnect().calls);
  EXPECT_TRUE(agv.comm()->initAlgoChannels[NCCL_ALGO_RING]);
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBroadcastTask_AnyRoot_MaterializesABroadcastCollTaskFromThatRootsSlice) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  const std::vector<struct ncclTaskColl*> tasks = agv.CollTasks();
  ASSERT_EQ(1u, tasks.size());
  EXPECT_EQ(ncclFuncBroadcast, tasks[0]->func);
  EXPECT_EQ(TaskPrep_Addr(kAgvRecvBase + kAgvMidRoot), tasks[0]->recvbuff);
  EXPECT_EQ(kAgvMidCount, tasks[0]->count);
  EXPECT_EQ(kAgvMidRoot, tasks[0]->root);
  EXPECT_EQ(ncclInt8, tasks[0]->datatype);
  EXPECT_EQ(kAgvMidCount * kSingleTrafficPerByte, tasks[0]->trafficBytes);
  EXPECT_EQ(ncclSum, tasks[0]->opHost);
  EXPECT_EQ(kAgvBroadcastDevFuncId, tasks[0]->devFuncId);
  EXPECT_EQ(BROADCAST_CHUNKSTEPS, tasks[0]->chunkSteps);
  EXPECT_EQ(BROADCAST_SLICESTEPS, tasks[0]->sliceSteps);
  EXPECT_EQ(1, agv.planner()->nTasksColl);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_RootIsThisRank_SendsFromTheAllGatherVSourceBuffer) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  agv.agv()->counts[kAgvOwnRoot] = kAgvOwnCount;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvOwnRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(TaskPrep_Addr(kAgvSendBase), agv.OnlyColl()->sendbuff);
  EXPECT_EQ(TaskPrep_Addr(kAgvRecvBase + kAgvOwnRoot), agv.OnlyColl()->recvbuff);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_RootIsAnotherRank_LeavesTheSourceBufferUnset) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(nullptr, agv.OnlyColl()->sendbuff);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_ProfilerEventMaskSet_CarriesItOntoTheTask) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  ncclProfilerEventMask = kProfilerEventMask;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(kProfilerEventMask, agv.OnlyColl()->eActivationMask);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_AnyRoot_SelectsTheAlgorithmForTheTaskItJustBuilt) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  ScopedHook collNet(g_getCollNetSupport, [](struct ncclComm*, struct ncclTaskColl*, int* out) {
    *out = kCollnetAvailable;
    return ncclSuccess;
  });
  agv.comm()->nvlsSupport = true;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(1, hooks.algoLog().calls);
  EXPECT_EQ(agv.comm(), hooks.algoLog().comm);
  EXPECT_EQ(agv.OnlyColl(), hooks.algoLog().task);
  EXPECT_EQ(kCollnetAvailable, hooks.algoLog().collNetSupport);
  EXPECT_EQ(kNoNvlsSupport, hooks.algoLog().nvlsSupport);
  EXPECT_EQ(kOneTaskPerChannel, hooks.algoLog().nTasksPerChannel);
  EXPECT_EQ(nullptr, hooks.algoLog().simInfo);
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBroadcastTask_EveryAlgorithm_SetsTheNvlsAndCollnetFlagsThatAlgorithmNeeds) {
  struct Expectation {
    int algorithm;
    int nNodes;
    uint32_t isNvls;
    uint32_t isCollnet;
  };
  const Expectation expectations[] = {
    {NCCL_ALGO_RING, kSingleNode, 0u, 0u},          {NCCL_ALGO_TREE, kMultiNode, 0u, 0u},
    {NCCL_ALGO_PAT, kMultiNode, 0u, 0u},            {NCCL_ALGO_NVLS, kSingleNode, 1u, 0u},
    {NCCL_ALGO_NVLS, kMultiNode, 1u, 1u},           {NCCL_ALGO_NVLS_TREE, kMultiNode, 1u, 0u},
    {NCCL_ALGO_COLLNET_CHAIN, kSingleNode, 0u, 1u}, {NCCL_ALGO_COLLNET_DIRECT, kSingleNode, 0u, 1u},
  };
  for (const Expectation& expectation : expectations) {
    TaskPostTuning_AgvScene agv;
    TaskPostTuning_AgvHooks hooks(expectation.algorithm);
    agv.comm()->nNodes = expectation.nNodes;

    ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot)) << expectation.algorithm;

    ASSERT_EQ(1u, agv.CollTasks().size()) << expectation.algorithm;
    EXPECT_EQ(expectation.isNvls, agv.OnlyColl()->isNvls) << expectation.algorithm;
    EXPECT_EQ(expectation.isCollnet, agv.OnlyColl()->isCollnet) << expectation.algorithm;
  }
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_LatencyProtocol_QuadruplesTheTrafficEstimate) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks(NCCL_ALGO_RING, NCCL_PROTO_LL);
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(kAgvMidCount * kLlTrafficMultiplier, agv.OnlyColl()->trafficBytes);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_EveryOtherProtocol_LeavesTheTrafficEstimateAlone) {
  for (int proto : {NCCL_PROTO_LL128, NCCL_PROTO_SIMPLE}) {
    TaskPostTuning_AgvScene agv;
    TaskPostTuning_AgvHooks hooks(NCCL_ALGO_RING, proto);
    agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

    ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot)) << proto;

    ASSERT_EQ(1u, agv.CollTasks().size()) << proto;
    EXPECT_EQ(kAgvMidCount, agv.OnlyColl()->trafficBytes) << proto;
  }
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_AnyRoot_RegistersTheBuffersBeforeEnqueueingTheWork) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  size_t workNodesAtRegister = 1u;
  TaskPostTuning_CollRegistrationLog collLog;
  ScopedHook collHook(g_ncclRegisterCollBuffers, [&](struct ncclComm* comm, struct ncclTaskColl* task,
                                                     void** regBufSend, void** regBufRecv,
                                                     ncclCommCallbackQueue* cleanupQueue, bool* needConnect) {
    workNodesAtRegister = agv.WorkNodes();
    return TaskPostTuning_RecordCollRegistration(&collLog, kRegistrationNeedsConnect)(
      comm, task, regBufSend, regBufRecv, cleanupQueue, needConnect);
  });

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(1, collLog.calls);
  EXPECT_EQ(agv.comm(), collLog.comm);
  EXPECT_EQ(agv.OnlyColl(), collLog.task);
  EXPECT_EQ(&agv.planner()->collCleanupQueue, collLog.cleanupQueue);
  EXPECT_TRUE(collLog.needConnectOnEntry);
  EXPECT_EQ(0u, workNodesAtRegister);
  EXPECT_EQ(1u, agv.WorkNodes());
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBroadcastTask_CollnetSupportLookupFails_PropagatesWithoutSelectingAnAlgorithm) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  ScopedHook collNet(g_getCollNetSupport,
                     [](struct ncclComm*, struct ncclTaskColl*, int*) { return ncclInvalidUsage; });

  EXPECT_EQ(ncclInvalidUsage, agv.RunBroadcastTask(kAgvMidRoot));

  EXPECT_EQ(0, hooks.algoLog().calls);
  EXPECT_TRUE(agv.CollTasks().empty());
  EXPECT_EQ(0, agv.planner()->nTasksColl);
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBroadcastTask_AlgorithmSelectionFails_PropagatesWithoutRegisteringOrEnqueueing) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE, ncclInvalidArgument);

  EXPECT_EQ(ncclInvalidArgument, agv.RunBroadcastTask(kAgvMidRoot));

  EXPECT_EQ(0, hooks.collLog().calls);
  EXPECT_TRUE(agv.CollTasks().empty());
  EXPECT_EQ(0u, agv.WorkNodes());
  EXPECT_EQ(0, agv.planner()->nTasksColl);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_RegistrationFails_PropagatesWithoutEnqueueingTheTask) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  TaskPostTuning_CollRegistrationLog collLog;
  ScopedHook coll(g_ncclRegisterCollBuffers,
                  TaskPostTuning_RecordCollRegistration(&collLog, kRegistrationNeedsConnect, ncclSystemError));

  EXPECT_EQ(ncclSystemError, agv.RunBroadcastTask(kAgvMidRoot));

  EXPECT_TRUE(agv.CollTasks().empty());
  EXPECT_EQ(0u, agv.WorkNodes());
  EXPECT_EQ(0, agv.planner()->nTasksColl);
}

// enqueue.cc:612-615 seeds the lowered broadcast from comm->config; task_posttuning.cc:783 has no equivalent.
TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBroadcastTask_AnyRoot_CurrentlyLeavesEveryResourceCapAtZero) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(kUnsetResourceCap, agv.OnlyColl()->minCTAs);
  EXPECT_EQ(kUnsetResourceCap, agv.OnlyColl()->maxCTAs);
  EXPECT_EQ(kUnsetResourceCap, agv.OnlyColl()->nvlsCTAs);
  EXPECT_EQ(kUnsetResourceCap, agv.OnlyColl()->cgaClusterSize);
}

TEST_F(TaskPostTuningMicrotest, DISABLED_AllGatherVEnqueueBroadcastTask_AnyRoot_InheritsTheCommsResolvedResourceCaps) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;

  ASSERT_EQ(ncclSuccess, agv.RunBroadcastTask(kAgvMidRoot));

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(kCommMinCTAs, agv.OnlyColl()->minCTAs);
  EXPECT_EQ(kCommMaxCTAs, agv.OnlyColl()->maxCTAs);
  EXPECT_EQ(kCommNvlsCTAs, agv.OnlyColl()->nvlsCTAs);
  EXPECT_EQ(kCommCgaClusterSize, agv.OnlyColl()->cgaClusterSize);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_RawIsNotAnAllGatherV_ReportsAnInternalError) {
  TaskPostTuning_AgvScene agv;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;
  agv.tInfo()->raw->kind = ncclTaskKindColl;

  EXPECT_EQ(ncclInternalError, agv.RunBcastTasks());

  EXPECT_EQ(0, agv.preconnect().calls);
  EXPECT_NE(nullptr, agv.tInfo()->raw);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_FuncIsNotAllGatherV_ReportsAnInternalError) {
  TaskPostTuning_AgvScene agv;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;
  agv.agv()->func = ncclFuncAllGather;

  EXPECT_EQ(ncclInternalError, agv.RunBcastTasks());

  EXPECT_EQ(0, agv.preconnect().calls);
  EXPECT_NE(nullptr, agv.tInfo()->raw);
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBcastTasks_EveryRootContributesNothing_ReleasesTheRawWithoutConnecting) {
  TaskPostTuning_AgvScene agv;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(0, agv.preconnect().calls);
  EXPECT_EQ(nullptr, agv.tInfo()->raw);
  EXPECT_EQ(0, agv.planner()->nTasksBcast);
  EXPECT_EQ(0, agv.planner()->nTasksColl);
  EXPECT_EQ(kNoBcastPeers, agv.planner()->bcast_info.BcastPeers);
  EXPECT_EQ(INT_MAX, agv.planner()->bcast_info.minBcastPeer);
  EXPECT_EQ(INT_MIN, agv.planner()->bcast_info.maxBcastPeer);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_ExactlyOneRootContributes_LowersItIntoABroadcastCollTask) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  ASSERT_EQ(1u, agv.CollTasks().size());
  EXPECT_EQ(kAgvMidRoot, agv.OnlyColl()->root);
  EXPECT_EQ(kAgvMidCount, agv.OnlyColl()->count);
  EXPECT_EQ(1, agv.planner()->nTasksColl);
  EXPECT_EQ(0, agv.planner()->nTasksBcast);
  EXPECT_TRUE(agv.BcastTasks(kAgvMidRoot).empty());
  EXPECT_EQ(nullptr, agv.tInfo()->raw);
  EXPECT_EQ(kNoBcastPeers, agv.planner()->bcast_info.BcastPeers);
  EXPECT_EQ(INT_MAX, agv.planner()->bcast_info.minBcastPeer);
  EXPECT_EQ(INT_MIN, agv.planner()->bcast_info.maxBcastPeer);
}

// The nRoots == 1 arm lowers to a coll task, yet task_posttuning.cc:838 already preconnected the ring.
TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_ExactlyOneRootContributes_ConnectsTheRingBeforeLowering) {
  TaskPostTuning_AgvScene agv;
  TaskPostTuning_AgvHooks hooks;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(1, agv.preconnect().calls);
  EXPECT_TRUE(TaskPostTuning_FlagsSetExactly(agv.preconnect().requested, {NCCL_ALGO_RING}));
  EXPECT_EQ(0, agv.preconnect().collTasksAtCall);
}

// The nRoots == 1 arm's own failure must propagate through the outer NCCLCHECK without releasing the raw.
TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBcastTasks_ExactlyOneRootContributes_LoweringFailurePropagatesWithoutReleasingTheRaw) {
  TaskPostTuning_AgvScene agv;
  ScopedHook collNet(g_getCollNetSupport,
                     [](struct ncclComm*, struct ncclTaskColl*, int*) { return ncclInvalidUsage; });
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  EXPECT_EQ(ncclInvalidUsage, agv.RunBcastTasks());

  EXPECT_NE(nullptr, agv.tInfo()->raw);
  EXPECT_TRUE(agv.CollTasks().empty());
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBcastTasks_SeveralRootsContribute_EnqueueOneBcastTaskOnEachRootsQueue) {
  TaskPostTuning_AgvScene agv;
  agv.agv()->counts[kAgvFirstRoot] = kAgvFirstCount;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;
  agv.agv()->counts[kAgvLastRoot] = kAgvLastCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(3, agv.planner()->nTasksBcast);
  EXPECT_EQ(0, agv.planner()->nTasksColl);
  EXPECT_TRUE(agv.CollTasks().empty());
  const struct ncclTaskBcast* first = agv.OnlyBcast(kAgvFirstRoot);
  const struct ncclTaskBcast* mid = agv.OnlyBcast(kAgvMidRoot);
  const struct ncclTaskBcast* last = agv.OnlyBcast(kAgvLastRoot);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, mid);
  ASSERT_NE(nullptr, last);
  EXPECT_EQ(kAgvFirstCount, first->count);
  EXPECT_EQ(kAgvMidCount, mid->count);
  EXPECT_EQ(kAgvLastCount, last->count);
  EXPECT_TRUE(agv.BcastTasks(kAgvOwnRoot).empty());
  EXPECT_EQ(nullptr, agv.tInfo()->raw);
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBcastTasks_SeveralRootsContribute_CarryEachRootsSliceOntoItsBcastTask) {
  TaskPostTuning_AgvScene agv;
  ncclProfilerEventMask = kProfilerEventMask;
  agv.agv()->counts[kAgvOwnRoot] = kAgvOwnCount;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  const struct ncclTaskBcast* own = agv.OnlyBcast(kAgvOwnRoot);
  const struct ncclTaskBcast* other = agv.OnlyBcast(kAgvMidRoot);
  ASSERT_NE(nullptr, own);
  ASSERT_NE(nullptr, other);
  EXPECT_EQ(ncclFuncAllGatherV, own->func);
  EXPECT_EQ(TaskPrep_Addr(kAgvSendBase), own->sendbuff);
  EXPECT_EQ(TaskPrep_Addr(kAgvRecvBase + kAgvOwnRoot), own->recvbuff);
  EXPECT_EQ(kAgvOwnRoot, own->root);
  EXPECT_EQ(ncclInt8, own->datatype);
  EXPECT_EQ(kProfilerEventMask, own->eActivationMask);
  EXPECT_EQ(nullptr, other->sendbuff);
  EXPECT_EQ(kAgvMidRoot, other->root);
  EXPECT_EQ(TaskPrep_Addr(kAgvRecvBase + kAgvMidRoot), other->recvbuff);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_RootsContributingNothing_AreSkipped) {
  TaskPostTuning_AgvScene agv;
  agv.agv()->counts[kAgvFirstRoot] = kAgvFirstCount;
  agv.agv()->counts[kAgvLastRoot] = kAgvLastCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(2, agv.planner()->nTasksBcast);
  EXPECT_TRUE(agv.BcastTasks(kAgvOwnRoot).empty());
  EXPECT_TRUE(agv.BcastTasks(kAgvMidRoot).empty());
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBcastTasks_SeveralRootsContribute_WidenThePeerRangeAndCountEachFreshPeer) {
  TaskPostTuning_AgvScene agv;
  agv.agv()->counts[kAgvOwnRoot] = kAgvOwnCount;
  agv.agv()->counts[kAgvLastRoot] = kAgvLastCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(kAgvOwnRoot, agv.planner()->bcast_info.minBcastPeer);
  EXPECT_EQ(kAgvLastRoot, agv.planner()->bcast_info.maxBcastPeer);
  EXPECT_EQ(2, agv.planner()->bcast_info.BcastPeers);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_RootThatAlreadyHasAQueuedBcast_IsNotCountedAgain) {
  TaskPostTuning_AgvScene agv;
  struct ncclTaskBcast* existing =
    ncclMemoryPoolAlloc<struct ncclTaskBcast>(&agv.comm()->memPool_ncclTaskBcast, &agv.comm()->memPermanent);
  ncclIntruQueueEnqueue(&agv.planner()->peers[kAgvMidRoot].bcastQueue, existing);
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;
  agv.agv()->counts[kAgvLastRoot] = kAgvLastCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(1, agv.planner()->bcast_info.BcastPeers);
  EXPECT_EQ(2u, agv.BcastTasks(kAgvMidRoot).size());
  EXPECT_EQ(existing, agv.BcastTasks(kAgvMidRoot)[0]);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVEnqueueBcastTasks_SeveralRootsContribute_ConnectTheRingOnceBeforeAnyTask) {
  TaskPostTuning_AgvScene agv;
  int bcastTasksAtConnect = -1;
  ScopedHook preconnectHook(g_ncclCollPreconnect, [&](struct ncclComm*, bool*) {
    bcastTasksAtConnect = agv.planner()->nTasksBcast;
    return ncclSuccess;
  });
  agv.agv()->counts[kAgvFirstRoot] = kAgvFirstCount;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  ASSERT_EQ(ncclSuccess, agv.RunBcastTasks());

  EXPECT_EQ(1, preconnectHook.calls);
  EXPECT_EQ(0, bcastTasksAtConnect);
  EXPECT_EQ(2, agv.planner()->nTasksBcast);
}

TEST_F(TaskPostTuningMicrotest,
       AllGatherVEnqueueBcastTasks_RingConnectFails_PropagatesWithoutEnqueueingOrReleasingTheRaw) {
  TaskPostTuning_AgvScene agv(ncclSystemError);
  agv.agv()->counts[kAgvFirstRoot] = kAgvFirstCount;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;

  EXPECT_EQ(ncclSystemError, agv.RunBcastTasks());

  EXPECT_EQ(0, agv.planner()->nTasksBcast);
  EXPECT_NE(nullptr, agv.tInfo()->raw);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVTasks_EmptyQueue_MaterializesNothing) {
  TaskPostTuning_AgvScene agv;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVTasks(agv.comm(), &queue));

  EXPECT_EQ(0, agv.planner()->nTasksBcast);
  EXPECT_TRUE(ncclIntruQueueEmpty(&queue));
}

// Both entries drop a slice on kAgvMidRoot, so a reversed drain order swaps which count lands at the head.
TEST_F(TaskPostTuningMicrotest, AllGatherVTasks_QueuedEntries_LowerEachInQueueOrderAndDrainTheQueue) {
  TaskPostTuning_AgvScene agv;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  agv.agv()->counts[kAgvFirstRoot] = kAgvFirstCount;
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;
  struct ncclTaskTuningInfo* second = agv.scene()->NewTuningInfo(agv.scene()->NewAllGatherV());
  second->raw->allGatherV.recvbuff[kAgvMidRoot] = TaskPrep_Addr(kAgvRecvBase + kAgvMidRoot);
  second->raw->allGatherV.counts[kAgvMidRoot] = kAgvLastCount;
  second->raw->allGatherV.recvbuff[kAgvLastRoot] = TaskPrep_Addr(kAgvRecvBase + kAgvLastRoot);
  second->raw->allGatherV.counts[kAgvLastRoot] = kAgvOwnCount;
  ncclIntruQueueEnqueue(&queue, agv.tInfo());
  ncclIntruQueueEnqueue(&queue, second);

  ASSERT_EQ(ncclSuccess, postTuneAllGatherVTasks(agv.comm(), &queue));

  EXPECT_TRUE(ncclIntruQueueEmpty(&queue));
  EXPECT_EQ(4, agv.planner()->nTasksBcast);
  EXPECT_EQ(1, agv.preconnect().calls);
  EXPECT_EQ(nullptr, agv.tInfo()->raw);
  EXPECT_EQ(nullptr, second->raw);
  const std::vector<struct ncclTaskBcast*> midTasks = agv.BcastTasks(kAgvMidRoot);
  ASSERT_EQ(2u, midTasks.size());
  EXPECT_EQ(kAgvMidCount, midTasks[0]->count);
  EXPECT_EQ(kAgvLastCount, midTasks[1]->count);
}

TEST_F(TaskPostTuningMicrotest, AllGatherVTasks_AnEntryFails_PropagatesAndLeavesTheRestQueued) {
  TaskPostTuning_AgvScene agv;
  TaskTuningInfoQueue queue;
  ncclIntruQueueConstruct(&queue);
  agv.agv()->counts[kAgvMidRoot] = kAgvMidCount;
  agv.agv()->func = ncclFuncAllGather;
  struct ncclTaskTuningInfo* second = agv.scene()->NewTuningInfo(agv.scene()->NewAllGatherV());
  ncclIntruQueueEnqueue(&queue, agv.tInfo());
  ncclIntruQueueEnqueue(&queue, second);

  EXPECT_EQ(ncclInternalError, postTuneAllGatherVTasks(agv.comm(), &queue));

  EXPECT_EQ(second, ncclIntruQueueHead(&queue));
  EXPECT_NE(nullptr, second->raw);
}

constexpr int kSymKernelId = 3;
constexpr int kSecondSymKernelId = 2;
constexpr int kSymKernelIdBelowRange = -1;
constexpr int kSymKernelIdAtTheCount = ncclSymkKernelId_Count;
constexpr int kTopSymKernelId = ncclSymkKernelId_Count - 1;
constexpr int kSymChannels = 5;
constexpr int kSymWarps = 7;
constexpr uint32_t kSymLast = 1;
constexpr uintptr_t kSymSendWindow = 0x310000;
constexpr uintptr_t kSymRecvWindow = 0x420000;
constexpr uint32_t kNoKernelArgumentSpace = 0;
const uint32_t kOneWorkArgumentSpace =
  static_cast<uint32_t>(ncclSymkDevWorkArgs::calcArgsSize(MAXCHANNELS, 1, false));

struct TaskPostTuning_SymConvertLog {
  struct ncclComm* comm = nullptr;
  std::vector<struct ncclTaskColl*> tasks;
};

class TaskPostTuning_SymDrive {
 public:
  TaskPostTuning_SymDrive() {
    struct ncclComm* comm = scene_.comm();
    ncclIntruQueueConstruct(&queue_);
    ncclIntruQueueConstruct(&comm->argsInfoQueue);
    ncclIntruQueueConstruct(&comm->planner.collSymTaskQueue);
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskColl);
    comm->workArgsBytes = kOneWorkArgumentSpace;
    probe_ = scene_.NewColl(ncclFuncAllReduce);
  }

  struct ncclTaskTuningInfo* Add(int symKernelId) {
    const ncclCollConfig_t unsetConfig = NCCL_COLLCONFIG_INITIALIZER;
    struct ncclRawTask* raw = scene_.NewColl(ncclFuncAllReduce);
    raw->coll.collConfig = unsetConfig;
    struct ncclTaskTuningInfo* tInfo = scene_.NewTuningInfo(raw);
    tInfo->tuningOut.valid = kTunedValid;
    tInfo->tuningOut.symKernelId = symKernelId;
    tInfo->tuningOut.nChannels = kSymChannels;
    tInfo->tuningOut.maxChannels = kTunedMaxChannels;
    tInfo->tuningOut.nWarps = kSymWarps;
    ncclIntruQueueEnqueue(&queue_, tInfo);
    return tInfo;
  }

  struct ncclComm* comm() { return scene_.comm(); }
  TaskPrepScene* scene() { return &scene_; }
  TaskTuningInfoQueue* queue() { return &queue_; }
  const void* sendbuff() { return probe_->coll.sendbuff; }
  const void* recvbuff() { return probe_->coll.recvbuff; }
  ncclResult_t Run() { return postTuneSymTasks(comm(), &queue_); }

  std::vector<struct ncclTaskColl*> SymTasks() {
    std::vector<struct ncclTaskColl*> tasks;
    for (struct ncclTaskColl* task = ncclIntruQueueHead(&comm()->planner.collSymTaskQueue); task != nullptr;
         task = task->next) {
      tasks.push_back(task);
    }
    return tasks;
  }

 private:
  TaskPrepScene scene_;
  TaskTuningInfoQueue queue_;
  struct ncclRawTask* probe_;
};

// The two windows differ so a crossed lookup dies, and the conversion records rather than performs.
class TaskPostTuning_SymHooks {
 public:
  TaskPostTuning_SymHooks(const void* sendbuff, const void* recvbuff)
    : sendbuff_(sendbuff),
      recvbuff_(recvbuff),
      devr_(g_devrFindWindow,
            [this](struct ncclComm*, void const* ptr, struct ncclDevrWindow** out) {
              lookups_.push_back(ptr);
              *out = ptr == sendbuff_ ? SendWindow() : (ptr == recvbuff_ ? RecvWindow() : nullptr);
              return ncclSuccess;
            }),
      convert_(g_convertSymTaskDevOp, [this](struct ncclComm* comm, struct ncclTaskColl* task) {
        convertLog_.comm = comm;
        convertLog_.tasks.push_back(task);
      }) {}

  static struct ncclDevrWindow* SendWindow() { return reinterpret_cast<struct ncclDevrWindow*>(kSymSendWindow); }
  static struct ncclDevrWindow* RecvWindow() { return reinterpret_cast<struct ncclDevrWindow*>(kSymRecvWindow); }
  const std::vector<const void*>& lookups() const { return lookups_; }
  const TaskPostTuning_SymConvertLog& convertLog() const { return convertLog_; }

 private:
  const void* sendbuff_;
  const void* recvbuff_;
  std::vector<const void*> lookups_;
  TaskPostTuning_SymConvertLog convertLog_;
  ScopedHook<ncclResult_t(struct ncclComm*, void const*, struct ncclDevrWindow**)> devr_;
  ScopedHook<void(struct ncclComm*, struct ncclTaskColl*)> convert_;
};

TEST_F(TaskPostTuningMicrotest, SymTasks_EmptyQueue_SkipsInitializationAndStillChecksTheQueuedArguments) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  TaskPostTuning_ArgsInfoQueue args(drive.scene());
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void*, int) { return ncclSuccess; });
  ScopedHook init(g_symkInitOnce, [](struct ncclComm*) { return ncclSuccess; });
  args.Enqueue(0);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(0, init.calls);
  EXPECT_EQ(1, allGather.calls);
  EXPECT_TRUE(ncclIntruQueueEmpty(&drive.comm()->argsInfoQueue));
  EXPECT_TRUE(drive.SymTasks().empty());
}

TEST_F(TaskPostTuningMicrotest, SymTasks_QueuedTasks_InitializeSymmetricKernelsBeforeCheckingTheQueuedArguments) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  TaskPostTuning_ArgsInfoQueue args(drive.scene());
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void*, int) { return ncclSuccess; });
  struct ncclComm* initComm = nullptr;
  bool argsStillQueuedAtInit = false;
  ScopedHook init(g_symkInitOnce, [&](struct ncclComm* comm) {
    initComm = comm;
    argsStillQueuedAtInit = !ncclIntruQueueEmpty(&drive.comm()->argsInfoQueue);
    return ncclSuccess;
  });
  drive.Add(kSymKernelId);
  args.Enqueue(0);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1, init.calls);
  EXPECT_EQ(drive.comm(), initComm);
  EXPECT_TRUE(argsStillQueuedAtInit);
}

TEST_F(TaskPostTuningMicrotest, SymTasks_InitializationFails_PropagatesWithoutCheckingTheQueuedArguments) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_ArgsInfoQueue args(drive.scene());
  ScopedHook init(g_symkInitOnce, [](struct ncclComm*) { return ncclSystemError; });
  drive.Add(kSymKernelId);
  args.Enqueue(0);

  EXPECT_EQ(ncclSystemError, drive.Run());

  EXPECT_FALSE(ncclIntruQueueEmpty(&drive.comm()->argsInfoQueue));
  EXPECT_TRUE(drive.SymTasks().empty());
}

TEST_F(TaskPostTuningMicrotest, SymTasks_ArgumentCheckFails_PropagatesWithoutMaterializingAnyTask) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  TaskPostTuning_ArgsInfoQueue args(drive.scene());
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void*, int) { return ncclInvalidUsage; });
  drive.Add(kSymKernelId);
  args.Enqueue(0);

  EXPECT_EQ(ncclInvalidUsage, drive.Run());

  EXPECT_TRUE(drive.SymTasks().empty());
  EXPECT_FALSE(ncclIntruQueueEmpty(drive.queue()));
}

TEST_F(TaskPostTuningMicrotest, SymTasks_TunedEntry_MaterializesACollTaskCarryingTheSymmetricTunerOutput) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  drive.Add(kSymKernelId);

  ASSERT_EQ(ncclSuccess, drive.Run());

  const std::vector<struct ncclTaskColl*> tasks = drive.SymTasks();
  ASSERT_EQ(1u, tasks.size());
  EXPECT_EQ(ncclFuncAllReduce, tasks[0]->func);
  EXPECT_EQ(static_cast<uint32_t>(kSymKernelId), tasks[0]->devFuncId);
  EXPECT_EQ(kSymChannels, tasks[0]->nMaxChannels);
  EXPECT_EQ(kSymWarps, tasks[0]->nWarps);
  EXPECT_EQ(kSymLast, tasks[0]->isSymLast);
  EXPECT_EQ(drive.comm(), hooks.convertLog().comm);
  EXPECT_EQ(std::vector<struct ncclTaskColl*>{tasks[0]}, hooks.convertLog().tasks);
}

TEST_F(TaskPostTuningMicrotest, SymTasks_TunedEntry_ResolvesBothWindowsAndTheirRegistrationType) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  g_symRegType = ncclSymSendRegRecvReg;
  drive.Add(kSymKernelId);

  ASSERT_EQ(ncclSuccess, drive.Run());

  const std::vector<struct ncclTaskColl*> tasks = drive.SymTasks();
  ASSERT_EQ(1u, tasks.size());
  EXPECT_EQ(TaskPostTuning_SymHooks::SendWindow(), tasks[0]->sendWin);
  EXPECT_EQ(TaskPostTuning_SymHooks::RecvWindow(), tasks[0]->recvWin);
  EXPECT_EQ(ncclSymSendRegRecvReg, tasks[0]->winRegType);
  EXPECT_EQ(2u, hooks.lookups().size());
}

// Only the sendbuff lookup fails, so a dropped NCCLCHECK on it would let the recvbuff lookup below it
// paper over the failure and report ncclSuccess instead.
TEST_F(TaskPostTuningMicrotest, SymTasks_WindowLookupFails_PropagatesWithoutEnqueueingTheTask) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  ScopedHook devr(g_devrFindWindow, [&drive](struct ncclComm*, void const* ptr, struct ncclDevrWindow** out) {
    if (ptr == drive.sendbuff()) return ncclInvalidUsage;
    *out = TaskPostTuning_SymHooks::RecvWindow();
    return ncclSuccess;
  });
  drive.Add(kSymKernelId);

  EXPECT_EQ(ncclInvalidUsage, drive.Run());

  EXPECT_TRUE(drive.SymTasks().empty());
  EXPECT_TRUE(hooks.convertLog().tasks.empty());
}

TEST_F(TaskPostTuningMicrotest, SymTasks_RegistrationTypeLookupFails_PropagatesWithoutEnqueueingTheTask) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  g_getSymRegTypeResult = ncclInvalidUsage;
  drive.Add(kSymKernelId);

  EXPECT_EQ(ncclInvalidUsage, drive.Run());

  EXPECT_TRUE(drive.SymTasks().empty());
  EXPECT_TRUE(hooks.convertLog().tasks.empty());
}

TEST_F(TaskPostTuningMicrotest, SymTasks_TunerMarkedTheEntryInvalid_ReportsAnInternalErrorBeforeResolvingAWindow) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  drive.Add(kSymKernelId)->tuningOut.valid = kInvalidTuning;

  EXPECT_EQ(ncclInternalError, drive.Run());

  EXPECT_TRUE(drive.SymTasks().empty());
  EXPECT_TRUE(hooks.lookups().empty());
}

TEST_F(TaskPostTuningMicrotest, SymTasks_SymKernelIdOutsideTheKernelRange_ReportsAnInternalError) {
  for (int symKernelId : {kSymKernelIdBelowRange, kSymKernelIdAtTheCount}) {
    TaskPostTuning_SymDrive drive;
    TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
    drive.Add(symKernelId);

    EXPECT_EQ(ncclInternalError, drive.Run()) << symKernelId;

    EXPECT_TRUE(drive.SymTasks().empty()) << symKernelId;
    EXPECT_TRUE(hooks.lookups().empty()) << symKernelId;
  }
}

TEST_F(TaskPostTuningMicrotest, SymTasks_SymKernelIdAtEitherEndOfTheKernelRange_IsAccepted) {
  for (int symKernelId : {0, kTopSymKernelId}) {
    TaskPostTuning_SymDrive drive;
    TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
    drive.Add(symKernelId);

    ASSERT_EQ(ncclSuccess, drive.Run()) << symKernelId;

    ASSERT_EQ(1u, drive.SymTasks().size()) << symKernelId;
    EXPECT_EQ(static_cast<uint32_t>(symKernelId), drive.SymTasks()[0]->devFuncId) << symKernelId;
  }
}

TEST_F(TaskPostTuningMicrotest, SymTasks_FillRejectsTheConfig_PropagatesBeforeTheValidityGate) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  struct ncclTaskTuningInfo* rejected = drive.Add(kSymKernelId);
  rejected->raw->coll.collConfig.algSelection = kUnknownAlgSelection;
  rejected->tuningOut.valid = kInvalidTuning;

  EXPECT_EQ(ncclInvalidArgument, drive.Run());

  EXPECT_TRUE(drive.SymTasks().empty());
}

TEST_F(TaskPostTuningMicrotest, SymTasks_SeveralEntries_MaterializeInQueueOrderAndDrainTheQueueReleasingEveryRaw) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  struct ncclTaskTuningInfo* first = drive.Add(kSymKernelId);
  struct ncclTaskTuningInfo* second = drive.Add(kSecondSymKernelId);

  ASSERT_EQ(ncclSuccess, drive.Run());

  const std::vector<struct ncclTaskColl*> tasks = drive.SymTasks();
  ASSERT_EQ(2u, tasks.size());
  EXPECT_EQ(static_cast<uint32_t>(kSymKernelId), tasks[0]->devFuncId);
  EXPECT_EQ(static_cast<uint32_t>(kSecondSymKernelId), tasks[1]->devFuncId);
  EXPECT_TRUE(ncclIntruQueueEmpty(drive.queue()));
  EXPECT_EQ(nullptr, first->raw);
  EXPECT_EQ(nullptr, second->raw);
}

TEST_F(TaskPostTuningMicrotest, SymTasks_LaterEntryIsRejected_LeavesTheEarlierOneMaterializedAndTheRestQueued) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  drive.Add(kSymKernelId);
  drive.Add(kSymKernelIdBelowRange);
  struct ncclTaskTuningInfo* third = drive.Add(kSecondSymKernelId);

  EXPECT_EQ(ncclInternalError, drive.Run());

  EXPECT_EQ(1u, drive.SymTasks().size());
  EXPECT_EQ(third, ncclIntruQueueHead(drive.queue()));
}

// symmetric_sched.cc:170-173 refuses a comm whose kernel args cannot hold one work; there is no twin here.
TEST_F(TaskPostTuningMicrotest, SymTasks_KernelArgumentSpaceTooSmallForOneWork_CurrentlyMaterializesTheTaskAnyway) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  drive.comm()->workArgsBytes = kNoKernelArgumentSpace;
  drive.Add(kSymKernelId);

  ASSERT_EQ(ncclSuccess, drive.Run());

  EXPECT_EQ(1u, drive.SymTasks().size());
}

TEST_F(TaskPostTuningMicrotest, DISABLED_SymTasks_KernelArgumentSpaceTooSmallForOneWork_ReportsAnInternalError) {
  TaskPostTuning_SymDrive drive;
  TaskPostTuning_SymHooks hooks(drive.sendbuff(), drive.recvbuff());
  ScopedHook profiler(g_profilerPluginLoaded, [] { return false; });
  drive.comm()->workArgsBytes = kNoKernelArgumentSpace;
  drive.Add(kSymKernelId);

  EXPECT_EQ(ncclInternalError, drive.Run());

  EXPECT_TRUE(drive.SymTasks().empty());
}

constexpr int kPipelinePeerOutsideTheComm = kRanks;

// Every family's entry is one its own validation rejects, each with a code no neighbour produces.
class TaskPostTuning_Pipeline {
 public:
  TaskPostTuning_Pipeline() : scene_(kRanks, kAgvRank), planPeers_(kRanks) {
    struct ncclComm* comm = scene_.comm();
    TaskPostTuning_ConstructQueues(&ctq_);
    comm->planner.peers = planPeers_.data();
    comm->planner.bcast_info.minBcastPeer = INT_MAX;
    comm->planner.bcast_info.maxBcastPeer = INT_MIN;
    comm->runtimeConn = false;
    ncclIntruQueueConstruct(&comm->argsInfoQueue);
    ncclIntruQueueConstruct(&comm->planner.collSymTaskQueue);
    ncclIntruQueueConstruct(&comm->planner.collTaskQueue);
    ncclIntruQueueConstruct(&comm->planner.collCeTaskQueue);
    ncclIntruQueueConstruct(&comm->planner.collWorkQueue);
    ncclIntruQueueConstruct(&comm->planner.collCleanupQueue);
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskColl);
    ncclMemoryPoolConstruct(&comm->memPool_ncclTaskBcast);
  }

  struct ncclComm* comm() { return scene_.comm(); }
  struct ncclClassifiedTaskQueues* ctq() { return &ctq_; }
  ncclResult_t Run(ncclSimInfo_t* simInfo = nullptr) { return ncclTaskPostTuning(comm(), &ctq_, simInfo); }

  void RejectSym() { ncclIntruQueueEnqueue(&ctq_.symTaskQueue, Coll()); }

  void RejectLegacy() {
    struct ncclTaskTuningInfo* tInfo = Coll();
    tInfo->tuningOut.algo = NCCL_ALGO_RING;
    tInfo->raw->coll.collConfig.algSelection = kUnknownAlgSelection;
    ncclIntruQueueEnqueue(&ctq_.legacyTaskQueue, tInfo);
  }

  void RejectAllGatherV() {
    struct ncclTaskTuningInfo* tInfo = scene_.NewTuningInfo(scene_.NewAllGatherV());
    tInfo->raw->allGatherV.func = ncclFuncAllGather;
    tInfo->raw->allGatherV.counts[kAgvMidRoot] = kAgvMidCount;
    ncclIntruQueueEnqueue(&ctq_.allgathervTaskQueue, tInfo);
  }

  void RejectP2p() {
    struct ncclTaskTuningInfo* tInfo =
      scene_.NewTuningInfo(scene_.NewSendRecv(ncclFuncSend, kPipelinePeerOutsideTheComm));
    ncclIntruQueueEnqueue(&ctq_.p2pTaskQueue, tInfo);
  }

  void RejectRma() {
    struct ncclTaskTuningInfo* tInfo = scene_.NewTuningInfo(scene_.NewRma(ncclFuncAllReduce));
    ncclIntruQueueEnqueue(&ctq_.rmaTaskQueue, tInfo);
  }

  void RejectCe() { ncclIntruQueueEnqueue(&ctq_.ceTaskQueue, Coll()); }

 private:
  struct ncclTaskTuningInfo* Coll() {
    const ncclCollConfig_t unsetConfig = NCCL_COLLCONFIG_INITIALIZER;
    struct ncclRawTask* raw = scene_.NewColl(ncclFuncAllReduce);
    raw->coll.collConfig = unsetConfig;
    return scene_.NewTuningInfo(raw);
  }

  TaskPrepScene scene_;
  std::vector<ncclKernelPlanner::Peer> planPeers_;
  struct ncclClassifiedTaskQueues ctq_;
};

class TaskPostTuning_PipelineHooks {
 public:
  TaskPostTuning_PipelineHooks()
    : symkInit_(g_symkInitOnce, [](struct ncclComm*) { return ncclSystemError; }),
      ceInit_(g_ncclCeInit, [](struct ncclComm*) { return ncclSystemError; }) {}

 private:
  ScopedHook<ncclResult_t(struct ncclComm*)> symkInit_;
  ScopedHook<ncclResult_t(struct ncclComm*)> ceInit_;
};

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_NoCommunicator_RejectsTheCall) {
  TaskPostTuning_Pipeline pipeline;

  EXPECT_EQ(ncclInvalidArgument, ncclTaskPostTuning(nullptr, pipeline.ctq(), nullptr));
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_NoClassifiedQueues_RejectsTheCall) {
  TaskPostTuning_Pipeline pipeline;

  EXPECT_EQ(ncclInvalidArgument, ncclTaskPostTuning(pipeline.comm(), nullptr, nullptr));
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_EveryQueueEmpty_SucceedsWithoutMaterializingAnything) {
  TaskPostTuning_Pipeline pipeline;

  ASSERT_EQ(ncclSuccess, pipeline.Run());

  EXPECT_EQ(0, pipeline.comm()->planner.nTasksColl);
  EXPECT_EQ(0, pipeline.comm()->planner.nTasksBcast);
  EXPECT_EQ(0, pipeline.comm()->planner.nTasksP2p);
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_SimulationRequested_WritesTheEstimateWithoutRunningAnyFamily) {
  TaskPostTuning_Pipeline pipeline;
  ncclSimInfo_t simInfo = PoisonedSimInfo();
  pipeline.RejectAllGatherV();

  ASSERT_EQ(ncclSuccess, pipeline.Run(&simInfo));

  EXPECT_EQ(kNoTimeUs, simInfo.estimatedTime);
  EXPECT_FALSE(ncclIntruQueueEmpty(&pipeline.ctq()->allgathervTaskQueue));
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_SymmetricEntryIsRejected_PropagatesThatFamilysFailure) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectSym();

  EXPECT_EQ(ncclSystemError, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_LegacyEntryIsRejected_PropagatesThatFamilysFailure) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectLegacy();

  EXPECT_EQ(ncclInvalidArgument, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_AllGatherVEntryIsRejected_PropagatesThatFamilysFailure) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectAllGatherV();

  EXPECT_EQ(ncclInternalError, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_P2pEntryIsRejected_PropagatesThatFamilysFailure) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectP2p();

  EXPECT_EQ(ncclInvalidArgument, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_RmaEntryIsRejected_PropagatesThatFamilysFailure) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectRma();

  EXPECT_EQ(ncclInternalError, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_CopyEngineEntryIsRejected_PropagatesThatFamilysFailure) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectCe();

  EXPECT_EQ(ncclSystemError, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_SymmetricAndLegacyEntriesRejected_StopsAtTheSymmetricFamily) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectSym();
  pipeline.RejectLegacy();

  EXPECT_EQ(ncclSystemError, pipeline.Run());

  EXPECT_EQ(0, pipeline.comm()->planner.nTasksColl);
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_LegacyAndAllGatherVEntriesRejected_StopsAtTheLegacyFamily) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectLegacy();
  pipeline.RejectAllGatherV();

  EXPECT_EQ(ncclInvalidArgument, pipeline.Run());

  EXPECT_FALSE(ncclIntruQueueEmpty(&pipeline.ctq()->allgathervTaskQueue));
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_AllGatherVAndP2pEntriesRejected_StopsAtTheAllGatherVFamily) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectAllGatherV();
  pipeline.RejectP2p();

  EXPECT_EQ(ncclInternalError, pipeline.Run());
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_P2pAndRmaEntriesRejected_StopsAtTheP2pFamily) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectP2p();
  pipeline.RejectRma();

  EXPECT_EQ(ncclInvalidArgument, pipeline.Run());

  EXPECT_FALSE(ncclIntruQueueEmpty(&pipeline.ctq()->rmaTaskQueue));
}

TEST_F(TaskPostTuningMicrotest, TaskPostTuning_RmaAndCopyEngineEntriesRejected_StopsAtTheRmaFamily) {
  TaskPostTuning_Pipeline pipeline;
  TaskPostTuning_PipelineHooks hooks;
  pipeline.RejectRma();
  pipeline.RejectCe();

  EXPECT_EQ(ncclInternalError, pipeline.Run());

  EXPECT_FALSE(ncclIntruQueueEmpty(&pipeline.ctq()->ceTaskQueue));
}

}  // namespace
