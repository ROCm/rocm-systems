/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// See enqueue_fakes.h.

#include <functional>

#include "comm.h"
#include "device.h"
#include "enqueue.h"
#include "nccl.h"
#include "sym_kernels.h"
#include "tuning.h"

#include "fail_loud.h"
#include "signature-drift.h"

#include "channel.h"            // rcclEffectiveP2pBatchEnable, rcclP2pTaskParts
#include "enqueue_fakes.h"
#include "nccl_fakes.h"         // g_loadParam, for the NCCL_PARAM body this file stands in for
#include "sym_kernels_fakes.h"  // g_symkAvailable and the sym_kernels.cc seams below's canonical home
#include "tuning_fakes.h"       // g_tuningCompute's canonical home

ASSERT_HOOK_MATCHES_PROD(g_testBudget, ncclTestBudget);
ASSERT_HOOK_MATCHES_PROD(g_ncclGetAlgoInfo, ncclGetAlgoInfo);
ASSERT_HOOK_MATCHES_PROD(g_planSetDefaultKernel, ncclPlanSetDefaultKernel);
ASSERT_HOOK_MATCHES_PROD(g_addWorkBatchToPlan, ncclAddWorkBatchToPlan);
ASSERT_HOOK_MATCHES_PROD(g_addProxyOpIfNeeded, ncclAddProxyOpIfNeeded);
ASSERT_HOOK_MATCHES_PROD(g_getCollNetSupport, ncclGetCollNetSupport);
ASSERT_HOOK_MATCHES_PROD(g_getRegBuff, ncclGetRegBuff);
ASSERT_HOOK_MATCHES_PROD(g_rcclEffectiveP2pBatchEnable, rcclEffectiveP2pBatchEnable);
ASSERT_HOOK_MATCHES_PROD(g_rcclP2pTaskParts, rcclP2pTaskParts);
ASSERT_HOOK_MATCHES_PROD(g_rcclP2pTaskUsesCe, rcclP2pTaskUsesCe);
ASSERT_HOOK_MATCHES_PROD(g_rcclP2pTaskConnIndex, rcclP2pTaskConnIndex);
ASSERT_HOOK_MATCHES_PROD(g_rcclP2pChannelStrideForApi, rcclP2pChannelStrideForApi);
ASSERT_HOOK_MATCHES_PROD(g_enqueueCheck, ncclEnqueueCheck);
ASSERT_HOOK_MATCHES_PROD(g_rcclLogCollInfo, rcclLogCollInfo);
ASSERT_HOOK_MATCHES_PROD(g_rcclAddonLaunchBegin, rcclAddonLaunchBegin);
ASSERT_HOOK_MATCHES_PROD(g_rcclAddonLaunchEnd, rcclAddonLaunchEnd);
#undef ASSERT_HOOK_MATCHES_PROD

// Generous default: a deny-everything default would make even a single small task look over budget.
static bool DefaultTestBudget(struct ncclKernelPlanBudget*, int, ssize_t) { return true; }
std::function<bool(struct ncclKernelPlanBudget*, int, ssize_t)> g_testBudget = DefaultTestBudget;
int g_testBudgetCalls = 0;

bool ncclTestBudget(struct ncclKernelPlanBudget* budget, int nWorkBatches, ssize_t nWorkBytes) {
  ++g_testBudgetCalls;
  return g_testBudget(budget, nWorkBatches, nWorkBytes);
}

// Generous default: a usable (proto, channel, warp) triple lets an uninterested caller proceed.
static ncclResult_t DefaultGetAlgoInfo(struct ncclComm*, struct ncclTaskColl* task, int, int, int, ncclSimInfo_t*) {
  task->protocol = NCCL_PROTO_SIMPLE;
  task->nMaxChannels = 1;
  task->nWarps = 1;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int, int, int, ncclSimInfo_t*)> g_ncclGetAlgoInfo =
    DefaultGetAlgoInfo;

// No-op default: this binary has no real kernel table to select into.
static void DefaultPlanSetDefaultKernel(struct ncclComm*, struct ncclKernelPlan*) {}
std::function<void(struct ncclComm*, struct ncclKernelPlan*)> g_planSetDefaultKernel = DefaultPlanSetDefaultKernel;

// No-op default: nothing here inspects the plan's work-batch fifo directly.
static void DefaultAddWorkBatchToPlan(struct ncclComm*, struct ncclKernelPlan*, int, enum ncclDevWorkType, int,
                                     int, uint32_t, int, int, bool) {}
std::function<void(struct ncclComm*, struct ncclKernelPlan*, int, enum ncclDevWorkType, int, int, uint32_t, int,
                   int, bool)>
    g_addWorkBatchToPlan = DefaultAddWorkBatchToPlan;

// Generous default: accepts every proxy op, matching an always-available proxy thread.
static ncclResult_t DefaultAddProxyOpIfNeeded(struct ncclComm*, struct ncclKernelPlan*, struct ncclProxyOp*) {
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclKernelPlan*, struct ncclProxyOp*)> g_addProxyOpIfNeeded =
    DefaultAddProxyOpIfNeeded;

// enqueue.cc:1284. Default 0 is what the real one answers with RCCL_P2P_BATCH_ENABLE unset.
static int DefaultEffectiveP2pBatchEnable(struct ncclComm*) { return 0; }
std::function<int(struct ncclComm*)> g_rcclEffectiveP2pBatchEnable = DefaultEffectiveP2pBatchEnable;

// enqueue.cc's answer for every task outside multi-node AINIC Scatter.
static int DefaultP2pTaskParts(struct ncclComm* comm, ncclFunc_t, int) { return comm->p2pnChannelsPerPeer; }
std::function<int(struct ncclComm*, ncclFunc_t, int)> g_rcclP2pTaskParts = DefaultP2pTaskParts;
static bool DefaultP2pTaskUsesCe(struct ncclComm*, ncclFunc_t, int) { return false; }
std::function<bool(struct ncclComm*, ncclFunc_t, int)> g_rcclP2pTaskUsesCe = DefaultP2pTaskUsesCe;
static int DefaultP2pTaskConnIndex(struct ncclComm*, ncclFunc_t, int) { return 1; }
std::function<int(struct ncclComm*, ncclFunc_t, int)> g_rcclP2pTaskConnIndex = DefaultP2pTaskConnIndex;

// Direct-P2P channel widening is opt-in. The task-prep micro tests include
// task_posttuning.cc without the production enqueue/transport objects, so keep
// the default-off policy here. Tests can still turn it on through g_loadParam.
int64_t rcclParamP2pDirectMaxChannels() { return g_loadParam("RCCL_P2P_DIRECT_MAX_CHANNELS", 0); }
static int DefaultP2pChannelStrideForApi(struct ncclComm* comm, ncclFunc_t, int, int, bool) {
  return comm->p2pnChannelsPerPeer;
}
std::function<int(struct ncclComm*, ncclFunc_t, int, int, bool)> g_rcclP2pChannelStrideForApi =
  DefaultP2pChannelStrideForApi;
int rcclP2pChannelStrideForApi(struct ncclComm* comm, ncclFunc_t collAPI, int peer, int maxChannels, bool useMemcpy) {
  return g_rcclP2pChannelStrideForApi(comm, collAPI, peer, maxChannels, useMemcpy);
}

// enqueue.cc:437-441 splits the default on ROCm version; mirrored rather than pinned to one arm.
#if ROCM_VERSION >= 71200
int64_t ncclParamGraphRegister() { return g_loadParam("GRAPH_REGISTER", 1); }
#else
int64_t ncclParamGraphRegister() { return g_loadParam("GRAPH_REGISTER", 0); }
#endif

// Defined in enqueue/enqueue.cc; init.cc / ipc_init.cu only see RCCL_PARAM_DECLARE.
// MicroInit links this fake instead of enqueue.cc. Key matches param_redirect.h's
// RCCL_PARAM rewrite (g_loadParam("RCCL_" env, deft)).
int64_t rcclParamAddonDoneEventOrdering() { return g_loadParam("RCCL_ADDON_DONE_EVENT_ORDERING", 1); }

// Generous default: no real collnet/registration to report, matching a plain host-only comm.
static ncclResult_t DefaultGetCollNetSupport(struct ncclComm*, struct ncclTaskColl*, int* out) {
  if (out) *out = 0;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int*)> g_getCollNetSupport =
    DefaultGetCollNetSupport;
static ncclResult_t DefaultGetRegBuff(struct ncclComm*, struct ncclTaskColl*, int* out) {
  if (out) *out = 0;
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int*)> g_getRegBuff = DefaultGetRegBuff;

static ncclResult_t DefaultEnqueueCheck(struct ncclInfo*) { FailLoudUnfaked("enqueue_fakes", "ncclEnqueueCheck"); }
std::function<ncclResult_t(struct ncclInfo*)> g_enqueueCheck = DefaultEnqueueCheck;
static void DefaultLogCollInfo(const struct ncclInfo&) { FailLoudUnfaked("enqueue_fakes", "rcclLogCollInfo"); }
std::function<void(const struct ncclInfo&)> g_rcclLogCollInfo = DefaultLogCollInfo;
static ncclResult_t DefaultAddonLaunchBegin(struct ncclComm*, hipStream_t, struct rcclAddonLaunchState*) {
  FailLoudUnfaked("enqueue_fakes", "rcclAddonLaunchBegin");
}
std::function<ncclResult_t(struct ncclComm*, hipStream_t, struct rcclAddonLaunchState*)> g_rcclAddonLaunchBegin =
    DefaultAddonLaunchBegin;
static ncclResult_t DefaultAddonLaunchEnd(struct ncclComm*, hipStream_t, const struct rcclAddonLaunchState&,
                                          ncclResult_t) {
  FailLoudUnfaked("enqueue_fakes", "rcclAddonLaunchEnd");
}
std::function<ncclResult_t(struct ncclComm*, hipStream_t, const struct rcclAddonLaunchState&, ncclResult_t)>
    g_rcclAddonLaunchEnd = DefaultAddonLaunchEnd;

void ResetEnqueueFakes() {
  g_testBudget = DefaultTestBudget;
  g_testBudgetCalls = 0;
  g_ncclGetAlgoInfo = DefaultGetAlgoInfo;
  g_planSetDefaultKernel = DefaultPlanSetDefaultKernel;
  g_addWorkBatchToPlan = DefaultAddWorkBatchToPlan;
  g_addProxyOpIfNeeded = DefaultAddProxyOpIfNeeded;
  g_getCollNetSupport = DefaultGetCollNetSupport;
  g_getRegBuff = DefaultGetRegBuff;
  g_rcclEffectiveP2pBatchEnable = DefaultEffectiveP2pBatchEnable;
  g_rcclP2pTaskParts = DefaultP2pTaskParts;
  g_rcclP2pTaskUsesCe = DefaultP2pTaskUsesCe;
  g_rcclP2pTaskConnIndex = DefaultP2pTaskConnIndex;
  g_rcclP2pChannelStrideForApi = DefaultP2pChannelStrideForApi;
  g_enqueueCheck = DefaultEnqueueCheck;
  g_rcclLogCollInfo = DefaultLogCollInfo;
  g_rcclAddonLaunchBegin = DefaultAddonLaunchBegin;
  g_rcclAddonLaunchEnd = DefaultAddonLaunchEnd;
}

int rcclEffectiveP2pBatchEnable(struct ncclComm* comm) {
  return g_rcclEffectiveP2pBatchEnable(comm);
}
int rcclP2pTaskParts(struct ncclComm* comm, ncclFunc_t collAPI, int peer) {
  return g_rcclP2pTaskParts(comm, collAPI, peer);
}
bool rcclP2pDirectApi(ncclFunc_t collAPI) {
  return collAPI == ncclFuncSend || collAPI == ncclFuncRecv || collAPI == ncclFuncSendRecv;
}
bool rcclP2pTaskUsesCe(struct ncclComm* comm, ncclFunc_t collAPI, int peer) {
  return g_rcclP2pTaskUsesCe(comm, collAPI, peer);
}
int rcclP2pTaskConnIndex(struct ncclComm* comm, ncclFunc_t collAPI, int peer) {
  return g_rcclP2pTaskConnIndex(comm, collAPI, peer);
}

// src/enqueue/enqueue.cc
ncclResult_t ncclGetAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* task, int collNetSupport, int nvlsSupport,
                             int nTasksPerChannel, ncclSimInfo_t* simInfo) {
  return g_ncclGetAlgoInfo(comm, task, collNetSupport, nvlsSupport, nTasksPerChannel, simInfo);
}
void ncclAddWorkBatchToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan, int channelId,
                            enum ncclDevWorkType workType, int devFuncId, int progressSlot, uint32_t workOffset,
                            int p2pEpoch, int p2pRound, bool newBatch) {
  g_addWorkBatchToPlan(comm, plan, channelId, workType, devFuncId, progressSlot, workOffset, p2pEpoch, p2pRound,
                       newBatch);
}
void ncclPlanSetDefaultKernel(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  g_planSetDefaultKernel(comm, plan);
}
ncclResult_t ncclAddProxyOpIfNeeded(struct ncclComm* comm, struct ncclKernelPlan* plan, struct ncclProxyOp* op) {
  return g_addProxyOpIfNeeded(comm, plan, op);
}
ncclResult_t ncclGetCollNetSupport(struct ncclComm* comm, struct ncclTaskColl* task, int* out) {
  return g_getCollNetSupport(comm, task, out);
}
ncclResult_t ncclGetRegBuff(struct ncclComm* comm, struct ncclTaskColl* task, int* out) {
  return g_getRegBuff(comm, task, out);
}

ncclResult_t ncclEnqueueCommCheck(struct ncclComm*, const char*) { return ncclSuccess; }
ncclResult_t ncclEnqueueCheck(struct ncclInfo* info) { return g_enqueueCheck(info); }
void rcclLogCollInfo(const struct ncclInfo& info) { g_rcclLogCollInfo(info); }
ncclResult_t rcclAddonLaunchBegin(struct ncclComm* comm, hipStream_t stream, struct rcclAddonLaunchState* state) {
  return g_rcclAddonLaunchBegin(comm, stream, state);
}
ncclResult_t rcclAddonLaunchEnd(struct ncclComm* comm, hipStream_t stream, const struct rcclAddonLaunchState& state,
                                ncclResult_t launchRes) {
  return g_rcclAddonLaunchEnd(comm, stream, state, launchRes);
}

// src/tuning/tuning.cc's ncclTuningCompute is defined in tuning_fakes.cc.
