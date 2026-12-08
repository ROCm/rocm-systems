/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Controllable seams for enqueue.cc's own externals, for binaries that fake rather than compile enqueue.cc.

#ifndef RCCL_TEST_HOST_FAKES_ENQUEUE_FAKES_H_
#define RCCL_TEST_HOST_FAKES_ENQUEUE_FAKES_H_

#include <cstdint>
#include <functional>

#include "nccl.h"
#include "nccl_common.h"  // ncclFunc_t: an internal type, not part of the public nccl.h API surface

struct ncclComm;
struct ncclTaskColl;
struct ncclKernelPlan;
struct ncclKernelPlanBudget;
struct ncclProxyOp;
enum ncclDevWorkType : uint8_t;

// enqueue.cc's ncclTestBudget (real seam: tests drive the batch-size stopping condition directly).
extern std::function<bool(struct ncclKernelPlanBudget*, int, ssize_t)> g_testBudget;
extern int g_testBudgetCalls;

// enqueue.cc's ncclGetAlgoInfo: default fills in tcoll's protocol/channel/warp fields with usable values.
extern std::function<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int, int, int, ncclSimInfo_t*)>
    g_ncclGetAlgoInfo;

// enqueue.cc's ncclPlanSetDefaultKernel: default is a no-op (no real kernel table exists in this binary).
extern std::function<void(struct ncclComm*, struct ncclKernelPlan*)> g_planSetDefaultKernel;

// enqueue.cc's ncclAddWorkBatchToPlan: default is a no-op observer.
extern std::function<void(struct ncclComm*, struct ncclKernelPlan*, int, enum ncclDevWorkType, int, int, uint32_t,
                          int, int, bool)>
    g_addWorkBatchToPlan;

// enqueue.cc's ncclAddProxyOpIfNeeded: default accepts every proxy op.
extern std::function<ncclResult_t(struct ncclComm*, struct ncclKernelPlan*, struct ncclProxyOp*)>
    g_addProxyOpIfNeeded;

// ncclSymkAvailable/ncclTuningCompute/ncclSymk{LLKernelMask,DynamicSmemKernelMask,GetKernelIndex,
// KernelIdToString,MakeDevWork} seams live in sym_kernels_fakes.h/tuning_fakes.h, not here.

// enqueue.cc's ncclGetCollNetSupport/ncclGetRegBuff: default reports neither is available.
extern std::function<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int*)> g_getCollNetSupport;
extern std::function<ncclResult_t(struct ncclComm*, struct ncclTaskColl*, int*)> g_getRegBuff;

// enqueue.cc's rcclEffectiveP2pBatchEnable: default 0 is batching off, the single-node answer.
extern std::function<int(struct ncclComm*)> g_rcclEffectiveP2pBatchEnable;

// enqueue.cc's rcclP2pTaskParts: default p2pnChannelsPerPeer; install the multi-node AINIC Scatter/AlltoAll limit per test.
extern std::function<int(struct ncclComm*, ncclFunc_t, int)> g_rcclP2pTaskParts;
extern std::function<bool(struct ncclComm*, ncclFunc_t, int)> g_rcclP2pTaskUsesCe;
extern std::function<int(struct ncclComm*, ncclFunc_t, int)> g_rcclP2pTaskConnIndex;

// enqueue.cc's direct-P2P stride policy: default p2pnChannelsPerPeer.
extern std::function<int(struct ncclComm*, ncclFunc_t, int, int, bool)> g_rcclP2pChannelStrideForApi;

// enqueue.cc's collective entry, COLL log line and addon-launch bracket. Fail loud until a test installs them.
struct ncclInfo;
struct rcclAddonLaunchState;
extern std::function<ncclResult_t(struct ncclInfo*)> g_enqueueCheck;
extern std::function<void(const struct ncclInfo&)> g_rcclLogCollInfo;
extern std::function<ncclResult_t(struct ncclComm*, hipStream_t, struct rcclAddonLaunchState*)>
    g_rcclAddonLaunchBegin;
extern std::function<ncclResult_t(struct ncclComm*, hipStream_t, const struct rcclAddonLaunchState&, ncclResult_t)>
    g_rcclAddonLaunchEnd;

void ResetEnqueueFakes();

#endif  // RCCL_TEST_HOST_FAKES_ENQUEUE_FAKES_H_
