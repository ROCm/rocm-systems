/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fail-loud stub floor for the plan schedulers and the deep launch paths a
// host-only microtest never executes: src/scheduler/symmetric_sched.cc,
// src/scheduler/allgatherv_sched.cc, src/rma/rma_proxy_launch.cc
// and src/device/onerank.cu.
//
// Reaching one aborts, which is the point: an unfaked path must be loud, not
// silent. A test that needs one replaces that individual entry with a real fake.

#include "comm.h"
#include "device.h"
#include "info.h"
#include "nccl.h"
#include "scheduler.h"

#include "fail_loud.h"
#include "sched_stubs.h"
#include "signature-drift.h"

ASSERT_HOOK_MATCHES_PROD(g_convertSymTaskDevOp, convertSymTaskDevOp);
ASSERT_HOOK_MATCHES_PROD(g_ncclLaunchOneRank, ncclLaunchOneRank);
ASSERT_HOOK_MATCHES_PROD(g_rcclLaunchFp8Widen, rcclLaunchFp8Widen);
ASSERT_HOOK_MATCHES_PROD(g_rcclLaunchFp8Narrow, rcclLaunchFp8Narrow);
ASSERT_HOOK_MATCHES_PROD(g_rcclLaunchFp8SumSlices, rcclLaunchFp8SumSlices);
ASSERT_HOOK_MATCHES_PROD(g_rcclLaunchFp8SumNarrow, rcclLaunchFp8SumNarrow);
#undef ASSERT_HOOK_MATCHES_PROD

// scheduler/symmetric_sched.cc
ncclResult_t ncclMakeSymmetricTaskList(struct ncclComm*, struct ncclTaskColl*,
                                       struct ncclIntruQueue<struct ncclTaskColl,
                                                             &ncclTaskColl::next>*,
                                       struct ncclTaskColl**, bool*) {
  FailLoudUnfaked("sched_stubs", "ncclMakeSymmetricTaskList");
}
ncclResult_t ncclSymmetricTaskScheduler(struct ncclComm*,
                                        struct ncclIntruQueue<struct ncclTaskColl,
                                                              &ncclTaskColl::next>*,
                                        struct ncclKernelPlan*) {
  FailLoudUnfaked("sched_stubs", "ncclSymmetricTaskScheduler");
}
static void DefaultConvertSymTaskDevOp(struct ncclComm*, struct ncclTaskColl*) {
  FailLoudUnfaked("sched_stubs", "convertSymTaskDevOp");
}

std::function<void(struct ncclComm*, struct ncclTaskColl*)> g_convertSymTaskDevOp = DefaultConvertSymTaskDevOp;

void convertSymTaskDevOp(struct ncclComm* comm, struct ncclTaskColl* task) {
  g_convertSymTaskDevOp(comm, task);
}

// scheduler/allgatherv_sched.cc
ncclResult_t ncclScheduleBcastTasksToPlan(struct ncclComm*, struct ncclKernelPlan*,
                                          struct ncclKernelPlanBudget*) {
  FailLoudUnfaked("sched_stubs", "ncclScheduleBcastTasksToPlan");
}

// rma/rma_proxy_launch.cc
ncclResult_t ncclRmaProxyReclaimPlan(struct ncclComm*, struct ncclKernelPlan*) {
  FailLoudUnfaked("sched_stubs", "ncclRmaProxyReclaimPlan");
}

// device/onerank.cu
static ncclResult_t DefaultLaunchOneRank(void*, void const*, size_t, struct ncclDevRedOpFull, ncclDataType_t,
                                         hipStream_t, hipEvent_t, void const*) {
  FailLoudUnfaked("sched_stubs", "ncclLaunchOneRank");
}
std::function<ncclResult_t(void*, void const*, size_t, struct ncclDevRedOpFull, ncclDataType_t, hipStream_t,
                           hipEvent_t, void const*)>
    g_ncclLaunchOneRank = DefaultLaunchOneRank;
ncclResult_t ncclLaunchOneRank(void* dst, void const* src, size_t nElts, struct ncclDevRedOpFull redOp,
                               ncclDataType_t type, hipStream_t stream, hipEvent_t launchCompletionEvent,
                               void const* acc) {
  return g_ncclLaunchOneRank(dst, src, nElts, redOp, type, stream, launchCompletionEvent, acc);
}

static ncclResult_t DefaultLaunchFp8Widen(float*, void const*, size_t, size_t, size_t, ncclDataType_t, hipStream_t) {
  FailLoudUnfaked("sched_stubs", "rcclLaunchFp8Widen");
}
std::function<ncclResult_t(float*, void const*, size_t, size_t, size_t, ncclDataType_t, hipStream_t)>
    g_rcclLaunchFp8Widen = DefaultLaunchFp8Widen;
ncclResult_t rcclLaunchFp8Widen(float* dst, void const* src, size_t rowStride, size_t nRows, size_t chunk,
                                ncclDataType_t type, hipStream_t stream) {
  return g_rcclLaunchFp8Widen(dst, src, rowStride, nRows, chunk, type, stream);
}
static ncclResult_t DefaultLaunchFp8Narrow(void*, float const*, size_t, float, ncclDataType_t, hipStream_t) {
  FailLoudUnfaked("sched_stubs", "rcclLaunchFp8Narrow");
}
std::function<ncclResult_t(void*, float const*, size_t, float, ncclDataType_t, hipStream_t)> g_rcclLaunchFp8Narrow =
    DefaultLaunchFp8Narrow;
ncclResult_t rcclLaunchFp8Narrow(void* dst, float const* src, size_t n, float divisor, ncclDataType_t type,
                                 hipStream_t stream) {
  return g_rcclLaunchFp8Narrow(dst, src, n, divisor, type, stream);
}
static ncclResult_t DefaultLaunchFp8SumSlices(float*, void const*, size_t, size_t, ncclDataType_t, hipStream_t) {
  FailLoudUnfaked("sched_stubs", "rcclLaunchFp8SumSlices");
}
std::function<ncclResult_t(float*, void const*, size_t, size_t, ncclDataType_t, hipStream_t)>
    g_rcclLaunchFp8SumSlices = DefaultLaunchFp8SumSlices;
ncclResult_t rcclLaunchFp8SumSlices(float* dst, void const* src, size_t nSlices, size_t n, ncclDataType_t type,
                                    hipStream_t stream) {
  return g_rcclLaunchFp8SumSlices(dst, src, nSlices, n, type, stream);
}
static ncclResult_t DefaultLaunchFp8SumNarrow(void*, float const*, float const*, size_t, size_t, size_t, float,
                                              ncclDataType_t, hipStream_t) {
  FailLoudUnfaked("sched_stubs", "rcclLaunchFp8SumNarrow");
}
std::function<ncclResult_t(void*, float const*, float const*, size_t, size_t, size_t, float, ncclDataType_t,
                           hipStream_t)>
    g_rcclLaunchFp8SumNarrow = DefaultLaunchFp8SumNarrow;
ncclResult_t rcclLaunchFp8SumNarrow(void* dst, float const* src, float const* selfSrc, size_t self, size_t nSlices,
                                    size_t n, float divisor, ncclDataType_t type, hipStream_t stream) {
  return g_rcclLaunchFp8SumNarrow(dst, src, selfSrc, self, nSlices, n, divisor, type, stream);
}

void ResetSchedStubs() {
  g_convertSymTaskDevOp = DefaultConvertSymTaskDevOp;
  g_ncclLaunchOneRank = DefaultLaunchOneRank;
  g_rcclLaunchFp8Widen = DefaultLaunchFp8Widen;
  g_rcclLaunchFp8Narrow = DefaultLaunchFp8Narrow;
  g_rcclLaunchFp8SumSlices = DefaultLaunchFp8SumSlices;
  g_rcclLaunchFp8SumNarrow = DefaultLaunchFp8SumNarrow;
}
