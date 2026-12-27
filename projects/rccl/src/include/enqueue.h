/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_ENQUEUE_H_
#define NCCL_ENQUEUE_H_

#include "comm.h"
#include "info.h"
#include "group.h"
#include "collectives.h"
#include "utils.h"
#include "profiler.h"
#include "strongstream.h"
#include "enqueue/raw_task.h"
#include "enqueue/task_pretuning.h"
#include "enqueue/task_classify.h"
#include "enqueue/task_posttuning.h"
#include "enqueue/task_sched.h"
#include "enqueue/mgmt_task_enq.h"

#include <assert.h>
#include <cinttypes> // PRIx64

#define NCCL_LL_ALIGNMENT_PER_THREAD sizeof(uint64_t)
#define NCCL_LL128_ALIGNMENT_PER_WARP 480
#define NCCL_SIMPLE_ALIGNMENT (WARP_SIZE * 8LL * 16LL)
#define NCCL_BYTES_ALIGNMENT 16

int64_t ncclParamGraphStreamOrdering();
int64_t ncclParamEnqueueRearchEnable();
int64_t ncclParamAllgathervEnable();
int64_t ncclParamP2pLLThreshold();
int64_t ncclParamChunkSize();
int64_t ncclParamLaunchOrderImplicit();
bool rcclP2pDirectApi(ncclFunc_t collAPI);
bool rcclP2pTaskUsesCe(struct ncclComm* comm, ncclFunc_t collAPI, int peer);
int rcclP2pTaskConnIndex(struct ncclComm* comm, ncclFunc_t collAPI, int peer);

ncclResult_t ncclGroupJobLaunch(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain,
                                volatile bool* groupAbortFlag);

ncclResult_t ncclTaskPreTuning(struct ncclComm* comm, struct ncclRawTaskQueue* rtq,
                               struct ncclTaskTuningInfoQueue* tiq);
ncclResult_t ncclTaskPrepare(struct ncclComm* comm, ncclSimInfo_t* simInfo);

ncclResult_t ncclInitKernelsForDevice(int cudaArch, int maxSharedMem, size_t* maxStackSize);
ncclResult_t ncclEnqueueCommCheck(struct ncclComm* comm, const char* opName);
ncclResult_t ncclEnqueueCheck(struct ncclInfo* info);
ncclResult_t ncclPlannerSetCapturingGraph(struct ncclComm* comm, struct ncclInfo* info);
ncclResult_t ncclLaunchPrepare(struct ncclComm* comm);
ncclResult_t ncclLaunchKernelBefore_NoUncapturedCuda(struct ncclComm* comm, struct ncclKernelPlan* plan);
ncclResult_t ncclLaunchKernel(struct ncclComm* comm, struct ncclKernelPlan* plan);
ncclResult_t ncclLaunchKernelAfter_NoCuda(struct ncclComm* comm, struct ncclKernelPlan* plan);
ncclResult_t ncclLaunchFinish(struct ncclComm* comm);
ncclResult_t ncclValidateCollConfigLaunchCompletionEvents(struct ncclComm* comm);

// Threads per block of a collective kernel plan on HIP: `nWarps` warps of comm->WarpSize, at least three warps.
static inline int rcclPlanThreadsPerBlock(const struct ncclComm* comm, int nWarps) {
  return std::max(nWarps, 3) * comm->WarpSize;
}

// Biased so the default stream (nullptr) tags as 1, leaving 0 free as the "no launch yet"
// sentinel. See ncclComm::lastStreamTag.
static inline uintptr_t ncclStreamTag(cudaStream_t s) { return (uintptr_t)s + 1; }

// Puts comm->doneEvent behind everything queued on `stream`, for an immediate launch that does not end in a kernel
// carrying it as its stop event.
//
// HIP remembers the stream of the last hipEventRecord and refuses waits on the event while that stream is capturing,
// even if the record came first. The user may start a capture on `stream` at any time, so the final record goes on
// deviceStream's live stream, which never captures. If that fails, the event still covers `stream`.
//
// liveStream is used without ncclStrongStreamAcquire: nothing here has to follow or precede a captured launch, and an
// addon launch may run while another thread holds deviceStream for a communicator that shares it.
static inline ncclResult_t rcclRecordDoneEvent(struct ncclComm* comm, cudaStream_t stream) {
  cudaStream_t liveStream = comm->sharedRes->deviceStream.liveStream;
  NCCLCHECK(ncclStreamWaitStream(liveStream, stream, comm->doneEvent));
  CUDACHECK(cudaEventRecord(comm->doneEvent, liveStream));
  return ncclSuccess;
}

// Addon backends launch onto the user's stream themselves instead of going through doLaunches, which is what
// makes comm->cudaDev current and installs the cross-stream dependency. Bracket such a launch with these.
//
// The prologue also offers comm->doneEvent on the communicator, for the launch's last kernel to carry as its
// stopEvent via rcclTakeAddonStopEvent() instead of paying for a standalone record. A launch that never takes
// it, because its last stream operation is not a kernel or because it returned early, gets the record from the
// epilogue.
struct rcclAddonLaunchState {
  int savedDev;
  // Whether the prologue offered the stop event, which is what lets the epilogue tell a taken event from one
  // that was never on offer. False while capturing, where a fused stop event is not bound.
  bool eventOffered;
  // RCCL_ADDON_DONE_EVENT_ORDERING. When false the launch neither waits on nor records doneEvent, and
  // does not advance lastStreamTag, leaving cross-stream ordering of the collective to the application.
  bool doneEventOrdering;
  bool capturing;
  struct ncclCudaGraph graph;
  // Set once sharedRes->deviceStream is acquired; the epilogue must release it on every path.
  bool deviceStreamAcquired;
  cudaStream_t deviceStream;
  // Set once context->launchOrder is acquired (NCCL_LAUNCH_ORDER_IMPLICIT=1); released on every path.
  bool launchOrderAcquired;
  // Implicit-order decision made in the prologue, so the epilogue applies the same one.
  bool implicitOrdered;
  bool implicitUseLaunchStream;
  // [RCCL] Set by the caller before the prologue: order this launch through doneEvent even when
  // RCCL_ADDON_DONE_EVENT_ORDERING=0. For addons whose own resources (a shared scratch) would race across streams
  // without it, unlike the native path, which always orders.
  bool forceDoneEventOrdering;
};

ncclResult_t rcclAddonLaunchBegin(struct ncclComm* comm, cudaStream_t stream, struct rcclAddonLaunchState* state);
ncclResult_t rcclAddonLaunchEnd(struct ncclComm* comm, cudaStream_t stream,
                                const struct rcclAddonLaunchState& state, ncclResult_t launchRes);

// An addon collective that returns before ncclEnqueueCheck must still print its per-collective COLL line and
// advance comm->opCount on the user's comm. Hierarchical addons use this too: their sub-collectives run on the
// separate intra/inter comms (and log there under their own names), so the parent comm is counted here exactly
// once, matching the native path.
void rcclLogCollInfo(const struct ncclInfo& info);

template <bool ProfilerEvents, bool ForceDoneEventOrdering = false, typename LaunchFn>
inline ncclResult_t rcclAddonDoLaunch(struct ncclInfo& info, LaunchFn&& launch) {
  ncclResult_t launchRes = ncclSuccess;
  // profilerRes only used when ProfilerEvents == true.
  [[maybe_unused]] ncclResult_t profilerRes = ncclSuccess;
  struct rcclAddonLaunchState state = {-1, false};
  state.forceDoneEventOrdering = ForceDoneEventOrdering;

  // Saves capturing graph and its validity into state.
  NCCLCHECKGOTO(rcclAddonLaunchBegin(info.comm, info.stream, &state), launchRes, cleanupLaunchEnd);

  if constexpr (ProfilerEvents) {
    NCCLCHECKGOTO(ncclProfilerStartGroupApiEvent(&info, state.capturing), profilerRes, cleanupLaunchEnd);
    NCCLCHECKGOTO(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupStartApiStop), profilerRes, cleanupLaunchEnd);
    // GroupApi events are implicitly completed in ncclGroupEnd[Internal], so they don't need cleanup here.
    NCCLCHECKGOTO(ncclProfilerStartCollApiEvent(&info, state.capturing), profilerRes, cleanupLaunchEnd);
  }

  NCCLCHECKGOTO(launch(), launchRes, cleanupCollApiEvent);

  if constexpr (ProfilerEvents) {
    struct ncclProfilerEventRef groupEventHandle{};
    struct ncclProfilerEventRef collEventHandle{};

    NCCLCHECKGOTO(ncclProfilerStartAddonEvent(&info, state.capturing, &groupEventHandle, &collEventHandle),
                  profilerRes, cleanupCollApiEvent);
    ncclProfilerStopAddonEvent(&groupEventHandle, &collEventHandle);
  }

cleanupCollApiEvent:
  // Always emit CollApi stop event, to match with the CollApi start event above.
  if constexpr (ProfilerEvents) ncclProfilerStopCollApiEvent();

cleanupLaunchEnd:
  NCCLCHECK(rcclAddonLaunchEnd(info.comm, info.stream, state, launchRes));

  // Profiler might have failed above, return that error if the collective itself hasn't also failed.
  if constexpr (ProfilerEvents) return profilerRes;

  return ncclSuccess;
}

// An addon collective that returns before ncclEnqueueCheck should still generate profiler events
// when a profiler plugin is loaded. Hierarchical addons must pass ProfilerEvents = false,
// since their sub-collectives go through ncclEnqueueCheck and generate the events themselves.
// CE 2-shot collectives also use a different profiling path and must pass ProfilerEvents = false.
// [RCCL] ForceDoneEventOrdering: see rcclAddonLaunchState::forceDoneEventOrdering.
template <bool ProfilerEvents = true, bool ForceDoneEventOrdering = false, typename LaunchFn>
inline ncclResult_t rcclAddonLaunch(struct ncclInfo& info, LaunchFn&& launch) {
  ncclResult_t ret = ncclSuccess;

  // Only collectives should use rcclAddonLaunch.
  assert(info.coll != ncclFuncSendRecv && info.coll != ncclFuncSend && info.coll != ncclFuncRecv);
  assert(info.coll != ncclFuncPutSignal && info.coll != ncclFuncSignal && info.coll != ncclFuncWaitSignal);

  if constexpr (ProfilerEvents) {
    // Ensure profilerGroupDepth updates correctly for implicit internal group.
    if (ncclProfilerApiState.profilerGroupDepth > 0) {
      ncclProfilerApiState.profilerGroupDepth++;
    }
    NCCLCHECK(ncclGroupStartInternal());
  }

  rcclLogCollInfo(info);
  TRACE_CALL("nccl%s(%" PRIx64 ",%" PRIx64 ",%zu,%d,%d,%d,%p,%p)", info.opName,
             reinterpret_cast<int64_t>(info.sendbuff), reinterpret_cast<int64_t>(info.recvbuff), info.count,
             info.datatype, info.op, info.root, info.comm, info.stream);
  NCCLCHECKGOTO((rcclAddonDoLaunch<ProfilerEvents, ForceDoneEventOrdering>(info, std::forward<LaunchFn>(launch))), ret,
                fail);

  info.comm->opCount++;

fail:
  if constexpr (ProfilerEvents) {
    ncclGroupErrCheck(ret);
    NCCLCHECK(ncclGroupEndInternal());
  }

  return ret;
}

ncclResult_t ncclPrepareTasks(struct ncclComm* comm, bool* algoNeedConnect, bool* needConnect, bool* needGenkDevComm,
                              ncclSimInfo_t* simInfo);
ncclResult_t ncclTasksRegAndEnqueue(struct ncclComm* comm);

// Defined via NCCL_PARAM in enqueue.cc.
int64_t ncclParamLaunchOrderImplicit();

static inline size_t ncclFuncSendCount(ncclFunc_t func, int nRanks, size_t count) {
  if (func == ncclFuncReduceScatter || func == ncclFuncAlltoAll) return nRanks * count;
  return count;
}
static inline size_t ncclFuncRecvCount(ncclFunc_t func, int nRanks, size_t count) {
  if (func == ncclFuncAllGather || func == ncclFuncAlltoAll) return nRanks * count;
  return count;
}
rccl_static inline size_t ncclFuncMaxSendRecvCount(ncclFunc_t func, int nRanks, size_t count) {
  if (func == ncclFuncAllGather || func == ncclFuncReduceScatter || func == ncclFuncAlltoAll) return nRanks * count;
  return count;
}
// Match the public AllGather in-place convention: each rank's input aliases
// its own slice of the aggregate receive buffer.
static inline bool ncclAllGatherIsInPlace(const void* sendbuff, const void* recvbuff, int rank, size_t perRankBytes) {
  return (uintptr_t)sendbuff == (uintptr_t)recvbuff + size_t(rank) * perRankBytes;
}

// [RCCL] Whether the Tma symmetric kernels may run: input and output must sit at the same offset
// modulo 16 within their windows. The answer must be the same on every rank, or ranks pick
// different symmetric kernels and launch grids that never meet at the LSA barrier. Both windows
// must therefore be symmetric: an unregistered buffer's raw address differs by rank. In-place
// AllGather and ReduceScatter shift one side by rank * perRankBytes, so there the per-rank slice
// must itself be 16 B aligned.
static inline bool ncclSymAligned16B(ncclFunc_t func, int rank, const void* sendbuff, const void* recvbuff,
                                     struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin,
                                     size_t perRankBytes) {
  if (sendWin == nullptr || recvWin == nullptr || !(sendWin->winFlags & NCCL_WIN_COLL_SYMMETRIC) ||
      !(recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC)) {
    return false;
  }
  size_t inputOff = (uintptr_t)sendbuff - (uintptr_t)sendWin->userPtr;
  size_t outputOff = (uintptr_t)recvbuff - (uintptr_t)recvWin->userPtr;
  if (uint32_t(inputOff - outputOff) % 16 != 0) return false;
  bool inPlace = (func == ncclFuncAllGather && ncclAllGatherIsInPlace(sendbuff, recvbuff, rank, perRankBytes)) ||
                 (func == ncclFuncReduceScatter && ncclAllGatherIsInPlace(recvbuff, sendbuff, rank, perRankBytes));
  return !inPlace || perRankBytes % 16 == 0;
}

ncclResult_t ncclGetCollNetSupport(struct ncclComm* comm, struct ncclTaskColl* task, int* collNetSupport);
ncclResult_t ncclGetAlgoInfo(struct ncclComm* comm, struct ncclTaskColl* task, int collNetSupport, int nvlsSupport,
                             int numPipeOps, ncclSimInfo_t* simInfo = NULL);
bool ncclTestBudget(struct ncclKernelPlanBudget* budget, int nWorkBatches, ssize_t nWorkBytes);

void ncclAddWorkBatchToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan, int channelId,
                            enum ncclDevWorkType workType, int devFuncId, int progressSlot, uint32_t workOffset,
                            int p2pEpoch = -1, int p2pRound = -1, bool newBatch = false);

// RCCL-only shim: sets plan->kernelFn / kernelSpecialized using the file-local
// ncclKerns table in enqueue.cc, for upstream-style schedulers (e.g.
// scheduler/allgatherv_sched.cc) that would otherwise reference the absent
// ncclDevKernelForFunc[] / ncclDevKernelForFuncIsSpecialized[] arrays.
void ncclPlanSetDefaultKernel(struct ncclComm* comm, struct ncclKernelPlan* plan);

ncclResult_t ncclAddProxyOpIfNeeded(struct ncclComm* comm, struct ncclKernelPlan* plan, struct ncclProxyOp* op);

ncclResult_t ncclGetRegBuff(struct ncclComm* comm, struct ncclTaskColl* info, int* regBuff);

#endif // End include guard
