/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "group.h"
#include "debug.h"
#include "enqueue.h"
#include "enqueue/task_sched.h"
#include "transport.h"
#include "channel.h"
#include "api_trace.h"
#include "bootstrap.h"
#include "ce_coll.h"
#include "profiler.h"
#include "nvtx.h"
#include "compiler.h"
#include "rma/rma.h"
#include "argcheck.h"
#include <assert.h>
#include <chrono>
#include <thread>
#include "os.h"

using namespace rccl;

#define GROUP_MAX_RECLAIM_STEPS 10

thread_local int ncclGroupDepth = 0; // depth of ncclGroupStart nesting
thread_local ncclResult_t ncclGroupError = ncclSuccess;
thread_local struct ncclComm* ncclGroupCommHead[ncclGroupTaskTypeNum] = {nullptr};
thread_local struct ncclComm* ncclGroupCommPreconnectHead = nullptr;
thread_local struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> ncclAsyncJobs;
thread_local int ncclGroupBlocking = -1; /* default mode */
void* ncclAsyncJobMain(void* arg);

ncclResult_t ncclAsyncLaunch(struct ncclAsyncJob* job, ncclResult_t (*func)(struct ncclAsyncJob*),
                             void (*undo)(struct ncclAsyncJob*), void (*destructor)(void*), ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;

  job->destroyFlag = comm->destroyFlag;
  if (ncclGroupDepth == 0) {
    ret = func(job);
    if (ret != ncclSuccess && undo) undo(job);
    if (destructor) destructor(job);
  } else {
    job->func = func;
    job->undo = undo;
    job->destructor = destructor;
    job->abortFlag = comm->abortFlag;
    job->abortFlagDev = comm->abortFlagDev;
    job->childAbortFlag = comm->childAbortFlag;
    job->childAbortFlagDev = comm->childAbortFlagDev;
    job->state = ncclGroupJobRunning;
    job->comm = comm;
    /* check if there are blocking and nonblocking comms at the same time in group. */
    if (comm->destroyFlag) {
      ncclGroupBlocking = 1;
    } else if (ncclGroupBlocking == -1) {
      /* first met communicator */
      ncclGroupBlocking = comm->config.blocking;
    } else if (ncclGroupBlocking != comm->config.blocking) {
      WARN("Blocking and nonblocking communicators are not allowed in the same group.");
      ret = ncclInvalidArgument;
    }
    if (ret == ncclSuccess) {
      ncclIntruQueueEnqueue(&ncclAsyncJobs, job);
    } else {
      // no need to undo, the job hasn't run
      if (destructor) destructor(job);
    }
  }

  return ret;
}

// A failed job stops its siblings through their comms' abort flags. The launcher raises them with its own value
// (every reader tests for non-zero), so it can lower exactly those again and leave a user abort (1) in place.
static constexpr uint32_t ncclGroupCancelFlag = 2;

static void groupRaiseFlag(uint32_t* flag, uint32_t value) {
  uint32_t expected = 0;
  (void)COMPILER_ATOMIC_COMPARE_EXCHANGE(flag, &expected, value, std::memory_order_release, std::memory_order_relaxed);
}

static void groupLowerFlag(uint32_t* flag) {
  uint32_t expected = ncclGroupCancelFlag;
  // The compare-exchange may fail spuriously, so retry while the flag still holds our value.
  while (!COMPILER_ATOMIC_COMPARE_EXCHANGE(flag, &expected, uint32_t(0), std::memory_order_release,
                                           std::memory_order_relaxed) &&
         expected == ncclGroupCancelFlag) {
  }
}

// An aborted group raises 1, which stays. A job failure raises ncclGroupCancelFlag, which is lowered after the joins.
static void groupCancelJob(struct ncclAsyncJob* job, bool groupAborted) {
  const uint32_t value = groupAborted ? 1u : ncclGroupCancelFlag;
  groupRaiseFlag(job->abortFlag, value);
  groupRaiseFlag(job->abortFlagDev, value);
  if (job->childAbortFlag) {
    groupRaiseFlag(job->childAbortFlag, value);
    groupRaiseFlag(job->childAbortFlagDev, value);
  }
}

// Call once every job is joined. A comm that did not finish initialization keeps its flags, so that destroying it
// does not enter any barrier.
static void groupLowerCancelFlags(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* jobs) {
  for (struct ncclAsyncJob* job = ncclIntruQueueHead(jobs); job != nullptr; job = job->next) {
    if (job->destroyFlag) continue;
    if (job->comm && COMPILER_ATOMIC_LOAD(&job->comm->initState, std::memory_order_acquire) != ncclSuccess) continue;
    groupLowerFlag(job->abortFlag);
    groupLowerFlag(job->abortFlagDev);
    if (job->childAbortFlag) {
      groupLowerFlag(job->childAbortFlag);
      groupLowerFlag(job->childAbortFlagDev);
    }
  }
}

ncclResult_t ncclGroupJobLaunch(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain,
                                volatile bool* groupAbortFlag) {
  ncclResult_t ret = ncclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;
  bool unjoinedJob = false;  // set if a job may still be running when the loop ends

  if (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueHead(asyncJobsMain);
    if (job->next == nullptr) {
      job->isThreadMain = true;
      ncclAsyncJobMain(job);
      job->state = ncclGroupJobJoined;
      return job->result;
    }
    do {
      STDTHREADCREATE(job->thread, ncclAsyncJobMain, job);
      job = job->next;
    } while (job != nullptr);

    do {
      jobsDone = true;
      job = ncclIntruQueueHead(asyncJobsMain);
      do {
        ncclGroupJobState_t state = COMPILER_ATOMIC_LOAD(&job->state, std::memory_order_acquire);
        if (state == ncclGroupJobRunning) {
          jobsDone = false;
        } else if (state == ncclGroupJobDone) {
          int err;
          if ((err = ncclThreadJoin(job->thread)) != ncclSuccess) {
            WARN("ncclGroupJobLaunch: failed to join thread for job");
            ret = ncclSystemError;
          }
          job->state = ncclGroupJobJoined;
          if (job->result != ncclSuccess && ret == ncclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          assert(state == ncclGroupJobJoined);
        }

        const bool groupAborted = COMPILER_ATOMIC_LOAD(groupAbortFlag, std::memory_order_acquire);
        if (!job->destroyFlag && (groupAborted || errorJobAbortFlag == true)) groupCancelJob(job, groupAborted);

        job = job->next;
      } while (job != nullptr);
      // Let preconnect threads progress.
      if (jobsDone == false) std::this_thread::sleep_for(std::chrono::microseconds(1));
    } while (jobsDone == false);

    if (errorJobAbortFlag && !unjoinedJob && !COMPILER_ATOMIC_LOAD(groupAbortFlag, std::memory_order_acquire)) {
      groupLowerCancelFlags(asyncJobsMain);
    }

    if (ret != ncclSuccess) goto fail;
  }

exit:
  return ret;
fail:
  goto exit;
}

void* ncclAsyncJobMain(void* arg) {
  struct ncclAsyncJob* job = (struct ncclAsyncJob*)arg;
  job->result = job->func(job);
  if (job->result != ncclSuccess) {
    INFO(NCCL_INIT, "%s:%d -> %d [Async thread]", __FILE__, __LINE__, job->result);
  }
  COMPILER_ATOMIC_STORE(&job->state, static_cast<ncclGroupJobState_t>(ncclGroupJobDone), std::memory_order_release);
  return arg;
}

ncclResult_t ncclAsyncJobComplete(struct ncclAsyncJob* job) {
  ncclResult_t ret;
  NCCLCHECK(ncclThreadJoin(job->thread));
  if (job->result != ncclSuccess) {
    WARN("ncclAsyncJobComplete: job %p failed, job error %d", job, job->result);
  }
  ret = job->result;
  if (job->destructor) job->destructor((void*)job);
  return ret;
}

NCCL_API(ncclResult_t, ncclGroupStart);
ncclResult_t ncclGroupStart_impl() {
  NCCLCHECK(Recorder::instance().record(rrGroupStart, ncclGroupDepth));
  ncclResult_t ret = ncclSuccess;
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(ncclGroupStartInternal());
  TRACE_CALL("ncclGroupStart()");
  return ret;
}

ncclResult_t ncclGroupStartInternal() {
  ncclGroupDepth++;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGroupEnd);
ncclResult_t ncclGroupEnd_impl() {
  NCCLCHECK(Recorder::instance().record(rrGroupEnd, ncclGroupDepth));
  ncclResult_t ret = ncclSuccess;
  NCCL_NVTX3_FUNC_RANGE;
  NCCLCHECKGOTO(ncclGroupEndInternal(), ret, exit);
  TRACE_CALL("ncclGroupEnd()");
exit:
  return ret;
}

NCCL_API(ncclResult_t, ncclGroupSimulateEnd, ncclSimInfo_t* simInfo);
ncclResult_t ncclGroupSimulateEnd(ncclSimInfo_t* simInfo) {
  Recorder::instance().record(ncclGroupDepth, simInfo);
  ncclResult_t ret = ncclSuccess;
  NCCL_NVTX3_FUNC_RANGE;
  NCCLCHECKGOTO(ncclGroupEndInternal(simInfo), ret, exit);
  TRACE_CALL("ncclGroupSimulateEnd()");
exit:
  return ret;
}

struct ncclPreconnectJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  bool* algoNeedConnect;
};

struct ncclPrepareTasksAndCollPreconnectJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  ncclSimInfo_t* simInfo;
};

struct ncclTaskPrepareJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  ncclSimInfo_t* simInfo;
};

struct ncclMgmtTaskJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

ncclResult_t ncclP2PPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  struct ncclComm* comm = job->comm;
  ncclResult_t ret = ncclSuccess;
  // Preconnect is not meant to be captured;
  // swap to relaxed mode so CUDA graph capture works correctly.
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, exit);
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECKGOTO(ncclTransportP2pSetup(comm, NULL, 1), ret, exit);
  if (ncclP2pUsesMemcpy()) NCCLCHECKGOTO(ncclTransportP2pSetup(comm, NULL, NCCL_CONN_IDX_P2P_CE), ret, exit);
  if (comm->p2pNet) NCCLCHECKGOTO(ncclTransportP2pSetup(comm, NULL, NCCL_CONN_IDX_P2P_NET), ret, exit);

exit:
  if (mode != cudaStreamCaptureModeRelaxed) {
    cudaError_t err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (ret == ncclSuccess && err != cudaSuccess) ret = rcclCudaErrorHandler(err);
  }
  if (ret == ncclSuccess)
    INFO(NCCL_INIT,
         "rank %d/%d cudaDev %d nvmlDev %d busId %#llx commId 0x%016llx Send/Recv P2P transport setup complete "
         "(p2pNet=%d)",
         comm->rank, comm->nRanks, comm->cudaDev, comm->nvmlDev, (unsigned long long)comm->busId,
         (unsigned long long)comm->commHash, comm->p2pNet ? 1 : 0);
  return ret;
}

ncclResult_t ncclCollPreconnect(struct ncclComm* comm, bool* algoNeedConnect) {
  for (int i = 0; i < NCCL_NUM_ALGORITHMS; ++i) {
    if (algoNeedConnect[i]) {
      switch (i) {
      case NCCL_ALGO_RING:
        {
          NCCLCHECK(ncclTransportRingConnect(comm));
          break;
        }
      case NCCL_ALGO_TREE:
        {
          NCCLCHECK(ncclTransportTreeConnect(comm));
          break;
        }
      case NCCL_ALGO_NVLS:
        {
          /* If we are using NVLS_TREE algo, we must mark NVLS algo to set up
           * NVLS intra-node buffer */
          NCCLCHECK(ncclNvlsBufferSetup(comm));
          break;
        }
      case NCCL_ALGO_NVLS_TREE:
        {
          NCCLCHECK(ncclNvlsTreeConnect(comm));
          break;
        }
      case NCCL_ALGO_COLLNET_CHAIN:
        {
          NCCLCHECK(ncclCollNetChainBufferSetup(comm));
          break;
        }
      case NCCL_ALGO_COLLNET_DIRECT:
        {
          NCCLCHECK(ncclCollNetDirectBufferSetup(comm));
          break;
        }
      case NCCL_ALGO_PAT:
        {
          NCCLCHECK(ncclTransportPatConnect(comm));
          if (comm->localRanks > 1 && ncclNvlsTransportEnabled(comm)) {
            NCCLCHECK(ncclNvlsBufferSetup(comm));
          }
          break;
        }
        // Yes, it's a dead code.  That's fine...
        // coverity[dead_error_begin]
      default:
        {
          NCCLCHECK(ncclInternalError);
        }
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclPrepareTasksAndCollPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPrepareTasksAndCollPreconnectJob* job = (ncclPrepareTasksAndCollPreconnectJob*)job_;
  struct ncclComm* comm = job->comm;
  bool needConnect = false;
  bool algoNeedConnect[NCCL_NUM_ALGORITHMS];
  memset(algoNeedConnect, 0, sizeof(bool) * NCCL_NUM_ALGORITHMS);
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECK(ncclPrepareTasks(comm, algoNeedConnect, &needConnect, /*needGenkDevComm=*/nullptr, job->simInfo));
  // Allow on-demand PAT connection without cuMem support (ROCm default), so PAT QPs can be created lazily.
  if ((comm->cuMemSupport || algoNeedConnect[NCCL_ALGO_PAT]) && needConnect) {
    // Preconnect is not meant to be captured;
    // swap to relaxed mode so CUDA graph capture works correctly.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    NCCLCHECK(ncclCollPreconnect(comm, algoNeedConnect));
    if (mode != cudaStreamCaptureModeRelaxed) CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  return ncclSuccess;
}

static ncclResult_t ncclTaskPrepareJobFunc(struct ncclAsyncJob* job_) {
  struct ncclTaskPrepareJob* job = (struct ncclTaskPrepareJob*)job_;
  struct ncclComm* comm = job->comm;
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECK(ncclTaskPrepare(comm, job->simInfo));
  return ncclSuccess;
}

static ncclResult_t ncclMgmtTaskJobFunc(struct ncclAsyncJob* job_) {
  struct ncclMgmtTaskJob* job = (struct ncclMgmtTaskJob*)job_;
  struct ncclComm* comm = job->comm;
  struct ncclAsyncJob* task = nullptr;
  ncclResult_t ret = ncclSuccess;

  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  if (comm->destroyFlag) {
    task = ncclIntruQueueDequeue(&job->comm->mgmtTaskQueue);
    NCCLCHECKGOTO(task->func(task), ret, fail);
    if (task->destructor) task->destructor((void*)task);
  } else {
    while (!ncclIntruQueueEmpty(&job->comm->mgmtTaskQueue)) {
      task = ncclIntruQueueDequeue(&job->comm->mgmtTaskQueue);
      NCCLCHECKGOTO(task->func(task), ret, fail);
      if (task->destructor) task->destructor((void*)task);
    }
  }
exit:
  return ret;
fail:
  if (task && task->destructor) task->destructor((void*)task);
  goto exit;
}

ncclResult_t ncclCollPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  struct ncclComm* comm = job->comm;
  ncclResult_t ret = ncclSuccess;
  // Preconnect is not meant to be captured;
  // swap to relaxed mode so HIP graph capture works correctly.
  bool modeChanged = false;

  if (!job_->isThreadMain) CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECKGOTO(cudaThreadExchangeStreamCaptureMode(&mode), ret, fail);
  modeChanged = (mode != cudaStreamCaptureModeRelaxed);
  NCCLCHECKGOTO(ncclCollPreconnect(comm, job->algoNeedConnect), ret, fail);

exit:
  if (modeChanged) (void)cudaThreadExchangeStreamCaptureMode(&mode);
  free(job->algoNeedConnect);
  return ret;
fail:
  goto exit;
}

struct ncclGroupSymmetricJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

struct ncclGroupDebugJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

ncclResult_t ncclCommGroupArgsGlobalCheck(struct ncclAsyncJob* job_) {
  struct ncclGroupDebugJob* job = (struct ncclGroupDebugJob*)job_;
  struct ncclComm* comm = job->comm;
  ncclResult_t ret = ncclSuccess;
  while (!ncclIntruQueueEmpty(&comm->argsInfoQueue)) {
    struct ncclArgsInfo* argsInfo = ncclIntruQueueDequeue(&comm->argsInfoQueue);
    ncclResult_t checkRet = ncclArgsGlobalCheck(argsInfo);
    free(argsInfo);
    NCCLCHECKGOTO(checkRet, ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCommGroupRegisterSymmetric(struct ncclAsyncJob* job_) {
  struct ncclGroupSymmetricJob* job = (struct ncclGroupSymmetricJob*)job_;
  struct ncclComm* comm = job->comm;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  while (!ncclIntruQueueEmpty(&comm->devrState.regTaskQueue)) {
    struct ncclDevrRegTask* task = ncclIntruQueueDequeue(&comm->devrState.regTaskQueue);
    ncclResult_t taskRet =
      ncclDevrWindowRegisterInGroup(comm, task->userPtr, task->userSize, task->winFlags, task->outWinDev);
    free(task);
    NCCLCHECKGOTO(taskRet, ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
    struct ncclDevrCommCreateTask* task = ncclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
    ncclResult_t taskRet =
      ncclDevrCommCreateInternal(comm, task->reqs, task->outDevComm, task->isInternal, task->deviceCodeVersion);
    freeDevCommRequirements(task->reqs); // free additional task memory for reqs
    free(task);
    NCCLCHECKGOTO(taskRet, ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct ncclCeInitTask* task = ncclIntruQueueDequeue(&comm->ceInitTaskQueue);
    ncclResult_t taskRet = ncclCeInit(task->comm);
    free(task);
    NCCLCHECKGOTO(taskRet, ret, fail);
  }

  if (comm->ceColl.stagingPending) {
    comm->ceColl.stagingPending = false;
    NCCLCHECKGOTO(ncclCeEnsureAllReduceStaging(comm), ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
    struct ncclRmaCeInitTask* task = ncclIntruQueueDequeue(&comm->rmaCeInitTaskQueue);
    ncclResult_t taskRet = ncclRmaCeInit(task->comm);
    free(task);
    NCCLCHECKGOTO(taskRet, ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->suspendTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->suspendTaskQueue);
    struct ncclComm* taskComm = task->comm;
    free(task);
    NCCLCHECKGOTO(ncclCommMemSuspend(taskComm), ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->resumeTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->resumeTaskQueue);
    struct ncclComm* taskComm = task->comm;
    free(task);
    NCCLCHECKGOTO(ncclCommMemResume(taskComm), ret, fail);
  }

exit:
  return ret;
fail:
  // Unlike the other queues here, nothing drains commCreateTaskQueue at teardown.
  while (!ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
    struct ncclDevrCommCreateTask* task = ncclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
    freeDevCommRequirements(task->reqs);
    free(task);
  }
  goto exit;
}

ncclResult_t doLaunches(struct ncclComm* head, int taskType) {
  ncclResult_t result = ncclSuccess;
  struct ncclComm* cliqueHead = head;
  struct ncclComm* cliqueNextHead;
  bool useBarrier = ncclParamLaunchMode == ncclLaunchModeGroup;
  // This outer loop iterates over cliques of comms which are siblings of the
  // same global entity. We calculate a clique as all comms which have the same
  // `intraComm0` value.
  do {
    struct ncclComm* comm = cliqueHead;
    bool capturingYes = false, capturingNo = false;
    do {
      (ncclCudaGraphValid(comm->planner.capturingGraph) ? capturingYes : capturingNo) = true;
      CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), result, failure);
      NCCLCHECKGOTO(ncclLaunchPrepare(comm), result, failure);
      if (useBarrier) ncclCommIntraBarrierIn(comm, 1);
      comm = comm->groupNext[taskType];
    } while (comm != nullptr && comm != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID) &&
             comm->intraComm0 == cliqueHead->intraComm0);
    cliqueNextHead = comm;

    if (capturingYes && capturingNo) {
      // We have entered barriers but are aborting without leaving them. Thus
      // these comms are permanently trashed. We need a good mechanism for
      // tracking and reporting that.
      WARN("Either none or all communicators in a ncclGroup() can be CUDA graph captured.");
      result = ncclInvalidUsage;
      goto failure;
    }

    while (true) {
      // Iterate rounds of launches for clique.
      bool moreRounds = false;
      comm = cliqueHead;
      do {
        // Iterate clique members.
        struct ncclComm* next = comm->groupNext[taskType];
        if (useBarrier) {
          // Barrier reduction result tells us if this was the final round.
          moreRounds = 0 != ncclCommIntraBarrierOut(comm);
        } else {
          moreRounds |= comm->planner.unlaunchedPlansHead != nullptr;
        }
        if (moreRounds) {
          // Pop next unlaunched kernel
          struct ncclKernelPlan* plan = comm->planner.unlaunchedPlansHead;
          if (plan != nullptr) {
            comm->planner.unlaunchedPlansHead = plan->next;
            CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), result, failure);
            NCCLCHECKGOTO(ncclLaunchKernelBefore_NoUncapturedCuda(comm, plan), result, failure);
            if (plan->isCeColl) {
              NCCLCHECKGOTO(ncclLaunchCeColl(comm, plan), result, failure);
            } else if (plan->isRma) {
              NCCLCHECKGOTO(ncclLaunchRma(comm, plan), result, failure);
            } else {
              NCCLCHECKGOTO(ncclLaunchKernel(comm, plan), result, failure);
            }
          }
          // Barrier reduction input indicates if we require further rounds.
          if (useBarrier) ncclCommIntraBarrierIn(comm, comm->planner.unlaunchedPlansHead != nullptr ? 1 : 0);
          if (plan != nullptr) {
            NCCLCHECKGOTO(ncclLaunchKernelAfter_NoCuda(comm, plan), result, failure);
          }
        } else {
          // Final round.
          CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), result, failure);
          NCCLCHECKGOTO(ncclLaunchFinish(comm), result, failure);
        }
        comm = next;
      } while (comm != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID) && comm != cliqueNextHead);
      if (!moreRounds) break;
    }
    cliqueHead = cliqueNextHead;
  } while (cliqueHead != nullptr && cliqueHead != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID));
failure:
  return result;
}

static inline void groupLocalResetJobState() {
  ncclGroupError = ncclSuccess;
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) ncclGroupCommHead[type] = NULL;
  ncclGroupCommPreconnectHead = NULL;
  ncclGroupBlocking = -1;
  ncclIntruQueueConstruct(&ncclAsyncJobs);
  return;
}

/* Reclaim planner state after ncclGroupSimulateEnd or on group failure.
 * Runs collCleanupQueue (buffer unregister), reclaims planQueue, resets planner. */
static void reclaimPlannerState(struct ncclComm* comm) {
  while (!ncclIntruQueueEmpty(&comm->planner.collCleanupQueue)) {
    struct ncclCommCallback* cb = ncclIntruQueueDequeue(&comm->planner.collCleanupQueue);
    (void)cb->fn(comm, cb);
  }
  comm->preconnectNext = reinterpret_cast<struct ncclComm*>(0x1);
  // connectSend/connectRecv are allocated as comm->nRanks * NCCL_MAX_CONNS
  for (int i = 0; i < comm->nRanks * NCCL_MAX_CONNS; i++) {
    for (int j = 0; j < MAXCHANNELS / CHANNELS_PER_MASK_WORD; j++) {
      comm->connectSend[i].masks[j] = 0UL;
      comm->connectRecv[i].masks[j] = 0UL;
    }
  }
  for (int c = 0; c < MAXCHANNELS; c++) {
    struct ncclChannelPeer** peers = comm->channels[c].peers;
    if (peers == NULL) continue;
    for (int p = 0; p < comm->nRanks; p++) {
      struct ncclChannelPeer* peerComm = peers[p];
      if (peerComm == NULL) continue;
      for (int i = 0; i < NCCL_MAX_CONNS; i++) {
        struct ncclConnector* sendConn = &peerComm->send[i];
        struct ncclConnector* recvConn = &peerComm->recv[i];
        if (sendConn->p2pOnly && sendConn->transportComm == NULL) {
          sendConn->hasSeen = 0;
          sendConn->p2pOnly = 0;
        }
        if (recvConn->p2pOnly && recvConn->transportComm == NULL) {
          recvConn->hasSeen = 0;
          recvConn->p2pOnly = 0;
        }
      }
    }
  }
  while (!ncclIntruQueueEmpty(&comm->planner.planQueue)) {
    struct ncclKernelPlan* plan = ncclIntruQueueDequeue(&comm->planner.planQueue);
    if (!plan->persistent) {
      while (!ncclIntruQueueEmpty(&plan->proxyOpQueue)) {
        struct ncclProxyOp* pxop = ncclIntruQueueDequeue(&plan->proxyOpQueue);
        ncclMemoryPoolFree(&comm->memPool_ncclProxyOp, pxop);
      }
      ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
    }
  }
  {
    ncclKernelPlanner::Peer* tmp = comm->planner.peers;
    memset(&comm->planner, 0, sizeof(comm->planner));
    comm->planner.peers = tmp;
    if (comm->planner.peers != NULL) memset(comm->planner.peers, 0, comm->nRanks * sizeof(comm->planner.peers[0]));
    comm->planner.bcast_info.minBcastPeer = INT_MAX;
    comm->planner.bcast_info.maxBcastPeer = INT_MIN;
  }
}

// Publish a per-comm groupJob link, taking the reference that link owns before
// the pointer becomes visible so every claimer of comm->groupJob owns a
// matching count. Returns false when the comm already holds a link.
static bool ncclGroupJobTryLinkComm(struct ncclGroupJob* groupJob, struct ncclComm* comm) {
  if (comm == nullptr) return false;
  ncclAtomicRefCountIncrement(&groupJob->groupRefCount);
  // Retry on weak-CAS spurious failure while the slot is still empty.
  for (;;) {
    struct ncclGroupJob* expected = nullptr;
    if (COMPILER_ATOMIC_COMPARE_EXCHANGE(&comm->groupJob, &expected, groupJob, std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
      return true;
    }
    if (expected != nullptr) {
      (void)ncclAtomicRefCountDecrement(&groupJob->groupRefCount);
      return false;
    }
  }
}

// Clears comm->groupJob and drops the reference that link owned. Returns false
// when the comm no longer points at this job, i.e. somebody else claimed it and
// now owns that reference.
static bool ncclGroupJobTryUnlinkComm(struct ncclGroupJob* groupJob, struct ncclComm* comm) {
  if (comm == nullptr) return false;
  struct ncclGroupJob* expected = groupJob;
  if (!COMPILER_ATOMIC_COMPARE_EXCHANGE(&comm->groupJob, &expected, static_cast<struct ncclGroupJob*>(nullptr),
                                        std::memory_order_acq_rel, std::memory_order_acquire)) {
    return false;
  }
  (void)ncclAtomicRefCountDecrement(&groupJob->groupRefCount);
  return true;
}

// Undo the comm->groupJob links published by the non-blocking branch of
// ncclGroupEndInternal before that groupJob is destroyed on the fail path.
// Without this a later ncclCommAbort -> ncclCommEnsureReady -> ncclGroupJobAbort
// would dereference freed memory. An init/split comm is only reachable via
// asyncJobs (it is never placed on the groupCommHead chains), so both lists
// must be walked. Only clears comms that adopted this exact groupJob.
// Callers must hold the owner reference, so the drops here cannot reach zero.
static void groupJobUnlinkComms(struct ncclGroupJob* groupJob) {
  if (!ncclIntruQueueEmpty(&groupJob->asyncJobs)) {
    struct ncclAsyncJob* job = ncclIntruQueueHead(&groupJob->asyncJobs);
    do {
      (void)ncclGroupJobTryUnlinkComm(groupJob, job->comm);
      job = job->next;
    } while (job);
  }
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    struct ncclComm* comm = groupJob->groupCommHead[type];
    while (comm != nullptr) {
      (void)ncclGroupJobTryUnlinkComm(groupJob, comm);
      comm = comm->groupNext[type];
    }
  }
}

static void groupCleanup(struct ncclComm** groupCommHeadPtr,
                         struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsPtr,
                         ncclResult_t error) {
  struct ncclComm* comm;
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    comm = groupCommHeadPtr[type];
    groupCommHeadPtr[type] = nullptr;
    while (comm != nullptr) {
      struct ncclComm* next = comm->groupNext[type];
      (void)ncclGroupCommLeave(comm, type); // overwrites comm->groupNext
      // We don't know if preconnect succeeded or happened at all, so clear
      // the flags that let `taskAppend()` skip over checking if preconnect
      // is needed, and reclaim abandoned kernel plan memory. Note ncclWork structs
      // were already reclaimed by a `ncclMemoryStackPop(&comm->memScoped)` during
      // `ncclGroupCommLeave()`.
      if (type == ncclGroupTaskTypeCollective || type == ncclGroupTaskTypeRawTask) {
        reclaimPlannerState(comm);

        { // Reset comm->planner to empty.
          ncclKernelPlanner::Peer* tmp = comm->planner.peers;
          ncclIntruQueue<ncclTaskRma, &ncclTaskRma::next>* tmpRmaQueues = comm->planner.rmaTaskQueues;
          int numRmaCtx = comm->config.numRmaCtx;

          memset(&comm->planner, 0, sizeof(comm->planner));

          comm->planner.peers = tmp;
          if (comm->planner.peers != NULL)
            memset(comm->planner.peers, 0, comm->nRanks * sizeof(comm->planner.peers[0]));
          comm->planner.bcast_info.minBcastPeer = INT_MAX;
          comm->planner.bcast_info.maxBcastPeer = INT_MIN;

          comm->planner.rmaTaskQueues = tmpRmaQueues;
          if (comm->planner.rmaTaskQueues != NULL) {
            for (int i = 0; i < numRmaCtx; i++) {
              ncclIntruQueueConstruct(&comm->planner.rmaTaskQueues[i]);
            }
          }
        }

        if (type == ncclGroupTaskTypeRawTask) {
          while (!ncclIntruQueueEmpty(&comm->rawTaskQueue.genericQueue)) {
            struct ncclRawTask* task = ncclIntruQueueDequeue(&comm->rawTaskQueue.genericQueue);
            ncclMemoryPoolFree(&comm->memPool_ncclRawTask, task);
          }
          while (!ncclIntruQueueEmpty(&comm->rawTaskQueue.bcastQueue)) {
            struct ncclRawTask* task = ncclIntruQueueDequeue(&comm->rawTaskQueue.bcastQueue);
            ncclMemoryPoolFree(&comm->memPool_ncclRawTask, task);
          }
          ncclIntruQueueConstruct(&comm->classifiedTaskQueues.symTaskQueue);
          ncclIntruQueueConstruct(&comm->classifiedTaskQueues.legacyTaskQueue);
          ncclIntruQueueConstruct(&comm->classifiedTaskQueues.allgathervTaskQueue);
          ncclIntruQueueConstruct(&comm->classifiedTaskQueues.p2pTaskQueue);
          ncclIntruQueueConstruct(&comm->classifiedTaskQueues.rmaTaskQueue);
          ncclIntruQueueConstruct(&comm->classifiedTaskQueues.ceTaskQueue);
        }
      } else if (type == ncclGroupTaskTypeMgmtTask) {
        while (!ncclIntruQueueEmpty(&comm->mgmtTaskQueue)) {
          struct ncclAsyncJob* task = ncclIntruQueueDequeue(&comm->mgmtTaskQueue);
          if (task->destructor) task->destructor((void*)task);
        }
      } else if (type == ncclGroupTaskTypeSymRegister) {
        comm->ceColl.stagingPending = false;  // its CE task was just dropped with the planner
      }
      if (!comm->config.blocking) (void)ncclCommSetAsyncError(comm, error);
      comm = next;
    }
  }

  /* reset everything */
  while (!ncclIntruQueueEmpty(asyncJobsPtr)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(asyncJobsPtr);
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking) (void)ncclCommSetAsyncError(job->comm, error);
    if (job->destructor) job->destructor((void*)job);
  }

  return;
}

static ncclResult_t asyncJobLaunch(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain,
                                   volatile bool* groupAbortFlag) {
  ncclResult_t ret = ncclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;
  bool unjoinedJob = false;  // set if a job may still be running when the loop ends

  if (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueHead(asyncJobsMain);
    if (job->next == nullptr) {
      job->isThreadMain = true;
      ncclAsyncJobMain(job);
      job->state = ncclGroupJobJoined;
      return job->result;
    }
    do {
      STDTHREADCREATE(job->thread, ncclAsyncJobMain, job);
      job = job->next;
    } while (job != nullptr);

    do {
      jobsDone = true;
      job = ncclIntruQueueHead(asyncJobsMain);
      do {
        ncclGroupJobState_t state = COMPILER_ATOMIC_LOAD(&job->state, std::memory_order_acquire);
        if (state == ncclGroupJobRunning) {
          jobsDone = false;
        } else if (state == ncclGroupJobDone) {
          int err;
          if ((err = ncclThreadJoin(job->thread)) != ncclSuccess) {
            WARN("asyncJobLaunch: failed to join thread for job");
            ret = ncclSystemError;
          }
          job->state = ncclGroupJobJoined;
          if (job->result != ncclSuccess && ret == ncclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          if (state != ncclGroupJobJoined) {
            WARN("Async job state is %d, expected %d", state, ncclGroupJobJoined);
            if (ret == ncclSuccess) ret = ncclInternalError;
            errorJobAbortFlag = true;
            unjoinedJob = true;
          }
        }

        const bool groupAborted = COMPILER_ATOMIC_LOAD(groupAbortFlag, std::memory_order_acquire);
        if (!job->destroyFlag && (groupAborted || errorJobAbortFlag == true)) groupCancelJob(job, groupAborted);

        job = job->next;
      } while (job != nullptr);
      // Let preconnect threads progress.
      if (jobsDone == false) std::this_thread::sleep_for(std::chrono::microseconds(1));
    } while (jobsDone == false);

    if (errorJobAbortFlag && !unjoinedJob && !COMPILER_ATOMIC_LOAD(groupAbortFlag, std::memory_order_acquire)) {
      groupLowerCancelFlags(asyncJobsMain);
    }

    if (ret != ncclSuccess) goto fail;
  }

exit:
  return ret;
fail:
  goto exit;
}

NCCL_PARAM(SingleProcMemRegEnable, "SINGLE_PROC_MEM_REG_ENABLE", 0);

static void ncclPrepareTasksAndCollPreconnectJobFree(void* _job) {
  struct ncclPrepareTasksAndCollPreconnectJob* job = (struct ncclPrepareTasksAndCollPreconnectJob*)_job;
  delete job;
}

static void ncclTaskPrepareJobFree(void* _job) {
  delete (struct ncclTaskPrepareJob*)_job;
}

static void ncclMgmtTaskJobFree(void* _job) {
  delete (struct ncclMgmtTaskJob*)_job;
}

static void ncclPreconnectJobFree(void* _job) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)_job;
  delete job;
}

static void ncclGroupSymmetricJobFree(void* _job) {
  struct ncclGroupSymmetricJob* job = (struct ncclGroupSymmetricJob*)_job;
  delete job;
}

// The bootstrap consensus that requires sibling local ranks to prepare concurrently is reached
// only when the first symmetric kernel can actually be selected. Checking communicator capability
// alone creates and joins one host thread per local rank for every ordinary collective.
static bool ncclPlannerMayInitializeSymmetric(struct ncclComm* comm) {
  if (comm->symkState.initialized) return false;
  for (struct ncclTaskColl* task = comm->planner.collSorter.head; task != nullptr; task = task->next) {
    if (task->symkExtract == RCCL_SYMK_EXTRACT_DENY) continue;
    int tuningFunc = ncclTuningFuncIndex(task->func);
    if (tuningFunc < 0) continue;
    // A global forced selection wins over the per-call mask, but the tuning
    // context still records which implementations that override enabled.
    rcclTuningMask effAlgMask = comm->tuningContext.forced[tuningFunc] ? rcclTuningMask() : task->algMask;
    bool symTuningEnabled = false;
    for (int i = NCCL_TUNING_SYM_KERNEL_ID_OFFSET; i < NCCL_TUNING_CE_METHOD_ID_OFFSET; i++) {
      if (comm->tuningContext.enabled[i][tuningFunc] && (effAlgMask.none() || effAlgMask.test(i))) {
        symTuningEnabled = true;
        break;
      }
    }
    if (!symTuningEnabled) continue;
    ncclDevRedOp_t symkOp = task->opHost == ncclAvg ? ncclDevSumPostDiv : task->opDev.op;
    if (ncclSymkAvailable(comm, task->func, symkOp, task->datatype, task->count)) return true;
  }
  return false;
}

static ncclResult_t ncclPrepareTasksAndCollPreconnect(
  struct ncclComm* comm, ncclSimInfo_t* simInfo,
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncCollJobs) {
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  // Concurrent prepare is needed only while a queued task can still trigger the first symk init consensus.
  // When this process owns multiple ranks, prepare them concurrently so the first rank cannot
  // block before its sibling ranks enter the same consensus.
  bool const needsConcurrentSymmetricPrepare =
    comm->intraRanks > 1 && comm->symmetricSupport && !comm->p2pCrossClique &&
    ncclPlannerMayInitializeSymmetric(comm);
  if (needsConcurrentSymmetricPrepare) {
    struct ncclPrepareTasksAndCollPreconnectJob* job;
    NEW_NOTHROW(job, ncclPrepareTasksAndCollPreconnectJob);
    job->base.func = ncclPrepareTasksAndCollPreconnectFunc;
    job->base.destructor = ncclPrepareTasksAndCollPreconnectJobFree;
    job->base.state = ncclGroupJobRunning;
    job->base.abortFlag = comm->abortFlag;
    job->base.abortFlagDev = comm->abortFlagDev;
    job->comm = comm;
    job->simInfo = simInfo;
    ncclIntruQueueEnqueue(asyncCollJobs, &job->base);
  } else {
    bool needConnect = false, needGenkDevComm = false;
    bool algoNeedConnect[NCCL_NUM_ALGORITHMS];
    memset(algoNeedConnect, 0, sizeof(bool) * NCCL_NUM_ALGORITHMS);

    CUDACHECK(cudaSetDevice(comm->cudaDev));
    NCCLCHECK(ncclPrepareTasks(comm, algoNeedConnect, &needConnect, &needGenkDevComm, simInfo));

    // Allow on-demand PAT connection without cuMem support (ROCm default), so PAT QPs can be created lazily.
    if ((comm->cuMemSupport || algoNeedConnect[NCCL_ALGO_PAT]) && needConnect) {
      ncclResult_t ret;
      struct ncclPreconnectJob* job;
      NEW_NOTHROW(job, ncclPreconnectJob);
      job->base.func = ncclCollPreconnectFunc;
      job->base.destructor = ncclPreconnectJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      if ((ret = ncclCalloc(&job->algoNeedConnect, NCCL_NUM_ALGORITHMS))) {
        delete job;
        NCCLCHECK(ret);
      }
      memcpy(job->algoNeedConnect, algoNeedConnect, sizeof(bool) * NCCL_NUM_ALGORITHMS);
      ncclIntruQueueEnqueue(asyncCollJobs, &job->base);
    }

    if (needGenkDevComm) {
      struct ncclGroupSymmetricJob* job;
      NEW_NOTHROW(job, ncclGroupSymmetricJob);
      job->base.func = ncclCommGroupRegisterSymmetric;
      job->base.undo = nullptr;
      job->base.destructor = ncclGroupSymmetricJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      ncclIntruQueueEnqueue(asyncCollJobs, &job->base);
    }
  }
  return ncclSuccess;
}

static ncclResult_t groupLaunchLegacy(struct ncclAsyncJob* job_, ncclSimInfo_t* simInfo = NULL) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGroupJob* gjob = (struct ncclGroupJob*)job_;
  struct ncclComm** groupCommHeadMain = gjob->groupCommHead;
  struct ncclComm* groupCommPreconnectHeadMain = gjob->groupCommPreconnectHead;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain = &gjob->asyncJobs;
  bool* groupAbortFlag = &gjob->abortFlag;

  if (!simInfo && groupCommPreconnectHeadMain != nullptr) {
    struct ncclComm* comm = groupCommPreconnectHeadMain;
    do {
      struct ncclPreconnectJob* job;
      NEW_NOTHROW_GOTO(job, ncclPreconnectJob, ret, fail);
      job->base.func = ncclP2PPreconnectFunc;
      job->base.undo = nullptr;
      job->base.destructor = ncclPreconnectJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      ncclIntruQueueEnqueue(asyncJobsMain, (struct ncclAsyncJob*)job);

      struct ncclComm* next = comm->preconnectNext;
      comm->preconnectNext = reinterpret_cast<struct ncclComm*>(0x1);
      comm = next;
    } while (comm != nullptr);
  }

  NCCLCHECKGOTO(asyncJobLaunch(asyncJobsMain, groupAbortFlag), ret, fail);

  // only loop through sym alloc and register tasks
  for (int type = ncclGroupTaskTypeSymRegister; type <= ncclGroupTaskTypeSymRegister; ++type) {
    if (groupCommHeadMain[type]) {
      struct ncclComm* cliqueHead = groupCommHeadMain[type];
      struct ncclComm* comm = NULL;
      struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncSymJobs;
      ncclIntruQueueConstruct(&asyncSymJobs);
      do {
        comm = cliqueHead;
        do {
          struct ncclGroupSymmetricJob* job;
          NEW_NOTHROW_GOTO(job, ncclGroupSymmetricJob, ret, fail);
          job->base.func = ncclCommGroupRegisterSymmetric;
          job->base.undo = nullptr;
          job->base.destructor = ncclGroupSymmetricJobFree;
          job->base.state = ncclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          ncclIntruQueueEnqueue(&asyncSymJobs, (struct ncclAsyncJob*)job);
          comm = comm->groupNext[type];
        } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
        NCCLCHECKGOTO(asyncJobLaunch(&asyncSymJobs, groupAbortFlag), ret, fail);
        while (!ncclIntruQueueEmpty(&asyncSymJobs)) {
          struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncSymJobs);
          if (job->destructor) job->destructor((void*)job);
        }
        cliqueHead = comm;
      } while (cliqueHead != nullptr);
    }
  }

  /* Connect channels at runtime if cumem is supported */
  if (groupCommHeadMain[ncclGroupTaskTypeCollective] != nullptr) {
    struct ncclComm* cliqueHead = groupCommHeadMain[ncclGroupTaskTypeCollective];
    struct ncclComm* comm = NULL;
    struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncCollJobs;
    struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncDebugJobs;
    ncclIntruQueueConstruct(&asyncCollJobs);
    ncclIntruQueueConstruct(&asyncDebugJobs);
    do {
      // We need to preconnect connections for collectives clique by clique to avoid
      // race condition for split shared comms which can connect the same connections
      // at the same time.
      comm = cliqueHead;
      do {
        NCCLCHECKGOTO(ncclPrepareTasksAndCollPreconnect(comm, simInfo, &asyncCollJobs), ret, fail);
        comm = comm->groupNext[ncclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      // connect
      NCCLCHECKGOTO(asyncJobLaunch(&asyncCollJobs, groupAbortFlag), ret, fail);
      while (!ncclIntruQueueEmpty(&asyncCollJobs)) {
        struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncCollJobs);
        if (job->destructor) job->destructor((void*)job);
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);

    // done with all buffer allocation, start registration and enqueue
    comm = groupCommHeadMain[ncclGroupTaskTypeCollective];
    do {
      CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);
      NCCLCHECKGOTO(ncclTasksRegAndEnqueue(comm), ret, fail);
      comm = comm->groupNext[ncclGroupTaskTypeCollective];
    } while (comm);

    // debug check
    cliqueHead = groupCommHeadMain[ncclGroupTaskTypeCollective];
    do {
      comm = cliqueHead;
      do {
        if (comm->checkMode == ncclCheckModeDebugGlobal) {
          struct ncclGroupSymmetricJob* job;
          NCCLCHECK(ncclCalloc(&job, 1));
          job->base.func = ncclCommGroupArgsGlobalCheck;
          job->base.undo = nullptr;
          job->base.destructor = free;
          job->base.state = ncclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          ncclIntruQueueEnqueue(&asyncDebugJobs, (struct ncclAsyncJob*)job);
        }
        comm = comm->groupNext[ncclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      NCCLCHECKGOTO(asyncJobLaunch(&asyncDebugJobs, groupAbortFlag), ret, fail);
      while (!ncclIntruQueueEmpty(&asyncDebugJobs)) {
        struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncDebugJobs);
        if (job->destructor) job->destructor((void*)job);
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);
  }

  if ((!simInfo) && (groupCommHeadMain[ncclGroupTaskTypeCollective] != nullptr)) {
    NCCLCHECKGOTO(doLaunches(groupCommHeadMain[ncclGroupTaskTypeCollective], ncclGroupTaskTypeCollective), ret, fail);
  }

  while (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(asyncJobsMain);
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking &&
        groupCommHeadMain[ncclGroupTaskTypeCollective] == nullptr)
      (void)ncclCommSetAsyncError(job->comm, ret);
    if (job->destructor) job->destructor((void*)job);
  }

  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    while (groupCommHeadMain[type] != nullptr) {
      struct ncclComm* comm = groupCommHeadMain[type];
      struct ncclComm* next = comm->groupNext[type];
      // Poll for callbacks sent to us from other threads. Typically these free
      // resources from to our memory pools and UB
      if (comm->reclaimSteps == GROUP_MAX_RECLAIM_STEPS) {
        NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/false), ret, fail);
        comm->reclaimSteps = 0;
      } else {
        comm->reclaimSteps++;
      }
      (void)ncclGroupCommLeave(comm, type);
      if (simInfo && type == ncclGroupTaskTypeCollective) {
        reclaimPlannerState(comm);
      }
      if (!comm->config.blocking) {
        (void)ncclCommSetAsyncError(comm, ret);
      }
      groupCommHeadMain[type] = next;
    }
  }

exit:
  return ret;
fail:
  groupCleanup(gjob->groupCommHead, &gjob->asyncJobs, ret);
  goto exit;
}

// Preparation-job errors abort communicators. Validate launch-completion-event
// usage first so invalid usage is returned without aborting the communicator.
static ncclResult_t groupValidateLaunchCompletionEvents(struct ncclComm* comm) {
  while (comm != nullptr) {
    NCCLCHECK(ncclValidateCollConfigLaunchCompletionEvents(comm));
    comm = comm->groupNext[ncclGroupTaskTypeRawTask];
  }
  return ncclSuccess;
}

static ncclResult_t groupLaunchEnqueueRearch(struct ncclAsyncJob* job_, ncclSimInfo_t* simInfo = NULL) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGroupJob* gjob = (struct ncclGroupJob*)job_;
  struct ncclComm** groupCommHeadMain = gjob->groupCommHead;
  bool* groupAbortFlag = &gjob->abortFlag;

  struct ncclComm* comm = nullptr;
  struct ncclComm* cliqueHead = nullptr;
  bool destroyFlag = false;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncMgmtTaskJobs;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncPrepareJobs;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncScheduleJobs;
  ncclIntruQueueConstruct(&asyncMgmtTaskJobs);
  ncclIntruQueueConstruct(&asyncPrepareJobs);
  ncclIntruQueueConstruct(&asyncScheduleJobs);

  NCCLCHECKGOTO(groupValidateLaunchCompletionEvents(groupCommHeadMain[ncclGroupTaskTypeRawTask]), ret, fail);

  // launch management tasks
  cliqueHead = groupCommHeadMain[ncclGroupTaskTypeMgmtTask];
  while (cliqueHead) {
    comm = cliqueHead;
    do {
      struct ncclMgmtTaskJob* job;
      NEW_NOTHROW_GOTO(job, ncclMgmtTaskJob, ret, fail);
      job->base.func = ncclMgmtTaskJobFunc;
      job->base.destructor = ncclMgmtTaskJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->base.childAbortFlag = comm->childAbortFlag;
      job->base.childAbortFlagDev = comm->childAbortFlagDev;
      job->base.destroyFlag = comm->destroyFlag;
      destroyFlag = comm->destroyFlag;
      job->comm = comm;
      ncclIntruQueueEnqueue(&asyncMgmtTaskJobs, &job->base);
      comm = comm->groupNext[ncclGroupTaskTypeMgmtTask];
    } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
    NCCLCHECKGOTO(ncclGroupJobLaunch(&asyncMgmtTaskJobs, groupAbortFlag), ret, fail);
    while (!ncclIntruQueueEmpty(&asyncMgmtTaskJobs)) {
      struct ncclAsyncJob* mgmtTaskJob = ncclIntruQueueDequeue(&asyncMgmtTaskJobs);
      if (mgmtTaskJob->destructor) mgmtTaskJob->destructor((void*)mgmtTaskJob);
    }
    cliqueHead = comm;
  }
  // prepare tasks clique by clique
  cliqueHead = groupCommHeadMain[ncclGroupTaskTypeRawTask];
  while (cliqueHead) {
    comm = cliqueHead;
    do {
      struct ncclTaskPrepareJob* job;
      NEW_NOTHROW_GOTO(job, ncclTaskPrepareJob, ret, fail);
      job->base.func = ncclTaskPrepareJobFunc;
      job->base.destructor = ncclTaskPrepareJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      job->simInfo = simInfo;
      ncclIntruQueueEnqueue(&asyncPrepareJobs, &job->base);
      comm = comm->groupNext[ncclGroupTaskTypeRawTask];
    } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
    NCCLCHECKGOTO(ncclGroupJobLaunch(&asyncPrepareJobs, groupAbortFlag), ret, fail);
    while (!ncclIntruQueueEmpty(&asyncPrepareJobs)) {
      struct ncclAsyncJob* prepareJob = ncclIntruQueueDequeue(&asyncPrepareJobs);
      if (prepareJob->destructor) prepareJob->destructor((void*)prepareJob);
    }
    cliqueHead = comm;
  }
  // Schedule and launch tasks. Scheduler and launcher module of the enqueue framework
  // is not yet implemented and falls back to the legacy launcher: a single phased
  // doLaunches over the clique, run here on the user's thread.
  if (!simInfo && groupCommHeadMain[ncclGroupTaskTypeRawTask] != nullptr) {
    NCCLCHECKGOTO(doLaunches(groupCommHeadMain[ncclGroupTaskTypeRawTask], ncclGroupTaskTypeRawTask), ret, fail);
  }

  if (destroyFlag) {
    for (int type = ncclGroupTaskTypeRawTask; type <= ncclGroupTaskTypeMgmtTask; ++type) {
      groupCommHeadMain[type] = nullptr;
    }
  } else {
    for (int type = ncclGroupTaskTypeRawTask; type <= ncclGroupTaskTypeMgmtTask; ++type) {
      while (groupCommHeadMain[type] != nullptr) {
        struct ncclComm* comm = groupCommHeadMain[type];
        struct ncclComm* next = comm->groupNext[type];
        // Poll for callbacks sent to us from other threads. Typically these free
        // resources from our memory pools and UB
        if (comm->reclaimSteps == GROUP_MAX_RECLAIM_STEPS) {
          NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/false), ret, fail);
          comm->reclaimSteps = 0;
        } else {
          comm->reclaimSteps++;
        }
        (void)ncclGroupCommLeave(comm, type);
        if (!comm->config.blocking) {
          (void)ncclCommSetAsyncError(comm, ret);
        }
        groupCommHeadMain[type] = next;
      }
    }
  }

exit:
  return ret;
fail:
  groupCleanup(gjob->groupCommHead, &gjob->asyncJobs, ret);
  goto exit;
}

static ncclResult_t groupLaunch(struct ncclAsyncJob* job_, ncclSimInfo_t* simInfo = NULL) {
  return ncclParamEnqueueRearchEnable() ? groupLaunchEnqueueRearch(job_, simInfo) : groupLaunchLegacy(job_, simInfo);
}

static ncclResult_t groupLaunchNonBlocking(struct ncclAsyncJob* job_) {
  return groupLaunch(job_ /* estimatedTime = NULL */);
}

ncclResult_t ncclGroupEndInternal(ncclSimInfo_t* simInfo) {
  ncclResult_t ret = ncclSuccess;
  ncclSimInfo_t internalSimInfo = NCCL_SIM_INFO_INITIALIZER;
  ncclSimInfo_t* internalSimInfoPtr = NULL;
  size_t realSize = 0;
  bool hasCommHead = false;
  ncclGroupJob* groupJob = NULL;
  // Set once the non-blocking branch takes its owner reference. From then on the
  // refcount decides when groupJob dies, including on the fail path.
  bool groupJobOwnerRef = false;
  int linkedComms = 0;
  internalSimInfo.magic = 0;

  if (ncclGroupDepth == 0) {
    WARN("ncclGroupEnd: not in a group call.");
    ret = ncclInvalidUsage;
    goto exit;
  }

  if (ncclProfilerApiState.profilerGroupDepth > 0) {
    ncclProfilerApiState.profilerGroupDepth--;
  }
  if (ncclProfilerApiState.profilerGroupDepth == 0) {
    NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupEndApiStart));
  }

  if ((--ncclGroupDepth) > 0) goto exit;

  if ((ret = ncclGroupError) != ncclSuccess) goto fail;

  if (simInfo) {
    memcpy((void*)&realSize, (void*)&simInfo->size, sizeof(size_t));
    realSize = realSize > sizeof(ncclSimInfo_t) ? sizeof(ncclSimInfo_t) : realSize;
    memcpy((void*)&internalSimInfo, (void*)simInfo, realSize);
    if (internalSimInfo.magic != 0x74685283) {
      WARN("ncclSimInfo_t argument not initialized via NCCL_SIM_INFO_INITIALIZER");
      ret = ncclInvalidArgument;
      goto fail;
    }
    internalSimInfoPtr = &internalSimInfo;
  }

  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    if (ncclGroupCommHead[type]) {
      hasCommHead = true;
      break;
    }
  }

  /* Only allocate groupJob if there is work to do */
  if (hasCommHead || !ncclIntruQueueEmpty(&ncclAsyncJobs) || ncclGroupCommPreconnectHead != nullptr) {
    NEW_NOTHROW_GOTO(groupJob, ncclGroupJob, ret, fail);
    ncclIntruQueueConstruct(&groupJob->asyncJobs);
    groupJob->groupRefCount = 0;
    groupJob->nonBlockingInit = false;
    memcpy(groupJob->groupCommHead, ncclGroupCommHead, sizeof(ncclGroupCommHead));
    groupJob->groupCommPreconnectHead = ncclGroupCommPreconnectHead;
    groupJob->groupError = ncclSuccess;
    groupJob->abortFlag = false;
    groupJob->joined = false;
    ncclIntruQueueTransfer(&groupJob->asyncJobs, &ncclAsyncJobs);

    /* make sure ncclGroupBlocking has been set. */
    if (ncclGroupBlocking != 0 && ncclGroupBlocking != 1) {
      WARN("Invalid group blocking state %d", ncclGroupBlocking);
      ret = ncclInternalError;
      goto fail;
    }
    // After ncclIntruQueueTransfer above, ncclAsyncJobs is empty; the jobs
    // live on groupJob->asyncJobs. Checking the emptied queue would take the
    // blocking path and hang when a peer rank is missing (ROCM-30165).
    if (ncclGroupBlocking == 0 && (ncclGroupCommPreconnectHead != nullptr || !ncclIntruQueueEmpty(&groupJob->asyncJobs))) {
      /* nonblocking group */
      if (!ncclIntruQueueEmpty(&groupJob->asyncJobs)) {
        ncclAsyncJob* job = ncclIntruQueueHead(&groupJob->asyncJobs);
        do {
          NCCLCHECKGOTO(ncclCommSetAsyncError(job->comm, ncclInProgress), ret, fail);
          job = job->next;
        } while (job);
      }

      for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
        if (ncclGroupCommHead[type]) {
          ncclComm_t comm = ncclGroupCommHead[type];
          do {
            NCCLCHECKGOTO(ncclCommSetAsyncError(comm, ncclInProgress), ret, fail);
            comm = comm->groupNext[type];
          } while (comm);
        }
      }

      groupJob->base.func = groupLaunchNonBlocking;
      {
        // Publish the links before the launch thread exists: once it runs it
        // destroys the queued jobs and rewrites groupNext, so walking either
        // list alongside it would read freed memory. launchMutex covers the
        // thread creation and the nonBlockingInit store as well, so a thread
        // that claims a link mid-publish waits here instead of trying to join a
        // thread that does not exist yet.
        std::lock_guard<std::mutex> launchLock(groupJob->launchMutex);
        // Owner reference: a claimer must not destroy groupJob while GroupEnd
        // is still using it.
        ncclAtomicRefCountIncrement(&groupJob->groupRefCount);
        groupJobOwnerRef = true;
        if (!ncclIntruQueueEmpty(&groupJob->asyncJobs)) {
          ncclAsyncJob* job = ncclIntruQueueHead(&groupJob->asyncJobs);
          do {
            if (ncclGroupJobTryLinkComm(groupJob, job->comm)) linkedComms++;
            job = job->next;
          } while (job);
        }
        for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
          if (ncclGroupCommHead[type]) {
            ncclComm_t comm = ncclGroupCommHead[type];
            do {
              if (ncclGroupJobTryLinkComm(groupJob, comm)) linkedComms++;
              comm = comm->groupNext[type];
            } while (comm);
          }
        }
        STDTHREADCREATE_GOTO(groupJob->base.thread, ncclAsyncJobMain, ret, fail, &groupJob->base);
        groupJob->nonBlockingInit = true;
      }

      if (linkedComms == 0) {
        // Every comm already held a link, so no reaper will ever see this job.
        // Retire it here: dropping the last reference instead would destroy it
        // while the launch thread is still reading it, leaving ~ncclAsyncJob's
        // join as the only thing standing between that and a use-after-free.
        (void)ncclGroupJobComplete(groupJob);
      } else if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
        delete groupJob;
      }

      ret = ncclInProgress;
    } else {
      /* blocking group */
      int savedDev;
      CUDACHECKGOTO(cudaGetDevice(&savedDev), ret, fail);
      NCCLCHECKGOTO(groupLaunch(&groupJob->base, internalSimInfoPtr), ret, fail);
      CUDACHECKGOTO(cudaSetDevice(savedDev), ret, fail);
      if (simInfo) memcpy((void*)simInfo, (void*)internalSimInfoPtr, realSize);
      delete groupJob;
    }
  } else {
    // Free when not needed (single rank case)
    delete groupJob;
  }
  /* Reset the job state for the next group call. */
  groupLocalResetJobState();

exit:
  // Profiler group API start is called inside taskAppend to get graph capture information for the event
  NCCLCHECK(ncclProfilerStopGroupApiEvent());
  return ret;
fail:
  if (groupJob) {
    groupJobUnlinkComms(groupJob);
    groupCleanup(groupJob->groupCommHead, &groupJob->asyncJobs, ret);
    // Reached from the non-blocking branch only when the launch thread failed
    // to start, with links already published. A thread that claimed one of them
    // first still holds its reference, so let the refcount pick the destroyer.
    if (!groupJobOwnerRef || ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      delete groupJob;
    }
  } else {
    groupCleanup(ncclGroupCommHead, &ncclAsyncJobs, ret);
  }
  groupLocalResetJobState();
  goto exit;
}

// True once ncclGroupEndInternal has started the launch thread, i.e. once
// base.thread is joinable. Reading nonBlockingInit under launchMutex is what
// keeps a thread that claimed a link mid-publish from joining too early.
static bool groupJobLaunched(struct ncclGroupJob* groupJob) {
  std::lock_guard<std::mutex> launchLock(groupJob->launchMutex);
  return groupJob->nonBlockingInit;
}

// Both reapers below consume the reference that came with the comm->groupJob
// link their caller claimed, so the last one out destroys the job. The join
// itself precedes the drop, so a job can never be freed from under it.
ncclResult_t ncclGroupJobComplete(struct ncclGroupJob* groupJob) {
  ncclResult_t ret = ncclSuccess;
  if (groupJob == nullptr) return ret;
  if (groupJobLaunched(groupJob) && !COMPILER_ATOMIC_EXCHANGE(&groupJob->joined, true, std::memory_order_acq_rel)) {
    ret = ncclAsyncJobComplete(&groupJob->base);
  }
  if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
    delete groupJob;
  }
  return ret;
}

ncclResult_t ncclGroupJobAbort(struct ncclGroupJob* groupJob) {
  if (groupJob == nullptr) return ncclSuccess;
  if (groupJobLaunched(groupJob) && !COMPILER_ATOMIC_EXCHANGE(&groupJob->joined, true, std::memory_order_acq_rel)) {
    COMPILER_ATOMIC_STORE(&groupJob->abortFlag, true, std::memory_order_relaxed);
    ncclAsyncJobComplete(&groupJob->base);
  }
  if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
    delete groupJob;
  }
  return ncclSuccess;
}
