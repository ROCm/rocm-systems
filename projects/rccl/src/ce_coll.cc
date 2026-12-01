/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "register_inline.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cuda.h>
#include <vector>
#include "rocmwrap.h"
#include "ce_coll.h"
#include "alltoallv_meta.h"
#include "group.h"
#include "alloc.h"
#include "bootstrap.h"
#include "ce_fault_inject.h"
#include "enqueue.h"
#include "tuning.h"

// User override: when set (>= 0) the cost model is bypassed and this byte
// threshold decides multicast (sendSize <= threshold). -1 (unset) -> cost model.
NCCL_PARAM(CeCollAgMulticastThreshold, "CE_COLL_AG_MULTICAST_THRESHOLD", -1);

#ifdef ENABLE_FAULT_INJECTION
// Common fault check helper
static ncclResult_t ceFaultCheck(struct ncclComm* comm, uint32_t bit, const char* fnName) {
  if (comm->ceColl.ceFaults & bit) {
    WARN("CE: fault injection: %s returning ncclSystemError (rank %d)", fnName, comm->rank);
    return ncclSystemError;
  }
  return ncclSuccess;
}
#endif
#include "dev_runtime.h"

ncclResult_t ncclCeLaunchPersistentReduce(const void* in, void* out, int nRanks, size_t baseChunkElems,
                                          size_t tailChunkElems, size_t chunksPerShard, size_t slotChunkElems,
                                          uint32_t* signalBuffer, size_t totalSteps, uint32_t* d_barrierSync,
                                          ncclDataType_t datatype, ncclRedOp_t op, hipStream_t stream, int coopLaunch);

RCCL_PARAM(CeMultiStreams, "CE_MULTI_STREAMS", 0);
RCCL_PARAM(CeBatchAsyncEnable, "CE_BATCH_ASYNC_ENABLE", -2);
RCCL_PARAM(CeCoopLaunch, "CE_COOP_LAUNCH", 0);
RCCL_PARAM(CeReducePerChunk, "CE_REDUCE_PER_CHUNK", 0);
RCCL_PARAM(CeReducePerChunkSlots, "CE_REDUCE_PER_CHUNK_SLOTS", NCCL_CE_REDUCE_PER_CHUNK_SLOTS);
RCCL_PARAM_DECLARE(CeReduceScatter);

#ifdef CE_BATCH_ASYNC_SUPPORTED
// Runtime detection: does the running driver actually implement hipMemcpyBatchAsync?
// Window (native 7.12 OR 7.0.2.x backport) is defined once in rocmwrap.h.
static int ncclCeBatchAsyncSupported() {
  int driverVersion;
  if (ncclCudaDriverVersion(&driverVersion) != ncclSuccess) return 0;
  return NCCL_CE_BATCH_ASYNC_VERSION_SUPPORTED(driverVersion);
}
#endif

// ncclDevrGetLsaRankPtr takes an LSA-team index, not a world rank.
// AlltoAllv still iterates world ranks (the size matrix is world-indexed);
// nNodes==1 is not identity once NCCL_LSA_TEAM_SIZE < nRanks.
static ncclResult_t ncclCePeerLsaPtr(struct ncclComm* comm, struct ncclDevrWindow* win, size_t offset, int worldRank,
                                    void** outPtr) {
  int lsaRank;
  NCCLCHECK(ncclDevrWorldToLsaRank(comm, worldRank, &lsaRank));
  return ncclDevrGetLsaRankPtr(comm, win, offset, lsaRank, outPtr);
}

static int ncclCeBatchAsyncEnable() {
  // Called once per CE collective; warn at most once to avoid flooding the log.
  static std::atomic<bool> warnedUnsupported{false};
#ifdef CE_BATCH_ASYNC_SUPPORTED
  int param = rcclParamCeBatchAsyncEnable();
  int supported = ncclCeBatchAsyncSupported();
  if (param > 0 && !supported) {
    if (!warnedUnsupported.exchange(true))
      WARN("RCCL_CE_BATCH_ASYNC_ENABLE=1 is set but hipMemcpyBatchAsync is not supported at runtime; disabling CE "
           "batch path");
    return 0;
  }
  return param >= 0 ? param : (param == -2 && supported);
#else
  if (rcclParamCeBatchAsyncEnable() > 0 && !warnedUnsupported.exchange(true))
    WARN("RCCL_CE_BATCH_ASYNC_ENABLE=1 is set but CE batch API not available; disabling");
  return 0;
#endif
}

// Captured batch copies are opt-in until their performance benefits are fully understood.
NCCL_PARAM(CeBatchCaptureEnable, "CE_BATCH_CAPTURE_ENABLE", 0);

// Chunk size used when a cudaMemcpyBatchAsync CE data batch requests
// round-robin chunking. Chunking is opt-in per batch.
NCCL_PARAM(CeChunkSize, "CE_CHUNK_SIZE", 8 * 1024 * 1024);

// On CUDA 13.1+, cudaMemcpyFlagPreferOverlapWithCompute is honored on non-Tegra platforms for cudaMemcpyBatchAsync.
// When set, intra-device copies offload to the CE. NCCL sets this flag on NCCL_CTA_POLICY=ZERO when NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1 (default).
// Set to 0 to omit the flag and leave intra-device self-copies on SMs.
// [RCCL] default 1 preserves pre-2.32 behaviour (RCCL always set hipMemcpyFlagPreferOverlapWithCompute); rule #28 exception.
NCCL_PARAM(CeMemcpyOverlapEnable, "CE_INTRA_GPU_MEMCPY_ENABLE", 1);

// Static constant for graph synchronization
static const uint32_t GRAPH_SYNC_VALUE = 1;

// Static constants for intra-batch synchronization to improve CE collective performance with large scale
// Frequency of intra-batch synchronization
static const uint32_t CE_COLL_INTRA_BATCH_SYNC_FREQ = 8;
// Message threshold for intra-batch synchronization
static const uint64_t CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD = 512 * 1024 * 1024;
// cudaMemcpyBatchAsync supports CUDA graph capture starting with CUDA 13.5.
// [RCCL] hipMemcpyBatchAsync does not support graph capture in any HIP release, so no driver version
// qualifies. Lower this to the first HIP driver version that captures it correctly.
static const int CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION = INT_MAX;

static void ceDestroyCopyStreams(struct ncclComm* comm, int nPairs) {
  for (int j = 0; j < nPairs; j++) {
    CUDACHECKIGNORE(cudaEventDestroy(comm->ceColl.copyEvents[j]));
    CUDACHECKIGNORE(cudaStreamDestroy(comm->ceColl.copyStreams[j]));
  }
  comm->ceColl.nCopyStreams = 0;
}

// Maximum size of a single sub-chunk for hierarchical collective
static constexpr size_t HIER_COLL_MAX_CHUNK_SIZE = 64 * 1024 * 1024;
// Alignment of hierarchical-collective sub-chunks. Shared by the chunk-plan
// builder and the chunk-width computation, which must agree on it.
static constexpr size_t HIER_COLL_CHUNK_ALIGN = 8 * 1024;

// --------------------------------------------------------------------
// Hierarchical CE AllGather: Ring selection and chunking
// --------------------------------------------------------------------

// The retained ring implementation only changes chunking once messages are
// clearly bandwidth-dominated.
static constexpr size_t HIER_COLL_AG_RING_HALF_AWARE_THRESHOLD = 128 * 1024 * 1024;
static constexpr size_t HIER_COLL_AG_RING_MIN_HALF_AWARE_CHUNK = 8 * 1024 * 1024;

// Ring scatter batch shape, picked from the running HIP runtime rather than the
// build's ROCm. When it completes batches with several copies per destination,
// each round fans every arrived cw and ccw chunk out in a single CE batch.
// Otherwise each contiguous arrived piece is its own batch with at most one copy
// per LSA peer, since the multi-copy batch never signals completion there.
static bool ncclHierCeAgRingSingleScatterBatch() {
  int driverVersion;
  if (ncclCudaDriverVersion(&driverVersion) != ncclSuccess) return false;
  return NCCL_CE_MULTI_COPY_PER_DST_VERSION_SUPPORTED(driverVersion);
}

// Below this per-rank size the ring stays on a single context: reaching a
// second one costs a narrower chunk, which small messages do not earn back.
static constexpr int64_t HIER_COLL_AG_RING_MULTI_CTX_THRESHOLD_DEFAULT = 4 * 1024 * 1024;

// A positive value forces the Ring path and 0 forces Direct. -1 selects
// automatically: Direct on two nodes, where the ring has a single remote peer
// and never beats Direct, and otherwise Ring once each rank's contribution
// reaches HIER_CE_COLL_AG_RAIL_RING_THRESHOLD. Direct posts every remote put at
// once, so it has the lower latency, while Ring keeps each NIC on one peer and
// wins once the transfer is bandwidth-bound. Must be set identically on all ranks.
NCCL_PARAM(HierCeCollAgRailRingEnable, "HIER_CE_COLL_AG_RAIL_RING_ENABLE", -1);

// Per-rank bytes at and above which automatic selection uses Ring on three or
// more nodes. -1 selects the built-in default. On MI350X with eight GPUs per
// node, the Ring/Direct crossover sits at 2 MiB per rank on 4, 8 and 16 nodes.
NCCL_PARAM(HierCeCollAgRailRingThreshold, "HIER_CE_COLL_AG_RAIL_RING_THRESHOLD", -1);
static constexpr int64_t HIER_COLL_AG_RAIL_RING_THRESHOLD_DEFAULT = 2 * 1024 * 1024;

// Per-peer transfer size (bytes) below which hierarchical CE collectives keep
// their inter-node rail on a single internal RMA context. Off by default (-1;
// 0 is equivalent): the collectives assign whole peers to contexts at full
// chunk width, so there is no narrowing for a size gate to protect against.
// Kept as an opt-in for fabrics where distribution does not pay. Gates only how
// many of the provisioned contexts a collective uses -- they are created at
// connect (ncclRmaProxyConnectOnce) regardless. Set identically on all ranks.
NCCL_PARAM(RmaMultiCtxThreshold, "RMA_MULTI_CTX_THRESHOLD", -1);

// Number of internal RMA contexts used by hierarchical CE collectives.
// Values above NCCL_NUM_RMA_INT_CTX are clamped.
NCCL_PARAM(HierCeCollNumCtx, "HIER_CE_COLL_NUM_CTX", -1);

// Decide multicast vs unicast for CE AllGather: a CE-only tuning mask lets
// ncclTuningCompute pick the fastest CE method (UC vs MC).
int ncclCeAllGatherUseMulticast(struct ncclComm* comm, size_t perRankBytes, int captured, int inPlace) {
  if (!comm->symkState.hasLsaMultimem) return 0;

  int64_t thresholdOverride = comm->ceColl.agMulticastThreshold;
  if (thresholdOverride >= 0) {
    return ((int64_t)perRankBytes <= thresholdOverride) ? 1 : 0;
  }

  struct ncclTuningInput_t input = {};
  input.comm = comm;
  input.tuningMask = NCCL_TUNING_MASK_CE;
  input.func = ncclFuncAllGather;
  input.datatype = ncclInt8;
  input.nBytes = perRankBytes;
  input.count = perRankBytes;
  input.captured = captured;
  input.inPlace = inPlace;

  struct ncclTuningResult_t result = NCCL_TUNING_RESULT_INIT;
  if (ncclTuningCompute(&input, &result) != ncclSuccess) return 0;
  return (result.ceMethodId == ncclCeMethodId_AllGather_MC) ? 1 : 0;
}

ncclResult_t ncclCeInit(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;

#ifdef ENABLE_FAULT_INJECTION
  NCCLCHECK(ceFaultCheck(comm, CE_FAULT_INIT, "ncclCeInit"));
#endif
  const size_t NUM_SLOTS = ncclCeReduceScatterNumStagingSlots(
      ncclCeReduceScatterStagingEnabled(rcclParamCeReduceScatter(), comm->nNodes),
      (int)rcclParamCeReducePerChunk(), rcclParamCeReducePerChunkSlots());
  comm->ceColl.numStagingSlots = NUM_SLOTS;

  // Declare every variable that is live at a goto-target label up-front, so no
  // NCCLCHECKGOTO jumps over a variable initialization (ill-formed in C++).
  uint8_t* ceDevBase = nullptr;
  uint8_t* signalBuf = nullptr;
  ncclWindow_vidmem* ceWinDev = nullptr;
  ncclWindow_vidmem* ceWinDevHost = nullptr;
  ncclWindow_vidmem* sigWinDev = nullptr;
  ncclWindow_vidmem* sigWinDevHost = nullptr;
  cudaStream_t sidestream = nullptr;
  cudaStream_t zeroStream = nullptr;
  size_t ceDevBaseSize = alignUp(comm->nRanks * sizeof(uint32_t), 16) * 2;
  size_t sigBufferSize = NUM_SLOTS * comm->nRanks * sizeof(uint32_t);
  static int64_t paramStaging = rcclParamCeArStagingBytes();
  comm->ceColl.ceArStagingBytes = ncclCeArStagingBytes(paramStaging);

  int i = 0;
  int targetStreams = 0;
  uint32_t graphSyncValue = GRAPH_SYNC_VALUE;
  // Symmetric memory runtime must be initialized before any window registration.
  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);

  // Local-only control words (no peer access -> no window registration needed).
  CUDACHECKGOTO(hipExtMallocWithFlags((void**)&comm->ceColl.d_barrierSync, 2 * sizeof(uint32_t),
                                      hipDeviceMallocUncached),
                ret, fail);
  CUDACHECKGOTO(cudaStreamCreateWithFlags(&comm->ceColl.scatterStream, cudaStreamNonBlocking), ret, fail);
  CUDACHECKGOTO(cudaEventCreateWithFlags(&comm->ceColl.synceEvent, cudaEventDisableTiming), ret, fail);
  // Signal buffer: [NUM_SLOTS][nRanks], indexed slot*nRanks + r. Symmetric window
  // so peers can ring each other's doorbells via LSA (same pattern as ceARTmpWin).
  NCCLCHECKGOTO(ncclMemAlloc((void**)&signalBuf, sigBufferSize), ret, fail);
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(comm, signalBuf, sigBufferSize, NCCL_WIN_COLL_SYMMETRIC, &sigWinDev), ret,
                fail);
  NCCLCHECKGOTO(ncclShadowPoolToHost(&comm->devrState.shadows, sigWinDev, &sigWinDevHost), ret, fail);
  comm->ceColl.signalWin = (struct ncclDevrWindow*)sigWinDevHost->winHost;
  comm->ceColl.signalBuffer = (uint32_t*)comm->ceColl.signalWin->userPtr;
  CUDACHECKGOTO(hipMemset(comm->ceColl.signalBuffer, 0, sigBufferSize), ret, fail);

  // ceSync window (ready/complete flag arrays).
  NCCLCHECKGOTO(ncclMemAlloc((void**)&ceDevBase, ceDevBaseSize), ret, fail);
  // ncclMemAlloc does not zero memory, and a stale 1 would pass the first UC sync. hipMemset only queues the fill on
  // the null stream, which registration does not wait for, so clear on a side stream and wait for that stream.
  NCCLCHECKGOTO(getSideStream(&sidestream), ret, fail);
  zeroStream = sidestream;
  if (sidestream == nullptr) CUDACHECKGOTO(cudaStreamCreateWithFlags(&zeroStream, cudaStreamNonBlocking), ret, fail);
  CUDACHECKGOTO(cudaMemsetAsync(ceDevBase, 0, ceDevBaseSize, zeroStream), ret, fail);
  CUDACHECKGOTO(cudaStreamSynchronize(zeroStream), ret, fail);
  if (sidestream == nullptr) CUDACHECKGOTO(cudaStreamDestroy(zeroStream), ret, fail);
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(comm, ceDevBase, ceDevBaseSize, NCCL_WIN_COLL_SYMMETRIC, &ceWinDev), ret,
                fail);
  NCCLCHECKGOTO(ncclShadowPoolToHost(&comm->devrState.shadows, ceWinDev, &ceWinDevHost), ret, fail);
  comm->ceColl.ceSyncWin = (struct ncclDevrWindow*)ceWinDevHost->winHost;

  comm->ceColl.baseUCSymReadyOffset = 0;
  comm->ceColl.baseUCSymComplOffset = alignUp(comm->nRanks * sizeof(uint32_t), 16);
  comm->ceColl.baseUCSymReadyPtr = (uint8_t*)comm->ceColl.ceSyncWin->userPtr + comm->ceColl.baseUCSymReadyOffset;
  comm->ceColl.baseUCSymComplPtr = (uint8_t*)comm->ceColl.ceSyncWin->userPtr + comm->ceColl.baseUCSymComplOffset;
  comm->ceColl.ceSeqNum = 0;
  // Allocate the UC barrier flag-value buffer: slot [0] tracks the running seq,
  // slot [1] holds the constant GRAPH_SYNC_VALUE for graph capture.
  NCCLCHECKGOTO(ncclCudaCalloc(&comm->ceColl.ceSeqNumDev, 2, comm->memManager), ret, fail);
  NCCLCHECKGOTO(ncclCudaMemcpy(comm->ceColl.ceSeqNumDev + 1, &graphSyncValue, 1), ret, fail);
  comm->ceColl.useCompletePtr = false;
  comm->ceColl.intraBatchSyncFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  comm->ceColl.intraBatchSyncMsgThreshold = CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD;
  comm->ceColl.nCopyStreams = 0;
  comm->ceColl.agMulticastThreshold = (int64_t)ncclParamCeCollAgMulticastThreshold();
  comm->ceColl.initialized = true;
  INFO(NCCL_INIT, "Init CE, rank %d baseUCSymReadyPtr %p, baseUCSymComplPtr %p, seq num %d", comm->rank,
       comm->ceColl.baseUCSymReadyPtr, comm->ceColl.baseUCSymComplPtr, comm->ceColl.ceSeqNum);
  {
    int multiStreams = rcclParamCeMultiStreams();
    if (multiStreams > 0) {
      targetStreams = std::min(multiStreams, (int)RCCL_CE_NUM_COPY_STREAMS);
      INFO(NCCL_INIT, "CE multi-stream enabled: rank %d using %d streams (requested=%d)", comm->rank, targetStreams,
           multiStreams);
      for (i = 0; i < targetStreams; i++) {
        CUDACHECKGOTO(cudaStreamCreateWithFlags(&comm->ceColl.copyStreams[i], cudaStreamNonBlocking), ret,
                      fail_ce_stream);
        CUDACHECKGOTO(cudaEventCreateWithFlags(&comm->ceColl.copyEvents[i], cudaEventDisableTiming), ret,
                      fail_ce_event);
        comm->ceColl.nCopyStreams++;
      }
    }
  }

  // AllReduce staging is allocated lazily in ncclCeEnsureAllReduceStaging so
  // CE AllGather/AlltoAll/Scatter/Gather do not reserve hundreds of MiB of VMM.

exit:
  return ret;
fail_ce_event:
  CUDACHECKIGNORE(cudaStreamDestroy(comm->ceColl.copyStreams[i]));
fail_ce_stream:
  INFO(NCCL_INIT, "CE init failed on rank %d after creating %d/%d copy streams", comm->rank, i, targetStreams);
  ceDestroyCopyStreams(comm, i);
  goto fail;
fail:
  comm->ceColl.initialized = false;
  // ncclCeFinalize() runs unconditionally from commFree(), including after a failed
  // init, and keys its cleanup off these members being non-NULL. Clear everything we
  // release here so finalize does not deregister/free it a second time or dereference
  // a window that is already gone.
  comm->ceColl.ceARTmpBuf = nullptr;
  comm->ceColl.ceARTmpWin = nullptr;
  if (ceWinDev != nullptr) ncclCommWindowDeregister(comm, ceWinDev);
  if (ceDevBase != nullptr) ncclMemFree(ceDevBase);
  comm->ceColl.baseUCSymReadyPtr = nullptr;
  comm->ceColl.baseUCSymComplPtr = nullptr;
  comm->ceColl.ceSyncWin = nullptr;
  if (sigWinDev != nullptr) ncclCommWindowDeregister(comm, sigWinDev);
  if (signalBuf != nullptr) ncclMemFree(signalBuf);
  comm->ceColl.signalBuffer = nullptr;
  comm->ceColl.signalWin = nullptr;
  if (comm->ceColl.d_barrierSync != nullptr) {
    CUDACHECKIGNORE(hipFree(comm->ceColl.d_barrierSync));
    comm->ceColl.d_barrierSync = nullptr;
  }
  if (comm->ceColl.scatterStream != nullptr) {
    CUDACHECKIGNORE(cudaStreamDestroy(comm->ceColl.scatterStream));
    comm->ceColl.scatterStream = nullptr;
  }
  if (comm->ceColl.synceEvent != nullptr) {
    CUDACHECKIGNORE(cudaEventDestroy(comm->ceColl.synceEvent));
    comm->ceColl.synceEvent = nullptr;
  }
  if (comm->ceColl.ceSeqNumDev != nullptr) {
    ncclCudaFree(comm->ceColl.ceSeqNumDev, comm->memManager);
    comm->ceColl.ceSeqNumDev = nullptr;
  }
  goto exit;
}

ncclResult_t ncclCeFinalize(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;

  // Clean up ceInitTaskQueue
  while (!ncclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct ncclCeInitTask* task = ncclIntruQueueDequeue(&comm->ceInitTaskQueue);
    free(task);
  }

  // Clean up CE resources
  if (comm->ceColl.baseUCSymReadyPtr != NULL) {
    if (comm->ceColl.ceSyncWin && comm->ceColl.ceSyncWin->vidmem) {
      NCCLCHECKGOTO(ncclCommWindowDeregister(comm, comm->ceColl.ceSyncWin->vidmem), ret, fail);
      NCCLCHECKGOTO(ncclMemFree(comm->ceColl.baseUCSymReadyPtr), ret, fail);
    }
    comm->ceColl.baseUCSymReadyPtr = NULL;
    comm->ceColl.baseUCSymComplPtr = NULL;
    comm->ceColl.ceSyncWin = NULL;
  }

  // Clean up CE AllReduce staging buffer
  if (comm->ceColl.ceARTmpBuf != NULL) {
    if (comm->ceColl.ceARTmpWin && comm->ceColl.ceARTmpWin->vidmem) {
      NCCLCHECKGOTO(ncclCommWindowDeregister(comm, comm->ceColl.ceARTmpWin->vidmem), ret, fail);
      NCCLCHECKGOTO(ncclMemFree(comm->ceColl.ceARTmpBuf), ret, fail);
    }
    comm->ceColl.ceARTmpBuf = NULL;
    comm->ceColl.ceARTmpWin = NULL;
  }
  if (comm->ceColl.signalBuffer != NULL) {
    if (comm->ceColl.signalWin && comm->ceColl.signalWin->vidmem) {
      NCCLCHECKGOTO(ncclCommWindowDeregister(comm, comm->ceColl.signalWin->vidmem), ret, fail);
      NCCLCHECKGOTO(ncclMemFree(comm->ceColl.signalBuffer), ret, fail);
    }
    comm->ceColl.signalBuffer = NULL;
    comm->ceColl.signalWin = NULL;
  }

  // Free the UC barrier flag-value device buffer
  if (comm->ceColl.ceSeqNumDev != NULL) {
    NCCLCHECKGOTO(ncclCudaFree(comm->ceColl.ceSeqNumDev, comm->memManager), ret, fail);
    comm->ceColl.ceSeqNumDev = NULL;
  }

  // Clean up copy streams and events
  ceDestroyCopyStreams(comm, comm->ceColl.nCopyStreams);
  if (comm->ceColl.d_barrierSync != nullptr) CUDACHECKIGNORE(hipFree(comm->ceColl.d_barrierSync));
  if (comm->ceColl.scatterStream != nullptr) CUDACHECKIGNORE(cudaStreamDestroy(comm->ceColl.scatterStream));
  if (comm->ceColl.synceEvent != nullptr) CUDACHECKIGNORE(cudaEventDestroy(comm->ceColl.synceEvent));
  comm->ceColl.initialized = false;

exit:
  return ret;
fail:
  // [RCCL] In ncclCeFinalize there are no ceWinDev/ceDevBase locals, so the
  // cleanup uses the comm->ceColl.* members directly. The NCCLCHECKIGNORE
  // helpers tolerate null pointers safely.
  goto exit;
}

bool ncclCeImplemented(ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty);

bool ncclCeAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                     ncclSymRegType_t winRegType, struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin) {
  if (!ncclCeImplemented(coll, red, ty)) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not implemented");
    return false;
  }
  if (!comm->symmetricSupport) {
    TRACE(NCCL_TUNING, "Skipping CE collective: symmetric support is not enabled");
    return false;
  }
  if (ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin)) {
    TRACE(NCCL_TUNING, "Skipping CE collective: host-backed segments are not supported");
    return false;
  }
  if (comm->nNodes > 1) {
    TRACE(NCCL_TUNING, "Skipping CE collective: comm is not a single node");
    return false;
  }
  // Prefer the initialized LSA team. Calling ncclTeamLsa before device-runtime
  // init (unit-test mocks, pre-init comms) runs ncclDevrInitOnce on incomplete
  // state and can SIGSEGV on a null peerInfo.
  int lsaRanks = comm->nRanks;
  if (comm->devrState.bigSize != 0) {
    lsaRanks = ncclTeamLsa(comm).nRanks;
  } else if (comm->localRanks > 0) {
    lsaRanks = comm->localRanks;
  }
  if (lsaRanks < comm->nRanks) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not all ranks have direct GPU-to-GPU connectivity");
    return false;
  }
  if (winRegType != ncclSymSendRegRecvReg && winRegType != ncclSymSendNonregRecvReg) {
    TRACE(NCCL_TUNING, "Skipping CE collective: window registration type %d is not supported", winRegType);
    return false;
  }

  if (coll == ncclFuncAllReduce && (ty == ncclFloat8e4m3 || ty == ncclFloat8e5m2)) {
    WARN("Skipping CE AllReduce: unsupported datatype: Float8");
    return false;
  }
  return true;
}

bool ncclCeAlltoAllvEligible(struct ncclComm* comm, ncclDataType_t datatype, ncclSymRegType_t winRegType,
                             bool hasSysmemSegment, bool capturing) {
  if (ncclGroupDepth != 0) return false;
  if (!(comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO)) return false;
  if (hasSysmemSegment || capturing) return false;
  return ncclCeAvailable(comm, ncclFuncAlltoAllv, ncclDevSum, datatype, winRegType, nullptr, nullptr);
}

bool ncclHierCeAlltoAllvEligible(struct ncclComm* comm, ncclDataType_t datatype, ncclSymRegType_t winRegType,
                                 struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin,
                                 bool hasSysmemSegment, bool capturing) {
  if (ncclGroupDepth != 0) return false;
  if (!(comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO)) return false;
  if (hasSysmemSegment || capturing) return false;
  return ncclHierCeAvailable(comm, ncclFuncAlltoAllv, ncclDevSum, datatype, winRegType, sendWin, recvWin);
}

bool ncclCeAlltoAllEligible(struct ncclComm* comm, ncclDataType_t datatype, ncclSymRegType_t winRegType,
                            bool hasSysmemSegment, bool capturing) {
  if (ncclGroupDepth != 0) return false;
  if (!(comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO)) return false;
  if (hasSysmemSegment || capturing) return false;
  // Single-node CE only: hier CE is multi-node and launch is still LSA-only.
  return ncclCeAvailable(comm, ncclFuncAlltoAll, ncclDevSum, datatype, winRegType, nullptr, nullptr);
}

bool ncclCeScratchAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                            ncclSymRegType_t winRegType) {
  if (!ncclCeImplemented(coll, red, ty)) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not implemented");
    return false;
  }
  if (comm->nNodes > 1) {
    TRACE(NCCL_TUNING, "Skipping CE collective: comm is not a single node");
    return false;
  }
  // The scratch routines address peers by LSA rank, so a team that does not
  // cover the comm would touch only lsaSize slices, at the wrong indices.
  // Reachable on a single node via NCCL_LSA_TEAM_SIZE. Prefer the initialized
  // LSA team; calling ncclTeamLsa before device-runtime init (unit-test mocks,
  // pre-init comms) can SIGSEGV on a null peerInfo.
  int lsaRanks = comm->nRanks;
  if (comm->devrState.bigSize != 0) {
    lsaRanks = ncclTeamLsa(comm).nRanks;
  } else if (comm->localRanks > 0) {
    lsaRanks = comm->localRanks;
  }
  if (lsaRanks < comm->nRanks) {
    TRACE(NCCL_TUNING, "Skipping CE collective: LSA team does not cover the comm");
    return false;
  }
  if (!comm->symmetricSupport) {
    TRACE(NCCL_TUNING, "Skipping CE collective: symmetric support is not enabled");
    return false;
  }
  // Scratch path writes output to ddaScratch, not the user recv buffer.
  // Reject if recv is already a registered symmetric window.
  if (winRegType == ncclSymSendRegRecvReg || winRegType == ncclSymSendNonregRecvReg) {
    TRACE(NCCL_TUNING, "Skipping CE scratch: recv buffer is registered");
    return false;
  }
  return true;
}

bool ncclCeImplemented(ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty) {
  int driverVersion;
  if (ncclCudaDriverVersion(&driverVersion) != ncclSuccess) return false;

  // CE is supported in ROCm 7.12+ and the 7.0.2.x range [7.0.2.2, 7.0.3.0).
  // hipDriverGetVersion() encodes as MAJOR*10000000 + MINOR*100000 + PATCH*1000 + BUILD;
  //   ROCm 7.12.0   → 71200000
  //   ROCm 7.0.2.2  → 70051831  (lower bound of the 7.0.2.x backport range)
  //   ROCm 7.0.3.0  → 70060000  (exclusive upper bound)
  if (driverVersion >= 71200000 || (driverVersion >= 70051831 && driverVersion < 70060000)) {
    switch (coll) {
    case ncclFuncAllGather:
    case ncclFuncAlltoAll:
    case ncclFuncAlltoAllv:
    case ncclFuncScatter:
    case ncclFuncGather:
      return true;
    case ncclFuncAllReduce:
    case ncclFuncReduceScatter:
      // The CE local reduce kernels have no fp8 instantiation (ce_reduce.cc returns ncclInvalidArgument).
      return ty != ncclFloat8e4m3 && ty != ncclFloat8e5m2;
    default:
      return false;
    }
  }
  return false;
}

ncclResult_t ncclPrepMCSync(struct ncclComm* comm, bool isComplete, hipStreamBatchMemOpParams* batchParams,
                            size_t* opIdx, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  uint32_t* readyPtrs = (uint32_t*)comm->ceColl.baseUCSymReadyPtr;
  uint32_t* completePtrs = (uint32_t*)comm->ceColl.baseUCSymComplPtr;

  bool capturing = ncclCudaGraphValid(comm->planner.capturingGraph);
  uint32_t currentSeq = ++comm->ceColl.ceSeqNum;

  // Wait value is either the constant graph sync value or the sequence number
  uint32_t waitValue = capturing ? GRAPH_SYNC_VALUE : currentSeq;

  // Use multi-cast address as destination pointer
  void* mcDstPtr;
  void* dstPtr = isComplete ? (void*)&completePtrs[myLsaRank] : (void*)&readyPtrs[myLsaRank];
  size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;
  NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, comm->ceColl.ceSyncWin, offset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);

  // Store the updated sequence number in the device buffer.
  if (!capturing) {
    CUCHECKGOTO(cuStreamWriteValue32(stream, (CUdeviceptr)comm->ceColl.ceSeqNumDev, currentSeq,
                                    CU_STREAM_WRITE_VALUE_DEFAULT),
              ret, fail);
  }

  // Write our own ready/complete flag to the multi-cast address
  CUDACHECKGOTO(cudaMemcpyAsync(mcDstPtr, comm->ceColl.ceSeqNumDev + capturing, sizeof(uint32_t),
                              cudaMemcpyDeviceToDevice, stream),
              ret, fail);

  // Add local wait operations for every other LSA rank.
  for (int r = 0; r < lsaSize; ++r) {
    if (r == myLsaRank) continue;
    batchParams[*opIdx] = {};
    batchParams[*opIdx].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    batchParams[*opIdx].waitValue.address = (CUdeviceptr)(isComplete ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
    batchParams[*opIdx].waitValue.value = waitValue;
    batchParams[*opIdx].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    (*opIdx)++;
  }

  exit:
  return ret;
  fail:
  goto exit;
}
// Capture: issue peer writes as a separate stream batch so the captured graph
// orders write → wait → reset (reset is a second batch in ncclMemOpSync). Fusing
// write+wait+reset in one HIP batch can hang on replay.
static ncclResult_t ncclPrepUCSyncCapture(struct ncclComm* comm, bool isComplete, uint32_t* readyPtrs,
                                         uint32_t* completePtrs, uint32_t waitValue, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  hipStreamBatchMemOpParams* writeParams = nullptr;
  size_t writeIdx = 0;
  void* dstPtr = isComplete ? (void*)&completePtrs[comm->rank] : (void*)&readyPtrs[comm->rank];
  size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;
  int lsaSize = comm->devrState.lsaTeamSize;
  int lsaSelf = comm->devrState.lsaTeamSelf;

  NCCLCHECKGOTO(ncclCalloc(&writeParams, lsaSize), ret, fail);
  for (int i = 0; i < lsaSize; ++i) {
    if (i == lsaSelf) continue;
    void* peerDstPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, comm->ceColl.ceSyncWin, offset, i, &peerDstPtr), ret, fail);
    writeParams[writeIdx] = {};
    writeParams[writeIdx].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    writeParams[writeIdx].writeValue.address = (CUdeviceptr)peerDstPtr;
    writeParams[writeIdx].writeValue.value = waitValue;
    writeParams[writeIdx].writeValue.flags = 0;
    writeIdx++;
  }
  if (writeIdx) {
    CUCHECKGOTO(hipStreamBatchMemOp(stream, writeIdx, writeParams, 0), ret, fail);
  }

exit:
  free(writeParams);
  return ret;
fail:
  goto exit;
}

// Non-capture: fuse peer writes into batchParams with waits (one submit, lower latency).
static ncclResult_t ncclPrepUCSyncNonCapture(struct ncclComm* comm, bool isComplete, uint32_t* readyPtrs,
                                            uint32_t* completePtrs, uint32_t waitValue,
                                            hipStreamBatchMemOpParams* batchParams, size_t* opIdx) {
  ncclResult_t ret = ncclSuccess;
  void* dstPtr = isComplete ? (void*)&completePtrs[comm->rank] : (void*)&readyPtrs[comm->rank];
  size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;

  int lsaSize = comm->devrState.lsaTeamSize;
  int lsaSelf = comm->devrState.lsaTeamSelf;
  for (int i = 0; i < lsaSize; ++i) {
    if (i == lsaSelf) continue;
    void* peerDstPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, comm->ceColl.ceSyncWin, offset, i, &peerDstPtr), ret, fail);
    batchParams[*opIdx] = {};
    batchParams[*opIdx].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    batchParams[*opIdx].writeValue.address = (CUdeviceptr)peerDstPtr;
    batchParams[*opIdx].writeValue.value = waitValue;
    batchParams[*opIdx].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    (*opIdx)++;
  }

exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclPrepUCSync(struct ncclComm* comm, bool isComplete, hipStreamBatchMemOpParams* batchParams,
                            size_t* opIdx, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

#ifdef ENABLE_FAULT_INJECTION
  NCCLCHECK(ceFaultCheck(comm, CE_FAULT_SYNC_PREP, "ncclPrepUCSync"));
#endif

  uint32_t* readyPtrs = (uint32_t*)comm->ceColl.baseUCSymReadyPtr;
  uint32_t* completePtrs = (uint32_t*)comm->ceColl.baseUCSymComplPtr;
  bool capturing = ncclCudaGraphValid(comm->planner.capturingGraph);
  uint32_t currentSeq = ++comm->ceColl.ceSeqNum;
  uint32_t waitValue = capturing ? GRAPH_SYNC_VALUE : currentSeq;
  int lsaSize = comm->devrState.lsaTeamSize;
  int lsaSelf = comm->devrState.lsaTeamSelf;
  int* lsaRankList = comm->devrState.lsaTeamRankList;

  if (capturing) {
    NCCLCHECKGOTO(ncclPrepUCSyncCapture(comm, isComplete, readyPtrs, completePtrs, waitValue, stream), ret, fail);
  } else {
    NCCLCHECKGOTO(ncclPrepUCSyncNonCapture(comm, isComplete, readyPtrs, completePtrs, waitValue, batchParams, opIdx),
                  ret, fail);
  }

  // Wait on each LSA peer's slot in the local ready/complete array. Slots stay
  // indexed by global rank (the arrays are nRanks-wide); lsaRankList maps LSA
  // index -> global rank so the writer/waiter agree on the slot.
  for (int i = 0; i < lsaSize; ++i) {
    if (i == lsaSelf) continue;
    int r = lsaRankList[i];
    batchParams[*opIdx] = {};
    batchParams[*opIdx].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    batchParams[*opIdx].waitValue.address =
      (CUdeviceptr)(isComplete ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
    batchParams[*opIdx].waitValue.value = waitValue;
    batchParams[*opIdx].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    (*opIdx)++;
  }

exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclMemOpSync(struct ncclComm* comm, cudaStream_t stream, struct ncclCeCollArgs* args) {
  ncclResult_t ret = ncclSuccess;
  struct ncclProfilerEventRef ceSyncHandle = {};
  int lsaSize = comm->devrState.lsaTeamSize;

  // Get pointers to the ready and complete synchronization arrays
  uint32_t* readyPtrs = (uint32_t*)comm->ceColl.baseUCSymReadyPtr;
  uint32_t* completePtrs = (uint32_t*)comm->ceColl.baseUCSymComplPtr;

  // Multicast sync needs a multimem mapping over the LSA team, which a
  // cross-clique (scale-up) comm does not have. hasLsaMultimem is the same
  // signal the symmetric kernels and enqueue use, so the selection here, the
  // op-count sizing below and the [Copy Engine] marker cannot disagree.
  const bool useMCSync = comm->symkState.hasLsaMultimem;

  // Allocate enough slots for all possible ops. PrepUC/MC sync iterate the LSA
  // team (not comm->nRanks); size with nRanks so a stale lsaSize of 0 cannot
  // under-allocate, matching the nRanks-wide ready/complete arrays.
  size_t batchSize = (useMCSync ? NCCL_CE_SYNC_OPS_PER_RANK_MC : NCCL_CE_SYNC_OPS_PER_RANK_UC) * comm->nRanks;
  size_t opIdx = 0;
  hipStreamBatchMemOpParams* batchParams = nullptr;

  NCCLCHECKGOTO(ncclProfilerStartCeSyncEvent(comm, args, stream, &ceSyncHandle), ret, fail);

  // Prepare batch memory operations for synchronization
  NCCLCHECKGOTO(ncclCalloc(&batchParams, batchSize), ret, fail);

  if (useMCSync) {
    NCCLCHECKGOTO(ncclPrepMCSync(comm, comm->ceColl.useCompletePtr, batchParams, &opIdx, stream), ret, fail);
  } else {
    NCCLCHECKGOTO(ncclPrepUCSync(comm, comm->ceColl.useCompletePtr, batchParams, &opIdx, stream), ret, fail);
  }

  // Execute the wait batch first and let it fully drain. The reset-to-0 ops
  // MUST run strictly after every wait is satisfied: if they share one batch
  // with the waits, ROCm's hipStreamBatchMemOp does not guarantee the resets
  // wait for the wait ops, so a reset can clobber a peer's flag mid-barrier
  // and hang graph replay. Issuing them as a separate, stream-ordered batch
  // forces reset-after-wait.
  CUCHECKGOTO(hipStreamBatchMemOp(stream, opIdx, batchParams, 0), ret, fail);

  // For graph capture, reset our flag array to 0 in a separate batch so the
  // fixed-value barrier can be replayed.
  if (ncclCudaGraphValid(comm->planner.capturingGraph)) {
    size_t resetIdx = 0;
    for (int i = 0; i < lsaSize; i++) {
      int r = comm->devrState.lsaTeamRankList[i];
      batchParams[resetIdx] = {};
      batchParams[resetIdx].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
      batchParams[resetIdx].writeValue.address =
        (CUdeviceptr)(comm->ceColl.useCompletePtr ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
      batchParams[resetIdx].writeValue.value = 0;
      // CU_STREAM_WRITE_VALUE_DEFAULT is a CUDA-specific constant with no HIP equivalent.
      // This field must be initialized to satisfy the CUDA-compatible struct definition,
      // but the HIP runtime does not use this flag and treats it as 0.
      batchParams[resetIdx].writeValue.flags = 0;
      resetIdx++;
    }
    CUCHECKGOTO(hipStreamBatchMemOp(stream, resetIdx, batchParams, 0), ret, fail);
  }

  // Toggle the flag for next call
  comm->ceColl.useCompletePtr = !comm->ceColl.useCompletePtr;

exit:
  // Stop unconditionally: the handle is only valid once the event started.
  ncclProfilerStopCeSyncEvent(comm, &ceSyncHandle, stream);
  free(batchParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCeInitBatchOpsParams(struct ncclCeBatchOpsParams* params, int nRanks) {
  ncclResult_t ret = ncclSuccess;

  params->srcs = nullptr;
  params->dsts = nullptr;
  params->sizes = nullptr;
  params->numOps = 0;
  params->chunking = false;
  params->intraBatchSync = false;
#ifdef CE_BATCH_ASYNC_SUPPORTED
  params->attrs = nullptr;
  params->attrIdxs = nullptr;
  params->numAttrs = 0;
#endif

  NCCLCHECKGOTO(ncclCalloc(&params->srcs, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->dsts, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->sizes, nRanks), ret, fail);
#ifdef CE_BATCH_ASYNC_SUPPORTED
  NCCLCHECKGOTO(ncclCalloc(&params->attrs, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->attrIdxs, nRanks), ret, fail);
#endif
exit:
  return ret;
fail:
  goto exit;
}

void ncclCeFreeBatchOpsParams(struct ncclCeBatchOpsParams* params) {
  if (params->srcs) {
    free(params->srcs);
    params->srcs = nullptr;
  }
  if (params->dsts) {
    free(params->dsts);
    params->dsts = nullptr;
  }
  if (params->sizes) {
    free(params->sizes);
    params->sizes = nullptr;
  }
  // Reset the counters and the sync flag too, not just the pointers. The
  // hierarchical collectives release the same params twice (once per chunk
  // batch, once at exit), and a stale numOps would make the second release look
  // like it still describes a populated batch.
  params->numOps = 0;
  params->chunking = false;
  params->intraBatchSync = false;
#ifdef CE_BATCH_ASYNC_SUPPORTED
  if (params->attrs) {
    free(params->attrs);
    params->attrs = nullptr;
  }
  if (params->attrIdxs) {
    free(params->attrIdxs);
    params->attrIdxs = nullptr;
  }
  params->numAttrs = 0;
#endif
}

#ifdef CE_BATCH_ASYNC_SUPPORTED
static ncclResult_t ncclCeLaunchChunkedMemcpyBatchAsync(struct ncclCeBatchOpsParams* params, size_t chunkSize,
                                                        cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  size_t maxSize = 0;
  for (int i = 0; i < params->numOps; i++) {
    maxSize = std::max(maxSize, params->sizes[i]);
  }
  size_t numRounds = maxSize == 0 ? 0 : 1 + (maxSize - 1) / chunkSize;

  ncclUniqueArrayPtr<void*> tmpDsts{nullptr};
  ncclUniqueArrayPtr<void*> tmpSrcs{nullptr};
  ncclUniqueArrayPtr<size_t> tmpSizes{nullptr};
  NCCLCHECKGOTO(ncclCalloc(tmpDsts, params->numOps), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(tmpSrcs, params->numOps), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(tmpSizes, params->numOps), ret, fail);

  // Submit one batch per round. CUDA guarantees stream ordering between
  // batches, but does not guarantee the execution order of copies within
  // a batch, so flattening every chunk into one batch would not pace the
  // destinations in round-robin waves.
  for (size_t round = 0; round < numRounds; round++) {
    size_t offset = round * chunkSize;
    int nWaveOps = 0;
    for (int i = 0; i < params->numOps; i++) {
      if (offset >= params->sizes[i]) continue;
      size_t bytes = std::min(params->sizes[i] - offset, chunkSize);
      tmpDsts[nWaveOps] = (uint8_t*)params->dsts[i] + offset;
      tmpSrcs[nWaveOps] = (uint8_t*)params->srcs[i] + offset;
      tmpSizes[nWaveOps] = bytes;
      nWaveOps++;
    }

    if (nWaveOps == 0) continue;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    CUDACHECKGOTO(hipMemcpyBatchAsync(
#else
    CUDACHECKGOTO(cudaMemcpyBatchAsync(
#endif
                    tmpDsts.get(), tmpSrcs.get(), tmpSizes.get(), nWaveOps, params->attrs, params->attrIdxs,
                    params->numAttrs, nullptr, stream),
                  ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}
#endif

ncclResult_t ncclCeLaunchBatchOps(struct ncclComm* comm, struct ncclCeBatchOpsParams* params, cudaStream_t stream,
                                  struct ncclCeCollArgs* args) {
  ncclResult_t ret = ncclSuccess;
  bool capturing = ncclCudaGraphValid(comm->planner.capturingGraph);
  // Set only when NCCL_CE_BATCH_CAPTURE_ENABLE opts captured collectives into batch copies.
  bool batchUnderCapture = false;
  int64_t chunkSizeParam = ncclParamCeChunkSize();
  size_t ceChunkSize = chunkSizeParam > 0 ? (size_t)chunkSizeParam : 0;
  struct ncclProfilerEventRef ceBatchHandle = {};
  // Copy streams forked from stream; fail rejoins them so queued copies stay ordered before stream.
  int forkedStreams = 0;

#ifdef ENABLE_FAULT_INJECTION
  NCCLCHECK(ceFaultCheck(comm, CE_FAULT_LAUNCH_OP, "ncclCeLaunchBatchOps"));
#endif

  // cudaMemcpyBatchAsync does not accept the legacy null stream (e.g. PyTorch null stream).
  // Fall back to cudaMemcpyAsync per-op when stream is NULL.
  bool isLegacyStream;
  if (capturing) {
    // cudaStreamGetId is not capture-safe.
    isLegacyStream = stream == NULL || stream == cudaStreamLegacy;
  } else {
    NCCLCHECKGOTO(ncclCudaStreamIsLegacyNull(stream, &isLegacyStream), ret, fail);
  }

  // Start CE batch profiling
  NCCLCHECKGOTO(ncclProfilerStartCeBatchEvent(comm, args, params, stream, &ceBatchHandle), ret, fail);

  // Check if there are any operations to perform
  if (params->numOps == 0) goto exit;

#ifdef CE_BATCH_ASYNC_SUPPORTED
  // Captured batch copies are opt-in (NCCL_CE_BATCH_CAPTURE_ENABLE) and, as upstream, need a driver
  // that can capture batch copies, besides the runtime batch-API support check.
  if (capturing && !isLegacyStream && ncclParamCeBatchCaptureEnable() && ncclCeBatchAsyncEnable()) {
    int driverVersion = 0;
    static int reported = 0;
    if (ncclCudaDriverVersion(&driverVersion) == ncclSuccess &&
        driverVersion >= CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION) {
      batchUnderCapture = true;
      if (comm->rank == 0 && COMPILER_ATOMIC_EXCHANGE(&reported, 1, std::memory_order_relaxed) == 0)
        INFO(NCCL_INIT, "hipMemcpyBatchAsync enabled under graph capture");
    } else if (comm->rank == 0 && COMPILER_ATOMIC_EXCHANGE(&reported, 1, std::memory_order_relaxed) == 0) {
      INFO(NCCL_INIT, "NCCL_CE_BATCH_CAPTURE_ENABLE ignored: hipMemcpyBatchAsync does not support graph capture "
                      "with driver version %d",
           driverVersion);
    }
  }
#endif

  //--------------Graph capture / legacy stream--------------
  // cudaMemcpyBatchAsync is not used during CUDA graph capture (unless opted in above) or
  // with the legacy null stream (e.g. PyTorch's null stream); fall back to per-op cudaMemcpyAsync.
  if ((capturing && !batchUnderCapture) || isLegacyStream) {
    for (int i = 0; i < params->numOps; i++) {
      CUDACHECKGOTO(cudaMemcpyAsync((void*)params->dsts[i], (void*)params->srcs[i], params->sizes[i],
                                    cudaMemcpyDeviceToDevice, stream),
                    ret, fail);

      if (params->intraBatchSync && ((i + 1) % comm->ceColl.intraBatchSyncFreq == 0) && ((i + 1) < params->numOps)) {
        NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
      }
    }
    // Force an even sync count so useCompletePtr returns to its pre-launch
    // state; an odd count leaves the toggle flipped and desyncs the next
    // ready/complete barrier on graph replay. (ported from NCCL)
    // [RCCL] Capture only: on the legacy null stream an extra barrier pairs against peers on streams that skip it.
    if (capturing && params->intraBatchSync &&
        ((params->numOps + comm->ceColl.intraBatchSyncFreq - 1) / comm->ceColl.intraBatchSyncFreq) % 2 == 0) {
      NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
    }
  }
  //--------------No graph capture (or opted-in captured batch)--------------
  else {
#ifdef CE_BATCH_ASYNC_SUPPORTED
    if (ncclCeBatchAsyncEnable()) {
      // Use batch copy when supported for this stream and capture state.
      params->attrs[0] = {};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
      params->attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
      if (ncclParamCeMemcpyOverlapEnable()) {
        params->attrs[0].flags = hipMemcpyFlagPreferOverlapWithCompute;
      }
#else
      params->attrs[0].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      if (ncclParamCeMemcpyOverlapEnable()) {
        params->attrs[0].flags = cudaMemcpyFlagPreferOverlapWithCompute;
      }
#endif
      params->attrIdxs[0] = 0;
      params->numAttrs = 1;

      if (params->chunking && ceChunkSize > 0) {
        INFO(NCCL_COLL, "CE: rank %d -> Batch path with round-robin chunking (chunkSize=%zu), numOps=%zu", comm->rank,
             ceChunkSize, params->numOps);
        NCCLCHECKGOTO(ncclCeLaunchChunkedMemcpyBatchAsync(params, ceChunkSize, stream), ret, fail);
      } else if (params->intraBatchSync) {
      // Break into multiple batches with sync between them
        int batchSize = comm->ceColl.intraBatchSyncFreq;
        for (int i = 0; i < params->numOps; i += batchSize) {
          int currentBatchSize = (i + batchSize <= params->numOps) ? batchSize : params->numOps - i;
          INFO(NCCL_COLL,
               "CE: rank %d -> Batch path with intraBatchSync (hipMemcpyBatchAsync, intraBatchSync), numOps=%zu, "
               "batchSize=%d",
               comm->rank, params->numOps, currentBatchSize);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
          CUDACHECKGOTO(hipMemcpyBatchAsync(
#else
          CUDACHECKGOTO(cudaMemcpyBatchAsync(
#endif
                          (void**)&params->dsts[i], (void**)&params->srcs[i], &params->sizes[i], currentBatchSize,
                          params->attrs, params->attrIdxs, params->numAttrs, nullptr, stream),
                        ret, fail);
        // Sync after each batch
          if (i + batchSize < params->numOps) {
            NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
          }
        }
        // [RCCL] Under capture, force an even sync count as the per-op fallback above does, so useCompletePtr
        // returns to its pre-launch state on every graph replay.
        if (batchUnderCapture && ((params->numOps + batchSize - 1) / batchSize) % 2 == 0) {
          NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
        }
      } else {
      // Use single batch for all operations
        INFO(NCCL_COLL, "CE: rank %d -> Batch path without intraBatchSync (hipMemcpyBatchAsync), numOps=%zu",
             comm->rank, params->numOps);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        CUDACHECKGOTO(hipMemcpyBatchAsync(
#else
        CUDACHECKGOTO(cudaMemcpyBatchAsync(
#endif
                        (void**)params->dsts, (void**)params->srcs, params->sizes, params->numOps, params->attrs,
                        params->attrIdxs, params->numAttrs, nullptr, stream),
                      ret, fail);
      }
    } else  // CE batch async disabled — fall through to non-batch paths below
#endif // CE_BATCH_ASYNC_SUPPORTED
      if (comm->ceColl.nCopyStreams > 0 && (int)params->numOps > 1 && !params->intraBatchSync) {
        int nStreams = comm->ceColl.nCopyStreams;
        int activeStreams = ((int)params->numOps < nStreams) ? (int)params->numOps : nStreams;
        INFO(NCCL_COLL, "CE: rank %d -> No-Batch Multi-Stream path (%d streams), numOps=%zu", comm->rank, activeStreams,
             params->numOps);

      // Make copy streams wait on the main stream
        for (int s = 0; s < activeStreams; s++) {
          CUDACHECKGOTO(cudaEventRecord(comm->ceColl.copyEvents[s], stream), ret, fail);
          CUDACHECKGOTO(cudaStreamWaitEvent(comm->ceColl.copyStreams[s], comm->ceColl.copyEvents[s], 0), ret, fail);
          forkedStreams = s + 1;
        }

      // Distribute copies round-robin across streams
        for (int i = 0; i < (int)params->numOps; i++) {
          int s = i % activeStreams;
          CUDACHECKGOTO(cudaMemcpyAsync((void*)params->dsts[i], (void*)params->srcs[i], params->sizes[i],
                                        cudaMemcpyDeviceToDevice, comm->ceColl.copyStreams[s]),
                        ret, fail);
        }

      // Make main stream wait on all copy streams
        for (int s = 0; s < activeStreams; s++) {
          CUDACHECKGOTO(cudaEventRecord(comm->ceColl.copyEvents[s], comm->ceColl.copyStreams[s]), ret, fail);
          CUDACHECKGOTO(cudaStreamWaitEvent(stream, comm->ceColl.copyEvents[s], 0), ret, fail);
        }
      } else {
      // For older ROCm versions, fall back to individual transfers
        INFO(NCCL_COLL, "CE: rank %d -> No-Batch Single-Stream path (cudaMemcpyAsync), numOps=%zu", comm->rank,
             params->numOps);
        for (int i = 0; i < params->numOps; i++) {
          CUDACHECKGOTO(cudaMemcpyAsync((void*)params->dsts[i], (void*)params->srcs[i], params->sizes[i],
                                        cudaMemcpyDeviceToDevice, stream),
                        ret, fail);

          if (params->intraBatchSync && ((i + 1) % comm->ceColl.intraBatchSyncFreq == 0) &&
              ((i + 1) < params->numOps)) {
            NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
          }
        }
      }
  }

exit:
  // Stop CE batch profiling - always attempt if started, even on error
  ncclProfilerStopCeBatchEvent(comm, &ceBatchHandle, stream);
  return ret;
fail:
  for (int s = 0; s < forkedStreams; s++) {
    CUDACHECKIGNORE(cudaEventRecord(comm->ceColl.copyEvents[s], comm->ceColl.copyStreams[s]));
    CUDACHECKIGNORE(cudaStreamWaitEvent(stream, comm->ceColl.copyEvents[s], 0));
  }
  goto exit;
}

ncclResult_t ncclCeAllGather(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff + myLsaRank * chunkBytes;
  void* peerRecvBuff;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};

  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, lsaSize), ret, fail);

  // Ensure all ranks are ready before starting transfers. The DDA-scratch path instead syncs after its copy-back
  // (ncclLaunchCeColl), so a peer's scratch is already free when this call pushes into it.
  if (!args->useDda) {
    NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
  }

  // declare-then-assign: NCCLCHECKGOTO's goto can't cross a scalar initialization.
  bool agUseMulticast;
  // [RCCL] The DDA path addresses peers through ddaPeerBases instead of a window, so it
  // cannot take the multicast route.
  agUseMulticast =
    !args->useDda &&
    ncclCeAllGatherUseMulticast(comm, chunkBytes, ncclCudaGraphValid(comm->planner.capturingGraph),
                                ncclAllGatherIsInPlace(args->sendBuff, args->recvBuff, myLsaRank, chunkBytes));

  if (agUseMulticast) {
    // Multicast path: a single write to the multicast pointer covers
    // every rank in the LSA team (including self), so no self-copy and
    // no incast — incast never happens for multicast.
    void* mcDstPtr;
    offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, args->recvWin, offset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)mcDstPtr;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
    batchOpsParams.intraBatchSync = false;
  } else {
    // Unicast path (original behaviour).
    // Copy own data to receive buffer if operation is out-of-place.
    if (myRecvBuff != mySendBuff) {
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
    // Copy data to other ranks.
    for (int r = 1; r < lsaSize; r++) {
      int targetRank = (myLsaRank + r) % lsaSize;
      offset = myRecvBuff - (uint8_t*)args->recvBuff;
      if (args->useDda) {
        peerRecvBuff = (uint8_t*)args->ddaPeerBases[targetRank] + offset;
      } else {
        size_t winOff = offset + ((uint8_t*)args->recvBuff - (uint8_t*)args->recvWin->userPtr);
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, winOff, targetRank, &peerRecvBuff), ret, fail);
      }
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
    batchOpsParams.intraBatchSync = (batchOpsParams.numOps > comm->ceColl.intraBatchSyncFreq &&
                                     chunkBytes * batchOpsParams.numOps >= comm->ceColl.intraBatchSyncMsgThreshold);
  }

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// AlltoAll across the LSA team (intra-node only).
ncclResult_t ncclCeAlltoAll(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  void* peerRecvBuff;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, lsaSize), ret, fail);

  // Ensure all ranks are ready before starting transfers. The DDA-scratch path instead syncs after its copy-back
  // (ncclLaunchCeColl), so a peer's scratch is already free when this call pushes into it.
  if (!args->useDda) {
    NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
  }

  // Copy data to other ranks: send data chunk for each destination rank
  for (int r = 0; r < lsaSize; r++) {
    int dstRank = (myLsaRank + r) % lsaSize;
    uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
    uint8_t* dstPtr = myRecvBuff + myLsaRank * chunkBytes;

    if (dstRank == myLsaRank) {
      // Local copy for own data
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    } else {
      // Remote copy to other ranks: send to rank dstRank's receive buffer at position comm->rank
      offset = dstPtr - (uint8_t*)args->recvBuff;
      if (args->useDda) {
        peerRecvBuff = (uint8_t*)args->ddaPeerBases[dstRank] + offset;
      } else {
        size_t winOff = offset + ((uint8_t*)args->recvBuff - (uint8_t*)args->recvWin->userPtr);
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, winOff, dstRank, &peerRecvBuff), ret, fail);
      }
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }

  // Check if we need to perform intra-batch synchronization
  batchOpsParams.intraBatchSync = (batchOpsParams.numOps > comm->ceColl.intraBatchSyncFreq &&
                                   chunkBytes * batchOpsParams.numOps >= comm->ceColl.intraBatchSyncMsgThreshold);

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclAlltoAllvValidatePeerSendSize(size_t sendBytes, size_t peerRecvBytes, int srcRank, int dstRank) {
  if (sendBytes != peerRecvBytes) {
    WARN("CE AlltoAllv: size mismatch rank %d -> %d: sendBytes=%zu peerRecvBytes=%zu", srcRank, dstRank, sendBytes,
         peerRecvBytes);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

ncclResult_t ncclCeAlltoAllv(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  if (args->sizes == nullptr) {
    WARN("CE AlltoAllv: missing size metadata");
    return ncclInvalidUsage;
  }

  size_t* sendSizes = ncclAlltoAllvSendSizes(args->sizes, comm->rank, comm->nRanks);
  size_t* sendDispls = ncclAlltoAllvSendDispls(args->sizes, comm->rank, comm->nRanks);
  size_t* recvDispls = ncclAlltoAllvRecvDispls(args->sizes, comm->rank, comm->nRanks);
  size_t peerDispls = 0;

  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  void* peerRecvBuff;
  size_t offset, winOff;
  const int freq = (int)comm->ceColl.intraBatchSyncFreq;
  bool roundSync = false;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  NCCLCHECKGOTO(ncclAlltoAllvValidateSizeMatrix(args->sizes, comm->nRanks), ret, fail);

  // ncclMemOpSync is collective: decide intra-batch sync from the full size matrix, not this rank's nonzero peers.
  for (int src = 0; freq > 0 && src < comm->nRanks && !roundSync; src++) {
    size_t* srcSizes = ncclAlltoAllvSendSizes(args->sizes, src, comm->nRanks);
    int ops = 0;
    size_t bytes = 0;
    for (int dst = 0; dst < comm->nRanks; dst++) {
      if (srcSizes[dst] != 0) {
        ops++;
        bytes += srcSizes[dst];
      }
    }
    roundSync = ops > freq && bytes >= comm->ceColl.intraBatchSyncMsgThreshold;
  }

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // Copy data to other ranks: send variable-sized chunk for each destination rank
  for (int r = 0; r < comm->nRanks; r++) {
    // Sync per round of freq destination slots, so every rank issues the same number of barriers.
    if (roundSync && r > 0 && r % freq == 0) {
      NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);
      batchOpsParams.numOps = 0;
      NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
    }
    int dstRank = (comm->rank + r) % comm->nRanks;
    const size_t chunkBytes = sendSizes[dstRank];
    if (chunkBytes == 0) {
      continue;
    }

    uint8_t* srcPtr = mySendBuff + sendDispls[dstRank];
    uint8_t* dstPtr = myRecvBuff + recvDispls[comm->rank];

    if (dstRank == comm->rank) {
      // Local copy for own data
      if (srcPtr != dstPtr) {
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
        batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
        batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
        batchOpsParams.numOps++;
      }
    } else {
      // Remote copy to other ranks: send to rank dstRank's receive buffer at position comm->rank
      size_t* peerRecvDispls = ncclAlltoAllvRecvDispls(args->sizes, dstRank, comm->nRanks);
      peerDispls = peerRecvDispls[comm->rank];

      uint8_t* dstPtr = (uint8_t*)myRecvBuff + peerDispls;
      offset = dstPtr - (uint8_t*)args->recvBuff;
      winOff = offset + ((uint8_t*)args->recvBuff - (uint8_t*)args->recvWin->userPtr);

      NCCLCHECKGOTO(ncclCePeerLsaPtr(comm, args->recvWin, winOff, dstRank, &peerRecvBuff), ret, fail);

      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }

  // Launch the last round; intraBatchSync stays false so ncclCeLaunchBatchOps adds no rank-local barriers
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Graph replay needs an even barrier count so useCompletePtr returns to its pre-launch state.
  if (roundSync && ncclCudaGraphValid(comm->planner.capturingGraph) && ((comm->nRanks - 1) / freq) % 2 != 0) {
    NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
  }

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// Scatter across the LSA team (intra-node only).
ncclResult_t ncclCeScatter(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootLsaRank;
  void* peerDstPtr;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, lsaSize), ret, fail);
  NCCLCHECKGOTO(ncclDevrWorldToLsaRank(comm, args->rootRank, &rootLsaRank), ret, fail);

  // Ensure all ranks are ready before starting transfers. The DDA-scratch path instead syncs after its copy-back
  // (ncclLaunchCeColl), so a peer's scratch is already free when this call pushes into it.
  if (!args->useDda) {
    NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
  }

  if (myLsaRank == rootLsaRank) {
    // Check if this is an in-place scatter operation
    bool isInPlace = (myRecvBuff == mySendBuff + myLsaRank * chunkBytes);

    // Copy root's own data first if not in-place
    if (!isInPlace) {
      uint8_t* srcPtr = mySendBuff + myLsaRank * chunkBytes;
      uint8_t* dstPtr = myRecvBuff;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }

    // Root rank distributes data to other ranks
    for (int r = 1; r < lsaSize; r++) {
      int dstRank = (myLsaRank + r) % lsaSize;
      uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
      uint8_t* dstPtr = isInPlace ? myRecvBuff + dstRank * chunkBytes : myRecvBuff;

      offset = dstPtr - (uint8_t*)args->recvBuff;
      if (args->useDda) {
        peerDstPtr = (uint8_t*)args->ddaPeerBases[dstRank] + offset;
      } else {
        size_t winOff = offset + ((uint8_t*)args->recvBuff - (uint8_t*)args->recvWin->userPtr);
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, winOff, dstRank, &peerDstPtr), ret, fail);
      }
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerDstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }
  // Non-root ranks don't need to perform any copy operations

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// Gather across the LSA team (intra-node only).
ncclResult_t ncclCeGather(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootLsaRank;
  void* peerRecvBuff;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, 1), ret, fail);
  NCCLCHECKGOTO(ncclDevrWorldToLsaRank(comm, args->rootRank, &rootLsaRank), ret, fail);

  // Ensure all ranks are ready before starting transfers. The DDA-scratch path instead syncs after its copy-back
  // (ncclLaunchCeColl), so a peer's scratch is already free when this call pushes into it.
  if (!args->useDda) {
    NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
  }

  if (myLsaRank == rootLsaRank) {
    // Root rank copies its own data to the correct position in receive buffer
    uint8_t* dstPtr = myRecvBuff + myLsaRank * chunkBytes;
    if (mySendBuff != dstPtr) {
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  } else {
    // Non-root ranks send their data to root's receive buffer
    uint8_t* rootRecvPtr = (uint8_t*)args->recvBuff + myLsaRank * chunkBytes;
    offset = rootRecvPtr - (uint8_t*)args->recvBuff;
    if (args->useDda) {
      peerRecvBuff = (uint8_t*)args->ddaPeerBases[rootLsaRank] + offset;
    } else {
      size_t winOff = offset + ((uint8_t*)args->recvBuff - (uint8_t*)args->recvWin->userPtr);
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, winOff, rootLsaRank, &peerRecvBuff), ret, fail);
    }
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

bool ncclHierCeAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                         ncclSymRegType_t winRegType, struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin) {
  if (!ncclCeImplemented(coll, red, ty)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: not implemented");
    return false;
  }
  if (ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: host-backed cuMem segments are not supported");
    return false;
  }
  if (coll != ncclFuncAllGather && coll != ncclFuncAlltoAll && coll != ncclFuncAlltoAllv) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: only AllGather, AlltoAll, and AlltoAllv are supported");
    return false;
  }
  if (!comm->symmetricSupport) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: symmetric support is not enabled");
    return false;
  }

  // Must be multi-node (single-node uses the regular CE path)
  if (comm->nNodes <= 1) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: not multi-node");
    return false;
  }
  // If LSA already spans the whole comm, use CE path instead
  if (ncclDevrIsOneLsaTeam(comm)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: LSA spans the comm; use CE path instead");
    return false;
  }
  // Intra-node CE scatter writes via LSA pointers. Compare against the largest
  // node rather than this rank's own node: lsaSize is a comm-wide gcd, so with
  // unequal ranks per node comm->localRanks would clear this on the small nodes
  // and not on the large ones, and the answer gates a group join in taskAppend.
  if (ncclTeamLsa(comm).nRanks < comm->maxLocalRanks) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: LSA team does not cover all local ranks");
    return false;
  }
  // Need RMA proxy for inter-node puts, and the internal RMA contexts that back
  // the rail step (provisioned under exactly this path's guard conditions). This
  // is independent of the user's config.numRmaCtx -- the rail uses the internal
  // context range, so numRmaCtx == 0 is fine.
  if (!comm->hostRmaSupport || !ncclRmaWantInternalCtx(comm)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: RMA proxy not available");
    return false;
  }
  // Hierarchical CE AlltoAll and AlltoAllv put to every remote rank, so they need world connectivity.
  // On a rail-only comm ncclRmaProxyPutBuildOp would reject the off-rail peers at launch.
  if ((coll == ncclFuncAlltoAll || coll == ncclFuncAlltoAllv) && comm->rmaBaseStride != 1) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE %s: requires world connectivity (RMA base stride %d)",
          ncclFuncToString(coll), comm->rmaBaseStride);
    return false;
  }
  // Need registered windows for both send and recv buffers
  if (winRegType != ncclSymSendRegRecvReg) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: window registration type %d not supported", winRegType);
    return false;
  }
  // RCCL: the inter-node puts need RMA handles; every rank skips a window's RMA registration together.
  if (ncclDevrGetRmaWin(sendWin, 0) == nullptr || ncclDevrGetRmaWin(recvWin, 0) == nullptr) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: a window has no RMA registration");
    return false;
  }
  return true;
}

bool ncclHierCeDispatch(struct ncclComm* comm) {
  return comm->nNodes > 1 && !ncclDevrIsOneLsaTeam(comm);
}

// Per-(peer, chunk) chunking plan in flat form. Peer p's chunks
// span [chunkStart[p], chunkStart[p+1]); total chunks = chunkStart[nPeers].
struct ncclHierChunkPlan {
  int nPeers;
  int* chunkStart; // [nPeers + 1]  -- prefix sums
  size_t* chunkBytes; // [chunkStart[nPeers]]  -- per-chunk byte size
  size_t* chunkOff; // [chunkStart[nPeers]]  -- per-chunk offset within
  //                          peer's perRankBytes slice
};

// Build a uniform chunking plan
// Every peer gets the same chunk list, last chunk per peer absorbs the remainder.
static ncclResult_t ncclHierCollBuildChunk(size_t perRankBytes, int nPeers, size_t maxChunk,
                                           struct ncclHierChunkPlan* outPlan) {
  ncclResult_t ret = ncclSuccess;
  const size_t align = HIER_COLL_CHUNK_ALIGN;

  outPlan->nPeers = nPeers;
  outPlan->chunkStart = nullptr;
  outPlan->chunkBytes = nullptr;
  outPlan->chunkOff = nullptr;

  int numChunks;
  size_t uniformSize, lastChunk;
  if (perRankBytes == 0 || maxChunk == 0 || perRankBytes <= maxChunk) {
    numChunks = 1;
    uniformSize = perRankBytes;
    lastChunk = perRankBytes;
  } else {
    numChunks = (int)((perRankBytes + maxChunk - 1) / maxChunk);
    uniformSize = (perRankBytes / numChunks / align) * align;
    if (uniformSize < align) uniformSize = align;
    lastChunk = perRankBytes - uniformSize * (numChunks - 1);
  }

  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkStart, nPeers + 1), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkBytes, nPeers * numChunks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkOff, nPeers * numChunks), ret, fail);

  for (int p = 0; p <= nPeers; p++) {
    outPlan->chunkStart[p] = p * numChunks;
  }
  for (int p = 0; p < nPeers; p++) {
    size_t off = 0;
    for (int c = 0; c < numChunks; c++) {
      int idx = p * numChunks + c;
      size_t sz = (c == numChunks - 1) ? lastChunk : uniformSize;
      outPlan->chunkBytes[idx] = sz;
      outPlan->chunkOff[idx] = off;
      off += sz;
    }
  }
exit:
  return ret;
fail:
  free(outPlan->chunkStart);
  outPlan->chunkStart = nullptr;
  free(outPlan->chunkBytes);
  outPlan->chunkBytes = nullptr;
  free(outPlan->chunkOff);
  outPlan->chunkOff = nullptr;
  goto exit;
}

static void ncclHierCollFreeChunkPlan(struct ncclHierChunkPlan* plan) {
  if (plan == nullptr) return;
  free(plan->chunkStart);
  free(plan->chunkBytes);
  free(plan->chunkOff);
  plan->chunkStart = nullptr;
  plan->chunkBytes = nullptr;
  plan->chunkOff = nullptr;
  plan->nPeers = 0;
}

// Chunk count / sizes for one peer transfer. For bytes > 0 the split matches
// ncclHierCollBuildChunk, so AlltoAll and AlltoAllv agree on signal counts.
// bytes == 0 returns 0 chunks so AlltoAllv can skip the peer; BuildChunk returns
// one zero-byte chunk because uniform AlltoAll always has a slot per peer.
static void ncclHierCollPeerChunks(size_t bytes, size_t maxChunk, int* outNum, size_t* outUniform,
                                   size_t* outLast) {
  const size_t align = HIER_COLL_CHUNK_ALIGN;
  if (bytes == 0 || maxChunk == 0 || bytes <= maxChunk) {
    *outNum = bytes ? 1 : 0;
    *outUniform = bytes;
    *outLast = bytes;
    return;
  }
  int numChunks = (int)((bytes + maxChunk - 1) / maxChunk);
  size_t uniformSize = (bytes / numChunks / align) * align;
  if (uniformSize < align) uniformSize = align;
  *outNum = numChunks;
  *outUniform = uniformSize;
  *outLast = bytes - uniformSize * (numChunks - 1);
}

// Context for chunk c of the transfer between myRank and peer. Symmetric in the
// rank pair, so the put and the wait select the same context. Keying on the
// chunk index alone puts every one-chunk peer on context 0.
static int ncclHierCollPeerChunkCtx(int myRank, int peer, int chunk, int numCtx) {
  return (myRank + peer + chunk) % numCtx;
}

// AllToAll's chunk -> context. Keyed on the rank pair rather than the chunk-plan
// slot, which is what makes it symmetric where ncclHierCollChunkCtx's global
// form is not: A computes (rankA + rankB + j), B computes (rankB + rankA + j),
// and addition commutes. j is the offset within the peer's own chunk range,
// derived identically at both ends from perPeerBytes. Assigns whole peers to
// contexts round-robin at full chunk width, because AllToAll's peers cover every
// local rank and so hit every residue.
static inline int ncclHierCollA2aChunkCtx(int myRank, int peer, int c, int peerBase, int numCtx) {
  if (numCtx <= 1) return 0;
  return (int)(((unsigned)(myRank + peer) + (unsigned)(c - peerBase)) % (unsigned)numCtx);
}

// AllGather's chunk -> context: the global chunk index, so whole peers land on
// contexts at full chunk width. Both ends must pick the same context for a given
// chunk, or a signal is raised on one context and awaited on another.
//
// The global index is symmetric only because AllGather pairs the same local rank
// at both ends, so sender n = (node + s) % nNodes and receiver
// n = (node - s + nNodes) % nNodes both label the pair p = s-1. AllToAll's slot
// index is not symmetric this way; it uses ncclHierCollA2aChunkCtx instead.
//
// The reverse substitution does not work: pair keying agrees here too, but it
// does not spread. AllGather's peers are all the same local rank, so their ranks
// are congruent mod localRanks, and (myRank + peer) collapses whenever that
// shares a factor with numCtx -- to a single context at localRanks == numCtx.
static inline int ncclHierCollChunkCtx(int c, int numCtx) {
  if (numCtx <= 1) return 0;
  return c % numCtx;
}

// Effective number of internal contexts for a hierarchical collective's rail.
// nPeers is how many DISTINCT peers this collective's rail talks to: one per
// remote node for AllGather, every remote rank for AllToAll. It is not the same
// number for both, and using the node count for AllToAll would quietly collapse
// it to a single context at small node counts.
static int ncclHierCollNumCtx(struct ncclRmaProxyState* rmaProxyState, size_t perPeerBytes, int nPeers) {
  int numCtx = rmaProxyState->numIntCtx;
  int64_t numCtxOverride = ncclParamHierCeCollNumCtx();
  if (numCtxOverride > 0) {
    if (numCtxOverride > numCtx) {
      WARN("NCCL_HIER_CE_COLL_NUM_CTX=%lld exceeds provisioned contexts; using %d. "
           "Increase NCCL_NUM_RMA_INT_CTX before init.",
           (long long)numCtxOverride, numCtx);
    }
    return numCtxOverride < numCtx ? (int)numCtxOverride : numCtx;
  }
  // Contexts beyond the rail peer count would stay idle, so cap at the peers
  // available. nPeers is identical on all ranks, so sender and receiver derive
  // the same chunk->context mapping.
  if (nPeers < numCtx) numCtx = nPeers > 1 ? nPeers : 1;
  // Size gate, opt-in only; see NCCL_RMA_MULTI_CTX_THRESHOLD.
  int64_t threshold = ncclParamRmaMultiCtxThreshold();
  if (threshold >= 0 && perPeerBytes < (size_t)threshold) numCtx = 1;
  return numCtx;
}

// Effective context count for the rail-ring path, and for that path only.
//
// The ring is not peer-major: its chunk plan has one peer per direction, so a
// second context can only be reached by narrowing the transfer, not by handing
// a whole peer to another context. It therefore keeps the two guards the direct
// and AllToAll paths no longer need -- single context under graph capture,
// where the narrowing is not paid back, and below the size threshold.
static int ncclHierCollRingNumCtx(struct ncclRmaProxyState* rmaProxyState, size_t perRankBytes, bool persistent) {
  // One peer per direction, so pass the provisioned count to leave the peer cap
  // a no-op; the override and the opt-in threshold still apply.
  int64_t numCtxOverride = ncclParamHierCeCollNumCtx();
  int numCtx = ncclHierCollNumCtx(rmaProxyState, perRankBytes, rmaProxyState->numIntCtx);
  if (numCtxOverride > 0) return numCtx;
  if (persistent) return 1;
  int64_t threshold = ncclParamRmaMultiCtxThreshold();
  if (threshold < 0) threshold = HIER_COLL_AG_RING_MULTI_CTX_THRESHOLD_DEFAULT;
  if (perRankBytes < (size_t)threshold) return 1;
  return numCtx;
}

// Max chunk width for the inter-node put-signal-group. With numCtx > 1, size
// the chunks so each peer's transfer spreads evenly across all contexts: the
// chunk count is a whole multiple of numCtx (one chunk per context, or more
// when a per-context share would exceed HIER_COLL_MAX_CHUNK_SIZE — capping the
// width alone would leave the round-robin stacking every peer's extra chunks
// on the first contexts). Fewer chunks only when the HIER_COLL_CHUNK_ALIGN
// floor binds. With numCtx == 1 this is the plain chunk width. Deterministic
// in (perPeerBytes, numCtx), so sender and receiver derive the same chunking.
static size_t ncclHierCollChunkWidth(size_t perPeerBytes, int numCtx) {
  size_t maxChunk = HIER_COLL_MAX_CHUNK_SIZE;
  // perPeerBytes == 0 makes chunksPerCtx 0, so the DIVUP below divides by
  // numCtx * 0. An all-zero AlltoAllv is legal and emits no chunks.
  if (perPeerBytes == 0) return maxChunk;
  // Peer-major callers pass numCtx == 1, skipping the narrowing so only the
  // HIER_COLL_MAX_CHUNK_SIZE cap applies. The cap may still yield several chunks
  // per peer, which the global mapping spreads across contexts.
  if (numCtx > 1) {
    size_t perCtx = DIVUP(perPeerBytes, (size_t)numCtx);
    size_t chunksPerCtx = DIVUP(perCtx, HIER_COLL_MAX_CHUNK_SIZE); // 1 unless the cap binds
    size_t target = alignUp(DIVUP(perPeerBytes, numCtx * chunksPerCtx), HIER_COLL_CHUNK_ALIGN);
    if (target < maxChunk) maxChunk = target;
  }
  return maxChunk;
}

// Chunk width for the rail-ring path. The half-aware branch balances the two
// directions once the ring runs on four or more contexts; below that it returns
// the plain cap.
static size_t ncclHierCollRingChunkWidth(size_t perRankBytes, size_t cwBytes, size_t ccwBytes, int numCtx) {
  size_t maxChunk = ncclHierCollChunkWidth(perRankBytes, numCtx);
  if (numCtx < 4 || perRankBytes < HIER_COLL_AG_RING_HALF_AWARE_THRESHOLD) {
    return maxChunk;
  }

  size_t halfBytes = std::max(cwBytes, ccwBytes);
  if (halfBytes == 0) return maxChunk;

  size_t halfAware = alignUp(DIVUP(halfBytes, (size_t)numCtx), HIER_COLL_CHUNK_ALIGN);
  halfAware = std::min(halfAware, HIER_COLL_MAX_CHUNK_SIZE);
  halfAware = std::max(halfAware, HIER_COLL_AG_RING_MIN_HALF_AWARE_CHUNK);
  return std::min(maxChunk, halfAware);
}

// Cross-node rail-sync entry barrier for the hierarchical CE collectives.
static ncclResult_t ncclRailSync(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                                 struct ncclKernelPlan* plan, int ctx, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int localRank = comm->localRank;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  bool persistent = plan->persistent;

  // No remote nodes -> nothing to barrier across; fast-path no-op.
  if (nRemoteNodes <= 0) return ncclSuccess;

  int* railPeers = nullptr;
  int* railSigOnes = nullptr;
  int* railSignalIdxs = nullptr;
  // One signal-only put op per rail peer, packed into a single group desc.
  struct ncclRmaPutSignalOp* groupOps = nullptr;
  struct ncclRmaProxyDesc* groupDesc = nullptr;
  struct ncclRmaProxyDesc* waitDesc = nullptr;
  CUstreamBatchMemOpParams* putBatch = nullptr;
  CUstreamBatchMemOpParams* waitBatch = nullptr;

  NCCLCHECKGOTO(ncclCalloc(&railPeers, nRemoteNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&railSigOnes, nRemoteNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&railSignalIdxs, nRemoteNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, nRemoteNodes), ret, fail);

  // Build one signal-only put op per rail peer
  {
    int idx = 0;
    for (int n = 0; n < nNodes; n++) {
      if (n == comm->node) continue;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];
      railPeers[idx] = railPeer;
      railSigOnes[idx] = 1;

      NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, rmaProxyCtx, ctx, persistent,
                                           /*srcWin=*/nullptr, /*srcOff=*/0,
                                           /*peerWin=*/nullptr, /*peerOff=*/0,
                                           /*size=*/0, railPeer, /*signalIdx=*/0, NCCL_SIGNAL, &groupOps[idx]),
                    ret, fail);
      idx++;
    }
  }

  // Build the group put desc
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, 1), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, rmaProxyCtx, plan, nRemoteNodes, &groupOps, ctx, groupDesc), ret,
                fail);

  // Build one wait descriptor that covers all nRemoteNodes inbound signals.
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, 1), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, rmaProxyCtx, plan, nRemoteNodes, &railPeers, &railSigOnes,
                                          &railSignalIdxs, waitDesc),
                ret, fail);

  // ------------------------------------------------------------------
  // Stage 1: issue the group put (start + done) as one batch.
  // ------------------------------------------------------------------
  {
    int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
    int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
    int putBatchOps = startOps + doneOps;

    NCCLCHECKGOTO(ncclCalloc(&putBatch, putBatchOps), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc, &putBatch[0]), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc, &putBatch[startOps]), ret, fail);

    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(rmaProxyCtx, &groupDesc), ret, fail);
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, putBatchOps, putBatch), ret, fail);
  }

  // ------------------------------------------------------------------
  // Stage 2: issue the inbound-signal wait as a separate batch.
  // ------------------------------------------------------------------
  {
    int waitOps = ncclRmaProxyWaitNumStreamOps(waitDesc);
    NCCLCHECKGOTO(ncclCalloc(&waitBatch, waitOps), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyWaitParams(rmaProxyCtx, waitDesc, waitBatch), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(rmaProxyCtx, &waitDesc), ret, fail);
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitOps, waitBatch), ret, fail);
  }

exit:
  free(putBatch);
  free(waitBatch);
  if (groupDesc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc);
  if (waitDesc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc);
  free(groupOps);
  free(railPeers);
  free(railSigOnes);
  free(railSignalIdxs);
  return ret;
fail:
  goto exit;
}

// Variant specialized for the 1-peer / 2-peer wait cases used by the retained
// hierarchical ring allgather implementation. It merges the clockwise and
// counterclockwise entries when they resolve to the same peer.
static ncclResult_t ncclProxyBuildWaitPeersRing(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                                                struct ncclKernelPlan* plan, int npeers, const int* peersIn,
                                                const int* nsignalsIn, struct ncclRmaProxyDesc** waitDescOut) {
  ncclResult_t ret = ncclSuccess;

  int realPeers = 0;
  int mergedPeers[2] = {0, 0};
  int mergedSignals[2] = {0, 0};
  int* waitPeers = nullptr;
  int* waitSigCounts = nullptr;
  int* waitSignalIdxs = nullptr;
  struct ncclRmaProxyDesc* waitDesc = nullptr;

  *waitDescOut = nullptr;
  if (npeers <= 0) return ncclSuccess;
  if (npeers > 2) return ncclInternalError;

  if (npeers == 1) {
    if (nsignalsIn[0] > 0) {
      mergedPeers[0] = peersIn[0];
      mergedSignals[0] = nsignalsIn[0];
      realPeers = 1;
    }
  } else if (npeers == 2) {
    int sig0 = nsignalsIn[0];
    int sig1 = nsignalsIn[1];
    if (sig0 > 0) {
      mergedPeers[0] = peersIn[0];
      mergedSignals[0] = sig0;
      realPeers = 1;
    }
    if (sig1 > 0) {
      if (realPeers > 0 && mergedPeers[0] == peersIn[1]) {
        mergedSignals[0] += sig1;
      } else {
        mergedPeers[realPeers] = peersIn[1];
        mergedSignals[realPeers] = sig1;
        realPeers++;
      }
    }
  }
  if (realPeers == 0) goto exit;

  NCCLCHECKGOTO(ncclCalloc(&waitPeers, realPeers), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, realPeers), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, realPeers), ret, fail);
  for (int i = 0; i < realPeers; i++) {
    waitPeers[i] = mergedPeers[i];
    waitSigCounts[i] = mergedSignals[i];
  }

  NCCLCHECKGOTO(ncclCalloc(&waitDesc, 1), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, rmaProxyCtx, plan, realPeers, &waitPeers, &waitSigCounts,
                                          &waitSignalIdxs, waitDesc),
                ret, fail);
  *waitDescOut = waitDesc;
  waitDesc = nullptr;

exit:
  if (waitDesc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  return ret;
fail:
  goto exit;
}

// Hierarchical AllGather: railed all-to-all inter-node + intra-node CE scatter.
// Each per-rank slice is split into chunks. A single PutGroup descriptor
// bundles all nRemoteNodes * nChunks puts.
//
// DAG on the user stream:
//   RailSync                    // cross-node entry barrier (net + wait)
//   PutGroupSubmit              // one memop fires all network puts in parallel
//   IntraNodeBarrier            // gates LSA peers' recvbuf writes; runs while proxy is in flight
//   SelfBcast                   // CE scatter of own slice to LSA peers
//   for (peer, chunk) in shift order:
//     wait for chunk's signal; CE-scatter it to local peers via LSA
//   PutGroupDone                // one memop blocks until all network puts complete
//   IntraNodeBarrier            // gates user code reading recvbuf

static ncclResult_t ncclHierCeAllGatherDirect(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Distribute the cross-node rail puts/waits across the NCCL-internal RMA proxy
  // contexts [numRmaCtx, numRmaCtx + numIntCtx); the user-addressable contexts
  // [0, numRmaCtx) are never touched by the collective. baseCtx is the first
  // internal context, and the global chunk index c maps to baseCtx + c%numCtx,
  // so whole peers land on contexts at full chunk width (ncclHierCollChunkCtx).
  // Both ranks build the same chunk plan, so sender and receiver agree on each
  // chunk's context (a signal raised on context c is awaited on context c).
  // RailSync (the entry barrier) stays on the first internal context. A
  // collective with fewer rail peers than contexts uses one (ncclHierCollNumCtx).
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int localRank = comm->localRank;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  bool persistent = plan->persistent;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perRankBytes = args->nElts * args->eltSize;
  int numCtx = ncclHierCollNumCtx(rmaProxyState, perRankBytes, nRemoteNodes);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];

  // Per-(peer, chunk) plan.
  struct ncclHierChunkPlan chunkPlan = {};
  // Inter-node put-signal-group: one descriptor per RMA proxy context. The per-ctx
  // arrays are calloc'd (null-initialized) so the exit path frees them uniformly.
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr; // [numCtx] ops assigned per ctx
  int* ctxFill = nullptr; // [numCtx] running fill index
  struct ncclRmaProxyDesc** groupDesc = nullptr; // [numCtx]
  struct ncclRmaPutSignalOp** groupOps = nullptr; // [numCtx]
  // Start/done memop params for all active contexts, one contiguous slice per
  // context, so each phase fires a single stream batch instead of one per ctx.
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams = nullptr; // [nActiveCtx * startOps]
  CUstreamBatchMemOpParams* groupDoneParams = nullptr; // [nActiveCtx * doneOps]
  // Start/done wait memops
  int nWaitTotal = 0;
  struct ncclRmaProxyDesc** waitDesc = nullptr; // [nWaitTotal]
  struct ncclRmaProxyCtx** waitCtx = nullptr; // [nWaitTotal]
  int* waitPeers = nullptr;
  int* waitSigCounts = nullptr;
  int* waitSignalIdxs = nullptr;
  int waitStartOps = 0;
  int waitDoneOps = 0;
  CUstreamBatchMemOpParams* waitStartParams = nullptr; // [nWaitTotal * waitStartOps]
  CUstreamBatchMemOpParams* waitDoneParams = nullptr; // [nWaitTotal * waitDoneOps]
  // Batch-ops scratch for intra-node broadcast.
  struct ncclCeBatchOpsParams ceBcastOps = {};
  // Batch-ops scratch for per-chunk intra-node CE scatter.
  struct ncclCeBatchOpsParams ceScatterOps = {};

  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // ====================================================================
  // Phase 2: Start all inter-node puts (one group descriptor per context, chunked)
  // ====================================================================
  {
    // Whole peers to contexts at full chunk width, at every size: pass 1 so the
    // per-context narrowing in ncclHierCollChunkWidth is skipped. That narrowing
    // is reached only by the rail-ring path now.
    size_t maxChunk = ncclHierCollChunkWidth(perRankBytes, 1);
    NCCLCHECKGOTO(ncclHierCollBuildChunk(perRankBytes, nRemoteNodes, maxChunk, &chunkPlan), ret, fail);

    // Window-relative offsets
    size_t srcWinOffset = (const uint8_t*)sendbuff - (const uint8_t*)sendWin->userPtr;
    size_t peerWinOffset = ((const uint8_t*)recvbuff + myRank * perRankBytes) - (const uint8_t*)recvWin->userPtr;

    // Pass 1: count ops per context. Each chunk goes to ctx (c % numCtx) by its
    // global chunk index, so every rank agrees on a chunk's context.
    for (int s = 1; s < nNodes; s++) {
      int p = s - 1;
      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        ctxOps[ncclHierCollChunkCtx(c, numCtx)]++;
      }
    }

    // Allocate ops array + descriptor for each active context, then one memop
    // param slice per active context.
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      NCCLCHECKGOTO(ncclCalloc(&groupOps[k], ctxOps[k]), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDesc[k], 1), ret, fail);
      nActiveCtx++;
    }
    NCCLCHECKGOTO(ncclCalloc(&groupStartParams, (size_t)nActiveCtx * startOps), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&groupDoneParams, (size_t)nActiveCtx * doneOps), ret, fail);

    // Pass 2: build each chunk's put op into its context's ops array.
    for (int s = 1; s < nNodes; s++) {
      int p = s - 1; // peer index in plan
      int n = (comm->node + s) % nNodes;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];

      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        int k = ncclHierCollChunkCtx(c, numCtx);
        size_t subBytes = chunkPlan.chunkBytes[c];
        size_t off = chunkPlan.chunkOff[c];

        NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k],
                                             baseCtx + k, persistent, sendWin, srcWinOffset + off, recvWin,
                                             peerWinOffset + off, subBytes, railPeer, /*signalIdx=*/0, NCCL_SIGNAL,
                                             &groupOps[k][ctxFill[k]++]),
                      ret, fail);
      }
    }

    // Build and enqueue each active context's group descriptor, then fire all
    // the start memops as one stream batch.
    int a = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, pc, plan, ctxOps[k], &groupOps[k], baseCtx + k, groupDesc[k]),
                    ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc[k], groupStartParams + a * startOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc[k], groupDoneParams + a * doneOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &groupDesc[k]), ret, fail);
      a++;
    }
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * startOps, groupStartParams), ret, fail);
  }

  // ====================================================================
  // Phase 3: Initial intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // Multicast/unicast switch for the intra-node scatters in Phase 4 + Phase 5.
  // Same heuristic as ncclCeAllGather: short transfers fit nicely in a single
  // multicast write to the LSA team, longer ones stay on the original N-1
  // unicast loop (which is better at hiding tail latency).
  // declare-then-assign: NCCLCHECKGOTO's goto can't cross a scalar initialization.
  bool agUseMulticast;
  agUseMulticast = ncclCeAllGatherUseMulticast(comm, perRankBytes, ncclCudaGraphValid(comm->planner.capturingGraph),
                                               ncclAllGatherIsInPlace(sendbuff, recvbuff, myRank, perRankBytes));

  // ====================================================================
  // Phase 4: Self-broadcast (intra-node CE Broadcast of own chunk)
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceBcastOps, lsaSize), ret, fail);
  {
    uint8_t* myRecvSlot = (uint8_t*)recvbuff + myRank * perRankBytes;
    size_t offset = myRecvSlot - (uint8_t*)recvWin->userPtr;

    if (agUseMulticast) {
      // Single multicast write covers self + all LSA peers; no self-copy needed.
      void* mcDstPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, offset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
      ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
      ceBcastOps.dsts[ceBcastOps.numOps] = (void*)mcDstPtr;
      ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
      ceBcastOps.numOps++;
    } else {
      // Out-of-place: copy own data to own recvbuf slot
      if (myRecvSlot != (const uint8_t*)sendbuff) {
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = (void*)myRecvSlot;
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }

      // Broadcast to all other LSA peers
      for (int r = 1; r < lsaSize; r++) {
        int targetLsaRank = (myLsaRank + r) % lsaSize;
        void* peerBuf;
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, offset, targetLsaRank, &peerBuf), ret, fail);
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = peerBuf;
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }
    }

    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceBcastOps, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 5: Wait for each (peer, chunk) + intra-node CE scatter (pipelined)
  // ====================================================================
  {
    // Pass A: build and enqueue every (peer, chunk) wait descriptor
    // Split start and done phases into separate arrays to allow for overlap.
    nWaitTotal = chunkPlan.chunkStart[nRemoteNodes];
    NCCLCHECKGOTO(ncclCalloc(&waitDesc, nWaitTotal), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&waitCtx, nWaitTotal), ret, fail);

    for (int s = 1; s < nNodes; s++) {
      int p = s - 1;
      int n = (comm->node - s + nNodes) % nNodes;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];
      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        int k = ncclHierCollChunkCtx(c, numCtx);
        waitCtx[c] = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        NCCLCHECKGOTO(ncclCalloc(&waitPeers, 1), ret, fail);
        NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, 1), ret, fail);
        NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, 1), ret, fail);
        waitPeers[0] = railPeer;
        waitSigCounts[0] = 1;
        NCCLCHECKGOTO(ncclCalloc(&waitDesc[c], 1), ret, fail);
        NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, waitCtx[c], plan, 1, &waitPeers, &waitSigCounts, &waitSignalIdxs,
                                                waitDesc[c]),
                      ret, fail);
      }
    }

    if (nWaitTotal > 0) {
      waitStartOps = ncclRmaProxyWaitStartNumOps(waitDesc[0]);
      waitDoneOps = ncclRmaProxyWaitDoneNumOps(waitDesc[0]);
      NCCLCHECKGOTO(ncclCalloc(&waitStartParams, (size_t)nWaitTotal * waitStartOps), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, (size_t)nWaitTotal * waitDoneOps), ret, fail);
    }
    // Done params consume each context's expected-signal counters in call order
    for (int c = 0; c < nWaitTotal; c++) {
      if (waitStartParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[c], waitStartParams + (size_t)c * waitStartOps), ret, fail);
      }
      if (waitDoneParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(waitCtx[c], waitDesc[c], waitDoneParams + (size_t)c * waitDoneOps),
                      ret, fail);
      }
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(waitCtx[c], &waitDesc[c]), ret, fail);
    }

    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nWaitTotal * waitStartOps, waitStartParams), ret, fail);

    // Pass B: block on each chunk in turn and scatter it as it lands. The
    // blocking ops still retire in order, so the per-chunk pipelining (scatter
    // chunk c while c+1 is still in flight) is unchanged.
    for (int s = 1; s < nNodes; s++) {
      int p = s - 1; // peer index in plan
      int n = (comm->node - s + nNodes) % nNodes;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];
      size_t peerSliceOffset = railPeer * perRankBytes;

      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        size_t subBytes = chunkPlan.chunkBytes[c];
        size_t off = chunkPlan.chunkOff[c];

        uint8_t* chunkSlot = (uint8_t*)recvbuff + peerSliceOffset + off;
        size_t winOffset = chunkSlot - (uint8_t*)recvWin->userPtr;

        // ----- Wait for this sub-chunk's signal from railPeer on the chunk's context -----
        if (waitDoneOps > 0) {
          NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOps, waitDoneParams + (size_t)c * waitDoneOps), ret,
                        fail);
        }

        // ----- CE scatter this sub-chunk to all other LSA peers -----
        NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceScatterOps, lsaSize), ret, fail);
        if (agUseMulticast) {
          // One multicast write covers all LSA peers (including self, which
          // already has the data — harmless self-store).
          void* mcDstPtr;
          NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, winOffset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
          ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
          ceScatterOps.dsts[ceScatterOps.numOps] = (void*)mcDstPtr;
          ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
          ceScatterOps.numOps++;
        } else {
          for (int r = 1; r < lsaSize; r++) {
            int targetLsaRank = (myLsaRank + r) % lsaSize;
            void* peerBuf;
            NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, winOffset, targetLsaRank, &peerBuf), ret, fail);
            ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
            ceScatterOps.dsts[ceScatterOps.numOps] = peerBuf;
            ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
            ceScatterOps.numOps++;
          }
        }

        NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceScatterOps, stream, args), ret, fail);
        ncclCeFreeBatchOpsParams(&ceScatterOps);
      }
    }
  }

  // ====================================================================
  // Phase 6: Wait for all outgoing data puts to complete (all contexts, one batch)
  // ====================================================================
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams), ret, fail);

  // ====================================================================
  // Phase 7: Final intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceBcastOps);
  ncclCeFreeBatchOpsParams(&ceScatterOps);
  for (int k = 0; groupOps && k < numCtx; k++) free(groupOps[k]);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  free(groupOps);
  free(groupStartParams);
  free(groupDoneParams);
  free(groupDesc);
  free(ctxOps);
  free(ctxFill);
  if (waitDesc != nullptr) {
    for (int c = 0; c < nWaitTotal; c++) {
      if (waitDesc[c] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[c]);
    }
  }
  free(waitDesc);
  free(waitCtx);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  free(waitStartParams);
  free(waitDoneParams);
  ncclHierCollFreeChunkPlan(&chunkPlan);
  return ret;
fail:
  goto exit;
}

struct ncclHierCeAllGatherRingRound {
  int originRankSendCw;
  int originRankSendCcw;
  int originRankRecvCw;
  int originRankRecvCcw;
  struct ncclDevrWindow* srcWinHostCw;
  struct ncclDevrWindow* srcWinHostCcw;
  size_t srcBaseOffsetCw;
  size_t dstBaseOffsetCw;
  size_t srcBaseOffsetCcw;
  size_t dstBaseOffsetCcw;
};

// State consumed by the round-issue helper. The main ring routine owns the
// arrays and chunk plans; grouping the round-specific fields here keeps
// descriptor construction independent from setup, receive, and cleanup.
struct ncclHierCeAllGatherRingIssueState {
  int numCtx;
  int baseCtx;
  int nActiveCtx;
  int sendRailPeerCw;
  int sendRailPeerCcw;
  int* ctxOps;
  int* ctxFill;
  int* activeCtxs;
  struct ncclHierChunkPlan* cwChunkPlan;
  struct ncclHierChunkPlan* ccwChunkPlan;
  struct ncclRmaProxyDesc** groupDesc;
  struct ncclRmaPutSignalOp** groupOps;
  CUstreamBatchMemOpParams** groupStartParams;
  CUstreamBatchMemOpParams** groupDoneParams;
  struct ncclHierCeAllGatherRingRound* rounds;
};

// Build and submit one bidirectional forwarding round. Two parameter slots are
// alternated by the caller so the next round can be submitted before the
// current round's local CE fanout and completion retirement.
static ncclResult_t ncclHierCeAllGatherRingIssueRound(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                                      cudaStream_t stream, struct ncclHierCeAllGatherRingIssueState* st,
                                                      int step, int slot) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  struct ncclDevrWindow* recvWin = plan->ceCollArgs->recvWin;
  struct ncclHierCeAllGatherRingRound* round = &st->rounds[step];
  int startOps = ncclRmaProxyPutGroupStartNumOps(plan->persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(plan->persistent);

  memset(st->ctxFill, 0, (size_t)st->numCtx * sizeof(int));
  for (int ai = 0; ai < st->nActiveCtx; ai++) {
    int k = st->activeCtxs[ai];
    NCCLCHECKGOTO(ncclCalloc(&st->groupOps[k], st->ctxOps[k]), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&st->groupDesc[k], 1), ret, fail);
  }

  if (st->cwChunkPlan->chunkStart != nullptr) {
    for (int c = st->cwChunkPlan->chunkStart[0]; c < st->cwChunkPlan->chunkStart[1]; c++) {
      int k = c % st->numCtx;
      size_t subBytes = st->cwChunkPlan->chunkBytes[c];
      size_t off = st->cwChunkPlan->chunkOff[c];
      NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[st->baseCtx + k],
                                           st->baseCtx + k, plan->persistent, round->srcWinHostCw,
                                           round->srcBaseOffsetCw + off, recvWin, round->dstBaseOffsetCw + off,
                                           subBytes, st->sendRailPeerCw,
                                           /*signalIdx=*/0, NCCL_SIGNAL, &st->groupOps[k][st->ctxFill[k]++]),
                    ret, fail);
    }
  }
  if (st->ccwChunkPlan->chunkStart != nullptr) {
    for (int c = st->ccwChunkPlan->chunkStart[0]; c < st->ccwChunkPlan->chunkStart[1]; c++) {
      int k = c % st->numCtx;
      size_t subBytes = st->ccwChunkPlan->chunkBytes[c];
      size_t off = st->ccwChunkPlan->chunkOff[c];
      NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[st->baseCtx + k],
                                           st->baseCtx + k, plan->persistent, round->srcWinHostCcw,
                                           round->srcBaseOffsetCcw + off, recvWin, round->dstBaseOffsetCcw + off,
                                           subBytes, st->sendRailPeerCcw,
                                           /*signalIdx=*/0, NCCL_SIGNAL, &st->groupOps[k][st->ctxFill[k]++]),
                    ret, fail);
    }
  }

  for (int ai = 0; ai < st->nActiveCtx; ai++) {
    int k = st->activeCtxs[ai];
    struct ncclRmaProxyCtx* proxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[st->baseCtx + k];
    NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, proxyCtx, plan, st->ctxOps[k], &st->groupOps[k], st->baseCtx + k,
                                                st->groupDesc[k]),
                  ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(st->groupDesc[k], st->groupStartParams[slot] + ai * startOps), ret,
                  fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(st->groupDesc[k], st->groupDoneParams[slot] + ai * doneOps), ret,
                  fail);
    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(proxyCtx, &st->groupDesc[k]), ret, fail);
  }
  if (st->nActiveCtx > 0)
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, st->nActiveCtx * startOps, st->groupStartParams[slot]), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

struct ncclHierCeAgRingPiece {
  uint8_t* slot;
  size_t bytes;
};

// Merge one round's arrived cw and ccw chunks into contiguous recvbuf pieces.
// halfBases[h] is where half h of the round's origin slot starts. When cw and
// ccw come from the same origin rank (always on 2 nodes) the halves are
// adjacent and form one piece; on 3+ nodes they come from different origins
// and form two. pieces needs room for every chunk of both halves.
static int ncclHierCeAgRingScatterPieces(struct ncclHierChunkPlan* const halfPlans[2], uint8_t* const halfBases[2],
                                         struct ncclHierCeAgRingPiece* pieces) {
  int nPieces = 0;
  for (int half = 0; half < 2; half++) {
    const struct ncclHierChunkPlan* cp = halfPlans[half];
    if (cp->chunkStart == nullptr) continue;
    for (int c = cp->chunkStart[0]; c < cp->chunkStart[1]; c++) {
      uint8_t* chunkSlot = halfBases[half] + cp->chunkOff[c];
      if (nPieces > 0 && pieces[nPieces - 1].slot + pieces[nPieces - 1].bytes == chunkSlot) {
        pieces[nPieces - 1].bytes += cp->chunkBytes[c];
      } else {
        pieces[nPieces].slot = chunkSlot;
        pieces[nPieces].bytes = cp->chunkBytes[c];
        nPieces++;
      }
    }
  }
  return nPieces;
}

// Fan one contiguous recvbuf piece out to the LSA team as its own CE batch:
// a single multicast write, or one unicast copy per LSA peer.
static ncclResult_t ncclHierCeAgRingScatterPiece(struct ncclComm* comm, struct ncclCeBatchOpsParams* ops,
                                                 cudaStream_t stream, struct ncclCeCollArgs* args,
                                                 struct ncclDevrWindow* recvWin, uint8_t* src, size_t bytes,
                                                 bool useMulticast, uint8_t* mcBase, uint8_t** peerBases, int lsaSize) {
  size_t winOffset = src - (uint8_t*)recvWin->userPtr;
  ops->numOps = 0;
  if (useMulticast) {
    ops->srcs[0] = src;
    ops->dsts[0] = (void*)(mcBase + winOffset);
    ops->sizes[0] = bytes;
    ops->numOps = 1;
  } else {
    for (int r = 1; r < lsaSize; r++) {
      ops->srcs[ops->numOps] = src;
      ops->dsts[ops->numOps] = (void*)(peerBases[r - 1] + winOffset);
      ops->sizes[ops->numOps] = bytes;
      ops->numOps++;
    }
  }
  return ncclCeLaunchBatchOps(comm, ops, stream, args);
}

// Append the fan-out of one arrived chunk to a round's single scatter batch
// (ncclHierCeAgRingSingleScatterBatch) without launching it.
static void ncclHierCeAgRingScatterAppend(struct ncclCeBatchOpsParams* ops, struct ncclDevrWindow* recvWin,
                                          uint8_t* src, size_t bytes, bool useMulticast, uint8_t* mcBase,
                                          uint8_t** peerBases, int lsaSize) {
  size_t winOffset = src - (uint8_t*)recvWin->userPtr;
  if (useMulticast) {
    ops->srcs[ops->numOps] = src;
    ops->dsts[ops->numOps] = (void*)(mcBase + winOffset);
    ops->sizes[ops->numOps] = bytes;
    ops->numOps++;
    return;
  }
  for (int r = 1; r < lsaSize; r++) {
    ops->srcs[ops->numOps] = src;
    ops->dsts[ops->numOps] = (void*)(peerBases[r - 1] + winOffset);
    ops->sizes[ops->numOps] = bytes;
    ops->numOps++;
  }
}

// Bidirectional ring variant of hierarchical CE allgather.
//
// DAG on the user stream:
//   RailSync                    // cross-node entry barrier (net + wait)
//   Round1PutGroupSubmit        // prime the pipeline with both clockwise and counterclockwise halves
//   IntraNodeBarrier            // gates LSA peers' recvbuf writes before local fanout starts
//   SelfBcast                   // CE scatter of own slice to LSA peers
//   for each ring round:
//     wait per active context   // one wait covers that context's cw + ccw arrivals for the current round
//     NextRoundPutGroupSubmit   // submit the next round after current arrivals are known, before local fanout
//     CE-scatter arrived halves // local fanout of the current round's newly received sub-chunks via LSA
//     PutGroupDone              // retire the current round's outbound puts
//   IntraNodeBarrier            // gates user code reading recvbuf
static ncclResult_t ncclHierCeAllGatherRing(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int localRank = comm->localRank;
  int myNode = comm->node;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  int nRounds = nRemoteNodes;
  int nextNode = (myNode + 1) % nNodes;
  int prevNode = (myNode - 1 + nNodes) % nNodes;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  bool persistent = plan->persistent;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perRankBytes = args->nElts * args->eltSize;
  size_t cwBytes = perRankBytes <= 1 ? perRankBytes : perRankBytes / 2;
  size_t ccwBytes = perRankBytes - cwBytes;
  bool agUseMulticast =
    ncclCeAllGatherUseMulticast(comm, perRankBytes, ncclCudaGraphValid(comm->planner.capturingGraph),
                                (const uint8_t*)sendbuff == (const uint8_t*)recvbuff + myRank * perRankBytes);
  int numCtx = ncclHierCollRingNumCtx(rmaProxyState, perRankBytes, persistent);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];
  struct ncclHierChunkPlan cwChunkPlan = {};
  struct ncclHierChunkPlan ccwChunkPlan = {};
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr;
  int* cwCtxOps = nullptr;
  int* ccwCtxOps = nullptr;
  int* ctxFill = nullptr;
  int* activeCtxs = nullptr;
  uint8_t** scatterPeerBases = nullptr;
  int* waitNPeersByActiveCtx = nullptr;
  int** waitPeersByActiveCtx = nullptr;
  int** waitSignalsByActiveCtx = nullptr;
  struct ncclRmaProxyDesc** waitDesc = nullptr;
  struct ncclRmaProxyDesc** groupDesc = nullptr;
  struct ncclRmaPutSignalOp** groupOps = nullptr;
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams[2] = {nullptr, nullptr};
  CUstreamBatchMemOpParams* groupDoneParams[2] = {nullptr, nullptr};
  CUstreamBatchMemOpParams* waitStartParams = nullptr;
  CUstreamBatchMemOpParams* waitDoneParams = nullptr;
  struct ncclCeBatchOpsParams ceBcastOps = {};
  struct ncclCeBatchOpsParams ceScatterOps = {};
  uint8_t* scatterMcBase = nullptr;
  struct ncclHierCeAgRingPiece* scatterPieces = nullptr;
  struct ncclHierCeAllGatherRingRound* roundMeta = nullptr;
  struct ncclHierCeAllGatherRingIssueState issueState = {};

  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&cwCtxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ccwCtxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&activeCtxs, numCtx), ret, fail);
  if (lsaSize > 1) {
    NCCLCHECKGOTO(ncclCalloc(&scatterPeerBases, lsaSize - 1), ret, fail);
  }
  NCCLCHECKGOTO(ncclCalloc(&waitNPeersByActiveCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitPeersByActiveCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalsByActiveCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // Build one-peer chunking that is reused by every ring round.
  if (nRemoteNodes > 0) {
    size_t maxChunk = ncclHierCollRingChunkWidth(perRankBytes, cwBytes, ccwBytes, numCtx);
    if (cwBytes > 0) {
      NCCLCHECKGOTO(ncclHierCollBuildChunk(cwBytes, 1, maxChunk, &cwChunkPlan), ret, fail);
      for (int c = cwChunkPlan.chunkStart[0]; c < cwChunkPlan.chunkStart[1]; c++) {
        int k = c % numCtx;
        ctxOps[k]++;
        cwCtxOps[k]++;
      }
    }
    if (ccwBytes > 0) {
      NCCLCHECKGOTO(ncclHierCollBuildChunk(ccwBytes, 1, maxChunk, &ccwChunkPlan), ret, fail);
      for (int c = ccwChunkPlan.chunkStart[0]; c < ccwChunkPlan.chunkStart[1]; c++) {
        int k = c % numCtx;
        ctxOps[k]++;
        ccwCtxOps[k]++;
      }
    }
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      activeCtxs[nActiveCtx] = k;
      nActiveCtx++;
    }

    for (int i = 0; i < 2; i++) {
      NCCLCHECKGOTO(ncclCalloc(&groupStartParams[i], (size_t)nActiveCtx * startOps), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDoneParams[i], (size_t)nActiveCtx * doneOps), ret, fail);
    }

    // Round 1 reads only sendbuff and writes this rank's slot in the rail
    // peers' recvbuf, which RailSync already made safe. Submit it before the
    // intra-node barrier and SelfBcast so the first network round overlaps them.
    if (nRemoteNodes > 0 && nActiveCtx > 0) {
      int sendRailPeerCw = comm->nodeRanks[nextNode].localRankToRank[localRank];
      int sendRailPeerCcw = comm->nodeRanks[prevNode].localRankToRank[localRank];

      NCCLCHECKGOTO(ncclCalloc(&roundMeta, nRounds + 1), ret, fail);
      for (int step = 1; step <= nRounds; step++) {
        int originNodeSendCw = (myNode - (step - 1) + nNodes) % nNodes;
        int originNodeSendCcw = (myNode + (step - 1)) % nNodes;
        int originNodeRecvCw = (myNode - step + nNodes) % nNodes;
        int originNodeRecvCcw = (myNode + step) % nNodes;
        struct ncclHierCeAllGatherRingRound* rm = &roundMeta[step];
        rm->originRankSendCw = comm->nodeRanks[originNodeSendCw].localRankToRank[localRank];
        rm->originRankSendCcw = comm->nodeRanks[originNodeSendCcw].localRankToRank[localRank];
        rm->originRankRecvCw = comm->nodeRanks[originNodeRecvCw].localRankToRank[localRank];
        rm->originRankRecvCcw = comm->nodeRanks[originNodeRecvCcw].localRankToRank[localRank];
        size_t sendOffset = (const uint8_t*)sendbuff - (const uint8_t*)sendWin->userPtr;
        size_t slotOffsetCw =
          ((const uint8_t*)recvbuff + rm->originRankSendCw * perRankBytes) - (const uint8_t*)recvWin->userPtr;
        size_t slotOffsetCcw =
          ((const uint8_t*)recvbuff + rm->originRankSendCcw * perRankBytes) - (const uint8_t*)recvWin->userPtr;
        rm->srcWinHostCw = step == 1 ? sendWin : recvWin;
        rm->srcWinHostCcw = step == 1 ? sendWin : recvWin;
        rm->srcBaseOffsetCw = step == 1 ? sendOffset : slotOffsetCw;
        rm->dstBaseOffsetCw = slotOffsetCw;
        rm->srcBaseOffsetCcw = (step == 1 ? sendOffset : slotOffsetCcw) + cwBytes;
        rm->dstBaseOffsetCcw = slotOffsetCcw + cwBytes;
      }

      issueState.numCtx = numCtx;
      issueState.baseCtx = baseCtx;
      issueState.nActiveCtx = nActiveCtx;
      issueState.sendRailPeerCw = sendRailPeerCw;
      issueState.sendRailPeerCcw = sendRailPeerCcw;
      issueState.ctxOps = ctxOps;
      issueState.ctxFill = ctxFill;
      issueState.activeCtxs = activeCtxs;
      issueState.cwChunkPlan = &cwChunkPlan;
      issueState.ccwChunkPlan = &ccwChunkPlan;
      issueState.groupDesc = groupDesc;
      issueState.groupOps = groupOps;
      issueState.groupStartParams = groupStartParams;
      issueState.groupDoneParams = groupDoneParams;
      issueState.rounds = roundMeta;

      NCCLCHECKGOTO(ncclHierCeAllGatherRingIssueRound(comm, plan, stream, &issueState, /*step=*/1, /*slot=*/0), ret,
                    fail);
    }
  }

  // ====================================================================
  // Phase 2: Initial intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  if (agUseMulticast) {
    void* mcBase = nullptr;
    NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, 0, ncclTeamLsa(comm), &mcBase), ret, fail);
    scatterMcBase = (uint8_t*)mcBase;
  } else if (lsaSize > 1) {
    for (int r = 1; r < lsaSize; r++) {
      int targetLsaRank = (myLsaRank + r) % lsaSize;
      void* peerBase = nullptr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, 0, targetLsaRank, &peerBase), ret, fail);
      scatterPeerBases[r - 1] = (uint8_t*)peerBase;
    }
  }

  // ====================================================================
  // Phase 3: Self-broadcast (intra-node CE broadcast of own chunk)
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceBcastOps, lsaSize), ret, fail);
  {
    uint8_t* myRecvSlot = (uint8_t*)recvbuff + myRank * perRankBytes;
    size_t offset = myRecvSlot - (uint8_t*)recvWin->userPtr;

    if (agUseMulticast) {
      ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
      ceBcastOps.dsts[ceBcastOps.numOps] = (void*)(scatterMcBase + offset);
      ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
      ceBcastOps.numOps++;
    } else {
      if (myRecvSlot != (const uint8_t*)sendbuff) {
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = (void*)myRecvSlot;
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }

      for (int r = 1; r < lsaSize; r++) {
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = (void*)(scatterPeerBases[r - 1] + offset);
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }
    }

    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceBcastOps, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 4: Ring rounds (next-node send, previous-node receive)
  // ====================================================================
  if (nRemoteNodes > 0 && nActiveCtx > 0) {
    int recvRailPeerCw = comm->nodeRanks[prevNode].localRankToRank[localRank];
    int recvRailPeerCcw = comm->nodeRanks[nextNode].localRankToRank[localRank];
    struct ncclHierChunkPlan* halfPlans[2] = {&cwChunkPlan, &ccwChunkPlan};
    int nRoundChunks = (cwChunkPlan.chunkStart ? cwChunkPlan.chunkStart[1] - cwChunkPlan.chunkStart[0] : 0) +
                       (ccwChunkPlan.chunkStart ? ccwChunkPlan.chunkStart[1] - ccwChunkPlan.chunkStart[0] : 0);
    bool singleScatterBatch = ncclHierCeAgRingSingleScatterBatch();
    int scatterCapacity = agUseMulticast ? 1 : lsaSize - 1;
    if (singleScatterBatch) scatterCapacity = agUseMulticast ? nRoundChunks : nRoundChunks * (lsaSize - 1);
    if (!singleScatterBatch && scatterCapacity > 0 && nRoundChunks > 0) {
      NCCLCHECKGOTO(ncclCalloc(&scatterPieces, nRoundChunks), ret, fail);
    }

    for (int ai = 0; ai < nActiveCtx; ai++) {
      int k = activeCtxs[ai];
      int waitNPeers = 0;
      NCCLCHECKGOTO(ncclCalloc(&waitPeersByActiveCtx[k], 2), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitSignalsByActiveCtx[k], 2), ret, fail);
      if (cwCtxOps[k] > 0) {
        waitPeersByActiveCtx[k][waitNPeers] = recvRailPeerCw;
        waitSignalsByActiveCtx[k][waitNPeers] = cwCtxOps[k];
        waitNPeers++;
      }
      if (ccwCtxOps[k] > 0) {
        waitPeersByActiveCtx[k][waitNPeers] = recvRailPeerCcw;
        waitSignalsByActiveCtx[k][waitNPeers] = ccwCtxOps[k];
        waitNPeers++;
      }
      waitNPeersByActiveCtx[k] = waitNPeers;
    }

    if (scatterCapacity > 0) NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceScatterOps, scatterCapacity), ret, fail);

    for (int step = 1; step <= nRounds; step++) {
      auto* meta = &roundMeta[step];
      int slot = (step - 1) & 1;

      // Wait for every active context before forwarding data read from recvBuff.
      // Split the waits so every context starts proxy polling before the first
      // blocking done wait.
      int waitStartOpsTotal = 0;
      int waitDoneOpsTotal = 0;
      for (int ai = 0; ai < nActiveCtx; ai++) {
        int k = activeCtxs[ai];
        struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        NCCLCHECKGOTO(ncclProxyBuildWaitPeersRing(comm, pc, plan, waitNPeersByActiveCtx[k], waitPeersByActiveCtx[k],
                                                  waitSignalsByActiveCtx[k], &waitDesc[k]),
                      ret, fail);
        if (waitDesc[k] != nullptr) {
          waitStartOpsTotal += ncclRmaProxyWaitStartNumOps(waitDesc[k]);
          waitDoneOpsTotal += ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
        }
      }

      // The active contexts and their wait peer sets are invariant across rounds.
      if (waitStartOpsTotal > 0 && waitStartParams == nullptr) {
        NCCLCHECKGOTO(ncclCalloc(&waitStartParams, waitStartOpsTotal), ret, fail);
      }
      if (waitDoneOpsTotal > 0 && waitDoneParams == nullptr) {
        NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, waitDoneOpsTotal), ret, fail);
      }
      int waitStartOff = 0;
      int waitDoneOff = 0;
      for (int ai = 0; ai < nActiveCtx; ai++) {
        int k = activeCtxs[ai];
        if (waitDesc[k] == nullptr) continue;
        struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        int nStart = ncclRmaProxyWaitStartNumOps(waitDesc[k]);
        int nDone = ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
        if (waitStartParams != nullptr) {
          NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[k], waitStartParams + waitStartOff), ret, fail);
        }
        if (waitDoneParams != nullptr) {
          NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(pc, waitDesc[k], waitDoneParams + waitDoneOff), ret, fail);
        }
        NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &waitDesc[k]), ret, fail);
        waitStartOff += nStart;
        waitDoneOff += nDone;
      }
      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitStartOpsTotal, waitStartParams), ret, fail);
      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOpsTotal, waitDoneParams), ret, fail);

      // Enqueue the next round as soon as its inputs are known to be ready,
      // before spending host time constructing this round's CE scatter batch.
      if (step < nRounds)
        NCCLCHECKGOTO(ncclHierCeAllGatherRingIssueRound(comm, plan, stream, &issueState, step + 1, slot ^ 1), ret,
                      fail);

      if (scatterCapacity > 0 && singleScatterBatch) {
        // One CE batch for the whole round: every cw and ccw chunk, grouped by
        // the rail context that carried it, fanned out to every LSA peer.
        ceScatterOps.numOps = 0;
        for (int ai = 0; ai < nActiveCtx; ai++) {
          int k = activeCtxs[ai];
          for (int half = 0; half < 2; half++) {
            struct ncclHierChunkPlan* cp = half == 0 ? &cwChunkPlan : &ccwChunkPlan;
            if (cp->chunkStart == nullptr) continue;
            uint8_t* halfBase = half == 0 ? (uint8_t*)recvbuff + meta->originRankRecvCw * perRankBytes
                                          : (uint8_t*)recvbuff + meta->originRankRecvCcw * perRankBytes + cwBytes;
            for (int c = cp->chunkStart[0]; c < cp->chunkStart[1]; c++) {
              if (c % numCtx != k) continue;
              ncclHierCeAgRingScatterAppend(&ceScatterOps, recvWin, halfBase + cp->chunkOff[c], cp->chunkBytes[c],
                                            agUseMulticast, scatterMcBase, scatterPeerBases, lsaSize);
            }
          }
        }
        if (ceScatterOps.numOps > 0) NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceScatterOps, stream, args), ret, fail);
      } else if (scatterCapacity > 0) {
        // Same batch shape as Direct: one CE batch per contiguous arrived piece,
        // with at most one copy per LSA peer.
        uint8_t* halfBases[2] = {(uint8_t*)recvbuff + meta->originRankRecvCw * perRankBytes,
                                 (uint8_t*)recvbuff + meta->originRankRecvCcw * perRankBytes + cwBytes};
        int nPieces = ncclHierCeAgRingScatterPieces(halfPlans, halfBases, scatterPieces);
        for (int p = 0; p < nPieces; p++) {
          NCCLCHECKGOTO(ncclHierCeAgRingScatterPiece(comm, &ceScatterOps, stream, args, recvWin, scatterPieces[p].slot,
                                                     scatterPieces[p].bytes, agUseMulticast, scatterMcBase,
                                                     scatterPeerBases, lsaSize),
                        ret, fail);
        }
      }

      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams[slot]), ret, fail);
    }
  }

  // ====================================================================
  // Phase 5: Final intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceBcastOps);
  ncclCeFreeBatchOpsParams(&ceScatterOps);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  if (groupOps) {
    for (int k = 0; k < numCtx; k++) free(groupOps[k]);
  }
  free(groupOps);
  for (int i = 0; i < 2; i++) {
    free(groupStartParams[i]);
    free(groupDoneParams[i]);
  }
  free(groupDesc);
  free(ctxOps);
  free(cwCtxOps);
  free(ccwCtxOps);
  free(ctxFill);
  free(activeCtxs);
  free(scatterPeerBases);
  free(scatterPieces);
  free(roundMeta);
  if (waitPeersByActiveCtx) {
    for (int k = 0; k < numCtx; k++) free(waitPeersByActiveCtx[k]);
  }
  if (waitSignalsByActiveCtx) {
    for (int k = 0; k < numCtx; k++) free(waitSignalsByActiveCtx[k]);
  }
  free(waitNPeersByActiveCtx);
  free(waitPeersByActiveCtx);
  free(waitSignalsByActiveCtx);
  if (waitDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (waitDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[k]);
    }
  }
  free(waitDesc);
  free(waitStartParams);
  free(waitDoneParams);
  ncclHierCollFreeChunkPlan(&cwChunkPlan);
  ncclHierCollFreeChunkPlan(&ccwChunkPlan);
  return ret;
fail:
  goto exit;
}

static bool ncclHierCeAllGatherUseRing(int nNodes, size_t perRankBytes) {
  int64_t enable = ncclParamHierCeCollAgRailRingEnable();
  if (enable > 0) return true;
  if (enable == 0 || nNodes <= 2) return false;
  int64_t threshold = ncclParamHierCeCollAgRailRingThreshold();
  if (threshold < 0) threshold = HIER_COLL_AG_RAIL_RING_THRESHOLD_DEFAULT;
  return perRankBytes >= (size_t)threshold;
}

ncclResult_t ncclHierCeAllGather(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  size_t perRankBytes = plan->ceCollArgs->nElts * plan->ceCollArgs->eltSize;
  bool useRing = ncclHierCeAllGatherUseRing(comm->nNodes, perRankBytes);
  const char* railAlgo = useRing ? "Ring" : "Direct";
  if (comm->rank == 0)
    INFO(NCCL_TUNING, "AllGather [Hierarchical CE]: %zu Bytes -> Rail %s RMA proxy + CE", perRankBytes, railAlgo);

  if (useRing) return ncclHierCeAllGatherRing(comm, plan, stream);
  return ncclHierCeAllGatherDirect(comm, plan, stream);
}

// Hierarchical AlltoAll: alltoall inter-node + intra-node CE alltoall.
// DAG on the user stream:
//   RailSync                    // rail-only entry barrier
//   IntraNodeBarrier #1         // all ranks in sync
//   PutGroupSubmit              // one memop fires all put operations
//   IntraNodeAlltoAll           // batched CE alltoall
//   AggregateWait               // single multi-peer wait descriptor covering all remote peers
//   PutGroupDone                // one memop blocks until outbound puts done
//   IntraNodeBarrier #2         // all ranks in sync

ncclResult_t ncclHierCeAlltoAll(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Distribute the cross-node rail puts/waits across the NCCL-internal RMA proxy
  // contexts [numRmaCtx, numRmaCtx + numIntCtx); the user-addressable contexts
  // [0, numRmaCtx) are never touched by the collective. baseCtx is the first
  // internal context, and baseCtx + k with k keyed on the rank pair
  // (ncclHierCollA2aChunkCtx) -- AllGather's global form is not symmetric here.
  // Both ranks build the same chunk plan, so sender and receiver agree on each
  // chunk's context. RailSync (the entry barrier) stays on the first internal
  // context. A collective with fewer rail peers than contexts uses one
  // (ncclHierCollNumCtx).
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int myNode = comm->node;
  int nNodes = comm->nNodes;
  int localRanks = comm->localRanks;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  int numRemotePeers = (nNodes - 1) * localRanks;
  bool persistent = plan->persistent;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perPeerBytes = args->nElts * args->eltSize;
  int numCtx = ncclHierCollNumCtx(rmaProxyState, perPeerBytes, numRemotePeers);
  // ncclHierCollChunkCtx's global form is not symmetric for AllToAll; see
  // ncclHierCollA2aChunkCtx, which keys on the rank pair instead.
  bool inPlace = (sendbuff == recvbuff);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];

  // Chunk plan for the inter-node put-signal-group.
  struct ncclHierChunkPlan chunkPlan = {};
  // Inter-node put-signal-group + inbound wait: one descriptor per RMA proxy context.
  // All per-ctx arrays are calloc'd (null-initialized) so the exit path frees them
  // uniformly; the ownership-transferring builders (PutGroupBuildDesc, WaitBuildDesc)
  // null the slots they consume.
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr; // [numCtx] ops assigned per ctx
  int* ctxFill = nullptr; // [numCtx] running fill index
  struct ncclRmaProxyDesc** groupDesc = nullptr; // [numCtx]
  struct ncclRmaPutSignalOp** groupOps = nullptr; // [numCtx]
  // Start/done memop params for all active contexts, one contiguous slice per
  // context, so each phase fires a single stream batch instead of one per ctx.
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams = nullptr; // [nActiveCtx * startOps]
  CUstreamBatchMemOpParams* groupDoneParams = nullptr; // [nActiveCtx * doneOps]
  // Per-context inbound wait descriptors (each covers the peers/counts whose chunks
  // landed on that context); their stream memops are likewise fired as one batch.
  int** waitPeers = nullptr; // [numCtx][]
  int** waitSigCounts = nullptr; // [numCtx][]
  int** waitSignalIdxs = nullptr; // [numCtx][] all-zero (hier-CE uses signal 0)
  struct ncclRmaProxyDesc** waitDesc = nullptr; // [numCtx]
  int waitStartOpsTotal = 0;
  int waitDoneOpsTotal = 0;
  CUstreamBatchMemOpParams* waitStartParams = nullptr; // [waitStartOpsTotal]
  CUstreamBatchMemOpParams* waitDoneParams = nullptr; // [waitDoneOpsTotal]
  // Intra-node alltoall scratch.
  struct ncclCeBatchOpsParams ceLocalA2A = {};

  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitPeers, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (rail-only cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // ====================================================================
  // Phase 2: Intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // ====================================================================
  // Phase 3: Build & submit put-signal-group (start memop).
  // ====================================================================
  {
    // Full width: the mapping distributes peers, so chunks are not split.
    size_t maxChunk = ncclHierCollChunkWidth(perPeerBytes, 1);
    NCCLCHECKGOTO(ncclHierCollBuildChunk(perPeerBytes, numRemotePeers, maxChunk, &chunkPlan), ret, fail);

    // Pass 1: count ops per context. Walks (ring distance, local rank) the same
    // way the build pass does, because the context depends on the peer rank and
    // not only on the slot index.
    {
      int p = 0;
      for (int s = 1; s < nNodes; s++) {
        int n = (myNode + s) % nNodes;
        for (int lr = 0; lr < localRanks; lr++) {
          int peer = comm->nodeRanks[n].localRankToRank[lr];
          for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
            ctxOps[ncclHierCollA2aChunkCtx(myRank, peer, c, chunkPlan.chunkStart[p], numCtx)]++;
          }
          p++;
        }
      }
    }

    // Allocate ops array + descriptor for each active context, then one memop
    // param slice per active context.
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      NCCLCHECKGOTO(ncclCalloc(&groupOps[k], ctxOps[k]), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDesc[k], 1), ret, fail);
      nActiveCtx++;
    }
    NCCLCHECKGOTO(ncclCalloc(&groupStartParams, (size_t)nActiveCtx * startOps), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&groupDoneParams, (size_t)nActiveCtx * doneOps), ret, fail);

    // Pass 2: build each chunk's put op into its context's ops array.
    int p = 0; // chunk plan slot index
    for (int s = 1; s < nNodes; s++) {
      int n = (myNode + s) % nNodes;
      for (int lr = 0; lr < localRanks; lr++) {
        int peer = comm->nodeRanks[n].localRankToRank[lr];
        size_t srcWinOffset =
          ((const uint8_t*)sendbuff + (size_t)peer * perPeerBytes) - (const uint8_t*)sendWin->userPtr;
        size_t peerWinOffset =
          ((const uint8_t*)recvbuff + (size_t)myRank * perPeerBytes) - (const uint8_t*)recvWin->userPtr;

        for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
          int k = ncclHierCollA2aChunkCtx(myRank, peer, c, chunkPlan.chunkStart[p], numCtx);
          size_t subBytes = chunkPlan.chunkBytes[c];
          size_t off = chunkPlan.chunkOff[c];

          NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k],
                                               baseCtx + k, persistent, sendWin, srcWinOffset + off, recvWin,
                                               peerWinOffset + off, subBytes, peer, /*signalIdx=*/0, NCCL_SIGNAL,
                                               &groupOps[k][ctxFill[k]++]),
                        ret, fail);
        }
        p++;
      }
    }

    // Build and enqueue each active context's group descriptor, then fire all
    // the start memops as one stream batch.
    int a = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, pc, plan, ctxOps[k], &groupOps[k], baseCtx + k, groupDesc[k]),
                    ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc[k], groupStartParams + a * startOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc[k], groupDoneParams + a * doneOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &groupDesc[k]), ret, fail);
      a++;
    }
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * startOps, groupStartParams), ret, fail);
  }

  // ====================================================================
  // Phase 4: Intra-node alltoall (batched CE memcpy over LSA).
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceLocalA2A, lsaSize), ret, fail);
  {
    size_t myRecvOffset = ((const uint8_t*)recvbuff + (size_t)myRank * perPeerBytes) - (const uint8_t*)recvWin->userPtr;

    for (int k = 0; k < lsaSize; k++) {
      int targetLsa = (myLsaRank + k) % lsaSize;
      int targetWorldRank = comm->nodeRanks[myNode].localRankToRank[targetLsa];

      if (inPlace && targetLsa == myLsaRank) continue;

      void* peerRecvSlot;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, myRecvOffset, targetLsa, &peerRecvSlot), ret, fail);

      ceLocalA2A.srcs[ceLocalA2A.numOps] = (void*)((const uint8_t*)sendbuff + (size_t)targetWorldRank * perPeerBytes);
      ceLocalA2A.dsts[ceLocalA2A.numOps] = peerRecvSlot;
      ceLocalA2A.sizes[ceLocalA2A.numOps] = perPeerBytes;
      ceLocalA2A.numOps++;
    }

    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceLocalA2A, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 5: Aggregate wait for all remote peers.
  // ====================================================================
  {
    // Per context, build an inbound wait covering the peers whose chunks landed on
    // that context, with per-peer signal count = number of that peer's chunks on the
    // context. The chunk->ctx assignment mirrors Phase 3 exactly, so the signal
    // accounting matches what the senders raised.
    // ctxOps[] counts OUTBOUND puts; skipping inbound waits on it is valid only
    // because ncclHierCollA2aChunkCtx commutes in the rank pair, so the contexts
    // carrying our puts to a peer are exactly those carrying its puts to us. A
    // non-commutative mapping would skip a needed wait and hang.
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;

      NCCLCHECKGOTO(ncclCalloc(&waitPeers[k], numRemotePeers), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitSigCounts[k], numRemotePeers), ret, fail);
      // Signal indices default to 0 for hier-CE; allocated so WaitBuildDesc can index it.
      NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs[k], numRemotePeers), ret, fail);

      int wp = 0;
      int p = 0;
      for (int s = 1; s < nNodes; s++) {
        int n = (myNode - s + nNodes) % nNodes;
        for (int lr = 0; lr < localRanks; lr++) {
          int sig = 0;
          int rpeer = comm->nodeRanks[n].localRankToRank[lr];
          for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
            if (ncclHierCollA2aChunkCtx(myRank, rpeer, c, chunkPlan.chunkStart[p], numCtx) == k) sig++;
          }
          if (sig > 0) {
            waitPeers[k][wp] = rpeer;
            waitSigCounts[k][wp] = sig;
            wp++;
          }
          p++;
        }
      }

      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclCalloc(&waitDesc[k], 1), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, pc, plan, wp, &waitPeers[k], &waitSigCounts[k], &waitSignalIdxs[k],
                                              waitDesc[k]),
                    ret, fail);
      waitStartOpsTotal += ncclRmaProxyWaitStartNumOps(waitDesc[k]);
      waitDoneOpsTotal += ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
    }

    // Fill each context's start/done wait memops into separate contiguous
    // arrays, enqueue the descriptors, and fire the two phases as stream batches.
    NCCLCHECKGOTO(ncclCalloc(&waitStartParams, waitStartOpsTotal), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, waitDoneOpsTotal), ret, fail);

    int waitStartOff = 0;
    int waitDoneOff = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      int nStart = ncclRmaProxyWaitStartNumOps(waitDesc[k]);
      int nDone = ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
      if (waitStartParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[k], waitStartParams + waitStartOff), ret, fail);
      }
      if (waitDoneParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(pc, waitDesc[k], waitDoneParams + waitDoneOff), ret, fail);
      }
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &waitDesc[k]), ret, fail);
      waitStartOff += nStart;
      waitDoneOff += nDone;
    }

    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitStartOpsTotal, waitStartParams), ret, fail);
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOpsTotal, waitDoneParams), ret, fail);
  }

  // ====================================================================
  // Phase 6: PutGroupDone memop (outbound puts complete on the wire), all
  // contexts in one batch.
  // ====================================================================
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams), ret, fail);

  // ====================================================================
  // Phase 7: Intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceLocalA2A);
  for (int k = 0; groupOps && k < numCtx; k++) free(groupOps[k]);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  if (waitDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (waitDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[k]);
    }
  }
  for (int k = 0; waitPeers && k < numCtx; k++) free(waitPeers[k]);
  for (int k = 0; waitSigCounts && k < numCtx; k++) free(waitSigCounts[k]);
  for (int k = 0; waitSignalIdxs && k < numCtx; k++) free(waitSignalIdxs[k]);
  free(groupOps);
  free(groupStartParams);
  free(groupDoneParams);
  free(groupDesc);
  free(waitStartParams);
  free(waitDoneParams);
  free(waitDesc);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  free(ctxOps);
  free(ctxFill);
  ncclHierCollFreeChunkPlan(&chunkPlan);
  return ret;
fail:
  goto exit;
}


// Hierarchical AlltoAllv: variable-size alltoall over RMA (inter-node) + CE (intra-node).
// Same phase DAG as ncclHierCeAlltoAll; offsets/sizes come from gathered args->sizes.
// Inter-node puts are chunked like AlltoAll (max HIER_COLL_MAX_CHUNK_SIZE) so large
// sparse peer transfers cannot emit a single oversized IB WR.
ncclResult_t ncclHierCeAlltoAllv(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  if (args->sizes == nullptr) {
    WARN("CE AlltoAllv: missing size metadata");
    return ncclInvalidUsage;
  }

  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int myNode = comm->node;
  int nNodes = comm->nNodes;
  int nRanks = comm->nRanks;
  int localRanks = comm->localRanks;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  int numRemotePeers = (nNodes - 1) * localRanks;
  bool persistent = plan->persistent;

  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;

  size_t* sendSizes = ncclAlltoAllvSendSizes(args->sizes, myRank, nRanks);
  size_t* sendDispls = ncclAlltoAllvSendDispls(args->sizes, myRank, nRanks);
  size_t* recvSizes = ncclAlltoAllvRecvSizes(args->sizes, myRank, nRanks);

  // numCtx must be identical on every rank. Put and wait both derive the
  // context from (myRank + peer + c) % numCtx, which is the same value on both
  // sides of a pair. A local maxSend (AlltoAll's perPeerBytes is uniform) can
  // diverge under sparse AlltoAllv and deadlock RMA waits.
  size_t maxSend = 0;
  for (int src = 0; src < nRanks; src++) {
    size_t* ss = ncclAlltoAllvSendSizes(args->sizes, src, nRanks);
    for (int dst = 0; dst < nRanks; dst++) {
      if (ss[dst] > maxSend) maxSend = ss[dst];
    }
  }
  // Peer-major like AlltoAll: capped at the rail peer count, whole peers spread
  // across contexts at full chunk width. This path still issues its waits
  // serially, so keep a single context under graph capture unless overridden.
  int numCtx = ncclHierCollNumCtx(rmaProxyState, maxSend, numRemotePeers);
  if (persistent && ncclParamHierCeCollNumCtx() <= 0) numCtx = 1;
  // Same width AlltoAll uses; must be identical on every rank (derived from global maxSend).
  size_t maxChunk = ncclHierCollChunkWidth(maxSend, 1);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];

  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr;
  int* ctxFill = nullptr;
  struct ncclRmaProxyDesc** groupDesc = nullptr;
  struct ncclRmaPutSignalOp** groupOps = nullptr;
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams = nullptr;
  CUstreamBatchMemOpParams* groupDoneParams = nullptr;
  int** waitPeers = nullptr;
  int** waitSigCounts = nullptr;
  int** waitSignalIdxs = nullptr;
  struct ncclRmaProxyDesc** waitDesc = nullptr;
  CUstreamBatchMemOpParams* waitStartParams = nullptr; // [waitStartOpsTotal]
  CUstreamBatchMemOpParams* waitDoneParams = nullptr; // [waitDoneOpsTotal]
  struct ncclCeBatchOpsParams ceLocalA2A = {};
  int* inboundCtxOps = nullptr;

  NCCLCHECKGOTO(ncclAlltoAllvValidateSizeMatrix(args->sizes, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitPeers, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (rail-only cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // ====================================================================
  // Phase 2: Intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // ====================================================================
  // Phase 3: Build & submit put-signal-group (chunked puts per non-zero remote
  // peer). Chunk c of peer lands on (myRank + peer + c) % numCtx so a one-chunk
  // peer is not stuck on context 0, and a peerBytes above
  // HIER_COLL_MAX_CHUNK_SIZE cannot produce a single oversized IB WR.
  // ====================================================================
  {
    // Pass 1: count ops per context.
    for (int s = 1; s < nNodes; s++) {
      int n = (myNode + s) % nNodes;
      for (int lr = 0; lr < localRanks; lr++) {
        int peer = comm->nodeRanks[n].localRankToRank[lr];
        size_t peerBytes = sendSizes[peer];
        if (peerBytes == 0) continue;
        int nChunks;
        size_t uni, last;
        ncclHierCollPeerChunks(peerBytes, maxChunk, &nChunks, &uni, &last);
        for (int c = 0; c < nChunks; c++) ctxOps[ncclHierCollPeerChunkCtx(myRank, peer, c, numCtx)]++;
      }
    }

    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      NCCLCHECKGOTO(ncclCalloc(&groupOps[k], ctxOps[k]), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDesc[k], 1), ret, fail);
      nActiveCtx++;
    }
    NCCLCHECKGOTO(ncclCalloc(&groupStartParams, (size_t)nActiveCtx * startOps), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&groupDoneParams, (size_t)nActiveCtx * doneOps), ret, fail);

    // Pass 2: build each chunk put.
    for (int s = 1; s < nNodes; s++) {
      int n = (myNode + s) % nNodes;
      for (int lr = 0; lr < localRanks; lr++) {
        int peer = comm->nodeRanks[n].localRankToRank[lr];
        size_t peerBytes = sendSizes[peer];
        if (peerBytes == 0) continue;

        size_t srcWinOffset =
          ((const uint8_t*)sendbuff + sendDispls[peer]) - (const uint8_t*)sendWin->userPtr;
        size_t* peerRecvDispls = ncclAlltoAllvRecvDispls(args->sizes, peer, nRanks);
        size_t peerWinOffset =
          ((const uint8_t*)recvbuff + peerRecvDispls[myRank]) - (const uint8_t*)recvWin->userPtr;

        int nChunks;
        size_t uni, last;
        ncclHierCollPeerChunks(peerBytes, maxChunk, &nChunks, &uni, &last);
        size_t off = 0;
        for (int c = 0; c < nChunks; c++) {
          size_t subBytes = (c == nChunks - 1) ? last : uni;
          int k = ncclHierCollPeerChunkCtx(myRank, peer, c, numCtx);
          NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k],
                                               baseCtx + k, persistent, sendWin, srcWinOffset + off, recvWin,
                                               peerWinOffset + off, subBytes, peer, /*signalIdx=*/0, NCCL_SIGNAL,
                                               &groupOps[k][ctxFill[k]++]),
                        ret, fail);
          off += subBytes;
        }
      }
    }

    int a = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, pc, plan, ctxOps[k], &groupOps[k], baseCtx + k, groupDesc[k]),
                    ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc[k], groupStartParams + a * startOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc[k], groupDoneParams + a * doneOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &groupDesc[k]), ret, fail);
      a++;
    }
    if (nActiveCtx > 0) {
      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * startOps, groupStartParams), ret, fail);
    }
  }

  // ====================================================================
  // Phase 4: Intra-node alltoallv (batched CE memcpy over LSA).
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceLocalA2A, lsaSize), ret, fail);
  {
    for (int k = 0; k < lsaSize; k++) {
      int targetLsa = (myLsaRank + k) % lsaSize;
      int targetWorldRank = comm->nodeRanks[myNode].localRankToRank[targetLsa];
      size_t chunkBytes = sendSizes[targetWorldRank];
      if (chunkBytes == 0) continue;

      void* src = (void*)((const uint8_t*)sendbuff + sendDispls[targetWorldRank]);
      size_t* targetRecvDispls = ncclAlltoAllvRecvDispls(args->sizes, targetWorldRank, nRanks);
      size_t dstWinOff =
        ((const uint8_t*)recvbuff + targetRecvDispls[myRank]) - (const uint8_t*)recvWin->userPtr;

      if (targetLsa == myLsaRank) {
        void* dst = (void*)((uint8_t*)recvbuff + targetRecvDispls[myRank]);
        if (src != dst) {
          ceLocalA2A.srcs[ceLocalA2A.numOps] = src;
          ceLocalA2A.dsts[ceLocalA2A.numOps] = dst;
          ceLocalA2A.sizes[ceLocalA2A.numOps] = chunkBytes;
          ceLocalA2A.numOps++;
        }
      } else {
        void* peerRecvSlot;
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, dstWinOff, targetLsa, &peerRecvSlot), ret, fail);
        ceLocalA2A.srcs[ceLocalA2A.numOps] = src;
        ceLocalA2A.dsts[ceLocalA2A.numOps] = peerRecvSlot;
        ceLocalA2A.sizes[ceLocalA2A.numOps] = chunkBytes;
        ceLocalA2A.numOps++;
      }
    }
    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceLocalA2A, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 5: Aggregate wait for inbound RMA. Signal count per (peer, ctx)
  // matches Phase 3: (myRank + peer + c) % numCtx.
  // ====================================================================
  {
    NCCLCHECKGOTO(ncclCalloc(&inboundCtxOps, numCtx), ret, fail);
    for (int s = 1; s < nNodes; s++) {
      int n = (myNode - s + nNodes) % nNodes;
      for (int lr = 0; lr < localRanks; lr++) {
        int peer = comm->nodeRanks[n].localRankToRank[lr];
        size_t peerBytes = recvSizes[peer];
        if (peerBytes == 0) continue;
        int nChunks;
        size_t uni, last;
        ncclHierCollPeerChunks(peerBytes, maxChunk, &nChunks, &uni, &last);
        for (int c = 0; c < nChunks; c++) inboundCtxOps[ncclHierCollPeerChunkCtx(myRank, peer, c, numCtx)]++;
      }
    }

    int waitStartOpsTotal = 0;
    int waitDoneOpsTotal = 0;
    for (int k = 0; k < numCtx; k++) {
      if (inboundCtxOps[k] == 0) continue;

      NCCLCHECKGOTO(ncclCalloc(&waitPeers[k], numRemotePeers), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitSigCounts[k], numRemotePeers), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs[k], numRemotePeers), ret, fail);

      int wp = 0;
      for (int s = 1; s < nNodes; s++) {
        int n = (myNode - s + nNodes) % nNodes;
        for (int lr = 0; lr < localRanks; lr++) {
          int peer = comm->nodeRanks[n].localRankToRank[lr];
          size_t peerBytes = recvSizes[peer];
          if (peerBytes == 0) continue;
          int nChunks;
          size_t uni, last;
          ncclHierCollPeerChunks(peerBytes, maxChunk, &nChunks, &uni, &last);
          int sig = 0;
          for (int c = 0; c < nChunks; c++) {
            if (ncclHierCollPeerChunkCtx(myRank, peer, c, numCtx) == k) sig++;
          }
          if (sig > 0) {
            waitPeers[k][wp] = peer;
            waitSigCounts[k][wp] = sig;
            wp++;
          }
        }
      }

      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclCalloc(&waitDesc[k], 1), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, pc, plan, wp, &waitPeers[k], &waitSigCounts[k], &waitSignalIdxs[k],
                                              waitDesc[k]),
                    ret, fail);
      waitStartOpsTotal += ncclRmaProxyWaitStartNumOps(waitDesc[k]);
      waitDoneOpsTotal += ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
    }

    // As in ncclHierCeAlltoAll: every context's start waits go first, then the done waits, so each context starts
    // proxy polling before the first blocking done wait (upstream a7361dc1cb).
    if (waitStartOpsTotal + waitDoneOpsTotal > 0) {
      if (waitStartOpsTotal > 0) NCCLCHECKGOTO(ncclCalloc(&waitStartParams, waitStartOpsTotal), ret, fail);
      if (waitDoneOpsTotal > 0) NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, waitDoneOpsTotal), ret, fail);
      int waitStartOff = 0;
      int waitDoneOff = 0;
      for (int k = 0; k < numCtx; k++) {
        if (waitDesc[k] == nullptr) continue;
        struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        int nStart = ncclRmaProxyWaitStartNumOps(waitDesc[k]);
        int nDone = ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
        if (waitStartParams != nullptr) {
          NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[k], waitStartParams + waitStartOff), ret, fail);
        }
        if (waitDoneParams != nullptr) {
          NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(pc, waitDesc[k], waitDoneParams + waitDoneOff), ret, fail);
        }
        NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &waitDesc[k]), ret, fail);
        waitStartOff += nStart;
        waitDoneOff += nDone;
      }
      if (waitStartOpsTotal > 0) {
        NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitStartOpsTotal, waitStartParams), ret, fail);
      }
      if (waitDoneOpsTotal > 0) {
        NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOpsTotal, waitDoneParams), ret, fail);
      }
    }
  }

  // ====================================================================
  // Phase 6: PutGroupDone memop (outbound puts complete on the wire).
  // ====================================================================
  if (nActiveCtx > 0) {
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams), ret, fail);
  }

  // ====================================================================
  // Phase 7: Intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceLocalA2A);
  for (int k = 0; groupOps && k < numCtx; k++) free(groupOps[k]);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  if (waitDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (waitDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[k]);
    }
  }
  for (int k = 0; waitPeers && k < numCtx; k++) free(waitPeers[k]);
  for (int k = 0; waitSigCounts && k < numCtx; k++) free(waitSigCounts[k]);
  for (int k = 0; waitSignalIdxs && k < numCtx; k++) free(waitSignalIdxs[k]);
  free(groupOps);
  free(groupStartParams);
  free(groupDoneParams);
  free(groupDesc);
  free(waitStartParams);
  free(waitDoneParams);
  free(waitDesc);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  free(ctxOps);
  free(ctxFill);
  free(inboundCtxOps);
  return ret;
fail:
  goto exit;
}


// Allocate CE AllReduce scatter staging on first AllReduce, not during generic
// CE init. AlltoAll/AllGather should not reserve two staging slots of VMM.
ncclResult_t ncclCeEnsureAllReduceStaging(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  uint8_t* ceARTmpBuf = nullptr;
  ncclWindow_vidmem* arWinDev = nullptr;
  ncclWindow_vidmem* arWinDevHost = nullptr;
  // numStagingSlots is latched in ncclCeInit; unit tests that call EnsureStaging
  // on a zeroed comm never run init, so fall back to the compile-time default.
  const size_t NUM_SLOTS =
      comm->ceColl.numStagingSlots ? comm->ceColl.numStagingSlots : (size_t)NCCL_CE_NUM_SLOTS;
  size_t ceARTmpBufSize = 0;

  if (comm->ceColl.ceARTmpBuf != nullptr) return ncclSuccess;
  if (!rcclParamCeAllReduce() && !rcclParamCeReduceScatter()) return ncclSuccess;

  // Size from the latched slot count so RCCL_CE_REDUCE_PER_CHUNK can reserve
  // RCCL_CE_REDUCE_PER_CHUNK_SLOTS (default 2; raise via env for a deeper pool).
  ceARTmpBufSize =
      ncclCeAllReduceStagingBufBytes(comm->nRanks, comm->ceColl.ceArStagingBytes, NUM_SLOTS);
  NCCLCHECKGOTO(ncclMemAlloc((void**)&ceARTmpBuf, ceARTmpBufSize), ret, fail);
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(comm, ceARTmpBuf, ceARTmpBufSize, NCCL_WIN_COLL_SYMMETRIC, &arWinDev),
                ret, fail);
  NCCLCHECKGOTO(ncclShadowPoolToHost(&comm->devrState.shadows, arWinDev, &arWinDevHost), ret, fail);
  comm->ceColl.ceARTmpWin = (struct ncclDevrWindow*)arWinDevHost->winHost;
  comm->ceColl.ceARTmpBuf = (uint8_t*)comm->ceColl.ceARTmpWin->userPtr;
  INFO(NCCL_INIT, "Init CE AllReduce staging, rank %d ceARTmpBuf %p size %zu slots %zu", comm->rank,
       comm->ceColl.ceARTmpBuf, ceARTmpBufSize, NUM_SLOTS);
  return ncclSuccess;
fail:
  if (arWinDev != nullptr) ncclCommWindowDeregister(comm, arWinDev);
  if (ceARTmpBuf != nullptr) ncclMemFree(ceARTmpBuf);
  comm->ceColl.ceARTmpBuf = nullptr;
  comm->ceColl.ceARTmpWin = nullptr;
  return ret;
}

int ncclCeRecvRangeContainedInWindow(struct ncclDevrWindow const* win, void const* recvbuff, size_t totalBytes) {
  if (win == nullptr || recvbuff == nullptr) return 0;
  const uintptr_t winStart = (uintptr_t)win->userPtr;
  const uintptr_t recvStart = (uintptr_t)recvbuff;
  const size_t peerSafeSize = ncclDevrWindowPeerSafeSize(win);
  return recvStart >= winStart && totalBytes <= peerSafeSize &&
         recvStart - winStart <= peerSafeSize - totalBytes;
}

size_t ncclCeAllReduceStagingBufBytes(int nRanks, size_t stagingBytes, size_t numSlots) {
  if (nRanks <= 0 || numSlots == 0) return 0;
  return alignUp(numSlots * (size_t)nRanks * ncclCeAllReduceMaxChunkBytes(nRanks, stagingBytes),
                 (size_t)16);
}

ncclResult_t ncclCeAllReduce(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                             ncclDataType_t datatype, ncclRedOp_t op, cudaStream_t stream,
                             struct ncclDevrWindow* recvWin, struct ncclCeCollArgs* profilerArgs) {
  ncclResult_t ret = ncclSuccess;
  // CE AllReduce addresses peers by world rank, so reject before launch
  // unless one LSA team spans the comm.
  if (!ncclDevrIsOneLsaTeam(comm)) {
    WARN("CE AllReduce requires one LSA team spanning the comm (nRanks %d, nNodes %d)", comm->nRanks, comm->nNodes);
    return ncclInvalidUsage;
  }
  if (comm->ceColl.ceARTmpBuf == nullptr) {
    WARN("CE AllReduce staging is not available");
    return ncclInvalidUsage;
  }

  const size_t eltSize = ncclTypeSize(datatype);
  const size_t totalBytes = count * eltSize;
  const size_t shardElems = count / comm->nRanks;
  const size_t shardBytes = shardElems * eltSize;
  const size_t NUM_SLOTS = NCCL_CE_NUM_SLOTS;
  const size_t slotChunkBytes = ncclCeAllReduceSlotChunkBytes(comm->ceColl.ceArStagingBytes / (size_t)comm->nRanks);
  if (shardElems == 0 || slotChunkBytes < eltSize) {
    WARN("CE AllReduce: no valid chunk layout (count=%zu eltSize=%zu nRanks=%d)", count, eltSize, comm->nRanks);
    return ncclInvalidArgument;
  }
  const size_t chunkBytes = ncclCeAllReduceChunkBytes(shardBytes, slotChunkBytes);
  size_t baseChunkElems = chunkBytes / eltSize;
  size_t slotChunkElems = slotChunkBytes / eltSize;
  size_t chunksPerShard = shardElems / baseChunkElems;
  size_t tailChunkElems = shardElems % baseChunkElems;
  if (tailChunkElems != 0) {
    chunksPerShard++;
  }
  size_t totalSteps = chunksPerShard;
  // ceARTmpBuf slots are spaced by slotChunkBytes (<= maxChunkBytes at init).
  const size_t slotStrideBytes = slotChunkBytes * (size_t)comm->nRanks;
  int startCh = (int)chunksPerShard - (int)NUM_SLOTS;
  // Unique call verification tracking sequence
  std::vector<uint32_t*> basePeerSignalAddr(comm->nRanks);
  INFO(NCCL_COLL,
       "CE AllReduce: rank %d totalBytes %zu chunkBytes=%zu baseChunkElems=%zu tailChunkElems=%zu chunksPerShard=%zu",
       comm->rank, totalBytes, chunkBytes, baseChunkElems, tailChunkElems, chunksPerShard);
  std::vector<hipStreamBatchMemOpParams> waits(comm->nRanks);
  std::vector<hipStreamBatchMemOpParams> writes(comm->nRanks);
  for (int r = 0; r < comm->nRanks; r++) {
    waits[r] = {};
    waits[r].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    waits[r].waitValue.value = 0;
    waits[r].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;

    writes[r] = {};
    writes[r].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    writes[r].writeValue.value = 1;
    writes[r].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
  }

  struct ncclCeColl* ceColl = &comm->ceColl;
  uint8_t* tmpBuf = ceColl->ceARTmpBuf;
  uint8_t* outShard = (uint8_t*)recvbuff + (size_t)comm->rank * shardBytes; // kernel writes reduced shard here
  uint32_t* signalBuffer = ceColl->signalBuffer;
  void* peerSig = nullptr;
  void* peerSignalAddr = nullptr;
  bool fastPath = profilerArgs != nullptr && profilerArgs->allReduceFastPath;
  size_t mySlotOffset = 0;
  uint8_t* myRecvSlot = nullptr;
  size_t recvSlotOffset = 0;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  struct ncclCeCollArgs collArgs = {};
  const int coopLaunch = rcclParamCeCoopLaunch();
  collArgs.func = ncclFuncAllReduce;
  collArgs.datatype = datatype;
  collArgs.redOp = op;
  collArgs.nElts = count;
  collArgs.eltSize = eltSize;
  collArgs.sendBuff = (uint8_t*)sendbuff;
  collArgs.recvBuff = (uint8_t*)recvbuff;
  collArgs.recvWin = recvWin;
  // Inherit the caller's event handles so CE sync/batch events attach to the CeColl parent.
  if (profilerArgs) {
    collArgs.collApiEventHandle = profilerArgs->collApiEventHandle;
    collArgs.ceCollProfHandle = profilerArgs->ceCollProfHandle;
  }
  cudaStream_t ceStream;
  if (totalSteps > 1) {
    ceStream = ceColl->scatterStream;
  } else {
    ceStream = stream;
  }
  if (recvWin == nullptr) {
    NCCLCHECKGOTO(ncclDevrFindWindow(comm, recvbuff, &recvWin), ret, fail);
  }
  // The scheduler sets this bit during launch preparation. Do not perform
  // host-blocking bootstrap collectives from the per-comm launch: grouped
  // comms may be driven serially by one host thread.
  fastPath = fastPath && recvWin != nullptr &&
             (recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC) &&
             ncclCeRecvRangeContainedInWindow(recvWin, recvbuff, totalBytes) != 0;
  collArgs.recvWin = recvWin;

  // !fastPath AllGather is chunked through one ceARTmpBuf slot, so the message
  // may exceed staging (32 MiB) up to the 2-shot cap.

  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  if (totalSteps > 1) {
    // Pipelined path uses stream for the reduce kernel and copyStream for
    // scatter/allgather. Synchronize them here so copyStream does not start until
    // prior work on the caller stream has finished (pairs with the synceEvent at exit).
    CUDACHECKGOTO(cudaEventRecord(ceColl->synceEvent, stream), ret, fail);
    CUDACHECKGOTO(cudaStreamWaitEvent(ceStream, ceColl->synceEvent, 0), ret, fail);
  }
  // Synchronize all ranks/GPUs before launching the collective operation.
  NCCLCHECKGOTO(ncclMemOpSync(comm, ceStream, &collArgs), ret, fail);
  // =========================================================================
  // STEP 1: LAUNCH PERSISTENT REDUCTION KERNEL (ONCE, BEFORE THE LOOP), IF TOTAL STEPS > 1
  // =========================================================================

  if (totalSteps > 1) {
    CUDACHECKGOTO(cudaMemsetAsync(ceColl->d_barrierSync, 0, 2 * sizeof(uint32_t), stream), ret, fail);
    NCCLCHECKGOTO(ncclCeLaunchPersistentReduce(tmpBuf, outShard, comm->nRanks, baseChunkElems, tailChunkElems,
                                               chunksPerShard, slotChunkElems, signalBuffer, totalSteps,
                                               ceColl->d_barrierSync, datatype, op, stream, coopLaunch),
                  ret, fail);
  }

  for (int ch = 0; ch < chunksPerShard; ch++) {
    INFO(NCCL_COLL, "CE AllReduce: Phase 1: rank %d totalBytes=%zu chunkBytes=%zu ch %d", comm->rank, totalBytes,
         chunkBytes, ch);
    const int slot = (int)(ch % NUM_SLOTS);
    const bool isTail = (ch == chunksPerShard - 1) && (tailChunkElems > 0);
    const size_t currentChunkBytes = isTail ? tailChunkElems * eltSize : chunkBytes;
    if (totalSteps > 1) {
      mySlotOffset = (slot * (size_t)comm->nRanks + comm->rank) * sizeof(uint32_t);
      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank) {
          NCCLCHECKGOTO(ncclCePeerLsaPtr(comm, ceColl->signalWin, mySlotOffset, r, &peerSig), ret, fail);
          basePeerSignalAddr[r] = (uint32_t*)peerSig;
        }
      }
    }
    // A. Verify that the persistent kernel has fully consumed this slot from the prior loop
    //
    // ceARTmpBuf is double-buffered (NUM_SLOTS slots); chunk ch uses slot ch % NUM_SLOTS.
    // The first NUM_SLOTS chunks get fresh slots — no drain wait. From chunk NUM_SLOTS on,
    // scatterStream waits for the persistent reduce kernel to clear the slot (signal == 0)
    // on all ranks before overwriting it (e.g. chunk 2 reuses slot 0 when NUM_SLOTS == 2).
    if (ch >= NUM_SLOTS) {
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) {
          waits[r].waitValue.address = &signalBuffer[slot * comm->nRanks + comm->rank];
        } else {
          waits[r].waitValue.address = basePeerSignalAddr[r];
        }
      }
      CUCHECKGOTO(hipStreamBatchMemOp(ceStream, comm->nRanks, waits.data(), 0), ret, fail);
    }
    // Batched doorbell: all peers' + local slot signals stream memop.
    const size_t dstSlotOffsetBytes = (size_t)slot * slotStrideBytes + (size_t)comm->rank * slotChunkBytes;
    const size_t srcChunkOffsetBytes = ch * chunkBytes;
    batchOpsParams.numOps = 0;
    for (int r = 0; r < comm->nRanks; r++) {
      void* dstPtr;
      const uint8_t* srcShard = (const uint8_t*)sendbuff + (r * shardBytes) + srcChunkOffsetBytes;
      if (r == comm->rank) {
        dstPtr = tmpBuf + dstSlotOffsetBytes;
      } else {
        NCCLCHECKGOTO(ncclCePeerLsaPtr(comm, ceColl->ceARTmpWin, dstSlotOffsetBytes, r, &dstPtr), ret, fail);
      }
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcShard;
      batchOpsParams.dsts[batchOpsParams.numOps] = dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = currentChunkBytes;
      batchOpsParams.numOps++;
    }
    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, ceStream, &collArgs), ret, fail);
    if (totalSteps > 1) {
      // Phase 2: write signal for reduce to start after all scatter operations are complete
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) {
          writes[r].writeValue.address = &signalBuffer[slot * comm->nRanks + comm->rank];
        } else {
          writes[r].writeValue.address = basePeerSignalAddr[r];
        }
      }
      CUCHECKGOTO(hipStreamBatchMemOp(ceStream, comm->nRanks, writes.data(), 0), ret, fail);
    }
    if (totalSteps == 1) {
      NCCLCHECKGOTO(ncclMemOpSync(comm, ceStream, &collArgs), ret, fail);
      NCCLCHECKGOTO(ncclCeLaunchPersistentReduce(tmpBuf, outShard, comm->nRanks, baseChunkElems, tailChunkElems,
                                                 chunksPerShard, slotChunkElems, signalBuffer, totalSteps,
                                                 ceColl->d_barrierSync, datatype, op, ceStream, coopLaunch),
                    ret, fail);
    }
  }
  // Phase 3: wait for the reduce kernel before allgather. The kernel clears
  // doorbells only when slots are reused (totalSteps > NUM_SLOTS). That path
  // waits CU_STREAM_WAIT_VALUE_EQ on 0. With one slot per step the kernel
  // deliberately leaves readiness at 1 so every block can advance locally;
  // join the kernel stream onto scatterStream instead, then reset the
  // doorbells after both streams finish at exit.
  if (totalSteps > (size_t)NUM_SLOTS) {
    // startch is chunkPerShard - NUM_SLOTS
    if (startCh < 0) {
      startCh = 0;
    }
    for (int chunkIndex = startCh; chunkIndex < (int)chunksPerShard; chunkIndex++) {
      const int drainSlot = chunkIndex % NUM_SLOTS;
      const size_t slotOffset = (drainSlot * (size_t)comm->nRanks + comm->rank) * sizeof(uint32_t);
      // wait signal[drainSlot] == 0 on all ranks using slotOffset for peers
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) {
          waits[r].waitValue.address = &signalBuffer[drainSlot * comm->nRanks + comm->rank];
        } else {
          NCCLCHECKGOTO(ncclCePeerLsaPtr(comm, ceColl->signalWin, slotOffset, r, &peerSig), ret, fail);
          waits[r].waitValue.address = (uint32_t*)peerSig;
        }
      }
      CUCHECKGOTO(hipStreamBatchMemOp(ceStream, comm->nRanks, waits.data(), 0), ret, fail);
    }
  } else if (totalSteps > 1) {
    CUDACHECKGOTO(cudaEventRecord(ceColl->synceEvent, stream), ret, fail);
    CUDACHECKGOTO(cudaStreamWaitEvent(ceStream, ceColl->synceEvent, 0), ret, fail);
  }
  if (fastPath) {
    // Phase 3: allgather directly into the user's receive window.
    batchOpsParams.numOps = 0;
    myRecvSlot = (uint8_t*)recvbuff + (size_t)comm->rank * shardBytes;
    size_t recvWindowOffset = (size_t)((uint8_t*)recvbuff - (uint8_t*)recvWin->userPtr);
#ifdef ENABLE_FAULT_INJECTION
    if (comm->ceColl.ceFaults & CE_FAULT_LEGACY_RECV_OFFSET) {
      // WARN only: BEFORE needs AllReduce to finish with a corrupted recv window.
      WARN("CE: fault injection: CE_FAULT_LEGACY_RECV_OFFSET omitting recv window base (rank %d)", comm->rank);
      recvWindowOffset = 0;
    }
#endif
    recvSlotOffset = recvWindowOffset + (size_t)comm->rank * shardBytes;

    // The reduce kernel writes the reduced shard straight into recvbuff, so outShard and
    // myRecvSlot alias; copying would be a self-overlapping D2D transfer.
    if (myRecvSlot != outShard) {
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)outShard;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvSlot;
      batchOpsParams.sizes[batchOpsParams.numOps] = shardBytes;
      batchOpsParams.numOps++;
    }
    // copy from outShard to peerRecvBuff
    for (int r = 1; r < comm->nRanks; r++) {
      int targetRank = (comm->rank + r) % comm->nRanks;
      void* peerRecvBuff;
      NCCLCHECKGOTO(ncclCePeerLsaPtr(comm, recvWin, recvSlotOffset, targetRank, &peerRecvBuff), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)outShard;
      batchOpsParams.dsts[batchOpsParams.numOps] = peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = shardBytes;
      batchOpsParams.numOps++;
    }
    batchOpsParams.intraBatchSync = (batchOpsParams.numOps > comm->ceColl.intraBatchSyncFreq &&
                                     chunkBytes * batchOpsParams.numOps >= comm->ceColl.intraBatchSyncMsgThreshold);
    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, ceStream, &collArgs), ret, fail);

    // Cross-rank barrier so each rank knows all peers' allgather writes into its
    // recvbuff are visible before returning to the user.
    NCCLCHECKGOTO(ncclMemOpSync(comm, ceStream, &collArgs), ret, fail);
  } else {
    // Slow path: AllGather each chunk into one staging slot, then copy into user recv.
    for (int ch = 0; ch < (int)chunksPerShard; ch++) {
      const bool isTail = (ch == (int)chunksPerShard - 1) && (tailChunkElems > 0);
      const size_t currentChunkBytes = isTail ? tailChunkElems * eltSize : chunkBytes;
      uint8_t* chunkSrc = outShard + (size_t)ch * chunkBytes;
      struct ncclCeCollArgs agArgs = {};
      agArgs.func = ncclFuncAllGather;
      agArgs.nElts = currentChunkBytes / eltSize;
      agArgs.eltSize = eltSize;
      agArgs.sendBuff = chunkSrc;
      agArgs.recvBuff = tmpBuf;
      agArgs.sendWin = comm->ceColl.ceARTmpWin;
      agArgs.recvWin = comm->ceColl.ceARTmpWin;
      agArgs.collApiEventHandle = collArgs.collApiEventHandle;
      agArgs.ceCollProfHandle = collArgs.ceCollProfHandle;
      NCCLCHECKGOTO(ncclCeAllGather(comm, &agArgs, ceStream), ret, fail);

      for (int r = 0; r < comm->nRanks; r++) {
        CUDACHECKGOTO(cudaMemcpyAsync((uint8_t*)recvbuff + (size_t)r * shardBytes + (size_t)ch * chunkBytes,
                                      tmpBuf + (size_t)r * currentChunkBytes, currentChunkBytes,
                                      cudaMemcpyDeviceToDevice, ceStream),
                      ret, fail);
      }
    }
  }

  if (totalSteps > 1) {
    CUDACHECKGOTO(cudaEventRecord(ceColl->synceEvent, ceStream), ret, fail);
    CUDACHECKGOTO(cudaStreamWaitEvent(stream, ceColl->synceEvent, 0), ret, fail);
    if (totalSteps <= (size_t)NUM_SLOTS) {
      // Clear latched doorbells so the next call cannot see a stale 1.
      CUDACHECKGOTO(cudaMemsetAsync(signalBuffer, 0,
                                    NUM_SLOTS * (size_t)comm->nRanks * sizeof(uint32_t), stream),
                    ret, fail);
    }
  }
exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCeReduceScatter(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                 ncclDataType_t datatype, ncclRedOp_t op, cudaStream_t stream,
                                 struct ncclDevrWindow* recvWin, struct ncclCeCollArgs* profilerArgs) {
  ncclResult_t ret = ncclSuccess;
  // CE ReduceScatter addresses peers by world rank, so reject before launch
  // unless one LSA team spans the comm.
  if (!ncclDevrIsOneLsaTeam(comm)) {
    WARN("CE ReduceScatter requires one LSA team spanning the comm (nRanks %d, nNodes %d)", comm->nRanks, comm->nNodes);
    return ncclInvalidUsage;
  }
  NCCLCHECK(ncclCeEnsureAllReduceStaging(comm));
  if (comm->ceColl.ceARTmpBuf == nullptr) {
    WARN("CE ReduceScatter staging is not available");
    return ncclInvalidUsage;
  }
  struct ncclCeColl* ceColl = &comm->ceColl;

  const size_t eltSize = ncclTypeSize(datatype);
  const size_t totalBytes = count * eltSize * (size_t)comm->nRanks;
  const size_t shardElems = count;
  const size_t shardBytes = shardElems * eltSize;
  // Match the window ncclCeEnsureAllReduceStaging sized from ceArStagingBytes.
  // ncclCeAllReduceMaxChunkBytes() is the compile-time default and overruns the
  // window when RCCL_CE_AR_STAGING_BYTES is smaller.
  const size_t slotChunkBytes =
      ncclCeAllReduceSlotChunkBytes(comm->ceColl.ceArStagingBytes / (size_t)comm->nRanks);
  if (shardElems == 0 || slotChunkBytes < eltSize) {
    WARN("CE ReduceScatter: no valid chunk layout (count=%zu eltSize=%zu nRanks=%d)", count, eltSize, comm->nRanks);
    return ncclInvalidArgument;
  }
  const size_t chunkBytes = ncclCeAllReduceChunkBytes(shardBytes, slotChunkBytes);
  size_t baseChunkElems = chunkBytes / eltSize;
  size_t slotChunkElems = slotChunkBytes / eltSize;
  size_t chunksPerShard = shardElems / baseChunkElems;
  size_t tailChunkElems = shardElems % baseChunkElems;
  if (tailChunkElems != 0) {
    chunksPerShard++;
  }
  size_t totalSteps = chunksPerShard;
  const bool perChunkReduce =
      ncclCeReduceScatterPerChunkReduce(totalSteps, (int)rcclParamCeReducePerChunk());
  const size_t NUM_SLOTS = perChunkReduce ? ceColl->numStagingSlots : (size_t)NCCL_CE_NUM_SLOTS;
  // ceARTmpBuf slots are spaced by slotChunkBytes (<= maxChunkBytes at init);
  // see the layout helpers in ce_coll.h for the offsets derived from it.
  const size_t slotStrideBytes = slotChunkBytes * (size_t)comm->nRanks;
  int startCh = (int)chunksPerShard - (int)NUM_SLOTS;
  std::vector<uint32_t*> basePeerSignalAddr(comm->nRanks);
  INFO(NCCL_COLL,
       "CE ReduceScatter: rank %d totalBytes %zu chunkBytes=%zu baseChunkElems=%zu tailChunkElems=%zu "
       "chunksPerShard=%zu",
       comm->rank, totalBytes, chunkBytes, baseChunkElems, tailChunkElems, chunksPerShard);
  std::vector<hipStreamBatchMemOpParams> waits(comm->nRanks);
  std::vector<hipStreamBatchMemOpParams> writes(comm->nRanks);
  std::vector<hipStreamBatchMemOpParams> readyWaits(comm->nRanks);
  std::vector<hipStreamBatchMemOpParams> clears(comm->nRanks);
  for (int r = 0; r < comm->nRanks; r++) {
    waits[r] = {};
    waits[r].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    waits[r].waitValue.value = 0;
    waits[r].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;

    writes[r] = {};
    writes[r].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    writes[r].writeValue.value = 1;
    writes[r].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;

    readyWaits[r] = {};
    readyWaits[r].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    readyWaits[r].waitValue.value = 1;
    readyWaits[r].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;

    clears[r] = {};
    clears[r].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    clears[r].writeValue.value = 0;
    clears[r].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
  }

  uint8_t* tmpBuf = ceColl->ceARTmpBuf;
  uint8_t* outShard = (uint8_t*)recvbuff;
  uint32_t* signalBuffer = ceColl->signalBuffer;
  void* peerSig = nullptr;
  size_t mySlotOffset = 0;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  struct ncclCeCollArgs collArgs = {};
  const int coopLaunch = rcclParamCeCoopLaunch();
  collArgs.func = ncclFuncReduceScatter;
  collArgs.datatype = datatype;
  collArgs.redOp = op;
  collArgs.nElts = count;
  collArgs.eltSize = eltSize;
  collArgs.sendBuff = (uint8_t*)sendbuff;
  collArgs.recvBuff = (uint8_t*)recvbuff;
  collArgs.recvWin = recvWin;
  if (profilerArgs) {
    collArgs.collApiEventHandle = profilerArgs->collApiEventHandle;
    collArgs.ceCollProfHandle = profilerArgs->ceCollProfHandle;
  }
  cudaStream_t ceStream;
  if (totalSteps > 1) {
    ceStream = ceColl->scatterStream;
  } else {
    ceStream = stream;
  }
  cudaStream_t reduceStream = stream;

  INFO(NCCL_COLL, "CE ReduceScatter: rank %d reducer=%s slots=%zu", comm->rank,
       perChunkReduce ? "per-chunk" : "persistent", NUM_SLOTS);

  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  if (totalSteps > 1) {
    // Pipelined path uses stream for the reduce kernel and scatterStream for scatter.
    // Synchronize them here so scatterStream does not start until prior work on the caller
    // stream has finished (pairs with the synceEvent at exit).
    CUDACHECKGOTO(cudaEventRecord(ceColl->synceEvent, stream), ret, fail);
    CUDACHECKGOTO(cudaStreamWaitEvent(ceStream, ceColl->synceEvent, 0), ret, fail);
  }
  NCCLCHECKGOTO(ncclMemOpSync(comm, ceStream, &collArgs), ret, fail);

  if (totalSteps > 1) {
    if (!perChunkReduce) {
      CUDACHECKGOTO(cudaMemsetAsync(ceColl->d_barrierSync, 0, 2 * sizeof(uint32_t), reduceStream), ret, fail);
      NCCLCHECKGOTO(ncclCeLaunchPersistentReduce(tmpBuf, outShard, comm->nRanks, baseChunkElems, tailChunkElems,
                                                 chunksPerShard, slotChunkElems, signalBuffer, totalSteps,
                                                 ceColl->d_barrierSync, datatype, op, reduceStream, coopLaunch),
                    ret, fail);
    }
  }

  for (int ch = 0; ch < chunksPerShard; ch++) {
    INFO(NCCL_COLL, "CE ReduceScatter: scatter rank %d totalBytes=%zu chunkBytes=%zu ch %d", comm->rank, totalBytes,
         chunkBytes, ch);
    const int slot = (int)(ch % NUM_SLOTS);
    const bool isTail = (ch == chunksPerShard - 1) && (tailChunkElems > 0);
    const size_t currentChunkBytes = isTail ? tailChunkElems * eltSize : chunkBytes;
    const size_t mySignalIndex = ncclCeReduceScatterSignalIndex(slot, comm->rank, comm->nRanks);
    if (totalSteps > 1) {
      mySlotOffset = mySignalIndex * sizeof(uint32_t);
      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank) {
          NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, ceColl->signalWin, mySlotOffset, r, &peerSig), ret, fail);
          basePeerSignalAddr[r] = (uint32_t*)peerSig;
        }
      }
    }
    if (ch >= NUM_SLOTS) {
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) {
          waits[r].waitValue.address = &signalBuffer[mySignalIndex];
        } else {
          waits[r].waitValue.address = basePeerSignalAddr[r];
        }
      }
      CUCHECKGOTO(hipStreamBatchMemOp(ceStream, comm->nRanks, waits.data(), 0), ret, fail);
    }
    const size_t dstSlotOffsetBytes =
      ncclCeReduceScatterDstSlotOffsetBytes(slot, comm->rank, comm->nRanks, slotChunkBytes);
    const size_t chunkOffsetBytes = (size_t)ch * chunkBytes;
    batchOpsParams.numOps = 0;
    for (int r = 0; r < comm->nRanks; r++) {
      void* dstPtr;
      const uint8_t* srcShard =
        (const uint8_t*)sendbuff + ncclCeReduceScatterSrcOffsetBytes(r, shardBytes, ch, chunkBytes);
      if (r == comm->rank) {
        dstPtr = tmpBuf + dstSlotOffsetBytes;
      } else {
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, ceColl->ceARTmpWin, dstSlotOffsetBytes, r, &dstPtr), ret, fail);
      }
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcShard;
      batchOpsParams.dsts[batchOpsParams.numOps] = dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = currentChunkBytes;
      batchOpsParams.numOps++;
    }
    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, ceStream, &collArgs), ret, fail);
    if (totalSteps > 1) {
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) {
          writes[r].writeValue.address = &signalBuffer[mySignalIndex];
        } else {
          writes[r].writeValue.address = basePeerSignalAddr[r];
        }
      }
      CUCHECKGOTO(hipStreamBatchMemOp(ceStream, comm->nRanks, writes.data(), 0), ret, fail);
    }
    if (perChunkReduce) {
      // Gate each finite reducer with stream memory operations so no reducer
      // blocks are resident while SDMA is still staging the chunk.
      for (int r = 0; r < comm->nRanks; r++) {
        uint32_t* localSignal = &signalBuffer[ncclCeReduceScatterSignalIndex(slot, r, comm->nRanks)];
        readyWaits[r].waitValue.address = localSignal;
        clears[r].writeValue.address = localSignal;
      }
      CUCHECKGOTO(hipStreamBatchMemOp(reduceStream, comm->nRanks, readyWaits.data(), 0), ret, fail);

      const size_t currentChunkElems = currentChunkBytes / eltSize;
      const void* chunkIn = tmpBuf + (size_t)slot * slotStrideBytes;
      void* chunkOut = outShard + chunkOffsetBytes;
      NCCLCHECKGOTO(ncclCeLaunchPersistentReduce(chunkIn, chunkOut, comm->nRanks, currentChunkElems, 0, 1,
                                                 slotChunkElems, signalBuffer + slot * comm->nRanks, 1,
                                                 ceColl->d_barrierSync, datatype, op, reduceStream, 0),
                    ret, fail);
      CUCHECKGOTO(hipStreamBatchMemOp(reduceStream, comm->nRanks, clears.data(), 0), ret, fail);
    }
    if (totalSteps == 1) {
      NCCLCHECKGOTO(ncclMemOpSync(comm, ceStream, &collArgs), ret, fail);
      NCCLCHECKGOTO(ncclCeLaunchPersistentReduce(tmpBuf, outShard, comm->nRanks, baseChunkElems, tailChunkElems,
                                                 chunksPerShard, slotChunkElems, signalBuffer, totalSteps,
                                                 ceColl->d_barrierSync, datatype, op, ceStream, coopLaunch),
                    ret, fail);
    }
  }
  if (totalSteps > (size_t)NUM_SLOTS) {
    if (startCh < 0) {
      startCh = 0;
    }
    for (int chunkIndex = startCh; chunkIndex < (int)chunksPerShard; chunkIndex++) {
      const int drainSlot = chunkIndex % NUM_SLOTS;
      const size_t drainSignalIndex = ncclCeReduceScatterSignalIndex(drainSlot, comm->rank, comm->nRanks);
      const size_t slotOffset = drainSignalIndex * sizeof(uint32_t);
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) {
          waits[r].waitValue.address = &signalBuffer[drainSignalIndex];
        } else {
          NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, ceColl->signalWin, slotOffset, r, &peerSig), ret, fail);
          waits[r].waitValue.address = (uint32_t*)peerSig;
        }
      }
      CUCHECKGOTO(hipStreamBatchMemOp(ceStream, comm->nRanks, waits.data(), 0), ret, fail);
    }
  }
  if (totalSteps > 1) {
    // Drain covers totalSteps > NUM_SLOTS. When slots are not reused, join the
    // reducer onto ceStream before the peer-done sync so a second CE collective
    // on an independent user stream cannot race ceARTmpBuf reads.
    if (totalSteps <= (size_t)NUM_SLOTS) {
      CUDACHECKGOTO(cudaEventRecord(ceColl->synceEvent, reduceStream), ret, fail);
      CUDACHECKGOTO(cudaStreamWaitEvent(ceStream, ceColl->synceEvent, 0), ret, fail);
    }
    NCCLCHECKGOTO(ncclMemOpSync(comm, ceStream, &collArgs), ret, fail);
  }

  if (totalSteps > 1) {
    CUDACHECKGOTO(cudaEventRecord(ceColl->synceEvent, ceStream), ret, fail);
    CUDACHECKGOTO(cudaStreamWaitEvent(stream, ceColl->synceEvent, 0), ret, fail);
    if (!perChunkReduce && totalSteps <= (size_t)NUM_SLOTS) {
      // Clear latched doorbells so the next call cannot see a stale 1.
      CUDACHECKGOTO(cudaMemsetAsync(signalBuffer, 0,
                                    NUM_SLOTS * (size_t)comm->nRanks * sizeof(uint32_t), stream),
                    ret, fail);
    }
  }
exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  // Do not memset/host-sync doorbells here: peers may still write them, and
  // synchronizing ceStream can hang if a peer already failed. Leave recovery to
  // communicator abort.
  goto exit;
}

ncclResult_t ncclLaunchCeColl(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  ncclResult_t ret = ncclSuccess;
  cudaStream_t stream = comm->planner.streams->stream;
  struct ncclCeCollArgs* args = plan->ceCollArgs;

  if (ncclCeCollNeedsStaging(args->func) && comm->ceColl.ceARTmpBuf == nullptr) {
    WARN("CE %s launched without its staging buffer, which is set up at group end", ncclFuncToString(args->func));
    return ncclInvalidUsage;
  }

  // Start CE collective profiling
  NCCLCHECKGOTO(ncclProfilerStartCeCollEvent(comm, args, stream), ret, fail);

  // Hierarchical path: inter-node RMA plus intra-node CE. This predicate must
  // match the one ncclHierCeAvailable admitted the task under, otherwise a
  // single-node comm with a reduced LSA team (NCCL_LSA_TEAM_SIZE) would be
  // dispatched here without the RMA prerequisites having been checked. The
  // single-node ncclCe* paths treat every global rank as an LSA rank and fail
  // ncclDevrGetLsaRankPtr once nRanks > lsaSize.
  if (ncclHierCeDispatch(comm)) {
    switch (args->func) {
    case ncclFuncAllGather:
      NCCLCHECKGOTO(ncclHierCeAllGather(comm, plan, stream), ret, fail);
      break;
    case ncclFuncAlltoAll:
      NCCLCHECKGOTO(ncclHierCeAlltoAll(comm, plan, stream), ret, fail);
      break;
    case ncclFuncAlltoAllv:
      NCCLCHECKGOTO(ncclHierCeAlltoAllv(comm, plan, stream), ret, fail);
      break;
    default:
      WARN("Hierarchical CE collective not supported for %s", ncclFuncToString(args->func));
      ret = ncclInvalidUsage;
    }
  } else {
    switch (args->func) {
    case ncclFuncAllGather:
      NCCLCHECKGOTO(ncclCeAllGather(comm, args, stream), ret, fail);
      break;
    case ncclFuncAlltoAll:
      NCCLCHECKGOTO(ncclCeAlltoAll(comm, args, stream), ret, fail);
      break;
    case ncclFuncAlltoAllv:
      NCCLCHECKGOTO(ncclCeAlltoAllv(comm, args, stream), ret, fail);
      break;
    case ncclFuncScatter:
      NCCLCHECKGOTO(ncclCeScatter(comm, args, stream), ret, fail);
      break;
    case ncclFuncGather:
      NCCLCHECKGOTO(ncclCeGather(comm, args, stream), ret, fail);
      break;
    case ncclFuncAllReduce:
      // Pass args->recvWin so ncclCeAllReduce can take the fast path
      // (AG written directly into user recvbuff, no final D2D copy).
      NCCLCHECKGOTO(ncclCeAllReduce(comm, args->sendBuff, args->recvBuff, args->nElts, args->datatype, args->redOp,
                                    stream, args->recvWin, args),
                  ret, fail);
      break;
    case ncclFuncReduceScatter:
      NCCLCHECKGOTO(ncclCeEnsureAllReduceStaging(comm), ret, fail);
      if (comm->ceColl.ceARTmpBuf == NULL) {
        WARN("CE ReduceScatter invoked without staging buffer");
        ret = ncclInvalidUsage;
        break;
      }
      NCCLCHECKGOTO(ncclCeReduceScatter(comm, args->sendBuff, args->recvBuff, args->nElts, args->datatype, args->redOp,
                                        stream, args->recvWin, args),
                      ret, fail);
      break;
    default:
      ret = ncclInvalidUsage;
    }
  }
  // DDA path: results were staged in scratch (args->recvBuff). Copy them back to
  // the user's recv buffer. Copy-back semantics are collective-specific:
  //   AllGather / AlltoAll: every rank holds the full nRanks*chunk result.
  //   Gather:               only the root holds the full nRanks*chunk result.
  //   Scatter:              every rank receives a single chunk at scratch offset 0.
  if (args->useDda && args->ddaUserRecvBuff != NULL) {
    const size_t chunkBytes = args->nElts * args->eltSize;
    const size_t fullBytes = (size_t)comm->nRanks * chunkBytes;
    switch (args->func) {
    case ncclFuncGather:
      if (comm->rank == args->rootRank) {
        CUDACHECKGOTO(cudaMemcpyAsync(args->ddaUserRecvBuff, args->recvBuff /*scratch*/, fullBytes,
                                      cudaMemcpyDeviceToDevice, stream),
                      ret, fail);
      }
      break;
    case ncclFuncScatter:
      CUDACHECKGOTO(cudaMemcpyAsync(args->ddaUserRecvBuff, args->recvBuff /*scratch*/, chunkBytes,
                                    cudaMemcpyDeviceToDevice, stream),
                    ret, fail);
      break;
    default: // AllGather, AlltoAll
      CUDACHECKGOTO(cudaMemcpyAsync(args->ddaUserRecvBuff, args->recvBuff /*scratch*/, fullBytes,
                                    cudaMemcpyDeviceToDevice, stream),
                    ret, fail);
      break;
    }
  }
  // The DDA-scratch path's entry sync moved here, after the copy-back: no rank leaves the call, and so no peer's
  // next call pushes into this rank's scratch, until every rank has copied its result out. Every rank syncs,
  // including the non-root ranks of a Gather that copied nothing. A failed collective skips it, as a failure inside
  // one skips that collective's own syncs.
  if (args->useDda && ret == ncclSuccess) {
    NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);
  }

exit:
  // As ncclLaunchKernel does: CE copies may write peer DDA scratch, so teardown's
  // doneEvent wait and the next launch on another stream must cover them too. Also
  // on failure, since copies queued before the error may still be running.
  if (comm->doneEvent != nullptr) {
    cudaError_t recordErr = cudaEventRecord(comm->doneEvent, stream);
    if (recordErr == cudaSuccess) {
      comm->lastStreamTag = ncclStreamTag(stream);
    } else if (ret == ncclSuccess) {
      WARN("ncclLaunchCeColl: doneEvent record failed (%s)", cudaGetErrorString(recordErr));
      ret = ncclUnhandledCudaError;
    }
  }
  // Stop CE collective profiling - always attempt if started, even on error
  ncclProfilerStopCeCollEvent(comm, args, stream);
  return ret;
fail:
  goto exit;
}

ncclResult_t scheduleCeCollTaskToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  struct ncclKernelPlanner* planner = &comm->planner;
  struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collCeTaskQueue);

  plan->isCeColl = true;
  plan->ceCollArgs = ncclMemoryStackAlloc<struct ncclCeCollArgs>(&comm->memScoped);
  plan->ceCollArgs->rootRank = task->root;
  plan->ceCollArgs->datatype = task->datatype;
  plan->ceCollArgs->nElts = task->count;
  plan->ceCollArgs->eltSize = ncclTypeSize(task->datatype);
  plan->ceCollArgs->sendBuff = (uint8_t*)task->sendbuff;
  plan->ceCollArgs->recvBuff = (uint8_t*)task->recvbuff;
  plan->ceCollArgs->func = task->func;
  plan->ceCollArgs->sendWin = task->sendWin;
  plan->ceCollArgs->recvWin = task->recvWin;
  plan->ceCollArgs->useDda = task->useDda;
  plan->ceCollArgs->allReduceFastPath = task->ceAllReduceFastPath;
  plan->ceCollArgs->ddaPeerBases = task->ddaPeerBases;
  plan->ceCollArgs->ddaUserRecvBuff = task->ddaUserRecvBuff;
  plan->ceCollArgs->ddaCopyBackBytes = task->ddaCopyBackBytes;
  plan->ceCollArgs->redOp = task->opHost;
  plan->ceCollArgs->collApiEventHandle = task->collApiEventHandle;
  plan->ceCollArgs->userTag = task->profilerTag;
  plan->ceCollArgs->sizes = (task->func == ncclFuncAlltoAllv) ? task->sizes : nullptr;

  if (comm->rank == 0) {
    // Same predicate ncclLaunchCeColl dispatches on, so the marker cannot claim
    // a path the launch did not take. AllGather logs its own marker (with the
    // rail algorithm) from ncclHierCeAllGather.
    if (ncclHierCeDispatch(comm)) {
      if (task->func != ncclFuncAllGather)
        INFO(NCCL_TUNING, "%s " RCCL_CE_HIER_SELECTED_TAG ": %ld Bytes -> RMA proxy + CE", ncclFuncToString(task->func),
             task->count * ncclTypeSize(task->datatype));
    } else {
      // Matches the useMCSync predicate in ncclMemOpSync.
      const char* nvlsSync = comm->symkState.hasLsaMultimem ? "; CE synchronization with NVLS" : "";
      INFO(NCCL_TUNING, "%s [Copy Engine]: %ld Bytes -> cudaMemcpy%s", ncclFuncToString(task->func),
           task->count * ncclTypeSize(task->datatype), nvlsSync);
    }
  }

  ncclIntruQueueEnqueue(&planner->planQueue, plan);
  ncclIntruQueueDequeue(&planner->collCeTaskQueue);
  ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, task);

  return ncclSuccess;
}
