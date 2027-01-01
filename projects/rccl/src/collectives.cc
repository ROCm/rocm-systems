/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "bootstrap.h"
#include "collectives.h"
#include "config/collconfig.h"
#include "enqueue.h"
#include "graph/topo.h"
#include "group.h"
#include "nccl.h"
#include "api_trace.h"
#include "nvtx_payload_schemas.h"
#include "device/hierarchical_shuffle.h"
#include "hier_host.h"
#include "algorithms/dda/all_reduce/dda_all_reduce.h"
#include "algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h"
#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"
#include "algorithms/dda/all_gather/dda_all_gather.h"
#include "algorithms/dda/alltoall/dda_alltoall.h"
#include "algorithms/gin/gin_all_gather.h"
#include "algorithms/dda/broadcast/dda_broadcast.h"
#include "algorithms/gin/gin_alltoall.h"
#include "algorithms/gin/gin_all_reduce.h"
#include "sym_kernels.h"
#include "dev_runtime.h"
#include "ce_coll.h"
#include "alltoallv_meta.h"
#include "strongstream.h"
#include "mem_manager.h"

#include <hip/hip_ext.h>

#ifdef ENABLE_ROCSHMEM
#include <rocshmem/rocshmem.hpp>
#endif

#include <vector>

using namespace rccl;

const char* ncclFuncToString(ncclFunc_t fn) {
  switch (fn) {
  case ncclFuncAllGather:
    return "AllGather";
  case ncclFuncAllReduce:
    return "AllReduce";
  case ncclFuncAlltoAll:
    return "AlltoAll";
  case ncclFuncAlltoAllv:
    return "AlltoAllv";
  case ncclFuncBroadcast:
    return "Broadcast";
  case ncclFuncGather:
    return "Gather";
  case ncclFuncRecv:
    return "Recv";
  case ncclFuncReduce:
    return "Reduce";
  case ncclFuncReduceScatter:
    return "ReduceScatter";
  case ncclFuncScatter:
    return "Scatter";
  case ncclFuncSendRecv:
    return "SendRecv";
  case ncclFuncSend:
    return "Send";
  case ncclFuncPutSignal:
    return "PutSignal";
  case ncclFuncSignal:
    return "Signal";
  case ncclFuncWaitSignal:
    return "WaitSignal";
  default:
    return "Invalid";
  }
}

const char* ncclDevRedOpToString(ncclDevRedOp_t op) {
  switch (op) {
  case ncclDevSum:
    return "Sum";
  case ncclDevProd:
    return "Prod";
  case ncclDevMinMax:
    return "MinMax";
  case ncclDevPreMulSum:
    return "PreMulSum";
  case ncclDevSumPostDiv:
    return "SumPostDiv";
  default:
    return "Unknown";
  }
}

const char* ncclDatatypeToString(ncclDataType_t type) {
  switch (type) {
  case ncclInt8:
    return "ncclInt8";
  case ncclInt32:
    return "ncclInt32";
  case ncclUint32:
    return "ncclUint32";
  case ncclInt64:
    return "ncclInt64";
  case ncclUint64:
    return "ncclUint64";
  case ncclFloat16:
    return "ncclFloat16";
  case ncclFloat32:
    return "ncclFloat32";
  case ncclFloat64:
    return "ncclFloat64";
  case ncclBfloat16:
    return "ncclBfloat16";
  case ncclFloat8e4m3:
    return "ncclFloat8e4m3";
  case ncclFloat8e5m2:
    return "ncclFloat8e5m2";
  default:
    return "Unknown";
  }
}

const char* ncclAlgoToString(int algo) {
  switch (algo) {
  case NCCL_ALGO_TREE:
    return "TREE";
  case NCCL_ALGO_RING:
    return "RING";
  case NCCL_ALGO_COLLNET_DIRECT:
    return "COLLNET_DIRECT";
  case NCCL_ALGO_COLLNET_CHAIN:
    return "COLLNET_CHAIN";
  case NCCL_ALGO_NVLS:
    return "NVLS";
  case NCCL_ALGO_NVLS_TREE:
    return "NVLS_TREE";
  case NCCL_ALGO_PAT:
    return "PAT";
  default:
    return "Unknown";
  }
}

const char* ncclProtoToString(int proto) {
  switch (proto) {
  case NCCL_PROTO_LL:
    return "LL";
  case NCCL_PROTO_LL128:
    return "LL128";
  case NCCL_PROTO_SIMPLE:
    return "SIMPLE";
  default:
    return "Unknown";
  }
}

// Steps must match the slice layout that device/{all_gather,all_reduce,reduce_scatter}.h pick from rcclUseOneSlice.
static void rcclRingSimpleSteps(const ncclComm* comm, ncclFunc_t func, int* chunkSteps, int* sliceSteps) {
  int singleNodeSliceSteps;
  switch (func) {
  case ncclFuncAllGather:
    *chunkSteps = ALLGATHER_CHUNKSTEPS;
    *sliceSteps = ALLGATHER_SLICESTEPS;
    singleNodeSliceSteps = ALLGATHER_SLICESTEPS_SINGLE_NODE;
    break;
  case ncclFuncAllReduce:
    *chunkSteps = ALLREDUCE_CHUNKSTEPS;
    *sliceSteps = ALLREDUCE_SLICESTEPS;
    singleNodeSliceSteps = ALLREDUCE_SLICESTEPS_SINGLE_NODE;
    break;
  default:
    *chunkSteps = REDUCESCATTER_CHUNKSTEPS;
    *sliceSteps = REDUCESCATTER_SLICESTEPS;
    singleNodeSliceSteps = REDUCESCATTER_SLICESTEPS_SINGLE_NODE;
    break;
  }
  // A null comm keeps the defaults so ncclEnqueueCheck can report it.
  if (comm == nullptr || !comm->rcclUseOneSlice) return;
  if (IsArchMatch(comm->archName, "gfx950")) {
    *chunkSteps = 1;
    *sliceSteps = 1;
  } else {
    *sliceSteps = singleNodeSliceSteps;
  }
}

static inline ncclResult_t ncclAllGatherConfigImpl(const void* sendbuff, void* recvbuff, size_t sendcount,
                                                   ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream,
                                                   const ncclCollConfig_t* config) {
  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncAllGather, &chunkSteps, &sliceSteps);
  // clang-format off
  struct ncclInfo info = {ncclFuncAllGather, "AllGather",
                          sendbuff, recvbuff, sendcount, datatype, ncclSum, 0, comm, stream, /* Args */
                          chunkSteps, sliceSteps};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAllGather, const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
         ncclComm_t comm, cudaStream_t stream);

// Direct AllGather: posts Send/Recv to every peer (including self) for every
// rank using the same iteration order on all ranks. Mirrors the AlltoAll
// scheduling path so that, when RCCL_P2P_BATCH_ENABLE=1, all ranks emit the
// same sequence of (sendRank, recvRank) rounds and therefore the same fused
// ncclDevWorkBatch composition.
//
// We deliberately keep this minimal:
//   - No (rank + r) % nRanks rotation: all ranks visit peers in order 0..N-1.
//   - Send/recv to self is posted, and the device kernel handles
//     isCopy = (sendRank == self) as a local memcpy (see device/sendrecv.h).
//     The one exception is an in-place pair with P2P batching off, which the
//     scheduler would drop anyway; taskAppend skips that pair up front.
//   - Posting is delegated to taskAppend() via a single ncclEnqueueCheck
//     call. taskAppend() then loops once and calls p2pTaskAppend directly,
//     the same way ncclAlltoAll does, avoiding the per-peer ncclSend/ncclRecv
//     overhead (ArgsCheck, Recorder, profiler events, group start/end
//     internal) that previously made cross-rank batch composition fragile at
//     scale.
static ncclResult_t rcclDirectAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                                        ncclComm_t comm, cudaStream_t stream) {
  struct ncclInfo info = {
    ncclFuncAllGather,    "AllGather",          sendbuff, recvbuff, sendcount, datatype, ncclSum, 0, comm, stream,
    ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS, nullptr
  };
  info.useDirect = true;
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAllGatherConfig, const void* sendbuff, void* recvbuff, size_t sendcount,
         ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclAllGatherConfig(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                                 ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  // Just pass the size of one message and not the total bytes sent/received.
  NVTX3_FUNC_WITH_PARAMS(AllGatherConfig, NcclNvtxParamsAllGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, sendcount * ncclTypeSize(datatype)));
  return ncclAllGatherConfigImpl(sendbuff, recvbuff, sendcount, datatype, comm, stream, config);
}

static inline ncclResult_t ncclAlltoAllConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                  ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream,
                                                  const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncAlltoAll, "AlltoAll",
                          sendbuff, recvbuff, count, datatype, ncclSum, 0, comm, stream, /* Args */
                          ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

// rcclDdaEnabled() is now in rccl_wrap.cc (declared in rccl_common.h)

// Decides whether ncclAllReduce_impl takes the DDA path for this call. Kept as a small named helper
// (rather than an inline expression) so the dispatch decision is reachable from host unit tests.
// DDA and CE 2-shot are now both candidates in rcclCandSearch; the preferred-backend mask and probe
// order arbitrate between them. This helper gates DDA entry on symk eligibility and rcclDdaEnabled
// only -- CE yield logic is no longer needed here.
bool rcclAllReduceShouldTakeDdaPath(const ncclComm* comm, size_t count, ncclDataType_t datatype, bool symEligible,
                                    bool query) {
  const size_t msgBytes = count * ncclTypeSize(datatype);
  const bool result = !symEligible &&
                      rcclDdaEnabled(comm, msgBytes, rcclDdaEntryThreshold(comm, ncclFuncAllReduce));
  if (!result && !query) {
    if (symEligible)
      INFO(NCCL_TUNING, "AR DDA disqualified: symk eligible");
    else if (!rcclParamDdaEnable())
      INFO(NCCL_TUNING, "AR DDA disqualified: RCCL_DDA_ENABLE=0");
    else
      INFO(NCCL_TUNING, "AR DDA disqualified: msgBytes=%zu > entryThreshold=%zu",
           msgBytes, rcclDdaEntryThreshold(comm, ncclFuncAllReduce));
  }
  return result;
}

// Addon backends (DDA / CE 2-shot / GIN-SDMA) return from the collective impl
// without ncclEnqueueCheck, which is where NCCL_CHECK_MODE pointer checks, the
// suspend-while-collective guard and the revoked-comm rejection live. Divert those
// calls through enqueue so the guards still fire; debug-mode collectives then use
// the native/CE path.
bool ncclCommIsSuspended(ncclComm* comm) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if (comm == nullptr || comm->memManager == nullptr) return false;
  return ncclIntruQueueEmpty(&comm->resumeTaskQueue) &&
         (!ncclIntruQueueEmpty(&comm->suspendTaskQueue) ||
          __atomic_load_n(&comm->memManager->released, __ATOMIC_ACQUIRE));
#else
  (void)comm;
  return false;
#endif
}

bool rcclCollectiveMustUseEnqueuePath(ncclComm* comm) {
  if (comm == nullptr) return true;
  if (comm->checkMode != ncclCheckModeDefault) return true;
  if (ncclCommIsSuspended(comm)) return true;
  if (__atomic_load_n(&comm->revokedFlag, __ATOMIC_ACQUIRE)) return true;
  return false;
}

bool rcclCollectiveEnqueueWillPlan(ncclComm* comm) {
  return comm != nullptr && rcclCollectiveMustUseEnqueuePath(comm) &&
         !ncclCommIsSuspended(comm) && !__atomic_load_n(&comm->revokedFlag, __ATOMIC_ACQUIRE);
}

bool rcclAlltoAllShouldTakeDdaPath(const ncclComm* comm, size_t totalBytes, bool ceAlltoAllAllowed) {
  // AlltoAll has no symmetric kernel, so DDA must yield here or registered-window
  // CE never dispatches. Full contract is on the declaration in rccl_common.h.
  return !ceAlltoAllAllowed && rcclDdaEnabled(comm, totalBytes, rcclDdaEntryThreshold(comm, ncclFuncAlltoAll));
}

// Check if symmetric kernels is requested for this collective.
// Win variant: caller has already looked up both windows (avoids redundant ncclDevrFindWindow calls).
bool isSymmetricKernelRequestedWin(ncclComm* comm, ncclFunc_t coll, int symkOp, ncclDataType_t datatype,
                                   size_t nElts, ncclDevrWindow* sendWin, ncclDevrWindow* recvWin) {
  if (comm == nullptr || !comm->symmetricSupport) return false;
  if (ncclSymkInitOnce(comm) != ncclSuccess) return false;
  if (!ncclSymkAvailable(comm, coll, symkOp, datatype, nElts)) return false;
  return sendWin != nullptr && recvWin != nullptr && (sendWin->winFlags & NCCL_WIN_COLL_SYMMETRIC) &&
         (recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC);
}

// Cross-rank agreement belongs in ncclMakeSymmetricTaskList at launch:
// doing it here deadlocks ncclGroupStart because ranks enqueue one at a time.
// Callers that report from a single rank must leave agreeAcrossRanks false
// (the default) so they do not bootstrapAllGather alone.
bool isSymmetricKernelRequested(ncclComm* comm, ncclFunc_t coll, int symkOp, ncclDataType_t datatype, size_t nElts,
                                const void* sendbuff, void* recvbuff, bool agreeAcrossRanks) {
  if (comm == nullptr) return false;
  struct ncclDevrWindow* sendWin = nullptr;
  struct ncclDevrWindow* recvWin = nullptr;
  ncclDevrFindWindow(comm, sendbuff, &sendWin);
  ncclDevrFindWindow(comm, recvbuff, &recvWin);
  bool local = isSymmetricKernelRequestedWin(comm, coll, symkOp, datatype, nElts, sendWin, recvWin);
  if (!agreeAcrossRanks || comm->nRanks < 2 || comm->bootstrap == nullptr) return local;

  // Every rank that opted into agreement must enter the allgather, including
  // ranks with symmetricSupport off (local is already false). Returning here
  // would leave peers blocked in bootstrapAllGather.
  std::vector<uint8_t> flags((size_t)comm->nRanks, 0);
  flags[(size_t)comm->rank] = local ? 1 : 0;
  if (bootstrapAllGather(comm->bootstrap, flags.data(), sizeof(uint8_t)) != ncclSuccess) return false;
  for (int r = 0; r < comm->nRanks; r++) {
    if (flags[(size_t)r] == 0) return false;
  }
  return true;
}

static inline int hierarchicalShuffleNumBlocks(size_t totalBytes) {
  if (totalBytes <= (size_t)64 * 1024) return 8;
  if (totalBytes <= (size_t)16 * 1024 * 1024) return 16;
  return 32;
}

static ncclResult_t ncclHierarchicalAllGather_Impl(const void* sendbuff, void* recvbuff, size_t sendcount,
                                                   ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream) {
  if (sendcount == 0) return ncclSuccess;
  ncclComm* intraComm = comm->hierarchicalIntraComm;
  ncclComm* interComm = comm->hierarchicalInterComm;
  int localRanks = intraComm->nRanks; // Ranks per node
  int nNodes = interComm->nRanks; // Number of nodes
  size_t typeSize = ncclTypeSize(datatype);

  void* tempBuffer = comm->hierarchicalTempBuffer;
  const void* interSendBuff = sendbuff;
  size_t rankOffset = sendcount * typeSize;
  if (sendbuff == ((char*)recvbuff) + comm->rank * rankOffset) {
    CUDACHECK(hipMemcpyAsync(tempBuffer, sendbuff, rankOffset, hipMemcpyDeviceToDevice, stream));
    interSendBuff = tempBuffer;
  }

  // Step 1: Inter-node AllGather
  size_t interMsgSize = sendcount * nNodes * typeSize;
  if (nNodes <= 16 && rcclUseAllGatherDirect(interComm, interMsgSize)) {
    NCCLCHECK(rcclDirectAllGather(interSendBuff, recvbuff, sendcount, datatype, interComm, stream));
  } else {
    struct ncclInfo infoInterAG = {ncclFuncAllGather,
                                   "HierarchicalAllGather-Inter",
                                   interSendBuff,
                                   recvbuff,
                                   sendcount,
                                   datatype,
                                   ncclSum,
                                   0,
                                   interComm,
                                   stream,
                                   ALLGATHER_CHUNKSTEPS,
                                   ALLGATHER_SLICESTEPS,
                                   nullptr};
    NCCLCHECK(ncclEnqueueCheck(&infoInterAG));
  }

  // Step 2: Intra-node AllGather
  size_t intraSendCount = sendcount * nNodes;
  size_t intraMsgSize = intraSendCount * typeSize * localRanks;
  if (rcclUseAllGatherDirect(intraComm, intraMsgSize)) {
    // Use direct allgather
    NCCLCHECK(rcclDirectAllGather(recvbuff, tempBuffer, intraSendCount, datatype, intraComm, stream));
  } else {
    int intraChunkSteps, intraSliceSteps;
    rcclRingSimpleSteps(intraComm, ncclFuncAllGather, &intraChunkSteps, &intraSliceSteps);
    struct ncclInfo infoIntraAG = {ncclFuncAllGather,
                                   "HierarchicalAllGather-Intra",
                                   recvbuff,
                                   tempBuffer,
                                   intraSendCount,
                                   datatype,
                                   ncclSum,
                                   0,
                                   intraComm,
                                   stream,
                                   intraChunkSteps,
                                   intraSliceSteps,
                                   nullptr};
    NCCLCHECK(ncclEnqueueCheck(&infoIntraAG));
  }

  // Step 3: Shuffle tempBuffer (local-rank-major) -> recvbuff (node-major).
  size_t totalAGBytes = (size_t)nNodes * localRanks * rankOffset;
  int numBlocks = hierarchicalShuffleNumBlocks(totalAGBytes);
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  hipExtLaunchKernelGGL(hierarchicalShuffle, numBlocks, HIERARCHICAL_SHUFFLE_THREADS, 0, stream, /*startEvent=*/nullptr,
                        stopEvent, /*flags=*/0, (const char*)tempBuffer, (char*)recvbuff, rankOffset, nNodes,
                        localRanks);
  CUDACHECK(hipGetLastError());

  return ncclSuccess;
}

ncclResult_t ncclAllGather_impl(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                                ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(AllGather, NcclNvtxParamsAllGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, sendcount * ncclTypeSize(datatype), datatype));
  NCCLCHECK(ncclEnqueueCommCheck(comm, "AllGather"));
  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncAllGather, &chunkSteps, &sliceSteps);
  struct ncclInfo info = {ncclFuncAllGather, "AllGather", sendbuff, recvbuff, sendcount,
                          datatype,          ncclSum,     0,        comm,     stream, /* Args */
                          chunkSteps,        sliceSteps,  nullptr};
  int nRanks, rank;
  NCCLCHECK(ncclCommCount(comm, &nRanks));
  NCCLCHECK(ncclCommUserRank(comm, &rank));
  size_t msgSize = sendcount * ncclTypeSize(datatype) * nRanks;

  NCCLCHECK(Recorder::instance().record(rrAllGather, info));

  // Select the implementation once, in one place (rccl_wrap.cc). The returned
  // decision drives dispatch here (DDA / Direct / Hier return early) and is
  // carried into taskAppend() via info so the CE-vs-kernel choice and
  // graph-capture state are never recomputed. The same function backs
  // rcclGetCollImplInfo so rccl-tests attributes numbers to the backend that
  // actually ran.
  struct rcclCollDecision decision;
  NCCLCHECK(rcclSelectAllGather(comm, sendbuff, recvbuff, sendcount, datatype, stream, /*query=*/false,
                                /*graphCapturingHint=*/false, &decision));
  info.decision = decision;
  info.decisionValid = true;

  if (rcclCollectiveMustUseEnqueuePath(comm) && !rcclEnqueueSetupNeedsSwitch(decision.algo)) {
    return ncclEnqueueCheck(&info);
  }

  // Name the addon only after the check-mode divert. Logging first would claim
  // DDA / hier / GIN for a call that ncclEnqueueCheck is about to run instead.
  if (comm->rank == 0 && decision.algo >= NCCL_NUM_ALGORITHMS) {
    const char* an = nullptr;
    rcclGetAlgoName(decision.algo, &an);
    INFO(NCCL_COLL, "AllGather impl selected: algo %s", an ? an : "?");
  }

  switch (decision.algo) {
  case RCCL_DDA_FABRIC_LL:
    INFO(NCCL_COLL,
         "AllGather: taking DDA fabric LL path: nRanks=%d nNodes=%d sendcount=%zu datatype=%d totalBytes=%zu",
         comm->nRanks, comm->nNodes, sendcount, (int)datatype, msgSize);
    return rcclAddonLaunch(info, [&] {
      return ncclAllGatherDdaFabricLL(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
  case RCCL_DDA_FABRIC_LL128:
    INFO(NCCL_COLL,
         "AllGather: taking DDA fabric LL128 path: nRanks=%d nNodes=%d sendcount=%zu datatype=%d totalBytes=%zu",
         comm->nRanks, comm->nNodes, sendcount, (int)datatype, msgSize);
    return rcclAddonLaunch(info, [&] {
      return ncclAllGatherDdaFabricLL128(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
  case RCCL_DDA_FABRIC_VMM:
    INFO(NCCL_COLL, "AllGather: taking DDA fabric (VMM) path: nRanks=%d nNodes=%d sendcount=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, sendcount, (int)datatype, sendcount * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclAllGatherDdaFabric(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
  case RCCL_DDA_FABRIC_HIER:
    INFO(NCCL_COLL,
         "AllGather: taking DDA fabric hierarchical path: nRanks=%d nNodes=%d sendcount=%zu datatype=%d "
         "totalBytes=%zu",
         comm->nRanks, comm->nNodes, sendcount, (int)datatype, msgSize);
    return rcclAddonLaunch(info, [&] {
      return ncclAllGatherDdaFabricHier(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
  case RCCL_DDA_IPC:
    return rcclAddonLaunch(info, [&] {
      return ncclAllGatherDdaIpc(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
  case RCCL_HIERARCHICAL_ALLGATHER:
    return rcclAddonLaunch<false>(info, [&] {
      return ncclHierarchicalAllGather_Impl(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
#if defined(ENABLE_ROCSHMEM_GIN)
  case RCCL_AG_GIN_SDMA:
    INFO(NCCL_COLL, "AllGather: taking GIN-SDMA path: nRanks=%d count=%zu datatype=%d bytes=%zu inPlace=%d",
         comm->nRanks, sendcount, (int)datatype, sendcount * ncclTypeSize(datatype),
         sendbuff == (const char*)recvbuff + comm->rank * sendcount * ncclTypeSize(datatype) ? 1 : 0);
    return rcclAddonLaunch(info, [&] {
      return ncclAllGatherGinSdma(sendbuff, recvbuff, sendcount, datatype, comm, stream);
    });
#endif
  case RCCL_DIRECT_ALLGATHER:
    INFO(NCCL_TUNING,
         "RCCL DIRECT ALLGATHER count = %zu, msgSize = %zu, comm = %p, stream = %p, rank = %d, sendbuff = %p, recvbuff "
         "= %p",
         sendcount, msgSize, comm, stream, rank, sendbuff, recvbuff);
    if (sendcount == 0) return ncclSuccess;
    // Mark the info so taskAppend posts this as A2A-style per-peer Send/Recv
    // P2P tasks (no peer rotation).
    info.useDirect = true;
    return ncclEnqueueCheck(&info);
  case RCCL_CE_REGISTERED:
  case RCCL_CE_SCRATCH:
    // CE dispatch happens in taskAppend(); just enqueue.
    return ncclEnqueueCheck(&info);
  default:
    // RCCL_SYMMETRIC / native kernel algorithms go through the standard enqueue
    // path; taskAppend() honors info->decision.
    return ncclEnqueueCheck(&info);
  }
}

RCCL_PARAM(AlltoAllPivotEnable, "ALL_TO_ALL_PIVOT_ENABLE", 0);

NCCL_API(ncclResult_t, ncclAlltoAll, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclAlltoAll_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                               ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(AlltoAll, NcclNvtxParamsAlltoAll,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), datatype));

  NCCLCHECK(ncclEnqueueCommCheck(comm, "AlltoAll"));
  NCCLCHECK(Recorder::instance().record(rrAllToAll, sendbuff, recvbuff, count, datatype, comm, stream));

  struct rcclCollDecision decision;
  NCCLCHECK(rcclSelectAlltoAll(comm, sendbuff, recvbuff, count, datatype, stream, /*query=*/false,
                               /*graphCapturingHint=*/false, &decision));

  struct ncclInfo info = {
    ncclFuncAlltoAll, "AlltoAll", sendbuff, recvbuff, count, datatype, ncclSum, 0, comm, stream,
    ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS
  };
  info.decision = decision;
  info.decisionValid = true;
  if (rcclCollectiveMustUseEnqueuePath(comm) && !rcclEnqueueSetupNeedsSwitch(decision.algo)) {
    return ncclEnqueueCheck(&info);
  }

  // Name the addon only after the check-mode divert. DDA launchers also log
  // grid/block at launch.
  if (comm->rank == 0 && decision.algo >= NCCL_NUM_ALGORITHMS) {
    const char* an = nullptr;
    rcclGetAlgoName(decision.algo, &an);
    INFO(NCCL_COLL, "AlltoAll impl selected: algo %s", an ? an : "?");
  }

  switch (decision.algo) {
    case RCCL_A2A_PIVOT: {
      struct ncclInfo pivotInfo = {ncclFuncAlltoAllPivot, "AlltoAllPivot",
                              sendbuff, recvbuff, count, datatype, ncclSum, 0, comm, stream,
                              ALLTOALL_PIVOT_CHUNKSTEPS, ALLTOALL_PIVOT_SLICESTEPS, nullptr};
      return ncclEnqueueCheck(&pivotInfo);
    }
#ifdef ENABLE_ROCSHMEM
    case RCCL_A2A_GDA: {
      struct ncclInfo gdaInfo = {ncclFuncAlltoAllGda, "AlltoAllGda",
                              sendbuff, recvbuff, count, datatype, ncclSum, 0, comm, stream,
                              ALLTOALL_PIVOT_CHUNKSTEPS, ALLTOALL_PIVOT_SLICESTEPS, nullptr};
      return ncclEnqueueCheck(&gdaInfo);
    }
#endif
#if defined(ENABLE_ROCSHMEM_GIN)
    case RCCL_A2A_GIN_SDMA:
      INFO(NCCL_COLL, "AllToAll: taking GIN-SDMA path: nRanks=%d count=%zu datatype=%d bytes=%zu inPlace=%d",
           comm->nRanks, count, (int)datatype, count * ncclTypeSize(datatype), sendbuff == recvbuff ? 1 : 0);
      return rcclAddonLaunch(info, [&] {
        return ncclAllToAllGinSdma(sendbuff, recvbuff, count, datatype, comm, stream);
      });
#endif
    case RCCL_DDA_FABRIC_LL:
      return rcclAddonLaunch(info, [&] {
        return ncclAllToAllDdaFabricLL(sendbuff, recvbuff, count, datatype, comm, stream);
      });
    case RCCL_DDA_FABRIC_LL128:
      return rcclAddonLaunch(info, [&] {
        return ncclAllToAllDdaFabricLL128(sendbuff, recvbuff, count, datatype, comm, stream);
      });
    case RCCL_DDA_FABRIC_VMM:
      return rcclAddonLaunch(info, [&] {
        return ncclAllToAllDdaFabric(sendbuff, recvbuff, count, datatype, comm, stream);
      });
    case RCCL_DDA_IPC:
      return rcclAddonLaunch(info, [&] {
        return ncclAllToAllDdaIpc(sendbuff, recvbuff, count, datatype, comm, stream);
      });
    case RCCL_CE_REGISTERED:
    case RCCL_CE_SCRATCH:
    case RCCL_DIRECT_ALLTOALL:
    default:
      break;
  }

  // CE and Direct (per-peer Send/Recv) share this enqueue; taskAppend honors
  // info.decision instead of re-selecting.
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAlltoAllConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclAlltoAllConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(AlltoAllConfig, NcclNvtxParamsAlltoAll,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype)));
  return ncclAlltoAllConfigImpl(sendbuff, recvbuff, count, datatype, comm, stream, config);
}

static inline ncclResult_t ncclAllReduceConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                   ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                                   cudaStream_t stream, const ncclCollConfig_t* config) {
  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncAllReduce, &chunkSteps, &sliceSteps);
  // clang-format off
  struct ncclInfo info = {ncclFuncAllReduce, "AllReduce",
                          sendbuff, recvbuff, count, datatype, op, 0, comm, stream, /* Args */
                          chunkSteps, sliceSteps};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAlltoAllv, const void* sendbuff, const size_t sendcounts[], const size_t sdispls[],
         void* recvbuff, const size_t recvcounts[], const size_t rdispls[], ncclDataType_t datatype, ncclComm_t comm,
         hipStream_t stream);
ncclResult_t ncclAlltoAllv_impl(const void* sendbuff, const size_t sendcounts[], const size_t sdispls[], void* recvbuff,
                                const size_t recvcounts[], const size_t rdispls[], ncclDataType_t datatype,
                                ncclComm_t comm, hipStream_t stream) {
  // Every rank reads all four arrays, so a NULL array is a caller error. The NVTX payload reads sendcounts and
  // recvcounts before the NULL check below, so it is guarded too.
  NVTX3_FUNC_WITH_PARAMS(AlltoAllv, NcclNvtxParamsAlltoAllv,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0,
                                       (comm && sendcounts) ? sendcounts[comm->rank] * ncclTypeSize(datatype) : 0,
                                       (comm && recvcounts) ? recvcounts[comm->rank] * ncclTypeSize(datatype) : 0,
                                       datatype));

  NCCLCHECK(ncclEnqueueCommCheck(comm, "AlltoAllv"));
  if (sendcounts == nullptr || sdispls == nullptr || recvcounts == nullptr || rdispls == nullptr) {
    WARN("AlltoAllv : sendcounts, sdispls, recvcounts and rdispls must not be NULL");
    return ncclGroupErrCheck(ncclInvalidArgument);
  }
  NCCLCHECK(Recorder::instance().record(rrAllToAllv, sendbuff, recvbuff, 0, datatype, comm, stream, -1, sendcounts,
                                        sdispls, recvcounts, rdispls));

  int nRanks, rank;
  NCCLCHECK(ncclCommCount(comm, &nRanks));
  NCCLCHECK(ncclCommUserRank(comm, &rank));

  std::vector<size_t> sdispls1(nRanks);
  std::vector<size_t> rdispls1(nRanks);
  std::vector<size_t> sendcounts1(nRanks);
  std::vector<size_t> recvcounts1(nRanks);

  std::vector<size_t> sizes(4 * nRanks); // [sendSizes, sendDispls, recvSizes, recvDispls] (bytes).
  std::vector<size_t> gatheredSizes(4 * nRanks * nRanks);

  for (int i = 0; i < nRanks; i++) {
    sdispls1[i] = sdispls[i] * ncclTypeSize(datatype);
    rdispls1[i] = rdispls[i] * ncclTypeSize(datatype);
    sendcounts1[i] = sendcounts[i] * ncclTypeSize(datatype);
    recvcounts1[i] = recvcounts[i] * ncclTypeSize(datatype);
    sizes[i] = sendcounts1[i];
    sizes[nRanks + i] = sdispls1[i];
    sizes[2 * nRanks + i] = recvcounts1[i];
    sizes[3 * nRanks + i] = rdispls1[i];
  }
#ifdef ENABLE_ROCSHMEM

  size_t count = sdispls1[nRanks - 1] + sendcounts1[nRanks - 1];

  if (comm->enableRocshmem && comm->nNodes > 1 && (comm->nRanks / comm->nNodes == 8)) {
    INFO(
      NCCL_INIT,
      "GDA alltoallv is supported for up to 128MB message size; Use ROCSHMEM_HEAP_SIZE=3GB for GDA support till 512MB");
    count = count / ncclTypeSize(datatype);

    // use CU for copy-in/copy-out for small <= 128KB sizes
    // TODO: the threshold could be different for different number of nodes
    if ((count * ncclTypeSize(datatype)) > 131072) {
      void* dest = (char*)comm->sourceRshmem + comm->symId * comm->bufThreshold;
      CUDACHECK(hipMemcpyAsync(dest, sendbuff, count * ncclTypeSize(datatype), hipMemcpyDeviceToDevice, stream));
    }
    struct ncclInfo info = {ncclFuncAlltoAllvGda,
                            "AlltoAllvGda",
                            sendbuff,
                            recvbuff,
                            count,
                            datatype,
                            ncclSum,
                            0,
                            comm,
                            stream,
                            ALLTOALL_PIVOT_CHUNKSTEPS,
                            ALLTOALL_PIVOT_SLICESTEPS,
                            nullptr};
#ifdef ENABLE_ROCSHMEM
    info.sizes = sizes.data();
#endif

    ncclResult_t ret = ncclEnqueueCheck(&info);

    if (ret == ncclSuccess && ((count * ncclTypeSize(datatype)) > 131072)) {
      void* src = (char*)comm->destRshmem + comm->symId * comm->bufThreshold;
      CUDACHECK(hipMemcpyAsync(recvbuff, src, count * ncclTypeSize(datatype), hipMemcpyDeviceToDevice, stream));
      comm->symId = (comm->symId + 1) % comm->numSymBuf;
    }
    return ret;
  }
#endif
  struct ncclDevrWindow* sendWin = nullptr;
  struct ncclDevrWindow* recvWin = nullptr;
  NCCLCHECK(ncclDevrFindWindow(comm, sendbuff, &sendWin));
  NCCLCHECK(ncclDevrFindWindow(comm, recvbuff, &recvWin));
  ncclSymRegType_t winRegType;
  NCCLCHECK(ncclGetSymRegType(sendWin, recvWin, &winRegType));
  bool hasSysmemSegment = ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin);
  struct ncclCudaGraph ceGraph;
  NCCLCHECK(ncclCudaGetCapturingGraph(&ceGraph, stream, comm->config.graphUsageMode));
  bool ceCapturing = ncclCudaGraphValid(ceGraph);

  // CE / hierarchical CE AlltoAllv: gather size metadata, then enqueue CE plan.
  // Single-node -> ncclCeAlltoAllv; multi-node hier -> ncclHierCeAlltoAllv at launch.
  const bool ceElig =
    ncclCeAlltoAllvEligible(comm, datatype, winRegType, hasSysmemSegment, ceCapturing);
  const bool hierElig =
    ncclHierCeAlltoAllvEligible(comm, datatype, winRegType, sendWin, recvWin, hasSysmemSegment, ceCapturing);
  if ((ceElig || hierElig) && comm->allRanksBlocking) {
    const size_t nLocal = 4 * (size_t)nRanks;
    const size_t nGather = nLocal * (size_t)nRanks;
    // First call allocates. Doing it here, rather than at init, keeps the
    // 32 * nRanks^2 byte reservation off communicators that never AlltoAllv.
    // ncclMemAlloc uses cudaGetDevice(). Init used to run only after the
    // runtime had selected comm->cudaDev, so select it here and put it back.
    if (comm->localSizes == nullptr || comm->gatheredSizes == nullptr) {
      int savedDev = -1;
      CUDACHECK(cudaGetDevice(&savedDev));
      CUDACHECK(cudaSetDevice(comm->cudaDev));
      ncclResult_t allocResult = ncclSuccess;
      if (comm->localSizes == nullptr) {
        allocResult = ncclMemAlloc(&comm->localSizes, nLocal * sizeof(size_t));
      }
      if (allocResult == ncclSuccess && comm->gatheredSizes == nullptr) {
        allocResult = ncclMemAlloc(&comm->gatheredSizes, nGather * sizeof(size_t));
      }
      CUDACHECK(cudaSetDevice(savedDev));
      NCCLCHECK(allocResult);
    }

    CUDACHECK(cudaMemcpyAsync(comm->localSizes, sizes.data(), nLocal * sizeof(size_t), cudaMemcpyHostToDevice, stream));
    ncclResult_t result = ncclGroupStart();
    if (result != ncclSuccess) return result;
    for (int peer = 0; peer < nRanks; peer++) {
      void* recvPtr = (void*)((char*)comm->gatheredSizes + (size_t)peer * nLocal * sizeof(size_t));
      result = ncclSend(comm->localSizes, nLocal, ncclUint64, peer, comm, stream);
      if (result != ncclSuccess) break;
      result = ncclRecv(recvPtr, nLocal, ncclUint64, peer, comm, stream);
      if (result != ncclSuccess) break;
    }
    ncclGroupErrCheck(result);
    ncclResult_t endResult = ncclGroupEnd();
    if (result == ncclSuccess) result = endResult;
    if (result != ncclSuccess) return result;
    // The CE and hier CE planners walk this matrix on the host (global maxSend,
    // per-peer chunk counts, RMA put offsets, wait signal counts). The device
    // copy cannot feed that plan. The exchange is on the user's stream, so the
    // synchronize is what makes the host matrix visible before enqueue.
    CUDACHECK(cudaMemcpyAsync(gatheredSizes.data(), comm->gatheredSizes, nGather * sizeof(size_t),
                              cudaMemcpyDeviceToHost, stream));
    CUDACHECK(cudaStreamSynchronize(stream));

    struct ncclInfo info = {
      ncclFuncAlltoAllv,   "AlltoAllv",         sendbuff, recvbuff, 0, datatype, ncclSum, 0, comm, stream,
      ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS, nullptr
    };
    info.sizes = gatheredSizes.data();

    return ncclEnqueueCheck(&info);
  } else {
    Recorder& recorder = Recorder::instance();
    const bool wasSkipped = recorder.isSkipped();
    recorder.skip(true);
    ncclResult_t result = ncclGroupStart();
    if (result == ncclSuccess) {
      for (int peer = 0; peer < nRanks; peer++) {
        result = ncclSend(((char*)sendbuff) + sdispls[peer] * ncclTypeSize(datatype), sendcounts[peer], datatype,
                          peer, comm, stream);
        if (result != ncclSuccess) break;
        result = ncclRecv(((char*)recvbuff) + rdispls[peer] * ncclTypeSize(datatype), recvcounts[peer], datatype,
                          peer, comm, stream);
        if (result != ncclSuccess) break;
      }
      ncclGroupErrCheck(result);
      ncclResult_t endResult = ncclGroupEnd();
      if (result == ncclSuccess) result = endResult;
    }
    recorder.skip(wasSkipped);
    return result;
  }
}

NCCL_API(ncclResult_t, ncclAllReduce, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclAllReduce_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(AllReduce, NcclNvtxParamsAllReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), op, datatype));

  // Slice steps and implementation selection read comm, so reject a NULL or revoked comm first.
  NCCLCHECK(ncclEnqueueCommCheck(comm, "AllReduce"));

  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncAllReduce, &chunkSteps, &sliceSteps);

  struct ncclInfo info = {ncclFuncAllReduce, "AllReduce", sendbuff, recvbuff, count,
                          datatype,          op,          0,        comm,     stream, /* Args */
                          chunkSteps,        sliceSteps,  nullptr};

  NCCLCHECK(Recorder::instance().record(rrAllReduce, info));

  // Select the implementation once, in one place (rccl_wrap.cc). The returned
  // decision drives dispatch here (GIN / CE 2-shot / DDA return early) and is carried
  // into taskAppend() via info so the CE-vs-kernel choice and graph-capture state
  // are never recomputed. rcclSelectAllReduce() also performs the CE graph-latch
  // tick, matching the previous inline behavior. The same function backs the
  // reporting path (rcclGetCollImplInfo) so rccl-tests attributes numbers to the
  // backend that actually ran.
  struct rcclCollDecision decision;
  NCCLCHECK(rcclSelectAllReduce(comm, sendbuff, recvbuff, count, datatype, op, stream, /*query=*/false,
                                /*graphCapturingHint=*/false, &decision));
  info.decision = decision;
  info.decisionValid = true;

  if (rcclCollectiveMustUseEnqueuePath(comm) && !rcclEnqueueSetupNeedsSwitch(decision.algo)) {
    return ncclEnqueueCheck(&info);
  }

  // Name the addon only after the check-mode divert.
  if (comm->rank == 0 && decision.algo >= NCCL_NUM_ALGORITHMS) {
    const char* an = nullptr;
    rcclGetAlgoName(decision.algo, &an);
    INFO(NCCL_COLL, "AllReduce impl selected: algo %s", an ? an : "?");
  }

  switch (decision.algo) {
#if defined(ENABLE_ROCSHMEM_GIN)
  case RCCL_GIN_SDMA:
    INFO(NCCL_COLL, "AllReduce: taking GIN SDMA path: nRanks=%d count=%zu bytes=%zu", comm->nRanks, count,
         count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclAllReduceGinSdma(sendbuff, recvbuff, count, datatype, op, comm, stream);
    });
#endif
  case RCCL_CE_2SHOT: {
    if (count == 0) return ncclSuccess;
    INFO(NCCL_COLL, "CE 2-shot AllReduce: count=%zu datatype=%d op=%d rank=%d/%d", count, (int)datatype, (int)op,
         comm->rank, comm->nRanks);
    // This path bypasses ncclLaunchCeColl, so start the CeColl event here instead.
    struct ncclCeCollArgs ceArgs = {};
    ceArgs.func = ncclFuncAllReduce;
    ceArgs.datatype = datatype;
    ceArgs.redOp = op;
    ceArgs.nElts = count;
    ceArgs.eltSize = ncclTypeSize(datatype);
    ceArgs.sendBuff = (uint8_t*)sendbuff;
    ceArgs.recvBuff = (uint8_t*)recvbuff;
    // No CollApi parent: this path returns before ncclEnqueueCheck, so the
    // thread-local handle still names a previous collective.
    NCCLCHECK(ncclProfilerStartCeCollEvent(comm, &ceArgs, stream));
    ncclResult_t ceRet = rcclAddonLaunch<false>(info, [&] {
      return ncclCeAllReduce(comm, sendbuff, recvbuff, count, datatype, op, stream, nullptr, &ceArgs);
    });
    ncclProfilerStopCeCollEvent(comm, &ceArgs, stream);
    return ceRet;
  }
  case RCCL_DIRECT_A2A:
    // The sum kernel and copies that use directA2aScratch follow the internal P2P launch, which is the last to
    // record doneEvent. The one-shot sum kernel carries it as its stop event and the epilogue records it after the
    // two-shot copies; the prologue orders the two-shot path's leading copy into scratch after the previous launch
    // on another stream. No profiler events: the internal send/recv raise their own, and the implicit group would
    // defer them past the sum kernel.
    return rcclAddonLaunch<false>(info, [&] {
      return rcclDirectA2aAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
    });
  case RCCL_DDA_FABRIC_LL:
    INFO(NCCL_COLL, "AllReduce: taking DDA fabric LL path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclAllReduceDdaFabricLL(sendbuff, recvbuff, count, datatype, op, comm, stream, info.decision.ddaCap);
    });
  case RCCL_DDA_FABRIC_LL128:
    INFO(NCCL_COLL, "AllReduce: taking DDA fabric LL128 path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclAllReduceDdaFabricLL128(sendbuff, recvbuff, count, datatype, op, comm, stream,
                                         info.decision.ddaCap);
    });
  case RCCL_DDA_FABRIC_VMM:
    INFO(NCCL_COLL, "AllReduce: taking DDA fabric (VMM) path: nRanks=%d nNodes=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, count, (int)datatype, count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclAllReduceDdaFabric(sendbuff, recvbuff, count, datatype, op, comm, stream, info.decision.ddaCap);
    });
  case RCCL_DDA_IPC:
    return rcclAddonLaunch(info, [&] {
      return ncclAllReduceDdaIpc(sendbuff, recvbuff, count, datatype, op, comm, stream);
    });
  case RCCL_HOST_HIER_ALLREDUCE:
    return rcclAddonLaunch<false>(info, [&] {
      return rcclHostHierAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
    });
  default:
    // RCCL_SYMMETRIC / RCCL_CE_REGISTERED / native kernel algorithms all go
    // through the standard enqueue path; taskAppend() honors info->decision.
    return ncclEnqueueCheck(&info);
  }
}

ncclResult_t ncclAllReduceWithBias_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                        ncclRedOp_t op, ncclComm* comm, cudaStream_t stream, const void* acc) {
  NVTX3_FUNC_WITH_PARAMS(AllReduce, NcclNvtxParamsAllReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), op, datatype));

  NCCLCHECK(ncclEnqueueCommCheck(comm, "AllReduceWithBias"));
  if (acc == nullptr) {
    WARN("ncclAllReduceWithBias : acc cannot be nullptr");
    return ncclInvalidArgument;
  }

  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncAllReduce, &chunkSteps, &sliceSteps);

  struct ncclInfo info = {ncclFuncAllReduce, "AllReduce", sendbuff, recvbuff, count,
                          datatype,          op,          0,        comm,     stream, /* Args */
                          chunkSteps,        sliceSteps,  acc};

  NCCLCHECK(Recorder::instance().record(rrAllReduceWithBias, info));

  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAllReduceConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclAllReduceConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                 ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(AllReduceConfig, NcclNvtxParamsAllReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), op));
  return ncclAllReduceConfigImpl(sendbuff, recvbuff, count, datatype, op, comm, stream, config);
}

static inline ncclResult_t ncclBroadcastConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                   ncclDataType_t datatype, int root, ncclComm_t comm,
                                                   cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncBroadcast, "Broadcast",
                          sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
                          BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclBroadcast, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream);
ncclResult_t ncclBroadcast_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                                ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Broadcast, NcclNvtxParamsBroadcast,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, datatype));

  NCCLCHECK(ncclEnqueueCommCheck(comm, "Broadcast"));

  struct ncclInfo info = {ncclFuncBroadcast,
                          "Broadcast",
                          sendbuff,
                          recvbuff,
                          count,
                          datatype,
                          ncclSum,
                          root,
                          comm,
                          stream, /* Args */
                          BROADCAST_CHUNKSTEPS,
                          BROADCAST_SLICESTEPS,
                          nullptr};

  NCCLCHECK(Recorder::instance().record(rrBroadcast, info));

  if (rcclCollectiveMustUseEnqueuePath(comm)) {
    return ncclEnqueueCheck(&info);
  }
  struct rcclCollDecision decision;
  NCCLCHECK(rcclSelectBroadcast(comm, count, datatype, root, /*query=*/false, &decision));
  info.decision = decision;
  info.decisionValid = true;

  // Non-DDA decisions enqueue unchanged (info.decisionValid = false, so info.decision is ignored).
  if (decision.algo < NCCL_NUM_ALGORITHMS) {
    info.decisionValid = false;
    return ncclEnqueueCheck(&info);
  }

  if (comm->rank == 0) {
    const char* an = nullptr;
    rcclGetAlgoName(decision.algo, &an);
    INFO(NCCL_COLL, "Broadcast impl selected: algo %s", an ? an : "?");
  }

  switch (decision.algo) {
  case RCCL_DDA_IPC:
    INFO(NCCL_COLL, "Broadcast: taking DDA IPC Simple path: nRanks=%d root=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, root, count, (int)datatype, count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclBroadcastDdaIpc(sendbuff, recvbuff, count, datatype, root, comm, stream);
    });
  case RCCL_DDA_FABRIC_LL:
    INFO(NCCL_COLL, "Broadcast: taking DDA LL path: nRanks=%d root=%d count=%zu datatype=%d bytes=%zu", comm->nRanks,
         root, count, (int)datatype, count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclBroadcastDdaFabricLL(sendbuff, recvbuff, count, datatype, root, comm, stream);
    });
  case RCCL_DDA_FABRIC_LL128:
    INFO(NCCL_COLL, "Broadcast: taking DDA LL128 path: nRanks=%d root=%d count=%zu datatype=%d bytes=%zu",
         comm->nRanks, root, count, (int)datatype, count * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclBroadcastDdaFabricLL128(sendbuff, recvbuff, count, datatype, root, comm, stream);
    });
  default:
    // See above, 'if (decision.algo < NCCL_NUM_ALGORITHMS)'
    info.decisionValid = false;
    return ncclEnqueueCheck(&info);
  }
}

NCCL_API(ncclResult_t, ncclBroadcastConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclBroadcastConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                                 ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(BroadcastConfig, NcclNvtxParamsBroadcast,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclBroadcastConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
}
/* Deprecated original "in place" function, similar to MPI */
NCCL_API(ncclResult_t, ncclBcast, void* buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclBcast(void* buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                       cudaStream_t stream) {
  NCCLCHECK(Recorder::instance().record(rrBcast, buff, buff, count, datatype, comm, stream, root));
  return ncclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

static inline ncclResult_t ncclGatherConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                ncclDataType_t datatype, int root, ncclComm_t comm, cudaStream_t stream,
                                                const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncGather, "Gather",
                          sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
                          GATHER_CHUNKSTEPS, GATHER_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclGather, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclGather_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                             ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Gather, NcclNvtxParamsGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));

  NCCLCHECK(Recorder::instance().record(rrGather, sendbuff, recvbuff, count, datatype, comm, stream, root));

  struct ncclInfo info = {ncclFuncGather,    "Gather",         sendbuff, recvbuff, count,
                          datatype,          ncclSum,          root,     comm,     stream, /* Args */
                          GATHER_CHUNKSTEPS, GATHER_SLICESTEPS};
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclGatherConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclGatherConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                              ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(GatherConfig, NcclNvtxParamsGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclGatherConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
}

static inline ncclResult_t ncclReduceConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                ncclDataType_t datatype, ncclRedOp_t op, int root, ncclComm_t comm,
                                                cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncReduce, "Reduce",
                          sendbuff, recvbuff, count, datatype, op, root, comm, stream, /* Args */
                          REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclReduce, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream);
ncclResult_t ncclReduce_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                             ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Reduce, NcclNvtxParamsReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, op, datatype));

  struct ncclInfo info = {
    ncclFuncReduce,    "Reduce",          sendbuff, recvbuff, count, datatype, op, root, comm, stream, /* Args */
    REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS, nullptr
  };

  NCCLCHECK(Recorder::instance().record(rrReduce, info));

  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclReduceConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclReduceConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                              ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream,
                              const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(ReduceConfig, NcclNvtxParamsReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, op));
  return ncclReduceConfigImpl(sendbuff, recvbuff, count, datatype, op, root, comm, stream, config);
}

static inline ncclResult_t ncclReduceScatterConfigImpl(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                       ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                                       cudaStream_t stream, const ncclCollConfig_t* config) {
  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncReduceScatter, &chunkSteps, &sliceSteps);
  // clang-format off
  struct ncclInfo info = {ncclFuncReduceScatter, "ReduceScatter",
                          sendbuff, recvbuff, recvcount, datatype, op, 0, comm, stream, /* Args */
                          chunkSteps, sliceSteps};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

// Direct ReduceScatter: two-phase pipeline
//   Phase 1: stage every peer's slice into comm->tempBuff via a single
//            useDirect=true ncclEnqueueCheck. taskAppend fans this out into
//            per-peer Send/Recv P2P tasks.
//   Phase 2: dispatch the local reduce kernel via a second
//            ncclEnqueueCheck under enableDirectReduceScatter=1. The kernel
//            reads all N peer slices from tempBuff and writes the reduced
//            result to recvbuff.
static ncclResult_t rcclDirectReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount,
                                            ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                            cudaStream_t stream, int chunkSteps, int sliceSteps) {
  if (recvcount == 0) return ncclSuccess;
  void* tempbuff = comm->tempBuff;

  ncclResult_t ret = ncclSuccess;

  struct ncclInfo infoP2P = {ncclFuncReduceScatter,
                             "ReduceScatter",
                             sendbuff,
                             tempbuff,
                             recvcount,
                             datatype,
                             op,
                             0,
                             comm,
                             stream,
                             chunkSteps,
                             sliceSteps,
                             nullptr};
  infoP2P.useDirect = true;

  struct ncclInfo info = {ncclFuncReduceScatter,
                          "ReduceScatter",
                          sendbuff,
                          recvbuff,
                          recvcount,
                          datatype,
                          op,
                          0,
                          comm,
                          stream,
                          chunkSteps,
                          sliceSteps,
                          nullptr};

  comm->enableDirectReduceScatter = 1;
  NCCLCHECKGOTO(ncclEnqueueCheck(&infoP2P), ret, cleanup);
  NCCLCHECKGOTO(ncclEnqueueCheck(&info), ret, cleanup);

cleanup:
  comm->enableDirectReduceScatter = 0;
  return ret;
}

static ncclResult_t ncclHierarchicalReduceScatter_Impl(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                       ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                                       cudaStream_t stream) {
  if (recvcount == 0) return ncclSuccess;
  ncclComm* intraComm = comm->hierarchicalIntraComm;
  ncclComm* interComm = comm->hierarchicalInterComm;
  int localRanks = intraComm->nRanks;
  int nNodes = interComm->nRanks;
  size_t typeSize = ncclTypeSize(datatype);
  size_t rankOffset = recvcount * typeSize;

  void* tempBuf = comm->hierarchicalTempBuffer;
  size_t intraOutCount = recvcount * nNodes; // per-rank intra-RS output
  void* intraOut = (char*)tempBuf + (size_t)intraComm->rank * intraOutCount * typeSize;

  // Step 1: Pre-shuffle sendbuff (node-major) -> tempBuf (local-rank-major).
  size_t totalBytes = (size_t)nNodes * localRanks * rankOffset;
  int numBlocks = hierarchicalShuffleNumBlocks(totalBytes);
  hierarchicalShuffle<<<numBlocks, HIERARCHICAL_SHUFFLE_THREADS, 0, stream>>>((const char*)sendbuff, (char*)tempBuf,
                                                                              rankOffset, localRanks, nNodes);
  CUDACHECK(hipGetLastError());

  // Step 2: Intra-node ReduceScatter, in-place inside tempBuf.
  int intraChunkSteps, intraSliceSteps;
  rcclRingSimpleSteps(intraComm, ncclFuncReduceScatter, &intraChunkSteps, &intraSliceSteps);
  struct ncclInfo infoIntraRS = {ncclFuncReduceScatter,
                                 "HierarchicalReduceScatter-Intra",
                                 tempBuf,
                                 intraOut,
                                 intraOutCount,
                                 datatype,
                                 op,
                                 0,
                                 intraComm,
                                 stream,
                                 intraChunkSteps,
                                 intraSliceSteps,
                                 nullptr};
  NCCLCHECK(ncclEnqueueCheck(&infoIntraRS));

  // Step 3: Inter-node ReduceScatter intraOut -> recvbuff, the last GPU work. Its kernel carries the parent's
  // doneEvent as stop event. The parent's stream-change wait covers interComm, which only runs inside hierarchical
  // collectives, so interComm->doneEvent is recorded once, on first use, not per call. A non-blocking inter comm
  // keeps its own doneEvent: NCCL_COMM_BLOCKING=0 is reapplied to the split child, so its first launch can run on
  // the group thread and race a swap, and that launch can return ncclInProgress.
  size_t interMsgSize = recvcount * typeSize * (size_t)nNodes;
  const hipEvent_t parentStop = interComm->config.blocking ? comm->addonStopEvent : nullptr;
  const hipEvent_t interDone = interComm->doneEvent;
  const bool primeInterDone = parentStop != nullptr && interComm->lastStreamTag == 0;
  if (parentStop != nullptr) interComm->doneEvent = parentStop;

  ncclResult_t interRes;
  if (rcclUseReduceScatterDirect(interComm, interMsgSize)) {
    interRes = rcclDirectReduceScatter(intraOut, recvbuff, recvcount, datatype, op, interComm, stream,
                                       REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS);
  } else {
    struct ncclInfo infoInterRS = {ncclFuncReduceScatter,
                                   "HierarchicalReduceScatter-Inter",
                                   intraOut,
                                   recvbuff,
                                   recvcount,
                                   datatype,
                                   op,
                                   0,
                                   interComm,
                                   stream,
                                   REDUCESCATTER_CHUNKSTEPS,
                                   REDUCESCATTER_SLICESTEPS,
                                   nullptr};
    interRes = ncclEnqueueCheck(&infoInterRS);
  }

  if (parentStop != nullptr) interComm->doneEvent = interDone;
  // ncclInProgress is the non-blocking group's "launched" result, not a failure. NCCLCHECK ignores
  // it, and the AllGather path then returns success so the epilogue records the parent doneEvent.
  // A non-blocking inter comm never takes that event, so returning ncclInProgress here would make
  // the epilogue skip the record.
  if (interRes != ncclSuccess && interRes != ncclInProgress) {
    // The launch may already have published lastStreamTag. Leave a recorded
    // inter event behind so a later stream change does not wait on one that
    // was never recorded. The parent stop event stays offered; the epilogue
    // records it only when this call returns success.
    if (primeInterDone) (void)hipEventRecord(interDone, stream);
    return interRes;
  }
  if (primeInterDone) CUDACHECK(hipEventRecord(interDone, stream));
  if (parentStop != nullptr) (void)rcclTakeAddonStopEvent(comm);

  return ncclSuccess;
}

// [RCCL] fp8 Sum/Avg ReduceScatter in float (AICOMRCCL-4020). The fp8 ring rounds every partial sum to fp8, so the
// result drifts from the true sum as the rank count grows, and fp8 avg prescales small inputs to zero. Here every
// output is summed in float, divided by nRanks once for avg, and rounded to fp8 once. That is the correctly rounded
// result whenever the float sums are exact: always for e4m3 up to 64 ranks; for e5m2, whose values span more than
// float's 24 bits, a sum mixing very large and very small terms can land one fp8 step off near a rounding tie.
// rcclSelectReduceScatter only picks this where the fp8 ring would otherwise run, at comm->fp8RsWidenMinRanks ranks
// or more (RCCL_FP8_RS_WIDEN_MIN_RANKS, agreed at init; 0, the default, turns it off).
//
// Two ways to get there, with the same arithmetic. Which one runs depends only on the topology and the process layout,
// decided at init, so every rank picks the same:
// - Two-level (rcclFp8TwoLevelReduceScatter), when every node has the same number of ranks and every rank is its own
//   process (rcclFp8RsWidenTwoLevelAllowed: its send/recv connections are made on first use). Inside a node the ranks
//   exchange fp8; only one float partial per node crosses between nodes, (nNodes - 1) * 4 bytes per element and rank.
//   It is pure send/recv, so NCCL_ALGO does not apply to it.
// - Flat (rest of rcclFp8WidenedReduceScatter) otherwise: widen every slice to float, run a float ReduceScatter
//   (whose algorithm the native tuning picks, honoring NCCL_ALGO), narrow. The wire carries float, 4x the bytes of
//   the fp8 ring.
//
// Both run inside one addon launch (rcclAddonLaunch<false, true>), like the hierarchical collectives: the launch waits
// for the previous collective when the stream changes, and records the communicator's doneEvent after the last kernel,
// so a collective on another stream cannot overtake them. Their p2p and float collectives go straight to the native
// enqueue on this communicator, so they are logged, counted and profiled as such; a nested addon launch would reset
// the state this one holds.
//
// Work runs in column chunks so the scratch stays bounded: chunk k covers elements [o, o+c) of every rank's slice.
// In-place (recvbuff = sendbuff + rank*recvcount) is safe because chunk k is written to [o, o+c) of this rank's slice
// only after every read of those columns. The chunk size depends only on values agreed at init
// (comm->fp8RsWidenScratchMax), the topology and the call, so every rank issues the same operations.
//
// The scratch is a persistent communicator buffer (rcclFp8RsWidenScratch in init.cc), like tempBuff and
// hierarchicalTempBuffer, so the path needs no memory pool and adds no allocation to a captured graph. An opted-in
// communicator allocates it at init, and a rank that cannot turns the path off on every rank there, so a call finds it
// in place and no rank fails alone inside a call while its peers wait.

static ncclResult_t rcclFp8EnqueueP2p(ncclFunc_t func, void* buff, size_t count, ncclDataType_t type, int peer,
                                      ncclComm* comm, cudaStream_t stream) {
  // As ncclSend_impl/ncclRecv_impl build it: p2p carries its buffer in recvbuff and the peer in root.
  struct ncclInfo info = {};
  info.coll = func;
  info.opName = func == ncclFuncSend ? "Send" : "Recv";
  info.recvbuff = buff;
  info.count = count;
  info.datatype = type;
  info.op = ncclSum;
  info.root = peer;
  info.comm = comm;
  info.stream = stream;
  info.chunkSteps = 1;
  info.sliceSteps = 1;
  return ncclEnqueueCheck(&info);
}

// Two-level path, for nNodes nodes of localRanks ranks each:
//   1. Every rank sends each local peer, as fp8, its slices for the ranks that share that peer's local index (grouped
//      p2p inside the node). Its own share is a local copy.
//   2. The node's localRanks fp8 slices are summed in float: partial[node][c], this node's sum for rank
//      (node, localRank).
//   3. partial[node] goes to rank (node, localRank) (grouped p2p between nodes, float).
//   4. The nNodes float partials are summed in node order, divided by nRanks for avg, and narrowed to fp8 once.
// Bytes on the network per rank: recvcount * (nNodes - 1) * 4.
static ncclResult_t rcclFp8TwoLevelReduceScatter(struct ncclInfo& outer) {
  ncclComm* comm = outer.comm;
  const size_t recvcount = outer.count;
  const size_t L = (size_t)comm->localRanks;
  const size_t N = (size_t)comm->nNodes;
  const int myNode = comm->node;
  const int myLocal = comm->localRank;
  // fp8 slices [L][N][c] + float partial [N][c] + float received partials [N][c].
  const size_t perElem = L * N + 2 * N * sizeof(float);
  const size_t chunk = std::min(recvcount, std::max<size_t>(comm->fp8RsWidenScratchMax / perElem, 1));
  // A divide, not a multiply by a rounded 1/nRanks: float division is correctly rounded, so an exact average that is
  // an fp8 rounding tie stays a tie.
  const float divisor = outer.op == ncclAvg ? (float)comm->nRanks : 1.0f;
  auto rankOf = [&](size_t node, size_t local) { return comm->nodeRanks[node].localRankToRank[local]; };

  return rcclAddonLaunch</*ProfilerEvents=*/false, /*ForceDoneEventOrdering=*/true>(outer, [&]() -> ncclResult_t {
    cudaStream_t stream = outer.stream;
    float* scratch = nullptr;
    NCCLCHECK(rcclFp8RsWidenScratch(comm, chunk * perElem, &scratch));
    float* partial = scratch;
    float* peerPartial = scratch + N * chunk;
    char* slices = (char*)(scratch + 2 * N * chunk);
    const char* send = (const char*)outer.sendbuff;
    // Software pipeline: one group launch carries chunk i's stage 1 (xGMI) and chunk i-1's stage 3 (network), so
    // the two links run at the same time. Stream order keeps the single buffers safe: stage 4 of chunk i-1 reads
    // partial/peerPartial before stage 2 of chunk i overwrites partial, and the next group overwrites peerPartial.
    size_t prevO = 0, prevC = 0;
    bool havePrev = false;
    for (size_t o = 0;; o += chunk) {
      const bool haveCur = o < recvcount;
      if (!haveCur && !havePrev) break;
      const size_t c = haveCur ? std::min(chunk, recvcount - o) : 0;
      // Stage 1 (own share): slices[myLocal][n] = this rank's data for rank (n, myLocal).
      if (haveCur) {
        for (size_t n = 0; n < N; n++) {
          CUDACHECK(cudaMemcpyAsync(slices + ((size_t)myLocal * N + n) * c, send + (rankOf(n, myLocal) * recvcount + o),
                                    c, cudaMemcpyDeviceToDevice, stream));
        }
      }
      if ((haveCur && L > 1) || (havePrev && N > 1)) {
        NCCLCHECK(ncclGroupStartInternal());
        ncclResult_t res = ncclSuccess;
        // Stage 1 of chunk i: fp8 slices inside the node. slices[l][n] holds rank (n, myLocal)'s data from local l.
        for (size_t l = 0; haveCur && l < L && res == ncclSuccess; l++) {
          if ((int)l == myLocal) continue;
          const int peer = rankOf(myNode, l);
          for (size_t n = 0; n < N && res == ncclSuccess; n++) {
            res = rcclFp8EnqueueP2p(ncclFuncSend, (void*)(send + rankOf(n, l) * recvcount + o), c, ncclUint8, peer,
                                    comm, stream);
            if (res == ncclSuccess)
              res = rcclFp8EnqueueP2p(ncclFuncRecv, slices + (l * N + n) * c, c, ncclUint8, peer, comm, stream);
          }
        }
        // Stage 3 of chunk i-1: float node partials among the ranks that share this local index.
        for (size_t n = 0; havePrev && n < N && res == ncclSuccess; n++) {
          if ((int)n == myNode) continue;
          const int peer = rankOf(n, myLocal);
          res = rcclFp8EnqueueP2p(ncclFuncSend, partial + n * prevC, prevC, ncclFloat32, peer, comm, stream);
          if (res == ncclSuccess)
            res = rcclFp8EnqueueP2p(ncclFuncRecv, peerPartial + n * prevC, prevC, ncclFloat32, peer, comm, stream);
        }
        ncclGroupErrCheck(res);
        NCCLCHECK(ncclGroupEndInternal());
        NCCLCHECK(res);
      }
      // Stage 4 of chunk i-1: sum the N node partials in node order, divide for avg, narrow once.
      if (havePrev) {
        NCCLCHECK(rcclLaunchFp8SumNarrow((char*)outer.recvbuff + prevO, peerPartial, partial + (size_t)myNode * prevC,
                                         (size_t)myNode, N, prevC, divisor, outer.datatype, stream));
      }
      // Stage 2 of chunk i: sum the node's L slices in float; partial[n] is node myNode's sum for rank (n, myLocal).
      if (haveCur) NCCLCHECK(rcclLaunchFp8SumSlices(partial, slices, L, N * c, outer.datatype, stream));
      prevO = o;
      prevC = c;
      havePrev = haveCur;
    }
    return ncclSuccess;
  });
}

static ncclResult_t rcclFp8WidenedReduceScatter(struct ncclInfo& outer) {
  ncclComm* comm = outer.comm;
  const size_t recvcount = outer.count;
  if (recvcount == 0) return ncclSuccess;
  // Decided at init, the same on every rank (rcclFp8RsWidenTwoLevelAllowed).
  const bool twoLevel = comm->fp8RsWidenTwoLevel && comm->nodeRanks != nullptr;
  INFO(NCCL_COLL, "ReduceScatter: fp8 widened to float (%s): recvcount=%zu type=%s op=%s nRanks=%d nNodes=%d",
       twoLevel ? "two-level" : "flat", recvcount, outer.datatype == ncclFloat8e5m2 ? "e5m2" : "e4m3",
       outer.op == ncclAvg ? "avg" : "sum", comm->nRanks, comm->nNodes);
  if (twoLevel) return rcclFp8TwoLevelReduceScatter(outer);
  const size_t nRanks = (size_t)comm->nRanks;
  const size_t eltBytes = ncclTypeSize(outer.datatype);
  const size_t perElem = sizeof(float) * (nRanks + 1);
  const size_t chunk = std::min(recvcount, std::max<size_t>(comm->fp8RsWidenScratchMax / perElem, 1));
  // Avg runs as a float Sum and is divided once at the narrow, like the two-level path, so both round the same way
  // (a float ncclAvg would prescale every input).
  const float divisor = outer.op == ncclAvg ? (float)comm->nRanks : 1.0f;

  // ProfilerEvents=false, as for the hierarchical addons: the float collective goes through ncclEnqueueCheck and
  // emits its own profiler events. With true, the launch would also open an internal group, which would defer that
  // enqueue past the narrow kernel. ForceDoneEventOrdering=true: the scratch is shared by every call on this
  // communicator, so a call on another stream must wait for this one's narrow kernel even when
  // RCCL_ADDON_DONE_EVENT_ORDERING=0, as the native fp8 ring always did.
  return rcclAddonLaunch</*ProfilerEvents=*/false, /*ForceDoneEventOrdering=*/true>(outer, [&]() -> ncclResult_t {
    cudaStream_t stream = outer.stream;
    float* scratch = nullptr;
    NCCLCHECK(rcclFp8RsWidenScratch(comm, chunk * perElem, &scratch));
    float* floatSend = scratch;
    float* floatRecv = scratch + chunk * nRanks;
    for (size_t o = 0; o < recvcount; o += chunk) {
      const size_t c = std::min(chunk, recvcount - o);
      NCCLCHECK(rcclLaunchFp8Widen(floatSend, (const char*)outer.sendbuff + o * eltBytes, recvcount, nRanks, c,
                                   outer.datatype, stream));
      // The same collective on float data. The decision only keeps taskAppend from extracting the symmetric kernel;
      // the native path picks the algorithm and protocol itself, honoring NCCL_ALGO.
      struct ncclInfo floatInfo = outer;
      floatInfo.sendbuff = floatSend;
      floatInfo.recvbuff = floatRecv;
      floatInfo.count = c;
      floatInfo.datatype = ncclFloat32;
      floatInfo.op = ncclSum;
      floatInfo.decision = rcclCollDecision{};
      floatInfo.decision.algo = NCCL_ALGO_RING;
      floatInfo.decisionValid = true;
      NCCLCHECK(ncclEnqueueCheck(&floatInfo));
      NCCLCHECK(rcclLaunchFp8Narrow((char*)outer.recvbuff + o * eltBytes, floatRecv, c, divisor, outer.datatype,
                                    stream));
    }
    return ncclSuccess;
  });
}

NCCL_API(ncclResult_t, ncclReduceScatter, const void* sendbuff, void* recvbuff, size_t recvcount,
         ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclReduceScatter_impl(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                    ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(ReduceScatter, NcclNvtxParamsReduceScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, recvcount * ncclTypeSize(datatype), op, datatype));
  NCCLCHECK(ncclEnqueueCommCheck(comm, "ReduceScatter"));
  int chunkSteps, sliceSteps;
  rcclRingSimpleSteps(comm, ncclFuncReduceScatter, &chunkSteps, &sliceSteps);

  struct ncclInfo info = {ncclFuncReduceScatter,
                          "ReduceScatter",
                          sendbuff,
                          recvbuff,
                          recvcount,
                          datatype,
                          op,
                          0,
                          comm,
                          stream, /* Args */
                          chunkSteps,
                          sliceSteps,
                          nullptr};

  int nRanks;
  NCCLCHECK(ncclCommCount(comm, &nRanks));
  size_t msgSize = recvcount * ncclTypeSize(datatype) * nRanks;

  NCCLCHECK(Recorder::instance().record(rrReduceScatter, info));

  // Reset value forcing direct reduce scatter algorithm
  comm->enableDirectReduceScatter = 0;

  // Select once in rccl_wrap.cc; the same function backs rcclGetCollImplInfo.
  // Carry the decision into taskAppend() so RCCL_SYMMETRIC vs ring is not
  // re-derived (NCCL_ALGO=Ring must not still extract the symmetric kernel).
  // Tick the shared CE graph latch before selection so CE ReduceScatter sees capture.
  bool ceCapturing = false;
  {
    struct ncclCudaGraph ceGraph;
    NCCLCHECK(ncclCudaGetCapturingGraph(&ceGraph, stream, comm->config.graphUsageMode));
    ceCapturing = ncclCudaGraphValid(ceGraph);
    rcclCeAllReduceGraphLatchTick(comm, ceCapturing);
  }
  struct rcclCollDecision decision;
  NCCLCHECK(rcclSelectReduceScatter(comm, sendbuff, recvbuff, recvcount, datatype, op, /*query=*/false, &decision));
  decision.ceCapturing = ceCapturing;
  info.decision = decision;
  info.decisionValid = true;

  if (rcclCollectiveMustUseEnqueuePath(comm) && !rcclEnqueueSetupNeedsSwitch(decision.algo)) {
    return ncclEnqueueCheck(&info);
  }

  // Name the addon only after the check-mode divert.
  if (comm->rank == 0 && decision.algo >= NCCL_NUM_ALGORITHMS) {
    const char* an = nullptr;
    rcclGetAlgoName(decision.algo, &an);
    INFO(NCCL_COLL, "ReduceScatter impl selected: algo %s", an ? an : "?");
  }

  switch (decision.algo) {
  case RCCL_CE_2SHOT: {
    if (recvcount == 0) return ncclSuccess;
    INFO(NCCL_COLL, "CE ReduceScatter: recvcount=%zu datatype=%d op=%d rank=%d/%d", recvcount, (int)datatype, (int)op,
         comm->rank, comm->nRanks);
    // This path bypasses ncclLaunchCeColl, so start the CeColl event here instead.
    struct ncclCeCollArgs ceArgs = {};
    ceArgs.func = ncclFuncReduceScatter;
    ceArgs.datatype = datatype;
    ceArgs.redOp = op;
    ceArgs.nElts = recvcount;
    ceArgs.eltSize = ncclTypeSize(datatype);
    ceArgs.sendBuff = (uint8_t*)sendbuff;
    ceArgs.recvBuff = (uint8_t*)recvbuff;
    // No CollApi parent: this path returns before ncclEnqueueCheck, so the
    // thread-local handle still names a previous collective.
    NCCLCHECK(ncclProfilerStartCeCollEvent(comm, &ceArgs, stream));
    ncclResult_t ceRet = rcclAddonLaunch<false>(info, [&] {
      return ncclCeReduceScatter(comm, sendbuff, recvbuff, recvcount, datatype, op, stream, nullptr, &ceArgs);
    });
    ncclProfilerStopCeCollEvent(comm, &ceArgs, stream);
    return ceRet;
  }
  case RCCL_DDA_FABRIC_LL:
    INFO(NCCL_COLL, "ReduceScatter: taking DDA fabric LL path: nRanks=%d nNodes=%d recvcount=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, recvcount, (int)datatype, recvcount * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclReduceScatterDdaFabricLL(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
    });
  case RCCL_DDA_FABRIC_LL128:
    INFO(NCCL_COLL,
         "ReduceScatter: taking DDA fabric LL128 path: nRanks=%d nNodes=%d recvcount=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, recvcount, (int)datatype, recvcount * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclReduceScatterDdaFabricLL128(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
    });
  case RCCL_DDA_FABRIC_VMM:
    INFO(NCCL_COLL,
         "ReduceScatter: taking DDA fabric (VMM) path: nRanks=%d nNodes=%d recvcount=%zu datatype=%d bytes=%zu",
         comm->nRanks, comm->nNodes, recvcount, (int)datatype, recvcount * ncclTypeSize(datatype));
    return rcclAddonLaunch(info, [&] {
      return ncclReduceScatterDdaFabric(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
    });
  case RCCL_DDA_IPC:
    return rcclAddonLaunch(info, [&] {
      return ncclReduceScatterDdaIpc(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
    });
  case RCCL_HIERARCHICAL_REDUCESCATTER:
    return rcclAddonLaunch<false>(info, [&] {
      return ncclHierarchicalReduceScatter_Impl(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
    });
  case RCCL_FP8_WIDEN_REDUCESCATTER: // [RCCL] fp8 ReduceScatter summed in float (AICOMRCCL-4020)
    return rcclFp8WidenedReduceScatter(info);
  case RCCL_DIRECT_REDUCESCATTER:
    INFO(NCCL_TUNING,
         "RCCL DIRECT REDUCE-SCATTER recvcount=%zu msgSize=%zu rank=%d nRanks=%d nNodes=%d comm=%p stream=%p "
         "sendbuff=%p recvbuff=%p",
         recvcount, msgSize, comm->rank, nRanks, comm->nNodes, comm, stream, sendbuff, recvbuff);
    return rcclDirectReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream, chunkSteps, sliceSteps);
  default: // RCCL_SYMMETRIC / RCCL_CE_REGISTERED / native: enqueue; taskAppend honors info->decision.
    return ncclEnqueueCheck(&info);
  }
}

NCCL_API(ncclResult_t, ncclReduceScatterConfig, const void* sendbuff, void* recvbuff, size_t recvcount,
         ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclReduceScatterConfig(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                     ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
                                     const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(ReduceScatterConfig, NcclNvtxParamsReduceScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, recvcount * ncclTypeSize(datatype), op));
  return ncclReduceScatterConfigImpl(sendbuff, recvbuff, recvcount, datatype, op, comm, stream, config);
}

static inline ncclResult_t ncclScatterConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                 ncclDataType_t datatype, int root, ncclComm_t comm,
                                                 cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncScatter, "Scatter",
                          sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
                          SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclScatter, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclScatter_impl(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                              ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Scatter, NcclNvtxParamsScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, datatype));

  NCCLCHECK(Recorder::instance().record(rrScatter, sendbuff, recvbuff, count, datatype, comm, stream, root));

  struct ncclInfo info = {ncclFuncScatter,    "Scatter",         sendbuff, recvbuff, count,
                          datatype,           ncclSum,           root,     comm,     stream, /* Args */
                          SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS};
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclScatterConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclScatterConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                               ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(ScatterConfig, NcclNvtxParamsScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclScatterConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
}

NCCL_API(ncclResult_t, ncclSend, const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclSend_impl(const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                           cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Send, NcclNvtxParamsSendRecv,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer, datatype));

  struct ncclInfo info = {ncclFuncSend,
                          "Send",
                          NULL,
                          (void*)sendbuff,
                          count,
                          datatype,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1,
                          nullptr};

  NCCLCHECK(Recorder::instance().record(rrSend, info));

  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclRecv, void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclRecv_impl(void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                           cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Recv, NcclNvtxParamsSendRecv,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer, datatype));

  struct ncclInfo info = {ncclFuncRecv,
                          "Recv",
                          NULL,
                          recvbuff,
                          count,
                          datatype,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1,
                          nullptr};

  NCCLCHECK(Recorder::instance().record(rrRecv, info));

  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclPutSignal, const void* localbuff, size_t count, ncclDataType_t datatype, int peer,
         ncclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclPutSignal_impl(const void* localbuff, size_t count, ncclDataType_t datatype, int peer,
                                ncclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags,
                                ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(PutSignal, NcclNvtxParamsPut,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer, ctx));

  struct ncclInfo info = {ncclFuncPutSignal,
                          "PutSignal",
                          localbuff,
                          NULL,
                          count,
                          datatype,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1,
                          nullptr, /* chunkSteps, sliceSteps, acc */
                          nullptr,
                          false, /* useDirect */
                          peerWinOffset,
                          peerWin,
                          sigIdx,
                          ctx,
                          flags, /* peerWinOffset, peerWin, sigIdx, ctx, flags */
                          0,
                          NULL}; /* nDesc, signalDescs */
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclSignal, int peer, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclSignal_impl(int peer, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Signal, NcclNvtxParamsSignal, NVTX3_PAYLOAD(comm ? comm->commHash : 0, peer, ctx));

  struct ncclInfo info = {ncclFuncSignal,
                          "Signal",
                          NULL,
                          NULL,
                          0,
                          ncclInt8,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1,
                          nullptr, /* chunkSteps, sliceSteps, acc */
                          nullptr,
                          false, /* useDirect */
                          0,
                          NULL,
                          sigIdx,
                          ctx,
                          flags, /* peerWinOffset, peerWin, sigIdx, ctx, flags */
                          0,
                          NULL}; /* nDesc, signalDescs */
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclWaitSignal, int nDesc, ncclWaitSignalDesc_t* signalDescs, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclWaitSignal_impl(int nDesc, ncclWaitSignalDesc_t* signalDescs, ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(WaitSignal, NcclNvtxParamsWaitSignal, NVTX3_PAYLOAD(comm ? comm->commHash : 0, nDesc, 0));

  struct ncclInfo info = {ncclFuncWaitSignal,
                          "WaitSignal",
                          NULL,
                          NULL,
                          0,
                          ncclInt32,
                          ncclSum,
                          0,
                          comm,
                          stream, /* Args */
                          1,
                          1,
                          nullptr, /* chunkSteps, sliceSteps, acc */
                          nullptr,
                          false, /* useDirect */
                          0,
                          NULL,
                          0,
                          0,
                          0, /* peerWinOffset, peerWin, sigIdx, ctx, flags */
                          nDesc,
                          signalDescs}; /* nDesc, signalDescs */
  return ncclEnqueueCheck(&info);
}
