/*
Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
#ifndef RCCL_COMMON_H_
#define RCCL_COMMON_H_
#include "nccl_common.h"
#include "nccl.h"
#include "param.h"
#include "core.h"
#include "rccl_decision.h"
#include "sym_kernels.h"
#include "archinfo.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

typedef enum RcclTunableColls {
  RCCL_UNSUPPORTED_TUNABLE = -1,
  RCCL_RS_TUNABLE = 0,    // reduce_scatter index
  RCCL_AG_TUNABLE = 1,    // all_gather index
  RCCL_AR_TUNABLE = 2,    // all_reduce index
  RCCL_RE_TUNABLE = 3,    // reduce index
  RCCL_BR_TUNABLE = 4,    // broadcast index
  RCCL_TUNABLE_COLLS = 5  // LL/LL64/LL128 tunable collectives count
} rcclTunableIndex_t;

#define CHAN_THRESHOLDS_UNDEFINED 0
#define RCCL_CHANNELS_TUNABLE_ENTRIES 9 // 2,4,8,16,32,40,48,56,64 channels

#define RCCL_LL_LIMITS_UNDEFINED 0
#define RCCL_PROTOCOL_ENTRY_SIZE 4
#define RCCL_PROTOCOL_MIN_IDX 0
#define RCCL_PROTOCOL_MAX_IDX 1
#define RCCL_PROTOCOL_FACTOR_IDX 2
#define RCCL_PROTOCOL_THREAD_THRESHOLD_IDX 3

#define RCCL_SINGLE_NODE_MAX_NTHREADS 256
#define RCCL_GFX950_MAX_NTHREADS 256  // for Simple and LL64/LL128 gfx950
#define RCCL_DEFAULT_MAX_NTHREADS 256 // for Simple and LL64/LL128 other archs
// gfx1250 DPX launch default. SPX stays at 256 until it is measured. A lower
// NCCL_NTHREADS / NCCL_LL128_NTHREADS is not raised. The 256-thread cap stays
// RCCL_DEFAULT_MAX_NTHREADS so RCCL_THREADS_PER_BLOCK can still select 256.
#define RCCL_GFX1250_DEFAULT_NTHREADS 192
#define RCCL_LL_MAX_NTHREADS 256
#define RCCL_P2P_MAX_NTHREADS 256
#define RCCL_MI3XX_MAX_MULTI_NODE_CHANNELS 64
#define RCCL_MI3XX_MAX_SINGLE_NODE_CHANNELS 56

typedef enum {
  RCCL_VALUE_UNSET = -2,
  RCCL_VALUE_INVALID = -1
} rcclValueState_t;

// RCCL-specific entries in the unified algorithm/implementation identifier
// space. Values extend the native NCCL_ALGO_* range so a single integer (and a
// single rcclGetAlgoName() lookup) can name any backend RCCL might run. These
// are not just "algorithms" in the ring/tree sense — they include full backends
// (Symmetric, CE, DDA, GIN-SDMA). See struct rcclCollDecision.
typedef enum {
  RCCL_DIRECT_ALLGATHER = NCCL_NUM_ALGORITHMS, // Direct AllGather
  RCCL_HIERARCHICAL_ALLGATHER, // Hierarchical AllGather
  RCCL_DIRECT_REDUCESCATTER, // Direct ReduceScatter (per-peer Send/Recv)
  RCCL_HIERARCHICAL_REDUCESCATTER, // Hierarchical ReduceScatter
#ifdef ENABLE_WARP_SPEED
  RCCL_WARP_SPEED,
#endif
  RCCL_SYMMETRIC,       // symmetric-window kernel
  RCCL_CE_2SHOT,        // eager Copy-Engine 2-shot AllReduce (staging buffer)
  RCCL_CE_REGISTERED,   // Copy-Engine via registered symmetric windows (CTAPolicy=ZERO)
  RCCL_CE_SCRATCH,      // Copy-Engine via DDA scratch buffer (RCCL_FORCE_CE + unregistered)
  // RCCL_DDA_FABRIC_LL is the DDA LL tier on either transport: fabric (VMM, gfx1250) or single-node IPC (gfx942,
  // gfx950; AllReduce, ReduceScatter and Broadcast). LL128 and VMM run on fabric only; RCCL_DDA_IPC is IPC Simple only.
  RCCL_DDA_FABRIC_LL,   // DDA LL protocol, fabric or IPC (small-message fast lane)
  RCCL_DDA_FABRIC_LL128,// DDA fabric, LL128 protocol (mid-message fast lane)
  RCCL_DDA_FABRIC_VMM,  // DDA fabric, VMM/Simple path
  RCCL_DDA_IPC,         // DDA IPC Simple (single-node, fixed nRanks)
  RCCL_GIN_SDMA,        // GIN-SDMA AllReduce (scaleup LSA/GIN)
  RCCL_A2A_PIVOT,       // AlltoAll pivot algorithm (large, aligned messages)
  RCCL_A2A_GDA,         // AlltoAll via GDA/RocSHMEM
  RCCL_A2A_GIN_SDMA,    // AlltoAll via GIN LSA/SDMA
  // Appended rather than grouped with the other Direct entries so existing
  // values stay stable.
  RCCL_DIRECT_ALLTOALL, // AlltoAll as per-peer Send/Recv (no collective kernel)
  // Reporting only (rcclGetCollImplInfo / rcclSymKGetInfo): a symmetric dispatch that
  // resolves to a Tensor Data Mover kernel. Live dispatch always tags RCCL_SYMMETRIC.
  RCCL_SYMMETRIC_TDM,
  RCCL_AG_GIN_SDMA,     // AllGather via GIN LSA/SDMA
  RCCL_HOST_HIER_ALLREDUCE, // AllReduce as intra-host RS, inter-host AR, intra-host AG on split comms
  RCCL_FP8_WIDEN_REDUCESCATTER, // fp8 ReduceScatter summed in float and rounded once (rcclFp8WidenedReduceScatter)
  RCCL_ALGO_COUNT
} rcclAddonAlgos_t;


// Tag written by rcclSelect* into ncclTaskColl::symkExtract so the extractor
// (ncclMakeSymmetricTaskList) knows whether the selector already vetoed symk.
enum rcclSymkExtract : int8_t {
  RCCL_SYMK_EXTRACT_DENY  = -1,  // selector chose non-symk backend; do not extract
  RCCL_SYMK_EXTRACT_NONE  =  0,  // no opinion; extractor uses windows + ncclSymkAvailable
  RCCL_SYMK_EXTRACT_ALLOW =  1,  // rcclSelect* chose RCCL_SYMMETRIC; may extract
  RCCL_SYMK_EXTRACT_ALLOW_TDM_ONLY = 2,  // admitted by the AllGather TDM window; offer only TDM kernels
};

#ifdef RCCL_EXPOSE_STATIC
#define RCCL_STATIC_EXPOSE_CHECK()
#else
#define RCCL_STATIC_EXPOSE_CHECK() \
  do { \
    WARN("Attempting to use internal logic while required static functions are not exposed. Rebuild with " \
         "RCCL_EXPOSE_STATIC enabled"); \
    return ncclInvalidUsage; \
  } while (0)
#endif

inline rcclTunableIndex_t rcclGetTunableIndex(ncclFunc_t const& func) {
  switch (func) {
  case ncclFuncReduceScatter:
    return RCCL_RS_TUNABLE;
  case ncclFuncAllGather:
    return RCCL_AG_TUNABLE;
  case ncclFuncAllReduce:
    return RCCL_AR_TUNABLE;
  case ncclFuncReduce:
    return RCCL_RE_TUNABLE;
  case ncclFuncBroadcast:
    return RCCL_BR_TUNABLE;
  default:
    return RCCL_UNSUPPORTED_TUNABLE; // Invalid or unsupported function
  }
}

inline size_t rcclGetSizePerRank(ncclFunc_t const& func, size_t const& nBytes, int const& nRanks) {
  // Normalize the comparison to sizePerRank as this is essentially what matters in determining protocol choice for the impacted collectives
  // For AG, this is the send size per rank
  // For RS, this is the recv size per rank
  // For AR, this is the send/recv size per rank
  return (func == ncclFuncReduceScatter || func == ncclFuncAllGather || func == ncclFuncBroadcast ||
          func == ncclFuncReduce) ?
           nBytes / nRanks :
           nBytes;
}
ncclResult_t rcclOverrideChannels(struct ncclComm* comm, ncclFunc_t coll, size_t nBytes, int& nc);
void rcclRestrictMaxChannels(struct ncclComm* comm, int& nc);
ncclResult_t rcclGetAlgoProtoIndex(const char* envStr, const char* algoProtoString[], int nEntries, int& result);
ncclResult_t rcclOverrideProtocol(const char* ncclProtoStr[], float table[][NCCL_NUM_PROTOCOLS],
                                  struct ncclTaskColl* info);
ncclResult_t rcclOverrideAlgorithm(const char* ncclAlgoStr[], float table[][NCCL_NUM_PROTOCOLS],
                                   struct ncclTaskColl* info);
// `table` is the cost table the choice came from; the single-node Broadcast Ring LL ceiling needs Ring LL in it.
// Null leaves that ceiling disabled.
void rcclUpdateCollectiveProtocol(struct ncclComm* comm, size_t const& nBytes, struct ncclTaskColl* info,
                                  float (*table)[NCCL_NUM_PROTOCOLS]);
// Arch-table AllReduce Tree-over-Ring switch (rcclArchThresholds::arTreeMaxPerRank on
// single-node comms of rankScaledMinRanks+ ranks, arTreeMaxPerRankMultiNode on more nodes at
// 8 ranks per node; NCCL_ALGO / NCCL_PROTO unset, cost table offering Tree LL, LL128 and Simple). Call before
// rcclUpdateCollectiveProtocol, which then picks the Tree protocol.
void rcclUpdateCollectiveAlgorithm(struct ncclComm* comm, size_t nBytes, struct ncclTaskColl* info,
                                   float table[][NCCL_NUM_PROTOCOLS]);
// Arch-table channel cap for Ring Simple ReduceScatter
// (rcclArchThresholds::rsRingSimpleCapped*). NCCL_MIN/MAX_NCHANNELS turn it off.
void rcclUpdateCollectiveChannels(struct ncclComm* comm, size_t nBytes, const struct ncclTaskColl* info, int& nc);
// gfx950 multi-node all_reduce/reduce_scatter choices measured with RCCL_IB_GDR_FLUSH_FLAG=1; a no-op
// unless every rank of the comm uses the flag (comm->ibGdrFlushFlag). Call after
// rcclUpdateCollectiveProtocol, whose choice it overrides.
int rcclUpdateRemoteFlushAlgoProto(struct ncclComm* comm, size_t nBytes, struct ncclTaskColl* info,
                                   float (*table)[NCCL_NUM_PROTOCOLS]);
void rcclUpdateThreadThreshold(struct ncclComm* comm, size_t const& nBytes, struct ncclTaskColl* info,
                               int& threadThreshold);
void rcclSetPipelining(struct ncclComm* comm, size_t const& nBytes, struct ncclTaskColl* info);
void rcclGetMaxNthreads(struct ncclComm* comm, int maxNthreads[]);
void rcclOptThreadBlockSize(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes, int& nThreads);
void rcclSetDefaultBuffSizes(struct ncclComm* comm, int defaultBuffSizes[]);
void rcclScaleCollLl128BuffSize(struct ncclComm* comm);
NCCL_API(ncclResult_t, rcclGetAlgoInfo, struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
         int collNetSupport, int nvlsSupport, int numPipeOps, int* algo, int* protocol, int* maxChannels);
// Buffer/op-aware implementation query. Unlike rcclGetAlgoInfo(), this reports
// the full backend RCCL would actually run (CE, DDA, symmetric, or kernel) for
// the given operands, so rccl-tests can attribute numbers to the right label.
// `algo` returns a native NCCL_ALGO_* or rcclAddonAlgos_t value; name it with
// rcclGetAlgoName(). Currently implemented for AllReduce, AllGather,
// ReduceScatter, and AlltoAll; other collectives fall back to rcclGetAlgoInfo().
//
// graphCapturing: pass non-zero if the collective will execute under HIP/CUDA
// graph capture. This query is normally issued outside capture (before/after the
// captured run), so RCCL cannot detect graph mode from the stream on its own; the
// caller must declare it. It matters because CE is graph-unsafe and is disabled
// under capture, changing the selected backend (e.g. CE -> DDA/kernel).
NCCL_API(ncclResult_t, rcclGetCollImplInfo, struct ncclComm* comm, ncclFunc_t coll, uint64_t count,
         ncclDataType_t dataType, ncclRedOp_t op, const void* sendbuff, void* recvbuff, int graphCapturing, int* algo,
         int* protocol, int* maxChannels);
// Single source of truth for AllReduce implementation selection. Runs the exact
// priority chain (GIN-SDMA -> symmetric -> CE 2-shot -> DDA LL/LL128/VMM/IPC -> CE registered
// -> kernel) and returns the decision. Under CTAPolicy=ZERO an available CE registered path beats symmetric.
//   query=false : live dispatch path (ncclAllReduce_impl). ceCapturing is probed
//                 from `stream`; the CE graph latch is ticked; graphCapturingHint
//                 is ignored.
//   query=true  : side-effect-free reporting. The stream is not probed (the query
//                 runs outside capture); graphCapturingHint supplies the capture
//                 state so the reported backend matches a graph-mode run.
ncclResult_t rcclSelectAllReduce(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                 ncclDataType_t datatype, ncclRedOp_t op, cudaStream_t stream, bool query,
                                 bool graphCapturingHint, struct rcclCollDecision* decision);
// Single source of truth for AllGather selection: DDA -> hierarchical -> CE ->
// direct -> symmetric -> ring. CE dispatch lives in taskAppend(); live returns
// RCCL_CE_REGISTERED / RCCL_CE_SCRATCH and enqueues with that decision.
//   query=false : live dispatch (ncclAllGather_impl). ceCapturing is probed from
//                 `stream`; graphCapturingHint is ignored.
//   query=true  : side-effect-free reporting. The stream is not probed;
//                 graphCapturingHint supplies capture so CE is reported as skipped.
ncclResult_t rcclSelectAllGather(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t sendcount,
                                 ncclDataType_t datatype, cudaStream_t stream, bool query, bool graphCapturingHint,
                                 struct rcclCollDecision* decision);
// Single source of truth for ReduceScatter selection: symmetric -> CE (eager /
// enqueue-init) -> DDA fabric (LL/LL128/VMM) / DDA IPC -> hierarchical -> Direct
// -> CE registered -> symmetric -> native ring/pat kernel.
// Live enqueue carries the decision so taskAppend honors RCCL_SYMMETRIC / CE
// vs ring (symkExtract) instead of re-deriving it.
// graphCapturingHint is used only when query=true (rcclGetCollImplInfo). The live
// path ticks the shared CE graph latch in ncclReduceScatter_impl before calling.
ncclResult_t rcclSelectReduceScatter(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                     ncclDataType_t datatype, ncclRedOp_t op, bool query,
                                     struct rcclCollDecision* decision, bool graphCapturingHint = false);
// Single source of truth for AlltoAll selection: Pivot -> GDA -> DDA (LL/LL128/VMM/IPC) ->
// CE registered -> HierCE -> CE scratch -> Direct (per-peer Send/Recv).
// Live enqueue carries the decision so taskAppend honors CE vs Direct instead of
// re-deriving it. query=false probes `stream` for capture; query=true uses
// graphCapturingHint and does not probe the stream.
ncclResult_t rcclSelectAlltoAll(struct ncclComm* comm, const void* sendbuff, void* recvbuff, size_t count,
                                ncclDataType_t datatype, cudaStream_t stream, bool query, bool graphCapturingHint,
                                struct rcclCollDecision* decision);
// Broadcast selection: DDA LL -> LL128 (fabric; LL only on the single-node IPC path),
// else a native-algo placeholder (enqueue unchanged).
// root is checked only when query=false.
ncclResult_t rcclSelectBroadcast(struct ncclComm* comm, size_t count, ncclDataType_t datatype, int root, bool query,
                                 struct rcclCollDecision* decision);
// Selection helpers shared between collectives.cc and the wrapped decision logic.
// (rcclDdaEnabled is declared below, next to the DDA param decls.)
bool isSymmetricKernelRequested(struct ncclComm* comm, ncclFunc_t coll, int symkOp, ncclDataType_t datatype,
                                size_t nElts, const void* sendbuff, void* recvbuff, bool agreeAcrossRanks = false);
// Pre-window variant: caller has already called ncclDevrFindWindow for both
// pointers; this skips the redundant lookup.
bool isSymmetricKernelRequestedWin(struct ncclComm* comm, ncclFunc_t coll, int symkOp, ncclDataType_t datatype,
                                   size_t nElts, struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin);
NCCL_API(ncclResult_t, rcclSymKGetInfo, struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
         ncclRedOp_t op, int* algo, int* protocol, int* maxChannels);
NCCL_API(ncclResult_t, rcclGetAlgoName, int algo, const char** algoName);
NCCL_API(ncclResult_t, rcclGetProtocolName, int protocol, const char** algoName);
bool rcclUseAllGatherDirect(struct ncclComm* comm, size_t& msgSize);
bool rcclUseHierarchicalAllGather(struct ncclComm* comm, size_t msgSize);
bool rcclUseReduceScatterDirect(struct ncclComm* comm, size_t& msgSize);
bool rcclUseHierarchicalReduceScatter(struct ncclComm* comm, size_t msgSize);
size_t rcclHierarchicalTempBufferSize(int nNodes, bool allGather, bool reduceScatter);
// Builds the hierarchical sub-communicators and temp buffer. Collective: every
// rank in comm must call it together.
ncclResult_t rcclEnsureHierarchicalComms(struct ncclComm* comm);
// Allocates the hierarchical temp buffer unless it exists. Local to the calling rank.
ncclResult_t rcclReserveHierarchicalTempBuffer(struct ncclComm* comm);
// The fp8 widened ReduceScatter's persistent float scratch (comm->fp8RsWidenScratch). An opted-in communicator
// allocates it once, at init, before the exchange in which every rank learns whether every rank got it
// (initTransportsRank), so a call never allocates and no rank can fail alone inside a call while its peers wait.
// Alloc: allocates `bytes` for this rank. Scratch: the buffer for a call that needs `bytes`; asking for more than the
// agreed comm->fp8RsWidenScratchMax, the same on every rank, is an error on every rank. Release: frees it.
ncclResult_t rcclFp8RsWidenAllocScratch(struct ncclComm* comm, size_t bytes);
ncclResult_t rcclFp8RsWidenScratch(struct ncclComm* comm, size_t bytes, float** scratch);
ncclResult_t rcclFp8RsWidenReleaseScratch(struct ncclComm* comm);
// Fills in algo/protocol/channels for a hierarchical AllGather or ReduceScatter.
ncclResult_t rcclHierarchicalAlgoInfo(struct ncclComm* comm, ncclFunc_t coll, uint64_t count, ncclDataType_t dataType,
                                      int* algo, int* protocol, int* maxChannels);
bool rcclUseAlltoAllGda(struct ncclComm* comm);
// Returns true when the CE AllReduce path should be used instead of the standard ring/tree kernels.
// Pass the bias buffer as acc (nullptr when the caller is plain AllReduce).
// Does NOT check ceARTmpBuf initialization; the caller is responsible.
bool rcclUseCeAr2Shot(struct ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op, const void* acc);
size_t rcclCeNonRegMax(const struct ncclComm* comm, ncclFunc_t func);
size_t rcclCeAr2ShotMin(const struct ncclComm* comm);
// Opt-in CE ReduceScatter gate (RCCL_CE_REDUCESCATTER=1). Staging path (scatter
// into ceARTmpBuf, then local reduce). No message-size cap: large messages are
// pipelined through staging slots. Pipeline chunks are rounded to 16 bytes in
// ncclCeAllReduceChooseChunkBytes, and the reduce kernel scalar-reduces the
// tail, so a shard that is not a multiple of 16 still runs.
bool rcclUseCeReduceScatter(struct ncclComm* comm, size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op);
// AR CE non-reg cap with ZERO-policy override: safe to call before ncclCeInit.
size_t rcclCeArNonRegCap(const struct ncclComm* comm);
// Updates the CE AllReduce graph latch from this call's capture state.
// Invoke once per collective (any type) at each CE AR decision point.
void rcclCeAllReduceGraphLatchTick(struct ncclComm* comm, bool ceCapturing);
// Pure query: is CE AllReduce currently allowed on this comm?
bool rcclCeArGraphSafe(struct ncclComm* comm);
// CE AllReduce knobs (defined in rccl_wrap.cc). Both default to -1 (unset), which
// resolves to the per-arch default; use the resolvers below rather than the raw
// params so an unset env var does not read as "disabled".
RCCL_PARAM_DECLARE(CeAllReduce);
RCCL_PARAM_DECLARE(ForceCeAllReduce);
RCCL_PARAM_DECLARE(CeReduceScatter);
RCCL_PARAM_DECLARE(CeReducePerChunk);
RCCL_PARAM_DECLARE(CeReducePerChunkSlots);
// Is CE AllReduce enabled for this comm? RCCL_CE_ALLREDUCE wins when set;
// otherwise CE AllReduce is on only for the arch it is tuned for (gfx1250) and
// off elsewhere, independent of that arch table's ceNonRegMax/ceRegMax entries.
bool rcclCeAllReduceEnabled(const struct ncclComm* comm);
// Same resolution for RCCL_FORCE_CE_ALLREDUCE, which lets CE AllReduce (2-shot
// and registered) run without CTAPolicy=ZERO.
bool rcclForceCeAllReduceEnabled(const struct ncclComm* comm);
// Is CE-Scratch forced for unregistered AllGather / AlltoAll / Gather / Scatter?
// RCCL_FORCE_CE=0 turns it off; otherwise NCCL_CTA_POLICY_ZERO forces it and
// the arch table's forceCeScratch decides.
bool rcclForceCeScratchEnabled(const struct ncclComm* comm);
// Sets ceAllReduceFastPath on each queued CE task from its receive window; no bootstrap.
void rcclSetCeAllReduceFastPath(struct ncclComm* comm);
RCCL_PARAM_DECLARE(CeArMaxMsgBytes);     // -1 = use ceNonRegMax[AR] (2-shot) from arch table
RCCL_PARAM_DECLARE(CeArRegMaxMsgBytes);  // -1 = use ceRegMax[AR] (registered) from arch table
RCCL_PARAM_DECLARE(CeArStagingBytes);    // -1 = use NCCL_CE_AR_STAGING_BYTES; sizes ceARTmpBuf, not the cap
RCCL_PARAM_DECLARE(CeCollMaxBytes);      // -1 = use arch table; overrides ceNonRegMax+ceRegMax for non-AR collectives
RCCL_PARAM_DECLARE(SymKMaxBytes);       // -1 = use arch table; overrides symMaxR2+symMaxR2Graph for all collectives
RCCL_PARAM_DECLARE(CeArMinMsgBytes);     // -1 = use arch table; AR CE non-reg lower bound
RCCL_PARAM_DECLARE(CeCollMinBytes);      // -1 = use arch table; non-AR CE non-reg lower bound
RCCL_PARAM_DECLARE(SymKMinBytes);        // -1 = use arch table; overrides symMinR2 for all collectives
// True when NCCL_ALGO is set by the user. Used to skip CE/DDA/Symmetric in
// both the selector (rccl_wrap.cc) and taskAppend (enqueue.cc).
bool rcclNcclAlgoEnvIsSet();
// Registered CE AllReduce AUTO size cap. Env RCCL_CE_AR_REG_MAX_MSG_BYTES wins
// Decides whether ncclAllReduce_impl takes the DDA path for this call. Mirrors the guard in
// collectives.cc exactly: DDA requires !symEligible on every arch (gfx1250 fabric included).
// Non-gfx1250 also requires CE AllReduce not to service the call (`ceAllReduceAllowed`);
// gfx1250 may still take fabric DDA when CE is eligible. DDA must also be enabled for this
// arch/size. Host-side and GPU-free so the dispatch decision can be unit tested.
bool rcclAllReduceShouldTakeDdaPath(const struct ncclComm* comm, size_t count, ncclDataType_t datatype,
                                    bool symEligible, bool query);
// Decides whether ncclAlltoAll_impl takes the DDA early-return. AlltoAll has no
// symmetric kernel, so unlike AllGather it cannot gate DDA on !symEligible.
// `ceAlltoAllAllowed` is single-node CE (ncclCeAvailable); hier CE does not yield DDA.
bool rcclAlltoAllShouldTakeDdaPath(const struct ncclComm* comm, size_t totalBytes, bool ceAlltoAllAllowed);
// True when DDA / CE 2-shot / GIN-SDMA early-returns must yield to ncclEnqueueCheck
// so NCCL_CHECK_MODE pointer checks and the suspend guard still run.
bool rcclCollectiveMustUseEnqueuePath(struct ncclComm* comm);
// True when the divert reaches planning rather than rejecting a suspended or revoked communicator.
bool rcclCollectiveEnqueueWillPlan(struct ncclComm* comm);
// Direct AllGather sets useDirect, and AlltoAll pivot/GDA enqueue a different
// ncclInfo, before calling ncclEnqueueCheck. Diverting those drops the algorithm,
// so they skip the divert. Every other selected path either already enqueues that
// same info or skips enqueue entirely (DDA, hier, GIN, CE 2-shot). fp8 widened
// ReduceScatter enqueues float copies of its info; diverted, it runs the fp8 ring
// instead. Shared by the divert in collectives.cc and rcclGetCollImplInfo's report of it.
inline bool rcclEnqueueSetupNeedsSwitch(int algo) {
  switch (algo) {
  case RCCL_DIRECT_ALLGATHER:
  case RCCL_A2A_PIVOT:
#ifdef ENABLE_ROCSHMEM
  case RCCL_A2A_GDA:
#endif
    return true;
  default:
    return false;
  }
}
// CE scratch is consumed by taskAppend only for AllGather and AlltoAll.
inline bool rcclEnqueueUsesCe(ncclFunc_t coll, int algo) {
  return algo == RCCL_CE_REGISTERED ||
         (algo == RCCL_CE_SCRATCH && (coll == ncclFuncAllGather || coll == ncclFuncAlltoAll));
}

// Decisions preserved when a collective is diverted to ncclEnqueueCheck.
inline bool rcclEnqueueRunsDecision(ncclFunc_t coll, int algo) {
  return algo < NCCL_NUM_ALGORITHMS || rcclEnqueueSetupNeedsSwitch(algo) ||
         algo == RCCL_SYMMETRIC || algo == RCCL_SYMMETRIC_TDM || rcclEnqueueUsesCe(coll, algo);
}
// Suspend is in effect, or still queued, and no resume is pending. Shared by
// the enqueue reject and the collective divert. mem_manager.cc's double-Suspend
// check is separate: a queued suspend has not set released yet.
bool ncclCommIsSuspended(struct ncclComm* comm);
void rcclSetPxn(struct ncclComm* comm, int& rcclPxnDisable);
void rcclSetP2pNetChunkSize(struct ncclComm* comm, int& rcclP2pNetChunkSize);
// Segments behind the whole NET registration, not the collective's slice (cached).
ncclResult_t rcclNetRegSegmentCount(struct ncclComm* comm, struct ncclReg* regRecord, int* numSegments);
// Graph variant: no-op for a NULL record; drops the graph reference on failure or when =0 skips a multi-segment record.
ncclResult_t rcclNetGraphRegSegmentCount(struct ncclComm* comm, struct ncclReg* regRecord, int* numSegments);
// Records an all-peers NET registration.
void rcclNetRegCommit(struct ncclComm* comm, struct ncclReg* regRecord, int numSegments);
ncclResult_t rcclFuncMaxSendRecvCount(ncclFunc_t func, int nRanks, size_t count, size_t& maxCount);
ncclResult_t commSetUnrollFactor(struct ncclComm* comm);
ncclResult_t rcclCommSetP2pShiftSize(struct ncclComm* comm);
bool validHsaScratchEnvSetting(const char* hsaScratchEnv, int hipRuntimeVersion, int firmwareVersion,
                               const char* archName);

// Direct ReduceScatter Limit
RCCL_PARAM_DECLARE(DirectReduceScatterThreshold);
// Hierarchical AllGather enabled
RCCL_PARAM_DECLARE(HierarchicalAllGather);
// Hierarchical ReduceScatter enabled
RCCL_PARAM_DECLARE(HierarchicalReduceScatter);
// Hierarchical sub-communicators deferred to the first eligible AllGather
RCCL_PARAM_DECLARE(HierarchicalLazyInit);
// Pivot AlltoAll enabled (defined in collectives.cc)
RCCL_PARAM_DECLARE(AlltoAllPivotEnable);
#define HIERARCHICAL_TEMP_BUFFER_SIZE (128 * 1024 * 1024) // 128MB

// DDA threshold
RCCL_PARAM_DECLARE(DdaThreshold);
RCCL_PARAM_DECLARE(DdaLL);
RCCL_PARAM_DECLARE(DdaLLThreshold);
RCCL_PARAM_DECLARE(DdaLL128);
RCCL_PARAM_DECLARE(DdaLL128Threshold);
RCCL_PARAM_DECLARE(DdaEnable);
// Defined in enqueue.cc. When 0, addon launches through rcclAddonLaunch skip doneEvent
// wait/record; destroy/abort must device-sync before tearing down peer mappings.
RCCL_PARAM_DECLARE(AddonDoneEventOrdering);
extern int64_t ncclParamP2pDisable();

// Value of RCCL_DDA_THRESHOLD / RCCL_DDA_LL_THRESHOLD / RCCL_DDA_LL128_THRESHOLD
// meaning "the user did not set this". 0 already means "disable this tier", so
// unset needs a value of its own for the arch tables to act as defaults.
constexpr int64_t kDdaThresholdUnset  = -1;
// Pre-arch-table env var defaults, used as fallbacks when RCCL_IGNORE_ARCH_TABLE=1.
constexpr size_t  kDdaLLBaseDefault   =    65536;  // 64 KiB  (develop default)
constexpr size_t  kDdaLL128BaseDefault =        0;  // off     (develop default: DDA_LL128=0)
constexpr size_t  kDdaVmmBaseDefault  = 134217728;  // 128 MiB

// Per-tier DDA size caps for this collective: env var (when set) else arch table.
// RCCL_IGNORE_ARCH_TABLE or a NULL/unknown-arch table restores the pre-table
// defaults (kDdaLLBaseDefault / kDdaLL128BaseDefault / kDdaVmmBaseDefault),
// which apply to every collective the way the old global env vars did. A table
// entry of 0 still disables that collective. A NULL `comm` uses the defaults.
bool rcclDdaIpcLLWanted(const ncclComm* comm);
size_t rcclDdaLLThreshold(const ncclComm* comm, ncclFunc_t func);
size_t rcclDdaLL128Threshold(const ncclComm* comm, ncclFunc_t func);
size_t rcclDdaVmmThreshold(const ncclComm* comm, ncclFunc_t func);
// Ceiling for the DDA LL128 two-shot AllReduce: RCCL_DDA_LL128_TWOSHOT_THRESHOLD
// when set, else the AllReduce LL128 tier cap where the arch table has that tier,
// else the env var's default.
size_t rcclDdaLL128TwoShotThreshold(const ncclComm* comm);
// Ceiling for the DDA LL128 one-shot AllReduce: RCCL_DDA_LL128_ONESHOT_THRESHOLD
// when set; with the peer-parallel kernels and an arch table that sets
// ddaArLL128OneShotRankBytes, min(the env var's default, that / nRanks); else the
// env var's default.
size_t rcclDdaLL128OneShotThreshold(const ncclComm* comm);
// Ceiling for the DDA LL two-shot AllReduce: RCCL_DDA_LL_TWOSHOT_THRESHOLD when
// set; on rank-scaled comms the AllReduce LL tier cap; else the env var's default.
size_t rcclDdaLLTwoShotThreshold(const ncclComm* comm);
// Ceiling for the DDA LL one-shot AllReduce tier: RCCL_DDA_LL_ONESHOT_THRESHOLD when
// set, else the arch table's ddaLargeCommArLLOneShotMax where it applies, else the
// env var's default.
size_t rcclDdaLLOneShotThreshold(const ncclComm* comm);
// Largest registered gfx1250 AllReduce that graph capture keeps on fabric DDA instead of Ring; 0 = no re-route.
size_t rcclDdaArRegCaptureMaxBytes(const ncclComm* comm);
// Whether an eager registered AllReduce of `bytes` has a shard the DDA LL128 two-shot takes over from CE-registered.
bool rcclDdaArRegEagerShardFits(const ncclComm* comm, size_t bytes);
// Largest registered AllReduce the symmetric kernel takes, per rcclArchThresholds::arSymMaxR2PerRankElems.
size_t rcclArSymMaxR2Cap(const ncclComm* comm, bool graphMode, ncclDataType_t datatype);
// Largest registered AllReduce CE-registered takes: ceRegMax[AllReduce], or RCCL_CE_AR_REG_MAX_MSG_BYTES when set.
size_t rcclCeArRegMaxBytes(const ncclComm* comm);
// Blocks the DDA VMM AllReduce / ReduceScatter kernels launch: the init cap,
// lowered on large comms per rcclArchThresholds::ddaVmmBlockBudget.
int rcclDdaFabricVmmBlocks(const ncclComm* comm);
// DDA LL128 AllGather block size for this total from the arch table, or 0 when it sets none.
int rcclDdaFabricAgLL128Threads(const ncclComm* comm, size_t totalBytes);
// Narrow DDA LL one-shot block width for this comm from the arch table (ddaNarrowThreads), or 0 when it sets none.
int rcclDdaFabricNarrowThreads(const ncclComm* comm);
// Blocks the DDA LL128 AllGather may launch for this total: the init cap, lowered by the arch table.
int rcclDdaFabricAgLL128Blocks(const ncclComm* comm, size_t totalBytes);
// DDA LL128 AllToAll block size for this total from the arch table, or 0 when it sets none.
int rcclDdaFabricA2aLL128Threads(const ncclComm* comm, size_t totalBytes);
// Blocks the DDA LL128 AllToAll may launch for this total: the init cap, lowered by the arch table.
int rcclDdaFabricA2aLL128Blocks(const ncclComm* comm, size_t totalBytes);
// DDA LL128 Broadcast thread count from the arch table, or 0 when it sets none.
int rcclDdaFabricBcLL128Threads(const ncclComm* comm);
// DDA LL128 ReduceScatter batched kernel block size from the arch table, or 0 when it sets none.
int rcclDdaFabricRsLL128Threads(const ncclComm* comm);
// Largest message the DDA LL128 ReduceScatter sends through its peer-parallel kernel, from the arch table, or 0.
size_t rcclDdaFabricRsLL128PeerMaxBytes(const ncclComm* comm);
// Arch table whose launch-shape entries apply to this DDA LL128 ReduceScatter (rankScaledMinRanks ranks and up), or
// null below that, without a table, or under RCCL_IGNORE_ARCH_TABLE.
const struct rcclArchThresholds* rcclDdaFabricRsLL128ShapeTable(const ncclComm* comm);
// Largest DDA IPC AllReduce tree message whose kernel copies sendbuff into scratch, from the arch table, or 0.
size_t rcclDdaIpcArTreeKernelCopyMaxBytes(const ncclComm* comm);

// Cap for the DDA entry gate: the max of the LL, LL128 and VMM caps above,
// skipping tiers turned off by RCCL_DDA_LL / RCCL_DDA_LL128. Pass this to
// rcclDdaEnabled() so a collective whose VMM tier is tuned off (ddaVmmMax = 0)
// can still reach its LL/LL128 tiers; each tier re-checks its own cap inside.
size_t rcclDdaEntryThreshold(const ncclComm* comm, ncclFunc_t func);

// True when AllGather should run CE-registered rather than the symmetric kernel:
// recv buffer registered, message above symMaxR2[AG] (the symk/CE crossover) and
// within ceRegMax[AG]. symMaxR2[AG] = 0 keeps symk at every size. Shared by the
// selector (reporting) and taskAppend (dispatch) so the two cannot disagree.
bool rcclAllGatherCeRegisteredWindow(const ncclComm* comm, size_t totalBytes, ncclSymRegType_t winRegType,
                                     bool graphMode);

// Payload cap used to size comm->ddaScratch: max of every DDA protocol table
// entry (LL / LL128 / VMM, including R2 and graph VMM variants) plus
// ceNonRegMax for collectives that stage through ddaScratch (not AllReduce
// 2-shot, which uses ceARTmpBuf). Env DDA_*_THRESHOLD, when set, is also
// folded in. With no table, the same pre-table DDA defaults the selectors
// use are folded in so scratch is not smaller than the VMM/LL/LL128 window.
// All table values are total message bytes; no per-rank scaling is applied.
//
// Graph VMM (ddaVmmMaxGraph) is part of that max even for comms that never
// capture: scratch is allocated once at init so a later capture can still
// fit. On gfx1250 that is AllReduce 256 MiB whenever it is the largest entry.
size_t rcclDdaScratchPayloadCap(const ncclComm* comm);

// Returns true when the DDA fast path should be attempted for this arch/size.
// `threshold` is the per-collective cap from rcclDdaEntryThreshold(). 0 disables
// DDA for the call.
bool rcclDdaEnabled(const ncclComm* comm, size_t totalBytes, size_t threshold,
                    bool query = false, const char* prefix = nullptr);

// Element types the DDA fabric kernels accept on this comm's arch: ncclSum for
// the reducing collectives, a raw byte copy for AllGather and AlltoAll. fp8 is
// gfx1250-only.
bool rcclDdaDatatypeSupported(const ncclComm* comm, ncclDataType_t datatype);

int getFirmwareVersion();
bool rcclIsArchSupportedForFunc(struct ncclTaskColl* info, char const* archName);

// Decide the host-side value of comm->cheapPostSendFenceOff.
// Returns 1 if the cheap post-send fence must be OFF (kernel uses the full
// __threadfence_system()), or 0 if the cheap post-send fence can be ON.
// Simple honors the result on every arch. LL128 honors it only where FIFO
// stores are system scope (RCCL_LL_FIFO_SYS_SCOPE, gfx1250) and otherwise
// always uses the full fence.
//   cudaArch             : numeric device arch (comm->cudaArch = 100*major +
//                          10*minor, i.e. gfx942 = 940, gfx950 = 950,
//                          gfx1250 = 1250).
//   param                : RCCL_CHEAP_POST_SEND_FENCE_OFF value
//                          (0 = arch-tuned auto, 1 = force off, 2 = force on).
//   uncachedMemSupported : whether cache-bypassing load/store builtins are
//                          available (HIP_UNCACHED_MEMORY); cheap fence is only
//                          safe when true.
inline int rcclComputeCheapPostSendFenceOff(int cudaArch, int64_t param, bool uncachedMemSupported) {
  // Cheap fence is only safe when cache-bypassing load/store builtins are available.
  if (!uncachedMemSupported) return 1;
  // Force cheap fence on regardless of arch (override auto, e.g. re-enable on gfx950).
  if (param == 2) return 0;
  // Any other non-zero value forces the full __threadfence_system().
  if (param != 0) return 1;
  // Arch-tuned auto: cheap fence on for gfx942 (940) and gfx1250 (1250);
  // off for gfx950 (950) and everything else.
  if (cudaArch == 940 || cudaArch == 1250) return 0;
  return 1;
}

// RDNA4 PCIe: cached Simple FIFO avoids the multi-peer MTYPE_UC write collapse;
// requires both the full post-send fence and the gfx120x acquire step poll.
inline bool rcclUseCachedP2pSimpleFifo(const char* gcnArch, bool isXGMI, int cheapPostSendFenceOff,
                                       int64_t param) {
  if (cheapPostSendFenceOff == 0 || gcnArch == nullptr) return false;
  if (!IsArchMatch(gcnArch, "gfx1200") && !IsArchMatch(gcnArch, "gfx1201")) return false;
  if (param >= 0) return param != 0;
  return !isXGMI;
}

// RDNA4 cached Simple FIFO halves per-slice global_wb stalls at 8 MiB (1 MiB step size).
inline int rcclDefaultSimpleBuffSize(const char* archName) {
  if (archName != nullptr && (IsArchMatch(archName, "gfx1200") || IsArchMatch(archName, "gfx1201"))) {
    return (1 << 23); /* 8 MiB */
  }
  return (1 << 22); /* 4 MiB */
}

// gfx1250 SendRecv (ncclSend/ncclRecv only, not AlltoAll) LL128 caps for
// NCCL_P2P_LL128_ENABLE=1 on 4 GPU/node. 0 means this communicator has no window
// (ENABLE=1 then uses NCCL_P2P_LL128_THRESHOLD). Inclusive: [0, max].
// nNodes is unused: MNNVL folds multi-host gfx1250 into one NVL domain (comm->nNodes=1
// and comm->localRanks=nRanks), so localRanks cannot tell 4 GPU/node hosts apart from
// CPX or 1 GPU/node. Callers pass different nNodes meanings (physical hosts in init,
// NVL domains in enqueue); key off nRanks 4 / 8 / 16 instead.
inline ssize_t rcclGfx1250SendRecvLl128MaxBytes(int cudaArch, int nNodes, int nRanks) {
  if (cudaArch != 1250) return 0;
  // MNNVL folds multi-host gfx1250 into nNodes=1 (one NVL domain). 4 GPU/node
  // SendRecv windows are keyed off nRanks: 4 / 8 / 16.
  (void)nNodes;
  if (nRanks == 4) return 1 << 20;     // 1 host, 0 .. 1 MiB
  if (nRanks == 8) return 512 << 10;   // 2 host, 0 .. 512 KiB
  if (nRanks == 16) return 256 << 10;  // 4 host, 0 .. 256 KiB
  return 0;
}

#ifndef NCCL_PROTO_LL
#include "nccl_tuner.h"
#endif

// Protocol for one SendRecv dir when ENABLE=1 and a window exists. bytes < 0 is a
// no-op dir. Missing LL128 staging (hasLL128=false) falls back to SIMPLE, not
// legacy LL. hi <= 0 means no window (caller uses the threshold path).
inline int rcclGfx1250SendRecvEnableProtocol(ssize_t bytes, ssize_t hi, bool hasLL128) {
  if (bytes < 0 || hi <= 0) return NCCL_PROTO_SIMPLE;
  if (bytes <= hi && hasLL128) return NCCL_PROTO_LL128;
  return NCCL_PROTO_SIMPLE;
}

// One P2P kernel cannot mix LL and LL128 (ncclDevWorkP2p has no per-dir family).
// SIMPLE + either latency proto is fine (sendProtoLL / recvProtoLL). ENABLE=1
// windows are [0, cap], so mixed sizes under the cap are both LL128.
inline bool rcclP2pLlFamilyMix(int proto0, int proto1) {
  auto lat = [](int p) { return p == NCCL_PROTO_LL || p == NCCL_PROTO_LL128; };
  return lat(proto0) && lat(proto1) && proto0 != proto1;
}

// NET LL128 staging. ENABLE=1 needs the buffers for internodal gfx1250 (any nRanks).
// Default ENABLE=-1 does not use LL128, so it does not auto-allocate. ENABLE=0 never
// auto-allocates. allocEnv==1 is the explicit NCCL_ALLOC_P2P_NET_LL_BUFFERS=1.
inline int rcclAllocP2pNetLLBuffers(int cudaArch, int nNodes, int nRanks, int64_t enable, int64_t allocEnv) {
  (void)nNodes;
  (void)nRanks;
  if (allocEnv == 1) return 1;
  if (cudaArch == 1250 && enable > 0) return 1;
  return 0;
}
// Classifies a non-symmetric window and rejects host VMM across the LSA team (rccl_dev_runtime.cc).
ncclResult_t rcclDevrProbeNonSymWindow(struct ncclComm* comm, void* userPtr, size_t userSize, int winFlags);
// GIN MR pointer type for a symmetric segment; host VMM needs DMA-BUF (rccl_dev_runtime.cc).
ncclResult_t rcclDevrGinSegmentRegType(bool globalHasSysmemSegment, int maxGlobalNumSegments, int* ptrType,
                                       bool* needDmabuf);
// Comm-level multi-segment flag for a plugin that registers per segment: also needs the switch and DMA-BUF.
bool rcclMultiSegOn(bool pluginRegistersPerSegment);
// True when comm->rcclMultiSegRma is set and all ranks share one segment count within its cap (rccl_dev_runtime.cc).
bool rcclDevrRmaRegistersMultiSegment(struct ncclComm* comm, int minGlobalNumSegments, int maxGlobalNumSegments);
// Same for GIN: every active GIN backend must be the proxy over that RMA backend (rccl_dev_runtime.cc).
bool rcclDevrGinRegistersMultiSegment(struct ncclComm* comm, int minGlobalNumSegments, int maxGlobalNumSegments);
// Per-peer in-flight request cap for the RMA and GIN proxies: a multi-segment chain must fit the SQ.
uint32_t rcclRmaProxyMaxInflightRequests(bool multiSeg, uint32_t maxRequests);
// owner fds for host segments, keyed by local VA: the creating rank's own, or the one host owner's for an import.
void rcclHostSegmentFdRegister(void* base, size_t size, int fd);
void rcclHostSegmentFdDeregister(int fd);
// Returns a dup the caller closes, -1 when no owner fd covers the range, or RCCL_HOST_SEGMENT_FD_DUP_FAILED.
#define RCCL_HOST_SEGMENT_FD_DUP_FAILED (-2)
int rcclHostSegmentFdLookup(uintptr_t addr, size_t len, uint64_t* offset);
#ifdef ENABLE_WARP_SPEED
RCCL_PARAM_DECLARE(WarpSpeedARThreshold);
RCCL_PARAM_DECLARE(WarpSpeedAutoMode);
void rcclSetWarpSpeedCUs(struct ncclComm* comm, int algo, int threadsPerBlock, int& rcclWarpSpeedChannels);
bool rcclWarpSpeedSupported(struct ncclComm* comm, struct ncclKernelPlan* plan,
                            struct ncclTaskColl* collHead, int nCollTasks);
ncclResult_t rcclSetWarpSpeedAuto(struct ncclComm* comm, struct ncclTaskColl* info, size_t nBytes);
int rcclGetMaxWarpsPerBlock(struct ncclComm* comm);
bool rcclCanUseWarpSpeedAuto(struct ncclComm* comm, int nNodes);
int rcclWarpSpeedComputeNChannels(struct ncclComm* comm, int nc, int channelMultiplier, int maxChannels,
                                  int adjustedMaxNchannels, bool userUpdatedMaxChannels);
int rcclWarpSpeedAdjustChannels(struct ncclComm* comm, struct ncclTaskColl* info, int nc);
#endif

// fp8 widened ReduceScatter (rcclFp8WidenedReduceScatter in collectives.cc). Every rank must make the same widen
// and chunking decisions, so the two env values are agreed at init from all ranks' values (rankMinRanks(r),
// rankScratchMb(r)): widening is off if any rank turns it off (0), otherwise the highest rank threshold and the
// smallest scratch win. Returns false if the ranks disagreed, so the caller can warn.
RCCL_PARAM_DECLARE(Fp8RsWidenMinRanks);
RCCL_PARAM_DECLARE(Fp8RsWidenScratchMb);
template <typename MinRanksAt, typename ScratchMbAt>
inline bool rcclAgreeFp8RsWiden(int nRanks, MinRanksAt rankMinRanks, ScratchMbAt rankScratchMb, int64_t* minRanks,
                                size_t* scratchMax) {
  bool agree = true;
  int64_t mr = rankMinRanks(0);
  int64_t mb = rankScratchMb(0);
  for (int r = 1; r < nRanks; r++) {
    const int64_t rmr = rankMinRanks(r);
    const int64_t rmb = rankScratchMb(r);
    agree = agree && rmr == mr && rmb == mb;
    mr = (mr <= 0 || rmr <= 0) ? 0 : std::max(mr, rmr);
    mb = std::min(mb, rmb);
  }
  *minRanks = mr <= 0 ? 0 : mr;
  // At least 1 MiB, and at most 1 TiB so the shift cannot overflow.
  *scratchMax = (size_t)std::min<int64_t>(std::max<int64_t>(mb, 1), int64_t(1) << 20) << 20;
  return agree;
}

// Whether the fp8 ReduceScatter summed in float may use its two-level path (rcclFp8TwoLevelReduceScatter in
// collectives.cc): every node has the same number of ranks, and no process holds more than one rank. The two-level
// path is send/recv, whose connections are made on first use; a process that drives several ranks from one thread
// with ungrouped calls would block in the first rank's connection setup, waiting for ranks it has not called yet.
// The flat path only uses the collective connections made at init. hostHashAt(r)/pidHashAt(r) identify rank r's
// process; every rank sees the same values, so every rank decides alike.
template <typename HostHashAt, typename PidHashAt>
inline bool rcclFp8RsWidenTwoLevelAllowed(int nRanks, int minLocalRanks, int maxLocalRanks, HostHashAt hostHashAt,
                                          PidHashAt pidHashAt) {
  if (minLocalRanks != maxLocalRanks) return false;
  std::vector<std::pair<uint64_t, uint64_t>> procs(nRanks);
  for (int r = 0; r < nRanks; r++) procs[r] = {hostHashAt(r), pidHashAt(r)};
  std::sort(procs.begin(), procs.end());
  return std::adjacent_find(procs.begin(), procs.end()) == procs.end();
}

// Ranks at or below this are not penalized. An FP8 ring above it gets 1024 unless exempted.
constexpr int kFp8RingPenaltyRanks = 8;

// 1024 for an FP8 ring above kFp8RingPenaltyRanks, except a single-node gfx1250 AllReduce
// with DDA LL128 on (ddaLl128Ceiling, from rcclDdaLL128Threshold(), is nonzero).
inline float rcclFp8RingCostFactor(ncclDataType_t dtype, ncclFunc_t func, int nRanks, int nNodes,
                                   size_t ddaLl128Ceiling, const char* arch) {
  if ((dtype != ncclFloat8e4m3 && dtype != ncclFloat8e5m2) || nRanks <= kFp8RingPenaltyRanks) return 1.0f;
  const bool exempt = func == ncclFuncAllReduce && nNodes == 1 && ddaLl128Ceiling != 0 &&
                      IsArchMatch(arch, "gfx1250");
  return exempt ? 1.0f : 1024.0f;
}
#endif
