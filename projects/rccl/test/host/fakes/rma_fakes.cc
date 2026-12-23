/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <cstdlib>

#include "nccl.h"
#include "comm.h"        // NCCL_GIN_MAX_CONNECTIONS (via transitive gin headers)
#include "rma/rma_ce.h"
#include "rma/rma.h"
#include "rma/rma_proxy.h"

#include "rocmwrap.h"   // ncclCuStreamBatchMemOp

#include "fail_loud.h"
#include "rma_fakes.h"

// Anchor each seam to its production declaration so a signature change becomes
// a compile error rather than a silent std::function coercion.
#include "signature-drift.h"

ASSERT_HOOK_MATCHES_PROD(g_rmaCircularBufEmpty, ncclRmaProxyCircularBufEmpty);
ASSERT_HOOK_MATCHES_PROD(g_rmaDestroyDesc,      ncclRmaProxyDestroyDesc);
ASSERT_HOOK_MATCHES_PROD(g_rmaProxyPutLaunch,   ncclRmaProxyPutLaunch);
ASSERT_HOOK_MATCHES_PROD(g_rmaCePutLaunch,      ncclRmaCePutLaunch);
ASSERT_HOOK_MATCHES_PROD(g_rmaProxyWaitLaunch,  ncclRmaProxyWaitLaunch);
ASSERT_HOOK_MATCHES_PROD(g_rmaCeWaitLaunch,     ncclRmaCeWaitLaunch);
ASSERT_HOOK_MATCHES_PROD(g_cuStreamBatchMemOp,  ncclCuStreamBatchMemOp);
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaInitialized
ASSERT_HOOK_MATCHES_PROD(g_rmaInitialized,      ncclRmaInitialized);
#endif
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaProxyWorldToPeer
ASSERT_HOOK_MATCHES_PROD(g_rmaProxyWorldToPeer, ncclRmaProxyWorldToPeer);
#endif

#undef ASSERT_HOOK_MATCHES_PROD

// ---------------------------------------------------------------------------
// Hook defaults
// ---------------------------------------------------------------------------

static bool DefaultRmaCircularBufEmpty(struct ncclRmaProxyCtx* ctx, int peer) {
  // Empty when the consumer index has caught up to the producer index. Use
  // exact equality rather than production's `>=` so the fake does not bake in
  // production's latent wraparound bug: once pi wraps past 2^32 while ci has
  // not, `ci >= pi` would spuriously report empty with descriptors still live.
  // (The production fix belongs in rma_proxy_launch.cc: `(pi - ci) == 0`.)
  return ctx->cis[peer] == ctx->pis[peer];
}

static ncclResult_t DefaultRmaDestroyDesc(struct ncclComm* /*comm*/,
                                          struct ncclRmaProxyDesc** desc) {
  *desc = nullptr;
  return ncclSuccess;
}

std::function<bool(struct ncclRmaProxyCtx* ctx, int peer)>
    g_rmaCircularBufEmpty = DefaultRmaCircularBufEmpty;

static ncclResult_t DefaultRmaLaunch(struct ncclComm* /*comm*/, struct ncclKernelPlan* /*plan*/,
                                     hipStream_t /*stream*/) {
  return ncclSuccess;
}

std::function<ncclResult_t(struct ncclComm* comm, struct ncclRmaProxyDesc** desc)>
    g_rmaDestroyDesc = DefaultRmaDestroyDesc;

std::function<ncclResult_t(struct ncclComm*, struct ncclKernelPlan*, hipStream_t)>
    g_rmaProxyPutLaunch = DefaultRmaLaunch;

std::function<ncclResult_t(struct ncclComm*, struct ncclKernelPlan*, hipStream_t)>
    g_rmaCePutLaunch = DefaultRmaLaunch;

std::function<ncclResult_t(struct ncclComm*, struct ncclKernelPlan*, hipStream_t)>
    g_rmaProxyWaitLaunch = DefaultRmaLaunch;

std::function<ncclResult_t(struct ncclComm*, struct ncclKernelPlan*, hipStream_t)>
    g_rmaCeWaitLaunch = DefaultRmaLaunch;

// ncclRmaInitialized (src/rma/rma.cc): false matches a comm whose RMA resources were never set up.
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaInitialized
static bool DefaultRmaInitialized(struct ncclComm*) { return false; }
std::function<bool(struct ncclComm*)> g_rmaInitialized = DefaultRmaInitialized;
#endif

// ncclRmaProxyWorldToPeer (src/rma/rma_proxy.cc): with comm->rmaBaseStride == 1 (one rail spanning every rank,
// the only layout these tests build) the real mapping is the identity for every in-range world rank. Tests that
// need a rail mapping or a rejected rank install their own.
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaProxyWorldToPeer
static ncclResult_t DefaultRmaProxyWorldToPeer(const struct ncclRmaProxyCtx*, int worldRank, int* peer) {
  *peer = worldRank;
  return ncclSuccess;
}
std::function<ncclResult_t(const struct ncclRmaProxyCtx*, int, int*)> g_rmaProxyWorldToPeer =
    DefaultRmaProxyWorldToPeer;
#endif

// ---------------------------------------------------------------------------
// Externals the compiled TU links against
// ---------------------------------------------------------------------------

bool ncclRmaProxyCircularBufEmpty(struct ncclRmaProxyCtx* ctx, int peer) {
  return g_rmaCircularBufEmpty(ctx, peer);
}

ncclResult_t ncclRmaProxyDestroyDesc(struct ncclComm* comm, struct ncclRmaProxyDesc** desc) {
  return g_rmaDestroyDesc(comm, desc);
}

ncclResult_t ncclRmaProxyWaitLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                    hipStream_t stream) {
  return g_rmaProxyWaitLaunch(comm, plan, stream);
}

ncclResult_t ncclRmaCeWaitLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                 hipStream_t stream) {
  return g_rmaCeWaitLaunch(comm, plan, stream);
}

ncclResult_t ncclRmaProxyPutLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                   hipStream_t stream) {
  return g_rmaProxyPutLaunch(comm, plan, stream);
}

ncclResult_t ncclRmaCePutLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                hipStream_t stream) {
  return g_rmaCePutLaunch(comm, plan, stream);
}

// Omitted where the target compiles the real rma.cc as its unit under test and defines this itself.
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaInitialized
bool ncclRmaInitialized(struct ncclComm* comm) { return g_rmaInitialized(comm); }
#endif

// Omitted where the target compiles the real rma_proxy.cc (rccl-UnitTestsMicroRmaProxy).
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaProxyWorldToPeer
ncclResult_t ncclRmaProxyWorldToPeer(const struct ncclRmaProxyCtx* ctx, int worldRank, int* peer) {
  return g_rmaProxyWorldToPeer(ctx, worldRank, peer);
}
#endif

// ---------------------------------------------------------------------------
// Reset
// ---------------------------------------------------------------------------

static ncclResult_t DefaultCuStreamBatchMemOp(hipStream_t, unsigned int,
                                              hipStreamBatchMemOpParams*) {
  FailLoudUnfaked("rma_fakes", "ncclCuStreamBatchMemOp");
}
std::function<ncclResult_t(hipStream_t, unsigned int, hipStreamBatchMemOpParams*)>
    g_cuStreamBatchMemOp = DefaultCuStreamBatchMemOp;

ncclResult_t ncclCuStreamBatchMemOp(hipStream_t stream, unsigned int numOps,
                                    hipStreamBatchMemOpParams* batchParams) {
  return g_cuStreamBatchMemOp(stream, numOps, batchParams);
}

// The rest of rma_proxy_launch.cc, reached by ce_coll.cc: floors unless a RmaProxyLaunchLog is installed.
RmaProxyLaunchLog* g_rmaProxyLaunchLog = nullptr;

namespace {

constexpr uint64_t kTagMark = 0xF1ull << 56;
constexpr int kTagOpShift = 40;
constexpr uint64_t kTagIdMask = (1ull << kTagOpShift) - 1;

RmaProxyLaunchLog& LaunchLog(const char* symbol) {
  if (g_rmaProxyLaunchLog == nullptr) {
    FailLoudUnfaked("rma_fakes", symbol);
  }
  return *g_rmaProxyLaunchLog;
}

bool IsPersistent(const struct ncclRmaProxyDesc* desc) { return desc->persistPlan != nullptr || desc->captured; }

// Counts a descriptor filled from or enqueued on a context other than the one it was built on.
void CheckBuildCtx(RmaProxyLaunchLog& log, const struct ncclRmaProxyCtx* ctx, const struct ncclRmaProxyDesc* desc) {
  auto it = log.descCtx.find(desc);
  if (it == log.descCtx.end() || it->second != ctx) {
    ++log.ctxMismatches;
  }
}

void WriteTag(hipStreamBatchMemOpParams* param, RmaProxyLaunchLog::MemOp op, uint64_t id) {
  *param = {};
  param->writeValue.operation = hipStreamMemOpWriteValue64;
  param->writeValue.address = reinterpret_cast<hipDeviceptr_t>(RmaProxyLaunchLog::Tag(op, static_cast<int>(id)));
}

void WaitTag(hipStreamBatchMemOpParams* param, RmaProxyLaunchLog::MemOp op, uint64_t id) {
  *param = {};
  param->waitValue.operation = hipStreamMemOpWaitValue64;
  param->waitValue.address = reinterpret_cast<hipDeviceptr_t>(RmaProxyLaunchLog::Tag(op, static_cast<int>(id)));
}

ncclResult_t RequireType(const struct ncclRmaProxyDesc* desc, ncclRmaDescType_t type) {
  return desc->rmaDescType == type ? ncclSuccess : ncclInternalError;
}

}  // namespace

uint64_t RmaProxyLaunchLog::Tag(MemOp op, int id) {
  return kTagMark | (static_cast<uint64_t>(op) << kTagOpShift) | static_cast<uint64_t>(id);
}
bool RmaProxyLaunchLog::IsTag(uint64_t address) { return (address & (0xFFull << 56)) == kTagMark; }
RmaProxyLaunchLog::MemOp RmaProxyLaunchLog::Op(uint64_t address) {
  return static_cast<MemOp>((address & ~kTagMark) >> kTagOpShift);
}
int RmaProxyLaunchLog::Id(uint64_t address) { return static_cast<int>(address & kTagIdMask); }

RmaProxyLaunchLog::~RmaProxyLaunchLog() {
  for (struct ncclRmaProxyDesc* desc : enqueued) {
    if (desc->rmaDescType == ncclRmaDescTypeWaitSignal) {
      free(desc->waitSignal.waitPeers);
      free(desc->waitSignal.waitSignals);
      free(desc->waitSignal.waitSignalIdxs);
    } else if (desc->rmaDescType == ncclRmaDescTypePutSignalGroup) {
      free(desc->putSignalGroup.ops);
    }
    free(desc);
  }
}

// srcHandle stands in for the context's MR handle, so the group builder can check every op shares its context.
ncclResult_t ncclRmaProxyPutBuildOp(struct ncclComm*, struct ncclRmaProxyCtx* rmaProxyCtx, int, bool,
                                    struct ncclDevrWindow*, size_t srcOff, struct ncclDevrWindow*, size_t dstOff,
                                    size_t size, int peer, int signalIdx, ncclSignalMode_t signalMode,
                                    struct ncclRmaPutSignalOp* op) {
  LaunchLog("ncclRmaProxyPutBuildOp").puts.push_back({rmaProxyCtx, peer, size, signalMode, signalIdx});
  op->srcOff = srcOff;
  op->srcHandle = rmaProxyCtx;
  op->dstOff = dstOff;
  op->size = size;
  op->targetRank = peer;
  return ncclSuccess;
}
ncclResult_t ncclRmaProxyPutGroupBuildDesc(struct ncclComm*, struct ncclRmaProxyCtx* rmaProxyCtx,
                                           struct ncclKernelPlan* plan, int nOps, struct ncclRmaPutSignalOp** ops, int,
                                           struct ncclRmaProxyDesc* desc) {
  RmaProxyLaunchLog& log = LaunchLog("ncclRmaProxyPutGroupBuildDesc");
  for (int i = 0; i < nOps; i++) {
    log.ctxMismatches += (*ops)[i].srcHandle != rmaProxyCtx ? 1 : 0;
  }
  desc->rmaDescType = ncclRmaDescTypePutSignalGroup;
  desc->putSignalGroup.nOps = nOps;
  desc->putSignalGroup.ops = *ops;
  *ops = nullptr;
  desc->persistPlan = plan->persistent ? plan : nullptr;
  desc->opSeq = log.putGroups++;
  log.descCtx[desc] = rmaProxyCtx;
  return ncclSuccess;
}
ncclResult_t ncclRmaProxyWaitBuildDesc(struct ncclComm*, struct ncclRmaProxyCtx* rmaProxyCtx,
                                       struct ncclKernelPlan* plan, int npeers, int** peers, int** nsignals,
                                       int** signalIdxs, struct ncclRmaProxyDesc* desc) {
  RmaProxyLaunchLog& log = LaunchLog("ncclRmaProxyWaitBuildDesc");
  desc->rmaDescType = ncclRmaDescTypeWaitSignal;
  desc->waitSignal.npeers = npeers;
  desc->waitSignal.waitPeers = *peers;
  desc->waitSignal.waitSignals = *nsignals;
  desc->waitSignal.waitSignalIdxs = *signalIdxs;
  *peers = nullptr;
  *nsignals = nullptr;
  *signalIdxs = nullptr;
  desc->persistPlan = plan->persistent ? plan : nullptr;
  desc->opSeq = log.waits.size();
  log.descCtx[desc] = rmaProxyCtx;
  const struct ncclRmaWaitSignalOp& w = desc->waitSignal;
  log.waits.push_back({rmaProxyCtx, std::vector<int>(w.waitPeers, w.waitPeers + npeers),
                       std::vector<int>(w.waitSignals, w.waitSignals + npeers),
                       std::vector<int>(w.waitSignalIdxs, w.waitSignalIdxs + npeers)});
  return ncclSuccess;
}

// Production memop counts: a persistent wait is a start, a done and a reset; a non-persistent one is a done per peer.
int ncclRmaProxyPutGroupStartNumOps(bool) {
  LaunchLog("ncclRmaProxyPutGroupStartNumOps");
  return 1;
}
ncclResult_t ncclRmaProxyPutGroupStartParams(struct ncclRmaProxyDesc* desc, hipStreamBatchMemOpParams* params) {
  LaunchLog("ncclRmaProxyPutGroupStartParams");
  WriteTag(&params[0], RmaProxyLaunchLog::MemOp::kPutStart, desc->opSeq);
  return RequireType(desc, ncclRmaDescTypePutSignalGroup);
}
int ncclRmaProxyPutGroupDoneNumOps(bool persistent) {
  LaunchLog("ncclRmaProxyPutGroupDoneNumOps");
  return persistent ? 2 : 1;
}
ncclResult_t ncclRmaProxyPutGroupDoneParams(struct ncclRmaProxyDesc* desc, hipStreamBatchMemOpParams* params) {
  LaunchLog("ncclRmaProxyPutGroupDoneParams");
  WaitTag(&params[0], RmaProxyLaunchLog::MemOp::kPutDone, desc->opSeq);
  if (IsPersistent(desc)) {
    WriteTag(&params[1], RmaProxyLaunchLog::MemOp::kPutReset, desc->opSeq);
  }
  return RequireType(desc, ncclRmaDescTypePutSignalGroup);
}
int ncclRmaProxyWaitStartNumOps(const struct ncclRmaProxyDesc* desc) {
  LaunchLog("ncclRmaProxyWaitStartNumOps");
  return IsPersistent(desc) ? 1 : 0;
}
ncclResult_t ncclRmaProxyWaitStartParams(struct ncclRmaProxyDesc* desc, hipStreamBatchMemOpParams* params) {
  LaunchLog("ncclRmaProxyWaitStartParams");
  if (IsPersistent(desc)) {
    WriteTag(&params[0], RmaProxyLaunchLog::MemOp::kWaitStart, desc->opSeq);
  }
  return RequireType(desc, ncclRmaDescTypeWaitSignal);
}
int ncclRmaProxyWaitDoneNumOps(const struct ncclRmaProxyDesc* desc) {
  LaunchLog("ncclRmaProxyWaitDoneNumOps");
  return IsPersistent(desc) ? 2 : desc->waitSignal.npeers;
}
ncclResult_t ncclRmaProxyWaitDoneParams(struct ncclRmaProxyCtx* rmaProxyCtx, struct ncclRmaProxyDesc* desc,
                                        hipStreamBatchMemOpParams* params) {
  RmaProxyLaunchLog& log = LaunchLog("ncclRmaProxyWaitDoneParams");
  CheckBuildCtx(log, rmaProxyCtx, desc);
  if (IsPersistent(desc)) {
    WaitTag(&params[0], RmaProxyLaunchLog::MemOp::kWaitDone, desc->opSeq);
    WriteTag(&params[1], RmaProxyLaunchLog::MemOp::kWaitReset, desc->opSeq);
  } else {
    for (int i = 0; i < desc->waitSignal.npeers; i++) {
      WaitTag(&params[i], RmaProxyLaunchLog::MemOp::kWaitDone, desc->opSeq);
    }
  }
  return RequireType(desc, ncclRmaDescTypeWaitSignal);
}
int ncclRmaProxyWaitNumStreamOps(const struct ncclRmaProxyDesc* desc) {
  return ncclRmaProxyWaitStartNumOps(desc) + ncclRmaProxyWaitDoneNumOps(desc);
}
ncclResult_t ncclRmaProxyWaitParams(struct ncclRmaProxyCtx* rmaProxyCtx, struct ncclRmaProxyDesc* desc,
                                    hipStreamBatchMemOpParams* params) {
  ncclResult_t ret = ncclRmaProxyWaitStartParams(desc, params);
  if (ret != ncclSuccess) {
    return ret;
  }
  return ncclRmaProxyWaitDoneParams(rmaProxyCtx, desc, params + ncclRmaProxyWaitStartNumOps(desc));
}
ncclResult_t ncclRmaProxyEnqueueDesc(struct ncclRmaProxyCtx* rmaProxyCtx, struct ncclRmaProxyDesc** desc) {
  RmaProxyLaunchLog& log = LaunchLog("ncclRmaProxyEnqueueDesc");
  CheckBuildCtx(log, rmaProxyCtx, *desc);
  log.enqueued.push_back(*desc);
  *desc = nullptr;
  return ncclSuccess;
}

void ResetRmaFakes() {
  g_rmaCircularBufEmpty = DefaultRmaCircularBufEmpty;
  g_rmaDestroyDesc      = DefaultRmaDestroyDesc;
  g_rmaProxyPutLaunch   = DefaultRmaLaunch;
  g_rmaCePutLaunch      = DefaultRmaLaunch;
  g_rmaProxyWaitLaunch  = DefaultRmaLaunch;
  g_rmaCeWaitLaunch     = DefaultRmaLaunch;
  g_cuStreamBatchMemOp  = DefaultCuStreamBatchMemOp;
  g_rmaProxyLaunchLog   = nullptr;
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaInitialized
  g_rmaInitialized      = DefaultRmaInitialized;
#endif
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaProxyWorldToPeer
  g_rmaProxyWorldToPeer = DefaultRmaProxyWorldToPeer;
#endif
}
