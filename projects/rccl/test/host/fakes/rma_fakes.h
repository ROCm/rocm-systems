/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Controllable seams for the non-static externals owned by rma_proxy_launch.cc
// and rma_ce.cc.
//
// The rma_ce.cc pair lives here rather than in a separate ce fakes file because
// rma.cc dispatches to both pairs from the same branch, and a test asserting the
// dispatch needs to install all four together.
//
// The network is not faked here -- it is a plain ncclRma_t function-pointer
// vtable that a test populates directly.
//
// Tests install per-test behaviour by overwriting a hook in a fixture's SetUp()
// and ResetRmaFakes() (called from TearDown()) restores the defaults so tests
// don't contaminate each other.

#ifndef RCCL_TEST_HOST_RMA_FAKES_H_
#define RCCL_TEST_HOST_RMA_FAKES_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "nccl.h"

struct ncclComm;
struct ncclKernelPlan;
struct ncclRmaProxyCtx;
struct ncclRmaProxyDesc;

// ncclRmaProxyCircularBufEmpty: default mirrors the production predicate
// (empty when consumer index has caught up to producer index, ci >= pi), so
// tests drive the pending scan simply by setting ctx->pis[peer]/ctx->cis[peer].
extern std::function<bool(struct ncclRmaProxyCtx* ctx, int peer)>
    g_rmaCircularBufEmpty;

// ncclRmaProxyDestroyDesc: default nulls the caller's slot (as production does)
// and returns ncclSuccess. Tests that want to observe destruction install a
// hook that records the destroyed descriptor.
extern std::function<ncclResult_t(struct ncclComm* comm,
                                  struct ncclRmaProxyDesc** desc)>
    g_rmaDestroyDesc;

// Launch seams for rma.cc's dispatch targets (real ones in rma_proxy_launch.cc
// / rma_ce.cc, which drag in the GPU stack). Default to ncclSuccess; tests hook
// them to record the stream, or to return an error and drive a NCCLCHECKGOTO.
extern std::function<ncclResult_t(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                  hipStream_t stream)>
    g_rmaProxyPutLaunch;

extern std::function<ncclResult_t(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                  hipStream_t stream)>
    g_rmaCePutLaunch;

extern std::function<ncclResult_t(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                  hipStream_t stream)>
    g_rmaProxyWaitLaunch;

extern std::function<ncclResult_t(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                  hipStream_t stream)>
    g_rmaCeWaitLaunch;

// ncclCuStreamBatchMemOp, from rma_proxy_launch.cc.
extern std::function<ncclResult_t(hipStream_t /*stream*/, unsigned int /*numOps*/,
                                  hipStreamBatchMemOpParams* /*batchParams*/)>
    g_cuStreamBatchMemOp;

// ncclRmaInitialized (src/rma/rma.cc): default false, matching a comm that never ran RMA init.
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaInitialized
extern std::function<bool(struct ncclComm*)> g_rmaInitialized;
#endif

// ncclRmaProxyWorldToPeer (src/rma/rma_proxy.cc): default is the identity mapping, the real answer for a
// single rail (comm->rmaBaseStride == 1). Absent where the target compiles the real rma_proxy.cc.
#ifndef RCCL_RMA_FAKES_OMIT_ncclRmaProxyWorldToPeer
extern std::function<ncclResult_t(const struct ncclRmaProxyCtx* /*ctx*/, int /*worldRank*/, int* /*peer*/)>
    g_rmaProxyWorldToPeer;
#endif

// Recording stand-in for the rma_proxy_launch.cc builders and memop fillers that the hierarchical CE collectives
// call. With g_rmaProxyLaunchLog unset every one of them fails loudly. Installed, they keep the production contract:
// builders take the caller's arrays, ncclRmaProxyEnqueueDesc takes the descriptor, and a wait emits one start and
// two done memops when persistent, else none and one per peer. Each memop a filler writes has Tag(op, id) as its
// address, so a g_cuStreamBatchMemOp hook reads a batch back with IsTag(), Op() and Id().
struct RmaProxyLaunchLog {
  enum class MemOp { kPutStart, kPutDone, kWaitStart, kWaitDone };
  struct Put {
    int ctx;
    int peer;
    size_t bytes;
  };
  struct Wait {
    const ncclRmaProxyCtx* ctx;
    std::vector<int> peers;
    std::vector<int> signals;
  };

  RmaProxyLaunchLog() = default;
  RmaProxyLaunchLog(const RmaProxyLaunchLog&) = delete;
  RmaProxyLaunchLog& operator=(const RmaProxyLaunchLog&) = delete;
  ~RmaProxyLaunchLog();  // frees the descriptors handed to ncclRmaProxyEnqueueDesc

  static uint64_t Tag(MemOp op, int id);
  static bool IsTag(uint64_t address);
  static MemOp Op(uint64_t address);
  static int Id(uint64_t address);

  std::vector<Put> puts;    // ncclRmaProxyPutBuildOp calls, in order
  std::vector<Wait> waits;  // ncclRmaProxyWaitBuildDesc calls; a wait descriptor's id is its index here
  int putGroups = 0;        // ncclRmaProxyPutGroupBuildDesc calls; a group descriptor's id counts from 0
  std::vector<ncclRmaProxyDesc*> enqueued;
};
extern RmaProxyLaunchLog* g_rmaProxyLaunchLog;

// Restore every hook in this file to its default. Call from fixture TearDown().
void ResetRmaFakes();

#endif  // RCCL_TEST_HOST_RMA_FAKES_H_
