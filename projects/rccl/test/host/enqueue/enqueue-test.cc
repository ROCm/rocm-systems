/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/enqueue.cc: the UUT is #include'd, so static
// helpers are directly callable.
//
// LINE-NUMBER BASE: every `enqueue.cc:NNNN` citation in these tests refers to
// src/enqueue/enqueue.cc as committed, NOT to the hipified copy this TU compiles.
// Hipify inserts one line near the top, so add 1 when navigating
// build/hipify/src/enqueue/enqueue.cc.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "../common/LogCapture.hpp"
#include "ScopedHook.h"
#include "fakes/enqueue_test_deps.h"
#include "fakes/strongstream_stubs.h"

// alloc.h first, so its macros are visible to be #undef'd before enqueue.cc's
// transitive includes see them.
#include "alloc.h"

#include "fakes/param_redirect.h"  // redirects NCCL_PARAM and both RCCL_PARAM spellings

#include "fakes/nvtx_redirect.h"  // neuter / block nvtx.h before enqueue.cc includes it

// ---------------------------------------------------------------------------
// enqueue.cc:28 includes "common.h", which resolves to src/device/common.h -- a
// DEVICE header. Under --offload-host-only it cannot compile on its own terms
// (extern __shared__ variables; undeclared insert_random_delay_per_warp).
//
// As of this change, the only declaration enqueue.cc uses from it is the six
// ncclDevKernel_Generic_N kernels whose ADDRESSES populate ncclKerns[] at
// enqueue.cc:53. On every path this binary covers, the only use is
// `plan->kernelFn = ncclKerns[i].kernelFn` -- an opaque void* that is stored and
// nothing more. That is a statement about COVERAGE, not about enqueue.cc, which
// does dereference these addresses elsewhere: ncclInitKernelsForDevice (:110)
// passes them to cudaFuncGetAttributes (:115) and cudaFuncSetAttribute (:121),
// and ncclLaunchKernel (:2218) reads plan->kernelFn back to launch it. No
// covered path reaches any of those three, which is what makes the substitution
// safe today; a test that reaches one invalidates it. So we pre-set the device
// header's own include guard to neuter it and supply those six symbols as
// ordinary host functions.
//
// LIMITS OF THIS SUBSTITUTION -- read before relying on it:
//   * These are host functions, NOT __global__ declarations with the production
//     grid-constant annotation. This binary therefore CANNOT validate the real
//     kernel declarations, their symbols, or the host/device ABI. It exercises
//     host-side table indexing only; kernel-table integrity belongs to a
//     device-linked build.
//   * Neutering the whole header changes the include environment for the rest of
//     the TU. If enqueue.cc later needs another declaration from device/common.h,
//     the build may keep working only because something arrives transitively.
//     A compile error here is the expected signal to revisit this shim -- do not
//     paper over it by adding another local definition.
//
// Pre-setting another header's guard is the same technique init-test.cc uses for
// the nvtx.h / nvtx_stub.h nccl_domain collision.
// ---------------------------------------------------------------------------
#define NCCL_DEVICE_COMMON_H_
// ncclDevKernelArgsDefaultStorage comes from src/include/device.h, already in
// scope via fakes/enqueue_test_deps.h -> sym_kernels.h (enqueue.cc itself is only
// included later). The generated device_table.h is NOT needed here.
void ncclDevKernel_Generic_1(ncclDevKernelArgsDefaultStorage) {}
void ncclDevKernel_Generic_2(ncclDevKernelArgsDefaultStorage) {}
void ncclDevKernel_Generic_4(ncclDevKernelArgsDefaultStorage) {}
void ncclDevKernel_Generic_8(ncclDevKernelArgsDefaultStorage) {}
void ncclDevKernel_Generic_16(ncclDevKernelArgsDefaultStorage) {}
void ncclDevKernel_Generic_32(ncclDevKernelArgsDefaultStorage) {}

// ENQUEUE_CC_PATH is ${PROJECT_BINARY_DIR}/hipify/src/enqueue/enqueue.cc -- hipify
// keeps the src/enqueue/ directory layout.
#include ENQUEUE_CC_PATH

// Link-only floor for ncclLaunchPrepare tests that stop immediately after plan
// construction. None of these paths executes before the test seam returns.
ncclResult_t scheduleRmaTasksToPlan(struct ncclComm*, struct ncclKernelPlan*) { return ncclInternalError; }
hipError_t hipLaunchHostFunc(hipStream_t, hipHostFn_t, void*) { return hipErrorInvalidValue; }

class EnqueueMicrotest : public ::testing::Test {
 protected:
  // Reset in BOTH, not just TearDown. TearDown alone leaves the first test
  // executed running against static-initialiser state rather than reset state --
  // which test that is depends on --gtest_shuffle. Those two states happen to be
  // identical for every global in the reset closure today, but nothing enforces
  // that, and SetUp costs one line to stop relying on it. It also means a future
  // second fixture in this binary cannot inherit a dirty process.
  void SetUp() override {
    ResetEnqueueTestDeps();
#ifdef RCCL_TEST_ENQUEUE_HOOKS
    g_rcclScheduleCollEstimateVisits = 0;
    g_rcclLaunchPrepareStopAfterPlanning = false;
#endif
  }
  void TearDown() override {
    ResetEnqueueTestDeps();
#ifdef RCCL_TEST_ENQUEUE_HOOKS
    g_rcclScheduleCollEstimateVisits = 0;
    g_rcclLaunchPrepareStopAfterPlanning = false;
#endif
  }
};

// ---------------------------------------------------------------------------
// The tests live in enqueue-test.d/, one file per functional area of enqueue.cc.
// Helpers used by more than one of those files live in enqueue-test-scenes.inc.
// CMake globs enqueue-test.d/*.inc into ENQUEUE_TEST_CASES_INC, so a new file
// joins this binary without a build-system edit. See README.md.
// ---------------------------------------------------------------------------
#include "enqueue-test-scenes.inc"

#include ENQUEUE_TEST_CASES_INC

struct Pick78ba0dfb70 {
  ncclResult_t result;
  std::tuple<int, int> algoProto;
  int protoHookCalls;
  int costQueries;
  int nMaxChannels;
};

using AlgoInfoEntry78ba0dfb70 = ncclResult_t (*)(struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                                 ncclSimInfo_t*);

constexpr size_t kAllReduce4MiB78ba0dfb70 = size_t(1) << 20;  // floats
constexpr size_t kAllReduce1MiB78ba0dfb70 = size_t(1) << 18;  // floats, below the pivot rings' cutoff
constexpr size_t kGfx950Window78ba0dfb70 = 256;              // 1 KiB, inside gfx950's Tree/LL window
constexpr int kRemoteFlushChannels78ba0dfb70 = 8;

// Costs one task on a fresh single-node comm of arch gcn, where (cheapAlgo, cheapProto) is the cheapest cell.
static Pick78ba0dfb70 PickAlgo78ba0dfb70(const char* gcn, ncclFunc_t func, size_t count, rcclTuningMask algMask,
                                         int force, int cheapAlgo, int cheapProto,
                                         AlgoInfoEntry78ba0dfb70 entry = getAlgoInfo,
                                         void (*prepare)(ncclComm*) = nullptr) {
  AlgoInfoComm cc;
  SetSingleGpuArch(&cc.base.topo(), gcn);
  if (prepare) prepare(cc.get());
  ScriptCellTime(cheapAlgo, cheapProto, 1.0f, 5.0f);
  g_topoGetAlgoTimeCalls = 0;
  g_rcclUpdateCollectiveProtocolCalls = 0;
  ncclTaskColl task = CostTask(func);
  task.count = count;
  task.algMask = algMask;
  task.forceAlgSelection = force;
  ncclResult_t result = entry(cc.get(), &task, /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, nullptr);
  return {result, std::make_tuple(static_cast<int>(task.algorithm), static_cast<int>(task.protocol)),
          g_rcclUpdateCollectiveProtocolCalls, g_topoGetAlgoTimeCalls, static_cast<int>(task.nMaxChannels)};
}

static void ThirtyTwoChannels78ba0dfb70(ncclComm* comm) { comm->nChannels = 32; }
static void PivotRings78ba0dfb70(ncclComm* comm) {
  comm->nChannels = 32;
  comm->topo->pivotA2ANumBiRings = 3;
}
static void TreeDefined78ba0dfb70(ncclComm* comm) {
  comm->nChannels = 32;
  comm->topo->treeDefined = 1;
}

// Fake of the gfx120x protocol table at these sizes: whatever was chosen becomes SIMPLE.
static void RewriteProtocolToSimple78ba0dfb70() {
  g_rcclUpdateCollectiveProtocol = [](struct ncclComm*, size_t const&, struct ncclTaskColl* task) {
    task->protocol = NCCL_PROTO_SIMPLE;
  };
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedTreeMaskGfx1201AllReduce) {
  // Unnamed RING_SIMPLE is cheapest, so only the filter makes TREE_SIMPLE win the argmin.
  Pick78ba0dfb70 gfx1201TreePick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  ASSERT_EQ(ncclSuccess, gfx1201TreePick.result);
  ASSERT_LT(0, gfx1201TreePick.costQueries);
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), gfx1201TreePick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedTreeMaskGfx1200AllReduce) {
  Pick78ba0dfb70 gfx1200TreePick =
      PickAlgo78ba0dfb70("gfx1200", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  Pick78ba0dfb70 gfx950TreeSimplePick =
      PickAlgo78ba0dfb70("gfx950", ncclFuncAllReduce, kGfx950Window78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  ASSERT_EQ(std::make_tuple(ncclSuccess, ncclSuccess), std::make_tuple(gfx1200TreePick.result, gfx950TreeSimplePick.result));
  EXPECT_EQ(std::make_tuple(std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE)), std::make_tuple(gfx1200TreePick.algoProto, gfx950TreeSimplePick.algoProto));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedTreeLlProtoHookGfx1201) {
  RewriteProtocolToSimple78ba0dfb70();
  Pick78ba0dfb70 treeLlHookPick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_LL), 1, NCCL_ALGO_TREE, NCCL_PROTO_LL);
  ASSERT_EQ(std::make_tuple(ncclSuccess, 1), std::make_tuple(treeLlHookPick.result, treeLlHookPick.protoHookCalls));
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_LL), treeLlHookPick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedRingLlProtoHookAllReduce) {
  // The remote-flush channel count belongs to the reverted hook pick, so it must go with it.
  RewriteProtocolToSimple78ba0dfb70();
  g_rcclUpdateRemoteFlushAlgoProtoChannels = kRemoteFlushChannels78ba0dfb70;
  Pick78ba0dfb70 ringLlAllReducePick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_LL), 1, NCCL_ALGO_RING, NCCL_PROTO_LL, getAlgoInfo,
                         ThirtyTwoChannels78ba0dfb70);
  ASSERT_EQ(std::make_tuple(ncclSuccess, 1), std::make_tuple(ringLlAllReducePick.result, ringLlAllReducePick.protoHookCalls));
  EXPECT_EQ(std::make_tuple(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_LL), 32), std::make_tuple(ringLlAllReducePick.algoProto, ringLlAllReducePick.nMaxChannels));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedRingLlProtoHookAllGather) {
  RewriteProtocolToSimple78ba0dfb70();
  Pick78ba0dfb70 ringLlAllGatherPick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllGather, size_t(1) << 19,
                         GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_LL), 1, NCCL_ALGO_RING, NCCL_PROTO_LL);
  ASSERT_EQ(std::make_tuple(ncclSuccess, 1), std::make_tuple(ringLlAllGatherPick.result, ringLlAllGatherPick.protoHookCalls));
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_LL), ringLlAllGatherPick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedRingSimpleGfx950AllReduce) {
  // Unnamed TREE_LL, the window's own choice, is cheapest.
  Pick78ba0dfb70 gfx950RingSimplePick =
      PickAlgo78ba0dfb70("gfx950", ncclFuncAllReduce, kGfx950Window78ba0dfb70,
                         GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_TREE, NCCL_PROTO_LL);
  ASSERT_EQ(ncclSuccess, gfx950RingSimplePick.result);
  ASSERT_LT(0, gfx950RingSimplePick.costQueries);
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), gfx950RingSimplePick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedSymkNoWindowAllReduce) {
  // The task reached general costing (no symmetric window), so no named kernel can run.
  Pick78ba0dfb70 symkForcedPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET), 1, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE);
  Pick78ba0dfb70 symkExportPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET), 1, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE,
                         ncclGetAlgoInfo);
  EXPECT_EQ(std::make_tuple(ncclInvalidArgument, ncclInvalidArgument, 0), std::make_tuple(symkForcedPick.result, symkExportPick.result, symkForcedPick.costQueries));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedMaskPivotRingAllReduce) {
  // gfx942 keeps getAlgoInfo's arch windows out; each named row is also the cheapest cell.
  Pick78ba0dfb70 pivotTreeSimplePick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE,
                         getAlgoInfo, PivotRings78ba0dfb70);
  Pick78ba0dfb70 pivotRingSimplePick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce1MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE,
                         getAlgoInfo, PivotRings78ba0dfb70);
  Pick78ba0dfb70 treeDefinedRingPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE,
                         getAlgoInfo, TreeDefined78ba0dfb70);
  ASSERT_EQ(std::make_tuple(ncclSuccess, ncclSuccess, ncclSuccess), std::make_tuple(pivotTreeSimplePick.result, pivotRingSimplePick.result, treeDefinedRingPick.result));
  EXPECT_EQ(std::make_tuple(std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE)), std::make_tuple(pivotTreeSimplePick.algoProto, pivotRingSimplePick.algoProto, treeDefinedRingPick.algoProto));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_AutoNaviAllReduceUsesRing) {
  Pick78ba0dfb70 autoPick = PickAlgo78ba0dfb70("gfx1200", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                                               rcclTuningMask(), 1, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE);
  Pick78ba0dfb70 unsatisfiedFallbackPick =
      PickAlgo78ba0dfb70("gfx1200", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_NVLS, NCCL_PROTO_SIMPLE), 0, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE);
  Pick78ba0dfb70 gfx950AutoPick = PickAlgo78ba0dfb70("gfx950", ncclFuncAllReduce, kGfx950Window78ba0dfb70,
                                                     rcclTuningMask(), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  Pick78ba0dfb70 pivotAutoPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70, rcclTuningMask(), 1, NCCL_ALGO_TREE,
                         NCCL_PROTO_SIMPLE, getAlgoInfo, PivotRings78ba0dfb70);
  Pick78ba0dfb70 treeDefinedAutoPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70, rcclTuningMask(), 1, NCCL_ALGO_RING,
                         NCCL_PROTO_SIMPLE, getAlgoInfo, TreeDefined78ba0dfb70);
  ASSERT_EQ(std::make_tuple(ncclSuccess, ncclSuccess, ncclSuccess, ncclSuccess, ncclSuccess), std::make_tuple(autoPick.result, unsatisfiedFallbackPick.result, gfx950AutoPick.result, pivotAutoPick.result, treeDefinedAutoPick.result));
  EXPECT_EQ(std::make_tuple(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_LL), std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE)), std::make_tuple(autoPick.algoProto, unsatisfiedFallbackPick.algoProto, gfx950AutoPick.algoProto, pivotAutoPick.algoProto, treeDefinedAutoPick.algoProto));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_EnvAlgoTreeNaviKeepsTree) {
  // NCCL_ALGO is cached in a function-local static, so only its forced[] half is modeled: the per-call TREE
  // mask is ignored and the Navi override still applies.
  Pick78ba0dfb70 envForcedPick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE,
                         getAlgoInfo, [](ncclComm* comm) { comm->tuningContext.forced[ncclFuncAllReduce] = 1; });
  ASSERT_EQ(ncclSuccess, envForcedPick.result);
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), envForcedPick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedRingMaskNaviStaysRing) {
  Pick78ba0dfb70 ringMaskPick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE);
  ASSERT_EQ(ncclSuccess, ringMaskPick.result);
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), ringMaskPick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedTreeMaskNonNaviKeepsTree) {
  Pick78ba0dfb70 gfx942TreePick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  ASSERT_EQ(ncclSuccess, gfx942TreePick.result);
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE), gfx942TreePick.algoProto);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_EmptyMaskProtoHookKeepsSimple) {
  RewriteProtocolToSimple78ba0dfb70();
  g_rcclUpdateRemoteFlushAlgoProtoChannels = kRemoteFlushChannels78ba0dfb70;
  Pick78ba0dfb70 emptyMaskHookPick =
      PickAlgo78ba0dfb70("gfx1201", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70, rcclTuningMask(), 1, NCCL_ALGO_TREE,
                         NCCL_PROTO_LL, getAlgoInfo, ThirtyTwoChannels78ba0dfb70);
  ASSERT_EQ(ncclSuccess, emptyMaskHookPick.result);
  EXPECT_EQ(std::make_tuple(std::make_tuple(NCCL_ALGO_RING, NCCL_PROTO_SIMPLE), 1, kRemoteFlushChannels78ba0dfb70), std::make_tuple(emptyMaskHookPick.algoProto, emptyMaskHookPick.protoHookCalls, emptyMaskHookPick.nMaxChannels));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedNvlsMaskStillRejected) {
  Pick78ba0dfb70 nvlsForcedPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         GeneralBit(NCCL_ALGO_NVLS, NCCL_PROTO_SIMPLE), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  ASSERT_LT(0, nvlsForcedPick.costQueries);
  EXPECT_EQ(ncclInvalidArgument, nvlsForcedPick.result);
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_SoftSymkNoWindowFallsBack) {
  Pick78ba0dfb70 softSymkPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET), 0, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE);
  Pick78ba0dfb70 softSymkExportPick =
      PickAlgo78ba0dfb70("gfx942", ncclFuncAllReduce, kAllReduce4MiB78ba0dfb70,
                         rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET), 0, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE,
                         ncclGetAlgoInfo);
  EXPECT_EQ(std::make_tuple(ncclSuccess, ncclSuccess, std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE)), std::make_tuple(softSymkPick.result, softSymkExportPick.result, softSymkPick.algoProto));
}

TEST_F(EnqueueMicrotest, Regression78ba0dfb70_ForcedTreeLlGfx950KeepsTreeLl) {
  Pick78ba0dfb70 gfx950TreeLlPick =
      PickAlgo78ba0dfb70("gfx950", ncclFuncAllReduce, kGfx950Window78ba0dfb70,
                         GeneralBit(NCCL_ALGO_TREE, NCCL_PROTO_LL), 1, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
  ASSERT_EQ(ncclSuccess, gfx950TreeLlPick.result);
  EXPECT_EQ(std::make_tuple(NCCL_ALGO_TREE, NCCL_PROTO_LL), gfx950TreeLlPick.algoProto);
}
