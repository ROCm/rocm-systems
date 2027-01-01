/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/rccl_wrap.cc (AICOMRCCL-2195).
//
// Like init-test.cc / p2p-test.cc, this TU #includes the hipified
// unit-under-test source directly (via WRAP_CC_PATH) so its helpers become
// callable, links NO librccl/HIP, and satisfies every external symbol via
// fakes/wrap_fakes.cc.
//
// Covers every function in rccl_wrap.cc reachable in this binary's build
// configuration, through plain comm/topology setup (MakeCommWithArch below)
// plus a wide set of controllable seams: RCCL_PARAM/NCCL_PARAM via
// g_loadParam (fakes/param_redirect.h), the settable getenv/ncclGetEnv fake
// (fakes/env_fakes.cc), and this unit's own hooks for the CE/DDA/
// symmetric-kernel dependency chain (fakes/wrap_fakes.cc).
//
// Those hooks are what make the harder functions reachable at all:
// isSymmetricKernelRequested, the graph-capture probe, window/registration
// state, the CE availability trio, the DDA path selector, all 24
// per-collective DDA eligibility/blocks functions, the symk deep path, and
// the getAlgoInfo/rcclKernelPackedChannels plain-kernel fallback were
// abort() floors before. Making them controllable is what unblocks the
// top-level dispatchers -- the three rcclSelectXxx (AllReduce/AllGather/
// ReduceScatter), rcclHierarchicalAlgoInfo, rcclGetAlgoInfo,
// rcclGetCollImplInfo, and rcclSymkQuery/rcclSymKGetInfo's deep post-guard
// path.
//
// One deliberate, permanent exclusion: the WarpSpeed helpers under
// #ifdef ENABLE_WARP_SPEED are not compiled into this binary at all (the
// flag is off) -- no seam makes uncompiled code reachable, so this is out
// of scope for this binary's build configuration, not a gap.
//
// Mutation-tested directly against this file; residuals and equivalent
// mutants found along the way are documented at their own test below
// rather than here.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../common/LogCapture.hpp"                 // RcclUnitTesting::CaptureLog
#include "../common/ProcessIsolatedTestRunner.hpp"  // RUN_ISOLATED_TEST
#include "ScopedHook.h"                              // RAII install/restore for g_loadParam et al.
#include "fakes/dev_runtime_micro_fakes.h"           // g_devrBootstrapAllGather
#include "fakes/env_fakes.h"                         // SetMicroEnv/SetMicroEnvAbsent/ClearMicroEnv
#include "fakes/hier_host_fakes.h"                   // g_hostHierAllReduceEligible, g_hostHierEnsure
#include "fakes/hip_fakes.h"                         // g_hipGetLastError
#include "fakes/wrap_fakes.h"                        // rccl_wrap.cc's dependency seams
#include "graph/topo.h"                              // ncclTopoSystem/ncclTopoNode (MakeCommWithArch)

// RCCL_PARAM/NCCL_PARAM redirector: routes every generated rcclParamXxx()/
// ncclParamXxx() through g_loadParam on each call (no caching), so a test can
// flip one param's value between cases. fakes/param_redirect.h is the shared
// version of exactly this mechanism (init-test.cc / p2p-test.cc / enqueue-test.cc
// all use it), including the "RCCL_" + env convention the RCCL_PARAM arm needs.
// g_loadParam itself lives in fakes/nccl_fakes.h/.cc, already part of this
// binary -- declaring a second copy here would be a duplicate-symbol error.
#include "fakes/nccl_fakes.h"    // extern g_loadParam
#include "fakes/param_redirect.h"  // NCCL_PARAM/RCCL_PARAM -> g_loadParam
#include "fakes/rccl_arch_thresholds_fakes.h"  // g_archThresholdsTable (DPX vs SPX)

// WRAP_CC_PATH is defined by test/host/CMakeLists.txt as the hipified copy of
// src/rccl_wrap.cc, e.g. ${PROJECT_BINARY_DIR}/hipify/src/rccl_wrap.cc.
#include WRAP_CC_PATH

#include "dev_runtime_internal.h"

namespace {

auto PlannerPicksTreeLL() {
  return [](struct ncclComm*, struct ncclTaskColl* task, int, int, int, ncclSimInfo_t*) {
    task->algorithm = NCCL_ALGO_TREE;
    task->protocol = NCCL_PROTO_LL;
    task->nMaxChannels = 6;
    return ncclSuccess;
  };
}

// Zero-initialized heap ncclComm, mirroring MockComm.hpp's
// new-then-memset idiom (test/common/MockComm.hpp) without pulling in that
// header's <rccl/rccl.h> include, which targets the installed-package layout
// rather than this target's hipify-tree headers. Caller deletes.
//
// The void* cast is the compiler-recommended silencer for
// -Wnontrivial-memcall: ncclComm is not trivially copyable, so clang warns on
// a raw memset of it. Zeroing is still what this wants -- every field a test
// reads is a scalar or POD, and the tests set up exactly the ones they need.
ncclComm* MakeZeroedComm() {
  ncclComm* comm = new ncclComm();
  std::memset(static_cast<void*>(comm), 0, sizeof(ncclComm));
  return comm;
}

// Comm with a real one-GPU topology wired up, arch string settable -- mirrors
// test/common/MockComm.hpp's CreateMockComm, not included here for the same
// reason as above. archName is pointed at the same buffer as the topology
// node's gcn
// field -- both name the same GPU on a real comm, and this keeps the two
// consistent without a second allocation. Caller must DeleteCommWithArch.
ncclComm* MakeCommWithArch(const char* arch) {
  ncclComm* comm = MakeZeroedComm();
  comm->nRanks = 1;
  comm->nNodes = 1;
  comm->pxnDisable = RCCL_VALUE_UNSET;
  comm->p2pNetChunkSize = RCCL_VALUE_UNSET;
  auto* topo = new ncclTopoSystem();
  std::memset(topo, 0, sizeof(*topo));
  comm->topo = topo;
  topo->nodes[GPU].count = 1;
  std::strncpy(topo->nodes[GPU].nodes[0].gpu.gcn, arch, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn) - 1);
  topo->nodes[GPU].nodes[0].gpu.gcn[sizeof(topo->nodes[GPU].nodes[0].gpu.gcn) - 1] = '\0';
  comm->archName = topo->nodes[GPU].nodes[0].gpu.gcn;
  return comm;
}

// The single teardown for BOTH factories above, deliberately: MakeZeroedComm
// leaves comm->topo null, so `delete comm->topo` is a no-op there. Having one
// teardown that is correct for both removes the foot-gun of a plain
// `delete comm` on a MakeCommWithArch result silently leaking the
// ncclTopoSystem -- a leak nothing in this target's default configuration
// reports.
void DeleteCommWithArch(ncclComm* comm) {
  delete comm->topo;
  delete comm;
}

struct TestDevrWindows {
  TestDevrWindows(ncclComm* comm, const void* sendPtr, bool sendHasSysmem,
                  const void* recvPtr, bool recvHasSysmem) {
    memories[0].globalHasSysmemSegment = sendHasSysmem;
    memories[1].globalHasSysmemSegment = recvHasSysmem;
    windows[0].memory = &memories[0];
    windows[1].memory = &memories[1];
    sorted[0] = {reinterpret_cast<uintptr_t>(sendPtr), 1, &windows[0]};
    sorted[1] = {reinterpret_cast<uintptr_t>(recvPtr), 1, &windows[1]};
    if (sorted[1].userAddr < sorted[0].userAddr) std::swap(sorted[0], sorted[1]);
    comm->devrState.winSorted = sorted;
    comm->devrState.winSortedCount = 2;
  }

  ncclDevrMemory memories[2]{};
  ncclDevrWindow windows[2]{};
  ncclDevrWindowSorted sorted[2]{};
};

// Symmetric windows over [a, a + aSize) and [b, b + bSize), found by the real ncclDevrFindWindow.
struct SymmetricTestWindows {
  SymmetricTestWindows(ncclComm* comm, char* a, size_t aSize, char* b, size_t bSize) {
    char* bases[2] = {a, b};
    size_t sizes[2] = {aSize, bSize};
    for (int i = 0; i < 2; i++) {
      windows[i].userPtr = bases[i];
      windows[i].size = sizes[i];
      windows[i].winFlags = NCCL_WIN_COLL_SYMMETRIC;
      sorted[i] = {reinterpret_cast<uintptr_t>(bases[i]), sizes[i], &windows[i]};
    }
    if (sorted[1].userAddr < sorted[0].userAddr) std::swap(sorted[0], sorted[1]);
    comm->devrState.winSorted = sorted;
    comm->devrState.winSortedCount = 2;
  }

  ncclDevrWindow windows[2]{};
  ncclDevrWindowSorted sorted[2]{};
};

auto ForceParam(const char* name, int64_t value) {
  return [name = std::string(name), value](const char* env, int64_t defaultValue) {
    return std::strcmp(env, name.c_str()) == 0 ? value : defaultValue;
  };
}

// g_tuningCompute stub: picks id, and expects the symmetric query to be for func.
auto SelectSymkTuning(ncclFunc_t func, ncclSymkKernelId id, int maxChannels) {
  return [func, id, maxChannels](struct ncclTuningInput_t* in, struct ncclTuningResult_t* result) {
    EXPECT_EQ(func, in->func);
    result->symKernelId = id;
    result->maxChannels = maxChannels;
    return ncclSuccess;
  };
}

// g_tuningCompute stub: picks id, and records each query's symAligned16B in *aligned and counts it in *calls.
auto RecordAlignedTuning(ncclSymkKernelId id, int maxChannels, bool* aligned, int* calls = nullptr) {
  return [id, maxChannels, aligned, calls](struct ncclTuningInput_t* in, struct ncclTuningResult_t* result) {
    *aligned = in->symAligned16B;
    if (calls != nullptr) ++*calls;
    result->symKernelId = id;
    result->maxChannels = maxChannels;
    return ncclSuccess;
  };
}

// g_symkKernelIdIsTma stub: only `id` is a TDM kernel, so asking about any other id reads as non-TDM.
auto OnlyKernelIsTma(ncclSymkKernelId id) {
  return [id](int kernelId) { return kernelId == (int)id; };
}

// The hook pair every TDM-window test installs: symk is requested and available.
struct SymkRequestedHooks {
  ScopedHook<bool(struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*, bool)> requested{
      g_isSymmetricKernelRequested,
      [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*, bool) { return true; }};
  ScopedHook<bool(struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t)> available{
      g_symkAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; }};
};

// gfx1250 4-rank comm in one UALink domain, every tray fully linked; spansTrays puts it on more than one tray.
// Caller must DeleteCommWithArch.
ncclComm* MakeGfx1250TdmComm(const rcclArchThresholds* table, bool spansTrays) {
  ncclComm* comm = MakeCommWithArch("gfx1250");
  comm->archThresholds = table;
  comm->symmetricSupport = 1;
  comm->isAllDirectNvlink = true;
  comm->spansTrays = spansTrays;
  comm->MNNVL = 1;
  comm->nRanks = 4;
  comm->nvlDomainSize = 4;
  return comm;
}

}  // namespace

// ===========================================================================
// Navi protocol-selector helpers. The surrounding
// rcclUpdateCollectiveProtocol tests cover gfx110x/gfx120x recognition via the
// production prefix checks.
// ===========================================================================

// SingleNodeLLCutoffs[] is indexed directly by ncclFunc_t, so its ordering IS
// the oracle: assert the exact NCCL_PROTO_* value at each cutoff's boundary,
// not just "doesn't crash". A swapped table row (the canonical off-by-one for
// a lookup table like this) flips a boundary's proto without changing the
// return type or control flow, so return-code-only assertions cannot catch it.
TEST(WrapMicrotest, GetProtoForGfx120x_BroadcastCutoffBoundary) {
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx120x(ncclFuncBroadcast, 1536));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx120x(ncclFuncBroadcast, 1537));
}

TEST(WrapMicrotest, GetProtoForGfx120x_AllReduceCutoffBoundary) {
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx120x(ncclFuncAllReduce, 16384));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx120x(ncclFuncAllReduce, 16385));
}

// The three tests around this one probe rows 0 (Broadcast), 4 (AllReduce) and
// 5 (SendRecv) only, which is NOT enough to back the "a swapped row cannot
// escape" claim above: swapping the Reduce and AllGather rows
// (rccl_wrap.cc:96-97) leaves every one of those assertions passing, because
// neither row is ever queried. These two pairs close that hole -- Reduce and
// AllGather carry distinct cutoffs (8192 vs 98304), so a swap flips both.
// Rows 3 (ReduceScatter) and 6/7 (Send/Recv) share a cutoff with a row already
// pinned here, so a swap among them is genuinely unobservable through this
// function's return value.
TEST(WrapMicrotest, GetProtoForGfx120x_ReduceAndAllGatherCutoffBoundaries) {
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx120x(ncclFuncReduce, 8192));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx120x(ncclFuncReduce, 8193));
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx120x(ncclFuncAllGather, 98304));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx120x(ncclFuncAllGather, 98305));
}

// ncclFuncSend/Recv/SendRecv all carry a zero cutoff: any positive size falls
// straight to SIMPLE, and the only way to reach their LL arm is size == 0.
TEST(WrapMicrotest, GetProtoForGfx120x_ZeroCutoffFuncsOnlyLLAtZero) {
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx120x(ncclFuncSendRecv, 0));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx120x(ncclFuncSendRecv, 1));
}

// collectiveFunc >= the table's own extent (8 entries: Broadcast..Recv) takes
// the guard's false arm and returns the pre-set NCCL_PROTO_SIMPLE default
// unconditionally, regardless of sizePerRank. ncclFuncAlltoAll's enum value is
// past this table (added after the eight it was sized for).
//
// Residual: a `<` -> `<=` mutant of this guard is accepted, not fixed. At
// collectiveFunc == 8 exactly, the wrong branch reads SingleNodeLLCutoffs[8],
// one past the array's end -- undefined behavior, not a defined wrong value.
// Neither a value assertion nor -fsanitize=address reliably observes it in
// this build.
TEST(WrapMicrotest, GetProtoForGfx120x_FuncBeyondTable_DefaultsSimple) {
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx120x(ncclFuncAlltoAll, 1));
}

TEST(WrapMicrotest, GetProtoForGfx110x_CutoffBoundaries) {
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx110x(ncclFuncBroadcast, 1536));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncBroadcast, 1537));
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx110x(ncclFuncReduce, 1024));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncReduce, 1025));
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx110x(ncclFuncAllGather, 24756));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncAllGather, 24757));
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx110x(ncclFuncReduceScatter, 24756));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncReduceScatter, 24757));
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx110x(ncclFuncAllReduce, 65536));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncAllReduce, 65537));
  EXPECT_EQ(NCCL_PROTO_LL, rcclGetProtoForGfx110x(ncclFuncSendRecv, 0));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncSendRecv, 1));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGetProtoForGfx110x(ncclFuncAlltoAll, 1));
}

// ===========================================================================
// rcclCollSupportsRing -- static inline. rccl_wrap.cc:84-87.
// ===========================================================================

TEST(WrapMicrotest, CollSupportsRing_TrueForRingEligibleFuncs) {
  EXPECT_TRUE(rcclCollSupportsRing(ncclFuncAllReduce));
  EXPECT_TRUE(rcclCollSupportsRing(ncclFuncAllGather));
  EXPECT_TRUE(rcclCollSupportsRing(ncclFuncReduceScatter));
  EXPECT_TRUE(rcclCollSupportsRing(ncclFuncBroadcast));
  EXPECT_TRUE(rcclCollSupportsRing(ncclFuncReduce));
}

TEST(WrapMicrotest, CollSupportsRing_FalseForP2pAndAlltoall) {
  EXPECT_FALSE(rcclCollSupportsRing(ncclFuncSendRecv));
  EXPECT_FALSE(rcclCollSupportsRing(ncclFuncAlltoAll));
}

// ===========================================================================
// validHsaScratchEnvSetting -- no ncclComm at all, pure function of its four
// arguments. rccl_wrap.cc:1737-1750.
// ===========================================================================

TEST(WrapMicrotest, ValidHsaScratchEnv_ExplicitEnvOverridesEverything) {
  // hsaScratchEnv == "1" short-circuits true regardless of arch/version, even
  // values that would otherwise fail every arch-specific check below.
  EXPECT_TRUE(validHsaScratchEnvSetting("1", /*hipRuntimeVersion=*/0, /*firmwareVersion=*/0, "gfx950"));
}

TEST(WrapMicrotest, ValidHsaScratchEnv_Gfx950FirmwareBoundary) {
  EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 60443484, 24, "gfx950"));
  EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443484, 23, "gfx950"));
  // The check is an AND of two independent thresholds; the case above only
  // ever varies firmwareVersion, so it never proves the hipRuntimeVersion
  // side is checked at all.
  EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 0, 999, "gfx950"));
  // ...and 0-vs-60443484 alone only proves *some* runtime check exists, not
  // where its threshold sits: any mutant lowering the constant into
  // (0, 60443484) survives both. One below the real threshold pins it, the
  // same way 23/24 pins the firmware side.
  EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443483, 24, "gfx950"));
}

TEST(WrapMicrotest, ValidHsaScratchEnv_Gfx942FirmwareBoundary) {
  EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 60443484, 177, "gfx942"));
  EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443484, 176, "gfx942"));
  EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 0, 999, "gfx942"));
}

TEST(WrapMicrotest, ValidHsaScratchEnv_UnlistedArchDefaultsTrue) {
  EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 0, 0, "gfx1100"));
}

TEST(WrapMicrotest, ValidHsaScratchEnv_EnvSetButNotOne_FallsThroughToArchCheck) {
  // "0" fails the strcmp(..., "1") == 0 check, so this exercises the
  // hsaScratchEnvSet==false branch of the OR just as much as nullptr does --
  // distinct from ValidHsaScratchEnv_Gfx950FirmwareBoundary only in showing
  // that a non-"1" string takes the same path as "unset".
  EXPECT_FALSE(validHsaScratchEnvSetting("0", 60443484, 23, "gfx950"));
}

// ===========================================================================
// rcclIsArchSupportedForFunc -- no ncclComm; takes ncclTaskColl* + archName.
// rccl_wrap.cc:1753-1773. Should match get_arch_guard() in generate.py per
// the production comment -- out of scope here (Python, not host-C++-testable
// from this binary).
// ===========================================================================

namespace {
ncclTaskColl MakeTask(int protocol, bool hasAcc) {
  ncclTaskColl task{};
  task.protocol = protocol;
  static int accSentinel = 0;
  task.acc = hasAcc ? &accSentinel : nullptr;
  return task;
}
}  // namespace

// rccl-UnitTestsMicroWrap always compiles this file with ENABLE_LL128
// (test/host/CMakeLists.txt), matching production librccl. The
// *_LL128_DisabledAtCompileTime arms are not part of that binary.
#if defined(ENABLE_LL128)
TEST(WrapMicrotest, IsArchSupportedForFunc_LL128_AccGatesOutGfx90a) {
  // With acc set, gfx90a is EXCLUDED from the LL128+acc allow-list (only
  // gfx942/gfx950/gfx1250) even though it IS allowed for LL128 without acc --
  // acc is not just an extra restriction on top of the non-acc set, it swaps
  // which archs are supported entirely.
  ncclTaskColl withAcc = MakeTask(NCCL_PROTO_LL128, /*hasAcc=*/true);
  ncclTaskColl noAcc = MakeTask(NCCL_PROTO_LL128, /*hasAcc=*/false);
  EXPECT_FALSE(rcclIsArchSupportedForFunc(&withAcc, "gfx90a"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&noAcc, "gfx90a"));
}

TEST(WrapMicrotest, IsArchSupportedForFunc_LL128_AccAllowsGfx942Gfx950Gfx1250) {
  // The positive side of the acc allow-list (gfx942/gfx950/gfx1250): the
  // AccGatesOutGfx90a test above only exercises archs that fall through this
  // OR-chain to false, so it never proves any of the three actually matches.
  // Each is tested individually since it's an OR-chain: matching later in the
  // chain doesn't prove an earlier member's own comparison ever ran.
  ncclTaskColl withAcc = MakeTask(NCCL_PROTO_LL128, /*hasAcc=*/true);
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&withAcc, "gfx942"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&withAcc, "gfx950"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&withAcc, "gfx1250"));
}

TEST(WrapMicrotest, IsArchSupportedForFunc_LL128_NoAcc_AllListedArchsAndUnsupported) {
  // noAcc allow-list is gfx942/gfx950/gfx90a/gfx1250; the AccGatesOutGfx90a
  // test above only ever matches on gfx90a (the third member), so gfx942 and
  // gfx950 -- the first two -- are otherwise never proven to match on their
  // own comparison. A completely unlisted arch closes the all-false side.
  ncclTaskColl noAcc = MakeTask(NCCL_PROTO_LL128, /*hasAcc=*/false);
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&noAcc, "gfx942"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&noAcc, "gfx950"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&noAcc, "gfx1250"));
  EXPECT_FALSE(rcclIsArchSupportedForFunc(&noAcc, "gfx1100"));
}
#else
TEST(WrapMicrotest, IsArchSupportedForFunc_LL128_DisabledAtCompileTime) {
  // ENABLE_LL128 not defined in this build config: the outer `if` still
  // matches on protocol == NCCL_PROTO_LL128, but its #else arm explicitly
  // sets `supported = false` -- not left at the `true` initializer. False
  // regardless of arch or acc, since the whole allow-list logic is compiled
  // out along with the #if block that would otherwise set it.
  ncclTaskColl withAcc = MakeTask(NCCL_PROTO_LL128, /*hasAcc=*/true);
  ncclTaskColl noAcc = MakeTask(NCCL_PROTO_LL128, /*hasAcc=*/false);
  EXPECT_FALSE(rcclIsArchSupportedForFunc(&withAcc, "gfx90a"));
  EXPECT_FALSE(rcclIsArchSupportedForFunc(&noAcc, "gfx942"));
}
#endif

TEST(WrapMicrotest, IsArchSupportedForFunc_NonLL128_AccRestrictsToGfx9xAnd1250) {
  ncclTaskColl withAcc = MakeTask(NCCL_PROTO_SIMPLE, /*hasAcc=*/true);
  EXPECT_FALSE(rcclIsArchSupportedForFunc(&withAcc, "gfx90a"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&withAcc, "gfx942"));
  // gfx950 and gfx1250 are this allow-list's later OR members; the gfx942
  // check above short-circuits before ever reaching either.
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&withAcc, "gfx950"));
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&withAcc, "gfx1250"));
}

TEST(WrapMicrotest, IsArchSupportedForFunc_NonLL128_NoAcc_AlwaysSupported) {
  // Neither guarded branch entered: `supported` stays at its `true`
  // initializer unconditionally.
  ncclTaskColl noAcc = MakeTask(NCCL_PROTO_SIMPLE, /*hasAcc=*/false);
  EXPECT_TRUE(rcclIsArchSupportedForFunc(&noAcc, "gfx90a"));
}

// ===========================================================================
// rcclGetAlgoName -- no ncclComm; pure lookup over `algo`.
// rccl_wrap.cc:586-637. Delegates to the real ncclAlgoToString() for native
// (< NCCL_NUM_ALGORITHMS) values; wrap_fakes.cc does NOT stub that function
// (it's genuinely faked with a faithful copy of collectives.cc's switch, to
// avoid pulling collectives.cc's DDA/sym/nvtx dependency chain into this
// lean binary -- see fakes/wrap_fakes.cc).
// ===========================================================================

TEST(WrapMicrotest, GetAlgoName_NegativeIsInvalidArgument) {
  const char* name = nullptr;
  EXPECT_EQ(ncclInvalidArgument, rcclGetAlgoName(-1, &name));
}

TEST(WrapMicrotest, GetAlgoName_AtRcclAlgoCountIsInvalidArgument) {
  // RCCL_ALGO_COUNT is the enum's one-past-the-end sentinel; the outer guard
  // (`algo >= RCCL_ALGO_COUNT`) rejects it before the inner switch runs.
  //
  // Residual: an `>=` -> `>` mutant of this guard is accepted as equivalent,
  // not fixed. At algo == RCCL_ALGO_COUNT, the mutated guard lets control
  // fall into the inner switch's own `default:` arm, which prints the
  // identical WARN text and returns the identical ncclInvalidArgument -- no
  // input distinguishes the two guards, so this assertion cannot catch it.
  const char* name = nullptr;
  EXPECT_EQ(ncclInvalidArgument, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_ALGO_COUNT, &name));
}

// NCCL_ALGO_TREE is 0, the first value the `algo < 0` lower bound must let
// THROUGH; every other test here uses RING (1) or an addon value (>= 7), so
// without it nothing sits on that edge and a `<` -> `<=` mutant survives (a
// mutation sweep confirmed exactly that). Asserted alongside RING because
// both are native values proving the same delegation to ncclAlgoToString.
TEST(WrapMicrotest, GetAlgoName_NativeAlgoDelegatesToNcclAlgoToString) {
  const char* name = nullptr;
  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(NCCL_ALGO_RING, &name));
  EXPECT_STREQ("RING", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(NCCL_ALGO_TREE, &name)) << "algo 0 must not be rejected as out of range";
  EXPECT_STREQ("TREE", name);
}

TEST(WrapMicrotest, GetAlgoName_AddonValues_DistinctStrings) {
  const char* name = nullptr;
  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER, &name));
  EXPECT_STREQ("Direct", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, &name));
  EXPECT_STREQ("Hier", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_DIRECT_REDUCESCATTER, &name));
  EXPECT_STREQ("Direct", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER, &name));
  EXPECT_STREQ("Hier", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_SYMMETRIC, &name));
  EXPECT_STREQ("SYM", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM, &name));
  EXPECT_STREQ("SymTDM", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_HOST_HIER_ALLREDUCE, &name));
  EXPECT_STREQ("HierAR", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_CE_2SHOT, &name));
  EXPECT_STREQ("CE2", name);

  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_CE_REGISTERED, &name));
  EXPECT_STREQ("CE", name);
}

// The three DDA-fabric variants (LL / LL128 / VMM) deliberately alias to the
// same string ("protocol column distinguishes LL/LL128/Simple" per the
// production comment) -- assert at least two of the three explicitly so a
// mutant that maps one of them to a DIFFERENT wrong string (rather than just
// "DDA") is still caught, not just a mutant that breaks the alias entirely.
TEST(WrapMicrotest, GetAlgoName_DdaFabricVariantsAllAliasToDda) {
  const char* name = nullptr;
  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, &name));
  EXPECT_STREQ("DDA", name);
  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, &name));
  EXPECT_STREQ("DDA", name);
  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_DDA_IPC, &name));
  EXPECT_STREQ("DDA-IPC", name);  // NOT aliased with the fabric variants above.
  ASSERT_EQ(ncclSuccess, rcclGetAlgoName(rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER, &name));
  EXPECT_STREQ("DDA-Hier", name);  // Its own label: the protocol column alone would read as fabric Simple.
}

// Dead code, not a coverage gap: the inner switch's `default:` (rccl_wrap.cc
// :629-631) can never run. RCCL_ALGO_COUNT is exactly one past the last named
// enum value, contiguous with NCCL_NUM_ALGORITHMS, and the outer guard above
// already rejects every algo outside [0, RCCL_ALGO_COUNT) -- so every value
// that reaches this switch is one of the named cases. Confirmed via
// llvm-cov: 0 hits on this arm is expected, not a test to add.

// ===========================================================================
// rcclGetProtocolName -- rccl_wrap.cc:639-646.
// ===========================================================================

TEST(WrapMicrotest, GetProtocolName_NegativeIsInvalidArgument) {
  const char* name = nullptr;
  EXPECT_EQ(ncclInvalidArgument, rcclGetProtocolName(-1, &name));
}

TEST(WrapMicrotest, GetProtocolName_AtNumProtocolsIsInvalidArgument) {
  const char* name = nullptr;
  EXPECT_EQ(ncclInvalidArgument, rcclGetProtocolName(NCCL_NUM_PROTOCOLS, &name));
}

TEST(WrapMicrotest, GetProtocolName_ValidValuesDelegateToNcclProtoToString) {
  const char* name = nullptr;
  ASSERT_EQ(ncclSuccess, rcclGetProtocolName(NCCL_PROTO_LL, &name));
  EXPECT_STREQ("LL", name);
  ASSERT_EQ(ncclSuccess, rcclGetProtocolName(NCCL_PROTO_LL128, &name));
  EXPECT_STREQ("LL128", name);
  ASSERT_EQ(ncclSuccess, rcclGetProtocolName(NCCL_PROTO_SIMPLE, &name));
  EXPECT_STREQ("SIMPLE", name);
}

// ===========================================================================
// rcclGetAlgoProtoIndex -- rccl_wrap.cc:191-207.
// ===========================================================================

TEST(WrapMicrotest, GetAlgoProtoIndex_NullEnvStrIsInvalidUsage) {
  const char* table[] = {"LL", "LL128", "SIMPLE"};
  int result = -99;
  EXPECT_EQ(ncclInvalidUsage, rcclGetAlgoProtoIndex(nullptr, table, 3, result));
  EXPECT_EQ(-99, result);  // untouched: the null-envStr arm never assigns it.
}

TEST(WrapMicrotest, GetAlgoProtoIndex_CaseInsensitiveMatchWritesIndex) {
  const char* table[] = {"LL", "LL128", "SIMPLE"};
  int result = -99;
  EXPECT_EQ(ncclSuccess, rcclGetAlgoProtoIndex("ll128", table, 3, result));
  EXPECT_EQ(1, result);
}

// static bool failedProtoWarn is a once-per-process latch (rccl_wrap.cc:199-
// 204): the WARN only fires on the first unmatched string any test in this
// binary passes in; every later mismatch silently returns ncclInvalidUsage
// with no log line. RUN_ISOLATED_TEST forks a fresh process so this is the
// first (and only) call in that image, making the WARN observable.
TEST(WrapMicrotestIsolated, GetAlgoProtoIndex_UnmatchedStringWarnsOnce) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoProtoIndex_UnmatchedStringWarnsOnce",
      []() {
        const char* table[] = {"LL", "LL128", "SIMPLE"};
        int result = -99;
        ncclResult_t r = ncclSuccess;
        const std::string err =
          RcclUnitTesting::CaptureLog([&]() { r = rcclGetAlgoProtoIndex("bogus", table, 3, result); });
        ASSERT_EQ(ncclInvalidUsage, r);
        EXPECT_EQ(-99, result);
        EXPECT_NE(std::string::npos, err.find("Invalid algo or protocol string passed bogus"));
      });
}

// Second isolated case: makes TWO unmatched-string calls in the SAME
// process image, pinning that the latch actually suppresses the WARN on
// the second call rather than firing every time. A mutant deleting the
// failedProtoWarn assignment survives the single-call isolated test
// above but is killed here.
TEST(WrapMicrotestIsolated, GetAlgoProtoIndex_SecondUnmatchedCallStaysSilent) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoProtoIndex_SecondUnmatchedCallStaysSilent",
      []() {
        const char* table[] = {"LL", "LL128", "SIMPLE"};
        int result = -99;
        rcclGetAlgoProtoIndex("bogus", table, 3, result);  // primes the latch
        ncclResult_t r = ncclSuccess;
        const std::string err =
          RcclUnitTesting::CaptureLog([&]() { r = rcclGetAlgoProtoIndex("alsobogus", table, 3, result); });
        ASSERT_EQ(ncclInvalidUsage, r);
        EXPECT_TRUE(err.empty()) << "expected the warn-once latch to suppress this WARN, got: " << err;
      });
}

// Closes the cross-purpose gap flagged above: failedProtoWarn is shared
// across rcclOverrideProtocol's and rcclOverrideAlgorithm's independent call
// sites, not scoped per-purpose. Fails a protocol parse first (through the
// real rcclOverrideProtocol entry point), then an algorithm parse (through
// the real rcclOverrideAlgorithm entry point) in the same isolated process --
// both still correctly return ncclInvalidUsage, but the second, genuinely
// different problem's diagnostic is silently swallowed by the first's latch.
TEST(WrapMicrotestIsolated, GetAlgoProtoIndex_CrossPurposeLatchSuppressesAlgoWarnAfterProtoFailure) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoProtoIndex_CrossPurposeLatchSuppressesAlgoWarnAfterProtoFailure",
      []() {
        SetMicroEnv("RCCL_OVERRIDE_PROTO", "bogusproto");
        const char* protoStr[] = {"LL", "LL128", "SIMPLE"};
        float protoTable[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl protoInfo{};
        const std::string protoLog = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_EQ(ncclInvalidUsage, rcclOverrideProtocol(protoStr, protoTable, &protoInfo)); });
        EXPECT_NE(std::string::npos, protoLog.find("Invalid algo or protocol string"));  // primes the shared latch

        SetMicroEnv("RCCL_OVERRIDE_ALGO", "bogusalgo");
        float algoTable[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl algoInfo{};
        const std::string algoLog = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_EQ(ncclInvalidUsage, rcclOverrideAlgorithm(ncclAlgoStr, algoTable, &algoInfo)); });
        EXPECT_TRUE(algoLog.empty())
            << "a genuinely different bad RCCL_OVERRIDE_ALGO string should still warn -- it doesn't, because "
               "failedProtoWarn is shared with rcclOverrideProtocol's earlier failure. Got: "
            << algoLog;
      });
}

// ===========================================================================
// rcclUseAlltoAllGda -- rccl_wrap.cc:669-678.
// ===========================================================================

TEST(WrapMicrotest, UseAlltoAllGda_DefaultBuildAlwaysFalse) {
  // ENABLE_ROCSHMEM is OFF by default (CMakeLists.txt option default) and not
  // turned on for this microtest binary, so the entire `#ifdef
  // ENABLE_ROCSHMEM` guarded block -- including the enableRocshmem/
  // rocshmemThreshold fields themselves, which don't exist on ncclComm at
  // all in this build -- compiles out, and every input takes the
  // unconditional `return false;` tail. The true-returning branch is
  // Hardware/Structural (needs a real rocSHMEM build) -- documented here as
  // the ceiling for this build, not contrived.
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 2;
  comm->nRanks = 16;
  EXPECT_FALSE(rcclUseAlltoAllGda(comm));
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclHierarchicalTempBufferSize -- pure function of (nNodes, allGather,
// reduceScatter), no ncclComm at all. rccl_wrap.cc:680-702.
// ===========================================================================

TEST(WrapMicrotest, HierarchicalTempBufferSize_AllGatherThresholds) {
  EXPECT_EQ(0u, rcclHierarchicalTempBufferSize(7, /*allGather=*/true, /*reduceScatter=*/false));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 4, rcclHierarchicalTempBufferSize(8, true, false));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 4, rcclHierarchicalTempBufferSize(15, true, false));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 2, rcclHierarchicalTempBufferSize(16, true, false));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 2, rcclHierarchicalTempBufferSize(31, true, false));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE, rcclHierarchicalTempBufferSize(32, true, false));
}

TEST(WrapMicrotest, HierarchicalTempBufferSize_ReduceScatterThresholds) {
  EXPECT_EQ(0u, rcclHierarchicalTempBufferSize(7, /*allGather=*/false, /*reduceScatter=*/true));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 2, rcclHierarchicalTempBufferSize(8, false, true));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 2, rcclHierarchicalTempBufferSize(15, false, true));
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE, rcclHierarchicalTempBufferSize(16, false, true));
}

// nNodes=9: the allGather arm alone gives 32MB (>=8,<16); the reduceScatter arm
// alone gives 64MB (>=8). Only if BOTH arms actually ran and std::max compared
// them does the result come out as reduceScatter's 64MB -- a test that only
// ever set one flag could not tell max() from "last write wins".
TEST(WrapMicrotest, HierarchicalTempBufferSize_TakesMaxOfBoth) {
  EXPECT_EQ(HIERARCHICAL_TEMP_BUFFER_SIZE / 2, rcclHierarchicalTempBufferSize(9, true, true));
}

TEST(WrapMicrotest, HierarchicalTempBufferSize_NeitherFlagIsZero) {
  EXPECT_EQ(0u, rcclHierarchicalTempBufferSize(64, false, false));
}

// ===========================================================================
// rcclCeAllReduceGraphLatchTick / rcclCeArGraphSafe -- plain ncclComm
// field access, no topology. rccl_wrap.cc:834-857.
// ===========================================================================

TEST(WrapMicrotest, CeAllReduceGraphLatchTick_CapturingSetsLatch) {
  ncclComm* comm = MakeZeroedComm();
  rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/true);
  EXPECT_TRUE(comm->ceColl.graphModeSeen);
  DeleteCommWithArch(comm);
}

// Latch must stay set while still capturing even if localPersistentRefs has
// already dropped to 0 -- the clear-condition's other half (!ceCapturing) is
// what actually gates it, not localPersistentRefs alone.
TEST(WrapMicrotest, CeAllReduceGraphLatchTick_CapturingStaysLatchedRegardlessOfRefs) {
  ncclComm* comm = MakeZeroedComm();
  comm->ceColl.graphModeSeen = true;
  comm->localPersistentRefs = 0;
  rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/true);
  EXPECT_TRUE(comm->ceColl.graphModeSeen);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CeAllReduceGraphLatchTick_ClearsWhenNotCapturingAndNoRefs) {
  ncclComm* comm = MakeZeroedComm();
  comm->ceColl.graphModeSeen = true;
  comm->localPersistentRefs = 0;
  rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/false);
  EXPECT_FALSE(comm->ceColl.graphModeSeen);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CeAllReduceGraphLatchTick_StaysLatchedWhileRefsLive) {
  ncclComm* comm = MakeZeroedComm();
  comm->ceColl.graphModeSeen = true;
  comm->localPersistentRefs = 1;
  rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/false);
  EXPECT_TRUE(comm->ceColl.graphModeSeen);
  DeleteCommWithArch(comm);
}

// Not capturing, and the latch was never set: the else-if's `&&` short-
// circuits on its first operand (graphModeSeen == false) without ever
// evaluating localPersistentRefs -- distinct from the case above, where the
// first operand is true and the second is what stops the clear.
TEST(WrapMicrotest, CeAllReduceGraphLatchTick_NoopWhenNeverLatchedAndNotCapturing) {
  ncclComm* comm = MakeZeroedComm();
  comm->ceColl.graphModeSeen = false;
  comm->localPersistentRefs = 0;
  rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/false);
  EXPECT_FALSE(comm->ceColl.graphModeSeen);
  DeleteCommWithArch(comm);
}

// The five tests above pin every behavioural path through this function, but
// all of them run at the default (suppressed) debug level, so neither INFO
// call site's logging arm is ever taken -- llvm-cov reports the function at
// 58.82% branch coverage for exactly that reason. This raises the level and
// asserts the message CONTENT of both transitions, which nothing else does:
// a mutant swapping the "set" and "cleared" strings, or reporting the wrong
// rank, passes all five tests above and fails here.
TEST(WrapMicrotestIsolated, CeAllReduceGraphLatchTick_BothTransitionsLogTheirOwnMessage) {
  RUN_ISOLATED_TEST(
      "Wrap_CeAllReduceGraphLatchTick_BothTransitionsLogTheirOwnMessage",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_INFO, NCCL_ALL);
        ncclComm* comm = MakeZeroedComm();
        comm->rank = 3;

        const std::string setLog =
          RcclUnitTesting::CaptureLog([&]() { rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/true); });
        EXPECT_TRUE(comm->ceColl.graphModeSeen);
        EXPECT_NE(std::string::npos, setLog.find("graph latch set (rank 3)"));

        // Latch already set, still capturing: the `!graphModeSeen` guard means
        // this must NOT log a second time.
        const std::string repeatLog =
          RcclUnitTesting::CaptureLog([&]() { rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/true); });
        EXPECT_EQ(std::string::npos, repeatLog.find("graph latch set"));

        comm->localPersistentRefs = 0;
        const std::string clearLog =
          RcclUnitTesting::CaptureLog([&]() { rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/false); });
        EXPECT_FALSE(comm->ceColl.graphModeSeen);
        EXPECT_NE(std::string::npos, clearLog.find("graph latch cleared (rank 3)"));

        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotest, CeAllReduceAllowed_TrueWhenLatchClear) {
  ncclComm* comm = MakeZeroedComm();
  comm->ceColl.graphModeSeen = false;
  EXPECT_TRUE(rcclCeArGraphSafe(comm));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CeAllReduceAllowed_FalseWhenLatchSet) {
  ncclComm* comm = MakeZeroedComm();
  comm->ceColl.graphModeSeen = true;
  EXPECT_FALSE(rcclCeArGraphSafe(comm));
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclSetPxn / rcclSetP2pNetChunkSize -- rccl_wrap.cc:1370-1415. Both read a
// real environment variable via plain getenv() on the "not yet cached" path.
// The tests here cover the already-cached fast return (comm->pxnDisable /
// comm->p2pNetChunkSize already != RCCL_VALUE_UNSET), which never touches
// getenv at all. The env-reading arch/rank computation needs a real
// env-controlling seam rather than whatever happens to be set in the
// environment, so it is covered separately further down this file.
// ===========================================================================

TEST(WrapMicrotest, SetPxn_AlreadyCachedReturnsStoredValueUnchanged) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  // 7 is outside {RCCL_VALUE_INVALID(-1), 0, 1}, the only values the
  // fall-through arch/rank computation can ever produce for this comm. A
  // value from that set (e.g. 1, this comm's nRanks=1 < the 64 threshold
  // for gfx942 so the real computation also yields 1) would let this test
  // pass even if the cached-value guard were broken and execution fell
  // through -- which is exactly what happened until this was caught by
  // mutation testing.
  comm->pxnDisable = 7;  // already resolved by a prior call; not RCCL_VALUE_UNSET
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(7, rcclPxnDisable);
  EXPECT_EQ(7, comm->pxnDisable);  // untouched: the cached-value arm never reassigns it
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetP2pNetChunkSize_AlreadyCachedReturnsStoredValueUnchanged) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  // 123456 is outside {RCCL_VALUE_INVALID(-1), 1<<17, 1<<18, 1<<19}, the only
  // values the fall-through arch/rank computation can ever produce. 1<<17
  // (this comm's nRanks=1 < the 64 threshold for gfx942) would coincide with
  // the real computation's output, masking a broken cached-value guard.
  comm->p2pNetChunkSize = 123456;
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(123456, rcclP2pNetChunkSize);
  EXPECT_EQ(123456, comm->p2pNetChunkSize);
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclGetMaxNthreads -- rccl_wrap.cc:1607-1614.
// ===========================================================================

// RCCL_GFX950_MAX_NTHREADS, RCCL_DEFAULT_MAX_NTHREADS, and RCCL_LL_MAX_NTHREADS
// are all 256 today, so a value assertion alone cannot distinguish "took the
// gfx950 arm" from "took the else arm and the constants just happen to
// match". That is a TRUE equivalent mutant while the constants are equal --
// no input to this function can tell the arms apart, so the two tests below
// deliberately do not claim to. Both calls are still made, so llvm-cov shows
// both arms as reached; NCCL_PROTO_LL's assignment is arch-independent and
// IS a real oracle either way.
//
// The divergence tripwire is a RUNTIME check, not a static_assert: one failing
// test names the problem without taking the rest of the suite down with it.
TEST(WrapMicrotest, GetMaxNthreads_ConstantsStillEquivalent) {
  EXPECT_EQ(RCCL_GFX950_MAX_NTHREADS, RCCL_DEFAULT_MAX_NTHREADS)
      << "constants diverged -- GetMaxNthreads_Gfx950Arch/NonGfx950Arch below can now "
         "assert values that actually distinguish the gfx950 vs. default arm; give them "
         "real oracles and delete this test";
  EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, RCCL_LL_MAX_NTHREADS)
      << "constants diverged -- see above";
}

TEST(WrapMicrotest, GetMaxNthreads_Gfx950Arch) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  int maxNthreads[NCCL_NUM_PROTOCOLS] = {0};
  rcclGetMaxNthreads(comm, maxNthreads);
  EXPECT_EQ(RCCL_GFX950_MAX_NTHREADS, maxNthreads[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(RCCL_GFX950_MAX_NTHREADS, maxNthreads[NCCL_PROTO_LL128]);
  EXPECT_EQ(RCCL_LL_MAX_NTHREADS, maxNthreads[NCCL_PROTO_LL]);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, GetMaxNthreads_NonGfx950Arch) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  int maxNthreads[NCCL_NUM_PROTOCOLS] = {0};
  rcclGetMaxNthreads(comm, maxNthreads);
  EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, maxNthreads[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, maxNthreads[NCCL_PROTO_LL128]);
  EXPECT_EQ(RCCL_LL_MAX_NTHREADS, maxNthreads[NCCL_PROTO_LL]);
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclSetDefaultBuffSizes -- rccl_wrap.cc:1646-1654. Isolated: its own
// maxNthreads[] is a function-local static, computed once per process and
// reused by every later call regardless of arch -- an ordinary (non-isolated)
// second test with a different arch would silently read the first test's
// cached values instead of recomputing. RUN_ISOLATED_TEST forks a fresh
// process so this is the only call in that image.
// ===========================================================================

TEST(WrapMicrotestIsolated, SetDefaultBuffSizes_Gfx942Arch) {
  RUN_ISOLATED_TEST(
      "Wrap_SetDefaultBuffSizes_Gfx942Arch",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        int defaultBuffSizes[NCCL_NUM_PROTOCOLS] = {0};
        rcclSetDefaultBuffSizes(comm, defaultBuffSizes);
        // gfx942 is not gfx950, so rcclGetMaxNthreads gives RCCL_DEFAULT_MAX_NTHREADS
        // for LL128/SIMPLE and RCCL_LL_MAX_NTHREADS for LL.
        //
        // kGfx942ElemsPerThread is the LITERAL 28, not
        // rcclLL128ElemsPerThreadFromArch("gfx942"): deriving it from the same
        // helper production uses makes the assertion compare production
        // against itself, so a change to rcclLL128DataElemsFromArch moves both
        // sides equally and is never caught. 28 = 4 lines/thread (gfx9xx) *
        // 7 data elems/line (64B line / 8B elem, minus one for the tag) --
        // see archinfo.h:45-57. If that layout legitimately changes, this
        // number must be updated by hand, which is the point.
        constexpr int kGfx942ElemsPerThread = 28;
        EXPECT_EQ(NCCL_LL_LINES_PER_THREAD * RCCL_LL_MAX_NTHREADS * NCCL_STEPS * (int)sizeof(union ncclLLFifoLine),
                  defaultBuffSizes[NCCL_PROTO_LL]);
        EXPECT_EQ(kGfx942ElemsPerThread * RCCL_DEFAULT_MAX_NTHREADS * NCCL_STEPS * (int)sizeof(uint64_t),
                  defaultBuffSizes[NCCL_PROTO_LL128]);
        EXPECT_EQ(1 << 22, defaultBuffSizes[NCCL_PROTO_SIMPLE]);
        DeleteCommWithArch(comm);
      });
}

// The gfx942 case above cannot tell an arch-dependent LL128 size from a
// hardcoded one: every gfx9xx arch yields the same 28 elems/thread, so a
// mutant that ignores comm->archName entirely still passes it. gfx1250 is
// the only arch in this repo with a different LL128 line layout -- 128B
// lines give 16 elems, 15 of them data, at 8 lines/thread = 120 -- so it is
// what actually proves the value is computed from the arch.
//
// 120 is written as a literal for the same reason 28 is above: deriving it
// from rcclLL128ElemsPerThreadFromArch would compare production against
// itself. See archinfo.h:42-57; if that layout changes, update this by hand.
//
// Isolated for the same reason as the test above -- maxNthreads[] is a
// function-local static, so this must be the only call in its process.
TEST(WrapMicrotestIsolated, SetDefaultBuffSizes_Gfx1250UsesWiderLL128Line) {
  RUN_ISOLATED_TEST(
      "Wrap_SetDefaultBuffSizes_Gfx1250UsesWiderLL128Line",
      []() {
        // First call on a DIFFERENT arch, so the `maxNthreads[SIMPLE] == 0`
        // guard is entered here and taken the other way on the gfx1250 call
        // below -- the only way to reach that guard's false arm, since every
        // other test in this file calls the function once per process.
        ncclComm* warm = MakeCommWithArch("gfx942");
        int warmSizes[NCCL_NUM_PROTOCOLS] = {0};
        rcclSetDefaultBuffSizes(warm, warmSizes);
        DeleteCommWithArch(warm);

        ncclComm* comm = MakeCommWithArch("gfx1250");
        int defaultBuffSizes[NCCL_NUM_PROTOCOLS] = {0};
        rcclSetDefaultBuffSizes(comm, defaultBuffSizes);
        constexpr int kGfx1250ElemsPerThread = 120;  // 8 lines/thread * 15 data elems
        EXPECT_EQ(kGfx1250ElemsPerThread * RCCL_DEFAULT_MAX_NTHREADS * NCCL_STEPS * (int)sizeof(uint64_t),
                  defaultBuffSizes[NCCL_PROTO_LL128]);
        // LL and SIMPLE are arch-independent here, so they must match the
        // gfx942 case exactly -- pinning that only the LL128 term moved.
        EXPECT_EQ(NCCL_LL_LINES_PER_THREAD * RCCL_LL_MAX_NTHREADS * NCCL_STEPS * (int)sizeof(union ncclLLFifoLine),
                  defaultBuffSizes[NCCL_PROTO_LL]);
        EXPECT_EQ(1 << 22, defaultBuffSizes[NCCL_PROTO_SIMPLE]);

        // The cache holds maxNthreads[], NOT the arch: LL/SIMPLE come from the
        // cached (gfx942) thread counts and are unchanged, while LL128 is
        // recomputed from THIS call's comm->archName and must differ. A mutant
        // that cached the whole result, or that recomputed maxNthreads every
        // call, breaks one of these two halves.
        EXPECT_EQ(warmSizes[NCCL_PROTO_LL], defaultBuffSizes[NCCL_PROTO_LL]);
        EXPECT_NE(warmSizes[NCCL_PROTO_LL128], defaultBuffSizes[NCCL_PROTO_LL128]);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclFuncMaxSendRecvCount -- rccl_wrap.cc:1656-1660. Thin wrapper delegating
// to the header-inline ncclFuncMaxSendRecvCount (enqueue.h); RCCL_EXPOSE_STATIC
// is unconditionally defined by rccl_vars.h unless something upstream already
// defined it otherwise, so RCCL_STATIC_EXPOSE_CHECK() compiles to a no-op here
// and the real computation always runs.
// ===========================================================================

TEST(WrapMicrotest, FuncMaxSendRecvCount_AllGatherMultipliesByNRanks) {
  size_t maxCount = 0;
  EXPECT_EQ(ncclSuccess, rcclFuncMaxSendRecvCount(ncclFuncAllGather, /*nRanks=*/8, /*count=*/100, maxCount));
  EXPECT_EQ(800u, maxCount);
}

TEST(WrapMicrotest, FuncMaxSendRecvCount_ReduceScatterMultipliesByNRanks) {
  size_t maxCount = 0;
  EXPECT_EQ(ncclSuccess, rcclFuncMaxSendRecvCount(ncclFuncReduceScatter, /*nRanks=*/4, /*count=*/50, maxCount));
  EXPECT_EQ(200u, maxCount);
}

TEST(WrapMicrotest, FuncMaxSendRecvCount_OtherFuncsReturnCountUnscaled) {
  size_t maxCount = 0;
  EXPECT_EQ(ncclSuccess, rcclFuncMaxSendRecvCount(ncclFuncAllReduce, /*nRanks=*/8, /*count=*/100, maxCount));
  EXPECT_EQ(100u, maxCount);
}

TEST(WrapMicrotest, CanonicalTuningParamDefaults_MatchProduction) {
  EXPECT_EQ(-2, ncclParamMinNchannels());
  EXPECT_EQ(-2, ncclParamMaxNchannels());
}

TEST(WrapMicrotest, ExternalParamDefault_MatchesProduction) {
  EXPECT_EQ(1, rcclParamForceCe());
}

// ===========================================================================
// Drift watchdogs for the hand-copied tables in fakes/collectives_fakes.cc
// and ncclDevFuncUnrollGenerated[] in fakes/wrap_fakes.cc.
//
// Those tables (ncclAlgoToString / ncclProtoToString / ncclFuncToString /
// ncclDatatypeToString, and ncclDevFuncUnrollGenerated[]) copy production
// switch statements by hand, because linking the real collectives.cc would
// drag in the DDA/symmetric-kernel/nvtx chain this binary avoids. If RCCL
// adds an algorithm, protocol, collective or datatype, a hand copy silently
// returns "Unknown" (or, for the unroll array, silently zero-fills a new
// slot to false) instead of failing.
//
// The runtime checks complement collectives_fakes.cc's compile-time algorithm
// and protocol guards by also pinning the collective/datatype/unroll counts.
// ===========================================================================

// One test for all four string tables: they share a failure mode (a new enum
// value falls through to "Unknown") and a fix (update the matching switch in
// fakes/collectives_fakes.cc), so splitting them buys nothing a reviewer can act on.
TEST(WrapMicrotest, FakeTableDrift_StringTableCountsMatchProduction) {
  EXPECT_EQ(7, NCCL_NUM_ALGORITHMS)
      << "NCCL_NUM_ALGORITHMS changed -- update ncclAlgoToString's switch in "
         "fakes/collectives_fakes.cc to match collectives.cc:116, then update this count";
  EXPECT_EQ(3, NCCL_NUM_PROTOCOLS)
      << "NCCL_NUM_PROTOCOLS changed -- update ncclProtoToString's switch in "
         "fakes/collectives_fakes.cc to match collectives.cc:137, then update this count";
  EXPECT_EQ(19, ncclNumFuncs)
      << "ncclFunc_t changed -- update ncclFuncToString's switch in "
         "fakes/collectives_fakes.cc to match collectives.cc:33, then update this count";
  EXPECT_EQ(12, ncclNumTypes)
      << "ncclDataType_t changed -- update ncclDatatypeToString's switch in "
         "fakes/collectives_fakes.cc to match collectives.cc:87, then update this count";

  const std::pair<ncclFunc_t, const char*> funcs[] = {
      {ncclFuncAllGather, "AllGather"},       {ncclFuncAllReduce, "AllReduce"},
      {ncclFuncAlltoAll, "AlltoAll"},         {ncclFuncAlltoAllv, "AlltoAllv"},
      {ncclFuncBroadcast, "Broadcast"},       {ncclFuncGather, "Gather"},
      {ncclFuncRecv, "Recv"},                 {ncclFuncReduce, "Reduce"},
      {ncclFuncReduceScatter, "ReduceScatter"}, {ncclFuncScatter, "Scatter"},
      {ncclFuncSendRecv, "SendRecv"},         {ncclFuncSend, "Send"},
      {ncclFuncPutSignal, "PutSignal"},       {ncclFuncSignal, "Signal"},
      {ncclFuncWaitSignal, "WaitSignal"},
  };
  for (const auto& [value, expected] : funcs) EXPECT_STREQ(expected, ncclFuncToString(value));

  const std::pair<ncclDataType_t, const char*> types[] = {
      {ncclInt8, "ncclInt8"},           {ncclInt32, "ncclInt32"},
      {ncclUint32, "ncclUint32"},       {ncclInt64, "ncclInt64"},
      {ncclUint64, "ncclUint64"},       {ncclFloat16, "ncclFloat16"},
      {ncclFloat32, "ncclFloat32"},     {ncclFloat64, "ncclFloat64"},
      {ncclBfloat16, "ncclBfloat16"},   {ncclFloat8e4m3, "ncclFloat8e4m3"},
      {ncclFloat8e5m2, "ncclFloat8e5m2"},
  };
  for (const auto& [value, expected] : types) EXPECT_STREQ(expected, ncclDatatypeToString(value));
}

TEST(WrapMicrotest, FakeTableDrift_UnrollCountMatchesProduction) {
  EXPECT_EQ(6, NCCL_NUM_UNROLLS)
      << "NCCL_NUM_UNROLLS changed -- add/remove a `true` entry in "
         "ncclDevFuncUnrollGenerated[] (fakes/wrap_fakes.cc) to match, then update this count";
}

// ===========================================================================
// symkHostRedOpToDev -- rccl_wrap.cc:527-541. Pure switch, no comm/topology
// setup needed at all.
// ===========================================================================

TEST(WrapMicrotest, SymkHostRedOpToDev_MapsEachOpToItsDeviceOp) {
  EXPECT_EQ((int)ncclDevSum, symkHostRedOpToDev(ncclSum));
  EXPECT_EQ((int)ncclDevProd, symkHostRedOpToDev(ncclProd));
  EXPECT_EQ((int)ncclDevMinMax, symkHostRedOpToDev(ncclMin));
  EXPECT_EQ((int)ncclDevMinMax, symkHostRedOpToDev(ncclMax));
  EXPECT_EQ((int)ncclDevSumPostDiv, symkHostRedOpToDev(ncclAvg));
}

TEST(WrapMicrotest, SymkHostRedOpToDev_UnknownOpReturnsNegativeOne) {
  EXPECT_EQ(-1, symkHostRedOpToDev((ncclRedOp_t)9999));
}

// ===========================================================================
// rcclUpdateCollectiveProtocol -- rccl_wrap.cc:109-189. Caches getenv(
// "NCCL_PROTO") in a function-local static, so every case runs isolated.
// Covers the top-level user-override gate, one arch/size LL-threshold arm
// (gfx950 AllGather, plus its own boundary; the gfx950/gfx942 ReduceScatter
// arms right below it are the same shape with different constants and are
// covered by their own tests here), the gfx120x delegation +
// NCCL_P2P_DISABLE override, and the
// nNodes>=2 minMaxLLRange-driven arm including its warn-once
// undefined-tuning fallback.
//
// ENABLE_LL128's nested arm follows the same convention as
// rcclIsArchSupportedForFunc above: whether it compiles in depends on the
// build (test/CMakeLists.txt appends ENABLE_LL128 when LL128_ENABLED), so it
// is not asserted here rather than assumed off.
// ===========================================================================

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx950AllGatherSmallSizeUsesLL) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx950AllGatherSmallSizeUsesLL",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 1;
        ncclTaskColl info{};
        info.func = ncclFuncAllGather;
        info.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL, info.protocol);
        DeleteCommWithArch(comm);
      });
}

// The test above uses nBytes=1024, three orders of magnitude below the
// threshold, so it cannot tell `sizePerRank <= 88448` from `< 88448` -- a
// mutation sweep confirmed the `<=` -> `<` mutant survives it. nRanks=1 makes
// sizePerRank == nBytes, so these two pin the exact cutoff: 88448 still LL,
// 88449 falls through to the SIMPLE it was seeded with.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx950AllGatherLLCutoffBoundary) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx950AllGatherLLCutoffBoundary",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 1;
        ncclTaskColl atCutoff{};
        atCutoff.func = ncclFuncAllGather;
        atCutoff.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/88448, &atCutoff, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL, atCutoff.protocol);

        ncclTaskColl pastCutoff{};
        pastCutoff.func = ncclFuncAllGather;
        pastCutoff.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/88449, &pastCutoff, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, pastCutoff.protocol);
        DeleteCommWithArch(comm);
      });
}

// Closes two entirely-unexecuted branches (llvm-cov: 0 hits in either
// direction on all three sub-conditions) -- every prior gfx950/gfx942 test
// used AllGather, never ReduceScatter, so these elseif arms (gated on
// info->func == ncclFuncReduceScatter specifically) had never even been
// reached, let alone had their own sizePerRank threshold checked.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx950ReduceScatterSmallSizeUsesLL) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx950ReduceScatterSmallSizeUsesLL",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 1; // sizePerRank == nBytes for ReduceScatter
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_SIMPLE;
#if defined(ENABLE_WARP_SPEED)
        constexpr size_t kThreshold = 131072;
#else
        constexpr size_t kThreshold = 1048576;
#endif
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/kThreshold, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL, info.protocol);
        ncclTaskColl pastThreshold{};
        pastThreshold.func = ncclFuncReduceScatter;
        pastThreshold.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/kThreshold + 1, &pastThreshold, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, pastThreshold.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx942ReduceScatterSmallSizeUsesLL) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx942ReduceScatterSmallSizeUsesLL",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 1;
        comm->nRanks = 1; // sizePerRank == nBytes for ReduceScatter
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/352128, &info, nullptr); // exactly at the threshold
        EXPECT_EQ(NCCL_PROTO_LL, info.protocol);
        ncclTaskColl pastThreshold{};
        pastThreshold.func = ncclFuncReduceScatter;
        pastThreshold.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/352129, &pastThreshold, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, pastThreshold.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_UserOverrideLeavesProtocolUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_UserOverrideLeavesProtocolUntouched",
      []() {
        SetMicroEnv("NCCL_PROTO", "LL128"); // any value: presence alone is the gate
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 1;
        ncclTaskColl info{};
        info.func = ncclFuncAllGather;
        info.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol); // untouched
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx120xDelegatesThenP2pDisableForcesSimple) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx120xDelegatesThenP2pDisableForcesSimple",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ScopedHook p2pDisable(g_paramP2pDisable, []() { return 1; });
        ncclComm* comm = MakeCommWithArch("gfx1200");
        comm->nNodes = 1;
        comm->nRanks = 1;
        ncclTaskColl info{};
        info.func = ncclFuncAllGather;
        info.protocol = NCCL_PROTO_LL; // whatever rcclGetProtoForGfx120x would pick, P2P_DISABLE overrides it
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx120xP2pBlockedForcesSimple) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx120xP2pBlockedForcesSimple",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        SetMicroEnvAbsent("NCCL_P2P_DISABLE");
        ncclComm* comm = MakeCommWithArch("gfx1201");
        comm->nNodes = 1;
        comm->nRanks = 1;
        comm->p2pBlocked = true;
        ncclTaskColl info{};
        info.func = ncclFuncAllGather;
        info.protocol = NCCL_PROTO_LL;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx120xSingleNodeDelegatesToProtocolSelector) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx120xSingleNodeDelegatesToProtocolSelector",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        SetMicroEnvAbsent("NCCL_P2P_DISABLE");
        ncclComm* comm = MakeCommWithArch("gfx1200");
        comm->nNodes = 1;
        comm->nRanks = 1;
        ncclTaskColl info{};
        info.func = ncclFuncAllGather;
        info.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL, info.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx110xSingleNodeDelegatesToProtocolSelector) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx110xSingleNodeDelegatesToProtocolSelector",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx1100");
        comm->nNodes = 1;
        comm->nRanks = 1;

        ncclTaskColl atCutoff{};
        atCutoff.func = ncclFuncAllReduce;
        atCutoff.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/65536, &atCutoff, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL, atCutoff.protocol);

        ncclTaskColl pastCutoff{};
        pastCutoff.func = ncclFuncAllReduce;
        pastCutoff.protocol = NCCL_PROTO_LL;
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/65537, &pastCutoff, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, pastCutoff.protocol);
        DeleteCommWithArch(comm);
      });
}

// Resolves the open question flagged above: a multi-node gfx120x comm still
// matches this branch's own condition (it doesn't require single-node), but
// the ONLY protocol-setting call inside it is nested in `if (nNodes == 1)`.
// With NCCL_P2P_DISABLE absent too, nothing inside this branch touches
// info->protocol at all -- and because the branch matched, the nNodes>=2
// tuning-model branch below it never runs either. This proves, rather than
// just suspects, that multi-node gfx120x collectives get zero protocol
// auto-tuning from this function: the sentinel value set below survives
// completely untouched.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx120xMultiNodeGetsNoAutoTuning) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx120xMultiNodeGetsNoAutoTuning",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        SetMicroEnvAbsent("NCCL_P2P_DISABLE");
        ncclComm* comm = MakeCommWithArch("gfx1200");
        comm->nNodes = 2;
        comm->nRanks = 2;
        ncclTaskColl info{};
        info.func = ncclFuncAllGather;
        info.protocol = NCCL_PROTO_LL128;  // sentinel: not what rcclGetProtoForGfx120x nor the nNodes>=2 arm would pick
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL128, info.protocol)
            << "sentinel untouched -- confirms zero auto-tuning for multi-node gfx120x";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_MultiNodeUsesTunedLLRange) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_MultiNodeUsesTunedLLRange",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx90a"); // not gfx942/gfx950/gfx120x: falls through to the nNodes>=2 arm
        comm->nNodes = 2;
        comm->nRanks = 4;
        comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 0;
        comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 400;
        ncclTaskColl info{};
        info.func = ncclFuncAllReduce;
        info.protocol = NCCL_PROTO_SIMPLE;
        // AllReduce's sizePerRank is nBytes directly (rcclGetSizePerRank doesn't divide for AR).
        // Exactly at llMax: distinguishes the guard's <= from a plain <.
        rcclUpdateCollectiveProtocol(comm, /*nBytes=*/400, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_LL, info.protocol);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclUpdateRemoteFlushAlgoProto: with every rank on RCCL_IB_GDR_FLUSH_FLAG
// (comm->ibGdrFlushFlag), gfx950 on 2-8 nodes of 8 GPUs. all_reduce goes
// Ring/LL128 from 16 MB per node, Tree/Simple from 32 MB per node and
// Ring/Simple from 64 MB per node;
// reduce_scatter LL128 switches to Simple above 6 MB per rank.
// RCCL_IB_GDR_FLUSH_FLAG_TUNE=1 adds the 4x collective LL128 buffer and moves
// these switch points (see rccl_wrap.cc). Its NCCL_ALGO/NCCL_PROTO check is
// cached in a static, so every test runs isolated.
// ===========================================================================

namespace {
ncclComm* MakeRemoteFlushComm(const char* arch, int nNodes, int nRanks, bool gdrFlushFlag = true) {
  ncclComm* comm = MakeCommWithArch(arch);
  comm->nNodes = nNodes;
  comm->nRanks = nRanks;
  comm->ibGdrFlushFlag = gdrFlushFlag;
  return comm;
}

const std::pair<int, int> kRingLL{NCCL_ALGO_RING, NCCL_PROTO_LL};
const std::pair<int, int> kRingLL128{NCCL_ALGO_RING, NCCL_PROTO_LL128};
const std::pair<int, int> kTreeSimple{NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE};
const std::pair<int, int> kRingSimple{NCCL_ALGO_RING, NCCL_PROTO_SIMPLE};

// Returns {algorithm, protocol} after the rule, starting from `start`. Every
// table entry is available except `unavailable`, if given.
std::pair<int, int> ApplyRemoteFlushRule(ncclComm* comm, size_t nBytes, ncclFunc_t func = ncclFuncAllReduce,
                                         std::pair<int, int> start = kRingLL,
                                         std::pair<int, int> unavailable = {-1, -1}) {
  float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  for (auto& row : table)
    for (float& t : row) t = 1.0f;
  if (unavailable.first >= 0) table[unavailable.first][unavailable.second] = NCCL_ALGO_PROTO_IGNORE;
  ncclTaskColl info{};
  info.func = func;
  info.algorithm = start.first;
  info.protocol = start.second;
  rcclUpdateRemoteFlushAlgoProto(comm, nBytes, &info, table);
  return {(int)info.algorithm, (int)info.protocol};
}
}  // namespace

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_AllReduceSizeBandsScaleWithNodes) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_AllReduceSizeBandsScaleWithNodes",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        for (int nNodes : {2, 4, 8}) {
          ncclComm* comm = MakeRemoteFlushComm("gfx950", nNodes, nNodes * 8);
          const size_t perNode = (size_t)nNodes << 20;  // 1 MB per node
          EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, 16 * perNode - 1)) << nNodes << " nodes";
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 16 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 32 * perNode - 1)) << nNodes << " nodes";
          EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, 32 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, 64 * perNode - 1)) << nNodes << " nodes";
          EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 64 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 64 * perNode, ncclFuncAllReduce,
                                                      {NCCL_ALGO_TREE, NCCL_PROTO_LL}))
              << nNodes << " nodes, starting from Tree";
          DeleteCommWithArch(comm);
        }
      });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_ReduceScatterLL128StopsAt6MBPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_ReduceScatterLL128StopsAt6MBPerRank",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        const size_t kLimit = (size_t)6 << 20;
        {
          ncclComm* comm = MakeRemoteFlushComm("gfx950", 2, 16, /*gdrFlushFlag=*/false);
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 16 * (kLimit + 1), ncclFuncReduceScatter, kRingLL128))
              << "flag off";
          DeleteCommWithArch(comm);
        }
        for (int nNodes : {2, 4, 8}) {
          const int nRanks = nNodes * 8;
          ncclComm* comm = MakeRemoteFlushComm("gfx950", nNodes, nRanks);
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, nRanks * kLimit, ncclFuncReduceScatter, kRingLL128))
              << nNodes << " nodes";
          EXPECT_EQ(kRingSimple,
                    ApplyRemoteFlushRule(comm, nRanks * (kLimit + 1), ncclFuncReduceScatter, kRingLL128))
              << nNodes << " nodes";
          DeleteCommWithArch(comm);
        }
        ncclComm* comm = MakeRemoteFlushComm("gfx950", 2, 16);
        const size_t kBytes = 16 * (kLimit + 1);
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, kBytes, ncclFuncReduceScatter, kRingLL))
            << "only LL128 is moved";
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, kBytes, ncclFuncReduceScatter, kRingLL128, kRingSimple))
            << "Ring/Simple unavailable";
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, kBytes, ncclFuncAllGather, kRingLL128)) << "all_gather";
        DeleteCommWithArch(comm);
        comm = MakeRemoteFlushComm("gfx942", 2, 16);
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, kBytes, ncclFuncReduceScatter, kRingLL128)) << "gfx942";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_GatesLeaveChoiceUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_GatesLeaveChoiceUntouched",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        const size_t kBytes = (size_t)64 << 20;  // Tree/Simple on 2 nodes when every gate passes
        {
          ncclComm* comm = MakeRemoteFlushComm("gfx950", 2, 16, /*gdrFlushFlag=*/false);
          EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, kBytes)) << "flag off";
          DeleteCommWithArch(comm);
        }
        struct Case {
          const char* what;
          const char* arch;
          int nNodes, nRanks;
        };
        for (const Case& c : {Case{"single node", "gfx950", 1, 8}, Case{"9 nodes", "gfx950", 9, 72},
                              Case{"4 GPUs per node", "gfx950", 2, 8}, Case{"gfx942", "gfx942", 2, 16}}) {
          ncclComm* comm = MakeRemoteFlushComm(c.arch, c.nNodes, c.nRanks);
          EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, (size_t)c.nNodes * (32 << 20))) << c.what;
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, (size_t)c.nRanks * (8 << 20), ncclFuncReduceScatter,
                                                     kRingLL128))
              << c.what << ", reduce_scatter";
          DeleteCommWithArch(comm);
        }
        ncclComm* comm = MakeRemoteFlushComm("gfx950", 2, 16);
        EXPECT_EQ(std::make_pair((int)NCCL_ALGO_COLLNET_DIRECT, (int)NCCL_PROTO_LL),
                  ApplyRemoteFlushRule(comm, kBytes, ncclFuncAllReduce, {NCCL_ALGO_COLLNET_DIRECT, NCCL_PROTO_LL}))
            << "algorithm other than Ring or Tree";
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, kBytes, ncclFuncAllReduce, kRingLL, kTreeSimple))
            << "Tree/Simple unavailable";
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, (size_t)32 << 20, ncclFuncAllReduce, kRingLL, kRingLL128))
            << "Ring/LL128 unavailable";
        EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, kBytes, ncclFuncAllReduce, kRingLL, kRingSimple))
            << "an unrelated entry unavailable";
        DeleteCommWithArch(comm);
      });
}

namespace {
// gfx950 LL128: 448 KiB buffer, 8-word lines with 7 data words, so one Ring/LL128 loop moves
// 49 KiB per channel per rank: 24.5 MiB per node on 64 channels with the default buffer.
constexpr int kLl128BuffSize = 448 << 10;
constexpr size_t kOneLoopPerNode = (size_t)49 << 10 << 9;  // 49 KiB x 64 channels x 8 ranks

ncclComm* MakeRemoteFlushTuneComm(int nNodes, int nRanks, bool gdrFlushFlag = true) {
  ncclComm* comm = MakeRemoteFlushComm("gfx950", nNodes, nRanks, gdrFlushFlag);
  comm->buffSizes[NCCL_PROTO_LL128] = kLl128BuffSize;
  comm->p2pLl128BuffSize = kLl128BuffSize;
  comm->ll128LineElems = 8;
  comm->ll128DataElems = 7;
  comm->nChannels = 64;
  comm->topo->ll128Enabled = true;
  return comm;
}

int RemoteFlushChannels(ncclComm* comm, size_t nBytes) {
  float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  for (auto& row : table)
    for (float& t : row) t = 1.0f;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.algorithm = NCCL_ALGO_RING;
  info.protocol = NCCL_PROTO_LL;
  return rcclUpdateRemoteFlushAlgoProto(comm, nBytes, &info, table);
}
}  // namespace

namespace {
auto ForceFlagTune() { return ForceParam("RCCL_IB_GDR_FLUSH_FLAG_TUNE", int64_t(1)); }
}  // namespace

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_FlagTuneAllReduce) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_FlagTuneAllReduce",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        ScopedHook loadParam(g_loadParam, ForceFlagTune());
        for (int nNodes : {2, 4, 8}) {
          ncclComm* comm = MakeRemoteFlushTuneComm(nNodes, nNodes * 8);
          const size_t perNode = (size_t)nNodes << 20;  // 1 MB per node
          EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, 12 * perNode - nNodes)) << nNodes << " nodes";
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 12 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, nNodes * kOneLoopPerNode)) << nNodes << " nodes";
          EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, nNodes * (kOneLoopPerNode + 1))) << nNodes << " nodes";
          EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 64 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(48, RemoteFlushChannels(comm, 64 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(48, RemoteFlushChannels(comm, 128 * perNode - nNodes)) << nNodes << " nodes";
          EXPECT_EQ(0, RemoteFlushChannels(comm, 128 * perNode)) << nNodes << " nodes";
          EXPECT_EQ(0, RemoteFlushChannels(comm, 32 * perNode)) << nNodes << " nodes, Tree/Simple";
          DeleteCommWithArch(comm);
        }
        ncclComm* comm = MakeRemoteFlushTuneComm(16, 128);
        const size_t perNode = (size_t)16 << 20;
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, 8 * perNode - 16)) << "16 nodes";
        EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, 8 * perNode)) << "16 nodes";
        EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, 64 * perNode)) << "16 nodes";
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, 64 * perNode + 16)) << "16 nodes";
        DeleteCommWithArch(comm);
        for (int nNodes : {9, 32}) {
          comm = MakeRemoteFlushTuneComm(nNodes, nNodes * 8);
          EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, (size_t)nNodes * (32 << 20))) << nNodes << " nodes";
          DeleteCommWithArch(comm);
        }
        comm = MakeRemoteFlushTuneComm(2, 16, /*gdrFlushFlag=*/false);
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, (size_t)2 * (12 << 20))) << "flag off";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_FlagTuneUserChannelCountWins) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_FlagTuneUserChannelCountWins",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        ScopedHook loadParam(g_loadParam, ForceFlagTune());
        ncclComm* comm = MakeRemoteFlushTuneComm(2, 16);
        const size_t nBytes = (size_t)2 * (64 << 20);
        for (int64_t* param : {&g_paramMinNchannels, &g_paramMaxNchannels}) {
          const int64_t saved = *param;
          *param = 64;
          EXPECT_EQ(0, RemoteFlushChannels(comm, nBytes)) << "NCCL_MIN/MAX_NCHANNELS keeps the user's count";
          EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, nBytes)) << "the algorithm and protocol still apply";
          *param = saved;
        }
        EXPECT_EQ(48, RemoteFlushChannels(comm, nBytes));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_FlagTuneOffKeepsDefaultRule) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_FlagTuneOffKeepsDefaultRule",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeRemoteFlushTuneComm(2, 16);
        rcclScaleCollLl128BuffSize(comm);
        EXPECT_EQ(kLl128BuffSize, comm->buffSizes[NCCL_PROTO_LL128]) << "no scaled buffer";
        const size_t perNode = (size_t)2 << 20;
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, 12 * perNode)) << "Ring/LL128 starts at 16 MB per node";
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 16 * perNode));
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 32 * perNode - 2)) << "fixed 32 MB limit, not one loop";
        EXPECT_EQ(kTreeSimple, ApplyRemoteFlushRule(comm, 32 * perNode));
        EXPECT_EQ(0, RemoteFlushChannels(comm, 64 * perNode)) << "no channel override";
        EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, (size_t)16 * (6 << 20) + 16, ncclFuncReduceScatter, kRingLL128))
            << "reduce_scatter keeps the 6 MiB limit";
        DeleteCommWithArch(comm);
        comm = MakeRemoteFlushTuneComm(16, 128);
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, (size_t)16 * (32 << 20))) << "16 nodes untouched";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_FlagTuneScalesLl128Buffer) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_FlagTuneScalesLl128Buffer",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        ScopedHook loadParam(g_loadParam, ForceFlagTune());
        for (int nNodes : {2, 4, 8, 16}) {
          ncclComm* comm = MakeRemoteFlushTuneComm(nNodes, nNodes * 8);
          rcclScaleCollLl128BuffSize(comm);
          EXPECT_EQ(4 * kLl128BuffSize, comm->buffSizes[NCCL_PROTO_LL128]) << nNodes << " nodes";
          EXPECT_EQ(kLl128BuffSize, comm->p2pLl128BuffSize) << nNodes << " nodes, send/recv keeps the default";
          DeleteCommWithArch(comm);
        }
        struct Case {
          const char* what;
          const char* arch;
          int nNodes, nRanks;
          bool gdrFlushFlag, ll128Enabled;
        };
        for (const Case& c : {Case{"flag off", "gfx950", 2, 16, false, true},
                              Case{"LL128 disabled", "gfx950", 2, 16, true, false},
                              Case{"single node", "gfx950", 1, 8, true, true},
                              Case{"4 GPUs per node", "gfx950", 2, 8, true, true},
                              Case{"9 nodes", "gfx950", 9, 72, true, true},
                              Case{"gfx942", "gfx942", 2, 16, true, true}}) {
          ncclComm* comm = MakeRemoteFlushComm(c.arch, c.nNodes, c.nRanks, c.gdrFlushFlag);
          comm->buffSizes[NCCL_PROTO_LL128] = kLl128BuffSize;
          comm->p2pLl128BuffSize = kLl128BuffSize;
          comm->topo->ll128Enabled = c.ll128Enabled;
          rcclScaleCollLl128BuffSize(comm);
          EXPECT_EQ(kLl128BuffSize, comm->buffSizes[NCCL_PROTO_LL128]) << c.what;
          DeleteCommWithArch(comm);
        }
        // x4 lifts the Ring/LL128 one-loop limit to 98 MiB per node; Ring/Simple still takes over at 64 MB.
        ncclComm* comm = MakeRemoteFlushTuneComm(2, 16);
        rcclScaleCollLl128BuffSize(comm);
        const size_t perNode = (size_t)2 << 20;
        EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, 12 * perNode - 2));
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 48 * perNode));
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 64 * perNode - 2));
        EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 64 * perNode));
        EXPECT_EQ(48, RemoteFlushChannels(comm, 64 * perNode));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_ScaledBufferRaisesReduceScatterLimit) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateRemoteFlushAlgoProto_ScaledBufferRaisesReduceScatterLimit",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        const size_t k6M = (size_t)6 << 20, k7M = (size_t)7 << 20;
        ncclComm* comm = MakeRemoteFlushTuneComm(2, 16);
        EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 16 * (k6M + 1), ncclFuncReduceScatter, kRingLL128))
            << "default buffer keeps the 6 MiB limit";
        comm->buffSizes[NCCL_PROTO_LL128] = 4 * kLl128BuffSize;
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 16 * k7M, ncclFuncReduceScatter, kRingLL128));
        EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 16 * (k7M + 1), ncclFuncReduceScatter, kRingLL128));
        DeleteCommWithArch(comm);

        comm = MakeRemoteFlushTuneComm(16, 128);
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 128 * (k7M + 1), ncclFuncReduceScatter, kRingLL128))
            << "16 nodes with the default buffer keep the tuning model's limit";
        comm->buffSizes[NCCL_PROTO_LL128] = 4 * kLl128BuffSize;
        EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, 128 * k7M, ncclFuncReduceScatter, kRingLL128))
            << "16 nodes";
        EXPECT_EQ(kRingSimple, ApplyRemoteFlushRule(comm, 128 * (8 << 20), ncclFuncReduceScatter, kRingLL128))
            << "16 nodes, 8 MiB per rank";
        DeleteCommWithArch(comm);
      });
}

#if defined(ENABLE_LL128)
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_ScaledLl128BufferReduceScatterTo7MiB) {
  // rcclUpdateCollectiveProtocol picks LL128 up to 7 MiB per rank once the collective LL128 buffer is scaled,
  // on any node count (here 16).
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_ScaledLl128BufferReduceScatterTo7MiB",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeRemoteFlushTuneComm(16, 128);
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 0;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 0;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX] = 0;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = 6 << 20;
        auto protocolAt = [&](size_t perRank) {
          ncclTaskColl info{};
          info.func = ncclFuncReduceScatter;
          info.algorithm = NCCL_ALGO_RING;
          info.protocol = NCCL_PROTO_SIMPLE;
          rcclUpdateCollectiveProtocol(comm, perRank * comm->nRanks, &info, nullptr);
          return info.protocol;
        };
        const size_t k7M = (size_t)7 << 20;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocolAt(k7M)) << "default buffer: tuning model limit";
        comm->buffSizes[NCCL_PROTO_LL128] = 4 * kLl128BuffSize;
        EXPECT_EQ(NCCL_PROTO_LL128, protocolAt(k7M));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocolAt(k7M + 1));
        DeleteCommWithArch(comm);

        // Only measured on gfx950 with 8 GPUs per node: a scaled buffer elsewhere (for example a child comm that
        // took its parent's sizes) keeps the tuning model's limit.
        struct Case {
          const char* what;
          const char* arch;
          int nNodes, nRanks;
          bool gdrFlushFlag;
        };
        for (const Case& c : {Case{"4 GPUs per node", "gfx950", 16, 64, true},
                              Case{"flag off", "gfx950", 16, 128, false},
                              Case{"gfx942", "gfx942", 16, 128, true}}) {
          comm = MakeRemoteFlushTuneComm(c.nNodes, c.nRanks, c.gdrFlushFlag);
          if (strcmp(c.arch, "gfx950") != 0) {
            DeleteCommWithArch(comm);
            comm = MakeRemoteFlushComm(c.arch, c.nNodes, c.nRanks, c.gdrFlushFlag);
            comm->ll128LineElems = 8;
            comm->ll128DataElems = 7;
            comm->topo->ll128Enabled = true;
          }
          comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 0;
          comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 0;
          comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX] = 0;
          comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = 6 << 20;
          comm->p2pLl128BuffSize = kLl128BuffSize;
          comm->buffSizes[NCCL_PROTO_LL128] = 4 * kLl128BuffSize;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, protocolAt(k7M)) << c.what;
          EXPECT_EQ(NCCL_PROTO_LL128, protocolAt(6 << 20)) << c.what << ": the tuning model's limit still applies";
          DeleteCommWithArch(comm);
        }
      });
}
#endif  // ENABLE_LL128

namespace {
// Any value counts: presence alone is the gate.
void ExpectUserSettingLeavesChoiceUntouched(const char* var) {
  SetMicroEnvAbsent("NCCL_ALGO");
  SetMicroEnvAbsent("NCCL_PROTO");
  SetMicroEnv(var, "Ring");
  ncclComm* comm = MakeRemoteFlushComm("gfx950", 2, 16);
  EXPECT_EQ(kRingLL, ApplyRemoteFlushRule(comm, (size_t)64 << 20)) << var << " set";
  EXPECT_EQ(kRingLL128, ApplyRemoteFlushRule(comm, (size_t)16 * (8 << 20), ncclFuncReduceScatter, kRingLL128))
      << var << " set, reduce_scatter";
  DeleteCommWithArch(comm);
}
}  // namespace

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_UserAlgoLeavesChoiceUntouched) {
  RUN_ISOLATED_TEST("Wrap_UpdateRemoteFlushAlgoProto_UserAlgoLeavesChoiceUntouched",
                    []() { ExpectUserSettingLeavesChoiceUntouched("NCCL_ALGO"); });
}

TEST(WrapMicrotestIsolated, UpdateRemoteFlushAlgoProto_UserProtoLeavesChoiceUntouched) {
  RUN_ISOLATED_TEST("Wrap_UpdateRemoteFlushAlgoProto_UserProtoLeavesChoiceUntouched",
                    []() { ExpectUserSettingLeavesChoiceUntouched("NCCL_PROTO"); });
}

namespace {
constexpr size_t kKiB = 1024, kMiB = 1024 * 1024;

// The gfx1250 arch-table entries this change reads (rccl_arch_thresholds.cc).
// rccl-UnitTestsMicroWrap links no real tables (the fake rcclGetArchThresholds returns
// null), so tests hand this copy to the comm; RcclDdaTierThresholds.* (GPU) checks
// that the real table resolves to the same caps.
rcclArchThresholds MakeRankScaledTable() {
  rcclArchThresholds t{};
  t.ddaLLMax[ncclFuncAllReduce] = 32 * kMiB;
  t.ddaLLMax[ncclFuncAllGather] = 128 * kKiB;
  t.ddaLLMax[ncclFuncReduceScatter] = 1 * kMiB;
  t.ddaLL128Max[ncclFuncAllReduce] = 256 * kMiB;
  t.ddaLL128Max[ncclFuncAllGather] = 128 * kMiB;
  t.ddaLL128Max[ncclFuncReduceScatter] = 224 * kMiB;
  t.ddaVmmMax[ncclFuncAllReduce] = 16 * kMiB;
  t.ddaLLMaxPerRank[ncclFuncAllReduce] = 1 * kMiB;
  t.ddaLLMaxPerRank[ncclFuncAllGather] = 16 * kKiB;
  t.ddaLL128MaxPerRank[ncclFuncAllGather] = 16 * kMiB;
  t.ddaLL128MaxPerRank[ncclFuncReduceScatter] = 32 * kMiB;
  t.ddaVmmMaxPerRank[ncclFuncReduceScatter] = 2 * kMiB;
  t.rankScaledMinRanks = 8;
  t.rankScaledMaxBytes = 256 * kMiB;
  t.ddaRsLL128LargeCommMinRanks = 32;
  t.ddaRsLL128LargeCommMaxBytes = 512 * kMiB;
  t.ddaRsLLLargeCommMinRanks = 32;
  t.ddaRsLLLargeCommMaxBytes = 2 * kMiB;
  t.ddaArVmmFirstMinRanks = 32;
  t.ddaArVmmFirstMinBytes = 2 * kMiB;
  t.ddaArVmmFirstMaxPerRank = 512 * kKiB;
  t.ddaArRegCaptureMinBytes = 32 * kMiB;
  t.ddaArRegCapturePerRankBytes = 2 * kMiB;
  t.ddaArRegEagerMinShardBytes = 512 * kKiB;
  t.ddaArRegEagerMaxShardBytes = 1 * kMiB;
  t.ddaVmmBlockBudget = 2048;
  t.ddaVmmMinBlocks = 32;
  t.ddaVmmMaxBlocks = 128;
  t.arRingLL128MaxPerRank = 32 * kMiB;
  t.arTreeLL128Unlimited = true;
  t.arTreeMaxPerRank = 1 * kMiB;
  t.arTreeLLMaxPerRank = 32 * kKiB;
  t.agRingLL128MaxPerRank = 64 * kMiB;
  t.rsRingLL128MinPerRank = 512 * kKiB;
  t.rsRingLL128MaxPerRank = 8 * kMiB;
  t.rsRingLL128MaxPerRank1B = 32 * kMiB;
  t.rsRingSimpleCappedMaxPerRank = 32 * kMiB;
  t.rsRingSimpleCappedChannels = 128;
  t.rsSmallCommMaxRanks = 32;
  t.rsSmallCommRingLL128MaxPerRank = 32 * kMiB;
  t.rsDdaLL128NarrowMaxPerRank = 1 * kMiB;
  t.rsDdaLL128PackSlices = true;
  t.agRingLL128MaxPerRankMultiNode = 32 * kMiB;
  t.rsRingLL128MaxPerRankMultiNode = 32 * kMiB;
  t.symTdmMinR2[ncclFuncAllGather] = 64 * kMiB;
  t.symTdmMaxR2[ncclFuncAllGather] = 128 * kMiB;
  t.symTdmMaxR2Graph[ncclFuncAllGather] = 4096 * kMiB;
  t.symTdmCrossTrayMaxR2[ncclFuncAllGather] = 1024 * kMiB;
  return t;
}

const rcclArchThresholds* Gfx1250Table() {
  static const rcclArchThresholds table = MakeRankScaledTable();
  return &table;
}

// gfx1250 single-node comm carrying the arch table and tuning_model_11's AllReduce,
// AllGather and ReduceScatter LL / LL128 ranges.
constexpr uint64_t kGfx1250ArLL128Max = 16777216;
ncclComm* MakeGfx1250ProtocolComm(int nRanks) {
  ncclComm* comm = MakeCommWithArch("gfx1250");
  comm->nNodes = 1;
  comm->nRanks = nRanks;
  comm->archThresholds = Gfx1250Table();
  comm->topo->ll128Enabled = true;
  comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 0;
  comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 131072;
  comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX] = 131072;
  comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = kGfx1250ArLL128Max;
  for (int t : {RCCL_AG_TUNABLE, RCCL_RS_TUNABLE}) {
    comm->minMaxLLRange[t][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 0;
    comm->minMaxLLRange[t][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 1048576;
    comm->minMaxLLRange[t][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX] = 1048576;
  }
  comm->minMaxLLRange[RCCL_AG_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = 16777216;
  comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = 4194304;
  return comm;
}

// Protocol rcclUpdateCollectiveProtocol picks for `func` / `algorithm`. AllReduce
// passes the whole message; AllGather and ReduceScatter pass the per-rank share
// (nBytes is nRanks x that), matching rcclGetSizePerRank().
int ProtocolAfterUpdate(ncclComm* comm, ncclFunc_t func, int algorithm, size_t bytes,
                        ncclDataType_t dt = ncclFloat32) {
  ncclTaskColl info{};
  info.func = func;
  info.algorithm = algorithm;
  info.protocol = NCCL_PROTO_SIMPLE;
  info.datatype = dt;
  const size_t nBytes = func == ncclFuncAllReduce ? bytes : bytes * (size_t)comm->nRanks;
  rcclUpdateCollectiveProtocol(comm, nBytes, &info, nullptr);
  return info.protocol;
}
int ArProtocol(ncclComm* comm, int algorithm, size_t nBytes) {
  return ProtocolAfterUpdate(comm, ncclFuncAllReduce, algorithm, nBytes);
}
int RingProtocol(ncclComm* comm, ncclFunc_t func, size_t perRank, ncclDataType_t dt = ncclFloat32) {
  return ProtocolAfterUpdate(comm, func, NCCL_ALGO_RING, perRank, dt);
}
}  // namespace

// AICOMRCCL-1756: on 8+ rank single-node gfx1250 comms Tree AllReduce stays on LL up to
// nRanks x 32 KiB and leaves it one byte later. 4 ranks, two nodes, or no arch table
// keep the model's 128 KiB LL range. Holds with or without ENABLE_LL128.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250TreeAllReduceLLScalesWithRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250TreeAllReduceLLScalesWithRanks",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        for (int nRanks : {8, 64}) {
          ncclComm* comm = MakeGfx1250ProtocolComm(nRanks);
          const size_t cap = size_t(nRanks) * 32 * kKiB;
          EXPECT_EQ(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, cap)) << nRanks;
          EXPECT_NE(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, cap + 1)) << nRanks;
          EXPECT_NE(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_RING, cap)) << "Ring keeps the model range, " << nRanks;
          DeleteCommWithArch(comm);
        }
        ncclComm* comm = MakeGfx1250ProtocolComm(4);
        EXPECT_EQ(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, 131072));
        EXPECT_NE(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, 131073));
        comm->nRanks = 8;
        comm->nNodes = 2;
        EXPECT_NE(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, 131073)) << "two nodes";
        comm->nNodes = 1;
        comm->archThresholds = nullptr;
        EXPECT_NE(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, 131073)) << "no arch table";
        DeleteCommWithArch(comm);
      });
}

// The LL128 overrides sit inside rcclUpdateCollectiveProtocol's ENABLE_LL128 arm, so
// these only compile where that arm does (see the IsArchSupportedForFunc_LL128_* pair
// above for the same split).
#if defined(ENABLE_LL128)
// AICOMRCCL-2874: on gfx1250 Tree LL128 beats Tree Simple at every size, so a Tree
// AllReduce far past the model's LL128 ceiling stays on LL128. Ring at the same size,
// and Tree on a two-node comm, are the controls: they still drop to Simple.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250TreeAllReduceKeepsLL128) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250TreeAllReduceKeepsLL128",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(16);
        const size_t big = size_t(16) << 30;
        EXPECT_EQ(NCCL_PROTO_LL128, ArProtocol(comm, NCCL_ALGO_TREE, big));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, NCCL_ALGO_RING, big));
        EXPECT_EQ(NCCL_PROTO_LL, ArProtocol(comm, NCCL_ALGO_TREE, 1024)) << "LL range still wins small sizes";
        comm->nNodes = 2;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, NCCL_ALGO_TREE, big)) << "two nodes";
        DeleteCommWithArch(comm);
      });
}

// AICOMRCCL-2875: Ring AllReduce keeps LL128 up to nRanks x 32 MiB (inclusive), past the
// model's 16 MiB ceiling, and returns to Simple one byte later.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250RingAllReduceLL128ScalesWithRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250RingAllReduceLL128ScalesWithRanks",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        // Not a rank-scaled entry: it applies below rankScaledMinRanks too.
        for (int nRanks : {4, 8, 16, 64}) {
          ncclComm* comm = MakeGfx1250ProtocolComm(nRanks);
          const size_t cap = size_t(nRanks) * 32 * kMiB;
          EXPECT_EQ(NCCL_PROTO_LL128, ArProtocol(comm, NCCL_ALGO_RING, cap)) << nRanks;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, NCCL_ALGO_RING, cap + 1)) << nRanks;
          DeleteCommWithArch(comm);
        }
        // Two ranks with a 128 MiB model ceiling: nRanks x 32 MiB (64 MiB) sits below it,
        // so the model ceiling is the one that applies.
        constexpr uint64_t kModelCeiling = 128ULL << 20;
        ncclComm* comm = MakeGfx1250ProtocolComm(2);
        comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = kModelCeiling;
        EXPECT_EQ(NCCL_PROTO_LL128, ArProtocol(comm, NCCL_ALGO_RING, kModelCeiling));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, NCCL_ALGO_RING, kModelCeiling + 1));
        DeleteCommWithArch(comm);
      });
}

// Other arches keep the model ceiling for both algorithms.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_NonGfx1250AllReduceKeepsTableLL128Ceiling) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_NonGfx1250AllReduceKeepsTableLL128Ceiling",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        // gfx1250's ranges and rank count on another arch, which reaches the same arm via nNodes >= 2.
        ncclComm* comm = MakeCommWithArch("gfx90a");
        comm->nNodes = 2;
        comm->nRanks = 16;
        comm->topo->ll128Enabled = true;
        comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 131072;
        comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX] = 131072;
        comm->minMaxLLRange[RCCL_AR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = kGfx1250ArLL128Max;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, NCCL_ALGO_TREE, kGfx1250ArLL128Max + 1));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, NCCL_ALGO_RING, kGfx1250ArLL128Max + 1));
        EXPECT_EQ(NCCL_PROTO_LL128, ArProtocol(comm, NCCL_ALGO_RING, kGfx1250ArLL128Max));
        DeleteCommWithArch(comm);
      });
}

// Tree AllReduce takes LL128 right above the scaled LL range.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250TreeAllReduceLL128AboveLLRange) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250TreeAllReduceLL128AboveLLRange",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(8);
        EXPECT_EQ(NCCL_PROTO_LL128, ArProtocol(comm, NCCL_ALGO_TREE, 8 * 32 * kKiB + 1));
        DeleteCommWithArch(comm);
      });
}

// AllGather Ring keeps LL128 to 64 MiB per rank on 8+ rank single-node gfx1250 comms
// (model: 16 MiB); 4-rank comms keep the model, two-node comms take the multi-node ceiling.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250AllGatherRingLL128To64MiBPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250AllGatherRingLL128To64MiBPerRank",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(16);
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncAllGather, 64 * kMiB));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncAllGather, 64 * kMiB + 16));
        comm->nNodes = 2;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncAllGather, 32 * kMiB + 16)) << "two nodes";
        comm->nNodes = 1;
        comm->nRanks = 4;
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncAllGather, 16 * kMiB));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncAllGather, 16 * kMiB + 16));
        DeleteCommWithArch(comm);
      });
}

// ReduceScatter Ring on 8+ rank single-node gfx1250 comms: LL to 512 KiB per rank, LL128
// to 32 MiB per rank at 8-32 ranks and 8 MiB above (32 MiB for 1-byte types), Simple above.
// Two-node and 4-rank comms keep the model ranges.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250ReduceScatterRingRanges) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250ReduceScatterRingRanges",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(8);
        EXPECT_EQ(NCCL_PROTO_LL, RingProtocol(comm, ncclFuncReduceScatter, 512 * kKiB));
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 512 * kKiB + 16));
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB + 16));
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB, ncclFloat8e4m3));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB + 16, ncclFloat8e4m3));
        comm->nRanks = 16;
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB)) << "16 ranks";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB + 16)) << "16 ranks";
        comm->nRanks = 32;
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB)) << "32 ranks";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB + 16)) << "32 ranks";
        comm->nRanks = 64;
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 8 * kMiB)) << "64 ranks";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 8 * kMiB + 16)) << "64 ranks";
        comm->nRanks = 8;
        comm->nNodes = 2;
        EXPECT_EQ(NCCL_PROTO_LL, RingProtocol(comm, ncclFuncReduceScatter, 1 * kMiB)) << "two nodes";
        comm->nNodes = 1;
        comm->nRanks = 4;
        EXPECT_EQ(NCCL_PROTO_LL, RingProtocol(comm, ncclFuncReduceScatter, 1 * kMiB));
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 4 * kMiB));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 4 * kMiB + 16));
        DeleteCommWithArch(comm);
      });
}

// Multi-node gfx1250 AllGather / ReduceScatter: Ring LL128 to 32 MiB per rank (models: 16 / 4 MiB), Simple above.
// A larger model ceiling still applies; a zero entry and single-node comms keep the model.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250MultiNodeAgRsRingLL128To32MiBPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250MultiNodeAgRsRingLL128To32MiBPerRank",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(8);
        comm->nNodes = 2;
        for (ncclFunc_t func : {ncclFuncAllGather, ncclFuncReduceScatter}) {
          EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, func, 32 * kMiB)) << func;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, func, 32 * kMiB + 16)) << func;
        }
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB, ncclFloat8e4m3));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 32 * kMiB + 16, ncclFloat8e4m3));
        EXPECT_EQ(NCCL_PROTO_LL, RingProtocol(comm, ncclFuncReduceScatter, 1 * kMiB)) << "model LL range";

        constexpr uint64_t kModelCeiling = 64ULL << 20;
        comm->minMaxLLRange[RCCL_AG_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = kModelCeiling;
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncAllGather, kModelCeiling));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncAllGather, kModelCeiling + 16));
        comm->minMaxLLRange[RCCL_AG_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = 16 * kMiB;

        rcclArchThresholds zero = MakeRankScaledTable();
        zero.agRingLL128MaxPerRankMultiNode = 0;
        zero.rsRingLL128MaxPerRankMultiNode = 0;
        comm->archThresholds = &zero;
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncAllGather, 16 * kMiB)) << "zero entry";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncAllGather, 16 * kMiB + 16)) << "zero entry";
        EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, 4 * kMiB)) << "zero entry";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 4 * kMiB + 16)) << "zero entry";

        comm->archThresholds = Gfx1250Table();
        comm->nNodes = 1;
        comm->nRanks = 4;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncAllGather, 16 * kMiB + 16)) << "single node";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, 4 * kMiB + 16)) << "single node";
        DeleteCommWithArch(comm);
      });
}
#else
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250AllReduceLL128_DisabledAtCompileTime) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250AllReduceLL128_DisabledAtCompileTime",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(16);
        for (int algorithm : {NCCL_ALGO_TREE, NCCL_ALGO_RING}) {
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ArProtocol(comm, algorithm, 64 * kMiB)) << "algorithm=" << algorithm;
        }
        DeleteCommWithArch(comm);
      });
}
#endif  // ENABLE_LL128

namespace {
// DPX broadcast ceilings. Gfx1250Table() leaves both at 0, which is the SPX case.
rcclArchThresholds MakeDpxBroadcastTable() {
  rcclArchThresholds t{};
  t.bcRingLLMaxBytes = 16 * kKiB;
  t.bcRingLL128MaxBytes = 512 * kMiB;
  return t;
}

// tuning_model_11 broadcast ranges. AllReduce / AllGather / ReduceScatter come
// from MakeGfx1250ProtocolComm.
void SetModelBroadcastRanges(ncclComm* comm) {
  comm->minMaxLLRange[RCCL_BR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 0;
  comm->minMaxLLRange[RCCL_BR_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 2048;
  comm->minMaxLLRange[RCCL_BR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX] = 2048;
  comm->minMaxLLRange[RCCL_BR_TUNABLE][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX] = 16 * kMiB;
}

// The protocol rcclUpdateCollectiveProtocol leaves for Ring `func` when the model picked `seeded` from `table`.
int ProtocolOf(ncclComm* comm, ncclFunc_t func, size_t nBytes, int seeded = NCCL_PROTO_UNDEF,
               float (*table)[NCCL_NUM_PROTOCOLS] = nullptr) {
  float availableCosts[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS]{};
  ncclTaskColl info{};
  info.func = func;
  info.algorithm = NCCL_ALGO_RING;
  info.protocol = seeded;
  rcclUpdateCollectiveProtocol(comm, nBytes, &info, table != nullptr ? table : availableCosts);
  return info.protocol;
}
}  // namespace

// gfx1250 DPX broadcast uses the arch table's total-byte ceilings at every node
// count, including 12. SPX is Gfx1250Table(), whose ceilings are 0, so it keeps
// tuning_model_11's per-rank ranges.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250DpxBroadcastUsesTotalBytes) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250DpxBroadcastUsesTotalBytes",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds dpx = MakeDpxBroadcastTable();
        const size_t llMax = 16 * kKiB;
        const size_t ll128Max = 512 * kMiB;
        const struct {
          int nNodes;
          int nRanks;
        } scales[] = {{1, 8}, {2, 16}, {4, 32}, {8, 64}, {12, 96}};
        for (const auto& scale : scales) {
          ncclComm* comm = MakeGfx1250ProtocolComm(scale.nRanks);
          comm->nNodes = scale.nNodes;
          comm->archThresholds = &dpx;
          SetModelBroadcastRanges(comm);
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 0)) << scale.nNodes;
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, llMax)) << scale.nNodes;
          EXPECT_EQ(NCCL_PROTO_LL128, ProtocolOf(comm, ncclFuncBroadcast, llMax + 1)) << scale.nNodes;
          EXPECT_EQ(NCCL_PROTO_LL128, ProtocolOf(comm, ncclFuncBroadcast, ll128Max)) << scale.nNodes;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, ll128Max + 1)) << scale.nNodes;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, (size_t)16 << 30)) << scale.nNodes;
          // The broadcast ceilings must not move AllReduce off its per-rank model.
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncAllReduce, 100 * kKiB)) << scale.nNodes;
          DeleteCommWithArch(comm);
        }

        // SPX table is installed, with a zero LL128 ceiling, so the guard in
        // rcclBroadcastTotalByteTable is what keeps the per-rank model. 16 KiB + 1
        // on 8 ranks is still 2048 B/rank (LL). 256 MiB is 32 MiB/rank, past the
        // model's 16 MiB LL128 ceiling (Simple).
        ncclComm* spx = MakeGfx1250ProtocolComm(8);
        SetModelBroadcastRanges(spx);
        ASSERT_NE(spx->archThresholds, nullptr);
        EXPECT_EQ((size_t)0, spx->archThresholds->bcRingLLMaxBytes);
        EXPECT_EQ((size_t)0, spx->archThresholds->bcRingLL128MaxBytes);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(spx, ncclFuncBroadcast, llMax + 1));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(spx, ncclFuncBroadcast, 256 * kMiB));
        DeleteCommWithArch(spx);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250DpxBroadcastHonorsUserProto) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250DpxBroadcastHonorsUserProto",
      []() {
        SetMicroEnv("NCCL_PROTO", "LL128");
        const rcclArchThresholds dpx = MakeDpxBroadcastTable();
        ncclComm* comm = MakeGfx1250ProtocolComm(8);
        comm->archThresholds = &dpx;
        ncclTaskColl info{};
        info.func = ncclFuncBroadcast;
        info.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, 1024, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol);
        DeleteCommWithArch(comm);
      });
}

#if defined(ENABLE_LL128)
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_Gfx1250DpxBroadcastWithoutLl128FallsToSimple) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_Gfx1250DpxBroadcastWithoutLl128FallsToSimple",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds dpx = MakeDpxBroadcastTable();
        ncclComm* comm = MakeGfx1250ProtocolComm(64);
        comm->nNodes = 8;
        comm->archThresholds = &dpx;
        comm->topo->ll128Enabled = false;
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 16 * kKiB));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 16 * kKiB + 1));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 512 * kMiB));
        DeleteCommWithArch(comm);
      });
}
#endif

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_UndefinedTuningWarnsOnceForSupportedArch) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_UndefinedTuningWarnsOnceForSupportedArch",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        // minMaxLLRange left zero-initialized: both llMax and ll128Max read as RCCL_LL_LIMITS_UNDEFINED.
        ncclTaskColl info{};
        info.func = ncclFuncAllReduce;
        std::string log1 = RcclUnitTesting::CaptureLog([&]() { rcclUpdateCollectiveProtocol(comm, 1024, &info, nullptr); });
        EXPECT_NE(std::string::npos, log1.find("LL cutoff points not detected"));
        std::string log2 = RcclUnitTesting::CaptureLog([&]() { rcclUpdateCollectiveProtocol(comm, 1024, &info, nullptr); });
        EXPECT_EQ(std::string::npos, log2.find("LL cutoff points not detected")); // warn-once latch
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclUpdateThreadThreshold -- rccl_wrap.cc:333-356. Caches its three-name
// getenv probe in a function-local static; isolated per case.
// ===========================================================================

TEST(WrapMicrotestIsolated, UpdateThreadThreshold_TunedValueScalesByNRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateThreadThreshold_TunedValueScalesByNRanks",
      []() {
        SetMicroEnvAbsent("NCCL_THREAD_THRESHOLDS");
        SetMicroEnvAbsent("NCCL_MAX_NCHANNELS");
        SetMicroEnvAbsent("NCCL_MIN_NCHANNELS");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX] = 10;
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_LL;
        int threadThreshold = -1;
        rcclUpdateThreadThreshold(comm, /*nBytes=*/1024, &info, threadThreshold);
        EXPECT_EQ(40, threadThreshold); // 10 * nRanks(4)
        DeleteCommWithArch(comm);
      });
}

// The inner `tunedThreshold != RCCL_LL_LIMITS_UNDEFINED` guard had only ever
// been proven on its true side: every other test here either sets a real
// tuned value or is stopped by the outer env/nNodes guard before reaching
// this line at all. Identical setup to the test above, but with
// minMaxLLRange left zero-initialized, so the tuning table has no entry for
// this coll/protocol and the caller's threadThreshold must survive untouched.
TEST(WrapMicrotestIsolated, UpdateThreadThreshold_UndefinedTunedValueLeavesThresholdUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateThreadThreshold_UndefinedTunedValueLeavesThresholdUntouched",
      []() {
        SetMicroEnvAbsent("NCCL_THREAD_THRESHOLDS");
        SetMicroEnvAbsent("NCCL_MAX_NCHANNELS");
        SetMicroEnvAbsent("NCCL_MIN_NCHANNELS");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        // minMaxLLRange left zero-initialized == RCCL_LL_LIMITS_UNDEFINED.
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_LL;
        int threadThreshold = -1;
        rcclUpdateThreadThreshold(comm, /*nBytes=*/1024, &info, threadThreshold);
        EXPECT_EQ(-1, threadThreshold); // untouched -- no tuned entry to scale
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateThreadThreshold_UserOverrideLeavesThresholdUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateThreadThreshold_UserOverrideLeavesThresholdUntouched",
      []() {
        SetMicroEnv("NCCL_THREAD_THRESHOLDS", "anything");
        SetMicroEnvAbsent("NCCL_MAX_NCHANNELS");
        SetMicroEnvAbsent("NCCL_MIN_NCHANNELS");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX] = 10;
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_LL;
        int threadThreshold = -1;
        rcclUpdateThreadThreshold(comm, /*nBytes=*/1024, &info, threadThreshold);
        EXPECT_EQ(-1, threadThreshold); // untouched
        DeleteCommWithArch(comm);
      });
}

// The override test above only ever exercises the first of the three
// cascaded getenv probes (NCCL_THREAD_THRESHOLDS present short-circuits the
// other two). These two isolate the second and third probes as the one that
// actually finds a value, so deleting either line still gets caught.
TEST(WrapMicrotestIsolated, UpdateThreadThreshold_SecondEnvProbeAloneOverrides) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateThreadThreshold_SecondEnvProbeAloneOverrides",
      []() {
        SetMicroEnvAbsent("NCCL_THREAD_THRESHOLDS");
        SetMicroEnv("NCCL_MAX_NCHANNELS", "anything");
        SetMicroEnvAbsent("NCCL_MIN_NCHANNELS");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX] = 10;
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_LL;
        int threadThreshold = -1;
        rcclUpdateThreadThreshold(comm, /*nBytes=*/1024, &info, threadThreshold);
        EXPECT_EQ(-1, threadThreshold); // untouched
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateThreadThreshold_ThirdEnvProbeAloneOverrides) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateThreadThreshold_ThirdEnvProbeAloneOverrides",
      []() {
        SetMicroEnvAbsent("NCCL_THREAD_THRESHOLDS");
        SetMicroEnvAbsent("NCCL_MAX_NCHANNELS");
        SetMicroEnv("NCCL_MIN_NCHANNELS", "anything");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        comm->minMaxLLRange[RCCL_RS_TUNABLE][NCCL_PROTO_LL][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX] = 10;
        ncclTaskColl info{};
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_LL;
        int threadThreshold = -1;
        rcclUpdateThreadThreshold(comm, /*nBytes=*/1024, &info, threadThreshold);
        EXPECT_EQ(-1, threadThreshold); // untouched
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclSetPipelining -- rccl_wrap.cc:358-387. Gated on RCCL_PARAM
// disableReduceCopyPipelining and PipelineAllDTypes, both already routed
// through g_loadParam by this file's own RCCL_PARAM redirect above -- no new
// seam needed. No caching, no isolation needed.
// ===========================================================================

TEST(WrapMicrotest, SetPipelining_ParamDisabledLeavesPipelineOff) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_DISABLE_REDUCE_COPY_PIPELINING", int64_t(1)));
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(0, info.pipeline); // would be 1 without the disable check short-circuiting first
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx950ArchLeavesPipelineOffRegardlessOfParam) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(0, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942Bf16AllReduceSingleNodeSetsPipeline) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(1, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942Bf16AllReduceMultiNodeAtLimitSetsPipeline) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 2; // log2i(2) == 1, so the bf16 limit equation gives exactly 512MB
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/(1ULL << 29), &info);
  EXPECT_EQ(1, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942Bf16AllReduceMultiNodeAboveLimitLeavesPipelineOff) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 2; // same 512MB limit as above, one byte past it
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/(1ULL << 29) + 1, &info);
  EXPECT_EQ(0, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942Bf16ReduceScatterSetsPipelineRegardlessOfSize) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4; // arbitrary >1: no size gate applies to this func, unlike AllReduce
  ncclTaskColl info{};
  info.func = ncclFuncReduceScatter;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/(1ULL << 40), &info); // deliberately huge
  EXPECT_EQ(1, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942Bf16ReduceSetsPipeline) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(1, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942Bf16OtherFuncDefaultArmLeavesPipelineOff) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllGather; // not AllReduce/ReduceScatter/Reduce -- falls to switch's default: arm
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(0, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942NonBf16WithoutOverrideLeavesPipelineOff) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclFloat32; // not bf16; PipelineAllDTypes defaults to 0, so dtypeOK is false
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(0, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_Gfx942NonBf16WithAllDTypesOverrideSetsPipeline) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_PIPELINE_ALL_DATA_TYPES", int64_t(1)));
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclFloat32; // not bf16, but the override makes dtypeOK true anyway
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(1, info.pipeline);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPipelining_NonGfx942ArchLeavesPipelineOff) {
  ncclComm* comm = MakeCommWithArch("gfx90a"); // not gfx942, not gfx950
  comm->nNodes = 1;
  ncclTaskColl info{};
  info.func = ncclFuncAllReduce;
  info.datatype = ncclBfloat16;
  rcclSetPipelining(comm, /*nBytes=*/1024, &info);
  EXPECT_EQ(0, info.pipeline);
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclOverrideProtocol / rcclOverrideAlgorithm -- rccl_wrap.cc:279-331. Both
// cache their env var and its parsed table index in function-local statics;
// isolated per case. rcclOverrideAlgorithm is structurally identical (same
// shape, algorithm/protocol swapped), so only its unset-passthrough and
// successful-override arms are re-verified here.
//
// Mutation-testing note: rcclOverrideProtocol's `protoVal > NCCL_PROTO_UNDEF`
// guard (line 293) mutated to `>=` is an equivalent mutant -- protoVal only
// ever reaches this line as either a successfully-parsed index (always > -1)
// or after an early return on parse failure, so it can never actually equal
// NCCL_PROTO_UNDEF(-1) here. No input can distinguish `>` from `>=` at this
// point. Confirmed by re-applying the mutation directly against this build
// and observing all four tests below still pass, then reverting.
// ===========================================================================

TEST(WrapMicrotestIsolated, OverrideProtocol_UnsetEnvLeavesProtocolUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideProtocol_UnsetEnvLeavesProtocolUntouched",
      []() {
        SetMicroEnvAbsent("RCCL_OVERRIDE_PROTO");
        const char* protoStr[] = {"LL", "LL128", "SIMPLE"};
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl info{};
        info.protocol = NCCL_PROTO_SIMPLE;
        EXPECT_EQ(ncclSuccess, rcclOverrideProtocol(protoStr, table, &info));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol);
      });
}

TEST(WrapMicrotestIsolated, OverrideProtocol_ValidMatchOverridesProtocol) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideProtocol_ValidMatchOverridesProtocol",
      []() {
        SetMicroEnv("RCCL_OVERRIDE_PROTO", "LL128");
        const char* protoStr[] = {"LL", "LL128", "SIMPLE"};
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {}; // all zero: not NCCL_ALGO_PROTO_IGNORE
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_TREE;
        info.protocol = NCCL_PROTO_SIMPLE;
        EXPECT_EQ(ncclSuccess, rcclOverrideProtocol(protoStr, table, &info));
        EXPECT_EQ(NCCL_PROTO_LL128, info.protocol);
      });
}

TEST(WrapMicrotestIsolated, OverrideProtocol_IgnoredComboReturnsInternalError) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideProtocol_IgnoredComboReturnsInternalError",
      []() {
        SetMicroEnv("RCCL_OVERRIDE_PROTO", "LL128");
        const char* protoStr[] = {"LL", "LL128", "SIMPLE"};
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        table[NCCL_ALGO_TREE][NCCL_PROTO_LL128] = NCCL_ALGO_PROTO_IGNORE;
        ncclTaskColl info{};
        info.func = ncclFuncAllReduce;
        info.algorithm = NCCL_ALGO_TREE;
        info.protocol = NCCL_PROTO_SIMPLE;
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_EQ(ncclInternalError, rcclOverrideProtocol(protoStr, table, &info)); });
        EXPECT_NE(std::string::npos, log.find("Failed to force unsupported protocol"));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol); // untouched
      });
}

TEST(WrapMicrotestIsolated, OverrideProtocol_UnmatchedStringReturnsInvalidUsage) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideProtocol_UnmatchedStringReturnsInvalidUsage",
      []() {
        SetMicroEnv("RCCL_OVERRIDE_PROTO", "bogus");
        const char* protoStr[] = {"LL", "LL128", "SIMPLE"};
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl info{};
        info.protocol = NCCL_PROTO_SIMPLE;
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_EQ(ncclInvalidUsage, rcclOverrideProtocol(protoStr, table, &info)); });
        EXPECT_NE(std::string::npos, log.find("Invalid algo or protocol string"));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol); // untouched
      });
}

// rcclOverrideProtocol's own `static bool validInput` latch (rccl_wrap.cc:283-
// 284) had never seen its early-return arm fire (llvm-cov: [True: 0, False:
// 5]) -- every prior test made exactly one call per isolated process. A
// second call after a failed parse returns from the cached validInput=false
// arm. The status assertion pins that arm; log silence is only a secondary
// check because rcclGetAlgoProtoIndex has its own warn-once latch.
TEST(WrapMicrotestIsolated, OverrideProtocol_SecondCallAfterFailureReturnsInvalidUsageWithoutReparsing) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideProtocol_SecondCallAfterFailureReturnsInvalidUsageWithoutReparsing",
      []() {
        SetMicroEnv("RCCL_OVERRIDE_PROTO", "bogus");
        const char* protoStr[] = {"LL", "LL128", "SIMPLE"};
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl info{};
        info.protocol = NCCL_PROTO_SIMPLE;
        EXPECT_EQ(ncclInvalidUsage, rcclOverrideProtocol(protoStr, table, &info));
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_EQ(ncclInvalidUsage, rcclOverrideProtocol(protoStr, table, &info)); });
        EXPECT_EQ(std::string::npos, log.find("Invalid algo or protocol string"))
            << "the repeated invalid input should not emit another warning";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol);
      });
}

TEST(WrapMicrotestIsolated, OverrideAlgorithm_UnsetEnvLeavesAlgorithmUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideAlgorithm_UnsetEnvLeavesAlgorithmUntouched",
      []() {
        SetMicroEnvAbsent("RCCL_OVERRIDE_ALGO");
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_TREE;
        EXPECT_EQ(ncclSuccess, rcclOverrideAlgorithm(ncclAlgoStr, table, &info));
        EXPECT_EQ(NCCL_ALGO_TREE, info.algorithm);
      });
}

TEST(WrapMicrotestIsolated, OverrideAlgorithm_ValidMatchOverridesAlgorithm) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideAlgorithm_ValidMatchOverridesAlgorithm",
      []() {
        // Pin a spelling that differs from the old test-local uppercase table.
        SetMicroEnv("RCCL_OVERRIDE_ALGO", "CollNetDirect");
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {}; // all zero: not NCCL_ALGO_PROTO_IGNORE
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_TREE;
        info.protocol = NCCL_PROTO_SIMPLE;
        EXPECT_EQ(ncclSuccess, rcclOverrideAlgorithm(ncclAlgoStr, table, &info));
        EXPECT_EQ(NCCL_ALGO_COLLNET_DIRECT, info.algorithm);
      });
}

// Complementary proof for rcclOverrideAlgorithm's own, separate `static bool
// validInput` latch (rccl_wrap.cc:310-311) -- same early-return status proof
// as rcclOverrideProtocol's above, with its own distinct static local.
TEST(WrapMicrotestIsolated, OverrideAlgorithm_SecondCallAfterFailureReturnsInvalidUsageWithoutReparsing) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideAlgorithm_SecondCallAfterFailureReturnsInvalidUsageWithoutReparsing",
      []() {
        SetMicroEnv("RCCL_OVERRIDE_ALGO", "bogus");
        float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {};
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_TREE;
        EXPECT_EQ(ncclInvalidUsage, rcclOverrideAlgorithm(ncclAlgoStr, table, &info));
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_EQ(ncclInvalidUsage, rcclOverrideAlgorithm(ncclAlgoStr, table, &info)); });
        EXPECT_EQ(std::string::npos, log.find("Invalid algo or protocol string"))
            << "the repeated invalid input should not emit another warning";
        EXPECT_EQ(NCCL_ALGO_TREE, info.algorithm);
      });
}

// ===========================================================================
// rcclSetPxn / rcclSetP2pNetChunkSize -- remaining getenv-driven paths
// (rccl_wrap.cc:1370-1415; the cached fast-path is covered earlier in this
// file). Neither caches across calls itself (comm->pxnDisable/
// p2pNetChunkSize is the cache, and each test starts from RCCL_VALUE_UNSET),
// so these run in-process rather than isolated -- just SetMicroEnv/
// ClearMicroEnv around each call.
// ===========================================================================

TEST(WrapMicrotest, SetPxn_UnsupportedArchReturnsInvalidRegardlessOfEnv) {
  ncclComm* comm = MakeCommWithArch("gfx90a");
  SetMicroEnvAbsent("NCCL_PXN_DISABLE");
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(RCCL_VALUE_INVALID, rcclPxnDisable);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

// enableCustColl's `(archGfx942 || archGfx950) && (inputStr && !atoi(inputStr))`
// assignment is only OBSERVABLE when the function early-returns, because the
// non-early-return path overwrites it with `!pxnDisable` further down. The
// tests that do assert it all use a supported arch, so none can tell the outer
// `&&` from `||` -- a mutation sweep confirmed that mutant survives. An
// unsupported arch WITH the env var present is the one combination that
// separates them: the arch half is false while the env half is true, so `&&`
// gives false and `||` gives true.
TEST(WrapMicrotest, SetPxn_UnsupportedArchWithEnvLeavesCustCollFalse) {
  ncclComm* comm = MakeCommWithArch("gfx90a");
  comm->enableCustColl = true; // seeded true so a failure to assign is visible
  SetMicroEnv("NCCL_PXN_DISABLE", "0");
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(RCCL_VALUE_INVALID, rcclPxnDisable);
  EXPECT_FALSE(comm->enableCustColl)
      << "unsupported arch must clear enableCustColl even when NCCL_PXN_DISABLE is set";
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPxn_EnvPresentReturnsInvalidAndSetsCustCollFromValue) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  SetMicroEnv("NCCL_PXN_DISABLE", "0"); // present -- early-returns INVALID regardless of its own value
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(RCCL_VALUE_INVALID, rcclPxnDisable);
  EXPECT_TRUE(comm->enableCustColl); // gfx942 && inputStr("0") && !atoi("0")==true
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPxn_Gfx942AboveThresholdEnablesPxn) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 64; // >= the gfx942 threshold
  SetMicroEnvAbsent("NCCL_PXN_DISABLE");
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(0, rcclPxnDisable);
  EXPECT_EQ(0, comm->pxnDisable);
  EXPECT_TRUE(comm->enableCustColl); // enableCustColl = !pxnDisable = !0 = true
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPxn_Gfx942MidRangeUsesGfx942ThresholdNotGfx950s) {
  // 40 is between the two archs' real thresholds (32 for gfx950, 64 for
  // gfx942): distinguishes "used the right arch's threshold" from a
  // threshold mix-up, which nRanks=64/31 alone (the tests below) can't.
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 40;
  SetMicroEnvAbsent("NCCL_PXN_DISABLE");
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(1, rcclPxnDisable); // 40 < 64 (gfx942's real threshold)
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetPxn_Gfx950BelowThresholdDisablesPxn) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 31; // below the gfx950 threshold (32)
  SetMicroEnvAbsent("NCCL_PXN_DISABLE");
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(1, rcclPxnDisable);
  EXPECT_FALSE(comm->enableCustColl); // enableCustColl = !pxnDisable = !1 = false
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

// Closes the gap flagged above: the only prior gfx950 test used
// nRanks=31 (below threshold, disabled). This proves gfx950's own ">= 32"
// comparison also correctly enables PXN on the other side of its boundary --
// previously only proven for gfx942 (a completely different branch).
TEST(WrapMicrotest, SetPxn_Gfx950AtOrAboveThresholdEnablesPxn) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 32; // exactly at the gfx950 threshold
  SetMicroEnvAbsent("NCCL_PXN_DISABLE");
  int rcclPxnDisable = -100;
  rcclSetPxn(comm, rcclPxnDisable);
  EXPECT_EQ(0, rcclPxnDisable);
  EXPECT_TRUE(comm->enableCustColl); // enableCustColl = !pxnDisable = !0 = true
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

// rcclSetP2pNetChunkSize's final `else WARN(...)` arm (rccl_wrap.cc:1409-1411)
// is dead: reaching it requires archGfx942 and archGfx950 both false, but
// the guard three lines above already returns early whenever neither arch
// matches. Classified Dead, not contrived, same convention as
// rcclGetAlgoName's documented unreachable default.
TEST(WrapMicrotest, SetP2pNetChunkSize_UnsupportedArchReturnsInvalidRegardlessOfEnv) {
  ncclComm* comm = MakeCommWithArch("gfx90a");
  SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(RCCL_VALUE_INVALID, rcclP2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetP2pNetChunkSize_Gfx942AboveThresholdUsesLargeChunk) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 64;
  SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(1 << 19, rcclP2pNetChunkSize);
  EXPECT_EQ(1 << 19, comm->p2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetP2pNetChunkSize_Gfx942BelowThresholdUsesSmallChunk) {
  // Below 64: distinguishes the gfx942 ternary's small-chunk arm from the
  // large-chunk one above -- the only other gfx942 case uses nRanks = 64.
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 10;
  SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(1 << 17, rcclP2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetP2pNetChunkSize_Gfx950MidRangeUsesMidChunk) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 16; // >= 16, < 32: the middle tier
  SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(1 << 18, rcclP2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetP2pNetChunkSize_Gfx950LowRangeUsesSmallChunk) {
  // 10 is below gfx950's real mid-tier threshold (16): distinguishes the
  // low tier from a threshold that drifted lower (nRanks=16 alone, the test
  // above, can't tell 16 from a mutated ">= 8").
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 10;
  SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(1 << 17, rcclP2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

// Closes the gap flagged above: gfx950's high tier (nRanks >= 32, 1<<19) had
// no test at all -- the only place 1<<19 was previously verified was via
// gfx942's completely separate above-threshold test.
TEST(WrapMicrotest, SetP2pNetChunkSize_Gfx950HighRangeUsesLargeChunk) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 32; // exactly at gfx950's high-tier threshold
  SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(1 << 19, rcclP2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetP2pNetChunkSize_EnvPresentReturnsInvalid) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  SetMicroEnv("NCCL_P2P_NET_CHUNKSIZE", "12345");
  int rcclP2pNetChunkSize = -100;
  rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
  EXPECT_EQ(RCCL_VALUE_INVALID, rcclP2pNetChunkSize);
  ClearMicroEnv();
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclUseHierarchicalAllGather -- rccl_wrap.cc:706-713. No cached statics
// (rcclParamHierarchicalAllGather's real default is 1, the "enabled" value,
// so the interesting branches are reachable without the g_loadParam seam);
// plain comm-field setup, no isolation needed.
// ===========================================================================

TEST(WrapMicrotest, UseHierarchicalAllGather_FewerThan8NodesReturnsFalse) {
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 7;
  EXPECT_FALSE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/1024));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, UseHierarchicalAllGather_NotInitializedReturnsFalse) {
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 8;
  comm->hierarchicalCommsInitialized = false;
  EXPECT_FALSE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/1024));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, UseHierarchicalAllGather_WithinThresholdReturnsTrue) {
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 8; // rcclHierarchicalTempBufferSize(8, true, false) == 32MiB
  comm->hierarchicalCommsInitialized = true;
  // Exactly at the threshold: distinguishes the guard's <= from a plain <.
  EXPECT_TRUE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/1ull << 25));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, UseHierarchicalAllGather_AboveThresholdReturnsFalse) {
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 8;
  comm->hierarchicalCommsInitialized = true;
  EXPECT_FALSE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/(1ull << 25) + 1)); // > 32MiB
  DeleteCommWithArch(comm);
}

// The default floor is 16 bytes per rank at any rank count.
TEST(WrapMicrotest, UseHierarchicalAllGather_MinBytesIsPerRank) {
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 32;
  comm->nRanks = 256;
  comm->hierarchicalCommsInitialized = true;
  EXPECT_FALSE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/8 * 256));
  EXPECT_FALSE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/16 * 256 - 1));
  EXPECT_TRUE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/16 * 256));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotestIsolated, UseHierarchicalAllGather_ParamDisabledReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseHierarchicalAllGather_ParamDisabledReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_ALLGATHER", int64_t(0));
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 8;
        comm->hierarchicalCommsInitialized = true;
        EXPECT_FALSE(rcclUseHierarchicalAllGather(comm, /*msgSize=*/1024));
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclUseAllGatherDirect -- rccl_wrap.cc:715-764. Caches the RCCL_PARAM
// disable-flag and a real getenv() threshold probe, both in function-local
// statics; isolated per case.
// ===========================================================================

TEST(WrapMicrotestIsolated, UseAllGatherDirect_ParamDisabledReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_ParamDisabledReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_DIRECT_ALLGATHER_DISABLE", int64_t(1));
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks = 8; // rankMultiple == 0 -- isolates this guard from the final !rankMultiple conjunct
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseAllGatherDirect_Gfx950WithinAutoThresholdReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_Gfx950WithinAutoThresholdReturnsTrue",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1; // auto threshold -> 8MiB
        comm->nRanks = 8; // rankMultiple == 0
        size_t msgSize = 1024;
        EXPECT_TRUE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseAllGatherDirect_UserThresholdBypassesAllAutomaticClamps) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_UserThresholdBypassesAllAutomaticClamps",
      []() {
        SetMicroEnv("RCCL_DIRECT_ALLGATHER_THRESHOLD", "16777216"); // explicit 16MiB
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1; // automatic gfx950 threshold would clamp to 8MiB
        comm->nRanks = 8;
        size_t msgSize = 12 << 20;
        EXPECT_TRUE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseAllGatherDirect_CtaPolicyZeroDisablesOnSingleNode) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_CtaPolicyZeroDisablesOnSingleNode",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 8; // rankMultiple == 0 -- isolates this guard from the final !rankMultiple conjunct
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// Closes a real gap: every prior gfx950 test used nNodes==1 (the "else if
// (comm->nNodes < 64)" arm at rccl_wrap.cc:751 had never executed at all --
// llvm-cov showed 0 hits in either direction). nNodes=2 skips the ==1 arm
// and lands in the node-scaled branch (threshold = nNodes * 2097152).
TEST(WrapMicrotestIsolated, UseAllGatherDirect_Gfx950MultiNodeUnder64UsesNodeScaledThreshold) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_Gfx950MultiNodeUnder64UsesNodeScaledThreshold",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2; // > 1 (skips the ==1 arm), < 64 (this arm's own gate)
        comm->nRanks = 8; // rankMultiple == 0
        size_t msgSize = 4194304; // exactly nNodes(2) * 2097152 -- at the computed threshold
        EXPECT_TRUE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// Pins that gfx942 takes the ELSE-IF arm (flat 4MiB), not the gfx950 one.
// Every other test here uses gfx950, so nothing separated the two arms: a
// sweep showed the `!userThresholdInput && IsArchMatch(gfx950)` -> `||` mutant
// survives, because `!userThresholdInput` alone is then enough to enter the
// gfx950 block on ANY arch, which for single-node raises the threshold to
// 8MiB. msgSize sits between the two (4MiB < 6MiB < 8MiB), so the correct arm
// rejects it and the mutated one accepts it.
TEST(WrapMicrotestIsolated, UseAllGatherDirect_Gfx942UsesItsOwnFlatThresholdNotGfx950s) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_Gfx942UsesItsOwnFlatThresholdNotGfx950s",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 1;
        comm->nRanks = 8;          // rankMultiple == 0
        comm->symmetricSupport = 0; // keeps the CTA-policy guard above from firing
        size_t msgSize = 6000000;   // > gfx942's 4194304, < gfx950 single-node's 8388608
        EXPECT_FALSE(rcclUseAllGatherDirect(comm, msgSize))
            << "gfx942's threshold is a flat 4MiB; it must not pick up gfx950's 8MiB single-node value";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseAllGatherDirect_NonMultipleOf8RanksReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_NonMultipleOf8RanksReturnsFalse",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 9; // 9 % 8 != 0
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// Default policy disables Direct AllGather on AINIC only for nNodes > 8.
// nNodes=9 plus gfx950 / nRanks=8 / small msgSize would otherwise return
// true (cust-coll + threshold + rank-multiple all pass), so this isolates
// the AINIC scale gate.
TEST(WrapMicrotestIsolated, UseAllGatherDirect_AinicDisablesDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_UseAllGatherDirect_AinicDisablesDirect",
      []() {
        ScopedHook useAinic(g_useAinic, []() { return true; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 9;
        comm->nRanks = 8;
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseAllGatherDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclUseReduceScatterDirect -- rccl_wrap.cc:1319-1357. Caches the
// RCCL_PARAM disable-flag in a function-local static; isolated per case.
// ===========================================================================

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_ParamDisabledReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_ParamDisabledReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_DIRECT_REDUCE_SCATTER_DISABLE", int64_t(1));
        ncclComm* comm = MakeCommWithArch("gfx950");
        // nNodes=8 + a small msgSize would return true unconditionally (line
        // 1353) if this guard were deleted -- isolates the guard from the
        // nNodes==1 default, which otherwise falls through to the same
        // false via the unrelated final `return false;`.
        comm->nNodes = 8;
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_NonGfx950ReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_NonGfx950ReturnsFalse",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        // Same reasoning as the ParamDisabledReturnsFalse test above: nNodes=8
        // would make this call return true if the arch guard were deleted.
        comm->nNodes = 8;
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// ncclPxnDisable() had no controllable seam before (hardcoded 0), so this
// branch had literally never fired -- now a seam, closing a real,
// previously-structural gap.
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_PxnDisabledReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_PxnDisabledReturnsFalse",
      []() {
        ScopedHook pxnDisable(g_pxnDisable, [](struct ncclComm*) { return 1; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 8;
        size_t msgSize = 1024;
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_TwoNodesInRangeReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_TwoNodesInRangeReturnsTrue",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        size_t msgSize = 1048576; // within [128KiB, 2MiB]
        EXPECT_TRUE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// rawTaskAppend posts a useDirect ReduceScatter as a plain collective, so no per-peer transfer fills tempBuff.
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_EnqueueRearchEnabledReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_EnqueueRearchEnabledReturnsFalse",
      []() {
        g_loadParam = ForceParam("ENQUEUE_REARCH_ENABLE", int64_t(1));
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        size_t msgSize = 1048576; // the TwoNodesInRangeReturnsTrue case
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_TwoNodesAtUpperBoundReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_TwoNodesAtUpperBoundReturnsTrue",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        // Exactly at the 2MiB upper bound: the sibling test above (1MiB) is
        // comfortably inside the range and can't distinguish this guard's
        // <= from a plain <.
        size_t msgSize = 2097152;
        EXPECT_TRUE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_TwoNodesBelowRangeReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_TwoNodesBelowRangeReturnsFalse",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        size_t msgSize = 65536; // below the 128KiB floor
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// Complementary proof to TwoNodesAtUpperBoundReturnsTrue: msgSize is above
// the 2MiB tier ceiling but still under the 8MiB hard limit (so it reaches
// this guard at all, rather than returning false earlier at line 1349).
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_TwoNodesAboveUpperBoundReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_TwoNodesAboveUpperBoundReturnsFalse",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        size_t msgSize = 4194304; // > 2MiB tier ceiling, < 8MiB hard limit
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_FourNodesUpToLimitReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_FourNodesUpToLimitReturnsTrue",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 4;
        size_t msgSize = 4194304; // exactly at the 4-node 4MiB limit
        EXPECT_TRUE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_EightNodesUnconditionallyTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_EightNodesUnconditionallyTrue",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 8;
        size_t msgSize = 8388608; // at the 8MiB hard limit
        EXPECT_TRUE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_SixteenNodesWithinLimitReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_SixteenNodesWithinLimitReturnsTrue",
      []() {
        // The sibling test below only ever exceeds the 8MiB hard limit, which
        // returns false via the earlier `msgSize > threshold` guard (line
        // 1348) before the nNodes == 16 disjunct (line 1353) is ever reached.
        // This one stays within the limit, so the disjunct itself is what
        // has to fire to get true.
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 16;
        size_t msgSize = 8388608;
        EXPECT_TRUE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_SixteenNodesAboveHardLimitReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_SixteenNodesAboveHardLimitReturnsFalse",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 16;
        size_t msgSize = 8388608 + 1;
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// The final `return false` (rccl_wrap.cc:1357) had never executed at all --
// every prior test used a node count matching one of the four tiered
// checks (2/4/8/16). A node count outside all four (32) falls through every
// one of them and reaches this fallback directly.
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_UnsupportedNodeCountReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_UnsupportedNodeCountReturnsFalse",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 32; // not 2, 4, 8, or 16
        size_t msgSize = 1024; // comfortably within the 8MiB hard limit
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize));
        DeleteCommWithArch(comm);
      });
}

// RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD=100 must reject a 1024-byte message; the
// old `threshold > -1` guard ignored the override and always used 8 MiB.
//
// These two tests are the only coverage of the override path -- every other
// case in this section leaves the default in place, which is why that bug
// survived. Keep both: this one pins the override, the next pins the clamp.
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_ThresholdOverrideIsHonoured) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_ThresholdOverrideIsHonoured",
      []() {
        g_loadParam = ForceParam("RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD", int64_t(100));
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 8;
        size_t msgSize = 1024; // > the requested 100-byte override, < the 8MiB hard limit
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize))
            << "RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD=100 must exclude a 1024-byte message. "
               "Seeing true here means the threshold is being ignored and the hardcoded "
               "8MiB fallback is back -- see the sign-conversion note above.";
        DeleteCommWithArch(comm);
      });
}

// The 8MiB hard limit, which the std::min above applies. Before the
// sign-conversion fix that clamp was unreachable -- the guard was always false,
// so the else branch hardcoded 8MiB and std::min never ran. It executes for the
// first time now, and it is what keeps enabled message sizes inside the
// TEMP_BUFF_SIZE headroom noted at the clamp. 8 nodes accepts anything up to
// the threshold, so raising the override past 8MiB isolates the clamp: without
// it, threshold stays 16MiB and this message is accepted.
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_ThresholdAboveHardLimitIsClamped) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_ThresholdAboveHardLimitIsClamped",
      []() {
        g_loadParam = ForceParam("RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD", int64_t(16777216));
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 8;
        size_t msgSize = 8388609; // 8MiB + 1: under the 16MiB override, over the clamp
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize))
            << "A threshold above 8MiB must be clamped to 8388608. Seeing true here means "
               "the hard limit is gone and messages can exceed the TEMP_BUFF_SIZE headroom.";
        DeleteCommWithArch(comm);
      });
}

// A negative threshold gives the device a direct limit of 0, so host selection must reject Direct RS too.
TEST(WrapMicrotestIsolated, UseReduceScatterDirect_NegativeOneThresholdMatchesDeviceLimit) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_NegativeOneThresholdMatchesDeviceLimit",
      []() {
        g_loadParam = ForceParam("RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD", int64_t(-1));
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 8;
        size_t msgSize = 1048576;
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize))
            << "threshold -1: the device limit is 0, so Direct RS must not be selected";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseReduceScatterDirect_NegativeTwoThresholdMatchesDeviceLimit) {
  RUN_ISOLATED_TEST(
      "Wrap_UseReduceScatterDirect_NegativeTwoThresholdMatchesDeviceLimit",
      []() {
        g_loadParam = ForceParam("RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD", int64_t(-2));
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 8;
        size_t msgSize = 1048576;
        EXPECT_FALSE(rcclUseReduceScatterDirect(comm, msgSize))
            << "threshold -2: the device limit is 0, so Direct RS must not be selected";
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclUseHierarchicalReduceScatter -- rccl_wrap.cc:1361-1368. Unlike its
// AllGather sibling, rcclParamHierarchicalReduceScatter's real default is 0
// ("disabled"), so without the g_loadParam seam this function can only be
// proven to always return false -- the true-arm needs the seam.
// ===========================================================================

TEST(WrapMicrotest, UseHierarchicalReduceScatter_DefaultParamAlwaysFalse) {
  ncclComm* comm = MakeZeroedComm();
  comm->nNodes = 8;
  comm->hierarchicalCommsInitialized = true;
  EXPECT_FALSE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/1024)); // param defaults to 0, not 1
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotestIsolated, UseHierarchicalReduceScatter_EightNodesParamEnabledReturnsTrue) {
  // 8 nodes: distinguishes the real "< 8" gate from a mutated "< 16" -- RS's
  // own threshold is already nonzero (64MiB) at 8 nodes, so the real gate
  // lets this through while a widened one would reject it.
  RUN_ISOLATED_TEST(
      "Wrap_UseHierarchicalReduceScatter_EightNodesParamEnabledReturnsTrue",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 8;
        comm->hierarchicalCommsInitialized = true;
        EXPECT_TRUE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/1024));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseHierarchicalReduceScatter_ParamEnabledWithinThresholdReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseHierarchicalReduceScatter_ParamEnabledWithinThresholdReturnsTrue",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        // Eight nodes gives a 64MiB RS threshold; use 16 to exercise the larger
        // 128MiB tier shared with the above-threshold boundary test below.
        comm->nNodes = 16; // 128MiB threshold
        comm->hierarchicalCommsInitialized = true;
        EXPECT_TRUE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/1024));
        DeleteCommWithArch(comm);
      });
}

// The three tests above only ever return false via the param-default or
// node-count gates; `threshold > 0 && msgSize <= threshold`'s own false arm
// (msgSize too large) had zero coverage. 128MiB + 1 is one byte past the
// 16-node threshold computed above.
TEST(WrapMicrotestIsolated, UseHierarchicalReduceScatter_ParamEnabledMsgSizeAboveThresholdReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseHierarchicalReduceScatter_ParamEnabledMsgSizeAboveThresholdReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 16; // 128MiB threshold
        comm->hierarchicalCommsInitialized = true;
        EXPECT_FALSE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/128 * 1024 * 1024 + 1));
        DeleteCommWithArch(comm);
      });
}

// DefaultParamAlwaysFalse (above, earlier in this file) never sets
// hierarchicalCommsInitialized, so it can't distinguish "param disabled"
// from "not initialized" -- both are false simultaneously there. This
// isolates the third disjunct the same way the AllGather sibling's
// NotInitializedReturnsFalse does: node count and param both point toward
// "true", only hierarchicalCommsInitialized stays false.
TEST(WrapMicrotestIsolated, UseHierarchicalReduceScatter_NotInitializedReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseHierarchicalReduceScatter_NotInitializedReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 16;
        comm->hierarchicalCommsInitialized = false;
        EXPECT_FALSE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/1024));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseHierarchicalReduceScatter_MinBytesIsPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_UseHierarchicalReduceScatter_MinBytesIsPerRank",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 32;
        comm->nRanks = 256;
        comm->hierarchicalCommsInitialized = true;
        EXPECT_FALSE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/16 * 256 - 1));
        EXPECT_TRUE(rcclUseHierarchicalReduceScatter(comm, /*msgSize=*/16 * 256));
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclOptThreadBlockSize -- rccl_wrap.cc:1616-1644. Isolated: its own
// maxNthreads[] is a function-local static, same pattern as the already-
// covered rcclSetDefaultBuffSizes.
// ===========================================================================

TEST(WrapMicrotestIsolated, OptThreadBlockSize_UserOverrideUsedDirectlyWhenAligned) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_UserOverrideUsedDirectlyWhenAligned",
      []() {
        g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(192)); // 192 = 3*64, aligned
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->WarpSize = 64;
        ncclTaskColl info{};
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(192, nThreads);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_UserOverrideRoundedUpToWarpMultiple) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_UserOverrideRoundedUpToWarpMultiple",
      []() {
        g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(200)); // not a multiple of 64
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->WarpSize = 64;
        ncclTaskColl info{};
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(256, nThreads); // (200/64 + 1) * 64
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_UserOverrideBumpedUpToMinimum) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_UserOverrideBumpedUpToMinimum",
      []() {
        // The Aligned test above (192 = 3*64) already sits exactly at the
        // minimum, so its body never actually runs -- this uses a value
        // below it (and still a warp multiple, so the rounding-up branch
        // above it doesn't fire either) to reach the bump itself.
        g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(64));
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->WarpSize = 64;
        ncclTaskColl info{};
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(192, nThreads); // 3 * WarpSize(64)
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_UserOverrideClampedToMax) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_UserOverrideClampedToMax",
      []() {
        g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(1024));
        ncclComm* comm = MakeCommWithArch("gfx942"); // maxNthreads[SIMPLE] == RCCL_DEFAULT_MAX_NTHREADS (256)
        comm->WarpSize = 64;
        ncclTaskColl info{};
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_TreeAlgorithmUsesMaxThreads) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_TreeAlgorithmUsesMaxThreads",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2; // avoid the nNodes==1 arm so the algorithm arm is what sets nThreads
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_TREE;
        // info.protocol defaults to 0 (NCCL_PROTO_LL); left at that default,
        // the "else if (protocol == LL)" arm right below the Tree arm
        // silently overwrites nThreads with the *same* value (all of
        // RCCL_DEFAULT_MAX_NTHREADS/RCCL_LL_MAX_NTHREADS/
        // RCCL_GFX950_MAX_NTHREADS/RCCL_SINGLE_NODE_MAX_NTHREADS are 256 --
        // rccl_common.h:50-53), masking a deletion of the Tree arm entirely.
        // SIMPLE keeps that else-if from firing so only the Tree arm can set
        // nThreads.
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncAllReduce;
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_PatAlgorithmUsesMaxThreads) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_PatAlgorithmUsesMaxThreads",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_PAT;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncAllReduce;
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_MultiNodeLlProtocolUsesLlThreads) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_MultiNodeLlProtocolUsesLlThreads",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_LL;
        info.func = ncclFuncAllReduce;
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(RCCL_LL_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_SingleNodeUsesHalfThreads) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_SingleNodeUsesHalfThreads",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 1;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING; // not TREE/PAT, so nNodes==1 is what sets nThreads
        // Same reasoning as the Tree test above: left at the default LL,
        // mutating away the nNodes==1 condition would fall into the
        // protocol==LL else-if arm, which sets the identical 256 value --
        // SIMPLE closes that off too.
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncAllReduce;
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(RCCL_SINGLE_NODE_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

// gfx1250 DPX caps a 256-thread request at 192. Single-node would otherwise
// force RCCL_SINGLE_NODE_MAX_NTHREADS, and multi-node LL would force
// RCCL_LL_MAX_NTHREADS. nThreads is seeded with 256, the value the caller
// passes from maxThreads when NCCL_NTHREADS is unset.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_Gfx1250DpxDefaultIs192) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_Gfx1250DpxDefaultIs192",
      []() {
        static rcclArchThresholds spx{};
        static rcclArchThresholds dpx{};
        g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &spx;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->WarpSize = 32;
        comm->archThresholds = &dpx;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncBroadcast;
        int nThreads = 256;
        comm->nNodes = 1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1 << 20, nThreads);
        EXPECT_EQ(RCCL_GFX1250_DEFAULT_NTHREADS, nThreads);
        comm->nNodes = 2;
        info.protocol = NCCL_PROTO_LL;
        nThreads = 256;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
        EXPECT_EQ(RCCL_GFX1250_DEFAULT_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

// A lower NCCL_NTHREADS / NCCL_LL128_NTHREADS is already in nThreads. DPX must
// not raise it to 192.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_Gfx1250DpxKeepsLowerNthreads) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_Gfx1250DpxKeepsLowerNthreads",
      []() {
        static rcclArchThresholds dpx{};
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->WarpSize = 32;
        comm->nNodes = 2;
        comm->archThresholds = &dpx;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncBroadcast;
        int nThreads = 128;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1 << 20, nThreads);
        EXPECT_EQ(128, nThreads);
        DeleteCommWithArch(comm);
      });
}

// SPX is unmeasured, so gfx1250 SPX keeps the 256-thread single-node default.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_Gfx1250SpxStays256) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_Gfx1250SpxStays256",
      []() {
        static rcclArchThresholds spx{};
        static rcclArchThresholds dpx{};
        g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &spx;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->WarpSize = 32;
        comm->nNodes = 1;
        comm->archThresholds = &spx;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncBroadcast;
        int nThreads = 256;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1 << 20, nThreads);
        EXPECT_EQ(RCCL_SINGLE_NODE_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

// PAT's maxThreads slot is never filled on HIP, so the caller passes 0. The
// DPX cap must not turn that into a short block: the PAT compute thread is
// NCCL_MAX_NTHREADS-1. Multi-node so the single-node arm is not what sets it.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_Gfx1250DpxPatStaysFullBlock) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_Gfx1250DpxPatStaysFullBlock",
      []() {
        static rcclArchThresholds dpx{};
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->WarpSize = 32;
        comm->nNodes = 2;
        comm->archThresholds = &dpx;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_PAT;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncAllGather;
        int nThreads = 0;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1 << 20, nThreads);
        EXPECT_EQ(RCCL_DEFAULT_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

// gfx950 and gfx942 return the same arch table for DPX and SPX. The gfx1250
// arch check is what keeps that shared table from taking the 192 cap.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_Gfx950SharedTableStays256) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_Gfx950SharedTableStays256",
      []() {
        static rcclArchThresholds shared{};
        g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &shared;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &shared;
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->WarpSize = 64;
        comm->nNodes = 1;
        comm->archThresholds = &shared;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncAllReduce;
        int nThreads = 256;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1 << 20, nThreads);
        EXPECT_EQ(RCCL_SINGLE_NODE_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

// RCCL_THREADS_PER_BLOCK wins over the DPX 192 cap. The comm is DPX so this
// fails if the override is moved below that cap.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_Gfx1250UserOverrideKeeps256) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_Gfx1250UserOverrideKeeps256",
      []() {
        static rcclArchThresholds dpx{};
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(256));
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->WarpSize = 32;
        comm->nNodes = 1;
        comm->archThresholds = &dpx;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_SIMPLE;
        info.func = ncclFuncBroadcast;
        int nThreads = 192;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1 << 20, nThreads);
        EXPECT_EQ(256, nThreads);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, OptThreadBlockSize_ReduceScatterSmallCountUsesLLThreads) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_ReduceScatterSmallCountUsesLLThreads",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_SIMPLE;
        int nThreads = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024 /* divUp(1024,4)=256 <= 524288 */, nThreads);
        EXPECT_EQ(RCCL_LL_MAX_NTHREADS, nThreads);
        DeleteCommWithArch(comm);
      });
}

// The test above sits at divUp==256, three orders of magnitude under the
// cutoff, so it cannot tell `<= 524288` from `< 524288` -- a mutation sweep
// confirmed that mutant survives it. With RING/SIMPLE at nNodes>1 none of the
// earlier arms fire, so nThreads keeps the caller's sentinel unless THIS
// condition assigns it: -1 vs RCCL_LL_MAX_NTHREADS is the oracle.
TEST(WrapMicrotestIsolated, OptThreadBlockSize_ReduceScatterSmallCountCutoffBoundary) {
  RUN_ISOLATED_TEST(
      "Wrap_OptThreadBlockSize_ReduceScatterSmallCountCutoffBoundary",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 4;
        ncclTaskColl info{};
        info.algorithm = NCCL_ALGO_RING;
        info.func = ncclFuncReduceScatter;
        info.protocol = NCCL_PROTO_SIMPLE;

        // divUp(2097152, 4) == 524288 exactly -- still "small".
        int atCutoff = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/2097152, atCutoff);
        EXPECT_EQ(RCCL_LL_MAX_NTHREADS, atCutoff);

        // divUp(2097153, 4) == 524289 -- one past, so nThreads is left alone.
        int pastCutoff = -1;
        rcclOptThreadBlockSize(comm, &info, /*nBytes=*/2097153, pastCutoff);
        EXPECT_EQ(-1, pastCutoff) << "one byte past the cutoff must not take the LL-threads arm";
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// commSetUnrollFactor -- rccl_wrap.cc:1662-1711. No caching, no isolation
// needed. ncclDevFuncUnrollGenerated is an all-true const array in
// wrap_fakes.cc, so the "not built for this arch" fallback arms (both the
// user-override one and the default-selection one) are unreachable here.
// That is structural, not a gap someone forgot to close: device.h declares
// the table `extern bool const`, and that declaration is transitively
// visible in the fakes TU, so defining it non-const to make it settable is a
// hard compile error rather than a change anyone can just make. Documented
// rather than contrived around; these are the 22 uncovered lines the PR
// description accounts for.
// ===========================================================================

TEST(WrapMicrotest, SetUnrollFactor_ValidUserOverrideSucceeds) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_UNROLL_FACTOR", int64_t(NCCL_UNROLL_2)));
  ncclComm* comm = MakeCommWithArch("gfx942");
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_2, comm->unroll);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetUnrollFactor_OutOfRangeOverrideReturnsInvalidArgument) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_UNROLL_FACTOR", int64_t(99)));
  ncclComm* comm = MakeCommWithArch("gfx942");
  std::string log = RcclUnitTesting::CaptureLog([&]() { EXPECT_EQ(ncclInvalidArgument, commSetUnrollFactor(comm)); });
  EXPECT_NE(std::string::npos, log.find("Invalid RCCL_UNROLL_FACTOR"));
  DeleteCommWithArch(comm);
}

// The two tests above use NCCL_UNROLL_2 (comfortably valid) and 99 (wildly
// invalid), so neither sits on the `unroll >= NCCL_NUM_UNROLLS` edge -- a
// mutation sweep confirmed the `>=` -> `>` mutant survives both, because it
// only changes the verdict at exactly NCCL_NUM_UNROLLS. These two pin it:
// the last in-range index is accepted, the first out-of-range one is not.
TEST(WrapMicrotest, SetUnrollFactor_UpperBoundIsExclusive) {
  {
    ScopedHook loadParam(g_loadParam, ForceParam("RCCL_UNROLL_FACTOR", int64_t(NCCL_NUM_UNROLLS - 1)));
    ncclComm* comm = MakeCommWithArch("gfx942");
    EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm)) << "NCCL_NUM_UNROLLS-1 is the last valid index";
    EXPECT_EQ(NCCL_NUM_UNROLLS - 1, comm->unroll);
    DeleteCommWithArch(comm);
  }
  {
    ScopedHook loadParam(g_loadParam, ForceParam("RCCL_UNROLL_FACTOR", int64_t(NCCL_NUM_UNROLLS)));
    ncclComm* comm = MakeCommWithArch("gfx942");
    std::string log = RcclUnitTesting::CaptureLog([&]() { EXPECT_EQ(ncclInvalidArgument, commSetUnrollFactor(comm)); });
    EXPECT_NE(std::string::npos, log.find("Invalid RCCL_UNROLL_FACTOR"));
    DeleteCommWithArch(comm);
  }
}

TEST(WrapMicrotest, SetUnrollFactor_Gfx950SingleNodeDefaultsToUnroll1) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nNodes = 1;
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_1, comm->unroll);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetUnrollFactor_Gfx950MultiNodeDefaultsToUnroll2) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nNodes = 2;
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_2, comm->unroll);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetUnrollFactor_Gfx908DefaultsToUnroll2) {
  ncclComm* comm = MakeCommWithArch("gfx908");
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_2, comm->unroll);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetUnrollFactor_UnlistedArchDefaultsToUnroll4) {
  ncclComm* comm = MakeCommWithArch("gfx90a");
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_4, comm->unroll);
  DeleteCommWithArch(comm);
}

// Closes gap 1 of 2 flagged above: the production condition is
// `gfx908 || (gfx942 && cuCount > 80)` -- an OR whose second disjunct is a
// compound AND. The gfx908 test above only proves the FIRST disjunct; this
// proves the second disjunct independently, including that cuCount is
// actually read (a broken threshold or an `&&` turned `||` would go
// uncaught otherwise).
TEST(WrapMicrotest, SetUnrollFactor_Gfx942HighCuCountDefaultsToUnroll2) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->cuCount = 81; // > 80
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_2, comm->unroll);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, SetUnrollFactor_Gfx942AtOrBelowCuCountThresholdDefaultsToUnroll4) {
  // 80 itself: distinguishes the guard's > from a plain >=, and proves this
  // gfx942 comm falls through to the generic default rather than NCCL_UNROLL_2
  // when cuCount doesn't clear the threshold.
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->cuCount = 80;
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_4, comm->unroll);
  DeleteCommWithArch(comm);
}

// Closes gap 2 of 2 flagged above: gfx1250 had no test at all, a completely
// untested arch branch distinct from "unlisted defaults to 4".
TEST(WrapMicrotest, SetUnrollFactor_Gfx1250DefaultsToUnroll32) {
  ncclComm* comm = MakeCommWithArch("gfx1250");
  EXPECT_EQ(ncclSuccess, commSetUnrollFactor(comm));
  EXPECT_EQ(NCCL_UNROLL_32, comm->unroll);
  DeleteCommWithArch(comm);
}

// ncclDevFuncUnrollGenerated stays a hardcoded const all-true array (see
// wrap_fakes.cc's comment: confirmed NOT safely convertible to a test seam
// -- device.h's const extern declaration is transitively visible in that
// TU too, so dropping const is a hard compile error, not just a runtime
// risk). commSetUnrollFactor's two "wasn't built for this arch" fallback
// arms stay a documented, structural coverage gap.

// ===========================================================================
// rcclCommSetP2pShiftSize -- rccl_wrap.cc:1714-1725. No caching (the
// RCCL_PARAM redirector doesn't cache), no isolation needed.
// ===========================================================================

TEST(WrapMicrotest, CommSetP2pShiftSize_AtOrAboveLog2UsesBitReversal) {
  // Exactly at nChannelsLog2: distinguishes the guard's >= from a plain >.
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_P2P_SHIFT_SIZE", int64_t(2)));
  ncclComm* comm = MakeZeroedComm();
  comm->p2pnChannels = 4; // countOneBits(4-1) == countOneBits(0b11) == 2; shiftSize(2) >= 2
  EXPECT_EQ(ncclSuccess, rcclCommSetP2pShiftSize(comm));
  EXPECT_EQ(-1, comm->p2pChannelShiftSize);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CommSetP2pShiftSize_BelowLog2UsesExactValue) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_P2P_SHIFT_SIZE", int64_t(1)));
  ncclComm* comm = MakeZeroedComm();
  comm->p2pnChannels = 4; // countOneBits(3) == 2; shiftSize(1) < 2
  EXPECT_EQ(ncclSuccess, rcclCommSetP2pShiftSize(comm));
  EXPECT_EQ(1, comm->p2pChannelShiftSize);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CommSetP2pShiftSize_NegativeNonDefaultUsesBitReversal) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_P2P_SHIFT_SIZE", int64_t(-2)));
  ncclComm* comm = MakeZeroedComm();
  comm->p2pnChannels = 8;
  comm->p2pnChannelsPerPeer = 4;
  comm->nNodes = 3;
  EXPECT_EQ(ncclSuccess, rcclCommSetP2pShiftSize(comm));
  EXPECT_EQ(-1, comm->p2pChannelShiftSize);
  DeleteCommWithArch(comm);
}

// Counts the distinct channels a peer's parts map to from base; each part needs its own.
static size_t DistinctP2pChannels(const ncclComm* comm, int base) {
  std::set<int> channels;
  for (int part = 0; part < comm->p2pnChannelsPerPeer; part++) {
    channels.insert(ncclP2pChannelForPart(comm->p2pnChannels, base, part, comm->p2pnChannelsPerPeer,
                                          comm->nNodes, comm->p2pChannelShiftSize));
  }
  return channels.size();
}

TEST(WrapMicrotest, CommSetP2pShiftSize_TooFewChannelsPerShiftGivesEveryPartItsOwnChannel) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_P2P_SHIFT_SIZE", int64_t(2)));
  ncclComm* comm = MakeZeroedComm();
  comm->p2pnChannels = 8;         // 8 >> 2 == 2 distinct channels per base...
  comm->p2pnChannelsPerPeer = 4;  // ...for 4 parts
  comm->nNodes = 3;               // the shift map is only used for nNodes > 2
  RcclUnitTesting::ScopedDebugLogging logging(NCCL_LOG_INFO, NCCL_INIT);
  const std::string log = RcclUnitTesting::CaptureLog(
      [&]() { EXPECT_EQ(ncclSuccess, rcclCommSetP2pShiftSize(comm)); });
  EXPECT_EQ(-1, comm->p2pChannelShiftSize);
  EXPECT_NE(std::string::npos, log.find("leaves 2 channels for 4 parts per peer; using bit reversal"));
  for (int base = 0; base < comm->p2pnChannels; base++) {
    EXPECT_EQ(4u, DistinctP2pChannels(comm, base)) << "base " << base << " shift " << comm->p2pChannelShiftSize;
  }
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CommSetP2pShiftSize_TooFewChannelsOnTwoNodesFallsBackSilently) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_P2P_SHIFT_SIZE", int64_t(2)));
  ncclComm* comm = MakeZeroedComm();
  comm->p2pnChannels = 8;
  comm->p2pnChannelsPerPeer = 4;
  comm->nNodes = 2;
  RcclUnitTesting::ScopedDebugLogging logging(NCCL_LOG_INFO, NCCL_INIT);
  const std::string log = RcclUnitTesting::CaptureLog(
      [&]() { EXPECT_EQ(ncclSuccess, rcclCommSetP2pShiftSize(comm)); });
  EXPECT_EQ(-1, comm->p2pChannelShiftSize);
  EXPECT_EQ(std::string::npos, log.find("using bit reversal"));
  for (int base = 0; base < comm->p2pnChannels; base++) {
    EXPECT_EQ(4u, DistinctP2pChannels(comm, base)) << "base " << base;
  }
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, CommSetP2pShiftSize_EnoughChannelsPerShiftKeepsExactValue) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_P2P_SHIFT_SIZE", int64_t(1)));
  ncclComm* comm = MakeZeroedComm();
  comm->p2pnChannels = 8;         // 8 >> 1 == 4 distinct channels per base, one per part
  comm->p2pnChannelsPerPeer = 4;
  comm->nNodes = 3;
  EXPECT_EQ(ncclSuccess, rcclCommSetP2pShiftSize(comm));
  EXPECT_EQ(1, comm->p2pChannelShiftSize);
  for (int base = 0; base < comm->p2pnChannels; base++) {
    EXPECT_EQ(4u, DistinctP2pChannels(comm, base)) << "base " << base;
  }
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclOverrideChannels -- rccl_wrap.cc:214-276. rcclParamChannelTuningEnable's
// real default is 1 ("enabled"), so the loop body is reachable without the
// g_loadParam seam; the seam is only needed to reach the disabled arm.
// ncclParamMinNchannels/MaxNchannels are hardcoded scalar fakes (not
// RCCL_PARAM-generated inside this file), always -2/-2.
// ===========================================================================

TEST(WrapMicrotest, OverrideChannels_FewerThan2NodesLeavesNcUntouched) {
  // The production guard now checks the architecture before nNodes, so this
  // fixture needs the same minimal topology as every other arch-aware case.
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 1;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_SingleNodeNaviAppliesTuning) {
  for (const char* arch : {"gfx1100", "gfx1201"}) {
    ncclComm* comm = MakeCommWithArch(arch);
    comm->nNodes = 1;
    comm->nRanks = 8;
    comm->nChannels = 32;
    comm->config.minCTAs = 1;
    comm->config.maxCTAs = 64;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
    int nc = -100;
    EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
    EXPECT_EQ(8, nc) << arch;
    DeleteCommWithArch(comm);
  }
}

TEST(WrapMicrotest, OverrideChannels_NonzeroRankSuppressesVerboseTuningLogs) {
  RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_INFO, NCCL_ALL);
  ncclComm* comm = MakeCommWithArch("gfx1100");
  comm->rank = 1;
  comm->nNodes = 1;
  comm->nRanks = 8;
  comm->nChannels = 32;
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  const std::string log = RcclUnitTesting::CaptureLog(
    [&]() { EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc)); });
  EXPECT_EQ(8, nc);
  EXPECT_EQ(std::string::npos, log.find("nBytes:"));
  EXPECT_EQ(std::string::npos, log.find("RCCL tuning model overrides nchannels"));
  DeleteCommWithArch(comm);
}

// nNodes == 2 is the first value the `nNodes < 2` guard must let THROUGH.
// The test above uses 1 and the tuning tests below use 4, so neither can tell
// `< 2` from `<= 2` -- a mutation sweep confirmed that mutant survives them.
// This pins the boundary: at exactly 2 nodes the guard must not fire, so the
// function proceeds far enough to overwrite nc.
TEST(WrapMicrotest, OverrideChannels_ExactlyTwoNodesIsNotSkipped) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 2;
  comm->nRanks = 4;
  comm->nChannels = 32;
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/4096, nc));
  EXPECT_NE(-100, nc) << "nNodes==2 must pass the `nNodes < 2` guard, not be skipped by it";
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_SingleGpuPerNodeLeavesNcUntouched) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 4; // one GPU per node, not gfx1151
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotestIsolated, OverrideChannels_DisabledByParamLeavesNcUntouched) {
  RUN_ISOLATED_TEST(
      "Wrap_OverrideChannels_DisabledByParamLeavesNcUntouched",
      []() {
        g_loadParam = ForceParam("RCCL_CHANNEL_TUNING_ENABLE", int64_t(0));
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 4;
        comm->nRanks = 8;
        int nc = -100;
        EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc));
        EXPECT_EQ(-100, nc);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotest, OverrideChannels_MatchedThresholdWithinBoundsOverridesNc) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32; // maxNChannels = max(nChannels/scalingFactor, ncclParamMaxNchannels()=-2)
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  // bytesPerRank = divUp(nBytes, nRanks) = divUp(16384, 8) = 2048, exactly at
  // maxByteThreshold -- distinguishes the range check's <= from a plain <.
  // minByteThreshold (nonzero: 0 collides with CHAN_THRESHOLDS_UNDEFINED)
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048; // maxByteThreshold
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;    // channelCount
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/16384, nc));
  EXPECT_EQ(8, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_MatchedThresholdOutsideCtaBoundsLeavesNcUntouched) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32; // maxNChannels well above channelCount -- isolates the CTA-bounds check being tested
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 4; // channelCount(8) below is above maxCTAs
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1; // nonzero: 0 collides with CHAN_THRESHOLDS_UNDEFINED
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(-100, nc); // conflicting bounds -- not overridden
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_ChannelCountBelowMinCtasLeavesNcUntouched) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32;
  comm->config.minCTAs = 9;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_BytesExactlyAtMinimumLeavesNcUntouched) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32;
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1024;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(-100, nc) << "bytesPerRank == minByteThreshold must not match the strict lower bound";
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_ChannelCountBelowMinNchannelsLeavesNcUntouched) {
  const int64_t savedMin = g_paramMinNchannels;
  g_paramMinNchannels = 9;
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32;
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
  g_paramMinNchannels = savedMin;
}

TEST(WrapMicrotest, OverrideChannels_ChannelCountAboveMaxNchannelsLeavesNcUntouched) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 4; // maxNChannels=4, below channelCount=8
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

// gfx1151 and gfx117x are the archs where the "single GPU per node" skip is
// deliberately NOT applied (the `!rcclIsGfx1151Gfx117x(...)` conjunct);
// every prior single-GPU-per-node test used gfx942, so this conjunct's own
// false side (gfx1151 present) had never fired. Same threshold setup as
// MatchedThresholdWithinBoundsOverridesNc above, just with nRanks==nNodes
// and the gfx1151 family -- proving the guard doesn't early-return here.
TEST(WrapMicrotest, OverrideChannels_Gfx1151SingleGpuPerNodeStillAppliesTuning) {
  for (const char* arch : {"gfx1151", "gfx1170", "gfx1171"}) {
    ncclComm* comm = MakeCommWithArch(arch);
    comm->nNodes = 8;
    comm->nRanks = 8; // one GPU per node -- would skip on any other arch
    comm->nChannels = 32;
    comm->config.minCTAs = 1;
    comm->config.maxCTAs = 64;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
    int nc = -100;
    EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/16384, nc)) << arch;
    EXPECT_EQ(8, nc) << arch; // tuning applied -- proves the single-GPU-per-node skip didn't fire
    DeleteCommWithArch(comm);
  }
}

// The undefined-threshold `||` has two disjuncts; every prior test only
// ever triggered it via minByteThreshold (the first, short-circuiting the
// second). This proves maxByteThreshold's own check independently:
// minByteThreshold is defined (nonzero) but maxByteThreshold is left at its
// zero-init default.
TEST(WrapMicrotest, OverrideChannels_UndefinedMaxThresholdBreaksLoop) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1; // defined
  // [0][1] (maxByteThreshold) left at its zero-init default (undefined).
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_LaterBucketCanApply) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32;
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 100; // defined, but does not match 1024 bytes/rank
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][1][0] = 100;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][1][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][1][2] = 7;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(7, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_UndefinedFirstBucketStopsBeforeLaterMatch) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  comm->nChannels = 32;
  comm->config.minCTAs = 1;
  comm->config.maxCTAs = 64;
  // Bucket zero remains CHAN_THRESHOLDS_UNDEFINED, so the scan must stop.
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][1][0] = 100;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][1][1] = 2048;
  comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][1][2] = 7;
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclUseCeAr2Shot -- rccl_wrap.cc:766-831. Caches rcclParamCeAllReduce
// ("enabled") and rcclParamForceCeAllReduce ("force") in function-local
// statics -- rcclParamCeAllReduce's real default (0) fully blocked this
// function before the g_loadParam seam existed. Isolated per case.
// ===========================================================================

TEST(WrapMicrotestIsolated, UseCeAllReduce_DisabledByDefaultWarnsOnce) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_DisabledByDefaultWarnsOnce",
      []() {
        // "CE AllReduce not enabled" is an INFO log, gated on ncclDebugLevelMask
        // (defaults to suppressed) unlike this file's WARN-based messages.
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_INFO, NCCL_ALL);
        ncclComm* comm = MakeZeroedComm();
        std::string log1 = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_NE(std::string::npos, log1.find("CE AllReduce not enabled"));
        std::string log2 = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_EQ(std::string::npos, log2.find("CE AllReduce not enabled")); // warn-once latch
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_BiasBufferPresentReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_BiasBufferPresentReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        int bias = 0;
        EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, &bias));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_NoSymmetricSupportReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_NoSymmetricSupportReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 0;
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_NE(std::string::npos, log.find("symmetric support is not enabled"));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_MultiNodeReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_MultiNodeReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 2;
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_NE(std::string::npos, log.find("nNodes is not 1"));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_CountNotDivisibleByNRanksReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_CountNotDivisibleByNRanksReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 4;
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, /*count=*/5, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_NE(std::string::npos, log.find("is not divisible by nRanks"));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_NonZeroCtaPolicyWithoutForceReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_NonZeroCtaPolicyWithoutForceReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        std::string log = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_NE(std::string::npos, log.find("CTA policy is not ZERO"));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_UnsupportedOpReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_UnsupportedOpReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclAvg, nullptr));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_Float8DatatypeReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_Float8DatatypeReturnsFalse",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat8e4m3, ncclSum, nullptr));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UseCeAllReduce_ForceBypassesCtaPolicyAndAllValidReturnsTrue) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_ForceBypassesCtaPolicyAndAllValidReturnsTrue",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = true;
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT; // not ZERO -- force must bypass this
        EXPECT_TRUE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr));
        DeleteCommWithArch(comm);
      });
}

// Every other guard passes; only the CE driver gate says no.
TEST(WrapMicrotestIsolated, UseCeAllReduce_CeNotImplementedReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_CeNotImplementedReturnsFalse",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = false;
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 1;
        EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr));
        DeleteCommWithArch(comm);
      });
}

// One node, LSA team of 2 in a comm of 4: staged CE is not usable; with a
// spanning team it is.
TEST(WrapMicrotestIsolated, UseCeAllReduce_SplitLsaTeamReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_SplitLsaTeamReturnsFalse",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = true;
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 1;
        comm->nRanks = 4;
        comm->devrState.bigSize = 1; // take computeLsaTeamSize's cached path
        comm->devrState.lsaTeamSize = 2;
        EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr));
        comm->devrState.lsaTeamSize = 4;
        EXPECT_TRUE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr));
        DeleteCommWithArch(comm);
      });
}

// Runs from ncclPrepareTasks for every comm, so cross-clique comms that skip
// ncclMakeSymmetricTaskList still get the bit.
TEST(WrapMicrotest, SetCeAllReduceFastPath_RangeInSymmetricWindowSetsBit) {
  ncclComm* comm = MakeZeroedComm();
  alignas(16) uint8_t storage[128];
  ncclDevrWindow recvWin{};
  recvWin.userPtr = storage;
  recvWin.size = sizeof(storage);
  recvWin.winFlags = NCCL_WIN_COLL_SYMMETRIC;
  ncclTaskColl a{}, b{};
  for (ncclTaskColl* t : {&a, &b}) {
    t->func = ncclFuncAllReduce;
    t->datatype = ncclInt8;
    t->recvWin = &recvWin;
    ncclIntruQueueEnqueue(&comm->planner.collCeTaskQueue, t);
  }
  a.count = 16;
  a.recvbuff = storage + 32;
  b.count = sizeof(storage);  // exactly the whole window
  b.recvbuff = storage;
  comm->p2pCrossClique = true;

  rcclSetCeAllReduceFastPath(comm);
  EXPECT_TRUE(a.ceAllReduceFastPath);
  EXPECT_TRUE(b.ceAllReduceFastPath);
  delete comm;
}

TEST(WrapMicrotest, SetCeAllReduceFastPath_IneligibleTasksClearBit) {
  ncclComm* comm = MakeZeroedComm();
  alignas(16) uint8_t storage[128];
  ncclDevrWindow symWin{};
  symWin.userPtr = storage;
  symWin.size = sizeof(storage);
  symWin.winFlags = NCCL_WIN_COLL_SYMMETRIC;
  ncclDevrWindow plainWin = symWin;
  plainWin.winFlags = 0;

  ncclTaskColl pastEnd{}, notSym{}, noWin{}, notAr{};
  for (ncclTaskColl* t : {&pastEnd, &notSym, &noWin, &notAr}) {
    t->func = ncclFuncAllReduce;
    t->datatype = ncclInt8;
    t->count = 16;
    t->recvbuff = storage;
    t->recvWin = &symWin;
    t->ceAllReduceFastPath = true;  // stale value from an earlier launch
    ncclIntruQueueEnqueue(&comm->planner.collCeTaskQueue, t);
  }
  pastEnd.count = 64;
  pastEnd.recvbuff = storage + 96;
  notSym.recvWin = &plainWin;
  noWin.recvWin = nullptr;
  notAr.func = ncclFuncAllGather;

  rcclSetCeAllReduceFastPath(comm);
  EXPECT_FALSE(pastEnd.ceAllReduceFastPath);
  EXPECT_FALSE(notSym.ceAllReduceFastPath);
  EXPECT_FALSE(noWin.ceAllReduceFastPath);
  EXPECT_FALSE(notAr.ceAllReduceFastPath);
  delete comm;
}

// Documents/pins a real production gap (does not change production code):
// of this function's twelve early-return guards, seven emit a WARN with NO
// log-once protection. The disabled-by-default guard latches behind
// `static bool warnedDisabled`, the `acc` and zero 2-shot cap guards are
// silent, and the CE-driver and LSA-span guards log at INFO.
// Every other test in this
// section is single-call-per-process (RUN_ISOLATED_TEST), so none of them
// can reveal this -- this test deliberately calls the SAME non-qualifying
// case (nNodes != 1) twice in one process and shows the WARN fires both
// times, proving the spam-risk is real: any workload that repeatedly calls
// this with the same non-qualifying inputs re-triggers a WARN on every
// single call.
TEST(WrapMicrotestIsolated, UseCeAllReduce_NonLogOnceGuardWarnsOnEveryCall) {
  RUN_ISOLATED_TEST(
      "Wrap_UseCeAllReduce_NonLogOnceGuardWarnsOnEveryCall",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nNodes = 2; // fails the "nNodes is not 1" guard, which has no log-once protection
        std::string log1 = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        std::string log2 = RcclUnitTesting::CaptureLog(
            [&]() { EXPECT_FALSE(rcclUseCeAr2Shot(comm, 8, ncclFloat32, ncclSum, nullptr)); });
        EXPECT_NE(std::string::npos, log1.find("nNodes is not 1"));
        EXPECT_NE(std::string::npos, log2.find("nNodes is not 1"))
            << "if this now finds nothing, the production WARN gained log-once protection -- "
               "update this test's expectation to match.";
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclDdaEnabled -- rcclParamDdaEnable's real default (1) and
// ncclGroupDepth's real default (0) both favor the "enabled" path,
// so most branches are reachable without the seam; not cached, no isolation
// needed. Threshold is passed explicitly by the caller (from the arch table).
// ===========================================================================

TEST(WrapMicrotest, DdaEnabled_DisabledByParamReturnsFalse) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_DDA_ENABLE", int64_t(0)));
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

// Implicit launch order leaves DDA eligible: rcclAddonLaunch joins the per-device
// launch order (see the AddonLaunch_ImplicitOrder_* cases in enqueue-test.cc).
// Everything else here (arch/rank/size) matches a case that returns true.
TEST(WrapMicrotest, DdaEnabled_ImplicitLaunchOrderDoesNotDisable) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  comm->config.launchOrderImplicit = 1;
  EXPECT_TRUE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

// Proves the second disjunct of the disable guard, ncclGroupDepth != 0,
// independently. ncclGroupDepth is a plain thread_local global
// (fakes/dev_runtime_micro_fakes.cc) -- no seam needed, just set and
// restore it directly around the call.
TEST(WrapMicrotest, DdaEnabled_InsideGroupReturnsFalse) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  ncclGroupDepth = 1;
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  ncclGroupDepth = 0; // restore: other tests in this binary assume the default
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_Gfx942BelowRankThresholdReturnsFalse) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 7; // below the 8-rank floor
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_Gfx942WithinThresholdReturnsTrue) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  EXPECT_TRUE(rcclDdaEnabled(comm, /*totalBytes=*/2048, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_Gfx942AboveThresholdReturnsFalse) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/2049, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_UnsupportedArchReturnsFalse) {
  ncclComm* comm = MakeCommWithArch("gfx90a");
  comm->nRanks = 8;
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_UnsetLaunchOrderDoesNotDisable) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  // Init leaves launchOrderImplicit at NCCL_CONFIG_UNDEF_INT unless the env or comm config sets it.
  comm->config.launchOrderImplicit = NCCL_CONFIG_UNDEF_INT;
  EXPECT_TRUE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_Gfx950AtRankFloorReturnsTrue) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 8;
  EXPECT_TRUE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_Gfx950BelowRankFloorReturnsFalse) {
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 7;
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_Gfx1250HasNoRankFloor) {
  ncclComm* comm = MakeCommWithArch("gfx1250");
  comm->nRanks = 2;
  EXPECT_TRUE(rcclDdaEnabled(comm, /*totalBytes=*/1024, /*threshold=*/2048));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, DdaEnabled_ZeroThresholdReturnsFalseEvenForZeroBytes) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nRanks = 8;
  EXPECT_FALSE(rcclDdaEnabled(comm, /*totalBytes=*/0, /*threshold=*/0));
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclSymkQuery -- rccl_wrap.cc:547-568 (static). Only the four early-return
// guards, reachable through plain comm/arg setup: everything past
// ncclSymkInitOnce() is an abort-floor stub (ncclSymkInitOnce/Available/
// TuningCompute) in the default fake configuration; the deep path past these
// guards is covered further down, once those stubs are driven as hooks.
// rcclSymKGetInfo -- rccl_wrap.cc:571-583. This section covers its
// null-arg-check arm only; its success path (via rcclSymkQuery) and its
// fall-through path (via rcclGetCollImplInfo) are both exercised further
// down, once those callees' seams are driven.
// ===========================================================================

// Isolated (not just plain TEST()): every guard here is one mutation away
// from falling through into the ncclSymkInitOnce()/etc. abort floor, which
// would crash the whole binary in an in-process test instead of just
// failing one case.
// EXPECT_FALSE alone is a weak oracle here: almost every guard in this
// function returns false, so "returned false" does not prove the NULL check
// is what did it. A sweep confirmed that -- turning the `||` into `&&` still
// passes, because the function then falls through to ncclSymkInitOnce, whose
// fake also yields false. (The mutant makes the second operand dereference a
// null comm, which is undefined behaviour the compiler is free to fold away,
// so it does not even crash.) The seam below is a tripwire: reaching it at all
// means the guard did not return early.
TEST(WrapMicrotestIsolated, SymkQuery_NullCommReturnsBeforeTouchingSymk) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_NullCommReturnsBeforeTouchingSymk",
      []() {
        static bool symkReached = false;
        symkReached = false;
        ScopedHook initOnce(g_symkInitOnce, [](struct ncclComm*) {
          symkReached = true;
          return ncclSuccess;
        });
        int algo, protocol, maxChannels;
        EXPECT_FALSE(rcclSymkQuery(nullptr, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol,
                                    &maxChannels));
        EXPECT_FALSE(symkReached) << "a null comm must return at the first guard, not fall through to symk init";
      });
}

TEST(WrapMicrotestIsolated, SymkQuery_NoSymmetricSupportReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_NoSymmetricSupportReturnsFalse",
      []() {
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 0;
        int algo, protocol, maxChannels;
        EXPECT_FALSE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SymkQuery_UnsupportedCollectiveReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_UnsupportedCollectiveReturnsFalse",
      []() {
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_FALSE(
            rcclSymkQuery(comm, ncclFuncBroadcast, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SymkQuery_UnmappedRedOpReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_UnmappedRedOpReturnsFalse",
      []() {
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        // ncclFuncAllReduce routes op through symkHostRedOpToDev; an op it maps to
        // -1 short-circuits before any abort-floor symk function is reached.
        EXPECT_FALSE(rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, (ncclRedOp_t)9999, &algo, &protocol,
                                    &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// Mutation-testing note: removing any single arm of this null check (e.g.
// dropping the algo==nullptr check) is an equivalent mutant --
// rcclGetCollImplInfo (rccl_wrap.cc:484, what this function falls through
// to whenever rcclSymkQuery returns false) performs the exact same
// algo/protocol/maxChannels null check redundantly, so no input can
// observe the difference. Confirmed by re-applying the mutation directly
// against this build and observing the test still pass, then reverting.
TEST(WrapMicrotestIsolated, SymKGetInfo_NullOutParamReturnsInvalidArgument) {
  RUN_ISOLATED_TEST(
      "Wrap_SymKGetInfo_NullOutParamReturnsInvalidArgument",
      []() {
        ncclComm* comm = MakeZeroedComm();
        int protocol, maxChannels;
        EXPECT_EQ(ncclInvalidArgument,
                  rcclSymKGetInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, /*algo=*/nullptr, &protocol,
                                  &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// getFirmwareVersion -- rccl_wrap.cc:1728-1735. amd_smi_getFirmwareVersion
// upgraded to a settable hook (fakes/wrap_fakes.h).
// ===========================================================================

TEST(WrapMicrotest, GetFirmwareVersion_SuccessReturnsReportedVersion) {
  ScopedHook fwVersion(g_amdSmiGetFirmwareVersion, [](uint32_t, uint64_t* fw) {
    *fw = 42;
    return ncclSuccess;
  });
  EXPECT_EQ(42, getFirmwareVersion());
}

TEST(WrapMicrotest, GetFirmwareVersion_FailureReturnsNegativeOne) {
  ScopedHook fwVersion(g_amdSmiGetFirmwareVersion, [](uint32_t, uint64_t*) { return ncclInternalError; });
  EXPECT_EQ(-1, getFirmwareVersion());
}

// ===========================================================================
// rcclSelectAllReduce -- rccl_wrap.cc:864-1026. The master AllReduce decision
// function: symmetric -> CE 2-shot -> DDA (fabric LL/LL128/VMM + IPC) -> CE
// registered -> symmetric (reported) -> plain kernel, in that priority
// order. Every test is isolated: rcclUseCeAr2Shot (called internally to
// compute ceAllReduceAllowed) caches its enabled/force flags in
// function-local statics, so any test touching RCCL_CE_ALLREDUCE/
// RCCL_FORCE_CE_ALLREDUCE needs a fresh process, and for consistency every
// test here uses RUN_ISOLATED_TEST regardless of whether that specific case
// happens to touch it.
// ===========================================================================

namespace {
// Minimal comm good enough for rcclSelectAllReduce's non-CE/non-DDA-specific
// fields; individual tests override nRanks/etc. as needed. Must have a real
// archName (not a zeroed comm): rcclSelectAllReduce's DDA step unconditionally
// computes IsArchMatch(comm->archName, "gfx1250") once execution reaches it
// (step 4, right after the CE-2-shot early return) regardless of which branch
// is ultimately taken, and IsArchMatch does not null-check its input -- a
// zeroed comm crashes (confirmed via a real test run) the moment any test
// setup doesn't return before that line. gfx90a is neither DDA- nor
// CE-force-eligible, so it doesn't perturb tests that don't care about arch.
ncclComm* MakeSelectComm() {
  ncclComm* comm = MakeCommWithArch("gfx90a");
  comm->nRanks = 1;
  comm->nNodes = 1;
  return comm;
}
}  // namespace

// Proves the `op == ncclSum` guard on symEligible is real, not just
// isSymmetricKernelRequested's own answer: the seam unconditionally says
// "requested", but op is ncclProd -- if the guard were deleted, symEligible
// would wrongly become true and SYMMETRIC would be chosen instead of the
// plain-kernel fallback.
TEST(WrapMicrotestIsolated, SelectAllReduce_SymmetricGatedOnSumOpOnly) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_SymmetricGatedOnSumOpOnly",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclProd,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// A symmetric-requested sum-op AllReduce lands on SYMMETRIC. The symk query is
// scripted with a sentinel channel count so the reporting fields are pinned;
// CE-registered stays false because g_ceAvailable defaults false.
TEST(WrapMicrotestIsolated, SelectAllReduce_SymmetricEligibleChoosesSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_SymmetricEligibleChoosesSymmetric",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                                  /*maxChannels=*/6));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(6, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// A Tensor Data Mover pick is reported as SymTDM in query mode, while the live
// decision stays RCCL_SYMMETRIC: enqueue's symkExtract gate and the dispatch
// switches compare against that value.
TEST(WrapMicrotestIsolated, SelectAllReduce_TdmKernelReportsSymmetricTdmOnlyInQuery) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_TdmKernelReportsSymmetricTdmOnlyInQuery",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST,
                                                  /*maxChannels=*/64));
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(64, decision.nMaxChannels);

        rcclCollDecision live{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/false,
                                                    /*graphCapturingHint=*/false, &live));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, live.algo);
        DeleteCommWithArch(comm);
      });
}

namespace {
struct HostHierCalls {
  int eligible = 0;
  int ensure = 0;
};

// Selects a sum AllReduce of 1024 floats with host-hierarchical eligibility and
// the child-comm build scripted. Ring is the fallback for MakeSelectComm.
int SelectHostHier(HostHierCalls* calls, bool query, ncclResult_t ensureResult = ncclSuccess,
                   bool graphCapturingHint = false, ncclComm* comm = nullptr, const void* sendbuff = nullptr,
                   void* recvbuff = nullptr, bool expectRegistered = false) {
  ScopedHook eligible(g_hostHierAllReduceEligible, [calls, expectRegistered](ncclComm*, size_t count,
                                                                             ncclDataType_t type, ncclRedOp_t op,
                                                                             bool registeredBuffers) {
    calls->eligible++;
    EXPECT_EQ(1024u, count);
    EXPECT_EQ(ncclFloat32, type);
    EXPECT_EQ(ncclSum, op);
    EXPECT_EQ(expectRegistered, registeredBuffers);
    return true;
  });
  ScopedHook ensure(g_hostHierEnsure, [calls, ensureResult](ncclComm*) {
    calls->ensure++;
    return ensureResult;
  });
  const bool ownComm = comm == nullptr;
  if (ownComm) comm = MakeSelectComm();
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, sendbuff, recvbuff, /*count=*/1024, ncclFloat32, ncclSum,
                                              /*stream=*/nullptr, query, graphCapturingHint, &decision));
  if (ownComm) DeleteCommWithArch(comm);
  return decision.algo;
}
}  // namespace

// Buffers inside registered windows reach the eligibility check as registered, which auto
// mode leaves to the symmetric and CE paths.
TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierSeesRegisteredWindows) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierSeesRegisteredWindows", []() {
    HostHierCalls calls;
    ncclComm* comm = MakeSelectComm();
    alignas(16) static char sendbuf[4096];
    alignas(16) static char recvbuf[4096];
    SymmetricTestWindows windows(comm, sendbuf, sizeof(sendbuf), recvbuf, sizeof(recvbuf));
    SelectHostHier(&calls, /*query=*/true, ncclSuccess, /*graphCapturingHint=*/false, comm, sendbuf, recvbuf,
                   /*expectRegistered=*/true);
    EXPECT_EQ(1, calls.eligible);
    DeleteCommWithArch(comm);
  });
}

// A query reports the host-hierarchical path without building the child comms,
// which is collective and must only happen inside a real AllReduce.
TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierQueryDoesNotSplit) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierQueryDoesNotSplit", []() {
    HostHierCalls calls;
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HOST_HIER_ALLREDUCE, SelectHostHier(&calls, /*query=*/true));
    EXPECT_EQ(1, calls.eligible);
    EXPECT_EQ(0, calls.ensure);
  });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierLiveBuildsChildCommsFirst) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierLiveBuildsChildCommsFirst", []() {
    HostHierCalls calls;
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HOST_HIER_ALLREDUCE, SelectHostHier(&calls, /*query=*/false));
    EXPECT_EQ(1, calls.ensure);
  });
}

// A failed split leaves the call on the default path instead of failing it.
TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierFailedSplitFallsBack) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierFailedSplitFallsBack", []() {
    HostHierCalls calls;
    EXPECT_EQ(NCCL_ALGO_RING, SelectHostHier(&calls, /*query=*/false, ncclSystemError));
    EXPECT_EQ(1, calls.ensure);
  });
}

// The split cannot run inside a group, so eligibility is never consulted there.
TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierSkippedInsideGroup) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierSkippedInsideGroup", []() {
    HostHierCalls calls;
    ncclGroupDepth = 1;
    EXPECT_EQ(NCCL_ALGO_RING, SelectHostHier(&calls, /*query=*/false));
    ncclGroupDepth = 0;
    EXPECT_EQ(0, calls.eligible);
    EXPECT_EQ(0, calls.ensure);
  });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierSkippedUnderCapture) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierSkippedUnderCapture", []() {
    HostHierCalls calls;
    EXPECT_EQ(NCCL_ALGO_RING,
              SelectHostHier(&calls, /*query=*/true, ncclSuccess, /*graphCapturingHint=*/true));
    EXPECT_EQ(0, calls.eligible);
  });
}

// Check mode, a suspended comm and a revoked comm all divert to enqueue, which
// the host-hierarchical launch would bypass.
TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierSkippedOnEnqueueOnlyComm) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierSkippedOnEnqueueOnlyComm", []() {
    ScopedHook enqueueOnly(g_collectiveMustUseEnqueuePath, [](ncclComm*) { return true; });
    HostHierCalls calls;
    EXPECT_EQ(NCCL_ALGO_RING, SelectHostHier(&calls, /*query=*/false));
    EXPECT_EQ(0, calls.eligible);
    EXPECT_EQ(0, calls.ensure);
  });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_HostHierSkippedWhenBackendForced) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_HostHierSkippedWhenBackendForced", []() {
    ScopedHook loadParam(g_loadParam, ParamOverride({{"RCCL_FORCE_DDA", 1}}));
    HostHierCalls calls;
    EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HOST_HIER_ALLREDUCE, SelectHostHier(&calls, /*query=*/true));
    EXPECT_EQ(0, calls.eligible);
  });
}

namespace {
// gfx950-shaped AllReduce row: symk never withdrawn, registered CE capped at 256 MiB.
constexpr size_t kCeVsSymkRegCapBytes = 256ull * 1024 * 1024;
constexpr size_t kCeVsSymkOverCapCount = 2 * kCeVsSymkRegCapBytes / sizeof(float);

rcclArchThresholds MakeCeVsSymkTable() {
  rcclArchThresholds table{};
  for (size_t f = 0; f < RCCL_DDA_FUNC_COUNT; ++f) {
    table.symMaxR2[f] = kThreshUnlimited;
    table.symMaxR2Graph[f] = kThreshUnlimited;
  }
  table.ceRegMax[ncclFuncAllReduce] = kCeVsSymkRegCapBytes;
  return table;
}

const rcclArchThresholds kCeVsSymkTable = MakeCeVsSymkTable();

// Selects a sum AllReduce of `count` floats with registered CE available; symk is requested only when asked.
int SelectCeVsSymk(int ctaPolicy, size_t count, bool symkRequested, const rcclArchThresholds* table = &kCeVsSymkTable,
                   const char* arch = "gfx950") {
  ScopedHook symRequested(g_isSymmetricKernelRequested,
                          [symkRequested](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*,
                                          void*, bool) { return symkRequested; });
  ScopedHook ceAvailable(
      g_ceAvailable,
      [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
         struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
  ScopedHook symkAvailable(g_symkAvailable,
                           [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
  ScopedHook tuningCompute(g_tuningCompute,
                           SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                            /*maxChannels=*/6));
  ncclComm* comm = MakeCommWithArch(arch);
  comm->archThresholds = table;
  comm->symmetricSupport = 1;
  comm->config.CTAPolicy = ctaPolicy;
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, count, ncclFloat32, ncclSum,
                                              /*stream=*/nullptr, /*query=*/true,
                                              /*graphCapturingHint=*/false, &decision));
  DeleteCommWithArch(comm);
  return decision.algo;
}
}  // namespace

TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyNullTableTakesCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyNullTableTakesCeRegistered",
      []() {
        // null table -> rcclCeRegMaxTab returns kThreshUnlimited -> ceRegInWindow=true,
        // ceArRegMax != 0 -> ceRegZero fires under ZERO policy.
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED,
                  SelectCeVsSymk(NCCL_CTA_POLICY_ZERO, /*count=*/8, /*symkRequested=*/false,
                                 /*table=*/nullptr, "gfx90a"));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_CeNotEnabledSkipsCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeNotEnabledSkipsCeRegistered",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)       return int64_t(0);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return def;
        };
        // RCCL_CE_ALLREDUCE=0 is a hard override: CE must not fire regardless of force or CTA policy.
        // Under DEFAULT policy preferred=ALL so no WARN; under ZERO policy preferred=CE so WARN fires.
        for (int policy : {NCCL_CTA_POLICY_DEFAULT, NCCL_CTA_POLICY_ZERO}) {
          int algo;
          std::string warn = RcclUnitTesting::CaptureLog([&]() {
            algo = SelectCeVsSymk(policy, /*count=*/8, /*symkRequested=*/false);
          });
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, algo);
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT,      algo);
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH,    algo);
          if (policy == NCCL_CTA_POLICY_ZERO) {
            EXPECT_NE(std::string::npos, warn.find("preferred backend"))
                << "WARN must fire when CE is preferred (ZERO policy) but disabled by RCCL_CE_ALLREDUCE=0";
          }
        }
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceWithoutZeroAboveTableCapSkipsCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceWithoutZeroAboveTableCapSkipsCeRegistered",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return 1;
          return def;
        };
        EXPECT_EQ(NCCL_ALGO_RING,
                  SelectCeVsSymk(NCCL_CTA_POLICY_DEFAULT, kCeVsSymkOverCapCount, /*symkRequested=*/false));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceWithoutZeroTakesCeRegisteredWhenSymkIneligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceWithoutZeroTakesCeRegisteredWhenSymkIneligible",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return 1;
          return def;
        };
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED,
                  SelectCeVsSymk(NCCL_CTA_POLICY_DEFAULT, /*count=*/8, /*symkRequested=*/false));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyCeRegisteredBeatsEligibleSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyCeRegisteredBeatsEligibleSymmetric",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED,
                  SelectCeVsSymk(NCCL_CTA_POLICY_ZERO, /*count=*/8, /*symkRequested=*/true));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyCeRegisteredIgnoresTableCap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyCeRegisteredIgnoresTableCap",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED,
                  SelectCeVsSymk(NCCL_CTA_POLICY_ZERO, kCeVsSymkOverCapCount, /*symkRequested=*/true));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyHonorsEnvRegisteredCap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyHonorsEnvRegisteredCap",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return int64_t(kCeVsSymkRegCapBytes);
          return def;
        };
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC,
                  SelectCeVsSymk(NCCL_CTA_POLICY_ZERO, kCeVsSymkOverCapCount, /*symkRequested=*/true));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_DefaultPolicyKeepsSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DefaultPolicyKeepsSymmetric",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC,
                  SelectCeVsSymk(NCCL_CTA_POLICY_DEFAULT, /*count=*/8, /*symkRequested=*/true));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceWithoutZeroYieldsToEligibleSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceWithoutZeroYieldsToEligibleSymmetric",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return 1;
          return def;
        };
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC,
                  SelectCeVsSymk(NCCL_CTA_POLICY_DEFAULT, /*count=*/8, /*symkRequested=*/true));
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_CeAllReduceUnsetKeepsSymmetricOnArchWithoutCeDefault) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeAllReduceUnsetKeepsSymmetricOnArchWithoutCeDefault",
      []() {
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC,
                  SelectCeVsSymk(NCCL_CTA_POLICY_ZERO, /*count=*/8, /*symkRequested=*/true));
      });
}

// ceAllReduceOpSupported's OR-chain -- op==Sum||Prod||Min||Max -- had only
// ever been proven via Sum (every prior test). ncclProd proves the second
// disjunct fires independently (distinguishing it from a chain that only
// ever checks Sum), still reaching CE_REGISTERED.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeRegisteredChosenWithProdOp) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeRegisteredChosenWithProdOp",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclProd,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(1, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// Every other CE test hooks g_ceAvailable TRUE and varies something else, so
// nothing proved ncclCeAvailable()'s own false answer is respected. That let
// the `!ceCapturing && ncclCeAvailable(...)` -> `||` mutant survive a sweep:
// with capture off, `!ceCapturing` is true, so `||` short-circuits to true and
// CE is selected even though the availability probe said no. Everything here
// is arranged to favour CE -- supported op, divisible count, CTA_POLICY_ZERO,
// RCCL_CE_ALLREDUCE on -- leaving the probe as the only thing saying no.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeRegisteredNotChosenWhenProbeSaysUnavailable) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeRegisteredNotChosenWhenProbeSaysUnavailable",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return false; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo)
            << "ncclCeAvailable() returning false must block CE even when everything else favours it";
        DeleteCommWithArch(comm);
      });
}

// Complementary proof: an op the whole OR-chain rejects (ncclAvg) makes
// ceAllReduceOpSupported false, which forces ceAvailable false regardless
// of every other CE-eligibility input -- the chain's "none match" case had
// never been reached before (every prior test used a supported op).
TEST(WrapMicrotestIsolated, SelectAllReduce_CeRegisteredNotChosenWithUnsupportedOp) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeRegisteredNotChosenWithUnsupportedOp",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclAvg,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// CE registered chosen on its own gates: ceAvailable (via ncclCeAvailable
// seam), no sysmem segment (default), and CTAPolicy ZERO. hasSysmemSegment's
// default-false is what actually lets this through -- worth knowing this
// test would fail if that default ever changed without a matching update
// here.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeRegisteredChosenWhenAvailableAndPolicyZero) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeRegisteredChosenWhenAvailableAndPolicyZero",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(1, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}


TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroRegMaxDisablesRegisteredCe) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroRegMaxDisablesRegisteredCe",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return 0;
          return def;
        };
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclProd,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_CeRegisteredForwardsBlockCalculatorArguments) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeRegisteredForwardsBlockCalculatorArguments",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook localBlocks(g_ceLocalReduceBlocks, [](ncclDataType_t type, size_t chunkElems) {
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(16u, chunkElems); // count(16) / nRanks(1)
          return 29;
        });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/16, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(29, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// Same setup as CeRegisteredChosenWhenAvailableAndPolicyZero above, but with
// a real registered window whose backing memory has a sysmem segment. This
// proves that guard blocks CE_REGISTERED even when every other CE-eligibility
// input stays identical.
TEST(WrapMicrotestIsolated, SelectAllReduce_SysmemSegmentBlocksCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_SysmemSegmentBlocksCeRegistered",
      []() {
        // DDA IPC is the non-preferred fallback that makes bestFallbackFound=true,
        // ensuring the EXPECT_NE proves the hasSysmemSegment gate rejected CE-registered
        // rather than trivially passing because no candidate was ever evaluated.
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook ipcEligible(g_allReduceDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942"); // gfx942: ddaVmmMax[AR]=8MiB, ceEnabledByArch=true
        comm->nRanks = 1;
        comm->nNodes = 1;
        int sendBuffer = 0, recvBuffer = 0;
        TestDevrWindows registered(comm, &sendBuffer, true, &recvBuffer, false);
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, &sendBuffer, &recvBuffer, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Complementary proof: recvWin's own side of hasSysmemSegment's `||`, with
// only the receive window backed by memory carrying a sysmem segment.
TEST(WrapMicrotestIsolated, SelectAllReduce_RecvWinSysmemSegmentBlocksCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RecvWinSysmemSegmentBlocksCeRegistered",
      []() {
        int sendSentinel = 0, recvSentinel = 0;
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook ipcEligible(g_allReduceDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942"); // gfx942: ddaVmmMax[AR]=8MiB, ceEnabledByArch=true
        comm->nRanks = 1;
        comm->nNodes = 1;
        TestDevrWindows registered(comm, &sendSentinel, false, &recvSentinel, true);
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, &sendSentinel, &recvSentinel, /*count=*/8, ncclFloat32,
                                                    ncclSum, /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// CE 2-shot: needs ceAllReduceAllowed (rcclUseCeAr2Shot eligible +
// force-or-symReg) AND a non-null ceARTmpBuf. Uses `force` (via
// RCCL_FORCE_CE_ALLREDUCE) as the "force || symReg" side, matching
// rcclUseCeAr2Shot's own ForceBypassesCtaPolicy test precedent.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotChosenWhenEligibleAndStagingBufferReady) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotChosenWhenEligibleAndStagingBufferReady",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        ScopedHook localBlocks(g_ceLocalReduceBlocks, [](ncclDataType_t type, size_t chunkElems) {
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(8u, chunkElems); // count(8) / nRanks(1)
          return 19;
        });
        g_ceImplemented = true;
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        // force bypasses this, matching rcclUseCeAr2Shot's precedent
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(19, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// symReg is this rank's window. Skipping 2-shot on it would enqueue REGISTERED
// and allgather while an unregistered peer stays on 2-shot and never posts.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotStaysWhenLocalSymReg) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotStaysWhenLocalSymReg",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return INT64_MAX;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// ceAllReduceAllowed requires (ctaZero || force). rcclUseCeAr2Shot enforces
// the same gate, so neither CTAPolicy=ZERO nor FORCE leaves 2-shot unselected.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotNotChosenWhenNeitherCtaZeroNorForce) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotNotChosenWhenNeitherCtaZeroNorForce",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        g_ceImplemented = true;
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT; // not ZERO, not force -> rcclUseCeAr2Shot returns false
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// First FORCE-unregistered AllReduce enqueues CE so ncclCeInit can allocate
// staging. Eager 2-shot waits for ceARTmpBuf.
TEST(WrapMicrotestIsolated, SelectAllReduce_ForceUnregisteredEnqueuesCeWhenStagingBufferNotInitialized) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceUnregisteredEnqueuesCeWhenStagingBufferNotInitialized",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = true;
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        // comm->ceColl.ceARTmpBuf left at its zero-init default (nullptr).
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Forced CE on unregistered buffers needs a spanning LSA team on both CE arms
// (enqueued and eager 2-shot); a split team falls back.
TEST(WrapMicrotestIsolated, SelectAllReduce_ForceUnregisteredNeedsSpanningLsaTeam) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceUnregisteredNeedsSpanningLsaTeam",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = true;
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = 2;
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        comm->devrState.bigSize = 1; // take computeLsaTeamSize's cached path
        uint8_t stagingBuf[16];
        for (uint8_t* staging : {static_cast<uint8_t*>(nullptr), stagingBuf}) {
          SCOPED_TRACE(staging ? "staging ready" : "staging not initialized");
          comm->ceColl.ceARTmpBuf = staging;
          comm->devrState.lsaTeamSize = 2;
          rcclCollDecision spanning{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                      /*stream=*/nullptr, /*query=*/true,
                                                      /*graphCapturingHint=*/false, &spanning));
          EXPECT_EQ((int)(staging ? rcclAddonAlgos_t::RCCL_CE_2SHOT : rcclAddonAlgos_t::RCCL_CE_REGISTERED),
                    spanning.algo);

          comm->devrState.lsaTeamSize = 1;
          rcclCollDecision split{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                      /*stream=*/nullptr, /*query=*/true,
                                                      /*graphCapturingHint=*/false, &split));
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, split.algo);
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, split.algo);
        }
        DeleteCommWithArch(comm);
      });
}

// Spanning LSA team but no CE driver support: forced CE on unregistered
// buffers falls back on both CE arms.
TEST(WrapMicrotestIsolated, SelectAllReduce_ForceUnregisteredNeedsCeDriver) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceUnregisteredNeedsCeDriver",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = false;
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        uint8_t stagingBuf[16];
        for (uint8_t* staging : {static_cast<uint8_t*>(nullptr), stagingBuf}) {
          SCOPED_TRACE(staging ? "staging ready" : "staging not initialized");
          comm->ceColl.ceARTmpBuf = staging;
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                      /*stream=*/nullptr, /*query=*/true,
                                                      /*graphCapturingHint=*/false, &decision));
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        }
        DeleteCommWithArch(comm);
      });
}

// CE 2-shot is suppressed when the message exceeds the env-injected cap.
// gfx942 is used because it has ceNonRegMax[AR]=256MiB in the table so
// rcclCeAllReduceEnabled accepts RCCL_CE_ALLREDUCE=1, and the 1KiB env
// override via g_loadParam wins over the table. RCCL_FORCE_CE_ALLREDUCE
// bypasses CTAPolicy so that is not a confounding gate. The only false
// conjunct in ceAllReduceAllowed is twoShotWindow.
// twoShotWindow tests: verify rcclSelectAllReduce enforces the [min, max] size window.
// gfx950 has ceNonRegMax[AllReduce]=256MiB and ceNonRegMin[AllReduce]=0 in its arch table.
// Env params RCCL_CE_AR_2SHOT_MAX_BYTES / RCCL_CE_AR_2SHOT_MIN_BYTES override the table.
// RCCL_CE_ALLREDUCE=1, FORCE, and g_ceImplemented pass the driver gate. bigSize caches a spanning LSA team.
// Only the size window should determine whether RCCL_CE_2SHOT is selected.

// (a) Table-driven max: message exceeds gfx950 table max (256 MiB). No env override.
//     count = 256*1024*1024/4 + 8 floats => totalBytes = 256 MiB + 32 bytes > 256 MiB.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotNotChosenWhenAboveTableMax) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotNotChosenWhenAboveTableMax",
      []() {
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)       return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return 1;
          return deft;  // no size env override -- local table value is used
        };
        g_ceImplemented = true;
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                               [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                  size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks           = 8;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // Supply a local table so rcclCeNonRegMaxTab reads a real entry rather
        // than the null-table fallback (NCCL_CE_AR_TMPBUF_DEFAULT_BYTES).
        // MakeCommWithArch sets archName but not archThresholds; the fake
        // rcclGetArchThresholds always returns nullptr.
        rcclArchThresholds archTab{};
        constexpr size_t kTableCap = 256ULL * 1024 * 1024;
        archTab.ceNonRegMax[ncclFuncAllReduce] = kTableCap;
        comm->archThresholds = &archTab;
        // kTableCap + 32 bytes: just past the table ceiling, divisible by nRanks=8.
        constexpr size_t kCount = (kTableCap / sizeof(float)) + 8;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/kCount, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// (b) Env-override max: RCCL_CE_AR_2SHOT_MAX_BYTES=1024. Message is 2048 bytes > 1 KiB.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotNotChosenWhenAboveEnvMax) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotNotChosenWhenAboveEnvMax",
      []() {
        constexpr int64_t kCap = 1024;
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)          return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0)    return 1;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MAX_BYTES") == 0) return kCap;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                               [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                  size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks           = 8;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // 512 * 4 = 2048 bytes > kCap (1024).
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/512, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// (c) Env-override min: RCCL_CE_AR_2SHOT_MIN_BYTES=8192. Message is 4 bytes < 8 KiB.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotNotChosenWhenBelowEnvMin) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotNotChosenWhenBelowEnvMin",
      []() {
        constexpr int64_t kMin = 8192;
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)          return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0)    return 1;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MIN_BYTES") == 0) return kMin;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                               [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                  size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks           = 8;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // 8 * 4 = 32 bytes < kMin (8192), divisible by nRanks=8.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// (d) Within env window: min=4 bytes, max=1 MiB. Message is 32 bytes -- must pick CE 2-shot.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotChosenWhenWithinEnvWindow) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotChosenWhenWithinEnvWindow",
      []() {
        constexpr int64_t kMin = 4;
        constexpr int64_t kMax = 1048576;  // 1 MiB
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)          return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0)    return 1;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MIN_BYTES") == 0) return kMin;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MAX_BYTES") == 0) return kMax;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                               [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                  size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks           = 8;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        // RCCL_FORCE_CE_ALLREDUCE=1 (above) stands in for symReg=true since null
        // send/recv pointers mean ncclCeAvailable returns false in unit test context.
        // CTAPolicy=ZERO satisfies rcclUseCeAr2Shot; force satisfies ceAllReduceAllowed.
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // 8 * 4 = 32 bytes: inside [4, 1 MiB] window, divisible by nRanks=8.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

namespace {
// FORCE with staging not yet allocated, on symmetric-window Sum operands (symkRequested).
void SelectForcedRegisteredSum(int64_t ceArRegMax, const rcclArchThresholds* table, rcclCollDecision* decision) {
  static int64_t s_ceArRegMax;
  s_ceArRegMax = ceArRegMax;
  g_loadParam = [](const char* env, int64_t deft) {
    if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
    if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
    if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return s_ceArRegMax;
    return deft;
  };
  g_ceImplemented = true;
  ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                            size_t, const void*, void*, bool) { return true; });
  ScopedHook ceAvailable(g_ceAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
                                           struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
  ScopedHook symkAvailable(g_symkAvailable,
                           [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
  ScopedHook tuningCompute(g_tuningCompute,
                           SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                            /*maxChannels=*/6));
  ncclComm* comm = MakeSelectComm();
  comm->symmetricSupport = 1;
  comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  comm->archThresholds = table;
  EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                              /*stream=*/nullptr, /*query=*/true,
                                              /*graphCapturingHint=*/false, decision));
  DeleteCommWithArch(comm);
}
}  // namespace

// The first-call staged CE arm is for unregistered operands only; symk still wins under FORCE.
TEST(WrapMicrotestIsolated, SelectAllReduce_ForceKeepsSymmetricForSymmetricWindowSum) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_ForceKeepsSymmetricForSymmetricWindowSum", []() {
    rcclCollDecision decision{};
    SelectForcedRegisteredSum(INT64_MAX, nullptr, &decision);
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
  });
}

// symMaxR2 = 0 withdraws symk; registered CE then takes the call within its cap.
TEST(WrapMicrotestIsolated, SelectAllReduce_ForceSymmetricWindowSumAboveSymMaxUsesRegisteredCe) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_ForceSymmetricWindowSumAboveSymMaxUsesRegisteredCe", []() {
    rcclArchThresholds table{};
    table.ceNonRegMax[ncclFuncAllReduce] = SIZE_MAX;
    rcclCollDecision decision{};
    SelectForcedRegisteredSum(INT64_MAX, &table, &decision);
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
  });
}

// RCCL_CE_AR_REG_MAX_MSG_BYTES=0 disables registered CE even under FORCE with 2-shot enabled.
TEST(WrapMicrotestIsolated, SelectAllReduce_ForceZeroRegMaxDisablesCeForSymmetricWindowSum) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_ForceZeroRegMaxDisablesCeForSymmetricWindowSum", []() {
    rcclArchThresholds table{};
    table.ceNonRegMax[ncclFuncAllReduce] = SIZE_MAX;
    rcclCollDecision decision{};
    SelectForcedRegisteredSum(0, &table, &decision);
    EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
    EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
  });
}

// DDA fabric LL: gfx1250 arch, rcclAllReduceShouldTakeDdaPath eligible
// (seam), and the LL-specific eligibility check passes.
TEST(WrapMicrotestIsolated, SelectAllReduce_DdaFabricLLChosenOnGfx1250) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DdaFabricLLChosenOnGfx1250",
      []() {
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook llEligible(g_allReduceDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, decision.algo);
        EXPECT_EQ(113u, decision.nMaxChannels);  // proves ncclAllReduceDdaFabricLLBlocks ran, not a sibling

        EXPECT_EQ(NCCL_PROTO_LL, decision.protocol);
        DeleteCommWithArch(comm);
      });
}


// Under CTA_POLICY_ZERO the preferred mask is RCCL_BACKEND_CE only. When both
// DDA (gfx1250 fabric LL) and CE 2-shot are simultaneously eligible, CE 2-shot
// records as bestPreferred while DDA records as bestFallback, so CE wins.
// This pins the precedence the PR exists to introduce; a regression where the
// preferred mask stops being consulted would let DDA return first instead.
TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyCeTwoShotBeatsEligibleDdaOnGfx1250) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyCeTwoShotBeatsEligibleDdaOnGfx1250",
      []() {
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)       return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return 1;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook llEligible(g_allReduceDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                                [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                   size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks           = 8;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // Inject a table so extAlgoArchTable returns non-null for twoShotWindow.
        // ceNonRegMax[AR] = 256 MiB opens the 2-shot window for an 8-float message.
        rcclArchThresholds archTab{};
        archTab.ceNonRegMax[ncclFuncAllReduce] = 256ULL * 1024 * 1024;
        comm->archThresholds = &archTab;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        // CE 2-shot wins over DDA: preferred mask is RCCL_BACKEND_CE under ZERO.
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// (e) Env-override min: RCCL_CE_AR_2SHOT_MIN_BYTES=1024. Message is below min.
//     252 floats * sizeof(float) = 1008 bytes < 1024 -- must not pick CE 2-shot.
//     (rcclUseCeAr2Shot has no min-bound check; the bound lives in twoShotWindow
//     inside rcclSelectAllReduce, so the test must call rcclSelectAllReduce.)
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotNotChosenWhenBelowEnvMinBound) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotNotChosenWhenBelowEnvMinBound",
      []() {
        constexpr int64_t kMin = 1024;
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)          return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0)    return 1;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MIN_BYTES") == 0) return kMin;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                               [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                  size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks           = 4;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // 252 * sizeof(float) = 1008 bytes < kMin(1024), divisible by nRanks=4.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/252, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/false,
                                                    /*graphCapturingHint=*/false, &decision));
EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// (f) Env-override min: RCCL_CE_AR_2SHOT_MIN_BYTES=1024. Message is at the min.
//     256 floats * sizeof(float) = 1024 bytes == min -- must pick CE 2-shot.
TEST(WrapMicrotestIsolated, SelectAllReduce_CeTwoShotChosenWhenAtEnvMinBound) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CeTwoShotChosenWhenAtEnvMinBound",
      []() {
        constexpr int64_t kMin = 1024;
        g_loadParam = [](const char* env, int64_t deft) -> int64_t {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)          return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0)    return 1;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MIN_BYTES") == 0) return kMin;
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                               [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                  size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks           = 4;
        comm->nNodes           = 1;
        comm->symmetricSupport = 1;
        comm->devrState.bigSize = 1;
        comm->devrState.lsaTeamSize = comm->nRanks;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // 256 * sizeof(float) = 1024 bytes == kMin, divisible by nRanks=4.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/256, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

namespace {
// Algo for a 4-rank ZERO-policy sum AllReduce of `count` floats with RCCL_CE_AR_2SHOT_MIN_BYTES=1024.
int SelectZeroPolicyStagedOnly(size_t count) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"RCCL_CE_ALLREDUCE", 1}, {"RCCL_CE_AR_2SHOT_MIN_BYTES", 1024}}));
  ScopedHook symRequested(g_isSymmetricKernelRequested,
                          [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*, bool) {
                            return false;
                          });
  // No registered CE, no ceARTmpBuf and RCCL_FORCE_CE_ALLREDUCE unset: only ceZeroStagedWindow can pick CE.
  ScopedHook ceAvailable(g_ceAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
                                           struct ncclDevrWindow*, struct ncclDevrWindow*) { return false; });
  g_ceImplemented = true;
  ncclComm* comm = MakeCommWithArch("gfx950");
  comm->nRanks = 4;
  comm->symmetricSupport = 1;
  comm->devrState.bigSize = 1;
  comm->devrState.lsaTeamSize = comm->nRanks;
  comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, count, ncclFloat32, ncclSum,
                                              /*stream=*/nullptr, /*query=*/false,
                                              /*graphCapturingHint=*/false, &decision));
  DeleteCommWithArch(comm);
  return decision.algo;
}
}  // namespace

// Twin of RcclCeAllReduceEligibility.SelectAllReduce_ZeroPolicyMinBound_Isolated: 252 floats = 1008 B < 1024 B.
TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyCeNotChosenWhenBelowEnvMinBound) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyCeNotChosenWhenBelowEnvMinBound",
      []() { EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, SelectZeroPolicyStagedOnly(/*count=*/252)); });
}

// 256 floats = 1024 B, the inclusive minimum.
TEST(WrapMicrotestIsolated, SelectAllReduce_ZeroPolicyCeChosenWhenAtEnvMinBound) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ZeroPolicyCeChosenWhenAtEnvMinBound",
      []() { EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, SelectZeroPolicyStagedOnly(/*count=*/256)); });
}

// DDA fabric LL128: LL not eligible, LL128 is, and RCCL_DDA_LL128 is on --
// distinct from the LL test above, proving the LL arm's own eligibility
// check (not just DDA-path-taken) gates which fabric tier is chosen.
TEST(WrapMicrotestIsolated, SelectAllReduce_DdaFabricLL128ChosenWhenLLNotEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DdaFabricLL128ChosenWhenLLNotEligible",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_DDA_LL128") == 0) return 1;
          if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook ll128Eligible(g_allReduceDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                   return true;
                                 });
        // g_allReduceDdaFabricLLEligible left at its default (false).
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, decision.algo);
        EXPECT_EQ(114u, decision.nMaxChannels);  // proves ncclAllReduceDdaFabricLL128Blocks ran, not a sibling

        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        DeleteCommWithArch(comm);
      });
}

// The selector delegates LL128 parameter and message-size gating to the
// eligibility helper. An eligible message above the former selector-owned
// 64MiB threshold must therefore still select LL128 rather than VMM.
TEST(WrapMicrotestIsolated, SelectAllReduce_DdaFabricLL128ChosenAboveLegacyThreshold) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DdaFabricLL128ChosenAboveLegacyThreshold",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook ll128Eligible(g_allReduceDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                   return true;
                                 });
        ScopedHook vmmEligible(g_allReduceDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        // msgBytes = count(20000000) * sizeof(float32)(4) = ~76MiB, > DdaLL128Threshold (64MiB).
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/20000000, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, decision.algo);
        EXPECT_EQ(114u, decision.nMaxChannels);
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        DeleteCommWithArch(comm);
      });
}

// DDA fabric VMM: neither LL nor LL128 eligible, falls to the flat/tree
// two-shot VMM path -- the last of gfx1250's three tiers.
TEST(WrapMicrotestIsolated, SelectAllReduce_DdaFabricVmmChosenWhenNeitherLLNorLL128Eligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DdaFabricVmmChosenWhenNeitherLLNorLL128Eligible",
      []() {
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook vmmEligible(g_allReduceDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        // g_allReduceDdaFabricLLEligible / LL128Eligible left at their default (false).
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, decision.algo);
        EXPECT_EQ(112u, decision.nMaxChannels);  // proves ncclAllReduceDdaFabricBlocks ran, not a sibling

        DeleteCommWithArch(comm);
      });
}

// DDA IPC: non-gfx1250 arch takes the else branch of the fabric-vs-IPC
// split entirely -- proving that split, not just "DDA path taken".
TEST(WrapMicrotestIsolated, SelectAllReduce_DdaIpcChosenOnNonGfx1250Arch) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DdaIpcChosenOnNonGfx1250Arch",
      []() {
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook ipcEligible(g_allReduceDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942"); // not gfx1250
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, decision.algo);
        EXPECT_EQ(111u, decision.nMaxChannels);  // proves ncclAllReduceDdaIpcBlocks ran, not a sibling

        DeleteCommWithArch(comm);
      });
}

// Plain-kernel fallback, query mode: nothing else eligible (every seam at
// its default), so decision comes entirely from getAlgoInfo's result --
// proven by overriding getAlgoInfo's default to a distinctive, otherwise-
// impossible channel count.
TEST(WrapMicrotestIsolated, SelectAllReduce_PlainKernelFallbackReportsGetAlgoInfoResultInQueryMode) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_PlainKernelFallbackReportsGetAlgoInfoResultInQueryMode",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_TREE;
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 7;
          return ncclSuccess;
        });
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t func, size_t count, ncclDataType_t type, int protocol,
                             int nMaxChannels) {
          EXPECT_EQ(ncclFuncAllReduce, func);
          EXPECT_EQ(8u, count);
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(NCCL_PROTO_LL128, protocol);
          EXPECT_EQ(7, nMaxChannels);
          return 37;
        });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_TREE, decision.algo);
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(37, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// Live mode (query=false) skips getAlgoInfo entirely on the plain-kernel
// fallback path -- taskAppend recomputes it downstream instead. Proves this
// by overriding getAlgoInfo to report an otherwise-impossible channel count
// and confirming decision.nMaxChannels stays at its untouched placeholder
// (0) rather than picking up 999.
TEST(WrapMicrotestIsolated, SelectAllReduce_LiveModeNeverCallsGetAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_LiveModeNeverCallsGetAlgoInfo",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->nMaxChannels = 999;
          return ncclSuccess;
        });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/false,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        EXPECT_EQ(0, decision.nMaxChannels);
        EXPECT_EQ(0, getAlgo.calls);
        DeleteCommWithArch(comm);
      });
}

// query=true reads ceCapturing directly from graphCapturingHint and never
// probes the real stream (the query runs outside capture, so the stream
// can't reveal graph mode) -- proven via ScopedHook's call counter, not the
// return value, since forcing a "currently capturing" ncclCudaGraph safely
// depends on a ROCM_VERSION-conditional field this test shouldn't assume.
TEST(WrapMicrotestIsolated, SelectAllReduce_QueryModeNeverProbesCapturingGraph) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_QueryModeNeverProbesCapturingGraph",
      []() {
        ScopedHook graphProbe(g_cudaGetCapturingGraph,
                              [](struct ncclCudaGraph*, hipStream_t, int) { return ncclSuccess; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/true, &decision));
        EXPECT_EQ(0, graphProbe.calls);
        EXPECT_TRUE(decision.ceCapturing); // came from graphCapturingHint, not a probe
        EXPECT_FALSE(decision.ceArGraphAllowed);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_LatchedGraphModeExcludesCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_LatchedGraphModeExcludesCeRegistered",
      []() {
        g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(1));
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        comm->ceColl.graphModeSeen = true;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_FALSE(decision.ceArGraphAllowed);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_InsideGroupExcludesCePaths) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_InsideGroupExcludesCePaths",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return int64_t(1);
          return deft;
        };
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        ncclGroupDepth = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Live mode (query=false) DOES probe the real stream via
// ncclCudaGetCapturingGraph -- the complementary proof to the query-mode
// test above.
TEST(WrapMicrotestIsolated, SelectAllReduce_LiveModeProbesCapturingGraph) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_LiveModeProbesCapturingGraph",
      []() {
        ScopedHook graphProbe(g_cudaGetCapturingGraph, [](struct ncclCudaGraph* graph, hipStream_t, int mode) {
          *graph = ncclCudaGraphNone(mode);
          return ncclSuccess;
        });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/false,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(1, graphProbe.calls);
        EXPECT_FALSE(decision.ceCapturing); // ncclCudaGraphNone() is not-capturing by construction
        DeleteCommWithArch(comm);
      });
}

// DIRECT_A2A gates in rcclSelectAllReduce. The eligibility check is scripted to pass, so each test isolates one
// gate: symmetric, capture without RCCL_DIRECT_A2A_GRAPH=1, implicit launch order and group depth.
namespace {
int SelectWithDirectA2aEligible(ncclComm* comm, bool capturing) {
  ScopedHook eligible(g_allReduceDirectA2aEligible,
                      [](ncclComm*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                              /*stream=*/nullptr, /*query=*/true, capturing, &decision));
  return decision.algo;
}
}  // namespace

TEST(WrapMicrotestIsolated, SelectAllReduce_DirectA2aEligibleChoosesDirectA2a) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DirectA2aEligibleChoosesDirectA2a",
      []() {
        ncclComm* comm = MakeSelectComm();
        ncclComm* seenComm = nullptr;
        ScopedHook eligible(g_allReduceDirectA2aEligible,
                            [&seenComm](ncclComm* c, size_t count, ncclDataType_t datatype, ncclRedOp_t op) {
                              seenComm = c;
                              EXPECT_EQ(8u, count);
                              EXPECT_EQ(ncclFloat32, datatype);
                              EXPECT_EQ(ncclSum, op);
                              return true;
                            });
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_A2A, decision.algo);
        EXPECT_EQ(comm, seenComm);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_DirectA2aIneligibleFallsThrough) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DirectA2aIneligibleFallsThrough",
      []() {
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_SymmetricBeatsDirectA2a) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_SymmetricBeatsDirectA2a",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                                  /*maxChannels=*/6));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, SelectWithDirectA2aEligible(comm, /*capturing=*/false));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_DirectA2aSkippedUnderCaptureByDefault) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DirectA2aSkippedUnderCaptureByDefault",
      []() {
        ncclComm* comm = MakeSelectComm();
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DIRECT_A2A, SelectWithDirectA2aEligible(comm, /*capturing=*/true));
        DeleteCommWithArch(comm);
      });
}

// directA2aGraph is the value every rank agreed at init from RCCL_DIRECT_A2A_GRAPH.
TEST(WrapMicrotestIsolated, SelectAllReduce_DirectA2aGraphAllowsCapture) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DirectA2aGraphAllowsCapture",
      []() {
        ncclComm* comm = MakeSelectComm();
        comm->directA2aGraph = true;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_A2A, SelectWithDirectA2aEligible(comm, /*capturing=*/true));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_DirectA2aSkippedInsideGroup) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_DirectA2aSkippedInsideGroup",
      []() {
        ncclComm* comm = MakeSelectComm();
        ncclGroupDepth = 1;
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DIRECT_A2A, SelectWithDirectA2aEligible(comm, /*capturing=*/false));
        ncclGroupDepth = 0;
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclCandSearch / rcclCandSearchRecord -- rccl_decision.h.
//
// Header-only inline; plain (non-isolated) microtests exercise the tracking
// logic directly without going through rcclSelectAllReduce.
// ===========================================================================

TEST(WrapMicrotest, CandSearchRecord_FirstEligibleSetsFallback) {
  rcclCollDecision out{}, fb{};
  rcclCollDecision cand{}; cand.algo = NCCL_ALGO_TREE; cand.nMaxChannels = 3;
  rcclCandSearch s{RCCL_BACKEND_ALL, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_CE, cand);
  EXPECT_TRUE(s.bestFallbackFound);
  EXPECT_EQ(NCCL_ALGO_TREE, s.bestFallback.algo);
  EXPECT_EQ(3, s.bestFallback.nMaxChannels);
}

TEST(WrapMicrotest, CandSearchRecord_AllMaskMatchesAnythingAndSetsDecision) {
  rcclCollDecision out{}, fb{};
  rcclCollDecision cand{}; cand.algo = NCCL_ALGO_RING; cand.nMaxChannels = 7;
  rcclCandSearch s{RCCL_BACKEND_ALL, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_SYMMETRIC, cand);
  EXPECT_TRUE(s.bestPreferredFound);
  EXPECT_EQ(NCCL_ALGO_RING, out.algo);
  EXPECT_EQ(7, out.nMaxChannels);
}

TEST(WrapMicrotest, CandSearchRecord_MismatchedFamilySkipsDecision) {
  rcclCollDecision out{}, fb{};
  rcclCollDecision cand{}; cand.algo = NCCL_ALGO_TREE;
  rcclCandSearch s{RCCL_BACKEND_CE, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_SYMMETRIC, cand);
  EXPECT_TRUE(s.bestFallbackFound)  << "fallback must still be recorded on mask miss";
  EXPECT_FALSE(s.bestPreferredFound) << "preferred must NOT be set on mask miss";
}

TEST(WrapMicrotest, CandSearchRecord_MatchingFamilySetsDecision) {
  rcclCollDecision out{}, fb{};
  rcclCollDecision cand{}; cand.algo = NCCL_ALGO_TREE; cand.nMaxChannels = 5;
  rcclCandSearch s{RCCL_BACKEND_DDA, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_DDA, cand);
  EXPECT_TRUE(s.bestPreferredFound);
  EXPECT_EQ(NCCL_ALGO_TREE, out.algo);
  EXPECT_EQ(5, out.nMaxChannels);
}

TEST(WrapMicrotest, CandSearchRecord_SubsequentCallsIgnoredAfterPreferredFound) {
  rcclCollDecision out{}, fb{};
  rcclCollDecision first{}; first.algo = NCCL_ALGO_RING; first.nMaxChannels = 2;
  rcclCollDecision second{}; second.algo = NCCL_ALGO_TREE; second.nMaxChannels = 9;
  rcclCandSearch s{RCCL_BACKEND_CE, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_CE, first);
  rcclCandSearchRecord(s, RCCL_BACKEND_CE, second);
  EXPECT_EQ(NCCL_ALGO_RING, out.algo) << "first preferred match must not be overwritten";
  EXPECT_EQ(2, out.nMaxChannels);
}

TEST(WrapMicrotest, CandSearchRecord_FallbackNotOverwrittenByLaterEligible) {
  rcclCollDecision out{}, fb{};
  rcclCollDecision first{}; first.algo = NCCL_ALGO_RING; first.nMaxChannels = 1;
  rcclCollDecision second{}; second.algo = NCCL_ALGO_TREE; second.nMaxChannels = 8;
  rcclCandSearch s{RCCL_BACKEND_SYMMETRIC, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_CE, first);
  rcclCandSearchRecord(s, RCCL_BACKEND_CE, second);
  EXPECT_EQ(NCCL_ALGO_RING, s.bestFallback.algo) << "first eligible candidate wins fallback";
  EXPECT_EQ(1, s.bestFallback.nMaxChannels);
  EXPECT_FALSE(s.bestPreferredFound) << "SYMMETRIC was never offered so preferred must not be set";
}

TEST(WrapMicrotest, CandSearchRecord_OutOfWindowWithAllMaskFillsNeither) {
  // inWindow=false + preferred=ALL: the (preferred != ALL || inWindow) guard
  // blocks preferred, and the inWindow guard blocks fallback -- neither slot fills.
  rcclCollDecision out{}, fb{};
  rcclCollDecision cand{}; cand.algo = NCCL_ALGO_TREE; cand.nMaxChannels = 4;
  rcclCandSearch s{RCCL_BACKEND_ALL, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_CE, cand, /*inWindow=*/false);
  EXPECT_FALSE(s.bestFallbackFound)  << "out-of-window candidate must not fill fallback";
  EXPECT_FALSE(s.bestPreferredFound) << "out-of-window candidate must not fill preferred when preferred=ALL";
}

TEST(WrapMicrotest, CandSearchRecord_OutOfWindowWithExplicitMaskSetsPreferred) {
  // inWindow=false + explicit preferred mask: preferred fires (explicit policy
  // beats the window guard) but fallback does not (inWindow still gates it).
  rcclCollDecision out{}, fb{};
  rcclCollDecision cand{}; cand.algo = NCCL_ALGO_RING; cand.nMaxChannels = 6;
  rcclCandSearch s{RCCL_BACKEND_DDA, &out, fb, false, false};
  rcclCandSearchRecord(s, RCCL_BACKEND_DDA, cand, /*inWindow=*/false);
  EXPECT_TRUE(s.bestPreferredFound)  << "explicit preferred mask must set preferred regardless of inWindow";
  EXPECT_EQ(NCCL_ALGO_RING, out.algo);
  EXPECT_FALSE(s.bestFallbackFound)  << "out-of-window candidate must not fill fallback";
}

// ===========================================================================
// rcclAllReducePreferredBackends -- rccl_wrap.cc.
//
// Unit tests for the flag->mask translation. Plain (non-isolated) microtests;
// g_loadParam controls RCCL_PARAM values. MakeSelectComm() gives a zeroed
// comm with default CTAPolicy (NCCL_CTA_POLICY_DEFAULT = 0).
// ===========================================================================

TEST(WrapMicrotest, AllReducePreferredBackends_DefaultReturnsAll) {
  ncclComm* comm = MakeSelectComm();
  EXPECT_EQ(RCCL_BACKEND_ALL, rcclAllReducePreferredBackends(comm));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, AllReducePreferredBackends_CTAPolicyZeroReturnsCe) {
  ncclComm* comm = MakeSelectComm();
  comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
  EXPECT_EQ(rcclBackendMask_t(RCCL_BACKEND_CE),
            rcclAllReducePreferredBackends(comm));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, AllReducePreferredBackends_ForceSymmetricReturnsSymmetric) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_FORCE_SYMMETRIC", int64_t(1)));
  ncclComm* comm = MakeSelectComm();
  EXPECT_EQ(RCCL_BACKEND_SYMMETRIC, rcclAllReducePreferredBackends(comm));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, AllReducePreferredBackends_ForceDdaReturnsDda) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_FORCE_DDA", int64_t(1)));
  ncclComm* comm = MakeSelectComm();
  EXPECT_EQ(RCCL_BACKEND_DDA, rcclAllReducePreferredBackends(comm));
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, AllReducePreferredBackends_ForceSymmetricTakesPriorityOverCTAZero) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_FORCE_SYMMETRIC", int64_t(1)));
  ncclComm* comm = MakeSelectComm();
  comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
  EXPECT_EQ(RCCL_BACKEND_SYMMETRIC, rcclAllReducePreferredBackends(comm))
      << "FORCE_SYMMETRIC check precedes CTAPolicy_ZERO check";
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, AllReducePreferredBackends_ForceDdaTakesPriorityOverCTAZero) {
  ScopedHook loadParam(g_loadParam, ForceParam("RCCL_FORCE_DDA", int64_t(1)));
  ncclComm* comm = MakeSelectComm();
  comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
  EXPECT_EQ(RCCL_BACKEND_DDA, rcclAllReducePreferredBackends(comm))
      << "FORCE_DDA check precedes CTAPolicy_ZERO check";
  DeleteCommWithArch(comm);
}


namespace {
int SelectAllReduceDdaAlgo(ncclComm* comm, size_t bytes) {
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, bytes / sizeof(float), ncclFloat32, ncclSum,
                                              /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                              &decision));
  return decision.algo;
}

template <typename F>
struct HookSig;
template <typename Sig>
struct HookSig<std::function<Sig>> {
  using type = Sig;
};
template <typename Slot>
using HookFor = ScopedHook<typename HookSig<Slot>::type>;

// AllReduce DDA path taken and its LL tier eligible; ArVmmEligible adds the VMM tier.
struct ArDdaHooks {
  HookFor<decltype(g_allReduceShouldTakeDdaPath)> shouldTakeDda{
      g_allReduceShouldTakeDdaPath, [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; }};
  HookFor<decltype(g_allReduceDdaFabricLLEligible)> llEligible{
      g_allReduceDdaFabricLLEligible, [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; }};
};
struct ArVmmEligible {
  HookFor<decltype(g_allReduceDdaFabricEligible)> vmmEligible{
      g_allReduceDdaFabricEligible, [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; }};
};
ncclComm* MakeArDdaComm(int nRanks) {
  ncclComm* comm = MakeCommWithArch("gfx1250");
  comm->nRanks = nRanks;
  comm->archThresholds = Gfx1250Table();
  return comm;
}

// Registered AllReduce (gfx1250 unless `arch` says otherwise) with symk withdrawn by symMaxR2: CE-registered runs
// eager, Ring in capture. DDA tiers take sums only, as in production.
class RegisteredAr {
 public:
  explicit RegisteredAr(int nRanks, const char* arch = "gfx1250") {
    table_ = MakeCeVsSymkTable();
    table_.symMaxR2[ncclFuncAllReduce] = 0;
    table_.symMaxR2Graph[ncclFuncAllReduce] = 0;
    table_.symMinR2[ncclFuncAllReduce] = 8 * kMiB;
    table_.ddaLL128Max[ncclFuncAllReduce] = 256 * kMiB;
    table_.ddaLLMax[ncclFuncAllReduce] = 32 * kMiB;
    table_.ddaVmmMaxGraph[ncclFuncAllReduce] = 64 * kMiB;
    table_.ddaArRegCaptureMinBytes = 32 * kMiB;
    table_.ddaArRegCapturePerRankBytes = 2 * kMiB;
    table_.ddaArRegEagerMinShardBytes = 512 * kKiB;
    table_.ddaArRegEagerMaxShardBytes = 1 * kMiB;
    g_ceImplemented = true;
    comm_ = MakeCommWithArch(arch);
    comm_->WarpSize = 32;
    comm_->archThresholds = &table_;
    comm_->symmetricSupport = 1;
    SetRanks(nRanks);
  }
  ~RegisteredAr() {
    g_ceImplemented = false;
    comm_->nRanks = 1;
    comm_->rankToNode = nullptr;
    DeleteCommWithArch(comm_);
  }

  // The CE 2-shot gate sizes the LSA team from rankToNode: all ranks on one node.
  void SetRanks(int nRanks) {
    comm_->nRanks = nRanks;
    rankToNode_.assign(nRanks, 0);
    comm_->rankToNode = rankToNode_.data();
  }

  rcclCollDecision Select(size_t bytes, bool capturing, bool query = true, ncclRedOp_t op = ncclSum,
                          ncclDataType_t dtype = ncclFloat32) {
    capturing_ = capturing;
    rcclCollDecision decision{};
    EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm_, nullptr, nullptr, bytes / ncclTypeSize(dtype), dtype, op,
                                                /*stream=*/nullptr, query, /*graphCapturingHint=*/capturing,
                                                &decision));
    return decision;
  }

  ncclComm* comm_;
  rcclArchThresholds table_;
  std::vector<int> rankToNode_;
  // A capped reporter fake: records the cap and reports `fixed` blocks, at most cap.blocks.
  DdaCappedBlocksHook CappedReport(uint32_t fixed) {
    return [this, fixed](ncclComm*, size_t, ncclDataType_t, rcclDdaLaunchCap cap) {
      reportedCap_ = cap;
      return cap.blocks > 0 ? std::min(fixed, cap.blocks) : fixed;
    };
  }

  // Expects the choice the re-route leaves alone: `algo` with no grid cap.
  void ExpectUnchanged(size_t bytes, bool capturing, int algo, const char* why = "", bool query = true) {
    SCOPED_TRACE(testing::Message() << why << " bytes=" << bytes << " capturing=" << capturing << " query=" << query);
    const rcclCollDecision d = Select(bytes, capturing, query);
    EXPECT_EQ(algo, d.algo);
    EXPECT_EQ(0u, d.ddaCap.blocks);
    EXPECT_EQ(0u, d.ddaCap.threads);
  }

  bool capturing_ = false;
  bool symkRequested_ = true;
  bool ceAvailable_ = true;
  bool llEligible_ = false;
  bool ll128Eligible_ = true;
  bool vmmEligible_ = false;
  bool mustEnqueue_ = false;
  int ringAlgo_ = NCCL_ALGO_RING;
  int ringChannels_ = 96;
  int ringWarps_ = 8;
  std::vector<size_t> ceChunkElems_;
  rcclDdaLaunchCap reportedCap_{};

  HookFor<decltype(g_isSymmetricKernelRequested)> symRequested_{
      g_isSymmetricKernelRequested,
      [this](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*, bool) {
        return symkRequested_;
      }};
  HookFor<decltype(g_symkAvailable)> symkAvailable_{
      g_symkAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; }};
  HookFor<decltype(g_tuningCompute)> tuningCompute_{
      g_tuningCompute, SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, /*maxChannels=*/6)};
  HookFor<decltype(g_ceAvailable)> ceAvailableHook_{
      g_ceAvailable, [this](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
                            struct ncclDevrWindow*, struct ncclDevrWindow*) { return ceAvailable_; }};
  HookFor<decltype(g_ceLocalReduceBlocks)> ceBlocks_{g_ceLocalReduceBlocks, [this](ncclDataType_t, size_t chunkElems) {
                                                        ceChunkElems_.push_back(chunkElems);
                                                        return 46;
                                                      }};
  HookFor<decltype(g_collectiveMustUseEnqueuePath)> enqueuePath_{g_collectiveMustUseEnqueuePath, [this](ncclComm* c) {
                                                                   EXPECT_EQ(comm_, c);
                                                                   return mustEnqueue_;
                                                                 }};
  HookFor<decltype(g_allReduceShouldTakeDdaPath)> shouldTakeDda_{
      g_allReduceShouldTakeDdaPath,
      [](const struct ncclComm*, size_t, ncclDataType_t, bool symEligible, bool) { return !symEligible; }};
  HookFor<decltype(g_allReduceDdaFabricLL128Eligible)> ll128EligibleHook_{
      g_allReduceDdaFabricLL128Eligible,
      [this](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t op) {
        return ll128Eligible_ && op == ncclSum;
      }};
  HookFor<decltype(g_allReduceDdaFabricLLEligible)> llEligibleHook_{
      g_allReduceDdaFabricLLEligible,
      [this](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t op) {
        return llEligible_ && op == ncclSum;
      }};
  HookFor<decltype(g_allReduceDdaFabricEligible)> vmmEligibleHook_{
      g_allReduceDdaFabricEligible,
      [this](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t op) {
        return vmmEligible_ && op == ncclSum;
      }};
  HookFor<decltype(g_allReduceDdaFabricLL128Blocks)> ll128Blocks_{g_allReduceDdaFabricLL128Blocks, CappedReport(114u)};
  HookFor<decltype(g_allReduceDdaFabricLLBlocks)> llBlocks_{g_allReduceDdaFabricLLBlocks, CappedReport(113u)};
  HookFor<decltype(g_allReduceDdaFabricBlocks)> vmmBlocks_{g_allReduceDdaFabricBlocks, CappedReport(112u)};
  HookFor<decltype(g_getAlgoInfo)> ringInfo_{
      g_getAlgoInfo, [this](struct ncclComm* comm, struct ncclTaskColl* task, int, int, int, ncclSimInfo_t*) {
        // A penalized FP8 ring (factor > 1) loses to Tree, as in the real planner.
        const float fp8Factor = rcclFp8RingCostFactor(task->datatype, task->func, comm->nRanks, comm->nNodes,
                                                      rcclDdaLL128Threshold(comm, ncclFuncAllReduce), comm->archName);
        task->algorithm = fp8Factor > 1.0f ? NCCL_ALGO_TREE : ringAlgo_;
        task->protocol = NCCL_PROTO_LL128;
        task->nMaxChannels = ringChannels_;
        task->nWarps = ringWarps_;
        return ncclSuccess;
      }};
  HookFor<decltype(g_cudaGetCapturingGraph)> graphProbe_{
      g_cudaGetCapturingGraph, [this](struct ncclCudaGraph* graph, hipStream_t, int mode) {
        *graph = ncclCudaGraphNone(mode);
#if ROCM_VERSION >= 60100
        graph->graphId = capturing_ ? 1 : graph->graphId;
#endif
        return ncclSuccess;
      }};
};
}  // namespace

// Eager calls CE-registered would run take the DDA LL128 two-shot for 512K..1M shards, within CE's blocks and threads.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredEagerShardsTakeLL128WithinCeGrid) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredEagerShardsTakeLL128WithinCeGrid",
      []() {
        RegisteredAr ar(8);
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        for (bool query : {true, false}) {
          SCOPED_TRACE(query ? "query" : "live: stream probe and CE latch tick");
          ar.ceChunkElems_.clear();
          const rcclCollDecision on = ar.Select(8 * kMiB, /*capturing=*/false, query);
          EXPECT_FALSE(on.ceCapturing);
          EXPECT_EQ(ll128, on.algo) << "1M shards at symMinR2";
          EXPECT_EQ(std::vector<size_t>{kMiB / sizeof(float)}, ar.ceChunkElems_) << "CE reduces one shard per launch";
          EXPECT_EQ(46u, on.ddaCap.blocks);
          EXPECT_EQ(256u, on.ddaCap.threads) << "the CE reduce kernel's block";
          EXPECT_EQ(46u, ar.reportedCap_.blocks) << "the reporter sizes the capped grid";
          EXPECT_EQ(46u, on.nMaxChannels);
        }
        EXPECT_EQ(ceReg, ar.Select(16 * kMiB, false).algo) << "2M shards";
        const rcclCollDecision below = ar.Select(4 * kMiB, false);
        EXPECT_EQ(ll128, below.algo) << "below symMinR2 DDA already runs, uncapped";
        EXPECT_EQ(0u, below.ddaCap.blocks);
        EXPECT_EQ(0u, below.ddaCap.threads);
        ar.SetRanks(16);
        EXPECT_EQ(ll128, ar.Select(8 * kMiB, false).algo) << "512K shards";
        EXPECT_EQ(ll128, ar.Select(16 * kMiB, false).algo) << "1M shards";
        EXPECT_EQ(ceReg, ar.Select(32 * kMiB, false).algo) << "2M shards";
        ar.SetRanks(2);
        EXPECT_EQ(ceReg, ar.Select(16 * kMiB, false).algo) << "two ranks, 8M shards";
        ar.SetRanks(32);
        EXPECT_EQ(ll128, ar.Select(32 * kMiB, false).algo) << "1M shards";
        EXPECT_EQ(ceReg, ar.Select(64 * kMiB, false).algo) << "2M shards";
      });
}

// The eager re-route replaces only a CE-registered that runs, in window, with LL128 on and eligible, launched directly.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredEagerKeepsEveryOtherChoice) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredEagerKeepsEveryOtherChoice",
      []() {
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        RegisteredAr ar(8);
        ar.ceAvailable_ = false;
        ar.ExpectUnchanged(8 * kMiB, false, NCCL_ALGO_RING, "CE unavailable for the buffers");
        ar.ceAvailable_ = true;
        ar.comm_->ceColl.graphModeSeen = true;
        ar.ExpectUnchanged(8 * kMiB, false, NCCL_ALGO_RING, "a captured graph holds the CE latch");
        ar.comm_->ceColl.graphModeSeen = false;
        ar.table_.ceRegMax[ncclFuncAllReduce] = 4 * kMiB;
        ar.ExpectUnchanged(8 * kMiB, false, NCCL_ALGO_RING, "CE-registered outside its window does not run");
        ar.table_.ceRegMax[ncclFuncAllReduce] = kCeVsSymkRegCapBytes;
        ar.mustEnqueue_ = true;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "enqueue runs CE for a CE decision");
        ar.mustEnqueue_ = false;
        ar.ll128Eligible_ = false;
        ar.llEligible_ = true;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "LL eligible, LL128 not");
        ar.llEligible_ = false;
        ar.vmmEligible_ = true;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "VMM eligible, LL128 not");
        ar.ll128Eligible_ = true;
        ar.table_.ddaLL128Max[ncclFuncAllReduce] = 0;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "LL128 tier off");
      });
}

// A user-set RCCL_DDA_LL128_THRESHOLD bounds the eager re-route: past it CE-registered keeps the call.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredEagerStaysWithinUserLL128Cap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredEagerStaysWithinUserLL128Cap",
      []() {
        int64_t ll128Cap = 4 * kMiB;
        g_loadParam = [&ll128Cap](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0 ? ll128Cap : def;
        };
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        RegisteredAr ar(8);
        ar.ExpectUnchanged(8 * kMiB, /*capturing=*/false, ceReg, "1M shards past a 4M cap");
        ll128Cap = 8 * kMiB - 1;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "one byte past the cap");
        for (size_t cap : {8 * kMiB, 16 * kMiB}) {
          SCOPED_TRACE(testing::Message() << "cap=" << cap);
          ll128Cap = (int64_t)cap;
          const rcclCollDecision d = ar.Select(8 * kMiB, false);
          EXPECT_EQ(ll128, d.algo);
          EXPECT_EQ(46u, d.ddaCap.blocks) << "CE's reduce blocks";
          EXPECT_EQ(256u, d.ddaCap.threads);
        }
        ar.SetRanks(16);
        ll128Cap = 8 * kMiB;
        EXPECT_EQ(ll128, ar.Select(8 * kMiB, false).algo) << "512K shards at the cap";
        ar.ExpectUnchanged(16 * kMiB, false, ceReg, "1M shards past the cap");
      });
}

// In graph capture Ring runs instead; DDA takes registered calls up to max(32M, n x 2M), within Ring's grid.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredCaptureTakesDdaWithinRingGrid) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredCaptureTakesDdaWithinRingGrid",
      []() {
        RegisteredAr ar(8);
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        for (bool query : {false, true}) {
          SCOPED_TRACE(query ? "query" : "live: stream probe");
          const rcclCollDecision d = ar.Select(16 * kMiB, /*capturing=*/true, query);
          EXPECT_EQ(query ? 2 : 1, ar.ringInfo_.calls.load()) << "Ring is planned once per call, for the cap";
          EXPECT_TRUE(d.ceCapturing);
          EXPECT_EQ(ll128, d.algo);
          EXPECT_EQ(96u, d.ddaCap.blocks) << "Ring's channels";
          EXPECT_EQ(256u, d.ddaCap.threads) << "Ring's single-node block";
          EXPECT_EQ(96u, d.nMaxChannels);
        }
        EXPECT_EQ(ll128, ar.Select(32 * kMiB, true).algo);
        EXPECT_EQ(NCCL_ALGO_RING, ar.Select(64 * kMiB, true).algo);
        ar.SetRanks(32);
        EXPECT_EQ(ll128, ar.Select(64 * kMiB, true).algo);
        EXPECT_EQ(NCCL_ALGO_RING, ar.Select(128 * kMiB, true).algo);
      });
}

// In capture every DDA tier and its reporter carry Ring's grid; threads are Ring's block width (nWarps x WarpSize).
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredCaptureCapsEveryDdaTierAtRingsGrid) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredCaptureCapsEveryDdaTierAtRingsGrid",
      []() {
        RegisteredAr ar(8);
        ar.ll128Eligible_ = false;
        ar.llEligible_ = true;
        rcclCollDecision d = ar.Select(16 * kMiB, /*capturing=*/true);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, d.algo);
        EXPECT_EQ(96u, d.ddaCap.blocks);
        EXPECT_EQ(256u, d.ddaCap.threads);
        EXPECT_EQ(96u, ar.reportedCap_.blocks) << "the LL reporter sizes the capped grid";
        EXPECT_EQ(256u, ar.reportedCap_.threads);
        EXPECT_EQ(96u, d.nMaxChannels);
        ar.llEligible_ = false;
        ar.vmmEligible_ = true;
        ar.ringWarps_ = 4;
        d = ar.Select(16 * kMiB, true);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, d.algo);
        EXPECT_EQ(96u, d.ddaCap.blocks);
        EXPECT_EQ(128u, d.ddaCap.threads) << "Ring at 4 warps of 32";
        EXPECT_EQ(96u, ar.reportedCap_.blocks) << "the VMM reporter sizes the capped grid";
        EXPECT_EQ(128u, ar.reportedCap_.threads);
        EXPECT_EQ(96u, d.nMaxChannels);
        ar.ringWarps_ = 1;
        EXPECT_EQ(96u, ar.Select(16 * kMiB, true).ddaCap.threads) << "Ring blocks hold at least 3 warps";
      });
}

// Every call outside the re-route keeps its choice and no grid cap: other arches (CE AllReduce and DDA IPC on),
// a symk that runs, and unregistered buffers (which already run on uncapped DDA from symMinR2 up).
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredRerouteLeavesOtherCallsUnchanged) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredRerouteLeavesOtherCallsUnchanged",
      []() {
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0 ? 1 : def;
        };
        ScopedHook ipcEligible(g_allReduceDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        for (const char* arch : {"gfx942", "gfx950"}) {
          SCOPED_TRACE(arch);
          RegisteredAr ar(8, arch);
          ar.ExpectUnchanged(8 * kMiB, /*capturing=*/false, (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED);
          ar.ExpectUnchanged(16 * kMiB, /*capturing=*/true, NCCL_ALGO_RING);
        }
        {
          SCOPED_TRACE("symk runs");
          RegisteredAr ar(8);
          ar.table_.symMaxR2[ncclFuncAllReduce] = kThreshUnlimited;
          ar.table_.symMaxR2Graph[ncclFuncAllReduce] = kThreshUnlimited;
          ar.ExpectUnchanged(8 * kMiB, /*capturing=*/false, (int)rcclAddonAlgos_t::RCCL_SYMMETRIC);
          ar.ExpectUnchanged(16 * kMiB, /*capturing=*/true, (int)rcclAddonAlgos_t::RCCL_SYMMETRIC);
        }
        {
          SCOPED_TRACE("unregistered");
          RegisteredAr ar(8);
          ar.symkRequested_ = false;
          ar.ExpectUnchanged(8 * kMiB, /*capturing=*/false, ll128);
          ar.ExpectUnchanged(16 * kMiB, /*capturing=*/true, ll128);
        }
      });
}

// The hierarchical AllReduce window applies only where the hierarchical kernel runs.
TEST(WrapMicrotestIsolated, SelectAllReduce_HierWindowOnlyWhereHierRuns) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_HierWindowOnlyWhereHierRuns",
      []() {
        const int symk = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;
        RegisteredAr ar(8);
        ar.table_.arHierSymMinR2 = 8 * kMiB;
        ar.table_.arHierSymMinR2MultiNode = 2 * kMiB;
        ar.table_.arHierSymMaxR2 = kThreshUnlimited;
        auto picksSymk = [&ar](size_t bytes, bool capturing = false, ncclDataType_t dtype = ncclFloat32) {
          return ar.Select(bytes, capturing, /*query=*/true, ncclSum, dtype).algo == symk;
        };
        EXPECT_FALSE(picksSymk(64 * kMiB)) << "no hierarchical kernel: symMaxR2 withdraws symk";

        ScopedHook hier(g_symkHierGroups, [](struct ncclComm*) { return 4; });
        EXPECT_FALSE(picksSymk(8 * kMiB - 64)) << "below the single-host floor";
        EXPECT_TRUE(picksSymk(8 * kMiB));
        EXPECT_TRUE(picksSymk(1024 * kMiB));
        EXPECT_TRUE(picksSymk(1024 * kMiB, /*capturing=*/true)) << "under capture";
        EXPECT_TRUE(picksSymk(64 * kMiB, false, ncclBfloat16));
        EXPECT_FALSE(picksSymk(64 * kMiB, false, ncclFloat16)) << "a type the hierarchical kernel lacks";

        ar.comm_->topo->nHosts = 2;
        EXPECT_FALSE(picksSymk(2 * kMiB - 64)) << "below the multi-host floor";
        EXPECT_TRUE(picksSymk(2 * kMiB)) << "multi-host";
        EXPECT_TRUE(picksSymk(2 * kMiB, /*capturing=*/true)) << "multi-host, under capture";
        ar.table_.arHierSymMinR2MultiNode = 0;
        EXPECT_FALSE(picksSymk(4 * kMiB)) << "unset keeps arHierSymMinR2";
        ar.table_.arHierSymMinR2MultiNode = 2 * kMiB;

        g_loadParam = ForceParam("RCCL_SYM_K_MIN_BYTES", 16 * kMiB);
        EXPECT_FALSE(picksSymk(8 * kMiB)) << "RCCL_SYM_K_MIN_BYTES wins";
        g_loadParam = ForceParam("RCCL_SYM_K_MAX_BYTES", 32 * kMiB);
        EXPECT_FALSE(picksSymk(64 * kMiB)) << "RCCL_SYM_K_MAX_BYTES wins";
      });
}

// The CE cap counts CE's reduce launch on the chunk ncclCeAllReduce picks, smaller than the shard when the staging
// slot is (a resolved staging size, or before ncclCeInit, RCCL_CE_AR_STAGING_BYTES).
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredEagerCeCapFollowsCeChunk) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredEagerCeCapFollowsCeChunk",
      []() {
        int64_t stagingParam = -1;
        g_loadParam = [&stagingParam](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_CE_AR_STAGING_BYTES") == 0 ? stagingParam : def;
        };
        RegisteredAr ar(8);
        constexpr size_t kShardElems = kMiB / sizeof(float);
        constexpr size_t kSlotElems = 512 * 1024 / sizeof(float);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, ar.Select(8 * kMiB, false).algo);
        EXPECT_EQ(std::vector<size_t>{kShardElems}, ar.ceChunkElems_) << "the default staging holds the shard";
        ar.ceChunkElems_.clear();
        ar.comm_->ceColl.ceArStagingBytes = 4 * kMiB;
        ar.Select(8 * kMiB, false);
        EXPECT_EQ(std::vector<size_t>{kSlotElems}, ar.ceChunkElems_) << "a 512K slot";
        ar.ceChunkElems_.clear();
        ar.comm_->ceColl.ceArStagingBytes = 0;
        stagingParam = 4 * kMiB;
        ar.Select(8 * kMiB, false);
        EXPECT_EQ(std::vector<size_t>{kSlotElems}, ar.ceChunkElems_) << "the env var ncclCeInit will apply";
      });
}

// Capture re-routes only where the planner runs Ring (fp8 too); the cap is Ring's packed channels and
// max(nWarps, 3) warps.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredCaptureCapFollowsThePlannedKernel) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredCaptureCapFollowsThePlannedKernel",
      []() {
        RegisteredAr ar(8);
        ar.ringAlgo_ = NCCL_ALGO_TREE;
        ar.ringChannels_ = 40;
        ar.ringWarps_ = 6;
        ar.ExpectUnchanged(16 * kMiB, /*capturing=*/true, NCCL_ALGO_TREE, "planner picks Tree");
        ar.ringAlgo_ = NCCL_ALGO_RING;
        rcclCollDecision d = ar.Select(16 * kMiB, /*capturing=*/true);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, d.algo);
        EXPECT_EQ(40u, d.ddaCap.blocks);
        EXPECT_EQ(192u, d.ddaCap.threads) << "6 warps of 32";
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t, size_t, ncclDataType_t, int, int) { return 24; });
        d = ar.Select(16 * kMiB, true);
        EXPECT_EQ(24u, d.ddaCap.blocks) << "the channels the packed plan launches";
        EXPECT_EQ(24u, d.nMaxChannels);
        ar.SetRanks(16);
        d = ar.Select(16 * kMiB, true, true, ncclSum, ncclFloat8e4m3);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, d.algo) << "fp8 re-routes like float32";
        EXPECT_EQ(24u, d.ddaCap.blocks);
      });
}

// Check-mode, suspended and revoked comms divert to enqueue, which plans Ring itself, so capture keeps Ring for them.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredCaptureKeepsRingOnEnqueueComms) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredCaptureKeepsRingOnEnqueueComms",
      []() {
        RegisteredAr ar(8);
        ar.mustEnqueue_ = true;
        for (bool query : {true, false}) {
          SCOPED_TRACE(query ? "query" : "live: stream probe");
          const rcclCollDecision d = ar.Select(16 * kMiB, /*capturing=*/true, query);
          EXPECT_EQ(NCCL_ALGO_RING, d.algo);
          if (query) {
            EXPECT_EQ(NCCL_PROTO_LL128, d.protocol) << "the planner's Ring";
          }
          EXPECT_EQ(0u, d.ddaCap.blocks);
          EXPECT_EQ(0u, d.ddaCap.threads);
          EXPECT_EQ(0u, ar.reportedCap_.blocks) << "no DDA reporter ran";
          EXPECT_EQ(0u, ar.reportedCap_.threads);
        }
        ar.mustEnqueue_ = false;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, ar.Select(16 * kMiB, true).algo) << "a ready comm";
      });
}

// CTA_POLICY_ZERO prefers CE: eager keeps CE-registered; capture falls back, with the warning, to DDA in Ring's grid.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredRerouteUnderZeroPolicy) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredRerouteUnderZeroPolicy",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_WARN, NCCL_ALL);
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        RegisteredAr ar(8);
        ar.comm_->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        std::string log = RcclUnitTesting::CaptureLog([&]() {
          for (bool query : {true, false}) {
            ar.SetRanks(8);
            ar.ExpectUnchanged(8 * kMiB, /*capturing=*/false, ceReg, "1M shards", query);
            ar.SetRanks(16);
            ar.ExpectUnchanged(16 * kMiB, false, ceReg, "1M shards", query);
          }
        });
        EXPECT_FALSE(RcclUnitTesting::LogHas(log, "preferred backend")) << "CE-registered is the preferred backend";
        ar.SetRanks(8);
        for (bool query : {true, false}) {
          SCOPED_TRACE(query ? "query" : "live: stream probe");
          rcclCollDecision d{};
          log = RcclUnitTesting::CaptureLog([&]() { d = ar.Select(16 * kMiB, /*capturing=*/true, query); });
          EXPECT_EQ(ll128, d.algo) << "CE cannot run in capture, so the first in-window candidate runs";
          EXPECT_EQ(NCCL_PROTO_LL128, d.protocol);
          EXPECT_EQ(96u, d.nMaxChannels) << "the reporter sizes Ring's grid";
          EXPECT_EQ(96u, d.ddaCap.blocks) << "Ring's channels";
          EXPECT_EQ(256u, d.ddaCap.threads) << "Ring's block width";
          EXPECT_TRUE(RcclUnitTesting::LogHas(log, "preferred backend")) << "the fallback warning fires";
        }
      });
}

// Below symMinR2 symk is not withdrawn, so a captured registered sum already runs on DDA, with no Ring cap.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredCaptureBelowSymMinKeepsUncappedDda) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredCaptureBelowSymMinKeepsUncappedDda",
      []() {
        RegisteredAr ar(8);
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        for (bool query : {true, false}) {
          SCOPED_TRACE(query ? "query" : "live: stream probe");
          for (size_t bytes : {4 * kMiB, 8 * kMiB - sizeof(float)}) {
            SCOPED_TRACE(testing::Message() << "bytes=" << bytes);
            ar.ringInfo_.calls = 0;
            ar.reportedCap_ = {};
            const rcclCollDecision d = ar.Select(bytes, /*capturing=*/true, query);
            EXPECT_TRUE(d.ceCapturing);
            EXPECT_EQ(ll128, d.algo);
            EXPECT_EQ(0u, d.ddaCap.blocks);
            EXPECT_EQ(0u, d.ddaCap.threads);
            EXPECT_EQ(114u, d.nMaxChannels) << "the LL128 reporter's own grid";
            EXPECT_EQ(0u, ar.reportedCap_.blocks);
            EXPECT_EQ(0, ar.ringInfo_.calls.load()) << "Ring is not planned for a cap";
          }
          const rcclCollDecision atMin = ar.Select(8 * kMiB, true, query);
          EXPECT_EQ(ll128, atMin.algo);
          EXPECT_EQ(96u, atMin.ddaCap.blocks) << "from symMinR2 up the re-route caps at Ring's grid";
        }
      });
}

// In capture DDA LL takes registered sums up to its cap (32M here), LL128 just past it; both within Ring's grid.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredCaptureTierFollowsTheLLCap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredCaptureTierFollowsTheLLCap",
      []() {
        RegisteredAr ar(32);  // The capture bound max(32M, 32 x 2M) = 64M lies past the 32M LL cap.
        ar.llEligible_ = true;
        const int ll = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL;
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        for (bool query : {true, false}) {
          SCOPED_TRACE(query ? "query" : "live: stream probe");
          for (size_t bytes : {32 * kMiB, 32 * kMiB + sizeof(float)}) {
            SCOPED_TRACE(testing::Message() << "bytes=" << bytes);
            ar.reportedCap_ = {};
            const rcclCollDecision d = ar.Select(bytes, /*capturing=*/true, query);
            EXPECT_EQ(bytes <= 32 * kMiB ? ll : ll128, d.algo);
            EXPECT_EQ(96u, d.ddaCap.blocks) << "Ring's channels";
            EXPECT_EQ(256u, d.ddaCap.threads) << "Ring's single-node block";
            EXPECT_EQ(96u, ar.reportedCap_.blocks) << "the chosen tier's reporter sizes the capped grid";
            EXPECT_EQ(96u, d.nMaxChannels);
          }
        }
      });
}

// A user-set NCCL_ALGO skips every RCCL backend, so registered sums reach the planner with no re-route and no cap.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredNcclAlgoEnvKeepsThePlannersChoice) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredNcclAlgoEnvKeepsThePlannersChoice",
      []() {
        SetMicroEnv("NCCL_ALGO", "Ring");
        RegisteredAr ar(8);
        for (bool query : {true, false}) {
          for (bool capturing : {false, true}) {
            SCOPED_TRACE(testing::Message() << "query=" << query << " capturing=" << capturing);
            ar.ceChunkElems_.clear();
            const rcclCollDecision d = ar.Select(capturing ? 16 * kMiB : 8 * kMiB, capturing, query);
            EXPECT_EQ(NCCL_ALGO_RING, d.algo);
            EXPECT_EQ(query ? NCCL_PROTO_LL128 : NCCL_PROTO_SIMPLE, d.protocol) << "live: enqueue plans it";
            EXPECT_EQ(query ? 96u : 0u, d.nMaxChannels);
            EXPECT_EQ(0u, d.ddaCap.blocks);
            EXPECT_EQ(0u, d.ddaCap.threads);
            EXPECT_TRUE(ar.ceChunkElems_.empty()) << "no CE cap is sized";
          }
        }
      });
}

// Only a sum requests symk, so another op is never re-routed: eager keeps CE-registered, capture keeps Ring.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredNonSumKeepsCeAndRing) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredNonSumKeepsCeAndRing",
      []() {
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        for (ncclRedOp_t op : {ncclProd, ncclMax}) {
          RegisteredAr ar(8);  // Fresh per op: a live capture latches CE off for later eager calls.
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, ar.Select(8 * kMiB, false).algo) << "a sum re-routes";
          for (bool query : {true, false}) {
            SCOPED_TRACE(testing::Message() << "op=" << (int)op << " query=" << query);
            ar.ceChunkElems_.clear();
            rcclCollDecision d = ar.Select(8 * kMiB, /*capturing=*/false, query, op);
            EXPECT_EQ(ceReg, d.algo);
            EXPECT_EQ(46u, d.nMaxChannels) << "CE's reduce blocks";
            EXPECT_EQ(0u, d.ddaCap.blocks);
            EXPECT_EQ(0u, d.ddaCap.threads);
            EXPECT_EQ(std::vector<size_t>{kMiB / sizeof(float)}, ar.ceChunkElems_) << "only CE's own launch is sized";
            ar.ringInfo_.calls = 0;
            d = ar.Select(16 * kMiB, /*capturing=*/true, query, op);
            EXPECT_EQ(NCCL_ALGO_RING, d.algo);
            EXPECT_EQ(0u, d.ddaCap.blocks);
            EXPECT_EQ(0u, d.ddaCap.threads);
            EXPECT_EQ(query ? 1 : 0, ar.ringInfo_.calls.load()) << "Ring is planned only for the report, not for a cap";
          }
        }
      });
}

// Eager shard band 512K..1M of a whole per-rank shard; capture keeps DDA up to max(32M, n x 2M); no table, neither.
TEST(WrapMicrotest, DdaArRegisteredWindowBounds) {
  ncclComm* comm = MakeCommWithArch("gfx1250");
  comm->nRanks = 8;
  EXPECT_EQ(0u, rcclDdaArRegCaptureMaxBytes(comm)) << "this binary's rcclGetArchThresholds has no table";
  EXPECT_FALSE(rcclDdaArRegEagerShardFits(comm, 8 * kMiB));
  comm->archThresholds = Gfx1250Table();
  EXPECT_TRUE(rcclDdaArRegEagerShardFits(comm, 4 * kMiB));
  EXPECT_FALSE(rcclDdaArRegEagerShardFits(comm, 4 * kMiB - 8));
  EXPECT_TRUE(rcclDdaArRegEagerShardFits(comm, 8 * kMiB));
  EXPECT_FALSE(rcclDdaArRegEagerShardFits(comm, 8 * kMiB + 8));
  EXPECT_FALSE(rcclDdaArRegEagerShardFits(comm, 8 * kMiB - 4)) << "its floor shard is in the band, but not whole";
  EXPECT_FALSE(rcclDdaArRegEagerShardFits(nullptr, 16 * kMiB));
  EXPECT_EQ(32 * kMiB, rcclDdaArRegCaptureMaxBytes(comm));
  comm->nRanks = 32;
  EXPECT_EQ(64 * kMiB, rcclDdaArRegCaptureMaxBytes(comm));
  DeleteCommWithArch(comm);
}

// ===========================================================================
// rcclSelectAllReduce -- preferred-backend mask integration tests.
//
// Drive rcclCandSearch / rcclAllReducePreferredBackends end-to-end: force
// flags control which mask is returned; the scan selects the preferred
// backend when eligible, or warns and falls back otherwise.
//
// All use WrapMicrotestIsolated because RCCL_PARAM statics are process-global.
// Fallback tests capture stderr to verify the WARN fires.
// ===========================================================================

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceSymmetricChoosesSymkWhenEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceSymmetricChoosesSymkWhenEligible",
      []() {
        // CE-registered (section 5) is a competing candidate: without the flag it
        // would win over symk (section 6). RCCL_FORCE_SYMMETRIC raises preferred
        // to RCCL_BACKEND_SYMMETRIC so symk wins as the preferred candidate.
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_FORCE_SYMMETRIC") == 0)      return 1;
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)         return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, /*maxChannels=*/4));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                      /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceSymmetricFallsBackWhenSymkIneligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceSymmetricFallsBackWhenSymkIneligible",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_WARN, NCCL_ALL);
        g_loadParam = ForceParam("RCCL_FORCE_SYMMETRIC", int64_t(1));
        // g_isSymmetricKernelRequested defaults false -> symk ineligible
        // g_ceAvailable defaults false -> CE ineligible -> plain-kernel fallback
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_RING;
          task->protocol  = NCCL_PROTO_SIMPLE;
          task->nMaxChannels = 1;
          return ncclSuccess;
        });
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t, size_t, ncclDataType_t, int, int) { return 1; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        std::string warn = RcclUnitTesting::CaptureLog([&]() {
          EXPECT_EQ(ncclSuccess,
                    rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                        /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision));
        });
        EXPECT_NE(std::string::npos, warn.find("preferred backend"))
            << "WARN must fire when preferred mask cannot be satisfied";
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo) << "plain-kernel fallback must be used";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceDdaChoosesDdaWhenEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceDdaChoosesDdaWhenEligible",
      []() {
        // CE 2-shot (section 3) is a competing candidate: without the flag it would
        // win over DDA (section 4). RCCL_FORCE_DDA raises preferred to
        // RCCL_BACKEND_DDA so DDA wins as the preferred candidate.
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_FORCE_DDA") == 0)            return 1;
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0)         return 1;
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0)   return 1;
          return def;
        };
        g_ceImplemented = true;
        ArDdaHooks hooks;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        comm->symmetricSupport = 1;
        // Query mode never dereferences ceARTmpBuf; a non-null sentinel is enough
        // to satisfy the selector's ceARTmpBuf != NULL gate for CE 2-shot.
        uint8_t stagingBuf[1];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        std::string warn = RcclUnitTesting::CaptureLog([&]() {
          EXPECT_EQ(ncclSuccess,
                    rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                        /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision));
        });
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, decision.algo);
        EXPECT_EQ(std::string::npos, warn.find("preferred backend"))
            << "no fallback warn expected when preferred is found";
        DeleteCommWithArch(comm);
      });
}


TEST(WrapMicrotestIsolated, SelectAllReduce_ForceDdaWithLLDisabledChoosesVmm) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceDdaWithLLDisabledChoosesVmm",
      []() {
        // RCCL_DDA_LL=0 makes arDdaLLMax=0 so the LL candidate block is skipped
        // even though LL is structurally eligible.  RCCL_FORCE_DDA=1 sets
        // preferred=RCCL_BACKEND_DDA, so VMM must win as the next DDA tier.
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_FORCE_DDA") == 0) return 1;
          if (std::strcmp(env, "RCCL_DDA_LL")  == 0)  return 0;
          return def;
        };
        ArDdaHooks hooks;
        // LL is eligible — proves arDdaLLMax > 0 guard, not eligibility, skips it.
        ArVmmEligible vmm;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                      /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, decision.algo)
            << "LL disabled via RCCL_DDA_LL=0 must not block VMM under FORCE_DDA";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_ForceDdaFallsBackWhenDdaIneligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_ForceDdaFallsBackWhenDdaIneligible",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_WARN, NCCL_ALL);
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_FORCE_DDA") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) return 1;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return INT64_MAX;
          return def;
        };
        // g_allReduceShouldTakeDdaPath defaults false -> DDA ineligible
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        std::string warn = RcclUnitTesting::CaptureLog([&]() {
          EXPECT_EQ(ncclSuccess,
                    rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                        /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision));
        });
        EXPECT_NE(std::string::npos, warn.find("preferred backend"))
            << "WARN must fire when FORCE_DDA preferred mask cannot be satisfied";
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo)
            << "CE_REGISTERED must be chosen as fallback";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_CTAPolicyZeroFallsBackWhenNoCeOrGinSdmaEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_CTAPolicyZeroFallsBackWhenNoCeOrGinSdmaEligible",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_WARN, NCCL_ALL);
        // CE disabled (RCCL_CE_ALLREDUCE not set, g_ceAvailable defaults false)
        // GIN_SDMA not reachable -> no preferred candidate -> warn + plain-kernel fallback
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_RING;
          task->protocol  = NCCL_PROTO_SIMPLE;
          task->nMaxChannels = 1;
          return ncclSuccess;
        });
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t, size_t, ncclDataType_t, int, int) { return 1; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        std::string warn = RcclUnitTesting::CaptureLog([&]() {
          EXPECT_EQ(ncclSuccess,
                    rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                        /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision));
        });
        EXPECT_NE(std::string::npos, warn.find("preferred backend"))
            << "WARN must fire when CTAPolicy_ZERO mask cannot be satisfied";
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo) << "plain-kernel fallback must be used";
        DeleteCommWithArch(comm);
      });
}

#if defined(ENABLE_ROCSHMEM_GIN)
// GIN is checked before symk. A true eligibility seam must win, and the CTA
// fake's channel count must be the one the decision publishes.
TEST(WrapMicrotestIsolated, SelectAllGather_GinSdmaPreemptsSymk) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_GinSdmaPreemptsSymk",
      []() {
        ScopedHook ginEligible(g_allGatherGinSdmaEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ScopedHook symRequested(g_isSymmetricKernelRequested,
                                [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*,
                                   bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_AG_GIN_SDMA, decision.algo);
        EXPECT_EQ(4, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}
#endif

// ===========================================================================
// rcclSelectAllGather -- rccl_wrap.cc:1031-1202. Same overall shape as
// rcclSelectAllReduce, different priority order: DDA -> Hierarchical -> CE
// (force-scratch + registered) -> symmetric (reported) -> Direct -> plain
// kernel. Isolated throughout for the same reason (rcclUseCeAr2Shot is not
// called here, but rcclUseAllGatherDirect's own disable-flag/threshold
// statics are reached via the Direct branch and the Hierarchical branch's
// sub-comm dispatch).
// ===========================================================================

TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricLLChosenOnGfx1250) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricLLChosenOnGfx1250",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(1));
        ScopedHook llEligible(g_allGatherDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, decision.algo);
        EXPECT_EQ(123u, decision.nMaxChannels);  // proves ncclAllGatherDdaFabricLLBlocks ran, not a sibling

        EXPECT_EQ(NCCL_PROTO_LL, decision.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricLL128ChosenWhenLLNotEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricLL128ChosenWhenLLNotEligible",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_DDA_LL128") == 0) return 1;
          if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook ll128Eligible(g_allGatherDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        // g_allGatherDdaFabricLLEligible left at its default (false).
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, decision.algo);
        EXPECT_EQ(124u, decision.nMaxChannels);  // proves ncclAllGatherDdaFabricLL128Blocks ran, not a sibling

        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricVmmChosenWhenNeitherLLNorLL128Eligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricVmmChosenWhenNeitherLLNorLL128Eligible",
      []() {
        ScopedHook vmmEligible(g_allGatherDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, decision.algo);
        EXPECT_EQ(122u, decision.nMaxChannels);  // proves ncclAllGatherDdaFabricBlocks ran, not a sibling

        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_ForceDdaWithLLDisabledChoosesVmm) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_ForceDdaWithLLDisabledChoosesVmm",
      []() {
        // RCCL_DDA_LL=0 makes agDdaLLMax=0 so the LL candidate block is skipped
        // even though LL is structurally eligible.  VMM must win as the next DDA tier.
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_DDA_LL") == 0) return 0;
          return def;
        };
        // LL is eligible — proves agDdaLLMax > 0 guard, not eligibility, skips it.
        ScopedHook llEligible(g_allGatherDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ScopedHook vmmEligible(g_allGatherDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, decision.algo)
            << "LL disabled via RCCL_DDA_LL=0 must not block VMM";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_DdaIpcChosenOnNonGfx1250Arch) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaIpcChosenOnNonGfx1250Arch",
      []() {
        ScopedHook ipcEligible(g_allGatherDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942"); // not gfx1250
        // rcclDdaEnabled is called directly here (unlike AllReduce's seam-gated path);
        // it needs nRanks >= 8 for gfx942.
        comm->nRanks = 8;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, decision.algo);
        EXPECT_EQ(121u, decision.nMaxChannels);  // proves ncclAllGatherDdaIpcBlocks ran, not a sibling

        DeleteCommWithArch(comm);
      });
}

// Proves `!symEligible` really gates DDA here: with DDA fully eligible
// (arch, rcclDdaEnabled via a large threshold default, and the IPC
// eligibility seam) AND symEligible true, DDA must NOT be chosen -- live
// mode (query=false), with nothing else set up, falls all the way to the
// plain-kernel placeholder, confirming DDA was skipped rather than merely
// reporting something else specific.
TEST(WrapMicrotestIsolated, SelectAllGather_DdaGatedOnNotSymEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaGatedOnNotSymEligible",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook ipcEligible(g_allGatherDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        // 9, not 8 or 1: >=8 so rcclDdaEnabled's own rank floor doesn't confound this test
        // (it would pass regardless of symEligible), but NOT a multiple of 8, so
        // rcclUseAllGatherDirect's rankMultiple check can't accidentally fire instead and
        // mask a broken symEligible gate behind a different, still-plausible-looking outcome.
        comm->nRanks = 9;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/false, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DDA_IPC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

namespace {
// Runs the AllGather selector on a gfx1250 TDM comm with the model picking modelPick.
rcclCollDecision Gfx1250AllGatherDecision(const rcclArchThresholds* table, size_t totalBytes,
                                          ncclSymkKernelId modelPick, bool spansTrays, bool graph) {
  ScopedHook tuningCompute(g_tuningCompute, SelectSymkTuning(ncclFuncAllGather, modelPick, /*maxChannels=*/64));
  ncclComm* comm = MakeGfx1250TdmComm(table, spansTrays);
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, totalBytes / comm->nRanks / sizeof(float),
                                             ncclFloat32, /*stream=*/nullptr, /*query=*/graph,
                                             /*graphCapturingHint=*/graph, &decision));
  DeleteCommWithArch(comm);
  return decision;
}

// True when the selector takes symk. A query reports the TDM kernel as RCCL_SYMMETRIC_TDM.
bool Gfx1250AllGatherPicksSymk(const rcclArchThresholds* table, size_t totalBytes, ncclSymkKernelId modelPick,
                               bool spansTrays, bool graph) {
  const int algo = Gfx1250AllGatherDecision(table, totalBytes, modelPick, spansTrays, graph).algo;
  return algo == (int)rcclAddonAlgos_t::RCCL_SYMMETRIC || algo == (int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM;
}
}  // namespace

// The TDM window admits symk past symMaxR2, but only when the model picks a TDM kernel.
TEST(WrapMicrotestIsolated, SelectAllGather_TdmWindowAdmitsSymkOnlyForTdmKernel) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TdmWindowAdmitsSymkOnlyForTdmKernel",
      []() {
        SymkRequestedHooks symk;
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        rcclArchThresholds table{};
        table.symMinR2[ncclFuncAllGather] = 128 * kKiB;
        table.symMaxR2[ncclFuncAllGather] = 2 * kMiB;
        table.symMaxR2Graph[ncclFuncAllGather] = 2 * kMiB;
        table.symTdmMinR2[ncclFuncAllGather] = 64 * kMiB;
        table.symTdmMaxR2[ncclFuncAllGather] = 1024 * kMiB;
        table.symTdmMaxR2Graph[ncclFuncAllGather] = 2048 * kMiB;
        table.symTdmCrossTrayMaxR2[ncclFuncAllGather] = 512 * kMiB;
        auto picksSymk = [&table](size_t totalBytes, ncclSymkKernelId modelPick, bool spansTrays = false,
                                  bool graph = false) {
          return Gfx1250AllGatherPicksSymk(&table, totalBytes, modelPick, spansTrays, graph);
        };
        const ncclSymkKernelId tdm = ncclSymkKernelId_AllGather_TmaST, st = ncclSymkKernelId_AllGather_ST;
        EXPECT_TRUE(picksSymk(1 * kMiB, st)) << "symMinR2..symMaxR2 window";
        EXPECT_FALSE(picksSymk(32 * kMiB, tdm)) << "between the two windows";
        EXPECT_FALSE(picksSymk(64 * kMiB - 64, tdm)) << "just below the TDM window";
        EXPECT_TRUE(picksSymk(64 * kMiB, tdm)) << "TDM window floor";
        EXPECT_TRUE(picksSymk(1024 * kMiB, tdm)) << "TDM window ceiling";
        EXPECT_FALSE(picksSymk(1024 * kMiB + 64, tdm)) << "just past the TDM window";
        EXPECT_FALSE(picksSymk(128 * kMiB, st)) << "model picks the non-TDM kernel";
        EXPECT_FALSE(picksSymk(1 * kMiB, st, /*spansTrays=*/true)) << "cross-tray, symMinR2..symMaxR2 window";
        EXPECT_TRUE(picksSymk(128 * kMiB, tdm, /*spansTrays=*/true)) << "cross-tray, TDM window";
        EXPECT_TRUE(picksSymk(512 * kMiB, tdm, /*spansTrays=*/true)) << "cross-tray TDM window ceiling";
        EXPECT_FALSE(picksSymk(512 * kMiB + 64, tdm, /*spansTrays=*/true)) << "cross-tray, just past it";
        table.symTdmCrossTrayMaxR2[ncclFuncAllGather] = 2048 * kMiB;
        EXPECT_FALSE(picksSymk(1024 * kMiB + 64, tdm, /*spansTrays=*/true)) << "a cross-tray cap only lowers";
        table.symTdmCrossTrayMaxR2[ncclFuncAllGather] = 0;
        EXPECT_TRUE(picksSymk(1024 * kMiB, tdm, /*spansTrays=*/true)) << "no cross-tray cap";
        table.symTdmCrossTrayMaxR2[ncclFuncAllGather] = 512 * kMiB;
        EXPECT_TRUE(picksSymk(1 * kMiB, st)) << "within one tray the symMinR2..symMaxR2 window stays";
        EXPECT_TRUE(picksSymk(2048 * kMiB, tdm, false, /*graph=*/true)) << "graph ceiling";
        EXPECT_FALSE(picksSymk(2048 * kMiB + 64, tdm, false, /*graph=*/true)) << "past the graph ceiling";
        EXPECT_FALSE(picksSymk(512 * kMiB + 64, tdm, /*spansTrays=*/true, /*graph=*/true))
          << "the cross-tray cap holds under capture";
      });
}

// The hierarchical AllGather window applies only where the hierarchical kernel can run.
TEST(WrapMicrotestIsolated, SelectAllGather_HierWindowOnlyWhereHierRuns) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierWindowOnlyWhereHierRuns",
      []() {
        SymkRequestedHooks symk;
        rcclArchThresholds table{};
        table.symMinR2[ncclFuncAllGather] = 128 * kKiB;
        table.symMaxR2[ncclFuncAllGather] = 2 * kMiB;
        table.symMaxR2Graph[ncclFuncAllGather] = 2 * kMiB;
        table.agHierSymMinR2 = 16 * kMiB;
        table.agHierSymMaxR2 = kThreshUnlimited;
        auto picksSymk = [&table](size_t totalBytes) {
          return Gfx1250AllGatherPicksSymk(&table, totalBytes, ncclSymkKernelId_AllGather_HierLsaST,
                                           /*spansTrays=*/false, /*graph=*/false);
        };
        EXPECT_FALSE(picksSymk(64 * kMiB)) << "no hierarchical kernel: the regular window";

        ScopedHook hier(g_symkHierGroups, [](struct ncclComm*) { return 8; });
        EXPECT_TRUE(picksSymk(64 * kMiB)) << "hierarchical kernel: the hierarchical window";

        g_loadParam = ForceParam("RCCL_SYM_K_MAX_BYTES", 32 * kMiB);
        EXPECT_FALSE(picksSymk(64 * kMiB)) << "RCCL_SYM_K_MAX_BYTES wins over the hierarchical window";
        g_loadParam = ForceParam("RCCL_SYM_K_MIN_BYTES", 128 * kMiB);
        EXPECT_FALSE(picksSymk(64 * kMiB)) << "RCCL_SYM_K_MIN_BYTES wins over the hierarchical window";
      });
}

// RCCL_SYM_K_MIN_BYTES / RCCL_SYM_K_MAX_BYTES narrow the TDM window (64 MiB..1 GiB here). The comm spans
// trays, so only the window can admit symk. Returns whether each size goes to symk with param set to value.
namespace {
std::vector<bool> TdmWindowWith(const char* param, int64_t value, std::initializer_list<size_t> totalBytes) {
  g_loadParam = ForceParam(param, value);
  SymkRequestedHooks symk;
  ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
  rcclArchThresholds table{};
  table.symTdmMinR2[ncclFuncAllGather] = 64 * kMiB;
  table.symTdmMaxR2[ncclFuncAllGather] = 1024 * kMiB;
  std::vector<bool> picks;
  for (size_t bytes : totalBytes) {
    picks.push_back(Gfx1250AllGatherPicksSymk(&table, bytes, ncclSymkKernelId_AllGather_TmaST,
                                              /*spansTrays=*/true, /*graph=*/false));
  }
  return picks;
}
}  // namespace

TEST(WrapMicrotestIsolated, SelectAllGather_SymKMaxBytesLowersTheTdmWindowCeiling) {
  RUN_ISOLATED_TEST("Wrap_SelectAllGather_SymKMaxBytesLowersTheTdmWindowCeiling", []() {
    EXPECT_EQ(TdmWindowWith("RCCL_SYM_K_MAX_BYTES", 96 * kMiB, {64 * kMiB, 96 * kMiB, 96 * kMiB + 64}),
              (std::vector<bool>{true, true, false}));
  });
}

TEST(WrapMicrotestIsolated, SelectAllGather_SymKMaxBytesAboveTheTableKeepsTheCeiling) {
  RUN_ISOLATED_TEST("Wrap_SelectAllGather_SymKMaxBytesAboveTheTableKeepsTheCeiling", []() {
    EXPECT_EQ(TdmWindowWith("RCCL_SYM_K_MAX_BYTES", 2048 * kMiB, {1024 * kMiB, 1024 * kMiB + 64}),
              (std::vector<bool>{true, false}));
  });
}

TEST(WrapMicrotestIsolated, SelectAllGather_SymKMaxBytesZeroClosesTheTdmWindow) {
  RUN_ISOLATED_TEST("Wrap_SelectAllGather_SymKMaxBytesZeroClosesTheTdmWindow", []() {
    EXPECT_EQ(TdmWindowWith("RCCL_SYM_K_MAX_BYTES", 0, {64 * kMiB, 128 * kMiB}), (std::vector<bool>{false, false}));
  });
}

TEST(WrapMicrotestIsolated, SelectAllGather_SymKMinBytesRaisesTheTdmWindowFloor) {
  RUN_ISOLATED_TEST("Wrap_SelectAllGather_SymKMinBytesRaisesTheTdmWindowFloor", []() {
    EXPECT_EQ(TdmWindowWith("RCCL_SYM_K_MIN_BYTES", 96 * kMiB, {96 * kMiB - 64, 96 * kMiB, 1024 * kMiB}),
              (std::vector<bool>{false, true, true}));
  });
}

TEST(WrapMicrotestIsolated, SelectAllGather_SymKMinBytesBelowTheTableKeepsTheFloor) {
  RUN_ISOLATED_TEST("Wrap_SelectAllGather_SymKMinBytesBelowTheTableKeepsTheFloor", []() {
    EXPECT_EQ(TdmWindowWith("RCCL_SYM_K_MIN_BYTES", 32 * kMiB, {48 * kMiB, 64 * kMiB}),
              (std::vector<bool>{false, true}));
  });
}

TEST(WrapMicrotestIsolated, SelectAllGather_SymKMinBytesZeroKeepsTheTdmWindow) {
  RUN_ISOLATED_TEST("Wrap_SelectAllGather_SymKMinBytesZeroKeepsTheTdmWindow", []() {
    EXPECT_EQ(TdmWindowWith("RCCL_SYM_K_MIN_BYTES", 0, {64 * kMiB - 64, 64 * kMiB, 1024 * kMiB}),
              (std::vector<bool>{false, true, true}));
  });
}

// The decision says when symk came in through the TDM window, so extraction keeps a TDM kernel.
TEST(WrapMicrotestIsolated, SelectAllGather_TdmWindowMarksTheDecisionTdmOnly) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TdmWindowMarksTheDecisionTdmOnly",
      []() {
        SymkRequestedHooks symk;
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        rcclArchThresholds table{};
        table.symMinR2[ncclFuncAllGather] = 128 * kKiB;
        table.symMaxR2[ncclFuncAllGather] = 2 * kMiB;
        table.symTdmMinR2[ncclFuncAllGather] = 64 * kMiB;
        table.symTdmMaxR2[ncclFuncAllGather] = 1024 * kMiB;
        auto decide = [&table](size_t totalBytes, ncclSymkKernelId modelPick) {
          return Gfx1250AllGatherDecision(&table, totalBytes, modelPick, /*spansTrays=*/false, /*graph=*/false);
        };
        const rcclCollDecision inWindow = decide(128 * kMiB, ncclSymkKernelId_AllGather_TmaST);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, inWindow.algo);
        EXPECT_TRUE(inWindow.symkTdmOnly);
        const rcclCollDecision small = decide(1 * kMiB, ncclSymkKernelId_AllGather_ST);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, small.algo);
        EXPECT_FALSE(small.symkTdmOnly) << "symMinR2..symMaxR2 takes any symk kernel";
      });
}

// The window query passes the operands' alignment to the cost model.
TEST(WrapMicrotestIsolated, SelectAllGather_TdmWindowQueryPassesAlignment) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TdmWindowQueryPassesAlignment",
      []() {
        SymkRequestedHooks symk;
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        bool aligned = false;
        int calls = 0;
        ScopedHook tuningCompute(g_tuningCompute, RecordAlignedTuning(ncclSymkKernelId_AllGather_TmaST,
                                                                      /*maxChannels=*/64, &aligned, &calls));
        rcclArchThresholds table{};
        table.symTdmMinR2[ncclFuncAllGather] = 64 * kMiB;
        table.symTdmMaxR2[ncclFuncAllGather] = 1024 * kMiB;
        ncclComm* comm = MakeGfx1250TdmComm(&table, /*spansTrays=*/false);
        static char send[64], recv[64];
        SymmetricTestWindows windows(comm, send, size_t{1} << 40, recv, size_t{1} << 40);
        for (int offset : {0, 8}) {
          calls = 0;
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, send + offset, recv, 128 * kMiB / 4 / sizeof(float),
                                                     ncclFloat32, /*stream=*/nullptr, /*query=*/false,
                                                     /*graphCapturingHint=*/false, &decision));
          EXPECT_GT(calls, 0) << "offset " << offset;
          EXPECT_EQ(aligned, offset == 0) << "offset " << offset;
        }
        DeleteCommWithArch(comm);
      });
}

// The selector at the gfx1250 table's TDM-window edges, just inside and just outside each one.
TEST(WrapMicrotestIsolated, SelectAllGather_TdmWindowAtGfx1250Edges) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TdmWindowAtGfx1250Edges",
      []() {
        SymkRequestedHooks symk;
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        auto picksSymk = [](size_t totalBytes, bool spansTrays, bool graph) {
          return Gfx1250AllGatherPicksSymk(Gfx1250Table(), totalBytes, ncclSymkKernelId_AllGather_TmaST, spansTrays,
                                           graph);
        };
        EXPECT_FALSE(picksSymk(64 * kMiB - 64, false, false)) << "just below symTdmMinR2";
        EXPECT_TRUE(picksSymk(64 * kMiB, false, false)) << "symTdmMinR2";
        EXPECT_TRUE(picksSymk(128 * kMiB, false, false)) << "symTdmMaxR2";
        EXPECT_FALSE(picksSymk(128 * kMiB + 64, false, false)) << "just past symTdmMaxR2";
        EXPECT_FALSE(picksSymk(64 * kMiB - 64, true, false)) << "cross-tray, just below symTdmMinR2";
        EXPECT_TRUE(picksSymk(64 * kMiB, true, false)) << "cross-tray, symTdmMinR2";
        EXPECT_TRUE(picksSymk(128 * kMiB, true, false)) << "cross-tray, symTdmMaxR2";
        EXPECT_FALSE(picksSymk(128 * kMiB + 64, true, false)) << "cross-tray, just past symTdmMaxR2";
        EXPECT_FALSE(picksSymk(64 * kMiB - 64, false, true)) << "graph, just below symTdmMinR2";
        EXPECT_TRUE(picksSymk(64 * kMiB, false, true)) << "graph, symTdmMinR2";
        EXPECT_TRUE(picksSymk(4096 * kMiB, false, true)) << "graph, symTdmMaxR2Graph";
        EXPECT_FALSE(picksSymk(4096 * kMiB + 64, false, true)) << "graph, just past symTdmMaxR2Graph";
        EXPECT_TRUE(picksSymk(1024 * kMiB, true, true)) << "graph cross-tray, symTdmCrossTrayMaxR2";
        EXPECT_FALSE(picksSymk(1024 * kMiB + 64, true, true)) << "graph cross-tray, just past symTdmCrossTrayMaxR2";
      });
}

// Hierarchical, live mode: the inner (query-only) inter/intra-comm
// dereferencing never runs, so no sub-comms need to be set up here --
// just the eligibility gates (outside a group, 8+ nodes, param enabled,
// sub-comms marked initialized, within the scratch-buffer threshold).
TEST(WrapMicrotestIsolated, SelectAllGather_HierarchicalChosenLiveMode) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierarchicalChosenLiveMode",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 8; // rcclHierarchicalTempBufferSize(8, true, false) == 32MiB
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32, /*stream=*/nullptr,
                                      /*query=*/false, /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

namespace {
// ncclCudaGraphNone() leaves graphId at the not-capturing sentinel; any other
// id makes ncclCudaGraphValid() report an active capture.
ncclResult_t CapturingGraphProbe(struct ncclCudaGraph* graph, hipStream_t, int mode) {
  *graph = ncclCudaGraphNone(mode);
#if ROCM_VERSION >= 60100
  graph->graphId = 1;
#endif
  return ncclSuccess;
}

// Rank 5 of an 8-node comm whose sub-communicators RCCL_HIERARCHICAL_LAZY_INIT deferred.
ncclComm* MakeDeferredHierarchyComm() {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 8;
  comm->nRanks = 8;
  comm->rank = 5;
  comm->bootstrap = reinterpret_cast<void*>(0x1);
  comm->hierarchicalEligible = true;
  return comm;
}

ncclResult_t MarkHierarchyInitialized(ncclComm* comm) {
  comm->hierarchicalCommsInitialized = true;
  return ncclSuccess;
}

// A readiness handshake in which every peer votes ready. *ownVote receives the
// vote this rank published.
auto PeersVoteReady(const ncclComm* comm, int* ownVote) {
  return [comm, ownVote](void* bootstrap, void* data, int bytes) {
    EXPECT_EQ(comm->bootstrap, bootstrap);
    EXPECT_EQ(1, bytes);
    auto* votes = static_cast<uint8_t*>(data);
    *ownVote = votes[comm->rank];
    for (int r = 0; r < comm->nRanks; ++r) {
      if (r != comm->rank) votes[r] = 1;
    }
    return ncclSuccess;
  };
}

ncclResult_t SelectLiveAllGather(ncclComm* comm, size_t sendcount, ncclDataType_t type, rcclCollDecision* decision) {
  return rcclSelectAllGather(comm, nullptr, nullptr, sendcount, type, /*stream=*/nullptr, /*query=*/false,
                             /*graphCapturingHint=*/false, decision);
}
}  // namespace

// Every rank votes ready, so the first eligible live AllGather builds the
// hierarchy and selects it.
TEST(WrapMicrotestIsolated, SelectAllGather_AllRanksAgreeInitializesHierarchy) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_AllRanksAgreeInitializesHierarchy",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(1, agreement.calls);
        EXPECT_EQ(1, ownVote);
        EXPECT_EQ(1, ensure.calls);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// The floor is per rank: over 256 ranks, PyTorch DDP's startup AllGather of one
// int64 neither builds nor selects the hierarchy, while two int64s do both.
TEST(WrapMicrotestIsolated, SelectAllGather_HierarchicalFloorIsPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierarchicalFloorIsPerRank",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        comm->nNodes = 32;
        comm->nRanks = 256;
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/1, ncclInt64, &decision));
        EXPECT_EQ(0, agreement.calls);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/2, ncclInt64, &decision));
        EXPECT_EQ(1, ensure.calls);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_QueryDoesNotInitializeHierarchy) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_QueryDoesNotInitializeHierarchy",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32, /*stream=*/nullptr,
                                      /*query=*/true, /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(0, agreement.calls);
        EXPECT_EQ(0, ensure.calls);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// A capturing rank votes not ready, so no rank builds the hierarchy during capture.
TEST(WrapMicrotestIsolated, SelectAllGather_CaptureDoesNotInitializeHierarchy) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CaptureDoesNotInitializeHierarchy",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        ScopedHook reserve(g_reserveHierarchicalTempBuffer, [](ncclComm*) { return ncclSuccess; });
        ScopedHook graphProbe(g_cudaGetCapturingGraph, CapturingGraphProbe);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(1, graphProbe.calls);
        EXPECT_EQ(1, agreement.calls);
        EXPECT_EQ(0, ownVote);
        EXPECT_EQ(0, reserve.calls);
        EXPECT_EQ(0, ensure.calls);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// A rank that cannot allocate the temp buffer votes not ready, so no rank splits,
// and clears the HIP error it tolerated. The next handshake retries the allocation.
TEST(WrapMicrotestIsolated, SelectAllGather_TempBufferFailureDefersSetup) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TempBufferFailureDefersSetup",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        int ownVote = -1;
        bool allocationFails = true;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook reserve(g_reserveHierarchicalTempBuffer, [&](ncclComm*) {
          return allocationFails ? ncclUnhandledCudaError : ncclSuccess;
        });
        ScopedHook lastError(g_hipGetLastError, []() { return hipErrorOutOfMemory; });
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(0, ownVote);
        EXPECT_EQ(1, lastError.calls);
        EXPECT_EQ(0, ensure.calls);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);

        allocationFails = false;
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(2, reserve.calls);
        EXPECT_EQ(1, ownVote);
        EXPECT_EQ(1, ensure.calls);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Once the sub-communicators exist, live and captured AllGathers select them
// without another handshake.
TEST(WrapMicrotestIsolated, SelectAllGather_InitializedHierarchySkipsHandshake) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_InitializedHierarchySkipsHandshake",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        comm->hierarchicalCommsInitialized = true;
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);

        ScopedHook graphProbe(g_cudaGetCapturingGraph, CapturingGraphProbe);
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(1, graphProbe.calls);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        EXPECT_EQ(0, agreement.calls);
        EXPECT_EQ(0, ensure.calls);
        DeleteCommWithArch(comm);
      });
}

// A split child, a grown comm, or a non-uniform or non-compact layout never
// builds the hierarchy, so it never pays for the handshake either.
TEST(WrapMicrotestIsolated, SelectAllGather_IneligibleTopologyNeverHandshakes) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_IneligibleTopologyNeverHandshakes",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        comm->hierarchicalEligible = false;
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(0, agreement.calls);
        EXPECT_EQ(0, ensure.calls);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_SetupFailureIsReturned) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_SetupFailureIsReturned",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        int ownVote = -1;
        ScopedHook agreement(g_devrBootstrapAllGather, PeersVoteReady(comm, &ownVote));
        ScopedHook ensure(g_ensureHierarchicalComms, [](ncclComm*) { return ncclSystemError; });
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSystemError, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        EXPECT_EQ(1, ensure.calls);
        DeleteCommWithArch(comm);
      });
}

// While a peer keeps capturing, the handshake backs off to the 1st, 2nd, 4th,
// 8th... eligible call, and the setup runs on the first of those after every
// rank is ready.
TEST(WrapMicrotestIsolated, SelectAllGather_DeferredSetupBacksOff) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DeferredSetupBacksOff",
      []() {
        ncclComm* comm = MakeDeferredHierarchyComm();
        bool peerCapturing = true;
        ScopedHook agreement(g_devrBootstrapAllGather, [&](void*, void* data, int) {
          auto* votes = static_cast<uint8_t*>(data);
          std::fill(votes, votes + comm->nRanks, uint8_t{1});
          if (peerCapturing) votes[1] = 0;
          return ncclSuccess;
        });
        ScopedHook ensure(g_ensureHierarchicalComms, MarkHierarchyInitialized);
        rcclCollDecision decision{};
        auto allGather = [&]() {
          EXPECT_EQ(ncclSuccess, SelectLiveAllGather(comm, /*sendcount=*/8, ncclFloat32, &decision));
        };
        for (int call = 1; call <= 8; ++call) allGather();
        EXPECT_EQ(4, agreement.calls) << "calls 1, 2, 4 and 8";
        EXPECT_EQ(0, ensure.calls);

        peerCapturing = false;
        for (int call = 9; call <= 15; ++call) allGather();
        EXPECT_EQ(4, agreement.calls) << "calls 9 to 15 skip the handshake";
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);

        allGather();  // call 16
        EXPECT_EQ(5, agreement.calls);
        EXPECT_EQ(1, ensure.calls);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_InsideGroupExcludesHierarchical) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_InsideGroupExcludesHierarchical",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 8;
        comm->nRanks = 9; // not a multiple of 8, so Direct cannot mask the fall-through
        comm->hierarchicalCommsInitialized = true;
        ncclGroupDepth = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32, /*stream=*/nullptr,
                                      /*query=*/false, /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// CE force-scratch (branch #2): rcclParamForceCe() defaults true, so this only
// needs ceScratch true (seam), a reg-type that
// is neither fully-registered variant (the default, NonregNonreg, already
// satisfies this), no sysmem segment (default), a non-null ddaScratch, and
// totalBytes within ddaScratchBytes.
TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchChosen) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchChosen",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        // gfx942 has ceNonRegMax[AG]=0; CE-scratch fires via CTAPolicy_ZERO.
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_CaptureExcludesCeForceScratch) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CaptureExcludesCeForceScratch",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeSelectComm();
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/true,
                                                   &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_CaptureExcludesCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CaptureExcludesCeRegistered",
      []() {
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/true,
                                                   &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Keep every other force-scratch gate armed while turning off ForceCe itself.
// This pins the first conjunct independently: deleting rcclParamForceCe() from
// the production condition would incorrectly select CE_REGISTERED.
TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchRequiresForceCe) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchRequiresForceCe",
      []() {
        ScopedHook forceCe(g_paramForceCe, []() { return int64_t(0); });
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeSelectComm();
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchRejectsFullyRegisteredWindows) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchRejectsFullyRegisteredWindows",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ScopedHook regType(g_getSymRegType, [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
          *out = ncclSymSendRegRecvReg;
          return ncclSuccess;
        });
        ncclComm* comm = MakeSelectComm();
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, 8, ncclFloat32, /*stream=*/nullptr, true,
                                                   false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchRejectsRegisteredRecvWindow) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchRejectsRegisteredRecvWindow",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ScopedHook regType(g_getSymRegType, [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
          *out = ncclSymSendNonregRecvReg;
          return ncclSuccess;
        });
        ncclComm* comm = MakeSelectComm();
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, 8, ncclFloat32, /*stream=*/nullptr, true,
                                                   false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchRejectsSysmemSegment) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchRejectsSysmemSegment",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeSelectComm();
        int sendBuffer = 0, recvBuffer = 0;
        TestDevrWindows registered(comm, &sendBuffer, true, &recvBuffer, false);
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectAllGather(comm, &sendBuffer, &recvBuffer, 8, ncclFloat32, /*stream=*/nullptr, true, false,
                                      &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchAcceptsExactCapacity) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchAcceptsExactCapacity",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeSelectComm();
        // null table -> ceNonRegMax[AG]=0; CE-scratch fires via CTAPolicy_ZERO.
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        // nRanks(1) * sendcount(16) * sizeof(float32)(4) == 64 bytes == ddaScratchBytes exactly.
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, 16, ncclFloat32, /*stream=*/nullptr, true,
                                                   false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// The mirror of the test above, and the reason it is needed: with the scratch
// path otherwise fully armed (ddaScratch set, size within bounds, ForceCe on,
// reg-type acceptable), the availability probe is the ONLY input still saying
// no. A sweep showed the `!ceCapturing && ncclCeScratchAvailable(...)` -> `||`
// mutant survives without this -- capture is off, so `||` short-circuits true
// and branch #2 fires despite the probe. ceAvailable is left at its default
// (false) so branch #3 cannot mask the result.
TEST(WrapMicrotestIsolated, SelectAllGather_CeForceScratchNotChosenWhenProbeSaysUnavailable) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeForceScratchNotChosenWhenProbeSaysUnavailable",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return false; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo)
            << "ncclCeScratchAvailable() returning false must block the force-scratch branch";
        DeleteCommWithArch(comm);
      });
}

namespace {
// rccl-UnitTestsMicroWrap links no real arch tables (the host fake rcclGetArchThresholds
// returns null), so each case hands the comm the table it wants to exercise.
// Every other CE-Scratch gate is armed: scratch probe true, unregistered windows,
// no sysmem, receive fits ddaScratch, and ceNonRegMax[AG] = 0 so the window
// cannot fire on its own.
rcclArchThresholds MakeCeScratchTable(bool forceCeScratch) {
  rcclArchThresholds table{};
  table.forceCeScratch = forceCeScratch;
  return table;
}

ncclComm* MakeCeScratchComm(const char* arch, const rcclArchThresholds* table, uint8_t* scratch, size_t bytes) {
  ncclComm* comm = MakeCommWithArch(arch);
  comm->nRanks = 1;
  comm->nNodes = 1;
  comm->archThresholds = table;
  comm->ddaScratch = scratch;
  comm->ddaScratchBytes = bytes;
  return comm;
}

int SelectAllGatherAlgo(ncclComm* comm) {
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                             /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                             &decision));
  return decision.algo;
}

// Distinct send and receive buffers, so the out-of-place path is the one selected.
int SelectAlltoAllAlgo(ncclComm* comm, size_t count = 8) {
  alignas(256) static char send[256];
  alignas(256) static char recv[256];
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, send, recv, count, ncclFloat32, /*stream=*/nullptr,
                                            /*query=*/true, /*graphCapturingHint=*/false, &decision));
  return decision.algo;
}
}  // namespace

// AICOMRCCL-2876: forceCeScratch in the arch table is a prerequisite gate, not a
// sufficient trigger. The size window (ceNonRegMax[AG]) must also be open. Here
// ceNonRegMax[AG]=64 keeps the window armed; flipping only forceCeScratch is the
// control variable proving the gate alone controls CE-Scratch selection.
TEST(WrapMicrotestIsolated, SelectAllGather_TableWithoutForceCeScratchDoesNotForce) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TableWithoutForceCeScratchDoesNotForce",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        rcclArchThresholds table = MakeCeScratchTable(/*forceCeScratch=*/false);
        // Arm ceNonRegMax[AG] so the size window is open; only forceCeScratch varies.
        table.ceNonRegMax[ncclFuncAllGather] = 64;
        uint8_t scratch[64];
        ncclComm* comm = MakeCeScratchComm("gfx1250", &table, scratch, sizeof(scratch));
        // Gate fails (forceCeScratch=false) even though window is open.
        EXPECT_EQ(NCCL_ALGO_RING, SelectAllGatherAlgo(comm));
        // Gate passes (forceCeScratch=true) and window is open -> CE-Scratch.
        table.forceCeScratch = true;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm));
        DeleteCommWithArch(comm);
      });
}

// CE-Scratch is the one zero-CU path for unregistered buffers, so a comm-level
// NCCL_CTA_POLICY_ZERO keeps it forced even when the table does not. An explicit
// FORCE_CE=0 still wins.
TEST(WrapMicrotestIsolated, SelectAllGather_CtaZeroKeepsCeScratch) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CtaZeroKeepsCeScratch",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        const rcclArchThresholds table = MakeCeScratchTable(/*forceCeScratch=*/false);
        uint8_t scratch[64];
        ncclComm* comm = MakeCeScratchComm("gfx1250", &table, scratch, sizeof(scratch));
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm));
        {
          ScopedHook forceCe(g_paramForceCe, []() { return int64_t(0); });
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm));
        }
        DeleteCommWithArch(comm);
      });
}

// With a table having forceCeScratch=true and ceNonRegMax[AG]>0, CE-Scratch fires on
// gfx942/gfx950. With no table the prereq gate is open but ceNonRegMax[AG]=0, so
// CTAPolicy_ZERO is needed to bypass the window. FORCE_CE=0 disables both.
TEST(WrapMicrotestIsolated, SelectAllGather_ForceCeScratchTableOrNoTableForces) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_ForceCeScratchTableOrNoTableForces",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        // Table case: forceCeScratch=true + ceNonRegMax[AG]=64 (>= totalBytes=32).
        rcclArchThresholds table = MakeCeScratchTable(/*forceCeScratch=*/true);
        table.ceNonRegMax[ncclFuncAllGather] = 64;
        for (const char* arch : {"gfx942", "gfx950"}) {
          uint8_t scratch[64];
          ncclComm* comm = MakeCeScratchComm(arch, &table, scratch, sizeof(scratch));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm)) << arch;
          {
            ScopedHook forceCe(g_paramForceCe, []() { return int64_t(0); });
            EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm)) << arch;
          }
          DeleteCommWithArch(comm);
        }
        // Null-table case: prereq gate open; ceNonRegMax[AG]=0 so CTAPolicy_ZERO bypasses window.
        for (const char* arch : {"gfx942", "gfx950"}) {
          uint8_t scratch[64];
          ncclComm* comm = MakeCeScratchComm(arch, nullptr, scratch, sizeof(scratch));
          comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm)) << arch << " no table";
          {
            ScopedHook forceCe(g_paramForceCe, []() { return int64_t(0); });
            EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm)) << arch << " no table";
          }
          DeleteCommWithArch(comm);
        }
      });
}

// The AlltoAll selector reads the same resolver.
TEST(WrapMicrotestIsolated, SelectAlltoAll_CeScratchFollowsForceCeScratchResolver) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_CeScratchFollowsForceCeScratchResolver",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        rcclArchThresholds table = MakeCeScratchTable(/*forceCeScratch=*/false);
        uint8_t scratch[64];
        ncclComm* comm = MakeCeScratchComm("gfx1250", &table, scratch, sizeof(scratch));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAlltoAllAlgo(comm));
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAlltoAllAlgo(comm));
        comm->config.CTAPolicy = 0;
        // forceCeScratch=true is the prereq; ceNonRegMax[A2A]=64 arms the window.
        table.forceCeScratch = true;
        table.ceNonRegMax[ncclFuncAlltoAll] = 64;
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAlltoAllAlgo(comm));
        {
          ScopedHook forceCe(g_paramForceCe, []() { return int64_t(0); });
          EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAlltoAllAlgo(comm));
        }
        DeleteCommWithArch(comm);
      });
}

// The LL128 two-shot AllReduce ceiling (AICOMRCCL-2875) follows the AllReduce LL128
// tier cap where the arch table runs that tier; a table without it, or no table,
// keeps RCCL_DDA_LL128_TWOSHOT_THRESHOLD's 64 MiB default.
TEST(WrapMicrotestIsolated, DdaLL128TwoShotThreshold_FollowsLL128TierElseEnvDefault) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLL128TwoShotThreshold_FollowsLL128TierElseEnvDefault",
      []() {
        SetMicroEnvAbsent("RCCL_DDA_LL128_TWOSHOT_THRESHOLD");
        rcclArchThresholds table = MakeRankScaledTable();
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        comm->nRanks = 8;
        EXPECT_EQ(256 * kMiB, rcclDdaLL128TwoShotThreshold(comm));
        table.ddaLL128Max[ncclFuncAllReduce] = 0;
        EXPECT_EQ(64 * kMiB, rcclDdaLL128TwoShotThreshold(comm));
        comm->archThresholds = nullptr;
        EXPECT_EQ(64 * kMiB, rcclDdaLL128TwoShotThreshold(comm)) << "no table";
        DeleteCommWithArch(comm);
      });
}

// A user-set RCCL_DDA_LL128_TWOSHOT_THRESHOLD overrides the tier cap.
TEST(WrapMicrotestIsolated, DdaLL128TwoShotThreshold_EnvOverridesTable) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLL128TwoShotThreshold_EnvOverridesTable",
      []() {
        SetMicroEnv("RCCL_DDA_LL128_TWOSHOT_THRESHOLD", "33554432");
        g_loadParam = ForceParam("RCCL_DDA_LL128_TWOSHOT_THRESHOLD", int64_t(32) << 20);
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = Gfx1250Table();
        comm->nRanks = 8;
        EXPECT_EQ(32 * kMiB, rcclDdaLL128TwoShotThreshold(comm));
        DeleteCommWithArch(comm);
      });
}

// An empty value is not a setting: the param loader reads it as unset, so the
// resolver must too, and the tier cap stays in force.
TEST(WrapMicrotestIsolated, DdaLL128TwoShotThreshold_EmptyEnvIsUnset) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLL128TwoShotThreshold_EmptyEnvIsUnset",
      []() {
        SetMicroEnv("RCCL_DDA_LL128_TWOSHOT_THRESHOLD", "");
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = Gfx1250Table();
        comm->nRanks = 8;
        EXPECT_EQ(256 * kMiB, rcclDdaLL128TwoShotThreshold(comm));
        DeleteCommWithArch(comm);
      });
}

// With the peer-parallel kernels the LL128 one-shot AllReduce runs to the arch table's ddaArLL128OneShotRankBytes over
// nRanks, at most RCCL_DDA_LL128_ONESHOT_THRESHOLD's 4 MiB default; a table without the entry, or no table (as under
// RCCL_IGNORE_ARCH_TABLE), keeps that default at every rank count.
TEST(WrapMicrotestIsolated, DdaLL128OneShotThreshold_TableRankBytesOverNRanksElseEnvDefault) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLL128OneShotThreshold_TableRankBytesOverNRanksElseEnvDefault",
      []() {
        SetMicroEnvAbsent("RCCL_DDA_LL128_ONESHOT_THRESHOLD");
        rcclArchThresholds table = MakeRankScaledTable();
        table.ddaArLL128OneShotRankBytes = 4 * kMiB;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        const struct {
          int nRanks;
          size_t cap;
        } cases[] = {{2, 2 * kMiB}, {3, 4 * kMiB / 3}, {4, 1 * kMiB}, {8, 512 * kKiB},
                     {16, 256 * kKiB}, {32, 128 * kKiB}, {1, 4 * kMiB}};
        for (const auto& c : cases) {
          comm->nRanks = c.nRanks;
          EXPECT_EQ(c.cap, rcclDdaLL128OneShotThreshold(comm)) << "nRanks " << c.nRanks;
        }
        comm->nRanks = 2;
        table.ddaArLL128OneShotRankBytes = 16 * kMiB;
        EXPECT_EQ(4 * kMiB, rcclDdaLL128OneShotThreshold(comm)) << "never past the env default";
        comm->nRanks = 8;
        table.ddaArLL128OneShotRankBytes = 0;
        EXPECT_EQ(4 * kMiB, rcclDdaLL128OneShotThreshold(comm)) << "table without the entry";
        comm->archThresholds = nullptr;
        EXPECT_EQ(4 * kMiB, rcclDdaLL128OneShotThreshold(comm)) << "no table";
        EXPECT_EQ(4 * kMiB, rcclDdaLL128OneShotThreshold(nullptr)) << "no comm";
        DeleteCommWithArch(comm);
      });
}

// RCCL_DDA_LL128_AR_PEER_PARALLEL=0 keeps the one-warp-per-slice kernels, and with them the flat 4 MiB one-shot cap.
TEST(WrapMicrotestIsolated, DdaLL128OneShotThreshold_PeerParallelOffKeepsTheEnvDefault) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLL128OneShotThreshold_PeerParallelOffKeepsTheEnvDefault",
      []() {
        SetMicroEnvAbsent("RCCL_DDA_LL128_ONESHOT_THRESHOLD");
        g_loadParam = ForceParam("RCCL_DDA_LL128_AR_PEER_PARALLEL", int64_t(0));
        rcclArchThresholds table = MakeRankScaledTable();
        table.ddaArLL128OneShotRankBytes = 4 * kMiB;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        comm->nRanks = 32;
        EXPECT_EQ(4 * kMiB, rcclDdaLL128OneShotThreshold(comm));
        DeleteCommWithArch(comm);
      });
}

// A user-set RCCL_DDA_LL128_ONESHOT_THRESHOLD is the cap at every rank count.
TEST(WrapMicrotestIsolated, DdaLL128OneShotThreshold_EnvIsTheCapAtEveryRankCount) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLL128OneShotThreshold_EnvIsTheCapAtEveryRankCount",
      []() {
        SetMicroEnv("RCCL_DDA_LL128_ONESHOT_THRESHOLD", "2097152");
        g_loadParam = ForceParam("RCCL_DDA_LL128_ONESHOT_THRESHOLD", int64_t(2) << 20);
        rcclArchThresholds table = MakeRankScaledTable();
        table.ddaArLL128OneShotRankBytes = 4 * kMiB;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        for (int nRanks : {4, 8, 32}) {
          comm->nRanks = nRanks;
          EXPECT_EQ(2 * kMiB, rcclDdaLL128OneShotThreshold(comm)) << "nRanks " << nRanks;
        }
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// AICOMRCCL-1756: rank-scaled gfx1250 DDA tiers, Tree for small AllReduce,
// Ring protocol ranges and the ReduceScatter channel cap.
// ===========================================================================

// Below rankScaledMinRanks the totals apply; from it, nRanks x the per-rank entry,
// clipped to rankScaledMaxBytes. Tiers without a per-rank entry keep their totals.
TEST(WrapMicrotestIsolated, DdaTierCaps_RankScaledFromMinRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaTierCaps_RankScaledFromMinRanks",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = Gfx1250Table();
        comm->nRanks = 4;
        EXPECT_EQ(1 * kMiB, rcclDdaLLThreshold(comm, ncclFuncReduceScatter));
        comm->nRanks = 7;
        EXPECT_EQ(32 * kMiB, rcclDdaLLThreshold(comm, ncclFuncAllReduce));
        EXPECT_EQ(128 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAllGather));
        EXPECT_EQ(1 * kMiB, rcclDdaLLThreshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(224 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(0u, rcclDdaVmmThreshold(comm, ncclFuncReduceScatter));
        comm->nRanks = 8;
        EXPECT_EQ(8 * kMiB, rcclDdaLLThreshold(comm, ncclFuncAllReduce));
        EXPECT_EQ(128 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAllGather));
        EXPECT_EQ(1 * kMiB, rcclDdaLLThreshold(comm, ncclFuncReduceScatter)) << "no per-rank entry";
        EXPECT_EQ(128 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncAllGather));
        EXPECT_EQ(256 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(16 * kMiB, rcclDdaVmmThreshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(256 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncAllReduce)) << "no per-rank entry";
        EXPECT_EQ(16 * kMiB, rcclDdaVmmThreshold(comm, ncclFuncAllReduce)) << "no per-rank entry";
        comm->nRanks = 16;
        EXPECT_EQ(1 * kMiB, rcclDdaLLThreshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(256 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter)) << "clipped";
        comm->nRanks = 32;
        EXPECT_EQ(256 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncAllGather)) << "clipped";
        EXPECT_EQ(64 * kMiB, rcclDdaVmmThreshold(comm, ncclFuncReduceScatter));
        // From 32 ranks ReduceScatter LL and LL128 take large-comm caps. The entry gate admits the widest tier.
        EXPECT_EQ(2 * kMiB, rcclDdaLLThreshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(512 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(512 * kMiB, rcclDdaEntryThreshold(comm, ncclFuncReduceScatter));
        comm->nRanks = 64;
        EXPECT_EQ(2 * kMiB, rcclDdaLLThreshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(512 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter));
        EXPECT_EQ(128 * kMiB, rcclDdaVmmThreshold(comm, ncclFuncReduceScatter));
        DeleteCommWithArch(comm);
      });
}

// A ReduceScatter LL128 tier the table turns off stays off on large comms.
TEST(WrapMicrotestIsolated, DdaTierCaps_RsLL128OffStaysOffOnLargeComms) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaTierCaps_RsLL128OffStaysOffOnLargeComms",
      []() {
        rcclArchThresholds table = MakeRankScaledTable();
        table.ddaLL128Max[ncclFuncReduceScatter] = 0;
        table.ddaLL128MaxPerRank[ncclFuncReduceScatter] = 0;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        for (int nRanks : {32, 64}) {
          comm->nRanks = nRanks;
          EXPECT_EQ(0u, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter)) << nRanks << " ranks";
        }
        DeleteCommWithArch(comm);
      });
}

// A ReduceScatter LL tier the table turns off stays off on large comms.
TEST(WrapMicrotestIsolated, DdaTierCaps_RsLLOffStaysOffOnLargeComms) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaTierCaps_RsLLOffStaysOffOnLargeComms",
      []() {
        rcclArchThresholds table = MakeRankScaledTable();
        table.ddaLLMax[ncclFuncReduceScatter] = 0;
        table.ddaLLMaxPerRank[ncclFuncReduceScatter] = 0;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        for (int nRanks : {32, 64}) {
          comm->nRanks = nRanks;
          EXPECT_EQ(0u, rcclDdaLLThreshold(comm, ncclFuncReduceScatter)) << nRanks << " ranks";
        }
        DeleteCommWithArch(comm);
      });
}

// RCCL_DDA_LL_THRESHOLD still wins over the rank-scaled cap.
TEST(WrapMicrotestIsolated, DdaTierCaps_EnvWinsOverRankScaling) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaTierCaps_EnvWinsOverRankScaling",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL_THRESHOLD", int64_t(65536));
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = Gfx1250Table();
        comm->nRanks = 16;
        EXPECT_EQ(65536u, rcclDdaLLThreshold(comm, ncclFuncAllReduce));
        EXPECT_EQ(65536u, rcclDdaLLThreshold(comm, ncclFuncReduceScatter));
        DeleteCommWithArch(comm);
      });
}

// On rank-scaled comms the AllReduce LL two-shot runs to the LL tier cap; smaller
// comms, and tables that do not scale the AllReduce LL tier, keep the 2 MiB default.
TEST(WrapMicrotestIsolated, DdaLLTwoShotThreshold_FollowsRankScaledLLTier) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLLTwoShotThreshold_FollowsRankScaledLLTier",
      []() {
        SetMicroEnvAbsent("RCCL_DDA_LL_TWOSHOT_THRESHOLD");
        rcclArchThresholds table = MakeRankScaledTable();
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        comm->nRanks = 16;
        EXPECT_EQ(16 * kMiB, rcclDdaLLTwoShotThreshold(comm));
        comm->nRanks = 4;
        EXPECT_EQ(2 * kMiB, rcclDdaLLTwoShotThreshold(comm));
        comm->nRanks = 16;
        table.ddaLLMaxPerRank[ncclFuncAllReduce] = 0;
        EXPECT_EQ(2 * kMiB, rcclDdaLLTwoShotThreshold(comm));
        comm->archThresholds = nullptr;
        EXPECT_EQ(2 * kMiB, rcclDdaLLTwoShotThreshold(comm)) << "no table";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, DdaLLTwoShotThreshold_EnvOverridesRankScaling) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLLTwoShotThreshold_EnvOverridesRankScaling",
      []() {
        SetMicroEnv("RCCL_DDA_LL_TWOSHOT_THRESHOLD", "4194304");
        g_loadParam = ForceParam("RCCL_DDA_LL_TWOSHOT_THRESHOLD", int64_t(4) << 20);
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = Gfx1250Table();
        comm->nRanks = 16;
        EXPECT_EQ(4 * kMiB, rcclDdaLLTwoShotThreshold(comm));
        DeleteCommWithArch(comm);
      });
}

// VMM blocks: clamp(2048 / nRanks, 32, 128), never above the init cap; small comms,
// no budget or no table keep the init cap.
TEST(WrapMicrotestIsolated, DdaFabricVmmBlocks_BudgetPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricVmmBlocks_BudgetPerRank",
      []() {
        rcclArchThresholds table = MakeRankScaledTable();
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &table;
        comm->ddaFabricMaxBlocks = 192;
        const std::pair<int, int> cases[] = {{4, 192}, {8, 128}, {16, 128}, {32, 64}, {64, 32}, {128, 32}};
        for (const auto& c : cases) {
          comm->nRanks = c.first;
          EXPECT_EQ(c.second, rcclDdaFabricVmmBlocks(comm)) << c.first;
        }
        comm->nRanks = 8;
        comm->ddaFabricMaxBlocks = 48;
        EXPECT_EQ(48, rcclDdaFabricVmmBlocks(comm)) << "init cap still bounds it";
        comm->ddaFabricMaxBlocks = 192;
        table.ddaVmmBlockBudget = 0;
        EXPECT_EQ(192, rcclDdaFabricVmmBlocks(comm));
        comm->archThresholds = nullptr;
        EXPECT_EQ(192, rcclDdaFabricVmmBlocks(comm));
        DeleteCommWithArch(comm);
      });
}


// From 32 ranks, DDA VMM claims (2 MiB, nRanks x 512 KiB] ahead of LL; at and below
// 2 MiB, past the window, or on a 16-rank comm, LL keeps it.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250VmmFirstWindow) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250VmmFirstWindow",
      []() {
        ArDdaHooks hooks;
        ArVmmEligible vmmHook;
        ncclComm* comm = MakeArDdaComm(32);
        const int vmm = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM;
        const int ll = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL;
        EXPECT_EQ(ll, SelectAllReduceDdaAlgo(comm, 2 * kMiB));
        EXPECT_EQ(vmm, SelectAllReduceDdaAlgo(comm, 2 * kMiB + 16));
        EXPECT_EQ(vmm, SelectAllReduceDdaAlgo(comm, 16 * kMiB));
        EXPECT_EQ(ll, SelectAllReduceDdaAlgo(comm, 16 * kMiB + 16));
        comm->nRanks = 64;
        EXPECT_EQ(vmm, SelectAllReduceDdaAlgo(comm, 24 * kMiB)) << "past ddaVmmMax (16 MiB) inside the window";
        comm->nRanks = 16;
        EXPECT_EQ(ll, SelectAllReduceDdaAlgo(comm, 4 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// Registered receive windows keep the normal tier order (the window was measured on
// unregistered buffers).
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250VmmFirstUnregisteredOnly) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250VmmFirstUnregisteredOnly",
      []() {
        ArDdaHooks hooks;
        ArVmmEligible vmmHook;
        ScopedHook regType(g_getSymRegType, [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
          *out = ncclSymSendNonregRecvReg;
          return ncclSuccess;
        });
        ncclComm* comm = MakeArDdaComm(32);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, SelectAllReduceDdaAlgo(comm, 8 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// The window steps aside when the user sets RCCL_DDA_LL_THRESHOLD ...
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250VmmFirstYieldsToLLThresholdEnv) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250VmmFirstYieldsToLLThresholdEnv",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL_THRESHOLD", int64_t(64) << 20);
        ArDdaHooks hooks;
        ArVmmEligible vmmHook;
        ncclComm* comm = MakeArDdaComm(64);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, SelectAllReduceDdaAlgo(comm, 8 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// ... or RCCL_DDA_THRESHOLD.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250VmmFirstYieldsToVmmThresholdEnv) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250VmmFirstYieldsToVmmThresholdEnv",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_THRESHOLD", int64_t(64) << 20);
        ArDdaHooks hooks;
        ArVmmEligible vmmHook;
        ncclComm* comm = MakeArDdaComm(64);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, SelectAllReduceDdaAlgo(comm, 8 * kMiB));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250VmmFirstNeedsVmmEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250VmmFirstNeedsVmmEligible",
      []() {
        ArDdaHooks hooks;  // g_allReduceDdaFabricEligible left at its default (false)
        ncclComm* comm = MakeArDdaComm(64);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, SelectAllReduceDdaAlgo(comm, 8 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// Under CTA_POLICY_ZERO the preferred backend is RCCL_BACKEND_CE. The vmmFirst
// block used to return early, silently bypassing the preferred/fallback warning
// when CE 2-shot is unavailable (ceARTmpBuf==NULL). After the fix it records via
// rcclCandSearchRecord so the search arbitrates: VMM becomes the bestFallback, the
// preferred mask is not satisfied, and the "preferred backend" warning fires.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250VmmFirstFallsBackUnderZeroPolicy) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250VmmFirstFallsBackUnderZeroPolicy",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_WARN, NCCL_ALL);
        ArDdaHooks hooks;
        ArVmmEligible vmmHook;
        ncclComm* comm = MakeArDdaComm(32);
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        // ceARTmpBuf stays null → CE 2-shot not available → vmmFirst VMM is the
        // only candidate, but CE is preferred → fallback is used with a warning.
        std::string warn = RcclUnitTesting::CaptureLog([&]() {
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, SelectAllReduceDdaAlgo(comm, 8 * kMiB));
        });
        EXPECT_NE(std::string::npos, warn.find("preferred backend"))
            << "warn must fire when CE is preferred but CE 2-shot is unavailable";
        DeleteCommWithArch(comm);
      });
}

// The ReduceScatter selector passes nRanks to the VMM cap: VMM, newly on for gfx1250,
// runs to nRanks x 2 MiB on a 16-rank comm and not past it; 4 ranks keep it off.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Gfx1250RankScaledVmm) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_Gfx1250RankScaledVmm",
      []() {
        ScopedHook vmmEligible(g_reduceScatterDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeArDdaComm(16);
        auto algo = [&](size_t totalBytes) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr,
                                                          totalBytes / sizeof(float) / (size_t)comm->nRanks,
                                                          ncclFloat32, ncclSum, /*query=*/true, &decision));
          return decision.algo;
        };
        const int vmm = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM;
        EXPECT_EQ(vmm, algo(32 * kMiB));
        EXPECT_NE(vmm, algo(32 * kMiB + 16 * 16 * 4));
        comm->nRanks = 4;
        EXPECT_NE(vmm, algo(1 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// The AllGather selector passes nRanks to the LL128 cap: 256 MiB on a 16-rank comm,
// 128 MiB (the total) on a 4-rank one.
TEST(WrapMicrotestIsolated, SelectAllGather_Gfx1250RankScaledLL128) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_Gfx1250RankScaledLL128",
      []() {
        ScopedHook ll128Eligible(g_allGatherDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeArDdaComm(16);
        auto algo = [&](size_t totalBytes) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr,
                                                      totalBytes / sizeof(float) / (size_t)comm->nRanks, ncclFloat32,
                                                      /*stream=*/nullptr, /*query=*/true,
                                                      /*graphCapturingHint=*/false, &decision));
          return decision.algo;
        };
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        EXPECT_EQ(ll128, algo(256 * kMiB));
        EXPECT_NE(ll128, algo(256 * kMiB + 16 * 16));
        comm->nRanks = 4;
        EXPECT_EQ(ll128, algo(128 * kMiB));
        EXPECT_NE(ll128, algo(128 * kMiB + 4 * 16));
        DeleteCommWithArch(comm);
      });
}

// The hierarchical DDA AllGather window: from 32 MiB up to 16 ranks and from 16 MiB above, up to 1 GiB below 4
// nodes and up to 512 MiB from 4 nodes.
TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricHierWindow) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricHierWindow",
      []() {
        ScopedHook hierEligible(g_allGatherDdaFabricHierEligible,
                                [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        rcclArchThresholds table = *Gfx1250Table();
        table.ddaAgHierMinBytes = 32 * kMiB;
        table.ddaAgHierMaxBytes = 1024 * kMiB;
        table.ddaAgHierSmallCommMaxRanks = 16;
        table.ddaAgHierLargeCommMinBytes = 16 * kMiB;
        table.ddaAgHierManyNodes = 4;
        table.ddaAgHierManyNodesMaxBytes = 512 * kMiB;
        ncclComm* comm = MakeArDdaComm(16);
        comm->archThresholds = &table;
        auto isHier = [&](int nRanks, int nNodes, size_t totalBytes) {
          comm->nRanks = nRanks;
          comm->nNodes = nNodes;
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr,
                                                      totalBytes / sizeof(float) / (size_t)nRanks, ncclFloat32,
                                                      /*stream=*/nullptr, /*query=*/true,
                                                      /*graphCapturingHint=*/false, &decision));
          if (decision.algo != (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER) return false;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
          EXPECT_EQ(125u, decision.nMaxChannels);  // proves ncclAllGatherDdaFabricHierBlocks ran, not a sibling
          return true;
        };
        // Up to 16 ranks the window starts at 32 MiB, and fewer than 4 nodes it runs to 1 GiB.
        EXPECT_TRUE(isHier(16, 1, 32 * kMiB));
        EXPECT_FALSE(isHier(16, 1, 32 * kMiB - 16 * 4));
        EXPECT_TRUE(isHier(16, 3, 1024 * kMiB));
        EXPECT_FALSE(isHier(16, 3, 1024 * kMiB + 16 * 4));
        // From 4 nodes it runs to 512 MiB.
        EXPECT_TRUE(isHier(16, 4, 512 * kMiB));
        EXPECT_FALSE(isHier(16, 4, 512 * kMiB + 16 * 4));
        // Above 16 ranks the window starts at 16 MiB.
        EXPECT_TRUE(isHier(32, 4, 16 * kMiB));
        EXPECT_FALSE(isHier(32, 4, 16 * kMiB - 32 * 4));
        // A table without a hierarchical window never takes it.
        table.ddaAgHierMaxBytes = 0;
        table.ddaAgHierManyNodesMaxBytes = 0;
        EXPECT_FALSE(isHier(16, 1, 64 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// Selects a 64 MiB AllGather on 16 ranks, inside the hierarchical window, with the hierarchical tier eligible.
static int SelectAllGatherInDdaFabricHierWindow() {
  ScopedHook hierEligible(g_allGatherDdaFabricHierEligible,
                          [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
  rcclArchThresholds table = *Gfx1250Table();
  table.ddaAgHierMinBytes = 32 * kMiB;
  table.ddaAgHierMaxBytes = 1024 * kMiB;
  ncclComm* comm = MakeArDdaComm(16);
  comm->archThresholds = &table;
  comm->nNodes = 1;
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, 64 * kMiB / sizeof(float) / 16, ncclFloat32,
                                              /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                              &decision));
  DeleteCommWithArch(comm);
  return decision.algo;
}

// The hierarchical window steps aside when the user sets any DDA threshold, so RCCL_DDA_*_THRESHOLD keep their
// meaning: with all of them 0, an unregistered AllGather skips DDA as before.
TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricHierYieldsToVmmThresholdEnv) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricHierYieldsToVmmThresholdEnv",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_THRESHOLD", int64_t(0));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER, SelectAllGatherInDdaFabricHierWindow());
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricHierYieldsToLLThresholdEnv) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricHierYieldsToLLThresholdEnv",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL_THRESHOLD", int64_t(0));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER, SelectAllGatherInDdaFabricHierWindow());
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricHierYieldsToLL128ThresholdEnv) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricHierYieldsToLL128ThresholdEnv",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL128_THRESHOLD", int64_t(0));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER, SelectAllGatherInDdaFabricHierWindow());
      });
}

// Without an env threshold the same call takes the hierarchical tier, so the env alone turns it off above.
TEST(WrapMicrotestIsolated, SelectAllGather_DdaFabricHierWithoutThresholdEnv) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DdaFabricHierWithoutThresholdEnv",
      []() {
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_HIER, SelectAllGatherInDdaFabricHierWindow());
      });
}

// An explicit RCCL_FORCE_CE=1 still forces CE-Scratch where the table does not.
TEST(WrapMicrotestIsolated, SelectAllGather_ExplicitForceCeForcesCeScratch) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_ExplicitForceCeForcesCeScratch",
      []() {
        SetMicroEnv("RCCL_FORCE_CE", "1");
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        // RCCL_FORCE_CE=1 satisfies the prereq gate; also need ceNonRegMax[AG]>0 for the window.
        rcclArchThresholds table = MakeCeScratchTable(/*forceCeScratch=*/false);
        table.ceNonRegMax[ncclFuncAllGather] = 64;
        uint8_t scratch[64];
        ncclComm* comm = MakeCeScratchComm("gfx1250", &table, scratch, sizeof(scratch));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_SCRATCH, SelectAllGatherAlgo(comm));
        DeleteCommWithArch(comm);
      });
}

namespace {
// Cost table offering every algorithm/protocol (Ring cheapest), as topoGetAlgoInfo sees it.
struct CostTable {
  float t[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  CostTable() {
    for (auto& row : t)
      for (float& v : row) v = 2.0f;
  }
};

int AlgoAfterUpdate(ncclComm* comm, ncclFunc_t func, size_t nBytes, CostTable& table) {
  ncclTaskColl info{};
  info.func = func;
  info.algorithm = NCCL_ALGO_RING;
  info.protocol = NCCL_PROTO_LL128;
  rcclUpdateCollectiveAlgorithm(comm, nBytes, &info, table.t);
  return info.algorithm;
}

// Single-node comm on `arch`; gfx1250 gets the arch table.
ncclComm* MakeTuningComm(int nRanks, const char* arch = "gfx1250") {
  ncclComm* comm = MakeCommWithArch(arch);
  comm->nRanks = nRanks;
  comm->nNodes = 1;
  if (std::strcmp(arch, "gfx1250") == 0) comm->archThresholds = Gfx1250Table();
  return comm;
}
}  // namespace

// AICOMRCCL-1756: gfx1250 AllReduce on 8+ ranks runs Tree up to nRanks x 1 MiB.
TEST(WrapMicrotestIsolated, UpdateCollectiveAlgorithm_Gfx1250SmallAllReduceTakesTree) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveAlgorithm_Gfx1250SmallAllReduceTakesTree",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        CostTable table;
        for (int nRanks : {8, 32}) {
          ncclComm* comm = MakeTuningComm(nRanks);
          const size_t cap = (size_t)nRanks * kMiB;
          EXPECT_EQ(NCCL_ALGO_TREE, AlgoAfterUpdate(comm, ncclFuncAllReduce, cap, table)) << nRanks;
          EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, cap + 1, table)) << nRanks;
          DeleteCommWithArch(comm);
        }
      });
}

// Each guard on its own: below 8 ranks, more than one node, no arch table, another
// arch, another collective, or Tree LL / LL128 missing from the cost table all keep Ring.
TEST(WrapMicrotestIsolated, UpdateCollectiveAlgorithm_TreeOnlyWhenEveryGuardHolds) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveAlgorithm_TreeOnlyWhenEveryGuardHolds",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        CostTable table;
        ncclComm* comm = MakeTuningComm(4);
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "4 ranks";
        comm->nRanks = 8;
        EXPECT_EQ(NCCL_ALGO_TREE, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "control";
        comm->nNodes = 2;
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "2 nodes";
        comm->nNodes = 1;
        comm->archThresholds = nullptr;
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "no arch table";
        comm->archThresholds = Gfx1250Table();
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllGather, 1024, table)) << "AllGather";
        table.t[NCCL_ALGO_TREE][NCCL_PROTO_LL] = NCCL_ALGO_PROTO_IGNORE;
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "no Tree LL";
        table.t[NCCL_ALGO_TREE][NCCL_PROTO_LL] = 2.0f;
        table.t[NCCL_ALGO_TREE][NCCL_PROTO_LL128] = NCCL_ALGO_PROTO_IGNORE;
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "no Tree LL128";
        table.t[NCCL_ALGO_TREE][NCCL_PROTO_LL128] = 2.0f;
        table.t[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] = NCCL_ALGO_PROTO_IGNORE;
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table)) << "no Tree Simple";
        DeleteCommWithArch(comm);
        CostTable full;
        comm = MakeTuningComm(8, "gfx950");
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, full)) << "gfx950";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveAlgorithm_NcclAlgoEnvKeepsRing) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveAlgorithm_NcclAlgoEnvKeepsRing",
      []() {
        SetMicroEnv("NCCL_ALGO", "Ring");
        CostTable table;
        ncclComm* comm = MakeTuningComm(8);
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table));
        DeleteCommWithArch(comm);
      });
}

// With NCCL_PROTO set the protocol hook leaves Ring's protocol in place, so the
// switch to Tree must not happen either.
TEST(WrapMicrotestIsolated, UpdateCollectiveAlgorithm_NcclProtoEnvKeepsRing) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveAlgorithm_NcclProtoEnvKeepsRing",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnv("NCCL_PROTO", "Simple,LL,LL128");
        CostTable table;
        ncclComm* comm = MakeTuningComm(8);
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 1024, table));
        DeleteCommWithArch(comm);
      });
}

namespace {
int CappedChannels(ncclComm* comm, ncclFunc_t func, int proto, size_t perRank) {
  ncclTaskColl info{};
  info.func = func;
  info.algorithm = NCCL_ALGO_RING;
  info.protocol = proto;
  int nc = 192;
  rcclUpdateCollectiveChannels(comm, perRank * (size_t)comm->nRanks, &info, nc);
  return nc;
}
}  // namespace

// Ring Simple ReduceScatter between 8 and 32 MiB per rank runs on 128 channels on
// 8+ rank single-node gfx1250 comms.
TEST(WrapMicrotestIsolated, UpdateCollectiveChannels_ReduceScatterSimpleBand) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveChannels_ReduceScatterSimpleBand",
      []() {
        ncclComm* comm = MakeTuningComm(16);
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 8 * kMiB));
        EXPECT_EQ(128, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 8 * kMiB + 16));
        EXPECT_EQ(128, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 32 * kMiB));
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 32 * kMiB + 16));
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_LL128, 16 * kMiB)) << "LL128";
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncAllGather, NCCL_PROTO_SIMPLE, 16 * kMiB)) << "AllGather";
        comm->nNodes = 2;
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 16 * kMiB)) << "2 nodes";
        comm->nNodes = 1;
        comm->nRanks = 4;
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 16 * kMiB)) << "4 ranks";
        DeleteCommWithArch(comm);
        comm = MakeTuningComm(16, "gfx950");
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 16 * kMiB)) << "gfx950";
        DeleteCommWithArch(comm);
      });
}

// A user channel count (NCCL_MAX_NCHANNELS or NCCL_MIN_NCHANNELS) turns the cap off.
TEST(WrapMicrotestIsolated, UpdateCollectiveChannels_UserChannelCountTurnsItOff) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveChannels_UserChannelCountTurnsItOff",
      []() {
        ncclComm* comm = MakeTuningComm(16);
        g_paramMaxNchannels = 192;
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 16 * kMiB));
        g_paramMaxNchannels = -2;
        g_paramMinNchannels = 64;
        EXPECT_EQ(192, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 16 * kMiB));
        g_paramMinNchannels = -2;
        EXPECT_EQ(128, CappedChannels(comm, ncclFuncReduceScatter, NCCL_PROTO_SIMPLE, 16 * kMiB)) << "control";
        DeleteCommWithArch(comm);
      });
}

// CE registered via symmetric windows (branch #3): distinct from the
// force-scratch test above by leaving ceScratch/ddaScratch at their
// defaults (unset) so branch #2 can't fire, and instead making ceAvailable
// (a different seam) true.
TEST(WrapMicrotestIsolated, SelectAllGather_CeRegisteredViaSymmetricWindowsChosen) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CeRegisteredViaSymmetricWindowsChosen",
      []() {
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        // nullptr buffers yield ncclSymSendNonregRecvNonreg by default; override to
        // ncclSymSendNonregRecvReg so rcclAllGatherCeRegisteredWindowTab passes the
        // recv-registered check (Branch #3 now requires both CTAPolicy=ZERO and a
        // registered recv window after the OR->AND change in this PR).
        ScopedHook regType(g_getSymRegType,
            [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
              *out = ncclSymSendNonregRecvReg;
              return ncclSuccess;
            });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks = 1;
        comm->nNodes = 1;
        // rccl_arch_thresholds_fakes.cc returns nullptr from rcclGetArchThresholds
        // (the real .cc is not linked into rccl-UnitTestsMicroWrap).  When the table is
        // nullptr rcclCeRegMaxTab() returns 0, which makes rcclAllGatherCeRegisteredWindowTab
        // return false and prevents Branch #3 from firing.  Supply a minimal table
        // directly so extAlgoArchTable() short-circuits to comm->archThresholds.
        rcclArchThresholds archTab{};
        // Cap below the 32-byte message (1 rank * 8 * sizeof(float32)) so that
        // !symEligible && window is false in both halves; only ctaZero distinguishes
        // them. kThreshUnlimited would let the !symEligible path fire even at
        // CTAPolicy=0 and break the EXPECT_NE below.
        archTab.ceRegMax[ncclFuncAllGather] = 16;
        // ceRegMin stays 0: no lower bound
        comm->archThresholds = &archTab;
        // Branch #3 requires both CTAPolicy=ZERO and a registered recv window.
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);

        // ...and the CTA-policy conjunct itself: same everything, policy back
        // at its default, so CE must NOT be selected. Without this half, a
        // mutant dropping the new conjunct would go unnoticed.
        comm->config.CTAPolicy = 0;
        rcclCollDecision noPolicy{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &noPolicy));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, noPolicy.algo)
            << "CE via symmetric windows must require CTA_POLICY_ZERO";
        DeleteCommWithArch(comm);
      });
}

// Hierarchical CE (branch #3.5) needs none of the hierarchical AllGather
// sub-communicators, which are only built on 8+ nodes. A 2-node comm has none,
// and both the report and the live decision must still name CE without touching
// them. The control proves the decision came from the hierarchical CE branch.
TEST(WrapMicrotestIsolated, SelectAllGather_HierCeWithoutHierarchicalSubComms) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierCeWithoutHierarchicalSubComms",
      []() {
        g_hierCeAvailableValue = true;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 16;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        ASSERT_EQ(nullptr, comm->hierarchicalInterComm);
        ASSERT_EQ(nullptr, comm->hierarchicalIntraComm);
        for (bool query : {true, false}) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/1024, ncclFloat32,
                                                     /*stream=*/nullptr, query, /*graphCapturingHint=*/false,
                                                     &decision));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo) << "query=" << query;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol) << "query=" << query;
          EXPECT_EQ(0, decision.nMaxChannels) << "query=" << query;
        }

        g_hierCeAvailableValue = false;
        rcclCollDecision control{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/1024, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &control));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, control.algo);
        DeleteCommWithArch(comm);
      });
}

// The AlltoAll twin of the test above, for rcclSelectAlltoAll branch (5).
TEST(WrapMicrotestIsolated, SelectAlltoAll_HierCeWithoutHierarchicalSubComms) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_HierCeWithoutHierarchicalSubComms",
      []() {
        g_hierCeAvailableValue = true;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 16;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        ASSERT_EQ(nullptr, comm->hierarchicalInterComm);
        ASSERT_EQ(nullptr, comm->hierarchicalIntraComm);
        for (bool query : {true, false}) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, nullptr, nullptr, /*count=*/1024, ncclFloat32,
                                                    /*stream=*/nullptr, query, /*graphCapturingHint=*/false,
                                                    &decision));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo) << "query=" << query;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol) << "query=" << query;
          EXPECT_EQ(0, decision.nMaxChannels) << "query=" << query;
        }

        g_hierCeAvailableValue = false;
        rcclCollDecision control{};
        EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, nullptr, nullptr, /*count=*/1024, ncclFloat32,
                                                  /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                  &control));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, control.algo);
        DeleteCommWithArch(comm);
      });
}

// RCCL skips hierarchical CE entirely while capturing (rccl_wrap.cc
// !ceCapturing && ncclHierCeAvailable). NCCL instead keeps hier CE selected
// and forces numCtx=1. This pins the skip so a later policy change is
// deliberate.
TEST(WrapMicrotestIsolated, SelectAllGather_CaptureExcludesHierarchicalCe) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_CaptureExcludesHierarchicalCe",
      []() {
        g_hierCeAvailableValue = true;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 16;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision captured{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/1024, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/true,
                                                   &captured));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, captured.algo);
        rcclCollDecision live{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/1024, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &live));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, live.algo);
        g_hierCeAvailableValue = false;
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_CaptureExcludesHierarchicalCe) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_CaptureExcludesHierarchicalCe",
      []() {
        g_hierCeAvailableValue = true;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 2;
        comm->nRanks = 16;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision captured{};
        EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, nullptr, nullptr, /*count=*/1024, ncclFloat32,
                                                  /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/true,
                                                  &captured));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, captured.algo);
        rcclCollDecision live{};
        EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, nullptr, nullptr, /*count=*/1024, ncclFloat32,
                                                  /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                  &live));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, live.algo);
        g_hierCeAvailableValue = false;
        DeleteCommWithArch(comm);
      });
}

// Complementary proof for AllGather's own CE-registered check (a separate
// hasSysmemSegment computation from rcclSelectAllReduce's).
TEST(WrapMicrotestIsolated, SelectAllGather_SysmemSegmentBlocksCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_SysmemSegmentBlocksCeRegistered",
      []() {
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        int sendBuffer = 0, recvBuffer = 0;
        TestDevrWindows registered(comm, &sendBuffer, true, &recvBuffer, false);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, &sendBuffer, &recvBuffer, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// hasSysmemSegment's `||` has two disjuncts. The test above drives the send
// side; this one gives only the receive window a sysmem segment and proves the
// second operand independently.
TEST(WrapMicrotestIsolated, SelectAllGather_RecvWinSysmemSegmentBlocksCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_RecvWinSysmemSegmentBlocksCeRegistered",
      []() {
        int sendSentinel = 0, recvSentinel = 0;
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        TestDevrWindows registered(comm, &sendSentinel, false, &recvSentinel, true);
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, &sendSentinel, &recvSentinel, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Force-scratch's own conjuncts (comm->ddaScratch != nullptr, totalBytes <=
// ddaScratchBytes) had only ever been proven true (CeForceScratchChosen
// above); this proves ddaScratch==nullptr correctly blocks it even though
// every other force-scratch input stays eligible.
TEST(WrapMicrotestIsolated, SelectAllGather_ForceScratchBlockedWhenScratchBufferAbsent) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_ForceScratchBlockedWhenScratchBufferAbsent",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        // comm->ddaScratch left at its zero-init default (nullptr).
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Complementary proof: ddaScratch is present, but totalBytes exceeds
// ddaScratchBytes -- the size guard, not buffer presence, is what blocks it
// here.
TEST(WrapMicrotestIsolated, SelectAllGather_ForceScratchBlockedWhenMessageExceedsScratchCapacity) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_ForceScratchBlockedWhenMessageExceedsScratchCapacity",
      []() {
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        uint8_t scratch[64];
        comm->ddaScratch = scratch;
        comm->ddaScratchBytes = sizeof(scratch); // 64 bytes
        rcclCollDecision decision{};
        // totalBytes = nRanks(1) * sendcount(1024) * sizeof(float32)(4) = 4096, > 64.
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/1024, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Symmetric, reported: only surfaces in query mode, and only after CE
// registered has already been ruled out (both CE seams left at their
// default false here).
TEST(WrapMicrotestIsolated, SelectAllGather_SymmetricReportedWhenQueryAndEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_SymmetricReportedWhenQueryAndEligible",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllGather, ncclSymkKernelId_AllGather_LL, /*maxChannels=*/4));
        ScopedHook kernelIsLL(g_symkKernelIdIsLL, [](int) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        comm->symmetricSupport = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        EXPECT_EQ(NCCL_PROTO_LL, decision.protocol);
        EXPECT_EQ(4, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// Complementary proof: symEligible is true (so this block is entered at
// all), but rcclSymkQuery itself returns false (g_symkAvailable left at its
// default) -- must fall through to whatever's next (here, the plain-kernel
// fallback) rather than reporting RCCL_SYMMETRIC. This distinguishes "block
// entered" from "block's own query succeeded", never proven separately
// before.
TEST(WrapMicrotestIsolated, SelectAllGather_SymmetricEligibleButSymkQueryFailsFallsThrough) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_SymmetricEligibleButSymkQueryFailsFallsThrough",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        // g_symkAvailable left at its default (false) -> rcclSymkQuery returns false.
        ncclComm* comm = MakeSelectComm(); // not Direct-eligible -> falls all the way to plain kernel
        comm->symmetricSupport = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo); // plain-kernel placeholder, not overwritten by symk
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_DirectChosenWhenEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_DirectChosenWhenEligible",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1; // auto threshold -> 8MiB
        comm->nRanks = 8; // rankMultiple == 0
        comm->p2pnChannels = 17;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(17, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_PlainKernelFallbackReportsGetAlgoInfoResultInQueryMode) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_PlainKernelFallbackReportsGetAlgoInfoResultInQueryMode",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_TREE;
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 5;
          return ncclSuccess;
        });
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t func, size_t count, ncclDataType_t type, int protocol,
                             int nMaxChannels) {
          EXPECT_EQ(ncclFuncAllGather, func);
          EXPECT_EQ(8u, count);
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(NCCL_PROTO_LL128, protocol);
          EXPECT_EQ(5, nMaxChannels);
          return 38;
        });
        ncclComm* comm = MakeSelectComm(); // not a DDA/Direct-eligible arch
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ(NCCL_ALGO_TREE, decision.algo);
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(38, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclSelectReduceScatter in rccl_wrap.cc. Own priority order: symmetric
// eligibility (op sum OR avg -- distinct from AllReduce's sum-only) -> CE
// 2-shot once staging exists -> CE registered while staging is still null, so
// enqueue allocates it -> DDA (gfx1250 fabric may preempt symmetric
// eligibility, IPC stays strictly gated on !symEligible) -> Hierarchical ->
// Direct -> CE registered -> symmetric (reported) -> plain kernel. The CE
// steps have their own section further down this file; every test below
// leaves RCCL_CE_REDUCESCATTER at its 0 default, which is what keeps them out
// of these cases.
// ===========================================================================

TEST(WrapMicrotestIsolated, SelectReduceScatter_SymmetricGatedOnSumOrAvgOpOnly) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymmetricGatedOnSumOrAvgOpOnly",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclProd, /*query=*/false, &decision));
        // query=false returns right after rccl_wrap.cc:1291's unconditional
        // `decision->algo = NCCL_ALGO_RING;`, before the query-only
        // getAlgoInfo block -- so the exact value is deterministic, not just
        // "not symmetric" (which every other wrong branch would also satisfy).
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Both accepted ops actually reach symmetric -- distinct from AllReduce,
// where only sum is accepted (see rcclSelectAllReduce's own gate test).
TEST(WrapMicrotestIsolated, SelectReduceScatter_SymmetricAcceptsSumOrAvg) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymmetricAcceptsSumOrAvg",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx942"); // not gfx1250 -- DDA can't preempt here
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision sumDecision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &sumDecision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, sumDecision.algo);
        rcclCollDecision avgDecision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclAvg, /*query=*/false, &avgDecision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, avgDecision.algo);
        DeleteCommWithArch(comm);
      });
}

namespace {
constexpr int kRsSymmetric = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;

// One rank, so totalBytes is recvcount * sizeof(type).
int SelectRsSymAlgo(ncclComm* comm, ncclDataType_t type, ncclRedOp_t op, size_t totalBytes) {
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, totalBytes / ncclTypeSize(type), type, op,
                                                  /*query=*/false, &decision));
  return decision.algo;
}

// A table whose only RS symk bounds are the ones under test.
void InitRsSymTable(rcclArchThresholds* t, size_t symMin, size_t symMinNoDda = 0) {
  *t = rcclArchThresholds{};
  t->symMinR2[ncclFuncReduceScatter] = symMin;
  t->symMinR2NoDda[ncclFuncReduceScatter] = symMinNoDda;
  t->symMaxR2[ncclFuncReduceScatter] = kThreshUnlimited;
}
}  // namespace

// fp8 Sum leaves symk under the gfx1250 DPX table; fp8 Avg keeps it, since its ring path pre-scales in fp8.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Gfx1250DpxKeepsFp8SumOffSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_Gfx1250DpxKeepsFp8SumOffSymmetric",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        static rcclArchThresholds spx{};
        static rcclArchThresholds dpx{};
        InitRsSymTable(&spx, 0);
        InitRsSymTable(&dpx, 0);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &spx;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &dpx;
        const size_t bytes = 64u << 20;
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e4m3, ncclSum, bytes));
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e5m2, ncclSum, bytes));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e4m3, ncclAvg, bytes));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, bytes));
        comm->archThresholds = &spx;  // the SPX table keeps fp8 on symk
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e4m3, ncclSum, bytes));
        DeleteCommWithArch(comm);
      });
}

// symMinR2 bounds the calls the DDA tiers can take (ungrouped Sum); Avg and grouped calls use symMinR2NoDda, and a
// table that leaves it 0 applies symMinR2 to them too.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SymMinR2NoDdaBoundsAvgAndGroupedCalls) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymMinR2NoDdaBoundsAvgAndGroupedCalls",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        static rcclArchThresholds spx{};
        static rcclArchThresholds dpx{};
        InitRsSymTable(&spx, 32u << 20);
        InitRsSymTable(&dpx, 32u << 20, 2u << 20);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &spx;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &dpx;
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 4u << 20));  // no DDA fabric: 2M
        comm->ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);  // DDA can take Sum
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 4u << 20));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 64u << 20));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 4u << 20));
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 1u << 20));
        ncclGroupDepth = 1;  // DDA is off inside a group
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 4u << 20));
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 1u << 20));
        ncclGroupDepth = 0;
        // Sum that DDA declines keeps the 2M symMinR2NoDda bound too.
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat64, ncclSum, 4u << 20));          // not a DDA type
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, (4u << 20) + 2));   // shard not 16 B
        comm->ddaDisabledAfterAbort = true;
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 4u << 20));
        comm->ddaDisabledAfterAbort = false;
        comm->archThresholds = &spx;  // symMinR2NoDda left 0: symMinR2 bounds Avg too
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 4u << 20));
        DeleteCommWithArch(comm);
      });
}

// RCCL_DDA_ENABLE=0: Sum cannot take DDA, so it keeps the 2M symMinR2NoDda bound. A separate test because the
// param is cached on first read.
TEST(WrapMicrotestIsolated, SelectReduceScatter_DdaDisabledSumUsesSymMinR2NoDda) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DdaDisabledSumUsesSymMinR2NoDda",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        g_loadParam = ForceParam("RCCL_DDA_ENABLE", 0);
        static rcclArchThresholds dpx{};
        InitRsSymTable(&dpx, 32u << 20, 2u << 20);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &dpx;
        comm->ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 4u << 20));
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 1u << 20));
        DeleteCommWithArch(comm);
      });
}

// An explicit RCCL_SYM_K_MIN_BYTES overrides the table bound for every op, Avg included.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SymKMinBytesEnvOverridesSymMinR2NoDda) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymKMinBytesEnvOverridesSymMinR2NoDda",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        g_loadParam = ForceParam("RCCL_SYM_K_MIN_BYTES", 32 * kMiB);
        static rcclArchThresholds dpx{};
        InitRsSymTable(&dpx, 0, 2u << 20);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &dpx;
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 4u << 20));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 64u << 20));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e4m3, ncclSum, 64u << 20));  // explicit window wins
        DeleteCommWithArch(comm);
      });
}

// RCCL_IGNORE_ARCH_TABLE=1 nulls the table, so neither DPX rule applies and forced sweeps still reach symk fp8.
TEST(WrapMicrotestIsolated, SelectReduceScatter_IgnoreArchTableKeepsFp8OnSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_IgnoreArchTableKeepsFp8OnSymmetric",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        g_loadParam = ForceParam("RCCL_IGNORE_ARCH_TABLE", 1);
        static rcclArchThresholds dpx{};
        InitRsSymTable(&dpx, 32u << 20);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &dpx;
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e4m3, ncclSum, 64u << 20));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclSum, 4u << 20));
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 4u << 20));
        DeleteCommWithArch(comm);
      });
}

// On large comms symMinR2LargeCommPerRank scales the RS symk bound by nRanks; smaller comms keep symMinR2.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SymMinR2LargeCommPerRankScalesWithRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymMinR2LargeCommPerRankScalesWithRanks",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        static rcclArchThresholds dpx{};
        InitRsSymTable(&dpx, 32u << 20);
        dpx.symMinR2LargeCommPerRank[ncclFuncReduceScatter] = 1u << 20;
        dpx.rankScaledMinRanks = 8;
        dpx.rankScaledMaxBytes = 256u << 20;
        dpx.ddaLargeCommMinRanks = 16;
        dpx.ddaLargeCommMaxRanks = 1024;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &dpx;
        comm->ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);  // DDA can take Sum
        auto algo = [&](size_t totalBytes) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr,
                                                          totalBytes / sizeof(float) / (size_t)comm->nRanks,
                                                          ncclFloat32, ncclSum, /*query=*/false, &decision));
          return decision.algo;
        };
        comm->nRanks = 16;  // 16 x 1M = 16M
        EXPECT_NE(kRsSymmetric, algo(8 * kMiB));
        EXPECT_EQ(kRsSymmetric, algo(16 * kMiB));
        comm->nRanks = 64;  // 64 x 1M = 64M, above the 32M total
        EXPECT_NE(kRsSymmetric, algo(32 * kMiB));
        EXPECT_EQ(kRsSymmetric, algo(64 * kMiB));
        comm->nRanks = 8;   // below ddaLargeCommMinRanks: the 32M total
        EXPECT_NE(kRsSymmetric, algo(16 * kMiB));
        EXPECT_EQ(kRsSymmetric, algo(32 * kMiB));
        DeleteCommWithArch(comm);
      });
}

// The AllGather LL cap: the total below ddaLargeCommMinRanks, nRanks x the large-comm entry from it.
TEST(WrapMicrotestIsolated, DdaTierCaps_AllGatherLLLargeCommPerRank) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaTierCaps_AllGatherLLLargeCommPerRank",
      []() {
        static rcclArchThresholds t{};
        t.ddaLLMax[ncclFuncAllGather] = 512 * kKiB;
        t.ddaLargeCommLLMaxPerRank[ncclFuncAllGather] = 8 * kKiB;
        t.rankScaledMinRanks = 8;
        t.rankScaledMaxBytes = 256 * kMiB;
        t.ddaLargeCommMinRanks = 16;
        t.ddaLargeCommMaxRanks = 1024;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = &t;
        comm->nRanks = 4;
        EXPECT_EQ(512 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAllGather));
        comm->nRanks = 12;
        EXPECT_EQ(512 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAllGather));
        comm->nRanks = 16;
        EXPECT_EQ(128 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAllGather));
        comm->nRanks = 32;
        EXPECT_EQ(256 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAllGather));
        DeleteCommWithArch(comm);
      });
}

// gfx942/gfx950 resolve the same table for every partition; the fp8 Sum rule must not apply there.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SharedTableArchKeepsSymmetricRules) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SharedTableArchKeepsSymmetricRules",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        static rcclArchThresholds shared{};
        InitRsSymTable(&shared, 32u << 20);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &shared;
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &shared;
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->archThresholds = &shared;
        EXPECT_EQ(kRsSymmetric, SelectRsSymAlgo(comm, ncclFloat8e4m3, ncclSum, 64u << 20));
        EXPECT_NE(kRsSymmetric, SelectRsSymAlgo(comm, ncclBfloat16, ncclAvg, 4u << 20));
        DeleteCommWithArch(comm);
      });
}

// fp8 Sum/Avg widening (RCCL_FP8_WIDEN_REDUCESCATTER) replaces only the ring fallback, and only on an ungrouped call
// when every rank is blocking and the comm has at least comm->fp8RsWidenMinRanks ranks (RCCL_FP8_RS_WIDEN_MIN_RANKS,
// default 0 = off, agreed across ranks at init).
namespace {
int SelectRsAlgo(ncclComm* comm, ncclDataType_t type, ncclRedOp_t op, size_t recvcount = 8) {
  rcclCollDecision decision{};
  EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, recvcount, type, op, /*query=*/false,
                                                  &decision));
  return decision.algo;
}
ncclComm* MakeFp8WidenComm(const char* arch = "gfx942", int nRanks = 4) {
  ncclComm* comm = MakeCommWithArch(arch);
  comm->nRanks = nRanks;
  comm->nNodes = 1;
  comm->config.blocking = 1;
  comm->allRanksBlocking = true;
  comm->fp8RsWidenMinRanks = 3;  // a low agreed threshold, so a 4-rank comm widens
  return comm;
}
constexpr int kFp8Wide = (int)rcclAddonAlgos_t::RCCL_FP8_WIDEN_REDUCESCATTER;
}  // namespace

TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8SumAvgWidenInsteadOfTheRing) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8SumAvgWidenInsteadOfTheRing", []() {
    ncclComm* comm = MakeFp8WidenComm();
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat32, ncclSum));
    for (ncclDataType_t type : {ncclFloat8e4m3, ncclFloat8e5m2}) {
      EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, type, ncclSum)) << type;
      EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, type, ncclAvg)) << type;
      EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, type, ncclMax)) << type;
      EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, type, ncclProd)) << type;
    }
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum, /*recvcount=*/0));
    DeleteCommWithArch(comm);
  });
}

// The selector reads the threshold agreed at init, not this rank's env value.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8WidenFollowsTheAgreedRankThreshold) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8WidenFollowsTheAgreedRankThreshold", []() {
    // This rank's env says off; the agreed value is what counts.
    g_loadParam = ForceParam("RCCL_FP8_RS_WIDEN_MIN_RANKS", int64_t(0));
    ncclComm* comm = MakeFp8WidenComm();
    comm->nRanks = 2;
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    comm->nRanks = 3;
    EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    comm->fp8RsWidenMinRanks = 8;
    comm->nRanks = 4;
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    comm->nRanks = 8;
    EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    comm->fp8RsWidenMinRanks = 0;
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    DeleteCommWithArch(comm);
  });
}

// rcclAgreeFp8RsWiden: off if any rank is off, else the highest threshold and the smallest scratch.
TEST(WrapMicrotest, AgreeFp8RsWidenTakesTheSafestValues) {
  auto agree = [](std::vector<int64_t> minRanks, std::vector<int64_t> scratchMb, int64_t* mr, size_t* sm) {
    return rcclAgreeFp8RsWiden(
        (int)minRanks.size(), [&](int r) { return minRanks[r]; }, [&](int r) { return scratchMb[r]; }, mr, sm);
  };
  int64_t mr = -1;
  size_t sm = 0;
  EXPECT_TRUE(agree({3, 3, 3}, {256, 256, 256}, &mr, &sm));
  EXPECT_EQ(3, mr);
  EXPECT_EQ(size_t(256) << 20, sm);
  EXPECT_FALSE(agree({3, 16, 3}, {256, 64, 512}, &mr, &sm));
  EXPECT_EQ(16, mr);
  EXPECT_EQ(size_t(64) << 20, sm);
  EXPECT_FALSE(agree({3, 0, 16}, {256, 256, 256}, &mr, &sm));
  EXPECT_EQ(0, mr);  // one rank off: all off
  EXPECT_FALSE(agree({0, -2, 0}, {0, 256, 256}, &mr, &sm));
  EXPECT_EQ(0, mr);
  EXPECT_EQ(size_t(1) << 20, sm);  // at least 1 MiB
  EXPECT_TRUE(agree({4}, {int64_t(1) << 40}, &mr, &sm));
  EXPECT_EQ(size_t(1) << 40, sm);  // capped at 1 TiB so the shift cannot overflow
}

// rcclFp8RsWidenTwoLevelAllowed: the two-level path needs the same rank count on every node and one rank per process;
// a process is a (hostHash, pidHash) pair, so equal pid hashes on different hosts are different processes.
TEST(WrapMicrotest, Fp8RsWidenTwoLevelNeedsEvenNodesAndOneRankPerProcess) {
  auto allowed = [](int minLocal, int maxLocal, std::vector<uint64_t> hosts, std::vector<uint64_t> pids) {
    return rcclFp8RsWidenTwoLevelAllowed(
        (int)hosts.size(), minLocal, maxLocal, [&](int r) { return hosts[r]; }, [&](int r) { return pids[r]; });
  };
  // 2 nodes x 2 ranks, one process each.
  EXPECT_TRUE(allowed(2, 2, {1, 1, 2, 2}, {10, 11, 12, 13}));
  // The same pid hash on two hosts is two processes.
  EXPECT_TRUE(allowed(2, 2, {1, 1, 2, 2}, {10, 11, 10, 11}));
  // Uneven nodes.
  EXPECT_FALSE(allowed(1, 3, {1, 1, 1, 2}, {10, 11, 12, 13}));
  // One process driving two ranks, anywhere in the comm.
  EXPECT_FALSE(allowed(2, 2, {1, 1, 2, 2}, {10, 11, 12, 12}));
  EXPECT_FALSE(allowed(4, 4, {1, 1, 1, 1}, {10, 10, 10, 10}));
  // A single rank.
  EXPECT_TRUE(allowed(1, 1, {1}, {10}));
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8WidenNeedsAnUngroupedCall) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8WidenNeedsAnUngroupedCall", []() {
    ncclComm* comm = MakeFp8WidenComm();
    ncclGroupDepth = 1;
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    ncclGroupDepth = 0;
    EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    DeleteCommWithArch(comm);
  });
}

// Whether to widen is a per-communicator choice agreed at init. A rank's own blocking setting would send ranks with a
// non-blocking config down the fp8 ring while the others run the float collective, which hangs the communicator.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8WidenNeedsEveryRankBlocking) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8WidenNeedsEveryRankBlocking", []() {
    ncclComm* comm = MakeFp8WidenComm();
    // This rank is blocking but another rank is not: every rank must agree on the fp8 ring.
    comm->config.blocking = 1;
    comm->allRanksBlocking = false;
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    // The local setting alone must not turn widening on or off.
    comm->config.blocking = 0;
    EXPECT_EQ(NCCL_ALGO_RING, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    comm->allRanksBlocking = true;
    comm->config.blocking = 1;
    EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8SymmetricKeepsPriorityOverWidening) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8SymmetricKeepsPriorityOverWidening", []() {
    ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                              size_t, const void*, void*, bool) { return true; });
    ncclComm* comm = MakeFp8WidenComm();
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8DdaKeepsPriorityOverWidening) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8DdaKeepsPriorityOverWidening", []() {
    g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(1));
    ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                          [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
    ScopedHook llBlocks(g_reduceScatterDdaFabricLLBlocks,
                        [](ncclComm*, size_t, ncclDataType_t) -> uint32_t { return 1; });
    ncclComm* comm = MakeFp8WidenComm("gfx1250");
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    DeleteCommWithArch(comm);
  });
}

// With NCCL_ALGO set the backends are skipped, and widening still replaces the forced fp8 kernel; the inner float
// call honors NCCL_ALGO.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Fp8WidensWithNcclAlgoSet) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_Fp8WidensWithNcclAlgoSet", []() {
    SetMicroEnv("NCCL_ALGO", "Ring");
    ncclComm* comm = MakeFp8WidenComm();
    EXPECT_EQ(kFp8Wide, SelectRsAlgo(comm, ncclFloat8e4m3, ncclSum));
    DeleteCommWithArch(comm);
  });
}

namespace real_arch_thresholds {
// The real tables, namespaced so they do not collide with fakes/rccl_arch_thresholds_fakes.cc.
#include "rccl_arch_thresholds.cc"
}  // namespace real_arch_thresholds

// The shipped gfx1250 DPX table: AllGather LL cap per rank count, and the ReduceScatter symk bounds it sets.
TEST(WrapMicrotestIsolated, Gfx1250DpxTable_AllGatherLLCapAndReduceScatterSymkBounds) {
  RUN_ISOLATED_TEST(
      "Wrap_Gfx1250DpxTable_AllGatherLLCapAndReduceScatterSymkBounds",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        const rcclArchThresholds* dpx =
            real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        ASSERT_NE(nullptr, dpx);
        g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = dpx;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = dpx;
        comm->ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);  // DDA can take Sum
        // The 512K total holds below the large-comm range (12 ranks included); from 16, nRanks x 8K.
        const std::pair<int, size_t> agLLCap[] = {
            {4, 512 * kKiB}, {8, 512 * kKiB}, {12, 512 * kKiB}, {16, 128 * kKiB}, {32, 256 * kKiB}};
        for (const auto& [nRanks, cap] : agLLCap) {
          comm->nRanks = nRanks;
          EXPECT_EQ(cap, rcclDdaLLThreshold(comm, ncclFuncAllGather)) << nRanks << " ranks";
        }
        auto rsAlgo = [&](ncclDataType_t type, ncclRedOp_t op, size_t totalBytes) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr,
                                                          totalBytes / ncclTypeSize(type) / (size_t)comm->nRanks, type,
                                                          op, /*query=*/false, &decision));
          return decision.algo;
        };
        comm->nRanks = 16;  // symMinR2LargeCommPerRank: 16 x 1M
        EXPECT_NE(kRsSymmetric, rsAlgo(ncclBfloat16, ncclSum, 8 * kMiB));
        EXPECT_EQ(kRsSymmetric, rsAlgo(ncclBfloat16, ncclSum, 16 * kMiB));
        EXPECT_EQ(kRsSymmetric, rsAlgo(ncclBfloat16, ncclAvg, 4 * kMiB));  // symMinR2NoDda: 2M
        EXPECT_NE(kRsSymmetric, rsAlgo(ncclBfloat16, ncclAvg, 1 * kMiB));
        EXPECT_NE(kRsSymmetric, rsAlgo(ncclFloat8e4m3, ncclSum, 64 * kMiB));
        comm->nRanks = 8;   // below the large-comm range: symMinR2 = 32M
        EXPECT_NE(kRsSymmetric, rsAlgo(ncclBfloat16, ncclSum, 16 * kMiB));
        EXPECT_EQ(kRsSymmetric, rsAlgo(ncclBfloat16, ncclSum, 32 * kMiB));
        DeleteCommWithArch(comm);
      });
}

namespace {
// Single-node Broadcast Ring LL ceiling with gfx950's shape: min(kBcLLBase x nChannels x (nRanks - 1)^2, kBcLLCap),
// exponents in halves 2 and 4.
constexpr size_t kBcLLBase = 4096;
constexpr unsigned int kBcLLChannelPowHalves = 2;
constexpr unsigned int kBcLLHopPowHalves = 4;
constexpr size_t kBcLLCap = 16 * kMiB;

rcclArchThresholds MakeBcLLCeilingTable() {
  rcclArchThresholds t{};
  t.bcSingleNodeRingLLBaseBytes = kBcLLBase;
  t.bcSingleNodeRingLLChannelPowHalves = kBcLLChannelPowHalves;
  t.bcSingleNodeRingLLHopPowHalves = kBcLLHopPowHalves;
  t.bcSingleNodeRingLLCapBytes = kBcLLCap;
  return t;
}

// Peers for the comms below, all on unpartitioned GPUs; a test marks partitions with SetBcLLPartitions.
constexpr int kBcLLMaxPeers = 64;
ncclPeerInfo g_bcLLPeers[kBcLLMaxPeers];

// A single-node comm on an all-pairs XGMI node, the domain the ceiling was measured on.
ncclComm* MakeBcLLCeilingComm(const rcclArchThresholds* table, int nRanks, int nChannels,
                              const char* arch = "gfx950") {
  ncclComm* comm = MakeCommWithArch(arch);
  comm->archThresholds = table;
  comm->nRanks = nRanks;
  comm->nChannels = nChannels;
  comm->topo->type |= RCCL_TOPO_XGMI_ALL;
  for (int rank = 0; rank < kBcLLMaxPeers; ++rank) {
    g_bcLLPeers[rank].mloPart = NCCL_TOPO_UNDEF;
    g_bcLLPeers[rank].hostHash = 1;
    g_bcLLPeers[rank].busId = rank + 1;
  }
  comm->peerInfo = g_bcLLPeers;
  return comm;
}

// Every peer becomes partition `mloPart` of its GPU.
void SetBcLLPartitions(int mloPart) {
  for (ncclPeerInfo& peer : g_bcLLPeers) {
    peer.mloPart = mloPart;
  }
}

size_t BcLLFormula(int nRanks, int nChannels) {
  return kBcLLBase * nChannels * (size_t)(nRanks - 1) * (nRanks - 1);
}

size_t BcLLCeiling(int nRanks, int nChannels) {
  return std::min(BcLLFormula(nRanks, nChannels), kBcLLCap);
}
}  // namespace

// Ring Simple becomes Ring LL up to the ceiling and stays above it, for the ring channel counts gfx950 single-node
// comms use. The model's LL and LL128 picks and other collectives keep their protocol.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingScalesWithChannelsAndHops) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingScalesWithChannelsAndHops",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        const struct {
          int nRanks;
          int nChannels;
        } shapes[] = {{2, 32}, {3, 16}, {4, 48}, {5, 8}, {7, 8}, {8, 112}, {8, 8}};
        for (const auto& sh : shapes) {
          ncclComm* comm = MakeBcLLCeilingComm(&table, sh.nRanks, sh.nChannels);
          const size_t llMax = BcLLCeiling(sh.nRanks, sh.nChannels);
          SCOPED_TRACE(testing::Message() << sh.nRanks << " ranks, " << sh.nChannels << " channels");
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 0, NCCL_PROTO_SIMPLE));
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE));
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, llMax, NCCL_PROTO_SIMPLE));
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, llMax + 1, NCCL_PROTO_SIMPLE));
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, llMax + 1, NCCL_PROTO_LL));
          EXPECT_EQ(NCCL_PROTO_LL128, ProtocolOf(comm, ncclFuncBroadcast, llMax, NCCL_PROTO_LL128));
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncAllReduce, llMax, NCCL_PROTO_SIMPLE));
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncReduce, llMax, NCCL_PROTO_SIMPLE));
          DeleteCommWithArch(comm);
        }
        // The ceilings for the shapes above; the 8-rank, 112-channel formula is above the cap.
        EXPECT_EQ(128 * kKiB, BcLLCeiling(2, 32));
        EXPECT_EQ(1728 * kKiB, BcLLCeiling(4, 48));
        EXPECT_EQ(21952 * kKiB, BcLLFormula(8, 112));
        EXPECT_EQ(16 * kMiB, BcLLCeiling(8, 112));
      });
}

// The ceiling is min(formula, cap), inclusive at the cap. Below the cap the formula rules; the cap bounds it at a high
// channel count too, so a 7-rank comm is covered below and at the cap. A cap of 0 keeps the model.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingIsCapped) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingIsCapped",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds table = MakeBcLLCeilingTable();

        ncclComm* comm = MakeBcLLCeilingComm(&table, 8, 112);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, kBcLLCap, NCCL_PROTO_SIMPLE)) << "at the cap";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, kBcLLCap + 1, NCCL_PROTO_SIMPLE));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, BcLLFormula(8, 112), NCCL_PROTO_SIMPLE))
            << "the formula's ceiling is above the cap";
        DeleteCommWithArch(comm);

        comm = MakeBcLLCeilingComm(&table, 4, 48);
        ASSERT_LT(BcLLFormula(4, 48), kBcLLCap);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, BcLLFormula(4, 48), NCCL_PROTO_SIMPLE));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, BcLLFormula(4, 48) + 1, NCCL_PROTO_SIMPLE));
        DeleteCommWithArch(comm);

        comm = MakeBcLLCeilingComm(&table, 7, 8);
        ASSERT_LT(BcLLFormula(7, 8), kBcLLCap);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, BcLLFormula(7, 8), NCCL_PROTO_SIMPLE))
            << "7 ranks, 8 channels";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, BcLLFormula(7, 8) + 1, NCCL_PROTO_SIMPLE))
            << "7 ranks, 8 channels";
        comm->nChannels = 128;
        ASSERT_GT(BcLLFormula(7, 128), kBcLLCap);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, kBcLLCap, NCCL_PROTO_SIMPLE))
            << "7 ranks, 128 channels";
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, kBcLLCap + 1, NCCL_PROTO_SIMPLE))
            << "7 ranks, 128 channels";
        DeleteCommWithArch(comm);

        rcclArchThresholds uncapped = table;
        uncapped.bcSingleNodeRingLLCapBytes = 0;
        comm = MakeBcLLCeilingComm(&uncapped, 8, 112);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "cap 0";
        DeleteCommWithArch(comm);
      });
}

// On a 1-rank comm, on multi-node comms, on a table without the base and without an arch table, the model's
// protocol stands.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingScope) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingScope",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        ncclComm* comm = MakeBcLLCeilingComm(&table, 1, 8);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "1 rank";
        comm->nRanks = 4;
        comm->nNodes = 2;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "2 nodes";
        DeleteCommWithArch(comm);

        const rcclArchThresholds unmeasured{};
        comm = MakeBcLLCeilingComm(&unmeasured, 8, 112);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "base 0";
        DeleteCommWithArch(comm);

        comm = MakeBcLLCeilingComm(nullptr, 8, 112);  // the arch-table fake returns no table
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "no table";
        DeleteCommWithArch(comm);
      });
}

// The fit covers 2 to 8 ranks (SPX nodes, one rank per GPU), so a single-node comm of more than 8 ranks keeps the
// model even when it does not report a partition: 8 ranks is the last covered count, 9 the first that is not.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingKeepsTheModelPastEightRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingKeepsTheModelPastEightRanks",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        ncclComm* comm = MakeBcLLCeilingComm(&table, 8, 8);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "8 ranks";
        for (const int nRanks : {9, 16, 64}) {
          comm->nRanks = nRanks;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << nRanks << " ranks";
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_LL)) << nRanks << " ranks";
        }
        DeleteCommWithArch(comm);

        for (const char* arch : {"gfx950", "gfx942"}) {
          const rcclArchThresholds* real =
              real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, real) << arch;
          for (const int nRanks : {9, 16, 64}) {
            comm = MakeBcLLCeilingComm(real, nRanks, 4, arch);
            EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE))
                << arch << ", " << nRanks << " ranks";
            DeleteCommWithArch(comm);
          }
        }
      });
}

// A comm with ranks on GPU partitions keeps the model at any rank count the fit covers, partition 0 alone included
// (hasMloPart stays false there).
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingKeepsTheModelOnPartitionedComms) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingKeepsTheModelOnPartitionedComms",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        ncclComm* comm = MakeBcLLCeilingComm(&table, 8, 8);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "unpartitioned";
        g_bcLLPeers[7].mloPart = 1;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "one partition";
        SetBcLLPartitions(0);
        ASSERT_FALSE(comm->hasMloPart);
        for (const int nRanks : {2, 4, 8}) {
          comm->nRanks = nRanks;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << nRanks << " ranks";
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_LL)) << nRanks << " ranks";
        }
        DeleteCommWithArch(comm);

        for (const char* arch : {"gfx950", "gfx942"}) {
          const rcclArchThresholds* real =
              real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, real) << arch;
          comm = MakeBcLLCeilingComm(real, 8, 8, arch);
          SetBcLLPartitions(0);
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << arch;
          DeleteCommWithArch(comm);
        }
      });
}

// The fit is all-pairs XGMI with P2P on: a node without it (e.g. PCIe) and NCCL_P2P_DISABLE=1 keep the model.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingNeedsXgmiAndP2p) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingNeedsXgmiAndP2p",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        for (const char* arch : {"gfx950", "gfx942"}) {
          SCOPED_TRACE(arch);
          const rcclArchThresholds* real =
              real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, real);
          ncclComm* comm = MakeBcLLCeilingComm(real, 8, 8, arch);
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "XGMI, P2P on";
          comm->topo->type &= ~RCCL_TOPO_XGMI_ALL;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "no XGMI_ALL";
          comm->topo->type |= RCCL_TOPO_XGMI_ALL;
          {
            ScopedHook p2p(g_paramP2pDisable, []() -> int64_t { return 1; });
            EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE)) << "P2P off";
          }
          DeleteCommWithArch(comm);
        }
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingExcludesSharedGpus) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingExcludesSharedGpus",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        for (const char* arch : {"gfx942", "gfx950"}) {
          const rcclArchThresholds* table =
              real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, table);
          for (int ranks : {2, 4, 8}) {
            ncclComm* comm = MakeBcLLCeilingComm(table, ranks, 8, arch);
            EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE));
            g_bcLLPeers[ranks - 1].busId = g_bcLLPeers[ranks - 2].busId;
            EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE));
            EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_LL));
            g_bcLLPeers[ranks - 1].hostHash = 2;
            EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE));
            DeleteCommWithArch(comm);
          }
        }
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingPreservesForcedLL) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingPreservesForcedLL",
      []() {
        SetMicroEnv("NCCL_PROTO", "LL");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        ncclComm* comm = MakeBcLLCeilingComm(&table, 8, 112);
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_LL));
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 64 * kMiB, NCCL_PROTO_LL));
        DeleteCommWithArch(comm);
      });
}

// gfx950 multi-node AllReduce with 8 ranks per node runs Tree up to nRanks x 4 MiB, 32 MiB per node, on any node
// count; one node, other ranks-per-node counts and a cost table without Tree/Simple keep Ring.
TEST(WrapMicrotestIsolated, UpdateCollectiveAlgorithm_Gfx950MultiNodeAllReduceTakesTree) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveAlgorithm_Gfx950MultiNodeAllReduceTakesTree",
      []() {
        SetMicroEnvAbsent("NCCL_ALGO");
        SetMicroEnvAbsent("NCCL_PROTO");
        CostTable table;
        ncclComm* comm = MakeTuningComm(8, "gfx950");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx950", RCCL_TUNING_PARTITION_SPX);
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 32 * kMiB, table)) << "1 node";
        for (int nNodes : {2, 4, 6, 8, 16}) {
          comm->nNodes = nNodes;
          comm->nRanks = nNodes * 8;
          const size_t cap = (size_t)nNodes * 32 * kMiB;
          EXPECT_EQ(NCCL_ALGO_TREE, AlgoAfterUpdate(comm, ncclFuncAllReduce, cap, table)) << nNodes << " nodes";
          EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, cap + 1, table)) << nNodes << " nodes";
          EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllGather, cap, table)) << nNodes << " nodes";
        }
        comm->nNodes = 4;
        for (int ranksPerNode : {1, 4, 16, 64}) {
          comm->nRanks = 4 * ranksPerNode;
          EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 4 * kMiB, table))
              << ranksPerNode << " ranks per node";
        }
        comm->nRanks = 32;
        EXPECT_EQ(NCCL_ALGO_TREE, AlgoAfterUpdate(comm, ncclFuncAllReduce, 4 * kMiB, table)) << "control";
        table.t[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] = NCCL_ALGO_PROTO_IGNORE;
        EXPECT_EQ(NCCL_ALGO_RING, AlgoAfterUpdate(comm, ncclFuncAllReduce, 4 * kMiB, table)) << "no Tree Simple";
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingHonorsUserProto) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingHonorsUserProto",
      []() {
        SetMicroEnv("NCCL_PROTO", "SIMPLE");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        ncclComm* comm = MakeBcLLCeilingComm(&table, 8, 112);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE));
        DeleteCommWithArch(comm);
      });
}

// A per-call algorithm mask that blanks Ring LL in the cost table keeps Ring Simple; a table that offers it does not.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingNeedsRingLLInTheCostTable) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingNeedsRingLLInTheCostTable",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds table = MakeBcLLCeilingTable();
        ncclComm* comm = MakeBcLLCeilingComm(&table, 8, 112);
        CostTable cost;
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE, cost.t));
        cost.t[NCCL_ALGO_RING][NCCL_PROTO_LL] = NCCL_ALGO_PROTO_IGNORE;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE, cost.t));
        ncclTaskColl info{};
        info.func = ncclFuncBroadcast;
        info.algorithm = NCCL_ALGO_RING;
        info.protocol = NCCL_PROTO_SIMPLE;
        rcclUpdateCollectiveProtocol(comm, 1, &info, nullptr);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, info.protocol);
        DeleteCommWithArch(comm);
      });
}

// gfx1250 DPX keeps its total-byte Broadcast ceilings even when the table also carries the single-node formula.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingYieldsToDpxCeilings) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingYieldsToDpxCeilings",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        rcclArchThresholds dpx = MakeDpxBroadcastTable();
        dpx.bcSingleNodeRingLLBaseBytes = kBcLLBase;
        dpx.bcSingleNodeRingLLChannelPowHalves = kBcLLChannelPowHalves;
        dpx.bcSingleNodeRingLLHopPowHalves = kBcLLHopPowHalves;
        dpx.bcSingleNodeRingLLCapBytes = kBcLLCap;
        // A comm inside the single-node domain, so only the DPX ceilings keep 1 MiB off LL; no LL128 to land on.
        ncclComm* comm = MakeBcLLCeilingComm(&dpx, 8, 112, "gfx1250");
        comm->topo->ll128Enabled = false;
        // 1 MiB is far below the single-node ceiling (16 MiB) but above the DPX LL ceiling (16 KiB).
        EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, kMiB, NCCL_PROTO_SIMPLE));
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 16 * kKiB, NCCL_PROTO_SIMPLE));
        // Without the DPX ceilings the same comm takes the single-node formula, so the check above can fail.
        dpx.bcRingLL128MaxBytes = 0;
        EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, kMiB, NCCL_PROTO_SIMPLE));
        DeleteCommWithArch(comm);
      });
}

// Exponents in halves: an odd half is a square root. 768 B x (nChannels x (nRanks - 1))^1.5 (halves 3 and 3) on
// 2 ranks / 32 channels is 768 x 32 x sqrt(32) = 139022.85 B, floored; each half alone, and 0 for a constant term.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingHalfPowers) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingHalfPowers",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        rcclArchThresholds table = MakeBcLLCeilingTable();
        table.bcSingleNodeRingLLBaseBytes = 768;
        table.bcSingleNodeRingLLCapBytes = 5 * kMiB;
        const struct {
          unsigned int channelHalves;
          unsigned int hopHalves;
          int nRanks;
          int nChannels;
          size_t ceiling;
        } cases[] = {
            {3, 3, 2, 32, 139022},     // 768 x 32^1.5 x 1
            {3, 3, 4, 24, 469202},     // 768 x 24^1.5 x 3^1.5 = 469202.12
            {3, 3, 7, 8, 255401},      // 768 x 8^1.5 x 6^1.5 = 255401.28
            {3, 3, 8, 56, 5 * kMiB},   // 5960604.70 is above the cap
            {3, 2, 4, 24, 270893},     // 768 x 24^1.5 x 3 = 270893.97
            {2, 3, 4, 24, 95775},      // 768 x 24 x 3^1.5 = 95775.48
            {0, 0, 8, 56, 768},        // a constant ceiling
            {1, 0, 2, 16, 3072},       // 768 x 16^0.5
        };
        for (const auto& c : cases) {
          table.bcSingleNodeRingLLChannelPowHalves = c.channelHalves;
          table.bcSingleNodeRingLLHopPowHalves = c.hopHalves;
          ncclComm* comm = MakeBcLLCeilingComm(&table, c.nRanks, c.nChannels);
          SCOPED_TRACE(testing::Message() << "halves " << c.channelHalves << "/" << c.hopHalves << ", " << c.nRanks
                                          << " ranks, " << c.nChannels << " channels");
          EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, c.ceiling, NCCL_PROTO_SIMPLE));
          EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, c.ceiling + 1, NCCL_PROTO_SIMPLE));
          DeleteCommWithArch(comm);
        }
      });
}

namespace {
// The real tables' ceiling at each single-node rank count, with the ring channel count measured on that shape.
struct BcLLRealShape {
  int nRanks;
  int nChannels;
  size_t ceiling;
};

// gfx950: 4 KiB x nChannels x (nRanks - 1)^2, at most 16 MiB (8 ranks: 22478848 B formula).
constexpr BcLLRealShape kBcLLGfx950Shapes[] = {
    {2, 32, 128 * kKiB}, {3, 16, 256 * kKiB}, {4, 48, 1728 * kKiB}, {5, 8, 512 * kKiB},
    {6, 8, 800 * kKiB},  {7, 8, 1152 * kKiB}, {8, 112, 16 * kMiB},
};
// gfx942: 768 B x (nChannels x (nRanks - 1))^1.5, at most 5 MiB (8 ranks: 5960604.70 B formula).
constexpr BcLLRealShape kBcLLGfx942Shapes[] = {
    {2, 32, 139022}, {3, 8, 49152}, {4, 24, 469202}, {5, 4, 49152}, {6, 4, 68692}, {7, 4, 90297}, {8, 56, 5 * kMiB},
};

template <size_t N>
void ExpectBcLLRealCeilings(const char* arch, const rcclArchThresholds* table, const BcLLRealShape (&shapes)[N]) {
  for (const BcLLRealShape& sh : shapes) {
    SCOPED_TRACE(testing::Message() << arch << ", " << sh.nRanks << " ranks, " << sh.nChannels << " channels");
    ncclComm* comm = MakeBcLLCeilingComm(table, sh.nRanks, sh.nChannels, arch);
    EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, 1, NCCL_PROTO_SIMPLE));
    EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, sh.ceiling, NCCL_PROTO_SIMPLE));
    EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, sh.ceiling + 1, NCCL_PROTO_SIMPLE));
    DeleteCommWithArch(comm);
  }
}

// The same boundaries with the comm's rank, local rank and device set to each rank's values in turn.
template <size_t N>
void ExpectBcLLIgnoresRankIndex(const char* arch, const BcLLRealShape (&shapes)[N]) {
  const rcclArchThresholds* table = real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
  ASSERT_NE(nullptr, table) << arch;
  for (const BcLLRealShape& sh : shapes) {
    ncclComm* comm = MakeBcLLCeilingComm(table, sh.nRanks, sh.nChannels, arch);
    for (int r = 0; r < sh.nRanks; ++r) {
      comm->rank = r;
      comm->localRank = r;
      comm->cudaDev = sh.nRanks - 1 - r;
      SCOPED_TRACE(testing::Message() << arch << ", " << sh.nRanks << " ranks, rank " << r);
      EXPECT_EQ(NCCL_PROTO_LL, ProtocolOf(comm, ncclFuncBroadcast, sh.ceiling, NCCL_PROTO_SIMPLE));
      EXPECT_EQ(NCCL_PROTO_SIMPLE, ProtocolOf(comm, ncclFuncBroadcast, sh.ceiling + 1, NCCL_PROTO_SIMPLE));
    }
    DeleteCommWithArch(comm);
  }
}
}  // namespace

// The real tables: gfx950 and gfx942 each carry their own fit, gfx1250 keeps the model. The boundary at every rank
// count from 2 to 8, with the channel count each shape runs on.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingRealTables) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingRealTables",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        const rcclArchThresholds* gfx950 =
            real_arch_thresholds::rcclGetArchThresholds("gfx950", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, gfx950);
        EXPECT_EQ(kBcLLBase, gfx950->bcSingleNodeRingLLBaseBytes);
        EXPECT_EQ(kBcLLChannelPowHalves, gfx950->bcSingleNodeRingLLChannelPowHalves);
        EXPECT_EQ(kBcLLHopPowHalves, gfx950->bcSingleNodeRingLLHopPowHalves);
        EXPECT_EQ(kBcLLCap, gfx950->bcSingleNodeRingLLCapBytes);
        ExpectBcLLRealCeilings("gfx950", gfx950, kBcLLGfx950Shapes);

        const rcclArchThresholds* gfx942 =
            real_arch_thresholds::rcclGetArchThresholds("gfx942", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, gfx942);
        EXPECT_EQ(768u, gfx942->bcSingleNodeRingLLBaseBytes);
        EXPECT_EQ(3u, gfx942->bcSingleNodeRingLLChannelPowHalves);
        EXPECT_EQ(3u, gfx942->bcSingleNodeRingLLHopPowHalves);
        EXPECT_EQ(5 * kMiB, gfx942->bcSingleNodeRingLLCapBytes);
        ExpectBcLLRealCeilings("gfx942", gfx942, kBcLLGfx942Shapes);

        for (const rcclTuningPartition mode : {RCCL_TUNING_PARTITION_SPX, RCCL_TUNING_PARTITION_DPX}) {
          const rcclArchThresholds* t = real_arch_thresholds::rcclGetArchThresholds("gfx1250", mode);
          ASSERT_NE(nullptr, t) << mode;
          EXPECT_EQ(0u, t->bcSingleNodeRingLLBaseBytes) << mode;
          EXPECT_EQ(0u, t->bcSingleNodeRingLLCapBytes) << mode;
        }
      });
}

// Tripwire: fails if the ceiling starts reading the rank's own index, local rank or device. Rank uniformity itself
// rests on nChannels and the env being the same on every rank, which no host test can reach.
TEST(WrapMicrotestIsolated, UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingIgnoresRankLocalRankAndDevice) {
  RUN_ISOLATED_TEST(
      "Wrap_UpdateCollectiveProtocol_SingleNodeBroadcastLLCeilingIgnoresRankLocalRankAndDevice",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ExpectBcLLIgnoresRankIndex("gfx950", kBcLLGfx950Shapes);
        ExpectBcLLIgnoresRankIndex("gfx942", kBcLLGfx942Shapes);
      });
}

// The registered AllReduce re-route reads its bounds from the arch table: the gfx1250 SPX table re-routes in capture,
// while eager SPX and DPX, whose CE-registered window ends below symMinR2, no table and RCCL_IGNORE_ARCH_TABLE=1 keep
// the choice symk's withdrawal leaves, with no grid cap.
TEST(WrapMicrotestIsolated, SelectAllReduce_RegisteredRerouteFollowsTheArchTable) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_RegisteredRerouteFollowsTheArchTable",
      []() {
        int64_t ignoreTable = 0;
        g_loadParam = [&ignoreTable](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_IGNORE_ARCH_TABLE") == 0) {
            return ignoreTable;
          }
          // symk withdraws, and CE AllReduce and LL128 stay on, with no table too: the re-route's table check decides.
          if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) {
            return 256 * kMiB;
          }
          if (std::strcmp(env, "RCCL_CE_ALLREDUCE") == 0) {
            return 1;
          }
          return std::strcmp(env, "RCCL_SYM_K_MAX_BYTES") == 0 ? 0 : def;
        };
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        RegisteredAr ar(8);
        ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, ar.comm_->archThresholds);
        ar.ExpectUnchanged(8 * kMiB, false, NCCL_ALGO_RING, "SPX eager, above the CE-registered window");
        rcclCollDecision d = ar.Select(16 * kMiB, /*capturing=*/true);
        EXPECT_EQ(ll128, d.algo) << "SPX capture";
        EXPECT_EQ(96u, d.ddaCap.blocks);
        ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        ASSERT_NE(nullptr, ar.comm_->archThresholds);
        ar.ExpectUnchanged(8 * kMiB, false, NCCL_ALGO_RING, "DPX eager, above the CE-registered window");
        ar.ExpectUnchanged(16 * kMiB, true, NCCL_ALGO_RING, "DPX capture");
        ar.comm_->archThresholds = nullptr;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "no table, eager");
        ar.ExpectUnchanged(16 * kMiB, true, NCCL_ALGO_RING, "no table, capture");
        ar.comm_->archThresholds = &ar.table_;
        d = ar.Select(8 * kMiB, false);
        EXPECT_EQ(ll128, d.algo) << "the fixture's table re-routes";
        EXPECT_EQ(256u, d.ddaCap.threads);
        ignoreTable = 1;
        ar.ExpectUnchanged(8 * kMiB, false, ceReg, "RCCL_IGNORE_ARCH_TABLE=1, eager");
        ar.ExpectUnchanged(16 * kMiB, true, NCCL_ALGO_RING, "RCCL_IGNORE_ARCH_TABLE=1, capture");
      });
}

// The gfx1250 tables set the eager AllReduce symk cap per rank in elements, so it grows with the comm and halves
// for 2-byte types: DPX at 128K on every comm, SPX at 256K from 16 ranks, with smaller SPX comms keeping symMaxR2.
// Both stop at 32M. Graph capture keeps symMaxR2Graph and RCCL_SYM_K_MAX_BYTES wins over both.
TEST(WrapMicrotestIsolated, ArSymMaxR2Cap_Gfx1250ScalesWithRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_ArSymMaxR2Cap_Gfx1250ScalesWithRanks",
      []() {
        int64_t symkMax = -1;
        g_loadParam = [&symkMax](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_SYM_K_MAX_BYTES") == 0 ? symkMax : def;
        };
        ncclComm* comm = MakeCommWithArch("gfx1250");
        const rcclArchThresholds* dpx = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        const rcclArchThresholds* spx = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, dpx);
        ASSERT_NE(nullptr, spx);
        struct Cap { int nRanks; size_t fp32, bf16, fp8; };
        const size_t spxTotal = spx->symMaxR2[ncclFuncAllReduce];
        const struct {
          const rcclArchThresholds* table;
          const char* name;
          std::vector<Cap> caps;
        } tables[] = {{dpx,
                       "DPX",
                       {{8, 4 * kMiB, 2 * kMiB, 1 * kMiB},
                        {16, 8 * kMiB, 4 * kMiB, 2 * kMiB},
                        {32, 16 * kMiB, 8 * kMiB, 4 * kMiB},
                        {64, 32 * kMiB, 16 * kMiB, 8 * kMiB},
                        {128, 32 * kMiB, 32 * kMiB, 16 * kMiB}}},
                      {spx,
                       "SPX",
                       {{8, spxTotal, spxTotal, spxTotal},
                        {16, 16 * kMiB, 8 * kMiB, 4 * kMiB},
                        {32, 32 * kMiB, 16 * kMiB, 8 * kMiB},
                        {64, 32 * kMiB, 32 * kMiB, 16 * kMiB},
                        {128, 32 * kMiB, 32 * kMiB, 32 * kMiB}}}};
        for (const auto& t : tables) {
          comm->archThresholds = t.table;
          for (const auto& c : t.caps) {
            comm->nRanks = c.nRanks;
            EXPECT_EQ(c.fp32, rcclArSymMaxR2Cap(comm, /*graphMode=*/false, ncclFloat32)) << t.name << " " << c.nRanks;
            EXPECT_EQ(c.bf16, rcclArSymMaxR2Cap(comm, /*graphMode=*/false, ncclBfloat16)) << t.name << " " << c.nRanks;
            EXPECT_EQ(c.bf16, rcclArSymMaxR2Cap(comm, /*graphMode=*/false, ncclFloat16)) << t.name << " " << c.nRanks;
            EXPECT_EQ(c.fp8, rcclArSymMaxR2Cap(comm, /*graphMode=*/false, ncclFloat8e4m3)) << t.name << " " << c.nRanks;
            EXPECT_EQ(t.table->symMaxR2Graph[ncclFuncAllReduce],
                      rcclArSymMaxR2Cap(comm, /*graphMode=*/true, ncclFloat32))
                << t.name << " " << c.nRanks;
          }
          symkMax = 4 * kMiB;
          EXPECT_EQ(4 * kMiB, rcclArSymMaxR2Cap(comm, /*graphMode=*/false, ncclFloat32))
              << t.name << " RCCL_SYM_K_MAX_BYTES";
          symkMax = -1;
        }
        comm->nRanks = 1;
        DeleteCommWithArch(comm);
      });
}

// gfx1250 DPX and SPX, registered eager sum AllReduce: symk from symMinR2 (8M) to the rank- and type-scaled cap
// (DPX on every comm, SPX from 16 ranks), Ring above it, and never CE-registered or the DDA LL128 re-route. Comms
// whose cap is below symMinR2 (2-8 ranks) take Ring from 8M. DPX capture keeps Ring; SPX capture re-routes to DDA (tested
// with the re-route). Each size is a whole number of elements per rank.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250RegisteredSymkThenRing) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250RegisteredSymkThenRing",
      []() {
        const int symk = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;
        struct Bf16 { int nRanks; size_t cap; };
        const struct {
          rcclTuningPartition partition;
          const char* name;
          std::vector<std::pair<int, size_t>> fp32Caps;
          std::vector<Bf16> bf16Caps;
          bool captureRing;
        } tables[] = {{RCCL_TUNING_PARTITION_DPX,
                       "DPX",
                       {{16, 8 * kMiB}, {32, 16 * kMiB}, {64, 32 * kMiB}, {128, 32 * kMiB}},
                       {{32, 8 * kMiB}, {64, 16 * kMiB}},
                       true},
                      {RCCL_TUNING_PARTITION_SPX,
                       "SPX",
                       {{16, 16 * kMiB}, {32, 32 * kMiB}, {64, 32 * kMiB}},
                       {{16, 8 * kMiB}, {32, 16 * kMiB}},
                       false}};
        RegisteredAr ar(8);
        for (const auto& t : tables) {
          ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", t.partition);
          ASSERT_NE(nullptr, ar.comm_->archThresholds);
          for (const auto& c : t.fp32Caps) {
            ar.SetRanks(c.first);
            const std::string at = std::string(t.name) + " " + std::to_string(c.first) + " ranks, ";
            const size_t step = sizeof(float) * (size_t)c.first;
            ar.ExpectUnchanged(8 * kMiB, false, symk, (at + "symMinR2").c_str());
            ar.ExpectUnchanged(c.second, false, symk, (at + "symk cap").c_str());
            ar.ExpectUnchanged(c.second + step, false, NCCL_ALGO_RING, (at + "above the symk cap").c_str());
            ar.ExpectUnchanged(256 * kMiB, false, NCCL_ALGO_RING, (at + "old CE-registered ceiling").c_str());
            if (t.captureRing) ar.ExpectUnchanged(16 * kMiB, true, NCCL_ALGO_RING, (at + "capture").c_str());
          }
          for (const auto& c : t.bf16Caps) {
            ar.SetRanks(c.nRanks);
            EXPECT_EQ(symk, ar.Select(c.cap, false, true, ncclSum, ncclBfloat16).algo)
                << t.name << " " << c.nRanks << " ranks, bf16 symk cap";
            EXPECT_EQ(NCCL_ALGO_RING, ar.Select(2 * c.cap, false, true, ncclSum, ncclBfloat16).algo)
                << t.name << " " << c.nRanks << " ranks, bf16 above the cap";
          }
          for (int nRanks : {2, 4, 8}) {
            ar.SetRanks(nRanks);
            const std::string at = std::string(t.name) + " " + std::to_string(nRanks) + " ranks, ";
            ar.ExpectUnchanged(8 * kMiB, false, NCCL_ALGO_RING, (at + "cap below symMinR2").c_str());
            ar.ExpectUnchanged(256 * kMiB, false, NCCL_ALGO_RING, (at + "old CE-registered ceiling").c_str());
          }
        }
        ar.SetRanks(16);
        ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        EXPECT_EQ(NCCL_ALGO_RING, ar.Select(8 * kMiB, false, true, ncclSum, ncclBfloat16).algo)
            << "DPX 16 ranks, bf16 cap below symMinR2";
      });
}

// gfx1250 DPX and SPX: the AllReduce CE-registered window ends at 4M, so only ops symk and DDA cannot take (max)
// reach it, and Ring takes them above it. CTAPolicy=ZERO still takes CE at every size unless
// RCCL_CE_AR_REG_MAX_MSG_BYTES=0.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250CeRegisteredWindowEndsAt4M) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250CeRegisteredWindowEndsAt4M",
      []() {
        int64_t ceArRegMax = -1;
        g_loadParam = [&ceArRegMax](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0 ? ceArRegMax : def;
        };
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        RegisteredAr ar(16);
        for (rcclTuningPartition partition : {RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_SPX}) {
          const char* name = partition == RCCL_TUNING_PARTITION_DPX ? "DPX" : "SPX";
          ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", partition);
          ASSERT_NE(nullptr, ar.comm_->archThresholds);
          EXPECT_EQ(ceReg, ar.Select(4 * kMiB, /*capturing=*/false, true, ncclMax).algo) << name << " max, 4M";
          EXPECT_EQ(NCCL_ALGO_RING, ar.Select(4 * kMiB - 4, /*capturing=*/false, true, ncclMax).algo)
              << name << " max, 4M - 4: CE needs a count divisible by nRanks";
          EXPECT_EQ(NCCL_ALGO_RING, ar.Select(8 * kMiB, /*capturing=*/false, true, ncclMax).algo) << name << " max, 8M";
          EXPECT_EQ(NCCL_ALGO_RING, ar.Select(256 * kMiB, /*capturing=*/false, true, ncclMax).algo)
              << name << " max, 256M";
          ar.comm_->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
          for (size_t bytes : {8 * kMiB, 64 * kMiB, 1024 * kMiB}) {
            EXPECT_EQ(ceReg, ar.Select(bytes, /*capturing=*/false).algo) << name << " " << bytes;
          }
          ceArRegMax = 0;
          EXPECT_NE(ceReg, ar.Select(64 * kMiB, /*capturing=*/false).algo) << name << " RCCL_CE_AR_REG_MAX_MSG_BYTES=0";
          ceArRegMax = -1;
          ar.comm_->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        }
      });
}

// gfx1250 DPX and SPX, registered buffers: RCCL_FORCE_CE_ALLREDUCE=1 allows CE but does not widen the 4M
// CE-registered window, so Ring keeps 8M and above; RCCL_CE_AR_REG_MAX_MSG_BYTES widens it.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250ForceCeAllReduceKeepsCeRegisteredWindow) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250ForceCeAllReduceKeepsCeRegisteredWindow",
      []() {
        int64_t forceCeAr = -1;
        int64_t ceArRegMax = -1;
        g_loadParam = [&forceCeAr, &ceArRegMax](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_FORCE_CE_ALLREDUCE") == 0) return forceCeAr;
          if (std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0) return ceArRegMax;
          return def;
        };
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        RegisteredAr ar(16);
        for (rcclTuningPartition partition : {RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_SPX}) {
          const char* name = partition == RCCL_TUNING_PARTITION_DPX ? "DPX" : "SPX";
          ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", partition);
          ASSERT_NE(nullptr, ar.comm_->archThresholds);
          forceCeAr = 1;
          EXPECT_EQ(ceReg, ar.Select(4 * kMiB, /*capturing=*/false, true, ncclMax).algo) << name << " force, 4M";
          for (size_t bytes : {8 * kMiB, 256 * kMiB}) {
            EXPECT_EQ(NCCL_ALGO_RING, ar.Select(bytes, /*capturing=*/false, true, ncclMax).algo)
                << name << " force, " << bytes;
          }
          forceCeAr = -1;
          ceArRegMax = 256 * kMiB;
          for (size_t bytes : {8 * kMiB, 256 * kMiB}) {
            EXPECT_EQ(ceReg, ar.Select(bytes, /*capturing=*/false, true, ncclMax).algo)
                << name << " RCCL_CE_AR_REG_MAX_MSG_BYTES=256M, " << bytes;
          }
          EXPECT_EQ(NCCL_ALGO_RING, ar.Select(512 * kMiB, /*capturing=*/false, true, ncclMax).algo)
              << name << " RCCL_CE_AR_REG_MAX_MSG_BYTES=256M, 512M";
          ceArRegMax = -1;
        }
      });
}

// gfx1250 sums with RCCL_CE_AR_REG_MAX_MSG_BYTES=256M: the variable widens only the CE-registered window, so the
// eager symk window (16+ ranks) and the DDA LL128 re-route still run ahead of CE inside it.
TEST(WrapMicrotestIsolated, SelectAllReduce_Gfx1250CeRegMaxEnvKeepsSymkAndDdaFirstForSums) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_Gfx1250CeRegMaxEnvKeepsSymkAndDdaFirstForSums",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_CE_AR_REG_MAX_MSG_BYTES") == 0 ? int64_t(256 * kMiB) : def;
        };
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        const int symk = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        struct Case {
          rcclTuningPartition partition;
          ncclDataType_t dtype;
          int nRanks;
          std::vector<std::pair<size_t, int>> picks;
        };
        const rcclTuningPartition dpx = RCCL_TUNING_PARTITION_DPX, spx = RCCL_TUNING_PARTITION_SPX;
        const Case cases[] = {
            {dpx, ncclFloat32, 4, {{8 * kMiB, ceReg}, {256 * kMiB, ceReg}}},
            {dpx, ncclFloat32, 8, {{8 * kMiB, ceReg}, {256 * kMiB, ceReg}}},
            {dpx, ncclFloat32, 16, {{8 * kMiB, symk}, {16 * kMiB, ceReg}}},
            {dpx, ncclFloat32, 32, {{16 * kMiB, symk}, {32 * kMiB, ceReg}}},
            {dpx, ncclBfloat16, 32, {{8 * kMiB, symk}, {16 * kMiB, ceReg}}},
            {spx, ncclFloat32, 8, {{8 * kMiB, ll128}, {16 * kMiB, ceReg}}},
            {spx, ncclFloat32, 16, {{16 * kMiB, symk}, {32 * kMiB, ceReg}}},
            {spx, ncclBfloat16, 16, {{8 * kMiB, symk}, {16 * kMiB, ll128}, {32 * kMiB, ceReg}}},
            {spx, ncclFloat32, 32, {{32 * kMiB, symk}, {64 * kMiB, ceReg}}},
            {spx, ncclBfloat16, 32, {{16 * kMiB, symk}, {32 * kMiB, ll128}, {64 * kMiB, ceReg}}},
        };
        RegisteredAr ar(8);
        for (const Case& c : cases) {
          ar.comm_->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", c.partition);
          ASSERT_NE(nullptr, ar.comm_->archThresholds);
          ar.SetRanks(c.nRanks);
          for (const auto& p : c.picks) {
            EXPECT_EQ(p.second, ar.Select(p.first, /*capturing=*/false, true, ncclSum, c.dtype).algo)
                << (c.partition == dpx ? "DPX " : "SPX ") << (c.dtype == ncclFloat32 ? "fp32 " : "bf16 ") << c.nRanks
                << " ranks, " << (p.first >> 20) << "M";
          }
        }
      });
}

// gfx1250 SPX keeps the AllGather CE-registered window to 32M, for types DDA cannot run; DPX closes it.
TEST(WrapMicrotestIsolated, AllGatherCeRegisteredWindow_Gfx1250SpxTo32MDpxClosed) {
  RUN_ISOLATED_TEST(
      "Wrap_AllGatherCeRegisteredWindow_Gfx1250SpxTo32MDpxClosed",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx1250");
        for (rcclTuningPartition partition : {RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_SPX}) {
          const bool spx = partition == RCCL_TUNING_PARTITION_SPX;
          comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", partition);
          ASSERT_NE(nullptr, comm->archThresholds);
          for (const std::pair<size_t, bool> c : {std::make_pair(2 * kMiB, spx), {32 * kMiB, spx},
                                                  {32 * kMiB + 1, false}, {128 * kMiB, false},
                                                  {8192 * kMiB, false}}) {
            EXPECT_EQ(c.second, rcclAllGatherCeRegisteredWindow(comm, c.first, ncclSymSendRegRecvReg, false))
                << (spx ? "SPX " : "DPX ") << c.first;
          }
        }
        DeleteCommWithArch(comm);
      });
}

// The SPX AllGather selector with a registered recv window: a type DDA cannot run takes CE-registered to 32M and
// leaves CE above it; fp32 takes DDA LL128 first, and a requested symk runs ahead of both to symMaxR2[AG] (2M).
TEST(WrapMicrotestIsolated, SelectAllGather_Gfx1250SpxCeRegisteredForTypesDdaCannotRun) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_Gfx1250SpxCeRegisteredForTypesDdaCannotRun",
      []() {
        ScopedHook ceAvailable(g_ceAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
                                                 struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook regType(g_getSymRegType,
                           [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
                             *out = ncclSymSendRegRecvReg;
                             return ncclSuccess;
                           });
        ScopedHook ll128Eligible(g_allGatherDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t t) { return t != ncclInt32; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 4;
        comm->nNodes = 1;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        auto algo = [&](size_t totalBytes, ncclDataType_t dtype) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess,
                    rcclSelectAllGather(comm, nullptr, nullptr, totalBytes / ncclTypeSize(dtype) / (size_t)comm->nRanks,
                                        dtype, /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                        &decision));
          return decision.algo;
        };
        const int ceReg = (int)rcclAddonAlgos_t::RCCL_CE_REGISTERED;
        EXPECT_EQ(ceReg, algo(32 * kMiB, ncclInt32)) << "int32, 32M";
        EXPECT_EQ(NCCL_ALGO_RING, algo(64 * kMiB, ncclInt32)) << "int32, 64M";
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, algo(32 * kMiB, ncclFloat32)) << "fp32, 32M";
        {
          SymkRequestedHooks symk;
          EXPECT_NE(ceReg, algo(2 * kMiB, ncclInt32)) << "int32 symk requested, 2M: symk keeps CE off";
          EXPECT_EQ(ceReg, algo(32 * kMiB, ncclInt32)) << "int32 symk requested, 32M: above symMaxR2[AG]";
        }
        DeleteCommWithArch(comm);
      });
}

// SPX in-tray AllGather: DDA takes the symk window where a DDA tier runs; other types keep symk.
TEST(WrapMicrotestIsolated, SelectAllGather_Gfx1250SpxDdaTakesSymkWindowOnlyWhereItRuns) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_Gfx1250SpxDdaTakesSymkWindowOnlyWhereItRuns",
      []() {
        SymkRequestedHooks symk;
        ScopedHook ll128Eligible(g_allGatherDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t t) {
                                   return t != ncclInt32 && t != ncclFloat64;
                                 });
        const rcclArchThresholds* spx =
          real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, spx);
        EXPECT_GT(spx->agSymMinR2WhenDda, spx->symMaxR2[ncclFuncAllGather]) << "must cover the whole symk window";
        const rcclArchThresholds* dpx =
          real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        ASSERT_NE(nullptr, dpx);
        EXPECT_EQ(0u, dpx->agSymMinR2WhenDda) << "DPX is not tuned by this field";

        auto algo = [&](size_t totalBytes, ncclDataType_t dtype, bool graph, int nRanks = 4) {
          ScopedHook tuningCompute(g_tuningCompute,
                                   SelectSymkTuning(ncclFuncAllGather, ncclSymkKernelId_AllGather_ST, 64));
          ncclComm* comm = MakeGfx1250TdmComm(spx, /*spansTrays=*/false);
          comm->nRanks = nRanks;
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess,
                    rcclSelectAllGather(comm, nullptr, nullptr, totalBytes / ncclTypeSize(dtype) / (size_t)comm->nRanks,
                                        dtype, /*stream=*/nullptr, /*query=*/true, graph, &decision));
          DeleteCommWithArch(comm);
          return decision.algo;
        };
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        const int sym = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC;
        for (bool graph : {false, true}) {
          const char* mode = graph ? "capture" : "eager";
          for (int nRanks : {2, 3, 4}) {
            for (size_t bytes : {160 * kKiB, 256 * kKiB, 1 * kMiB, 2 * kMiB}) {
              for (const std::pair<ncclDataType_t, int> c :
                   {std::make_pair(ncclFloat32, ll128), {ncclFloat16, ll128}, {ncclBfloat16, ll128},
                    {ncclFloat8e4m3, ll128}, {ncclInt32, sym}, {ncclFloat64, sym}}) {
                EXPECT_EQ(c.second, algo(bytes, c.first, graph, nRanks))
                  << "dtype " << c.first << " bytes " << bytes << " ranks " << nRanks << " " << mode;
              }
            }
          }
          EXPECT_EQ(ll128, algo(4 * kMiB, ncclFloat32, graph)) << "fp32 4M, past symMaxR2, " << mode;
          EXPECT_EQ(NCCL_ALGO_RING, algo(8 * kMiB, ncclInt32, graph)) << "int32 8M, past symMaxR2, " << mode;
        }

        g_loadParam = ForceParam("RCCL_DDA_ENABLE", 0);
        EXPECT_EQ(sym, algo(1 * kMiB, ncclFloat32, false)) << "DDA disabled keeps symk";

        g_loadParam = ForceParam("RCCL_SYM_K_MIN_BYTES", 0);
        EXPECT_EQ(sym, algo(1 * kMiB, ncclFloat32, false)) << "RCCL_SYM_K_MIN_BYTES set";
        g_loadParam = ForceParam("RCCL_SYM_K_MAX_BYTES", 2 * kMiB);
        EXPECT_EQ(sym, algo(1 * kMiB, ncclFloat32, false)) << "RCCL_SYM_K_MAX_BYTES set";
      });
}

// Only the SPX table sets the narrow DDA LL one-shot width, and only up to 16 ranks.
TEST(WrapMicrotestIsolated, DdaFabricNarrowThreads_FromSpxTableUpTo16Ranks) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricNarrowThreads_FromSpxTableUpTo16Ranks",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        for (const std::pair<int, int> c : {std::make_pair(2, 256), {4, 256}, {16, 256}, {17, 0}, {32, 0}, {64, 0}}) {
          comm->nRanks = c.first;
          EXPECT_EQ(c.second, rcclDdaFabricNarrowThreads(comm)) << c.first << " ranks";
        }
        comm->nRanks = 16;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        EXPECT_EQ(0, rcclDdaFabricNarrowThreads(comm)) << "DPX";
        comm->archThresholds = nullptr;
        EXPECT_EQ(0, rcclDdaFabricNarrowThreads(comm)) << "no table";
        DeleteCommWithArch(comm);
      });
}

// The SPX table's small-comm ReduceScatter entry: Ring LL128 to 32M per rank on 8-32 ranks; 64 ranks keep 8M.
TEST(WrapMicrotestIsolated, ReduceScatterSmallComm_FromSpxTable) {
  RUN_ISOLATED_TEST(
      "Wrap_ReduceScatterSmallComm_FromSpxTable",
      []() {
        SetMicroEnvAbsent("NCCL_PROTO");
        ncclComm* comm = MakeGfx1250ProtocolComm(8);
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        for (const std::pair<int, size_t> c :
             {std::make_pair(8, 32 * kMiB), {16, 32 * kMiB}, {32, 32 * kMiB}, {64, 8 * kMiB}}) {
          comm->nRanks = c.first;
          EXPECT_EQ(NCCL_PROTO_LL128, RingProtocol(comm, ncclFuncReduceScatter, c.second)) << c.first << " ranks";
          EXPECT_EQ(NCCL_PROTO_SIMPLE, RingProtocol(comm, ncclFuncReduceScatter, c.second + 16)) << c.first << " ranks";
        }
        DeleteCommWithArch(comm);
      });
}

// The SPX table's 32-rank DDA caps: AllReduce LL and its one-shot to 2M, and LL128 to 64M; ReduceScatter keeps its
// own LL caps (1M, and 2M from 32 ranks through ddaRsLLLargeComm*). 16 and 64 ranks keep the 1M AllReduce LL tier and
// the 1M one-shot default; the two-shot keeps its 2M default; DPX sets none.
TEST(WrapMicrotestIsolated, DdaLargeComm_FromSpxTable) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLargeComm_FromSpxTable",
      []() {
        for (const char* v : {"RCCL_DDA_LL_THRESHOLD", "RCCL_DDA_LL128_THRESHOLD", "RCCL_DDA_LL_TWOSHOT_THRESHOLD",
                              "RCCL_DDA_LL_ONESHOT_THRESHOLD"}) {
          SetMicroEnvAbsent(v);
        }
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        struct Case {
          int nRanks;
          size_t arLL, arTwoShot, arOneShot, arLL128, rsLL;
        };
        const Case cases[] = {{16, kMiB, 2 * kMiB, kMiB, 128 * kMiB, kMiB},
                              {32, 2 * kMiB, 2 * kMiB, 2 * kMiB, 64 * kMiB, 2 * kMiB},
                              {64, kMiB, 2 * kMiB, kMiB, 128 * kMiB, 2 * kMiB}};
        for (const Case& c : cases) {
          comm->nRanks = c.nRanks;
          EXPECT_EQ(c.arLL, rcclDdaLLThreshold(comm, ncclFuncAllReduce)) << c.nRanks << " ranks";
          EXPECT_EQ(c.arTwoShot, rcclDdaLLTwoShotThreshold(comm)) << c.nRanks << " ranks";
          EXPECT_EQ(c.arOneShot, rcclDdaLLOneShotThreshold(comm)) << c.nRanks << " ranks";
          EXPECT_EQ(c.arLL128, rcclDdaLL128Threshold(comm, ncclFuncAllReduce)) << c.nRanks << " ranks";
          EXPECT_EQ(c.rsLL, rcclDdaLLThreshold(comm, ncclFuncReduceScatter)) << c.nRanks << " ranks";
        }
        comm->nRanks = 32;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        EXPECT_EQ(kMiB, rcclDdaLLOneShotThreshold(comm)) << "DPX";
        DeleteCommWithArch(comm);
      });
}

// RCCL_DDA_LL_ONESHOT_THRESHOLD, when set, wins over the SPX table's 32-rank one-shot ceiling.
TEST(WrapMicrotestIsolated, DdaLLOneShotThreshold_EnvOverridesLargeComm) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaLLOneShotThreshold_EnvOverridesLargeComm",
      []() {
        SetMicroEnv("RCCL_DDA_LL_ONESHOT_THRESHOLD", "2097152");
        g_loadParam = ForceParam("RCCL_DDA_LL_ONESHOT_THRESHOLD", int64_t(2) << 20);
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        comm->nRanks = 32;
        EXPECT_EQ(2 * kMiB, rcclDdaLLOneShotThreshold(comm));
        DeleteCommWithArch(comm);
      });
}

// Only the DPX table sets the AllGather LL128 block size and block cap.
TEST(WrapMicrotestIsolated, DdaFabricAgLL128Shape_FromDpxTable) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricAgLL128Shape_FromDpxTable",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->ddaFabricMaxBlocks = 96;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        const std::pair<size_t, int> threads[] = {
            {4 * kMiB - 1, 0}, {4 * kMiB, 256}, {32 * kMiB, 256}, {32 * kMiB + 1, 0}};
        for (const auto& c : threads) {
          EXPECT_EQ(c.second, rcclDdaFabricAgLL128Threads(comm, c.first)) << c.first;
        }
        const std::pair<size_t, int> blocks[] = {{kMiB - 1, 96}, {kMiB, 75}, {32 * kMiB, 75}, {32 * kMiB + 1, 96}};
        for (const auto& c : blocks) {
          EXPECT_EQ(c.second, rcclDdaFabricAgLL128Blocks(comm, c.first)) << c.first;
        }
        comm->ddaFabricMaxBlocks = 48;
        EXPECT_EQ(48, rcclDdaFabricAgLL128Blocks(comm, 8 * kMiB)) << "init cap still bounds it";
        comm->ddaFabricMaxBlocks = 96;
        for (const rcclArchThresholds* table :
             {real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX),
              static_cast<const rcclArchThresholds*>(nullptr)}) {
          comm->archThresholds = table;
          EXPECT_EQ(0, rcclDdaFabricAgLL128Threads(comm, 8 * kMiB));
          EXPECT_EQ(96, rcclDdaFabricAgLL128Blocks(comm, 8 * kMiB));
        }
        DeleteCommWithArch(comm);
      });
}

// The gfx1250 tables run the batched ReduceScatter LL128 kernel on 256 threads. RCCL_IGNORE_ARCH_TABLE=1 and no comm
// leave 0, which keeps 512.
TEST(WrapMicrotestIsolated, DdaFabricRsLL128Threads_FromGfx1250Tables) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricRsLL128Threads_FromGfx1250Tables",
      []() {
        int64_t ignoreTable = 0;
        g_loadParam = [&ignoreTable](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_IGNORE_ARCH_TABLE") == 0 ? ignoreTable : def;
        };
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        EXPECT_EQ(256, rcclDdaFabricRsLL128Threads(comm)) << "DPX";
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        EXPECT_EQ(256, rcclDdaFabricRsLL128Threads(comm)) << "SPX";
        ignoreTable = 1;
        EXPECT_EQ(0, rcclDdaFabricRsLL128Threads(comm)) << "RCCL_IGNORE_ARCH_TABLE=1";
        EXPECT_EQ(0, rcclDdaFabricRsLL128Threads(nullptr));
        DeleteCommWithArch(comm);
      });
}

// The gfx1250 tables run the peer-parallel ReduceScatter LL128 kernel to 2M/4M/16M at 4/8/16 ranks and 32M from 32.
// RCCL_IGNORE_ARCH_TABLE=1 and no comm leave 0, which keeps the batched kernel.
TEST(WrapMicrotestIsolated, DdaFabricRsLL128PeerMaxBytes_FromGfx1250Tables) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricRsLL128PeerMaxBytes_FromGfx1250Tables",
      []() {
        int64_t ignoreTable = 0;
        g_loadParam = [&ignoreTable](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_IGNORE_ARCH_TABLE") == 0 ? ignoreTable : def;
        };
        ncclComm* comm = MakeCommWithArch("gfx1250");
        const std::pair<rcclTuningPartition, const char*> tables[] = {{RCCL_TUNING_PARTITION_SPX, "SPX"},
                                                                       {RCCL_TUNING_PARTITION_DPX, "DPX"}};
        const std::pair<int, size_t> cases[] = {
            {4, 2 * kMiB}, {8, 4 * kMiB}, {16, 16 * kMiB}, {32, 32 * kMiB}, {64, 32 * kMiB}};
        for (const auto& t : tables) {
          comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", t.first);
          ASSERT_NE(nullptr, comm->archThresholds);
          for (const auto& c : cases) {
            comm->nRanks = c.first;
            EXPECT_EQ(c.second, rcclDdaFabricRsLL128PeerMaxBytes(comm)) << t.second << " " << c.first;
          }
        }
        ignoreTable = 1;
        EXPECT_EQ(0u, rcclDdaFabricRsLL128PeerMaxBytes(comm)) << "RCCL_IGNORE_ARCH_TABLE=1";
        EXPECT_EQ(0u, rcclDdaFabricRsLL128PeerMaxBytes(nullptr));
        DeleteCommWithArch(comm);
      });
}

// DDA IPC AllReduce tree kernel copy cap: 4 MiB on gfx942 and gfx950, also under RCCL_IGNORE_ARCH_TABLE=1.
// gfx1250 and no comm give 0.
TEST(WrapMicrotestIsolated, DdaIpcArTreeKernelCopyMaxBytes_FromTable) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaIpcArTreeKernelCopyMaxBytes_FromTable",
      []() {
        int64_t ignoreTable = 0;
        g_loadParam = [&ignoreTable](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_IGNORE_ARCH_TABLE") == 0 ? ignoreTable : def;
        };
        for (const char* arch : {"gfx942", "gfx950"}) {
          ncclComm* comm = MakeCommWithArch(arch);
          comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, comm->archThresholds) << arch;
          ignoreTable = 0;
          EXPECT_EQ(4 * kMiB, rcclDdaIpcArTreeKernelCopyMaxBytes(comm)) << arch;
          ignoreTable = 1;
          EXPECT_EQ(4 * kMiB, rcclDdaIpcArTreeKernelCopyMaxBytes(comm)) << arch << " RCCL_IGNORE_ARCH_TABLE=1";
          DeleteCommWithArch(comm);
        }
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        ignoreTable = 0;
        EXPECT_EQ(0u, rcclDdaIpcArTreeKernelCopyMaxBytes(comm)) << "gfx1250";
        EXPECT_EQ(0u, rcclDdaIpcArTreeKernelCopyMaxBytes(nullptr));
        DeleteCommWithArch(comm);
      });
}

// The gfx1250 tables run ReduceScatter DDA LL to 1M, and to 2M from 32 ranks. LL128 runs to 224M on SPX and 4M on DPX
// below 8 ranks, then to 256M on SPX (512M from 32 ranks) and to 1M per rank on DPX.
TEST(WrapMicrotestIsolated, DdaRsTierCaps_FromGfx1250Tables) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaRsTierCaps_FromGfx1250Tables",
      []() {
        for (const char* v : {"RCCL_DDA_LL", "RCCL_DDA_LL_THRESHOLD", "RCCL_DDA_LL128", "RCCL_DDA_LL128_THRESHOLD"}) {
          SetMicroEnvAbsent(v);
        }
        ncclComm* comm = MakeCommWithArch("gfx1250");
        struct Case {
          int nRanks;
          size_t ll, spxLL128, dpxLL128;
        };
        const Case cases[] = {{4, kMiB, 224 * kMiB, 4 * kMiB},
                              {8, kMiB, 256 * kMiB, 8 * kMiB},
                              {16, kMiB, 256 * kMiB, 16 * kMiB},
                              {32, 2 * kMiB, 512 * kMiB, 32 * kMiB},
                              {64, 2 * kMiB, 512 * kMiB, 64 * kMiB}};
        for (const bool dpx : {false, true}) {
          comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds(
              "gfx1250", dpx ? RCCL_TUNING_PARTITION_DPX : RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, comm->archThresholds);
          const char* name = dpx ? "DPX" : "SPX";
          for (const Case& c : cases) {
            comm->nRanks = c.nRanks;
            EXPECT_EQ(c.ll, rcclDdaLLThreshold(comm, ncclFuncReduceScatter)) << name << " " << c.nRanks;
            EXPECT_EQ(dpx ? c.dpxLL128 : c.spxLL128, rcclDdaLL128Threshold(comm, ncclFuncReduceScatter))
              << name << " " << c.nRanks;
          }
        }
        DeleteCommWithArch(comm);
      });
}

// The ReduceScatter LL128 launch-shape table is the comm's gfx1250 SPX table from rankScaledMinRanks (8) ranks.
// Fewer ranks, RCCL_IGNORE_ARCH_TABLE=1 and no comm leave null, which keeps the plain batched launch.
TEST(WrapMicrotestIsolated, DdaFabricRsLL128ShapeTable_FromRankScaledMinRanks) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricRsLL128ShapeTable_FromRankScaledMinRanks",
      []() {
        int64_t ignoreTable = 0;
        g_loadParam = [&ignoreTable](const char* env, int64_t def) -> int64_t {
          return std::strcmp(env, "RCCL_IGNORE_ARCH_TABLE") == 0 ? ignoreTable : def;
        };
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        comm->nRanks = 4;
        EXPECT_EQ(nullptr, rcclDdaFabricRsLL128ShapeTable(comm)) << "4 ranks";
        comm->nRanks = 8;
        EXPECT_EQ(comm->archThresholds, rcclDdaFabricRsLL128ShapeTable(comm)) << "8 ranks";
        ignoreTable = 1;
        EXPECT_EQ(nullptr, rcclDdaFabricRsLL128ShapeTable(comm)) << "RCCL_IGNORE_ARCH_TABLE=1";
        EXPECT_EQ(nullptr, rcclDdaFabricRsLL128ShapeTable(nullptr));
        DeleteCommWithArch(comm);
      });
}

// DDA LL128 AlltoAll reads its own ddaA2aLL128* window, inclusive at both ends; a synthetic table pins
// the accessors. The real tables and no table keep 0 threads; SPX and no table keep the init cap, and DPX
// caps the grid at 72 blocks from 256 KiB to 16 MiB, where DPX runs LL128 (LL stops at 128 KiB).
TEST(WrapMicrotestIsolated, DdaFabricA2aLL128Shape_FromTable) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricA2aLL128Shape_FromTable",
      []() {
        rcclArchThresholds tbl = *real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        tbl.ddaA2aLL128Threads = 512;
        tbl.ddaA2aLL128ThreadsMinBytes = 4 * kMiB;
        tbl.ddaA2aLL128ThreadsMaxBytes = 16 * kMiB;
        tbl.ddaA2aLL128MaxBlocks = 64;
        tbl.ddaA2aLL128MaxBlocksMinBytes = 2 * kMiB;
        tbl.ddaA2aLL128MaxBlocksMaxBytes = 8 * kMiB;
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->ddaFabricMaxBlocks = 96;
        comm->archThresholds = &tbl;
        const std::pair<size_t, int> threads[] = {
            {4 * kMiB - 1, 0}, {4 * kMiB, 512}, {16 * kMiB, 512}, {16 * kMiB + 1, 0}};
        for (const auto& c : threads) {
          EXPECT_EQ(c.second, rcclDdaFabricA2aLL128Threads(comm, c.first)) << c.first;
        }
        const std::pair<size_t, int> blocks[] = {
            {2 * kMiB - 1, 96}, {2 * kMiB, 64}, {8 * kMiB, 64}, {8 * kMiB + 1, 96}};
        for (const auto& c : blocks) {
          EXPECT_EQ(c.second, rcclDdaFabricA2aLL128Blocks(comm, c.first)) << c.first;
        }
        comm->ddaFabricMaxBlocks = 48;
        EXPECT_EQ(48, rcclDdaFabricA2aLL128Blocks(comm, 4 * kMiB)) << "init cap still bounds it";
        comm->ddaFabricMaxBlocks = 96;
        for (const rcclArchThresholds* table :
             {real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX),
              real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX),
              static_cast<const rcclArchThresholds*>(nullptr)}) {
          comm->archThresholds = table;
          EXPECT_EQ(0, rcclDdaFabricA2aLL128Threads(comm, 8 * kMiB));
        }
        for (const rcclArchThresholds* table :
             {real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX),
              static_cast<const rcclArchThresholds*>(nullptr)}) {
          comm->archThresholds = table;
          EXPECT_EQ(96, rcclDdaFabricA2aLL128Blocks(comm, 8 * kMiB));
        }
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        const std::pair<size_t, int> dpxBlocks[] = {
            {256 * kKiB - 1, 96}, {256 * kKiB, 72}, {2 * kMiB + 1, 72}, {16 * kMiB, 72}, {16 * kMiB + 1, 96}};
        for (const auto& c : dpxBlocks) {
          EXPECT_EQ(c.second, rcclDdaFabricA2aLL128Blocks(comm, c.first)) << c.first;
        }
        comm->ddaFabricMaxBlocks = 48;
        EXPECT_EQ(48, rcclDdaFabricA2aLL128Blocks(comm, 8 * kMiB)) << "DPX cap never widens the init cap";
        for (int n : {8, 16, 32, 64}) {
          comm->nRanks = n;
          EXPECT_EQ(128 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAlltoAll)) << n;
          EXPECT_EQ(16 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncAlltoAll)) << n;
        }
        // SPX runs AllToAll LL128 to 64 MiB at every rank count; DPX above stays at 16 MiB.
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        for (int n : {2, 4, 8, 16, 32, 64}) {
          comm->nRanks = n;
          EXPECT_EQ(128 * kKiB, rcclDdaLLThreshold(comm, ncclFuncAlltoAll)) << n;
          EXPECT_EQ(64 * kMiB, rcclDdaLL128Threshold(comm, ncclFuncAlltoAll)) << n;
        }
        DeleteCommWithArch(comm);
      });
}

// On the SPX table each AllToAll LL128 slot of the default LL128 region (RCCL_DDA_FABRIC_LL128_BUFFER_SIZE) must carry
// a 64 MiB total at every rank count. The slot math is ddaLL128A2AMaxPerChunkBytes: one staging area per rank in one
// bank.
TEST(WrapMicrotestIsolated, DdaFabricScratch_SpxCarriesA2aLL128Ceiling) {
  RUN_ISOLATED_TEST(
      "Wrap_DdaFabricScratch_SpxCarriesA2aLL128Ceiling",
      []() {
        constexpr size_t kLL128RegionDefault = 576 * kMiB;  // RCCL_DDA_FABRIC_LL128_BUFFER_SIZE default
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        for (int n : {2, 3, 4, 8, 16, 32, 64}) {
          comm->nRanks = n;
          const size_t ceiling = rcclDdaLL128Threshold(comm, ncclFuncAlltoAll);
          ASSERT_EQ(64 * kMiB, ceiling) << n;
          const size_t slotWords = dda::common::ddaLL128SlotWords(dda::common::ddaBankSize(kLL128RegionDefault), n, 1);
          const size_t perPeer = (ceiling + (size_t)n - 1) / (size_t)n;
          EXPECT_GE(dda::common::ddaLL128SlotPayloadBytes(slotWords), perPeer) << n << " ranks";
        }
        DeleteCommWithArch(comm);
      });
}

// gfx1250 SPX symMaxR2[ReduceScatter] is 0: at and above symMinR2 (2 MiB) symk stays withdrawn even when requested.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Gfx1250NeverPicksSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_Gfx1250NeverPicksSymmetric",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        comm->symmetricSupport = 1;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        for (size_t totalBytes : {size_t{2} << 20, size_t{256} << 20}) {
          for (ncclRedOp_t op : {ncclSum, ncclAvg}) {
            rcclCollDecision decision{};
            EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, totalBytes / sizeof(float),
                                                            ncclFloat32, op, /*query=*/false, &decision));
            EXPECT_NE((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo) << totalBytes << " op " << op;
            EXPECT_EQ(NCCL_ALGO_RING, decision.algo) << totalBytes << " op " << op;
          }
        }
        DeleteCommWithArch(comm);
      });
}

// gfx1250 SPX ReduceScatter: DDA LL to 1M and 2M from 32 ranks, LL128 to 224M below 8 ranks, 256M from 8 and
// 512M from 32, then Ring.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Gfx1250SpxLL128Caps) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_Gfx1250SpxLL128Caps",
      []() {
        ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                return true;
                              });
        ScopedHook ll128Eligible(g_reduceScatterDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                   return true;
                                 });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nNodes = 1;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
        ASSERT_NE(nullptr, comm->archThresholds);
        // The LL128 launch shape: narrow blocks for the shards LL handed over and slice packing, both on SPX only.
        // DPX sets 256-thread batched blocks from 8 ranks and keeps a slice a warp.
        EXPECT_EQ(1 * kMiB, comm->archThresholds->rsDdaLL128NarrowMaxPerRank);
        EXPECT_TRUE(comm->archThresholds->rsDdaLL128PackSlices);
        const rcclArchThresholds* dpx =
            real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
        ASSERT_NE(nullptr, dpx);
        EXPECT_EQ(256, dpx->ddaRsLL128Threads);
        EXPECT_EQ(8, dpx->rankScaledMinRanks);
        EXPECT_EQ(0u, dpx->rsDdaLL128NarrowMaxPerRank);
        EXPECT_FALSE(dpx->rsDdaLL128PackSlices);
        auto algo = [&](size_t totalBytes) {
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr,
                                                          totalBytes / sizeof(float) / (size_t)comm->nRanks,
                                                          ncclFloat32, ncclSum, /*query=*/false, &decision));
          return decision.algo;
        };
        const int ll = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL;
        const int ll128 = (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128;
        const std::pair<int, size_t> llCases[] = {{4, 1 * kMiB}, {8, 1 * kMiB}, {16, 1 * kMiB}, {32, 2 * kMiB}};
        for (const auto& c : llCases) {
          comm->nRanks = c.first;
          EXPECT_EQ(ll, algo(c.second)) << c.first;
          EXPECT_EQ(ll128, algo(c.second + (size_t)c.first * sizeof(float))) << c.first;
        }
        const std::pair<int, size_t> cases[] = {
            {4, 224 * kMiB}, {8, 256 * kMiB}, {16, 256 * kMiB}, {32, 512 * kMiB}, {64, 512 * kMiB}};
        for (const auto& c : cases) {
          comm->nRanks = c.first;
          EXPECT_EQ(ll128, algo(c.second)) << c.first;
          EXPECT_EQ(NCCL_ALGO_RING, algo(c.second + (size_t)c.first * sizeof(float))) << c.first;
        }
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_DdaFabricLLChosenOnGfx1250) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DdaFabricLLChosenOnGfx1250",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(1));
        ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                return true;
                              });
        ncclComm* blocksComm = nullptr;
        size_t blocksCount = 0;
        ncclDataType_t blocksType = ncclInt8;
        ScopedHook llBlocks(g_reduceScatterDdaFabricLLBlocks,
                            [&](ncclComm* c, size_t count, ncclDataType_t type) -> uint32_t {
                              blocksComm = c;
                              blocksCount = count;
                              blocksType = type;
                              return 133;
                            });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, decision.algo);

        EXPECT_EQ(NCCL_PROTO_LL, decision.protocol);
        EXPECT_EQ(133u, decision.nMaxChannels);  // proves ncclReduceScatterDdaFabricLLBlocks ran, not a sibling
        EXPECT_EQ(comm, blocksComm);
        EXPECT_EQ(8u, blocksCount);
        EXPECT_EQ(ncclFloat32, blocksType);
        DeleteCommWithArch(comm);
      });
}


TEST(WrapMicrotestIsolated, SelectReduceScatter_DdaFabricLL128ChosenWhenLLNotEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DdaFabricLL128ChosenWhenLLNotEligible",
      []() {
        g_loadParam = [](const char* env, int64_t def) -> int64_t {
          if (std::strcmp(env, "RCCL_DDA_LL128") == 0) return 1;
          if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) return INT64_MAX;
          return def;
        };
        ScopedHook ll128Eligible(g_reduceScatterDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                   return true;
                                 });
        ncclComm* blocksComm = nullptr;
        size_t blocksCount = 0;
        ncclDataType_t blocksType = ncclInt8;
        ScopedHook ll128Blocks(g_reduceScatterDdaFabricLL128Blocks,
                               [&](ncclComm* c, size_t count, ncclDataType_t type) -> uint32_t {
                                 blocksComm = c;
                                 blocksCount = count;
                                 blocksType = type;
                                 return 134;
                               });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, decision.algo);

        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(134u, decision.nMaxChannels);  // proves ncclReduceScatterDdaFabricLL128Blocks ran, not a sibling
        EXPECT_EQ(comm, blocksComm);
        EXPECT_EQ(8u, blocksCount);
        EXPECT_EQ(ncclFloat32, blocksType);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_DdaFabricLLThresholdBoundary) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DdaFabricLLThresholdBoundary",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_DDA_LL") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_DDA_LL_THRESHOLD") == 0) return int64_t(32);
          if (std::strcmp(env, "RCCL_DDA_LL128") == 0) return int64_t(0);
          return deft;
        };
        ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ScopedHook vmmEligible(g_reduceScatterDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision atCutoff{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &atCutoff));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, atCutoff.algo);
        rcclCollDecision pastCutoff{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/9, ncclFloat32,
                                                        ncclSum, /*query=*/false, &pastCutoff));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, pastCutoff.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_DdaFabricLL128ThresholdBoundary) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DdaFabricLL128ThresholdBoundary",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_DDA_LL") == 0) return int64_t(0);
          if (std::strcmp(env, "RCCL_DDA_LL128") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) return int64_t(32);
          return deft;
        };
        ScopedHook ll128Eligible(g_reduceScatterDdaFabricLL128Eligible,
                                 [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                   return true;
                                 });
        ScopedHook vmmEligible(g_reduceScatterDdaFabricEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        rcclCollDecision atCutoff{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &atCutoff));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, atCutoff.algo);
        rcclCollDecision pastCutoff{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/9, ncclFloat32,
                                                        ncclSum, /*query=*/false, &pastCutoff));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_VMM, pastCutoff.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_DdaIpcChosenOnNonGfx1250Arch) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DdaIpcChosenOnNonGfx1250Arch",
      []() {
        ScopedHook ipcEligible(g_reduceScatterDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                 return true;
                               });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 8; // rcclDdaEnabled (called directly here) needs >=8 for gfx942
        comm->nNodes = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, decision.algo);

        DeleteCommWithArch(comm);
      });
}

// The real tables set the 8-rank DDA IPC AlltoAll cap: gfx950 takes DDA IPC to 64 MiB total, gfx942 to 4 MiB.
// Totals above the cap take Direct p2p under the default CTA policy.
TEST(WrapMicrotestIsolated, SelectAlltoAll_DdaIpcCapFollowsTheArchTable) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_DdaIpcCapFollowsTheArchTable",
      []() {
        ScopedHook ipcEligible(g_allToAllDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        const int ipc = (int)rcclAddonAlgos_t::RCCL_DDA_IPC;
        const int direct = (int)rcclAddonAlgos_t::RCCL_DIRECT_ALLTOALL;
        constexpr size_t kLineFloats = 16 / sizeof(float);
        struct Case {
          const char* arch;
          size_t mib;         // total MiB
          size_t extraLines;  // 16-byte lines per peer on top
          int algo;
        };
        const Case cases[] = {
            {"gfx950", 4, 0, ipc},
            {"gfx950", 4, 1, ipc},
            {"gfx950", 16, 0, ipc},
            {"gfx950", 64, 0, ipc},
            {"gfx950", 64, 1, direct},
            {"gfx942", 4, 0, ipc},
            {"gfx942", 4, 1, direct},
            {"gfx942", 64, 0, direct},
        };
        for (const Case& c : cases) {
          ncclComm* comm = MakeCommWithArch(c.arch);
          comm->nRanks = 8;
          comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds(c.arch, RCCL_TUNING_PARTITION_SPX);
          EXPECT_NE(nullptr, comm->archThresholds) << c.arch;
          EXPECT_EQ(std::strcmp(c.arch, "gfx950") == 0 ? 64 * kMiB : 4 * kMiB,
                    comm->archThresholds->ddaVmmMax[ncclFuncAlltoAll]);
          const size_t count = c.mib * kMiB / comm->nRanks / sizeof(float) + c.extraLines * kLineFloats;
          EXPECT_EQ(c.algo, SelectAlltoAllAlgo(comm, count)) << c.arch << " " << c.mib << " MiB + " << c.extraLines;
          DeleteCommWithArch(comm);
        }
      });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_ZeroCtaPreservesFourMiBDdaCap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_ZeroCtaPreservesFourMiBDdaCap",
      []() {
        ScopedHook ipcEligible(g_allToAllDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ScopedHook ceScratch(g_ceScratchAvailable,
                             [](ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t) { return true; });
        alignas(256) uint8_t send[256]{};
        alignas(256) uint8_t recv[256]{};
        for (const char* arch : {"gfx950", "gfx942"}) {
          const rcclArchThresholds* table =
            real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
          ASSERT_NE(nullptr, table);
          EXPECT_EQ(std::strcmp(arch, "gfx950") == 0 ? 4 * kMiB : 0,
                    table->ddaA2aIpcZeroCtaMaxBytes);
          ncclComm* comm = MakeCeScratchComm(arch, table, send, 128 * kMiB);
          comm->nRanks = 8;
          comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
          for (const size_t total : {4 * kMiB, 4 * kMiB + 128, 64 * kMiB, 64 * kMiB + 128}) {
            const size_t count = total / 8 / sizeof(float);
            for (const bool query : {false, true}) {
              rcclCollDecision decision{};
              EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, send, recv, count, ncclFloat32,
                                                        nullptr, query, false, &decision));
              EXPECT_EQ(total <= 4 * kMiB ? (int)RCCL_DDA_IPC : (int)RCCL_CE_SCRATCH, decision.algo)
                << arch << " total=" << total << " query=" << query;
            }
            rcclCollDecision captured{};
            EXPECT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, send, recv, count, ncclFloat32,
                                                      nullptr, true, true, &captured));
            EXPECT_EQ(total <= 4 * kMiB ? (int)RCCL_DDA_IPC : (int)RCCL_DIRECT_ALLTOALL, captured.algo);
            {
              ScopedHook forceCe(g_paramForceCe, []() { return int64_t(0); });
              EXPECT_EQ(total <= 4 * kMiB ? (int)RCCL_DDA_IPC : (int)RCCL_DIRECT_ALLTOALL,
                        SelectAlltoAllAlgo(comm, count));
            }
            {
              ScopedHook unavailable(g_ceScratchAvailable,
                                     [](ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t) {
                                       return false;
                                     });
              EXPECT_EQ(total <= 4 * kMiB ? (int)RCCL_DDA_IPC : (int)RCCL_DIRECT_ALLTOALL,
                        SelectAlltoAllAlgo(comm, count));
            }
            {
              ScopedHook registered(g_ceAvailable,
                                    [](ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
                                       ncclDevrWindow*, ncclDevrWindow*) { return true; });
              EXPECT_EQ(total <= 4 * kMiB ? (int)RCCL_DDA_IPC : (int)RCCL_CE_REGISTERED,
                        SelectAlltoAllAlgo(comm, count));
            }
          }
          DeleteCommWithArch(comm);
        }
      });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_ExplicitDdaCapOverridesZeroCtaDefault) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_ExplicitDdaCapOverridesZeroCtaDefault",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_THRESHOLD", int64_t(96) << 20);
        ScopedHook ipcEligible(g_allToAllDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks = 8;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx950", RCCL_TUNING_PARTITION_SPX);
        EXPECT_EQ((int)RCCL_DDA_IPC, SelectAlltoAllAlgo(comm, 96 * kMiB / 8 / sizeof(float)));
        EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL,
                  SelectAlltoAllAlgo(comm, 96 * kMiB / 8 / sizeof(float) + 16 / sizeof(float)));
        DeleteCommWithArch(comm);
      });
}

// Hierarchical, live mode: sidesteps rcclHierarchicalAlgoInfo's inter/intra
// sub-comm dereferencing (only called when query=true), same reasoning as
// the AllGather Hierarchical test.
TEST(WrapMicrotestIsolated, SelectReduceScatter_HierarchicalChosenLiveMode) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_HierarchicalChosenLiveMode",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 16; // rcclHierarchicalTempBufferSize(16, false, true) == 128MiB
        comm->nRanks = 16;
        comm->hierarchicalCommsInitialized = true;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER, decision.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_InsideGroupExcludesHierarchical) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_InsideGroupExcludesHierarchical",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 16;
        comm->nRanks = 16;
        comm->hierarchicalCommsInitialized = true;
        ncclGroupDepth = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Hierarchical only fires for op==ncclSum -- proven separately since avg is
// otherwise symmetric-eligible territory and could mask this gate.
TEST(WrapMicrotestIsolated, SelectReduceScatter_HierarchicalGatedOnSumOpOnly) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_HierarchicalGatedOnSumOpOnly",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 16;
        comm->nRanks = 16;
        comm->hierarchicalCommsInitialized = true;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclAvg, /*query=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// query=true's NCCLCHECK(rcclHierarchicalAlgoInfo(...)) success continuation
// (decision->protocol/nMaxChannels assignment right after it) had never
// executed -- the other query=true test through this path
// (GetCollImplInfo_ReduceScatterHierarchicalGetAlgoInfoFailurePropagates,
// further down this file) deliberately forces failure, so the line right
// after the NCCLCHECK never
// ran. This proves the success continuation independently.
TEST(WrapMicrotestIsolated, SelectReduceScatter_HierarchicalQueryModeSucceeds) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_HierarchicalQueryModeSucceeds",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 9;
          return ncclSuccess;
        });
        ncclComm* interComm = MakeCommWithArch("gfx90a"); // not Direct-eligible -> falls to getAlgoInfo
        interComm->nRanks = 16;
        interComm->nNodes = 1;
        ncclComm* intraComm = MakeCommWithArch("gfx90a");
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 16;
        comm->nRanks = 16;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/true, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER, decision.algo);
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(9, decision.nMaxChannels);
        DeleteCommWithArch(comm);
        DeleteCommWithArch(interComm);
        DeleteCommWithArch(intraComm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_DirectChosenWhenEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DirectChosenWhenEligible",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        comm->nRanks = 1;
        comm->p2pnChannels = 23;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/1048576 / 4, ncclFloat32, ncclSum,
                                          /*query=*/false, &decision)); // 1MiB total, within [128KiB,2MiB]
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_REDUCESCATTER, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(23, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_InsideGroupExcludesDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_InsideGroupExcludesDirect",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        comm->nRanks = 1;
        ncclGroupDepth = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/1048576 / 4, ncclFloat32, ncclSum,
                                          /*query=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// The `op < ncclAvg` conjunct excludes ncclAvg and the PreMulSum ops from the
// Direct path (see the production comment above it). Every Direct test uses
// ncclSum, which is far below ncclAvg, so none can tell `<` from `<=` -- a
// mutation sweep confirmed the `<` -> `<=` mutant survives. ncclAvg is the
// first op the guard must reject, so it is the only value that distinguishes
// them: same comm and size as the test above, only the op differs.
TEST(WrapMicrotestIsolated, SelectReduceScatter_AvgOpIsExcludedFromDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_AvgOpIsExcludedFromDirect",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        comm->nRanks = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess,
                  rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/1048576 / 4, ncclFloat32, ncclAvg,
                                          /*query=*/false, &decision));
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo) << "ncclAvg must fall through to the plain-kernel path";
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclSelectReduceScatter's CE returns: eager CE (RCCL_CE_2SHOT algo id) once
// staging exists, RCCL_CE_REGISTERED while it is still null so enqueue allocates
// it, and the late arm when early arms are skipped (e.g. symEligible). All off
// by default (SelectReduceScatter_DoesNotChooseCeWhenParamsDefaultOff); every
// case here turns RCCL_CE_REDUCESCATTER on, and runs isolated so its params do
// not leak. User-buffer registration is not required: CE RS always stages
// through ceARTmpBuf and has no message-size cap. symSuppressedByMin/Max cannot
// fire: rccl_arch_thresholds_fakes.cc leaves the table null, so symEligible is
// exactly what the g_isSymmetricKernelRequested seam says.
// ===========================================================================

namespace {
int64_t EnabledCeReduceScatterParams(const char* env, int64_t deft) {
  if (std::strcmp(env, "RCCL_CE_REDUCESCATTER") == 0) return int64_t(1);
  return deft;
}

// rcclUseCeReduceScatter requires ncclCeImplemented. Opt-in CE RS select tests
// must flip the driver seam or every arm declines before CTA/staging checks run.

void EnableCeReduceScatterForSelectTest() {
  g_loadParam = EnabledCeReduceScatterParams;
  g_ceImplemented = true;
}

// This binary links the real computeLsaTeamSize (dev_runtime.cc, compiled as a
// source). Without a cached spanning team, ncclDevrIsOneLsaTeam walks null
// rankToNode when nRanks > 1 (SIGSEGV).
// Call after the final nRanks assignment, matching the AllReduce CE select tests.
void ArmSpanningLsaTeam(ncclComm* comm) {
  comm->devrState.bigSize = 1;
  comm->devrState.lsaTeamSize = comm->nRanks;
}

constexpr int kCeRsRegisteredArmRanks = 4;
}  // namespace

// Staging ready + CTA ZERO + opt-in: eager CE path (RCCL_CE_2SHOT). User buffers
// need not be symmetrically registered.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeChosenWhenEnabledAndStagingBufferReady) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeChosenWhenEnabledAndStagingBufferReady",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook localBlocks(g_ceLocalReduceBlocks, [](ncclDataType_t, size_t) { return 19; });
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(19, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// CTA_POLICY_ZERO is required; without it CE must not be selected.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeDeclinedWithoutCtaPolicyZero) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeDeclinedWithoutCtaPolicyZero",
      []() {
        EnableCeReduceScatterForSelectTest();
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// The block calculator gets recvcount itself, not recvcount/nRanks (AllReduce's argument) nor
// recvcount*nRanks. nRanks 4 / recvcount 16 keeps all three distinct so the assertion can fail.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CePassesShardCountToBlockCalculator) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CePassesShardCountToBlockCalculator",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook localBlocks(g_ceLocalReduceBlocks, [](ncclDataType_t type, size_t chunkElems) {
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(16u, chunkElems); // recvcount, not recvcount/nRanks (4) or recvcount*nRanks (64)
          return 23;
        });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = 4;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/16, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ(23, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// The arm's `ceARTmpBuf != NULL` conjunct is driven from both sides by
// SelectReduceScatter_CeOptInSelectsRegisteredThenEager further down.

// CE ReduceScatter has no message-size cap (unlike CE AllReduce 2-shot). A
// former AllReduce cap value must not reject a larger ReduceScatter.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeAcceptsMessagePastAllReduceCap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeAcceptsMessagePastAllReduceCap",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MAX_BYTES") == 0) return int64_t(4096);
          return EnabledCeReduceScatterParams(env, deft);
        };
        g_ceImplemented = true;
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = 4;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // One element past what the AllReduce 2-shot cap would have allowed.
        const size_t pastFormerArCap = 4096 / (sizeof(float) * 4) + 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, pastFormerArCap, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Eager CE beats a DDA IPC candidate: SelectReduceScatter_DdaIpcChosenOnNonGfx1250Arch reaches
// RCCL_DDA_IPC from this same comm, but the CE arm sits ahead of the DDA block.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CePreemptsDdaIpc) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CePreemptsDdaIpc",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook ipcEligible(g_reduceScatterDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                 return true;
                               });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 8; // rcclDdaEnabled needs >=8 for gfx942
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 1;
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// CE now outranks DDA even on the fabric arch, where DDA used to win. The DDA
// block no longer ORs in ddaFabricArch: both CE arms return before it, so a
// call that reaches DDA has already declined CE.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeRegisteredPreemptsDdaFabricOnGfx1250) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeRegisteredPreemptsDdaFabricOnGfx1250",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_REDUCESCATTER") == 0) return int64_t(1);
          if (std::strcmp(env, "RCCL_DDA_LL") == 0) return int64_t(1);
          return deft;
        };
        g_ceImplemented = true;
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                return true;
                              });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 1;
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        // comm->ceColl.ceARTmpBuf left null, which is the arm under test.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Same preemption for the IPC tier without user-buffer registration (staging still
// null, so the enqueue-init arm is the one in play).
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeRegisteredPreemptsDdaIpcOnNonGfx1250) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeRegisteredPreemptsDdaIpcOnNonGfx1250",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook ipcEligible(g_reduceScatterDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                 return true;
                               });
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nRanks = 8;
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 1;
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        // comm->ceColl.ceARTmpBuf left null, which is the arm under test.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_DDA_IPC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late arm: symEligible skips the eager CE arms; the late arm still selects CE
// over symk. User-buffer registration is not required.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeRegisteredChosenWhenAvailableAndPolicyZero) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeRegisteredChosenWhenAvailableAndPolicyZero",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ScopedHook localBlocks(g_ceLocalReduceBlocks, [](ncclDataType_t type, size_t chunkElems) {
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(8u, chunkElems);
          return 31;
        });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(31, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// Late arm requires CTA_POLICY_ZERO.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeRegisteredDeclinedWithoutPolicyZero) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeRegisteredDeclinedWithoutPolicyZero",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        // CTA DEFAULT blocks CE; symEligible still selects the symmetric kernel.
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late-arm op gate (Sum||Prod||Min||Max). symEligible needs Sum or Avg, so Prod/Min/Max
// reach the late arm without the early CE arms claiming them first when staging is null
// and size is under the cap -- early arms still run for those ops; use staging-null under
// cap without symEligible so the enqueue-init arm exercises the same op list.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeRegisteredChosenWithNonSumOps) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeRegisteredChosenWithNonSumOps",
      []() {
        EnableCeReduceScatterForSelectTest();
        for (ncclRedOp_t op : {ncclProd, ncclMin, ncclMax}) {
          SCOPED_TRACE("op=" + std::to_string((int)op));
          ncclComm* comm = MakeSelectComm();
          comm->nRanks = kCeRsRegisteredArmRanks;
          ArmSpanningLsaTeam(comm);
          comm->symmetricSupport = 1;
          comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
          // staging null -> enqueue-init CE arm (same op/datatype gates as the late arm).
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                         op, /*query=*/false, &decision));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
          DeleteCommWithArch(comm);
        }
      });
}

// The second copy of that chain, rcclUseCeReduceScatter's rejecting `op != ...` gate, which the
// test above cannot reach past its size guard. Staging ready, so eager CE returns first.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeChosenWithNonSumOps) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeChosenWithNonSumOps",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook localBlocks(g_ceLocalReduceBlocks, [](ncclDataType_t, size_t) { return 19; });
        for (ncclRedOp_t op : {ncclProd, ncclMin, ncclMax}) {
          SCOPED_TRACE("op=" + std::to_string((int)op));
          ncclComm* comm = MakeSelectComm();
          comm->symmetricSupport = 1;
          comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
          uint8_t stagingBuf[16];
          comm->ceColl.ceARTmpBuf = stagingBuf;
          rcclCollDecision decision{};
          EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                         op, /*query=*/false, &decision));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
          EXPECT_EQ(19, decision.nMaxChannels);
          DeleteCommWithArch(comm);
        }
      });
}

// The chain's "none match" case: ncclAvg is rejected by every CE disjunct.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeNotChosenWithUnsupportedOp) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeNotChosenWithUnsupportedOp",
      []() {
        EnableCeReduceScatterForSelectTest();
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclAvg, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late arm must also reject ncclAvg. symEligible skips early CE; Avg fails the late op gate.
TEST(WrapMicrotestIsolated, SelectReduceScatter_LateCeRegisteredRejectsAvg) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_LateCeRegisteredRejectsAvg",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclAvg, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late arm's `!hasSysmemSegment`, send-window side. symEligible skips early CE so the late
// arm is the CE candidate; sysmem on the send window must keep it from selecting CE.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SysmemSegmentBlocksCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SysmemSegmentBlocksCeRegistered",
      []() {
        int sendSentinel = 0, recvSentinel = 0;
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        TestDevrWindows registered(comm, &sendSentinel, true, &recvSentinel, false);
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, &sendSentinel, &recvSentinel, /*recvcount=*/8,
                                                       ncclFloat32, ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// The recv-window side of that `||`.
TEST(WrapMicrotestIsolated, SelectReduceScatter_RecvWinSysmemSegmentBlocksCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_RecvWinSysmemSegmentBlocksCeRegistered",
      []() {
        int sendSentinel = 0, recvSentinel = 0;
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        TestDevrWindows registered(comm, &sendSentinel, false, &recvSentinel, true);
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, &sendSentinel, &recvSentinel, /*recvcount=*/8,
                                                       ncclFloat32, ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Early eager-CE arm's `!symEligible`. Symmetric seam says requested, so early CE is
// skipped; the late arm (no symEligible gate) still selects CE over symk.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SymmetricEligibleExcludesEagerCe) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymmetricEligibleExcludesEagerCe",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Staging-null sibling: early enqueue-init CE arm is also behind `!symEligible`;
// the late arm still selects CE_REGISTERED over symk.
TEST(WrapMicrotestIsolated, SelectReduceScatter_SymmetricEligibleDefersToLateCe) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymmetricEligibleDefersToLateCe",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        // comm->ceColl.ceARTmpBuf left null, so the staging-allocation arm is skipped by symEligible.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late arm takes priority over symk when CE is enabled.
TEST(WrapMicrotestIsolated, SelectReduceScatter_LateCeRegisteredPreemptsSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_LateCeRegisteredPreemptsSymmetric",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late arm must reuse ceReduceScatterEligible (incl. nNodes==1). On a multi-node
// CTA-ZERO comm where DDA/hier/Direct decline, CE must not be selected.
TEST(WrapMicrotestIsolated, SelectReduceScatter_LateCeRegisteredDeclinedOnMultiNode) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_LateCeRegisteredDeclinedOnMultiNode",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return false; });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 2;
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Late arm shares rcclUseCeReduceScatter, which rejects Float8 (no CE reduce kernel).
TEST(WrapMicrotestIsolated, SelectReduceScatter_LateCeRegisteredRejectsFloat8) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_LateCeRegisteredRejectsFloat8",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                 size_t, const void*, void*, bool) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = kCeRsRegisteredArmRanks;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/16,
                                                       ncclFloat8e4m3, ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        // Float8 is not a symk Sum/Avg path either when the seam forces requested;
        // still must not select CE.
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// RCCL_CE_COLL_MIN_BYTES floors CE ReduceScatter the same way as other non-AR CE paths.
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeDeclinedBelowCollMinBytes) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeDeclinedBelowCollMinBytes",
      []() {
        g_loadParam = [](const char* env, int64_t deft) {
          if (std::strcmp(env, "RCCL_CE_COLL_MIN_BYTES") == 0) return int64_t(1024);
          return EnabledCeReduceScatterParams(env, deft);
        };
        g_ceImplemented = true;
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = 4;
        ArmSpanningLsaTeam(comm);
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        // totalBytes = 4 * 8 * 4 = 128 < 1024.
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Eager CE_2SHOT requires ncclGroupDepth == 0; inside a group only BF16 Avg is
// CE-eligible and must stay queued as CE_REGISTERED rather than falling through
// to the ring.
TEST(WrapMicrotestIsolated, SelectReduceScatter_InsideGroupSelectsRegisteredNotEager) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_InsideGroupSelectsRegisteredNotEager",
      []() {
        EnableCeReduceScatterForSelectTest();
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        ncclGroupDepth = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclBfloat16,
                                                       ncclAvg, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        // Grouped Sum is intentionally not CE-eligible.
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        ncclGroupDepth = 0;
        DeleteCommWithArch(comm);
      });
}


// Primus coalesces the GPT-OSS gradient bucket into 139,370,448 BF16 values
// per rank. CE ReduceScatter has no message-size cap and pipelines through
// staging. With CTA_POLICY_ZERO the late CE arm still preempts an otherwise-
// eligible symk path and accepts BF16 Avg. Inside ncclGroupStart/End the call
// stays queued as CE_REGISTERED rather than eager CE_2SHOT or symk.
TEST(WrapMicrotestIsolated, SelectReduceScatter_PipelinesPrimusBfloat16AvgAboveCap) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_PipelinesPrimusBfloat16AvgAboveCap",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        alignas(16) static uint8_t staging;
        ncclComm* comm = MakeSelectComm();
        ArmSpanningLsaTeam(comm);
        comm->nRanks = 8;
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 1;
        comm->symmetricSupport = true;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        comm->ceColl.graphModeSeen = false;
        comm->ceColl.ceARTmpBuf = nullptr;
        rcclCollDecision decision{};
        constexpr size_t kPrimusRecvCount = 139370448;
        EXPECT_EQ(ncclSuccess,
                  rcclSelectReduceScatter(comm, nullptr, nullptr, kPrimusRecvCount, ncclBfloat16, ncclAvg,
                                          /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);

        comm->ceColl.ceARTmpBuf = &staging;
        EXPECT_EQ(ncclSuccess,
                  rcclSelectReduceScatter(comm, nullptr, nullptr, kPrimusRecvCount, ncclBfloat16, ncclAvg,
                                          /*query=*/false, &decision));
        // Early arms defer to symk; the late CE arm still wins with staging ready.
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);

        // Primus issues the same collective between ncclGroupStart/End. Eager
        // 2-shot is closed; queued CE_REGISTERED must win over symk.
        ncclGroupDepth = 1;
        EXPECT_EQ(ncclSuccess,
                  rcclSelectReduceScatter(comm, nullptr, nullptr, kPrimusRecvCount, ncclBfloat16, ncclAvg,
                                          /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        ncclGroupDepth = 0;
        DeleteCommWithArch(comm);
      });
}

// The graph latch feeds ceArGraphAllowed, which gates every CE arm, so one latched comm shuts out
// all of them. The latch is ticked by ncclReduceScatter_impl, so the EXPECT_TRUE pins that the
// selector leaves it alone.
TEST(WrapMicrotestIsolated, SelectReduceScatter_LatchedGraphModeExcludesBothCeArms) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_LatchedGraphModeExcludesBothCeArms",
      []() {
        EnableCeReduceScatterForSelectTest();
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;
        comm->ceColl.graphModeSeen = true;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/false, &decision));
        EXPECT_TRUE(comm->ceColl.graphModeSeen); // the selector must not tick the latch
        EXPECT_FALSE(decision.ceArGraphAllowed);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// The other way into ceArGraphAllowed=false, `if (query && graphCapturingHint)`, which the test
// above reaches through graphModeSeen instead. Run twice with the hint as the only difference, so
// the second half cannot pass for a reason the first rules out. The selector never probes the
// stream in either mode, so the probe counter must stay at 0.
TEST(WrapMicrotestIsolated, SelectReduceScatter_QueryModeCapturingHintExcludesBothCeArms) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_QueryModeCapturingHintExcludesBothCeArms",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook graphProbe(g_cudaGetCapturingGraph,
                              [](struct ncclCudaGraph*, hipStream_t, int) { return ncclSuccess; });
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        uint8_t stagingBuf[16];
        comm->ceColl.ceARTmpBuf = stagingBuf;

        rcclCollDecision allowed{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/true, &allowed,
                                                       /*graphCapturingHint=*/false));
        EXPECT_TRUE(allowed.ceArGraphAllowed);
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, allowed.algo);

        rcclCollDecision capturing{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                       ncclSum, /*query=*/true, &capturing,
                                                       /*graphCapturingHint=*/true));
        EXPECT_FALSE(capturing.ceArGraphAllowed);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, capturing.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, capturing.algo);

        EXPECT_EQ(0, graphProbe.calls);            // the selector never probes the stream
        EXPECT_FALSE(comm->ceColl.graphModeSeen);  // and never ticks the latch
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclHierarchicalAlgoInfo -- rccl_wrap.cc:394-445. Unconditionally
// dereferences comm->hierarchicalInterComm/IntraComm (no query gate, unlike
// the rcclSelectXxx callers' own inner Hierarchical branches) -- every test
// here builds real sub-comms via MakeCommWithArch. Isolated throughout:
// rcclUseAllGatherDirect/rcclUseReduceScatterDirect (called on the
// sub-comms) cache disable-flag/threshold inputs in function-local statics.
// ===========================================================================

namespace {
void DeleteHierarchicalSubComms(ncclComm* inter, ncclComm* intra) {
  DeleteCommWithArch(inter);
  DeleteCommWithArch(intra);
}
}  // namespace

// Both sub-comms are configured Direct-eligible, and the reported channel
// count is inter's p2pnChannels rather than a getAlgoInfo-derived value.
// Only inter's is observable through the return values -- intra's Direct
// eligibility affects a log line, which the sibling test below asserts.
TEST(WrapMicrotestIsolated, HierarchicalAlgoInfo_AllGatherBothPhasesDirectEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_HierarchicalAlgoInfo_AllGatherBothPhasesDirectEligible",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* interComm = MakeCommWithArch("gfx950");
        interComm->nRanks = 8; // this IS the function's local `nNodes` (interComm->nRanks)
        interComm->nNodes = 1; // auto threshold -> 8MiB
        interComm->p2pnChannels = 11;
        ncclComm* intraComm = MakeCommWithArch("gfx950");
        intraComm->nRanks = 8;
        intraComm->nNodes = 1;
        intraComm->p2pnChannels = 22;
        ncclComm* comm = MakeZeroedComm();
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclHierarchicalAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32, &algo, &protocol,
                                           &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(11, maxChannels); // inter's p2pnChannels, not intra's 22 nor a getAlgoInfo value
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// AllGather's inter-phase Direct check has a hardcoded nNodes<=16 cap (per
// the production comment: "Direct AllGather is only tuned up to 16 nodes").
// With interComm->nRanks=17, Direct is skipped regardless of whether it
// would otherwise qualify, falling to getAlgoInfo instead.
TEST(WrapMicrotestIsolated, HierarchicalAlgoInfo_AllGatherInterAboveNodeCapFallsToGetAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_HierarchicalAlgoInfo_AllGatherInterAboveNodeCapFallsToGetAlgoInfo",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 42;
          return ncclSuccess;
        });
        ncclComm* interComm = MakeCommWithArch("gfx950");
        interComm->nRanks = 17; // > 16: caps out Direct regardless of otherwise-qualifying setup
        interComm->nNodes = 1;
        interComm->p2pnChannels = 11; // would be wrongly reported if the cap were broken
        ncclComm* intraComm = MakeCommWithArch("gfx90a"); // not Direct-eligible; falls to getAlgoInfo too
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeZeroedComm();
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclHierarchicalAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32, &algo, &protocol,
                                           &maxChannels));
        EXPECT_EQ(NCCL_PROTO_LL128, protocol);
        EXPECT_EQ(42, maxChannels);
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// ReduceScatter's inter-phase Direct check has NO node cap (unlike
// AllGather's) -- rcclUseReduceScatterDirect gets called regardless of how
// large interComm->nRanks is. Also proves interDirect's own arch/PXN/size
// gates work through this call path, not just AllGather's.
TEST(WrapMicrotestIsolated, HierarchicalAlgoInfo_ReduceScatterInterDirectHasNoNodeCap) {
  RUN_ISOLATED_TEST(
      "Wrap_HierarchicalAlgoInfo_ReduceScatterInterDirectHasNoNodeCap",
      []() {
        ncclComm* interComm = MakeCommWithArch("gfx950"); // rcclUseReduceScatterDirect is gfx950-only
        interComm->nRanks = 17; // > 16 -- would fail AllGather's cap, but RS has none
        interComm->nNodes = 2;  // rcclUseReduceScatterDirect's 2-node tier: [128KiB, 2MiB]
        interComm->p2pnChannels = 33;
        ncclComm* intraComm = MakeCommWithArch("gfx90a"); // never reached for Direct (RS has no intra-Direct)
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeZeroedComm();
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        // count*typeSize(4)*nNodes(17) must land in [131072, 2097152].
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclHierarchicalAlgoInfo(comm, ncclFuncReduceScatter, /*count=*/8192, ncclFloat32, &algo,
                                           &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(33, maxChannels); // inter's p2pnChannels -- Direct fired despite nNodes=17
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// The production comment states ReduceScatter never runs Direct intra-node
// ("only AllGather gets the fast path here"). The intra values are not output
// parameters, so prove the branch structurally: both inter and intra phases
// must call getAlgoInfo even though intraComm otherwise qualifies for Direct.
TEST(WrapMicrotestIsolated, HierarchicalAlgoInfo_ReduceScatterIntraNeverUsesDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_HierarchicalAlgoInfo_ReduceScatterIntraNeverUsesDirect",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->protocol = NCCL_PROTO_LL128; // LL128 == 1, distinct from Direct's SIMPLE (2)
          task->nMaxChannels = 99;           // distinct from intraComm->p2pnChannels below
          return ncclSuccess;
        });
        ncclComm* interComm = MakeCommWithArch("gfx90a"); // not Direct-eligible for RS; simple getAlgoInfo path
        interComm->nRanks = 2;
        interComm->nNodes = 1;
        ncclComm* intraComm = MakeCommWithArch("gfx950"); // otherwise Direct-eligible IF this were AllGather
        intraComm->nRanks = 8;
        intraComm->nNodes = 1;
        intraComm->p2pnChannels = 55; // would wrongly appear in the log if isAllGather's gate were broken
        ncclComm* comm = MakeZeroedComm();
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclHierarchicalAlgoInfo(comm, ncclFuncReduceScatter, /*count=*/8, ncclFloat32,
                                                        &algo, &protocol, &maxChannels));
        EXPECT_EQ(2, getAlgo.calls) << "both inter and intra phases must use getAlgoInfo";
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// ===========================================================================
// Back to rcclSelectReduceScatter for three cases that need the sub-comm
// helpers defined in the section above, which is why they sit here rather
// than with the rest of that function's tests.
// ===========================================================================

// RCCL_CE_REDUCESCATTER at 0 keeps every CE arm out even with every CE seam forced true, the exact
// combination that WOULD give CE_REGISTERED in rcclSelectAllReduce/AllGather. The param does it,
// not an absent call: rcclUseCeReduceScatter returns on its first guard, so
// ceReduceScatterEligible is false for both the early and late CE arms.
TEST(WrapMicrotestIsolated, SelectReduceScatter_DoesNotChooseCeWhenParamsDefaultOff) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_DoesNotChooseCeWhenParamsDefaultOff",
      []() {
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook ceScratch(g_ceScratchAvailable, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                       ncclSymRegType_t) { return true; });
        ncclComm* comm = MakeSelectComm(); // not DDA/Direct/Hierarchical eligible
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        EXPECT_NE((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        EXPECT_EQ(NCCL_ALGO_RING, decision.algo); // fell all the way to the plain-kernel placeholder
        DeleteCommWithArch(comm);
      });
}

// Opt-in path. Staging is allocated by the CE launch, so the first selection
// (buffer still null) is RCCL_CE_REGISTERED, which enqueue can initialize.
// Once ceARTmpBuf exists, the same call selects eager CE (RCCL_CE_2SHOT algo id).
TEST(WrapMicrotestIsolated, SelectReduceScatter_CeOptInSelectsRegisteredThenEager) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_CeOptInSelectsRegisteredThenEager",
      []() {
        g_loadParam = [](const char* env, int64_t defaultValue) {
          if (std::strcmp(env, "RCCL_CE_REDUCESCATTER") == 0) return (int64_t)1;
          if (std::strcmp(env, "RCCL_CE_AR_2SHOT_MAX_BYTES") == 0) return (int64_t)268435456;
          return defaultValue;
        };
        g_ceImplemented = true;
        alignas(16) static uint8_t staging;
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = 4;
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 1;
        comm->symmetricSupport = true;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        comm->ceColl.graphModeSeen = false;
        comm->ceColl.ceARTmpBuf = nullptr;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);

        comm->ceColl.ceARTmpBuf = &staging;
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_2SHOT, decision.algo);
        DeleteCommWithArch(comm);
      });
}

// Primus' default gradient collective is BF16 Avg. CE implements that by
// accumulating the BF16 sum and applying the reciprocal rank count once.
TEST(WrapMicrotestIsolated, SelectReduceScatter_Bfloat16AvgSelectsCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_Bfloat16AvgSelectsCeRegistered",
      []() {
        EnableCeReduceScatterForSelectTest();
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ncclComm* comm = MakeSelectComm();
        comm->nRanks = 8;
        ArmSpanningLsaTeam(comm);
        comm->nNodes = 1;
        comm->symmetricSupport = true;
        comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclBfloat16,
                                                        ncclAvg, /*query=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, decision.algo);
        DeleteCommWithArch(comm);
      });
}
// symEligible's own query-mode reporting block (`if (query) { ... }` inside
// `if (symEligible)`) had never been entered for ReduceScatter -- only
// AllReduce/AllGather had a symmetric-reported query test. rcclSymkQuery
// is scripted to return LL with a sentinel channel count so all three fields
// written by the reporting block are pinned.

// Host decisions that pick the finite per-chunk reducer and its staging-slot
// pool. Without these, GroupedPipelinedBfloat16Average passes identically if
// RCCL_CE_REDUCE_PER_CHUNK is ignored.
TEST(WrapMicrotest, CeReduceScatterPerChunkHostDecisions) {
  EXPECT_FALSE(ncclCeReduceScatterPerChunkReduce(/*totalSteps=*/1, /*perChunkParam=*/1));
  EXPECT_FALSE(ncclCeReduceScatterPerChunkReduce(/*totalSteps=*/4, /*perChunkParam=*/0));
  EXPECT_TRUE(ncclCeReduceScatterPerChunkReduce(/*totalSteps=*/4, /*perChunkParam=*/1));

  EXPECT_EQ((size_t)NCCL_CE_NUM_SLOTS,
            ncclCeReduceScatterNumStagingSlots(/*ceReduceScatterEnabled=*/false, /*perChunkParam=*/1,
                                              /*perChunkSlotsParam=*/NCCL_CE_REDUCE_PER_CHUNK_SLOTS));
  EXPECT_EQ((size_t)NCCL_CE_NUM_SLOTS,
            ncclCeReduceScatterNumStagingSlots(/*ceReduceScatterEnabled=*/true, /*perChunkParam=*/0,
                                              /*perChunkSlotsParam=*/NCCL_CE_REDUCE_PER_CHUNK_SLOTS));
  EXPECT_EQ((size_t)NCCL_CE_REDUCE_PER_CHUNK_SLOTS,
            ncclCeReduceScatterNumStagingSlots(/*ceReduceScatterEnabled=*/true, /*perChunkParam=*/1,
                                              /*perChunkSlotsParam=*/NCCL_CE_REDUCE_PER_CHUNK_SLOTS));
  EXPECT_EQ((size_t)8,
            ncclCeReduceScatterNumStagingSlots(/*ceReduceScatterEnabled=*/true, /*perChunkParam=*/1,
                                              /*perChunkSlotsParam=*/8));
  EXPECT_EQ((size_t)NCCL_CE_NUM_SLOTS, ncclCeResolvePerChunkSlots(/*requested=*/1));
  EXPECT_EQ((size_t)NCCL_CE_REDUCE_PER_CHUNK_SLOTS, ncclCeResolvePerChunkSlots(/*requested=*/0));
  EXPECT_EQ((size_t)NCCL_CE_REDUCE_PER_CHUNK_SLOTS, ncclCeResolvePerChunkSlots(/*requested=*/-1));
  EXPECT_EQ((size_t)NCCL_CE_REDUCE_PER_CHUNK_MAX_SLOTS,
            ncclCeResolvePerChunkSlots(/*requested=*/NCCL_CE_REDUCE_PER_CHUNK_MAX_SLOTS));
  EXPECT_EQ((size_t)NCCL_CE_REDUCE_PER_CHUNK_MAX_SLOTS,
            ncclCeResolvePerChunkSlots(/*requested=*/NCCL_CE_REDUCE_PER_CHUNK_MAX_SLOTS + 1));
  EXPECT_EQ((size_t)NCCL_CE_REDUCE_PER_CHUNK_MAX_SLOTS, ncclCeResolvePerChunkSlots(/*requested=*/INT64_MAX));

  // Multi-node comms and CE ReduceScatter off keep the default layout, so the
  // per-chunk knobs cannot make ranks size their windows differently there.
  EXPECT_TRUE(ncclCeReduceScatterStagingEnabled(/*ceReduceScatterParam=*/1, /*nNodes=*/1));
  EXPECT_TRUE(ncclCeReduceScatterStagingEnabled(/*ceReduceScatterParam=*/-1, /*nNodes=*/1));
  EXPECT_FALSE(ncclCeReduceScatterStagingEnabled(/*ceReduceScatterParam=*/0, /*nNodes=*/1));
  EXPECT_FALSE(ncclCeReduceScatterStagingEnabled(/*ceReduceScatterParam=*/1, /*nNodes=*/2));
  EXPECT_FALSE(ncclCeReduceScatterPerChunkEnabled(/*ceReduceScatterEnabled=*/false, /*perChunkParam=*/1));
  EXPECT_FALSE(ncclCeReduceScatterPerChunkEnabled(/*ceReduceScatterEnabled=*/true, /*perChunkParam=*/-1));
  EXPECT_TRUE(ncclCeReduceScatterPerChunkEnabled(/*ceReduceScatterEnabled=*/true, /*perChunkParam=*/1));
}

// Pins the runtime block-cap clamp at both ends. CI uses 64 (strictly inside
// [1, NCCL_CE_REDUCE_MAX_BLOCKS]) so a body that ignored the param and returned
// the ceiling would still fail that config plus this test.
TEST(WrapMicrotest, CeClampReduceMaxBlocks) {
  EXPECT_EQ(1, ncclCeClampReduceMaxBlocks(0));
  EXPECT_EQ(1, ncclCeClampReduceMaxBlocks(-1));
  EXPECT_EQ(64, ncclCeClampReduceMaxBlocks(64));
  EXPECT_EQ(NCCL_CE_REDUCE_MAX_BLOCKS, ncclCeClampReduceMaxBlocks(NCCL_CE_REDUCE_MAX_BLOCKS));
  EXPECT_EQ(NCCL_CE_REDUCE_MAX_BLOCKS, ncclCeClampReduceMaxBlocks(NCCL_CE_REDUCE_MAX_BLOCKS + 1));
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_SymmetricReportedWhenQueryAndEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_SymmetricReportedWhenQueryAndEligible",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LL,
                                                  /*maxChannels=*/7));
        ScopedHook kernelIsLL(g_symkKernelIdIsLL, [](int) { return true; });
        ncclComm* comm = MakeSelectComm(); // not DDA/Direct/Hierarchical eligible
        comm->symmetricSupport = 1;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/true, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, decision.algo);
        EXPECT_EQ(NCCL_PROTO_LL, decision.protocol);
        EXPECT_EQ(7, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_PlainKernelFallbackReportsGetAlgoInfoResultInQueryMode) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_PlainKernelFallbackReportsGetAlgoInfoResultInQueryMode",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_TREE;
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 3;
          return ncclSuccess;
        });
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t func, size_t count, ncclDataType_t type, int protocol,
                             int nMaxChannels) {
          EXPECT_EQ(ncclFuncReduceScatter, func);
          EXPECT_EQ(8u, count);
          EXPECT_EQ(ncclFloat32, type);
          EXPECT_EQ(NCCL_PROTO_LL128, protocol);
          EXPECT_EQ(3, nMaxChannels);
          return 39;
        });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                        ncclSum, /*query=*/true, &decision));
        EXPECT_EQ(NCCL_ALGO_TREE, decision.algo);
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(39, decision.nMaxChannels);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclGetAlgoInfo -- rccl_wrap.cc:447-478. Previously had ZERO tests
// (confirmed via grep before this work). Older, simpler size-based
// dispatcher: Hierarchical (AllGather/ReduceScatter) -> Direct
// (AllGather only) -> plain getAlgoInfo fallback. Isolated throughout for
// the same reasons as its callees.
// ===========================================================================

TEST(WrapMicrotestIsolated, GetAlgoInfo_AllGatherHierarchicalDispatchesToHierarchicalAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_AllGatherHierarchicalDispatchesToHierarchicalAlgoInfo",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* interComm = MakeCommWithArch("gfx950");
        interComm->nRanks = 8;
        interComm->nNodes = 1;
        interComm->p2pnChannels = 66;
        ncclComm* intraComm = MakeCommWithArch("gfx90a");
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 8; // rcclUseHierarchicalAllGather needs 8+ nodes
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32,
                                               /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo,
                                               &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, algo);
        EXPECT_EQ(66, maxChannels); // came from rcclHierarchicalAlgoInfo's inter-comm Direct path
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// Complementary proof to the AllGather-hierarchical dispatch test above:
// rcclParamHierarchicalReduceScatter's real default is 0, so this arm
// (rccl_wrap.cc:456) had never been reached via rcclGetAlgoInfo at all --
// only rcclSelectReduceScatter's own separate Hierarchical gate had a seam.
TEST(WrapMicrotestIsolated, GetAlgoInfo_ReduceScatterHierarchicalDispatchesToHierarchicalAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_ReduceScatterHierarchicalDispatchesToHierarchicalAlgoInfo",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ncclComm* interComm = MakeCommWithArch("gfx90a"); // not gfx950 -> not Direct-eligible, falls to getAlgoInfo
        interComm->nRanks = 8;
        interComm->nNodes = 1;
        ncclComm* intraComm = MakeCommWithArch("gfx90a");
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 8; // rcclUseHierarchicalReduceScatter needs 8+ nodes
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetAlgoInfo(comm, ncclFuncReduceScatter, /*count=*/8, ncclFloat32,
                                               /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo,
                                               &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_REDUCESCATTER, algo);
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

TEST(WrapMicrotestIsolated, GetAlgoInfo_AllGatherDirectChosenWhenEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_AllGatherDirectChosenWhenEligible",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1; // auto threshold -> 8MiB; also < 8, so Hierarchical never qualifies first
        comm->nRanks = 8; // rankMultiple == 0
        comm->p2pnChannels = 17;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32,
                                               /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo,
                                               &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(17, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// The compound dispatch condition's second conjunct -- coll==ReduceScatter &&
// rcclUseHierarchicalReduceScatter(...) -- had only ever seen its own FALSE
// side via coll!=ReduceScatter (short-circuiting before the call). This
// proves the *other* way to reach false: coll==ReduceScatter but the
// eligibility check itself says no (nNodes < 8), falling through to Direct
// (which ReduceScatter doesn't have) and then the plain fallback.
TEST(WrapMicrotestIsolated, GetAlgoInfo_ReduceScatterFallsBackToPlainGetAlgoInfoWhenNotHierarchical) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_ReduceScatterFallsBackToPlainGetAlgoInfoWhenNotHierarchical",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_RING;
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 5;
          return ncclSuccess;
        });
        ncclComm* comm = MakeZeroedComm();
        comm->nNodes = 1; // < 8: rcclUseHierarchicalReduceScatter's own node-count gate says no
        comm->nRanks = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetAlgoInfo(comm, ncclFuncReduceScatter, /*count=*/8, ncclFloat32,
                                               /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo,
                                               &protocol, &maxChannels));
        EXPECT_EQ(NCCL_PROTO_LL128, protocol);
        EXPECT_EQ(5, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// Same idea for AllGather's Direct dispatch (line 459): the only prior
// AllGather test either took Hierarchical or Direct; this proves the
// eligibility-says-no path to Direct's own false arm, falling through to the
// plain fallback instead.
TEST(WrapMicrotestIsolated, GetAlgoInfo_AllGatherFallsBackToPlainGetAlgoInfoWhenNotDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_AllGatherFallsBackToPlainGetAlgoInfoWhenNotDirect",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_RING;
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 6;
          return ncclSuccess;
        });
        ncclComm* comm = MakeSelectComm(); // not gfx950/gfx942 -> rcclUseAllGatherDirect's own arch
                                                      // auto-selection never applies; nNodes=1 also < 8 keeps
                                                      // Hierarchical out of the way
        comm->nNodes = 1;
        comm->nRanks = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32,
                                               /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo,
                                               &protocol, &maxChannels));
        EXPECT_EQ(NCCL_PROTO_LL128, protocol);
        EXPECT_EQ(6, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// ncclCommCount is unconditional (NCCLCHECK(ncclCommCount(comm, &nRanks)))
// right at the top of the function -- never made to fail before.
TEST(WrapMicrotestIsolated, GetAlgoInfo_CommCountFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_CommCountFailurePropagates",
      []() {
        ScopedHook commCount(g_commCount, [](const ncclComm_t, int*) { return ncclInternalError; });
        ncclComm* comm = MakeZeroedComm();
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclGetAlgoInfo(comm, ncclFuncAllReduce, /*count=*/8, ncclFloat32, /*collNetSupport=*/0,
                                  /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// NCCLCHECK's compound guard is `RES != ncclSuccess && RES != ncclInProgress`
// -- ncclInProgress is deliberately NOT treated as a hard failure, so it
// must NOT short-circuit the early return the way a real error does. Every
// prior NCCLCHECK failure-injection test in this file used ncclInternalError,
// never ncclInProgress, so this specific arm of the compound condition (RES
// != ncclInProgress evaluating false) had never been proven.
TEST(WrapMicrotestIsolated, GetAlgoInfo_PlainFallbackGetAlgoInfoInProgressDoesNotShortCircuit) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_PlainFallbackGetAlgoInfoInProgressDoesNotShortCircuit",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_TREE;
          task->protocol = NCCL_PROTO_LL;
          task->nMaxChannels = 9;
          return ncclInProgress;
        });
        ncclComm* comm = MakeZeroedComm();
        comm->nRanks = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclGetAlgoInfo(comm, ncclFuncAllReduce, /*count=*/8, ncclFloat32, /*collNetSupport=*/0,
                                  /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(9, maxChannels);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetAlgoInfo_FallsBackToPlainGetAlgoInfoForAllReduce) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_FallsBackToPlainGetAlgoInfoForAllReduce",
      []() {
        // Neither the Hierarchical nor the Direct branch even checks ncclFuncAllReduce
        // (both are gated on AllGather/ReduceScatter specifically), so this reaches the
        // plain fallback regardless of comm setup.
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_PAT;
          task->protocol = NCCL_PROTO_LL;
          task->nMaxChannels = 24;
          return ncclSuccess;
        });
        ncclComm* comm = MakeZeroedComm();
        comm->nRanks = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetAlgoInfo(comm, ncclFuncAllReduce, /*count=*/8, ncclFloat32,
                                               /*collNetSupport=*/0, /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo,
                                               &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_PAT, algo);
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(24, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclSelectBroadcast: DDA LL -> LL128 on gfx1250, else the ring placeholder.
// ===========================================================================

namespace {
// Broadcast's gfx1250 table caps are 0, so the tests opt in and set the tier caps by env.
// ddaBc < 0 leaves RCCL_DDA_BC unset; vmmMax < 0 leaves RCCL_DDA_THRESHOLD unset.
auto BroadcastDdaParams(int64_t llMax, int64_t ll128Max, int64_t ddaEnable = 1, int64_t ddaBc = 1,
                        int64_t vmmMax = -1) {
  return [=](const char* env, int64_t def) -> int64_t {
    if (std::strcmp(env, "RCCL_DDA_THRESHOLD") == 0) return vmmMax < 0 ? def : vmmMax;
    if (std::strcmp(env, "RCCL_DDA_LL_THRESHOLD") == 0) return llMax;
    if (std::strcmp(env, "RCCL_DDA_LL128_THRESHOLD") == 0) return ll128Max;
    if (std::strcmp(env, "RCCL_DDA_ENABLE") == 0) return ddaEnable;
    if (std::strcmp(env, "RCCL_DDA_BC") == 0) return ddaBc < 0 ? def : ddaBc;
    return def;
  };
}

// gfx1250 comms get the fabric DDA handler, as after ncclDdaFabricCommInit.
// ipc: the IPC handler and the real SPX table instead (gfx950, gfx942).
ncclComm* MakeBroadcastComm(const char* arch = "gfx1250", bool ipc = false) {
  ncclComm* comm = MakeCommWithArch(arch);
  comm->nRanks = 8;
  if (ipc) {
    comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
    comm->ddaIpcMemHandler = reinterpret_cast<ncclIpcMemHandler*>(0x1);
  } else if (std::strcmp(arch, "gfx1250") == 0) {
    comm->ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);
  }
  return comm;
}

rcclCollDecision PoisonedDecision() {
  rcclCollDecision d{};
  d.algo = -7;
  d.protocol = -7;
  d.nMaxChannels = 999;
  return d;
}
}  // namespace

TEST(WrapMicrotestIsolated, SelectBroadcast_LLEligible_PicksDdaLL) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_LLEligible_PicksDdaLL", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, /*root=*/0, /*query=*/false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, d.algo);
    EXPECT_EQ(NCCL_PROTO_LL, d.protocol);
    EXPECT_EQ(151u, d.nMaxChannels);  // ncclBroadcastDdaFabricLLBlocks
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_LLIneligible_PicksDdaLL128) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_LLIneligible_PicksDdaLL128", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, d.algo);
    EXPECT_EQ(NCCL_PROTO_LL128, d.protocol);
    EXPECT_EQ(152u, d.nMaxChannels);  // ncclBroadcastDdaFabricLL128Blocks
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_NoTierEligible_ReturnsRingPlaceholder) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_NoTierEligible_ReturnsRingPlaceholder", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    EXPECT_EQ(NCCL_PROTO_SIMPLE, d.protocol);
    EXPECT_EQ(0u, d.nMaxChannels);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_LiveOutOfRangeRoot_SkipsDdaWithoutCheckingTiers) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_LiveOutOfRangeRoot_SkipsDdaWithoutCheckingTiers", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    int calls = 0;
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ncclComm* comm = MakeBroadcastComm();
    for (int root : {-1, 8}) {
      SCOPED_TRACE(root);
      rcclCollDecision d = PoisonedDecision();
      EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, root, /*query=*/false, &d));
      EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    }
    EXPECT_EQ(0, calls);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_QueryIgnoresRoot) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_QueryIgnoresRoot", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, /*root=*/-1, /*query=*/true, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, d.algo);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_NoDdaHandler_NeverChecksTiers) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_NoDdaHandler_NeverChecksTiers", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    int calls = 0;
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ipc(g_broadcastDdaIpcEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ncclComm* comm = MakeBroadcastComm("gfx950");
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    EXPECT_EQ(0, calls);
    DeleteCommWithArch(comm);
  });
}

// Single-node IPC runs Broadcast on the DDA Simple one-shot up to the table's 256 KiB IPC cap, and never on the LL or
// LL128 tiers, even when RCCL_DDA_LL_THRESHOLD and RCCL_DDA_LL128_THRESHOLD open them.
TEST(WrapMicrotestIsolated, SelectBroadcast_IpcHandler_PicksIpcSimpleTo256KiB) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_IpcHandler_PicksIpcSimpleTo256KiB", []() {
    int llCalls = 0;
    int ll128Calls = 0;
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++llCalls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++ll128Calls > 0; });
    bool ipcOk = true;
    size_t ipcCount = 0;
    ncclDataType_t ipcType = ncclFloat64;
    ScopedHook ipc(g_broadcastDdaIpcEligible, [&](ncclComm*, size_t count, ncclDataType_t type) {
      ipcCount = count;
      ipcType = type;
      return ipcOk;
    });
    ScopedHook blocks(g_broadcastDdaIpcBlocks, [](ncclComm*, size_t, ncclDataType_t) { return 7u; });
    const size_t kCap = 256 * kKiB;
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      ncclComm* comm = MakeBroadcastComm(arch, /*ipc=*/true);
      const auto select = [comm](size_t count) {
        rcclCollDecision d = PoisonedDecision();
        EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, count, ncclInt8, /*root=*/0, /*query=*/false, &d));
        return d;
      };
      // -1 leaves RCCL_DDA_LL_THRESHOLD, RCCL_DDA_LL128_THRESHOLD and RCCL_DDA_BC unset: the table turns it on.
      g_loadParam = BroadcastDdaParams(-1, -1, /*ddaEnable=*/1, /*ddaBc=*/-1);
      ipcOk = true;
      rcclCollDecision d = select(kCap);
      EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, d.algo);
      EXPECT_EQ(NCCL_PROTO_SIMPLE, d.protocol);
      EXPECT_EQ(7u, d.nMaxChannels);  // ncclBroadcastDdaIpcBlocks
      EXPECT_EQ(kCap, ipcCount);
      EXPECT_EQ(ncclInt8, ipcType);
      d = select(kCap + 16);
      EXPECT_EQ(NCCL_ALGO_RING, d.algo);
      EXPECT_EQ(0u, d.nMaxChannels);
      ipcOk = false;
      EXPECT_EQ(NCCL_ALGO_RING, select(2048).algo) << "ncclBroadcastDdaIpcEligible false";

      ipcOk = true;
      g_loadParam = BroadcastDdaParams(-1, -1, /*ddaEnable=*/1, /*ddaBc=*/0);
      EXPECT_EQ(NCCL_ALGO_RING, select(2048).algo) << "RCCL_DDA_BC=0";
      g_loadParam = BroadcastDdaParams(-1, -1, /*ddaEnable=*/0, /*ddaBc=*/1);
      EXPECT_EQ(NCCL_ALGO_RING, select(2048).algo) << "RCCL_DDA_ENABLE=0";

      // RCCL_DDA_THRESHOLD moves the IPC cap.
      g_loadParam = BroadcastDdaParams(-1, -1, /*ddaEnable=*/1, /*ddaBc=*/-1, /*vmmMax=*/64 * kKiB);
      EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, select(64 * kKiB).algo);
      EXPECT_EQ(NCCL_ALGO_RING, select(64 * kKiB + 16).algo);

      // Open LL and LL128 caps widen the entry gate only; the IPC cap still holds and LL never runs on IPC.
      g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
      EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, select(8).algo);
      EXPECT_EQ(NCCL_ALGO_RING, select(kMiB).algo);
      ipcOk = false;
      EXPECT_EQ(NCCL_ALGO_RING, select(8).algo);
      DeleteCommWithArch(comm);
    }
    EXPECT_EQ(0, llCalls);
    EXPECT_EQ(0, ll128Calls);
  });
}

// The fabric comm keeps LL then LL128 and never asks the IPC Simple one-shot, whatever the IPC cap says.
TEST(WrapMicrotestIsolated, SelectBroadcast_FabricHandler_NeverChecksIpcSimple) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_FabricHandler_NeverChecksIpcSimple", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX, /*ddaEnable=*/1, /*ddaBc=*/1, /*vmmMax=*/kMiB);
    int ipcCalls = 0;
    ScopedHook ipc(g_broadcastDdaIpcEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++ipcCalls > 0; });
    ncclComm* comm = MakeBroadcastComm();
    comm->ddaIpcMemHandler = reinterpret_cast<ncclIpcMemHandler*>(0x1);
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    {
      ScopedHook ll128(g_broadcastDdaFabricLL128Eligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
      d = PoisonedDecision();
      EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
      EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, d.algo);
    }
    EXPECT_EQ(0, ipcCalls);
    comm->ddaIpcMemHandler = nullptr;
    DeleteCommWithArch(comm);
  });
}

// With RCCL_DDA_BC unset, the IPC cap alone (ddaVmmMax[Broadcast]) turns IPC Broadcast on; without it Broadcast keeps
// Ring and the IPC eligibility is never asked.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetIpcCapTurnsIpcBroadcastOn) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetIpcCapTurnsIpcBroadcastOn", []() {
    g_loadParam = BroadcastDdaParams(-1, -1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    int ipcCalls = 0;
    ScopedHook ipc(g_broadcastDdaIpcEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++ipcCalls > 0; });
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      ncclComm* comm = MakeBroadcastComm(arch, /*ipc=*/true);
      rcclArchThresholds table = *comm->archThresholds;
      ASSERT_EQ(0u, table.ddaLLMax[ncclFuncBroadcast]);
      ASSERT_EQ(0u, table.ddaLL128Max[ncclFuncBroadcast]);
      EXPECT_EQ(256 * kKiB, table.ddaVmmMax[ncclFuncBroadcast]);
      comm->archThresholds = &table;
      ipcCalls = 0;
      rcclCollDecision d = PoisonedDecision();
      EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 1024, ncclInt8, 0, false, &d));
      EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, d.algo);
      EXPECT_EQ(1, ipcCalls);

      table.ddaVmmMax[ncclFuncBroadcast] = 0;
      ipcCalls = 0;
      d = PoisonedDecision();
      EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 1024, ncclInt8, 0, false, &d));
      EXPECT_EQ(NCCL_ALGO_RING, d.algo);
      EXPECT_EQ(0, ipcCalls);
      comm->ddaIpcMemHandler = nullptr;
      DeleteCommWithArch(comm);
    }
  });
}

// Two nodes of 8 ranks: DDA IPC is never set up, so Broadcast keeps Ring on the gfx950 and gfx942 tables without asking
// any DDA eligibility, at every size of the IPC window.
TEST(WrapMicrotestIsolated, SelectBroadcast_MultiNodeNoDdaHandler_KeepsRing) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_MultiNodeNoDdaHandler_KeepsRing", []() {
    g_loadParam = BroadcastDdaParams(-1, -1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    int calls = 0;
    ScopedHook ipc(g_broadcastDdaIpcEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      ncclComm* comm = MakeBroadcastComm(arch, /*ipc=*/true);
      comm->ddaIpcMemHandler = nullptr;
      comm->nNodes = 2;
      comm->nRanks = 16;
      for (size_t bytes : {size_t{16}, 4 * kKiB, 64 * kKiB, 256 * kKiB}) {
        rcclCollDecision d = PoisonedDecision();
        EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, bytes, ncclInt8, 0, false, &d));
        EXPECT_EQ(NCCL_ALGO_RING, d.algo) << bytes;
        EXPECT_EQ(NCCL_PROTO_SIMPLE, d.protocol) << bytes;
        EXPECT_EQ(0u, d.nMaxChannels) << bytes;
      }
      DeleteCommWithArch(comm);
    }
    EXPECT_EQ(0, calls);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_DdaDisabled_ReturnsRingPlaceholder) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_DdaDisabled_ReturnsRingPlaceholder", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX, /*ddaEnable=*/0);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    DeleteCommWithArch(comm);
  });
}

// A global DDA threshold alone must not turn Broadcast on when the table has no Broadcast tier.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetAndNoTableTier_ReturnsRingPlaceholder) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetAndNoTableTier_ReturnsRingPlaceholder", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX, /*ddaEnable=*/1, /*ddaBc=*/-1);
    int calls = 0;
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    // Use a local copy with Broadcast caps zeroed to isolate the no-tier case from real table values.
    const rcclArchThresholds* real =
        real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, real);
    rcclArchThresholds table = *real;
    table.ddaLLMax[ncclFuncBroadcast] = 0;
    table.ddaLL128Max[ncclFuncBroadcast] = 0;
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds = &table;
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    EXPECT_EQ(0, calls);
    DeleteCommWithArch(comm);
  });
}

// RCCL_DDA_BC=1 without tier thresholds: the table's Broadcast caps are 0, so the entry gate rejects.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcOnAndNoTableTier_ReturnsRingPlaceholder) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcOnAndNoTableTier_ReturnsRingPlaceholder", []() {
    g_loadParam = BroadcastDdaParams(/*llMax=*/-1, /*ll128Max=*/-1, /*ddaEnable=*/1, /*ddaBc=*/1);
    int calls = 0;
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    // Use a local copy with Broadcast caps zeroed to isolate the no-tier case from real table values.
    const rcclArchThresholds* real =
        real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, real);
    rcclArchThresholds table = *real;
    table.ddaLLMax[ncclFuncBroadcast] = 0;
    table.ddaLL128Max[ncclFuncBroadcast] = 0;
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds = &table;
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    EXPECT_EQ(0, calls);
    DeleteCommWithArch(comm);
  });
}

// With RCCL_DDA_BC unset, a non-zero Broadcast tier in the table turns Broadcast DDA on.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetAndTableTier_PicksDdaLL) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetAndTableTier_PicksDdaLL", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX, /*ddaEnable=*/1, /*ddaBc=*/-1);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    const rcclArchThresholds* real =
      real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, real);
    rcclArchThresholds table = *real;
    table.ddaLLMax[ncclFuncBroadcast] = 64;
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds = &table;
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, d.algo);
    DeleteCommWithArch(comm);
  });
}

// A tier written only as a per-rank share counts on a rank-scaled comm.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetAndPerRankTableTier_PicksDdaLL) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetAndPerRankTableTier_PicksDdaLL", []() {
    g_loadParam = BroadcastDdaParams(/*llMax=*/-1, /*ll128Max=*/-1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    const rcclArchThresholds* real =
      real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, real);
    rcclArchThresholds table = *real;
    table.ddaLLMax[ncclFuncBroadcast] = 0;
    table.ddaLLMaxPerRank[ncclFuncBroadcast] = 4;  // 8 ranks x 4 B = 32 B cap
    table.rankScaledMinRanks = 8;
    table.rankScaledMaxBytes = 256ULL * 1024 * 1024;
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds = &table;
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, d.algo);
    DeleteCommWithArch(comm);
  });
}

// Real SPX table with RCCL_DDA_BC unset: a non-zero ddaLL128Max[Broadcast] enables the two-shot
// tier. 256 KiB (well below the cap) picks LL128; cap + 16 bytes (above the cap) falls back to Ring.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetSpxTable_PicksTwoShotByCap) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetSpxTable_PicksTwoShotByCap", []() {
    // llMax=-1 and ll128Max=-1 leave both RCCL_DDA_LL_THRESHOLD and RCCL_DDA_LL128_THRESHOLD
    // unset so the selector uses the table caps rather than an env override.
    g_loadParam = BroadcastDdaParams(/*llMax=*/-1, /*ll128Max=*/-1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds =
        real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, comm->archThresholds);
    // ddaLLMax[Broadcast] is non-zero (LL tier active); test focuses on the LL128 cap.
    const size_t ll128Cap = comm->archThresholds->ddaLL128Max[ncclFuncBroadcast];
    ASSERT_GT(ll128Cap, 0u);

    rcclCollDecision d = PoisonedDecision();
    // 256 KiB is well below the cap: two-shot LL128 selected.
    EXPECT_EQ(ncclSuccess,
              rcclSelectBroadcast(comm, 256 * 1024 / sizeof(float), ncclFloat32, 0, false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, d.algo);

    d = PoisonedDecision();
    // cap + 16 bytes is above the cap: Ring.
    EXPECT_EQ(ncclSuccess,
              rcclSelectBroadcast(comm, (ll128Cap + 16) / sizeof(float), ncclFloat32,
                                  0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    DeleteCommWithArch(comm);
  });
}

// Out of the box on DPX: the real table's Broadcast caps pick LL to 16 KiB, LL128 to 128 KiB, then Ring.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetDpxTable_PicksTierByCap) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetDpxTable_PicksTierByCap", []() {
    g_loadParam = BroadcastDdaParams(/*llMax=*/-1, /*ll128Max=*/-1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
    ASSERT_NE(nullptr, comm->archThresholds);
    const size_t llCap    = comm->archThresholds->ddaLLMax[ncclFuncBroadcast];
    const size_t ll128Cap = comm->archThresholds->ddaLL128Max[ncclFuncBroadcast];
    ASSERT_GT(llCap, 0u);
    ASSERT_GT(ll128Cap, llCap);
    const struct {
      size_t bytes;
      int algo;
    } cases[] = {
      {llCap,         (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL},
      {llCap + 16,    (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128},
      {ll128Cap,      (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128},
      {ll128Cap + 16, NCCL_ALGO_RING},
    };
    for (const auto& c : cases) {
      rcclCollDecision d = PoisonedDecision();
      EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, c.bytes / 4, ncclFloat32, 0, false, &d)) << c.bytes;
      EXPECT_EQ(c.algo, d.algo) << c.bytes;
    }
    DeleteCommWithArch(comm);
  });
}

// Real DPX table with RCCL_DDA_BC unset: a non-zero ddaLL128Max[Broadcast] enables the two-shot
// tier. 256 KiB (well below the cap) picks LL128; cap + 16 bytes (above the cap) falls back to Ring.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetDpxTable_PicksTwoShotByCap) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetDpxTable_PicksTwoShotByCap", []() {
    // llMax=-1 and ll128Max=-1 leave both RCCL_DDA_LL_THRESHOLD and RCCL_DDA_LL128_THRESHOLD
    // unset so the selector uses the table caps rather than an env override.
    g_loadParam = BroadcastDdaParams(/*llMax=*/-1, /*ll128Max=*/-1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds =
        real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
    ASSERT_NE(nullptr, comm->archThresholds);
    // ddaLLMax[Broadcast] is non-zero (LL tier active); test focuses on the LL128 cap.
    const size_t ll128Cap = comm->archThresholds->ddaLL128Max[ncclFuncBroadcast];
    ASSERT_GT(ll128Cap, 0u);

    rcclCollDecision d = PoisonedDecision();
    // 256 KiB is well below the cap: two-shot LL128 selected.
    EXPECT_EQ(ncclSuccess,
              rcclSelectBroadcast(comm, 256 * 1024 / sizeof(float), ncclFloat32, 0, false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128, d.algo);

    d = PoisonedDecision();
    // cap + 16 bytes is above the cap: Ring.
    EXPECT_EQ(ncclSuccess,
              rcclSelectBroadcast(comm, (ll128Cap + 16) / sizeof(float), ncclFloat32,
                                  0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    DeleteCommWithArch(comm);
  });
}

// Out of the box on SPX: the real table's Broadcast caps pick LL to 16 KiB, LL128 to 128 KiB, then Ring.
TEST(WrapMicrotestIsolated, SelectBroadcast_BcUnsetSpxTable_PicksTierByCap) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcUnsetSpxTable_PicksTierByCap", []() {
    g_loadParam = BroadcastDdaParams(/*llMax=*/-1, /*ll128Max=*/-1, /*ddaEnable=*/1, /*ddaBc=*/-1);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, comm->archThresholds);
    const size_t llCap    = comm->archThresholds->ddaLLMax[ncclFuncBroadcast];
    const size_t ll128Cap = comm->archThresholds->ddaLL128Max[ncclFuncBroadcast];
    ASSERT_GT(llCap, 0u);
    ASSERT_GT(ll128Cap, llCap);
    const struct {
      size_t bytes;
      int algo;
    } cases[] = {
      {llCap,         (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL},
      {llCap + 16,    (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128},
      {ll128Cap,      (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128},
      {ll128Cap + 16, NCCL_ALGO_RING},
    };
    for (const auto& c : cases) {
      rcclCollDecision d = PoisonedDecision();
      EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, c.bytes / 4, ncclFloat32, 0, false, &d)) << c.bytes;
      EXPECT_EQ(c.algo, d.algo) << c.bytes;
    }
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_NullComm_ReturnsInvalidArgument) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_NullComm_ReturnsInvalidArgument", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclInvalidArgument, rcclSelectBroadcast(nullptr, 8, ncclFloat32, 0, /*query=*/true, &d));
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_BcZero_ReturnsRingPlaceholder) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_BcZero_ReturnsRingPlaceholder", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX, /*ddaEnable=*/1, /*ddaBc=*/0);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_NcclAlgoSet_ReturnsRingWithoutCheckingTiers) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_NcclAlgoSet_ReturnsRingWithoutCheckingTiers", []() {
    SetMicroEnv("NCCL_ALGO", "Ring");
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    int calls = 0;
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ScopedHook ll128(g_broadcastDdaFabricLL128Eligible,
                     [&](ncclComm*, size_t, ncclDataType_t) { return ++calls > 0; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
    EXPECT_EQ(NCCL_ALGO_RING, d.algo);
    EXPECT_EQ(0, calls);
    DeleteCommWithArch(comm);
  });
}

// 8 floats = 32 bytes. Each tier is taken only while bytes <= its cap and the cap is non-zero.
// RCCL_PARAM caches per process, so one isolated test per pair of caps.
static void ExpectBroadcastTierForCaps(int64_t llMax, int64_t ll128Max, int algo, int64_t vmmMax = -1) {
  g_loadParam = BroadcastDdaParams(llMax, ll128Max, /*ddaEnable=*/1, /*ddaBc=*/1, vmmMax);
  ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
  ScopedHook ll128(g_broadcastDdaFabricLL128Eligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
  ncclComm* comm = MakeBroadcastComm();
  rcclCollDecision d = PoisonedDecision();
  EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, 0, false, &d));
  EXPECT_EQ(algo, d.algo);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotestIsolated, SelectBroadcast_AtLLCap_PicksDdaLL) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_AtLLCap_PicksDdaLL",
                    []() { ExpectBroadcastTierForCaps(32, 32, (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL); });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_ZeroLLCap_PicksDdaLL128) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_ZeroLLCap_PicksDdaLL128",
                    []() { ExpectBroadcastTierForCaps(0, 32, (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128); });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_AboveLLCap_PicksDdaLL128) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_AboveLLCap_PicksDdaLL128",
                    []() { ExpectBroadcastTierForCaps(31, INT64_MAX, (int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL128); });
}

// The VMM cap keeps the entry gate open, so the LL128 bound is what rejects.
TEST(WrapMicrotestIsolated, SelectBroadcast_AboveLL128Cap_ReturnsRingPlaceholder) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_AboveLL128Cap_ReturnsRingPlaceholder",
                    []() { ExpectBroadcastTierForCaps(31, 31, NCCL_ALGO_RING, /*vmmMax=*/INT64_MAX); });
}

TEST(WrapMicrotestIsolated, SelectBroadcast_LiveLastRoot_PicksDda) {
  RUN_ISOLATED_TEST("Wrap_SelectBroadcast_LiveLastRoot_PicksDda", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    rcclCollDecision d = PoisonedDecision();
    EXPECT_EQ(ncclSuccess, rcclSelectBroadcast(comm, 8, ncclFloat32, /*root=*/7, /*query=*/false, &d));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, d.algo);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_BroadcastReportsDdaWhenSelected) {
  RUN_ISOLATED_TEST("Wrap_GetCollImplInfo_BroadcastReportsDdaWhenSelected", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ncclComm* comm = MakeBroadcastComm();
    int algo = -7, protocol = -7, maxChannels = -7;
    EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncBroadcast, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                                /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
    EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, algo);
    EXPECT_EQ(NCCL_PROTO_LL, protocol);
    EXPECT_EQ(151, maxChannels);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_BroadcastMustEnqueue_FallsBackToGetAlgoInfo) {
  RUN_ISOLATED_TEST("Wrap_GetCollImplInfo_BroadcastMustEnqueue_FallsBackToGetAlgoInfo", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
    ncclComm* comm = MakeBroadcastComm();
    comm->checkMode = ncclCheckModeDebugLocal;
    int algo = -7, protocol = -7, maxChannels = -7;
    EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncBroadcast, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                                /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
    EXPECT_EQ(NCCL_ALGO_TREE, algo);
    EXPECT_EQ(NCCL_PROTO_LL, protocol);
    EXPECT_EQ(6, maxChannels);
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_BroadcastSuspendedOrRevokedKeepsSelection) {
  RUN_ISOLATED_TEST("Wrap_GetCollImplInfo_BroadcastSuspendedOrRevokedKeepsSelection", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook ll(g_broadcastDdaFabricLLEligible, [](ncclComm*, size_t, ncclDataType_t) { return true; });
    ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
    ncclComm* comm = MakeBroadcastComm();
    comm->checkMode = ncclCheckModeDebugLocal;
    int algo = -7, protocol = -7, maxChannels = -7;
    for (bool suspended : {true, false}) {
      ScopedHook suspend(g_commIsSuspended, [suspended](ncclComm*) { return suspended; });
      comm->revokedFlag = suspended ? 0 : 1;
      EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncBroadcast, 8, ncclFloat32, ncclSum, nullptr,
                                                  nullptr, 0, &algo, &protocol, &maxChannels));
      EXPECT_EQ((int)RCCL_DDA_FABRIC_LL, algo);
      EXPECT_EQ(NCCL_PROTO_LL, protocol);
      EXPECT_EQ(151, maxChannels);
    }
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_BroadcastFallsBackWhenSelectorReturnsRing) {
  RUN_ISOLATED_TEST("Wrap_GetCollImplInfo_BroadcastFallsBackWhenSelectorReturnsRing", []() {
    g_loadParam = BroadcastDdaParams(INT64_MAX, INT64_MAX);
    ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
    ncclComm* comm = MakeBroadcastComm();
    int algo = -7, protocol = -7, maxChannels = -7;
    EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncBroadcast, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                                /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
    EXPECT_EQ(NCCL_ALGO_TREE, algo);
    EXPECT_EQ(NCCL_PROTO_LL, protocol);
    EXPECT_EQ(6, maxChannels);
    DeleteCommWithArch(comm);
  });
}

// ===========================================================================
// rcclGetCollImplInfo -- rccl_wrap.cc:480-525. Dispatches AllReduce/
// AllGather/ReduceScatter to their respective rcclSelectXxx(query=true);
// everything else falls back to rcclGetAlgoInfo. This section proves the
// DISPATCH itself, not the full branch trees of the callees (already
// covered above/by rcclSelectXxx's own tests) -- one representative
// outcome per callee is enough to prove the right one is called.
// ===========================================================================

// The null-check is a three-disjunct `||`, and each operand has to be able to
// trip it on its own: passing only algo==nullptr short-circuits before the
// other two are ever evaluated, so it proves nothing about them. One call per
// operand, with the other two valid. SCOPED_TRACE names the failing operand,
// which is why this reads as one test rather than three near-identical ones.
TEST(WrapMicrotest, GetCollImplInfo_AnyNullOutParamReturnsInvalidArgument) {
  ncclComm* comm = MakeZeroedComm();
  int algo, protocol, maxChannels;
  const struct {
    const char* nulled;
    int* algo;
    int* protocol;
    int* maxChannels;
  } kCases[] = {
      {"algo", nullptr, &protocol, &maxChannels},
      {"protocol", &algo, nullptr, &maxChannels},
      {"maxChannels", &algo, &protocol, nullptr},
  };
  for (const auto& c : kCases) {
    SCOPED_TRACE(c.nulled);
    EXPECT_EQ(ncclInvalidArgument,
              rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                  /*graphCapturing=*/0, c.algo, c.protocol, c.maxChannels));
  }
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_AllReduceDelegatesToSelectAllReduce) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllReduceDelegatesToSelectAllReduce",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                                  /*maxChannels=*/6));
        // Must have a real archName, not a zeroed comm: symEligible=true skips
        // rcclSelectAllReduce's CE-2-shot early return, so execution reaches its
        // unconditional IsArchMatch(comm->archName, "gfx1250") a few lines later --
        // confirmed via a real crash (IsArchMatch doesn't null-check) before this fix.
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, algo); // proves rcclSelectAllReduce, not rcclGetAlgoInfo, ran
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherDelegatesToSelectAllGather) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllGatherDelegatesToSelectAllGather",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;
        comm->nRanks = 8;
        comm->p2pnChannels = 17;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        // Direct AllGather is rcclSelectAllGather's own answer here (query mode); a
        // dispatch to rcclGetAlgoInfo instead would give the same algo by coincidence
        // for this setup, so this alone doesn't distinguish them -- the real proof is
        // the next test, which picks a scenario only rcclSelectAllGather can produce.
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(17, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// A scenario only rcclSelectAllGather's own priority chain reaches (CE
// registered has no equivalent in rcclGetAlgoInfo's older dispatcher at
// all) -- unambiguous proof this goes through rcclSelectAllGather, not
// rcclGetAlgoInfo.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherReachesCeRegisteredUnlikeGetAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllGatherReachesCeRegisteredUnlikeGetAlgoInfo",
      []() {
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        // nullptr buffers yield ncclSymSendNonregRecvNonreg; override to
        // ncclSymSendNonregRecvReg so rcclAllGatherCeRegisteredWindowTab
        // reaches the regMax check instead of returning false at the recv-reg gate.
        ScopedHook regType(g_getSymRegType,
            [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
              *out = ncclSymSendNonregRecvReg;
              return ncclSuccess;
            });
        // Use the env seam to set a known 256 MiB upper bound for test determinism;
        // table values may change with tuning.  The loop confirms all three arch
        // families route AllGather to RCCL_CE_REGISTERED when a registered window
        // is open and the message fits.
        g_loadParam = ForceParam("RCCL_CE_COLL_MAX_BYTES", int64_t(268435456));
        for (const char* arch : {"gfx942", "gfx950", "gfx1250"}) {
          ncclComm* comm = MakeCommWithArch(arch);
          comm->nRanks = 1;
          comm->nNodes = 1;
          comm->config.CTAPolicy = 0;  // window decides; CTAPolicy=ZERO would short-circuit it
          int algo, protocol, maxChannels;
          EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                      nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels))
              << "arch=" << arch;
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, algo) << "arch=" << arch;
          DeleteCommWithArch(comm);
        }
      });
}

// Check mode runs the planner's kernel, not DDA, as for Broadcast.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherMustEnqueue_ReportsPlannerKernelNotDda) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllGatherMustEnqueue_ReportsPlannerKernelNotDda",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(1));
        ScopedHook llEligible(g_allGatherDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        int algo = -7, protocol = -7, maxChannels = -7;
        ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        ASSERT_EQ((int)RCCL_DDA_FABRIC_LL, algo) << "setup must pick DDA outside check mode";
        comm->checkMode = ncclCheckModeDebugLocal;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_TREE, algo) << "the hooked planner kernel";
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(6, maxChannels);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_AllReduceMustEnqueue_ReportsPlannerKernelNotDda) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllReduceMustEnqueue_ReportsPlannerKernelNotDda",
      []() {
        ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                                 [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
        ScopedHook llEligible(g_allReduceDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
        ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        int algo = -7, protocol = -7, maxChannels = -7;
        ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        ASSERT_EQ((int)RCCL_DDA_FABRIC_LL, algo) << "setup must pick DDA outside check mode";
        comm->checkMode = ncclCheckModeDebugLocal;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_TREE, algo) << "the hooked planner kernel";
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(6, maxChannels);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_ReduceScatterMustEnqueue_ReportsPlannerKernelNotDda) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_ReduceScatterMustEnqueue_ReportsPlannerKernelNotDda",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(1));
        ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                                return true;
                              });
        ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        int algo = -7, protocol = -7, maxChannels = -7;
        ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        ASSERT_EQ((int)RCCL_DDA_FABRIC_LL, algo) << "setup must pick DDA outside check mode";
        comm->checkMode = ncclCheckModeDebugLocal;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_TREE, algo) << "the hooked planner kernel";
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(6, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// Suspended/revoked comms never plan, so check mode keeps the selector's answer.
TEST(WrapMicrotestIsolated, GetCollImplInfo_SuspendedOrRevokedCheckModeKeepsSelection) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_SuspendedOrRevokedCheckModeKeepsSelection",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(1));
        ScopedHook llEligible(g_allGatherDdaFabricLLEligible,
                              [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx1250");
        comm->nRanks = 1;
        comm->nNodes = 1;
        comm->checkMode = ncclCheckModeDebugLocal;
        int algo = -7, protocol = -7, maxChannels = -7;
        {
          ScopedHook suspended(g_commIsSuspended, [](ncclComm*) { return true; });
          EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                      nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, algo) << "suspended";
        }
        comm->revokedFlag = 1;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_FABRIC_LL, algo) << "revoked";
        comm->revokedFlag = 0;
        DeleteCommWithArch(comm);
      });
}

// The decisions ncclEnqueueCheck still honours (CE registered here) must stay.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherMustEnqueue_KeepsCeRegistered) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllGatherMustEnqueue_KeepsCeRegistered",
      []() {
        ScopedHook ceAvailable(
            g_ceAvailable,
            [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t,
               struct ncclDevrWindow*, struct ncclDevrWindow*) { return true; });
        ScopedHook regType(g_getSymRegType,
            [](struct ncclDevrWindow*, struct ncclDevrWindow*, ncclSymRegType_t* out) {
              *out = ncclSymSendNonregRecvReg;
              return ncclSuccess;
            });
        g_loadParam = ForceParam("RCCL_CE_COLL_MAX_BYTES", int64_t(268435456));
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks = 1;
        comm->nNodes = 1;
        comm->config.CTAPolicy = 0;
        comm->checkMode = ncclCheckModeDebugLocal;
        int algo = -7, protocol = -7, maxChannels = -7;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_CE_REGISTERED, algo);
        DeleteCommWithArch(comm);
      });
}

// taskAppend() extracts the symmetric kernel from a diverted call too, so check mode keeps it.
TEST(WrapMicrotestIsolated, GetCollImplInfo_SymmetricAllReduceCheckModeKeepsSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_SymmetricAllReduceCheckModeKeepsSymmetric",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                                  /*maxChannels=*/6));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->checkMode = ncclCheckModeDebugLocal;
        int algo = -7, protocol = -7, maxChannels = -7;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherCheckModeKeepsCeScratch) {
  RUN_ISOLATED_TEST("Wrap_GetCollImplInfo_AllGatherCheckModeKeepsCeScratch", []() {
    ScopedHook forceCe(g_paramForceCe, []() { return int64_t(1); });
    ScopedHook ceScratch(g_ceScratchAvailable,
                         [](ncclComm*, ncclFunc_t, int, ncclDataType_t, ncclSymRegType_t) { return true; });
    ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
    rcclArchThresholds table = MakeCeScratchTable(true);
    uint8_t scratch[256];
    ncclComm* comm = MakeCeScratchComm("gfx950", &table, scratch, sizeof(scratch));
    comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
    int algo = -7, protocol = -7, maxChannels = -7;
    for (auto mode : {ncclCheckModeDefault, ncclCheckModeDebugLocal}) {
      comm->checkMode = mode;
      ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                  nullptr, 0, &algo, &protocol, &maxChannels));
      EXPECT_EQ((int)RCCL_CE_SCRATCH, algo) << "check mode " << mode;
      EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
    }
    DeleteCommWithArch(comm);
  });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_ReduceScatterCheckModeKeepsSymmetricTdm) {
  RUN_ISOLATED_TEST("Wrap_GetCollImplInfo_ReduceScatterCheckModeKeepsSymmetricTdm", []() {
    ScopedHook symRequested(g_isSymmetricKernelRequested,
                            [](ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*, bool) {
                              return true;
                            });
    ScopedHook symkAvailable(g_symkAvailable,
                             [](ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
    ScopedHook tuningCompute(g_tuningCompute,
                             SelectSymkTuning(ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_TmaLD, 6));
    ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_ReduceScatter_TmaLD));
    ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
    ncclComm* comm = MakeSelectComm();
    comm->symmetricSupport = 1;
    int algo = -7, protocol = -7, maxChannels = -7;
    for (auto mode : {ncclCheckModeDefault, ncclCheckModeDebugLocal}) {
      comm->checkMode = mode;
      ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, 8, ncclFloat32, ncclSum, nullptr,
                                                  nullptr, 0, &algo, &protocol, &maxChannels));
      EXPECT_EQ((int)RCCL_SYMMETRIC_TDM, algo) << "check mode " << mode;
      EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
      EXPECT_EQ(6, maxChannels);
    }
    DeleteCommWithArch(comm);
  });
}

// Direct AllGather sets up before the divert (rcclEnqueueSetupNeedsSwitch), so check mode keeps it.
TEST(WrapMicrotestIsolated, GetCollImplInfo_DirectAllGatherCheckModeKeepsDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_DirectAllGatherCheckModeKeepsDirect",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;  // auto threshold -> 8MiB
        comm->nRanks = 8;
        comm->p2pnChannels = 17;
        comm->checkMode = ncclCheckModeDebugLocal;
        int algo = -7, protocol = -7, maxChannels = -7;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_ALLGATHER, algo);
        EXPECT_EQ(17, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// rcclGetAlgoInfo would re-pick hierarchical; check mode runs the plain kernel, packed channels included.
TEST(WrapMicrotestIsolated, GetCollImplInfo_HierarchicalAllGatherMustEnqueue_ReportsPlannerKernel) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_HierarchicalAllGatherMustEnqueue_ReportsPlannerKernel",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
        ScopedHook packed(g_kernelPackedChannels,
                          [](struct ncclComm*, ncclFunc_t, size_t, ncclDataType_t, int, int) { return 3; });
        ncclComm* interComm = MakeCommWithArch("gfx942");
        interComm->nRanks = 8;
        interComm->nNodes = 8;
        ncclComm* intraComm = MakeCommWithArch("gfx942");
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 8;
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo = -7, protocol = -7, maxChannels = -7;
        ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        ASSERT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, algo) << "setup must pick hierarchical";
        comm->checkMode = ncclCheckModeDebugLocal;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_TREE, algo);
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(3, maxChannels) << "the plain kernel's packed channel count";
        comm->hierarchicalInterComm = nullptr;
        comm->hierarchicalIntraComm = nullptr;
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// A diverted DDA AllGather never sets useDirect, so check mode must not report Direct AllGather.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherMustEnqueue_DdaNotRelabeledDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllGatherMustEnqueue_DdaNotRelabeledDirect",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook ipcEligible(g_allGatherDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 1;  // auto Direct threshold -> 8MiB
        comm->nRanks = 8;
        int algo = -7, protocol = -7, maxChannels = -7;
        ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        ASSERT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, algo) << "setup must pick DDA outside check mode";
        comm->checkMode = ncclCheckModeDebugLocal;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_TREE, algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_ReduceScatterDelegatesToSelectReduceScatter) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_ReduceScatterDelegatesToSelectReduceScatter",
      []() {
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nNodes = 2;
        comm->nRanks = 1;
        comm->p2pnChannels = 23;
        int algo, protocol, maxChannels;
        // recvcount=262144 floats = 1MiB total, within rcclUseReduceScatterDirect's
        // 2-node [128KiB,2MiB] window -- a Direct outcome rcclGetAlgoInfo's older
        // dispatcher (no Direct-ReduceScatter concept at all) could never produce.
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, 1048576 / 4, ncclFloat32, ncclSum,
                                                    nullptr, nullptr, /*graphCapturing=*/0, &algo, &protocol,
                                                    &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DIRECT_REDUCESCATTER, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(23, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// A sysmem segment gates only the CE arms, so a symmetric AllReduce query reports the symk pick with or without one.
TEST(WrapMicrotestIsolated, GetCollImplInfo_SymmetricWindowWithSysmemReportsSymmetric) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_SymmetricWindowWithSysmemReportsSymmetric",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                                  /*maxChannels=*/6));
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->algorithm = NCCL_ALGO_TREE;
          task->protocol = NCCL_PROTO_LL;
          task->nMaxChannels = 7;
          return ncclSuccess;
        });
        const void* send = reinterpret_cast<void*>(0x1000);
        void* recv = reinterpret_cast<void*>(0x2000);
        for (bool sendHasSysmem : {true, false}) {
          ncclComm* comm = MakeSelectComm();
          comm->symmetricSupport = 1;
          TestDevrWindows windows(comm, send, sendHasSysmem, recv, /*recvHasSysmem=*/false);
          int algo = -1, protocol = -1, maxChannels = -1;
          EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, send, recv,
                                                     /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, algo) << "sendHasSysmem=" << sendHasSysmem;
          EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol) << "sendHasSysmem=" << sendHasSysmem;
          EXPECT_EQ(6, maxChannels) << "sendHasSysmem=" << sendHasSysmem;
          DeleteCommWithArch(comm);
        }
        EXPECT_EQ(getAlgo.calls, 0);
      });
}

TEST(WrapMicrotestIsolated, GetCollImplInfo_OtherCollFallsBackToGetAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_OtherCollFallsBackToGetAlgoInfo",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, PlannerPicksTreeLL());
        ncclComm* comm = MakeZeroedComm();
        comm->nRanks = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduce, 8, ncclFloat32, ncclSum, nullptr,
                                                    nullptr, /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_ALGO_TREE, algo);
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(6, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// rcclSymkQuery / rcclSymKGetInfo -- rccl_wrap.cc:547-584. The deep path
// past the four already-tested early guards (null comm, no symmetric
// support, unsupported collective, unmapped red op) -- now reachable with
// the symk seams in fakes/wrap_fakes.cc. Isolated throughout, same reasoning as
// the existing guard tests (one mutation away from the abort-floor-turned-
// seam surface, though now a controlled seam rather than a crash).
// ===========================================================================

TEST(WrapMicrotestIsolated, SymkQuery_InitOnceFailureReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_InitOnceFailureReturnsFalse",
      []() {
        ScopedHook initOnce(g_symkInitOnce, [](struct ncclComm*) { return ncclInternalError; });
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_FALSE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// Explicit, direct proof that reaching ncclSymkAvailable() and having it
// say "no" returns false -- distinct from every earlier guard test, all of
// which fail before ever reaching this call (their default seam value
// happens to also be false, but for a different reason each time).
TEST(WrapMicrotestIsolated, SymkQuery_NotAvailableReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_NotAvailableReturnsFalse",
      []() {
        // g_symkAvailable left at its default (false) -- this test's whole point is
        // that reaching this specific call with the default value returns false.
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_FALSE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SymkQuery_TuningComputeFailureReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_TuningComputeFailureReturnsFalse",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 [](struct ncclTuningInput_t*, struct ncclTuningResult_t*) {
                                   return ncclInternalError;
                                 });
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_FALSE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// TuningCompute itself succeeds (no error), but reports the "nothing matched"
// sentinel -- distinct from the TuningCompute-failure test above, which never
// reaches this specific check at all.
TEST(WrapMicrotestIsolated, SymkQuery_KernelIdCountReturnsFalse) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_KernelIdCountReturnsFalse",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_Count, /*maxChannels=*/0));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_FALSE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SymkQuery_SuccessWithLLKernelReportsLLProtocol) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_SuccessWithLLKernelReportsLLProtocol",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_ReduceScatter_LL,
                                                  /*maxChannels=*/9));
        ScopedHook kernelIsLL(g_symkKernelIdIsLL, [](int kernelId) {
          EXPECT_EQ((int)ncclSymkKernelId_ReduceScatter_LL, kernelId);
          return true;
        });
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_TRUE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, algo);
        EXPECT_EQ(NCCL_PROTO_LL, protocol);
        EXPECT_EQ(9, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// Distinguishes the protocol ternary's other arm: same success path, but
// rcclSymkKernelIdIsLL says no -- SIMPLE, not LL.
TEST(WrapMicrotestIsolated, SymkQuery_SuccessWithNonLLKernelReportsSimpleProtocol) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_SuccessWithNonLLKernelReportsSimpleProtocol",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST,
                                                  /*maxChannels=*/12));
        // g_symkKernelIdIsLL left at its default (false).
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_TRUE(
            rcclSymkQuery(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(12, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// A Tensor Data Mover kernel pick reports RCCL_SYMMETRIC_TDM ("SymTDM") so -A 1
// in rccl-tests can tell it apart from the vector symmetric kernels.
TEST(WrapMicrotestIsolated, SymkQuery_TmaKernelReportsSymmetricTdm) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_TmaKernelReportsSymmetricTdm",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_TmaLD,
                                                  /*maxChannels=*/64));
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_ReduceScatter_TmaLD));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_TRUE(
            rcclSymkQuery(comm, ncclFuncReduceScatter, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(64, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// rcclSymKGetInfo has no operands, so the query defaults symAligned16B to true.
TEST(WrapMicrotestIsolated, SymkQuery_DefaultsToAligned16BWithoutOperands) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_DefaultsToAligned16BWithoutOperands",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        bool aligned = false;
        ScopedHook tuningCompute(g_tuningCompute,
                                 RecordAlignedTuning(ncclSymkKernelId_AllGather_TmaST, /*maxChannels=*/64, &aligned));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_TRUE(
            rcclSymkQuery(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        EXPECT_TRUE(aligned);
        DeleteCommWithArch(comm);
      });
}

// The caller's alignment bit reaches the tuner, or the mask keeps the TDM kernels
// that the live path would drop and the report disagrees with what runs.
TEST(WrapMicrotestIsolated, SymkQuery_PassesCallerAligned16BToTuner) {
  RUN_ISOLATED_TEST(
      "Wrap_SymkQuery_PassesCallerAligned16BToTuner",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        bool aligned = true;
        ScopedHook tuningCompute(g_tuningCompute,
                                 RecordAlignedTuning(ncclSymkKernelId_AllGather_ST, /*maxChannels=*/8, &aligned));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_TRUE(rcclSymkQuery(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels,
                                  /*symAligned16B=*/false));
        EXPECT_FALSE(aligned);
        DeleteCommWithArch(comm);
      });
}

// In-place ReduceScatter whose per-rank slice is 24 B, on rank 2: the input and output
// offsets differ by 48 B, which passes the plain modulo-16 check, but rank 1's differ by
// 24 B, so only the in-place slice rule (which needs the real rank) keeps the ranks in
// agreement. Out-of-place with the same slice stays aligned.
TEST(WrapMicrotestIsolated, SelectReduceScatter_InPlaceUnalignedSliceQueriesUnaligned) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_InPlaceUnalignedSliceQueriesUnaligned",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        int calls = 0;
        bool aligned = false;
        ScopedHook tuningCompute(g_tuningCompute, RecordAlignedTuning(ncclSymkKernelId_ReduceScatter_LD,
                                                                      /*maxChannels=*/8, &aligned, &calls));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->nRanks = 4;
        comm->rank = 2;
        alignas(16) static char sendbuf[256];
        alignas(16) static char otherbuf[256];
        SymmetricTestWindows windows(comm, sendbuf, sizeof(sendbuf), otherbuf, sizeof(otherbuf));
        constexpr size_t kRecvcount = 6;  // 24 B per rank in float32
        rcclCollDecision decision{};

        aligned = true;
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, sendbuf, sendbuf + 2 * 24, kRecvcount, ncclFloat32,
                                                        ncclSum, /*query=*/true, &decision));
        ASSERT_EQ(1, calls);
        EXPECT_FALSE(aligned);

        aligned = false;
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, sendbuf, otherbuf, kRecvcount, ncclFloat32, ncclSum,
                                                        /*query=*/true, &decision));
        ASSERT_EQ(2, calls);
        EXPECT_TRUE(aligned);
        DeleteCommWithArch(comm);
      });
}

// The AllGather counterpart: in place, rank 2's input sits 48 B into the output, so the
// plain modulo-16 check passes and only the in-place slice rule reports it unaligned.
TEST(WrapMicrotestIsolated, SelectAllGather_InPlaceUnalignedSliceQueriesUnaligned) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_InPlaceUnalignedSliceQueriesUnaligned",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        int calls = 0;
        bool aligned = false;
        ScopedHook tuningCompute(g_tuningCompute, RecordAlignedTuning(ncclSymkKernelId_AllGather_ST,
                                                                      /*maxChannels=*/8, &aligned, &calls));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->nRanks = 4;
        comm->rank = 2;
        alignas(16) static char recvbuf[256];
        alignas(16) static char otherbuf[256];
        SymmetricTestWindows windows(comm, recvbuf, sizeof(recvbuf), otherbuf, sizeof(otherbuf));
        constexpr size_t kSendcount = 6;  // 24 B per rank in float32
        rcclCollDecision decision{};

        aligned = true;
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, recvbuf + 2 * 24, recvbuf, kSendcount, ncclFloat32,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        ASSERT_EQ(1, calls);
        EXPECT_FALSE(aligned);

        aligned = false;
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, otherbuf, recvbuf, kSendcount, ncclFloat32,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        ASSERT_EQ(2, calls);
        EXPECT_TRUE(aligned);
        DeleteCommWithArch(comm);
      });
}

// AllGather and ReduceScatter report a TDM pick as SymTDM in query mode, like AllReduce; live stays RCCL_SYMMETRIC.
TEST(WrapMicrotestIsolated, SelectAllGather_TdmKernelReportsSymmetricTdmOnlyInQuery) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_TdmKernelReportsSymmetricTdmOnlyInQuery",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllGather, ncclSymkKernelId_AllGather_TmaST,
                                                  /*maxChannels=*/64));
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->nRanks = 4;
        alignas(16) static char sendbuf[256];
        alignas(16) static char recvbuf[1024];
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, sendbuf, recvbuf, /*sendcount=*/8, ncclFloat32,
                                                    /*stream=*/nullptr, /*query=*/true,
                                                    /*graphCapturingHint=*/false, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(64, decision.nMaxChannels);

        rcclCollDecision live{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, sendbuf, recvbuf, /*sendcount=*/8, ncclFloat32,
                                                    /*stream=*/nullptr, /*query=*/false,
                                                    /*graphCapturingHint=*/false, &live));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, live.algo);
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_TdmKernelReportsSymmetricTdmOnlyInQuery) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_TdmKernelReportsSymmetricTdmOnlyInQuery",
      []() {
        ScopedHook symRequested(g_isSymmetricKernelRequested, [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t,
                                                                  size_t, const void*, void*, bool) { return true; });
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_TmaLD,
                                                  /*maxChannels=*/64));
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_ReduceScatter_TmaLD));
        ncclComm* comm = MakeSelectComm();
        comm->symmetricSupport = 1;
        comm->nRanks = 4;
        alignas(16) static char sendbuf[1024];
        alignas(16) static char recvbuf[256];
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, sendbuf, recvbuf, /*recvcount=*/8, ncclFloat32, ncclSum,
                                                        /*query=*/true, &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(64, decision.nMaxChannels);

        rcclCollDecision live{};
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, sendbuf, recvbuf, /*recvcount=*/8, ncclFloat32, ncclSum,
                                                        /*query=*/false, &live));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, live.algo);
        DeleteCommWithArch(comm);
      });
}

// rcclSymKGetInfo (the -R 2 reporter) surfaces the same TDM tag as rcclGetCollImplInfo.
TEST(WrapMicrotestIsolated, SymKGetInfo_TmaKernelReportsSymmetricTdm) {
  RUN_ISOLATED_TEST(
      "Wrap_SymKGetInfo_TmaKernelReportsSymmetricTdm",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllGather, ncclSymkKernelId_AllGather_TmaST,
                                                  /*maxChannels=*/64));
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclSymKGetInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM, algo);
        EXPECT_EQ(64, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// rcclSymKGetInfo falls through to rcclGetCollImplInfo when symk doesn't
// apply (comm->symmetricSupport left at its zero-init default -- the
// simplest way to make rcclSymkQuery return false), reporting whatever
// backend rcclSelectAllReduce actually picks instead of failing outright.
TEST(WrapMicrotestIsolated, SymKGetInfo_FallsThroughToGetCollImplInfoWhenSymkNotApplicable) {
  RUN_ISOLATED_TEST(
      "Wrap_SymKGetInfo_FallsThroughToGetCollImplInfoWhenSymkNotApplicable",
      []() {
        // Must have a real archName, not a zeroed comm: with symEligible false and
        // ceAllReduceAllowed false (both defaults here), rcclSelectAllReduce's
        // CE-2-shot early return doesn't fire, so execution reaches its
        // unconditional IsArchMatch(comm->archName, "gfx1250") a few lines later --
        // confirmed via a real crash (IsArchMatch doesn't null-check) before this fix.
        ncclComm* comm = MakeSelectComm();
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclSymKGetInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        // Falls all the way to rcclSelectAllReduce's plain-kernel fallback (every
        // seam at its default), reported via getAlgoInfo's own default (RING/SIMPLE).
        EXPECT_EQ(NCCL_ALGO_RING, algo);
        DeleteCommWithArch(comm);
      });
}

// Across trays rcclSymKGetInfo reports AllGather symk only for a TDM pick inside the eager TDM window, and
// otherwise falls back to the selector. Other collectives are unchanged.
TEST(WrapMicrotestIsolated, SymKGetInfo_CrossTrayAllGatherReportsSymkOnlyInTheTdmWindow) {
  RUN_ISOLATED_TEST(
      "Wrap_SymKGetInfo_CrossTrayAllGatherReportsSymkOnlyInTheTdmWindow",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook kernelIsTma(g_symkKernelIdIsTma, OnlyKernelIsTma(ncclSymkKernelId_AllGather_TmaST));
        ncclComm* comm = MakeGfx1250TdmComm(Gfx1250Table(), /*spansTrays=*/true);
        int algo, protocol, maxChannels;
        auto report = [&](ncclFunc_t func, ncclSymkKernelId pick, size_t totalBytes) {
          ScopedHook tuningCompute(g_tuningCompute, SelectSymkTuning(func, pick, /*maxChannels=*/6));
          EXPECT_EQ(ncclSuccess, rcclSymKGetInfo(comm, func, totalBytes / comm->nRanks / sizeof(float), ncclFloat32,
                                                 ncclSum, &algo, &protocol, &maxChannels));
          return algo;
        };
        const int sym = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC, tdm = (int)rcclAddonAlgos_t::RCCL_SYMMETRIC_TDM;
        auto notSymk = [&](int a) { return a != sym && a != tdm; };
        const ncclSymkKernelId tma = ncclSymkKernelId_AllGather_TmaST, st = ncclSymkKernelId_AllGather_ST;
        EXPECT_EQ(tdm, report(ncclFuncAllGather, tma, 64 * kMiB)) << "window floor";
        EXPECT_EQ(tdm, report(ncclFuncAllGather, tma, 128 * kMiB)) << "eager window ceiling";
        EXPECT_TRUE(notSymk(report(ncclFuncAllGather, tma, 64 * kMiB - 64))) << "just below the window";
        EXPECT_TRUE(notSymk(report(ncclFuncAllGather, tma, 128 * kMiB + 64))) << "just past the eager window";
        EXPECT_TRUE(notSymk(report(ncclFuncAllGather, st, 96 * kMiB))) << "a non-TDM pick inside the window";
        EXPECT_TRUE(notSymk(report(ncclFuncAllGather, st, 1 * kMiB))) << "below the window";
        EXPECT_EQ(sym, report(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, 1 * kMiB))
          << "AllReduce unchanged";
        comm->spansTrays = false;
        EXPECT_EQ(sym, report(ncclFuncAllGather, st, 1 * kMiB)) << "one tray reports the pick";
        DeleteCommWithArch(comm);
      });
}

// Complementary proof: when symk DOES apply, rcclSymKGetInfo returns its
// result directly and does NOT fall through to rcclGetCollImplInfo at all
// -- proven by overriding getAlgoInfo (which rcclGetCollImplInfo's fallback
// would eventually reach) to a value that would only appear if the
// fall-through wrongly happened.
TEST(WrapMicrotestIsolated, SymKGetInfo_ReturnsSymkResultWithoutFallingThrough) {
  RUN_ISOLATED_TEST(
      "Wrap_SymKGetInfo_ReturnsSymkResultWithoutFallingThrough",
      []() {
        ScopedHook symkAvailable(g_symkAvailable,
                                 [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t) { return true; });
        ScopedHook tuningCompute(g_tuningCompute,
                                 SelectSymkTuning(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_AGxLL_R,
                                                  /*maxChannels=*/15));
        ScopedHook kernelIsLL(g_symkKernelIdIsLL, [](int) { return true; });
        // If this wrongly gets called (fall-through bug), it would report 999 --
        // a value that never appears if rcclSymKGetInfo correctly short-circuits.
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->nMaxChannels = 999;
          return ncclSuccess;
        });
        ncclComm* comm = MakeZeroedComm();
        comm->symmetricSupport = 1;
        comm->nRanks = 1;
        comm->nNodes = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclSuccess,
                  rcclSymKGetInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, &algo, &protocol, &maxChannels));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_SYMMETRIC, algo);
        EXPECT_EQ(15, maxChannels);
        EXPECT_NE(999, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// ===========================================================================
// NCCLCHECK failure-injection. Every NCCLCHECK(call) site in this file has
// only ever been exercised with `call` returning ncclSuccess -- none of the
// seams it wraps were ever told to fail, so the macro's failure/early-return
// arm (rccl_wrap.cc checks.h:144-152: `if (RES != ncclSuccess && RES !=
// ncclInProgress) { ...; return RES; }`) has zero coverage at each site. The
// underlying seams (g_cudaGetCapturingGraph/g_getSymRegType/g_getAlgoInfo)
// are already controllable, so this is pure failure injection -- no new
// seam upgrades needed. Several of these cascade: a failure inside
// rcclSelectXxx also flips the NCCLCHECK wrapping it in
// rcclGetCollImplInfo, covering both call sites in one test.
// ===========================================================================

TEST(WrapMicrotestIsolated, SelectAllReduce_LiveModeCudaGetCapturingGraphFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_LiveModeCudaGetCapturingGraphFailurePropagates",
      []() {
        ScopedHook graphProbe(g_cudaGetCapturingGraph,
                               [](struct ncclCudaGraph*, hipStream_t, int) { return ncclInternalError; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclInternalError,
                  rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                      /*stream=*/nullptr, /*query=*/false, /*graphCapturingHint=*/false, &decision));
        DeleteCommWithArch(comm);
      });
}

// ncclGetSymRegType is called unconditionally in both query modes, right
// after the symmetric-window lookup -- forcing it to fail propagates through
// rcclSelectAllReduce's own NCCLCHECK *and* rcclGetCollImplInfo's NCCLCHECK
// wrapping the call to rcclSelectAllReduce, covering both in one test.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AllReduceSymRegTypeFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllReduceSymRegTypeFailurePropagates",
      []() {
        ScopedHook getSymRegType(g_getSymRegType, [](struct ncclDevrWindow*, struct ncclDevrWindow*,
                                                       ncclSymRegType_t*) { return ncclInternalError; });
        ncclComm* comm = MakeSelectComm();
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclGetCollImplInfo(comm, ncclFuncAllReduce, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                      /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// Same idea for AllGather: ncclGetSymRegType is called unconditionally inside
// rcclSelectAllGather's CE-check block (reached whenever DDA/Hierarchical
// don't short-circuit first), cascading through to rcclGetCollImplInfo's own
// NCCLCHECK for the same reason as the AllReduce case above.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AllGatherSymRegTypeFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AllGatherSymRegTypeFailurePropagates",
      []() {
        ScopedHook getSymRegType(g_getSymRegType, [](struct ncclDevrWindow*, struct ncclDevrWindow*,
                                                       ncclSymRegType_t*) { return ncclInternalError; });
        ncclComm* comm = MakeSelectComm(); // not DDA/Hierarchical eligible
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclGetCollImplInfo(comm, ncclFuncAllGather, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                      /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllReduce_PlainKernelFallbackGetAlgoInfoFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllReduce_PlainKernelFallbackGetAlgoInfoFailurePropagates",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclInternalError, rcclSelectAllReduce(comm, nullptr, nullptr, /*count=*/8, ncclFloat32, ncclSum,
                                                          /*stream=*/nullptr, /*query=*/true,
                                                          /*graphCapturingHint=*/false, &decision));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_PlainKernelFallbackGetAlgoInfoFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_PlainKernelFallbackGetAlgoInfoFailurePropagates",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* comm = MakeSelectComm(); // not DDA/Hierarchical/CE/symmetric/Direct eligible
        rcclCollDecision decision{};
        EXPECT_EQ(ncclInternalError, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                         /*stream=*/nullptr, /*query=*/true,
                                                         /*graphCapturingHint=*/false, &decision));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, SelectReduceScatter_PlainKernelFallbackGetAlgoInfoFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectReduceScatter_PlainKernelFallbackGetAlgoInfoFailurePropagates",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* comm = MakeSelectComm();
        rcclCollDecision decision{};
        EXPECT_EQ(ncclInternalError, rcclSelectReduceScatter(comm, nullptr, nullptr, /*recvcount=*/8, ncclFloat32,
                                                              ncclSum, /*query=*/true, &decision));
        DeleteCommWithArch(comm);
      });
}

TEST(WrapMicrotestIsolated, GetAlgoInfo_PlainFallbackGetAlgoInfoFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_GetAlgoInfo_PlainFallbackGetAlgoInfoFailurePropagates",
      []() {
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* comm = MakeZeroedComm();
        comm->nRanks = 1;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclGetAlgoInfo(comm, ncclFuncAllReduce, /*count=*/8, ncclFloat32, /*collNetSupport=*/0,
                                  /*nvlsSupport=*/0, /*numPipeOps=*/1, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
      });
}

// Inter-phase getAlgoInfo failure returns early, before intra's own
// NCCLCHECK(getAlgoInfo(...)) call is ever reached -- proven by using the
// exact "both not Direct-eligible" setup that (with getAlgo succeeding)
// exercises *both* calls in HierarchicalAlgoInfo_AllGatherInterAboveNodeCapFallsToGetAlgoInfo
// above; forcing failure here can only prove the first of the two fired.
TEST(WrapMicrotestIsolated, HierarchicalAlgoInfo_InterGetAlgoInfoFailureReturnsEarly) {
  RUN_ISOLATED_TEST(
      "Wrap_HierarchicalAlgoInfo_InterGetAlgoInfoFailureReturnsEarly",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* interComm = MakeCommWithArch("gfx90a"); // not Direct-eligible -> falls to getAlgoInfo
        interComm->nRanks = 17;
        interComm->nNodes = 1;
        ncclComm* intraComm = MakeCommWithArch("gfx90a");
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeZeroedComm();
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclHierarchicalAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32, &algo, &protocol,
                                           &maxChannels));
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// Complementary proof: inter phase is Direct-eligible (skips getAlgoInfo
// entirely), so its own NCCLCHECK never even runs; intra phase falls to
// getAlgoInfo and fails there instead -- the other of the two call sites.
TEST(WrapMicrotestIsolated, HierarchicalAlgoInfo_IntraGetAlgoInfoFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_HierarchicalAlgoInfo_IntraGetAlgoInfoFailurePropagates",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* interComm = MakeCommWithArch("gfx950"); // Direct-eligible -> never calls getAlgoInfo
        interComm->nRanks = 8;
        interComm->nNodes = 1;
        interComm->p2pnChannels = 11;
        ncclComm* intraComm = MakeCommWithArch("gfx90a"); // not Direct-eligible -> falls to getAlgoInfo, fails
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeZeroedComm();
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclHierarchicalAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32, &algo, &protocol,
                                           &maxChannels));
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// Cascades three NCCLCHECK sites in one test: rcclHierarchicalAlgoInfo's own
// inter-phase getAlgoInfo call, rcclSelectReduceScatter's
// NCCLCHECK(rcclHierarchicalAlgoInfo(...)) wrapping it, and
// rcclGetCollImplInfo's NCCLCHECK(rcclSelectReduceScatter(...)) wrapping
// that -- all three fail together from the single root cause.
TEST(WrapMicrotestIsolated, GetCollImplInfo_ReduceScatterHierarchicalGetAlgoInfoFailurePropagates) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_ReduceScatterHierarchicalGetAlgoInfoFailurePropagates",
      []() {
        g_loadParam = ForceParam("RCCL_HIERARCHICAL_REDUCE_SCATTER", int64_t(1));
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl*, int, int, int,
                                              ncclSimInfo_t*) { return ncclInternalError; });
        ncclComm* interComm = MakeCommWithArch("gfx90a"); // not Direct-eligible (RS has no node cap, but gfx90a
                                                           // never qualifies) -> falls to getAlgoInfo, fails
        interComm->nRanks = 16;
        interComm->nNodes = 1;
        ncclComm* intraComm = MakeCommWithArch("gfx90a");
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 16; // rcclUseHierarchicalReduceScatter eligible
        comm->nRanks = 16;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        int algo, protocol, maxChannels;
        EXPECT_EQ(ncclInternalError,
                  rcclGetCollImplInfo(comm, ncclFuncReduceScatter, 8, ncclFloat32, ncclSum, nullptr, nullptr,
                                      /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// ===========================================================================
// rcclOverrideChannels -- two remaining branch gaps not hit by the tests
// above: an unsupported collective (rcclGetTunableIndex's `default`
// arm) and a threshold table left at its zero-init default (which collides
// with CHAN_THRESHOLDS_UNDEFINED, breaking the loop on its first iteration).
// ===========================================================================

TEST(WrapMicrotest, OverrideChannels_UnsupportedCollLeavesNcUntouched) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  int nc = -100;
  // ncclFuncSendRecv isn't one of rcclGetTunableIndex's mapped collectives ->
  // RCCL_UNSUPPORTED_TUNABLE.
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncSendRecv, /*nBytes=*/1024, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

TEST(WrapMicrotest, OverrideChannels_UndefinedThresholdBreaksLoop) {
  ncclComm* comm = MakeCommWithArch("gfx942");
  comm->nNodes = 4;
  comm->nRanks = 8;
  // minMaxChannelThresholds left at its zero-init default: 0 ==
  // CHAN_THRESHOLDS_UNDEFINED, so the very first loop iteration breaks.
  int nc = -100;
  EXPECT_EQ(ncclSuccess, rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc));
  EXPECT_EQ(-100, nc);
  DeleteCommWithArch(comm);
}

// ===========================================================================
// INFO-macro branch sweep. INFO(FLAGS, ...) (debug.h:50-55) expands to a
// 3-term compound condition -- (level >= NCCL_LOG_INFO && (FLAGS &
// ncclDebugMask)) || (level < 0) -- so full branch coverage per call site
// needs: the default-suppressed state (already exercised by every existing
// test), a mask that does NOT match FLAGS at the default level (the "B"
// operand false), and a negative debug level (the "C" operand true,
// short-circuiting the whole condition regardless of A/B). A mask of 0
// guarantees B is false for every FLAGS value in one shot; a level of -1
// guarantees C is true for every call site in one shot -- so two broad
// sweep pairs (zero-mask and negative-level), replaying already-proven call
// configurations under different ScopedDebugLogging contexts, close every
// in-scope INFO call site's remaining arms. Direct-disabled and CTA-policy
// configurations use separate isolated children because the disable parameter
// is cached on first use. (ENABLE_WARP_SPEED's own INFO call sites are out of scope,
// same as the rest of that cluster; rcclUseAllGatherDirect's AINIC INFO call
// site at rccl_wrap.cc:724 is reachable -- g_useAinic is a seam, driven by
// UseAllGatherDirect_AinicDisablesDirect -- but is not replayed by this
// sweep, so its remaining logging arms stay a documented residual.)
// ===========================================================================

namespace {
// Replays a broad, already-proven cross-section of INFO(...) call sites
// under whatever ScopedDebugLogging context the caller has set up. Shared by
// the sweep tests below so the call configurations stay in one place.
void ExerciseInfoCallSites(bool seedDirectDisabled) {
  // rcclOverrideChannels: nNodes<2 (216), single-GPU-per-node (221),
  // matched-threshold-in-bounds (246+262), matched-threshold-out-of-bounds
  // (246+267).
  {
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->nNodes = 1;
    int nc = -100;
    rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc);
    DeleteCommWithArch(comm);
  }
  {
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->nNodes = 4;
    comm->nRanks = 4;
    int nc = -100;
    rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/1024, nc);
    DeleteCommWithArch(comm);
  }
  {
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->nNodes = 4;
    comm->nRanks = 8;
    comm->nChannels = 32;
    comm->config.minCTAs = 1;
    comm->config.maxCTAs = 64;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
    int nc = -100;
    rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/16384, nc);
    DeleteCommWithArch(comm);
  }
  {
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->nNodes = 4;
    comm->nRanks = 8;
    comm->nChannels = 32;
    comm->config.minCTAs = 1;
    comm->config.maxCTAs = 4;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][0] = 1;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][1] = 2048;
    comm->minMaxChannelThresholds[RCCL_AR_TUNABLE][0][2] = 8;
    int nc = -100;
    rcclOverrideChannels(comm, ncclFuncAllReduce, /*nBytes=*/8192, nc);
    DeleteCommWithArch(comm);
  }
  // rcclUseAllGatherDirect: seed its function-local static with the disabled
  // value before rcclHierarchicalAlgoInfo below reaches the same helper.
  if (seedDirectDisabled) {
    g_loadParam = ForceParam("RCCL_DIRECT_ALLGATHER_DISABLE", int64_t(1));
    SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
    ncclComm* comm = MakeCommWithArch("gfx950");
    comm->nRanks = 8;
    size_t msgSize = 1024;
    rcclUseAllGatherDirect(comm, msgSize);
    DeleteCommWithArch(comm);
    ClearMicroEnv();
  }
  // rcclHierarchicalAlgoInfo's summary line (442).
  {
    SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
    ncclComm* interComm = MakeCommWithArch("gfx950");
    interComm->nRanks = 8;
    interComm->nNodes = 1;
    interComm->p2pnChannels = 11;
    ncclComm* intraComm = MakeCommWithArch("gfx950");
    intraComm->nRanks = 8;
    intraComm->nNodes = 1;
    intraComm->p2pnChannels = 22;
    ncclComm* comm = MakeZeroedComm();
    comm->hierarchicalInterComm = interComm;
    comm->hierarchicalIntraComm = intraComm;
    int algo, protocol, maxChannels;
    rcclHierarchicalAlgoInfo(comm, ncclFuncAllGather, /*count=*/8, ncclFloat32, &algo, &protocol, &maxChannels);
    DeleteCommWithArch(comm);
    DeleteHierarchicalSubComms(interComm, intraComm);
    ClearMicroEnv();
  }
  // rcclUseAllGatherDirect: CTA-policy-ZERO (742). The param-disabled (719)
  // configuration is deliberately first above because the parameter caches.
  if (!seedDirectDisabled) {
    g_loadParam = [](const char*, int64_t deft) { return deft; };
    SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
    ncclComm* comm = MakeCommWithArch("gfx950");
    comm->nNodes = 1;
    comm->nRanks = 8;
    comm->symmetricSupport = 1;
    comm->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
    size_t msgSize = 1024;
    rcclUseAllGatherDirect(comm, msgSize);
    DeleteCommWithArch(comm);
    ClearMicroEnv();
  }
  // rcclUseCeAr2Shot: disabled-by-default (774).
  {
    g_loadParam = ForceParam("RCCL_CE_ALLREDUCE", int64_t(0));
    ncclComm* comm = MakeCommWithArch("gfx942");
    rcclUseCeAr2Shot(comm, /*count=*/8, ncclFloat32, ncclSum, /*acc=*/nullptr);
    DeleteCommWithArch(comm);
  }
  // rcclCeAllReduceGraphLatchTick: latch-set (837), latch-cleared (850).
  {
    ncclComm* comm = MakeZeroedComm();
    rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/true);
    DeleteCommWithArch(comm);
  }
  {
    ncclComm* comm = MakeZeroedComm();
    comm->ceColl.graphModeSeen = true;
    comm->localPersistentRefs = 0;
    rcclCeAllReduceGraphLatchTick(comm, /*ceCapturing=*/false);
    DeleteCommWithArch(comm);
  }
  // rcclSetPxn (1386) / rcclSetP2pNetChunkSize (1412): gfx942 above threshold.
  {
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->nRanks = 64;
    SetMicroEnvAbsent("NCCL_PXN_DISABLE");
    int rcclPxnDisable = -100;
    rcclSetPxn(comm, rcclPxnDisable);
    ClearMicroEnv();
    SetMicroEnvAbsent("NCCL_P2P_NET_CHUNKSIZE");
    int rcclP2pNetChunkSize = -100;
    rcclSetP2pNetChunkSize(comm, rcclP2pNetChunkSize);
    ClearMicroEnv();
    DeleteCommWithArch(comm);
  }
  // rcclOptThreadBlockSize: rounded-up-to-warp-multiple (1623), clamped-to-
  // max (1627), bumped-up-to-minimum (1630).
  {
    g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(200));
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->WarpSize = 64;
    ncclTaskColl info{};
    int nThreads = -1;
    rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
    DeleteCommWithArch(comm);
  }
  {
    g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(1024));
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->WarpSize = 64;
    ncclTaskColl info{};
    int nThreads = -1;
    rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
    DeleteCommWithArch(comm);
  }
  {
    g_loadParam = ForceParam("RCCL_THREADS_PER_BLOCK", int64_t(64));
    ncclComm* comm = MakeCommWithArch("gfx942");
    comm->WarpSize = 64;
    ncclTaskColl info{};
    int nThreads = -1;
    rcclOptThreadBlockSize(comm, &info, /*nBytes=*/1024, nThreads);
    DeleteCommWithArch(comm);
  }
  // commSetUnrollFactor: user-set (1678), gfx950-single-node pre-set default
  // (1709).
  {
    g_loadParam = ForceParam("RCCL_UNROLL_FACTOR", int64_t(NCCL_UNROLL_2));
    ncclComm* comm = MakeCommWithArch("gfx942");
    commSetUnrollFactor(comm);
    DeleteCommWithArch(comm);
  }
  {
    g_loadParam = [](const char*, int64_t deft) { return deft; };
    ncclComm* comm = MakeCommWithArch("gfx950");
    comm->nNodes = 1;
    commSetUnrollFactor(comm);
    DeleteCommWithArch(comm);
  }
}

void ExpectInfoCallSiteLogs(const std::string& log, bool seedDirectDisabled) {
  EXPECT_NE(std::string::npos, log.find("RCCL Channel Tuning not applied"));
  EXPECT_NE(std::string::npos, log.find("single GPU per node case"));
  EXPECT_NE(std::string::npos, log.find("RCCL tuning model overrides nchannels"));
  EXPECT_NE(std::string::npos, log.find("RCCL tuning model cannot override nchannels"));
  if (seedDirectDisabled) {
    EXPECT_NE(std::string::npos, log.find("DIRECT ALLGATHER has been disabled"));
  } else {
    EXPECT_NE(std::string::npos, log.find("CTA policy ZERO"));
  }
}
}  // namespace

TEST(WrapMicrotestIsolated, InfoMacroSweep_AllCallSitesSuppressedByZeroMask) {
  RUN_ISOLATED_TEST(
      "Wrap_InfoMacroSweep_AllCallSitesSuppressedByZeroMask",
      []() {
        // mask=0: (FLAGS & 0) is always 0, so the macro's "B" operand is
        // false at every call site regardless of FLAGS category, and level
        // is non-negative so "C" is false too -- the whole condition is
        // false and ncclDebugLog is never invoked.
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_INFO, /*mask=*/0);
        std::string log = RcclUnitTesting::CaptureLog([]() { ExerciseInfoCallSites(/*seedDirectDisabled=*/true); });
        EXPECT_TRUE(log.empty()) << "INFO must be suppressed when the debug mask is zero";
      });
}

TEST(WrapMicrotestIsolated, InfoMacroSweep_CtaDirectCallSiteSuppressedByZeroMask) {
  RUN_ISOLATED_TEST(
      "Wrap_InfoMacroSweep_CtaDirectCallSiteSuppressedByZeroMask",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_INFO, /*mask=*/0);
        std::string log = RcclUnitTesting::CaptureLog([]() { ExerciseInfoCallSites(/*seedDirectDisabled=*/false); });
        EXPECT_TRUE(log.empty()) << "INFO must be suppressed when the debug mask is zero";
      });
}

// ===========================================================================
// rcclSelectAllGather's OWN inline Hierarchical block (rccl_wrap.cc:1082-
// 1121) is distinct from rcclHierarchicalAlgoInfo (a separate, similarly-
// shaped implementation, reached from rcclGetAlgoInfo and from
// rcclSelectReduceScatter's query-mode hierarchical branch) -- confirmed
// entirely unexercised (llvm-cov show: every line in the `if (query)` body
// reports 0 hits) because the only existing Hierarchical test for this
// function uses query=false (live mode), which skips the block outright.
// ===========================================================================

TEST(WrapMicrotestIsolated, SelectAllGather_HierarchicalQueryModeInterAndIntraDirectEligible) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierarchicalQueryModeInterAndIntraDirectEligible",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ncclComm* interComm = MakeCommWithArch("gfx950");
        interComm->nRanks = 8; // <=16 node cap, Direct-eligible
        interComm->nNodes = 1;
        interComm->p2pnChannels = 11;
        ncclComm* intraComm = MakeCommWithArch("gfx950");
        intraComm->nRanks = 8;
        intraComm->nNodes = 1;
        intraComm->p2pnChannels = 22;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 8; // rcclUseHierarchicalAllGather eligible
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_HIERARCHICAL_ALLGATHER, decision.algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, decision.protocol);
        EXPECT_EQ(11, decision.nMaxChannels); // inter's p2pnChannels, not intra's 22 nor a getAlgoInfo value
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

// rcclSelectAllGather's own inline Hierarchical block has its own `nNodes <=
// 16` node cap (a separate copy of the same rule rcclHierarchicalAlgoInfo
// enforces) -- its false side had never fired here: interComm stays
// otherwise Direct-eligible (gfx950, small message), but nRanks=17 trips
// the cap specifically, distinct from Direct-ineligibility.
TEST(WrapMicrotestIsolated, SelectAllGather_HierarchicalQueryModeInterAboveNodeCapFallsToGetAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierarchicalQueryModeInterAboveNodeCapFallsToGetAlgoInfo",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 42;
          return ncclSuccess;
        });
        ncclComm* interComm = MakeCommWithArch("gfx950");
        interComm->nRanks = 17; // > 16: caps out Direct regardless of otherwise-qualifying setup
        interComm->nNodes = 1;
        interComm->p2pnChannels = 11; // would be wrongly reported if the cap were broken
        ncclComm* intraComm = MakeCommWithArch("gfx90a"); // not Direct-eligible; falls to getAlgoInfo too
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 8;
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(42, decision.nMaxChannels);
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

TEST(WrapMicrotestIsolated, SelectAllGather_HierarchicalQueryModeFallsToGetAlgoInfo) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAllGather_HierarchicalQueryModeFallsToGetAlgoInfo",
      []() {
        SetMicroEnvAbsent("RCCL_DIRECT_ALLGATHER_THRESHOLD");
        ScopedHook getAlgo(g_getAlgoInfo, [](struct ncclComm*, struct ncclTaskColl* task, int, int, int,
                                              ncclSimInfo_t*) {
          task->protocol = NCCL_PROTO_LL128;
          task->nMaxChannels = 42;
          return ncclSuccess;
        });
        ncclComm* interComm = MakeCommWithArch("gfx90a"); // not Direct-eligible -> falls to getAlgoInfo
        interComm->nRanks = 8;
        interComm->nNodes = 1;
        ncclComm* intraComm = MakeCommWithArch("gfx90a"); // not Direct-eligible -> falls to getAlgoInfo
        intraComm->nRanks = 1;
        intraComm->nNodes = 1;
        ncclComm* comm = MakeCommWithArch("gfx942");
        comm->nNodes = 8;
        comm->nRanks = 8;
        comm->hierarchicalCommsInitialized = true;
        comm->hierarchicalInterComm = interComm;
        comm->hierarchicalIntraComm = intraComm;
        RcclUnitTesting::ScopedDebugLogging debugLogging(NCCL_LOG_INFO, NCCL_ALL); // exercises the summary INFO too
        rcclCollDecision decision{};
        EXPECT_EQ(ncclSuccess, rcclSelectAllGather(comm, nullptr, nullptr, /*sendcount=*/8, ncclFloat32,
                                                   /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                   &decision));
        EXPECT_EQ(NCCL_PROTO_LL128, decision.protocol);
        EXPECT_EQ(42, decision.nMaxChannels);
        DeleteCommWithArch(comm);
        DeleteHierarchicalSubComms(interComm, intraComm);
      });
}

TEST(WrapMicrotestIsolated, InfoMacroSweep_AllCallSitesForcedOpenByNegativeDebugLevel) {
  RUN_ISOLATED_TEST(
      "Wrap_InfoMacroSweep_AllCallSitesForcedOpenByNegativeDebugLevel",
      []() {
        // level=-1: "C" (level < 0) is unconditionally true, short-circuiting
        // the whole condition to true regardless of A/B -- ncclDebugLog
        // fires at every call site reached below.
        RcclUnitTesting::ScopedDebugLogging debugLogging(/*level=*/-1, /*mask=*/0);
        std::string log = RcclUnitTesting::CaptureLog([]() { ExerciseInfoCallSites(/*seedDirectDisabled=*/true); });
        ExpectInfoCallSiteLogs(log, /*seedDirectDisabled=*/true);
      });
}

TEST(WrapMicrotestIsolated, InfoMacroSweep_CtaDirectCallSiteForcedOpenByNegativeDebugLevel) {
  RUN_ISOLATED_TEST(
      "Wrap_InfoMacroSweep_CtaDirectCallSiteForcedOpenByNegativeDebugLevel",
      []() {
        RcclUnitTesting::ScopedDebugLogging debugLogging(/*level=*/-1, /*mask=*/0);
        std::string log = RcclUnitTesting::CaptureLog([]() { ExerciseInfoCallSites(/*seedDirectDisabled=*/false); });
        ExpectInfoCallSiteLogs(log, /*seedDirectDisabled=*/false);
      });
}

// ===========================================================================
// rcclSelectAlltoAll on gfx1250: the fabric LL / LL128 choice and its check-mode skip, against a
// synthetic table with both LL rules (64 KiB total, or 8 KiB per peer from 8 ranks) and LL128 to
// 16 MiB, so the selector logic is pinned independently of the shipped tables.
// ===========================================================================
namespace {

rcclArchThresholds Gfx1250A2aTable() {
  rcclArchThresholds t;
  std::memset(&t, 0, sizeof(t));
  t.ddaLLMax[ncclFuncAlltoAll] = 64u << 10;
  t.ddaLL128Max[ncclFuncAlltoAll] = 16u << 20;
  t.ddaLLMaxPerRank[ncclFuncAlltoAll] = 8u << 10;
  t.rankScaledMinRanks = 8;
  t.rankScaledMaxBytes = 256u << 20;
  return t;
}

bool A2aPerPeer16(size_t count, ncclDataType_t t) { return (count * ncclTypeSize(t)) % 16 == 0; }

void InstallA2aFabricFakes() {
  g_allToAllDdaFabricLLEligible = [](ncclComm*, const void*, void*, size_t c, ncclDataType_t t) {
    return A2aPerPeer16(c, t);
  };
  g_allToAllDdaFabricLL128Eligible = [](ncclComm*, const void*, void*, size_t c, ncclDataType_t t) {
    return A2aPerPeer16(c, t);
  };
}

const void* const kA2aSend = reinterpret_cast<const void*>(0x10000000);
void* const kA2aRecv = reinterpret_cast<void*>(0x20000000);

// An 8-rank gfx1250 comm on Gfx1250A2aTable with the A2A fabric fakes installed; tests override hooks after
// constructing it. The comm is deleted on every exit, ASSERT returns included.
struct A2aGfx1250Comm {
  rcclArchThresholds tbl = Gfx1250A2aTable();
  ncclComm* comm = MakeCommWithArch("gfx1250");

  A2aGfx1250Comm() {
    InstallA2aFabricFakes();
    comm->archThresholds = &tbl;
    comm->nRanks = 8;
  }
  ~A2aGfx1250Comm() { DeleteCommWithArch(comm); }
  A2aGfx1250Comm(const A2aGfx1250Comm&) = delete;
  A2aGfx1250Comm& operator=(const A2aGfx1250Comm&) = delete;
};

// Decision for nRanks ranks, totalBytes = nRanks * perPeer (int8 count == per-peer bytes).
ncclResult_t SelectA2aGfx1250(ncclComm* comm, size_t perPeer, const void* send, void* recv, bool query,
                              rcclCollDecision* out) {
  *out = rcclCollDecision{};
  return rcclSelectAlltoAll(comm, send, recv, perPeer, ncclInt8, /*stream=*/nullptr, query,
                            /*graphCapturingHint=*/false, out);
}

}  // namespace

TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250FabricTableOutOfPlace) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250FabricTableOutOfPlace",
      []() {
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        struct Case {
          int n;
          size_t perPeer;
          int algo;
        } cases[] = {
            {8, 512, RCCL_DDA_FABRIC_LL},                  // T = 4 KiB
            {8, 8u << 10, RCCL_DDA_FABRIC_LL},             // T = 64 KiB (total rule)
            {16, 8u << 10, RCCL_DDA_FABRIC_LL},            // T = 128 KiB, P = 8 KiB (per-peer rule)
            {8, 16u << 10, RCCL_DDA_FABRIC_LL128},         // T = 128 KiB, P = 16 KiB
            {8, 1u << 20, RCCL_DDA_FABRIC_LL128},          // T = 8 MiB
            {8, 2u << 20, RCCL_DDA_FABRIC_LL128},          // T = 16 MiB == ddaLL128Max
            {16, 1u << 20, RCCL_DDA_FABRIC_LL128},         // T = 16 MiB
            {16, 3u << 19, RCCL_DIRECT_ALLTOALL},          // T = 24 MiB > ddaLL128Max: p2p
            {4, 2u << 20, RCCL_DDA_FABRIC_LL128},          // T = 8 MiB
            {8, 256u << 20, RCCL_DIRECT_ALLTOALL},         // T = 2 GiB: p2p
            {32, 1u << 20, RCCL_DIRECT_ALLTOALL},          // T = 32 MiB: p2p
        };
        for (const Case& c : cases) {
          comm->nRanks = c.n;
          for (bool query : {true, false}) {
            rcclCollDecision d{};
            ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, c.perPeer, kA2aSend, kA2aRecv, query, &d));
            EXPECT_EQ(c.algo, d.algo) << "n=" << c.n << " P=" << c.perPeer << " query=" << query;
          }
        }
        // Block counts come from the chosen path's own geometry function.
        rcclCollDecision d{};
        comm->nRanks = 8;
        ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, 1u << 20, kA2aSend, kA2aRecv, true, &d));
        EXPECT_EQ(144u, d.nMaxChannels);
      });
}

// In place, every size the fabric table sends to DDA LL, LL128 or VMM out of place takes Direct p2p instead, without
// probing any fabric tier's eligibility.
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250InPlaceTakesDirect) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250InPlaceTakesDirect",
      []() {
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        a2a.tbl.ddaVmmMax[ncclFuncAlltoAll] = 256u << 20;
        int fabricCalls = 0;
        auto count = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
          ++fabricCalls;
          return true;
        };
        g_allToAllDdaFabricLLEligible = count;
        g_allToAllDdaFabricLL128Eligible = count;
        ScopedHook vmmEligible(g_allToAllDdaFabricEligible, count);
        struct Case {
          int n;
          size_t perPeer;
          int outOfPlace;
        } cases[] = {
            {8, 512, RCCL_DDA_FABRIC_LL},
            {8, 1u << 20, RCCL_DDA_FABRIC_LL128},
            {8, 2u << 20, RCCL_DDA_FABRIC_LL128},        // T = 16 MiB
            {16, 1u << 20, RCCL_DDA_FABRIC_LL128},
            {8, 4u << 20, RCCL_DDA_FABRIC_VMM},          // T = 32 MiB
            {8, 32u << 20, RCCL_DDA_FABRIC_VMM},         // T = 256 MiB == ddaVmmMax
        };
        for (const Case& c : cases) {
          comm->nRanks = c.n;
          for (bool query : {true, false}) {
            rcclCollDecision d{};
            ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, c.perPeer, kA2aSend, kA2aRecv, query, &d));
            EXPECT_EQ(c.outOfPlace, d.algo) << "n=" << c.n << " P=" << c.perPeer << " query=" << query;
            fabricCalls = 0;
            ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, c.perPeer, kA2aRecv, kA2aRecv, query, &d));
            EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo) << "n=" << c.n << " P=" << c.perPeer << " query=" << query;
            EXPECT_EQ(0, fabricCalls) << "n=" << c.n << " P=" << c.perPeer << " query=" << query;
          }
        }
      });
}

// Check mode diverts to ncclEnqueueCheck, which cannot run the fabric paths, so the selector skips
// them without probing eligibility and takes the next arm (p2p here), in place as well.
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250CheckModeSkipsFabricPaths) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250CheckModeSkipsFabricPaths",
      []() {
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        int ll128Calls = 0;
        g_allToAllDdaFabricLL128Eligible = [&ll128Calls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
          ++ll128Calls;
          return true;
        };
        rcclCollDecision d{};
        ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, 1u << 20, kA2aSend, kA2aRecv, false, &d));
        EXPECT_EQ((int)RCCL_DDA_FABRIC_LL128, d.algo);
        EXPECT_EQ(1, ll128Calls);
        ScopedHook enqueuePath(g_collectiveMustUseEnqueuePath,
                               [](ncclComm* c) { return c->checkMode != ncclCheckModeDefault; });
        comm->checkMode = ncclCheckModeDebugLocal;
        for (size_t perPeer : {size_t(512), size_t(1u << 20), size_t(4u << 20)}) {
          ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aSend, kA2aRecv, false, &d));
          EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo) << perPeer;
          ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aRecv, kA2aRecv, false, &d));
          EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo) << perPeer;
        }
        EXPECT_EQ(1, ll128Calls);
      });
}

// A revoked communicator also diverts to ncclEnqueueCheck, in live dispatch and in query mode.
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250RevokedCommSkipsFabricPaths) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250RevokedCommSkipsFabricPaths",
      []() {
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        int fabricCalls = 0;
        g_allToAllDdaFabricLLEligible = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
          ++fabricCalls;
          return true;
        };
        g_allToAllDdaFabricLL128Eligible = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
          ++fabricCalls;
          return true;
        };
        __atomic_store_n(&comm->revokedFlag, 1u, __ATOMIC_RELEASE);
        ScopedHook enqueuePath(g_collectiveMustUseEnqueuePath,
                               [](ncclComm* c) { return __atomic_load_n(&c->revokedFlag, __ATOMIC_ACQUIRE) != 0; });
        for (size_t perPeer : {size_t(512), size_t(1u << 20)}) {
          for (bool query : {true, false}) {
            rcclCollDecision d{};
            ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aSend, kA2aRecv, query, &d));
            EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo) << perPeer << " query=" << query;
            ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aRecv, kA2aRecv, query, &d));
            EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo) << perPeer << " query=" << query;
          }
        }
        EXPECT_EQ(0, fabricCalls);
        __atomic_store_n(&comm->revokedFlag, 0u, __ATOMIC_RELEASE);
        rcclCollDecision d{};
        ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, 512, kA2aSend, kA2aRecv, false, &d));
        EXPECT_EQ((int)RCCL_DDA_FABRIC_LL, d.algo);
      });
}

// RCCL_DDA_LL gates only the LL tier: with it off, LL-sized calls go to LL128.
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250DdaLLOffFallsToLL128) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250DdaLLOffFallsToLL128",
      []() {
        g_loadParam = ForceParam("RCCL_DDA_LL", int64_t(0));
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        for (size_t perPeer : {size_t(512), size_t(8u << 10), size_t(1u << 20)}) {
          rcclCollDecision d{};
          ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aSend, kA2aRecv, false, &d));
          EXPECT_EQ((int)RCCL_DDA_FABRIC_LL128, d.algo) << perPeer;
        }
      });
}

// A diverted DDA AlltoAll runs as per-peer Send/Recv over the p2p channels.
TEST(WrapMicrotestIsolated, GetCollImplInfo_AlltoAllCheckModeReportsPerPeerSendRecv) {
  RUN_ISOLATED_TEST(
      "Wrap_GetCollImplInfo_AlltoAllCheckModeReportsPerPeerSendRecv",
      []() {
        ScopedHook enqueuePath(g_collectiveMustUseEnqueuePath,
                               [](ncclComm* c) { return c->checkMode != ncclCheckModeDefault; });
        ScopedHook ipcEligible(g_allToAllDdaIpcEligible,
                               [](ncclComm*, const void*, void*, size_t, ncclDataType_t) { return true; });
        ncclComm* comm = MakeCommWithArch("gfx950");
        comm->nRanks = 8;
        comm->p2pnChannels = 13;
        int algo = -7, protocol = -7, maxChannels = -7;
        ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAlltoAll, /*count=*/512, ncclInt8, ncclSum,
                                                    kA2aSend, kA2aRecv, /*graphCapturing=*/0, &algo, &protocol,
                                                    &maxChannels));
        ASSERT_EQ((int)RCCL_DDA_IPC, algo) << "setup must pick DDA outside check mode";
        comm->checkMode = ncclCheckModeDebugLocal;
        rcclCollDecision selected{};
        ASSERT_EQ(ncclSuccess, rcclSelectAlltoAll(comm, kA2aSend, kA2aRecv, 512, ncclInt8, nullptr,
                                                   /*query=*/true, /*graphCapturingHint=*/false, &selected));
        ASSERT_EQ((int)RCCL_DDA_IPC, selected.algo) << "check mode must reach DDA before the enqueue divert";
        EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAlltoAll, /*count=*/512, ncclInt8, ncclSum,
                                                    kA2aSend, kA2aRecv, /*graphCapturing=*/0, &algo, &protocol,
                                                    &maxChannels));
        EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, algo);
        EXPECT_EQ(NCCL_PROTO_SIMPLE, protocol);
        EXPECT_EQ(13, maxChannels);
        DeleteCommWithArch(comm);
      });
}

// Buffer alignment does not move an out-of-place call off LL128, so ranks whose buffers differ in alignment
// pick the same kernel; in place takes Direct at every alignment. Live dispatch and the query agree.
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250AnyAlignmentTakesLL128) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250AnyAlignmentTakesLL128",
      []() {
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        ScopedHook ll128Blocks(g_allToAllDdaFabricLL128Blocks,
                               [](ncclComm*, size_t, ncclDataType_t) { return 132u; });
        void* const inPlace4 = static_cast<char*>(kA2aRecv) + 4;
        void* const inPlace2 = static_cast<char*>(kA2aRecv) + 2;
        const void* const send4 = static_cast<const char*>(kA2aSend) + 4;
        const void* const send2 = static_cast<const char*>(kA2aSend) + 2;
        void* const recv1 = static_cast<char*>(kA2aRecv) + 1;
        for (bool query : {false, true}) {
          for (int n : {8, 16}) {
            comm->nRanks = n;
            for (size_t perPeer : {size_t(16u << 10), size_t(64u << 10), size_t(1u << 20)}) {
              SCOPED_TRACE(testing::Message() << "query=" << query << " n=" << n << " P=" << perPeer);
              rcclCollDecision d{};
              ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, inPlace4, inPlace4, query, &d));
              EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo);
              ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, send4, kA2aRecv, query, &d));
              EXPECT_EQ((int)RCCL_DDA_FABRIC_LL128, d.algo);
              EXPECT_EQ(NCCL_PROTO_LL128, d.protocol);
              EXPECT_EQ(132u, d.nMaxChannels);
              ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, send2, kA2aRecv, query, &d));
              EXPECT_EQ((int)RCCL_DDA_FABRIC_LL128, d.algo);
              ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aSend, recv1, query, &d));
              EXPECT_EQ((int)RCCL_DDA_FABRIC_LL128, d.algo);
              ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, inPlace2, inPlace2, query, &d));
              EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo);
            }
          }
        }
      });
}

// A suspended communicator diverts to ncclEnqueueCheck like check mode and revoke, so the fabric
// paths are skipped without probing eligibility, in live dispatch and in query mode.
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250SuspendedCommSkipsFabricPaths) {
  RUN_ISOLATED_TEST(
      "Wrap_SelectAlltoAll_Gfx1250SuspendedCommSkipsFabricPaths",
      []() {
        A2aGfx1250Comm a2a;
        ncclComm* const comm = a2a.comm;
        int fabricCalls = 0;
        g_allToAllDdaFabricLLEligible = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
          ++fabricCalls;
          return true;
        };
        g_allToAllDdaFabricLL128Eligible = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
          ++fabricCalls;
          return true;
        };
        ScopedHook suspended(g_collectiveMustUseEnqueuePath, [](ncclComm*) { return true; });
        for (size_t perPeer : {size_t(512), size_t(1u << 20)}) {
          for (bool query : {true, false}) {
            rcclCollDecision d{};
            ASSERT_EQ(ncclSuccess, SelectA2aGfx1250(comm, perPeer, kA2aSend, kA2aRecv, query, &d));
            EXPECT_EQ((int)RCCL_DIRECT_ALLTOALL, d.algo) << perPeer << " query=" << query;
          }
        }
        EXPECT_EQ(0, fabricCalls);
      });
}

namespace {

enum class A2aGate { Open, DdaDisabled, InGroup, DisabledAfterAbort, SymmetricWindow };

// Selects 512 B and 16 KiB per peer at 8 ranks with one fabric-gate precondition failed (or none for Open).
void CheckA2aFabricGate(A2aGate gate) {
  if (gate == A2aGate::DdaDisabled) g_loadParam = ForceParam("RCCL_DDA_ENABLE", int64_t(0));
  A2aGfx1250Comm a2a;
  ncclComm* const comm = a2a.comm;
  int fabricCalls = 0;
  g_allToAllDdaFabricLLEligible = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
    ++fabricCalls;
    return true;
  };
  g_allToAllDdaFabricLL128Eligible = [&fabricCalls](ncclComm*, const void*, void*, size_t, ncclDataType_t) {
    ++fabricCalls;
    return true;
  };
  if (gate == A2aGate::InGroup) ncclGroupDepth = 1;
  if (gate == A2aGate::DisabledAfterAbort) comm->ddaDisabledAfterAbort = true;
  if (gate == A2aGate::SymmetricWindow) {
    a2a.tbl.symMaxR2[ncclFuncAlltoAll] = 256u << 20;
    g_isSymmetricKernelRequested = [](struct ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t, const void*, void*,
                                      bool) { return true; };
  }
  // 512 B and 16 KiB per peer at 8 ranks: DDA LL and LL128 when the gate is open.
  const std::pair<size_t, int> cases[] = {{512, RCCL_DDA_FABRIC_LL}, {16u << 10, RCCL_DDA_FABRIC_LL128}};
  for (const auto& c : cases) {
    rcclCollDecision d{};
    const ncclResult_t rc = SelectA2aGfx1250(comm, c.first, kA2aSend, kA2aRecv, /*query=*/true, &d);
    EXPECT_EQ(ncclSuccess, rc) << c.first;
    if (gate == A2aGate::Open) {
      EXPECT_EQ(c.second, d.algo) << c.first;
    } else {
      EXPECT_NE((int)RCCL_DDA_FABRIC_LL, d.algo) << c.first;
      EXPECT_NE((int)RCCL_DDA_FABRIC_LL128, d.algo) << c.first;
    }
  }
  ncclGroupDepth = 0;
  EXPECT_EQ(gate == A2aGate::Open ? 2 : 0, fabricCalls);
}

}  // namespace

// Each precondition of the fabric gate, on its own, sends a call that takes DDA LL or LL128 with the
// gate open to another path without probing fabric eligibility: RCCL_DDA_ENABLE=0, an open group, a
// comm shrunk with NCCL_SHRINK_ABORT, and symmetric windows (symk is picked instead).
TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250FabricGateOpen) {
  RUN_ISOLATED_TEST("Wrap_SelectAlltoAll_Gfx1250FabricGateOpen", []() { CheckA2aFabricGate(A2aGate::Open); });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250DdaDisabledSkipsFabricPaths) {
  RUN_ISOLATED_TEST("Wrap_SelectAlltoAll_Gfx1250DdaDisabledSkipsFabricPaths",
                    []() { CheckA2aFabricGate(A2aGate::DdaDisabled); });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250InGroupSkipsFabricPaths) {
  RUN_ISOLATED_TEST("Wrap_SelectAlltoAll_Gfx1250InGroupSkipsFabricPaths",
                    []() { CheckA2aFabricGate(A2aGate::InGroup); });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250DisabledAfterAbortSkipsFabricPaths) {
  RUN_ISOLATED_TEST("Wrap_SelectAlltoAll_Gfx1250DisabledAfterAbortSkipsFabricPaths",
                    []() { CheckA2aFabricGate(A2aGate::DisabledAfterAbort); });
}

TEST(WrapMicrotestIsolated, SelectAlltoAll_Gfx1250SymmetricWindowSkipsFabricPaths) {
  RUN_ISOLATED_TEST("Wrap_SelectAlltoAll_Gfx1250SymmetricWindowSkipsFabricPaths",
                    []() { CheckA2aFabricGate(A2aGate::SymmetricWindow); });
}

// ===========================================================================
// DDA Simple one-shots over single-node IPC (gfx950, gfx942): selection and the tuned launch geometry rules.
// ===========================================================================

namespace {
// g_loadParam for the DDA LL threshold and the ignore-table switch; < 0 leaves one unset.
auto IpcSimpleParams(int64_t llThreshold = -1, int64_t ignoreTable = -1) {
  return [=](const char* env, int64_t def) -> int64_t {
    if (std::strcmp(env, "RCCL_DDA_LL_THRESHOLD") == 0) {
      return llThreshold < 0 ? def : llThreshold;
    }
    if (std::strcmp(env, "RCCL_IGNORE_ARCH_TABLE") == 0) {
      return ignoreTable < 0 ? def : ignoreTable;
    }
    return def;
  };
}

// The barrier mailbox holds DDA_IPC_MAXBLOCKS blocks; a rule above it would be clamped.
constexpr unsigned kIpcGeomMaxBlocks = 24;

void ExpectIpcGeomRule(const rcclArchThresholds* t, ncclFunc_t func, size_t bytes, unsigned blocks, unsigned threads) {
  const rcclDdaIpcGeomRule* rule = rcclDdaIpcGeomRuleFor(t, func, bytes);
  if (blocks == 0) {
    EXPECT_EQ(nullptr, rule) << "func " << func << " bytes " << bytes;
    return;
  }
  ASSERT_NE(nullptr, rule) << "func " << func << " bytes " << bytes;
  EXPECT_EQ(blocks, rule->blocks) << "func " << func << " bytes " << bytes;
  EXPECT_EQ(threads, rule->threads) << "func " << func << " bytes " << bytes;
}
}  // namespace

// The gfx950 and gfx942 tables carry no LL tier: the IPC path runs Simple only.
TEST(WrapMicrotestIsolated, DdaLLThreshold_IpcTablesHaveNoLLTier) {
  RUN_ISOLATED_TEST("Wrap_DdaLLThreshold_IpcTablesHaveNoLLTier", []() {
    g_loadParam = IpcSimpleParams();
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      ncclComm* comm = MakeBroadcastComm(arch, /*ipc=*/true);
      for (ncclFunc_t func : {ncclFuncBroadcast, ncclFuncAllGather, ncclFuncReduceScatter, ncclFuncAllReduce,
                              ncclFuncAlltoAll}) {
        EXPECT_EQ(0u, rcclDdaLLThreshold(comm, func)) << "func " << func;
        EXPECT_EQ(rcclDdaVmmThreshold(comm, func), rcclDdaEntryThreshold(comm, func)) << "func " << func;
      }
      comm->ddaIpcMemHandler = nullptr;
      DeleteCommWithArch(comm);
    }
  });
}

// Small AllReduce on the IPC comm runs the Simple one-shot and never asks the LL tier, even with an LL cap set.
TEST(WrapMicrotestIsolated, SelectAllReduce_IpcSmallSizesRunIpcSimple) {
  RUN_ISOLATED_TEST("Wrap_SelectAllReduce_IpcSmallSizesRunIpcSimple", []() {
    int llCalls = 0;
    ScopedHook shouldTakeDda(g_allReduceShouldTakeDdaPath,
                             [](const struct ncclComm*, size_t, ncclDataType_t, bool, bool) { return true; });
    ScopedHook llEligible(g_allReduceDdaFabricLLEligible,
                          [&](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                            return ++llCalls > 0;
                          });
    ScopedHook ipcEligible(g_allReduceDdaIpcEligible,
                           [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      ncclComm* comm = MakeBroadcastComm(arch, /*ipc=*/true);
      const auto select = [comm](size_t count) {
        rcclCollDecision d = PoisonedDecision();
        EXPECT_EQ(ncclSuccess, rcclSelectAllReduce(comm, nullptr, nullptr, count, ncclFloat32, ncclSum,
                                                    /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                                                    &d));
        return d;
      };
      for (int64_t llThreshold : {int64_t{-1}, int64_t{1} << 20}) {
        g_loadParam = IpcSimpleParams(llThreshold);
        for (size_t count : {size_t{4}, size_t{256}, size_t{1024}, size_t{1028}}) {
          const rcclCollDecision d = select(count);
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, d.algo) << count << " LL cap " << llThreshold;
          EXPECT_EQ(111u, d.nMaxChannels) << count;  // ncclAllReduceDdaIpcBlocks
        }
      }
      comm->ddaIpcMemHandler = nullptr;
      DeleteCommWithArch(comm);
    }
    EXPECT_EQ(0, llCalls);
  });
}

// Small ReduceScatter on the IPC comm runs the Simple one-shot and never asks the LL tier, even with an LL cap set.
TEST(WrapMicrotestIsolated, SelectReduceScatter_IpcSmallSizesRunIpcSimple) {
  RUN_ISOLATED_TEST("Wrap_SelectReduceScatter_IpcSmallSizesRunIpcSimple", []() {
    int llCalls = 0;
    ScopedHook llEligible(g_reduceScatterDdaFabricLLEligible,
                          [&](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) {
                            return ++llCalls > 0;
                          });
    ScopedHook ipcEligible(g_reduceScatterDdaIpcEligible,
                           [](ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t) { return true; });
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      ncclComm* comm = MakeBroadcastComm(arch, /*ipc=*/true);
      const auto select = [comm](size_t recvcount) {
        rcclCollDecision d = PoisonedDecision();
        EXPECT_EQ(ncclSuccess, rcclSelectReduceScatter(comm, nullptr, nullptr, recvcount, ncclFloat32, ncclSum,
                                                        /*query=*/true, &d, /*graphCapturingHint=*/false));
        return d;
      };
      // 1024 floats per rank x 8 ranks = 32 KiB total.
      for (int64_t llThreshold : {int64_t{-1}, int64_t{1} << 20}) {
        g_loadParam = IpcSimpleParams(llThreshold);
        for (size_t recvcount : {size_t{4}, size_t{256}, size_t{1024}, size_t{1028}}) {
          EXPECT_EQ((int)rcclAddonAlgos_t::RCCL_DDA_IPC, select(recvcount).algo)
            << recvcount << " LL cap " << llThreshold;
        }
      }
      comm->ddaIpcMemHandler = nullptr;
      DeleteCommWithArch(comm);
    }
    EXPECT_EQ(0, llCalls);
  });
}

// The IPC launchers read their geometry rules from the comm's arch table, also under RCCL_IGNORE_ARCH_TABLE=1 on
// gfx950 and gfx942. Elsewhere that switch drops the table, and no comm gives none.
TEST(WrapMicrotestIsolated, DdaIpcGeomTable_FromTable) {
  RUN_ISOLATED_TEST("Wrap_DdaIpcGeomTable_FromTable", []() {
    for (const char* arch : {"gfx950", "gfx942", "gfx1250"}) {
      SCOPED_TRACE(arch);
      const bool ipcArch = std::strcmp(arch, "gfx1250") != 0;
      ncclComm* comm = MakeCommWithArch(arch);
      comm->archThresholds = real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
      ASSERT_NE(nullptr, comm->archThresholds);
      g_loadParam = IpcSimpleParams();
      EXPECT_EQ(comm->archThresholds, rcclDdaIpcGeomTable(comm));
      g_loadParam = IpcSimpleParams(-1, /*ignoreTable=*/1);
      EXPECT_EQ(ipcArch ? comm->archThresholds : nullptr, rcclDdaIpcGeomTable(comm));
      DeleteCommWithArch(comm);
    }
    g_loadParam = IpcSimpleParams();
    EXPECT_EQ(nullptr, rcclDdaIpcGeomTable(nullptr));
  });
}

// Every ddaIpcGeom list ascends in maxBytes and ends at 0; a rule that sets a grid stays within the barrier's blocks
// and launches whole 64-thread granules up to 512. Tables without IPC have no rules.
TEST(WrapMicrotestIsolated, DdaIpcGeom_TablesAreWellFormed) {
  RUN_ISOLATED_TEST("Wrap_DdaIpcGeom_TablesAreWellFormed", []() {
    int ruled = 0;
    for (const char* arch : {"gfx950", "gfx942"}) {
      SCOPED_TRACE(arch);
      const rcclArchThresholds* t = real_arch_thresholds::rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_SPX);
      ASSERT_NE(nullptr, t);
      for (int func = 0; func < RCCL_DDA_FUNC_COUNT; ++func) {
        size_t prev = 0;
        bool ended = false;
        for (const rcclDdaIpcGeomRule& rule : t->ddaIpcGeom[func]) {
          if (rule.maxBytes == 0) {
            ended = true;
            EXPECT_EQ(0u, rule.blocks) << "func " << func;
            EXPECT_EQ(0u, rule.threads) << "func " << func;
            continue;
          }
          EXPECT_FALSE(ended) << "func " << func << ": a rule after the end";
          EXPECT_GT(rule.maxBytes, prev) << "func " << func;
          prev = rule.maxBytes;
          if (rule.blocks > 0) {
            ++ruled;
            EXPECT_LE(rule.blocks, kIpcGeomMaxBlocks) << "func " << func << " max " << rule.maxBytes;
            EXPECT_EQ(0u, rule.threads % 64) << "func " << func << " max " << rule.maxBytes;
            EXPECT_GE(rule.threads, 64u) << "func " << func << " max " << rule.maxBytes;
            EXPECT_LE(rule.threads, 512u) << "func " << func << " max " << rule.maxBytes;
          }
        }
        // The window ends at the collective's IPC cap or below it.
        EXPECT_LE(prev, t->ddaVmmMax[func]) << "func " << func;
      }
    }
    EXPECT_GT(ruled, 0);
    for (rcclTuningPartition partition : {RCCL_TUNING_PARTITION_SPX, RCCL_TUNING_PARTITION_DPX}) {
      const rcclArchThresholds* t = real_arch_thresholds::rcclGetArchThresholds("gfx1250", partition);
      ASSERT_NE(nullptr, t);
      for (int func = 0; func < RCCL_DDA_FUNC_COUNT; ++func) {
        EXPECT_EQ(0u, t->ddaIpcGeom[func][0].maxBytes) << "gfx1250 partition " << partition << " func " << func;
      }
    }
  });
}

// The tuned rules at their edges: one byte past a rule takes the next one, past the last the default grid.
TEST(WrapMicrotestIsolated, DdaIpcGeomRuleFor_TunedRulesAtTheEdges) {
  RUN_ISOLATED_TEST("Wrap_DdaIpcGeomRuleFor_TunedRulesAtTheEdges", []() {
    const rcclArchThresholds* g942 = real_arch_thresholds::rcclGetArchThresholds("gfx942", RCCL_TUNING_PARTITION_SPX);
    const rcclArchThresholds* g950 = real_arch_thresholds::rcclGetArchThresholds("gfx950", RCCL_TUNING_PARTITION_SPX);
    ASSERT_NE(nullptr, g942);
    ASSERT_NE(nullptr, g950);
    const ncclFunc_t rs = ncclFuncReduceScatter;
    const ncclFunc_t ag = ncclFuncAllGather;
    const ncclFunc_t bc = ncclFuncBroadcast;

    ExpectIpcGeomRule(g942, rs, 1 * kKiB, 0, 0);
    ExpectIpcGeomRule(g942, rs, 32 * kKiB, 0, 0);
    ExpectIpcGeomRule(g942, rs, 32 * kKiB + 1, 2, 256);
    ExpectIpcGeomRule(g942, rs, 64 * kKiB, 2, 256);
    ExpectIpcGeomRule(g942, rs, 64 * kKiB + 1, 4, 256);
    ExpectIpcGeomRule(g942, rs, 128 * kKiB, 4, 256);
    ExpectIpcGeomRule(g942, rs, 256 * kKiB, 8, 256);
    ExpectIpcGeomRule(g942, rs, 512 * kKiB, 16, 128);
    ExpectIpcGeomRule(g942, rs, 512 * kKiB + 1, 0, 0);
    ExpectIpcGeomRule(g950, rs, 64 * kKiB, 2, 256);
    ExpectIpcGeomRule(g950, rs, 512 * kKiB, 16, 256);
    ExpectIpcGeomRule(g950, rs, 512 * kKiB + 1, 0, 0);

    ExpectIpcGeomRule(g942, ag, 32 * kKiB, 0, 0);
    ExpectIpcGeomRule(g942, ag, 64 * kKiB, 8, 64);
    ExpectIpcGeomRule(g942, ag, 64 * kKiB + 1, 8, 128);
    ExpectIpcGeomRule(g942, ag, 128 * kKiB, 8, 128);
    ExpectIpcGeomRule(g942, ag, 128 * kKiB + 1, 0, 0);
    ExpectIpcGeomRule(g950, ag, 32 * kKiB, 0, 0);
    ExpectIpcGeomRule(g950, ag, 64 * kKiB, 4, 128);
    ExpectIpcGeomRule(g950, ag, 128 * kKiB, 8, 128);
    ExpectIpcGeomRule(g950, ag, 128 * kKiB + 1, 0, 0);

    ExpectIpcGeomRule(g950, bc, 16, 1, 128);
    ExpectIpcGeomRule(g950, bc, 1 * kKiB, 1, 128);
    ExpectIpcGeomRule(g950, bc, 1 * kKiB + 1, 0, 0);
    ExpectIpcGeomRule(g950, bc, 2 * kKiB, 0, 0);
    ExpectIpcGeomRule(g950, bc, 64 * kKiB, 0, 0);
    ExpectIpcGeomRule(g950, bc, 128 * kKiB, 8, 512);
    ExpectIpcGeomRule(g950, bc, 256 * kKiB, 8, 512);
    ExpectIpcGeomRule(g950, bc, 256 * kKiB + 1, 0, 0);
    ExpectIpcGeomRule(g942, bc, 1 * kKiB, 0, 0);
    ExpectIpcGeomRule(g942, bc, 64 * kKiB, 0, 0);
    ExpectIpcGeomRule(g942, bc, 64 * kKiB + 1, 8, 512);
    ExpectIpcGeomRule(g942, bc, 256 * kKiB, 8, 512);
    ExpectIpcGeomRule(g942, bc, 256 * kKiB + 1, 0, 0);

    for (const rcclArchThresholds* t : {g942, g950}) {
      for (size_t bytes : {size_t{16}, 1 * kKiB, 4 * kKiB, 8 * kKiB, 64 * kKiB, 1 * kMiB}) {
        ExpectIpcGeomRule(t, ncclFuncAllReduce, bytes, 0, 0);
        ExpectIpcGeomRule(t, ncclFuncAlltoAll, bytes, 0, 0);
      }
      EXPECT_EQ(nullptr, rcclDdaIpcGeomRuleFor(t, static_cast<ncclFunc_t>(RCCL_DDA_FUNC_COUNT), 64 * kKiB));
      EXPECT_EQ(nullptr, rcclDdaIpcGeomRuleFor(t, static_cast<ncclFunc_t>(-1), 64 * kKiB));
    }
    for (rcclTuningPartition partition : {RCCL_TUNING_PARTITION_SPX, RCCL_TUNING_PARTITION_DPX}) {
      const rcclArchThresholds* t = real_arch_thresholds::rcclGetArchThresholds("gfx1250", partition);
      for (ncclFunc_t func : {bc, ag, rs, ncclFuncAllReduce, ncclFuncAlltoAll}) {
        EXPECT_EQ(nullptr, rcclDdaIpcGeomRuleFor(t, func, 64 * kKiB)) << "gfx1250 func " << func;
      }
    }
    EXPECT_EQ(nullptr, rcclDdaIpcGeomRuleFor(nullptr, rs, 64 * kKiB));
  });
}

// A rule with 0 blocks keeps the default grid even when a later rule would cover the size.
TEST(WrapMicrotestIsolated, DdaIpcGeomRuleFor_FirstCoveringRuleWins) {
  RUN_ISOLATED_TEST("Wrap_DdaIpcGeomRuleFor_FirstCoveringRuleWins", []() {
    rcclArchThresholds t{};
    t.ddaIpcGeom[ncclFuncAllGather][0] = {4 * kKiB, 0, 0};
    t.ddaIpcGeom[ncclFuncAllGather][1] = {8 * kKiB, 3, 192};
    t.ddaIpcGeom[ncclFuncAllGather][3] = {64 * kKiB, 5, 64};  // past the end marker in [2]: never read
    ExpectIpcGeomRule(&t, ncclFuncAllGather, 4 * kKiB, 0, 0);
    ExpectIpcGeomRule(&t, ncclFuncAllGather, 4 * kKiB + 1, 3, 192);
    ExpectIpcGeomRule(&t, ncclFuncAllGather, 8 * kKiB, 3, 192);
    ExpectIpcGeomRule(&t, ncclFuncAllGather, 8 * kKiB + 1, 0, 0);
    ExpectIpcGeomRule(&t, ncclFuncAllGather, 64 * kKiB, 0, 0);
    ExpectIpcGeomRule(&t, ncclFuncReduceScatter, 4 * kKiB, 0, 0);
  });
}
