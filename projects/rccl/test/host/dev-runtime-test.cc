/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/dev_runtime.cc.
 *
 * This translation unit #includes the (hipified) dev_runtime.cc source
 * directly so it can reach the file-static symMemory* helpers. It links no
 * librccl.so; every dependency the source references is satisfied by no-op
 * stubs in fakes/dev_runtime_micro_fakes.cc (including host-memory fakes for the HIP
 * VMM driver API).
 *
 * Suites appear in the same order as the functions they cover in
 * dev_runtime.cc.
 *************************************************************************/

#include "fakes/dev_runtime_micro_fakes.h"
#include "fakes/hip_fakes.h"      // the shared g_hip* seams this suite drives
#include "fakes/mgmt_task_enq_fakes.h"  // g_ncclMgmtTaskEnqueue
#include "fakes/nccl_fakes.h"     // g_ncclProxyClientGetFdBlocking
#include "fakes/devcomm_fakes.h"  // g_ncclTeamLsa
#include "fakes/nccl_device_core_fakes.h"  // g_ncclTeamWorld and the rest of the ncclTeam* family

// param.h's NCCL_PARAM caches its value in a function-local static, so a param
// read once is frozen for the process. fakes/param_redirect.h -- shared with
// group/p2p/init/enqueue -- replaces the generated body with one that calls
// g_loadParam on every read, so tests can vary a param between cases. Must
// precede the unit under test, which is where the bodies are emitted.
//
// g_loadParam is defined in fakes/nccl_fakes.cc, which this binary links.
#include "fakes/param_redirect.h"

// ncclCalloc's failure arms cannot be reached while it always succeeds, and it
// is a macro rather than a symbol, so route it through a call counter.
// TRAP: the substitution is textual and TU-wide, so the index counts every
// ncclCalloc the *test* reaches, not only the unit under test's.
// TRAP: both statics are TU-local, so a fixture must reset them itself --
// ResetDevRuntimeMicroFakes() cannot see them.
#include "alloc.h"

#include <cstddef>
#include <utility>  // std::forward, used by MicroCalloc below

static int g_devrCallocCallIndex = 0;
static int g_devrCallocFailAt = -1;  // -1 = never fail; otherwise a 0-based call index

template <typename... Args>
static ncclResult_t MicroCalloc(const char* file, int line, const char* fn, Args&&... args) {
  if (g_devrCallocCallIndex++ == g_devrCallocFailAt) return ncclSystemError;
  return ncclCallocDebug(std::forward<Args>(args)..., file, line, fn, true);
}

// RAII arming of that counter, mirroring ScopedHook. Both globals are TU-local,
// so ResetDevRuntimeMicroFakes() does not cover them and an armed failure left
// behind would fire inside an unrelated test. `skip` is how many ncclCalloc
// calls succeed before the failing one.
class ScopedCallocFailure {
public:
  explicit ScopedCallocFailure(int skip = 0)
      : savedIndex_(g_devrCallocCallIndex), savedFailAt_(g_devrCallocFailAt) {
    g_devrCallocFailAt = g_devrCallocCallIndex + skip;
  }
  ~ScopedCallocFailure() {
    g_devrCallocCallIndex = savedIndex_;
    g_devrCallocFailAt = savedFailAt_;
  }
  ScopedCallocFailure(const ScopedCallocFailure&) = delete;
  ScopedCallocFailure& operator=(const ScopedCallocFailure&) = delete;

private:
  int savedIndex_, savedFailAt_;
};
#undef ncclCalloc
#define ncclCalloc(...) MicroCalloc(__FILE__, __LINE__, __func__, __VA_ARGS__)

// windowCloseIpcPeers releases a cross-process cuMem import with ncclCudaFree,
// which early-returns at alloc.h:1106 when rcclShutdownFlag() is set -- before
// the cuMem split that makes the release the right call. A test that sets that
// flag to keep the real free inert therefore cannot tell the call from a bare
// `continue`. Record the pointer before delegating, the same shim p2p-test.cc
// uses for the same reason. Defined while the real name is still callable, so
// the wrapper body does not recurse.
#include <vector>
static std::vector<const void*> g_devrCudaFreeCalls;

template <typename T>
static inline ncclResult_t RecordCudaFree(T* ptr, struct ncclMemManager* manager, int numSegments = 1) {
  g_devrCudaFreeCalls.push_back(static_cast<const void*>(ptr));
  return ncclCudaFree(ptr, manager, numSegments);
}
#define ncclCudaFree(...) RecordCudaFree(__VA_ARGS__)

#include DEV_RUNTIME_CC_PATH

// NCCL 2.31 moved the segment helpers out of dev_runtime.cc into
// src/dev_runtime_segments.cc. dev_runtime.cc's calls into them must keep going
// through the fakes' seams, because suites below drive their failure arms, so
// that source is #included here under Real* names instead of linked: the copies
// it defines are what the segment suites call directly, and the fixture installs
// the two that arrived with no seam of their own as their hooks' behaviour.
// Same TU as the unit under test, so ScopedCallocFailure reaches their
// allocations exactly as it reaches dev_runtime.cc's.
#define ncclDevrPopulateSegmentSizes RealDevrPopulateSegmentSizes
#define ncclDevrAllocAndPopulateSegmentWindows RealDevrAllocAndPopulateSegmentWindows
#define ncclDevrVerifySegmentLayouts RealDevrVerifySegmentLayouts
#define ncclDevrBuildGinSegmentInfos RealDevrBuildGinSegmentInfos
#define ncclDevrCheckRegistrationSupport RealDevrCheckRegistrationSupport
#define ncclDevrValidateHandleLocationType RealDevrValidateHandleLocationType
#include DEV_RUNTIME_SEGMENTS_CC_PATH
#undef ncclDevrPopulateSegmentSizes
#undef ncclDevrAllocAndPopulateSegmentWindows
#undef ncclDevrVerifySegmentLayouts
#undef ncclDevrBuildGinSegmentInfos
#undef ncclDevrCheckRegistrationSupport
#undef ncclDevrValidateHandleLocationType

// The non-sym host VMM probe moved to rccl_dev_runtime.cc; same TU so its seams match.
#include RCCL_DEV_RUNTIME_CC_PATH

#include <gtest/gtest.h>

#include "ScopeExit.h"
#include "ScopedHook.h"
#include "StickyHipLastError.h"
#include "../common/LogCapture.hpp"  // CaptureLog: assert on WARN text

#include <malloc.h>  // mallinfo2: heap in-use bytes for the DevCommCreate leak checks
#if defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 33)
#define DEV_RUNTIME_TEST_HAS_MALLINFO2 1
#endif
#endif
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "fakes/sym_kernels_fakes.h"

// hipMemLocationTypeHost and HostNuma follow NCCL_CUMEM_HOST_GATE: native
// 7.12.60540 and the probed 7.0.2.x backport. Outside that, hip_compat.h
// supplies CUDA enumerator 3. This file is not hipified.
// ---------------------------------------------------------------------------
// Shared fixture teardown for suites that leave windows registered.
//
// Tests that make a teardown path fail deliberately leave the window on
// devrState.winSorted, so production never frees it, and a symmetric
// registration also leaves its ncclDevrMemory linked on memHead. Four fixtures
// open-coded this reclaim in three subtly different spellings (one omitted the
// ipcPeerPtrs frees, only one null-checked); a window field that later needs
// releasing had to be added in four places. One helper so it is added once.
//
// memHead is drained the way ncclDevrFinalize does -- symMemoryDestroy unlinks
// the head, so the loop terminates.
static void ReclaimDevrWindows(ncclComm* comm) {
  ncclDevrState* devr = &comm->devrState;
  for (int i = 0; i < devr->winSortedCount; i++) {
    ncclDevrWindow* w = devr->winSorted[i].win;
    if (w == nullptr) continue;
    free(w->ipcPeerPtrs);
    free(w->ipcPeerPtrsAllocBase);
    free(w->ipcPeerIsCuMem);
    free(w);
  }
  free(devr->winSorted);
  devr->winSorted = nullptr;
  devr->winSortedCount = devr->winSortedCapacity = 0;
  while (devr->memHead != nullptr) symMemoryDestroy(comm, devr->memHead);
}

#if defined(__HIP_PLATFORM_AMD__) && !NCCL_CUMEM_HOST_GATE
static const hipMemLocationType kLocHostNuma =
    static_cast<hipMemLocationType>(CU_MEM_LOCATION_TYPE_HOST_NUMA);
#else
static const hipMemLocationType kLocHostNuma = hipMemLocationTypeHostNuma;
#endif
#if !defined(__HIP_PLATFORM_AMD__) || NCCL_CUMEM_HOST_GATE
static const hipMemLocationType kLocHost = hipMemLocationTypeHost;
#else
// The enumerator arrives with the 7.0.2.2 backport. This arm only needs a
// value ncclSymIsHostSegment rejects.
static const hipMemLocationType kLocHost = static_cast<hipMemLocationType>(2);
#endif

// ---------------------------------------------------------------------------
// ncclSymIsHostSegment: host-NUMA on CUDA; on AMD, also plain host inside
// NCCL_CUMEM_HOST_VERSION_SUPPORTED. HOST_NUMA is not sysmem on AMD yet.

#if defined(__HIP_PLATFORM_AMD__)
TEST(SymIsHostSegment, HostNuma_ReturnsFalse) {
  EXPECT_FALSE(ncclSymIsHostSegment(kLocHostNuma));
}
#else
TEST(SymIsHostSegment, HostNuma_ReturnsTrue) {
  EXPECT_TRUE(ncclSymIsHostSegment(kLocHostNuma));
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
// Branch: AMD allocates host segments as plain host, so they count as sysmem.
TEST(SymIsHostSegment, Host_ReturnsTrue) {
  EXPECT_TRUE(ncclSymIsHostSegment(kLocHost));
}
#else
// Without the AMD host-VMM arm compiled in, plain host is not a sysmem segment.
TEST(SymIsHostSegment, Host_ReturnsFalse) {
  EXPECT_FALSE(ncclSymIsHostSegment(kLocHost));
}
#endif

// Falls through every check.
TEST(SymIsHostSegment, Device_ReturnsFalse) {
  EXPECT_FALSE(ncclSymIsHostSegment(hipMemLocationTypeDevice));
}

// Zero value, as a value-initialised symLsaMessage::type would hold.
TEST(SymIsHostSegment, Invalid_ReturnsFalse) {
  EXPECT_FALSE(ncclSymIsHostSegment(hipMemLocationTypeInvalid));
}


// ---------------------------------------------------------------------------
// computeLsaTeamSize returns the LSA team size by one of three paths:
//   cached    bigSize != 0                             -> devrState.lsaTeamSize
//   clique    p2pCrossClique && nvlDomainSize == nRanks -> nRanks
//   node gcd  otherwise, gcd over runs of equal rankToNode entries
//
// File-static, so callable only because this TU #includes dev_runtime.cc. The
// param stub returns defaults, so ncclParamLsaTeamSize() is 0 and gcd(0, n) == n.

// Base fixture for every suite in this file.
//
// The shared HIP fakes default to fail-loud (hipErrorInvalidValue) so that an
// unstubbed call surfaces. dev_runtime.cc cannot run a single symmetric-memory
// path against that, so the working emulator has to be installed per test
// rather than relied on as a process-wide default -- other fixtures in this
// file reset to the fail-loud defaults between two of ours.
//
// SetUp, not just TearDown: a TearDown-only reset leaves whichever test runs
// first after another suite with no emulator at all.
class DevRuntimeMicroTest : public ::testing::Test {
protected:
  // The segment-layout check and the GIN segment-info build are the two helpers
  // 2.31's move left without a seam of their own: dev_runtime.cc reaches both
  // from symMemoryRegisterGin, and the suites below assert on what they produce.
  // Their fakes default to no-ops, so point the hooks at the real bodies -- the
  // behaviour dev_runtime.cc had inline before the move. A test that wants a
  // failure arm still installs its own, and TearDown's reset undoes this.
  static void InstallRealSegmentHelpers() {
    g_devrVerifySegmentLayouts = RealDevrVerifySegmentLayouts;
    g_devrBuildGinSegmentInfos = RealDevrBuildGinSegmentInfos;
    g_devrCheckRegistrationSupport = RealDevrCheckRegistrationSupport;
  }

  // Move nRanks, not lsaTeamSize: lsaTeamSize indexes the fixture's two-element
  // lsaTeamRankList, so growing it reads off the end.
  static void RmaProxyTerms(ncclComm* c, bool enabled) {
    c->nRanks = enabled ? 4 : 2;
    c->devrState.lsaTeamSize = 2;  // == nRanks when disabled, so one LSA team
    c->config.numRmaCtx = enabled ? 1 : 0;
    c->globalRmaProxySupport = enabled;
  }

  void SetUp() override {
    ResetDevRuntimeMicroFakes();
    InstallRealSegmentHelpers();
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }

  // Hand the shared fakes back in their pristine state, so a later test that
  // relies on the fail-loud defaults does not inherit working HIP memory from
  // whichever of our tests ran before it.
  //
  // The destructor rather than TearDown: most fixtures here override TearDown
  // without chaining to the base, and their cleanup still needs the emulator
  // (symMemoryDestroy walks real allocations). gtest destroys the fixture after
  // TearDown returns, so this is the one hook guaranteed to run last in every
  // suite without editing each of them.
  ~DevRuntimeMicroTest() override {
    ResetHipFakes();
    ResetNcclFakes();
  }
};

class ComputeLsaTeamSizeTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> rankToNode;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
  }

  // nodes[r] is the node index of rank r; nRanks follows the list length.
  void SetTopology(std::initializer_list<int> nodes) {
    rankToNode.assign(nodes);
    comm->nRanks = static_cast<int>(rankToNode.size());
    comm->rankToNode = rankToNode.data();
  }
};

// Branch: cached early return. lsaTeamSize differs from nRanks so a recomputing
// path cannot pass; rankToNode is left null so a regression faults.
TEST_F(ComputeLsaTeamSizeTest, Cached_ReturnsStoredLsaSize) {
  comm->nRanks = 8;
  comm->devrState.bigSize = 1 << 20;
  comm->devrState.lsaTeamSize = 4;
  EXPECT_EQ(computeLsaTeamSize(comm), 4);
}

// Branch: both && arms hold. The topology would give 2, so this pins the override.
TEST_F(ComputeLsaTeamSizeTest, CrossCliqueFullNvlDomain_ReturnsNRanks) {
  SetTopology({0, 0, 1, 1});
  comm->p2pCrossClique = true;
  comm->nvlDomainSize = comm->nRanks;
  EXPECT_EQ(computeLsaTeamSize(comm), 4);
}

// Branch: second && arm fails, falling through to the gcd path.
TEST_F(ComputeLsaTeamSizeTest, CrossCliquePartialNvlDomain_FallsBackToNodeGcd) {
  SetTopology({0, 0, 1, 1});
  comm->p2pCrossClique = true;
  comm->nvlDomainSize = 2;
  EXPECT_EQ(computeLsaTeamSize(comm), 2);
}

// Branch: one node, so the run reaches nRanks and gcd(0, 4) == 4.
TEST_F(ComputeLsaTeamSizeTest, SingleNode_ReturnsNRanks) {
  SetTopology({0, 0, 0, 0});
  EXPECT_EQ(computeLsaTeamSize(comm), 4);
}

// Branch: node index changes mid-loop; two runs of 2 give gcd(2, 2) == 2.
TEST_F(ComputeLsaTeamSizeTest, TwoEqualNodes_ReturnsRunLength) {
  SetTopology({0, 0, 1, 1});
  EXPECT_EQ(computeLsaTeamSize(comm), 2);
}

// Uneven runs: gcd(2, 1) == 1.
TEST_F(ComputeLsaTeamSizeTest, UnevenNodes_ReturnsGcdOfRuns) {
  SetTopology({0, 0, 1});
  EXPECT_EQ(computeLsaTeamSize(comm), 1);
}

// Three runs, so the fold inside the loop has to carry a value forward.
// With only two runs it cannot be observed: lsaTeamSize starts at 0 and
// gcd(0, n) == n, so dropping the mid-loop fold gives the same answer. Here
// runs of 3, 3 and 2 fold to gcd(gcd(3, 3), 2) == 1, where skipping the
// in-loop folds would yield 2.
TEST_F(ComputeLsaTeamSizeTest, ThreeRuns_FoldsEveryRunNotJustTheLast) {
  SetTopology({0, 0, 0, 1, 1, 1, 2, 2});
  EXPECT_EQ(computeLsaTeamSize(comm), 1);
}

// Boundary: nRanks == 1 skips the loop; gcd(0, 1) == 1.
TEST_F(ComputeLsaTeamSizeTest, SingleRank_ReturnsOne) {
  SetTopology({0});
  EXPECT_EQ(computeLsaTeamSize(comm), 1);
}


// ---------------------------------------------------------------------------
// ncclDevrIsOneLsaTeam: computeLsaTeamSize(comm) == comm->nRanks. No conditional of
// its own, and computeLsaTeamSize is covered above, so these pin only the compare.
// The fixture uses the cached path to hand it a chosen lsaTeamSize.

class DevrIsOneLsaTeamTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->nRanks = 8;
    comm->devrState.bigSize = 1 << 20;  // take computeLsaTeamSize's cached path
  }
};

// lsaTeamSize == nRanks: a single team spans the comm.
TEST_F(DevrIsOneLsaTeamTest, LsaSizeEqualsNRanks_ReturnsTrue) {
  comm->devrState.lsaTeamSize = 8;
  EXPECT_TRUE(ncclDevrIsOneLsaTeam(comm));
}

// lsaTeamSize < nRanks: the comm holds more than one team.
TEST_F(DevrIsOneLsaTeamTest, LsaSizeBelowNRanks_ReturnsFalse) {
  comm->devrState.lsaTeamSize = 4;
  EXPECT_FALSE(ncclDevrIsOneLsaTeam(comm));
}


// ---------------------------------------------------------------------------
// ncclDevrInitOnce sizes the symmetric VA space and builds the LSA rank list.
// After the shared prologue it splits on comm->symmetricSupport: the symmetric
// path queries the allocation granularity and sizes bigSize from WIN_STRIDE or
// the largest peer's memory, the proxy-only path rebuilds the rank list from
// the node-local team instead.
//
// bigSize doubles as the "already initialised" marker, so it must stay 0 for
// the body to run at all.

class DevrInitOnceTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<ncclPeerInfo> peers;
  std::vector<int> rankToNode;
  std::vector<int> localRankToRank;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->nRanks = 2;
    comm->rank = 0;
    comm->cudaDev = 0;
    comm->localRanks = 2;
    comm->localRank = 0;

    rankToNode.assign({0, 0});
    comm->rankToNode = rankToNode.data();

    localRankToRank.assign({0, 1});
    comm->localRankToRank = localRankToRank.data();

    peers.assign(comm->nRanks, ncclPeerInfo{});
    peers[0].totalGlobalMem = 1u << 20;
    peers[1].totalGlobalMem = 4u << 20;
    comm->peerInfo = peers.data();
  }

  void TearDown() override {
    // lsaTeamRankList points into lsaDomainRankList, which owns the allocation.
    free(comm->devrState.lsaDomainRankList);
    ResetDevRuntimeMicroFakes();
  }
};

// Branch: bigSize != 0 means a previous call already ran, so this one is a
// no-op. lsaTeamSize stays as set rather than being recomputed from the topology.
TEST_F(DevrInitOnceTest, AlreadyInitialised_ReturnsWithoutTouchingState) {
  comm->devrState.bigSize = 1 << 20;
  comm->devrState.lsaTeamSize = 99;

  EXPECT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.lsaTeamSize, 99);
  EXPECT_EQ(comm->devrState.lsaTeamRankList, nullptr);
  EXPECT_EQ(comm->devrState.lsaDomainRankList, nullptr);
}

// Both counted/uncounted UC LE slots must start invalid, or the counted one looks already created.
TEST_F(DevrInitOnceTest, BothCftLeSlotsStartInvalid) {
  comm->symmetricSupport = 1;
  comm->devrState.le[0].baseId = comm->devrState.le[1].baseId = 12345;  // stale, must be overwritten

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.le[0].baseId, NCCL_LE_ID_INVALID);
  EXPECT_EQ(comm->devrState.le[1].baseId, NCCL_LE_ID_INVALID);
}

// Branch: symmetric path with WIN_STRIDE unset (-1). bigSize comes from the
// largest peer's memory, rounded up to a 4GB multiple.
TEST_F(DevrInitOnceTest, SymmetricDefaultStride_SizesFromLargestPeer) {
  comm->symmetricSupport = 1;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.granularity, 4096u);
  EXPECT_EQ(comm->devrState.bigSize, size_t(1) << 32);  // 4MB aligned up to 4GB
  EXPECT_EQ(comm->devrState.lsaTeamSize, 2);
  EXPECT_EQ(comm->devrState.nLsaTeams, 1);
}

// Branch: WIN_STRIDE set positive, so bigSize > 0 and the peer-scan is skipped
// -- the configured stride is used instead of the largest peer's memory.
TEST_F(DevrInitOnceTest, SymmetricExplicitStride_UsesConfiguredValue) {
  comm->symmetricSupport = 1;
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "WIN_STRIDE" ? (int64_t(1) << 33) : deftVal;
  });

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.bigSize, size_t(1) << 33);  // already 4GB-aligned
}

// Branch: WIN_STRIDE below -1 is non-positive too, so bigSize comes from the largest peer.
TEST_F(DevrInitOnceTest, SymmetricNegativeStride_SizesFromLargestPeer) {
  comm->symmetricSupport = 1;
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "WIN_STRIDE" ? -2 : deftVal;
  });

  peers[1].totalGlobalMem = size_t(5) << 30;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.bigSize, size_t(1) << 33);  // 5GB aligned up to 8GB
}

// Branch: WIN_STRIDE of 0 is non-positive, so bigSize comes from the largest peer, not a 0-byte stride.
TEST_F(DevrInitOnceTest, SymmetricZeroStride_SizesFromLargestPeer) {
  comm->symmetricSupport = 1;
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "WIN_STRIDE" ? 0 : deftVal;
  });

  peers[1].totalGlobalMem = size_t(5) << 30;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.bigSize, size_t(1) << 33);  // 5GB aligned up to 8GB
}

// Branch: the granularity query fails, so CUCHECKGOTO unwinds via
// fail_lsaRankList and the error propagates.
TEST_F(DevrInitOnceTest, GranularityQueryFails_ReturnsError) {
  comm->symmetricSupport = 1;
  ScopedHook granularity(g_hipMemGetAllocationGranularity,
                         [](size_t*, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) {
                           return hipErrorInvalidValue;
                         });

  EXPECT_NE(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(granularity.calls, 1);
  // fail_lsaRankList frees the domain list (which the team list points into) and clears it.
  EXPECT_EQ(comm->devrState.lsaDomainRankList, nullptr);
  comm->devrState.lsaTeamRankList = nullptr;  // dangling into the freed domain list
}

// Branch: proxy-only. bigSize is just an initialised marker, and the LSA team
// is rebuilt from the node-local ranks rather than the gcd-derived team.
TEST_F(DevrInitOnceTest, ProxyOnly_RebuildsTeamFromLocalRanks) {
  comm->symmetricSupport = 0;
  comm->localRanks = 2;
  comm->localRank = 1;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.bigSize, 1u);
  EXPECT_EQ(comm->devrState.lsaTeamSize, comm->localRanks);
  EXPECT_EQ(comm->devrState.lsaTeamSelf, comm->localRank);
  ASSERT_NE(comm->devrState.lsaTeamRankList, nullptr);
  EXPECT_EQ(comm->devrState.lsaTeamRankList[0], 0);
  EXPECT_EQ(comm->devrState.lsaTeamRankList[1], 1);
}

// Proxy-only under MNNVL (AMD scale-up fabric with HIP_FABRIC_API): the domain starts as the fabric clique, which
// spans nodes, and is narrowed back to the node-local ranks so the CE/IPC team never covers a remote rank.
TEST_F(DevrInitOnceTest, ProxyOnly_MnnvlNarrowsTheCliqueToTheLocalRanks) {
  comm->symmetricSupport = 0;
  comm->MNNVL = 1;
  comm->nRanks = 4;
  comm->rank = 3;
  comm->localRanks = 2;
  comm->localRank = 1;
  rankToNode.assign({0, 0, 1, 1});
  comm->rankToNode = rankToNode.data();
  localRankToRank.assign({2, 3});
  comm->localRankToRank = localRankToRank.data();
  int cliqueRanks[] = {0, 1, 2, 3};
  comm->clique.ranks = cliqueRanks;
  comm->clique.size = 4;
  comm->cliqueRank = 3;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(devr->lsaDomainSize, 2);
  EXPECT_EQ(devr->lsaDomainSelf, 1);
  EXPECT_EQ(devr->lsaTeamSize, 2);
  EXPECT_EQ(devr->lsaTeamSelf, 1);
  EXPECT_EQ(devr->nLsaTeams, 2);
  ASSERT_NE(devr->lsaTeamRankList, nullptr);
  EXPECT_EQ(devr->lsaTeamRankList, devr->lsaDomainRankList);  // still the single allocation TearDown frees
  EXPECT_EQ(std::vector<int>(devr->lsaTeamRankList, devr->lsaTeamRankList + 2), (std::vector<int>{2, 3}));
}


// 2.32.6 initLsaDomainData: the LSA domain is the node-local ranks normally, the MNNVL clique when MNNVL is active,
// and every rank sharing this rank's NVLink fabric clusterUuid under cross-clique P2P. The list is always an owned
// copy. (src/diagnostics/p2p.cc now takes its P2P rank set from here, so this is also that set's derivation.)
TEST_F(DevrInitOnceTest, LsaDomain_MnnvlUsesCopyOfCliqueRanks) {
  comm->symmetricSupport = 1;
  comm->MNNVL = 1;
  int cliqueRanks[] = {1, 0};
  comm->clique.ranks = cliqueRanks;
  comm->clique.size = 2;
  comm->cliqueRank = 1;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  ASSERT_NE(devr->lsaDomainRankList, nullptr);
  EXPECT_NE(devr->lsaDomainRankList, cliqueRanks);
  EXPECT_EQ(std::vector<int>(devr->lsaDomainRankList, devr->lsaDomainRankList + 2), (std::vector<int>{1, 0}));
  EXPECT_EQ(devr->lsaDomainSelf, 1);
  EXPECT_EQ(devr->lsaDomainSize, 2);
}

TEST_F(DevrInitOnceTest, LsaDomain_CrossCliqueCollectsSameClusterUuidInRankOrder) {
  comm->symmetricSupport = 1;
  comm->p2pCrossClique = true;
  comm->MNNVL = 1;  // cross-clique takes precedence over the clique
  comm->nRanks = 6;
  comm->rank = 5;
  comm->nvlDomainSize = 3;
  // Three two-rank nodes, so the gcd LSA team is 2 (nvlDomainSize != nRanks keeps the gcd path).
  rankToNode.assign({0, 0, 1, 1, 2, 2});
  comm->rankToNode = rankToNode.data();
  peers.assign(comm->nRanks, ncclPeerInfo{});
  const uint8_t tags[] = {7, 9, 7, 9, 7, 9};
  for (int r = 0; r < comm->nRanks; r++) {
    peers[r].totalGlobalMem = 1u << 20;
    peers[r].fabricInfo.clusterUuid[15] = tags[r];
  }
  comm->peerInfo = peers.data();

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  ASSERT_NE(devr->lsaDomainRankList, nullptr);
  EXPECT_EQ(std::vector<int>(devr->lsaDomainRankList, devr->lsaDomainRankList + 3), (std::vector<int>{1, 3, 5}));
  EXPECT_EQ(devr->lsaDomainSelf, 2);
  EXPECT_EQ(devr->lsaDomainSize, 3);
  EXPECT_EQ(devr->lsaTeamSize, 2);
  EXPECT_EQ(devr->lsaTeamSelf, 1);
  EXPECT_EQ(devr->lsaTeamRankList, devr->lsaDomainRankList + 1);  // domain slot of team rank 0
}

// Cross-clique with the whole comm in one NVLink domain extends the LSA team to every rank.
TEST_F(DevrInitOnceTest, LsaDomain_CrossCliqueSingleDomainExtendsTeamToAllRanks) {
  comm->symmetricSupport = 1;
  comm->p2pCrossClique = true;
  comm->nRanks = 2;
  comm->rank = 1;
  comm->nvlDomainSize = 2;
  rankToNode.assign({0, 1});  // two nodes: the gcd path alone would give a team of 1
  comm->rankToNode = rankToNode.data();

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(std::vector<int>(devr->lsaDomainRankList, devr->lsaDomainRankList + 2), (std::vector<int>{0, 1}));
  EXPECT_EQ(devr->lsaDomainSelf, 1);
  EXPECT_EQ(devr->lsaTeamSize, 2);
  EXPECT_EQ(devr->nLsaTeams, 1);
}

// Neither MNNVL nor cross-clique: the domain is an owned copy of the node-local ranks, self = localRank.
TEST_F(DevrInitOnceTest, LsaDomain_LocalRanksUsesCopyOfLocalRankToRank) {
  comm->symmetricSupport = 1;
  comm->rank = 1;
  comm->localRank = 1;

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  ASSERT_NE(devr->lsaDomainRankList, nullptr);
  EXPECT_NE(devr->lsaDomainRankList, localRankToRank.data());
  EXPECT_EQ(std::vector<int>(devr->lsaDomainRankList, devr->lsaDomainRankList + 2), (std::vector<int>{0, 1}));
  EXPECT_EQ(devr->lsaDomainSelf, 1);
  EXPECT_EQ(devr->lsaDomainSize, 2);
}

// Interleaved nodes (rank r on node r % 2): the gcd LSA team is 1 rank, but the domain still covers both local ranks.
TEST_F(DevrInitOnceTest, LsaDomain_InterleavedNodesDomainIsLocalRanksNotLsaTeam) {
  comm->symmetricSupport = 1;
  comm->nRanks = 4;
  comm->rank = 2;
  comm->localRanks = 2;
  comm->localRank = 1;
  rankToNode.assign({0, 1, 0, 1});
  comm->rankToNode = rankToNode.data();
  localRankToRank.assign({0, 2});
  comm->localRankToRank = localRankToRank.data();
  peers.assign(comm->nRanks, ncclPeerInfo{});
  for (auto& p : peers) p.totalGlobalMem = 1u << 20;
  comm->peerInfo = peers.data();

  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(devr->lsaTeamSize, 1);
  EXPECT_EQ(devr->lsaTeamSelf, 0);
  ASSERT_EQ(devr->lsaDomainSize, 2);
  EXPECT_EQ(devr->lsaDomainSelf, 1);
  ASSERT_NE(devr->lsaDomainRankList, nullptr);
  EXPECT_EQ(std::vector<int>(devr->lsaDomainRankList, devr->lsaDomainRankList + 2), (std::vector<int>{0, 2}));
  EXPECT_EQ(devr->lsaTeamRankList, devr->lsaDomainRankList + 1);
}

// The cross-clique domain list's ncclCalloc fails: the error propagates and init is not marked done.
TEST_F(DevrInitOnceTest, LsaDomain_CrossCliqueCallocFailurePropagates) {
  comm->symmetricSupport = 1;
  comm->p2pCrossClique = true;
  comm->nvlDomainSize = 2;
  ScopedCallocFailure callocFail;  // the domain list is the first ncclCalloc

  EXPECT_EQ(ncclDevrInitOnce(comm), ncclSystemError);
  EXPECT_EQ(comm->devrState.lsaDomainRankList, nullptr);
  EXPECT_EQ(comm->devrState.bigSize, 0u);
}

// ---------------------------------------------------------------------------
// ncclDevrFinalize tears down everything ncclDevrInitOnce built: the reg-task
// queue, any windows still registered, the team and window tables, leftover
// memory records, and finally the flat VA reservation.
//
// These tests drive the real init/finalize lifecycle so the state stays
// self-consistent, rather than hand-building a half-initialised devrState.
class DevrFinalizeTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  std::unique_ptr<ncclPeerInfo> peerStorage;
  ncclComm* comm = nullptr;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();
    comm = commStorage.get();

    comm->nRanks = 1;
    comm->rank = 0;
    comm->cudaDev = 0;
    comm->localRanks = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);
    comm->symmetricSupport = 1;  // required to reach the AICOMRCCL-835 drain block
    comm->globalRmaProxySupport = false;
    comm->config.numRmaCtx = 0;

    // ncclDevrInitOnce (with WIN_STRIDE unset) sizes bigSize from peerInfo.
    peerStorage = std::make_unique<ncclPeerInfo>();
    peerStorage->totalGlobalMem = 1 << 20;
    comm->peerInfo = peerStorage.get();

    localRankToRank.assign({0});  // proxy-only init rebuilds the team from this
    comm->localRankToRank = localRankToRank.data();
  }

  std::vector<int> localRankToRank;

  // The only fixture here that installs hooks without a reset otherwise:
  // ProxyOnlyDrainFails_StillReleasesRegistrationAndEmptiesWindowList leaves a non-freeing
  // g_devrShadowPoolFree behind, which is exactly the case the shadow-pool
  // liveness reset exists to clean up.
  void TearDown() override { ResetDevRuntimeMicroFakes(); }
};

// Branch: bigSize == 0 means init never ran, so there is nothing to tear down.
TEST_F(DevrFinalizeTest, NotInitialised_ReturnsImmediately) {
  ASSERT_EQ(comm->devrState.bigSize, 0u);
  EXPECT_EQ(ncclDevrFinalize(comm), ncclSuccess);
}

// The clean lifecycle: init then finalize with nothing left registered. Pairs
// with the leftover case below, which is the same path with work to drain.
TEST_F(DevrFinalizeTest, NoLeftovers_CompletesCleanly) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ASSERT_EQ(comm->devrState.memHead, nullptr);

  EXPECT_EQ(ncclDevrFinalize(comm), ncclSuccess);
}

// Branch: the reg-task drain loop. Tasks are malloc'd because finalize frees
// each one it dequeues.
TEST_F(DevrFinalizeTest, DrainsRegTaskQueue) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  for (int i = 0; i < 2; i++) {
    auto* task = static_cast<ncclDevrRegTask*>(calloc(1, sizeof(ncclDevrRegTask)));
    ASSERT_NE(task, nullptr);
    ncclIntruQueueEnqueue(&comm->devrState.regTaskQueue, task);
  }
  ASSERT_FALSE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));

  EXPECT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
}

// Branch: proxy-only teardown. Non-sym windows are drained through
// windowDeregisterNonSym rather than symWindowDestroy, and the whole symmetric
// block -- teams, window table, memory drain, VA free -- is skipped.
TEST_F(DevrFinalizeTest, ProxyOnly_SkipsSymmetricTeardown) {
  comm->symmetricSupport = 0;
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ASSERT_EQ(comm->devrState.bigSize, 1u);

  EXPECT_EQ(ncclDevrFinalize(comm), ncclSuccess);
}

// Branch: every stream call fails. All are wrapped in CUDACHECKIGNORE or
// CUDASUCCESS, so teardown must still complete and still report success --
// finalize runs on the abort path, where giving up would leak.
//
// The success assertion pins that documented contract, not the state of the
// stream: ncclDevrFinalize declares `cudaStream_t stream` uninitialised
// and its create is CUDACHECKIGNORE'd, so when the create fails the six later
// uses pass an indeterminate handle to the driver. See AICOMRCCL-2180
// finding 16. Nothing here dereferences it because every stream call is hooked.
TEST_F(DevrFinalizeTest, StreamCallsFail_StillCompletes) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ScopedHook create(g_hipStreamCreateWithFlags,
                    [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
  ScopedHook sync(g_hipStreamSynchronize, [](hipStream_t) { return hipErrorInvalidValue; });
  ScopedHook destroy(g_hipStreamDestroy, [](hipStream_t) { return hipErrorInvalidValue; });
  ScopedHook capture(g_hipThreadExchangeStreamCaptureMode,
                     [](hipStreamCaptureMode*) { return hipErrorInvalidValue; });

  EXPECT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_GT(create.calls, 0);
  // Twice: ncclDevrFinalize swaps the capture mode in on entry and restores it on exit
  // (:295). The restore was added by the graph-capture hang fix (#9334); a
  // count of 1 here would mean finalize left the caller's capture mode
  // clobbered.
  EXPECT_EQ(capture.calls, 2);
}

// Branch: stream creation succeeds but synchronize and destroy fail, so the
// CUDASUCCESS guards are entered and their inner ignores taken.
TEST_F(DevrFinalizeTest, StreamTeardownFails_StillCompletes) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);
  ScopedHook sync(g_hipStreamSynchronize, [](hipStream_t) { return hipErrorInvalidValue; });
  ScopedHook destroy(g_hipStreamDestroy, [](hipStream_t) { return hipErrorInvalidValue; });

  EXPECT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_GT(sync.calls, 0);
  EXPECT_GT(destroy.calls, 0);
}

// Branch: windows still registered at finalize are drained through
// symWindowDestroy, which also releases the window table behind them. Deferred
// until symWindowCreate/Destroy had tests of their own, so reaching this loop
// no longer exercises untested code.
TEST_F(DevrFinalizeTest, DrainsRemainingWindows) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);

  auto handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  void* addr = reinterpret_cast<void*>(0x100000);
  ncclDevrMemory* mem = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &handle, 1, addr, 4096, 0, &mem, false), ncclSuccess);
  ncclWindow_vidmem* winDev = nullptr;
  ASSERT_EQ(symWindowCreate(comm, mem, 0, addr, 4096, 0, nullptr, &winDev, nullptr, nullptr), ncclSuccess);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  ASSERT_NE(comm->devrState.windowTable, nullptr);

  ASSERT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// The drain is a loop, so more than one window must come out -- a version that
// destroyed only the head would leave the rest mapped.
TEST_F(DevrFinalizeTest, DrainsEveryRemainingWindow) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);

  auto handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  for (int i = 0; i < 3; i++) {
    void* addr = reinterpret_cast<void*>(0x100000 + i * 0x1000);
    ncclDevrMemory* mem = nullptr;
    ASSERT_EQ(symMemoryObtain(comm, &handle, 1, addr, 4096, 0, &mem, false), ncclSuccess);
    ASSERT_EQ(symWindowCreate(comm, mem, 0, addr, 4096, 0, nullptr, nullptr, nullptr, nullptr), ncclSuccess);
  }
  ASSERT_EQ(comm->devrState.winSortedCount, 3);

  ASSERT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Branch: the proxy-only drain. Non-sym windows are not backed by the
// symmetric VMM machinery, so finalize unwinds them through
// windowDeregisterNonSym instead of symWindowDestroy. Deferred until that
// function had tests of its own.
TEST_F(DevrFinalizeTest, ProxyOnly_DrainsNonSymWindows) {
  comm->symmetricSupport = 0;
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);

  ncclWindow_t out = nullptr;
  ASSERT_EQ(windowRegisterNonSym(comm, reinterpret_cast<void*>(0x100000), 4096, 0, nullptr, &out), ncclSuccess);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);

  ASSERT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// The drain must make progress even when a deregister stage fails. Finalize
// passes forceCleanup, so after the failed shadow-pool free the remaining
// stages still run: the local registration is released and the entry removed.
// Without forceCleanup, finalize's own guard would still empty the list, but
// ncclCommDeregister would never be reached.
TEST_F(DevrFinalizeTest, ProxyOnlyDrainFails_StillReleasesRegistrationAndEmptiesWindowList) {
  comm->symmetricSupport = 0;
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);

  ncclWindow_t out = nullptr;
  ASSERT_EQ(windowRegisterNonSym(comm, reinterpret_cast<void*>(0x100000), 4096, 0, nullptr, &out), ncclSuccess);
  ScopedHook poolFree(g_devrShadowPoolFree,
                      [](ncclShadowPool*, void*, hipStream_t) { return ncclSystemError; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ASSERT_EQ(ncclDevrFinalize(comm), ncclSuccess);
  EXPECT_EQ(poolFree.calls, 1);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// AICOMRCCL-835: a Device-API consumer can create a symmetric-window resource
// (leaving an ncclDevrMemory on memHead) without a matching destroy. Finalize
// must drain those before freeing the flat VA reservation, or every per-rank
// cuMemMap slice is still live when cuMemAddressFree runs.
TEST_F(DevrFinalizeTest, DrainsLeftoverMemory) {
  ASSERT_EQ(ncclDevrInitOnce(comm), ncclSuccess);

  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  void* userAddr = reinterpret_cast<void*>(0x100000);
  struct ncclDevrMemory* mem = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, userAddr, /*size=*/4096, /*winFlags=*/0, &mem),
            ncclSuccess);
  ASSERT_EQ(comm->devrState.memHead, mem);

  ASSERT_EQ(ncclDevrFinalize(comm), ncclSuccess);

  EXPECT_EQ(comm->devrState.memHead, nullptr);
}


// ---------------------------------------------------------------------------
// symMemorySetAccessForVASegment fills a device access descriptor and hands it
// to cuMemSetAccess. The only branch is the CUCHECK on that call.

class SymMemorySetAccessTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  symLsaMessage msg{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->cudaDev = 3;
    msg.segmentSize = 4096;
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }
};

// Branch: cuMemSetAccess succeeds. Also pins the descriptor the caller builds,
// which is otherwise invisible from the return value alone.
TEST_F(SymMemorySetAccessTest, Succeeds_RequestsReadWriteForOwnDevice) {
  hipMemAccessDesc seen{};
  size_t seenSize = 0;
  ScopedHook setAccess(g_hipMemSetAccess,
                       [&](void*, size_t size, const hipMemAccessDesc* desc, size_t count) {
                         if (desc && count == 1) seen = *desc;
                         seenSize = size;
                         return hipSuccess;
                       });

  EXPECT_EQ(symMemorySetAccessForVASegment(comm, &msg, reinterpret_cast<hipDeviceptr_t>(0x1000)), ncclSuccess);
  EXPECT_EQ(setAccess.calls, 1);
  EXPECT_EQ(seenSize, msg.segmentSize);
  EXPECT_EQ(seen.location.type, hipMemLocationTypeDevice);
  EXPECT_EQ(seen.location.id, comm->cudaDev);
  EXPECT_EQ(seen.flags, hipMemAccessFlagsProtReadWrite);
}

// Branch: cuMemSetAccess fails, so CUCHECK returns instead of ncclSuccess.
TEST_F(SymMemorySetAccessTest, SetAccessFails_ReturnsError) {
  ScopedHook setAccess(g_hipMemSetAccess,
                       [](void*, size_t, const hipMemAccessDesc*, size_t) { return hipErrorInvalidValue; });

  EXPECT_NE(symMemorySetAccessForVASegment(comm, &msg, reinterpret_cast<hipDeviceptr_t>(0x1000)), ncclSuccess);
  EXPECT_EQ(setAccess.calls, 1);
}


// ---------------------------------------------------------------------------
// symMemoryDescribeSegmentHandle records a segment's location type, size and
// handle type in the outgoing message, passing POSIX-FD handles through as-is.
// symMemoryExportSegmentHandle adds the export of any other handle type to a
// shareable handle.
//
// ncclCuMemHandleType is a stub global fixed to POSIX-FD; the fixture saves and
// restores it so the export branch can be reached without leaking the change.

class SymMemoryExportSegmentHandleTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  symLsaMessage msg{};
  hipMemAllocationHandleType savedHandleType = ncclCuMemHandleType;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
  }
  void TearDown() override {
    ncclCuMemHandleType = savedHandleType;
    ResetDevRuntimeMicroFakes();
  }
};

// dev_runtime.cc only ever asks whether ncclCuMemHandleType is the POSIX-FD
// one (:329, :347); every other value takes the same shareable-handle
// export/import branch, and the specific value is never inspected. So the
// tests below that want that branch use any portable non-POSIX enumerator
// rather than hipMemHandleTypeFabric, which only exists where the HIP runtime
// exposes the fabric API -- the host-test CI image is ROCm 7.2, which does
// not, and 0x8 is outside that runtime's enum range so it is not even
// constant-expressible there. hipMemHandleTypeNone is in the same enum and
// present in every ROCm version.
static constexpr hipMemAllocationHandleType kMemHandleTypeNonPosix = hipMemHandleTypeNone;

// Branch: POSIX-FD handles need no export, so the handle is stored directly.
TEST_F(SymMemoryExportSegmentHandleTest, PosixFd_StoresHandleWithoutExporting) {
  ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;
  ScopedHook exportHandle(g_hipMemExportToShareableHandle,
                          [](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                             unsigned long long) { return hipSuccess; });
  auto handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x42);

  EXPECT_EQ(symMemoryExportSegmentHandle(comm, &msg, handle, 8192), ncclSuccess);
  EXPECT_EQ(exportHandle.calls, 0);
  EXPECT_EQ(msg.memHandle, handle);
  EXPECT_EQ(msg.segmentSize, 8192u);
  EXPECT_EQ(msg.type, hipMemLocationTypeDevice);  // from the properties fake
}

// Branch: any other handle type takes the shareable-handle export path.
TEST_F(SymMemoryExportSegmentHandleTest, NonPosixHandle_ExportsShareableHandle) {
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook exportHandle(g_hipMemExportToShareableHandle,
                          [](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                             unsigned long long) { return hipSuccess; });

  EXPECT_EQ(symMemoryExportSegmentHandle(comm, &msg, {}, 4096), ncclSuccess);
  EXPECT_EQ(exportHandle.calls, 1);
  EXPECT_EQ(msg.segmentSize, 4096u);
}

// Describing a segment (the GIN-only exchange) never exports a shareable handle, so an export that would fail
// cannot fail it; the message still carries what the owner-fd logic reads.
TEST_F(SymMemoryExportSegmentHandleTest, Describe_NonPosixHandle_NeverExports) {
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook exportHandle(g_hipMemExportToShareableHandle,
                          [](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                             unsigned long long) { return hipErrorInvalidValue; });

  EXPECT_EQ(symMemoryDescribeSegmentHandle(&msg, {}, 4096), ncclSuccess);
  EXPECT_EQ(exportHandle.calls, 0) << "no handle leaves this rank";
  EXPECT_EQ(msg.segmentSize, 4096u);
  EXPECT_EQ(msg.handleType, kMemHandleTypeNonPosix);
}

// A POSIX segment's description carries the handle a peer's proxy exports when it fetches the owner fd.
TEST_F(SymMemoryExportSegmentHandleTest, Describe_PosixHandle_CarriesTheHandleForTheProxy) {
  ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;
  const hipMemGenericAllocationHandle_t handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1234);

  EXPECT_EQ(symMemoryDescribeSegmentHandle(&msg, handle, 4096), ncclSuccess);
  EXPECT_EQ(msg.handleType, hipMemHandleTypePosixFileDescriptor);
  EXPECT_EQ(msg.memHandle, handle);
}

// Branch: an allocation created without the comm's type (host VMM under MNNVL) is shared with the POSIX type it
// has, so the handle is stored for the proxy instead of exported as the comm's type.
TEST_F(SymMemoryExportSegmentHandleTest, AllocationWithoutTheCommType_SharesItsOwnPosixType) {
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     *prop = hipMemAllocationProp{};
                     prop->requestedHandleTypes = hipMemHandleTypePosixFileDescriptor;
                     return hipSuccess;
                   });
  ScopedHook exportHandle(g_hipMemExportToShareableHandle,
                          [](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                             unsigned long long) { return hipSuccess; });
  auto handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x42);

  EXPECT_EQ(symMemoryExportSegmentHandle(comm, &msg, handle, 4096), ncclSuccess);
  EXPECT_EQ(exportHandle.calls, 0);
  EXPECT_EQ(msg.handleType, hipMemHandleTypePosixFileDescriptor);
  EXPECT_EQ(msg.memHandle, handle);
}

// An allocation with both FABRIC and POSIX is shared with the comm's type, not the first type it lists.
TEST_F(SymMemoryExportSegmentHandleTest, AllocationWithBothTypes_PrefersTheCommType) {
  ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     *prop = hipMemAllocationProp{};
                     prop->requestedHandleTypes = static_cast<hipMemAllocationHandleType>(
                         static_cast<unsigned>(kFabricHandle) | hipMemHandleTypePosixFileDescriptor);
                     return hipSuccess;
                   });
  const hipMemGenericAllocationHandle_t handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x42);

  EXPECT_EQ(symMemoryDescribeSegmentHandle(&msg, handle, 4096), ncclSuccess);
  EXPECT_EQ(msg.handleType, hipMemHandleTypePosixFileDescriptor);
  EXPECT_EQ(msg.memHandle, handle);
}

// A FABRIC-only allocation on a POSIX comm is shared as FABRIC, the type it has.
TEST_F(SymMemoryExportSegmentHandleTest, FabricOnlyAllocationOnPosixComm_SharesFabric) {
  ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     *prop = hipMemAllocationProp{};
                     prop->requestedHandleTypes = kFabricHandle;
                     return hipSuccess;
                   });

  EXPECT_EQ(symMemoryDescribeSegmentHandle(&msg, {}, 4096), ncclSuccess);
  EXPECT_EQ(msg.handleType, kFabricHandle);
}

// Branch: the export fails, so the second CUCHECKGOTO propagates the error.
TEST_F(SymMemoryExportSegmentHandleTest, ExportFails_ReturnsError) {
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook exportHandle(g_hipMemExportToShareableHandle,
                          [](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                             unsigned long long) { return hipErrorInvalidValue; });

  EXPECT_NE(symMemoryExportSegmentHandle(comm, &msg, {}, 4096), ncclSuccess);
  EXPECT_EQ(exportHandle.calls, 1);
}

// Branch: the properties fetch fails, so the first CUCHECKGOTO returns before
// the message is touched.
TEST_F(SymMemoryExportSegmentHandleTest, PropertiesFail_ReturnsErrorWithoutWritingMessage) {
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp*, hipMemGenericAllocationHandle_t) { return hipErrorInvalidValue; });

  EXPECT_NE(symMemoryExportSegmentHandle(comm, &msg, {}, 4096), ncclSuccess);
  EXPECT_EQ(props.calls, 1);
  EXPECT_EQ(msg.segmentSize, 0u);  // untouched
}


// ---------------------------------------------------------------------------
// symMemoryImportAndMapSegmentHandle makes one peer segment addressable. It
// picks a handle three ways -- reuse the local one, import an fd fetched from
// the proxy, or import a fabric handle -- then maps it, grants access, and
// releases the imported handle. Everything after the pick is shared, so the
// reuseLocal flag decides both the first branch and the last.

class SymImportAndMapSegmentTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  symLsaMessage msg{};
  std::vector<int> lsaRankList;
  std::vector<ncclPeerInfo> peers;
  hipMemAllocationHandleType savedHandleType = ncclCuMemHandleType;

  // reinterpret_cast is not a constant expression, so these are plain members.
  const hipDeviceptr_t kAddr = reinterpret_cast<hipDeviceptr_t>(0x100000);
  const hipMemGenericAllocationHandle_t kLocal = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    lsaRankList.assign({0, 1});
    comm->devrState.lsaDomainRankList = lsaRankList.data();
    peers.assign(2, ncclPeerInfo{});  // same hostHash: both ranks on one host
    comm->peerInfo = peers.data();
    msg.segmentSize = 4096;
  }
  // The importer follows the exporter's per-segment type in the message.
  void UseHandleType(hipMemAllocationHandleType type) {
    ncclCuMemHandleType = type;
    msg.handleType = type;
  }
  void TearDown() override {
    comm->devrState.lsaDomainRankList = nullptr;  // borrowed from lsaRankList, not malloc'd
    ncclCuMemHandleType = savedHandleType;
    ResetDevRuntimeMicroFakes();
  }
};

// Branch: reuseLocal skips both the import and the matching release -- the
// handle is the caller's, so releasing it would drop a reference it still owns.
TEST_F(SymImportAndMapSegmentTest, ReuseLocal_MapsWithoutImportingOrReleasing) {
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) { return hipSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  hipMemGenericAllocationHandle_t mapped{};
  ScopedHook map(g_hipMemMap,
                 [&](void*, size_t, size_t, hipMemGenericAllocationHandle_t h, unsigned long long) {
                   mapped = h;
                   return hipSuccess;
                 });

  EXPECT_EQ(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, kLocal, /*reuseLocal=*/true), ncclSuccess);
  EXPECT_EQ(import.calls, 0);
  EXPECT_EQ(release.calls, 0);
  EXPECT_EQ(map.calls, 1);
  EXPECT_EQ(mapped, kLocal);
}

// Branch: POSIX-FD import. The fd comes from the proxy and is closed after the
// import, so the descriptor must be real for the SYSCHECK on close() to pass.
TEST_F(SymImportAndMapSegmentTest, PosixFd_ImportsThenReleases) {
  UseHandleType(hipMemHandleTypePosixFileDescriptor);
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, [](ncclComm*, int, void*, int* fd) {
    *fd = open("/dev/null", O_RDONLY);
    return *fd < 0 ? ncclSystemError : ncclSuccess;
  });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  EXPECT_EQ(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(release.calls, 1);
}

// Branch: the importer follows the exporter's per-segment type, so a POSIX segment in a non-POSIX comm still goes
// through the proxy and imports as a POSIX fd.
TEST_F(SymImportAndMapSegmentTest, PosixSegmentInNonPosixComm_ImportsThroughProxy) {
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  msg.handleType = hipMemHandleTypePosixFileDescriptor;
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, [](ncclComm*, int, void*, int* fd) {
    *fd = open("/dev/null", O_RDONLY);
    return *fd < 0 ? ncclSystemError : ncclSuccess;
  });
  hipMemAllocationHandleType importedAs = kMemHandleTypeNonPosix;
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [&](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType type) {
                      importedAs = type;
                      return hipSuccess;
                    });

  EXPECT_EQ(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(importedAs, hipMemHandleTypePosixFileDescriptor);
}

// Branch: any other handle type imports the fabric handle directly, with no
// proxy round trip.
TEST_F(SymImportAndMapSegmentTest, NonPosixHandle_ImportsWithoutProxy) {
  UseHandleType(kMemHandleTypeNonPosix);
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking,
                   [](ncclComm*, int, void*, int*) { return ncclSuccess; });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t* h, void*, hipMemAllocationHandleType) {
                      if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
                      return hipSuccess;
                    });

  EXPECT_EQ(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(import.calls, 1);
}

// Branch: the proxy cannot supply an fd, so the import never runs.
TEST_F(SymImportAndMapSegmentTest, ProxyFdFails_ReturnsErrorWithoutImporting) {
  UseHandleType(hipMemHandleTypePosixFileDescriptor);
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking,
                   [](ncclComm*, int, void*, int*) { return ncclSystemError; });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) { return hipSuccess; });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(import.calls, 0);
}

// Branch: the import itself fails.
TEST_F(SymImportAndMapSegmentTest, ImportFails_ReturnsErrorWithoutMapping) {
  UseHandleType(kMemHandleTypeNonPosix);
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) {
                      return hipErrorInvalidValue;
                    });
  ScopedHook map(g_hipMemMap,
                 [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) { return hipSuccess; });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(map.calls, 0);
}

// Branch: import failure on the POSIX-FD path, which is a separate CUCHECKGOTO
// from the fabric one above.
//
// The descriptor is owned by the test rather than by DefaultProxyClientGetFdBlocking
// so the leak below is contained: symMemoryImportAndMapSegmentHandle's POSIX-FD
// arm jumps to fail on import
// failure, skipping the close(fd) at :362, so the fd is still open when this
// returns -- one leaked descriptor per failed import. EXPECT_EQ(fcntl(fd,
// F_GETFD), -1) is the assertion that belongs here and fails today; see
// AICOMRCCL-2180 finding 14. Pinning the current state instead would lock the
// leak in, so the test just cleans up after it.
TEST_F(SymImportAndMapSegmentTest, PosixFdImportFails_ReturnsError) {
  UseHandleType(hipMemHandleTypePosixFileDescriptor);
  int handedOut = -1;
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, [&](ncclComm*, int, void*, int* fd) {
    handedOut = open("/dev/null", O_RDONLY);
    if (fd) *fd = handedOut;
    return handedOut >= 0 ? ncclSuccess : ncclSystemError;
  });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) {
                      return hipErrorInvalidValue;
                    });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(import.calls, 1);

  ASSERT_GE(handedOut, 0);
  if (fcntl(handedOut, F_GETFD) != -1) close(handedOut);  // no double close if the leak is ever fixed
}

// Branch: the SYSCHECK on close(). A stale descriptor from the proxy fails with
// EBADF, which the import path treats as fatal rather than ignoring.
TEST_F(SymImportAndMapSegmentTest, CloseFdFails_ReturnsError) {
  UseHandleType(hipMemHandleTypePosixFileDescriptor);
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, [](ncclComm*, int, void*, int* fd) {
    if (fd) *fd = 999999;  // never a live descriptor in this process
    return ncclSuccess;
  });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(proxy.calls, 1);
}

// Branch: the mapping fails, so access is never granted.
TEST_F(SymImportAndMapSegmentTest, MapFails_ReturnsErrorWithoutSettingAccess) {
  ScopedHook map(g_hipMemMap, [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
    return hipErrorInvalidValue;
  });
  ScopedHook setAccess(g_hipMemSetAccess,
                       [](void*, size_t, const hipMemAccessDesc*, size_t) { return hipSuccess; });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, kLocal, /*reuseLocal=*/true), ncclSuccess);
  EXPECT_EQ(setAccess.calls, 0);
}

// Branch: granting access fails, propagated through the NCCLCHECKGOTO.
TEST_F(SymImportAndMapSegmentTest, SetAccessFails_ReturnsError) {
  ScopedHook setAccess(g_hipMemSetAccess,
                       [](void*, size_t, const hipMemAccessDesc*, size_t) { return hipErrorInvalidValue; });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, kLocal, /*reuseLocal=*/true), ncclSuccess);
  EXPECT_EQ(setAccess.calls, 1);
}

// Branch: the release of an imported handle fails.
TEST_F(SymImportAndMapSegmentTest, ReleaseFails_ReturnsError) {
  UseHandleType(kMemHandleTypeNonPosix);
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipErrorInvalidValue; });

  EXPECT_NE(symMemoryImportAndMapSegmentHandle(comm, 1, kAddr, &msg, {}, /*reuseLocal=*/false), ncclSuccess);
  EXPECT_EQ(release.calls, 1);
}


// ---------------------------------------------------------------------------
// symMemoryImportAndMapSegmentsForRank walks one rank's segments, mapping each
// at a running address. Per segment it decides whether to reuse the caller's
// handle: always for the local rank, and for a remote rank only when
// SYM_REUSE_SYSMEM_HANDLES is on and that segment is CPU-backed.

class SymImportAndMapForRankTest : public DevRuntimeMicroTest {
protected:
  static const int kMaxSegments = 2;

  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> lsaRankList;
  std::vector<symLsaMessage> messages;
  std::vector<hipMemGenericAllocationHandle_t> memHandles;

  const uintptr_t kBase = 0x100000;
  const size_t kBigSize = 1u << 20;
  const hipMemGenericAllocationHandle_t kCallerHandle =
      reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55);

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = 0;
    devr->bigSize = kBigSize;
    devr->lsaFlatBase = reinterpret_cast<void*>(kBase);
    lsaRankList.assign({0, 1});
    devr->lsaDomainRankList = lsaRankList.data();

    // messages is laid out [rank][segment], stride kMaxSegments.
    messages.assign(2 * kMaxSegments, symLsaMessage{});
    for (auto& m : messages) {
      m.segmentSize = 4096;
      m.type = hipMemLocationTypeDevice;
    }
    memHandles.assign(kMaxSegments, kCallerHandle);
  }

  void TearDown() override {
    comm->devrState.lsaDomainRankList = nullptr;  // borrowed, not malloc'd
    ResetDevRuntimeMicroFakes();
  }

  // Turn SYM_REUSE_SYSMEM_HANDLES on; other params keep their defaults.
  static std::function<int64_t(const char*, int64_t)> ReuseSysmemHandlesOn() {
    return [](const char* env, int64_t deftVal) -> int64_t {
      return std::string(env) == "SYM_REUSE_SYSMEM_HANDLES" ? 1 : deftVal;
    };
  }
};

// Branch: r == lsaDomainSelf, so every segment reuses the caller's handle and nothing
// is imported.
TEST_F(SymImportAndMapForRankTest, LocalRank_ReusesCallerHandles) {
  std::vector<hipMemGenericAllocationHandle_t> mapped;
  ScopedHook map(g_hipMemMap, [&](void*, size_t, size_t, hipMemGenericAllocationHandle_t h, unsigned long long) {
    mapped.push_back(h);
    return hipSuccess;
  });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) { return hipSuccess; });

  EXPECT_EQ(symMemoryImportAndMapSegmentsForRank(comm, 0, messages.data(), kMaxSegments, 2, memHandles.data(),
                                                 kMaxSegments, 0),
            ncclSuccess);
  EXPECT_EQ(import.calls, 0);
  ASSERT_EQ(mapped.size(), 2u);
  EXPECT_EQ(mapped[0], kCallerHandle);
  EXPECT_EQ(mapped[1], kCallerHandle);
}

// Branch: remote rank with the reuse param off, so the segment is imported.
TEST_F(SymImportAndMapForRankTest, RemoteRank_ImportsInsteadOfReusing) {
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t* h, void*, hipMemAllocationHandleType) {
                      if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
                      return hipSuccess;
                    });

  EXPECT_EQ(symMemoryImportAndMapSegmentsForRank(comm, 1, messages.data(), kMaxSegments, 1, memHandles.data(),
                                                 kMaxSegments, 0),
            ncclSuccess);
  EXPECT_EQ(import.calls, 1);
}

// Off the host-VMM window ncclSymIsHostSegment is false for every AMD value,
// so the reuse branch cannot fire. Same gate as MixedHostAndDeviceOwners.
#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
// Branch: the second clause of reuseLocal -- remote rank, param on, CPU-backed
// segment -- so the caller's handle is reused without an import.
TEST_F(SymImportAndMapForRankTest, RemoteHostSegmentWithReuseParam_ReusesHandles) {
  messages[1 * kMaxSegments].type = kLocHost;
  ScopedHook loadParam(g_loadParam, ReuseSysmemHandlesOn());
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) { return hipSuccess; });

  EXPECT_EQ(symMemoryImportAndMapSegmentsForRank(comm, 1, messages.data(), kMaxSegments, 1, memHandles.data(),
                                                 kMaxSegments, 0),
            ncclSuccess);
  EXPECT_EQ(import.calls, 0);
}

// A peer host segment past this rank's handle array must be imported. Reusing
// memHandles[segment] there reads off the end of the local allocation.
TEST_F(SymImportAndMapForRankTest, RemoteHostSegmentPastLocalHandles_Imports) {
  messages[1 * kMaxSegments].type = kLocHost;
  messages[1 * kMaxSegments + 1].type = kLocHost;
  ScopedHook loadParam(g_loadParam, ReuseSysmemHandlesOn());
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t* h, void*, hipMemAllocationHandleType) {
                      if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
                      return hipSuccess;
                    });

  EXPECT_EQ(symMemoryImportAndMapSegmentsForRank(comm, 1, messages.data(), kMaxSegments, 2, memHandles.data(),
                                                 /*nLocalHandles=*/1, 0),
            ncclSuccess);
  EXPECT_EQ(import.calls, 1);
}
#endif

// Branch: param on but the segment is device-backed, so reuse does not apply.
TEST_F(SymImportAndMapForRankTest, RemoteDeviceSegmentWithReuseParam_StillImports) {
  ScopedHook loadParam(g_loadParam, ReuseSysmemHandlesOn());
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t* h, void*, hipMemAllocationHandleType) {
                      if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
                      return hipSuccess;
                    });

  EXPECT_EQ(symMemoryImportAndMapSegmentsForRank(comm, 1, messages.data(), kMaxSegments, 1, memHandles.data(),
                                                 kMaxSegments, 0),
            ncclSuccess);
  EXPECT_EQ(import.calls, 1);
}

// The running address: each segment maps directly after the previous one,
// starting at lsaFlatBase + r * bigSize + bigOffset.
TEST_F(SymImportAndMapForRankTest, MultipleSegments_AdvanceAddressBySegmentSize) {
  messages[0].segmentSize = 4096;
  messages[1].segmentSize = 8192;
  std::vector<uintptr_t> addrs;
  ScopedHook map(g_hipMemMap, [&](void* p, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
    addrs.push_back(reinterpret_cast<uintptr_t>(p));
    return hipSuccess;
  });

  const size_t bigOffset = 512;
  EXPECT_EQ(
      symMemoryImportAndMapSegmentsForRank(comm, 0, messages.data(), kMaxSegments, 2, memHandles.data(),
                                             kMaxSegments, bigOffset),
      ncclSuccess);
  ASSERT_EQ(addrs.size(), 2u);
  EXPECT_EQ(addrs[0], kBase + bigOffset);
  EXPECT_EQ(addrs[1], kBase + bigOffset + 4096);
}

// Boundary: no segments means the loop body never runs.
TEST_F(SymImportAndMapForRankTest, ZeroSegments_MapsNothing) {
  ScopedHook map(g_hipMemMap,
                 [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) { return hipSuccess; });

  EXPECT_EQ(symMemoryImportAndMapSegmentsForRank(comm, 0, messages.data(), kMaxSegments, 0, memHandles.data(),
                                                 kMaxSegments, 0),
            ncclSuccess);
  EXPECT_EQ(map.calls, 0);
}

// Branch: a segment fails, so the loop stops there rather than mapping the rest.
TEST_F(SymImportAndMapForRankTest, SegmentFails_StopsWithoutMappingTheRest) {
  ScopedHook map(g_hipMemMap,
                 [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
                   return hipErrorInvalidValue;
                 });

  EXPECT_NE(symMemoryImportAndMapSegmentsForRank(comm, 0, messages.data(), kMaxSegments, 2, memHandles.data(),
                                                 kMaxSegments, 0),
            ncclSuccess);
  EXPECT_EQ(map.calls, 1);  // stopped after the first, did not attempt the second
}


// ---------------------------------------------------------------------------
// symMemoryMapLsa publishes this rank's segment handles to its LSA domain and
// maps every peer's in return: size the message array from the widest rank,
// export our own segments into it, all-gather, reserve the flat VA on first
// use, map each rank's segments, then barrier so nobody unmaps early.

// g_loadParam hook that sets one parameter and keeps the others at their defaults.
static std::function<int64_t(const char*, int64_t)> ParamSetTo(const char* name, int64_t value) {
  return ParamOverride({{name, value}});
}

// The host fake defaults NCCL_MULTI_SEGMENT_REGISTER to 0 (the HIP default); this turns it on.
static std::function<int64_t(const char*, int64_t)> MultiSegRegisterOn() {
  return ParamSetTo("MULTI_SEGMENT_REGISTER", 1);
}

// g_hipMemGetAllocationPropertiesFromHandle hook that reports every local segment at one location.
static std::function<hipError_t(hipMemAllocationProp*, hipMemGenericAllocationHandle_t)> PropsAt(
    hipMemLocationType type) {
  return [type](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
    if (prop) {
      *prop = hipMemAllocationProp{};
      prop->location.type = type;
    }
    return hipSuccess;
  };
}

struct PeerSeg {
  int index;
  hipMemLocationType type;
  int hostExportable;  // -1 leaves the gathered value
};

// The allGather fills each listed peer's message with a 4096-byte segment.
static std::function<ncclResult_t(void*, int*, int, int, void*, int)> PeerSegments(std::vector<PeerSeg> segs) {
  return [segs](void*, int*, int, int, void* buf, int) {
    auto* msgs = static_cast<symLsaMessage*>(buf);
    for (const PeerSeg& seg : segs) {
      msgs[seg.index].type = seg.type;
      msgs[seg.index].handleType = ncclCuMemHandleType;  // an exporter whose allocation has the comm type
      if (seg.hostExportable >= 0) msgs[seg.index].hostExportable = seg.hostExportable;
      msgs[seg.index].segmentSize = 4096;
    }
    return ncclSuccess;
  };
}

static std::function<ncclResult_t(ncclComm*, int, void*, int*)> FdFetchFails() {
  return [](ncclComm*, int, void*, int*) { return ncclSystemError; };
}

#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
using ExportHook =
    std::function<hipError_t(void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType, unsigned long long)>;

// g_hipMemExportToShareableHandle hook that returns `err` without writing an fd.
static ExportHook ExportReturns(hipError_t err) {
  return [err](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType, unsigned long long) { return err; };
}

// g_hipMemExportToShareableHandle hook that succeeds and writes `fd`.
static ExportHook ExportWrites(int fd) {
  return [fd](void* shareable, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType, unsigned long long) {
    if (shareable) *static_cast<int*>(shareable) = fd;
    return hipSuccess;
  };
}

// g_hipMemExportToShareableHandle hook that exports a dup of *srcFd and records it in *exported.
static ExportHook ExportsDupOf(const int* srcFd, int* exported) {
  return [srcFd, exported](void* shareable, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                           unsigned long long) {
    *exported = dup(*srcFd);
    if (shareable) *static_cast<int*>(shareable) = *exported;
    return hipSuccess;
  };
}
#endif

class SymMemoryMapLsaTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrMemory mem{};
  std::vector<int> lsaRankList;
  std::vector<int> lsaNumSegments;
  std::vector<size_t> segmentSizes;
  std::vector<hipMemGenericAllocationHandle_t> memHandles;
  std::vector<ncclPeerInfo> peers;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->bootstrap = reinterpret_cast<void*>(0x1);  // opaque; bootstrap* are seams
    peers.assign(16, ncclPeerInfo{});  // one host; SetTeam grows it to the largest rank it installs
    comm->peerInfo = peers.data();

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = 0;
    devr->lsaDomainSize = 2;
    devr->bigSize = 1u << 20;
    devr->lsaFlatBase = nullptr;  // force the reservation on first use
    lsaRankList.assign({0, 1});
    devr->lsaDomainRankList = lsaRankList.data();

    lsaNumSegments.assign({1, 1});
    segmentSizes.assign({4096});
    memHandles.assign(1, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
    mem.lsaNumSegments = lsaNumSegments.data();
    mem.segmentSizes = segmentSizes.data();
    mem.memHandles = memHandles.data();
    mem.numSegments = 1;
    mem.bigOffset = 0;
  }

  void TearDown() override {
    symMemoryCloseHostOwnerFds(&mem);
    for (int fd : pipeFds) {
      if (fd >= 0) close(fd);
    }
    comm->devrState.lsaDomainRankList = nullptr;  // borrowed, not malloc'd
    ResetDevRuntimeMicroFakes();
  }

  // A pipe whose write end stands in for an owner fd. TearDown closes both ends.
  int pipeFds[2] = {-1, -1};

  // g_ncclProxyClientGetFdBlocking hook that hands out a dup of the pipe and records the rank it asked.
  std::function<ncclResult_t(ncclComm*, int, void*, int*)> FetchReturnsPipeFd(int* asked = nullptr) {
    return [this, asked](ncclComm*, int rank, void*, int* fd) {
      if (asked) *asked = rank;
      if (fd) *fd = dup(pipeFds[1]);
      return ncclSuccess;
    };
  }


  void SetTeam(const int* ranks, int n, int self) {
    const int maxRank = *std::max_element(ranks, ranks + n);
    if ((size_t)maxRank >= peers.size()) peers.resize(maxRank + 1);
    comm->peerInfo = peers.data();
    lsaRankList.assign(ranks, ranks + n);
    comm->devrState.lsaDomainRankList = lsaRankList.data();
    comm->devrState.lsaDomainSize = n;
    comm->devrState.lsaDomainSelf = self;
    lsaNumSegments.assign(n, 1);
    mem.lsaNumSegments = lsaNumSegments.data();
  }
};

// Branch: lsaFlatBase is null, so the flat VA range is reserved for the whole LSA
// domain -- lsaDomainSize * bigSize, not one rank's worth.
TEST_F(SymMemoryMapLsaTest, FirstUse_ReservesFlatVaForWholeTeam) {
  size_t reserved = 0;
  ScopedHook reserve(g_hipMemAddressReserve,
                     [&](void** ptr, size_t size, size_t, void*, unsigned long long) {
                       reserved = size;
                       *ptr = reinterpret_cast<void*>(0x200000);
                       return hipSuccess;
                     });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(reserve.calls, 1);
  EXPECT_EQ(reserved, comm->devrState.lsaDomainSize * comm->devrState.bigSize);
  EXPECT_EQ(comm->devrState.lsaFlatBase, reinterpret_cast<void*>(0x200000));
}

// Branch: a base is already reserved, so the reservation is skipped and the
// existing one is left alone.
TEST_F(SymMemoryMapLsaTest, AlreadyReserved_SkipsReservation) {
  void* existing = reinterpret_cast<void*>(0x300000);
  comm->devrState.lsaFlatBase = existing;
  ScopedHook reserve(g_hipMemAddressReserve,
                     [](void**, size_t, size_t, void*, unsigned long long) { return hipSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(reserve.calls, 0);
  EXPECT_EQ(comm->devrState.lsaFlatBase, existing);
}

// A GIN-only window skips the LSA exchange: nothing is exported, gathered or
// awaited, and only our own slot is mapped, from the local handle.
TEST_F(SymMemoryMapLsaTest, GinOnlyWindow_MapsOnlyOwnSlotWithoutExchange) {
  mem.winFlags = NCCL_WIN_GIN_ONLY;
  mem.bigOffset = 0x1000;
  comm->devrState.lsaDomainSelf = 1;
  comm->devrState.lsaFlatBase = reinterpret_cast<void*>(0x300000);
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp*, hipMemGenericAllocationHandle_t) { return hipSuccess; });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void*, int) { return ncclSuccess; });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });
  void* mappedAt = nullptr;
  size_t mappedSize = 0;
  hipMemGenericAllocationHandle_t mappedHandle = nullptr;
  ScopedHook map(g_hipMemMap,
                 [&](void* ptr, size_t size, size_t, hipMemGenericAllocationHandle_t handle, unsigned long long) {
                   mappedAt = ptr;
                   mappedSize = size;
                   mappedHandle = handle;
                   return hipSuccess;
                 });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(props.calls, 0);
  EXPECT_EQ(gather.calls, 0);
  EXPECT_EQ(barrier.calls, 0);
  EXPECT_EQ(map.calls, 1);
  EXPECT_EQ(mappedAt, reinterpret_cast<void*>(0x300000 + comm->devrState.bigSize + mem.bigOffset));
  EXPECT_EQ(mappedSize, segmentSizes[0]);
  EXPECT_EQ(mappedHandle, memHandles[0]);
}

// symMemoryUnmapLsaTeam: a GIN-only window mapped only our own slot, so only that slot
// is unmapped; an LSA window unmaps every rank's slot. Run with self=1 so the two
// branches touch different slots.
TEST_F(SymMemoryMapLsaTest, UnmapLsaTeam_GinOnlyWindow_UnmapsOnlyOwnSlot) {
  for (const bool ginOnly : {true, false}) {
    SCOPED_TRACE(ginOnly ? "GIN-only window" : "LSA window");
    mem.winFlags = ginOnly ? NCCL_WIN_GIN_ONLY : NCCL_WIN_DEFAULT;
    mem.bigOffset = 0x1000;
    comm->devrState.lsaDomainSelf = 1;
    comm->devrState.lsaFlatBase = reinterpret_cast<void*>(0x300000);
    const uintptr_t base = 0x300000 + mem.bigOffset;
    const size_t bigSize = comm->devrState.bigSize;
    ScopedHook range(g_hipMemGetAddressRange, [&](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
      *pbase = dptr;
      *psize = segmentSizes[0];
      return hipSuccess;
    });
    std::vector<uintptr_t> unmapped;
    ScopedHook unmap(g_hipMemUnmap, [&](void* ptr, size_t size) {
      EXPECT_EQ(size, segmentSizes[0]);
      unmapped.push_back(reinterpret_cast<uintptr_t>(ptr));
      return hipSuccess;
    });

    symMemoryUnmapLsaTeam(comm, &mem);
    if (ginOnly) {
      EXPECT_EQ(unmapped, std::vector<uintptr_t>({base + 1 * bigSize}));
    } else {
      EXPECT_EQ(unmapped, std::vector<uintptr_t>({base, base + 1 * bigSize}));
    }
  }
}

// The message array is sized from the widest rank, so a peer with more segments
// than us still has room. Two ranks x 2 segments each = 4 messages.
TEST_F(SymMemoryMapLsaTest, SizesMessagesFromWidestRank) {
  lsaNumSegments.assign({1, 2});  // the peer has more segments than we do
  mem.lsaNumSegments = lsaNumSegments.data();  // assign() may reallocate; SetUp cached the old data()
  size_t gatherBytes = 0;
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [&](void*, int*, int, int, void*, int bytes) {
                      gatherBytes = static_cast<size_t>(bytes);
                      return ncclSuccess;
                    });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(gatherBytes, sizeof(symLsaMessage) * 2);  // per-rank stride = maxSegments
}

// Branch: the message allocation fails before anything is exported.
TEST_F(SymMemoryMapLsaTest, MessageAllocFails_ReturnsError) {
  ScopedCallocFailure callocFail;  // fail the next ncclCalloc
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void*, int) { return ncclSuccess; });

  EXPECT_NE(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(gather.calls, 0);
}

// Branch: exporting our own segment fails, so nothing is gathered.
TEST_F(SymMemoryMapLsaTest, ExportFails_ReturnsErrorWithoutGathering) {
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp*, hipMemGenericAllocationHandle_t) { return hipErrorInvalidValue; });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void*, int) { return ncclSuccess; });

  EXPECT_NE(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(gather.calls, 0);
}

// Branch: the all-gather fails, so no VA is reserved.
TEST_F(SymMemoryMapLsaTest, AllGatherFails_ReturnsErrorWithoutReserving) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void*, int) { return ncclSystemError; });
  ScopedHook reserve(g_hipMemAddressReserve,
                     [](void**, size_t, size_t, void*, unsigned long long) { return hipSuccess; });

  EXPECT_NE(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(reserve.calls, 0);
}

// Branch: the VA reservation fails.
TEST_F(SymMemoryMapLsaTest, ReserveFails_ReturnsError) {
  ScopedHook reserve(g_hipMemAddressReserve,
                     [](void**, size_t, size_t, void*, unsigned long long) { return hipErrorOutOfMemory; });

  EXPECT_NE(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(comm->devrState.lsaFlatBase, nullptr);
}

// Branch: mapping a rank's segments fails, so the closing barrier is skipped --
// a rank that failed to map must not signal that it is ready.
TEST_F(SymMemoryMapLsaTest, MapFails_ReturnsErrorWithoutBarrier) {
  ScopedHook reserve(g_hipMemAddressReserve,
                     [](void** ptr, size_t, size_t, void*, unsigned long long) {
                       *ptr = reinterpret_cast<void*>(0x200000);
                       return hipSuccess;
                     });
  ScopedHook map(g_hipMemMap, [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
    return hipErrorInvalidValue;
  });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_NE(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(barrier.calls, 0);
}

// Branch: the closing barrier fails.
TEST_F(SymMemoryMapLsaTest, BarrierFails_ReturnsError) {
  ScopedHook reserve(g_hipMemAddressReserve,
                     [](void** ptr, size_t, size_t, void*, unsigned long long) {
                       *ptr = reinterpret_cast<void*>(0x200000);
                       return hipSuccess;
                     });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSystemError; });

  EXPECT_NE(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(barrier.calls, 1);
}

// Our POSIX segment cannot reach the peer on another host. We import only the peer's non-POSIX segment, yet must
// still refuse with it before mapping, so neither rank waits at the barrier for the other.
TEST_F(SymMemoryMapLsaTest, OwnPosixSegmentForPeerOnAnotherHost_EveryRankRefusesBeforeBarrier) {
  peers[1].hostHash = 1;
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int, int, void* buf, int) {
    auto* msgs = static_cast<symLsaMessage*>(buf);
    msgs[1].type = hipMemLocationTypeDevice;
    msgs[1].handleType = kMemHandleTypeNonPosix;
    msgs[1].segmentSize = 4096;
    return ncclSuccess;
  });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) { return hipSuccess; });
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess) << "the refusal is left for symMemoryObtain to share";
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclInvalidUsage);
  EXPECT_EQ(import.calls, 0);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(barrier.calls, 0);
}

// The lookup hands out a close-on-exec dup of the published fd. True when it does so for `published`; the dup is
// closed here.
static bool LookupReturnsDupOf(uintptr_t addr, size_t len, uint64_t* off, int published) {
  int fd = rcclHostSegmentFdLookup(addr, len, off);
  if (fd < 0) return false;
  struct stat got, want;
  bool same = fd != published && fstat(fd, &got) == 0 && fstat(published, &want) == 0 &&
              got.st_dev == want.st_dev && got.st_ino == want.st_ino;
  bool cloexec = (fcntl(fd, F_GETFD) & FD_CLOEXEC) != 0;
  close(fd);
  return same && cloexec;
}

// Publish walks this rank's segment sizes from primaryAddr. A lookup has to
// land inside one segment: the RMA export rounds to a page but still asks for
// one segment, and a range that crosses two entries misses.
TEST_F(SymMemoryMapLsaTest, Publish_IndexesOwnerFdsBySegmentVa) {
  ASSERT_EQ(pipe(pipeFds), 0);
  int* fds = static_cast<int*>(calloc(2, sizeof(int)));
  ASSERT_NE(fds, nullptr);
  fds[0] = -1;
  fds[1] = dup(pipeFds[1]);
  segmentSizes.assign({4096, 8192});
  mem.segmentSizes = segmentSizes.data();
  mem.numSegments = 2;
  mem.primaryAddr = reinterpret_cast<void*>(0x200000);
  mem.hostOwnerFds = fds;
  ASSERT_GE(fds[1], 0);
  ASSERT_EQ(fcntl(fds[1], F_GETFD) & FD_CLOEXEC, 0) << "dup() starts without FD_CLOEXEC";

  symMemoryPublishHostOwnerFds(&mem);
  EXPECT_NE(fcntl(fds[1], F_GETFD) & FD_CLOEXEC, 0) << "the registered owner fd stays out of exec'd children";

  uint64_t off = 7;
  EXPECT_EQ(rcclHostSegmentFdLookup(0x200000, 4096, &off), -1);
  EXPECT_TRUE(LookupReturnsDupOf(0x200000 + 4096, 8192, &off, fds[1]));
  EXPECT_EQ(off, 0u);
  EXPECT_TRUE(LookupReturnsDupOf(0x200000 + 4096 + 100, 50, &off, fds[1]));
  EXPECT_EQ(off, 100u);
  EXPECT_EQ(rcclHostSegmentFdLookup(0x200000 + 4096 - 16, 32, &off), -1);

  int owned = fds[1];
  symMemoryCloseHostOwnerFds(&mem);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
  EXPECT_EQ(rcclHostSegmentFdLookup(0x200000 + 4096, 8192, &off), -1);
  EXPECT_EQ(fcntl(owned, F_GETFD), -1);
}

// A covered range whose dup fails is reported apart from "no owner fd", so GIN registration fails instead of
// falling back to the plain path.
TEST_F(SymMemoryMapLsaTest, Lookup_DupFailureIsNotReportedAsMissing) {
  ASSERT_EQ(pipe(pipeFds), 0);
  const int fd = dup(pipeFds[1]);
  ASSERT_GE(fd, 0);
  rcclHostSegmentFdRegister(reinterpret_cast<void*>(0x300000), 4096, fd);
  ScopeExit unpublish([fd] {
    rcclHostSegmentFdDeregister(fd);
    close(fd);
  });
  struct rlimit old;
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &old), 0);
  struct rlimit none = {0, old.rlim_max};
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &none), 0);
  uint64_t off = 7;
  const int got = rcclHostSegmentFdLookup(0x300000, 4096, &off);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &old), 0);
  if (got >= 0) close(got);
  EXPECT_EQ(got, RCCL_HOST_SEGMENT_FD_DUP_FAILED);
  EXPECT_EQ(rcclHostSegmentFdLookup(0x400000, 4096, &off), -1);
}

// Without a host segment, or with SYM_REUSE_SYSMEM_HANDLES off, nothing consumes owner fds, so a GIN-only window
// keeps skipping the exchange.
TEST_F(SymMemoryMapLsaTest, GinOnlyWindow_NoHostSegmentOrReuseOff_SkipsExchange) {
  mem.winFlags = NCCL_WIN_GIN_ONLY;
  for (const bool hasSysmem : {true, false}) {
    SCOPED_TRACE(hasSysmem ? "host segment, reuse off" : "no host segment, reuse on");
    mem.globalHasSysmemSegment = hasSysmem;
    ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", hasSysmem ? 0 : 1));
    ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
    ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int, int, void*, int) { return ncclSuccess; });
    ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

    EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
    EXPECT_EQ(props.calls, 0);
    EXPECT_EQ(gather.calls, 0);
    EXPECT_EQ(proxy.calls, 0);
    EXPECT_EQ(mem.hostOwnerFds, nullptr);
  }
}

#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
// Off the host-VMM compile gate ncclSymIsHostSegment(kLocHost) is false.
TEST_F(SymMemoryMapLsaTest, SingleHostOwnerBesideImportedDevice_Succeeds) {
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "SYM_REUSE_SYSMEM_HANDLES" ? 1 : deftVal;
  });
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     if (prop) {
                       *prop = hipMemAllocationProp{};
                       prop->location.type = kLocHost;
                     }
                     return hipSuccess;
                   });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void* buf, int) {
                      auto* msgs = static_cast<symLsaMessage*>(buf);
                      msgs[1].type = hipMemLocationTypeDevice;
                      msgs[1].segmentSize = 4096;
                      return ncclSuccess;
                    });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) { return hipSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(barrier.calls, 1);
  // The peer now reads as host, so it reuses the local system-memory handle.
  EXPECT_EQ(import.calls, 0);
}

// Two host owners beside a device owner is a genuine mix. The reject must fire on
// a segment index this rank does not own, otherwise the wider ranks fail while
// this one waits at the closing barrier. It is recorded as the window status so
// symMemoryObtain shares it with other LSA domains.
TEST_F(SymMemoryMapLsaTest, MixedOwnersOnPeerOnlySegment_RecordsInvalidUsage) {
  lsaRankList.assign({0, 1, 2, 3});
  comm->devrState.lsaDomainRankList = lsaRankList.data();
  comm->devrState.lsaDomainSize = 4;
  lsaNumSegments.assign({1, 2, 2, 2});
  mem.lsaNumSegments = lsaNumSegments.data();
  mem.numSegments = 1;

  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "SYM_REUSE_SYSMEM_HANDLES" ? 1 : deftVal;
  });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void* buf, int) {
                      auto* msgs = static_cast<symLsaMessage*>(buf);
                      const int maxSegments = 2;
                      msgs[1 * maxSegments + 1].type = kLocHost;
                      msgs[1 * maxSegments + 1].segmentSize = 4096;
                      msgs[2 * maxSegments + 1].type = kLocHost;
                      msgs[2 * maxSegments + 1].segmentSize = 4096;
                      msgs[3 * maxSegments + 1].type = hipMemLocationTypeDevice;
                      msgs[3 * maxSegments + 1].segmentSize = 4096;
                      return ncclSuccess;
                    });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclInvalidUsage);
  EXPECT_EQ(barrier.calls, 0);
}

// All-host LSA with the reuse param on is accepted; mixed-owner reject must
// not fire when every exported type is host.
TEST_F(SymMemoryMapLsaTest, AllHostOwnersWithReuseParam_Succeeds) {
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "SYM_REUSE_SYSMEM_HANDLES" ? 1 : deftVal;
  });
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     if (prop) {
                       *prop = hipMemAllocationProp{};
                       prop->location.type = kLocHost;
                     }
                     return hipSuccess;
                   });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [](void*, int*, int, int, void* buf, int) {
                      auto* msgs = static_cast<symLsaMessage*>(buf);
                      msgs[1].type = kLocHost;
                      msgs[1].segmentSize = 4096;
                      return ncclSuccess;
                    });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(barrier.calls, 1);
}

// This rank owns the host segment, but the default export fake hands back no fd, so nothing is kept and no
// peer's fd is fetched.
TEST_F(SymMemoryMapLsaTest, HostOwner_DoesNotFetchFd) {
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, hipMemLocationTypeDevice, -1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
}

// Reuse is off, so the peer segment is imported with a POSIX fd and that fd is closed.
// The owner-fd table stays empty.
TEST_F(SymMemoryMapLsaTest, ReuseOff_DoesNotFetchOwnerFd) {
  ASSERT_EQ(pipe(pipeFds), 0);
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, -1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd());

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
}

// Fabric and other shareable handles are not POSIX fds. Nothing is published.
TEST_F(SymMemoryMapLsaTest, NonPosixHandle_DoesNotFetchOwnerFd) {
  hipMemAllocationHandleType saved = ncclCuMemHandleType;
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, -1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
  ncclCuMemHandleType = saved;
}

// The importer cannot re-export the host segment, so the map keeps the owner's
// POSIX fd and publishes it at this rank's segment VA for RMA registration.
TEST_F(SymMemoryMapLsaTest, ImportedHostSegment_PublishesOwnerFd) {
  ASSERT_EQ(pipe(pipeFds), 0);
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd());
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(barrier.calls, 1);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_GE(mem.hostOwnerFds[0], 0);

  mem.primaryAddr = reinterpret_cast<void*>(0x200000);
  symMemoryPublishHostOwnerFds(&mem);
  uint64_t off = 1;
  EXPECT_TRUE(LookupReturnsDupOf(0x200000, mem.segmentSizes[0], &off, mem.hostOwnerFds[0]));
  EXPECT_EQ(off, 0u);

  int owned = mem.hostOwnerFds[0];
  symMemoryCloseHostOwnerFds(&mem);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
  EXPECT_EQ(rcclHostSegmentFdLookup(0x200000, 4096, &off), -1);
  EXPECT_EQ(fcntl(owned, F_GETFD), -1);
}

// A failed fetch must not leave a live fd. The map still joins the barrier its
// peers wait in and reports the failure for symMemoryObtain to agree on.
TEST_F(SymMemoryMapLsaTest, OwnerFdFetchFails_ReportsFailureWithoutKeepingFd) {
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclSystemError);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(barrier.calls, 1);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_EQ(mem.hostOwnerFds[0], -1);
}

// The one exporter is on another host, where its POSIX fd cannot travel. The segment is mapped from our own
// handle, so it is not refused, and no owner fd is fetched for NIC registration.
TEST_F(SymMemoryMapLsaTest, HostOwnerOnAnotherHost_MapsWithoutFetchingOwnerFd) {
  peers[1].hostHash = 1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(barrier.calls, 1);
}

// Without SYM_REUSE_SYSMEM_HANDLES the same host segment would be imported over the proxy, so it is refused on
// every rank.
TEST_F(SymMemoryMapLsaTest, HostSegmentOnAnotherHostWithoutReuse_Refused) {
  peers[1].hostHash = 1;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, -1}}));
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclInvalidUsage);
  EXPECT_EQ(barrier.calls, 0);
}

// This rank created the host segment, so the map keeps that fd and does not
// import anyone else's.
TEST_F(SymMemoryMapLsaTest, LocalExport_KeepsOwnFd) {
  ASSERT_EQ(pipe(pipeFds), 0);
  int exported = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportsDupOf(&pipeFds[1], &exported));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, hipMemLocationTypeDevice, -1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_EQ(mem.hostOwnerFds[0], exported);
  EXPECT_GE(exported, 0);
  EXPECT_NE(fcntl(exported, F_GETFD), -1);
}

// Only SYM_REUSE_SYSMEM_HANDLES consumes the owner's fd, so with it off nothing is exported.
TEST_F(SymMemoryMapLsaTest, ReuseSysmemOff_DoesNotExportOwnerFd) {
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 0));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportReturns(hipSuccess));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, hipMemLocationTypeDevice, -1}}));

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(exportFd.calls, 0);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
}

// Two ranks each exported. This rank is not the first, so keeping the first
// exporter's fd would register the wrong buffer and close this rank's fd.
TEST_F(SymMemoryMapLsaTest, SecondExporter_KeepsOwnFd) {
  const int ranks[] = {4, 7};
  SetTeam(ranks, 2, /*self=*/1);
  ASSERT_EQ(pipe(pipeFds), 0);
  int exported = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportsDupOf(&pipeFds[1], &exported));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{0, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_EQ(mem.hostOwnerFds[0], exported);
  EXPECT_NE(fcntl(exported, F_GETFD), -1);
}

// The host owner could not export, so no rank can supply an fd. Its proxy would
// repeat the failed export and never reply, so the importer must not ask it.
TEST_F(SymMemoryMapLsaTest, Importer_NoExporterSkipsProxy) {
  const int ranks[] = {11, 22, 33};
  SetTeam(ranks, 3, /*self=*/0);
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    PeerSegments({{1, kLocHost, 0}, {2, hipMemLocationTypeDevice, -1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
}

// Export reported success but handed back -1, so this rank is not an exporter. The gathered messages cannot tell
// that from an imported handle, so it borrows the one exporter's fd and never keeps the -1.
TEST_F(SymMemoryMapLsaTest, NegativeExportFd_BorrowsTheOneExporter) {
  const int ranks[] = {8, 9};
  SetTeam(ranks, 2, /*self=*/0);
  ASSERT_EQ(pipe(pipeFds), 0);
  int asked = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportWrites(-1));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd(&asked));

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(exportFd.calls, 1);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(asked, 9);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_GE(mem.hostOwnerFds[0], 0);
  symMemoryCloseHostOwnerFds(&mem);
}

// This rank failed to export its own host allocation. The other two are separate
// host owners, so importing either fd would register the wrong pages.
TEST_F(SymMemoryMapLsaTest, ExportFails_SeveralHostOwnersImportNothing) {
  const int ranks[] = {5, 6, 7};
  SetTeam(ranks, 3, /*self=*/2);
  ASSERT_EQ(pipe(pipeFds), 0);
  int asked = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportReturns(hipErrorInvalidValue));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{0, kLocHost, 1}, {1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd(&asked));

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(exportFd.calls, 1);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(asked, -1);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
}

// DeepEP hybrid: this rank and one peer import the owner's host handle, so neither can export it. Both may read
// as host, but only the owner exports, so this rank imports the owner's fd.
TEST_F(SymMemoryMapLsaTest, ExportFails_OneExporterAmongHostImportersImportsItsFd) {
  const int ranks[] = {5, 6, 7};
  SetTeam(ranks, 3, /*self=*/2);
  ASSERT_EQ(pipe(pipeFds), 0);
  int asked = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportReturns(hipErrorInvalidValue));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{0, kLocHost, 1}, {1, kLocHost, 0}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd(&asked));

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(exportFd.calls, 1);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(asked, 5) << "the fd comes from the one exporter";
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_GE(mem.hostOwnerFds[0], 0);
  symMemoryCloseHostOwnerFds(&mem);
}

// A GIN-only hybrid window maps only its own slot, but GIN registration of an imported host segment still needs
// the owner's fd, so the messages are exchanged and the one exporter's fd is fetched; no barrier is needed.
TEST_F(SymMemoryMapLsaTest, GinOnlyHybrid_ImporterFetchesTheOwnersFd) {
  mem.winFlags = NCCL_WIN_GIN_ONLY;
  mem.globalHasSysmemSegment = true;
  ASSERT_EQ(pipe(pipeFds), 0);
  int asked = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd(&asked));
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });
  ScopedHook map(g_hipMemMap, [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
    return hipSuccess;
  });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(asked, 1);
  EXPECT_EQ(barrier.calls, 0);
  EXPECT_EQ(map.calls, 1) << "only the own slot is mapped";
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclSuccess);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_GE(mem.hostOwnerFds[0], 0);
}

// The GIN-only creator of the host segment keeps its own exported fd and fetches nothing.
TEST_F(SymMemoryMapLsaTest, GinOnlyHybrid_CreatorKeepsOwnFd) {
  mem.winFlags = NCCL_WIN_GIN_ONLY;
  mem.globalHasSysmemSegment = true;
  ASSERT_EQ(pipe(pipeFds), 0);
  int exported = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportsDupOf(&pipeFds[1], &exported));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, hipMemLocationTypeDevice, -1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(proxy.calls, 0);
  EXPECT_EQ(barrier.calls, 0);
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_EQ(mem.hostOwnerFds[0], exported);
  EXPECT_GE(exported, 0);
}

// A GIN-only window only fetches host owner fds, so its device segment's non-POSIX (e.g. MNNVL FABRIC) handle is
// never exported; a failing export would otherwise drop this rank out of the exchange.
TEST_F(SymMemoryMapLsaTest, GinOnlyHybrid_DoesNotExportNonPosixHandle) {
  mem.winFlags = NCCL_WIN_GIN_ONLY;
  mem.globalHasSysmemSegment = true;
  const hipMemAllocationHandleType saved = ncclCuMemHandleType;
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportReturns(hipErrorInvalidValue));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());
  ScopedHook map(g_hipMemMap, [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
    return hipSuccess;
  });

  const ncclResult_t ret = symMemoryMapLsa(comm, &mem);
  ncclCuMemHandleType = saved;
  EXPECT_EQ(ret, ncclSuccess);
  EXPECT_EQ(exportFd.calls, 0);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclSuccess);
}

// An LSA peer imports the same hybrid window's device segment, so its handle must be exported; a failed export fails
// the window rather than publishing a handle no peer can import.
TEST_F(SymMemoryMapLsaTest, LsaHybrid_FailedNonPosixExportFailsTheWindow) {
  mem.globalHasSysmemSegment = true;
  const hipMemAllocationHandleType saved = ncclCuMemHandleType;
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(hipMemLocationTypeDevice));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportReturns(hipErrorInvalidValue));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FdFetchFails());

  const ncclResult_t ret = symMemoryMapLsa(comm, &mem);
  ncclCuMemHandleType = saved;
  EXPECT_NE(ret, ncclSuccess);
  EXPECT_EQ(exportFd.calls, 1);
}

// An MNNVL LSA domain can span hosts with one host owner per host. Only the same-host exporter counts, since a
// POSIX fd cannot be fetched from another host, so this importer still fetches its own host owner's fd.
TEST_F(SymMemoryMapLsaTest, ExportFails_OtherHostExporterDoesNotBlockTheSameHostOne) {
  const int ranks[] = {5, 6, 7};
  SetTeam(ranks, 3, /*self=*/2);
  peers[5].hostHash = 1;
  ASSERT_EQ(pipe(pipeFds), 0);
  int asked = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportReturns(hipErrorInvalidValue));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{0, kLocHost, 1}, {1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd(&asked));

  EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  EXPECT_EQ(proxy.calls, 1);
  EXPECT_EQ(asked, 6) << "the fd comes from the same-host exporter";
  ASSERT_NE(mem.hostOwnerFds, nullptr);
  EXPECT_GE(mem.hostOwnerFds[0], 0);
  symMemoryCloseHostOwnerFds(&mem);
}

// A creating rank whose fd table cannot be allocated offers no fd. It must not borrow the one peer exporter's fd,
// which may be a different allocation; the window fails instead, and symMemoryObtain agrees on that status.
TEST_F(SymMemoryMapLsaTest, LocalFdTableAllocFails_CreatorFailsTheWindowInsteadOfBorrowing) {
  mem.globalHasSysmemSegment = true;
  ASSERT_EQ(pipe(pipeFds), 0);
  int exported = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportsDupOf(&pipeFds[1], &exported));
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, kLocHost, 1}}));
  ScopedHook proxy(g_ncclProxyClientGetFdBlocking, FetchReturnsPipeFd());
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSuccess; });

  {
    ScopedCallocFailure failFdTable(/*skip=*/1); // the messages buffer, then the fd table
    EXPECT_EQ(symMemoryMapLsa(comm, &mem), ncclSuccess);
  }
  EXPECT_EQ(gather.calls, 1) << "the allgather still runs so peers do not hang";
  EXPECT_EQ(exported, -1) << "no table, so nothing is exported";
  EXPECT_EQ(proxy.calls, 0) << "the peer's fd is not borrowed";
  EXPECT_EQ(mem.hostOwnerFdStatus, ncclSystemError);
  EXPECT_EQ(mem.hostOwnerFds, nullptr);
}

#endif


// ---------------------------------------------------------------------------
// symBindTeamMemory binds memory into a team's multicast handle, guarded by
// `comm->nvlsSupport && tm->mcPartition.ptr != nullptr`. The body is behind
// `#if CUDART_VERSION >= 12010`, which no HIP build defines, so on this target
// the guard wraps nothing and the function always returns ncclSuccess. That
// leaves the two && arms as the only reachable branches.

// Shared by the bind and unbind suites, which take the same arguments.
class SymTeamMemoryTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  // ncclDevrTeam ends in a flexible array member, so it cannot be held by
  // value here; back it with a zeroed buffer instead.
  std::vector<unsigned char> teamStorage;
  ncclDevrTeam* team = nullptr;
  struct ncclDevrMemory mem{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    teamStorage.assign(sizeof(ncclDevrTeam), 0);
    team = reinterpret_cast<ncclDevrTeam*>(teamStorage.data());
  }
};

// Kept distinct so each suite name still names one function.
class SymBindTeamMemoryTest : public SymTeamMemoryTest {};

// One test, not one per guard arm. On this build the guarded body is empty, so
// the function is `return ncclSuccess` regardless of its inputs: inverting
// nvlsSupport, dropping an && arm or deleting the `if` outright changes
// nothing observable. Splitting this across the guard's arms would report
// branch coverage the build cannot actually exercise. Walk the input space in
// one case instead, so the no-op is asserted without overclaiming.
TEST_F(SymBindTeamMemoryTest, IsANoOpOnThisBuild) {
  for (int nvls : {0, 1}) {
    for (void* mc : {static_cast<void*>(nullptr), reinterpret_cast<void*>(0x1000)}) {
      comm->nvlsSupport = nvls;
      team->mcPartition.ptr = mc;
      EXPECT_EQ(symBindTeamMemory(comm, team, &mem), ncclSuccess) << "nvls=" << nvls << " mc=" << mc;
    }
  }
}


// ---------------------------------------------------------------------------
// symUnbindTeamMemory is the counterpart to symBindTeamMemory, with a third
// guard arm: !mem->globalHasSysmemSegment. Its body is behind the same
// CUDART_VERSION check and so is likewise not compiled on HIP -- see the note
// on SymBindTeamMemoryTest for why this is one test rather than one per arm.

class SymUnbindTeamMemoryTest : public SymTeamMemoryTest {};

TEST_F(SymUnbindTeamMemoryTest, IsANoOpOnThisBuild) {
  for (int nvls : {0, 1}) {
    for (void* mc : {static_cast<void*>(nullptr), reinterpret_cast<void*>(0x1000)}) {
      for (bool sysmem : {false, true}) {
        comm->nvlsSupport = nvls;
        team->mcPartition.ptr = mc;
        mem.globalHasSysmemSegment = sysmem;
        EXPECT_EQ(symUnbindTeamMemory(comm, team, &mem), ncclSuccess)
          << "nvls=" << nvls << " mc=" << mc << " sysmem=" << sysmem;
      }
    }
  }
}


// symTeamObtain mallocs teams onto devrState.teamHead. symTeamDestroyAll also
// unmaps CUDA multicast and destroys CFT logical endpoints, and a
// value-initialized comm has le.baseId == 0 rather than NCCL_LE_ID_INVALID,
// so these fixtures free only the malloc'd list.
static void FreeMallocdDevrTeams(ncclComm* comm) {
  ncclDevrTeam* t = comm->devrState.teamHead;
  while (t != nullptr) {
    ncclDevrTeam* next = t->next;
    free(t);
    t = next;
  }
  comm->devrState.teamHead = nullptr;
}

// ---------------------------------------------------------------------------
// symTeamObtain looks up a team by (rank, nRanks, stride) and creates one if
// the list has no match, pushing it onto devrState.teamHead.
//
// Its multimem half is behind `#if CUDART_VERSION >= 12010`, which no HIP build
// defines, so only the nvlsSupport check survives there. The supported-but-
// compiled-out case is deliberately untested: it returns ncclSuccess without
// writing *outTeam, so a test asserting that would lock the bug in as expected
// behaviour. Written up against AICOMRCCL-2180.

class SymTeamObtainTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 4;
    comm->devrState.bigSize = 1u << 20;
  }

  // Teams are malloc'd by the unit under test and linked onto teamHead.
  void TearDown() override {
    FreeMallocdDevrTeams(comm);
    ResetDevRuntimeMicroFakes();
  }

  static ncclTeam MakeTeam(int nRanks, int rank, int stride) {
    ncclTeam team{};
    team.nRanks = nRanks;
    team.rank = rank;
    team.stride = stride;
    return team;
  }

  // 2.31 added the CFT leader-election arms (cftUc / cftMc) and an optional
  // needBarrier out-param. Both CFT arms delegate to symTeamObtainUcLe /
  // symTeamObtainMcLe, which need the CFT device APIs this binary does not
  // provide, so Obtain() drives the non-CFT path only: both flags stay false,
  // which is also how every non-CFT production call site invokes it. 2.32 added
  // the CFT `counted` flag ahead of them; it is likewise false. The counted-slot
  // selection is covered through ObtainCft(), with the LE creation hooked.
  static ncclResult_t Obtain(ncclComm* comm, ncclTeam team, bool multimem, ncclDevrTeam** out) {
    return symTeamObtain(comm, team, multimem, /*counted=*/false, /*cftUc=*/false, /*cftMc=*/false, out,
                         /*needBarrier=*/nullptr);
  }

  static ncclResult_t ObtainCft(ncclComm* comm, ncclTeam team, bool counted, bool cftUc, bool cftMc,
                                ncclDevrTeam** out) {
    return symTeamObtain(comm, team, /*multimem=*/false, counted, cftUc, cftMc, out, /*needBarrier=*/nullptr);
  }

  // Create the team, then pre-set its LE slots as if earlier registrations had made them.
  ncclDevrTeam* TeamWithLeSlots(ncclCftLeId uc0, ncclCftLeId uc1, ncclCftLeId mc0, ncclCftLeId mc1) {
    ncclDevrTeam* t = nullptr;
    EXPECT_EQ(Obtain(comm, MakeTeam(2, 0, 1), /*multimem=*/false, &t), ncclSuccess);
    t->ucLeId[0] = uc0;
    t->ucLeId[1] = uc1;
    t->mcLeId[0] = mc0;
    t->mcLeId[1] = mc1;
    return t;
  }
};

// Branch: an empty list, so a team is created and linked. worldRankList is the
// team's members in world terms, derived from our own rank and the stride.
TEST_F(SymTeamObtainTest, EmptyList_CreatesAndLinksTeam) {
  ncclTeam team = MakeTeam(/*nRanks=*/3, /*rank=*/1, /*stride=*/2);
  ncclDevrTeam* out = nullptr;

  ASSERT_EQ(Obtain(comm, team, /*multimem=*/false, &out), ncclSuccess);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(comm->devrState.teamHead, out);
  EXPECT_EQ(out->mcPartition.ptr, nullptr);
  EXPECT_EQ(out->mcGroup, nullptr);
  // comm->rank + (i - team.rank) * stride, for i in 0..2 with rank 4.
  EXPECT_EQ(out->worldRankList[0], 2);
  EXPECT_EQ(out->worldRankList[1], 4);
  EXPECT_EQ(out->worldRankList[2], 6);
}

// Counted CFT keeps one UC and one MC logical-endpoint slot per counted bit. A new team
// must start with both slots of both kinds invalid.
TEST_F(SymTeamObtainTest, NewTeam_AllFourCftLeSlotsStartInvalid) {
  ncclDevrTeam* t = nullptr;
  ASSERT_EQ(Obtain(comm, MakeTeam(2, 0, 1), /*multimem=*/false, &t), ncclSuccess);
  EXPECT_EQ(t->ucLeId[0], NCCL_LE_ID_INVALID);
  EXPECT_EQ(t->ucLeId[1], NCCL_LE_ID_INVALID);
  EXPECT_EQ(t->mcLeId[0], NCCL_LE_ID_INVALID);
  EXPECT_EQ(t->mcLeId[1], NCCL_LE_ID_INVALID);
}

// Branch: the team exists and has only the uncounted UC slot. A counted request must
// look at the counted slot, find it invalid, and create it with counted == true.
TEST_F(SymTeamObtainTest, CountedUcRequest_UncountedSlotOnly_ObtainsTheCountedSlot) {
  ncclDevrTeam* t = TeamWithLeSlots(/*uc0=*/10, NCCL_LE_ID_INVALID, NCCL_LE_ID_INVALID, NCCL_LE_ID_INVALID);
  ScopedHook uc(g_devrSymTeamObtainUcLe, [](ncclComm*, ncclDevrTeam*, ncclDevrState*, bool*, bool counted) {
    EXPECT_TRUE(counted);
    return ncclSuccess;
  });
  ScopedHook mc(g_devrSymTeamObtainMcLe, [](ncclComm*, ncclDevrTeam*, ncclDevrState*, bool*, bool) {
    ADD_FAILURE() << "MC LE was not requested";
    return ncclSuccess;
  });

  ncclDevrTeam* out = nullptr;
  ASSERT_EQ(ObtainCft(comm, MakeTeam(2, 0, 1), /*counted=*/true, /*cftUc=*/true, /*cftMc=*/false, &out), ncclSuccess);
  EXPECT_EQ(out, t);
  EXPECT_EQ(uc.calls, 1);
}

// Branch: the mirror case. Only the counted UC slot exists, so an uncounted request
// still has to create the uncounted one.
TEST_F(SymTeamObtainTest, UncountedUcRequest_CountedSlotOnly_ObtainsTheUncountedSlot) {
  ncclDevrTeam* t = TeamWithLeSlots(NCCL_LE_ID_INVALID, /*uc1=*/20, NCCL_LE_ID_INVALID, NCCL_LE_ID_INVALID);
  ScopedHook uc(g_devrSymTeamObtainUcLe, [](ncclComm*, ncclDevrTeam*, ncclDevrState*, bool*, bool counted) {
    EXPECT_FALSE(counted);
    return ncclSuccess;
  });

  ncclDevrTeam* out = nullptr;
  ASSERT_EQ(ObtainCft(comm, MakeTeam(2, 0, 1), /*counted=*/false, /*cftUc=*/true, /*cftMc=*/false, &out),
            ncclSuccess);
  EXPECT_EQ(out, t);
  EXPECT_EQ(uc.calls, 1);
}

// Branch: the requested slot is already valid, so the team is returned as is. The other
// slot being invalid must not trigger a creation.
TEST_F(SymTeamObtainTest, CountedUcRequest_CountedSlotPresent_CreatesNothing) {
  ncclDevrTeam* t = TeamWithLeSlots(NCCL_LE_ID_INVALID, /*uc1=*/20, NCCL_LE_ID_INVALID, NCCL_LE_ID_INVALID);
  ScopedHook uc(g_devrSymTeamObtainUcLe, [](ncclComm*, ncclDevrTeam*, ncclDevrState*, bool*, bool) {
    return ncclSuccess;
  });

  ncclDevrTeam* out = nullptr;
  ASSERT_EQ(ObtainCft(comm, MakeTeam(2, 0, 1), /*counted=*/true, /*cftUc=*/true, /*cftMc=*/false, &out), ncclSuccess);
  EXPECT_EQ(out, t);
  EXPECT_EQ(uc.calls, 0);
}

// Same selection for the MC slot: only the uncounted one exists, a counted MC request
// creates the counted one.
TEST_F(SymTeamObtainTest, CountedMcRequest_UncountedSlotOnly_ObtainsTheCountedSlot) {
  ncclDevrTeam* t = TeamWithLeSlots(NCCL_LE_ID_INVALID, NCCL_LE_ID_INVALID, /*mc0=*/30, NCCL_LE_ID_INVALID);
  ScopedHook mc(g_devrSymTeamObtainMcLe, [](ncclComm*, ncclDevrTeam*, ncclDevrState*, bool*, bool counted) {
    EXPECT_TRUE(counted);
    return ncclSuccess;
  });

  ncclDevrTeam* out = nullptr;
  ASSERT_EQ(ObtainCft(comm, MakeTeam(2, 0, 1), /*counted=*/true, /*cftUc=*/false, /*cftMc=*/true, &out), ncclSuccess);
  EXPECT_EQ(out, t);
  EXPECT_EQ(mc.calls, 1);
}

// Branch: a team with the same shape is already present, so it is returned as
// is and nothing is pushed onto the list.
TEST_F(SymTeamObtainTest, MatchingTeam_ReturnsExistingWithoutCreating) {
  ncclTeam team = MakeTeam(2, 0, 1);
  ncclDevrTeam* first = nullptr;
  ASSERT_EQ(Obtain(comm, team, false, &first), ncclSuccess);

  ncclDevrTeam* second = nullptr;
  ASSERT_EQ(Obtain(comm, team, false, &second), ncclSuccess);
  EXPECT_EQ(second, first);
  EXPECT_EQ(comm->devrState.teamHead, first);
  EXPECT_EQ(first->next, nullptr);  // still one entry
}

// Branch: the list walk. A team differing in any of the three fields is not a
// match, so the walk continues and a new team is pushed in front.
TEST_F(SymTeamObtainTest, NonMatchingTeam_WalksListThenCreates) {
  ncclDevrTeam* existing = nullptr;
  ASSERT_EQ(Obtain(comm, MakeTeam(2, 0, 1), false, &existing), ncclSuccess);

  ncclDevrTeam* created = nullptr;
  ASSERT_EQ(Obtain(comm, MakeTeam(2, 0, 4), false, &created), ncclSuccess);  // different stride
  EXPECT_NE(created, existing);
  EXPECT_EQ(comm->devrState.teamHead, created);
  EXPECT_EQ(created->next, existing);
}

// Branch: multimem is already satisfied on the matched team, so it is returned
// without entering the multicast setup at all.
TEST_F(SymTeamObtainTest, MultimemAlreadyBound_ReturnsExisting) {
  ncclTeam team = MakeTeam(2, 0, 1);
  ncclDevrTeam* first = nullptr;
  ASSERT_EQ(Obtain(comm, team, false, &first), ncclSuccess);
  first->mcPartition.ptr = reinterpret_cast<void*>(0x1000);  // pretend multicast is bound

  ncclDevrTeam* second = nullptr;
  EXPECT_EQ(Obtain(comm, team, /*multimem=*/true, &second), ncclSuccess);
  EXPECT_EQ(second, first);
}

// Branch: multimem asked for on a system without NVLS is rejected outright.
TEST_F(SymTeamObtainTest, MultimemWithoutNvls_ReturnsInvalidArgument) {
  comm->nvlsSupport = 0;
  ncclDevrTeam* out = nullptr;

  EXPECT_EQ(Obtain(comm, MakeTeam(2, 0, 1), /*multimem=*/true, &out), ncclInvalidArgument);
  EXPECT_EQ(comm->devrState.teamHead, nullptr);  // the new team was freed, not linked
}

// Branch: outTeam is optional -- callers that only want the team created can
// pass null.
TEST_F(SymTeamObtainTest, NullOutTeam_StillCreatesAndLinks) {
  EXPECT_EQ(Obtain(comm, MakeTeam(2, 0, 1), false, nullptr), ncclSuccess);
  EXPECT_NE(comm->devrState.teamHead, nullptr);
}

// Boundary: a single-rank team is just ourselves.
TEST_F(SymTeamObtainTest, SingleRankTeam_ListsSelfOnly) {
  ncclDevrTeam* out = nullptr;
  ASSERT_EQ(Obtain(comm, MakeTeam(1, 0, 1), false, &out), ncclSuccess);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(out->worldRankList[0], comm->rank);
}


// ---------------------------------------------------------------------------
// symTeamDestroyAll empties devrState.teamHead, unbinding every memory from a
// team that has a multicast partition first. Since 2.32.6 the multicast VA and
// handle are torn down by ncclMcGroupDestroy (src/multicast.cc), which is behind
// `#if CUDART_VERSION >= 12010` and so not compiled on HIP: no team here reaches
// cuMemUnmap/cuMemAddressFree/cuMemRelease directly any more. The assertions
// are on the resulting state and on which driver calls were (not) made.

class SymTeamDestroyAllTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->devrState.bigSize = 1u << 20;
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }

  // Teams are freed by the unit under test, so they must be malloc'd. nRanks is
  // 1 because worldRankList is a flexible array member.
  ncclDevrTeam* PushTeam(void* mcBasePtr) {
    auto* t = static_cast<ncclDevrTeam*>(calloc(1, sizeof(ncclDevrTeam) + sizeof(int)));
    t->team.nRanks = 1;
    t->mcPartition.ptr = mcBasePtr;  // mcGroup stays null, as for a team sharing the NVLS group
    t->next = comm->devrState.teamHead;
    comm->devrState.teamHead = t;
    return t;
  }
};

// Branch: an empty list, so the loop body never runs.
TEST_F(SymTeamDestroyAllTest, EmptyList_DoesNothing) {
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });

  symTeamDestroyAll(comm);
  EXPECT_EQ(comm->devrState.teamHead, nullptr);
  EXPECT_EQ(unmap.calls, 0);
}

// Branch: teams without a multicast mapping are freed without touching the
// driver.
TEST_F(SymTeamDestroyAllTest, PlainTeams_FreedWithoutDriverCalls) {
  PushTeam(nullptr);
  PushTeam(nullptr);
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  ScopedHook addrFree(g_hipMemAddressFree, [](void*, size_t) { return hipSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  symTeamDestroyAll(comm);
  EXPECT_EQ(comm->devrState.teamHead, nullptr);
  EXPECT_EQ(unmap.calls, 0);
  EXPECT_EQ(addrFree.calls, 0);
  EXPECT_EQ(release.calls, 0);
}

// Branch: a team with a multicast partition. Its mapping belongs to the
// (here null) mcGroup and is released by ncclMcGroupDestroy, compiled out on
// HIP, so the team is freed without any direct unmap, VA free or handle release.
TEST_F(SymTeamDestroyAllTest, MulticastTeam_FreedWithoutDirectDriverTeardown) {
  PushTeam(reinterpret_cast<void*>(0x400000));
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  ScopedHook addrFree(g_hipMemAddressFree, [](void*, size_t) { return hipSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  EXPECT_EQ(symTeamDestroyAll(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.teamHead, nullptr);
  EXPECT_EQ(unmap.calls, 0);
  EXPECT_EQ(addrFree.calls, 0);
  EXPECT_EQ(release.calls, 0);
}

// Branch: the per-memory unbind loop. Every live memory is unbound from the
// team before its mapping goes away, but the memories themselves are owned by
// devrState.memHead and must survive.
TEST_F(SymTeamDestroyAllTest, MulticastTeam_UnbindsMemoriesWithoutFreeingThem) {
  ncclDevrMemory second{};
  ncclDevrMemory first{};
  first.next = &second;
  comm->devrState.memHead = &first;
  comm->nvlsSupport = 1;
  PushTeam(reinterpret_cast<void*>(0x400000));
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  // Kept as a guard: should a teardown path ever reach it again, the default
  // DefaultMemAddressFree would munmap() the fabricated 0x400000 for real, and
  // test/host links -no-pie, where 0x400000 is the ELF text base.
  ScopedHook addrFree(g_hipMemAddressFree, [](void*, size_t) { return hipSuccess; });

  symTeamDestroyAll(comm);
  EXPECT_EQ(comm->devrState.teamHead, nullptr);
  EXPECT_EQ(comm->devrState.memHead, &first);  // memories are not this function's to free
  EXPECT_EQ(first.next, &second);
}

// A mixed list: the walk frees both teams, and neither reaches the driver.
TEST_F(SymTeamDestroyAllTest, MixedList_FreesEveryTeamWithoutDriverCalls) {
  PushTeam(nullptr);
  PushTeam(reinterpret_cast<void*>(0x400000));
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  ScopedHook addrFree(g_hipMemAddressFree, [](void*, size_t) { return hipSuccess; });

  EXPECT_EQ(symTeamDestroyAll(comm), ncclSuccess);
  EXPECT_EQ(comm->devrState.teamHead, nullptr);
  EXPECT_EQ(unmap.calls, 0);
  EXPECT_EQ(addrFree.calls, 0);
}


// ---------------------------------------------------------------------------
// ncclDevrWinRegEnabled is what every per-capability gate asks; the CFT and
// ncclPutSignal suites fake it, so the real mapping is pinned here. GIN_ONLY keeps
// only GIN, whatever it is combined with; any other flags keep every capability.

TEST(DevrWinRegEnabledTest, GinOnly_EnablesOnlyGin) {
  const struct {
    ncclDevrRegisterCapability capability;
    const char* name;
  } caps[] = {{ncclDevrRegisterGin, "Gin"},
              {ncclDevrRegisterLsa, "Lsa"},
              {ncclDevrRegisterCft, "Cft"},
              {ncclDevrRegisterRma, "Rma"}};
  for (const int winFlags : {NCCL_WIN_DEFAULT, NCCL_WIN_COLL_SYMMETRIC, NCCL_WIN_CFT_COUNTED, NCCL_WIN_GIN_ONLY,
                             NCCL_WIN_GIN_ONLY | NCCL_WIN_CFT_COUNTED}) {
    const bool ginOnly = (winFlags & NCCL_WIN_GIN_ONLY) != 0;
    for (const auto& cap : caps) {
      const bool expected = !ginOnly || cap.capability == ncclDevrRegisterGin;
      EXPECT_EQ(ncclDevrWinRegEnabled(winFlags, cap.capability), expected)
          << "winFlags=0x" << std::hex << winFlags << " capability=" << cap.name;
    }
  }
}


// ---------------------------------------------------------------------------
// symMemoryRegisterGin publishes memory to the GIN layer. It splits on whether
// any rank contributed a CPU-backed segment: without one the whole allocation
// registers as a single device window; with one it takes the elastic path,
// which validates that every rank agrees on the segment layout and registers
// one window per segment.
//
// This suite covers the single-window path; the elastic path follows below.

// An RMA backend on the comm, with the comm's flag for whether that backend registers per segment.
static ncclRma_t g_fakeRma{};
static void UseRma(ncclComm* comm, bool multiSeg) {
  comm->rmaState.rmaProxyState.ncclRma = &g_fakeRma;
  comm->rcclMultiSegRma = multiSeg;
}

class SymMemoryRegisterGinTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrMemory mem{};
  std::vector<size_t> segmentSizes;
  std::vector<hipMemGenericAllocationHandle_t> memHandles;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 0;
    comm->nRanks = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);

    mem.primaryAddr = reinterpret_cast<void*>(0x100000);
    mem.size = 8192;
    mem.numSegments = 1;
    mem.maxGlobalNumSegments = 1;
    mem.globalHasSysmemSegment = false;
    segmentSizes.assign({8192});
    memHandles.assign(1, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
    mem.segmentSizes = segmentSizes.data();
    mem.memHandles = memHandles.data();
  }

  void TearDown() override {
    free(mem.ginSegmentInfos);
    mem.ginSegmentInfos = nullptr;
    ResetDevRuntimeMicroFakes();
  }

  // One active GIN backend of this type, over a multi-segment RMA backend.
  void UseGinBackend(ncclGinType_t ginType) {
    comm->ginState.numActiveBackends = 1;
    comm->ginState.backends[0].ginType = ginType;
    UseRma(comm, true);
  }
};

// Branch: no sysmem segment anywhere, so one device window covers the whole
// allocation and a single segment info describes it.
TEST_F(SymMemoryRegisterGinTest, NoSysmemSegment_RegistersOneDeviceWindow) {
  size_t registeredSize = 0;
  int registeredType = -1;
  bool registeredMultiSegment = true;
  ScopedHook reg(g_devrGinRegister, [&](ncclComm*, void* addr, size_t size, void*[], ncclGinWindow_t[], uint32_t[], int, bool multi,
                                    int memType) {
    EXPECT_EQ(addr, mem.primaryAddr);
    registeredSize = size;
    registeredType = memType;
    registeredMultiSegment = multi;
    return ncclSuccess;
  });
  ScopedHook multiSeg(g_devrGinRegisterMultiSeg,
                      [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                        return ncclSuccess;
                      });

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
  EXPECT_EQ(multiSeg.calls, 0);
  EXPECT_EQ(registeredSize, mem.size);  // the whole allocation, not a segment
  EXPECT_EQ(registeredType, NCCL_PTR_CUDA);
  EXPECT_FALSE(registeredMultiSegment);
  ASSERT_EQ(mem.numGinSegments, 1);
  ASSERT_NE(mem.ginSegmentInfos, nullptr);
  EXPECT_EQ(mem.ginSegmentInfos[0].segmentSize, mem.size);
  EXPECT_EQ(mem.ginSegmentInfos[0].memType, hipMemLocationTypeDevice);
}

// The multiSegment flag passed to GIN comes from the communicator-wide segment
// count, not this rank's, and the window goes through the per-segment entry.
TEST_F(SymMemoryRegisterGinTest, MultipleGlobalSegments_FlagsRegistrationMultiSegment) {
  mem.minGlobalNumSegments = 2;
  mem.maxGlobalNumSegments = 2;
  UseGinBackend(NCCL_GIN_TYPE_PROXY);
  bool registeredMultiSegment = false;
  ScopedHook plain(g_devrGinRegister,
                   [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                     return ncclSuccess;
                   });
  ScopedHook reg(g_devrGinRegisterMultiSeg,
                 [&](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool multi, int) {
                   registeredMultiSegment = multi;
                   return ncclSuccess;
                 });

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
  EXPECT_EQ(plain.calls, 0);
  EXPECT_TRUE(registeredMultiSegment);
}

// The comm's RMA multi-segment flag does not help a GIN backend that registers the window as
// one MR, so a device-only multi-segment window is left unregistered with GIN.
TEST_F(SymMemoryRegisterGinTest, MultiSegFlagOn_NonProxyGinBackend_LeavesMultiSegmentWindowUnregistered) {
  mem.minGlobalNumSegments = 2;
  mem.maxGlobalNumSegments = 2;
  UseGinBackend(NCCL_GIN_TYPE_ROCSHMEM_GDA);
  // RCCL: the register seam includes the generation array.
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSuccess;
                 });

  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.numGinSegments, 0);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);

  comm->ginState.backends[0].ginType = NCCL_GIN_TYPE_PROXY;
  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
}

// A flag from rcclMultiSegOn: per-segment registration is DMA-BUF only, so NCCL_DMABUF_ENABLE=0 leaves a
// device-only multi-segment window unregistered on the proxy backend, and DMA-BUF on registers it.
TEST_F(SymMemoryRegisterGinTest, MultiSegOnFlag_RegistersOnlyWithDmaBuf) {
  mem.minGlobalNumSegments = 2;
  mem.maxGlobalNumSegments = 2;
  UseGinBackend(NCCL_GIN_TYPE_PROXY);
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSuccess;
                 });

  for (int dmaBuf : {0, 1}) {
    SCOPED_TRACE(dmaBuf);
    ScopedHook loadParam(g_loadParam, [dmaBuf](const char* env, int64_t deftVal) -> int64_t {
      std::string key = env;
      return key == "MULTI_SEGMENT_REGISTER" ? 1 : key == "DMABUF_ENABLE" ? dmaBuf : deftVal;
    });
    comm->rcclMultiSegRma = rcclMultiSegOn(true);
    EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
    EXPECT_EQ(reg.calls, dmaBuf);
    EXPECT_EQ(mem.ginSegmentInfos != nullptr, dmaBuf == 1);
  }
}

// comm->rcclMultiSegRma off (the default): a device-only multi-segment window is left
// unregistered with GIN, whatever NCCL_MULTI_SEGMENT_REGISTER says, so one such window does
// not reject every other GIN user. A GIN-only window has no fallback and still fails. A
// single-segment window still registers.
TEST_F(SymMemoryRegisterGinTest, MultiSegFlagOff_LeavesMultiSegmentWindowUnregistered) {
  // RCCL: the register seam includes the generation array.
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSuccess;
                 });

  mem.maxGlobalNumSegments = 2;
  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.numGinSegments, 0);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);
  {
    ScopedHook loadParam(g_loadParam, MultiSegRegisterOn());
    EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
    EXPECT_EQ(mem.numGinSegments, 0);
  }
  EXPECT_EQ(reg.calls, 0);

  mem.winFlags = NCCL_WIN_GIN_ONLY;
  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclInvalidUsage);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);

  mem.winFlags = 0;
  mem.maxGlobalNumSegments = 1;
  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
}

// A GIN-only window is still registered with GIN.
TEST_F(SymMemoryRegisterGinTest, GinOnlyWindow_RegistersWithGin) {
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSuccess;
                 });

  mem.winFlags = NCCL_WIN_GIN_ONLY;
  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
}

// Branch: the GIN registration fails, so the segment infos built for it are
// released again. 2.31 builds them before registering, so the count they were
// built from stays behind -- only the array is given back.
TEST_F(SymMemoryRegisterGinTest, RegisterFails_ReturnsErrorWithoutSegmentInfo) {
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSystemError;
                 });

  EXPECT_NE(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);
  EXPECT_EQ(mem.numGinSegments, 1);
}

// Branch: the segment-info allocation fails, which in 2.31 is before the
// registration rather than after it -- so nothing is registered at all.
TEST_F(SymMemoryRegisterGinTest, SegmentInfoAllocFails_ReturnsError) {
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSuccess; });
  ScopedCallocFailure callocFail;  // fail the next ncclCalloc

  EXPECT_NE(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);
}


// ---------------------------------------------------------------------------
// symMemoryRegisterGin, elastic path: taken when some rank contributed a
// CPU-backed segment. Every rank must agree on the segment layout, so it checks
// the count locally, all-gathers the sizes to check those too, then registers
// one window per segment at its own offset. A failure part-way through
// deregisters the windows already made.

class SymMemoryRegisterGinElasticTest : public SymMemoryRegisterGinTest {
protected:
  std::vector<size_t> gathered;  // what the all-gather hook publishes back

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    SymMemoryRegisterGinTest::SetUp();
    comm->nRanks = 2;
    mem.globalHasSysmemSegment = true;
    mem.numSegments = 2;
    mem.maxGlobalNumSegments = 2;
    segmentSizes.assign({4096, 8192});
    memHandles.assign(2, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
    mem.segmentSizes = segmentSizes.data();
    mem.memHandles = memHandles.data();
  }

  // Every rank reports the same layout, which is what the checks require.
  std::function<ncclResult_t(void*, void*, int)> AgreeingAllGather() {
    return [this](void*, void* buf, int) {
      auto* sizes = static_cast<size_t*>(buf);
      for (int r = 0; r < comm->nRanks; r++) {
        for (int s = 0; s < mem.maxGlobalNumSegments; s++) {
          sizes[r * mem.maxGlobalNumSegments + s] = segmentSizes[s];
        }
      }
      return ncclSuccess;
    };
  }
};

// Branch: this rank's segment count disagrees with the communicator's, rejected
// before any all-gather.
TEST_F(SymMemoryRegisterGinElasticTest, SegmentCountMismatch_ReturnsInvalidUsage) {
  mem.numSegments = 1;  // comm-wide max is 2
  ScopedHook gather(g_devrBootstrapAllGather, [](void*, void*, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclInvalidUsage);
  EXPECT_EQ(gather.calls, 0);
}

// The happy path: one window per segment, each at its own running offset and
// with the pointer type its location implies.
TEST_F(SymMemoryRegisterGinElasticTest, AgreeingRanks_RegistersOneWindowPerSegment) {
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     if (prop) {
                       *prop = hipMemAllocationProp{};
#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
                       prop->location.type = kLocHost;
#else
                       prop->location.type = kLocHostNuma;
#endif
                     }
                     return hipSuccess;
                   });
  std::vector<uintptr_t> addrs;
  std::vector<size_t> sizes;
  std::vector<int> types;
  ScopedHook reg(g_devrGinRegister,
                 [&](ncclComm*, void* addr, size_t size, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int memType) {
                   addrs.push_back(reinterpret_cast<uintptr_t>(addr));
                   sizes.push_back(size);
                   types.push_back(memType);
                   return ncclSuccess;
                 });

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  ASSERT_EQ(reg.calls, 2);
  const uintptr_t base = reinterpret_cast<uintptr_t>(mem.primaryAddr);
  EXPECT_EQ(addrs[0], base);
  EXPECT_EQ(addrs[1], base + 4096);  // advanced by the first segment's size
  EXPECT_EQ(sizes[0], 4096u);
  EXPECT_EQ(sizes[1], 8192u);
  EXPECT_EQ(types[0],
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
            NCCL_PTR_CUDA);  // DMA-BUF MR; NCCL_PTR_HOST would ibv_reg_mr and EFAULT
  EXPECT_EQ(types[1], NCCL_PTR_CUDA);
#else
            NCCL_PTR_HOST);  // host-NUMA segments register as host
  EXPECT_EQ(types[1], NCCL_PTR_HOST);
#endif
  EXPECT_EQ(mem.numGinSegments, 2);
}

// A device-backed segment on the elastic path still registers as device memory,
// so the pointer type follows the segment rather than the path.
TEST_F(SymMemoryRegisterGinElasticTest, DeviceSegment_RegistersAsCudaPointer) {
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  std::vector<int> types;
  ScopedHook reg(g_devrGinRegister,
                 [&](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int memType) {
                   types.push_back(memType);
                   return ncclSuccess;
                 });

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);  // props fake reports device
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], NCCL_PTR_CUDA);
}

// The hybrid path keeps one window per segment whatever comm->rcclMultiSegRma says.
TEST_F(SymMemoryRegisterGinElasticTest, MultiSegFlagIgnored_RegistersOneWindowPerSegment) {
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  for (bool multiSeg : {true, false}) {
    SCOPED_TRACE(multiSeg);
    UseRma(comm, multiSeg);
    std::vector<size_t> sizes;
    // RCCL: the register seam includes the generation array.
    ScopedHook reg(g_devrGinRegister,
                   [&](ncclComm*, void*, size_t size, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                     sizes.push_back(size);
                     return ncclSuccess;
                   });

    ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
    ASSERT_EQ(reg.calls, 2);
    EXPECT_EQ(sizes[0], 4096u);
    EXPECT_EQ(sizes[1], 8192u);
    EXPECT_EQ(mem.numGinSegments, 2);
    free(mem.ginSegmentInfos);
    mem.ginSegmentInfos = nullptr;
  }
}

#if !defined(__HIP_PLATFORM_AMD__) || NCCL_CUMEM_HOST_GATE
// An imported host segment reads as device here; with the owner's fd it must still
// register as HOST_NUMA. ncclGinRegister finds that fd by VA.
TEST_F(SymMemoryRegisterGinElasticTest, HostOwnerFd_RegistersWithHostNumaType) {
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  int ownerFds[2] = {-1, 42};
  mem.hostOwnerFds = ownerFds;

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);  // props fake reports device
  mem.hostOwnerFds = nullptr;
  EXPECT_EQ(mem.ginSegmentInfos[0].memType, hipMemLocationTypeDevice);
  EXPECT_EQ(mem.ginSegmentInfos[1].memType, kLocHostNuma);
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
// One host segment is not maxGlobalNumSegments > 1. needDmabuf still has to
// be true or ncclGinRegister falls through to ibv_reg_mr on the host VMM pointer.
TEST_F(SymMemoryRegisterGinElasticTest, SingleHostSegment_RequiresDmabuf) {
  mem.numSegments = 1;
  mem.maxGlobalNumSegments = 1;
  segmentSizes.assign({4096});
  mem.segmentSizes = segmentSizes.data();
  memHandles.assign(1, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
  mem.memHandles = memHandles.data();

  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     if (prop) {
                       *prop = hipMemAllocationProp{};
                       prop->location.type = kLocHost;
                     }
                     return hipSuccess;
                   });
  std::vector<bool> needDmabuf;
  // RCCL: the register seam includes the generation array.
  ScopedHook reg(g_devrGinRegister,
                 [&](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool dmabuf, int) {
                   needDmabuf.push_back(dmabuf);
                   return ncclSuccess;
                 });

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  ASSERT_EQ(needDmabuf.size(), 1u);
  EXPECT_TRUE(needDmabuf[0]);
  // ptrType and needDmabuf are decided before this write. The put-fence
  // compares memType to HOST_NUMA, so the recorded type is the contract.
  EXPECT_EQ(mem.ginSegmentInfos[0].memType, kLocHostNuma);
}

// Host VMM has no ibv_reg_mr fallback, so NCCL_DMABUF_ENABLE=0 must fail before any GIN registration.
TEST_F(SymMemoryRegisterGinElasticTest, HostSegment_DmabufDisabled_FailsClosed) {
  mem.numSegments = 1;
  mem.maxGlobalNumSegments = 1;
  segmentSizes.assign({4096});
  mem.segmentSizes = segmentSizes.data();
  memHandles.assign(1, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
  mem.memHandles = memHandles.data();

  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "DMABUF_ENABLE" ? 0 : deftVal;
  });
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     if (prop) {
                       *prop = hipMemAllocationProp{};
                       prop->location.type = kLocHost;
                     }
                     return hipSuccess;
                   });
  // RCCL: the register seam includes the generation array.
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSuccess;
                 });

  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclInvalidUsage);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);
}

// A peer's imported host segment reads as device here, but the window holds host VMM,
// so this rank must reject too rather than enter the collective register alone.
TEST_F(SymMemoryRegisterGinElasticTest, ImportedHostSegment_DmabufDisabled_FailsClosed) {
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "DMABUF_ENABLE" ? 0 : deftVal;
  });
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  // RCCL: the register seam includes the generation array.
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ncclSuccess;
                 });

  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclInvalidUsage);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);
}

// The host owner asks for DMA-BUF, so a peer that sees the imported segment as device must
// ask too, or only the owner fails the DMA-BUF support check before the collective register.
TEST_F(SymMemoryRegisterGinElasticTest, ImportedHostSegment_RequestsDmabufLikeTheOwner) {
  mem.numSegments = 1;
  mem.maxGlobalNumSegments = 1;
  segmentSizes.assign({4096});
  mem.segmentSizes = segmentSizes.data();
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  std::vector<bool> needDmabuf;
  // RCCL: the register seam includes the generation array.
  ScopedHook reg(g_devrGinRegister,
                 [&](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool dmabuf, int) {
                   needDmabuf.push_back(dmabuf);
                   return ncclSuccess;
                 });

  ASSERT_EQ(symMemoryRegisterGin(comm, &mem), ncclSuccess);  // props fake reports device
  ASSERT_EQ(needDmabuf.size(), 1u);
  EXPECT_TRUE(needDmabuf[0]);
}
#endif

// Branch: another rank reports a different segment size, so the layout check
// rejects it after the gather.
TEST_F(SymMemoryRegisterGinElasticTest, SizeMismatchAcrossRanks_ReturnsInvalidUsage) {
  ScopedHook gather(g_devrBootstrapAllGather, [this](void*, void* buf, int) {
    auto* sizes = static_cast<size_t*>(buf);
    for (int r = 0; r < comm->nRanks; r++) {
      for (int s = 0; s < mem.maxGlobalNumSegments; s++) {
        sizes[r * mem.maxGlobalNumSegments + s] = segmentSizes[s];
      }
    }
    sizes[1 * mem.maxGlobalNumSegments + 0] = 999;  // rank 1 disagrees on segment 0
    return ncclSuccess;
  });
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterGin(comm, &mem), ncclInvalidUsage);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: reading a segment's allocation properties fails. 2.31 checks the
// cross-rank layout (which is what gathers) before building the segment infos
// that read those properties, so the gather is already behind us here.
TEST_F(SymMemoryRegisterGinElasticTest, PropertiesFail_ReturnsErrorAfterGathering) {
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp*, hipMemGenericAllocationHandle_t) { return hipErrorInvalidValue; });
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSuccess; });

  EXPECT_NE(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(reg.calls, 0);  // no segment ever became registerable
}

// Branch: the all-gather itself fails.
TEST_F(SymMemoryRegisterGinElasticTest, AllGatherFails_ReturnsError) {
  ScopedHook gather(g_devrBootstrapAllGather, [](void*, void*, int) { return ncclSystemError; });
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSuccess; });

  EXPECT_NE(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: the rollback. The second segment fails to register, so the first --
// already registered -- must be deregistered rather than leaked.
TEST_F(SymMemoryRegisterGinElasticTest, SecondSegmentFails_DeregistersTheFirst) {
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  int registered = 0;
  ScopedHook reg(g_devrGinRegister,
                 [&](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                   return ++registered == 2 ? ncclSystemError : ncclSuccess;
                 });
  ScopedHook dereg(g_devrGinDeregister, [](ncclComm*, void*[], uint32_t const[]) { return ncclSuccess; });

  EXPECT_NE(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 2);
  EXPECT_EQ(dereg.calls, 2);  // first segment plus the part-way failing one
  EXPECT_EQ(mem.ginSegmentInfos, nullptr);
}

// The rollback must hand each segment's deregister the generation stamps its
// register wrote, or ncclGinDeregister skips (or wrongly releases) the window.
TEST_F(SymMemoryRegisterGinElasticTest, SecondSegmentFails_DeregisterSeesRegisterStamps) {
  ScopedHook gather(g_devrBootstrapAllGather, AgreeingAllGather());
  uint32_t nextStamp = 7;
  ScopedHook reg(g_devrGinRegister,
                 [&](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t gens[], int, bool, int) {
                   gens[0] = nextStamp++;
                   return nextStamp == 9 ? ncclSystemError : ncclSuccess;  // the second segment fails
                 });
  std::vector<uint32_t> deregStamps;
  ScopedHook dereg(g_devrGinDeregister, [&](ncclComm*, void*[], uint32_t const gens[]) {
    deregStamps.push_back(gens[0]);
    return ncclSuccess;
  });

  EXPECT_NE(symMemoryRegisterGin(comm, &mem), ncclSuccess);
  ASSERT_EQ(deregStamps.size(), 2u);
  EXPECT_EQ(deregStamps[0], 7u);
  EXPECT_EQ(deregStamps[1], 8u);
}


// ---------------------------------------------------------------------------
// symMemoryRegisterRma connects the RMA proxy if it is not up yet, then
// registers the memory with it. Both steps are NCCLCHECK'd, so the only
// branches are their two failure arms.

class SymMemoryRegisterRmaTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrMemory mem{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->nRanks = 2;
    mem.primaryAddr = reinterpret_cast<void*>(0x100000);
    mem.size = 8192;
    // Without comm->rcclMultiSegRma only a communicator-wide single-segment layout registers with the proxy.
    mem.maxGlobalNumSegments = 1;
    mem.minGlobalNumSegments = 1;
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }
};

// The happy path: connect first, then register the whole allocation into the
// memory's own RMA window array.
TEST_F(SymMemoryRegisterRmaTest, Succeeds_ConnectsThenRegisters) {
  int order = 0, connectOrder = 0, registerOrder = 0;
  void* registeredAddr = nullptr;
  size_t registeredSize = 0;
  void** registeredWins = nullptr;
  ScopedHook connect(g_devrRmaProxyConnectOnce, [&](ncclComm*) {
    connectOrder = ++order;
    return ncclSuccess;
  });
  ScopedHook reg(g_devrRmaProxyRegister, [&](ncclComm*, void* addr, size_t size, void* wins[]) {
    registerOrder = ++order;
    registeredAddr = addr;
    registeredSize = size;
    registeredWins = wins;
    return ncclSuccess;
  });
  ScopedHook multiSeg(g_devrRmaProxyRegisterMultiSeg, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(multiSeg.calls, 0);  // a single-segment window keeps the plain registration
  EXPECT_EQ(connectOrder, 1);
  EXPECT_EQ(registerOrder, 2);
  EXPECT_EQ(registeredAddr, mem.primaryAddr);
  EXPECT_EQ(registeredSize, mem.size);
  EXPECT_EQ(registeredWins, mem.rmaHostWins);
}

// Branch: with comm->rcclMultiSegRma off (the default) a multi-segment layout
// still brings the proxy up but registers nothing.
TEST_F(SymMemoryRegisterRmaTest, MultiSegFlagOff_ConnectsWithoutRegistering) {
  mem.maxGlobalNumSegments = 2;
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(connect.calls, 1);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: a GIN-only window is not registered for RMA, so the proxy is neither
// connected nor handed the memory.
TEST_F(SymMemoryRegisterRmaTest, GinOnlyWindow_SkipsConnectAndRegister) {
  mem.winFlags = NCCL_WIN_GIN_ONLY;
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(connect.calls, 0);
  EXPECT_EQ(reg.calls, 0);
}

// symMemoryUnregister: a GIN-only window took no RMA MR, so even with the proxy up
// and a non-null rmaHostWins[0] it releases nothing; an ordinary window releases it.
TEST_F(SymMemoryRegisterRmaTest, Unregister_GinOnlyWindow_SkipsRmaDeregister) {
  comm->devrState.rmaProxyEnabled = true;
  for (const bool ginOnly : {true, false}) {
    SCOPED_TRACE(ginOnly ? "GIN-only window" : "ordinary window");
    mem.winFlags = ginOnly ? NCCL_WIN_GIN_ONLY : NCCL_WIN_DEFAULT;
    mem.rmaHostWins[0] = reinterpret_cast<void*>(0x1);
    ScopedHook rmaDereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });

    symMemoryUnregister(comm, &mem);
    EXPECT_EQ(rmaDereg.calls, ginOnly ? 0 : 1);
  }
  mem.rmaHostWins[0] = nullptr;
}

// Branch: with comm->rcclMultiSegRma on a multi-segment window registers its
// whole range through the per-segment entry, so hierarchical CE puts have an RMA handle.
TEST_F(SymMemoryRegisterRmaTest, MultiSegFlagOn_RegistersWholeRange) {
  mem.maxGlobalNumSegments = 2;
  mem.minGlobalNumSegments = 2;
  UseRma(comm, true);
  void* registeredAddr = nullptr;
  size_t registeredSize = 0;
  ScopedHook plain(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegisterMultiSeg, [&](ncclComm*, void* addr, size_t size, void*[]) {
    registeredAddr = addr;
    registeredSize = size;
    return ncclSuccess;
  });

  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
  EXPECT_EQ(plain.calls, 0);
  EXPECT_EQ(registeredAddr, mem.primaryAddr);
  EXPECT_EQ(registeredSize, mem.size);
}

// Branch: a flag from rcclMultiSegOn with NCCL_MULTI_SEGMENT_REGISTER=1 stays off under NCCL_DMABUF_ENABLE=0,
// so a multi-segment window connects and skips registration; with DMA-BUF on it registers.
TEST_F(SymMemoryRegisterRmaTest, MultiSegOnFlag_RegistersOnlyWithDmaBuf) {
  mem.maxGlobalNumSegments = 2;
  mem.minGlobalNumSegments = 2;
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  for (int dmaBuf : {0, 1}) {
    SCOPED_TRACE(dmaBuf);
    ScopedHook loadParam(g_loadParam, [dmaBuf](const char* env, int64_t deftVal) -> int64_t {
      std::string key = env;
      return key == "MULTI_SEGMENT_REGISTER" ? 1 : key == "DMABUF_ENABLE" ? dmaBuf : deftVal;
    });
    UseRma(comm, rcclMultiSegOn(true));
    EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
    EXPECT_EQ(reg.calls, dmaBuf);
  }
  EXPECT_EQ(connect.calls, 2);
}

// Branch: an RMA backend without per-segment MRs leaves the comm flag off, so a uniform
// multi-segment window connects and skips registration instead of failing it.
TEST_F(SymMemoryRegisterRmaTest, BackendWithoutPerSegmentMrs_SkipsRegister) {
  mem.maxGlobalNumSegments = 2;
  mem.minGlobalNumSegments = 2;
  UseRma(comm, false);
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(connect.calls, 1);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: layouts the IB proxy would reject (unequal per-rank counts, or more
// segments than its MR table) skip RMA on every rank instead of failing the window.
TEST_F(SymMemoryRegisterRmaTest, MultiSegFlagOn_UnsupportedLayout_SkipsRegister) {
  UseRma(comm, true);
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });
  const int layouts[][2] = {{1, 2}, {2, 3}, {RCCL_IB_REG_SEG_DEFAULT + 1, RCCL_IB_REG_SEG_DEFAULT + 1}};
  for (const auto& layout : layouts) {
    mem.minGlobalNumSegments = layout[0];
    mem.maxGlobalNumSegments = layout[1];
    EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess) << layout[0] << ".." << layout[1];
  }
  EXPECT_EQ(connect.calls, 3);
  EXPECT_EQ(reg.calls, 0);

  for (int nSeg : {17, RCCL_IB_REG_SEG_DEFAULT}) {
    mem.minGlobalNumSegments = mem.maxGlobalNumSegments = nSeg;
    EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess) << nSeg;
  }
  EXPECT_EQ(reg.calls, 2) << "past 16 and the cap itself register";
}

// Branch: every rank holds every rank's segment table, so ranks x segments past the table budget skips RMA.
TEST_F(SymMemoryRegisterRmaTest, MultiSegFlagOn_TablePastTheBudget_SkipsRegister) {
  UseRma(comm, true);
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });
  mem.minGlobalNumSegments = mem.maxGlobalNumSegments = RCCL_IB_REG_SEG_DEFAULT;

  comm->nRanks = RCCL_RMA_SEG_TABLE_MAX_ENTRIES / RCCL_IB_REG_SEG_DEFAULT;
  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1) << "a table at the budget registers";

  comm->nRanks += 1;
  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1) << "one rank more skips";

  comm->nRanks = 80000;
  mem.minGlobalNumSegments = mem.maxGlobalNumSegments = 1;
  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 2) << "a single segment always registers";
}

// Branch: the comm flag needs a plugin that registers per segment, NCCL_MULTI_SEGMENT_REGISTER and DMA-BUF.
TEST(SymMultiSegOnTest, NeedsPluginSwitchAndDmaBuf) {
  EXPECT_FALSE(rcclMultiSegOn(true)) << "multi-segment off";
  {
    ScopedHook loadParam(g_loadParam, MultiSegRegisterOn());
    EXPECT_TRUE(rcclMultiSegOn(true));
    EXPECT_FALSE(rcclMultiSegOn(false)) << "a plugin that registers one MR per buffer";
  }
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    std::string key = env;
    return key == "MULTI_SEGMENT_REGISTER" ? 1 : key == "DMABUF_ENABLE" ? 0 : deftVal;
  });
  EXPECT_FALSE(rcclMultiSegOn(true)) << "DMA-BUF off registers no segments";
}

// Branch: host segments register with owner fds, which only NCCL_SYM_REUSE_SYSMEM_HANDLES=1 publishes, so a
// hybrid window skips RMA without it.
TEST_F(SymMemoryRegisterRmaTest, MultiSegFlagOn_HybridNeedsReuseSysmemHandles) {
  mem.maxGlobalNumSegments = 2;
  mem.minGlobalNumSegments = 2;
  mem.globalHasSysmemSegment = true;
  UseRma(comm, true);
  int64_t reuse = 0;
  ScopedHook loadParam(g_loadParam, [&reuse](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "SYM_REUSE_SYSMEM_HANDLES" ? reuse : deftVal;
  });
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 0);
  reuse = 1;
  EXPECT_EQ(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
}

// Branch: teardown releases a multi-segment window's RMA MR; rmaHostWins[0] is
// the witness that registration completed.
TEST_F(SymMemoryRegisterRmaTest, Unregister_MultiSegmentRegistered_DeregistersMr) {
  mem.maxGlobalNumSegments = 2;
  mem.rmaHostWins[0] = reinterpret_cast<void*>(0x1);
  comm->devrState.rmaProxyEnabled = true;
  ScopedHook dereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });

  symMemoryUnregister(comm, &mem);
  EXPECT_EQ(dereg.calls, 1);
}

// Branch: nothing was registered (=0 skip or a failed register), so teardown
// does not walk the proxy.
TEST_F(SymMemoryRegisterRmaTest, Unregister_NotRegistered_SkipsMrDeregister) {
  mem.maxGlobalNumSegments = 2;
  comm->devrState.rmaProxyEnabled = true;
  ScopedHook dereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });

  symMemoryUnregister(comm, &mem);
  EXPECT_EQ(dereg.calls, 0);
}

// Branch: the proxy is unreachable, so nothing is registered against it.
TEST_F(SymMemoryRegisterRmaTest, ConnectFails_ReturnsErrorWithoutRegistering) {
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSystemError; });
  ScopedHook reg(g_devrRmaProxyRegister,
                 [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  EXPECT_NE(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: the registration itself fails.
TEST_F(SymMemoryRegisterRmaTest, RegisterFails_ReturnsError) {
  ScopedHook reg(g_devrRmaProxyRegister,
                 [](ncclComm*, void*, size_t, void*[]) { return ncclSystemError; });

  EXPECT_NE(symMemoryRegisterRma(comm, &mem), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
}


// ---------------------------------------------------------------------------
// symMemoryObtain allocates an ncclDevrMemory, agrees a layout with the other
// ranks, reserves space, maps the LSA team, binds existing teams, registers
// with GIN/RMA where enabled, and links the result onto devrState.memHead.
//
// This suite covers the setup half: the aggregation of the all-gathered
// per-rank info, and the failure arms before anything is mapped. The
// register-and-bind half and the rollback paths follow below.

class SymMemoryObtainSetupTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> lsaRankList;
  std::vector<hipMemGenericAllocationHandle_t> memHandles;
  std::vector<ncclPeerInfo> peers;
  ncclDevrMemory* obtained = nullptr;

  // Per-rank values a test chooses; GatherReporting fills in the rest.
  struct SegmentInfo {
    int numSegments;
    bool hasSysmemSegment;
    size_t totalSize;
  };

  // Mirrors the struct symMemoryObtain all-gathers. Layout must match for the
  // hook to populate what the function then reads back. 2.31 appended
  // hostCftMode and 2.32 added registerMask and candidateRegistryId, all of
  // which every rank must agree on (or, for the registry id, which only gates
  // reuse). GatherReporting fills them with this comm's hostCftMode, the
  // register mask of each rank's winFlags (0 unless the test gives them), and
  // "no existing registration".
  struct GatheredSegmentInfo {
    int numSegments;
    bool hasSysmemSegment;
    int registerMask;
    size_t totalSize;
    int hostCftMode;
    uint64_t candidateRegistryId;
    ncclResult_t ownerFdStatus;
    bool hasPosixSegment;
  };

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 0;
    comm->nRanks = 2;
    comm->bootstrap = reinterpret_cast<void*>(0x1);
    peers.assign(2, ncclPeerInfo{});  // one host
    comm->peerInfo = peers.data();

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 0;
    devr->lsaDomainSize = devr->lsaTeamSize = 2;
    devr->nLsaTeams = 1;
    devr->bigSize = 1u << 20;
    devr->granularity = 4096;
    devr->lsaFlatBase = reinterpret_cast<void*>(0x200000);
    lsaRankList.assign({0, 1});
    devr->lsaDomainRankList = devr->lsaTeamRankList = lsaRankList.data();

    memHandles.assign(1, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
  }

  void TearDown() override {
    if (obtained != nullptr) symMemoryDestroy(comm, obtained);
    comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = nullptr;  // borrowed, not malloc'd
    ResetDevRuntimeMicroFakes();
  }

  ncclResult_t Obtain(int numSegments = 1, size_t size = 4096, bool hasSysmem = false, int winFlags = 0) {
    return symMemoryObtain(comm, memHandles.data(), numSegments, reinterpret_cast<void*>(0x100000), size,
                           winFlags, &obtained, hasSysmem);
  }

  // Publish per-rank info back through the all-gather, as peers would. The
  // buffer is sized by comm->nRanks, so clamp: a table longer than the comm
  // overflows it and corrupts the heap for whatever runs next.
  // winFlagsPerRank gives each rank's window flags (default 0 for every rank).
  std::function<ncclResult_t(void*, void*, int)> GatherReporting(std::vector<SegmentInfo> perRank,
                                                                 std::vector<int> winFlagsPerRank = {}) {
    return [this, perRank, winFlagsPerRank](void*, void* buf, int size) {
      EXPECT_EQ(size, static_cast<int>(sizeof(GatheredSegmentInfo))) << "SegmentInfo mirror drifted from dev_runtime.cc";
      auto* info = static_cast<GatheredSegmentInfo*>(buf);
      const int n = std::min(static_cast<int>(perRank.size()), comm->nRanks);
      // Ranks past the table keep zero segments/size, as before 2.32; the agreed-on
      // fields are published for every rank, since any disagreement is fatal.
      for (int r = 0; r < comm->nRanks; r++) {
        const SegmentInfo mine = r < n ? perRank[r] : SegmentInfo{};
        const int winFlags = r < static_cast<int>(winFlagsPerRank.size()) ? winFlagsPerRank[r] : 0;
        // This rank's POSIX bit comes from its own handles; peers report none.
        const bool hasPosix = r == comm->rank && info[r].hasPosixSegment;
        info[r] = GatheredSegmentInfo{mine.numSegments, mine.hasSysmemSegment,
                                      ncclDevrRegisterMaskFromWinFlags(winFlags), mine.totalSize,
                                      comm->config.hostCftMode, /*candidateRegistryId=*/UINT64_MAX, ncclSuccess,
                                      hasPosix};
      }
      return ncclSuccess;
    };
  }
};

// maxGlobalNumSegments is the max across every rank, not just ours -- a peer
// with more segments raises it.
TEST_F(SymMemoryObtainSetupTest, AggregatesMaxSegmentsAcrossRanks) {
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {3, false, 4096}}));

  ASSERT_EQ(Obtain(/*numSegments=*/1), ncclSuccess);
  EXPECT_EQ(obtained->maxGlobalNumSegments, 3);
  EXPECT_EQ(obtained->minGlobalNumSegments, 1);
  EXPECT_EQ(obtained->numSegments, 1);  // our own count is unchanged
}

// globalHasSysmemSegment is an OR across ranks: one peer with CPU-backed memory
// puts everyone on the elastic path.
TEST_F(SymMemoryObtainSetupTest, PeerSysmemSegment_SetsGlobalFlag) {
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {1, true, 4096}}));

  ASSERT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/false), ncclSuccess);
  EXPECT_FALSE(obtained->hasSysmemSegment);       // ours
  EXPECT_TRUE(obtained->globalHasSysmemSegment);  // the communicator's
}

// No rank reporting sysmem leaves the flag clear.
TEST_F(SymMemoryObtainSetupTest, NoSysmemAnywhere_LeavesGlobalFlagClear) {
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {1, false, 4096}}));

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_FALSE(obtained->globalHasSysmemSegment);
}

// lsaMin/MaxSize come from the LSA slice of the gathered info, so asymmetric
// peer sizes widen the range the space allocation has to cover.
TEST_F(SymMemoryObtainSetupTest, AsymmetricPeerSizes_TrackMinAndMax) {
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {2, false, 16384}}));
  int64_t allocSize = 0;
  ScopedHook alloc(g_devrSpaceAlloc, [&](ncclSpace*, int64_t, int64_t size, int, int64_t* out) {
    allocSize = size;
    *out = 0;
    return ncclSuccess;
  });

  ASSERT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096), ncclSuccess);
  EXPECT_EQ(obtained->lsaMinSize, 4096u);
  EXPECT_EQ(obtained->lsaMaxSize, 16384u);
  EXPECT_EQ(obtained->lsaNumSegments[1], 2);  // the peer's count, from its slice
  EXPECT_EQ(allocSize, 16384);                // reserved for the largest LSA rank
  ncclDevrWindow win{};
  win.memory = obtained;
  win.size = 16384;
  EXPECT_EQ(ncclDevrWindowLsaMinSize(&win), 4096u);
}

// Branch: ranks disagree on the window's register mask. A GIN-only rank would skip the
// LSA all-gather and barrier its peers enter and hang them, so every rank must refuse
// before allocating or mapping anything, whichever side is GIN-only.
TEST_F(SymMemoryObtainSetupTest, MismatchedGinOnlyWinFlags_RejectedBeforeAllocating) {
  for (const bool selfGinOnly : {true, false}) {
    SCOPED_TRACE(selfGinOnly ? "self GIN-only, peer default" : "self default, peer GIN-only");
    const int selfFlags = selfGinOnly ? NCCL_WIN_GIN_ONLY : NCCL_WIN_DEFAULT;
    const int peerFlags = selfGinOnly ? NCCL_WIN_DEFAULT : NCCL_WIN_GIN_ONLY;
    ScopedHook gather(g_devrBootstrapAllGather,
                      GatherReporting({{1, false, 4096}, {1, false, 4096}}, {selfFlags, peerFlags}));
    ScopedHook alloc(g_devrSpaceAlloc, [](ncclSpace*, int64_t, int64_t, int, int64_t* out) {
      *out = 0;
      return ncclSuccess;
    });
    ScopedHook lsaGather(g_devrBootstrapIntraNodeAllGather,
                         [](void*, int*, int, int, void*, int) { return ncclSuccess; });

    EXPECT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/false, selfFlags), ncclInvalidUsage);
    EXPECT_EQ(gather.calls, 1);
    EXPECT_EQ(alloc.calls, 0);
    EXPECT_EQ(lsaGather.calls, 0);
    EXPECT_EQ(obtained, nullptr);
    EXPECT_EQ(comm->devrState.memHead, nullptr);
  }
}

// Branch: the space allocation fails, so nothing is mapped or linked.
TEST_F(SymMemoryObtainSetupTest, SpaceAllocFails_ReturnsErrorWithoutLinking) {
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {1, false, 4096}}));
  ScopedHook alloc(g_devrSpaceAlloc,
                   [](ncclSpace*, int64_t, int64_t, int, int64_t*) { return ncclSystemError; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Branch: the all-gather fails before any aggregation happens.
TEST_F(SymMemoryObtainSetupTest, AllGatherFails_ReturnsErrorWithoutLinking) {
  ScopedHook gather(g_devrBootstrapAllGather, [](void*, void*, int) { return ncclSystemError; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Branch: populating our own segment sizes fails.
// NCCL 2.32 moved segment-size population after the all-gather (a rank must first learn whether every
// rank can reuse an existing registration), so the gather now runs once before the failure.
TEST_F(SymMemoryObtainSetupTest, PopulateSegmentSizesFails_ReturnsError) {
  ScopedHook populate(g_devrPopulateSegmentSizes,
                      [](ncclDevrMemory*, int) { return ncclSystemError; });
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {1, false, 4096}}));

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(populate.calls, 1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Branch: the very first allocation fails, before any member is written.
TEST_F(SymMemoryObtainSetupTest, MemoryAllocFails_ReturnsErrorWithoutLinking) {
  ScopedCallocFailure callocFail;  // fail the next ncclCalloc
  ScopedHook gather(g_devrBootstrapAllGather, [](void*, void*, int) { return ncclSuccess; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(gather.calls, 0);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}


// ---------------------------------------------------------------------------
// symMemoryObtain, second half: once space is reserved and the LSA team mapped,
// bind every existing team, register with GIN or RMA where enabled, and link
// the memory onto devrState.memHead.

class SymMemoryObtainRegisterTest : public SymMemoryObtainSetupTest {
protected:
  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    SymMemoryObtainSetupTest::SetUp();
    // Every rank agrees on one 4096-byte segment unless a test says otherwise.
    agreeing = GatherReporting({{1, false, 4096}, {1, false, 4096}, {1, false, 4096}, {1, false, 4096}});
  }

  std::function<ncclResult_t(void*, void*, int)> agreeing;
};

// Branch: a caller with no VA of its own gets the LSA mapping instead --
// lsaFlatBase advanced by our slot in the flat space, plus our offset.
TEST_F(SymMemoryObtainRegisterTest, NullPrimaryAddr_DerivesFromLsaMapping) {
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook alloc(g_devrSpaceAlloc, [](ncclSpace*, int64_t, int64_t, int, int64_t* out) {
    *out = 8192;
    return ncclSuccess;
  });

  ASSERT_EQ(symMemoryObtain(comm, memHandles.data(), 1, /*memAddr=*/nullptr, 4096, 0, &obtained, false), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(obtained->primaryAddr,
            static_cast<char*>(devr->lsaFlatBase) + devr->lsaDomainSelf * devr->bigSize + 8192);
}

// Branch: a caller that supplied a VA keeps it.
TEST_F(SymMemoryObtainRegisterTest, CallerPrimaryAddr_IsKept) {
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_EQ(obtained->primaryAddr, reinterpret_cast<void*>(0x100000));
}

// Branch: GIN is on, so the memory is registered with it.
TEST_F(SymMemoryObtainRegisterTest, GinEnabled_RegistersWithGin) {
  comm->devrState.ginEnabled = true;
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSuccess; });

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
}

// Branch: GIN is off, so registration is skipped and the segment count is
// provisionally 1 -- recomputed later if GIN is activated.
TEST_F(SymMemoryObtainRegisterTest, GinDisabled_DefaultsToOneSegment) {
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSuccess; });

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(obtained->numGinSegments, 1);
}

// Branch: the proxy is available and the layout is single segment, so RMA
// registration runs. 2.31 asks rma.cc's ncclRmaProxyEnabled, which this binary
// compiles real, so the test drives that predicate's terms rather than stubbing
// its answer.
TEST_F(SymMemoryObtainRegisterTest, RmaProxyAvailable_RegistersWithRma) {
  RmaProxyTerms(comm, true);
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_TRUE(comm->devrState.rmaProxyEnabled);  // cached for the teardown path
  EXPECT_EQ(reg.calls, 1);
}

// Branch: the proxy is unavailable, so the whole arm is skipped.
TEST_F(SymMemoryObtainRegisterTest, RmaProxyUnavailable_LeavesRmaProxyDisabled) {
  RmaProxyTerms(comm, false);
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_FALSE(comm->devrState.rmaProxyEnabled);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: the proxy is enabled but the layout is multi-segment, which RMA does
// not handle -- so the flag is set while registration is skipped.
TEST_F(SymMemoryObtainRegisterTest, RmaEnabledButMultiSegment_SkipsRegistration) {
  RmaProxyTerms(comm, true);
  ScopedHook gather(g_devrBootstrapAllGather,
                    GatherReporting({{1, false, 4096}, {2, false, 4096}, {1, false, 4096}, {1, false, 4096}}));
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_TRUE(comm->devrState.rmaProxyEnabled);
  EXPECT_EQ(obtained->maxGlobalNumSegments, 2);
  EXPECT_EQ(reg.calls, 0);
}

// Owner-fd failures are rank-local, so a hybrid window re-gathers them before the
// collective GIN registration: a peer's failure fails this rank before it registers.
TEST_F(SymMemoryObtainRegisterTest, PeerOwnerFdFailure_FailsBeforeGinRegistration) {
  comm->devrState.ginEnabled = true;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  auto hybrid = GatherReporting({{1, true, 4096}, {1, false, 4096}});
  int gathers = 0;
  ScopedHook gather(g_devrBootstrapAllGather, [&](void* state, void* buf, int size) {
    if (gathers++ == 0) return hybrid(state, buf, size);
    static_cast<GatheredSegmentInfo*>(buf)[1].ownerFdStatus = ncclSystemError;
    return ncclSuccess;
  });
  ScopedHook reg(g_devrGinRegister, [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool,
                                       int) { return ncclSuccess; });

  EXPECT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/true), ncclSystemError);
  EXPECT_EQ(gathers, 2);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Without GIN or the RMA proxy the next team setup or window is still collective, so a peer's
// owner-fd failure must fail this rank too rather than leave the peer waiting.
TEST_F(SymMemoryObtainRegisterTest, HybridWithoutGinOrRma_StillAgreesOnOwnerFdStatus) {
  RmaProxyTerms(comm, false);
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  auto hybrid = GatherReporting({{1, true, 4096}, {1, false, 4096}});
  int gathers = 0;
  ScopedHook gather(g_devrBootstrapAllGather, [&](void* state, void* buf, int size) {
    if (gathers++ == 0) return hybrid(state, buf, size);
    static_cast<GatheredSegmentInfo*>(buf)[1].ownerFdStatus = ncclSystemError;
    return ncclSuccess;
  });

  EXPECT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/true), ncclSystemError);
  EXPECT_EQ(gathers, 2);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Reuse off fetches no owner fd, so there is nothing to agree on and no second gather.
TEST_F(SymMemoryObtainRegisterTest, HybridReuseOff_SkipsOwnerFdGather) {
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 0));
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, true, 4096}, {1, false, 4096}}));

  ASSERT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/true), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
}

// With MNNVL (which cross-clique P2P implies) an LSA domain is a fabric clique, and a cross-host refusal is agreed only
// inside it. A device-only LSA window with a POSIX-shared segment (the props fake's default) re-gathers the status, so
// a refusal in another clique fails this rank too.
TEST_F(SymMemoryObtainRegisterTest, Mnnvl_PeerDomainRefusalFailsThisRank) {
  comm->MNNVL = 1;
  auto deviceOnly = GatherReporting({{1, false, 4096}, {1, false, 4096}});
  int gathers = 0;
  ScopedHook gather(g_devrBootstrapAllGather, [&](void* state, void* buf, int size) {
    if (gathers++ == 0) return deviceOnly(state, buf, size);
    static_cast<GatheredSegmentInfo*>(buf)[1].ownerFdStatus = ncclInvalidUsage;
    return ncclSuccess;
  });

  EXPECT_EQ(Obtain(), ncclInvalidUsage);
  EXPECT_EQ(gathers, 2);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Only a POSIX-shared segment can be refused across hosts, so an all-FABRIC MNNVL LSA window adds no status gather.
TEST_F(SymMemoryObtainRegisterTest, Mnnvl_FabricOnlyLsaWindowSkipsStatusGather) {
  comm->MNNVL = 1;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     *prop = hipMemAllocationProp{};
                     prop->location.type = hipMemLocationTypeDevice;
                     prop->requestedHandleTypes = kFabricHandle;
                     return hipSuccess;
                   });
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {1, false, 4096}}));

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
}

// A peer's POSIX segment is enough: its domain may refuse, so this all-FABRIC rank still re-gathers the status.
TEST_F(SymMemoryObtainRegisterTest, Mnnvl_PeerPosixSegmentKeepsStatusGather) {
  comm->MNNVL = 1;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     *prop = hipMemAllocationProp{};
                     prop->location.type = hipMemLocationTypeDevice;
                     prop->requestedHandleTypes = kFabricHandle;
                     return hipSuccess;
                   });
  auto deviceOnly = GatherReporting({{1, false, 4096}, {1, false, 4096}});
  int gathers = 0;
  ScopedHook gather(g_devrBootstrapAllGather, [&](void* state, void* buf, int size) {
    auto* info = static_cast<GatheredSegmentInfo*>(buf);
    if (gathers++ == 0) {
      EXPECT_FALSE(info[comm->rank].hasPosixSegment);
      const ncclResult_t ret = deviceOnly(state, buf, size);
      info[1].hasPosixSegment = true;
      return ret;
    }
    info[1].ownerFdStatus = ncclInvalidUsage;
    return ncclSuccess;
  });

  EXPECT_EQ(Obtain(), ncclInvalidUsage);
  EXPECT_EQ(gathers, 2);
}

// A window without LSA registration maps nothing and cannot refuse, so MNNVL alone adds no status gather.
TEST_F(SymMemoryObtainRegisterTest, Mnnvl_GinOnlyDeviceWindowSkipsStatusGather) {
  comm->MNNVL = 1;
  ScopedHook gather(g_devrBootstrapAllGather,
                    GatherReporting({{1, false, 4096}, {1, false, 4096}}, {NCCL_WIN_GIN_ONLY, NCCL_WIN_GIN_ONLY}));

  ASSERT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/false, NCCL_WIN_GIN_ONLY), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
}

// Without MNNVL or cross-clique P2P the LSA domain is the node, so a device-only window adds no gather.
TEST_F(SymMemoryObtainRegisterTest, NodeLocalLsa_DeviceOnlyWindowSkipsStatusGather) {
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, false, 4096}, {1, false, 4096}}));

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
}

#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
// symMemoryObtain publishes the owner fd at the window VA, and symMemoryDestroy unpublishes and closes it.
TEST_F(SymMemoryObtainRegisterTest, OwnerFd_PublishedByObtainAndClosedByDestroy) {
  int pipeFds[2] = {-1, -1};
  ASSERT_EQ(pipe(pipeFds), 0);
  int exported = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportsDupOf(&pipeFds[1], &exported));
  ScopedHook lsaGather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, hipMemLocationTypeDevice, -1}}));
  ScopedHook gather(g_devrBootstrapAllGather, GatherReporting({{1, true, 4096}, {1, false, 4096}}));
  ScopedHook sizes(g_devrPopulateSegmentSizes, [](ncclDevrMemory* m, int n) {
    for (int s = 0; s < n; s++) m->segmentSizes[s] = 4096;
    return ncclSuccess;
  });

  ASSERT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/true), ncclSuccess);
  ASSERT_GE(exported, 0);
  const uintptr_t va = (uintptr_t)obtained->primaryAddr;
  uint64_t off = 1;
  EXPECT_TRUE(LookupReturnsDupOf(va, 4096, &off, exported));
  EXPECT_EQ(off, 0u);

  symMemoryDestroy(comm, obtained);
  obtained = nullptr;
  EXPECT_EQ(rcclHostSegmentFdLookup(va, 4096, &off), -1);
  EXPECT_EQ(fcntl(exported, F_GETFD), -1);
  close(pipeFds[0]);
  close(pipeFds[1]);
}

// A peer's owner-fd failure unwinds through fail_mem, which closes the fd this rank exported for itself.
TEST_F(SymMemoryObtainRegisterTest, PeerOwnerFdFailure_ClosesTheLocalOwnerFd) {
  int pipeFds[2] = {-1, -1};
  ASSERT_EQ(pipe(pipeFds), 0);
  int exported = -1;
  ScopedHook loadParam(g_loadParam, ParamSetTo("SYM_REUSE_SYSMEM_HANDLES", 1));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, PropsAt(kLocHost));
  ScopedHook exportFd(g_hipMemExportToShareableHandle, ExportsDupOf(&pipeFds[1], &exported));
  ScopedHook lsaGather(g_devrBootstrapIntraNodeAllGather, PeerSegments({{1, hipMemLocationTypeDevice, -1}}));
  auto hybrid = GatherReporting({{1, true, 4096}, {1, false, 4096}});
  int gathers = 0;
  ScopedHook gather(g_devrBootstrapAllGather, [&](void* state, void* buf, int size) {
    if (gathers++ == 0) return hybrid(state, buf, size);
    static_cast<GatheredSegmentInfo*>(buf)[1].ownerFdStatus = ncclSystemError;
    return ncclSuccess;
  });
  ScopedHook sizes(g_devrPopulateSegmentSizes, [](ncclDevrMemory* m, int n) {
    for (int s = 0; s < n; s++) m->segmentSizes[s] = 4096;
    return ncclSuccess;
  });

  EXPECT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/true), ncclSystemError);
  EXPECT_EQ(gathers, 2);
  ASSERT_GE(exported, 0);
  EXPECT_EQ(fcntl(exported, F_GETFD), -1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  close(pipeFds[0]);
  close(pipeFds[1]);
}
#endif

// The memory is pushed onto memHead, ahead of anything already there.
TEST_F(SymMemoryObtainRegisterTest, LinksOntoMemHeadAndReportsOut) {
  ncclDevrMemory existing{};
  comm->devrState.memHead = &existing;
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);

  ASSERT_EQ(Obtain(), ncclSuccess);
  EXPECT_EQ(comm->devrState.memHead, obtained);
  EXPECT_EQ(obtained->next, &existing);
  // `existing` is a stack object, so drop it from the chain before TearDown.
  // memHead must keep pointing at `obtained` so TearDown destroys that object;
  // a missing entry is left alone, not dereferenced.
  obtained->next = nullptr;
}


// ---------------------------------------------------------------------------
// symMemoryObtain, CFT: with GPU CFT support, a window registered for CFT looks up
// the CFT teams and binds to each team's logical endpoints (the UC one once, every
// MC one). A GIN-only window is not registered for CFT, so it does neither, also
// when NCCL_WIN_CFT_COUNTED asks for the counted endpoints. hostCftMode is Disable
// so team creation is skipped and the lookups and binds are all that is observable.

class SymMemoryObtainCftTest : public SymMemoryObtainSetupTest {
protected:
  std::vector<unsigned char> teamStorage;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    SymMemoryObtainSetupTest::SetUp();
    comm->gpuCftSupport = 1;
    comm->config.hostCftMode = ncclHostCftDisable;
    // One team with live UC and MC endpoints in both the plain and counted slots.
    teamStorage.assign(sizeof(ncclDevrTeam) + sizeof(int), 0);
    auto* t = reinterpret_cast<ncclDevrTeam*>(teamStorage.data());
    t->team.nRanks = 1;
    t->team.stride = 1;
    for (int counted : {0, 1}) {
      t->ucLeId[counted] = 0x10 + counted;
      t->mcLeId[counted] = 0x20 + counted;
    }
    comm->devrState.teamHead = t;
  }

  void TearDown() override {
    comm->devrState.teamHead = nullptr;  // borrowed storage, not malloc'd
    SymMemoryObtainSetupTest::TearDown();
  }
};

TEST_F(SymMemoryObtainCftTest, GinOnlyWindow_SkipsCftTeamsAndEndpointBinds) {
  for (const int winFlags : {NCCL_WIN_DEFAULT, NCCL_WIN_CFT_COUNTED, NCCL_WIN_GIN_ONLY,
                             NCCL_WIN_GIN_ONLY | NCCL_WIN_CFT_COUNTED}) {
    SCOPED_TRACE(::testing::Message() << "winFlags=0x" << std::hex << winFlags);
    const bool ginOnly = (winFlags & NCCL_WIN_GIN_ONLY) != 0;
    const int counted = (winFlags & NCCL_WIN_CFT_COUNTED) ? 1 : 0;
    ScopedHook gather(g_devrBootstrapAllGather,
                      GatherReporting({{1, false, 4096}, {1, false, 4096}}, {winFlags, winFlags}));
    ScopedHook ucTeam(g_ncclTeamCft, [](ncclComm_t, ncclCftTeamMode_t) { return ncclTeam_t{}; });
    ScopedHook mcTeam(g_ncclTeamCftMultimem, [](ncclComm_t) { return ncclTeam_t{}; });
    std::vector<ncclCftLeId> bound;
    ScopedHook bind(g_devrSymBindTeamLe, [&](ncclComm*, ncclDevrMemory*, ncclCftLeId le) {
      bound.push_back(le);
      return ncclSuccess;
    });

    ASSERT_EQ(Obtain(/*numSegments=*/1, /*size=*/4096, /*hasSysmem=*/false, winFlags), ncclSuccess);
    if (ginOnly) {
      EXPECT_EQ(ucTeam.calls, 0);
      EXPECT_EQ(mcTeam.calls, 0);
      EXPECT_TRUE(bound.empty());
    } else {
      EXPECT_EQ(ucTeam.calls, 1);
      EXPECT_EQ(mcTeam.calls, 1);
      EXPECT_EQ(bound, std::vector<ncclCftLeId>({static_cast<ncclCftLeId>(0x10 + counted),
                                                 static_cast<ncclCftLeId>(0x20 + counted)}));
    }
    symMemoryDestroy(comm, obtained);
    obtained = nullptr;
  }
}


// ---------------------------------------------------------------------------
// symMemoryObtain, rollback: three labels unwind progressively more work --
// fail_mem frees the allocations, fail_mem_space also returns the reserved
// space, and fail_mem_space_teams also unbinds every team already bound. None
// of this is visible in the return code, so the assertions are on the driver
// and allocator calls the rollback makes.

class SymMemoryObtainRollbackTest : public SymMemoryObtainSetupTest {
protected:
  std::vector<unsigned char> teamStorage;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    SymMemoryObtainSetupTest::SetUp();
    // A peer larger than us, so lsaMaxSize differs from our own size and the
    // space accounting has to use the right one.
    agreeing = GatherReporting({{1, false, 4096}, {1, false, 16384}});
  }

  void TearDown() override {
    comm->devrState.teamHead = nullptr;  // borrowed storage, not malloc'd
    SymMemoryObtainSetupTest::TearDown();
  }

  std::function<ncclResult_t(void*, void*, int)> agreeing;

  // ncclDevrTeam ends in a flexible array member, so back it with a buffer.
  void PushTeam() {
    teamStorage.assign(sizeof(ncclDevrTeam) + sizeof(int), 0);
    auto* t = reinterpret_cast<ncclDevrTeam*>(teamStorage.data());
    t->team.nRanks = 1;
    comm->devrState.teamHead = t;
  }

  // Hand out a recognisable offset so the matching free can be checked.
  std::function<ncclResult_t(ncclSpace*, int64_t, int64_t, int, int64_t*)> AllocAt(int64_t offset) {
    return [offset](ncclSpace*, int64_t, int64_t, int, int64_t* out) {
      *out = offset;
      return ncclSuccess;
    };
  }
};

// Label fail_mem_space: the LSA mapping failed after space was reserved, so the
// reservation is returned -- at the offset it was given, sized on lsaMaxSize
// (the largest LSA rank) rather than our own size.
TEST_F(SymMemoryObtainRollbackTest, MapLsaTeamFails_ReturnsReservedSpace) {
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook alloc(g_devrSpaceAlloc, AllocAt(8192));
  int64_t freedOffset = -1, freedSize = -1;
  ScopedHook spaceFree(g_devrSpaceFree, [&](ncclSpace*, int64_t offset, int64_t size) {
    freedOffset = offset;
    freedSize = size;
    return ncclSuccess;
  });
  // Fail the team barrier rather than the VA reservation: the fixture already
  // has an lsaFlatBase, so the reservation is skipped and never runs.
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier, [](void*, int*, int, int, int) { return ncclSystemError; });

  EXPECT_NE(Obtain(/*numSegments=*/1, /*size=*/4096), ncclSuccess);
  EXPECT_EQ(spaceFree.calls, 1);
  EXPECT_EQ(freedOffset, 8192);
  EXPECT_EQ(freedSize, 16384);  // lsaMaxSize, the peer's size -- not our 4096
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Label fail_mem_space_teams: GIN registration failed after teams were bound,
// so the unbind loop runs and the space is still returned.
TEST_F(SymMemoryObtainRollbackTest, GinRegisterFails_UnbindsTeamsAndReturnsSpace) {
  PushTeam();
  comm->devrState.ginEnabled = true;
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook alloc(g_devrSpaceAlloc, AllocAt(4096));
  ScopedHook spaceFree(g_devrSpaceFree, [](ncclSpace*, int64_t, int64_t) { return ncclSuccess; });
  ScopedHook reg(g_devrGinRegister,
                 [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) { return ncclSystemError; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
  EXPECT_EQ(spaceFree.calls, 1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Same label, reached from the RMA branch instead.
TEST_F(SymMemoryObtainRollbackTest, RmaRegisterFails_ReturnsSpaceWithoutLinking) {
  PushTeam();
  RmaProxyTerms(comm, true);
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook alloc(g_devrSpaceAlloc, AllocAt(0));
  ScopedHook spaceFree(g_devrSpaceFree, [](ncclSpace*, int64_t, int64_t) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSystemError; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(reg.calls, 1);
  EXPECT_EQ(spaceFree.calls, 1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Label fail_mem: AICOMRCCL-2428. GIN succeeding then RMA failing is the only way to reach
// free(mem->ginSegmentInfos) with a live array; the sibling cases never build one that survives.
// ginDereg is the witness that symMemoryUnregister saw it, since mem is gone before Obtain returns.
TEST_F(SymMemoryObtainRollbackTest, GinSucceedsThenRmaFails_UnregistersGinAndUnlinks) {
  PushTeam();
  comm->devrState.ginEnabled = true;
  RmaProxyTerms(comm, true);
  ScopedHook gather(g_devrBootstrapAllGather, agreeing);
  ScopedHook alloc(g_devrSpaceAlloc, AllocAt(0));
  ScopedHook spaceFree(g_devrSpaceFree, [](ncclSpace*, int64_t, int64_t) { return ncclSuccess; });
  ScopedHook ginReg(g_devrGinRegister,
                    [](ncclComm*, void*, size_t, void*[], ncclGinWindow_t[], uint32_t[], int, bool, int) {
                      return ncclSuccess;
                    });
  ScopedHook ginDereg(g_devrGinDeregister, [](ncclComm*, void*[], uint32_t const[]) { return ncclSuccess; });
  ScopedHook rmaReg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSystemError; });
  ScopedHook rmaDereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(ginReg.calls, 1);
  EXPECT_EQ(rmaReg.calls, 1);
  EXPECT_EQ(ginDereg.calls, 1);   // symMemoryUnregister GIN arm
  EXPECT_EQ(rmaDereg.calls, 0);  // rmaHostWins[0] witness never set
  EXPECT_EQ(spaceFree.calls, 1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// Label fail_mem: a failure before the reservation must not free space that was
// never taken.
TEST_F(SymMemoryObtainRollbackTest, EarlyFailure_DoesNotFreeUnreservedSpace) {
  ScopedHook gather(g_devrBootstrapAllGather, [](void*, void*, int) { return ncclSystemError; });
  ScopedHook spaceFree(g_devrSpaceFree, [](ncclSpace*, int64_t, int64_t) { return ncclSuccess; });

  EXPECT_NE(Obtain(), ncclSuccess);
  EXPECT_EQ(spaceFree.calls, 0);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}


// ---------------------------------------------------------------------------
// symMemoryObtain / symMemoryDestroy: the original lifecycle regression.
//
// Build the smallest ncclComm/ncclDevrState that symMemoryObtain will accept:
// a single-rank, single-LSA-team comm with GIN and RMA proxy disabled.
class SymMemoryObtainTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  int lsaRank0 = 0;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();

    comm->nRanks = 1;
    comm->rank = 0;
    comm->cudaDev = 0;
    comm->bootstrap = reinterpret_cast<void*>(0x1);  // opaque; bootstrap* are stubbed
    comm->globalRmaProxySupport = false;
    comm->config.numRmaCtx = 0;

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 0;
    devr->lsaDomainSize = devr->lsaTeamSize = 1;
    devr->nLsaTeams = 1;
    devr->lsaDomainRankList = devr->lsaTeamRankList = &lsaRank0;
    devr->granularity = 4096;
    devr->bigSize = 1 << 20;
    devr->ginEnabled = false;
    devr->lsaFlatBase = nullptr;
    devr->memHead = nullptr;
    devr->teamHead = nullptr;
  }
};

// Regression guard for the window memory leak. Obtaining then destroying the
// memory must run the free path, which unlinks mem from devrState.memHead.
TEST_F(SymMemoryObtainTest, DestroyFreesMemory) {
  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  void* userAddr = reinterpret_cast<void*>(0x100000);
  const size_t size = 4096;

  struct ncclDevrMemory* mem = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, userAddr, size, /*winFlags=*/0, &mem),
            ncclSuccess);
  ASSERT_NE(mem, nullptr);
  ASSERT_EQ(comm->devrState.memHead, mem);

  symMemoryDestroy(comm, mem);

  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// A counted CFT window is capped at 256GB. Anything larger is rejected before
// any memory object is created or linked.
TEST_F(SymMemoryObtainTest, CountedWindowOver256GB_ReturnsInvalidUsageWithoutLinking) {
  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  void* userAddr = reinterpret_cast<void*>(0x100000);

  struct ncclDevrMemory* mem = nullptr;
  EXPECT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, userAddr, (256ULL << 30) + 4096,
                            NCCL_WIN_CFT_COUNTED, &mem),
            ncclInvalidUsage);
  EXPECT_EQ(mem, nullptr);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

// The cap is strictly greater-than: a counted window of exactly 256GB passes the size
// check and is obtained like any other.
TEST_F(SymMemoryObtainTest, CountedWindowAt256GB_IsAccepted) {
  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  void* userAddr = reinterpret_cast<void*>(0x100000);

  struct ncclDevrMemory* mem = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, userAddr, 256ULL << 30, NCCL_WIN_CFT_COUNTED, &mem),
            ncclSuccess);
  ASSERT_NE(mem, nullptr);
  EXPECT_EQ(comm->devrState.memHead, mem);
  EXPECT_EQ(mem->winFlags, NCCL_WIN_CFT_COUNTED);

  symMemoryDestroy(comm, mem);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}

TEST_F(SymMemoryObtainTest, DestroyIsIdempotent) {
  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  void* userAddr = reinterpret_cast<void*>(0x100000);

  struct ncclDevrMemory* mem = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, userAddr, /*size=*/4096, /*winFlags=*/0, &mem),
            ncclSuccess);
  ASSERT_NE(mem, nullptr);
  // Unmap is skipped while lsaFlatBase is null. Point it at a sentinel so the
  // single LSA rank (one segment) is actually unmapped.
  comm->devrState.lsaFlatBase = reinterpret_cast<void*>(0x40000000);

  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });

  symMemoryDestroy(comm, mem);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  const int releases = release.calls;
  const int unmaps = unmap.calls;
  EXPECT_EQ(releases, 1);  // one cuMemRelease, numSegments == 1
  EXPECT_EQ(unmaps, 1);    // lsaDomainSize == 1 and lsaNumSegments[0] == 1

  // Second destroy must not walk off memHead or repeat unmap/release/free.
  symMemoryDestroy(comm, mem);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(release.calls, releases);
  EXPECT_EQ(unmap.calls, unmaps);
}

// A registration that owns RCCL-created memory gives its allocTracker bytes back exactly once.
TEST_F(SymMemoryObtainTest, DestroyReleasesOwnedTrackerBytesOnce) {
  std::memset(allocTracker, 0, sizeof(allocationTracker) * MAX_ALLOC_TRACK_NGPU);
  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  struct ncclDevrMemory* mem = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, reinterpret_cast<void*>(0x100000),
                            /*size=*/4096, /*winFlags=*/0, &mem),
            ncclSuccess);
  ASSERT_NE(mem, nullptr);
  EXPECT_EQ(mem->allocTrackedBytes, 0u);  // a user window owns nothing
  mem->allocTrackedBytes = 4096;
  allocTracker[comm->cudaDev].totalAlloc = 1;
  allocTracker[comm->cudaDev].totalAllocSize = 4096;

  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  symMemoryDestroy(comm, mem);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAlloc, 0u);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAllocSize, 0u);

  symMemoryDestroy(comm, mem);  // stale pointer: no second untrack
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAlloc, 0u);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAllocSize, 0u);
}

TEST_F(SymMemoryObtainTest, DestroyIsIdempotentWhileAnotherMemoryIsLinked) {
  hipMemGenericAllocationHandle_t memHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
  struct ncclDevrMemory* first = nullptr;
  struct ncclDevrMemory* second = nullptr;
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, reinterpret_cast<void*>(0x100000),
                            /*size=*/4096, /*winFlags=*/0, &first),
            ncclSuccess);
  ASSERT_EQ(symMemoryObtain(comm, &memHandle, /*numSegments=*/1, reinterpret_cast<void*>(0x200000),
                            /*size=*/4096, /*winFlags=*/0, &second),
            ncclSuccess);
  ASSERT_EQ(comm->devrState.memHead, second);
  ASSERT_EQ(second->next, first);

  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  symMemoryDestroy(comm, first);
  EXPECT_EQ(comm->devrState.memHead, second);
  EXPECT_EQ(second->next, nullptr);
  const int releases = release.calls;
  EXPECT_EQ(releases, 1);  // one cuMemRelease for the destroyed memory's single segment

  symMemoryDestroy(comm, first);
  EXPECT_EQ(comm->devrState.memHead, second);
  EXPECT_EQ(second->next, nullptr);
  EXPECT_EQ(release.calls, releases);

  symMemoryDestroy(comm, second);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
}


// ---------------------------------------------------------------------------
// symWindowTableInitOnce allocates the device-side window table the first time
// it is needed and caches it on devrState.

class SymWindowTableInitOnceTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
  }
  void TearDown() override {
    comm->devrState.windowTable = nullptr;  // owned by the shadow-pool fake; its reset frees it
    ResetDevRuntimeMicroFakes();
  }
};

// Branch: no table yet, so one is allocated and cached.
TEST_F(SymWindowTableInitOnceTest, FirstCall_AllocatesAndCaches) {
  ASSERT_EQ(symWindowTableInitOnce(comm, nullptr), ncclSuccess);
  EXPECT_NE(comm->devrState.windowTable, nullptr);
}

// Branch: a cached table is reused rather than reallocated.
TEST_F(SymWindowTableInitOnceTest, SecondCall_ReusesCachedTable) {
  ASSERT_EQ(symWindowTableInitOnce(comm, nullptr), ncclSuccess);
  ncclDevCommWindowTable* first = comm->devrState.windowTable;

  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [](ncclShadowPool*, size_t, void**, void**, hipStream_t) { return ncclSuccess; });
  ASSERT_EQ(symWindowTableInitOnce(comm, nullptr), ncclSuccess);
  EXPECT_EQ(alloc.calls, 0);
  EXPECT_EQ(comm->devrState.windowTable, first);
}

// Branch: the allocation fails, so nothing is cached and a later call retries.
TEST_F(SymWindowTableInitOnceTest, AllocFails_LeavesTableUnset) {
  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [](ncclShadowPool*, size_t, void**, void**, hipStream_t) { return ncclSystemError; });

  EXPECT_NE(symWindowTableInitOnce(comm, nullptr), ncclSuccess);
  EXPECT_EQ(comm->devrState.windowTable, nullptr);
}


// ---------------------------------------------------------------------------
// ncclDevrAllocAndPopulateSegmentWindows allocates the per-segment window array
// from the shadow pool and fills it from the memory's per-segment info, one
// copy of every segment per possible GIN backend, then pushes it to the device.
// 2.31 dropped dev_runtime.cc's own static copy of this helper in favour of the
// one in dev_runtime_segments.cc, included above as RealDevr*; it reports only
// the device pointer now, and refuses to run at all with GIN off.

class AllocAndPopulateSegmentWindowsTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrMemory mem{};
  std::vector<ncclDevrGinSegmentInfo> ginInfos;
  ncclSegmentWindow* dev = nullptr;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();

    ginInfos.assign(2, ncclDevrGinSegmentInfo{});
    ginInfos[0].memType = hipMemLocationTypeDevice;
    ginInfos[0].segmentSize = 4096;
    ginInfos[1].memType = kLocHostNuma;
    ginInfos[1].segmentSize = 8192;
    mem.ginSegmentInfos = ginInfos.data();
    mem.numGinSegments = 2;
  }
  void TearDown() override {
    dev = nullptr;  // owned by the shadow-pool fake; its reset frees it
    ResetDevRuntimeMicroFakes();
  }

  ncclResult_t Alloc() {
    return RealDevrAllocAndPopulateSegmentWindows(&comm->devrState, &mem, nullptr, &dev);
  }
};

// Branch: GIN off. The array describes GIN windows and nothing else, so being
// asked for one without GIN is an internal inconsistency, not an empty array.
TEST_F(AllocAndPopulateSegmentWindowsTest, GinDisabled_ReturnsInternalError) {
  EXPECT_EQ(Alloc(), ncclInternalError);
  EXPECT_EQ(dev, nullptr);
}

// Branch: GIN on, so each segment's type and size are copied across -- once per
// backend slot, since a window is per (backend, segment) pair.
TEST_F(AllocAndPopulateSegmentWindowsTest, GinEnabled_PopulatesEachSegmentPerBackend) {
  comm->devrState.ginEnabled = true;

  ASSERT_EQ(Alloc(), ncclSuccess);
  ASSERT_NE(dev, nullptr);
  // The shadow-pool fake hands back one buffer for both device and host, so the
  // populated host copy is readable straight off the reported device pointer.
  for (int backend = 0; backend < NCCL_GIN_MAX_ACTIVE_BACKENDS; backend++) {
    const ncclSegmentWindow& first = dev[backend * mem.numGinSegments];
    const ncclSegmentWindow& second = dev[backend * mem.numGinSegments + 1];
    EXPECT_EQ(first.segmentSize, 4096u) << "backend " << backend;
    EXPECT_EQ(first.memType, hipMemLocationTypeDevice) << "backend " << backend;
    EXPECT_EQ(second.segmentSize, 8192u) << "backend " << backend;
    EXPECT_EQ(second.memType, kLocHostNuma) << "backend " << backend;
  }
}

// Branch: GIN on, so window (b, s) gets backend b's ginDevWins slice of segment s, never ginHostWins.
TEST_F(AllocAndPopulateSegmentWindowsTest, GinEnabled_CopiesEachBackendsDeviceWindows) {
  comm->devrState.ginEnabled = true;
  static_assert(NCCL_GIN_MAX_CONNECTIONS <= 16, "Connection tokens must fit within each backend's stride");
  static_assert(NCCL_GIN_MAX_ACTIVE_BACKENDS <= 16, "Backend tokens must fit within each segment's stride");
  auto devToken = [](int seg, int backend, int conn) {
    return reinterpret_cast<ncclGinWindow_t>(uintptr_t{0x10000} + seg * 0x1000 + backend * 0x100 + conn * 0x10);
  };
  auto hostToken = [](int seg, int backend, int conn) {
    return reinterpret_cast<void*>(uintptr_t{0x900000} + seg * 0x1000 + backend * 0x100 + conn * 0x10);
  };
  for (int s = 0; s < mem.numGinSegments; s++) {
    for (int b = 0; b < NCCL_GIN_MAX_ACTIVE_BACKENDS; b++) {
      for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS; i++) {
        ginInfos[s].ginDevWins[b * NCCL_GIN_MAX_CONNECTIONS + i] = devToken(s, b, i);
        // Host handles get distinct values so copying the wrong array shows up.
        ginInfos[s].ginHostWins[b * NCCL_GIN_MAX_CONNECTIONS + i] = hostToken(s, b, i);
      }
    }
  }

  ASSERT_EQ(Alloc(), ncclSuccess);
  ASSERT_NE(dev, nullptr);
  for (int b = 0; b < NCCL_GIN_MAX_ACTIVE_BACKENDS; b++) {
    for (int s = 0; s < mem.numGinSegments; s++) {
      const ncclSegmentWindow& win = dev[b * mem.numGinSegments + s];
      for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS; i++) {
        EXPECT_EQ(win.ginWins[i], devToken(s, b, i)) << "backend " << b << " segment " << s << " conn " << i;
      }
    }
  }
}

// Branch: the shadow-pool allocation fails, so no windows are reported back.
TEST_F(AllocAndPopulateSegmentWindowsTest, AllocFails_ReturnsErrorWithoutOutputs) {
  comm->devrState.ginEnabled = true;
  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [](ncclShadowPool*, size_t, void**, void**, hipStream_t) { return ncclSystemError; });
  ScopedHook poolFree(g_devrShadowPoolFree, [](ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; });

  EXPECT_NE(Alloc(), ncclSuccess);
  EXPECT_EQ(dev, nullptr);
  EXPECT_EQ(poolFree.calls, 0);  // nothing was allocated, so nothing to release
}


// ---------------------------------------------------------------------------
// symWindowCreate builds a window over a slice of an existing memory: fill the
// device-side descriptor, publish it into the 32-entry window table (chaining a
// new table when the current one is full), and insert into the address-sorted
// window list.
//
// The shadow-pool fake returns one buffer for both device and host and makes
// ToHost the identity, so the table walk operates on real memory here.

class SymWindowCreateTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrMemory mem{};
  std::vector<int> lsaDomainRankList;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 7;
    comm->nRanks = 8;

    // The LSA domain is world ranks 4..7 (we are its slot 3); the consecutive LSA
    // team is its last two (we are team rank 1), so the team starts at domain
    // slot 2. Domain and team positions differ, so each use picks the right one.
    ncclDevrState* devr = &comm->devrState;
    lsaDomainRankList.assign({4, 5, 6, 7});
    devr->lsaDomainSelf = 3;
    devr->lsaDomainSize = 4;
    devr->lsaDomainRankList = lsaDomainRankList.data();
    devr->lsaTeamSelf = 1;
    devr->lsaTeamSize = 2;
    devr->lsaTeamRankList = lsaDomainRankList.data() + 2;
    devr->bigSize = size_t(1) << 33;  // 8GB, so stride4G is a non-trivial 2
    devr->lsaFlatBase = reinterpret_cast<void*>(0x40000000);

    mem.bigOffset = 4096;
    mem.numGinSegments = 3;
  }

  void TearDown() override {
    ncclDevrState* devr = &comm->devrState;
    ReclaimDevrWindows(comm);
    // The table is a chain of shadow-pool buffers; the fake's reset owns them.
    devr->windowTable = nullptr;
    ResetDevRuntimeMicroFakes();
  }

  ncclResult_t Create(void* userPtr, size_t userSize, size_t memOffset = 0,
                      ncclWindow_vidmem** outWinDev = nullptr, ncclDevrWindow** outWin = nullptr) {
    return symWindowCreate(comm, &mem, memOffset, userPtr, userSize, /*winFlags=*/0, /*localReg=*/nullptr,
                           outWinDev, outWin, nullptr);
  }
};

// The device-side descriptor is the function's real output. Each field is
// derived from a different input, so a swapped assignment would show here and
// nowhere else.
TEST_F(SymWindowCreateTest, PopulatesDeviceDescriptor) {
  // numSegments and the segment-window array are filled only on the GIN arm,
  // which 2.31 gates on this flag.
  comm->devrState.ginEnabled = true;
  // The shadow-pool fake hands the same buffer back as both device and host
  // object, so the publish to the device is a self-copy and the field
  // assertions below would still pass with it deleted -- they read the host
  // shadow production already filled directly. Record the copy so the publish
  // itself is pinned. The hook deliberately omits a dst != src guard, which
  // would stop it observing.
  std::vector<std::pair<void*, size_t>> published;
  ScopedHook pub(g_hipMemcpyAsync,
                 [&](void* dst, const void* src, size_t n, hipMemcpyKind, hipStream_t) {
                   published.emplace_back(dst, n);
                   if (dst != nullptr && src != nullptr && dst != src) memcpy(dst, src, n);
                   return hipSuccess;
                 });

  ncclWindow_vidmem* winDev = nullptr;
  ncclDevrWindow* win = nullptr;
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000), 8192, /*memOffset=*/8192, &winDev, &win), ncclSuccess);
  ASSERT_NE(winDev, nullptr);
  ASSERT_NE(win, nullptr);

  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(win->bigOffset, mem.bigOffset + 8192);  // memory's offset plus ours
  EXPECT_EQ(win->size, 8192u);
  EXPECT_EQ(win->memory, &mem);
  // dev == host under the shadow-pool fake, so winDev is readable directly.
  // The device lsaFlatBase is biased to the LSA team's first domain slot (2 here).
  EXPECT_EQ(winDev->lsaFlatBase, static_cast<char*>(devr->lsaFlatBase) + 2 * devr->bigSize + win->bigOffset);
  EXPECT_EQ(winDev->mcOffset4K, win->bigOffset >> 12);
  EXPECT_EQ(winDev->stride4G, devr->bigSize >> 32);
  EXPECT_EQ(winDev->lsaRank, devr->lsaTeamSelf);
  EXPECT_EQ(winDev->worldRank, comm->rank);
  EXPECT_EQ(winDev->winHost, static_cast<void*>(win));
  EXPECT_EQ(winDev->ginOffset4K, 8192u >> 12);
  EXPECT_EQ(winDev->numSegments, mem.numGinSegments);

  // The descriptor was actually pushed to the device object, not merely filled
  // in the host shadow.
  EXPECT_NE(std::find(published.begin(), published.end(),
                      std::pair<void*, size_t>{winDev, sizeof(ncclWindow_vidmem)}),
            published.end());
}

// Branch: a caller with no VA of its own gets the LSA flat mapping.
TEST_F(SymWindowCreateTest, NullUserPtr_DerivesFromLsaMapping) {
  ncclDevrWindow* win = nullptr;
  ASSERT_EQ(Create(nullptr, 4096, 0, nullptr, &win), ncclSuccess);

  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(win->userPtr,
            static_cast<char*>(devr->lsaFlatBase) + devr->lsaDomainSelf * devr->bigSize + mem.bigOffset);
}

// Branch: a caller-supplied VA is kept as is.
TEST_F(SymWindowCreateTest, CallerUserPtr_IsKept) {
  ncclDevrWindow* win = nullptr;
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000), 4096, 0, nullptr, &win), ncclSuccess);
  EXPECT_EQ(win->userPtr, reinterpret_cast<void*>(0x100000));
}

// The window is published into the first free table slot, keyed by user address.
TEST_F(SymWindowCreateTest, PublishesIntoWindowTable) {
  ncclWindow_vidmem* winDev = nullptr;
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000), 8192, 0, &winDev), ncclSuccess);

  ncclDevCommWindowTable* table = comm->devrState.windowTable;
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->entries[0].base, 0x100000u);
  EXPECT_EQ(table->entries[0].size, 8192u);
  EXPECT_EQ(table->entries[0].window, winDev);
}

// Branch: the table holds 32 entries, so the 33rd window chains a new one.
TEST_F(SymWindowCreateTest, FullTable_ChainsAnotherTable) {
  for (int i = 0; i < 32; i++) {
    ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000 + i * 0x1000), 4096), ncclSuccess);
  }
  ncclDevCommWindowTable* first = comm->devrState.windowTable;
  ASSERT_NE(first, nullptr);
  ASSERT_EQ(first->next, nullptr);  // still one table

  ncclWindow_vidmem* winDev = nullptr;
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x200000), 4096, 0, &winDev), ncclSuccess);
  ASSERT_NE(first->next, nullptr);
  EXPECT_EQ(first->next->entries[0].window, winDev);
}

// The table copies are asynchronous, so their sources must outlive the call:
// both the entry and the chain link are copied out of the host shadow, never
// out of a local. dev == host under the shadow-pool fake, so the host shadow
// slot is the copy's own destination.
TEST_F(SymWindowCreateTest, TableCopiesReadFromTheHostShadow) {
  for (int i = 0; i < 32; i++) {
    ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000 + i * 0x1000), 4096), ncclSuccess);
  }
  ncclDevCommWindowTable* first = comm->devrState.windowTable;
  ASSERT_NE(first, nullptr);

  std::vector<std::pair<void*, const void*>> copies;
  ScopedHook copy(g_hipMemcpyAsync, [&](void* dst, const void* src, size_t size, hipMemcpyKind, hipStream_t) {
    copies.emplace_back(dst, src);
    if (dst != nullptr && src != nullptr && dst != src) memcpy(dst, src, size);
    return hipSuccess;
  });

  ASSERT_EQ(Create(reinterpret_cast<void*>(0x200000), 4096), ncclSuccess);
  ASSERT_NE(first->next, nullptr);
  const void* linkSrc = nullptr;
  const void* entrySrc = nullptr;
  for (auto& c : copies) {
    if (c.first == &first->next) linkSrc = c.second;
    if (c.first == &first->next->entries[0]) entrySrc = c.second;
  }
  EXPECT_EQ(linkSrc, &first->next);
  EXPECT_EQ(entrySrc, &first->next->entries[0]);
}

// The sorted list is keyed on user address, so windows created out of order are
// still stored in address order.
TEST_F(SymWindowCreateTest, InsertsIntoSortedListByAddress) {
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x300000), 4096), ncclSuccess);
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000), 4096), ncclSuccess);
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x200000), 4096), ncclSuccess);

  ncclDevrState* devr = &comm->devrState;
  ASSERT_EQ(devr->winSortedCount, 3);
  EXPECT_EQ(devr->winSorted[0].userAddr, 0x100000u);
  EXPECT_EQ(devr->winSorted[1].userAddr, 0x200000u);
  EXPECT_EQ(devr->winSorted[2].userAddr, 0x300000u);
}

// Branch: the segment-window allocation fails, so nothing is published. Only
// the GIN arm allocates them, which 2.31 gates on ginEnabled.
TEST_F(SymWindowCreateTest, SegmentWindowsFail_ReturnsErrorWithoutPublishing) {
  comm->devrState.ginEnabled = true;
  ScopedHook segWins(g_devrAllocAndPopulateSegmentWindows,
                     [](ncclDevrState*, ncclDevrMemory*, hipStream_t, ncclSegmentWindow**) {
                       return ncclSystemError;
                     });

  EXPECT_NE(Create(reinterpret_cast<void*>(0x100000), 4096), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(comm->devrState.windowTable, nullptr);
}

// 2.32.6: the first window on a comm also builds the world-rank-indexed
// lsaPeerDelta4G table (symLsaPeerDelta4GInitOnce): signed 4GiB offsets from
// the window's team-biased lsaFlatBase for every LSA-domain peer, invalid for
// the rest. It is built once and shared by every window's descriptor.
TEST_F(SymWindowCreateTest, FirstWindow_BuildsPeerDelta4GTableOnce) {
  ncclWindow_vidmem* first = nullptr;
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000), 4096, 0, &first), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  ASSERT_NE(devr->lsaPeerDelta4GDev, nullptr);
  EXPECT_EQ(first->lsaPeerDelta4G, devr->lsaPeerDelta4GDev);

  // dev == host under the shadow-pool fake. stride4G is 2 and the team starts
  // at domain slot 2, so domain slots 0..3 (world 4..7) sit at -4, -2, 0, 2.
  const int* delta = devr->lsaPeerDelta4GDev;
  for (int r = 0; r < 4; r++) EXPECT_EQ(delta[r], NCCL_LSA_PEER_DELTA4G_INVALID) << "world rank " << r;
  EXPECT_EQ(delta[4], -4);
  EXPECT_EQ(delta[5], -2);
  EXPECT_EQ(delta[6], 0);
  EXPECT_EQ(delta[7], 2);

  int* table = devr->lsaPeerDelta4GDev;
  ncclWindow_vidmem* second = nullptr;
  ASSERT_EQ(Create(reinterpret_cast<void*>(0x200000), 4096, 0, &second), ncclSuccess);
  EXPECT_EQ(devr->lsaPeerDelta4GDev, table);  // not rebuilt
  EXPECT_EQ(second->lsaPeerDelta4G, table);
}

// Branch: the peer-delta table allocation (the function's first shadow-pool
// allocation) fails, so no descriptor is built and nothing is published.
TEST_F(SymWindowCreateTest, PeerDeltaTableAllocFails_ReturnsError) {
  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [](ncclShadowPool*, size_t, void**, void**, hipStream_t) { return ncclSystemError; });
  ScopedHook poolFree(g_devrShadowPoolFree, [](ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; });

  EXPECT_NE(Create(reinterpret_cast<void*>(0x100000), 4096), ncclSuccess);
  EXPECT_EQ(alloc.calls, 1);
  EXPECT_EQ(comm->devrState.lsaPeerDelta4GDev, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(poolFree.calls, 0);  // returns before fail:, so nothing goes back to the pool
}

// Branch: the descriptor allocation fails before any of it is filled in. The
// peer-delta table is allocated first, so fail the second allocation.
TEST_F(SymWindowCreateTest, DescriptorAllocFails_ReturnsError) {
  auto passThrough = g_devrShadowPoolAlloc;
  int n = 0;
  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [&](ncclShadowPool* pool, size_t size, void** dev, void** host, hipStream_t stream) {
                     if (++n == 2) return ncclSystemError;
                     return passThrough(pool, size, dev, host, stream);
                   });
  ScopedHook poolFree(g_devrShadowPoolFree, [](ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; });

  EXPECT_NE(Create(reinterpret_cast<void*>(0x100000), 4096), ncclSuccess);
  EXPECT_EQ(n, 2);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  // fail: runs with winDev still nullptr; the peer-delta table belongs to devrState, so nothing goes back to the pool.
  EXPECT_EQ(poolFree.calls, 0);
}

// Branch: the descriptor copy to the device fails. It is the first copy after
// the peer-delta table's, so the window table is never reached and the sorted
// list never grows. fail: hands the descriptor back to the shadow pool.
TEST_F(SymWindowCreateTest, DescriptorCopyFails_ReturnsErrorWithoutPublishing) {
  int n = 0;
  void* winDev = nullptr;
  ScopedHook copy(g_hipMemcpyAsync,
                  [&](void* dst, const void* src, size_t size, hipMemcpyKind, hipStream_t) {
                    if (++n == 2) {
                      winDev = dst;
                      return hipErrorInvalidValue;
                    }
                    if (dst != nullptr && src != nullptr && dst != src) memcpy(dst, src, size);
                    return hipSuccess;
                  });
  // Records only: the fake's reset reclaims whatever the pool still holds.
  std::vector<void*> freed;
  ScopedHook poolFree(g_devrShadowPoolFree, [&](ncclShadowPool*, void* obj, hipStream_t) {
    freed.push_back(obj);
    return ncclSuccess;
  });

  EXPECT_NE(Create(reinterpret_cast<void*>(0x100000), 4096), ncclSuccess);
  EXPECT_EQ(n, 2);  // the peer-delta table copy, then the failed descriptor copy
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  ASSERT_NE(winDev, nullptr);
  EXPECT_EQ(freed, std::vector<void*>({winDev}));
}

// Branch: the descriptor copy lands but publishing the entry into the window
// table does not, so the window is still absent from the sorted list. Fails the
// third copy (after the peer-delta table and the descriptor), which is what
// separates this arm from DescriptorCopyFails above.
TEST_F(SymWindowCreateTest, TablePublishCopyFails_ReturnsErrorWithoutPublishing) {
  int n = 0;
  void* winDev = nullptr;
  ScopedHook copy(g_hipMemcpyAsync,
                  [&](void* dst, const void* src, size_t size, hipMemcpyKind, hipStream_t) {
                    if (++n == 2) winDev = dst;
                    if (n == 3) return hipErrorInvalidValue;
                    // Mirrors the fake's default: the earlier copies must still
                    // land, or the table walk reads uninitialised entries.
                    if (dst != nullptr && src != nullptr && dst != src) memcpy(dst, src, size);
                    return hipSuccess;
                  });
  std::vector<void*> freed;
  ScopedHook poolFree(g_devrShadowPoolFree, [&](ncclShadowPool*, void* obj, hipStream_t) {
    freed.push_back(obj);
    return ncclSuccess;
  });

  EXPECT_NE(Create(reinterpret_cast<void*>(0x100000), 4096), ncclSuccess);
  EXPECT_EQ(n, 3);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  ASSERT_NE(winDev, nullptr);
  EXPECT_EQ(freed, std::vector<void*>({winDev}));
  // The host shadow is written only after its device copy lands.
  ASSERT_NE(comm->devrState.windowTable, nullptr);
  EXPECT_EQ(comm->devrState.windowTable->entries[0].window, nullptr);
}

// Branch: the first table is full, so a new table is allocated, but linking it
// into the chain fails. Both the unlinked table and the descriptor go back to
// the pool, and the chain is left as it was.
TEST_F(SymWindowCreateTest, ChainLinkCopyFails_FreesUnpublishedTableAndDescriptor) {
  for (int i = 0; i < 32; i++) {
    ASSERT_EQ(Create(reinterpret_cast<void*>(0x100000 + i * 0x1000), 4096), ncclSuccess);
  }
  ncclDevCommWindowTable* first = comm->devrState.windowTable;
  ASSERT_NE(first, nullptr);

  // Copy 1 is the descriptor; with the first table full, copy 2 is the
  // next-pointer link, whose source holds the freshly allocated table.
  int n = 0;
  void* winDev = nullptr;
  void* unpublished = nullptr;
  ScopedHook copy(g_hipMemcpyAsync,
                  [&](void* dst, const void* src, size_t size, hipMemcpyKind, hipStream_t) {
                    if (++n == 1) winDev = dst;
                    if (n == 2) {
                      if (size == sizeof(void*)) unpublished = *static_cast<void* const*>(src);
                      return hipErrorInvalidValue;
                    }
                    if (dst != nullptr && src != nullptr && dst != src) memcpy(dst, src, size);
                    return hipSuccess;
                  });
  std::vector<void*> freed;
  ScopedHook poolFree(g_devrShadowPoolFree, [&](ncclShadowPool*, void* obj, hipStream_t) {
    freed.push_back(obj);
    return ncclSuccess;
  });

  EXPECT_NE(Create(reinterpret_cast<void*>(0x200000), 4096), ncclSuccess);
  EXPECT_EQ(n, 2);
  EXPECT_EQ(comm->devrState.winSortedCount, 32);
  EXPECT_EQ(first->next, nullptr);
  ASSERT_NE(winDev, nullptr);
  ASSERT_NE(unpublished, nullptr);
  EXPECT_EQ(freed, std::vector<void*>({unpublished, winDev}));
}


// ---------------------------------------------------------------------------
// symWindowDestroy undoes symWindowCreate: release the underlying memory, clear
// the window's slot in the table (searching the chain for it), free the shadow
// allocations, drop it from the sorted list and the global window map.
//
// The fixture drives the real lifecycle -- obtain memory, create a window --
// rather than hand-building state. symMemoryDestroy returns without touching
// a pointer that is not on memHead, so a hand-built window would not exercise
// the free path.

class SymWindowDestroyTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> lsaRankList;
  std::vector<hipMemGenericAllocationHandle_t> memHandles;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 0;
    comm->nRanks = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 0;
    devr->lsaDomainSize = devr->lsaTeamSize = 1;
    devr->nLsaTeams = 1;
    devr->bigSize = size_t(1) << 32;
    devr->granularity = 4096;
    devr->lsaFlatBase = reinterpret_cast<void*>(0x40000000);
    lsaRankList.assign({0});
    devr->lsaDomainRankList = devr->lsaTeamRankList = lsaRankList.data();

    memHandles.assign(1, reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55));
  }

  void TearDown() override {
    ncclDevrState* devr = &comm->devrState;
    // Tests that make teardown fail deliberately leave the window registered,
    // so production never frees it. Mirror DevrWindowRegisterInGroupTest's
    // TearDown and reclaim whatever is still on the sorted list -- otherwise
    // those cases leak a window per run, which the sanitiser build reports.
    ReclaimDevrWindows(comm);
    devr->windowTable = nullptr;  // chain of shadow-pool buffers; the fake's reset owns them
    devr->lsaDomainRankList = devr->lsaTeamRankList = nullptr;  // borrowed, not malloc'd
    ResetDevRuntimeMicroFakes();
  }

  // A window over freshly obtained memory, so the whole teardown chain is valid.
  // localReg is the registration the window owns. Pass a non-null handle when
  // the test needs to see destroy release it, including on an early jump to
  // remove_winSorted.
  ncclWindow_vidmem* MakeWindow(void* userPtr, void* localReg = nullptr) {
    ncclDevrMemory* mem = nullptr;
    EXPECT_EQ(symMemoryObtain(comm, memHandles.data(), 1, userPtr, 4096, 0, &mem, false), ncclSuccess);
    // EXPECT_ does not return, and symWindowCreate dereferences mem
    // (dev_runtime.cc, win->memory = mem then mem->bigOffset), so a failed
    // obtain would turn a reported failure into a segfault with no gtest output.
    if (mem == nullptr) return nullptr;
    ncclWindow_vidmem* winDev = nullptr;
    EXPECT_EQ(symWindowCreate(comm, mem, 0, userPtr, 4096, 0, localReg, &winDev, nullptr, nullptr), ncclSuccess);
    return winDev;
  }
};

// The happy path: the table slot is cleared and the sorted list shrinks.
TEST_F(SymWindowDestroyTest, Succeeds_ClearsTableSlotAndSortedEntry) {
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  ASSERT_EQ(comm->devrState.windowTable->entries[0].window, winDev);

  EXPECT_EQ(symWindowDestroy(comm, winDev, nullptr), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(comm->devrState.windowTable->entries[0].window, nullptr);
  EXPECT_EQ(comm->devrState.memHead, nullptr);  // the memory went with it
}

// Destroying one of two windows at the same address removes only that entry.
TEST_F(SymWindowDestroyTest, SameAddress_RemovesOnlyTheDestroyedEntry) {
  void* userPtr = reinterpret_cast<void*>(0x100000);
  ncclWindow_vidmem* first = MakeWindow(userPtr);
  ncclWindow_vidmem* second = MakeWindow(userPtr);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(first, second);

  ncclDevrState* devr = &comm->devrState;
  ASSERT_EQ(devr->winSortedCount, 2);
  ASSERT_NE(devr->memHead, nullptr);
  ASSERT_EQ(devr->memHead->next, nullptr);
  ASSERT_EQ(devr->memHead->refCount, 2);
  ncclDevrWindow* earlier = devr->winSorted[0].win;
  ncclDevrWindow* later = devr->winSorted[1].win;
  ASSERT_EQ(earlier->vidmem, first);
  ASSERT_EQ(later->vidmem, second);
  ASSERT_EQ(devr->winSorted[0].userAddr, reinterpret_cast<uintptr_t>(userPtr));
  ASSERT_EQ(devr->winSorted[1].userAddr, reinterpret_cast<uintptr_t>(userPtr));

  EXPECT_EQ(symWindowDestroy(comm, first, nullptr), ncclSuccess);
  ASSERT_EQ(devr->winSortedCount, 1);
  EXPECT_EQ(devr->winSorted[0].win, later);
  EXPECT_EQ(devr->winSorted[0].userAddr, reinterpret_cast<uintptr_t>(userPtr));
  ASSERT_NE(devr->memHead, nullptr);
  EXPECT_EQ(devr->memHead->refCount, 1);

  ncclDevrWindow* found = nullptr;
  EXPECT_EQ(ncclDevrFindWindow(comm, userPtr, &found), ncclSuccess);
  EXPECT_EQ(found, later);

  EXPECT_EQ(symWindowDestroy(comm, second, nullptr), ncclSuccess);
  EXPECT_EQ(devr->winSortedCount, 0);
  EXPECT_EQ(devr->memHead, nullptr);
}

// Branch: the multi-segment window array is released only when one exists.
TEST_F(SymWindowDestroyTest, MultiSegmentWins_AreFreed) {
  comm->devrState.ginEnabled = true;  // only the GIN arm attaches an array to free
  ncclSegmentWindow segWins{};
  ScopedHook segAlloc(g_devrAllocAndPopulateSegmentWindows,
                      [&](ncclDevrState*, ncclDevrMemory*, hipStream_t, ncclSegmentWindow** out) {
                        *out = &segWins;
                        return ncclSuccess;
                      });
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));

  std::vector<void*> freed;
  ScopedHook poolFree(g_devrShadowPoolFree, [&](ncclShadowPool*, void* obj, hipStream_t) {
    freed.push_back(obj);
    return ncclSuccess;
  });
  EXPECT_EQ(symWindowDestroy(comm, winDev, nullptr), ncclSuccess);
  EXPECT_NE(std::find(freed.begin(), freed.end(), static_cast<void*>(&segWins)), freed.end());
  EXPECT_NE(std::find(freed.begin(), freed.end(), static_cast<void*>(winDev)), freed.end());
}

// Branch: no segment array, so only the descriptor is released.
TEST_F(SymWindowDestroyTest, NoMultiSegmentWins_FreesOnlyDescriptor) {
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));

  ScopedHook poolFree(g_devrShadowPoolFree,
                      [](ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; });
  EXPECT_EQ(symWindowDestroy(comm, winDev, nullptr), ncclSuccess);
  EXPECT_EQ(poolFree.calls, 1);
}

// Branch: the table search walks the chain. The 33rd window lives in the second
// table, so finding it means following next rather than giving up at 32.
TEST_F(SymWindowDestroyTest, WindowInChainedTable_IsFound) {
  ncclWindow_vidmem* last = nullptr;
  for (int i = 0; i < 33; i++) {
    last = MakeWindow(reinterpret_cast<void*>(0x100000 + i * 0x1000));
  }
  ncclDevCommWindowTable* second = comm->devrState.windowTable->next;
  ASSERT_NE(second, nullptr);
  ASSERT_EQ(second->entries[0].window, last);

  EXPECT_EQ(symWindowDestroy(comm, last, nullptr), ncclSuccess);
  EXPECT_EQ(second->entries[0].window, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 32);
}

// Branch: the cleanup label reached from a failure. However teardown went, the
// window must still leave the sorted list -- leaving it there would dangle.
//
// The return code is deliberately not asserted. remove_winSorted ends with
// NCCLCHECKGOTO on the map removal, and that macro assigns unconditionally, so
// a successful removal overwrites the earlier error with ncclSuccess. Asserting
// either value would lock that in. Written up against AICOMRCCL-2180.
TEST_F(SymWindowDestroyTest, TeardownFailure_StillRemovesFromSortedList) {
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));
  ScopedHook poolFree(g_devrShadowPoolFree,
                      [](ncclShadowPool*, void*, hipStream_t) { return ncclSystemError; });

  symWindowDestroy(comm, winDev, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(poolFree.calls, 1);
}

// Branch: clearing the window's slot in the device-side table fails. That jumps
// straight to remove_winSorted, so the later shadow frees are skipped. The
// deregister is the first statement at that label, so a registration handed
// off with the window is still released. The sorted list is still tidied up.
// As with TeardownFailure above, the returned code is not asserted: the same
// overwrite-with-success at the cleanup label applies here.
TEST_F(SymWindowDestroyTest, TableClearFails_StillRemovesFromSortedList) {
  void* localReg = reinterpret_cast<void*>(0xD0);
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000), localReg);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);

  ScopedHook clear(g_hipMemsetAsync,
                   [](void*, int, size_t, hipStream_t) { return hipErrorInvalidValue; });
  ScopedHook poolFree(g_devrShadowPoolFree,
                      [](ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; });
  void* deregHandle = nullptr;
  ScopedHook dereg(g_devrNcclCommDeregister, [&](const ncclComm_t, void* handle) {
    deregHandle = handle;
    return ncclSuccess;
  });

  symWindowDestroy(comm, winDev, nullptr);
  EXPECT_EQ(clear.calls, 1);
  EXPECT_EQ(poolFree.calls, 0);  // jumped past the frees
  EXPECT_EQ(dereg.calls, 1);     // early jump still releases the handed-off registration
  EXPECT_EQ(deregHandle, localReg);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}


// ---------------------------------------------------------------------------
// windowCloseIpcPeers releases the IPC mappings a non-symmetric window opened
// onto its node-local peers. Our own slot was never opened, and a peer that
// failed to map has a null entry, so both are skipped.

class WindowCloseIpcPeersTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrWindow win{};
  std::vector<void*> allocBase;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 1;  // differs from 0 so "skip self" is observable

    allocBase = {reinterpret_cast<void*>(0xA000), reinterpret_cast<void*>(0xB000),
                 reinterpret_cast<void*>(0xC000)};
    win.ipcPeerPtrsAllocBase = allocBase.data();
    win.ipcPeerCount = 3;
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }
};

// Branch: no peer table means IPC was never active for this window.
TEST_F(WindowCloseIpcPeersTest, NoPeerTable_ClosesNothing) {
  win.ipcPeerPtrsAllocBase = nullptr;
  ScopedHook close(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });

  windowCloseIpcPeers(comm, &win);
  EXPECT_EQ(close.calls, 0);
}

// Branch: every peer is closed except our own slot, which was never opened.
TEST_F(WindowCloseIpcPeersTest, ClosesPeersButNotSelf) {
  std::vector<void*> closed;
  ScopedHook close(g_hipIpcCloseMemHandle, [&](void* p) {
    closed.push_back(p);
    return hipSuccess;
  });

  windowCloseIpcPeers(comm, &win);
  ASSERT_EQ(closed.size(), 2u);
  EXPECT_EQ(closed[0], allocBase[0]);
  EXPECT_EQ(closed[1], allocBase[2]);  // index 1 is lsaTeamSelf
}

// Branch: a peer that never mapped has a null entry and is skipped.
TEST_F(WindowCloseIpcPeersTest, NullPeerEntry_IsSkipped) {
  allocBase[0] = nullptr;
  std::vector<void*> closed;
  ScopedHook close(g_hipIpcCloseMemHandle, [&](void* p) {
    closed.push_back(p);
    return hipSuccess;
  });

  windowCloseIpcPeers(comm, &win);
  ASSERT_EQ(closed.size(), 1u);
  EXPECT_EQ(closed[0], allocBase[2]);
}

// The close is CUDACHECKIGNORE'd, so one failure must not abandon the rest --
// this runs during teardown, where stopping early would leak the remaining
// mappings.
TEST_F(WindowCloseIpcPeersTest, CloseFails_StillClosesRemainingPeers) {
  ScopedHook close(g_hipIpcCloseMemHandle, [](void*) { return hipErrorInvalidValue; });

  windowCloseIpcPeers(comm, &win);
  EXPECT_EQ(close.calls, 2);
}

// Branch: ipcPeerIsCuMem selects ncclCudaFree per peer; legacy peers still use
// cudaIpcCloseMemHandle. Peer 0 is cuMem, peer 2 is legacy (self at index 1 is
// skipped). Shutdown short-circuits ncclCudaFree so the fake pointer is not
// handed to HIP.
TEST_F(WindowCloseIpcPeersTest, MixedCuMemAndLegacy_TakesMatchingRelease) {
  uint8_t isCuMem[3] = {1, 0, 0};
  win.ipcPeerIsCuMem = isCuMem;

  std::vector<void*> ipcClosed;
  ScopedHook close(g_hipIpcCloseMemHandle, [&](void* p) {
    ipcClosed.push_back(p);
    return hipSuccess;
  });

  // The flag keeps the real free inert; the shim above is what makes the call
  // itself observable, since ncclCudaFree early-returns on it.
  g_devrCudaFreeCalls.clear();
  rcclShutdownFlag().store(true, std::memory_order_release);
  windowCloseIpcPeers(comm, &win);
  rcclShutdownFlag().store(false, std::memory_order_release);

  // Index 1 is lsaTeamSelf and skipped. Peer 0 is cuMem and peer 2 is legacy, so
  // each arm takes its own release and neither takes the other's.
  ASSERT_EQ(ipcClosed.size(), 1u);
  EXPECT_EQ(ipcClosed[0], allocBase[2]);
  ASSERT_EQ(g_devrCudaFreeCalls.size(), 1u);
  EXPECT_EQ(g_devrCudaFreeCalls[0], allocBase[0]);
  g_devrCudaFreeCalls.clear();
}


// ---------------------------------------------------------------------------
// windowRegisterNonSym registers a window that is not backed by the symmetric
// VMM machinery. Three stages, the first two conditional:
//
//   1. intra-node IPC mapping   when lsaTeamSize > 1
//   2. inter-node RMA MR        when hostRmaSupport and the team is not the comm
//   3. the device-side handle, always
//
// This suite covers stage 3 and the local case where neither stage 1 nor 2
// applies; the IPC and RMA stages follow below.

class WindowRegisterNonSymTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> lsaRankList;
  std::vector<ncclPeerInfo> peers;
  void* const kUserPtr = reinterpret_cast<void*>(0x100000);

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 0;
    comm->nRanks = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 0;
    devr->lsaDomainSize = devr->lsaTeamSize = 1;  // local: no IPC stage
    lsaRankList.assign({0});
    devr->lsaDomainRankList = devr->lsaTeamRankList = lsaRankList.data();

    peers.assign(4, ncclPeerInfo{});
    comm->peerInfo = peers.data();
  }

  void TearDown() override {
    ncclDevrState* devr = &comm->devrState;
    ReclaimDevrWindows(comm);
    devr->lsaDomainRankList = devr->lsaTeamRankList = nullptr;  // borrowed, not malloc'd
    ResetDevRuntimeMicroFakes();
  }

  ncclResult_t Register(ncclWindow_t* out, size_t size = 4096) {
    return windowRegisterNonSym(comm, kUserPtr, size, /*winFlags=*/0, /*localRegHandle=*/nullptr, out);
  }
};

// The local case: a single-rank team with no host RMA skips both optional
// stages and still produces a usable window.
TEST_F(WindowRegisterNonSymTest, LocalOnly_RegistersWithoutIpcOrRma) {
  ScopedHook ipcGet(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) { return hipSuccess; });
  ScopedHook rma(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_NE(out, nullptr);
  EXPECT_EQ(ipcGet.calls, 0);
  EXPECT_EQ(rma.calls, 0);

  ncclDevrState* devr = &comm->devrState;
  ASSERT_EQ(devr->winSortedCount, 1);
  ncclDevrWindow* win = devr->winSorted[0].win;
  EXPECT_EQ(win->userPtr, kUserPtr);
  EXPECT_EQ(win->size, 4096u);
  EXPECT_EQ(win->memory, nullptr);  // non-sym windows have no backing ncclDevrMemory
  EXPECT_EQ(win->ipcPeerCount, 0);
}

// Stage 3 fills the device-side header, which is how the kernel finds its way
// back to the host window.
TEST_F(WindowRegisterNonSymTest, PopulatesDeviceHeader) {
  comm->rank = 5;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  // dev == host under the shadow-pool fake, so the header is readable directly.
  auto* header = reinterpret_cast<ncclWindow_vidmem*>(out);
  EXPECT_EQ(header->worldRank, 5);
  EXPECT_EQ(header->lsaRank, 0);
  EXPECT_EQ(header->winHost, static_cast<void*>(comm->devrState.winSorted[0].win));
}

// Windows are kept in address order regardless of registration order.
TEST_F(WindowRegisterNonSymTest, InsertsIntoSortedListByAddress) {
  ncclWindow_t a = nullptr, b = nullptr;
  ASSERT_EQ(windowRegisterNonSym(comm, reinterpret_cast<void*>(0x300000), 4096, 0, nullptr, &a), ncclSuccess);
  ASSERT_EQ(windowRegisterNonSym(comm, reinterpret_cast<void*>(0x100000), 4096, 0, nullptr, &b), ncclSuccess);

  ncclDevrState* devr = &comm->devrState;
  ASSERT_EQ(devr->winSortedCount, 2);
  EXPECT_EQ(devr->winSorted[0].userAddr, 0x100000u);
  EXPECT_EQ(devr->winSorted[1].userAddr, 0x300000u);
}

// Branch: the shadow-pool allocation fails, so nothing is published and the
// caller's out-pointer is cleared rather than left dangling.
TEST_F(WindowRegisterNonSymTest, ShadowAllocFails_ClearsOutputAndPublishesNothing) {
  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [](ncclShadowPool*, size_t, void**, void**, hipStream_t) { return ncclSystemError; });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: the stream needed for stage 3 cannot be created.
TEST_F(WindowRegisterNonSymTest, StreamCreateFails_ClearsOutput) {
  ScopedHook create(g_hipStreamCreateWithFlags,
                    [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: the window header copy fails. Unlike the rest of this function that
// check is hand-rolled rather than a CUDACHECK, so it is worth driving: it
// warns and jumps to fail, leaving nothing in the sorted list.
TEST_F(WindowRegisterNonSymTest, HeaderCopyFails_ClearsOutput) {
  ScopedHook copy(g_hipMemcpyAsync,
                  [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipErrorInvalidValue; });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}


// ---------------------------------------------------------------------------
// windowRegisterNonSym stages 1 and 2. Stage 1 exchanges IPC handles across the
// node-local team and maps each peer in another process. Our own slot and a
// peer in our own process are used through their own pointers. Stage 2
// registers an inter-node MR when the team is smaller than the communicator.

class WindowRegisterNonSymIpcTest : public WindowRegisterNonSymTest {
protected:
  // The record windowRegisterNonSym all-gathers. Same type as production.
  using ExchangeEntry = ncclDevrNonSymExchangeEntry;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    WindowRegisterNonSymTest::SetUp();
    comm->nRanks = 4;
    comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 3;
    comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
    lsaRankList.assign({0, 1, 2});
    comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
    // Distinct host/pid hashes per rank, so no peer looks like our own process.
    // One GPU per rank, so a same-process peer is on another device. Device
    // numbers differ from rank numbers, so passing one for the other shows.
    comm->cudaDev = 3;
    for (int r = 0; r < 4; r++) {
      peers[r].hostHash = 100 + r;
      peers[r].pidHash = 200 + r;
      peers[r].cudaDev = 3 - r;
    }
  }

  // The pointer each rank publishes for its own window.
  static void* PeerUserAddr(int r) { return reinterpret_cast<void*>(0x700000 + 0x10000 * r); }

  // Publish the team's exchange entries, as the all-gather would. Each peer
  // reports a distinct process unless told to impersonate ours.
  std::function<ncclResult_t(void*, int*, int, int, void*, int)> GatherPeers(int sameProcRank = -1) {
    return GatherPeersWith([](ExchangeEntry&, int, int) {}, sameProcRank);
  }

  // The same record, with a hook to rewrite each entry once the defaults are
  // in. The refusal cases differ from the baseline in one or two fields, and
  // restating the whole record in each of them means a field added later gets
  // set in one place and stays silently zero in the rest.
  std::function<ncclResult_t(void*, int*, int, int, void*, int)> GatherPeersWith(
      std::function<void(ExchangeEntry& e, int r, int self)> mutate, int sameProcRank = -1) {
    return [this, mutate, sameProcRank](void*, int*, int self, int size, void* buf, int) {
      auto* e = static_cast<ExchangeEntry*>(buf);
      for (int r = 0; r < size; r++) {
        e[r].hostHash = (r == self || r == sameProcRank) ? peers[0].hostHash : 500 + r;
        e[r].pidHash = (r == self || r == sameProcRank) ? peers[0].pidHash : 600 + r;
        e[r].userOffset = 64 * r;
        e[r].userSize = 4096;
        e[r].allocSize = 8192;  // covers userOffset + userSize for this team
        e[r].isCuMem = 0;
        e[r].userAddr = reinterpret_cast<uint64_t>(PeerUserAddr(r));
        mutate(e[r], r, self);
      }
      return ncclSuccess;
    };
  }
};

// Stage 1: peers in other processes are mapped; our own slot reuses the local
// pointer rather than opening a handle against ourselves.
TEST_F(WindowRegisterNonSymIpcTest, MapsPeersAndReusesSelf) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(open.calls, 2);  // ranks 1 and 2, not ourselves

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  ASSERT_EQ(win->ipcPeerCount, 3);
  EXPECT_EQ(win->ipcPeerPtrs[0], kUserPtr);  // self reuses the caller's pointer
  // Peers are the mapped base advanced by the offset each reported.
  EXPECT_EQ(win->ipcPeerPtrs[1], static_cast<char*>(reinterpret_cast<void*>(0x900000)) + 64);
  EXPECT_EQ(win->ipcPeerPtrs[2], static_cast<char*>(reinterpret_cast<void*>(0x900000)) + 128);
}

// ROCM-33799: with cuMem off no probe runs, so an error the application has not read yet
// must survive registration.
TEST_F(WindowRegisterNonSymIpcTest, NoCuMemProbe_KeepsCallerLastError) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  StickyHipLastError lastError;
  lastError.pending = hipErrorOutOfMemory;

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(lastError.pending, hipErrorOutOfMemory);
}

// A peer in our own process (one process driving several GPUs) shares our
// address space, so the pointer it published is used as is. No IPC handle is
// opened for it, and this device gets peer access to the peer's device.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessPeer_UsesPeerPointer) {
  // LSA rank 1 is world rank 3 (device 0), so a lookup by LSA rank instead of
  // world rank picks the wrong device.
  lsaRankList.assign({0, 3, 2});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers(/*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  std::vector<int> peerAccessTo;
  ScopedHook enable(g_hipDeviceEnablePeerAccess, [&](int dev, unsigned int) {
    peerAccessTo.push_back(dev);
    return hipSuccess;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(open.calls, 1);                          // only rank 2, the other process
  EXPECT_EQ(peerAccessTo, std::vector<int>({0}));  // LSA rank 1's device, and only that one

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  EXPECT_EQ(win->ipcPeerPtrs[1], PeerUserAddr(1));
  EXPECT_EQ(win->ipcPeerPtrsAllocBase[1], nullptr);  // not ours to close
  // The other-process peer is still the IPC mapping plus its offset.
  EXPECT_EQ(win->ipcPeerPtrs[2], static_cast<char*>(reinterpret_cast<void*>(0x900000)) + 128);

  // What a put to rank 1 resolves: the peer's pointer plus the offset, not an error.
  void* dst = nullptr;
  ASSERT_EQ(ncclDevrGetLsaRankPtr(comm, win, 0x40, /*lsaRank=*/1, &dst), ncclSuccess);
  EXPECT_EQ(dst, static_cast<char*>(PeerUserAddr(1)) + 0x40);
}

// The P2P transport or an earlier window may have enabled peer access already.
// HIP reports that as an error, which is fine here, and the error must not be
// left behind for the application to read.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessPeer_PeerAccessAlreadyEnabled_UsesPeerPointer) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers(/*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  StickyHipLastError lastError;
  ScopedHook enable(g_hipDeviceEnablePeerAccess,
                    [&](int, unsigned int) { return lastError.Fail(hipErrorPeerAccessAlreadyEnabled); });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(enable.calls, 1);
  EXPECT_EQ(lastError.pending, hipSuccess);

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  EXPECT_EQ(win->ipcPeerPtrs[1], PeerUserAddr(1));
}

// Same-process peer without peer access: registration succeeds, the slot stays
// unmapped, and a one-sided op to it returns ncclInvalidUsage.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessPeer_NoPeerAccess_UnmappedAndRejectedAtUse) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers(/*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  StickyHipLastError lastError;
  ScopedHook enable(g_hipDeviceEnablePeerAccess,
                    [&](int, unsigned int) { return lastError.Fail(hipErrorPeerAccessUnsupported); });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(enable.calls, 1);
  EXPECT_EQ(lastError.pending, hipSuccess);
  EXPECT_EQ(open.calls, 1);  // the other-process peer is still mapped

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  EXPECT_EQ(win->ipcPeerPtrs[1], nullptr);
  EXPECT_EQ(win->ipcPeerPtrsAllocBase[1], nullptr);
  EXPECT_NE(win->ipcPeerPtrs[2], nullptr);

  void* dst = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, win, 0, /*lsaRank=*/1, &dst), ncclInvalidUsage);
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, win, 0, /*lsaRank=*/2, &dst), ncclSuccess);
}

// A same-process peer on another GPU whose buffer is a cuMem allocation (cuMem
// on, but not on the symmetric path) stays unmapped. Peer access does not grant
// access to cuMem memory, so its pointer could fault on this device. A one-sided
// op to it fails with ncclInvalidUsage instead.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessCuMemPeer_LeftUnmapped) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int) { e.isCuMem = (r == 1) ? 1 : 0; },
                                    /*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook enable(g_hipDeviceEnablePeerAccess, [](int, unsigned int) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(enable.calls, 0);
  EXPECT_EQ(open.calls, 1);  // rank 2 only

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  EXPECT_EQ(win->ipcPeerPtrs[1], nullptr);
  void* dst = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, win, 0, /*lsaRank=*/1, &dst), ncclInvalidUsage);
}

// A same-process cuMem peer on this same GPU (several ranks per GPU, as with
// NCCL_MULTI_RANK_GPU_ENABLE=1) is mapped: this device owns that memory, so it
// is already accessible here, and no peer access is needed.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessCuMemPeerOnSameDevice_IsMapped) {
  peers[1].cudaDev = comm->cudaDev;
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int) { e.isCuMem = (r == 1) ? 1 : 0; },
                                    /*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook enable(g_hipDeviceEnablePeerAccess, [](int, unsigned int) {
    ADD_FAILURE() << "a device needs no peer access to itself";
    return hipErrorInvalidDevice;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(enable.calls, 0);

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  EXPECT_EQ(win->ipcPeerPtrs[1], PeerUserAddr(1));
  EXPECT_EQ(win->ipcPeerPtrsAllocBase[1], nullptr);  // not ours to close
  void* dst = nullptr;
  ASSERT_EQ(ncclDevrGetLsaRankPtr(comm, win, 0x40, /*lsaRank=*/1, &dst), ncclSuccess);
  EXPECT_EQ(dst, static_cast<char*>(PeerUserAddr(1)) + 0x40);
}

// Two ranks of one process on the same GPU need no peer access: the memory is
// already on this device.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessPeerOnSameDevice_SkipsPeerAccess) {
  peers[1].cudaDev = comm->cudaDev;
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers(/*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook enable(g_hipDeviceEnablePeerAccess, [](int, unsigned int) {
    ADD_FAILURE() << "a device needs no peer access to itself";
    return hipErrorInvalidDevice;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(enable.calls, 0);

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  EXPECT_EQ(win->ipcPeerPtrs[1], PeerUserAddr(1));
}

// Window sizes may differ across ranks, and the caller keeps its accesses in
// range. So a same-process peer with a smaller window is still mapped. Failing
// here would also leave the other ranks waiting in the barrier that follows.
TEST_F(WindowRegisterNonSymIpcTest, SameProcessPeerWithSmallerWindow_IsMapped) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith(
                        [](ExchangeEntry& e, int r, int) {
                          if (r != 1) return;
                          e.userOffset = 0;
                          e.userSize = 1024;  // smaller than this rank's 4096-byte window
                          e.allocSize = 1024;
                        },
                        /*sameProcRank=*/1));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook enable(g_hipDeviceEnablePeerAccess, [](int, unsigned int) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSorted[0].win->ipcPeerPtrs[1], PeerUserAddr(1));
}

// Branch: a peer exported a cuMem handle and this rank has cuMem disabled. The
// import must fail rather than feed those bytes to the legacy IPC opener.
// ncclCuMemEnable() is stubbed to 0 for this suite. The opener hook is what
// distinguishes this refusal from a deleted guard falling into the fail-loud
// cudaIpcOpenMemHandle stub: without it, both paths produce the same
// (not ncclSuccess, out == nullptr, winSortedCount == 0).
TEST_F(WindowRegisterNonSymIpcTest, CuMemPeerWhileDisabled_Fails) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int self) { e.isCuMem = (r == self) ? 0 : 1; }));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void**, hipIpcMemHandle_t, unsigned int) {
    ADD_FAILURE() << "a cuMem peer must be refused before the legacy IPC opener";
    return hipErrorInvalidValue;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(open.calls, 0);
}

// Branch: a peer's user range does not fit in the allocation it published.
// The offset is near SIZE_MAX so userOffset + userSize would wrap and the old
// sum comparison would accept it.
TEST_F(WindowRegisterNonSymIpcTest, UserRangeExceedsAlloc_Fails) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int self) {
                      if (r == self) return;
                      e.userOffset = static_cast<size_t>(-1) - 16;
                      e.userSize = 64;  // userOffset + userSize wraps past 0
                      e.allocSize = 4096;
                    }));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void**, hipIpcMemHandle_t, unsigned int) {
    ADD_FAILURE() << "a peer whose published range does not fit must not be mapped";
    return hipErrorInvalidValue;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(open.calls, 0);
}

// The same refusal without the wrap: the offset is inside the allocation, so
// the first clause passes and only `userSize > allocSize - userOffset` can
// reject it. Without this the anti-wrap clause is deletable, since the case
// above short-circuits before reaching it.
TEST_F(WindowRegisterNonSymIpcTest, UserRangeOverrunsAllocWithoutWrapping_Fails) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int self) {
                      if (r == self) return;
                      // 2048 + 4096 overruns 4096 by exactly one window, and
                      // the sum does not wrap, so the second clause decides.
                      e.userOffset = 2048;
                      e.allocSize = 4096;
                    }));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void**, hipIpcMemHandle_t, unsigned int) {
    ADD_FAILURE() << "a peer whose published range overruns its allocation must not be mapped";
    return hipErrorInvalidValue;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(open.calls, 0);
}

// The bound is the local window size, not the size the peer published. A peer
// reporting userSize 0 at the very end of its allocation is self-consistent, so
// a check against its own size accepts it, but ncclDevrGetLsaRankPtr still
// admits every offset below the local 4096 and adds it to a pointer already at
// the end of the mapping. Comparing peers[r].userSize here passes this case.
TEST_F(WindowRegisterNonSymIpcTest, PeerRangeTooSmallForLocalWindow_Fails) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int self) {
                      if (r == self) return;
                      // Nothing left after the offset, and the peer claims to
                      // want nothing, so both clauses pass against its size.
                      e.userOffset = 4096;
                      e.userSize = 0;
                      e.allocSize = 4096;
                    }));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void**, hipIpcMemHandle_t, unsigned int) {
    ADD_FAILURE() << "a peer whose allocation cannot hold the local window must not be mapped";
    return hipErrorInvalidValue;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: the address-range lookup fails, so the exchange never happens.
TEST_F(WindowRegisterNonSymIpcTest, AddressRangeFails_ReturnsErrorWithoutGathering) {
  ScopedHook range(g_hipMemGetAddressRange,
                   [](hipDeviceptr_t*, size_t*, hipDeviceptr_t) { return hipErrorInvalidValue; });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());

  ncclWindow_t out = nullptr;
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(gather.calls, 0);
  EXPECT_EQ(out, nullptr);
}

// Branch: our own handle cannot be exported.
TEST_F(WindowRegisterNonSymIpcTest, IpcGetHandleFails_ReturnsError) {
  ScopedHook ipcGet(g_hipIpcGetMemHandle,
                    [](hipIpcMemHandle_t*, void*) { return hipErrorInvalidValue; });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());

  ncclWindow_t out = nullptr;
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(gather.calls, 0);
}

// Branch: mapping a peer fails. The peers already opened must be closed rather
// than leaked, which is the only observable difference between a clean failure
// and a leaking one.
TEST_F(WindowRegisterNonSymIpcTest, PeerOpenFails_ClosesAlreadyOpenedPeers) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  int opened = 0;
  ScopedHook open(g_hipIpcOpenMemHandle, [&](void** ptr, hipIpcMemHandle_t, unsigned int) {
    if (++opened == 2) return hipErrorInvalidValue;  // rank 1 maps, rank 2 fails
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook close(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(open.calls, 2);
  EXPECT_EQ(close.calls, 1);  // the one that succeeded
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: the post-mapping barrier fails, which happens after the window is
// already in the sorted list -- so registration must take it back out.
TEST_F(WindowRegisterNonSymIpcTest, BarrierFails_RevertsSortedInsert) {
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook barrier(g_devrBootstrapIntraNodeBarrier,
                     [](void*, int*, int, int, int) { return ncclSystemError; });
  ScopedHook close(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(barrier.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);  // insert reverted
}

// Stage 2: a team smaller than the communicator means remote ranks exist, so
// the inter-node MR is registered.
TEST_F(WindowRegisterNonSymIpcTest, HostRmaWithRemoteRanks_RegistersMr) {
  comm->hostRmaSupport = true;  // lsaTeamSize 3 < nRanks 4
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(connect.calls, 1);
  EXPECT_EQ(reg.calls, 1);
}

// Branch: the team spans the whole communicator, so there is no remote rank to
// reach and the MR is skipped even with host RMA available.
TEST_F(WindowRegisterNonSymIpcTest, HostRmaButTeamSpansComm_SkipsMr) {
  comm->hostRmaSupport = true;
  comm->nRanks = 3;  // equal to lsaTeamSize
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: NCCL_RMA_DISABLE turns the proxy off, so neither the connect nor the
// MR happens even with host RMA and remote ranks -- the same outcome the
// symmetric path gets from ncclRmaProxyEnabled.
TEST_F(WindowRegisterNonSymIpcTest, HostRmaButRmaDisabled_SkipsConnectAndMr) {
  comm->hostRmaSupport = true;  // lsaTeamSize 3 < nRanks 4
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "RMA_DISABLE" ? 1 : deftVal;
  });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook connect(g_devrRmaProxyConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrRmaProxyRegister, [](ncclComm*, void*, size_t, void*[]) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_EQ(connect.calls, 0);
  EXPECT_EQ(reg.calls, 0);
}

// Branch: the MR registration fails.
TEST_F(WindowRegisterNonSymIpcTest, RmaRegisterFails_ReturnsError) {
  comm->hostRmaSupport = true;
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, GatherPeers());
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });
  ScopedHook reg(g_devrRmaProxyRegister,
                 [](ncclComm*, void*, size_t, void*[]) { return ncclSystemError; });
  ScopedHook close(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}


// ---------------------------------------------------------------------------
// windowRegisterNonSym stage 1, cuMem arm. cudaIpcGetMemHandle rejects a VMM
// allocation, so the exporter retains its allocation handle and the importer
// resolves it through the owner's proxy -- the same exchange
// ncclP2pImportShareableBuffer performs for registered buffers. GIN windows
// always take this arm, because GIN requires NCCL_CUMEM_ENABLE=1.
//
// ncclCuMemEnable() is a controllable seam here (fakes/nccl_fakes.cc), so this
// suite arms it rather than inheriting the suite above, whose default of 0
// reaches only the refusals.

class WindowRegisterNonSymCuMemTest : public WindowRegisterNonSymIpcTest {
protected:
  // The retained local handle, and the base the importer maps each peer at.
  const hipMemGenericAllocationHandle_t kRetained =
      reinterpret_cast<hipMemGenericAllocationHandle_t>(0x5150);
  void* const kPeerBase = reinterpret_cast<void*>(0x900000);
  hipMemAllocationHandleType savedHandleType = ncclCuMemHandleType;

  void SetUp() override {
    WindowRegisterNonSymIpcTest::SetUp();
    // Only POSIX-FD exports the raw handle through the owner's proxy; the arm
    // is gated on it, so pin it rather than relying on the fake's default.
    ncclCuMemHandleType = hipMemHandleTypePosixFileDescriptor;
  }
  void TearDown() override {
    ncclCuMemHandleType = savedHandleType;
    WindowRegisterNonSymIpcTest::TearDown();
  }

  // Report the queried pointer as its own allocation base, with segments of
  // segSize. The walk inside ncclCuMemGetAddressRange advances by the size each
  // query reports, so a zero size -- the seam's default -- spins forever.
  std::function<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> AddressRangeOf(size_t segSize) {
    return [segSize](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
      if (pbase) *pbase = dptr;
      if (psize) *psize = segSize;
      return hipSuccess;
    };
  }

  // Same, but with the queried pointer sitting `below` bytes inside its
  // allocation. AddressRangeOf puts the base on the pointer, which makes
  // userOffset 0 and allocSize equal to the window size, so the three fields a
  // rank publishes about itself all carry the same value and swapping any of
  // them for another still passes. Separating the base gives each one a
  // distinct value. Keep below + window <= segSize or the walk sees a second
  // segment and registration is refused.
  std::function<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> AddressRangeBelow(size_t below,
                                                                                        size_t segSize) {
    return [below, segSize](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
      if (pbase) *pbase = static_cast<hipDeviceptr_t>(static_cast<char*>(dptr) - below);
      if (psize) *psize = segSize;
      return hipSuccess;
    };
  }

  // What this rank wrote into its own slot, captured before the hook overwrites
  // the buffer with synthetic peers. A gather hook that overwrites every entry
  // hides the published record completely, so nothing can check that a rank
  // broadcasts something its own importer would accept.
  ExchangeEntry publishedSelf{};
  bool capturedSelf = false;

  // Publish every peer as a cuMem exporter over an allocSize-byte allocation.
  std::function<ncclResult_t(void*, int*, int, int, void*, int)> GatherCuMemPeers(size_t allocSize) {
    return [this, allocSize](void*, int*, int self, int size, void* buf, int) {
      auto* e = static_cast<ExchangeEntry*>(buf);
      publishedSelf = e[self];
      capturedSelf = true;
      for (int r = 0; r < size; r++) {
        e[r].hostHash = (r == self) ? peers[0].hostHash : 500 + r;
        e[r].pidHash = (r == self) ? peers[0].pidHash : 600 + r;
        e[r].userOffset = 64 * r;
        e[r].userSize = 4096;
        e[r].allocSize = allocSize;
        e[r].isCuMem = 1;
        e[r].cuMemHandle = 0xAB00 + r;  // the exporter's handle, opaque to us
      }
      return ncclSuccess;
    };
  }

  // Shared cuMem export + import seams for the VMM registration path. Only the
  // address-range hook and the proxy-fd behaviour differ between the happy path
  // and the peer-import failure case; a seam added to the import path later
  // lands here once. ScopedHook is immovable, so this is a local aggregate
  // constructed in place rather than returned from a factory. Members spell the
  // signature: CTAD is not allowed on a non-static data member.
  struct CuMemImportBaseline {
    ScopedHook<int()> cuMem;
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)> retain;
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)> release;
    ScopedHook<ncclResult_t(void*, int*, int, int, void*, int)> gather;
    ScopedHook<hipError_t(size_t*, const hipMemAllocationProp*, hipMemAllocationGranularity_flags)>
        granularity;
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType)> import;
    ScopedHook<hipError_t(void**, size_t, size_t, void*, unsigned long long)> reserve;
    ScopedHook<hipError_t(void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long)> map;
    ScopedHook<hipError_t(void*, size_t, const hipMemAccessDesc*, size_t)> setAccess;

    CuMemImportBaseline(hipMemGenericAllocationHandle_t retained, void* peerBase,
                        std::function<ncclResult_t(void*, int*, int, int, void*, int)> gatherFn)
        : cuMem(g_cuMemEnable, [] { return 1; }),
          retain(g_hipMemRetainAllocationHandle,
                 [retained](hipMemGenericAllocationHandle_t* h, void*) {
                   if (h) *h = retained;
                   return hipSuccess;
                 }),
          release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; }),
          gather(g_devrBootstrapIntraNodeAllGather, std::move(gatherFn)),
          granularity(g_hipMemGetAllocationGranularity,
                      [](size_t* g, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) {
                        if (g) *g = 4096;
                        return hipSuccess;
                      }),
          import(g_hipMemImportFromShareableHandle,
                 [](hipMemGenericAllocationHandle_t* h, void*, hipMemAllocationHandleType) {
                   if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x6060);
                   return hipSuccess;
                 }),
          reserve(g_hipMemAddressReserve,
                  [peerBase](void** p, size_t, size_t, void*, unsigned long long) {
                    if (p) *p = peerBase;
                    return hipSuccess;
                  }),
          map(g_hipMemMap,
              [](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
                return hipSuccess;
              }),
          setAccess(g_hipMemSetAccess,
                    [](void*, size_t, const hipMemAccessDesc*, size_t) { return hipSuccess; }) {}
  };
};

// The happy path: a VMM window is exported by handle and every out-of-process
// peer is imported through the proxy rather than through cudaIpcOpenMemHandle.
TEST_F(WindowRegisterNonSymCuMemTest, VmmWindow_ExportsHandleAndImportsPeers) {
  CuMemImportBaseline base(kRetained, kPeerBase, GatherCuMemPeers(8192));
  // The window starts 1 KiB into an 8 KiB allocation, so the three fields this
  // rank publishes about itself -- allocSize 8192, userOffset 1024, userSize
  // 4096 -- are all different and each assertion below pins one expression.
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeBelow(/*below=*/1024, /*segSize=*/8192));
  // The exporter must not reach the legacy handle for a VMM buffer, and the
  // importer must not reach the legacy opener. Both seams default to failing,
  // so a regression surfaces as a failed Register as well as these counts.
  ScopedHook ipcGet(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) { return hipSuccess; });
  ScopedHook ipcOpen(g_hipIpcOpenMemHandle, [](void**, hipIpcMemHandle_t, unsigned int) {
    ADD_FAILURE() << "a cuMem peer must not be opened as a legacy IPC handle";
    return hipErrorInvalidValue;
  });

  std::vector<int> handedOutFds;
  ScopedHook proxyFd(g_ncclProxyClientGetFdBlocking, [&](ncclComm*, int, void*, int* fd) {
    const int dup3d = dup(STDERR_FILENO);
    handedOutFds.push_back(dup3d);
    if (fd) *fd = dup3d;
    return dup3d < 0 ? ncclSystemError : ncclSuccess;
  });
  // The import must be tracked as persist memory with no owner, like
  // transport/net.cc's call: there is no owner entry for a user buffer the
  // exporter never allocated, so a resumable import could not be re-matched.
  std::vector<ncclMemType_t> trackedTypes;
  std::vector<size_t> trackedSizes;
  std::vector<void*> trackedOwners;
  ScopedHook track(g_memTrackImportFromPeer,
                   [&](ncclMemManager*, void*, size_t size, hipMemGenericAllocationHandle_t,
                       hipMemAllocationHandleType, ncclMemType_t memType, int, int, void* ownerPtr) {
                     trackedTypes.push_back(memType);
                     trackedSizes.push_back(size);
                     trackedOwners.push_back(ownerPtr);
                     return ncclSuccess;
                   });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  EXPECT_NE(out, nullptr);

  // Ranks 1 and 2 are imported; our own slot reuses the caller's pointer.
  EXPECT_EQ(proxyFd.calls, 2);
  EXPECT_EQ(base.import.calls, 2);
  EXPECT_EQ(ipcOpen.calls, 0);
  EXPECT_EQ(ipcGet.calls, 0);  // VMM buffers never take the legacy export

  ASSERT_EQ(trackedTypes.size(), 2u);
  EXPECT_EQ(trackedTypes[0], ncclMemPersist);
  EXPECT_EQ(trackedTypes[1], ncclMemPersist);
  // The whole published allocation is mapped, not just the user's slice.
  EXPECT_EQ(trackedSizes[0], 8192u);

  // What this rank broadcast about itself: the retained handle, flagged cuMem,
  // over the segment the handle actually covers. The three sizes are distinct,
  // so publishing userPtr for allocBase or userSize for allocSize is caught.
  ASSERT_TRUE(capturedSelf);
  EXPECT_EQ(publishedSelf.isCuMem, 1);
  EXPECT_EQ(publishedSelf.cuMemHandle, reinterpret_cast<uint64_t>(kRetained));
  EXPECT_EQ(publishedSelf.allocSize, 8192u);  // the whole segment, not the window
  EXPECT_EQ(publishedSelf.userOffset, 1024u);  // where the window starts in it
  EXPECT_EQ(publishedSelf.userSize, 4096u);   // Register()'s default window size
  // A same-process peer uses this pointer as is: the window, not its allocation base.
  EXPECT_EQ(publishedSelf.userAddr, reinterpret_cast<uint64_t>(kUserPtr));

  // No owner is published for either import, so ncclCommSuspend leaves the
  // mapping in place instead of releasing something resume cannot re-match.
  ASSERT_EQ(trackedOwners.size(), 2u);
  EXPECT_EQ(trackedOwners[0], nullptr);
  EXPECT_EQ(trackedOwners[1], nullptr);

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  ASSERT_EQ(win->ipcPeerCount, 3);
  EXPECT_EQ(win->ipcPeerPtrs[0], kUserPtr);
  // Each peer is its mapped base advanced by the offset it published, and is
  // recorded as cuMem so teardown takes the matching release.
  EXPECT_EQ(win->ipcPeerPtrs[1], static_cast<char*>(kPeerBase) + 64);
  EXPECT_EQ(win->ipcPeerPtrs[2], static_cast<char*>(kPeerBase) + 128);
  EXPECT_EQ(win->ipcPeerIsCuMem[1], 1);
  EXPECT_EQ(win->ipcPeerIsCuMem[2], 1);
  // The retained handle is held only until every peer has imported.
  EXPECT_EQ(base.release.calls, 1);

  // Production closed each converted fd, so a second close must fail.
  ASSERT_EQ(handedOutFds.size(), 2u);
  for (int fd : handedOutFds) {
    ASSERT_GE(fd, 0);
    EXPECT_EQ(::close(fd), -1);
    EXPECT_EQ(errno, EBADF);
  }
}

// Branch: retain failing is how a plain hipMalloc buffer leaves the cuMem arm
// under NCCL_CUMEM_ENABLE=1. CuMemImportBaseline's retain always succeeds, so
// deleting the `== CUDA_SUCCESS` check on cuMemRetainAllocationHandle would
// still leave that suite green and publish isCuMem with a zero handle. hipErrorInvalidValue
// is nonzero, so that deletion takes the success arm; this case must stay on
// legacy IPC and publish isCuMem == 0.
TEST_F(WindowRegisterNonSymCuMemTest, RetainFails_FallsBackToLegacyIpc) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(8192));
  StickyHipLastError lastError;
  ScopedHook retain(g_hipMemRetainAllocationHandle, [&](hipMemGenericAllocationHandle_t*, void*) {
    return lastError.Fail(hipErrorInvalidValue);
  });
  ScopedHook ipcGet(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) { return hipSuccess; });
  ScopedHook import(g_hipMemImportFromShareableHandle,
                    [](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) {
                      ADD_FAILURE() << "a failed retain must not import peers as cuMem";
                      return hipErrorInvalidValue;
                    });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    [this](void*, int*, int self, int size, void* buf, int) {
                      auto* e = static_cast<ExchangeEntry*>(buf);
                      publishedSelf = e[self];
                      capturedSelf = true;
                      for (int r = 0; r < size; r++) {
                        e[r].hostHash = (r == self) ? peers[0].hostHash : 500 + r;
                        e[r].pidHash = (r == self) ? peers[0].pidHash : 600 + r;
                        e[r].userOffset = 0;
                        e[r].userSize = 4096;
                        e[r].allocSize = 8192;
                        e[r].isCuMem = 0;
                      }
                      return ncclSuccess;
                    });
  ScopedHook open(g_hipIpcOpenMemHandle, [](void** ptr, hipIpcMemHandle_t, unsigned int) {
    if (ptr) *ptr = reinterpret_cast<void*>(0x900000);
    return hipSuccess;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(Register(&out), ncclSuccess);
  ASSERT_TRUE(capturedSelf);
  EXPECT_EQ(retain.calls, 1);
  EXPECT_EQ(ipcGet.calls, 1);
  EXPECT_EQ(import.calls, 0);
  EXPECT_EQ(publishedSelf.isCuMem, 0);

  ncclDevrWindow* win = comm->devrState.winSorted[0].win;
  ASSERT_EQ(win->ipcPeerCount, 3);
  EXPECT_EQ(win->ipcPeerIsCuMem[1], 0);
  EXPECT_EQ(win->ipcPeerIsCuMem[2], 0);
  EXPECT_EQ(open.calls, 2);
  // ROCM-33799: the expected retain failure must not reach the application.
  EXPECT_EQ(lastError.pending, hipSuccess);
}

// Branch: a cuMem peer is already mapped when a later one fails, so cleanup has
// to pick the release that matches how each peer was opened. windowCloseIpcPeers
// reads ipcPeerIsCuMem[r] to choose, and the refusal cases above all stop at the
// first non-self peer or earlier, so no test has reached it with that flag set.
// Rank 1 imports, rank 2 fails on the proxy fd, and rank 1's mapping must be
// released with ncclCudaFree -- cudaIpcCloseMemHandle would leave the imported
// handle pinned.
TEST_F(WindowRegisterNonSymCuMemTest, PeerImportFailsAfterCuMemPeerMapped_ReleasesAsCuMem) {
  CuMemImportBaseline base(kRetained, kPeerBase, GatherCuMemPeers(8192));
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  // Rank 1 gets a real fd and imports; rank 2 is refused, which is what drops
  // the registration while rank 1 is already mapped.
  int fdCalls = 0;
  ScopedHook proxyFd(g_ncclProxyClientGetFdBlocking, [&](ncclComm*, int, void*, int* fd) {
    if (++fdCalls == 2) return ncclSystemError;
    const int dup3d = dup(STDERR_FILENO);
    if (fd) *fd = dup3d;
    return dup3d < 0 ? ncclSystemError : ncclSuccess;
  });
  // The two halves of the cuMem release. Taking the legacy close instead would
  // leave both of these at zero.
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  ScopedHook addrFree(g_hipMemAddressFree, [](void*, size_t) { return hipSuccess; });
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) {
    ADD_FAILURE() << "a cuMem import must not be released with the legacy IPC close";
    return hipSuccess;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);

  EXPECT_EQ(proxyFd.calls, 2);
  EXPECT_EQ(base.import.calls, 1);  // only rank 1 got far enough to import
  // Rank 1's mapping went back through the cuMem path exactly once. Rank 2 never
  // recorded an alloc base, so it contributes nothing to either count.
  EXPECT_EQ(unmap.calls, 1);
  EXPECT_EQ(addrFree.calls, 1);
  EXPECT_EQ(ipcClose.calls, 0);
}

// Branch: the handle-type term on the exporter and the importer. SetUp pins
// POSIX-FD for the rest of this suite, so without a NonPosix case the term is
// deletable: the importer already refuses on !ncclCuMemEnable() alone, and the
// exporter's retain never runs under a NonPosix type. kMemHandleTypeNonPosix is
// the same constant the segment suites use.
TEST_F(WindowRegisterNonSymCuMemTest, NonPosixHandleType_RefusesCuMemPeerImport) {
  ncclCuMemHandleType = kMemHandleTypeNonPosix;
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t*, void*) {
    ADD_FAILURE() << "NonPosix handle type must not enter the retain arm";
    return hipSuccess;
  });
  // Own export falls through to legacy IPC; give it a handle so gather runs.
  ScopedHook ipcGet(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) { return hipSuccess; });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather,
                    GatherPeersWith([](ExchangeEntry& e, int r, int self) {
                      e.isCuMem = (r == self) ? 0 : 1;
                      if (r != self) e.cuMemHandle = 0xAB00 + r;
                    }));
  ScopedHook open(g_hipIpcOpenMemHandle, [](void**, hipIpcMemHandle_t, unsigned int) {
    ADD_FAILURE() << "a cuMem peer under a NonPosix handle type must be refused before legacy open";
    return hipErrorInvalidValue;
  });
  ScopedHook proxyFd(g_ncclProxyClientGetFdBlocking, [](ncclComm*, int, void*, int*) {
    ADD_FAILURE() << "NonPosix must not reach the POSIX-FD proxy import";
    return ncclSystemError;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(retain.calls, 0);
  EXPECT_EQ(open.calls, 0);
  EXPECT_EQ(proxyFd.calls, 0);
  EXPECT_EQ(ipcGet.calls, 1);
}

// Branch: the retained handle covers one VMM segment but the window spans more
// than one, so ExchangeEntry's single handle and size cannot describe it.
// Registration is refused here rather than at every importing peer.
//
// Legacy IPC is not an alternative for this case. cudaIpcGetMemHandle would
// export the first segment while userOffset + userSize still runs past it, so
// the entry fails the importer's bound check on every remote rank -- a success
// locally and a failure everywhere else. The exchange never happens at all now,
// which is what the gather assertion pins.
TEST_F(WindowRegisterNonSymCuMemTest, MultiSegmentWindow_FailsRegistrationWithoutGathering) {
  CuMemImportBaseline base(kRetained, kPeerBase, GatherCuMemPeers(4096));
  // 2 KiB segments under a 4 KiB window: the first query sizes the retained
  // segment, the walk then totals two of them.
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(2048));
  ScopedHook ipcGet(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) {
    ADD_FAILURE() << "a multi-segment window must not fall back to the legacy export";
    return hipSuccess;
  });
  ScopedHook proxyFd(g_ncclProxyClientGetFdBlocking, [](ncclComm*, int, void*, int*) {
    ADD_FAILURE() << "nothing may be imported once the window is refused";
    return ncclSystemError;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);

  EXPECT_EQ(ipcGet.calls, 0);
  EXPECT_EQ(proxyFd.calls, 0);
  EXPECT_FALSE(capturedSelf) << "the refusal must precede the all-gather";
  // The retained handle is still released on the failure path.
  EXPECT_EQ(base.release.calls, 1);
}

// Branch: the address-range walk fails on a later segment. The first query at
// the retain path already succeeded, so a failure inside ncclCuMemGetAddressRange
// means the window ran past its first segment -- the same refusal as a
// rangeSize > retainedSize result, not a fall-through that exports the first
// segment alone.
TEST_F(WindowRegisterNonSymCuMemTest, LaterSegmentAddressRangeFails_FailsRegistrationWithoutGathering) {
  CuMemImportBaseline base(kRetained, kPeerBase, GatherCuMemPeers(4096));
  int rangeCalls = 0;
  ScopedHook range(g_hipMemGetAddressRange, [&](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
    // Call 1: cuMemGetAddressRange before retain. Call 2: first walk iteration
    // (same segment). Call 3: second segment -- refuse here.
    if (++rangeCalls >= 3) return hipErrorInvalidValue;
    if (pbase) *pbase = dptr;
    if (psize) *psize = 2048;
    return hipSuccess;
  });
  ScopedHook ipcGet(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) {
    ADD_FAILURE() << "a multi-segment window must not fall back to the legacy export";
    return hipSuccess;
  });
  ScopedHook proxyFd(g_ncclProxyClientGetFdBlocking, [](ncclComm*, int, void*, int*) {
    ADD_FAILURE() << "nothing may be imported once the window is refused";
    return ncclSystemError;
  });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(Register(&out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_GE(rangeCalls, 3);
  EXPECT_EQ(ipcGet.calls, 0);
  EXPECT_EQ(proxyFd.calls, 0);
  EXPECT_FALSE(capturedSelf);
  EXPECT_EQ(base.release.calls, 1);
}


// ---------------------------------------------------------------------------
// ncclDevrWindowRegisterInGroup is the entry point for window registration. It
// takes a local registration, then either hands off to the non-symmetric helper
// or walks the symmetric path itself.
//
// This suite covers the dispatch and the failures reachable before the
// symmetric walk begins.

class DevrWindowRegisterInGroupTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> lsaRankList;
  std::vector<ncclPeerInfo> peers;
  void* const kUserPtr = reinterpret_cast<void*>(0x100000);

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 0;
    comm->nRanks = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);
    comm->symmetricSupport = 0;  // dispatch to the non-symmetric helper

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 0;
    devr->lsaDomainSize = devr->lsaTeamSize = 1;
    lsaRankList.assign({0});
    devr->lsaDomainRankList = devr->lsaTeamRankList = lsaRankList.data();

    peers.assign(1, ncclPeerInfo{});
    comm->peerInfo = peers.data();
  }

  void TearDown() override {
    ncclDevrState* devr = &comm->devrState;
    ReclaimDevrWindows(comm);
    devr->lsaDomainRankList = devr->lsaTeamRankList = nullptr;  // borrowed, not malloc'd
    ResetDevRuntimeMicroFakes();
  }
};

// Branch: without symmetric support the whole symmetric path is bypassed and
// the non-symmetric helper owns the result -- recognisable because the window
// it builds has no backing ncclDevrMemory.
TEST_F(DevrWindowRegisterInGroupTest, NoSymmetricSupport_RoutesToNonSymHelper) {
  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  ASSERT_NE(out, nullptr);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  EXPECT_EQ(comm->devrState.winSorted[0].win->memory, nullptr);
}

// Default cuMemSupport is 0. The retain probe faults on ROCm 7.0.2.x, so
// that guard has to keep g_hipMemRetainAllocationHandle from running. The
// address-range hook only exists so a missing guard fails this assertion
// instead of spinning on the zero-size default. Local cuMem stays on: a peer
// without cuMem must skip the probe on every rank alike.
TEST_F(DevrWindowRegisterInGroupTest, CuMemDisabled_SkipsRetainProbe) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t* h, void*) {
    if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
    return hipSuccess;
  });
  ScopedHook range(g_hipMemGetAddressRange, [](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
    if (pbase) *pbase = dptr;
    if (psize) *psize = 4096;
    return hipSuccess;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(retain.calls, 0);
  EXPECT_EQ(range.calls, 0);
}

// The local registration handle is threaded through to the helper, which stores
// it on the window for its own teardown to release.
TEST_F(DevrWindowRegisterInGroupTest, PassesLocalRegHandleToHelper) {
  void* const kHandle = reinterpret_cast<void*>(0xABCD);
  ScopedHook reg(g_devrNcclCommRegister, [&](const ncclComm_t, void*, size_t, void** h) {
    *h = kHandle;
    return ncclSuccess;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSorted[0].win->localRegHandle, kHandle);
}

// Branch: the local registration fails, so nothing downstream runs and there is
// no handle to release.
TEST_F(DevrWindowRegisterInGroupTest, CommRegisterFails_ReturnsErrorWithoutDeregistering) {
  ScopedHook reg(g_devrNcclCommRegister,
                 [](const ncclComm_t, void*, size_t, void**) { return ncclSystemError; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = reinterpret_cast<ncclWindow_t>(0xdead);
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(dereg.calls, 0);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: the helper fails after the local registration succeeded, so that
// registration must be released -- the fail_locReg label exists for exactly
// this, and nothing else reports it.
TEST_F(DevrWindowRegisterInGroupTest, NonSymHelperFails_ReleasesLocalRegistration) {
  ScopedHook alloc(g_devrShadowPoolAlloc,
                   [](ncclShadowPool*, size_t, void**, void**, hipStream_t) { return ncclSystemError; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// A host-VMM rank used to return at fail_locReg before the IPC allgather, so a
// device peer hung in windowRegisterNonSym. Allgather a host/device bit first.
TEST_F(DevrWindowRegisterInGroupTest, HostVmmLsaTeam_AllgathersThenRejects) {
  comm->nRanks = 2;
  comm->localRanks = 2;
  comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  lsaRankList.assign({0, 1});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  peers.assign(2, ncclPeerInfo{});
  comm->peerInfo = peers.data();

  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  comm->cuMemSupport = 1;
  ScopedHook memType(g_hipPointerGetAttribute, [](void* data, hipPointer_attribute attr, hipDeviceptr_t) {
    if (data && attr == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
      *static_cast<hipMemoryType*>(data) = hipMemoryTypeHost;
    }
    return hipSuccess;
  });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int, int, void*, int) { return ncclSuccess; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Device rank must wait for the host peer's bit instead of entering the IPC
// exchange alone.
TEST_F(DevrWindowRegisterInGroupTest, DevicePeerHostVmm_AllgathersThenRejects) {
  comm->nRanks = 2;
  comm->localRanks = 2;
  comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  lsaRankList.assign({0, 1});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  peers.assign(2, ncclPeerInfo{});
  comm->peerInfo = peers.data();

  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  comm->cuMemSupport = 1;
  ScopedHook ptrAttr(g_hipPointerGetAttribute, [](void* data, hipPointer_attribute attr, hipDeviceptr_t) {
    if (data && attr == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
      *static_cast<hipMemoryType*>(data) = hipMemoryTypeDevice;
    }
    if (data && attr == HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE) {
      *static_cast<int*>(data) = 1;  // skip the retain walk; this rank is not host VMM
    }
    return hipSuccess;
  });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int self, int, void* buf, int) {
    auto* kinds = static_cast<int*>(buf);
    kinds[self] = 0;
    kinds[1] = 1;
    return ncclSuccess;
  });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// A classify failure used to return before the allgather, so the other rank
// waited in it forever. Kind 2 is how the team agrees the probe failed.
TEST_F(DevrWindowRegisterInGroupTest, ProbeFailure_AllgathersBeforeReturning) {
  comm->nRanks = 2;
  comm->localRanks = 2;
  comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  lsaRankList.assign({0, 1});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  peers.assign(2, ncclPeerInfo{});
  comm->peerInfo = peers.data();

  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  comm->cuMemSupport = 1;
  ScopedHook memType(g_hipPointerGetAttribute,
                     [](void*, hipPointer_attribute, hipDeviceptr_t) { return hipErrorInvalidValue; });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int self, int, void* buf, int) {
    static_cast<int*>(buf)[self] = 2;
    return ncclSuccess;
  });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(out, nullptr);
}

#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
// An address range can report base 0; the IPC-capability query must then use userPtr, not address 0.
TEST_F(DevrWindowRegisterInGroupTest, ProbeZeroBase_QueriesUserPtr) {
  comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  lsaRankList.assign({0, 1});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  comm->cuMemSupport = 1;

  ScopedHook range(g_hipMemGetAddressRange, [](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t) {
    if (pbase) *pbase = 0;
    if (psize) *psize = 4096;
    return hipSuccess;
  });
  ScopedHook ptrAttr(g_hipPointerGetAttribute, [](void* data, hipPointer_attribute attr, hipDeviceptr_t ptr) {
    if (data && attr == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) *static_cast<hipMemoryType*>(data) = hipMemoryTypeDevice;
    if (attr == HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE) {
      if (ptr == 0) return hipErrorInvalidValue;
      if (data) *static_cast<int*>(data) = 1;
    }
    return hipSuccess;
  });
  int localKind = -1;
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [&](void*, int*, int self, int, void* buf, int) {
    localKind = static_cast<int*>(buf)[self];
    return ncclSuccess;
  });

  EXPECT_EQ(rcclDevrProbeNonSymWindow(comm, kUserPtr, 4096, 0), ncclSuccess);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(localKind, 0);
}
#endif

#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION) && NCCL_CUMEM_HOST_GATE
// The retain walk, not the first page, decides a mixed window. A device page
// followed by a host page must still reject before cudaIpcGetMemHandle.
TEST_F(DevrWindowRegisterInGroupTest, DeviceFirstPageHostTail_AllgathersThenRejects) {
  comm->nRanks = 2;
  comm->localRanks = 2;
  comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  lsaRankList.assign({0, 1});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  peers.assign(2, ncclPeerInfo{});
  comm->peerInfo = peers.data();

  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  comm->cuMemSupport = 1;
  ScopedHook ptrAttr(g_hipPointerGetAttribute, [](void* data, hipPointer_attribute attr, hipDeviceptr_t) {
    if (data && attr == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
      *static_cast<hipMemoryType*>(data) = hipMemoryTypeDevice;
    }
    if (data && attr == HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE) {
      *static_cast<int*>(data) = 0;
    }
    return hipSuccess;
  });
  ScopedHook range(g_hipMemGetAddressRange, [](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
    if (pbase) *pbase = dptr;
    if (psize) *psize = 4096;
    return hipSuccess;
  });
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t* h, void*) {
    if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
    return hipSuccess;
  });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  int propCalls = 0;
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle,
                   [&](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
                     if (prop) {
                       *prop = hipMemAllocationProp{};
                       prop->location.type = propCalls == 0 ? hipMemLocationTypeDevice : kLocHost;
                     }
                     propCalls++;
                     return hipSuccess;
                   });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int, int, void*, int) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 8192, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(out, nullptr);
}
#elif !NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
// HIP without cuMem support cannot retain. The same mixed window is classified by MEMORY_TYPE
// on each mapping, not by the first page alone.
TEST_F(DevrWindowRegisterInGroupTest, DeviceFirstPageHostTail_AllgathersThenRejects) {
  comm->nRanks = 2;
  comm->localRanks = 2;
  comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  lsaRankList.assign({0, 1});
  comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = lsaRankList.data();
  peers.assign(2, ncclPeerInfo{});
  comm->peerInfo = peers.data();

  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  comm->cuMemSupport = 1;
  ScopedHook ptrAttr(g_hipPointerGetAttribute, [](void* data, hipPointer_attribute attr, hipDeviceptr_t ptr) {
    if (data && attr == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
      *static_cast<hipMemoryType*>(data) =
          ptr == reinterpret_cast<hipDeviceptr_t>(0x100000) ? hipMemoryTypeDevice : hipMemoryTypeHost;
    }
    return hipSuccess;
  });
  ScopedHook range(g_hipMemGetAddressRange, [](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
    if (pbase) *pbase = dptr;
    if (psize) *psize = 4096;
    return hipSuccess;
  });
  ScopedHook gather(g_devrBootstrapIntraNodeAllGather, [](void*, int*, int, int, void*, int) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 8192, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(out, nullptr);
}
#endif


// ---------------------------------------------------------------------------
// ncclDevrWindowRegisterInGroup, symmetric path. Resolve the allocation the
// user pointer sits in, validate the layout, retain a handle per physical
// segment, then hand the handles to symMemoryObtain and build the window.
//
// The walk over segments is ncclCuMemGetAddressRange (a static inline in
// alloc.h, so only drivable through the cuMemGetAddressRange seam). It advances
// by the size each query reports, so a zero size -- the seam's default -- spins
// forever. AddressRangeOf() supplies a real one.

class DevrWindowRegisterInGroupSymTest : public DevrWindowRegisterInGroupTest {
protected:
  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    // Base SetUp first, before any skip: gtest still runs TearDown for a test
    // skipped from SetUp, and the inherited TearDown dereferences comm. Skipping
    // ahead of this line leaves comm null and segfaults the binary instead of
    // skipping the suite.
    DevrWindowRegisterInGroupTest::SetUp();
#if ROCM_VERSION < 70000
    // Below 7.0 alloc.h compiles ncclCuMemGetAddressRange as a WARN plus
    // `return ncclInternalError` (alloc.h:805-810) that never consults the
    // g_hipMemGetAddressRange seam, so every test here would fail on the first
    // call rather than exercising anything. The binary's own floor is 6.4, so
    // skip rather than fail on a 6.4-6.9 build.
    GTEST_SKIP() << "ncclCuMemGetAddressRange is a stub below ROCm 7.0";
#endif
    comm->symmetricSupport = 1;
    comm->devrState.bigSize = size_t(1) << 32;
    comm->devrState.granularity = 4096;
    comm->devrState.lsaFlatBase = reinterpret_cast<void*>(0x40000000);
  }

  // Report the queried pointer as its own allocation base, with segments of
  // `segSize`. The walk terminates after userSize / segSize iterations.
  std::function<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> AddressRangeOf(size_t segSize) {
    return [segSize](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
      if (pbase) *pbase = dptr;
      if (psize) *psize = segSize;
      return hipSuccess;
    };
  }

  // Report every segment as a given location type.
  std::function<hipError_t(hipMemAllocationProp*, hipMemGenericAllocationHandle_t)> SegmentsOfType(
      hipMemLocationType type) {
    return [type](hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t) {
      if (prop) {
        *prop = hipMemAllocationProp{};
        prop->location.type = type;
      }
      return hipSuccess;
    };
  }
};

// The happy path: one device-backed segment, registered end to end.
TEST_F(DevrWindowRegisterInGroupSymTest, SingleDeviceSegment_RegistersWindow) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_NE(out, nullptr);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  EXPECT_NE(comm->devrState.winSorted[0].win->memory, nullptr);  // symmetric: has backing memory
}

// Branch: the symmetric-collective flag defers kernel init until a window that
// needs it exists, so it is only paid for on request.
TEST_F(DevrWindowRegisterInGroupSymTest, CollSymmetricFlag_InitialisesSymKernels) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  // winFlags alone does not pin this: symWindowCreate stores it unconditionally,
  // so the whole symk block could be deleted and the flag assertion would still
  // hold. The init call is the behaviour the name claims.
  ScopedHook symk(g_symkInitOnce, [](ncclComm*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, NCCL_WIN_COLL_SYMMETRIC, &out), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSorted[0].win->winFlags, NCCL_WIN_COLL_SYMMETRIC);
  EXPECT_EQ(symk.calls, 1);
}

// Branch: the symmetric-kernel init is deferred, so a window without the flag
// must not pay for it. The counterpart to the case above.
TEST_F(DevrWindowRegisterInGroupSymTest, WithoutCollSymmetricFlag_SkipsSymKernelInit) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook symk(g_symkInitOnce, [](ncclComm*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(symk.calls, 0);
}

// Branch: stream creation fails after symMemoryObtain. The fail label must
// destroy that memory and release the local registration, and must not
// destroy a stream that was never created.
TEST_F(DevrWindowRegisterInGroupSymTest, StreamCreateFails_UnwindsObtainedMemory) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook create(g_hipStreamCreateWithFlags,
                    [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
  ScopedHook destroy(g_hipStreamDestroy, [](hipStream_t) { return hipSuccess; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(create.calls, 1);
  EXPECT_EQ(destroy.calls, 0);
  EXPECT_EQ(dereg.calls, 1);
  // One cuMemRelease from ncclCuMemGetAddressRange's sysmem probe, plus one
  // from symMemoryDestroy for this memory's single segment.
  EXPECT_EQ(release.calls, 2);
}

// Branch: the deepest rollback. cudaStreamSynchronize is the only checked call
// that jumps to fail_locReg_memHandle_mem_stream_win, so failing it is what
// drives symWindowDestroy and the labels below it. Window destroy already
// frees the backing memory; fallthrough must not unmap/release it again.
TEST_F(DevrWindowRegisterInGroupSymTest, StreamSyncFails_UnwindsTheCreatedWindow) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook sync(g_hipStreamSynchronize, [](hipStream_t) { return hipErrorInvalidValue; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);                          // the caller's handle is cleared
  EXPECT_EQ(comm->devrState.winSortedCount, 0);     // and the window left no trace
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(dereg.calls, 1);  // localReg transferred to the window; not deregistered twice
  // One cuMemRelease from ncclCuMemGetAddressRange's sysmem probe, plus one from
  // the window's backing-memory destroy. A second destroy of that memory would
  // make this 3.
  EXPECT_EQ(release.calls, 2);
}

// Branch: the closing barrier is NCCLCHECKGOTO'd at the same depth, so its
// failure must unwind the same way.
TEST_F(DevrWindowRegisterInGroupSymTest, ClosingBarrierFails_UnwindsTheCreatedWindow) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook barrier(g_devrBootstrapBarrier, [](void*, int, int, int) { return ncclSystemError; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(release.calls, 2);
}

// Branch: the window-map insert is the last checked call before success.
TEST_F(DevrWindowRegisterInGroupSymTest, MapInsertFails_UnwindsTheCreatedWindow) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook insert(g_devrIntruAddressMapInsert,
                    [](ncclIntruAddressMap_untyped*, int, int, int, uintptr_t, void*) { return ncclSystemError; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(insert.calls, 1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(release.calls, 2);
}

// Branch: resolving the allocation fails, so nothing is registered.
TEST_F(DevrWindowRegisterInGroupSymTest, AddressRangeFails_ReleasesLocalRegistration) {
  ScopedHook range(g_hipMemGetAddressRange,
                   [](hipDeviceptr_t*, size_t*, hipDeviceptr_t) { return hipErrorInvalidValue; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: a window not aligned to NCCL_WIN_REQUIRED_ALIGNMENT within its
// allocation is rejected. The base is reported one byte below the user pointer,
// which is the smallest offset that cannot satisfy the requirement.
//
// The check runs before any segment handle is retained, so the unwind
// deregisters the local registration and frees the still-empty memHandles array
// (LSan reports it otherwise) without releasing anything beyond the
// address-range walk's own probe.
TEST_F(DevrWindowRegisterInGroupSymTest, MisalignedWindow_ReturnsInvalidArgumentAndUnwindsLocalRegistration) {
  ScopedHook range(g_hipMemGetAddressRange, [](hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
    if (pbase) *pbase = reinterpret_cast<hipDeviceptr_t>(static_cast<char*>(dptr) - 1);
    if (psize) *psize = 8192;
    return hipSuccess;
  });
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t* h, void*) {
    if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
    return hipSuccess;
  });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(release.calls, retain.calls) << "every retained handle is released exactly once";
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: COUNTED without comm counted-CFT support is rejected before ncclCommRegister.
TEST_F(DevrWindowRegisterInGroupSymTest, CountedWindowWithoutCommSupport_ReturnsInvalidArgumentBeforeRegistering) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook reg(g_devrNcclCommRegister, [](const ncclComm_t, void*, size_t, void**) { return ncclSuccess; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });
  comm->gpuCftCountedSupport = 0;

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, NCCL_WIN_CFT_COUNTED, &out), ncclInvalidArgument);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(range.calls, 0) << "rejected before the allocation is even resolved";
  EXPECT_EQ(reg.calls, 0) << "rejected before ncclCommRegister";
  EXPECT_EQ(dereg.calls, 0) << "nothing was registered, so nothing is deregistered";
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Counterpart: with counted support the same flag gets past the guard and the
// window is created carrying the flag. gpuCftSupport stays 0, so no LE is built.
TEST_F(DevrWindowRegisterInGroupSymTest, CountedWindowWithCommSupport_RegistersAndRecordsFlag) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  comm->gpuCftCountedSupport = 1;

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, NCCL_WIN_CFT_COUNTED, &out), ncclSuccess);
  EXPECT_NE(out, nullptr);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  EXPECT_EQ(comm->devrState.winSorted[0].win->winFlags, NCCL_WIN_CFT_COUNTED);
}

// CPU-backed segments need the elastic-buffer param. Compiled only inside
// NCCL_CUMEM_HOST_VERSION_SUPPORTED so the reject is that gate, not an
// unsupported location type.
#if NCCL_CUMEM_HOST_GATE
TEST_F(DevrWindowRegisterInGroupSymTest, SysmemSegmentWithoutElasticParam_ReturnsInvalidArgument) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, SegmentsOfType(kLocHost));
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "ELASTIC_BUFFER_REGISTER" ? 0 : deftVal;
  });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: with the param on, the same CPU-backed layout is accepted.
// Same host-VMM window as the case above -- here it is load-bearing rather
// than masked: outside the window the registration is rejected outright.
TEST_F(DevrWindowRegisterInGroupSymTest, SysmemSegmentWithElasticParam_Registers) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, SegmentsOfType(kLocHost));

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 1);
}
#endif  // NCCL_CUMEM_HOST_GATE

// Device windows must still register when elastic is off. g_loadParam avoids
// NCCL_PARAM's first-read cache. An always-invalid helper would fail this.
TEST_F(DevrWindowRegisterInGroupSymTest, DeviceSegmentWithoutElasticParam_Registers) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "ELASTIC_BUFFER_REGISTER" ? 0 : deftVal;
  });

  ncclWindow_t out = nullptr;
  ASSERT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 1);
}

// Branch: a segment that is neither host nor device is rejected -- symmetric
// memory has no mapping strategy for anything else.
TEST_F(DevrWindowRegisterInGroupSymTest, UnsupportedSegmentType_ReturnsInvalidArgument) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  ScopedHook props(g_hipMemGetAllocationPropertiesFromHandle, SegmentsOfType(hipMemLocationTypeInvalid));
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_EQ(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 4096, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: retaining a segment handle fails part-way through the validation
// loop, after an earlier segment's handle was already retained into
// memHandles[].
//
// Retain budget: ncclCuMemGetAddressRange's walk (alloc.h) retains and releases
// once per iteration, and userSize=8192 over 4096-byte segments gives it two
// iterations, so retains 1 and 2 are the walk's and are already released by the
// time it returns. numSegments is then 2, so the validation loop
// (windowRegisterInGroup's segment-validation loop) retains again per segment:
// retain 3 lands in
// memHandles[0], and retain 4 is the one made to fail.
//
// Each retain hands out a distinct handle, so the release log shows that the
// unwind releases memHandles[0] (retain 3) once, on top of the walk's own two,
// and does not touch the unfilled memHandles[1].
TEST_F(DevrWindowRegisterInGroupSymTest, RetainFails_ReleasesRetainedHandlesAndUnwindsLocalRegistration) {
  ScopedHook range(g_hipMemGetAddressRange, AddressRangeOf(4096));
  static int retained;
  static std::vector<uintptr_t> released;
  retained = 0;
  released.clear();
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t* h, void*) {
    if (++retained > 3) return hipErrorInvalidValue;
    if (h) *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(static_cast<uintptr_t>(0x70 + retained));
    return hipSuccess;
  });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t h) {
    released.push_back(reinterpret_cast<uintptr_t>(h));
    return hipSuccess;
  });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  ncclWindow_t out = nullptr;
  EXPECT_NE(ncclDevrWindowRegisterInGroup(comm, kUserPtr, 8192, 0, &out), ncclSuccess);
  EXPECT_EQ(retained, 4);  // proves the failure landed in the validation loop, not the walk
  EXPECT_EQ(released, (std::vector<uintptr_t>{0x71, 0x72, 0x73}));
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}


// ---------------------------------------------------------------------------
// windowDeregisterNonSym undoes windowRegisterNonSym stage by stage: the RMA
// MR, the IPC peer mappings, the shadow-pool entry, then the local
// registration. The window must still be in winSorted, which is how a repeated
// deregister of an already-freed handle is caught.

class WindowDeregisterNonSymTest : public WindowRegisterNonSymTest {
protected:
  // Register a window through the real path, so the state being torn down is
  // exactly what the register path produces.
  ncclWindow_t RegisterOne(void* userPtr) {
    ncclWindow_t out = nullptr;
    EXPECT_EQ(windowRegisterNonSym(comm, userPtr, 4096, 0, nullptr, &out), ncclSuccess);
    return out;
  }
};

// The happy path: the window leaves the sorted list and its local registration
// is released.
TEST_F(WindowDeregisterNonSymTest, Succeeds_RemovesWindowAndReleasesRegistration) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(dereg.calls, 1);
}

// Branch: a window that is not in winSorted -- a second deregister of the same
// handle -- is reported rather than tearing down freed state again.
TEST_F(WindowDeregisterNonSymTest, AlreadyDeregistered_ReturnsInvalidArgument) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ASSERT_EQ(windowDeregisterNonSym(comm, winDev), ncclSuccess);

  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclInvalidArgument);
}

// Branch: only the window asked for is removed; its neighbours stay registered.
TEST_F(WindowDeregisterNonSymTest, RemovesOnlyTheNamedWindow) {
  ncclWindow_t first = RegisterOne(reinterpret_cast<void*>(0x100000));
  RegisterOne(reinterpret_cast<void*>(0x200000));
  ASSERT_EQ(comm->devrState.winSortedCount, 2);

  ASSERT_EQ(windowDeregisterNonSym(comm, first), ncclSuccess);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  EXPECT_EQ(comm->devrState.winSorted[0].userAddr, 0x200000u);
}

// Branch: an RMA MR was taken, so it is released before the rest. rmaHostWins[0]
// is the witness the function uses, so setting it is what selects this arm.
TEST_F(WindowDeregisterNonSymTest, RmaRegistered_DeregistersMr) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  comm->devrState.winSorted[0].win->rmaHostWins[0] = reinterpret_cast<void*>(0x1);
  ScopedHook rmaDereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });

  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  EXPECT_EQ(rmaDereg.calls, 1);
}

// Branch: no MR was taken, so nothing is released.
TEST_F(WindowDeregisterNonSymTest, NoRmaRegistration_SkipsMrDeregister) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ScopedHook rmaDereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });

  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  EXPECT_EQ(rmaDereg.calls, 0);
}

// Branch: the shadow-pool release fails, so the window stays registered rather
// than being dropped from the list with its device entry still live.
TEST_F(WindowDeregisterNonSymTest, ShadowFreeFails_LeavesWindowRegistered) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ScopedHook poolFree(g_devrShadowPoolFree,
                      [](ncclShadowPool*, void*, hipStream_t) { return ncclSystemError; });

  EXPECT_NE(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 1);
}

// Branch: the stream create fails without forceCleanup, so nothing is torn
// down and the caller can retry.
TEST_F(WindowDeregisterNonSymTest, StreamCreateFails_LeavesWindowRegistered) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ScopedHook create(g_hipStreamCreateWithFlags, [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
  ScopedHook poolFree(g_devrShadowPoolFree, [](ncclShadowPool*, void*, hipStream_t) { return ncclSuccess; });

  EXPECT_NE(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  EXPECT_EQ(poolFree.calls, 0);
  EXPECT_EQ(comm->devrState.winSortedCount, 1);
}

// The retry after that failure picks up where it stopped: the MR it already
// released is not released again.
TEST_F(WindowDeregisterNonSymTest, RetryAfterStreamCreateFails_ReleasesMrOnce) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  comm->devrState.winSorted[0].win->rmaHostWins[0] = reinterpret_cast<void*>(0x1);
  ScopedHook rmaDereg(g_devrRmaProxyDeregister, [](ncclComm*, void*[]) { return ncclSuccess; });
  {
    ScopedHook create(g_hipStreamCreateWithFlags, [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
    ASSERT_NE(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  }

  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclSuccess);
  EXPECT_EQ(rmaDereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: the local deregister fails after the shadow entry is freed. The error
// is reported, but the window is dropped: its handle is dead, and a window left
// on the list would be torn down again by a retry or by finalize.
TEST_F(WindowDeregisterNonSymTest, LocalDeregisterFails_DropsWindowAndReportsError) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSystemError; });

  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclSystemError);
  ASSERT_EQ(comm->devrState.winSortedCount, 0);
  EXPECT_EQ(windowDeregisterNonSym(comm, winDev), ncclInvalidArgument);
  EXPECT_EQ(dereg.calls, 1);
}

// Branch: under forceCleanup a failed stream create still releases the shadow
// entry, on the default stream, and waits for that stream before going on; the
// failure is still reported.
TEST_F(WindowDeregisterNonSymTest, ForceCleanupStreamCreateFails_FreesOnTheDefaultStreamAndSyncsIt) {
  ncclWindow_t winDev = RegisterOne(kUserPtr);
  ScopedHook create(g_hipStreamCreateWithFlags, [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
  std::vector<std::string> order;
  ScopedHook poolFree(g_devrShadowPoolFree, [&](ncclShadowPool*, void*, hipStream_t s) {
    order.push_back(s == nullptr ? "free(default)" : "free(other)");
    return ncclSuccess;
  });
  ScopedHook sync(g_hipStreamSynchronize, [&](hipStream_t s) {
    order.push_back(s == nullptr ? "sync(default)" : "sync(other)");
    return hipSuccess;
  });
  ScopedHook destroy(g_hipStreamDestroy, [](hipStream_t) { return hipSuccess; });
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  EXPECT_NE(windowDeregisterNonSym(comm, winDev, /*forceCleanup=*/true), ncclSuccess);
  EXPECT_EQ(order, (std::vector<std::string>{"free(default)", "sync(default)"}));
  EXPECT_EQ(destroy.calls, 0);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}


// ---------------------------------------------------------------------------
// ncclDevrFindWindow resolves a user address to the window covering it, using
// the address-sorted list. The least upper bound is one past ours, so the
// candidate is the entry before it -- and only if the address falls inside it.

class DevrFindWindowTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<ncclDevrWindowSorted> sorted;
  ncclDevrWindow winA{}, winB{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    // Two windows with a gap between them, so an address can fall outside both.
    sorted = {{0x100000, 4096, &winA}, {0x200000, 4096, &winB}};
    comm->devrState.winSorted = sorted.data();
    comm->devrState.winSortedCount = 2;
  }
  void TearDown() override { comm->devrState.winSorted = nullptr; }  // borrowed
};

// An address inside a window resolves to it.
TEST_F(DevrFindWindowTest, AddressInsideWindow_ReturnsIt) {
  ncclDevrWindow* out = nullptr;
  ASSERT_EQ(ncclDevrFindWindow(comm, reinterpret_cast<void*>(0x100010), &out), ncclSuccess);
  EXPECT_EQ(out, &winA);
}

// The first byte is inside.
TEST_F(DevrFindWindowTest, AddressAtWindowBase_ReturnsIt) {
  ncclDevrWindow* out = nullptr;
  ASSERT_EQ(ncclDevrFindWindow(comm, reinterpret_cast<void*>(0x100000), &out), ncclSuccess);
  EXPECT_EQ(out, &winA);
}

// Boundary: one past the end belongs to no window, even though it is the
// nearest one below.
TEST_F(DevrFindWindowTest, AddressJustPastWindowEnd_ReturnsNull) {
  ncclDevrWindow* out = &winB;
  ASSERT_EQ(ncclDevrFindWindow(comm, reinterpret_cast<void*>(0x100000 + 4096), &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}

// Branch: an address below every window has no candidate at all.
TEST_F(DevrFindWindowTest, AddressBelowAllWindows_ReturnsNull) {
  ncclDevrWindow* out = &winA;
  ASSERT_EQ(ncclDevrFindWindow(comm, reinterpret_cast<void*>(0x1000), &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}

// The second window is found through the same path, so the lookup is not
// hard-wired to the first entry.
TEST_F(DevrFindWindowTest, AddressInSecondWindow_ReturnsIt) {
  ncclDevrWindow* out = nullptr;
  ASSERT_EQ(ncclDevrFindWindow(comm, reinterpret_cast<void*>(0x200100), &out), ncclSuccess);
  EXPECT_EQ(out, &winB);
}


// ---------------------------------------------------------------------------
// ncclDevrGetRmaWin returns a window's RMA handle for one context. Symmetric
// windows keep them on the backing memory, non-symmetric ones on the window
// itself -- memory == nullptr is what tells them apart.

TEST(DevrGetRmaWin, NullWindow_ReturnsNull) {
  EXPECT_EQ(ncclDevrGetRmaWin(nullptr, 0), nullptr);
}

// Boundary: a negative context index.
TEST(DevrGetRmaWin, NegativeContext_ReturnsNull) {
  ncclDevrWindow win{};
  EXPECT_EQ(ncclDevrGetRmaWin(&win, -1), nullptr);
}

// Boundary: one past the last context.
TEST(DevrGetRmaWin, ContextPastEnd_ReturnsNull) {
  ncclDevrWindow win{};
  EXPECT_EQ(ncclDevrGetRmaWin(&win, NCCL_GIN_MAX_CONNECTIONS), nullptr);
}

// Branch: non-symmetric windows hold their own handles. 2.31 hands back the
// host-side handle (rmaHostWins) where earlier releases returned the device
// one, so the device slots stay empty here on purpose.
TEST(DevrGetRmaWin, NonSymmetricWindow_ReadsFromWindow) {
  ncclDevrWindow win{};
  win.memory = nullptr;
  win.rmaHostWins[1] = reinterpret_cast<void*>(0x1234);
  EXPECT_EQ(ncclDevrGetRmaWin(&win, 1), reinterpret_cast<void*>(0x1234));
}

// Branch: symmetric windows go through the backing memory. Both slots are set
// to different values so reading the wrong one is visible.
TEST(DevrGetRmaWin, SymmetricWindow_ReadsFromMemory) {
  ncclDevrMemory mem{};
  ncclDevrWindow win{};
  win.memory = &mem;
  win.rmaHostWins[1] = reinterpret_cast<void*>(0x1111);
  mem.rmaHostWins[1] = reinterpret_cast<void*>(0x2222);
  EXPECT_EQ(ncclDevrGetRmaWin(&win, 1), reinterpret_cast<void*>(0x2222));
}


// ---------------------------------------------------------------------------
// ncclDevrGetLsaSelfAddr maps an address into this rank's slot of the LSA flat
// space: addresses already in that range pass through, others are looked up
// against the registered memories.

class DevrGetLsaSelfAddrTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclDevrState* devr = nullptr;
  ncclDevrMemory mem{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    devr = &commStorage->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 1;
    devr->lsaDomainSize = devr->lsaTeamSize = 2;
    devr->bigSize = 0x10000;
    devr->lsaFlatBase = reinterpret_cast<void*>(0x400000);

    mem.primaryAddr = reinterpret_cast<void*>(0x900000);
    mem.size = 4096;
    mem.bigOffset = 0x100;
    devr->memHead = &mem;
  }
  void TearDown() override { devr->memHead = nullptr; }  // stack object
};

// Branch: an address already inside the flat range is returned unchanged.
TEST_F(DevrGetLsaSelfAddrTest, AddressInFlatRange_PassesThrough) {
  void* addr = reinterpret_cast<void*>(0x405000);
  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaSelfAddr(devr, addr, &out), ncclSuccess);
  EXPECT_EQ(out, addr);
}

// Branch: an address inside a registered memory is translated into our own slot
// of the flat space, preserving the offset within that memory.
TEST_F(DevrGetLsaSelfAddrTest, AddressInRegisteredMemory_TranslatesToOwnSlot) {
  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaSelfAddr(devr, reinterpret_cast<void*>(0x900040), &out), ncclSuccess);
  EXPECT_EQ(out, static_cast<char*>(devr->lsaFlatBase) + devr->lsaDomainSelf * devr->bigSize + mem.bigOffset + 0x40);
}

// Branch: an address in neither the flat range nor any memory is "not found",
// reported as success with a null result -- the same convention
// ncclDevrFindWindow uses, so callers must check the pointer, not the code.
TEST_F(DevrGetLsaSelfAddrTest, UnknownAddress_ReturnsNullNotError) {
  void* out = reinterpret_cast<void*>(0xdead);
  EXPECT_EQ(ncclDevrGetLsaSelfAddr(devr, reinterpret_cast<void*>(0x50), &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}

// Boundary: one past a memory's end is outside it.
TEST_F(DevrGetLsaSelfAddrTest, AddressJustPastMemory_ReturnsNull) {
  void* out = reinterpret_cast<void*>(0xdead);
  EXPECT_EQ(ncclDevrGetLsaSelfAddr(devr, reinterpret_cast<void*>(0x900000 + 4096), &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}


// ---------------------------------------------------------------------------
// ncclDevrWorldToLsaRank maps a world rank to its index within the LSA team.
// Without symmetric support the team is the explicit lsaTeamRankList.

class DevrWorldToLsaRankTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> lsaRankList;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->symmetricSupport = 0;
    lsaRankList.assign({4, 5, 6});
    comm->devrState.lsaTeamSize = 3;
    comm->devrState.lsaTeamRankList = lsaRankList.data();
  }
  void TearDown() override { comm->devrState.lsaTeamRankList = nullptr; }  // borrowed
};

// A member's index is its position in the list, not its world rank.
TEST_F(DevrWorldToLsaRankTest, MemberRank_ReturnsItsIndex) {
  int lsaRank = -1;
  ASSERT_EQ(ncclDevrWorldToLsaRank(comm, 6, &lsaRank), ncclSuccess);
  EXPECT_EQ(lsaRank, 2);
}

// The first entry, to show the search is not off by one.
TEST_F(DevrWorldToLsaRankTest, FirstMember_ReturnsZero) {
  int lsaRank = -1;
  ASSERT_EQ(ncclDevrWorldToLsaRank(comm, 4, &lsaRank), ncclSuccess);
  EXPECT_EQ(lsaRank, 0);
}

// Branch: a rank outside the team is an error, not a silent miss.
TEST_F(DevrWorldToLsaRankTest, NonMemberRank_ReturnsError) {
  int lsaRank = -1;
  EXPECT_NE(ncclDevrWorldToLsaRank(comm, 9, &lsaRank), ncclSuccess);
}

// With symmetric support the lsaTeamRankList search is skipped entirely and the
// answer comes from the team descriptors instead. The two arms are separate
// implementations of the same question, so both need driving.
class DevrWorldToLsaRankSymTest : public DevrWorldToLsaRankTest {
protected:
  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    DevrWorldToLsaRankTest::SetUp();
    comm->symmetricSupport = 1;
    comm->nRanks = 8;
    comm->rank = 4;
    // An LSA team of 4 sitting at world ranks 4..7, with us at its head. Both
    // descriptors carry *our own* position in that team -- the member test is
    // relative to it -- so world rank 4 is lsa rank 0, and a returned index is
    // plainly distinguishable from the world rank it came from.
    g_ncclTeamWorld = [](ncclComm_t) { return ncclTeam_t{8, 4, 1}; };
    g_ncclTeamLsa   = [](ncclComm_t) { return ncclTeam_t{4, 0, 1}; };
  }
  void TearDown() override {
    // g_ncclTeamLsa lives in devcomm_fakes, which ResetDevRuntimeMicroFakes
    // does not own; without this it stays a 4-rank team for the rest of the
    // binary and any later test relying on the default spanning the comm fails.
    ResetDevcommFakes();
    ResetDevRuntimeMicroFakes();
    DevrWorldToLsaRankTest::TearDown();
  }
};

// A member of the LSA team maps to its index within that team.
TEST_F(DevrWorldToLsaRankSymTest, MemberRank_ReturnsTeamIndex) {
  int lsaRank = -1;
  ASSERT_EQ(ncclDevrWorldToLsaRank(comm, 6, &lsaRank), ncclSuccess);
  EXPECT_EQ(lsaRank, 2);  // world 4,5,6,7 -> lsa 0,1,2,3
}

// Branch: a world rank outside the LSA team is rejected here rather than
// producing an out-of-range index.
TEST_F(DevrWorldToLsaRankSymTest, NonMemberRank_ReturnsError) {
  int lsaRank = -1;
  EXPECT_NE(ncclDevrWorldToLsaRank(comm, 1, &lsaRank), ncclSuccess);
}

// A strided LSA team (every other world rank), which is where the modulus in
// ncclTeamRankIsMember earns its keep: an odd rank lands mid-stride and is not
// a member even though it falls inside the team's span.
TEST_F(DevrWorldToLsaRankSymTest, StridedTeam_RejectsMidStrideRank) {
  g_ncclTeamLsa = [](ncclComm_t) { return ncclTeam_t{4, 0, 2}; };

  int lsaRank = -1;
  ASSERT_EQ(ncclDevrWorldToLsaRank(comm, 6, &lsaRank), ncclSuccess);
  EXPECT_EQ(lsaRank, 1);  // world 4,6,8,10 -> lsa 0,1,2,3
  EXPECT_NE(ncclDevrWorldToLsaRank(comm, 5, &lsaRank), ncclSuccess);  // mid-stride
}


// ---------------------------------------------------------------------------
// ncclWinGetUserPtr recovers the user pointer a window was registered with,
// decoding the host record from the device handle.

class WinGetUserPtrTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclWindow_vidmem vidmem{};
  ncclDevrWindow win{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->symmetricSupport = 1;
    win.userPtr = reinterpret_cast<void*>(0x123000);
    vidmem.winHost = &win;
    // vidmem is a stack object, not a shadow-pool allocation, so resolve it
    // explicitly rather than relying on the pool fake to recognise it.
    g_devrShadowPoolToHost = [this](ncclShadowPool*, void* dev, void** host) {
      if (dev != &vidmem) return ncclInvalidArgument;
      *host = &vidmem;
      return ncclSuccess;
    };
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }
};

TEST_F(WinGetUserPtrTest, Succeeds_ReturnsRegisteredPointer) {
  void* out = nullptr;
  ASSERT_EQ(ncclWinGetUserPtr(comm, &vidmem, &out), ncclSuccess);
  EXPECT_EQ(out, win.userPtr);
}

// Branch: without symmetric support there is no symmetric registration to
// report, which is a null result rather than an error.
TEST_F(WinGetUserPtrTest, NoSymmetricSupport_ReturnsNullNotError) {
  comm->symmetricSupport = 0;
  void* out = reinterpret_cast<void*>(0xdead);
  EXPECT_EQ(ncclWinGetUserPtr(comm, &vidmem, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}

// Branch: a device handle whose host record is missing is an internal error --
// distinct from the unsupported case above, which is benign.
TEST_F(WinGetUserPtrTest, MissingHostRecord_ReturnsInternalError) {
  vidmem.winHost = nullptr;
  void* out = nullptr;
  EXPECT_EQ(ncclWinGetUserPtr(comm, &vidmem, &out), ncclInternalError);
}

// Branch: the shadow-pool decode fails.
TEST_F(WinGetUserPtrTest, ShadowDecodeFails_ReturnsError) {
  ScopedHook toHost(g_devrShadowPoolToHost,
                    [](ncclShadowPool*, void*, void**) { return ncclSystemError; });
  void* out = nullptr;
  EXPECT_NE(ncclWinGetUserPtr(comm, &vidmem, &out), ncclSuccess);
}


// ---------------------------------------------------------------------------
// ncclDevrGetLsaRankPtr resolves an offset within a window to the address it
// occupies on one LSA rank. Three routes: a self-targeted op on a non-symmetric
// window, an IPC-backed window's per-peer table, and otherwise flat-VA
// arithmetic over the symmetric space.

class DevrGetLsaRankPtrTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrWindow win{};
  std::vector<void*> peerPtrs;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->symmetricSupport = 1;

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 1;
    devr->lsaDomainSize = devr->lsaTeamSize = 3;
    devr->bigSize = 0x10000;
    devr->lsaFlatBase = reinterpret_cast<void*>(0x400000);

    win.userPtr = reinterpret_cast<void*>(0x900000);
    win.size = 4096;
    win.bigOffset = 0x200;
  }
};

// The symmetric route: flat base, the target rank's slot, the window's offset,
// then the caller's. Every term is distinct so a dropped one shows.
TEST_F(DevrGetLsaRankPtrTest, SymmetricWindow_UsesFlatVaArithmetic) {
  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaRankPtr(comm, &win, /*offset=*/0x40, /*lsaRank=*/2, &out), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(out, reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(devr->lsaFlatBase) + 2 * devr->bigSize +
                                         win.bigOffset + 0x40));
}

// 2.32.6: lsaFlatBase has one slot per LSA-domain rank, and the LSA team is a
// consecutive subrange of the domain starting at lsaDomainSelf - lsaTeamSelf.
// A team rank therefore resolves to that base slot plus its team index.
TEST_F(DevrGetLsaRankPtrTest, SymmetricWindow_TeamWithinLargerDomain_OffsetsByTeamBaseSlot) {
  ncclDevrState* devr = &comm->devrState;
  devr->lsaDomainSelf = 3;
  devr->lsaDomainSize = 4;
  devr->lsaTeamSelf = 1;
  devr->lsaTeamSize = 2;  // team = domain slots 2..3
  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaRankPtr(comm, &win, /*offset=*/0x40, /*lsaRank=*/0, &out), ncclSuccess);
  EXPECT_EQ(out, reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(devr->lsaFlatBase) + 2 * devr->bigSize +
                                         win.bigOffset + 0x40));
  // The bound is the team size, not the domain size.
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0, /*lsaRank=*/2, &out), ncclInvalidArgument);
}

// Boundary: an offset at the window's size is past its end.
TEST_F(DevrGetLsaRankPtrTest, OffsetAtWindowSize_ReturnsInvalidArgument) {
  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, &win, win.size, 0, &out), ncclInvalidArgument);
}

// Boundary: a rank outside the team.
TEST_F(DevrGetLsaRankPtrTest, RankPastTeam_ReturnsInvalidArgument) {
  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0, comm->devrState.lsaTeamSize, &out), ncclInvalidArgument);
}

// Boundary: a negative rank; a missing check would resolve below the flat base, outside every rank's slot.
TEST_F(DevrGetLsaRankPtrTest, NegativeRank_ReturnsInvalidArgument) {
  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0, -1, &out), ncclInvalidArgument);
  EXPECT_EQ(out, nullptr);
}

// Branch: a non-symmetric window targeting ourselves resolves against the local
// window base, not the flat space -- which does not apply to it.
TEST_F(DevrGetLsaRankPtrTest, NonSymmetricSelfTarget_UsesLocalBase) {
  comm->symmetricSupport = 0;
  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0x40, comm->devrState.lsaTeamSelf, &out), ncclSuccess);
  EXPECT_EQ(out, static_cast<char*>(win.userPtr) + 0x40);
}

// Branch: an IPC-backed window uses its per-peer table, because IPC mappings
// land wherever the driver puts them rather than at a computable address.
TEST_F(DevrGetLsaRankPtrTest, IpcWindow_UsesPeerTable) {
  comm->symmetricSupport = 0;
  peerPtrs = {reinterpret_cast<void*>(0xA000), nullptr, reinterpret_cast<void*>(0xC000)};
  win.ipcPeerPtrs = peerPtrs.data();
  win.ipcPeerCount = 3;

  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0x40, 2, &out), ncclSuccess);
  EXPECT_EQ(out, static_cast<char*>(peerPtrs[2]) + 0x40);
}

// Branch: a peer that was never mapped -- a same-process peer this GPU has no
// peer access to -- is a usage error rather than a null dereference downstream.
TEST_F(DevrGetLsaRankPtrTest, IpcWindowUnmappedPeer_ReturnsInvalidUsage) {
  comm->symmetricSupport = 0;
  // The unmapped rank must not be us, or the self-target branch answers first.
  comm->devrState.lsaDomainSelf = comm->devrState.lsaTeamSelf = 0;
  // LSA rank 1 is world rank 5 on device 6; this rank is on device 2. All
  // distinct, so the message names the rank and devices the user can act on.
  std::vector<int> lsaRankList = {4, 5, 7};
  comm->devrState.lsaTeamRankList = lsaRankList.data();
  std::vector<ncclPeerInfo> peerInfo(8, ncclPeerInfo{});
  peerInfo[5].cudaDev = 6;
  comm->peerInfo = peerInfo.data();
  comm->cudaDev = 2;
  peerPtrs = {reinterpret_cast<void*>(0xA000), nullptr, reinterpret_cast<void*>(0xC000)};
  win.ipcPeerPtrs = peerPtrs.data();
  win.ipcPeerCount = 3;

  void* out = nullptr;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = ncclDevrGetLsaRankPtr(comm, &win, 0, 1, &out); });
  EXPECT_EQ(res, ncclInvalidUsage);
  EXPECT_EQ(out, nullptr);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "Rank 5 (device 6) is in this process")) << "actual log:\n" << log;
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "not mapped for device 2")) << "actual log:\n" << log;
  comm->devrState.lsaTeamRankList = nullptr;  // borrowed
  comm->peerInfo = nullptr;
}

// Boundary: a rank outside the IPC table.
TEST_F(DevrGetLsaRankPtrTest, IpcWindowRankPastTable_ReturnsInvalidArgument) {
  comm->symmetricSupport = 0;
  peerPtrs = {reinterpret_cast<void*>(0xA000)};
  win.ipcPeerPtrs = peerPtrs.data();
  win.ipcPeerCount = 1;

  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0, 5, &out), ncclInvalidArgument);
}

// Boundary: a negative rank must not index the IPC table; a mapped sentinel at [-1] makes a missing check succeed.
TEST_F(DevrGetLsaRankPtrTest, IpcWindowNegativeRank_ReturnsInvalidArgument) {
  comm->symmetricSupport = 0;
  peerPtrs = {reinterpret_cast<void*>(0x5000), reinterpret_cast<void*>(0xA000), reinterpret_cast<void*>(0xB000),
              reinterpret_cast<void*>(0xC000)};
  win.ipcPeerPtrs = peerPtrs.data() + 1;
  win.ipcPeerCount = 3;

  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaRankPtr(comm, &win, 0, -1, &out), ncclInvalidArgument);
  EXPECT_EQ(out, nullptr);
}


// ---------------------------------------------------------------------------
// The public device-pointer accessors. All four resolve the device window to
// its host record through the global window map first, so a window the map does
// not know is rejected before anything else is read.

class DevicePointerAccessorTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrWindow win{};
  ncclWindow_vidmem vidmem{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->nRanks = 4;
    comm->symmetricSupport = 1;

    ncclDevrState* devr = &comm->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 0;
    devr->lsaDomainSize = devr->lsaTeamSize = 2;
    devr->bigSize = 0x10000;
    devr->lsaFlatBase = reinterpret_cast<void*>(0x400000);

    win.comm = comm;
    win.userPtr = reinterpret_cast<void*>(0x900000);
    win.size = 4096;
    win.bigOffset = 0x200;

    // The map resolves our device handle to this window; anything else misses.
    g_devrIntruAddressMapFind = [this](ncclIntruAddressMap_untyped*, int, int, int, uintptr_t key, void** out) {
      *out = (key == reinterpret_cast<uintptr_t>(&vidmem)) ? &win : nullptr;
      return ncclSuccess;
    };
  }
  void TearDown() override { ResetDevRuntimeMicroFakes(); }

  ncclWindow_t Handle() { return &vidmem; }
};

// A window the map does not know cannot be resolved, whichever accessor asks.
TEST_F(DevicePointerAccessorTest, UnknownWindow_ReturnsInvalidArgument) {
  ncclWindow_vidmem stranger{};
  void* out = nullptr;
  EXPECT_EQ(ncclGetLsaDevicePointer(&stranger, 0, 0, &out), ncclInvalidArgument);
  EXPECT_EQ(ncclGetPeerDevicePointer(&stranger, 0, 0, &out), ncclInvalidArgument);
}

// The LSA accessor delegates to the same arithmetic ncclDevrGetLsaRankPtr uses.
TEST_F(DevicePointerAccessorTest, LsaPointer_ResolvesWithinFlatSpace) {
  void* out = nullptr;
  ASSERT_EQ(ncclGetLsaDevicePointer(Handle(), 0x40, 1, &out), ncclSuccess);
  ncclDevrState* devr = &comm->devrState;
  EXPECT_EQ(out, reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(devr->lsaFlatBase) + 1 * devr->bigSize +
                                         win.bigOffset + 0x40));
}

// Boundary: a rank at lsaTeamSize is outside the team. This check is the accessor's
// own, ahead of the one inside ncclDevrGetLsaRankPtr, so it can name lsaTeamSize in
// the diagnostic.
TEST_F(DevicePointerAccessorTest, LsaPointerRankPastTeam_ReturnsInvalidArgument) {
  void* out = nullptr;
  EXPECT_EQ(ncclGetLsaDevicePointer(Handle(), 0, comm->devrState.lsaTeamSize, &out), ncclInvalidArgument);
}

// Boundary: the peer accessor validates against the communicator, not the team,
// because it takes a world rank.
TEST_F(DevicePointerAccessorTest, PeerPointerRankPastComm_ReturnsInvalidArgument) {
  void* out = nullptr;
  EXPECT_EQ(ncclGetPeerDevicePointer(Handle(), 0, comm->nRanks, &out), ncclInvalidArgument);
}

// Branch: multimem needs a base to offset from.
TEST_F(DevicePointerAccessorTest, MultimemWithoutBase_ReturnsInvalidArgument) {
  ncclMultimemHandle mm{};
  mm.mcBasePtr = nullptr;
  void* out = nullptr;
  EXPECT_EQ(ncclGetMultimemDevicePointer(Handle(), 0, mm, &out), ncclInvalidArgument);
}

// Branch: without NVLS there is no multicast mapping, reported as a null result
// rather than an error.
TEST_F(DevicePointerAccessorTest, MultimemWithoutNvls_ReturnsNull) {
  comm->nvlsSupport = 0;
  ncclMultimemHandle mm{};
  mm.mcBasePtr = reinterpret_cast<void*>(0x700000);
  void* out = reinterpret_cast<void*>(0xdead);
  EXPECT_EQ(ncclGetMultimemDevicePointer(Handle(), 0, mm, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}

// Branch: with NVLS the address is the multicast base plus the window's offset
// plus the caller's -- distinct values so a dropped term shows.
TEST_F(DevicePointerAccessorTest, MultimemWithNvls_OffsetsFromMulticastBase) {
  comm->nvlsSupport = 1;
  ncclMultimemHandle mm{};
  mm.mcBasePtr = reinterpret_cast<void*>(0x700000);
  void* out = nullptr;
  ASSERT_EQ(ncclGetMultimemDevicePointer(Handle(), 0x40, mm, &out), ncclSuccess);
  EXPECT_EQ(out, reinterpret_cast<void*>(0x700000 + win.bigOffset + 0x40));
}

// Branch: a GIN-only window has no LSA mapping, so the LSA accessor refuses it,
// for our own rank too.
TEST_F(DevicePointerAccessorTest, LsaPointerGinOnlyWindow_ReturnsInvalidUsage) {
  win.winFlags = NCCL_WIN_GIN_ONLY;
  for (int lsaRank : {0, 1}) {
    void* out = reinterpret_cast<void*>(0xdead);  // sentinel: the refusal must not write it
    EXPECT_EQ(ncclGetLsaDevicePointer(Handle(), 0x40, lsaRank, &out), ncclInvalidUsage) << "lsaRank=" << lsaRank;
    EXPECT_EQ(out, reinterpret_cast<void*>(0xdead));
  }
}

// Branch: with the flat-VA peer-delta table, the peer accessor checks the window's
// own LSA registration before reading the table. A GIN-only window is refused
// without a lookup; an ordinary one reads the table (here: peer not LSA-reachable).
TEST_F(DevicePointerAccessorTest, PeerPointerGinOnlyWindow_ReturnsInvalidUsage) {
  int deltaTableDev = 0;
  int deltas[4] = {NCCL_LSA_PEER_DELTA4G_INVALID, NCCL_LSA_PEER_DELTA4G_INVALID, NCCL_LSA_PEER_DELTA4G_INVALID,
                   NCCL_LSA_PEER_DELTA4G_INVALID};
  comm->devrState.lsaPeerDelta4GDev = &deltaTableDev;
  ScopedHook toHost(g_devrShadowPoolToHost, [&](ncclShadowPool*, void* dev, void** host) {
    EXPECT_EQ(dev, &deltaTableDev);
    *host = deltas;
    return ncclSuccess;
  });
  for (const bool ginOnly : {true, false}) {
    SCOPED_TRACE(ginOnly ? "GIN-only window" : "ordinary window");
    win.winFlags = ginOnly ? NCCL_WIN_GIN_ONLY : NCCL_WIN_DEFAULT;
    void* out = reinterpret_cast<void*>(0xdead);
    EXPECT_EQ(ncclGetPeerDevicePointer(Handle(), 0x40, /*peer=*/1, &out), ginOnly ? ncclInvalidUsage : ncclSuccess);
    EXPECT_EQ(out, ginOnly ? reinterpret_cast<void*>(0xdead) : nullptr);
  }
  EXPECT_EQ(toHost.calls, 1);
  comm->devrState.lsaPeerDelta4GDev = nullptr;
}

// Branch: a GIN-only window has no LSA mapping, so the multimem accessor refuses it.
// NVLS is on so the refusal must come from the window flags, which are checked first.
TEST_F(DevicePointerAccessorTest, MultimemGinOnlyWindow_ReturnsInvalidUsage) {
  comm->nvlsSupport = 1;
  win.winFlags = NCCL_WIN_GIN_ONLY;
  ncclMultimemHandle mm{};
  mm.mcBasePtr = reinterpret_cast<void*>(0x700000);
  void* out = reinterpret_cast<void*>(0xdead);  // sentinel: the refusal must not write it
  EXPECT_EQ(ncclGetMultimemDevicePointer(Handle(), 0x40, mm, &out), ncclInvalidUsage);
  EXPECT_EQ(out, reinterpret_cast<void*>(0xdead));
}


// ---------------------------------------------------------------------------
// ncclGinResourcesRequested answers whether a requirements set asks for any GIN
// resource, either at the top level or in the per-resource list.

class GinResourcesRequestedTest : public DevRuntimeMicroTest {
protected:
  ncclDevCommRequirements reqs{};
  ncclDevResourceRequirements node{}, node2{};
};

// None requested anywhere.
TEST_F(GinResourcesRequestedTest, NothingRequested_ReturnsFalse) {
  EXPECT_FALSE(ncclGinResourcesRequested(&reqs));
}

// Each top-level counter is ORed in, so each has to be able to answer alone.
TEST_F(GinResourcesRequestedTest, EachTopLevelCounterAloneIsEnough) {
  for (int* field : {&reqs.ginSignalCount, &reqs.ginCounterCount, &reqs.barrierCount, &reqs.railGinBarrierCount,
                     &reqs.worldGinBarrierCount}) {
    reqs = ncclDevCommRequirements{};
    *field = 1;
    EXPECT_TRUE(ncclGinResourcesRequested(&reqs));
  }
}

// Branch: the per-resource list is walked when the top level asks for nothing.
TEST_F(GinResourcesRequestedTest, ResourceListEntry_ReturnsTrue) {
  node.ginSignalCount = 1;
  reqs.resourceRequirementsList = &node;
  EXPECT_TRUE(ncclGinResourcesRequested(&reqs));
}

// The walk continues past entries that ask for nothing, so a request on the
// second node still counts.
TEST_F(GinResourcesRequestedTest, LaterResourceListEntry_ReturnsTrue) {
  node2.ginCounterCount = 1;
  node.next = &node2;
  reqs.resourceRequirementsList = &node;
  EXPECT_TRUE(ncclGinResourcesRequested(&reqs));
}

// A list where nothing is requested is still false.
TEST_F(GinResourcesRequestedTest, EmptyResourceList_ReturnsFalse) {
  node.next = &node2;
  reqs.resourceRequirementsList = &node;
  EXPECT_FALSE(ncclGinResourcesRequested(&reqs));
}


// ---------------------------------------------------------------------------
// ncclDevrGetGinAnvilMemLayout reports the flat-VA base and 4G stride for the
// memory an address belongs to, accepting either the user address or its
// mapping in our own slot.

class DevrGetGinAnvilMemLayoutTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclDevrState* devr = nullptr;
  ncclDevrMemory mem{};
  uintptr_t base = 0;
  uint32_t stride = 0;

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    devr = &commStorage->devrState;
    devr->lsaDomainSelf = devr->lsaTeamSelf = 1;
    devr->lsaDomainSize = devr->lsaTeamSize = 2;
    devr->bigSize = size_t(2) << 32;  // stride4G of 2
    devr->lsaFlatBase = reinterpret_cast<void*>(0x400000);
    mem.primaryAddr = reinterpret_cast<void*>(0x900000);
    mem.size = 4096;
    mem.bigOffset = 0x300;
    devr->memHead = &mem;
  }
  void TearDown() override { devr->memHead = nullptr; }  // stack object
};

// Branch: an address in a memory's user range.
TEST_F(DevrGetGinAnvilMemLayoutTest, UserAddress_ReportsLayout) {
  ASSERT_EQ(ncclDevrGetGinAnvilMemLayout(devr, reinterpret_cast<void*>(0x900010), &base, &stride), ncclSuccess);
  EXPECT_EQ(base, reinterpret_cast<uintptr_t>(devr->lsaFlatBase) + mem.bigOffset);
  EXPECT_EQ(stride, 2u);  // bigSize >> 32
}

// Branch: the same memory addressed through our own slot of the flat space.
TEST_F(DevrGetGinAnvilMemLayoutTest, FlatAddress_ReportsSameLayout) {
  uintptr_t local =
    reinterpret_cast<uintptr_t>(devr->lsaFlatBase) + devr->lsaDomainSelf * devr->bigSize + mem.bigOffset;
  ASSERT_EQ(ncclDevrGetGinAnvilMemLayout(devr, reinterpret_cast<void*>(local + 8), &base, &stride), ncclSuccess);
  EXPECT_EQ(base, reinterpret_cast<uintptr_t>(devr->lsaFlatBase) + mem.bigOffset);
}

// Branch: null arguments are rejected before anything is dereferenced.
TEST_F(DevrGetGinAnvilMemLayoutTest, NullArguments_ReturnInvalidArgument) {
  void* addr = reinterpret_cast<void*>(0x900010);
  EXPECT_EQ(ncclDevrGetGinAnvilMemLayout(nullptr, addr, &base, &stride), ncclInvalidArgument);
  EXPECT_EQ(ncclDevrGetGinAnvilMemLayout(devr, nullptr, &base, &stride), ncclInvalidArgument);
  EXPECT_EQ(ncclDevrGetGinAnvilMemLayout(devr, addr, nullptr, &stride), ncclInvalidArgument);
  EXPECT_EQ(ncclDevrGetGinAnvilMemLayout(devr, addr, &base, nullptr), ncclInvalidArgument);
}

// Branch: a devrState with no flat space cannot answer.
TEST_F(DevrGetGinAnvilMemLayoutTest, NoFlatBase_ReturnsInvalidArgument) {
  devr->lsaFlatBase = nullptr;
  EXPECT_EQ(ncclDevrGetGinAnvilMemLayout(devr, reinterpret_cast<void*>(0x900010), &base, &stride),
            ncclInvalidArgument);
}

// Branch: an address belonging to no memory.
TEST_F(DevrGetGinAnvilMemLayoutTest, UnknownAddress_ReturnsInvalidArgument) {
  EXPECT_NE(ncclDevrGetGinAnvilMemLayout(devr, reinterpret_cast<void*>(0x50), &base, &stride), ncclSuccess);
}


// ---------------------------------------------------------------------------
// ncclCommWindowRegister_impl is the public entry point. It does not register
// anything itself -- it validates, then queues a task for the group machinery
// to run at ncclGroupEnd.

class CommWindowRegisterImplTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> rankToNode;
  std::vector<ncclPeerInfo> peers;
  ncclWindow_vidmem* out = nullptr;
  void* const kUserPtr = reinterpret_cast<void*>(0x100000);

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 0;
    comm->nRanks = 1;
    comm->localRanks = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);
    comm->symmetricSupport = 1;
    rankToNode.assign({0});
    comm->rankToNode = rankToNode.data();
    // ncclDevrInitOnce's proxy-only path rebuilds the team from this.
    localRankToRank.assign({0});
    comm->localRankToRank = localRankToRank.data();
    peers.assign(1, ncclPeerInfo{});
    peers[0].totalGlobalMem = 1u << 20;
    comm->peerInfo = peers.data();
  }

  std::vector<int> localRankToRank;

  void TearDown() override {
    // Drain whatever the call queued; the group machinery would normally own it.
    while (!ncclIntruQueueEmpty(&comm->devrState.regTaskQueue)) {
      free(ncclIntruQueueDequeue(&comm->devrState.regTaskQueue));
    }
    while (!ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
      free(ncclIntruQueueDequeue(&comm->rmaCeInitTaskQueue));
    }
    free(comm->devrState.lsaDomainRankList);
    ResetDevRuntimeMicroFakes();
  }
};

// The work is deferred: a task carrying the caller's arguments is queued, and
// the out-pointer it will later fill is recorded rather than written now.
TEST_F(CommWindowRegisterImplTest, Succeeds_QueuesTaskCarryingArguments) {
  ASSERT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, NCCL_WIN_COLL_SYMMETRIC), ncclSuccess);
  ASSERT_FALSE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));

  ncclDevrRegTask* task = ncclIntruQueueHead(&comm->devrState.regTaskQueue);
  EXPECT_EQ(task->userPtr, kUserPtr);
  EXPECT_EQ(task->userSize, 8192u);
  EXPECT_EQ(task->winFlags, NCCL_WIN_COLL_SYMMETRIC);
  EXPECT_EQ(task->outWinDev, &out);
  EXPECT_EQ(out, nullptr);  // cleared on entry, filled when the group runs
}

// Branch: a null pointer is rejected before anything is queued.
TEST_F(CommWindowRegisterImplTest, NullUserPtr_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclCommWindowRegister_impl(comm, nullptr, 8192, &out, 0), ncclInvalidArgument);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
}

// Branch: so is a zero-length window.
TEST_F(CommWindowRegisterImplTest, ZeroSize_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 0, &out, 0), ncclInvalidArgument);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
}

// Branch: a communicator supporting neither symmetric nor host-RMA windows has
// nothing to register, which is success with no work queued -- not an error.
TEST_F(CommWindowRegisterImplTest, NoWindowSupport_SucceedsWithoutQueueing) {
  comm->symmetricSupport = 0;
  comm->hostRmaSupport = false;

  EXPECT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, 0), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
  EXPECT_EQ(out, nullptr);
}

// The rearch path hands a job to ncclMgmtTaskEnqueue instead of queueing a task.
TEST_F(CommWindowRegisterImplTest, Rearch_HandsTheJobToTheManagementQueue) {
  ScopedHook rearch(g_loadParam, ParamOverride({{"ENQUEUE_REARCH_ENABLE", 1}}));
  ncclAsyncJob* job = nullptr;
  void (*jobFree)(void*) = nullptr;
  ncclComm* jobComm = nullptr;
  g_ncclMgmtTaskEnqueue = [&](ncclAsyncJob* j, ncclResult_t (*)(ncclAsyncJob*), void (*d)(void*), ncclComm* c) {
    job = j;
    jobFree = d;
    jobComm = c;
    return ncclSuccess;
  };

  ASSERT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, NCCL_WIN_COLL_SYMMETRIC), ncclSuccess);
  ASSERT_NE(job, nullptr);
  ASSERT_NE(jobFree, nullptr);
  EXPECT_EQ(jobComm, comm);
  auto* regJob = reinterpret_cast<ncclDevrRegAsyncJob*>(job);
  EXPECT_EQ(regJob->userPtr, kUserPtr);
  EXPECT_EQ(regJob->userSize, 8192u);
  EXPECT_EQ(regJob->outWinDev, &out);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
  jobFree(job);
}

// ncclMgmtTaskEnqueue owns the job once called: when it rejects (a blocking and a nonblocking comm in one
// group) it runs the destructor itself, so fail: must not free the job again.
TEST_F(CommWindowRegisterImplTest, RearchEnqueueRejects_JobIsDestroyedOnlyByTheEnqueue) {
  ScopedHook rearch(g_loadParam, ParamOverride({{"ENQUEUE_REARCH_ENABLE", 1}}));
  int destroyed = 0;
  g_ncclMgmtTaskEnqueue = [&](ncclAsyncJob* j, ncclResult_t (*)(ncclAsyncJob*), void (*d)(void*), ncclComm*) {
    d(j);
    ++destroyed;
    return ncclInvalidArgument;
  };

  EXPECT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, NCCL_WIN_COLL_SYMMETRIC), ncclInvalidArgument);
  EXPECT_EQ(destroyed, 1);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
}

// Host-RMA alone is enough to accept the window, even without symmetric support.
TEST_F(CommWindowRegisterImplTest, HostRmaOnly_QueuesTask) {
  comm->symmetricSupport = 0;
  comm->hostRmaSupport = true;

  EXPECT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, 0), ncclSuccess);
  EXPECT_FALSE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
}

// Branch: the RMA CE init is queued lazily on the first window, since it is
// collective and cannot run from this non-collective entry point.
TEST_F(CommWindowRegisterImplTest, FirstWindow_QueuesRmaCeInit) {
  ASSERT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, 0), ncclSuccess);
  EXPECT_FALSE(ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue));
}

// Branch: a GIN-only window is not registered for RMA, so its registration is
// queued but the RMA CE init is not.
TEST_F(CommWindowRegisterImplTest, GinOnlyWindow_SkipsRmaCeInit) {
  ASSERT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, NCCL_WIN_GIN_ONLY), ncclSuccess);
  EXPECT_FALSE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue));
}

// Branch: a symmetric collective window needs every capability, so asking for it
// together with GIN_ONLY is refused before anything is queued.
TEST_F(CommWindowRegisterImplTest, CollSymmetricWithGinOnly_ReturnsInvalidArgument) {
  out = reinterpret_cast<ncclWindow_vidmem*>(0xdead);  // sentinel: cleared on entry, before the refusal
  EXPECT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_GIN_ONLY),
            ncclInvalidArgument);
  EXPECT_EQ(out, nullptr);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue));
}

// Branch: already initialised, so no second init is queued.
TEST_F(CommWindowRegisterImplTest, RmaCeAlreadyInitialised_SkipsInitTask) {
  comm->rmaState.rmaCeState.initialized = true;

  ASSERT_EQ(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, 0), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue));
}

// Branch: the task allocation fails, so nothing is queued.
TEST_F(CommWindowRegisterImplTest, TaskAllocFails_ReturnsErrorWithoutQueueing) {
  ScopedCallocFailure callocFail;  // the register task is the next ncclCalloc

  EXPECT_NE(ncclCommWindowRegister_impl(comm, kUserPtr, 8192, &out, 0), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.regTaskQueue));
}


// ---------------------------------------------------------------------------
// ncclCommWindowDeregister_impl routes to whichever teardown matches how the
// window was registered.

class CommWindowDeregisterImplTest : public WindowRegisterNonSymTest {};

// Branch: a null window is a no-op, so double-deregister at the API level is
// benign rather than an error.
TEST_F(CommWindowDeregisterImplTest, NullWindow_ReturnsSuccess) {
  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, nullptr), ncclSuccess);
}

// Branch: without symmetric support the non-symmetric teardown runs.
TEST_F(CommWindowDeregisterImplTest, NonSymmetric_RoutesToNonSymTeardown) {
  comm->symmetricSupport = 0;
  ncclWindow_t winDev = nullptr;
  ASSERT_EQ(windowRegisterNonSym(comm, kUserPtr, 4096, 0, nullptr, &winDev), ncclSuccess);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);

  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, winDev), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
}

// Branch: a handle this communicator never registered is the caller's error. The
// shadow pool must not see it: with no window registered the pool has no table.
TEST_F(CommWindowDeregisterImplTest, NonSymmetricUnknownWindow_ReturnsInvalidArgumentWithoutPoolLookup) {
  comm->symmetricSupport = 0;
  ncclWindow_vidmem stranger{};
  ScopedHook toHost(g_devrShadowPoolToHost, [](ncclShadowPool*, void*, void**) { return ncclInternalError; });

  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, &stranger), ncclInvalidArgument);
  EXPECT_EQ(toHost.calls, 0);
}

// Branch: a second deregister of the same handle is the caller's error too, and
// leaves the other windows registered. winDev sorts after other, so the lookup
// has to return its index and not just the first one.
TEST_F(CommWindowDeregisterImplTest, NonSymmetricTwice_ReturnsInvalidArgument) {
  comm->symmetricSupport = 0;
  ncclWindow_t winDev = nullptr;
  ncclWindow_t other = nullptr;
  ASSERT_EQ(windowRegisterNonSym(comm, reinterpret_cast<void*>(0x200000), 4096, 0, nullptr, &winDev), ncclSuccess);
  ASSERT_EQ(windowRegisterNonSym(comm, kUserPtr, 4096, 0, nullptr, &other), ncclSuccess);
  ASSERT_EQ(ncclCommWindowDeregister_impl(comm, winDev), ncclSuccess);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  ASSERT_EQ(comm->devrState.winSorted[0].win->vidmem, other);

  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, winDev), ncclInvalidArgument);
  EXPECT_EQ(comm->devrState.winSortedCount, 1);
}

// The symmetric arm needs a real symmetric window to tear down, so it borrows
// SymWindowDestroyTest's fixture rather than the non-symmetric one above.
class CommWindowDeregisterImplSymTest : public SymWindowDestroyTest {};

// Branch: with symmetric support the device is switched, a stream is created
// for the teardown, and symWindowDestroy runs -- then the epilogue restores the
// device and the capture mode on the way out.
TEST_F(CommWindowDeregisterImplSymTest, SymmetricWindow_RoutesToSymTeardown) {
  comm->symmetricSupport = 1;
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));
  ASSERT_EQ(comm->devrState.winSortedCount, 1);

  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });
  ScopedHook setDev(g_hipSetDevice, [](int) { return hipSuccess; });

  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, winDev), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 0);
  // Swapped in on entry and restored at the shared epilogue.
  EXPECT_EQ(mode.calls, 2);
  // comm->cudaDev on the way in, the saved device on the way out.
  EXPECT_EQ(setDev.calls, 2);
}

// Branch: the teardown stream cannot be created, so symWindowDestroy never
// runs and the window survives -- but the device is still restored.
TEST_F(CommWindowDeregisterImplSymTest, SymmetricStreamCreateFails_LeavesWindowAndRestoresDevice) {
  comm->symmetricSupport = 1;
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));

  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });
  ScopedHook setDev(g_hipSetDevice, [](int) { return hipSuccess; });
  ScopedHook create(g_hipStreamCreateWithFlags,
                    [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });

  EXPECT_NE(ncclCommWindowDeregister_impl(comm, winDev), ncclSuccess);
  EXPECT_EQ(comm->devrState.winSortedCount, 1);  // teardown was skipped
  EXPECT_EQ(setDev.calls, 2);                    // restored via fail_dev
  EXPECT_EQ(mode.calls, 2);
}

// Branch: a handle this communicator never registered is rejected before the
// device is switched or the shadow pool consulted, and the capture mode is put
// back.
TEST_F(CommWindowDeregisterImplSymTest, SymmetricUnknownWindow_ReturnsInvalidArgumentWithoutPoolLookup) {
  comm->symmetricSupport = 1;
  ncclWindow_vidmem stranger{};
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });
  ScopedHook setDev(g_hipSetDevice, [](int) { return hipSuccess; });
  ScopedHook toHost(g_devrShadowPoolToHost, [](ncclShadowPool*, void*, void**) { return ncclInternalError; });

  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, &stranger), ncclInvalidArgument);
  EXPECT_EQ(toHost.calls, 0);
  EXPECT_EQ(setDev.calls, 0);
  EXPECT_EQ(mode.calls, 2);
}

// Branch: a second deregister of the same handle, with another window still live.
TEST_F(CommWindowDeregisterImplSymTest, SymmetricTwice_ReturnsInvalidArgument) {
  comm->symmetricSupport = 1;
  ncclWindow_vidmem* winDev = MakeWindow(reinterpret_cast<void*>(0x100000));
  ncclWindow_vidmem* other = MakeWindow(reinterpret_cast<void*>(0x200000));
  ScopedHook mode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });
  ScopedHook setDev(g_hipSetDevice, [](int) { return hipSuccess; });
  ASSERT_EQ(ncclCommWindowDeregister_impl(comm, winDev), ncclSuccess);

  EXPECT_EQ(ncclCommWindowDeregister_impl(comm, winDev), ncclInvalidArgument);
  ASSERT_EQ(comm->devrState.winSortedCount, 1);
  EXPECT_EQ(comm->devrState.winSorted[0].win->vidmem, other);
}


// ---------------------------------------------------------------------------
// deepCopyDevCommRequirements takes a private copy of a caller's requirements,
// including both linked lists, so the caller's structures can go away. Its
// counterpart freeDevCommRequirements releases the whole thing.

class DeepCopyDevCommRequirementsTest : public DevRuntimeMicroTest {
protected:
  ncclDevCommRequirements src = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  ncclDevCommRequirements* dst = nullptr;
  ncclDevResourceRequirements res1{}, res2{};
  ncclTeamRequirements team1{}, team2{};

  void TearDown() override {
    freeDevCommRequirements(dst);
    dst = nullptr;
    ResetDevRuntimeMicroFakes();
  }
};

// The scalar body is copied, and the copy is a distinct object.
TEST_F(DeepCopyDevCommRequirementsTest, CopiesScalarFieldsIntoNewObject) {
  src.ginSignalCount = 7;
  src.barrierCount = 3;

  ASSERT_EQ(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  ASSERT_NE(dst, nullptr);
  EXPECT_NE(dst, &src);
  EXPECT_EQ(dst->ginSignalCount, 7);
  EXPECT_EQ(dst->barrierCount, 3);
}

// The resource list is duplicated node by node, not aliased -- the copy must
// survive the caller's nodes being reused or freed.
TEST_F(DeepCopyDevCommRequirementsTest, DuplicatesResourceListNodes) {
  res1.bufferSize = 128;
  res2.bufferSize = 256;
  res1.next = &res2;
  src.resourceRequirementsList = &res1;

  ASSERT_EQ(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  ASSERT_NE(dst->resourceRequirementsList, nullptr);
  EXPECT_NE(dst->resourceRequirementsList, &res1);  // a copy, not the caller's node
  EXPECT_EQ(dst->resourceRequirementsList->bufferSize, 128u);
  ASSERT_NE(dst->resourceRequirementsList->next, nullptr);
  EXPECT_EQ(dst->resourceRequirementsList->next->bufferSize, 256u);
  EXPECT_EQ(dst->resourceRequirementsList->next->next, nullptr);  // list terminated
}

// Each node's GIN signal and counter requests, and the pointers that receive
// their start indices, survive the copy: the deferred create sizes the devComm
// and writes those start indices from the copy alone.
TEST_F(DeepCopyDevCommRequirementsTest, CopiesResourceNodeGinFields) {
  ncclGinSignal_t signalStart1 = 0, signalStart2 = 0;
  ncclGinCounter_t counterStart1 = 0, counterStart2 = 0;
  res1.ginSignalCount = 8;
  res1.ginCounterCount = 2;
  res1.outGinSignalStart = &signalStart1;
  res1.outGinCounterStart = &counterStart1;
  res2.ginSignalCount = 4;
  res2.ginCounterCount = 1;
  res2.outGinSignalStart = &signalStart2;
  res2.outGinCounterStart = &counterStart2;
  res1.next = &res2;
  src.resourceRequirementsList = &res1;

  ASSERT_EQ(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  ncclDevResourceRequirements* copy1 = dst->resourceRequirementsList;
  ASSERT_NE(copy1, nullptr);
  EXPECT_EQ(copy1->ginSignalCount, 8);
  EXPECT_EQ(copy1->ginCounterCount, 2);
  EXPECT_EQ(copy1->outGinSignalStart, &signalStart1);
  EXPECT_EQ(copy1->outGinCounterStart, &counterStart1);
  ncclDevResourceRequirements* copy2 = copy1->next;
  ASSERT_NE(copy2, nullptr);
  EXPECT_EQ(copy2->ginSignalCount, 4);
  EXPECT_EQ(copy2->ginCounterCount, 1);
  EXPECT_EQ(copy2->outGinSignalStart, &signalStart2);
  EXPECT_EQ(copy2->outGinCounterStart, &counterStart2);
}

// The team list likewise.
TEST_F(DeepCopyDevCommRequirementsTest, DuplicatesTeamListNodes) {
  team1.multimem = true;
  team2.multimem = false;
  team1.next = &team2;
  src.teamRequirementsList = &team1;

  ASSERT_EQ(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  ASSERT_NE(dst->teamRequirementsList, nullptr);
  EXPECT_NE(dst->teamRequirementsList, &team1);
  EXPECT_TRUE(dst->teamRequirementsList->multimem);
  ASSERT_NE(dst->teamRequirementsList->next, nullptr);
  EXPECT_FALSE(dst->teamRequirementsList->next->multimem);
}

// Empty lists stay empty rather than being left pointing at the source's.
TEST_F(DeepCopyDevCommRequirementsTest, NoLists_LeavesBothEmpty) {
  ASSERT_EQ(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  EXPECT_EQ(dst->resourceRequirementsList, nullptr);
  EXPECT_EQ(dst->teamRequirementsList, nullptr);
}

// Branch: an allocation part-way through the copy releases what was built and
// reports nothing back, rather than handing over a half-copied structure.
TEST_F(DeepCopyDevCommRequirementsTest, NodeAllocFails_ReleasesPartialCopy) {
  res1.next = &res2;
  src.resourceRequirementsList = &res1;
  ScopedCallocFailure callocFail(2);  // the top-level object and one node succeed

  EXPECT_NE(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  EXPECT_EQ(dst, nullptr);
}

// Branch: the first node alloc of a list fails. The memcpy of the whole source
// struct also copies the caller's list heads, and a failed ncclCalloc leaves
// *ptr untouched (alloc.h:456-458, and MicroCalloc above), so the copy's heads must be cleared
// before the first node is allocated; otherwise fail:'s freeDevCommRequirements
// free()s the caller's first node (AICOMRCCL-2180 finding 15). res1 and team1
// are fixture members, so a regression aborts in free() rather than failing an
// expectation here.
TEST_F(DeepCopyDevCommRequirementsTest, FirstResourceNodeAllocFails_LeavesCallerListAlone) {
  res1.bufferSize = 128;
  res1.next = &res2;
  src.resourceRequirementsList = &res1;
  ScopedCallocFailure callocFail(1);  // only the top-level object succeeds

  EXPECT_NE(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  EXPECT_EQ(dst, nullptr);
  EXPECT_EQ(src.resourceRequirementsList, &res1);
  EXPECT_EQ(res1.next, &res2);
  EXPECT_EQ(res1.bufferSize, 128u);
}

TEST_F(DeepCopyDevCommRequirementsTest, FirstTeamNodeAllocFails_LeavesCallerListAlone) {
  team1.multimem = true;
  team1.next = &team2;
  src.teamRequirementsList = &team1;
  ScopedCallocFailure callocFail(1);  // only the top-level object succeeds

  EXPECT_NE(deepCopyDevCommRequirements(&src, &dst), ncclSuccess);
  EXPECT_EQ(dst, nullptr);
  EXPECT_EQ(src.teamRequirementsList, &team1);
  EXPECT_EQ(team1.next, &team2);
  EXPECT_TRUE(team1.multimem);
}

// freeDevCommRequirements tolerates null, so callers can release
// unconditionally on a failure path.
TEST_F(DeepCopyDevCommRequirementsTest, FreeNull_IsSafe) {
  freeDevCommRequirements(nullptr);
}


// ---------------------------------------------------------------------------
// getNcclVersionCompat picks the compatibility record covering the version the
// caller compiled against, refusing a caller newer than the library.
//
// The compat table is three globals owned by the devcomm shim sources, which
// this binary compiles for real. Each test needs its own version window, so the
// fixture zeroes them and hands the real tables back afterwards.

class NcclVersionCompatTest : public DevRuntimeMicroTest {
protected:
  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    saved22902_ = ncclDevCommCompat_v22902;
    saved22907_ = ncclDevCommCompat_v22907;
    saved23000_ = ncclDevCommCompat_v23000;
    saved23100_ = ncclDevCommCompat_v23100;
    saved23204_ = ncclDevCommCompat_v23204;
    Reset();
  }
  void TearDown() override {
    ncclDevCommCompat_v22902 = saved22902_;
    ncclDevCommCompat_v22907 = saved22907_;
    ncclDevCommCompat_v23000 = saved23000_;
    ncclDevCommCompat_v23100 = saved23100_;
    ncclDevCommCompat_v23204 = saved23204_;
    DevRuntimeMicroTest::TearDown();
  }
  static void Reset() {
    ncclDevCommCompat_v22902 = ncclDevCommCompat{};
    ncclDevCommCompat_v22907 = ncclDevCommCompat{};
    ncclDevCommCompat_v23000 = ncclDevCommCompat{};
    ncclDevCommCompat_v23100 = ncclDevCommCompat{};
    // Real since 2.32.6 (devcomm-test.cc compiles devcomm_v23204.cc); its window reaches NCCL_VERSION_CODE.
    ncclDevCommCompat_v23204 = ncclDevCommCompat{};
  }

private:
  ncclDevCommCompat saved22902_{}, saved22907_{}, saved23000_{}, saved23100_{}, saved23204_{};
};

// A version inside a record's window selects it.
TEST_F(NcclVersionCompatTest, VersionInWindow_SelectsThatRecord) {
  ncclDevCommCompat_v22902.minVersion = 1;
  ncclDevCommCompat_v22902.maxVersion = 100;
  ncclDevCommCompat_v22907.minVersion = 101;
  ncclDevCommCompat_v22907.maxVersion = 200;

  ncclDevCommCompat* out = nullptr;
  ASSERT_EQ(getNcclVersionCompat(150, &out), ncclSuccess);
  EXPECT_EQ(out, &ncclDevCommCompat_v22907);
}

// Boundaries are inclusive at both ends.
TEST_F(NcclVersionCompatTest, VersionAtWindowEdges_SelectsRecord) {
  ncclDevCommCompat_v22902.minVersion = 10;
  ncclDevCommCompat_v22902.maxVersion = 20;

  ncclDevCommCompat* out = nullptr;
  ASSERT_EQ(getNcclVersionCompat(10, &out), ncclSuccess);
  EXPECT_EQ(out, &ncclDevCommCompat_v22902);
  ASSERT_EQ(getNcclVersionCompat(20, &out), ncclSuccess);
  EXPECT_EQ(out, &ncclDevCommCompat_v22902);
}

// Branch: a version no record covers means the library is not backwards
// compatible with it.
TEST_F(NcclVersionCompatTest, VersionOutsideEveryWindow_ReturnsError) {
  ncclDevCommCompat_v22902.minVersion = 10;
  ncclDevCommCompat_v22902.maxVersion = 20;

  ncclDevCommCompat* out = &ncclDevCommCompat_v23000;
  EXPECT_NE(getNcclVersionCompat(50, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);  // cleared on entry
}

// Branch: a caller compiled against a newer NCCL than this library is refused
// outright -- a different failure from "no record covers it".
TEST_F(NcclVersionCompatTest, CallerNewerThanLibrary_ReturnsInvalidUsage) {
  ncclDevCommCompat* out = nullptr;
  EXPECT_EQ(getNcclVersionCompat(NCCL_VERSION_CODE + 1, &out), ncclInvalidUsage);
}

// Branch: the version check can be disabled, after which the same version falls
// through to the ordinary table lookup.
TEST_F(NcclVersionCompatTest, VersionCheckDisabled_FallsThroughToLookup) {
  ncclDevCommCompat_v22902.minVersion = 0;
  ncclDevCommCompat_v22902.maxVersion = NCCL_VERSION_CODE + 10;
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "ENABLE_VERSION_CHECK" ? 0 : deftVal;
  });

  ncclDevCommCompat* out = nullptr;
  ASSERT_EQ(getNcclVersionCompat(NCCL_VERSION_CODE + 1, &out), ncclSuccess);
  EXPECT_EQ(out, &ncclDevCommCompat_v22902);
}

// With the linked records (v23000/v23100 are empty fakes here), device code from 2.32.4 on resolves to v23204.
TEST_F(DevRuntimeMicroTest, GetNcclVersionCompat_LinkedTables_SlotStridingDeviceCodeSelectsV23204) {
  for (int version : {NCCL_VERSION(2, 32, 4), NCCL_VERSION_CODE}) {
    SCOPED_TRACE(version);
    ncclDevCommCompat* out = nullptr;
    ASSERT_EQ(getNcclVersionCompat(version, &out), ncclSuccess);
    EXPECT_EQ(out, &ncclDevCommCompat_v23204);
  }
}


// ---------------------------------------------------------------------------
// ncclCommQueryProperties reports what the communicator can do. Fields beyond a
// version threshold are only filled for callers new enough to have them.

class CommQueryPropertiesTest : public NcclVersionCompatTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> rankToNode;
  std::vector<int> localRankToRank;
  std::vector<ncclPeerInfo> peers;
  ncclCommProperties_t props{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    NcclVersionCompatTest::SetUp();
    ncclDevCommCompat_v22902.minVersion = 0;
    ncclDevCommCompat_v22902.maxVersion = NCCL_VERSION_CODE;

    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->rank = 2;
    comm->nRanks = 8;
    comm->cudaDev = 3;
    comm->nvmlDev = 4;
    comm->localRanks = 1;
    comm->symmetricSupport = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);
    // computeLsaTeamSize walks rankToNode[0..nRanks-1], so it must be that long.
    rankToNode.assign(comm->nRanks, 0);
    comm->rankToNode = rankToNode.data();
    localRankToRank.assign({0});
    comm->localRankToRank = localRankToRank.data();
    peers.assign(8, ncclPeerInfo{});
    peers[0].totalGlobalMem = 1u << 20;
    comm->peerInfo = peers.data();

    props = NCCL_COMM_PROPERTIES_INITIALIZER;
  }

  void TearDown() override {
    free(comm->devrState.lsaDomainRankList);
    NcclVersionCompatTest::TearDown();
  }
};

// The basic fields come straight off the communicator.
TEST_F(CommQueryPropertiesTest, ReportsCommIdentity) {
  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_EQ(props.rank, 2);
  EXPECT_EQ(props.nRanks, 8);
  EXPECT_EQ(props.cudaDev, 3);
  EXPECT_EQ(props.nvmlDev, 4);
  EXPECT_EQ(props.deviceApiSupport, 1);
}

// Branch: multicast is reported unavailable across cliques even when the device
// supports it, because NVLS does not span them.
TEST_F(CommQueryPropertiesTest, CrossClique_ReportsNoMultimemSupport) {
  comm->nvlsSupport = 1;
  comm->p2pCrossClique = true;

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_EQ(props.multimemSupport, 0);
}

// The same communicator without cliques does report it, so the flag is what
// makes the difference rather than nvlsSupport alone.
TEST_F(CommQueryPropertiesTest, SingleClique_ReportsMultimemSupport) {
  comm->nvlsSupport = 1;
  comm->p2pCrossClique = false;

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_NE(props.multimemSupport, 0);
}

// ginSupport[] lists the backends this communicator can create a devComm on.
TEST_F(CommQueryPropertiesTest, LiveGinBackend_ReportsGinSupport) {
  // 2.32.6 moved ginState from ncclSharedResources onto the comm.
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm->ginState.numActiveBackends = 1;
  comm->ginState.backends[0].ginType = NCCL_GIN_TYPE_PROXY;

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_TRUE(props.ginSupport[NCCL_GIN_TYPE_PROXY]);
}

// AICOMRCCL-2739: after its host GIN finalize the comm keeps globalGinSupport
// and the backend records (ncclGinFinalize still needs them), but every GIN
// devComm create on it fails, so it must not advertise them.
TEST_F(CommQueryPropertiesTest, FinalizedGinBackend_ReportsNoGinSupport) {
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm->ginState.numActiveBackends = 1;
  comm->ginState.backends[0].ginType = NCCL_GIN_TYPE_PROXY;
  comm->ginState.finalized = true;

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_FALSE(props.ginSupport[NCCL_GIN_TYPE_PROXY]);
}

// Branch: an uninitialised properties struct is rejected, since its version and
// size fields would otherwise be read as garbage.
TEST_F(CommQueryPropertiesTest, UninitialisedProps_ReturnsInvalidUsage) {
  ncclCommProperties_t raw{};
  raw.magic = 0;
  EXPECT_EQ(ncclCommQueryProperties(comm, &raw), ncclInvalidUsage);
}

// nLsaTeams comes from the topology, so a property query leaves device-runtime state (bigSize) untouched.
TEST_F(CommQueryPropertiesTest, NLsaTeams_DoesNotInitialiseDeviceRuntime) {
  ScopedHook granularity(g_hipMemGetAllocationGranularity,
                         [](size_t* g, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) {
                           *g = 4096;
                           return hipSuccess;
                         });

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_EQ(props.nLsaTeams, 1);  // all 8 ranks on node 0
  EXPECT_EQ(granularity.calls, 0);
  EXPECT_EQ(comm->devrState.bigSize, 0u);
}

// A caller that JIT-compiles its device code must allocate the devComm in the
// runtime layout, so it is told the runtime's size, not its own headers'.
TEST_F(CommQueryPropertiesTest, Caller231_ReportsRuntimeDevCommSize) {
  props.version = NCCL_VERSION(2, 31, 0);
  props.devCommRuntimeVersionSize = 0;

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_EQ(props.devCommRuntimeVersionSize, sizeof(ncclDevComm_t));
}

// Branch: a pre-2.31 caller's struct ends before devCommRuntimeVersionSize, so
// writing it would scribble past the caller's object.
TEST_F(CommQueryPropertiesTest, Pre231Caller_LeavesDevCommRuntimeVersionSizeAlone) {
  props.version = NCCL_VERSION(2, 30, 7);
  props.devCommRuntimeVersionSize = 0xC0FFEE;  // stands in for the caller's neighbouring memory

  ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
  EXPECT_EQ(props.devCommRuntimeVersionSize, 0xC0FFEEu);
}


// ---------------------------------------------------------------------------
// ncclDevrGetLsaTeamPtrMC resolves an offset to its multicast address for a
// team, and ncclGetLsaMultimemDevicePointer is the public wrapper.
//
// Only the arm that finds an already-bound team is exercised. Reaching
// symTeamObtain with multimem on a team that is not bound yet hits a known bug
// (AICOMRCCL-2180): on HIP that call returns ncclSuccess without writing its
// out-parameter, so the caller here dereferences an uninitialised pointer. A
// test driving it would crash rather than assert.

class DevrGetLsaTeamPtrMCTest : public DevRuntimeMicroTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevrWindow win{};
  std::vector<unsigned char> teamStorage;
  void* const kMcBase = reinterpret_cast<void*>(0x800000);

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->nvlsSupport = 1;
    win.bigOffset = 0x300;
  }
  void TearDown() override { comm->devrState.teamHead = nullptr; }  // borrowed storage

  // A team already carrying a multicast mapping, which symTeamObtain returns
  // as-is rather than trying to create one.
  ncclTeam SeedBoundTeam(int nRanks, int rank, int stride) {
    ncclTeam team{};
    team.nRanks = nRanks;
    team.rank = rank;
    team.stride = stride;
    teamStorage.assign(sizeof(ncclDevrTeam) + nRanks * sizeof(int), 0);
    auto* t = reinterpret_cast<ncclDevrTeam*>(teamStorage.data());
    t->team = team;
    t->mcPartition.ptr = kMcBase;
    comm->devrState.teamHead = t;
    return team;
  }
};

// The multicast address is the team's base plus the window's offset plus the
// caller's -- all distinct, so a dropped term shows.
TEST_F(DevrGetLsaTeamPtrMCTest, BoundTeam_OffsetsFromMulticastBase) {
  ncclTeam team = SeedBoundTeam(2, 0, 1);
  void* out = nullptr;
  ASSERT_EQ(ncclDevrGetLsaTeamPtrMC(comm, &win, 0x40, team, &out), ncclSuccess);
  EXPECT_EQ(out, reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(kMcBase) + win.bigOffset + 0x40));
}

// Branch: no NVLS means no multicast address to give.
TEST_F(DevrGetLsaTeamPtrMCTest, NoNvlsSupport_ReturnsInvalidUsage) {
  ncclTeam team = SeedBoundTeam(2, 0, 1);
  comm->nvlsSupport = 0;
  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaTeamPtrMC(comm, &win, 0, team, &out), ncclInvalidUsage);
}

// Branch: a GIN-only window has no LSA mapping, so even a bound team with NVLS
// gives it no multicast address.
TEST_F(DevrGetLsaTeamPtrMCTest, GinOnlyWindow_ReturnsInvalidUsage) {
  ncclTeam team = SeedBoundTeam(2, 0, 1);
  win.winFlags = NCCL_WIN_GIN_ONLY;
  void* out = reinterpret_cast<void*>(0xdead);  // sentinel: the refusal must not write it
  EXPECT_EQ(ncclDevrGetLsaTeamPtrMC(comm, &win, 0x40, team, &out), ncclInvalidUsage);
  EXPECT_EQ(out, reinterpret_cast<void*>(0xdead));
}

// Branch: null arguments are caught before anything is read.
TEST_F(DevrGetLsaTeamPtrMCTest, NullArguments_ReturnInternalError) {
  ncclTeam team = SeedBoundTeam(2, 0, 1);
  void* out = nullptr;
  EXPECT_EQ(ncclDevrGetLsaTeamPtrMC(comm, nullptr, 0, team, &out), ncclInternalError);
  EXPECT_EQ(ncclDevrGetLsaTeamPtrMC(comm, &win, 0, team, nullptr), ncclInternalError);
}

// The public wrapper, on the arm that does not reach symTeamObtain: without
// NVLS there is no multicast mapping, reported as null with success.
TEST_F(DevicePointerAccessorTest, LsaMultimemWithoutNvls_ReturnsNull) {
  comm->nvlsSupport = 0;
  void* out = reinterpret_cast<void*>(0xdead);
  EXPECT_EQ(ncclGetLsaMultimemDevicePointer(Handle(), 0, &out), ncclSuccess);
  EXPECT_EQ(out, nullptr);
}

// And a window the map does not know is rejected before that check.
TEST_F(DevicePointerAccessorTest, LsaMultimemUnknownWindow_ReturnsInvalidArgument) {
  ncclWindow_vidmem stranger{};
  void* out = nullptr;
  EXPECT_EQ(ncclGetLsaMultimemDevicePointer(&stranger, 0, &out), ncclInvalidArgument);
}


// ---------------------------------------------------------------------------
// ncclDevCommDestroy releases what ncclDevCommCreate set up: the resource
// window and the GIN devcomm, each only if it exists. It also handles devComms
// from older headers, which carry no magic and are assumed to be the earliest
// compat version.

class DevCommDestroyTest : public NcclVersionCompatTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  ncclDevComm devComm{};
  ncclWindow_vidmem window{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    NcclVersionCompatTest::SetUp();
    ncclDevCommCompat_v22902.minVersion = 0;
    ncclDevCommCompat_v22902.maxVersion = NCCL_VERSION_CODE;

    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->cudaDev = 2;

    devComm.magic = NCCL_API_MAGIC;
    devComm.version = NCCL_VERSION_CODE;
  }
};

// Nothing allocated means nothing to release.
TEST_F(DevCommDestroyTest, EmptyDevComm_ReleasesNothing) {
  ScopedHook dereg(g_devrNcclCommDeregister, [](const ncclComm_t, void*) { return ncclSuccess; });

  EXPECT_EQ(ncclDevCommDestroy(comm, &devComm), ncclSuccess);
  EXPECT_EQ(dereg.calls, 0);
}

// Branch: a resource window is deregistered, and the one carried by the
// devcomm is what gets passed along.
TEST_F(DevCommDestroyTest, ResourceWindow_IsDeregistered) {
  devComm.resourceWindow = &window;
  ncclWindow_t seen = nullptr;
  ScopedHook winDereg(g_devrNcclCommWindowDeregister, [&](ncclComm_t, ncclWindow_t w) {
    seen = w;
    return ncclSuccess;
  });

  ASSERT_EQ(ncclDevCommDestroy(comm, &devComm), ncclSuccess);
  EXPECT_EQ(winDereg.calls, 1);
  EXPECT_EQ(seen, &window);
}

// Branch: that deregistration failing is propagated rather than swallowed.
TEST_F(DevCommDestroyTest, ResourceWindowDeregisterFails_PropagatesError) {
  devComm.resourceWindow = &window;
  ScopedHook winDereg(g_devrNcclCommWindowDeregister,
                      [](ncclComm_t, ncclWindow_t) { return ncclSystemError; });

  EXPECT_NE(ncclDevCommDestroy(comm, &devComm), ncclSuccess);
}

// Branch: the work is scoped to the comm's device and the previous one restored,
// so a caller's current device survives the call.
TEST_F(DevCommDestroyTest, ScopesToCommDeviceAndRestores) {
  std::vector<int> setTo;
  ScopedHook getDev(g_hipGetDevice, [](int* d) {
    *d = 7;
    return hipSuccess;
  });
  ScopedHook setDev(g_hipSetDevice, [&](int d) {
    setTo.push_back(d);
    return hipSuccess;
  });

  ASSERT_EQ(ncclDevCommDestroy(comm, &devComm), ncclSuccess);
  ASSERT_EQ(setTo.size(), 2u);
  EXPECT_EQ(setTo[0], comm->cudaDev);  // switched to the comm's device
  EXPECT_EQ(setTo[1], 7);              // and back to the caller's
}

// Branch: a devComm from an older header carries no magic, so the earliest
// compat record is assumed rather than the version being looked up.
TEST_F(DevCommDestroyTest, UnversionedDevComm_UsesEarliestCompat) {
  devComm.magic = 0;
  devComm.version = 999999;  // would fail a lookup; must not be consulted

  EXPECT_EQ(ncclDevCommDestroy(comm, &devComm), ncclSuccess);
}

// Branch: a versioned devComm the library cannot serve is refused.
TEST_F(DevCommDestroyTest, UnsupportedVersion_ReturnsError) {
  devComm.version = NCCL_VERSION_CODE + 1;

  EXPECT_NE(ncclDevCommDestroy(comm, &devComm), ncclSuccess);
}


// ---------------------------------------------------------------------------
// The devcomm dump helpers are diagnostics: they print and return nothing, so
// the contract is that they survive whatever they are handed. Output is
// captured to keep it out of the test log.

TEST(DevCommDumpTest, DumpsWithoutReadableHandles) {
  ncclDevComm devComm{};
  devComm.rank = 1;
  devComm.nRanks = 4;
  devComm.ginConnectionCount = 0;

  testing::internal::CaptureStdout();
  ncclDevCommDump(&devComm);
  std::string out = testing::internal::GetCapturedStdout();
  EXPECT_NE(out.find("Dev Comm Dump"), std::string::npos);
}

// Branch: per-connection dumps are dispatched by device type -- GDAKI to
// ncclDevCommGdakiDump, PROXY to ncclDevCommProxyDump (ncclDevCommDump's
// per-connection loop).
// Both helpers read their context through cudaMemcpy before printing, so the
// copy seam is what proves the dispatch actually happened and that each handle
// reached the right helper. Asserting only on "Connections 2" would not: that
// line prints unconditionally above the loop, so both dispatch lines could be
// deleted and it would still pass.
TEST(DevCommDumpTest, DispatchesPerConnectionDumps) {
  ncclDevComm devComm{};
  devComm.ginConnectionCount = 2;
  devComm.ginNetDeviceTypes[0] = NCCL_GIN_TYPE_GDAKI;
  devComm.ginNetDeviceTypes[1] = NCCL_GIN_TYPE_PROXY;
  devComm.ginHandles[0] = reinterpret_cast<void*>(0x1000);
  devComm.ginHandles[1] = reinterpret_cast<void*>(0x2000);

  // Record the size as well as the handle. Neither the handle order nor the
  // printed strings can tell the two helpers apart -- swapping the device types
  // still reads both handles in order and still prints both strings -- but the
  // two contexts differ in size, so the pair pins which helper decoded which
  // handle. The hook must not repeat production's dst != src guard, or it stops
  // observing.
  std::vector<std::pair<const void*, size_t>> readFrom;
  ScopedHook copy(g_hipMemcpy, [&](void* dst, const void* src, size_t n, hipMemcpyKind) {
    readFrom.emplace_back(src, n);
    if (dst) memset(dst, 0, n);  // the helpers print through the context they read
    return hipSuccess;
  });

  testing::internal::CaptureStdout();
  ncclDevCommDump(&devComm);
  std::string out = testing::internal::GetCapturedStdout();

  EXPECT_EQ(readFrom, (std::vector<std::pair<const void*, size_t>>{
                          {devComm.ginHandles[0], sizeof(ncclGinGdakiGPUContext)},
                          {devComm.ginHandles[1], sizeof(ncclGinProxyGpuCtx_t)}}));
  EXPECT_NE(out.find("GDAKI qp"), std::string::npos);
  EXPECT_NE(out.find("PROXY nranks"), std::string::npos);
}


// ---------------------------------------------------------------------------
// ncclDevCommCreate, like the window register entry point, defers the work: it
// validates, deep-copies the caller's requirements so a background thread can
// use them safely, and queues a task for ncclGroupEnd.

class DevCommCreateTest : public NcclVersionCompatTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  ncclComm* comm = nullptr;
  std::vector<int> rankToNode;
  std::vector<int> localRankToRank;
  std::vector<ncclPeerInfo> peers;
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  ncclDevComm outDevComm{};

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    NcclVersionCompatTest::SetUp();
    ncclDevCommCompat_v22902.minVersion = 0;
    ncclDevCommCompat_v22902.maxVersion = NCCL_VERSION_CODE;

    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    comm = commStorage.get();
    comm->nRanks = 1;
    comm->localRanks = 1;
    comm->symmetricSupport = 1;
    comm->bootstrap = reinterpret_cast<void*>(0x1);
    rankToNode.assign({0});
    comm->rankToNode = rankToNode.data();
    localRankToRank.assign({0});
    comm->localRankToRank = localRankToRank.data();
    peers.assign(1, ncclPeerInfo{});
    peers[0].totalGlobalMem = 1u << 20;
    comm->peerInfo = peers.data();
  }

  void TearDown() override {
    while (!ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
      ncclDevrCommCreateTask* t = ncclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
      freeDevCommRequirements(t->reqs);
      free(t);
    }
    free(comm->devrState.lsaDomainRankList);
    FreeMallocdDevrTeams(comm);
    NcclVersionCompatTest::TearDown();
  }
};

// The queued task owns a copy of the requirements, not the caller's -- that is
// the whole point of the deep copy, since a background thread reads it after
// this call returns.
TEST_F(DevCommCreateTest, Succeeds_QueuesTaskWithCopiedRequirements) {
  reqs.ginSignalCount = 5;

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  ASSERT_FALSE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));

  ncclDevrCommCreateTask* task = ncclIntruQueueHead(&comm->devrState.commCreateTaskQueue);
  ASSERT_NE(task->reqs, nullptr);
  EXPECT_NE(task->reqs, &reqs);  // a copy, not the caller's object
  EXPECT_EQ(task->reqs->ginSignalCount, 5);
  EXPECT_EQ(task->outDevComm, &outDevComm);
  // 2.31 queues the device-code version rather than a resolved compat record:
  // the record is looked up from this value in ncclDevrCommCreateInternal. With
  // useRuntimeVersion clear and DEV_API_JIT off, it is the caller's own version.
  EXPECT_EQ(task->deviceCodeVersion, reqs.version);
}

// Branch: an uninitialised requirements struct is rejected before its version
// is read.
TEST_F(DevCommCreateTest, UninitialisedRequirements_ReturnsInvalidUsage) {
  ncclDevCommRequirements raw{};
  raw.magic = 0;

  EXPECT_EQ(ncclDevCommCreate(comm, &raw, &outDevComm), ncclInvalidUsage);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}

// Branch: a device communicator needs symmetric memory, so a communicator
// without it is refused -- unlike window registration, which accepts host-RMA.
TEST_F(DevCommCreateTest, NoSymmetricSupport_ReturnsInvalidUsage) {
  comm->symmetricSupport = 0;

  EXPECT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclInvalidUsage);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}

// Branch: a version the library cannot serve is refused before any work starts.
TEST_F(DevCommCreateTest, UnsupportedVersion_ReturnsErrorWithoutQueueing) {
  reqs.version = NCCL_VERSION_CODE + 1;

  EXPECT_NE(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}

// Branch: the task allocation fails.
TEST_F(DevCommCreateTest, TaskAllocFails_ReturnsErrorWithoutQueueing) {
  ScopedCallocFailure callocFail;

  EXPECT_NE(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}

// Branch: the requirements filter a compat record may install runs against the
// copy, and its failure aborts the create.
TEST_F(DevCommCreateTest, RequirementsFilterFails_ReturnsErrorWithoutQueueing) {
  ncclDevCommCompat_v22902.devCommRequirementsFilter = [](ncclComm_t, ncclDevCommRequirements_t*) {
    return ncclInvalidArgument;
  };

  EXPECT_NE(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}


// JIT: useRuntimeVersion or NCCL_DEV_API_JIT=1 queues the runtime version; reqs keep the caller's layout.

// Oldest caller that has useRuntimeVersion, so the oldest one it is read from.
constexpr uint32_t kJitFieldVersion = NCCL_VERSION(2, 31, 0);
// A caller compiled before the field existed: the byte is past its struct.
constexpr uint32_t kPreJitFieldVersion = NCCL_VERSION(2, 30, 7);
static_assert(kJitFieldVersion < NCCL_VERSION_CODE,
              "the JIT tests need a compile-time version that differs from the runtime version");

class DevCommCreateJitTest : public DevCommCreateTest {
protected:
  uint32_t QueuedDeviceCodeVersion() {
    ncclDevrCommCreateTask* task = ncclIntruQueueHead(&comm->devrState.commCreateTaskQueue);
    return task != nullptr ? task->deviceCodeVersion : 0;
  }

  // Splits the compat table at kJitFieldVersion so that the caller's
  // compile-time version and the runtime version resolve to different records.
  static void SplitCompatAtJitFieldVersion() {
    ncclDevCommCompat_v22902 = ncclDevCommCompat{};
    ncclDevCommCompat_v22902.minVersion = 0;
    ncclDevCommCompat_v22902.maxVersion = kJitFieldVersion;
    ncclDevCommCompat_v22907 = ncclDevCommCompat{};
    ncclDevCommCompat_v22907.minVersion = kJitFieldVersion + 1;
    ncclDevCommCompat_v22907.maxVersion = NCCL_VERSION_CODE;
  }
};

// Branch: an AOT caller older than the runtime keeps its own version, so its
// devComm is later down-converted to the layout its kernels were built with.
TEST_F(DevCommCreateJitTest, AotCaller_QueuesCompileTimeVersion) {
  reqs.version = kJitFieldVersion;
  reqs.useRuntimeVersion = false;

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_EQ(QueuedDeviceCodeVersion(), kJitFieldVersion);
}

// Branch: useRuntimeVersion from a caller that has the field selects the
// runtime version, whatever the caller was compiled against.
TEST_F(DevCommCreateJitTest, UseRuntimeVersion_QueuesRuntimeVersion) {
  reqs.version = kJitFieldVersion;
  reqs.useRuntimeVersion = true;

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_EQ(QueuedDeviceCodeVersion(), static_cast<uint32_t>(NCCL_VERSION_CODE));
}

// Branch: a pre-2.31 caller has no useRuntimeVersion, so whatever byte sits at
// its offset is not trusted and the caller's own version is kept.
TEST_F(DevCommCreateJitTest, UseRuntimeVersionFromPre231Caller_IsIgnored) {
  reqs.version = kPreJitFieldVersion;
  reqs.useRuntimeVersion = true;  // stands in for whatever lies past the old struct

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_EQ(QueuedDeviceCodeVersion(), kPreJitFieldVersion);
}

// Branch: NCCL_DEV_API_JIT=1 selects the runtime version for a caller that
// cannot set useRuntimeVersion, including one compiled before it existed.
TEST_F(DevCommCreateJitTest, DevApiJitParam_QueuesRuntimeVersionForAnyCaller) {
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "DEV_API_JIT" ? 1 : deftVal;
  });
  reqs.version = kPreJitFieldVersion;
  reqs.useRuntimeVersion = false;

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_EQ(QueuedDeviceCodeVersion(), static_cast<uint32_t>(NCCL_VERSION_CODE));
}

// NVIDIA/nccl@678911ee: the requirements filter must come from the record for
// the caller's compile-time version, because reqs has that version's layout
// even when the device code is the runtime version's.
TEST_F(DevCommCreateJitTest, UseRuntimeVersion_FiltersRequirementsWithCompileTimeRecord) {
  SplitCompatAtJitFieldVersion();
  static int compileTimeFilterCalls;
  compileTimeFilterCalls = 0;
  ncclDevCommCompat_v22902.devCommRequirementsFilter = [](ncclComm_t, ncclDevCommRequirements_t*) {
    compileTimeFilterCalls++;
    return ncclSuccess;
  };
  ncclDevCommCompat_v22907.devCommRequirementsFilter = [](ncclComm_t, ncclDevCommRequirements_t*) {
    ADD_FAILURE() << "the runtime version's requirements filter ran on a compile-time-version struct";
    return ncclInternalError;
  };
  reqs.version = kJitFieldVersion;
  reqs.useRuntimeVersion = true;

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_EQ(compileTimeFilterCalls, 1);
  EXPECT_EQ(QueuedDeviceCodeVersion(), static_cast<uint32_t>(NCCL_VERSION_CODE));
}

// Branch: useRuntimeVersion does not bypass the compatibility check on the
// caller's own version; a compile-time version no record serves is refused.
TEST_F(DevCommCreateJitTest, UseRuntimeVersion_UnservedCompileTimeVersion_ReturnsErrorWithoutQueueing) {
  // Only the runtime version has a record; nothing serves the caller's compile-time version.
  ncclDevCommCompat_v22902 = ncclDevCommCompat{};
  ncclDevCommCompat_v22907 = ncclDevCommCompat{};
  ncclDevCommCompat_v22907.minVersion = kJitFieldVersion + 1;
  ncclDevCommCompat_v22907.maxVersion = NCCL_VERSION_CODE;
  reqs.version = kJitFieldVersion;
  reqs.useRuntimeVersion = true;

  EXPECT_NE(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}

// The enqueue-rearch path carries the version in its job, not the task queue,
// and the job builds the devComm for that version. The hook runs the job and
// then destroys it, as the management-task queue does: the job releases its
// requirements copy on every exit, so the destructor only deletes the job.
TEST_F(DevCommCreateJitTest, RearchJobPath_UseRuntimeVersion_BuildsForRuntimeVersion) {
  ScopedHook rearch(g_loadParam, [](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "ENQUEUE_REARCH_ENABLE" ? 1 : deftVal;
  });
  uint32_t jobVersion = 0;
  ScopedHook enqueue(g_ncclMgmtTaskEnqueue, [&](ncclAsyncJob* job, ncclResult_t (*func)(ncclAsyncJob*),
                                                void (*destructor)(void*), ncclComm_t) {
    jobVersion = reinterpret_cast<ncclDevrCommCreateAsyncJob*>(job)->deviceCodeVersion;
    ncclResult_t ret = func(job);
    destructor(job);
    return ret;
  });
  reqs.version = kJitFieldVersion;
  reqs.useRuntimeVersion = true;

  ASSERT_EQ(ncclDevCommCreate(comm, &reqs, &outDevComm), ncclSuccess);
  EXPECT_EQ(enqueue.calls, 1);
  EXPECT_EQ(jobVersion, static_cast<uint32_t>(NCCL_VERSION_CODE));
  EXPECT_EQ(outDevComm.version, static_cast<uint32_t>(NCCL_VERSION_CODE));
  EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));
}


// ---------------------------------------------------------------------------
// ncclDevCommCreate deep-copies the caller's requirements before it checks
// them against the communicator, so a request rejected after the copy must
// release that copy (NVIDIA/nccl#2225). The in-group task path and the
// enqueue-rearch job path each hold the copy in their own object, so both are
// driven. Heap in-use bytes are the oracle: a leaked copy per call adds up to
// far more than one copy over the loop.

class DevCommCreateFailureTest : public DevCommCreateTest {
protected:
  static constexpr int kResourceNodes = 64;
  static constexpr int kTeamNodes = 8;
  static constexpr int kCalls = 200;

  std::vector<ncclDevResourceRequirements> resources;
  std::vector<ncclTeamRequirements> teams;

  void SetUp() override {
    DevCommCreateTest::SetUp();
    resources.assign(kResourceNodes, ncclDevResourceRequirements{});
    for (int i = 0; i + 1 < kResourceNodes; i++) resources[i].next = &resources[i + 1];
    teams.assign(kTeamNodes, ncclTeamRequirements{});
    for (int i = 0; i + 1 < kTeamNodes; i++) teams[i].next = &teams[i + 1];
    reqs.resourceRequirementsList = resources.data();
    reqs.teamRequirementsList = teams.data();
    reqs.cftCaps = NCCL_CFT_MULTIMEM;
  }

  static long long CopyBytes() {
    return static_cast<long long>(sizeof(ncclDevCommRequirements) +
                                  kResourceNodes * sizeof(ncclDevResourceRequirements) +
                                  kTeamNodes * sizeof(ncclTeamRequirements));
  }

  // mallinfo2 needs glibc 2.33; older glibc only has the int-sized mallinfo.
  static long long HeapInUse() {
#ifdef DEV_RUNTIME_TEST_HAS_MALLINFO2
    return static_cast<long long>(mallinfo2().uordblks);
#else
    return static_cast<long long>(mallinfo().uordblks);
#endif
  }

  void ExpectRejectedWithoutLeak(bool rearch, const char* warning) {
    // ScopedHook's own counter sees every g_loadParam call, so count the reads of
    // this param separately: each call must branch on it (dev_runtime.cc:2813).
    int rearchReads = 0;
    auto prevLoadParam = g_loadParam;
    ScopedHook rearchParam(g_loadParam, [rearch, prevLoadParam, &rearchReads](const char* env, int64_t deft) {
      if (std::strcmp(env, "ENQUEUE_REARCH_ENABLE") != 0) return prevLoadParam(env, deft);
      rearchReads++;
      return int64_t(rearch);
    });

    // The first call names the check that fired, so the loop below is known to
    // fail after the copy; it also runs ncclDevrInitOnce and warms up any lazily
    // allocated logging state.
    ncclResult_t res = ncclSuccess;
    const std::string log =
        RcclUnitTesting::CaptureLog([&] { res = ncclDevCommCreate(comm, &reqs, &outDevComm); });
    ASSERT_EQ(res, ncclInvalidArgument) << "actual log:\n" << log;
    ASSERT_TRUE(RcclUnitTesting::LogHas(log, warning)) << "actual log:\n" << log;
    EXPECT_TRUE(ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue));

    int rejected = 0;
    long long growth = 0;
    RcclUnitTesting::CaptureLog([&] {
      const long long before = HeapInUse();
      for (int i = 0; i < kCalls; i++) {
        if (ncclDevCommCreate(comm, &reqs, &outDevComm) == ncclInvalidArgument) rejected++;
      }
      growth = HeapInUse() - before;
    });
    EXPECT_EQ(rejected, kCalls);
    EXPECT_GE(rearchReads, 1 + kCalls);
    EXPECT_LT(growth, CopyBytes()) << kCalls << " rejected calls left " << growth
                                   << " heap bytes behind; one copy is " << CopyBytes();
  }
};

TEST_F(DevCommCreateFailureTest, CftUnsupported_TaskPath_ReleasesCopy) {
  comm->gpuCftSupport = 0;
  ExpectRejectedWithoutLeak(false, "not all ranks in the communicator support CFT");
}

TEST_F(DevCommCreateFailureTest, CftUnsupported_RearchJobPath_ReleasesCopy) {
  comm->gpuCftSupport = 0;
  ExpectRejectedWithoutLeak(true, "not all ranks in the communicator support CFT");
}

TEST_F(DevCommCreateFailureTest, MultimemWithoutNvls_TaskPath_ReleasesCopy) {
  comm->gpuCftSupport = 1;
  comm->nvlsSupport = 0;
  ExpectRejectedWithoutLeak(false, "NVLS is disabled or unsupported");
}

TEST_F(DevCommCreateFailureTest, MultimemWithoutNvls_RearchJobPath_ReleasesCopy) {
  comm->gpuCftSupport = 1;
  comm->nvlsSupport = 0;
  ExpectRejectedWithoutLeak(true, "NVLS is disabled or unsupported");
}

// RCCL's devrGinContextsTotal (the max over every active backend) is gone: since
// upstream d02f9daa690 ncclDevrCommCreateInternal sizes the per-context resource
// regions after ncclGinDevCommSetup, from outDevComm->ginContextCount, which setup
// sets for the one backend it selected via ncclGinContextCount (gin/gin_host.h).
// Upstream 37af9bbbf1e later took the signal count from setup as well.

TEST(GinContextCount, RoundsUpToConnectionCount) {
  EXPECT_EQ(ncclGinContextCount(/*nGinContextsRequested=*/8, /*ginCommCount=*/3), 9);
  EXPECT_EQ(ncclGinContextCount(6, 3), 6);
}

// AICOMRCCL-3181: a 0 request with an active backend must size the per-context
// regions to one context per connection, so 0 is promoted to 1 before rounding.
TEST(GinContextCount, ZeroRequest_PromotedToConnectionCount) {
  EXPECT_EQ(ncclGinContextCount(0, 3), 3);
  EXPECT_EQ(ncclGinContextCount(-1, 3), 3);
}


// ---------------------------------------------------------------------------
// ncclDevrCommCreateInternal is where a queued create is actually carried out.
// This suite covers its GIN request validation, which runs before any resource
// is touched and rejects combinations the communicator cannot serve, and the
// resource-window sizing that follows it, up to the cuMemCreate call. A devcomm
// that asks for no resources has no window to create, so its build completes.
//
// The rest of the devcomm build is covered only where a late-stage failure must
// unwind it (the LateStageFailure* tests) and by the capture-mode test, which
// reaches ncclGinDevCommSetup and stops there.

class DevrCommCreateInternalTest : public NcclVersionCompatTest {
protected:
  std::unique_ptr<ncclComm> commStorage;
  std::unique_ptr<ncclSharedResources> sharedResStorage;
  ncclComm* comm = nullptr;
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  ncclDevComm outDevComm{};
  size_t memSegmentSizes[2] = {8192, 8192};
  hipMemGenericAllocationHandle_t memHandles[2] = {reinterpret_cast<hipMemGenericAllocationHandle_t>(0x55),
                                                   reinterpret_cast<hipMemGenericAllocationHandle_t>(0x56)};
  ncclDevrMemory mems[2] = {};
  int lsaRank0 = 0;  // the one-rank LSA domain's rank list

  void SetUp() override {
    DevRuntimeMicroTest::SetUp();
    // 2.31 takes the device-code version and resolves the compat record itself,
    // ahead of the GIN gate these tests target. The records this binary links
    // are the empty ones from the fakes, which serve no version at all, so open
    // one wide enough to cover the version Create() asks for -- otherwise every
    // case below fails on the version check instead of the gate.
    NcclVersionCompatTest::SetUp();
    ncclDevCommCompat_v22902.minVersion = 0;
    ncclDevCommCompat_v22902.maxVersion = NCCL_VERSION_CODE;

    commStorage = std::make_unique<ncclComm>();  // value-initialised: POD members zeroed
    sharedResStorage = std::make_unique<ncclSharedResources>();
    comm = commStorage.get();
    comm->sharedRes = sharedResStorage.get();
    comm->nRanks = 1;
    comm->devrState.lsaDomainSize = comm->devrState.lsaTeamSize = 1;
    // ncclDevrInitOnce (skipped here) also fills the domain rank list; 2.32.6's resource window build reads it
    // (symLsaPeerDelta4GInitOnce indexes the world-rank table by it).
    comm->devrState.lsaDomainRankList = comm->devrState.lsaTeamRankList = &lsaRank0;
    // This fixture skips ncclDevrInitOnce, which sets cftSize/cftMcSize from
    // computeCftSizes. That helper returns at least 1, so production does
    // not pass 0 to idivRcp32. A value-initialized comm would.
    comm->devrState.cftSize = 1;
    comm->devrState.cftMcSize = 1;
    // granularity 1 keeps the signal-region size assertions exact: alignUp
    // would otherwise round the window up to a page.
    comm->devrState.granularity = 1;
  }

  void TearDown() override {
    comm->devrState.memHead = nullptr;
    for (ncclDevrMemory& mem : mems) free(mem.ginSegmentInfos);
    while (comm->devrState.teamHead != nullptr) {
      ncclDevrTeam* next = comm->devrState.teamHead->next;
      free(comm->devrState.teamHead);
      comm->devrState.teamHead = next;
    }
    NcclVersionCompatTest::TearDown();
  }

  ncclResult_t Create() {
    return ncclDevrCommCreateInternal(comm, &reqs, &outDevComm, /*isInternal=*/false,
                                      /*deviceCodeVersion=*/NCCL_VERSION_CODE);
  }

  // Puts mems on memHead as GIN-capable memories obtained before GIN was enabled.
  void LinkPreGinMemories() {
    for (int m = 0; m < 2; m++) {
      mems[m].primaryAddr = reinterpret_cast<void*>(0x100000 * (m + 1));
      mems[m].size = memSegmentSizes[m];
      mems[m].numSegments = 1;
      mems[m].maxGlobalNumSegments = 1;
      mems[m].segmentSizes = &memSegmentSizes[m];
      mems[m].memHandles = &memHandles[m];
    }
    mems[0].next = &mems[1];
    comm->devrState.memHead = &mems[0];
  }
};

// Branch: asking for GIN resources without asking for GIN itself is a
// contradiction, caught before anything is allocated.
TEST_F(DevrCommCreateInternalTest, GinResourcesWithoutGinConnection_ReturnsInvalidArgument) {
  reqs.ginSignalCount = 1;
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_NONE;

  EXPECT_EQ(Create(), ncclInvalidArgument);
}

// Branch: GIN requested on a communicator where some rank cannot provide it.
TEST_F(DevrCommCreateInternalTest, GinRequestedWithoutGlobalSupport_ReturnsInvalidArgument) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_NONE;

  EXPECT_EQ(Create(), ncclInvalidArgument);
}

// Branch: a full mesh requested where only rail connectivity exists. This is
// the narrower of the two support checks -- the communicator does support GIN,
// just not this topology.
TEST_F(DevrCommCreateInternalTest, FullGinRequestedOnRailOnlyComm_ReturnsInvalidArgument) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;

  EXPECT_EQ(Create(), ncclInvalidArgument);
}

// Branch: the deprecated ginForceEnable is equivalent to asking for a full
// connection, so it fails the same support check rather than being ignored.
TEST_F(DevrCommCreateInternalTest, GinForceEnable_BehavesAsFullConnection) {
  reqs.ginForceEnable = true;
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_NONE;  // overridden by the flag
  comm->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;

  EXPECT_EQ(Create(), ncclInvalidArgument);
}

// Branch: a create that fails after ncclGinDevCommSetup succeeded releases the GIN
// contexts exactly once, passing the devComm setup filled in, then clears its
// GIN fields so ncclDevCommDestroy does not free them again.
TEST_F(DevrCommCreateInternalTest, LateStageFailureFreesGinDevComm) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;

  ScopedHook streamCreate(g_hipStreamCreateWithFlags,
                          [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
  ScopedHook ginFree(g_devrGinDevCommFree,
                     [](struct ncclComm*, struct ncclDevComm const* dc) {
                       EXPECT_EQ(dc->ginHandles[0], reinterpret_cast<void*>(0xACE));
                       return ncclSuccess;
                     });

  EXPECT_NE(Create(), ncclSuccess);
  EXPECT_EQ(ginFree.calls, 1);
  EXPECT_EQ(outDevComm.ginContextCount, 0u);
  EXPECT_EQ(outDevComm.ginHandles[0], nullptr);
}

// Control: without GIN, setup never runs and the same failure must not free.
TEST_F(DevrCommCreateInternalTest, LateStageFailureWithoutGinDoesNotFree) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_NONE;

  ScopedHook streamCreate(g_hipStreamCreateWithFlags,
                          [](hipStream_t*, unsigned int) { return hipErrorInvalidValue; });
  ScopedHook ginFree(g_devrGinDevCommFree,
                     [](struct ncclComm*, struct ncclDevComm const*) { return ncclSuccess; });

  EXPECT_NE(Create(), ncclSuccess);
  EXPECT_EQ(streamCreate.calls, 1);
  EXPECT_EQ(ginFree.calls, 0);
}

// Branch: a setup that records contexts and then fails must not free; the guard
// is setup success, not ginContextCount.
TEST_F(DevrCommCreateInternalTest, GinSetupFailsAfterRecordingContexts_DoesNotFree) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;

  ScopedHook ginSetup(g_devrGinDevCommSetup,
                      [](struct ncclComm*, struct ncclDevCommRequirements const*, struct ncclDevResourceRequirements*,
                         struct ncclGinBarrierReq const*, int, struct ncclDevComm* devComm, uint32_t,
                         struct ncclDevCommCompat const*) {
                        devComm->ginContextCount = 1;
                        devComm->ginHandles[0] = reinterpret_cast<void*>(0xACE);
                        return ncclSystemError;
                      });
  ScopedHook ginFree(g_devrGinDevCommFree,
                     [](struct ncclComm*, struct ncclDevComm const*) { return ncclSuccess; });

  EXPECT_NE(Create(), ncclSuccess);
  EXPECT_EQ(ginFree.calls, 0);
}

// ginSignalCount stays at its initializer value of 0. The barrier fakes also
// zero their ginSignalCount, so ginSignalTotal stays 0 and the signal-region
// sizing is not taken. Setup fails before the resource window is created.
TEST_F(DevrCommCreateInternalTest, GinSetupFails_RestoresStreamCaptureMode) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;

  hipStreamCaptureMode threadMode = hipStreamCaptureModeGlobal;
  hipStreamCaptureMode requested = hipStreamCaptureModeGlobal;
  bool sawRequest = false;
  ScopedHook exchange(g_hipThreadExchangeStreamCaptureMode, [&](hipStreamCaptureMode* mode) {
    if (mode == nullptr) return hipErrorInvalidValue;
    if (!sawRequest) {
      requested = *mode;
      sawRequest = true;
    }
    hipStreamCaptureMode previous = threadMode;
    threadMode = *mode;
    *mode = previous;
    return hipSuccess;
  });
  ScopedHook ginSetup(g_devrGinDevCommSetup,
                      [](struct ncclComm*, struct ncclDevCommRequirements const*, struct ncclDevResourceRequirements*,
                         struct ncclGinBarrierReq const*, int, struct ncclDevComm*, uint32_t,
                         struct ncclDevCommCompat const*) { return ncclInternalError; });

  EXPECT_EQ(Create(), ncclInternalError);
  EXPECT_EQ(ginSetup.calls, 1);
  EXPECT_TRUE(sawRequest);
  EXPECT_EQ(requested, hipStreamCaptureModeRelaxed);
  EXPECT_EQ(threadMode, hipStreamCaptureModeGlobal);
}

// Branch: the same requirements with the flag clear request nothing, so they
// pass the gate that GinForceEnable_BehavesAsFullConnection fails.
TEST_F(DevrCommCreateInternalTest, GinForceEnableClear_PassesGate) {
  reqs.ginForceEnable = false;
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_NONE;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;

  EXPECT_EQ(Create(), ncclSuccess);
}

// Integration point: the resource-window allocation must use the context and
// signal counts ncclGinDevCommSetup reports for its selected backend (2.32.6;
// before, RCCL's devrGinContextsTotal took the max over every backend), not the
// request. Stop at cuMemCreate after recording its requested size to avoid
// constructing the unrelated symmetric-memory window.
TEST_F(DevrCommCreateInternalTest, GinSignalRegions_UseSetupsRoundedContextCount) {
  std::memset(allocTracker, 0, sizeof(allocationTracker) * MAX_ALLOC_TRACK_NGPU);
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  // 4 discriminates: the selected backend (3 connections) rounds it to 6.
  reqs.ginContextCount = 4;
  reqs.ginSignalCount = 1;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  // Setup re-sizes NCCL's barriers for the selected backend (37af9bbbf1e), so its signal count differs too.
  ScopedHook ginSetup(g_devrGinDevCommSetup,
                      [](ncclComm*, ncclDevCommRequirements const* r, ncclDevResourceRequirements*,
                         ncclGinBarrierReq const*, int, ncclDevComm* devComm, uint32_t, ncclDevCommCompat const*) {
                        devComm->ginContextCount = ncclGinContextCount(r->ginContextCount, /*ginCommCount=*/3);
                        devComm->ginSignalCount = 2;
                        return ncclSuccess;
                      });

  size_t allocationSize = 0;
  ScopedHook create(g_hipMemCreate,
                    [&](hipMemGenericAllocationHandle_t*, size_t size, const hipMemAllocationProp*,
                        unsigned long long) {
                      allocationSize = size;
                      return hipErrorInvalidValue;
                    });

  EXPECT_NE(Create(), ncclSuccess);
  EXPECT_EQ(ginSetup.calls, 1);
  EXPECT_EQ(create.calls, 1);
  // ROUNDUP(4, 3) = 6 contexts; shadow and Anvil regions each use 6 * 2 * 8 bytes.
  EXPECT_EQ(allocationSize, 192u);
  // A failed cuMemCreate is never counted.
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAlloc, 0u);
}

// A 0 request: both regions are sized for the context count setup reports, not for the request. The fake setup
// promotes 0 to one context per connection itself, so whether the real ncclGinDevCommSetup does is not covered.
TEST_F(DevrCommCreateInternalTest, GinSignalRegions_ZeroContextRequest_SizedForPromotedCount) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  reqs.ginContextCount = 0;
  reqs.ginSignalCount = 1;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  ScopedHook ginSetup(g_devrGinDevCommSetup,
                      [](ncclComm*, ncclDevCommRequirements const* r, ncclDevResourceRequirements*,
                         ncclGinBarrierReq const*, int, ncclDevComm* devComm, uint32_t, ncclDevCommCompat const*) {
                        devComm->ginContextCount = ncclGinContextCount(r->ginContextCount, /*ginCommCount=*/3);
                        devComm->ginSignalCount = r->ginSignalCount;
                        return ncclSuccess;
                      });
  size_t allocationSize = 0;
  ScopedHook create(g_hipMemCreate, [&](hipMemGenericAllocationHandle_t*, size_t size, const hipMemAllocationProp*,
                                        unsigned long long) {
    allocationSize = size;
    return hipErrorInvalidValue;
  });

  EXPECT_NE(Create(), ncclSuccess);
  EXPECT_EQ(ginSetup.calls, 1);
  EXPECT_EQ(create.calls, 1);
  // ncclGinContextCount(0, 3) = 3 contexts; shadow and Anvil regions each use 3 * 1 * 8 bytes.
  EXPECT_EQ(allocationSize, 48u);
}

// The resource window is counted once cuMemCreate succeeds, and a failure before its
// registration takes ownership releases both the handle and the count.
TEST_F(DevrCommCreateInternalTest, ResourceWindow_CountedAtCreateAndReleasedWhenObtainFails) {
  std::memset(allocTracker, 0, sizeof(allocationTracker) * MAX_ALLOC_TRACK_NGPU);
  ncclDevResourceRequirements res{};
  res.bufferSize = 4096;
  reqs.resourceRequirementsList = &res;

  const auto kHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
  size_t createdSize = 0;
  ScopedHook create(g_hipMemCreate, [&](hipMemGenericAllocationHandle_t* handle, size_t size,
                                        const hipMemAllocationProp*, unsigned long long) {
    *handle = kHandle;
    createdSize = size;
    return hipSuccess;
  });
  // symMemoryObtain's segment-info exchange is the first gather after the create.
  auto gatherBeforeCreate = g_devrBootstrapAllGather;
  uint64_t countedAtObtain = 0;
  ScopedHook gather(g_devrBootstrapAllGather, [&](void* state, void* data, int size) {
    if (createdSize == 0) return gatherBeforeCreate(state, data, size);
    countedAtObtain = allocTracker[comm->cudaDev].totalAllocSize;
    return ncclSystemError;
  });
  int releases = 0;
  ScopedHook release(g_hipMemRelease, [&](hipMemGenericAllocationHandle_t handle) {
    if (handle == kHandle) releases++;
    return hipSuccess;
  });

  EXPECT_EQ(Create(), ncclSystemError);
  EXPECT_EQ(create.calls, 1);
  ASSERT_GT(createdSize, 0u);
  EXPECT_EQ(countedAtObtain, createdSize);
  EXPECT_EQ(releases, 1);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAlloc, 0u);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAllocSize, 0u);
}

// Once its registration owns the handle, the resource window's count comes back when the
// registration is dropped: here the window's shadow allocation fails right after the obtain.
TEST_F(DevrCommCreateInternalTest, ResourceWindow_ReleasedWithItsRegistrationWhenWindowCreateFails) {
  std::memset(allocTracker, 0, sizeof(allocationTracker) * MAX_ALLOC_TRACK_NGPU);
  ncclDevResourceRequirements res{};
  res.bufferSize = 4096;
  reqs.resourceRequirementsList = &res;
  comm->devrState.bigSize = 1 << 20;  // room in the big space for symMemoryObtain

  const auto kHandle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
  size_t createdSize = 0;
  ScopedHook create(g_hipMemCreate, [&](hipMemGenericAllocationHandle_t* handle, size_t size,
                                        const hipMemAllocationProp*, unsigned long long) {
    *handle = kHandle;
    createdSize = size;
    return hipSuccess;
  });
  auto allocBeforeCreate = g_devrShadowPoolAlloc;
  uint64_t countedAtWindowCreate = 0;
  ScopedHook shadowAlloc(g_devrShadowPoolAlloc,
                         [&](ncclShadowPool* pool, size_t size, void** dev, void** host, hipStream_t stream) {
                           if (createdSize == 0) return allocBeforeCreate(pool, size, dev, host, stream);
                           countedAtWindowCreate = allocTracker[comm->cudaDev].totalAllocSize;
                           return ncclSystemError;
                         });
  int releases = 0;
  ScopedHook release(g_hipMemRelease, [&](hipMemGenericAllocationHandle_t handle) {
    if (handle == kHandle) releases++;
    return hipSuccess;
  });

  EXPECT_EQ(Create(), ncclSystemError);
  ASSERT_GT(createdSize, 0u);
  EXPECT_EQ(countedAtWindowCreate, createdSize);
  EXPECT_EQ(releases, 1);
  EXPECT_EQ(comm->devrState.memHead, nullptr);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAlloc, 0u);
  EXPECT_EQ(allocTracker[comm->cudaDev].totalAllocSize, 0u);
}

// Branch: GIN connect fails. GIN must stay unlatched so the next create
// reconnects; a latched retry would skip connect and reach ncclGinDevCommSetup
// with ginCommCount still 0 (AICOMRCCL-2879).
TEST_F(DevrCommCreateInternalTest, GinConnectFails_RetryConnectsAgain) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  ScopedHook connect(g_devrGinConnectOnce, [](ncclComm*) { return ncclSystemError; });

  EXPECT_EQ(Create(), ncclSystemError);
  ASSERT_FALSE(comm->devrState.ginEnabled);

  EXPECT_EQ(Create(), ncclSystemError);
  EXPECT_EQ(connect.calls, 2);
  EXPECT_FALSE(comm->devrState.ginEnabled);
}

// Register fails after connect: activation rolls back, so the retry registers again.
TEST_F(DevrCommCreateInternalTest, GinRegisterFailsAfterConnect_RollsBackActivation) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  LinkPreGinMemories();

  void* const goodHostWin = reinterpret_cast<void*>(0xa1);
  int goodRegistrations = 0;
  int goodDeregistrations = 0;
  ScopedHook connect(g_devrGinConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrGinRegister, [&](ncclComm*, void* addr, size_t, void* hostWins[], ncclGinWindow_t[], uint32_t[],
                                        int, bool, int) {
    // Registration only runs once connect has latched GIN.
    EXPECT_TRUE(comm->devrState.ginEnabled);
    if (addr != mems[0].primaryAddr) return ncclSystemError;
    hostWins[0] = goodHostWin;
    goodRegistrations++;
    return ncclSuccess;
  });
  ScopedHook dereg(g_devrGinDeregister, [&](ncclComm*, void* hostWins[], uint32_t const[]) {
    if (hostWins[0] == goodHostWin) goodDeregistrations++;
    return ncclSuccess;
  });

  EXPECT_EQ(Create(), ncclSystemError);
  ASSERT_FALSE(comm->devrState.ginEnabled);
  EXPECT_EQ(goodRegistrations, 1);
  EXPECT_EQ(goodDeregistrations, 1);
  EXPECT_EQ(mems[0].ginSegmentInfos, nullptr);
  EXPECT_EQ(mems[0].ginHostWins[0], nullptr);
  EXPECT_EQ(mems[1].ginSegmentInfos, nullptr);

  EXPECT_EQ(Create(), ncclSystemError);
  EXPECT_EQ(connect.calls, 2);
  EXPECT_EQ(goodRegistrations, 2);
  EXPECT_EQ(goodDeregistrations, 2);
  EXPECT_FALSE(comm->devrState.ginEnabled);
}

// Stream creation fails after every memory registered: activation still rolls back.
TEST_F(DevrCommCreateInternalTest, StreamCreateFailsAfterGinRegister_RollsBackActivation) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm->ginState.numActiveBackends = 1;
  comm->ginState.backends[0].ginCommCount = 1;
  LinkPreGinMemories();

  int registrations = 0;
  int deregistrations = 0;
  ScopedHook connect(g_devrGinConnectOnce, [](ncclComm*) { return ncclSuccess; });
  ScopedHook reg(g_devrGinRegister, [&](ncclComm*, void* addr, size_t, void* hostWins[], ncclGinWindow_t[], uint32_t[],
                                        int, bool, int) {
    hostWins[0] = addr;
    registrations++;
    return ncclSuccess;
  });
  ScopedHook dereg(g_devrGinDeregister, [&](ncclComm*, void* hostWins[], uint32_t const[]) {
    if (hostWins[0] == mems[0].primaryAddr || hostWins[0] == mems[1].primaryAddr) deregistrations++;
    return ncclSuccess;
  });
  ScopedHook stream(g_hipStreamCreateWithFlags, [](hipStream_t*, unsigned) { return hipErrorInvalidValue; });

  EXPECT_NE(Create(), ncclSuccess);
  EXPECT_EQ(stream.calls, 1);
  EXPECT_EQ(registrations, 2);
  EXPECT_EQ(deregistrations, 2);
  EXPECT_FALSE(comm->devrState.ginEnabled);
  for (ncclDevrMemory& mem : mems) {
    EXPECT_EQ(mem.ginSegmentInfos, nullptr);
    EXPECT_EQ(mem.ginHostWins[0], nullptr);
  }
}

// Branch: a GIN request rejected after the support checks but before connect
// leaves GIN unlatched, so a later valid create still connects.
TEST_F(DevrCommCreateInternalTest, WorldGinBarrierOnRail_RejectedWithoutLatchingGin) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
  reqs.worldGinBarrierCount = 1;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  ScopedHook connect(g_devrGinConnectOnce, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(Create(), ncclInvalidArgument);
  EXPECT_EQ(connect.calls, 0);
  EXPECT_FALSE(comm->devrState.ginEnabled);
}

// Branch: GIN already enabled on the comm by an earlier devComm. A devComm
// that requests no GIN connection must not get GIN dev-comm setup (AICOMRCCL-3230).
TEST_F(DevrCommCreateInternalTest, NoGinRequestedOnGinEnabledComm_SkipsGinDevCommSetup) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_NONE;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm->devrState.ginEnabled = true;
  ScopedHook setup(g_devrGinDevCommSetup,
                   [](ncclComm*, ncclDevCommRequirements const*, ncclDevResourceRequirements*, ncclGinBarrierReq const*,
                      int, ncclDevComm*, uint32_t, ncclDevCommCompat const*) { return ncclSuccess; });

  EXPECT_EQ(Create(), ncclSuccess);
  EXPECT_EQ(setup.calls, 0);
}

// NCCL's four GIN barrier pools reach ncclGinDevCommSetup with their own requirement node, team and count.
// A custom stride of 2 on rank 2 of 4 makes the world {4,2,1}, dense {2,1,2} and rail {2,1,4} teams all differ.
TEST_F(DevrCommCreateInternalTest, GinDevCommSetup_GetsEachBarrierPoolWithItsTeamAndCount) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
  reqs.ginCustomStride = 2;
  reqs.barrierCount = 3;
  reqs.railGinBarrierCount = 5;
  reqs.worldGinBarrierCount = 7;
  comm->nRanks = 4;
  comm->rank = 2;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm->devrState.ginEnabled = true;  // already connected: go straight to setup
  const ncclTeam_t kRail{2, 1, 4};
  ScopedHook rail(g_ncclTeamRail, [&](ncclComm_t) { return kRail; });
  std::vector<ncclGinBarrierReq> seen;
  std::vector<ncclDevResourceRequirements*> nodes;
  ScopedHook setup(g_devrGinDevCommSetup,
                   [&](ncclComm*, ncclDevCommRequirements const*, ncclDevResourceRequirements* resReqs,
                       ncclGinBarrierReq const* barrierReqs, int nBarrierReqs, ncclDevComm*, uint32_t,
                       ncclDevCommCompat const*) {
                     seen.assign(barrierReqs, barrierReqs + nBarrierReqs);
                     for (ncclDevResourceRequirements* rr = resReqs; rr != nullptr; rr = rr->next) {
                       nodes.push_back(rr);
                     }
                     return ncclInternalError;
                   });

  EXPECT_EQ(Create(), ncclInternalError);

  // The list runs world, rail, LSA, hybrid dense, hybrid rail, hybrid LSA.
  ASSERT_EQ(nodes.size(), 6u);
  ASSERT_EQ(seen.size(), 4u);
  const ncclTeam_t world{4, 2, 1};
  const ncclTeam_t dense{2, 1, 2};
  const struct {
    ncclDevResourceRequirements* node;
    ncclTeam_t team;
    int nBarriers;
  } expected[] = {{nodes[4], kRail, 3}, {nodes[3], dense, 3}, {nodes[1], kRail, 5}, {nodes[0], world, 7}};
  for (int i = 0; i < 4; i++) {
    SCOPED_TRACE(i);
    EXPECT_EQ(seen[i].req, expected[i].node);
    EXPECT_EQ(seen[i].team.nRanks, expected[i].team.nRanks);
    EXPECT_EQ(seen[i].team.rank, expected[i].team.rank);
    EXPECT_EQ(seen[i].team.stride, expected[i].team.stride);
    EXPECT_EQ(seen[i].nBarriers, expected[i].nBarriers);
  }
}

// A rail-connected devComm has no dense GIN barrier, so that pool reaches setup with zero barriers.
TEST_F(DevrCommCreateInternalTest, GinDevCommSetup_RailConnection_PassesNoDenseBarriers) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
  reqs.barrierCount = 3;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  comm->devrState.ginEnabled = true;
  std::vector<ncclGinBarrierReq> seen;
  ScopedHook setup(g_devrGinDevCommSetup,
                   [&](ncclComm*, ncclDevCommRequirements const*, ncclDevResourceRequirements*,
                       ncclGinBarrierReq const* barrierReqs, int nBarrierReqs, ncclDevComm*, uint32_t,
                       ncclDevCommCompat const*) {
                     seen.assign(barrierReqs, barrierReqs + nBarrierReqs);
                     return ncclInternalError;
                   });

  EXPECT_EQ(Create(), ncclInternalError);

  ASSERT_EQ(seen.size(), 4u);
  EXPECT_EQ(seen[0].nBarriers, 3);
  EXPECT_EQ(seen[1].nBarriers, 0);
}


// ---------------------------------------------------------------------------
// JIT-compiled device code, devComm side: ncclDevrCommCreateInternal picks the
// compat record from deviceCodeVersion, so a devComm for runtime-version
// device code is written in the runtime layout and not down-converted, while
// one for older AOT device code still is.

class DevrCommCreateInternalJitTest : public DevrCommCreateInternalTest {
protected:
  struct NewToOldCall {
    void* dst;
    uint32_t srcVersion;
  };
  static std::vector<NewToOldCall>& NewToOldCalls() {
    static std::vector<NewToOldCall> calls;
    return calls;
  }

  void SetUp() override {
    DevrCommCreateInternalTest::SetUp();
    NewToOldCalls().clear();
    // As under JIT: reqs carry the caller's compile-time version, so any use of
    // reqs.version in place of deviceCodeVersion shows up below.
    reqs.version = kJitFieldVersion;
    // The compile-time version gets a record with a down-converter; the runtime
    // version gets one without, as the current version's record has in production.
    ncclDevCommCompat_v22902 = ncclDevCommCompat{};
    ncclDevCommCompat_v22902.minVersion = 0;
    ncclDevCommCompat_v22902.maxVersion = kJitFieldVersion;
    ncclDevCommCompat_v22902.devCommCopyNewToOld = [](ncclComm_t, void* oldDevComm, ncclDevComm const* newDevComm) {
      NewToOldCalls().push_back({oldDevComm, newDevComm->version});
      return ncclSuccess;
    };
    ncclDevCommCompat_v22907 = ncclDevCommCompat{};
    ncclDevCommCompat_v22907.minVersion = kJitFieldVersion + 1;
    ncclDevCommCompat_v22907.maxVersion = NCCL_VERSION_CODE;
  }

  ncclResult_t CreateFor(uint32_t deviceCodeVersion) {
    return ncclDevrCommCreateInternal(comm, &reqs, &outDevComm, /*isInternal=*/false, deviceCodeVersion);
  }
};

// Runtime-version device code reads the runtime layout, so the devComm is
// written straight into the caller's (runtime-sized) buffer and stamped with
// the runtime version.
TEST_F(DevrCommCreateInternalJitTest, RuntimeDeviceCodeVersion_WritesRuntimeLayoutWithoutDownConversion) {
  ASSERT_EQ(CreateFor(NCCL_VERSION_CODE), ncclSuccess);

  EXPECT_TRUE(NewToOldCalls().empty());
  EXPECT_EQ(outDevComm.magic, static_cast<uint32_t>(NCCL_API_MAGIC));
  EXPECT_EQ(outDevComm.version, static_cast<uint32_t>(NCCL_VERSION_CODE));
}

// Contrast: older AOT device code is down-converted through its own record,
// and the caller's buffer is only ever written by that converter.
TEST_F(DevrCommCreateInternalJitTest, CompileTimeDeviceCodeVersion_DownConvertsThroughItsRecord) {
  ASSERT_EQ(CreateFor(kJitFieldVersion), ncclSuccess);

  ASSERT_EQ(NewToOldCalls().size(), 1u);
  EXPECT_EQ(NewToOldCalls()[0].dst, static_cast<void*>(&outDevComm));
  EXPECT_EQ(NewToOldCalls()[0].srcVersion, kJitFieldVersion);
  EXPECT_EQ(outDevComm.magic, 0u);  // the runtime layout never landed in the caller's buffer
}

// Branch: a deviceCodeVersion no record serves is refused before the caller's
// devComm is touched.
TEST_F(DevrCommCreateInternalJitTest, UnservedDeviceCodeVersion_ReturnsErrorBeforeWritingDevComm) {
  ncclDevCommCompat_v22907 = ncclDevCommCompat{};  // nothing serves the runtime version
  memset(&outDevComm, 0xAB, sizeof(outDevComm));
  ncclDevComm untouched;
  memcpy(&untouched, &outDevComm, sizeof(untouched));

  EXPECT_NE(CreateFor(NCCL_VERSION_CODE), ncclSuccess);
  EXPECT_EQ(memcmp(&outDevComm, &untouched, sizeof(untouched)), 0);
}

// GIN picks the device-side ABI of its backend from the device code's version,
// so that version, not the caller's compile-time one, has to reach it.
TEST_F(DevrCommCreateInternalJitTest, DeviceCodeVersion_ReachesGinDevCommSetup) {
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  comm->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm->devrState.ginEnabled = true;  // already connected: go straight to setup
  std::vector<uint32_t> seen;
  std::vector<ncclDevCommCompat const*> seenCompat;
  ScopedHook setup(g_devrGinDevCommSetup,
                   [&](ncclComm*, ncclDevCommRequirements const*, ncclDevResourceRequirements*,
                       ncclGinBarrierReq const*, int, ncclDevComm*, uint32_t deviceCodeVersion,
                       ncclDevCommCompat const* devCompat) {
                     seen.push_back(deviceCodeVersion);
                     seenCompat.push_back(devCompat);
                     return ncclInternalError;  // stop here; nothing below depends on the version
                   });

  EXPECT_EQ(CreateFor(NCCL_VERSION_CODE), ncclInternalError);
  EXPECT_EQ(CreateFor(kJitFieldVersion), ncclInternalError);

  EXPECT_EQ(seen, (std::vector<uint32_t>{static_cast<uint32_t>(NCCL_VERSION_CODE), kJitFieldVersion}));
  // Setup sizes NCCL's GIN barriers with the record that serves the device code's version.
  EXPECT_EQ(seenCompat, (std::vector<ncclDevCommCompat const*>{&ncclDevCommCompat_v22907, &ncclDevCommCompat_v22902}));
}


// ---------------------------------------------------------------------------
// ncclDevCommCopyLsaData copies the LSA-shared span of a devcomm between two
// ranks' copies: everything from `rank` up to but excluding `railGinBarrier`.

TEST(DevCommCopyLsaData, CopiesTheLsaSpanOnly) {
  ncclDevComm src{}, dst{};
  src.rank = 3;
  src.nRanks = 8;
  src.lsaRank = 1;
  src.lsaSize = 4;
  // Outside the copied span: must survive untouched.
  src.railGinBarrier.signal0 = 111;
  dst.railGinBarrier.signal0 = 222;

  ncclDevCommCopyLsaData(&dst.rank, &src.rank);

  EXPECT_EQ(dst.rank, 3);
  EXPECT_EQ(dst.nRanks, 8);
  EXPECT_EQ(dst.lsaRank, 1);
  EXPECT_EQ(dst.lsaSize, 4);
  EXPECT_EQ(dst.railGinBarrier.signal0, 222);  // past the span, not overwritten
}


// ---------------------------------------------------------------------------
// ncclDevrWindowIsMultiSegment: win && win->memory && maxGlobalNumSegments > 1.
// Each && arm short-circuits, so each needs its own test.

// Branch: win == nullptr.
TEST(DevrWindowPredicates, IsMultiSegment_NullWindow_ReturnsFalse) {
  struct ncclDevrWindow* win{};
  EXPECT_FALSE(ncclDevrWindowIsMultiSegment(win));
}

// Branch: win->memory == nullptr.
TEST(DevrWindowPredicates, IsMultiSegment_NullMemory_ReturnsFalse) {
  struct ncclDevrWindow win{};
  win.memory = nullptr;
  EXPECT_FALSE(ncclDevrWindowIsMultiSegment(&win));
}

// Branch: maxGlobalNumSegments == 1, the boundary of `> 1`.
TEST(DevrWindowPredicates, IsMultiSegment_SingleSegment_ReturnsFalse) {
  struct ncclDevrWindow win{};
  struct ncclDevrMemory memory{};
  memory.maxGlobalNumSegments = 1;
  win.memory = &memory;
  EXPECT_FALSE(ncclDevrWindowIsMultiSegment(&win));
}

// All conditions pass.
TEST(DevrWindowPredicates, IsMultiSegment_MultipleSegments_ReturnsTrue) {
  struct ncclDevrWindow win{};
  struct ncclDevrMemory memory{};
  memory.maxGlobalNumSegments = 2;
  win.memory = &memory;
  EXPECT_TRUE(ncclDevrWindowIsMultiSegment(&win));
}


// ---------------------------------------------------------------------------
// ncclDevrWindowHasSysmemSegment: same shape, ending in globalHasSysmemSegment.

// Branch: win == nullptr.
TEST(DevrWindowPredicates, HasSysmemSegment_NullWindow_ReturnsFalse) {
  struct ncclDevrWindow* win{};
  EXPECT_FALSE(ncclDevrWindowHasSysmemSegment(win));
}

// Branch: win->memory == nullptr.
TEST(DevrWindowPredicates, HasSysmemSegment_NullMemory_ReturnsFalse) {
  struct ncclDevrWindow win{};
  win.memory = nullptr;
  EXPECT_FALSE(ncclDevrWindowHasSysmemSegment(&win));
}

// Branch: no rank has a sysmem segment.
TEST(DevrWindowPredicates, HasSysmemSegment_NoSysmemSegment_ReturnsFalse) {
  struct ncclDevrWindow win{};
  struct ncclDevrMemory memory{};
  memory.globalHasSysmemSegment = false;
  win.memory = &memory;
  EXPECT_FALSE(ncclDevrWindowHasSysmemSegment(&win));
}

// All conditions pass.
TEST(DevrWindowPredicates, HasSysmemSegment_HasSysmemSegment_ReturnsTrue) {
  struct ncclDevrWindow win{};
  struct ncclDevrMemory memory{};
  memory.globalHasSysmemSegment = true;
  win.memory = &memory;
  EXPECT_TRUE(ncclDevrWindowHasSysmemSegment(&win));
}

TEST(DevrGinSignalsPerBarrier, SlotsByVersionBarrierOptionsAndRanks) {
  struct Case {
    const char* name;
    bool v23204;
    ncclGinBarrierOptions_t options;
    int nRanks;
    int goldenSlots;
  };
  const Case cases[] = {
    {"v23204_default_one_rank", true, NCCL_GIN_BARRIER_DEFAULT, 1, 2},
    {"v23204_default_two_ranks", true, NCCL_GIN_BARRIER_DEFAULT, 2, 2},
    {"v23204_default_eight_ranks", true, NCCL_GIN_BARRIER_DEFAULT, 8, 8},
    {"v23204_signal_efficient_one_rank", true, NCCL_GIN_BARRIER_SIGNAL_EFFICIENT, 1, 2},
    {"v23204_signal_efficient_eight_ranks", true, NCCL_GIN_BARRIER_SIGNAL_EFFICIENT, 8, 2},
    {"v22902_default_one_rank", false, NCCL_GIN_BARRIER_DEFAULT, 1, 1},
    {"v22902_signal_efficient_eight_ranks", false, NCCL_GIN_BARRIER_SIGNAL_EFFICIENT, 8, 8},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    struct ncclGinBackendState backend{};
    backend.barrierOptions = c.options;
    int slots = -1;
    ncclResult_t res = c.v23204 ? ncclDevCommGinSignalsPerBarrier_v23204(/*comm=*/nullptr, &backend, c.nRanks, &slots)
                                : ncclDevCommGinSignalsPerBarrier_v22902(/*comm=*/nullptr, &backend, c.nRanks, &slots);
    ASSERT_EQ(res, ncclSuccess);
    EXPECT_EQ(slots, c.goldenSlots);
  }
}
