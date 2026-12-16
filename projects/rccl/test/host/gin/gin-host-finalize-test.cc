/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/gin/gin_host.cc's ncclGinHostFinalize, the
// register / deregister / DevCommSetup walks that must not call through NULLed
// ginComms[] after host finalize, and ncclGinConnectOnce's failure and
// finalized paths (AICOMRCCL-2739).
//
// fakes/dev_runtime_micro_fakes.cc fakes the GIN host entry points for
// dev-runtime-test.cc, so this binary must not link it beside the real
// gin_host.cc. GinFinalizeTest in gin-plugin-init-test.cc covers ncclGinFinalize against a hand-built ginState;
// this suite covers the host half that preserves those records and marks
// backends closed.

#include <gtest/gtest.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "nccl.h"
#include "comm.h"
#include "nccl_gin.h"
#include "gin/gin_host.h"
#include "debug.h"

// Lean seams for this binary only -- do not pull fakes/nccl_fakes.cc (its
// std::function seams keep large unrelated graphs live against --gc-sections).
uint32_t ncclDebugLevelMask = 0;
uint64_t ncclDebugMask = 0;
FILE* ncclDebugFile = nullptr;
thread_local int ncclDebugNoWarn = 0;
char ncclLastError[1024] = {};

void ncclDebugLog(ncclDebugLogLevel, unsigned long, const char*, int, const char* fmt, ...) {
  if (!fmt) return;
  std::va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
}

static int64_t g_loadParam(const char*, int64_t deftVal) { return deftVal; }

#include "fakes/param_redirect.h"

#include GIN_HOST_CC_PATH

// Link seams for ncclGinConnectOnce / ncclGinDevCommSetup. The count AllGather
// reports usable NICs for peer ranks; the handle AllGather stays a no-op.
static int g_localGinDevCount = 2;
static int g_allGatherNRanks = 1;
static int g_peerGinCommCount = 2;
static int g_lastSentGinCommCount = -1;

int64_t ncclParamGinType() { return NCCL_GIN_TYPE_NONE; }
bool ncclTopoCrossNicIsAuto() { return false; }

ncclResult_t ncclTopoGetLocalGinDevs(struct ncclComm*, int* localGinDevs, int* localGinCount) {
  for (int i = 0; i < g_localGinDevCount; i++) localGinDevs[i] = i;
  *localGinCount = g_localGinDevCount;
  return ncclSuccess;
}

// Counted so a test can check that a rejected comm ran no collective.
static int g_allGatherCalls = 0;
ncclResult_t bootstrapAllGather(void*, void* allData, int size) {
  g_allGatherCalls++;
  if (size == static_cast<int>(sizeof(int))) {
    int* counts = static_cast<int*>(allData);
    g_lastSentGinCommCount = counts[0];
    for (int r = 1; r < g_allGatherNRanks; r++) counts[r] = g_peerGinCommCount;
  }
  return ncclSuccess;
}

ncclTeam_t ncclTeamWorld(ncclComm_t comm) { return {comm->nRanks, comm->rank, 1}; }
ncclTeam_t ncclTeamRail(ncclComm_t comm) { return {comm->nRanks, comm->rank, 1}; }
int ncclTeamRankToWorld(ncclComm_t, ncclTeam_t team, int rank) { return rank * team.stride; }

void ncclSetThreadName(std::thread&, const char*, ...) {}

void rcclGinProxySetMultiSeg(void*, bool) {}

// ncclGinDevCommSetup sizes NCCL's barrier requirements through src/dev_runtime.cc. These tests pass no
// barrier requirements (nBarrierReqs == 0), so reaching this seam is a bug.
ncclResult_t ncclGinBarrierSizeRequirement(struct ncclComm*, struct ncclGinBackendState const*,
                                           struct ncclDevCommCompat const*, struct ncclGinBarrierReq const*) {
  ADD_FAILURE() << "ncclGinBarrierSizeRequirement reached with no barrier requirements";
  return ncclInternalError;
}

#include "fakes/gin_vtable_fake.h"

namespace {

class GinHostFinalizeTest : public ::testing::Test {
 protected:
  FakeGinVtable fake_;
  ncclGin_t gin_{};
  std::unique_ptr<ncclSharedResources> sharedRes_ = std::make_unique<ncclSharedResources>();
  ncclComm comm_{};
  void* ginInstance_ = reinterpret_cast<void*>(0x1111);
  void* ginComm0_ = reinterpret_cast<void*>(0x2222);
  void* ginComm1_ = reinterpret_cast<void*>(0x2223);
  void* hostWins_[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS] = {};
  ncclGinWindow_t devWins_[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS] = {};
  uint32_t winGens_[NCCL_GIN_MAX_ACTIVE_BACKENDS] = {};

  void SetUp() override {
    FakeGinVtable::setCurrent(&fake_);
    gin_ = fake_.vtable();
    g_localGinDevCount = 2;
    g_allGatherCalls = 0;
    g_allGatherNRanks = 1;
    g_peerGinCommCount = 2;
    g_lastSentGinCommCount = -1;
    // Both are already value-initialized (make_unique, and `ncclComm comm_{}`);
    // do not memset either. ginState embeds std::thread / mutex / atomic, and
    // ncclComm embeds ncclRmaState, which holds a thread, mutex and condvar.
    sharedRes_->owner = &comm_;
    sharedRes_->tpNRanks = 1;
    comm_.sharedRes = sharedRes_.get();
    comm_.rank = 0;
    comm_.nRanks = 1;
    comm_.contiguousRanksPerHost = 1;
    comm_.symmetricSupport = true;
    comm_.globalGinSupport = NCCL_GIN_CONNECTION_FULL;

    struct ncclGinState* ginState = &comm_.ginState;
    ginState->connected = true;
    ginState->supported = true;
    ginState->numActiveBackends = 1;
    struct ncclGinBackendState* backend = &ginState->backends[0];
    backend->ncclGin = &gin_;
    backend->ginInstance = ginInstance_;
    backend->ginType = NCCL_GIN_TYPE_PROXY;
    backend->pluginIndex = 0;
    backend->ginCommCount = 2;
    backend->ginComms[0] = ginComm0_;
    backend->ginComms[1] = ginComm1_;
    backend->closed = false;
    backend->connectGeneration = 1;
    // ConnectOnce calls devices() and rejects ndev <= 0. The plugin-init
    // cases leave ndev at 0, so this fixture sets it.
    fake_.ndev = 1;
    fake_.closedFlag = &backend->closed;
  }

  void TearDown() override { FakeGinVtable::setCurrent(nullptr); }

  struct ncclGinState* ginState() { return &comm_.ginState; }
  struct ncclGinBackendState* backend() { return &ginState()->backends[0]; }

  ncclResult_t registerWindow() {
    std::memset(hostWins_, 0, sizeof(hostWins_));
    return ncclGinRegister(&comm_, reinterpret_cast<void*>(0x1), 8, hostWins_, devWins_, winGens_, 0);
  }
};

TEST_F(GinHostFinalizeTest, PreservesBackendRecordsAndMarksClosed) {
  EXPECT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);

  EXPECT_EQ(fake_.closedColls, (std::vector<void*>{ginComm0_, ginComm1_}));
  EXPECT_EQ(backend()->ginComms[0], nullptr);
  EXPECT_EQ(backend()->ginComms[1], nullptr);
  EXPECT_TRUE(backend()->closed);
  EXPECT_TRUE(ginState()->finalized);

  // ncclGinFinalize reads these; clearing them here was the leak.
  EXPECT_EQ(ginState()->numActiveBackends, 1);
  EXPECT_EQ(backend()->ginInstance, ginInstance_);
  EXPECT_EQ(backend()->ginCommCount, 2);
  EXPECT_FALSE(ginState()->connected);
  EXPECT_FALSE(ginState()->supported);
}

// A failure part-way must never leave NULL ginComms[] with closed still false,
// or register / deregister would call through them.
TEST_F(GinHostFinalizeTest, MarksClosedBeforeClosingAnyHandle) {
  EXPECT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);
  EXPECT_EQ(fake_.closedFlagAtClose, (std::vector<bool>{true, true}));
}

TEST_F(GinHostFinalizeTest, ResetsHostStateButKeepsBackendRecords) {
  struct ncclGinState* gs = ginState();
  auto* devCommsSentinel = reinterpret_cast<struct ncclGinStateDevComm*>(0x4444);
  gs->proxyNthreads = 3;
  gs->proxyThreadsCreated = true;  // no joinable threads: the join loop skips them
  gs->devComms = devCommsSentinel;
  gs->asyncResult = ncclSystemError;
  gs->ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  gs->writePending.store(true);

  EXPECT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);

  EXPECT_EQ(gs->proxyNthreads, 0);
  EXPECT_FALSE(gs->proxyThreadsCreated);
  EXPECT_FALSE(gs->proxyThreadStopSignal.load());
  EXPECT_FALSE(gs->writePending.load());
  EXPECT_EQ(gs->devComms, nullptr);
  EXPECT_EQ(gs->asyncResult, ncclSuccess);
  EXPECT_EQ(gs->ginConnectionType, NCCL_GIN_CONNECTION_NONE);
  EXPECT_TRUE(gs->finalized);
}

// commFree records this result and returns it after ncclGinFinalize and the
// frees, so one failing handle must not leak the others or skip the reset.
TEST_F(GinHostFinalizeTest, CloseCollFailure_ClosesEveryHandleResetsAndReturnsError) {
  fake_.closeCollFailOn = ginComm0_;
  ginState()->proxyNthreads = 2;

  EXPECT_EQ(ncclGinHostFinalize(&comm_), ncclSystemError);

  EXPECT_EQ(fake_.closedColls, (std::vector<void*>{ginComm0_, ginComm1_}));
  EXPECT_EQ(backend()->ginComms[0], nullptr);
  EXPECT_EQ(backend()->ginComms[1], nullptr);
  EXPECT_TRUE(backend()->closed);
  EXPECT_TRUE(ginState()->finalized);
  EXPECT_FALSE(ginState()->connected);
  EXPECT_FALSE(ginState()->supported);
  EXPECT_EQ(ginState()->proxyNthreads, 0);
  EXPECT_EQ(ginState()->numActiveBackends, 1);
  EXPECT_EQ(backend()->ginInstance, ginInstance_);
}

TEST_F(GinHostFinalizeTest, RegisterAndDeregisterSkipClosedBackend) {
  ASSERT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);

  hostWins_[0] = reinterpret_cast<void*>(0x3333);
  EXPECT_EQ(ncclGinRegister(&comm_, reinterpret_cast<void*>(0x1), 8, hostWins_, devWins_, winGens_, 0),
            ncclSuccess);
  EXPECT_EQ(ncclGinDeregister(&comm_, hostWins_, winGens_), ncclSuccess);

  // Register / deregister after host finalize must not call through the NULLed ginComms[].
  EXPECT_EQ(fake_.regMrSymCalls, 0);
  EXPECT_EQ(fake_.deregMrSymCalls, 0);
}

TEST_F(GinHostFinalizeTest, DevCommSetupSkipsClosedBackend) {
  ASSERT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);

  ncclDevCommRequirements reqs{};
  ncclDevComm devComm{};
  EXPECT_EQ(ncclGinDevCommSetup(&comm_, &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0, &devComm,
                                NCCL_VERSION_CODE, /*devCompat=*/nullptr), ncclInternalError);
  EXPECT_EQ(fake_.createContextCalls, 0);
}

// Even if supported were re-armed, a finalized comm must not reconnect:
// ginInstance still points at the comm that ran ncclGinInit, which may be freed.
TEST_F(GinHostFinalizeTest, ConnectOnceAfterFinalizeIsRejectedWithoutListening) {
  ASSERT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);
  ginState()->supported = true;

  EXPECT_EQ(ncclGinConnectOnce(&comm_), ncclInvalidUsage);
  EXPECT_EQ(fake_.listenCalls, 0);
  EXPECT_FALSE(ginState()->connected);
  EXPECT_TRUE(backend()->closed);
}

// The end-to-end shape of the original bug: a window registered before a
// sibling's teardown is never deregistered against a handle it was not
// registered on, and the survivor cannot reconnect underneath it.
TEST_F(GinHostFinalizeTest, WindowFromBeforeFinalize_IsNeverDeregisteredAgainstAnotherHandle) {
  ASSERT_EQ(registerWindow(), ncclSuccess);
  ASSERT_EQ(fake_.regMrSymCalls, 2);
  EXPECT_EQ(winGens_[0], 1u);

  ASSERT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);
  ginState()->supported = true;
  EXPECT_EQ(ncclGinConnectOnce(&comm_), ncclInvalidUsage);

  EXPECT_EQ(ncclGinDeregister(&comm_, hostWins_, winGens_), ncclSuccess);
  EXPECT_EQ(fake_.deregMrSymCalls, 0);
}

// A connect failure part-way closes what was opened, marks the backend closed so
// windows skip it, and a retry repopulates under a new generation.
TEST_F(GinHostFinalizeTest, ConnectOnceFailureThenRetry_ReopensUnderNewGeneration) {
  ginState()->connected = false;
  backend()->ginComms[0] = nullptr;
  backend()->ginComms[1] = nullptr;
  fake_.connectFailOnCall = 2;

  EXPECT_EQ(ncclGinConnectOnce(&comm_), ncclSystemError);
  void* const firstAttemptComm = reinterpret_cast<void*>(0x5000);
  EXPECT_EQ(fake_.closedColls, (std::vector<void*>{firstAttemptComm}));
  EXPECT_EQ(fake_.closeListenCalls, 2);  // the successful pass, then the fail path
  EXPECT_EQ(backend()->ginComms[0], nullptr);
  EXPECT_EQ(backend()->ginComms[1], nullptr);
  EXPECT_TRUE(backend()->closed);
  EXPECT_FALSE(ginState()->connected);
  EXPECT_FALSE(ginState()->finalized);
  EXPECT_EQ(backend()->connectGeneration, 1u);

  EXPECT_EQ(registerWindow(), ncclSuccess);
  EXPECT_EQ(fake_.regMrSymCalls, 0);

  fake_.connectFailOnCall = 0;
  uint32_t abortFlag = 0;
  comm_.abortFlag = &abortFlag;
  ASSERT_EQ(ncclGinConnectOnce(&comm_), ncclSuccess);
  // connect() gets the comm's abort flag so a blocked handshake can be interrupted.
  EXPECT_EQ(fake_.connectAbortFlag, &abortFlag);
  comm_.abortFlag = nullptr;
  EXPECT_TRUE(ginState()->connected);
  EXPECT_FALSE(backend()->closed);
  EXPECT_EQ(backend()->connectGeneration, 2u);
  void* const retryComm0 = backend()->ginComms[0];
  void* const retryComm1 = backend()->ginComms[1];
  EXPECT_NE(retryComm0, nullptr);
  EXPECT_NE(retryComm1, nullptr);

  ASSERT_EQ(registerWindow(), ncclSuccess);
  EXPECT_EQ(winGens_[0], 2u);
  EXPECT_EQ(ncclGinDeregister(&comm_, hostWins_, winGens_), ncclSuccess);
  EXPECT_EQ(fake_.deregColls, (std::vector<void*>{retryComm0, retryComm1}));
}

TEST_F(GinHostFinalizeTest, DeregisterSkipsWindowStampedByAnotherGeneration) {
  ASSERT_EQ(registerWindow(), ncclSuccess);
  backend()->connectGeneration++;

  EXPECT_EQ(ncclGinDeregister(&comm_, hostWins_, winGens_), ncclSuccess);
  EXPECT_EQ(fake_.deregMrSymCalls, 0);
}

// A splitShare child copies the owner's GIN backends, ginInstance included, with
// no connections (ncclGinInitFromParent), then connects its own team through the
// owner's plugin context. Anvil SDMA allgathers on the owner's bootstrap there,
// so a child that does not span the owner's ranks in order is rejected before
// any collective, with or without fabric memory. Other backends keep the develop
// behavior.
class GinHostSplitShareTest : public GinHostFinalizeTest {
 protected:
  std::unique_ptr<ncclComm> child_ = std::make_unique<ncclComm>();
  std::vector<int> childTopParentRanks_;

  void useAnvil() { backend()->ginType = NCCL_GIN_TYPE_ANVIL_SDMA; }

  void makeChild(int ownerNRanks, std::vector<int> topParentRanks) {
    sharedRes_->tpNRanks = ownerNRanks;
    childTopParentRanks_ = std::move(topParentRanks);
    child_->sharedRes = sharedRes_.get();
    child_->rank = 0;
    child_->nRanks = static_cast<int>(childTopParentRanks_.size());
    g_allGatherNRanks = child_->nRanks;
    child_->topParentRanks = childTopParentRanks_.data();
    child_->contiguousRanksPerHost = 1;
    child_->symmetricSupport = true;
    child_->globalGinSupport = NCCL_GIN_CONNECTION_FULL;

    struct ncclGinState* gs = childGinState();
    gs->supported = ginState()->supported;
    gs->numActiveBackends = ginState()->numActiveBackends;
    for (int i = 0; i < gs->numActiveBackends; i++) {
      gs->backends[i] = ginState()->backends[i];
      gs->backends[i].ginCommCount = 0;
      std::memset(gs->backends[i].ginComms, 0, sizeof(gs->backends[i].ginComms));
    }
  }

  struct ncclGinState* childGinState() { return &child_->ginState; }

  void expectRejectedWithoutACollective() {
    EXPECT_EQ(ncclGinConnectOnce(child_.get()), ncclInvalidUsage);
    EXPECT_EQ(g_allGatherCalls, 0);
    EXPECT_EQ(fake_.listenCalls, 0);
    EXPECT_FALSE(childGinState()->connected);
    // The GIN SDMA collectives pick Anvil SDMA by type, so they fall back.
    EXPECT_FALSE(ncclGinTypeActive(child_.get(), NCCL_GIN_TYPE_ANVIL_SDMA));
  }

  // A valid peer count lets the child open connections even when it has multiple ranks.
  void expectConnectsThroughOwnerContext() {
    EXPECT_EQ(ncclGinConnectOnce(child_.get()), ncclSuccess);
    EXPECT_TRUE(childGinState()->connected);
    EXPECT_EQ(childGinState()->backends[0].ginInstance, ginInstance_);
    EXPECT_GT(fake_.listenCalls, 0);
    EXPECT_NE(childGinState()->backends[0].ginComms[0], nullptr);
  }

  void expectOwnerConnectionsUntouched() {
    EXPECT_TRUE(ginState()->connected);
    EXPECT_EQ(backend()->ginComms[0], ginComm0_);
    EXPECT_EQ(backend()->ginComms[1], ginComm1_);
  }
};

TEST_F(GinHostSplitShareTest, Anvil_SubsetChildIsRejected) {
  useAnvil();
  makeChild(/*ownerNRanks=*/3, {0, 2});

  expectRejectedWithoutACollective();
  expectOwnerConnectionsUntouched();
}

TEST_F(GinHostSplitShareTest, Anvil_OneRankChildIsRejectedBeforeOwnerConnects) {
  useAnvil();
  ginState()->connected = false;
  backend()->ginComms[0] = nullptr;
  backend()->ginComms[1] = nullptr;
  makeChild(/*ownerNRanks=*/2, {0});

  expectRejectedWithoutACollective();
  EXPECT_FALSE(ginState()->connected);
}

TEST_F(GinHostSplitShareTest, Anvil_ReorderedChildIsRejected) {
  useAnvil();
  makeChild(/*ownerNRanks=*/2, {1, 0});

  expectRejectedWithoutACollective();
}

TEST_F(GinHostSplitShareTest, Anvil_FullRankSetChildConnects) {
  useAnvil();
  makeChild(/*ownerNRanks=*/2, {0, 1});

  EXPECT_TRUE(ncclGinTypeActive(child_.get(), NCCL_GIN_TYPE_ANVIL_SDMA));
  expectConnectsThroughOwnerContext();
  expectOwnerConnectionsUntouched();
}

TEST_F(GinHostSplitShareTest, Anvil_PeerWithNoUsableNicRejectsAfterAllGather) {
  useAnvil();
  makeChild(/*ownerNRanks=*/2, {0, 1});
  g_peerGinCommCount = 0;

  EXPECT_EQ(ncclGinConnectOnce(child_.get()), ncclInvalidUsage);
  EXPECT_EQ(g_allGatherCalls, 1);
  EXPECT_EQ(g_lastSentGinCommCount, 2);
  EXPECT_EQ(fake_.listenCalls, 0);
  EXPECT_FALSE(childGinState()->connected);
  EXPECT_EQ(child_->globalGinSupport, NCCL_GIN_CONNECTION_NONE);
  expectOwnerConnectionsUntouched();
}

TEST_F(GinHostSplitShareTest, Anvil_LocalWithNoUsableNicRejectsAfterAllGather) {
  useAnvil();
  makeChild(/*ownerNRanks=*/2, {0, 1});
  g_localGinDevCount = 0;

  EXPECT_EQ(ncclGinConnectOnce(child_.get()), ncclInvalidUsage);
  EXPECT_EQ(g_allGatherCalls, 1);
  EXPECT_EQ(g_lastSentGinCommCount, 0);
  EXPECT_EQ(fake_.listenCalls, 0);
  EXPECT_FALSE(childGinState()->connected);
  EXPECT_EQ(child_->globalGinSupport, NCCL_GIN_CONNECTION_NONE);
  expectOwnerConnectionsUntouched();
}

// ncclSymkInitOnce reaches ncclGinConnectOnce from ncclCommSplit for a
// multi-node child, so rejecting here would fail the split itself.
TEST_F(GinHostSplitShareTest, OtherBackend_SubsetChildConnects) {
  makeChild(/*ownerNRanks=*/2, {1});

  EXPECT_TRUE(ncclGinTypeActive(child_.get(), NCCL_GIN_TYPE_PROXY));
  expectConnectsThroughOwnerContext();
  expectOwnerConnectionsUntouched();
}

TEST_F(GinHostFinalizeTest, AlreadyDisconnectedIsNoOp) {
  ginState()->connected = false;

  EXPECT_EQ(ncclGinHostFinalize(&comm_), ncclSuccess);
  EXPECT_EQ(fake_.closeCollCalls, 0);
  EXPECT_FALSE(backend()->closed);
  EXPECT_FALSE(ginState()->finalized);
  EXPECT_EQ(backend()->ginComms[0], ginComm0_);
}

// NCCL 2.32.6 (b3314a2d): a splitShare=1 child connects its own GIN comms rather than reusing its parent's.
TEST_F(GinHostSplitShareTest, SplitShareChild_ConnectsItsOwnGinComms) {
  makeChild(/*ownerNRanks=*/1, {0});
  const int connectsBefore = fake_.connectCalls;

  ASSERT_EQ(ncclGinConnectOnce(child_.get()), ncclSuccess);

  EXPECT_GT(fake_.connectCalls, connectsBefore) << "child reused the parent's GIN connections";
  EXPECT_NE(childGinState()->backends[0].ginComms[0], ginComm0_);
  EXPECT_NE(childGinState()->backends[0].ginComms[0], nullptr);
  expectOwnerConnectionsUntouched();
}

// Control: a fresh comm with its own sharedRes connects.
TEST_F(GinHostFinalizeTest, NonSharedComm_ConnectsOnce) {
  ginState()->connected = false;
  backend()->ginComms[0] = nullptr;
  backend()->ginComms[1] = nullptr;

  ASSERT_EQ(ncclGinConnectOnce(&comm_), ncclSuccess);
  EXPECT_GT(fake_.connectCalls, 0);
  EXPECT_TRUE(ginState()->connected);
  EXPECT_NE(backend()->ginComms[0], nullptr);
}

}  // namespace
