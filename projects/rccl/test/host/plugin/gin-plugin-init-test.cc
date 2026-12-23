/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/gin.cc's ncclGinPluginInit().
//
// NCCL 2.30.7 / NVIDIA/nccl#2179: init() allocates a per-comm GIN context
// before devices() is probed. If devices() then fails or reports ndev <= 0,
// the plugin is disabled and that context must be finalize()'d. Before the
// fix the pointer was dropped, leaking 8 bytes/rank (Valgrind: ncclCalloc
// in ncclGinIbInitType).
//
// ncclGinPluginInit is file-static, so this TU #includes the hipified
// gin.cc (GIN_CC_PATH), the standard micro-test pattern. A
// scriptable ncclGin_t vtable stands in for the plugin; no GPU, no
// librccl.so, no network.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "nccl.h"
#include "comm.h"
#include "graph/topo.h"
#include "nccl_gin.h"
#include "plugin.h"
#include "gin/gin_anvil_reach.h"

#include "../common/ScopedEnvVar.hpp"
#include "fakes/bootstrap_stubs.h"
#include "fakes/nccl_fakes.h"

#ifdef ENABLE_ROCSHMEM_GIN
// gin.cc compares the plugin pointer against the built-in rocSHMEM/Anvil
// vtables after a successful init. Those objects live in TUs this binary
// does not compile; the addresses only need to exist so the comparisons
// are well-defined. Our fake vtable is a distinct object, so the branches
// are not taken.
ncclGin_t ncclGinRocshmemGdaPlugin{};
ncclGin_t ncclGinAnvilSdmaPlugin{};
void ncclGinAnvilSetInitContext(void*, struct ncclComm*) {}
#endif

#ifdef RCCL_NET_IB_CAST_ENABLE_GDAKI
ncclGin_t IbCastGinIbGdaki{};
#endif

// File-scope getNcclGin_v13/v14/v15 pointers in gin.cc take these addresses
// even if the load path is --gc-sections'd away. Coverage instrumentation
// can also keep the rest of gin.cc live, so stub every remaining extern.

// GinPluginLoadTest sets g_ginV13..V15 to model a library that exports that version's symbol.
static ncclGin_t* g_ginV13 = nullptr;
static ncclGin_t* g_ginV14 = nullptr;
static ncclGin_t* g_ginV15 = nullptr;
static std::vector<int> g_ginProbes;
ncclGin_t* getNcclGin_v13(void*) {
  g_ginProbes.push_back(13);
  return g_ginV13;
}
ncclGin_t* getNcclGin_v14(void*) {
  g_ginProbes.push_back(14);
  return g_ginV14;
}
ncclGin_t* getNcclGin_v15(void*) {
  g_ginProbes.push_back(15);
  return g_ginV15;
}

int64_t ncclParamGinEnable() { return 1; }
int64_t ncclParamGinType() { return -1; }

// ncclGinSetDefaultBackend asks how far Anvil SDMA reaches. The comm readers
// live in gin_anvil_reach.cc, which this binary does not compile, so fabric
// state and the pod opt-in come from the test while the reach policy stays
// real.
static bool g_anvilFabricMem = false;
static bool g_anvilCrossNic = true;
static bool g_anvilPodOptIn = false;
bool ginAnvilFabricMemCapable(struct ncclComm*) { return g_anvilFabricMem; }
bool ginAnvilCrossNic(struct ncclComm*) { return g_anvilCrossNic; }
GinAnvilSdmaReach ginAnvilSdmaReachCapable(struct ncclComm* comm) {
  return ginAnvilSdmaReachPredicate(comm->topo->nHosts, comm->nRanks, g_anvilFabricMem, g_anvilCrossNic);
}
bool ginAnvilUseFabricPod(struct ncclComm* comm) {
  return ginAnvilSdmaReachCapable(comm) == GinAnvilSdmaReach::FabricPod && g_anvilPodOptIn;
}

ncclGin_t ncclGinProxy{};
int ncclGinProxyVersion = 14;

char* ncclPluginLibPaths[6] = {};
static void* g_ginLib = nullptr;
static int g_ginLibCloses = 0;
void* ncclOpenGinPluginLib(const char*) { return g_ginLib; }
ncclResult_t ncclClosePluginLib(void*, ncclPluginType) {
  ++g_ginLibCloses;
  return ncclSuccess;
}
void* ncclGetNetPluginLib(ncclPluginType) { return nullptr; }
const char* ncclGetPluginLibName(ncclPluginType) { return ""; }

#include "fakes/param_redirect.h"

#include GIN_CC_PATH

#include "fakes/gin_vtable_fake.h"

namespace {

using RcclUnitTesting::ScopedEnvVar;

class GinPluginInitTest : public ::testing::Test {
 protected:
  FakeGinVtable fake_;
  ncclGin_t gin_{};
  ginPluginLib_t pluginLib_{};
  ncclComm comm_{};
  void* ctx_ = nullptr;

  void SetUp() override {
    FakeGinVtable::setCurrent(&fake_);
    gin_ = fake_.vtable();
    pluginLib_.ncclGin = &gin_;
    pluginLib_.state = ncclGinPluginStateInitReady;
    comm_.commHash = 0xabcdu;
    ctx_ = nullptr;
  }

  void TearDown() override {
    // Happy-path tests leave the context with the caller; free any leftover
    // so a missed finalize cannot leak into later cases.
    if (fake_.lastCtx) {
      std::free(fake_.lastCtx);
      fake_.lastCtx = nullptr;
    }
    FakeGinVtable::setCurrent(nullptr);
  }

  ncclResult_t runInit() { return ncclGinPluginInit(&comm_, &pluginLib_, &ctx_); }
};

// NVIDIA/nccl#2179: devices() error after a successful init() must finalize.
TEST_F(GinPluginInitTest, FinalizesWhenDevicesFailsAfterInit) {
  fake_.devicesResult = ncclSystemError;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclGinPluginStateDisabled);
  EXPECT_EQ(fake_.initCalls, 1);
  EXPECT_EQ(fake_.devicesCalls, 1);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  EXPECT_EQ(ctx_, nullptr);
  EXPECT_EQ(fake_.lastCtx, nullptr);
}

// Same cleanup when devices() succeeds but reports no adapters.
TEST_F(GinPluginInitTest, FinalizesWhenDevicesReportsZero) {
  fake_.ndev = 0;
  fake_.devicesResult = ncclSuccess;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclGinPluginStateDisabled);
  EXPECT_EQ(fake_.initCalls, 1);
  EXPECT_EQ(fake_.devicesCalls, 1);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  EXPECT_EQ(ctx_, nullptr);
  EXPECT_EQ(fake_.lastCtx, nullptr);
}

// A failed init() never produced a context, so finalize() must not run.
TEST_F(GinPluginInitTest, DoesNotFinalizeAfterFailedInit) {
  fake_.initResult = ncclSystemError;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclGinPluginStateDisabled);
  EXPECT_EQ(fake_.initCalls, 1);
  EXPECT_EQ(fake_.devicesCalls, 0);
  EXPECT_EQ(fake_.finalizeCalls, 0);
  EXPECT_EQ(ctx_, nullptr);
}

TEST_F(GinPluginInitTest, DoesNotFinalizeWhenInitPointerIsNull) {
  fake_.initNullFn = true;
  gin_ = fake_.vtable();

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclGinPluginStateDisabled);
  EXPECT_EQ(fake_.initCalls, 0);
  EXPECT_EQ(fake_.finalizeCalls, 0);
}

// AICOMRCCL-2739: ncclGinFinalize is the only path that finalizes a plugin for
// a connected comm, which is both the per-comm context delete and the refCount
// decrement. ncclGinHostFinalize used to memset ginState before this ran, so
// the loop below saw numActiveBackends == 0 and skipped both.
//
// The other half of the pairing -- ncclGinHostFinalize preserving these records
// and marking backends closed -- lives in gin-host-finalize-test.cc
// (rccl-UnitTestsMicroGinHostFinalize). Both suites use fakes/gin_vtable_fake.h.
// GinMPIDeviceTests.CommDestroy_FreesAnvilInitContext covers the Anvil
// init-context path end to end.
class GinFinalizeTest : public GinPluginInitTest {
 protected:
  std::unique_ptr<ncclSharedResources> sharedRes_ = std::make_unique<ncclSharedResources>();
  std::unique_ptr<ncclTopoSystem> topo_ = std::make_unique<ncclTopoSystem>();

  void SetUp() override {
    GinPluginInitTest::SetUp();
    pluginLib_.state = ncclGinPluginStateEnabled;
    pluginLibs[0] = pluginLib_;
    pluginLibs[0].refCount = kInitialRefCount;
    comm_.sharedRes = sharedRes_.get();
    topo_->nHosts = 1;
    comm_.topo = topo_.get();
    g_anvilFabricMem = false;
    g_anvilCrossNic = true;
    g_anvilPodOptIn = false;
    peerPodOptIn_ = true;
    podVotes_ = 0;
    // Peers vote peerPodOptIn_ in the pod opt-in allgather.
    g_bootstrapAllGather = [this](void*, void* buf, int bytes) {
      if (bytes != static_cast<int>(sizeof(int))) return ncclInternalError;
      ++podVotes_;
      int* votes = static_cast<int*>(buf);
      for (int r = 0; r < comm_.nRanks; r++) {
        if (r != comm_.rank) votes[r] = peerPodOptIn_ ? 1 : 0;
      }
      return ncclSuccess;
    };
  }

  void TearDown() override {
    g_anvilFabricMem = false;
    g_anvilCrossNic = true;
    g_anvilPodOptIn = false;
    ResetBootstrapStubs();
    std::memset(pluginLibs, 0, sizeof(pluginLibs));
    GinPluginInitTest::TearDown();
  }

  // Stands in for a backend record left by ncclGinPluginAssignToComm.
  void addActiveBackend(void* ginInstance) {
    struct ncclGinState* ginState = &comm_.ginState;
    int idx = ginState->numActiveBackends++;
    ginState->backends[idx].pluginIndex = 0;
    ginState->backends[idx].ginInstance = ginInstance;
    ginState->backends[idx].ncclGin = &gin_;
  }

  static constexpr int kInitialRefCount = 3;
  bool peerPodOptIn_ = true;
  int podVotes_ = 0;
};

TEST_F(GinFinalizeTest, ConnectedBackend_FinalizesContextAndDropsRefCount) {
  void* ctx = std::malloc(8);
  fake_.lastCtx = ctx;
  addActiveBackend(ctx);

  EXPECT_EQ(ncclGinFinalize(&comm_), ncclSuccess);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  EXPECT_EQ(pluginLibs[0].refCount, kInitialRefCount - 1);
  EXPECT_EQ(fake_.lastCtx, nullptr);  // Finalize() free()d the context it was handed
}

TEST_F(GinFinalizeTest, NeverConnected_NoBackendsIsANoOp) {
  ASSERT_EQ(comm_.ginState.numActiveBackends, 0);

  EXPECT_EQ(ncclGinFinalize(&comm_), ncclSuccess);
  EXPECT_EQ(fake_.finalizeCalls, 0);
  EXPECT_EQ(pluginLibs[0].refCount, kInitialRefCount);
}

// NCCL 2.32.6 (b3314a2d): a splitShare child gets its parent's backends, plugin context included, but none of
// the parent's connections, so it connects its own team.
TEST_F(GinFinalizeTest, InitFromParent_CopiesBackendsWithoutConnections) {
  void* const ctx = reinterpret_cast<void*>(0x1111);
  void* const parentComms[2] = {reinterpret_cast<void*>(0x2222), reinterpret_cast<void*>(0x2223)};
  addActiveBackend(ctx);
  struct ncclGinState* parent = &comm_.ginState;
  parent->supported = true;
  parent->connected = true;
  parent->backends[0].ginType = NCCL_GIN_TYPE_PROXY;
  parent->backends[0].ginCommCount = 2;
  parent->backends[0].ginComms[0] = parentComms[0];
  parent->backends[0].ginComms[1] = parentComms[1];
  auto child = std::make_unique<ncclComm>();
  child->sharedRes = comm_.sharedRes;  // splitShare=1

  ASSERT_EQ(ncclGinInitFromParent(child.get(), &comm_), ncclSuccess);

  const struct ncclGinState* gs = &child->ginState;
  EXPECT_TRUE(gs->supported);
  EXPECT_FALSE(gs->connected);
  ASSERT_EQ(gs->numActiveBackends, 1);
  EXPECT_EQ(gs->backends[0].ncclGin, &gin_);
  EXPECT_EQ(gs->backends[0].ginInstance, ctx);
  EXPECT_EQ(gs->backends[0].ginType, NCCL_GIN_TYPE_PROXY);
  EXPECT_EQ(gs->backends[0].ginCommCount, 0);
  EXPECT_EQ(gs->backends[0].ginComms[0], nullptr);
  EXPECT_EQ(gs->backends[0].ginComms[1], nullptr);
  EXPECT_TRUE(parent->connected);
  EXPECT_EQ(parent->backends[0].ginCommCount, 2);
  EXPECT_EQ(parent->backends[0].ginComms[0], parentComms[0]);
  EXPECT_EQ(parent->backends[0].ginComms[1], parentComms[1]);
}

// A new shared split after a sibling's host finalize must not re-arm supported
// (that would let it reconnect through a ginInstance whose owning comm may be
// freed), nor finalize the records early: ncclGinFinalize owns that.
TEST_F(GinFinalizeTest, FinalizedBackends_SetDefaultBackendLeavesThemForGinFinalize) {
  void* ctx = std::malloc(8);
  fake_.lastCtx = ctx;
  addActiveBackend(ctx);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_PROXY;
  ginState->finalized = true;
  ginState->supported = false;

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_, BIT(NCCL_GIN_TYPE_PROXY)), ncclSuccess);
  EXPECT_FALSE(ginState->supported);
  EXPECT_EQ(ginState->numActiveBackends, 1);
  EXPECT_EQ(fake_.finalizeCalls, 0);

  EXPECT_EQ(ncclGinFinalize(&comm_), ncclSuccess);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  EXPECT_EQ(pluginLibs[0].refCount, kInitialRefCount - 1);
}

// Control for the case above: a live backend in the global mask re-arms supported.
TEST_F(GinFinalizeTest, LiveBackend_SetDefaultBackendArmsSupported) {
  void* ctx = std::malloc(8);
  fake_.lastCtx = ctx;
  addActiveBackend(ctx);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_PROXY;

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_, BIT(NCCL_GIN_TYPE_PROXY)), ncclSuccess);
  EXPECT_TRUE(ginState->supported);
  EXPECT_EQ(ginState->numActiveBackends, 1);
  EXPECT_EQ(fake_.finalizeCalls, 0);
}

// AICOMRCCL-3418: with NCCL_GIN_TYPE unset, a backend whose type is not listed in
// RCCL_GIN_TYPE_LIST is not registered on the comm.
TEST_F(GinFinalizeTest, AssignToComm_HonorsGinTypesList) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", nullptr);
  fake_.netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  struct ncclGinState* ginState = &comm_.ginState;
  bool isAssigned = true;
  {
    ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,7");
    ASSERT_EQ(ncclGinPluginAssignToComm(&comm_, 0, nullptr, &isAssigned), ncclSuccess);
    EXPECT_FALSE(isAssigned);
    EXPECT_EQ(ginState->numActiveBackends, 0);
  }
  {
    ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,2");
    ASSERT_EQ(ncclGinPluginAssignToComm(&comm_, 0, nullptr, &isAssigned), ncclSuccess);
    EXPECT_TRUE(isAssigned);
    ASSERT_EQ(ginState->numActiveBackends, 1);
    EXPECT_EQ(ginState->backends[0].ginType, NCCL_GIN_TYPE_PROXY);
  }
}

// The backend record keeps the barrier preference the plugin reports, which sizes NCCL's own GIN barriers.
TEST_F(GinFinalizeTest, AssignToComm_RecordsThePluginsBarrierOptions) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", nullptr);
  fake_.netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  const struct {
    ncclGinBarrierOptions_t reported;
    ncclGinBarrierOptions_t stale;
  } cases[] = {{NCCL_GIN_BARRIER_SIGNAL_EFFICIENT, NCCL_GIN_BARRIER_DEFAULT},
               {NCCL_GIN_BARRIER_DEFAULT, NCCL_GIN_BARRIER_SIGNAL_EFFICIENT}};
  for (const auto& c : cases) {
    SCOPED_TRACE(c.reported);
    comm_.ginState.numActiveBackends = 0;
    comm_.ginState.backends[0].barrierOptions = c.stale;
    fake_.barrierOptions = c.reported;
    bool isAssigned = false;
    ASSERT_EQ(ncclGinPluginAssignToComm(&comm_, 0, nullptr, &isAssigned), ncclSuccess);
    ASSERT_TRUE(isAssigned);
    ASSERT_EQ(comm_.ginState.numActiveBackends, 1);
    EXPECT_EQ(comm_.ginState.backends[0].barrierOptions, c.reported);
  }
}

// An empty NCCL_GIN_TYPE is unset to ncclParamGinType(), so the list still filters.
TEST_F(GinFinalizeTest, AssignToComm_EmptyGinType_StillHonorsGinTypesList) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", "");
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,7");
  fake_.netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  bool isAssigned = true;
  ASSERT_EQ(ncclGinPluginAssignToComm(&comm_, 0, nullptr, &isAssigned), ncclSuccess);
  EXPECT_FALSE(isAssigned);
  EXPECT_EQ(comm_.ginState.numActiveBackends, 0);
}

#ifdef ENABLE_ROCSHMEM_GIN
// AICOMRCCL-3418: every registration order sorts to Anvil SDMA, then rocSHMEM GDA, then the proxy.
TEST_F(GinFinalizeTest, SetDefaultBackend_OrdersSdmaThenGdaThenProxy) {
  ncclGinType_t order[] = {NCCL_GIN_TYPE_PROXY, NCCL_GIN_TYPE_ROCSHMEM_GDA, NCCL_GIN_TYPE_ANVIL_SDMA};
  const uint64_t all = BIT(NCCL_GIN_TYPE_PROXY) | BIT(NCCL_GIN_TYPE_ROCSHMEM_GDA) | BIT(NCCL_GIN_TYPE_ANVIL_SDMA);
  struct ncclGinState* ginState = &comm_.ginState;
  std::sort(std::begin(order), std::end(order));
  do {
    ginState->numActiveBackends = 0;
    for (ncclGinType_t type : order) {
      addActiveBackend(nullptr);
      ginState->backends[ginState->numActiveBackends - 1].ginType = type;
    }
    ASSERT_EQ(ncclGinSetDefaultBackend(&comm_, all), ncclSuccess);
    ASSERT_EQ(ginState->numActiveBackends, 3);
    EXPECT_EQ(ginState->backends[0].ginType, NCCL_GIN_TYPE_ANVIL_SDMA);
    EXPECT_EQ(ginState->backends[1].ginType, NCCL_GIN_TYPE_ROCSHMEM_GDA);
    EXPECT_EQ(ginState->backends[2].ginType, NCCL_GIN_TYPE_PROXY);
  } while (std::next_permutation(std::begin(order), std::end(order)));
  EXPECT_EQ(fake_.finalizeCalls, 0);
}
#endif

TEST(GinTypeListTest, ParsesCommaSeparatedTypes) {
  uint64_t mask = ~0ull;
  EXPECT_TRUE(ncclGinParseTypeList("6,7", &mask));
  EXPECT_EQ(mask, BIT(6) | BIT(7));
  EXPECT_TRUE(ncclGinParseTypeList(" 2 , 6 ", &mask));
  EXPECT_EQ(mask, BIT(2) | BIT(6));
  EXPECT_TRUE(ncclGinParseTypeList("2,3,4,5,6,7", &mask));
  EXPECT_EQ(mask, BIT(2) | BIT(3) | BIT(4) | BIT(5) | BIT(6) | BIT(7));
  EXPECT_TRUE(ncclGinParseTypeList("", &mask));
  EXPECT_EQ(mask, 0u);
}

TEST(GinTypeListTest, FlagsInvalidEntriesAndKeepsValidOnes) {
  uint64_t mask = 0;
  EXPECT_FALSE(ncclGinParseTypeList("6,x,7", &mask));
  EXPECT_EQ(mask, BIT(6) | BIT(7));
  EXPECT_FALSE(ncclGinParseTypeList("0,64,-1,6x,,", &mask));
  EXPECT_EQ(mask, 0u);
}

// 1 and 8 are in range for the bitmask but name no backend, so a typo cannot
// pass as a valid list that silently filters out every backend.
TEST(GinTypeListTest, RejectsTypesThatNameNoBackend) {
  uint64_t mask = 0;
  EXPECT_FALSE(ncclGinParseTypeList("1,8,6", &mask));
  EXPECT_EQ(mask, BIT(6));
  EXPECT_FALSE(ncclGinParseTypeList("8", &mask));
  EXPECT_EQ(mask, 0u);
}

TEST(GinTypeListTest, GinTypeWinsOverGinTypes) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", nullptr);
  EXPECT_FALSE(ncclGinTypeEnabled(6, /*enabledByDefault=*/false));
  EXPECT_TRUE(ncclGinTypeEnabled(7, /*enabledByDefault=*/true));
  {
    ScopedEnvVar gdaAndProxy("RCCL_GIN_TYPE_LIST", "6,2");
    EXPECT_TRUE(ncclGinTypeEnabled(6, false));
    EXPECT_FALSE(ncclGinTypeEnabled(7, true));
    ScopedEnvVar sdmaOnly("NCCL_GIN_TYPE", "7");
    EXPECT_FALSE(ncclGinTypeEnabled(6, false));
    EXPECT_TRUE(ncclGinTypeEnabled(7, true));
  }
  {
    // A list with no valid entry is ignored, so the defaults apply.
    ScopedEnvVar noValidEntry("RCCL_GIN_TYPE_LIST", "x");
    EXPECT_FALSE(ncclGinTypeEnabled(6, false));
    EXPECT_TRUE(ncclGinTypeEnabled(7, true));
  }
}

// ncclParamGinType() reads an empty NCCL_GIN_TYPE as unset, so the list applies and,
// without a list, each backend keeps its default.
TEST(GinTypeListTest, EmptyGinTypeCountsAsUnset) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", "");
  {
    ScopedEnvVar list("RCCL_GIN_TYPE_LIST", nullptr);
    EXPECT_EQ(ncclGinTypeEnv(), nullptr);
    EXPECT_FALSE(ncclGinTypeEnabled(6, /*enabledByDefault=*/false));
    EXPECT_TRUE(ncclGinTypeEnabled(7, /*enabledByDefault=*/true));
  }
  {
    ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,7");
    uint64_t mask = 0;
    ASSERT_TRUE(ncclGinTypeListMask(&mask));
    EXPECT_EQ(mask, BIT(6) | BIT(7));
    EXPECT_TRUE(ncclGinTypeEnabled(6, false));
    EXPECT_TRUE(ncclGinTypeEnabled(7, true));
  }
}

// Which communicators keep Anvil SDMA next to PROXY (gin_anvil_reach.h): every
// single-host communicator, and across hosts only a fabric pod of at most
// kGinAnvilMaxRanks ranks that all opted in. MI300X and MI350 never form a pod:
// ginAnvilFabricMemCapable needs gfx1250 with MNNVL. MNNVL is set per rank, so
// a rank outside the pod (fabricMem false) still takes the vote its peers take
// and votes no; otherwise they would wait for it in the allgather.
struct AnvilReachCase {
  const char* name;
  int nHosts;
  int nRanks;
  bool fabricMem;      // ginAnvilFabricMemCapable
  bool localPodOptIn;  // this rank
  bool peerPodOptIn;   // every other rank
  bool kept;
  int podVotes;
  bool crossNic = true;  // false: NCCL_CROSS_NIC=0 somewhere, GIN connects RAIL
};

class GinAnvilReachTest : public GinFinalizeTest, public ::testing::WithParamInterface<AnvilReachCase> {};

TEST_P(GinAnvilReachTest, AnvilKeptOnlyWithinSdmaReach) {
  const AnvilReachCase& c = GetParam();
  void* anvil = std::malloc(8);
  void* proxy = std::malloc(8);
  fake_.lastCtx = anvil;
  addActiveBackend(anvil);
  addActiveBackend(proxy);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  ginState->backends[1].ginType = NCCL_GIN_TYPE_PROXY;
  topo_->nHosts = c.nHosts;
  comm_.nRanks = c.nRanks;
  g_anvilFabricMem = c.fabricMem;
  g_anvilCrossNic = c.crossNic;
  g_anvilPodOptIn = c.localPodOptIn;
  peerPodOptIn_ = c.peerPodOptIn;

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_,
                                     BIT(NCCL_GIN_TYPE_ANVIL_SDMA) | BIT(NCCL_GIN_TYPE_PROXY)),
            ncclSuccess);
  EXPECT_EQ(podVotes_, c.podVotes);
  EXPECT_TRUE(ginState->supported);
  // Priority order depends on ENABLE_ROCSHMEM_GIN, so only membership is checked.
  bool kept = false;
  for (int i = 0; i < ginState->numActiveBackends; i++) {
    kept |= ginState->backends[i].ginType == NCCL_GIN_TYPE_ANVIL_SDMA;
  }
  EXPECT_EQ(kept, c.kept);
  EXPECT_EQ(ginState->numActiveBackends, c.kept ? 2 : 1);
  EXPECT_EQ(fake_.finalizeCalls, c.kept ? 0 : 1);
  if (c.kept) std::free(anvil);
  std::free(proxy);
  fake_.lastCtx = nullptr;
}

INSTANTIATE_TEST_SUITE_P(
    PerSystem, GinAnvilReachTest,
    ::testing::Values(
        AnvilReachCase{"SingleHost", 1, 8, false, false, false, true, 0},
        AnvilReachCase{"SingleHostWithFabricMem", 1, 4, true, true, true, true, 0},
        AnvilReachCase{"MultiHostOutsidePod", 2, 16, false, true, true, false, 1},
        AnvilReachCase{"FabricPodWithoutThisRank", 2, 8, false, true, true, false, 1},
        AnvilReachCase{"FabricPodWithoutOptIn", 2, 8, true, false, false, false, 1},
        AnvilReachCase{"FabricPod", 2, 8, true, true, true, true, 1},
        AnvilReachCase{"FabricPodOnlyPeersOptIn", 2, 8, true, false, true, false, 1},
        AnvilReachCase{"FabricPodOnlyThisRankOptIn", 2, 8, true, true, false, false, 1},
        AnvilReachCase{"FabricPod8P32G", 8, 32, true, true, true, true, 1},
        AnvilReachCase{"FabricPodAtRankCap", 4, kGinAnvilMaxRanks, true, true, true, true, 1},
        AnvilReachCase{"FabricPodAboveRankCap", 4, kGinAnvilMaxRanks + 1, true, true, true, false, 0},
        AnvilReachCase{"FabricPodRailConnected", 2, 8, true, true, true, false, 0, false},
        AnvilReachCase{"SingleHostRailConnected", 1, 4, true, true, true, true, 0, false}),
    [](const ::testing::TestParamInfo<AnvilReachCase>& info) { return std::string(info.param.name); });

// The pod exception does not override the all-ranks mask: a rank without Anvil
// still removes it everywhere.
TEST_F(GinFinalizeTest, AnvilSdma_FabricPodStillHonorsGlobalMask) {
  void* anvil = std::malloc(8);
  void* proxy = std::malloc(8);
  fake_.lastCtx = anvil;
  addActiveBackend(anvil);
  addActiveBackend(proxy);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  ginState->backends[1].ginType = NCCL_GIN_TYPE_PROXY;
  topo_->nHosts = 2;
  comm_.nRanks = 8;
  g_anvilFabricMem = true;
  g_anvilPodOptIn = true;

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_, BIT(NCCL_GIN_TYPE_PROXY)), ncclSuccess);
  ASSERT_EQ(ginState->numActiveBackends, 1);
  EXPECT_EQ(ginState->backends[0].ginType, NCCL_GIN_TYPE_PROXY);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  // Without Anvil in the all-ranks mask no rank takes the pod vote.
  EXPECT_EQ(podVotes_, 0);
  std::free(proxy);
  fake_.lastCtx = nullptr;
}

// The opt-in is agreed: one peer without it keeps Anvil off across hosts on
// every rank, including those that opted in.
TEST_F(GinFinalizeTest, AnvilSdma_FabricPodNeedsEveryRankOptIn) {
  void* anvil = std::malloc(8);
  void* proxy = std::malloc(8);
  fake_.lastCtx = anvil;
  addActiveBackend(anvil);
  addActiveBackend(proxy);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  ginState->backends[1].ginType = NCCL_GIN_TYPE_PROXY;
  topo_->nHosts = 2;
  comm_.nRanks = 8;
  comm_.rank = 3;
  g_anvilFabricMem = true;
  g_anvilPodOptIn = true;
  peerPodOptIn_ = false;

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_, BIT(NCCL_GIN_TYPE_ANVIL_SDMA) | BIT(NCCL_GIN_TYPE_PROXY)),
            ncclSuccess);
  EXPECT_EQ(podVotes_, 1);
  ASSERT_EQ(ginState->numActiveBackends, 1);
  EXPECT_EQ(ginState->backends[0].ginType, NCCL_GIN_TYPE_PROXY);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  std::free(proxy);
  fake_.lastCtx = nullptr;
}

// A failed vote fails backend selection rather than guessing, since peers
// that did finish the allgather act on its result.
TEST_F(GinFinalizeTest, AnvilSdma_FabricPodVoteFailurePropagates) {
  void* anvil = std::malloc(8);
  fake_.lastCtx = anvil;
  addActiveBackend(anvil);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  topo_->nHosts = 2;
  comm_.nRanks = 8;
  g_anvilFabricMem = true;
  g_anvilPodOptIn = true;
  g_bootstrapAllGather = [](void*, void*, int) { return ncclSystemError; };

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_, BIT(NCCL_GIN_TYPE_ANVIL_SDMA)), ncclSystemError);
  EXPECT_EQ(ginState->numActiveBackends, 1);
  EXPECT_EQ(fake_.finalizeCalls, 0);
  EXPECT_EQ(ncclGinFinalize(&comm_), ncclSuccess);
  fake_.lastCtx = nullptr;
}

// AICOMRCCL-3417: Anvil-only on a multi-host MI300 leaves zero backends and clears supported
// so init.cc keeps globalGinSupport NONE.
TEST_F(GinFinalizeTest, AnvilSdmaOnly_MultiHostClearsSupported) {
  void* anvil = std::malloc(8);
  fake_.lastCtx = anvil;
  addActiveBackend(anvil);
  struct ncclGinState* ginState = &comm_.ginState;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  topo_->nHosts = 2;
  comm_.nRanks = 16;

  EXPECT_EQ(ncclGinSetDefaultBackend(&comm_, BIT(NCCL_GIN_TYPE_ANVIL_SDMA)), ncclSuccess);
  EXPECT_FALSE(ginState->supported);
  EXPECT_EQ(ginState->numActiveBackends, 0);
  EXPECT_EQ(fake_.finalizeCalls, 1);
  // Not in a pod, this rank still takes the vote and votes no.
  EXPECT_EQ(podVotes_, 1);
}

// Success path: keep the context, mark the plugin enabled, do not finalize.
TEST_F(GinPluginInitTest, KeepsContextWhenDevicesSucceed) {
  fake_.ndev = 2;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclGinPluginStateEnabled);
  EXPECT_EQ(pluginLib_.physDevs, 2);
  EXPECT_EQ(fake_.initCalls, 1);
  EXPECT_EQ(fake_.devicesCalls, 1);
  EXPECT_EQ(fake_.finalizeCalls, 0);
  ASSERT_NE(ctx_, nullptr);
  EXPECT_EQ(ctx_, fake_.lastCtx);
}

// ncclGinPluginLoad probes the GIN API versions newest first and keeps the first symbol the library exports.
class GinPluginLoadTest : public ::testing::Test {
 protected:
  ncclGin_t v13_{}, v14_{}, v15_{};
  ginPluginLib_t lib_{};

  void SetUp() override {
    ResetLoaderSeams();
    g_ginLib = reinterpret_cast<void*>(0x6e1);
    std::strncpy(lib_.name, "libfake-gin.so", MAX_STR_LEN - 1);
    lib_.state = ncclGinPluginStateLoadReady;
  }
  void TearDown() override { ResetLoaderSeams(); }

  static void ResetLoaderSeams() {
    g_ginV13 = g_ginV14 = g_ginV15 = nullptr;
    g_ginProbes.clear();
    g_ginLib = nullptr;
    g_ginLibCloses = 0;
  }

  ncclResult_t Load() { return ncclGinPluginLoad(&lib_); }
};

TEST_F(GinPluginLoadTest, PrefersV15WhenEveryVersionIsExported) {
  g_ginV13 = &v13_;
  g_ginV14 = &v14_;
  g_ginV15 = &v15_;
  ASSERT_EQ(ncclSuccess, Load());
  EXPECT_EQ(&v15_, lib_.ncclGin);
  EXPECT_EQ(15, lib_.version);
  EXPECT_EQ(ncclGinPluginStateInitReady, lib_.state);
  EXPECT_EQ(g_ginProbes, std::vector<int>{15});
}

TEST_F(GinPluginLoadTest, FallsBackToV14) {
  g_ginV13 = &v13_;
  g_ginV14 = &v14_;
  ASSERT_EQ(ncclSuccess, Load());
  EXPECT_EQ(&v14_, lib_.ncclGin);
  EXPECT_EQ(14, lib_.version);
  EXPECT_EQ(ncclGinPluginStateInitReady, lib_.state);
  EXPECT_EQ(g_ginProbes, (std::vector<int>{15, 14}));
}

TEST_F(GinPluginLoadTest, FallsBackToV13) {
  g_ginV13 = &v13_;
  ASSERT_EQ(ncclSuccess, Load());
  EXPECT_EQ(&v13_, lib_.ncclGin);
  EXPECT_EQ(13, lib_.version);
  EXPECT_EQ(ncclGinPluginStateInitReady, lib_.state);
  EXPECT_EQ(g_ginProbes, (std::vector<int>{15, 14, 13}));
}

TEST_F(GinPluginLoadTest, FailsAndClosesTheLibraryWhenNoVersionIsExported) {
  ASSERT_EQ(ncclSuccess, Load());
  EXPECT_EQ(nullptr, lib_.ncclGin);
  EXPECT_EQ(nullptr, lib_.dlHandle);
  EXPECT_EQ(0, lib_.version);
  EXPECT_EQ(ncclGinPluginStateLoadFailed, lib_.state);
  EXPECT_EQ(1, g_ginLibCloses);
  EXPECT_EQ(g_ginProbes, (std::vector<int>{15, 14, 13}));
}

}  // namespace
