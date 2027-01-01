/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Suite G: RCCL GIN SDMA plugin vtable tests (stubbed factory, no HW required).
// Verifies the plugin dispatch logic (init/connect/regMr/close) with the SDMA
// factory stubbed out — no real SDMA queues are created.

#include "gin_anvil_plugin_test_stubs.h"

#include "../common/ScopedEnvVar.hpp"

#include "gin/gin_anvil_reach.h"
#include "gin/gin_host_anvil_sdma.h"
#include "comm.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h"
#include "nccl_device/impl/comm__types.h"
#include "nccl_device/net_device.h"
#include "plugin/nccl_gin.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace RcclUnitTesting
{

struct HipFreeDeleter {
  void operator()(void* ptr) const {
    if (ptr) (void)hipFree(ptr);
  }
};
using HipAllocation = std::unique_ptr<void, HipFreeDeleter>;

struct GinAnvilMockComm {
  ncclComm comm{};
  char bootstrapPlaceholder{0};
  int lsaRanks[64]{};

  GinAnvilMockComm() { reset(); }

  void reset() {
    comm.~ncclComm();
    new(&comm) ncclComm{};
    comm.bootstrap = &bootstrapPlaceholder;
    comm.commHash = 0xA11CEUL;
    comm.rank = 0;
    comm.nRanks = 2;
    comm.devrState.lsaTeamSelf = comm.devrState.lsaDomainSelf = 0;
    comm.devrState.lsaTeamSize = comm.devrState.lsaDomainSize = 2;
    comm.devrState.bigSize = 0x100000;
    for (int i = 0; i < 64; ++i) lsaRanks[i] = i;
    comm.devrState.lsaTeamRankList = comm.devrState.lsaDomainRankList = lsaRanks;
  }

  ncclComm* get() { return &comm; }
};

class GinAnvilPluginTest : public ::testing::Test {
 protected:
  ncclGin_t& plugin_ = ncclGinAnvilSdmaPlugin;
  GinAnvilMockComm mockComm_;

  void SetUp() override {
    ncclGinAnvilPluginTestResetHostState();
    GinAnvilPluginStubs::Reset();
    mockComm_.reset();
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) GTEST_SKIP() << "GPU required by GinAnvilPlugin fixture";
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    // Anvil-SDMA is ncclNetDeviceType NCCL_NET_DEVICE_GIN_ANVIL_SDMA (=7); derive
    // from the enum so this never drifts from net_device.h (type 6 is ROCSHMEM_GDA).
    setenv("NCCL_GIN_TYPE", std::to_string(static_cast<int>(NCCL_NET_DEVICE_GIN_ANVIL_SDMA)).c_str(), 1);
    GinAnvilPluginStubs::SetProbeResult(1);
    GinAnvilPluginStubs::SetBootstrapNranks(1);
  }

  void TearDown() override { unsetenv("NCCL_GIN_TYPE"); }

  void initCtx(void** ictx) {
    ASSERT_EQ(plugin_.init(ictx, 0, nullptr), ncclSuccess);
    ncclGinAnvilSetInitContext(*ictx, mockComm_.get());
  }

  void connectColl(void* ictx, void** coll, int nranks = 1, int ginRank = 0) {
    void* listen = nullptr;
    char handle[NCCL_NET_HANDLE_MAXSIZE] = {};
    ASSERT_EQ(plugin_.listen(ictx, 0, handle, &listen), ncclSuccess);
    std::vector<void*> handles(static_cast<size_t>(nranks), handle);
    ASSERT_EQ(plugin_.connect(ictx, handles.data(), nranks, ginRank, listen, coll, nullptr), ncclSuccess);
    ASSERT_EQ(plugin_.closeListen(listen), ncclSuccess);
  }

  void setupFabricComm(int nRanks) {
    mockComm_.comm.nRanks = nRanks;
    mockComm_.comm.rank = 0;
    GinAnvilPluginStubs::SetBootstrapNranks(nRanks);
  }

  void startTwoRankGin(void** ictx, void** coll, void** ginCtx) {
    GinAnvilPluginStubs::SetBootstrapNranks(2);
    mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
    initCtx(ictx);
    connectColl(*ictx, coll, 2);
    ncclGinConfig_t cfg{};
    cfg.nSignals = 2;
    ncclNetDeviceHandle_v11_t* devHandle = nullptr;
    ASSERT_EQ(plugin_.createContext(*coll, &cfg, ginCtx, &devHandle), ncclSuccess);
  }

  void stopGin(void* ictx, void* coll, void* ginCtx) {
    if (ginCtx) plugin_.destroyContext(ginCtx);
    if (coll) plugin_.closeColl(coll);
    if (ictx) plugin_.finalize(ictx);
  }

  // A refused bind must leave nothing behind: no signals on the device context
  // and no conn-check traffic.
  void expectSignalsUnbound(ncclNetDeviceHandle_v11_t* devHandle) {
    const size_t nContexts = devHandle->size / sizeof(ncclGinAnvilSdmaGPUContext);
    ASSERT_GE(nContexts, 1u);
    std::vector<ncclGinAnvilSdmaGPUContext> hostCtx(nContexts);
    ASSERT_EQ(hipMemcpy(hostCtx.data(), devHandle->handle, nContexts * sizeof(ncclGinAnvilSdmaGPUContext),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    for (size_t c = 0; c < nContexts; c++) {
      EXPECT_EQ(hostCtx[c].signals, nullptr) << "context " << c;
      EXPECT_EQ(hostCtx[c].signal_remote_addrs, nullptr) << "context " << c;
    }
    EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
    EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);
  }
};

// G1: wrong NCCL_GIN_TYPE.
TEST_F(GinAnvilPluginTest, Init_WrongGinType) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", "4");
  void* ictx = nullptr;
  EXPECT_EQ(plugin_.init(&ictx, 0, nullptr), ncclInternalError);
  EXPECT_EQ(ictx, nullptr);
}

// AICOMRCCL-3418: with NCCL_GIN_TYPE unset, RCCL_GIN_TYPE_LIST decides.
TEST_F(GinAnvilPluginTest, Init_ListedInGinTypes) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,7");
  void* ictx = nullptr;
  ASSERT_EQ(plugin_.init(&ictx, 0, nullptr), ncclSuccess);
  ASSERT_NE(ictx, nullptr);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

TEST_F(GinAnvilPluginTest, Init_NotListedInGinTypes) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,2");
  void* ictx = nullptr;
  EXPECT_EQ(plugin_.init(&ictx, 0, nullptr), ncclInternalError);
  EXPECT_EQ(ictx, nullptr);
}

TEST_F(GinAnvilPluginTest, Init_GinTypeOverridesGinTypes) {
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", "6,2");
  void* ictx = nullptr;
  ASSERT_EQ(plugin_.init(&ictx, 0, nullptr), ncclSuccess);
  ASSERT_NE(ictx, nullptr);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

TEST_F(GinAnvilPluginTest, Init_OnByDefault) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", nullptr);
  void* ictx = nullptr;
  ASSERT_EQ(plugin_.init(&ictx, 0, nullptr), ncclSuccess);
  ASSERT_NE(ictx, nullptr);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

// An empty NCCL_GIN_TYPE is unset, as ncclParamGinType() reads it, not a type that matches nothing.
TEST_F(GinAnvilPluginTest, Init_EmptyGinTypeIsUnset) {
  ScopedEnvVar ty("NCCL_GIN_TYPE", "");
  ScopedEnvVar list("RCCL_GIN_TYPE_LIST", nullptr);
  void* ictx = nullptr;
  ASSERT_EQ(plugin_.init(&ictx, 0, nullptr), ncclSuccess);
  ASSERT_NE(ictx, nullptr);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

// G2: probe failure.
TEST_F(GinAnvilPluginTest, Init_ProbeFails) {
  GinAnvilPluginStubs::SetProbeResult(0);
  void* ictx = nullptr;
  EXPECT_EQ(plugin_.init(&ictx, 0, nullptr), ncclInternalError);
}

// G3: devices + properties.
TEST_F(GinAnvilPluginTest, Devices_GetProperties) {
  int ndev = -1;
  ASSERT_EQ(plugin_.devices(&ndev), ncclSuccess);
  EXPECT_EQ(ndev, 1);

  ncclNetProperties_v12_t props{};
  ASSERT_EQ(plugin_.getProperties(0, &props), ncclSuccess);
  EXPECT_STREQ(props.name, "gin-anvil-sdma");
  EXPECT_EQ(props.netDeviceType, NCCL_NET_DEVICE_GIN_ANVIL_SDMA);
  EXPECT_EQ(props.netDeviceVersion, NCCL_GIN_ANVIL_SDMA_NET_VERSION);
}

// GIN v15 barrierOptions: anvil keeps NCCL's default one-signal-per-rank barrier.
// The default is 0, so the field starts at the other valid value to catch a plugin
// that never sets it. Needs no GPU, unlike GinAnvilPluginTest.
TEST(GinAnvilPluginPropertiesTest, GinProperties_ReportDefaultBarrier) {
  ncclGinProperties_t props{};
  props.barrierOptions = NCCL_GIN_BARRIER_SIGNAL_EFFICIENT;
  ASSERT_EQ(ncclGinAnvilSdmaPlugin.getGinProperties(&props), ncclSuccess);
  EXPECT_TRUE(props.supportsStrongSignals);
  EXPECT_TRUE(props.supportsVASignals);
  EXPECT_EQ(props.barrierOptions, NCCL_GIN_BARRIER_DEFAULT);
}

// G4: connect bootstrap failure.
TEST_F(GinAnvilPluginTest, Connect_BootstrapFail) {
  GinAnvilPluginStubs::SetBootstrapFail(true);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* listen = nullptr;
  char handle[NCCL_NET_HANDLE_MAXSIZE] = {};
  ASSERT_EQ(plugin_.listen(ictx, 0, handle, &listen), ncclSuccess);
  void* coll = nullptr;
  void* handles[1] = {handle};
  EXPECT_EQ(plugin_.connect(ictx, handles, 1, 0, listen, &coll, nullptr), ncclSystemError);
  EXPECT_EQ(coll, nullptr);
  plugin_.closeListen(listen);
  plugin_.finalize(ictx);
}

// G5: factory create failure.
TEST_F(GinAnvilPluginTest, Connect_FactoryFail) {
  GinAnvilPluginStubs::SetFactoryCreateFail(true);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* listen = nullptr;
  char handle[NCCL_NET_HANDLE_MAXSIZE] = {};
  ASSERT_EQ(plugin_.listen(ictx, 0, handle, &listen), ncclSuccess);
  void* coll = nullptr;
  void* handles[1] = {handle};
  EXPECT_EQ(plugin_.connect(ictx, handles, 1, 0, listen, &coll, nullptr), ncclSystemError);
  plugin_.closeListen(listen);
  plugin_.finalize(ictx);
}

// G6: successful connect + closeColl.
TEST_F(GinAnvilPluginTest, Connect_Success) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

// The factory tells cross-host peers apart by host, so connect must pass this
// rank's own entry, and 0 (every peer local) when peerInfo is not set up. The
// entry is hostHash less commHash: remote-peer queues outlive a communicator,
// and a key that changed with commHash would never be reused.
TEST_F(GinAnvilPluginTest, Connect_PassesOwnHostHash) {
  constexpr uint64_t kHost = 0x2222;
  ncclPeerInfo peers[2] = {};
  peers[0].hostHash = 0x1111 + mockComm_.comm.commHash;
  peers[1].hostHash = kHost + mockComm_.comm.commHash;
  mockComm_.comm.rank = 1;
  mockComm_.comm.peerInfo = peers;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryHostId(), kHost);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryRemoteHostsOk(), 0);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);

  // A second communicator on the same host has another commHash.
  mockComm_.comm.commHash = 0xB0BUL;
  peers[1].hostHash = kHost + mockComm_.comm.commHash;
  connectColl(ictx, &coll);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryHostId(), kHost);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);

  mockComm_.comm.peerInfo = nullptr;
  connectColl(ictx, &coll);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryHostId(), 0u);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

// Under NCCL_GIN_CONNECTION_RAIL the GIN team is smaller than the communicator,
// but bootstrapAllGather writes one record per communicator rank, so the
// factory's team-sized gather has to go through a world-sized buffer. World
// rank 3 is team rank 1 of the rail {1, 3}, so team ranks 0 and 1 must read
// world slots 1 and 3.
TEST_F(GinAnvilPluginTest, Connect_RailTeamGathersIntoWorldBuffer) {
  constexpr uint64_t kHost = 0x3333;
  constexpr int kTagBase = 100;
  setupFabricComm(4);
  mockComm_.comm.globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  mockComm_.comm.contiguousRanksPerHost = 2;
  mockComm_.comm.rank = 3;
  ncclPeerInfo peers[4] = {};
  for (ncclPeerInfo& p : peers) p.hostHash = kHost + mockComm_.comm.commHash;
  mockComm_.comm.peerInfo = peers;
  GinAnvilPluginStubs::SetWideAllGatherSlotTagBase(kTagBase);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, /*nranks=*/2, /*ginRank=*/1);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetWideAllGatherOverruns(), 0);
  const std::vector<int>& devs = GinAnvilPluginStubs::GetFactoryGatheredDeviceIds();
  const std::vector<uint64_t>& hosts = GinAnvilPluginStubs::GetFactoryGatheredHostIds();
  ASSERT_EQ(devs.size(), 2u);
  ASSERT_EQ(hosts.size(), 2u);
  EXPECT_EQ(devs[0], kTagBase + 1);
  EXPECT_EQ(hosts[0], 0u);
  EXPECT_EQ(hosts[1], kHost);
  EXPECT_NE(devs[1], kTagBase + 3);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);
  mockComm_.comm.peerInfo = nullptr;
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

// Only an MI450 fabric pod whose ranks agreed on fabric registration lets the
// factory build queues for peers on other hosts; elsewhere it must refuse them.
TEST_F(GinAnvilPluginTest, Connect_AllowsRemoteHostsOnlyInFabricPod) {
  setupFabricComm(2);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;

  GinAnvilPluginStubs::SetUseFabricMem(true);
  GinAnvilPluginStubs::SetAnvilReach(static_cast<int>(GinAnvilSdmaReach::FabricPod));
  connectColl(ictx, &coll, 2);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryRemoteHostsOk(), 1);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);

  GinAnvilPluginStubs::SetUseFabricMem(false);
  connectColl(ictx, &coll, 2);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryRemoteHostsOk(), 0);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);

  GinAnvilPluginStubs::SetUseFabricMem(true);
  GinAnvilPluginStubs::SetAnvilReach(static_cast<int>(GinAnvilSdmaReach::Host));
  connectColl(ictx, &coll, 2);
  ASSERT_NE(coll, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetFactoryRemoteHostsOk(), 0);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);
  EXPECT_EQ(plugin_.finalize(ictx), ncclSuccess);
}

// G7: regMrSym LSA resolution failure.
TEST_F(GinAnvilPluginTest, RegMrSym_LsaFail) {
  GinAnvilPluginStubs::SetLsaAddrFail(true);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  void* data = reinterpret_cast<void*>(0x1000);
  EXPECT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mhandle, &ginHandle), ncclSystemError);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G8: a buffer registered twice gets a handle each time.
TEST_F(GinAnvilPluginTest, RegMrSym_DuplicateRegistration) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  void* data = reinterpret_cast<void*>(0x2000);
  void* mh1 = nullptr;
  void* gh1 = nullptr;
  void* mh2 = nullptr;
  void* gh2 = nullptr;
  ASSERT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh1, &gh1), ncclSuccess);
  ASSERT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh2, &gh2), ncclSuccess);
  EXPECT_NE(mh1, mh2);
  EXPECT_EQ(plugin_.deregMrSym(coll, mh1), ncclSuccess);
  EXPECT_EQ(plugin_.deregMrSym(coll, mh2), ncclSuccess);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G9: regMrSymDmaBuf delegates to regMrSym.
TEST_F(GinAnvilPluginTest, RegMrSymDmaBuf) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  ASSERT_EQ(plugin_.regMrSymDmaBuf(coll, reinterpret_cast<void*>(0x3000), 1024, 0, 0, -1, 0, &mhandle,
                                  &ginHandle),
            ncclSuccess);
  EXPECT_EQ(plugin_.deregMrSym(coll, mhandle), ncclSuccess);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G10: createContext missing SDMA infrastructure.
TEST_F(GinAnvilPluginTest, CreateContext_MissingInfra) {
  GinAnvilPluginStubs::SetFactoryNullHandles(true);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 0;
  cfg.nCounters = 0;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  EXPECT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSystemError);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G11: createContext success + env-driven fields.
TEST_F(GinAnvilPluginTest, CreateContext_EnvAndCounters) {
  ScopedEnvVar th("NCCL_GIN_ANVIL_SDMA_THRESHOLD", "256");
  ScopedEnvVar fs("NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL", "1");
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  cfg.nCounters = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);
  ASSERT_NE(devHandle, nullptr);
  EXPECT_EQ(devHandle->netDeviceType, NCCL_NET_DEVICE_GIN_ANVIL_SDMA);

  ncclGinAnvilSdmaGPUContext hostCtx{};
  ASSERT_EQ(hipMemcpy(&hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(hostCtx.layoutMagic, NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC);
  EXPECT_EQ(hostCtx.sdmaThreshold, 256u);
  EXPECT_EQ(hostCtx.fusedSdmaSignal, 1u);
  EXPECT_NE(hostCtx.counters, nullptr);
  EXPECT_EQ(hostCtx.splitSegments, 1);
  EXPECT_EQ(hostCtx.splitQueueCount, 0);
  EXPECT_EQ(hostCtx.splitSlots, nullptr);
  EXPECT_EQ(hostCtx.splitPeers, nullptr);
  EXPECT_EQ(hostCtx.splitMinBytes, NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES_DEFAULT);

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// The factory's split plan reaches every logical context, and NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES
// sets the split size, saturating past 32 bits; 0 turns splitting off and junk keeps the default.
TEST_F(GinAnvilPluginTest, CreateContext_SplitPlanAndMinBytes) {
  static const int slots[3] = {0, 2, 5};
  static uint64_t splitPeers = 0;
  GinAnvilPluginStubs::SetFactorySplitPlan(3, 3, slots, &splitPeers);
  const struct {
    const char* env;
    uint32_t expect;
  } cases[] = {{"1048576", 1048576u},
               {"0", 0u},
               {"99999999999", 0xFFFFFFFFu},
               {"-1", NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES_DEFAULT},
               {"4M", NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES_DEFAULT}};
  for (const auto& c : cases) {
    SCOPED_TRACE(c.env);
    ScopedEnvVar mb("NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES", c.env);
    void* ictx = nullptr;
    initCtx(&ictx);
    void* coll = nullptr;
    connectColl(ictx, &coll);
    ncclGinConfig_t cfg{};
    cfg.nContexts = 2;
    void* ginCtx = nullptr;
    ncclNetDeviceHandle_v11_t* devHandle = nullptr;
    ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

    ncclGinAnvilSdmaGPUContext hostCtx[2]{};
    ASSERT_EQ(hipMemcpy(hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
    for (const auto& h : hostCtx) {
      EXPECT_EQ(h.splitSegments, 3);
      EXPECT_EQ(h.splitQueueCount, 3);
      EXPECT_EQ(h.splitSlots, slots);
      EXPECT_EQ(h.splitPeers, &splitPeers);
      EXPECT_EQ(h.splitMinBytes, c.expect);
    }

    EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
    plugin_.closeColl(coll);
    plugin_.finalize(ictx);
  }
}

// A kernel built against the 144-byte layouts (magic 0xA6E17114 or 0xA6E17358) finds context k at
// k * 144. Every such read must stay inside the array the plugin allocates and fail the magic check.
TEST_F(GinAnvilPluginTest, CreateContext_OldLayoutStrideStaysInBoundsAndIsRejected) {
  constexpr size_t kOldContextSize = 144;
  constexpr uint32_t kOldMagics[] = {0xA6E17114u, 0xA6E17358u};
  constexpr int kContexts = 16;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);
  ASSERT_EQ(devHandle->size, kContexts * sizeof(ncclGinAnvilSdmaGPUContext));

  std::vector<unsigned char> bytes(devHandle->size);
  ASSERT_EQ(hipMemcpy(bytes.data(), devHandle->handle, bytes.size(), hipMemcpyDeviceToHost), hipSuccess);
  for (int k = 0; k < kContexts; k++) {
    const size_t off = static_cast<size_t>(k) * kOldContextSize;
    ASSERT_LE(off + sizeof(uint32_t), bytes.size()) << "context " << k;
    uint32_t magic = 0;
    std::memcpy(&magic, bytes.data() + off, sizeof(magic));
    for (uint32_t oldMagic : kOldMagics) EXPECT_NE(magic, oldMagic) << "context " << k;
  }

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// AICOMRCCL-2339: the counter span is allocated after the nContexts-slot GPU
// context array, so its failure must take the array down with it.
TEST_F(GinAnvilPluginTest, CreateContext_CounterAllocFailureReleasesContextArray) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();

  ncclGinConfig_t cfg{};
  cfg.nContexts = 3;
  cfg.nSignals = 2;
  cfg.nCounters = 5;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  GinAnvilPluginStubs::SetFailNextExtMalloc(true);
  EXPECT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSystemError);
  EXPECT_EQ(ginCtx, nullptr);
  EXPECT_EQ(devHandle, nullptr);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G12: bind resource window signals — invalid args.
TEST_F(GinAnvilPluginTest, BindSignals_InvalidArgs) {
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(nullptr, reinterpret_cast<void*>(0x100), 0, 1, 1),
            ncclInvalidArgument);
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), nullptr, 0, 1, 1),
            ncclInvalidArgument);
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), reinterpret_cast<void*>(0x100), 0, 0,
                                                  1),
            ncclInvalidArgument);
}

// G13: signal slot out of range (two pending contexts, one slot).
TEST_F(GinAnvilPluginTest, BindSignals_SlotOutOfRange) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 1;
  void* ginCtx1 = nullptr;
  void* ginCtx2 = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx1, &devHandle), ncclSuccess);
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx2, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 1),
            ncclInvalidArgument);

  plugin_.destroyContext(ginCtx1);
  plugin_.destroyContext(ginCtx2);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// AICOMRCCL-2339: the slot bound can now trip inside one context's logical
// contexts, after earlier ones already bound their peer tables. The bind fails,
// and destroy frees what they bound.
TEST_F(GinAnvilPluginTest, BindSignals_SlotOutOfRangeInsideLogicalContexts) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nContexts = 3;
  cfg.nSignals = 1;
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 2, 1), ncclInvalidArgument);

  // Contexts 0 and 1 bound their peer tables before slot 2 overflowed; destroy frees them.
  plugin_.destroyContext(ginCtx);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G14: successful signal bind clears pending list.
TEST_F(GinAnvilPluginTest, BindSignals_Success) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);

  ncclGinAnvilSdmaGPUContext hostCtx{};
  ASSERT_EQ(hipMemcpy(&hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_NE(hostCtx.signals, nullptr);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// ncclDevCommCreate calls this bind whenever a resource window and GIN signals
// exist, including for non-Anvil backends that never queue an Anvil context. With
// nothing pending the bind must succeed without registering a span or running any
// comm-wide collective.
TEST_F(GinAnvilPluginTest, BindSignals_NothingPendingSucceedsWithoutCollectives) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  // A context without signals is never queued for binding.
  ncclGinConfig_t cfg{};
  cfg.nSignals = 0;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  const int allGathersBeforeBind = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  const int intraNodeBeforeBind = GinAnvilPluginStubs::GetIntraNodeAllGatherCalls();

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 1), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls(), allGathersBeforeBind);
  EXPECT_EQ(GinAnvilPluginStubs::GetIntraNodeAllGatherCalls(), intraNodeBeforeBind);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);

  ncclGinAnvilSdmaGPUContext hostCtx{};
  ASSERT_EQ(hipMemcpy(&hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(hostCtx.signals, nullptr);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// When ncclDevCommCreate fails after GIN setup but before the signal bind, it now
// destroys the contexts it created. destroyContext must also drop them from the
// pending list: each logical context takes a signal slot, so a stale nContexts=3
// context would push the retry's bind past nSignalSlots.
TEST_F(GinAnvilPluginTest, BindSignals_DestroyedUnboundContextReleasesItsSlots) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nContexts = 3;
  cfg.nSignals = 2;

  void* staleCtx = nullptr;
  ncclNetDeviceHandle_v11_t* staleHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &staleCtx, &staleHandle), ncclSuccess);
  // Failed create: torn down without ever being bound.
  ASSERT_EQ(plugin_.destroyContext(staleCtx), ncclSuccess);

  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[8192] = {};
  // Exactly enough slots for the retry's own three logical contexts.
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 3, 2), ncclSuccess);

  ncclGinAnvilSdmaGPUContext hostCtx[3]{};
  ASSERT_EQ(hipMemcpy(hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  ASSERT_NE(hostCtx[0].signals, nullptr);
  EXPECT_EQ(hostCtx[1].signals - hostCtx[0].signals, 2);
  EXPECT_EQ(hostCtx[2].signals - hostCtx[1].signals, 2);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// AICOMRCCL-2339: logical contexts on one Anvil connection share SDMA
// queues, but each context must bind a distinct signal stripe. A second
// pending context on the same comm makes slot and contextId diverge: the
// first context's contextId 0 is not slot 0.
TEST_F(GinAnvilPluginTest, BindSignals_LogicalContextsUseDistinctSignalStripes) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nContexts = 3;
  cfg.nSignals = 2;
  cfg.nCounters = 5;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  ncclGinConfig_t cfgB{};
  cfgB.nContexts = 1;
  cfgB.nSignals = 2;
  cfgB.nCounters = 5;
  void* ginCtxB = nullptr;
  ncclNetDeviceHandle_v11_t* devHandleB = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfgB, &ginCtxB, &devHandleB), ncclSuccess);

  char arena[8192] = {};
  // Pending list is newest-first: ginCtxB takes slot 0, ginCtx takes slots 1..3.
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 4, 4), ncclSuccess);
  ASSERT_EQ(devHandle->size, 3 * sizeof(ncclGinAnvilSdmaGPUContext));
  ASSERT_EQ(devHandleB->size, sizeof(ncclGinAnvilSdmaGPUContext));

  ncclGinAnvilSdmaGPUContext hostCtx[3]{};
  ncclGinAnvilSdmaGPUContext hostCtxB{};
  ASSERT_EQ(hipMemcpy(hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  ASSERT_EQ(hipMemcpy(&hostCtxB, devHandleB->handle, sizeof(hostCtxB), hipMemcpyDeviceToHost), hipSuccess);
  ASSERT_NE(hostCtx[0].signals, nullptr);
  ASSERT_NE(hostCtx[1].signals, nullptr);
  ASSERT_NE(hostCtx[2].signals, nullptr);
  ASSERT_NE(hostCtxB.signals, nullptr);
  EXPECT_EQ(hostCtx[1].signals - hostCtx[0].signals, 4);
  EXPECT_EQ(hostCtx[2].signals - hostCtx[1].signals, 4);
  EXPECT_EQ(hostCtx[0].signals - hostCtxB.signals, 4);

  // Each context's peer table must point at its own stripe on every peer.
  const int nRanks = hostCtx[0].nRanks;
  ASSERT_GT(nRanks, 0);
  constexpr ptrdiff_t kStripeBytes = 4 * sizeof(uint64_t);
  std::vector<uintptr_t> addrsB(nRanks), addrs0(nRanks), addrs1(nRanks), addrs2(nRanks);
  ASSERT_EQ(hipMemcpy(addrsB.data(), hostCtxB.signal_remote_addrs, nRanks * sizeof(uintptr_t), hipMemcpyDeviceToHost),
            hipSuccess);
  ASSERT_EQ(hipMemcpy(addrs0.data(), hostCtx[0].signal_remote_addrs, nRanks * sizeof(uintptr_t),
                      hipMemcpyDeviceToHost),
            hipSuccess);
  ASSERT_EQ(hipMemcpy(addrs1.data(), hostCtx[1].signal_remote_addrs, nRanks * sizeof(uintptr_t),
                      hipMemcpyDeviceToHost),
            hipSuccess);
  ASSERT_EQ(hipMemcpy(addrs2.data(), hostCtx[2].signal_remote_addrs, nRanks * sizeof(uintptr_t),
                      hipMemcpyDeviceToHost),
            hipSuccess);
  for (int pe = 0; pe < nRanks; pe++) {
    EXPECT_EQ((ptrdiff_t)(addrs0[pe] - addrsB[pe]), kStripeBytes) << "peer " << pe;
    EXPECT_EQ((ptrdiff_t)(addrs1[pe] - addrs0[pe]), kStripeBytes) << "peer " << pe;
    EXPECT_EQ((ptrdiff_t)(addrs2[pe] - addrs1[pe]), kStripeBytes) << "peer " << pe;
  }

  // Queue ownership remains at the connection level by design.
  EXPECT_EQ(hostCtx[0].queueHandles, hostCtx[1].queueHandles);
  EXPECT_EQ(hostCtx[0].sdmaDirty, hostCtx[1].sdmaDirty);
  EXPECT_EQ(hostCtx[0].queueHandles, hostCtxB.queueHandles);
  EXPECT_NE(hostCtx[0].counters, nullptr);
  EXPECT_NE(hostCtx[1].counters, nullptr);
  EXPECT_EQ(hostCtx[1].counters - hostCtx[0].counters, 5);
  EXPECT_EQ(hostCtx[2].counters - hostCtx[1].counters, 5);

  plugin_.destroyContext(ginCtx);
  plugin_.destroyContext(ginCtxB);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// AICOMRCCL-2339: destroy releases the nContexts-slot GPU context array, the
// counter span, and every logical context's bound peer table, but not the SDMA
// queues and dirty word the connection owns.
TEST_F(GinAnvilPluginTest, DestroyContext_ReleasesEveryLogicalContextAllocation) {
  constexpr int kContexts = 3;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();

  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  cfg.nSignals = 2;
  cfg.nCounters = 5;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);
  char arena[8192] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, kContexts, 2), ncclSuccess);

  ncclGinAnvilSdmaGPUContext hostCtx[kContexts]{};
  ASSERT_EQ(hipMemcpy(hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  std::vector<const void*> owned = {devHandle->handle, hostCtx[0].counters};
  for (const auto& ctx : hostCtx) owned.push_back(ctx.signal_remote_addrs);
  for (const void* p : owned) EXPECT_TRUE(GinAnvilPluginStubs::IsLiveHipAllocation(p)) << p;
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount() - hipAllocsBefore, static_cast<int>(owned.size()));
  ASSERT_TRUE(GinAnvilPluginStubs::IsLiveHipAllocation(hostCtx[0].queueHandles));
  ASSERT_TRUE(GinAnvilPluginStubs::IsLiveHipAllocation(hostCtx[0].sdmaDirty));

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  for (const void* p : owned) EXPECT_FALSE(GinAnvilPluginStubs::IsLiveHipAllocation(p)) << p;
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);
  EXPECT_TRUE(GinAnvilPluginStubs::IsLiveHipAllocation(hostCtx[0].queueHandles));
  EXPECT_TRUE(GinAnvilPluginStubs::IsLiveHipAllocation(hostCtx[0].sdmaDirty));

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G15: dereg null, progress, queryLastError.
TEST_F(GinAnvilPluginTest, Misc_NoOpPaths) {
  EXPECT_EQ(plugin_.deregMrSym(nullptr, nullptr), ncclSuccess);
  EXPECT_EQ(plugin_.destroyContext(nullptr), ncclSuccess);
  bool hasError = true;
  EXPECT_EQ(plugin_.queryLastError(nullptr, &hasError), ncclSuccess);
  EXPECT_FALSE(hasError);
  EXPECT_EQ(plugin_.ginProgress(nullptr), ncclSuccess);
}

// G16: the SDMA channel count is forced to 1; NCCL_GIN_ANVIL_SDMA_NUM_CHANNELS is
// no longer honored. Even with the (now-ignored) env set to a former multi-channel
// value, connect + createContext must bring the context up with numChannels == 1.
TEST_F(GinAnvilPluginTest, Connect_NumChannelsForcedSingle) {
  ScopedEnvVar ch("NCCL_GIN_ANVIL_SDMA_NUM_CHANNELS", "4");
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ASSERT_NE(coll, nullptr);

  ncclGinConfig_t cfg{};
  cfg.nSignals = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  ncclGinAnvilSdmaGPUContext hostCtx{};
  ASSERT_EQ(hipMemcpy(&hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(hostCtx.numChannels, 1);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G17: bind signals — LSA flat addr resolution fails.
TEST_F(GinAnvilPluginTest, BindSignals_LsaResolveFail) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  GinAnvilPluginStubs::SetLsaAddrFail(true);
  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 1), ncclSystemError);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G18: one communicator registers many windows on the LSA path.
TEST_F(GinAnvilPluginTest, RegMrSym_LsaManyBuffers) {
  constexpr int kBuffers = 40;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();

  std::vector<void*> mhandles;
  for (int i = 0; i < kBuffers; ++i) {
    void* data = reinterpret_cast<void*>(static_cast<uintptr_t>(0x50000000ULL + i * 0x10000ULL));
    void* mhandle = nullptr;
    void* ginHandle = nullptr;
    ASSERT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mhandle, &ginHandle), ncclSuccess) << "buffer " << i;
    mhandles.push_back(mhandle);
  }
  for (void* mhandle : mhandles) EXPECT_EQ(plugin_.deregMrSym(coll, mhandle), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G19: closeColl tears down SDMA handle after successful bind.
TEST_F(GinAnvilPluginTest, CloseColl_AfterSignalBind) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 1), ncclSuccess);

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);
  plugin_.finalize(ictx);
}

// Fabric registration is collective, so when a peer did not opt in
// (RCCL_GIN_ANVIL_FABRIC_MEM) or is not capable, this rank registers through
// LSA with it.
TEST_F(GinAnvilPluginTest, Connect_FabricMemNeedsEveryRank) {
  GinAnvilPluginStubs::SetUseFabricMem(true);
  setupFabricComm(2);
  const int votes[2] = {1, 0};
  GinAnvilPluginStubs::SetBootstrapIntResult(votes, 2);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);

  // The LSA path is the one that resolves an LSA address, so failing that
  // resolution proves the fabric path was not taken.
  GinAnvilPluginStubs::SetLsaAddrFail(true);
  void* data = reinterpret_cast<void*>(0x80001000ULL);
  void* mh = nullptr;
  void* gh = nullptr;
  EXPECT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh, &gh), ncclSystemError);
  ncclGinAnvilFabricTestState st{};
  ncclGinAnvilPluginTestFabricState(coll, data, &st);
  EXPECT_EQ(st.entries, 0u);
  EXPECT_EQ(GinAnvilPluginStubs::LiveFabricHandlers(), 0);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// Ranks can disagree on capability (cuMem, clique), so the vote cannot depend on
// it: every connect runs the same collectives whether or not this rank is
// capable, and a rank that is not capable votes no.
TEST_F(GinAnvilPluginTest, Connect_FabricMemVoteRunsWhateverTheCapability) {
  setupFabricComm(2);
  void* ictx = nullptr;
  initCtx(&ictx);
  int calls[2] = {};
  for (int capable = 0; capable < 2; ++capable) {
    GinAnvilPluginStubs::SetFabricMemCapable(capable != 0);
    const int before = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
    void* coll = nullptr;
    connectColl(ictx, &coll, 2);
    calls[capable] = GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - before;
    EXPECT_EQ(plugin_.closeColl(coll), ncclSuccess);
  }
  EXPECT_EQ(calls[1], calls[0]);
  plugin_.finalize(ictx);
}

TEST_F(GinAnvilPluginTest, RegMrSym_FabricRefcountAndExchangeFail) {
  GinAnvilPluginStubs::SetUseFabricMem(true);
  GinAnvilPluginStubs::SetFabricVmmQueryOk(true);
  GinAnvilPluginStubs::SetFabricRetainOk(true);
  // Peer 0 is the VMM base plus the byte offset of `data` inside it. Peer 1
  // adds the stride, so dropping `+ offset` or ignoring the stride fails.
  const uintptr_t peerBase = 0x80000000ULL;
  const size_t peerStride = 0x2000;
  GinAnvilPluginStubs::SetFabricPeerBase(reinterpret_cast<void*>(peerBase));
  GinAnvilPluginStubs::SetFabricPeerStride(peerStride);
  // Fabric registration runs only when the GIN team spans the whole communicator.
  setupFabricComm(2);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);

  void* data = reinterpret_cast<void*>(0x80001000ULL);
  const uintptr_t offset = reinterpret_cast<uintptr_t>(data) - peerBase;

  // Expects `entries` published buffers, `refcount` references on `data`, and
  // `live` stub handlers.
  auto expectFabric = [&](size_t entries, int refcount, int live) {
    ncclGinAnvilFabricTestState st{};
    ncclGinAnvilPluginTestFabricState(coll, data, &st);
    EXPECT_EQ(st.entries, entries);
    EXPECT_EQ(st.refcount, refcount);
    EXPECT_EQ(GinAnvilPluginStubs::LiveFabricHandlers(), live);
  };

  // A failed exchange publishes nothing, and FabricSetupGuard deletes the
  // handler it allocated. The rank still joins the publish vote, so the
  // allgathers are the fabric vote, the setup vote, and that one check.
  GinAnvilPluginStubs::SetFabricExchangeFail(true);
  void* mhFail = nullptr;
  void* ghFail = nullptr;
  const int gathersBeforeFail = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  EXPECT_NE(plugin_.regMrSym(coll, data, 4096, 0, 0, &mhFail, &ghFail), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - gathersBeforeFail, 3);
  EXPECT_EQ(GinAnvilPluginStubs::GetFabricExchangeCalls(), 1);
  GinAnvilPluginStubs::SetFabricExchangeFail(false);
  {
    SCOPED_TRACE("after failed exchange");
    expectFabric(0, 0, 0);
  }

  void* mh1 = nullptr;
  void* gh1 = nullptr;
  void* mh2 = nullptr;
  void* gh2 = nullptr;
  // First registration: the fabric vote, the setup vote and the publish vote.
  const int gathersBeforeFirst = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  ASSERT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh1, &gh1), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - gathersBeforeFirst, 3);
  {
    SCOPED_TRACE("after first registration");
    expectFabric(1, 1, 1);
    ncclGinAnvilSdmaMemHandle devMh{};
    ASSERT_EQ(hipMemcpy(&devMh, gh1, sizeof(devMh), hipMemcpyDeviceToHost), hipSuccess);
    ASSERT_NE(devMh.remote_vas, nullptr);
    uintptr_t peers[2] = {};
    ASSERT_EQ(hipMemcpy(peers, reinterpret_cast<void*>(devMh.remote_vas), sizeof(peers), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_EQ(peers[0], peerBase + offset);
    EXPECT_EQ(peers[0], reinterpret_cast<uintptr_t>(data));
    EXPECT_EQ(peers[1], peerBase + peerStride + offset);
  }
  // The second registration of the same buffer reuses the published handler:
  // the fabric vote plus the publish vote, and no exchange.
  const int gathersBeforeSecond = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  const int exchangesBeforeSecond = GinAnvilPluginStubs::GetFabricExchangeCalls();
  ASSERT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh2, &gh2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - gathersBeforeSecond, 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetFabricExchangeCalls(), exchangesBeforeSecond);
  EXPECT_NE(mh1, mh2);
  {
    SCOPED_TRACE("after second registration");
    expectFabric(1, 2, 1);
  }
  EXPECT_EQ(plugin_.deregMrSym(coll, mh1), ncclSuccess);
  {
    SCOPED_TRACE("after first deregistration");
    expectFabric(1, 1, 1);
  }
  // Dropping the last reference erases the buffer and deletes the handler.
  EXPECT_EQ(plugin_.deregMrSym(coll, mh2), ncclSuccess);
  {
    SCOPED_TRACE("after last deregistration");
    expectFabric(0, 0, 0);
  }
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// A local VMM-query, retain, or addSelf failure is carried into the collective
// vote. Returning before that vote would leave peers blocked in the allgather.
TEST_F(GinAnvilPluginTest, RegMrSym_FabricLocalFailureStillVotes) {
  GinAnvilPluginStubs::SetUseFabricMem(true);
  mockComm_.comm.nRanks = 1;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);

  void* data = reinterpret_cast<void*>(0x80001000ULL);
  auto expectVoteThenFail = [&](const char* label, int allgathers) {
    const int before = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
    void* mh = nullptr;
    void* gh = nullptr;
    EXPECT_NE(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh, &gh), ncclSuccess) << label;
    EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - before, allgathers) << label;
    EXPECT_EQ(GinAnvilPluginStubs::LiveFabricHandlers(), 0) << label;
  };

  // Query failure is the fabric vote itself: one allgather, then return.
  GinAnvilPluginStubs::SetFabricVmmQueryOk(false);
  expectVoteThenFail("vmm query", 1);
  GinAnvilPluginStubs::SetFabricVmmQueryOk(true);

  // Retain and addSelf fail after that vote, so the setup vote is a second allgather.
  GinAnvilPluginStubs::SetFabricRetainOk(false);
  expectVoteThenFail("retain", 2);
  GinAnvilPluginStubs::SetFabricRetainOk(true);

  GinAnvilPluginStubs::SetFabricAddSelfFail(true);
  expectVoteThenFail("addSelf", 2);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// A peer that fails setup must keep this rank out of exchangeMemPtrs. The
// scripted vote is the setup vote; returning before it would desynchronize
// the collective inside the exchange.
TEST_F(GinAnvilPluginTest, RegMrSym_FabricPeerSetupFailureSkipsExchange) {
  GinAnvilPluginStubs::SetUseFabricMem(true);
  GinAnvilPluginStubs::SetFabricVmmQueryOk(true);
  GinAnvilPluginStubs::SetFabricRetainOk(true);
  setupFabricComm(2);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);

  const int setupVote[2] = {1, 0};
  GinAnvilPluginStubs::SetBootstrapIntResult(setupVote, 2);
  const int gathersBefore = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  void* data = reinterpret_cast<void*>(0x80001000ULL);
  void* mh = nullptr;
  void* gh = nullptr;
  EXPECT_NE(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh, &gh), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - gathersBefore, 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetFabricExchangeCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::LiveFabricHandlers(), 0);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// This rank publishes, then the publish vote reports a peer failure. The
// buffer and the device allocations from the partial publish are dropped here;
// the peer is responsible for its own rollback.
TEST_F(GinAnvilPluginTest, RegMrSym_FabricPeerRejectsAfterPublish_RollsBack) {
  GinAnvilPluginStubs::SetUseFabricMem(true);
  GinAnvilPluginStubs::SetFabricVmmQueryOk(true);
  GinAnvilPluginStubs::SetFabricRetainOk(true);
  GinAnvilPluginStubs::SetFabricPeerBase(reinterpret_cast<void*>(0x80000000ULL));
  setupFabricComm(2);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);

  const int setupYes[2] = {1, 1};
  const int peerNo[2] = {1, 0};
  GinAnvilPluginStubs::SetBootstrapIntResult(setupYes, 2);
  GinAnvilPluginStubs::SetBootstrapIntResult(peerNo, 2);

  void* data = reinterpret_cast<void*>(0x80001000ULL);
  const int hipBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();
  const int hipAllocsBefore = GinAnvilPluginStubs::GetHipAllocationCalls();
  const int gathersBefore = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  void* mh = nullptr;
  void* gh = nullptr;
  EXPECT_NE(plugin_.regMrSym(coll, data, 4096, 0, 0, &mh, &gh), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - gathersBefore, 3);
  EXPECT_EQ(GinAnvilPluginStubs::GetFabricExchangeCalls(), 1);
  // devHandle and remote_vas_dev: the rank published before the vote failed.
  EXPECT_EQ(GinAnvilPluginStubs::GetHipAllocationCalls() - hipAllocsBefore, 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipBefore);
  {
    ncclGinAnvilFabricTestState st{};
    ncclGinAnvilPluginTestFabricState(coll, data, &st);
    EXPECT_EQ(st.entries, 0u);
    EXPECT_EQ(st.refcount, 0);
  }
  EXPECT_EQ(GinAnvilPluginStubs::LiveFabricHandlers(), 0);

  // The rollback left the rank able to register the same buffer.
  void* mhOk = nullptr;
  void* ghOk = nullptr;
  ASSERT_EQ(plugin_.regMrSym(coll, data, 4096, 0, 0, &mhOk, &ghOk), ncclSuccess);
  {
    ncclGinAnvilFabricTestState st{};
    ncclGinAnvilPluginTestFabricState(coll, data, &st);
    EXPECT_EQ(st.entries, 1u);
    EXPECT_EQ(st.refcount, 1);
  }
  EXPECT_EQ(plugin_.deregMrSym(coll, mhOk), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::LiveFabricHandlers(), 0);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G20: a GIN team wider than the LSA team fails registration. On the first rank of
// an LSA team, GIN peer 1 would point past the end of a one-slot LSA window.
TEST_F(GinAnvilPluginTest, BindSignals_GinPeerPastLsaWindowFailsRegistration) {
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 1;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclInvalidUsage);
  expectSignalsUnbound(devHandle);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// The MI300X CPX shape from AICOMRCCL-2706, scaled down: four ranks in two LSA teams
// of two, seen from world rank 2 (lsaSelf 0). GIN peers 0 and 1 would point before
// the start of this rank's LSA window.
TEST_F(GinAnvilPluginTest, BindSignals_GinPeerBeforeLsaWindowFailsRegistration) {
  GinAnvilPluginStubs::SetBootstrapNranks(4);
  mockComm_.get()->rank = 2;
  mockComm_.get()->nRanks = 4;
  mockComm_.get()->devrState.lsaTeamSelf = mockComm_.get()->devrState.lsaDomainSelf = 0;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
  mockComm_.lsaRanks[0] = 2;
  mockComm_.lsaRanks[1] = 3;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 4, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 4;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 4), ncclInvalidUsage);
  expectSignalsUnbound(devHandle);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// Conn-check also skips independently when its rank-indexed probe would exceed
// the signal slot.
TEST_F(GinAnvilPluginTest, ConnCheck_SkippedWhenSignalSlotTooSmall) {
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 1), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// Under NCCL_GIN_CONNECTION_RAIL the GIN peers are ranks on other hosts. Two hosts of
// two ranks, seen from world rank 0: rail peer 1 is world rank 2, but LSA slot 1 is
// world rank 1, so registration fails even though nRanks == lsaSize.
TEST_F(GinAnvilPluginTest, BindSignals_RailGinTeamFailsRegistration) {
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  mockComm_.get()->contiguousRanksPerHost = 2;
  mockComm_.get()->nRanks = 4;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclInvalidUsage);
  expectSignalsUnbound(devHandle);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// The span-base probe allgathers over comm->bootstrap, which writes one slot per
// world rank. Under NCCL_GIN_CONNECTION_RAIL the world is wider than the GIN team,
// so a buffer sized by the GIN team would be overrun. A wider rail team would fail
// registration, so this uses one host of 8 ranks, where the rail team is this rank.
TEST_F(GinAnvilPluginTest, BindSignals_SpanBaseProbeSizedForWorldRanks) {
  constexpr int kWorldRanks = 8;
  mockComm_.get()->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  mockComm_.get()->contiguousRanksPerHost = kWorldRanks;
  mockComm_.get()->nRanks = kWorldRanks;
  mockComm_.get()->rank = 5;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = kWorldRanks;
  mockComm_.get()->devrState.lsaTeamSelf = mockComm_.get()->devrState.lsaDomainSelf = 5;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  GinAnvilPluginStubs::SetBootstrapNranks(kWorldRanks);
  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastWideAllGatherSize(), static_cast<int>(sizeof(uintptr_t)));
  EXPECT_EQ(GinAnvilPluginStubs::GetWideAllGatherOverruns(), 0);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G21: conn-check inject-fail env aborts bind when nRanks>=2.
TEST_F(GinAnvilPluginTest, ConnCheck_InjectFailRankAbortsBind) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetConnCheckMissingCalls(-1);

  ScopedEnvVar inj("NCCL_GIN_ANVIL_SDMA_CONN_INJECT_FAIL_RANK", "0");
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 3);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G22: conn-check bypassed when NCCL_GIN_ANVIL_SDMA_CONN_CHECK=0.
TEST_F(GinAnvilPluginTest, ConnCheck_EnvBypassSkipsGate) {
  ScopedEnvVar bypass("NCCL_GIN_ANVIL_SDMA_CONN_CHECK", "0");
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  GinAnvilPluginStubs::SetConnCheckMissingCalls(-1);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

TEST_F(GinAnvilPluginTest, ConnCheck_InconsistentEnvBypassFailsCollectively) {
  ScopedEnvVar bypass("NCCL_GIN_ANVIL_SDMA_CONN_CHECK", "0");
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  const int setupStates[2] = {1, 0};
  GinAnvilPluginStubs::SetBootstrapIntResult(setupStates, 2);
  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// G23: healthy connectivity traverses the gate and succeeds.
TEST_F(GinAnvilPluginTest, ConnCheck_HealthyConnectivitySucceeds) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// AICOMRCCL-2339: binding a context with nContexts=3 must cost one local-base
// allgather, not one per logical context. The conn-check counts below would also
// hold with a per-context conn-check, because the first call marks the comm as
// checked and the rest skip. BindSignals_SkippedConnCheckStillRunsOncePerSpan
// pins the per-span conn-check placement.
TEST_F(GinAnvilPluginTest, BindSignals_CommWideCollectivesRunOncePerSpan) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 8), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nContexts = 3;
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  // connectColl runs the factory allgather; only the bind path is under test.
  const int allGathersBeforeBind = GinAnvilPluginStubs::GetBootstrapAllGatherCalls();
  const int intraNodeBeforeBind = GinAnvilPluginStubs::GetIntraNodeAllGatherCalls();

  char arena[8192] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 3, 2), ncclSuccess);

  EXPECT_EQ(GinAnvilPluginStubs::GetBootstrapAllGatherCalls() - allGathersBeforeBind, 1);
  // One conn-check, which costs two LSA allgathers: the setup state exchange and
  // the missing-count exchange of its single attempt.
  EXPECT_EQ(GinAnvilPluginStubs::GetIntraNodeAllGatherCalls() - intraNodeBeforeBind, 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  // All three contexts are still bound to their own stripe.
  ncclGinAnvilSdmaGPUContext hostCtx[3]{};
  ASSERT_EQ(hipMemcpy(hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(hostCtx[1].signals - hostCtx[0].signals, 2);
  EXPECT_EQ(hostCtx[2].signals - hostCtx[1].signals, 2);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// The skip path returns before the comm is marked as checked, so a per-context
// conn-check call would repeat its setup allgather nContexts times.
TEST_F(GinAnvilPluginTest, BindSignals_SkippedConnCheckStillRunsOncePerSpan) {
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 4;  // != nRanks, so the gate skips

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nContexts = 3;
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  const int intraNodeBeforeBind = GinAnvilPluginStubs::GetIntraNodeAllGatherCalls();

  char arena[8192] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 3, 2), ncclSuccess);

  EXPECT_EQ(GinAnvilPluginStubs::GetIntraNodeAllGatherCalls() - intraNodeBeforeBind, 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

TEST_F(GinAnvilPluginTest, ConnCheck_NonNumericEnvValueKeepsGateEnabled) {
  ScopedEnvVar enabled("NCCL_GIN_ANVIL_SDMA_CONN_CHECK", "true");
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

TEST_F(GinAnvilPluginTest, ConnCheck_DedupUsesCommObjectNotSharedHash) {
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  auto secondComm = std::make_unique<GinAnvilMockComm>();
  secondComm->comm.commHash = mockComm_.get()->commHash;

  void* rawFirstLsa = nullptr;
  void* rawSecondLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawFirstLsa, sizeof(uint64_t) * 2), hipSuccess);
  ASSERT_EQ(hipMalloc(&rawSecondLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation firstLsa(rawFirstLsa);
  HipAllocation secondLsa(rawSecondLsa);

  void* firstInit = nullptr;
  initCtx(&firstInit);
  void* firstColl = nullptr;
  connectColl(firstInit, &firstColl, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* firstGin = nullptr;
  ncclNetDeviceHandle_v11_t* firstHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(firstColl, &cfg, &firstGin, &firstHandle), ncclSuccess);
  GinAnvilPluginStubs::SetLsaSelfAddr(firstLsa.get());
  char firstArena[4096] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), firstArena, 0, 1, 2), ncclSuccess);

  void* secondInit = nullptr;
  ASSERT_EQ(plugin_.init(&secondInit, 0, nullptr), ncclSuccess);
  ncclGinAnvilSetInitContext(secondInit, secondComm->get());
  void* secondColl = nullptr;
  connectColl(secondInit, &secondColl, 2);
  void* secondGin = nullptr;
  ncclNetDeviceHandle_v11_t* secondHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(secondColl, &cfg, &secondGin, &secondHandle), ncclSuccess);
  GinAnvilPluginStubs::SetLsaSelfAddr(secondLsa.get());
  char secondArena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(secondComm->get(), secondArena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 2);

  plugin_.destroyContext(firstGin);
  plugin_.destroyContext(secondGin);
  plugin_.closeColl(firstColl);
  plugin_.closeColl(secondColl);
  plugin_.finalize(firstInit);
  plugin_.finalize(secondInit);
}

// G24: a transient miss retries with a new stamp and then succeeds.
TEST_F(GinAnvilPluginTest, ConnCheck_TransientMissRetries) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetConnCheckMissingCalls(1);
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 2);
  EXPECT_NE(GinAnvilPluginStubs::GetConnCheckWriteStamp(0),
            GinAnvilPluginStubs::GetConnCheckWriteStamp(1));

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// Permanent missing from ginAnvilConnCheck itself (no inject-fail env), so
// production still issues three writes and three verifies.
TEST_F(GinAnvilPluginTest, ConnCheck_VerifyMissingAbortsBind) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetConnCheckMissingCalls(-1);

  void* ictx = nullptr;
  void* coll = nullptr;
  void* ginCtx = nullptr;
  startTwoRankGin(&ictx, &coll, &ginCtx);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 3);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 3);

  stopGin(ictx, coll, ginCtx);
}

// This rank is clean; a peer reports missing via the allgather. Covers the
// collective abort that replicating localMissing would hide.
TEST_F(GinAnvilPluginTest, ConnCheck_PeerReportedMissingAbortsBind) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());

  void* ictx = nullptr;
  void* coll = nullptr;
  void* ginCtx = nullptr;
  startTwoRankGin(&ictx, &coll, &ginCtx);

  const int setupReady[2] = {0, 0};
  const int peerMissing[2] = {0, 1};
  GinAnvilPluginStubs::SetBootstrapIntResult(setupReady, 2);
  for (int attempt = 0; attempt < 3; ++attempt) {
    GinAnvilPluginStubs::SetBootstrapIntResult(peerMissing, 2);
  }

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 3);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 3);

  stopGin(ictx, coll, ginCtx);
}

// Failed bind must un-mark the comm so a later bind retries the gate.
TEST_F(GinAnvilPluginTest, ConnCheck_FailedBindRetriesGate) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetConnCheckMissingCalls(-1);

  void* ictx = nullptr;
  void* coll = nullptr;
  void* ginCtx = nullptr;
  startTwoRankGin(&ictx, &coll, &ginCtx);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 3);

  ASSERT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  ginCtx = nullptr;
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 6);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 6);

  stopGin(ictx, coll, ginCtx);
}

// closeColl must un-mark the set: erase also covers backend-drop paths that
// never reach plugin finalize, so leaving erase only in finalize would leave a
// recycled ncclComm* marked and skip the gate on the next job.
TEST_F(GinAnvilPluginTest, ConnCheck_CloseCollUnmarksCommForReuse) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());

  void* ictx = nullptr;
  void* coll = nullptr;
  void* ginCtx = nullptr;
  startTwoRankGin(&ictx, &coll, &ginCtx);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  ASSERT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  ginCtx = nullptr;
  ASSERT_EQ(plugin_.closeColl(coll), ncclSuccess);
  coll = nullptr;
  // Intentionally skip finalize: closeColl alone must clear the dedup mark.
  // Host finalize still runs plugin finalize for a live backend (AICOMRCCL-2739),
  // but that is a separate erase site and not required for reuse after closeColl.

  connectColl(ictx, &coll, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 2);

  stopGin(ictx, coll, ginCtx);
}

// destroyContext alone must leave the dedup marked: gin_host DevCommFree only
// destroys contexts while the coll stays open, so a second bind on that coll
// must still skip the gate (counters stay at 1/1).
TEST_F(GinAnvilPluginTest, ConnCheck_DestroyContextKeepsDedupOnOpenColl) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());

  void* ictx = nullptr;
  void* coll = nullptr;
  void* ginCtx = nullptr;
  startTwoRankGin(&ictx, &coll, &ginCtx);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  ASSERT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  ginCtx = nullptr;
  // Intentionally skip closeColl: matches ncclGinDevCommFree (destroyContext only).

  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  stopGin(ictx, coll, ginCtx);
}

// A qualifying bind must still run the gate after an earlier ineligible bind on
// the same comm (nSignals < nRanks must not mark the comm checked).
TEST_F(GinAnvilPluginTest, ConnCheck_SkipThenQualifyingBindStillRunsGate) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = 2;

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2);

  ncclGinConfig_t smallCfg{};
  smallCfg.nSignals = 1;
  void* smallGin = nullptr;
  ncclNetDeviceHandle_v11_t* smallHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &smallCfg, &smallGin, &smallHandle), ncclSuccess);
  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 1), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 0);
  ASSERT_EQ(plugin_.destroyContext(smallGin), ncclSuccess);

  ncclGinConfig_t fullCfg{};
  fullCfg.nSignals = 2;
  void* fullGin = nullptr;
  ncclNetDeviceHandle_v11_t* fullHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &fullCfg, &fullGin, &fullHandle), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  stopGin(ictx, coll, fullGin);
}

TEST_F(GinAnvilPluginTest, ConnCheck_UsesLsaTeamForBootstrap) {
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * 2), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  GinAnvilPluginStubs::SetBootstrapNranks(2);
  mockComm_.get()->rank = 1;
  mockComm_.get()->devrState.lsaTeamSelf = mockComm_.get()->devrState.lsaDomainSelf = 1;

  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 2, 1);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 2), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeAllGatherRank(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeAllGatherNranks(), 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeAllGatherRanks(), std::vector<int>({0, 1}));
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeBarrierRank(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeBarrierRanks(), std::vector<int>({0, 1}));

  stopGin(ictx, coll, ginCtx);
}

// NCCL_LSA_TEAM_SIZE=2 on a four-rank node, seen from world rank 2: the LSA domain
// (flat-VA slots) is the whole node, the LSA team (conn-check) is {2, 3}.
static void setLsaTeamNarrowerThanDomain(GinAnvilMockComm& mock, int* teamRanks) {
  ncclComm* comm = mock.get();
  comm->rank = 2;
  comm->nRanks = 4;
  comm->devrState.lsaDomainSelf = 2;
  comm->devrState.lsaDomainSize = 4;
  comm->devrState.lsaDomainRankList = mock.lsaRanks;  // {0, 1, 2, 3}
  teamRanks[0] = 2;
  teamRanks[1] = 3;
  comm->devrState.lsaTeamSelf = 0;
  comm->devrState.lsaTeamSize = 2;
  comm->devrState.lsaTeamRankList = teamRanks;
}

// Peer VAs are slots in the LSA domain's flat VA, so the per-handle remote_vas
// is offset from lsaDomainSelf, not lsaTeamSelf.
TEST_F(GinAnvilPluginTest, RegMrSym_LsaTeamNarrowerThanDomain_PeerVasUseDomainSlots) {
  int teamRanks[2];
  setLsaTeamNarrowerThanDomain(mockComm_, teamRanks);
  const ptrdiff_t stride = (ptrdiff_t)mockComm_.get()->devrState.bigSize;
  const uintptr_t lsaSelf = 0x40000000;
  GinAnvilPluginStubs::SetLsaSelfAddr(reinterpret_cast<void*>(lsaSelf));
  GinAnvilPluginStubs::SetBootstrapNranks(4);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 4, 2);

  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  ASSERT_EQ(plugin_.regMrSym(coll, reinterpret_cast<void*>(0x5000), 4096, 0, 0, &mhandle, &ginHandle), ncclSuccess);

  ncclGinAnvilSdmaMemHandle devMh{};
  ASSERT_EQ(hipMemcpy(&devMh, ginHandle, sizeof(devMh), hipMemcpyDeviceToHost), hipSuccess);
  uintptr_t remoteVas[4] = {};
  ASSERT_EQ(hipMemcpy(remoteVas, devMh.remote_vas, sizeof(remoteVas), hipMemcpyDeviceToHost), hipSuccess);
  for (int pe = 0; pe < 4; pe++) EXPECT_EQ(remoteVas[pe], lsaSelf + (pe - 2) * stride) << "peer " << pe;

  EXPECT_EQ(devMh.baseAddr, lsaSelf);
  EXPECT_EQ(devMh.vmmStride, stride);

  EXPECT_EQ(plugin_.deregMrSym(coll, mhandle), ncclSuccess);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

TEST_F(GinAnvilPluginTest, RegMrSym_LsaZeroSizeFails) {
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll);

  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();
  EXPECT_EQ(plugin_.regMrSym(coll, reinterpret_cast<void*>(0x5000), 0, 0, 0, &mhandle, &ginHandle), ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// An LSA domain of exactly kGinAnvilSingleHostMaxRanks ranks still registers windows.
TEST_F(GinAnvilPluginTest, RegMrSym_LsaAtSingleHostCapRegisters) {
  constexpr int kRanks = kGinAnvilSingleHostMaxRanks;
  mockComm_.comm.nRanks = kRanks;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = kRanks;
  GinAnvilPluginStubs::SetLsaSelfAddr(reinterpret_cast<void*>(0x40000000));
  GinAnvilPluginStubs::SetBootstrapNranks(kRanks);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, kRanks);

  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();
  ASSERT_EQ(plugin_.regMrSym(coll, reinterpret_cast<void*>(0x5000), 4096, 0, 0, &mhandle, &ginHandle), ncclSuccess);
  EXPECT_EQ(plugin_.deregMrSym(coll, mhandle), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// A single-host communicator of exactly kGinAnvilSingleHostMaxRanks ranks binds its signals.
TEST_F(GinAnvilPluginTest, BindSignals_SingleHostAtCapBinds) {
  constexpr int kRanks = kGinAnvilSingleHostMaxRanks;
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * kRanks), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  mockComm_.comm.nRanks = kRanks;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = kRanks;
  GinAnvilPluginStubs::SetBootstrapNranks(kRanks);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, kRanks);
  ncclGinConfig_t cfg{};
  cfg.nSignals = kRanks;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, kRanks), ncclSuccess);
  ncclGinAnvilSdmaGPUContext hostCtx{};
  ASSERT_EQ(hipMemcpy(&hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_NE(hostCtx.signal_remote_addrs, nullptr);

  stopGin(ictx, coll, ginCtx);
}

// Anvil SDMA has not run past kGinAnvilSingleHostMaxRanks ranks on one host, so a
// wider LSA domain fails window registration.
TEST_F(GinAnvilPluginTest, RegMrSym_LsaWiderThanSingleHostCapFails) {
  constexpr int kRanks = kGinAnvilSingleHostMaxRanks + 1;
  mockComm_.comm.nRanks = kRanks;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = kRanks;
  GinAnvilPluginStubs::SetLsaSelfAddr(reinterpret_cast<void*>(0x40000000));
  GinAnvilPluginStubs::SetBootstrapNranks(kRanks);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, kRanks);

  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  const int hipAllocsBefore = GinAnvilPluginStubs::GetLiveHipAllocationCount();
  EXPECT_EQ(plugin_.regMrSym(coll, reinterpret_cast<void*>(0x5000), 4096, 0, 0, &mhandle, &ginHandle),
            ncclSystemError);
  EXPECT_EQ(GinAnvilPluginStubs::GetLiveHipAllocationCount(), hipAllocsBefore);

  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// A single-host communicator wider than kGinAnvilSingleHostMaxRanks fails the signal bind too.
TEST_F(GinAnvilPluginTest, BindSignals_SingleHostWiderThanCapFails) {
  constexpr int kRanks = kGinAnvilSingleHostMaxRanks + 1;
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * kRanks), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  mockComm_.comm.nRanks = kRanks;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = kRanks;
  GinAnvilPluginStubs::SetBootstrapNranks(kRanks);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, kRanks);
  ncclGinConfig_t cfg{};
  cfg.nSignals = kRanks;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, kRanks), ncclSystemError);
  expectSignalsUnbound(devHandle);

  plugin_.destroyContext(ginCtx);
  plugin_.closeColl(coll);
  plugin_.finalize(ictx);
}

// The single-host cap does not apply to a fabric pod: its signals bind past it,
// signal_remote_addrs covers every peer, and the conn-check runs over all of them.
TEST_F(GinAnvilPluginTest, BindSignals_PodWiderThanSingleHostCapBinds) {
  constexpr int kRanks = kGinAnvilSingleHostMaxRanks * 2;
  GinAnvilPluginStubs::SetAnvilReach(static_cast<int>(GinAnvilSdmaReach::FabricPod));
  void* rawDevLsa = nullptr;
  ASSERT_EQ(hipMalloc(&rawDevLsa, sizeof(uint64_t) * kRanks), hipSuccess);
  HipAllocation devLsa(rawDevLsa);
  GinAnvilPluginStubs::SetLsaSelfAddr(devLsa.get());
  mockComm_.comm.nRanks = kRanks;
  mockComm_.get()->devrState.lsaTeamSize = mockComm_.get()->devrState.lsaDomainSize = kRanks;
  const ptrdiff_t stride = (ptrdiff_t)mockComm_.get()->devrState.bigSize;
  GinAnvilPluginStubs::SetBootstrapNranks(kRanks);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, kRanks);
  ncclGinConfig_t cfg{};
  cfg.nSignals = kRanks;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  ASSERT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, kRanks), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 1);
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckVerifyCalls(), 1);

  ncclGinAnvilSdmaGPUContext hostCtx{};
  ASSERT_EQ(hipMemcpy(&hostCtx, devHandle->handle, sizeof(hostCtx), hipMemcpyDeviceToHost), hipSuccess);
  ASSERT_NE(hostCtx.signal_remote_addrs, nullptr);
  std::vector<uintptr_t> peerSignals(kRanks);
  ASSERT_EQ(hipMemcpy(peerSignals.data(), hostCtx.signal_remote_addrs, kRanks * sizeof(uintptr_t),
                      hipMemcpyDeviceToHost),
            hipSuccess);
  const uintptr_t self = reinterpret_cast<uintptr_t>(hostCtx.signals);
  for (int pe = 0; pe < kRanks; pe++) EXPECT_EQ(peerSignals[pe], self + pe * stride) << "peer " << pe;

  stopGin(ictx, coll, ginCtx);
}

// A GIN team covering the node fits the LSA domain, so the signal bind is accepted
// even though the LSA team is narrower; the conn-check collectives still run over
// the LSA team only (and skip, as the GIN team is wider than it).
TEST_F(GinAnvilPluginTest, BindSignals_LsaTeamNarrowerThanDomain_BindUsesDomainConnCheckUsesTeam) {
  int teamRanks[2];
  setLsaTeamNarrowerThanDomain(mockComm_, teamRanks);
  GinAnvilPluginStubs::SetBootstrapNranks(4);
  void* ictx = nullptr;
  initCtx(&ictx);
  void* coll = nullptr;
  connectColl(ictx, &coll, 4, 2);
  ncclGinConfig_t cfg{};
  cfg.nSignals = 4;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll, &cfg, &ginCtx, &devHandle), ncclSuccess);

  char arena[4096] = {};
  EXPECT_EQ(ncclGinAnvilBindResourceWindowSignals(mockComm_.get(), arena, 0, 1, 4), ncclSuccess);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeAllGatherRank(), 0);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeAllGatherNranks(), 2);
  EXPECT_EQ(GinAnvilPluginStubs::GetLastIntraNodeAllGatherRanks(), std::vector<int>({2, 3}));
  EXPECT_EQ(GinAnvilPluginStubs::GetConnCheckWriteCalls(), 0);

  stopGin(ictx, coll, ginCtx);
}

// AICOMRCCL-2739: GinMPIDeviceTests.CommDestroy_FreesAnvilInitContext asserts on
// this count. closeColl is all the pre-fix ncclGinHostFinalize reached, so the
// init context must stay live through it and be released only by finalize.
TEST_F(GinAnvilPluginTest, LiveInitCtx_ReleasedByFinalizeNotCloseColl) {
  const int before = ncclGinAnvilPluginTestLiveInitCtxCount();

  void* ictx = nullptr;
  initCtx(&ictx);
  void* otherIctx = nullptr;
  initCtx(&otherIctx);
  EXPECT_EQ(ncclGinAnvilPluginTestLiveInitCtxCount(), before + 2);

  void* coll = nullptr;
  connectColl(ictx, &coll);
  ASSERT_NE(coll, nullptr);
  ASSERT_EQ(plugin_.closeColl(coll), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilPluginTestLiveInitCtxCount(), before + 2);

  ASSERT_EQ(plugin_.finalize(ictx), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilPluginTestLiveInitCtxCount(), before + 1);
  ASSERT_EQ(plugin_.finalize(otherIctx), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilPluginTestLiveInitCtxCount(), before);
}

TEST_F(GinAnvilPluginTest, LiveInitCtx_FailedInitAndNullFinalizeLeaveCountUnchanged) {
  const int before = ncclGinAnvilPluginTestLiveInitCtxCount();

  void* ictx = nullptr;
  {
    ScopedEnvVar ty("NCCL_GIN_TYPE", "4");
    EXPECT_EQ(plugin_.init(&ictx, 0, nullptr), ncclInternalError);
  }
  GinAnvilPluginStubs::SetProbeResult(0);
  EXPECT_EQ(plugin_.init(&ictx, 0, nullptr), ncclInternalError);
  EXPECT_EQ(ictx, nullptr);
  EXPECT_EQ(ncclGinAnvilPluginTestLiveInitCtxCount(), before);

  EXPECT_EQ(plugin_.finalize(nullptr), ncclSuccess);
  EXPECT_EQ(ncclGinAnvilPluginTestLiveInitCtxCount(), before);
}

}  // namespace RcclUnitTesting
