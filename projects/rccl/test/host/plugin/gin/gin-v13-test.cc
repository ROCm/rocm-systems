/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/gin/gin_v13.cc, the v13-to-current ncclGin_t adapter.

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "nccl_gin.h"
#include "os.h"
#include "proxy.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x13);
ncclGin_v13_t* g_export = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) {
    return nullptr;
  }
  if (!std::strcmp(symbol, "ncclGinPlugin_v13")) {
    return g_export;
  }
  return nullptr;
}

}  // namespace

// gin_v13.cc looks symbols up through ncclOsDlsym; os.h is included above so the rename reaches only gin_v13.cc.
#define ncclOsDlsym FakeDlsym
#include GIN_V13_CC_PATH
#undef ncclOsDlsym

#include "plugin/plugin_compat_test_util.h"

namespace {

// What the v13 createContext was last given.
struct ControlCall {
  void* ctx = nullptr;
  ncclGinConfig_v13_t config = {};
  void** ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t** devHandle = nullptr;
};
ControlCall g_control;

ncclResult_t V13CreateContext(void* collComm, ncclGinConfig_v13_t* config, void** ginCtx,
                              ncclNetDeviceHandle_v11_t** devHandle) {
  g_control.ctx = collComm;
  g_control.config = *config;
  g_control.ginCtx = ginCtx;
  g_control.devHandle = devHandle;
  return ncclInProgress;
}

// A distinct function per member, so a swapped assignment is visible.
#define FAKE [](auto...) { return ncclSuccess; }

class GinV13Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v13", FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE,
               FAKE,       FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE};
    plugin_.connect = plugin_compat_test::RecordConnect;
    plugin_.createContext = V13CreateContext;
    g_export = &plugin_;
    g_dlsyms.clear();
    g_control = {};
  }
  void TearDown() override { g_export = nullptr; }

  ncclGin_v13_t plugin_;
};

#undef FAKE

TEST_F(GinV13Microtest, MissingSymbolReturnsNull) {
  g_export = nullptr;
  EXPECT_EQ(nullptr, getNcclGin_v13(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclGinPlugin_v13"});
}

TEST_F(GinV13Microtest, AdapterUsesTheOtherCallsAsExported) {
  ncclGin_t* gin = getNcclGin_v13(kLib);
  ASSERT_NE(nullptr, gin);
  EXPECT_STREQ("fake-v13", gin->name);
  EXPECT_EQ(plugin_.init, gin->init);
  EXPECT_EQ(plugin_.devices, gin->devices);
  EXPECT_EQ(plugin_.getProperties, gin->getProperties);
  EXPECT_EQ(plugin_.listen, gin->listen);
  EXPECT_EQ(plugin_.regMrSym, gin->regMrSym);
  EXPECT_EQ(plugin_.regMrSymDmaBuf, gin->regMrSymDmaBuf);
  EXPECT_EQ(plugin_.deregMrSym, gin->deregMrSym);
  EXPECT_EQ(plugin_.destroyContext, gin->destroyContext);
  EXPECT_EQ(plugin_.closeColl, gin->closeColl);
  EXPECT_EQ(plugin_.closeListen, gin->closeListen);
  EXPECT_EQ(plugin_.ginProgress, gin->ginProgress);
  EXPECT_EQ(plugin_.queryLastError, gin->queryLastError);
  EXPECT_EQ(plugin_.finalize, gin->finalize);
}

TEST_F(GinV13Microtest, ConnectForwardsEverythingButTheAbortFlag) {
  ncclGin_t* gin = getNcclGin_v13(kLib);
  ASSERT_NE(nullptr, gin);
  plugin_compat_test::ExpectConnectForwardsAllButTheAbortFlag(gin);
}

// v13 predates backendVersion and the peer list, so only the first five config fields carry over.
TEST_F(GinV13Microtest, CreateContextDownConvertsTheConfig) {
  ncclGin_t* gin = getNcclGin_v13(kLib);
  ASSERT_NE(nullptr, gin);
  int peers[2] = {1, 3};
  ncclGinConfig_v15_t config = {};
  config.nSignals = 11;
  config.nCounters = 12;
  config.nContexts = 13;
  config.queueDepth = 14;
  config.trafficClass = 15;
  config.backendVersion = 16;
  config.peerArray = peers;
  config.peerArrayCount = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  EXPECT_EQ(ncclInProgress, gin->createContext(reinterpret_cast<void*>(0x600), &config, &ginCtx, &devHandle));
  EXPECT_EQ(reinterpret_cast<void*>(0x600), g_control.ctx);
  EXPECT_EQ(11, g_control.config.nSignals);
  EXPECT_EQ(12, g_control.config.nCounters);
  EXPECT_EQ(13, g_control.config.nContexts);
  EXPECT_EQ(14, g_control.config.queueDepth);
  EXPECT_EQ(15, g_control.config.trafficClass);
  EXPECT_EQ(&ginCtx, g_control.ginCtx);
  EXPECT_EQ(&devHandle, g_control.devHandle);
}

// v13 has no properties call: every v13 plugin gets strong and VA signals and NCCL's default barrier.
TEST_F(GinV13Microtest, GinPropertiesReportBothSignalKindsAndTheDefaultBarrier) {
  ncclGin_t* gin = getNcclGin_v13(kLib);
  ASSERT_NE(nullptr, gin);
  ncclGinProperties_t props;
  std::memset(&props, 0, sizeof(props));
  props.barrierOptions = NCCL_GIN_BARRIER_SIGNAL_EFFICIENT;
  EXPECT_EQ(ncclSuccess, gin->getGinProperties(&props));
  EXPECT_TRUE(props.supportsStrongSignals);
  EXPECT_TRUE(props.supportsVASignals);
  EXPECT_EQ(NCCL_GIN_BARRIER_DEFAULT, props.barrierOptions);
}

}  // namespace
