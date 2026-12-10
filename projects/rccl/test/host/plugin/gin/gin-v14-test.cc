/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the v14-to-current ncclGin_t adapter (gin_v14.cc) and the v15 loader (gin_v15.cc).

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <cstring>
#include <string>
#include <vector>

#include "nccl_gin.h"
#include "proxy.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x14);
ncclGin_v14_t* g_exportV14 = nullptr;
ncclGin_v15_t* g_exportV15 = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) {
    return nullptr;
  }
  if (!std::strcmp(symbol, "ncclGinPlugin_v14")) {
    return g_exportV14;
  }
  if (!std::strcmp(symbol, "ncclGinPlugin_v15")) {
    return g_exportV15;
  }
  return nullptr;
}

}  // namespace

// Both units call dlsym directly; their headers are included above so the rename reaches only them.
#define dlsym FakeDlsym
#include GIN_V14_CC_PATH
#include GIN_V15_CC_PATH
#undef dlsym

#include "plugin/plugin_compat_test_util.h"

namespace {

// What the v14 createContext and getGinProperties were last given, and what they answer.
struct ControlCall {
  void* ctx = nullptr;
  ncclGinConfig_v14_t config = {};
  void** ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t** devHandle = nullptr;
  ncclGinProperties_v14_t props = {};
  ncclResult_t propsResult = ncclSuccess;
};
ControlCall g_control;

ncclResult_t V14CreateContext(void* collComm, ncclGinConfig_v14_t* config, void** ginCtx,
                              ncclNetDeviceHandle_v11_t** devHandle) {
  g_control.ctx = collComm;
  g_control.config = *config;
  g_control.ginCtx = ginCtx;
  g_control.devHandle = devHandle;
  return ncclInProgress;
}

ncclResult_t V14GetGinProperties(ncclGinProperties_v14_t* props) {
  if (g_control.propsResult != ncclSuccess) {
    return g_control.propsResult;
  }
  *props = g_control.props;
  return ncclSuccess;
}

// A distinct function per member, so a swapped assignment is visible.
#define FAKE [](auto...) { return ncclSuccess; }

class GinV14Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v14", FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE,
               FAKE,       FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE};
    plugin_.connect = plugin_compat_test::RecordConnect;
    plugin_.createContext = V14CreateContext;
    plugin_.getGinProperties = V14GetGinProperties;
    g_exportV14 = &plugin_;
    g_dlsyms.clear();
    g_control = {};
  }
  void TearDown() override { g_exportV14 = nullptr; }

  // Fills every field with ones first, so a field the adapter forgets to write is visible.
  static ncclGinProperties_t PoisonedProperties() {
    ncclGinProperties_t props;
    std::memset(&props, 0xff, sizeof(props));
    return props;
  }

  ncclGin_v14_t plugin_;
};

#undef FAKE

TEST_F(GinV14Microtest, MissingSymbolReturnsNull) {
  g_exportV14 = nullptr;
  EXPECT_EQ(nullptr, getNcclGin_v14(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclGinPlugin_v14"});
}

TEST_F(GinV14Microtest, AdapterUsesTheOtherCallsAsExported) {
  ncclGin_t* gin = getNcclGin_v14(kLib);
  ASSERT_NE(nullptr, gin);
  EXPECT_STREQ("fake-v14", gin->name);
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

// connect gained an abort flag in v15; v14 has none, so the adapter drops it and forwards the rest.
TEST_F(GinV14Microtest, ConnectForwardsEverythingButTheAbortFlag) {
  ncclGin_t* gin = getNcclGin_v14(kLib);
  ASSERT_NE(nullptr, gin);
  plugin_compat_test::ExpectConnectForwardsAllButTheAbortFlag(gin);
}

// v15 swaps the rank stride for a peer list: v14 keeps the other six fields and gets every rank (rankStride 1).
TEST_F(GinV14Microtest, CreateContextDownConvertsTheConfig) {
  ncclGin_t* gin = getNcclGin_v14(kLib);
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
  EXPECT_EQ(16, g_control.config.backendVersion);
  EXPECT_EQ(1, g_control.config.rankStride);
  EXPECT_EQ(&ginCtx, g_control.ginCtx);
  EXPECT_EQ(&devHandle, g_control.devHandle);
}

// v14 has no barrier preference, so the adapter reports NCCL's default barrier next to the two signal flags.
TEST_F(GinV14Microtest, GinPropertiesCopyTheSignalFlagsAndDefaultTheBarrier) {
  ncclGin_t* gin = getNcclGin_v14(kLib);
  ASSERT_NE(nullptr, gin);
  g_control.props.supportsStrongSignals = true;
  g_control.props.supportsVASignals = false;
  ncclGinProperties_t props = PoisonedProperties();
  EXPECT_EQ(ncclSuccess, gin->getGinProperties(&props));
  EXPECT_TRUE(props.supportsStrongSignals);
  EXPECT_FALSE(props.supportsVASignals);
  EXPECT_EQ(NCCL_GIN_BARRIER_DEFAULT, props.barrierOptions);

  g_control.props.supportsStrongSignals = false;
  g_control.props.supportsVASignals = true;
  props = PoisonedProperties();
  EXPECT_EQ(ncclSuccess, gin->getGinProperties(&props));
  EXPECT_FALSE(props.supportsStrongSignals);
  EXPECT_TRUE(props.supportsVASignals);
  EXPECT_EQ(NCCL_GIN_BARRIER_DEFAULT, props.barrierOptions);
}

TEST_F(GinV14Microtest, GinPropertiesReturnThePluginError) {
  ncclGin_t* gin = getNcclGin_v14(kLib);
  ASSERT_NE(nullptr, gin);
  g_control.propsResult = ncclSystemError;
  ncclGinProperties_t props = PoisonedProperties();
  EXPECT_EQ(ncclSystemError, gin->getGinProperties(&props));
}

class GinV15LoaderMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {};
    plugin_.name = "fake-v15";
    g_exportV15 = &plugin_;
    g_dlsyms.clear();
  }
  void TearDown() override { g_exportV15 = nullptr; }

  ncclGin_v15_t plugin_;
};

TEST_F(GinV15LoaderMicrotest, MissingSymbolReturnsNull) {
  g_exportV15 = nullptr;
  EXPECT_EQ(nullptr, getNcclGin_v15(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclGinPlugin_v15"});
}

// v15 is the current ncclGin_t, so the export is used as is, with no adapter in between.
TEST_F(GinV15LoaderMicrotest, ExportIsUsedWithoutAnAdapter) {
  EXPECT_EQ(&plugin_, getNcclGin_v15(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclGinPlugin_v15"});
}

}  // namespace
