/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the v16-to-current ncclRma_t adapter (rma_v16.cc) and the v17 loader (rma_v17.cc).

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <cstring>
#include <string>
#include <vector>

#include "nccl_rma.h"
#include "proxy.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x16);
ncclRma_v16_t* g_exportV16 = nullptr;
ncclRma_v17_t* g_exportV17 = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) {
    return nullptr;
  }
  if (!std::strcmp(symbol, "ncclRmaPlugin_v16")) {
    return g_exportV16;
  }
  if (!std::strcmp(symbol, "ncclRmaPlugin_v17")) {
    return g_exportV17;
  }
  return nullptr;
}

}  // namespace

// Both units call dlsym directly; their headers are included above so the rename reaches only them.
#define dlsym FakeDlsym
#include RMA_V16_CC_PATH
#include RMA_V17_CC_PATH
#undef dlsym

#include "plugin/plugin_compat_test_util.h"

namespace {

// What the v16 createContext was last given.
struct ControlCall {
  void* ctx = nullptr;
  ncclRmaConfig_v16_t config = {};
  void** rmaCtx = nullptr;
};
ControlCall g_control;

ncclResult_t V16CreateContext(void* collComm, ncclRmaConfig_v16_t* config, void** rmaCtx) {
  g_control.ctx = collComm;
  g_control.config = *config;
  g_control.rmaCtx = rmaCtx;
  return ncclInProgress;
}

// A distinct function per member, so a swapped assignment is visible.
#define FAKE [](auto...) { return ncclSuccess; }

class RmaV16Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v16", FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE,
               FAKE,       FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE};
    plugin_.connect = plugin_compat_test::RecordConnect;
    plugin_.createContext = V16CreateContext;
    g_exportV16 = &plugin_;
    g_dlsyms.clear();
    g_control = {};
  }
  void TearDown() override { g_exportV16 = nullptr; }

  ncclRma_v16_t plugin_;
};

#undef FAKE

TEST_F(RmaV16Microtest, MissingSymbolReturnsNull) {
  g_exportV16 = nullptr;
  EXPECT_EQ(nullptr, getNcclRma_v16(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclRmaPlugin_v16"});
}

TEST_F(RmaV16Microtest, AdapterUsesTheOtherCallsAsExported) {
  ncclRma_t* rma = getNcclRma_v16(kLib);
  ASSERT_NE(nullptr, rma);
  EXPECT_STREQ("fake-v16", rma->name);
  EXPECT_EQ(plugin_.init, rma->init);
  EXPECT_EQ(plugin_.devices, rma->devices);
  EXPECT_EQ(plugin_.getRmaProperties, rma->getRmaProperties);
  EXPECT_EQ(plugin_.getProperties, rma->getProperties);
  EXPECT_EQ(plugin_.listen, rma->listen);
  EXPECT_EQ(plugin_.regMrSym, rma->regMrSym);
  EXPECT_EQ(plugin_.regMrSymDmaBuf, rma->regMrSymDmaBuf);
  EXPECT_EQ(plugin_.deregMrSym, rma->deregMrSym);
  EXPECT_EQ(plugin_.destroyContext, rma->destroyContext);
  EXPECT_EQ(plugin_.closeColl, rma->closeColl);
  EXPECT_EQ(plugin_.closeListen, rma->closeListen);
  EXPECT_EQ(plugin_.iput, rma->iput);
  EXPECT_EQ(plugin_.iputSignal, rma->iputSignal);
  EXPECT_EQ(plugin_.iget, rma->iget);
  EXPECT_EQ(plugin_.iflush, rma->iflush);
  EXPECT_EQ(plugin_.test, rma->test);
  EXPECT_EQ(plugin_.rmaProgress, rma->rmaProgress);
  EXPECT_EQ(plugin_.queryLastError, rma->queryLastError);
  EXPECT_EQ(plugin_.finalize, rma->finalize);
}

// connect gained an abort flag in v17; v16 has none, so the adapter drops it and forwards the rest.
TEST_F(RmaV16Microtest, ConnectForwardsEverythingButTheAbortFlag) {
  ncclRma_t* rma = getNcclRma_v16(kLib);
  ASSERT_NE(nullptr, rma);
  plugin_compat_test::ExpectConnectForwardsAllButTheAbortFlag(rma);
}

// v17 swaps the rank stride for a peer list: v16 keeps nContexts and trafficClass and gets every rank (rankStride 1).
TEST_F(RmaV16Microtest, CreateContextDownConvertsTheConfig) {
  ncclRma_t* rma = getNcclRma_v16(kLib);
  ASSERT_NE(nullptr, rma);
  int peers[2] = {1, 3};
  ncclRmaConfig_v17_t config = {};
  config.nContexts = 3;
  config.trafficClass = 5;
  config.peerArray = peers;
  config.peerArrayCount = 2;
  void* rmaCtx = nullptr;
  EXPECT_EQ(ncclInProgress, rma->createContext(reinterpret_cast<void*>(0x600), &config, &rmaCtx));
  EXPECT_EQ(reinterpret_cast<void*>(0x600), g_control.ctx);
  EXPECT_EQ(3, g_control.config.nContexts);
  EXPECT_EQ(5, g_control.config.trafficClass);
  EXPECT_EQ(1, g_control.config.rankStride);
  EXPECT_EQ(&rmaCtx, g_control.rmaCtx);
}

class RmaV17LoaderMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {};
    plugin_.name = "fake-v17";
    g_exportV17 = &plugin_;
    g_dlsyms.clear();
  }
  void TearDown() override { g_exportV17 = nullptr; }

  ncclRma_v17_t plugin_;
};

TEST_F(RmaV17LoaderMicrotest, MissingSymbolReturnsNull) {
  g_exportV17 = nullptr;
  EXPECT_EQ(nullptr, getNcclRma_v17(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclRmaPlugin_v17"});
}

// v17 is the current ncclRma_t, so the export is used as is, with no adapter in between.
TEST_F(RmaV17LoaderMicrotest, ExportIsUsedWithoutAnAdapter) {
  EXPECT_EQ(&plugin_, getNcclRma_v17(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclRmaPlugin_v17"});
}

}  // namespace
