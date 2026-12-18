/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/rma/rma_v13.cc, the adapter from a v13 GIN-shaped plugin to ncclRma_t.

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "checks.h"
#include "nccl_rma.h"
#include "os.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x13);
ncclRma_v13_t* g_rmaExport = nullptr;
ncclRma_v13_t* g_ginExport = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) {
    return nullptr;
  }
  if (!std::strcmp(symbol, "ncclRmaPlugin_v13")) {
    return g_rmaExport;
  }
  if (!std::strcmp(symbol, "ncclGinPlugin_v13")) {
    return g_ginExport;
  }
  return nullptr;
}

}  // namespace

// rma_v13.cc looks symbols up through ncclOsDlsym; os.h is included above so the rename reaches only rma_v13.cc.
#define ncclOsDlsym FakeDlsym
#include RMA_V13_CC_PATH
#undef ncclOsDlsym

#include "plugin/plugin_compat_test_util.h"

namespace {

// What the v13 init, createContext, getProperties and regMrSym* were last given, and what they answer.
struct ControlCall {
  int initCalls = 0;
  void** initCtx = nullptr;
  uint64_t commId = 0;
  ncclDebugLogger_t logFunction = nullptr;
  ncclResult_t initResult = ncclSuccess;
  int getPropertiesCalls = 0;
  void* ctx = nullptr;
  ncclGinConfig_v13_t config = {};
  void** rmaCtx = nullptr;
  bool devHandleOut = false;
  int netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  ncclResult_t createContextResult = ncclSuccess;
  void* data = nullptr;
  size_t size = 0;
  int type = -1;
  uint64_t offset = 0;
  int fd = -1;
  uint64_t mrFlags = 0;
  void** mhandle = nullptr;
  bool ginHandleOut = false;
  ncclResult_t regMrResult = ncclSuccess;
};
ControlCall g_control;

ncclResult_t V13Init(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  g_control.initCalls++;
  g_control.initCtx = ctx;
  g_control.commId = commId;
  g_control.logFunction = logFunction;
  return g_control.initResult;
}

ncclResult_t V13CreateContext(void* collComm, ncclGinConfig_v13_t* config, void** rmaCtx,
                              ncclNetDeviceHandle_v11_t** devHandle) {
  g_control.ctx = collComm;
  g_control.config = *config;
  g_control.rmaCtx = rmaCtx;
  g_control.devHandleOut = devHandle != nullptr;
  return g_control.createContextResult;
}

ncclResult_t V13GetProperties(int /*dev*/, ncclNetProperties_v12_t* props) {
  g_control.getPropertiesCalls++;
  std::memset(props, 0, sizeof(*props));
  props->netDeviceType = static_cast<decltype(props->netDeviceType)>(g_control.netDeviceType);
  return ncclSuccess;
}

// The plain and DMA-BUF registrations share the recorded fields; offset and fd are DMA-BUF only.
ncclResult_t V13RegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle,
                         void** ginHandle) {
  g_control.ctx = collComm;
  g_control.data = data;
  g_control.size = size;
  g_control.type = type;
  g_control.mrFlags = mrFlags;
  g_control.mhandle = mhandle;
  g_control.ginHandleOut = ginHandle != nullptr;
  return g_control.regMrResult;
}

ncclResult_t V13RegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                               uint64_t mrFlags, void** mhandle, void** ginHandle) {
  g_control.offset = offset;
  g_control.fd = fd;
  return V13RegMrSym(collComm, data, size, type, mrFlags, mhandle, ginHandle);
}

// What the v13 data-path call was last given, as in rma-v14-test.cc.
struct Call {
  void* ctx = nullptr;
  int context = -1;
  uint64_t srcOff = 0, dstOff = 0, signalOff = 0, signalValue = 0;
  void* srcMhandle = nullptr;
  void* dstMhandle = nullptr;
  void* signalMhandle = nullptr;
  size_t size = 0;
  uint32_t rank = 0, signalOp = 0;
  void** request = nullptr;
};
Call g_call;
void* const kCtx = reinterpret_cast<void*>(0x100);
void* const kSrc = reinterpret_cast<void*>(0x200);
void* const kDst = reinterpret_cast<void*>(0x300);
void* const kSig = reinterpret_cast<void*>(0x400);

// Records the fields every data-path call shares; the signal fields are set by V13IputSignal.
void RecordTransfer(void* ctx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                    void* dstMhandle, uint32_t rank, void** request) {
  g_call = {};
  g_call.ctx = ctx;
  g_call.context = context;
  g_call.srcOff = srcOff;
  g_call.srcMhandle = srcMhandle;
  g_call.size = size;
  g_call.dstOff = dstOff;
  g_call.dstMhandle = dstMhandle;
  g_call.rank = rank;
  g_call.request = request;
}

ncclResult_t V13Iput(void* ctx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                     void* dstMhandle, uint32_t rank, void** request) {
  RecordTransfer(ctx, context, srcOff, srcMhandle, size, dstOff, dstMhandle, rank, request);
  return ncclInProgress;
}

ncclResult_t V13IputSignal(void* ctx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                           void* dstMhandle, uint32_t rank, uint64_t signalOff, void* signalMhandle,
                           uint64_t signalValue, uint32_t signalOp, void** request) {
  RecordTransfer(ctx, context, srcOff, srcMhandle, size, dstOff, dstMhandle, rank, request);
  g_call.signalOff = signalOff;
  g_call.signalMhandle = signalMhandle;
  g_call.signalValue = signalValue;
  g_call.signalOp = signalOp;
  return ncclInProgress;
}

// remote maps to src and local to dst.
ncclResult_t V13Iget(void* ctx, int context, uint64_t remoteOff, void* remoteMhandle, size_t size, uint64_t localOff,
                     void* localMhandle, uint32_t rank, void** request) {
  RecordTransfer(ctx, context, remoteOff, remoteMhandle, size, localOff, localMhandle, rank, request);
  return ncclInProgress;
}

// A distinct function per member, so a swapped assignment is visible.
#define FAKE [](auto...) { return ncclSuccess; }

class RmaV13Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v13", FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE,
               FAKE,       FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE, FAKE};
    plugin_.init = V13Init;
    plugin_.connect = plugin_compat_test::RecordConnect;
    plugin_.createContext = V13CreateContext;
    plugin_.getProperties = V13GetProperties;
    plugin_.regMrSym = V13RegMrSym;
    plugin_.regMrSymDmaBuf = V13RegMrSymDmaBuf;
    plugin_.iput = V13Iput;
    plugin_.iputSignal = V13IputSignal;
    plugin_.iget = V13Iget;
    g_rmaExport = &plugin_;
    g_ginExport = nullptr;
    g_dlsyms.clear();
    g_control = {};
    g_call = {};
  }
  void TearDown() override {
    g_rmaExport = nullptr;
    g_ginExport = nullptr;
  }

  ncclRma_v13_t plugin_;
  void* request_ = nullptr;
};

#undef FAKE

TEST_F(RmaV13Microtest, MissingSymbolsReturnNull) {
  g_rmaExport = nullptr;
  EXPECT_EQ(nullptr, getNcclRma_v13(kLib));
  EXPECT_EQ(g_dlsyms, (std::vector<std::string>{"ncclRmaPlugin_v13", "ncclGinPlugin_v13"}));
}

// A v13 plugin may export only the GIN symbol; the two v13 vtables share one layout.
TEST_F(RmaV13Microtest, FallsBackToTheGinV13Symbol) {
  g_rmaExport = nullptr;
  g_ginExport = &plugin_;
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  EXPECT_STREQ("fake-v13", rma->name);
  EXPECT_EQ(g_dlsyms, (std::vector<std::string>{"ncclRmaPlugin_v13", "ncclGinPlugin_v13"}));
}

TEST_F(RmaV13Microtest, AdapterUsesTheOtherCallsAsExported) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  EXPECT_STREQ("fake-v13", rma->name);
  EXPECT_EQ(plugin_.devices, rma->devices);
  EXPECT_EQ(plugin_.getProperties, rma->getProperties);
  EXPECT_EQ(plugin_.listen, rma->listen);
  EXPECT_EQ(plugin_.deregMrSym, rma->deregMrSym);
  EXPECT_EQ(plugin_.destroyContext, rma->destroyContext);
  EXPECT_EQ(plugin_.closeColl, rma->closeColl);
  EXPECT_EQ(plugin_.closeListen, rma->closeListen);
  EXPECT_EQ(plugin_.iflush, rma->iflush);
  EXPECT_EQ(plugin_.test, rma->test);
  EXPECT_EQ(plugin_.ginProgress, rma->rmaProgress);
  EXPECT_EQ(plugin_.queryLastError, rma->queryLastError);
  EXPECT_EQ(plugin_.finalize, rma->finalize);
}

TEST_F(RmaV13Microtest, ConnectForwardsEverythingButTheAbortFlag) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  plugin_compat_test::ExpectConnectForwardsAllButTheAbortFlag(rma);
}

// The v13 GIN config has no peer list or stride: only nContexts and trafficClass carry over, the rest stays zero.
TEST_F(RmaV13Microtest, CreateContextDownConvertsTheConfig) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  int peers[2] = {1, 3};
  ncclRmaConfig_v17_t config = {};
  config.nContexts = 3;
  config.trafficClass = 5;
  config.peerArray = peers;
  config.peerArrayCount = 2;
  void* rmaCtx = nullptr;
  EXPECT_EQ(ncclSuccess, rma->createContext(reinterpret_cast<void*>(0x600), &config, &rmaCtx));
  EXPECT_EQ(reinterpret_cast<void*>(0x600), g_control.ctx);
  EXPECT_EQ(3, g_control.config.nContexts);
  EXPECT_EQ(5, g_control.config.trafficClass);
  EXPECT_EQ(0, g_control.config.nSignals);
  EXPECT_EQ(0, g_control.config.nCounters);
  EXPECT_EQ(0, g_control.config.queueDepth);
  EXPECT_EQ(&rmaCtx, g_control.rmaCtx);
  EXPECT_TRUE(g_control.devHandleOut);
}

TEST_F(RmaV13Microtest, CreateContextReturnsThePluginError) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  g_control.createContextResult = ncclSystemError;
  ncclRmaConfig_v17_t config = {};
  void* rmaCtx = nullptr;
  EXPECT_EQ(ncclSystemError, rma->createContext(reinterpret_cast<void*>(0x600), &config, &rmaCtx));
}

TEST_F(RmaV13Microtest, RmaPropertiesReportNoFlushOnSignal) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  ncclRmaProperties_t props;
  std::memset(&props, 0xff, sizeof(props));
  EXPECT_EQ(ncclSuccess, rma->getRmaProperties(nullptr, &props));
  EXPECT_FALSE(props.flushesAllPutsOnAnySignal);
}

// init() runs the plugin's init(), then checks through getProperties() that the plugin is a GIN proxy.
TEST_F(RmaV13Microtest, InitForwardsToThePluginAndAcceptsAGinProxy) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  void* ctx = nullptr;
  const ncclDebugLogger_t logger = reinterpret_cast<ncclDebugLogger_t>(0x700);
  EXPECT_EQ(ncclSuccess, rma->init(&ctx, 42, logger));
  EXPECT_EQ(1, g_control.initCalls);
  EXPECT_EQ(&ctx, g_control.initCtx);
  EXPECT_EQ(42u, g_control.commId);
  EXPECT_EQ(logger, g_control.logFunction);
  EXPECT_EQ(1, g_control.getPropertiesCalls);
}

TEST_F(RmaV13Microtest, InitReturnsThePluginError) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  g_control.initResult = ncclSystemError;
  void* ctx = nullptr;
  EXPECT_EQ(ncclSystemError, rma->init(&ctx, 0, nullptr));
  EXPECT_EQ(0, g_control.getPropertiesCalls);
}

TEST_F(RmaV13Microtest, InitRejectsAPluginThatIsNotGinProxy) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  g_control.netDeviceType = NCCL_NET_DEVICE_HOST;
  void* ctx = nullptr;
  EXPECT_EQ(ncclInternalError, rma->init(&ctx, 0, nullptr));
}

// v13 registration also hands back a GIN handle, which the adapter takes and drops.
TEST_F(RmaV13Microtest, RegMrSymForwardsAndDropsTheGinHandle) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  void* mhandle = nullptr;
  EXPECT_EQ(ncclSuccess, rma->regMrSym(kCtx, kSrc, 64, NCCL_PTR_CUDA, 0x5, &mhandle));
  EXPECT_EQ(kCtx, g_control.ctx);
  EXPECT_EQ(kSrc, g_control.data);
  EXPECT_EQ(64u, g_control.size);
  EXPECT_EQ(NCCL_PTR_CUDA, g_control.type);
  EXPECT_EQ(0x5u, g_control.mrFlags);
  EXPECT_EQ(&mhandle, g_control.mhandle);
  EXPECT_TRUE(g_control.ginHandleOut);
}

TEST_F(RmaV13Microtest, RegMrSymDmaBufForwardsAndDropsTheGinHandle) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  void* mhandle = nullptr;
  EXPECT_EQ(ncclSuccess, rma->regMrSymDmaBuf(kCtx, kSrc, 64, NCCL_PTR_CUDA, 0x30, 9, 0x5, &mhandle));
  EXPECT_EQ(kCtx, g_control.ctx);
  EXPECT_EQ(kSrc, g_control.data);
  EXPECT_EQ(64u, g_control.size);
  EXPECT_EQ(NCCL_PTR_CUDA, g_control.type);
  EXPECT_EQ(0x30u, g_control.offset);
  EXPECT_EQ(9, g_control.fd);
  EXPECT_EQ(0x5u, g_control.mrFlags);
  EXPECT_EQ(&mhandle, g_control.mhandle);
  EXPECT_TRUE(g_control.ginHandleOut);
}

TEST_F(RmaV13Microtest, RegMrSymReturnsThePluginError) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  g_control.regMrResult = ncclSystemError;
  void* mhandle = nullptr;
  EXPECT_EQ(ncclSystemError, rma->regMrSym(kCtx, kSrc, 64, NCCL_PTR_CUDA, 0, &mhandle));
  EXPECT_EQ(ncclSystemError, rma->regMrSymDmaBuf(kCtx, kSrc, 64, NCCL_PTR_CUDA, 0, 9, 0, &mhandle));
}

TEST_F(RmaV13Microtest, IputForwardsEverythingButOptFlags) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  EXPECT_EQ(ncclInProgress, rma->iput(kCtx, 3, 10, kSrc, 64, 20, kDst, 5, /*optFlags=*/0xff, &request_));
  EXPECT_EQ(kCtx, g_call.ctx);
  EXPECT_EQ(3, g_call.context);
  EXPECT_EQ(10u, g_call.srcOff);
  EXPECT_EQ(kSrc, g_call.srcMhandle);
  EXPECT_EQ(64u, g_call.size);
  EXPECT_EQ(20u, g_call.dstOff);
  EXPECT_EQ(kDst, g_call.dstMhandle);
  EXPECT_EQ(5u, g_call.rank);
  EXPECT_EQ(&request_, g_call.request);
}

// Every v13 signal is strong, so the adapter drops isStrongSignal along with optFlags.
TEST_F(RmaV13Microtest, IputSignalForwardsEverythingButTheStrongFlagAndOptFlags) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  EXPECT_EQ(ncclInProgress, rma->iputSignal(kCtx, 3, 10, kSrc, 64, 20, kDst, 5, 30, kSig, 7, 2,
                                            /*isStrongSignal=*/false, /*optFlags=*/0xff, &request_));
  EXPECT_EQ(kCtx, g_call.ctx);
  EXPECT_EQ(3, g_call.context);
  EXPECT_EQ(10u, g_call.srcOff);
  EXPECT_EQ(kSrc, g_call.srcMhandle);
  EXPECT_EQ(64u, g_call.size);
  EXPECT_EQ(20u, g_call.dstOff);
  EXPECT_EQ(kDst, g_call.dstMhandle);
  EXPECT_EQ(5u, g_call.rank);
  EXPECT_EQ(30u, g_call.signalOff);
  EXPECT_EQ(kSig, g_call.signalMhandle);
  EXPECT_EQ(7u, g_call.signalValue);
  EXPECT_EQ(2u, g_call.signalOp);
  EXPECT_EQ(&request_, g_call.request);
}

TEST_F(RmaV13Microtest, IgetMapsRemoteToSrcAndLocalToDst) {
  ncclRma_t* rma = getNcclRma_v13(kLib);
  ASSERT_NE(nullptr, rma);
  EXPECT_EQ(ncclInProgress, rma->iget(kCtx, 3, 10, kSrc, 64, 20, kDst, 5, /*optFlags=*/0xff, &request_));
  EXPECT_EQ(kCtx, g_call.ctx);
  EXPECT_EQ(3, g_call.context);
  EXPECT_EQ(10u, g_call.srcOff);
  EXPECT_EQ(kSrc, g_call.srcMhandle);
  EXPECT_EQ(64u, g_call.size);
  EXPECT_EQ(20u, g_call.dstOff);
  EXPECT_EQ(kDst, g_call.dstMhandle);
  EXPECT_EQ(5u, g_call.rank);
  EXPECT_EQ(&request_, g_call.request);
}

}  // namespace
