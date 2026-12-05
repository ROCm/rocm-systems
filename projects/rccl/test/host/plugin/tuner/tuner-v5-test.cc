/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/tuner/tuner_v5.cc, the adapter that serves a v5 tuner plugin through the
// current (v7) ncclTuner_t. The adapter converts the core's constants to the v5 layout for init() and back.

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "nccl_tuner.h"
#include "os.h"
#include "tuner-adapter-common.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x55);
ncclTuner_v5_t* g_export = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) return nullptr;
  if (!std::strcmp(symbol, "ncclTunerPlugin_v5")) return g_export;
  return nullptr;
}

}  // namespace

#define ncclOsDlsym FakeDlsym
#include TUNER_V5_CC_PATH
#undef ncclOsDlsym

namespace {

using namespace tuner_adapter_test;

struct InitCall {
  int calls = 0;
  void** ctx = nullptr;
  uint64_t commId = 0;
  size_t nRanks = 0, nNodes = 0;
  ncclDebugLogger_t logger = nullptr;
  ncclNvlDomainInfo_v5_t* nvl = nullptr;
  ncclTunerConstants_v5_t* constants = nullptr;
  ncclTunerConstants_v5_t seen = {};
  ncclTunerConstants_v5_t written = {};  // what the plugin left in its struct
};
InitCall g_init;
ncclResult_t g_initResult = ncclSuccess;
void (*g_mutate)(ncclTunerConstants_v5_t*) = nullptr;

int g_collCalls = 0;
void* g_collCtx = nullptr;
ncclFunc_t g_collType = ncclFuncSend;
size_t g_collBytes = 0;
int g_collPipeOps = 0, g_collAlgo = 0, g_collProto = 0, g_collReg = 0;
float** g_collTable = nullptr;
int* g_collChannels = nullptr;
int g_finalizeCalls = 0;
void* g_finalizeCtx = nullptr;
ncclResult_t g_collResult = ncclSuccess, g_finalizeResult = ncclSuccess;

void Logger(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}

ncclResult_t V5Init(void** ctx, uint64_t commId, size_t nRanks, size_t nNodes, ncclDebugLogger_t logger,
                    ncclNvlDomainInfo_v5_t* nvl, ncclTunerConstants_v5_t* constants) {
  g_init.calls++;
  g_init.ctx = ctx;
  g_init.commId = commId;
  g_init.nRanks = nRanks;
  g_init.nNodes = nNodes;
  g_init.logger = logger;
  g_init.nvl = nvl;
  g_init.constants = constants;
  g_init.seen = *constants;
  if (g_mutate) g_mutate(constants);
  g_init.written = *constants;
  return g_initResult;
}

ncclResult_t V5GetCollInfo(void* ctx, ncclFunc_t collType, size_t nBytes, int numPipeOps, float** table, int numAlgo,
                           int numProto, int regBuff, int* nChannels) {
  g_collCalls++;
  g_collCtx = ctx;
  g_collType = collType;
  g_collBytes = nBytes;
  g_collPipeOps = numPipeOps;
  g_collTable = table;
  g_collAlgo = numAlgo;
  g_collProto = numProto;
  g_collReg = regBuff;
  g_collChannels = nChannels;
  return g_collResult;
}

ncclResult_t V5Finalize(void* ctx) {
  g_finalizeCalls++;
  g_finalizeCtx = ctx;
  return g_finalizeResult;
}

class TunerV5Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v5", V5Init, V5GetCollInfo, V5Finalize};
    g_export = &plugin_;
    g_dlsyms.clear();
    g_init = {};
    g_initResult = g_collResult = g_finalizeResult = ncclSuccess;
    g_mutate = nullptr;
    g_collCalls = g_finalizeCalls = 0;
    FillDistinct(&core_, 1000.0);
    adapter_ = getNcclTuner_v5(kLib);
  }
  void TearDown() override { g_export = nullptr; }

  ncclResult_t Init(void** ctx = nullptr) {
    static void* localCtx;
    return adapter_->init(ctx ? ctx : &localCtx, 0xabcdef, 16, 2, Logger, &nvl_, &core_);
  }

  ncclTuner_v5_t plugin_;
  ncclTuner_t* adapter_ = nullptr;
  ncclTunerConstants_v7_t core_;
  ncclNvlDomainInfo_v7_t nvl_ = {2, 8, 8};
};

TEST_F(TunerV5Microtest, MissingSymbolReturnsNull) {
  g_export = nullptr;
  EXPECT_EQ(nullptr, getNcclTuner_v5(kLib));
  EXPECT_EQ(g_dlsyms.back(), "ncclTunerPlugin_v5");
}

TEST_F(TunerV5Microtest, AdapterCarriesThePluginName) {
  ASSERT_NE(nullptr, adapter_);
  EXPECT_STREQ("fake-v5", adapter_->name);
  EXPECT_NE(nullptr, adapter_->init);
}

TEST_F(TunerV5Microtest, InitForwardsTheCallerArgumentsAndTheLegacyViewOfTheConstants) {
  ASSERT_NE(nullptr, adapter_);
  void* ctx = nullptr;
  ASSERT_EQ(ncclSuccess, Init(&ctx));
  EXPECT_EQ(1, g_init.calls);
  EXPECT_EQ(&ctx, g_init.ctx);
  EXPECT_EQ(0xabcdefu, g_init.commId);
  EXPECT_EQ(16u, g_init.nRanks);
  EXPECT_EQ(2u, g_init.nNodes);
  EXPECT_EQ(Logger, g_init.logger);
  EXPECT_EQ(&nvl_, g_init.nvl);
  // The plugin gets a converted copy, never the core's own struct.
  EXPECT_NE(reinterpret_cast<void*>(&core_), reinterpret_cast<void*>(g_init.constants));
  ExpectLegacyViewOf(core_, g_init.seen);
}

TEST_F(TunerV5Microtest, InitCopiesEveryPluginWriteBackIntoTheCoreConstants) {
  ASSERT_NE(nullptr, adapter_);
  g_mutate = [](ncclTunerConstants_v5_t* c) { FillDistinct(c, 5000.0); };
  ncclTunerConstants_v7_t before = core_;
  ASSERT_EQ(ncclSuccess, Init());
  // All of the plugin's values are now the core's; the row the plugin cannot see is still the core's own.
  ExpectLegacyViewOf(core_, g_init.written);
  ExpectExtraRowUntouched(before, core_);
}

TEST_F(TunerV5Microtest, InitThatChangesNothingLeavesTheCoreConstantsIntact) {
  ASSERT_NE(nullptr, adapter_);
  ncclTunerConstants_v7_t before = core_;
  ASSERT_EQ(ncclSuccess, Init());
  EXPECT_EQ(0, std::memcmp(&before, &core_, sizeof(core_)));
}

TEST_F(TunerV5Microtest, InitFailureIsReturnedAndNothingIsCopiedBack) {
  ASSERT_NE(nullptr, adapter_);
  g_initResult = ncclInternalError;
  g_mutate = [](ncclTunerConstants_v5_t* c) { c->baseLatencies[NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 42.5; };
  ncclTunerConstants_v7_t before = core_;
  EXPECT_EQ(ncclInternalError, Init());
  EXPECT_EQ(0, std::memcmp(&before, &core_, sizeof(core_)));
}

TEST_F(TunerV5Microtest, AfterInitCollInfoAndFinalizeReachThePluginUnchanged) {
  ASSERT_NE(nullptr, adapter_);
  void* ctx = reinterpret_cast<void*>(0x77);
  ASSERT_EQ(ncclSuccess, Init(&ctx));
  float* row = nullptr;
  float** table = &row;
  int nChannels = 0;
  ASSERT_NE(nullptr, adapter_->getCollInfo);
  ASSERT_EQ(ncclSuccess, adapter_->getCollInfo(ctx, ncclFuncAllReduce, 1 << 20, 5, table, NCCL_NUM_ALGORITHMS_V5,
                                               NCCL_NUM_PROTOCOLS_V5, 1, &nChannels));
  EXPECT_EQ(1, g_collCalls);
  EXPECT_EQ(ctx, g_collCtx);
  EXPECT_EQ(ncclFuncAllReduce, g_collType);
  EXPECT_EQ(size_t(1 << 20), g_collBytes);
  EXPECT_EQ(5, g_collPipeOps);
  EXPECT_EQ(table, g_collTable);
  EXPECT_EQ(NCCL_NUM_ALGORITHMS_V5, g_collAlgo);
  EXPECT_EQ(NCCL_NUM_PROTOCOLS_V5, g_collProto);
  EXPECT_EQ(1, g_collReg);
  EXPECT_EQ(&nChannels, g_collChannels);

  ASSERT_NE(nullptr, adapter_->finalize);
  EXPECT_EQ(ncclSuccess, adapter_->finalize(ctx));
  EXPECT_EQ(1, g_finalizeCalls);
  EXPECT_EQ(ctx, g_finalizeCtx);
}

TEST_F(TunerV5Microtest, AfterInitPluginErrorsFromCollInfoAndFinalizeAreReturned) {
  ASSERT_NE(nullptr, adapter_);
  void* ctx = reinterpret_cast<void*>(0x77);
  ASSERT_EQ(ncclSuccess, Init(&ctx));
  float* row = nullptr;
  int nChannels = 0;
  g_collResult = ncclInvalidArgument;
  EXPECT_EQ(ncclInvalidArgument, adapter_->getCollInfo(ctx, ncclFuncAllReduce, 1 << 20, 5, &row,
                                                       NCCL_NUM_ALGORITHMS_V5, NCCL_NUM_PROTOCOLS_V5, 1, &nChannels));
  g_finalizeResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, adapter_->finalize(ctx));
}

TEST_F(TunerV5Microtest, AfterInitThereIsNoChunkSizeHook) {
  ASSERT_NE(nullptr, adapter_);
  ASSERT_EQ(ncclSuccess, Init());
  EXPECT_EQ(nullptr, adapter_->getChunkSize);
}

}  // namespace
