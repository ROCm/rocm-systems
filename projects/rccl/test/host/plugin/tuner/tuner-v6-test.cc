/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/tuner/tuner_v6.cc, which serves a v6 tuner plugin through the current (v7)
// ncclTuner_t: constants go to the v6 (= v5) layout for init() and back, and getChunkSize is forwarded.

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <cstring>
#include <string>
#include <vector>

#include "nccl_tuner.h"
#include "tuner-adapter-common.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x66);
ncclTuner_v6_t* g_export = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) return nullptr;
  if (!std::strcmp(symbol, "ncclTunerPlugin_v6")) return g_export;
  return nullptr;
}

}  // namespace

#define dlsym FakeDlsym
#include TUNER_V6_CC_PATH
#undef dlsym

namespace {

using namespace tuner_adapter_test;

struct InitCall {
  int calls = 0;
  void** ctx = nullptr;
  uint64_t commId = 0;
  size_t nRanks = 0, nNodes = 0;
  ncclDebugLogger_t logger = nullptr;
  ncclNvlDomainInfo_v6_t* nvl = nullptr;
  ncclTunerConstants_v6_t* constants = nullptr;
  ncclTunerConstants_v6_t seen = {};
  ncclTunerConstants_v6_t written = {};  // what the plugin left in its struct
};
InitCall g_init;
ncclResult_t g_initResult = ncclSuccess;
void (*g_mutate)(ncclTunerConstants_v6_t*) = nullptr;

int g_collCalls = 0;
void* g_collCtx = nullptr;
ncclFunc_t g_collType = ncclFuncSend;
size_t g_collBytes = 0;
int g_collPipeOps = 0, g_collAlgo = 0, g_collProto = 0, g_collReg = 0;
float** g_collTable = nullptr;
int* g_collChannels = nullptr;
int g_finalizeCalls = 0;
void* g_finalizeCtx = nullptr;

void Logger(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}

ncclResult_t V6Init(void** ctx, uint64_t commId, size_t nRanks, size_t nNodes, ncclDebugLogger_t logger,
                    ncclNvlDomainInfo_v6_t* nvl, ncclTunerConstants_v6_t* constants) {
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

ncclResult_t V6GetCollInfo(void* ctx, ncclFunc_t collType, size_t nBytes, int numPipeOps, float** table, int numAlgo,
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
  return ncclSuccess;
}

int g_chunkCalls = 0;
void* g_chunkCtx = nullptr;
ncclFunc_t g_chunkType = ncclFuncSend;
size_t g_chunkBytes = 0;
int g_chunkAlgo = 0, g_chunkProto = 0, g_chunkChannels = 0;

ncclResult_t V6GetChunkSize(void* ctx, ncclFunc_t collType, size_t nBytes, int algo, int proto, int nChannels,
                            size_t* chunkSize) {
  g_chunkCalls++;
  g_chunkCtx = ctx;
  g_chunkType = collType;
  g_chunkBytes = nBytes;
  g_chunkAlgo = algo;
  g_chunkProto = proto;
  g_chunkChannels = nChannels;
  *chunkSize *= 2;
  return ncclSuccess;
}

ncclResult_t V6Finalize(void* ctx) {
  g_finalizeCalls++;
  g_finalizeCtx = ctx;
  return ncclSuccess;
}

class TunerV6Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v6", V6Init, V6GetCollInfo, V6Finalize, V6GetChunkSize};
    g_export = &plugin_;
    g_dlsyms.clear();
    g_init = {};
    g_initResult = ncclSuccess;
    g_mutate = nullptr;
    g_collCalls = g_finalizeCalls = g_chunkCalls = 0;
    FillDistinct(&core_, 1000.0);
    adapter_ = getNcclTuner_v6(kLib);
  }
  void TearDown() override { g_export = nullptr; }

  ncclResult_t Init(void** ctx = nullptr) {
    static void* localCtx;
    return adapter_->init(ctx ? ctx : &localCtx, 0xabcdef, 16, 2, Logger, &nvl_, &core_);
  }

  ncclTuner_v6_t plugin_;
  ncclTuner_t* adapter_ = nullptr;
  ncclTunerConstants_v7_t core_;
  ncclNvlDomainInfo_v7_t nvl_ = {2, 8, 8};
};

TEST_F(TunerV6Microtest, MissingSymbolReturnsNull) {
  g_export = nullptr;
  EXPECT_EQ(nullptr, getNcclTuner_v6(kLib));
  EXPECT_EQ(g_dlsyms.back(), "ncclTunerPlugin_v6");
}

TEST_F(TunerV6Microtest, InitForwardsTheCallerArgumentsAndTheLegacyViewOfTheConstants) {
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

TEST_F(TunerV6Microtest, InitCopiesEveryPluginWriteBackIntoTheCoreConstants) {
  ASSERT_NE(nullptr, adapter_);
  g_mutate = [](ncclTunerConstants_v6_t* c) { FillDistinct(c, 5000.0); };
  ncclTunerConstants_v7_t before = core_;
  ASSERT_EQ(ncclSuccess, Init());
  // All of the plugin's values are now the core's; the row the plugin cannot see is still the core's own.
  ExpectLegacyViewOf(core_, g_init.written);
  ExpectExtraRowUntouched(before, core_);
}

TEST_F(TunerV6Microtest, InitThatChangesNothingLeavesTheCoreConstantsIntact) {
  ASSERT_NE(nullptr, adapter_);
  ncclTunerConstants_v7_t before = core_;
  ASSERT_EQ(ncclSuccess, Init());
  EXPECT_EQ(0, std::memcmp(&before, &core_, sizeof(core_)));
}

TEST_F(TunerV6Microtest, InitFailureIsReturnedAndNothingIsCopiedBack) {
  ASSERT_NE(nullptr, adapter_);
  g_initResult = ncclInternalError;
  g_mutate = [](ncclTunerConstants_v6_t* c) { c->baseLatencies[NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 42.5; };
  ncclTunerConstants_v7_t before = core_;
  EXPECT_EQ(ncclInternalError, Init());
  EXPECT_EQ(0, std::memcmp(&before, &core_, sizeof(core_)));
}

TEST_F(TunerV6Microtest, AfterInitCollInfoAndFinalizeReachThePluginUnchanged) {
  ASSERT_NE(nullptr, adapter_);
  void* ctx = reinterpret_cast<void*>(0x77);
  ASSERT_EQ(ncclSuccess, Init(&ctx));
  float* row = nullptr;
  float** table = &row;
  int nChannels = 0;
  ASSERT_EQ(V6GetCollInfo, adapter_->getCollInfo);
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

  ASSERT_EQ(V6Finalize, adapter_->finalize);
  EXPECT_EQ(ncclSuccess, adapter_->finalize(ctx));
  EXPECT_EQ(1, g_finalizeCalls);
  EXPECT_EQ(ctx, g_finalizeCtx);
}

TEST_F(TunerV6Microtest, AfterInitTheChunkSizeHookIsThePluginsOwn) {
  ASSERT_NE(nullptr, adapter_);
  ASSERT_EQ(ncclSuccess, Init());
  ASSERT_EQ(V6GetChunkSize, adapter_->getChunkSize);
  size_t chunk = 4096;
  void* ctx = reinterpret_cast<void*>(0x88);
  EXPECT_EQ(ncclSuccess, adapter_->getChunkSize(ctx, ncclFuncReduceScatter, 1 << 22, NCCL_ALGO_RING, NCCL_PROTO_LL128,
                                                12, &chunk));
  EXPECT_EQ(1, g_chunkCalls);
  EXPECT_EQ(ctx, g_chunkCtx);
  EXPECT_EQ(ncclFuncReduceScatter, g_chunkType);
  EXPECT_EQ(size_t(1 << 22), g_chunkBytes);
  EXPECT_EQ(NCCL_ALGO_RING, g_chunkAlgo);
  EXPECT_EQ(NCCL_PROTO_LL128, g_chunkProto);
  EXPECT_EQ(12, g_chunkChannels);
  EXPECT_EQ(size_t(8192), chunk);  // the plugin doubled it
}

TEST_F(TunerV6Microtest, AfterInitAPluginWithoutAChunkSizeHookLeavesItNull) {
  ASSERT_NE(nullptr, adapter_);
  // Leave the plugin's hook in the adapter first, so the second init has a stale one to clear.
  ASSERT_EQ(ncclSuccess, Init());
  ASSERT_EQ(V6GetChunkSize, adapter_->getChunkSize);
  plugin_.getChunkSize = nullptr;
  ASSERT_EQ(ncclSuccess, Init());
  EXPECT_EQ(nullptr, adapter_->getChunkSize);
}

}  // namespace
