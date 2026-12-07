/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/tuner/tuner_v7.cc: a v7 plugin is the current ABI and is used as exported.

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <cstring>
#include <string>
#include <vector>

#include "nccl_tuner.h"

namespace {

void* const kLib = reinterpret_cast<void*>(0x77);
ncclTuner_v7_t* g_export = nullptr;
std::vector<std::string> g_dlsyms;

void* FakeDlsym(void* lib, const char* symbol) {
  g_dlsyms.push_back(symbol);
  if (lib != kLib) return nullptr;
  if (!std::strcmp(symbol, "ncclTunerPlugin_v7")) return g_export;
  return nullptr;
}

}  // namespace

#define dlsym FakeDlsym
#include TUNER_V7_CC_PATH
#undef dlsym

namespace {

ncclResult_t V7Init(void**, uint64_t, size_t, size_t, ncclDebugLogger_t, ncclNvlDomainInfo_v7_t*,
                    ncclTunerConstants_v7_t*) {
  return ncclSuccess;
}
ncclResult_t V7GetCollInfo(void*, ncclFunc_t, size_t, int, float**, int, int, int, int*) { return ncclSuccess; }
ncclResult_t V7Finalize(void*) { return ncclSuccess; }
ncclResult_t V7GetChunkSize(void*, ncclFunc_t, size_t, int, int, int, size_t*) { return ncclSuccess; }

class TunerV7Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    plugin_ = {"fake-v7", V7Init, V7GetCollInfo, V7Finalize, V7GetChunkSize};
    g_export = &plugin_;
    g_dlsyms.clear();
  }
  void TearDown() override { g_export = nullptr; }

  ncclTuner_v7_t plugin_;
};

TEST_F(TunerV7Microtest, MissingSymbolReturnsNull) {
  g_export = nullptr;
  EXPECT_EQ(nullptr, getNcclTuner_v7(kLib));
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclTunerPlugin_v7"});
}

TEST_F(TunerV7Microtest, ForeignLibraryReturnsNull) {
  EXPECT_EQ(nullptr, getNcclTuner_v7(reinterpret_cast<void*>(0x1234)));
}

TEST_F(TunerV7Microtest, ExportedStructIsUsedAsIs) {
  ncclTuner_t* tuner = getNcclTuner_v7(kLib);
  ASSERT_EQ(&plugin_, tuner);
  EXPECT_EQ(g_dlsyms, std::vector<std::string>{"ncclTunerPlugin_v7"});
  EXPECT_STREQ("fake-v7", tuner->name);
  EXPECT_EQ(V7Init, tuner->init);
  EXPECT_EQ(V7GetCollInfo, tuner->getCollInfo);
  EXPECT_EQ(V7Finalize, tuner->finalize);
  EXPECT_EQ(V7GetChunkSize, tuner->getChunkSize);
}

}  // namespace
