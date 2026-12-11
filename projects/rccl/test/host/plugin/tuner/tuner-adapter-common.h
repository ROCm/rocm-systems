/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Helpers and the fake plugin shared by the tuner_v5/v6 adapter microtests. The core's constants hold five
// compute-capability rows, v5/v6 plugins see four: adapters drop the last row going in and leave it alone coming back.

#ifndef RCCL_TEST_HOST_PLUGIN_TUNER_ADAPTER_COMMON_H_
#define RCCL_TEST_HOST_PLUGIN_TUNER_ADAPTER_COMMON_H_

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "nccl_tuner.h"

namespace tuner_adapter_test {

constexpr int kLegacyCompCaps = NCCL_NUM_COMPCAPS_V5;
constexpr int kCoreCompCaps = NCCL_NUM_COMPCAPS_V7;
constexpr int kExtraRow = kCoreCompCaps - 1;  // the row a v5/v6 plugin never sees
static_assert(kCoreCompCaps == kLegacyCompCaps + 1, "the adapters assume exactly one extra core row");

// Every member of the constants struct is a double, so the struct is a flat array of them.
template <typename Constants>
void FillDistinct(Constants* c, double first) {
  static_assert(sizeof(Constants) % sizeof(double) == 0, "constants are all doubles");
  for (size_t i = 0; i < sizeof(Constants) / sizeof(double); i++) {
    const double value = first + static_cast<double>(i);
    std::memcpy(reinterpret_cast<char*>(c) + i * sizeof(double), &value, sizeof(value));
  }
}

// What a v5/v6 plugin must see for the core constants `core`: every array equal, the compcap arrays cut to four rows.
template <typename LegacyConstants>
void ExpectLegacyViewOf(const ncclTunerConstants_v7_t& core, const LegacyConstants& seen) {
  EXPECT_EQ(0, std::memcmp(seen.baseLatencies, core.baseLatencies, sizeof(seen.baseLatencies)));
  EXPECT_EQ(0, std::memcmp(seen.hwLatencies, core.hwLatencies, sizeof(seen.hwLatencies)));
  EXPECT_EQ(0, std::memcmp(seen.llMaxBws, core.llMaxBws, sizeof(seen.llMaxBws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxRingLL128Bws, core.perChMaxRingLL128Bws, sizeof(seen.perChMaxRingLL128Bws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxTreeLL128Bws, core.perChMaxTreeLL128Bws, sizeof(seen.perChMaxTreeLL128Bws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxTreeBws, core.perChMaxTreeBws, sizeof(seen.perChMaxTreeBws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxNVLSTreeBws, core.perChMaxNVLSTreeBws, sizeof(seen.perChMaxNVLSTreeBws)));
  EXPECT_EQ(0, std::memcmp(seen.bwRatio, core.bwRatio, sizeof(seen.bwRatio)));
}

// The extra core row of every compcap-indexed array must still hold `before`'s values.
inline void ExpectExtraRowUntouched(const ncclTunerConstants_v7_t& before, const ncclTunerConstants_v7_t& after) {
  const size_t row = sizeof(before.llMaxBws[0]);
  EXPECT_EQ(0, std::memcmp(before.llMaxBws[kExtraRow], after.llMaxBws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxRingLL128Bws[kExtraRow], after.perChMaxRingLL128Bws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxTreeLL128Bws[kExtraRow], after.perChMaxTreeLL128Bws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxTreeBws[kExtraRow], after.perChMaxTreeBws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxNVLSTreeBws[kExtraRow], after.perChMaxNVLSTreeBws[kExtraRow], row));
}

// What the fake plugin's init/getCollInfo/finalize saw. v6 plugins take the v5 types, so both suites share these.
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
inline InitCall g_init;
inline ncclResult_t g_initResult = ncclSuccess, g_collResult = ncclSuccess, g_finalizeResult = ncclSuccess;
inline void (*g_mutate)(ncclTunerConstants_v5_t*) = nullptr;

inline int g_collCalls = 0;
inline void* g_collCtx = nullptr;
inline ncclFunc_t g_collType = ncclFuncSend;
inline size_t g_collBytes = 0;
inline int g_collPipeOps = 0, g_collAlgo = 0, g_collProto = 0, g_collReg = 0;
inline float** g_collTable = nullptr;
inline int* g_collChannels = nullptr;
inline int g_finalizeCalls = 0;
inline void* g_finalizeCtx = nullptr;

inline void ResetFakePlugin() {
  g_init = {};
  g_initResult = g_collResult = g_finalizeResult = ncclSuccess;
  g_mutate = nullptr;
  g_collCalls = g_finalizeCalls = 0;
}

inline void Logger(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}

inline ncclResult_t FakeInit(void** ctx, uint64_t commId, size_t nRanks, size_t nNodes, ncclDebugLogger_t logger,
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

inline ncclResult_t FakeGetCollInfo(void* ctx, ncclFunc_t collType, size_t nBytes, int numPipeOps, float** table,
                                    int numAlgo, int numProto, int regBuff, int* nChannels) {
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

inline ncclResult_t FakeFinalize(void* ctx) {
  g_finalizeCalls++;
  g_finalizeCtx = ctx;
  return g_finalizeResult;
}

}  // namespace tuner_adapter_test

#endif  // RCCL_TEST_HOST_PLUGIN_TUNER_ADAPTER_COMMON_H_
