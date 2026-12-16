/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only unit tests for the GIN Anvil-SDMA hybrid AllGather policy helpers
// (gin_sdma_allgather_policy.h). No GPU required: GIN_SDMA_HOST_ONLY drops the
// HIP attributes so the header compiles as plain C++. These validate the exact
// message sizing, LSA<->SDMA tier crossover, context-threshold fallback and
// bandwidth math that all_gather.cu (GinHybridAllGatherKernel) relies on, plus
// the grid and in-place signal accounting gather.cu (GinHybridGatherKernel) reuses.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#define GIN_SDMA_HOST_ONLY 1
#include "gin_sdma_allgather_policy.h"

using namespace gin_sdma_allgather;

namespace {

// ---- chunkBaseCount: floor(count/nranks) aligned down to 16 bytes ------------

TEST(AllGatherPolicyChunkBase, AlignsDownTo16Bytes) {
  // eltSize=4 (int/float): 16 B == 4 elements, so base is a multiple of 4.
  EXPECT_EQ(chunkBaseCount(4096, 4, 8), 512u);      // 4096/8=512, already 4-aligned
  EXPECT_EQ(chunkBaseCount(4095, 4, 8), 508u);      // 4095/8=511 -> down to 508
  EXPECT_EQ(chunkBaseCount(100, 4, 8), 12u);        // 100/8=12 (mult of 4)
  EXPECT_EQ(chunkBaseCount(104, 4, 8), 12u);        // 104/8=13 -> down to 12
}

TEST(AllGatherPolicyChunkBase, EltSizeControlsAlignment) {
  // eltSize=1 (int8): 16 B == 16 elements, so base is a multiple of 16.
  EXPECT_EQ(chunkBaseCount(1024, 1, 8), 128u);      // 1024/8=128 (mult of 16)
  EXPECT_EQ(chunkBaseCount(1000, 1, 8), 112u);      // 1000/8=125 -> down to 112
  // eltSize=8 (double/int64): 16 B == 2 elements.
  EXPECT_EQ(chunkBaseCount(1000, 8, 8), 124u);      // 1000/8=125 -> down to 124
  // eltSize=16: 16 B == 1 element, no alignment loss.
  EXPECT_EQ(chunkBaseCount(1000, 16, 8), 125u);
}

TEST(AllGatherPolicyChunkBase, DegenerateInputsReturnZero) {
  EXPECT_EQ(chunkBaseCount(4096, 4, 0), 0u);        // nranks == 0
  EXPECT_EQ(chunkBaseCount(4096, 4, -1), 0u);       // nranks < 0
  EXPECT_EQ(chunkBaseCount(4096, 0, 8), 0u);        // eltSize == 0
  EXPECT_EQ(chunkBaseCount(4096, 32, 8), 0u);       // eltSize > 16 (unsupported)
}

// ---- chunkBytes --------------------------------------------------------------

TEST(AllGatherPolicyChunkBytes, ElementsTimesSize) {
  EXPECT_EQ(chunkBytes(512, 4), 2048u);
  EXPECT_EQ(chunkBytes(0, 4), 0u);
  EXPECT_EQ(chunkBytes(128, 1), 128u);
}

// ---- chunkUsesLsaTier: chunk <= threshold takes LSA, above takes SDMA --------

TEST(AllGatherPolicyTier, BelowOrEqualThresholdIsLsa) {
  EXPECT_TRUE(chunkUsesLsaTier(0, 2097152));
  EXPECT_TRUE(chunkUsesLsaTier(128, 128));          // boundary: equal -> LSA
  EXPECT_TRUE(chunkUsesLsaTier(2097152, 2097152));
}

TEST(AllGatherPolicyTier, AboveThresholdIsSdma) {
  EXPECT_FALSE(chunkUsesLsaTier(129, 128));
  EXPECT_FALSE(chunkUsesLsaTier(2097153, 2097152));
  // threshold 0 (all-SDMA gate): every non-empty chunk goes to SDMA, and even
  // an empty chunk stays LSA (0 <= 0) which is harmless (no bytes to move).
  EXPECT_FALSE(chunkUsesLsaTier(1, 0));
  EXPECT_TRUE(chunkUsesLsaTier(0, 0));
}

TEST(AllGatherPolicyThreshold, DefaultCrossoverAt32KiB) {
  EXPECT_TRUE(chunkUsesLsaTier(32768, kAllGatherSdmaThresholdDefault));
  EXPECT_FALSE(chunkUsesLsaTier(32769, kAllGatherSdmaThresholdDefault));
}

// ---- resolveSdmaThresholdFromEnv: per-collective > global env > compiled default --

class SdmaThresholdEnv : public ::testing::Test {
 protected:
  void SetUp() override { clear(); }
  void TearDown() override { clear(); }
  static void clear() {
    unsetenv(kAllGatherSdmaThresholdEnv);
    unsetenv(kGatherSdmaThresholdEnv);
    unsetenv(kSdmaThresholdEnv);
  }
};

TEST_F(SdmaThresholdEnv, EnvNames) {
  EXPECT_STREQ(kSdmaThresholdEnv, "NCCL_GIN_ANVIL_SDMA_THRESHOLD");
  EXPECT_STREQ(kAllGatherSdmaThresholdEnv, "NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER");
  EXPECT_STREQ(kGatherSdmaThresholdEnv, "NCCL_GIN_ANVIL_SDMA_THRESHOLD_GATHER");
}

TEST_F(SdmaThresholdEnv, PerCollectiveWins) {
  setenv(kAllGatherSdmaThresholdEnv, "4096", 1);
  setenv(kSdmaThresholdEnv, "65536", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 4096u);
}

TEST_F(SdmaThresholdEnv, GlobalUsedWhenNoPerCollective) {
  setenv(kSdmaThresholdEnv, "65536", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 65536u);
}

TEST_F(SdmaThresholdEnv, CompiledDefaultWhenNothingSet) {
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), kAllGatherSdmaThresholdDefault);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(kGatherSdmaThresholdEnv, 1u << 20), 1u << 20);
}

TEST_F(SdmaThresholdEnv, ExplicitZeroIsHonored) {
  // An explicit 0 (all-SDMA tier) is honored at either precedence level.
  setenv(kAllGatherSdmaThresholdEnv, "0", 1);
  setenv(kSdmaThresholdEnv, "65536", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 0u);
  unsetenv(kAllGatherSdmaThresholdEnv);
  setenv(kSdmaThresholdEnv, "0", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 0u);
}

TEST_F(SdmaThresholdEnv, SizeSuffixesMatchBroadcast) {
  // NCCL_GIN_ANVIL_SDMA_THRESHOLD is shared with Broadcast, so "1M" is 1 MiB for both.
  setenv(kSdmaThresholdEnv, "1M", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 1u << 20);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), gin_sdma::parseSize("1M"));
  setenv(kAllGatherSdmaThresholdEnv, "4K", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 4096u);
  setenv(kGatherSdmaThresholdEnv, "32m", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(kGatherSdmaThresholdEnv, 0), 32u << 20);
}

TEST_F(SdmaThresholdEnv, UnparseableValueFallsThrough) {
  setenv(kSdmaThresholdEnv, "8192", 1);
  for (const char* bad : {"", "-4096", " -4K", "abc"}) {
    setenv(kAllGatherSdmaThresholdEnv, bad, 1);
    EXPECT_EQ(resolveSdmaThresholdFromEnv(), 8192u) << "'" << bad << "'";
  }
}

TEST_F(SdmaThresholdEnv, LargeValueDoesNotWrap) {
  // Host resolution is 64-bit, so a >2 GiB threshold survives (unlike the
  // backend's int-typed inline-put threshold).
  setenv(kAllGatherSdmaThresholdEnv, "4G", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), (size_t)4 << 30);
}

// ---- archSdmaThreshold: per-architecture compiled default ----------------------

constexpr ArchSdmaThreshold kArchTable[] = {{"gfx942", 1u << 25}, {"gfx1250", 1u << 17}};
constexpr size_t kArchTableSize = sizeof(kArchTable) / sizeof(kArchTable[0]);
constexpr size_t kArchFallback = 1u << 20;

TEST(AllGatherPolicyArchThreshold, ExactNameMatches) {
  EXPECT_EQ(archSdmaThreshold("gfx942", kArchTable, kArchTableSize, kArchFallback), 1u << 25);
  EXPECT_EQ(archSdmaThreshold("gfx1250", kArchTable, kArchTableSize, kArchFallback), 1u << 17);
}

TEST(AllGatherPolicyArchThreshold, FeatureAndVariantSuffixesMatch) {
  EXPECT_EQ(archSdmaThreshold("gfx942:sramecc+:xnack-", kArchTable, kArchTableSize, kArchFallback),
            1u << 25);
  EXPECT_EQ(archSdmaThreshold("gfx1250-strict", kArchTable, kArchTableSize, kArchFallback), 1u << 17);
}

TEST(AllGatherPolicyArchThreshold, PrefixOfALongerNameDoesNotMatch) {
  EXPECT_EQ(archSdmaThreshold("gfx9420", kArchTable, kArchTableSize, kArchFallback), kArchFallback);
  EXPECT_EQ(archSdmaThreshold("gfx94", kArchTable, kArchTableSize, kArchFallback), kArchFallback);
  EXPECT_EQ(archSdmaThreshold("gfx12", kArchTable, kArchTableSize, kArchFallback), kArchFallback);
}

TEST(AllGatherPolicyArchThreshold, UnknownOrMissingNameFallsBack) {
  EXPECT_EQ(archSdmaThreshold("gfx950", kArchTable, kArchTableSize, kArchFallback), kArchFallback);
  EXPECT_EQ(archSdmaThreshold("", kArchTable, kArchTableSize, kArchFallback), kArchFallback);
  EXPECT_EQ(archSdmaThreshold(nullptr, kArchTable, kArchTableSize, kArchFallback), kArchFallback);
  EXPECT_EQ(archSdmaThreshold("gfx942", nullptr, 0, kArchFallback), kArchFallback);
}

// ---- Gather per-arch tables, keyed by real gcnArchName strings ------------------

TEST(GatherPolicyArchTable, ThresholdPerArch) {
  EXPECT_EQ(gatherArchSdmaThreshold("gfx942:sramecc+:xnack-"), 128u << 20);  // MI300X
  EXPECT_EQ(gatherArchSdmaThreshold("gfx950:sramecc+:xnack-"), 32u << 20);   // MI350X
  EXPECT_EQ(gatherArchSdmaThreshold("gfx1250"), 512u << 10);                 // MI455X
  EXPECT_EQ(gatherArchSdmaThreshold("gfx1250-strict"), 512u << 10);
}

TEST(GatherPolicyArchTable, ThresholdFallsBackOffTable) {
  EXPECT_EQ(gatherArchSdmaThreshold("gfx90a:sramecc+:xnack-"), kGatherSdmaThresholdDefault);
  EXPECT_EQ(gatherArchSdmaThreshold("gfx1201"), kGatherSdmaThresholdDefault);
  EXPECT_EQ(gatherArchSdmaThreshold(nullptr), kGatherSdmaThresholdDefault);
}

TEST(GatherPolicyArchTable, EveryThresholdRowIsReachable) {
  for (const ArchSdmaThreshold& row : kGatherSdmaThresholdByArch) {
    EXPECT_EQ(gatherArchSdmaThreshold(row.arch), row.threshold) << row.arch;
  }
}

static int gatherCtasFor(const char* gcnArchName, size_t chunk) {
  return gatherLsaCtas(gatherLsaCtaLadder(gcnArchName), chunk);
}

TEST(GatherPolicyArchTable, LadderGfx942) {
  const char* a = "gfx942:sramecc+:xnack-";
  EXPECT_EQ(gatherCtasFor(a, 0), 1);
  EXPECT_EQ(gatherCtasFor(a, 2u << 10), 1);
  EXPECT_EQ(gatherCtasFor(a, (2u << 10) + 1), 2);
  EXPECT_EQ(gatherCtasFor(a, 8u << 10), 2);
  EXPECT_EQ(gatherCtasFor(a, (8u << 10) + 1), 4);
  EXPECT_EQ(gatherCtasFor(a, 32u << 10), 4);
  EXPECT_EQ(gatherCtasFor(a, (32u << 10) + 1), 8);
  EXPECT_EQ(gatherCtasFor(a, 512u << 10), 8);
  EXPECT_EQ(gatherCtasFor(a, (512u << 10) + 1), 16);
  EXPECT_EQ(gatherCtasFor(a, 128u << 20), 16);
}

TEST(GatherPolicyArchTable, LadderGfx950) {
  const char* a = "gfx950:sramecc+:xnack-";
  EXPECT_EQ(gatherCtasFor(a, 0), 2);
  EXPECT_EQ(gatherCtasFor(a, 16u << 10), 2);
  EXPECT_EQ(gatherCtasFor(a, (16u << 10) + 1), 16);
  EXPECT_EQ(gatherCtasFor(a, 32u << 20), 16);
}

TEST(GatherPolicyArchTable, LadderGfx1250) {
  for (const char* a : {"gfx1250", "gfx1250-strict"}) {
    EXPECT_EQ(gatherCtasFor(a, 0), 1) << a;
    EXPECT_EQ(gatherCtasFor(a, 8u << 10), 1) << a;
    EXPECT_EQ(gatherCtasFor(a, (8u << 10) + 1), 2) << a;
    EXPECT_EQ(gatherCtasFor(a, 32u << 10), 2) << a;
    EXPECT_EQ(gatherCtasFor(a, (32u << 10) + 1), 8) << a;
    EXPECT_EQ(gatherCtasFor(a, 512u << 10), 8) << a;
  }
}

TEST(GatherPolicyArchTable, NoLadderUsesAllGatherGrid) {
  EXPECT_EQ(gatherLsaCtaLadder("gfx90a:sramecc+:xnack-"), nullptr);
  EXPECT_EQ(gatherLsaCtaLadder(nullptr), nullptr);
  EXPECT_EQ(gatherCtasFor("gfx90a:sramecc+:xnack-", 1024), kAllGatherCtasLsa);
  EXPECT_EQ(gatherCtasFor(nullptr, 1u << 20), kAllGatherCtasLsa);
}

TEST(GatherPolicyArchTable, EveryLadderIsReachableAndFitsThePool) {
  // The pool is sized from allGatherMaxCtas(), so a larger step would be clamped.
  for (const ArchLsaCtaLadder& row : kGatherLsaCtasByArch) {
    EXPECT_EQ(gatherLsaCtaLadder(row.arch), &row) << row.arch;
    EXPECT_GE(row.above, 1) << row.arch;
    EXPECT_LE(row.above, allGatherMaxCtas()) << row.arch;
    for (size_t i = 0; i < row.nSteps; i++) {
      EXPECT_GE(row.steps[i].ctas, 1) << row.arch;
      EXPECT_LE(row.steps[i].ctas, allGatherMaxCtas()) << row.arch;
      if (i > 0) {
        EXPECT_GT(row.steps[i].maxChunkBytes, row.steps[i - 1].maxChunkBytes) << row.arch;
      }
    }
  }
}

// ---- allGatherCtas: size-adaptive ladder, clamped to the launched pool --------
// The launched grid must never exceed the barrier/lsaBarrier/signal pool the kernel
// indexes by blockIdx.x. allGatherPoolCtas() == that pool (max(-V, ladder peak));
// each allGatherCtas() result is a grid that must fit inside it.

TEST(AllGatherPolicyCtas, LsaTierUsesLsaCtaCount) {
  const int pool = allGatherPoolCtas(16);  // pool covers the ladder peak
  // chunk <= threshold -> LSA-direct tier -> kAllGatherCtasLsa.
  EXPECT_EQ(allGatherCtas(0, 32768, kAllGatherCtasUnset, pool), kAllGatherCtasLsa);
  EXPECT_EQ(allGatherCtas(32768, 32768, kAllGatherCtasUnset, pool), kAllGatherCtasLsa);  // boundary
  EXPECT_EQ(allGatherCtas(1024, 32768, kAllGatherCtasUnset, pool), kAllGatherCtasLsa);
}

TEST(AllGatherPolicyCtas, SdmaTierUsesSdmaCtaCount) {
  const int pool = allGatherPoolCtas(16);
  // chunk > threshold -> GIN-put/SDMA tier -> kAllGatherCtasSdma (few CTAs).
  EXPECT_EQ(allGatherCtas(32769, 32768, kAllGatherCtasUnset, pool), kAllGatherCtasSdma);
  EXPECT_EQ(allGatherCtas(64ull * 1024 * 1024, 32768, kAllGatherCtasUnset, pool), kAllGatherCtasSdma);
}

TEST(AllGatherPolicyCtas, TracksThresholdOverride) {
  const int pool = allGatherPoolCtas(16);
  // The ladder keys off the SAME predicate as the kernel, so a moved crossover
  // moves the CTA choice: at threshold 0 (all-SDMA) any non-empty chunk is SDMA;
  // at a huge threshold (all-LSA) even a large chunk is LSA.
  EXPECT_EQ(allGatherCtas(1, 0, kAllGatherCtasUnset, pool), kAllGatherCtasSdma);
  EXPECT_EQ(allGatherCtas(64ull * 1024 * 1024, 1ull << 40, kAllGatherCtasUnset, pool), kAllGatherCtasLsa);
}

TEST(AllGatherPolicyCtas, EnvPinHonoredWithinPool) {
  const int pool = allGatherPoolCtas(/*deviceCtaCount=*/64);  // 64 slots
  // A set env value pins a fixed count for both tiers, as long as it fits the pool.
  EXPECT_EQ(allGatherCtas(1024, 32768, 8, pool), 8);            // LSA size, pinned 8
  EXPECT_EQ(allGatherCtas(64ull << 20, 32768, 8, pool), 8);     // SDMA size, pinned 8
  // An env of 0 is "not pinned" -> fall back to the size-adaptive ladder.
  EXPECT_EQ(allGatherCtas(1024, 32768, 0, pool), kAllGatherCtasLsa);
}

TEST(AllGatherPolicyCtas, EnvPinClampedToPool) {
  // A pin larger than the pool is clamped to the pool (not the old fixed 128), so
  // -V governs the real ceiling and the pin can never index past the pool.
  EXPECT_EQ(allGatherCtas(1024, 32768, /*pin=*/1000, allGatherPoolCtas(16)), 16);
  EXPECT_EQ(allGatherCtas(1024, 32768, /*pin=*/1000, allGatherPoolCtas(64)), 64);
}

TEST(AllGatherPolicyCtas, GridNeverExceedsPool) {
  // Regression for the OOB the env pin used to allow: for ANY chunk, tier, -V, and
  // env pin (including absurd ones), the launched grid stays within [1, pool].
  const size_t chunks[] = {0, 1024, 32768, 32769, 64ull << 20};
  const int deviceVs[] = {1, 4, 16, 32, 128};
  const size_t pins[]  = {kAllGatherCtasUnset, 0, 1, 8, 200, 100000};
  for (int v : deviceVs) {
    const int pool = allGatherPoolCtas(v);
    for (size_t c : chunks) {
      for (size_t pin : pins) {
        const int g = allGatherCtas(c, 32768, pin, pool);
        EXPECT_GE(g, 1);
        EXPECT_LE(g, pool) << "chunk=" << c << " V=" << v << " pin=" << pin;
      }
    }
  }
}

// ---- Gather -D 3: one SDMA CTA, same LSA grid and pool clamp ------------------

TEST(GatherPolicyCtas, SdmaTierUsesOneCta) {
  const int pool = allGatherPoolCtas(16);
  EXPECT_EQ(allGatherCtas(64ull << 20, 32768, kAllGatherCtasUnset, pool, 1), 1);
  EXPECT_EQ(allGatherCtas(1024, 32768, kAllGatherCtasUnset, pool, 1), kAllGatherCtasLsa);
}

TEST(GatherPolicyCtas, EnvPinStillWinsAndIsClamped) {
  EXPECT_EQ(allGatherCtas(64ull << 20, 32768, 8, allGatherPoolCtas(64), 1), 8);
  EXPECT_EQ(allGatherCtas(64ull << 20, 32768, 1000, allGatherPoolCtas(16), 1), 16);
  EXPECT_EQ(allGatherCtas(64ull << 20, 32768, 0, allGatherPoolCtas(16), 1), 1);
}

TEST(GatherPolicyCtas, LsaTierUsesPassedCtaCount) {
  const int pool = allGatherPoolCtas(16);
  EXPECT_EQ(allGatherCtas(1024, 32768, kAllGatherCtasUnset, pool, 1, 2), 2);
  EXPECT_EQ(allGatherCtas(64ull << 20, 32768, kAllGatherCtasUnset, pool, 1, 2), 1);  // SDMA tier
  EXPECT_EQ(allGatherCtas(1024, 32768, 4, pool, 1, 2), 4);                           // pin wins
  EXPECT_EQ(allGatherCtas(1024, 32768, kAllGatherCtasUnset, pool, 1, 1000), pool);   // clamped
  EXPECT_EQ(allGatherCtas(1024, 32768, kAllGatherCtasUnset, pool, 1, 0), 1);         // floor of 1
}

// ---- lsaCtasFromLadder: per-size LSA-tier CTA count --------------------------

constexpr LsaCtaStep kLadder[] = {{8u << 10, 1}, {16u << 10, 2}};
constexpr size_t kLadderSize = sizeof(kLadder) / sizeof(kLadder[0]);

TEST(GatherPolicyLsaLadder, StepBoundariesAreInclusive) {
  EXPECT_EQ(lsaCtasFromLadder(0, kLadder, kLadderSize, 8), 1);
  EXPECT_EQ(lsaCtasFromLadder(8u << 10, kLadder, kLadderSize, 8), 1);
  EXPECT_EQ(lsaCtasFromLadder((8u << 10) + 1, kLadder, kLadderSize, 8), 2);
  EXPECT_EQ(lsaCtasFromLadder(16u << 10, kLadder, kLadderSize, 8), 2);
  EXPECT_EQ(lsaCtasFromLadder((16u << 10) + 1, kLadder, kLadderSize, 8), 8);
  EXPECT_EQ(lsaCtasFromLadder(512u << 10, kLadder, kLadderSize, 8), 8);
}

TEST(GatherPolicyLsaLadder, EmptyLadderUsesAbove) {
  EXPECT_EQ(lsaCtasFromLadder(1024, nullptr, 0, kAllGatherCtasLsa), kAllGatherCtasLsa);
  EXPECT_EQ(lsaCtasFromLadder(1024, kLadder, 0, kAllGatherCtasLsa), kAllGatherCtasLsa);
}

TEST(GatherPolicyLsaLadder, LadderFitsDefaultPool) {
  const int pool = allGatherPoolCtas(16);
  for (size_t c : {size_t{0}, size_t{4096}, size_t{12288}, size_t{1} << 19}) {
    const int g = allGatherCtas(c, 512u << 10, kAllGatherCtasUnset, pool, 1,
                                lsaCtasFromLadder(c, kLadder, kLadderSize, 8));
    EXPECT_GE(g, 1);
    EXPECT_LE(g, pool);
  }
}

TEST(GatherPolicyArch, GcnArchMatchesBaseNameOnly) {
  EXPECT_TRUE(gcnArchMatches("gfx1250", "gfx1250"));
  EXPECT_TRUE(gcnArchMatches("gfx1250-strict", "gfx1250"));
  EXPECT_TRUE(gcnArchMatches("gfx942:sramecc+:xnack-", "gfx942"));
  EXPECT_FALSE(gcnArchMatches("gfx12500", "gfx1250"));
  EXPECT_FALSE(gcnArchMatches("gfx125", "gfx1250"));
  EXPECT_FALSE(gcnArchMatches(nullptr, "gfx1250"));
  EXPECT_FALSE(gcnArchMatches("gfx1250", nullptr));
}

TEST(GatherPolicyArch, LsaCtaLadderLookupByArch) {
  static constexpr LsaCtaStep kOther[] = {{2u << 10, 1}};
  static constexpr ArchLsaCtaLadder kTable[] = {
    {"gfx942", kOther, 1, 8},
    {"gfx1250", kLadder, kLadderSize, 4},
  };
  EXPECT_EQ(archLsaCtaLadder("gfx942:sramecc+:xnack-", kTable, 2), &kTable[0]);
  EXPECT_EQ(archLsaCtaLadder("gfx1250-strict", kTable, 2), &kTable[1]);
  EXPECT_EQ(archLsaCtaLadder("gfx950", kTable, 2), nullptr);
  EXPECT_EQ(archLsaCtaLadder("gfx94", kTable, 2), nullptr);
  EXPECT_EQ(archLsaCtaLadder(nullptr, kTable, 2), nullptr);
  EXPECT_EQ(archLsaCtaLadder("gfx942", nullptr, 0), nullptr);
  const ArchLsaCtaLadder* l = archLsaCtaLadder("gfx1250", kTable, 2);
  ASSERT_NE(l, nullptr);
  EXPECT_EQ(lsaCtasFromLadder(16u << 10, l->steps, l->nSteps, l->above), 2);
  EXPECT_EQ(lsaCtasFromLadder(1u << 20, l->steps, l->nSteps, l->above), 4);
}

// ---- Gather -D 3 in-place: root skips its self-put and waits for one fewer ----

TEST(GatherPolicyInPlace, RootSkipsSelfPutOnlyInPlace) {
  const size_t chunk = 4096;
  const int root = 2;
  // In-place root: same window, send slice == root's recv slice (with a shift).
  EXPECT_TRUE(gatherRootSkipsSelfPut(true, true, root * chunk, 0, root, chunk));
  EXPECT_TRUE(gatherRootSkipsSelfPut(true, true, 512 + root * chunk, 512, root, chunk));
  // Out-of-place root: different windows, or the same window at another offset.
  EXPECT_FALSE(gatherRootSkipsSelfPut(true, false, root * chunk, 0, root, chunk));
  EXPECT_FALSE(gatherRootSkipsSelfPut(true, true, 0, 0, root, chunk));
  // Non-root ranks always put, even at the offset that would make root skip.
  EXPECT_FALSE(gatherRootSkipsSelfPut(false, true, root * chunk, 0, root, chunk));
  EXPECT_FALSE(gatherRootSkipsSelfPut(false, true, 512 + root * chunk, 512, root, chunk));
}

TEST(GatherPolicyInPlace, RootWaitsForOneSignalPerPut) {
  EXPECT_EQ(gatherRootExpectedSignals(8, false), 8u);
  EXPECT_EQ(gatherRootExpectedSignals(8, true), 7u);
  EXPECT_EQ(gatherRootExpectedSignals(1, false), 1u);
  EXPECT_EQ(gatherRootExpectedSignals(1, true), 0u);
}

// ---- bandwidthGBps: algBw counts all ranks, busBw applies (n-1)/n ------------

TEST(AllGatherPolicyBandwidth, AlgAndBusBandwidth) {
  double alg = -1.0, bus = -1.0;
  // perRankCount=1e9 elts, 1 B each, 8 ranks, 1 s -> base = 8 GB/s.
  bandwidthGBps(1000000000ull, 1, 1.0, 8, &alg, &bus);
  EXPECT_DOUBLE_EQ(alg, 8.0);
  EXPECT_DOUBLE_EQ(bus, 8.0 * 7.0 / 8.0);
}

TEST(AllGatherPolicyBandwidth, NullPointersAreSafe) {
  // Exercise both null-guard branches without crashing.
  bandwidthGBps(1000, 4, 0.5, 4, nullptr, nullptr);
  double bus = -1.0;
  bandwidthGBps(1000, 4, 0.5, 4, nullptr, &bus);
  EXPECT_GT(bus, 0.0);
  double alg = -1.0;
  bandwidthGBps(1000, 4, 0.5, 4, &alg, nullptr);
  EXPECT_GT(alg, 0.0);
}

// ---- host env resolution (resolveSdmaThresholdFromEnv, parseAllGatherCtasEnv) --

TEST(AllGatherPolicyEnv, ResolveThresholdFromEnv) {
  unsetenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER");
  unsetenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD");
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), kAllGatherSdmaThresholdDefault);

  setenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD", "4096", 1);
  unsetenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER");
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 4096u);

  setenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER", "8192", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(), 8192u);

  unsetenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD");
  unsetenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER");
}

TEST(AllGatherPolicyEnv, ParseAllGatherCtasEnv) {
  EXPECT_STREQ(kAllGatherCtasEnv, "NCCL_GIN_ANVIL_SDMA_ALLGATHER_CTAS");
  EXPECT_STREQ(kAllGatherCtasEnvAlias, "NCCL_GIN_ANVIL_AG_CTAS");
  unsetenv(kAllGatherCtasEnv);
  unsetenv(kAllGatherCtasEnvAlias);
  EXPECT_EQ(parseAllGatherCtasEnv(), kAllGatherCtasUnset);

  setenv(kAllGatherCtasEnv, "8", 1);
  EXPECT_EQ(parseAllGatherCtasEnv(), 8u);

  unsetenv(kAllGatherCtasEnv);
  setenv(kAllGatherCtasEnvAlias, "4", 1);
  EXPECT_EQ(parseAllGatherCtasEnv(), 4u);

  unsetenv(kAllGatherCtasEnvAlias);

  setenv(kAllGatherCtasEnv, "8foo", 1);
  EXPECT_EQ(parseAllGatherCtasEnv(), kAllGatherCtasUnset);
  unsetenv(kAllGatherCtasEnv);
}

TEST(GatherPolicyEnv, ResolveThresholdReadsGatherEnv) {
  const size_t archDefault = gatherArchSdmaThreshold("gfx1250-strict");
  unsetenv(kGatherSdmaThresholdEnv);
  unsetenv(kAllGatherSdmaThresholdEnv);
  unsetenv(kSdmaThresholdEnv);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(kGatherSdmaThresholdEnv, archDefault), archDefault);

  setenv(kSdmaThresholdEnv, "4096", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(kGatherSdmaThresholdEnv, archDefault), 4096u);

  // The AllGather variable must not leak into Gather.
  setenv(kAllGatherSdmaThresholdEnv, "8192", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(kGatherSdmaThresholdEnv, archDefault), 4096u);

  setenv(kGatherSdmaThresholdEnv, "0", 1);
  EXPECT_EQ(resolveSdmaThresholdFromEnv(kGatherSdmaThresholdEnv, archDefault), 0u);

  unsetenv(kGatherSdmaThresholdEnv);
  unsetenv(kAllGatherSdmaThresholdEnv);
  unsetenv(kSdmaThresholdEnv);
}

TEST(GatherPolicyEnv, ParseGatherCtasEnvHasNoAlias) {
  const char* kName = kGatherCtasEnv;
  EXPECT_STREQ(kName, "NCCL_GIN_ANVIL_SDMA_GATHER_CTAS");
  unsetenv(kName);
  setenv(kAllGatherCtasEnvAlias, "4", 1);
  EXPECT_EQ(parseCtasEnv(kName), kAllGatherCtasUnset);
  unsetenv(kAllGatherCtasEnvAlias);

  setenv(kName, "1", 1);
  EXPECT_EQ(parseCtasEnv(kName), 1u);
  setenv(kName, "-2", 1);
  EXPECT_EQ(parseCtasEnv(kName), kAllGatherCtasUnset);
  setenv(kName, "2x", 1);
  EXPECT_EQ(parseCtasEnv(kName), kAllGatherCtasUnset);
  unsetenv(kName);
}

// ---- AllGather LL tier: tier choice, grid, slots, arch default, env cap --------

TEST(AllGatherPolicyLL, CapTakesPrecedenceOverThreshold) {
  EXPECT_EQ(allGatherTier(16384, 32768, 65536, 0, 0), AllGatherTier::LL);
  EXPECT_EQ(allGatherTier(65536, 32768, 65536, 0, 0), AllGatherTier::LL);    // boundary, above threshold
  EXPECT_EQ(allGatherTier(65544, 32768, 65536, 0, 0), AllGatherTier::Sdma);
  EXPECT_EQ(allGatherTier(16392, 32768, 16384, 0, 0), AllGatherTier::Lsa);   // above cap, below threshold
}

TEST(AllGatherPolicyLL, OffOrIneligibleFallsBackToLsaSdma) {
  EXPECT_EQ(allGatherTier(1024, 0, 65536, 0, 0), AllGatherTier::Sdma);       // threshold 0 still forces SDMA
  EXPECT_EQ(allGatherTier(1024, 32768, 0, 0, 0), AllGatherTier::Lsa);        // cap 0: LL off
  EXPECT_EQ(allGatherTier(0, 32768, 65536, 0, 0), AllGatherTier::Lsa);       // empty chunk
  EXPECT_EQ(allGatherTier(1028, 32768, 65536, 0, 0), AllGatherTier::Lsa);    // not a multiple of 8 B
  EXPECT_EQ(allGatherTier(1024, 32768, 65536, 4, 0), AllGatherTier::Lsa);    // unaligned send offset
  EXPECT_EQ(allGatherTier(1024, 32768, 65536, 0, 12), AllGatherTier::Lsa);   // unaligned recv offset
}

TEST(AllGatherPolicyLL, PacksPerCtaShrinkWithTheRanks) {
  EXPECT_EQ(allGatherLLPacksPerCta(2), kAllGatherLLPacksPerCta);
  EXPECT_EQ(allGatherLLPacksPerCta(4), 32);
  EXPECT_EQ(allGatherLLPacksPerCta(8), 16);
  EXPECT_EQ(allGatherLLPacksPerCta(16), 8);
  EXPECT_EQ(allGatherLLPacksPerCta(1000), 1);                                 // at least one pack
  EXPECT_EQ(allGatherLLPacksPerCta(1), kAllGatherLLPacksPerCta);              // at most the old grid
  EXPECT_EQ(allGatherLLPacksPerCta(0), kAllGatherLLPacksPerCta);              // degenerate team
}

TEST(AllGatherPolicyLL, OneCtaPerPacksPerCtaUpTo64) {
  EXPECT_EQ(allGatherLLCtas(8, kAllGatherCtasUnset, 2), 1);
  EXPECT_EQ(allGatherLLCtas(512, kAllGatherCtasUnset, 2), 1);
  EXPECT_EQ(allGatherLLCtas(520, kAllGatherCtasUnset, 2), 2);
  EXPECT_EQ(allGatherLLCtas(4096, kAllGatherCtasUnset, 2), 8);
  EXPECT_EQ(allGatherLLCtas(16384, kAllGatherCtasUnset, 2), 32);
  EXPECT_EQ(allGatherLLCtas(32768, kAllGatherCtasUnset, 2), kAllGatherCtasLLMax);
  EXPECT_EQ(allGatherLLCtas(65536, kAllGatherCtasUnset, 2), kAllGatherCtasLLMax);
  EXPECT_EQ(allGatherLLCtas(1024, kAllGatherCtasUnset, 4), 4);
  EXPECT_EQ(allGatherLLCtas(1024, kAllGatherCtasUnset, 8), 8);
  EXPECT_EQ(allGatherLLCtas(512, kAllGatherCtasUnset, 16), 8);
  EXPECT_EQ(allGatherLLCtas(4096, kAllGatherCtasUnset, 16), kAllGatherCtasLLMax);
}

TEST(AllGatherPolicyLL, OneCtaUpTo32PacksAtAnyRankCount) {
  for (int ranks : {2, 4, 8, 16, 64}) {
    EXPECT_EQ(allGatherLLCtas(8, kAllGatherCtasUnset, ranks), 1) << "ranks=" << ranks;
    EXPECT_EQ(allGatherLLCtas(256, kAllGatherCtasUnset, ranks), 1) << "ranks=" << ranks;
  }
  EXPECT_EQ(allGatherLLCtas(264, kAllGatherCtasUnset, 16), 5);                 // 33 packs, 8 per CTA
  EXPECT_EQ(allGatherLLCtas(264, kAllGatherCtasUnset, 8), 3);
  EXPECT_EQ(allGatherLLCtas(264, kAllGatherCtasUnset, 4), 2);
  EXPECT_EQ(allGatherLLCtas(256, 4, 16), 4);                                  // a pin still wins
}

TEST(AllGatherPolicyLL, EnvPinClampedToLLPool) {
  EXPECT_EQ(allGatherLLCtas(16384, 2, 16), 2);
  EXPECT_EQ(allGatherLLCtas(16384, 1000, 16), kAllGatherCtasLLMax);
  EXPECT_EQ(allGatherLLCtas(16384, 0, 2), 32);                               // 0 is "not pinned"
}

TEST(AllGatherPolicyLL, EpochSplitsEvenlyUpToTheSlotCount) {
  EXPECT_EQ(allGatherLLPacksPerEpoch(1, 1), 1);
  EXPECT_EQ(allGatherLLPacksPerEpoch(1024, 16), 64);
  EXPECT_EQ(allGatherLLPacksPerEpoch(1025, 16), 65);
  EXPECT_EQ(allGatherLLPacksPerEpoch(8192, 1), kAllGatherLLPacksPerEpoch);  // pinned grid: several epochs
  EXPECT_EQ(allGatherLLPacksPerEpoch(64, 0), 64);                            // degenerate grid
}

TEST(AllGatherPolicyLL, DefaultGridRunsOneEpochUpToTheCap) {
  for (int ranks : {2, 4, 8, 16, 64}) {
    for (size_t bytes = 8; bytes <= kAllGatherLLMaxBytes; bytes *= 2) {
      const int nPacks = (int)(bytes / 8);
      const int ctas = allGatherLLCtas(bytes, kAllGatherCtasUnset, ranks);
      EXPECT_GE(allGatherLLPacksPerEpoch(nPacks, ctas) * ctas, nPacks) << "ranks=" << ranks << " bytes=" << bytes;
    }
  }
}

TEST(AllGatherPolicyLL, SlotsCoverEveryPeerAtFullEpoch) {
  EXPECT_EQ(allGatherLLSlots(8), 8 * kAllGatherLLPacksPerEpoch);
  EXPECT_EQ(allGatherLLSlots(32), 32 * kAllGatherLLPacksPerEpoch);
}

TEST(AllGatherPolicyLL, ArchDefaultOnlyOnGfx1250) {
  EXPECT_EQ(allGatherArchLLMaxBytes("gfx1250"), kAllGatherLLMaxBytes);
  EXPECT_EQ(allGatherArchLLMaxBytes("gfx1250-strict"), kAllGatherLLMaxBytes);
  EXPECT_EQ(allGatherArchLLMaxBytes("gfx950"), 0u);
  EXPECT_EQ(allGatherArchLLMaxBytes("gfx942:sramecc+:xnack-"), 0u);
  EXPECT_EQ(allGatherArchLLMaxBytes(nullptr), 0u);
}

TEST(AllGatherPolicyLL, EnvCapOverridesArchDefaultWithinMax) {
  EXPECT_STREQ(kAllGatherLLMaxBytesEnv, "NCCL_GIN_ANVIL_ALLGATHER_LL_MAX_BYTES");
  unsetenv(kAllGatherLLMaxBytesEnv);
  EXPECT_EQ(resolveLLMaxBytesFromEnv(kAllGatherLLMaxBytes), kAllGatherLLMaxBytes);
  EXPECT_EQ(resolveLLMaxBytesFromEnv(0), 0u);
  setenv(kAllGatherLLMaxBytesEnv, "0", 1);
  EXPECT_EQ(resolveLLMaxBytesFromEnv(kAllGatherLLMaxBytes), 0u);
  setenv(kAllGatherLLMaxBytesEnv, "8K", 1);
  EXPECT_EQ(resolveLLMaxBytesFromEnv(0), 8192u);                            // turns LL on off-table
  setenv(kAllGatherLLMaxBytesEnv, "1M", 1);
  EXPECT_EQ(resolveLLMaxBytesFromEnv(0), kAllGatherLLMaxBytes);             // capped
  unsetenv(kAllGatherLLMaxBytesEnv);
}

// ---- AllGather LL128 tier: line layout, staging, tier choice, geometry, env cap -

TEST(AllGatherPolicyLL128, SliceLayoutCoversEveryChunkOnce) {
  int seen[kAllGatherLL128DataBytesPerSlice / 16] = {};
  for (int lane = 0; lane < kAllGatherLL128Warp; lane++) {
    for (int g = 0; g < kAllGatherLL128WordsPerThread / 2; g++) {
      if (allGatherLL128IsFlagLane(lane) && g % 2 == 1) continue;
      const int ix = allGatherLL128ChunkIx(g, lane);
      ASSERT_GE(ix, 0);
      ASSERT_LT(ix, (int)(sizeof(seen) / sizeof(seen[0]))) << lane << " " << g;
      seen[ix]++;
    }
  }
  for (int n : seen) EXPECT_EQ(n, 1);
  // The flag word is the last word of each 128-byte line: wire word 2 * lane + 1 of pair g.
  for (int lane = 0; lane < kAllGatherLL128Warp; lane++)
    EXPECT_EQ(allGatherLL128IsFlagLane(lane), (2 * lane + 1) % 16 == 15) << lane;
}

TEST(AllGatherPolicyLL128, SlicesCarry1920BytesIn2KiB) {
  EXPECT_EQ(kAllGatherLL128WireBytesPerSlice, 2048u);
  EXPECT_EQ(kAllGatherLL128DataBytesPerSlice, 1920u);
  EXPECT_EQ(allGatherLL128Slices(16), 1u);
  EXPECT_EQ(allGatherLL128Slices(1920), 1u);
  EXPECT_EQ(allGatherLL128Slices(1936), 2u);
  EXPECT_EQ(allGatherLL128SlotBytes(1u << 20), 547u * 2048);
  EXPECT_EQ(allGatherLL128BankBytes(4, 1u << 20), 4u * 547 * 2048);
  EXPECT_EQ(allGatherLL128BufferBytes(4, 1u << 20), 2u * 4 * 547 * 2048 + kAllGatherLL128CtasMax * 4);
  EXPECT_EQ(allGatherLL128BufferBytes(16, kAllGatherLL128MaxBytes) % 128, 0u);
}

TEST(AllGatherPolicyLL128, SitsBetweenLLAndTheThresholdTiers) {
  constexpr size_t kLL128 = 1u << 20;
  EXPECT_EQ(allGatherTier(65536, 32768, 65536, 0, 0, kLL128), AllGatherTier::LL);
  EXPECT_EQ(allGatherTier(65552, 32768, 65536, 0, 0, kLL128), AllGatherTier::LL128);
  EXPECT_EQ(allGatherTier(kLL128, 32768, 65536, 0, 0, kLL128), AllGatherTier::LL128);
  EXPECT_EQ(allGatherTier(kLL128 + 16, 32768, 65536, 0, 0, kLL128), AllGatherTier::Sdma);
  EXPECT_EQ(allGatherTier(kLL128 + 16, 2u << 20, 65536, 0, 0, kLL128), AllGatherTier::Lsa);
  EXPECT_EQ(allGatherTier(1024, 32768, 0, 0, 0, kLL128), AllGatherTier::LL128);  // LL off
  EXPECT_EQ(allGatherTier(65552, 32768, 65536, 0, 0), AllGatherTier::Sdma);      // LL128 off by default
}

TEST(AllGatherPolicyLL128, OffOrIneligibleFallsThrough) {
  constexpr size_t kLL128 = 1u << 20;
  EXPECT_EQ(allGatherTier(131072, 0, 65536, 0, 0, kLL128), AllGatherTier::Sdma);        // threshold 0 forces SDMA
  EXPECT_EQ(allGatherTier(131080, 32768, 65536, 0, 0, kLL128), AllGatherTier::Sdma);    // not a multiple of 16 B
  EXPECT_EQ(allGatherTier(131072, 32768, 65536, 8, 0, kLL128), AllGatherTier::Sdma);    // unaligned send offset
  EXPECT_EQ(allGatherTier(131072, 32768, 65536, 0, 8, kLL128), AllGatherTier::Sdma);    // unaligned recv offset
}

TEST(AllGatherPolicyLL128, CapableOnlyWhenLsaCoversEveryRank) {
  EXPECT_TRUE(allGatherLL128Capable(2, 2));
  EXPECT_TRUE(allGatherLL128Capable(kAllGatherLL128CtasMax + 2, kAllGatherLL128CtasMax + 2));  // columns loop
  EXPECT_FALSE(allGatherLL128Capable(1, 1));
  EXPECT_FALSE(allGatherLL128Capable(16, 4));
}

TEST(AllGatherPolicyLL128, ConfigRunsAWarpASliceWithinTheEpochCells) {
  for (int nRanks : {2, 4, 8, 16, 32, 64, kAllGatherLL128CtasMax + 1, 2 * kAllGatherLL128CtasMax}) {
    for (size_t bytes = 16; bytes <= kAllGatherLL128MaxBytes; bytes *= 2) {
      for (size_t pin : {kAllGatherCtasUnset, (size_t)1, (size_t)7, (size_t)64, (size_t)1000}) {
        for (size_t thr : {kAllGatherCtasUnset, (size_t)32, (size_t)100, (size_t)1024, (size_t)4096}) {
          const AllGatherLL128Config c = allGatherLL128Config(nRanks, bytes, pin, thr);
          EXPECT_GE(c.peerCtas, 1);
          EXPECT_LE(c.peerCtas, nRanks - 1);
          EXPECT_GE(c.blocksPerPeer, 1);
          EXPECT_LE(c.peerCtas * c.blocksPerPeer, kAllGatherLL128CtasMax) << nRanks << " " << bytes;
          if (pin != kAllGatherCtasUnset) {
            EXPECT_LE((size_t)(c.peerCtas * c.blocksPerPeer), pin);
          }
          EXPECT_EQ(c.threads % kAllGatherLL128Warp, 0);
          EXPECT_GE(c.threads, kAllGatherLL128Warp);
          EXPECT_LE(c.threads, 1024);
          // No CTA without a slice to move.
          EXPECT_LT((size_t)(c.blocksPerPeer - 1) * (c.threads / kAllGatherLL128Warp), allGatherLL128Slices(bytes));
        }
      }
    }
  }
}

TEST(AllGatherPolicyLL128, OneWarpPerSliceUpToThePool) {
  EXPECT_EQ(allGatherLL128Config(4, 1920).blocksPerPeer, 1);
  EXPECT_EQ(allGatherLL128Config(4, 8 * 1920).blocksPerPeer, 1);              // 8 warps of 256 threads
  EXPECT_EQ(allGatherLL128Config(4, 8 * 1920 + 16).blocksPerPeer, 2);
  EXPECT_EQ(allGatherLL128Config(4, 4u << 20).blocksPerPeer, 85);              // 256 / 3
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20).blocksPerPeer, 17);             // 256 / 15
  EXPECT_EQ(allGatherLL128Config(4, 1u << 20, 30).blocksPerPeer, 10);
  EXPECT_EQ(allGatherLL128Config(4, 1u << 20, 0).blocksPerPeer, 69);           // 0 is "not pinned"
  EXPECT_EQ(allGatherLL128Config(4, 65536).threads, kAllGatherLL128Threads);
  EXPECT_EQ(allGatherLL128Config(4, 65536, kAllGatherCtasUnset, 512).threads, 512);
  EXPECT_EQ(allGatherLL128Config(4, 65536, kAllGatherCtasUnset, 100).threads, 96);
  EXPECT_EQ(allGatherLL128Config(4, 65536, kAllGatherCtasUnset, 8).threads, 32);
}

TEST(AllGatherPolicyLL128, FewerCtasThanPeersShareTheColumns) {
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20).peerCtas, 15);                 // one column per peer
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20, 8).peerCtas, 8);
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20, 8).blocksPerPeer, 1);
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20, 1).peerCtas, 1);
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20, 31).peerCtas, 15);
  EXPECT_EQ(allGatherLL128Config(16, 4u << 20, 31).blocksPerPeer, 2);
  EXPECT_EQ(allGatherLL128Config(600, 4u << 20).peerCtas, kAllGatherLL128CtasMax);
}

// ---- AllGather CTA budget -------------------------------------------------------

TEST(AllGatherPolicyBudget, MinCtasTakesTheLowerLimit) {
  EXPECT_STREQ(kAllGatherMaxCtasEnv, "NCCL_GIN_ANVIL_ALLGATHER_MAX_CTAS");
  EXPECT_EQ(allGatherMinCtas(16, 8), 8u);
  EXPECT_EQ(allGatherMinCtas(8, 16), 8u);
  EXPECT_EQ(allGatherMinCtas(16, 0), 16u);                                  // 0: no budget
  EXPECT_EQ(allGatherMinCtas(16, kAllGatherCtasUnset), 16u);
  EXPECT_EQ(allGatherMinCtas(kAllGatherCtasUnset, 8), 8u);                  // budget alone
  EXPECT_EQ(allGatherMinCtas(0, 8), 8u);
  EXPECT_EQ(allGatherMinCtas(kAllGatherCtasUnset, 0), kAllGatherCtasUnset);
}

TEST(AllGatherPolicyBudget, CapsEveryTierWithoutRaisingIt) {
  for (size_t budget : {(size_t)1, (size_t)3, (size_t)16, (size_t)64, (size_t)300}) {
    for (size_t bytes = 8; bytes <= kAllGatherLLMaxBytes; bytes *= 2)
      for (int ranks : {4, 8, 16}) {
        const int def = allGatherLaunchCtas(AllGatherTier::LL, bytes, kAllGatherCtasUnset, ranks, 0, kAllGatherCtasUnset);
        EXPECT_EQ(def, allGatherLLCtas(bytes, kAllGatherCtasUnset, ranks));
        const int got = allGatherLaunchCtas(AllGatherTier::LL, bytes, kAllGatherCtasUnset, ranks, 0, budget);
        EXPECT_LE((size_t)got, budget);
        EXPECT_LE(got, def);
        EXPECT_GE(got, 1);
      }
    for (AllGatherTier tier : {AllGatherTier::Lsa, AllGatherTier::Sdma})
      for (int other : {1, 4, 16, 64}) {
        EXPECT_EQ(allGatherLaunchCtas(tier, 1u << 20, kAllGatherCtasUnset, 4, other, kAllGatherCtasUnset), other);
        const int got = allGatherLaunchCtas(tier, 1u << 20, kAllGatherCtasUnset, 4, other, budget);
        EXPECT_EQ((size_t)got, (size_t)other < budget ? (size_t)other : budget);
      }
    for (size_t bytes = 16; bytes <= kAllGatherLL128MaxBytes; bytes *= 4)
      for (int ranks : {4, 8, 16, 64}) {
        const AllGatherLL128Config d = allGatherLL128Config(ranks, bytes);
        for (size_t pin : {kAllGatherCtasUnset, (size_t)2, (size_t)32, (size_t)1000}) {
          const AllGatherLL128Config c = allGatherLL128Config(ranks, bytes, pin, kAllGatherCtasUnset, budget);
          EXPECT_LE((size_t)(c.peerCtas * c.blocksPerPeer), budget) << ranks << " " << bytes;
          EXPECT_LE(c.peerCtas * c.blocksPerPeer, d.peerCtas * d.blocksPerPeer);
          const AllGatherLL128Config p = allGatherLL128Config(ranks, bytes, pin);
          EXPECT_LE(c.peerCtas * c.blocksPerPeer, p.peerCtas * p.blocksPerPeer);  // a pin above it lowers too
        }
      }
  }
  // 0 is no budget.
  EXPECT_EQ(allGatherLaunchCtas(AllGatherTier::Lsa, 1u << 20, kAllGatherCtasUnset, 4, 16, 0), 16);
  EXPECT_EQ(allGatherLL128Config(4, 4u << 20, kAllGatherCtasUnset, kAllGatherCtasUnset, 0).blocksPerPeer,
            allGatherLL128Config(4, 4u << 20).blocksPerPeer);
}

TEST(AllGatherPolicyLL128, OnlyOnGfx1250) {
  EXPECT_TRUE(allGatherLL128ArchSupported("gfx1250"));
  EXPECT_TRUE(allGatherLL128ArchSupported("gfx1250:sramecc+"));
  EXPECT_TRUE(allGatherLL128ArchSupported("gfx1250-strict"));
  EXPECT_FALSE(allGatherLL128ArchSupported("gfx12500"));                   // same rule as the arch table
  EXPECT_FALSE(allGatherLL128ArchSupported("gfx950"));
  EXPECT_FALSE(allGatherLL128ArchSupported(nullptr));
  EXPECT_EQ(allGatherArchLL128MaxBytes("gfx1250"), 8u << 20);
  EXPECT_EQ(allGatherArchLL128MaxBytes("gfx950"), 0u);
  EXPECT_LT(allGatherArchLL128MaxBytes("gfx1250"), kAllGatherLL128MaxBytes);
}

TEST(AllGatherPolicyLL128, LLKeeps128KiBGatheredUpTo8RanksWithLL128On) {
  const size_t arch = allGatherArchLLMaxBytes("gfx1250");
  EXPECT_EQ(allGatherLLRankCap(arch, 4, true), 32768u);
  EXPECT_EQ(allGatherLLRankCap(arch, 8, true), 16384u);
  EXPECT_EQ(allGatherLLRankCap(arch, 3, true), 43688u);                     // rounded down to 8
  EXPECT_EQ(allGatherLLRankCap(arch, 9, true), 0u);                         // LL128 from the first byte
  EXPECT_EQ(allGatherLLRankCap(arch, 16, true), 0u);
  EXPECT_EQ(allGatherLLRankCap(16384, 4, true), 16384u);                    // never above the arch cap
  EXPECT_EQ(allGatherLLRankCap(0, 16, true), 0u);                           // LL off stays off
  for (int ranks : {1, 2, 4, 8, 16, 32})
    EXPECT_EQ(allGatherLLRankCap(arch, ranks, false), arch) << ranks;      // LL128 off: unchanged
}

TEST(AllGatherPolicyLL128, LLShrinksOnlyWhereLL128TakesOver) {
  const size_t arch = allGatherArchLLMaxBytes("gfx1250");
  for (int ranks : {4, 8, 16}) {
    const size_t with = allGatherLLRankCap(arch, ranks, true);
    EXPECT_EQ(allGatherLLCapWithLL128(arch, with, 8u << 20), with) << ranks;  // default LL128 cap
    EXPECT_EQ(allGatherLLCapWithLL128(arch, with, arch), with) << ranks;
    EXPECT_EQ(allGatherLLCapWithLL128(arch, with, 16u << 10), arch) << ranks;  // a 16K LL128 cap
    EXPECT_EQ(allGatherLLCapWithLL128(arch, with, arch - 16), arch) << ranks;
    EXPECT_EQ(allGatherLLCapWithLL128(arch, with, 0), arch) << ranks;          // LL128 off
    // No size from the LL cap up to the cap without LL128 falls through to LSA or GIN put.
    for (size_t ll128 : {(size_t)0, (size_t)16 << 10, arch, (size_t)8 << 20})
      for (size_t bytes = 16; bytes <= arch; bytes += 16) {
        const AllGatherTier t = allGatherTier(bytes, kAllGatherSdmaThresholdDefault,
                                              allGatherLLCapWithLL128(arch, with, ll128), 0, 0, ll128);
        EXPECT_TRUE(t == AllGatherTier::LL || t == AllGatherTier::LL128) << ranks << " " << ll128 << " " << bytes;
      }
  }
  EXPECT_EQ(allGatherLLCapWithLL128(16u << 10, 16u << 10, 8u << 20), 16u << 10);  // an LL env cap holds
  EXPECT_EQ(allGatherLLCapWithLL128(0, 0, 0), 0u);                                  // LL off stays off
}

TEST(AllGatherPolicyLL128, EnvCapOverridesTheDefaultOnlyWithTheLineStore) {
  EXPECT_STREQ(kAllGatherLL128MaxBytesEnv, "NCCL_GIN_ANVIL_ALLGATHER_LL128_MAX_BYTES");
  unsetenv(kAllGatherLL128MaxBytesEnv);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx1250", true), 8u << 20);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx950", true), 0u);
  setenv(kAllGatherLL128MaxBytesEnv, "1M", 1);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx1250", true), 1u << 20);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx950", true), 0u);
  setenv(kAllGatherLL128MaxBytesEnv, "1000", 1);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx1250", true), 992u);            // rounded down to 16
  setenv(kAllGatherLL128MaxBytesEnv, "1G", 1);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx1250", true), kAllGatherLL128MaxBytes);  // capped
  setenv(kAllGatherLL128MaxBytesEnv, "0", 1);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx1250", true), 0u);
  setenv(kAllGatherLL128MaxBytesEnv, "1M", 1);
  EXPECT_EQ(resolveLL128MaxBytesFromEnv("gfx1250", false), 0u);       // device code lacks the line store
  unsetenv(kAllGatherLL128MaxBytesEnv);
}

}  // namespace
