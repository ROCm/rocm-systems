/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "comm.h"
#include "algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "gtest/gtest.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace RcclUnitTesting {

// An eligible gfx1151 full-mesh comm with the scratch CommInit would allocate, once reset() has run. reset() reads
// the DIRECT_A2A params, so the environment has to be final before the first call.
struct DirectA2aTestComm {
  void reset() {
    std::memset(static_cast<void*>(&comm_), 0, sizeof(comm_));
    std::strcpy(archName_, "gfx1151");
    comm_.archName = archName_;
    comm_.bootstrap = &bootstrapPlaceholder_;
    comm_.minLocalRanks = 1;
    comm_.maxLocalRanks = 1;
    comm_.allRanksBlocking = true;
    comm_.directA2aScratch = reinterpret_cast<void*>(0x1000);
    setRanks(RCCL_DIRECT_A2A_MAX_RANKS);
  }

  // The limits are what CommInit agrees when every rank proposes this process's settings.
  void setRanks(int nRanks) {
    comm_.nRanks = nRanks;
    comm_.nNodes = nRanks;
    comm_.directA2aScratchBytes = rcclDirectA2aAllReduceScratchBytes(nRanks);
    const rcclDirectA2aLimits limits = rcclDirectA2aLocalLimits(nRanks);
    comm_.directA2aMaxBytes = limits.maxBytes;
    comm_.directA2aOneShotBytes = limits.oneShotBytes;
    comm_.directA2aGraph = limits.graph != 0;
  }

  ncclComm comm_{};
  char archName_[16]{};
  char bootstrapPlaceholder_{};
};

class DirectA2aAllReduceEligibilityTest : public ::testing::Test, protected DirectA2aTestComm {
protected:
  DirectA2aAllReduceEligibilityTest() {
    // Eligibility asserts against compile-time maxima. Clear the runtime
    // overrides before the first RCCL_PARAM read so an exported
    // RCCL_DIRECT_A2A_MAX_BYTES (or its neighbours) cannot shrink the fixture.
    unsetenv("RCCL_DIRECT_A2A_ENABLE");
    unsetenv("RCCL_DIRECT_A2A_ONESHOT_THRESHOLD");
    unsetenv("RCCL_DIRECT_A2A_MAX_BYTES");
    unsetenv("RCCL_DIRECT_A2A_GRAPH");
    reset();
  }
};

namespace {

size_t divUpCount(size_t count, size_t n) { return (count + n - 1) / n; }

// RCCL_PARAM reads each variable once per process, so a case that sets one runs in its own process. Variables a
// case does not set are cleared, so an exported override cannot leak into it. A test registers all of its cases,
// then runs them with one executeAllTests() call.
void registerDirectA2aEnvCase(const std::string& name, const std::unordered_map<std::string, std::string>& env,
                              std::function<void()> body) {
  auto cfg = ProcessIsolatedTestRunner::TestConfig(name, std::move(body))
               .withEnvironment(env)
               .withTimeout(std::chrono::seconds(30))
               .withNumGpus(0);
  for (const char* var : {"RCCL_DIRECT_A2A_ENABLE", "RCCL_DIRECT_A2A_ONESHOT_THRESHOLD", "RCCL_DIRECT_A2A_MAX_BYTES",
                          "RCCL_DIRECT_A2A_GRAPH"}) {
    if (env.find(var) == env.end()) cfg.clearVariable(var);
  }
  ProcessIsolatedTestRunner::registerTest(cfg);
}

} // namespace

TEST_F(DirectA2aAllReduceEligibilityTest, EligibleSupportedTypes) {
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat16, ncclSum));
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclBfloat16, ncclSum));
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, EligibleRankAndSizeBoundaries) {
  setRanks(RCCL_DIRECT_A2A_MIN_RANKS);
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(
    &comm_, RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES / sizeof(float), ncclFloat32, ncclSum));
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(
    &comm_, RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES / sizeof(float) + 1, ncclFloat32, ncclSum));
  setRanks(3);
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(
    &comm_, RCCL_DIRECT_A2A_THREE_RANK_MAX_BYTES / sizeof(float), ncclFloat32, ncclSum));
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(
    &comm_, RCCL_DIRECT_A2A_THREE_RANK_MAX_BYTES / sizeof(float) + 1, ncclFloat32, ncclSum));
  setRanks(RCCL_DIRECT_A2A_MAX_RANKS);
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(
    &comm_, RCCL_DIRECT_A2A_MAX_BYTES / sizeof(float), ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, SupportsOneShotAndUnevenTwoShotCounts) {
  const size_t oneShotCount = RCCL_DIRECT_A2A_DEFAULT_ONESHOT_THRESHOLD_BYTES / sizeof(float);
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, oneShotCount, ncclFloat32, ncclSum));
  // oneShotCount+1 = 16385 is not divisible by nRanks=4, so this is an uneven two-shot.
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, oneShotCount + 1, ncclFloat32, ncclSum));
}

// With the threshold below the two-rank maximum, only the two-rank branch of the one-shot threshold keeps a
// maximum-size call on one-shot, whose scratch need (a full copy per rank) is what the boundary checks.
TEST(DirectA2aAllReduceEligibility, TwoRanksUseOneShotThroughMax) {
  registerDirectA2aEnvCase("TwoRanksUseOneShotThroughMax", {{"RCCL_DIRECT_A2A_ONESHOT_THRESHOLD", "4096"}}, [] {
    DirectA2aTestComm c;
    c.reset();
    c.setRanks(2);
    const size_t count = RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES / sizeof(float);
    c.comm_.directA2aScratchBytes = (size_t)c.comm_.nRanks * count * sizeof(float) - 1;
    EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&c.comm_, count, ncclFloat32, ncclSum));

    c.comm_.directA2aScratchBytes++;
    EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&c.comm_, count, ncclFloat32, ncclSum));
  });
  EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests());
}

TEST(DirectA2aAllReduceEligibility, ZeroMaxBytesDisables) {
  registerDirectA2aEnvCase("ZeroMaxBytesDisables", {{"RCCL_DIRECT_A2A_MAX_BYTES", "0"}}, [] {
    DirectA2aTestComm c;
    c.reset();
    for (int nRanks = RCCL_DIRECT_A2A_MIN_RANKS; nRanks <= RCCL_DIRECT_A2A_MAX_RANKS; ++nRanks) {
      c.setRanks(nRanks);
      // Scratch large enough for any path, so only the maximum can reject.
      c.comm_.directA2aScratchBytes = SIZE_MAX;
      EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&c.comm_, 1, ncclFloat32, ncclSum)) << "nRanks=" << nRanks;
    }
  });
  EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests());
}

TEST(DirectA2aAllReduceEligibility, MaxBytesOverrideIsCappedAt32MiB) {
  constexpr size_t kCapBytes = 32ULL << 20;
  registerDirectA2aEnvCase("MaxBytesOverrideIsCappedAt32MiB",
                           {{"RCCL_DIRECT_A2A_MAX_BYTES", std::to_string(2 * kCapBytes)}}, [] {
    DirectA2aTestComm c;
    c.reset();
    // The override applies at every rank count, and CommInit sizes scratch for the capped maximum.
    for (int nRanks = RCCL_DIRECT_A2A_MIN_RANKS; nRanks <= RCCL_DIRECT_A2A_MAX_RANKS; ++nRanks) {
      c.setRanks(nRanks);
      EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&c.comm_, kCapBytes / sizeof(float), ncclFloat32, ncclSum))
        << "nRanks=" << nRanks;
      EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&c.comm_, kCapBytes / sizeof(float) + 1, ncclFloat32, ncclSum))
        << "nRanks=" << nRanks;
    }
  });
  EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests());
}

// A threshold of 0 or below sends every 3-4 rank call to two-shot. Scratch that fits two-shot but not one-shot
// tells the two apart.
TEST(DirectA2aAllReduceEligibility, NonPositiveOneShotThresholdSelectsTwoShot) {
  for (const char* threshold : {"0", "-1"}) {
    registerDirectA2aEnvCase(std::string("NonPositiveOneShotThreshold_") + threshold,
                             {{"RCCL_DIRECT_A2A_ONESHOT_THRESHOLD", threshold}}, [] {
      DirectA2aTestComm c;
      c.reset();
      for (int nRanks : {3, 4}) {
        c.setRanks(nRanks);
        const size_t count = 256 * (size_t)nRanks;
        const size_t twoShotBytes = ((size_t)nRanks + 1) * (count / (size_t)nRanks) * sizeof(float);
        ASSERT_LT(twoShotBytes, (size_t)nRanks * count * sizeof(float));
        c.comm_.directA2aScratchBytes = twoShotBytes;
        EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&c.comm_, count, ncclFloat32, ncclSum)) << "nRanks=" << nRanks;
      }
    });
  }
  EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests());
}

// Ranks that set the limits differently would pick different paths for one call (3 ranks, 32 KiB fp32 with a
// 4096-byte one-shot threshold on rank 0 only: rank 0 two-shot, its peers one-shot) and post send/recv that do not
// match. Every rank uses the smallest maximum and threshold, and the graph path only if every rank allows it.
TEST(DirectA2aAllReduceEligibility, AgreeTakesTheMostRestrictiveLimits) {
  const rcclDirectA2aLimits def = {RCCL_DIRECT_A2A_THREE_RANK_MAX_BYTES, RCCL_DIRECT_A2A_DEFAULT_ONESHOT_THRESHOLD_BYTES,
                                   1, 1};
  rcclDirectA2aLimits agreed{};

  rcclDirectA2aLimits same[3] = {def, def, def};
  EXPECT_TRUE(rcclDirectA2aAgree(same, 3, &agreed));
  EXPECT_EQ(def.maxBytes, agreed.maxBytes);
  EXPECT_EQ(def.oneShotBytes, agreed.oneShotBytes);
  EXPECT_EQ(1, agreed.graph);
  EXPECT_EQ(1, agreed.ready);

  rcclDirectA2aLimits threshold[3] = {def, def, def};
  threshold[0].oneShotBytes = 4096;
  EXPECT_FALSE(rcclDirectA2aAgree(threshold, 3, &agreed));
  EXPECT_EQ(4096u, agreed.oneShotBytes);
  EXPECT_EQ(def.maxBytes, agreed.maxBytes);

  rcclDirectA2aLimits disabled[3] = {def, def, def};
  disabled[2].maxBytes = disabled[2].oneShotBytes = 0;
  EXPECT_FALSE(rcclDirectA2aAgree(disabled, 3, &agreed));
  EXPECT_EQ(0u, agreed.maxBytes);
  EXPECT_EQ(0u, agreed.oneShotBytes);

  rcclDirectA2aLimits graph[3] = {def, def, def};
  graph[1].graph = 0;
  EXPECT_FALSE(rcclDirectA2aAgree(graph, 3, &agreed));
  EXPECT_EQ(0, agreed.graph);

  // ready is the scratch outcome, not a setting: it only has to be on everywhere.
  rcclDirectA2aLimits notReady[3] = {def, def, def};
  notReady[1].ready = 0;
  EXPECT_TRUE(rcclDirectA2aAgree(notReady, 3, &agreed));
  EXPECT_EQ(0, agreed.ready);

  // With two ranks the threshold equals the maximum on each rank, and still does after agreeing.
  rcclDirectA2aLimits two[2] = {{4096, 4096, 0, 1}, {RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES,
                                                     RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES, 0, 1}};
  EXPECT_FALSE(rcclDirectA2aAgree(two, 2, &agreed));
  EXPECT_EQ(4096u, agreed.maxBytes);
  EXPECT_EQ(agreed.maxBytes, agreed.oneShotBytes);
}

// Eligibility and the one-shot choice follow the agreed limits on the comm, not this rank's settings.
TEST_F(DirectA2aAllReduceEligibilityTest, UsesTheAgreedLimits) {
  setRanks(3);
  const size_t count = (32 * 1024) / sizeof(float);
  const size_t twoShotBytes = (3 + 1) * divUpCount(count, 3) * sizeof(float);
  comm_.directA2aScratchBytes = twoShotBytes;
  // Under the default 64 KiB threshold 32 KiB is one-shot and needs 3 x 32 KiB of scratch, which this is not.
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, count, ncclFloat32, ncclSum));
  comm_.directA2aOneShotBytes = 4096;
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, count, ncclFloat32, ncclSum));

  reset();
  comm_.directA2aMaxBytes = 0;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 1, ncclFloat32, ncclSum));
}

// Every element of an uneven two-shot split belongs to exactly one shard, and shards are contiguous in rank order.
TEST_F(DirectA2aAllReduceEligibilityTest, TwoShotChunksCoverEveryElementOnce) {
  for (int nRanks : {3, 4}) {
    for (size_t count : {(size_t)16385, (size_t)16384, (size_t)nRanks - 1}) {
      SCOPED_TRACE("nRanks=" + std::to_string(nRanks) + " count=" + std::to_string(count));
      std::vector<int> owners(count, 0);
      size_t next = 0;
      for (int chunk = 0; chunk < nRanks; ++chunk) {
        const size_t chunkCount = rcclDirectA2aChunkCount(count, nRanks, chunk);
        const size_t chunkOffset = rcclDirectA2aChunkOffset(count, nRanks, chunk);
        EXPECT_EQ(next, chunkOffset);
        EXPECT_LE(chunkCount, (count + (size_t)nRanks - 1) / (size_t)nRanks);
        for (size_t i = chunkOffset; i < chunkOffset + chunkCount && i < count; ++i) owners[i]++;
        next = chunkOffset + chunkCount;
      }
      EXPECT_EQ(count, next);
      for (size_t i = 0; i < count; ++i) ASSERT_EQ(1, owners[i]) << "element " << i;
    }
  }
}

TEST_F(DirectA2aAllReduceEligibilityTest, RejectsNullCommAndMissingResources) {
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(nullptr, 256, ncclFloat32, ncclSum));
  comm_.bootstrap = nullptr;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
  reset();
  comm_.directA2aScratch = nullptr;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, RejectsWrongArchitecture) {
  std::strcpy(archName_, "gfx1250");
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
}

// A rank that is itself blocking still has to stay off the path when any peer is not: allRanksBlocking is the
// agreed value, config.blocking is only this rank's.
TEST_F(DirectA2aAllReduceEligibilityTest, RejectsNonBlockingCommunicator) {
  comm_.allRanksBlocking = false;
  comm_.config.blocking = 1;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, EnforcesRankRange) {
  setRanks(1);
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
  reset();
  setRanks(RCCL_DIRECT_A2A_MAX_RANKS + 1);
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, RequiresOneGpuPerNode) {
  comm_.nNodes = 2;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
  reset();
  comm_.maxLocalRanks = 2;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
  reset();
  comm_.minLocalRanks = 2;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, RejectsZeroAndOversizedMessages) {
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 0, ncclFloat32, ncclSum));
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(
    &comm_, RCCL_DIRECT_A2A_MAX_BYTES / sizeof(float) + 1, ncclFloat32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, RejectsUnsupportedOperationAndDatatype) {
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclProd));
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclInt32, ncclSum));
}

TEST_F(DirectA2aAllReduceEligibilityTest, RejectsInsufficientScratch) {
  comm_.directA2aScratchBytes = comm_.nRanks * 256 * sizeof(float) - 1;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));
  comm_.directA2aScratchBytes++;
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, 256, ncclFloat32, ncclSum));

  reset();
  const size_t count = RCCL_DIRECT_A2A_DEFAULT_ONESHOT_THRESHOLD_BYTES / sizeof(float) + 1;
  const size_t maxChunkCount = (count + (size_t)comm_.nRanks - 1) / (size_t)comm_.nRanks;
  comm_.directA2aScratchBytes = ((size_t)comm_.nRanks + 1) * maxChunkCount * sizeof(float) - 1;
  EXPECT_FALSE(rcclDirectA2aAllReduceEligible(&comm_, count, ncclFloat32, ncclSum));
  comm_.directA2aScratchBytes++;
  EXPECT_TRUE(rcclDirectA2aAllReduceEligible(&comm_, count, ncclFloat32, ncclSum));
}

} // namespace RcclUnitTesting
