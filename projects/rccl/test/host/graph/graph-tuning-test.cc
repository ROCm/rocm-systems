/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/graph/tuning.cc: the arch to tuning-model index lookup and the overrides applied over a
// Rome topology model's tuning, with and without an AI NIC.

#include <gtest/gtest.h>

#include <cstring>
#include <memory>

#include "fakes/transport_stubs.h"

#include GRAPH_TUNING_CC_PATH

namespace {

class GraphTuningIndexMicrotest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override { g_rcclUseAinicValue = GetParam(); }
  void TearDown() override { g_rcclUseAinicValue = false; }
};

TEST_P(GraphTuningIndexMicrotest, NaviAndStrixIndexIsTheSameWithAndWithoutAinic) {
  EXPECT_EQ(10, rcclGetTuningIndexForArch("gfx1100"));
  EXPECT_EQ(10, rcclGetTuningIndexForArch("gfx1101"));
  EXPECT_EQ(10, rcclGetTuningIndexForArch("gfx1102"));
  EXPECT_EQ(9, rcclGetTuningIndexForArch("gfx1151"));
  EXPECT_EQ(12, rcclGetTuningIndexForArch("gfx1170"));
  EXPECT_EQ(12, rcclGetTuningIndexForArch("gfx1171"));
  EXPECT_EQ(7, rcclGetTuningIndexForArch("gfx1200"));
  EXPECT_EQ(7, rcclGetTuningIndexForArch("gfx1201"));
}

TEST_P(GraphTuningIndexMicrotest, FeatureSuffixesMatchTheBaseArch) {
  EXPECT_EQ(9, rcclGetTuningIndexForArch("gfx1151:sramecc-:xnack-"));
  EXPECT_EQ(7, rcclGetTuningIndexForArch("gfx1201:xnack-"));
}

TEST_P(GraphTuningIndexMicrotest, NullAndUnknownArchFallBackToModelZero) {
  EXPECT_EQ(0, rcclGetTuningIndexForArch(nullptr));
  EXPECT_EQ(0, rcclGetTuningIndexForArch("gfx0000"));
  EXPECT_EQ(0, rcclGetTuningIndexForArch(""));
}

INSTANTIATE_TEST_SUITE_P(Ainic, GraphTuningIndexMicrotest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "Ainic" : "NoAinic"; });

TEST(GraphTuningIndexAinicMicrotest, Gfx942SwitchesToTheAinicModel) {
  g_rcclUseAinicValue = false;
  EXPECT_EQ(5, rcclGetTuningIndexForArch("gfx942"));
  EXPECT_EQ(5, rcclGetTuningIndexForArch("gfx942:sramecc+:xnack-"));
  g_rcclUseAinicValue = true;
  EXPECT_EQ(8, rcclGetTuningIndexForArch("gfx942"));
  EXPECT_EQ(8, rcclGetTuningIndexForArch("gfx942:sramecc+:xnack-"));
  EXPECT_EQ(6, rcclGetTuningIndexForArch("gfx950"));
  g_rcclUseAinicValue = false;
}

TEST(GraphTuningOverridesMicrotest, ArchIndexReplacesTheRomeModelTuningOnlyForGfx950AndAinicGfx942) {
  auto system = std::make_unique<ncclTopoSystem>();
  auto overrideFrom = [&](const char* arch, bool ainic) {
    char* gcn = system->nodes[GPU].nodes[0].gpu.gcn;
    strncpy(gcn, arch, GCN_ARCH_NAME_LEN - 1);
    gcn[GCN_ARCH_NAME_LEN - 1] = '\0';
    system->tuning = 3;
    g_rcclUseAinicValue = ainic;
    rcclApplyTuningOverrides(system.get());
    g_rcclUseAinicValue = false;
    return system->tuning;
  };
  EXPECT_EQ(6, overrideFrom("gfx950", false));
  EXPECT_EQ(6, overrideFrom("gfx950", true));
  EXPECT_EQ(3, overrideFrom("gfx942", false));
  EXPECT_EQ(8, overrideFrom("gfx942:sramecc+", true));
  EXPECT_EQ(3, overrideFrom("gfx1151", true));
}

}  // namespace
