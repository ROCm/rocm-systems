/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the REAL symmetric cost model (src/tuning/sym_model.cc and
// src/tuning/sym_model/*.cc), focused on how it costs the Tensor Data Mover (Tma) kernels on
// gfx1250 now that NCCL_SYM_TMA_ENABLE defaults to 1. tuning/sym_kernels_wrapper.cc supplies the real
// src/sym_kernels.cc.

#include <gtest/gtest.h>

#include <cfloat>
#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "ScopedHook.h"
#include "SymTdmTestHelpers.h"
#include "fakes/devcomm_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"
#include "fakes/rccl_arch_thresholds_fakes.h"
#include "graph/topo.h"
#include "sym_kernels.h"
#include "tuning.h"

#include SYM_MODEL_CC_PATH
#include SYM_MODEL_GIN_CC_PATH
#include SYM_MODEL_LSA_CC_PATH
#include SYM_MODEL_LSA_BASE_CC_PATH
#include SYM_MODEL_LSA_A2A_CC_PATH

// NCCL 2.32.6: sym_model.cc reads these params, defined in src/tuning/tuning.cc and src/group.cc, neither of which this
// binary compiles. Both resolve through g_loadParam with their production defaults.
int64_t ncclParamSymNoWinEnable() { return g_loadParam("SYM_NOWIN_ENABLE", 0); }
int64_t ncclParamSingleProcMemRegEnable() { return g_loadParam("SINGLE_PROC_MEM_REG_ENABLE", 0); }

// src/tuning/genk_model.cc: sym_model.cc delegates Genk kernels to it. AMD builds no Genk kernels (no SYM_GENK, so
// ncclSymkMask clears kernelMask_Genk) and these tests pass none, so reaching it is a test bug.
ncclResult_t ncclTuningGenkModelSim(struct ncclTuningInput_t* const, struct ncclTuningResult_t* const) {
  ADD_FAILURE() << "ncclTuningGenkModelSim reached, but no Genk kernels are built on AMD";
  return ncclInternalError;
}

namespace {

constexpr int kRanks = 4;
constexpr ncclDataType_t kTy = ncclFloat32;

ncclSymkKernelId TmaKernelFor(ncclFunc_t func) {
  switch (func) {
  case ncclFuncAllReduce:
    return ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST;
  case ncclFuncAllGather:
    return ncclSymkKernelId_AllGather_TmaST;
  default:
    return ncclSymkKernelId_ReduceScatter_TmaLD;
  }
}

const char* FuncName(ncclFunc_t func) {
  switch (func) {
  case ncclFuncAllReduce:
    return "AllReduce";
  case ncclFuncAllGather:
    return "AllGather";
  default:
    return "ReduceScatter";
  }
}

struct Pick {
  int kernelId = ncclSymkKernelId_Count;
  float selectionTimeUs = 0.0f;
  int nChannels = 0;
  int nWarps = 0;
};

class SymModelTdmTest : public ::testing::Test {
 protected:
  void SetUp() override {
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = kRanks;
    comm_->nNodes = 1;
    comm_->symmetricSupport = true;
    comm_->isAllDirectNvlink = true;
    comm_->symkState.hasLsaMultimem = false;
    SetTdmCapableArch(comm_.get());
  }
  void TearDown() override {
    ResetDevcommFakes();
    ResetNcclFakes();
    ResetRcclArchThresholdsFakes();
  }

  void SetArch(const char* arch, int compCap, int warpSize) { SetSymkArch(comm_.get(), arch, compCap, warpSize); }

  // ncclTuningSymkModelSim reads nBytes as the per-rank bytes for AllGather/ReduceScatter and the
  // message bytes for AllReduce, exactly as symmetric_sched.cc fills it for a single work.
  ncclTuningInput_t Input(ncclFunc_t func, size_t nBytes) const {
    ncclTuningInput_t in{};
    in.comm = comm_.get();
    in.tuningMask = NCCL_TUNING_MASK_ALL;
    in.func = func;
    in.redOp = ncclSum;
    in.devRedOp = ncclDevSum;
    in.datatype = kTy;
    in.nBytes = nBytes;
    in.count = in.countMax = nBytes / ncclTypeSize(kTy);
    in.nWorks = 1;
    in.winRegType = ncclSymSendRegRecvReg;
    in.symAligned16B = true;
    in.minCTAs = 1;
    in.maxCTAs = ncclSymkMaxBlocks;
    return in;
  }

  static ncclTuningResult_t Evaluate(ncclTuningInput_t in, int kernelId) {
    ncclTuningResult_t r{};
    r.symKernelId = kernelId;
    r.valid = 1;
    EXPECT_EQ(ncclTuningSymkModelSim(&in, &r, /*internal=*/nullptr), ncclSuccess);  // NCCL 2.32.6 added the unused model-state arg
    return r;
  }

  // Mirrors tuning.cc: the valid kernel with the lowest selection time wins.
  static Pick Select(const ncclTuningInput_t& in) {
    Pick best;
    float bestTime = FLT_MAX;
    for (int k = 0; k < ncclSymkKernelId_Count; ++k) {
      ncclTuningResult_t r = Evaluate(in, k);
      if (!r.valid) continue;
      float t = r.selectionTimeUs > 0.0f ? r.selectionTimeUs : r.timeUs;
      if (t < bestTime) {
        bestTime = t;
        best = {k, t, r.nChannels, r.nWarps};
      }
    }
    return best;
  }

  // Large messages, where the Tma kernels would otherwise win, must land on a vector kernel.
  void ExpectLargeMessagesStayOnVectorKernels(const std::function<void(ncclTuningInput_t&)>& mutate = {}) {
    for (ncclFunc_t func : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter}) {
      ncclTuningInput_t in = Input(func, size_t(256) << 20);
      if (mutate) mutate(in);
      Pick p = Select(in);
      ASSERT_NE(p.kernelId, ncclSymkKernelId_Count) << FuncName(func);
      EXPECT_FALSE(rcclSymkKernelIdIsTma(p.kernelId))
          << FuncName(func) << " picked " << ncclSymkKernelIdToString(p.kernelId);
    }
  }

  std::unique_ptr<ncclComm> comm_;
};

// For cases that need a Tma kernel to survive the mask, which drops them without the SDK's TDM header.
class SymModelTdmReachableTest : public SymModelTdmTest {
 protected:
  void SetUp() override {
    SymModelTdmTest::SetUp();
    if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  }
};

// ---- Default enablement: NCCL_SYM_TMA_ENABLE left at its compile-time default ----

TEST_F(SymModelTdmReachableTest, DefaultParam_Gfx1250_TmaAvailableButNotForced) {
  EXPECT_TRUE(ncclSymkTmaAvailable(comm_.get()));
  EXPECT_FALSE(ncclSymkTmaForced(comm_.get())) << "the default must leave the choice to the cost model";
}

TEST_F(SymModelTdmTest, DefaultParam_NonTdmArch_TmaUnavailable) {
  struct {
    const char* arch;
    int compCap;
    int warpSize;
  } const archs[] = {{"gfx950", 95, 64}, {"gfx942", 94, 64}, {"gfx90a", 90, 64}, {"gfx1200", 120, 32}};
  for (const auto& a : archs) {
    SetArch(a.arch, a.compCap, a.warpSize);
    EXPECT_FALSE(ncclSymkTmaAvailable(comm_.get())) << a.arch;
  }
  comm_->archName = nullptr;
  EXPECT_FALSE(ncclSymkTmaAvailable(comm_.get())) << "unknown arch";
}

TEST_F(SymModelTdmTest, DefaultParam_Gfx950_LargeMessagesStayOnVectorKernels) {
  SetArch("gfx950", 95, /*warpSize=*/64);
  ExpectLargeMessagesStayOnVectorKernels();
}

// ---- Cost model integration: which kernel the model picks, and how it launches it ----

struct SelectionCase {
  ncclFunc_t func;
  size_t nBytes;  // per-rank for AllGather/ReduceScatter, message for AllReduce
  bool expectTma;
};

std::ostream& operator<<(std::ostream& os, const SelectionCase& c) {
  return os << FuncName(c.func) << "_" << c.nBytes;
}

class SymModelTdmSelectionTest : public SymModelTdmTest, public ::testing::WithParamInterface<SelectionCase> {};

TEST_P(SymModelTdmSelectionTest, DefaultParam_PicksTmaOnlyForLargeMessages) {
  const SelectionCase& c = GetParam();
  if (c.expectTma && !TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  Pick p = Select(Input(c.func, c.nBytes));
  ASSERT_NE(p.kernelId, ncclSymkKernelId_Count) << "no symmetric kernel was valid";
  EXPECT_EQ(rcclSymkKernelIdIsTma(p.kernelId), c.expectTma) << "picked " << ncclSymkKernelIdToString(p.kernelId);
  if (c.expectTma) {
    EXPECT_EQ(p.kernelId, TmaKernelFor(c.func));
    // TDM throughput keeps scaling with resident blocks, and symCheckTmaLaunch() needs all 16 warps.
    EXPECT_EQ(p.nChannels, ncclSymkMaxBlocks);
    EXPECT_EQ(p.nWarps, ncclSymkWarpsPerBlock);
  }
}

// Endpoints only: the crossover between them is a tuning choice, not a contract.
INSTANTIATE_TEST_SUITE_P(SymTdmEndpoints, SymModelTdmSelectionTest,
                         ::testing::Values(SelectionCase{ncclFuncAllReduce, 64 << 10, false},
                                           SelectionCase{ncclFuncAllReduce, size_t(1) << 30, true},
                                           SelectionCase{ncclFuncAllGather, 16 << 10, false},
                                           SelectionCase{ncclFuncAllGather, size_t(256) << 20, true},
                                           SelectionCase{ncclFuncReduceScatter, 16 << 10, false},
                                           SelectionCase{ncclFuncReduceScatter, size_t(256) << 20, true}),
                         [](const ::testing::TestParamInfo<SelectionCase>& info) {
                           return std::string(FuncName(info.param.func)) + "_" +
                                  std::to_string(info.param.nBytes >> 10) + "KiB";
                         });

// The model must not offer a Tma kernel whose deep loop would not run even at the minimum block count.
TEST_F(SymModelTdmReachableTest, DefaultParam_BelowDeepLoopBar_TmaKernelInvalid) {
  for (ncclFunc_t func : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter}) {
    ncclSymkKernelId k = TmaKernelFor(func);
    size_t nBytes = 4 << 10;
    ASSERT_FALSE(ncclSymkTmaDeepEligible(comm_.get(), k, nBytes, /*nBlocks=*/1)) << FuncName(func);
    EXPECT_FALSE(Evaluate(Input(func, nBytes), k).valid) << FuncName(func);
  }
}

// When nMaxBlocks would starve the deep loop the model trims blocks rather than dropping the kernel.
TEST_F(SymModelTdmReachableTest, DefaultParam_JustAboveDeepLoopBar_LaunchesOnlyBlocksTheDeepLoopCanFeed) {
  ncclSymkKernelId k = ncclSymkKernelId_ReduceScatter_TmaLD;
  size_t nBytes = size_t(ncclSymkDeepMaxBytePerChunk) * kRanks * 2;  // deep-eligible at 2 blocks, not at 4
  ASSERT_TRUE(ncclSymkTmaDeepEligible(comm_.get(), k, nBytes, 2));
  ASSERT_FALSE(ncclSymkTmaDeepEligible(comm_.get(), k, nBytes, 4));
  ncclTuningResult_t r = Evaluate(Input(ncclFuncReduceScatter, nBytes), k);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, 2);
}

// Large messages: the TDM terms (higher bandwidth for extra setup latency) must beat the vector kernel.
TEST_F(SymModelTdmReachableTest, DefaultParam_LargeMessage_TmaCheaperThanVectorCounterpart) {
  struct {
    ncclFunc_t func;
    ncclSymkKernelId vector;
    size_t nBytes;
  } const cases[] = {
      {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, size_t(1) << 30},
      {ncclFuncAllGather, ncclSymkKernelId_AllGather_ST, size_t(256) << 20},
      {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LD, size_t(256) << 20},
  };
  for (const auto& c : cases) {
    ncclTuningResult_t tma = Evaluate(Input(c.func, c.nBytes), TmaKernelFor(c.func));
    ncclTuningResult_t vec = Evaluate(Input(c.func, c.nBytes), c.vector);
    ASSERT_TRUE(tma.valid && vec.valid) << FuncName(c.func);
    EXPECT_LT(tma.selectionTimeUs, vec.selectionTimeUs) << FuncName(c.func);
  }
}

// ---- Gates that keep the default-on Tma kernels out of reach ----
// Each skips without the TDM header: the mask already drops Tma there, so the gate under test would not run.

TEST_F(SymModelTdmReachableTest, TmaParamDisabled_LargeMessagePicksVectorKernel) {
  ScopedHook loadParam(g_loadParam, SymTmaEnable(0));
  ExpectLargeMessagesStayOnVectorKernels();
}

TEST_F(SymModelTdmReachableTest, DefaultParam_NotSymAligned16B_LargeMessagePicksVectorKernel) {
  ExpectLargeMessagesStayOnVectorKernels([](ncclTuningInput_t& in) { in.symAligned16B = false; });
}

// Deep-loop eligibility is per work (countMax), not per batch: many small grouped works must not reach Tma.
TEST_F(SymModelTdmReachableTest, DefaultParam_GroupOfSmallWorks_TmaKernelInvalid) {
  ncclTuningInput_t in = Input(ncclFuncAllReduce, size_t(256) << 20);
  in.countMax = (4 << 10) / ncclTypeSize(kTy);
  in.nWorks = 1024;
  EXPECT_FALSE(Evaluate(in, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST).valid);
}

// Without registered windows on both sides only LL kernels are valid, Tma included.
TEST_F(SymModelTdmReachableTest, DefaultParam_UnregisteredWindows_TmaKernelInvalid) {
  ncclTuningInput_t in = Input(ncclFuncAllReduce, size_t(1) << 30);
  in.winRegType = ncclSymSendNonregRecvNonreg;
  EXPECT_FALSE(Evaluate(in, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST).valid);
}

// The model's one-sided contract: AllGather needs only the receive window registered and
// ReduceScatter only the send window; AllReduce needs both. (RCCL never reaches these one-sided
// cases with symAligned16B set: ncclSymAligned16B requires both windows to be symmetric.)
TEST_F(SymModelTdmReachableTest, DefaultParam_OneSidedRegistration_TmaValidOnlyOnTheRequiredSide) {
  struct {
    ncclFunc_t func;
    ncclSymRegType_t reg;
    bool valid;
  } const cases[] = {
      {ncclFuncAllGather, ncclSymSendNonregRecvReg, true},     {ncclFuncAllGather, ncclSymSendRegRecvNonreg, false},
      {ncclFuncReduceScatter, ncclSymSendRegRecvNonreg, true}, {ncclFuncReduceScatter, ncclSymSendNonregRecvReg, false},
      {ncclFuncAllReduce, ncclSymSendNonregRecvReg, false},    {ncclFuncAllReduce, ncclSymSendRegRecvNonreg, false},
  };
  for (const auto& c : cases) {
    ncclTuningInput_t in = Input(c.func, size_t(256) << 20);
    in.winRegType = c.reg;
    EXPECT_EQ(Evaluate(in, TmaKernelFor(c.func)).valid != 0, c.valid) << FuncName(c.func) << " winRegType " << c.reg;
  }
}

TEST_F(SymModelTdmTest, HierCtas_SymCtasCannotExceedTheDefaultCap) {
  g_loadParam = ParamOverride({{"SYM_CTAS", 128}});
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_HierLsaST), ncclSymkAgHierMaxBlocks);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_ReduceScatter_HierLsaLDST), ncclSymkHierMaxBlocks);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllReduce_HierLsaLDST), ncclSymkHierMaxBlocks);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_ST), ncclSymkMaxBlocks);
}

TEST_F(SymModelTdmTest, HierCtas_EnvSetsTheCountOfEveryHierarchicalKernel) {
  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", 120}});
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_HierLsaST), 120);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_HierLsaTmaST), ncclSymkAgHierTmaMaxBlocks);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_ReduceScatter_HierLsaLDST), 120);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllReduce_HierLsaLDST), 120);
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_ST), 0);
}

TEST_F(SymModelTdmTest, HierCtas_SymCtasReducesFromTheOverriddenCap) {
  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", 96}, {"SYM_CTAS", 40}});
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_HierLsaST), 40);
  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", 96}, {"SYM_CTAS", 128}});
  EXPECT_EQ(ncclSymkModelCtasEnvOverride(ncclSymkKernelId_AllGather_HierLsaST), 96);
}

// ---- Hierarchical AllGather: gfx1250 partition mode, the only place the mask offers it ----

// g_loadParam stub: SYM_CTAS reads as ncclSymkMaxBlocks; every other param keeps its default.
int64_t SymCtasAtMaxBlocks(const char* env, int64_t deftVal) {
  return std::string(env) == "SYM_CTAS" ? ncclSymkMaxBlocks : deftVal;
}

// g_loadParam stub: SYM_CTAS reads 100, above both hierarchical block caps.
int64_t SymCtas100(const char* env, int64_t deftVal) {
  return std::string(env) == "SYM_CTAS" ? 100 : deftVal;
}

// g_loadParam stub: SYM_CTAS reads 21, under the TDM block cap but not a multiple of the package split.
int64_t SymCtas21(const char* env, int64_t deftVal) {
  return std::string(env) == "SYM_CTAS" ? 21 : deftVal;
}

// Packages of two ranks, so the fixture's four ranks make two packages.
class SymModelTdmHierTest : public SymModelTdmReachableTest {
 protected:
  void SetUp() override {
    SymModelTdmReachableTest::SetUp();
    comm_->hasMloPart = true;
    comm_->symkState.kcomm.hierScaleInSize = 2;
    comm_->symkState.hierMaxBlocks = ncclSymkAgHierMaxBlocks;
  }

  // What NCCL_SYM_KERNEL=AllGather_HierLsaTmaST leaves to the model.
  ncclTuningResult_t EvaluateForcedHierTma(size_t nBytes) {
    comm_->tuningContext.forced[ncclFuncAllGather] = 1;
    return Evaluate(Input(ncclFuncAllGather, nBytes), ncclSymkKernelId_AllGather_HierLsaTmaST);
  }

  // Blocks the vector kernel's groups use out of nBlocks.
  int AgHierLaunchBlocks(int nBlocks) {
    struct ncclSymkHierTuning tuned;
    bool hier = ncclSymkHierLaunchTuning(comm_.get(), ncclSymkKernelId_AllGather_HierLsaST, 0, nBlocks, &tuned);
    return hier ? tuned.blocks : nBlocks;
  }
};

TEST_F(SymModelTdmHierTest, ForcedHierTma_LaunchesItsBlockCapAtFullWidth) {
  ncclTuningResult_t r = EvaluateForcedHierTma(size_t(64) << 20);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, ncclSymkAgHierTmaMaxBlocks);
  EXPECT_EQ(r.nWarps, ncclSymkWarpsPerBlock);
}

// Three packages split 48 blocks as 9 for the copying group and 19 for each pushing group, leaving one idle.
TEST_F(SymModelTdmHierTest, ForcedHierTma_ThreePackages_LaunchesOnlyTheBlocksTheGroupsUse) {
  comm_->nRanks = 6;
  ncclTuningResult_t r = EvaluateForcedHierTma(size_t(64) << 20);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, 47);
}

// NCCL_SYM_CTAS replaces the model's block bounds, so it has to respect the same cap.
TEST_F(SymModelTdmHierTest, ForcedHierTma_SymCtasAboveTheCap_LaunchesTheCap) {
  ScopedHook loadParam(g_loadParam, SymCtasAtMaxBlocks);
  ncclTuningResult_t r = EvaluateForcedHierTma(size_t(64) << 20);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, ncclSymkAgHierTmaMaxBlocks);
}

// Each hierarchical kernel keeps its own cap under NCCL_SYM_CTAS.
TEST_F(SymModelTdmHierTest, SymCtasAboveBothCaps_EachKernelLaunchesItsOwnCap) {
  ScopedHook loadParam(g_loadParam, SymCtas100);
  comm_->tuningContext.forced[ncclFuncAllGather] = 1;
  ncclTuningResult_t tma = Evaluate(Input(ncclFuncAllGather, size_t(64) << 20), ncclSymkKernelId_AllGather_HierLsaTmaST);
  ASSERT_TRUE(tma.valid);
  EXPECT_EQ(tma.nChannels, ncclSymkAgHierTmaMaxBlocks);
  ncclTuningResult_t vec = Evaluate(Input(ncclFuncAllGather, size_t(64) << 20), ncclSymkKernelId_AllGather_HierLsaST);
  ASSERT_TRUE(vec.valid);
  EXPECT_EQ(vec.nChannels, ncclSymkAgHierMaxBlocks);
}

// 21 blocks on three packages split as 4 for the copying group and 8 for each pushing group, so 20 launch.
TEST_F(SymModelTdmHierTest, ForcedHierTma_SymCtasTrimmedByThePackageSplit) {
  ScopedHook loadParam(g_loadParam, SymCtas21);
  comm_->nRanks = 6;
  ncclTuningResult_t r = EvaluateForcedHierTma(size_t(64) << 20);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, 20);
}

// Sixteen ranks in packages of two make eight packages; the TDM kernel launches 3 + 7 * 6 = 45 blocks, the vector one 4 + 7 * 9 = 67.
TEST_F(SymModelTdmHierTest, EightPackages_BlockCounts) {
  ScopedHook loadParam(g_loadParam, SymCtas100);  // The vector kernel only reaches its cap when asked to.
  comm_->nRanks = 16;
  comm_->tuningContext.forced[ncclFuncAllGather] = 1;
  ncclTuningResult_t tma = EvaluateForcedHierTma(size_t(64) << 20);
  ASSERT_TRUE(tma.valid);
  EXPECT_EQ(tma.nChannels, 45);
  ncclTuningResult_t vec = Evaluate(Input(ncclFuncAllGather, size_t(64) << 20), ncclSymkKernelId_AllGather_HierLsaST);
  ASSERT_TRUE(vec.valid);
  EXPECT_EQ(vec.nChannels, 67);
}

// The by-size block count never undercuts NCCL_MIN_CTAS.
TEST_F(SymModelTdmHierTest, VectorKernel_HonorsMinCtas) {
  comm_->nRanks = 16;
  comm_->tuningContext.forced[ncclFuncAllGather] = 1;
  ncclTuningInput_t in = Input(ncclFuncAllGather, size_t(1) << 20);
  in.minCTAs = ncclSymkAgHierMaxBlocks;
  in.maxCTAs = MAXCHANNELS;
  ncclTuningResult_t r = Evaluate(in, ncclSymkKernelId_AllGather_HierLsaST);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, AgHierLaunchBlocks(ncclSymkAgHierMaxBlocks));
}

// hierPushFlags is sized at init, so NCCL_SYM_HIER_CTAS raised after init cannot launch past its rows.
TEST_F(SymModelTdmHierTest, VectorKernel_HierCtasAboveTheInitRows_LaunchesTheRows) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_HIER_CTAS", 96}}));
  comm_->tuningContext.forced[ncclFuncAllGather] = 1;
  ncclTuningResult_t r = Evaluate(Input(ncclFuncAllGather, size_t(64) << 20), ncclSymkKernelId_AllGather_HierLsaST);
  ASSERT_TRUE(r.valid);
  EXPECT_EQ(r.nChannels, AgHierLaunchBlocks(comm_->symkState.hierMaxBlocks));
}

// The vector kernels hold every size range, so neither TDM kernel runs unless asked for.
TEST_F(SymModelTdmHierTest, DefaultParam_AllGatherStaysOnVectorKernels) {
  for (size_t nBytes : {size_t(16) << 10, size_t(1) << 20, size_t(64) << 20}) {
    Pick p = Select(Input(ncclFuncAllGather, nBytes));
    ASSERT_NE(p.kernelId, ncclSymkKernelId_Count) << nBytes;
    EXPECT_FALSE(rcclSymkKernelIdIsTma(p.kernelId)) << nBytes << " B picked " << ncclSymkKernelIdToString(p.kernelId);
  }
}

// NCCL_SYM_TMA_ENABLE=2 leaves only the TDM kernels, which take the size ranges of their vector twins.
TEST_F(SymModelTdmHierTest, TmaForced_TdmKernelsSplitAllGatherLikeTheirVectorTwins) {
  ScopedHook loadParam(g_loadParam, SymTmaEnable(2));
  struct {
    size_t nBytes;  // per rank; the thresholds count bus bytes, four times this
    ncclSymkKernelId expected;
  } const cases[] = {
      {16 << 10, ncclSymkKernelId_AllGather_TmaST},  // LL's range, and there is no TDM LL
      {1 << 20, ncclSymkKernelId_AllGather_TmaST},
      {size_t(64) << 20, ncclSymkKernelId_AllGather_HierLsaTmaST},
  };
  for (const auto& c : cases) {
    Pick p = Select(Input(ncclFuncAllGather, c.nBytes));
    EXPECT_EQ(p.kernelId, c.expected) << c.nBytes << " B picked " << ncclSymkKernelIdToString(p.kernelId);
  }
}

// gfx1250 partition mode runs ReduceScatter on LL up to 1 MiB of bus bytes, then on the hierarchical kernel. avg has
// no hierarchical kernel, so LD takes its range.
TEST_F(SymModelTdmTest, Gfx1250PartitionMode_ReduceScatterOrder) {
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;  // the fixture's four ranks make two packages
  struct {
    size_t nBytes;  // per rank; the crossover counts bus bytes, four times this
    bool avg;
    ncclSymkKernelId expected;
  } const cases[] = {
      {size_t(256) << 10, false, ncclSymkKernelId_ReduceScatter_LL},
      {size_t(512) << 10, false, ncclSymkKernelId_ReduceScatter_HierLsaLDST},
      {size_t(256) << 10, true, ncclSymkKernelId_ReduceScatter_LL},
      {size_t(512) << 10, true, ncclSymkKernelId_ReduceScatter_LD},
  };
  for (const auto& c : cases) {
    ncclTuningInput_t in = Input(ncclFuncReduceScatter, c.nBytes);
    if (c.avg) {
      in.redOp = ncclAvg;
      in.devRedOp = ncclDevSumPostDiv;
    }
    Pick p = Select(in);
    EXPECT_EQ(p.kernelId, c.expected) << c.nBytes << " B " << (c.avg ? "avg" : "sum") << " picked "
                                      << ncclSymkKernelIdToString(p.kernelId);
  }
}

// gfx1250 partition mode runs AllReduce on the hierarchical kernel from the floor of its window, at its tuned width.
TEST_F(SymModelTdmTest, Gfx1250PartitionMode_AllReducePicksHier) {
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;
  rcclArchThresholds table{};
  table.arHierSymMinR2 = size_t(8) << 20;
  comm_->archThresholds = &table;
  struct {
    size_t nBytes;
    int nChannels;
    int nThreads;
  } const cases[] = {
      {size_t(8) << 20, 64, 256},
      {size_t(64) << 20, 64, 256},
      {(size_t(64) << 20) + 4096, 88, 512},
      {size_t(1) << 30, 88, 512},
  };
  for (const auto& c : cases) {
    ncclTuningInput_t in = Input(ncclFuncAllReduce, c.nBytes);
    in.maxCTAs = MAXCHANNELS;
    Pick p = Select(in);
    EXPECT_EQ(p.kernelId, ncclSymkKernelId_AllReduce_HierLsaLDST)
        << c.nBytes << " B picked " << ncclSymkKernelIdToString(p.kernelId);
    EXPECT_EQ(p.nChannels, c.nChannels) << c.nBytes;
    EXPECT_EQ(p.nWarps, c.nThreads / comm_->WarpSize) << c.nBytes;
  }
}

// The flat kernels keep their range below the window's floor, which is lower across hosts, and wherever the table
// opens no window, as SPX's does for CPX.
TEST_F(SymModelTdmTest, Gfx1250PartitionMode_AllReduceYieldsOnlyInsideTheHierWindow) {
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;
  constexpr ncclSymkKernelId vec = ncclSymkKernelId_AllReduce_RSxLD_AGxST;
  rcclArchThresholds table{};
  table.arHierSymMinR2 = size_t(8) << 20;
  table.arHierSymMinR2MultiNode = size_t(2) << 20;
  const ncclTuningInput_t atFloor = Input(ncclFuncAllReduce, table.arHierSymMinR2);
  const ncclTuningInput_t belowFloor = Input(ncclFuncAllReduce, table.arHierSymMinR2 - 1);
  const ncclTuningInput_t aboveMultiHostFloor = Input(ncclFuncAllReduce, table.arHierSymMinR2MultiNode);

  comm_->archThresholds = &table;
  EXPECT_FALSE(Evaluate(atFloor, vec).valid);
  EXPECT_TRUE(Evaluate(belowFloor, vec).valid);
  EXPECT_TRUE(Evaluate(aboveMultiHostFloor, vec).valid);

  auto topo = std::make_unique<ncclTopoSystem>();
  topo->nHosts = 2;
  comm_->topo = topo.get();
  EXPECT_FALSE(Evaluate(aboveMultiHostFloor, vec).valid) << "multi-host floor";
  EXPECT_TRUE(Evaluate(Input(ncclFuncAllReduce, table.arHierSymMinR2MultiNode - 1), vec).valid);
  comm_->topo = nullptr;

  comm_->archThresholds = nullptr;
  EXPECT_TRUE(Evaluate(atFloor, vec).valid) << "no table";
  rcclArchThresholds noWindow{};
  comm_->archThresholds = &noWindow;
  EXPECT_TRUE(Evaluate(atFloor, vec).valid) << "table without a hierarchical window";
}

// The other kernels give way only where the hierarchical one can run and the user left the choice to the model.
TEST_F(SymModelTdmTest, Gfx1250PartitionMode_AllReduceYieldsOnlyWhereHierRuns) {
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;
  rcclArchThresholds table{};
  table.arHierSymMinR2 = size_t(8) << 20;
  comm_->archThresholds = &table;
  constexpr ncclSymkKernelId vec = ncclSymkKernelId_AllReduce_RSxLD_AGxST;
  const ncclTuningInput_t in = Input(ncclFuncAllReduce, size_t(16) << 20);
  EXPECT_FALSE(Evaluate(in, vec).valid);

  comm_->tuningContext.forced[ncclFuncAllReduce] = 1;
  EXPECT_TRUE(Evaluate(in, vec).valid) << "forced";
  comm_->tuningContext.forced[ncclFuncAllReduce] = 0;

  ncclTuningInput_t notHier = in;
  notHier.tuningMask = NCCL_TUNING_MASK_ALL &
                       ~rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_AllReduce_HierLsaLDST);
  EXPECT_TRUE(Evaluate(notHier, vec).valid) << "selection without the hierarchical kernel";

  ncclTuningInput_t partial = in;
  for (ncclSymRegType_t reg : {ncclSymSendRegRecvNonreg, ncclSymSendNonregRecvReg}) {
    partial.winRegType = reg;
    EXPECT_FALSE(Evaluate(partial, ncclSymkKernelId_AllReduce_HierLsaLDST).valid) << "winRegType " << reg;
    EXPECT_NE(Select(partial).kernelId, ncclSymkKernelId_Count) << "winRegType " << reg;
  }

  comm_->symkState.kcomm.hierScaleInSize = 4;
  EXPECT_TRUE(Evaluate(in, vec).valid) << "one package";
}

// Where the preferred ReduceScatter kernel can't run, the next one takes its range: LD for a grouped launch below the
// crossover, LL for an unregistered send above it, and TmaLD for a selection that allows it but not LD. A forced
// choice skips the ordering.
TEST_F(SymModelTdmTest, Gfx1250PartitionMode_ReduceScatterFallbacks) {
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;  // the fixture's four ranks make two packages
  constexpr ncclSymkKernelId ll = ncclSymkKernelId_ReduceScatter_LL;
  constexpr ncclSymkKernelId tmaLd = ncclSymkKernelId_ReduceScatter_TmaLD;

  ncclTuningInput_t grouped = Input(ncclFuncReduceScatter, size_t(256) << 10);
  grouped.nWorks = 2;
  EXPECT_EQ(Select(grouped).kernelId, ncclSymkKernelId_ReduceScatter_LD) << "grouped, below the crossover";

  ncclTuningInput_t unregistered = Input(ncclFuncReduceScatter, size_t(512) << 10);
  unregistered.winRegType = ncclSymSendNonregRecvReg;
  EXPECT_EQ(Select(unregistered).kernelId, ll) << "unregistered send, above the crossover";

  // Select() ignores the selection, so check the two kernels it allows directly.
  if (TmaReachableOnThisBuild()) {
    ncclTuningInput_t tdmOnly = Input(ncclFuncReduceScatter, size_t(512) << 10);
    tdmOnly.tuningMask = rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ll) |
                         rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + tmaLd);
    EXPECT_TRUE(Evaluate(tdmOnly, tmaLd).valid) << "TmaLD takes LD's place";
    EXPECT_FALSE(Evaluate(tdmOnly, ll).valid);
  }

  ncclTuningInput_t forced = Input(ncclFuncReduceScatter, size_t(512) << 10);
  EXPECT_TRUE(rcclSymkReduceScatterYieldsInPartitionMode(&forced, ll, ~ncclSymkKernelMask(0)));
  comm_->tuningContext.forced[ncclFuncReduceScatter] = 1;
  EXPECT_FALSE(rcclSymkReduceScatterYieldsInPartitionMode(&forced, ll, ~ncclSymkKernelMask(0)))
    << "a forced choice leaves the kernel to the cost model";
}

// An algorithm selection naming only the TDM hierarchical kernel reaches it without NCCL_SYM_KERNEL.
TEST_F(SymModelTdmHierTest, SelectionOfOnlyHierTma_KeepsItValid) {
  ncclTuningInput_t in = Input(ncclFuncAllGather, size_t(1) << 20);
  in.tuningMask = rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_AllGather_HierLsaTmaST);
  EXPECT_TRUE(Evaluate(in, ncclSymkKernelId_AllGather_HierLsaTmaST).valid);
}

// ---- gfx1250 in SPX and DPX: gfx950's block widths, LL slot cap, AllGather store switch and store block cap ----

class SymModelGfx1250TunedTest : public SymModelTdmTest {
 protected:
  // Every rank of a DPX comm reads the DPX table. A CPX comm is partitioned too but reads the SPX one.
  void MakeDpx() {
    comm_->hasMloPart = true;
    g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpxTable_;
    comm_->archThresholds = &dpxTable_;
  }
  void MakeCpx() {
    comm_->hasMloPart = true;
    g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &dpxTable_;
    comm_->archThresholds = &spxTable_;
  }

  int WarpsFor(ncclFunc_t func, int kernelId, size_t nBytes) {
    ncclTuningResult_t r = Evaluate(Input(func, nBytes), kernelId);
    EXPECT_TRUE(r.valid) << ncclSymkKernelIdToString(kernelId) << " at " << nBytes << " B";
    return r.nWarps;
  }

  rcclArchThresholds spxTable_{};
  rcclArchThresholds dpxTable_{};
};

// Widths are thread counts over a 32-wide wavefront. The fixture's four ranks are within the wide LL cap.
TEST_F(SymModelGfx1250TunedTest, Spx_LsaKernelsLaunchAtTheirBandWidth) {
  const struct {
    ncclFunc_t func;
    ncclSymkKernelId kernelId;
    size_t nBytes;  // per rank for AllGather/ReduceScatter, message for AllReduce
    int nThreads;
  } cases[] = {
      {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_AGxLL_R, 32 << 10, 256},
      {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_AGxLL_R, 64 << 10, 512},
      {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, 256 << 10, 256},
      {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, 1 << 20, 512},
      {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LL, 16 << 10, 512},
      {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LD, 128 << 10, 512},
      {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LD, 1 << 20, 1024},
      {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LD, 4 << 20, 256},
      {ncclFuncAllGather, ncclSymkKernelId_AllGather_LL, 64 << 10, 256},
      {ncclFuncAllGather, ncclSymkKernelId_AllGather_LL, 128 << 10, 512},
      {ncclFuncAllGather, ncclSymkKernelId_AllGather_ST, 4 << 20, 256},
      {ncclFuncAllGather, ncclSymkKernelId_AllGather_ST, 16 << 20, 512},
  };
  for (const auto& c : cases) {
    EXPECT_EQ(WarpsFor(c.func, c.kernelId, c.nBytes), c.nThreads / 32)
        << ncclSymkKernelIdToString(c.kernelId) << " at " << c.nBytes << " B";
  }
}

TEST_F(SymModelGfx1250TunedTest, VectorKernelWidth_SpxAndDpxTakeTheBands_CpxAndOtherArchesKeepTheDefault) {
  constexpr ncclSymkKernelId ar = ncclSymkKernelId_AllReduce_RSxLD_AGxST;
  constexpr size_t nBytes = size_t(1) << 20;  // inside AllReduce's 512-thread band
  EXPECT_EQ(WarpsFor(ncclFuncAllReduce, ar, nBytes), 512 / 32) << "SPX";
  MakeDpx();
  EXPECT_EQ(WarpsFor(ncclFuncAllReduce, ar, nBytes), 512 / 32) << "DPX";
  MakeCpx();
  EXPECT_EQ(WarpsFor(ncclFuncAllReduce, ar, nBytes), 256 / 32) << "CPX";

  comm_->hasMloPart = false;
  comm_->archThresholds = nullptr;
  SetArch("gfx942", /*compCap=*/94, /*warpSize=*/64);
  EXPECT_EQ(WarpsFor(ncclFuncAllReduce, ar, nBytes), 256 / 64) << "gfx942";
}

// The shared LL slot buffer holds 512-thread blocks only up to eight LSA ranks, so larger teams stay at 256.
TEST_F(SymModelGfx1250TunedTest, Spx_LLWidthCappedAboveEightLsaRanks) {
  for (int nRanks : {8, 16}) {
    comm_->nRanks = nRanks;
    int nThreads = nRanks <= 8 ? 512 : 256;
    EXPECT_EQ(WarpsFor(ncclFuncAllReduce, ncclSymkKernelId_AllReduce_AGxLL_R, 64 << 10), nThreads / 32) << nRanks;
    EXPECT_EQ(WarpsFor(ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LL, 16 << 10), nThreads / 32) << nRanks;
    EXPECT_EQ(ncclSymkGfx1250LLMaxThreads(comm_.get()), nThreads) << nRanks;
  }
}

// From 1 MiB of bus bytes AllGather's LL gives way to the store kernel, unless the choice is forced or the selection
// leaves no store kernel. Partition mode keeps its own order.
TEST_F(SymModelGfx1250TunedTest, Spx_AllGatherLLYieldsToTheStoreKernelFrom1MiB) {
  constexpr ncclSymkKernelId ll = ncclSymkKernelId_AllGather_LL;
  const size_t switchBytes = (size_t(1) << 20) / kRanks;  // per rank
  EXPECT_TRUE(Evaluate(Input(ncclFuncAllGather, switchBytes - (4 << 10)), ll).valid) << "below the switch";
  EXPECT_FALSE(Evaluate(Input(ncclFuncAllGather, switchBytes), ll).valid) << "at the switch";

  ncclTuningInput_t noStore = Input(ncclFuncAllGather, switchBytes);
  noStore.tuningMask = rcclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ll);
  EXPECT_TRUE(Evaluate(noStore, ll).valid) << "selection without a store kernel";

  ncclTuningInput_t in = Input(ncclFuncAllGather, switchBytes);
  comm_->hasMloPart = true;
  EXPECT_FALSE(rcclSymkAllGatherLLYieldsToSTGfx1250Spx(&in, ll, ~ncclSymkKernelMask(0))) << "partition mode";
  comm_->hasMloPart = false;

  comm_->tuningContext.forced[ncclFuncAllGather] = 1;
  EXPECT_TRUE(Evaluate(in, ll).valid) << "forced";
}

// The store kernel launches at most 24 blocks in SPX and DPX. CPX keeps the full range.
TEST_F(SymModelGfx1250TunedTest, AllGatherStoreKernelCappedAt24BlocksInSpxAndDpx) {
  comm_->nRanks = 8;
  const ncclTuningInput_t in = Input(ncclFuncAllGather, size_t(1) << 20);
  EXPECT_EQ(Evaluate(in, ncclSymkKernelId_AllGather_ST).nChannels, 24) << "SPX";
  MakeDpx();
  EXPECT_EQ(Evaluate(in, ncclSymkKernelId_AllGather_ST).nChannels, 24) << "DPX";
  MakeCpx();
  EXPECT_EQ(Evaluate(in, ncclSymkKernelId_AllGather_ST).nChannels, ncclSymkMaxBlocks) << "CPX";
}

// ---- LSA CTA selection: the legacy rule lsa.cc keeps after the NCCL 2.32.3 refactor ----

// The vector AllGather on eight ranks of a non-gfx950 AMD GPU, so lsa.cc may use all ncclSymkMaxBlocks CTAs.
class SymModelLsaCtaTest : public SymModelTdmTest {
 protected:
  void SetUp() override {
    SymModelTdmTest::SetUp();
    SetArch("gfx942", /*compCap=*/94, /*warpSize=*/64);
    comm_->nRanks = 8;
  }

  ncclTuningInput_t LsaInput(size_t nBytes, int minCTAs, int maxCTAs) const {
    ncclTuningInput_t in = Input(ncclFuncAllGather, nBytes);
    in.minCTAs = minCTAs;
    in.maxCTAs = maxCTAs;
    return in;
  }

  struct Choice {
    int nBlocks = 0;
    float timeUs = 0.0f;
    float selectionTimeUs = 0.0f;
  };

  Choice ChooseCtas(ncclTuningInput_t in) const {
    Choice c;
    EXPECT_EQ(ncclSuccess, ncclSymkLsaModel(&in, ncclSymkKernelId_AllGather_ST, in.nBytes, &c.timeUs,
                                            &c.selectionTimeUs, &c.nBlocks));
    return c;
  }
};

// Pick the fewest CTAs whose estimate, without the per-CTA resource penalty, is within 1.5% (withinPeakFactor for
// the vector AllGather) of the widest count's. Charging the penalty inside that comparison instead picks 1, 1, 1, 6,
// 18, 54, 62 here. The expected counts were worked out outside the code under test, from the AllGather cost model
// at baseLat 13 us, 5 GiB/s per CTA and a 1200 GiB/s peak, so a wrong factor or model moves only the result.
TEST_F(SymModelLsaCtaTest, AllGatherST_PicksFewestCtasWithinPeakOfTheWidestEstimate) {
  const struct {
    size_t nBytes;
    int expectedCtas;
  } cases[] = {{size_t(1) << 10, 4},  {size_t(4) << 10, 10},  {size_t(16) << 10, 26}, {size_t(64) << 10, 52},
               {size_t(256) << 10, 62}, {size_t(1) << 20, 64}, {size_t(4) << 20, 64}};
  for (const auto& c : cases) {
    Choice choice = ChooseCtas(LsaInput(c.nBytes, 1, ncclSymkMaxBlocks));
    EXPECT_EQ(choice.nBlocks, c.expectedCtas) << c.nBytes << " B";
  }
}

// gfx950 caps the vector AllGather at 24 CTAs, so the same rule runs over a narrower range.
TEST_F(SymModelLsaCtaTest, AllGatherST_Gfx950_PicksWithinTheCap) {
  SetArch("gfx950", /*compCap=*/95, /*warpSize=*/64);
  const struct {
    size_t nBytes;
    int expectedCtas;
  } cases[] = {{size_t(1) << 10, 4},  {size_t(4) << 10, 8},  {size_t(16) << 10, 18}, {size_t(64) << 10, 24},
               {size_t(1) << 20, 24}, {size_t(4) << 20, 24}};
  for (const auto& c : cases) {
    Choice choice = ChooseCtas(LsaInput(c.nBytes, 1, ncclSymkMaxBlocks));
    EXPECT_EQ(choice.nBlocks, c.expectedCtas) << c.nBytes << " B";
  }
}

// The penalty is charged to selectionTimeUs only, at 2.5% per CTA, never to the timeUs the selection compares.
// timeUs is the unpenalized estimate, 13 us + softplus(7 * 64 KiB / (nBlocks * 5 GiB/s) - 1), worked out outside the
// code under test.
TEST_F(SymModelLsaCtaTest, AllGatherST_ChargesThePerCtaPenaltyOnlyToSelectionTime) {
  constexpr float kSelectionCostPerCta = 0.025f;
  const struct {
    int nBlocks;
    float unpenalizedTimeUs;
  } cases[] = {{1, 97.4492f}, {6, 26.2415f}, {24, 15.6348f}};
  for (const auto& c : cases) {
    Choice choice = ChooseCtas(LsaInput(size_t(64) << 10, c.nBlocks, c.nBlocks));
    ASSERT_EQ(choice.nBlocks, c.nBlocks);
    EXPECT_NEAR(choice.timeUs, c.unpenalizedTimeUs, 0.001f) << c.nBlocks << " CTAs";
    EXPECT_FLOAT_EQ(choice.selectionTimeUs, choice.timeUs * (1.0f + kSelectionCostPerCta * c.nBlocks));
  }
}

// The CTA search prices each candidate from setup computed once per search. That must give exactly what the base
// model's ncclSoftMin/ncclSoftPlus formula gives from the same setup, for every kernel and CTA count.
TEST_F(SymModelLsaCtaTest, BaseEstimateFromSetupMatchesTheFormulaForEveryKernelAndCtaCount) {
  for (ncclFunc_t func : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter}) {
    for (size_t nBytes : {size_t(1) << 10, size_t(64) << 10, size_t(1) << 20, size_t(64) << 20}) {
      ncclTuningInput_t in = Input(func, nBytes);
      for (int k = 0; k < ncclSymkKernelId_Count; ++k) {
        ncclSymkKernelId kernelId = static_cast<ncclSymkKernelId>(k);
        ncclSymkLsaBaseParams p{};
        ncclSymkLsaBaseParamsFor(&in, kernelId, nBytes, &p);
        ASSERT_EQ(p.softMinExpM1, std::exp(p.peakBw / p.smBw) - 1) << ncclSymkKernelIdToString(kernelId);
        for (int nBlocks = 1; nBlocks <= ncclSymkMaxBlocks; ++nBlocks) {
          ncclSymkLsaEstimate e;
          bool modeled = false;
          ncclSymkLsaBaseEstimate(&p, nBlocks, &e, &modeled);
          double bw = ncclSoftMin(nBlocks * p.smBw * p.busMultiplier, p.peakBw, p.smBw);
          double expected = p.baseLat + ncclSoftPlus(p.busBytes / bw - 1, 1);
          ASSERT_EQ(e.ctaSelectionTimeUs, expected) << ncclSymkKernelIdToString(kernelId) << " " << nBlocks << " CTAs";
          EXPECT_EQ(e.timeUs, static_cast<float>(expected));
        }
      }
    }
  }
}

// The setup half, as the CTA search uses it: timeUs for one LL and one Simple kernel of each collective the AllGather
// ST tests above leave out, at 1 CTA (below the peak) and 64 (at it). The values were worked out outside the code under
// test, from rcclSymkTuningModel_0 and the busBytes rules in lsa_base.cc, so a wrong table entry, byte count or LL
// rescale moves only the result.
TEST_F(SymModelLsaCtaTest, BaseSetupPricesEachCollectiveAndProtocolFromItsTableEntries) {
  const struct {
    ncclFunc_t func;
    ncclSymkKernelId kernelId;
    size_t nBytes;
    int nBlocks;
    float timeUs;
  } cases[] = {
    {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_AGxLL_R, size_t(64) << 10, 1, 244.3750f},
    {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_AGxLL_R, size_t(64) << 10, 64, 17.3260f},
    {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, size_t(1) << 20, 1, 360.2969f},
    {ncclFuncAllReduce, ncclSymkKernelId_AllReduce_RSxLD_AGxST, size_t(1) << 20, 64, 23.8535f},
    {ncclFuncAllGather, ncclSymkKernelId_AllGather_LL, size_t(64) << 10, 1, 96.2784f},
    {ncclFuncAllGather, ncclSymkKernelId_AllGather_LL, size_t(64) << 10, 64, 9.5554f},
    {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LL, size_t(64) << 10, 1, 156.4844f},
    {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LL, size_t(64) << 10, 64, 12.5322f},
    {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LD, size_t(1) << 20, 1, 355.7969f},
    {ncclFuncReduceScatter, ncclSymkKernelId_ReduceScatter_LD, size_t(1) << 20, 64, 19.7074f},
  };
  for (const auto& c : cases) {
    ncclTuningInput_t in = Input(c.func, c.nBytes);
    ncclSymkLsaBaseParams p{};
    ncclSymkLsaBaseParamsFor(&in, c.kernelId, c.nBytes, &p);
    ncclSymkLsaEstimate e;
    bool modeled = false;
    ncclSymkLsaBaseEstimate(&p, c.nBlocks, &e, &modeled);
    ASSERT_TRUE(modeled) << ncclSymkKernelIdToString(c.kernelId) << " " << c.nBlocks << " CTAs";
    EXPECT_NEAR(e.timeUs, c.timeUs, 0.001f) << ncclSymkKernelIdToString(c.kernelId) << " " << c.nBlocks << " CTAs";
  }
}

// ---- Window-optional symmetric LL kernels (NCCL 2.32.6 "Make the new cost model work with genkernels") ----

// The model itself drops the symmetric LL kernels for unregistered buffers, so tuning.cc can pick the next-best
// kernel, unless NCCL_SYM_NOWIN_ENABLE asks for them.
class SymModelNoWinTest : public SymModelTdmTest {
 protected:
  void SetUp() override {
    SymModelTdmTest::SetUp();
    SetArch("gfx950", 95, /*warpSize=*/64);
    comm_->intraRanks = 1;
  }

  bool LlValid(ncclSymRegType_t reg) {
    ncclTuningInput_t in = Input(ncclFuncAllReduce, 4 << 10);
    in.winRegType = reg;
    return Evaluate(in, ncclSymkKernelId_AllReduce_AGxLL_R).valid != 0;
  }
};

TEST_F(SymModelNoWinTest, DefaultParam_UnregisteredBuffers_SymkLlInvalid) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_NOWIN_ENABLE", 0}}));
  ASSERT_TRUE(LlValid(ncclSymSendRegRecvReg)) << "precondition: the LL kernel is valid with both windows registered";
  EXPECT_TRUE(LlValid(ncclSymSendRegRecvNonreg)) << "one registered window is enough";
  EXPECT_FALSE(LlValid(ncclSymSendNonregRecvNonreg));
}

TEST_F(SymModelNoWinTest, NoWinEnabled_UnregisteredBuffers_SymkLlValid) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_NOWIN_ENABLE", 1}}));
  EXPECT_TRUE(LlValid(ncclSymSendNonregRecvNonreg));
}

// With several GPUs per thread the LL kernel can only run once the internal symk devComm exists.
TEST_F(SymModelNoWinTest, NoWinEnabled_MultipleGpusPerThread_SymkLlNeedsInitializedDevComm) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_NOWIN_ENABLE", 1}}));
  comm_->intraRanks = 2;
  comm_->symkState.initialized = false;
  EXPECT_FALSE(LlValid(ncclSymSendNonregRecvNonreg)) << "devComm not yet created";
  EXPECT_TRUE(LlValid(ncclSymSendRegRecvReg)) << "registered windows are not gated";
  comm_->symkState.initialized = true;
  EXPECT_TRUE(LlValid(ncclSymSendNonregRecvNonreg)) << "devComm already created";
}

// NCCL_SINGLE_PROC_MEM_REG_ENABLE lifts the several-GPUs-per-thread gate before the devComm exists.
TEST_F(SymModelNoWinTest, NoWinEnabled_MultipleGpusPerThreadWithSingleProcMemReg_SymkLlValid) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_NOWIN_ENABLE", 1}, {"SINGLE_PROC_MEM_REG_ENABLE", 1}}));
  comm_->intraRanks = 2;
  comm_->symkState.initialized = false;
  EXPECT_TRUE(LlValid(ncclSymSendNonregRecvNonreg));
}

}  // namespace
