/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the REAL src/sym_kernels.cc; sym-kernels-index-test.cc covers the GENERATED half.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "ScopedHook.h"
#include "fakes/devcomm_fakes.h"
#include "fakes/gin_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"
#include "sym_kernels.h"

#include "fakes/sym_kernels_host_include.h"

#include SYM_KERNELS_CC_PATH

// Link seams for ncclSymkInitOnce (the other tests never call it, so --gc-sections drops these
// unless a test invokes ncclSymkInitOnce).
static std::function<ncclResult_t(struct ncclComm*, struct ncclDevCommRequirements*, struct ncclDevComm*, bool,
                                  uint32_t)>
    g_devrCommCreateInternal;

ncclResult_t ncclDevrInitOnce(struct ncclComm*) { return ncclSuccess; }

ncclResult_t ncclDevrCommCreateInternal(struct ncclComm* comm, struct ncclDevCommRequirements* reqs,
                                        struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion) {
  if (g_devrCommCreateInternal) {
    return g_devrCommCreateInternal(comm, reqs, outDevComm, isInternal, deviceCodeVersion);
  }
  return ncclInternalError;
}

bool ncclNvlsSymmetricMultimemEnabled(struct ncclComm*) { return false; }

ncclTeam_t ncclTeamRail(ncclComm_t comm) { return {comm->nRanks / 2, comm->rank / 2, 2}; }

int64_t ncclParamSymCTAs() { return -2; }

extern "C" {
int ncclLLA2ACalcSlots(int, int) { return 8; }
ncclResult_t ncclLLA2ACreateRequirement(int, int, ncclLLA2AHandle_t*, struct ncclDevResourceRequirements* req) {
  *req = {};
  return ncclSuccess;
}
ncclResult_t ncclGinInboxA2ACreateRequirement(ncclTeam_t, int, int, ncclGinInboxA2AHandle*,
                                              struct ncclDevResourceRequirements* req) {
  *req = {};
  return ncclSuccess;
}
ncclResult_t ncclGinOutboxCreateRequirement(int, int, ncclGinOutboxHandle*,
                                            struct ncclDevResourceRequirements* req) {
  *req = {};
  return ncclSuccess;
}
hipError_t hipGetDevice(int* dev) {
  *dev = 0;
  return hipSuccess;
}
hipError_t hipDeviceGetAttribute(int* val, hipDeviceAttribute_t, int) {
  *val = 104;
  return hipSuccess;
}
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void*, int, size_t) {
  *numBlocks = 4;
  return hipSuccess;
}
const char* hipGetErrorString(hipError_t) { return "hipError"; }
}

static struct {
  double lsaBw = 100.0;
  double ginBw = 50.0;
  double ginLat = 5.0;
  double smLat = 1.0;
} g_symKernelTuning;

double ncclTuningGetLsaBw(struct ncclComm*) { return g_symKernelTuning.lsaBw; }
double ncclTuningGetGinBw(struct ncclComm*) { return g_symKernelTuning.ginBw; }
double ncclTuningGetGinLat(struct ncclComm*) { return g_symKernelTuning.ginLat; }
double ncclTuningGetSmLatReduceScatterRailA2A(struct ncclComm*, bool) { return g_symKernelTuning.smLat; }
void ncclTuningGetBusMulReduceScatterRailA2A(struct ncclComm*, bool, double* a, double* b, double* c) {
  *a = 1.0;
  *b = 1.0;
  *c = 1.0;
}
int ncclTuningCalcSatBlocksReduceScatterRailA2A(struct ncclComm*, bool) { return 4; }

#include "SymTdmTestHelpers.h"

namespace {

bool KernelBitSet(ncclSymkKernelMask mask, ncclSymkKernelId id) { return (mask >> static_cast<int>(id)) & 1u; }

class SymKernelMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = 4;
    comm_->symkState.hasLsaMultimem = false;
    // Since v2.32.6 ncclSymkMask itself drops every non-Genk kernel without direct NVLink (xGMI on AMD), so a
    // fully connected comm is the baseline here, as ncclTopoPathAllDirectNVLink reports for one.
    comm_->isAllDirectNvlink = true;
    for (int i = 0; i < ncclSymkKernelCount; ++i) {
      ncclSymkKernelMaxDynamicSmem[i] = 0;
    }
  }
  void TearDown() override {
    g_devrCommCreateInternal = nullptr;
    g_symKernelTuning = {};
    ResetDevcommFakes();
    ResetNcclFakes();
  }

  std::unique_ptr<ncclComm> comm_;
};

// ---- ncclSymkMaxChunkElts: kernelMask_AR|kernelMask_RS bit test (isReduce) + eltSize/accMult arithmetic ----

struct MaxChunkEltsCase {
  std::string name;
  ncclSymkKernelId id;
  int red;
  ncclDataType_t ty;
  int poisonSmem;
  int expectedElts;
};

std::ostream& operator<<(std::ostream& os, const MaxChunkEltsCase& c) { return os << c.name; }

class SymKernelMaxChunkEltsTest : public SymKernelMicrotest,
                                  public ::testing::WithParamInterface<MaxChunkEltsCase> {};

TEST_P(SymKernelMaxChunkEltsTest, ComputesExpectedChunkElts) {
  const MaxChunkEltsCase& c = GetParam();
  int index = ncclSymkGetKernelIndex(c.id, c.red, c.ty);
  ASSERT_GE(index, 0);
  ncclSymkKernelMaxDynamicSmem[index] = c.poisonSmem;
  EXPECT_EQ(ncclSymkMaxChunkElts(comm_.get(), c.id, c.red, c.ty), c.expectedElts);
}

const std::vector<MaxChunkEltsCase>& MaxChunkEltsCases() {
  static const std::vector<MaxChunkEltsCase> kCases = {
      // AllGather is not in kernelMask_AR|kernelMask_RS: accMult stays 1 no matter how small eltSize is.
      {"AllGatherLL_f8e4m3_NonReduceAccMultOne", ncclSymkKernelId_AllGather_LL, ncclDevSum, ncclFloat8e4m3, 100, 100},
      {"AllGatherST_f32_NonReduceEltSizeFour", ncclSymkKernelId_AllGather_ST, ncclDevSum, ncclFloat32, 400, 100},
      // AllReduce is in kernelMask_AR; f32's eltSize==4 pins the "< 4", not "<= 4", accMult boundary.
      {"AllReduceAGxLLR_f32_EltSizeFourBoundaryAccMultOne", ncclSymkKernelId_AllReduce_AGxLL_R, ncclDevSum,
       ncclFloat32, 800, 200},
      {"AllReduceAGxLLR_f16_EltSizeTwoAccMultTwo", ncclSymkKernelId_AllReduce_AGxLL_R, ncclDevSum, ncclFloat16, 800,
       200},
      {"AllReduceRSxLDAGxST_f8e4m3_EltSizeOneAccMultTwo", ncclSymkKernelId_AllReduce_RSxLD_AGxST, ncclDevSum,
       ncclFloat8e4m3, 600, 300},
      // ReduceScatter is in kernelMask_RS, not kernelMask_AR; the bf16 case below pins the OR.
      {"ReduceScatterLL_f32_EltSizeFourBoundaryAccMultOne", ncclSymkKernelId_ReduceScatter_LL, ncclDevSum,
       ncclFloat32, 400, 100},
      {"ReduceScatterLD_bf16_EltSizeTwoAccMultTwo", ncclSymkKernelId_ReduceScatter_LD, ncclDevSumPostDiv,
       ncclBfloat16, 800, 200},
  };
  return kCases;
}

INSTANTIATE_TEST_SUITE_P(SymAllChunkEltsCases, SymKernelMaxChunkEltsTest, ::testing::ValuesIn(MaxChunkEltsCases()),
                         [](const ::testing::TestParamInfo<MaxChunkEltsCase>& info) { return info.param.name; });

TEST_F(SymKernelMicrotest, MaxChunkElts_UnhandledCombination_ReturnsZeroRegardlessOfSmem) {
  ncclSymkKernelMaxDynamicSmem[0] = 12345;  // must be irrelevant: kernelIndex<0 short-circuits before it is read
  EXPECT_EQ(ncclSymkMaxChunkElts(comm_.get(), ncclSymkKernelId_AllReduce_AGxLL_R, ncclDevSumPostDiv, ncclFloat32), 0);
}

// ---- ncclSymkMask: kmask assembly (2GB/64GB thresholds, Tma gating, Gin gating; hasLsaMultimem false throughout) ----

// Factory lambdas (see ForceLegacyCudaRegister/ReuseSysmemHandlesOn): every other param keeps its default.
// SymTmaEnable is in SymTdmTestHelpers.h.
std::function<int64_t(const char*, int64_t)> SymGinKernelsEnable(int64_t value) {
  return [value](const char* env, int64_t deftVal) -> int64_t {
    return std::string(env) == "SYM_GIN_KERNELS_ENABLE" ? value : deftVal;
  };
}

class SymKernelMaskTest : public SymKernelMicrotest {
 protected:
  static constexpr ncclDataType_t kTy = ncclFloat32;

  // NCCL 2.32's ncclSymkTmaAvailable also requires enough opt-in shared memory for 16 warps of TMA
  // scratch. Report exactly that, so the TMA cases below are still gated only by compute capability,
  // SYM_TMA_ENABLE and alignment.
  void SetUp() override {
    SymKernelMicrotest::SetUp();
    comm_->maxSharedMemOptin = ncclTmaShmemScratchWarpSize() * 16;
  }

  // AllReduce's nBusBytes multiplier is 1, so nElts*4 (f32) controls the byte count exactly, cell-aligned.
  static size_t NEltsForBytes(size_t bytes) { return bytes / ncclTypeSize(kTy); }

  void MakeTmaCapableComm() { SetTdmCapableArch(comm_.get()); }
  void MakeTmaIncapableComm() { SetSymkArch(comm_.get(), "gfx950", 95, /*warpSize=*/64); }
};

TEST_F(SymKernelMaskTest, JustBelow2GB_LLKernelSurvives) {
  size_t nElts = NEltsForBytes((size_t(2) << 30) - NCCL_SYM_KERNEL_CELL_SIZE);
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, nElts);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_AGxLL_R));
}

TEST_F(SymKernelMaskTest, At2GB_LLKernelCleared) {
  size_t nElts = NEltsForBytes(size_t(2) << 30);
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, nElts);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_AGxLL_R));
}

TEST_F(SymKernelMaskTest, JustBelow2GBUnaligned_AlignUpRoundsUpToLLKernelCleared) {
  // ncclTypeSize(f32) short of 2GB, not 1024-aligned like the case above; only clears if alignUp rounds up.
  size_t nElts = NEltsForBytes((size_t(2) << 30) - ncclTypeSize(kTy));
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, nElts);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_AGxLL_R));
}

TEST_F(SymKernelMaskTest, JustBelow64GB_NonLLKernelSurvives) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(1));
  size_t nElts = NEltsForBytes(32 * (size_t(2) << 30) - NCCL_SYM_KERNEL_CELL_SIZE);
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, nElts, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
}

TEST_F(SymKernelMaskTest, At64GB_EntireMaskZeroed) {
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(1));
  size_t nElts = NEltsForBytes(32 * (size_t(2) << 30));
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, nElts, /*symAligned16B=*/true);
  EXPECT_EQ(kmask, 0u);
}

TEST_F(SymKernelMaskTest, TmaAvailable_ArchCapableAndAligned_TmaKernelSurvives) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(1));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
}

TEST_F(SymKernelMaskTest, ArchNotTmaCapable_TmaKernelCleared) {
  MakeTmaIncapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(1));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
}

TEST_F(SymKernelMaskTest, TmaParamDisabled_TmaKernelCleared) {
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(0));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
}

TEST_F(SymKernelMaskTest, NotSymAligned16B_TmaKernelCleared) {
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(1));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/false);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
}

// ---- NCCL_SYM_TMA_ENABLE left at its compile-time default (no loadParam hook): on, not forced ----

TEST_F(SymKernelMaskTest, DefaultParam_ArchCapableAndAligned_TmaKernelOfferedAlongsideOthers) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
  for (ncclSymkKernelId id : {ncclSymkKernelId_AllReduce_AGxLL_R, ncclSymkKernelId_AllReduce_RSxLD_AGxST}) {
    EXPECT_TRUE(KernelBitSet(kmask, id)) << "the default must leave the tuner a choice: " << (int)id;
  }
}

TEST_F(SymKernelMaskTest, DefaultParam_EachCollectiveOffersItsTmaKernel) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  EXPECT_TRUE(KernelBitSet(
      ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true),
      ncclSymkKernelId_AllGather_TmaST));
  EXPECT_TRUE(KernelBitSet(
      ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true),
      ncclSymkKernelId_ReduceScatter_TmaLD));
  EXPECT_TRUE(KernelBitSet(
      ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, kTy, /*nElts=*/1024, /*symAligned16B=*/true),
      ncclSymkKernelId_ReduceScatter_TmaLD));
}

// Pins the default itself. Unlike the mask cases above, this runs on builds whose SDK lacks the TDM header.
TEST_F(SymKernelMaskTest, DefaultParam_OffersButDoesNotForce) {
  EXPECT_EQ(ncclParamSymTmaEnable(), 1);
  MakeTmaCapableComm();
  EXPECT_FALSE(ncclSymkTmaForced(comm_.get()));
}

// ---- NCCL_SYM_TMA_ENABLE=2: force by leaving nothing else in the mask ----

// What force has to remove: the non-Tma AllReduce kernels that survive this fixture
// (hasLsaMultimem=false already clears the MC pair).
constexpr ncclSymkKernelId kNonTmaAllReduceKernels[] = {
    ncclSymkKernelId_AllReduce_AGxLL_R,
    ncclSymkKernelId_AllReduce_RSxLD_AGxST,
};

TEST_F(SymKernelMaskTest, TmaForced_NonTmaKernelsCleared) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(2));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
  for (ncclSymkKernelId id : kNonTmaAllReduceKernels) {
    EXPECT_FALSE(KernelBitSet(kmask, id)) << "force left a non-Tma candidate for the tuner to pick: " << (int)id;
  }
}

// Kills a mutant that made 1 behave like 2, or dropped the >= 2 test.
TEST_F(SymKernelMaskTest, TmaEnabledNotForced_NonTmaKernelsStillOffered) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(1));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
  for (ncclSymkKernelId id : kNonTmaAllReduceKernels) {
    EXPECT_TRUE(KernelBitSet(kmask, id)) << "enable=1 must leave the tuner a choice: " << (int)id;
  }
}

// Force must not empty the mask when the arch already cleared the Tma bit.
TEST_F(SymKernelMaskTest, TmaForced_ArchNotCapable_NonTmaKernelsSurvive) {
  MakeTmaIncapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(2));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
  for (ncclSymkKernelId id : kNonTmaAllReduceKernels) {
    EXPECT_TRUE(KernelBitSet(kmask, id)) << "force with no Tma kernel available must not clear: " << (int)id;
  }
}

// Same guard via the alignment gate: kmask non-empty but no Tma bit, which a bare
// `kmask &= kernelMask_Tma` would zero.
TEST_F(SymKernelMaskTest, TmaForced_NotSymAligned16B_NonTmaKernelsSurvive) {
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(2));
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/false);
  EXPECT_NE(kmask, 0u);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST));
  for (ncclSymkKernelId id : kNonTmaAllReduceKernels) {
    EXPECT_TRUE(KernelBitSet(kmask, id)) << "force on a misaligned pair must not clear: " << (int)id;
  }
}

// Force is per-collective: each keeps its own Tma kernel and loses the rest.
TEST_F(SymKernelMaskTest, TmaForced_AppliesToEachCollectivesOwnTmaKernel) {
  if (!TmaReachableOnThisBuild()) GTEST_SKIP() << "SDK ships no TDM descriptor header";
  MakeTmaCapableComm();
  ScopedHook loadParam(g_loadParam, SymTmaEnable(2));

  ncclSymkKernelMask agMask =
      ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(agMask, ncclSymkKernelId_AllGather_TmaST));
  EXPECT_FALSE(KernelBitSet(agMask, ncclSymkKernelId_AllGather_ST));
  EXPECT_FALSE(KernelBitSet(agMask, ncclSymkKernelId_AllGather_LL));

  ncclSymkKernelMask rsMask =
      ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true);
  EXPECT_TRUE(KernelBitSet(rsMask, ncclSymkKernelId_ReduceScatter_TmaLD));
  EXPECT_FALSE(KernelBitSet(rsMask, ncclSymkKernelId_ReduceScatter_LD));
  EXPECT_FALSE(KernelBitSet(rsMask, ncclSymkKernelId_ReduceScatter_LL));
}

TEST_F(SymKernelMaskTest, NeedGinFalse_HasGinTrue_GinKernelClearedNonGinKernelSurvives) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t c) {
    ncclTeam_t t{};
    t.nRanks = c->nRanks;  // LSA spans the whole communicator: single-node, needGin false
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD));
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_LL));
}

TEST_F(SymKernelMaskTest, NeedGinFalse_HasGinFalse_GinKernelClearedNonGinKernelSurvives) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t c) {
    ncclTeam_t t{};
    t.nRanks = c->nRanks;
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(0));
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD));
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_LL));
}

TEST_F(SymKernelMaskTest, NeedGinTrue_HasGinTrue_GinKernelSurvivesNonGinKernelCleared) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 2;  // LSA spans fewer ranks than the communicator: multi-node, needGin true
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD));
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_LL));
}

// The GIN RS kernels narrow the per-node partial to T before the avg scale (AICOMRCCL-4021), so f16/fp8 avg must
// not reach them. Multimem on and compCap 100 make both LsaLD and LsaLDMC eligible for every type checked, so each
// LsaLDMC assertion depends on the avg rule rather than on the LDMC gate. Sum, wide types and AllGather keep them.
TEST_F(SymKernelMaskTest, GinReduceScatterAvgNarrowTypes_RailKernelsCleared) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 2;
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));
  comm_->symkState.hasLsaMultimem = true;
  comm_->compCap = 100;
  for (ncclDataType_t ty : {ncclFloat16, ncclFloat8e4m3, ncclFloat8e5m2}) {
    ncclSymkKernelMask avg = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, ty, 1024);
    EXPECT_FALSE(KernelBitSet(avg, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD)) << ty;
    EXPECT_FALSE(KernelBitSet(avg, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC)) << ty;
    ncclSymkKernelMask sum = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, ty, 1024);
    EXPECT_TRUE(KernelBitSet(sum, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD)) << ty;
    EXPECT_TRUE(KernelBitSet(sum, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC)) << ty;
  }
  for (ncclDataType_t ty : {ncclFloat32, ncclBfloat16}) {
    ncclSymkKernelMask avg = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, ty, 1024);
    EXPECT_TRUE(KernelBitSet(avg, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD)) << ty;
    EXPECT_TRUE(KernelBitSet(avg, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC)) << ty;
  }
  ncclSymkKernelMask ag = ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, ncclFloat16, 1024);
  EXPECT_TRUE(KernelBitSet(ag, ncclSymkKernelId_AllGather_RailRing_LsaST));
}

// With one rank per LSA team the GIN RS kernel posts its input directly and accumulates in AccT, so nothing is
// narrowed to T and f16/fp8 avg keeps the rail kernel.
TEST_F(SymKernelMaskTest, GinReduceScatterAvgNarrowTypes_OneRankLsaTeamKeepsRailKernel) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 1;  // one GPU per node: four LSA teams of one rank
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));
  for (ncclDataType_t ty : {ncclFloat16, ncclFloat8e4m3, ncclFloat8e5m2}) {
    ncclSymkKernelMask avg = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, ty, 1024);
    EXPECT_TRUE(KernelBitSet(avg, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD)) << ty;
  }
}

TEST_F(SymKernelMaskTest, NeedGinTrue_HasGinFalse_EverythingCleared) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 2;
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(0));
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_EQ(kmask, 0u);
}

// A window left without GIN segments must not keep the rail kernels: their put
// would read a null segment table. The default argument still keeps them.
TEST_F(SymKernelMaskTest, NeedGinTrue_UnregisteredGinWindow_EverythingCleared) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 2;
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));
  ncclSymkKernelMask blocked =
      ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true,
                   /*ginWindowsUnregistered=*/true);
  EXPECT_EQ(blocked, 0u);
  ncclSymkKernelMask kept =
      ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, kTy, /*nElts=*/1024, /*symAligned16B=*/true,
                   /*ginWindowsUnregistered=*/false);
  EXPECT_TRUE(KernelBitSet(kept, ncclSymkKernelId_AllGather_RailRing_LsaST));
}

// Init marks the GIN backend unsupported (Anvil SDMA): the same empty mask as SYM_GIN_KERNELS_ENABLE=0.
TEST_F(SymKernelMaskTest, NeedGinTrue_GinBackendUnsupported_EverythingCleared) {
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 2;
    return t;
  });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));
  comm_->symkState.ginBackendUnsupported = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_EQ(kmask, 0u);
}

TEST_F(SymKernelMicrotest, GinBackendUnsupported_OnlyForAnvilSdma) {
  for (ncclGinType_t type : {NCCL_GIN_TYPE_ANVIL_SDMA, NCCL_GIN_TYPE_PROXY, NCCL_GIN_TYPE_NONE}) {
    ScopedHook railed(g_railedGinType, [type](ncclComm*) { return type; });
    EXPECT_EQ(ncclSymkGinBackendUnsupported(comm_.get()), type == NCCL_GIN_TYPE_ANVIL_SDMA) << "ginType " << type;
    EXPECT_EQ(railed.calls, 1);
  }
}

TEST_F(SymKernelMaskTest, HasLsaMultimemTrue_STMCKernelSurvives) {
  comm_->symkState.hasLsaMultimem = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_AGxLLMC_R));
}

TEST_F(SymKernelMaskTest, HasLsaMultimemFalse_STMCKernelCleared) {
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_AGxLLMC_R));
}

TEST_F(SymKernelMaskTest, HasLDMC_ValidRedAndType_Survives) {
  comm_->symkState.hasLsaMultimem = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat16, /*nElts=*/1024);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
}

// hasLDMC accepts MinMax for f16, but since v2.32.6 ncclSymkMask also applies the reduction support set: the
// non-Genk kernels implement only Sum (and PostDiv for ReduceScatter), and the Genk kernels that take MinMax
// are not built on AMD, so the whole mask goes.
TEST_F(SymKernelMaskTest, HasLDMC_F16Type_MinMaxRed_ClearedByReduceSupport) {
  comm_->symkState.hasLsaMultimem = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevMinMax, ncclFloat16, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
  EXPECT_EQ(kmask & ~ncclGenkKernelMask(), 0u);
}

TEST_F(SymKernelMaskTest, HasLDMC_UnsupportedRed_Cleared) {
  comm_->symkState.hasLsaMultimem = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevProd, ncclFloat16, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
}

TEST_F(SymKernelMaskTest, HasLDMC_F8Type_CompCapBelowBoundary_Cleared) {
  comm_->symkState.hasLsaMultimem = true;
  comm_->compCap = 99;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat8e4m3, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
}

TEST_F(SymKernelMaskTest, HasLDMC_F8Type_CompCapAtBoundary_Survives) {
  comm_->symkState.hasLsaMultimem = true;
  comm_->compCap = 100;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat8e4m3, /*nElts=*/1024);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
}

TEST_F(SymKernelMaskTest, HasLDMC_F32Type_ValidRed_Survives) {
  comm_->symkState.hasLsaMultimem = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat32, /*nElts=*/1024);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
}

// f32/f64 do not accept ncclDevMinMax, unlike the int/f16/bf16 and f8 cases above.
TEST_F(SymKernelMaskTest, HasLDMC_F32Type_MinMaxRed_Cleared) {
  comm_->symkState.hasLsaMultimem = true;
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevMinMax, ncclFloat32, /*nElts=*/1024);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC));
}

// ncclDevSumPostDiv (avg) is a real shipping combination (generate.py emits ReduceScatter-avg kernels)
// but was otherwise untested through hasLDMC; one case per type group, reusing the f8 compCap gate.
// Probed on ReduceScatter: since v2.32.6 the mask drops AllReduce kernels for PostDiv, which only
// ReduceScatter implements.
struct HasLDMCPostDivCase {
  std::string name;
  ncclDataType_t ty;
  int compCap;
  bool expectLDMC;
};

std::ostream& operator<<(std::ostream& os, const HasLDMCPostDivCase& c) { return os << c.name; }

class SymKernelHasLDMCPostDivTest : public SymKernelMicrotest,
                                    public ::testing::WithParamInterface<HasLDMCPostDivCase> {};

TEST_P(SymKernelHasLDMCPostDivTest, MatchesExpectedLDMCBit) {
  const HasLDMCPostDivCase& c = GetParam();
  comm_->symkState.hasLsaMultimem = true;
  comm_->compCap = c.compCap;
  ncclSymkKernelMask kmask =
      ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, c.ty, /*nElts=*/1024);
  EXPECT_EQ(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_LDMC), c.expectLDMC);
}

const std::vector<HasLDMCPostDivCase>& HasLDMCPostDivCases() {
  static const std::vector<HasLDMCPostDivCase> kCases = {
      {"IntF16Bf16Group_Survives", ncclFloat16, /*compCap=*/0, true},
      {"F8Group_CompCapAtBoundary_Survives", ncclFloat8e4m3, /*compCap=*/100, true},
      {"F8Group_CompCapBelowBoundary_Cleared", ncclFloat8e4m3, /*compCap=*/99, false},
      {"FloatDoubleGroup_Survives", ncclFloat32, /*compCap=*/0, true},
  };
  return kCases;
}

INSTANTIATE_TEST_SUITE_P(SymHasLDMCPostDivCases, SymKernelHasLDMCPostDivTest,
                         ::testing::ValuesIn(HasLDMCPostDivCases()),
                         [](const ::testing::TestParamInfo<HasLDMCPostDivCase>& info) { return info.param.name; });

TEST_F(SymKernelMaskTest, AllGather_AGKernelSurvives) {
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllGather_ST));
}

// ---- Hierarchical AllGather: packages found in peerInfo, and the mask gate ----

TEST_F(SymKernelMicrotest, HierLimits_UnsetEnvKeepsEachKernelsCap) {
  EXPECT_EQ(ncclSymkHierCtas(), 0);
  EXPECT_EQ(ncclSymkHierChunkBytes(), size_t(0));
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllGather_HierLsaST), ncclSymkAgHierMaxBlocks);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllGather_HierLsaTmaST), ncclSymkAgHierTmaMaxBlocks);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_ReduceScatter_HierLsaLDST), ncclSymkHierMaxBlocks);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllReduce_Hier2LsaLDST), ncclSymkHierMaxBlocks);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllReduce_Hier3LsaLDST), ncclSymkHierMaxBlocks);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllGather_ST), 0);
  EXPECT_EQ(ncclSymkHierRows(), ncclSymkHierMaxBlocks);
}

TEST_F(SymKernelMicrotest, HierLimits_EnvOverridesAndClamps) {
  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", 40}, {"SYM_HIER_CHUNK_BYTES", 64 << 10}});
  EXPECT_EQ(ncclSymkHierCtas(), 40);
  EXPECT_EQ(ncclSymkHierChunkBytes(), size_t(64 << 10));
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllGather_HierLsaST), 40);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllGather_HierLsaTmaST), 40);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllReduce_Hier2LsaLDST), 40);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllReduce_Hier3LsaLDST), 40);
  EXPECT_EQ(ncclSymkHierRows(), 40);

  // The TDM AllGather never exceeds its own cap.
  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", 128}});
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_AllGather_HierLsaTmaST), ncclSymkAgHierTmaMaxBlocks);
  EXPECT_EQ(ncclSymkHierMaxBlocksLimit(ncclSymkKernelId_ReduceScatter_HierLsaLDST), 128);

  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", 10000}, {"SYM_HIER_CHUNK_BYTES", int64_t(1) << 40}});
  EXPECT_EQ(ncclSymkHierCtas(), MAXCHANNELS);
  EXPECT_EQ(ncclSymkHierChunkBytes(), size_t(1) << 30);

  g_loadParam = ParamOverride({{"SYM_HIER_CTAS", -1}, {"SYM_HIER_CHUNK_BYTES", -1}});
  EXPECT_EQ(ncclSymkHierCtas(), 0);
  EXPECT_EQ(ncclSymkHierChunkBytes(), size_t(0));
}

// A package is a run of consecutive ranks on one physical device, and every package must be the same size.
TEST_F(SymKernelMicrotest, HierScaleInSize_EqualRunsOfConsecutiveRanksPerDevice) {
  struct {
    const char* layout;
    std::vector<int> devices;  // physical device of each rank
    int scaleIn;
  } const cases[] = {
      {"two devices, two ranks each", {0, 0, 1, 1}, 2},
      {"interleaved", {0, 1, 0, 1}, 0},
      {"uneven", {0, 0, 1, 1, 1, 1}, 0},
      {"single device", {0, 0, 0, 0}, 0},
  };
  for (const auto& c : cases) {
    std::vector<ncclPeerInfo> peers(c.devices.size());
    for (size_t r = 0; r < peers.size(); ++r) {
      peers[r].hostHash = 1;
      // Partitions of one device differ only in the low 4 bits of the bus ID.
      peers[r].busId = (int64_t(c.devices[r] + 1) << 8) | int64_t(r % 16);
    }
    comm_->nRanks = int(peers.size());
    comm_->peerInfo = peers.data();
    EXPECT_EQ(computeHierScaleInSize(comm_.get()), c.scaleIn) << c.layout;
  }
  comm_->peerInfo = nullptr;
}

TEST_F(SymKernelMicrotest, HierNodeSize_EqualRunsOfConsecutiveRanksPerHost) {
  struct {
    const char* layout;
    std::vector<int> hosts;  // host of each rank
    int scaleIn;
    int nodeSize;
  } const cases[] = {
      {"two hosts, four ranks each", {0, 0, 0, 0, 1, 1, 1, 1}, 2, 4},
      {"four hosts, two ranks each", {0, 0, 1, 1, 2, 2, 3, 3}, 2, 2},
      {"one package per host", {0, 0, 1, 1}, 2, 2},
      {"single host", {0, 0, 0, 0}, 2, 4},
      {"interleaved", {0, 1, 0, 1}, 2, 0},
      {"uneven", {0, 0, 0, 0, 1, 1}, 2, 0},
      {"host splits a package", {0, 0, 0, 1, 1, 1}, 2, 0},
      {"no packages", {0, 0, 1, 1}, 0, 0},
  };
  for (const auto& c : cases) {
    std::vector<ncclPeerInfo> peers(c.hosts.size());
    for (size_t r = 0; r < peers.size(); ++r) peers[r].hostHash = uint64_t(c.hosts[r]) + 1;
    comm_->nRanks = int(peers.size());
    comm_->peerInfo = peers.data();
    EXPECT_EQ(computeHierNodeSize(comm_.get(), c.scaleIn), c.nodeSize) << c.layout;
  }
  comm_->peerInfo = nullptr;
  EXPECT_EQ(computeHierNodeSize(comm_.get(), 2), 0) << "no peer info";
}

TEST_F(SymKernelMicrotest, HierFlags_ThreeLevelLayoutDisjointWithinTheRow) {
  for (int nNodeGroups = 1; nNodeGroups <= 8; nNodeGroups++) {
    for (int nNodes = 1; nNodes <= 16; nNodes++) {
      int const nGroups = nNodeGroups * nNodes;
      ncclSymkHierThreeLevelFlagLayout const l = ncclSymkHierThreeLevelFlags(nGroups, nNodeGroups);
      int const nodePeers = nNodeGroups - 1, railPeers = nNodes - 1;
      struct {
        int first, n;
      } const runs[] = {{l.nodeReady, nodePeers},  {l.nodeCredit, nodePeers},  {l.railReady, railPeers},
                        {l.railCredit, railPeers}, {l.railAgReady, railPeers}, {l.nodeAgOwn, nodePeers},
                        {l.nodeAgRail, railPeers > 0 ? nodePeers : 0}};
      std::vector<int> owner(l.end, -1);
      for (int i = 0; i < int(std::size(runs)); i++) {
        for (int f = runs[i].first; f < runs[i].first + runs[i].n; f++) {
          ASSERT_GE(f, 0);
          ASSERT_LT(f, l.end);
          EXPECT_NE(f, nGroups - 1) << "run " << i << " covers the round count, " << nNodes << "x" << nNodeGroups;
          EXPECT_EQ(owner[f], -1) << "runs " << owner[f] << " and " << i << " share flag " << f;
          owner[f] = i;
        }
      }
      EXPECT_LE(l.end, ncclSymkHierFlagsPerBlock(nGroups)) << nNodes << "x" << nNodeGroups;
    }
  }
}

TEST_F(SymKernelMicrotest, HierOwner_IsOurCounterpartOnTheGivenNodeAndPackage) {
  for (int P : {1, 2, 4}) {
    for (int nPkgs : {1, 2, 4}) {
      for (int nNodes : {1, 2, 4, 8}) {
        int const nodeSize = P * nPkgs;
        for (int rank = 0; rank < nNodes * nodeSize; rank++) {
          int const p = rank % P;
          // The kernel's teams for this rank: rail = OuterFactor(lsa, nodeSize), nodeX = packages of our node.
          ncclTeam const rail{nNodes, rank / nodeSize, nodeSize};
          ncclTeam const nodeX{nPkgs, rank % nodeSize / P, P};
          for (int n = 0; n < nNodes; n++) {
            for (int q = 0; q < nPkgs; q++) {
              EXPECT_EQ(ncclSymkHierOwner(rank, rail, nodeX, n, q), n * nodeSize + q * P + p)
                << "rank " << rank << ", " << nNodes << "x" << nPkgs << "x" << P;
            }
          }
        }
      }
    }
  }
}

TEST_F(SymKernelMicrotest, HierSlots_ThreeLevelSlotsFillTheRoundOnce) {
  for (int nNodeGroups = 1; nNodeGroups <= 8; nNodeGroups++) {
    for (int nNodes = 1; nNodes <= 16; nNodes++) {
      int const nGroups = nNodeGroups * nNodes;
      int const nodePeers = nNodeGroups - 1, railPeers = nNodes - 1;
      std::vector<int> slots;
      for (int s = 0; s < nodePeers; s++) {
        for (int n = 0; n < nNodes; n++) slots.push_back(ncclSymkHierNodeSlot(nNodes, s, n));
      }
      for (int s = 0; s < railPeers; s++) slots.push_back(ncclSymkHierRailSlot(nNodes, nodePeers, s));
      std::sort(slots.begin(), slots.end());
      std::vector<int> all(nGroups - 1);
      std::iota(all.begin(), all.end(), 0);
      EXPECT_EQ(slots, all) << nNodes << "x" << nNodeGroups;
    }
  }
}

TEST_F(SymKernelMicrotest, HierWarpCounts_EveryRoleGetsAWarpAndTheRestRoleTheRemainder) {
  int const weights[][3] = {{0, 0, 0}, {1, 1, 1}, {1, 100, 1}, {100, 1, 1}, {1, 1, 100}, {5, 3, 2}};
  for (auto const& weight : weights) {
    for (int nWarps = 3; nWarps <= 32; nWarps++) {
      int count[3];
      ncclSymkHierWarpCounts(nWarps, 3, weight, /*rest=*/1, count);
      EXPECT_GE(count[0], 1);
      EXPECT_GE(count[1], 1);
      EXPECT_GE(count[2], 1);
      EXPECT_EQ(count[0] + count[1] + count[2], nWarps);
    }
  }
  int const weight[] = {1, 3};
  int count[2];
  ncclSymkHierWarpCounts(16, 2, weight, /*rest=*/1, count);
  EXPECT_EQ(count[0], 4);
  EXPECT_EQ(count[1], 12);
}

TEST_F(SymKernelMaskTest, HierKernels_OnlyOnGfx1250PartitionModeWithTwoOrMorePackages) {
  struct {
    const char* name;
    bool gfx1250;
    bool hasMloPart;
    int scaleIn;  // ranks per package, of the fixture's 4-rank LSA team
    bool offered;
  } const cases[] = {
      {"two packages", true, true, 2, true},  {"not partition mode", true, false, 2, false},
      {"not gfx1250", false, true, 2, false}, {"no packages", true, true, 0, false},
      {"one package", true, true, 4, false},  {"packages do not divide the team", true, true, 3, false},
  };
  for (const auto& c : cases) {
    if (c.gfx1250) {
      SetTdmCapableArch(comm_.get());
    } else {
      SetSymkArch(comm_.get(), "gfx950", 95, /*warpSize=*/64);
    }
    comm_->hasMloPart = c.hasMloPart;
    comm_->symkState.kcomm.hierScaleInSize = c.scaleIn;
    ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllGather, ncclDevSum, kTy, /*nElts=*/1024);
    EXPECT_EQ(KernelBitSet(kmask, ncclSymkKernelId_AllGather_HierLsaST), c.offered) << c.name;
    EXPECT_EQ(KernelBitSet(kmask, ncclSymkKernelId_AllGather_HierLsaTmaST), c.offered && TmaReachableOnThisBuild())
        << c.name;
    EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_AllGather_ST)) << c.name;
    // The hierarchical ReduceScatter and AllReduce have the same gate; AllReduce is fp32/bf16 sum only.
    ncclSymkKernelMask rsSum = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, /*nElts=*/1024);
    EXPECT_EQ(KernelBitSet(rsSum, ncclSymkKernelId_ReduceScatter_HierLsaLDST), c.offered) << c.name;
    ncclSymkKernelMask rsAvg = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, kTy, /*nElts=*/1024);
    EXPECT_FALSE(KernelBitSet(rsAvg, ncclSymkKernelId_ReduceScatter_HierLsaLDST)) << c.name;
    ncclSymkKernelMask arSum = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024);
    EXPECT_EQ(KernelBitSet(arSum, ncclSymkKernelId_AllReduce_Hier2LsaLDST), c.offered) << c.name;
    ncclSymkKernelMask arF16 = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat16, /*nElts=*/1024);
    EXPECT_FALSE(KernelBitSet(arF16, ncclSymkKernelId_AllReduce_Hier2LsaLDST)) << c.name;
  }
}

// Blocks step up at 16 and 64 MiB of bus bytes. The chunk drops to the small one below 512 KiB per block, and never
// exceeds what the slots were sized for.
TEST_F(SymKernelMicrotest, HierLaunch_BlocksAndChunkSize) {
  comm_->nRanks = 4;
  auto rsTuning = [&](size_t nBytes, int nBlocks) {
    struct ncclSymkHierTuning tuned;
    EXPECT_TRUE(ncclSymkHierLaunchTuning(comm_.get(), ncclSymkKernelId_ReduceScatter_HierLsaLDST, nBytes, nBlocks,
                                         &tuned));
    return tuned;
  };
  EXPECT_EQ(rsTuning((size_t(4) << 20) - 1, 1).blocks, 64);
  EXPECT_EQ(rsTuning(size_t(4) << 20, 1).blocks, 80);
  EXPECT_EQ(rsTuning((size_t(16) << 20) - 1, 1).blocks, 80);
  EXPECT_EQ(rsTuning(size_t(16) << 20, 1).blocks, ncclSymkHierMaxBlocks);

  // The chunk follows the bytes each block handles, which is nBytes with one block.
  comm_->symkState.kcomm.hierChunkSize = ncclSymkHierMaxChunkBytes;
  EXPECT_EQ(rsTuning(ncclSymkHierChunkSwitchBlockBytes - 1, 1).chunkBytes, ncclSymkHierMinChunkBytes);
  EXPECT_EQ(rsTuning(ncclSymkHierChunkSwitchBlockBytes, 1).chunkBytes, ncclSymkHierMaxChunkBytes);
  comm_->symkState.kcomm.hierChunkSize = 16 << 10;  // slots shrunk to fit many packages
  EXPECT_EQ(rsTuning(0, 1).chunkBytes, 16u << 10);

  comm_->symkState.kcomm.hierChunkSize = ncclSymkHierMaxChunkBytes;
  g_loadParam = ParamOverride({{"SYM_HIER_CHUNK_BYTES", (32 << 10) + 100}});
  EXPECT_EQ(rsTuning(ncclSymkHierChunkSwitchBlockBytes, 1).chunkBytes, 32u << 10);
  g_loadParam = ParamOverride({{"SYM_HIER_CHUNK_BYTES", 100}});
  EXPECT_EQ(rsTuning(0, 1).chunkBytes, ncclSymkHierSlotsAlign);
  g_loadParam = ParamOverride({{"SYM_HIER_CHUNK_BYTES", int64_t(1) << 30}});
  EXPECT_EQ(rsTuning(0, 1).chunkBytes, ncclSymkHierMaxChunkBytes);
}

// Every setting switches above 64 MiB. The chunk, overridden or not, never exceeds what the slots were sized for.
TEST_F(SymKernelMicrotest, HierLaunch_AllReduceSettings) {
  SetTdmCapableArch(comm_.get());
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierChunkSize = ncclSymkHierMaxChunkBytes;
  struct ncclSymkHierTuning t;
  auto arTuning = [&](size_t nBytes) {
    return ncclSymkHierLaunchTuning(comm_.get(), ncclSymkKernelId_AllReduce_Hier2LsaLDST, nBytes, /*nBlocks=*/1, &t);
  };
  ASSERT_TRUE(arTuning(size_t(64) << 20));
  EXPECT_EQ(t.blocks, 64);
  EXPECT_EQ(t.threads, 256);
  EXPECT_FALSE(t.pipeline);
  EXPECT_EQ(t.chunkBytes, 128u << 10);
  ASSERT_TRUE(arTuning((size_t(64) << 20) + 1));
  EXPECT_EQ(t.blocks, 88);
  EXPECT_EQ(t.threads, 512);
  EXPECT_TRUE(t.pipeline);
  EXPECT_EQ(t.chunkBytes, 32u << 10);

  g_loadParam = ParamOverride({{"SYM_HIER_CHUNK_BYTES", (64 << 10) + 100}, {"SYM_HIER_PIPELINE", 1}});
  ASSERT_TRUE(arTuning(1 << 20));
  EXPECT_EQ(t.chunkBytes, 64u << 10);
  EXPECT_TRUE(t.pipeline);
  g_loadParam = ParamOverride({{"SYM_HIER_CHUNK_BYTES", int64_t(1) << 30}, {"SYM_HIER_PIPELINE", 0}});
  ASSERT_TRUE(arTuning(size_t(1) << 30));
  EXPECT_EQ(t.chunkBytes, ncclSymkHierMaxChunkBytes);
  EXPECT_FALSE(t.pipeline);
  EXPECT_EQ(t.threads, 512);

  comm_->hasMloPart = false;
  EXPECT_FALSE(arTuning(1 << 20));
}

// Blocks switch above 256 MiB and the pipeline above 64 MiB. The chunk and pipeline overrides apply as for two levels.
TEST_F(SymKernelMicrotest, HierLaunch_AllReduceThreeLevelSettings) {
  SetTdmCapableArch(comm_.get());
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierChunkSize = ncclSymkHierMaxChunkBytes;
  struct ncclSymkHierTuning t;
  auto arTuning = [&](size_t nBytes) {
    return ncclSymkHierLaunchTuning(comm_.get(), ncclSymkKernelId_AllReduce_Hier3LsaLDST, nBytes, /*nBlocks=*/1, &t);
  };
  ASSERT_TRUE(arTuning(size_t(64) << 20));
  EXPECT_EQ(t.blocks, 64);
  EXPECT_EQ(t.threads, 256);
  EXPECT_FALSE(t.pipeline);
  EXPECT_EQ(t.chunkBytes, 32u << 10);
  ASSERT_TRUE(arTuning(size_t(256) << 20));
  EXPECT_EQ(t.blocks, 64);
  EXPECT_TRUE(t.pipeline);
  ASSERT_TRUE(arTuning((size_t(256) << 20) + 1));
  EXPECT_EQ(t.blocks, 88);
  EXPECT_EQ(t.threads, 256);
  EXPECT_EQ(t.chunkBytes, 32u << 10);

  g_loadParam = ParamOverride({{"SYM_HIER_CHUNK_BYTES", 64 << 10}, {"SYM_HIER_PIPELINE", 0}});
  ASSERT_TRUE(arTuning(size_t(1) << 30));
  EXPECT_EQ(t.chunkBytes, 64u << 10);
  EXPECT_FALSE(t.pipeline);

  comm_->hasMloPart = false;
  EXPECT_FALSE(arTuning(1 << 20));
}

// The three-level AllReduce also needs the comm to span whole nodes of packages.
TEST_F(SymKernelMaskTest, HierKernels_ThreeLevelAllReduceOnlyOnWholeNodes) {
  SetTdmCapableArch(comm_.get());
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;
  for (int nodeSize : {0, 4}) {
    comm_->symkState.kcomm.hierNodeSize = nodeSize;
    ncclSymkKernelMask sum = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024);
    EXPECT_TRUE(KernelBitSet(sum, ncclSymkKernelId_AllReduce_Hier2LsaLDST)) << "node size " << nodeSize;
    EXPECT_EQ(KernelBitSet(sum, ncclSymkKernelId_AllReduce_Hier3LsaLDST), nodeSize > 0) << "node size " << nodeSize;
    ncclSymkKernelMask f16 = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat16, /*nElts=*/1024);
    EXPECT_FALSE(KernelBitSet(f16, ncclSymkKernelId_AllReduce_Hier3LsaLDST)) << "node size " << nodeSize;
  }
}

// The mask drops the hierarchical kernels across LSA teams, so the groups that open their window must be 0 too.
TEST_F(SymKernelMaskTest, HierGroups_LsaTeamSmallerThanTheComm_NoGroups) {
  SetTdmCapableArch(comm_.get());
  comm_->hasMloPart = true;
  comm_->symkState.kcomm.hierScaleInSize = 2;
  ScopedHook teamLsa(g_ncclTeamLsa, [](ncclComm_t) {
    ncclTeam_t t{};
    t.nRanks = 4;
    return t;
  });
  EXPECT_EQ(ncclSymkHierGroups(comm_.get()), 2);
  comm_->nRanks = 8;
  EXPECT_EQ(ncclSymkHierGroups(comm_.get()), 0);
}

TEST_F(SymKernelMaskTest, UnsupportedCollective_EntireMaskZeroed) {
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncGather, ncclDevSum, kTy, /*nElts=*/1024);
  EXPECT_EQ(kmask, 0u);
}

// Broadcast and Reduce have only Genk kernels (v2.32.6), which NCCL_SYM_GENK_ENABLE leaves off and AMD never builds.
TEST_F(SymKernelMaskTest, GenkOnlyCollectives_GenkDisabled_EntireMaskZeroed) {
  EXPECT_EQ(ncclParamSymGenkEnable(), 0);
  EXPECT_EQ(ncclSymkMask(comm_.get(), ncclFuncBroadcast, ncclDevSum, kTy, /*nElts=*/1024), 0u);
  EXPECT_EQ(ncclSymkMask(comm_.get(), ncclFuncReduce, ncclDevSum, kTy, /*nElts=*/1024), 0u);
}

// RCCL never defines SYM_GENK (NCCL_BUILD_SYM_GENK, v2.32.6), so NCCL_SYM_GENK_ENABLE=1 is only a request: the
// stub reports 0, which keeps the tuner's legacy-kernel re-check (tuning.cc) running for users who set it.
TEST_F(SymKernelMicrotest, SymGenkEnable_RequestedWithoutSymGenkBuild_ReportsDisabled) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_GENK_ENABLE", 1}}));
  EXPECT_EQ(ncclParamSymGenkEnable(), 0);
}

// The one-time warning is spent by whichever test reads the param first, so check it in a re-executed child.
TEST_F(SymKernelMicrotest, SymGenkEnable_RequestedWithoutSymGenkBuild_WarnsOnce) {
  ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_GENK_ENABLE", 1}}));
  const std::string style = ::testing::GTEST_FLAG(death_test_style);
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        int attn = 0;
        g_ncclDebugLog = [&attn](ncclDebugLogLevel level, unsigned long, const char*, int, const char* msg) {
          if (level == NCCL_LOG_ATTN && std::strstr(msg, "NCCL_SYM_GENK_ENABLE is set") != nullptr) attn++;
        };
        bool const disabled = ncclParamSymGenkEnable() == 0 && ncclParamSymGenkEnable() == 0;
        _exit(disabled && attn == 1 ? 42 : 1);
      },
      ::testing::ExitedWithCode(42), "");
  ::testing::GTEST_FLAG(death_test_style) = style;
}

// The direct-NVLink (xGMI) gate moved from ncclSymkAvailable into the mask in v2.32.6; only Genk may survive it.
TEST_F(SymKernelMaskTest, NotAllDirectNvlink_EveryNonGenkKernelCleared) {
  comm_->symmetricSupport = true;
  ASSERT_TRUE(ncclSymkAvailable(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024));
  comm_->isAllDirectNvlink = false;
  for (ncclFunc_t coll : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter}) {
    EXPECT_EQ(ncclSymkMask(comm_.get(), coll, ncclDevSum, kTy, /*nElts=*/1024) & ~ncclGenkKernelMask(), 0u) << coll;
  }
  EXPECT_FALSE(ncclSymkAvailable(comm_.get(), ncclFuncAllReduce, ncclDevSum, kTy, /*nElts=*/1024));
}

TEST_F(SymKernelMaskTest, ReduceScatterNRanksMultiplier_JustBelowPerRank2GB_LLKernelSurvives) {
  size_t nElts = NEltsForBytes((size_t(2) << 30) / comm_->nRanks - NCCL_SYM_KERNEL_CELL_SIZE);
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, nElts);
  EXPECT_TRUE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_LL));
}

TEST_F(SymKernelMaskTest, ReduceScatterNRanksMultiplier_AtPerRank2GB_LLKernelCleared) {
  size_t nElts = NEltsForBytes((size_t(2) << 30) / comm_->nRanks);
  ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncReduceScatter, ncclDevSum, kTy, nElts);
  EXPECT_FALSE(KernelBitSet(kmask, ncclSymkKernelId_ReduceScatter_LL));
}

// rcclSymkKernelIdIsTma drives the SymTDM label, rcclSymkKernelIdIsLL the LL protocol label; the names are the oracle.
TEST_F(SymKernelMicrotest, KernelIdIsTma_OnlyTheTdmKernels) {
  for (int id = 0; id < ncclSymkKernelId_Count; id++) {
    const char* name = ncclSymkKernelIdToString(id);
    EXPECT_EQ(std::strstr(name, "Tma") != nullptr, rcclSymkKernelIdIsTma(id)) << name;
  }
  EXPECT_FALSE(rcclSymkKernelIdIsTma(-1));
  EXPECT_FALSE(rcclSymkKernelIdIsTma(ncclSymkKernelId_Count));
}

TEST_F(SymKernelMicrotest, KernelIdIsLL_OnlyTheLLKernels) {
  for (int id = 0; id < ncclSymkKernelId_Count; id++) {
    const char* name = ncclSymkKernelIdToString(id);
    EXPECT_EQ(std::strstr(name, "LL") != nullptr, rcclSymkKernelIdIsLL(id)) << name;
  }
  EXPECT_FALSE(rcclSymkKernelIdIsLL(-1));
  EXPECT_FALSE(rcclSymkKernelIdIsLL(ncclSymkKernelId_Count));
}

// ---- ncclSymkAvailable/ncclSymkImplemented: the (coll,red,ty) support set independent of the generated switch ----

// Dropping "&& ty != ncclFloat64" here would wrongly implement this pair for the non-Genk kernels.
// Since v2.32.6 ncclSymkImplemented is the union with the Genk kernels, which take any type for Sum, so the f64
// gate lives in ncclSymkOtherReduceImplemented and is enforced by ncclSymkMask.
TEST_F(SymKernelMicrotest, SymkOtherReduceImplemented_AllReduceFloat64_NotImplemented) {
  EXPECT_FALSE(ncclSymkOtherReduceImplemented(ncclDevSum, ncclFloat64, ncclFuncAllReduce));
  EXPECT_TRUE(ncclSymkOtherReduceImplemented(ncclDevSum, ncclFloat32, ncclFuncAllReduce));
  EXPECT_TRUE(ncclSymkImplemented(ncclFuncAllReduce, ncclDevSum, ncclFloat64)) << "Genk covers Sum on any type";
  EXPECT_EQ(ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat64, /*nElts=*/1024) &
                ~ncclGenkKernelMask(),
            0u);
}

TEST_F(SymKernelMicrotest, SymkAvailable_AllReduceFloat64_NotAvailable) {
  comm_->symmetricSupport = true;  // otherwise the first guard answers before f64 is considered
  ASSERT_TRUE(ncclSymkAvailable(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat32, /*nElts=*/1024));
  EXPECT_FALSE(ncclSymkAvailable(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat64, /*nElts=*/1024));
}

// An all-direct-link comm without symmetric memory is not offered the symmetric kernels.
TEST_F(SymKernelMicrotest, SymkAvailable_NoSymmetricSupport_NotAvailable) {
  comm_->isAllDirectNvlink = true;
  comm_->symmetricSupport = 0;
  EXPECT_FALSE(ncclSymkAvailable(comm_.get(), ncclFuncAllGather, ncclDevSum, ncclFloat32, /*nElts=*/1024));
}

// The same comm with symmetric support is offered them, so the flag alone makes the difference.
TEST_F(SymKernelMicrotest, SymkAvailable_SymmetricSupport_Available) {
  comm_->isAllDirectNvlink = true;
  comm_->symmetricSupport = 1;
  EXPECT_TRUE(ncclSymkAvailable(comm_.get(), ncclFuncAllGather, ncclDevSum, ncclFloat32, /*nElts=*/1024));
}

// NCCL v2.32.6 (GitHub #2447): generate.py emits avg (SumPostDiv) kernels only for ReduceScatter. Offering symk for
// AllReduce avg leaves ncclSymkGetKernelIndex() at -1, and the launch failed with an unhandled HIP/CUDA error.
// Every non-Genk kernel the mask keeps for a (red,ty) must have a generated kernel to launch.
TEST_F(SymKernelMicrotest, SymkAvailable_AllReduceAvg_NotAvailable) {
  comm_->symmetricSupport = true;
  for (ncclDataType_t ty : {ncclFloat32, ncclFloat16, ncclBfloat16, ncclFloat8e4m3, ncclFloat8e5m2}) {
    // In-test control: the fixture does offer symk for AllReduce sum and ReduceScatter avg.
    ASSERT_TRUE(ncclSymkAvailable(comm_.get(), ncclFuncAllReduce, ncclDevSum, ty, /*nElts=*/1024)) << ty;
    ASSERT_TRUE(ncclSymkAvailable(comm_.get(), ncclFuncReduceScatter, ncclDevSumPostDiv, ty, /*nElts=*/1024)) << ty;

    EXPECT_FALSE(ncclSymkAvailable(comm_.get(), ncclFuncAllReduce, ncclDevSumPostDiv, ty, /*nElts=*/1024)) << ty;
    ncclSymkKernelMask kmask = ncclSymkMask(comm_.get(), ncclFuncAllReduce, ncclDevSumPostDiv, ty, /*nElts=*/1024);
    for (int id = 0; id < ncclSymkKernelId_Count; id++) {
      if (!KernelBitSet(kmask, (ncclSymkKernelId)id) || KernelBitSet(ncclGenkKernelMask(), (ncclSymkKernelId)id)) {
        continue;
      }
      EXPECT_GE(ncclSymkGetKernelIndex((ncclSymkKernelId)id, ncclDevSumPostDiv, ty), 0)
          << ncclSymkKernelIdToString(id) << " offered for AllReduce avg, ty " << ty;
    }
  }
}

// HIP builds no AlltoAll_LL kernel (it is inline PTX), so the symmetric path must never be offered for AlltoAll, even
// once init has provisioned scratch and the mask would keep the kernel.
TEST_F(SymKernelMicrotest, SymkImplemented_AlltoAll_NotImplementedOnHip) {
  comm_->symmetricSupport = true;
  comm_->symkState.initialized = true;
  comm_->symkState.alltoAllLLProvisionBytes = 1 << 20;
  ASSERT_TRUE(KernelBitSet(ncclSymkMask(comm_.get(), ncclFuncAlltoAll, /*red=*/0, ncclUint8, /*nElts=*/1024),
                           ncclSymkKernelId_AlltoAll_LL));
  EXPECT_FALSE(ncclSymkImplemented(ncclFuncAlltoAll, /*red=*/0, ncclUint8));
  EXPECT_FALSE(ncclSymkAvailable(comm_.get(), ncclFuncAlltoAll, /*red=*/0, ncclUint8, /*nElts=*/1024));
}

// Forcing AlltoAll_LL (NCCL_SYM_KERNEL or a tuner) must not make init provision scratch or GIN for a kernel HIP
// never builds, but the force must still be reported so enqueue rejects the AlltoAll instead of silently falling back.
TEST_F(SymKernelMicrotest, AlltoAllLLForced_ForcedOnHip_ProvisionsNothing) {
  const int tuningFunc = ncclTuningFuncIndex(ncclFuncAlltoAll);
  comm_->tuningContext.forced[tuningFunc] = 1;
  comm_->tuningContext.enabled[NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_AlltoAll_LL][tuningFunc] = 1;
  EXPECT_TRUE(ncclSymkAlltoAllLLForced(comm_.get()));
  EXPECT_EQ(ncclSymkAlltoAllLLProvisionBytes(comm_.get()), 0u);
}

// ---- ncclSymkInitOnce: non-GIN / non-RMA fallback when all ranks agree a NIC is unusable ----

namespace {

int CountResourceReqs(const struct ncclDevResourceRequirements* head) {
  int n = 0;
  for (const struct ncclDevResourceRequirements* p = head; p != nullptr; p = p->next) ++n;
  return n;
}

const struct ncclDevResourceRequirements* TailResourceReq(const struct ncclDevResourceRequirements* head) {
  if (!head) return nullptr;
  while (head->next) head = head->next;
  return head;
}

}  // namespace

TEST_F(SymKernelMicrotest, SymkInitOnce_GinDisabledFallsBackToNonGinAndDisablesRma) {
  comm_->nRanks = 4;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm_->globalRmaProxySupport = true;
  comm_->config.minCTAs = 1;
  comm_->config.maxCTAs = 4;
  ScopedHook lsaHook(g_ncclTeamLsa, [](ncclComm_t) -> ncclTeam_t { return {2, 0, 1}; });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));

  int calls = 0;
  const struct ncclDevResourceRequirements* firstTail = nullptr;
  int firstReqCount = 0;
  g_devrCommCreateInternal = [&](struct ncclComm* comm, struct ncclDevCommRequirements* reqs, struct ncclDevComm*,
                                 bool isInternal, uint32_t) -> ncclResult_t {
    ++calls;
    EXPECT_TRUE(isInternal);
    if (calls == 1) {
      EXPECT_NE(reqs->ginConnectionType, NCCL_GIN_CONNECTION_NONE);
      EXPECT_GT(reqs->barrierCount, 0);
      firstReqCount = CountResourceReqs(reqs->resourceRequirementsList);
      firstTail = TailResourceReq(reqs->resourceRequirementsList);
      EXPECT_GT(firstReqCount, 1);
      comm->globalGinSupport = NCCL_GIN_CONNECTION_NONE;
      return ncclInvalidUsage;
    }
    EXPECT_EQ(reqs->ginConnectionType, NCCL_GIN_CONNECTION_NONE);
    EXPECT_FALSE(reqs->ginStrongSignalsRequired);
    EXPECT_FALSE(reqs->ginVaSignalsRequired);
    EXPECT_EQ(reqs->barrierCount, 0);
    EXPECT_FALSE(comm->globalRmaProxySupport);
    EXPECT_EQ(CountResourceReqs(reqs->resourceRequirementsList), 1);
    EXPECT_EQ(reqs->resourceRequirementsList, firstTail);
    return ncclSuccess;
  };

  EXPECT_EQ(ncclSymkInitOnce(comm_.get()), ncclSuccess);
  EXPECT_EQ(calls, 2);
  EXPECT_TRUE(comm_->symkState.initialized);
  EXPECT_TRUE(comm_->symkState.ginBackendUnsupported);
  EXPECT_FALSE(comm_->globalRmaProxySupport);
}

TEST_F(SymKernelMicrotest, SymkInitOnce_RmaDisabledOnNonGinFallsBackAndRetries) {
  comm_->nRanks = 4;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_NONE;
  comm_->globalRmaProxySupport = true;
  ScopedHook lsaHook(g_ncclTeamLsa, [](ncclComm_t) -> ncclTeam_t { return {2, 0, 1}; });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(0));

  int calls = 0;
  g_devrCommCreateInternal = [&](struct ncclComm* comm, struct ncclDevCommRequirements* reqs, struct ncclDevComm*,
                                 bool, uint32_t) -> ncclResult_t {
    ++calls;
    EXPECT_EQ(reqs->ginConnectionType, NCCL_GIN_CONNECTION_NONE);
    if (calls == 1) {
      comm->globalRmaProxySupport = false;
      return ncclInvalidUsage;
    }
    EXPECT_FALSE(comm->globalRmaProxySupport);
    return ncclSuccess;
  };

  EXPECT_EQ(ncclSymkInitOnce(comm_.get()), ncclSuccess);
  EXPECT_EQ(calls, 2);
  EXPECT_TRUE(comm_->symkState.initialized);
}

TEST_F(SymKernelMicrotest, SymkInitOnce_OtherInvalidUsagePropagatesWithoutRetry) {
  comm_->nRanks = 4;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
  comm_->globalRmaProxySupport = true;
  comm_->config.minCTAs = 1;
  comm_->config.maxCTAs = 4;
  ScopedHook lsaHook(g_ncclTeamLsa, [](ncclComm_t) -> ncclTeam_t { return {2, 0, 1}; });
  ScopedHook loadParam(g_loadParam, SymGinKernelsEnable(1));

  int calls = 0;
  g_devrCommCreateInternal = [&](struct ncclComm*, struct ncclDevCommRequirements*, struct ncclDevComm*, bool,
                                 uint32_t) -> ncclResult_t {
    ++calls;
    return ncclInvalidUsage;
  };

  EXPECT_EQ(ncclSymkInitOnce(comm_.get()), ncclInvalidUsage);
  EXPECT_EQ(calls, 1);
  EXPECT_FALSE(comm_->symkState.initialized);
}

// The hierarchical slots and flags hold a row for every block a launch may use, so NCCL_SYM_HIER_CTAS above the
// default makes both larger.
TEST_F(SymKernelMicrotest, SymkInitOnce_HierBuffersCoverEveryRow) {
  constexpr int kPackages = 2;
  SetTdmCapableArch(comm_.get());
  comm_->hasMloPart = true;
  comm_->nRanks = 4;
  std::vector<ncclPeerInfo> peers(comm_->nRanks);
  for (int r = 0; r < comm_->nRanks; ++r) {
    peers[r].hostHash = 1;
    peers[r].busId = (int64_t(r / 2 + 1) << 8) | int64_t(r % 16);  // two ranks per physical device
  }
  comm_->peerInfo = peers.data();
  ScopedHook lsaHook(g_ncclTeamLsa, [](ncclComm_t) -> ncclTeam_t { return {4, 0, 1}; });

  size_t slotsBytes = 0, flagsBytes = 0;
  g_devrCommCreateInternal = [&](struct ncclComm* comm, struct ncclDevCommRequirements* reqs, struct ncclDevComm*,
                                 bool, uint32_t) -> ncclResult_t {
    for (auto* p = reqs->resourceRequirementsList; p != nullptr; p = p->next) {
      if (p->outBufferHandle == &comm->symkState.kcomm.hierSlotsBuf) slotsBytes = p->bufferSize;
      if (p->outBufferHandle == &comm->symkState.kcomm.hierFlagsBuf) flagsBytes = p->bufferSize;
    }
    return ncclSuccess;
  };

  for (int rows : {ncclSymkHierMaxBlocks, 128}) {
    ScopedHook loadParam(g_loadParam, ParamOverride({{"SYM_HIER_CTAS", rows == ncclSymkHierMaxBlocks ? 0 : rows}}));
    comm_->symkState.initialized = false;
    slotsBytes = flagsBytes = 0;
    ASSERT_EQ(ncclSymkInitOnce(comm_.get()), ncclSuccess);
    ASSERT_EQ(ncclSymkHierGroups(comm_.get()), kPackages);
    EXPECT_EQ(flagsBytes, size_t(rows) * ncclSymkHierFlagsPerBlock(kPackages) * sizeof(uint64_t)) << rows << " rows";
    EXPECT_EQ(slotsBytes, size_t(rows) * 2 * (kPackages - 1) * comm_->symkState.kcomm.hierChunkSize)
        << rows << " rows";
  }
  comm_->peerInfo = nullptr;
}

}  // namespace

namespace {

class SymGinBuffMaxSizeTest : public SymKernelMicrotest {
 protected:
  void SetUp() override {
    SymKernelMicrotest::SetUp();
    g_symKernelTuning = {1.e12, 1.e11, 90.e-6, 10.e-6};
  }

  size_t BufSize(int64_t cap) {
    comm_->rank = 0;
    g_loadParam = ParamOverride({{"SYM_GINBUFF_MAX_SIZE", cap}});
    int blocks = 0;
    size_t bytes = 0;
    getRequirements_gin(comm_.get(), &blocks, &bytes);
    EXPECT_EQ(blocks, 4);
    return bytes;
  }
};

TEST_F(SymGinBuffMaxSizeTest, Unset_EstimateUncapped) { EXPECT_GT(BufSize(0), size_t(9) << 20); }

TEST_F(SymGinBuffMaxSizeTest, CapBelowEstimate_Honored) {
  int warnings = 0;
  g_ncclDebugLog = [&warnings](ncclDebugLogLevel level, unsigned long, const char*, int, const char* message) {
    if (level == NCCL_LOG_ATTN && std::strstr(message, "NCCL_SYM_GINBUFF_MAX_SIZE")) ++warnings;
  };
  EXPECT_EQ(BufSize(int64_t(4) << 20), size_t(4) << 20);
  EXPECT_EQ(warnings, 0);
  EXPECT_EQ(BufSize(int64_t(3) << 20), size_t(3) << 20);
  EXPECT_EQ(warnings, 2);
}

TEST_F(SymGinBuffMaxSizeTest, TinyCap_ClampedToTwoChunks) {
  EXPECT_EQ(BufSize(1), 2 * ncclSymkRsGinChunkBytes());
  EXPECT_EQ(2 * ncclSymkRsGinChunkBytes(), size_t(256) << 10);
}

TEST_F(SymGinBuffMaxSizeTest, CapAboveEstimate_DoesNotIncreaseBuffer) {
  const size_t uncapped = BufSize(0);
  const int64_t cap = int64_t(16) << 20;
  ASSERT_LT(uncapped, static_cast<size_t>(cap));
  EXPECT_EQ(BufSize(cap), uncapped);
}

}
