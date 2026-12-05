/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "common/DdaAlltoAllTestHelpers.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"

#include "gtest/gtest.h"

namespace RcclUnitTesting
{

class DdaAlltoAllThresholdTest : public ::testing::Test
{
protected:
    DdaAlltoAllMockComm mockComm_;
};

TEST_F(DdaAlltoAllThresholdTest, Gfx942_ExactlyAt4MbThreshold_Enabled)
{
    mockComm_.reset("gfx942:sramecc+:xnack-");
    const size_t totalBytes = rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll];
    EXPECT_TRUE(rcclDdaEnabled(mockComm_.get(), totalBytes, rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]));
    EXPECT_TRUE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
}

TEST_F(DdaAlltoAllThresholdTest, Gfx942_OneByteOverThreshold_Disabled)
{
    mockComm_.reset("gfx942:sramecc+:xnack-");
    const size_t totalBytes = rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll] + 1;
    EXPECT_FALSE(rcclDdaEnabled(mockComm_.get(), totalBytes, rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]));
    EXPECT_FALSE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4MbThreshold + 1, ncclFloat32));
}

TEST_F(DdaAlltoAllThresholdTest, Gfx950_ExactlyAt4MbThreshold_Enabled)
{
    mockComm_.reset("gfx950:sramecc+:xnack-");
    const size_t totalBytes = rcclGetArchThresholds("gfx950")->ddaVmmMax[ncclFuncAlltoAll];
    EXPECT_TRUE(rcclDdaEnabled(mockComm_.get(), totalBytes, rcclGetArchThresholds("gfx950")->ddaVmmMax[ncclFuncAlltoAll]));
    EXPECT_TRUE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
}

TEST_F(DdaAlltoAllThresholdTest, Gfx950_AlltoAllIgnoresHighUserThreshold)
{
    mockComm_.reset("gfx950:sramecc+:xnack-");
    const size_t overCap = rcclGetArchThresholds("gfx950")->ddaVmmMax[ncclFuncAlltoAll] + 1;
    EXPECT_FALSE(rcclDdaEnabled(mockComm_.get(), overCap, rcclGetArchThresholds("gfx950")->ddaVmmMax[ncclFuncAlltoAll]));

    // Other collectives on gfx950 keep the arch table's much larger cap.
    const size_t eightMb = 8 * 1024 * 1024;
    EXPECT_TRUE(rcclDdaEnabled(mockComm_.get(), eightMb,
                               rcclDdaVmmThreshold(mockComm_.get(), ncclFuncAllReduce)));
}

// Exercise the rcclDdaEnabled <= boundary at a concrete 1 MiB mock threshold,
// independent of the current gfx1250 arch table value (ddaLL128Max[AlltoAll] = 0
// as of commit 363b197e, but the gate logic must stay correct for re-enablement).
TEST_F(DdaAlltoAllThresholdTest, Gfx1250_ExactlyAtLL128Threshold_Enabled)
{
    mockComm_.reset("gfx1250:sramecc+:xnack-");
    // Pass 1 MiB as both totalBytes and threshold: exactly at the ceiling must pass.
    constexpr size_t totalBytes = kAlltoAllFloat32CountAt1MbLL128Threshold *
                                  nccl_dda_detail::kDdaNranks * sizeof(float);
    EXPECT_TRUE(rcclDdaEnabled(mockComm_.get(), totalBytes, totalBytes));
}

TEST_F(DdaAlltoAllThresholdTest, Gfx1250_OneByteOverLL128Threshold_Disabled)
{
    mockComm_.reset("gfx1250:sramecc+:xnack-");
    // One byte above the 1 MiB mock threshold must be rejected.
    constexpr size_t totalBytes = kAlltoAllFloat32CountAt1MbLL128Threshold *
                                  nccl_dda_detail::kDdaNranks * sizeof(float);
    EXPECT_FALSE(rcclDdaEnabled(mockComm_.get(), totalBytes + 1, totalBytes));
}

TEST_F(DdaAlltoAllThresholdTest, UnsupportedArch_Disabled)
{
    mockComm_.reset("gfx1100");
    EXPECT_FALSE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
}

TEST_F(DdaAlltoAllThresholdTest, FewerThanEightRanks_Disabled)
{
    mockComm_.reset("gfx950:sramecc+:xnack-");
    mockComm_.comm.nRanks = 4;
    EXPECT_FALSE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
}

// AlltoAll has no symmetric kernel, so symmetric memory leaves DDA in place; only CE makes it yield.
TEST_F(DdaAlltoAllThresholdTest, SymmetricSupport_StillTakesDda)
{
    mockComm_.reset("gfx950:sramecc+:xnack-");
    mockComm_.comm.symmetricSupport = 1;
    const size_t totalBytes = testAlltoAllTotalBytes(
        kAlltoAllFloat32CountAt4MbThreshold, mockComm_.comm.nRanks, ncclFloat32);
    EXPECT_TRUE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
    EXPECT_TRUE(rcclAlltoAllShouldTakeDdaPath(mockComm_.get(), totalBytes, /*ceAlltoAllAllowed=*/false));
    EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(mockComm_.get(), totalBytes, /*ceAlltoAllAllowed=*/true));
}

TEST_F(DdaAlltoAllThresholdTest, Gfx950_4KbPerRank_UsesInKernelStagingCopy)
{
    mockComm_.reset("gfx950:sramecc+:xnack-");
    EXPECT_TRUE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt4KbPerRank, ncclFloat32));
    EXPECT_TRUE(testAlltoAllUsesInKernelStagingCopy(
        "gfx950", kAlltoAllFloat32CountAt4KbPerRank, ncclFloat32));
}

// gfx950 stages multi-block grids in the kernel up to 4 MiB total; larger payloads keep the pre-kernel memcpy.
TEST_F(DdaAlltoAllThresholdTest, Gfx950_InKernelStagingUpTo4MbTotal)
{
    mockComm_.reset("gfx950:sramecc+:xnack-");
    EXPECT_TRUE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt8KbPerRank, ncclFloat32));
    EXPECT_TRUE(testAlltoAllUsesInKernelStagingCopy("gfx950", kAlltoAllFloat32CountAt8KbPerRank, ncclFloat32));
    EXPECT_TRUE(testAlltoAllUsesInKernelStagingCopy("gfx950", kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
    EXPECT_FALSE(testAlltoAllUsesInKernelStagingCopy("gfx950", kAlltoAllFloat32CountAt4MbThreshold + 4, ncclFloat32));
}

// gfx942 stages multi-block grids in the kernel up to 4 MiB total, like gfx950.
TEST_F(DdaAlltoAllThresholdTest, Gfx942_InKernelStagingUpTo4MbTotal)
{
    mockComm_.reset("gfx942:sramecc+:xnack-");
    EXPECT_TRUE(testRcclDdaAlltoAllThresholdEnabled(
        mockComm_.get(), kAlltoAllFloat32CountAt8KbPerRank, ncclFloat32));
    EXPECT_TRUE(testAlltoAllUsesInKernelStagingCopy(
        "gfx942", kAlltoAllFloat32CountAt4KbPerRank, ncclFloat32));
    EXPECT_TRUE(testAlltoAllUsesInKernelStagingCopy("gfx942", kAlltoAllFloat32CountAt8KbPerRank, ncclFloat32));
    EXPECT_TRUE(testAlltoAllUsesInKernelStagingCopy("gfx942", kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
    EXPECT_FALSE(testAlltoAllUsesInKernelStagingCopy("gfx942", kAlltoAllFloat32CountAt4MbThreshold + 4, ncclFloat32));
}

// gfx950 and gfx942 open the multi-block in-kernel staging window up to 4 MiB, within their DDA cap; other tables
// leave it closed.
TEST(DdaAlltoAllThreshold, KernelCopyCapPerArch)
{
    constexpr size_t kMiB = 1024 * 1024;
    EXPECT_EQ(rcclGetArchThresholds("gfx950")->ddaA2aIpcKernelCopyMaxBytes, 4 * kMiB);
    EXPECT_LE(rcclGetArchThresholds("gfx950")->ddaA2aIpcKernelCopyMaxBytes,
              rcclGetArchThresholds("gfx950")->ddaVmmMax[ncclFuncAlltoAll]);
    EXPECT_EQ(rcclGetArchThresholds("gfx942")->ddaA2aIpcKernelCopyMaxBytes, 4 * kMiB);
    EXPECT_LE(rcclGetArchThresholds("gfx942")->ddaA2aIpcKernelCopyMaxBytes,
              rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]);
    EXPECT_EQ(rcclGetArchThresholds("gfx1250")->ddaA2aIpcKernelCopyMaxBytes, 0u);
    EXPECT_EQ(rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX)->ddaA2aIpcKernelCopyMaxBytes, 0u);
}

TEST_F(DdaAlltoAllThresholdTest, StagingBytesAtThresholdMatches4Mb)
{
    const size_t stagingBytes = testAlltoAllDdaIpcStagingBytes(
        kAlltoAllFloat32CountAt4MbThreshold,
        nccl_dda_detail::kDdaNranks,
        sizeof(float));
    EXPECT_EQ(stagingBytes, rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]);
}

TEST(DdaAlltoAllThreshold, DdaEnableOff_Disabled)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "DdaAlltoAllThreshold_DdaEnableOff",
        []()
        {
            DdaAlltoAllMockComm mockComm;
            mockComm.reset("gfx950:sramecc+:xnack-");
            EXPECT_FALSE(testRcclDdaAlltoAllThresholdEnabled(
                mockComm.get(), kAlltoAllFloat32CountAt4MbThreshold, ncclFloat32));
        },
        {{"RCCL_DDA_ENABLE", "0"}});
}

TEST(DdaAlltoAllThreshold, Gfx1250_FallbackToUserThreshold)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "Gfx1250_FallbackToUserThreshold",
        []()
        {
            DdaAlltoAllMockComm mockComm;
            mockComm.reset("gfx1250:sramecc+:xnack-");
            const size_t eightMb = 8 * 1024 * 1024;
            const size_t twelveMb = 12 * 1024 * 1024;
            // RCCL_DDA_THRESHOLD=10MiB overrides the arch table, so 8MiB passes.
            const size_t cap = rcclDdaVmmThreshold(mockComm.get(), ncclFuncAllReduce);
            EXPECT_TRUE(rcclDdaEnabled(mockComm.get(), eightMb, cap));
            // But 12MiB should fail (over 10MiB threshold).
            EXPECT_FALSE(rcclDdaEnabled(mockComm.get(), twelveMb, cap));
        },
        {{"RCCL_DDA_THRESHOLD", "10485760"}});  // 10 MiB
}

TEST(DdaAlltoAllThreshold, Gfx950_FallbackToUserThreshold)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "Gfx950_FallbackToUserThreshold",
        []()
        {
            DdaAlltoAllMockComm mockComm;
            mockComm.reset("gfx950:sramecc+:xnack-");
            const size_t eightMb = 8 * 1024 * 1024;
            const size_t twelveMb = 12 * 1024 * 1024;
            // RCCL_DDA_THRESHOLD=10MiB overrides the arch table, so 8MiB passes.
            const size_t cap = rcclDdaVmmThreshold(mockComm.get(), ncclFuncAllReduce);
            EXPECT_TRUE(rcclDdaEnabled(mockComm.get(), eightMb, cap));
            // But 12MiB should fail (over 10MiB threshold).
            EXPECT_FALSE(rcclDdaEnabled(mockComm.get(), twelveMb, cap));
        },
        {{"RCCL_DDA_THRESHOLD", "10485760"}});  // 10 MiB
}

TEST_F(DdaAlltoAllThresholdTest, Gfx1250_FourRanks_Enabled)
{
    mockComm_.reset("gfx1250:sramecc+:xnack-");
    mockComm_.comm.nRanks = 4;
    const size_t totalBytes = rcclGetArchThresholds("gfx1250")->ddaLLMax[ncclFuncAlltoAll];
    // gfx1250 has no nRanks<8 gate, so DDA should be enabled at nRanks=4.
    EXPECT_TRUE(rcclDdaEnabled(
        mockComm_.get(),
        totalBytes,
        rcclGetArchThresholds("gfx1250")->ddaLLMax[ncclFuncAlltoAll]));
}

TEST_F(DdaAlltoAllThresholdTest, Gfx942_FourRanks_Disabled)
{
    mockComm_.reset("gfx942:sramecc+:xnack-");
    mockComm_.comm.nRanks = 4;
    const size_t totalBytes = rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll];
    // gfx942 requires nRanks>=8, so DDA should be disabled at nRanks=4.
    EXPECT_FALSE(rcclDdaEnabled(
        mockComm_.get(),
        totalBytes,
        rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]));
}

} // namespace RcclUnitTesting
