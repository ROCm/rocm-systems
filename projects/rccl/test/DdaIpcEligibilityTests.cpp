/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "gtest/gtest.h"

#include "algorithms/dda/all_gather/dda_all_gather.h"
#include "algorithms/dda/alltoall/dda_alltoall.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"
#include "common/DdaAlltoAllTestHelpers.hpp"
#include "common/DdaIpcTestHelpers.hpp"

namespace RcclUnitTesting
{

class DdaIpcEligibilityTest : public ::testing::Test
{
protected:
    DdaIpcMockComm mockComm_;
    void*          sendbuff_{reinterpret_cast<void*>(0x10)};
    void*          recvbuff_{reinterpret_cast<void*>(0x20)};
};

TEST_F(DdaIpcEligibilityTest, AllGather_NullComm)
{
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_MissingIpcResources)
{
    mockComm_.setIpcResourcesPresent(false);
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_ZeroCount)
{
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_MultiNode)
{
    mockComm_.comm.nNodes = 2;
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_WrongRankCount)
{
    mockComm_.comm.nRanks = 4;
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_ScratchTooSmall)
{
    mockComm_.comm.ddaScratchBytes = 8;
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// The launcher checks nRanks * sendcount against scratch, so gate on the total.
TEST_F(DdaIpcEligibilityTest, AllGather_PerRankFitsButTotalExceedsScratch)
{
    const size_t nRanks       = static_cast<size_t>(mockComm_.comm.nRanks);
    const size_t maxSendCount = DDA_IPC_BUFFER_SIZE / (nRanks * sizeof(float));
    ASSERT_LE((maxSendCount + 4) * sizeof(float), mockComm_.comm.ddaScratchBytes);
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, maxSendCount + 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_TotalAtScratchEligible)
{
    const size_t nRanks       = static_cast<size_t>(mockComm_.comm.nRanks);
    const size_t maxSendCount = DDA_IPC_BUFFER_SIZE / (nRanks * sizeof(float));
    ASSERT_EQ(maxSendCount * nRanks * sizeof(float), mockComm_.comm.ddaScratchBytes);
    EXPECT_TRUE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, maxSendCount, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_UnalignedCount)
{
    EXPECT_FALSE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllGather_EligibleFloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16));
}

TEST_F(DdaIpcEligibilityTest, AllGather_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclAllGatherDdaIpc(
                  sendbuff_, recvbuff_, 4, ncclInt32, mockComm_.get(), nullptr),
              ncclInvalidArgument);
}

TEST_F(DdaIpcEligibilityTest, AllToAll_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllToAll_ScratchTooSmallForTotal)
{
    mockComm_.comm.ddaScratchBytes = 64;
    EXPECT_FALSE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllToAll_UnalignedCount)
{
    EXPECT_FALSE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllToAll_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclAllToAllDdaIpc(
                  sendbuff_, recvbuff_, 4, ncclInt32, mockComm_.get(), nullptr),
              ncclInvalidArgument);
}

TEST_F(DdaIpcEligibilityTest, AllToAll_CountAt4MbTotal_Eligible)
{
    EXPECT_TRUE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(),
        sendbuff_,
        recvbuff_,
        kAlltoAllFloat32CountAt4MbThreshold,
        ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllToAll_StagingBytesAtThresholdFitsScratch)
{
    const size_t stagingBytes = testAlltoAllDdaIpcStagingBytes(
        kAlltoAllFloat32CountAt4MbThreshold,
        mockComm_.comm.nRanks,
        sizeof(float));
    EXPECT_EQ(stagingBytes, rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]);
    EXPECT_LE(stagingBytes, mockComm_.comm.ddaScratchBytes);
}

TEST_F(DdaIpcEligibilityTest, AllToAll_StagingBytesOneCountOverThresholdStillEligible)
{
    // Eligibility is independent of the gfx942 4 MiB dispatch cap enforced in rcclSelectAlltoAll.
    const size_t count = kAlltoAllFloat32CountAt4MbThreshold + 4;
    const size_t stagingBytes = testAlltoAllDdaIpcStagingBytes(
        count, mockComm_.comm.nRanks, sizeof(float));
    EXPECT_GT(stagingBytes, rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]);
    EXPECT_TRUE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllToAll_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaIpcEligibilityTest, AllToAll_ZeroCount)
{
    EXPECT_FALSE(ncclAllToAllDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

// DDA IPC AlltoAll is single node at every size the arch caps allow, 64 MiB on gfx950 included.
TEST_F(DdaIpcEligibilityTest, AllToAll_MultiNode)
{
    for (size_t count : {size_t{4}, kAlltoAllFloat32CountAt4MbThreshold, kAlltoAllFloat32CountAt64MbThreshold})
    {
        mockComm_.comm.nNodes = 1;
        EXPECT_TRUE(ncclAllToAllDdaIpcEligible(
            mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32)) << count;
        mockComm_.comm.nNodes = 2;
        EXPECT_FALSE(ncclAllToAllDdaIpcEligible(
            mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32)) << count;
    }
}

TEST_F(DdaIpcEligibilityTest, ReduceScatter_EligibleFloat32)
{
    EXPECT_TRUE(ncclReduceScatterDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaIpcEligibilityTest, ReduceScatter_UnsupportedOp)
{
    EXPECT_FALSE(ncclReduceScatterDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclMax));
}

TEST_F(DdaIpcEligibilityTest, ReduceScatter_NonAlignedRecvcount)
{
    EXPECT_FALSE(ncclReduceScatterDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32, ncclSum));
}

TEST_F(DdaIpcEligibilityTest, ReduceScatter_PerRankUnaligned)
{
    EXPECT_FALSE(ncclReduceScatterDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 2, ncclFloat32, ncclSum));
}

// Eligibility reads no buffer pointer, so every rank decides alike; the launch picks the unaligned kernel.
TEST_F(DdaIpcEligibilityTest, ReduceScatter_MisalignedSendbuffStaysEligible)
{
    void* misaligned = reinterpret_cast<void*>(0x14);
    EXPECT_TRUE(ncclReduceScatterDdaIpcEligible(
        mockComm_.get(), misaligned, recvbuff_, 4, ncclFloat32, ncclSum));
}

// Shards below 1 MiB are copied in the kernel; at 1 MiB and above the host
// pre-copies. At the cutoff, 8 ranks make the total 8 MiB, avoiding a host
// memcpy followed by another copy in the kernel.
TEST_F(DdaIpcEligibilityTest, ReduceScatter_StagingBoundaries)
{
    using dda::common::DdaRsIpcStaging;
    using dda::common::ddaReduceScatterIpcStaging;
    using dda::common::kDdaRsIpcKernelCopyMaxBytes;

    EXPECT_EQ(ddaReduceScatterIpcStaging(4, sizeof(float)), DdaRsIpcStaging::InKernel);

    const size_t atKernelCap = kDdaRsIpcKernelCopyMaxBytes / sizeof(float);
    EXPECT_EQ(ddaReduceScatterIpcStaging(atKernelCap - 4, sizeof(float)), DdaRsIpcStaging::InKernel);
    EXPECT_EQ(ddaReduceScatterIpcStaging(atKernelCap, sizeof(float)), DdaRsIpcStaging::HostPreCopy);

    const size_t pastKernelCap = atKernelCap + 4;
    EXPECT_EQ(ddaReduceScatterIpcStaging(pastKernelCap, sizeof(float)), DdaRsIpcStaging::HostPreCopy);
    EXPECT_GT(pastKernelCap * sizeof(float), kDdaRsIpcKernelCopyMaxBytes);
    EXPECT_GT(atKernelCap * sizeof(float) * 8, 4u * 1024u * 1024u);
}

// The AllReduce tree stages in the kernel up to and including the cap; 0 keeps every tree on the host copy.
TEST_F(DdaIpcEligibilityTest, AllReduce_TreeStagingCap)
{
    using dda::common::ddaAllReduceTreeIpcStagesInKernel;

    constexpr size_t kTwoMiB = 2u << 20;
    constexpr size_t kSmallestTree = (256u << 10) + 128;
    EXPECT_FALSE(ddaAllReduceTreeIpcStagesInKernel(kSmallestTree, 0));
    EXPECT_TRUE(ddaAllReduceTreeIpcStagesInKernel(kSmallestTree, kTwoMiB));
    EXPECT_TRUE(ddaAllReduceTreeIpcStagesInKernel(kTwoMiB, kTwoMiB));
    EXPECT_FALSE(ddaAllReduceTreeIpcStagesInKernel(kTwoMiB + 128, kTwoMiB));
}

TEST_F(DdaIpcEligibilityTest, ReduceScatter_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclReduceScatterDdaIpc(sendbuff_,
                                     recvbuff_,
                                     4,
                                     ncclInt32,
                                     ncclSum,
                                     mockComm_.get(),
                                     nullptr),
              ncclInvalidArgument);
}

} // namespace RcclUnitTesting
