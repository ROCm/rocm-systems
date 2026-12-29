/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "common/DdaFabricTestHelpers.hpp"
#include "common/DdaFp8TestHelpers.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"

#include "algorithms/dda/device/CollCommon_ll128.h"
#include "param.h"
#include "algorithms/dda/all_gather/dda_all_gather.h"
#include "algorithms/dda/all_reduce/dda_all_reduce.h"
#include "algorithms/dda/alltoall/dda_alltoall.h"
#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "graph.h"
#include "gtest/gtest.h"
#include "rccl_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <utility>

namespace RcclUnitTesting
{

class DdaFabricEligibilityTest : public ::testing::Test
{
protected:
    DdaFabricMockComm mockComm_;
    void*             sendbuff_{reinterpret_cast<void*>(0x1000)};
    void*             recvbuff_{reinterpret_cast<void*>(0x2000)};
};

// LL128 eligibility tests: skip when RCCL_DDA_LL is disabled.
// LL128 paths are gated by rcclParamDdaLL() (not rcclParamDdaLL128()).
class DdaFabricLL128EligibilityTest : public DdaFabricEligibilityTest
{
protected:
    void SetUp() override
    {
        DdaFabricEligibilityTest::SetUp();
        if (!rcclParamDdaLL())
            GTEST_SKIP() << "LL disabled (RCCL_DDA_LL=0); set RCCL_DDA_LL=1 to run";
    }
};

// ---------------------------------------------------------------------------
// Fabric block cap
// ---------------------------------------------------------------------------

TEST(DdaFabricMaxBlocksTest, Uses96CuDefault)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, nullptr), 96);
}

TEST(DdaFabricMaxBlocksTest, Uses128CuDefault)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(128, nullptr), 128);
}

TEST(DdaFabricMaxBlocksTest, Uses192CuDefault)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(192, nullptr), 192);
}

TEST(DdaFabricMaxBlocksTest, ClampsCuCountToHardLimit)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(512, nullptr), 256);
}

TEST(DdaFabricMaxBlocksTest, InvalidCuCountUsesOneBlock)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(0, nullptr), 1);
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(-1, nullptr), 1);
}

TEST(DdaFabricMaxBlocksTest, OverrideCanLowerCuCap)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(192, "96"), 96);
}

TEST(DdaFabricMaxBlocksTest, OverrideCannotExceedCuCap)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "192"), 96);
}

TEST(DdaFabricMaxBlocksTest, ZeroOverrideUsesOneBlock)
{
    nccl_dda_detail::DdaFabricMaxBlocksOverride parsed;
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "0", &parsed), 1);
    EXPECT_TRUE(parsed.specified);
    EXPECT_TRUE(parsed.valid);
    EXPECT_EQ(parsed.requested, 0);
}

TEST(DdaFabricMaxBlocksTest, MinimumValidCuCount)
{
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(1, nullptr), 1);
}

TEST(DdaFabricMaxBlocksTest, ExactHardLimitCuCount)
{
    // cuCount exactly at DDA_FABRIC_MAXBLOCKS (256) should not be clamped
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(256, nullptr), 256);
    // cuCount at 257 should clamp to 256
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(257, nullptr), 256);
}

TEST(DdaFabricMaxBlocksTest, OverrideAboveHardLimitIgnored)
{
    // Override "512" with cuCount=256 should still cap at 256 (cuCount)
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(256, "512"), 256);
}

TEST(DdaFabricMaxBlocksTest, InvalidOverrideIgnored)
{
    // Non-numeric override should be ignored, using cuCount-derived cap
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "garbage"), 96);
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, ""), 96);
    // "12abc" has trailing non-numeric chars, so it's rejected as invalid
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "12abc"), 96);
}

TEST(DdaFabricMaxBlocksTest, NegativeOverrideUsesOneBlock)
{
    nccl_dda_detail::DdaFabricMaxBlocksOverride parsed;
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "-5", &parsed), 1);
    EXPECT_TRUE(parsed.specified);
    EXPECT_TRUE(parsed.valid);
    EXPECT_EQ(parsed.requested, -5);
}

TEST(DdaFabricMaxBlocksTest, LargeOverrideDoesNotOverflow)
{
    // Values beyond INT_MAX should not overflow and incorrectly lower maxBlocks
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "3000000000"), 96);
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "9999999999"), 96);
}

TEST(DdaFabricMaxBlocksTest, ReportsParsedOverride)
{
    nccl_dda_detail::DdaFabricMaxBlocksOverride parsed;
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "48", &parsed), 48);
    EXPECT_TRUE(parsed.specified);
    EXPECT_TRUE(parsed.valid);
    EXPECT_EQ(parsed.requested, 48);
}

TEST(DdaFabricMaxBlocksTest, ReportsInvalidOverride)
{
    nccl_dda_detail::DdaFabricMaxBlocksOverride parsed;
    EXPECT_EQ(nccl_dda_detail::ddaFabricMaxNBlocksForScratch(96, "96 ", &parsed), 96);
    EXPECT_TRUE(parsed.specified);
    EXPECT_FALSE(parsed.valid);
}

// ---------------------------------------------------------------------------
// Scratch regions
// ---------------------------------------------------------------------------

namespace
{
using nccl_dda_detail::ddaFabricRegionLayout;
using nccl_dda_detail::DdaFabricRegionLayout;
using nccl_dda_detail::kDdaFabricRegionAlign;
using nccl_dda_detail::kDdaFabricRegionGap;
using nccl_dda_detail::kDdaRegionCount;
using nccl_dda_detail::kDdaRegionLL;
using nccl_dda_detail::kDdaRegionLL128;
using nccl_dda_detail::kDdaRegionSimple;
constexpr int64_t kMiB = 1024 * 1024;
} // namespace

TEST(DdaFabricRegionLayoutTest, DefaultSizesPackInProtocolOrder)
{
    const int64_t requested[kDdaRegionCount] = {256 * kMiB, 8 * kMiB, 64 * kMiB};
    const DdaFabricRegionLayout layout = ddaFabricRegionLayout(requested);
    EXPECT_EQ(layout.offset[kDdaRegionSimple], 0u);
    EXPECT_EQ(layout.offset[kDdaRegionLL], (size_t)(260 * kMiB));
    EXPECT_EQ(layout.offset[kDdaRegionLL128], (size_t)(272 * kMiB));
    EXPECT_EQ(layout.bytes[kDdaRegionLL], (size_t)(8 * kMiB));
    EXPECT_EQ(layout.bytes[kDdaRegionLL128], (size_t)(64 * kMiB));
    EXPECT_EQ(layout.total, (size_t)(336 * kMiB));
}

// The CVAR defaults packed back to back would start LL and LL128 on 64 MiB boundaries, which is slower on gfx1250.
TEST(DdaFabricRegionLayoutTest, DefaultCvarSizesStartOff64MiBBoundaries)
{
    const int64_t requested[kDdaRegionCount] = {512 * kMiB, 256 * kMiB, 576 * kMiB};
    const DdaFabricRegionLayout layout = ddaFabricRegionLayout(requested);
    EXPECT_EQ(layout.offset[kDdaRegionLL], (size_t)(516 * kMiB));
    EXPECT_EQ(layout.offset[kDdaRegionLL128], (size_t)(776 * kMiB));
    EXPECT_EQ(layout.total, (size_t)(1352 * kMiB));
    EXPECT_NE(layout.offset[kDdaRegionLL] % (64 * kMiB), 0u);
    EXPECT_NE(layout.offset[kDdaRegionLL128] % (64 * kMiB), 0u);
}

TEST(DdaFabricRegionLayoutTest, SizesRoundUpToRegionAlign)
{
    const int64_t requested[kDdaRegionCount] = {1, (int64_t)kDdaFabricRegionAlign + 1, 0};
    const DdaFabricRegionLayout layout = ddaFabricRegionLayout(requested);
    EXPECT_EQ(layout.bytes[kDdaRegionSimple], kDdaFabricRegionAlign);
    EXPECT_EQ(layout.bytes[kDdaRegionLL], 2 * kDdaFabricRegionAlign);
    // The empty LL128 region takes no gap of its own.
    EXPECT_EQ(layout.offset[kDdaRegionLL128], 3 * kDdaFabricRegionAlign + kDdaFabricRegionGap);
    // Every region base stays 128B-aligned for LL128 lines.
    for (int i = 0; i < kDdaRegionCount; ++i)
        EXPECT_EQ(layout.offset[i] % 128, 0u) << "region " << i;
}

TEST(DdaFabricRegionLayoutTest, ZeroAndNegativeSizesDisableTheRegion)
{
    const int64_t requested[kDdaRegionCount] = {-1, 8 * kMiB, -64};
    const DdaFabricRegionLayout layout = ddaFabricRegionLayout(requested);
    EXPECT_EQ(layout.bytes[kDdaRegionSimple], 0u);
    EXPECT_EQ(layout.bytes[kDdaRegionLL128], 0u);
    EXPECT_EQ(layout.offset[kDdaRegionLL], 0u);
    EXPECT_EQ(layout.total, (size_t)(8 * kMiB));
}

TEST(DdaFabricRegionLayoutTest, AllZeroGivesEmptyLayout)
{
    const int64_t requested[kDdaRegionCount] = {0, 0, 0};
    EXPECT_EQ(ddaFabricRegionLayout(requested).total, 0u);
}

// Two near-INT64_MAX regions sum past size_t: the wrapped total would be one small region's size while the large
// regions advertise 2^63 bytes each. The whole layout comes back empty instead.
TEST(DdaFabricRegionLayoutTest, OverflowingSizesGiveEmptyLayout)
{
    const int64_t kHuge = std::numeric_limits<int64_t>::max();
    const int64_t cases[][kDdaRegionCount] = {{kHuge, kHuge, 4096}, {kHuge, 4096, kHuge}};
    for (const auto& requested : cases)
    {
        const DdaFabricRegionLayout layout = ddaFabricRegionLayout(requested);
        EXPECT_EQ(layout.total, 0u) << requested[0] << ", " << requested[1] << ", " << requested[2];
        for (int i = 0; i < kDdaRegionCount; ++i)
        {
            EXPECT_EQ(layout.offset[i], 0u) << "region " << i;
            EXPECT_EQ(layout.bytes[i], 0u) << "region " << i;
        }
    }
}

// One INT64_MAX region alone does not overflow: it rounds up to 2^63 bytes and is laid out as asked.
TEST(DdaFabricRegionLayoutTest, LargestSingleRegionStillLaysOut)
{
    const int64_t requested[kDdaRegionCount] = {std::numeric_limits<int64_t>::max(), 0, 0};
    const DdaFabricRegionLayout layout = ddaFabricRegionLayout(requested);
    EXPECT_EQ(layout.bytes[kDdaRegionSimple], (size_t)1 << 63);
    EXPECT_EQ(layout.total, (size_t)1 << 63);
}

TEST(DdaFabricThresholdsTest, PreTableDefaultsWhenNoArchTable)
{
    DdaFabricMockComm mock;
    mock.comm.nRanks = 8;
    mock.comm.archThresholds = nullptr;
    mock.comm.archName = nullptr;
    EXPECT_EQ(rcclDdaVmmThreshold(mock.get(), ncclFuncAllReduce), kDdaVmmBaseDefault);
    EXPECT_EQ(rcclDdaLLThreshold(mock.get(), ncclFuncAllReduce), kDdaLLBaseDefault);
    EXPECT_EQ(rcclDdaLL128Threshold(mock.get(), ncclFuncAllReduce), kDdaLL128BaseDefault);
}

// ---------------------------------------------------------------------------
// AllGather
// ---------------------------------------------------------------------------

TEST_F(DdaFabricEligibilityTest, AllGather_NullComm)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_MissingFabricResources)
{
    mockComm_.setFabricResourcesPresent(false);
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_MissingBarrierState)
{
    mockComm_.comm.ddaFabricBarrierState = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_MissingScratch)
{
    mockComm_.comm.ddaScratch = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_ZeroCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_TooFewRanks)
{
    mockComm_.comm.nRanks = 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_ScratchTooSmall)
{
    mockComm_.comm.ddaScratchBytes = 8;
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// The launcher checks nRanks * sendcount against scratch, so gate on the total.
TEST_F(DdaFabricEligibilityTest, AllGather_PerRankFitsButTotalExceedsScratch)
{
    ASSERT_EQ(mockComm_.comm.nRanks, 8);
    mockComm_.comm.ddaScratchBytes = 1024;
    // 8 ranks: 128 B each totals 1024 B and fits; 256 B each does not.
    EXPECT_TRUE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 32, ncclFloat32));
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 64, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_DefaultSimpleRegionAcceptsSmallMessage)
{
    // The default RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE.
    mockComm_.comm.ddaScratchBytes = 512 * 1024 * 1024;
    EXPECT_TRUE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllToAll_SimpleRegionRejectsOversizedMessage)
{
    mockComm_.comm.ddaScratchBytes = 4 * 1024 * 1024;
    // 2M floats per peer x 8 ranks = 64 MiB, more than the 4 MiB Simple region.
    const size_t largeCount = 2 * 1024 * 1024;
    EXPECT_FALSE(ncclAllToAllDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, largeCount, ncclFloat32));
}

// The Simple region does not gate the LL and LL128 tiers, nor Simple the others.
TEST_F(DdaFabricEligibilityTest, Regions_SimpleRegionAbsentKeepsLLAndLL128)
{
    mockComm_.comm.ddaScratch      = nullptr;
    mockComm_.comm.ddaScratchBytes = 0;
    mockComm_.comm.ddaPeerPtrsDev  = nullptr;
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    EXPECT_TRUE(ncclAllReduceDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, Regions_LLRegionAbsentKeepsSimpleAndLL128)
{
    mockComm_.comm.ddaRegionLL = {};
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
    EXPECT_TRUE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    EXPECT_TRUE(ncclAllReduceDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, Regions_LL128RegionAbsentKeepsSimpleAndLL)
{
    mockComm_.comm.ddaRegionLL128 = {};
    EXPECT_FALSE(ncclAllReduceDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    EXPECT_TRUE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
}

// LL128 AllReduce uses compact layout (region use scales with message size).
TEST_F(DdaFabricLL128EligibilityTest, AllReduce_LL128CompactLayoutSmallMessageFits)
{
    mockComm_.comm.ddaRegionLL128.bytes = 1 * 1024 * 1024;
    EXPECT_TRUE(ncclAllReduceDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllGather_UnalignedCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_EligibleFloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16));
}

TEST_F(DdaFabricEligibilityTest, AllGather_EligibleBfloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16));
}

// Unlike the IPC path, the fabric path spans an MNNVL clique, so multi-node
// comms stay eligible (nNodes is not part of the eligibility check).
TEST_F(DdaFabricEligibilityTest, AllGather_MultiNodeStillEligible)
{
    mockComm_.comm.nNodes = 2;
    EXPECT_TRUE(ncclAllGatherDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGather_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclAllGatherDdaFabric(
                  sendbuff_, recvbuff_, 4, ncclInt32, mockComm_.get(), nullptr),
              ncclInvalidArgument);
}

// ---------------------------------------------------------------------------
// AllGather LL
// ---------------------------------------------------------------------------

namespace
{
// Mirrors ddaLLAgSlotPkts in all_gather_dda_fabric_ll.h: the bank splits across
// ranks, and each 16B packet of a slot carries 8B of payload.
size_t ddaLLAgPerRankCapBytes(int nRanks, size_t scratchBytes)
{
    const size_t slotPkts = dda::common::ddaLLSlotPkts(
        dda::common::ddaBankSize(scratchBytes),
        sizeof(dda::common::LLPacket16) * (size_t)nRanks,
        16);
    return slotPkts * 8;
}
} // namespace

TEST_F(DdaFabricEligibilityTest, AllGatherLL_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_EligibleFloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_EligibleBfloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_NullComm)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_MissingFabricResources)
{
    mockComm_.setFabricResourcesPresent(false);
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_ZeroCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_TooFewRanks)
{
    mockComm_.comm.nRanks = 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// A packet is 16B, so a per-rank payload that is not a whole number of them
// cannot be staged.
TEST_F(DdaFabricEligibilityTest, AllGatherLL_UnalignedCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 2, ncclFloat32));
}

// The LL cap is on the whole gathered message; on the gfx1250 fixture it is rank-scaled (128 KiB at 8 ranks).
TEST_F(DdaFabricEligibilityTest, AllGatherLL_AtThresholdEligible)
{
    const size_t totalCap     = rcclDdaLLThreshold(mockComm_.get(), ncclFuncAllGather);
    const size_t perRankBytes = totalCap / (size_t)mockComm_.comm.nRanks;
    EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, perRankBytes / sizeof(float), ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL_PastThresholdRejected)
{
    const size_t totalCap     = rcclDdaLLThreshold(mockComm_.get(), ncclFuncAllGather);
    const size_t perRankBytes = totalCap / (size_t)mockComm_.comm.nRanks + 16;
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, perRankBytes / sizeof(float), ncclFloat32));
}

// Scratch small enough that the slot, not the threshold, is the binding limit:
// at 128 KiB and 8 ranks a slot holds 4 KiB of payload while the threshold still
// allows more. Exactly filling the slot is admitted.
TEST_F(DdaFabricEligibilityTest, AllGatherLL_PerRankSlotExactlyFits)
{
    mockComm_.comm.ddaRegionLL.bytes = 128 * 1024;
    const size_t capBytes =
        ddaLLAgPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL.bytes);
    ASSERT_LT(capBytes * (size_t)mockComm_.comm.nRanks,
              rcclDdaLLThreshold(mockComm_.get(), ncclFuncAllGather));
    EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, capBytes / sizeof(float), ncclFloat32));
}

// One packet past the cap: still under the threshold and still 16B-aligned, so
// only the slot bound can reject it.
TEST_F(DdaFabricEligibilityTest, AllGatherLL_PerRankSlotOverflow)
{
    mockComm_.comm.ddaRegionLL.bytes = 128 * 1024;
    const size_t capBytes =
        ddaLLAgPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL.bytes);
    ASSERT_LT((capBytes + 16) * (size_t)mockComm_.comm.nRanks,
              rcclDdaLLThreshold(mockComm_.get(), ncclFuncAllGather));
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, (capBytes + 16) / sizeof(float), ncclFloat32));
}

// Below a bank of 16 packets per rank the slot rounds to zero, so nothing fits.
TEST_F(DdaFabricEligibilityTest, AllGatherLL_ScratchTooSmallForOnePacket)
{
    mockComm_.comm.ddaRegionLL.bytes = 2048;
    ASSERT_EQ(ddaLLAgPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL.bytes), 0u);
    EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// ---------------------------------------------------------------------------
// AllGather LL128
// ---------------------------------------------------------------------------

// Mirrors ddaLL128AGMaxPerRankBytes in dda_all_gather_fabric_ll128.cu. The scratch
// holds 2 banks of nRanks slots, so this is the payload of one rank's slot.
static size_t ddaLL128AGPerRankCapBytes(int nRanks, size_t scratchBytes)
{
    const size_t slices =
        scratchBytes / ((size_t)2 * (size_t)nRanks * (size_t)dda::common::kDdaLL128WireBytesPerSlice);
    return slices * (size_t)dda::common::kDdaLL128DataBytesPerSlice;
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_EligibleFloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_EligibleBfloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_NullComm)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_MissingFabricResources)
{
    mockComm_.setFabricResourcesPresent(false);
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// The kernel derives its flag from a per-block epoch cell, so the path is only
// reachable once fabric init has allocated the array.
TEST_F(DdaFabricEligibilityTest, AllGatherLL128_MissingEpochCells)
{
    mockComm_.comm.ddaLLEpochDev = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_EmptyEpochArray)
{
    mockComm_.comm.ddaLLEpochLen = 0;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_ZeroCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_TooFewRanks)
{
    mockComm_.comm.nRanks = 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllGatherLL128_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// 3 floats is 12B, so the per-rank payload is not a whole number of 16B chunks.
TEST_F(DdaFabricEligibilityTest, AllGatherLL128_UnalignedCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32));
}

// Buffer alignment differs between ranks, and every rank has to pick the same tier, so it never changes eligibility.
TEST_F(DdaFabricEligibilityTest, AllGatherLL128_UnalignedBuffersStayEligible)
{
    ASSERT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
    for (uintptr_t offset : {1, 4, 8}) {
        void* sendMis = static_cast<char*>(sendbuff_) + offset;
        void* recvMis = static_cast<char*>(recvbuff_) + offset;
        EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
            mockComm_.get(), sendMis, recvbuff_, 4, ncclFloat32)) << "offset " << offset;
        EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
            mockComm_.get(), sendbuff_, recvMis, 4, ncclFloat32)) << "offset " << offset;
    }
}

// The cap is derived from the scratch rather than fixed, so shrinking the
// allocation to 1 MiB still leaves a 32-slice slot that a small message fits in.
TEST_F(DdaFabricEligibilityTest, AllGatherLL128_PerRankSlotWithSmallScratch)
{
    mockComm_.comm.ddaRegionLL128.bytes = 1 * 1024 * 1024;  // 32 slices at 8 ranks
    ASSERT_GT(ddaLL128AGPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL128.bytes),
              4u * sizeof(float));
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// One 16B chunk past the cap: still alignment-legal, but a partial trailing
// slice would run into the next rank's slot.
TEST_F(DdaFabricEligibilityTest, AllGatherLL128_PerRankSlotOverflow)
{
    mockComm_.comm.ddaRegionLL128.bytes = 1 * 1024 * 1024;
    const size_t capBytes =
        ddaLL128AGPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL128.bytes);
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, (capBytes + 16) / sizeof(float), ncclFloat32));
}

// Below 2 banks * nRanks * 2 KiB the slot holds zero whole slices, so the cap is
// zero and nothing fits.
TEST_F(DdaFabricEligibilityTest, AllGatherLL128_ScratchTooSmallForOneSlice)
{
    mockComm_.comm.ddaRegionLL128.bytes = 16 * 1024;
    ASSERT_EQ(ddaLL128AGPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL128.bytes), 0u);
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// ---------------------------------------------------------------------------
// AllGather hierarchical
// ---------------------------------------------------------------------------

namespace {

// RCCL_DDA_AG_HIER is cached on the first read, so each case runs in a child process whose environment sets it, or
// clears it for nullptr, before that read. Names must be unique: the child finds its case by name.
ProcessIsolatedTestRunner::TestConfig hierEnvCase(const std::string& name, const char* hier,
                                                  std::function<void()> body)
{
    ProcessIsolatedTestRunner::TestConfig config(name, std::move(body));
    if (hier != nullptr)
        config.setVariable("RCCL_DDA_AG_HIER", hier);
    else
        config.clearVariable("RCCL_DDA_AG_HIER");
    return config;
}

} // namespace

// Eight ranks on four devices of two partitions each (DPX).
class DdaFabricHierEligibilityTest : public DdaFabricEligibilityTest
{
protected:
    void SetUp() override
    {
        DdaFabricEligibilityTest::SetUp();
        mockComm_.comm.ddaHierScaleIn = 2;
    }
    bool eligible(size_t sendcount, ncclDataType_t datatype = ncclFloat32)
    {
        return ncclAllGatherDdaFabricHierEligible(mockComm_.get(), sendbuff_, recvbuff_, sendcount, datatype);
    }

    // RCCL_DDA_AG_HIER is off by default and cached on the first read, so a case runs in a child process whose
    // environment sets it (hier) or clears it (nullptr). The child rebuilds this fixture and runs the case body.
    void runWithHier(const char* hier, std::function<void()> body)
    {
        const std::string name = std::string("DdaFabricHierEligibility_") +
                                 ::testing::UnitTest::GetInstance()->current_test_info()->name();
        RUN_ISOLATED_TESTS(hierEnvCase(name, hier, std::move(body)));
    }
    void runEnabled(std::function<void()> body) { runWithHier("1", std::move(body)); }
};

// Without RCCL_DDA_AG_HIER=1 the tier is never taken, even for a call that is otherwise eligible.
TEST_F(DdaFabricHierEligibilityTest, OffByDefault)
{
    runWithHier(nullptr, [this] {
        EXPECT_FALSE(eligible(4));
        EXPECT_FALSE(eligible(8, ncclFloat16));
    });
}

TEST_F(DdaFabricHierEligibilityTest, OffWhenExplicitlyZero)
{
    runWithHier("0", [this] { EXPECT_FALSE(eligible(4)); });
}

TEST_F(DdaFabricHierEligibilityTest, EligibleDpx)
{
    runEnabled([this] {
        EXPECT_TRUE(eligible(4));
        EXPECT_TRUE(eligible(8, ncclFloat16));
        EXPECT_TRUE(eligible(8, ncclBfloat16));
    });
}

TEST_F(DdaFabricHierEligibilityTest, UnsupportedDatatype)
{
    runEnabled([this] { EXPECT_FALSE(eligible(4, ncclInt32)); });
}

TEST_F(DdaFabricHierEligibilityTest, NullComm)
{
    runEnabled([this] {
        EXPECT_FALSE(ncclAllGatherDdaFabricHierEligible(nullptr, sendbuff_, recvbuff_, 4, ncclFloat32));
    });
}

TEST_F(DdaFabricHierEligibilityTest, MissingBootstrap)
{
    runEnabled([this] {
        mockComm_.comm.bootstrap = nullptr;
        EXPECT_FALSE(eligible(4));
    });
}

TEST_F(DdaFabricHierEligibilityTest, MissingFabricResources)
{
    runEnabled([this] {
        mockComm_.setFabricResourcesPresent(false);
        EXPECT_FALSE(eligible(4));
    });
}

TEST_F(DdaFabricHierEligibilityTest, ZeroCount)
{
    runEnabled([this] { EXPECT_FALSE(eligible(0)); });
}

// The kernel moves 16-byte lines of both user buffers.
TEST_F(DdaFabricHierEligibilityTest, UnalignedCountOrBuffers)
{
    runEnabled([this] {
        EXPECT_FALSE(eligible(3));
        EXPECT_FALSE(ncclAllGatherDdaFabricHierEligible(mockComm_.get(), reinterpret_cast<void*>(0x1008), recvbuff_,
                                                        4, ncclFloat32));
        EXPECT_FALSE(ncclAllGatherDdaFabricHierEligible(mockComm_.get(), sendbuff_, reinterpret_cast<void*>(0x2008),
                                                        4, ncclFloat32));
    });
}

// In place, sendbuff is this rank's slot of recvbuff.
TEST_F(DdaFabricHierEligibilityTest, InPlace)
{
    runEnabled([this] {
        mockComm_.comm.rank = 3;
        char* recv = static_cast<char*>(recvbuff_);
        EXPECT_TRUE(ncclAllGatherDdaFabricHierEligible(mockComm_.get(), recv + 3 * 16, recv, 4, ncclFloat32));
    });
}

// The comm must split into two or more devices of 2 to 4 (kDdaAgHierMaxScaleIn) consecutive ranks.
TEST_F(DdaFabricHierEligibilityTest, Topology)
{
    runEnabled([this] {
        constexpr int kMaxScaleIn = 4;
        mockComm_.comm.ddaHierScaleIn = 0;  // ranks not grouped by device (SPX)
        EXPECT_FALSE(eligible(4));
        mockComm_.comm.ddaHierScaleIn = 1;
        EXPECT_FALSE(eligible(4));
        mockComm_.comm.ddaHierScaleIn = kMaxScaleIn + 1;
        mockComm_.comm.nRanks = 2 * (kMaxScaleIn + 1);
        EXPECT_FALSE(eligible(4));
        mockComm_.comm.ddaHierScaleIn = kMaxScaleIn;
        mockComm_.comm.nRanks = 2 * kMaxScaleIn;
        EXPECT_TRUE(eligible(4));
        mockComm_.comm.nRanks = kMaxScaleIn;  // one device
        EXPECT_FALSE(eligible(4));
        mockComm_.comm.ddaHierScaleIn = 3;
        mockComm_.comm.nRanks = 8;  // not a whole number of devices
        EXPECT_FALSE(eligible(4));
    });
}

// A receive that fits the scratch runs in one round, a larger one in rounds of half the scratch; only a scratch
// without one 16-byte line per rank per half is too small.
TEST_F(DdaFabricHierEligibilityTest, ScratchRounds)
{
    runEnabled([this] {
        const size_t nRanks = (size_t)mockComm_.comm.nRanks;
        mockComm_.comm.ddaScratchBytes = 2 * nRanks * 16;
        EXPECT_TRUE(eligible(2 * 16 / sizeof(float)));     // one round: two lines per rank fill the scratch
        EXPECT_TRUE(eligible(1024 * 16 / sizeof(float)));  // 1024 rounds of one line
        mockComm_.comm.ddaScratchBytes = 2 * nRanks * 16 - 16;
        EXPECT_TRUE(eligible(16 / sizeof(float)));       // one round of one line
        EXPECT_FALSE(eligible(2 * 16 / sizeof(float)));  // two lines per rank do not fit, and half holds none
    });
}

TEST(DdaFabricHierBlocksTest, Grid)
{
    DdaFabricMockComm mock;
    mock.comm.nRanks = 8;
    mock.comm.ddaFabricMaxBlocks = 256;
    const size_t big = 64ULL * 1024 * 1024;
    // 72 blocks while the total message (per-rank bytes times nRanks) is up to 32 MiB, 96 above.
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), big / sizeof(float), ncclFloat32), 96u);
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), (4ULL << 20) / sizeof(float), ncclFloat32), 72u);
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), (4ULL << 20) / sizeof(float) + 4, ncclFloat32), 96u);
    mock.comm.nRanks = 32;
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), big / sizeof(float), ncclFloat32), 96u);
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), (1ULL << 20) / sizeof(float), ncclFloat32), 72u);
    // No block without a full row of 256 16-byte lines.
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), 10 * 256 * 16 / sizeof(float), ncclFloat32), 10u);
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), 4, ncclFloat32), 1u);
    // At most the init block cap.
    mock.comm.ddaFabricMaxBlocks = 48;
    EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock.get(), big / sizeof(float), ncclFloat32), 48u);
}

// ---------------------------------------------------------------------------
// AllReduce
// ---------------------------------------------------------------------------

TEST_F(DdaFabricEligibilityTest, AllReduce_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_EligibleBfloat16)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_UnsupportedOp)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclProd));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_ZeroCount)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_UnalignedCount)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_ScratchTooSmall)
{
    mockComm_.comm.ddaScratchBytes = 8;
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_MinRanksEligible)
{
    mockComm_.comm.nRanks = 2;
    EXPECT_TRUE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

// Above the flat/tree threshold (256KB) the two-shot path requires count to be
// divisible by nRanks with a 16-byte-aligned per-rank slice. count=131072
// (512KB f32, nRanks=8) satisfies both.
TEST_F(DdaFabricEligibilityTest, AllReduce_TreePathEligible)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 131072, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduce_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclAllReduceDdaFabric(sendbuff_,
                                     recvbuff_,
                                     4,
                                     ncclInt32,
                                     ncclSum,
                                     mockComm_.get(),
                                     nullptr),
              ncclInvalidArgument);
}

// ---------------------------------------------------------------------------
// AllReduce LL
//
// One gate fronts both LL tiers: ncclAllReduceDdaFabricLLEligible reports
// whether the one-shot or the two-shot variant claims the message. Both are
// enabled by DDA_LL and each carries its own threshold on the total message
// size, with one-shot tested first.
//
// These run under the default parameter values -- DDA_LL=1, a 1 MiB
// DDA_LL_ONESHOT_THRESHOLD and a 2 MiB DDA_LL_TWOSHOT_THRESHOLD, which gfx1250
// raises to nRanks x 1 MiB from 8 ranks -- so sizes above 1 MiB are claimed by
// the two-shot tier, which is what makes the tier split observable from here. They deliberately do not setenv:
// RCCL_PARAM caches on first read, and the NCCL_NO_CACHE opt-out is resolved once
// per process, so a test that changed a threshold would depend on being the first
// in the binary to touch it. Two guards stay out of reach as a result: the
// one-shot slot and the two-shot half-slot bound sit above the thresholds, so
// both are masked by the thresholds and belong to a multi-rank run.
// ---------------------------------------------------------------------------

TEST_F(DdaFabricEligibilityTest, AllReduceLL_NullComm)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_MissingFabricResources)
{
    mockComm_.setFabricResourcesPresent(false);
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_MissingScratch)
{
    mockComm_.comm.ddaRegionLL.self = nullptr;
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_ZeroCount)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_UnsupportedOp)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclProd));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32, ncclSum));
}

// Both tiers store a 16-byte LL line at a time, so one-shot requires the message
// to be a multiple of 16 bytes and two-shot requires that of each shard. One float
// is 4 bytes, so a single element satisfies neither.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_UnalignedBytes)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1, ncclFloat32, ncclSum));
}

// 8 bytes is a whole number of 8-byte payload packets but not a whole number of
// 16-byte lines, so it is the size that separates the line rule from the packet
// rule: one-shot rejects it on bytes % 16, and two-shot on a 1-byte shard.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_PacketButNotLineMultiple)
{
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 2, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_TooFewRanks)
{
    mockComm_.comm.nRanks = 1;
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_MinRanksEligible)
{
    mockComm_.comm.nRanks = 2;
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

// The staging footprint scales with nRanks, so the widest comm is also the one
// that has to still fit the scratch.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_ScratchTooSmall)
{
    mockComm_.comm.ddaRegionLL.bytes = 8;
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_EligibleFloat16)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL_EligibleBfloat16)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16, ncclSum));
}

// 262144 floats is exactly the default 1 MiB DDA_LL_ONESHOT_THRESHOLD, which the
// tier takes with <=.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_AtOneShotThresholdEligible)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 262144, ncclFloat32, ncclSum));
}

// 262176 floats is 1 MiB + 128 bytes: past the one-shot threshold, so one-shot
// cannot be what accepts it, and a multiple of 16 * nRanks so the shard satisfies
// the two-shot shape rules. Accepting it is the two-shot tier serving the range
// above the one-shot threshold.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_TwoShotClaimsPastOneShotThreshold)
{
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 262176, ncclFloat32, ncclSum));
}

// 524288 floats is exactly the default 2 MiB DDA_LL_TWOSHOT_THRESHOLD, the top
// of the LL range on a comm below gfx1250's rank-scaled range, which the tier takes with <=.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_AtTwoShotThresholdEligible)
{
    mockComm_.comm.nRanks = 4;
    EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 524288, ncclFloat32, ncclSum));
}

// 128 bytes past the two-shot threshold: neither LL tier claims it and the message
// falls through to LL128 / Simple. The count stays a multiple of 16 * nRanks so
// the rejection is attributable to the threshold and not to the shard shape rules.
// Four ranks: below gfx1250's rank-scaled range, so the 2 MiB env default applies.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_PastBothThresholds)
{
    mockComm_.comm.nRanks = 4;
    // DDA_LL_TWOSHOT_THRESHOLD default 2 MiB; use 524320 float32 (~2.1 MiB)
    // so both one-shot (1 MiB) and two-shot (2 MiB) limits are exceeded.
    EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 524320, ncclFloat32, ncclSum));
}

// gfx1250 does not rank-scale the AllReduce LL tier (ddaLLMaxPerRank is 0; peer-parallel
// LL128 runs above the 1 MiB one-shot), so two-shot stays at the DDA_LL_TWOSHOT_THRESHOLD
// default of 2 MiB at every rank count.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_TwoShotDoesNotScaleWithRanks)
{
    constexpr size_t kTwoShotCapBytes = 2ULL * 1024 * 1024;
    for (int nRanks : {8, 16})
    {
        mockComm_.comm.nRanks = nRanks;
        EXPECT_EQ(rcclDdaLLTwoShotThreshold(mockComm_.get()), kTwoShotCapBytes) << nRanks;
        const size_t capFloats = kTwoShotCapBytes / sizeof(float);
        EXPECT_TRUE(ddaLLArTwoShotEligible(
            mockComm_.get(), sendbuff_, recvbuff_, capFloats, ncclFloat32, ncclSum)) << nRanks;
        EXPECT_FALSE(ddaLLArTwoShotEligible(
            mockComm_.get(), sendbuff_, recvbuff_, capFloats + 4 * nRanks, ncclFloat32, ncclSum)) << nRanks;
    }
}

// The gate above only reports the disjunction of the two tiers. These call each
// per-variant predicate directly, so a tier can be pinned without the other
// masking it, and assert the complementary tier to show which one owns the size.

// 16 bytes is inside the one-shot threshold and a whole line, so one-shot takes
// it; a quarter of it is a 4-byte shard, which is not, so two-shot cannot.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_OneShotEligible)
{
    mockComm_.comm.nRanks = 4;
    EXPECT_TRUE(ddaLLArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
    EXPECT_FALSE(ddaLLArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

// 262160 floats is 1 MiB + 64 bytes: past the one-shot threshold, so that tier
// declines, while the 262160-byte shard is a whole number of lines and within the
// slot's payload capacity, so two-shot takes it.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_TwoShotEligible)
{
    mockComm_.comm.nRanks = 4;
    EXPECT_TRUE(ddaLLArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 262160, ncclFloat32, ncclSum));
    EXPECT_FALSE(ddaLLArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 262160, ncclFloat32, ncclSum));
}

// The shard is carved out of the byte count, so 32 halves (64 bytes) divide evenly
// across 4 ranks but 33 (66 bytes) do not. The pair differs only in that, which is
// what makes the rejection attributable to the divisibility guard rather than to
// the 16-byte rule that follows it.
TEST_F(DdaFabricEligibilityTest, AllReduceLL_TwoShotRejectsUnevenShard)
{
    mockComm_.comm.nRanks = 4;
    EXPECT_TRUE(ddaLLArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 32, ncclFloat16, ncclSum));
    EXPECT_FALSE(ddaLLArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 33, ncclFloat16, ncclSum));
}

// ---------------------------------------------------------------------------
// AllReduce LL128
//
// Two more tiers behind the same gate, tested through their per-variant
// predicates so neither masks the other. They differ from the LL tiers in where
// the size cap comes from: a slot is carved out of the LL128 scratch region at
// run time (half the region per bank, split across ranks, floored to whole
// slices) rather than fixed by a constant. So unlike the LL bounds, this one is
// reachable from a unit test by shrinking comm.ddaRegionLL128.bytes, and the
// helpers below size the region to hold an exact number of slices.
//
// Sizes are derived from kDdaLL128DataBytesPerSlice / kDdaLL128WireBytesPerSlice
// rather than written out, so these keep testing the same boundary if the
// per-thread register width (and with it the slice size) is retuned.
// ---------------------------------------------------------------------------

namespace
{
// Scratch that gives each rank a slot of exactly `slices` slices. Two banks, so
// the scratch is twice a bank; ddaBankSize halves it back.
size_t scratchForOneShotSlices(int nRanks, size_t slices)
{
    return 2 * static_cast<size_t>(nRanks) * slices *
           static_cast<size_t>(dda::common::kDdaLL128WireBytesPerSlice);
}

// Same, for two-shot: a bank carries two staging areas, so it takes twice the
// scratch to give each rank a slot of `slices`.
size_t scratchForTwoShotSlices(int nRanks, size_t slices)
{
    return 2 * scratchForOneShotSlices(nRanks, slices);
}

size_t payloadBytesForSlices(size_t slices)
{
    return slices * static_cast<size_t>(dda::common::kDdaLL128DataBytesPerSlice);
}
} // namespace

TEST_F(DdaFabricEligibilityTest, AllReduceLL128OneShot_EligibleFloat32)
{
    EXPECT_TRUE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

// The wire moves whole 16-byte chunks with no chunk straddling a line, so a
// message that is not a multiple of 16 bytes has nowhere to put the remainder.
// One float is 4 bytes.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128OneShot_UnalignedBytes)
{
    EXPECT_FALSE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1, ncclFloat32, ncclSum));
}

// Buffer alignment differs between ranks, and every rank has to pick the same tier, so it never changes eligibility:
// a misaligned rank's launcher takes the kernels' unaligned user-buffer access instead.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128OneShot_UnalignedBuffersStayEligible)
{
    ASSERT_TRUE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
    for (uintptr_t offset : {1, 4, 8}) {
        void* sendMis = static_cast<char*>(sendbuff_) + offset;
        void* recvMis = static_cast<char*>(recvbuff_) + offset;
        EXPECT_TRUE(ddaLL128ArOneShotEligible(
            mockComm_.get(), sendMis, recvbuff_, 4, ncclFloat32, ncclSum)) << "offset " << offset;
        EXPECT_TRUE(ddaLL128ArOneShotEligible(
            mockComm_.get(), sendbuff_, recvMis, 4, ncclFloat32, ncclSum)) << "offset " << offset;
    }
}

// A scratch too small to give each rank even one slice floors the slot stride to
// zero, which takes the tier out rather than dividing by it.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128OneShot_ScratchTooSmallForOneSlice)
{
    mockComm_.comm.ddaRegionLL128.bytes = 8;
    EXPECT_FALSE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

// The whole message has to fit one slot, so a scratch sized for four slices per
// rank accepts exactly four slices of payload.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128OneShot_AtSlotCapacityEligible)
{
    constexpr size_t kSlices    = 4;
    const int        nRanks     = mockComm_.comm.nRanks;
    mockComm_.comm.ddaRegionLL128.bytes = scratchForOneShotSlices(nRanks, kSlices);

    const size_t count = payloadBytesForSlices(kSlices) / sizeof(float);
    EXPECT_TRUE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32, ncclSum));
}

// One 16-byte chunk past that capacity spills into a fifth slice, which the slot
// cannot hold. The pair differs only in that chunk, so the rejection is
// attributable to the slot bound and not to the threshold or the shape rules.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128OneShot_OverSlotCapacityRejected)
{
    constexpr size_t kSlices    = 4;
    const int        nRanks     = mockComm_.comm.nRanks;
    mockComm_.comm.ddaRegionLL128.bytes = scratchForOneShotSlices(nRanks, kSlices);

    const size_t count = (payloadBytesForSlices(kSlices) + 16) / sizeof(float);
    EXPECT_FALSE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32, ncclSum));
}

// Two-shot carves one shard per rank out of the byte count, so the count has to
// divide across the ranks before anything else is checked. 20 bytes does not
// divide across 8.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128TwoShot_ShardNotDivisibleByRanks)
{
    mockComm_.comm.nRanks = 8;
    EXPECT_FALSE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 5, ncclFloat32, ncclSum));
}

// The 16-byte rule applies to the shard, not the message: 32 floats divide evenly
// across 8 ranks but leave a 16-byte shard, while 8 floats leave 4 bytes.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128TwoShot_ShardUnaligned)
{
    mockComm_.comm.nRanks = 8;
    EXPECT_TRUE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 32, ncclFloat32, ncclSum));
    EXPECT_FALSE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat32, ncclSum));
}

// As in the one-shot, buffer alignment never changes eligibility.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128TwoShot_UnalignedBuffersStayEligible)
{
    mockComm_.comm.nRanks = 8;
    ASSERT_TRUE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 32, ncclFloat32, ncclSum));
    for (uintptr_t offset : {1, 4, 8}) {
        void* sendMis = static_cast<char*>(sendbuff_) + offset;
        void* recvMis = static_cast<char*>(recvbuff_) + offset;
        EXPECT_TRUE(ddaLL128ArTwoShotEligible(
            mockComm_.get(), sendMis, recvbuff_, 32, ncclFloat32, ncclSum)) << "offset " << offset;
        EXPECT_TRUE(ddaLL128ArTwoShotEligible(
            mockComm_.get(), sendbuff_, recvMis, 32, ncclFloat32, ncclSum)) << "offset " << offset;
    }
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL128TwoShot_EligibleBfloat16)
{
    mockComm_.comm.nRanks = 8;
    // 128 bytes over 8 ranks is a 16-byte shard, the smallest legal one.
    EXPECT_TRUE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 64, ncclBfloat16, ncclSum));
}

// A two-shot slot holds half what a one-shot slot does, because a bank has to
// carry two staging areas instead of one. Only the shard has to fit, though, so
// on the same scratch the tier still reaches nRanks/2 times further overall:
// here one-shot tops out at eight slices of message and two-shot takes four
// slices per rank.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128TwoShot_HalvedSlotStillReachesFurther)
{
    constexpr size_t kShardSlices = 4;
    const int        nRanks       = mockComm_.comm.nRanks;
    mockComm_.comm.ddaRegionLL128.bytes = scratchForTwoShotSlices(nRanks, kShardSlices);

    const size_t shardBytes = payloadBytesForSlices(kShardSlices);
    const size_t count      = shardBytes * static_cast<size_t>(nRanks) / sizeof(float);

    EXPECT_TRUE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32, ncclSum));
    // The same scratch gives one-shot a slot of 2 * kShardSlices, so the whole
    // message is well past what it can stage.
    EXPECT_FALSE(ddaLL128ArOneShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, count, ncclFloat32, ncclSum));
}

// ncclAllReduceDdaFabricLL128Eligible threshold tests: at-cap and past-cap.
// These call the shape-eligibility function directly, which applies the one-shot and
// two-shot ceilings but not the tier's ddaLL128Max. 32 MiB was gfx1250's
// ddaLL128Max[AllReduce] when these were written; the probe size is kept as an
// in-range point.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128_AtCapEligible)
{
    // 32 MiB / 4 bytes = 8388608 float32
    EXPECT_TRUE(ncclAllReduceDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8388608, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, AllReduceLL128_PastCapRejected)
{
    // 8388610 * 4 = 33554440 bytes = 32 MiB + 8 bytes; %8 == 0
    EXPECT_FALSE(ncclAllReduceDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8388610, ncclFloat32, ncclSum));
}

// gfx1250's two-shot runs to its AllReduce LL128 tier cap, 128 MiB; gfx950 has no
// LL128 tier and keeps RCCL_DDA_LL128_TWOSHOT_THRESHOLD's 64 MiB default. The fixture's
// scratch never limits the shard, so only the ceiling can reject. The cap + 128 bytes
// still leaves a 16-byte-aligned shard at 8 ranks, so the shard rule does not reject it.
TEST_F(DdaFabricEligibilityTest, AllReduceLL128TwoShot_CeilingFromArchTable)
{
    mockComm_.comm.nRanks = 8;
    EXPECT_TRUE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 33554432, ncclFloat32, ncclSum));
    EXPECT_FALSE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 33554464, ncclFloat32, ncclSum));

    mockComm_.comm.archName = const_cast<char*>("gfx950");
    EXPECT_TRUE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 16777216, ncclFloat32, ncclSum));
    EXPECT_FALSE(ddaLL128ArTwoShotEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 16777248, ncclFloat32, ncclSum));
}

// The VMM AllReduce launch uses the rank-scaled block count: 128 blocks at 8 ranks and
// 64 at 32 for a message large enough to fill every block, from a 256-block init cap.
TEST_F(DdaFabricEligibilityTest, AllReduceVmm_BlocksFollowRankBudget)
{
    const size_t count = 64u * 1024u * 1024u;  // 256 MiB of float32
    ASSERT_GE(mockComm_.comm.ddaFabricMaxBlocks, 128);
    mockComm_.comm.nRanks = 8;
    EXPECT_EQ(ncclAllReduceDdaFabricBlocks(mockComm_.get(), count, ncclFloat32), 128u);
    mockComm_.comm.nRanks = 32;
    EXPECT_EQ(ncclAllReduceDdaFabricBlocks(mockComm_.get(), count, ncclFloat32), 64u);
}

// ---------------------------------------------------------------------------
// AllToAll
// ---------------------------------------------------------------------------

TEST_F(DdaFabricEligibilityTest, AllToAll_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllToAllDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllToAll_ZeroCount)
{
    EXPECT_FALSE(ncclAllToAllDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllToAll_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllToAllDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32));
}

// Scratch must hold count*nRanks elements (the full exchange), not just count.
TEST_F(DdaFabricEligibilityTest, AllToAll_ScratchTooSmallForTotal)
{
    mockComm_.comm.ddaScratchBytes = 64;
    EXPECT_FALSE(ncclAllToAllDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllToAll_UnalignedCount)
{
    EXPECT_FALSE(ncclAllToAllDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32));
}

TEST_F(DdaFabricEligibilityTest, AllToAll_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclAllToAllDdaFabric(
                  sendbuff_, recvbuff_, 4, ncclInt32, mockComm_.get(), nullptr),
              ncclInvalidArgument);
}

// ---------------------------------------------------------------------------
// ReduceScatter
// ---------------------------------------------------------------------------

TEST_F(DdaFabricEligibilityTest, ReduceScatter_EligibleFloat32)
{
    EXPECT_TRUE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_UnsupportedOp)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclMax));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_ZeroCount)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32, ncclSum));
}

// recvcount=3 keeps the total (recvcount*nRanks) 16-byte aligned but leaves the
// per-rank slice unaligned, exercising the per-rank alignment guard.
TEST_F(DdaFabricEligibilityTest, ReduceScatter_PerRankUnaligned)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_ScratchTooSmall)
{
    mockComm_.comm.ddaScratchBytes = 64;
    EXPECT_FALSE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclReduceScatterDdaFabricEligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricEligibilityTest, ReduceScatter_InvalidDatatypeDispatch)
{
    EXPECT_EQ(ncclReduceScatterDdaFabric(sendbuff_,
                                         recvbuff_,
                                         4,
                                         ncclInt32,
                                         ncclSum,
                                         mockComm_.get(),
                                         nullptr),
              ncclInvalidArgument);
}

// ---------------------------------------------------------------------------
// AllGather LL128
// ---------------------------------------------------------------------------

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_EligibleFloat32)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_EligibleFloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_EligibleBfloat16)
{
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_NullComm)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_MissingFabricResources)
{
    mockComm_.setFabricResourcesPresent(false);
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// The kernel derives its flag from a per-block epoch cell, so the path is only
// reachable once fabric init has allocated the array.
TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_MissingEpochCells)
{
    mockComm_.comm.ddaLLEpochDev = nullptr;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_EmptyEpochArray)
{
    mockComm_.comm.ddaLLEpochLen = 0;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_ZeroCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_TooFewRanks)
{
    mockComm_.comm.nRanks = 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// 3 floats is 12B, so the per-rank payload is not a whole number of 16B chunks.
TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_UnalignedCount)
{
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 3, ncclFloat32));
}

// Buffer alignment differs between ranks, and every rank has to pick the same tier, so it never changes eligibility.
TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_UnalignedBuffersStayEligible)
{
    ASSERT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
    for (uintptr_t offset : {1, 4, 8}) {
        void* sendMis = static_cast<char*>(sendbuff_) + offset;
        void* recvMis = static_cast<char*>(recvbuff_) + offset;
        EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
            mockComm_.get(), sendMis, recvbuff_, 4, ncclFloat32)) << "offset " << offset;
        EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
            mockComm_.get(), sendbuff_, recvMis, 4, ncclFloat32)) << "offset " << offset;
    }
}

// The cap is derived from the scratch rather than fixed, so shrinking the
// allocation to 1 MiB still leaves a 32-slice slot that a small message fits in.
TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_PerRankSlotWithSmallScratch)
{
    mockComm_.comm.ddaRegionLL128.bytes = 1 * 1024 * 1024;  // 32 slices at 8 ranks
    ASSERT_GT(ddaLL128AGPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL128.bytes),
              4u * sizeof(float));
    EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

// One 16B chunk past the cap: still alignment-legal, but a partial trailing
// slice would run into the next rank's slot.
TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_PerRankSlotOverflow)
{
    mockComm_.comm.ddaRegionLL128.bytes = 1 * 1024 * 1024;
    const size_t capBytes =
        ddaLL128AGPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL128.bytes);
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, (capBytes + 16) / sizeof(float), ncclFloat32));
}

// Below 2 banks * nRanks * 2 KiB the slot holds zero whole slices, so the cap is
// zero and nothing fits.
TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_ScratchTooSmallForOneSlice)
{
    mockComm_.comm.ddaRegionLL128.bytes = 16 * 1024;
    ASSERT_EQ(ddaLL128AGPerRankCapBytes(mockComm_.comm.nRanks, mockComm_.comm.ddaRegionLL128.bytes), 0u);
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32));
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_AtThresholdEligible)
{
    // fixture sets archName="gfx1250": 128 MiB at 8 ranks, 256 MiB (clipped) at 16
    for (int nRanks : {8, 16})
    {
        mockComm_.comm.nRanks = nRanks;
        const size_t totalCap = rcclDdaLL128Threshold(mockComm_.get(), ncclFuncAllGather);
        EXPECT_EQ(totalCap, (nRanks == 8 ? 128u : 256u) * 1024u * 1024u) << nRanks;
        const size_t perRankBytes = totalCap / (size_t)nRanks;
        EXPECT_TRUE(ncclAllGatherDdaFabricLL128Eligible(
            mockComm_.get(), sendbuff_, recvbuff_, perRankBytes / sizeof(float), ncclFloat32)) << nRanks;
    }
}

TEST_F(DdaFabricLL128EligibilityTest, AllGatherLL128_PastThresholdRejected)
{
    const size_t totalCap = rcclDdaLL128Threshold(mockComm_.get(), ncclFuncAllGather);
    const size_t perRankBytes = totalCap / (size_t)mockComm_.comm.nRanks + 16;
    EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, perRankBytes / sizeof(float), ncclFloat32));
}

// ---------------------------------------------------------------------------
// ReduceScatter LL128
//
// Same warp-per-slice / scratch-derived slot geometry as the all-reduce LL128
// one-shot tier. Eligibility is gated on 16-byte alignment, the arch-table
// total-message cap, and whether the shard fits one rank's slot.
// ---------------------------------------------------------------------------

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_EligibleFloat32)
{
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_UnalignedBytes)
{
    // 8 bytes: the old `% 8` gate accepted this, the 16-byte wire rule rejects it.
    // recvcount=1 (4 bytes) was rejected by both, so it did not pin the new rule.
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 2, ncclFloat32, ncclSum));
}

// Buffer alignment differs between ranks, and every rank has to pick the same tier, so it never changes eligibility.
TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_UnalignedBuffersStayEligible)
{
    ASSERT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
    for (uintptr_t offset : {1, 4, 8}) {
        void* sendMis = static_cast<char*>(sendbuff_) + offset;
        void* recvMis = static_cast<char*>(recvbuff_) + offset;
        EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
            mockComm_.get(), sendMis, recvbuff_, 4, ncclFloat32, ncclSum)) << "offset " << offset;
        EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
            mockComm_.get(), sendbuff_, recvMis, 4, ncclFloat32, ncclSum)) << "offset " << offset;
    }
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_MissingEpochCells)
{
    mockComm_.comm.ddaLLEpochDev = nullptr;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_ScratchTooSmallForOneSlice)
{
    mockComm_.comm.ddaRegionLL128.bytes = 8;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_AtSlotCapacityEligible)
{
    constexpr size_t kSlices = 4;
    const int        nRanks  = mockComm_.comm.nRanks;
    mockComm_.comm.ddaRegionLL128.bytes = scratchForOneShotSlices(nRanks, kSlices);

    const size_t recvcount = payloadBytesForSlices(kSlices) / sizeof(float);
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, recvcount, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_OverSlotCapacityRejected)
{
    constexpr size_t kSlices = 4;
    const int        nRanks  = mockComm_.comm.nRanks;
    mockComm_.comm.ddaRegionLL128.bytes = scratchForOneShotSlices(nRanks, kSlices);

    const size_t recvcount = (payloadBytesForSlices(kSlices) + 16) / sizeof(float);
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, recvcount, ncclFloat32, ncclSum));
}

// gfx1250 on this 8-rank comm: ReduceScatter LL is the 1 MiB table total (rank-scaled only
// from 32 ranks) and LL128 is nRanks x 32 MiB, clipped to 256 MiB. The selector checks LL
// first, so LL128 owns messages above the LL cap through 256 MiB.
TEST_F(DdaFabricEligibilityTest, ReduceScatter_Gfx1250DefaultThresholds)
{
    constexpr size_t kLlCap    = 1ULL * 1024 * 1024;
    constexpr size_t kLl128Cap = 256ULL * 1024 * 1024;
    EXPECT_EQ(rcclDdaLLThreshold(mockComm_.get(), ncclFuncReduceScatter), kLlCap);
    EXPECT_EQ(rcclDdaLL128Threshold(mockComm_.get(), ncclFuncReduceScatter), kLl128Cap);
    EXPECT_LT(kLlCap, kLl128Cap);
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_EligibleFloat16)
{
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclFloat16, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_EligibleBfloat16)
{
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 8, ncclBfloat16, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_UnsupportedDatatype)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclInt32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_UnsupportedOp)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclProd));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_NullComm)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        nullptr, sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_MissingBootstrap)
{
    mockComm_.comm.bootstrap = nullptr;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_MissingFabricResources)
{
    mockComm_.setFabricResourcesPresent(false);
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_EmptyEpochArray)
{
    mockComm_.comm.ddaLLEpochLen = 0;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_ZeroCount)
{
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 0, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_TooFewRanks)
{
    mockComm_.comm.nRanks = 1;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_TooManyRanks)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks + 1;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_MaxRanksEligible)
{
    mockComm_.comm.nRanks = dda::common::kDdaMaxNranks;
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 4, ncclFloat32, ncclSum));
}

// 16 MiB total is above the 1 MiB LL cap and inside the 256 MiB LL128 cap.
TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_AboveLlCapWithinLl128Cap)
{
    constexpr size_t totalBytes = 16ULL * 1024 * 1024;
    ASSERT_GT(totalBytes, rcclDdaLLThreshold(mockComm_.get(), ncclFuncReduceScatter));
    ASSERT_LE(totalBytes, rcclDdaLL128Threshold(mockComm_.get(), ncclFuncReduceScatter));
    const size_t shardBytes = totalBytes / static_cast<size_t>(mockComm_.comm.nRanks);
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, shardBytes / sizeof(float), ncclFloat32, ncclSum));
}

// The ReduceScatter cap is read after nRanks changes. Below rankScaledMinRanks it is the table total (224 MiB), and
// from 8 ranks it is nRanks times the 32 MiB per-rank entry, clipped to 256 MiB. The LL128 region is left unbounded so
// the threshold, not the region, is the limit under test.
TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_AtThresholdEligible)
{
    const int savedRanks = mockComm_.comm.nRanks;
    for (int nRanks : {2, 4, 8, 16})
    {
        mockComm_.comm.nRanks = nRanks;
        const size_t totalCap = rcclDdaLL128Threshold(mockComm_.get(), ncclFuncReduceScatter);
        // Below 8 ranks the cap is the 224 MiB table total; from 8 ranks it is nRanks x 32 MiB, clipped to 256 MiB.
        // Reading the cap before this assignment would check a 128 MiB shard here instead of the 112 MiB 2-rank shard.
        const size_t expected = nRanks < 8 ? 224ULL * 1024 * 1024
                                           : std::min(static_cast<size_t>(nRanks) * 32 * 1024 * 1024,
                                                      static_cast<size_t>(256) * 1024 * 1024);
        EXPECT_EQ(totalCap, expected) << "nRanks=" << nRanks;
        const size_t shardBytes = totalCap / static_cast<size_t>(nRanks);
        ASSERT_EQ(shardBytes % 16, 0u);
        EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
            mockComm_.get(), sendbuff_, recvbuff_, shardBytes / sizeof(float), ncclFloat32, ncclSum))
            << "nRanks=" << nRanks;
    }
    mockComm_.comm.nRanks = savedRanks;
}

// A 64 MiB LL128 region cannot hold the table's 112 MiB 2-rank shard, so the tier falls back instead of running past
// its region; the default 576 MiB region holds it.
TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_SmallRegionRejectsShardPastRegion)
{
    const int savedRanks = mockComm_.comm.nRanks;
    mockComm_.comm.nRanks = 2;
    const size_t shardBytes = rcclDdaLL128Threshold(mockComm_.get(), ncclFuncReduceScatter) / 2;
    mockComm_.comm.ddaRegionLL128.bytes = 64ULL * 1024 * 1024;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, shardBytes / sizeof(float), ncclFloat32, ncclSum));
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, 1024, ncclFloat32, ncclSum));
    mockComm_.comm.ddaRegionLL128.bytes = 576ULL * 1024 * 1024;
    EXPECT_TRUE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, shardBytes / sizeof(float), ncclFloat32, ncclSum));
    mockComm_.comm.nRanks = savedRanks;
}

TEST_F(DdaFabricLL128EligibilityTest, ReduceScatterLL128_PastThresholdRejected)
{
    const size_t totalCap   = rcclDdaLL128Threshold(mockComm_.get(), ncclFuncReduceScatter);
    const size_t shardBytes = totalCap / (size_t)mockComm_.comm.nRanks + 16;
    EXPECT_FALSE(ncclReduceScatterDdaFabricLL128Eligible(
        mockComm_.get(), sendbuff_, recvbuff_, shardBytes / sizeof(float), ncclFloat32, ncclSum));
}

// The per-rank slot comes from the bank, as for the other LL tiers: an 8 MiB LL region (a 4 MiB bank) gives 512 KiB of
// payload per rank at 4 ranks and 256 KiB at 8. Bank 1 starts at bankSize.
TEST_F(DdaFabricEligibilityTest, ReduceScatterLL_ShardMustFitItsBankDerivedSlot)
{
    const size_t region = 8u << 20;
    const size_t bankSize = dda::common::ddaBankSize(region);
    mockComm_.comm.ddaRegionLL.bytes = region;
    for (const int nRanks : {4, 8}) {
        mockComm_.comm.nRanks = nRanks;
        const size_t slotBytes = dda::common::ddaLLPeerSlotPkts(bankSize, nRanks) * 8;
        ASSERT_EQ(slotBytes, (size_t)(2u << 20) / nRanks) << "nRanks=" << nRanks;
        EXPECT_TRUE(ncclReduceScatterDdaFabricLLEligible(
            mockComm_.get(), sendbuff_, recvbuff_, slotBytes / sizeof(float), ncclFloat32, ncclSum))
            << "nRanks=" << nRanks;
        EXPECT_FALSE(ncclReduceScatterDdaFabricLLEligible(
            mockComm_.get(), sendbuff_, recvbuff_, (slotBytes + 16) / sizeof(float), ncclFloat32, ncclSum))
            << "nRanks=" << nRanks;
    }
    const size_t pktBytes = sizeof(dda::common::LLPacket16);
    EXPECT_EQ(dda::common::ddaLLRsBankOffsetPkts(1, bankSize), bankSize / pktBytes);
    EXPECT_EQ(dda::common::ddaLLRsBankOffsetPkts(0, bankSize), 0u);
}

// ---------------------------------------------------------------------------
// fp8
//
// On gfx1250 both fp8 formats are admitted wherever the float types are: summed
// by the reducing collectives and moved as bytes by AllGather and AlltoAll. Any
// other arch rejects them. One line meets every one-shot tier's shape rules; the
// two-shot tiers need a line per rank.
//
// The SIMPLE dispatchers are driven with the fabric resources absent. The typed
// launcher then returns ncclInvalidUsage before launching anything, which a
// datatype the dispatcher does not route (ncclInvalidArgument) cannot reach.
// The LL and LL128 launchers have no such guard, so fp8 dispatch on those tiers
// is covered by DdaFp8MPITests.cpp.
// ---------------------------------------------------------------------------

TEST_F(DdaFabricEligibilityTest, DatatypeSupportAdmitsFp8OnlyOnGfx1250)
{
    ncclComm* comm = mockComm_.get();
    for (const char* arch : {"gfx1250", "gfx950", "gfx942"})
    {
        comm->archName = const_cast<char*>(arch);
        for (ncclDataType_t datatype : {ncclFloat32, ncclFloat16, ncclBfloat16})
            EXPECT_TRUE(rcclDdaDatatypeSupported(comm, datatype)) << arch << ", datatype " << datatype;
        for (ncclDataType_t datatype : kDdaFp8Types)
            EXPECT_EQ(rcclDdaDatatypeSupported(comm, datatype), std::string(arch) == "gfx1250")
                << arch << ", datatype " << datatype;
        for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclFloat64})
            EXPECT_FALSE(rcclDdaDatatypeSupported(comm, datatype)) << arch << ", datatype " << datatype;
    }
    for (ncclDataType_t datatype : kDdaFp8Types)
        EXPECT_FALSE(rcclDdaDatatypeSupported(nullptr, datatype)) << "null comm, datatype " << datatype;
}

TEST_F(DdaFabricEligibilityTest, GatesAdmitFp8OnlyOnGfx1250)
{
    const size_t                              line  = kDdaFp8LineCount;
    const size_t                              shard = kDdaFp8LineCount * static_cast<size_t>(mockComm_.comm.nRanks);
    const std::initializer_list<DdaGateCase> gates = {
        {"AllGather", ddaGateIgnoringOp<ncclAllGatherDdaFabricEligible>, line},
        {"AllGather LL", ddaGateIgnoringOp<ncclAllGatherDdaFabricLLEligible>, line},
        {"AllReduce", ncclAllReduceDdaFabricEligible, line},
        {"AllReduce LL one-shot", ddaLLArOneShotEligible, line},
        {"AllReduce LL two-shot", ddaLLArTwoShotEligible, shard},
        {"AllReduce LL128 one-shot", ddaLL128ArOneShotEligible, line},
        {"AllReduce LL128 two-shot", ddaLL128ArTwoShotEligible, shard},
        {"AlltoAll", ddaGateIgnoringOp<ncclAllToAllDdaFabricEligible>, line},
        {"AlltoAll LL", ddaGateIgnoringOp<ncclAllToAllDdaFabricLLEligible>, line},
        {"ReduceScatter", ncclReduceScatterDdaFabricEligible, line},
        {"ReduceScatter LL", ncclReduceScatterDdaFabricLLEligible, line},
    };
    expectDdaGates(gates, kDdaFp8Types, /*expected=*/true, mockComm_.get(), sendbuff_, recvbuff_);

    // Same comm reporting another arch. Wherever that arch's tables still admit
    // fp16, fp8 must be turned away by the arch gate.
    mockComm_.comm.archName = const_cast<char*>("gfx950");
    int checked = 0;
    for (const DdaGateCase& c : gates)
    {
        if (!c.gate(mockComm_.get(), sendbuff_, recvbuff_, c.count, ncclFloat16, ncclSum))
            continue;
        ++checked;
        for (ncclDataType_t datatype : kDdaFp8Types)
            EXPECT_FALSE(c.gate(mockComm_.get(), sendbuff_, recvbuff_, c.count, datatype, ncclSum))
                << c.name << " on gfx950, datatype " << datatype;
    }
    EXPECT_GT(checked, 0);
}

TEST_F(DdaFabricLL128EligibilityTest, GatesAdmitFp8)
{
    expectDdaGates(
        {
            {"AllGather LL128", ddaGateIgnoringOp<ncclAllGatherDdaFabricLL128Eligible>,
             kDdaFp8LineCount},
            {"AlltoAll LL128", ddaGateIgnoringOp<ncclAllToAllDdaFabricLL128Eligible>,
             kDdaFp8LineCount},
            {"ReduceScatter LL128", ncclReduceScatterDdaFabricLL128Eligible, kDdaFp8LineCount},
        },
        kDdaFp8Types, /*expected=*/true, mockComm_.get(), sendbuff_, recvbuff_);
}

// The AllReduce LL128 gate evaluates the two-shot predicate once one-shot
// declines, so this rejects the datatype in both.
TEST_F(DdaFabricEligibilityTest, GatesRejectUnsupportedDatatype)
{
    expectDdaGates(
        {
            {"AllReduce LL128", ncclAllReduceDdaFabricLL128Eligible, 32},
            {"AlltoAll LL", ddaGateIgnoringOp<ncclAllToAllDdaFabricLLEligible>, 4},
            {"ReduceScatter LL", ncclReduceScatterDdaFabricLLEligible, 4},
        },
        {ncclInt32}, /*expected=*/false, mockComm_.get(), sendbuff_, recvbuff_);
}

TEST_F(DdaFabricLL128EligibilityTest, GatesRejectUnsupportedDatatype)
{
    expectDdaGates(
        {
            {"AlltoAll LL128", ddaGateIgnoringOp<ncclAllToAllDdaFabricLL128Eligible>, 4},
            {"ReduceScatter LL128", ncclReduceScatterDdaFabricLL128Eligible, 4},
        },
        {ncclInt32}, /*expected=*/false, mockComm_.get(), sendbuff_, recvbuff_);
}

TEST_F(DdaFabricEligibilityTest, LLDispatchRejectsUnsupportedDatatype)
{
    expectDdaLaunches(
        {
            {"AllGather LL", ddaLaunchIgnoringOp<ncclAllGatherDdaFabricLL>},
            {"AllGather LL128", ddaLaunchIgnoringOp<ncclAllGatherDdaFabricLL128>},
            {"AlltoAll LL", ddaLaunchIgnoringOp<ncclAllToAllDdaFabricLL>},
            {"AlltoAll LL128", ddaLaunchIgnoringOp<ncclAllToAllDdaFabricLL128>},
        },
        {ncclInt32}, 4, ncclInvalidArgument, mockComm_.get(), sendbuff_, recvbuff_);
}

TEST_F(DdaFabricEligibilityTest, Fp8DispatchReachesTypedLauncher)
{
    mockComm_.setFabricResourcesPresent(false);
    expectDdaLaunches(
        {
            {"AllGather", ddaLaunchIgnoringOp<ncclAllGatherDdaFabric>},
            {"AllReduce",
             [](const void* s, void* r, size_t n, ncclDataType_t t, ncclRedOp_t o, ncclComm* c, hipStream_t st) {
                 return ncclAllReduceDdaFabric(s, r, n, t, o, c, st);
             }},
            {"AlltoAll", ddaLaunchIgnoringOp<ncclAllToAllDdaFabric>},
            {"ReduceScatter", ncclReduceScatterDdaFabric},
        },
        kDdaFp8Types, kDdaFp8LineCount, ncclInvalidUsage, mockComm_.get(), sendbuff_, recvbuff_);
}

} // namespace RcclUnitTesting
