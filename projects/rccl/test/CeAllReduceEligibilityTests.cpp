/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "common/CeAllReduceTestHelpers.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
 
#include "ce_coll.h"
#include "collectives.h"
#include "dev_runtime.h"
#include "dev_runtime_internal.h"
#include "bitops.h"
#include "gtest/gtest.h"
#include "nccl.h"
#include "rccl_arch_thresholds.h"
#include "rccl_common.h"
#include "graph.h"
#include "rccl_decision.h"
#include "rocmwrap.h"

#include <chrono>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace RcclUnitTesting
{

class CeAllReduceEligibilityTest : public ::testing::Test
{
protected:
    CeAllReduceMockComm mockComm_;
};

TEST_F(CeAllReduceEligibilityTest, FuncToStringReturnsAllReduce)
{
    EXPECT_STREQ(ncclFuncToString(ncclFuncAllReduce), "AllReduce");
}

TEST_F(CeAllReduceEligibilityTest, CeImplementedReturnsFalseForUnsupportedCollectives)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range";

    EXPECT_FALSE(ncclCeImplemented(ncclFuncBroadcast, ncclDevSum, ncclFloat32));
    EXPECT_FALSE(ncclCeImplemented(ncclFuncReduce, ncclDevSum, ncclFloat32));
}

TEST_F(CeAllReduceEligibilityTest, CeImplementedReturnsTrueForAllReduceOnSupportedDriver)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range "
                        "(need ROCm >= 7.12 or 7.0.2.x backport [70051831, 70060000))";

    EXPECT_TRUE(ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, ncclFloat32));
}

TEST_F(CeAllReduceEligibilityTest, CeImplementedRejectsFp8AllReduceOnly)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range";

    EXPECT_FALSE(ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, ncclFloat8e4m3));
    EXPECT_FALSE(ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, ncclFloat8e5m2));
    EXPECT_FALSE(ncclCeAvailable(mockComm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat8e4m3,
                                 ncclSymSendRegRecvReg, nullptr, nullptr));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, ncclBfloat16));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncAllGather, ncclDevSum, ncclFloat8e4m3));
}

TEST_F(CeAllReduceEligibilityTest, CeAvailable_EligibleWithSymmetricSingleNode)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range";

    EXPECT_TRUE(ncclCeAvailable(mockComm_.get(),
                                ncclFuncAllReduce,
                                ncclDevSum,
                                ncclFloat32,
                                ncclSymSendRegRecvReg, nullptr, nullptr));
    EXPECT_TRUE(ncclCeAvailable(mockComm_.get(),
                                ncclFuncAllReduce,
                                ncclDevSum,
                                ncclFloat32,
                                ncclSymSendNonregRecvReg, nullptr, nullptr));
}

TEST_F(CeAllReduceEligibilityTest, CeAvailable_MultiNodeRejected)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range";

    mockComm_.comm.nNodes = 2;
    EXPECT_FALSE(ncclCeAvailable(mockComm_.get(),
                                 ncclFuncAllReduce,
                                 ncclDevSum,
                                 ncclFloat32,
                                 ncclSymSendRegRecvReg, nullptr, nullptr));
}

TEST_F(CeAllReduceEligibilityTest, CeAvailable_NoSymmetricSupportRejected)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range";

    mockComm_.comm.symmetricSupport = false;
    EXPECT_FALSE(ncclCeAvailable(mockComm_.get(),
                                 ncclFuncAllReduce,
                                 ncclDevSum,
                                 ncclFloat32,
                                 ncclSymSendRegRecvReg, nullptr, nullptr));
}

TEST_F(CeAllReduceEligibilityTest, CeAvailable_UnsupportedWindowRegistrationRejected)
{
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE driver not in supported range";

    EXPECT_FALSE(ncclCeAvailable(mockComm_.get(),
                                 ncclFuncAllReduce,
                                 ncclDevSum,
                                 ncclFloat32,
                                 ncclSymSendNonregRecvNonreg, nullptr, nullptr));
    EXPECT_FALSE(ncclCeAvailable(mockComm_.get(),
                                 ncclFuncAllReduce,
                                 ncclDevSum,
                                 ncclFloat32,
                                 ncclSymSendRegRecvNonreg, nullptr, nullptr));
}

TEST_F(CeAllReduceEligibilityTest, ChunkLayout_SmallMessageSingleChunk)
{
    constexpr int    nRanks = 4;
    constexpr size_t count  = 4096;

    // ncclCeAllReduce() only ever sees counts the eligibility gate accepted: an
    // exact multiple of nRanks, and no larger than the staging buffer.
    ASSERT_EQ(count % static_cast<size_t>(nRanks), 0u);
    ASSERT_LE(count * sizeof(float), kCeArMaxMsgBytesDefault);

    const size_t shardElems = count / nRanks;
    const size_t shardBytes = shardElems * sizeof(float);
    const size_t slotChunkBytes =
        ncclCeAllReduceSlotChunkBytes(ceAllReduceMaxChunkBytes(nRanks));

    // A shard this small fits one slot, so ncclCeAllReduce() sends it as a single
    // chunk and never enters the pipelined path.
    EXPECT_EQ(shardElems, 1024u);
    EXPECT_LE(shardBytes, slotChunkBytes);
}

// The host scatter addresses staging slots in bytes (rank * slotChunkBytes) while
// the reduce kernel addresses them in elements (rank * slotChunkElems). If those
// two strides disagree by even one byte, every rank but rank 0 reduces shifted
// data. kCeArMaxMsgBytesDefault / nRanks only divides evenly for power-of-2 rank
// counts, so those were the only ones that used to work.
TEST_F(CeAllReduceEligibilityTest, ChunkLayout_SlotStridesAgreeForAnyRankCount)
{
    const std::vector<int>    rankCounts   = {2, 3, 4, 5, 6, 7, 8, 12, 16, 24};
    const std::vector<size_t> elementSizes = {1, 2, 4, 8};

    for(int nRanks : rankCounts)
    {
        const size_t slotChunkBytes =
            ncclCeAllReduceSlotChunkBytes(ceAllReduceMaxChunkBytes(nRanks));
        SCOPED_TRACE("nRanks=" + std::to_string(nRanks));

        // Rank boundaries stay aligned for the kernel's 16B vector loads, and the
        // slots stay inside the buffer ncclCeInit() sized from the raw capacity.
        EXPECT_EQ(slotChunkBytes % 16, 0u);
        EXPECT_LE(slotChunkBytes, ceAllReduceMaxChunkBytes(nRanks));

        for(size_t eltSize : elementSizes)
        {
            // A slot holds a whole number of elements, so the byte view and the
            // element view describe the same stride.
            EXPECT_EQ((slotChunkBytes / eltSize) * eltSize, slotChunkBytes)
                << "eltSize=" << eltSize;
        }
    }
}

TEST_F(CeAllReduceEligibilityTest, ChunkLayout_LargeMessagePipelined)
{
    // A shard only spills past one slot when kCeArMaxMsgBytesDefault / nRanks is
    // not 16B-aligned, i.e. for a non-power-of-2 rank count at the message cap.
    constexpr int nRanks     = 6;
    const size_t  shardElems = ceAllReduceMaxChunkBytes(nRanks) / sizeof(float);
    const size_t  count      = shardElems * nRanks;  // divisible by nRanks by construction

    // The gate would still accept this count, so the layout below is reachable.
    ASSERT_LE(count * sizeof(float), kCeArMaxMsgBytesDefault);

    const size_t shardBytes = shardElems * sizeof(float);
    const size_t slotChunkBytes =
        ncclCeAllReduceSlotChunkBytes(ceAllReduceMaxChunkBytes(nRanks));
    ASSERT_GT(shardBytes, slotChunkBytes);

    // Same bookkeeping ncclCeAllReduce() does once it has picked a chunk size.
    const size_t chunkBytes      = ncclCeAllReduceChooseChunkBytes(shardBytes, slotChunkBytes);
    const size_t baseChunkElems  = chunkBytes / sizeof(float);
    const size_t tailChunkElems  = shardElems % baseChunkElems;
    const size_t chunksPerShard  = shardElems / baseChunkElems + (tailChunkElems != 0 ? 1 : 0);
    const size_t lastChunkElems  = tailChunkElems != 0 ? tailChunkElems : baseChunkElems;

    ASSERT_GT(chunksPerShard, 1u);
    EXPECT_EQ(chunkBytes % 16, 0u);
    EXPECT_EQ(baseChunkElems * sizeof(float), chunkBytes);
    EXPECT_LE(chunkBytes, slotChunkBytes);

    // Chunks must cover the shard exactly: the host reads chunk ch at
    // ch * chunkBytes, so a chunk size that is not a whole number of elements
    // walks the last chunk past the end of the shard.
    EXPECT_EQ((chunksPerShard - 1) * baseChunkElems + lastChunkElems, shardElems);
    EXPECT_EQ((chunksPerShard - 1) * chunkBytes + lastChunkElems * sizeof(float), shardBytes);
}

TEST_F(CeAllReduceEligibilityTest, RecvRangeContainedInWindow_PointerInWindowIsNotEnough)
{
    ncclDevrWindow win{};
    alignas(16) uint8_t storage[128];
    win.userPtr = storage;
    win.size = sizeof(storage);
    win.winFlags = NCCL_WIN_COLL_SYMMETRIC;

    EXPECT_NE(ncclCeRecvRangeContainedInWindow(&win, storage, sizeof(storage)), 0);
    EXPECT_NE(ncclCeRecvRangeContainedInWindow(&win, storage + 32, 32), 0);
    // Degenerate size/2 == size-totalBytes still contained; the MPI tests use a
    // non-degenerate offset so reverting to pointer-only fails those, not this.
    EXPECT_NE(ncclCeRecvRangeContainedInWindow(&win, storage + 64, 64), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage + 64, 80), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage + 128, 1), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(nullptr, storage, 8), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, nullptr, 8), 0);
}

TEST_F(CeAllReduceEligibilityTest, RecvRangeContainedInWindow_UsesPeerMinimumSize)
{
    ncclDevrMemory memory{};
    memory.lsaMinSize = 96;

    ncclDevrWindow win{};
    alignas(16) uint8_t storage[128];
    win.memory = &memory;
    win.userPtr = storage;
    win.size = sizeof(storage);
    win.winFlags = NCCL_WIN_COLL_SYMMETRIC;

    EXPECT_NE(ncclCeRecvRangeContainedInWindow(&win, storage + 32, 64), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage + 64, 64), 0);
}

TEST_F(CeAllReduceEligibilityTest, RecvRangeContainedInWindow_SubtractsAllocationOffset)
{
    ncclDevrMemory memory{};
    memory.lsaMinSize = 96;
    memory.bigOffset = 1000;

    ncclDevrWindow win{};
    alignas(16) uint8_t storage[128];
    win.memory = &memory;
    win.userPtr = storage;
    win.size = sizeof(storage);
    win.bigOffset = memory.bigOffset + 32;
    win.winFlags = NCCL_WIN_COLL_SYMMETRIC;

    // min(win->size, lsaMinSize - memOffset) = min(128, 64).
    EXPECT_NE(ncclCeRecvRangeContainedInWindow(&win, storage, 64), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage, 80), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage + 32, 64), 0);

    win.bigOffset = memory.bigOffset + memory.lsaMinSize;
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage, 1), 0);

    memory.lsaMinSize = 256;
    win.bigOffset = memory.bigOffset;
    EXPECT_NE(ncclCeRecvRangeContainedInWindow(&win, storage, sizeof(storage)), 0);
    EXPECT_EQ(ncclCeRecvRangeContainedInWindow(&win, storage + 64, 80), 0);
}

TEST_F(CeAllReduceEligibilityTest, StagingBufBytesMatchesInitFormula)
{
    for (size_t stagingBytes :
         {static_cast<size_t>(NCCL_CE_AR_STAGING_BYTES), static_cast<size_t>(33) * 1024 * 1024}) {
        for (size_t numSlots : {static_cast<size_t>(NCCL_CE_NUM_SLOTS), static_cast<size_t>(8)}) {
            for (int nRanks : {2, 3, 4, 5, 6, 7, 8, 12, 16, 24}) {
                SCOPED_TRACE("stagingBytes=" + std::to_string(stagingBytes) +
                             " nRanks=" + std::to_string(nRanks) +
                             " numSlots=" + std::to_string(numSlots));
                const size_t expected = alignUp(
                    numSlots * static_cast<size_t>(nRanks) *
                        ncclCeAllReduceMaxChunkBytes(nRanks, stagingBytes),
                    static_cast<size_t>(16));
                EXPECT_EQ(ncclCeAllReduceStagingBufBytes(nRanks, stagingBytes, numSlots), expected);
            }
        }
    }
    EXPECT_EQ(ncclCeAllReduceStagingBufBytes(0, NCCL_CE_AR_STAGING_BYTES), 0u);
    EXPECT_EQ(ncclCeAllReduceStagingBufBytes(-1, NCCL_CE_AR_STAGING_BYTES), 0u);
    EXPECT_EQ(ncclCeAllReduceStagingBufBytes(8, NCCL_CE_AR_STAGING_BYTES, 0), 0u);
}

TEST_F(CeAllReduceEligibilityTest, MaxStagingBytesPerRank)
{
    // The whole message has to fit the per-rank staging capacity ncclCeInit uses.
    for(int nRanks : {2, 3, 4, 5, 6, 7, 8, 12, 16, 24})
    {
        SCOPED_TRACE("nRanks=" + std::to_string(nRanks));
        EXPECT_LE(ceAllReduceMaxChunkBytes(nRanks) * static_cast<size_t>(nRanks),
                  kCeArMaxMsgBytesDefault);
    }
}

TEST(RcclCeAllReduceEligibility, RcclUseCeAllReduce_Isolated)
{
    struct UseCeArCase
    {
        std::string                                  name;
        int                                          nRanks;
        int                                          nNodes;
        bool                                         symmetricSupport;
        int                                          ctaPolicy;
        size_t                                       count;
        ncclRedOp_t                                  op;
        ncclDataType_t                               datatype;
        bool                                         expected;
        std::unordered_map<std::string, std::string> extraEnv;
        std::string                                  archName;
        int                                          lsaSize = 0; // 0: the team spans nRanks
    };




    const std::unordered_map<std::string, std::string> baseEnv = {
        {"RCCL_CE_ALLREDUCE", "1"},
        {"RCCL_CE_AR_2SHOT_MAX_BYTES", std::to_string(kCeArMaxMsgBytesDefault)},
    };

    const std::vector<UseCeArCase> cases = {
        // RCCL_CE_ALLREDUCE=-1 (default) is auto-on for gfx1250; overriding
        // RCCL_CE_AR_2SHOT_MAX_BYTES lifts the ceNonRegMax=0 cap so rcclUseCeAr2Shot
        // returns true, confirming the default-on wiring.
        {"DefaultOn_2Shot_Gfx1250_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, true, {{"RCCL_CE_AR_2SHOT_MAX_BYTES", "1048576"}}, "gfx1250"},
        {"DefaultOff_Gfx950_Isolated",  4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, false, {}, "gfx950"},
        // Null archName (zero-initialised mock) also falls through to off.
        {"DisabledByDefault_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, false, {}},
        {"EligibleFloat32Sum_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, true, baseEnv},
        {"MultiNodeRejected_Isolated", 4, 2, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, false, baseEnv},
        {"NoSymmetricSupportRejected_Isolated", 4, 1, false, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, false, baseEnv},
        {"WrongCtaPolicyRejected_Isolated", 4, 1, true, NCCL_CTA_POLICY_DEFAULT, 4096, ncclSum, ncclFloat32, false, baseEnv},
        {"CountNotDivisibleByRanksRejected_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4097, ncclSum, ncclFloat32, false, baseEnv},
        // Non-power-of-2 rank counts are eligible too, and are the ones whose
        // staging layout the chunk-layout tests above cover; 4098 = 6 * 683.
        {"EligibleSixRanks_Isolated", 6, 1, true, NCCL_CTA_POLICY_ZERO, 4098, ncclSum, ncclFloat32, true, baseEnv},
        {"CountNotDivisibleBySixRanksRejected_Isolated", 6, 1, true, NCCL_CTA_POLICY_ZERO, 4099, ncclSum, ncclFloat32, false, baseEnv},
        {"ZeroCountRejected_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 0, ncclSum, ncclFloat32, false, baseEnv},
        {"UnsupportedOpRejected_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclAvg, ncclFloat32, false, baseEnv},
        {"Float8Rejected_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat8e4m3, false, baseEnv},
        // One node, but the LSA team is narrower than the comm.
        {"SplitLsaTeamRejected_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 4096, ncclSum, ncclFloat32, false, baseEnv, "", 2},
        {"SplitLsaTeamSixRanksRejected_Isolated", 6, 1, true, NCCL_CTA_POLICY_ZERO, 4098, ncclSum, ncclFloat32, false, baseEnv, "", 3},
        // Min-bound env-override: RCCL_CE_AR_2SHOT_MIN_BYTES=1024.
        // 252 * sizeof(float) = 1008 bytes < 1024 -- rejected.
        // 256 * sizeof(float) = 1024 bytes == min  -- accepted.
        // Both counts are divisible by nRanks=4.
        {"MinBoundRejects_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 252, ncclSum, ncclFloat32, false,
            {{"RCCL_CE_ALLREDUCE", "1"}, {"RCCL_CE_AR_2SHOT_MAX_BYTES", std::to_string(kCeArMaxMsgBytesDefault)},
             {"RCCL_CE_AR_2SHOT_MIN_BYTES", "1024"}}},
        {"AtMinBoundPasses_Isolated", 4, 1, true, NCCL_CTA_POLICY_ZERO, 256, ncclSum, ncclFloat32, true,
            {{"RCCL_CE_ALLREDUCE", "1"}, {"RCCL_CE_AR_2SHOT_MAX_BYTES", std::to_string(kCeArMaxMsgBytesDefault)},
             {"RCCL_CE_AR_2SHOT_MIN_BYTES", "1024"}}},
    };

    for(const auto& tc : cases)
    {
        auto env = tc.extraEnv;
        auto cfg =
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    CeAllReduceMockComm mock;
                    mock.reset(tc.archName.empty() ? nullptr : tc.archName.c_str());
                    mock.comm.nRanks           = tc.nRanks;
                    mock.comm.devrState.lsaTeamSize = tc.lsaSize ? tc.lsaSize : tc.nRanks;
                    mock.comm.nNodes           = tc.nNodes;
                    mock.comm.symmetricSupport = tc.symmetricSupport;
                    mock.comm.config.CTAPolicy = tc.ctaPolicy;

                    // No eligible case survives a driver outside the CE range.
                    const bool expected = tc.expected && isCeRuntimeDriverSupported();
                    // rcclUseCeAr2Shot is eligibility only; rcclSelectAllReduce applies the
                    // RCCL_CE_AR_2SHOT_MIN/MAX_BYTES window separately, so check both like it does.
                    const size_t msgBytes = tc.count * ncclTypeSize(tc.datatype);
                    const bool result =
                        rcclUseCeAr2Shot(mock.get(), tc.count, tc.datatype, tc.op, /*acc=*/nullptr) &&
                        rcclWindowFits(msgBytes, rcclCeAr2ShotMin(mock.get()),
                                       rcclCeNonRegMax(mock.get(), ncclFuncAllReduce));
                    EXPECT_EQ(result, expected) << tc.name;
                })
                .withEnvironment(env)
                .withTimeout(std::chrono::seconds(30))
                .withNumGpus(0);
        // Isolated children inherit the parent env. A case that does not set the
        // cap must not see a suite or shell override, or gfx1250's table default
        // (off) becomes on. RCCL_CE_ALLREDUCE is env-first, so an inherited 0
        // fails DefaultOn, which expects the gfx1250 default (unset).
        if (env.find("RCCL_CE_AR_2SHOT_MAX_BYTES") == env.end())
            cfg.clearVariable("RCCL_CE_AR_2SHOT_MAX_BYTES");
        if (env.find("RCCL_CE_AR_2SHOT_MIN_BYTES") == env.end())
            cfg.clearVariable("RCCL_CE_AR_2SHOT_MIN_BYTES");
        if (env.find("RCCL_CE_ALLREDUCE") == env.end())
            cfg.clearVariable("RCCL_CE_ALLREDUCE");
        ProcessIsolatedTestRunner::registerTest(cfg);
    }

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}

// query=true so the mock never probes a stream. ncclProd skips ncclSymkInitOnce
// (symEligible requires Sum). Empty winSorted is a safe FindWindow miss.
TEST(RcclCeAllReduceEligibility, SelectAllReduce_ForceUnregisteredSelectsCe_Isolated)
{
    if (!isCeRuntimeDriverSupported()) GTEST_SKIP() << "CE is unsupported by this runtime";

    ProcessIsolatedTestRunner::registerTest(
        ProcessIsolatedTestRunner::TestConfig(
            "ForceUnregisteredSelectsCe_Isolated",
            []()
            {
                CeAllReduceMockComm mock;
                mock.comm.nRanks = 4;
                mock.comm.nNodes = 1;
                mock.comm.symmetricSupport = true;
                mock.comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
                mock.comm.ceColl.ceARTmpBuf = nullptr;

                alignas(16) float send[1024];
                alignas(16) float recv[1024];
                rcclCollDecision decision{};
                ncclResult_t res = rcclSelectAllReduce(
                    mock.get(), send, recv, 1024, ncclFloat32, ncclProd,
                    /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false,
                    &decision);
                EXPECT_EQ(res, ncclSuccess);
                EXPECT_EQ(decision.algo, RCCL_CE_REGISTERED)
                    << "FORCE + unregistered buffers must enqueue CE before staging is allocated";
            })
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"},
                              {"RCCL_FORCE_CE_ALLREDUCE", "1"},
                              {"RCCL_DDA_ENABLE", "0"}})
            .withTimeout(std::chrono::seconds(30))
            .withNumGpus(0));

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}

// One slot per rank is the default 2-shot cap. The first forced call still
// selects registered CE; a message past that cap does not.
TEST(RcclCeAllReduceEligibility, SelectAllReduce_ForceUnregisteredOverStagingSelectsCe_Isolated)
{
    if (!isCeRuntimeDriverSupported()) GTEST_SKIP() << "CE is unsupported by this runtime";

    ProcessIsolatedTestRunner::registerTest(
        ProcessIsolatedTestRunner::TestConfig(
            "ForceUnregisteredOverStagingSelectsCe_Isolated",
            []()
            {
                CeAllReduceMockComm mock;
                mock.comm.nRanks = 8;
                mock.comm.devrState.lsaTeamSize = mock.comm.nRanks;
                mock.comm.nNodes = 1;
                mock.comm.symmetricSupport = true;
                mock.comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
                mock.comm.ceColl.ceARTmpBuf = nullptr;

                const size_t slotBytes =
                    ncclCeAllReduceMaxChunkBytes(mock.comm.nRanks, NCCL_CE_AR_STAGING_BYTES);
                ASSERT_GT(slotBytes, 0u);
                const size_t totalBytes = slotBytes * static_cast<size_t>(mock.comm.nRanks);
                ASSERT_LE(totalBytes, static_cast<size_t>(NCCL_CE_AR_TMPBUF_DEFAULT_BYTES));
                ASSERT_EQ(totalBytes % sizeof(float), 0u);
                const size_t count = totalBytes / sizeof(float);
                ASSERT_EQ(count % static_cast<size_t>(mock.comm.nRanks), 0u);
                ASSERT_EQ((count / static_cast<size_t>(mock.comm.nRanks)) * sizeof(float), slotBytes);

                rcclCollDecision decision{};
                ncclResult_t res = rcclSelectAllReduce(
                    mock.get(), reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000), count, ncclFloat32,
                    ncclProd, /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision);
                EXPECT_EQ(res, ncclSuccess);
                EXPECT_EQ(decision.algo, RCCL_CE_REGISTERED)
                    << "FORCE unregistered at one full slot still enqueues CE";
            })
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"},
                              {"RCCL_FORCE_CE_ALLREDUCE", "1"},
                              {"RCCL_DDA_ENABLE", "0"}})
            .withTimeout(std::chrono::seconds(30))
            .withNumGpus(0));

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}

// The 2-shot cap is enforced by rcclSelectAllReduce. rcclUseCeAr2Shot has no size check.
// query stays false so the ring fallback does not run getAlgoInfo on this mock.
TEST(RcclCeAllReduceEligibility, SelectAllReduce_MessageTooLargeDeclinesCe_Isolated)
{
    if (!isCeRuntimeDriverSupported()) GTEST_SKIP() << "CE is unsupported by this runtime";

    ProcessIsolatedTestRunner::registerTest(
        ProcessIsolatedTestRunner::TestConfig(
            "MessageTooLargeDeclinesCe_Isolated",
            []()
            {
                CeAllReduceMockComm mock;
                mock.comm.nRanks = 4;
                mock.comm.devrState.lsaTeamSize = mock.comm.nRanks;
                mock.comm.nNodes = 1;
                mock.comm.symmetricSupport = true;
                mock.comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
                mock.comm.ceColl.ceARTmpBuf = nullptr;

                const size_t count =
                    (kCeArMaxMsgBytesDefault / sizeof(float)) + static_cast<size_t>(mock.comm.nRanks);
                ASSERT_EQ(count % static_cast<size_t>(mock.comm.nRanks), 0u);
                ASSERT_GT(count * sizeof(float), kCeArMaxMsgBytesDefault);

                rcclCollDecision decision{};
                ncclResult_t res = rcclSelectAllReduce(
                    mock.get(), reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000), count, ncclFloat32,
                    ncclProd, /*stream=*/nullptr, /*query=*/false, /*graphCapturingHint=*/false, &decision);
                EXPECT_EQ(res, ncclSuccess);
                EXPECT_NE(decision.algo, RCCL_CE_REGISTERED);
                EXPECT_NE(decision.algo, RCCL_CE_2SHOT);
            })
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"},
                              {"RCCL_FORCE_CE_ALLREDUCE", "1"},
                              {"RCCL_DDA_ENABLE", "0"}})
            .withTimeout(std::chrono::seconds(30))
            .withNumGpus(0));

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}


// ceZeroStagedWindow is exercised here with RCCL_FORCE_CE_ALLREDUCE absent (defaults to 1,
// but rcclParamForceCeAllReduce() returns 0 when set to 0 below) so ceForceStagedWindow
// stays false. ceArMaxBytes is set via RCCL_CE_AR_2SHOT_MAX_BYTES; ZERO policy makes
// ceZeroStagedWindow true and the call takes CE.
TEST(RcclCeAllReduceEligibility, SelectAllReduce_ZeroPolicyNoForce_TakesCe_Isolated)
{
    if (!isCeRuntimeDriverSupported()) GTEST_SKIP() << "CE is unsupported by this runtime";

    ProcessIsolatedTestRunner::registerTest(
        ProcessIsolatedTestRunner::TestConfig(
            "ZeroPolicyNoForce_TakesCe_Isolated",
            []()
            {
                CeAllReduceMockComm mock;
                mock.comm.nRanks = 8;
                mock.comm.devrState.lsaTeamSize = mock.comm.nRanks;
                mock.comm.nNodes = 1;
                mock.comm.symmetricSupport = true;
                mock.comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
                mock.comm.ceColl.ceARTmpBuf = nullptr;
                // Set ceArMaxBytes to the default cap so a small message fits.
                mock.comm.ceColl.ceArMaxBytes = kCeArMaxMsgBytesDefault;

                const size_t count = 1024; // well within the cap
                rcclCollDecision decision{};
                ncclResult_t res = rcclSelectAllReduce(
                    mock.get(), reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000),
                    count, ncclFloat32, ncclSum,
                    /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &decision);
                EXPECT_EQ(res, ncclSuccess);
                EXPECT_EQ(decision.algo, RCCL_CE_REGISTERED)
                    << "ZERO policy with ceArMaxBytes set must select CE via ceZeroStagedWindow "
                       "even when RCCL_FORCE_CE_ALLREDUCE is not set";
            })
            // RCCL_FORCE_CE_ALLREDUCE intentionally absent: ceForceStagedWindow stays false.
            // RCCL_CE_AR_2SHOT_MAX_BYTES sets ceArMaxBytes in ncclCeInit, but the mock sets
            // it directly above so the env var is not required here.
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"},
                              {"RCCL_DDA_ENABLE", "0"}})
            .withTimeout(std::chrono::seconds(30))
            .withNumGpus(0));

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}

// With RCCL_FORCE_CE_ALLREDUCE=0, rcclParamForceCeAllReduce() returns 0, suppressing
// ceZeroStagedWindow even under ZERO policy. ceForceStagedWindow is also false.
// No CE candidate is recorded and the call falls through to the ring fallback.
TEST(RcclCeAllReduceEligibility, SelectAllReduce_ZeroPolicyForceOff_NoCe_Isolated)
{
    if (!isCeRuntimeDriverSupported()) GTEST_SKIP() << "CE is unsupported by this runtime";

    ProcessIsolatedTestRunner::registerTest(
        ProcessIsolatedTestRunner::TestConfig(
            "ZeroPolicyForceOff_NoCe_Isolated",
            []()
            {
                CeAllReduceMockComm mock;
                mock.comm.nRanks = 8;
                mock.comm.devrState.lsaTeamSize = mock.comm.nRanks;
                mock.comm.nNodes = 1;
                mock.comm.symmetricSupport = true;
                mock.comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
                mock.comm.ceColl.ceARTmpBuf = nullptr;
                mock.comm.ceColl.ceArMaxBytes = kCeArMaxMsgBytesDefault;

                const size_t count = 1024;
                rcclCollDecision decision{};
                ncclResult_t res = rcclSelectAllReduce(
                    mock.get(), reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000),
                    count, ncclFloat32, ncclSum,
                    /*stream=*/nullptr, /*query=*/false, /*graphCapturingHint=*/false, &decision);
                EXPECT_EQ(res, ncclSuccess);
                EXPECT_NE(decision.algo, RCCL_CE_REGISTERED)
                    << "RCCL_FORCE_CE_ALLREDUCE=0 must suppress ceZeroStagedWindow and ceForceStagedWindow";
                EXPECT_NE(decision.algo, RCCL_CE_2SHOT);
            })
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"},
                              {"RCCL_FORCE_CE_ALLREDUCE", "0"},
                              {"RCCL_DDA_ENABLE", "0"}})
            .withTimeout(std::chrono::seconds(30))
            .withNumGpus(0));

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}

// Checks the selector applies RCCL_CE_AR_2SHOT_MIN_BYTES; here ceZeroStagedWindow is the only CE arm.
TEST(RcclCeAllReduceEligibility, SelectAllReduce_ZeroPolicyMinBound_Isolated)
{
    if (!isCeRuntimeDriverSupported()) GTEST_SKIP() << "CE is unsupported by this runtime";

    struct ZeroPolicyMinBoundCase
    {
        std::string name;
        size_t      count;
        bool        expectCe;
    };
    // Both counts divide by nRanks=4. 252 floats = 1008 B < 1024 B; 256 floats = 1024 B.
    const std::vector<ZeroPolicyMinBoundCase> cases = {
        {"ZeroPolicyBelowMin_NoCe_Isolated", 252, false},
        {"ZeroPolicyAtMin_TakesCe_Isolated", 256, true},
    };

    for (const auto& tc : cases)
    {
        ProcessIsolatedTestRunner::registerTest(
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    CeAllReduceMockComm mock;
                    mock.comm.nRanks = 4;
                    mock.comm.devrState.lsaTeamSize = mock.comm.nRanks;
                    mock.comm.nNodes = 1;
                    mock.comm.symmetricSupport = true;
                    mock.comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
                    mock.comm.ceColl.ceARTmpBuf = nullptr;

                    rcclCollDecision decision{};
                    // query=false keeps the declined case's ring fallback off getAlgoInfo.
                    ncclResult_t res = rcclSelectAllReduce(
                        mock.get(), reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000),
                        tc.count, ncclFloat32, ncclSum,
                        /*stream=*/nullptr, /*query=*/false, /*graphCapturingHint=*/false, &decision);
                    EXPECT_EQ(res, ncclSuccess);
                    EXPECT_EQ(decision.algo == RCCL_CE_REGISTERED, tc.expectCe)
                        << tc.name << ": algo=" << decision.algo;
                    EXPECT_NE(decision.algo, RCCL_CE_2SHOT) << tc.name;
                })
                .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"},
                                  {"RCCL_CE_AR_2SHOT_MAX_BYTES", std::to_string(kCeArMaxMsgBytesDefault)},
                                  {"RCCL_CE_AR_2SHOT_MIN_BYTES", "1024"},
                                  {"RCCL_DDA_ENABLE", "0"}})
                // If inherited: RCCL_FORCE_CE_ALLREDUCE=0 closes ceZeroStagedWindow, =1 opens ceForceStagedWindow,
                // and RCCL_FORCE_DDA or RCCL_FORCE_SYMMETRIC move the preferred backend off CE.
                .clearVariable("RCCL_FORCE_CE_ALLREDUCE")
                .clearVariable("RCCL_FORCE_DDA")
                .clearVariable("RCCL_FORCE_SYMMETRIC")
                .withTimeout(std::chrono::seconds(30))
                .withNumGpus(0));
    }

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging = true;
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options));
}

// ---------------------------------------------------------------------------
// rcclCeNonRegMax(comm) / ncclCeInit staging-buffer growth.
//
// ncclCeInit (ce_coll.cc:111-114) grows ceArMaxBytes past
// NCCL_CE_AR_TMPBUF_DEFAULT_BYTES when rcclCeNonRegMax returns a larger
// value.  Two sources can produce that:
//   (a) table->ceNonRegMax[ncclFuncAllReduce] > default, read via archThresholds
//   (b) RCCL_CE_AR_2SHOT_MAX_BYTES env var (rcclParamCeArMaxMsgBytes() >= 0)
//
// The tests below verify that the chunk-layout functions
// (ncclCeAllReduceSlotChunkBytes, ncclCeAllReduceChooseChunkBytes) remain
// correct when ceArMaxBytes is grown, and that rcclCeNonRegMax resolves each
// source correctly.

static rcclArchThresholds MakeTableWithArMax(size_t arMax)
{
    rcclArchThresholds t{};
    t.ceNonRegMax[ncclFuncAllReduce] = arMax;
    return t;
}

// Table path: ceNonRegMax[AR] = 512 MiB -> rcclCeNonRegMax must return 512 MiB.
TEST(RcclCeNonRegMax, TablePathReturnsGrownValue)
{
    constexpr size_t kGrownMax = 512ull * 1024 * 1024;
    rcclArchThresholds tbl = MakeTableWithArMax(kGrownMax);

    CeAllReduceMockComm mock;
    mock.comm.archThresholds = &tbl;

    EXPECT_EQ(rcclCeNonRegMax(mock.get(), ncclFuncAllReduce), kGrownMax);
}

// Table path at the default value: no spurious growth.
TEST(RcclCeNonRegMax, TablePathAtDefaultNoGrowth)
{
    rcclArchThresholds tbl = MakeTableWithArMax(NCCL_CE_AR_TMPBUF_DEFAULT_BYTES);

    CeAllReduceMockComm mock;
    mock.comm.archThresholds = &tbl;

    EXPECT_EQ(rcclCeNonRegMax(mock.get(), ncclFuncAllReduce), NCCL_CE_AR_TMPBUF_DEFAULT_BYTES);
}

// Null table: falls back to NCCL_CE_AR_TMPBUF_DEFAULT_BYTES.
TEST(RcclCeNonRegMax, NullTableFallsBackToDefault)
{
    CeAllReduceMockComm mock;
    mock.comm.archThresholds = nullptr;

    EXPECT_EQ(rcclCeNonRegMax(mock.get(), ncclFuncAllReduce), NCCL_CE_AR_TMPBUF_DEFAULT_BYTES);
}

// Slot-stride invariants must hold when ceArMaxBytes is grown to 512 MiB.
// Mirrors ChunkLayout_SlotStridesAgreeForAnyRankCount with the grown buffer.
TEST(RcclCeArGrownBuffer, SlotStridesAgreeForGrownCapacity)
{
    constexpr size_t kGrownMax = 512ull * 1024 * 1024;

    const std::vector<int>    rankCounts   = {2, 3, 4, 5, 6, 7, 8, 12, 16, 24};
    const std::vector<size_t> elementSizes = {1, 2, 4, 8};

    for (int nRanks : rankCounts)
    {
        SCOPED_TRACE("nRanks=" + std::to_string(nRanks));
        const size_t slotChunkBytes =
            ncclCeAllReduceSlotChunkBytes(ceAllReduceMaxChunkBytes(nRanks, kGrownMax));

        EXPECT_EQ(slotChunkBytes % 16, 0u);
        EXPECT_LE(slotChunkBytes, ceAllReduceMaxChunkBytes(nRanks, kGrownMax));

        for (size_t eltSize : elementSizes)
        {
            EXPECT_EQ((slotChunkBytes / eltSize) * eltSize, slotChunkBytes)
                << "eltSize=" << eltSize;
        }
    }
}

// Total staging footprint (nRanks * per-rank cap) must not exceed the grown
// ceArMaxBytes -- the physical buffer ncclCeInit allocates.
TEST(RcclCeArGrownBuffer, MaxStagingBytesWithinGrownCapacity)
{
    constexpr size_t kGrownMax = 512ull * 1024 * 1024;

    for (int nRanks : {2, 3, 4, 5, 6, 7, 8, 12, 16, 24})
    {
        SCOPED_TRACE("nRanks=" + std::to_string(nRanks));
        EXPECT_LE(ceAllReduceMaxChunkBytes(nRanks, kGrownMax) * static_cast<size_t>(nRanks),
                  kGrownMax);
    }
}

// At 512 MiB a max-size message for a non-power-of-2 rank count (which stresses
// alignment) must still produce a valid pipeline layout: chunks cover the shard
// exactly and every chunk is 16-byte aligned.
// Mirrors ChunkLayout_LargeMessagePipelined with ceArMaxBytes = 512 MiB.
TEST(RcclCeArGrownBuffer, LargeMessagePipelinedWithGrownCapacity)
{
    constexpr size_t kGrownMax = 512ull * 1024 * 1024;
    constexpr int    nRanks    = 6;

    const size_t shardElems = ceAllReduceMaxChunkBytes(nRanks, kGrownMax) / sizeof(float);
    const size_t count      = shardElems * nRanks;
    const size_t shardBytes = shardElems * sizeof(float);

    ASSERT_LE(count * sizeof(float), kGrownMax);

    const size_t slotChunkBytes =
        ncclCeAllReduceSlotChunkBytes(ceAllReduceMaxChunkBytes(nRanks, kGrownMax));

    // Must spill past a single slot to actually exercise the pipelined path.
    ASSERT_GT(shardBytes, slotChunkBytes);

    const size_t chunkBytes     = ncclCeAllReduceChooseChunkBytes(shardBytes, slotChunkBytes);
    const size_t baseChunkElems = chunkBytes / sizeof(float);
    const size_t tailChunkElems = shardElems % baseChunkElems;
    const size_t chunksPerShard = shardElems / baseChunkElems + (tailChunkElems != 0 ? 1 : 0);
    const size_t lastChunkElems = tailChunkElems != 0 ? tailChunkElems : baseChunkElems;

    ASSERT_GT(chunksPerShard, 1u);
    EXPECT_EQ(chunkBytes % 16, 0u);
    EXPECT_LE(chunkBytes, slotChunkBytes);

    // Byte and element views of the pipeline must cover the shard exactly.
    EXPECT_EQ((chunksPerShard - 1) * baseChunkElems + lastChunkElems, shardElems);
    EXPECT_EQ((chunksPerShard - 1) * chunkBytes + lastChunkElems * sizeof(float), shardBytes);
}

} // namespace RcclUnitTesting

