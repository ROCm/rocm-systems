/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// End-to-end MPI tests for CE collectives via the public RCCL API (AllGather, AlltoAll, AlltoAllv, Scatter, Gather, Fallback, Stress).

#include "CeTestHelpers.hpp"
#include "DeviceBufferHelpers.hpp"
#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "MultiSegmentVmmHelpers.hpp"
#include "../multisegment/MultiSegmentTestFixture.hpp"
#include "ResourceGuards.hpp"
#include "SymmetricBufferHelpers.hpp"
#include "TestChecks.hpp"
#include "rccl/rccl.h"

// For RCCL_CE_HIER_SELECTED_TAG, so the assertion cannot drift from the emitter.
#include "ce_coll.h"
// For the ncclHierCeAvailable prerequisite fields the scale-out cases gate on.
#include <comm.h>
// rcclGetCollImplInfo / RCCL_CE_REGISTERED: -A 1 must name the CE path that ran.
#include "rccl_common.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <string>
#include <vector>

#ifdef MPI_TESTS_ENABLED

using namespace MPITestConstants;
using namespace RCCLTestHelpers;

namespace CeMPITestConstants
{
constexpr size_t kSmallCount      = 4096;   // elements per rank for fast tests
constexpr size_t kMediumCount     = 65536;  // elements per rank for larger tests
// Total AllReduce message size that forces the CE multi-chunk pipeline. A shard
// spills past one staging slot once the message exceeds RCCL_CE_AR_2SHOT_MAX_BYTES
// (256 MiB); 512 MiB yields >= 4 chunks per shard at every rank count, plus a
// partial tail chunk whenever nRanks is not a power of two. Costs a transient
// host buffer of the same size per rank in fill/verify.
constexpr size_t kPipelinedTotalBytes = 512ull * 1024 * 1024;
// Non-Sum AllReduce size inside the gfx942/gfx950 CE 2-shot cap (256 MiB), so the registered to 2-shot handoff can run.
constexpr size_t kCeOnlyTotalBytes = 128ull * 1024 * 1024;
constexpr size_t kCeOnlyRankStride = 517;   // per-rank offset so every rank wins some elements of Max/Min
constexpr size_t kCeOnlyValueRange = 4096;  // keeps fill values exact in float32
constexpr int    kCeOnlyIters      = 3;     // first call is CE registered, later ones CE 2-shot once ceARTmpBuf exists
// Staging pinned to 16 MiB in CeMPI_AllReduce::SetUp so 128 MiB / nRanks shard always spills its
// slot (16 MiB / nRanks). At any rank count chunksPerShard >= 4; require >= 4 to catch single-shot
// regressions. Must be set before the suite's first ncclCeInit: RCCL_PARAM latches forever.
constexpr size_t kCeOnlyMinChunksPerShard = 4;
constexpr int    kMinRanks2       = 2;
constexpr int    kMinRanks4       = 4;
constexpr int    kMinRanks8       = 8;
constexpr int    kStressIters     = 20;     // back-to-back iterations for stress test
constexpr int    kInterleavedIters = 10;    // iterations for CE+SM interleaved stress test
constexpr int    kScaleOutIters   = 3;      // repeated RMA sequence reuse in hierarchical tests
// 68 MiB per rank/peer crosses the 64 MiB hierarchical chunk size, exercising the
// multi-chunk plan and the per-chunk scratch release.
constexpr size_t kChunkBoundaryCount = (68ull * 1024 * 1024) / sizeof(float);
// The count above is per rank/peer, so the buffers and their host verification
// mirrors grow with world size: 1.1 GiB each at 16 ranks, 17 GiB at 256. Cap the
// two chunk-boundary cases at the two-node shape they are meant to cover; past
// it the host mirror alone would throw out of its vector constructor.
constexpr int kChunkBoundaryMaxRanks = 16;
// Single-node AlltoAllv intra-batch sync needs more than kCeIntraBatchSyncFreq
// destinations and at least 512 MiB of sends. pairCount keeps 1/2, 3/4, or all
// of `count` (three of each across 9 peers), so 9 ranks send 27/4 * count
// elements. 20 Mi elements clears 512 MiB at that minimum; the cap keeps the
// buffers near the chunk-boundary cases.
constexpr size_t kIntraBatchCount = 20ull * 1024 * 1024;
constexpr int kIntraBatchMinRanks = 9;
constexpr int kIntraBatchMaxRanks = 16;
// Coarse offset applied to the upper half of every sent slice, so a chunk landing
// at the wrong offset changes the received bytes. It has to be coarse: at this
// element count a per-element term would exceed the range float represents
// exactly, while the biased values stay well inside it.
constexpr float kUpperHalfBias = 1048576.0f;

// Reduce-test inputs v(r, i) = (r + 1) + (i % period). The periods are prime so
// they never divide a chunk or slot size: the same offset in neighbouring chunks
// holds a different value, and reading the wrong slot or writing the wrong output
// offset changes the result. Float Sum stays an exact integer (<= 2036 at 8 ranks).
// Back-to-back iterations pass i + iter, so every element changes between calls and
// a reducer that runs early on a stale doorbell reads the previous call's bytes and
// fails, without widening the value range.
constexpr size_t kFloatValuePeriod = 251;

// BF16 holds every integer up to 256 exactly. Pick the largest prime period whose
// worst-case sum n(n+1)/2 + n(p-1) stays within that, so every partial sum is
// exact. At 8 ranks this is 23: sums <= 212 and the average 4.5 + (i % 23) is exact.
inline size_t ceBf16ValuePeriod(int nRanks)
{
    const long n     = nRanks;
    const long limit = (256 - n * (n + 1) / 2) / n + 1;
    for(long p = limit; p > 2; --p)
    {
        bool prime = true;
        for(long d = 2; d * d <= p; ++d)
            prime = prime && (p % d != 0);
        if(prime)
            return static_cast<size_t>(p);
    }
    return 2;
}

inline float ceRankIndexValueFloat(int rank, size_t i)
{
    return static_cast<float>(rank + 1) + static_cast<float>(i % kFloatValuePeriod);
}

inline float ceRankIndexSumFloat(int nRanks, size_t i)
{
    return static_cast<float>(nRanks * (nRanks + 1) / 2) +
           static_cast<float>(nRanks) * static_cast<float>(i % kFloatValuePeriod);
}

inline float ceRankIndexValueBf16(int rank, size_t i, size_t period)
{
    return static_cast<float>(rank + 1) + static_cast<float>(i % period);
}

inline float ceRankIndexAvgBf16(int nRanks, size_t i, size_t period)
{
    return static_cast<float>(nRanks + 1) / 2.0f + static_cast<float>(i % period);
}
} // namespace CeMPITestConstants

using namespace CeMPITestConstants;

// Base fixture for all CE MPI tests; captures NCCL INFO per rank for log-marker assertions.
// Tests always run: on CE-capable systems they assert the CE path; on others they assert
// the SM fallback path.  isCeExpected() is the single gate for which assertion to make.
class CeMPITest : public MPITestBase
{
protected:
    std::unique_ptr<MPIHelpers::MpiEnvGuard>             debugGuard_;
    std::unique_ptr<MPIHelpers::MpiEnvGuard>             debugSubsysGuard_;
    std::unique_ptr<MPIHelpers::TestLogAssertionContext> logCtx_;

    void SetUp() override
    {
        MPITestBase::SetUp();
        // Log capture is always enabled so that assertCEPathTaken / assertCEPathNotTaken
        // can inspect the NCCL debug output regardless of whether CE is active.
        debugGuard_       = std::make_unique<MPIHelpers::MpiEnvGuard>("NCCL_DEBUG",        "INFO");
        debugSubsysGuard_ = std::make_unique<MPIHelpers::MpiEnvGuard>("NCCL_DEBUG_SUBSYS", "ALL");
        logCtx_ = std::make_unique<MPIHelpers::TestLogAssertionContext>(
            MPIHelpers::makeCombinedAssertionLogOptions(getTestMpiRank()));
    }

    void TearDown() override
    {
        // Destroy communicator before logCtx_ so its log lines flush to the debug file first.
        MPITestBase::TearDown();

        logCtx_.reset();
        debugSubsysGuard_.reset();
        debugGuard_.reset();
    }

    // Returns true when all CE prerequisites are met (driver + env vars + the comm's symmetric memory).
    // Delegates to isCeDispatchConfigured() in CeTestHelpers.hpp — the single
    // source of truth shared with CeInternalMPITests.cpp.
    // Hierarchical CE (multi-node) only implements AllGather, AlltoAll and AlltoAllv; Scatter,
    // Gather, and AllReduce fall back to SM kernels when nNodes > 1.
    virtual bool isCeExpected() const { return isCeDispatchConfigured(test_comm_); }

    // CE log markers: "Init CE" = CE initialised; "CE: rank" = CE path taken for a collective.
    enum class CeLogStatus { Taken, InitOnlyNoOp, NotInitialized };

    static CeLogStatus checkCeLog(const std::string& log)
    {
        if(log.find("Init CE") == std::string::npos)
            return CeLogStatus::NotInitialized;
        if(log.find("CE: rank") != std::string::npos)
            return CeLogStatus::Taken;
        return CeLogStatus::InitOnlyNoOp;
    }

    // Merge debug file + per-rank stderr (covers ncclDebugInit race on first test).
    std::string readAllLogs() const
    {
        return logCtx_->readNcclDebugLog() + logCtx_->readPerRankStderrLog();
    }

    // Assert the CE dispatch path was taken, or — when CE is not expected on this
    // system/configuration — assert the SM fallback path and print an info line.
    void assertCEPathTaken(const char* context)
    {
        const std::string log    = readAllLogs();
        CeLogStatus       status = checkCeLog(log);

        if(isCeExpected())
        {
            EXPECT_EQ(status, CeLogStatus::Taken)
                << context
                << ": \"CE: rank\" absent from NCCL log"
                   " (NCCL_CTA_POLICY=2 set but CE dispatch path was not taken)";
            if(status == CeLogStatus::Taken)
                TEST_INFO("%s: assertion passed — CE dispatch path taken", context);
        }
        else
        {
            EXPECT_EQ(log.find("CE: rank"), std::string::npos)
                << context
                << ": \"CE: rank\" found in NCCL log but CE was not expected"
                   " (driver or env-var prerequisites not met)";
            TEST_INFO("%s: assertion passed — SM fallback path (CE not available/configured)",
                      context);
        }
    }

    // Ranks sharing this rank's node. Also the LSA team size on a topology where
    // the scale-up domain is one node, which is what the scale-out cases require.
    int localRankCount() const
    {
        MPI_Comm localComm = MPI_COMM_NULL;
        if(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                               MPI_INFO_NULL, &localComm) != MPI_SUCCESS)
            return 0;

        int localSize = 0;
        MPI_Comm_size(localComm, &localSize);
        MPI_Comm_free(&localComm);
        return localSize;
    }

    bool isScaleOutTopology() const
    {
        int worldSize = 0;
        int localSize = localRankCount();
        int minLocalSize = 0;
        int maxLocalSize = 0;
        if(localSize == 0) return false;
        MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
        MPI_Allreduce(&localSize, &minLocalSize, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&localSize, &maxLocalSize, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        // Equal ranks per node is a requirement, not a convenience: lsaSize is a
        // comm-wide gcd, so on unequal nodes it cannot cover the largest node and
        // ncclHierCeAvailable declines. Admitting such a job here would fire
        // neither skip and then fail on the missing marker.
        return worldSize > maxLocalSize && minLocalSize >= 2 && minLocalSize == maxLocalSize;
    }

    // MPI topology alone does not imply hierarchical CE is reachable: it also needs
    // symmetric memory, which on a multi-node communicator requires a GIN backend,
    // and an RMA context for the inter-node puts. Read those off the communicator
    // rather than out of the log, because the absence of "Symmetric memory is not
    // supported" clears only one of the ncclHierCeAvailable clauses: a stack with
    // GIN but no RMA context would look ready here and then fail on a missing
    // marker. Distinguish "this machine cannot do it" (skip) from "prerequisites
    // are present but the path was not taken" (fail), so a stack without GIN/RMA
    // does not report a red for behaving correctly.
    bool scaleOutPrerequisitesMet()
    {
        auto* comm = static_cast<ncclComm*>(getActiveCommunicator());
        if(comm == nullptr)
            return false;

        // Hierarchical subcomms are built only for nNodes >= 8. A 2-node job
        // cannot select this path, so it must skip instead of failing the marker.
        return comm->nNodes >= 8 && comm->hierarchicalCommsInitialized &&
               !ncclDevrIsOneLsaTeam(comm) && comm->symmetricSupport &&
               comm->hostRmaSupport && comm->config.numRmaCtx > 0;
    }

    void assertHierarchicalCEPathTaken(int rank, const char* context)
    {
        if(!isCeExpected())
            return;

        const std::string log = readAllLogs();
        if(rank == 0)
        {
            EXPECT_NE(log.find(RCCL_CE_HIER_SELECTED_TAG), std::string::npos)
                << context
                << ": hierarchical CE selection marker absent from rank 0 log";
        }
    }

    // Root-only variant: only root emits "CE: rank" (non-root has numOps=0 in Scatter/Gather).
    void assertCEPathTakenOnRoot(int rootRank, int myRank, const char* context)
    {
        const std::string log    = readAllLogs();
        CeLogStatus       status = checkCeLog(log);

        if(isCeExpected())
        {
            if(myRank == rootRank)
            {
                EXPECT_EQ(status, CeLogStatus::Taken)
                    << context
                    << ": \"CE: rank\" absent from NCCL log on root rank " << myRank
                    << " (NCCL_CTA_POLICY=2 set but CE dispatch path was not taken)";
                if(status == CeLogStatus::Taken)
                    TEST_INFO("%s: assertion passed — root rank %d CE dispatch path taken",
                              context, myRank);
            }
            else
            {
                TEST_INFO("%s: rank %d non-root — no CE ops expected (correct)", context, myRank);
            }
        }
        else
        {
            EXPECT_EQ(log.find("CE: rank"), std::string::npos)
                << context
                << ": \"CE: rank\" found in NCCL log but CE was not expected";
            TEST_INFO("%s: rank %d assertion passed — SM fallback path (CE not available/configured)",
                      context, myRank);
        }
    }

    static bool isCeAllReduceAlgo(int algo)
    {
        return algo == static_cast<int>(RCCL_CE_REGISTERED) || algo == static_cast<int>(RCCL_CE_2SHOT);
    }

    bool isCeAllReduceExpected() const
    {
        // CE AllReduce is single-node only (ceAllReduceFits / nNodes>1 gate).
        return isCeAllReduceDispatchConfigured(test_comm_) && !isMultiNodeTest();
    }

    void assertCEAllReducePathTaken(const char* context)
    {
        const std::string log = readAllLogs();

        if(isCeAllReduceExpected())
        {
            EXPECT_TRUE(ceLogShowsAllReducePath(log))
                << context
                << ": CE AllReduce log marker absent"
                   " (RCCL_CE_ALLREDUCE=1 and CE prerequisites met but CE AR path not taken)";
            if(ceLogShowsAllReducePath(log))
                TEST_INFO("%s: assertion passed — CE AllReduce path taken", context);
        }
        else
        {
            EXPECT_FALSE(ceLogShowsAllReducePath(log))
                << context
                << ": CE AllReduce log marker found but CE AR was not expected";
            if(!ceLogShowsAllReducePath(log))
            {
                TEST_INFO("%s: assertion passed: non-CE-AR path (CE AR prerequisites not met)", context);
            }
        }
    }

    // Assert CE was explicitly NOT taken.  Prints an info line in all cases.
    void assertCEPathNotTaken(const char* context)
    {
        const std::string log = readAllLogs();
        EXPECT_EQ(log.find("CE: rank"), std::string::npos)
            << context << ": \"CE: rank\" found in NCCL log but was not expected";
        TEST_INFO("%s: assertion passed — CE path not taken (expected for this test)", context);
    }

    // Assert the specific CE batch path sub-variant that was (or was not) taken.
    //
    // When CE is expected:
    //   withIntraBatchSync=true  → asserts "Batch path with intraBatchSync"
    //   withIntraBatchSync=false → asserts "Batch path without intraBatchSync"
    // When CE is not expected the check is skipped (SM fallback emits neither line).
    //
    // Call after assertCEPathTaken() so the "CE: rank" assertion already passed.
    void assertCEBatchPath(bool withIntraBatchSync, const char* context)
    {
        if(!isCeExpected())
            return;

        const std::string needle = withIntraBatchSync
                                       ? "Batch path with intraBatchSync"
                                       : "Batch path without intraBatchSync";
        const std::string log = readAllLogs();
        EXPECT_NE(log.find(needle), std::string::npos)
            << context << ": expected \"" << needle << "\" not found in NCCL log";
        TEST_INFO("%s: batch path assertion passed — %s", context, needle.c_str());
    }

    // Root-only variant: only the root rank emits the batch path log line
    // (non-root ranks have numOps=0 for Scatter/Gather and emit nothing).
    void assertCEBatchPathOnRoot(bool withIntraBatchSync,
                                 int rootRank, int myRank,
                                 const char* context)
    {
        if(!isCeExpected() || myRank != rootRank)
            return;
        assertCEBatchPath(withIntraBatchSync, context);
    }

    // Data helpers: fill/verify with float(rank+1) per-rank or block-index pattern.
    // Thin fixture wrappers; the underlying logic lives in CeTestHelpers.hpp so that
    // CeInternalMPITests.cpp can call the same helpers without going through this fixture.

    void fillRankScalar(void* buf, size_t nElem, int rank)
    {
        ASSERT_EQ(hipSuccess, ceFillRankScalarFloat(buf, nElem, rank));
    }

    void fillBlockPattern(void* buf, size_t totalElem, size_t elemsPerBlock)
    {
        ASSERT_EQ(
            hipSuccess,
            initializeBufferWithPattern<float>(buf, totalElem, [elemsPerBlock](size_t i) {
                return static_cast<float>(i / elemsPerBlock + 1);
            }));
    }

    bool verifyBlockPattern(const void* buf, size_t totalElem, size_t elemsPerBlock)
    {
        return ceVerifyBlockPatternFloat(buf, totalElem, elemsPerBlock);
    }

    bool verifyRankScalar(const void* buf, size_t nElem, int rank)
    {
        return verifyBufferData<float>(buf, nElem,
                                       [rank](size_t) { return static_cast<float>(rank + 1); });
    }

    // Symmetric buffer wrapper bound to the active communicator; call after createTestCommunicator().
    using SymBuf = RCCLTestHelpers::SymBuf;

    ncclResult_t allocSymBuf(size_t bytes, SymBuf& sb)
    {
        return RCCLTestHelpers::ncclSymBufAlloc(getActiveCommunicator(), bytes, sb);
    }
};

// ===========================================================================
// CeMPI_AllGather – ncclAllGather CE correctness + log verification
// ===========================================================================

class CeMPI_AllGather : public CeMPITest
{
protected:
    void runAllGather(int minRanks, size_t count, const char* testId,
                      bool requireScaleOut = false, int scaleOutIters = kScaleOutIters,
                      int maxRanks = MPITestConstants::kNoProcessLimit)
    {
        if(!validateTestPrerequisites(minRanks, maxRanks))
            GTEST_SKIP() << "Need >= " << minRanks << " MPI ranks"
                         << (maxRanks != MPITestConstants::kNoProcessLimit
                                 ? " and <= " + std::to_string(maxRanks)
                                 : std::string());
        if(requireScaleOut && !isScaleOutTopology())
            GTEST_SKIP() << "Need at least 2 nodes and 2 MPI ranks per node";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        if(requireScaleOut && !scaleOutPrerequisitesMet())
            GTEST_SKIP() << "Hierarchical CE prerequisites absent; needs nNodes >= 8, "
                            "hierarchicalCommsInitialized, symmetric memory, and an RMA context";

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        SymBuf sendSym, recvSym;
        ASSERT_EQ(ncclSuccess, allocSymBuf(count * sizeof(float), sendSym));
        ASSERT_EQ(ncclSuccess,
                  allocSymBuf(count * static_cast<size_t>(nRanks) * sizeof(float), recvSym));

        const int iterations = requireScaleOut ? scaleOutIters : 1;
        for(int iter = 0; iter < iterations; ++iter)
        {
            const int epoch = iter * nRanks;
            // The upper half of the slice carries kUpperHalfBias so the payload
            // varies within one rank's contribution. Without it every chunk of a
            // slice holds identical bytes, and a chunk written at the wrong
            // offset would leave the result bit-identical.
            const size_t halfCount = count / 2;
            ASSERT_EQ(
                hipSuccess,
                initializeBufferWithPattern<float>(
                    sendSym.ptr, count,
                    [rank, epoch, halfCount](size_t i) {
                        return static_cast<float>(epoch + rank + 1) +
                               (i >= halfCount ? kUpperHalfBias : 0.0f);
                    }));

            ASSERT_EQ(ncclSuccess,
                      ncclAllGather(sendSym.ptr, recvSym.ptr, count, ncclFloat32,
                                    getActiveCommunicator(), getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

            ASSERT_TRUE(verifyBufferData<float>(
                recvSym.ptr, count * static_cast<size_t>(nRanks),
                [count, epoch, halfCount](size_t i) {
                    return static_cast<float>(epoch + i / count + 1) +
                           (i % count >= halfCount ? kUpperHalfBias : 0.0f);
                }))
                << "Rank " << rank << ": AllGather data verification failed at iteration "
                << iter;
        }

        assertCEPathTaken(testId);
        if(requireScaleOut)
            assertHierarchicalCEPathTaken(rank, testId);
        if(isCeExpected())
        {
            int algo = 0, proto = 0, nChannels = 0;
            ASSERT_EQ(ncclSuccess,
                      rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncAllGather, count, ncclFloat32,
                                          ncclSum, sendSym.ptr, recvSym.ptr, /*graphCapturing=*/0, &algo,
                                          &proto, &nChannels))
                << testId << ": rcclGetCollImplInfo failed";
            EXPECT_EQ(algo, static_cast<int>(RCCL_CE_REGISTERED))
                << testId << ": -A 1 / rcclGetCollImplInfo must report CE when the CE path ran"
                << " (algo=" << algo << ")";
        }
        // The hierarchical path leaves intraBatchSync at its initialized false, so its
        // batch always logs the without-sync line. Predicting from the thresholds
        // instead would mispredict on a node with more than kCeIntraBatchSyncFreq
        // ranks, because the 68 MiB chunk-boundary case clears the byte clause.
        // Off that path numOps is one copy per destination, i.e. nRanks.
        const bool expectIntraBatchSync =
            requireScaleOut ? false : ceExpectIntraBatchSync(nRanks, count * sizeof(float));
        assertCEBatchPath(expectIntraBatchSync, testId);
    }
};

// CE-MPI-AG-01: 2 ranks, small buffers.
TEST_F(CeMPI_AllGather, TwoRanks)    { runAllGather(kMinRanks2, kSmallCount,  "CeMPI_AllGather/TwoRanks"); }
// CE-MPI-AG-02: 4 ranks, medium buffers.
TEST_F(CeMPI_AllGather, FourRanks)   { runAllGather(kMinRanks4, kMediumCount, "CeMPI_AllGather/FourRanks"); }
// CE-MPI-AG-03: 8 ranks (default production topology), medium buffers.
TEST_F(CeMPI_AllGather, EightRanks)  { runAllGather(kMinRanks8, kMediumCount, "CeMPI_AllGather/EightRanks"); }
// CE-MPI-AG-04: Edge case — single element per rank.
TEST_F(CeMPI_AllGather, SingleElement) { runAllGather(kMinRanks2, 1,          "CeMPI_AllGather/SingleElement"); }
// CE-MPI-AG-05: Multi-node RMA proxy + intra-node CE path.
TEST_F(CeMPI_AllGather, MultiNodeHierarchical)
{
    runAllGather(kMinRanks4, kSmallCount, "CeMPI_AllGather/MultiNodeHierarchical", true);
}
// CE-MPI-AG-06: 68 MiB per rank crosses the 64 MiB hierarchical chunk boundary.
TEST_F(CeMPI_AllGather, MultiNodeHierarchicalChunkBoundary)
{
    runAllGather(kMinRanks4, kChunkBoundaryCount,
                 "CeMPI_AllGather/MultiNodeHierarchicalChunkBoundary", true, 1,
                 kChunkBoundaryMaxRanks);
}

// ===========================================================================
// CeMPI_AlltoAll – ncclAlltoAll CE correctness + log verification
// ===========================================================================

class CeMPI_AlltoAll : public CeMPITest
{
protected:
    // count is per-rank-per-destination; total send/recv buffer = count * nRanks.
    void runAlltoAll(int minRanks, size_t count, const char* testId,
                     bool requireScaleOut = false, int scaleOutIters = kScaleOutIters,
                     int maxRanks = MPITestConstants::kNoProcessLimit)
    {
        if(!validateTestPrerequisites(minRanks, maxRanks))
            GTEST_SKIP() << "Need >= " << minRanks << " MPI ranks"
                         << (maxRanks != MPITestConstants::kNoProcessLimit
                                 ? " and <= " + std::to_string(maxRanks)
                                 : std::string());
        if(requireScaleOut && !isScaleOutTopology())
            GTEST_SKIP() << "Need at least 2 nodes and 2 MPI ranks per node";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        if(requireScaleOut && !scaleOutPrerequisitesMet())
            GTEST_SKIP() << "Hierarchical CE prerequisites absent; needs nNodes >= 8, "
                            "hierarchicalCommsInitialized, symmetric memory, and an RMA context";

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        // DDA IPC claims AlltoAll on gfx942/950 only once nRanks >= 8. Smaller
        // communicators still take the CE path even when RCCL_DDA_ENABLE is left on.
        if(isCeDispatchConfigured(getActiveCommunicator()) && nRanks >= 8 && !isCeAlltoAllDispatchConfigured())
            GTEST_SKIP() << "CE AlltoAll needs RCCL_DDA_ENABLE=0; DDA IPC claims AlltoAll first";

        const size_t totalElem = count * static_cast<size_t>(nRanks);

        SymBuf sendSym, recvSym;
        ASSERT_EQ(ncclSuccess, allocSymBuf(totalElem * sizeof(float), sendSym));
        ASSERT_EQ(ncclSuccess, allocSymBuf(totalElem * sizeof(float), recvSym));

        const int iterations = requireScaleOut ? scaleOutIters : 1;
        for(int iter = 0; iter < iterations; ++iter)
        {
            const int epoch = iter * nRanks;
            // Value depends on both endpoints: sender s writes epoch + s*nRanks + j + 1
            // into the slice bound for rank j. A wrong source slice therefore changes the
            // received bytes, which a sender-only pattern could not detect. The upper
            // half of each per-destination slice additionally carries kUpperHalfBias, so
            // a chunk written at the wrong offset within a slice is detectable too.
            const size_t halfCount = count / 2;
            ASSERT_EQ(
                hipSuccess,
                initializeBufferWithPattern<float>(
                    sendSym.ptr, totalElem,
                    [rank, nRanks, count, epoch, halfCount](size_t i) {
                        return static_cast<float>(epoch + rank * nRanks + i / count + 1) +
                               (i % count >= halfCount ? kUpperHalfBias : 0.0f);
                    }));

            ASSERT_EQ(ncclSuccess,
                      ncclAlltoAll(sendSym.ptr, recvSym.ptr, count, ncclFloat32,
                                   getActiveCommunicator(), getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

            // Slice s of the result is what rank s sent to us, i.e. epoch + s*nRanks + rank + 1.
            ASSERT_TRUE(verifyBufferData<float>(
                recvSym.ptr, totalElem,
                [count, nRanks, rank, epoch, halfCount](size_t i) {
                    return static_cast<float>(epoch + (i / count) * nRanks + rank + 1) +
                           (i % count >= halfCount ? kUpperHalfBias : 0.0f);
                }))
                << "Rank " << rank << ": AlltoAll data verification failed at iteration "
                << iter;
        }

        assertCEPathTaken(testId);
        if(requireScaleOut)
            assertHierarchicalCEPathTaken(rank, testId);
        // The hierarchical path leaves intraBatchSync at its initialized false, so its
        // batch always logs the without-sync line. Predicting from the thresholds
        // instead would mispredict on a node with more than kCeIntraBatchSyncFreq
        // ranks, because the 68 MiB chunk-boundary case clears the byte clause.
        // Off that path numOps is one copy per destination, i.e. nRanks.
        const bool expectIntraBatchSync =
            requireScaleOut ? false : ceExpectIntraBatchSync(nRanks, count * sizeof(float));
        assertCEBatchPath(expectIntraBatchSync, testId);
    }
};

// CE-MPI-A2A-01: 2 ranks, small buffers.
TEST_F(CeMPI_AlltoAll, TwoRanks)   { runAlltoAll(kMinRanks2, kSmallCount,  "CeMPI_AlltoAll/TwoRanks"); }
// CE-MPI-A2A-02: 4 ranks, medium buffers.
TEST_F(CeMPI_AlltoAll, FourRanks)  { runAlltoAll(kMinRanks4, kMediumCount, "CeMPI_AlltoAll/FourRanks"); }
// CE-MPI-A2A-03: 8 ranks (default production topology), medium buffers.
TEST_F(CeMPI_AlltoAll, EightRanks) { runAlltoAll(kMinRanks8, kMediumCount, "CeMPI_AlltoAll/EightRanks"); }
// CE-MPI-A2A-04: Odd rank count (3) — non-power-of-two op layout vs 2/4/8 ranks.
TEST_F(CeMPI_AlltoAll, ThreeRanks) { runAlltoAll(3,          kSmallCount,  "CeMPI_AlltoAll/ThreeRanks"); }
// CE-MPI-A2A-05: Multi-node RMA proxy + intra-node CE path.
TEST_F(CeMPI_AlltoAll, MultiNodeHierarchical)
{
    runAlltoAll(kMinRanks4, kSmallCount, "CeMPI_AlltoAll/MultiNodeHierarchical", true);
}
// CE-MPI-A2A-06: 68 MiB per peer crosses the 64 MiB hierarchical chunk boundary.
TEST_F(CeMPI_AlltoAll, MultiNodeHierarchicalChunkBoundary)
{
    runAlltoAll(kMinRanks4, kChunkBoundaryCount,
                "CeMPI_AlltoAll/MultiNodeHierarchicalChunkBoundary", true, 1,
                kChunkBoundaryMaxRanks);
}

// ===========================================================================
// CeMPI_AlltoAllv – ncclAlltoAllv CE correctness + log verification
// ===========================================================================

class CeMPI_AlltoAllv : public CeMPITest
{
protected:
    static constexpr float kRecvSentinel = -1.0f;

    // Elements rank src sends to rank dst. Asymmetric in (src, dst), so
    // sendcounts and recvcounts differ and a swap of sendSizes[peer] with
    // recvSizes[peer] fails the data check. Sparse additionally zeroes some
    // non-self pairs.
    static size_t pairCount(int src, int dst, size_t count, bool sparse)
    {
        const int phase = (src + 2 * dst) % 3;
        if(sparse && phase == 1 && src != dst)
            return 0;
        return count - static_cast<size_t>(phase) * (count / 4);
    }

    // Slice owning element i: the last displacement <= i. Zero-count slices
    // share the next slice's displacement and sort before it, so they never win.
    static int sliceOf(const std::vector<size_t>& displs, size_t i)
    {
        return static_cast<int>(std::upper_bound(displs.begin(), displs.end(), i) - displs.begin()) - 1;
    }

    // count is the largest per-pair element count; buffers are sized count * nRanks.
    void runAlltoAllv(int minRanks, size_t count, const char* testId,
                      bool requireScaleOut = false, int scaleOutIters = kScaleOutIters,
                      int maxRanks = MPITestConstants::kNoProcessLimit, bool sparse = false)
    {
        if(!validateTestPrerequisites(minRanks, maxRanks))
            GTEST_SKIP() << "Need >= " << minRanks << " MPI ranks"
                         << (maxRanks != MPITestConstants::kNoProcessLimit
                                 ? " and <= " + std::to_string(maxRanks)
                                 : std::string());
        if(requireScaleOut && !isScaleOutTopology())
            GTEST_SKIP() << "Need at least 2 nodes and 2 MPI ranks per node";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        if(requireScaleOut && !scaleOutPrerequisitesMet())
            GTEST_SKIP() << "Hierarchical CE prerequisites absent on this communicator; "
                            "needs symmetric memory (GIN backend) and an RMA context";

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        std::vector<size_t> sendcounts(nRanks), sdispls(nRanks), recvcounts(nRanks), rdispls(nRanks);
        size_t sendTotal = 0, recvTotal = 0, nonEmptySends = 0;
        for(int peer = 0; peer < nRanks; ++peer)
        {
            sendcounts[peer] = pairCount(rank, peer, count, sparse);
            sdispls[peer]    = sendTotal;
            sendTotal += sendcounts[peer];
            recvcounts[peer] = pairCount(peer, rank, count, sparse);
            rdispls[peer]    = recvTotal;
            recvTotal += recvcounts[peer];
            if(sendcounts[peer] != 0)
                ++nonEmptySends;
        }

        const size_t totalElem = count * static_cast<size_t>(nRanks);

        SymBuf sendSym, recvSym;
        ASSERT_EQ(ncclSuccess, allocSymBuf(totalElem * sizeof(float), sendSym));
        ASSERT_EQ(ncclSuccess, allocSymBuf(totalElem * sizeof(float), recvSym));

        const int iterations = requireScaleOut ? scaleOutIters : 1;
        for(int iter = 0; iter < iterations; ++iter)
        {
            const int epoch = iter * nRanks;
            // Same value scheme as CeMPI_AlltoAll: sender s writes epoch + s*nRanks + d + 1
            // into the slice bound for rank d, with kUpperHalfBias on the upper half of
            // each slice so a chunk at the wrong offset within a slice is detectable.
            ASSERT_EQ(
                hipSuccess,
                initializeBufferWithPattern<float>(
                    sendSym.ptr, totalElem,
                    [&, rank, nRanks, epoch](size_t i) {
                        if(i >= sendTotal)
                            return 0.0f;
                        const int    d = sliceOf(sdispls, i);
                        const size_t j = i - sdispls[d];
                        return static_cast<float>(epoch + rank * nRanks + d + 1) +
                               (j >= sendcounts[d] / 2 ? kUpperHalfBias : 0.0f);
                    }));
            // The tail past the last received slice must survive untouched.
            ASSERT_EQ(hipSuccess,
                      initializeBufferWithPattern<float>(recvSym.ptr, totalElem,
                                                         [](size_t) { return kRecvSentinel; }));

            ASSERT_EQ(ncclSuccess,
                      ncclAlltoAllv(sendSym.ptr, sendcounts.data(), sdispls.data(),
                                    recvSym.ptr, recvcounts.data(), rdispls.data(), ncclFloat32,
                                    getActiveCommunicator(), getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

            ASSERT_TRUE(verifyBufferData<float>(
                recvSym.ptr, totalElem,
                [&, rank, nRanks, epoch](size_t i) {
                    if(i >= recvTotal)
                        return kRecvSentinel;
                    const int    s = sliceOf(rdispls, i);
                    const size_t j = i - rdispls[s];
                    return static_cast<float>(epoch + s * nRanks + rank + 1) +
                           (j >= recvcounts[s] / 2 ? kUpperHalfBias : 0.0f);
                }))
                << "Rank " << rank << ": AlltoAllv data verification failed at iteration "
                << iter;
        }

        assertCEPathTaken(testId);
        if(requireScaleOut)
            assertHierarchicalCEPathTaken(rank, testId);
        // The hierarchical path leaves intraBatchSync at its initialized false. Off
        // that path ncclCeAlltoAllv issues one copy per non-empty destination and
        // compares the rank's total send bytes against the threshold.
        const bool expectIntraBatchSync =
            !requireScaleOut && nonEmptySends > kCeIntraBatchSyncFreq &&
            sendTotal * sizeof(float) >= kCeIntraBatchSyncMsgThreshold;
        assertCEBatchPath(expectIntraBatchSync, testId);
    }
};

// CE-MPI-A2AV-01: 2 ranks, small buffers.
TEST_F(CeMPI_AlltoAllv, TwoRanks)   { runAlltoAllv(kMinRanks2, kSmallCount,  "CeMPI_AlltoAllv/TwoRanks"); }
// CE-MPI-A2AV-02: 4 ranks, medium buffers.
TEST_F(CeMPI_AlltoAllv, FourRanks)  { runAlltoAllv(kMinRanks4, kMediumCount, "CeMPI_AlltoAllv/FourRanks"); }
// CE-MPI-A2AV-03: 8 ranks (default production topology), medium buffers.
TEST_F(CeMPI_AlltoAllv, EightRanks) { runAlltoAllv(kMinRanks8, kMediumCount, "CeMPI_AlltoAllv/EightRanks"); }
// CE-MPI-A2AV-04: Odd rank count (3) — non-power-of-two op layout vs 2/4/8 ranks.
TEST_F(CeMPI_AlltoAllv, ThreeRanks) { runAlltoAllv(3,          kSmallCount,  "CeMPI_AlltoAllv/ThreeRanks"); }
// CE-MPI-A2AV-04b: more than 8 destinations and >= 512 MiB of sends, so the
// single-node batch takes the intraBatchSync path. Smaller cases only assert
// the negative.
TEST_F(CeMPI_AlltoAllv, IntraBatchSync)
{
    runAlltoAllv(kIntraBatchMinRanks, kIntraBatchCount, "CeMPI_AlltoAllv/IntraBatchSync",
                 /*requireScaleOut=*/false, /*scaleOutIters=*/1, kIntraBatchMaxRanks);
}
// CE-MPI-A2AV-05: Multi-node RMA proxy + intra-node CE path.
TEST_F(CeMPI_AlltoAllv, MultiNodeHierarchical)
{
    runAlltoAllv(kMinRanks4, kSmallCount, "CeMPI_AlltoAllv/MultiNodeHierarchical", true);
}
// CE-MPI-A2AV-06: 68 MiB largest pair crosses the 64 MiB hierarchical chunk boundary;
// smaller pairs stay single-chunk, so chunk width must come from the global max.
TEST_F(CeMPI_AlltoAllv, MultiNodeHierarchicalChunkBoundary)
{
    runAlltoAllv(kMinRanks4, kChunkBoundaryCount,
                 "CeMPI_AlltoAllv/MultiNodeHierarchicalChunkBoundary", true, 1,
                 kChunkBoundaryMaxRanks);
}
// CE-MPI-A2AV-07: Zero-byte remote and local pairs; puts and waits must skip the same peers.
TEST_F(CeMPI_AlltoAllv, MultiNodeHierarchicalSparse)
{
    runAlltoAllv(kMinRanks4, kSmallCount, "CeMPI_AlltoAllv/MultiNodeHierarchicalSparse", true,
                 kScaleOutIters, MPITestConstants::kNoProcessLimit, /*sparse=*/true);
}

// ===========================================================================
// CeMPI_Scatter – ncclScatter CE correctness + log verification
// ===========================================================================

class CeMPI_Scatter : public CeMPITest
{
protected:
    // Hierarchical CE does not implement Scatter; multi-node runs take the SM path.
    bool isCeExpected() const override { return isCeDispatchConfigured(test_comm_) && !isMultiNodeTest(); }
    // Root sends block r to rank r; non-root send bufs are registered but ignored.
    void runScatter(int minRanks, size_t count, int root, const char* testId)
    {
        if(!validateTestPrerequisites(minRanks))
            GTEST_SKIP() << "Need >= " << minRanks << " MPI ranks";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        SymBuf sendSym, recvSym;
        ASSERT_EQ(ncclSuccess,
                  allocSymBuf(count * static_cast<size_t>(nRanks) * sizeof(float), sendSym));
        ASSERT_EQ(ncclSuccess, allocSymBuf(count * sizeof(float), recvSym));

        if(rank == root)
            fillBlockPattern(sendSym.ptr, count * static_cast<size_t>(nRanks), count);

        ASSERT_EQ(ncclSuccess,
                  ncclScatter(sendSym.ptr, recvSym.ptr, count, ncclFloat32, root,
                              getActiveCommunicator(), getActiveStream()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        ASSERT_TRUE(verifyRankScalar(recvSym.ptr, count, rank))
            << "Rank " << rank << ": Scatter data verification failed";

        assertCEPathTakenOnRoot(root, rank, testId);
        // Root sends nRanks chunks; chunkBytes = count * sizeof(float)
        assertCEBatchPathOnRoot(ceExpectIntraBatchSync(nRanks, count * sizeof(float)),
                                root, rank, testId);
    }
};

// CE-MPI-SCT-01: 4 ranks, root = 0.
TEST_F(CeMPI_Scatter, FourRanksRoot0)  { runScatter(kMinRanks4, kSmallCount, 0, "CeMPI_Scatter/FourRanksRoot0"); }
// CE-MPI-SCT-02: 4 ranks, non-zero root (root = 1).
TEST_F(CeMPI_Scatter, FourRanksRoot1)  { runScatter(kMinRanks4, kSmallCount, 1, "CeMPI_Scatter/FourRanksRoot1"); }
// CE-MPI-SCT-03: 8 ranks (default production topology), root = 0.
TEST_F(CeMPI_Scatter, EightRanksRoot0) { runScatter(kMinRanks8, kSmallCount, 0, "CeMPI_Scatter/EightRanksRoot0"); }

// ===========================================================================
// CeMPI_Gather – ncclGather CE correctness + log verification
// ===========================================================================

class CeMPI_Gather : public CeMPITest
{
protected:
    // Hierarchical CE does not implement Gather; multi-node runs take the SM path.
    bool isCeExpected() const override { return isCeDispatchConfigured(test_comm_) && !isMultiNodeTest(); }
    // All ranks send; root gathers into block-pattern recvbuf; non-root recv bufs registered.
    void runGather(int minRanks, size_t count, int root, const char* testId)
    {
        if(!validateTestPrerequisites(minRanks))
            GTEST_SKIP() << "Need >= " << minRanks << " MPI ranks";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        SymBuf sendSym, recvSym;
        ASSERT_EQ(ncclSuccess, allocSymBuf(count * sizeof(float), sendSym));
        ASSERT_EQ(ncclSuccess,
                  allocSymBuf(count * static_cast<size_t>(nRanks) * sizeof(float), recvSym));

        fillRankScalar(sendSym.ptr, count, rank);

        ASSERT_EQ(ncclSuccess,
                  ncclGather(sendSym.ptr, recvSym.ptr, count, ncclFloat32, root,
                             getActiveCommunicator(), getActiveStream()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        if(rank == root)
        {
            ASSERT_TRUE(verifyBlockPattern(recvSym.ptr, count * static_cast<size_t>(nRanks), count))
                << "Rank " << rank << " (root): Gather data verification failed";
        }

        assertCEPathTakenOnRoot(root, rank, testId);
        // Root receives nRanks chunks; chunkBytes = count * sizeof(float)
        assertCEBatchPathOnRoot(ceExpectIntraBatchSync(nRanks, count * sizeof(float)),
                                root, rank, testId);
    }
};

// CE-MPI-GTH-01: 4 ranks, root = 0.
TEST_F(CeMPI_Gather, FourRanksRoot0)  { runGather(kMinRanks4, kSmallCount, 0, "CeMPI_Gather/FourRanksRoot0"); }
// CE-MPI-GTH-02: 4 ranks, non-zero root (root = 1).
TEST_F(CeMPI_Gather, FourRanksRoot1)  { runGather(kMinRanks4, kSmallCount, 1, "CeMPI_Gather/FourRanksRoot1"); }
// CE-MPI-GTH-03: 8 ranks (default production topology), root = 0.
TEST_F(CeMPI_Gather, EightRanksRoot0) { runGather(kMinRanks8, kSmallCount, 0, "CeMPI_Gather/EightRanksRoot0"); }

// ===========================================================================
// CeMPI_AllReduce – ncclAllReduce CE AR correctness + log verification
// ===========================================================================

class CeMPI_AllReduce : public CeMPITest
{
protected:
    std::unique_ptr<MPIHelpers::MpiEnvGuard> ceAllReduceGuard_;
    std::unique_ptr<MPIHelpers::MpiEnvGuard> ceArStagingGuard_;

    void SetUp() override
    {
        CeMPITest::SetUp();
        ceAllReduceGuard_ = std::make_unique<MPIHelpers::MpiEnvGuard>("RCCL_CE_ALLREDUCE", "1");
        // Pin before any createTestCommunicator in this suite. rcclParamCeArStagingBytes
        // caches on first read; a late guard in MaxOp/MinOp alone cannot override a
        // default latched by TwoRanks/FourRanks/etc.
        ceArStagingGuard_ =
            std::make_unique<MPIHelpers::MpiEnvGuard>("RCCL_CE_AR_STAGING_BYTES", "16777216");
    }

    void TearDown() override
    {
        ceArStagingGuard_.reset();
        ceAllReduceGuard_.reset();
        CeMPITest::TearDown();
    }

    // Assert the chunk layout ncclCeAllReduce() actually picked, read back from its
    // own INFO line. minChunksPerShard = 0 skips the check; >= 2 requires the
    // multi-chunk pipeline to have run rather than the single-shot path, which
    // logs the same CE marker and would otherwise pass unnoticed.
    void assertCEAllReduceChunking(size_t minChunksPerShard, const char* context)
    {
        if(!isCeAllReduceExpected() || minChunksPerShard == 0)
        {
            return;
        }

        const size_t chunksPerShard = ceLogChunksPerShard(readAllLogs());
        EXPECT_GE(chunksPerShard, minChunksPerShard)
            << context << ": expected chunksPerShard >= " << minChunksPerShard
            << " but the CE AllReduce log reports " << chunksPerShard
            << " (single-shot path taken, pipeline not exercised)";
        TEST_INFO("%s: chunk layout assertion — chunksPerShard=%zu", context, chunksPerShard);
    }

    // exactChunksPerShard > 0 pins the chunk layout instead of bounding it from
    // below. iterations > 1 runs back-to-back calls so a missed doorbell reset
    // between calls fails the second one.
    void runAllReduce(int minRanks, size_t count, ncclRedOp_t op, const char* testId,
                      size_t minChunksPerShard = 0, size_t exactChunksPerShard = 0,
                      int iterations = 1)
    {
        if(!validateTestPrerequisites(minRanks))
            GTEST_SKIP() << "Need >= " << minRanks << " MPI ranks";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        const size_t alignedCount = ceAllReduceAlignedCount(count, nRanks);
        const size_t bytes        = alignedCount * sizeof(float);

        SymBuf sendSym, recvSym;
        ASSERT_EQ(ncclSuccess, allocSymBuf(bytes, sendSym));
        ASSERT_EQ(ncclSuccess, allocSymBuf(bytes, recvSym));

        int predictedAlgo = -1, proto = 0, nChannels = 0;
        ASSERT_EQ(ncclSuccess,
                  rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncAllReduce, alignedCount, ncclFloat32, op,
                                      sendSym.ptr, recvSym.ptr, /*graphCapturing=*/0, &predictedAlgo, &proto,
                                      &nChannels));
        if(isCeAllReduceExpected())
        {
            // Under CTAPolicy=ZERO an available CE registered path beats symk, so the reporter must name a CE variant.
            ASSERT_TRUE(isCeAllReduceAlgo(predictedAlgo)) << testId << ": predicted algo " << predictedAlgo
                                                          << " is not a CE AllReduce variant";
        }

        for(int iter = 0; iter < iterations; ++iter)
        {
            const size_t shift = static_cast<size_t>(iter);
            ASSERT_EQ(hipSuccess,
                      initializeBufferWithPattern<float>(sendSym.ptr, alignedCount, [rank, shift](size_t i) {
                          return ceRankIndexValueFloat(rank, i + shift);
                      }));
            if(op == ncclSum)
            {
                ASSERT_EQ(hipSuccess, hipMemset(recvSym.ptr, 0xFF, bytes));
            }
            ASSERT_EQ(ncclSuccess,
                      ncclAllReduce(sendSym.ptr, recvSym.ptr, alignedCount, ncclFloat32, op,
                                    getActiveCommunicator(), getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

            if(op == ncclSum)
            {
                ASSERT_TRUE(verifyBufferData<float>(recvSym.ptr, alignedCount, [nRanks, shift](size_t i) {
                    return ceRankIndexSumFloat(nRanks, i + shift);
                }))
                    << "Rank " << rank << ": CE AllReduce Sum verification failed on iteration " << iter;
            }
        }

        assertCEAllReducePathTaken(testId);
        assertCEAllReduceChunking(minChunksPerShard, testId);
        if(isCeAllReduceExpected() && exactChunksPerShard > 0)
        {
            EXPECT_EQ(ceLogChunksPerShard(readAllLogs()), exactChunksPerShard)
                << testId << ": expected exactly " << exactChunksPerShard << " chunks per shard";
        }
    }

    // Max/Min/Prod on symmetric windows: symk does not request non-Sum, so after the first call CE 2-shot can take over from registered.
    // Prod uses a 1.0/2.0 fill so the product across ranks is at most 2^nRanks and exact in float32.
    // Period 3, not 2: at 2 ranks a period-2 fill gives every element one 1.0 and one 2.0, so the
    // product equals the max and a Prod routed to the Max reducer would still pass.
    void runCeOnlyAllReduce(ncclRedOp_t op, const char* testId)
    {
        if(!validateTestPrerequisites(kMinRanks2))
        {
            GTEST_SKIP() << "Need >= " << kMinRanks2 << " MPI ranks";
        }
        int             device = 0;
        hipDeviceProp_t prop{};
        ASSERT_EQ(hipSuccess, hipGetDevice(&device));
        ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&prop, device));
        const std::string arch(prop.gcnArchName);
        const bool archOk = arch.find("gfx942") != std::string::npos || arch.find("gfx950") != std::string::npos;
        const bool ceOk   = isCeAllReduceDispatchConfigured() && !isMultiNodeTest();
        const std::string skipReason = mpiCoordinatedSkipReason(
            !archOk || !ceOk, !ceOk ? "Needs single-node CE AllReduce dispatch (NCCL_CTA_POLICY=2 NCCL_CUMEM_ENABLE=1 "
                                      "NCCL_LOCAL_REGISTER=0 RCCL_CE_ALLREDUCE=1)"
                                    : "CE AllReduce caps for this case are tuned for gfx942/gfx950 only");
        if(!skipReason.empty())
        {
            GTEST_SKIP() << skipReason;
        }

        // Staging size is pinned in SetUp (see ceArStagingGuard_).
        ASSERT_EQ(ncclSuccess, createTestCommunicator());
        ncclComm_t comm = getActiveCommunicator();
        if(!isCeAllReduceDispatchConfigured(comm))
        {
            GTEST_SKIP() << "No symmetric memory on this communicator (cuMem unavailable), so CE AllReduce never runs";
        }
        int        rank{}, nRanks{};
        ncclCommUserRank(comm, &rank);
        ncclCommCount(comm, &nRanks);

        const size_t count = ceAllReduceAlignedCount(kCeOnlyTotalBytes / sizeof(float), nRanks);
        const size_t bytes = count * sizeof(float);
        SymBuf       sendSym, recvSym;
        ASSERT_EQ(ncclSuccess, allocSymBuf(bytes, sendSym));
        ASSERT_EQ(ncclSuccess, allocSymBuf(bytes, recvSym));

        const auto value = [op](int r, size_t i) {
            if(op == ncclProd)
            {
                return ((i + static_cast<size_t>(r)) % 3) ? 2.0f : 1.0f;
            }
            return static_cast<float>((i + static_cast<size_t>(r) * kCeOnlyRankStride) % kCeOnlyValueRange);
        };
        ASSERT_EQ(hipSuccess, initializeBufferWithPattern<float>(sendSym.ptr, count,
                                                                [rank, value](size_t i) { return value(rank, i); }));
        const auto expected = [nRanks, op, value](size_t i) {
            float acc = value(0, i);
            for(int r = 1; r < nRanks; ++r)
            {
                switch(op)
                {
                    case ncclMax: acc = std::max(acc, value(r, i)); break;
                    case ncclMin: acc = std::min(acc, value(r, i)); break;
                    case ncclProd: acc *= value(r, i); break;
                    default: ADD_FAILURE() << "runCeOnlyAllReduce: unsupported op " << op; break;
                }
            }
            return acc;
        };

        for(int iter = 0; iter < kCeOnlyIters; ++iter)
        {
            // Fresh comm: no CE staging before the first call, so registered CE runs first and allocates it for 2-shot.
            const int wantAlgo = (iter == 0) ? static_cast<int>(RCCL_CE_REGISTERED) : static_cast<int>(RCCL_CE_2SHOT);
            int       algo = -1, proto = 0, nChannels = 0;
            ASSERT_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, count, ncclFloat32, op, sendSym.ptr,
                                                       recvSym.ptr, /*graphCapturing=*/0, &algo, &proto, &nChannels));
            ASSERT_EQ(wantAlgo, algo) << testId << ": iteration " << iter << " predicted the wrong AllReduce backend";

            // NaN-fill the output so a skipped or partial reduction cannot match the expected values.
            ASSERT_EQ(hipSuccess, hipMemset(recvSym.ptr, 0xFF, bytes));
            ASSERT_EQ(ncclSuccess, ncclAllReduce(sendSym.ptr, recvSym.ptr, count, ncclFloat32, op, comm,
                                                 getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

            size_t badIndex = 0;
            float  want = 0.0f, got = 0.0f;
            ASSERT_TRUE(verifyBufferData<float>(recvSym.ptr, count, expected, /*num_samples=*/0, /*tolerance=*/0.0,
                                                &badIndex, &want, &got))
                << testId << ": rank " << rank << " iteration " << iter << " mismatch at element " << badIndex
                << ": expected " << want << ", got " << got;
        }

        assertCEAllReducePathTaken(testId);
        assertCEAllReduceChunking(kCeOnlyMinChunksPerShard, testId);
    }
};

// CE-MPI-AR-01: 2 ranks, small buffers.
TEST_F(CeMPI_AllReduce, TwoRanks)
{
    runAllReduce(kMinRanks2, kSmallCount, ncclSum, "CeMPI_AllReduce/TwoRanks");
}
// CE-MPI-AR-02: 4 ranks, medium buffers.
TEST_F(CeMPI_AllReduce, FourRanks)
{
    runAllReduce(kMinRanks4, kMediumCount, ncclSum, "CeMPI_AllReduce/FourRanks");
}
// CE-MPI-AR-03: 8 ranks, medium buffers.
TEST_F(CeMPI_AllReduce, EightRanks)
{
    runAllReduce(kMinRanks8, kMediumCount, ncclSum, "CeMPI_AllReduce/EightRanks");
}
// CE-MPI-AR-04: Odd rank count (3) with count aligned to 3.
TEST_F(CeMPI_AllReduce, ThreeRanks)
{
    runAllReduce(3, kSmallCount, ncclSum, "CeMPI_AllReduce/ThreeRanks");
}
// CE-MPI-AR-05: Large message on the single-shot path. At 8 MiB total a shard
// still fits one staging slot at any rank count, so despite the size this does
// not pipeline; CE-MPI-AR-06 covers the multi-chunk path.
TEST_F(CeMPI_AllReduce, LargeMessage)
{
    const size_t largeCount = 8 * 1024 * 1024 / sizeof(float); // 8 MiB total
    runAllReduce(kMinRanks4, largeCount, ncclSum, "CeMPI_AllReduce/LargeMessage");
}

// CE-MPI-AR-06: Multi-chunk pipeline (chunksPerShard >= 2).
//
// ncclCeAllReduce() pipelines only when a shard does not fit one staging slot,
// i.e. once the message passes RCCL_CE_AR_2SHOT_MAX_BYTES. That cap does not gate
// this path: it only sets ceAllReduceFits in taskAppend(), which gates the
// unregistered "force" branch. With symmetric windows registered — as allocSymBuf
// does here — ceAvailable alone selects CE, at any size.
//
// This exercises the persistent reduce kernel's double-buffered slot recycling,
// the cross-rank signal doorbells and the Phase 3 drain loop, none of which run
// on the single-shot path. At a non-power-of-two rank count it additionally hits
// the partial tail chunk and the slotChunkBytes rounding from ce75b9a1.
TEST_F(CeMPI_AllReduce, PipelinedMultiChunk)
{
    const size_t pipelinedCount = kPipelinedTotalBytes / sizeof(float);
    runAllReduce(kMinRanks2, pipelinedCount, ncclSum, "CeMPI_AllReduce/PipelinedMultiChunk",
                 /*minChunksPerShard=*/2);
}

// CE-MPI-AR-07: Max on symmetric windows covers CE registered then CE 2-shot on one comm.
TEST_F(CeMPI_AllReduce, MaxOp128MiB)
{
    runCeOnlyAllReduce(ncclMax, "CeMPI_AllReduce/MaxOp128MiB");
}

// CE-MPI-AR-08: Min on symmetric windows, same selection as CE-MPI-AR-07.
TEST_F(CeMPI_AllReduce, MinOp128MiB)
{
    runCeOnlyAllReduce(ncclMin, "CeMPI_AllReduce/MinOp128MiB");
}

// CE-MPI-AR-09: Exactly two chunks per shard, the no-reuse path where the reduce
// kernel leaves doorbells latched and the host clears them after the closing
// barrier. With the 16 MiB staging pin a 24 MiB message is 1.5 slots per shard,
// which is 2 chunks at 3+ ranks (2 ranks hit the 4 MiB chunk floor and get 3).
// Two back-to-back calls so a missed doorbell reset fails the second.
TEST_F(CeMPI_AllReduce, TwoChunkNoReuse24MiB)
{
    const size_t count = 24ull * 1024 * 1024 / sizeof(float);
    runAllReduce(kMinRanks8, count, ncclSum, "CeMPI_AllReduce/TwoChunkNoReuse24MiB",
                 /*minChunksPerShard=*/0, /*exactChunksPerShard=*/2, /*iterations=*/2);
}

// CE-MPI-AR-10: Prod on symmetric windows, same selection as CE-MPI-AR-07. No other
// CE test uses Prod, so this is the only case that runs ReduceOp<T, ncclProd>::apply
// in the CE local reduce kernel.
TEST_F(CeMPI_AllReduce, ProdOp)
{
    runCeOnlyAllReduce(ncclProd, "CeMPI_AllReduce/ProdOp");
}

// ===========================================================================
// CeMPI_ReduceScatter – CE correctness with CTA_POLICY_ZERO, including
// rank-varying in-place output alignment.
// ===========================================================================

class CeMPI_ReduceScatter : public CeMPITest
{
protected:
    std::unique_ptr<MPIHelpers::MpiEnvGuard> ceReduceScatterGuard_;

    void SetUp() override
    {
        CeMPITest::SetUp();
        ceReduceScatterGuard_ =
            std::make_unique<MPIHelpers::MpiEnvGuard>("RCCL_CE_REDUCESCATTER", "1");
    }

    void TearDown() override
    {
        ceReduceScatterGuard_.reset();
        CeMPITest::TearDown();
    }

    bool isCeReduceScatterExpected() const
    {
        return isCeReduceScatterDispatchConfigured() && !isMultiNodeTest();
    }

    void assertCEPathTaken(const char* context, size_t recvcount, ncclDataType_t datatype,
                           ncclRedOp_t op, const void* sendbuff, void* recvbuff)
    {
        const std::string log = readAllLogs();
        if(isCeReduceScatterExpected())
        {
            EXPECT_TRUE(ceLogShowsReduceScatterPath(log))
                << context << ": CE ReduceScatter log marker absent";
            const size_t chunksPerShard = ceLogChunksPerShard(log);
            const char* expectedReducer = ceExpectedReduceScatterReducer(chunksPerShard);
            EXPECT_TRUE(ceLogShowsReduceScatterReducer(log, expectedReducer))
                << context << ": expected reducer=" << expectedReducer
                << " (chunksPerShard=" << chunksPerShard << ")";
            int algo = 0, proto = 0, nChannels = 0;
            ASSERT_EQ(ncclSuccess,
                      rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncReduceScatter, recvcount,
                                          datatype, op, sendbuff, recvbuff, /*graphCapturing=*/0, &algo,
                                          &proto, &nChannels))
                << context << ": rcclGetCollImplInfo failed";
            EXPECT_TRUE(algo == static_cast<int>(RCCL_CE_2SHOT) ||
                        algo == static_cast<int>(RCCL_CE_REGISTERED))
                << context << ": rcclGetCollImplInfo must report a CE algo when CE ran"
                << " (algo=" << algo << ")";
            const int maxBlocks =
                MPIHelpers::getEnvParam<int>("RCCL_CE_REDUCE_MAX_BLOCKS", NCCL_CE_REDUCE_DEFAULT_BLOCKS);
            EXPECT_LE(nChannels, maxBlocks)
                << context << ": nChannels=" << nChannels << " exceeds RCCL_CE_REDUCE_MAX_BLOCKS="
                << maxBlocks;
        }
        else
        {
            EXPECT_FALSE(ceLogShowsReduceScatterPath(log))
                << context << ": CE ReduceScatter ran without its prerequisites";
        }
    }

    void runReduceScatter(size_t recvcount, bool inPlace, const char* testId)
    {
        if(!validateTestPrerequisites(kMinRanks2))
            GTEST_SKIP() << "Need >= " << kMinRanks2 << " MPI ranks";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);

        const size_t totalElem = recvcount * static_cast<size_t>(nRanks);
        void* sendBuf = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&sendBuf, totalElem * sizeof(float)));
        RCCLTestGuards::DeviceBufferAutoGuard sendGuard(sendBuf);
        ASSERT_EQ(hipSuccess,
                  initializeBufferWithPattern<float>(sendBuf, totalElem,
                                                     [rank](size_t i) { return ceRankIndexValueFloat(rank, i); }));

        void* recvAllocation = nullptr;
        float* recvBuf = nullptr;
        if(inPlace)
        {
            recvBuf = static_cast<float*>(sendBuf) + static_cast<size_t>(rank) * recvcount;
        }
        else
        {
            ASSERT_EQ(hipSuccess, hipMalloc(&recvAllocation, recvcount * sizeof(float)));
            recvBuf = static_cast<float*>(recvAllocation);
        }
        RCCLTestGuards::DeviceBufferAutoGuard recvGuard(recvAllocation);

        ASSERT_EQ(ncclSuccess,
                  ncclReduceScatter(sendBuf, recvBuf, recvcount, ncclFloat32, ncclSum,
                                    getActiveCommunicator(), getActiveStream()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        // Output element j on this rank reduces input index rank * recvcount + j.
        const size_t shardBase = static_cast<size_t>(rank) * recvcount;
        ASSERT_TRUE(verifyBufferData<float>(recvBuf, recvcount, [nRanks, shardBase](size_t j) {
            return ceRankIndexSumFloat(nRanks, shardBase + j);
        }))
            << "Rank " << rank << ": CE ReduceScatter Sum verification failed";
        assertCEPathTaken(testId, recvcount, ncclFloat32, ncclSum, sendBuf, recvBuf);
    }

    // Primus GPT-OSS BF16 Avg ReduceScatter shapes. grouped wraps the call in
    // ncclGroupStart/End; minChunksPerShard > 0 requires the multi-chunk path.
    // iterations > 1 runs the collective back-to-back so a missing doorbell
    // reset between calls is visible.
    void runBfloat16Average(size_t recvcount, bool grouped, size_t minChunksPerShard,
                            const char* testId, int iterations = 1,
                            bool expectMaxBlocks = false)
    {
        if(!validateTestPrerequisites(kMinRanks8))
            GTEST_SKIP() << "Need >= " << kMinRanks8 << " MPI ranks";

        ASSERT_EQ(ncclSuccess, createTestCommunicator());

        int rank{}, nRanks{};
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);
        const size_t totalElem = recvcount * static_cast<size_t>(nRanks);
        const size_t period    = ceBf16ValuePeriod(nRanks);

        hip_bfloat16* sendBuf = nullptr;
        hip_bfloat16* recvBuf = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&sendBuf, totalElem * sizeof(hip_bfloat16)));
        ASSERT_EQ(hipSuccess, hipMalloc(&recvBuf, recvcount * sizeof(hip_bfloat16)));
        RCCLTestGuards::DeviceBufferAutoGuard sendGuard(sendBuf);
        RCCLTestGuards::DeviceBufferAutoGuard recvGuard(recvBuf);
        const size_t shardBase = static_cast<size_t>(rank) * recvcount;
        for(int iter = 0; iter < iterations; ++iter)
        {
            const size_t shift = static_cast<size_t>(iter);
            ASSERT_EQ(hipSuccess, initializeBufferWithPattern<hip_bfloat16>(
                                      sendBuf, totalElem, [rank, period, shift](size_t i) {
                                          return hip_bfloat16(ceRankIndexValueBf16(rank, i + shift, period));
                                      }));
            const auto expected = [nRanks, shardBase, period, shift](size_t j) {
                return hip_bfloat16(ceRankIndexAvgBf16(nRanks, shardBase + j + shift, period));
            };
            ASSERT_EQ(hipSuccess, hipMemset(recvBuf, 0xFF, recvcount * sizeof(hip_bfloat16)));
            if(grouped)
                ASSERT_EQ(ncclSuccess, ncclGroupStart());
            ASSERT_EQ(ncclSuccess,
                      ncclReduceScatter(sendBuf, recvBuf, recvcount, ncclBfloat16, ncclAvg,
                                        getActiveCommunicator(), getActiveStream()));
            if(grouped)
                ASSERT_EQ(ncclSuccess, ncclGroupEnd());
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

            ASSERT_TRUE(verifyBufferData<hip_bfloat16>(recvBuf, recvcount, expected))
                << "Rank " << rank << ": CE ReduceScatter BF16 Avg verification failed"
                << " on iteration " << iter;
        }

        assertCEPathTaken(testId, recvcount, ncclBfloat16, ncclAvg, sendBuf, recvBuf);
        if(isCeReduceScatterExpected() && minChunksPerShard > 0)
        {
            EXPECT_GE(ceLogChunksPerShard(readAllLogs()), minChunksPerShard)
                << testId << ": expected chunksPerShard >= " << minChunksPerShard;
        }
        if(isCeReduceScatterExpected() && expectMaxBlocks)
        {
            int algo = 0, proto = 0, nChannels = 0;
            ASSERT_EQ(ncclSuccess,
                      rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncReduceScatter, recvcount,
                                          ncclBfloat16, ncclAvg, sendBuf, recvBuf, /*graphCapturing=*/0,
                                          &algo, &proto, &nChannels))
                << testId << ": rcclGetCollImplInfo failed for max-blocks check";
            const int maxBlocks =
                MPIHelpers::getEnvParam<int>("RCCL_CE_REDUCE_MAX_BLOCKS", NCCL_CE_REDUCE_DEFAULT_BLOCKS);
            EXPECT_EQ(nChannels, maxBlocks)
                << testId << ": pipelined BF16 Avg should use the full RCCL_CE_REDUCE_MAX_BLOCKS cap";
        }
    }
};

TEST_F(CeMPI_ReduceScatter, OutOfPlace)
{
    runReduceScatter(kSmallCount, false, "CeMPI_ReduceScatter/OutOfPlace");
}

// recvcount=4097 floats makes recvbuff = sendbuff + rank*recvcount have a
// different 16-byte alignment on adjacent ranks. All ranks must still select
// CE, and the kernel must use scalar stores for the unaligned shards.
TEST_F(CeMPI_ReduceScatter, InPlaceRankVaryingAlignment)
{
    runReduceScatter(4097, true, "CeMPI_ReduceScatter/InPlaceRankVaryingAlignment");
}

// Primus GPT-OSS uses BF16 Avg for gradient ReduceScatter. Validate CE's
// sum-then-post-scale implementation through the public API on eight ranks.
TEST_F(CeMPI_ReduceScatter, Bfloat16Average)
{
    runBfloat16Average(kSmallCount, /*grouped=*/false, /*minChunksPerShard=*/0,
                       "CeMPI_ReduceScatter/Bfloat16Average");
}

// 4099 is not a multiple of the BF16 vector width (8), so the scalar CeReducePostOp
// Avg tail runs in addition to the packed body.
TEST_F(CeMPI_ReduceScatter, Bfloat16AverageScalarTail)
{
    runBfloat16Average(4099, /*grouped=*/false, /*minChunksPerShard=*/0,
                       "CeMPI_ReduceScatter/Bfloat16AverageScalarTail");
}

// Primus batches gradient collectives between ncclGroupStart/End. Exercise the
// queued CE dispatch path rather than only the eager public-API path above.
TEST_F(CeMPI_ReduceScatter, GroupedBfloat16Average)
{
    runBfloat16Average(kSmallCount, /*grouped=*/true, /*minChunksPerShard=*/0,
                       "CeMPI_ReduceScatter/GroupedBfloat16Average");
}

// GPT-OSS's gradient bucket is larger than a CE staging slot, so correctness
// also depends on recycling staging slots while the copy-engine stream fills
// later chunks. The default reducer uses two slots; the finite per-chunk mode
// reserves more. Keep this comfortably smaller than the production 2.23 GiB
// collective while still forcing three chunks per shard with the default
// 256 MiB per-slot staging capacity on eight ranks.
TEST_F(CeMPI_ReduceScatter, GroupedPipelinedBfloat16Average)
{
    constexpr size_t kShardBytes = 96ull * 1024 * 1024;
    const size_t recvcount = kShardBytes / sizeof(hip_bfloat16);
    runBfloat16Average(recvcount, /*grouped=*/true, /*minChunksPerShard=*/3,
                       "CeMPI_ReduceScatter/GroupedPipelinedBfloat16Average",
                       /*iterations=*/1, /*expectMaxBlocks=*/true);
}

// Shard just over one default staging slot on 8 ranks (256 MiB / 8 = 32 MiB) so
// chunksPerShard == 2. That takes the kernel no-reuse branch (totalSteps <=
// NCCL_CE_NUM_SLOTS). Run twice so a missing doorbell reset between calls fails.
TEST_F(CeMPI_ReduceScatter, GroupedTwoChunkNoReuseBfloat16Average)
{
    constexpr size_t kShardBytes = 48ull * 1024 * 1024;
    const size_t recvcount = kShardBytes / sizeof(hip_bfloat16);
    runBfloat16Average(recvcount, /*grouped=*/true, /*minChunksPerShard=*/2,
                       "CeMPI_ReduceScatter/GroupedTwoChunkNoReuseBfloat16Average",
                       /*iterations=*/2);
}

// ===========================================================================
// CeMPI_Fallback – CE not taken for AllReduce when RCCL_CE_ALLREDUCE is off
// ===========================================================================

class CeMPI_Fallback : public CeMPITest
{};

// CE-MPI-FALLBACK-01: AllReduce does not use CE AR unless RCCL_CE_ALLREDUCE=1.
// Plain hipMalloc avoids the symmetric-SM kernel path (absent with GENERATE_SYM_KERNELS=OFF).
TEST_F(CeMPI_Fallback, AllReduceNeverUsesCE)
{
    using namespace RCCLTestGuards;
    if(!validateTestPrerequisites(kMinRanks2))
        GTEST_SKIP() << "Need >= 2 MPI ranks";

    ASSERT_EQ(ncclSuccess, createTestCommunicator());

    int rank{}, nRanks{};
    ncclCommUserRank(getActiveCommunicator(), &rank);
    ncclCommCount(getActiveCommunicator(), &nRanks);

    const size_t count = kSmallCount;
    const size_t bytes = count * sizeof(float);

    // Plain hipMalloc (not symmetric) is intentional: avoids the sym-SM kernel path.
    // DeviceBufferAutoGuard ensures hipFree on all exit paths including early ASSERTs.
    void* sendBuf = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&sendBuf, bytes));
    DeviceBufferAutoGuard sendGuard(sendBuf);

    void* recvBuf = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&recvBuf, bytes));
    DeviceBufferAutoGuard recvGuard(recvBuf);

    fillRankScalar(sendBuf, count, rank);

    ASSERT_EQ(ncclSuccess,
              ncclAllReduce(sendBuf, recvBuf, count, ncclFloat32, ncclSum,
                            getActiveCommunicator(), getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    const float expected = static_cast<float>(nRanks * (nRanks + 1) / 2);
    ASSERT_TRUE(verifyBufferData<float>(recvBuf, count,
                                        [expected](size_t) { return expected; }))
        << "Rank " << rank << ": AllReduce data verification failed";

    assertCEPathNotTaken("CeMPI_Fallback/AllReduceNeverUsesCE");
    EXPECT_FALSE(ceLogShowsAllReducePath(readAllLogs()))
        << "CE AllReduce path taken without RCCL_CE_ALLREDUCE=1";
}

// CE-MPI-FALLBACK-02: AllGather with plain hipMalloc (no symmetric window) falls back to SM.
// NCCL_CTA_POLICY is process-cached; bypassing CE via unregistered buffers is the correct approach.
TEST_F(CeMPI_Fallback, AllGatherFallbackToSMWhenCEDisabled)
{
    using namespace RCCLTestGuards;
    if(!validateTestPrerequisites(kMinRanks2))
        GTEST_SKIP() << "Need >= 2 MPI ranks";

    ASSERT_EQ(ncclSuccess, createTestCommunicator());

    int rank{}, nRanks{};
    ncclCommUserRank(getActiveCommunicator(), &rank);
    ncclCommCount(getActiveCommunicator(), &nRanks);

    const size_t count = kSmallCount;
    const size_t bytes = count * sizeof(float);

    // Plain hipMalloc (not symmetric) is intentional: ncclDevrFindWindow returns NULL
    // → CE dispatch condition false.  Guards ensure cleanup on all exit paths.
    void* sendBuf = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&sendBuf, bytes));
    DeviceBufferAutoGuard sendGuard(sendBuf);

    void* recvBuf = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&recvBuf, bytes * static_cast<size_t>(nRanks)));
    DeviceBufferAutoGuard recvGuard(recvBuf);

    fillRankScalar(sendBuf, count, rank);

    ASSERT_EQ(ncclSuccess,
              ncclAllGather(sendBuf, recvBuf, count, ncclFloat32,
                            getActiveCommunicator(), getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    ASSERT_TRUE(verifyBlockPattern(recvBuf, count * static_cast<size_t>(nRanks), count))
        << "Rank " << rank << ": AllGather (SM path) data verification failed";

    assertCEPathNotTaken("CeMPI_Fallback/AllGatherFallbackToSMWhenCEDisabled");
}

// CE-MPI-FALLBACK-03: Only send registered; recvWin == NULL → CE dispatch skipped, SM ring used.
TEST_F(CeMPI_Fallback, AllGatherRecvNotRegisteredFallsBackToSM)
{
    using namespace RCCLTestGuards;
    if(!validateTestPrerequisites(kMinRanks2))
        GTEST_SKIP() << "Need >= 2 MPI ranks";

    ASSERT_EQ(ncclSuccess, createTestCommunicator());

    int rank{}, nRanks{};
    ncclCommUserRank(getActiveCommunicator(), &rank);
    ncclCommCount(getActiveCommunicator(), &nRanks);

    const size_t count = kSmallCount;
    const size_t bytes = count * sizeof(float);

    // Send is a symmetric window; recv is plain hipMalloc (intentional) → CE condition fails.
    SymBuf sendSym;
    ASSERT_EQ(ncclSuccess, allocSymBuf(bytes, sendSym));

    void* recvBuf = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&recvBuf, bytes * static_cast<size_t>(nRanks)));
    DeviceBufferAutoGuard recvGuard(recvBuf);

    fillRankScalar(sendSym.ptr, count, rank);

    ASSERT_EQ(ncclSuccess,
              ncclAllGather(sendSym.ptr, recvBuf, count, ncclFloat32,
                            getActiveCommunicator(), getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    ASSERT_TRUE(verifyBlockPattern(recvBuf, count * static_cast<size_t>(nRanks), count))
        << "Rank " << rank << ": AllGather (partial-reg SM fallback) data verification failed";

    assertCEPathNotTaken("CeMPI_Fallback/AllGatherRecvNotRegisteredFallsBackToSM");
}

// ===========================================================================
// CeMPI_Stress – back-to-back repetitions stress test
// ===========================================================================

class CeMPI_Stress : public CeMPITest
{};

// CE-MPI-STRESS-01: 20 consecutive AllGather calls; validates ceSeqNum never desyncs.
TEST_F(CeMPI_Stress, AllGatherBackToBack20x)
{
    if(!validateTestPrerequisites(kMinRanks2))
        GTEST_SKIP() << "Need >= 2 MPI ranks";

    ASSERT_EQ(ncclSuccess, createTestCommunicator());

    int rank{}, nRanks{};
    ncclCommUserRank(getActiveCommunicator(), &rank);
    ncclCommCount(getActiveCommunicator(), &nRanks);

    const size_t count = kSmallCount;

    SymBuf sendSym, recvSym;
    ASSERT_EQ(ncclSuccess, allocSymBuf(count * sizeof(float), sendSym));
    ASSERT_EQ(ncclSuccess, allocSymBuf(count * nRanks * sizeof(float), recvSym));
    void* sendBuf = sendSym.ptr;
    void* recvBuf = recvSym.ptr;

    fillRankScalar(sendBuf, count, rank);

    for(int iter = 0; iter < kStressIters; ++iter)
    {
        ASSERT_EQ(ncclSuccess,
                  ncclAllGather(sendBuf, recvBuf, count, ncclFloat32,
                                getActiveCommunicator(), getActiveStream()))
            << "Iteration " << iter << " failed";
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()))
            << "Stream sync failed at iteration " << iter;

        ASSERT_TRUE(verifyBlockPattern(recvBuf, count * nRanks, count))
            << "Rank " << rank << ": AllGather data wrong at iteration " << iter;
    }

    assertCEPathTaken("CeMPI_Stress/AllGatherBackToBack20x");
}

// CE-MPI-STRESS-02: Interleave CE AllGather and SM AllReduce on same comm.
// Validates that CE DMA work and SM kernel work ordered on the same comm do
// not corrupt each other's state.
TEST_F(CeMPI_Stress, InterleavedCEAllGatherAndSMAllReduce)
{
    if(!validateTestPrerequisites(kMinRanks2))
        GTEST_SKIP() << "Need >= 2 MPI ranks";

    ASSERT_EQ(ncclSuccess, createTestCommunicator());

    int rank{}, nRanks{};
    ncclCommUserRank(getActiveCommunicator(), &rank);
    ncclCommCount(getActiveCommunicator(), &nRanks);

    const size_t count = kSmallCount;

    SymBuf agSendSym, agRecvSym;
    ASSERT_EQ(ncclSuccess, allocSymBuf(count * sizeof(float), agSendSym));
    ASSERT_EQ(ncclSuccess, allocSymBuf(count * nRanks * sizeof(float), agRecvSym));
    void* agSend = agSendSym.ptr;
    void* agRecv = agRecvSym.ptr;

    // AllReduce uses plain hipMalloc (intentional): symmetric buffers would route to a
    // sym-SM kernel absent with GENERATE_SYM_KERNELS=OFF → ncclUnhandledCudaError.
    // DeviceBufferAutoGuard ensures cleanup on all exit paths.
    void* arSend = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&arSend, count * sizeof(float)));
    RCCLTestGuards::DeviceBufferAutoGuard arSendGuard(arSend);

    void* arRecv = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&arRecv, count * sizeof(float)));
    RCCLTestGuards::DeviceBufferAutoGuard arRecvGuard(arRecv);

    fillRankScalar(agSend, count, rank);
    fillRankScalar(arSend, count, rank);

    const float arExpected = static_cast<float>(nRanks * (nRanks + 1) / 2);

    for(int iter = 0; iter < kInterleavedIters; ++iter)
    {
        ASSERT_EQ(ncclSuccess,
                  ncclAllGather(agSend, agRecv, count, ncclFloat32,
                                getActiveCommunicator(), getActiveStream()))
            << "AllGather iter " << iter;
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
        ASSERT_TRUE(verifyBlockPattern(agRecv, count * nRanks, count))
            << "AllGather data wrong at iter " << iter;

        ASSERT_EQ(ncclSuccess,
                  ncclAllReduce(arSend, arRecv, count, ncclFloat32, ncclSum,
                                getActiveCommunicator(), getActiveStream()))
            << "AllReduce iter " << iter;
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
        ASSERT_TRUE(verifyBufferData<float>(arRecv, count,
                                            [arExpected](size_t) { return arExpected; }))
            << "AllReduce data wrong at iter " << iter;
    }

    assertCEPathTaken("CeMPI_Stress/InterleavedCEAllGatherAndSMAllReduce");
}

// GPU multi-segment windows. Elastic rejection is UBR_MultiSegment.CE_Elastic_Gating.
class CeMPI_MultiSegment : public CeMPITest
{
protected:
    static constexpr int    kMaxRanks = 32;
    static constexpr size_t kSegBytes = 2u * 1024 * 1024;

    void skipUnlessHierarchical()
    {
        if(!validateTestPrerequisites(kMinRanks4, kMaxRanks))
        {
            GTEST_SKIP() << "Need 4 to " << kMaxRanks << " MPI ranks";
            return;
        }
        if(!isScaleOutTopology())
        {
            GTEST_SKIP() << "Need at least 2 nodes and 2 MPI ranks per node";
            return;
        }
        ASSERT_EQ(ncclSuccess, createTestCommunicator());
        if(!scaleOutPrerequisitesMet())
        {
            GTEST_SKIP() << "Hierarchical CE requires nNodes >= 8, hierarchicalCommsInitialized, "
                            "symmetric memory, and an RMA context";
            return;
        }
    }

    void skipUnlessSingleNode()
    {
        if(!validateTestPrerequisites(kMinRanks2, kMaxRanks))
        {
            GTEST_SKIP() << "Need 2 to " << kMaxRanks << " MPI ranks";
            return;
        }
        if(isMultiNodeTest())
        {
            GTEST_SKIP() << "Single-node CE requires exactly one node";
            return;
        }
        ASSERT_EQ(ncclSuccess, createTestCommunicator());
        auto* comm = static_cast<ncclComm*>(getActiveCommunicator());
        if(comm == nullptr || comm->nNodes != 1)
        {
            GTEST_SKIP() << "Single-node CE requires nNodes == 1";
            return;
        }
    }

    bool allocPair(bool allGather, int nRanks,
                   RCCLMultiSegmentTests::VmmWindow& send,
                   RCCLMultiSegmentTests::VmmWindow& recv)
    {
        int dev = 0;
        if(hipGetDevice(&dev) != hipSuccess)
            return false;
        if(!RCCLMultiSegmentTests::AllocUniformGpu(dev, 2, kSegBytes, &send))
            return false;
        const size_t recvSeg = allGather ? send.totalSize * static_cast<size_t>(nRanks) / 2
                                         : kSegBytes;
        return RCCLMultiSegmentTests::AllocUniformGpu(dev, 2, recvSeg, &recv);
    }

    enum class Coll { AllGather, AlltoAll, AlltoAllv, Scatter, Gather, AllReduce };

    void run(Coll coll, const char* testId, bool hierarchical = true)
    {
        if(hierarchical)
            skipUnlessHierarchical();
        else
            skipUnlessSingleNode();
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;

        int rank = 0, nRanks = 0;
        ncclCommUserRank(getActiveCommunicator(), &rank);
        ncclCommCount(getActiveCommunicator(), &nRanks);
        const bool exchange = coll == Coll::AlltoAll || coll == Coll::AlltoAllv;
        if(exchange && nRanks >= 8 && !isCeAlltoAllDispatchConfigured())
        {
            GTEST_SKIP() << "CE AlltoAll needs RCCL_DDA_ENABLE=0; DDA IPC claims AlltoAll first";
            return;
        }

        const bool gatherLayout = coll == Coll::AllGather || coll == Coll::Gather;
        const bool scatter       = coll == Coll::Scatter;
        RCCLMultiSegmentTests::VmmWindow smallWin, largeWin;
        const bool allocated = allocPair(gatherLayout || scatter, nRanks, smallWin, largeWin);
        auto vmmCleanup = RCCLTestGuards::makeScopeGuard([&]() {
            RCCLMultiSegmentTests::FreeVmmWindow(smallWin);
            RCCLMultiSegmentTests::FreeVmmWindow(largeWin);
        });
        const std::string why = mpiCoordinatedSkipReason(
            !allocated, "multi-segment VMM allocation unavailable");
        if(!why.empty())
        {
            GTEST_SKIP() << why;
            return;
        }
        // allocPair(true) builds a small send and an nRanks-times receive.
        // Scatter is that pair swapped.
        RCCLMultiSegmentTests::VmmWindow& send = scatter ? largeWin : smallWin;
        RCCLMultiSegmentTests::VmmWindow& recv = scatter ? smallWin : largeWin;

        const size_t elemBytes = sizeof(float);
        size_t count = 0;
        if(gatherLayout)
        {
            ASSERT_EQ(send.totalSize % elemBytes, 0u);
            count = send.totalSize / elemBytes;
            ASSERT_GE(recv.totalSize, count * static_cast<size_t>(nRanks) * elemBytes);
        }
        else if(scatter)
        {
            ASSERT_EQ(recv.totalSize % elemBytes, 0u);
            count = recv.totalSize / elemBytes;
            ASSERT_GE(send.totalSize, count * static_cast<size_t>(nRanks) * elemBytes);
        }
        else if(coll == Coll::AllReduce)
        {
            ASSERT_EQ(send.totalSize, recv.totalSize);
            ASSERT_EQ(send.totalSize % elemBytes, 0u);
            count = send.totalSize / elemBytes;
            if(nRanks <= 0 || count % static_cast<size_t>(nRanks) != 0)
            {
                GTEST_SKIP() << "CE AllReduce requires count divisible by nRanks";
                return;
            }
        }
        else
        {
            ASSERT_EQ(send.totalSize, recv.totalSize);
            if(send.totalSize % (static_cast<size_t>(nRanks) * elemBytes) != 0)
            {
                GTEST_SKIP() << "element count is not divisible by nRanks";
                return;
            }
            count = send.totalSize / (static_cast<size_t>(nRanks) * elemBytes);
        }

        ncclWindow_t sendWin = nullptr;
        ncclWindow_t recvWin = nullptr;
        auto winCleanup = RCCLTestGuards::makeScopeGuard([&]() {
            if(sendWin) ncclCommWindowDeregister(getActiveCommunicator(), sendWin);
            if(recvWin) ncclCommWindowDeregister(getActiveCommunicator(), recvWin);
        });
        ASSERT_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), send.ptr, send.totalSize, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
        ASSERT_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), recv.ptr, recv.totalSize, &recvWin, NCCL_WIN_COLL_SYMMETRIC));

        constexpr int kRoot = 0;
        if(coll == Coll::AllGather || coll == Coll::Gather)
        {
            fillRankScalar(send.ptr, count, rank);
            if(::testing::Test::HasFatalFailure())
                return;
            if(coll == Coll::AllGather)
            {
                ASSERT_EQ(ncclSuccess, ncclAllGather(
                    send.ptr, recv.ptr, count, ncclFloat32,
                    getActiveCommunicator(), getActiveStream()));
            }
            else
            {
                ASSERT_EQ(ncclSuccess, ncclGather(
                    send.ptr, recv.ptr, count, ncclFloat32, kRoot,
                    getActiveCommunicator(), getActiveStream()));
            }
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
            if(coll == Coll::AllGather || rank == kRoot)
            {
                ASSERT_TRUE(verifyBlockPattern(recv.ptr, count * static_cast<size_t>(nRanks), count));
            }
        }
        else if(scatter)
        {
            if(rank == kRoot)
                fillBlockPattern(send.ptr, count * static_cast<size_t>(nRanks), count);
            if(::testing::Test::HasFatalFailure())
                return;
            ASSERT_EQ(ncclSuccess, ncclScatter(
                send.ptr, recv.ptr, count, ncclFloat32, kRoot,
                getActiveCommunicator(), getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
            ASSERT_TRUE(verifyRankScalar(recv.ptr, count, rank));
        }
        else if(coll == Coll::AllReduce)
        {
            fillRankScalar(send.ptr, count, rank);
            if(::testing::Test::HasFatalFailure())
                return;
            ASSERT_EQ(ncclSuccess, ncclAllReduce(
                send.ptr, recv.ptr, count, ncclFloat32, ncclSum,
                getActiveCommunicator(), getActiveStream()));
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
            const float expectedSum = static_cast<float>(nRanks * (nRanks + 1) / 2);
            ASSERT_TRUE(verifyBufferData<float>(recv.ptr, count,
                                                [expectedSum](size_t) { return expectedSum; }));
        }
        else
        {
            const size_t totalElem = count * static_cast<size_t>(nRanks);
            const size_t halfCount = count / 2;
            ASSERT_EQ(hipSuccess, initializeBufferWithPattern<float>(
                send.ptr, totalElem, [rank, nRanks, count, halfCount](size_t i) {
                    return static_cast<float>(rank * nRanks + i / count + 1) +
                           (i % count >= halfCount ? kUpperHalfBias : 0.0f);
                }));
            if(coll == Coll::AlltoAll)
            {
                ASSERT_EQ(ncclSuccess, ncclAlltoAll(
                    send.ptr, recv.ptr, count, ncclFloat32,
                    getActiveCommunicator(), getActiveStream()));
            }
            else
            {
                size_t counts[kMaxRanks] = {};
                size_t displs[kMaxRanks] = {};
                for(int i = 0; i < nRanks; ++i)
                {
                    counts[i] = count;
                    displs[i] = count * static_cast<size_t>(i);
                }
                ASSERT_EQ(ncclSuccess, ncclAlltoAllv(
                    send.ptr, counts, displs, recv.ptr, counts, displs, ncclFloat32,
                    getActiveCommunicator(), getActiveStream()));
            }
            ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
            ASSERT_TRUE(verifyBufferData<float>(
                recv.ptr, totalElem, [count, nRanks, rank, halfCount](size_t i) {
                    return static_cast<float>((i / count) * nRanks + rank + 1) +
                           (i % count >= halfCount ? kUpperHalfBias : 0.0f);
                }));
        }

        if(coll == Coll::AllReduce)
            assertCEAllReducePathTaken(testId);
        else if(scatter || coll == Coll::Gather)
            assertCEPathTakenOnRoot(kRoot, rank, testId);
        else
            assertCEPathTaken(testId);
        if(hierarchical)
            assertHierarchicalCEPathTaken(rank, testId);
        else if(rank == 0)
        {
            EXPECT_EQ(readAllLogs().find(RCCL_CE_HIER_SELECTED_TAG), std::string::npos)
                << testId << ": single-node CE logged the hierarchical marker";
        }
    }
};

TEST_F(CeMPI_MultiSegment, HierarchicalAllGather)
{
    run(Coll::AllGather, "CeMPI_MultiSegment/HierarchicalAllGather");
}

TEST_F(CeMPI_MultiSegment, HierarchicalAlltoAll)
{
    run(Coll::AlltoAll, "CeMPI_MultiSegment/HierarchicalAlltoAll");
}

TEST_F(CeMPI_MultiSegment, SingleNodeAllGather)
{
    run(Coll::AllGather, "CeMPI_MultiSegment/SingleNodeAllGather", /*hierarchical=*/false);
}

TEST_F(CeMPI_MultiSegment, SingleNodeAlltoAll)
{
    run(Coll::AlltoAll, "CeMPI_MultiSegment/SingleNodeAlltoAll", /*hierarchical=*/false);
}

TEST_F(CeMPI_MultiSegment, SingleNodeAlltoAllv)
{
    run(Coll::AlltoAllv, "CeMPI_MultiSegment/SingleNodeAlltoAllv", /*hierarchical=*/false);
}

TEST_F(CeMPI_MultiSegment, SingleNodeScatter)
{
    run(Coll::Scatter, "CeMPI_MultiSegment/SingleNodeScatter", /*hierarchical=*/false);
}

TEST_F(CeMPI_MultiSegment, SingleNodeGather)
{
    run(Coll::Gather, "CeMPI_MultiSegment/SingleNodeGather", /*hierarchical=*/false);
}

TEST_F(CeMPI_MultiSegment, SingleNodeAllReduce)
{
    run(Coll::AllReduce, "CeMPI_MultiSegment/SingleNodeAllReduce", /*hierarchical=*/false);
}

// recvBuf sits one segment past the window base and CE must still reduce it.
TEST_F(UBR_MultiSegment, CE_RecvOffset)
{
    MultiSegmentBuffer buf;
    ncclWindow_t win = nullptr;
    int rank = 0, nRanks = 0;
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    size_t count = 0, totalBytes = 0;
    prepareSymmetricLsaRecvOffset(buf, &win, &rank, &nRanks, &sendBuf, &recvBuf, &count, &totalBytes,
                                  /*requireCeEnv=*/true);
    auto vmmCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(buf); });
    auto winCleanup = makeScopeGuard([&]() {
        if (win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), win));
    });
    if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;

    {
        const std::string why = mpiCoordinatedSkipReason(
            !ceAllReduceSelected(sendBuf, recvBuf, count),
            "CE AllReduce was not selected (rcclGetCollImplInfo)");
        if (!why.empty()) GTEST_SKIP() << why;
    }
    if (::testing::Test::IsSkipped()) return;

    initSendBuffer<T>(sendBuf, count, rank);
    ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(
        sendBuf, recvBuf, count, getNcclDataType<T>(), ncclSum,
        getActiveCommunicator(), getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    ASSERT_TRUE(verifyAllReduceResult<T>(recvBuf, count, nRanks));
    (void)totalBytes;
}

#ifdef ENABLE_FAULT_INJECTION
// Phase 3 peer copies use rank * shardBytes without the receive-window offset.
TEST_F(UBR_MultiSegment, CE_RecvOffset_BeforeLegacyCorruptsResult)
{
    MultiSegmentBuffer buf;
    ncclWindow_t win = nullptr;
    int rank = 0, nRanks = 0;
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    size_t count = 0, totalBytes = 0;
    prepareSymmetricLsaRecvOffset(buf, &win, &rank, &nRanks, &sendBuf, &recvBuf, &count, &totalBytes,
                                  /*requireCeEnv=*/true);
    auto vmmCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(buf); });
    auto winCleanup = makeScopeGuard([&]() {
        if (win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), win));
    });
    if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;

    {
        const std::string why = mpiCoordinatedSkipReason(
            !ceAllReduceSelected(sendBuf, recvBuf, count),
            "CE AllReduce was not selected (rcclGetCollImplInfo)");
        if (!why.empty()) GTEST_SKIP() << why;
    }

    initSendBuffer<T>(sendBuf, count, rank);
    ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0, totalBytes));

    ASSERT_MPI_EQ(ncclSuccess, ncclCeFaultSet(
        getActiveCommunicator(), CE_FAULT_LEGACY_RECV_OFFSET));
    auto faultCleanup = makeScopeGuard([&]() {
        HIP_EXPECT(ncclCeFaultClear(getActiveCommunicator()));
    });

    ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(
        sendBuf, recvBuf, count, getNcclDataType<T>(), ncclSum,
        getActiveCommunicator(), getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    const size_t shardElems = count / static_cast<size_t>(nRanks);
    const T expectedLocal = static_cast<T>(static_cast<float>(nRanks * (nRanks + 1) / 2));
    const T expectedOther = static_cast<T>(static_cast<float>(0));
    ASSERT_TRUE(verifyBufferData<T>(recvBuf, count,
        [shardElems, rank, expectedLocal, expectedOther](size_t i) {
            return (i / shardElems == static_cast<size_t>(rank)) ? expectedLocal : expectedOther;
        }))
        << "BEFORE control did not pin local-shard reduce + memset-0 remote shards";
    EXPECT_FALSE(verifyAllReduceResult<T>(recvBuf, count, nRanks))
        << "BEFORE control did not reproduce the legacy receive-window offset corruption";
}
#endif

// The GPU window is the control; CE must reject the elastic window.
TEST_F(UBR_MultiSegment, CE_Elastic_Gating)
{
    runCeElasticGating(/*hierarchical=*/false);
}

TEST_F(UBR_MultiSegment, CE_Elastic_HierarchicalGating)
{
    runCeElasticGating(/*hierarchical=*/true);
}

#endif // MPI_TESTS_ENABLED
