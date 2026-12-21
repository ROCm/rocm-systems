/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// White-box tests for CE internal functions (ncclCeInit, ncclPrepUCSync,
// ncclCeLaunchBatchOps, ncclCeImplemented). Requires Debug build.

#include "CeTestHelpers.hpp"
#include "DeviceBufferHelpers.hpp"
#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "SymmetricBufferHelpers.hpp"
#include "rccl/rccl.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <comm.h>
#include <ce_coll.h>
#include <dev_runtime.h>
#include <rccl_common.h>

#include <cstdint>
#include <string>
#include <vector>

#ifdef MPI_TESTS_ENABLED

using namespace MPITestConstants;

// Internal CE helpers not in ce_coll.h; accessible in Debug builds (-fvisibility=hidden not applied).
ncclResult_t ncclPrepUCSync(struct ncclComm* comm, bool isComplete,
                            hipStreamBatchMemOpParams* batchParams,
                            size_t* opIdx, hipStream_t stream);

ncclResult_t ncclCeInitBatchOpsParams(struct ncclCeBatchOpsParams* params, int nRanks);
void         ncclCeFreeBatchOpsParams(struct ncclCeBatchOpsParams* params);
int64_t      ncclParamCeChunkSize();

// Fixture: skip if no CE driver; create comm; warmup AllGather → ncclCeInit; TearDown destroys comm.
class CeInternalMPITest : public MPITestBase
{
protected:
    ncclComm* ceComm = nullptr;

    // RAII guards: set NCCL_DEBUG=INFO and NCCL_DEBUG_SUBSYS=ALL before communicator
    // creation so that CE init/dispatch log lines are always available for diagnostics,
    // regardless of the external environment.  Mirrors the pattern in CeMPITest.
    std::unique_ptr<MPIHelpers::MpiEnvGuard> debugGuard_;
    std::unique_ptr<MPIHelpers::MpiEnvGuard> debugSubsysGuard_;

    void SetUp() override
    {
        MPITestBase::SetUp();

        if(!isCeDispatchConfigured())
            GTEST_SKIP() << "CE not configured: need CE_BATCH_ASYNC_SUPPORTED build + "
                            "NCCL_CTA_POLICY=2, NCCL_LOCAL_REGISTER=0, NCCL_CUMEM_ENABLE=1";

        // Set debug env vars before ncclCommInitRank so the communicator picks them up.
        debugGuard_       = std::make_unique<MPIHelpers::MpiEnvGuard>("NCCL_DEBUG",        "INFO");
        debugSubsysGuard_ = std::make_unique<MPIHelpers::MpiEnvGuard>("NCCL_DEBUG_SUBSYS", "ALL");

        ASSERT_EQ(createTestCommunicator(), ncclSuccess)
            << "ncclCommInitRank failed";

        ceComm = static_cast<ncclComm*>(getActiveCommunicator());
        ASSERT_NE(ceComm, nullptr);

        // Warmup AllGather triggers ncclCeInit via group.cc (NCCL_CTA_POLICY=2).
        // SymBuf (VMM-backed) satisfies ncclDevrFindWindow for ceCollTaskAppend.
        constexpr size_t kElem = 4;
        RCCLTestHelpers::SymBuf sendSym, recvSym;
        ASSERT_EQ(RCCLTestHelpers::ncclSymBufAlloc(
                      getActiveCommunicator(), kElem * sizeof(float), sendSym),
                  ncclSuccess) << "ncclSymBufAlloc for sendBuf failed (cuMem enabled?)";
        ASSERT_EQ(RCCLTestHelpers::ncclSymBufAlloc(
                      getActiveCommunicator(), kElem * ceComm->nRanks * sizeof(float), recvSym),
                  ncclSuccess) << "ncclSymBufAlloc for recvBuf failed";

        ASSERT_EQ(ncclAllGather(sendSym.ptr, recvSym.ptr, kElem, ncclFloat32,
                                getActiveCommunicator(), getActiveStream()),
                  ncclSuccess);
        ASSERT_EQ(hipStreamSynchronize(getActiveStream()), hipSuccess);

        // White-box check: baseUCSymReadyPtr is ncclCeInit's primary output — it is
        // the definition of "CE initialized".
        if(ceComm->ceColl.baseUCSymReadyPtr == nullptr)
            GTEST_SKIP() << "CE not available on this system (ncclCeInit was not triggered)";
    }

    void TearDown() override
    {
        ceComm = nullptr;
        // Destroy communicator before releasing the debug guards so any final
        // NCCL log lines from comm teardown still go to the debug output.
        MPITestBase::TearDown();
        debugSubsysGuard_.reset();
        debugGuard_.reset();
    }

    // Batch buffer for ncclPrepUCSync: capacity is based on the LSA-local team.
    std::vector<hipStreamBatchMemOpParams> makePrepSyncBatch() const
    {
        size_t batchSize = NCCL_CE_SYNC_OPS_PER_RANK_UC * ceComm->devrState.lsaTeamSize;
        return std::vector<hipStreamBatchMemOpParams>(batchSize);
    }

    // Skip if fewer than n ranks.
    void requireMinRanks(int n)
    {
        if(ceComm->nRanks < n)
            GTEST_SKIP() << "Need >= " << n << " MPI ranks";
    }

    // Skip if the LSA team has fewer than n ranks. Assertions scoped to the LSA
    // domain must guard on it: 2 nodes x 1 rank gives nRanks=2 but lsaSize=1,
    // which would otherwise satisfy requireMinRanks(2) and then assert on an
    // empty batch.
    void requireMinLsaRanks(int n)
    {
        if(ceComm->devrState.lsaTeamSize < n)
            GTEST_SKIP() << "Need >= " << n << " ranks in the LSA team, have "
                         << ceComm->devrState.lsaTeamSize;
    }

    // Allocate a batch, call ncclPrepUCSync once, and return both for inspection.
    struct PrepSyncResult
    {
        std::vector<hipStreamBatchMemOpParams> batch;
        size_t opIdx = 0;
    };

    PrepSyncResult callPrepUCSync(bool isComplete = false)
    {
        PrepSyncResult res;
        res.batch = makePrepSyncBatch();
        EXPECT_EQ(ncclPrepUCSync(ceComm, isComplete, res.batch.data(), &res.opIdx,
                                 getActiveStream()),
                  ncclSuccess);
        return res;
    }
};

// ===========================================================================
// CeInternal_Init – CE init / finalize lifecycle
// ===========================================================================

// INIT-01: After ncclCeInit, the sync-window pointers are non-null.
TEST_F(CeInternalMPITest, InitSetsWindowPointers)
{
    EXPECT_NE(ceComm->ceColl.baseUCSymReadyPtr, nullptr);
    EXPECT_NE(ceComm->ceColl.baseUCSymComplPtr, nullptr);
    EXPECT_NE(ceComm->ceColl.ceSyncWin, nullptr);
}

// INIT-02: ncclCeFinalize sets sync-window pointers back to null.
TEST_F(CeInternalMPITest, FiniNullsPointers)
{
    ASSERT_NE(ceComm->ceColl.baseUCSymReadyPtr, nullptr);
    ASSERT_EQ(ncclCeFinalize(ceComm), ncclSuccess);
    EXPECT_EQ(ceComm->ceColl.baseUCSymReadyPtr, nullptr);
    EXPECT_EQ(ceComm->ceColl.baseUCSymComplPtr, nullptr);
    EXPECT_EQ(ceComm->ceColl.ceSyncWin, nullptr);
}

// INIT-03: Calling ncclCeFinalize twice is safe (idempotent).
TEST_F(CeInternalMPITest, DoubleFiniIsSafe)
{
    EXPECT_EQ(ncclCeFinalize(ceComm), ncclSuccess);
    EXPECT_EQ(ncclCeFinalize(ceComm), ncclSuccess);
    EXPECT_EQ(ceComm->ceColl.baseUCSymReadyPtr, nullptr);
}

// INIT-04: Two comms have independent CE state; advancing one must not affect the other.
TEST_F(CeInternalMPITest, IndependentCeStatePerComm)
{
    requireMinRanks(2);
    const int nRanks = ceComm->nRanks;

    // Create a second communicator spanning the same ranks.
    ncclUniqueId uid{};
    if(ceComm->rank == 0)
        ASSERT_EQ(ncclSuccess, ncclGetUniqueId(&uid));
    MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD);

    ncclComm_t comm2 = nullptr;
    ASSERT_EQ(ncclSuccess,
              ncclCommInitRank(&comm2, nRanks, uid, ceComm->rank));
    RCCLTestGuards::NcclCommAutoGuard comm2Guard(comm2);

    auto* ceComm2 = static_cast<ncclComm*>(comm2);

    // Trigger CE init on comm2 via a warmup AllGather.
    constexpr size_t kElem = 4;
    RCCLTestHelpers::SymBuf s2, r2;
    ASSERT_EQ(ncclSuccess,
              RCCLTestHelpers::ncclSymBufAlloc(comm2, kElem * sizeof(float), s2));
    ASSERT_EQ(ncclSuccess,
              RCCLTestHelpers::ncclSymBufAlloc(
                  comm2, kElem * static_cast<size_t>(nRanks) * sizeof(float), r2));
    ASSERT_EQ(ncclSuccess,
              ncclAllGather(s2.ptr, r2.ptr, kElem, ncclFloat32, comm2,
                            getActiveStream()));
    // hipStreamSynchronize has no timeout; a CE hang here means CE dispatch failed.
    // The test runner's --timeout option provides the external deadline.
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    // White-box check: baseUCSymReadyPtr is ncclCeInit's primary output — it is
    // the definition of "CE initialized on this comm".
    if(ceComm2->ceColl.baseUCSymReadyPtr == nullptr)
        GTEST_SKIP() << "CE not available on comm2";

    EXPECT_NE(ceComm->ceColl.baseUCSymReadyPtr,
              ceComm2->ceColl.baseUCSymReadyPtr)
        << "Both comms share the same ready-pointer allocation (CE state not isolated)";
    EXPECT_NE(ceComm->ceColl.ceSyncWin, ceComm2->ceColl.ceSyncWin)
        << "Both comms share the same sync window";

    const uint32_t seqBefore = ceComm->ceColl.ceSeqNum;

    // Run 3 collectives on comm2 to advance its CE sequence number by several steps;
    // any count > 1 is sufficient to detect a ceSeqNum cross-contamination into comm1.
    constexpr int kAdvanceIters = 3;
    for(int i = 0; i < kAdvanceIters; ++i)
    {
        ASSERT_EQ(ncclSuccess,
                  ncclAllGather(s2.ptr, r2.ptr, kElem, ncclFloat32, comm2,
                                getActiveStream()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    }

    EXPECT_EQ(seqBefore, ceComm->ceColl.ceSeqNum)
        << "Advancing comm2's CE state leaked into comm1";

    RCCLTestHelpers::SymBuf s1, r1;
    ASSERT_EQ(ncclSuccess,
              RCCLTestHelpers::ncclSymBufAlloc(
                  getActiveCommunicator(), kElem * sizeof(float), s1));
    ASSERT_EQ(ncclSuccess,
              RCCLTestHelpers::ncclSymBufAlloc(
                  getActiveCommunicator(),
                  kElem * static_cast<size_t>(nRanks) * sizeof(float), r1));

    const int rank = ceComm->rank;
    ASSERT_EQ(hipSuccess, ceFillRankScalarFloat(s1.ptr, kElem, rank));

    ASSERT_EQ(ncclSuccess,
              ncclAllGather(s1.ptr, r1.ptr, kElem, ncclFloat32,
                            getActiveCommunicator(), getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    size_t errIdx; float errExp, errAct;
    EXPECT_TRUE(RCCLTestHelpers::verifyBufferData<float>(
                    r1.ptr, kElem * nRanks,
                    [kElem](size_t i) { return static_cast<float>(i / kElem + 1); },
                    0, 1e-5, &errIdx, &errExp, &errAct))
        << "Data corruption in comm1 AllGather after comm2 state was advanced"
        << " at idx=" << errIdx << " expected=" << errExp << " got=" << errAct;
    // comm2Guard auto-destroys comm2 on scope exit.
}

// INIT-05: ncclCeFinalize with no further collectives after SetUp warmup must succeed and zero pointers.
TEST_F(CeInternalMPITest, FiniAfterZeroCollectives)
{
    ASSERT_NE(ceComm->ceColl.baseUCSymReadyPtr, nullptr)
        << "Precondition: CE must be initialized by fixture SetUp";

    EXPECT_EQ(ncclCeFinalize(ceComm), ncclSuccess)
        << "ncclCeFinalize should succeed with no collectives outstanding";

    EXPECT_EQ(ceComm->ceColl.baseUCSymReadyPtr, nullptr);
    EXPECT_EQ(ceComm->ceColl.baseUCSymComplPtr, nullptr);
    EXPECT_EQ(ceComm->ceColl.ceSyncWin,         nullptr);
}

// ===========================================================================
// CeInternal_GraphLatch – graph-captured AllReduce immediately followed by an
// eager AllReduce on the same comm. Regression for a latch bug where CE
// 2-shot AllReduce could be selected right after a graph capture, deadlocking
// if ranks disagreed on whether CE was allowed for a given call.
// ===========================================================================

// LATCH-01: with the captured plan still live, an eager AllReduce at a
// CE-eligible size on the same comm must not hang and must be correct.
// hipStreamSynchronize has no timeout; a regression here either corrupts
// data (latch silently cleared) or hangs, caught by the test runner's
// external --timeout (same pattern as the CE dispatch tests above).
TEST_F(CeInternalMPITest, GraphThenEagerAllReduceDoesNotHang)
{
    // CE AllReduce range is [NCCL_CE_AR_MIN_MSG_BYTES, RCCL_CE_AR_2SHOT_MAX_BYTES];
    // 8MiB of float32 sits comfortably inside it.
    constexpr size_t kElem = (8ull * 1024 * 1024) / sizeof(float);
    const int nRanks = ceComm->nRanks;
    const int rank = ceComm->rank;

    RCCLTestHelpers::SymBuf sendSym, recvSym;
    ASSERT_EQ(RCCLTestHelpers::ncclSymBufAlloc(getActiveCommunicator(), kElem * sizeof(float), sendSym),
              ncclSuccess) << "ncclSymBufAlloc for sendBuf failed";
    ASSERT_EQ(RCCLTestHelpers::ncclSymBufAlloc(getActiveCommunicator(), kElem * sizeof(float), recvSym),
              ncclSuccess) << "ncclSymBufAlloc for recvBuf failed";
    ASSERT_EQ(hipSuccess, ceFillRankScalarFloat(sendSym.ptr, kElem, rank));

    const float expectedSum = static_cast<float>(nRanks * (nRanks + 1) / 2); // sum(1..nRanks)

    hipGraph_t graph = nullptr;
    hipGraphExec_t graphExec = nullptr;

    ASSERT_EQ(hipSuccess, hipStreamBeginCapture(getActiveStream(), hipStreamCaptureModeThreadLocal));
    ncclResult_t ncclErr = ncclAllReduce(sendSym.ptr, recvSym.ptr, kElem, ncclFloat32, ncclSum,
                                          getActiveCommunicator(), getActiveStream());
    ASSERT_EQ(ncclSuccess, ncclErr);
    ASSERT_EQ(hipSuccess, hipStreamEndCapture(getActiveStream(), &graph));
    ASSERT_NE(nullptr, graph);
    ASSERT_EQ(hipSuccess, hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

    SCOPE_EXIT(if(graphExec) (void)hipGraphExecDestroy(graphExec); if(graph) (void)hipGraphDestroy(graph));

    ASSERT_EQ(hipSuccess, hipMemset(recvSym.ptr, 0, kElem * sizeof(float)));
    ASSERT_EQ(hipSuccess, hipGraphLaunch(graphExec, getActiveStream()));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    size_t errIdx; float errExp, errAct;
    ASSERT_TRUE(RCCLTestHelpers::verifyBufferData<float>(
                    recvSym.ptr, kElem,
                    [expectedSum](size_t) { return expectedSum; },
                    0, 1e-3, &errIdx, &errExp, &errAct))
        << "Captured AllReduce result mismatch at idx=" << errIdx
        << " expected=" << errExp << " got=" << errAct;

    // White-box: graphExec is still live, so the CE latch must still be
    // engaged -- otherwise the eager call below could pick CE while another
    // rank is still mid-teardown of its own captured plan.
    EXPECT_TRUE(ceComm->ceColl.graphModeSeen)
        << "CE AllReduce graph latch should still be set right after launch";

    // Eager AllReduce, same comm/stream, CE-eligible size, issued immediately.
    ASSERT_EQ(hipSuccess, hipMemset(recvSym.ptr, 0, kElem * sizeof(float)));
    ncclErr = ncclAllReduce(sendSym.ptr, recvSym.ptr, kElem, ncclFloat32, ncclSum,
                             getActiveCommunicator(), getActiveStream());
    ASSERT_EQ(ncclSuccess, ncclErr);
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    ASSERT_TRUE(RCCLTestHelpers::verifyBufferData<float>(
                    recvSym.ptr, kElem,
                    [expectedSum](size_t) { return expectedSum; },
                    0, 1e-3, &errIdx, &errExp, &errAct))
        << "Eager AllReduce immediately after graph capture produced wrong data"
        << " at idx=" << errIdx << " expected=" << errExp << " got=" << errAct;
    // SCOPE_EXIT above destroys graphExec/graph on return.
}

// ===========================================================================
// CeInternal_Sync – ncclPrepUCSync op-count and self-target checks
// ===========================================================================

// SYNC-01: ncclPrepUCSync increments ceSeqNum on each call.
TEST_F(CeInternalMPITest, PrepUCSyncIncrementsCeSeqNum)
{
    constexpr int kCallCount = 10; // number of ncclPrepUCSync calls to verify monotonic increment
    auto batch = makePrepSyncBatch();
    uint32_t initialSeq = ceComm->ceColl.ceSeqNum;
    for(int n = 1; n <= kCallCount; ++n)
    {
        size_t opIdx = 0;
        ASSERT_EQ(ncclPrepUCSync(ceComm, false, batch.data(), &opIdx, getActiveStream()),
                  ncclSuccess)
            << "call " << n;
        EXPECT_EQ(ceComm->ceColl.ceSeqNum, initialSeq + static_cast<uint32_t>(n))
            << "ceSeqNum should increment by 1 per call, call " << n << "/" << kCallCount;
    }
}

// SYNC-02: ncclPrepUCSync produces exactly 2*(lsaSize-1) ops (one WRITE +
//          one WAIT per remote LSA rank). On a single node lsaSize == nRanks.
TEST_F(CeInternalMPITest, PrepUCSyncOpCount)
{
    requireMinRanks(2);
    requireMinLsaRanks(2);
    const int lsaSize = ceComm->devrState.lsaTeamSize;
    auto [batch, opIdx] = callPrepUCSync();
    EXPECT_EQ(opIdx, static_cast<size_t>(2 * (lsaSize - 1)))
        << "expected 2*(lsaSize-1) ops for lsaSize=" << lsaSize
        << " nRanks=" << ceComm->nRanks;
}

// SYNC-03: No WRITE_VALUE op targets the local rank's own ready slot.
TEST_F(CeInternalMPITest, PrepUCSyncNoSelfTargetedOp)
{
    requireMinRanks(2);
    requireMinLsaRanks(2);
    const int lsaRank = ceComm->devrState.lsaTeamSelf;

    auto [batch, opIdx] = callPrepUCSync();

    // baseUCSymReadyPtr points into a VMM-backed symmetric (host-accessible)
    // allocation created by ncclCeInit via ncclSymBufAlloc.  Address arithmetic
    // on the host-side pointer is valid for comparison with batch op addresses,
    // which are also expressed as host-visible hipDeviceptr_t values.
    uint32_t*      readyPtrs = reinterpret_cast<uint32_t*>(ceComm->ceColl.baseUCSymReadyPtr);
    hipDeviceptr_t selfReady = reinterpret_cast<hipDeviceptr_t>(&readyPtrs[lsaRank]);
    int selfTargets = 0;
    for(size_t i = 0; i < opIdx; ++i)
    {
        if(batch[i].operation == hipStreamMemOpWriteValue32 &&
           batch[i].writeValue.address == selfReady)
            ++selfTargets;
    }
    EXPECT_EQ(selfTargets, 0)
        << "A WRITE_VALUE op targeted LSA rank " << lsaRank << "'s own ready slot";
}

// SYNC-04: ceSeqNum wraps correctly from UINT32_MAX → 0.
TEST_F(CeInternalMPITest, SeqNumWrap)
{
    requireMinRanks(2);
    ceComm->ceColl.ceSeqNum = UINT32_MAX - 1;

    callPrepUCSync();
    EXPECT_EQ(ceComm->ceColl.ceSeqNum, UINT32_MAX);
    callPrepUCSync();
    EXPECT_EQ(ceComm->ceColl.ceSeqNum, 0u) << "wrap from UINT32_MAX to 0";
}

// SYNC-05: ceSeqNum wraps correctly through the full AllGather dispatch path (not only PrepUCSync).
TEST_F(CeInternalMPITest, SeqNumWrapAroundCollective)
{
    requireMinRanks(2);
    const int nRanks = ceComm->nRanks;

    constexpr size_t kCount = 256;

    RCCLTestHelpers::SymBuf sendSym, recvSym;
    ASSERT_EQ(ncclSuccess,
              RCCLTestHelpers::ncclSymBufAlloc(
                  getActiveCommunicator(), kCount * sizeof(float), sendSym));
    ASSERT_EQ(ncclSuccess,
              RCCLTestHelpers::ncclSymBufAlloc(
                  getActiveCommunicator(),
                  kCount * static_cast<size_t>(nRanks) * sizeof(float), recvSym));

    const int rank = ceComm->rank;
    ASSERT_EQ(hipSuccess, ceFillRankScalarFloat(sendSym.ptr, kCount, rank));

    ceComm->ceColl.ceSeqNum = UINT32_MAX - 1;

    constexpr int kWrapIters = 2; // iter 0: seqNum wraps to UINT32_MAX; iter 1: wraps to 0
    for(int iter = 0; iter < kWrapIters; ++iter)
    {
        ASSERT_EQ(ncclSuccess,
                  ncclAllGather(sendSym.ptr, recvSym.ptr, kCount, ncclFloat32,
                                getActiveCommunicator(), getActiveStream()))
            << "ncclAllGather failed at wrap iteration " << iter;
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()))
            << "hipStreamSynchronize failed at wrap iteration " << iter;

        // Verify block pattern: recvbuf[r*kCount + i] == float(r+1).
        size_t errIdx; float errExp, errAct;
        if(!RCCLTestHelpers::verifyBufferData<float>(
               recvSym.ptr, kCount * nRanks,
               [kCount](size_t i) { return static_cast<float>(i / kCount + 1); },
               0, 1e-5, &errIdx, &errExp, &errAct))
        {
            ADD_FAILURE() << "Data corruption at wrap iter=" << iter
                          << " idx=" << errIdx
                          << " expected=" << errExp << " got=" << errAct;
        }
    }
}

// BATCH-01: ncclCeFreeBatchOpsParams is idempotent. Hierarchical AllGather frees
// per-chunk scratch inside its chunk loop and once more at function exit, both on
// the same object, so a release that does not clear the pointers double-frees.
// Single-node, so this pins the invariant wherever the suite runs.
TEST_F(CeInternalMPITest, FreeBatchOpsParamsIsIdempotent)
{
    ncclCeBatchOpsParams params{};
    ASSERT_EQ(ncclCeInitBatchOpsParams(&params, 4), ncclSuccess);
    ASSERT_NE(params.srcs, nullptr);
#ifdef CE_BATCH_ASYNC_SUPPORTED
    ASSERT_NE(params.attrs, nullptr);
    ASSERT_NE(params.attrIdxs, nullptr);
#endif

    // ncclCeInitBatchOpsParams already leaves the counters and the sync flag at
    // 0/false, so drive them off those values first. Otherwise the assertions
    // below would pass without the release ever clearing anything.
    params.numOps         = 4;
    params.intraBatchSync = true;
#ifdef CE_BATCH_ASYNC_SUPPORTED
    params.numAttrs = 4;
#endif

    ncclCeFreeBatchOpsParams(&params);
    ASSERT_EQ(params.srcs, nullptr);
    ASSERT_EQ(params.dsts, nullptr);
    ASSERT_EQ(params.sizes, nullptr);
    EXPECT_EQ(params.numOps, 0);
    EXPECT_FALSE(params.intraBatchSync);
#ifdef CE_BATCH_ASYNC_SUPPORTED
    // Also allocated by ncclCeInitBatchOpsParams, so the release has to clear them
    // too or the second free in ncclHierCeAllGather passes dangling pointers.
    ASSERT_EQ(params.attrs, nullptr);
    ASSERT_EQ(params.attrIdxs, nullptr);
    EXPECT_EQ(params.numAttrs, 0);
#endif

    // Must not double-free.
    ncclCeFreeBatchOpsParams(&params);
    EXPECT_EQ(params.srcs, nullptr);
#ifdef CE_BATCH_ASYNC_SUPPORTED
    EXPECT_EQ(params.attrs, nullptr);
#endif
}

// ===========================================================================
// CeInternal_Launch – ncclCeLaunchBatchOps with zero and real ops
// ===========================================================================

// LAUNCH-01: Launching an empty batch (numOps == 0) succeeds.
TEST_F(CeInternalMPITest, LaunchEmptyBatchSucceeds)
{
    ncclCeBatchOpsParams params{};
    ncclCeCollArgs collArgs{};
    EXPECT_EQ(ncclCeLaunchBatchOps(ceComm, &params, getActiveStream(), &collArgs), ncclSuccess);
    EXPECT_EQ(hipStreamSynchronize(getActiveStream()), hipSuccess);
}

// LAUNCH-02: Launching 4 device-to-device copy ops via ncclCeLaunchBatchOps
//            succeeds and the data is correctly transferred.
TEST_F(CeInternalMPITest, LaunchFourOpsSucceeds)
{
    using namespace RCCLTestGuards;
    constexpr int    kOps   = 4;
    constexpr size_t kBytes = kOps * sizeof(float); // allocation size per src/dst buffer

    // DeviceBufferAutoGuard ensures hipFree is called on all paths, including early ASSERT exits.
    std::vector<DeviceBufferAutoGuard> srcGuards(kOps), dstGuards(kOps);
    for(int i = 0; i < kOps; ++i)
    {
        void* p = nullptr;
        ASSERT_EQ(hipMalloc(&p, kBytes), hipSuccess);
        srcGuards[i].set(p);
        p = nullptr;
        ASSERT_EQ(hipMalloc(&p, kBytes), hipSuccess);
        dstGuards[i].set(p);

        float pattern = static_cast<float>(i + 1);
        ASSERT_EQ(hipMemset(srcGuards[i].get(), 0, kBytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(srcGuards[i].get(), &pattern, sizeof(float), hipMemcpyHostToDevice),
                  hipSuccess);
    }

    ncclCeBatchOpsParams params{};
    ASSERT_EQ(ncclCeInitBatchOpsParams(&params, kOps), ncclSuccess);
    SCOPE_EXIT(ncclCeFreeBatchOpsParams(&params));

    for(int i = 0; i < kOps; ++i)
    {
        params.srcs[i]  = static_cast<float*>(srcGuards[i].get());
        params.dsts[i]  = static_cast<float*>(dstGuards[i].get());
        params.sizes[i] = sizeof(float);
    }
    params.numOps = kOps;

    ncclCeCollArgs collArgs{};
    EXPECT_EQ(ncclCeLaunchBatchOps(ceComm, &params, getActiveStream(), &collArgs), ncclSuccess);
    ASSERT_EQ(hipStreamSynchronize(getActiveStream()), hipSuccess);

    for(int i = 0; i < kOps; ++i)
    {
        float result = 0.0f;
        ASSERT_EQ(hipMemcpy(&result, dstGuards[i].get(), sizeof(float), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_FLOAT_EQ(result, static_cast<float>(i + 1)) << "op " << i;
    }
    // srcGuards, dstGuards, and params freed automatically on scope exit.
}

// LAUNCH-03: ncclCeLaunchBatchOps on the legacy null/default stream (stream == 0).
//
// HIP-behaviour test (not a defect-fix validation): pins down that CE batch
// dispatch on the legacy null/default stream is functionally correct on AMD.
// Upstream NCCL 2.29.7 added an isLegacyStream fallback to per-op cudaMemcpyAsync
// because cudaMemcpyBatchAsync rejects the legacy null stream on CUDA; on AMD/HIP
// hipMemcpyBatchAsync accepts the null stream, so this passes with or without the
// fallback. Kept as a regression guard for the null-stream contract on HIP.
TEST_F(CeInternalMPITest, LaunchFourOpsNullStreamSucceeds)
{
    using namespace RCCLTestGuards;
    constexpr int    kOps   = 4;
    constexpr size_t kBytes = kOps * sizeof(float); // allocation size per src/dst buffer

    // The legacy null/default stream is the exact trigger for the upstream defect.
    hipStream_t nullStream = static_cast<hipStream_t>(0);

    // DeviceBufferAutoGuard ensures hipFree is called on all paths, including early ASSERT exits.
    std::vector<DeviceBufferAutoGuard> srcGuards(kOps), dstGuards(kOps);
    for(int i = 0; i < kOps; ++i)
    {
        void* p = nullptr;
        ASSERT_EQ(hipMalloc(&p, kBytes), hipSuccess);
        srcGuards[i].set(p);
        p = nullptr;
        ASSERT_EQ(hipMalloc(&p, kBytes), hipSuccess);
        dstGuards[i].set(p);

        float pattern = static_cast<float>(i + 1);
        ASSERT_EQ(hipMemset(srcGuards[i].get(), 0, kBytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(srcGuards[i].get(), &pattern, sizeof(float), hipMemcpyHostToDevice),
                  hipSuccess);
    }

    ncclCeBatchOpsParams params{};
    ASSERT_EQ(ncclCeInitBatchOpsParams(&params, kOps), ncclSuccess);
    SCOPE_EXIT(ncclCeFreeBatchOpsParams(&params));

    for(int i = 0; i < kOps; ++i)
    {
        params.srcs[i]  = static_cast<float*>(srcGuards[i].get());
        params.dsts[i]  = static_cast<float*>(dstGuards[i].get());
        params.sizes[i] = sizeof(float);
    }
    params.numOps = kOps;

    ncclCeCollArgs collArgs{};
    EXPECT_EQ(ncclCeLaunchBatchOps(ceComm, &params, nullStream, &collArgs), ncclSuccess)
        << "ncclCeLaunchBatchOps must succeed on the legacy null stream";
    ASSERT_EQ(hipStreamSynchronize(nullStream), hipSuccess);

    for(int i = 0; i < kOps; ++i)
    {
        float result = 0.0f;
        ASSERT_EQ(hipMemcpy(&result, dstGuards[i].get(), sizeof(float), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_FLOAT_EQ(result, static_cast<float>(i + 1))
            << "op " << i << " produced wrong data on the null stream";
    }
    // srcGuards, dstGuards, and params freed automatically on scope exit.
}

// Mixes the high bits of the byte index so a wave that dropped its source offset cannot match.
static uint8_t ChunkedOpByte(int op, size_t byte)
{
    return static_cast<uint8_t>(
        (((op + 1) * 0x9E3779B97F4A7C15ull) + (byte * 0xBF58476D1CE4E5B9ull)) >> 56);
}

// Chunked launch: one op a wave-and-a-tail past the runtime chunk, one two
// waves past it, and a short op that finishes in the first wave. A sentinel
// past each destination must stay put, which fails if a wave copies past the
// op's own size.
//
// Those finished bytes are also what a single unchunked batch would write, so
// the round-robin log line is the witness that the wave split ran.
//
// ASSERT_* here returns from this helper. Nothing in the test follows the call.
static void CheckChunkedBatch(ncclComm* comm, hipStream_t stream)
{
    using namespace RCCLTestGuards;
    // NCCL_CE_CHUNK_SIZE is read at runtime and the op sizes follow it.
    // kShortOp is 100 bytes and has to finish inside the first wave, so the chunk must be
    // larger than kShortOp. Zero and negative values disable chunking in ncclCeLaunchBatchOps.
    constexpr size_t  kShortOp      = 100;
    constexpr size_t  kSentinel     = 16;
    constexpr uint8_t kSentinelByte = 0xA5;
    constexpr int     kOps          = 3;

    // RCCL_CE_BATCH_ASYNC_ENABLE=0 sends the launch down the non-batch path in
    // ncclCeLaunchBatchOps. That copy is correct and never logs the round-robin marker.
    if(MPIHelpers::getEnvParam("RCCL_CE_BATCH_ASYNC_ENABLE", -2) == 0)
    {
        GTEST_SKIP() << "RCCL_CE_BATCH_ASYNC_ENABLE=0 disables the chunked batch path";
    }

    const int64_t chunkParam = ncclParamCeChunkSize();
    if(chunkParam <= static_cast<int64_t>(kShortOp))
    {
        GTEST_SKIP() << "NCCL_CE_CHUNK_SIZE=" << chunkParam
                     << " is outside what this test sizes buffers for"
                     << " (chunk must be > " << kShortOp << ")";
    }
    const size_t kChunk      = static_cast<size_t>(chunkParam);
    const size_t sizes[kOps] = {kChunk + 32, 2 * kChunk + 32, kShortOp};

    std::vector<DeviceBufferAutoGuard> src(kOps), dst(kOps);
    for(int i = 0; i < kOps; ++i)
    {
        const auto byteAt = [i](size_t b) { return ChunkedOpByte(i, b); };

        void* p = nullptr;
        ASSERT_EQ(hipMalloc(&p, sizes[i]), hipSuccess);
        src[i].set(p);
        ASSERT_EQ(RCCLTestHelpers::initializeBufferWithPattern<uint8_t>(src[i].get(), sizes[i], byteAt),
                  hipSuccess);

        p = nullptr;
        ASSERT_EQ(hipMalloc(&p, sizes[i] + kSentinel), hipSuccess);
        dst[i].set(p);
        ASSERT_EQ(RCCLTestHelpers::zeroInitializeBuffer<uint8_t>(dst[i].get(), sizes[i]), hipSuccess);
        ASSERT_EQ(RCCLTestHelpers::initializeBufferWithPattern<uint8_t>(
                      static_cast<uint8_t*>(dst[i].get()) + sizes[i], kSentinel,
                      [kSentinelByte](size_t) { return kSentinelByte; }),
                  hipSuccess);
    }

    ncclCeBatchOpsParams params{};
    ASSERT_EQ(ncclCeInitBatchOpsParams(&params, kOps), ncclSuccess);
    SCOPE_EXIT(ncclCeFreeBatchOpsParams(&params));

    for(int i = 0; i < kOps; ++i)
    {
        params.srcs[i]  = src[i].get();
        params.dsts[i]  = dst[i].get();
        params.sizes[i] = sizes[i];
    }
    params.numOps   = kOps;
    params.chunking = true;

    // Isolate this launch. The single-batch fallthrough logs a different line
    // and never mentions round-robin chunking.
    MPIHelpers::TestLogAssertionContext logCtx(
        MPIHelpers::makeCombinedAssertionLogOptions(getTestMpiRank()));

    ncclCeCollArgs collArgs{};
    ASSERT_EQ(ncclCeLaunchBatchOps(comm, &params, stream, &collArgs), ncclSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const std::string log = logCtx.readNcclDebugLog() + logCtx.readPerRankStderrLog();
    const std::string chunkMarker =
        "Batch path with round-robin chunking (chunkSize=" + std::to_string(kChunk) +
        "), numOps=" + std::to_string(kOps);
    EXPECT_NE(log.find(chunkMarker), std::string::npos)
        << "chunked launch did not take the round-robin wave path; log:\n"
        << log;
    EXPECT_EQ(log.find("Batch path without intraBatchSync"), std::string::npos)
        << "chunked launch fell through to one batch; log:\n"
        << log;

    for(int i = 0; i < kOps; ++i)
    {
        const auto byteAt = [i](size_t b) { return ChunkedOpByte(i, b); };
        size_t     errIdx = 0;
        uint8_t    errExp = 0, errAct = 0;
        EXPECT_TRUE(RCCLTestHelpers::verifyBufferData<uint8_t>(
                        dst[i].get(), sizes[i], byteAt, 0, 0.0, &errIdx, &errExp, &errAct))
            << "op " << i << " byte " << errIdx << " expected " << static_cast<int>(errExp)
            << " got " << static_cast<int>(errAct);
        EXPECT_TRUE(RCCLTestHelpers::verifyBufferData<uint8_t>(
                        static_cast<uint8_t*>(dst[i].get()) + sizes[i], kSentinel,
                        [kSentinelByte](size_t) { return kSentinelByte; }, 0, 0.0, &errIdx, &errExp,
                        &errAct))
            << "op " << i << " sentinel byte " << errIdx << " expected "
            << static_cast<int>(kSentinelByte) << " got " << static_cast<int>(errAct);
    }
}

// LAUNCH-04: round-robin chunking copies every byte and does not run past an op.
TEST_F(CeInternalMPITest, LaunchChunkedUnequalSizes)
{
    CheckChunkedBatch(ceComm, getActiveStream());
}

// ===========================================================================
// CeInternal_Neg – ncclCeImplemented logic (no CE hardware required)
// ===========================================================================

// NEG-01: ncclCeImplemented returns false for collectives CE does not handle.
//
// NOTE: ncclFuncAllReduce was moved out of this negative list in PR #8443
// ("Users/galaband/rccl ce ar no pipeline"), which added CE AllReduce support
// (ce_coll.cc's ncclCeImplemented() switch now returns true for
// ncclFuncAllReduce). That PR updated the switch statement but never updated
// this test, leaving a stale assertion that CE_Internal_Neg has failed on
// ever since (verified identical on rccl/gfx1250:f43c171 and PR #8945 tip).
// AllReduce and ReduceScatter positive expectations live in NEG-02 below,
// alongside the driver-gated checks for the other CE-supported collectives.
TEST(CeInternalNeg, CeImplementedReturnsFalseForUnsupported)
{
    EXPECT_FALSE(ncclCeImplemented(ncclFuncBroadcast, ncclDevSum, ncclFloat32));
}

// NEG-02: On ROCm 7.12+ or 7.0.2.x, ncclCeImplemented returns true for
//         the supported CE collectives.
TEST(CeInternalNeg, CeImplementedReturnsTrueOnSupportedDriver)
{
    if(!isCeDriverSupported())
        GTEST_SKIP() << "CE not available (binary not compiled with CE_BATCH_ASYNC_SUPPORTED)";
    if(!isCeRuntimeDriverSupported())
        GTEST_SKIP() << "CE not supported on this runtime driver "
                        "(need ROCm >= 7.12 or 7.0.2.x backport [70051831, 70060000))";

    EXPECT_TRUE(ncclCeImplemented(ncclFuncAllGather, ncclDevSum, ncclFloat32));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncAlltoAll,  ncclDevSum, ncclFloat32));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncAlltoAllv, ncclDevSum, ncclFloat32));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncScatter,   ncclDevSum, ncclFloat32));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncGather,    ncclDevSum, ncclFloat32));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, ncclFloat32));
    EXPECT_TRUE(ncclCeImplemented(ncclFuncReduceScatter, ncclDevSum, ncclFloat32));
}

// NEG-03: ncclCeAlltoAllv rejects missing size metadata before launching transfers.
TEST_F(CeInternalMPITest, AlltoAllvMissingSizesReturnsInvalidUsage)
{
    ncclCeCollArgs args{};
    args.sizes = nullptr;
    EXPECT_EQ(ncclCeAlltoAllv(ceComm, &args, getActiveStream()), ncclInvalidUsage);
}

// ===========================================================================
// CeAllReduceLsaGuard – ncclCeAllReduce addresses peers by world rank, which is
// only the LSA rank when one LSA team spans the comm. These run on comms where
// it does not: 2+ nodes, or one node with NCCL_LSA_TEAM_SIZE below the rank
// count. CE init is not a precondition (it never happens on these comms).
// ===========================================================================

class CeAllReduceLsaTestBase : public MPITestBase
{
protected:
    ncclComm* comm_ = nullptr;

    void SetUp() override
    {
        MPITestBase::SetUp();
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;
        if(!validateTestPrerequisites(/*min_processes=*/2))
            GTEST_SKIP() << "Requires 2+ ranks";

        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        comm_ = static_cast<ncclComm*>(getActiveCommunicator());
        ASSERT_NE(comm_, nullptr);
    }

    void TearDown() override
    {
        comm_ = nullptr;
        MPITestBase::TearDown();
    }

    // Rank-unique send data (rank + 1) and a sentinel in recv, so a partial
    // write or a stale result is visible.
    void fillBuffers(void* send, void* recv, size_t count)
    {
        ASSERT_EQ(hipSuccess, ceFillRankScalarFloat(send, count, comm_->rank));
        ASSERT_EQ(hipSuccess, hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(recv), kSentinelBits, count));
    }

    bool recvStillSentinel(void* recv, size_t count)
    {
        std::vector<uint32_t> host(count);
        if(hipMemcpy(host.data(), recv, count * sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for(uint32_t v : host)
            if(v != kSentinelBits)
                return false;
        return true;
    }

    bool allReduceSumCorrect(void* recv, size_t count)
    {
        const int nRanks = comm_->nRanks;
        const float expected = static_cast<float>(nRanks) * static_cast<float>(nRanks + 1) / 2.0f;
        size_t errIdx; float errExp, errAct;
        return RCCLTestHelpers::verifyBufferData<float>(
            recv, count, [expected](size_t) { return expected; }, 0, 1e-3, &errIdx, &errExp, &errAct);
    }

    bool ceAllReduceSelected(const void* send, void* recv, size_t count)
    {
        int algo = 0, proto = 0, nCh = 0;
        ncclResult_t res = rcclGetCollImplInfo(comm_, ncclFuncAllReduce, count, ncclFloat32, ncclSum,
                                               send, recv, /*graphCapturing=*/0, &algo, &proto, &nCh);
        return res == ncclSuccess && (algo == RCCL_CE_REGISTERED || algo == RCCL_CE_2SHOT);
    }

    static constexpr uint32_t kSentinelBits = 0x7fc0dead; // a NaN float, never an AllReduce sum
    // One staging-slot chunk: a single-step call.
    static constexpr size_t kSingleStepBytes = 64 * 1024;
    // 256 MiB total gives every shard several chunks, so totalSteps > 1 and the
    // persistent reduce kernel would be queued before Phase 1.
    static constexpr size_t kPipelinedBytes = 256ull * 1024 * 1024;
};

class CeAllReduceLsaGuardTest : public CeAllReduceLsaTestBase
{
protected:
    void SetUp() override
    {
        CeAllReduceLsaTestBase::SetUp();
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;
        // The LSA size is comm-wide (NCCL_LSA_TEAM_SIZE and node layout), so
        // every rank takes the same branch.
        if(ncclDevrIsOneLsaTeam(comm_))
            GTEST_SKIP() << "One LSA team spans the comm; run on 2+ nodes or set "
                            "NCCL_LSA_TEAM_SIZE below the rank count";
    }
};

// The positive side of the guard: one node, one LSA team spanning the comm.
class CeAllReduceSpanningLsaTest : public CeAllReduceLsaTestBase
{
protected:
    void SetUp() override
    {
        CeAllReduceLsaTestBase::SetUp();
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;
        if(!ncclDevrIsOneLsaTeam(comm_))
            GTEST_SKIP() << "LSA team does not span the comm; run on one node without NCCL_LSA_TEAM_SIZE";
    }
};

// LSA-01: a direct ncclCeAllReduce on a comm whose LSA team does not span it
// returns ncclInvalidUsage on every rank before staging or any launch, for both
// the single-step and the pipelined geometry. Without the guard the pipelined
// call leaves a persistent reduce kernel waiting on the stream.
TEST_F(CeAllReduceLsaGuardTest, RejectsBeforeStagingOrLaunch)
{
    using namespace RCCLTestGuards;
    for(size_t bytes : {kSingleStepBytes, kPipelinedBytes})
    {
        SCOPED_TRACE(testing::Message() << "bytes=" << bytes);
        const size_t count = ceAllReduceAlignedCount(bytes / sizeof(float), comm_->nRanks);
        ASSERT_GT(count, 0u);

        void* send = nullptr;
        void* recv = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&send, count * sizeof(float)));
        DeviceBufferAutoGuard sendGuard(send);
        ASSERT_EQ(hipSuccess, hipMalloc(&recv, count * sizeof(float)));
        DeviceBufferAutoGuard recvGuard(recv);
        ASSERT_NO_FATAL_FAILURE(fillBuffers(send, recv, count));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

        const ncclResult_t ret = ncclCeAllReduce(comm_, send, recv, count, ncclFloat32, ncclSum,
                                                 getActiveStream(), /*recvWin=*/nullptr,
                                                 /*profilerArgs=*/nullptr);
        EXPECT_TRUE(MPIHelpers::allRanksTrue(ret == ncclInvalidUsage))
            << "rank " << comm_->rank << " got " << ncclGetErrorString(ret)
            << "; every rank must reject a split LSA team";
        EXPECT_EQ(comm_->ceColl.ceARTmpBuf, nullptr) << "guard must run before staging is allocated";
        EXPECT_EQ(hipSuccess, hipStreamQuery(getActiveStream())) << "guard must run before any launch";
        EXPECT_TRUE(recvStillSentinel(recv, count)) << "rejected call wrote into recvbuff";
    }
}

// LSA-02: after the rejection the comm and stream are still usable. A public
// AllReduce on the same stream completes with the correct sum, which would
// hang behind a leftover persistent reduce kernel.
TEST_F(CeAllReduceLsaGuardTest, CommUsableAfterRejection)
{
    using namespace RCCLTestGuards;
    const size_t count = ceAllReduceAlignedCount(kPipelinedBytes / sizeof(float), comm_->nRanks);

    void* send = nullptr;
    void* recv = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&send, count * sizeof(float)));
    DeviceBufferAutoGuard sendGuard(send);
    ASSERT_EQ(hipSuccess, hipMalloc(&recv, count * sizeof(float)));
    DeviceBufferAutoGuard recvGuard(recv);
    ASSERT_NO_FATAL_FAILURE(fillBuffers(send, recv, count));

    ASSERT_TRUE(MPIHelpers::allRanksTrue(
        ncclCeAllReduce(comm_, send, recv, count, ncclFloat32, ncclSum, getActiveStream(), nullptr, nullptr) ==
        ncclInvalidUsage));

    ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(send, recv, count, ncclFloat32, ncclSum, getActiveCommunicator(),
                                             getActiveStream()));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    EXPECT_TRUE(MPIHelpers::allRanksTrue(allReduceSumCorrect(recv, count)))
        << "AllReduce after the rejected CE call produced a wrong result";
}

// LSA-03: the public API never reaches CE AllReduce on a split LSA team, even
// with CE forced. Registered CE is rejected by ncclCeAvailable, and 2-shot needs
// a staging buffer that only a CE AllReduce allocates, so it must stay null.
// Each size is called twice so the second call would see staging from the first.
TEST_F(CeAllReduceLsaGuardTest, PublicAllReduceNeverSelectsCe)
{
    using namespace RCCLTestGuards;
    if(!isCeAllReduceDispatchConfigured() ||
       MPIHelpers::getEnvParam("RCCL_FORCE_CE_ALLREDUCE", 0) != 1)
        GTEST_SKIP() << "Needs the forced CE AllReduce env: NCCL_CTA_POLICY=2, NCCL_LOCAL_REGISTER=0, "
                        "NCCL_CUMEM_ENABLE=1, RCCL_CE_ALLREDUCE=1, RCCL_FORCE_CE_ALLREDUCE=1";

    for(size_t bytes : {kSingleStepBytes, size_t(8) * 1024 * 1024, kPipelinedBytes})
    {
        SCOPED_TRACE(testing::Message() << "bytes=" << bytes);
        const size_t count = ceAllReduceAlignedCount(bytes / sizeof(float), comm_->nRanks);

        void* send = nullptr;
        void* recv = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&send, count * sizeof(float)));
        DeviceBufferAutoGuard sendGuard(send);
        ASSERT_EQ(hipSuccess, hipMalloc(&recv, count * sizeof(float)));
        DeviceBufferAutoGuard recvGuard(recv);

        EXPECT_FALSE(MPIHelpers::anyRankTrue(ceAllReduceSelected(send, recv, count)))
            << "selector reports CE AllReduce on a split LSA team";
        for(int call = 0; call < 2; ++call)
        {
            ASSERT_NO_FATAL_FAILURE(fillBuffers(send, recv, count));
            ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(send, recv, count, ncclFloat32, ncclSum,
                                                     getActiveCommunicator(), getActiveStream()));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
            EXPECT_TRUE(MPIHelpers::allRanksTrue(allReduceSumCorrect(recv, count))) << "call " << call;
        }
    }
    EXPECT_EQ(comm_->ceColl.ceARTmpBuf, nullptr) << "a CE AllReduce ran and allocated staging";
}

// LSA-04: on a spanning LSA team, forced CE on plain buffers is selected before
// staging exists, allocates it, and every call returns the correct sum.
TEST_F(CeAllReduceSpanningLsaTest, ForcedUnregisteredAllReduceUsesCe)
{
    using namespace RCCLTestGuards;
    if(!isCeAllReduceDispatchConfigured() ||
       MPIHelpers::getEnvParam("RCCL_FORCE_CE_ALLREDUCE", 0) != 1)
        GTEST_SKIP() << "Needs the forced CE AllReduce env: NCCL_CTA_POLICY=2, NCCL_LOCAL_REGISTER=0, "
                        "NCCL_CUMEM_ENABLE=1, RCCL_CE_ALLREDUCE=1, RCCL_FORCE_CE_ALLREDUCE=1";
    ASSERT_EQ(comm_->ceColl.ceARTmpBuf, nullptr) << "staging must not exist before the first CE AllReduce";

    for(size_t bytes : {kSingleStepBytes, size_t(8) * 1024 * 1024})
    {
        SCOPED_TRACE(testing::Message() << "bytes=" << bytes);
        const size_t count = ceAllReduceAlignedCount(bytes / sizeof(float), comm_->nRanks);

        void* send = nullptr;
        void* recv = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&send, count * sizeof(float)));
        DeviceBufferAutoGuard sendGuard(send);
        ASSERT_EQ(hipSuccess, hipMalloc(&recv, count * sizeof(float)));
        DeviceBufferAutoGuard recvGuard(recv);

        for(int call = 0; call < 2; ++call)
        {
            SCOPED_TRACE(testing::Message() << "call " << call);
            EXPECT_TRUE(MPIHelpers::allRanksTrue(ceAllReduceSelected(send, recv, count)))
                << "selector does not report CE AllReduce on a spanning LSA team";
            ASSERT_NO_FATAL_FAILURE(fillBuffers(send, recv, count));
            ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(send, recv, count, ncclFloat32, ncclSum,
                                                     getActiveCommunicator(), getActiveStream()));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
            EXPECT_TRUE(MPIHelpers::allRanksTrue(allReduceSumCorrect(recv, count)));
            EXPECT_NE(comm_->ceColl.ceARTmpBuf, nullptr) << "the CE AllReduce did not allocate staging";
        }
    }
}

// ===========================================================================
// Internal RMA contexts on comms with unequal ranks per node
//
// ncclRmaProxyConnectOnce builds the hierarchical-CE internal contexts only when
// ncclRmaWantInternalCtx says so, and ncclRmaProxyCreateContext is collective: a
// rank that builds them while a peer does not leaves the first stuck in a handshake
// the peer never answers (or fails the connect with a garbled handle). On a comm
// that is not symmetric the device runtime overwrites each rank's LSA team size with
// its own node size, so a gate that compares it against the largest node answers
// differently on the largest node and on the others. Needs a comm that spans nodes
// with different rank counts, e.g.
//   mpirun --host a:8,b:4 -np 12   (NCCL_RMA_EAGER_INIT=1, NCCL_CTA_POLICY=2)
// and NCCL_WIN_ENABLE=0 to take the non-symmetric path.
// ===========================================================================

class CeRmaInternalCtxUnevenNodesTest : public MPITestBase
{
protected:
    ncclComm* comm_ = nullptr;

    void SetUp() override
    {
        MPITestBase::SetUp();
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;
        if(!validateTestPrerequisites(/*min_processes=*/3, kNoProcessLimit,
                                      /*require_power_of_two=*/false, /*min_nodes=*/2))
            GTEST_SKIP() << "Requires 3+ ranks on 2+ nodes";
        // The connect runs at comm init only when it is eager; otherwise it waits for the
        // first window registration, which this test does not make.
        if(MPIHelpers::getEnvParam("NCCL_RMA_EAGER_INIT", 0) != 1)
            GTEST_SKIP() << "Needs NCCL_RMA_EAGER_INIT=1";

        // A failed connect on some ranks (the defect under test) is reported on all of them.
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        comm_ = static_cast<ncclComm*>(getActiveCommunicator());
        ASSERT_NE(comm_, nullptr);

        // Node layout is comm-wide, so every rank takes the same branch below.
        if(comm_->nNodes < 2 || comm_->minLocalRanks == comm_->maxLocalRanks)
            GTEST_SKIP() << "Needs unequal ranks per node, e.g. --host a:8,b:4";
        if(!MPIHelpers::allRanksTrue(comm_->hostRmaSupport))
            GTEST_SKIP() << "Host RMA proxy is not available on this system";
    }

    void TearDown() override
    {
        comm_ = nullptr;
        MPITestBase::TearDown();
    }

    // A public collective on the comm, with a per-rank pattern, so a comm left half
    // initialised fails here rather than in a later test.
    void expectAllGatherWorks()
    {
        constexpr size_t kCount = 256;
        const int        nRanks = comm_->nRanks;
        void*            send   = nullptr;
        void*            recv   = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&send, kCount * sizeof(int)));
        RCCLTestGuards::DeviceBufferAutoGuard sendGuard(send);
        ASSERT_EQ(hipSuccess, hipMalloc(&recv, kCount * nRanks * sizeof(int)));
        RCCLTestGuards::DeviceBufferAutoGuard recvGuard(recv);

        std::vector<int> host(kCount, comm_->rank + 1);
        ASSERT_EQ(hipSuccess, hipMemcpy(send, host.data(), kCount * sizeof(int), hipMemcpyHostToDevice));
        ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(send, recv, kCount, ncclInt32, getActiveCommunicator(),
                                                 getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        std::vector<int> gathered(kCount * nRanks);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(gathered.data(), recv, gathered.size() * sizeof(int), hipMemcpyDeviceToHost));
        bool ok = true;
        for(int r = 0; r < nRanks; ++r)
            for(size_t i = 0; i < kCount; ++i)
                ok = ok && gathered[r * kCount + i] == r + 1;
        EXPECT_TRUE(MPIHelpers::allRanksTrue(ok));
    }
};

// RMA-INT-01: a non-symmetric comm never uses the hierarchical CE path, so none of its
// ranks builds internal contexts. The connect completes everywhere (the defect failed it
// on the largest node) and the comm runs a collective afterwards.
TEST_F(CeRmaInternalCtxUnevenNodesTest, NonSymmetricCommBuildsNoInternalContextsOnAnyNode)
{
    if(MPIHelpers::getEnvParam("NCCL_WIN_ENABLE", 1) != 0)
        GTEST_SKIP() << "Needs NCCL_WIN_ENABLE=0 for a non-symmetric comm";
    ASSERT_MPI_FALSE(comm_->symmetricSupport);
    if(!(comm_->config.CTAPolicy & NCCL_CTA_POLICY_ZERO))
        GTEST_SKIP() << "Needs NCCL_CTA_POLICY=2, the policy that provisions internal contexts";

    const auto& rma = comm_->rmaState.rmaProxyState;
    EXPECT_TRUE(MPIHelpers::allRanksTrue(rma.connected)) << "the RMA proxy did not connect on every rank";
    EXPECT_EQ(rma.numIntCtx, 0) << "rank " << comm_->rank << " built internal contexts on a non-symmetric comm";
    ASSERT_NO_FATAL_FAILURE(expectAllGatherWorks());
}

// RMA-INT-02: whatever the symmetric setting, every rank of the comm decides alike. The
// gate is part of a collective, so a split decision is the defect regardless of its value.
TEST_F(CeRmaInternalCtxUnevenNodesTest, AllRanksAgreeOnInternalContexts)
{
    // Unequal ranks per node never take the hierarchical CE path, symmetric or not: the comm-wide
    // LSA team is the gcd of the node sizes and stays below the largest node. So no rank builds the
    // contexts, and every rank must say so. This pins the agreement invariant on the symmetric
    // arm; the non-symmetric arm, where the old gate diverged per rank, is the test above.
    const int  numIntCtx = comm_->rmaState.rmaProxyState.numIntCtx;
    const bool none      = MPIHelpers::allRanksTrue(numIntCtx == 0);
    EXPECT_TRUE(none) << "rank " << comm_->rank << " has " << numIntCtx
                      << " internal contexts on a comm with unequal ranks per node";
    ASSERT_NO_FATAL_FAILURE(expectAllGatherWorks());
}

// ===========================================================================
// CeInternal_FaultInj – fault injection (ENABLE_FAULT_INJECTION only)
// Build: cmake -DENABLE_FAULT_INJECTION=ON; Run: --gtest_filter=CeInternalFaultInj*
// ===========================================================================

#ifdef ENABLE_FAULT_INJECTION
#include "ce_fault_inject.h"

// Inherits CeInternalMPITest; clears all CE faults in TearDown.
class CeFaultInjTest : public CeInternalMPITest
{
protected:
    void TearDown() override
    {
        if(ceComm != nullptr)
            ncclCeFaultClear(ceComm);
        CeInternalMPITest::TearDown();
    }
};

// FAULT-01: CE_FAULT_SYNC_PREP makes ncclPrepUCSync return ncclSystemError.
//           After clearing, the same call must succeed.
TEST_F(CeFaultInjTest, SyncPrepErrorPropagates)
{
    requireMinRanks(2);
    auto   batch = makePrepSyncBatch();
    size_t opIdx = 0;

    ASSERT_EQ(ncclCeFaultSet(ceComm, CE_FAULT_SYNC_PREP), ncclSuccess);
    EXPECT_EQ(ncclPrepUCSync(ceComm, false, batch.data(), &opIdx, getActiveStream()),
              ncclSystemError)
        << "Expected ncclSystemError when CE_FAULT_SYNC_PREP is armed";

    ASSERT_EQ(ncclCeFaultClear(ceComm), ncclSuccess);
    opIdx = 0;
    EXPECT_EQ(ncclPrepUCSync(ceComm, false, batch.data(), &opIdx, getActiveStream()),
              ncclSuccess)
        << "Expected ncclSuccess after fault cleared";
}

// FAULT-02: CE_FAULT_LAUNCH_OP makes ncclCeLaunchBatchOps return
//           ncclSystemError even for a non-empty batch.
//           After clearing, the same call must succeed.
TEST_F(CeFaultInjTest, LaunchBatchOpsErrorPropagates)
{
    using namespace RCCLTestGuards;
    constexpr int    kOps  = 2;
    constexpr size_t kBytes = sizeof(float);

    // DeviceBufferAutoGuard ensures hipFree is called on all paths, including early ASSERT exits.
    void* srcPtr = nullptr;
    ASSERT_EQ(hipMalloc(&srcPtr, kBytes), hipSuccess);
    DeviceBufferAutoGuard srcGuard(srcPtr);

    void* dstPtr = nullptr;
    ASSERT_EQ(hipMalloc(&dstPtr, kBytes), hipSuccess);
    DeviceBufferAutoGuard dstGuard(dstPtr);

    ncclCeBatchOpsParams params{};
    ASSERT_EQ(ncclCeInitBatchOpsParams(&params, kOps), ncclSuccess);
    SCOPE_EXIT(ncclCeFreeBatchOpsParams(&params));

    for(int i = 0; i < kOps; ++i)
    {
        params.srcs[i]  = static_cast<float*>(srcPtr);
        params.dsts[i]  = static_cast<float*>(dstPtr);
        params.sizes[i] = kBytes;
    }
    params.numOps = kOps;

    ncclCeCollArgs collArgs{};
    ASSERT_EQ(ncclCeFaultSet(ceComm, CE_FAULT_LAUNCH_OP), ncclSuccess);
    EXPECT_EQ(ncclCeLaunchBatchOps(ceComm, &params, getActiveStream(), &collArgs),
              ncclSystemError)
        << "Expected ncclSystemError when CE_FAULT_LAUNCH_OP is armed";

    ASSERT_EQ(ncclCeFaultClear(ceComm), ncclSuccess);
    EXPECT_EQ(ncclCeLaunchBatchOps(ceComm, &params, getActiveStream(), &collArgs),
              ncclSuccess)
        << "Expected ncclSuccess after fault cleared";
    EXPECT_EQ(hipStreamSynchronize(getActiveStream()), hipSuccess);
    // srcGuard, dstGuard, and params freed automatically on scope exit.
}

// FAULT-03: CE_FAULT_INIT makes ncclCeInit return ncclSystemError and leaves
//           CE un-initialized (baseUCSymReadyPtr remains null after the call).
TEST_F(CeFaultInjTest, InitErrorPreventsSetup)
{
    ASSERT_EQ(ncclCeFinalize(ceComm), ncclSuccess);
    ASSERT_EQ(ceComm->ceColl.baseUCSymReadyPtr, nullptr);

    ASSERT_EQ(ncclCeFaultSet(ceComm, CE_FAULT_INIT), ncclSuccess);
    EXPECT_EQ(ncclCeInit(ceComm), ncclSystemError)
        << "Expected ncclSystemError when CE_FAULT_INIT is armed";
    EXPECT_EQ(ceComm->ceColl.baseUCSymReadyPtr, nullptr)
        << "Failed init must not set baseUCSymReadyPtr";

    ASSERT_EQ(ncclCeFaultClear(ceComm), ncclSuccess);
    EXPECT_EQ(ncclCeInit(ceComm), ncclSuccess)
        << "Expected ncclSuccess after fault cleared";
    EXPECT_NE(ceComm->ceColl.baseUCSymReadyPtr, nullptr)
        << "Successful re-init should set baseUCSymReadyPtr";
}

// FAULT-04: Multiple faults can be armed simultaneously; each targeted
//           function returns ncclSystemError; ncclCeFaultClear restores all.
TEST_F(CeFaultInjTest, MultipleFaultsArmedAndCleared)
{
    requireMinRanks(2);

    ASSERT_EQ(ncclCeFaultSet(ceComm, CE_FAULT_SYNC_PREP | CE_FAULT_LAUNCH_OP),
              ncclSuccess);
    EXPECT_EQ(ncclCeFaultGet(ceComm), CE_FAULT_SYNC_PREP | CE_FAULT_LAUNCH_OP)
        << "Both fault bits should be visible via ncclCeFaultGet";

    auto   batch = makePrepSyncBatch();
    size_t opIdx = 0;
    EXPECT_EQ(ncclPrepUCSync(ceComm, false, batch.data(), &opIdx, getActiveStream()),
              ncclSystemError);

    ncclCeBatchOpsParams emptyParams{};
    emptyParams.numOps = 1; // non-zero to bypass the early-out
    ncclCeCollArgs collArgs{};
    EXPECT_EQ(ncclCeLaunchBatchOps(ceComm, &emptyParams, getActiveStream(), &collArgs),
              ncclSystemError);

    ASSERT_EQ(ncclCeFaultClear(ceComm), ncclSuccess);
    EXPECT_EQ(ncclCeFaultGet(ceComm), 0u) << "All faults should be cleared";

    opIdx = 0;
    EXPECT_EQ(ncclPrepUCSync(ceComm, false, batch.data(), &opIdx, getActiveStream()),
              ncclSuccess);
}

#endif // ENABLE_FAULT_INJECTION

#endif // MPI_TESTS_ENABLED
