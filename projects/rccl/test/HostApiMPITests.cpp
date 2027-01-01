/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file HostApiMPITests.cpp
 * @brief P0 unit tests for RCCL's one-sided RMA Host API
 *
 * Tests cover:
 *   W1  - WindowRegisterDeregister: collective register/deregister lifecycle
 *   P1  - SinglePutRank0ToRank1:   basic ncclPutSignal + ncclWaitSignal
 *   G1  - GraphCaptureReplayPutWait: capture once, replay and verify repeatedly
 *   G2  - GraphCaptureReplayPutWaitProxyPath: G1 with the peers outside one LSA team (RMA proxy)
 *   P2  - PutWithNonZeroOffset:    peerWinOffset at kSize/2
 *   P3  - PutMultipleDataTypes:    float32, int32, float16 (raw bytes)
 *   S1  - SignalOnlyNoData:        ncclSignal with no data transfer
 *   WS2 - WaitSignalFenceSemantics: three back-to-back puts, opCnt=3
 *   O1  - DataVisibilityAfterSync: explicit host read of fine-grain memory
 *   E1  - PutSignalNullLocalbuff:  null localbuf → error (or skip)
 *   E2  - PutSignalNullWindow:     null peerWin  → error
 *   E3  - PutSignalOffsetOutOfBounds: offset past end → error (or skip)
 *   E4  - PutSignalInvalidSigIdx:  sigIdx=1 on default numRmaSig=1 → error
 *   E8  - PutSignalCountOverflow: byte size overflows size_t → error
 *   MS1 - PutSignalMultiSigIdx:    numRmaSig=2 unclamped, sigIdx=1 accepted
 *   MC1 - PutSignalMultiCtx:       numRmaCtx=2, striped puts + waits
 *   P7  - DenseAllToAllPutSignal: every rank puts to every peer in one group,
 *                                 uniform and uneven sizes
 *   M1  - TwoCommunicatorsIndependentWindows: two comms, independent windows
 *   M2  - StressManySmallPuts:     100×64-byte PUTs, opCnt=100 wait
 *   P6  - PutToSelf:              PUT to own window (peer=self loopback)
 *   W3  - DoubleDeregister:       ncclCommWindowDeregister twice on same handle
 *   W4  - DestroyCommWithoutDeregister: window auto-freed during commFree
 *   R1  - RmaDisableIntraNodePutUsesCe: NCCL_RMA_DISABLE=1 leaves LSA puts working
 *   R2  - RmaDisableCrossNodePutFails:  NCCL_RMA_DISABLE=1 fails non-LSA put/wait,
 *                                       without hanging or poisoning the comm
 *
 * Constraints (proxy GIN path):
 *   flags = 0, winFlags = winMode()
 *     (NCCL_WIN_COLL_SYMMETRIC when NCCL_CUMEM_ENABLE=1, else NCCL_WIN_DEFAULT)
 *   Default communicators still use numRmaSig=1 / numRmaCtx=1, so E4/E5 reject
 *   sigIdx=1 / ctx=1. Multi-signal/context happy paths use HostApiConfigTest.
 *
 * API signatures (from src/nccl.h.in):
 *   ncclResult_t ncclMemAlloc(void** ptr, size_t size);
 *   ncclResult_t ncclMemFree(void* ptr);
 *   ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void* buff, size_t size,
 *                                        ncclWindow_t* win, int winFlags);
 *   ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win);
 *   ncclResult_t ncclPutSignal(const void* localbuff, size_t count,
 *                               ncclDataType_t datatype, int peer,
 *                               ncclWindow_t peerWin, size_t peerWinOffset,
 *                               int sigIdx, int ctx, unsigned int flags,
 *                               ncclComm_t comm, hipStream_t stream);
 *   ncclResult_t ncclSignal(int peer, int sigIdx, int ctx, unsigned int flags,
 *                            ncclComm_t comm, hipStream_t stream);
 *   ncclResult_t ncclWaitSignal(int nDesc, ncclWaitSignalDesc_t* signalDescs,
 *                                ncclComm_t comm, hipStream_t stream);
 *
 * Run (example):
 *   mpirun -np 2 ./rccl-UnitTestsMPI --gtest_filter=HostApiTest.*
 */

#if defined(MPI_TESTS_ENABLED) && defined(RCCL_ENABLE_HOST_API_TESTS)

#include "MPITestBase.hpp"
#include "MPIHelpers.hpp"
#include "ResourceGuards.hpp"
#include "SymmetricMemPrereq.hpp"
#include "HostApiHelpers.hpp"
#include "TestChecks.hpp"

#include <hip/hip_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <iterator>
#include <vector>

using namespace MPITestConstants;
using namespace RCCLTestGuards;
using namespace RCCLHostApiHelpers;

// ---------------------------------------------------------------------------
// busy wait kernel
// ---------------------------------------------------------------------------
__global__ void hostApiSpinKernel(unsigned long long cycles, volatile int* sink)
{
    unsigned long long start = clock64();
    int                acc   = 0;
    while(static_cast<unsigned long long>(clock64() - start) < cycles)
        acc++;
    if(sink)
        *sink = acc;
}

namespace RcclUnitTesting
{

// ============================================================================
// Test fixture
// ============================================================================

/**
 * @class HostApiTest
 * @brief GTest fixture for RCCL Host API (one-sided RMA) tests.
 *
 * SetUp creates a communicator for all ranks; individual tests call
 * validateTestPrerequisites() to skip when rank count is insufficient.
 */
class HostApiTest : public MPITestBase
{
protected:
    void SetUp() override
    {
        MPITestBase::SetUp();
        ASSERT_EQ(ncclSuccess, createTestCommunicator());
    }

    // Convenience: get rank and world size from the active communicator.
    int rank()   const
    {
        int r = -1;
        ncclCommUserRank(const_cast<HostApiTest*>(this)->getActiveCommunicator(), &r);
        return r;
    }
    int nRanks() const
    {
        int n = -1;
        ncclCommCount(const_cast<HostApiTest*>(this)->getActiveCommunicator(), &n);
        return n;
    }

    // Capture ncclPutSignal (rank 0 -> rank 1) / ncclWaitSignal once, then replay and verify.
    // Callers check prerequisites first; the assertions here only return from this helper.
    void runGraphCaptureReplayPutWait();
};

// Communicator created with ncclCommInitRankConfig so tests can raise
// numRmaSig / numRmaCtx above the default of 1.
class HostApiConfigTest : public HostApiTest
{
protected:
    int wantNumRmaSig_ = 1;
    int wantNumRmaCtx_ = 1;
    ncclConfig_t config_ = NCCL_CONFIG_INITIALIZER;

    ncclConfig_t* communicatorConfig() override
    {
        config_.numRmaSig = wantNumRmaSig_;
        config_.numRmaCtx = wantNumRmaCtx_;
        return &config_;
    }
};

class HostApiMultiSigTest : public HostApiConfigTest
{
protected:
    HostApiMultiSigTest() { wantNumRmaSig_ = 2; }
};

class HostApiMultiCtxTest : public HostApiConfigTest
{
protected:
    HostApiMultiCtxTest() { wantNumRmaCtx_ = 2; }
};

// ============================================================================
// Constants shared across tests
// ============================================================================

namespace
{
constexpr size_t kTransferSize = 256 * 1024; // 256 KiB per PUT
// Window is large enough to hold the receive region AND the send region so
// that the source buffer for ncclPutSignal is always part of a registered
// window (required by the proxy GIN path).
constexpr size_t kOneMB        = 2 * kTransferSize; // send + recv regions
constexpr size_t kSendOffset   = 0;                 // sender carves src from here
constexpr size_t kRecvOffset   = kTransferSize;     // receiver data lands here
constexpr int    kSigIdx       = 0;
constexpr int    kCtx          = 0;
constexpr unsigned int kFlags  = 0;

// Window registration flag, selected at run time from NCCL_CUMEM_ENABLE.
//   NCCL_CUMEM_ENABLE=1 -> NCCL_WIN_COLL_SYMMETRIC  (Put/Signal data path works)
//   NCCL_CUMEM_ENABLE=0 -> NCCL_WIN_DEFAULT         (non-symmetric fallback)
inline int winMode()
{
    static int mode = -2;
    if (mode == -2) {
        const char* e = getenv("NCCL_CUMEM_ENABLE");
        const bool wantSymmetric = e ? (atoi(e) != 0) : true;
        mode = (wantSymmetric && ncclCuMemRuntimeSupported()) ? NCCL_WIN_COLL_SYMMETRIC
                                                              : NCCL_WIN_DEFAULT;
    }
    return mode;
}

// NCCL_RMA_DISABLE is an NCCL_PARAM, cached for the process on first read, so a
// test cannot set it itself; the runner config does, and R1/R2 skip without it.
inline bool rmaDisableSet()
{
    const char* e = getenv("NCCL_RMA_DISABLE");
    return e && atoi(e) != 0;
}

// Calibrate how many clock64() cycles approximate targetMs of GPU busy wait.
inline unsigned long long calibrateSpinCycles(hipStream_t s, volatile int* sink,
                                              double targetMs)
{
    const unsigned long long probe = 1500000ULL * 1000ULL; // ~1 ms @ 1.5 GHz guess
    auto t0 = std::chrono::steady_clock::now();
    hipLaunchKernelGGL(hostApiSpinKernel, dim3(1), dim3(1), 0, s, probe, sink);
    (void)hipStreamSynchronize(s);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if(ms < 1e-3)
        ms = 1e-3;
    return static_cast<unsigned long long>((probe / ms) * targetMs);
}
} // namespace

// ============================================================================
// W1 — WindowRegisterDeregister
// ============================================================================

/**
 * @test HostApiTest.WindowRegisterDeregister
 * @brief Verify collective ncclCommWindowRegister / ncclCommWindowDeregister lifecycle.
 *
 * All ranks allocate a fine-grain buffer, collectively register a window,
 * skip if the system does not support windows, then deregister.
 */
TEST_F(HostApiTest, WindowRegisterDeregister)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int myRank = rank();

    // Allocate fine-grain buffer (CPU-accessible on ROCm).
    void* buf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&buf, kOneMB));
    auto bufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(buf); });

    // Collective window registration.
    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(getActiveCommunicator(), buf, kOneMB, &win, winMode());

    ASSERT_MPI_NE(win, nullptr);

    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // NcclWindowGuard destructor calls ncclCommWindowDeregister.
    TEST_INFO("W1 rank %d: window registered and will be deregistered by guard.", myRank);
}

// ============================================================================
// P1 — SinglePutRank0ToRank1
// ============================================================================

/**
 * @test HostApiTest.SinglePutRank0ToRank1
 * @brief Basic ncclPutSignal (rank 0 → rank 1) + ncclWaitSignal (rank 1).
 *
 * Rank 0 fills a source buffer with FillBuf, issues ncclPutSignal to
 * rank 1's window.  Rank 1 issues ncclWaitSignal(opCnt=1).  After
 * hipStreamSynchronize rank 1 verifies the window buffer.
 */
TEST_F(HostApiTest, SinglePutRank0ToRank1)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int myRank = rank();
    ncclComm_t    comm   = getActiveCommunicator();
    hipStream_t   stream = getActiveStream();

    // Both ranks allocate + register a window.
    // The window is split: [kSendOffset, kTransferSize) is the sender's source
    // region; [kRecvOffset, kRecvOffset+kTransferSize) is the receiver's dest.
    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());

    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Rank 0: fill the send region of its own window and PUT into rank 1's recv region.
    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
        FillBuf(srcBuf, kTransferSize, /*senderRank=*/0);
        putRes = ncclPutSignal(
            srcBuf, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    // Rank 1: wait for 1 signal from rank 0.
    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(/*nDesc=*/1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    // Both ranks synchronize the stream.
    {
        hipError_t _sync_err = hipStreamSynchronize(stream);
        if (_sync_err != hipSuccess) {
            fprintf(stderr, "Rank %d: hipStreamSynchronize FAILED: err=%d (%s)\n",
                myRank, (int)_sync_err, hipGetErrorString(_sync_err));
            fflush(stderr);
        }
        ASSERT_MPI_EQ(hipSuccess, _sync_err);
    }

    bool ok = (myRank != 1) ||
              VerifyBuf(static_cast<const uint8_t*>(winBuf) + kRecvOffset, kTransferSize, /*seed=*/0);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("P1 rank %d: SinglePutRank0ToRank1 passed.", myRank);
}

// ============================================================================
// G1 — GraphCaptureReplayPutWait
// ============================================================================

/**
 * @test HostApiTest.GraphCaptureReplayPutWait
 * @brief Capture ncclPutSignal/ncclWaitSignal once and replay repeatedly.
 *
 * Rank 0 captures a PUT into rank 1's window while rank 1 captures the
 * matching wait.  Each replay uses a different source pattern, proving that
 * the graph performs a fresh transfer rather than exposing data left by the
 * first launch.  No eager Put/Wait warm-up is issued before capture.
 */
TEST_F(HostApiTest, GraphCaptureReplayPutWait)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    if (auto reason = symmetricMemEnvAndRuntimeSkipReason(); !reason.empty())
        GTEST_SKIP() << reason;

    runGraphCaptureReplayPutWait();
}

/**
 * @test HostApiTest.GraphCaptureReplayPutWaitProxyPath
 * @brief Same capture/replay as G1, but the peers must be outside one LSA team so the
 *        put and wait go through the RMA proxy instead of the CE (copy engine) path.
 *
 * On one node this needs NCCL_LSA_TEAM_SIZE=1 so each rank is its own LSA team. With
 * NCCL_NET=Socket, NCCL_IB_DISABLE=1 and NCCL_GDRCOPY_ENABLE=0 this replays a captured
 * put with a host-backed signal through RMA/Socket. Skips when the peer is LSA-reachable,
 * since the put would then never touch the proxy.
 */
TEST_F(HostApiTest, GraphCaptureReplayPutWaitProxyPath)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    if (auto reason = symmetricMemEnvAndRuntimeSkipReason(); !reason.empty())
        GTEST_SKIP() << reason;

    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    const bool queried = (ncclCommQueryProperties(getActiveCommunicator(), &props) == ncclSuccess);
    ASSERT_MPI_TRUE(queried);
    if(props.nLsaTeams < 2)
    {
        GTEST_SKIP() << "Peers share one LSA team, so the put would use CE, not the RMA proxy. "
                        "Run with NCCL_LSA_TEAM_SIZE=1 on one node, or across nodes.";
    }

    runGraphCaptureReplayPutWait();
}

void HostApiTest::runGraphCaptureReplayPutWait()
{
    constexpr int kReplayCount = 10;

    const int   myRank = rank();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
    void* dstBuf = static_cast<uint8_t*>(winBuf) + kRecvOffset;

    hipGraph_t graph = nullptr;
    hipGraphExec_t graphExec = nullptr;
    bool captureActive = false;

    auto graphCleanup = makeScopeGuard([&]() {
        if(captureActive)
        {
            hipGraph_t abandonedGraph = nullptr;
            if(hipStreamEndCapture(stream, &abandonedGraph) == hipSuccess && abandonedGraph)
                (void)hipGraphDestroy(abandonedGraph);
        }
        if(graphExec)
            (void)hipGraphExecDestroy(graphExec);
        if(graph)
            (void)hipGraphDestroy(graph);
    });

    hipError_t captureRes = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    captureActive = (captureRes == hipSuccess);
    ASSERT_MPI_EQ(hipSuccess, captureRes);

    ncclResult_t rmaRes = ncclSuccess;
    if(myRank == 0)
    {
        rmaRes = ncclPutSignal(srcBuf, kTransferSize, ncclUint8,
                               /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
                               kSigIdx, kCtx, kFlags, comm, stream);
    }
    else
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        rmaRes = ncclWaitSignal(/*nDesc=*/1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, rmaRes);

    captureRes = hipStreamEndCapture(stream, &graph);
    captureActive = false;
    ASSERT_MPI_EQ(hipSuccess, captureRes);
    ASSERT_MPI_NE(nullptr, graph);

    size_t numNodes = 0;
    ASSERT_MPI_EQ(hipSuccess, hipGraphGetNodes(graph, nullptr, &numNodes));
    ASSERT_MPI_GT(numNodes, 0u);

    ASSERT_MPI_EQ(hipSuccess, hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    ASSERT_MPI_NE(nullptr, graphExec);

    for(int replay = 0; replay < kReplayCount; ++replay)
    {
        const int seed = 17 + replay * 31;
        if(myRank == 0)
            FillBuf(srcBuf, kTransferSize, seed);
        else
            FillSentinel(dstBuf, kTransferSize, 0);

        ASSERT_MPI_SUCCESS(MPI_Barrier(MPI_COMM_WORLD));
        ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(graphExec, stream));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        const bool dataValid = (myRank != 1) || VerifyBuf(dstBuf, kTransferSize, seed);
        ASSERT_MPI_TRUE(dataValid);
        TEST_INFO("G1 rank %d: replay %d/%d passed.", myRank, replay + 1, kReplayCount);
    }

    hipError_t destroyRes = hipGraphExecDestroy(graphExec);
    if(destroyRes == hipSuccess)
        graphExec = nullptr;
    ASSERT_MPI_EQ(hipSuccess, destroyRes);

    destroyRes = hipGraphDestroy(graph);
    if(destroyRes == hipSuccess)
        graph = nullptr;
    ASSERT_MPI_EQ(hipSuccess, destroyRes);

    TEST_INFO("G1 rank %d: GraphCaptureReplayPutWait passed.", myRank);
}

// ============================================================================
// A1 — PutSignalEnqueueIsAsync
// ============================================================================
/**
 * @test HostApiTest.PutSignalEnqueueIsAsync
 * @brief ncclPutSignal host-side enqueue must be asynchronous (no implicit
 *        CPU-GPU synchronization) even while the target stream is busy.
 *
 * Regression test:
 * defect was an implicit stream synchronization inside the CE / putSignal
 * enqueue path caused by staging the signal value through a pageable host
 * memcpy.
 */
TEST_F(HostApiTest, PutSignalEnqueueIsAsync)
{
    constexpr double kSpinMs        = 80.0;  // how long the busy wait kernel runs
    constexpr double kBlockFraction = 0.5;   // host-return >= this*kSpinMs => blocked
    constexpr int    kAsyncNumPuts  = 16;    // puts issued per measurement
    constexpr size_t kAsyncPutElems = 256;   // uint8 elements per put (small)

    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int   myRank = rank();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    const int    peer     = (myRank + 1) % 2;
    const size_t winBytes = static_cast<size_t>(kAsyncNumPuts) * kAsyncPutElems;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, winBytes));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, winBytes, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Sink for the busy wait kernel (device scratch).
    void* sink = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sink, sizeof(int)));
    auto sinkGuard = makeScopeGuard([&]() { if(sink) (void)hipFree(sink); });

    // Warm up the putSignal machinery once.
    ncclResult_t warmRes = ncclPutSignal(
        winBuf, kAsyncPutElems, ncclUint8, peer, win, /*peerWinOffset=*/0,
        kSigIdx, kCtx, kFlags, comm, stream);
    ASSERT_MPI_EQ(ncclSuccess, warmRes);
    {
        ncclWaitSignalDesc_t d{/*opCnt=*/1, /*peer=*/peer, kSigIdx, kCtx};
        ASSERT_MPI_EQ(ncclSuccess, ncclWaitSignal(1, &d, comm, stream));
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);

    const unsigned long long spinCycles =
        calibrateSpinCycles(stream, static_cast<volatile int*>(sink), kSpinMs);

    // Measurement: occupy the stream, then time a batch of putSignal enqueues.
    MPI_Barrier(MPI_COMM_WORLD);
    // NOTE: sink value and winBuf have no meaningfull values, thus should not be checked
    hipLaunchKernelGGL(hostApiSpinKernel, dim3(1), dim3(1), 0, stream,
                       spinCycles, static_cast<volatile int*>(sink));

    auto t0 = std::chrono::steady_clock::now();
    ncclResult_t putRes = ncclSuccess;
    for(int i = 0; i < kAsyncNumPuts && putRes == ncclSuccess; ++i)
    {
        size_t off = static_cast<size_t>(i) * kAsyncPutElems;
        putRes = ncclPutSignal(
            static_cast<uint8_t*>(winBuf) + off, kAsyncPutElems, ncclUint8,
            peer, win, off, kSigIdx, kCtx, kFlags, comm, stream);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double hostMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    ASSERT_MPI_EQ(ncclSuccess, putRes);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);

    const double blockThresholdMs = kSpinMs * kBlockFraction;
    const bool   async            = hostMs < blockThresholdMs;

    TEST_INFO("A1 rank %d -> peer %d: %d putSignal enqueues host-return %.3f ms "
              "(stream busy ~%.1f ms) => %s",
              myRank, peer, kAsyncNumPuts, hostMs, kSpinMs,
              async ? "async" : "BLOCKED (implicit sync)");

    ASSERT_MPI_TRUE(async);
}

// ============================================================================
// P2 — PutWithNonZeroOffset
// ============================================================================

/**
 * @test HostApiTest.PutWithNonZeroOffset
 * @brief PUT with peerWinOffset = kOneMB/2.
 *
 * Same as P1 but the destination window offset is placed at the midpoint of
 * the window.  Rank 1 verifies only the offset region.
 */
TEST_F(HostApiTest, PutWithNonZeroOffset)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int       myRank = rank();
    ncclComm_t      comm   = getActiveCommunicator();
    hipStream_t     stream = getActiveStream();

    // Window layout: [kSendOffset..kTransferSize) = send region,
    //                [kRecvOffset..kRecvOffset+kTransferSize) = recv region.
    // The PUT targets kRecvOffset in rank 1's window.
    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Zero the recv region on rank 1 so stale bytes are detectable.
    if(myRank == 1)
        FillSentinel(static_cast<uint8_t*>(winBuf) + kRecvOffset, kTransferSize, 0);

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
        FillBuf(srcBuf, kTransferSize, /*senderRank=*/0);
        putRes = ncclPutSignal(
            srcBuf, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{1, 0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    const uint8_t* recvBuf = static_cast<const uint8_t*>(winBuf) + kRecvOffset;
    bool ok = (myRank != 1) || VerifyBuf(recvBuf, kTransferSize, /*senderRank=*/0);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("P2 rank %d: PutWithNonZeroOffset passed.", myRank);
}

// ============================================================================
// P3 — PutMultipleDataTypes
// ============================================================================

/**
 * @test HostApiTest.PutMultipleDataTypes
 * @brief PUT 256 elements of float32, int32, and float16 and verify raw bytes.
 *
 * The test uses ncclPutSignal with the correct element type.  Verification
 * is done via FillBuf / VerifyBuf on the raw bytes of each element array.
 */
TEST_F(HostApiTest, PutMultipleDataTypes)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int      myRank = rank();
    ncclComm_t     comm   = getActiveCommunicator();
    hipStream_t    stream = getActiveStream();
    const size_t   kElem  = 256;

    // Describe the three types: {ncclDataType, element_size, recv offset in window}
    // All recv offsets are placed in the upper half of the window (>= kRecvOffset).
    struct TypeDesc { ncclDataType_t type; size_t elemSz; size_t recvOff; };
    const TypeDesc types[] = {
        { ncclFloat32, sizeof(float),    kRecvOffset + 0          },
        { ncclInt32,   sizeof(int32_t),  kRecvOffset + 64  * 1024 },
        { ncclFloat16, sizeof(uint16_t), kRecvOffset + 128 * 1024 },
    };
    const int nTypes = static_cast<int>(sizeof(types) / sizeof(types[0]));

    // Window: lower half = send region, upper half = recv regions for all types.
    // Ensure the window is large enough for all recv regions.
    const size_t maxRecvEnd = types[nTypes - 1].recvOff
                              + kElem * types[nTypes - 1].elemSz;
    const size_t kWinSize = maxRecvEnd;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // For each type: fill → PUT (rank 0) / WaitSignal (rank 1) → sync → verify.
    for(int t = 0; t < nTypes; ++t)
    {
        const size_t byteCount = kElem * types[t].elemSz;

        ncclResult_t putRes = ncclSuccess;
        if(myRank == 0)
        {
            void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
            FillBuf(srcBuf, byteCount, /*senderRank=*/0);
            putRes = ncclPutSignal(
                srcBuf, kElem, types[t].type,
                /*peer=*/1, win, types[t].recvOff,
                kSigIdx, kCtx, kFlags, comm, stream);
        }
        ASSERT_MPI_EQ(ncclSuccess, putRes);

        ncclResult_t waitRes = ncclSuccess;
        if(myRank == 1)
        {
            ncclWaitSignalDesc_t desc{1, 0, kSigIdx, kCtx};
            waitRes = ncclWaitSignal(1, &desc, comm, stream);
        }
        ASSERT_MPI_EQ(ncclSuccess, waitRes);

        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        // ASSERT_MPI_TRUE must be called by all ranks.
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        bool ok = (myRank != 1) || VerifyBuf(base + types[t].recvOff, byteCount, /*senderRank=*/0);
        ASSERT_MPI_TRUE(ok);

        TEST_INFO("P3 rank %d: type[%d] (elemSz=%zu) passed.", myRank, t, types[t].elemSz);
    }
}

// ============================================================================
// S1 — SignalOnlyNoData
// ============================================================================

/**
 * @test HostApiTest.SignalOnlyNoData
 * @brief ncclSignal with no data transfer; window contents must be unchanged.
 *
 * Rank 1 pre-fills its window with sentinel value 0xAB.
 * Rank 0 issues ncclSignal(peer=1, sigIdx=0, ctx=0, flags=0).
 * Rank 1 issues ncclWaitSignal(opCnt=1, peer=0).
 * After sync rank 1 verifies every byte is still 0xAB.
 */
TEST_F(HostApiTest, SignalOnlyNoData)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int       myRank = rank();
    ncclComm_t      comm   = getActiveCommunicator();
    hipStream_t     stream = getActiveStream();
    const uint8_t   kSentinel = 0xAB;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Rank 1: pre-fill window with sentinel before the signal.
    if(myRank == 1)
        FillSentinel(winBuf, kOneMB, kSentinel);

    // Rank 0: signal only (no data).
    ncclResult_t sigRes = ncclSuccess;
    if(myRank == 0)
        sigRes = ncclSignal(/*peer=*/1, kSigIdx, kCtx, kFlags, comm, stream);
    ASSERT_MPI_EQ(ncclSuccess, sigRes);

    // Rank 1: wait for the signal.
    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{1, 0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Rank 1: window must still be 0xAB throughout (no data was transferred).
    bool allSentinel = (myRank != 1) || AllSentinel(winBuf, kOneMB, kSentinel);
    ASSERT_MPI_TRUE(allSentinel);

    TEST_INFO("S1 rank %d: SignalOnlyNoData passed.", myRank);
}

// ============================================================================
// WS2 — WaitSignalFenceSemantics
// ============================================================================

/**
 * @test HostApiTest.WaitSignalFenceSemantics
 * @brief Three consecutive PUTs to different window offsets; WaitSignal(opCnt=3).
 *
 * Rank 0 issues three ncclPutSignal calls to rank 1's window at offsets
 * [0, kTransferSize, 2*kTransferSize], each with a different pattern
 * (senderRank encoded as 10, 20, 30 to distinguish regions).
 * Rank 1 issues ncclWaitSignal with opCnt=3.
 * After sync rank 1 verifies all three regions.
 *
 * Note: VerifyBuf uses seed as the pattern index.  We pass synthetic seed
 * values (10, 20, 30) to distinguish the three regions.
 */
TEST_F(HostApiTest, WaitSignalFenceSemantics)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank    = rank();
    ncclComm_t   comm      = getActiveCommunicator();
    hipStream_t  stream    = getActiveStream();
    const int    kNumPuts  = 3;
    // Window layout (rank 0): [kSendOffset .. kSendOffset+kTransferSize) is the
    // send region (reused for each PUT); recv region not used by rank 0.
    // Window layout (rank 1): [0 .. kNumPuts*kTransferSize) is the receive area.
    // We need kSendOffset + kTransferSize <= total, and kNumPuts*kTransferSize
    // for the receive side.  Use kNumPuts+1 slots so rank 0's send region is
    // beyond the receive area.
    const size_t kWinSize  = (kNumPuts + 1) * kTransferSize;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Synthetic seed values — must match fill and verify on each side.
    const int seeds[kNumPuts] = {10, 20, 30};
    // Rank 0 carves its send buffer from the last slot of its own window.
    const size_t kSendSlot = static_cast<size_t>(kNumPuts) * kTransferSize;

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        uint8_t* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
        for(int i = 0; i < kNumPuts && putRes == ncclSuccess; ++i)
        {
            FillBuf(sendRegion, kTransferSize, seeds[i]);
            size_t peerOff = static_cast<size_t>(i) * kTransferSize;
            putRes = ncclPutSignal(
                sendRegion, kTransferSize, ncclUint8,
                /*peer=*/1, win, peerOff,
                kSigIdx, kCtx, kFlags, comm, stream);
        }
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{kNumPuts, 0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool allOk = true;
    if(myRank == 1)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        for(int i = 0; i < kNumPuts; ++i)
        {
            size_t off = static_cast<size_t>(i) * kTransferSize;
            if(!VerifyBuf(base + off, kTransferSize, seeds[i]))
            {
                allOk = false;
                break;
            }
        }
    }
    ASSERT_MPI_TRUE(allOk);

    TEST_INFO("WS2 rank %d: WaitSignalFenceSemantics passed.", myRank);
}

// ============================================================================
// O1 — DataVisibilityAfterSync
// ============================================================================

/**
 * @test HostApiTest.DataVisibilityAfterSync
 * @brief Explicit host read of fine-grain window memory after stream sync.
 *
 * Mirrors P1 but after hipStreamSynchronize the receiver copies the
 * fine-grain window pointer into a std::vector<uint8_t> on the host
 * VerifyBuf copies device→host via hipMemcpy into a staging buffer and checks
 * bytes there.
 */
TEST_F(HostApiTest, DataVisibilityAfterSync)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Rank 0 uses its own registered window as the source buffer.
    // Layout: [kSendOffset, kSendOffset+kTransferSize) = send region (rank 0)
    //         [kRecvOffset, kRecvOffset+kTransferSize) = recv region (rank 1)
    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendOffset;
        FillBuf(sendRegion, kTransferSize, 0);
        putRes = ncclPutSignal(sendRegion, kTransferSize, ncclUint8,
                               1, win, kRecvOffset, kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{1, 0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = (myRank != 1) ||
              VerifyBuf(static_cast<const uint8_t*>(winBuf) + kRecvOffset, kTransferSize, /*seed=*/0);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("O1 rank %d: DataVisibilityAfterSync passed.", myRank);
}

// ============================================================================
// E1 — PutSignalNullLocalbuff
// ============================================================================

/**
 * @test HostApiTest.PutSignalNullLocalbuff
 * @brief ncclPutSignal with null localbuf must return an error.
 *
 * Only rank 0 calls the API (non-collective immediate check).  Rank 1 does
 * nothing to avoid deadlock.  If argcheck is not implemented the test skips.
 */
TEST_F(HostApiTest, PutSignalNullLocalbuff)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    // Both ranks must register a window (collective).
    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());

    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t res = ncclInvalidArgument;
    if(myRank == 0)
    {
        // Pass nullptr as localbuf.
        res = ncclPutSignal(
            /*localbuff=*/nullptr, /*count=*/1, ncclFloat32,
            /*peer=*/1, win, /*peerWinOffset=*/0,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_NE(ncclSuccess, res);
    TEST_INFO("E1 rank %d: PutSignalNullLocalbuff done.", myRank);
}

// ============================================================================
// E2 — PutSignalNullWindow
// ============================================================================

/**
 * @test HostApiTest.PutSignalNullWindow
 * @brief ncclPutSignal with null peerWin must return an error.
 *
 * Non-collective: only rank 0 calls the API.
 */
TEST_F(HostApiTest, PutSignalNullWindow)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    // Allocate a valid source buffer on rank 0.
    void* srcBuf = nullptr;
    if(myRank == 0)
    {
        ASSERT_EQ(ncclSuccess, allocFineGrainBuffer(&srcBuf, kOneMB));
    }
    auto srcBufGuard = makeScopeGuard([&]() { if(srcBuf) freeFineGrainBuffer(srcBuf); });
    
    ncclResult_t res = ncclInvalidArgument;
    if(myRank == 0)
    {
        res = ncclPutSignal(
            srcBuf, /*count=*/1, ncclFloat32,
            /*peer=*/1, /*peerWin=*/nullptr, /*peerWinOffset=*/0,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_NE(ncclSuccess, res);
    

    TEST_INFO("E2 rank %d: PutSignalNullWindow done.", myRank);
}

// ============================================================================
// E3 — PutSignalOffsetOutOfBounds
// ============================================================================

/**
 * @test HostApiTest.PutSignalOffsetOutOfBounds
 * @brief ncclPutSignal with peerWinOffset == kOneMB (past end) must error.
 *
 * Both ranks register a 1 MiB window.  Rank 0 attempts a PUT at offset
 * equal to the window size (one byte past the end).
 */
TEST_F(HostApiTest, PutSignalOffsetOutOfBounds)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t res = ncclInvalidArgument;
    if(myRank == 0)
    {
        // peerWinOffset = kOneMB means the first byte of the PUT is exactly at
        // the end of the window — out of bounds.
        void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
        res = ncclPutSignal(
            srcBuf, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/kOneMB,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_NE(ncclSuccess, res);

    TEST_INFO("E3 rank %d: PutSignalOffsetOutOfBounds done.", myRank);
}

// ============================================================================
// E4 — PutSignalInvalidSigIdx
// ============================================================================

/**
 * @test HostApiTest.PutSignalInvalidSigIdx
 * @brief ncclPutSignal with sigIdx=1 on the default communicator (numRmaSig=1)
 *        should error. sigIdx is no longer hard-wired to 0; it must fall in
 *        [0, numRmaSig).
 *
 * Non-collective: only rank 0 calls the API.
 */
TEST_F(HostApiTest, PutSignalInvalidSigIdx)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t res = ncclInvalidArgument;
    if(myRank == 0)
    {
        void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
        res = ncclPutSignal(
            srcBuf, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/0,
            /*sigIdx=*/1, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_NE(ncclSuccess, res);
    TEST_INFO("E4 rank %d: PutSignalInvalidSigIdx done.", myRank);
}

// ============================================================================
// MS1 — PutSignalMultiSigIdx
// ============================================================================

/**
 * @test HostApiMultiSigTest.PutSignalMultiSigIdx
 * @brief numRmaSig=2 survives ncclCommInitRankConfig unclamped, and sigIdx=1 is accepted.
 *
 * Rank 0 issues two puts to distinct window offsets, one with sigIdx 0 and one
 * with sigIdx 1. Rank 1 waits on each descriptor, then verifies both payloads.
 * The proxy accumulates one host counter per signal slot, so a shared counter
 * reaching 2 would also satisfy both opCnt=1 waits. This does not prove the
 * two sigIdx values are independent streams.
 */
TEST_F(HostApiMultiSigTest, PutSignalMultiSigIdx)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int   myRank = rank();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    constexpr size_t kWin = 4 * kTransferSize;
    constexpr size_t kSend0 = 0;
    constexpr size_t kSend1 = kTransferSize;
    constexpr size_t kRecv0 = 2 * kTransferSize;
    constexpr size_t kRecv1 = 3 * kTransferSize;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWin));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWin, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* src0 = static_cast<uint8_t*>(winBuf) + kSend0;
        void* src1 = static_cast<uint8_t*>(winBuf) + kSend1;
        FillBuf(src0, kTransferSize, /*senderRank=*/0);
        FillBuf(src1, kTransferSize, /*senderRank=*/1);
        putRes = ncclPutSignal(src0, kTransferSize, ncclUint8,
                               /*peer=*/1, win, /*peerWinOffset=*/kRecv0,
                               /*sigIdx=*/0, kCtx, kFlags, comm, stream);
        if(putRes == ncclSuccess)
        {
            putRes = ncclPutSignal(src1, kTransferSize, ncclUint8,
                                   /*peer=*/1, win, /*peerWinOffset=*/kRecv1,
                                   /*sigIdx=*/1, kCtx, kFlags, comm, stream);
        }
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t d0{/*opCnt=*/1, /*peer=*/0, /*sigIdx=*/0, kCtx};
        ncclWaitSignalDesc_t d1{/*opCnt=*/1, /*peer=*/0, /*sigIdx=*/1, kCtx};
        waitRes = ncclWaitSignal(/*nDesc=*/1, &d0, comm, stream);
        if(waitRes == ncclSuccess)
            waitRes = ncclWaitSignal(/*nDesc=*/1, &d1, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = true;
    if(myRank == 1)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        ok = VerifyBuf(base + kRecv0, kTransferSize, /*seed=*/0) &&
             VerifyBuf(base + kRecv1, kTransferSize, /*seed=*/1);
    }
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("MS1 rank %d: PutSignalMultiSigIdx passed.", myRank);
}

// ============================================================================
// S2 — SignalCumulativeFence
// ============================================================================

/**
 * @test HostApiTest.SignalCumulativeFence
 * @brief ncclPutSignal then ncclSignal from rank 0; rank 1 waits with opCnt=2.
 *
 * Rank 0 issues one ncclPutSignal (256 bytes to rank 1's window at offset 0)
 * then one ncclSignal (no data) to rank 1, both before rank 1 waits.
 * Rank 1 waits with opCnt=2 (fence: 1 PUT + 1 SIGNAL).
 * After sync rank 1 verifies the PUT data.
 */
TEST_F(HostApiTest, SignalCumulativeFence)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();
    const size_t kSize  = 256;
    // Window large enough for both send region (rank 0) and recv region (rank 1).
    // kSendOffset=0, kRecvOffset=kTransferSize.
    const size_t kWinSize = kOneMB;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t sendRes = ncclSuccess;
    if(myRank == 0)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendOffset;
        FillBuf(sendRegion, kSize, /*senderRank=*/0);

        sendRes = ncclGroupStart();
        if(sendRes == ncclSuccess)
        {
            ncclResult_t r1 = ncclPutSignal(
                sendRegion, kSize, ncclUint8,
                /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
                kSigIdx, kCtx, kFlags, comm, stream);
            ncclResult_t r2 = ncclSignal(/*peer=*/1, kSigIdx, kCtx, kFlags, comm, stream);
            sendRes = ncclGroupEnd();
            if(sendRes == ncclSuccess) sendRes = r1;
            if(sendRes == ncclSuccess) sendRes = r2;
        }
    }
    ASSERT_MPI_EQ(ncclSuccess, sendRes);

    MPI_Barrier(MPI_COMM_WORLD);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/2, /*peer=*/0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(/*nDesc=*/1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = (myRank != 1) ||
              VerifyBuf(static_cast<uint8_t*>(winBuf) + kRecvOffset, kSize, /*senderRank=*/0);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("S2 rank %d: SignalCumulativeFence passed.", myRank);
}

// ============================================================================
// WS3 — MultipleSendersOneReceiver
// ============================================================================

/**
 * @test HostApiTest.MultipleSendersOneReceiver
 * @brief Two senders (rank 0, rank 1) put to disjoint offsets of rank 2's window.
 *
 * Rank 0 PUTs 256 bytes at offset 0; rank 1 PUTs 256 bytes at offset 4096.
 * Rank 2 issues two separate ncclWaitSignal calls (one per sender, opCnt=1 each).
 * After sync rank 2 verifies both regions.
 *
 * Window layout: [0..kSize) and [4096..4096+kSize) are receive slots for rank 2.
 * Senders carve their send buffer from offset kSendSlot in their own window.
 */
TEST_F(HostApiTest, MultipleSendersOneReceiver)
{
    if(!validateTestPrerequisites(/*min=*/3))
    {
        GTEST_SKIP() << "Need at least 3 MPI processes";
    }

    const int    myRank   = rank();
    ncclComm_t   comm     = getActiveCommunicator();
    hipStream_t  stream   = getActiveStream();
    const size_t kSize    = 256;
    // 8192 covers the two recv slots at 0 and 4096; add kSize more for the send
    // region so senders can carve from their own window beyond the recv area.
    const size_t kSendSlot = 8192;
    const size_t kWinSize  = kSendSlot + kSize;

    // All ranks register a window (collective).
    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t sendRes = ncclSuccess;
    if(myRank == 0)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
        FillBuf(sendRegion, kSize, /*senderRank=*/0);
        sendRes = ncclPutSignal(sendRegion, kSize, ncclUint8,
                                /*peer=*/2, win, /*peerWinOffset=*/0,
                                kSigIdx, kCtx, kFlags, comm, stream);
    }
    else if(myRank == 1)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
        FillBuf(sendRegion, kSize, /*senderRank=*/1);
        sendRes = ncclPutSignal(sendRegion, kSize, ncclUint8,
                                /*peer=*/2, win, /*peerWinOffset=*/4096,
                                kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, sendRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 2)
    {
        ncclWaitSignalDesc_t d0{/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &d0, comm, stream);
        if(waitRes == ncclSuccess)
        {
            ncclWaitSignalDesc_t d1{/*opCnt=*/1, /*peer=*/1, kSigIdx, kCtx};
            waitRes = ncclWaitSignal(1, &d1, comm, stream);
        }
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool allOk = true;
    if(myRank == 2)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        allOk = VerifyBuf(base + 0,    kSize, /*senderRank=*/0) &&
                VerifyBuf(base + 4096, kSize, /*senderRank=*/1);
    }
    ASSERT_MPI_TRUE(allOk);

    TEST_INFO("WS3 rank %d: MultipleSendersOneReceiver passed.", myRank);
}

// ============================================================================
// WS4 — WaitSignalMultipleDescriptors
// ============================================================================

/**
 * @test HostApiTest.WaitSignalMultipleDescriptors
 * @brief ncclWaitSignal called once with an array of 2 descriptors (nDesc=2).
 *
 * Same topology as WS3 (ranks 0 and 1 → rank 2) but rank 2 passes both
 * descriptors in a single ncclWaitSignal(comm, 2, descs, stream) call.
 *
 * Window layout matches WS3: recv slots at 0 and 4096; send region at kSendSlot.
 */
TEST_F(HostApiTest, WaitSignalMultipleDescriptors)
{
    if(!validateTestPrerequisites(/*min=*/3))
    {
        GTEST_SKIP() << "Need at least 3 MPI processes";
    }

    const int    myRank   = rank();
    ncclComm_t   comm     = getActiveCommunicator();
    hipStream_t  stream   = getActiveStream();
    const size_t kSize    = 256;
    const size_t kSendSlot = 8192;
    const size_t kWinSize  = kSendSlot + kSize;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t sendRes = ncclSuccess;
    if(myRank == 0)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
        FillBuf(sendRegion, kSize, /*senderRank=*/0);
        sendRes = ncclPutSignal(sendRegion, kSize, ncclUint8,
                                /*peer=*/2, win, /*peerWinOffset=*/0,
                                kSigIdx, kCtx, kFlags, comm, stream);
    }
    else if(myRank == 1)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
        FillBuf(sendRegion, kSize, /*senderRank=*/1);
        sendRes = ncclPutSignal(sendRegion, kSize, ncclUint8,
                                /*peer=*/2, win, /*peerWinOffset=*/4096,
                                kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, sendRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 2)
    {
        // Both descriptors in one call.
        ncclWaitSignalDesc_t descs[2];
        descs[0] = {/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        descs[1] = {/*opCnt=*/1, /*peer=*/1, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(/*nDesc=*/2, &descs[0], comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool allOk = true;
    if(myRank == 2)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        allOk = VerifyBuf(base + 0,    kSize, /*senderRank=*/0) &&
                VerifyBuf(base + 4096, kSize, /*senderRank=*/1);
    }
    ASSERT_MPI_TRUE(allOk);

    TEST_INFO("WS4 rank %d: WaitSignalMultipleDescriptors passed.", myRank);
}

// ============================================================================
// P4 — LargePut
// ============================================================================

/**
 * @test HostApiTest.LargePut
 * @brief PUT 256 MiB from rank 0 to rank 1's window; spot-check first and last 64 bytes.
 *
 * We use 256 MiB rather than the full 1 GiB to avoid OOM on hardware with
 * limited fine-grain / pinned memory capacity while still exercising a
 * large-transfer code path.
 */
TEST_F(HostApiTest, LargePut)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank  = rank();
    ncclComm_t   comm    = getActiveCommunicator();
    hipStream_t  stream  = getActiveStream();

    // 256 MiB — large but avoids OOM on most ROCm systems.
    const size_t kLargeSize = 256ULL * 1024 * 1024;
    const uint8_t kByte     = 0xAB;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kLargeSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kLargeSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        FillSentinel(winBuf, kLargeSize, kByte);
        putRes = ncclPutSignal(winBuf, kLargeSize, ncclUint8,
                               /*peer=*/1, win, /*peerWinOffset=*/0,
                               kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = (myRank != 1) || AllSentinel(winBuf, kLargeSize, kByte);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("P4 rank %d: LargePut passed.", myRank);
}

// ============================================================================
// P5 — AllToAllPut
// ============================================================================

/**
 * @test HostApiTest.AllToAllPut
 * @brief Each rank i PUTs to rank (i+1)%N and waits for rank (i-1+N)%N.
 *
 * All ranks register 4096-byte windows.  Each rank fills 256 bytes with its
 * own rank pattern, PUTs to the next rank (offset 0), then waits for the
 * previous rank's signal.  After sync each rank verifies the received data.
 */
TEST_F(HostApiTest, AllToAllPut)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank   = rank();
    const int    nRanks_  = nRanks();
    ncclComm_t   comm     = getActiveCommunicator();
    hipStream_t  stream   = getActiveStream();
    const size_t kSize    = 256;
    // Window layout: [0..kSize) = recv slot; [kSize..2*kSize) = send region.
    // Both fit within 4096, so kWinSize=4096 is fine.
    const size_t kRecvSlot = 0;
    const size_t kSendSlot = kSize;
    const size_t kWinSize  = 4096;

    const int sendTo   = (myRank + 1)           % nRanks_;
    const int recvFrom = (myRank + nRanks_ - 1) % nRanks_;

    // All ranks register a window.
    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Carve the send buffer from this rank's own registered window.
    void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
    FillBuf(sendRegion, kSize, myRank);

    // Batch PUT + WAIT in a group.
    ASSERT_MPI_EQ(ncclSuccess, ncclGroupStart());
    ncclResult_t rPut = ncclPutSignal(
        sendRegion, kSize, ncclUint8,
        sendTo, win, /*peerWinOffset=*/kRecvSlot,
        kSigIdx, kCtx, kFlags, comm, stream);
    ncclWaitSignalDesc_t desc{/*opCnt=*/1, recvFrom, kSigIdx, kCtx};
    ncclResult_t rWait = ncclWaitSignal(1, &desc, comm, stream);
    ASSERT_MPI_EQ(ncclSuccess, ncclGroupEnd());
    ASSERT_MPI_EQ(ncclSuccess, rPut);
    ASSERT_MPI_EQ(ncclSuccess, rWait);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Verify: we should have received recvFrom's pattern at kRecvSlot.
    bool ok = VerifyBuf(static_cast<uint8_t*>(winBuf) + kRecvSlot, kSize, recvFrom);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("P5 rank %d: AllToAllPut passed (recv from rank %d).", myRank, recvFrom);
}

// ============================================================================
// P7 — DenseAllToAllPutSignal
// ============================================================================

namespace
{
constexpr int     kA2aPutsPerPeer  = 2;
constexpr size_t  kA2aGuard        = 4096;
constexpr uint8_t kA2aSentinel     = 0xA5;
constexpr size_t  kA2aUniformBytes = 4u << 20;
// Around the default NCCL_CE_CHUNK_SIZE (8 MiB), none a multiple of it.
constexpr size_t  kA2aUnevenBytes[] = {(3u << 20) + 4096, (9u << 20) + 12288, (12u << 20) + 262144};
constexpr size_t  kA2aSlot          = 13u << 20;

constexpr bool a2aPutFitsSlot(size_t bytes)
{
    return bytes % sizeof(uint64_t) == 0 && bytes + kA2aGuard <= kA2aSlot;
}

constexpr bool a2aAllPutsFitSlot()
{
    for(size_t bytes : kA2aUnevenBytes)
        if(!a2aPutFitsSlot(bytes)) return false;
    return a2aPutFitsSlot(kA2aUniformBytes);
}
static_assert(a2aAllPutsFitSlot(), "every put must be whole 64-bit words and fit its slot with the guard");

size_t a2aPutBytes(bool uneven, int src, int dst, int k)
{
    return uneven ? kA2aUnevenBytes[(src + dst + k) % std::size(kA2aUnevenBytes)] : kA2aUniformBytes;
}

// The first nRanks * kA2aPutsPerPeer slots hold what this rank sends, the rest what it receives.
size_t a2aSendOffset(int dst, int k)
{
    return kA2aSlot * (dst * kA2aPutsPerPeer + k);
}

size_t a2aRecvOffset(int nRanks, int src, int k)
{
    return kA2aSlot * ((nRanks + src) * kA2aPutsPerPeer + k);
}

// Word i of put k from src to dst; no two words of the test are equal, so a
// chunk that lands at the wrong offset or at the wrong peer changes the data.
uint64_t a2aWord(int nRanks, int src, int dst, int k, size_t i)
{
    const uint64_t op = (static_cast<uint64_t>(src) * nRanks + dst) * kA2aPutsPerPeer + k;
    return op << 32 | i;
}

bool a2aFill(void* buf, size_t bytes, int nRanks, int src, int dst, int k)
{
    std::vector<uint64_t> words(bytes / sizeof(uint64_t));
    for(size_t i = 0; i < words.size(); ++i)
        words[i] = a2aWord(nRanks, src, dst, k, i);
    return hipMemcpy(buf, words.data(), bytes, hipMemcpyHostToDevice) == hipSuccess;
}

bool a2aVerify(const void* buf, size_t bytes, int nRanks, int src, int dst, int k)
{
    std::vector<uint64_t> words(bytes / sizeof(uint64_t));
    if(hipMemcpy(words.data(), buf, bytes, hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    for(size_t i = 0; i < words.size(); ++i)
    {
        if(words[i] != a2aWord(nRanks, src, dst, k, i))
        {
            fprintf(stderr, "a2aVerify: put %d from rank %d to rank %d, word %zu: expected %#llx got %#llx\n",
                    k, src, dst, i, static_cast<unsigned long long>(a2aWord(nRanks, src, dst, k, i)),
                    static_cast<unsigned long long>(words[i]));
            return false;
        }
    }
    return true;
}
} // namespace

/**
 * @test HostApiTest.DenseAllToAllPutSignal
 * @brief Every rank puts twice to every other rank in one group, then waits for
 *        all of them (AICOMRCCL-1964). P5 covers the ring-neighbour case; this
 *        is the dense N-to-N one.
 *
 * Runs once with uniform sizes and once with uneven sizes around the copy-engine
 * chunk size; with 3+ ranks on one node the uneven profile is what makes the
 * copy engine split its batches into chunks. Each put lands in its own slot with
 * its own pattern, and the rest of the slot after it must stay untouched.
 *
 * A signal that overtook its data is caught only if the copy is still in flight
 * when the receiver reads the slot back, so that ordering is checked
 * probabilistically.
 */
TEST_F(HostApiTest, DenseAllToAllPutSignal)
{
    if(!validateTestPrerequisites(/*min=*/2, kNoProcessLimit, kNoPowerOfTwoRequired,
                                  /*min_nodes=*/1, kRequireSingleNode))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes on a single node";
    }

    const int    myRank  = rank();
    const int    nRanks_ = nRanks();
    ncclComm_t   comm    = getActiveCommunicator();
    hipStream_t  stream  = getActiveStream();
    const size_t winSize = kA2aSlot * 2 * nRanks_ * kA2aPutsPerPeer;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, winSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, winSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    uint8_t* base = static_cast<uint8_t*>(winBuf);

    std::vector<ncclWaitSignalDesc_t> descs;
    for(int peer = 0; peer < nRanks_; ++peer)
    {
        if(peer != myRank)
            descs.push_back({/*opCnt=*/kA2aPutsPerPeer, peer, kSigIdx, kCtx});
    }

    for(bool uneven : {false, true})
    {
        SCOPED_TRACE(uneven ? "uneven sizes" : "uniform sizes");
        FillSentinel(base, winSize, kA2aSentinel);
        bool filled = true;
        for(int peer = 0; peer < nRanks_ && filled; ++peer)
        {
            if(peer == myRank) continue;
            for(int k = 0; k < kA2aPutsPerPeer && filled; ++k)
                filled = a2aFill(base + a2aSendOffset(peer, k), a2aPutBytes(uneven, myRank, peer, k), nRanks_, myRank, peer, k);
        }
        ASSERT_MPI_TRUE(filled);
        ASSERT_MPI_EQ(hipSuccess, hipDeviceSynchronize());
        ASSERT_MPI_SUCCESS(MPI_Barrier(MPI_COMM_WORLD));

        ncclResult_t putRes = ncclGroupStart();
        for(int peer = 0; peer < nRanks_ && putRes == ncclSuccess; ++peer)
        {
            if(peer == myRank) continue;
            for(int k = 0; k < kA2aPutsPerPeer && putRes == ncclSuccess; ++k)
            {
                putRes = ncclPutSignal(base + a2aSendOffset(peer, k), a2aPutBytes(uneven, myRank, peer, k), ncclUint8,
                                       peer, win, a2aRecvOffset(nRanks_, myRank, k),
                                       kSigIdx, kCtx, kFlags, comm, stream);
            }
        }
        ncclResult_t endRes = ncclGroupEnd();
        if(putRes == ncclSuccess) putRes = endRes;
        ASSERT_MPI_EQ(ncclSuccess, putRes);

        ncclResult_t waitRes = ncclWaitSignal(static_cast<int>(descs.size()), descs.data(), comm, stream);
        ASSERT_MPI_EQ(ncclSuccess, waitRes);
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        bool ok = true;
        for(int src = 0; src < nRanks_ && ok; ++src)
        {
            for(int k = 0; k < kA2aPutsPerPeer && ok; ++k)
            {
                const uint8_t* slot = base + a2aRecvOffset(nRanks_, src, k);
                if(src == myRank)
                {
                    // No put targets this rank's own receive slots.
                    ok = AllSentinel(slot, kA2aSlot, kA2aSentinel);
                    continue;
                }
                const size_t bytes = a2aPutBytes(uneven, src, myRank, k);
                ok = a2aVerify(slot, bytes, nRanks_, src, myRank, k) &&
                     AllSentinel(slot + bytes, kA2aSlot - bytes, kA2aSentinel);
            }
        }
        ASSERT_MPI_TRUE(ok);

        TEST_INFO("P7 rank %d: DenseAllToAllPutSignal passed (%s sizes).", myRank, uneven ? "uneven" : "uniform");
    }
}

// ============================================================================
// O2 — SignalImpliesPriorPutsDelivered
// ============================================================================

/**
 * @test HostApiTest.SignalImpliesPriorPutsDelivered
 * @brief Two ncclPutSignal calls from rank 0; rank 1 waits with opCnt=2.
 *
 * Each ncclPutSignal implicitly delivers a signal.  Two calls = opCnt 2.
 * Rank 1 verifies both data regions after sync.
 */
TEST_F(HostApiTest, SignalImpliesPriorPutsDelivered)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank  = rank();
    ncclComm_t   comm    = getActiveCommunicator();
    hipStream_t  stream  = getActiveStream();
    const size_t kSize   = 256;
    const size_t kWinSize = kOneMB;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    // Rank 0 carves two send regions from its own registered window.
    // Layout: [kSendOffset .. kSendOffset+kSize) = src0
    //         [kSendOffset+kSize .. kSendOffset+2*kSize) = src1
    // Rank 1 receives at kRecvOffset and kRecvOffset+512.
    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* src0 = static_cast<uint8_t*>(winBuf) + kSendOffset;
        void* src1 = static_cast<uint8_t*>(winBuf) + kSendOffset + kSize;
        FillBuf(src0, kSize, /*senderRank=*/0);
        FillBuf(src1, kSize, /*senderRank=*/10);
        putRes = ncclPutSignal(src0, kSize, ncclUint8,
                               /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
                               kSigIdx, kCtx, kFlags, comm, stream);
        if(putRes == ncclSuccess)
            putRes = ncclPutSignal(src1, kSize, ncclUint8,
                                   /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset + 512,
                                   kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/2, /*peer=*/0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool allOk = true;
    if(myRank == 1)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        allOk = VerifyBuf(base + kRecvOffset,       kSize, /*senderRank=*/0) &&
                VerifyBuf(base + kRecvOffset + 512, kSize, /*senderRank=*/10);
    }
    ASSERT_MPI_TRUE(allOk);

    TEST_INFO("O2 rank %d: SignalImpliesPriorPutsDelivered passed.", myRank);
}

// ============================================================================
// E5 — PutSignalInvalidCtx
// ============================================================================

/**
 * @test HostApiTest.PutSignalInvalidCtx
 * @brief ncclPutSignal with ctx=1 on the default communicator (numRmaCtx=1)
 *        should error. ctx is no longer hard-wired to 0; it must fall in
 *        [0, numRmaCtx).
 *
 * Non-collective: only rank 0 calls the API.
 */
TEST_F(HostApiTest, PutSignalInvalidCtx)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t res = ncclInvalidArgument;
    if(myRank == 0)
    {
        void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
        res = ncclPutSignal(
            srcBuf, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/0,
            kSigIdx, /*ctx=*/1, kFlags, comm, stream);
    }
    ASSERT_MPI_NE(ncclSuccess, res);
    TEST_INFO("E5 rank %d: PutSignalInvalidCtx done.", myRank);
}

// ============================================================================
// E8 — PutSignalCountOverflow
// ============================================================================

/**
 * @test HostApiTest.PutSignalCountOverflow
 * @brief ncclPutSignal whose byte size, or its rounding up to whole chunks,
 *        overflows size_t must return ncclInvalidArgument (ROCM-37647).
 *
 * Non-collective: only rank 0 calls the API.
 */
TEST_F(HostApiTest, PutSignalCountOverflow)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    constexpr size_t kLargestUnwrappedCount = SIZE_MAX / sizeof(uint64_t);
    for(size_t count : {kLargestUnwrappedCount, kLargestUnwrappedCount + 1})
    {
        ncclResult_t res = ncclInvalidArgument;
        if(myRank == 0)
        {
            res = ncclPutSignal(
                winBuf, count, ncclUint64,
                /*peer=*/1, win, /*peerWinOffset=*/0,
                kSigIdx, kCtx, kFlags, comm, stream);
        }
        ASSERT_MPI_EQ(ncclInvalidArgument, res);
    }
    TEST_INFO("E8 rank %d: PutSignalCountOverflow done.", myRank);
}

// ============================================================================
// MC1 — PutSignalMultiCtx
// ============================================================================

/**
 * @test HostApiMultiCtxTest.PutSignalMultiCtx
 * @brief Stripe two puts across ctx 0 and ctx 1 on numRmaCtx=2.
 *
 * Rank 0 issues one put per context to distinct window offsets. Rank 1 waits
 * once with nDesc=2 (ctx 0 and ctx 1) so the enqueue grouping loop emits one
 * task per distinct descriptor ctx, then verifies both payloads.
 */
TEST_F(HostApiMultiCtxTest, PutSignalMultiCtx)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int   myRank = rank();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    constexpr size_t kWin = 4 * kTransferSize;
    constexpr size_t kSend0 = 0;
    constexpr size_t kSend1 = kTransferSize;
    constexpr size_t kRecv0 = 2 * kTransferSize;
    constexpr size_t kRecv1 = 3 * kTransferSize;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWin));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWin, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* src0 = static_cast<uint8_t*>(winBuf) + kSend0;
        void* src1 = static_cast<uint8_t*>(winBuf) + kSend1;
        FillBuf(src0, kTransferSize, /*senderRank=*/0);
        FillBuf(src1, kTransferSize, /*senderRank=*/2);
        putRes = ncclPutSignal(src0, kTransferSize, ncclUint8,
                               /*peer=*/1, win, /*peerWinOffset=*/kRecv0,
                               kSigIdx, /*ctx=*/0, kFlags, comm, stream);
        if(putRes == ncclSuccess)
        {
            putRes = ncclPutSignal(src1, kTransferSize, ncclUint8,
                                   /*peer=*/1, win, /*peerWinOffset=*/kRecv1,
                                   kSigIdx, /*ctx=*/1, kFlags, comm, stream);
        }
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t descs[2] = {
            {/*opCnt=*/1, /*peer=*/0, kSigIdx, /*ctx=*/0},
            {/*opCnt=*/1, /*peer=*/0, kSigIdx, /*ctx=*/1},
        };
        waitRes = ncclWaitSignal(/*nDesc=*/2, descs, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = true;
    if(myRank == 1)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        ok = VerifyBuf(base + kRecv0, kTransferSize, /*seed=*/0) &&
             VerifyBuf(base + kRecv1, kTransferSize, /*seed=*/2);
    }
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("MC1 rank %d: PutSignalMultiCtx passed.", myRank);
}

// ============================================================================
// E6 — WaitSignalNullDescs
// ============================================================================

/**
 * @test HostApiTest.WaitSignalNullDescs
 * @brief ncclWaitSignal(nDesc=1, nullptr, ...) must return ncclInvalidArgument.
 *
 * Each rank calls independently (non-collective).  Skip if not validated.
 */
TEST_F(HostApiTest, WaitSignalNullDescs)
{
    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    ncclResult_t res = ncclWaitSignal(/*nDesc=*/1, /*signalDescs=*/nullptr, comm, stream);

    EXPECT_EQ(ncclInvalidArgument, res)
        << "E6: expected ncclInvalidArgument for null descs with nDesc=1";

    TEST_INFO("E6 rank %d: WaitSignalNullDescs done.", myRank);
}

// ============================================================================
// E7 — WaitSignalZeroDesc
// ============================================================================

/**
 * @test HostApiTest.WaitSignalZeroDesc
 * @brief ncclWaitSignal(nDesc=0, nullptr, ...) — zero descriptors is a no-op.
 *
 * Expect ncclSuccess (or ncclInvalidArgument — both are acceptable).
 * No stream sync or data transfer involved.
 */
TEST_F(HostApiTest, WaitSignalZeroDesc)
{
    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    ncclResult_t res = ncclWaitSignal(/*nDesc=*/0, /*signalDescs=*/nullptr, comm, stream);
    EXPECT_TRUE(res == ncclSuccess || res == ncclInvalidArgument)
        << "E7: expected ncclSuccess or ncclInvalidArgument for nDesc=0, got "
        << static_cast<int>(res);

    TEST_INFO("E7 rank %d: WaitSignalZeroDesc done (result=%d).", myRank, static_cast<int>(res));
}

// ============================================================================
// M1 — TwoCommunicatorsIndependentWindows
// ============================================================================

/**
 * @test HostApiTest.TwoCommunicatorsIndependentWindows
 * @brief Two independent communicators each own a window; PUTs on each must not interfere.
 *
 * The fixture's SetUp creates communicator 1.  This test creates communicator 2
 * manually.  Each communicator registers its own buffer/window, rank 0 PUTs to
 * rank 1 through each independently (different seeds), rank 1 waits and verifies
 * both receive regions.
 */
TEST_F(HostApiTest, TwoCommunicatorsIndependentWindows)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank  = rank();
    ncclComm_t   comm1   = getActiveCommunicator();
    hipStream_t  stream1 = getActiveStream();

    // ---- Create a second communicator manually ----
    ncclUniqueId id2{};
    if(myRank == 0)
    {
        ASSERT_EQ(ncclSuccess, ncclGetUniqueId(&id2));
    }
    MPI_Bcast(&id2, sizeof(id2), MPI_BYTE, 0, MPI_COMM_WORLD);

    ncclComm_t comm2 = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommInitRank(&comm2, nRanks(), id2, myRank));
    auto comm2Guard = makeScopeGuard([&]() { if(comm2) ncclCommDestroy(comm2); });

    hipStream_t stream2 = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipStreamCreate(&stream2));
    auto stream2Guard = makeScopeGuard([&]() { if(stream2) hipStreamDestroy(stream2); });

    // ---- Comm 1: buffer, window, PUT ----
    void* buf1 = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&buf1, kOneMB));
    auto buf1Guard = makeScopeGuard([&]() { freeFineGrainBuffer(buf1); });

    ncclWindow_t win1 = nullptr;
    NcclWindowGuard wg1(comm1, buf1, kOneMB, &win1, winMode());
    ASSERT_MPI_NE(win1, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg1.initResult());

    // ---- Comm 2: buffer, window, PUT ----
    void* buf2 = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&buf2, kOneMB));
    auto buf2Guard = makeScopeGuard([&]() { freeFineGrainBuffer(buf2); });

    ncclWindow_t win2 = nullptr;
    NcclWindowGuard wg2(comm2, buf2, kOneMB, &win2, winMode());
    ASSERT_MPI_NE(win2, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg2.initResult());

    const int kSeed1 = 42;
    const int kSeed2 = 99;

    // Rank 0: PUT through comm1 and comm2
    ncclResult_t put1Res = ncclSuccess;
    ncclResult_t put2Res = ncclSuccess;
    if(myRank == 0)
    {
        void* src1 = static_cast<uint8_t*>(buf1) + kSendOffset;
        FillBuf(src1, kTransferSize, kSeed1);
        put1Res = ncclPutSignal(src1, kTransferSize, ncclUint8,
                                /*peer=*/1, win1, kRecvOffset,
                                kSigIdx, kCtx, kFlags, comm1, stream1);

        void* src2 = static_cast<uint8_t*>(buf2) + kSendOffset;
        FillBuf(src2, kTransferSize, kSeed2);
        put2Res = ncclPutSignal(src2, kTransferSize, ncclUint8,
                                /*peer=*/1, win2, kRecvOffset,
                                kSigIdx, kCtx, kFlags, comm2, stream2);
    }
    ASSERT_MPI_EQ(ncclSuccess, put1Res);
    ASSERT_MPI_EQ(ncclSuccess, put2Res);

    // Rank 1: wait on each communicator independently
    ncclResult_t wait1Res = ncclSuccess;
    ncclResult_t wait2Res = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t d1{1, 0, kSigIdx, kCtx};
        wait1Res = ncclWaitSignal(1, &d1, comm1, stream1);

        ncclWaitSignalDesc_t d2{1, 0, kSigIdx, kCtx};
        wait2Res = ncclWaitSignal(1, &d2, comm2, stream2);
    }
    ASSERT_MPI_EQ(ncclSuccess, wait1Res);
    ASSERT_MPI_EQ(ncclSuccess, wait2Res);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream1));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream2));

    bool allOk = true;
    if(myRank == 1)
    {
        allOk = VerifyBuf(static_cast<uint8_t*>(buf1) + kRecvOffset, kTransferSize, kSeed1) &&
                VerifyBuf(static_cast<uint8_t*>(buf2) + kRecvOffset, kTransferSize, kSeed2);
    }
    ASSERT_MPI_TRUE(allOk);

    TEST_INFO("M1 rank %d: TwoCommunicatorsIndependentWindows passed.", myRank);
}

// ============================================================================
// M2 — StressManySmallPuts
// ============================================================================

/**
 * @test HostApiTest.StressManySmallPuts
 * @brief 100 small (64-byte) PUTs to distinct offsets; rank 1 waits with opCnt=100.
 *
 * Stress-tests the signal counter path and many-operation queueing.
 * Each PUT uses seed=i so every 64-byte slot carries a distinguishable pattern.
 */
TEST_F(HostApiTest, StressManySmallPuts)
{
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes";
    }

    const int    myRank   = rank();
    ncclComm_t   comm     = getActiveCommunicator();
    hipStream_t  stream   = getActiveStream();
    const int    kNumPuts = 100;
    const size_t kPutSize = 64;
    const size_t kRecvArea = static_cast<size_t>(kNumPuts) * kPutSize;
    const size_t kSendSlot = kRecvArea;
    const size_t kWinSize  = kRecvArea + kPutSize;

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kWinSize));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kWinSize, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        uint8_t* sendRegion = static_cast<uint8_t*>(winBuf) + kSendSlot;
        for(int i = 0; i < kNumPuts && putRes == ncclSuccess; ++i)
        {
            FillBuf(sendRegion, kPutSize, /*seed=*/i);
            size_t peerOff = static_cast<size_t>(i) * kPutSize;
            putRes = ncclPutSignal(sendRegion, kPutSize, ncclUint8,
                                   /*peer=*/1, win, peerOff,
                                   kSigIdx, kCtx, kFlags, comm, stream);
        }
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{kNumPuts, 0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool allOk = true;
    if(myRank == 1)
    {
        const uint8_t* base = static_cast<const uint8_t*>(winBuf);
        for(int i = 0; i < kNumPuts; ++i)
        {
            size_t off = static_cast<size_t>(i) * kPutSize;
            if(!VerifyBuf(base + off, kPutSize, /*seed=*/i))
            {
                allOk = false;
                break;
            }
        }
    }
    ASSERT_MPI_TRUE(allOk);

    TEST_INFO("M2 rank %d: StressManySmallPuts passed (%d x %zu bytes).",
              myRank, kNumPuts, kPutSize);
}

// ============================================================================
// P6 — PutToSelf
// ============================================================================

/**
 * @test HostApiTest.PutToSelf
 * @brief Rank 0 PUTs to its own window (peer = self), testing the loopback path.
 *
 * All ranks register a window (collective), but only rank 0 performs the
 * PUT + WaitSignal cycle targeting itself.  Other ranks idle but participate
 * in collective assertions (ASSERT_MPI_*) to avoid deadlock.
 */
TEST_F(HostApiTest, PutToSelf)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();
    hipStream_t  stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());
    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    const int kSelfSeed = 77;

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* sendRegion = static_cast<uint8_t*>(winBuf) + kSendOffset;
        FillBuf(sendRegion, kTransferSize, kSelfSeed);
        putRes = ncclPutSignal(sendRegion, kTransferSize, ncclUint8,
                               /*peer=*/0, win, kRecvOffset,
                               kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 0)
    {
        ncclWaitSignalDesc_t desc{1, 0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = (myRank != 0) ||
              VerifyBuf(static_cast<uint8_t*>(winBuf) + kRecvOffset, kTransferSize, kSelfSeed);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("P6 rank %d: PutToSelf passed.", myRank);
}

// ============================================================================
// W3 — DoubleDeregister
// ============================================================================

/**
 * @test HostApiTest.DoubleDeregister
 * @brief Calling ncclCommWindowDeregister twice on the same handle must not crash.
 *
 * The first deregister should succeed.  The second should return an error
 * (or at least not ncclSuccess).  No NcclWindowGuard is used because we
 * need manual control over the deregister calls.
 */
TEST_F(HostApiTest, DoubleDeregister)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int    myRank = rank();
    ncclComm_t   comm   = getActiveCommunicator();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(comm, winBuf, kOneMB, &win, winMode()));
    ASSERT_MPI_NE(win, nullptr);

    // First deregister — should succeed.
    ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowDeregister(comm, win));

    // Second deregister on the stale handle — expect failure (not ncclSuccess).
    ncclResult_t res2 = ncclCommWindowDeregister(comm, win);
    ASSERT_MPI_NE(ncclSuccess, res2);

    TEST_INFO("W3 rank %d: DoubleDeregister passed (second deregister returned %d).",
              myRank, static_cast<int>(res2));
}

// ============================================================================
// W4 — DestroyCommWithoutDeregister
// ============================================================================

/**
 * @test HostApiTest.DestroyCommWithoutDeregister
 * @brief A registered window must be freed automatically when the communicator
 *        is destroyed, even if the user never calls ncclCommWindowDeregister.
 *
 * Validates the NCCL fix "Free symmetric window objects automatically during
 * commFree" — ncclCommDestroy drives the internal commFree -> ncclDevrFinalize
 * path, whose window drain loop releases any still-registered windows.
 *
 * Uses a dedicated communicator (not the fixture's shared one) so it can call
 * ncclCommDestroy explicitly and assert it still returns ncclSuccess.
 */
TEST_F(HostApiTest, DestroyCommWithoutDeregister)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int worldRank = rank();
    const int worldSize = nRanks();

    // Build a communicator we fully own so we can destroy it explicitly and
    // observe the result of commFree -> ncclDevrFinalize.
    ncclUniqueId id{};
    ncclResult_t idRes = ncclSuccess; // non-root ranks stay success
    if(worldRank == 0)
    {
        idRes = ncclGetUniqueId(&id);
    }
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    // Collective assert (must be called by every rank, not just root).
    ASSERT_MPI_EQ(ncclSuccess, idRes);

    ncclComm_t ownComm = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommInitRank(&ownComm, worldSize, id, worldRank));
    ASSERT_MPI_NE(ownComm, nullptr);

    // Safety net: if a later assertion aborts the test before the intentional
    // destroy below, this guard still tears the comm down. It is cleared after
    // the explicit ncclCommDestroy to avoid a double-destroy.
    auto ownCommGuard = makeScopeGuard([&]() { if(ownComm) (void)ncclCommDestroy(ownComm); });

    // Allocate a fine-grain buffer and register it as a window.
    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommWindowRegister(ownComm, winBuf, kOneMB, &win, winMode()));
    ASSERT_MPI_NE(win, nullptr);

    // Intentionally skip ncclCommWindowDeregister — this is the whole point of
    // the test. Destroying the comm must auto-free the leftover window objects
    // during commFree -> ncclDevrFinalize and therefore still succeed.
    MPI_Barrier(MPI_COMM_WORLD);
    ASSERT_MPI_EQ(ncclSuccess, ncclCommDestroy(ownComm));
    ownComm = nullptr; // destroyed explicitly; disarm the guard
    MPI_Barrier(MPI_COMM_WORLD);

    TEST_INFO("W4 rank %d: DestroyCommWithoutDeregister passed.", worldRank);
}

// ============================================================================
// W5 — WindowRegisterInvalidArgsNullWindow
// ============================================================================

/**
 * @test HostApiTest.WindowRegisterInvalidArgsNullWindow
 * @brief ncclCommWindowRegister must never leave the caller's window handle
 *        pointing at an uninitialised/garbage value.
 *
 * Validates the entry-point contract aligned with NCCL 2.30.4: the window is
 * initialised to NULL up front, and invalid arguments are rejected with
 * ncclInvalidArgument while leaving the out window NULL. The caller seeds the
 * handle with a non-NULL sentinel beforehand to prove the API overwrites it.
 *
 */
TEST_F(HostApiTest, WindowRegisterInvalidArgsNullWindow)
{
    if(!validateTestPrerequisites(/*min=*/2))
    {
        GTEST_SKIP() << "Need at least 2 MPI processes";
    }

    const int  myRank = rank();
    ncclComm_t comm   = getActiveCommunicator();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t sentinel = reinterpret_cast<ncclWindow_t>(0x1);

    // Case 1: NULL buffer -> ncclInvalidArgument, window forced to NULL.
    {
        ncclWindow_t win = sentinel;
        ncclResult_t res = ncclCommWindowRegister(comm, nullptr, kOneMB, &win, winMode());
        ASSERT_MPI_EQ(ncclInvalidArgument, res);
        ASSERT_MPI_EQ(win, nullptr);
    }

    // Case 2: zero size -> ncclInvalidArgument, window forced to NULL.
    {
        ncclWindow_t win = sentinel;
        ncclResult_t res = ncclCommWindowRegister(comm, winBuf, 0, &win, winMode());
        ASSERT_MPI_EQ(ncclInvalidArgument, res);
        ASSERT_MPI_EQ(win, nullptr);
    }

    TEST_INFO("W5 rank %d: WindowRegisterInvalidArgsNullWindow passed.", myRank);
}

// ============================================================================
// R1 — RmaDisableIntraNodePutUsesCe
// ============================================================================

/**
 * @test HostApiTest.RmaDisableIntraNodePutUsesCe
 * @brief NCCL_RMA_DISABLE only turns off the network (proxy) path. Peers in the
 *        LSA team are served by the copy engine, so a single-node put/wait still
 *        delivers the data.
 */
TEST_F(HostApiTest, RmaDisableIntraNodePutUsesCe)
{
    if(!rmaDisableSet())
    {
        GTEST_SKIP() << "Run with NCCL_RMA_DISABLE=1";
    }
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2, kNoPowerOfTwoRequired,
                                  /*min_nodes=*/1, kRequireSingleNode))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes on a single node";
    }

    const int   myRank = rank();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());

    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t putRes = ncclSuccess;
    if(myRank == 0)
    {
        void* srcBuf = static_cast<uint8_t*>(winBuf) + kSendOffset;
        FillBuf(srcBuf, kTransferSize, /*senderRank=*/0);
        putRes = ncclPutSignal(
            srcBuf, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, putRes);

    ncclResult_t waitRes = ncclSuccess;
    if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        waitRes = ncclWaitSignal(/*nDesc=*/1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclSuccess, waitRes);

    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    bool ok = (myRank != 1) ||
              VerifyBuf(static_cast<const uint8_t*>(winBuf) + kRecvOffset, kTransferSize, /*seed=*/0);
    ASSERT_MPI_TRUE(ok);

    TEST_INFO("R1 rank %d: RmaDisableIntraNodePutUsesCe passed.", myRank);
}

// ============================================================================
// R2 — RmaDisableCrossNodePutFails
// ============================================================================

/**
 * @test HostApiTest.RmaDisableCrossNodePutFails
 * @brief With NCCL_RMA_DISABLE=1 a peer on another node has no path, so both
 *        ends must fail with ncclInvalidUsage rather than hang or move data.
 *
 * Window registration must still succeed, on both the symmetric and the
 * non-symmetric (NCCL_CUMEM_ENABLE=0) path, and must not bring the RMA proxy
 * up. The put and the wait then fail locally: the launch used to connect the
 * proxy lazily, and that connect is a comm-wide all-gather reached from one
 * rank's put, so it deadlocked. A trailing allreduce shows the failure left
 * the communicator usable.
 */
TEST_F(HostApiTest, RmaDisableCrossNodePutFails)
{
    if(!rmaDisableSet())
    {
        GTEST_SKIP() << "Run with NCCL_RMA_DISABLE=1";
    }
    if(!validateTestPrerequisites(/*min=*/2, /*max=*/2, kNoPowerOfTwoRequired,
                                  /*min_nodes=*/2, /*max_nodes=*/2))
    {
        GTEST_SKIP() << "Need exactly 2 MPI processes on 2 nodes";
    }

    const int   myRank = rank();
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();

    void* winBuf = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, allocFineGrainBuffer(&winBuf, kOneMB));
    auto winBufGuard = makeScopeGuard([&]() { freeFineGrainBuffer(winBuf); });

    ncclWindow_t win = nullptr;
    NcclWindowGuard wg(comm, winBuf, kOneMB, &win, winMode());

    ASSERT_MPI_NE(win, nullptr);
    ASSERT_MPI_EQ(ncclSuccess, wg.initResult());

    ncclResult_t res = ncclInvalidUsage;
    if(myRank == 0)
    {
        res = ncclPutSignal(
            static_cast<uint8_t*>(winBuf) + kSendOffset, kTransferSize, ncclUint8,
            /*peer=*/1, win, /*peerWinOffset=*/kRecvOffset,
            kSigIdx, kCtx, kFlags, comm, stream);
    }
    else if(myRank == 1)
    {
        ncclWaitSignalDesc_t desc{/*opCnt=*/1, /*peer=*/0, kSigIdx, kCtx};
        res = ncclWaitSignal(/*nDesc=*/1, &desc, comm, stream);
    }
    ASSERT_MPI_EQ(ncclInvalidUsage, res);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    int* devVal = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&devVal, sizeof(int)));
    auto devValGuard = makeScopeGuard([&]() { (void)hipFree(devVal); });
    const int one = 1;
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(devVal, &one, sizeof(int), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(devVal, devVal, 1, ncclInt32, ncclSum, comm, stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
    int sum = 0;
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&sum, devVal, sizeof(int), hipMemcpyDeviceToHost));
    ASSERT_MPI_EQ(nRanks(), sum);

    TEST_INFO("R2 rank %d: RmaDisableCrossNodePutFails passed.", myRank);
}

} // namespace RcclUnitTesting

#endif // MPI_TESTS_ENABLED
