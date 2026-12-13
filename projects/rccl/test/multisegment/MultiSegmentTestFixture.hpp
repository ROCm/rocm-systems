/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#ifndef RCCL_TEST_MULTISEGMENT_TEST_FIXTURE_HPP
#define RCCL_TEST_MULTISEGMENT_TEST_FIXTURE_HPP

#ifdef MPI_TESTS_ENABLED

#include "DevrWindowTestHelpers.hpp"
#include "MultiSegmentTestSupport.hpp"
#include "RegistrationTestSupport.hpp"
#include "dev_runtime_internal.h"
#include "rccl_common.h"
#include "rma/rma.h"
#include "transport/net_ib_multiseg/seg_rma_mseg.h"
#include "../ce/CeTestHelpers.hpp"

#include <cstring>

// ============================================================================
// Multi-Segment Registration Tests
// ============================================================================

/**
 * @brief Tests for buffer registration when the user buffer spans multiple
 *        underlying physical allocations ("multi-segment" buffers).
 *
 * A multi-segment buffer is built by mapping N separate physical handles
 * (hipMemCreate) contiguously into a single reserved virtual address range
 * (hipMemAddressReserve + hipMemMap). cuMemGetAddressRange() on the head of
 * such a buffer returns only the first segment, so the registration path
 * detects the cross-boundary case and walks every segment when both 
 * ncclCuMemEnable() and NCCL_MULTI_SEGMENT_REGISTER (default 0 on ROCm; the jobs set it) are true.
 *
 */
// Allocate buf, released at scope exit; skip on every rank when any rank has no raw VMM.
#define MSEG_ALLOC_OR_SKIP(buf, dev, segmentSize, numSegments)                                             \
    MultiSegmentBuffer buf;                                                                              \
    ASSERT_MPI_HELPER(createMultiSegmentBuffer((dev), (segmentSize), (numSegments), buf));               \
    auto buf##Release = makeScopeGuard([&]() { releaseMultiSegmentBuffer(buf); });                       \
    if (const std::string buf##Skip = skipUnlessAllRanksAllocated(                                       \
            buf.totalSize != 0, "Raw VMM (hipMemCreate / Reserve / Map) not supported on this runtime"); \
        !buf##Skip.empty())                                                                              \
    GTEST_SKIP() << buf##Skip

// Register [ptr, ptr + bytes) as handle, deregistered at scope exit.
#define MSEG_REGISTER(handle, ptr, bytes)                                                              \
    void* handle = nullptr;                                                                            \
    ASSERT_MPI_EQ(ncclSuccess, ncclCommRegister(getActiveCommunicator(), (ptr), (bytes), &handle));    \
    auto handle##Dereg = makeScopeGuard([&]() {                                                        \
        if (handle) HIP_EXPECT(ncclCommDeregister(getActiveCommunicator(), handle));                  \
    });                                                                                                \
    ASSERT_MPI_NE(handle, nullptr)

class UBR_MultiSegment : public RegistrationTestBase
{
protected:
    using T = RegTestConfig::DefaultType;

    int commRank()
    {
        int rank = 0;
        ncclCommUserRank(getActiveCommunicator(), &rank);
        return rank;
    }
    int commSize()
    {
        int nRanks = 0;
        ncclCommCount(getActiveCommunicator(), &nRanks);
        return nRanks;
    }

    // Rank-local GTEST_SKIP after alloc failure hangs peers. Callers must
    // GTEST_SKIP from the TEST body with the returned reason.
    std::string skipUnlessAllRanksAllocated(bool allocated, const char* msg)
    {
        return mpiCoordinatedSkipReason(!allocated, msg);
    }

    // RCCL_TEST_NET_MSEG_REQUIRE=1 (CI's IB-MSEG jobs) turns a missing per-segment NET registration into a failure.
    const RCCLTestHelpers::MsegPrereq netPrereq_{"RCCL_TEST_NET_MSEG_REQUIRE"};
    // RCCL_TEST_FABRIC_VMM_REQUIRE=1 (the MI455 configs) turns a failed FABRIC export probe into a failure.
    const RCCLTestHelpers::MsegPrereq fabricPrereq_{"RCCL_TEST_FABRIC_VMM_REQUIRE"};

    bool ceAllReduceSelected(void* sendBuf, void* recvBuf, size_t count)
    {
        int algo = 0, proto = 0, nCh = 0;
        ncclResult_t res = rcclGetCollImplInfo(
            getActiveCommunicator(), ncclFuncAllReduce, count, getNcclDataType<T>(),
            ncclSum, sendBuf, recvBuf, /*graphCapturing=*/0, &algo, &proto, &nCh);
        return res == ncclSuccess && algo == RCCL_CE_REGISTERED;
    }

    // Forced CE on a plain registration can take the staging or DDA scratch CE path instead of the window one.
    bool anyCeAllReduceSelected(void* sendBuf, void* recvBuf, size_t count, int* algoOut)
    {
        int algo = -1, proto = 0, nCh = 0;
        ncclResult_t res = rcclGetCollImplInfo(
            getActiveCommunicator(), ncclFuncAllReduce, count, getNcclDataType<T>(),
            ncclSum, sendBuf, recvBuf, /*graphCapturing=*/0, &algo, &proto, &nCh);
        *algoOut = algo;
        return res == ncclSuccess &&
               (algo == RCCL_CE_2SHOT || algo == RCCL_CE_REGISTERED || algo == RCCL_CE_SCRATCH);
    }

    // ceArStagingBytes is written in ncclCeInit, which runs on the first collective.
    size_t ceAllReduceStagingBufCapacity(int nRanks)
    {
        const int64_t param = rcclParamCeArStagingBytes();
        const size_t stagingBytes = param >= 0 ? static_cast<size_t>(param)
                                               : static_cast<size_t>(NCCL_CE_AR_STAGING_BYTES);
        return ncclCeAllReduceStagingBufBytes(nRanks, stagingBytes);
    }

    // The range check CE AllReduce applies before writing straight into the peers' receive windows.
    void expectCeRecvRangeInWindow(void* recvBuf, size_t totalBytes, bool contained)
    {
        struct ncclDevrWindow* devrWin = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclDevrFindWindow(
            reinterpret_cast<struct ncclComm*>(getActiveCommunicator()), recvBuf, &devrWin));
        ASSERT_MPI_NE(devrWin, nullptr);
        ASSERT_MPI_EQ(contained, ncclCeRecvRangeContainedInWindow(devrWin, recvBuf, totalBytes) != 0);
    }

    // CE AllReduce with recvBuf inside a symmetric window over the first winSegments segments. Offsets and
    // lengths are in half segments. overflowStaging sizes the segments so two exceed the staging buffer.
    struct CeRecvRangeCase
    {
        int    allocSegments;
        int    winSegments;
        bool   overflowStaging;
        size_t recvOffsetHalves;
        size_t totalHalves;
        bool   contained;
        // Run under CE_FAULT_LEGACY_RECV_OFFSET, which only the registered fast path applies.
        bool   legacyRecvOffsetFault = false;
    };

    void runCeRecvRangeCase(const CeRecvRangeCase& c)
    {
        if (!validateTestPrerequisites(
                /*min_processes=*/2, /*max_processes=*/kNoProcessLimit,
                /*require_power_of_two=*/kNoPowerOfTwoRequired,
                /*min_nodes=*/1, /*max_nodes=*/1)) {
            GTEST_SKIP() << "Requires 2+ ranks on exactly one node";
        }
        if (const char* why = ceRecvOffsetEnvSkipReason()) {
            GTEST_SKIP() << why;
        }
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
        ASSERT_TRUE(isWinEnabled()) << "NCCL_WIN_ENABLE must not be set to 0";

        int dev = 0;
        ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
        int rank = commRank();
        int nRanks = commSize();

        // Staging capacity is two slots of ~NCCL_CE_AR_STAGING_BYTES, so overflowing it takes segments
        // larger than half of it.
        const size_t capacity = ceAllReduceStagingBufCapacity(nRanks);
        size_t segmentSize = 32ull * 1024 * 1024;
        if (c.overflowStaging) segmentSize = std::max<size_t>(segmentSize, capacity / 2 + 2ull * 1024 * 1024);

        MSEG_ALLOC_OR_SKIP(buf, dev, segmentSize, c.allocSegments);

        const size_t half = buf.segmentSize / 2;
        const size_t windowBytes = buf.segmentSize * static_cast<size_t>(c.winSegments);
        const size_t recvOffset = half * c.recvOffsetHalves;
        const size_t totalBytes = half * c.totalHalves;
        ASSERT_LT(recvOffset, windowBytes);
        ASSERT_LE(recvOffset + totalBytes, buf.totalSize);
        if (c.contained) ASSERT_LE(recvOffset + totalBytes, windowBytes);
        else ASSERT_GT(recvOffset + totalBytes, windowBytes);
        if (c.overflowStaging) ASSERT_GT(totalBytes, capacity);
        else ASSERT_LE(totalBytes, capacity);
        ASSERT_EQ(totalBytes % sizeof(T), 0u);

        char* base = reinterpret_cast<char*>(buf.vaBase);
        void* sendBuf = base;
        void* recvBuf = base + recvOffset;
        const size_t count = totalBytes / sizeof(T);
        if (nRanks <= 0 || count % static_cast<size_t>(nRanks) != 0) {
            GTEST_SKIP() << "CE shard path requires count divisible by nRanks";
        }

        ncclWindow_t win = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), buf.vaBase, windowBytes, &win, NCCL_WIN_COLL_SYMMETRIC));
        auto winCleanup = makeScopeGuard([&]() {
            if (win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), win));
        });
        ASSERT_MPI_NE(win, nullptr);
        ASSERT_MPI_HELPER(expectWindowSegments(buf.vaBase, c.winSegments, /*hasSysmem=*/false));
        ASSERT_MPI_HELPER(expectCeRecvRangeInWindow(recvBuf, totalBytes, c.contained));
        ASSERT_MPI_TRUE(ceAllReduceSelected(sendBuf, recvBuf, count));

        ASSERT_MPI_HELPER(initSendBuffer<T>(sendBuf, count, rank));
#ifdef ENABLE_FAULT_INJECTION
        auto faultCleanup = makeScopeGuard([&]() {
            if (c.legacyRecvOffsetFault) HIP_EXPECT(ncclCeFaultClear(getActiveCommunicator()));
        });
        if (c.legacyRecvOffsetFault) {
            ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0, totalBytes));
            ASSERT_MPI_EQ(ncclSuccess, ncclCeFaultSet(getActiveCommunicator(), CE_FAULT_LEGACY_RECV_OFFSET));
        }
#else
        ASSERT_FALSE(c.legacyRecvOffsetFault) << "needs an ENABLE_FAULT_INJECTION build";
#endif
        ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(
            sendBuf, recvBuf, count, getNcclDataType<T>(), ncclSum,
            getActiveCommunicator(), getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
        if (!c.legacyRecvOffsetFault) {
            ASSERT_MPI_TRUE(verifyAllReduceResult<T>(recvBuf, count, nRanks));
            return;
        }
        // The peers' shards went to the window base, so only this rank's own shard is reduced. The staging
        // path ignores the fault and would fill every shard.
        const size_t shardElems = count / static_cast<size_t>(nRanks);
        ASSERT_MPI_TRUE(verifyBufferData<T>(recvBuf, count,
            [shardElems, rank, nRanks](size_t i) {
                return (i / shardElems == static_cast<size_t>(rank)) ? static_cast<T>(reducedValue(nRanks, i))
                                                                      : static_cast<T>(0.0f);
            }));
    }

    struct MultiSegmentBuffer
    {
        hipDeviceptr_t                                vaBase      = 0;
        size_t                                        segmentSize = 0;
        size_t                                        totalSize   = 0;
        std::vector<hipMemGenericAllocationHandle_t>  handles;
    };

    static void adoptVmmRange(RCCLTestHelpers::MultiSegmentVmmBuffer& range, MultiSegmentBuffer& buf)
    {
        buf.vaBase      = range.base;
        buf.segmentSize = range.segSize;
        buf.totalSize   = range.totalSize;
        buf.handles     = std::move(range.handles);
    }

    // Any HIP failure returns ncclUnhandledCudaError and leaves totalSize == 0, so every rank
    // reaches mpiCoordinatedSkipReason.
    ncclResult_t createMultiSegmentBuffer(int dev,
                                          size_t requestedSegmentSize,
                                          int numSegments,
                                          MultiSegmentBuffer& buf)
    {
        buf = MultiSegmentBuffer{};
        if (numSegments <= 0) return ncclInvalidArgument;
        RCCLTestHelpers::MultiSegmentVmmBuffer range;
        if (!RCCLTestHelpers::AllocMultiSegmentVmm(dev, numSegments, requestedSegmentSize, &range)) {
            (void)hipGetLastError();
            return ncclUnhandledCudaError;
        }
        adoptVmmRange(range, buf);
        return ncclSuccess;
    }

    void releaseMultiSegmentBuffer(MultiSegmentBuffer& buf)
    {
        if (buf.totalSize == 0) return;
        HIP_EXPECT(hipMemUnmap(buf.vaBase, buf.totalSize));
        for (auto h : buf.handles) {
            if (h != 0) HIP_EXPECT(hipMemRelease(h));
        }
        HIP_EXPECT(hipMemAddressFree(buf.vaBase, buf.totalSize));
        buf.vaBase      = 0;
        buf.segmentSize = 0;
        buf.totalSize   = 0;
        buf.handles.clear();
    }

    // Check the registered window's memory record, not the shared INFO log.
    void expectWindowSegments(void* userPtr, int numSegments, bool hasSysmem)
    {
        ASSERT_MPI_HELPER(
            expectDevrWindowSegments(getActiveCommunicator(), userPtr, numSegments, hasSysmem));
        struct ncclDevrWindow* devrWin = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclDevrFindWindow(
            reinterpret_cast<struct ncclComm*>(getActiveCommunicator()), userPtr, &devrWin));
        // The RMA backend must register the window per segment, or skip it by the shared rule.
        if (ncclRmaProxyEnabled(reinterpret_cast<struct ncclComm*>(getActiveCommunicator())) &&
            isMultiSegmentRegisterEnabled()) {
            ASSERT_MPI_HELPER(expectWindowRmaRegistration(devrWin->memory, numSegments));
        }
    }

    // 4-segment window, recv at +1 segment. Caller returns if skipped.
    // requireCeEnv is the CE receive-offset BEFORE control. Symmetric_Lsa leaves
    // it false: CTA policy ZERO would select CE ahead of the symmetric kernel.
    void prepareSymmetricLsaRecvOffset(MultiSegmentBuffer& buf, ncclWindow_t* win, int* rank, int* nRanks,
                                       void** sendBuf, void** recvBuf, size_t* count, size_t* totalBytes,
                                       bool requireCeEnv = false)
    {
        if (!validateTestPrerequisites(
                /*min_processes=*/2, /*max_processes=*/kNoProcessLimit,
                /*require_power_of_two=*/kNoPowerOfTwoRequired,
                /*min_nodes=*/1, /*max_nodes=*/1)) {
            GTEST_SKIP() << "Requires 2+ ranks on exactly one node";
            return;
        }
        if (requireCeEnv) {
            if (const char* why = ceRecvOffsetEnvSkipReason()) {
                GTEST_SKIP() << why;
                return;
            }
        }
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
        ASSERT_TRUE(isWinEnabled()) << "NCCL_WIN_ENABLE must not be set to 0";

        int dev = 0;
        ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));

        constexpr size_t kSegmentSize = 32 * 1024 * 1024;
        constexpr int kNumSegments = 4;
        ASSERT_MPI_HELPER(createMultiSegmentBuffer(dev, kSegmentSize, kNumSegments, buf));
        {
            const std::string why = skipUnlessAllRanksAllocated(buf.totalSize != 0,
                "Raw VMM (hipMemCreate / Reserve / Map) not supported on this runtime");
            if (!why.empty()) {
                releaseMultiSegmentBuffer(buf);
                GTEST_SKIP() << why;
                return;
            }
        }

        ncclCommUserRank(getActiveCommunicator(), rank);
        ncclCommCount(getActiveCommunicator(), nRanks);

        // The payload differs from the offset, so peer copies offset by the payload size land elsewhere.
        const size_t recvOffset = buf.segmentSize;
        *totalBytes = buf.segmentSize / 2;
        ASSERT_EQ(*totalBytes % sizeof(T), 0u);
        ASSERT_NE(recvOffset, *totalBytes);
        ASSERT_NE(recvOffset, buf.totalSize / 2);
        ASSERT_NE(recvOffset, buf.totalSize - *totalBytes);

        char* base = reinterpret_cast<char*>(buf.vaBase);
        *sendBuf = base;
        *recvBuf = base + recvOffset;
        *count = *totalBytes / sizeof(T);
        if (*nRanks <= 0 || *count % static_cast<size_t>(*nRanks) != 0) {
            if (*win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), *win));
            *win = nullptr;
            releaseMultiSegmentBuffer(buf);
            GTEST_SKIP() << "count must be divisible by nRanks";
            return;
        }

        *win = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), buf.vaBase, buf.totalSize, win, NCCL_WIN_COLL_SYMMETRIC));
        ASSERT_MPI_NE(*win, nullptr);
        ASSERT_MPI_HELPER(expectWindowSegments(buf.vaBase, kNumSegments, /*hasSysmem=*/false));
    }

    /**
     * @brief Like createMultiSegmentBuffer, but backs the trailing
     *        `numHostSegments` segments with host memory
     *        (hipMemLocationTypeHost) rather than device memory, producing a
     *        mixed device/host "elastic" buffer.
     *
     * HIP/CLR has no host-NUMA VMM type and only accepts a plain Host location
     * (id must be 0). Host VMM follows NCCL_CUMEM_HOST_GATE, like the other
     * host-VMM helpers. Any HIP failure leaves buf.totalSize at 0 so the caller
     * can GTEST_SKIP() instead of failing.
     */
    void createMixedMultiSegmentBuffer(int dev,
                                       size_t requestedSegmentSize,
                                       int numSegments,
                                       int numHostSegments,
                                       MultiSegmentBuffer& buf)
    {
        buf = MultiSegmentBuffer{};
#if NCCL_CUMEM_HOST_GATE
        ASSERT_GE(numSegments, 1);
        ASSERT_GE(numHostSegments, 0);
        ASSERT_LE(numHostSegments, numSegments);
        std::vector<RCCLTestHelpers::VmmSegSpec> specs(static_cast<size_t>(numSegments), {requestedSegmentSize});
        for (int i = numSegments - numHostSegments; i < numSegments; i++) specs[i].loc = hipMemLocationTypeHost;
        RCCLTestHelpers::MultiSegmentVmmBuffer range;
        if (!RCCLTestHelpers::AllocSegmentedVmm(dev, specs, &range)) {
            (void)hipGetLastError();
            return;
        }
        adoptVmmRange(range, buf);
#else
        // Host VMM is outside this build's support window; totalSize 0 skips.
        (void)dev;
        (void)requestedSegmentSize;
        (void)numSegments;
        (void)numHostSegments;
#endif
    }

    // As symMemoryRegisterRma: one MR per segment, or no RMA handle when the backend does not register per
    // segment or host segments lack NCCL_SYM_REUSE_SYSMEM_HANDLES=1.
    void expectWindowRmaRegistration(const struct ncclDevrMemory* mem, int numSegments)
    {
        auto* comm = reinterpret_cast<struct ncclComm*>(getActiveCommunicator());
        const bool perSegment =
            rcclDevrRmaRegistersMultiSegment(comm, mem->minGlobalNumSegments, mem->maxGlobalNumSegments);
        if (mem->maxGlobalNumSegments > 1 && mem->minGlobalNumSegments == mem->maxGlobalNumSegments && !perSegment)
            netPrereq_.FailIfRequired("the RMA backend did not take the multi-segment window per segment");
        const bool registers = mem->maxGlobalNumSegments == 1 ||
                               (perSegment && (!mem->globalHasSysmemSegment || isSymSysmemHandleReuseEnabled()));
        if (!registers) {
            ASSERT_MPI_EQ(mem->rmaHostWins[0], nullptr);
            return;
        }
        ASSERT_MPI_NE(mem->rmaHostWins[0], nullptr);
        ASSERT_MPI_EQ(numSegments, rcclRmaMrSegmentCount(mem->rmaHostWins[0]));
    }

    // A device-only window is one GIN window; the GIN proxy's RMA handle holds one MR per segment.
    void expectWindowGinRegistration(const struct ncclDevrMemory* mem, int numSegments)
    {
        ASSERT_MPI_EQ(1, mem->numGinSegments);
        ASSERT_MPI_NE(mem->ginHostWins[0], nullptr);
        ASSERT_MPI_EQ(numSegments, rcclRmaMrSegmentCount(mem->ginHostWins[0]));
    }

    /**
     * @brief Reproduce DeepEP ElasticSymmetricMemory exactly: a 2 MiB-aligned
     *        contiguous VA range containing one GPU segment followed by one
     *        independently-sized CPU segment.
     */
    void createDeepEpElasticBuffer(int dev,
                                   size_t numGpuBytes,
                                   size_t numCpuBytes,
                                   MultiSegmentBuffer& buf)
    {
        constexpr size_t kDeepEpAlignment = 2 * 1024 * 1024;
        buf = MultiSegmentBuffer{};
        ASSERT_GT(numGpuBytes, 0u);
        ASSERT_GT(numCpuBytes, 0u);
        ASSERT_EQ(numGpuBytes % kDeepEpAlignment, 0u);
        ASSERT_EQ(numCpuBytes % kDeepEpAlignment, 0u);

#if NCCL_CUMEM_HOST_GATE
        RCCLTestHelpers::MultiSegmentVmmBuffer range;
        if (!RCCLTestHelpers::AllocDeepEpElasticVmm(dev, numGpuBytes, numCpuBytes, &range)) {
            return;
        }
        adoptVmmRange(range, buf); // segmentSize 0: the segments have different sizes
#else
        // Host VMM is outside this build's support window; totalSize 0 skips.
        (void)dev;
#endif
    }

    RCCLHybridVmmTests::HybridVmmStatus createHybridVmmBuffer(size_t gpuBytes, size_t localCpuBytes,
                                                              RCCLHybridVmmTests::HybridVmmBuffer& buf,
                                                              std::string& reason,
                                                              int expectedLocalRanks = 4)
    {
        return RCCLHybridVmmTests::AllocHybridCollective(gpuBytes, localCpuBytes, expectedLocalRanks, &buf,
                                                         &reason);
    }

    enum class ProxyPath { Symmetric, Legacy };

    // Single-node LSA uses the direct kernels. Multi-node AllReduce has no GIN kernel;
    // AllGather and ReduceScatter have GIN rail kernels that need no LSA multimem.
    bool symmetricKernelExpected(const char* collective)
    {
        ncclComm* c = getActiveCommunicator();
        const bool runtime = c->symmetricSupport && c->isAllDirectNvlink;
        const bool ginKernels =
            MPIHelpers::getEnvParam<int>("NCCL_SYM_GIN_KERNELS_ENABLE", 1) != 0;
        if (c->devrState.lsaTeamSize >= c->nRanks)
            return runtime;
        if (std::strcmp(collective, "AllReduce") == 0)
            return false;
        if (std::strcmp(collective, "AllGather") == 0 || std::strcmp(collective, "ReduceScatter") == 0)
            return runtime && ginKernels;
        return false;
    }

    // A platform without the symmetric kernel sets RCCL_TEST_SYM_KERNEL_OPTIONAL=1 to skip instead of fail.
    static bool symKernelOptional()
    {
        return MPIHelpers::getEnvParam<int>("RCCL_TEST_SYM_KERNEL_OPTIONAL", 0) != 0;
    }

    // A query reports a Tensor Data Mover symmetric kernel as RCCL_SYMMETRIC_TDM, a hierarchical one as
    // RCCL_SYMMETRIC_HIER.
    static bool isSymmetricAlgo(int algo)
    {
        return algo == RCCL_SYMMETRIC || algo == RCCL_SYMMETRIC_TDM || algo == RCCL_SYMMETRIC_HIER;
    }

    // The library's own algorithm choice for the registered buffers.
    void expectSymmetricSelected(ncclFunc_t func, size_t count, void* sendBuf, void* recvBuf)
    {
        int algo = 0, proto = 0, nCh = 0;
        ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(getActiveCommunicator(), func, count, getNcclDataType<T>(),
                                                       ncclSum, sendBuf, recvBuf, /*graphCapturing=*/0, &algo,
                                                       &proto, &nCh));
        ASSERT_MPI_TRUE(isSymmetricAlgo(algo));
    }

    void expectSchedulerPath(const char* collective, bool expectSymmetric)
    {
        if (!isPerRankLoggingEnabled())
            return;
        int rank = 0;
        ncclCommUserRank(getActiveCommunicator(), &rank);
        if (rank != 0)
            return;
        REGLogChecker checker = getLogChecker();
        const bool sawSymmetric = checker.usedSymmetricCollective(collective);
        const bool sawLegacy = checker.usedLegacyCollective(collective);
        // AlltoAll lowers to direct p2p. There is no "AlltoAll: ... -> Algo" line.
        if (std::strcmp(collective, "AlltoAll") == 0 && !expectSymmetric) {
            EXPECT_FALSE(sawSymmetric) << collective;
            ASSERT_TRUE(checker.usedDirectAlltoAll())
                << collective
                << ": missing direct-path marker; NCCL_DEBUG_SUBSYS must include TUNING";
            return;
        }
        ASSERT_TRUE(sawSymmetric || sawLegacy)
            << collective
            << ": missing scheduler marker; NCCL_DEBUG_SUBSYS must include TUNING";
        EXPECT_EQ(sawSymmetric, expectSymmetric) << collective;
        EXPECT_NE(sawLegacy, expectSymmetric) << collective;
    }

    // Sysmem windows are rejected by symmetric_sched.cc, so elastic always
    // expects the legacy path even when a GPU kernel would otherwise be selected.
    // singleNode covers the LSA kernels and elastic collectives. The multi-node
    // callers also require a GIN proxy leg.
    void runLsaGinWindowCollective(const char* collective, bool elastic, ProxyPath path,
                                   bool singleNode = false)
    {
        const int nodeCount = MPITestConstants::detectNodeCount();
        if (singleNode) {
            if (!validateTestPrerequisites(
                    /*min_processes=*/2, /*max_processes=*/kNoProcessLimit,
                    /*require_power_of_two=*/kNoPowerOfTwoRequired,
                    /*min_nodes=*/1, /*max_nodes=*/1)) {
                GTEST_SKIP() << "Requires 2+ ranks on exactly one node";
                return;
            }
            // CE outranks the symmetric kernel for every collective it implements.
            // ReduceScatter is not one of them.
            if (!elastic && envCtaPolicyIsZero() && std::strcmp(collective, "ReduceScatter") != 0) {
                GTEST_SKIP() << "NCCL_CTA_POLICY=ZERO selects CE ahead of the symmetric kernel";
                return;
            }
        } else {
            if (!validateTestPrerequisites(2)) {
                GTEST_SKIP() << "Requires 2+ ranks";
                return;
            }
            if (nodeCount < 2) {
                GTEST_SKIP() << "Requires >=2 nodes";
                return;
            }
            if (!isGinEnabled()) {
                GTEST_SKIP() << "Requires GIN proxy (NCCL_GIN_TYPE=2)";
                return;
            }
        }

        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
        ASSERT_TRUE(isWinEnabled()) << "NCCL_WIN_ENABLE must not be set to 0";
        ASSERT_TRUE(isPerRankLoggingEnabled()) << "RCCL_MPI_LOG_ALL_RANKS must be set to 1";
        if (elastic) {
            ASSERT_TRUE(isElasticBufferRegisterEnabled())
                << "NCCL_ELASTIC_BUFFER_REGISTER must not be 0";
        }

        int dev = 0;
        ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
        int rank = commRank();
        int nRanks = commSize();
        if (!singleNode && nRanks / nodeCount < 2) {
            GTEST_SKIP() << "Requires >=2 ranks per node";
            return;
        }

        const bool expectSym = !elastic && symmetricKernelExpected(collective);
        if (path == ProxyPath::Symmetric && !symKernelOptional()) ASSERT_MPI_TRUE(expectSym);
        const bool localSkip =
            (path == ProxyPath::Symmetric && !expectSym) ||
            (path == ProxyPath::Legacy && expectSym);
        const char* skipMsg = (path == ProxyPath::Symmetric)
            ? "symmetric kernel is not available for this collective"
            : "symmetric kernel is available; this case covers the legacy fallback";
        {
            const std::string why = mpiCoordinatedSkipReason(localSkip, skipMsg);
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }

        constexpr size_t kSegmentSize = 4 * 1024 * 1024;
        constexpr int kNumSegments = 4;
        constexpr size_t kGpuBytes = 6 * 1024 * 1024;
        constexpr size_t kCpuBytes = 2 * 1024 * 1024;
        const bool allGather = std::strcmp(collective, "AllGather") == 0;
        const bool reduceScatter = std::strcmp(collective, "ReduceScatter") == 0;
        const bool alltoAll = std::strcmp(collective, "AlltoAll") == 0;

        MultiSegmentBuffer sendSeg;
        MultiSegmentBuffer recvSeg;
        if (!elastic) {
            if (allGather) {
                ASSERT_MPI_HELPER(
                    createMultiSegmentBuffer(dev, kSegmentSize, kNumSegments, sendSeg));
                if (sendSeg.totalSize != 0) {
                    ASSERT_MPI_HELPER(createMultiSegmentBuffer(
                        dev, sendSeg.segmentSize * static_cast<size_t>(nRanks),
                        kNumSegments, recvSeg));
                }
            } else if (reduceScatter) {
                ASSERT_MPI_HELPER(
                    createMultiSegmentBuffer(dev, kSegmentSize, kNumSegments, recvSeg));
                if (recvSeg.totalSize != 0) {
                    ASSERT_MPI_HELPER(createMultiSegmentBuffer(
                        dev, recvSeg.segmentSize * static_cast<size_t>(nRanks),
                        kNumSegments, sendSeg));
                }
            } else {
                ASSERT_MPI_HELPER(
                    createMultiSegmentBuffer(dev, kSegmentSize, kNumSegments, sendSeg));
                ASSERT_MPI_HELPER(
                    createMultiSegmentBuffer(dev, kSegmentSize, kNumSegments, recvSeg));
            }
        } else if (allGather) {
            ASSERT_MPI_HELPER(
                createDeepEpElasticBuffer(dev, kGpuBytes, kCpuBytes, sendSeg));
            if (sendSeg.totalSize != 0) {
                const size_t recvBytes = sendSeg.totalSize * static_cast<size_t>(nRanks);
                ASSERT_MPI_HELPER(createDeepEpElasticBuffer(
                    dev, recvBytes - kCpuBytes, kCpuBytes, recvSeg));
            }
        } else if (reduceScatter) {
            ASSERT_MPI_HELPER(
                createDeepEpElasticBuffer(dev, kGpuBytes, kCpuBytes, recvSeg));
            if (recvSeg.totalSize != 0) {
                const size_t sendBytes = recvSeg.totalSize * static_cast<size_t>(nRanks);
                ASSERT_MPI_HELPER(createDeepEpElasticBuffer(
                    dev, sendBytes - kCpuBytes, kCpuBytes, sendSeg));
            }
        } else {
            ASSERT_MPI_HELPER(
                createDeepEpElasticBuffer(dev, kGpuBytes, kCpuBytes, sendSeg));
            ASSERT_MPI_HELPER(
                createDeepEpElasticBuffer(dev, kGpuBytes, kCpuBytes, recvSeg));
        }

        auto sendCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(sendSeg); });
        auto recvCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(recvSeg); });
        {
            const std::string why = skipUnlessAllRanksAllocated(
                sendSeg.totalSize != 0 && recvSeg.totalSize != 0,
                elastic ? "DeepEP GPU+CPU VMM allocation unavailable"
                        : "Raw VMM allocation unavailable");
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }

        size_t sendCount = 0;
        size_t recvCount = 0;
        if (allGather) {
            ASSERT_EQ(sendSeg.totalSize % sizeof(T), 0u);
            sendCount = sendSeg.totalSize / sizeof(T);
            recvCount = sendCount * static_cast<size_t>(nRanks);
            ASSERT_GE(recvSeg.totalSize, recvCount * sizeof(T));
        } else if (reduceScatter) {
            ASSERT_EQ(recvSeg.totalSize % sizeof(T), 0u);
            recvCount = recvSeg.totalSize / sizeof(T);
            sendCount = recvCount * static_cast<size_t>(nRanks);
            ASSERT_GE(sendSeg.totalSize, sendCount * sizeof(T));
        } else if (alltoAll) {
            ASSERT_EQ(sendSeg.totalSize % sizeof(T), 0u);
            ASSERT_EQ(recvSeg.totalSize, sendSeg.totalSize);
            if (nRanks <= 0 || sendSeg.totalSize % (sizeof(T) * static_cast<size_t>(nRanks)) != 0) {
                GTEST_SKIP() << "AlltoAll element count is not divisible by nRanks";
                return;
            }
            sendCount = (sendSeg.totalSize / sizeof(T)) / static_cast<size_t>(nRanks);
            recvCount = sendCount;
        } else {
            ASSERT_EQ(sendSeg.totalSize % sizeof(T), 0u);
            ASSERT_EQ(recvSeg.totalSize, sendSeg.totalSize);
            sendCount = sendSeg.totalSize / sizeof(T);
            recvCount = sendCount;
        }

        ncclWindow_t sendWin = nullptr;
        ncclWindow_t recvWin = nullptr;
        auto winCleanup = makeScopeGuard([&]() {
            if (sendWin) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), sendWin));
            if (recvWin) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), recvWin));
        });
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), sendSeg.vaBase, sendSeg.totalSize, &sendWin,
            NCCL_WIN_COLL_SYMMETRIC));
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), recvSeg.vaBase, recvSeg.totalSize, &recvWin,
            NCCL_WIN_COLL_SYMMETRIC));
        const int expectedSegments = elastic ? 2 : kNumSegments;
        ASSERT_MPI_HELPER(expectWindowSegments(sendSeg.vaBase, expectedSegments, elastic));
        ASSERT_MPI_HELPER(expectWindowSegments(recvSeg.vaBase, expectedSegments, elastic));
        if (path == ProxyPath::Symmetric && !alltoAll) {
            const ncclFunc_t func = allGather ? ncclFuncAllGather
                                  : reduceScatter ? ncclFuncReduceScatter : ncclFuncAllReduce;
            ASSERT_MPI_HELPER(expectSymmetricSelected(func, reduceScatter ? recvCount : sendCount,
                                                      sendSeg.vaBase, recvSeg.vaBase));
        }

        const size_t initCount = alltoAll ? sendCount * static_cast<size_t>(nRanks) : sendCount;
        ASSERT_MPI_HELPER(initSendBuffer<T>(reinterpret_cast<void*>(sendSeg.vaBase), initCount, rank));
        ncclComm* comm = getActiveCommunicator();
        hipStream_t stream = getActiveStream();
        const ncclDataType_t dtype = getNcclDataType<T>();
        if (allGather) {
            ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(
                sendSeg.vaBase, recvSeg.vaBase, sendCount, dtype, comm, stream));
        } else if (reduceScatter) {
            ASSERT_MPI_EQ(ncclSuccess, ncclReduceScatter(
                sendSeg.vaBase, recvSeg.vaBase, recvCount, dtype, ncclSum, comm, stream));
        } else if (alltoAll) {
            ASSERT_MPI_EQ(ncclSuccess, ncclAlltoAll(
                sendSeg.vaBase, recvSeg.vaBase, sendCount, dtype, comm, stream));
        } else {
            ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(
                sendSeg.vaBase, recvSeg.vaBase, sendCount, dtype, ncclSum, comm, stream));
        }
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        if (allGather)
            ASSERT_MPI_TRUE(verifyAllGatherResult<T>(recvSeg.vaBase, sendCount, nRanks));
        else if (alltoAll)
            ASSERT_MPI_TRUE(verifyAlltoAllResult<T>(recvSeg.vaBase, sendCount, nRanks, rank));
        else if (reduceScatter)
            ASSERT_MPI_TRUE(verifyReduceScatterResult<T>(recvSeg.vaBase, recvCount, nRanks, rank));
        else
            ASSERT_MPI_TRUE(verifyAllReduceResult<T>(recvSeg.vaBase, sendCount, nRanks));

        expectSchedulerPath(collective, expectSym);
    }

    // Imported host memory forces the normal algorithm. singleNode is four ranks
    // on one node, so LSA reuses the imported CPU handles and there is no GIN leg.
    // AllGather sends from a GPU multi-segment window into the hybrid receive tail.
    // ReduceScatter sends from a larger GPU multi-segment window so the count is
    // not clipped to the GPU prefix. AllReduce uses hybrid windows for both.
    void runHybridWindowCollective(const char* collective, bool singleNode = false)
    {
        const int ranks = singleNode ? 4 : 8;
        if (!validateTestPrerequisites(
                /*min_processes=*/ranks, /*max_processes=*/ranks,
                /*require_power_of_two=*/kNoPowerOfTwoRequired,
                /*min_nodes=*/singleNode ? 1 : 2, /*max_nodes=*/singleNode ? 1 : 2)) {
            GTEST_SKIP() << (singleNode ? "Requires 4 ranks on a single node"
                                        : "Requires 8 ranks across exactly 2 nodes");
            return;
        }
        if (!isSymSysmemHandleReuseEnabled()) {
            GTEST_SKIP() << "Requires NCCL_SYM_REUSE_SYSMEM_HANDLES=1";
            return;
        }
        if (!singleNode && !isGinEnabled()) {
            GTEST_SKIP() << "Requires GIN proxy (NCCL_GIN_TYPE=2)";
            return;
        }

        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_TRUE(isCuMemEnabled());
        ASSERT_TRUE(isWinEnabled());
        ASSERT_TRUE(isElasticBufferRegisterEnabled());
        ASSERT_TRUE(isPerRankLoggingEnabled());

        int rank = commRank();
        int nRanks = commSize();
        ASSERT_EQ(nRanks, ranks);

        constexpr size_t kGpuBytes = 8 * 1024 * 1024;
        constexpr size_t kCpuBytes = 2 * 1024 * 1024;
        const bool allGather = std::strcmp(collective, "AllGather") == 0;
        const bool reduceScatter = std::strcmp(collective, "ReduceScatter") == 0;

        RCCLHybridVmmTests::HybridVmmBuffer recvHybrid;
        std::string reason;
        HYBRID_VMM_SKIP_OR_FAIL(createHybridVmmBuffer(kGpuBytes, kCpuBytes, recvHybrid, reason), reason);
        auto recvCleanup = makeScopeGuard([&]() {
            RCCLHybridVmmTests::FreeHybridVmm(recvHybrid);
        });
        ASSERT_EQ(recvHybrid.localSize, 4);
        ASSERT_LT(recvHybrid.gpuBytes, recvHybrid.totalSize);
        ASSERT_EQ(recvHybrid.totalSize % sizeof(T), 0u);
        ASSERT_EQ(recvHybrid.totalSize % static_cast<size_t>(nRanks), 0u);

        RCCLHybridVmmTests::HybridVmmBuffer sendHybrid;
        MultiSegmentBuffer sendSeg;
        auto sendHybridCleanup = makeScopeGuard([&]() {
            RCCLHybridVmmTests::FreeHybridVmm(sendHybrid);
        });
        auto sendCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(sendSeg); });

        void* sendPtr = nullptr;
        size_t sendBytes = 0;
        if (allGather || reduceScatter) {
            int dev = 0;
            ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
            if (allGather) {
                sendBytes = recvHybrid.totalSize / static_cast<size_t>(nRanks);
                ASSERT_EQ(sendBytes % 2, 0u);
                ASSERT_MPI_HELPER(
                    createMultiSegmentBuffer(dev, sendBytes / 2, 2, sendSeg));
            } else {
                constexpr int kSendSegments = 4;
                const size_t sendTotal = recvHybrid.totalSize * static_cast<size_t>(nRanks);
                ASSERT_EQ(sendTotal % kSendSegments, 0u);
                ASSERT_MPI_HELPER(createMultiSegmentBuffer(
                    dev, sendTotal / kSendSegments, kSendSegments, sendSeg));
                sendBytes = sendSeg.totalSize;
            }
            {
                const std::string why = skipUnlessAllRanksAllocated(sendSeg.totalSize != 0,
                    "Raw VMM allocation unavailable");
                if (!why.empty()) {
                    GTEST_SKIP() << why;
                    return;
                }
            }
            if (allGather)
                ASSERT_GE(sendSeg.totalSize, sendBytes);
            sendPtr = reinterpret_cast<void*>(sendSeg.vaBase);
        } else {
            HYBRID_VMM_SKIP_OR_FAIL(createHybridVmmBuffer(kGpuBytes, kCpuBytes, sendHybrid, reason), reason);
            ASSERT_EQ(sendHybrid.totalSize, recvHybrid.totalSize);
            ASSERT_LT(sendHybrid.gpuBytes, sendHybrid.totalSize);
            sendPtr = sendHybrid.ptr;
            sendBytes = sendHybrid.totalSize;
        }
        launchHybridCollective(collective, sendPtr, sendBytes, recvHybrid, rank, nRanks);
    }

    void launchHybridCollective(const char* collective, void* sendPtr, size_t sendBytes,
                                RCCLHybridVmmTests::HybridVmmBuffer& recvHybrid,
                                int rank, int nRanks)
    {
        const bool allGather = std::strcmp(collective, "AllGather") == 0;
        const bool reduceScatter = std::strcmp(collective, "ReduceScatter") == 0;
        const size_t count = allGather
            ? (recvHybrid.totalSize / static_cast<size_t>(nRanks)) / sizeof(T)
            : recvHybrid.totalSize / sizeof(T);
        ASSERT_EQ(count * static_cast<size_t>(allGather ? nRanks : 1) * sizeof(T),
                  recvHybrid.totalSize);
        const size_t initCount = reduceScatter ? count * static_cast<size_t>(nRanks) : count;
        if (reduceScatter)
            ASSERT_GE(sendBytes, initCount * sizeof(T));
        else if (allGather)
            ASSERT_EQ(sendBytes, count * sizeof(T));
        else
            ASSERT_EQ(sendBytes, recvHybrid.totalSize);

        ncclWindow_t sendWin = nullptr;
        ncclWindow_t recvWin = nullptr;
        auto winCleanup = makeScopeGuard([&]() {
            if (sendWin) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), sendWin));
            if (recvWin) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), recvWin));
        });
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), sendPtr, sendBytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
            getActiveCommunicator(), recvHybrid.ptr, recvHybrid.totalSize, &recvWin,
            NCCL_WIN_COLL_SYMMETRIC));
        const int hybridSegments = recvHybrid.localSize + 1;
        ASSERT_MPI_HELPER(expectWindowSegments(recvHybrid.ptr, hybridSegments, /*hasSysmem=*/true));
        if (allGather)
            ASSERT_MPI_HELPER(expectWindowSegments(sendPtr, 2, /*hasSysmem=*/false));
        else if (reduceScatter)
            ASSERT_MPI_HELPER(expectWindowSegments(sendPtr, 4, /*hasSysmem=*/false));
        else
            ASSERT_MPI_HELPER(expectWindowSegments(sendPtr, hybridSegments, /*hasSysmem=*/true));

        // Host segments are one allocation per local rank, imported by the others.
        // Only the owner writes its segment. The expected sum is that shared value
        // added once for every rank that maps it.
        std::vector<T> hostExpected;
        const size_t gpuOutElems = recvHybrid.segSizes[0] / sizeof(T);
        if (allGather) {
            ASSERT_MPI_HELPER(initSendBuffer<T>(sendPtr, initCount, rank));
        } else if (reduceScatter) {
            // Every rank writes its shard into the shared host segments, so only the GPU segment's
            // output may differ by rank: it carries the shard index, the host part stays rank-independent.
            ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(sendPtr, initCount,
                [count, gpuOutElems, rank](size_t i) {
                    const size_t shardIdx = (i % count < gpuOutElems) ? (i / count) % kFillPeriod : 0;
                    return static_cast<T>(static_cast<float>(rank + 1 + shardIdx));
                }));
        } else {
            const int localSize = recvHybrid.localSize;
            ASSERT_GT(localSize, 0);
            ASSERT_EQ(nRanks % localSize, 0);
            ASSERT_EQ(recvHybrid.segSizes.size(), static_cast<size_t>(localSize + 1));
            char* base = static_cast<char*>(sendPtr);
            const size_t gpuElems = recvHybrid.segSizes[0] / sizeof(T);
            ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(
                base, gpuElems,
                [rank](size_t) { return static_cast<T>(static_cast<float>(rank + 1)); }));
            size_t offset = recvHybrid.segSizes[0];
            for (int seg = 0; seg < localSize; ++seg) {
                const size_t bytes = recvHybrid.segSizes[static_cast<size_t>(seg + 1)];
                ASSERT_EQ(bytes % sizeof(T), 0u);
                if (seg == recvHybrid.localRank) {
                    ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(
                        base + offset, bytes / sizeof(T),
                        [rank](size_t) { return static_cast<T>(static_cast<float>(rank + 1)); }));
                }
                offset += bytes;
            }
            ASSERT_EQ(MPI_SUCCESS, MPI_Barrier(MPI_COMM_WORLD));
            std::vector<float> localHost(static_cast<size_t>(localSize));
            offset = recvHybrid.segSizes[0];
            for (int seg = 0; seg < localSize; ++seg) {
                T sample{};
                ASSERT_MPI_EQ(hipSuccess, hipMemcpy(
                    &sample, base + offset, sizeof(T), hipMemcpyDeviceToHost));
                localHost[static_cast<size_t>(seg)] = static_cast<float>(sample);
                offset += recvHybrid.segSizes[static_cast<size_t>(seg + 1)];
            }
            std::vector<float> allHost(static_cast<size_t>(nRanks * localSize));
            ASSERT_EQ(MPI_SUCCESS, MPI_Allgather(
                localHost.data(), localSize, MPI_FLOAT,
                allHost.data(), localSize, MPI_FLOAT, MPI_COMM_WORLD));
            hostExpected.resize(static_cast<size_t>(localSize));
            for (int seg = 0; seg < localSize; ++seg) {
                float sum = 0.f;
                for (int r = 0; r < nRanks; ++r)
                    sum += allHost[static_cast<size_t>(r * localSize + seg)];
                hostExpected[static_cast<size_t>(seg)] = static_cast<T>(sum);
            }
        }
        const ncclDataType_t dtype = getNcclDataType<T>();
        ncclComm* comm = getActiveCommunicator();
        hipStream_t stream = getActiveStream();
        if (allGather) {
            ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(
                sendPtr, recvHybrid.ptr, count, dtype, comm, stream));
        } else if (reduceScatter) {
            ASSERT_MPI_EQ(ncclSuccess, ncclReduceScatter(
                sendPtr, recvHybrid.ptr, count, dtype, ncclSum, comm, stream));
        } else {
            ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(
                sendPtr, recvHybrid.ptr, count, dtype, ncclSum, comm, stream));
        }
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
        if (allGather)
            ASSERT_MPI_TRUE(verifyAllGatherResult<T>(recvHybrid.ptr, count, nRanks));
        else if (reduceScatter) {
            const float base = static_cast<float>(nRanks * (nRanks + 1) / 2);
            const float shardTerm = static_cast<float>(nRanks) * static_cast<float>(rank % kFillPeriod);
            ASSERT_MPI_TRUE(verifyBufferData<T>(recvHybrid.ptr, count,
                [gpuOutElems, base, shardTerm](size_t i) {
                    return static_cast<T>(i < gpuOutElems ? base + shardTerm : base);
                }));
        } else {
            char* base = static_cast<char*>(recvHybrid.ptr);
            const size_t gpuElems = recvHybrid.segSizes[0] / sizeof(T);
            const T gpuExpected = static_cast<T>(static_cast<float>(nRanks * (nRanks + 1) / 2));
            ASSERT_MPI_TRUE(verifyBufferData<T>(base, gpuElems,
                [gpuExpected](size_t) { return gpuExpected; }));
            size_t offset = recvHybrid.segSizes[0];
            for (int seg = 0; seg < recvHybrid.localSize; ++seg) {
                const size_t elems = recvHybrid.segSizes[static_cast<size_t>(seg + 1)] / sizeof(T);
                const T expected = hostExpected[static_cast<size_t>(seg)];
                ASSERT_MPI_TRUE(verifyBufferData<T>(base + offset, elems,
                    [expected](size_t) { return expected; }));
                offset += elems * sizeof(T);
            }
        }

        REGLogChecker checker = getLogChecker();
        ASSERT_TRUE(checker.hasNumSegments(recvHybrid.localSize + 1));
        ASSERT_TRUE(checker.hasSymSysmemHandleReuse());
        expectSchedulerPath(collective, false);
    }

    // reject is the NCCL_ELASTIC_BUFFER_REGISTER=0 process. Otherwise the window
    // must register and LSA must reuse the imported host handles.
    void runHybridWindowRegistration(bool singleNode, bool reject)
    {
        const int ranks = singleNode ? 4 : 8;
        if (!validateTestPrerequisites(
                /*min_processes=*/ranks, /*max_processes=*/ranks,
                /*require_power_of_two=*/kNoPowerOfTwoRequired,
                /*min_nodes=*/singleNode ? 1 : 2, /*max_nodes=*/singleNode ? 1 : 2)) {
            GTEST_SKIP() << (singleNode ? "Requires 4 ranks on a single node"
                                        : "Requires 8 ranks across exactly 2 nodes");
            return;
        }
        if (reject) {
            if (isElasticBufferRegisterEnabled()) {
                GTEST_SKIP() << "Requires NCCL_ELASTIC_BUFFER_REGISTER=0";
                return;
            }
        } else if (!isSymSysmemHandleReuseEnabled()) {
            GTEST_SKIP() << "Requires NCCL_SYM_REUSE_SYSMEM_HANDLES=1";
            return;
        }

        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        if (!reject) {
            ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
            ASSERT_TRUE(isWinEnabled()) << "NCCL_WIN_ENABLE must not be set to 0";
            ASSERT_TRUE(isElasticBufferRegisterEnabled())
                << "NCCL_ELASTIC_BUFFER_REGISTER must not be 0";
            ASSERT_TRUE(isPerRankLoggingEnabled()) << "RCCL_MPI_LOG_ALL_RANKS must be set to 1";
        }

        RCCLHybridVmmTests::HybridVmmBuffer hybrid;
        std::string reason;
        HYBRID_VMM_SKIP_OR_FAIL(createHybridVmmBuffer(
                                    /*gpuBytes=*/8 * 1024 * 1024,
                                    /*localCpuBytes=*/2 * 1024 * 1024, hybrid, reason),
                                reason);
        auto hybridCleanup = makeScopeGuard([&]() {
            RCCLHybridVmmTests::FreeHybridVmm(hybrid);
        });

        ncclWindow_t win = nullptr;
        ncclResult_t result = ncclCommWindowRegister(
            getActiveCommunicator(), hybrid.ptr, hybrid.totalSize, &win,
            NCCL_WIN_STRICT_ORDERING);
        auto winCleanup = makeScopeGuard([&]() {
            if (win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), win));
        });
        if (reject) {
            EXPECT_EQ(result, ncclInvalidArgument);
            EXPECT_EQ(win, nullptr);
            return;
        }

        ASSERT_MPI_EQ(ncclSuccess, result);
        ASSERT_MPI_NE(win, nullptr);
        ASSERT_EQ(hybrid.localSize, 4)
            << "The hybrid test requires exactly four local ranks per node";
        ASSERT_MPI_HELPER(expectWindowSegments(hybrid.ptr, hybrid.localSize + 1, /*hasSysmem=*/true));

        void* mappedWindow = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclGetLsaDevicePointer(
            win, 0, hybrid.localRank, &mappedWindow));
        ASSERT_MPI_NE(mappedWindow, nullptr);

        // Reuse maps each peer's host segment with this rank's own handle instead of a fresh import.
        int notReused = 0;
        for (int peer = 0; peer < hybrid.localSize; ++peer) {
            if (peer == hybrid.localRank) continue;
            size_t offset = hybrid.segSizes[0];
            for (size_t s = 1; s < hybrid.segSizes.size(); offset += hybrid.segSizes[s], ++s) {
                void* peerSegment = nullptr;
                hipMemGenericAllocationHandle_t retained = 0;
                if (ncclGetLsaDevicePointer(win, offset, peer, &peerSegment) != ncclSuccess ||
                    hipMemRetainAllocationHandle(&retained, peerSegment) != hipSuccess) {
                    ++notReused;
                    continue;
                }
                if (retained != hybrid.handles[s]) ++notReused;
                (void)hipMemRelease(retained);
            }
        }
        EXPECT_EQ(notReused, 0) << "peer host segments not mapped with this rank's handles on rank "
                                << MPIEnvironment::world_rank;

        REGLogChecker checker = getLogChecker();
        EXPECT_TRUE(checker.hasNumSegments(hybrid.localSize + 1))
            << "Expected [GPU] plus one imported CPU segment per local rank";
        EXPECT_TRUE(checker.hasSymSysmemHandleReuse())
            << "Expected explicit NCCL_SYM_REUSE_SYSMEM_HANDLES reuse marker";
    }

    // With NCCL_MNNVL_ENABLE=1 RCCL shares memory as FABRIC handles. An allocation carries one handle type and host
    // VMM is POSIX fd only, so a window may hold FABRIC device, POSIX device and POSIX host segments side by side.
    static RCCLTestHelpers::VmmSegSpec fabricSeg(size_t bytes)
    {
        return {bytes, hipMemLocationTypeDevice, 0, RCCLTestHelpers::kVmmFabricHandleType};
    }
    static RCCLTestHelpers::VmmSegSpec posixSeg(size_t bytes)
    {
        return {bytes, hipMemLocationTypeDevice, 0, hipMemHandleTypePosixFileDescriptor};
    }
    static RCCLTestHelpers::VmmSegSpec hostSeg(size_t bytes) { return {bytes, hipMemLocationTypeHost}; }

    // Coordinated skip reason when some rank cannot build `specs`; empty when every rank can.
    std::string handleTypeLayoutSkipReason(int dev, const std::vector<RCCLTestHelpers::VmmSegSpec>& specs)
    {
        bool needFabric = false;
        bool needHost   = false;
        for (const auto& s : specs) {
            needHost   = needHost || s.loc == hipMemLocationTypeHost;
            needFabric = needFabric || (s.loc != hipMemLocationTypeHost && s.handleType == RCCLTestHelpers::kVmmFabricHandleType);
        }
        if (needFabric) {
            // RCCL shares memory as FABRIC only under MNNVL, which gfx942 and gfx950 do not have.
            const char* mnnvl = std::getenv("NCCL_MNNVL_ENABLE");
            const bool mnnvlOn = mnnvl != nullptr && std::atoi(mnnvl) == 1;
            const char* why =
                "FABRIC segments need NCCL_MNNVL_ENABLE=1 on an MNNVL device that can export FABRIC VMM handles";
            if (fabricPrereq_.Skip(!mnnvlOn || !RCCLTestHelpers::FabricVmmExportSupported(dev), why)) return why;
        }
        if (needHost) {
#if NCCL_CUMEM_HOST_GATE
            if (!isElasticBufferRegisterEnabled()) return "Host segments require NCCL_ELASTIC_BUFFER_REGISTER=1";
#else
            return "Host VMM is outside this build's support window";
#endif
        }
        return {};
    }

    // Uniform `specs` only (buf.segmentSize != 0). Any HIP failure leaves buf.totalSize at 0.
    void createSegmentedBuffer(int dev, const std::vector<RCCLTestHelpers::VmmSegSpec>& specs,
                               MultiSegmentBuffer& buf)
    {
        buf = MultiSegmentBuffer{};
        RCCLTestHelpers::MultiSegmentVmmBuffer range;
        if (!RCCLTestHelpers::AllocSegmentedVmm(dev, specs, &range)) {
            (void)hipGetLastError();
            return;
        }
        adoptVmmRange(range, buf);
    }

    static uint32_t handleTypePattern(int lsaRank, int segment)
    {
        return (static_cast<uint32_t>(lsaRank + 1) << 16) | static_cast<uint32_t>(segment);
    }

    // Window over FABRIC / POSIX segments: registration must cover every segment and each peer's slot must map that
    // peer's pages segment by segment (a host segment reused under NCCL_SYM_REUSE_SYSMEM_HANDLES=1 maps this rank's
    // own pages instead). Then an AllReduce from the first half into the second must be correct.
    void runHandleTypeWindowCase(const std::vector<RCCLTestHelpers::VmmSegSpec>& specs)
    {
        if (!validateTestPrerequisites(
                /*min_processes=*/2, /*max_processes=*/kNoProcessLimit,
                /*require_power_of_two=*/kNoPowerOfTwoRequired,
                /*min_nodes=*/1, /*max_nodes=*/1)) {
            GTEST_SKIP() << "Requires 2+ ranks on a single node";
            return;
        }
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
        ASSERT_TRUE(isWinEnabled()) << "NCCL_WIN_ENABLE must not be set to 0";

        int dev = 0;
        ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
        {
            const std::string why = handleTypeLayoutSkipReason(dev, specs);
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }
        MultiSegmentBuffer buf;
        createSegmentedBuffer(dev, specs, buf);
        auto vmmCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(buf); });
        {
            const std::string why = skipUnlessAllRanksAllocated(buf.totalSize != 0 && buf.segmentSize != 0,
                "VMM allocation with the requested handle types failed");
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }
        const int numSegments = static_cast<int>(specs.size());
        bool hasHost = false;
        for (const auto& s : specs) hasHost = hasHost || s.loc == hipMemLocationTypeHost;

        MPI_Comm localComm = MPI_COMM_NULL;
        ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                                                       &localComm));
        int localRank = 0;
        int localSize = 0;
        MPI_Comm_rank(localComm, &localRank);
        MPI_Comm_size(localComm, &localSize);
        ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_free(&localComm));

        const size_t words = buf.segmentSize / sizeof(uint32_t);
        RCCLTestHelpers::PinnedHostStaging<uint32_t> fill(words);
        ASSERT_MPI_TRUE(fill.data() != nullptr);
        for (int s = 0; s < numSegments; ++s) {
            std::fill(fill.data(), fill.data() + words, handleTypePattern(localRank, s));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(reinterpret_cast<char*>(buf.vaBase) + s * buf.segmentSize,
                                                fill.data(), buf.segmentSize, hipMemcpyHostToDevice));
        }
        ASSERT_MPI_EQ(hipSuccess, hipDeviceSynchronize());

        ncclWindow_t win = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(getActiveCommunicator(), buf.vaBase, buf.totalSize, &win,
                                                          NCCL_WIN_COLL_SYMMETRIC));
        auto winCleanup = makeScopeGuard([&]() {
            if (win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), win));
        });
        ASSERT_MPI_NE(win, nullptr);
        ASSERT_MPI_HELPER(expectWindowSegments(buf.vaBase, numSegments, hasHost));
        ASSERT_MPI_EQ(getActiveCommunicator()->devrState.lsaTeamSize, localSize);
        MPI_Barrier(MPI_COMM_WORLD);

        int mismatches = 0;
        for (int peer = 0; peer < localSize; ++peer) {
            for (int s = 0; s < numSegments; ++s) {
                void* peerSegment = nullptr;
                ASSERT_MPI_EQ(ncclSuccess, ncclGetLsaDevicePointer(win, s * buf.segmentSize, peer, &peerSegment));
                ASSERT_MPI_NE(peerSegment, nullptr);
                const bool reused = specs[s].loc == hipMemLocationTypeHost && isSymSysmemHandleReuseEnabled();
                const uint32_t want = handleTypePattern(reused ? localRank : peer, s);
                uint32_t got[2] = {0, 0};
                ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&got[0], peerSegment, sizeof(uint32_t), hipMemcpyDeviceToHost));
                ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&got[1], static_cast<char*>(peerSegment) + buf.segmentSize -
                                                             sizeof(uint32_t),
                                                    sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (got[0] != want || got[1] != want) {
                    ++mismatches;
                    ADD_FAILURE() << "rank " << localRank << " peer " << peer << " segment " << s << ": read 0x"
                                  << std::hex << got[0] << "/0x" << got[1] << ", want 0x" << want << std::dec;
                }
            }
        }
        ASSERT_MPI_EQ(mismatches, 0);
        MPI_Barrier(MPI_COMM_WORLD);

        int rank = commRank();
        int nRanks = commSize();
        const size_t halfSize = buf.totalSize / 2;
        void* sendBuf = buf.vaBase;
        void* recvBuf = reinterpret_cast<char*>(buf.vaBase) + halfSize;
        const size_t count = halfSize / sizeof(T);
        ASSERT_MPI_HELPER(initSendBuffer<T>(sendBuf, count, rank));
        ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(sendBuf, recvBuf, count, getNcclDataType<T>(), ncclSum,
                                                 getActiveCommunicator(), getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
        ASSERT_MPI_TRUE(verifyAllReduceResult<T>(recvBuf, count, nRanks));
    }

    // ncclCommRegister over FABRIC / POSIX device segments: single-node P2P IPC registration must export each
    // segment with its own type and record every segment on every peer.
    void runHandleTypeIpcCase(const std::vector<RCCLTestHelpers::VmmSegSpec>& specs)
    {
        if (!validateTestPrerequisites(
                /*min_processes=*/2, /*max_processes=*/kNoProcessLimit,
                /*require_power_of_two=*/kNoPowerOfTwoRequired,
                /*min_nodes=*/1, /*max_nodes=*/1)) {
            GTEST_SKIP() << "Requires 2+ ranks on a single node";
            return;
        }
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_TRUE(isUBREnabled()) << "NCCL_LOCAL_REGISTER must be set to 1";
        ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
        ASSERT_TRUE(isMultiSegmentRegisterEnabled()) << "NCCL_MULTI_SEGMENT_REGISTER must be set to 1";

        int dev = 0;
        ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
        {
            const std::string why = handleTypeLayoutSkipReason(dev, specs);
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }
        MultiSegmentBuffer buf;
        createSegmentedBuffer(dev, specs, buf);
        auto vmmCleanup = makeScopeGuard([&]() { releaseMultiSegmentBuffer(buf); });
        {
            const std::string why = skipUnlessAllRanksAllocated(buf.totalSize != 0,
                "VMM allocation with the requested handle types failed");
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }

        MSEG_REGISTER(regHandle, buf.vaBase, buf.totalSize);

        int rank = commRank();
        int nRanks = commSize();
        const size_t halfSize = buf.totalSize / 2;
        void* sendBuf = buf.vaBase;
        void* recvBuf = reinterpret_cast<char*>(buf.vaBase) + halfSize;
        const size_t count = halfSize / sizeof(T);
        ASSERT_MPI_HELPER(initSendBuffer<T>(sendBuf, count, rank));
        ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(sendBuf, recvBuf, count, getNcclDataType<T>(), ncclSum,
                                                 getActiveCommunicator(), getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
        ASSERT_MPI_TRUE(verifyAllReduceResult<T>(recvBuf, count, nRanks));

        struct ncclReg* reg = nullptr;
        ncclRegFind(reinterpret_cast<struct ncclComm*>(getActiveCommunicator()), buf.vaBase, buf.totalSize, &reg);
        ASSERT_MPI_NE(reg, nullptr);
        ASSERT_NE(reg->state & IPC_REG_COMPLETE, 0u) << "Single-node AllReduce did not complete IPC registration";
        ASSERT_NE(reg->ipcInfos, nullptr);
        int ipcPeers = 0;
        for (int i = 0; i < reg->ipcInfosSize; ++i) {
            if (reg->ipcInfos[i] == nullptr) continue;
            ++ipcPeers;
            EXPECT_EQ(reg->ipcInfos[i]->impInfo.numSegments, static_cast<int>(specs.size()))
                << "IPC registration did not import every segment for peer index " << i;
        }
        ASSERT_GT(ipcPeers, 0) << "IPC registration recorded no peer";
    }

    // GPU window is the control. Hierarchical CE implements AllGather and AlltoAll only.
    void runCeElasticGating(bool hierarchical)
    {
        if (hierarchical) {
            if (!validateTestPrerequisites(4)) {
                GTEST_SKIP() << "Hierarchical CE requires 4+ ranks";
                return;
            }
        } else if (!validateTestPrerequisites(
                       /*min_processes=*/2, /*max_processes=*/kNoProcessLimit,
                       /*require_power_of_two=*/kNoPowerOfTwoRequired,
                       /*min_nodes=*/1, /*max_nodes=*/1)) {
            GTEST_SKIP() << "Requires 2+ ranks on a single node";
            return;
        }
        if (!isElasticBufferRegisterEnabled()) {
            GTEST_SKIP() << "Requires NCCL_ELASTIC_BUFFER_REGISTER=1";
            return;
        }
        if (!isCeDispatchConfigured()) {
            GTEST_SKIP() << "CE dispatch is not configured";
            return;
        }

        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        if (hierarchical) {
            if (!ceHierCommReady(getActiveCommunicator())) {
                // Nodes with equal rank counts of 2 or more fit hierarchical CE, so RCCL_TEST_NET_MSEG_REQUIRE=1 fails
                // this skip there.
                const auto* comm = getActiveCommunicator();
                const bool equalNodes = comm->nRanks == comm->nNodes * comm->maxLocalRanks;
                if (comm->nNodes > 1 && comm->maxLocalRanks >= 2 && equalNodes) {
                    netPrereq_.FailIfRequired("hierarchical CE is not available on a scale-out job");
                }
                GTEST_SKIP() << "Hierarchical CE requires multiple nodes, an LSA team covering each node, symmetric "
                                "memory, and the internal RMA context";
                return;
            }
        }
        ASSERT_TRUE(isCuMemEnabled()) << "NCCL_CUMEM_ENABLE must be set to 1";
        ASSERT_TRUE(isWinEnabled()) << "NCCL_WIN_ENABLE must not be set to 0";

        int dev = 0;
        ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
        int nRanks = 0;
        ncclCommCount(getActiveCommunicator(), &nRanks);

        constexpr size_t kSegmentSize = 4 * 1024 * 1024;
        MultiSegmentBuffer gpuSend, gpuRecv, elasticSend, elasticRecv;
        ASSERT_MPI_HELPER(createMultiSegmentBuffer(dev, kSegmentSize, 2, gpuSend));
        ASSERT_MPI_HELPER(createMultiSegmentBuffer(dev, kSegmentSize, 2, gpuRecv));
        ASSERT_MPI_HELPER(createMixedMultiSegmentBuffer(dev, kSegmentSize, 2, 1, elasticSend));
        ASSERT_MPI_HELPER(createMixedMultiSegmentBuffer(dev, kSegmentSize, 2, 1, elasticRecv));
        auto vmmCleanup = makeScopeGuard([&]() {
            releaseMultiSegmentBuffer(gpuSend);
            releaseMultiSegmentBuffer(gpuRecv);
            releaseMultiSegmentBuffer(elasticSend);
            releaseMultiSegmentBuffer(elasticRecv);
        });
        {
            const bool allocated = gpuSend.totalSize != 0 && gpuRecv.totalSize != 0 &&
                                   elasticSend.totalSize != 0 && elasticRecv.totalSize != 0;
            const std::string why = skipUnlessAllRanksAllocated(
                allocated, "multi-segment VMM allocation unavailable");
            if (!why.empty()) {
                GTEST_SKIP() << why;
                return;
            }
        }

        ASSERT_EQ(gpuSend.totalSize, gpuRecv.totalSize);
        ASSERT_EQ(elasticSend.totalSize, elasticRecv.totalSize);
        ASSERT_EQ(gpuSend.totalSize % sizeof(float), 0u);
        ASSERT_EQ(elasticSend.totalSize % sizeof(float), 0u);
        const size_t gpuCount = gpuSend.totalSize / sizeof(float);
        const size_t elasticCount = elasticSend.totalSize / sizeof(float);
        if (nRanks <= 0 || gpuCount % static_cast<size_t>(nRanks) != 0 ||
            elasticCount % static_cast<size_t>(nRanks) != 0) {
            GTEST_SKIP() << "CE element count is not divisible by nRanks";
            return;
        }

        ncclWindow_t wins[4] = {};
        auto winCleanup = makeScopeGuard([&]() {
            for (ncclWindow_t win : wins) {
                if (win) HIP_EXPECT(ncclCommWindowDeregister(getActiveCommunicator(), win));
            }
        });
        void* ptrs[4] = {gpuSend.vaBase, gpuRecv.vaBase, elasticSend.vaBase, elasticRecv.vaBase};
        size_t sizes[4] = {gpuSend.totalSize, gpuRecv.totalSize, elasticSend.totalSize, elasticRecv.totalSize};
        for (int i = 0; i < 4; ++i) {
            ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowRegister(
                getActiveCommunicator(), ptrs[i], sizes[i], &wins[i], NCCL_WIN_COLL_SYMMETRIC));
            ASSERT_MPI_HELPER(expectWindowSegments(ptrs[i], 2, /*hasSysmem=*/i >= 2));
        }
        if (hierarchical) {
            // ncclHierCeAvailable declines a window whose RMA registration the backend skipped.
            auto* comm = static_cast<ncclComm*>(getActiveCommunicator());
            bool missing = false;
            for (int i = 0; i < 2; ++i) {
                ncclDevrWindow* devrWin = nullptr;
                ASSERT_MPI_EQ(ncclSuccess, ncclDevrFindWindow(comm, ptrs[i], &devrWin));
                missing = missing || ncclDevrGetRmaWin(devrWin, 0) == nullptr;
            }
            if (netPrereq_.Skip(missing, "A GPU window has no RMA registration")) {
                GTEST_SKIP() << "a GPU window has no RMA registration, so hierarchical CE is not selected";
                return;
            }
        }

        auto ceSelected = [&](ncclFunc_t coll, void* send, void* recv, size_t count) {
            int algo = 0, proto = 0, nCh = 0;
            const ncclResult_t res = rcclGetCollImplInfo(
                getActiveCommunicator(), coll, count, ncclFloat32, ncclSum,
                send, recv, /*graphCapturing=*/0, &algo, &proto, &nCh);
            return res == ncclSuccess &&
                   (algo == RCCL_CE_REGISTERED || algo == RCCL_CE_2SHOT || algo == RCCL_CE_SCRATCH);
        };
        auto expectRejected = [&](ncclFunc_t coll, size_t gpuQueryCount, size_t elasticQueryCount,
                                  const char* name) {
            EXPECT_TRUE(ceSelected(coll, gpuSend.vaBase, gpuRecv.vaBase, gpuQueryCount))
                << name << ": GPU multi-segment window did not select CE";
            EXPECT_FALSE(ceSelected(coll, elasticSend.vaBase, elasticRecv.vaBase, elasticQueryCount))
                << name << ": CE selected an elastic window";
        };

        const size_t gpuSlice = gpuCount / static_cast<size_t>(nRanks);
        const size_t elasticSlice = elasticCount / static_cast<size_t>(nRanks);
        expectRejected(ncclFuncAllGather, gpuSlice, elasticSlice, "AllGather");
        // Hierarchical AlltoAll also needs RMA puts to every rank.
        const bool alltoAllEligible =
            !hierarchical || static_cast<ncclComm*>(getActiveCommunicator())->rmaBaseStride == 1;
        if (alltoAllEligible && (nRanks < 8 || isCeAlltoAllDispatchConfigured()))
            expectRejected(ncclFuncAlltoAll, gpuSlice, elasticSlice, "AlltoAll");
        if (!hierarchical && isCeAllReduceDispatchConfigured())
            expectRejected(ncclFuncAllReduce, gpuCount, elasticCount, "AllReduce");
    }
};

#endif // MPI_TESTS_ENABLED
#endif // RCCL_TEST_MULTISEGMENT_TEST_FIXTURE_HPP
