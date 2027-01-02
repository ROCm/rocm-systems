/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Tests for ncclLaunchPrepare/ncclLaunchKernel doneEvent stream-ordering.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/DeviceBufferHelpers.hpp"
#include "common/Fp8WidenTestHelpers.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/ResourceGuards.hpp"
#include "common/TestChecks.hpp"

namespace RcclUnitTesting
{

// Isolated child pays full HIP init + up to kDoneEventTimeoutSeconds for the
// collective work. A hang (missing doneEvent edge) is caught by SIGKILL here.
static constexpr int kDoneEventTimeoutSeconds = 90;

// 4 MiB per device — large enough for real GPU work; the ordering race is a
// CPU-side scheduler decision independent of transfer volume.
static constexpr size_t kBufferBytes = 4ull * 1024 * 1024;
static constexpr size_t kElemCount   = kBufferBytes / sizeof(float);

// 20 alternating-stream launches suffice: the missing doneEvent edge fires on
// iteration 1 (first stream flip) and produces a detectable hang or wrong sum.
static constexpr int kIterations = 20;

// Cap on communicators/GPUs used by single-node tests.
static constexpr int kMaxGpus = 8;

// Streams created between destroying one stream and creating its replacement, so the replacement
// cannot draw the freed handle and the stream-change branch is reached. One is enough: an idle
// stream's refcount hits zero inside hipStreamDestroy, so clr deletes it there and the decoy takes
// that address. Verified over 100 runs; more decoys only slow the failure path down.
static constexpr int kDecoyStreams = 1;

class DoneEventOrdering : public ::testing::Test
{
    // All work runs under process isolation; no fixture setup/teardown.
};

// Helper: nIterations ungrouped alternating-stream AllReduces, no intermediate sync.
static void runAlternatingStreamAllReduces(int nGpus, int nIterations)
{
    std::vector<int> devices(nGpus);
    std::iota(devices.begin(), devices.end(), 0);

    // --- communicator init ---
    std::vector<ncclComm_t> comms(nGpus, nullptr);
    {
        ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
        ASSERT_EQ(res, ncclSuccess) << "ncclCommInitAll: " << ncclGetErrorString(res);
    }
    // RAII: destroy all communicators on scope exit regardless of assertion failures.
    std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
    commGuards.reserve(nGpus);
    for(int i = 0; i < nGpus; ++i)
        commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

    // --- per-device streams and buffers ---
    std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamAGuards, streamBGuards;
    std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
    streamAGuards.reserve(nGpus);
    streamBGuards.reserve(nGpus);
    sendbufGuards.reserve(nGpus);
    recvbufGuards.reserve(nGpus);

    // Keep raw pointers for RCCL calls (guards own the lifetime).
    std::vector<hipStream_t> streamA(nGpus, nullptr);
    std::vector<hipStream_t> streamB(nGpus, nullptr);
    std::vector<float*>      sendbuf(nGpus, nullptr);
    std::vector<float*>      recvbuf(nGpus, nullptr);

    for(int i = 0; i < nGpus; ++i)
    {
        HIP_CHECK(hipSetDevice(devices[i]));

        HIP_CHECK(hipStreamCreate(&streamA[i]));
        streamAGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamA[i]));

        HIP_CHECK(hipStreamCreate(&streamB[i]));
        streamBGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamB[i]));

        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
        sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));

        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
        recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

        // Fill sendbuf with (i+1); out-of-place AllReduce never writes sendbuf,
        // so the value is stable across all nIterations launches.
        HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
            sendbuf[i], kElemCount,
            [i](size_t) { return static_cast<float>(i + 1); }));
        HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i], kElemCount));
    }

    // AllReduce-sum of (r+1) over ranks 0..nGpus-1 == nGpus*(nGpus+1)/2.
    // All terms are exactly representable; the sum is too, so strict == is safe.
    const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

    // Back-to-back ungrouped launches, alternating stream every iteration, with
    // NO synchronize in between. Ungrouped keeps planner->numStreams == 1
    // (fast path); the flip forces the lastStreamTag != ncclStreamTag(launchStream)
    // doneEvent edge on every launch from iteration 1 onward.
    for(int iter = 0; iter < nIterations; ++iter)
    {
        for(int i = 0; i < nGpus; ++i)
        {
            hipStream_t  stream = (iter & 1) ? streamB[i] : streamA[i];
            ncclResult_t res    = ncclAllReduce(
                sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum, comms[i], stream);
            ASSERT_EQ(res, ncclSuccess)
                << "ncclAllReduce failed iter=" << iter << " rank=" << i << ": "
                << ncclGetErrorString(res);
        }
    }

    // Synchronize once at the very end. If the ordering edge is missing this
    // either deadlocks (caught by withTimeout) or produces a wrong sum (caught below).
    for(int i = 0; i < nGpus; ++i)
    {
        HIP_CHECK(hipSetDevice(devices[i]));
        HIP_CHECK(hipStreamSynchronize(streamA[i]));
        HIP_CHECK(hipStreamSynchronize(streamB[i]));
    }

    // Correctness check via verifyBufferData.
    for(int i = 0; i < nGpus; ++i)
    {
        size_t firstErrIdx = 0;
        float  firstExpVal = 0.0f;
        float  firstActVal = 0.0f;
        bool   ok          = RCCLTestHelpers::verifyBufferData<float>(
            recvbuf[i],
            kElemCount,
            [expected](size_t) { return expected; },
            kElemCount,
            0.0,   // exact match; all values are exactly-representable integers
            &firstErrIdx,
            &firstExpVal,
            &firstActVal);
        EXPECT_TRUE(ok)
            << "rank " << i << ": AllReduce wrong at index " << firstErrIdx
            << " expected " << firstExpVal << " got " << firstActVal;
    }
    // Guards destroy streams, buffers, and comms on scope exit.
}

// Ungrouped alternating-stream AllReduces — tests the doneEvent edge taken on every lastStreamTag change.
TEST_F(DoneEventOrdering, FastPathStreamAlternation)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "FastPathStreamAlternation",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;
                runAlternatingStreamAllReduces(nGpus, kIterations);
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}

// Two ncclCommDestroy+ncclCommInitAll reinit cycles, each followed by alternating-stream AllReduces.
TEST_F(DoneEventOrdering, PostReinitStreamAlternation)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "PostReinitStreamAlternation",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);

                // Per-device streams and buffers (live for the whole test).
                std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamAGuards, streamBGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
                streamAGuards.reserve(nGpus);
                streamBGuards.reserve(nGpus);
                sendbufGuards.reserve(nGpus);
                recvbufGuards.reserve(nGpus);

                std::vector<hipStream_t> streamA(nGpus, nullptr);
                std::vector<hipStream_t> streamB(nGpus, nullptr);
                std::vector<float*>      sendbuf(nGpus, nullptr);
                std::vector<float*>      recvbuf(nGpus, nullptr);

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamCreate(&streamA[i]));
                    streamAGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamA[i]));
                    HIP_CHECK(hipStreamCreate(&streamB[i]));
                    streamBGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamB[i]));

                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
                    sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
                    recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

                    HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                        sendbuf[i], kElemCount,
                        [i](size_t) { return static_cast<float>(i + 1); }));
                }

                const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

                // Simulate checkpoint/restore: init → work → destroy → reinit → work.
                // Two reinit cycles to exercise that lastStreamTag resets to 0 on each
                // ncclCommInitAll and the doneEvent edge fires on first flip.
                for(int cycle = 0; cycle < 2; ++cycle)
                {
                    std::vector<ncclComm_t> comms(nGpus, nullptr);
                    {
                        ncclResult_t res =
                            ncclCommInitAll(comms.data(), nGpus, devices.data());
                        ASSERT_EQ(res, ncclSuccess)
                            << "cycle " << cycle
                            << " ncclCommInitAll: " << ncclGetErrorString(res);
                    }
                    std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                    commGuards.reserve(nGpus);
                    for(int i = 0; i < nGpus; ++i)
                        commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                    // Zero recvbuf before each cycle.
                    for(int i = 0; i < nGpus; ++i)
                        HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(
                            recvbuf[i], kElemCount));

                    // Two alternating-stream launches: iter=0 → streamA (sets lastStreamTag),
                    // iter=1 → streamB (fires the doneEvent edge — the critical path).
                    for(int iter = 0; iter < 2; ++iter)
                    {
                        for(int i = 0; i < nGpus; ++i)
                        {
                            hipStream_t  stream = (iter & 1) ? streamB[i] : streamA[i];
                            ncclResult_t res    = ncclAllReduce(
                                sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                                comms[i], stream);
                            ASSERT_EQ(res, ncclSuccess)
                                << "cycle " << cycle << " iter " << iter << " rank " << i
                                << ": " << ncclGetErrorString(res);
                        }
                    }

                    // Synchronize before verify and before commGuards destroy the comms.
                    for(int i = 0; i < nGpus; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices[i]));
                        HIP_CHECK(hipStreamSynchronize(streamA[i]));
                        HIP_CHECK(hipStreamSynchronize(streamB[i]));
                    }

                    for(int i = 0; i < nGpus; ++i)
                    {
                        size_t errIdx = 0;
                        float  expVal = 0.0f, actVal = 0.0f;
                        bool   ok = RCCLTestHelpers::verifyBufferData<float>(
                            recvbuf[i], kElemCount,
                            [expected](size_t) { return expected; },
                            kElemCount, 0.0, &errIdx, &expVal, &actVal);
                        EXPECT_TRUE(ok)
                            << "cycle " << cycle << " rank " << i
                            << ": wrong at index " << errIdx
                            << " expected " << expVal << " got " << actVal;
                    }
                    // commGuards destroy all comms at end of loop body (simulating checkpoint).
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}

// Negative control: same stream every iteration, no doneEvent edge triggered.
TEST_F(DoneEventOrdering, SameStreamBaseline)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "SameStreamBaseline",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);

                std::vector<ncclComm_t> comms(nGpus, nullptr);
                {
                    ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
                    ASSERT_EQ(res, ncclSuccess) << ncclGetErrorString(res);
                }
                std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                commGuards.reserve(nGpus);
                for(int i = 0; i < nGpus; ++i)
                    commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
                streamGuards.reserve(nGpus);
                sendbufGuards.reserve(nGpus);
                recvbufGuards.reserve(nGpus);

                std::vector<hipStream_t> streams(nGpus, nullptr);
                std::vector<float*>      sendbuf(nGpus, nullptr);
                std::vector<float*>      recvbuf(nGpus, nullptr);

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamCreate(&streams[i]));
                    streamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streams[i]));

                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
                    sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
                    recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

                    HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                        sendbuf[i], kElemCount,
                        [i](size_t) { return static_cast<float>(i + 1); }));
                    HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i], kElemCount));
                }

                const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

                for(int iter = 0; iter < kIterations; ++iter)
                {
                    for(int i = 0; i < nGpus; ++i)
                    {
                        ncclResult_t res = ncclAllReduce(
                            sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                            comms[i], streams[i]);
                        ASSERT_EQ(res, ncclSuccess)
                            << "iter=" << iter << " rank=" << i << ": "
                            << ncclGetErrorString(res);
                    }
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamSynchronize(streams[i]));
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    size_t errIdx = 0;
                    float  expVal = 0.0f, actVal = 0.0f;
                    bool   ok = RCCLTestHelpers::verifyBufferData<float>(
                        recvbuf[i], kElemCount,
                        [expected](size_t) { return expected; },
                        kElemCount, 0.0, &errIdx, &expVal, &actVal);
                    EXPECT_TRUE(ok)
                        << "SameStream rank " << i << ": wrong at index " << errIdx
                        << " expected " << expVal << " got " << actVal;
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}

// Alternating-stream AllReduces wrapped in ncclGroupStart/End — verifies group calls don't break doneEvent ordering.
TEST_F(DoneEventOrdering, GroupedPathBaseline)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "GroupedPathBaseline",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);

                std::vector<ncclComm_t> comms(nGpus, nullptr);
                {
                    ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
                    ASSERT_EQ(res, ncclSuccess) << ncclGetErrorString(res);
                }
                std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                commGuards.reserve(nGpus);
                for(int i = 0; i < nGpus; ++i)
                    commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamAGuards, streamBGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
                streamAGuards.reserve(nGpus);
                streamBGuards.reserve(nGpus);
                sendbufGuards.reserve(nGpus);
                recvbufGuards.reserve(nGpus);

                std::vector<hipStream_t> streamA(nGpus, nullptr);
                std::vector<hipStream_t> streamB(nGpus, nullptr);
                std::vector<float*>      sendbuf(nGpus, nullptr);
                std::vector<float*>      recvbuf(nGpus, nullptr);

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamCreate(&streamA[i]));
                    streamAGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamA[i]));
                    HIP_CHECK(hipStreamCreate(&streamB[i]));
                    streamBGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamB[i]));

                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
                    sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
                    recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

                    HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                        sendbuf[i], kElemCount,
                        [i](size_t) { return static_cast<float>(i + 1); }));
                    HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i], kElemCount));
                }

                const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

                // Each iteration: all ranks enqueued inside one ncclGroupStart/End.
                // Each comm still sees numStreams == 1 (one stream per comm per iteration),
                // so the fast launch path and doneEvent ordering logic still run.
                for(int iter = 0; iter < kIterations; ++iter)
                {
                    ncclGroupStart();
                    for(int i = 0; i < nGpus; ++i)
                    {
                        hipStream_t  stream = (iter & 1) ? streamB[i] : streamA[i];
                        ncclResult_t res    = ncclAllReduce(
                            sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                            comms[i], stream);
                        ASSERT_EQ(res, ncclSuccess)
                            << "iter=" << iter << " rank=" << i << ": "
                            << ncclGetErrorString(res);
                    }
                    ncclResult_t endRes = ncclGroupEnd();
                    ASSERT_EQ(endRes, ncclSuccess)
                        << "ncclGroupEnd iter=" << iter << ": " << ncclGetErrorString(endRes);
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamSynchronize(streamA[i]));
                    HIP_CHECK(hipStreamSynchronize(streamB[i]));
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    size_t errIdx = 0;
                    float  expVal = 0.0f, actVal = 0.0f;
                    bool   ok = RCCLTestHelpers::verifyBufferData<float>(
                        recvbuf[i], kElemCount,
                        [expected](size_t) { return expected; },
                        kElemCount, 0.0, &errIdx, &expVal, &actVal);
                    EXPECT_TRUE(ok)
                        << "Grouped rank " << i << ": wrong at index " << errIdx
                        << " expected " << expVal << " got " << actVal;
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}

// An ungrouped AllReduce held back on stream A, then one group on streams B and C of the same comm. The group must
// stay behind the first AllReduce, which only doneEvent covers, so B may not finish while A is still held. The same
// holds when A captures another AllReduce into a graph in between.
TEST_F(DoneEventOrdering, MultiStreamGroupFollowsPendingLaunch)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    auto config = [](const char* name, bool capture) {
        return ProcessIsolatedTestRunner::TestConfig(
            name,
            [capture]()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;
                for(int i = 0; i < nGpus; ++i)
                {
                    int canWait = 0;
                    HIP_CHECK(hipDeviceGetAttribute(&canWait, hipDeviceAttributeCanUseStreamWaitValue, i));
                    if(!canWait)
                        GTEST_SKIP() << "Requires hipStreamWaitValue32";
                }

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);
                std::vector<ncclComm_t> comms(nGpus, nullptr);
                {
                    ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
                    ASSERT_EQ(res, ncclSuccess) << ncclGetErrorString(res);
                }
                std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                for(int i = 0; i < nGpus; ++i)
                    commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                constexpr int kStreams = 3;
                std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> bufGuards;
                std::vector<std::vector<hipStream_t>> stream(nGpus, std::vector<hipStream_t>(kStreams));
                std::vector<std::vector<float*>>      sendbuf(nGpus, std::vector<float*>(kStreams));
                std::vector<std::vector<float*>>      recvbuf(nGpus, std::vector<float*>(kStreams));
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    for(int s = 0; s < kStreams; ++s)
                    {
                        HIP_CHECK(hipStreamCreate(&stream[i][s]));
                        streamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(stream[i][s]));
                        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i][s]), kBufferBytes));
                        bufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i][s]));
                        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i][s]), kBufferBytes));
                        bufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i][s]));
                        HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                            sendbuf[i][s], kElemCount,
                            [i, s](size_t) { return static_cast<float>((i + 1) * (s + 1)); }));
                        HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i][s], kElemCount));
                    }
                }

                auto launch = [&](int i, int s) {
                    ncclResult_t res = ncclAllReduce(sendbuf[i][s], recvbuf[i][s], kElemCount, ncclFloat, ncclSum,
                                                     comms[i], stream[i][s]);
                    EXPECT_EQ(res, ncclSuccess) << "rank " << i << " stream " << s << ": " << ncclGetErrorString(res);
                };

                // Warm up, so that connection setup and first-use costs are not part of the check below.
                for(int i = 0; i < nGpus; ++i) launch(i, 0);
                for(int i = 0; i < nGpus; ++i) HIP_CHECK(hipStreamSynchronize(stream[i][0]));

                int32_t* gate = nullptr;
                HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&gate), sizeof(*gate),
                                        hipHostMallocMapped | hipHostMallocCoherent));
                __atomic_store_n(gate, 0, __ATOMIC_RELEASE);
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    void* devGate = nullptr;
                    HIP_CHECK(hipHostGetDevicePointer(&devGate, gate, 0));
                    HIP_CHECK(hipStreamWaitValue32(stream[i][0], devGate, 1, hipStreamWaitValueEq, 0xffffffff));
                }
                for(int i = 0; i < nGpus; ++i) launch(i, 0);
                if(capture)
                {
                    for(int i = 0; i < nGpus; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices[i]));
                        HIP_CHECK(hipStreamBeginCapture(stream[i][0], hipStreamCaptureModeThreadLocal));
                    }
                    for(int i = 0; i < nGpus; ++i) launch(i, 0);
                }
                EXPECT_EQ(ncclGroupStart(), ncclSuccess);
                for(int i = 0; i < nGpus; ++i)
                    for(int s = 1; s < kStreams; ++s) launch(i, s);
                EXPECT_EQ(ncclGroupEnd(), ncclSuccess);
                for(int i = 0; capture && i < nGpus; ++i)
                {
                    hipGraph_t graph = nullptr;
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamEndCapture(stream[i][0], &graph));
                    HIP_CHECK(hipGraphDestroy(graph));
                }

                // Without the edge nothing holds the group back and it finishes within milliseconds.
                bool       overtook = false;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while(!overtook && std::chrono::steady_clock::now() < deadline)
                    for(int i = 0; i < nGpus; ++i) overtook |= hipStreamQuery(stream[i][1]) == hipSuccess;
                EXPECT_FALSE(overtook) << "the group finished before the AllReduce launched ahead of it could start";

                __atomic_store_n(gate, 1, __ATOMIC_RELEASE);
                for(int i = 0; i < nGpus; ++i)
                    for(int s = 0; s < kStreams; ++s) HIP_CHECK(hipStreamSynchronize(stream[i][s]));
                HIP_CHECK(hipHostFree(gate));

                for(int i = 0; i < nGpus; ++i)
                {
                    for(int s = 0; s < kStreams; ++s)
                    {
                        const float expected = static_cast<float>((s + 1) * nGpus * (nGpus + 1) / 2);
                        size_t      errIdx   = 0;
                        float       expVal = 0.0f, actVal = 0.0f;
                        EXPECT_TRUE(RCCLTestHelpers::verifyBufferData<float>(
                            recvbuf[i][s], kElemCount, [expected](size_t) { return expected; }, kElemCount, 0.0,
                            &errIdx, &expVal, &actVal))
                            << "rank " << i << " stream " << s << ": wrong at index " << errIdx << " expected "
                            << expVal << " got " << actVal;
                    }
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds));
    };
    RUN_ISOLATED_TESTS_WITH_OPTIONS(options, config("MultiStreamGroupFollowsPendingLaunch", false),
                                    config("MultiStreamGroupFollowsPendingLaunchAcrossCapture", true));
}

// Default stream first, named stream second. Tests the default-stream tag (1) vs the no-launch sentinel (0).
TEST_F(DoneEventOrdering, DefaultStreamToNamedStream)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "DefaultStreamToNamedStream",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);

                std::vector<ncclComm_t> comms(nGpus, nullptr);
                {
                    ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
                    ASSERT_EQ(res, ncclSuccess) << ncclGetErrorString(res);
                }
                std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                commGuards.reserve(nGpus);
                for(int i = 0; i < nGpus; ++i)
                    commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                std::vector<RCCLTestGuards::HipStreamAutoGuard>    namedStreamGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
                namedStreamGuards.reserve(nGpus);
                sendbufGuards.reserve(nGpus);
                recvbufGuards.reserve(nGpus);

                std::vector<hipStream_t> namedStream(nGpus, nullptr);
                std::vector<float*>      sendbuf(nGpus, nullptr);
                std::vector<float*>      recvbuf(nGpus, nullptr);

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamCreate(&namedStream[i]));
                    namedStreamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(namedStream[i]));

                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
                    sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
                    recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

                    HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                        sendbuf[i], kElemCount,
                        [i](size_t) { return static_cast<float>(i + 1); }));
                    HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i], kElemCount));
                }

                const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

                // Launch 1: default stream (nullptr) — sets lastStreamTag = ncclStreamTag(nullptr) == 1.
                for(int i = 0; i < nGpus; ++i)
                {
                    ncclResult_t res = ncclAllReduce(
                        sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                        comms[i], nullptr);
                    ASSERT_EQ(res, ncclSuccess)
                        << "default-stream AllReduce rank=" << i << ": "
                        << ncclGetErrorString(res);
                }

                // Launch 2: named stream — ncclLaunchPrepare detects tag 1 != ncclStreamTag(namedStream) and waits
                // on doneEvent, which ncclLaunchKernel already recorded on the default stream during launch 1.
                for(int i = 0; i < nGpus; ++i)
                {
                    ncclResult_t res = ncclAllReduce(
                        sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                        comms[i], namedStream[i]);
                    ASSERT_EQ(res, ncclSuccess)
                        << "named-stream AllReduce rank=" << i << ": "
                        << ncclGetErrorString(res);
                }

                // Synchronize both streams before verifying.
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamSynchronize(0));
                    HIP_CHECK(hipStreamSynchronize(namedStream[i]));
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    size_t errIdx = 0;
                    float  expVal = 0.0f, actVal = 0.0f;
                    bool   ok = RCCLTestHelpers::verifyBufferData<float>(
                        recvbuf[i], kElemCount,
                        [expected](size_t) { return expected; },
                        kElemCount, 0.0, &errIdx, &expVal, &actVal);
                    EXPECT_TRUE(ok)
                        << "DefaultToNamed rank " << i << ": wrong at index " << errIdx
                        << " expected " << expVal << " got " << actVal;
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}

// kIterations same-stream AllReduces then a single stream switch — tests the wait-on-doneEvent edge at the change.
TEST_F(DoneEventOrdering, SameStreamThenSwitch)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "SameStreamThenSwitch",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);

                std::vector<ncclComm_t> comms(nGpus, nullptr);
                {
                    ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
                    ASSERT_EQ(res, ncclSuccess) << ncclGetErrorString(res);
                }
                std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                commGuards.reserve(nGpus);
                for(int i = 0; i < nGpus; ++i)
                    commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamAGuards, streamBGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
                streamAGuards.reserve(nGpus);
                streamBGuards.reserve(nGpus);
                sendbufGuards.reserve(nGpus);
                recvbufGuards.reserve(nGpus);

                std::vector<hipStream_t> streamA(nGpus, nullptr);
                std::vector<hipStream_t> streamB(nGpus, nullptr);
                std::vector<float*>      sendbuf(nGpus, nullptr);
                std::vector<float*>      recvbuf(nGpus, nullptr);

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamCreate(&streamA[i]));
                    streamAGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamA[i]));
                    HIP_CHECK(hipStreamCreate(&streamB[i]));
                    streamBGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamB[i]));

                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
                    sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
                    recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

                    HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                        sendbuf[i], kElemCount,
                        [i](size_t) { return static_cast<float>(i + 1); }));
                    HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i], kElemCount));
                }

                const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

                // Phase 1: kIterations AllReduces all on streamA with NO synchronize.
                // Mirrors the real training-loop pattern (many collectives on one stream).
                for(int iter = 0; iter < kIterations; ++iter)
                {
                    for(int i = 0; i < nGpus; ++i)
                    {
                        ncclResult_t res = ncclAllReduce(
                            sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                            comms[i], streamA[i]);
                        ASSERT_EQ(res, ncclSuccess)
                            << "phase1 iter=" << iter << " rank=" << i << ": "
                            << ncclGetErrorString(res);
                    }
                }

                // Phase 2: single AllReduce on streamB per communicator — the stream switch.
                // ncclLaunchPrepare detects the change and waits on doneEvent from streamB.
                // Without that edge, streamB starts while streamA's kernels are still in
                // flight, producing a wrong sum or a hang.
                for(int i = 0; i < nGpus; ++i)
                {
                    ncclResult_t res = ncclAllReduce(
                        sendbuf[i], recvbuf[i], kElemCount, ncclFloat, ncclSum,
                        comms[i], streamB[i]);
                    ASSERT_EQ(res, ncclSuccess)
                        << "phase2 rank=" << i << ": " << ncclGetErrorString(res);
                }

                // Synchronize both streams before verifying.
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamSynchronize(streamA[i]));
                    HIP_CHECK(hipStreamSynchronize(streamB[i]));
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    size_t errIdx = 0;
                    float  expVal = 0.0f, actVal = 0.0f;
                    bool   ok = RCCLTestHelpers::verifyBufferData<float>(
                        recvbuf[i], kElemCount,
                        [expected](size_t) { return expected; },
                        kElemCount, 0.0, &errIdx, &expVal, &actVal);
                    EXPECT_TRUE(ok)
                        << "SameStreamThenSwitch rank " << i << ": wrong at index " << errIdx
                        << " expected " << expVal << " got " << actVal;
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}

// Communicator outlives the stream it last launched on. Destroying that stream and then
// issuing a collective on a fresh one must not touch the dead handle (ROCM-29677).
TEST_F(DoneEventOrdering, StreamDestroyedThenSwitch)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        ProcessIsolatedTestRunner::TestConfig(
            "StreamDestroyedThenSwitch",
            []()
            {
                int devCount = 0;
                HIP_CHECK(hipGetDeviceCount(&devCount));
                const int nGpus = std::min(devCount, kMaxGpus);
                if(nGpus < 2)
                    GTEST_SKIP() << "Requires >= 2 GPUs; found " << devCount;

                std::vector<int> devices(nGpus);
                std::iota(devices.begin(), devices.end(), 0);

                std::vector<ncclComm_t> comms(nGpus, nullptr);
                {
                    ncclResult_t res = ncclCommInitAll(comms.data(), nGpus, devices.data());
                    ASSERT_EQ(res, ncclSuccess) << ncclGetErrorString(res);
                }
                std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
                commGuards.reserve(nGpus);
                for(int i = 0; i < nGpus; ++i)
                    commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

                std::vector<RCCLTestGuards::HipStreamAutoGuard>    decoyGuards, streamBGuards;
                std::vector<RCCLTestGuards::DeviceBufferAutoGuard> sendbufGuards, recvbufGuards;
                decoyGuards.reserve(static_cast<size_t>(nGpus) * kDecoyStreams);
                streamBGuards.reserve(nGpus);
                sendbufGuards.reserve(nGpus);
                recvbufGuards.reserve(nGpus);

                // streamA is destroyed mid-test on purpose, so it is not RAII-guarded.
                std::vector<hipStream_t> streamA(nGpus, nullptr);
                std::vector<hipStream_t> streamB(nGpus, nullptr);
                std::vector<float*>      sendbuf(nGpus, nullptr);
                std::vector<float*>      recvbuf(nGpus, nullptr);

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamCreate(&streamA[i]));

                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), kBufferBytes));
                    sendbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
                    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), kBufferBytes));
                    recvbufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));

                    HIP_CHECK(RCCLTestHelpers::initializeBufferWithPattern<float>(
                        sendbuf[i], kElemCount,
                        [i](size_t) { return static_cast<float>(i + 1); }));
                    HIP_CHECK(RCCLTestHelpers::zeroInitializeBuffer<float>(recvbuf[i], kElemCount));
                }

                const float expected = static_cast<float>(nGpus * (nGpus + 1) / 2);

                // Phase 1: kIterations collectives on streamA to match the training-loop pattern,
                // then drain so the destroy below is clean.
                for(int iter = 0; iter < kIterations; ++iter)
                {
                    for(int i = 0; i < nGpus; ++i)
                    {
                        ncclResult_t res = ncclAllReduce(sendbuf[i], recvbuf[i], kElemCount,
                                                         ncclFloat, ncclSum, comms[i], streamA[i]);
                        ASSERT_EQ(res, ncclSuccess)
                            << "phase1 iter=" << iter << " rank=" << i << ": "
                            << ncclGetErrorString(res);
                    }
                }
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamSynchronize(streamA[i]));
                }

                // Each communicator now holds streamA's identity. Destroy it; the comm lives on.
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamDestroy(streamA[i]));
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    for(int k = 0; k < kDecoyStreams; ++k)
                    {
                        hipStream_t decoy = nullptr;
                        HIP_CHECK(hipStreamCreate(&decoy));
                        decoyGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(decoy));
                    }
                    HIP_CHECK(hipStreamCreate(&streamB[i]));
                    streamBGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamB[i]));
                }

                // Phase 2: the stream change. Before the fix this recorded doneEvent on the
                // destroyed streamA and returned ncclUnhandledCudaError, or segfaulted.
                for(int i = 0; i < nGpus; ++i)
                {
                    ncclResult_t res = ncclAllReduce(sendbuf[i], recvbuf[i], kElemCount,
                                                     ncclFloat, ncclSum, comms[i], streamB[i]);
                    ASSERT_EQ(res, ncclSuccess)
                        << "phase2 rank=" << i << ": " << ncclGetErrorString(res);
                }
                for(int i = 0; i < nGpus; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices[i]));
                    HIP_CHECK(hipStreamSynchronize(streamB[i]));
                }

                for(int i = 0; i < nGpus; ++i)
                {
                    size_t errIdx = 0;
                    float  expVal = 0.0f, actVal = 0.0f;
                    bool   ok = RCCLTestHelpers::verifyBufferData<float>(
                        recvbuf[i], kElemCount,
                        [expected](size_t) { return expected; },
                        kElemCount, 0.0, &errIdx, &expVal, &actVal);
                    EXPECT_TRUE(ok)
                        << "StreamDestroyedThenSwitch rank " << i << ": wrong at index " << errIdx
                        << " expected " << expVal << " got " << actVal;
                }
            })
            .withNumGpus(kMaxGpus)
            .withEnvironment({{"NCCL_DEBUG", "WARN"}})
            .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds)));
}


// --- fp8 ReduceScatter widened to float (AICOMRCCL-4020) -------------------------------------------------------
// With RCCL_FP8_RS_WIDEN_MIN_RANKS=3 (set by Fp8WidenTest::logEnv), an ungrouped fp8 Sum/Avg ReduceScatter on 3 or more
// ranks sums in float and narrows once. All ranks live in this one process, so it is the flat path (widen, float
// ReduceScatter, narrow; the two-level path needs one rank per process). Every step must stay inside the
// communicator's stream ordering, like any other collective: the widen must wait for the previous collective when the
// stream changes, and the next collective must wait for the narrow. The test checks
// every output element against a host reference, and reads RCCL's own COLL log to check that every call took the
// widened path (DDA is off so it cannot take the call instead).

enum class Fp8WidenData
{
    Mixed,         // inputs that vary with rank, destination, element and iteration; Sum and Avg alternate
    AvgUnderflow,  // every rank sends nRanks * (half the smallest subnormal); Avg only
    SumOverflow,   // every rank sends the largest finite value; Sum only. Expects NaN (infinity for OCP e5m2)
    AvgTie,        // 7 ranks (e5m2): rank 0 sends 0.875, the others 1.75. The exact average 1.625 is a tie, which rounds
                   // to even, 1.5. A multiply by the rounded float 1/7 gives 1.6250001 and 1.75; Avg must divide.
};

struct Fp8WidenCase
{
    ncclDataType_t type;
    bool           inPlace;
    size_t         count; // fp8 elements per rank slice
    Fp8WidenData   data = Fp8WidenData::Mixed;
    // Negative control: widening is left off, so the calls run on the fp8 ring and must miss the exact reference.
    bool           ringControl = false;
    int            nRanks      = 0; // 0: every GPU, up to kMaxGpus
};

// Mixed data: rank r's value for element k of the slice that goes to rank dest in iteration iter is 0.5, 1, 1.5 or 2,
// picked by a hash, so the exact sums differ across elements, destinations and iterations, and every partial sum is
// exact in float. A wrong index in the widen kernel, or one call reading another call's scratch, changes the result.
// The value depends on k only through k % kInputPeriod, which keeps the host reference small.
static constexpr int kInputPeriod = 61;
static double fp8WidenInput(int r, int dest, size_t k, int iter)
{
    uint32_t h = uint32_t(r) * 0x9E3779B1u ^ uint32_t(dest) * 0x85EBCA77u ^
                 uint32_t(k % kInputPeriod) * 0xC2B2AE3Du ^ uint32_t(iter) * 0x27D4EB2Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return 0.5 * double(1 + h % 4);
}

static ncclRedOp_t fp8WidenOp(const Fp8WidenCase& tc, int iter)
{
    switch(tc.data)
    {
    case Fp8WidenData::AvgUnderflow:
    case Fp8WidenData::AvgTie: return ncclAvg;
    case Fp8WidenData::SumOverflow: return ncclSum;
    default: return ((iter / 2) & 1) ? ncclAvg : ncclSum;
    }
}

static void runAlternatingStreamFp8ReduceScatters(int nGpus, int nIterations, const Fp8WidenCase& tc)
{
    const bool   e5m2  = tc.type == ncclFloat8e5m2;
    const size_t count = tc.count;
    const bool   pow2  = (nGpus & (nGpus - 1)) == 0;

    std::vector<int> devices(nGpus);
    std::iota(devices.begin(), devices.end(), 0);
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, devices[0]));
    const bool fnuz = Fp8WidenTest::deviceIsFnuz(prop.gcnArchName);

    // AvgUnderflow: every rank sends x, so the average is x itself, but x/nRanks is exactly half the smallest subnormal,
    // which the fp8 ring's prescale rounds to 0. Only a power-of-two rank count makes x itself an fp8 value.
    if(tc.data == Fp8WidenData::AvgUnderflow && !pow2)
        GTEST_SKIP() << "the avg underflow case needs a power-of-two rank count; have " << nGpus;
    // Below 8 ranks the Mixed sums (multiples of 0.5 up to 2 * nRanks) fit e4m3 exactly, so the ring is exact too.
    if(tc.ringControl && nGpus < 8)
        GTEST_SKIP() << "the fp8 ring control needs 8 ranks; have " << nGpus;
    // SumOverflow: the widened path narrows without saturation, so an overflow stays visible (NaN, or infinity for OCP
    // e5m2) to amax tracking and loss scaling. RCCL's software fp8 types, used where HIP has none, clip instead.
    if(tc.data == Fp8WidenData::SumOverflow && !Fp8WidenTest::deviceNarrowsWithoutSaturation(prop.gcnArchName))
        GTEST_SKIP() << prop.gcnArchName << " uses RCCL's software fp8 types, which clip on overflow";
    const double constant = tc.data == Fp8WidenData::AvgUnderflow ? nGpus * Fp8WidenTest::halfMinSubnormal(e5m2, fnuz)
                          : tc.data == Fp8WidenData::SumOverflow  ? Fp8WidenTest::maxFinite(e5m2, fnuz)
                                                                  : 0.0;
    auto input = [&](int r, int dest, size_t k, int iter) {
        if(tc.data == Fp8WidenData::AvgTie)
            return r == 0 ? 0.875 : 1.75;
        return tc.data == Fp8WidenData::Mixed ? fp8WidenInput(r, dest, k, iter) : constant;
    };

    std::vector<ncclComm_t> comms(nGpus, nullptr);
    ASSERT_EQ(ncclSuccess, ncclCommInitAll(comms.data(), nGpus, devices.data()));
    std::vector<RCCLTestGuards::NcclCommAutoGuard> commGuards;
    commGuards.reserve(nGpus);
    for(int i = 0; i < nGpus; ++i)
        commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(comms[i]));

    // One full send buffer per iteration, so in-place calls never overwrite a later iteration's input and every
    // iteration's result is still there to check at the end.
    const size_t sendBytes = count * nGpus;
    std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamGuards;
    std::vector<RCCLTestGuards::DeviceBufferAutoGuard> bufGuards;
    std::vector<hipStream_t> streamA(nGpus), streamB(nGpus);
    std::vector<uint8_t*>    sendbuf(nGpus), recvbuf(nGpus);
    std::vector<uint8_t>     host(sendBytes);
    for(int i = 0; i < nGpus; ++i)
    {
        HIP_CHECK(hipSetDevice(devices[i]));
        HIP_CHECK(hipStreamCreate(&streamA[i]));
        streamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamA[i]));
        HIP_CHECK(hipStreamCreate(&streamB[i]));
        streamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(streamB[i]));
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sendbuf[i]), sendBytes * nIterations));
        bufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(sendbuf[i]));
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recvbuf[i]), count * nIterations));
        bufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(recvbuf[i]));
        for(int iter = 0; iter < nIterations; ++iter)
        {
            for(int dest = 0; dest < nGpus; ++dest)
                for(size_t k = 0; k < count; ++k)
                    host[dest * count + k] = Fp8WidenTest::encode(input(i, dest, k, iter), e5m2, fnuz);
            HIP_CHECK(hipMemcpy(sendbuf[i] + iter * sendBytes, host.data(), sendBytes, hipMemcpyHostToDevice));
        }
        HIP_CHECK(hipMemset(recvbuf[i], 0, count * nIterations));
        HIP_CHECK(hipDeviceSynchronize());
    }

    // Ungrouped, back to back, alternating the stream every iteration with no synchronize in between: each launch
    // from iteration 1 on takes the stream-change path.
    for(int iter = 0; iter < nIterations; ++iter)
    {
        const ncclRedOp_t op = fp8WidenOp(tc, iter);
        for(int i = 0; i < nGpus; ++i)
        {
            uint8_t* send = sendbuf[i] + iter * sendBytes;
            uint8_t* recv = tc.inPlace ? send + i * count : recvbuf[i] + iter * count;
            hipStream_t stream = (iter & 1) ? streamB[i] : streamA[i];
            ASSERT_EQ(ncclSuccess, ncclReduceScatter(send, recv, count, tc.type, op, comms[i], stream))
                << "iter=" << iter << " rank=" << i;
        }
    }
    for(int i = 0; i < nGpus; ++i)
    {
        HIP_CHECK(hipSetDevice(devices[i]));
        HIP_CHECK(hipStreamSynchronize(streamA[i]));
        HIP_CHECK(hipStreamSynchronize(streamB[i]));
    }

    // The reference is the exact sum (or sum / nRanks) rounded to fp8 once; the fp8 ring rounds every partial and
    // misses it. Sum and Avg are bit-exact: avg divides the float sum by nRanks once, and float division is correctly
    // rounded, so an exact average that is an fp8 rounding tie stays a tie.
    // SumOverflow expects the non-saturated overflow value: NaN, or infinity for OCP e5m2.
    std::vector<uint8_t> got(count);
    size_t               distinctWant = 0;
    size_t               totalBad     = 0;
    for(int i = 0; i < nGpus; ++i)
    {
        HIP_CHECK(hipSetDevice(devices[i]));
        for(int iter = 0; iter < nIterations; ++iter)
        {
            const bool avg = fp8WidenOp(tc, iter) == ncclAvg;
            std::vector<uint8_t> want(kInputPeriod);
            for(int kp = 0; kp < kInputPeriod; ++kp)
            {
                double sum = 0.0;
                for(int r = 0; r < nGpus; ++r)
                    sum += Fp8WidenTest::decode(Fp8WidenTest::encode(input(r, i, kp, iter), e5m2, fnuz), e5m2, fnuz);
                want[kp] = tc.data == Fp8WidenData::SumOverflow ? 0
                                                                : Fp8WidenTest::encode(avg ? sum / nGpus : sum, e5m2, fnuz);
            }
            std::vector<uint8_t> sorted = want;
            std::sort(sorted.begin(), sorted.end());
            distinctWant += std::unique(sorted.begin(), sorted.end()) - sorted.begin();
            const uint8_t* src = tc.inPlace ? sendbuf[i] + iter * sendBytes + i * count : recvbuf[i] + iter * count;
            HIP_CHECK(hipMemcpy(got.data(), src, count, hipMemcpyDeviceToHost));
            size_t  bad = 0, first = 0;
            uint8_t firstWant = 0;
            for(size_t k = 0; k < count; ++k)
            {
                bool    ok;
                uint8_t w = 0;
                if(tc.data == Fp8WidenData::SumOverflow)
                {
                    ok = Fp8WidenTest::isOverflow(got[k], e5m2, fnuz);
                }
                else
                {
                    w  = want[k % kInputPeriod];
                    ok = got[k] == w;
                }
                if(!ok && bad++ == 0)
                {
                    first     = k;
                    firstWant = w;
                }
            }
            totalBad += bad;
            if(tc.ringControl)
                continue;
            EXPECT_EQ(0u, bad) << "rank " << i << " iter " << iter << (avg ? " avg" : " sum") << ": " << bad
                               << " of " << count << " wrong, first at " << first << " got 0x" << std::hex
                               << int(got[first]) << " want "
                               << (tc.data == Fp8WidenData::SumOverflow ? std::string("overflow") : std::string("0x"))
                               << int(firstWant);
        }
    }
    // The data must exercise the reference: mixed inputs give many distinct expected values per call.
    if(tc.data == Fp8WidenData::Mixed)
        EXPECT_GT(distinctWant, size_t(2) * nGpus * nIterations) << "the expected values barely vary";
    // The reference must tell the fp8 ring from the float sum.
    if(tc.ringControl)
        EXPECT_GT(totalBad, 0u) << "the fp8 ring matched the exact reference everywhere";
}

// Runs one case in an isolated child with RCCL's COLL log in a file, then checks that every call took the widened path.
static void runFp8WidenCase(const Fp8WidenCase& tc)
{
    int devCount = 0;
    HIP_CHECK(hipGetDeviceCount(&devCount));
    const int nGpus = tc.nRanks > 0 ? tc.nRanks : std::min(devCount, kMaxGpus);
    if(nGpus < 3 || devCount < nGpus)
        GTEST_SKIP() << "need " << std::max(nGpus, 3) << " GPUs for this case; found " << devCount;
    runAlternatingStreamFp8ReduceScatters(nGpus, kIterations, tc);
    if(::testing::Test::HasFatalFailure())
        return;
    const int widened = Fp8WidenTest::countWidenedCalls();
    ASSERT_GE(widened, 0) << "no RCCL debug log";
    EXPECT_EQ(tc.ringControl ? 0 : kIterations * nGpus, widened)
        << (tc.ringControl ? "a call was widened with widening off" : "not every call took the widened fp8 ReduceScatter");
}

static ProcessIsolatedTestRunner::TestConfig fp8WidenConfig(const char* name, Fp8WidenCase tc,
                                                            std::unordered_map<std::string, std::string> env)
{
    for(const auto& kv : Fp8WidenTest::logEnv())
        env.emplace(kv.first, kv.second);
    return ProcessIsolatedTestRunner::TestConfig(name, [tc]() { runFp8WidenCase(tc); })
        .withNumGpus(kMaxGpus)
        .withEnvironment(env)
        .withTimeout(std::chrono::seconds(kDoneEventTimeoutSeconds));
}

// Ungrouped alternating-stream fp8 ReduceScatters on one communicator, Sum and Avg: e4m3 out-of-place, e4m3 in-place
// over several scratch chunks (RCCL_FP8_RS_WIDEN_SCRATCH_MB=1), e5m2 out-of-place, e4m3 with
// RCCL_ADDON_DONE_EVENT_ORDERING=0, which this path must override because its scratch is shared across calls, e4m3 avg
// of inputs the fp8 ring's prescale underflows to 0, e4m3 and e5m2 sums that overflow, which must come back as NaN
// (infinity for OCP e5m2) rather than saturate, an e5m2 average on 7 ranks that is an exact rounding tie (which a
// multiply by the rounded 1/7 gets wrong), and a control with widening off that the fp8 ring must fail.
TEST_F(DoneEventOrdering, Fp8WidenedReduceScatterStreamAlternation)
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        options,
        fp8WidenConfig("Fp8WidenE4m3OutOfPlace", {ncclFloat8e4m3, false, 65536}, {}),
        // Not a multiple of the 1 MiB scratch's chunk, so the last chunk is short.
        fp8WidenConfig("Fp8WidenE4m3InPlaceChunked", {ncclFloat8e4m3, true, 262144 + 17},
                       {{"RCCL_FP8_RS_WIDEN_SCRATCH_MB", "1"}}),
        fp8WidenConfig("Fp8WidenE5m2OutOfPlace", {ncclFloat8e5m2, false, 65536}, {}),
        fp8WidenConfig("Fp8WidenE4m3AddonOrderingOff", {ncclFloat8e4m3, false, 65536},
                       {{"RCCL_ADDON_DONE_EVENT_ORDERING", "0"}}),
        fp8WidenConfig("Fp8WidenE4m3AvgUnderflow", {ncclFloat8e4m3, false, 65536, Fp8WidenData::AvgUnderflow}, {}),
        fp8WidenConfig("Fp8WidenE4m3SumOverflow", {ncclFloat8e4m3, false, 65536, Fp8WidenData::SumOverflow}, {}),
        fp8WidenConfig("Fp8WidenE5m2SumOverflow", {ncclFloat8e5m2, false, 65536, Fp8WidenData::SumOverflow}, {}),
        fp8WidenConfig("Fp8WidenE5m2AvgTie",
                       {ncclFloat8e5m2, false, 65536, Fp8WidenData::AvgTie, false, /*nRanks=*/7}, {}),
        fp8WidenConfig("Fp8WidenE4m3RingControl", {ncclFloat8e4m3, false, 65536, Fp8WidenData::Mixed, true},
                       {{"RCCL_FP8_RS_WIDEN_MIN_RANKS", "0"}}));
}

} // namespace RcclUnitTesting
