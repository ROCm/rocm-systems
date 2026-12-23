/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file DdaAllGatherMPITests.cpp
 * @brief DDA IPC AllGather (gfx942/gfx950, 8 ranks): slice placement, and
 *        fallback when RCCL_DDA_THRESHOLD is above the IPC scratch.
 *
 * Run (example):
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaMPI_AllGather.*
 *   mpirun -np 8 -x RCCL_DDA_THRESHOLD=1073741824 ./rccl-UnitTestsMPI
 *     --gtest_filter=DdaMPI_AllGatherThreshold.*
 */

#ifdef MPI_TESTS_ENABLED

#include "DeviceBufferHelpers.hpp"
#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "algorithms/dda/dda_init_detail.h"
#include "comm.h"
#include "rccl_common.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

using namespace RCCLTestGuards;
using namespace RCCLTestHelpers;

namespace
{
constexpr int kDdaIpcRanks = nccl_dda_detail::kDdaNranks;

// Keeps f(rank, i) unique per slot and exact in fp32 (7 * 2^20 + 2^18 < 2^24).
constexpr size_t kRankStride = size_t{1} << 20;

// One block per rank, then 8 MiB total: the gfx942 cap and a full grid-stride. Arches with a lower cap take their cap.
constexpr size_t kSmallCount = 1024;
constexpr size_t kGridCount  = 256 * 1024;

// No rank sends a negative value, so an unwritten slot cannot verify.
constexpr float kUnwritten = -1.0f;

float slicePattern(int rank, size_t i)
{
    return static_cast<float>(static_cast<size_t>(rank) * kRankStride + i);
}

// Unique per rank and exact in fp32 (max 4095 * 8 + 7 < 2^24); i / 4096 catches a slice shifted by 4096 floats.
float rankPattern(int rank, size_t i)
{
    return static_cast<float>(((i % 4096 + i / 4096) % 4096) * 8 + static_cast<size_t>(rank));
}

bool isDdaIpcArch()
{
    hipDeviceProp_t props{};
    if(hipGetDeviceProperties(&props, 0) != hipSuccess)
    {
        return false;
    }
    const std::string arch(props.gcnArchName);
    return arch.find("gfx942") != std::string::npos
           || arch.find("gfx950") != std::string::npos
           || arch.find("gfx120") != std::string::npos;
}

// ASSERT_MPI_* skips healthy ranks, so rank 0 can hide a peer's failure.
int countFailingRanks(bool localOk)
{
    int failing = localOk ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &failing, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    return failing;
}

// Mismatches in recvBuf against expected(j); all count as wrong if the copy fails.
template<typename Expected>
size_t countMismatches(const void* recvBuf, size_t totalCount, Expected expected, size_t* firstBad)
{
    auto [copyErr, host] = downloadBuffer<float>(recvBuf, totalCount);
    *firstBad            = totalCount;
    if(copyErr != hipSuccess)
    {
        return totalCount;
    }
    size_t mismatches = 0;
    for(size_t j = 0; j < totalCount; ++j)
    {
        if(host[j] != expected(j))
        {
            *firstBad = mismatches == 0 ? j : *firstBad;
            ++mismatches;
        }
    }
    return mismatches;
}
} // namespace

class DdaIpcAllGatherMPITest : public MPITestBase
{
protected:
    // Empty when this job can reach DDA IPC; every rank gets the same answer. Call before comm init.
    std::string preInitSkipReason()
    {
        if(!validateTestPrerequisites(kDdaIpcRanks, kDdaIpcRanks, false, 1, 1))
        {
            return "DDA IPC AllGather needs 8 ranks on one node";
        }
        const bool optedOut = rcclParamDdaEnable() == 0;
        return mpiCoordinatedSkipReason(
            !isDdaIpcArch() || optedOut,
            optedOut ? "RCCL_DDA_ENABLE=0" : "DDA IPC needs gfx942 or gfx950");
    }

    int selectedAlgo(const void* sendBuf, void* recvBuf, size_t count)
    {
        int algo        = -1;
        int protocol    = -1;
        int maxChannels = -1;
        EXPECT_EQ(ncclSuccess,
                  rcclGetCollImplInfo(getActiveCommunicator(),
                                      ncclFuncAllGather, count, ncclFloat32,
                                      ncclSum, sendBuf, recvBuf,
                                      /*graphCapturing=*/0, &algo, &protocol,
                                      &maxChannels));
        return algo;
    }
};

class DdaMPI_AllGather : public DdaIpcAllGatherMPITest
{
protected:
    int rank_{};
    int nRanks_{};

    void SetUp() override
    {
        MPITestBase::SetUp();
        std::string skip = preInitSkipReason();
        if(!skip.empty())
        {
            GTEST_SKIP() << skip;
        }

        const ncclResult_t res = createTestCommunicator();
        ASSERT_EQ(0, countFailingRanks(res == ncclSuccess))
            << "Rank " << getTestMpiRank() << ": " << ncclGetErrorString(res);
        ncclComm_t comm = getActiveCommunicator();
        ASSERT_EQ(0, countFailingRanks(ncclCommUserRank(comm, &rank_) == ncclSuccess
                                       && ncclCommCount(comm, &nRanks_) == ncclSuccess));
        ASSERT_EQ(0, countFailingRanks(comm->ddaIpcBarrierState != nullptr))
            << "Rank " << rank_ << ": DDA IPC did not initialize";
    }

    // kGridCount, or the largest per-rank count under this arch's DDA IPC AllGather cap.
    size_t gridCount()
    {
        const size_t capCount = rcclDdaVmmThreshold(getActiveCommunicator(), ncclFuncAllGather)
                                / (static_cast<size_t>(nRanks_) * sizeof(float));
        return std::min(kGridCount, capCount);
    }

    void runPlacement(size_t count, bool inPlace)
    {
        const size_t totalCount = count * static_cast<size_t>(nRanks_);

        void*            recvBuf = nullptr;
        const hipError_t recvAllocErr
            = hipMalloc(&recvBuf, totalCount * sizeof(float));
        DeviceBufferAutoGuard recvGuard(recvBuf);
        ASSERT_EQ(0, countFailingRanks(recvAllocErr == hipSuccess));
        ASSERT_EQ(0, countFailingRanks(
                         initializeBufferWithPattern<float>(
                             recvBuf, totalCount,
                             [](size_t) { return kUnwritten; })
                         == hipSuccess));

        void* sendBuf
            = static_cast<float*>(recvBuf) + static_cast<size_t>(rank_) * count;
        void*            separateSendBuf = nullptr;
        const hipError_t sendAllocErr
            = inPlace ? hipSuccess
                      : hipMalloc(&separateSendBuf, count * sizeof(float));
        DeviceBufferAutoGuard sendGuard(separateSendBuf);
        ASSERT_EQ(0, countFailingRanks(sendAllocErr == hipSuccess));
        if(!inPlace)
        {
            sendBuf = separateSendBuf;
        }
        ASSERT_EQ(0, countFailingRanks(
                         initializeBufferWithPattern<float>(
                             sendBuf, count,
                             [this](size_t i)
                             {
                                 return slicePattern(rank_, i);
                             })
                         == hipSuccess));

        // A kernel-path fallback also gathers correctly, so pin the backend.
        const int   algo     = selectedAlgo(sendBuf, recvBuf, count);
        const char* algoName = nullptr;
        rcclGetAlgoName(algo, &algoName);
        ASSERT_EQ(0, countFailingRanks(algo == RCCL_DDA_IPC))
            << "Rank " << rank_ << ": " << count << " floats selected "
            << (algoName ? algoName : "?") << ", not DDA-IPC";

        const ncclResult_t agRes = ncclAllGather(
            sendBuf, recvBuf, count, ncclFloat32, getActiveCommunicator(),
            getActiveStream());
        const hipError_t syncErr = hipStreamSynchronize(getActiveStream());
        ASSERT_EQ(0, countFailingRanks(agRes == ncclSuccess
                                       && syncErr == hipSuccess))
            << "Rank " << rank_ << ": " << ncclGetErrorString(agRes) << " / "
            << hipGetErrorString(syncErr);

        size_t       firstBad   = totalCount;
        const size_t mismatches = countMismatches(
            recvBuf, totalCount,
            [count](size_t j)
            {
                return slicePattern(static_cast<int>(j / count), j % count);
            },
            &firstBad);
        ASSERT_EQ(0, countFailingRanks(mismatches == 0))
            << "Rank " << rank_ << ": " << mismatches << " of " << totalCount
            << " wrong, first at " << firstBad << " (count " << count << ")";
    }
};

class DdaMPI_AllGatherThreshold : public DdaIpcAllGatherMPITest
{
};

// recvbuff[r * count + i] must hold f(r, i) on every rank.
TEST_F(DdaMPI_AllGather, SlicePlacementOutOfPlace)
{
    for(size_t count : {kSmallCount, gridCount()})
    {
        runPlacement(count, /*inPlace=*/false);
        if(HasFailure())
        {
            return;
        }
    }
}

TEST_F(DdaMPI_AllGather, SlicePlacementInPlace)
{
    for(size_t count : {kSmallCount, gridCount()})
    {
        runPlacement(count, /*inPlace=*/true);
        if(HasFailure())
        {
            return;
        }
    }
}

// A total above scratch but under the threshold must fall back, not fail.
TEST_F(DdaMPI_AllGatherThreshold, AboveScratchFallsBack)
{
    const size_t threshold = 4 * static_cast<size_t>(DDA_IPC_BUFFER_SIZE);
    // RCCL caches the param on first read, so set it before comm init.
    MPIHelpers::MpiEnvGuard thresholdGuard(
        "RCCL_DDA_THRESHOLD", std::to_string(threshold).c_str());
    std::string skip = preInitSkipReason();
    if(!skip.empty())
    {
        GTEST_SKIP() << skip;
    }
    skip = mpiCoordinatedSkipReason(
        static_cast<size_t>(rcclParamDdaThreshold()) != threshold,
        "RCCL_DDA_THRESHOLD was read earlier; run alone or set it at launch");
    if(!skip.empty())
    {
        GTEST_SKIP() << skip;
    }

    const ncclResult_t initRes = createTestCommunicator();
    ASSERT_EQ(0, countFailingRanks(initRes == ncclSuccess))
        << "Rank " << getTestMpiRank() << ": " << ncclGetErrorString(initRes);
    ncclComm* comm   = getActiveCommunicator();
    int       rank   = -1;
    int       nRanks = 0;
    ASSERT_EQ(0, countFailingRanks(ncclCommUserRank(comm, &rank) == ncclSuccess
                                   && ncclCommCount(comm, &nRanks) == ncclSuccess));

    // 2x the per-rank share that fills scratch: 64 MiB each, 512 MiB total.
    const size_t ranks      = static_cast<size_t>(nRanks);
    const size_t fullCount  = comm->ddaScratchBytes / (ranks * sizeof(float));
    const size_t count      = 2 * fullCount;
    const size_t totalCount = count * ranks;
    const size_t totalBytes = totalCount * sizeof(float);
    ASSERT_EQ(0, countFailingRanks(count * sizeof(float) <= comm->ddaScratchBytes
                                   && totalBytes > comm->ddaScratchBytes
                                   && totalBytes <= threshold))
        << "Rank " << rank << ": scratch " << comm->ddaScratchBytes << " B, total "
        << totalBytes << " B, threshold " << threshold << " B";

    void*            sendBuf = nullptr;
    void*            recvBuf = nullptr;
    const hipError_t sendErr = hipMalloc(&sendBuf, count * sizeof(float));
    DeviceBufferAutoGuard sendGuard(sendBuf);
    const hipError_t recvErr = hipMalloc(&recvBuf, totalBytes);
    DeviceBufferAutoGuard recvGuard(recvBuf);
    ASSERT_EQ(0, countFailingRanks(sendErr == hipSuccess && recvErr == hipSuccess));

    // Control: a total that exactly fills scratch still takes DDA IPC.
    ASSERT_EQ(0, countFailingRanks(selectedAlgo(sendBuf, recvBuf, fullCount)
                                   == RCCL_DDA_IPC))
        << "Rank " << rank << ": DDA IPC not picked for a total that fills scratch";
    EXPECT_EQ(0, countFailingRanks(selectedAlgo(sendBuf, recvBuf, count)
                                   != RCCL_DDA_IPC))
        << "Rank " << rank << ": DDA IPC picked for a total above scratch";

    const hipError_t sendInitErr = initializeBufferWithPattern<float>(
        sendBuf, count, [rank](size_t i) { return rankPattern(rank, i); });
    const hipError_t recvInitErr = initializeBufferWithPattern<float>(
        recvBuf, totalCount, [](size_t) { return kUnwritten; });
    ASSERT_EQ(0, countFailingRanks(sendInitErr == hipSuccess
                                   && recvInitErr == hipSuccess));

    const ncclResult_t agRes
        = ncclAllGather(sendBuf, recvBuf, count, ncclFloat32, comm, getActiveStream());
    const hipError_t syncErr = hipStreamSynchronize(getActiveStream());
    ASSERT_EQ(0, countFailingRanks(agRes == ncclSuccess && syncErr == hipSuccess))
        << "Rank " << rank << ": " << ncclGetErrorString(agRes) << " / "
        << hipGetErrorString(syncErr);

    size_t       firstBad   = totalCount;
    const size_t mismatches = countMismatches(
        recvBuf, totalCount,
        [count](size_t j) { return rankPattern(static_cast<int>(j / count), j % count); },
        &firstBad);
    ASSERT_EQ(0, countFailingRanks(mismatches == 0))
        << "Rank " << rank << ": " << mismatches << " of " << totalCount
        << " wrong, first at " << firstBad;
}

#endif // MPI_TESTS_ENABLED
