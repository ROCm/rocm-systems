/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file DdaAllGatherHierMPITests.cpp
 * @brief MPI end-to-end tests of the hierarchical DDA fabric AllGather (gfx1250 DPX)
 *
 * The receive is 1.5x the fabric scratch, so the kernel runs at least three rounds and reuses both scratch banks.
 * The second test enqueues AllGather LL and LL128 right behind it with no sync: those kernels write into the peers'
 * scratch without an entry handshake, so a rank that left the hierarchical kernel while a peer still read its chunks
 * would corrupt that peer's receive.
 *
 * The comm must group two or more consecutive ranks per device (DPX) and consecutive devices into equal nodes. The
 * kernel gathers in three levels (rail across nodes, scale-up across the node's devices, scale-in across a device's
 * partitions). A receive of 1.5x the default 512 MiB scratch
 * is past the 512 MiB window on 4 or more nodes; there, launch with a smaller RCCL_DDA_FABRIC_BUFFER_SIZE.
 */

#ifdef MPI_TESTS_ENABLED

#include "DdaFabricMPITestFixture.hpp"
#include "DeviceBufferHelpers.hpp"
#include "ResourceGuards.hpp"
#include "rccl_common.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

using namespace MPITestConstants;
using namespace RCCLTestGuards;
using namespace RCCLTestHelpers;

namespace
{
constexpr size_t kMinSmallPerRank = 1024;
constexpr size_t kMaxSmallPerRank = 16ull << 20;
constexpr size_t kMaxSmallTotal   = 128ull << 20;
constexpr int    kIterations      = 5;
constexpr auto   kStreamTimeout   = std::chrono::minutes(2);

constexpr char kHierNeedle[] = "DDA fabric hierarchical AllGather: launching kernel";

// Byte i of the block rank r contributes; differs per rank, iteration, index and seed.
uint8_t gatherPattern(int rank, int iter, size_t i, int seed)
{
    return static_cast<uint8_t>(rank * 17 + iter * 5 + i * 3 + seed * 101);
}
} // namespace

class DdaAllGatherHierMPI : public DdaFabricMPITest
{
protected:
    int rank_{};
    int nRanks_{};

    void SetUp() override
    {
        DdaFabricMPITest::SetUp();
        if(!validateTestPrerequisites(kMinProcessesForMPI))
            GTEST_SKIP() << "Need at least 2 MPI ranks";
        DDA_FABRIC_SKIP_OR_FAIL(archSkipReason("DDA fabric requires gfx1250"));
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(getActiveCommunicator(), &rank_));
        ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(getActiveCommunicator(), &nRanks_));
        DDA_FABRIC_SKIP_OR_FAIL(fabricInitSkipReason());
        const ncclComm* comm = getActiveCommunicator();
        const std::string skip = mpiCoordinatedSkipReason(
            comm->ddaHierScaleIn < 2 || comm->ddaHierNodeRanks < comm->ddaHierScaleIn,
            "ranks are not grouped by device (DPX) into equal nodes of whole devices");
        if(!skip.empty())
            GTEST_SKIP() << skip;
    }

    // Per-rank bytes whose receive is 1.5x the scratch, a multiple of 16.
    size_t multiRoundPerRank()
    {
        const size_t scratch = getActiveCommunicator()->ddaScratchBytes;
        return scratch / 2 * 3 / static_cast<size_t>(nRanks_) / 16 * 16;
    }

    // Empty when the selection takes the hierarchical tier for perRank bytes per rank; every rank gets the same
    // answer.
    std::string hierSkipReason(size_t perRank, const void* send, void* recv)
    {
        const bool hier =
            selectedAlgo(ncclFuncAllGather, perRank / sizeof(float), ncclFloat32, send, recv) == RCCL_DDA_FABRIC_HIER;
        return mpiCoordinatedSkipReason(!hier, ("the hierarchical AllGather is not selected for " +
                                                std::to_string(perRank) + " B per rank (scratch " +
                                                std::to_string(getActiveCommunicator()->ddaScratchBytes) +
                                                " B); launch with a smaller RCCL_DDA_FABRIC_BUFFER_SIZE and no "
                                                "RCCL_DDA_*_THRESHOLD")
                                                   .c_str());
    }

    // Per-rank bytes of the small AllGathers' buffers: kMaxSmallPerRank, halved until the receive fits kMaxSmallTotal.
    size_t smallBufferPerRank() const
    {
        size_t bytes = kMaxSmallPerRank;
        while(bytes * static_cast<size_t>(nRanks_) > kMaxSmallTotal)
            bytes /= 2;
        return bytes;
    }

    // Largest per-rank size from smallBufferPerRank() down to kMinSmallPerRank, halving, that selects algo; 0 if
    // none.
    size_t largestSelected(int algo, const void* send, void* recv)
    {
        for(size_t bytes = smallBufferPerRank(); bytes >= kMinSmallPerRank; bytes /= 2)
            if(selectedAlgo(ncclFuncAllGather, bytes / sizeof(float), ncclFloat32, send, recv) == algo)
                return bytes;
        return 0;
    }

    void waitStream(const char* what)
    {
        DdaFabricMPI::abortJobUnlessAllRanksDrained(
            DdaFabricMPI::waitStreamBounded(getActiveStream(), kStreamTimeout), what);
    }

    bool checkGather(const void* recv, size_t perRank, int iter, int seed)
    {
        return verifyBufferData<uint8_t>(recv, perRank * static_cast<size_t>(nRanks_),
                                         [perRank, iter, seed](size_t i) {
                                             return gatherPattern(static_cast<int>(i / perRank), iter, i % perRank,
                                                                  seed);
                                         });
    }
};

// Every rank's block lands at its slot of recvbuff through every round, in and out of place.
TEST_F(DdaAllGatherHierMPI, MultiRoundKeepsData)
{
    const size_t perRank = multiRoundPerRank();
    const size_t total   = perRank * static_cast<size_t>(nRanks_);
    void *       send = nullptr, *recv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&send, perRank));
    DeviceBufferAutoGuard sendGuard(send);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recv, total));
    DeviceBufferAutoGuard recvGuard(recv);
    ASSERT_MPI_TRUE(total > getActiveCommunicator()->ddaScratchBytes);
    if(const std::string skip = hierSkipReason(perRank, send, recv); !skip.empty())
        GTEST_SKIP() << skip;

    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    for(bool inPlace : {false, true})
    {
        void* src = inPlace ? static_cast<char*>(recv) + static_cast<size_t>(rank_) * perRank : send;
        for(int iter = 0; iter < kIterations; ++iter)
        {
            SCOPED_TRACE(std::string(inPlace ? "in place" : "out of place") + ", iteration " + std::to_string(iter) +
                         ", " + std::to_string(perRank) + " B per rank");
            ASSERT_MPI_EQ(hipSuccess, hipMemset(recv, 0, total));
            ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<uint8_t>(src, perRank, [this, iter](size_t i) {
                              return gatherPattern(rank_, iter, i, 0);
                          }));
            ASSERT_MPI_EQ(ncclSuccess, ncclAllGather(src, recv, perRank / sizeof(float), ncclFloat32, comm, stream));
            waitStream("hierarchical AllGather");
            EXPECT_TRUE(checkGather(recv, perRank, iter, 0)) << "Rank " << rank_ << ": AllGather data mismatch";
        }
    }
    EXPECT_TRUE(logContainsNeedle(kHierNeedle)) << "Rank " << rank_ << " did not launch the hierarchical kernel";
}

// The DDA LL and LL128 AllGathers enqueued right behind the hierarchical one leave its receive intact.
TEST_F(DdaAllGatherHierMPI, FollowedByLLKeepsData)
{
    const size_t nRanks  = static_cast<size_t>(nRanks_);
    const size_t perRank = multiRoundPerRank();
    void *       hierSend = nullptr, *hierRecv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&hierSend, perRank));
    DeviceBufferAutoGuard hierSendGuard(hierSend);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&hierRecv, perRank * nRanks));
    DeviceBufferAutoGuard hierRecvGuard(hierRecv);
    // One receive slot per LL tier.
    const size_t smallPerRank = smallBufferPerRank();
    const size_t smallSlot    = smallPerRank * nRanks;
    void *       smallSend = nullptr, *smallRecv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&smallSend, smallPerRank));
    DeviceBufferAutoGuard smallSendGuard(smallSend);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&smallRecv, 2 * smallSlot));
    DeviceBufferAutoGuard smallRecvGuard(smallRecv);
    if(const std::string skip = hierSkipReason(perRank, hierSend, hierRecv); !skip.empty())
        GTEST_SKIP() << skip;

    // Each LL tier at its largest selected size, so its slots reach furthest into the banks.
    std::vector<size_t> smallSizes;
    for(int algo : {RCCL_DDA_FABRIC_LL, RCCL_DDA_FABRIC_LL128})
        if(const size_t bytes = largestSelected(algo, smallSend, smallRecv); bytes != 0)
            smallSizes.push_back(bytes);
    const std::string skip =
        mpiCoordinatedSkipReason(smallSizes.empty(), "neither AllGather LL nor LL128 is selected at any size");
    if(!skip.empty())
        GTEST_SKIP() << skip;

    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    for(int iter = 0; iter < kIterations; ++iter)
    {
        SCOPED_TRACE("iteration " + std::to_string(iter) + ", " + std::to_string(perRank) + " B per rank");
        ASSERT_MPI_EQ(hipSuccess, hipMemset(hierRecv, 0, perRank * nRanks));
        ASSERT_MPI_EQ(hipSuccess, hipMemset(smallRecv, 0, 2 * smallSlot));
        ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<uint8_t>(hierSend, perRank, [this, iter](size_t i) {
                          return gatherPattern(rank_, iter, i, 0);
                      }));
        ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<uint8_t>(smallSend, smallPerRank, [this, iter](size_t i) {
                          return gatherPattern(rank_, iter, i, 1);
                      }));
        ASSERT_MPI_EQ(ncclSuccess,
                      ncclAllGather(hierSend, hierRecv, perRank / sizeof(float), ncclFloat32, comm, stream));
        for(size_t s = 0; s < smallSizes.size(); ++s)
        {
            char* recv = static_cast<char*>(smallRecv) + s * smallSlot;
            ASSERT_MPI_EQ(ncclSuccess,
                          ncclAllGather(smallSend, recv, smallSizes[s] / sizeof(float), ncclFloat32, comm, stream));
        }
        waitStream("hierarchical AllGather followed by LL");

        EXPECT_TRUE(checkGather(hierRecv, perRank, iter, 0))
            << "Rank " << rank_ << ": hierarchical AllGather data mismatch";
        for(size_t s = 0; s < smallSizes.size(); ++s)
        {
            const char* recv = static_cast<const char*>(smallRecv) + s * smallSlot;
            EXPECT_TRUE(checkGather(recv, smallSizes[s], iter, 1))
                << "Rank " << rank_ << ": AllGather of " << smallSizes[s] << " B per rank data mismatch";
        }
    }
    EXPECT_TRUE(logContainsNeedle(kHierNeedle)) << "Rank " << rank_ << " did not launch the hierarchical kernel";
}

#endif // MPI_TESTS_ENABLED
