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
 * The second test enqueues DDA collectives on their SIMPLE (VMM) kernels, AllGather, AllReduce, ReduceScatter and
 * AlltoAll, right behind it with no sync. The hierarchical kernel has no exit handshake, so a rank may leave it while
 * a peer still reads its scratch. That is safe only while every kernel that writes a peer's scratch waits for that
 * peer to enter first, as the SIMPLE kernels do. The LL and LL128 tiers write peers' scratch without that wait, so
 * the test sizes its collectives to the SIMPLE tier and never uses them.
 *
 * The comm must group two or more consecutive ranks per device (DPX). The hierarchical tier is off unless
 * RCCL_DDA_AG_HIER=1. That param is cached for the process, so set it before launch. A receive of 1.5x the default
 * 512 MiB scratch is past the 512 MiB window on 4 or more nodes; there, launch with a smaller
 * RCCL_DDA_FABRIC_BUFFER_SIZE.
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
#include <memory>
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

// One call of a collective that runs on its DDA SIMPLE (VMM) kernel.
struct SimpleColl
{
    ncclFunc_t  func{};
    const char* name{};
    size_t      count{}; // count argument of the nccl call
    size_t      sendBytes{};
    size_t      recvBytes{};
};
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
        const std::string skip = mpiCoordinatedSkipReason(getActiveCommunicator()->ddaHierScaleIn < 2,
                                                          "ranks are not grouped two or more per device (DPX)");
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
                                                " B); launch with RCCL_DDA_AG_HIER=1, a smaller "
                                                "RCCL_DDA_FABRIC_BUFFER_SIZE and no RCCL_DDA_*_THRESHOLD")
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

    // The call of func that moves about `bytes` per rank, with every count a multiple of 16 B per rank. count is 0
    // when that rounds to nothing.
    SimpleColl simpleCollOf(ncclFunc_t func, const char* name, size_t bytes) const
    {
        const size_t n     = static_cast<size_t>(nRanks_);
        const size_t elems = bytes / sizeof(float);
        SimpleColl   c;
        c.func = func;
        c.name = name;
        if(func == ncclFuncAllGather)
        {
            c.count     = elems / 4 * 4;
            c.sendBytes = c.count * sizeof(float);
            c.recvBytes = c.sendBytes * n;
        }
        else if(func == ncclFuncAllReduce)
        {
            c.count     = elems / (4 * n) * (4 * n);
            c.sendBytes = c.count * sizeof(float);
            c.recvBytes = c.sendBytes;
        }
        else if(func == ncclFuncReduceScatter)
        {
            c.count     = elems / 4 * 4;
            c.recvBytes = c.count * sizeof(float);
            c.sendBytes = c.recvBytes * n;
        }
        else // ncclFuncAlltoAll, count per peer
        {
            c.count     = elems / 4 * 4;
            c.sendBytes = c.count * sizeof(float) * n;
            c.recvBytes = c.sendBytes;
        }
        return c;
    }

    // For each of AllGather, AllReduce, ReduceScatter and AlltoAll, the largest call from smallBufferPerRank() bytes
    // per rank down to kMinSmallPerRank, halving, that the selection runs on its SIMPLE (VMM) kernel. A collective
    // with no such size is left out. send and recv must be at least smallBufferPerRank() * nRanks bytes.
    std::vector<SimpleColl> selectedSimpleColls(const void* send, void* recv)
    {
        const struct
        {
            ncclFunc_t  func;
            const char* name;
        } funcs[] = {{ncclFuncAllGather, "AllGather"},
                     {ncclFuncAllReduce, "AllReduce"},
                     {ncclFuncReduceScatter, "ReduceScatter"},
                     {ncclFuncAlltoAll, "AlltoAll"}};
        std::vector<SimpleColl> colls;
        for(const auto& f : funcs)
        {
            for(size_t bytes = smallBufferPerRank(); bytes >= kMinSmallPerRank; bytes /= 2)
            {
                const SimpleColl c = simpleCollOf(f.func, f.name, bytes);
                if(c.count == 0)
                    continue;
                if(selectedAlgo(f.func, c.count, ncclFloat32, send, recv) == RCCL_DDA_FABRIC_VMM)
                {
                    colls.push_back(c);
                    break;
                }
            }
        }
        return colls;
    }

    // Fills this rank's send buffer of c; checkSimple expects the result of the same iter.
    hipError_t initSimple(const SimpleColl& c, void* send, int iter)
    {
        const int    rank = rank_;
        const size_t n    = static_cast<size_t>(nRanks_);
        if(c.func == ncclFuncAllGather)
            return initializeBufferWithPattern<uint8_t>(send, c.sendBytes, [rank, iter](size_t i) {
                return gatherPattern(rank, iter, i, 1);
            });
        if(c.func == ncclFuncAllReduce)
            return initializeBufferWithPattern<float>(send, c.count, [rank, iter](size_t) {
                return static_cast<float>(rank + 1 + iter);
            });
        if(c.func == ncclFuncReduceScatter)
            return initializeBufferWithPattern<float>(send, c.count * n, [rank, iter](size_t i) {
                return static_cast<float>(rank + 1 + iter + static_cast<int>(i % 17));
            });
        const size_t perPeer = c.count;
        return initializeBufferWithPattern<float>(send, perPeer * n, [rank, iter, perPeer](size_t i) {
            return static_cast<float>(rank * 10000 + static_cast<int>(i / perPeer) * 100
                                      + static_cast<int>(i % perPeer % 97) + iter);
        });
    }

    ncclResult_t enqueueSimple(const SimpleColl& c, const void* send, void* recv)
    {
        ncclComm_t  comm   = getActiveCommunicator();
        hipStream_t stream = getActiveStream();
        if(c.func == ncclFuncAllGather)
            return ncclAllGather(send, recv, c.count, ncclFloat32, comm, stream);
        if(c.func == ncclFuncAllReduce)
            return ncclAllReduce(send, recv, c.count, ncclFloat32, ncclSum, comm, stream);
        if(c.func == ncclFuncReduceScatter)
            return ncclReduceScatter(send, recv, c.count, ncclFloat32, ncclSum, comm, stream);
        return ncclAllToAll(send, recv, c.count, ncclFloat32, comm, stream);
    }

    bool checkSimple(const SimpleColl& c, const void* recv, int iter)
    {
        const int    rank    = rank_;
        const int    n       = nRanks_;
        const size_t perPeer = c.count;
        if(c.func == ncclFuncAllGather)
            return checkGather(recv, c.sendBytes, iter, 1);
        if(c.func == ncclFuncAllReduce)
        {
            const float expected = static_cast<float>(n * (n + 1) / 2 + n * iter);
            return verifyBufferData<float>(recv, c.count, [expected](size_t) { return expected; });
        }
        if(c.func == ncclFuncReduceScatter)
            return verifyBufferData<float>(recv, c.count, [rank, n, iter, perPeer](size_t i) {
                const size_t g = static_cast<size_t>(rank) * perPeer + i;
                return static_cast<float>(n * (n + 1) / 2 + n * iter + n * static_cast<int>(g % 17));
            });
        return verifyBufferData<float>(recv, perPeer * static_cast<size_t>(n), [rank, iter, perPeer](size_t i) {
            return static_cast<float>(static_cast<int>(i / perPeer) * 10000 + rank * 100
                                      + static_cast<int>(i % perPeer % 97) + iter);
        });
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

// The DDA collectives on their SIMPLE (VMM) kernels, enqueued right behind the hierarchical AllGather, leave its
// receive intact and get correct results themselves. Only SIMPLE-protocol collectives use the scratch here: no LL or
// LL128 call is made.
TEST_F(DdaAllGatherHierMPI, FollowedBySimpleKeepsData)
{
    const size_t nRanks  = static_cast<size_t>(nRanks_);
    const size_t perRank = multiRoundPerRank();
    void *       hierSend = nullptr, *hierRecv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&hierSend, perRank));
    DeviceBufferAutoGuard hierSendGuard(hierSend);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&hierRecv, perRank * nRanks));
    DeviceBufferAutoGuard hierRecvGuard(hierRecv);
    // Buffers for the selection queries, big enough for every collective's counts.
    const size_t selBytes = smallBufferPerRank() * nRanks;
    void *       selSend = nullptr, *selRecv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&selSend, selBytes));
    DeviceBufferAutoGuard selSendGuard(selSend);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&selRecv, selBytes));
    DeviceBufferAutoGuard selRecvGuard(selRecv);
    if(const std::string skip = hierSkipReason(perRank, hierSend, hierRecv); !skip.empty())
        GTEST_SKIP() << skip;

    // Each collective at its largest size on the SIMPLE kernel, so its slots reach furthest into the banks.
    const std::vector<SimpleColl> colls = selectedSimpleColls(selSend, selRecv);
    const std::string             skip  = mpiCoordinatedSkipReason(
        colls.empty(),
        "no AllGather, AllReduce, ReduceScatter or AlltoAll is selected on its DDA SIMPLE kernel at any size; launch "
        "with a lower RCCL_DDA_LL_THRESHOLD and RCCL_DDA_THRESHOLD covering the size");
    if(!skip.empty())
        GTEST_SKIP() << skip;

    // One send and one receive buffer per collective, so every result is checked after the last kernel.
    std::vector<void*>                                  sends(colls.size(), nullptr), recvs(colls.size(), nullptr);
    std::vector<std::unique_ptr<DeviceBufferAutoGuard>> guards;
    for(size_t k = 0; k < colls.size(); ++k)
    {
        ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sends[k], colls[k].sendBytes));
        guards.push_back(std::make_unique<DeviceBufferAutoGuard>(sends[k]));
        ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvs[k], colls[k].recvBytes));
        guards.push_back(std::make_unique<DeviceBufferAutoGuard>(recvs[k]));
    }

    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    for(int iter = 0; iter < kIterations; ++iter)
    {
        SCOPED_TRACE("iteration " + std::to_string(iter) + ", " + std::to_string(perRank) + " B per rank");
        ASSERT_MPI_EQ(hipSuccess, hipMemset(hierRecv, 0, perRank * nRanks));
        ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<uint8_t>(hierSend, perRank, [this, iter](size_t i) {
                          return gatherPattern(rank_, iter, i, 0);
                      }));
        for(size_t k = 0; k < colls.size(); ++k)
        {
            ASSERT_MPI_EQ(hipSuccess, hipMemset(recvs[k], 0, colls[k].recvBytes));
            ASSERT_MPI_EQ(hipSuccess, initSimple(colls[k], sends[k], iter));
        }
        ASSERT_MPI_EQ(ncclSuccess,
                      ncclAllGather(hierSend, hierRecv, perRank / sizeof(float), ncclFloat32, comm, stream));
        for(size_t k = 0; k < colls.size(); ++k)
            ASSERT_MPI_EQ(ncclSuccess, enqueueSimple(colls[k], sends[k], recvs[k]));
        waitStream("hierarchical AllGather followed by SIMPLE collectives");

        EXPECT_TRUE(checkGather(hierRecv, perRank, iter, 0))
            << "Rank " << rank_ << ": hierarchical AllGather data mismatch";
        for(size_t k = 0; k < colls.size(); ++k)
            EXPECT_TRUE(checkSimple(colls[k], recvs[k], iter))
                << "Rank " << rank_ << ": " << colls[k].name << " of " << colls[k].count << " elements data mismatch";
    }
    EXPECT_TRUE(logContainsNeedle(kHierNeedle)) << "Rank " << rank_ << " did not launch the hierarchical kernel";
}

#endif // MPI_TESTS_ENABLED
