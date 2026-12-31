/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file Fp8WidenedReduceScatterMPITests.cpp
 * @brief MPI end-to-end test of the fp8 ReduceScatter summed in float, two-level path (AICOMRCCL-4020)
 *
 * With one rank per process, an opted-in fp8 Sum/Avg ReduceScatter takes the two-level path
 * (rcclFp8TwoLevelReduceScatter): fp8 send/recv inside the node, a float sum, float node partials between nodes,
 * then a float sum, a divide for avg and one narrow. The single-process GPU tests (ncclCommInitAll) take the flat
 * path instead, so this is the GPU coverage of the two-level kernels and their pipelining. Every output byte must
 * equal the exact sum (or average) rounded to fp8 once.
 *
 * The feature is read once per process at init, so the category sets it (test_categories_mpi.yaml,
 * standard_env_fp8_rs_widen): RCCL_FP8_RS_WIDEN_MIN_RANKS=2 and a 1 MiB scratch, so a call runs in several chunks
 * and ends on a short one. Without the variable the test skips; with it, the path must run. Run (example):
 *   RCCL_FP8_RS_WIDEN_MIN_RANKS=2 RCCL_FP8_RS_WIDEN_SCRATCH_MB=1 mpirun -np 8 ./rccl-UnitTestsMPI \
 *     --gtest_filter=Fp8WidenRsMPI.*
 */

#ifdef MPI_TESTS_ENABLED

#include "Fp8WidenTestHelpers.hpp"
#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "comm.h"        // internal: comm->fp8RsWidenMinRanks, comm->fp8RsWidenTwoLevel
#include "rccl_common.h" // internal: RCCL_FP8_WIDEN_REDUCESCATTER

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace RCCLTestGuards;
using namespace RcclUnitTesting;

namespace
{
// Several chunks of a 1 MiB scratch on one node of 8 (and more on several nodes), ending on a short one.
constexpr size_t kCount = 3 * 65536 + 17;

// Rank r's value for element k of the slice that goes to rank dest: (1 + m/8) * 2^e with m in 0..7 and e in -1..1,
// picked by a hash. Every e4m3 mantissa occurs, so sums of 3 or more ranks need rounding (where the fp8 ring's
// per-hop rounding goes wrong), every partial sum is exact in float, and sums stay below the e4m3 maximum up to 64
// ranks. e5m2 inputs are these values rounded to e5m2 by the host encoder.
double fp8Input(int r, int dest, size_t k)
{
    uint32_t h = uint32_t(r) * 0x9E3779B1u ^ uint32_t(dest) * 0x85EBCA77u ^ uint32_t(k % 61) * 0xC2B2AE3Du;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return (1.0 + double(h % 8) / 8.0) * std::ldexp(1.0, int((h >> 3) % 3) - 1);
}
} // namespace

class Fp8WidenRsMPI : public MPITestBase
{
};

TEST_F(Fp8WidenRsMPI, TwoLevelSumAndAvgMatchTheExactResultRoundedOnce)
{
    // With 2 ranks the fp8 ring adds once, so it would be exact too.
    if(!validateTestPrerequisites(3))
    {
        GTEST_SKIP() << "Need at least 3 MPI ranks";
    }
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ncclComm_t  comm   = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int         rank = -1, nRanks = 0;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(comm, &rank));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(comm, &nRanks));

    // Under its category (standard_env_fp8_rs_widen) the feature must be on; without the variable the test skips.
    const char* minRanksEnv = std::getenv("RCCL_FP8_RS_WIDEN_MIN_RANKS");
    const bool  optedIn     = minRanksEnv != nullptr && std::atoi(minRanksEnv) > 0;
    const std::string offSkip =
        mpiCoordinatedSkipReason(!optedIn, "RCCL_FP8_RS_WIDEN_MIN_RANKS is not set; run under standard_env_fp8_rs_widen");
    if(!offSkip.empty())
    {
        GTEST_SKIP() << offSkip;
    }
    ASSERT_MPI_EQ(true, comm->fp8RsWidenMinRanks > 0 && nRanks >= comm->fp8RsWidenMinRanks);
    // One rank per process, but the node layout comes from the job: nodes with different rank counts take the flat
    // path instead.
    const std::string layoutSkip =
        mpiCoordinatedSkipReason(!comm->fp8RsWidenTwoLevel, "nodes have different rank counts (flat path)");
    if(!layoutSkip.empty())
    {
        GTEST_SKIP() << layoutSkip;
    }

    int         dev = -1;
    hipDeviceProp_t prop{};
    ASSERT_MPI_EQ(hipSuccess, hipGetDevice(&dev));
    ASSERT_MPI_EQ(hipSuccess, hipGetDeviceProperties(&prop, dev));
    const bool fnuz = Fp8WidenTest::deviceIsFnuz(prop.gcnArchName);

    void* send = nullptr;
    void* recv = nullptr;
    const hipError_t sendAlloc = hipMalloc(&send, kCount * nRanks);
    DeviceBufferAutoGuard sendGuard(send);
    const hipError_t recvAlloc = hipMalloc(&recv, kCount);
    DeviceBufferAutoGuard recvGuard(recv);
    ASSERT_MPI_EQ(hipSuccess, sendAlloc);
    ASSERT_MPI_EQ(hipSuccess, recvAlloc);

    std::vector<uint8_t> host(kCount * nRanks);
    std::vector<uint8_t> got(kCount);
    for(const ncclDataType_t type : {ncclFloat8e4m3, ncclFloat8e5m2})
    {
        const bool e5m2 = type == ncclFloat8e5m2;
        // Every rank sums the same inputs, so the reference for this rank's slice is the same on all of them.
        std::vector<uint8_t> wantSum(61), wantAvg(61);
        for(int kp = 0; kp < 61; kp++)
        {
            double sum = 0;
            for(int r = 0; r < nRanks; r++)
                sum += Fp8WidenTest::decode(Fp8WidenTest::encode(fp8Input(r, rank, kp), e5m2, fnuz), e5m2, fnuz);
            wantSum[kp] = Fp8WidenTest::encode(sum, e5m2, fnuz);
            wantAvg[kp] = Fp8WidenTest::encode(sum / nRanks, e5m2, fnuz);
        }
        for(const ncclRedOp_t op : {ncclSum, ncclAvg})
        {
            for(const bool inPlace : {false, true})
            {
                SCOPED_TRACE(std::string(e5m2 ? "e5m2" : "e4m3") + (op == ncclAvg ? " avg" : " sum") +
                             (inPlace ? " in-place" : " out-of-place"));
                for(int dest = 0; dest < nRanks; dest++)
                    for(size_t k = 0; k < kCount; k++)
                        host[dest * kCount + k] = Fp8WidenTest::encode(fp8Input(rank, dest, k), e5m2, fnuz);
                ASSERT_MPI_EQ(hipSuccess, hipMemcpy(send, host.data(), host.size(), hipMemcpyHostToDevice));
                ASSERT_MPI_EQ(hipSuccess, hipMemset(recv, 0, kCount));
                void* out = inPlace ? static_cast<char*>(send) + size_t(rank) * kCount : recv;

                int algo = -1, protocol = -1, maxChannels = -1;
                ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, kCount, type, op, send, out,
                                                               /*graphCapturing=*/0, &algo, &protocol, &maxChannels));
                // The category turns DDA off and the buffers are not registered, so no other backend may take it.
                ASSERT_MPI_EQ(int(RCCL_FP8_WIDEN_REDUCESCATTER), algo);

                ASSERT_MPI_EQ(ncclSuccess, ncclReduceScatter(send, out, kCount, type, op, comm, stream));
                ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
                ASSERT_MPI_EQ(hipSuccess, hipMemcpy(got.data(), out, kCount, hipMemcpyDeviceToHost));

                const std::vector<uint8_t>& want = op == ncclAvg ? wantAvg : wantSum;
                size_t bad = 0, first = 0;
                for(size_t k = 0; k < kCount; k++)
                {
                    if(got[k] != want[k % 61] && bad++ == 0)
                        first = k;
                }
                EXPECT_EQ(0u, bad) << "rank " << rank << ": " << bad << " of " << kCount << " wrong, first at "
                                   << first << " got 0x" << std::hex << int(got[first]) << " want 0x"
                                   << int(want[first % 61]);
                MPI_Barrier(MPI_COMM_WORLD);
            }
        }
    }
}

#endif // MPI_TESTS_ENABLED
