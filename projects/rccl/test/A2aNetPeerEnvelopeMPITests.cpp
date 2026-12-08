/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Multi-rank / multi-node tests for the AlltoAll NET receive-peer hint envelope
// (NCCL v2.32.6-1 sync):
//   - comm->p2pA2aMinPeers / comm->p2pA2aMaxPeers, derived by ncclP2pSchedule
//     (src/init.cc) from the P2P channel schedule
//
// The host microtests in test/host/ cover the arithmetic: how the envelope is
// derived from a synthetic schedule (init-test.cc), how proxy.cc merges minPeers
// across the subs of an arg (proxy-test.cc), how addP2pToPlan stamps it onto the
// emitted proxy ops and only for AlltoAll (enqueue-test.d/p2p-add-to-plan.inc),
// and how setXferNetAttrs hands the pair to the plugin (transport/net-test.cc).
// All of those are single-process and build the comm state by hand.
//
// What only a real multi-node communicator can show, and what this file asserts:
//   * The envelope is non-degenerate once real NET peers exist: min and max are
//     positive and min <= max.
//   * EVERY rank resolves the SAME envelope. This is the load-bearing one. The
//     value is handed to the NET plugin as a connection hint, so the two ends of
//     a connection must agree; a derivation that accidentally depended on
//     rank-local state would still pass every single-process test.
//   * The envelope never exceeds the rank count it is derived from.
//   * A communicator carrying the envelope runs a real AlltoAll correctly - the
//     collective the hint exists for, over the NET path on >= 2 nodes.
//   * Single node: the INT_MAX sentinel ncclP2pSchedule starts from collapses to
//     0 rather than leaking out, when no epoch has NET peers.
//
// Not asserted, deliberately: any bandwidth effect. Every in-tree NET plugin's
// setNetAttr is a no-op stub (net_ib, net_ib_cast, net_nd; net_socket registers
// NULL), so the hint cannot move throughput on an in-tree path. Only an external
// v11/v12 plugin consumes it. Asserting a throughput delta here would be
// asserting noise.

#ifdef MPI_TESTS_ENABLED

#include "MPITestBase.hpp"
#include "TestChecks.hpp"
#include "ResourceGuards.hpp"

#include "comm.h" // internal: struct ncclComm::p2pA2a{Min,Max}Peers

#include <vector>

#include <hip/hip_runtime.h>
#include <mpi.h>

using namespace MPITestConstants;
using namespace RCCLTestGuards;

/**
 * @class A2aNetPeerEnvelopeMPITest
 * @brief Multi-node checks on the AlltoAll NET receive-peer hint envelope.
 */
class A2aNetPeerEnvelopeMPITest : public MPITestBase
{
protected:
    // Assert every rank resolved the same value, whatever that value is.
    void expectAllRanksAgree(int local_value)
    {
        int min_value = 0;
        int max_value = 0;
        ASSERT_MPI_SUCCESS(
            MPI_Allreduce(&local_value, &min_value, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
        ASSERT_MPI_SUCCESS(
            MPI_Allreduce(&local_value, &max_value, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
        ASSERT_MPI_EQ(min_value, max_value);
    }

    // A real AlltoAll over the live communicator: every rank sends its own index to
    // every peer, so every rank must receive [0, 1, ..., world_size-1].
    void expectFunctionalAlltoAll()
    {
        const int   world_rank = MPIEnvironment::world_rank;
        const int   world_size = MPIEnvironment::world_size;
        ncclComm_t  comm       = getActiveCommunicator();
        hipStream_t stream     = getActiveStream();
        ASSERT_MPI_TRUE(comm != nullptr && stream != nullptr);

        int* send_dev = nullptr;
        int* recv_dev = nullptr;
        HIP_CHECK(hipMalloc(&send_dev, world_size * sizeof(int)));
        auto send_guard = makeScopeGuard([&]() { (void)hipFree(send_dev); });
        HIP_CHECK(hipMalloc(&recv_dev, world_size * sizeof(int)));
        auto recv_guard = makeScopeGuard([&]() { (void)hipFree(recv_dev); });

        std::vector<int> host(world_size, world_rank);
        HIP_CHECK(hipMemcpy(send_dev, host.data(), world_size * sizeof(int), hipMemcpyHostToDevice));

        RCCL_TEST_CHECK_GTEST_FAIL(
            ncclAlltoAll(send_dev, recv_dev, /*count=*/1, ncclInt32, comm, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<int> result(world_size, -1);
        HIP_CHECK(
            hipMemcpy(result.data(), recv_dev, world_size * sizeof(int), hipMemcpyDeviceToHost));

        bool local_ok = true;
        for(int peer = 0; peer < world_size; ++peer)
        {
            if(result[peer] != peer)
            {
                local_ok = false;
                if(world_rank == 0)
                    TEST_WARN("AlltoAll mismatch at [%d]: got %d expected %d",
                              peer, result[peer], peer);
                break;
            }
        }
        ASSERT_MPI_TRUE(local_ok);
    }
};

// The envelope must be positive, ordered, bounded, and identical on every rank once
// real NET peers exist. Rank agreement is the property no single-process test can check.
TEST_F(A2aNetPeerEnvelopeMPITest, MultiNode_EnvelopeIsPositiveOrderedAndAgreedAcrossRanks)
{
    if(!validateTestPrerequisites(kMinProcessesForMPI,
                                  kNoProcessLimit,
                                  kNoPowerOfTwoRequired,
                                  /*min_nodes=*/2))
    {
        GTEST_SKIP() << "Requires >= 2 nodes so real NET peers exist";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ncclComm* comm = getActiveCommunicator();

    const int min_peers = comm->p2pA2aMinPeers;
    const int max_peers = comm->p2pA2aMaxPeers;
    if(MPIEnvironment::world_rank == 0)
    {
        TEST_INFO("A2A NET peer envelope resolved to [%d-%d]", min_peers, max_peers);
    }

    // An epoch with NET peers must give a positive minimum, ordered, and no wider
    // than the communicator it counts receive peers within.
    ASSERT_MPI_TRUE(min_peers > 0);
    ASSERT_MPI_TRUE(max_peers >= min_peers);
    ASSERT_MPI_TRUE(max_peers <= comm->nRanks);

    expectAllRanksAgree(min_peers);
    expectAllRanksAgree(max_peers);
}

// The collective the hint exists for must still be correct on the communicator that carries it.
TEST_F(A2aNetPeerEnvelopeMPITest, MultiNode_CommunicatorWithEnvelopeRunsAlltoAllCorrectly)
{
    if(!validateTestPrerequisites(kMinProcessesForMPI,
                                  kNoProcessLimit,
                                  kNoPowerOfTwoRequired,
                                  /*min_nodes=*/2))
    {
        GTEST_SKIP() << "Requires >= 2 nodes so the AlltoAll crosses the NET path";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ASSERT_MPI_TRUE(getActiveCommunicator()->p2pA2aMaxPeers > 0);

    expectFunctionalAlltoAll();
}

// ncclP2pSchedule seeds the minimum with INT_MAX and only lowers it for epochs that have
// NET peers. On one node no epoch does, so the sentinel has to collapse to 0; leaking
// INT_MAX would hand the plugin a nonsense minimum.
TEST_F(A2aNetPeerEnvelopeMPITest, SingleNode_NoNetPeers_EnvelopeCollapsesToZero)
{
    if(!validateTestPrerequisites(kMinProcessesForMPI,
                                  kNoProcessLimit,
                                  kNoPowerOfTwoRequired,
                                  /*min_nodes=*/1,
                                  /*max_nodes=*/1))
    {
        GTEST_SKIP() << "Requires exactly 1 node so no epoch has NET peers";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ncclComm* comm = getActiveCommunicator();

    ASSERT_MPI_EQ(0, comm->p2pA2aMinPeers);
    ASSERT_MPI_EQ(0, comm->p2pA2aMaxPeers);
}

#endif // MPI_TESTS_ENABLED
