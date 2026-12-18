/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Multi-node checks on the AlltoAll NET receive-peer hint envelope
// (comm->p2pA2a{Min,Max}Peers, derived by ncclP2pSchedule in src/init.cc), plus a real
// AlltoAll over the NET path on a communicator carrying it.
//
// The envelope is rank-local by construction: ncclP2pSchedule walks groups starting from
// the rank's own group, so the per-epoch sums it slices are in a rank-dependent order.
// Only the per-rank invariants below hold on every layout; this file asserts those and
// nothing stronger.
//
// No bandwidth assertion: every in-tree NET plugin's setNetAttr is a no-op stub
// (net_ib/init.cc:403, net_ib_cast/init.cc:372, net_nd/init.cc:687; net_socket registers
// NULL), so the hint cannot move throughput on an in-tree path.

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
    // comm->nNodes, not the physical host count. A multi-host MNNVL/UALink communicator is
    // one NCCL node, has no NET peers, and correctly reports a zero envelope, so the
    // positive-envelope assertions do not apply to it. nNodes is comm-wide, so every rank
    // takes the same branch and the skip happens in unison.
    bool hasNetPeers()
    {
        return getActiveCommunicator()->nNodes >= 2;
    }

    // A real AlltoAll over the live communicator: every rank sends its own index to every
    // peer, so every rank must receive [0, 1, ..., world_size-1].
    //
    // Every status check here is collective (ASSERT_MPI_TRUE allreduces, then fails the
    // offending rank and skips the rest). A rank-local fatal check would return to teardown
    // while its peers were still inside the collective, and the job would hang rather than
    // report. For the same reason the launch result is agreed before anyone synchronizes or
    // lets the buffer guards free device memory a peer may still be writing to.
    void expectFunctionalAlltoAll()
    {
        const int   world_rank = MPIEnvironment::world_rank;
        const int   world_size = MPIEnvironment::world_size;
        ncclComm_t  comm       = getActiveCommunicator();
        hipStream_t stream     = getActiveStream();
        ASSERT_MPI_TRUE(comm != nullptr && stream != nullptr);

        const size_t bytes    = world_size * sizeof(int);
        int*         send_dev = nullptr;
        int*         recv_dev = nullptr;

        // Guards are installed before the collective check so a rank that allocated
        // successfully still releases its buffers when a peer failed.
        bool alloc_ok   = (hipMalloc(&send_dev, bytes) == hipSuccess);
        auto send_guard = makeScopeGuard([&]() { (void)hipFree(send_dev); });
        alloc_ok        = alloc_ok && (hipMalloc(&recv_dev, bytes) == hipSuccess);
        auto recv_guard = makeScopeGuard([&]() { (void)hipFree(recv_dev); });
        ASSERT_MPI_TRUE(alloc_ok);

        std::vector<int> host(world_size, world_rank);
        ASSERT_MPI_TRUE(hipMemcpy(send_dev, host.data(), bytes, hipMemcpyHostToDevice)
                        == hipSuccess);

        ASSERT_MPI_TRUE(ncclAlltoAll(send_dev, recv_dev, /*count=*/1, ncclInt32, comm, stream)
                        == ncclSuccess);
        ASSERT_MPI_TRUE(hipStreamSynchronize(stream) == hipSuccess);

        std::vector<int> result(world_size, -1);
        ASSERT_MPI_TRUE(hipMemcpy(result.data(), recv_dev, bytes, hipMemcpyDeviceToHost)
                        == hipSuccess);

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

// With real NET peers the envelope must be positive, ordered and no wider than the
// communicator it counts receive peers within.
TEST_F(A2aNetPeerEnvelopeMPITest, MultiNode_EnvelopeIsPositiveOrderedAndBounded)
{
    if(!validateTestPrerequisites(kMinProcessesForMPI,
                                  kNoProcessLimit,
                                  kNoPowerOfTwoRequired,
                                  /*min_nodes=*/2))
    {
        GTEST_SKIP() << "Requires >= 2 nodes so real NET peers exist";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    if(!hasNetPeers())
    {
        GTEST_SKIP() << "Communicator is a single NCCL node (MNNVL/UALink); no NET peers";
    }

    ncclComm* comm      = getActiveCommunicator();
    const int min_peers = comm->p2pA2aMinPeers;
    const int max_peers = comm->p2pA2aMaxPeers;
    if(MPIEnvironment::world_rank == 0)
    {
        TEST_INFO("A2A NET peer envelope resolved to [%d-%d]", min_peers, max_peers);
    }

    // An epoch with no NET peers is skipped rather than lowering the minimum, so once any
    // group is remote the minimum is positive.
    ASSERT_MPI_TRUE(min_peers > 0);
    ASSERT_MPI_TRUE(max_peers >= min_peers);
    // Only remote ranks are NET receive peers, and PXN only aggregates them further, so the
    // envelope cannot reach the local ranks. This is the bound that fails if the NET
    // classification is inverted and local groups start being counted.
    ASSERT_MPI_TRUE(max_peers <= comm->nRanks - comm->localRanks);
}

// A smoke run, named as one: a real AlltoAll over the NET path on a communicator that carries an
// envelope. It does NOT assert the envelope. Every in-tree setNetAttr is a no-op stub, so this
// passes with the envelope stamping reverted; its only job is that the collective the hint exists
// for still works end to end on >= 2 nodes.
TEST_F(A2aNetPeerEnvelopeMPITest, MultiNode_AlltoAllOverTheNetPathIsCorrect)
{
    if(!validateTestPrerequisites(kMinProcessesForMPI,
                                  kNoProcessLimit,
                                  kNoPowerOfTwoRequired,
                                  /*min_nodes=*/2))
    {
        GTEST_SKIP() << "Requires >= 2 nodes so the AlltoAll crosses the NET path";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    if(!hasNetPeers())
    {
        GTEST_SKIP() << "Communicator is a single NCCL node (MNNVL/UALink); no NET path";
    }
    ASSERT_MPI_TRUE(getActiveCommunicator()->p2pA2aMaxPeers > 0);

    expectFunctionalAlltoAll();
}

// ncclP2pSchedule seeds the minimum with INT_MAX and lowers it only for epochs that have
// NET peers. With no NET peers none do, so the sentinel must collapse to 0; leaking INT_MAX
// would hand the plugin a nonsense minimum.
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
    ASSERT_MPI_TRUE(comm->nNodes == 1);

    ASSERT_MPI_EQ(0, comm->p2pA2aMinPeers);
    ASSERT_MPI_EQ(0, comm->p2pA2aMaxPeers);
}

#endif // MPI_TESTS_ENABLED
