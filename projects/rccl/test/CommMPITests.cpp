/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifdef MPI_TESTS_ENABLED

#include "MPITestBase.hpp"
#include "MPIHelpers.hpp"
#include "TestChecks.hpp"
#include "ResourceGuards.hpp"
#include "SymmetricMemPrereq.hpp"
#include "DeviceBufferHelpers.hpp"
#include "GdrFlushFlagTestHelpers.hpp"

#include "nccl_device.h"
#include "comm.h"
#include "rccl_float8.h"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <regex>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

// NCCL_PARAM(EnqueueRearchEnable, ...) in src/enqueue/enqueue.cc generates this externally-linkable accessor.
// It is cached for the process lifetime, so the PAT lazy-init tests report which enqueue path they ran on.
int64_t ncclParamEnqueueRearchEnable();

using namespace MPITestConstants;
using namespace RCCLTestGuards;

/**
 * @class ConfigCommMPITestBase
 * @brief Shared fixture that builds the test communicator via
 *        ncclCommInitRankConfig() with RAII cleanup. Subclasses fill in the
 *        ncclConfig_t fields they want to exercise by overriding applyConfig().
 */
class ConfigCommMPITestBase : public MPITestBase
{
protected:
    virtual void applyConfig(ncclConfig_t& config) = 0;

    // Human-readable description of the config under test, for diagnostic logs.
    virtual std::string configLabel() const = 0;

    ncclResult_t createTestCommunicator() override
    {
        int world_rank = MPIEnvironment::world_rank;
        int world_size = MPIEnvironment::world_size;

        if(world_rank == 0)
        {
            TEST_INFO("Creating test-specific communicator with %s", configLabel().c_str());
        }

        // Rank 0 generates unique ID
        if(world_rank == 0)
        {
            RCCL_TEST_CHECK(ncclGetUniqueId(&nccl_id_));
        }

        // Broadcast ID to all ranks
        MPI_Bcast(&nccl_id_, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);

        // Let the subclass populate the ncclConfig_t fields under test.
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        applyConfig(config);

        // Initialize NCCL communicator with automatic cleanup on error
        RCCL_TEST_CHECK(ncclGroupStart());

        // RAII guard: Automatically calls ncclGroupEnd() if subsequent operations fail
        auto group_guard = makeScopeGuard([]() { (void)ncclGroupEnd(); });

        RCCL_TEST_CHECK(ncclCommInitRankConfig(&test_comm_, world_size, nccl_id_, world_rank, &config));

        // RAII guard: Automatically destroys test_comm_ if subsequent operations fail
        auto comm_guard = makeScopeGuard(
            [this]()
            {
                if(test_comm_)
                {
                    (void)ncclCommDestroy(test_comm_);
                    test_comm_ = nullptr;
                }
            });

        RCCL_TEST_CHECK(ncclGroupEnd());
        group_guard.dismiss(); // ncclGroupEnd succeeded, don't call it again

        // Create HIP stream - if this fails, comm_guard automatically cleans up test_comm_
        HIP_TEST_CHECK(hipStreamCreate(&test_stream_));

        // RAII guard: Automatically destroys test_stream_ if subsequent operations fail
        auto stream_guard = makeScopeGuard(
            [this]()
            {
                if(test_stream_)
                {
                    (void)hipStreamDestroy(test_stream_);
                    test_stream_ = nullptr;
                }
            });

        MPI_Barrier(MPI_COMM_WORLD);

        // All succeeded - dismiss guards to keep resources
        comm_guard.dismiss();
        stream_guard.dismiss();

        if(world_rank == 0)
        {
            TEST_INFO("Test-specific communicator created successfully");
        }

        return ncclSuccess;
    }
};

class PatLazyInitMPITest : public MPITestBase
{
protected:
    void SetUp() override
    {
        MPITestBase::SetUp();
        // getHostHash reads NCCL_HOSTID once per process, so this id holds for later tests too.
        const char* perRank = getenv("RCCL_TEST_PAT_HOST_PER_RANK");
        if(perRank != nullptr && atoi(perRank) == 1)
        {
            const std::string hostId = "pat-" + std::to_string(MPIEnvironment::world_rank);
            hostGuard_ = std::make_unique<MPIHelpers::MpiEnvGuard>("NCCL_HOSTID", hostId.c_str());
        }
    }

    void TearDown() override
    {
        MPITestBase::TearDown();
        hostGuard_.reset();
    }

    // Empty when RCCL sees one rank per node, which PAT requires. nNodes is the same on every rank.
    static std::string patIneligibleReason(const ncclComm* comm)
    {
        if(comm->nNodes == comm->nRanks) return "";
        return "PAT needs one rank per node, got nNodes=" + std::to_string(comm->nNodes) +
               " nRanks=" + std::to_string(comm->nRanks) +
               "; on one host set RCCL_TEST_PAT_HOST_PER_RANK=1";
    }

private:
    std::unique_ptr<MPIHelpers::MpiEnvGuard> hostGuard_;
};

TEST_F(PatLazyInitMPITest, DefersConnectionUntilFirstCollective)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(/*min_processes=*/4));

    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "INFO");
    MPIHelpers::MpiEnvGuard debug_subsys("NCCL_DEBUG_SUBSYS", "INIT");
    MPIHelpers::MpiEnvGuard pat_enable("NCCL_PAT_ENABLE", "1");
    MPIHelpers::MpiEnvGuard pat_lazy("NCCL_PAT_LAZY_INIT", "1");
    MPIHelpers::MpiEnvGuard algorithm("NCCL_ALGO", "PAT");
    MPIHelpers::MpiEnvGuard protocol("NCCL_PROTO", "SIMPLE");
    MPIHelpers::MpiEnvGuard cumem("NCCL_CUMEM_ENABLE", "0");
    // On the legacy path direct AllGather takes this small AllGather before PAT sees it.
    MPIHelpers::MpiEnvGuard direct_ag("RCCL_DIRECT_ALLGATHER_DISABLE", "1");
    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    // Gate on RCCL's view of the topology, so per-rank NCCL_HOSTID on a single host still qualifies.
    const std::string ineligible = patIneligibleReason(comm);
    if(!ineligible.empty())
    {
        GTEST_SKIP() << ineligible;
    }
    ASSERT_MPI_FALSE(comm->initAlgoChannels[NCCL_ALGO_PAT]);

    const std::string init_log = log_ctx.readNcclDebugLog();
    ASSERT_MPI_TRUE(init_log.find("PAT lazy init enabled") != std::string::npos);
    ASSERT_MPI_TRUE(init_log.find("Connected binomial trees") == std::string::npos);

    void* send_buffer = nullptr;
    void* recv_buffer = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&send_buffer, sizeof(uint8_t)));
    auto send_guard = makeDeviceBufferAutoGuard(send_buffer);
    ASSERT_MPI_EQ(hipSuccess,
                  hipMalloc(&recv_buffer, sizeof(uint8_t) * MPIEnvironment::world_size));
    auto recv_guard = makeDeviceBufferAutoGuard(recv_buffer);

    ASSERT_MPI_EQ(ncclSuccess,
                  ncclAllGather(send_buffer,
                                recv_buffer,
                                1,
                                ncclUint8,
                                comm,
                                getActiveStream()));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    ASSERT_MPI_TRUE(comm->initAlgoChannels[NCCL_ALGO_PAT]);
    const std::string collective_log = log_ctx.readNcclDebugLog();
    ASSERT_MPI_TRUE(collective_log.find("Connected binomial trees") != std::string::npos);
}

// The environment every PAT test below needs, bundled so each test spends one line on it.
// Hierarchical AllGather has to be off or it intercepts ncclAllGather before PAT sees it, which
// would let a PAT test pass without ever running PAT.
struct PatTestEnv
{
    MPIHelpers::MpiEnvGuard pat_enable{"NCCL_PAT_ENABLE", "1"};
    MPIHelpers::MpiEnvGuard pat_lazy{"NCCL_PAT_LAZY_INIT", "1"};
    MPIHelpers::MpiEnvGuard algorithm{"NCCL_ALGO", "PAT"};
    MPIHelpers::MpiEnvGuard protocol{"NCCL_PROTO", "SIMPLE"};
    MPIHelpers::MpiEnvGuard cumem{"NCCL_CUMEM_ENABLE", "0"};
    MPIHelpers::MpiEnvGuard hag{"RCCL_HIERARCHICAL_ALLGATHER", "0"};
};

// The first PAT collective connects PAT lazily on the enqueue path. Inside a graph capture that connect
// must run in relaxed capture mode, because transport setup cannot be captured. Legacy enqueue swaps the
// mode in group.cc and the rearch path in task_posttuning.cc. NCCL_ENQUEUE_REARCH_ENABLE is cached for the
// process lifetime, so the launch environment picks the path; test_categories_mpi.yaml runs both.
TEST_F(PatLazyInitMPITest, FirstReduceScatterInsideGraphCaptureConnectsPat)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(/*min_processes=*/4));

    // The launch environment picks the enqueue path; fail if the cached param disagrees with it.
    const char*   rearchEnv      = getenv("NCCL_ENQUEUE_REARCH_ENABLE");
    const int64_t expectedRearch = rearchEnv != nullptr ? atoll(rearchEnv) : 0;
    ASSERT_MPI_EQ(expectedRearch, ncclParamEnqueueRearchEnable());
    TEST_INFO("Enqueue path: %s", ncclParamEnqueueRearchEnable() ? "rearch" : "legacy");

    PatTestEnv env;
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    const std::string ineligible = patIneligibleReason(comm);
    if(!ineligible.empty())
    {
        GTEST_SKIP() << ineligible;
    }
    ASSERT_MPI_FALSE(comm->initAlgoChannels[NCCL_ALGO_PAT]);

    const int        nranks = MPIEnvironment::world_size;
    constexpr size_t kCount = 1024;
    void*            sendBuf = nullptr;
    void*            recvBuf = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendBuf, nranks * kCount * sizeof(float)));
    auto sendGuard = makeDeviceBufferAutoGuard(sendBuf);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvBuf, kCount * sizeof(float)));
    auto recvGuard = makeDeviceBufferAutoGuard(recvBuf);
    // Block b holds (rank + 1) * (b + 1), so a block scattered to the wrong rank changes the result.
    std::vector<float> sendHost(nranks * kCount);
    for(int block = 0; block < nranks; ++block)
        std::fill_n(sendHost.begin() + block * kCount, kCount,
                    static_cast<float>((getTestMpiRank() + 1) * (block + 1)));
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(sendBuf, sendHost.data(), sendHost.size() * sizeof(float), hipMemcpyHostToDevice));

    hipGraph_t     graph     = nullptr;
    hipGraphExec_t graphExec = nullptr;
    bool           captureActive = false;
    auto           graphCleanup  = makeScopeGuard([&]() {
        if(captureActive)
        {
            hipGraph_t abandonedGraph = nullptr;
            if(hipStreamEndCapture(getActiveStream(), &abandonedGraph) == hipSuccess && abandonedGraph)
                (void)hipGraphDestroy(abandonedGraph);
        }
        if(graphExec) (void)hipGraphExecDestroy(graphExec);
        if(graph) (void)hipGraphDestroy(graph);
    });

    // Global mode is the strictest: any non-capturable call during the connect invalidates the capture.
    const hipError_t captureBeginStatus =
        hipStreamBeginCapture(getActiveStream(), hipStreamCaptureModeGlobal);
    captureActive = (captureBeginStatus == hipSuccess);
    ASSERT_MPI_EQ(hipSuccess, captureBeginStatus);
    const ncclResult_t enqueueStatus =
        ncclReduceScatter(sendBuf, recvBuf, kCount, ncclFloat, ncclSum, comm, getActiveStream());
    const hipError_t captureEndStatus = hipStreamEndCapture(getActiveStream(), &graph);
    if(captureEndStatus == hipSuccess) captureActive = false;
    ASSERT_MPI_EQ(ncclSuccess, enqueueStatus);
    ASSERT_MPI_EQ(hipSuccess, captureEndStatus);
    ASSERT_MPI_TRUE(comm->initAlgoChannels[NCCL_ALGO_PAT]);
    ASSERT_MPI_EQ(hipSuccess, hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

    const float expected =
        static_cast<float>((getTestMpiRank() + 1) * (nranks * (nranks + 1) / 2));
    std::vector<float> recvHost(kCount);
    for(int launch = 0; launch < 2; ++launch)
    {
        ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0, kCount * sizeof(float)));
        ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(graphExec, getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess,
                      hipMemcpy(recvHost.data(), recvBuf, kCount * sizeof(float), hipMemcpyDeviceToHost));
        size_t wrong = 0;
        for(float v : recvHost) wrong += (v != expected);
        EXPECT_EQ(0u, wrong) << "launch " << launch << ": expected every element to be " << expected;
        ASSERT_MPI_TRUE(wrong == 0);
    }
}

class PatSharedConnectionMPITest : public MPITestBase
{
protected:
    // Returns the decision rather than skipping here, because GTEST_SKIP() in a helper does not
    // stop the calling test.
    bool oneRankPerNode()
    {
        MPI_Comm local_comm;
        if(MPI_Comm_split_type(
               MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm) != MPI_SUCCESS)
        {
            return false;
        }
        int local_size = 0;
        MPI_Comm_size(local_comm, &local_size);
        MPI_Comm_free(&local_comm);
        return local_size == 1;
    }

    // Null means the topology can run PAT. Otherwise a skip reason for the caller to GTEST_SKIP().
    const char* patSkipReason()
    {
        if(!validateTestPrerequisites(/*min_processes=*/4))
        {
            return "PAT sharing tests need at least 4 MPI ranks";
        }
        if(!oneRankPerNode())
        {
            return "PAT requires exactly one MPI rank per node";
        }
        return nullptr;
    }
};

/**
 * ReduceScatter and AllGather address the same binomial neighbors, so PAT builds one
 * connection per neighbor and direction instead of a mirrored pair. Lazy init defers that
 * work to the first PAT collective, which lets the test separate the PAT connections from
 * the ring and tree connections already established during ncclCommInitRank.
 *
 * Below four ranks the mask set is closed under mask -> nranks-mask, so both connect passes
 * target the same peers and there is nothing to distinguish.
 *
 * RCCL_PARAM caches into a process-lifetime static, so the first communicator built in this
 * binary fixes RCCL_PAT_SHARED_QPS for every later one. This test therefore skips rather than
 * fails when the kill switch was set before launch, and its counterpart below does the reverse.
 */
TEST_F(PatSharedConnectionMPITest, AllGatherReusesReduceScatterConnections)
{
    if(const char* why = patSkipReason())
    {
        GTEST_SKIP() << why;
    }

    PatTestEnv env;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    if(!comm->patSharedQps)
    {
        GTEST_SKIP() << "RCCL_PAT_SHARED_QPS is disabled for this process, so PAT builds the "
                        "mirrored connection set; run without it to exercise sharing";
    }
    ASSERT_MPI_FALSE(comm->initAlgoChannels[NCCL_ALGO_PAT]);

    const int rank = comm->rank;
    const int nranks = comm->nRanks;
    const int nchannels = comm->nChannels;

    std::vector<int> send_before(static_cast<size_t>(nchannels) * nranks, 0);
    std::vector<int> recv_before(static_cast<size_t>(nchannels) * nranks, 0);
    for(int channel = 0; channel < nchannels; ++channel)
    {
        for(int peer = 0; peer < nranks; ++peer)
        {
            const size_t index = static_cast<size_t>(channel) * nranks + peer;
            send_before[index] = comm->channels[channel].peers[peer]->send[0].connected;
            recv_before[index] = comm->channels[channel].peers[peer]->recv[0].connected;
        }
    }

    void* send_buffer = nullptr;
    void* recv_buffer = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&send_buffer, sizeof(uint8_t)));
    auto send_guard = makeDeviceBufferAutoGuard(send_buffer);
    ASSERT_MPI_EQ(hipSuccess,
                  hipMalloc(&recv_buffer, sizeof(uint8_t) * MPIEnvironment::world_size));
    auto recv_guard = makeDeviceBufferAutoGuard(recv_buffer);

    ASSERT_MPI_EQ(ncclSuccess,
                  ncclAllGather(send_buffer,
                                recv_buffer,
                                1,
                                ncclUint8,
                                comm,
                                getActiveStream()));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    ASSERT_MPI_TRUE(comm->initAlgoChannels[NCCL_ALGO_PAT]);

    // The connections PAT is allowed to add, i.e. ReduceScatter's directions. The two-pass
    // connect also built the mirror of every entry, which is what this test rules out.
    std::vector<char> expect_recv(nranks, 0);
    std::vector<char> expect_send(nranks, 0);
    for(int mask = 1; mask < nranks; mask <<= 1)
    {
        expect_recv[(rank - mask + nranks) % nranks] = 1;
        expect_send[(rank + mask) % nranks] = 1;
    }

    for(int channel = 0; channel < nchannels; ++channel)
    {
        for(int peer = 0; peer < nranks; ++peer)
        {
            const size_t index = static_cast<size_t>(channel) * nranks + peer;
            const int recv_now = comm->channels[channel].peers[peer]->recv[0].connected;
            const int send_now = comm->channels[channel].peers[peer]->send[0].connected;

            if(expect_recv[peer])
            {
                ASSERT_MPI_TRUE(recv_now);
            }
            else
            {
                ASSERT_MPI_EQ(recv_before[index], recv_now);
            }

            if(expect_send[peer])
            {
                ASSERT_MPI_TRUE(send_now);
            }
            else
            {
                ASSERT_MPI_EQ(send_before[index], send_now);
            }
        }
    }
}

/**
 * RCCL_PAT_SHARED_QPS=0 restores the mirrored connection set AllGather used before sharing.
 * Asserting the mirror is present keeps that fallback path from decaying unnoticed, and the
 * AllGather payload check covers the device primitives and PatAGAlgorithm still agreeing with
 * the proxy on peer direction when sharing is off.
 *
 * The MpiEnvGuard below only takes effect when this test builds the first communicator in the
 * process, because RCCL_PARAM caches. Launch with RCCL_PAT_SHARED_QPS=0 already in the
 * environment to run it alongside other communicator tests; otherwise it skips.
 */
TEST_F(PatSharedConnectionMPITest, SeparateConnectionsWhenSharingDisabled)
{
    if(const char* why = patSkipReason())
    {
        GTEST_SKIP() << why;
    }

    PatTestEnv              env;
    MPIHelpers::MpiEnvGuard pat_shared("RCCL_PAT_SHARED_QPS", "0");

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    if(comm->patSharedQps)
    {
        GTEST_SKIP() << "RCCL_PAT_SHARED_QPS was already cached as enabled by an earlier "
                        "communicator in this process; set it to 0 before launch to run this test";
    }

    const int rank = comm->rank;
    const int nranks = comm->nRanks;
    const int nchannels = comm->nChannels;

    const uint8_t expected_byte = static_cast<uint8_t>(rank);
    void* send_buffer = nullptr;
    void* recv_buffer = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&send_buffer, sizeof(uint8_t)));
    auto send_guard = makeDeviceBufferAutoGuard(send_buffer);
    ASSERT_MPI_EQ(hipSuccess,
                  hipMalloc(&recv_buffer, sizeof(uint8_t) * MPIEnvironment::world_size));
    auto recv_guard = makeDeviceBufferAutoGuard(recv_buffer);
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(send_buffer, &expected_byte, sizeof(uint8_t), hipMemcpyHostToDevice));

    ASSERT_MPI_EQ(ncclSuccess,
                  ncclAllGather(send_buffer,
                                recv_buffer,
                                1,
                                ncclUint8,
                                comm,
                                getActiveStream()));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    std::vector<uint8_t> gathered(static_cast<size_t>(nranks), 0);
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(gathered.data(),
                            recv_buffer,
                            sizeof(uint8_t) * nranks,
                            hipMemcpyDeviceToHost));
    for(int peer = 0; peer < nranks; ++peer)
    {
        ASSERT_MPI_EQ(static_cast<uint8_t>(peer), gathered[static_cast<size_t>(peer)]);
    }

    // Without sharing, every mask connects both its own direction and the mirror.
    for(int mask = 1; mask < nranks; mask <<= 1)
    {
        const int next_peer = (rank - mask + nranks) % nranks;
        const int prev_peer = (rank + mask) % nranks;
        for(int channel = 0; channel < nchannels; ++channel)
        {
            ASSERT_MPI_TRUE(comm->channels[channel].peers[next_peer]->recv[0].connected);
            ASSERT_MPI_TRUE(comm->channels[channel].peers[next_peer]->send[0].connected);
            ASSERT_MPI_TRUE(comm->channels[channel].peers[prev_peer]->recv[0].connected);
            ASSERT_MPI_TRUE(comm->channels[channel].peers[prev_peer]->send[0].connected);
        }
    }
}

/**
 * Sharing puts ReduceScatter and AllGather on the same connections, so they now also share that
 * connection's ring buffer and its persistent step counter (ncclConnInfo::step). A disagreement
 * between the two about how many steps an operation consumes cannot show up while only one of
 * them runs; it shows up on whichever collective runs next, and small drift only after several
 * rounds. Hence one communicator, both collectives, repeatedly.
 *
 * Lazy init makes the ordering meaningful: the first ReduceScatter builds the PAT connections and
 * every AllGather afterwards has to be satisfied by what that single shared pass created.
 *
 * The two are chained, so the pair is an AllReduce: every rank must end each iteration holding
 * nranks times its input. The intermediate ReduceScatter block and final AllGather vector are
 * validated independently. Values are distinct across the whole vector, so a wrong data-block
 * index surfaces as a permutation rather than as garbage, and they change every iteration, so a
 * collective that silently did nothing surfaces as stale values.
 *
 * Runs in both modes. Under RCCL_PAT_SHARED_QPS=0 it validates the fallback path unchanged.
 */
TEST_F(PatSharedConnectionMPITest, AlternatingReduceScatterAndAllGatherOnOneCommunicator)
{
    if(const char* why = patSkipReason())
    {
        GTEST_SKIP() << why;
    }

    PatTestEnv env;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    ASSERT_MPI_FALSE(comm->initAlgoChannels[NCCL_ALGO_PAT]);
    const bool checkFlushFlag = RcclUnitTesting::gdrFlushFlagRequested();
    if(auto reason = mpiCoordinatedSkipReason(checkFlushFlag && (!comm->useGdr || !comm->ibGdrFlushFlag),
            "Requires GPU RDMA and the requested GDR flush flag"); !reason.empty())
    {
        GTEST_SKIP() << reason;
    }

    // Doubles because the check below needs nranks * value to be exact, and the values have to
    // stay distinct across a buffer far larger than float can index exactly.
    constexpr int    kIterations   = 16;
    constexpr size_t kCountPerRank = 65536;
    const size_t     nranks        = static_cast<size_t>(comm->nRanks);
    const size_t     total         = kCountPerRank * nranks;
    const size_t     rank_offset   = static_cast<size_t>(comm->rank) * kCountPerRank;

    void* whole = nullptr;
    void* part  = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&whole, total * sizeof(double)));
    auto whole_guard = makeDeviceBufferAutoGuard(whole);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&part, kCountPerRank * sizeof(double)));
    auto part_guard = makeDeviceBufferAutoGuard(part);

    std::vector<double> input(total);
    std::vector<double> reduce_scatter_result(kCountPerRank);
    std::vector<double> all_gather_result(total);

    // Only prints under NCCL_DEBUG=INFO; it is how a log can confirm the shape actually run.
    TEST_INFO("alternating RS+AG: %d iterations, %zu ranks, %zu KiB/collective",
              kIterations,
              nranks,
              total * sizeof(double) / 1024);

    for(int iter = 0; iter < kIterations; ++iter)
    {
        SCOPED_TRACE("iteration " + std::to_string(iter));

        for(size_t i = 0; i < total; ++i)
        {
            input[i] = static_cast<double>(static_cast<size_t>(iter) * total + i + 1);
        }
        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(whole, input.data(), total * sizeof(double), hipMemcpyHostToDevice));

        ASSERT_MPI_EQ(ncclSuccess,
                      ncclReduceScatter(whole,
                                        part,
                                        kCountPerRank,
                                        ncclDouble,
                                        ncclSum,
                                        comm,
                                        getActiveStream()));
        if(iter == 0)
        {
            // Enqueue, not execution, does the lazy connect, so this holds without a sync and
            // proves the AllGather below runs on connections ReduceScatter created.
            ASSERT_MPI_TRUE(comm->initAlgoChannels[NCCL_ALGO_PAT]);
        }
        ASSERT_MPI_EQ(
            ncclSuccess,
            ncclAllGather(part, whole, kCountPerRank, ncclDouble, comm, getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(reduce_scatter_result.data(),
                      part,
                      kCountPerRank * sizeof(double),
                      hipMemcpyDeviceToHost));
        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(all_gather_result.data(),
                      whole,
                      total * sizeof(double),
                      hipMemcpyDeviceToHost));

        // Counted rather than asserted per element: ASSERT_MPI_EQ costs an MPI_Allreduce.
        size_t reduce_scatter_mismatches = 0;
        for(size_t i = 0; i < kCountPerRank; ++i)
        {
            const double expected = input[rank_offset + i] * static_cast<double>(nranks);
            if(reduce_scatter_result[i] != expected)
            {
                ++reduce_scatter_mismatches;
            }
        }
        ASSERT_MPI_EQ(size_t{0}, reduce_scatter_mismatches);

        size_t all_gather_mismatches = 0;
        for(size_t i = 0; i < total; ++i)
        {
            if(all_gather_result[i] != input[i] * static_cast<double>(nranks))
            {
                ++all_gather_mismatches;
            }
        }
        ASSERT_MPI_EQ(size_t{0}, all_gather_mismatches);
    }
    ASSERT_MPI_TRUE(!checkFlushFlag || RcclUnitTesting::hasPublishedGdrFlushFlag(comm));
}

/**
 * Alternating covers sequential launches. Sharing also lets ReduceScatter and AllGather
 * queue proxy ops onto the same connection and step counter inside one ncclGroupStart/End,
 * before either kernel runs. That is a different interleaving than back-to-back launches.
 *
 * The two collectives use independent buffers so a group launch cannot race a producer-consumer
 * dependency. Values are distinct so a wrong data-block index still shows up as a permutation.
 * Runs in both sharing modes.
 */
TEST_F(PatSharedConnectionMPITest, GroupedReduceScatterAndAllGatherOnOneCommunicator)
{
    if(const char* why = patSkipReason())
    {
        GTEST_SKIP() << why;
    }

    PatTestEnv env;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    ASSERT_MPI_FALSE(comm->initAlgoChannels[NCCL_ALGO_PAT]);

    constexpr int    kIterations   = 8;
    constexpr size_t kCountPerRank = 1024;
    const size_t     nranks        = static_cast<size_t>(comm->nRanks);
    const size_t     total         = kCountPerRank * nranks;
    const size_t     rank_offset   = static_cast<size_t>(comm->rank) * kCountPerRank;

    void* rs_send = nullptr;
    void* rs_recv = nullptr;
    void* ag_send = nullptr;
    void* ag_recv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&rs_send, total * sizeof(double)));
    auto rs_send_guard = makeDeviceBufferAutoGuard(rs_send);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&rs_recv, kCountPerRank * sizeof(double)));
    auto rs_recv_guard = makeDeviceBufferAutoGuard(rs_recv);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&ag_send, kCountPerRank * sizeof(double)));
    auto ag_send_guard = makeDeviceBufferAutoGuard(ag_send);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&ag_recv, total * sizeof(double)));
    auto ag_recv_guard = makeDeviceBufferAutoGuard(ag_recv);

    std::vector<double> rs_input(total);
    std::vector<double> rs_result(kCountPerRank);
    std::vector<double> ag_input(kCountPerRank);
    std::vector<double> ag_result(total);

    TEST_INFO("grouped RS+AG: %d iterations, %zu ranks, %zu KiB/collective",
              kIterations,
              nranks,
              total * sizeof(double) / 1024);

    for(int iter = 0; iter < kIterations; ++iter)
    {
        SCOPED_TRACE("iteration " + std::to_string(iter));

        for(size_t i = 0; i < total; ++i)
        {
            rs_input[i] = static_cast<double>(static_cast<size_t>(iter) * total + i + 1);
        }
        for(size_t i = 0; i < kCountPerRank; ++i)
        {
            ag_input[i] = static_cast<double>(
                (static_cast<size_t>(iter) + 1) * total + rank_offset + i + 1);
        }
        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(rs_send, rs_input.data(), total * sizeof(double), hipMemcpyHostToDevice));
        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(ag_send, ag_input.data(), kCountPerRank * sizeof(double), hipMemcpyHostToDevice));

        ASSERT_MPI_EQ(ncclSuccess, ncclGroupStart());
        ASSERT_MPI_EQ(ncclSuccess,
                      ncclReduceScatter(rs_send,
                                        rs_recv,
                                        kCountPerRank,
                                        ncclDouble,
                                        ncclSum,
                                        comm,
                                        getActiveStream()));
        ASSERT_MPI_EQ(
            ncclSuccess,
            ncclAllGather(ag_send, ag_recv, kCountPerRank, ncclDouble, comm, getActiveStream()));
        ASSERT_MPI_EQ(ncclSuccess, ncclGroupEnd());
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        if(iter == 0)
        {
            ASSERT_MPI_TRUE(comm->initAlgoChannels[NCCL_ALGO_PAT]);
        }

        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(rs_result.data(),
                      rs_recv,
                      kCountPerRank * sizeof(double),
                      hipMemcpyDeviceToHost));
        ASSERT_MPI_EQ(
            hipSuccess,
            hipMemcpy(ag_result.data(), ag_recv, total * sizeof(double), hipMemcpyDeviceToHost));

        size_t rs_mismatches = 0;
        for(size_t i = 0; i < kCountPerRank; ++i)
        {
            const double expected = rs_input[rank_offset + i] * static_cast<double>(nranks);
            if(rs_result[i] != expected)
            {
                ++rs_mismatches;
            }
        }
        ASSERT_MPI_EQ(size_t{0}, rs_mismatches);

        size_t ag_mismatches = 0;
        for(int peer = 0; peer < comm->nRanks; ++peer)
        {
            for(size_t i = 0; i < kCountPerRank; ++i)
            {
                const double expected = static_cast<double>(
                    (static_cast<size_t>(iter) + 1) * total
                    + static_cast<size_t>(peer) * kCountPerRank + i + 1);
                if(ag_result[static_cast<size_t>(peer) * kCountPerRank + i] != expected)
                {
                    ++ag_mismatches;
                }
            }
        }
        ASSERT_MPI_EQ(size_t{0}, ag_mismatches);
    }
}

namespace
{
    enum class SizeTier
    {
        Short,
        Large,
        Count
    };

    constexpr const char* kSizeTierNames[] = {"short", "large"};
    static_assert(sizeof(kSizeTierNames) / sizeof(kSizeTierNames[0])
                      == static_cast<size_t>(SizeTier::Count),
                  "kSizeTierNames needs one entry per SizeTier");

    constexpr const char* kDtypeNames[] = {"int8",
                                           "uint8",
                                           "int32",
                                           "uint32",
                                           "int64",
                                           "uint64",
                                           "fp16",
                                           "fp32",
                                           "fp64",
                                           "bf16",
                                           "fp8e4m3",
                                           "fp8e5m2"};
    static_assert(sizeof(kDtypeNames) / sizeof(kDtypeNames[0])
                      == static_cast<size_t>(ncclNumTypes),
                  "kDtypeNames needs one entry per ncclDataType_t");

    constexpr const char* sizeTierName(SizeTier tier)
    {
        return kSizeTierNames[static_cast<size_t>(tier)];
    }

    constexpr const char* dtypeName(ncclDataType_t dtype)
    {
        return kDtypeNames[static_cast<size_t>(dtype)];
    }

    struct DtypeSizeCase
    {
        ncclDataType_t dtype;
        SizeTier       sizeTier;
    };

    constexpr DtypeSizeCase kShortTierCases[] = {
        {ncclInt8, SizeTier::Short},
        {ncclUint8, SizeTier::Short},
        {ncclInt32, SizeTier::Short},
        {ncclUint32, SizeTier::Short},
        {ncclInt64, SizeTier::Short},
        {ncclUint64, SizeTier::Short},
        {ncclFloat16, SizeTier::Short},
        {ncclFloat32, SizeTier::Short},
        {ncclFloat64, SizeTier::Short},
        {ncclBfloat16, SizeTier::Short},
        {ncclFloat8e4m3, SizeTier::Short},
        {ncclFloat8e5m2, SizeTier::Short},
    };

    constexpr DtypeSizeCase kLargeTierCases[] = {
        {ncclFloat32, SizeTier::Large},
        {ncclBfloat16, SizeTier::Large},
        {ncclFloat8e4m3, SizeTier::Large},
    };

    std::vector<DtypeSizeCase> allDtypeSizeCases()
    {
        std::vector<DtypeSizeCase> cases(std::begin(kShortTierCases), std::end(kShortTierCases));
        cases.insert(cases.end(), std::begin(kLargeTierCases), std::end(kLargeTierCases));
        return cases;
    }

    // Unequal on purpose: a uniform bucket size would let a per-plan sizing bug cancel out across the burst.
    constexpr size_t kBucketCounts[] = {64, 128, 256, 512, 1024, 2048};
    constexpr size_t kBucketCountsPeriod = sizeof(kBucketCounts) / sizeof(kBucketCounts[0]);

    constexpr size_t largestBucketCount()
    {
        size_t largest = 0;
        for(size_t i = 0; i < kBucketCountsPeriod; ++i)
        {
            if(kBucketCounts[i] > largest)
            {
                largest = kBucketCounts[i];
            }
        }
        return largest;
    }

    constexpr size_t kLargestBucket = largestBucketCount();

    constexpr int kNcclStatusOffset = 1000;

    template <typename T>
    T makeStorageValue(int value)
    {
        return static_cast<T>(value);
    }

    template <>
    __half makeStorageValue<__half>(int value)
    {
        return __float2half(static_cast<float>(value));
    }

    template <>
    hip_bfloat16 makeStorageValue<hip_bfloat16>(int value)
    {
        return hip_bfloat16(static_cast<float>(value));
    }

    template <>
    rccl_float8 makeStorageValue<rccl_float8>(int value)
    {
        return rccl_float8(static_cast<float>(value));
    }

    template <>
    rccl_bfloat8 makeStorageValue<rccl_bfloat8>(int value)
    {
        return rccl_bfloat8(static_cast<float>(value));
    }

    template <typename T>
    float storageValueAsFloat(T value)
    {
        return static_cast<float>(value);
    }

    template <>
    float storageValueAsFloat<__half>(__half value)
    {
        return __half2float(value);
    }
}

class PersistentCommunicatorMPITest
    : public MPITestBase
    , public ::testing::WithParamInterface<DtypeSizeCase>
{
protected:
    // A reduced element sums at most nranks 0/1 terms, and fp8e5m2 holds consecutive integers exactly only up to 8.
    static constexpr int kMaxRanksAssumed = 8;

    static constexpr int    kSteps           = 64;
    static constexpr int    kGradientBuckets = 24;
    static constexpr size_t kParamCount      = 1024;
    static constexpr size_t kActivationCount = 1024;
    static constexpr size_t kMetricCount     = 64;
    static constexpr size_t kShortShardCount = 4096;

    // Large enough to outrun the GPU caches; every ncclTypeSize divides it, so the element count is exact.
    static constexpr size_t kLargeShardBytes = 2 * 1024 * 1024;

    // 29 gives each fill its own residue (see assert); 15 ones of 29 let the reduced sum hit every value 0..nranks.
    static constexpr size_t kContributionModulus   = 29;
    static constexpr size_t kContributionThreshold = 15;

    static_assert(kGradientBuckets + 4 <= static_cast<int>(kContributionModulus),
                  "kContributionModulus must leave a residue per bucket and payload buffer");

    // Modulus + 1 puts bucket b at residue b, so reducing the wrong bucket cannot match a neighbour's payload.
    static constexpr size_t kBucketStride = kContributionModulus + 1;

    // Distinct residues give distinct fills only while every buffer holds at least kContributionModulus elements.
    static constexpr size_t kParamIndexBase      = static_cast<size_t>(kGradientBuckets);
    static constexpr size_t kGradIndexBase       = kParamIndexBase + 1;
    static constexpr size_t kActivationIndexBase = kParamIndexBase + 2;
    static constexpr size_t kMetricIndexBase     = kParamIndexBase + 3;

    static size_t bucketCount(int bucket)
    {
        return kBucketCounts[static_cast<size_t>(bucket) % kBucketCountsPeriod];
    }

    static size_t bucketIndex(int bucket, size_t element)
    {
        return static_cast<size_t>(bucket) * kBucketStride + element;
    }

    // Step-keyed so a no-op collective leaves stale data; rank-keyed so a dropped plus doubled rank changes the sum.
    static int contribution(int step, int rank, size_t index)
    {
        return ((index + static_cast<size_t>(step) + static_cast<size_t>(rank))
                    % kContributionModulus
                < kContributionThreshold)
                   ? 1
                   : 0;
    }

    using ReducedContributionTable = std::array<int, kContributionModulus>;

    static ReducedContributionTable makeReducedContributionTable(int nranks)
    {
        ReducedContributionTable table{};
        for(size_t phase = 0; phase < kContributionModulus; ++phase)
        {
            int sum = 0;
            for(int r = 0; r < nranks; ++r)
            {
                sum += contribution(/*step=*/0, r, phase);
            }
            table[phase] = sum;
        }
        return table;
    }

    static int reducedContribution(const ReducedContributionTable& table, int step, size_t index)
    {
        return table[(index + static_cast<size_t>(step)) % kContributionModulus];
    }

    template <typename T>
    void runPersistentCommunicatorCase(ncclDataType_t dtype, size_t shard_count);
};

template <typename T>
void PersistentCommunicatorMPITest::runPersistentCommunicatorCase(ncclDataType_t dtype, size_t shard_count)
{
    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    hipStream_t stream = getActiveStream();
    ASSERT_MPI_TRUE(stream != nullptr);

    const int rank      = comm->rank;
    const int nranks    = comm->nRanks;
    const int next_rank = (rank + 1) % nranks;
    const int prev_rank = (rank - 1 + nranks) % nranks;

    const size_t total_grad = shard_count * static_cast<size_t>(nranks);

    void* param_buffer = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&param_buffer, kParamCount * sizeof(T)));
    auto param_guard = makeDeviceBufferAutoGuard(param_buffer);

    std::vector<void*>                 bucket_buffers(kGradientBuckets, nullptr);
    std::vector<DeviceBufferAutoGuard> bucket_guards;
    bucket_guards.reserve(kGradientBuckets);
    for(int b = 0; b < kGradientBuckets; ++b)
    {
        ASSERT_MPI_EQ(hipSuccess, hipMalloc(&bucket_buffers[b], bucketCount(b) * sizeof(T)));
        bucket_guards.push_back(makeDeviceBufferAutoGuard(bucket_buffers[b]));
    }

    void* grad_flat  = nullptr;
    void* grad_shard = nullptr;
    void* grad_full  = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&grad_flat, total_grad * sizeof(T)));
    auto grad_flat_guard = makeDeviceBufferAutoGuard(grad_flat);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&grad_shard, shard_count * sizeof(T)));
    auto grad_shard_guard = makeDeviceBufferAutoGuard(grad_shard);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&grad_full, total_grad * sizeof(T)));
    auto grad_full_guard = makeDeviceBufferAutoGuard(grad_full);

    void* activation_send = nullptr;
    void* activation_recv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&activation_send, kActivationCount * sizeof(T)));
    auto activation_send_guard = makeDeviceBufferAutoGuard(activation_send);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&activation_recv, kActivationCount * sizeof(T)));
    auto activation_recv_guard = makeDeviceBufferAutoGuard(activation_recv);

    void* metric_send = nullptr;
    void* metric_recv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&metric_send, kMetricCount * sizeof(T)));
    auto metric_send_guard = makeDeviceBufferAutoGuard(metric_send);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&metric_recv, kMetricCount * sizeof(T)));
    auto metric_recv_guard = makeDeviceBufferAutoGuard(metric_recv);

    std::vector<T> host_param(kParamCount);
    std::vector<T> host_bucket(kLargestBucket);
    std::vector<T> host_grad(total_grad);
    std::vector<T> host_shard(shard_count);
    std::vector<T> host_full(total_grad);
    std::vector<T> host_activation(kActivationCount);
    std::vector<T> host_metric(kMetricCount);

    const ReducedContributionTable reduced_table = makeReducedContributionTable(nranks);

    TEST_INFO("persistent communicator: %d steps, %d ranks, %d fused AllReduce buckets/step, "
              "%zu elements (%zu KiB) ReduceScatter+AllGather/step",
              kSteps,
              nranks,
              kGradientBuckets,
              total_grad,
              total_grad * sizeof(T) / 1024);

    for(int step = 0; step < kSteps; ++step)
    {
        SCOPED_TRACE("step " + std::to_string(step));

        for(size_t i = 0; i < kParamCount; ++i)
        {
            host_param[i] = makeStorageValue<T>(contribution(step, rank, kParamIndexBase + i));
        }
        for(size_t i = 0; i < total_grad; ++i)
        {
            host_grad[i] = makeStorageValue<T>(contribution(step, rank, kGradIndexBase + i));
        }
        for(size_t i = 0; i < kActivationCount; ++i)
        {
            host_activation[i]
                = makeStorageValue<T>(contribution(step, rank, kActivationIndexBase + i));
        }
        for(size_t i = 0; i < kMetricCount; ++i)
        {
            host_metric[i] = makeStorageValue<T>(contribution(step, rank, kMetricIndexBase + i));
        }

        // Not asserted per call: each ASSERT_MPI_EQ is an MPI_Allreduce, and an early return would leave a group open.
        int  step_status = 0;
        auto recordHip   = [&step_status](hipError_t status) {
            if(status != hipSuccess && step_status == 0)
            {
                step_status = static_cast<int>(status);
            }
        };
        auto recordNccl = [&step_status](ncclResult_t status) {
            if(status != ncclSuccess && step_status == 0)
            {
                step_status = kNcclStatusOffset + static_cast<int>(status);
            }
        };

        recordHip(hipMemcpy(
            param_buffer, host_param.data(), kParamCount * sizeof(T), hipMemcpyHostToDevice));
        recordHip(hipMemcpy(
            grad_flat, host_grad.data(), total_grad * sizeof(T), hipMemcpyHostToDevice));
        recordHip(hipMemcpy(activation_send,
                            host_activation.data(),
                            kActivationCount * sizeof(T),
                            hipMemcpyHostToDevice));
        recordHip(hipMemcpy(
            metric_send, host_metric.data(), kMetricCount * sizeof(T), hipMemcpyHostToDevice));
        for(int b = 0; b < kGradientBuckets; ++b)
        {
            const size_t count = bucketCount(b);
            for(size_t i = 0; i < count; ++i)
            {
                host_bucket[i] = makeStorageValue<T>(contribution(step, rank, bucketIndex(b, i)));
            }
            recordHip(hipMemcpy(
                bucket_buffers[b], host_bucket.data(), count * sizeof(T), hipMemcpyHostToDevice));
        }

        recordNccl(ncclBroadcast(
            param_buffer, param_buffer, kParamCount, dtype, /*root=*/0, comm, stream));

        recordNccl(ncclGroupStart());
        for(int b = 0; b < kGradientBuckets; ++b)
        {
            recordNccl(ncclAllReduce(bucket_buffers[b],
                                     bucket_buffers[b],
                                     bucketCount(b),
                                     dtype,
                                     ncclSum,
                                     comm,
                                     stream));
        }
        recordNccl(ncclGroupEnd());

        recordNccl(
            ncclReduceScatter(grad_flat, grad_shard, shard_count, dtype, ncclSum, comm, stream));
        recordNccl(ncclAllGather(grad_shard, grad_full, shard_count, dtype, comm, stream));

        recordNccl(ncclGroupStart());
        recordNccl(ncclSend(activation_send, kActivationCount, dtype, next_rank, comm, stream));
        recordNccl(ncclRecv(activation_recv, kActivationCount, dtype, prev_rank, comm, stream));
        recordNccl(ncclGroupEnd());

        recordNccl(ncclReduce(
            metric_send, metric_recv, kMetricCount, dtype, ncclSum, /*root=*/0, comm, stream));

        // Checked before the sync: a rank whose enqueue failed has nothing to drain and runs ahead while peers hang.
        EXPECT_EQ(0, step_status) << "rank " << rank;
        ASSERT_MPI_EQ(0, step_status);

        recordHip(hipStreamSynchronize(stream));

        recordHip(hipMemcpy(
            host_param.data(), param_buffer, kParamCount * sizeof(T), hipMemcpyDeviceToHost));
        recordHip(hipMemcpy(
            host_shard.data(), grad_shard, shard_count * sizeof(T), hipMemcpyDeviceToHost));
        recordHip(hipMemcpy(
            host_full.data(), grad_full, total_grad * sizeof(T), hipMemcpyDeviceToHost));
        recordHip(hipMemcpy(host_activation.data(),
                            activation_recv,
                            kActivationCount * sizeof(T),
                            hipMemcpyDeviceToHost));
        recordHip(hipMemcpy(
            host_metric.data(), metric_recv, kMetricCount * sizeof(T), hipMemcpyDeviceToHost));

        size_t      mismatches     = 0;
        const char* first_phase    = nullptr;
        size_t      first_index    = 0;
        float       first_expected = 0.0f;
        float       first_actual   = 0.0f;

        auto check = [&](const char* phase, size_t index, float expected, float actual) {
            if(expected == actual)
            {
                return;
            }
            if(mismatches == 0)
            {
                first_phase    = phase;
                first_index    = index;
                first_expected = expected;
                first_actual   = actual;
            }
            ++mismatches;
        };

        if(step_status == 0)
        {
            for(size_t i = 0; i < kParamCount; ++i)
            {
                check("broadcast_param",
                      kParamIndexBase + i,
                      static_cast<float>(contribution(step, /*rank=*/0, kParamIndexBase + i)),
                      storageValueAsFloat(host_param[i]));
            }

            for(int b = 0; b < kGradientBuckets; ++b)
            {
                const size_t     count         = bucketCount(b);
                const hipError_t bucket_status = hipMemcpy(host_bucket.data(),
                                                           bucket_buffers[b],
                                                           count * sizeof(T),
                                                           hipMemcpyDeviceToHost);
                recordHip(bucket_status);
                if(bucket_status != hipSuccess)
                {
                    continue;
                }
                for(size_t i = 0; i < count; ++i)
                {
                    const size_t index = bucketIndex(b, i);
                    check("allreduce_bucket",
                          index,
                          static_cast<float>(reducedContribution(reduced_table, step, index)),
                          storageValueAsFloat(host_bucket[i]));
                }
            }

            for(size_t i = 0; i < shard_count; ++i)
            {
                const size_t index
                    = kGradIndexBase + static_cast<size_t>(rank) * shard_count + i;
                check("reducescatter_shard",
                      index,
                      static_cast<float>(reducedContribution(reduced_table, step, index)),
                      storageValueAsFloat(host_shard[i]));
            }

            for(size_t i = 0; i < total_grad; ++i)
            {
                const size_t index = kGradIndexBase + i;
                check("allgather_grad_full",
                      index,
                      static_cast<float>(reducedContribution(reduced_table, step, index)),
                      storageValueAsFloat(host_full[i]));
            }

            for(size_t i = 0; i < kActivationCount; ++i)
            {
                check("p2p_activation",
                      kActivationIndexBase + i,
                      static_cast<float>(
                          contribution(step, prev_rank, kActivationIndexBase + i)),
                      storageValueAsFloat(host_activation[i]));
            }

            if(rank == 0)
            {
                for(size_t i = 0; i < kMetricCount; ++i)
                {
                    const size_t index = kMetricIndexBase + i;
                    check("reduce_metric",
                          index,
                          static_cast<float>(reducedContribution(reduced_table, step, index)),
                          storageValueAsFloat(host_metric[i]));
                }
            }
        }

        ncclResult_t async_error = ncclSuccess;
        recordNccl(ncclCommGetAsyncError(comm, &async_error));
        recordNccl(async_error);

        EXPECT_EQ(size_t{0}, mismatches)
            << "rank " << rank << ", first mismatch in phase "
            << (first_phase != nullptr ? first_phase : "none") << " at payload index "
            << first_index << ": expected " << first_expected << ", got " << first_actual;
        EXPECT_EQ(0, step_status) << "rank " << rank;
        ASSERT_MPI_TRUE(mismatches == 0 && step_status == 0);
    }
}

TEST_P(PersistentCommunicatorMPITest, HeterogeneousCollectiveAndP2pSequenceOnOneCommunicator)
{
    const DtypeSizeCase& test_case = GetParam();
    SCOPED_TRACE(std::string("dtype=") + dtypeName(test_case.dtype)
                 + " tier=" + sizeTierName(test_case.sizeTier));

    // Single node: the cache-coherence defect this targets is on intra-node P2P, which a multi-host job routes via NET.
    SKIP_UNLESS_MPI_PREREQS(/*min_processes=*/2,
                            /*max_processes=*/kMaxRanksAssumed,
                            kNoPowerOfTwoRequired,
                            /*min_nodes=*/1,
                            kRequireSingleNode);

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    const size_t shard_count
        = (test_case.sizeTier == SizeTier::Large)
              ? kLargeShardBytes / static_cast<size_t>(ncclTypeSize(test_case.dtype))
              : kShortShardCount;

    switch(test_case.dtype)
    {
    case ncclInt8: runPersistentCommunicatorCase<int8_t>(test_case.dtype, shard_count); break;
    case ncclUint8: runPersistentCommunicatorCase<uint8_t>(test_case.dtype, shard_count); break;
    case ncclInt32: runPersistentCommunicatorCase<int32_t>(test_case.dtype, shard_count); break;
    case ncclUint32: runPersistentCommunicatorCase<uint32_t>(test_case.dtype, shard_count); break;
    case ncclInt64: runPersistentCommunicatorCase<int64_t>(test_case.dtype, shard_count); break;
    case ncclUint64: runPersistentCommunicatorCase<uint64_t>(test_case.dtype, shard_count); break;
    case ncclFloat16: runPersistentCommunicatorCase<__half>(test_case.dtype, shard_count); break;
    case ncclFloat32: runPersistentCommunicatorCase<float>(test_case.dtype, shard_count); break;
    case ncclFloat64: runPersistentCommunicatorCase<double>(test_case.dtype, shard_count); break;
    case ncclBfloat16: runPersistentCommunicatorCase<hip_bfloat16>(test_case.dtype, shard_count); break;
    case ncclFloat8e4m3: runPersistentCommunicatorCase<rccl_float8>(test_case.dtype, shard_count); break;
    case ncclFloat8e5m2: runPersistentCommunicatorCase<rccl_bfloat8>(test_case.dtype, shard_count); break;
    default: FAIL() << "no storage type mapped for datatype " << static_cast<int>(test_case.dtype);
    }
}

INSTANTIATE_TEST_SUITE_P(DtypeSizeCases,
                         PersistentCommunicatorMPITest,
                         ::testing::ValuesIn(allDtypeSizeCases()),
                         [](const ::testing::TestParamInfo<DtypeSizeCase>& info) {
                             return std::string(dtypeName(info.param.dtype)) + "_"
                                    + sizeTierName(info.param.sizeTier);
                         });

/**
 * @class TrafficClassMPITest
 * @brief Test fixture for Traffic Class (QoS) configuration via ncclConfig_t.
 */
class TrafficClassMPITest : public ConfigCommMPITestBase
{
protected:
    int configured_traffic_class_ = NCCL_CONFIG_UNDEF_INT;

    void applyConfig(ncclConfig_t& config) override
    {
        config.trafficClass = configured_traffic_class_;
    }

    std::string configLabel() const override
    {
        return "trafficClass=" + std::to_string(configured_traffic_class_);
    }
};

/**
 * @test TrafficClassMPITest.ConfiguredTrafficClass
 * @brief Verify traffic class in communicator and in NCCL debug output
 *
 * Uses MPIHelpers::TestLogAssertionContext with makeCombinedAssertionLogOptions():
 * - Sets NCCL_DEBUG_FILE for this scope (before communicator init) for NCCL-native logs.
 * - Optionally matches the same line in rccl_test_rank_<r>.log when
 *   RCCL_MPI_LOG_ALL_RANKS=1 (stderr/tee). Either sink may contain the substring.
 *
 * Requires NCCL_DEBUG=INFO (or higher) for the log line to exist.
 */
TEST_F(TrafficClassMPITest, ConfiguredTrafficClass)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    constexpr int kTestTrafficClass = 46;
    configured_traffic_class_ = kTestTrafficClass;

    // The needle below is an INFO(NCCL_ENV) line. Force INFO regardless of the
    // outer NCCL_DEBUG (CI sets INFO; bundled WARN runs otherwise miss it).
    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "INFO");
    MPIHelpers::MpiEnvGuard debug_subsys("NCCL_DEBUG_SUBSYS", "ENV");
    MPIHelpers::resetNcclDebugState();

    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeCombinedAssertionLogOptions(getTestMpiRank()));

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    // Verify trafficClass in communicator
    ASSERT_MPI_EQ(getActiveCommunicator()->config.trafficClass, kTestTrafficClass);

    static constexpr const char* kTrafficClassLogNeedle = "Traffic class set to 46";
    const std::string            from_nccl               = log_ctx.readNcclDebugLog();
    const std::string            from_rank_log           = log_ctx.readPerRankStderrLog();
    const bool hit_nccl   = from_nccl.find(kTrafficClassLogNeedle) != std::string::npos;
    const bool hit_stderr = from_rank_log.find(kTrafficClassLogNeedle) != std::string::npos;
    const bool found_line = hit_nccl || hit_stderr;

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("Expected NCCL log line \"%s\": %s",
                  kTrafficClassLogNeedle,
                  found_line ? "passed" : "failed");
    }

    ASSERT_MPI_TRUE(found_line);
}

// Every layer of the traffic-class precedence chain gets a distinct value, so a
// regression reports which layer won instead of aliasing with the value it was
// supposed to override.
constexpr int kHostCommTrafficClass   = 3;   // ncclConfig_t::trafficClass
constexpr int kDeviceCommTrafficClass = 7;   // ncclDevCommRequirements::ginTrafficClass
constexpr int kEnvServiceLevel        = 5;   // NCCL_IB_SL
constexpr int kEnvTrafficClass        = 96;  // NCCL_IB_TC
constexpr int kEnvGinTrafficClass     = 104; // NCCL_GIN_IB_TC

// ibv_link_layer::IBV_LINK_LAYER_ETHERNET. On native InfiniBand the generic
// traffic-class value programs SL while the GRH traffic-class field stays zero;
// on RoCE both fields are observable.
constexpr int kIbvLinkLayerEthernet      = 2;
constexpr int kInfiniBandGrhTrafficClass = 0;

// getEnvParam() fallback: no valid service level or traffic class is negative.
constexpr int kEnvParamUnset = -1;

// qpsMatch() sentinel for QP sets whose service levels legitimately differ.
constexpr int kAnyServiceLevel = -1;

constexpr const char* kNoQpTraceSkipReason =
    "No QP RTR traces parsed: RCCL built without TRACE=ON, or the trace format changed";

// One rank on each of exactly two nodes. The QP oracle reads the leading GIN
// queue pairs of a single cross-node connection, so extra ranks would add
// connections whose attributes it does not expect.
constexpr int kTrafficClassRanks = 2;
constexpr int kTrafficClassNodes = 2;

struct GinQpTrafficClass
{
    int  link_layer;
    int  service_level;
    int  traffic_class;
    long tid;  // thread that programmed the QP, -1 when the log line has no prefix
};

struct GinTrafficClassCapture
{
    ncclResult_t create_result{ncclSuccess};
    ncclResult_t destroy_result{ncclSuccess};
    bool          proxy_handles{true};
    int           connection_count{0};
    bool          saw_create_marker{false};
    std::vector<GinQpTrafficClass> qps;
};

// QPs programmed from communicator init through the host RMA proxy connect.
struct InitQpCapture
{
    bool thread_ids_parsed{false};
    bool rma_proxy_connected{false};
    std::vector<GinQpTrafficClass> transport;  // proxy thread: collective network transport
    std::vector<GinQpTrafficClass> gin_rma;    // calling thread: GIN and the host RMA proxy
};

class GinTrafficClassMPITest : public TrafficClassMPITest
{
protected:
    static bool envParamIsUnset(const char* name)
    {
        const char* value = std::getenv(name);
        return value == nullptr || value[0] == '\0';
    }

    static bool proxyPrerequisitesMet()
    {
        const char* gin_type = std::getenv("NCCL_GIN_TYPE");
        const char* cumem    = std::getenv("NCCL_CUMEM_ENABLE");
        return gin_type != nullptr && std::string(gin_type) == "2"
            && cumem != nullptr && std::string(cumem) == "1"
            && ncclCuMemRuntimeSupported();
    }

    static std::array<int, 2> collectiveBoolSummary(bool value)
    {
        int minimum = value ? 1 : 0;
        int maximum = minimum;
        MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        return {minimum, maximum};
    }

    static std::string appendedLog(const std::string& before, const std::string& after)
    {
        return after.size() >= before.size() ? after.substr(before.size()) : after;
    }

    // Both IB network plugins print the same QP RTR TRACE line; IB-CAST prints it
    // from IbCastQpRtr. The host:pid:tid prefix is optional so that a change to
    // it only loses the thread id, which only the init-window split uses.
    static std::vector<GinQpTrafficClass> parseQpRtrTrace(const std::string& log)
    {
        const std::regex qp_pattern(R"((?::[0-9]+:([0-9]+) \[[0-9]+\] .*)?)"
                                    R"((?:ncclIbQpRtr|IbCastQpRtr):.*ll=([0-9]+).*sl: ([0-9]+) tc: ([0-9]+))");
        std::vector<GinQpTrafficClass> qps;
        for(std::sregex_iterator it(log.begin(), log.end(), qp_pattern), end; it != end; ++it)
        {
            qps.push_back({std::stoi((*it)[2].str()),
                           std::stoi((*it)[3].str()),
                           std::stoi((*it)[4].str()),
                           (*it)[1].matched ? std::stol((*it)[1].str()) : -1L});
        }
        return qps;
    }

    // The proxy thread connects the collective network transport. GIN and the
    // host RMA proxy connect on the calling thread, including the GIN contexts
    // that communicator init creates for its own device communicator.
    static InitQpCapture splitInitQps(const std::string& init_log)
    {
        InitQpCapture capture;
        const long caller = static_cast<long>(syscall(SYS_gettid));
        const std::vector<GinQpTrafficClass> qps = parseQpRtrTrace(init_log);
        capture.thread_ids_parsed = !qps.empty();
        for(const auto& qp : qps)
        {
            if(qp.tid < 0) capture.thread_ids_parsed = false;
            (qp.tid == caller ? capture.gin_rma : capture.transport).push_back(qp);
        }
        capture.rma_proxy_connected = init_log.find("ncclRmaProxyConnectOnce:") != std::string::npos;
        return capture;
    }

    // RCCL connects the collective network transport during communicator init
    // unless NCCL_RUNTIME_CONNECT=1 defers it to the first collective, so one
    // small AllReduce guarantees those QPs exist in either mode. A failure on one
    // rank skips the others out of this helper only, so callers must return on
    // HasFatalFailure() || IsSkipped() before the next collective.
    void runConnectingAllReduce()
    {
        constexpr size_t kCount = 1024;
        void* buf = nullptr;
        ASSERT_MPI_EQ(hipSuccess, hipMalloc(&buf, kCount * sizeof(float)));
        auto buf_guard = makeDeviceBufferAutoGuard(buf);
        ASSERT_MPI_EQ(hipSuccess, hipMemset(buf, 0, kCount * sizeof(float)));
        ASSERT_MPI_EQ(ncclSuccess,
                      ncclAllReduce(buf, buf, kCount, ncclFloat, ncclSum,
                                    getActiveCommunicator(), getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    }

    GinTrafficClassCapture captureGinQpTrafficClass(
        int requested_traffic_class,
        const MPIHelpers::TestLogAssertionContext& log_ctx)
    {
        GinTrafficClassCapture capture;
        const std::string before = log_ctx.readNcclDebugLog();

        ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        reqs.ginConnectionType       = NCCL_GIN_CONNECTION_FULL;
        reqs.ginContextCount         = 1;
        reqs.ginSignalCount          = 1;
        reqs.ginTrafficClass         = requested_traffic_class;

        ncclDevComm dev_comm{};
        capture.create_result = ncclDevCommCreate(getActiveCommunicator(), &reqs, &dev_comm);
        if(capture.create_result != ncclSuccess) return capture;

        capture.connection_count = dev_comm.ginConnectionCount;
        if(capture.connection_count <= 0) capture.proxy_handles = false;
        for(int connection = 0; connection < dev_comm.ginConnectionCount; ++connection)
        {
            capture.proxy_handles =
                capture.proxy_handles
                && dev_comm.ginNetDeviceTypes[connection] == NCCL_NET_DEVICE_GIN_PROXY;
        }

        // The log is sampled immediately before and after ncclDevCommCreate, so
        // the appended text covers only this device communicator. The existing
        // devCommCreate marker narrows it further to the last GIN setup.
        const std::string appended = appendedLog(before, log_ctx.readNcclDebugLog());
        const std::string marker = "devCommCreate: creating";
        const size_t marker_pos = appended.rfind(marker);
        capture.saw_create_marker = marker_pos != std::string::npos;
        const std::string qp_log =
            capture.saw_create_marker ? appended.substr(marker_pos) : appended;
        capture.qps = parseQpRtrTrace(qp_log);

        capture.destroy_result =
            ncclDevCommDestroy(getActiveCommunicator(), &dev_comm);
        return capture;
    }

    static bool qpsMatch(
        const std::vector<GinQpTrafficClass>& qps,
        int expected_service_level,
        int expected_roce_traffic_class,
        const char* kind = "GIN")
    {
        for(const auto& qp : qps)
        {
            if(expected_service_level != kAnyServiceLevel && qp.service_level != expected_service_level)
            {
                fprintf(stderr,
                        "Unexpected %s QP traffic class: ll=%d sl=%d tc=%d; "
                        "expected sl=%d\n",
                        kind,
                        qp.link_layer,
                        qp.service_level,
                        qp.traffic_class,
                        expected_service_level);
                return false;
            }
            const int expected_tc = qp.link_layer == kIbvLinkLayerEthernet
                                        ? expected_roce_traffic_class
                                        : kInfiniBandGrhTrafficClass;
            if(qp.traffic_class != expected_tc)
            {
                fprintf(stderr,
                        "Unexpected %s QP traffic class: ll=%d sl=%d tc=%d; "
                        "expected tc=%d\n",
                        kind,
                        qp.link_layer,
                        qp.service_level,
                        qp.traffic_class,
                        expected_tc);
                return false;
            }
        }
        return !qps.empty();
    }

    static bool containsEthernetQp(const std::vector<GinQpTrafficClass>& qps)
    {
        for(const auto& qp : qps)
            if(qp.link_layer == kIbvLinkLayerEthernet) return true;
        return false;
    }

    // The GIN contexts are created first inside ncclDevCommCreate, so their queue
    // pairs lead the captured window. Connections set up later in the same call,
    // such as the host RMA proxy when init has not already connected it, can
    // carry a different value, so compare only the leading run sharing one SL/TC
    // pair.
    static std::vector<GinQpTrafficClass> leadingGinQps(
        const std::vector<GinQpTrafficClass>& qps)
    {
        std::vector<GinQpTrafficClass> leading;
        for(const auto& qp : qps)
        {
            if(!leading.empty()
               && (qp.service_level != leading.front().service_level
                   || qp.traffic_class != leading.front().traffic_class))
                break;
            leading.push_back(qp);
        }
        return leading;
    }
};

// Run this case in a fresh process with NCCL_IB_SL, NCCL_IB_TC and
// NCCL_GIN_IB_TC unset. It observes the QP RTR attributes submitted to
// ibv_modify_qp, proving that a device-communicator traffic class overrides the
// host communicator value and that an unset device value falls back to it.
TEST_F(GinTrafficClassMPITest, DeviceHostPrecedence)
{
    const auto proxy_prerequisites = collectiveBoolSummary(proxyPrerequisitesMet());
    if(proxy_prerequisites[0] == 0 && proxy_prerequisites[1] == 0)
        GTEST_SKIP() << "Requires NCCL_GIN_TYPE=2 and runtime-supported cuMem";
    ASSERT_MPI_TRUE(proxy_prerequisites[0] == 1 && proxy_prerequisites[1] == 1);

    const bool local_ib_env_unset = envParamIsUnset("NCCL_IB_SL") && envParamIsUnset("NCCL_IB_TC")
                                    && envParamIsUnset("NCCL_GIN_IB_TC");
    const auto ib_env_unset = collectiveBoolSummary(local_ib_env_unset);
    if(ib_env_unset[0] == 0 && ib_env_unset[1] == 0)
        GTEST_SKIP() << "Run with NCCL_IB_SL, NCCL_IB_TC and NCCL_GIN_IB_TC unset";
    ASSERT_MPI_TRUE(ib_env_unset[0] == 1 && ib_env_unset[1] == 1);

    if(!validateTestPrerequisites(/*min_processes=*/kTrafficClassRanks,
                                  /*max_processes=*/kTrafficClassRanks,
                                  /*require_power_of_two=*/false,
                                  /*min_nodes=*/kTrafficClassNodes,
                                  /*max_nodes=*/kTrafficClassNodes))
        GTEST_SKIP() << "Requires exactly " << kTrafficClassRanks << " ranks on "
                     << kTrafficClassNodes << " nodes";

    auto reset_debug =
        makeScopeGuard([]() { MPIHelpers::resetNcclDebugState(); });
    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "TRACE");
    MPIHelpers::MpiEnvGuard debug_subsys("NCCL_DEBUG_SUBSYS", "INIT,NET");
    MPIHelpers::resetNcclDebugState();
    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

    configured_traffic_class_ = kHostCommTrafficClass;
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();

    GinTrafficClassCapture device =
        captureGinQpTrafficClass(kDeviceCommTrafficClass, log_ctx);
    ASSERT_MPI_EQ(ncclSuccess, device.create_result);
    ASSERT_MPI_EQ(ncclSuccess, device.destroy_result);
    ASSERT_MPI_GT(device.connection_count, 0);
    ASSERT_MPI_TRUE(device.proxy_handles);
    const bool local_trace_unavailable =
        device.saw_create_marker && device.qps.empty();
    const auto trace_unavailable = collectiveBoolSummary(local_trace_unavailable);
    if(trace_unavailable[0] == 1 && trace_unavailable[1] == 1)
        GTEST_SKIP() << kNoQpTraceSkipReason;
    const bool local_trace_ready = device.saw_create_marker && !device.qps.empty();
    const auto trace_ready = collectiveBoolSummary(local_trace_ready);
    ASSERT_MPI_TRUE(trace_ready[0] == 1 && trace_ready[1] == 1);
    ASSERT_MPI_TRUE(qpsMatch(leadingGinQps(device.qps),
                             /*expected_service_level=*/kDeviceCommTrafficClass,
                             /*expected_roce_traffic_class=*/kDeviceCommTrafficClass));

    // The IB context is mutable and reused, so observing the host value here
    // also proves the previous device value did not persist.
    GinTrafficClassCapture host =
        captureGinQpTrafficClass(NCCL_CONFIG_UNDEF_INT, log_ctx);
    ASSERT_MPI_EQ(ncclSuccess, host.create_result);
    ASSERT_MPI_EQ(ncclSuccess, host.destroy_result);
    ASSERT_MPI_GT(host.connection_count, 0);
    ASSERT_MPI_TRUE(host.proxy_handles);
    ASSERT_MPI_TRUE(host.saw_create_marker);
    ASSERT_MPI_TRUE(qpsMatch(leadingGinQps(host.qps),
                             /*expected_service_level=*/kHostCommTrafficClass,
                             /*expected_roce_traffic_class=*/kHostCommTrafficClass));
}

// Run in a separate process with NCCL_IB_SL=5, NCCL_IB_TC=96 and NCCL_GIN_IB_TC
// unset. Distinct values prove the two explicit IB settings independently
// override both the device-communicator value and the host communicator value.
TEST_F(GinTrafficClassMPITest, ExplicitIbEnvironmentOverrides)
{
    const auto proxy_prerequisites = collectiveBoolSummary(proxyPrerequisitesMet());
    if(proxy_prerequisites[0] == 0 && proxy_prerequisites[1] == 0)
        GTEST_SKIP() << "Requires NCCL_GIN_TYPE=2 and NCCL_CUMEM_ENABLE=1";
    ASSERT_MPI_TRUE(proxy_prerequisites[0] == 1 && proxy_prerequisites[1] == 1);

    const bool local_env_matches =
        MPIHelpers::getEnvParam<int>("NCCL_IB_SL", kEnvParamUnset) == kEnvServiceLevel
        && MPIHelpers::getEnvParam<int>("NCCL_IB_TC", kEnvParamUnset) == kEnvTrafficClass
        && envParamIsUnset("NCCL_GIN_IB_TC");
    const auto env_matches = collectiveBoolSummary(local_env_matches);
    if(env_matches[0] == 0 && env_matches[1] == 0)
        GTEST_SKIP() << "Run in a fresh process with NCCL_IB_SL=" << kEnvServiceLevel
                     << ", NCCL_IB_TC=" << kEnvTrafficClass << " and NCCL_GIN_IB_TC unset";
    ASSERT_MPI_TRUE(env_matches[0] == 1 && env_matches[1] == 1);

    if(!validateTestPrerequisites(/*min_processes=*/kTrafficClassRanks,
                                  /*max_processes=*/kTrafficClassRanks,
                                  /*require_power_of_two=*/false,
                                  /*min_nodes=*/kTrafficClassNodes,
                                  /*max_nodes=*/kTrafficClassNodes))
        GTEST_SKIP() << "Requires exactly " << kTrafficClassRanks << " ranks on "
                     << kTrafficClassNodes << " nodes";

    auto reset_debug =
        makeScopeGuard([]() { MPIHelpers::resetNcclDebugState(); });
    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "TRACE");
    MPIHelpers::MpiEnvGuard debug_subsys("NCCL_DEBUG_SUBSYS", "INIT,NET");
    MPIHelpers::resetNcclDebugState();
    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

    configured_traffic_class_ = kHostCommTrafficClass;
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();
    GinTrafficClassCapture capture =
        captureGinQpTrafficClass(kDeviceCommTrafficClass, log_ctx);
    ASSERT_MPI_EQ(ncclSuccess, capture.create_result);
    ASSERT_MPI_EQ(ncclSuccess, capture.destroy_result);
    ASSERT_MPI_GT(capture.connection_count, 0);
    ASSERT_MPI_TRUE(capture.proxy_handles);
    const bool local_trace_unavailable =
        capture.saw_create_marker && capture.qps.empty();
    const auto trace_unavailable = collectiveBoolSummary(local_trace_unavailable);
    if(trace_unavailable[0] == 1 && trace_unavailable[1] == 1)
        GTEST_SKIP() << kNoQpTraceSkipReason;
    const bool local_trace_ready = capture.saw_create_marker && !capture.qps.empty();
    const auto trace_ready = collectiveBoolSummary(local_trace_ready);
    ASSERT_MPI_TRUE(trace_ready[0] == 1 && trace_ready[1] == 1);
    const std::vector<GinQpTrafficClass> gin_qps = leadingGinQps(capture.qps);
    ASSERT_MPI_TRUE(containsEthernetQp(gin_qps));
    ASSERT_MPI_TRUE(qpsMatch(gin_qps,
                             /*expected_service_level=*/kEnvServiceLevel,
                             /*expected_roce_traffic_class=*/kEnvTrafficClass));
}

// Run in a separate process with NCCL_IB_SL=5, NCCL_IB_TC=96 and
// NCCL_GIN_IB_TC=104. NCCL_GIN_IB_TC must win on the GIN and host RMA queue pairs
// while the collective network-transport queue pairs keep NCCL_IB_TC, and neither
// may disturb the NCCL_IB_SL service level.
TEST_F(GinTrafficClassMPITest, GinIbTcOverridesIbTc)
{
    const auto proxy_prerequisites = collectiveBoolSummary(proxyPrerequisitesMet());
    if(proxy_prerequisites[0] == 0 && proxy_prerequisites[1] == 0)
        GTEST_SKIP() << "Requires NCCL_GIN_TYPE=2 and NCCL_CUMEM_ENABLE=1";
    ASSERT_MPI_TRUE(proxy_prerequisites[0] == 1 && proxy_prerequisites[1] == 1);

    const bool local_env_matches =
        MPIHelpers::getEnvParam<int>("NCCL_IB_SL", kEnvParamUnset) == kEnvServiceLevel
        && MPIHelpers::getEnvParam<int>("NCCL_IB_TC", kEnvParamUnset) == kEnvTrafficClass
        && MPIHelpers::getEnvParam<int>("NCCL_GIN_IB_TC", kEnvParamUnset) == kEnvGinTrafficClass;
    const auto env_matches = collectiveBoolSummary(local_env_matches);
    if(env_matches[0] == 0 && env_matches[1] == 0)
        GTEST_SKIP() << "Run in a fresh process with NCCL_IB_SL=" << kEnvServiceLevel
                     << ", NCCL_IB_TC=" << kEnvTrafficClass
                     << " and NCCL_GIN_IB_TC=" << kEnvGinTrafficClass;
    ASSERT_MPI_TRUE(env_matches[0] == 1 && env_matches[1] == 1);

    if(!validateTestPrerequisites(/*min_processes=*/kTrafficClassRanks,
                                  /*max_processes=*/kTrafficClassRanks,
                                  /*require_power_of_two=*/false,
                                  /*min_nodes=*/kTrafficClassNodes,
                                  /*max_nodes=*/kTrafficClassNodes))
        GTEST_SKIP() << "Requires exactly " << kTrafficClassRanks << " ranks on "
                     << kTrafficClassNodes << " nodes";

    auto reset_debug =
        makeScopeGuard([]() { MPIHelpers::resetNcclDebugState(); });
    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "TRACE");
    MPIHelpers::MpiEnvGuard debug_subsys("NCCL_DEBUG_SUBSYS", "INIT,NET");
    MPIHelpers::resetNcclDebugState();
    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

    const std::string before_init = log_ctx.readNcclDebugLog();
    configured_traffic_class_ = kHostCommTrafficClass;
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();
    runConnectingAllReduce();
    if(HasFatalFailure() || IsSkipped())
        return;
    const bool rma_proxy_enabled = ncclRmaProxyEnabled(getActiveCommunicator());
    if(rma_proxy_enabled)
        ASSERT_MPI_EQ(ncclSuccess, ncclRmaProxyConnectOnce(getActiveCommunicator()));
    const InitQpCapture init = splitInitQps(appendedLog(before_init, log_ctx.readNcclDebugLog()));

    GinTrafficClassCapture capture =
        captureGinQpTrafficClass(kDeviceCommTrafficClass, log_ctx);
    ASSERT_MPI_EQ(ncclSuccess, capture.create_result);
    ASSERT_MPI_EQ(ncclSuccess, capture.destroy_result);
    ASSERT_MPI_GT(capture.connection_count, 0);
    ASSERT_MPI_TRUE(capture.proxy_handles);
    const bool local_trace_unavailable =
        capture.saw_create_marker && capture.qps.empty();
    const auto trace_unavailable = collectiveBoolSummary(local_trace_unavailable);
    if(trace_unavailable[0] == 1 && trace_unavailable[1] == 1)
        GTEST_SKIP() << kNoQpTraceSkipReason;
    const bool local_trace_ready = capture.saw_create_marker && !capture.qps.empty();
    const auto trace_ready = collectiveBoolSummary(local_trace_ready);
    ASSERT_MPI_TRUE(trace_ready[0] == 1 && trace_ready[1] == 1);
    const std::vector<GinQpTrafficClass> gin_qps = leadingGinQps(capture.qps);
    ASSERT_MPI_TRUE(containsEthernetQp(gin_qps));
    ASSERT_MPI_TRUE(qpsMatch(gin_qps,
                             /*expected_service_level=*/kEnvServiceLevel,
                             /*expected_roce_traffic_class=*/kEnvGinTrafficClass));
    ASSERT_MPI_TRUE(init.thread_ids_parsed);
    ASSERT_MPI_TRUE(init.rma_proxy_connected || !rma_proxy_enabled);
    ASSERT_MPI_TRUE(containsEthernetQp(init.gin_rma));
    ASSERT_MPI_TRUE(qpsMatch(init.gin_rma,
                             /*expected_service_level=*/kEnvServiceLevel,
                             /*expected_roce_traffic_class=*/kEnvGinTrafficClass,
                             "GIN/RMA"));
    ASSERT_MPI_TRUE(containsEthernetQp(init.transport));
    ASSERT_MPI_TRUE(qpsMatch(init.transport,
                             /*expected_service_level=*/kEnvServiceLevel,
                             /*expected_roce_traffic_class=*/kEnvTrafficClass,
                             "transport"));
}

// Run in a separate process with NCCL_IB_SL and NCCL_IB_TC unset and
// NCCL_GIN_IB_TC=104. The GIN traffic class then overrides both the
// device-communicator and host values on the GIN and host RMA queue pairs, the
// service level still follows that device/host precedence, and the collective
// network-transport queue pairs keep the host value.
TEST_F(GinTrafficClassMPITest, GinIbTcOverridesDeviceAndHost)
{
    const auto proxy_prerequisites = collectiveBoolSummary(proxyPrerequisitesMet());
    if(proxy_prerequisites[0] == 0 && proxy_prerequisites[1] == 0)
        GTEST_SKIP() << "Requires NCCL_GIN_TYPE=2 and NCCL_CUMEM_ENABLE=1";
    ASSERT_MPI_TRUE(proxy_prerequisites[0] == 1 && proxy_prerequisites[1] == 1);

    const bool local_env_matches =
        envParamIsUnset("NCCL_IB_SL") && envParamIsUnset("NCCL_IB_TC")
        && MPIHelpers::getEnvParam<int>("NCCL_GIN_IB_TC", kEnvParamUnset) == kEnvGinTrafficClass;
    const auto env_matches = collectiveBoolSummary(local_env_matches);
    if(env_matches[0] == 0 && env_matches[1] == 0)
        GTEST_SKIP() << "Run in a fresh process with NCCL_IB_SL and NCCL_IB_TC unset and "
                     << "NCCL_GIN_IB_TC=" << kEnvGinTrafficClass;
    ASSERT_MPI_TRUE(env_matches[0] == 1 && env_matches[1] == 1);

    if(!validateTestPrerequisites(/*min_processes=*/kTrafficClassRanks,
                                  /*max_processes=*/kTrafficClassRanks,
                                  /*require_power_of_two=*/false,
                                  /*min_nodes=*/kTrafficClassNodes,
                                  /*max_nodes=*/kTrafficClassNodes))
        GTEST_SKIP() << "Requires exactly " << kTrafficClassRanks << " ranks on "
                     << kTrafficClassNodes << " nodes";

    auto reset_debug =
        makeScopeGuard([]() { MPIHelpers::resetNcclDebugState(); });
    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "TRACE");
    MPIHelpers::MpiEnvGuard debug_subsys("NCCL_DEBUG_SUBSYS", "INIT,NET");
    MPIHelpers::resetNcclDebugState();
    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeNcclDebugFileAssertionOptions(getTestMpiRank()));

    const std::string before_init = log_ctx.readNcclDebugLog();
    configured_traffic_class_ = kHostCommTrafficClass;
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    SKIP_IF_GIN_UNSUPPORTED();
    runConnectingAllReduce();
    if(HasFatalFailure() || IsSkipped())
        return;
    const bool rma_proxy_enabled = ncclRmaProxyEnabled(getActiveCommunicator());
    if(rma_proxy_enabled)
        ASSERT_MPI_EQ(ncclSuccess, ncclRmaProxyConnectOnce(getActiveCommunicator()));
    const InitQpCapture init = splitInitQps(appendedLog(before_init, log_ctx.readNcclDebugLog()));

    GinTrafficClassCapture device =
        captureGinQpTrafficClass(kDeviceCommTrafficClass, log_ctx);
    ASSERT_MPI_EQ(ncclSuccess, device.create_result);
    ASSERT_MPI_EQ(ncclSuccess, device.destroy_result);
    ASSERT_MPI_GT(device.connection_count, 0);
    ASSERT_MPI_TRUE(device.proxy_handles);
    const bool local_trace_unavailable =
        device.saw_create_marker && device.qps.empty();
    const auto trace_unavailable = collectiveBoolSummary(local_trace_unavailable);
    if(trace_unavailable[0] == 1 && trace_unavailable[1] == 1)
        GTEST_SKIP() << kNoQpTraceSkipReason;
    const bool local_trace_ready = device.saw_create_marker && !device.qps.empty();
    const auto trace_ready = collectiveBoolSummary(local_trace_ready);
    ASSERT_MPI_TRUE(trace_ready[0] == 1 && trace_ready[1] == 1);
    const std::vector<GinQpTrafficClass> device_qps = leadingGinQps(device.qps);
    ASSERT_MPI_TRUE(containsEthernetQp(device_qps));
    ASSERT_MPI_TRUE(qpsMatch(device_qps,
                             /*expected_service_level=*/kDeviceCommTrafficClass,
                             /*expected_roce_traffic_class=*/kEnvGinTrafficClass));

    GinTrafficClassCapture host =
        captureGinQpTrafficClass(NCCL_CONFIG_UNDEF_INT, log_ctx);
    ASSERT_MPI_EQ(ncclSuccess, host.create_result);
    ASSERT_MPI_EQ(ncclSuccess, host.destroy_result);
    ASSERT_MPI_GT(host.connection_count, 0);
    ASSERT_MPI_TRUE(host.proxy_handles);
    ASSERT_MPI_TRUE(host.saw_create_marker);
    const std::vector<GinQpTrafficClass> host_qps = leadingGinQps(host.qps);
    ASSERT_MPI_TRUE(containsEthernetQp(host_qps));
    ASSERT_MPI_TRUE(qpsMatch(host_qps,
                             /*expected_service_level=*/kHostCommTrafficClass,
                             /*expected_roce_traffic_class=*/kEnvGinTrafficClass));

    ASSERT_MPI_TRUE(init.thread_ids_parsed);
    ASSERT_MPI_TRUE(init.rma_proxy_connected || !rma_proxy_enabled);
    ASSERT_MPI_TRUE(containsEthernetQp(init.gin_rma));
    // The GIN bootstrap ring connects before any traffic class is configured, so
    // its sl differs from the contexts'; only the traffic class is shared.
    ASSERT_MPI_TRUE(qpsMatch(init.gin_rma,
                             /*expected_service_level=*/kAnyServiceLevel,
                             /*expected_roce_traffic_class=*/kEnvGinTrafficClass,
                             "GIN/RMA"));
    ASSERT_MPI_TRUE(containsEthernetQp(init.transport));
    ASSERT_MPI_TRUE(qpsMatch(init.transport,
                             /*expected_service_level=*/kHostCommTrafficClass,
                             /*expected_roce_traffic_class=*/kHostCommTrafficClass,
                             "transport"));
}

/**
 * @class CtaConfigMPITest
 * @brief Fixture for the CTA override paths on AMD GPUs. Injects minCTAs/maxCTAs
 *        through ncclCommInitRankConfig() and inspects the resulting comm->config
 *        and comm->nChannels.
 */
class CtaConfigMPITest : public ConfigCommMPITestBase
{
protected:
    int configured_min_ctas_ = NCCL_CONFIG_UNDEF_INT;
    int configured_max_ctas_ = NCCL_CONFIG_UNDEF_INT;

    void applyConfig(ncclConfig_t& config) override
    {
        config.minCTAs = configured_min_ctas_;
        config.maxCTAs = configured_max_ctas_;
    }

    std::string configLabel() const override
    {
        return "minCTAs=" + std::to_string(configured_min_ctas_)
             + " maxCTAs=" + std::to_string(configured_max_ctas_);
    }
};

/**
 * @test CtaConfigMPITest.ConfigOverrideAppliesMinMaxCTAs
 * @brief ncclConfig_t minCTAs/maxCTAs land in comm->config and clamp
 *        comm->nChannels into [minCTAs, maxCTAs].
 */
TEST_F(CtaConfigMPITest, ConfigOverrideAppliesMinMaxCTAs)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    constexpr int kMinCTAs = 2;
    constexpr int kMaxCTAs = 4;
    configured_min_ctas_   = kMinCTAs;
    configured_max_ctas_   = kMaxCTAs;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);

    // Config-override path: ncclConfig_t values are accepted into comm->config.
    ASSERT_MPI_EQ(comm->config.minCTAs, kMinCTAs);
    ASSERT_MPI_EQ(comm->config.maxCTAs, kMaxCTAs);

    ASSERT_MPI_TRUE(comm->nChannels >= kMinCTAs);
    ASSERT_MPI_TRUE(comm->nChannels <= kMaxCTAs);

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("minCTAs=%d maxCTAs=%d -> nChannels=%d",
                  comm->config.minCTAs,
                  comm->config.maxCTAs,
                  comm->nChannels);
    }
}

/**
 * @test CtaConfigMPITest.EnvKnobsApplyMinMaxCTAs
 * @brief NCCL_MIN_CTAS / NCCL_MAX_CTAS env knobs override comm->config; skips when unset.
 */
TEST_F(CtaConfigMPITest, EnvKnobsApplyMinMaxCTAs)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    const char* min_env = std::getenv("NCCL_MIN_CTAS");
    const char* max_env = std::getenv("NCCL_MAX_CTAS");
    if(min_env == nullptr && max_env == nullptr)
    {
        GTEST_SKIP() << "NCCL_MIN_CTAS / NCCL_MAX_CTAS not set; run under the CTA env CI tier.";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);

    // Env-knob path: NCCL_MIN_CTAS / NCCL_MAX_CTAS override comm->config.
    if(min_env != nullptr)
    {
        const int expected_min = std::atoi(min_env);
        ASSERT_MPI_EQ(comm->config.minCTAs, expected_min);
        ASSERT_MPI_TRUE(comm->nChannels >= expected_min);
    }
    if(max_env != nullptr)
    {
        const int expected_max = std::atoi(max_env);
        ASSERT_MPI_EQ(comm->config.maxCTAs, expected_max);
        ASSERT_MPI_TRUE(comm->nChannels <= expected_max);
    }

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("env NCCL_MIN_CTAS=%s NCCL_MAX_CTAS=%s -> config min=%d max=%d nChannels=%d",
                  min_env ? min_env : "(unset)",
                  max_env ? max_env : "(unset)",
                  comm->config.minCTAs,
                  comm->config.maxCTAs,
                  comm->nChannels);
    }
}

/**
 * @test CtaConfigMPITest.EnvKnobsIgnoreNonPositiveCTAs
 * @brief Negative test: env values <= 0 are rejected and config resolves to its positive default; skips when no knob is non-positive.
 */
TEST_F(CtaConfigMPITest, EnvKnobsIgnoreNonPositiveCTAs)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    const char* min_env     = std::getenv("NCCL_MIN_CTAS");
    const char* max_env     = std::getenv("NCCL_MAX_CTAS");
    const bool  min_nonpos  = (min_env != nullptr && std::atoi(min_env) <= 0);
    const bool  max_nonpos  = (max_env != nullptr && std::atoi(max_env) <= 0);
    if(!min_nonpos && !max_nonpos)
    {
        GTEST_SKIP() << "Negative CTA env test: set NCCL_MIN_CTAS and/or NCCL_MAX_CTAS <= 0.";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);

    if(min_nonpos)
    {
        ASSERT_MPI_TRUE(comm->config.minCTAs > 0);
    }
    if(max_nonpos)
    {
        ASSERT_MPI_TRUE(comm->config.maxCTAs > 0);
    }

    // Comm still initialized with a usable channel count (not clamped to 0).
    ASSERT_MPI_TRUE(comm->nChannels >= 1);

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("rejected non-positive CTAs -> config min=%d max=%d nChannels=%d",
                  comm->config.minCTAs,
                  comm->config.maxCTAs,
                  comm->nChannels);
    }
}

/**
 * @test CtaConfigMPITest.DefaultConfigDoesNotClampChannels
 * @brief Guard: with no min/maxCTAs (config or env), the maxCTAs clamp is a no-op and does not reduce nChannels; skips when the env knobs are set.
 */
TEST_F(CtaConfigMPITest, DefaultConfigDoesNotClampChannels)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    if(std::getenv("NCCL_MIN_CTAS") != nullptr || std::getenv("NCCL_MAX_CTAS") != nullptr)
    {
        GTEST_SKIP() << "NCCL_MIN_CTAS / NCCL_MAX_CTAS set; this test validates the default (unset) path.";
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);

    // Default maxCTAs (MAXCHANNELS) must be >= nChannels, i.e. the cap did not reduce the channel count.
    ASSERT_MPI_TRUE(comm->nChannels >= 1);
    ASSERT_MPI_TRUE(comm->config.maxCTAs >= comm->nChannels);

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("default config -> maxCTAs=%d nChannels=%d (cap is a no-op)",
                  comm->config.maxCTAs,
                  comm->nChannels);
    }
}

namespace
{
/**
 * @brief True if any single line of `log` contains both `needle_a` and `needle_b`.
 *
 * Used to disambiguate log substrings that appear verbatim in more than one
 * INFO call site (e.g. "- Destroy COMPLETE" is emitted by both commFree() and
 * COLLTRACE): a plain std::string::find() on the combined log would be
 * satisfied by either line, so same-line co-occurrence is required instead.
 */
bool logHasLineContainingBoth(const std::string& log, const char* needle_a, const char* needle_b)
{
    std::size_t line_start = 0;
    while(line_start <= log.size())
    {
        const std::size_t line_end = log.find('\n', line_start);
        const std::size_t line_len = (line_end == std::string::npos) ? std::string::npos : (line_end - line_start);
        const std::string line     = log.substr(line_start, line_len);
        if(line.find(needle_a) != std::string::npos && line.find(needle_b) != std::string::npos)
        {
            return true;
        }
        if(line_end == std::string::npos)
        {
            break;
        }
        line_start = line_end + 1;
    }
    return false;
}
} // namespace

/**
 * @class DestroySubsysMPITest
 * @brief Regression coverage for the NCCL 2.30.3 log-volume-reduction cherry-pick
 *        (upstream sync PR #6837 brought in NCCL_DESTROY and retagged the shared
 *        comm-destroy/plugin-unload call sites; this covers the RCCL-only call
 *        sites the sync did not touch: COLLTRACE's destroy-time INFO lines).
 *
 * NCCL_DESTROY is not part of the default NCCL_DEBUG_SUBSYS mask
 * (NCCL_INIT | NCCL_BOOTSTRAP | NCCL_ENV), so destroy/teardown INFO lines
 * disappear from plain `NCCL_DEBUG=INFO` output while remaining reachable via
 * `NCCL_DEBUG_SUBSYS=DESTROY` (or ALL). These tests use the
 * "comm ... - Destroy COMPLETE" line emitted unconditionally from commFree()
 * (src/init.cc) as the marker, since it fires on every plain ncclCommDestroy().
 */
class DestroySubsysMPITest : public MPITestBase {};

/**
 * @test DestroySubsysMPITest.DefaultSubsys_ExcludesDestroyNoise
 * @brief Under the default subsystem mask, destroy-time INFO noise must be absent.
 */
TEST_F(DestroySubsysMPITest, DefaultSubsys_ExcludesDestroyNoise)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    MPIHelpers::MpiEnvGuard debugGuard("NCCL_DEBUG", "INFO");
    // Force NCCL_DEBUG_SUBSYS unset so RCCL falls back to its default mask,
    // regardless of any ambient value left by CI or a previous test.
    MPIHelpers::MpiEnvUnsetGuard subsysGuard("NCCL_DEBUG_SUBSYS");
    // Enable the RCCL-only COLLTRACE latency profiler so ncclCommInitRank*()
    // actually constructs a CollTrace instance and its destroy-time INFO
    // lines get emitted. Without this, collTraceInit() (gated on this env
    // var) never runs and this test would only exercise the shared
    // commFree() marker, not the COLLTRACE-specific retag this PR fixes.
    MPIHelpers::MpiEnvGuard latencyProfilerGuard("RCCL_LATENCY_PROFILER", "1");
    MPIHelpers::resetNcclDebugState();

    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeCombinedAssertionLogOptions(getTestMpiRank()));

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    // Destroy while log_ctx is still alive so destroy-time output is captured
    // before TearDown() restores NCCL_DEBUG_FILE (and possibly unlinks the log).
    ASSERT_MPI_EQ(ncclSuccess, cleanupTestCommunicator());

    static constexpr const char* kCollTraceDestroyNeedle = "- Destroy START"; // unique to CollTrace::~CollTrace()
    const std::string            from_nccl               = log_ctx.readNcclDebugLog();
    const std::string            from_rank_log            = log_ctx.readPerRankStderrLog();
    const std::string            combined                 = from_nccl + from_rank_log;
    // "comm " (with trailing space) + "- Destroy COMPLETE" on the same line is
    // specific to commFree()'s "comm %p rank ... - %s COMPLETE" line; the
    // substring "- Destroy COMPLETE" alone would also match COLLTRACE's
    // "COLLTRACE: commHash ... - Destroy COMPLETE" line.
    const bool hit_comm_free = logHasLineContainingBoth(combined, "comm ", "- Destroy COMPLETE");
    const bool hit_colltrace = combined.find(kCollTraceDestroyNeedle) != std::string::npos;

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("commFree() destroy marker under default subsys mask: %s",
                   hit_comm_free ? "unexpectedly present" : "correctly absent");
        TEST_INFO("COLLTRACE destroy marker under default subsys mask: %s",
                   hit_colltrace ? "unexpectedly present" : "correctly absent");
    }

    ASSERT_MPI_FALSE(hit_comm_free);
    ASSERT_MPI_FALSE(hit_colltrace);
}

/**
 * @test DestroySubsysMPITest.DestroySubsys_IncludesDestroyNoise
 * @brief With NCCL_DEBUG_SUBSYS=DESTROY, the same destroy-time INFO line must be visible.
 */
TEST_F(DestroySubsysMPITest, DestroySubsys_IncludesDestroyNoise)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    MPIHelpers::MpiEnvGuard debugGuard("NCCL_DEBUG", "INFO");
    MPIHelpers::MpiEnvGuard subsysGuard("NCCL_DEBUG_SUBSYS", "DESTROY");
    // See DefaultSubsys_ExcludesDestroyNoise: without this, CollTrace is never
    // constructed and this test would not exercise the COLLTRACE-specific retag.
    MPIHelpers::MpiEnvGuard latencyProfilerGuard("RCCL_LATENCY_PROFILER", "1");
    MPIHelpers::resetNcclDebugState();

    MPIHelpers::TestLogAssertionContext log_ctx(
        MPIHelpers::makeCombinedAssertionLogOptions(getTestMpiRank()));

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ASSERT_MPI_EQ(ncclSuccess, cleanupTestCommunicator());

    static constexpr const char* kCollTraceDestroyNeedle = "- Destroy START"; // unique to CollTrace::~CollTrace()
    const std::string            from_nccl               = log_ctx.readNcclDebugLog();
    const std::string            from_rank_log            = log_ctx.readPerRankStderrLog();
    const std::string            combined                 = from_nccl + from_rank_log;
    // "comm " (with trailing space) + "- Destroy COMPLETE" on the same line is
    // specific to commFree()'s "comm %p rank ... - %s COMPLETE" line; the
    // substring "- Destroy COMPLETE" alone would also match COLLTRACE's
    // "COLLTRACE: commHash ... - Destroy COMPLETE" line.
    const bool hit_comm_free = logHasLineContainingBoth(combined, "comm ", "- Destroy COMPLETE");
    const bool hit_colltrace = combined.find(kCollTraceDestroyNeedle) != std::string::npos;

    if(getTestMpiRank() == 0)
    {
        TEST_INFO("commFree() destroy marker under NCCL_DEBUG_SUBSYS=DESTROY: %s",
                   hit_comm_free ? "present" : "unexpectedly absent");
        TEST_INFO("COLLTRACE destroy marker under NCCL_DEBUG_SUBSYS=DESTROY: %s",
                   hit_colltrace ? "present" : "unexpectedly absent");
    }

    ASSERT_MPI_TRUE(hit_comm_free);
    ASSERT_MPI_TRUE(hit_colltrace);
}

/**
 * @class GinRmaContextMPITest
 * @brief Inspects the GIN and RMA plugin contexts bound at communicator init
 *        time. No data path is stood up, only the plugin state is read.
 */
class GinRmaContextMPITest : public ConfigCommMPITestBase
{
protected:
    // ncclCommInitChildComm() derives shareResources from the parent config, not
    // from the config handed to ncclCommSplit(), so splitShare has to be set here.
    void applyConfig(ncclConfig_t& config) override
    {
        config.splitShare = 1;
    }

    std::string configLabel() const override
    {
        return "splitShare=1";
    }

    struct ncclComm* ActiveComm()
    {
        return getActiveCommunicator();
    }
};

/**
 * @test GinRmaContextMPITest.RmaAndGinFinalizeWithSplitComm
 * @brief With both plugins initialized, RMA and GIN must hold separate
 *        contexts that a split child inherits and finalize can release.
 */
TEST_F(GinRmaContextMPITest, RmaAndGinFinalizeWithSplitComm)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    struct ncclComm* parent = ActiveComm();
    ASSERT_MPI_TRUE(parent != nullptr);
    ASSERT_MPI_TRUE(parent->sharedRes != nullptr);

    if(parent->ginState.numActiveBackends == 0 ||
       parent->ginState.backends[0].ginInstance == nullptr ||
       parent->rmaState.rmaProxyState.ncclRma == nullptr)
    {
        GTEST_SKIP() << "Requires both the GIN and RMA plugins enabled on this host";
    }

    // One internal backend serves both roles, so the contexts are distinct
    // only when RMA owns a separate field.
    void* ginInstance = parent->ginState.backends[0].ginInstance;
    ASSERT_MPI_TRUE(ginInstance != nullptr);
    ASSERT_MPI_TRUE(parent->rmaContext != nullptr);
    ASSERT_MPI_TRUE(ginInstance != parent->rmaContext);

    // The parent shares its resources, so the child inherits both contexts
    // instead of initializing the plugins again.
    ncclComm_t splitComm = nullptr;
    ASSERT_MPI_EQ(ncclSuccess,
                  ncclCommSplit(getActiveCommunicator(), 0, getTestMpiRank(), &splitComm, nullptr));

    struct ncclComm* child = splitComm;
    ASSERT_MPI_TRUE(child->sharedRes == parent->sharedRes);
    ASSERT_MPI_TRUE(child->ginState.backends[0].ginInstance == ginInstance);
    ASSERT_MPI_TRUE(child->rmaContext == parent->rmaContext);

    // Destroy the parent first so the child holds the last reference and
    // finalizes both plugins against the contexts it inherited.
    ASSERT_MPI_EQ(ncclSuccess, cleanupTestCommunicator());
    ASSERT_MPI_EQ(ncclSuccess, ncclCommDestroy(splitComm));
}

/**
 * @class GraphStreamOrderingConfigMPITest
 * @brief Validates NCCL 2.30 graphStreamOrdering config parsing and compatibility
 *        rules (see NCCL_GRAPH_STREAM_ORDERING in env.rst).
 */
class GraphStreamOrderingConfigMPITest : public ConfigCommMPITestBase
{
protected:
    int configured_graph_stream_ordering_ = NCCL_CONFIG_UNDEF_INT;
    int configured_graph_usage_mode_      = NCCL_CONFIG_UNDEF_INT;

    void applyConfig(ncclConfig_t& config) override
    {
        config.graphStreamOrdering = configured_graph_stream_ordering_;
        config.graphUsageMode      = configured_graph_usage_mode_;
    }

    std::string configLabel() const override
    {
        return "graphStreamOrdering=" + std::to_string(configured_graph_stream_ordering_)
             + " graphUsageMode=" + std::to_string(configured_graph_usage_mode_);
    }

    static int graphStreamOrderingEnv()
    {
        return MPIHelpers::getEnvParam<int>("NCCL_GRAPH_STREAM_ORDERING",
                                            NCCL_CONFIG_UNDEF_INT);
    }

    // envConfigOverride() lets NCCL_GRAPH_MIXING_SUPPORT 0/1 overwrite graphUsageMode (0->0,
    // 1->2), so the value set by applyConfig() would not stick.
    static bool mixingEnvOverridesUsageMode()
    {
        const int mixing = MPIHelpers::getEnvParam<int>("NCCL_GRAPH_MIXING_SUPPORT",
                                                        NCCL_CONFIG_UNDEF_INT);
        return mixing == 0 || mixing == 1;
    }
};

/**
 * @test GraphStreamOrderingConfigMPITest.ConfigOverrideAppliesGraphStreamOrdering
 * @brief ncclConfig_t graphStreamOrdering is stored on comm->config when env is unset.
 *
 * NCCL 2.30.7 upstream applies NCCL_GRAPH_STREAM_ORDERING after ncclConfig_t in
 * envConfigOverride(), so this test requires the env var to be absent.
 */
TEST_F(GraphStreamOrderingConfigMPITest, ConfigOverrideAppliesGraphStreamOrdering)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    if(graphStreamOrderingEnv() != NCCL_CONFIG_UNDEF_INT)
    {
        GTEST_SKIP() << "NCCL_GRAPH_STREAM_ORDERING must not be set; upstream NCCL "
                        "envConfigOverride() overrides explicit ncclConfig_t graphStreamOrdering.";
    }
    if(mixingEnvOverridesUsageMode())
    {
        GTEST_SKIP() << "NCCL_GRAPH_MIXING_SUPPORT must not be set to 0 or 1; it overwrites "
                        "the graphUsageMode this test configures.";
    }

    configured_graph_stream_ordering_ = 0;
    configured_graph_usage_mode_      = 1;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    ASSERT_MPI_EQ(comm->config.graphStreamOrdering, 0);
    ASSERT_MPI_EQ(comm->config.graphUsageMode, 1);
}

/**
 * @test GraphStreamOrderingConfigMPITest.IncompatibleMixingFallsBackToEnabledOrdering
 * @brief graphStreamOrdering=0 with graphUsageMode=2 is unsupported and falls back to 1.
 */
TEST_F(GraphStreamOrderingConfigMPITest, IncompatibleMixingFallsBackToEnabledOrdering)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    const int graphStreamOrdering = graphStreamOrderingEnv();
    if(graphStreamOrdering != NCCL_CONFIG_UNDEF_INT && graphStreamOrdering != 0)
    {
        GTEST_SKIP() << "NCCL_GRAPH_STREAM_ORDERING must be unset or 0; value 1 sets "
                        "graphStreamOrdering=1 before the incompatible-mixing fallback, which "
                        "would then not be exercised.";
    }
    if(mixingEnvOverridesUsageMode())
    {
        GTEST_SKIP() << "NCCL_GRAPH_MIXING_SUPPORT must not be set to 0 or 1; it overwrites "
                        "the graphUsageMode this test configures.";
    }

    configured_graph_stream_ordering_ = 0;
    configured_graph_usage_mode_      = 2;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    ASSERT_MPI_EQ(comm->config.graphStreamOrdering, 1);
    ASSERT_MPI_EQ(comm->config.graphUsageMode, 2);
}

/**
 * @test GraphStreamOrderingConfigMPITest.EnvOverrideAppliesGraphStreamOrdering
 * @brief NCCL_GRAPH_STREAM_ORDERING overrides ncclConfig_t graphStreamOrdering at init.
 */
TEST_F(GraphStreamOrderingConfigMPITest, EnvOverrideAppliesGraphStreamOrdering)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    const int expected = graphStreamOrderingEnv();
    if(expected != 0 && expected != 1)
    {
        GTEST_SKIP() << "NCCL_GRAPH_STREAM_ORDERING must be set to 0 or 1";
    }
    if(mixingEnvOverridesUsageMode())
    {
        GTEST_SKIP() << "NCCL_GRAPH_MIXING_SUPPORT must not be set to 0 or 1; it overwrites "
                        "the graphUsageMode this test configures.";
    }

    // Set config to the opposite value; upstream NCCL envConfigOverride() must win.
    configured_graph_stream_ordering_ = (expected == 0) ? 1 : 0;
    configured_graph_usage_mode_      = 1;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    ASSERT_MPI_EQ(comm->config.graphStreamOrdering, expected);
}

/**
 * @test GraphStreamOrderingConfigMPITest.DisabledOrderingGraphCaptureSmoke
 * @brief graphStreamOrdering=0 with graphUsageMode=1 captures and replays AllReduce.
 *
 * Captures the same collective into two graphs and replays both, so the first/subsequent
 * capture split of the origin-stream path is covered rather than just the single-capture
 * case. Both graphs are launched on one stream with a host sync between them, so the
 * cross-graph serialEvent dependency is not itself exercised.
 *
 * Requires effective ordering 0. Skips when NCCL_GRAPH_STREAM_ORDERING is set to 1,
 * because upstream NCCL envConfigOverride() would override config graphStreamOrdering=0.
 */
TEST_F(GraphStreamOrderingConfigMPITest, DisabledOrderingGraphCaptureSmoke)
{
    ASSERT_MPI_TRUE(validateTestPrerequisites(kMinProcessesForMPI));

    const int graphStreamOrdering = graphStreamOrderingEnv();
    if(graphStreamOrdering != NCCL_CONFIG_UNDEF_INT && graphStreamOrdering != 0)
    {
        GTEST_SKIP() << "NCCL_GRAPH_STREAM_ORDERING must be unset or 0; value 1 overrides config "
                        "graphStreamOrdering=0 in upstream NCCL.";
    }
    if(mixingEnvOverridesUsageMode())
    {
        GTEST_SKIP() << "NCCL_GRAPH_MIXING_SUPPORT must not be set to 0 or 1; it overwrites "
                        "the graphUsageMode this test configures.";
    }

    configured_graph_stream_ordering_ = 0;
    configured_graph_usage_mode_      = 1;

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm = getActiveCommunicator();
    ASSERT_MPI_TRUE(comm != nullptr);
    ASSERT_MPI_EQ(comm->config.graphStreamOrdering, 0);

    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendBuf, sizeof(float)));
    auto sendGuard = makeDeviceBufferAutoGuard(sendBuf);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvBuf, sizeof(float)));
    auto recvGuard = makeDeviceBufferAutoGuard(recvBuf);

    const float sendVal = static_cast<float>(getTestMpiRank() + 1.0f);
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(sendBuf, &sendVal, sizeof(float), hipMemcpyHostToDevice));

    constexpr int  kGraphs             = 2;
    hipGraph_t     graphs[kGraphs]     = {};
    hipGraphExec_t graphExecs[kGraphs] = {};

    auto graphCleanup = makeScopeGuard([&]() {
        for(int i = 0; i < kGraphs; ++i)
        {
            if(graphExecs[i]) (void)hipGraphExecDestroy(graphExecs[i]);
            if(graphs[i]) (void)hipGraphDestroy(graphs[i]);
        }
    });

    bool captureActive = false;
    auto captureCleanup = makeScopeGuard([&]() {
        if(captureActive)
        {
            hipGraph_t abandonedGraph = nullptr;
            if(hipStreamEndCapture(getActiveStream(), &abandonedGraph) == hipSuccess &&
               abandonedGraph)
                (void)hipGraphDestroy(abandonedGraph);
        }
    });

    // Capture twice so both halves of the origin-stream path run: the first capture bootstraps
    // serialEvent on the live stream, the second must take the already-bootstrapped path.
    for(int i = 0; i < kGraphs; ++i)
    {
        const hipError_t captureBeginStatus =
            hipStreamBeginCapture(getActiveStream(), hipStreamCaptureModeThreadLocal);
        captureActive = (captureBeginStatus == hipSuccess);
        ASSERT_MPI_EQ(hipSuccess, captureBeginStatus);
        ASSERT_MPI_EQ(ncclSuccess,
                      ncclAllReduce(sendBuf, recvBuf, 1, ncclFloat, ncclSum, comm, getActiveStream()));
        const hipError_t captureEndStatus = hipStreamEndCapture(getActiveStream(), &graphs[i]);
        if(captureEndStatus == hipSuccess) captureActive = false;
        ASSERT_MPI_EQ(hipSuccess, captureEndStatus);
        ASSERT_MPI_NE(nullptr, graphs[i]);
        ASSERT_MPI_EQ(hipSuccess, hipGraphInstantiate(&graphExecs[i], graphs[i], nullptr, nullptr, 0));
    }

#if ROCM_VERSION >= 60100
    // graphStreamOrdering=0 must launch directly on the graph origin instead of acquiring
    // deviceStream.captureStream. This assertion fails if the enqueue.cc feature is reverted.
    ASSERT_MPI_TRUE(comm->sharedRes->deviceStream.captureHead == nullptr);
#endif

    const int   worldSize = MPIEnvironment::world_size;
    const float expected  = static_cast<float>(worldSize * (worldSize + 1) / 2);

    for(int i = 0; i < kGraphs; ++i)
    {
        ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0, sizeof(float)));
        ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(graphExecs[i], getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        float result = 0.0f;
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&result, recvBuf, sizeof(float), hipMemcpyDeviceToHost));

        // EXPECT_NEAR reports the values; the fatal check must be MPI-aware so one mismatching
        // rank cannot leave the others waiting in the next iteration's collective asserts.
        EXPECT_NEAR(result, expected, 1e-3f) << "graph " << i;
        ASSERT_MPI_TRUE(result >= expected - 1e-3f && result <= expected + 1e-3f);
    }
}

// Defined in rccl_wrap.cc; rccl_common.h declares only the threshold.
RCCL_PARAM_DECLARE(DirectReduceScatterDisable);

// Direct ReduceScatter (gfx950, 2-16 nodes, PXN on) splits recvcount across the grid with a remainder.
class DirectReduceScatterMPITest : public MPITestBase
{};

namespace
{
// The grid comes from the tuner: kDrsSweep consecutive counts hit remainder == grid - 1 for any
// grid up to kDrsSweep; 8191 does for powers of two, 27719 for grids 2-12. The sweep covers every
// grid only while multi-node channels stay capped at 64; raise kDrsSweep if that cap grows.
constexpr size_t   kDrsSweep      = 64;
constexpr size_t   kDrsExtra[]    = {8191, 27719};
constexpr size_t   kDrsGuard      = 256;
constexpr size_t   kDrsMinBytes   = 131072; // 2-node window in rcclUseReduceScatterDirect
constexpr size_t   kDrsMaxBytes   = 2097152;
constexpr uint32_t kDrsSentinel   = 0xA5A5A5A5u;
constexpr int      kDrsMaxRanks   = 128;

// j indexes the full send buffer, so each rank, destination slice and element is distinct.
int32_t drsSumValue(int rank, int /*nRanks*/, size_t j)
{
    return static_cast<int32_t>((j * 131 + static_cast<size_t>(rank) * 7919) % 1000003);
}

// The rank that holds the minimum rotates with j.
float drsMinValue(int rank, int nRanks, size_t j)
{
    return static_cast<float>((j * 37 % 4093) * kDrsMaxRanks + (rank + j) % nRanks);
}
} // namespace

TEST_F(DirectReduceScatterMPITest, NonGridMultipleCountsMatchHostReference)
{
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, kNoProcessLimit, kNoPowerOfTwoRequired, /*min_nodes=*/2);
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());

    ncclComm_t comm   = getActiveCommunicator();
    int        rank   = -1;
    int        nRanks = 0;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(comm, &rank));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(comm, &nRanks));

    // Read the gates the way the selector does (ncclGetEnv also sees nccl.conf and empty values).
    const int64_t threshold = rcclParamDirectReduceScatterThreshold();
    const int     nNodes    = comm->nNodes;
    const char* why        = nullptr;
    if(comm->archName == nullptr || strstr(comm->archName, "gfx950") == nullptr)
        why = "Direct ReduceScatter runs only on gfx950";
    else if(nNodes != 2 && nNodes != 4 && nNodes != 8 && nNodes != 16)
        why = "Direct ReduceScatter needs 2, 4, 8 or 16 nodes";
    else if(rcclNcclAlgoEnvIsSet())
        why = "NCCL_ALGO bypasses the RCCL algorithm selector";
    else if(rcclParamDirectReduceScatterDisable() != 0)
        why = "RCCL_DIRECT_REDUCE_SCATTER_DISABLE is set";
    else if(threshold != -1 && threshold < static_cast<int64_t>(kDrsMaxBytes))
        why = "RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD is below the sweep's 2 MiB top";
    else if(comm->pxnDisable != 0) // resolved by ncclPxnDisable during init
        why = "Direct ReduceScatter needs PXN; set NCCL_PXN_DISABLE=0";
    else if(nRanks > kDrsMaxRanks)
        why = "reference values assume at most 128 ranks";
    const std::string skip = mpiCoordinatedSkipReason(why != nullptr, why);
    if(!skip.empty())
    {
        GTEST_SKIP() << skip;
    }

    const size_t        rowBytes = sizeof(float) * nRanks;
    const size_t        first    = (kDrsMinBytes + rowBytes - 1) / rowBytes;
    std::vector<size_t> counts;
    for(size_t c = first; c < first + kDrsSweep; ++c)
        counts.push_back(c);
    for(size_t c : kDrsExtra)
    {
        if(c > counts.back())
            counts.push_back(c);
    }
    while(!counts.empty() && counts.back() * rowBytes > kDrsMaxBytes)
        counts.pop_back();
    ASSERT_MPI_TRUE(counts.size() > kDrsSweep / 2);
    const size_t maxCount = counts.back();

    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendBuf, maxCount * nRanks * sizeof(float)));
    auto sendGuard = makeDeviceBufferAutoGuard(sendBuf);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvBuf, (maxCount + kDrsGuard) * sizeof(float)));
    auto recvGuard = makeDeviceBufferAutoGuard(recvBuf);

    int algo = -1, proto = -1, maxChannels = -1;

    auto runCase = [&](auto tag, ncclDataType_t dt, ncclRedOp_t op, size_t count, auto valueFn) {
        using T = decltype(tag);
        static_assert(sizeof(T) == sizeof(uint32_t), "sentinel is 32-bit");

        std::vector<T> hostSend(count * nRanks);
        for(size_t j = 0; j < hostSend.size(); ++j)
            hostSend[j] = valueFn(rank, nRanks, j);
        ASSERT_MPI_EQ(hipSuccess,
                      hipMemcpy(sendBuf, hostSend.data(), hostSend.size() * sizeof(T), hipMemcpyHostToDevice));
        ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0xA5, (count + kDrsGuard) * sizeof(T)));

        ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncReduceScatter, count, dt, op, sendBuf, recvBuf,
                                                       /*graphCapturing=*/0, &algo, &proto, &maxChannels));
        EXPECT_EQ(static_cast<int>(RCCL_DIRECT_REDUCESCATTER), algo) << "count " << count << " op " << op;
        ASSERT_MPI_EQ(static_cast<int>(RCCL_DIRECT_REDUCESCATTER), algo);

        ASSERT_MPI_EQ(ncclSuccess, ncclReduceScatter(sendBuf, recvBuf, count, dt, op, comm, getActiveStream()));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

        std::vector<T> hostRecv(count + kDrsGuard);
        ASSERT_MPI_EQ(hipSuccess,
                      hipMemcpy(hostRecv.data(), recvBuf, hostRecv.size() * sizeof(T), hipMemcpyDeviceToHost));

        size_t bad = 0;
        for(size_t i = 0; i < count; ++i)
        {
            const size_t j      = static_cast<size_t>(rank) * count + i;
            T            expect = valueFn(0, nRanks, j);
            for(int r = 1; r < nRanks; ++r)
            {
                const T v = valueFn(r, nRanks, j);
                expect    = (op == ncclSum) ? static_cast<T>(expect + v) : (v < expect ? v : expect);
            }
            if(hostRecv[i] != expect && bad++ == 0)
            {
                ADD_FAILURE() << "count " << count << " op " << op << " elem " << i << ": got " << hostRecv[i]
                              << " want " << expect;
            }
        }
        size_t guardBad = 0;
        for(size_t i = count; i < hostRecv.size(); ++i)
        {
            uint32_t bits;
            memcpy(&bits, &hostRecv[i], sizeof(bits));
            guardBad += (bits != kDrsSentinel);
        }
        EXPECT_EQ(0u, bad) << "count " << count << " op " << op << ": wrong elements";
        EXPECT_EQ(0u, guardBad) << "count " << count << " op " << op << ": write past recvcount";
        ASSERT_MPI_TRUE(bad == 0 && guardBad == 0);
    };

    for(size_t count : counts)
    {
        runCase(int32_t{}, ncclInt32, ncclSum, count, drsSumValue);
        if(HasFatalFailure() || IsSkipped())
            return;
        runCase(float{}, ncclFloat32, ncclMin, count, drsMinValue);
        if(HasFatalFailure() || IsSkipped())
            return;
    }
}

#endif // MPI_TESTS_ENABLED
