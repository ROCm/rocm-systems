/*************************************************************************
 * Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "NetIbMPITestBase.hpp"
#include <sstream>
#include <array>
#include <map>
#include <string>
#include <utility>

#ifdef MPI_TESTS_ENABLED

// Plugin Selection Tests
//
// Plain TESTs, not TEST_Fs: no ranks, no NIC, and they must run even when the
// fixture skips. They exist because SetUp used strcmp, so NCCL_NET=ib-cast
// matched nothing, fell back to plain IB, and every "(IB-CAST)" suite passed
// without loading the cast plugin.

TEST(NetPluginSelection, ResolvesNameCaseInsensitively) {
    ncclNet_t* const ib = ncclParamMultiSegmentRegister() ? &ncclNetIbMseg : &ncclNetIb;
    EXPECT_EQ(ResolveNetPlugin("IB"), ib);
    EXPECT_EQ(ResolveNetPlugin("ib"), ib);
    EXPECT_EQ(ResolveNetPlugin("Ib"), ib);
    EXPECT_EQ(ResolveNetPlugin("IB-CAST"), &netIbCast);
    EXPECT_EQ(ResolveNetPlugin("ib-cast"), &netIbCast);
    EXPECT_EQ(ResolveNetPlugin("Ib-Cast"), &netIbCast);
    EXPECT_EQ(ResolveNetPlugin("IB-MSEG"), &ncclNetIbMseg);
    EXPECT_EQ(ResolveNetPlugin("ib-mseg"), &ncclNetIbMseg);
}

TEST(NetPluginSelection, RocmIbSelectsTheIbCastPlugin) {
    EXPECT_EQ(ResolveNetPlugin("ROCM-IB"), &netIbCast);
    EXPECT_EQ(ResolveNetPlugin("rocm-ib"), &netIbCast);
    EXPECT_STRCASEEQ(CanonicalNetName("ROCM-IB"), netIbCast.name);
    EXPECT_EQ(ResolveNetPlugin("ROCM-IB"), ResolveNetPlugin("IB-CAST"))
        << "ROCM-IB and IB-CAST must select the same plugin";
}

TEST(NetPluginSelection, LibraryMapperBacksThePluginChoice) {
    EXPECT_STRCASEEQ(rcclCanonicalNetName("ROCM-IB"), netIbCast.name);
    EXPECT_STRCASEEQ(rcclCanonicalNetName("rocm-ib"), netIbCast.name);
    EXPECT_STRCASEEQ(rcclCanonicalNetName("IB-CAST"), netIbCast.name);
    EXPECT_STRCASEEQ(rcclCanonicalNetName("IB"), ncclNetIb.name);
    EXPECT_EQ(rcclCanonicalNetName(nullptr), nullptr);
    EXPECT_STREQ(rcclCanonicalNetName(""), "") << "empty must not be mapped to unset";
}

TEST(NetPluginSelection, UnsetFollowsAinicDefault) {
    ncclNet_t* expected = rcclUseAinic() ? &netIbCast : (ncclParamMultiSegmentRegister() ? &ncclNetIbMseg : &ncclNetIb);
    EXPECT_EQ(ResolveNetPlugin(nullptr), expected);
}

TEST(NetPluginSelection, NonIbAndUnknownNamesAreDistinguishable) {
    EXPECT_EQ(ResolveNetPlugin("Socket"), nullptr);
    EXPECT_TRUE(IsSocketNetName("Socket"));

    // NCCL_NET= is a name matching no plugin, not "unset" -- as in the library.
    EXPECT_EQ(ResolveNetPlugin(""), nullptr);
    EXPECT_FALSE(IsSocketNetName(""));

    // "NO-SUCH-NET" is a deliberate sentinel, not a typo.
    EXPECT_EQ(ResolveNetPlugin("NO-SUCH-NET"), nullptr);
    EXPECT_FALSE(IsSocketNetName("NO-SUCH-NET"));

    // Guards against a future prefix/substring compare: only whole names match.
    for (const char* almost : {"IB-CAST-EXTRA", "IB-CAS", "IB-MSE", "IB-MSEG-2", "ROCM", "ROCM-IB-2", "SOCK"}) {
        EXPECT_EQ(ResolveNetPlugin(almost), nullptr) << almost << " must not resolve";
        EXPECT_FALSE(IsSocketNetName(almost)) << almost << " must not resolve to Socket";
    }
}

// Written out by hand, not derived from CanonicalNetName/ResolveNetPlugin:
// the expectation must not come from the code SetUp already ran.
static ncclNet_t* ExpectedPluginFor(const char* env) {
    static const struct {
        const char* env;
        ncclNet_t* plugin;
    } kExpected[] = {
        {"IB", &ncclNetIb},
        {"IB-CAST", &netIbCast},
        {"ROCM-IB", &netIbCast},
        {"IB-MSEG", &ncclNetIbMseg},
    };
    if (strcasecmp(env, "IB") == 0 && ncclParamMultiSegmentRegister()) return &ncclNetIbMseg;
    for (const auto& e : kExpected) {
        if (strcasecmp(env, e.env) == 0) return e.plugin;
    }
    return nullptr;
}

TEST_F(NetIbMPITest, PluginMatchesNcclNetEnv) {
    const char* env = getenv("NCCL_NET");
    // Unset, the only expectation is the one SetUp computed; DefaultPluginIsIbCastOnAinic pins it instead.
    if (env == nullptr) GTEST_SKIP() << "NCCL_NET unset; see DefaultPluginIsIbCastOnAinic";
    ASSERT_NE(net_, nullptr);
    ncclNet_t* expected = ExpectedPluginFor(env);
    ASSERT_NE(expected, nullptr) << "NCCL_NET=" << env << " is missing from this test's table";
    EXPECT_EQ(net_, expected) << "NCCL_NET=" << env << " but the fixture selected " << net_->name
                              << ", expected " << expected->name;
    TEST_INFO("Rank %d: NCCL_NET=%s resolved to plugin %s", MPIEnvironment::world_rank, env, net_->name);
}

// AINIC configs only: asserts IB-CAST outright, without rcclUseAinic(), so it
// also fails if AINIC detection misses the NIC.
TEST_F(NetIbMPITest, DefaultPluginIsIbCastOnAinic) {
    if (getenv("NCCL_NET") != nullptr) GTEST_SKIP() << "NCCL_NET is set; this pins the unset default";
    ASSERT_NE(net_, nullptr);
    EXPECT_EQ(net_, &netIbCast) << "NCCL_NET unset on AINIC but the fixture selected " << net_->name;
    TEST_INFO("Rank %d: NCCL_NET unset resolved to plugin %s", MPIEnvironment::world_rank, net_->name);
}

// IB-MSEG configs only: pins the fixture's choice, so the "(IB-MSEG)" suites cannot drive net_ib. The library's
// own selection is covered by the host plugin tests.
TEST_F(NetIbMPITest, DefaultPluginIsIbMsegUnderMultiSegmentRegister) {
    if (getenv("NCCL_NET") != nullptr) GTEST_SKIP() << "NCCL_NET is set; this pins the unset default";
    if (!ncclParamMultiSegmentRegister()) GTEST_SKIP() << "NCCL_MULTI_SEGMENT_REGISTER is not 1";
    if (rcclUseAinic()) GTEST_SKIP() << "AINIC keeps IB-CAST under the switch";
    ASSERT_NE(net_, nullptr);
    EXPECT_EQ(net_, &ncclNetIbMseg) << "NCCL_MULTI_SEGMENT_REGISTER=1 but the fixture selected " << net_->name;
    TEST_INFO("Rank %d: NCCL_NET unset resolved to plugin %s", MPIEnvironment::world_rank, net_->name);
}

// Initialization Tests

TEST_F(NetIbMPITest, InitializePlugin) {
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, MPITestConstants::kNoProcessLimit,
                                         kRequirePowerOfTwo, 1, kNoNodeLimit);

    ncclResult_t result = InitNetIb();
    ASSERT_EQ(result, ncclSuccess) << "Failed to initialize NET IB plugin";
    EXPECT_NE(initCtx_, nullptr) << "Init context should be set on success";
}

TEST_F(NetIbMPITest, GetDeviceCount) {
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, MPITestConstants::kNoProcessLimit,
                                         kRequirePowerOfTwo, 1, kNoNodeLimit);

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    int ndev = 0;
    EXPECT_EQ(GetDeviceCount(&ndev), ncclSuccess);
    EXPECT_GT(ndev, 0) << "No IB devices found";

    if (MPIEnvironment::world_rank == 0) {
        TEST_INFO("Found %d IB device(s)", ndev);
    }
}

// Device Properties Tests

TEST_F(NetIbMPITest, GetDeviceProperties) {
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, MPITestConstants::kNoProcessLimit,
                                         kRequirePowerOfTwo, 1, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    for (int i = 0; i < ndev; i++) {
        ncclNetProperties_t props;
        memset(&props, 0, sizeof(props));

        EXPECT_EQ(GetDeviceProperties(i, &props), ncclSuccess)
            << "Failed to get properties for device " << i;

        EXPECT_NE(props.name, nullptr) << "Device " << i << " has NULL name";
        EXPECT_GT(props.speed, 0) << "Device " << i << " has invalid speed";
        EXPECT_NE(props.pciPath, nullptr) << "Device " << i << " has NULL pciPath";

        if (MPIEnvironment::world_rank == 0) {
            TEST_INFO("Device %d: name=%s speed=%d pciPath=%s",
                   i, props.name, props.speed, props.pciPath);
        }
    }
}

TEST_F(NetIbMPITest, GetDevicePropertiesInvalidDevice) {
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, MPITestConstants::kNoProcessLimit,
                                         kRequirePowerOfTwo, 1, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    ncclNetProperties_t props;

    // Invalid device ID (too large)
    ncclResult_t result = GetDeviceProperties(ndev + kInvalidDeviceOffset, &props);
    EXPECT_NE(result, ncclSuccess) << "Should fail for invalid device ID";
}

// IB and IB-CAST must report the same port speed. Matched by (name, port) since a multi-port HCA
// reuses the same name across ports.
TEST_F(NetIbMPITest, CastPortSpeedMatchesIb) {
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, MPITestConstants::kNoProcessLimit,
                                         kRequirePowerOfTwo, 1, kNoNodeLimit);

    net_ = &ncclNetIb;
    int ndevIb = 0;
    AssertInitAndGetDevices(&ndevIb);

    std::map<std::pair<std::string, int>, int> ibSpeeds;
    for (int i = 0; i < ndevIb; i++) {
        ncclNetProperties_t props;
        memset(&props, 0, sizeof(props));
        ASSERT_EQ(GetDeviceProperties(i, &props), ncclSuccess) << "IB device " << i;
        ibSpeeds[{props.name, props.port}] = props.speed;
    }

    void* castCtx = nullptr;
    ncclNetCommConfig_t commConfig = {};
    commConfig.trafficClass = NCCL_NET_TRAFFIC_CLASS_UNDEF;
    bool localInitOk = netIbCast.init(&castCtx, 0, &commConfig, nullptr, nullptr) == ncclSuccess;
    {
        int localInitFailed = localInitOk ? 0 : 1, anyInitFailed = 0;
        MPI_Allreduce(&localInitFailed, &anyInitFailed, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if (anyInitFailed) {
            // IbCastInit() unwinds its own state on failure, so only a rank that succeeded needs to finalize.
            if (localInitOk) netIbCast.finalize(castCtx);
            GTEST_SKIP() << "IB-CAST plugin failed to initialize on at least one rank";
        }
    }
    struct CastFinalizer {
        void* ctx;
        ~CastFinalizer() { netIbCast.finalize(ctx); }
    } castFinalizer{castCtx};

    // NCCL_IB_QUERY_PORT_SPEED=0 is the only deterministic case: every raw device must use the fallback.
    // With query enabled we don't assert fromQuery, since a verb error or querySpeed==0 also fall through.
    const char* queryEnv = getenv("NCCL_IB_QUERY_PORT_SPEED");
    bool queryDisabledByEnv = queryEnv && strcmp(queryEnv, "0") == 0;
    if (queryDisabledByEnv) {
        int nRawDevs = ncclIbCastTestGetNDevs();
        for (int d = 0; d < nRawDevs; d++) {
            int fromQuery = -1;
            ASSERT_EQ(ncclIbCastTestSpeedSource(d, &fromQuery), ncclSuccess) << "raw device " << d;
            EXPECT_EQ(fromQuery, 0)
                << "raw device " << d << " used ibv_query_port_speed() despite NCCL_IB_QUERY_PORT_SPEED=0";
        }
    }

    int ndevCast = 0;
    ASSERT_EQ(netIbCast.devices(&ndevCast), ncclSuccess);

    int matched = 0;
    for (int i = 0; i < ndevCast; i++) {
        ncclNetProperties_t props;
        memset(&props, 0, sizeof(props));
        ASSERT_EQ(netIbCast.getProperties(i, &props), ncclSuccess) << "IB-CAST device " << i;
        EXPECT_GT(props.speed, 0) << "IB-CAST device " << props.name << " has invalid speed";
        auto it = ibSpeeds.find({props.name, props.port});
        // speed 0 means IB's own query returned 0; IB-CAST's querySpeed != 0 guard deliberately diverges here.
        if (it == ibSpeeds.end() || it->second == 0) continue;
        EXPECT_EQ(props.speed, it->second) << "Speed mismatch for " << props.name << " port " << props.port;
        matched++;
        if (MPIEnvironment::world_rank == 0) {
            TEST_INFO("Device %s: IB speed=%d IB-CAST speed=%d", props.name, it->second, props.speed);
        }
    }

    if (MPIEnvironment::world_rank == 0) {
        const char* path = queryDisabledByEnv
            ? "ibv_query_port_speed disabled (NCCL_IB_QUERY_PORT_SPEED=0), active_speed/active_width fallback"
            : "ibv_query_port_speed enabled (default)";
        TEST_INFO("Port speed source: %s; %d device(s) compared", path, matched);
    }

    int localNoMatch = (matched == 0) ? 1 : 0, anyNoMatch = 0;
    MPI_Allreduce(&localNoMatch, &anyNoMatch, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if (anyNoMatch) GTEST_SKIP() << "No device name common to IB and IB-CAST on at least one rank";
}

// Connection Setup Tests

TEST_F(NetIbMPITest, ListenAndConnect) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    if (rank == 0) {
        EXPECT_NE(pair.recvComm, nullptr) << "Recv comm should be established";
        EXPECT_NE(pair.listenComm, nullptr) << "Listen comm should exist";
    } else {
        EXPECT_NE(pair.sendComm, nullptr) << "Send comm should be established";
    }
}

TEST_F(NetIbMPITest, ConnectWithInvalidHandle) {
    SKIP_UNLESS_MPI_PREREQS(kMinProcessesForMPI, MPITestConstants::kNoProcessLimit,
                                         kRequirePowerOfTwo, 1, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    ncclNetHandle_t invalidHandle;
    memset(&invalidHandle, 0xFF, sizeof(invalidHandle));
    void* sendComm = nullptr;

    // Negative test: Connect with garbage handle
    ncclResult_t result = ConnectToRemote(0, &invalidHandle, &sendComm);
    EXPECT_EQ(result, ncclInternalError) << "Should fail with invalid handle";
}

// Memory Registration Tests

TEST_F(NetIbMPITest, RegisterHostMemory) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    const size_t bufferSize = kSmallBufferSize;
    void* buffer = malloc(bufferSize);
    ASSERT_NE(buffer, nullptr);
    auto bufferGuard = makeHostBufferAutoGuard(buffer);

    void* mhandle = nullptr;
    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;

    EXPECT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle), ncclSuccess);
    EXPECT_NE(mhandle, nullptr);

    // Use NetMHandleGuard for automatic deregistration before connection closes
    NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));
}

TEST_F(NetIbMPITest, RegisterGpuMemory) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    // regMr takes a GPU VA only with peermem; a DMA-BUF-only NIC (bng_re) is covered by the DMA-BUF tests.
    ncclNetProperties_t props;
    ASSERT_EQ(GetDeviceProperties(0, &props), ncclSuccess);
    if (SkipAgreedAcrossRanks(!(props.ptrSupport & NCCL_PTR_CUDA))) {
        GTEST_SKIP() << "GDR via peermem not supported on this NIC, skipping GPU regMr test";
    }

    const int rank = MPIEnvironment::world_rank;
    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    const size_t bufferSize = kSmallBufferSize;
    void* buffer = nullptr;
    HIP_TEST_CHECK_GTEST_FAIL(hipMalloc(&buffer, bufferSize));
    auto bufferGuard = makeDeviceBufferAutoGuard(buffer);

    void* mhandle = nullptr;
    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;

    EXPECT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_CUDA, &mhandle), ncclSuccess);
    EXPECT_NE(mhandle, nullptr);

    // Use NetMHandleGuard for automatic deregistration before connection closes
    NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));
}

TEST_F(NetIbMPITest, RegisterMemoryNullPointer) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    void* mhandle = nullptr;
    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;

    // Negative test: NULL buffer pointer
    ncclResult_t result = RegisterMemory(comm, nullptr, 4096, NCCL_PTR_HOST, &mhandle);
    EXPECT_NE(result, ncclSuccess) << "Should fail with NULL buffer";
}

TEST_F(NetIbMPITest, DeregisterNullHandle) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;

    // Edge case: Deregister NULL handle (should be no-op)
    EXPECT_EQ(DeregisterMemory(comm, nullptr), ncclSuccess);
}

// Send/Recv Tests

// Parameterized by MPIEnvironment::nThreads (--net_ib_nthreads=N). Every
// worker owns an independent connection, matching rccl-tests' -t model. The
// harness performs MPI setup and failure handshakes on the main thread, then
// releases the workers together so their data paths overlap deterministically.
TEST_F(NetIbMPITest, SimpleSendRecv) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    const int senderRank = 1;
    const int nThreads = MPIEnvironment::nThreads;

    if (nThreads == 1) {
        ConnectionPair pair;
        NetConnectionGuard connGuard(net_);
        ASSERT_SETUP_CONNECTION(0, pair, connGuard);

        const size_t bufferSize = kSmallBufferSize;
        const int tag = 42;

        void* buffer = malloc(bufferSize);
        ASSERT_NE(buffer, nullptr);
        auto bufferGuard = makeHostBufferAutoGuard(buffer);

        void* mhandle = nullptr;
        void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
        ASSERT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle), ncclSuccess);
        NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));

        void* request = nullptr;
        if (rank == 0) {
            PostSingleRecv(pair.recvComm, buffer, bufferSize, tag, mhandle, &request);
        } else {
            fillHostBufferWithPattern<uint8_t>(buffer, bufferSize, makeBytePattern(rank));
            PostSendWithRetry(pair.sendComm, buffer, bufferSize, tag, mhandle, &request);
        }

        MPI_Barrier(MPI_COMM_WORLD);

        int sizes[1] = {0};
        ASSERT_NE(request, nullptr) << "Request must be non-NULL before waiting";
        ASSERT_EQ(WaitForCompletion(request, sizes), ncclSuccess);

        if (rank == 0) {
            EXPECT_EQ(sizes[0], bufferSize) << "Received size mismatch";
            EXPECT_TRUE(verifyHostBufferData<uint8_t>(buffer, bufferSize, makeBytePattern(senderRank)))
                << "Data validation failed";
        }
        return;
    }

    auto runSendRecv = [&](int threadIdx, ConnectionPair& pair) -> ThreadResult {
        ThreadResult result;
        const size_t bufferSize = kSmallBufferSize;
        const int tag = 42;
        const int seed = WorkerSeed(threadIdx, senderRank);

        void* buffer = malloc(bufferSize);
        if (!buffer) { result.ok = false; result.msg = "malloc failed"; return result; }
        auto bufferGuard = makeHostBufferAutoGuard(buffer);

        void* mhandle = nullptr;
        void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
        if (RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle) != ncclSuccess) {
            result.ok = false; result.msg = "RegisterMemory failed"; return result;
        }
        NetMHandleWorkerGuard mhandleGuard(mhandle, NetMHandleWorkerDeleter(net_, comm));

        void* request = nullptr;
        if (rank == 0) {
            void*  bufs[1]    = {buffer};
            size_t sizes[1]   = {bufferSize};
            int    tags[1]    = {tag};
            void*  handles[1] = {mhandle};
            // Unlike the send path below, a NULL request is treated as a hard
            // failure rather than retried. That is only valid because each
            // worker owns its own recvComm and posts exactly one receive on it,
            // so the receive FIFO is guaranteed empty here and irecv cannot
            // return NULL for want of a free slot — a NULL means the plugin
            // broke its contract. If workers ever share a comm or post several
            // receives before waiting, NULL becomes ordinary backpressure and
            // this path needs the same retry loop the send path uses.
            if (PostRecv(pair.recvComm, 1, bufs, sizes, tags, handles, &request) != ncclSuccess) {
                result.ok = false; result.msg = "PostRecv failed"; return result;
            }
        } else {
            fillHostBufferWithPattern<uint8_t>(buffer, bufferSize, makeBytePattern(seed));
            int attempts = 0;
            do {
                if (PostSend(pair.sendComm, buffer, bufferSize, tag, mhandle, &request) != ncclSuccess) {
                    result.ok = false; result.msg = "PostSend failed"; return result;
                }
                if (request != nullptr) break;
                if (++attempts >= kMaxRetryAttempts) {
                    result.ok = false; result.msg = "PostSend NULL request after retries"; return result;
                }
                usleep(kPollIntervalUs);
            } while (request == nullptr);
        }

        int sizes[1] = {0};
        if (request == nullptr) { result.ok = false; result.msg = "request NULL before wait"; return result; }
        if (WaitForCompletion(request, sizes) != ncclSuccess) {
            result.ok = false; result.msg = "WaitForCompletion failed"; return result;
        }

        if (rank == 0) {
            if (sizes[0] != (int)bufferSize) {
                result.ok = false; result.msg = "Received size mismatch"; return result;
            }
            if (!verifyHostBufferData<uint8_t>(buffer, bufferSize, makeBytePattern(seed))) {
                result.ok = false; result.msg = "Data validation failed"; return result;
            }
        }
        return result;
    };

    const RdmaResourceCounts before = CaptureRdmaResources();
    // Spread across the NICs with a routable GID rather than piling every worker
    // onto device 0: this is the plain independent-connection path, so there is no
    // reason to serialize it on one device's resources.
    RunMultiThreadedIndependent(ThreadDevPolicy::Spread(), nThreads,
                                [&](int threadIdx, ConnectionPair& pair) -> ThreadResult {
        return runSendRecv(threadIdx, pair);
    });
    MPI_Barrier(MPI_COMM_WORLD);
    AssertNoRdmaLeaks(before, CaptureRdmaResources(), "threaded SimpleSendRecv");
}

// Parameterized by MPIEnvironment::nThreads. Concurrent workers each sweep the
// same size ladder on an independent connection, so registrations of many
// different sizes hit the shared per-device MR cache at once.
TEST_F(NetIbMPITest, SendRecvMultipleSizes) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    const int nThreads = MPIEnvironment::nThreads;

    // Test various sizes
    std::vector<size_t> testSizes = {1, 64, 256, 1024, 4096, 16384, 65536};

    if (nThreads > 1) {
        // Pinned, unlike SimpleSendRecv: this test's claim is the shared per-device MR
        // cache, and spreading workers across NICs gives each its own cache, so at two
        // and four workers on a four-NIC host the contention would not exist at all.
        RunThreadedBody(
            ThreadDevPolicy::Fixed(0), nThreads,
            "threaded SendRecvMultipleSizes",
            [&](int threadIdx, ConnectionPair& pair) -> ThreadResult {
                ThreadResult result;
                // One pattern per worker across the whole ladder. Folding the size into
                // the seed put different workers on the same bytes at different sizes;
                // a payload arriving from the wrong connection at the wrong size is
                // caught by the size check, and at the right size by the pattern.
                const int seed = WorkerSeed(threadIdx, kMultiSizeSeedOffset);
                for (size_t size : testSizes) {
                    result = WorkerHostTransfer(rank, pair, size, 100, seed);
                    if (!result.ok) return result;
                }
                return result;
            });
        return;
    }

    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    for (size_t size : testSizes) {
        const int tag = 100;
        const int seed = 2000 + static_cast<int>(size);  // Unique seed per size

        void* buffer = malloc(size);
        ASSERT_NE(buffer, nullptr);
        auto bufferGuard = makeHostBufferAutoGuard(buffer);  // Local guard for loop iteration

        void* mhandle = nullptr;
        void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
        ASSERT_EQ(RegisterMemory(comm, buffer, size, NCCL_PTR_HOST, &mhandle), ncclSuccess);
        NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));

        void* request = nullptr;

        if (rank == 0) {
            memset(buffer, 0, size);
            PostSingleRecv(pair.recvComm, buffer, size, tag, mhandle, &request);
            ASSERT_NE(request, nullptr) << "Recv request should never be NULL";
        } else {
            fillHostBufferWithPattern<uint8_t>(buffer, size, makeBytePattern(seed));
            PostSendWithRetry(pair.sendComm, buffer, size, tag, mhandle, &request);
        }

        // Barrier 1: Ensure both ranks have posted their operations before waiting
        MPI_Barrier(MPI_COMM_WORLD);

        // Wait for completion
        int sizes[1] = {0};
        ASSERT_EQ(WaitForCompletion(request, sizes), ncclSuccess);

        // Barrier 2: CRITICAL - Ensure BOTH ranks have completed before EITHER continues
        // This prevents rank A from starting next transfer while rank B is still
        // completing current transfer, which would cause request object reuse race conditions
        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            EXPECT_EQ(sizes[0], size) << "Size mismatch for transfer of " << size << " bytes";
            EXPECT_TRUE(verifyHostBufferData<uint8_t>(buffer, size, makeBytePattern(seed))) << "Data validation failed for size " << size;
        }

        // NetMHandleGuard will automatically deregister at end of loop iteration
    }
}

TEST_F(NetIbMPITest, SendRecvZeroSize) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    const size_t bufferSize = kSmallBufferSize;
    const int tag = 50;

    void* buffer = malloc(bufferSize);
    ASSERT_NE(buffer, nullptr);
    auto bufferGuard = makeHostBufferAutoGuard(buffer);

    void* mhandle = nullptr;
    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
    ASSERT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle), ncclSuccess);
    NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));

    void* request = nullptr;

    if (rank == 0) {
        // Receiver - expect zero bytes
        PostSingleRecv(pair.recvComm, buffer, bufferSize, tag, mhandle, &request);
    } else {
        // Sender - send zero bytes
        PostSendWithRetry(pair.sendComm, buffer, 0, tag, mhandle, &request);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Wait for completion
    int sizes[1] = {-1};
    ASSERT_NE(request, nullptr) << "Request must be non-NULL before waiting";
    ASSERT_EQ(WaitForCompletion(request, sizes), ncclSuccess);

    if (rank == 0) {
        EXPECT_EQ(sizes[0], 0) << "Should receive zero bytes";
    }
}

TEST_F(NetIbMPITest, FlushAfterRecv) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    int ndev = 0;
    ASSERT_EQ(GetDeviceCount(&ndev), ncclSuccess);
    ASSERT_GT(ndev, 0);

    // Check if GDR is available
    ncclNetProperties_t props;
    ASSERT_EQ(GetDeviceProperties(0, &props), ncclSuccess);

    if (SkipAgreedAcrossRanks(!(props.ptrSupport & NCCL_PTR_CUDA))) {
        GTEST_SKIP() << "GDR not supported, skipping flush test";
    }

    ConnectionPair pair;
    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    ASSERT_EQ(SetupConnection(0, pair, rank, peerRank), ncclSuccess);

    // Guard connections for automatic cleanup
    NetConnectionGuard connGuard(net_);
    if (rank == 0) {
        connGuard.setRecvComm(pair.recvComm);
        connGuard.setListenComm(pair.listenComm);
    } else {
        connGuard.setSendComm(pair.sendComm);
    }

    const size_t bufferSize = kSmallBufferSize;
    const int tag = 200;

    void* buffer = nullptr;
    HIP_TEST_CHECK_GTEST_FAIL(hipMalloc(&buffer, bufferSize));
    auto bufferGuard = makeDeviceBufferAutoGuard(buffer);

    void* mhandle = nullptr;
    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
    ASSERT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_CUDA, &mhandle), ncclSuccess);
    NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));

    void* request = nullptr;

    if (rank == 0) {
        // Receiver
        void* recvBuffers[1] = {buffer};
        size_t recvSizes[1] = {bufferSize};
        int recvTags[1] = {tag};
        void* recvHandles[1] = {mhandle};

        ASSERT_EQ(PostRecv(pair.recvComm, 1, recvBuffers, recvSizes, recvTags,
                          recvHandles, &request), ncclSuccess);
    } else {
        // Sender
        ASSERT_EQ(initializeBufferWithPattern<uint8_t>(buffer, bufferSize, makeBytePattern(rank)), hipSuccess);

        PostSendWithRetry(pair.sendComm, buffer, bufferSize, tag, mhandle, &request);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Wait for completion
    int sizes[1] = {0};
    ASSERT_NE(request, nullptr) << "Request must be non-NULL before waiting";
    ASSERT_EQ(WaitForCompletion(request, sizes), ncclSuccess);

    if (rank == 0) {
        // Issue flush
        void* flushBuffers[1] = {buffer};
        int flushSizes[1] = {static_cast<int>(bufferSize)};
        void* flushHandles[1] = {mhandle};
        void* flushRequest = nullptr;

        ncclResult_t result = FlushRecv(pair.recvComm, 1, flushBuffers, flushSizes,
                                       flushHandles, &flushRequest);

        if (result == ncclSuccess && flushRequest != nullptr) {
            ASSERT_EQ(WaitForCompletion(flushRequest, nullptr), ncclSuccess);
        }
    }

    // NetMHandleGuard will automatically deregister at scope end
}

// Stress and Edge Case Tests

// Tests multiple sequential transfers on the same connection using host memory.
// This test validates that request objects can be properly reused across multiple
// send/recv operations without resource exhaustion or state corruption.
//
// SYNCHRONIZATION STRATEGY:
//   Two barriers per iteration ensure proper ordering:
//   1. After Post: Ensures both ranks have posted before either waits
//   2. After Completion: CRITICAL - Ensures BOTH ranks complete before EITHER
//      starts next iteration. Without this, rapid request reuse causes races.
//
// NULL REQUEST HANDLING:
//   NET IB isend() can return ncclSuccess with NULL request when the FIFO
//   isn't ready yet (receiver's irecv RDMA write hasn't reached sender yet).
//   This is NOT an error - it means "try again". The sender must retry until
//   it gets a valid request pointer. This is normal NET IB protocol behavior.
//
// NOTE: Flush (iflush) is intentionally NOT called because:
//   1. Flush is only needed for GPU Direct RDMA to ensure data visibility
//   2. For NCCL_PTR_HOST transfers, flush is unnecessary
// Parameterized by MPIEnvironment::nThreads. Every worker has an independent
// connection and buffer. N=1 retains the two per-transfer MPI barriers; the
// threaded path leaves rank synchronization to the main-thread harness after
// every worker has completed.
TEST_F(NetIbMPITest, MultipleSequentialTransfers) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    const size_t bufferSize = kSmallBufferSize;
    const int numTransfers = kNumSequentialTransfers;
    const int nThreads = MPIEnvironment::nThreads;

    if (nThreads == 1) {
        ConnectionPair pair;
        NetConnectionGuard connGuard(net_);
        ASSERT_SETUP_CONNECTION(0, pair, connGuard);

        void* sendBuffer = nullptr;
        void* recvBuffer = nullptr;
        HostBufferAutoGuard sendBufferGuard(nullptr);
        HostBufferAutoGuard recvBufferGuard(nullptr);

        if (rank == 0) {
            recvBuffer = malloc(bufferSize);
            ASSERT_NE(recvBuffer, nullptr);
            recvBufferGuard = makeHostBufferAutoGuard(recvBuffer);
        } else {
            sendBuffer = malloc(bufferSize);
            ASSERT_NE(sendBuffer, nullptr);
            sendBufferGuard = makeHostBufferAutoGuard(sendBuffer);
        }

        void* mhandle = nullptr;
        void* buffer = (rank == 0) ? recvBuffer : sendBuffer;
        void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
        ASSERT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle), ncclSuccess);
        NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));

        for (int i = 0; i < numTransfers; i++) {
            const int tag = kTransferTagBase + i;
            const int seed = kBaseSeedOffset + i;
            void* request = nullptr;

            if (rank == 0) {
                memset(recvBuffer, 0, bufferSize);
                PostSingleRecv(pair.recvComm, recvBuffer, bufferSize, tag, mhandle, &request);
                ASSERT_NE(request, nullptr) << "Recv request should never be NULL";
            } else {
                fillHostBufferWithPattern<uint8_t>(sendBuffer, bufferSize, makeBytePattern(seed));
                PostSendWithRetry(pair.sendComm, sendBuffer, bufferSize, tag, mhandle, &request);
            }

            MPI_Barrier(MPI_COMM_WORLD);

            int sizes[1] = {0};
            ASSERT_EQ(WaitForCompletion(request, sizes), ncclSuccess);

            MPI_Barrier(MPI_COMM_WORLD);

            if (rank == 0) {
                EXPECT_EQ(sizes[0], bufferSize) << "Transfer " << i << " size mismatch";
                EXPECT_TRUE(verifyHostBufferData<uint8_t>(recvBuffer, bufferSize, makeBytePattern(seed)))
                    << "Transfer " << i << " data validation failed (seed=" << seed << ")";
            }
        }
        return;
    }

    auto runSequentialTransfers = [&](int threadIdx, void* sendComm, void* recvComm) -> ThreadResult {
        ThreadResult result;
        void* sendBuffer = nullptr;
        void* recvBuffer = nullptr;
        HostBufferAutoGuard sendBufferGuard(nullptr);
        HostBufferAutoGuard recvBufferGuard(nullptr);

        if (rank == 0) {
            recvBuffer = malloc(bufferSize);
            if (!recvBuffer) {
                result.ok = false;
                result.msg = "malloc failed";
            } else {
                recvBufferGuard = makeHostBufferAutoGuard(recvBuffer);
            }
        } else {
            sendBuffer = malloc(bufferSize);
            if (!sendBuffer) {
                result.ok = false;
                result.msg = "malloc failed";
            } else {
                sendBufferGuard = makeHostBufferAutoGuard(sendBuffer);
            }
        }

        void* buffer = (rank == 0) ? recvBuffer : sendBuffer;
        void* comm = (rank == 0) ? recvComm : sendComm;
        void* mhandle = nullptr;
        if (result.ok && RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle) != ncclSuccess) {
            result.ok = false;
            result.msg = "RegisterMemory failed";
        }

        if (!result.ok) return result;

        NetMHandleWorkerGuard mhandleGuard(mhandle, NetMHandleWorkerDeleter(net_, comm));

        // One pattern for this worker, held across all of its transfers. A per-iteration
        // seed reduces modulo 256 into another worker's space -- at sixteen workers
        // thread 0's iteration 66 and thread 2's iteration 0 produce the same bytes --
        // and these transfers are not synchronized between workers, so a payload
        // crossing connections could verify clean. The tag still changes per iteration,
        // which is what the plugin matches on.
        const int seed = WorkerSeed(threadIdx, kBaseSeedOffset);
        for (int i = 0; i < numTransfers; i++) {
            const int tag = kTransferTagBase + i;
            void* request = nullptr;
            bool postOk = true;

            if (rank == 0) {
                memset(recvBuffer, 0, bufferSize);
                void*  bufs[1]    = {recvBuffer};
                size_t sizes_[1]  = {bufferSize};
                int    tags[1]    = {tag};
                void*  handles[1] = {mhandle};
                if (PostRecv(recvComm, 1, bufs, sizes_, tags, handles, &request) != ncclSuccess ||
                    request == nullptr) {
                    result.ok = false; result.msg = "PostRecv failed"; postOk = false;
                }
            } else {
                fillHostBufferWithPattern<uint8_t>(sendBuffer, bufferSize, makeBytePattern(seed));
                int attempts = 0;
                do {
                    if (PostSend(sendComm, sendBuffer, bufferSize, tag, mhandle, &request) != ncclSuccess) {
                        result.ok = false; result.msg = "PostSend failed"; postOk = false; break;
                    }
                    if (request != nullptr) break;
                    if (++attempts >= kMaxRetryAttempts) {
                        result.ok = false; result.msg = "PostSend NULL request after retries"; postOk = false; break;
                    }
                    usleep(kPollIntervalUs);
                } while (request == nullptr);
            }

            int sizes[1] = {0};
            if (postOk && request != nullptr && WaitForCompletion(request, sizes) != ncclSuccess) {
                result.ok = false; result.msg = "WaitForCompletion failed";
            }

            if (!result.ok) return result;

            if (rank == 0) {
                if (sizes[0] != (int)bufferSize) {
                    result.ok = false; result.msg = "Size mismatch"; return result;
                }
                if (!verifyHostBufferData<uint8_t>(recvBuffer, bufferSize, makeBytePattern(seed))) {
                    result.ok = false; result.msg = "Data validation failed"; return result;
                }
            }
        }
        return result;
    };

    const RdmaResourceCounts before = CaptureRdmaResources();
    // Spread, for the same reason as SimpleSendRecv: independent connections have no
    // business sharing one device's queue pairs and completion queue here.
    RunMultiThreadedIndependent(ThreadDevPolicy::Spread(), nThreads,
                                [&](int threadIdx, ConnectionPair& pair) -> ThreadResult {
        return runSequentialTransfers(threadIdx, pair.sendComm, pair.recvComm);
    });
    MPI_Barrier(MPI_COMM_WORLD);
    AssertNoRdmaLeaks(before, CaptureRdmaResources(), "threaded MultipleSequentialTransfers");
}

// Parameterized by MPIEnvironment::nThreads. Concurrent 16 MB transfers put
// several large registrations in the per-device MR cache simultaneously and
// keep the NIC saturated while every worker verifies its own payload.
TEST_F(NetIbMPITest, LargeTransfer) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    const int rank = MPIEnvironment::world_rank;
    const int nThreads = MPIEnvironment::nThreads;

    if (nThreads > 1) {
        // Pinned for the same reason: several large registrations live on one device is
        // the claim, which spreading would defeat.
        RunThreadedBody(
            ThreadDevPolicy::Fixed(0), nThreads,
            "threaded LargeTransfer",
            [&](int threadIdx, ConnectionPair& pair) -> ThreadResult {
                return WorkerHostTransfer(rank, pair, kLargeBufferSize, 400,
                                          WorkerSeed(threadIdx, kBaseSeedOffset),
                                          kLargeTransferTimeoutMs);
            });
        return;
    }

    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);

    const size_t bufferSize = kLargeBufferSize; // 16 MB
    const int tag = 400;

    void* buffer = malloc(bufferSize);
    ASSERT_NE(buffer, nullptr);
    auto bufferGuard = makeHostBufferAutoGuard(buffer);

    void* mhandle = nullptr;
    void* comm = (rank == 0) ? pair.recvComm : pair.sendComm;
    ASSERT_EQ(RegisterMemory(comm, buffer, bufferSize, NCCL_PTR_HOST, &mhandle), ncclSuccess);
    NetMHandleGuard mhandleGuard(mhandle, NetMHandleDeleter(net_, comm));

    void* request = nullptr;

    if (rank == 0) {
        // Receiver
        PostSingleRecv(pair.recvComm, buffer, bufferSize, tag, mhandle, &request);
    } else {
        // Sender
        fillHostBufferWithPattern<uint8_t>(buffer, bufferSize, makeBytePattern(rank));
        PostSendWithRetry(pair.sendComm, buffer, bufferSize, tag, mhandle, &request);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Wait for completion with longer timeout for large transfer
    int sizes[1] = {0};
    ASSERT_NE(request, nullptr) << "Request must be non-NULL before waiting";
    ASSERT_EQ(WaitForCompletion(request, sizes, kLargeTransferTimeoutMs), ncclSuccess);

    if (rank == 0) {
        EXPECT_EQ(sizes[0], bufferSize) << "Large transfer size mismatch";

        // Verify received data
        int senderRank = 1;  // Data was sent by rank 1
        EXPECT_TRUE(verifyHostBufferData<uint8_t>(buffer, bufferSize, makeBytePattern(senderRank))) << "Large transfer data validation failed";
    }

    // NetMHandleGuard will automatically deregister at scope end
}

TEST_F(NetIbMPITest, CloseWithoutWaitingForCompletion) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int ndev = 0;
    AssertInitAndGetDevices(&ndev);

    ConnectionPair pair;
    NetConnectionGuard connGuard(net_);
    ASSERT_SETUP_CONNECTION(0, pair, connGuard);
}

TEST_F(NetIbMPITest, ListenCloseListen) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    int mergedDev = CreateMergedDevice(4);
    if (SkipAgreedAcrossRanks(mergedDev == -1)) {
        GTEST_SKIP() << (mergedDev == -1 ? mergeSkipReason_ : "the peer could not create the merged device");
    }

    for (int iter = 0; iter < 3; iter++) {
        // Iteration 3: abandoned listen-close. Self-contained on rank 0 and
        // nothing on rank 1 waits on it, so a failure here is recorded rather
        // than made fatal: a fatal exit would skip this iteration's handshake
        // below and strand rank 1 in its MPI_Recv.
        if (iter == 2) {
            if (rank == 0) {
                void* abandonedListen = nullptr;
                ncclNetHandle_t abandonedHandle;
                EXPECT_EQ(CreateListenComm(mergedDev, &abandonedHandle, &abandonedListen),
                          ncclSuccess)
                    << "Iter 3: abandoned listen failed";
                EXPECT_NE(abandonedListen, nullptr);
                EXPECT_EQ(CloseListenComm(abandonedListen), ncclSuccess)
                    << "Iter 3: close abandoned listen failed";
            }
        }

        ConnectionPair pair;
        // A failed listen on rank 0 must still reach rank 1: a fatal ASSERT_EQ
        // here would return before the handle is ever sent, and rank 1's
        // MPI_Recv below has no timeout, so it would block until the suite
        // timeout instead of failing with this test. The status word makes the
        // failure observable to both ranks instead.
        //
        // handshake.handle sits at a 4-byte offset (after `status`), but
        // ncclIbListen writes a uint64_t magic through the pointer it's given,
        // so listen()/connect() must see pair.handle (8-byte aligned, same
        // layout SetupConnection relies on) rather than &handshake.handle
        // directly; the handshake only carries a byte-copy of it.
        struct SetupHandshake {
            int status;  // 1 when rank 0's listener is ready and the handle is valid
            ncclNetHandle_t handle;
        } handshake = {};

        if (rank == 0) {
            ncclResult_t local = CreateListenComm(mergedDev, &pair.handle, &pair.listenComm);
            handshake.status = (local == ncclSuccess && pair.listenComm != nullptr) ? 1 : 0;
            if (handshake.status) memcpy(handshake.handle, pair.handle, sizeof(pair.handle));
            // Sent even on failure: the peer is waiting for this message.
            MPI_Send(&handshake, sizeof(handshake), MPI_BYTE, peerRank, 0, MPI_COMM_WORLD);
        } else {
            MPI_Recv(&handshake, sizeof(handshake), MPI_BYTE, peerRank, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (handshake.status) memcpy(pair.handle, handshake.handle, sizeof(pair.handle));
        }

        int connectFailed = 0;
        if (rank == 0) {
            if (!handshake.status) {
                connectFailed = 1;
            } else {
                // Bounded and paced. Accept is asynchronous, so it can keep
                // returning ncclSuccess with a null comm -- the state the shared
                // setup helper guards against -- and an unbounded spin here would
                // hang this rank while the peer waits in the reduction below, which
                // is the failure this test exists to have reported instead.
                ncclResult_t r = ncclSuccess;
                for (int attempt = 0; attempt < kConnectTimeoutMs / kPollIntervalMs
                                      && !pair.recvComm && r == ncclSuccess; attempt++) {
                    r = AcceptConnection(pair.listenComm, &pair.recvComm);
                    if (!pair.recvComm && r == ncclSuccess) usleep(kPollIntervalUs);
                }
                if (r != ncclSuccess || !pair.recvComm) connectFailed = 1;
            }
        } else {
            if (!handshake.status) {
                connectFailed = 1;  // rank 0's listen failed
            } else {
                // Bounded and paced, for the same reason as the accept side.
                ncclResult_t r = ncclSuccess;
                for (int attempt = 0; attempt < kConnectTimeoutMs / kPollIntervalMs
                                      && !pair.sendComm && r == ncclSuccess; attempt++) {
                    r = ConnectToRemote(mergedDev, &pair.handle, &pair.sendComm);
                    if (!pair.sendComm && r == ncclSuccess) usleep(kPollIntervalUs);
                }
                if (r != ncclSuccess || !pair.sendComm) connectFailed = 1;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &connectFailed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (connectFailed) {
            // Either side may have completed its own comm before the peer failed,
            // and FAIL() ends the test before the loop's normal close path, so
            // every local handle is released here. Data comms first, then listen.
            if (pair.sendComm) CloseSendComm(pair.sendComm);
            if (pair.recvComm) CloseRecvComm(pair.recvComm);
            if (pair.listenComm) CloseListenComm(pair.listenComm);
            FAIL() << "IB QP listen/connect/accept failed iter " << iter
                   << " (cross-subnet node pair, or rank 0's listen failed)";
        }

        // Close: data comms first, then listen. Reported, not asserted: a fatal
        // assertion here leaves this rank's loop while its peer starts the next
        // iteration and blocks in the MPI_Recv above -- the hang this test was
        // rewritten to remove. ncclIbCloseRecv is a chain of NCCLCHECKs, so it can
        // genuinely fail, and both ranks have to keep walking the same iterations.
        if (rank == 0) {
            EXPECT_EQ(CloseRecvComm(pair.recvComm), ncclSuccess)
                << "CloseRecvComm failed iter " << iter;
        } else {
            EXPECT_EQ(CloseSendComm(pair.sendComm), ncclSuccess)
                << "CloseSendComm failed iter " << iter;
        }

        if (rank == 0) {
            EXPECT_EQ(CloseListenComm(pair.listenComm), ncclSuccess)
                << "CloseListenComm failed iter " << iter;
        }
    }
}

TEST_F(NetIbMPITest, MultipleSimultaneousListens) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    ASSERT_EQ(InitNetIb(), ncclSuccess);
    int ndev = 0;
    ASSERT_EQ(GetDeviceCount(&ndev), ncclSuccess);
    ASSERT_GT(ndev, 0);

    std::vector<ncclNetProperties_t> props(ndev);
    std::vector<int> physDevs;
    for (int i = 0; i < ndev; i++) {
        memset(&props[i], 0, sizeof(ncclNetProperties_t));
        ASSERT_EQ(GetDeviceProperties(i, &props[i]), ncclSuccess);
        if (!props[i].name || !strchr(props[i].name, '+'))
            physDevs.push_back(i);
    }

    if (SkipAgreedAcrossRanks(physDevs.empty())) {
        GTEST_SKIP() << "Failed to find network devices";
    }

    int targetSpeed = props[physDevs[0]].speed;
    std::vector<int> compat;
    for (int d : physDevs)
        if (props[d].speed == targetSpeed) compat.push_back(d);

    int mergedDevA = CreateMergedDevice(2);
    if (SkipAgreedAcrossRanks(mergedDevA == -1)) {
        GTEST_SKIP() << (mergedDevA == -1 ? mergeSkipReason_ : "the peer could not create the merged device");
    }
    int mergedDevB = CreateMergedDevice(3, /*speedGroupStart=*/2);
    if (SkipAgreedAcrossRanks(mergedDevB == -1)) {
        GTEST_SKIP() << (mergedDevB == -1 ? mergeSkipReason_ : "the peer could not create the merged device");
    }

    // Physical device = first NIC from merged A's group
    int physDev = compat[0];

    static constexpr size_t kTransferSize = 4096;
    static constexpr int kNumListens = 4;

    // 4 listens: 2 on merged A, 1 on merged B, 1 on physical NIC (member of merged A)
    struct ListenInfo {
        int dev;
        const char* label;
    };
    ListenInfo listens[kNumListens] = {
        {mergedDevA, "MergedA-1"},
        {mergedDevA, "MergedA-2"},
        {mergedDevB, "MergedB"},
        {physDev,    "PhysDev"},
    };

    void* listenComms[kNumListens] = {};
    void* recvComms[kNumListens] = {};
    void* sendComms[kNumListens] = {};
    ncclNetHandle_t handles[kNumListens] = {};

    // === Phase 1: Rank 0 creates ALL 4 listens simultaneously ===
    if (rank == 0) {
        for (int i = 0; i < kNumListens; i++) {
            ASSERT_EQ(CreateListenComm(listens[i].dev, &handles[i], &listenComms[i]),
                      ncclSuccess)
                << "CreateListenComm failed for " << listens[i].label;
            ASSERT_NE(listenComms[i], nullptr)
                << "listenComm NULL for " << listens[i].label;
        }

        // Verify all handles are pairwise unique
        for (int i = 0; i < kNumListens; i++) {
            for (int j = i + 1; j < kNumListens; j++) {
                bool eq = (memcmp(&handles[i], &handles[j], sizeof(ncclNetHandle_t)) == 0);
                EXPECT_FALSE(eq)
                    << "Handles identical for " << listens[i].label
                    << " and " << listens[j].label;
            }
        }

        // Send all handles to rank 1
        for (int i = 0; i < kNumListens; i++) {
            MPI_Send(&handles[i], sizeof(ncclNetHandle_t), MPI_BYTE,
                     peerRank, 60 + i, MPI_COMM_WORLD);
        }
    } else {
        for (int i = 0; i < kNumListens; i++) {
            MPI_Recv(&handles[i], sizeof(ncclNetHandle_t), MPI_BYTE,
                     peerRank, 60 + i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    // === Phase 2: ALL connect + accept ===
    int phase2Failed = 0;
    if (rank == 0) {
        for (int i = 0; i < kNumListens && !phase2Failed; i++) {
            ncclResult_t r = ncclSuccess;
            while (!recvComms[i] && r == ncclSuccess)
                r = AcceptConnection(listenComms[i], &recvComms[i]);
            if (r != ncclSuccess || !recvComms[i])
                phase2Failed = 1;
        }
    } else {
        for (int i = 0; i < kNumListens && !phase2Failed; i++) {
            ncclResult_t r = ncclSuccess;
            while (!sendComms[i] && r == ncclSuccess)
                r = ConnectToRemote(listens[i].dev, &handles[i], &sendComms[i]);
            if (r != ncclSuccess || !sendComms[i])
                phase2Failed = 1;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &phase2Failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (phase2Failed) {
        GTEST_SKIP() << "IB QP connect/accept failed (cross-subnet node pair)";
    }

    // === Phase 3: Transfer on ALL 4 connections ===
    for (int c = 0; c < kNumListens; c++) {
        void* comm = (rank == 0) ? recvComms[c] : sendComms[c];
        int seed = 2000 + c * 1000;
        int tag = 200 + c;

        void* buf = malloc(kTransferSize);
        ASSERT_NE(buf, nullptr);
        auto bufGuard = RCCLTestGuards::makeHostBufferAutoGuard(buf);
        void* mhandle = nullptr;
        ASSERT_EQ(RegisterMemory(comm, buf, kTransferSize, NCCL_PTR_HOST, &mhandle),
                  ncclSuccess);
        void* request = nullptr;
        auto mrGuard = RCCLTestGuards::makeScopeGuard([&]() {
            if (request) {
                // A failed wait does not cancel the request. Retain its MR and
                // buffer until this isolated test process exits.
                mhandle = nullptr;
                bufGuard.release();
            } else if (mhandle) {
                (void)DeregisterMemory(comm, mhandle);
                mhandle = nullptr;
            }
        });

        if (rank == 1) {
            fillHostBufferWithPattern<uint8_t>(buf, kTransferSize, makeBytePattern(seed));
        } else {
            memset(buf, 0xDE, kTransferSize);
        }

        if (rank == 0) {
            void* rb[1] = {buf}; size_t rs[1] = {kTransferSize};
            int rt[1] = {tag}; void* rh[1] = {mhandle};
            ASSERT_EQ(PostRecv(recvComms[c], 1, rb, rs, rt, rh, &request), ncclSuccess);
            ASSERT_NE(request, nullptr);
        }

        if (rank == 1) {
            PostSendWithRetry(sendComms[c], buf, kTransferSize, tag, mhandle, &request);
            int sendSize[1] = {0};
            ASSERT_EQ(WaitForCompletion(request, sendSize, kLargeTransferTimeoutMs), ncclSuccess)
                << listens[c].label << " send timed out";
            request = nullptr;
        }

        if (rank == 0) {
            int csz[1] = {0};
            ASSERT_EQ(WaitForCompletion(request, csz, kLargeTransferTimeoutMs), ncclSuccess)
                << listens[c].label << " recv timed out";
            request = nullptr;
            EXPECT_EQ(csz[0], (int)kTransferSize)
                << listens[c].label << " size mismatch";

            size_t errIdx = 0;
            uint8_t errExp = 0, errGot = 0;
            bool ok = verifyHostBufferData<uint8_t>(buf, kTransferSize,
                makeBytePattern(seed), 0, 0.0, &errIdx, &errExp, &errGot);
            EXPECT_TRUE(ok) << listens[c].label << " data mismatch at byte " << errIdx
                            << ": expected " << (int)errExp << " got " << (int)errGot;
        }

        void* mhandleToDeregister = mhandle;
        mhandle = nullptr;
        const ncclResult_t deregResult = DeregisterMemory(comm, mhandleToDeregister);
        if (deregResult != ncclSuccess) {
            // The scope guard must not retry a failed deregistration or free
            // memory that the transport may still associate with this MR.
            bufGuard.release();
            ADD_FAILURE() << listens[c].label << " deregistration failed with status "
                          << deregResult;
        }
    }

    // === Phase 4: Close ALL ===
    if (rank == 0) {
        for (int i = 0; i < kNumListens; i++)
            ASSERT_EQ(CloseRecvComm(recvComms[i]), ncclSuccess)
                << "CloseRecvComm failed for " << listens[i].label;
    } else {
        for (int i = 0; i < kNumListens; i++)
            ASSERT_EQ(CloseSendComm(sendComms[i]), ncclSuccess)
                << "CloseSendComm failed for " << listens[i].label;
    }

    if (rank == 0) {
        for (int i = 0; i < kNumListens; i++)
            ASSERT_EQ(CloseListenComm(listenComms[i]), ncclSuccess)
                << "CloseListenComm failed for " << listens[i].label;
    }
}

TEST_F(NetIbMPITest, MultipleSequentialConnections) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    int ndev = 0;
    ASSERT_EQ(GetDeviceCount(&ndev), ncclSuccess);
    ASSERT_GT(ndev, 0);

    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    // Open and close multiple connections sequentially to test resource cleanup
    const int kNumIterations = 5;
    for (int iter = 0; iter < kNumIterations; iter++) {
        ConnectionPair pair;
        ASSERT_EQ(SetupConnection(0, pair, rank, peerRank), ncclSuccess)
            << "Failed to setup connection on iteration " << iter;

        NetConnectionGuard connGuard(net_);
        if (rank == 0) {
            connGuard.setRecvComm(pair.recvComm);
            connGuard.setListenComm(pair.listenComm);
            EXPECT_NE(pair.recvComm, nullptr);
        } else {
            connGuard.setSendComm(pair.sendComm);
            EXPECT_NE(pair.sendComm, nullptr);
        }
        // connGuard destructor closes connection
    }

    if (MPIEnvironment::world_rank == 0) {
        TEST_INFO("Successfully completed %d sequential connection cycles", kNumIterations);
    }
}

TEST_F(NetIbMPITest, RapidConnectDisconnect) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    int ndev = 0;
    ASSERT_EQ(GetDeviceCount(&ndev), ncclSuccess);
    ASSERT_GT(ndev, 0);

    std::vector<ncclNetProperties_t> props(ndev);
    std::vector<int> physDevs;
    for (int i = 0; i < ndev; i++) {
        memset(&props[i], 0, sizeof(ncclNetProperties_t));
        ASSERT_EQ(GetDeviceProperties(i, &props[i]), ncclSuccess);
        if (!props[i].name || !strchr(props[i].name, '+'))
            physDevs.push_back(i);
    }
    ASSERT_FALSE(physDevs.empty()) << "No physical devices found";

    int mergedDev = CreateMergedDevice(3);
    if (SkipAgreedAcrossRanks(mergedDev == -1)) {
        GTEST_SKIP() << (mergedDev == -1 ? mergeSkipReason_ : "the peer could not create the merged device");
    }


    static constexpr int kIterations = 100;

    struct RdmaResourceCounts {
        int qp = -1;
        int cq = -1;
        int mr = -1;
        int pd = -1;
    };

    auto execCommand = [](const char* cmd) -> std::string {
        std::array<char, 256> buf{};
        std::string out;

        FILE* pipe = popen(cmd, "r");
        if (!pipe) return out;

        while (fgets(buf.data(), buf.size(), pipe) != nullptr)
            out += buf.data();

        pclose(pipe);
        return out;
    };

    auto countNonEmptyLines = [](const std::string& text) -> int {
        std::istringstream iss(text);
        std::string line;
        int count = 0;
        while (std::getline(iss, line)) {
            if (!line.empty()) count++;
        }
        return count;
    };

    auto readRdmaResourceCounts = [&]() -> RdmaResourceCounts {
        RdmaResourceCounts counts;

        std::string probe =
            execCommand("sh -c 'rdma resource show qp >/dev/null 2>&1 && "
                        "rdma resource show cq >/dev/null 2>&1 && "
                        "rdma resource show mr >/dev/null 2>&1 && "
                        "rdma resource show pd >/dev/null 2>&1 && echo OK'");
        if (probe.find("OK") == std::string::npos) return counts;

        std::string qpOut = execCommand("rdma resource show qp 2>/dev/null");
        std::string cqOut = execCommand("rdma resource show cq 2>/dev/null");
        std::string mrOut = execCommand("rdma resource show mr 2>/dev/null");
        std::string pdOut = execCommand("rdma resource show pd 2>/dev/null");

        if (qpOut.empty() || cqOut.empty() || mrOut.empty() || pdOut.empty()) return counts;

        counts.qp = countNonEmptyLines(qpOut);
        counts.cq = countNonEmptyLines(cqOut);
        counts.mr = countNonEmptyLines(mrOut);
        counts.pd = countNonEmptyLines(pdOut);

        return counts;
    };

    auto countsAvailable = [](const RdmaResourceCounts& c) -> bool {
        return c.qp >= 0 && c.cq >= 0 && c.mr >= 0 && c.pd >= 0;
    };

    RdmaResourceCounts before = readRdmaResourceCounts();

    MPI_Barrier(MPI_COMM_WORLD);

    for (int iter = 0; iter < kIterations; iter++) {
        void* listenComm = nullptr;
        void* recvComm = nullptr;
        void* sendComm = nullptr;
        ncclNetHandle_t handle;
        memset(&handle, 0, sizeof(handle));

        if (rank == 0) {
            ASSERT_EQ(CreateListenComm(mergedDev, &handle, &listenComm), ncclSuccess)
                << "CreateListenComm failed at iteration " << iter;
            ASSERT_NE(listenComm, nullptr)
                << "listenComm is NULL at iteration " << iter;

            MPI_Send(&handle, sizeof(ncclNetHandle_t), MPI_BYTE,
                     peerRank, 7000 + iter, MPI_COMM_WORLD);
        } else {
            MPI_Recv(&handle, sizeof(ncclNetHandle_t), MPI_BYTE,
                     peerRank, 7000 + iter, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            int attempts = 0;
            while (!recvComm && attempts < kMaxRetryAttempts) {
                ASSERT_EQ(AcceptConnection(listenComm, &recvComm), ncclSuccess)
                    << "AcceptConnection failed at iteration " << iter;
                if (!recvComm) usleep(kPollIntervalUs);
                attempts++;
            }
            ASSERT_NE(recvComm, nullptr)
                << "AcceptConnection did not complete at iteration " << iter;
        } else {
            int attempts = 0;
            while (!sendComm && attempts < kMaxRetryAttempts) {
                ASSERT_EQ(ConnectToRemote(mergedDev, &handle, &sendComm), ncclSuccess)
                    << "ConnectToRemote failed at iteration " << iter;
                if (!sendComm) usleep(kPollIntervalUs);
                attempts++;
            }
            ASSERT_NE(sendComm, nullptr)
                << "ConnectToRemote did not complete at iteration " << iter;
        }

        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            ASSERT_EQ(CloseRecvComm(recvComm), ncclSuccess)
                << "CloseRecvComm failed at iteration " << iter;
            ASSERT_EQ(CloseListenComm(listenComm), ncclSuccess)
                << "CloseListenComm failed at iteration " << iter;
        } else {
            ASSERT_EQ(CloseSendComm(sendComm), ncclSuccess)
                << "CloseSendComm failed at iteration " << iter;
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    RdmaResourceCounts after = readRdmaResourceCounts();

    if (countsAvailable(before) && countsAvailable(after)) {
        EXPECT_EQ(after.qp, before.qp)
            << "QP leak detected on rank " << rank
            << ": before=" << before.qp << " after=" << after.qp;
        EXPECT_EQ(after.cq, before.cq)
            << "CQ leak detected on rank " << rank
            << ": before=" << before.cq << " after=" << after.cq;
        EXPECT_EQ(after.mr, before.mr)
            << "MR leak detected on rank " << rank
            << ": before=" << before.mr << " after=" << after.mr;
        EXPECT_EQ(after.pd, before.pd)
            << "PD leak detected on rank " << rank
            << ": before=" << before.pd << " after=" << after.pd;
    } else {
        GTEST_SKIP() << "RDMA resource counters unavailable; rapid connect/disconnect "
                     << "behavior was tested, but QP/CQ/MR/PD leak check was skipped";
    }
}

TEST_F(NetIbMPITest, MultiRecv) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    static constexpr int kWidth = 8;
    static constexpr int kNumBatches = 255;
    static constexpr int kBaseTag = 8000;
    static constexpr size_t kSizes[kWidth] = {
        1, 64, 256, 1024, 4096, 16384, 65536, 131072
    };

    auto FillPattern = [&](void* buf, size_t size, int batch, int slot) {
        fillHostBufferWithPattern<uint8_t>(buf, size, [batch, slot](size_t j) {
            return static_cast<uint8_t>((batch * 17 + slot * 31 + j) % 256);
        });
    };

    auto CheckPattern = [&](void* buf, size_t size, int batch, int slot) -> bool {
        return verifyHostBufferData<uint8_t>(buf, size, [batch, slot](size_t j) {
            return static_cast<uint8_t>((batch * 17 + slot * 31 + j) % 256);
        });
    };

    ConnectionPair pair;
    ASSERT_EQ(SetupConnection(0, pair, rank, peerRank), ncclSuccess);
    void* recvComm = pair.recvComm;
    void* sendComm = pair.sendComm;

    NetConnectionGuard connGuard(net_);
    if (rank == 0) {
        connGuard.setRecvComm(pair.recvComm);
        connGuard.setListenComm(pair.listenComm);
    } else {
        connGuard.setSendComm(pair.sendComm);
    }

    for (int batch = 0; batch < kNumBatches; batch++) {
        size_t sizes[kWidth];
        int tags[kWidth];
        for (int i = 0; i < kWidth; i++) {
            sizes[i] = kSizes[i];
            tags[i] = kBaseTag + batch * kWidth + i;
        }

        if (rank == 0) {
            void* bufs[kWidth] = {};
            void* mhs[kWidth] = {};
            int recvSizes[kWidth] = {};

            auto cleanup = makeScopeGuard([&]() {
                for (int i = 0; i < kWidth; i++) {
                    if (mhs[i]) { DeregisterMemory(recvComm, mhs[i]); mhs[i] = nullptr; }
                    if (bufs[i]) { free(bufs[i]); bufs[i] = nullptr; }
                }
            });

            for (int i = 0; i < kWidth; i++) {
                bufs[i] = malloc(sizes[i]);
                ASSERT_NE(bufs[i], nullptr)
                    << "malloc failed for recv batch=" << batch << " slot=" << i;
                memset(bufs[i], 0xCC, sizes[i]);

                ASSERT_EQ(RegisterMemory(recvComm, bufs[i], sizes[i], NCCL_PTR_HOST, &mhs[i]),
                          ncclSuccess)
                    << "RegisterMemory failed for recv batch=" << batch << " slot=" << i;
                ASSERT_NE(mhs[i], nullptr);
            }

            void* req = nullptr;
            ASSERT_EQ(PostRecv(recvComm, kWidth, bufs, sizes, tags, mhs, &req), ncclSuccess)
                << "PostRecv failed for batch=" << batch;
            ASSERT_NE(req, nullptr) << "PostRecv returned null request for batch=" << batch;

            MPI_Barrier(MPI_COMM_WORLD);

            ASSERT_EQ(WaitForCompletion(req, recvSizes, kLargeTransferTimeoutMs), ncclSuccess)
                << "WaitForCompletion failed for recv batch=" << batch;

            for (int i = 0; i < kWidth; i++) {
                EXPECT_EQ(recvSizes[i], static_cast<int>(sizes[i]))
                    << "recv size mismatch at batch=" << batch << " slot=" << i;

                EXPECT_TRUE(CheckPattern(bufs[i], sizes[i], batch, i))
                    << "data mismatch at batch=" << batch
                    << " slot=" << i
                    << " size=" << sizes[i];
            }

            // cleanup guard fires here, deregistering MRs and freeing buffers
        } else {
            void* bufs[kWidth] = {};
            void* mhs[kWidth] = {};
            void* reqs[kWidth] = {};

            auto cleanup = makeScopeGuard([&]() {
                for (int i = 0; i < kWidth; i++) {
                    if (mhs[i]) { DeregisterMemory(sendComm, mhs[i]); mhs[i] = nullptr; }
                    if (bufs[i]) { free(bufs[i]); bufs[i] = nullptr; }
                }
            });

            for (int i = 0; i < kWidth; i++) {
                bufs[i] = malloc(sizes[i]);
                ASSERT_NE(bufs[i], nullptr)
                    << "malloc failed for send batch=" << batch << " slot=" << i;

                FillPattern(bufs[i], sizes[i], batch, i);

                ASSERT_EQ(RegisterMemory(sendComm, bufs[i], sizes[i], NCCL_PTR_HOST, &mhs[i]),
                          ncclSuccess)
                    << "RegisterMemory failed for send batch=" << batch << " slot=" << i;
                ASSERT_NE(mhs[i], nullptr);
            }

            MPI_Barrier(MPI_COMM_WORLD);

            for (int i = 0; i < kWidth; i++) {
                reqs[i] = nullptr;
                PostSendWithRetry(sendComm, bufs[i], sizes[i], tags[i], mhs[i], &reqs[i]);
                ASSERT_NE(reqs[i], nullptr)
                    << "PostSend returned null request for batch=" << batch
                    << " slot=" << i;
            }

            for (int i = 0; i < kWidth; i++) {
                int sentSize[1] = {0}; // send request yields one size entry
                ASSERT_EQ(WaitForCompletion(reqs[i], sentSize, kLargeTransferTimeoutMs), ncclSuccess)
                    << "send completion failed for batch=" << batch << " slot=" << i;
            }

            // cleanup guard fires here, deregistering MRs and freeing buffers
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    // connGuard closes comms on scope exit
}

TEST_F(NetIbMPITest, MultiRecvShuffled) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    int rank = MPIEnvironment::world_rank;
    int peerRank = (rank + 1) % 2;

    ASSERT_EQ(InitNetIb(), ncclSuccess);

    static constexpr int kWidth = 8;
    static constexpr int kNumBatches = 255;
    static constexpr int kBaseTag = 12000;
    // stride 100 between batches keeps tags visually distinct in debug logs
    static constexpr int kTagStride = 100;
    static constexpr size_t kBaseSizes[kWidth] = {
        1, 64, 256, 1024, 4096, 16384, 65536, 131072
    };

    // kRecvOrder[slot] = msgId posted at that recv slot (recv posts in slot order)
    static constexpr int kRecvOrder[kWidth] = {3, 0, 6, 1, 7, 2, 5, 4};
    // kSendOrder[issueIndex] = msgId to send at that issue position
    static constexpr int kSendOrder[kWidth] = {5, 2, 7, 0, 6, 3, 1, 4};

    auto FillPattern = [&](void* buf, size_t size, int batch, int msgId) {
        fillHostBufferWithPattern<uint8_t>(buf, size, [batch, msgId](size_t j) {
            return static_cast<uint8_t>((batch * 19 + msgId * 37 + j) % 256);
        });
    };

    auto CheckPattern = [&](void* buf, size_t size, int batch, int msgId) -> bool {
        return verifyHostBufferData<uint8_t>(buf, size, [batch, msgId](size_t j) {
            return static_cast<uint8_t>((batch * 19 + msgId * 37 + j) % 256);
        });
    };

    ConnectionPair pair;
    ASSERT_EQ(SetupConnection(0, pair, rank, peerRank), ncclSuccess);
    void* recvComm = pair.recvComm;
    void* sendComm = pair.sendComm;

    NetConnectionGuard connGuard(net_);
    if (rank == 0) {
        connGuard.setRecvComm(pair.recvComm);
        connGuard.setListenComm(pair.listenComm);
    } else {
        connGuard.setSendComm(pair.sendComm);
    }

    for (int batch = 0; batch < kNumBatches; batch++) {
        int msgTags[kWidth];
        size_t msgSizes[kWidth];
        for (int msgId = 0; msgId < kWidth; msgId++) {
            msgTags[msgId] = kBaseTag + batch * kTagStride + msgId;
            msgSizes[msgId] = kBaseSizes[msgId];
        }

        if (rank == 0) {
            void* bufs[kWidth] = {};
            void* mhs[kWidth] = {};
            size_t recvSizesArg[kWidth];
            int recvTags[kWidth];
            int recvSizesOut[kWidth] = {};

            auto cleanup = makeScopeGuard([&]() {
                for (int i = 0; i < kWidth; i++) {
                    if (mhs[i]) { DeregisterMemory(recvComm, mhs[i]); mhs[i] = nullptr; }
                    if (bufs[i]) { free(bufs[i]); bufs[i] = nullptr; }
                }
            });

            for (int slot = 0; slot < kWidth; slot++) {
                int msgId = kRecvOrder[slot];
                recvTags[slot] = msgTags[msgId];
                recvSizesArg[slot] = msgSizes[msgId];

                bufs[slot] = malloc(recvSizesArg[slot]);
                ASSERT_NE(bufs[slot], nullptr)
                    << "malloc failed for recv batch=" << batch << " slot=" << slot;
                memset(bufs[slot], 0xCC, recvSizesArg[slot]);

                ASSERT_EQ(RegisterMemory(recvComm, bufs[slot], recvSizesArg[slot],
                                         NCCL_PTR_HOST, &mhs[slot]),
                          ncclSuccess)
                    << "RegisterMemory failed for recv batch=" << batch << " slot=" << slot;
                ASSERT_NE(mhs[slot], nullptr);
            }

            void* req = nullptr;
            ASSERT_EQ(PostRecv(recvComm, kWidth, bufs, recvSizesArg, recvTags, mhs, &req),
                      ncclSuccess)
                << "PostRecv failed for batch=" << batch;
            ASSERT_NE(req, nullptr) << "PostRecv returned null request for batch=" << batch;

            MPI_Barrier(MPI_COMM_WORLD);

            ASSERT_EQ(WaitForCompletion(req, recvSizesOut, kLargeTransferTimeoutMs), ncclSuccess)
                << "WaitForCompletion failed for recv batch=" << batch;

            for (int slot = 0; slot < kWidth; slot++) {
                int msgId = kRecvOrder[slot];
                EXPECT_EQ(recvSizesOut[slot], static_cast<int>(msgSizes[msgId]))
                    << "recv size mismatch at batch=" << batch
                    << " slot=" << slot
                    << " msgId=" << msgId;

                EXPECT_TRUE(CheckPattern(bufs[slot], msgSizes[msgId], batch, msgId))
                    << "data mismatch at batch=" << batch
                    << " slot=" << slot
                    << " expected msgId=" << msgId
                    << " tag=" << msgTags[msgId]
                    << " size=" << msgSizes[msgId];
            }

            // cleanup guard fires here, deregistering MRs and freeing buffers
        } else {
            void* bufs[kWidth] = {};
            void* mhs[kWidth] = {};
            void* reqs[kWidth] = {};

            auto cleanup = makeScopeGuard([&]() {
                for (int i = 0; i < kWidth; i++) {
                    if (mhs[i]) { DeregisterMemory(sendComm, mhs[i]); mhs[i] = nullptr; }
                    if (bufs[i]) { free(bufs[i]); bufs[i] = nullptr; }
                }
            });

            for (int msgId = 0; msgId < kWidth; msgId++) {
                bufs[msgId] = malloc(msgSizes[msgId]);
                ASSERT_NE(bufs[msgId], nullptr)
                    << "malloc failed for send batch=" << batch << " msgId=" << msgId;

                FillPattern(bufs[msgId], msgSizes[msgId], batch, msgId);

                ASSERT_EQ(RegisterMemory(sendComm, bufs[msgId], msgSizes[msgId],
                                         NCCL_PTR_HOST, &mhs[msgId]),
                          ncclSuccess)
                    << "RegisterMemory failed for send batch=" << batch
                    << " msgId=" << msgId;
                ASSERT_NE(mhs[msgId], nullptr);
            }

            MPI_Barrier(MPI_COMM_WORLD);

            for (int oi = 0; oi < kWidth; oi++) {
                int msgId = kSendOrder[oi];
                reqs[msgId] = nullptr;
                PostSendWithRetry(sendComm, bufs[msgId], msgSizes[msgId],
                                  msgTags[msgId], mhs[msgId], &reqs[msgId]);
                ASSERT_NE(reqs[msgId], nullptr)
                    << "PostSend returned null request for batch=" << batch
                    << " msgId=" << msgId;
            }

            for (int msgId = 0; msgId < kWidth; msgId++) {
                int sentSize[1] = {0}; // send request yields one size entry
                ASSERT_EQ(WaitForCompletion(reqs[msgId], sentSize, kLargeTransferTimeoutMs),
                          ncclSuccess)
                    << "send completion failed for batch=" << batch
                    << " msgId=" << msgId;
            }

            // cleanup guard fires here, deregistering MRs and freeing buffers
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    // connGuard closes comms on scope exit
}

// CTS cache overflow stress test. N P2P connections x D outstanding recvs.
// Env: CTS_NUM_CONNS (32), CTS_QP_DEPTH (256), CTS_SNAP_EVERY (1).
// With RCCL_IB_P2P_DISABLE_CTS=0 the AINIC CTS table overflows ~256 entries
// and the drain times out; with =1 it passes. Requires exactly 2 ranks.
TEST_F(NetIbMPITest, CtsDepthStress) {
    SKIP_UNLESS_MPI_PREREQS(kExactTwoProcesses, kExactTwoProcesses,
                                         false, kMinGpusPerNode, kNoNodeLimit);

    net_ = &netIbCast;
    ASSERT_EQ(InitNetIb(), ncclSuccess);

    int ndev = 0;
    ASSERT_EQ(GetDeviceCount(&ndev), ncclSuccess);
    ASSERT_GT(ndev, 0);

    const int rank        = MPIEnvironment::world_rank;
    const int kMaxRetries = 10000000;

    auto envInt = [](const char* name, int dflt) {
        const char* e = getenv(name);
        return e ? atoi(e) : dflt;
    };
    const int numConns  = envInt("CTS_NUM_CONNS",  32);
    const int qpDepth   = envInt("CTS_QP_DEPTH",   256);
    const int snapEvery = envInt("CTS_SNAP_EVERY", 1);
    ASSERT_GT(numConns,  0) << "CTS_NUM_CONNS must be > 0";
    ASSERT_GT(qpDepth,   0) << "CTS_QP_DEPTH must be > 0";
    ASSERT_GT(snapEvery, 0) << "CTS_SNAP_EVERY must be > 0";

    const int totalEntries = numConns * qpDepth;
    const size_t bufSize   = 4096;
    const int    baseTag   = 100;

    std::cout << "[Rank " << rank << "] CtsDepthStress:"
              << "  numConns=" << numConns
              << "  qpDepth=" << qpDepth
              << "  totalCtsEntries=" << totalEntries
              << "  snapEvery=" << snapEvery
              << "  ndev=" << ndev
              << "\n" << std::flush;

    // Self-cleaning so ASSERT_* mid-fill doesn't leak comms / MRs / bufs.
    struct Conn {
        ncclNet_t* net = nullptr;
        void* sendComm   = nullptr;
        void* recvComm   = nullptr;
        void* listenComm = nullptr;
        void* sendMhandle = nullptr;
        std::vector<void*> recvMhandles;
        std::vector<void*> recvBufs;
        std::vector<void*> recvRequests;

        Conn() = default;
        Conn(const Conn&) = delete;
        Conn& operator=(const Conn&) = delete;

        ~Conn() {
            if (!net) return;
            for (size_t d = 0; d < recvMhandles.size(); d++) {
                if (recvMhandles[d] && recvComm) net->deregMr(recvComm, recvMhandles[d]);
            }
            for (auto* b : recvBufs) if (b) free(b);
            if (sendMhandle && sendComm) net->deregMr(sendComm, sendMhandle);
            if (recvComm)   net->closeRecv(recvComm);
            if (sendComm)   net->closeSend(sendComm);
            if (listenComm) net->closeListen(listenComm);
        }
    };

    using namespace NetIbCts;
    CounterMap snapInit = takeSnapshot();
    std::cout << "[Rank " << rank << "] snapshot: Init\n" << std::flush;

    std::vector<std::unique_ptr<Conn>> conns(numConns);
    for (int i = 0; i < numConns; i++) {
        conns[i] = std::make_unique<Conn>();
        conns[i]->net = net_;
    }

    if (rank == 0) {
        std::vector<ncclNetHandle_t> handles(numConns);
        std::cout << "[Rank 0] listen() x " << numConns << "...\n" << std::flush;
        for (int i = 0; i < numConns; i++) {
            ASSERT_EQ(net_->listen(initCtx_, i % ndev, &handles[i],
                                   &conns[i]->listenComm), ncclSuccess)
                << "listen failed conn=" << i;
            ASSERT_EQ(rcclCastNetP2pPolicy(&handles[i], 1), ncclSuccess);
            MPI_Send(&handles[i], sizeof(ncclNetHandle_t), MPI_BYTE,
                     1, i, MPI_COMM_WORLD);
        }

        std::cout << "[Rank 0] accept() x " << numConns << "...\n" << std::flush;
        for (int i = 0; i < numConns; i++) {
            int retries = 0;
            while (!conns[i]->recvComm) {
                ASSERT_EQ(net_->accept(conns[i]->listenComm,
                                       &conns[i]->recvComm, nullptr),
                          ncclSuccess) << "accept failed conn=" << i;
                ++retries;
                if (retries % 1000 == 0) usleep(100);
                ASSERT_LT(retries, kMaxRetries) << "accept timeout conn=" << i;
            }
            conns[i]->recvBufs.resize(qpDepth);
            conns[i]->recvMhandles.resize(qpDepth, nullptr);
            conns[i]->recvRequests.resize(qpDepth, nullptr);
            for (int d = 0; d < qpDepth; d++) {
                conns[i]->recvBufs[d] = malloc(bufSize);
                ASSERT_NE(conns[i]->recvBufs[d], nullptr);
                ASSERT_EQ(RegisterMemory(conns[i]->recvComm,
                                         conns[i]->recvBufs[d], bufSize,
                                         NCCL_PTR_HOST,
                                         &conns[i]->recvMhandles[d]), ncclSuccess)
                    << "regMr failed conn=" << i << " depth=" << d;
            }
        }
        std::cout << "[Rank 0] all " << numConns << " connections up\n" << std::flush;

        MPI_Barrier(MPI_COMM_WORLD);

        // snapBeforePostRecv: fixed baseline for the final delta.
        // snapStep: advances each sample so prints are per-window.
        CounterMap snapBeforePostRecv = takeSnapshot();
        CounterMap snapStep           = snapBeforePostRecv;
        std::cout << "[Rank 0] snapshot: BeforePostRecv\n"
                  << "[Rank 0] filling " << numConns << " x " << qpDepth
                  << " = " << totalEntries << " CTS entries...\n" << std::flush;

        bool overflowDetected = false;
        int  overflowAtConn   = -1;

        for (int i = 0; i < numConns; i++) {
            for (int d = 0; d < qpDepth; d++) {
                void*  rb[1]  = {conns[i]->recvBufs[d]};
                size_t rs[1]  = {bufSize};
                int    rt[1]  = {baseTag + i * qpDepth + d};
                void*  rh[1]  = {conns[i]->recvMhandles[d]};
                ASSERT_EQ(PostRecv(conns[i]->recvComm, 1, rb, rs, rt, rh,
                                   &conns[i]->recvRequests[d]), ncclSuccess)
                    << "PostRecv failed conn=" << i << " depth=" << d;
                ASSERT_NE(conns[i]->recvRequests[d], nullptr);
            }

            if ((i + 1) % snapEvery == 0) {
                CounterMap snapNow = takeSnapshot();
                printSummary(rank, "filling step", i + 1, qpDepth, snapStep, snapNow);
                auto s = calcSummary(snapStep, snapNow);
                if ((s.retx_pkts > 0 || s.ack_timeout > 0) && !overflowDetected) {
                    overflowDetected = true;
                    overflowAtConn   = i + 1;
                    printDelta(rank, "BeforePostRecv", "OverflowPoint",
                               snapBeforePostRecv, snapNow);
                }
                snapStep = std::move(snapNow);
            }
        }

        CounterMap snapAfterRecv = takeSnapshot();
        std::cout << "\n[Rank 0] snapshot: AfterPostRecv\n" << std::flush;
        printDelta(rank, "BeforePostRecv", "AfterPostRecv",
                   snapBeforePostRecv, snapAfterRecv);
        printSummary(rank, "FINAL after all PostRecv", numConns, qpDepth,
                     snapBeforePostRecv, snapAfterRecv);

        if (!overflowDetected)
            std::cout << "[Rank 0] No overflow at " << totalEntries
                      << " entries. Try CTS_NUM_CONNS=" << numConns * 2 << "\n"
                      << std::flush;
        else
            std::cout << "[Rank 0] Overflow confirmed at conn=" << overflowAtConn
                      << " (~" << overflowAtConn * qpDepth << " entries)\n"
                      << std::flush;

        // On overflow, WaitForCompletion times out and we report the partial
        // completion count -- that's the observable CTS-overflow signature.
        MPI_Barrier(MPI_COMM_WORLD);

        std::cout << "[Rank 0] draining " << numConns << " connections"
                  << (overflowDetected ? " (OVERFLOW - expect drain timeout)" : "")
                  << "...\n" << std::flush;

        int totalCompleted = 0;
        for (int i = 0; i < numConns; i++) {
            for (int d = 0; d < qpDepth; d++) {
                int sizes[1] = {0};
                if (WaitForCompletion(conns[i]->recvRequests[d], sizes,
                                      kLargeTransferTimeoutMs) != ncclSuccess) {
                    std::cout << "[Rank 0] TIMEOUT conn=" << i
                              << " depth=" << d
                              << " total_completed=" << totalCompleted << "\n"
                              << std::flush;
                    goto drain_done;
                }
                totalCompleted++;
            }
            if ((i + 1) % 8 == 0)
                std::cout << "[Rank 0] drained " << (i+1) << "/" << numConns
                          << " (" << totalCompleted << " completions)\n"
                          << std::flush;
        }
        drain_done:
        std::cout << "[Rank 0] " << totalCompleted << "/" << totalEntries
                  << " completions done\n" << std::flush;

        CounterMap snapAfterBurst = takeSnapshot();
        std::cout << "[Rank 0] snapshot: AfterBurst\n" << std::flush;
        printDelta(rank, "AfterPostRecv", "AfterBurst", snapAfterRecv, snapAfterBurst);
        printSummary(rank, "AfterBurst delta", numConns, qpDepth,
                     snapAfterRecv, snapAfterBurst);
        printDelta(rank, "Init", "Full run", snapInit, snapAfterBurst);
        printSummary(rank, "Full run", numConns, qpDepth, snapInit, snapAfterBurst);

        EXPECT_EQ(totalCompleted, totalEntries);

        MPI_Barrier(MPI_COMM_WORLD);

    } else {
        HostBufferAutoGuard sendBufGuard(malloc(bufSize));
        void* const sendBuf = sendBufGuard.get();
        ASSERT_NE(sendBuf, nullptr);
        memset(sendBuf, 0xab, bufSize);

        std::cout << "[Rank 1] connect() x " << numConns << "...\n" << std::flush;
        for (int i = 0; i < numConns; i++) {
            ncclNetHandle_t handle;
            MPI_Recv(&handle, sizeof(ncclNetHandle_t), MPI_BYTE,
                     0, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            int retries = 0;
            while (!conns[i]->sendComm) {
                ASSERT_EQ(net_->connect(initCtx_, i % ndev, &handle,
                                        &conns[i]->sendComm, nullptr),
                          ncclSuccess) << "connect failed conn=" << i;
                ++retries;
                if (retries % 1000 == 0) usleep(100);
                ASSERT_LT(retries, kMaxRetries) << "connect timeout conn=" << i;
            }
            ASSERT_EQ(RegisterMemory(conns[i]->sendComm, sendBuf, bufSize,
                                     NCCL_PTR_HOST, &conns[i]->sendMhandle), ncclSuccess)
                << "regMr failed conn=" << i;
        }
        std::cout << "[Rank 1] all " << numConns << " connections up\n" << std::flush;

        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);

        int totalCompleted = 0;
        for (int i = 0; i < numConns; i++) {
            std::vector<void*> sendRequests(qpDepth, nullptr);
            for (int d = 0; d < qpDepth; d++) {
                int sendTag = baseTag + i * qpDepth + d;
                PostSendWithRetry(conns[i]->sendComm, sendBuf, bufSize,
                                  sendTag, conns[i]->sendMhandle,
                                  &sendRequests[d]);
                ASSERT_NE(sendRequests[d], nullptr)
                    << "null send request conn=" << i << " depth=" << d;
            }
            for (int d = 0; d < qpDepth; d++) {
                int sizes[1] = {0};
                if (WaitForCompletion(sendRequests[d], sizes,
                                      kLargeTransferTimeoutMs) != ncclSuccess) {
                    std::cout << "[Rank 1] TIMEOUT conn=" << i
                              << " depth=" << d
                              << " total_completed=" << totalCompleted << "\n"
                              << std::flush;
                    goto sender_drain_done;
                }
                totalCompleted++;
            }
        }
        sender_drain_done:
        std::cout << "[Rank 1] " << totalCompleted << "/" << totalEntries
                  << " sends completed\n" << std::flush;
        EXPECT_EQ(totalCompleted, totalEntries);

        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);
}

#endif // MPI_TESTS_ENABLED
