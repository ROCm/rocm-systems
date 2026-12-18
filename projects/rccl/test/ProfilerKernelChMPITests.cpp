/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// KernelCh profiling on the dedicated per-communicator profiler thread (NCCL 2.31.2).
//
// The kernel writes a start/stop timestamp and a per-channel work counter into
// host-pinned memory; ncclProfilerPostPlanWork() posts one op per (task, channel)
// from the host task that launches the plan, and the profiler thread fires
// KernelCh start/stop once the counters show the work ran. Posting from the host
// task rather than from proxy progress is what reaches plans with no proxy ops
// (intra-node P2P and SHM) and re-posts on every graph replay.
//
// Every check here goes through the recorder plugin, which sees exactly what any
// external profiler plugin would. The invariant most of them lean on: a Coll or
// P2p event advertises nChannels, and exactly that many KernelCh children must
// arrive under it. Completion-gating plugins (inspector, example) refcount the
// parent by that number, so a missing child leaks the parent and an extra one
// frees it early.
//
// RCCL's DDA collectives return before the enqueue path and raise no profiler
// events at all, so the suite runs with RCCL_DDA_ENABLE=0; otherwise a full
// single-node communicator takes DDA for AllReduce and records nothing.

#include "MPITestBase.hpp"
#include "TestChecks.hpp"
#include "ProfilerRecorderHelpers.hpp"
#include "SymmetricMemPrereq.hpp"

#include "comm.h"
#include "rccl_common.h"
#include "transport.h"
#include "plugin/nccl_profiler.h"
#include "plugin/profiler_kernelch_recorder.h"

#include <hip/hip_runtime.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef MPI_TESTS_ENABLED

using namespace MPITestConstants;

namespace {

constexpr int kDrainTimeoutMs = 20000;

long currentTid() { return (long)syscall(SYS_gettid); }

bool isTask(const RcclKchRecord& r) { return r.type == ncclProfileColl || r.type == ncclProfileP2p; }

bool envIsOne(const char* name)
{
    const char* v = getenv(name);
    return v && atoi(v) == 1;
}

// Outcome of checking one snapshot. Kept as data so a test can add its own
// expectations on top of the shared ones.
struct KernelChStats {
  size_t tasks = 0;
  size_t kernelCh = 0;
  size_t advertised = 0;  // sum of nChannels over tasks
  std::set<long> kernelChTids;
};

}  // namespace

class ProfilerKernelChMPITest : public MPITestBase
{
protected:
    void SetUp() override
    {
        MPITestBase::SetUp();
        callerTid_ = currentTid();
        recorder_.Load();
    }

    void TearDown() override
    {
        if(ownedStream_)
        {
            (void)hipStreamSynchronize(ownedStream_);
            (void)hipStreamDestroy(ownedStream_);
            ownedStream_ = nullptr;
        }
        freeSymmetricBuffers();
        freeBuffers();
        for(auto it = ownedComms_.rbegin(); it != ownedComms_.rend(); ++it) (void)ncclCommDestroy(*it);
        ownedComms_.clear();
        MPITestBase::TearDown();
        recorder_.Unload();
    }

    // Create a default communicator and stream, and confirm RCCL loaded the
    // recorder. RCCL remembers a failed profiler load for the life of the process
    // and never retries, so a communicator created earlier in this binary without
    // the plugin configured leaves this one without it.
    std::string createCommWithRecorder(ncclComm_t* comm, hipStream_t* stream)
    {
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        return createConfiguredCommWithRecorder(&config, comm, stream);
    }

    // The same for a communicator built from a config the test controls. The vote
    // on failure comes before any barrier (MPITestCore::createTestCommunicator has
    // one that only succeeding ranks reach), so a rank that fails cannot strand
    // the others. Both are released in TearDown.
    std::string createConfiguredCommWithRecorder(ncclConfig_t* config, ncclComm_t* comm, hipStream_t* stream)
    {
        bool failed = createConfiguredComm(config, comm) != ncclSuccess ||
                      hipStreamCreate(&ownedStream_) != hipSuccess;
        if(MPIHelpers::anyRankTrue(failed))
        {
            ADD_FAILURE() << (failed ? "communicator or stream creation failed"
                                     : "communicator or stream creation failed on another rank");
            return "no communicator";
        }
        *stream = ownedStream_;
        return recorderNotLoadedReason();
    }

    // A failure, not a skip: the same outcome comes from RCCL rejecting the
    // recorder, which is exactly the broken integration this suite exists to catch.
    std::string recorderNotLoadedReason()
    {
        const std::string why = recorder_.NotLoadedOnAnyRank();
        if(why.empty()) return {};
        ADD_FAILURE() << why << " (see the profiler_kernelch categories)";
        return "recorder plugin not loaded";
    }

    // Non-blocking communicators return ncclInProgress from init and enqueue;
    // wait until the pending operation has settled.
    static ncclResult_t settle(ncclComm_t comm, ncclResult_t res)
    {
        while(res == ncclInProgress)
        {
            if(ncclCommGetAsyncError(comm, &res) != ncclSuccess) return ncclInternalError;
            if(res == ncclInProgress) std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return res;
    }

    // A communicator built from a config the test controls, destroyed in TearDown
    // unless the test destroys it first through destroyOwnedComm().
    ncclResult_t createConfiguredComm(ncclConfig_t* config, ncclComm_t* out)
    {
        ncclUniqueId id{};
        ncclResult_t idRes = ncclSuccess;
        if(MPIEnvironment::world_rank == 0) idRes = ncclGetUniqueId(&id);
        MPI_Bcast(&idRes, sizeof(idRes), MPI_BYTE, 0, MPI_COMM_WORLD);
        if(idRes != ncclSuccess) return idRes;
        MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        ncclResult_t res =
            ncclCommInitRankConfig(out, MPIEnvironment::world_size, id, MPIEnvironment::world_rank, config);
        if(res == ncclInProgress) res = settle(*out, res);
        if(res == ncclSuccess) ownedComms_.push_back(*out);
        return res;
    }

    ncclResult_t destroyOwnedComm(ncclComm_t comm)
    {
        forgetOwnedComm(comm);
        return ncclCommDestroy(comm);
    }

    void forgetOwnedComm(ncclComm_t comm)
    {
        ownedComms_.erase(std::remove(ownedComms_.begin(), ownedComms_.end(), comm), ownedComms_.end());
    }

    std::vector<long> proxyThreadIds()
    {
        std::vector<long> tids(recorder_.ProxyThreads(nullptr, 0) + 16);
        tids.resize(std::min(recorder_.ProxyThreads(tids.data(), tids.size()), tids.size()));
        return tids;
    }

    std::vector<RcclKchRecord> snapshot() { return recorder_.Snapshot(); }

    // The records from index `from` on, with parent indices rebased onto them, so
    // a test can judge work done after a point while the communicator stays alive.
    static std::vector<RcclKchRecord> recordsFrom(const std::vector<RcclKchRecord>& recs, size_t from)
    {
        std::vector<RcclKchRecord> tail;
        for(size_t i = from; i < recs.size(); i++)
        {
            RcclKchRecord r = recs[i];
            r.parentIndex = (r.parentIndex >= (int64_t)from) ? r.parentIndex - (int64_t)from : -1;
            tail.push_back(r);
        }
        return tail;
    }

    // Wait for the profiler thread to deliver every KernelCh the recorded tasks
    // advertise. The stream being synchronized only means the kernels finished;
    // the thread observes them asynchronously.
    std::vector<RcclKchRecord> waitForDrain(size_t minTasks)
    {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kDrainTimeoutMs);
        std::vector<RcclKchRecord> recs;
        while(true)
        {
            recs = snapshot();
            size_t tasks = 0, advertised = 0, stopped = 0;
            for(const auto& r : recs)
            {
                if(isTask(r))
                {
                    ++tasks;
                    advertised += r.nChannels;
                }
                if(r.type == ncclProfileKernelCh && r.stopEvents > 0) ++stopped;
            }
            if(tasks >= minTasks && stopped >= advertised) break;
            if(std::chrono::steady_clock::now() > deadline)
            {
                ADD_FAILURE() << "profiler thread did not drain within " << kDrainTimeoutMs << " ms: " << tasks
                              << " of " << minTasks << " Coll/P2p recorded, " << stopped << " of " << advertised
                              << " advertised KernelCh stopped";
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return recs;
    }

    // The invariants every KernelCh-enabled workload must satisfy, whatever the
    // transport. Non-fatal so every rank reaches the closing barrier. Each
    // communicator has one profiler thread unless it shares its parent's, so the
    // expected thread count is the number of thread-owning communicators involved.
    // slotReuse is for runs that drive the host past the per-channel slot ring:
    // start and stop are then read from slots that may hold different ops.
    KernelChStats checkBalanced(const std::vector<RcclKchRecord>& recs, const char* what,
                                size_t expectedThreads = 1, bool slotReuse = false)
    {
        KernelChStats s;
        std::map<int64_t, std::vector<int>> childChannels;  // task index -> channel ids
        for(size_t i = 0; i < recs.size(); i++)
        {
            const RcclKchRecord& r = recs[i];
            if(isTask(r))
            {
                ++s.tasks;
                s.advertised += r.nChannels;
                childChannels[(int64_t)i];  // a task with no children must still be checked
                continue;
            }
            if(r.type != ncclProfileKernelCh) continue;
            ++s.kernelCh;
            // Start, stop state and stop all count: each must come from a profiler thread.
            s.kernelChTids.insert(r.startTid);
            if(r.stopTid) s.kernelChTids.insert(r.stopTid);
            if(r.stateTid) s.kernelChTids.insert(r.stateTid);
            EXPECT_GE(r.parentIndex, 0) << what << ": KernelCh on channel " << r.channelId
                                        << " has no Coll/P2p parent";
            if(r.parentIndex >= 0)
            {
                EXPECT_TRUE(isTask(recs[r.parentIndex]))
                    << what << ": KernelCh parent is not a Coll/P2p event";
                childChannels[r.parentIndex].push_back(r.channelId);
            }
            EXPECT_EQ(1, r.stopEvents) << what << ": KernelCh on channel " << r.channelId << " stopped "
                                       << r.stopEvents << " times";
            EXPECT_EQ(1, r.stopStates) << what << ": KernelCh on channel " << r.channelId
                                       << " got " << r.stopStates << " stop states";
            EXPECT_NE(0u, r.startTimer) << what << ": KernelCh start timer is zero";
            EXPECT_NE(0u, r.stopTimer) << what << ": KernelCh stop timer is zero";
            if(!slotReuse)
                EXPECT_GE(r.stopTimer, r.startTimer)
                    << what << ": KernelCh on channel " << r.channelId << " stops before it starts";
        }

        for(auto& [taskIdx, channels] : childChannels)
        {
            const RcclKchRecord& t = recs[taskIdx];
            EXPECT_EQ((size_t)t.nChannels, channels.size())
                << what << ": " << t.func << " (seq " << t.seqNumber << ") advertised " << t.nChannels
                << " channels but got " << channels.size() << " KernelCh children";
            std::sort(channels.begin(), channels.end());
            EXPECT_TRUE(std::adjacent_find(channels.begin(), channels.end()) == channels.end())
                << what << ": " << t.func << " got two KernelCh children on the same channel";
        }

        EXPECT_GT(s.tasks, 0u) << what << ": no Coll/P2p events recorded. RCCL's DDA collectives bypass the "
                                  "profiler entirely; run with RCCL_DDA_ENABLE=0";
        EXPECT_GT(s.kernelCh, 0u) << what << ": no KernelCh events recorded";
        EXPECT_EQ(s.advertised, s.kernelCh) << what << ": advertised vs delivered KernelCh";
        // Dedicated profiler threads, never the thread that called RCCL.
        EXPECT_EQ(expectedThreads, s.kernelChTids.size())
            << what << ": KernelCh arrived on " << s.kernelChTids.size() << " threads";
        EXPECT_EQ(0u, s.kernelChTids.count(callerTid_))
            << what << ": KernelCh delivered on the thread that issued the collectives";
        for(long tid : proxyThreadIds())
            EXPECT_EQ(0u, s.kernelChTids.count(tid)) << what << ": KernelCh delivered on a proxy thread";
        // The host task that posts the work delivers its Coll/P2p events; on a graph
        // replay that is HIP's host callback thread, not the caller.
        std::set<long> taskTids;
        for(const auto& r : recs)
        {
            if(!isTask(r)) continue;
            taskTids.insert(r.startTid);
            if(r.stopTid) taskTids.insert(r.stopTid);
        }
        for(long tid : taskTids)
            EXPECT_EQ(0u, s.kernelChTids.count(tid))
                << what << ": KernelCh delivered on thread " << tid << ", which also delivered Coll/P2p events";
        EXPECT_EQ(0u, recorder_.Anomalies()) << what << ": recorder saw unbalanced start/stop calls";
        return s;
    }

    // Consecutive work on one channel of one communicator is serialized on the
    // device, so in the order the host posted it each KernelCh must start no
    // earlier than its predecessor on that channel stopped. A timestamp read from
    // a slot the device already reused for later work breaks this.
    void checkPerChannelOrder(const std::vector<RcclKchRecord>& recs, const char* what)
    {
        std::map<std::pair<uint64_t, int>, std::vector<const RcclKchRecord*>> byChannel;
        for(const auto& r : recs)
            if(r.type == ncclProfileKernelCh && r.parentIndex >= 0)
                byChannel[{r.commId, r.channelId}].push_back(&r);
        size_t violations = 0;
        for(auto& [key, list] : byChannel)
        {
            std::sort(list.begin(), list.end(), [&](const RcclKchRecord* a, const RcclKchRecord* b) {
                return recs[a->parentIndex].order < recs[b->parentIndex].order;
            });
            for(size_t i = 1; i < list.size(); i++)
            {
                if(list[i]->startTimer < list[i - 1]->stopTimer)
                {
                    if(violations++ < 5)
                        ADD_FAILURE() << what << ": channel " << key.second << " work #" << i << " starts at "
                                      << list[i]->startTimer << ", before work #" << i - 1 << " stopped at "
                                      << list[i - 1]->stopTimer;
                }
            }
        }
        EXPECT_EQ(0u, violations) << what << ": KernelCh timestamps out of order on a channel";
    }

    // Setup that precedes collective work fails on every rank or on none: one rank
    // leaving alone would strand the rest in the next collective. Returns a reason
    // to leave the test once the failure is recorded.
    std::string agreeOn(bool localFailure, const char* what)
    {
        if(!MPIHelpers::anyRankTrue(localFailure)) return {};
        ADD_FAILURE() << what << (localFailure ? "" : " on another rank");
        return what;
    }

    std::string allocBuffers(size_t count)
    {
        count_ = count;
        bool failed = hipMalloc(&send_, count * sizeof(float)) != hipSuccess ||
                      hipMalloc(&recv_, count * sizeof(float)) != hipSuccess ||
                      hipMemset(send_, 0, count * sizeof(float)) != hipSuccess;
        return agreeOn(failed, "buffer allocation failed");
    }

    // Capture `ops` AllReduces of `count` elements and instantiate the graph,
    // agreed across ranks; on failure every rank releases what it built.
    std::string captureAllReduces(ncclComm_t comm, hipStream_t stream, int ops, size_t count, hipGraph_t* graph,
                                  hipGraphExec_t* exec)
    {
        *graph = nullptr;
        *exec = nullptr;
        // Agreed before any rank captures: with runtime connect, the first captured
        // collective sets up connections with its peers.
        bool began = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess;
        std::string beginReason = agreeOn(!began, "stream capture did not begin");
        if(!beginReason.empty())
        {
            if(began && hipStreamEndCapture(stream, graph) == hipSuccess && *graph) (void)hipGraphDestroy(*graph);
            *graph = nullptr;
            return beginReason;
        }
        bool ok = true;
        for(int i = 0; i < ops; i++)
            if(ncclAllReduce(send_, recv_, count, ncclFloat, ncclSum, comm, stream) != ncclSuccess) ok = false;
        if(hipStreamEndCapture(stream, graph) != hipSuccess) ok = false;
        if(ok && hipGraphInstantiate(exec, *graph, nullptr, nullptr, 0) != hipSuccess) ok = false;
        std::string reason = agreeOn(!ok, "graph capture or instantiation failed");
        if(!reason.empty())
        {
            if(*exec) (void)hipGraphExecDestroy(*exec);
            if(*graph) (void)hipGraphDestroy(*graph);
            *graph = nullptr;
            *exec = nullptr;
        }
        return reason;
    }

    void freeBuffers()
    {
        if(send_) (void)hipFree(send_);
        if(recv_) (void)hipFree(recv_);
        send_ = recv_ = nullptr;
    }

    ncclResult_t allReduce(ncclComm_t comm, hipStream_t stream)
    {
        return ncclAllReduce(send_, recv_, count_, ncclFloat, ncclSum, comm, stream);
    }

    // Send and receive buffers from ncclMemAlloc, each registered as a symmetric
    // window. Registration is collective, so allocation is agreed on first.
    std::string allocSymmetricBuffers(ncclComm_t comm, size_t sendBytes, size_t recvBytes)
    {
        bool failed = ncclMemAlloc(&symSend_, sendBytes) != ncclSuccess ||
                      ncclMemAlloc(&symRecv_, recvBytes) != ncclSuccess ||
                      hipMemset(symSend_, 0, sendBytes) != hipSuccess;
        std::string reason = agreeOn(failed, "symmetric buffer allocation failed");
        if(!reason.empty()) return reason;
        symComm_ = comm;
        // Both calls are collective, so every rank makes both whatever the first returns.
        ncclResult_t sendRes =
            ncclCommWindowRegister(comm, symSend_, sendBytes, &symWins_[0], NCCL_WIN_COLL_SYMMETRIC);
        ncclResult_t recvRes =
            ncclCommWindowRegister(comm, symRecv_, recvBytes, &symWins_[1], NCCL_WIN_COLL_SYMMETRIC);
        return agreeOn(sendRes != ncclSuccess || recvRes != ncclSuccess, "symmetric window registration failed");
    }

    // Windows go before their communicator, so TearDown calls this ahead of the
    // communicator teardown.
    void freeSymmetricBuffers()
    {
        for(ncclWindow_t& win : symWins_)
        {
            if(win) (void)ncclCommWindowDeregister(symComm_, win);
            win = nullptr;
        }
        if(symSend_) (void)ncclMemFree(symSend_);
        if(symRecv_) (void)ncclMemFree(symRecv_);
        symSend_ = symRecv_ = nullptr;
        symComm_ = nullptr;
    }

    void runGinCollectivePhases(bool reduceScatter);
    void checkSymmetricPhases(const std::vector<RcclKchRecord>& recs, const KernelChStats& stats,
                              const char* caseName, const char* expectedKernel);

    ProfilerRecorder recorder_;
    long callerTid_ = 0;
    std::vector<ncclComm_t> ownedComms_;
    hipStream_t ownedStream_ = nullptr;
    void* send_ = nullptr;
    void* recv_ = nullptr;
    size_t count_ = 0;
    ncclComm_t symComm_ = nullptr;
    ncclWindow_t symWins_[2] = {nullptr, nullptr};
    void* symSend_ = nullptr;
    void* symRecv_ = nullptr;
};

#define KCH_SKIP_IF_NEEDED(reason)                 \
    do {                                           \
        std::string r_ = (reason);                 \
        if(!r_.empty()) { GTEST_SKIP() << r_; }    \
    } while(0)

// Eager collectives: every Coll gets exactly its advertised KernelCh children,
// all delivered by one dedicated thread.
TEST_F(ProfilerKernelChMPITest, EagerAllReduceIsBalanced)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 20));

    constexpr int kIters = 16;
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    auto recs = waitForDrain(kIters);
    KernelChStats s = checkBalanced(recs, "eager AllReduce");
    EXPECT_EQ((size_t)kIters, s.tasks);
    checkPerChannelOrder(recs, "eager AllReduce");
    freeBuffers();
}

// The point of moving off the proxy thread: an all-intra-node communicator has no
// proxy ops at all, and must still be timed.
TEST_F(ProfilerKernelChMPITest, ProxyLessIntraNodeIsTimed)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2, kNoProcessLimit, kNoPowerOfTwoRequired, 1, kRequireSingleNode))
        GTEST_SKIP() << "needs at least 2 ranks on a single node";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 20));

    constexpr int kIters = 8;
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    auto recs = waitForDrain(kIters);
    // The premise first: had this path used the proxy, the old design covered it
    // too. A host where neither P2P nor SHM is usable falls back to the network.
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(recorder_.ProxyOpCount() != 0, "intra-node AllReduce posted proxy ops, so "
                                                                   "this host does not offer a proxy-less plan"));
    KernelChStats s = checkBalanced(recs, "intra-node AllReduce");
    EXPECT_EQ((size_t)kIters, s.tasks);
    freeBuffers();
}

// A plan with proxy ops must still get its KernelCh from the profiler thread
// rather than from proxy progress, as it did before the move. Across nodes the
// network gives it proxy ops; on one node, NCCL_P2P_DISABLE=1 with
// NCCL_SHM_DISABLE=1 forces the network transport, which also shows the
// recorder's proxy counter can move, the premise the proxy-less tests rely on.
TEST_F(ProfilerKernelChMPITest, ProxyPathKernelChOffProxyThread)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    if(detectNodeCount() < 2 && !(envIsOne("NCCL_P2P_DISABLE") && envIsOne("NCCL_SHM_DISABLE")))
        GTEST_SKIP() << "needs ranks on 2 nodes, or NCCL_P2P_DISABLE=1 and NCCL_SHM_DISABLE=1 on one";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 20));

    constexpr int kIters = 8;
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    auto recs = waitForDrain(kIters);
    // The premise: without proxy ops there is no proxy thread to tell apart. Only
    // ranks that touch the network have them (a tree leaf may not), so count all.
    unsigned long long localProxyOps = recorder_.ProxyOpCount(), allProxyOps = 0;
    MPI_Allreduce(&localProxyOps, &allProxyOps, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_GT(allProxyOps, 0u) << "network AllReduce posted no proxy ops on any rank";
    KernelChStats s = checkBalanced(recs, "network AllReduce");
    EXPECT_EQ((size_t)kIters, s.tasks);
    freeBuffers();
}

// SHM is the other proxy-less transport. NCCL_P2P_DISABLE is read once per process,
// so the runner config sets it for this test alone.
TEST_F(ProfilerKernelChMPITest, ShmTransportIsTimed)
{
    RECORDER_REQUIRE(recorder_);
    const char* p2pOff = getenv("NCCL_P2P_DISABLE");
    if(!p2pOff || atoi(p2pOff) == 0) GTEST_SKIP() << "set NCCL_P2P_DISABLE=1 to force the SHM transport";
    if(!validateTestPrerequisites(2, kNoProcessLimit, kNoPowerOfTwoRequired, 1, kRequireSingleNode))
        GTEST_SKIP() << "needs at least 2 ranks on a single node";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 20));

    constexpr int kIters = 8;
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Without this the test passes just as well over P2P and proves nothing.
    int rings = 0, shmRings = 0;
    for(int c = 0; c < comm->nChannels; c++)
    {
        const ncclConnector& conn = comm->channels[c].peers[comm->channels[c].ring.next]->send[0];
        if(!conn.connected) continue;
        ++rings;
        if(conn.transportComm == &shmTransport.send) ++shmRings;
    }
    EXPECT_GT(rings, 0) << "no connected ring channels";
    EXPECT_EQ(rings, shmRings) << "NCCL_P2P_DISABLE=1 left " << rings - shmRings << " of " << rings
                               << " ring channels off the SHM transport";

    auto recs = waitForDrain(kIters);
    EXPECT_EQ(0u, recorder_.ProxyOpCount()) << "SHM AllReduce posted proxy ops";
    KernelChStats s = checkBalanced(recs, "SHM AllReduce");
    EXPECT_EQ((size_t)kIters, s.tasks);
    freeBuffers();
}

// Both halves of a send/recv pair advertise their own channel count and get that
// many KernelCh, reading the shared per-channel device slot.
TEST_F(ProfilerKernelChMPITest, SendRecvRingIsBalanced)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 18));
    const int rank = MPIEnvironment::world_rank, n = MPIEnvironment::world_size;

    constexpr int kIters = 8;
    for(int i = 0; i < kIters; i++)
    {
        EXPECT_EQ(ncclSuccess, ncclGroupStart());
        EXPECT_EQ(ncclSuccess, ncclSend(send_, count_, ncclFloat, (rank + 1) % n, comm, stream));
        EXPECT_EQ(ncclSuccess, ncclRecv(recv_, count_, ncclFloat, (rank + n - 1) % n, comm, stream));
        EXPECT_EQ(ncclSuccess, ncclGroupEnd());
    }
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    auto recs = waitForDrain(2 * kIters);
    KernelChStats s = checkBalanced(recs, "send/recv ring");
    EXPECT_EQ((size_t)(2 * kIters), s.tasks);
    freeBuffers();
}

// Graph replays re-run the host node that posts KernelCh work, so each replay is
// timed on its own. Before the move, ops were posted once at capture.
TEST_F(ProfilerKernelChMPITest, GraphReplaysAreEachTimed)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 20));

    constexpr int kPerGraph = 4, kReplays = 6;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    KCH_SKIP_IF_NEEDED(captureAllReduces(comm, stream, kPerGraph, count_, &graph, &exec));
    for(int i = 0; i < kReplays; i++) EXPECT_EQ(hipSuccess, hipGraphLaunch(exec, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    auto recs = waitForDrain(kPerGraph * kReplays);
    KernelChStats s = checkBalanced(recs, "graph replays");
    EXPECT_EQ((size_t)(kPerGraph * kReplays), s.tasks) << "expected one Coll per collective per replay";
    checkPerChannelOrder(recs, "graph replays");
    // Each replay is a new collective, and RAS and plugins tell them apart by seqNumber.
    std::vector<uint64_t> seqs;
    for(const auto& r : recs)
        if(r.type == ncclProfileColl) seqs.push_back(r.seqNumber);
    EXPECT_TRUE(std::adjacent_find(seqs.begin(), seqs.end(), std::greater_equal<uint64_t>()) == seqs.end())
        << "replayed collectives do not get increasing seqNumbers";

    EXPECT_EQ(hipSuccess, hipGraphExecDestroy(exec));
    EXPECT_EQ(hipSuccess, hipGraphDestroy(graph));
    freeBuffers();
}

// Eager plans and graph replays share one host workCounter per channel, so the
// host must post their work in the order the device runs it or timings land on
// the wrong collective. That is only promised with graph mixing support
// (graphUsageMode=2): without it, an eager collective issued while a graph launch
// is outstanding is unsupported. Holding the stream ahead of every replay delays
// the replay's host node past the eager call that follows, so a regression shows
// up on every run rather than by chance; the test checks that the hold did.
TEST_F(ProfilerKernelChMPITest, MixedEagerAndGraphPostInDeviceOrder)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.graphUsageMode = 2;
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createConfiguredCommWithRecorder(&config, &comm, &stream));
    // NCCL_GRAPH_MIXING_SUPPORT overrides the config, and 0 would run the unsupported mix.
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(comm->config.graphUsageMode != 2,
                                                "graphUsageMode is not 2 after init; NCCL_GRAPH_MIXING_SUPPORT "
                                                "in the environment overrides the config"));

    // Distinct sizes tell eager collectives and replayed ones apart in the record.
    constexpr size_t kEagerCount = 1 << 12, kGraphCount = 1 << 14;
    KCH_SKIP_IF_NEEDED(allocBuffers(kGraphCount));
    constexpr int kPerGraph = 2, kRounds = 8;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    KCH_SKIP_IF_NEEDED(captureAllReduces(comm, stream, kPerGraph, kGraphCount, &graph, &exec));

    std::atomic<int> holdsDone{0};
    auto holdStream = [](void* done) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        static_cast<std::atomic<int>*>(done)->fetch_add(1);
    };
    std::vector<size_t> expected;
    int heldBack = 0;  // rounds whose eager call returned while the replay was still held
    for(int i = 0; i < kRounds; i++)
    {
        EXPECT_EQ(hipSuccess, hipLaunchHostFunc(stream, holdStream, &holdsDone));
        EXPECT_EQ(hipSuccess, hipGraphLaunch(exec, stream));
        EXPECT_EQ(ncclSuccess, ncclAllReduce(send_, recv_, kEagerCount, ncclFloat, ncclSum, comm, stream));
        if(holdsDone.load() <= i) ++heldBack;
        expected.insert(expected.end(), kPerGraph, kGraphCount);
        expected.push_back(kEagerCount);
    }
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));
    // Otherwise the replay's host node ran first and the posting order below holds
    // whatever the core does.
    EXPECT_GT(heldBack, kRounds / 2) << "only " << heldBack << " of " << kRounds
                                     << " eager calls overtook the held replay";

    auto recs = waitForDrain(expected.size());
    KernelChStats s = checkBalanced(recs, "mixed eager/graph");
    EXPECT_EQ(expected.size(), s.tasks);
    checkPerChannelOrder(recs, "mixed eager/graph");

    std::vector<size_t> posted;
    for(const auto& r : recs)
        if(isTask(r)) posted.push_back(r.count);
    auto mismatch = std::mismatch(expected.begin(), expected.end(), posted.begin(), posted.end());
    EXPECT_TRUE(mismatch.first == expected.end() && mismatch.second == posted.end())
        << "host posted work out of stream order: collective #" << (mismatch.first - expected.begin())
        << " has count " << (mismatch.second == posted.end() ? 0 : *mismatch.second) << ", expected "
        << (mismatch.first == expected.end() ? 0 : *mismatch.first);

    EXPECT_EQ(hipSuccess, hipGraphExecDestroy(exec));
    EXPECT_EQ(hipSuccess, hipGraphDestroy(graph));
    freeBuffers();
}

// A burst of small collectives with no synchronization, well past the 64 slots
// the device keeps per channel. The core accepts that a thread that falls that
// far behind may time an op from a reused slot, so neither timeline order nor
// stop-after-start is guaranteed here; every op must still be delivered exactly
// once, with nothing left pending or stopped twice.
TEST_F(ProfilerKernelChMPITest, BurstPastSlotRingIsBalanced)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1024));

    constexpr int kIters = 512;
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    auto recs = waitForDrain(kIters);
    KernelChStats s = checkBalanced(recs, "burst", 1, /*slotReuse=*/true);
    EXPECT_EQ((size_t)kIters, s.tasks);
    freeBuffers();
}

// The thread is per communicator, but a split child with shareResources reuses
// its parent's; a child without it gets its own.
class ProfilerKernelChSplitMPITest : public ProfilerKernelChMPITest,
                                     public ::testing::WithParamInterface<int>
{};

TEST_P(ProfilerKernelChSplitMPITest, SplitThreadOwnership)
{
    const int share = GetParam();
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";

    // ncclCommSplit takes splitShare from the parent's config, not the child's.
    ncclConfig_t parentConfig = NCCL_CONFIG_INITIALIZER;
    parentConfig.splitShare = share;
    ncclComm_t parent = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createConfiguredCommWithRecorder(&parentConfig, &parent, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 18));

    ncclComm_t child = nullptr;
    bool splitFailed = ncclCommSplit(parent, 0, MPIEnvironment::world_rank, &child, nullptr) != ncclSuccess ||
                       child == nullptr;
    if(child) ownedComms_.push_back(child);
    KCH_SKIP_IF_NEEDED(agreeOn(splitFailed, "ncclCommSplit failed"));

    constexpr int kIters = 4;
    for(int i = 0; i < kIters; i++)
    {
        EXPECT_EQ(ncclSuccess, allReduce(parent, stream));
        EXPECT_EQ(ncclSuccess, allReduce(child, stream));
    }
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));
    auto recs = waitForDrain(2 * kIters);
    KernelChStats both = checkBalanced(recs, "parent and child", share ? 1 : 2);
    EXPECT_EQ((size_t)(2 * kIters), both.tasks);

    // Start, stop state and stop all count, so a communicator whose callbacks
    // land on the other one's thread shows up as two threads for it.
    std::map<uint64_t, std::set<long>> tidsByComm;
    for(const auto& r : recs)
    {
        if(r.type != ncclProfileKernelCh) continue;
        tidsByComm[r.commId].insert(r.startTid);
        if(r.stopTid) tidsByComm[r.commId].insert(r.stopTid);
        if(r.stateTid) tidsByComm[r.commId].insert(r.stateTid);
    }
    EXPECT_EQ(2u, tidsByComm.size()) << "expected KernelCh from parent and child";
    std::set<long> all;
    for(auto& [comm, tids] : tidsByComm)
    {
        EXPECT_EQ(1u, tids.size()) << "one communicator's KernelCh arrived on several threads";
        all.insert(tids.begin(), tids.end());
    }
    if(share)
        EXPECT_EQ(1u, all.size()) << "splitShare=1 child did not reuse its parent's profiler thread";
    else
        EXPECT_EQ(2u, all.size()) << "splitShare=0 child shares its parent's profiler thread";

    // The child's teardown must not take the parent's thread with it when shared.
    // The parent is still alive, so judge only the records made from here on
    // rather than resetting the recorder under it.
    EXPECT_EQ(ncclSuccess, destroyOwnedComm(child));
    const size_t before = snapshot().size();
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(parent, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));
    auto tail = recordsFrom(waitForDrain(2 * kIters + kIters), before);
    KernelChStats s = checkBalanced(tail, "parent after child destroyed");
    EXPECT_EQ((size_t)kIters, s.tasks);
    freeBuffers();
}

INSTANTIATE_TEST_SUITE_P(Share, ProfilerKernelChSplitMPITest, ::testing::Values(0, 1),
                         [](const ::testing::TestParamInfo<int>& i) {
                             return i.param ? std::string("Shared") : std::string("Separate");
                         });

// Aborting with work in flight must let the thread drain and exit: abort joins
// it, so a thread stuck waiting on counters that will never advance hangs abort.
// Since NCCL 2.32.6 the core stops the KernelCh of an op it drains because its
// kernel will never finish, without the KernelChStop state (there is no device
// timer to carry). So after the abort every started KernelCh is stopped exactly
// once, with or without a timer, and none gets a state after its stop. Abort is
// only supported on non-blocking communicators.
TEST_F(ProfilerKernelChMPITest, AbortWithWorkInFlightReturns)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = 0;
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createConfiguredCommWithRecorder(&config, &comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 22));

    // Shows the communicator is timed at all, which the abort itself cannot.
    EXPECT_EQ(ncclSuccess, settle(comm, allReduce(comm, stream)));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));
    KernelChStats warm = checkBalanced(waitForDrain(1), "before abort");
    EXPECT_EQ(1u, warm.tasks);

    for(int i = 0; i < 64; i++) EXPECT_EQ(ncclSuccess, settle(comm, allReduce(comm, stream)));
    // Otherwise only an idle teardown is exercised.
    EXPECT_EQ(hipErrorNotReady, hipStreamQuery(stream)) << "the work drained before ncclCommAbort was called";
    auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(ncclSuccess, ncclCommAbort(comm));
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    forgetOwnedComm(comm);  // aborted; TearDown must not destroy it again
    EXPECT_LT(secs, 60.0) << "ncclCommAbort took " << secs << " s with KernelCh work in flight";
    size_t unstopped = 0, stoppedWithoutTimer = 0;
    for(const auto& r : snapshot())
    {
        if(r.type != ncclProfileKernelCh) continue;
        EXPECT_LE(r.stopEvents, 1) << "KernelCh on channel " << r.channelId << " stopped " << r.stopEvents
                                   << " times around abort";
        EXPECT_LE(r.stopStates, 1) << "KernelCh on channel " << r.channelId << " got " << r.stopStates
                                   << " stop states around abort";
        if(r.stopEvents == 0) ++unstopped;
        else if(r.stopStates == 0) ++stoppedWithoutTimer;
    }
    // The recorder counts a timed event stopped without its stop state as an anomaly. Only the drained
    // KernelCh may account for any here: a double stop, a state after the stop, or a KernelPhase stopped
    // without its state still shows up as a difference.
    EXPECT_EQ((uint64_t)stoppedWithoutTimer, recorder_.Anomalies()) << "recorder saw unbalanced calls around abort";
    EXPECT_EQ(0u, unstopped) << "abort left " << unstopped << " started KernelCh events unstopped";
    RecordProperty("DrainedKernelChAfterAbort", (int)stoppedWithoutTimer);
    (void)hipStreamSynchronize(stream);
    freeBuffers();
}

// KernelCh timers are raw device ticks. On AMD that is wall_clock64(), whose rate
// the runtime reports. Converted at that rate, the KernelCh span must fit inside
// a pair of stream events bracketing the same work, and fill most of it, so a
// wrong unit fails in either direction.
TEST_F(ProfilerKernelChMPITest, TimersAreWallClockTicks)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(allocBuffers(1 << 22));

    int dev = 0, rateKHz = 0;
    hipEvent_t begin = nullptr, end = nullptr;
    bool setupFailed = hipGetDevice(&dev) != hipSuccess ||
                       hipDeviceGetAttribute(&rateKHz, hipDeviceAttributeWallClockRate, dev) != hipSuccess ||
                       rateKHz <= 0 || hipEventCreate(&begin) != hipSuccess || hipEventCreate(&end) != hipSuccess;
    std::string setupReason = agreeOn(setupFailed, "wall-clock rate query or event creation failed");
    if(!setupReason.empty())
    {
        if(begin) (void)hipEventDestroy(begin);
        if(end) (void)hipEventDestroy(end);
        GTEST_SKIP() << setupReason;
    }
    const double nsPerTick = 1e6 / rateKHz;
    // Connection setup on first use would otherwise sit inside the bracket with
    // the device idle.
    EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));
    const size_t before = waitForDrain(1).size();
    constexpr int kIters = 8;
    EXPECT_EQ(hipSuccess, hipEventRecord(begin, stream));
    for(int i = 0; i < kIters; i++) EXPECT_EQ(ncclSuccess, allReduce(comm, stream));
    EXPECT_EQ(hipSuccess, hipEventRecord(end, stream));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));
    float eventMs = 0;
    EXPECT_EQ(hipSuccess, hipEventElapsedTime(&eventMs, begin, end));
    const double eventNs = eventMs * 1e6;
    (void)hipEventDestroy(begin);
    (void)hipEventDestroy(end);

    auto recs = recordsFrom(waitForDrain(1 + kIters), before);
    KernelChStats s = checkBalanced(recs, "timer units");
    EXPECT_EQ((size_t)kIters, s.tasks);
    uint64_t lo = UINT64_MAX, hi = 0;
    for(const auto& r : recs)
    {
        if(r.type != ncclProfileKernelCh) continue;
        lo = std::min(lo, r.startTimer);
        hi = std::max(hi, r.stopTimer);
    }
    ASSERT_GT(hi, lo);
    // Event timestamps and wall_clock64() are separate clocks, hence the slack.
    const double spanNs = (double)(hi - lo) * nsPerTick;
    EXPECT_LE(spanNs, eventNs * 1.05 + 20e3) << "KernelCh span " << spanNs << " ns at " << rateKHz
                                             << " kHz exceeds the " << eventNs << " ns between stream events";
    EXPECT_GE(spanNs, eventNs * 0.5) << "KernelCh span " << spanNs << " ns at " << rateKHz
                                     << " kHz covers under half of the " << eventNs << " ns between stream events";
    freeBuffers();
}

// One row of SymmetricKernelPhasesTileKernelCh: a collective over symmetric
// windows, and the symmetric kernel it must take.
struct SymPhaseCase {
    std::string name;      // test name suffix
    ncclFunc_t func;       // ncclFuncAllReduce, ncclFuncAllGather or ncclFuncReduceScatter
    ncclDataType_t type;
    ncclRedOp_t op;        // AllReduce and ReduceScatter; AllGather ignores it
    size_t bytesPerRank;   // AllReduce: the whole buffer; AllGather and ReduceScatter: one rank's slice
    std::string kernel;    // expected symmetric kernel, e.g. "AllGather_LL"
};

class ProfilerKernelChSymMPITest : public ProfilerKernelChMPITest,
                                   public ::testing::WithParamInterface<SymPhaseCase>
{};

// KernelPhase events split a KernelCh into the kernel's barrier phases and come
// from the same profiler thread, just before their parent stops. Only the
// symmetric kernels stamp phase boundaries, so this needs symmetric support and
// both buffers in symmetric windows. The kernel takes the outer boundaries from
// the KernelCh start and stop stamps, so the phases must tile their parent's span.
//
// On one gfx950 node of 8 ranks, where the row sizes were chosen, each row pins
// its kernel through the profiler's Coll event (func "AllGather", algo "LL" for
// AllGather_LL), so a row that falls back to another kernel fails instead of
// testing nothing new. Elsewhere any symmetric kernel passes. AllGather rows
// also check the gathered data.
// The rows reach the profiler build of each kernel, which only runs with a
// profiler plugin that asks for KernelCh events.
TEST_P(ProfilerKernelChSymMPITest, SymmetricKernelPhasesTileKernelCh)
{
    const SymPhaseCase& c = GetParam();
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(2)) GTEST_SKIP() << "needs at least 2 ranks";

    // The recorder reads its mask when the communicator initializes it.
    const int mask = ncclProfileGroup | ncclProfileColl | ncclProfileP2p | ncclProfileKernelCh | ncclProfileProxyOp |
                     ncclProfileKernelPhase;
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    std::string reason;
    {
        MPIHelpers::MpiEnvGuard maskGuard("RCCL_TEST_KCH_EVENT_MASK", std::to_string(mask).c_str());
        reason = createCommWithRecorder(&comm, &stream);
    }
    KCH_SKIP_IF_NEEDED(reason);

    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    KCH_SKIP_IF_NEEDED(agreeOn(ncclCommQueryProperties(comm, &props) != ncclSuccess,
                               "ncclCommQueryProperties failed"));
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(!props.deviceApiSupport,
                                                "communicator has no symmetric support (needs cuMem and "
                                                "all-P2P peers)"));

    const int rank = MPIEnvironment::world_rank;
    const int nRanks = MPIEnvironment::world_size;
    const bool allGather = c.func == ncclFuncAllGather;
    const bool reduceScatter = c.func == ncclFuncReduceScatter;
    const size_t count = c.bytesPerRank / ncclTypeSize(c.type);
    const size_t sendBytes = reduceScatter ? c.bytesPerRank * nRanks : c.bytesPerRank;
    const size_t recvBytes = allGather ? c.bytesPerRank * nRanks : c.bytesPerRank;
    KCH_SKIP_IF_NEEDED(allocSymmetricBuffers(comm, sendBytes, recvBytes));

    // AllGather moves bytes whatever the type, so each 32-bit word of a slice
    // carries its rank and word index (bytesPerRank / 4 fits in 24 bits), and a
    // pack stored at the wrong peer or offset fails. The reductions keep the zero
    // input.
    const size_t wordsPerRank = c.bytesPerRank / sizeof(uint32_t);
    auto patternWord = [](int r, size_t w) { return ((uint32_t)r << 24) | (uint32_t)(w & 0xffffff); };
    if(allGather)
    {
        std::vector<uint32_t> in(wordsPerRank);
        for(size_t w = 0; w < in.size(); w++) in[w] = patternWord(rank, w);
        KCH_SKIP_IF_NEEDED(agreeOn(hipMemcpy(symSend_, in.data(), c.bytesPerRank, hipMemcpyHostToDevice) != hipSuccess,
                                   "filling the send buffer failed"));
    }

    constexpr int kIters = 8;
    for(int i = 0; i < kIters; i++)
    {
        ncclResult_t res =
            allGather       ? ncclAllGather(symSend_, symRecv_, count, c.type, comm, stream)
            : reduceScatter ? ncclReduceScatter(symSend_, symRecv_, count, c.type, c.op, comm, stream)
                            : ncclAllReduce(symSend_, symRecv_, count, c.type, c.op, comm, stream);
        EXPECT_EQ(ncclSuccess, res);
    }
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream));

    if(allGather)
    {
        // No early return on a failed read: every rank must reach the collective
        // skip vote below.
        std::vector<uint32_t> out(wordsPerRank * nRanks);
        const bool readOk = hipMemcpy(out.data(), symRecv_, recvBytes, hipMemcpyDeviceToHost) == hipSuccess;
        EXPECT_TRUE(readOk) << "reading back the AllGather output failed";
        size_t bad = 0, firstBad = 0;
        for(size_t w = 0; readOk && w < out.size(); w++)
        {
            if(out[w] == patternWord((int)(w / wordsPerRank), w % wordsPerRank)) continue;
            if(bad++ == 0) firstBad = w;
        }
        EXPECT_EQ(0u, bad) << bad << " wrong words in " << c.name << ", first at word " << firstBad
                           << " (slice of rank " << firstBad / wordsPerRank << ")";
    }

    hipDeviceProp_t prop{};
    int dev = 0;
    const bool pinned = hipGetDevice(&dev) == hipSuccess &&
                        hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                        std::string(prop.gcnArchName).rfind("gfx950", 0) == 0 && nRanks == 8;

    auto recs = waitForDrain(kIters);
    const char* funcName = allGather ? "AllGather" : reduceScatter ? "ReduceScatter" : "AllReduce";
    size_t symColls = 0;
    for(const auto& r : recs)
    {
        if(r.type != ncclProfileColl || !r.isSymColl) continue;
        ++symColls;
    }
    const std::string noSymk = std::string(funcName) + " over symmetric windows did not take a symmetric kernel";
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(symColls == 0 && !pinned, noSymk.c_str()));
    EXPECT_EQ((size_t)kIters, symColls) << "only " << symColls << " of " << kIters << " " << funcName
                                        << " calls took a symmetric kernel";
    KernelChStats s = checkBalanced(recs, c.name.c_str());
    EXPECT_EQ((size_t)kIters, s.tasks);

    checkSymmetricPhases(recs, s, c.name.c_str(), pinned ? c.kernel.c_str() : nullptr);
    freeSymmetricBuffers();
}


void ProfilerKernelChMPITest::checkSymmetricPhases(
    const std::vector<RcclKchRecord>& recs, const KernelChStats& stats,
    const char* caseName, const char* expectedKernel)
{
    SCOPED_TRACE(caseName);
    std::map<int64_t, std::vector<const RcclKchRecord*>> phasesOf;  // KernelCh index -> its phases
    for(size_t i = 0; i < recs.size(); i++)
        if(recs[i].type == ncclProfileKernelCh) phasesOf[(int64_t)i];
    size_t phases = 0;
    for(const auto& r : recs)
    {
        if(expectedKernel && r.type == ncclProfileColl && r.isSymColl)
        {
            EXPECT_EQ(std::string(expectedKernel), std::string(r.func) + "_" + r.algo)
                << "took another symmetric kernel";
        }
        if(r.type != ncclProfileKernelPhase) continue;
        ++phases;
        EXPECT_EQ(1, r.stopEvents) << "KernelPhase " << r.phaseId << " stopped " << r.stopEvents << " times";
        EXPECT_EQ(1, r.stopStates) << "KernelPhase " << r.phaseId << " got " << r.stopStates << " stop states";
        EXPECT_GT(r.stopTimer, r.startTimer) << "KernelPhase " << r.phaseId << " has no duration";
        for(long tid : {r.startTid, r.stopTid, r.stateTid})
            EXPECT_EQ(1u, stats.kernelChTids.count(tid)) << "KernelPhase " << r.phaseId
                                                     << " delivered off the profiler thread";
        bool underKernelCh = r.parentIndex >= 0 && recs[r.parentIndex].type == ncclProfileKernelCh;
        EXPECT_TRUE(underKernelCh) << "KernelPhase " << r.phaseId << " has no KernelCh parent";
        if(!underKernelCh) continue;
        EXPECT_EQ(recs[r.parentIndex].channelId, r.channelId) << "KernelPhase on another channel than its KernelCh";
        phasesOf[r.parentIndex].push_back(&r);
    }
    EXPECT_GT(phases, 0u) << "no KernelPhase events recorded for the symmetric collective";

    for(auto& [chIdx, list] : phasesOf)
    {
        const RcclKchRecord& ch = recs[chIdx];
        EXPECT_FALSE(list.empty()) << "KernelCh on channel " << ch.channelId << " got no KernelPhase children";
        if(list.empty()) continue;
        std::sort(list.begin(), list.end(),
                  [](const RcclKchRecord* a, const RcclKchRecord* b) { return a->phaseId < b->phaseId; });
        EXPECT_EQ(ch.startTimer, list.front()->startTimer)
            << "first KernelPhase on channel " << ch.channelId << " does not start with its KernelCh";
        EXPECT_EQ(ch.stopTimer, list.back()->stopTimer)
            << "last KernelPhase on channel " << ch.channelId << " does not stop with its KernelCh";
        for(size_t i = 1; i < list.size(); i++)
        {
            EXPECT_LT(list[i - 1]->phaseId, list[i]->phaseId)
                << "two KernelPhase children with phase " << list[i]->phaseId << " on channel " << ch.channelId;
            EXPECT_EQ(list[i - 1]->stopTimer, list[i]->startTimer)
                << "KernelPhase " << list[i]->phaseId << " on channel " << ch.channelId
                << " does not start where phase " << list[i - 1]->phaseId << " stopped";
        }
    }
}

void ProfilerKernelChMPITest::runGinCollectivePhases(bool reduceScatter)
{
    RECORDER_REQUIRE(recorder_);
    if(!validateTestPrerequisites(4, 8, /*require_power_of_two=*/false, /*min_nodes=*/2))
        GTEST_SKIP() << "Requires at least four ranks on two or more nodes";

    const char* kernel = reduceScatter ? "ReduceScatter_RailA2A_LsaLD" : "AllGather_RailRing_LsaST";
    MPIHelpers::MpiEnvGuard kernelGuard("NCCL_SYM_KERNEL", kernel);
    const int mask = ncclProfileGroup | ncclProfileColl | ncclProfileKernelCh | ncclProfileKernelPhase;
    MPIHelpers::MpiEnvGuard maskGuard("RCCL_TEST_KCH_EVENT_MASK", std::to_string(mask).c_str());
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    KCH_SKIP_IF_NEEDED(createCommWithRecorder(&comm, &stream));
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(
        comm->globalGinSupport == NCCL_GIN_CONNECTION_NONE || comm->localRanks < 2 ||
            comm->localRanks * comm->nNodes != comm->nRanks,
        "Requires GIN and a uniform placement with at least two ranks per node"));
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommQueryProperties(comm, &props));
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(!props.deviceApiSupport,
                                                "Requires symmetric device API support"));

    int rank = 0, nRanks = 0;
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(comm, &rank));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(comm, &nRanks));
    constexpr size_t kCount = 4099;
    constexpr int kCalls = 3;
    const auto windowReason = reduceScatter
        ? RCCLTestGuards::ginReduceScatterWindowSkipReason(
              comm->archName, rcclParamSymKMinBytes(), rcclParamSymKMaxBytes(), kCount * nRanks * sizeof(float))
        : RCCLTestGuards::ginAllGatherWindowSkipReason(
        comm->archName, rcclParamSymKMinBytes(), rcclParamSymKMaxBytes(),
        kCount * nRanks * sizeof(float), comm->spansTrays);
    KCH_SKIP_IF_NEEDED(mpiCoordinatedSkipReason(!windowReason.empty(), windowReason.c_str()));
    const size_t sendCount = reduceScatter ? kCount * nRanks : kCount;
    const size_t recvCount = reduceScatter ? kCount : kCount * nRanks;
    KCH_SKIP_IF_NEEDED(allocSymmetricBuffers(comm, sendCount * sizeof(float), recvCount * sizeof(float)));
    std::vector<float> send(sendCount), recv(recvCount);
    auto pattern = [](int source, int call, size_t i) {
        return static_cast<float>(source * 4 + call + i % 17);
    };
    int algorithm = -1, protocol = -1, channels = 0;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm,
        reduceScatter ? ncclFuncReduceScatter : ncclFuncAllGather, kCount, ncclFloat32, ncclSum,
        symSend_, symRecv_, /*graphCapturing=*/0, &algorithm, &protocol, &channels));
    ASSERT_MPI_EQ(static_cast<int>(RCCL_SYMMETRIC), algorithm);

    for(int call = 0; call < kCalls; ++call)
    {
        SCOPED_TRACE("call " + std::to_string(call));
        for(size_t i = 0; i < sendCount; ++i) send[i] = pattern(rank, call, i);
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(symSend_, send.data(), sendCount * sizeof(float), hipMemcpyHostToDevice));
        ASSERT_MPI_EQ(hipSuccess, hipMemsetAsync(symRecv_, 0xff, recvCount * sizeof(float), stream));
        // Finish the fill before the barrier lets peers write into this buffer.
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);
        const ncclResult_t result = reduceScatter
            ? ncclReduceScatter(symSend_, symRecv_, kCount, ncclFloat32, ncclSum, comm, stream)
            : ncclAllGather(symSend_, symRecv_, kCount, ncclFloat32, comm, stream);
        ASSERT_MPI_EQ(ncclSuccess, result);
        ASSERT_MPI_EQ(hipSuccess, hipGetLastError());
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy(recv.data(), symRecv_, recvCount * sizeof(float), hipMemcpyDeviceToHost));
        size_t firstBad = recvCount;
        for(size_t i = 0; i < recvCount; ++i)
        {
            float expected = 0;
            if(reduceScatter)
            {
                for(int source = 0; source < nRanks; ++source)
                    expected += pattern(source, call, rank * kCount + i);
            }
            else
            {
                expected = pattern(i / kCount, call, i % kCount);
            }
            if(recv[i] != expected) { firstBad = i; break; }
        }
        ASSERT_MPI_EQ(recvCount, firstBad);
    }

    const auto recs = waitForDrain(kCalls);
    const KernelChStats stats = checkBalanced(recs, kernel);
    EXPECT_EQ(static_cast<size_t>(kCalls), stats.tasks);
    size_t symmetricCalls = 0;
    for(const auto& record : recs)
        if(record.type == ncclProfileColl && record.isSymColl) ++symmetricCalls;
    EXPECT_EQ(static_cast<size_t>(kCalls), symmetricCalls);
    checkSymmetricPhases(recs, stats, reduceScatter ? "GinReduceScatterPhases" : "GinAllGatherPhases", kernel);
    freeSymmetricBuffers();
}

TEST_F(ProfilerKernelChMPITest, GinAllGatherPhases)
{
    runGinCollectivePhases(/*reduceScatter=*/false);
}

TEST_F(ProfilerKernelChMPITest, GinReduceScatterPhases)
{
    runGinCollectivePhases(/*reduceScatter=*/true);
}

// Every row is one type from kSymPhaseTypes at one size. AllReduce: an LL size
// (16 KiB, AllReduce_AGxLL_R) and a deep-loop size (4 MiB, AllReduce_RSxLD_AGxST).
// AllGather: 4 KiB per rank (AllGather_LL) and 1 MiB per rank (AllGather_ST,
// 8 MiB on the bus at 8 ranks, past the gfx950 LL/ST switch at 1 MB).
// ReduceScatter, sum and avg: 4 KiB per rank (ReduceScatter_LL) and 16 MiB per
// rank (ReduceScatter_LD). The kernels are the ones one gfx950 node of 8 ranks
// picks. Row names are listed in the runner configs, so keep them stable.
std::vector<SymPhaseCase> symPhaseCases()
{
    struct Type {
        const char* name;
        ncclDataType_t type;
    };
    static const Type kSymPhaseTypes[] = {{"bf16", ncclBfloat16},
                                          {"f16", ncclFloat16},
                                          {"f32", ncclFloat32},
                                          {"f8e4m3", ncclFloat8e4m3},
                                          {"f8e5m2", ncclFloat8e5m2}};
    struct Size {
        const char* tag;  // name suffix
        size_t bytesPerRank;
        const char* algo;  // kernel suffix
    };
    static const Size kAllReduce[] = {{"AGxLL_R", 16 << 10, "AGxLL_R"}, {"RSxLD_AGxST", 4 << 20, "RSxLD_AGxST"}};
    static const Size kAllGather[] = {{"LL", 4 << 10, "LL"}, {"ST", 1 << 20, "ST"}};
    static const Size kReduceScatter[] = {{"LL", 4 << 10, "LL"}, {"LD", 16 << 20, "LD"}};
    static const std::pair<const char*, ncclRedOp_t> kReduceScatterOps[] = {{"sum", ncclSum}, {"avg", ncclAvg}};

    std::vector<SymPhaseCase> rows;
    for(const Size& z : kAllReduce)
        for(const Type& t : kSymPhaseTypes)
            rows.push_back({std::string("AllReduce_") + t.name + "_" + z.tag, ncclFuncAllReduce, t.type, ncclSum,
                            z.bytesPerRank, std::string("AllReduce_") + z.algo});
    for(const Size& z : kAllGather)
        for(const Type& t : kSymPhaseTypes)
            rows.push_back({std::string("AllGather_") + t.name + "_" + z.tag, ncclFuncAllGather, t.type, ncclSum,
                            z.bytesPerRank, std::string("AllGather_") + z.algo});
    for(const Size& z : kReduceScatter)
        for(const auto& [opName, op] : kReduceScatterOps)
            for(const Type& t : kSymPhaseTypes)
                rows.push_back({std::string("ReduceScatter_") + t.name + "_" + opName + "_" + z.tag,
                                ncclFuncReduceScatter, t.type, op, z.bytesPerRank,
                                std::string("ReduceScatter_") + z.algo});
    return rows;
}

INSTANTIATE_TEST_SUITE_P(Sym, ProfilerKernelChSymMPITest, ::testing::ValuesIn(symPhaseCases()),
                         [](const ::testing::TestParamInfo<SymPhaseCase>& i) { return i.param.name; });

#endif  // MPI_TESTS_ENABLED
