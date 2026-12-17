/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RMA_MPI_TEST_BASE_HPP
#define RMA_MPI_TEST_BASE_HPP

#ifdef MPI_TESTS_ENABLED
#ifdef RCCL_HAS_RMA_IB_PROXY

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <mpi.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "rccl/rccl.h"

#include "nccl_net.h"
#include "nccl_rma.h"

// The 2.30.7 sync split the old combined GIN v13 plugin into device-initiated
// GIN v14 and host-initiated RMA v14. The host-side one-sided data path
// (iput/iget/iputSignal/iflush/test) that these tests exercise now lives on the
// internal RMA IB proxy plugin (declared in src/include/rma.h).
extern ncclRma_t ncclRmaIbProxy;
extern ncclRma_t IbCastRmaIbProxy;
extern ncclRma_t IbMsegRmaIbProxy;

// The RMA proxy has no makeVDevice of its own and reads the table these populate.
extern ncclNet_t ncclNetIb;
extern ncclNet_t netIbCast;
extern ncclNet_t ncclNetIbMseg;
extern int64_t ncclParamMultiSegmentRegister();

namespace RCCLRmaTests
{

using ::MPITestConstants::kMinProcessesForMPI;
using ::MPITestConstants::kNoProcessLimit;
using ::MPITestConstants::kNoPowerOfTwoRequired;
using ::MPITestConstants::kNoNodeLimit;

inline ncclRma_t* GetRmaPlugin()
{
    const char* envNet = std::getenv("NCCL_NET");
    if (envNet == nullptr) return nullptr;

    if (strcasecmp(envNet, "IB-CAST") == 0) return &IbCastRmaIbProxy;
    if (strcasecmp(envNet, "IB-MSEG") == 0) return &IbMsegRmaIbProxy;
    // NCCL_MULTI_SEGMENT_REGISTER=1 serves IB with IB-MSEG, as src/plugin/rma.cc does.
    if (strcasecmp(envNet, "IB") == 0)
        return ncclParamMultiSegmentRegister() ? &IbMsegRmaIbProxy : &ncclRmaIbProxy;

    return nullptr;
}

/** Block size ROCr's fragment allocator sub-allocates small hipMalloc requests from (2 MiB if unknown). */
inline size_t RocrFragmentBlockGranule()
{
    constexpr size_t kFallbackGranule = 2ull * 1024 * 1024;

    void* probe = nullptr;
    if(hipMalloc(&probe, 1) != hipSuccess || probe == nullptr)
    {
        return kFallbackGranule;
    }

    hsa_amd_pointer_info_t info{};
    info.size = sizeof(info);
    hsa_status_t status = hsa_amd_pointer_info(probe, &info, nullptr, nullptr, nullptr);
    (void)hipFree(probe);
    if(status != HSA_STATUS_SUCCESS)
    {
        return kFallbackGranule;
    }

    size_t granule = 0;
    auto onPool = [](hsa_amd_memory_pool_t pool, void* data) -> hsa_status_t {
        size_t* out = static_cast<size_t*>(data);
        hsa_amd_segment_t segment{};
        if(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) != HSA_STATUS_SUCCESS ||
           segment != HSA_AMD_SEGMENT_GLOBAL)
        {
            return HSA_STATUS_SUCCESS;
        }
        uint32_t flags = 0;
        if(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS ||
           !(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED))
        {
            return HSA_STATUS_SUCCESS;
        }
        size_t rec = 0;
        if(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE, &rec) ==
           HSA_STATUS_SUCCESS && rec > 0)
        {
            *out = rec;
            return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
    };
    (void)hsa_amd_agent_iterate_memory_pools(info.agentOwner, onPool, &granule);

    return granule > 0 ? granule : kFallbackGranule;
}

class RmaMPITestBase : public MPITestBase
{
protected:
    int defaultDevice_  = 0;

    // Polling
    static constexpr int kDefaultPollTimeoutMs = 5000;
    static constexpr int kPollSleepUs          = 100;
    // How long Barrier keeps running rmaProgress after every rank has arrived.
    static constexpr int kBarrierDrainUs       = 1000;

    // Plugin handle table under test (resolved in SetUp from env var).
    ncclRma_t* rma_ = nullptr;

    // Plugin / connection state (populated by SetUpFixture).
    void* pluginCtx_  = nullptr;
    void* listenComm_ = nullptr;
    void* collComm_   = nullptr;
    void* rmaCtx_     = nullptr;

    int nDevices_  = 0;
    int worldRank_ = -1;
    int worldSize_ = 0;

    // MRs registered through RegMr released via deregMrSym in TearDown
    std::vector<void*> registeredMhandles_;

    // Device buffers allocated through AllocBuf released via hipFree in TearDown
    std::vector<void*> allocatedDeviceBuffers_;

    virtual int  GetNumContexts() const { return 1; }
    virtual bool UseDmaBuf()     const { return false; }

    // Device to connect over, or negative to skip with skipReason_. Runs after
    // rma_->devices(), so an override may inspect nDevices_ and build vNICs.
    virtual int SelectDevice() { return 0; }

    // Called before a skip for a missing RMA backend or device; an override may turn it into a failure.
    virtual void OnMissingRmaPrereq(const char* /*what*/) {}

    std::string skipReason_;

    // Bail out on every rank at once: a lone return strands the peers in the next
    // barrier, replacing the real failure with a hang.
    bool AnyRankFailed(bool localFailure) { return mpiAnyRank(localFailure); }

    void SetUp() override
    {
        MPITestBase::SetUp();
        rma_ = GetRmaPlugin();
        if (rma_ == nullptr)
        {
            // GetRmaPlugin() returned null -> NCCL_NET selects a transport
            // with no RMA backend ported to this RCCL build (or is unset).
            static bool warned = false;
            if (!warned)
            {
                const char* envNet = std::getenv("NCCL_NET");
                std::fprintf(stderr,
                             "[RmaMPITest] WARN: NCCL_NET=%s has no RMA "
                             "backend in this RCCL build. Currently only "
                             "NCCL_NET=ib / ib-cast is supported. Skipping all "
                             "RMA tests.\n",
                             envNet ? envNet : "<unset>");
                warned = true;
            }
            OnMissingRmaPrereq("no RMA backend for the current NCCL_NET");
            GTEST_SKIP() << "No RMA backend available for current NCCL_NET";
            return;
        }
    }

    // main_mpi.cpp silences gtest output on non-zero ranks, so re-raise their failures
    // on rank 0 at the file and line where they failed.
    void ForwardPeerFailures()
    {
        constexpr int kTagCount = 9640;
        constexpr int kTagLen   = 9641;
        constexpr int kTagMsg   = 9642;

        // Each failed part travels as three NUL-terminated fields: file, line, summary.
        if(worldRank_ != 0)
        {
            int         nFailed = 0;
            std::string msg;
            const auto* r = ::testing::UnitTest::GetInstance()->current_test_info()->result();
            for(int i = 0; i < r->total_part_count(); ++i)
            {
                const auto& p = r->GetTestPartResult(i);
                if(!p.failed()) continue;
                ++nFailed;
                msg += p.file_name() ? p.file_name() : "unknown";
                msg += '\0';
                msg += std::to_string(p.line_number());
                msg += '\0';
                msg += p.summary() ? p.summary() : "";
                msg += '\0';
            }
            int len = static_cast<int>(msg.size());
            MPI_Send(&nFailed, 1, MPI_INT, 0, kTagCount, MPI_COMM_WORLD);
            MPI_Send(&len, 1, MPI_INT, 0, kTagLen, MPI_COMM_WORLD);
            if(len > 0) MPI_Send(msg.data(), len, MPI_CHAR, 0, kTagMsg, MPI_COMM_WORLD);
            return;
        }

        // Same timeout as MPIEnvironment::TearDown, which a peer stuck in the test body
        // would otherwise keep rank 0 from ever reaching.
        int timeoutSec = 60;
        if(const char* env = std::getenv("RCCL_TEST_TEARDOWN_TIMEOUT_SEC"))
        {
            int v = std::atoi(env);
            if(v > 0) timeoutSec = v;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutSec);

        for(int peer = 1; peer < worldSize_; ++peer)
        {
            int arrived = 0;
            MPI_Iprobe(peer, kTagCount, MPI_COMM_WORLD, &arrived, MPI_STATUS_IGNORE);
            while(!arrived)
            {
                if(std::chrono::steady_clock::now() > deadline)
                {
                    ADD_FAILURE() << "rank " << peer << " did not reach TearDown within "
                                  << timeoutSec << " s (ranks out of sync), forcing abort";
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                MPI_Iprobe(peer, kTagCount, MPI_COMM_WORLD, &arrived, MPI_STATUS_IGNORE);
            }

            int nFailed = 0, len = 0;
            MPI_Recv(&nFailed, 1, MPI_INT, peer, kTagCount, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&len, 1, MPI_INT, peer, kTagLen, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if(len <= 0) continue;

            std::string msg(len, '\0');
            MPI_Recv(msg.data(), len, MPI_CHAR, peer, kTagMsg, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            size_t pos = 0;
            auto   nextField = [&msg, &pos]() {
                const size_t end = msg.find('\0', pos);
                std::string  field = msg.substr(pos, end - pos);
                pos = (end == std::string::npos) ? msg.size() : end + 1;
                return field;
            };
            for(int i = 0; i < nFailed && pos < msg.size(); ++i)
            {
                const std::string file    = nextField();
                const int         line    = std::atoi(nextField().c_str());
                const std::string summary = nextField();
                ADD_FAILURE_AT(file.c_str(), line) << "[rank " << peer << "] " << summary;
            }
        }
    }

    void TearDown() override
    {
        // Every rank must reach TearDown for the same test; otherwise rank 0 aborts the job
        // after RCCL_TEST_TEARDOWN_TIMEOUT_SEC. worldSize_ stays 0 until SetUpFixture
        // passes its world-size checks.
        if(worldSize_ > 1) ForwardPeerFailures();

        if(rma_ != nullptr)
        {
            if(collComm_ != nullptr && rma_->deregMrSym)
            {
                for(void* mh : registeredMhandles_)
                {
                    if(mh != nullptr) (void)rma_->deregMrSym(collComm_, mh);
                }
            }
            registeredMhandles_.clear();
        }

        for(void* p : allocatedDeviceBuffers_)
        {
            RCCLTestGuards::hipFreeWrapper(p);   // null-safe + warns on hipFree errors
        }
        allocatedDeviceBuffers_.clear();

        if(rma_ != nullptr)
        {
            if(rmaCtx_ != nullptr && rma_->destroyContext) {
                (void)rma_->destroyContext(rmaCtx_);
            }
            if(collComm_ != nullptr && rma_->closeColl) {
                (void)rma_->closeColl(collComm_);
            }
            if(listenComm_ != nullptr && rma_->closeListen) {
                (void)rma_->closeListen(listenComm_);
            }
            if(pluginCtx_ != nullptr && rma_->finalize) {
                (void)rma_->finalize(pluginCtx_);
            }
        }
        rmaCtx_ = nullptr;
        collComm_ = nullptr;
        pluginCtx_ = nullptr;
        listenComm_ = nullptr;

        MPITestBase::TearDown();
    }

    bool SetUpFixture(int minProcesses = kMinProcessesForMPI,
                      int maxProcesses = kNoProcessLimit,
                      int minNodes = 1,
                      int maxNodes = kNoNodeLimit)
    {
        // SetUp() already recorded the skip + warning when NCCL_NET wasn't
        // ib / ib-cast. Short-circuit so the per-test body doesn't proceed to
        // dereference rma_->init() etc.
        if (rma_ == nullptr) return false;

        if(!validateTestPrerequisites(minProcesses, maxProcesses,
                                      kNoPowerOfTwoRequired,
                                      minNodes, maxNodes))
        {
            return false;
        }

        // GPU is a hard prerequisite — all buffers are device-allocated.
        int nGpus = 0;
        if(hipGetDeviceCount(&nGpus) != hipSuccess || nGpus <= 0)
        {
            ADD_FAILURE() << "No HIP devices visible; RMA tests require GPU";
            return false;
        }

        worldRank_ = MPIEnvironment::world_rank;
        worldSize_ = MPIEnvironment::world_size;

        // 1. init
        ncclResult_t r = rma_->init(&pluginCtx_, /*commId=*/0, nullptr);
        if(r != ncclSuccess)
        {
            ADD_FAILURE() << "rma->init failed: " << r;
            return false;
        }

        // 2. devices — skip if no IB hardware
        r = rma_->devices(&nDevices_);
        if(r != ncclSuccess)
        {
            ADD_FAILURE() << "rma->devices failed: " << r;
            return false;
        }
        if(nDevices_ <= 0)
        {
            OnMissingRmaPrereq("no IB RMA-capable devices on this host");
            // See comment above on the bool-vs-void GTEST_SKIP wrapping.
            [&]() { GTEST_SKIP() << "No IB RMA-capable devices on this host"; }();
            return false;
        }

        // 3. pick the device to connect over. Reduced so a host that cannot satisfy
        // the request does not skip alone and strand its peers in the allgather.
        int selected = SelectDevice();
        if(AnyRankFailed(selected < 0))
        {
            OnMissingRmaPrereq("the requested RMA device is unavailable on a rank");
            // See comment above on the bool-vs-void GTEST_SKIP wrapping.
            [&]() {
                GTEST_SKIP() << (skipReason_.empty() ? "Requested RMA device unavailable on a peer"
                                                     : skipReason_);
            }();
            return false;
        }
        defaultDevice_ = selected;

        // 4. listen — produce this rank's listen handle
        std::vector<char> localHandle(NCCL_NET_HANDLE_MAXSIZE, 0);
        r = rma_->listen(pluginCtx_, defaultDevice_,
                         localHandle.data(), &listenComm_);
        if(r != ncclSuccess)
        {
            ADD_FAILURE() << "rma->listen failed: " << r;
            return false;
        }

        // 5. allgather all listen handles
        std::vector<char> allHandles(NCCL_NET_HANDLE_MAXSIZE * worldSize_, 0);
        int mpiRet = MPI_Allgather(localHandle.data(), NCCL_NET_HANDLE_MAXSIZE, MPI_BYTE,
                                   allHandles.data(),  NCCL_NET_HANDLE_MAXSIZE, MPI_BYTE,
                                   MPI_COMM_WORLD);
        if(mpiRet != MPI_SUCCESS)
        {
            ADD_FAILURE() << "MPI_Allgather of listen handles failed: " << mpiRet;
            return false;
        }

        std::vector<void*> handlePtrs(worldSize_, nullptr);
        for(int i = 0; i < worldSize_; ++i)
        {
            handlePtrs[i] = allHandles.data() + i * NCCL_NET_HANDLE_MAXSIZE;
        }

        // 6. connect (N-way collective)
        r = rma_->connect(pluginCtx_, handlePtrs.data(),
                          worldSize_, worldRank_,
                          listenComm_, &collComm_, /*abortFlag=*/nullptr);
        if(r != ncclSuccess)
        {
            ADD_FAILURE() << "rma->connect failed: " << r;
            return false;
        }

        // 7. createContext — number of contexts driven by the parameter.
        // The RMA v14 config is host-only: no signal/counter pools or device
        // handle (those belong to the device-initiated GIN v14 surface).
        // Fully connected: the v17 peerArray lists every rank (was rankStride = 1).
        std::vector<int> peers(worldSize_);
        for(int i = 0; i < worldSize_; ++i) peers[i] = i;
        ncclRmaConfig_t cfg = {};
        cfg.nContexts      = GetNumContexts();
        cfg.trafficClass   = -1;
        cfg.peerArray      = peers.data();
        cfg.peerArrayCount = worldSize_;

        r = rma_->createContext(collComm_, &cfg, &rmaCtx_);
        if(r != ncclSuccess)
        {
            ADD_FAILURE() << "rma->createContext failed: " << r;
            return false;
        }

        TEST_INFO("RmaMPI fixture ready: rank=%d/%d nDevices=%d nContexts=%d regMethod=%s",
                  worldRank_, worldSize_, nDevices_, GetNumContexts(),
                  UseDmaBuf() ? "DmaBuf" : "RegMr");
        return true;
    }

    // The RMA v14 regMrSym returns a single opaque mhandle (the old GIN v13
    // second `ginHandle` out-param was dropped). The wrapper keeps the
    // two-argument shape used by the tests for source compatibility; when a
    // caller passes a ginHandle slot it is simply cleared.
    ncclResult_t RegMr(void* data, size_t size,
                       void** mhandle, void** ginHandle = nullptr)
    {
        if(ginHandle != nullptr) *ginHandle = nullptr;
        if(UseDmaBuf())
        {
            return RegMrDmaBuf(data, size, mhandle, ginHandle);
        }
        ncclResult_t r = rma_->regMrSym(collComm_, data, size,
                                        NCCL_PTR_CUDA, /*mrFlags=*/0,
                                        mhandle);
        if(r == ncclSuccess && mhandle != nullptr && *mhandle != nullptr)
        {
            registeredMhandles_.push_back(*mhandle);
        }
        return r;
    }

    ncclResult_t RegMrDmaBuf(void* data, size_t size,
                             void** mhandle, void** ginHandle = nullptr)
    {
        if(ginHandle != nullptr) *ginHandle = nullptr;
        if(rma_->regMrSymDmaBuf == nullptr)
        {
            ADD_FAILURE() << "regMrSymDmaBuf is NULL (SetUpFixture should have skipped)";
            return ncclInternalError;
        }

        const size_t pageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        uintptr_t aligned = reinterpret_cast<uintptr_t>(data) & ~(pageSize - 1);
        size_t    offset  = reinterpret_cast<uintptr_t>(data) - aligned;
        size_t    alignedSize = (size + offset + pageSize - 1) & ~(pageSize - 1);

        int       fd = -1;
        uint64_t  exportOffset = 0;
        hsa_status_t hrc = hsa_amd_portable_export_dmabuf(
            reinterpret_cast<const void*>(aligned), alignedSize,
            &fd, &exportOffset);
        if(hrc != HSA_STATUS_SUCCESS || fd < 0)
        {
            ADD_FAILURE() << "hsa_amd_portable_export_dmabuf failed: hsa_status=" << hrc;
            return ncclSystemError;
        }

        ncclResult_t r = rma_->regMrSymDmaBuf(collComm_, data, size,
                                               NCCL_PTR_CUDA,
                                               exportOffset + offset, fd,
                                               /*mrFlags=*/0,
                                               mhandle);
        (void)close(fd);

        if(r == ncclSuccess && mhandle != nullptr && *mhandle != nullptr)
        {
            registeredMhandles_.push_back(*mhandle);
        }
        return r;
    }

    // Compatibility wrapper for the host-side signalled put. RMA v14 added a
    // `bool isStrongSignal` argument (absent in the old GIN v13 API) just before
    // the request out-param; these functional tests always use the default
    // (non-strong) ordering semantics, so it is fixed to false here.
    ncclResult_t IPut(int context, uint64_t srcOff, void* srcMhandle, size_t size,
                      uint64_t dstOff, void* dstMhandle, uint32_t rank, void** request,
                      uint32_t optFlags = ncclRmaOptFlagsDefault)
    {
        return rma_->iput(rmaCtx_, context, srcOff, srcMhandle, size, dstOff, dstMhandle,
                          rank, optFlags, request);
    }

    ncclResult_t IGet(int context, uint64_t remoteOff, void* remoteMhandle, size_t size,
                      uint64_t localOff, void* localMhandle, uint32_t rank, void** request,
                      uint32_t optFlags = ncclRmaOptFlagsDefault)
    {
        return rma_->iget(rmaCtx_, context, remoteOff, remoteMhandle, size, localOff,
                          localMhandle, rank, optFlags, request);
    }

    ncclResult_t IPutSignal(int context, uint64_t srcOff, void* srcMhandle, size_t size,
                            uint64_t dstOff, void* dstMhandle, uint32_t rank,
                            uint64_t signalOff, void* signalMhandle, uint64_t signalValue,
                            uint32_t signalOp, void** request,
                            uint32_t optFlags = ncclRmaOptFlagsDefault)
    {
        return rma_->iputSignal(rmaCtx_, context, srcOff, srcMhandle, size, dstOff,
                                dstMhandle, rank, signalOff, signalMhandle, signalValue,
                                signalOp, /*isStrongSignal=*/false, optFlags,
                                request);
    }

    // A backend that serves its peers from the CPU (IB-CAST write-only: the target answers a Get and applies a
    // Signal) moves only while rmaProgress runs on the target, as the proxy progress thread runs it in production.
    // A rank that only waits in MPI would stall every peer that has work queued for it. No-op for backends without
    // rmaProgress.
    ncclResult_t DriveProgress()
    {
        if(rma_ == nullptr || rma_->rmaProgress == nullptr || rmaCtx_ == nullptr) return ncclSuccess;
        return rma_->rmaProgress(rmaCtx_);
    }

    // A single rma->test() call: true iff the request was already complete.
    bool TestOnce(void* request)
    {
        int          done = 0;
        ncclResult_t r    = rma_->test(collComm_, request, &done);
        if(r != ncclSuccess)
        {
            ADD_FAILURE() << "rma->test failed: " << r;
            return false;
        }
        return done != 0;
    }

    // Only net_ib and its IB-MSEG copy at the default batch size signal just a batch's tail, so one completion
    // retires the whole batch.
    bool RetiresBatchOnTailCompletion() const
    {
        return (rma_ == &ncclRmaIbProxy || rma_ == &IbMsegRmaIbProxy) &&
               std::getenv("NCCL_RMA_IB_WR_BATCHSIZE") == nullptr;
    }

    bool PollUntilDone(void* request, int timeoutMs = kDefaultPollTimeoutMs)
    {
        if(request == nullptr)
        {
            ADD_FAILURE() << "PollUntilDone called with null request "
                             "(plugin returned ncclSuccess but did not "
                             "produce a request handle)";
            return false;
        }

        const auto deadline = std::chrono::steady_clock::now()
                              + std::chrono::milliseconds(timeoutMs);
        for(;;)
        {
            ncclResult_t p = DriveProgress();
            if(p != ncclSuccess)
            {
                ADD_FAILURE() << "rma->rmaProgress failed: " << p;
                return false;
            }
            int done = 0;
            ncclResult_t r = rma_->test(collComm_, request, &done);
            if(r != ncclSuccess)
            {
                ADD_FAILURE() << "rma->test failed: " << r;
                return false;
            }
            if(done) return true;

            if(std::chrono::steady_clock::now() >= deadline)
            {
                ADD_FAILURE() << "PollUntilDone timed out after " << timeoutMs << " ms";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(kPollSleepUs));
        }
    }

    /** MPI barrier across the world communicator. While it waits, this rank keeps running rmaProgress (see
     *  DriveProgress), so a peer waiting on it (a Get it must answer) is not stalled. Work a peer finished just
     *  before entering the barrier can still be in this rank's completion queues when the barrier completes, so
     *  progress runs for kBarrierDrainUs more: after the barrier, a Signal sent before it has been applied. */
    void Barrier()
    {
        if(rma_ == nullptr || rma_->rmaProgress == nullptr || rmaCtx_ == nullptr)
        {
            MPI_Barrier(MPI_COMM_WORLD);
            return;
        }
        // A progress failure stops progress but not the barrier: the other ranks are already in it.
        bool failed  = false;
        auto advance = [&] {
            if(failed) return;
            ncclResult_t r = DriveProgress();
            if(r != ncclSuccess)
            {
                failed = true;
                ADD_FAILURE() << "rma->rmaProgress failed: " << r;
            }
        };
        MPI_Request req;
        MPI_Ibarrier(MPI_COMM_WORLD, &req);
        for(int done = 0; !done;)
        {
            advance();
            MPI_Test(&req, &done, MPI_STATUS_IGNORE);
        }
        const auto drainEnd = std::chrono::steady_clock::now()
                              + std::chrono::microseconds(kBarrierDrainUs);
        while(!failed && std::chrono::steady_clock::now() < drainEnd) advance();
    }

    void* AllocBuf(size_t size)
    {
        // DMA-BUF and peermem NIC writes into one ROCr fragment block lose data; give DmaBuf cases their own block.
        size_t allocSize = size;
        if(UseDmaBuf())
        {
            static const size_t granule = RocrFragmentBlockGranule();
            allocSize = std::max(size, granule) + granule;
        }

        void* p = nullptr;
        if(hipMalloc(&p, allocSize) != hipSuccess) return nullptr;

        hipError_t err = hipMemset(p, 0, size);
        if(err != hipSuccess)
        {
            ADD_FAILURE() << "hipMemset failed in AllocBuf: "
                          << hipGetErrorString(err);
            (void)hipFree(p);
            return nullptr;
        }

        err = hipDeviceSynchronize();
        if(err != hipSuccess)
        {
            ADD_FAILURE() << "hipDeviceSynchronize failed in AllocBuf: "
                          << hipGetErrorString(err);
            (void)hipFree(p);
            return nullptr;
        }

        allocatedDeviceBuffers_.push_back(p);
        return p;
    }

    /** Fill device `buf` with the byte pattern (seed + i) % 256. */
    void FillBuf(void* buf, size_t size, int seed)
    {
        std::vector<uint8_t> tmp(size);
        for(size_t i = 0; i < size; ++i)
            tmp[i] = static_cast<uint8_t>((seed + i) % 256);
        (void)hipMemcpy(buf, tmp.data(), size, hipMemcpyHostToDevice);
        (void)hipDeviceSynchronize();
    }

    /** Check device `buf` against (seed + i) % 256, reporting where a mismatch starts
     *  and what was read, so a payload that never landed (zeros) stands out. */
    ::testing::AssertionResult VerifyBuf(const void* buf, size_t size, int seed)
    {
        constexpr size_t kHexWindow = 16;
        auto expectedAt = [seed](size_t i) { return static_cast<uint8_t>((seed + i) % 256); };

        std::vector<uint8_t> staging(size);
        hipError_t err = hipMemcpy(staging.data(), buf, size, hipMemcpyDeviceToHost);
        if(err != hipSuccess)
        {
            return ::testing::AssertionFailure() << "hipMemcpy D2H failed: " << hipGetErrorString(err);
        }
        (void)hipDeviceSynchronize();

        size_t nBad = 0, first = 0;
        bool   allZero = true;
        for(size_t i = 0; i < size; ++i)
        {
            if(staging[i] == expectedAt(i)) continue;
            if(nBad++ == 0) first = i;
            allZero = allZero && staging[i] == 0;
        }
        if(nBad == 0) return ::testing::AssertionSuccess();

        std::string expectedHex, actualHex;
        char        hex[4];
        char        seedHex[16];
        std::snprintf(seedHex, sizeof(seedHex), "0x%02x", seed);
        for(size_t i = first; i < size && i < first + kHexWindow; ++i)
        {
            std::snprintf(hex, sizeof(hex), " %02x", expectedAt(i));
            expectedHex += hex;
            std::snprintf(hex, sizeof(hex), " %02x", staging[i]);
            actualHex += hex;
        }

        return ::testing::AssertionFailure()
               << nBad << " of " << size << " bytes mismatched (seed " << seedHex
               << "), first at offset " << first
               << (allZero ? "; all mismatching bytes are 0x00" : "")
               << "\n  expected @" << first << ":" << expectedHex
               << "\n  actual   @" << first << ":" << actualHex
               << "\n  rank " << worldRank_ << ", nContexts " << GetNumContexts() << ", "
               << (UseDmaBuf() ? "DmaBuf" : "RegMr");
    }

    /** Fill device `buf` with a constant byte (sentinel). */
    void FillSentinel(void* buf, size_t size, uint8_t value)
    {
        (void)hipMemset(buf, value, size);
        (void)hipDeviceSynchronize();
    }

    /** Return true iff every byte in device `buf` equals `value`. */
    bool AllSentinel(const void* buf, size_t size, uint8_t value)
    {
        std::vector<uint8_t> staging(size);
        if(hipMemcpy(staging.data(), buf, size, hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        (void)hipDeviceSynchronize();
        for(size_t i = 0; i < size; ++i)
        {
            if(staging[i] != value) return false;
        }
        return true;
    }

    /** Read a 64-bit value from device `signalBuf` at byte offset
     *  `signalOff`. Returns 0 on copy failure. */
    uint64_t ReadSignal(const void* signalBuf, size_t signalOff = 0)
    {
        uint64_t v = 0;
        const auto* p = static_cast<const uint8_t*>(signalBuf) + signalOff;
        if(hipMemcpy(&v, p, sizeof(v), hipMemcpyDeviceToHost) != hipSuccess)
            return 0;
        (void)hipDeviceSynchronize();
        return v;
    }
};

// ---------------------------------------------------------------------------
// Parameterized fixture — sweep nContexts × messageSize.
//
// Used by the 8 tests where both axes are meaningful. The 2 tests
// where the size is fixed by the test point itself (zero-size) or
// irrelevant (invalid-op) use RmaMPIFixedSizeTest instead so they
// don't produce redundant size variants.
// ---------------------------------------------------------------------------
class RmaMPITest : public RmaMPITestBase,
                   public ::testing::WithParamInterface<std::tuple<int, size_t, bool>>
{
protected:
    int    NumContexts() const { return std::get<0>(GetParam()); }
    size_t MessageSize() const { return std::get<1>(GetParam()); }
    bool   IsDmaBuf()    const { return std::get<2>(GetParam()); }
    int    GetNumContexts() const override { return NumContexts(); }
    bool   UseDmaBuf()      const override { return IsDmaBuf(); }
};

// ---------------------------------------------------------------------------
// Parameterized fixture — sweep nContexts only.
//
// Used by IPutSignalZeroSize (size IS the test point) and
// IPutSignalInvalidSignalOp (size is irrelevant to the assertion).
// ---------------------------------------------------------------------------
class RmaMPIFixedSizeTest : public RmaMPITestBase,
                            public ::testing::WithParamInterface<std::tuple<int, bool>>
{
protected:
    int  NumContexts() const { return std::get<0>(GetParam()); }
    bool IsDmaBuf()    const { return std::get<1>(GetParam()); }
    int  GetNumContexts() const override { return NumContexts(); }
    bool UseDmaBuf()      const override { return IsDmaBuf(); }
};

// ---------------------------------------------------------------------------
// Non-parameterized fixture — used by long-running stress tests that have
// their own internal "iterations" dimension and need predictable runtime.
// Single context, fixed config; the iteration count IS the stress axis.
// Filterable as a group via `--gtest_filter='*Stress*'`.
// ---------------------------------------------------------------------------
class RmaMPIStressTest : public RmaMPITestBase
{
protected:
    int GetNumContexts() const override { return 1; }
};

// ---------------------------------------------------------------------------
// Connects over a fused vNIC. Fusion is topology-driven in production, which a
// plugin-level fixture never reaches, so it builds the vNIC itself.
// ---------------------------------------------------------------------------
class RmaMPIFusedNicTest : public RmaMPITestBase
{
protected:
    int GetNumContexts() const override { return 1; }

    int SelectDevice() override
    {
        // makeVDevice appends to the shared table and there is no destroyVDevice, so
        // build the vNIC once per process; one per test would accumulate duplicates.
        static int cachedVdev = -1;
        if(cachedVdev >= 0) return cachedVdev;

        // Shares net_ib's device table, so the vNIC goes through the net plugin.
        ncclNet_t* net = (rma_ == &IbCastRmaIbProxy) ? &netIbCast
                       : (rma_ == &IbMsegRmaIbProxy) ? &ncclNetIbMseg : &ncclNetIb;

        if(nDevices_ < 2)
        {
            skipReason_ = "Fused vNIC needs at least 2 IB devices on this host";
            return -1;
        }

        // Devices 0 and 1 are not a sensible pair everywhere; matching speed keeps a
        // mismatched pair from being reported as a fusion failure.
        ncclNetProperties_t dev0{}, dev1{};
        if(rma_->getProperties(0, &dev0) != ncclSuccess || rma_->getProperties(1, &dev1) != ncclSuccess)
        {
            skipReason_ = "Could not read properties of IB devices 0 and 1";
            return -1;
        }
        if(dev0.speed != dev1.speed)
        {
            skipReason_ = "IB devices 0 and 1 differ in speed (" + std::to_string(dev0.speed) + " vs " +
                          std::to_string(dev1.speed) + "); not a mergeable pair on this host";
            return -1;
        }

        ncclNetVDeviceProps_t vProps{};
        vProps.ndevs   = 2;
        vProps.devs[0] = 0;
        vProps.devs[1] = 1;

        int vdev = -1;
        if(net->makeVDevice(&vdev, &vProps) != ncclSuccess || vdev < 0)
        {
            // Rejected with NCCL_IB_MERGE_NICS=0, or when the NICs are too far apart.
            skipReason_ = "makeVDevice refused to fuse devices 0 and 1 "
                          "(needs NCCL_IB_MERGE_NICS=1 and two mergeable NICs)";
            return -1;
        }

        // A single-device vNIC would make the test silently vacuous.
        ncclNetProperties_t props{};
        if(rma_->getProperties(vdev, &props) != ncclSuccess || props.vProps.ndevs < 2)
        {
            skipReason_ = "vNIC came back with a single device; nothing was fused";
            return -1;
        }

        TEST_INFO("RmaMPIFusedNicTest: using fused dev %d (%s, ndevs=%d)",
                  vdev, props.name, props.vProps.ndevs);
        cachedVdev = vdev;
        return vdev;
    }
};

} // namespace RCCLRmaTests

#endif // RCCL_HAS_RMA_IB_PROXY
#endif // MPI_TESTS_ENABLED

#endif // RMA_MPI_TEST_BASE_HPP
