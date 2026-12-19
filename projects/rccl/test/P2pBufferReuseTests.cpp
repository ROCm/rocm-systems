/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Communicators recreated in one process over recycled VRAM (ROCM-36056).
//
// On the legacy IPC path every P2P buffer is a hipDeviceMallocUncached allocation. On gfx950 the kernel
// driver does not write back and invalidate the GPU L2 when cacheable VRAM is freed (ROCM-34582), so a P2P
// buffer that lands on VRAM a freed hipMalloc buffer wrote can serve that stale data to its owning GPU for
// the communicator's whole lifetime: a peer's contribution silently goes missing from the result. RCCL works
// around it by reading every line of the buffer on the owning GPU before export (RCCL_P2P_PRIME).
//
// Each round dirties and frees VRAM on every device, runs a communicator over half of the devices and
// destroys it, then creates one over all of them in the same process (the 4 -> 8 rank sweep in which
// Fp8Verifiable.AvgReduceScatter failed on DPX) and checks every element of a ReduceScatter.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/TestChecks.hpp"

namespace RcclUnitTesting
{

static constexpr int    kTimeoutSeconds = 300;
static constexpr int    kMaxRanks       = 8;
static constexpr int    kRounds         = 5;
static constexpr int    kDirtyBuffers   = 32;
static constexpr size_t kDirtyCount     = (8 << 20) / sizeof(uint32_t);

// Every term is exact under uint32 wrap-around, so the sum over ranks is too.
__host__ __device__ inline uint32_t p2pReuseSendValue(int rank, size_t i, uint32_t seed)
{
    return static_cast<uint32_t>(rank + 1) * 0x01000193u + seed + static_cast<uint32_t>(i);
}

__global__ void p2pReuseFillKernel(uint32_t* buf, size_t n, int rank, uint32_t seed)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        buf[i] = p2pReuseSendValue(rank, i, seed);
}

namespace
{

// Writes and frees cacheable VRAM on every device, so the next allocations can land on lines still dirty in L2.
void dirtyAndFreeVram(int nDevs, uint32_t seed)
{
    for(int d = 0; d < nDevs; d++)
    {
        HIP_CHECK(hipSetDevice(d));
        std::vector<uint32_t*> bufs(kDirtyBuffers, nullptr);
        for(int b = 0; b < kDirtyBuffers; b++)
        {
            HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&bufs[b]), kDirtyCount * sizeof(uint32_t)));
            hipLaunchKernelGGL(p2pReuseFillKernel, dim3(256), dim3(256), 0, nullptr, bufs[b], kDirtyCount, 0x5a + b,
                               seed);
            HIP_CHECK(hipGetLastError());
        }
        HIP_CHECK(hipDeviceSynchronize());
        for(uint32_t* buf : bufs) HIP_CHECK(hipFree(buf));
    }
}

struct RsCall
{
    size_t recvCount;
    bool   inPlace;
};

// Runs one ReduceScatter per call on comms, each on fresh buffers, and checks every element.
void runReduceScatters(std::vector<ncclComm_t> const& comms, std::vector<RsCall> const& calls, uint32_t seed,
                       std::string const& what)
{
    int const                nRanks = static_cast<int>(comms.size());
    std::vector<hipStream_t> streams(nRanks, nullptr);
    for(int r = 0; r < nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking));
    }

    for(size_t c = 0; c < calls.size(); c++)
    {
        size_t const           recvCount = calls[c].recvCount;
        size_t const           sendCount = nRanks * recvCount;
        uint32_t const         callSeed  = seed + static_cast<uint32_t>(c) * 0x10001u;
        std::string const      call      = what + ", call " + std::to_string(c) + " (" + std::to_string(recvCount)
                                    + " elements per rank, " + (calls[c].inPlace ? "in-place" : "out-of-place") + ")";
        std::vector<uint32_t*> send(nRanks, nullptr), recv(nRanks, nullptr);
        for(int r = 0; r < nRanks; r++)
        {
            HIP_CHECK(hipSetDevice(r));
            HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&send[r]), sendCount * sizeof(uint32_t)));
            hipLaunchKernelGGL(p2pReuseFillKernel, dim3(256), dim3(256), 0, streams[r], send[r], sendCount, r,
                               callSeed);
            HIP_CHECK(hipGetLastError());
            if(calls[c].inPlace)
            {
                recv[r] = send[r] + r * recvCount;
            }
            else
            {
                HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&recv[r]), recvCount * sizeof(uint32_t)));
                HIP_CHECK(hipMemsetAsync(recv[r], 0xff, recvCount * sizeof(uint32_t), streams[r]));
            }
        }

        ASSERT_EQ(ncclSuccess, ncclGroupStart());
        for(int r = 0; r < nRanks; r++)
            EXPECT_EQ(ncclSuccess, ncclReduceScatter(send[r], recv[r], recvCount, ncclUint32, ncclSum, comms[r],
                                                     streams[r]));
        ASSERT_EQ(ncclSuccess, ncclGroupEnd());

        std::vector<uint32_t> got(recvCount);
        for(int r = 0; r < nRanks; r++)
        {
            HIP_CHECK(hipSetDevice(r));
            HIP_CHECK(hipStreamSynchronize(streams[r]));
            HIP_CHECK(hipMemcpy(got.data(), recv[r], recvCount * sizeof(uint32_t), hipMemcpyDeviceToHost));
            size_t   bad = 0, first = 0;
            uint32_t firstWant = 0;
            for(size_t i = 0; i < recvCount; i++)
            {
                uint32_t want = 0;
                for(int k = 0; k < nRanks; k++) want += p2pReuseSendValue(k, r * recvCount + i, callSeed);
                if(got[i] != want && bad++ == 0)
                {
                    first     = i;
                    firstWant = want;
                }
            }
            EXPECT_EQ(0u, bad) << call << ": rank " << r << " of " << nRanks << " has " << bad << " of " << recvCount
                               << " elements wrong, first at " << first << ": got 0x" << std::hex << got[first]
                               << " want 0x" << firstWant;
        }

        for(int r = 0; r < nRanks; r++)
        {
            HIP_CHECK(hipSetDevice(r));
            HIP_CHECK(hipFree(send[r]));
            if(!calls[c].inPlace) HIP_CHECK(hipFree(recv[r]));
        }
    }

    for(int r = 0; r < nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipStreamDestroy(streams[r]));
    }
}

// Creates a communicator over devices [0, nRanks), runs the calls on it and destroys it.
void reduceScattersOnFreshComm(int nRanks, std::vector<RsCall> const& calls, uint32_t seed, std::string const& what)
{
    std::vector<ncclComm_t> comms(nRanks, nullptr);
    std::vector<int>        devs(nRanks);
    std::iota(devs.begin(), devs.end(), 0);
    ASSERT_EQ(ncclSuccess, ncclCommInitAll(comms.data(), nRanks, devs.data())) << what;
    runReduceScatters(comms, calls, seed, what);
    for(ncclComm_t comm : comms) EXPECT_EQ(ncclSuccess, ncclCommDestroy(comm)) << what;
}

void recreateCommsAndReduceScatter()
{
    int nDevs = 0;
    HIP_CHECK(hipGetDeviceCount(&nDevs));
    if(nDevs < 2)
        GTEST_SKIP() << "Requires >= 2 GPUs; found " << nDevs;
    int const nRanks = std::min(nDevs, kMaxRanks);

    // The per-rank sizes of the Fp8Verifiable sweep (1 MiB, 49380 B and 28 B: SIMPLE and LL over different channel
    // counts), out-of-place and in-place, twice as it has two fp8 types; then its failing 1 MiB call on all ranks.
    std::vector<RsCall> smallCommCalls;
    for(int pass = 0; pass < 2; pass++)
        for(bool inPlace : {false, true})
            for(size_t recvCount : {size_t(1) << 18, size_t(12345), size_t(7)})
                smallCommCalls.push_back({recvCount, inPlace});
    std::vector<RsCall> const fullCommCalls = {{size_t(1) << 18, false}};

    for(int round = 0; round < kRounds; round++)
    {
        uint32_t const    seed   = 0x9e3779b9u * static_cast<uint32_t>(round + 1);
        std::string const prefix = "round " + std::to_string(round) + ", ";
        ASSERT_NO_FATAL_FAILURE(dirtyAndFreeVram(nRanks, seed));
        ASSERT_NO_FATAL_FAILURE(reduceScattersOnFreshComm(nRanks / 2, smallCommCalls, seed + 1,
                                                          prefix + std::to_string(nRanks / 2) + "-rank comm"));
        ASSERT_NO_FATAL_FAILURE(reduceScattersOnFreshComm(nRanks, fullCommCalls, seed + 2,
                                                          prefix + std::to_string(nRanks) + "-rank comm"));
    }
}

ProcessIsolatedTestRunner::TestConfig isolated(const std::string& name, const std::unordered_map<std::string, std::string>& env)
{
    // Pin the legacy IPC path: it is the one that allocates the P2P buffers uncached.
    std::unordered_map<std::string, std::string> full = {{"NCCL_DEBUG", "WARN"}, {"NCCL_CUMEM_ENABLE", "0"}};
    full.insert(env.begin(), env.end());
    return ProcessIsolatedTestRunner::TestConfig(name, recreateCommsAndReduceScatter)
        .withNumGpus(kMaxRanks)
        .withEnvironment(full)
        .withTimeout(std::chrono::seconds(kTimeoutSeconds));
}

} // namespace

// Default priming: must stay correct for as long as the driver fix is missing.
TEST(P2pBufferReuse, ReduceScatterAfterCommRecreate)
{
    RUN_ISOLATED_TESTS(isolated("Default", {}));
}

// Priming off exposes ROCM-34582 directly; fails on gfx950 with drivers that lack its fix.
TEST(P2pBufferReuse, ReduceScatterAfterCommRecreateNoPrime)
{
    RUN_ISOLATED_TESTS(isolated("NoPrime", {{"RCCL_P2P_PRIME", "0"}}));
}

} // namespace RcclUnitTesting
