/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// The Flow processor (nccl_device/flow.h) is compiled only for device-side lambdas.
#ifndef __CUDACC_EXTENDED_LAMBDA__
#define __CUDACC_EXTENDED_LAMBDA__ 1
#endif

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/ResourceGuards.hpp"
#include "nccl_device.h"

namespace RcclUnitTesting
{
namespace
{

constexpr char   kSkipEnvVar[] = "RCCL_TEST_FLOW_SKIP_FILE";
constexpr int    kWorkerWarps  = 4;
constexpr int    kSlices       = 4;
constexpr size_t kStepBytes    = 4096;
// Enough chunks to wrap every FIFO eight times, so each transfer depends on credits coming back from the peer.
constexpr int kChunks = 8 * kSlices;
// Root plus three leaves; the root keeps one connection per leaf.
constexpr int kStarRanks    = 4;
constexpr int kStarMaxPeers = kStarRanks - 1;
// Direct receivers grant credit before the caller reads, so a sender may run kSlices chunks ahead;
// one more region keeps each one stable.
constexpr int kDirectRegions = kSlices + 1;

// Each connection index owns ncclFlowFifoSlots steps of the receive FIFO, then all connection states follow.
constexpr size_t channelBytes(int maxPeers)
{
    return maxPeers * ncclFlowFifoSlots * kStepBytes;
}

// The start flag of delayFromPeerStart follows the connection states.
constexpr size_t startFlagOffset(int maxPeers)
{
    return channelBytes(maxPeers) + maxPeers * sizeof(ncclFlowConnState);
}

constexpr size_t flowWindowBytes(int maxPeers)
{
    return startFlagOffset(maxPeers) + sizeof(uint64_t);
}

// One chunk fills one FIFO slice: Simple carries raw elements, LL carries 8 data bytes per 16-byte line.
template <typename T>
constexpr int chunkElts(ncclFlowProtocol protocol, int nSlices = kSlices)
{
    return protocol == ncclFlowProtocolLL
               ? kStepBytes * ncclFlowFifoSlots / nSlices / sizeof(ncclLLFifoLine) * sizeof(uint64_t) / sizeof(T)
               : kStepBytes * ncclFlowFifoSlots / nSlices / sizeof(T);
}

// Host twin of the device-only ncclFlowGetSignalWarpsPerPart, for launch sizes; the kernels assert they agree.
constexpr int signalWarpsPerPart(ncclFlowProtocol protocol)
{
    return protocol == ncclFlowProtocolLL128 ? NCCL_FLOW_LL128_SIGNAL_WARPS_PER_PART : NCCL_FLOW_SIGNAL_WARPS_PER_PART;
}

constexpr int inputValue(int rank, size_t i)
{
    return rank * 1000003 + static_cast<int>(i);
}

struct FlowSum
{
};

// Sums every source into every destination; a single source makes it a copy.
struct FlowSumOps
{
    template <typename T, typename RedOp, int MaxSrcs, int MaxDsts, typename SrcFn, typename DstFn>
    __device__ void reduceCopy(int thread, int nThreads, int nSrcs, SrcFn const& srcFn, int nDsts,
                               DstFn const& dstFn, RedOp const&, int nElts) const
    {
        for(int i = thread; i < nElts; i += nThreads)
        {
            T value = srcFn(0)[i];
            for(int s = 1; s < nSrcs; s++)
            {
                value += srcFn(s)[i];
            }
            for(int d = 0; d < nDsts; d++)
            {
                dstFn(d)[i] = value;
            }
        }
    }

    // LL packs two ints per 8-byte line; sum each half.
    __device__ uint64_t reducePacked(FlowSum const&, uint64_t a, uint64_t b) const
    {
        uint32_t const lo = static_cast<uint32_t>(a) + static_cast<uint32_t>(b);
        uint32_t const hi = static_cast<uint32_t>(a >> 32) + static_cast<uint32_t>(b >> 32);
        return lo | (static_cast<uint64_t>(hi) << 32);
    }
};

template <int MaxPeers>
__device__ ncclFlowConfig<0> lsaFlowConfig(ncclWindow_t window, int nSlices = kSlices)
{
    return {ncclSymPtr<char>(window, 0), ncclSymPtr<ncclFlowConnState>(window, channelBytes(MaxPeers)),
            channelBytes(MaxPeers), nSlices, MaxPeers};
}

template <int MaxPeers, ncclFlowProtocol Protocol>
using FlowProcessor = ncclFlowProcessor<0, 1, MaxPeers, Protocol, FlowSumOps>;

__device__ void spinTicks(uint64_t ticks)
{
    uint64_t const start = wall_clock64();
    while(wall_clock64() - start < ticks)
    {
    }
}

// Two-rank kernels: the other rank stores epoch in waiter's flag, then waiter spins delayTicks,
// so the delay counts from the peer's start.
__device__ void delayFromPeerStart(ncclDevComm_t const& devComm, ncclWindow_t flowWindow, int waiter,
                                   uint32_t epoch, uint64_t delayTicks)
{
    ncclSymPtr<uint32_t> const flag(flowWindow, startFlagOffset(1));
    if(devComm.rank != waiter)
    {
        if(threadIdx.x == 0)
        {
            __scoped_atomic_store_n(flag.peerPtr(waiter), epoch, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    while(__scoped_atomic_load_n(flag.localPtr(), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) < epoch)
    {
    }
    spinTicks(delayTicks);
}

// Ranks swap nChunks chunks; zero-element sends must use no slice. Rank 0 starts late, so a launch
// that loses its place reads stale FIFO data.
template <ncclFlowProtocol Protocol, int NSlices>
__global__ void exchangeKernel(ncclDevComm_t devComm, ncclWindow_t flowWindow, int* input, int* output, int nChunks,
                               uint32_t epoch, uint64_t delayTicks)
{
    static_assert(signalWarpsPerPart(Protocol) == ncclFlowGetSignalWarpsPerPart(Protocol), "launchAll block size");
    ncclCoopNamedBarrierInit();
    __shared__ ncclFlowShmem   flowShmem;
    int const                  peers[1] = {1 - devComm.rank};
    FlowProcessor<1, Protocol> flow(FlowSumOps{}, devComm, lsaFlowConfig<1>(flowWindow, NSlices), peers, 1, peers,
                                    1, /*channelId=*/0, kWorkerWarps, flowShmem);
    delayFromPeerStart(devComm, flowWindow, /*waiter=*/0, epoch, delayTicks);
    ncclFlowNullPtrFn<int> const nullPtr;
    constexpr int                kChunk = chunkElts<int>(Protocol, NSlices);
    for(int offset = 0; offset < nChunks * kChunk; offset += kChunk)
    {
        int* src = input + offset;
        int* dst = output + offset;
        flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{},
                     [=] __device__(int) -> int* { return src; }, 1, nullPtr, 0, FlowSum{}, kChunk);
        flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{},
                     [=] __device__(int) -> int* { return src; }, 1, nullPtr, 0, FlowSum{}, 0);
        flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{}, nullPtr, 0,
                     [=] __device__(int) -> int* { return dst; }, 1, FlowSum{}, kChunk);
    }
    flow.close();
}

// Rank 0 sends nElts to rank 1, one slice per chunk, the last maybe partial; rank 1 starts delayTicks
// late. sendStamps[k]: rank 0's clock after chunk k.
template <typename T, ncclFlowProtocol Protocol>
__global__ void sendRecvKernel(ncclDevComm_t devComm, ncclWindow_t flowWindow, T* input, T* output, int nElts,
                               uint32_t epoch, uint64_t delayTicks, uint64_t* sendStamps)
{
    static_assert(signalWarpsPerPart(Protocol) == ncclFlowGetSignalWarpsPerPart(Protocol), "launchAll block size");
    ncclCoopNamedBarrierInit();
    __shared__ ncclFlowShmem   flowShmem;
    bool const                 sender   = devComm.rank == 0;
    int const                  peers[1] = {1 - devComm.rank};
    FlowProcessor<1, Protocol> flow(FlowSumOps{}, devComm, lsaFlowConfig<1>(flowWindow), peers, sender ? 1 : 0,
                                    peers, sender ? 0 : 1, /*channelId=*/0, kWorkerWarps, flowShmem);
    // The receiver has granted one FIFO of credit while constructing; it returns no more until it reads.
    delayFromPeerStart(devComm, flowWindow, /*waiter=*/1, epoch, delayTicks);
    ncclFlowNullPtrFn<T> const nullPtr;
    constexpr int              kChunk = chunkElts<T>(Protocol);
    for(int chunk = 0; chunk * kChunk < nElts; chunk++)
    {
        int const count = kChunk < nElts - chunk * kChunk ? kChunk : nElts - chunk * kChunk;
        T*        src   = input + chunk * kChunk;
        T*        dst   = output + chunk * kChunk;
        if(sender)
        {
            flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, ncclSymPtr<T>{}, ncclSymPtr<T>{},
                         [=] __device__(int) -> T* { return src; }, 1, nullPtr, 0, FlowSum{}, count);
            if(sendStamps != nullptr && threadIdx.x == 0)
            {
                sendStamps[chunk] = wall_clock64();
            }
        }
        else
        {
            flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, ncclSymPtr<T>{}, ncclSymPtr<T>{}, nullPtr, 0,
                         [=] __device__(int) -> T* { return dst; }, 1, FlowSum{}, count);
        }
    }
    flow.close();
}

// The root sums each leaf's chunk with its own and sends the sum back. Leaf r uses connection index
// r - 1, so both sides' index maps must agree.
template <ncclFlowProtocol Protocol>
__global__ void starKernel(ncclDevComm_t devComm, ncclWindow_t flowWindow, int* input, int* output)
{
    static_assert(signalWarpsPerPart(Protocol) == ncclFlowGetSignalWarpsPerPart(Protocol), "launchAll block size");
    ncclCoopNamedBarrierInit();
    __shared__ ncclFlowShmem flowShmem;
    bool const               root = devComm.rank == 0;
    int                      leaves[kStarMaxPeers];
    for(int i = 0; i < kStarMaxPeers; i++)
    {
        leaves[i] = i + 1;
    }
    int const  rootPeer[1]  = {0};
    int const  leafIndex[1] = {devComm.rank - 1};
    int const* peers        = root ? leaves : rootPeer;
    int const  nPeers       = root ? devComm.nRanks - 1 : 1;
    int const* indices      = root ? nullptr : leafIndex;
    FlowProcessor<kStarMaxPeers, Protocol> flow(FlowSumOps{}, devComm, lsaFlowConfig<kStarMaxPeers>(flowWindow),
                                                peers, nPeers, peers, nPeers, /*channelId=*/0, kWorkerWarps,
                                                flowShmem, /*nParts=*/1, /*sendPart=*/0, /*recvPart=*/0, indices,
                                                indices);
    ncclFlowNullPtrFn<int> const nullPtr;
    constexpr int                kChunk = chunkElts<int>(Protocol);
    for(int offset = 0; offset < kChunks * kChunk; offset += kChunk)
    {
        int* in  = input + offset;
        int* out = output + offset;
        auto inFn  = [=] __device__(int) -> int* { return in; };
        auto outFn = [=] __device__(int) -> int* { return out; };
        if(root)
        {
            flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{}, inFn, 1, outFn, 1,
                         FlowSum{}, kChunk);
            flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{}, outFn, 1, nullPtr,
                         0, FlowSum{}, kChunk);
        }
        else
        {
            flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{}, inFn, 1, nullPtr,
                         0, FlowSum{}, kChunk);
            flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, ncclSymPtr<int>{}, ncclSymPtr<int>{}, nullPtr, 0, outFn,
                         1, FlowSum{}, kChunk);
        }
    }
    flow.close();
}

// Rank 0 writes chunk c into region c % kDirectRegions of rank 1's output window, which rank 1 copies
// out. Neither side may touch rank 1's receive FIFO.
__global__ void directKernel(ncclDevComm_t devComm, ncclWindow_t flowWindow, ncclWindow_t inputWindow,
                             ncclWindow_t outputWindow, int* received, uint64_t delayTicks, uint64_t chunkTicks)
{
    ncclCoopNamedBarrierInit();
    __shared__ ncclFlowShmem                flowShmem;
    bool const                              sender   = devComm.rank == 0;
    int const                               peers[1] = {1 - devComm.rank};
    FlowProcessor<1, ncclFlowProtocolSimple> flow(FlowSumOps{}, devComm, lsaFlowConfig<1>(flowWindow), peers,
                                                  sender ? 1 : 0, peers, sender ? 0 : 1, /*channelId=*/0,
                                                  kWorkerWarps, flowShmem);
    // A receiver that does not wait copies zeros.
    delayFromPeerStart(devComm, flowWindow, /*waiter=*/0, /*epoch=*/1, delayTicks);
    ncclFlowNullPtrFn<int> const nullPtr;
    constexpr int                kChunk = chunkElts<int>(ncclFlowProtocolSimple);
    for(int chunk = 0; chunk < kChunks; chunk++)
    {
        ncclSymPtr<int> const input  = ncclSymPtr<int>(inputWindow, 0) + chunk * kChunk;
        ncclSymPtr<int> const output = ncclSymPtr<int>(outputWindow, 0) + chunk % kDirectRegions * kChunk;
        if(sender)
        {
            int* src = input.localPtr();
            int* dst = output.peerPtr(peers[0]);
            flow.process(ncclFlowDirectSend{}, ncclFlowNoRecv{}, input, output,
                         [=] __device__(int) -> int* { return src; }, 1,
                         [=] __device__(int) -> int* { return dst; }, 1, FlowSum{}, kChunk);
        }
        else
        {
            flow.process(ncclFlowNoSend{}, ncclFlowDirectRecv{}, input, output, nullPtr, 0, nullPtr, 0, FlowSum{},
                         kChunk);
            // A sender that ignores credit overwrites the region before this copy.
            spinTicks(chunkTicks);
            int const* region = output.localPtr();
            for(int i = threadIdx.x; i < kChunk; i += blockDim.x)
            {
                received[chunk * kChunk + i] = region[i];
            }
        }
    }
    flow.close();
}

struct FlowRank
{
    ncclComm_t    comm   = nullptr;
    hipStream_t   stream = nullptr;
    int*          input  = nullptr;
    int*          output = nullptr;
    void*         flow   = nullptr;
    ncclWindow_t  flowWindow   = nullptr;
    ncclWindow_t  inputWindow  = nullptr;
    ncclWindow_t  outputWindow = nullptr;
    ncclDevComm_t devComm{};
    bool          devCommCreated = false;
};

class FlowRig
{
public:
    std::vector<FlowRank> ranks;
    size_t                nElts      = 0;
    uint64_t              ticksPerMs = 0;
    bool                  ready      = false;

    void tearDown()
    {
        for(size_t r = 0; r < ranks.size(); r++)
        {
            FlowRank& rank = ranks[r];
            (void)hipSetDevice(static_cast<int>(r));
            if(rank.devCommCreated)
            {
                (void)ncclDevCommDestroy(rank.comm, &rank.devComm);
            }
            for(ncclWindow_t window : {rank.flowWindow, rank.inputWindow, rank.outputWindow})
            {
                if(window != nullptr)
                {
                    (void)ncclCommWindowDeregister(rank.comm, window);
                }
            }
            for(void* buffer : {rank.flow, static_cast<void*>(rank.input), static_cast<void*>(rank.output)})
            {
                if(buffer != nullptr)
                {
                    (void)ncclMemFree(buffer);
                }
            }
            if(rank.stream != nullptr)
            {
                (void)hipStreamDestroy(rank.stream);
            }
            if(rank.comm != nullptr)
            {
                (void)ncclCommDestroy(rank.comm);
            }
        }
        ranks.clear();
    }
};

// Returns ncclSuccess, or the first failing result of a grouped per-rank call.
ncclResult_t groupedCall(FlowRig& rig, std::function<ncclResult_t(FlowRank&)> const& call)
{
    std::vector<ncclResult_t> results;
    ncclResult_t const        start = ncclGroupStart();
    if(start != ncclSuccess)
    {
        return start;
    }
    for(FlowRank& rank : rig.ranks)
    {
        results.push_back(call(rank));
    }
    results.push_back(ncclGroupEnd());
    for(ncclResult_t result : results)
    {
        if(result != ncclSuccess)
        {
            return result;
        }
    }
    return ncclSuccess;
}

// Gives rank r inputs inputValue(r, i), a zeroed output and a zeroed Flow window. Without device API
// support, hands a skip to the parent.
void setUpRig(FlowRig& rig, int nRanks, int maxPeers, size_t nElts)
{
    rig.nElts = nElts;
    rig.ranks.resize(nRanks);
    std::vector<ncclComm_t> comms(nRanks);
    ASSERT_EQ(ncclCommInitAll(comms.data(), nRanks, nullptr), ncclSuccess);
    for(int r = 0; r < nRanks; r++)
    {
        rig.ranks[r].comm = comms[r];
    }
    // As SymmetricKernelMPITests.cpp: skip only without deviceApiSupport; with it, every call below must succeed.
    for(int r = 0; r < nRanks; r++)
    {
        ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
        ASSERT_EQ(ncclCommQueryProperties(comms[r], &props), ncclSuccess);
        if(!props.deviceApiSupport)
        {
            SkipOrHandToParent(kSkipEnvVar, "Symmetric device API is unsupported (no cuMem or P2P) on this node.");
            return;
        }
    }
    int clockKhz = 0;
    ASSERT_EQ(hipDeviceGetAttribute(&clockKhz, hipDeviceAttributeWallClockRate, 0), hipSuccess);
    ASSERT_GT(clockKhz, 0);
    rig.ticksPerMs = static_cast<uint64_t>(clockKhz);
    std::vector<int> host(nElts);
    size_t const     dataBytes = nElts * sizeof(int);
    for(int r = 0; r < nRanks; r++)
    {
        FlowRank& rank = rig.ranks[r];
        ASSERT_EQ(hipSetDevice(r), hipSuccess);
        ASSERT_EQ(hipStreamCreate(&rank.stream), hipSuccess);
        for(size_t i = 0; i < nElts; i++)
        {
            host[i] = inputValue(r, i);
        }
        ASSERT_EQ(ncclMemAlloc(reinterpret_cast<void**>(&rank.input), dataBytes), ncclSuccess);
        ASSERT_EQ(hipMemcpy(rank.input, host.data(), dataBytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(ncclMemAlloc(reinterpret_cast<void**>(&rank.output), dataBytes), ncclSuccess);
        ASSERT_EQ(hipMemset(rank.output, 0, dataBytes), hipSuccess);
        // The receive FIFO, the connection states and the start flag must start zeroed.
        ASSERT_EQ(ncclMemAlloc(&rank.flow, flowWindowBytes(maxPeers)), ncclSuccess);
        ASSERT_EQ(hipMemset(rank.flow, 0, flowWindowBytes(maxPeers)), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    ASSERT_EQ(groupedCall(rig,
                          [&](FlowRank& rank) {
                              ncclResult_t ret = ncclCommWindowRegister(rank.comm, rank.flow,
                                                                        flowWindowBytes(maxPeers), &rank.flowWindow,
                                                                        NCCL_WIN_COLL_SYMMETRIC);
                              if(ret == ncclSuccess)
                              {
                                  ret = ncclCommWindowRegister(rank.comm, rank.input, dataBytes, &rank.inputWindow,
                                                               NCCL_WIN_COLL_SYMMETRIC);
                              }
                              if(ret == ncclSuccess)
                              {
                                  ret = ncclCommWindowRegister(rank.comm, rank.output, dataBytes, &rank.outputWindow,
                                                               NCCL_WIN_COLL_SYMMETRIC);
                              }
                              return ret;
                          }),
              ncclSuccess);

    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    ASSERT_EQ(groupedCall(rig,
                          [&](FlowRank& rank) {
                              ncclResult_t const ret = ncclDevCommCreate(rank.comm, &requirements, &rank.devComm);
                              rank.devCommCreated    = ret == ncclSuccess;
                              return ret;
                          }),
              ncclSuccess);
    rig.ready = true;
}

// Sets up a rig, runs body on it unless setup handed a skip to the parent, and tears the rig down on every path.
void withRig(int nRanks, int maxPeers, size_t nElts, std::function<void(FlowRig&)> const& body)
{
    FlowRig rig;
    auto    teardown = RCCLTestGuards::makeScopeGuard([&]() { rig.tearDown(); });
    ASSERT_NO_FATAL_FAILURE(setUpRig(rig, nRanks, maxPeers, nElts));
    if(rig.ready)
    {
        body(rig);
    }
}

// Launches launch(rank) on every rank's stream with the block flow.h asks for, then waits for all of them.
void launchAll(FlowRig& rig, ncclFlowProtocol protocol, std::function<void(int, FlowRank&, dim3)> const& launch)
{
    for(size_t r = 0; r < rig.ranks.size(); r++)
    {
        hipDeviceProp_t props{};
        ASSERT_EQ(hipSetDevice(static_cast<int>(r)), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, static_cast<int>(r)), hipSuccess);
        dim3 const block(props.warpSize * (kWorkerWarps + signalWarpsPerPart(protocol)));
        launch(static_cast<int>(r), rig.ranks[r], block);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
    }
    for(size_t r = 0; r < rig.ranks.size(); r++)
    {
        ASSERT_EQ(hipSetDevice(static_cast<int>(r)), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(rig.ranks[r].stream), hipSuccess);
    }
}

// Checks the first count elements of rank r's device buffer against expected.
template <typename T>
void expectBuffer(int r, void const* buffer, size_t count, std::function<T(size_t)> const& expected,
                  char const* what)
{
    std::vector<T> host(count);
    ASSERT_EQ(hipSetDevice(r), hipSuccess);
    ASSERT_EQ(hipMemcpy(host.data(), buffer, count * sizeof(T), hipMemcpyDeviceToHost), hipSuccess);
    size_t mismatches = 0;
    size_t first      = 0;
    for(size_t i = 0; i < count; i++)
    {
        if(!(host[i] == expected(i)))
        {
            first = mismatches++ == 0 ? i : first;
        }
    }
    EXPECT_EQ(mismatches, 0u) << "rank " << r << ": " << what << "; first bad element " << first;
}

// One launch of exchangeKernel: the instantiation, and how many chunks of how many ints it moves.
struct ExchangeRound
{
    void (*kernel)(ncclDevComm_t, ncclWindow_t, int*, int*, int, uint32_t, uint64_t);
    ncclFlowProtocol protocol;
    int              nChunks;
    int              chunkElts;
};

template <ncclFlowProtocol Protocol, int NSlices>
ExchangeRound exchangeRound(int nChunks)
{
    return {exchangeKernel<Protocol, NSlices>, Protocol, nChunks, chunkElts<int>(Protocol, NSlices)};
}

// Runs the rounds in turn on one rig and the next part of the buffers, so each launch resumes the
// state the last one closed.
void runExchangeRounds(std::vector<ExchangeRound> const& rounds)
{
    size_t nElts = 0;
    for(ExchangeRound const& round : rounds)
    {
        nElts += round.nChunks * round.chunkElts;
    }
    withRig(2, 1, nElts, [&](FlowRig& rig) {
        size_t offset = 0;
        for(size_t i = 0; i < rounds.size(); i++)
        {
            ExchangeRound const& round = rounds[i];
            ASSERT_NO_FATAL_FAILURE(launchAll(rig, round.protocol, [&](int, FlowRank& rank, dim3 block) {
                hipLaunchKernelGGL(round.kernel, dim3(1), block, 0, rank.stream, rank.devComm, rank.flowWindow,
                                   rank.input + offset, rank.output + offset, round.nChunks,
                                   static_cast<uint32_t>(i + 1), 2 * rig.ticksPerMs);
            }));
            offset += round.nChunks * round.chunkElts;
        }
        for(int r = 0; r < 2; r++)
        {
            expectBuffer<int>(r, rig.ranks[r].output, nElts, [r](size_t i) { return inputValue(1 - r, i); },
                              "peer input not received over LSA Flow");
        }
    });
}

template <ncclFlowProtocol Protocol>
void runExchangeTest()
{
    runExchangeRounds({exchangeRound<Protocol, kSlices>(kChunks), exchangeRound<Protocol, kSlices>(kChunks)});
}

template <ncclFlowProtocol Protocol>
void runBackpressureTest()
{
    constexpr int kDelayMs = 20;
    withRig(2, 1, kChunks * chunkElts<int>(Protocol), [](FlowRig& rig) {
        uint64_t* stamps = nullptr;
        auto      free   = RCCLTestGuards::makeScopeGuard([&]() { (void)hipFree(stamps); });
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&stamps), kChunks * sizeof(uint64_t)), hipSuccess);
        uint64_t const delayTicks = rig.ticksPerMs * kDelayMs;
        ASSERT_NO_FATAL_FAILURE(launchAll(rig, Protocol, [&](int, FlowRank& rank, dim3 block) {
            hipLaunchKernelGGL((sendRecvKernel<int, Protocol>), dim3(1), block, 0, rank.stream, rank.devComm,
                               rank.flowWindow, rank.input, rank.output, static_cast<int>(rig.nElts), 1u,
                               delayTicks, stamps);
        }));
        expectBuffer<int>(1, rig.ranks[1].output, rig.nElts, [](size_t i) { return inputValue(0, i); },
                          "rank 0's input not received after the delay");

        std::vector<uint64_t> host(kChunks);
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        ASSERT_EQ(hipMemcpy(host.data(), stamps, kChunks * sizeof(uint64_t), hipMemcpyDeviceToHost), hipSuccess);
        // One FIFO holds kSlices chunks. The next send needs credit the receiver returns only after its delay.
        uint64_t const fill  = host[kSlices - 1] - host[0];
        uint64_t const stall = host[kSlices] - host[kSlices - 1];
        EXPECT_GE(stall, delayTicks * 4 / 5) << "the sender did not wait for credit after filling the FIFO";
        EXPECT_LT(fill, stall) << "the sender stalled before the FIFO was full";
    });
}

// Rank 0 sends 2 chunks + 3 of T from element 1 (misaligned under 4 bytes), ending mid-slice and
// mid-line. Other output bytes must stay zero.
template <typename T, ncclFlowProtocol Protocol>
void expectTypedTransfer(FlowRig& rig, uint32_t epoch)
{
    int const    nElts = 2 * chunkElts<T>(Protocol) + 3;
    size_t const bytes = rig.nElts * sizeof(int);
    ASSERT_EQ(hipSetDevice(1), hipSuccess);
    ASSERT_EQ(hipMemset(rig.ranks[1].output, 0, bytes), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(launchAll(rig, Protocol, [&](int, FlowRank& rank, dim3 block) {
        hipLaunchKernelGGL((sendRecvKernel<T, Protocol>), dim3(1), block, 0, rank.stream, rank.devComm,
                           rank.flowWindow, reinterpret_cast<T*>(rank.input) + 1,
                           reinterpret_cast<T*>(rank.output) + 1, nElts, epoch, uint64_t{0},
                           static_cast<uint64_t*>(nullptr));
    }));
    std::vector<char> input(bytes);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ASSERT_EQ(hipMemcpy(input.data(), rig.ranks[0].input, bytes, hipMemcpyDeviceToHost), hipSuccess);
    std::string const what = std::to_string(sizeof(T)) + "-byte elements: wrong bytes in or around the received range";
    expectBuffer<char>(1, rig.ranks[1].output, bytes, [&](size_t b) {
        return b >= sizeof(T) && b < (nElts + 1) * sizeof(T) ? input[b] : char{0};
    }, what.c_str());
}

template <ncclFlowProtocol Protocol>
void runTypedTest()
{
    withRig(2, 1, 2 * chunkElts<int>(ncclFlowProtocolSimple) + 16, [](FlowRig& rig) {
        ASSERT_NO_FATAL_FAILURE((expectTypedTransfer<uint8_t, Protocol>(rig, 1)));
        ASSERT_NO_FATAL_FAILURE((expectTypedTransfer<__half, Protocol>(rig, 2)));
        ASSERT_NO_FATAL_FAILURE((expectTypedTransfer<int64_t, Protocol>(rig, 3)));
    });
}

template <ncclFlowProtocol Protocol>
void runStarTest()
{
    withRig(kStarRanks, kStarMaxPeers, kChunks * chunkElts<int>(Protocol), [](FlowRig& rig) {
        ASSERT_NO_FATAL_FAILURE(launchAll(rig, Protocol, [](int, FlowRank& rank, dim3 block) {
            hipLaunchKernelGGL(starKernel<Protocol>, dim3(1), block, 0, rank.stream, rank.devComm, rank.flowWindow,
                               rank.input, rank.output);
        }));
        auto sum = [](size_t i) {
            int total = 0;
            for(int r = 0; r < kStarRanks; r++)
            {
                total += inputValue(r, i);
            }
            return total;
        };
        for(int r = 0; r < kStarRanks; r++)
        {
            expectBuffer<int>(r, rig.ranks[r].output, rig.nElts, sum,
                              "multi-peer reduce and broadcast through the root");
        }
    });
}

void runDirectTest()
{
    withRig(2, 1, kChunks * chunkElts<int>(ncclFlowProtocolSimple), [](FlowRig& rig) {
        // Rank 1 only receives, so its input buffer holds the in-kernel copies.
        ASSERT_NO_FATAL_FAILURE(launchAll(rig, ncclFlowProtocolSimple, [&](int, FlowRank& rank, dim3 block) {
            hipLaunchKernelGGL(directKernel, dim3(1), block, 0, rank.stream, rank.devComm, rank.flowWindow,
                               rank.inputWindow, rank.outputWindow, rank.input, 2 * rig.ticksPerMs,
                               rig.ticksPerMs / 10);
        }));
        expectBuffer<int>(1, rig.ranks[1].input, rig.nElts, [](size_t i) { return inputValue(0, i); },
                          "rank 1 did not see rank 0's chunk in its output once process() returned");
        expectBuffer<char>(1, rig.ranks[1].flow, channelBytes(1), [](size_t) { return char{0}; },
                           "a direct transfer wrote the receive FIFO");
    });
}

bool firstGpusShareP2p(int nRanks)
{
    for(int src = 0; src < nRanks; src++)
    {
        for(int dst = 0; dst < nRanks; dst++)
        {
            int canAccess = 0;
            if(src != dst && (hipDeviceCanAccessPeer(&canAccess, src, dst) != hipSuccess || !canAccess))
            {
                return false;
            }
        }
    }
    return true;
}

// The gate runs in the child too, which may see other GPUs. The child hands every skip to the parent
// through the skip file, and the parent skips with that reason.
void runIsolatedFlowTest(char const* name, int nRanks, std::function<void()> const& body)
{
    int         gpuCount = 0;
    std::string gate;
    if(hipGetDeviceCount(&gpuCount) != hipSuccess || gpuCount < nRanks)
    {
        gate = "This test requires at least " + std::to_string(nRanks) + " visible GPUs.";
    }
    else if(!firstGpusShareP2p(nRanks))
    {
        gate = "This test requires direct P2P access between the first " + std::to_string(nRanks) + " GPUs.";
    }
    if(!gate.empty())
    {
        SkipOrHandToParent(kSkipEnvVar, gate);
        return;
    }
    std::string const skipFile = std::string("/tmp/rccl_flow_skip_") + std::to_string(getpid());
    std::remove(skipFile.c_str());
    // Loopback bootstrap, as in DeviceApiTests.cpp.
    RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig(name, body)
                           .withEnvironment({{"NCCL_CUMEM_ENABLE", "1"},
                                             {"NCCL_WIN_ENABLE", "1"},
                                             {"NCCL_SOCKET_IFNAME", "lo"},
                                             {kSkipEnvVar, skipFile}})
                           .withTimeout(std::chrono::seconds(60))
                           .withNumGpus(nRanks));
    std::string const reason = TakeHandedSkip(skipFile);
    if(!reason.empty())
    {
        GTEST_SKIP() << reason;
    }
}

} // namespace

TEST(DeviceApiFlow, LsaSimpleExchange)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaSimpleExchange", 2, runExchangeTest<ncclFlowProtocolSimple>);
}

TEST(DeviceApiFlow, LsaLLExchange)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaLLExchange", 2, runExchangeTest<ncclFlowProtocolLL>);
}

// One-step Simple slices leave the step mid-slice for LL to realign; LL then resumes its flags, and
// the last Simple launch the shared step.
TEST(DeviceApiFlow, LsaResumeAcrossProtocols)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaResumeAcrossProtocols", 2, [] {
        runExchangeRounds({exchangeRound<ncclFlowProtocolSimple, 8>(3), exchangeRound<ncclFlowProtocolLL, kSlices>(1),
                           exchangeRound<ncclFlowProtocolLL, kSlices>(1),
                           exchangeRound<ncclFlowProtocolSimple, kSlices>(2)});
    });
}

TEST(DeviceApiFlow, LsaSimpleBackpressure)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaSimpleBackpressure", 2, runBackpressureTest<ncclFlowProtocolSimple>);
}

TEST(DeviceApiFlow, LsaLLBackpressure)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaLLBackpressure", 2, runBackpressureTest<ncclFlowProtocolLL>);
}

TEST(DeviceApiFlow, LsaSimpleTypedTails)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaSimpleTypedTails", 2, runTypedTest<ncclFlowProtocolSimple>);
}

TEST(DeviceApiFlow, LsaLLTypedTails)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaLLTypedTails", 2, runTypedTest<ncclFlowProtocolLL>);
}

TEST(DeviceApiFlow, LsaSimpleMultiPeerReduce)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaSimpleMultiPeerReduce", kStarRanks, runStarTest<ncclFlowProtocolSimple>);
}

TEST(DeviceApiFlow, LsaLLMultiPeerReduce)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaLLMultiPeerReduce", kStarRanks, runStarTest<ncclFlowProtocolLL>);
}

TEST(DeviceApiFlow, LsaSimpleDirect)
{
    runIsolatedFlowTest("DeviceApiFlow.LsaSimpleDirect", 2, runDirectTest);
}

} // namespace RcclUnitTesting
