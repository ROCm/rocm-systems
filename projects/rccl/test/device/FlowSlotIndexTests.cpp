/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Flow FIFO slots, slices and connection indices (NCCL 2.32.6, "Flow: distinguish FIFO slots, slices and peer
// indices"). A connection FIFO has ncclFlowFifoSlots physical slots of stepSize bytes: Simple and LL128 take the
// slot from the shared step (step % ncclFlowFifoSlots, step advancing by sliceSteps = ncclFlowFifoSlots / nSlices),
// LL takes its slice from its own 32-bit llStep (llStep % nSlices). A connection index selects the FIFO and state
// of a persistent connection; the world rank only selects whose window they live in.

#ifndef __CUDACC_EXTENDED_LAMBDA__
#define __CUDACC_EXTENDED_LAMBDA__ 1 // ncclFlowConnection and ncclFlowProcessor are only defined with it
#endif

#include "DeviceTestBase.hpp"

#include "nccl_device.h"

namespace
{
constexpr size_t kStepSize = 64;
constexpr int kParts = 2, kMaxPeers = 3, kChannels = 2;
constexpr int kStatesPerChannel = 8; // wider than kParts * kMaxPeers, so the channel stride is visible
constexpr size_t kChannelSize = (size_t)kParts * kMaxPeers * ncclFlowFifoSlots * kStepSize;
constexpr size_t kStateBase = kChannels * kChannelSize;
constexpr int kSteps = 3 * ncclFlowFifoSlots;
constexpr uint64_t kSeedStep = (1ull << 32) + 3;
constexpr uint32_t kSeedLlStep = 0xFFFFFFFEu; // wraps after two slices

template <ncclFlowProtocol P>
__global__ void kernelSliceOffsets(ncclDevComm comm, ncclSymPtr<char> fifo, ncclSymPtr<ncclFlowConnState> state,
                                   int nSlices, uint64_t* out)
{
  ncclLsaFlowConn<P> conn(comm, fifo, state, /*peer=*/0, nSlices, kStepSize, ncclFlowTypeRecv, /*recvPost=*/false);
  for (int i = 0; i < kSteps; i++) out[i] = (char*)conn.advanceSlice() - fifo.localPtr();
  out[kSteps]     = conn.step;
  out[kSteps + 1] = conn.llStep;
}

// Send connection: FIFO and peer signal are only addressed, never dereferenced, so peers may sit 4 GiB apart.
template <ncclFlowProtocol P>
__global__ void kernelConstruct(ncclDevComm comm, ncclFlowConfig<0> config, int peer, int index, int channel,
                                int part, uint64_t* out)
{
  ncclFlowConnection<0, P> conn;
  conn.construct(comm, config, peer, index, kMaxPeers, channel, kParts, part, ncclFlowTypeSend, /*waitRole=*/false,
                 /*recvPost=*/false);
  ncclLsaFlowConn<P> const& lsa = conn.storage.lsa;
  uint64_t const v[] = {(uint64_t)lsa.fifo, (uint64_t)lsa.peerSignal, (uint64_t)lsa.localSignal, lsa.stepSize,
                        lsa.step};
  for (int i = 0; i < 5; i++) out[i] = v[i];
}

// Never launched: compile coverage of the renamed processor API (SlicesPerChunk, sendIndices/recvIndices, nSlices,
// advanceSlice) on AMD. LL128 process() is a static_assert on AMD (flow__ll128_funcs.h), so only its constructor.
struct NullOps {
  template <typename T, typename RedOp, int MaxSrcs, int MaxDsts, typename SrcFn, typename DstFn>
  __device__ void reduceCopy(int, int, int, SrcFn, int, DstFn, RedOp const&, int) const {}
  template <typename RedOp>
  __device__ uint64_t reducePacked(RedOp const&, uint64_t a, uint64_t) const { return a; }
};
struct NullRedOp {};

template <ncclFlowProtocol P, int SlicesPerChunk>
__global__ void compileProcessor(ncclDevComm comm, ncclFlowConfig<0> config, float* data)
{
  __shared__ ncclFlowShmem shmem;
  int const peers[kMaxPeers]   = {3, 1, 2};
  int const indices[kMaxPeers] = {2, 0, 1};
  ncclFlowProcessor<0, SlicesPerChunk, kMaxPeers, P, NullOps> flow(NullOps{}, comm, config, peers, kMaxPeers, peers,
                                                                   kMaxPeers, /*channelId=*/1, 2 * kParts, shmem,
                                                                   kParts, 0, 1, indices, indices);
  if constexpr (P != ncclFlowProtocolLL128) {
    auto fn = [=] __device__(int) { return data; };
    flow.process(ncclFlowSend{}, ncclFlowRecv{}, ncclSymPtr<float>{}, ncclSymPtr<float>{}, fn, 1, fn, 1, NullRedOp{},
                 16);
  }
  flow.close();
}
template __global__ void compileProcessor<ncclFlowProtocolSimple, 1>(ncclDevComm, ncclFlowConfig<0>, float*);
template __global__ void compileProcessor<ncclFlowProtocolSimple, 2>(ncclDevComm, ncclFlowConfig<0>, float*);
template __global__ void compileProcessor<ncclFlowProtocolSimple, 4>(ncclDevComm, ncclFlowConfig<0>, float*);
template __global__ void compileProcessor<ncclFlowProtocolLL, 1>(ncclDevComm, ncclFlowConfig<0>, float*);
template __global__ void compileProcessor<ncclFlowProtocolLL128, 1>(ncclDevComm, ncclFlowConfig<0>, float*);
} // namespace

// Every member of the LSA-only adapter and of the adapter with the GIN proxy backend genk uses, which in turn
// instantiates every ncclLsaFlowConn and ncclGinFlowConn member.
constexpr unsigned kGinProxyMask = 1u << (unsigned)NCCL_NET_DEVICE_GIN_PROXY;
template struct ncclFlowConnection<0, ncclFlowProtocolSimple>;
template struct ncclFlowConnection<0, ncclFlowProtocolLL>;
template struct ncclFlowConnection<0, ncclFlowProtocolLL128>;
template struct ncclFlowConnection<kGinProxyMask, ncclFlowProtocolSimple>;
template struct ncclFlowConnection<kGinProxyMask, ncclFlowProtocolLL>;
template struct ncclFlowConnection<kGinProxyMask, ncclFlowProtocolLL128>;

namespace RcclUnitTesting
{
namespace
{

class FlowSlotIndexTest : public DeviceTestBase
{
protected:
  DeviceBuffer<char> backing{kStateBase + kChannels * kStatesPerChannel * sizeof(ncclFlowConnState)};
  DeviceBuffer<int> peerDelta4G{4};
  DeviceBuffer<ncclWindow_vidmem> win{1};
  DeviceBuffer<uint32_t> abortFlag{1};
  DeviceBuffer<uint64_t> out{kSteps + 2};
  ncclDevComm comm{};

  void SetUp() override
  {
    DeviceTestBase::SetUp();
    backing.zero();
    peerDelta4G.copyFrom(std::vector<int>{0, 1, 2, 3}); // rank r's window sits r * 4 GiB above rank 0's
    abortFlag.upload(1);
    ncclWindow_vidmem hostWin{};
    hostWin.lsaFlatBase    = backing.ptr;
    hostWin.lsaPeerDelta4G = peerDelta4G.ptr;
    win.copyFrom(&hostWin, 1);
    comm.abortFlag = abortFlag.ptr;
  }

  void writeState(int index, ncclFlowConnState const& s)
  {
    HIP_CHECK(hipMemcpy(backing.ptr + kStateBase + index * sizeof(s), &s, sizeof(s), hipMemcpyHostToDevice));
  }

  template <ncclFlowProtocol P>
  void checkSliceOffsets(int nSlices)
  {
    ncclFlowConnState s{};
    s.step[ncclFlowTypeRecv]   = kSeedStep;
    s.llStep[ncclFlowTypeRecv] = kSeedLlStep;
    writeState(0, s);
    ncclSymPtr<ncclFlowConnState> const state(win.ptr, kStateBase);
    kernelSliceOffsets<P><<<1, 1>>>(comm, ncclSymPtr<char>(win.ptr, 0), state, nSlices, out.ptr);
    syncAndCheck();
    std::vector<uint64_t> got = out.copyTo();
    uint64_t const sliceSteps = ncclFlowFifoSlots / nSlices;
    uint64_t const step0      = (kSeedStep + sliceSteps - 1) / sliceSteps * sliceSteps;
    for (int i = 0; i < kSteps; i++) {
      uint64_t const slot = P == ncclFlowProtocolLL ? (uint32_t)(kSeedLlStep + i) % nSlices * sliceSteps
                                                    : (step0 + i * sliceSteps) % ncclFlowFifoSlots;
      EXPECT_EQ(got[i], slot * kStepSize) << "protocol " << P << " nSlices " << nSlices << " slice " << i;
    }
    EXPECT_EQ(got[kSteps], step0 + kSteps * sliceSteps) << "protocol " << P << " nSlices " << nSlices;
    EXPECT_EQ(got[kSteps + 1], P == ncclFlowProtocolLL ? (uint32_t)(kSeedLlStep + kSteps) : kSeedLlStep);
  }
};

// Simple and LL128 address physical slots from the shared step; LL addresses slices from llStep, across FIFO
// wraps, the 2^32 step boundary and the uint32 llStep wrap.
TEST_F(FlowSlotIndexTest, SlotFollowsStepAndLlSliceFollowsLlStep)
{
  for (int nSlices : {1, 2, 4, 8}) {
    checkSliceOffsets<ncclFlowProtocolSimple>(nSlices);
    checkSliceOffsets<ncclFlowProtocolLL128>(nSlices);
    checkSliceOffsets<ncclFlowProtocolLL>(nSlices);
  }
}

// construct(): the connection index (not the rank) picks the FIFO region and state entry; the rank (not the
// index) picks the peer window. Peer ranks differ from their connection indices and are non-zero.
TEST_F(FlowSlotIndexTest, ConnectionIndexSelectsFifoAndStateWhileRankSelectsPeer)
{
  for (int i = 0; i < kChannels * kStatesPerChannel; i++) {
    ncclFlowConnState s{};
    s.step[ncclFlowTypeSend] = ncclFlowFifoSlots * (100 + i);
    writeState(i, s);
  }
  ncclFlowConfig<0> config{};
  config.recvBuffer           = ncclSymPtr<char>(win.ptr, 0);
  config.connState            = ncclSymPtr<ncclFlowConnState>(win.ptr, kStateBase);
  config.channelSize          = kChannelSize;
  config.nSlices              = 4;
  config.connStatesPerChannel = kStatesPerChannel;
  uint64_t const base = (uint64_t)backing.ptr;
  struct { int peer, index, channel, part; } const cases[] = {{3, 1, 1, 1}, {2, 0, 1, 0}, {1, 2, 0, 1}, {0, 2, 1, 1}};
  for (auto const& c : cases) {
    kernelConstruct<ncclFlowProtocolSimple><<<1, 1>>>(comm, config, c.peer, c.index, c.channel, c.part, out.ptr);
    syncAndCheck();
    std::vector<uint64_t> got = out.copyTo();
    int const connection    = c.part * kMaxPeers + c.index;
    int const state         = c.channel * kStatesPerChannel + connection;
    uint64_t const peerBase = base + ((uint64_t)c.peer << 32);
    uint64_t const signal   = kStateBase + state * sizeof(ncclFlowConnState) + offsetof(ncclFlowConnState, signal);
    EXPECT_EQ(got[0], peerBase + c.channel * kChannelSize + connection * ncclFlowFifoSlots * kStepSize) << c.peer;
    EXPECT_EQ(got[1], peerBase + signal + ncclFlowTypeRecv * sizeof(uint64_t)) << c.peer;
    EXPECT_EQ(got[2], base + signal + ncclFlowTypeSend * sizeof(uint64_t)) << c.peer;
    EXPECT_EQ(got[3], kStepSize);
    EXPECT_EQ(got[4], (uint64_t)ncclFlowFifoSlots * (100 + state)) << c.peer;
  }
}

} // namespace
} // namespace RcclUnitTesting
