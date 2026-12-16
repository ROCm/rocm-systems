/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/broadcast/dda_broadcast_ipc.cu: rank-uniform eligibility, the grid,
// the per-rank aligned or bytewise kernel, the staging bank pick and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "../common/DdaIpcTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_BROADCAST_IPC_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using dda::common::IpcGpuBarrier;
using nccl_dda_detail::DdaIpcBarrierState;
using RcclUnitTesting::DdaIpcMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
void* const kStagingBankPeerPtrsDev = reinterpret_cast<void*>(0xBA0);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
constexpr int kRank = 5;
constexpr int kOtherRoot = 2;
constexpr size_t kKiB = 1024;

template <bool kBanked, bool kAligned>
const void* Kernel() {
  return KernelPtr(&ddaBroadcastIpcSimple<kBanked, kAligned>);
}

void* Addr(uintptr_t a) { return reinterpret_cast<void*>(a); }

std::pair<unsigned, unsigned> DefaultGeom(size_t bytes) {
  const auto geom = nccl_dda_detail::ddaIpcSimpleGeom(bytes, 1);
  return {geom.first.x, geom.second.x};
}

class DdaBroadcastIpcMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    comm().ddaIpcBarrierState = barrier_;
    comm().rank = kRank;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t count, ncclDataType_t datatype = ncclInt8) {
    return ncclBroadcastDdaIpcEligible(mock_.get(), count, datatype);
  }

  // One launch of count int8 elements; checks it is the only one and that the reported blocks match its grid.
  const DdaLaunch& RunOne(int root, size_t count, const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    g_ddaLaunches.clear();
    comm().addonStopEvent = kStopEvent;
    EXPECT_EQ(ncclBroadcastDdaIpc(sendbuff, recvbuff, count, ncclInt8, root, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(ncclBroadcastDdaIpcBlocks(mock_.get(), count, ncclInt8), g_ddaLaunches.at(0).grid.x);
    return g_ddaLaunches.at(0);
  }

  DdaIpcMockComm mock_;
  DdaIpcBarrierState* const barrier_ = SharedBarrierState<DdaIpcBarrierState>(0xa5);
};

TEST_F(DdaBroadcastIpcMicrotest, Eligible_BaselineWholeLines) {
  EXPECT_TRUE(Eligible(16));
  EXPECT_TRUE(Eligible(4, ncclFloat32));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  EXPECT_TRUE(Eligible(2, ncclFloat64));
}

TEST_F(DdaBroadcastIpcMicrotest, Eligible_NeedsASingleNodeOfEightRanks) {
  EXPECT_FALSE(ncclBroadcastDdaIpcEligible(nullptr, 16, ncclInt8));
  comm().nNodes = 2;
  EXPECT_FALSE(Eligible(16));
  comm().nNodes = 1;
  comm().nRanks = 7;
  EXPECT_FALSE(Eligible(16));
  comm().nRanks = 9;
  EXPECT_FALSE(Eligible(16));
  comm().nRanks = 8;
  EXPECT_TRUE(Eligible(16));
}

TEST_F(DdaBroadcastIpcMicrotest, Eligible_EachMissingIpcResourceRejects) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaIpcBarrierState = missing == 1 ? nullptr : barrier_;
    comm().ddaScratch = missing == 2 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 3 ? nullptr : comm().ddaPeerPtrsDev;
    EXPECT_FALSE(Eligible(16)) << "missing resource " << missing;
  }
}

TEST_F(DdaBroadcastIpcMicrotest, Eligible_ZeroCountAndUnknownTypeReject) {
  EXPECT_FALSE(Eligible(0));
  EXPECT_FALSE(Eligible(0, ncclFloat32));
  EXPECT_FALSE(Eligible(16, ncclNumTypes));
}

// The kernel moves whole 16 B lines, so a message that ends inside one goes elsewhere: no store past recvbuff.
TEST_F(DdaBroadcastIpcMicrotest, Eligible_MessageMustBeWholeSixteenByteLines) {
  EXPECT_FALSE(Eligible(8));
  EXPECT_FALSE(Eligible(15));
  EXPECT_TRUE(Eligible(16));
  EXPECT_FALSE(Eligible(17));
  EXPECT_FALSE(Eligible(24));
  EXPECT_TRUE(Eligible(32));
  EXPECT_FALSE(Eligible(4, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_FALSE(Eligible(12, ncclBfloat16));
  EXPECT_FALSE(Eligible(2, ncclFloat32));
  EXPECT_FALSE(Eligible(6, ncclFloat32));
  EXPECT_TRUE(Eligible(8, ncclFloat32));
  EXPECT_FALSE(Eligible(1, ncclFloat64));
}

// The whole message stages in the root's scratch, so it must fit ddaScratchBytes in bytes, not elements.
TEST_F(DdaBroadcastIpcMicrotest, Eligible_MessageMustFitTheScratch) {
  comm().ddaScratchBytes = 64;
  EXPECT_TRUE(Eligible(64));
  EXPECT_FALSE(Eligible(80));
  EXPECT_TRUE(Eligible(16, ncclFloat32));
  EXPECT_FALSE(Eligible(20, ncclFloat32));
  comm().ddaScratchBytes = 63;
  EXPECT_FALSE(Eligible(64));
  EXPECT_TRUE(Eligible(48));
}

TEST_F(DdaBroadcastIpcMicrotest, Blocks_NoTableIsTheIpcSimpleGridForTheMessage) {
  const std::pair<size_t, unsigned> cases[] = {
      {16, 1}, {8 * kKiB, 1}, {16 * kKiB, 2}, {64 * kKiB, 8}, {128 * kKiB, 16}, {256 * kKiB, 24}};
  for (const auto& [bytes, blocks] : cases) {
    EXPECT_EQ(ncclBroadcastDdaIpcBlocks(mock_.get(), bytes, ncclInt8), blocks) << "bytes " << bytes;
    EXPECT_EQ(DefaultGeom(bytes).first, blocks) << "bytes " << bytes;
  }
  // Keyed on bytes, not elements.
  EXPECT_EQ(ncclBroadcastDdaIpcBlocks(mock_.get(), 32 * kKiB, ncclFloat32), 16u);
}

// The rule keys on the message bytes; a blocks-0 rule and sizes past the last rule keep the IPC Simple grid.
TEST_F(DdaBroadcastIpcMicrotest, Launch_GeomRuleKeysOnTheMessageBytes) {
  const rcclArchThresholds table = IpcGeomTable(ncclFuncBroadcast, {{64 * kKiB, 0, 0}, {256 * kKiB, 8, 512}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm* c) {
    EXPECT_EQ(c, mock_.get());
    return &table;
  };
  const std::pair<size_t, std::pair<unsigned, unsigned>> cases[] = {{32 * kKiB, DefaultGeom(32 * kKiB)},
                                                                    {64 * kKiB, DefaultGeom(64 * kKiB)},
                                                                    {128 * kKiB, {8, 512}},
                                                                    {256 * kKiB, {8, 512}},
                                                                    {256 * kKiB + 16, DefaultGeom(256 * kKiB + 16)}};
  for (const auto& [bytes, want] : cases) {
    const DdaLaunch& launch = RunOne(kRank, bytes);
    EXPECT_EQ(std::make_pair(launch.grid.x, launch.block.x), want) << "bytes " << bytes;
  }
  EXPECT_EQ(ncclBroadcastDdaIpcBlocks(mock_.get(), 32 * kKiB, ncclFloat32), 8u);
}

TEST_F(DdaBroadcastIpcMicrotest, Launch_GeomRuleIsClamped) {
  rcclArchThresholds table{};
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  const std::pair<rcclDdaIpcGeomRule, std::pair<unsigned, unsigned>> cases[] = {
      {{1 * kKiB, 48, 512}, {24, 512}}, {{1 * kKiB, 1, 1024}, {1, 512}}, {{1 * kKiB, 1, 191}, {1, 128}},
      {{1 * kKiB, 1, 1}, {1, 64}}};
  for (const auto& [rule, want] : cases) {
    table = IpcGeomTable(ncclFuncBroadcast, {rule});
    const DdaLaunch& launch = RunOne(kRank, 1 * kKiB);
    EXPECT_EQ(std::make_pair(launch.grid.x, launch.block.x), want) << rule.blocks << " x " << rule.threads;
  }
}

// The shipped tables: 8 blocks at 128K and 256K on both; gfx950 runs 1 KiB on 128 threads, gfx942 on the default.
TEST_F(DdaBroadcastIpcMicrotest, Launch_ShippedTablesTuneTheWindow) {
  struct Case {
    const char* arch;
    size_t bytes;
    std::pair<unsigned, unsigned> want;
  };
  const Case cases[] = {
      {"gfx942", 1 * kKiB, DefaultGeom(1 * kKiB)}, {"gfx942", 64 * kKiB, DefaultGeom(64 * kKiB)},
      {"gfx942", 128 * kKiB, {8, 512}},           {"gfx942", 256 * kKiB, {8, 512}},
      {"gfx950", 1 * kKiB, {1, 128}},             {"gfx950", 2 * kKiB, DefaultGeom(2 * kKiB)},
      {"gfx950", 128 * kKiB, {8, 512}},           {"gfx950", 256 * kKiB, {8, 512}}};
  for (const Case& c : cases) {
    const rcclArchThresholds* table = rcclGetArchThresholds(c.arch);
    ASSERT_NE(table, nullptr) << c.arch;
    g_rcclDdaIpcGeomTable = [table](const ncclComm*) { return table; };
    const DdaLaunch& launch = RunOne(kRank, c.bytes);
    EXPECT_EQ(std::make_pair(launch.grid.x, launch.block.x), c.want) << c.arch << " bytes " << c.bytes;
  }
}

TEST_F(DdaBroadcastIpcMicrotest, Launch_PassesBuffersBytesRanksPeersAndBarrier) {
  const DdaLaunch& launch = RunOne(kOtherRoot, 64);
  EXPECT_EQ(launch.kernel, (Kernel<false, true>()));
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  ASSERT_EQ(launch.args.size(), 7u);
  EXPECT_EQ(launch.Arg<const int8_t*>(0), kSendbuff);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<size_t>(2), 64u);
  EXPECT_EQ(launch.Arg<int>(3), kRank);
  EXPECT_EQ(launch.Arg<int>(4), kOtherRoot);
  EXPECT_EQ(launch.Arg<int8_t**>(5), comm().ddaPeerPtrsDev);
  EXPECT_TRUE(SameBarrier(launch.Arg<IpcGpuBarrier>(6), barrier_->barrierHost));
  // Keyed on bytes: 16 floats are 64 bytes.
  g_ddaLaunches.clear();
  ASSERT_EQ(ncclBroadcastDdaIpc(kSendbuff, kRecvbuff, 16, ncclFloat32, kOtherRoot, mock_.get(), kStream), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].Arg<size_t>(2), 64u);
}

// Only the root reads send, so a non-root picks the 16 B instance on recv alone, even with a null or odd send.
TEST_F(DdaBroadcastIpcMicrotest, Launch_AlignedInstanceFollowsTheBuffersThisRankTouches) {
  EXPECT_EQ(RunOne(kRank, 64).kernel, (Kernel<false, true>()));
  EXPECT_EQ(RunOne(kRank, 64, Addr(0x1008), kRecvbuff).kernel, (Kernel<false, false>()));
  EXPECT_EQ(RunOne(kRank, 64, kSendbuff, Addr(0x2004)).kernel, (Kernel<false, false>()));
  EXPECT_EQ(RunOne(kOtherRoot, 64, Addr(0x1001), kRecvbuff).kernel, (Kernel<false, true>()));
  EXPECT_EQ(RunOne(kOtherRoot, 64, nullptr, kRecvbuff).kernel, (Kernel<false, true>()));
  EXPECT_EQ(RunOne(kOtherRoot, 64, kSendbuff, Addr(0x2002)).kernel, (Kernel<false, false>()));
  // In place, the root's send is its recv.
  EXPECT_EQ(RunOne(kRank, 64, kRecvbuff, kRecvbuff).kernel, (Kernel<false, true>()));
  EXPECT_EQ(RunOne(kRank, 64, Addr(0x2008), Addr(0x2008)).kernel, (Kernel<false, false>()));
}

// A message that fits a bank stages in this call's bank; a larger one runs unbanked on the scratch table.
TEST_F(DdaBroadcastIpcMicrotest, Launch_MessageThatFitsABankIsBanked) {
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(1024, kStagingBankPeerPtrsDev);
  const DdaLaunch& banked = RunOne(kRank, 1024);
  EXPECT_EQ(banked.kernel, (Kernel<true, true>()));
  EXPECT_EQ(banked.Arg<int8_t**>(5), kStagingBankPeerPtrsDev);
  EXPECT_TRUE(SameBarrier(banked.Arg<IpcGpuBarrier>(6), comm().ddaIpcBarrierState->barrierHost));
  EXPECT_EQ(RunOne(kOtherRoot, 1024, kSendbuff, Addr(0x2004)).kernel, (Kernel<true, false>()));
  const DdaLaunch& unbanked = RunOne(kRank, 1040);
  EXPECT_EQ(unbanked.kernel, (Kernel<false, true>()));
  EXPECT_EQ(unbanked.Arg<int8_t**>(5), comm().ddaPeerPtrsDev);
}

TEST_F(DdaBroadcastIpcMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(ncclBroadcastDdaIpc(kSendbuff, kRecvbuff, 16, ncclInt8, kRank, mock_.get(), kStream),
            ncclUnhandledCudaError);
}

// ---- Two-phase kernel (ncclBroadcastDdaIpc2Phase): eligibility, the all-gather grid at one slice, the launch with
// its alignment variants, and the pipelined kernel from rcclDdaBcIpcPipeMinBytes() up.

// Bytes counted in int8, so the 128 B unit (8 slices of 16 B) reads directly.
static_assert(kDdaBcIpcGranuleBytes == 128, "the sizes below are written in 128 B units");
class DdaBroadcastIpc2PhaseMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    comm().ddaIpcBarrierState = barrier_;
    comm().rank = 6;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool BcEligible(size_t bytes) {
    return ncclBroadcastDdaIpc2PhaseEligible(mock_.get(), bytes, ncclInt8);
  }

  ncclResult_t BcRun(size_t bytes, int root, const void* send = kSendbuff, void* recv = kRecvbuff) {
    return ncclBroadcastDdaIpc2Phase(send, recv, bytes, ncclInt8, root, mock_.get(), kStream);
  }

  DdaIpcMockComm mock_;
  DdaIpcBarrierState* const barrier_ = SharedBarrierState<DdaIpcBarrierState>(0xa5);
};

template <bool kSendAligned, bool kRecvAligned>
const void* BcKernel() {
  return KernelPtr(&dda::common::ddaBroadcastIpc2Phase<int8_t, 8, kSendAligned, kRecvAligned>);
}

template <bool kSendAligned, bool kRecvAligned>
const void* BcPipeKernel() {
  return KernelPtr(&dda::common::ddaBroadcastIpcPipe<8, kSendAligned, kRecvAligned>);
}

// rcclDdaBcIpcPipeMinBytes() values: 0 keeps every size two-phase, 128 pipelines every eligible size.
constexpr size_t kPipeOff = 0;
constexpr size_t kPipeAll = 128;
void SetPipeMinBytes(size_t minBytes) {
  g_rcclDdaBcIpcPipeMinBytes = [minBytes](const ncclComm*) { return minBytes; };
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Eligible_WholeUnitsOfEightSlicesAnyDatatype) {
  EXPECT_TRUE(BcEligible(128));
  EXPECT_FALSE(BcEligible(0));
  EXPECT_FALSE(BcEligible(112));
  EXPECT_FALSE(BcEligible(128 + 16));
  EXPECT_TRUE(ncclBroadcastDdaIpc2PhaseEligible(mock_.get(), 32, ncclFloat32));
  EXPECT_TRUE(ncclBroadcastDdaIpc2PhaseEligible(mock_.get(), 16, ncclFloat64));
  EXPECT_FALSE(ncclBroadcastDdaIpc2PhaseEligible(nullptr, 128, ncclInt8));
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Eligible_WholeMessageMustFitScratch) {
  comm().ddaScratchBytes = 1024;
  EXPECT_TRUE(BcEligible(1024));
  EXPECT_FALSE(BcEligible(1024 + 128));
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Eligible_SingleNodeEightRanksWithEveryIpcResource) {
  comm().nNodes = 2;
  EXPECT_FALSE(BcEligible(128));
  comm().nNodes = 1;
  comm().nRanks = 4;
  EXPECT_FALSE(BcEligible(128));
  comm().nRanks = 8;
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaIpcBarrierState = missing == 3 ? nullptr : barrier_;
    EXPECT_FALSE(BcEligible(128)) << "missing resource " << missing;
    EXPECT_EQ(BcRun(128, 0), ncclInvalidUsage) << "missing resource " << missing;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

// The all-gather grid at one slice per rank, at most 24 blocks.
TEST_F(DdaBroadcastIpc2PhaseMicrotest, Blocks_AllGatherGridAtOneSlice) {
  const std::pair<size_t, unsigned> cases[] = {{128, 1}, {256 << 10, 4}, {1 << 20, 16}, {8 << 20, 24}};
  for (const auto& [bytes, blocks] : cases) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(nullptr, bytes, ncclInt8), blocks) << bytes;
    ASSERT_EQ(BcRun(bytes, 0), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].grid.x, blocks) << bytes;
  }
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Blocks_SizedOnBytesNotElements) {
  EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(nullptr, 64 << 10, ncclInt8), 1u);
  EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(nullptr, 64 << 10, ncclFloat32), 4u);
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Launch_SliceIsBytesNotElements) {
  ASSERT_EQ(ncclBroadcastDdaIpc2Phase(kSendbuff, kRecvbuff, 256, ncclFloat32, 3, mock_.get(), kStream), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].Arg<size_t>(2), 128u);
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Launch_LaunchErrorIsReportedByBothKernels) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  for (size_t pipeMin : {kPipeOff, kPipeAll}) {
    SetPipeMinBytes(pipeMin);
    EXPECT_EQ(BcRun(128, 0), ncclUnhandledCudaError) << pipeMin;
  }
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Launch_RejectsBadRootAndIneligibleSize) {
  EXPECT_EQ(BcRun(128, -1), ncclInvalidUsage);
  EXPECT_EQ(BcRun(128, 8), ncclInvalidUsage);
  EXPECT_EQ(BcRun(144, 0), ncclInvalidUsage);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Launch_PassesScratchBuffersSliceRankRootAndBarrier) {
  ASSERT_EQ(BcRun(1024, 3), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 7u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<size_t>(2), 128u);
  EXPECT_EQ(launch.Arg<const int8_t*>(3), kSendbuff);
  EXPECT_EQ(launch.Arg<int>(4), 6);
  EXPECT_EQ(launch.Arg<int>(5), 3);
  EXPECT_TRUE(SameBarrier(launch.Arg<IpcGpuBarrier>(6), barrier_->barrierHost));
}

// sendbuff alignment counts on the root only; recvbuff alignment on every rank. Same for both kernels.
TEST_F(DdaBroadcastIpc2PhaseMicrotest, Launch_VariantFollowsThisRanksBufferAlignment) {
  char* const odd = static_cast<char*>(kRecvbuff) + 4;
  const struct {
    int root;
    const void* send;
    void* recv;
    const void* kernel;
    const void* pipeKernel;
  } cases[] = {{6, kSendbuff, kRecvbuff, BcKernel<true, true>(), BcPipeKernel<true, true>()},
               {6, odd, kRecvbuff, BcKernel<false, true>(), BcPipeKernel<false, true>()},
               {6, kSendbuff, odd, BcKernel<true, false>(), BcPipeKernel<true, false>()},
               {6, odd, odd, BcKernel<false, false>(), BcPipeKernel<false, false>()},
               {0, odd, kRecvbuff, BcKernel<true, true>(), BcPipeKernel<true, true>()},
               {0, kSendbuff, odd, BcKernel<true, false>(), BcPipeKernel<true, false>()}};
  for (size_t pipeMin : {kPipeOff, kPipeAll}) {
    SetPipeMinBytes(pipeMin);
    for (const auto& c : cases) {
      g_ddaLaunches.clear();
      ASSERT_EQ(BcRun(128, c.root, c.send, c.recv), ncclSuccess);
      ASSERT_EQ(g_ddaLaunches.size(), 1u);
      EXPECT_EQ(g_ddaLaunches[0].kernel, pipeMin == kPipeOff ? c.kernel : c.pipeKernel)
        << "pipeMin " << pipeMin << " root " << c.root << " send " << c.send << " recv " << c.recv;
    }
  }
}

// Pipelined kernel from the min bytes up, on its fixed grid; below it, and with the min at 0, the two-phase grid.
TEST_F(DdaBroadcastIpc2PhaseMicrotest, Pipe_FromMinBytesUpOnItsGrid) {
  std::vector<const ncclComm*> asked;
  g_rcclDdaBcIpcPipeMinBytes = [&asked](const ncclComm* c) {
    asked.push_back(c);
    return size_t{2} << 20;
  };
  EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(mock_.get(), (2 << 20) - 128, ncclInt8), 24u);
  EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(mock_.get(), 2 << 20, ncclInt8), kDdaBcIpcPipeBlocks);
  EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(mock_.get(), 512 << 10, ncclFloat32), kDdaBcIpcPipeBlocks);
  ASSERT_FALSE(asked.empty());
  EXPECT_EQ(asked.back(), mock_.get());

  ASSERT_EQ(BcRun((2 << 20) - 128, 0), ncclSuccess);
  ASSERT_EQ(BcRun(2 << 20, 0), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 2u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, (BcKernel<true, true>()));
  EXPECT_EQ(g_ddaLaunches[1].kernel, (BcPipeKernel<true, true>()));
  EXPECT_EQ(g_ddaLaunches[1].grid.x, kDdaBcIpcPipeBlocks);
  EXPECT_EQ(g_ddaLaunches[1].grid.y, 1u);
  EXPECT_EQ(g_ddaLaunches[1].block.x, kDdaBcIpcPipeThreads);

  SetPipeMinBytes(kPipeOff);
  EXPECT_EQ(ncclBroadcastDdaIpc2PhaseBlocks(mock_.get(), 64 << 20, ncclInt8), 24u);
  g_ddaLaunches.clear();
  ASSERT_EQ(BcRun(64 << 20, 0), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, (BcKernel<true, true>()));
}

TEST_F(DdaBroadcastIpc2PhaseMicrotest, Pipe_PassesScratchBuffersBytesSubSliceRankRootAndBarrier) {
  SetPipeMinBytes(kPipeAll);
  ASSERT_EQ(ncclBroadcastDdaIpc2Phase(kSendbuff, kRecvbuff, 1 << 20, ncclFloat32, 3, mock_.get(), kStream),
            ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 8u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<size_t>(2), size_t{4} << 20);
  EXPECT_EQ(launch.Arg<size_t>(3), size_t{384} << 10);
  EXPECT_EQ(launch.Arg<const int8_t*>(4), kSendbuff);
  EXPECT_EQ(launch.Arg<int>(5), 6);
  EXPECT_EQ(launch.Arg<int>(6), 3);
  EXPECT_TRUE(SameBarrier(launch.Arg<IpcGpuBarrier>(7), barrier_->barrierHost));
}

// An eighth of each of the 7 owners' shares per step, in [384 KiB, 1.25 MiB], rounded up to whole 8 KiB block sweeps.
TEST_F(DdaBroadcastIpc2PhaseMicrotest, Pipe_SubSliceIsAnEighthOfAnOwnersShareWithinBounds) {
  SetPipeMinBytes(kPipeAll);
  const std::pair<size_t, size_t> cases[] = {{128, 384 << 10},          {16 << 20, 384 << 10},
                                             {32 << 20, 74 * (8 << 10)}, {64 << 20, 147 * (8 << 10)},
                                             {128 << 20, 1280 << 10},    {240 << 20, 1280 << 10}};
  for (const auto& [bytes, sub] : cases) {
    g_ddaLaunches.clear();
    ASSERT_EQ(BcRun(bytes, 0), ncclSuccess) << bytes;
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].Arg<size_t>(3), sub) << bytes;
  }
}

}  // namespace
