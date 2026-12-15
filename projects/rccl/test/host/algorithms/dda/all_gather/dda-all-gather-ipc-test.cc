/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_gather/dda_all_gather_ipc.cu: eligibility, the scratch check, the
// 24-block grid, and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "../common/DdaIpcTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_ALL_GATHER_IPC_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using dda::common::IpcGpuBarrier;
using nccl_dda_detail::DdaIpcBarrierState;
using RcclUnitTesting::DdaIpcMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);

const void* Kernel() {
  return KernelPtr(&dda::common::ddaAllGatherIpc<int8_t, 8, false>);
}

template <bool kBanked, bool kAligned>
const void* KernelOf() {
  return KernelPtr(&dda::common::ddaAllGatherIpc<int8_t, 8, false, kBanked, kAligned>);
}

void* Addr(uintptr_t a) { return reinterpret_cast<void*>(a); }

class DdaAllGatherIpcMicrotest : public ::testing::Test {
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

  bool Eligible(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaIpcEligible(mock_.get(), kSendbuff, kRecvbuff, sendcount, datatype);
  }

  ncclResult_t Run(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaIpc(kSendbuff, kRecvbuff, sendcount, datatype, mock_.get(), kStream);
  }

  DdaIpcMockComm mock_;
  DdaIpcBarrierState* const barrier_ = SharedBarrierState<DdaIpcBarrierState>(0xa5);
};

TEST_F(DdaAllGatherIpcMicrotest, Eligible_BaselineFp32) {
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaAllGatherIpcMicrotest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclAllGatherDdaIpcEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherIpcMicrotest, Eligible_EachMissingIpcResourceRejects) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaIpcBarrierState = missing == 3 ? nullptr : barrier_;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
}

TEST_F(DdaAllGatherIpcMicrotest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAllGatherIpcMicrotest, Eligible_SingleNodeOfExactlyEightRanks) {
  comm().nNodes = 2;
  EXPECT_FALSE(Eligible(4));
  comm().nNodes = 1;
  comm().nRanks = 7;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 9;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherIpcMicrotest, Eligible_OnlyFloat32Float16Bfloat16) {
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
    EXPECT_FALSE(Eligible(16, datatype)) << "datatype " << datatype;
  }
}

TEST_F(DdaAllGatherIpcMicrotest, Eligible_PerRankBytesMustBeMultipleOf16) {
  EXPECT_FALSE(Eligible(3));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(16, ncclBfloat16));
}

// Eligibility checks the gathered total against scratch, as the launcher does, so an eligible call always launches.
TEST_F(DdaAllGatherIpcMicrotest, Eligible_ScratchCheckUsesGatheredTotal) {
  comm().ddaScratchBytes = 8 * 64;
  EXPECT_TRUE(Eligible(16));
  EXPECT_FALSE(Eligible(20));
  comm().ddaScratchBytes = 8 * 64 - 1;
  EXPECT_FALSE(Eligible(16));
  // One rank's 64 bytes fit, but the gathered 512 do not.
  comm().ddaScratchBytes = 64;
  EXPECT_FALSE(Eligible(16));
  EXPECT_EQ(Run(16), ncclInvalidArgument);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

// Every rank must decide alike, so a rank with buffers off 16 B alignment gets its peers' answer at every size.
TEST_F(DdaAllGatherIpcMicrotest, Eligible_ReadsNoBufferPointer) {
  void* const buffers[] = {kSendbuff, kRecvbuff, Addr(0x1004), Addr(0x2002), nullptr};
  for (size_t sendcount : {size_t{4}, size_t{2}, size_t{2048}, size_t{1u << 16}}) {
    const bool want = Eligible(sendcount);
    for (void* send : buffers) {
      for (void* recv : buffers) {
        EXPECT_EQ(ncclAllGatherDdaIpcEligible(mock_.get(), send, recv, sendcount, ncclFloat32), want)
          << "sendcount " << sendcount << " send " << send << " recv " << recv;
      }
    }
  }
  EXPECT_TRUE(ncclAllGatherDdaIpcEligible(mock_.get(), Addr(0x1004), Addr(0x2002), 4, ncclFloat32));
}

TEST_F(DdaAllGatherIpcMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherIpcMicrotest, Launch_EachMissingIpcResourceReturnsInvalidUsage) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaIpcBarrierState = missing == 3 ? nullptr : barrier_;
    EXPECT_EQ(Run(4), ncclInvalidUsage) << "missing resource " << missing;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherIpcMicrotest, Launch_GatheredTotalMayFillScratchExactly) {
  comm().ddaScratchBytes = 8 * 64;
  EXPECT_EQ(Run(16), ncclSuccess);
  EXPECT_EQ(Run(20), ncclInvalidArgument);
  EXPECT_EQ(g_ddaLaunches.size(), 1u);
}

TEST_F(DdaAllGatherIpcMicrotest, Launch_PassesBuffersByteCountRankAndBarrier) {
  ASSERT_EQ(Run(8, ncclFloat16), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel());
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  ASSERT_EQ(launch.args.size(), 6u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<size_t>(2), 16u);
  EXPECT_EQ(launch.Arg<const int8_t*>(3), kSendbuff);
  EXPECT_EQ(launch.Arg<int>(4), 6);
  EXPECT_TRUE(SameBarrier(launch.Arg<IpcGpuBarrier>(5), barrier_->barrierHost));
}

// The 24-block cap is spelled out rather than read from DDA_IPC_MAXBLOCKS, so a changed cap fails here.
TEST_F(DdaAllGatherIpcMicrotest, Launch_GridMatchesBlocksAndCapsAt24) {
  const std::pair<size_t, unsigned> cases[] = {{4, 1}, {2048, 1}, {2052, 2}, {1u << 14, 8}, {1u << 16, 24}};
  for (const auto& [count, blocks] : cases) {
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(count), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].grid.x, blocks) << "count " << count;
    EXPECT_EQ(ncclAllGatherDdaIpcBlocks(nullptr, count, ncclFloat32), blocks);
  }
}

TEST_F(DdaAllGatherIpcMicrotest, Blocks_SizedOnBytesNotElements) {
  EXPECT_EQ(ncclAllGatherDdaIpcBlocks(nullptr, 1u << 13, ncclFloat16), 2u);
  EXPECT_EQ(ncclAllGatherDdaIpcBlocks(nullptr, 1u << 13, ncclFloat32), 4u);
}

void* const kStagingBankPeerPtrsDev = reinterpret_cast<void*>(0xBA0);

// Each rank picks its own instance: the 16 B one only when both of its buffers are 16 B aligned.
TEST_F(DdaAllGatherIpcMicrotest, Launch_AlignedInstanceFollowsThisRanksBuffers) {
  const auto kernelFor = [&](const void* send, void* recv) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllGatherDdaIpc(send, recv, 256, ncclFloat32, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<const int8_t*>(3), send);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<int8_t*>(1), recv);
    return g_ddaLaunches.at(0).kernel;
  };
  ASSERT_NE((KernelOf<false, true>()), (KernelOf<false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff), (KernelOf<false, true>()));
  EXPECT_EQ(kernelFor(Addr(0x1004), kRecvbuff), (KernelOf<false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2008)), (KernelOf<false, false>()));
  // In place: sendbuff is this rank's shard of recvbuff.
  EXPECT_EQ(kernelFor(Addr(0x2000 + 6 * 1024), kRecvbuff), (KernelOf<false, true>()));
  EXPECT_EQ(kernelFor(Addr(0x2002 + 6 * 1024), Addr(0x2002)), (KernelOf<false, false>()));
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(1024, kStagingBankPeerPtrsDev);
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2004)), (KernelOf<true, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff), (KernelOf<true, true>()));
}

// The banked footprint is the shard this rank stages, not the gathered total.
TEST_F(DdaAllGatherIpcMicrotest, Launch_BankedScratchBanksAShardThatFitsABank) {
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(1024, kStagingBankPeerPtrsDev);
  ASSERT_EQ(Run(256), ncclSuccess);
  ASSERT_EQ(Run(260), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 2u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, KernelPtr(&dda::common::ddaAllGatherIpc<int8_t, 8, false, true>));
  EXPECT_EQ(g_ddaLaunches[0].Arg<int8_t**>(0), kStagingBankPeerPtrsDev);
  EXPECT_TRUE(SameBarrier(g_ddaLaunches[0].Arg<IpcGpuBarrier>(5), comm().ddaIpcBarrierState->barrierHost));
  EXPECT_EQ(g_ddaLaunches[1].kernel, Kernel());
  EXPECT_EQ(g_ddaLaunches[1].Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
}

// Runs sendcount floats and returns the launch, checking the reported blocks match its grid.
const DdaLaunch& RunGeom(ncclComm* comm, size_t sendcount) {
  g_ddaLaunches.clear();
  EXPECT_EQ(ncclAllGatherDdaIpc(kSendbuff, kRecvbuff, sendcount, ncclFloat32, comm, kStream), ncclSuccess);
  EXPECT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(ncclAllGatherDdaIpcBlocks(comm, sendcount, ncclFloat32), g_ddaLaunches.at(0).grid.x);
  return g_ddaLaunches.at(0);
}

std::pair<unsigned, unsigned> GridBlock(const DdaLaunch& launch) {
  return {launch.grid.x, launch.block.x};
}

std::pair<unsigned, unsigned> DefaultGeom(size_t shardBytes) {
  const auto geom = dda::common::getGridAndBlockDims(shardBytes, 1, 24);
  return {geom.first.x, geom.second.x};
}

// The rules key on the gathered total (8 shards); a blocks-0 rule and sizes past the last rule keep the default grid.
TEST_F(DdaAllGatherIpcMicrotest, Launch_GeomRuleKeysOnTheGatheredTotal) {
  const rcclArchThresholds table =
    IpcGeomTable(ncclFuncAllGather, {{32u << 10, 0, 0}, {64u << 10, 8, 64}, {128u << 10, 8, 128}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm* c) {
    EXPECT_EQ(c, mock_.get());
    return &table;
  };
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 1024)), DefaultGeom(4096));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 2048)), std::make_pair(8u, 64u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 4096)), std::make_pair(8u, 128u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 4100)), DefaultGeom(16400));
  EXPECT_EQ(RunGeom(mock_.get(), 2048).kernel, Kernel());
}

TEST_F(DdaAllGatherIpcMicrotest, Launch_NoGeomTableKeepsTheDefaultGrid) {
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 2048)), std::make_pair(1u, 512u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 4096)), DefaultGeom(16384));
}

// Blocks stop at the 24-block barrier; threads round down to 64s within [64, 512].
TEST_F(DdaAllGatherIpcMicrotest, Launch_GeomRuleIsClamped) {
  rcclArchThresholds table{};
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  const std::pair<rcclDdaIpcGeomRule, std::pair<unsigned, unsigned>> cases[] = {
      {{64u << 10, 40, 1000}, {24, 512}}, {{64u << 10, 24, 600}, {24, 512}}, {{64u << 10, 8, 200}, {8, 192}},
      {{64u << 10, 8, 30}, {8, 64}},      {{64u << 10, 1, 64}, {1, 64}}};
  for (const auto& [rule, want] : cases) {
    table = IpcGeomTable(ncclFuncAllGather, {rule});
    EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 2048)), want) << rule.blocks << " x " << rule.threads;
  }
}

// Shipped tables: gfx942 runs 8 x 64 at 64K and 8 x 128 at 128K, gfx950 4 x 128 and 8 x 128; 256K keeps the default.
TEST_F(DdaAllGatherIpcMicrotest, Launch_ShippedTablesTuneTheWindow) {
  const rcclArchThresholds* gfx942 = rcclGetArchThresholds("gfx942");
  const rcclArchThresholds* gfx950 = rcclGetArchThresholds("gfx950");
  ASSERT_NE(gfx942, nullptr);
  ASSERT_NE(gfx950, nullptr);
  const rcclArchThresholds* table = gfx942;
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return table; };
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 1024)), DefaultGeom(4096));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 2048)), std::make_pair(8u, 64u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 4096)), std::make_pair(8u, 128u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 8192)), DefaultGeom(32768));
  table = gfx950;
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 1024)), DefaultGeom(4096));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 2048)), std::make_pair(4u, 128u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 4096)), std::make_pair(8u, 128u));
  EXPECT_EQ(GridBlock(RunGeom(mock_.get(), 8192)), DefaultGeom(32768));
}

// A rule changes the grid only: a shard that fits a bank still takes the banked instance and the bank table.
TEST_F(DdaAllGatherIpcMicrotest, Launch_GeomRuleKeepsTheBankedInstance) {
  const rcclArchThresholds table = IpcGeomTable(ncclFuncAllGather, {{64u << 10, 8, 64}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(1u << 20, kStagingBankPeerPtrsDev);
  const DdaLaunch& launch = RunGeom(mock_.get(), 2048);
  EXPECT_EQ(launch.kernel, KernelPtr(&dda::common::ddaAllGatherIpc<int8_t, 8, false, true>));
  EXPECT_EQ(launch.Arg<int8_t**>(0), kStagingBankPeerPtrsDev);
  EXPECT_EQ(GridBlock(launch), std::make_pair(8u, 64u));
}

TEST_F(DdaAllGatherIpcMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
