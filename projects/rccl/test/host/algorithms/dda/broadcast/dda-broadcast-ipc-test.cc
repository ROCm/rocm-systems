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

}  // namespace
