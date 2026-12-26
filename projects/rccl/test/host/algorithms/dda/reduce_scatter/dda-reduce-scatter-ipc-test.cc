/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/reduce_scatter/dda_reduce_scatter_ipc.cu: eligibility, the scratch
// check, in-kernel versus host staging, the datatype dispatch, the 24-block grid, and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "../common/DdaIpcTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_REDUCE_SCATTER_IPC_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using dda::common::IpcGpuBarrier;
using nccl_dda_detail::DdaIpcBarrierState;
using RcclUnitTesting::DdaIpcMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);

// Shards below 1 MiB are copied in the kernel; at or above 1 MiB they are staged by the host first.
constexpr size_t kShardCutoffFloats = (1u << 20) / sizeof(float);

template <typename T, bool kCopyInKernel = true>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaReduceScatterIpc<T, 8, false, kCopyInKernel>);
}

template <bool kCopyInKernel, bool kBanked, bool kAligned>
const void* FloatKernel() {
  return KernelPtr(&dda::common::ddaReduceScatterIpc<float, 8, false, kCopyInKernel, kBanked, kAligned>);
}

void* Addr(uintptr_t a) { return reinterpret_cast<void*>(a); }

class DdaReduceScatterIpcMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    RecordDdaCopies(&copies_);
    comm().ddaIpcBarrierState = barrier_;
    comm().rank = 2;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t recvcount, ncclDataType_t datatype = ncclFloat32, ncclRedOp_t op = ncclSum) {
    return ncclReduceScatterDdaIpcEligible(mock_.get(), kSendbuff, kRecvbuff, recvcount, datatype, op);
  }

  ncclResult_t Run(size_t recvcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclReduceScatterDdaIpc(kSendbuff, kRecvbuff, recvcount, datatype, ncclSum, mock_.get(), kStream);
  }

  template <typename T>
  void ExpectLaunchOf(const DdaLaunch& launch, size_t recvcount) {
    EXPECT_EQ(launch.kernel, Kernel<T>());
    ASSERT_EQ(launch.args.size(), 6u);
    EXPECT_EQ(launch.Arg<T**>(0), comm().ddaPeerPtrsDev);
    EXPECT_EQ(launch.Arg<T*>(1), kRecvbuff);
    EXPECT_EQ(launch.Arg<size_t>(2), recvcount);
    EXPECT_EQ(launch.Arg<const T*>(3), kSendbuff);
    EXPECT_EQ(launch.Arg<int>(4), 2);
    EXPECT_TRUE(SameBarrier(launch.Arg<IpcGpuBarrier>(5), barrier_->barrierHost));
  }

  DdaIpcMockComm mock_;
  DdaIpcBarrierState* const barrier_ = SharedBarrierState<DdaIpcBarrierState>(0xa5);
  std::vector<DdaCopy> copies_;
};

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_BaselineFp32Sum) {
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclReduceScatterDdaIpcEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32, ncclSum));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_EachMissingIpcResourceRejects) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaIpcBarrierState = missing == 3 ? nullptr : barrier_;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_SingleNodeOfExactlyEightRanks) {
  comm().nNodes = 2;
  EXPECT_FALSE(Eligible(4));
  comm().nNodes = 1;
  comm().nRanks = 7;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 9;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_OnlySum) {
  for (ncclRedOp_t op : {ncclProd, ncclMax, ncclMin, ncclAvg}) {
    EXPECT_FALSE(Eligible(4, ncclFloat32, op)) << "op " << op;
  }
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_OnlyFloat32Float16Bfloat16) {
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
    EXPECT_FALSE(Eligible(16, datatype)) << "datatype " << datatype;
  }
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_PerRankBytesMustBeMultipleOf16) {
  EXPECT_FALSE(Eligible(2));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(16, ncclBfloat16));
}

// Every rank must decide alike, so a rank with buffers off 16 B alignment gets its peers' answer at every size.
TEST_F(DdaReduceScatterIpcMicrotest, Eligible_ReadsNoBufferPointer) {
  void* const buffers[] = {kSendbuff, kRecvbuff, Addr(0x1008), Addr(0x2004), nullptr};
  for (size_t recvcount : {size_t{4}, size_t{2}, size_t{8192}, kShardCutoffFloats, kShardCutoffFloats + 4}) {
    const bool want = Eligible(recvcount);
    for (void* send : buffers) {
      for (void* recv : buffers) {
        EXPECT_EQ(ncclReduceScatterDdaIpcEligible(mock_.get(), send, recv, recvcount, ncclFloat32, ncclSum), want)
          << "recvcount " << recvcount << " send " << send << " recv " << recv;
      }
    }
  }
  EXPECT_TRUE(ncclReduceScatterDdaIpcEligible(mock_.get(), Addr(0x1008), Addr(0x2004), 4, ncclFloat32, ncclSum));
}

TEST_F(DdaReduceScatterIpcMicrotest, Eligible_WholeSendBufferMustFitScratch) {
  comm().ddaScratchBytes = 8 * 64;
  EXPECT_TRUE(Eligible(16));
  EXPECT_FALSE(Eligible(20));
  EXPECT_TRUE(Eligible(32, ncclFloat16));
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
  EXPECT_TRUE(copies_.empty());
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_EachMissingIpcResourceReturnsInvalidUsage) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaIpcBarrierState = missing == 3 ? nullptr : barrier_;
    EXPECT_EQ(Run(4), ncclInvalidUsage) << "missing resource " << missing;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
  EXPECT_TRUE(copies_.empty());
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_ScratchCheckUsesTheDispatchedElementSize) {
  comm().ddaScratchBytes = 8 * 64;
  EXPECT_EQ(Run(32, ncclFloat16), ncclSuccess);
  EXPECT_EQ(Run(17, ncclFloat32), ncclInvalidArgument);
  EXPECT_EQ(Run(33, ncclBfloat16), ncclInvalidArgument);
  EXPECT_EQ(g_ddaLaunches.size(), 1u);
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_EachDatatypeLaunchesItsOwnKernel) {
  ASSERT_EQ(Run(16, ncclFloat32), ncclSuccess);
  ASSERT_EQ(Run(16, ncclFloat16), ncclSuccess);
  ASSERT_EQ(Run(16, ncclBfloat16), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 3u);
  ExpectLaunchOf<float>(g_ddaLaunches[0], 16);
  ExpectLaunchOf<half>(g_ddaLaunches[1], 16);
  ExpectLaunchOf<bf16>(g_ddaLaunches[2], 16);
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_ShardJustBelow1MiBCutoffIsCopiedInTheKernel) {
  ASSERT_EQ(Run(kShardCutoffFloats - 4), ncclSuccess);
  EXPECT_TRUE(copies_.empty());
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, (Kernel<float, true>()));
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_ShardAt1MiBCutoffIsStagedIntoScratchBeforeTheKernel) {
  ASSERT_EQ(Run(kShardCutoffFloats), ncclSuccess);
  ASSERT_EQ(copies_.size(), 1u);
  EXPECT_EQ(copies_[0].dst, comm().ddaScratch);
  EXPECT_EQ(copies_[0].src, kSendbuff);
  EXPECT_EQ(copies_[0].bytes, 8u * kShardCutoffFloats * sizeof(float));
  EXPECT_EQ(copies_[0].kind, hipMemcpyDeviceToDevice);
  EXPECT_EQ(copies_[0].launchesBefore, 0u);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, (Kernel<float, false>()));
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_LargerShardIsStagedIntoScratchBeforeTheKernel) {
  ASSERT_EQ(Run(kShardCutoffFloats + 4), ncclSuccess);
  ASSERT_EQ(copies_.size(), 1u);
  EXPECT_EQ(copies_[0].dst, comm().ddaScratch);
  EXPECT_EQ(copies_[0].src, kSendbuff);
  EXPECT_EQ(copies_[0].bytes, 8u * (kShardCutoffFloats + 4) * sizeof(float));
  EXPECT_EQ(copies_[0].kind, hipMemcpyDeviceToDevice);
  EXPECT_EQ(copies_[0].stream, kStream);
  EXPECT_EQ(copies_[0].launchesBefore, 0u);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, (Kernel<float, false>()));
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
}

// The stop event is taken before the staging copy, so a failed copy still consumes it.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_StagingCopyErrorIsReportedWithoutLaunching) {
  g_hipMemcpyAsync = [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipErrorInvalidValue; };
  EXPECT_EQ(Run(kShardCutoffFloats + 4), ncclUnhandledCudaError);
  EXPECT_TRUE(g_ddaLaunches.empty());
  EXPECT_EQ(comm().addonStopEvent, nullptr);
}

// Sized on this rank's shard in elements; the 24-block cap is spelled out rather than read from DDA_IPC_MAXBLOCKS.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_GridFollowsShardAndCapsAt24) {
  struct Case {
    size_t count;
    ncclDataType_t datatype;
    unsigned blocks, threads;
  };
  const Case cases[] = {{4, ncclFloat32, 1, 64},         {2048, ncclFloat32, 1, 512},
                        {2052, ncclFloat32, 2, 320},     {4096, ncclFloat16, 1, 512},
                        {1u << 14, ncclFloat32, 8, 512}, {1u << 16, ncclFloat32, 24, 512}};
  for (const Case& c : cases) {
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(c.count, c.datatype), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].grid.x, c.blocks) << "count " << c.count;
    EXPECT_EQ(g_ddaLaunches[0].block.x, c.threads) << "count " << c.count;
  }
}

// Each rank picks its own instance from the buffers its kernel touches; the host copy reads sendbuff at any address.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_AlignedInstanceFollowsTheBuffersThisRankTouches) {
  const auto kernelFor = [&](const void* send, void* recv, size_t recvcount) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclReduceScatterDdaIpc(send, recv, recvcount, ncclFloat32, ncclSum, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<const float*>(3), send);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<float*>(1), recv);
    return g_ddaLaunches.at(0).kernel;
  };
  ASSERT_NE((FloatKernel<true, false, true>()), (FloatKernel<true, false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff, 4), (FloatKernel<true, false, true>()));
  EXPECT_EQ(kernelFor(Addr(0x1008), kRecvbuff, 4), (FloatKernel<true, false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2004), 8192), (FloatKernel<true, false, false>()));
  // In place: recvbuff is this rank's shard of sendbuff, 16 B aligned only when sendbuff and the shard are.
  EXPECT_EQ(kernelFor(Addr(0x1004), Addr(0x1004 + 2 * 16), 4), (FloatKernel<true, false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x1000 + 2 * 16), 4), (FloatKernel<true, false, true>()));
  EXPECT_EQ(kernelFor(Addr(0x1008), kRecvbuff, kShardCutoffFloats), (FloatKernel<false, false, true>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2008), kShardCutoffFloats), (FloatKernel<false, false, false>()));
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, reinterpret_cast<void*>(0xBA0));
  EXPECT_EQ(kernelFor(Addr(0x1002), kRecvbuff, 4), (FloatKernel<true, true, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff, 4), (FloatKernel<true, true, true>()));
}

void* const kStagingBankPeerPtrsDev = reinterpret_cast<void*>(0xBA0);

// In-kernel staging is banked while the whole input fits a bank; the host copy keeps the unbanked scratch.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_BankedScratchBanksOnlyTheInKernelCopy) {
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, kStagingBankPeerPtrsDev);
  ASSERT_EQ(Run(kShardCutoffFloats - 4), ncclSuccess);
  ASSERT_EQ(Run(kShardCutoffFloats), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 2u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, KernelPtr(&dda::common::ddaReduceScatterIpc<float, 8, false, true, true>));
  EXPECT_EQ(g_ddaLaunches[0].Arg<float**>(0), kStagingBankPeerPtrsDev);
  EXPECT_TRUE(SameBarrier(g_ddaLaunches[0].Arg<IpcGpuBarrier>(5), comm().ddaIpcBarrierState->barrierHost));
  EXPECT_EQ(g_ddaLaunches[1].kernel, (Kernel<float, false>()));
  EXPECT_EQ(g_ddaLaunches[1].Arg<float**>(0), comm().ddaPeerPtrsDev);
  ASSERT_EQ(copies_.size(), 1u);
  EXPECT_EQ(copies_[0].dst, comm().ddaScratch);
}

// The banked footprint is all 8 shards; an input past the bank keeps the in-kernel copy unbanked.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_BankedScratchInKernelCopyAboveABankRunsTheUnbankedKernel) {
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8 * 64, kStagingBankPeerPtrsDev);
  ASSERT_EQ(Run(16), ncclSuccess);
  ASSERT_EQ(Run(20), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 2u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, KernelPtr(&dda::common::ddaReduceScatterIpc<float, 8, false, true, true>));
  EXPECT_EQ(g_ddaLaunches[1].kernel, (Kernel<float, true>()));
  EXPECT_EQ(g_ddaLaunches[1].Arg<float**>(0), comm().ddaPeerPtrsDev);
  EXPECT_TRUE(copies_.empty());
}

std::pair<unsigned, unsigned> GeomOf(const DdaLaunch& launch) {
  return {launch.grid.x, launch.block.x};
}

std::pair<unsigned, unsigned> DefaultGeom(size_t recvcount) {
  const auto geom = nccl_dda_detail::ddaIpcSimpleGeom(recvcount, sizeof(float));
  return {geom.first.x, geom.second.x};
}

// The rules key on the whole input (8 shards, in bytes); blocks 0 and sizes past the last rule keep the shard grid.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_GeomRuleKeysOnTheTotalBytes) {
  const rcclArchThresholds table = IpcGeomTable(
    ncclFuncReduceScatter, {{32u << 10, 0, 0}, {64u << 10, 2, 256}, {512u << 10, 16, 128}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm* c) {
    EXPECT_EQ(c, mock_.get());
    return &table;
  };
  const std::pair<size_t, std::pair<unsigned, unsigned>> cases[] = {
      {1024, DefaultGeom(1024)}, {2048, {2, 256}}, {16384, {16, 128}}, {16388, DefaultGeom(16388)}};
  for (const auto& [count, want] : cases) {
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(count), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(GeomOf(g_ddaLaunches[0]), want) << "count " << count;
    EXPECT_EQ(g_ddaLaunches[0].kernel, Kernel<float>()) << "count " << count;
  }
  // bf16: the same bytes take the same rule.
  g_ddaLaunches.clear();
  ASSERT_EQ(Run(4096, ncclBfloat16), ncclSuccess);
  EXPECT_EQ(GeomOf(g_ddaLaunches.at(0)), std::make_pair(2u, 256u));
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_NoGeomTableKeepsTheShardGrid) {
  ASSERT_EQ(Run(2048), ncclSuccess);
  EXPECT_EQ(GeomOf(g_ddaLaunches.at(0)), std::make_pair(1u, 512u));
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_GeomRuleIsClamped) {
  rcclArchThresholds table{};
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  const std::pair<rcclDdaIpcGeomRule, std::pair<unsigned, unsigned>> cases[] = {
      {{64u << 10, 25, 512}, {24, 512}}, {{64u << 10, 2, 1024}, {2, 512}}, {{64u << 10, 2, 255}, {2, 192}},
      {{64u << 10, 2, 0}, {2, 64}}};
  for (const auto& [rule, want] : cases) {
    table = IpcGeomTable(ncclFuncReduceScatter, {rule});
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(2048), ncclSuccess);
    EXPECT_EQ(GeomOf(g_ddaLaunches.at(0)), want) << rule.blocks << " x " << rule.threads;
  }
}

// The shipped tables: 2 x 256 at 64K up to 16 blocks at 512K (128 threads on gfx942, 256 on gfx950).
TEST_F(DdaReduceScatterIpcMicrotest, Launch_ShippedTablesTuneTheWindow) {
  struct Case {
    const char* arch;
    size_t count;
    std::pair<unsigned, unsigned> want;
  };
  const Case cases[] = {{"gfx942", 1024, DefaultGeom(1024)}, {"gfx942", 2048, {2, 256}},
                        {"gfx942", 4096, {4, 256}},          {"gfx942", 8192, {8, 256}},
                        {"gfx942", 16384, {16, 128}},        {"gfx942", 32768, DefaultGeom(32768)},
                        {"gfx950", 1024, DefaultGeom(1024)}, {"gfx950", 2048, {2, 256}},
                        {"gfx950", 16384, {16, 256}},        {"gfx950", 32768, DefaultGeom(32768)}};
  for (const Case& c : cases) {
    const rcclArchThresholds* table = rcclGetArchThresholds(c.arch);
    ASSERT_NE(table, nullptr) << c.arch;
    g_rcclDdaIpcGeomTable = [table](const ncclComm*) { return table; };
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(c.count), ncclSuccess);
    EXPECT_EQ(GeomOf(g_ddaLaunches.at(0)), c.want) << c.arch << " count " << c.count;
  }
}

// A rule moves the grid only: an input that fits a bank keeps the banked in-kernel instance and the bank table.
TEST_F(DdaReduceScatterIpcMicrotest, Launch_GeomRuleKeepsTheBankedInstance) {
  const rcclArchThresholds table = IpcGeomTable(ncclFuncReduceScatter, {{64u << 10, 2, 256}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, kStagingBankPeerPtrsDev);
  ASSERT_EQ(Run(2048), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, KernelPtr(&dda::common::ddaReduceScatterIpc<float, 8, false, true, true>));
  EXPECT_EQ(g_ddaLaunches[0].Arg<float**>(0), kStagingBankPeerPtrsDev);
  EXPECT_EQ(GeomOf(g_ddaLaunches[0]), std::make_pair(2u, 256u));
}

TEST_F(DdaReduceScatterIpcMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
