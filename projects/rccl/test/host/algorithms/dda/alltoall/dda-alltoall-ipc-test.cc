/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/alltoall/dda_alltoall_ipc.cu: eligibility, the scratch check, the
// in-kernel versus pre-kernel staging copy, the 24-block grid, and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "../common/DdaIpcTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_ALLTOALL_IPC_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using dda::common::IpcGpuBarrier;
using nccl_dda_detail::DdaIpcBarrierState;
using RcclUnitTesting::DdaIpcMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
// One 512-thread block of 16 B loads covers 8 KiB per peer; above that the grid has more than one block.
constexpr size_t kSingleBlockFloats = 8192 / 4;
// Up to 512 KiB per peer the kernel stages the copy itself; above it the host copies into scratch first.
constexpr size_t kCutoffFloats = (512u << 10) / 4;

template <bool kStagingCopyInKernel>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaAllToAllIpc<int8_t, 8, false, kStagingCopyInKernel>);
}

template <bool kStagingCopyInKernel, bool kBanked, bool kAligned, bool kInPlace = false>
const void* KernelOf() {
  return KernelPtr(&dda::common::ddaAllToAllIpc<int8_t, 8, false, kStagingCopyInKernel, kBanked, kAligned, kInPlace>);
}

void* Addr(uintptr_t a) { return reinterpret_cast<void*>(a); }

class DdaAlltoallIpcMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    RecordDdaCopies(&copies_);
    comm().ddaIpcBarrierState = barrier_;
    comm().rank = 4;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t count, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllToAllDdaIpcEligible(mock_.get(), kSendbuff, kRecvbuff, count, datatype);
  }

  ncclResult_t Run(size_t count, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllToAllDdaIpc(kSendbuff, kRecvbuff, count, datatype, mock_.get(), kStream);
  }

  DdaIpcMockComm mock_;
  DdaIpcBarrierState* const barrier_ = SharedBarrierState<DdaIpcBarrierState>(0xa5);
  std::vector<DdaCopy> copies_;
};

TEST_F(DdaAlltoallIpcMicrotest, Eligible_BaselineFp32) {
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclAllToAllDdaIpcEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_EachMissingIpcResourceRejects) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent(true);
    comm().ddaIpcMemHandler = missing == 0 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaIpcBarrierState = missing == 3 ? nullptr : barrier_;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_SingleNodeOfExactlyEightRanks) {
  comm().nNodes = 2;
  EXPECT_FALSE(Eligible(4));
  comm().nNodes = 1;
  comm().nRanks = 7;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 9;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_OnlyFloat32Float16Bfloat16) {
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
    EXPECT_FALSE(Eligible(16, datatype)) << "datatype " << datatype;
  }
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_PerPeerBytesMustBeMultipleOf16) {
  EXPECT_FALSE(Eligible(2));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(16, ncclBfloat16));
}

TEST_F(DdaAlltoallIpcMicrotest, Eligible_WholeSendBufferMustFitScratch) {
  comm().ddaScratchBytes = 8 * 64;
  EXPECT_TRUE(Eligible(16));
  EXPECT_FALSE(Eligible(20));
  EXPECT_TRUE(Eligible(32, ncclFloat16));
}

// Every rank must decide alike, so a rank with buffers off 16 B alignment gets its peers' answer at every size.
TEST_F(DdaAlltoallIpcMicrotest, Eligible_ReadsNoBufferPointer) {
  void* const buffers[] = {kSendbuff, kRecvbuff, Addr(0x1004), Addr(0x2002), nullptr};
  for (size_t count : {size_t{4}, size_t{2}, kSingleBlockFloats - 4, kSingleBlockFloats}) {
    const bool want = Eligible(count);
    for (void* send : buffers) {
      for (void* recv : buffers) {
        EXPECT_EQ(ncclAllToAllDdaIpcEligible(mock_.get(), send, recv, count, ncclFloat32), want)
          << "count " << count << " send " << send << " recv " << recv;
      }
    }
  }
  EXPECT_TRUE(ncclAllToAllDdaIpcEligible(mock_.get(), Addr(0x1004), Addr(0x2002), 4, ncclFloat32));
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_EachMissingIpcResourceReturnsInvalidUsage) {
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

TEST_F(DdaAlltoallIpcMicrotest, Launch_WholeSendBufferMayFillScratchExactly) {
  comm().ddaScratchBytes = 8 * 64;
  EXPECT_EQ(Run(16), ncclSuccess);
  EXPECT_EQ(Run(20), ncclInvalidArgument);
  EXPECT_EQ(g_ddaLaunches.size(), 1u);
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_SingleBlockPayloadStagesInsideTheKernel) {
  ASSERT_EQ(Run(kSingleBlockFloats - 4), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, Kernel<true>());
  EXPECT_EQ(g_ddaLaunches[0].grid.x, 1u);
  EXPECT_TRUE(copies_.empty());
}

// Multi-block grids stage inside the kernel up to and including the per-peer cutoff.
// kSingleBlockFloats itself (exactly 8 KiB per peer) is still one block, so start one 16 B step above it.
TEST_F(DdaAlltoallIpcMicrotest, Launch_MultiBlockPayloadAlsoStagesInsideTheKernel) {
  for (size_t count : {kSingleBlockFloats + 4, kSingleBlockFloats * 8, kCutoffFloats}) {
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(count), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].kernel, Kernel<true>()) << "count " << count;
    EXPECT_GT(g_ddaLaunches[0].grid.x, 1u) << "count " << count;
  }
  EXPECT_TRUE(copies_.empty());
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_AboveThePerPeerCutoffIsStagedIntoScratchBeforeTheKernel) {
  ASSERT_EQ(Run(kCutoffFloats + 4), ncclSuccess);
  ASSERT_EQ(copies_.size(), 1u);
  EXPECT_EQ(copies_[0].dst, comm().ddaScratch);
  EXPECT_EQ(copies_[0].src, kSendbuff);
  EXPECT_EQ(copies_[0].bytes, 8 * (kCutoffFloats + 4) * 4);
  EXPECT_EQ(copies_[0].kind, hipMemcpyDeviceToDevice);
  EXPECT_EQ(copies_[0].stream, kStream);
  EXPECT_EQ(copies_[0].launchesBefore, 0u);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, Kernel<false>());
  EXPECT_EQ(g_ddaLaunches[0].grid.x, 24u);
}

// The cutoff is on bytes per peer, so a 2-byte type reaches it at twice the element count.
TEST_F(DdaAlltoallIpcMicrotest, Launch_CutoffIsPerPeerBytesNotElements) {
  ASSERT_EQ(Run(kCutoffFloats * 2, ncclFloat16), ncclSuccess);
  EXPECT_TRUE(copies_.empty());
  ASSERT_EQ(Run(kCutoffFloats * 2 + 8, ncclBfloat16), ncclSuccess);
  ASSERT_EQ(copies_.size(), 1u);
  EXPECT_EQ(copies_[0].bytes, 8 * (kCutoffFloats * 2 + 8) * 2);
  ASSERT_EQ(g_ddaLaunches.size(), 2u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, Kernel<true>());
  EXPECT_EQ(g_ddaLaunches[1].kernel, Kernel<false>());
}

TEST_F(DdaAlltoallIpcMicrotest, Staging_InKernelUpToAndIncludingTheCutoff) {
  using dda::common::DdaA2aIpcStaging;
  using dda::common::ddaAlltoAllIpcStaging;
  EXPECT_EQ(dda::common::kDdaA2aIpcKernelCopyMaxBytes, 512u << 10);
  EXPECT_EQ(ddaAlltoAllIpcStaging(16, 1), DdaA2aIpcStaging::InKernel);
  EXPECT_EQ(ddaAlltoAllIpcStaging(kCutoffFloats, 4), DdaA2aIpcStaging::InKernel);
  EXPECT_EQ(ddaAlltoAllIpcStaging(kCutoffFloats + 4, 4), DdaA2aIpcStaging::HostPreCopy);
  // The default 4 MiB AlltoAll cap at 8 ranks lands exactly on the cutoff.
  EXPECT_EQ(ddaAlltoAllIpcStaging((4u << 20) / 8, 1), DdaA2aIpcStaging::InKernel);
}

// The stop event is taken before the staging copy, so a failed copy still consumes it.
TEST_F(DdaAlltoallIpcMicrotest, Launch_StagingCopyErrorIsReportedWithoutLaunching) {
  g_hipMemcpyAsync = [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipErrorInvalidValue; };
  EXPECT_EQ(Run(kCutoffFloats + 4), ncclUnhandledCudaError);
  EXPECT_TRUE(g_ddaLaunches.empty());
  EXPECT_EQ(comm().addonStopEvent, nullptr);
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_PassesBuffersPerPeerBytesRankAndBarrier) {
  for (size_t count : {size_t{8}, kSingleBlockFloats * 2, kCutoffFloats * 2 + 8}) {
    g_ddaLaunches.clear();
    comm().addonStopEvent = kStopEvent;
    ASSERT_EQ(Run(count, ncclFloat16), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    const DdaLaunch& launch = g_ddaLaunches[0];
    EXPECT_EQ(launch.stream, kStream);
    EXPECT_EQ(launch.startEvent, nullptr);
    EXPECT_EQ(launch.stopEvent, kStopEvent) << "count " << count;
    EXPECT_EQ(launch.sharedMemBytes, 0u);
    EXPECT_EQ(launch.flags, 0u);
    ASSERT_EQ(launch.args.size(), 6u);
    EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
    EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
    EXPECT_EQ(launch.Arg<size_t>(2), count * 2);
    EXPECT_EQ(launch.Arg<const int8_t*>(3), kSendbuff);
    EXPECT_EQ(launch.Arg<int>(4), 4);
    EXPECT_TRUE(SameBarrier(launch.Arg<IpcGpuBarrier>(5), barrier_->barrierHost));
    EXPECT_EQ(comm().addonStopEvent, nullptr);
  }
}

// The 24-block cap is spelled out rather than read from DDA_IPC_MAXBLOCKS, so a changed cap fails here.
TEST_F(DdaAlltoallIpcMicrotest, Launch_GridFollowsPerPeerBytesAndCapsAt24) {
  const std::pair<size_t, unsigned> cases[] = {{4, 1}, {2048, 1}, {2052, 2}, {1u << 14, 8}, {1u << 16, 24}};
  for (const auto& [count, blocks] : cases) {
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(count), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].grid.x, blocks) << "count " << count;
    EXPECT_EQ(ncclAllToAllDdaIpcBlocks(nullptr, count, ncclFloat32), blocks);
  }
}

TEST_F(DdaAlltoallIpcMicrotest, Blocks_SizedOnBytesNotElements) {
  EXPECT_EQ(ncclAllToAllDdaIpcBlocks(nullptr, 1u << 13, ncclFloat16), 2u);
  EXPECT_EQ(ncclAllToAllDdaIpcBlocks(nullptr, 1u << 13, ncclFloat32), 4u);
}

void* const kStagingBankPeerPtrsDev = reinterpret_cast<void*>(0xBA0);

// Each rank picks its own instance from the buffers its kernel touches; the host copy reads sendbuff at any address.
TEST_F(DdaAlltoallIpcMicrotest, Launch_AlignedInstanceFollowsTheBuffersThisRankTouches) {
  const auto kernelFor = [&](const void* send, void* recv, size_t count) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllToAllDdaIpc(send, recv, count, ncclFloat32, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<const int8_t*>(3), send);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<int8_t*>(1), recv);
    return g_ddaLaunches.at(0).kernel;
  };
  ASSERT_NE((KernelOf<true, false, true>()), (KernelOf<true, false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff, 4), (KernelOf<true, false, true>()));
  EXPECT_EQ(kernelFor(Addr(0x1004), kRecvbuff, 4), (KernelOf<true, false, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2008), 4), (KernelOf<true, false, false>()));
  EXPECT_EQ(kernelFor(Addr(0x1004), kRecvbuff, kCutoffFloats + 4), (KernelOf<false, false, true>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2002), kCutoffFloats + 4), (KernelOf<false, false, false>()));
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, kStagingBankPeerPtrsDev);
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2004), 4), (KernelOf<true, true, false>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff, 4), (KernelOf<true, true, true>()));
}

// In place, each in-kernel copy instance has a kInPlace twin; the host copy leaves the kernel no sendbuff to read.
TEST_F(DdaAlltoallIpcMicrotest, Launch_InPlaceInKernelCopyLaunchesTheInPlaceInstance) {
  const auto kernelFor = [&](const void* send, void* recv, size_t count) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllToAllDdaIpc(send, recv, count, ncclFloat32, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<const int8_t*>(3), send);
    EXPECT_EQ(g_ddaLaunches.at(0).Arg<int8_t*>(1), recv);
    return g_ddaLaunches.at(0).kernel;
  };
  ASSERT_NE((KernelOf<true, false, true, true>()), (KernelOf<true, false, true>()));
  for (size_t count : {size_t{4}, kCutoffFloats}) {
    EXPECT_EQ(kernelFor(kRecvbuff, kRecvbuff, count), (KernelOf<true, false, true, true>())) << count;
    EXPECT_EQ(kernelFor(Addr(0x2004), Addr(0x2004), count), (KernelOf<true, false, false, true>())) << count;
    EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff, count), (KernelOf<true, false, true>())) << count;
    EXPECT_EQ(kernelFor(Addr(0x1004), kRecvbuff, count), (KernelOf<true, false, false>())) << count;
  }
  EXPECT_EQ(kernelFor(kRecvbuff, kRecvbuff, kCutoffFloats + 4), (KernelOf<false, false, true>()));
  EXPECT_EQ(kernelFor(Addr(0x2004), Addr(0x2004), kCutoffFloats + 4), (KernelOf<false, false, false>()));
  ASSERT_EQ(copies_.size(), 2u);
  EXPECT_EQ(copies_[0].src, kRecvbuff);
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, kStagingBankPeerPtrsDev);
  EXPECT_EQ(kernelFor(kRecvbuff, kRecvbuff, 4), (KernelOf<true, true, true, true>()));
  EXPECT_EQ(kernelFor(Addr(0x2004), Addr(0x2004), 4), (KernelOf<true, true, false, true>()));
  EXPECT_EQ(kernelFor(kSendbuff, kRecvbuff, 4), (KernelOf<true, true, true>()));
  EXPECT_EQ(kernelFor(kSendbuff, Addr(0x2004), 4), (KernelOf<true, true, false>()));
}

// In-kernel staging is banked at every grid size; the host copy keeps the unbanked scratch and its trailing barrier.
TEST_F(DdaAlltoallIpcMicrotest, Launch_BankedScratchBanksOnlyTheInKernelCopy) {
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, kStagingBankPeerPtrsDev);
  ASSERT_EQ(Run(kSingleBlockFloats - 4), ncclSuccess);
  ASSERT_EQ(Run(kSingleBlockFloats * 2), ncclSuccess);
  ASSERT_EQ(Run(kCutoffFloats + 4), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 3u);
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(g_ddaLaunches[i].kernel, KernelPtr(&dda::common::ddaAllToAllIpc<int8_t, 8, false, true, true>)) << i;
    EXPECT_EQ(g_ddaLaunches[i].Arg<int8_t**>(0), kStagingBankPeerPtrsDev) << i;
    EXPECT_TRUE(SameBarrier(g_ddaLaunches[i].Arg<IpcGpuBarrier>(5), comm().ddaIpcBarrierState->barrierHost)) << i;
  }
  EXPECT_GT(g_ddaLaunches[1].grid.x, 1u);
  EXPECT_EQ(g_ddaLaunches[2].kernel, Kernel<false>());
  EXPECT_EQ(g_ddaLaunches[2].Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  ASSERT_EQ(copies_.size(), 1u);
  EXPECT_EQ(copies_[0].dst, comm().ddaScratch);
}

// The banked footprint is the whole send buffer (8 peers), not one peer's slice.
TEST_F(DdaAlltoallIpcMicrotest, Launch_BankedScratchInKernelCopyAboveABankRunsTheUnbankedKernel) {
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8 * 64, kStagingBankPeerPtrsDev);
  ASSERT_EQ(Run(16), ncclSuccess);
  ASSERT_EQ(Run(20), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 2u);
  EXPECT_EQ(g_ddaLaunches[0].kernel, KernelPtr(&dda::common::ddaAllToAllIpc<int8_t, 8, false, true, true>));
  EXPECT_EQ(g_ddaLaunches[1].kernel, Kernel<true>());
  EXPECT_EQ(g_ddaLaunches[1].Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  EXPECT_TRUE(copies_.empty());
}

// Runs count floats per peer and returns {grid.x, block.x}, checking the reported blocks match the grid.
std::pair<unsigned, unsigned> RunGeom(ncclComm* comm, size_t count) {
  g_ddaLaunches.clear();
  EXPECT_EQ(ncclAllToAllDdaIpc(kSendbuff, kRecvbuff, count, ncclFloat32, comm, kStream), ncclSuccess);
  EXPECT_EQ(g_ddaLaunches.size(), 1u);
  EXPECT_EQ(ncclAllToAllDdaIpcBlocks(comm, count, ncclFloat32), g_ddaLaunches.at(0).grid.x);
  return {g_ddaLaunches.at(0).grid.x, g_ddaLaunches.at(0).block.x};
}

// The rules key on the whole send buffer (8 chunks); blocks 0 and sizes past the last rule keep the chunk grid.
TEST_F(DdaAlltoallIpcMicrotest, Launch_GeomRuleKeysOnTheTotalBytes) {
  const rcclArchThresholds table = IpcGeomTable(ncclFuncAlltoAll, {{4u << 10, 0, 0}, {8u << 10, 2, 128}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm* c) {
    EXPECT_EQ(c, mock_.get());
    return &table;
  };
  EXPECT_EQ(RunGeom(mock_.get(), 128), std::make_pair(1u, 64u));
  EXPECT_EQ(RunGeom(mock_.get(), 256), std::make_pair(2u, 128u));
  EXPECT_EQ(g_ddaLaunches.at(0).kernel, Kernel<true>());
  EXPECT_EQ(RunGeom(mock_.get(), 512), std::make_pair(1u, 128u));
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_GeomRuleIsClamped) {
  rcclArchThresholds table{};
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  const std::pair<rcclDdaIpcGeomRule, std::pair<unsigned, unsigned>> cases[] = {
      {{8u << 10, 99, 64}, {24, 64}}, {{8u << 10, 1, 4096}, {1, 512}}, {{8u << 10, 1, 100}, {1, 64}}};
  for (const auto& [rule, want] : cases) {
    table = IpcGeomTable(ncclFuncAlltoAll, {rule});
    EXPECT_EQ(RunGeom(mock_.get(), 256), want) << rule.blocks << " x " << rule.threads;
  }
}

// A rule moves the grid only: the in-kernel and host-staged choice and banking stay with the chunk size.
TEST_F(DdaAlltoallIpcMicrotest, Launch_GeomRuleKeepsTheStagingChoice) {
  const rcclArchThresholds table = IpcGeomTable(ncclFuncAlltoAll, {{8u << 20, 4, 256}});
  g_rcclDdaIpcGeomTable = [&](const ncclComm*) { return &table; };
  comm().ddaIpcBarrierState = BankedBarrierState<DdaIpcBarrierState>(8u << 20, kStagingBankPeerPtrsDev);
  EXPECT_EQ(RunGeom(mock_.get(), kSingleBlockFloats - 4), std::make_pair(4u, 256u));
  EXPECT_EQ(g_ddaLaunches.at(0).kernel, KernelPtr(&dda::common::ddaAllToAllIpc<int8_t, 8, false, true, true>));
  EXPECT_EQ(g_ddaLaunches.at(0).Arg<int8_t**>(0), kStagingBankPeerPtrsDev);
  EXPECT_EQ(RunGeom(mock_.get(), kCutoffFloats + 4), std::make_pair(4u, 256u));
  EXPECT_EQ(g_ddaLaunches.at(0).kernel, Kernel<false>());
  EXPECT_EQ(g_ddaLaunches.at(0).Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
}

TEST_F(DdaAlltoallIpcMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
