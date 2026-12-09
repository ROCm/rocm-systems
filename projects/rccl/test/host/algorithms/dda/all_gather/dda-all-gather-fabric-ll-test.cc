/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_gather/dda_all_gather_fabric_ll.cu: eligibility against the LL
// threshold and the per-rank slot of all_gather_dda_fabric_ll.h, the block-per-peer grid, and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_ALL_GATHER_FABRIC_LL_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
// 8 ranks, bank of 8 * 32 packets: a slot of 32 packets carries 256 B per rank.
constexpr size_t kSlotScratch = 2 * 8 * 32 * 16;

template <int N>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaAllGatherFabricLL<int8_t, N>);
}

template <int N>
const void* InPlaceKernel() {
  return KernelPtr(&dda::common::ddaAllGatherFabricLL<int8_t, N, true>);
}

class DdaAllGatherFabricLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
    comm().rank = 5;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
    ResetNcclFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaFabricLLEligible(mock_.get(), kSendbuff, kRecvbuff, sendcount, datatype);
  }

  ncclResult_t Run(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaFabricLL(kSendbuff, kRecvbuff, sendcount, datatype, mock_.get(), kStream);
  }

  const DdaLaunch& RunOneOn(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllGatherDdaFabricLL(sendbuff, recvbuff, sendcount, datatype, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
};

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_BaselineFp32) {
  EXPECT_TRUE(Eligible(4));
}


TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclAllGatherDdaFabricLLEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_NeedsHandlerScratchAndPeersButNotBarrier) {
  comm().ddaFabricBarrierState = nullptr;
  EXPECT_TRUE(Eligible(4));
  for (int missing = 0; missing < 3; ++missing) {
    mock_.setFabricResourcesPresent(true);
    comm().ddaFabricMemHandler = missing == 0 ? nullptr : comm().ddaFabricMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_RanksFromTwoTo144) {
  comm().nRanks = 1;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 2;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 144;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 145;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_OnlyDatatypesTheDdaGateAdmits) {
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
    EXPECT_FALSE(Eligible(16, datatype)) << "datatype " << datatype;
  }
  EXPECT_TRUE(Eligible(16, ncclFloat8e4m3));
  EXPECT_TRUE(Eligible(16, ncclFloat8e5m2));
  g_rcclDdaDatatypeSupported = [](const ncclComm*, ncclDataType_t datatype) { return datatype == ncclFloat8e5m2; };
  EXPECT_FALSE(Eligible(8, ncclFloat16));
  EXPECT_FALSE(Eligible(16, ncclFloat8e4m3));
  EXPECT_TRUE(Eligible(16, ncclFloat8e5m2));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_PerRankBytesMustBeMultipleOf16) {
  EXPECT_FALSE(Eligible(2));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(16, ncclBfloat16));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_GatheredTotalUpToAllGatherLLThreshold) {
  ncclFunc_t seenFunc = ncclFuncSendRecv;
  g_rcclDdaLLThreshold = [&](const ncclComm* c, ncclFunc_t func) {
    EXPECT_EQ(c, mock_.get());
    seenFunc = func;
    return size_t{8 * 64};
  };
  EXPECT_TRUE(Eligible(16));
  EXPECT_EQ(seenFunc, ncclFuncAllGather);
  EXPECT_FALSE(Eligible(20));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_PerRankPacketsMustFitTheSlot) {
  comm().ddaScratchBytes = kSlotScratch;
  EXPECT_TRUE(Eligible(64));
  EXPECT_FALSE(Eligible(68));
  // 31 packets per rank in the bank floor to a 16-packet slot.
  comm().ddaScratchBytes = 2 * 8 * 31 * 16;
  EXPECT_TRUE(Eligible(32));
  EXPECT_FALSE(Eligible(36));
  // A bank under one 16-packet granule per rank leaves no slot at all.
  comm().ddaScratchBytes = 2 * 8 * 15 * 16;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLLMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherFabricLLMicrotest, Launch_FourAndEightRanksUnrolledOthersRuntime) {
  const std::pair<int, const void*> cases[] = {
      {4, Kernel<4>()}, {8, Kernel<8>()}, {2, Kernel<0>()}, {7, Kernel<0>()}, {144, Kernel<0>()}};
  for (const auto& [nRanks, kernel] : cases) {
    g_ddaLaunches.clear();
    comm().nRanks = nRanks;
    ASSERT_EQ(Run(4), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].kernel, kernel) << "nRanks " << nRanks;
    EXPECT_EQ(g_ddaLaunches[0].grid.x, static_cast<unsigned>(nRanks));
    EXPECT_EQ(g_ddaLaunches[0].Arg<int>(5), nRanks);
  }
}

TEST_F(DdaAllGatherFabricLLMicrotest, Launch_PassesBuffersBytesEpochAndBank) {
  comm().ddaScratchBytes = 4096 + 40;
  ASSERT_EQ(Run(8, ncclFloat16), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel<8>());
  EXPECT_EQ(launch.block.x, 256u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const int8_t*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 16u);
  EXPECT_EQ(launch.Arg<int>(4), 5);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 2048u);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(9).flag, comm().abortFlagDev);
}

// One block per peer up to 256 packets (2 KiB) per rank, then one per 256 packets, at most 8 per peer.
TEST_F(DdaAllGatherFabricLLMicrotest, Launch_BlocksPerPeerFollowPacketCountCappedAtEight) {
  comm().nRanks = 4;
  const std::pair<size_t, unsigned> cases[] = {{4, 1}, {512, 1}, {516, 2}, {1024, 2}, {4096, 8}, {1u << 20, 8}};
  for (const auto& [count, bpp] : cases) {
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(count), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(g_ddaLaunches[0].grid.x, 4u);
    EXPECT_EQ(g_ddaLaunches[0].grid.y, bpp) << "count " << count;
    EXPECT_EQ(ncclAllGatherDdaFabricLLBlocks(mock_.get(), count, ncclFloat32), 4 * bpp);
  }
}

TEST_F(DdaAllGatherFabricLLMicrotest, Blocks_SizedOnBytesNotElements) {
  EXPECT_EQ(ncclAllGatherDdaFabricLLBlocks(mock_.get(), 1024, ncclFloat16), 8u);
  EXPECT_EQ(ncclAllGatherDdaFabricLLBlocks(mock_.get(), 1024, ncclFloat32), 16u);
}

// IPC: the 8-rank single-node LL region with its epoch cells, the table's wide window for the gathered total (not the
// LL cap), and the shard within a 4 MiB bank's 256 KiB slot whatever the Simple scratch holds. No pointer is read.
TEST_F(DdaAllGatherFabricLLMicrotest, Eligible_IpcNeedsTheLLRegionAndTheWideWindow) {
  mock_.setIpcResourcesPresent();
  g_rcclDdaLLThreshold = [](const ncclComm*, ncclFunc_t) { return size_t{0}; };
  size_t seenTotal = 0;
  g_rcclDdaIpcLLWideBlocks = [&](const ncclComm* c, ncclFunc_t func, size_t totalBytes) -> uint32_t {
    EXPECT_EQ(c, mock_.get());
    EXPECT_EQ(func, ncclFuncAllGather);
    seenTotal = totalBytes;
    return totalBytes >= (64u << 10) && totalBytes <= (4u << 20) ? 16 : 0;
  };
  EXPECT_TRUE(Eligible((64u << 10) / 32));
  EXPECT_EQ(seenTotal, 64u << 10);
  EXPECT_FALSE(Eligible((64u << 10) / 32 - 4)) << "below the window";
  comm().ddaScratchBytes = 4096;
  EXPECT_TRUE(Eligible((256u << 10) / 4));
  EXPECT_FALSE(Eligible((256u << 10) / 4 + 4)) << "past the 256 KiB slot";
  EXPECT_TRUE(ncclAllGatherDdaFabricLLEligible(mock_.get(), reinterpret_cast<void*>(0x1002),
                                               reinterpret_cast<void*>(0x1002), 4096, ncclBfloat16));
  for (int missing = 0; missing < 5; ++missing) {
    mock_.setIpcResourcesPresent();
    comm().ddaLLEpochDev = missing == 0 ? nullptr : comm().ddaLLEpochDev;
    comm().nRanks = missing == 1 ? 4 : comm().nRanks;
    comm().nNodes = missing == 2 ? 2 : comm().nNodes;
    comm().ddaIpcMemHandler = missing == 3 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaLLEpochLen = missing == 4 ? 0 : comm().ddaLLEpochLen;
    EXPECT_FALSE(Eligible((64u << 10) / (sizeof(float) * comm().nRanks))) << "missing " << missing;
  }
}

TEST_F(DdaAllGatherFabricLLMicrotest, Launch_IpcPassesTheLLRegionPeersAndBank) {
  mock_.setIpcResourcesPresent();
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 16u; };
  ASSERT_EQ(Run((64u << 10) / 32), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel<8>());
  EXPECT_EQ(launch.block.x, 512u);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), mock_.ipcLLPeers<int8_t>());
  EXPECT_EQ(launch.Arg<size_t>(3), 8u << 10);
  EXPECT_EQ(launch.Arg<int>(5), 8);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<size_t>(8), dda::common::kDdaIpcLLRegionBytes / 2);
}

// IPC grid: a 512-thread block column per peer, rows for the shard within the window's blocks per peer and at most
// kDdaLLAgMaxBlocksPerPeer; the reporter agrees, and the blocks are asked for the gathered total.
TEST_F(DdaAllGatherFabricLLMicrotest, Launch_IpcGridIsAColumnPerPeerWithinTheWindowBlocks) {
  mock_.setIpcResourcesPresent();
  uint32_t budget = 16;
  size_t seenTotal = 0;
  g_rcclDdaIpcLLWideBlocks = [&](const ncclComm*, ncclFunc_t, size_t totalBytes) {
    seenTotal = totalBytes;
    return budget;
  };
  struct Case {
    uint32_t budget;
    size_t shard;
    unsigned rows;
  };
  // 64 KiB and 128 KiB total on 16 blocks; a smaller shard keeps one row; budgets under 8 still keep a column per peer.
  const Case cases[] = {{16, 8u << 10, 2}, {16, 16u << 10, 2}, {16, 4u << 10, 1}, {64, 16u << 10, 4},
                        {1024, 256u << 10, 8}, {8, 16u << 10, 1}, {4, 16u << 10, 1}, {0, 16u << 10, 1}};
  for (const Case& c : cases) {
    budget = c.budget;
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(c.shard / 4), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    EXPECT_EQ(seenTotal, c.shard * 8) << "shard " << c.shard;
    EXPECT_EQ(g_ddaLaunches[0].grid.x, 8u) << "shard " << c.shard;
    EXPECT_EQ(g_ddaLaunches[0].grid.y, c.rows) << "budget " << c.budget << " shard " << c.shard;
    EXPECT_EQ(ncclAllGatherDdaFabricLLBlocks(mock_.get(), c.shard / 4, ncclFloat32), 8 * c.rows);
  }
  // A column per peer still, but no more rows than the epoch cells hold.
  budget = 16;
  comm().ddaLLEpochLen = 8;
  EXPECT_EQ(ncclAllGatherDdaFabricLLBlocks(mock_.get(), (16u << 10) / 4, ncclFloat32), 8u);
}

// sendbuff at recvbuff's self slot takes the kInPlace kernel, which reads that slot through recvbuff; sendbuff at
// another rank's slot, at recvbuff itself (rank != 0) or elsewhere takes the plain one. IPC and fabric alike.
TEST_F(DdaAllGatherFabricLLMicrotest, Launch_InPlaceTakesTheInPlaceKernel) {
  ASSERT_NE(Kernel<8>(), InPlaceKernel<8>());
  constexpr size_t kCount = 4;
  char* const recv = static_cast<char*>(kRecvbuff);
  const size_t shard = kCount * sizeof(float);
  const std::pair<int, std::pair<const void*, const void*>> cases[] = {
      {8, {Kernel<8>(), InPlaceKernel<8>()}}, {4, {Kernel<4>(), InPlaceKernel<4>()}},
      {12, {Kernel<0>(), InPlaceKernel<0>()}}};
  for (const auto& [nRanks, kernels] : cases) {
    comm().nRanks = nRanks;
    comm().rank = nRanks == 4 ? 3 : 7;
    void* self = recv + comm().rank * shard;
    const DdaLaunch& launch = RunOneOn(self, kRecvbuff, kCount, ncclFloat32);
    EXPECT_EQ(launch.kernel, kernels.second) << "nRanks " << nRanks;
    EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
    EXPECT_EQ(launch.Arg<const int8_t*>(2), self);
    EXPECT_EQ(RunOneOn(recv + (comm().rank - 1) * shard, kRecvbuff, kCount, ncclFloat32).kernel, kernels.first)
      << "nRanks " << nRanks;
    EXPECT_EQ(RunOneOn(kRecvbuff, kRecvbuff, kCount, ncclFloat32).kernel, kernels.first) << "nRanks " << nRanks;
    EXPECT_EQ(RunOneOn(kSendbuff, kRecvbuff, kCount, ncclFloat32).kernel, kernels.first) << "nRanks " << nRanks;
  }
  // Rank 0's self slot is recvbuff itself.
  comm().nRanks = 8;
  comm().rank = 0;
  EXPECT_EQ(RunOneOn(kRecvbuff, kRecvbuff, kCount, ncclFloat32).kernel, InPlaceKernel<8>());
  mock_.setIpcResourcesPresent();
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 16u; };
  comm().rank = 7;
  EXPECT_EQ(RunOneOn(recv + 7 * shard, kRecvbuff, kCount, ncclFloat32).kernel, InPlaceKernel<8>());
  EXPECT_EQ(RunOneOn(recv + 7 * shard, kRecvbuff, 2 * kCount, ncclBfloat16).kernel, InPlaceKernel<8>());
  EXPECT_EQ(RunOneOn(kSendbuff, kRecvbuff, 2 * kCount, ncclBfloat16).kernel, Kernel<8>());
}

TEST_F(DdaAllGatherFabricLLMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
