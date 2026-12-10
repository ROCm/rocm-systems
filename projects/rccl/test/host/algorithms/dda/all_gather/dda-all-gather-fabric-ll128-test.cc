/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_gather/dda_all_gather_fabric_ll128.cu: eligibility against the
// LL128 threshold and slot, the block size and grid budget from the arch table, the slice by peer-group grid, and the
// launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_ALL_GATHER_FABRIC_LL128_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
// A slice carries 1920 payload bytes in 2 KiB on the wire.
constexpr size_t kSliceData = 1920;
constexpr size_t kSliceWire = 2048;
constexpr size_t kMiB = size_t{1} << 20;

// fp32 count per rank that gathers totalBytes across the fixture's four ranks.
constexpr size_t CountFor(size_t totalBytes) { return totalBytes / (4 * sizeof(float)); }

template <int N, bool kAligned = true>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaAllGatherFabricLL128<int8_t, N, kAligned>);
}

const void* Addr(uintptr_t a) {
  return reinterpret_cast<const void*>(a);
}

class DdaAllGatherFabricLL128Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
    // The LL128 tier is off without an arch table; give it a cap well above anything tested.
    g_rcclDdaLL128Threshold = [](const ncclComm*, ncclFunc_t) { return size_t{1} << 30; };
    comm().nRanks = 4;
    comm().rank = 2;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
    ResetNcclFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t sendcount, ncclDataType_t datatype = ncclFloat32, const void* sendbuff = kSendbuff,
                void* recvbuff = kRecvbuff) {
    return ncclAllGatherDdaFabricLL128Eligible(mock_.get(), sendbuff, recvbuff, sendcount, datatype);
  }

  ncclResult_t Run(size_t sendcount, ncclDataType_t datatype = ncclFloat32, const void* sendbuff = kSendbuff,
                   void* recvbuff = kRecvbuff) {
    return ncclAllGatherDdaFabricLL128(sendbuff, recvbuff, sendcount, datatype, mock_.get(), kStream);
  }

  const DdaLaunch& RunOne(size_t sendcount, const void* sendbuff = kSendbuff, const void* recvbuff = kRecvbuff) {
    g_ddaLaunches.clear();
    EXPECT_EQ(Run(sendcount, ncclFloat32, sendbuff, const_cast<void*>(recvbuff)), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
};

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_BaselineFp32) {
  EXPECT_TRUE(Eligible(4));
}

// LL128 is gated by RCCL_DDA_LL128 alone; RCCL_DDA_LL only controls the LL tier.
TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_DdaLLZeroDoesNotGateLL128) {
  params_["RCCL_DDA_LL"] = 0;
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclAllGatherDdaFabricLL128Eligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_NeedsHandlerScratchPeersAndEpoch) {
  comm().ddaFabricBarrierState = nullptr;
  EXPECT_TRUE(Eligible(4));
  for (int missing = 0; missing < 5; ++missing) {
    mock_.setFabricResourcesPresent(true);
    comm().ddaFabricMemHandler = missing == 0 ? nullptr : comm().ddaFabricMemHandler;
    comm().ddaScratch = missing == 1 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 2 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaLLEpochDev = missing == 3 ? nullptr : comm().ddaLLEpochDev;
    comm().ddaLLEpochLen = missing == 4 ? 0 : comm().ddaLLEpochLen;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
  comm().ddaLLEpochLen = 1;
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_RanksFromTwoTo144) {
  comm().nRanks = 1;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 2;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 144;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 145;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_OnlyDatatypesTheDdaGateAdmits) {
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

// Buffer alignment differs between ranks and every rank must pick the same tier, so it never decides eligibility.
TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_PerRankBytesWhateverTheBufferAlignment) {
  EXPECT_FALSE(Eligible(2));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(4, ncclFloat32, reinterpret_cast<void*>(0x1008)));
  EXPECT_TRUE(Eligible(4, ncclFloat32, kSendbuff, reinterpret_cast<void*>(0x2008)));
  EXPECT_TRUE(Eligible(4, ncclFloat32, reinterpret_cast<void*>(0x1010), reinterpret_cast<void*>(0x2030)));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_GatheredTotalUpToAllGatherLL128Threshold) {
  ncclFunc_t seenFunc = ncclFuncSendRecv;
  g_rcclDdaLL128Threshold = [&](const ncclComm* c, ncclFunc_t func) {
    EXPECT_EQ(c, mock_.get());
    seenFunc = func;
    return size_t{4 * 64};
  };
  EXPECT_TRUE(Eligible(16));
  EXPECT_EQ(seenFunc, ncclFuncAllGather);
  EXPECT_FALSE(Eligible(20));
  g_rcclDdaLL128Threshold = [](const ncclComm*, ncclFunc_t) { return size_t{0}; };
  EXPECT_FALSE(Eligible(4));
}

// The slot is a whole number of 2 KiB slices out of a bank split four ways.
TEST_F(DdaAllGatherFabricLL128Microtest, Eligible_PerRankBytesMustFitTheSlotSlices) {
  comm().ddaScratchBytes = 2 * 4 * 3 * kSliceWire;
  EXPECT_TRUE(Eligible(3 * kSliceData / 4));
  EXPECT_FALSE(Eligible(3 * kSliceData / 4 + 4));
  comm().ddaScratchBytes = 2 * 4 * (4 * kSliceWire - 16);
  EXPECT_FALSE(Eligible(3 * kSliceData / 4 + 4));
  comm().ddaScratchBytes = 2 * 4 * kSliceWire - 32;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricLL128Microtest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherFabricLL128Microtest, Launch_FourAndEightRanksUnrolledOthersRuntime) {
  const std::pair<int, const void*> cases[] = {
      {4, Kernel<4>()}, {8, Kernel<8>()}, {2, Kernel<0>()}, {6, Kernel<0>()}, {144, Kernel<0>()}};
  for (const auto& [nRanks, kernel] : cases) {
    comm().nRanks = nRanks;
    const DdaLaunch& launch = RunOne(4);
    EXPECT_EQ(launch.kernel, kernel) << "nRanks " << nRanks;
    EXPECT_EQ(launch.grid.x, static_cast<unsigned>(nRanks - 1)) << "nRanks " << nRanks;
    EXPECT_EQ(launch.grid.y, 1u) << "nRanks " << nRanks;
    EXPECT_EQ(launch.Arg<int>(5), nRanks);
    EXPECT_EQ(launch.Arg<int>(10), 1) << "nRanks " << nRanks;
  }
}

TEST_F(DdaAllGatherFabricLL128Microtest, Launch_AlignedKernelFrom16ByteOwnBuffersOnly) {
  struct Case {
    int nRanks;
    uintptr_t send, recv;
    const void* kernel;
  };
  const Case cases[] = {
      {4, 0x1000, 0x2010, Kernel<4, true>()},  {4, 0x1008, 0x2000, Kernel<4, false>()},
      {4, 0x1000, 0x2004, Kernel<4, false>()}, {8, 0x1001, 0x2000, Kernel<8, false>()},
      {8, 0x1010, 0x2020, Kernel<8, true>()},  {6, 0x1000, 0x2002, Kernel<0, false>()},
      {6, 0x1000, 0x2000, Kernel<0, true>()},
  };
  for (const Case& c : cases) {
    comm().nRanks = c.nRanks;
    EXPECT_EQ(RunOne(4, Addr(c.send), Addr(c.recv)).kernel, c.kernel)
        << "nRanks " << c.nRanks << " send " << std::hex << c.send << " recv " << c.recv;
  }
}

TEST_F(DdaAllGatherFabricLL128Microtest, Launch_PassesBuffersBytesEpochSlicesAndBank) {
  comm().ddaScratchBytes = 4096 + 40;
  ASSERT_EQ(Run(1000, ncclBfloat16), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel<4>());
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  ASSERT_EQ(launch.args.size(), 12u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaPeerPtrsDev);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const int8_t*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 2000u);
  EXPECT_EQ(launch.Arg<int>(4), 2);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 2u);
  EXPECT_EQ(launch.Arg<size_t>(9), 2048u);
  EXPECT_EQ(launch.Arg<int>(10), 1);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(11).flag, comm().abortFlagDev);
}

// A row per peer group, a block per slice in each, up to the 256-block budget. A small message gives each peer its own
// row, and the group grows once the slices fill the budget.
TEST_F(DdaAllGatherFabricLL128Microtest, Launch_PeerGroupsGrowAsSlicesFillTheBudget) {
  struct Case {
    size_t count;
    unsigned blocks;
    int group;
  };
  const Case cases[] = {{4, 3, 1},
                        {16 * kSliceData / 4, 48, 1},
                        {17 * kSliceData / 4, 51, 1},
                        {100 * 16 * kSliceData / 4, 256, 2},
                        {300 * 16 * kSliceData / 4, 256, 3}};
  for (const Case& c : cases) {
    const DdaLaunch& launch = RunOne(c.count);
    EXPECT_EQ(launch.grid.x, c.blocks) << "count " << c.count;
    EXPECT_EQ(launch.grid.y, 1u) << "count " << c.count;
    EXPECT_EQ(launch.Arg<int>(10), c.group) << "count " << c.count;
    EXPECT_EQ(launch.block.x, 512u);
    EXPECT_EQ(ncclAllGatherDdaFabricLL128Blocks(mock_.get(), c.count, ncclFloat32), c.blocks);
  }
}

// RCCL_DDA_LL128_AG_PEERS_PER_BLOCK from 1 to 8 caps the group and a cap past the peer count takes them all. Any other
// value leaves the default of 4, and every group size fills the 256-block budget.
TEST_F(DdaAllGatherFabricLL128Microtest, Launch_PeersPerBlockEnvCapsTheGroup) {
  comm().nRanks = 8;
  const std::pair<int64_t, int> cases[] = {{0, 4}, {1, 1}, {2, 2}, {8, 7}, {9, 4}, {-1, 4}};
  for (const auto& [env, group] : cases) {
    params_["RCCL_DDA_LL128_AG_PEERS_PER_BLOCK"] = env;
    const DdaLaunch& launch = RunOne(600 * 16 * kSliceData / 4);
    EXPECT_EQ(launch.grid.x, 256u) << "env " << env;
    EXPECT_EQ(launch.grid.y, 1u) << "env " << env;
    EXPECT_EQ(launch.Arg<int>(10), group) << "env " << env;
  }
}

// The block budget caps the grid with one block at least, and so does the epoch array.
TEST_F(DdaAllGatherFabricLL128Microtest, Launch_MaxBlocksAndEpochLenCapTheGrid) {
  const std::pair<int, unsigned> cases[] = {{0, 1}, {2, 2}, {7, 7}};
  for (const auto& [maxBlocks, blocks] : cases) {
    comm().ddaFabricMaxBlocks = maxBlocks;
    EXPECT_EQ(RunOne(1u << 20).grid.x, blocks) << "maxBlocks " << maxBlocks;
  }
  comm().ddaFabricMaxBlocks = 256;
  comm().ddaLLEpochLen = 3;
  EXPECT_EQ(RunOne(1u << 20).grid.x, 3u);
  // One slice on a 2-block budget takes groups of 2, so its 3 peers fit 2 rows.
  comm().ddaFabricMaxBlocks = 2;
  const DdaLaunch& small = RunOne(4);
  EXPECT_EQ(small.grid.x, 2u);
  EXPECT_EQ(small.grid.y, 1u);
  EXPECT_EQ(small.Arg<int>(10), 2);
}

TEST_F(DdaAllGatherFabricLL128Microtest, Launch_ThreadsOverrideMustBeAWarpMultipleUpTo1024) {
  const std::pair<int64_t, unsigned> cases[] = {{256, 256}, {32, 32}, {1024, 1024}, {16, 512},
                                                {48, 512},  {1056, 512}, {0, 512}, {-32, 512}};
  for (const auto& [env, threads] : cases) {
    params_["RCCL_DDA_LL128_AG_THREADS"] = env;
    EXPECT_EQ(RunOne(4).block.x, threads) << "DDA_LL128_AG_THREADS " << env;
  }
  // The grid follows the slices, whatever the block size.
  params_["RCCL_DDA_LL128_AG_THREADS"] = 256;
  EXPECT_EQ(RunOne(9 * kSliceData / 4).grid.x, 27u);
  EXPECT_EQ(RunOne(8 * kSliceData / 4).grid.x, 24u);
}

// The arch table picks the block size for the gathered total, 512 when it sets none.
// A valid DDA_LL128_AG_THREADS overrides both.
TEST_F(DdaAllGatherFabricLL128Microtest, Launch_ThreadsFromArchTableUnlessOverridden) {
  size_t total = 0;
  g_rcclDdaFabricAgLL128Threads = [&total](const ncclComm*, size_t totalBytes) {
    total = totalBytes;
    return 256;
  };
  EXPECT_EQ(RunOne(CountFor(8 * kMiB)).block.x, 256u);
  EXPECT_EQ(total, 8 * kMiB);
  params_["RCCL_DDA_LL128_AG_THREADS"] = 512;
  EXPECT_EQ(RunOne(CountFor(8 * kMiB)).block.x, 512u);
  params_.erase("RCCL_DDA_LL128_AG_THREADS");
  g_rcclDdaFabricAgLL128Threads = [](const ncclComm*, size_t) { return 0; };
  EXPECT_EQ(RunOne(CountFor(8 * kMiB)).block.x, 512u);
}

// The arch table's block cap for the gathered total bounds the grid.
TEST_F(DdaAllGatherFabricLL128Microtest, Launch_BlockBudgetFromArchTable) {
  size_t total = 0;
  g_rcclDdaFabricAgLL128Blocks = [&total](const ncclComm*, size_t totalBytes) {
    total = totalBytes;
    return 75;
  };
  const DdaLaunch& launch = RunOne(CountFor(8 * kMiB));
  EXPECT_EQ(total, 8 * kMiB);
  EXPECT_EQ(launch.grid.x, 75u);
  EXPECT_EQ(launch.grid.y, 1u);
  EXPECT_EQ(ncclAllGatherDdaFabricLL128Blocks(mock_.get(), CountFor(8 * kMiB), ncclFloat32), 75u);
}

TEST_F(DdaAllGatherFabricLL128Microtest, Blocks_SizedOnBytesNotElements) {
  EXPECT_EQ(ncclAllGatherDdaFabricLL128Blocks(mock_.get(), 17 * kSliceData / 2, ncclFloat16), 51u);
  EXPECT_EQ(ncclAllGatherDdaFabricLL128Blocks(mock_.get(), 17 * kSliceData / 2, ncclFloat32), 102u);
}

TEST_F(DdaAllGatherFabricLL128Microtest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
