/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for dda_alltoall_fabric_ll128.cu: eligibility (slot capacity, epoch cells,
// alignment), the warp-per-slice grid and its caps, and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "../common/DdaFabricTestHelpers.hpp"
#include "../common/ScopedEnvVar.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_ALLTOALL_FABRIC_LL128_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;
using RcclUnitTesting::ScopedEnvVar;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
// A 2 KiB wire slice carries 1920 bytes, 480 floats; one warp moves one slice.
constexpr size_t kSliceFloats = 480;
// 256 threads = 8 warps per block.
constexpr size_t kWarpsPerBlock = 8;

const void* Kernel() {
  return KernelPtr(&dda::common::ddaAllToAllFabricLL128<int8_t>);
}

class DdaAlltoallFabricLL128Microtest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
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

  bool Eligible(size_t count, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllToAllDdaFabricLL128Eligible(mock_.get(), kSendbuff, kRecvbuff, count, datatype);
  }

  ncclResult_t Run(size_t count, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllToAllDdaFabricLL128(kSendbuff, kRecvbuff, count, datatype, mock_.get(), kStream);
  }

  const DdaLaunch& RunOne(size_t count) {
    g_ddaLaunches.clear();
    EXPECT_EQ(Run(count), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
  ScopedEnvVar lpb_{"RCCL_DDA_LL128_A2A_LPB", nullptr};
  ScopedEnvVar maxBpp_{"RCCL_DDA_LL128_A2A_MAXBPP", nullptr};
};

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_BaselineFp32) {
  EXPECT_TRUE(Eligible(4));
}

// LL128 is gated by RCCL_DDA_LL128 alone; RCCL_DDA_LL only controls the LL tier.
TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_DdaLLZeroDoesNotGateLL128) {
  params_["RCCL_DDA_LL"] = 0;
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclAllToAllDdaFabricLL128Eligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_NeedsHandlerScratchAndPeersButNotBarrier) {
  comm().ddaFabricBarrierState = nullptr;
  EXPECT_TRUE(Eligible(4));
  for (int missing = 0; missing < 3; ++missing) {
    mock_.setFabricResourcesPresent(true);
    comm().ddaFabricMemHandler = missing == 0 ? nullptr : comm().ddaFabricMemHandler;
    comm().ddaRegionLL128.self = missing == 1 ? nullptr : comm().ddaRegionLL128.self;
    comm().ddaRegionLL128.peersDev = missing == 2 ? nullptr : comm().ddaRegionLL128.peersDev;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
}

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_RanksFromTwoTo144) {
  comm().nRanks = 1;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 2;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 144;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 145;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_OnlyDatatypesTheDdaGateAdmits) {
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

TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_PerPeerBytesMultipleOf16) {
  EXPECT_FALSE(Eligible(2));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(16, ncclBfloat16));
}

// Each bank holds nRanks slots of whole 2 KiB slices; a slot of S slices carries S * 1920 bytes.
TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_PerPeerBytesUpToTheSlotCapacity) {
  constexpr size_t kSlices = 10;
  comm().ddaRegionLL128.bytes = 2 * 4 * kSlices * 2048;
  EXPECT_TRUE(Eligible(kSlices * kSliceFloats));
  EXPECT_FALSE(Eligible(kSlices * kSliceFloats + 4));
  comm().ddaRegionLL128.bytes = 2 * 4 * kSlices * 2048 - 1;
  EXPECT_FALSE(Eligible(kSlices * kSliceFloats));
  EXPECT_TRUE(Eligible((kSlices - 1) * kSliceFloats));
}

// The grid is capped at the epoch cells and a column serves several peers, so one cell is enough.
TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_NeedsAnEpochCell) {
  comm().ddaLLEpochLen = 1;
  EXPECT_TRUE(Eligible(4));
  comm().ddaLLEpochLen = 0;
  EXPECT_FALSE(Eligible(4));
  comm().ddaLLEpochLen = 256;
  comm().ddaLLEpochDev = nullptr;
  EXPECT_FALSE(Eligible(4));
}

// Eligibility ignores the buffers, so ranks whose pointers differ in alignment still agree.
TEST_F(DdaAlltoallFabricLL128Microtest, Eligible_IgnoresBufferAlignment) {
  char* const base = reinterpret_cast<char*>(0x10000);
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base, base + 16, 4, ncclFloat32));
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base + 4, base + 8, 4, ncclFloat32));
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base + 2, base + 16, 8, ncclBfloat16));
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base, base + 1, 16, ncclFloat8e4m3));
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base + 4, base + 4, 4, ncclFloat32));
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base + 2, base + 2, 8, ncclBfloat16));
  EXPECT_TRUE(ncclAllToAllDdaFabricLL128Eligible(mock_.get(), base + 1, base + 1, 16, ncclFloat8e4m3));
}

TEST_F(DdaAlltoallFabricLL128Microtest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

// One kernel for every rank count: the rank count only sizes the slots and rotates the peers.
TEST_F(DdaAlltoallFabricLL128Microtest, Launch_OneKernelForEveryRankCount) {
  for (int nRanks : {2, 3, 4, 8, 144}) {
    comm().nRanks = nRanks;
    const DdaLaunch& launch = RunOne(4);
    EXPECT_EQ(launch.kernel, Kernel()) << "nRanks " << nRanks;
    EXPECT_EQ(launch.grid.x, static_cast<unsigned>(nRanks - 1)) << "no self column";
    EXPECT_EQ(launch.Arg<int>(5), nRanks);
  }
}

TEST_F(DdaAlltoallFabricLL128Microtest, Launch_PassesBuffersSlicesBankAndAbortFlag) {
  // Each region its own size, so a bank taken from another region's size fails the literal check.
  comm().ddaScratchBytes = size_t{64} << 20;
  comm().ddaRegionLL.bytes = size_t{6} << 20;
  comm().ddaRegionLL128.bytes = size_t{10} << 20;
  ASSERT_EQ(Run(8, ncclBfloat16), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel());
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  ASSERT_EQ(launch.args.size(), 11u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), comm().ddaRegionLL128.peersDev);
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const int8_t*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 16u);
  EXPECT_EQ(launch.Arg<int>(4), 2);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 1u);
  EXPECT_EQ(launch.Arg<size_t>(9), size_t{5} << 20);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(10).flag, comm().abortFlagDev);
}

// One warp per slice: blocks per column = ceil(slices / 8), within the column's share of the CU budget.
TEST_F(DdaAlltoallFabricLL128Microtest, Launch_BlocksPerColumnFollowSlicesPerWarp) {
  const size_t perBlock = kWarpsPerBlock * kSliceFloats;
  const unsigned cap = 256 / 3;
  const std::pair<size_t, unsigned> cases[] = {
      {4, 1}, {perBlock, 1}, {perBlock + 4, 2}, {cap * perBlock, cap}, {(cap + 20) * perBlock, cap}};
  for (const auto& [count, bpp] : cases) {
    const DdaLaunch& launch = RunOne(count);
    EXPECT_EQ(launch.grid.x, 3u);
    EXPECT_EQ(launch.grid.y, bpp) << "count " << count;
    EXPECT_EQ(launch.block.x, 256u);
    EXPECT_EQ(ncclAllToAllDdaFabricLL128Blocks(mock_.get(), count, ncclFloat32), 3 * bpp);
  }
}

TEST_F(DdaAlltoallFabricLL128Microtest, Launch_GridStaysWithinTheEpochCellsAndCuBudget) {
  const size_t big = 1000 * kWarpsPerBlock * kSliceFloats;
  comm().ddaLLEpochLen = 13;
  EXPECT_EQ(RunOne(big).grid.y, 4u);
  comm().ddaLLEpochLen = 3;
  EXPECT_EQ(RunOne(big).grid.y, 1u);
  comm().ddaLLEpochLen = 256;
  comm().ddaFabricMaxBlocks = 30;
  EXPECT_EQ(RunOne(big).grid.y, 10u);
  comm().ddaFabricMaxBlocks = 2;
  const DdaLaunch& narrow = RunOne(big);
  EXPECT_EQ(narrow.grid.x, 2u) << "below the peer count, columns serve several peers";
  EXPECT_EQ(narrow.grid.y, 1u);
  EXPECT_EQ(ncclAllToAllDdaFabricLL128Blocks(mock_.get(), big, ncclFloat32), 2u);
}

// The grid stays within the cap at any peer count, with at least one block per column.
TEST(DdaPeerGrid, GridStaysWithinTheCap) {
  struct Case {
    int nPeers;
    size_t wanted;
    size_t cap;
    unsigned cols;
    unsigned perCol;
  };
  const Case cases[] = {{7, 4, 64, 7, 4},   {7, 100, 64, 7, 9}, {143, 8, 64, 64, 1},
                        {143, 1, 256, 143, 1}, {3, 0, 2, 2, 1},   {3, 5, 0, 1, 1}};
  for (const Case& c : cases) {
    const auto grid = dda::common::ddaPeerGrid(c.nPeers, c.wanted, c.cap);
    EXPECT_EQ(grid.cols, c.cols) << c.nPeers << " peers, cap " << c.cap;
    EXPECT_EQ(grid.blocksPerCol, c.perCol) << c.nPeers << " peers, cap " << c.cap;
    EXPECT_LE((size_t)grid.cols * grid.blocksPerCol, c.cap < 1 ? 1 : c.cap);
  }
}

// RCCL_DDA_LL128_A2A_LPB counts 120-byte lines per block: one 480-float slice is 16 lines.
TEST_F(DdaAlltoallFabricLL128Microtest, Launch_LinesPerBlockAndMaxBlocksPerPeerFromEnv) {
  const size_t big = 64 * kWarpsPerBlock * kSliceFloats;
  {
    ScopedEnvVar lpb("RCCL_DDA_LL128_A2A_LPB", "4");
    EXPECT_EQ(RunOne(kSliceFloats).grid.y, 4u);
    EXPECT_EQ(RunOne(4).grid.y, 1u);
    ScopedEnvVar whole("RCCL_DDA_LL128_A2A_LPB", "16");
    EXPECT_EQ(RunOne(kSliceFloats).grid.y, 1u);
    ScopedEnvVar one("RCCL_DDA_LL128_A2A_LPB", "1");
    EXPECT_EQ(RunOne(big).grid.y, 256u / 3) << "LPB stays within the CU budget";
    ScopedEnvVar maxBpp("RCCL_DDA_LL128_A2A_MAXBPP", "3");
    EXPECT_EQ(RunOne(kSliceFloats).grid.y, 3u) << "MAXBPP caps the LPB grid";
  }
  {
    ScopedEnvVar maxBpp("RCCL_DDA_LL128_A2A_MAXBPP", "3");
    EXPECT_EQ(RunOne(big).grid.y, 3u);
    ScopedEnvVar one("RCCL_DDA_LL128_A2A_MAXBPP", "1");
    EXPECT_EQ(RunOne(big).grid.y, 1u);
  }
  {
    ScopedEnvVar aboveCap("RCCL_DDA_LL128_A2A_MAXBPP", "1000");
    EXPECT_EQ(RunOne(big).grid.y, 64u);
  }
  for (const char* bad : {"", "0", "-2", "x"}) {
    ScopedEnvVar lpb("RCCL_DDA_LL128_A2A_LPB", bad);
    ScopedEnvVar maxBpp("RCCL_DDA_LL128_A2A_MAXBPP", bad);
    EXPECT_EQ(RunOne(kSliceFloats).grid.y, 1u) << "env '" << bad << "'";
    EXPECT_EQ(RunOne(big).grid.y, 64u) << "env '" << bad << "'";
  }
}

// The arch table's block budget is split across the peer columns; it sees the total, nRanks x the chunk.
TEST_F(DdaAlltoallFabricLL128Microtest, Launch_BlockBudgetFromTheArchTable) {
  const size_t big = 64 * kWarpsPerBlock * kSliceFloats;
  size_t seenTotal = 0;
  g_rcclDdaFabricA2aLL128Blocks = [&seenTotal](const ncclComm*, size_t totalBytes) {
    seenTotal = totalBytes;
    return 30;
  };
  EXPECT_EQ(RunOne(big).grid.y, 10u);
  EXPECT_EQ(seenTotal, 4 * big * sizeof(float));
  g_rcclDdaFabricA2aLL128Blocks = [](const ncclComm*, size_t) { return 1; };
  const DdaLaunch& one = RunOne(big);
  EXPECT_EQ(one.grid.x, 1u) << "one column serves every peer";
  EXPECT_EQ(one.grid.y, 1u);
}

// The arch table's block size applies unless RCCL_DDA_LL128_A2A_THREADS gives a valid one.
TEST_F(DdaAlltoallFabricLL128Microtest, Launch_ThreadsFromTheArchTable) {
  g_rcclDdaFabricA2aLL128Threads = [](const ncclComm*, size_t) { return 512; };
  EXPECT_EQ(RunOne(4).block.x, 512u);
  params_["RCCL_DDA_LL128_A2A_THREADS"] = 128;
  EXPECT_EQ(RunOne(4).block.x, 128u);
}

TEST_F(DdaAlltoallFabricLL128Microtest, Launch_ThreadsOverrideMustBeAWarpMultipleUpTo1024) {
  const std::pair<int64_t, unsigned> cases[] = {{256, 256}, {32, 32},  {1024, 1024}, {16, 256},
                                                {48, 256},  {1056, 256}, {0, 256}};
  for (const auto& [env, threads] : cases) {
    params_["RCCL_DDA_LL128_A2A_THREADS"] = env;
    EXPECT_EQ(RunOne(4).block.x, threads) << "DDA_LL128_A2A_THREADS " << env;
  }
}

TEST_F(DdaAlltoallFabricLL128Microtest, Blocks_SizedOnBytesNotElements) {
  const size_t count = 2 * kWarpsPerBlock * kSliceFloats;
  EXPECT_EQ(ncclAllToAllDdaFabricLL128Blocks(mock_.get(), count, ncclFloat16), 3u);
  EXPECT_EQ(ncclAllToAllDdaFabricLL128Blocks(mock_.get(), count, ncclFloat32), 6u);
}

TEST_F(DdaAlltoallFabricLL128Microtest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
