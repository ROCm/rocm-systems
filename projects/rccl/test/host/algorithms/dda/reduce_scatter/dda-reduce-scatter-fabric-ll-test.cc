/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/reduce_scatter/dda_reduce_scatter_fabric_ll.cu: eligibility against
// the fixed 1 MiB LL slot, the datatype dispatch, the packet grid and its epoch clamp, block counts and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_REDUCE_SCATTER_FABRIC_LL_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
constexpr size_t kMaxShardBytes = 1u << 20;
// Two banks of one 1 MiB-payload slot (2 MiB of 16 B packets) per rank.
constexpr size_t kScratchPerRank = 4u << 20;

template <typename T, int N>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaReduceScatterFabricLL<T, N>);
}

template <typename T, int N>
const void* InPlaceKernel() {
  return KernelPtr(&dda::common::ddaReduceScatterFabricLL<T, N, true>);
}

template <typename T>
const void* SpreadKernel() {
  return KernelPtr(&dda::common::ddaReduceScatterFabricSpreadLL<T, 0>);
}

class DdaReduceScatterFabricLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    comm().rank = 7;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t recvcount, ncclDataType_t datatype = ncclFloat32, ncclRedOp_t op = ncclSum) {
    return ncclReduceScatterDdaFabricLLEligible(mock_.get(), kSendbuff, kRecvbuff, recvcount, datatype, op);
  }

  ncclResult_t Run(size_t recvcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclReduceScatterDdaFabricLL(kSendbuff, kRecvbuff, recvcount, datatype, ncclSum, mock_.get(), kStream);
  }

  const DdaLaunch& RunOne(size_t recvcount, ncclDataType_t datatype = ncclFloat32) {
    g_ddaLaunches.clear();
    EXPECT_EQ(Run(recvcount, datatype), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  const DdaLaunch& RunOneOn(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclReduceScatterDdaFabricLL(sendbuff, recvbuff, recvcount, datatype, ncclSum, mock_.get(), kStream),
              ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  template <typename T>
  void ExpectLaunchOf(const DdaLaunch& launch, const void* kernel, size_t recvcount) {
    EXPECT_EQ(launch.kernel, kernel);
    ASSERT_EQ(launch.args.size(), 10u);
    EXPECT_EQ(launch.Arg<T**>(0), comm().ddaPeerPtrsDev);
    EXPECT_EQ(launch.Arg<T*>(1), kRecvbuff);
    EXPECT_EQ(launch.Arg<const T*>(2), kSendbuff);
    EXPECT_EQ(launch.Arg<size_t>(3), recvcount);
    EXPECT_EQ(launch.Arg<int>(4), 7);
    EXPECT_EQ(launch.Arg<int>(5), comm().nRanks);
    EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
    EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
    EXPECT_EQ(launch.Arg<size_t>(8), dda::common::ddaBankSize(comm().ddaScratchBytes));
    EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(9).flag, comm().abortFlagDev);
  }

  DdaFabricMockComm mock_;
};

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_BaselineFp32Sum) {
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclReduceScatterDdaFabricLLEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32, ncclSum));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_NeedsHandlerScratchAndPeersButNotBarrier) {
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

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_RanksFromTwoTo144) {
  comm().nRanks = 1;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 2;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 144;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 145;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_OnlySum) {
  for (ncclRedOp_t op : {ncclProd, ncclMax, ncclMin, ncclAvg}) {
    EXPECT_FALSE(Eligible(4, ncclFloat32, op)) << "op " << op;
  }
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_OnlyDatatypesTheDdaGateAdmits) {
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

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_ShardBytesMultipleOf16UpTo1MiB) {
  EXPECT_FALSE(Eligible(2));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(kMaxShardBytes / 4));
  EXPECT_FALSE(Eligible(kMaxShardBytes / 4 + 4));
}

// Eligibility ignores the buffers, so ranks whose pointers differ in alignment still agree.
TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_IgnoresBufferAlignment) {
  char* const base = reinterpret_cast<char*>(0x10000);
  EXPECT_TRUE(ncclReduceScatterDdaFabricLLEligible(mock_.get(), base + 8, kRecvbuff, 4, ncclFloat32, ncclSum));
  EXPECT_TRUE(ncclReduceScatterDdaFabricLLEligible(mock_.get(), kSendbuff, base + 4, 4, ncclFloat32, ncclSum));
  EXPECT_TRUE(ncclReduceScatterDdaFabricLLEligible(mock_.get(), base + 2, base + 2, 8, ncclBfloat16, ncclSum));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_ScratchMustHoldBothBanksOfFixedSlots) {
  comm().ddaScratchBytes = 8 * kScratchPerRank;
  EXPECT_TRUE(Eligible(4));
  comm().ddaScratchBytes = 8 * kScratchPerRank - 1;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 4;
  comm().ddaScratchBytes = 4 * kScratchPerRank;
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_EachDatatypeLaunchesItsOwnKernel) {
  ExpectLaunchOf<float>(RunOne(16, ncclFloat32), Kernel<float, 8>(), 16);
  ExpectLaunchOf<half>(RunOne(16, ncclFloat16), Kernel<half, 8>(), 16);
  ExpectLaunchOf<bf16>(RunOne(16, ncclBfloat16), Kernel<bf16, 8>(), 16);
  ExpectLaunchOf<dda::common::fp8e4m3>(RunOne(16, ncclFloat8e4m3), Kernel<dda::common::fp8e4m3, 8>(), 16);
  ExpectLaunchOf<dda::common::fp8e5m2>(RunOne(16, ncclFloat8e5m2), Kernel<dda::common::fp8e5m2, 8>(), 16);
  comm().nRanks = dda::common::kDdaLLRsSpreadMinRanks;
  ExpectLaunchOf<float>(RunOne(16, ncclFloat32), SpreadKernel<float>(), 16);
  ExpectLaunchOf<half>(RunOne(16, ncclFloat16), SpreadKernel<half>(), 16);
  ExpectLaunchOf<bf16>(RunOne(16, ncclBfloat16), SpreadKernel<bf16>(), 16);
  ExpectLaunchOf<dda::common::fp8e4m3>(RunOne(16, ncclFloat8e4m3), SpreadKernel<dda::common::fp8e4m3>(), 16);
  ExpectLaunchOf<dda::common::fp8e5m2>(RunOne(16, ncclFloat8e5m2), SpreadKernel<dda::common::fp8e5m2>(), 16);
}

// The shard and spread kernels. Each launch takes the stop event, so the loop re-arms it.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_TakesTheStopEventOnTheStream) {
  for (int nRanks : {8, dda::common::kDdaLLRsSpreadMinRanks}) {
    SCOPED_TRACE(::testing::Message() << "nRanks " << nRanks);
    comm().nRanks = nRanks;
    comm().addonStopEvent = kStopEvent;
    const DdaLaunch& launch = RunOne(4);
    EXPECT_EQ(launch.block.x, 256u);
    EXPECT_EQ(launch.stream, kStream);
    EXPECT_EQ(launch.startEvent, nullptr);
    EXPECT_EQ(launch.stopEvent, kStopEvent);
    EXPECT_EQ(comm().addonStopEvent, nullptr);
    EXPECT_EQ(launch.sharedMemBytes, 0u);
    EXPECT_EQ(launch.flags, 0u);
  }
}

// From kDdaLLRsSpreadMinRanks ranks the spread kernel runs instead.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_FourAndEightRanksUnrolledOthersRuntime) {
  const std::pair<int, const void*> cases[] = {{4, Kernel<float, 4>()},
                                               {8, Kernel<float, 8>()},
                                               {2, Kernel<float, 0>()},
                                               {5, Kernel<float, 0>()},
                                               {15, Kernel<float, 0>()},
                                               {16, SpreadKernel<float>()},
                                               {144, SpreadKernel<float>()}};
  for (const auto& [nRanks, kernel] : cases) {
    comm().nRanks = nRanks;
    const DdaLaunch& launch = RunOne(4);
    EXPECT_EQ(launch.kernel, kernel) << "nRanks " << nRanks;
    EXPECT_EQ(launch.Arg<int>(5), nRanks);
  }
}

// A block per 256 packets (2 KiB) of the shard, capped at ddaFabricMaxBlocks and at the epoch cells.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_GridFollowsShardPacketsWithinCaps) {
  EXPECT_EQ(RunOne(1, ncclFloat16).grid.x, 1u);
  EXPECT_EQ(RunOne(512).grid.x, 1u);
  EXPECT_EQ(RunOne(516).grid.x, 2u);
  EXPECT_EQ(RunOne(1024, ncclFloat16).grid.x, 1u);
  EXPECT_EQ(RunOne(1u << 16).grid.x, 128u);
  comm().ddaFabricMaxBlocks = 6;
  EXPECT_EQ(RunOne(1u << 18).grid.x, 6u);
  comm().ddaFabricMaxBlocks = 0;
  EXPECT_EQ(RunOne(1u << 18).grid.x, 1u);
  comm().ddaFabricMaxBlocks = 256;
  comm().ddaLLEpochLen = 9;
  EXPECT_EQ(RunOne(1u << 18).grid.x, 9u);
  comm().ddaLLEpochLen = 0;
  EXPECT_EQ(RunOne(1u << 18).grid.x, 1u);
}

// The spread kernel puts a block on every 256 packets (2 KiB) of the whole message, 16 shards here, within the same
// caps, and its slices are whole 128 B lines.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_SpreadGridFollowsMessagePacketsWithinCaps) {
  comm().nRanks = dda::common::kDdaLLRsSpreadMinRanks;
  const DdaLaunch& launch = RunOne(32);
  EXPECT_EQ(launch.kernel, (SpreadKernel<float>()));
  EXPECT_EQ(launch.block.x, 256u);
  EXPECT_EQ(launch.grid.x, 1u);
  EXPECT_EQ(RunOne(1, ncclFloat16).grid.x, 1u);
  EXPECT_EQ(RunOne(34).grid.x, 2u);
  EXPECT_EQ(RunOne(64, ncclFloat16).grid.x, 1u);
  EXPECT_EQ(RunOne(1u << 12).grid.x, 128u);
  comm().ddaFabricMaxBlocks = 6;
  EXPECT_EQ(RunOne(1u << 18).grid.x, 6u);
  comm().ddaFabricMaxBlocks = 256;
  comm().ddaLLEpochLen = 9;
  EXPECT_EQ(RunOne(1u << 18).grid.x, 9u);
  // 32768 packets in 176-packet slices fill 187 of 192 blocks.
  comm().ddaLLEpochLen = 256;
  comm().ddaFabricMaxBlocks = 192;
  EXPECT_EQ(RunOne(1u << 16).grid.x, 187u);
}

// The reported block count is the launch grid, caps included, for both kernels.
TEST_F(DdaReduceScatterFabricLLMicrotest, Blocks_MatchTheLaunchedGrid) {
  struct Case {
    size_t count;
    ncclDataType_t datatype;
  };
  const Case cases[] = {{4, ncclFloat32}, {68, ncclFloat32}, {516, ncclFloat32}, {1u << 16, ncclBfloat16}};
  for (int nRanks : {8, dda::common::kDdaLLRsSpreadMinRanks}) {
    comm().nRanks = nRanks;
    for (int maxBlocks : {256, 192, 6}) {
      comm().ddaFabricMaxBlocks = maxBlocks;
      for (const Case& c : cases) {
        EXPECT_EQ(ncclReduceScatterDdaFabricLLBlocks(mock_.get(), c.count, c.datatype),
                  RunOne(c.count, c.datatype).grid.x)
          << "nRanks " << nRanks << " count " << c.count << " maxBlocks " << maxBlocks;
      }
    }
  }
}

// The slot stride is the fixed one wherever the fabric bank holds it, else the 4 MiB IPC bank's per-rank share.
TEST_F(DdaReduceScatterFabricLLMicrotest, SlotPkts_FixedStrideElseTheBankShare) {
  using dda::common::ddaLLRsSlotPkts;
  using dda::common::kDdaLLRsSlotStridePkts;
  EXPECT_EQ(ddaLLRsSlotPkts(dda::common::ddaLLRsBankBytes(8), 8), kDdaLLRsSlotStridePkts);
  EXPECT_EQ(ddaLLRsSlotPkts(dda::common::ddaBankSize(SIZE_MAX), 8), kDdaLLRsSlotStridePkts);
  EXPECT_EQ(ddaLLRsSlotPkts(dda::common::kDdaIpcLLRegionBytes / 2, 8), 32768u);
  EXPECT_EQ(ddaLLRsSlotPkts(dda::common::ddaLLRsBankBytes(8) - 16, 8), kDdaLLRsSlotStridePkts - 16);
}

// IPC: the shard fits a 4 MiB bank's 256 KiB slot whatever the Simple scratch, reads no pointer, and needs epoch cells
// and gfx942/gfx950.
// The fabric banks live in that scratch, so on the fabric handler the same 4 KiB scratch takes even a 16 B shard out.
TEST_F(DdaReduceScatterFabricLLMicrotest, Eligible_IpcNeedsTheLLRegionAndFitsItsBank) {
  mock_.setIpcResourcesPresent();
  EXPECT_TRUE(Eligible(4));
  EXPECT_TRUE(Eligible((256u << 10) / 4));
  EXPECT_FALSE(Eligible((256u << 10) / 4 + 4));
  comm().ddaScratchBytes = 4096;
  EXPECT_TRUE(Eligible((256u << 10) / 4));
  EXPECT_FALSE(Eligible((256u << 10) / 4 + 4));
  comm().ddaIpcMemHandler = nullptr;
  comm().ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);
  EXPECT_FALSE(Eligible(4));
  comm().ddaScratchBytes = 8 * kScratchPerRank;
  EXPECT_TRUE(Eligible((256u << 10) / 4));
  mock_.setIpcResourcesPresent();
  EXPECT_TRUE(ncclReduceScatterDdaFabricLLEligible(mock_.get(), reinterpret_cast<void*>(0x1002),
                                                   reinterpret_cast<void*>(0x1002), 8, ncclBfloat16, ncclSum));
  comm().ddaLLEpochDev = nullptr;
  EXPECT_FALSE(Eligible(4));
  mock_.setIpcResourcesPresent();
  comm().archName = const_cast<char*>("gfx942");
  EXPECT_TRUE(Eligible(4));
  comm().archName = const_cast<char*>("gfx1250");
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_IpcPassesTheLLRegionPeersAndBank) {
  mock_.setIpcResourcesPresent();
  const DdaLaunch& launch = RunOne(64);
  EXPECT_EQ(launch.kernel, (Kernel<float, 8>()));
  EXPECT_EQ(launch.block.x, 512u);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<float**>(0), mock_.ipcLLPeers<float>());
  EXPECT_EQ(launch.Arg<size_t>(3), 64u);
  EXPECT_EQ(launch.Arg<int>(5), 8);
  EXPECT_EQ(launch.Arg<size_t>(8), dda::common::kDdaIpcLLRegionBytes / 2);
}

// The IPC grid is the IPC Simple kernel's for the shard (512-thread blocks) or the epoch cells; the reporter agrees.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_IpcGridIsTheIpcKernelGrid) {
  mock_.setIpcResourcesPresent();
  // {shard bytes, blocks}: 2K-64K total run one block; then 2, 4, ..., 24.
  const std::pair<size_t, unsigned> cases[] = {{256, 1},       {4u << 10, 1},   {8u << 10, 1},
                                               {16u << 10, 2}, {32u << 10, 4},  {256u << 10, 24}};
  for (const auto& [shard, blocks] : cases) {
    EXPECT_EQ(RunOne(shard / 4).grid.x, blocks) << "shard " << shard;
    EXPECT_EQ(ncclReduceScatterDdaFabricLLBlocks(mock_.get(), shard / 4, ncclFloat32), blocks) << "shard " << shard;
  }
  comm().ddaLLEpochLen = 10;
  EXPECT_EQ(RunOne((256u << 10) / 4).grid.x, 10u);
}

// IPC in a table wide window: a block per 512 packets of the shard up to the window's blocks instead of the IPC Simple
// grid, still within the epoch cells; the window is asked for the gathered total, and the reporter agrees.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_IpcWideWindowSetsTheGrid) {
  mock_.setIpcResourcesPresent();
  size_t seenTotal = 0;
  g_rcclDdaIpcLLWideBlocks = [&](const ncclComm*, ncclFunc_t func, size_t totalBytes) {
    EXPECT_EQ(func, ncclFuncReduceScatter);
    seenTotal = totalBytes;
    return totalBytes >= (64u << 10) && totalBytes <= (512u << 10) ? 16u : 0u;
  };
  // {shard bytes, blocks}: 32 KiB total keeps the IPC Simple grid; 64 KiB to 512 KiB take 2, 4, 8 and 16.
  const std::pair<size_t, unsigned> cases[] = {{4u << 10, 1}, {8u << 10, 2}, {16u << 10, 4}, {32u << 10, 8},
                                               {64u << 10, 16}};
  for (const auto& [shard, blocks] : cases) {
    EXPECT_EQ(RunOne(shard / 4).grid.x, blocks) << "shard " << shard;
    EXPECT_EQ(seenTotal, shard * 8) << "shard " << shard;
    EXPECT_EQ(ncclReduceScatterDdaFabricLLBlocks(mock_.get(), shard / 4, ncclFloat32), blocks) << "shard " << shard;
  }
  // Past the window (an env-raised RCCL_DDA_IPC_LL_THRESHOLD keeps RS on LL) the grid drops back to the IPC Simple one.
  const size_t pastShard = (64u << 10) + 16;
  const unsigned ipcGrid = nccl_dda_detail::ddaIpcSimpleGeom(pastShard, 1).first.x;
  EXPECT_LT(ipcGrid, 16u);
  EXPECT_EQ(RunOne(pastShard / 4).grid.x, ipcGrid);
  EXPECT_EQ(seenTotal, pastShard * 8);
  EXPECT_EQ(ncclReduceScatterDdaFabricLLBlocks(mock_.get(), pastShard / 4, ncclFloat32), ipcGrid);
  comm().ddaLLEpochLen = 10;
  EXPECT_EQ(RunOne((64u << 10) / 4).grid.x, 10u);
}

// recvbuff at sendbuff's self chunk (rank 7) takes the kInPlace kernel, which reads that chunk through recvbuff; any
// other recvbuff, another rank's chunk or sendbuff itself, takes the plain one. IPC and fabric alike.
TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_InPlaceTakesTheInPlaceKernel) {
  ASSERT_NE((Kernel<float, 8>()), (InPlaceKernel<float, 8>()));
  constexpr size_t kCount = 64;
  char* const send = static_cast<char*>(kSendbuff);
  const size_t shard = kCount * sizeof(float);
  const std::pair<int, std::pair<const void*, const void*>> cases[] = {
      {8, {Kernel<float, 8>(), InPlaceKernel<float, 8>()}},
      {4, {Kernel<float, 4>(), InPlaceKernel<float, 4>()}},
      {12, {Kernel<float, 0>(), InPlaceKernel<float, 0>()}}};
  for (const auto& [nRanks, kernels] : cases) {
    comm().nRanks = nRanks;
    comm().rank = nRanks == 4 ? 3 : 7;
    void* self = send + comm().rank * shard;
    const DdaLaunch& launch = RunOneOn(kSendbuff, self, kCount, ncclFloat32);
    EXPECT_EQ(launch.kernel, kernels.second) << "nRanks " << nRanks;
    EXPECT_EQ(launch.Arg<float*>(1), self);
    EXPECT_EQ(launch.Arg<const float*>(2), kSendbuff);
    EXPECT_EQ(RunOneOn(kSendbuff, send + (comm().rank - 1) * shard, kCount, ncclFloat32).kernel, kernels.first)
      << "nRanks " << nRanks;
    EXPECT_EQ(RunOneOn(kSendbuff, kSendbuff, kCount, ncclFloat32).kernel, kernels.first) << "nRanks " << nRanks;
  }
  mock_.setIpcResourcesPresent();
  comm().rank = 7;
  EXPECT_EQ(RunOneOn(kSendbuff, send + 7 * shard, kCount, ncclFloat32).kernel, (InPlaceKernel<float, 8>()));
  EXPECT_EQ(RunOneOn(kSendbuff, send + 7 * shard, 2 * kCount, ncclBfloat16).kernel, (InPlaceKernel<bf16, 8>()));
  EXPECT_EQ(RunOneOn(kSendbuff, kRecvbuff, 2 * kCount, ncclBfloat16).kernel, (Kernel<bf16, 8>()));
}

TEST_F(DdaReduceScatterFabricLLMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  for (int nRanks : {8, dda::common::kDdaLLRsSpreadMinRanks}) {
    comm().nRanks = nRanks;
    EXPECT_EQ(Run(4), ncclUnhandledCudaError) << "nRanks " << nRanks;
  }
}

}  // namespace
