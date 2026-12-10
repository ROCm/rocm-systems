/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/reduce_scatter/dda_reduce_scatter_ipc_ll.cu: eligibility on the IPC LL
// region and its bank, the IPC Simple grid or the table's wide grid, and the shard-kernel launch it shares with the
// fabric launcher (dda_ll_launch.cu).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_REDUCE_SCATTER_IPC_LL_CC_PATH
#include DDA_LL_LAUNCH_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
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

class DdaReduceScatterIpcLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    mock_.setIpcResourcesPresent();
    comm().rank = 7;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t recvcount, ncclDataType_t datatype = ncclFloat32, ncclRedOp_t op = ncclSum) {
    return ncclReduceScatterDdaIpcLLEligible(mock_.get(), kSendbuff, kRecvbuff, recvcount, datatype, op);
  }

  ncclResult_t Run(size_t recvcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclReduceScatterDdaIpcLL(kSendbuff, kRecvbuff, recvcount, datatype, ncclSum, mock_.get(), kStream);
  }

  const DdaLaunch& RunOne(size_t recvcount, ncclDataType_t datatype = ncclFloat32) {
    g_ddaLaunches.clear();
    EXPECT_EQ(Run(recvcount, datatype), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  const DdaLaunch& RunOneOn(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclReduceScatterDdaIpcLL(sendbuff, recvbuff, recvcount, datatype, ncclSum, mock_.get(), kStream),
              ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  DdaFabricMockComm mock_;
};

// The shard fits a 4 MiB bank's 256 KiB slot whatever the Simple scratch, reads no pointer, and needs epoch cells,
// scratch, the peer table and gfx942/gfx950. A fabric handler makes it the fabric launcher's, whatever its scratch.
TEST_F(DdaReduceScatterIpcLLMicrotest, Eligible_NeedsTheLLRegionAndFitsItsBank) {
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
  EXPECT_FALSE(Eligible(4));
  mock_.setIpcResourcesPresent();
  EXPECT_TRUE(ncclReduceScatterDdaIpcLLEligible(mock_.get(), reinterpret_cast<void*>(0x1002),
                                                reinterpret_cast<void*>(0x1002), 8, ncclBfloat16, ncclSum));
  comm().ddaLLEpochDev = nullptr;
  EXPECT_FALSE(Eligible(4));
  mock_.setIpcResourcesPresent();
  comm().archName = const_cast<char*>("gfx942");
  EXPECT_TRUE(Eligible(4));
  comm().archName = const_cast<char*>("gfx1250");
  EXPECT_FALSE(Eligible(4));
  for (int missing = 0; missing < 3; ++missing) {
    mock_.setIpcResourcesPresent();
    comm().ddaScratch = missing == 0 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 1 ? nullptr : comm().ddaPeerPtrsDev;
    // A fabric handler next to the IPC one: the fabric handler wins.
    comm().ddaFabricMemHandler =
        missing == 2 ? reinterpret_cast<ncclFabricMemHandler*>(0x1) : comm().ddaFabricMemHandler;
    EXPECT_FALSE(Eligible(4)) << "missing " << missing;
  }
}

TEST_F(DdaReduceScatterIpcLLMicrotest, Eligible_OnlySumAndTheDdaDatatypes) {
  for (ncclRedOp_t op : {ncclProd, ncclMax, ncclMin, ncclAvg}) {
    EXPECT_FALSE(Eligible(4, ncclFloat32, op)) << "op " << op;
  }
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  EXPECT_FALSE(Eligible(16, ncclInt32));
  EXPECT_FALSE(Eligible(0));
  EXPECT_FALSE(Eligible(2)) << "8 B shard";
}

TEST_F(DdaReduceScatterIpcLLMicrotest, Launch_PassesTheLLRegionPeersAndBank) {
  const DdaLaunch& launch = RunOne(64);
  EXPECT_EQ(launch.kernel, (Kernel<float, 8>()));
  EXPECT_EQ(launch.block.x, 512u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<float**>(0), mock_.ipcLLPeers<float>());
  EXPECT_EQ(launch.Arg<size_t>(3), 64u);
  EXPECT_EQ(launch.Arg<int>(5), 8);
  EXPECT_EQ(launch.Arg<size_t>(8), dda::common::kDdaIpcLLRegionBytes / 2);
}

// The IPC Simple kernel's grid for the shard (512-thread blocks) or the epoch cells; the reporter agrees.
TEST_F(DdaReduceScatterIpcLLMicrotest, Launch_GridIsTheIpcKernelGrid) {
  // {shard bytes, blocks}: 2K-64K total run one block; then 2, 4, ..., 24.
  const std::pair<size_t, unsigned> cases[] = {{256, 1},       {4u << 10, 1},   {8u << 10, 1},
                                               {16u << 10, 2}, {32u << 10, 4},  {256u << 10, 24}};
  for (const auto& [shard, blocks] : cases) {
    EXPECT_EQ(RunOne(shard / 4).grid.x, blocks) << "shard " << shard;
    EXPECT_EQ(ncclReduceScatterDdaIpcLLBlocks(mock_.get(), shard / 4, ncclFloat32), blocks) << "shard " << shard;
  }
  comm().ddaLLEpochLen = 10;
  EXPECT_EQ(RunOne((256u << 10) / 4).grid.x, 10u);
}

// In a table wide window: a block per 512 packets of the shard up to the window's blocks instead of the IPC Simple
// grid, still within the epoch cells; the window is asked for the gathered total, and the reporter agrees.
TEST_F(DdaReduceScatterIpcLLMicrotest, Launch_WideWindowSetsTheGrid) {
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
    EXPECT_EQ(ncclReduceScatterDdaIpcLLBlocks(mock_.get(), shard / 4, ncclFloat32), blocks) << "shard " << shard;
  }
  // Past the window (an env-raised RCCL_DDA_IPC_LL_THRESHOLD keeps RS on LL) the grid drops back to the IPC Simple one.
  const size_t pastShard = (64u << 10) + 16;
  const unsigned ipcGrid = nccl_dda_detail::ddaIpcSimpleGeom(pastShard, 1).first.x;
  EXPECT_LT(ipcGrid, 16u);
  EXPECT_EQ(RunOne(pastShard / 4).grid.x, ipcGrid);
  EXPECT_EQ(seenTotal, pastShard * 8);
  EXPECT_EQ(ncclReduceScatterDdaIpcLLBlocks(mock_.get(), pastShard / 4, ncclFloat32), ipcGrid);
  comm().ddaLLEpochLen = 10;
  EXPECT_EQ(RunOne((64u << 10) / 4).grid.x, 10u);
}

// recvbuff at sendbuff's self chunk (rank 7) takes the kInPlace kernel, which reads that chunk through recvbuff; any
// other recvbuff takes the plain one.
TEST_F(DdaReduceScatterIpcLLMicrotest, Launch_InPlaceTakesTheInPlaceKernel) {
  ASSERT_NE((Kernel<float, 8>()), (InPlaceKernel<float, 8>()));
  constexpr size_t kCount = 64;
  char* const send = static_cast<char*>(kSendbuff);
  const size_t shard = kCount * sizeof(float);
  EXPECT_EQ(RunOneOn(kSendbuff, send + 7 * shard, kCount, ncclFloat32).kernel, (InPlaceKernel<float, 8>()));
  EXPECT_EQ(RunOneOn(kSendbuff, send + 7 * shard, 2 * kCount, ncclBfloat16).kernel, (InPlaceKernel<bf16, 8>()));
  EXPECT_EQ(RunOneOn(kSendbuff, kRecvbuff, 2 * kCount, ncclBfloat16).kernel, (Kernel<bf16, 8>()));
}

TEST_F(DdaReduceScatterIpcLLMicrotest, Launch_EachDatatypeLaunchesItsOwnKernel) {
  EXPECT_EQ(RunOne(16, ncclFloat32).kernel, (Kernel<float, 8>()));
  EXPECT_EQ(RunOne(16, ncclFloat16).kernel, (Kernel<half, 8>()));
  EXPECT_EQ(RunOne(16, ncclBfloat16).kernel, (Kernel<bf16, 8>()));
  EXPECT_EQ(RunOne(16, ncclFloat8e4m3).kernel, (Kernel<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOne(16, ncclFloat8e5m2).kernel, (Kernel<dda::common::fp8e5m2, 8>()));
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
}

TEST_F(DdaReduceScatterIpcLLMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
