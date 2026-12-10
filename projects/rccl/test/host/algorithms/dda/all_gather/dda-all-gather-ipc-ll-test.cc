/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_gather/dda_all_gather_ipc_ll.cu: eligibility on the IPC LL region
// and the table's wide window, the block-per-peer grid within the window's blocks, and the launch it shares with the
// fabric launcher (dda_ll_launch.cu).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_ALL_GATHER_IPC_LL_CC_PATH
#include DDA_LL_LAUNCH_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);

template <int N>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaAllGatherFabricLL<int8_t, N>);
}

template <int N>
const void* InPlaceKernel() {
  return KernelPtr(&dda::common::ddaAllGatherFabricLL<int8_t, N, true>);
}

class DdaAllGatherIpcLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
    mock_.setIpcResourcesPresent();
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
    return ncclAllGatherDdaIpcLLEligible(mock_.get(), kSendbuff, kRecvbuff, sendcount, datatype);
  }

  ncclResult_t Run(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaIpcLL(kSendbuff, kRecvbuff, sendcount, datatype, mock_.get(), kStream);
  }

  const DdaLaunch& RunOneOn(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllGatherDdaIpcLL(sendbuff, recvbuff, sendcount, datatype, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
};

// The 8-rank single-node LL region with its epoch cells, the table's wide window for the gathered total (not the
// LL cap), and the shard within a 4 MiB bank's 256 KiB slot whatever the Simple scratch holds. No pointer is read.
TEST_F(DdaAllGatherIpcLLMicrotest, Eligible_NeedsTheLLRegionAndTheWideWindow) {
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
  EXPECT_TRUE(ncclAllGatherDdaIpcLLEligible(mock_.get(), reinterpret_cast<void*>(0x1002),
                                            reinterpret_cast<void*>(0x1002), 4096, ncclBfloat16));
  for (int missing = 0; missing < 8; ++missing) {
    mock_.setIpcResourcesPresent();
    comm().ddaLLEpochDev = missing == 0 ? nullptr : comm().ddaLLEpochDev;
    comm().nRanks = missing == 1 ? 4 : comm().nRanks;
    comm().nNodes = missing == 2 ? 2 : comm().nNodes;
    comm().ddaIpcMemHandler = missing == 3 ? nullptr : comm().ddaIpcMemHandler;
    comm().ddaLLEpochLen = missing == 4 ? 0 : comm().ddaLLEpochLen;
    comm().ddaScratch = missing == 5 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 6 ? nullptr : comm().ddaPeerPtrsDev;
    // A fabric handler next to the IPC one: the fabric handler wins.
    comm().ddaFabricMemHandler =
        missing == 7 ? reinterpret_cast<ncclFabricMemHandler*>(0x1) : comm().ddaFabricMemHandler;
    EXPECT_FALSE(Eligible((64u << 10) / (sizeof(float) * comm().nRanks))) << "missing " << missing;
  }
}

// A fabric comm (gfx1250, fabric handler) is the fabric launcher's, never this one's.
TEST_F(DdaAllGatherIpcLLMicrotest, Eligible_NeverOnAFabricComm) {
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 16u; };
  EXPECT_TRUE(Eligible((64u << 10) / 32));
  mock_.reset();
  EXPECT_FALSE(Eligible((64u << 10) / 32));
}

TEST_F(DdaAllGatherIpcLLMicrotest, Launch_PassesTheLLRegionPeersAndBank) {
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 16u; };
  ASSERT_EQ(Run((64u << 10) / 32), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel<8>());
  EXPECT_EQ(launch.block.x, 512u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), mock_.ipcLLPeers<int8_t>());
  EXPECT_EQ(launch.Arg<size_t>(3), 8u << 10);
  EXPECT_EQ(launch.Arg<int>(5), 8);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<size_t>(8), dda::common::kDdaIpcLLRegionBytes / 2);
}

// A 512-thread block column per peer, rows for the shard within the window's blocks per peer and at most
// kDdaLLAgMaxBlocksPerPeer; the reporter agrees, and the blocks are asked for the gathered total.
TEST_F(DdaAllGatherIpcLLMicrotest, Launch_GridIsAColumnPerPeerWithinTheWindowBlocks) {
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
    EXPECT_EQ(ncclAllGatherDdaIpcLLBlocks(mock_.get(), c.shard / 4, ncclFloat32), 8 * c.rows);
  }
  // A column per peer still, but no more rows than the epoch cells hold.
  budget = 16;
  comm().ddaLLEpochLen = 8;
  EXPECT_EQ(ncclAllGatherDdaIpcLLBlocks(mock_.get(), (16u << 10) / 4, ncclFloat32), 8u);
}

// sendbuff at recvbuff's self slot takes the kInPlace kernel, which reads that slot through recvbuff; any other
// sendbuff takes the plain one.
TEST_F(DdaAllGatherIpcLLMicrotest, Launch_InPlaceTakesTheInPlaceKernel) {
  ASSERT_NE(Kernel<8>(), InPlaceKernel<8>());
  constexpr size_t kCount = 4;
  char* const recv = static_cast<char*>(kRecvbuff);
  const size_t shard = kCount * sizeof(float);
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 16u; };
  comm().rank = 7;
  EXPECT_EQ(RunOneOn(recv + 7 * shard, kRecvbuff, kCount, ncclFloat32).kernel, InPlaceKernel<8>());
  EXPECT_EQ(RunOneOn(recv + 7 * shard, kRecvbuff, 2 * kCount, ncclBfloat16).kernel, InPlaceKernel<8>());
  EXPECT_EQ(RunOneOn(kSendbuff, kRecvbuff, 2 * kCount, ncclBfloat16).kernel, Kernel<8>());
}

TEST_F(DdaAllGatherIpcLLMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherIpcLLMicrotest, Launch_LaunchErrorIsReported) {
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 16u; };
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(4), ncclUnhandledCudaError);
}

}  // namespace
