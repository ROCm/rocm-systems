/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/alltoall/dda_alltoall_ipc_ll.cu: eligibility on the IPC LL region and
// the table's wide window, the block-per-peer grid within the window's blocks, and the launch it shares with the fabric
// launcher (dda_ll_launch.cu).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_ALLTOALL_IPC_LL_CC_PATH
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
  return KernelPtr(&dda::common::ddaAllToAllFabricLL<int8_t, N>);
}

template <int N>
const void* InPlaceKernel() {
  return KernelPtr(&dda::common::ddaAllToAllFabricLL<int8_t, N, true>);
}

class DdaAlltoallIpcLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    mock_.setIpcResourcesPresent();
    comm().rank = 1;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t count, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllToAllDdaIpcLLEligible(mock_.get(), kSendbuff, kRecvbuff, count, datatype);
  }

  ncclResult_t Run(size_t count, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllToAllDdaIpcLL(kSendbuff, kRecvbuff, count, datatype, mock_.get(), kStream);
  }

  const DdaLaunch& RunOneOn(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllToAllDdaIpcLL(sendbuff, recvbuff, count, datatype, mock_.get(), kStream), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  DdaFabricMockComm mock_;
};

// The 8-rank single-node LL region with its epoch cells and the table's wide window for the total, in place too; the
// chunk fits a 4 MiB bank's 256 KiB peer slot whatever the Simple scratch holds.
TEST_F(DdaAlltoallIpcLLMicrotest, Eligible_NeedsTheLLRegionAndTheWideWindow) {
  size_t seenTotal = 0;
  g_rcclDdaIpcLLWideBlocks = [&](const ncclComm*, ncclFunc_t func, size_t totalBytes) {
    EXPECT_EQ(func, ncclFuncAlltoAll);
    seenTotal = totalBytes;
    return totalBytes >= (4u << 10) ? 8u : 0u;
  };
  EXPECT_TRUE(Eligible(128));
  EXPECT_EQ(seenTotal, 4u << 10);
  EXPECT_FALSE(Eligible(124)) << "below the window";
  comm().ddaScratchBytes = 4096;
  EXPECT_TRUE(Eligible((256u << 10) / 4));
  EXPECT_FALSE(Eligible((256u << 10) / 4 + 4)) << "past the 256 KiB peer slot";
  EXPECT_TRUE(ncclAllToAllDdaIpcLLEligible(mock_.get(), kSendbuff, kSendbuff, 128, ncclFloat32)) << "in place";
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
    // 4 KiB total at any rank count, so the window stub admits it and only the missing resource can refuse it.
    EXPECT_FALSE(Eligible((4u << 10) / (sizeof(float) * comm().nRanks))) << "missing " << missing;
  }
}

// A fabric comm (gfx1250, fabric handler) is the fabric launcher's, never this one's.
TEST_F(DdaAlltoallIpcLLMicrotest, Eligible_NeverOnAFabricComm) {
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 8u; };
  EXPECT_TRUE(Eligible(128));
  mock_.reset();
  EXPECT_FALSE(Eligible(128));
}

// The LL region's peers and bank, a 512-thread block column per peer, rows within the window's blocks.
TEST_F(DdaAlltoallIpcLLMicrotest, Launch_PassesTheLLRegionAndAColumnPerPeer) {
  uint32_t budget = 8;
  size_t seenTotal = 0;
  g_rcclDdaIpcLLWideBlocks = [&](const ncclComm*, ncclFunc_t func, size_t totalBytes) {
    EXPECT_EQ(func, ncclFuncAlltoAll);
    seenTotal = totalBytes;
    return budget;
  };
  g_ddaLaunches.clear();
  ASSERT_EQ(Run(128), ncclSuccess);
  ASSERT_EQ(g_ddaLaunches.size(), 1u);
  const DdaLaunch& launch = g_ddaLaunches[0];
  EXPECT_EQ(launch.kernel, Kernel<8>());
  EXPECT_EQ(launch.block.x, 512u);
  EXPECT_EQ(launch.grid.x, 8u);
  EXPECT_EQ(launch.grid.y, 1u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), mock_.ipcLLPeers<int8_t>());
  EXPECT_EQ(launch.Arg<size_t>(3), 512u);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<size_t>(8), dda::common::kDdaIpcLLRegionBytes / 2);
  EXPECT_EQ(seenTotal, 4u << 10);
  // {budget, chunk bytes, rows}: rows for the chunk within the budget per peer and kDdaLLAgMaxBlocksPerPeer.
  struct Case {
    uint32_t budget;
    size_t chunk;
    unsigned rows;
  };
  const Case cases[] = {{8, 1u << 10, 1}, {16, 8u << 10, 2}, {1024, 32u << 10, 8}, {0, 8u << 10, 1}};
  for (const Case& c : cases) {
    budget = c.budget;
    g_ddaLaunches.clear();
    ASSERT_EQ(Run(c.chunk / 4), ncclSuccess);
    EXPECT_EQ(seenTotal, c.chunk * 8) << "chunk " << c.chunk;
    EXPECT_EQ(g_ddaLaunches.at(0).grid.x, 8u) << "chunk " << c.chunk;
    EXPECT_EQ(g_ddaLaunches.at(0).grid.y, c.rows) << "budget " << c.budget << " chunk " << c.chunk;
    EXPECT_EQ(ncclAllToAllDdaIpcLLBlocks(mock_.get(), c.chunk / 4, ncclFloat32), 8 * c.rows);
  }
}

// sendbuff == recvbuff takes the kInPlace kernel, which reads every chunk through recvbuff; distinct buffers take the
// plain one.
TEST_F(DdaAlltoallIpcLLMicrotest, Launch_InPlaceTakesTheInPlaceKernel) {
  ASSERT_NE(Kernel<8>(), InPlaceKernel<8>());
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 8u; };
  EXPECT_EQ(RunOneOn(kRecvbuff, kRecvbuff, 128, ncclFloat32).kernel, InPlaceKernel<8>());
  EXPECT_EQ(RunOneOn(kRecvbuff, kRecvbuff, 256, ncclBfloat16).kernel, InPlaceKernel<8>());
  EXPECT_EQ(RunOneOn(kSendbuff, kRecvbuff, 256, ncclBfloat16).kernel, Kernel<8>());
}

TEST_F(DdaAlltoallIpcLLMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAlltoallIpcLLMicrotest, Launch_LaunchErrorIsReported) {
  g_rcclDdaIpcLLWideBlocks = [](const ncclComm*, ncclFunc_t, size_t) { return 8u; };
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(128), ncclUnhandledCudaError);
}

}  // namespace
