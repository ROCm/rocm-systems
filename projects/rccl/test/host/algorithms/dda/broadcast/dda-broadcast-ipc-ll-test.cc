/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/broadcast/dda_broadcast_ipc_ll.cu: eligibility on the IPC handler and
// its LL region bank, and the launch and grid it shares with the fabric launcher (dda_ll_launch.cu).

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"
#include "algorithms/dda/dda_init_detail.h"

#include "fakes/param_redirect.h"

#include DDA_BROADCAST_IPC_LL_CC_PATH
#include DDA_LL_LAUNCH_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
constexpr int kRank = 5;
constexpr int kOtherRoot = 0;

template <bool kAligned>
const void* Kernel() {
  return KernelPtr(&dda::common::ddaBroadcastFabricLL<kAligned>);
}

class DdaBroadcastIpcLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
    // The single-node IPC path: no fabric handler, and the Simple scratch ncclDdaIpcCommInit sets.
    mock_.setIpcResourcesPresent();
    comm().rank = kRank;
    comm().WarpSize = 64;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
    ResetNcclFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  // int8 so count is bytes; broadcast is datatype-agnostic.
  bool Eligible(size_t count, ncclDataType_t datatype = ncclInt8) {
    return ncclBroadcastDdaIpcLLEligible(mock_.get(), count, datatype);
  }

  ncclResult_t Run(int root, size_t count, const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff,
                   ncclDataType_t datatype = ncclInt8) {
    return ncclBroadcastDdaIpcLL(sendbuff, recvbuff, count, datatype, root, mock_.get(), kStream);
  }

  DdaLaunch RunOne(int root, size_t count, const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    g_ddaLaunches.clear();
    comm().addonStopEvent = kStopEvent;
    EXPECT_EQ(Run(root, count, sendbuff, recvbuff), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.empty() ? DdaLaunch{} : g_ddaLaunches.back();
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
};

TEST_F(DdaBroadcastIpcLLMicrotest, Eligible_BaselineSmallPayload) {
  EXPECT_TRUE(Eligible(16));
}

// The IPC handler, scratch, peers and epoch cells; a fabric comm is the fabric launcher's, never this one's.
TEST_F(DdaBroadcastIpcLLMicrotest, Eligible_NeedsTheIpcHandlerScratchPeersAndEpoch) {
  EXPECT_FALSE(ncclBroadcastDdaIpcLLEligible(nullptr, 16, ncclInt8));
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setIpcResourcesPresent();
    comm().ddaScratch = missing == 0 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 1 ? nullptr : comm().ddaPeerPtrsDev;
    comm().ddaLLEpochDev = missing == 2 ? nullptr : comm().ddaLLEpochDev;
    comm().ddaIpcMemHandler = missing == 3 ? nullptr : comm().ddaIpcMemHandler;
    EXPECT_FALSE(Eligible(16)) << "missing resource " << missing;
  }
  mock_.reset();
  EXPECT_FALSE(Eligible(16));
}

TEST_F(DdaBroadcastIpcLLMicrotest, Eligible_BytesMultipleOf16UpToBroadcastLLThreshold) {
  EXPECT_FALSE(Eligible(0));
  EXPECT_FALSE(Eligible(8));
  ncclFunc_t seenFunc = ncclFuncSendRecv;
  g_rcclDdaLLThreshold = [&](const ncclComm* c, ncclFunc_t func) {
    EXPECT_EQ(c, mock_.get());
    seenFunc = func;
    return size_t{1024};
  };
  EXPECT_TRUE(Eligible(1024));
  EXPECT_EQ(seenFunc, ncclFuncBroadcast);
  EXPECT_FALSE(Eligible(1040));
}

TEST_F(DdaBroadcastIpcLLMicrotest, Eligible_PayloadMustFitTheLLRegionBank) {
  // A Simple scratch this small would reject 528 B on fabric; the IPC bank is half the LL region.
  comm().ddaScratchBytes = 2 * 1152;
  // Lift the LL threshold so only the bank bounds the payload.
  g_rcclDdaLLThreshold = [](const ncclComm*, ncclFunc_t) { return SIZE_MAX; };
  const size_t maxBytes = (dda::common::kDdaIpcLLRegionBytes / 2 / 16 - 8) * 8;
  EXPECT_TRUE(Eligible(528));
  EXPECT_TRUE(Eligible(maxBytes));
  EXPECT_FALSE(Eligible(maxBytes + 16));
}

TEST_F(DdaBroadcastIpcLLMicrotest, Eligible_RootGridMustFitEpoch) {
  // 16 KiB is eight 256-thread chunks: root grid 7 x 8 on a 256-CU budget.
  comm().cuCount = 256;
  comm().ddaLLEpochLen = 56;
  EXPECT_TRUE(Eligible(16384));
  comm().ddaLLEpochLen = 55;
  EXPECT_FALSE(Eligible(16384));
}

// The banks live in the LL region bases of the peer table (ddaIpcLLRegion), sized by the region, not the Simple
// scratch.
TEST_F(DdaBroadcastIpcLLMicrotest, Launch_BanksSitInTheLLRegionPastSimpleScratch) {
  const DdaLaunch launch = RunOne(kOtherRoot, 16);
  EXPECT_EQ(launch.kernel, Kernel<true>());
  EXPECT_EQ(launch.block.x, 256u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 11u);
  char* const* const table = static_cast<char* const*>(comm().ddaPeerPtrsDev);
  EXPECT_EQ(launch.Arg<char* const*>(0), table + nccl_dda_detail::kDdaNranks);
  EXPECT_EQ(launch.Arg<int>(6), kOtherRoot);
  EXPECT_EQ(launch.Arg<size_t>(9), dda::common::kDdaIpcLLRegionBytes / 2);
}

// The 8-rank grid over the table's 2-256 KiB range: the root runs a column per peer x up to 8 chunk rows (at most
// 56 blocks), a non-root up to 8 blocks; the CU budget never binds. The reporter gives the root grid.
TEST_F(DdaBroadcastIpcLLMicrotest, Launch_GridIsColumnPerPeerUpTo56RootBlocks) {
  comm().ddaFabricMaxBlocks = 0;
  comm().cuCount = 256;
  const std::pair<size_t, unsigned> cases[] = {{2048, 1}, {4096, 2}, {8192, 4}, {16384, 8}, {262144, 8}};
  for (const auto& [bytes, rows] : cases) {
    const DdaLaunch root = RunOne(kRank, bytes);
    EXPECT_EQ(root.grid.x, 7u) << "bytes " << bytes;
    EXPECT_EQ(root.grid.y, rows) << "bytes " << bytes;
    EXPECT_EQ(ncclBroadcastDdaIpcLLBlocks(mock_.get(), bytes, ncclInt8), 7 * rows) << "bytes " << bytes;
    const DdaLaunch peer = RunOne(kOtherRoot, bytes);
    EXPECT_EQ(peer.grid.x, rows) << "bytes " << bytes;
    EXPECT_EQ(peer.grid.y, 1u) << "bytes " << bytes;
  }
}

TEST_F(DdaBroadcastIpcLLMicrotest, Launch_AlignedKernelFromOwnBuffersOnly) {
  EXPECT_EQ(RunOne(kOtherRoot, 16, reinterpret_cast<void*>(0x1001), kRecvbuff).kernel, Kernel<true>());
  EXPECT_EQ(RunOne(kRank, 16, reinterpret_cast<void*>(0x1001), kRecvbuff).kernel, Kernel<false>());
  EXPECT_EQ(RunOne(kOtherRoot, 16, kSendbuff, reinterpret_cast<void*>(0x2002)).kernel, Kernel<false>());
}

TEST_F(DdaBroadcastIpcLLMicrotest, Launch_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(Run(kOtherRoot, 16), ncclUnhandledCudaError);
}

}  // namespace
