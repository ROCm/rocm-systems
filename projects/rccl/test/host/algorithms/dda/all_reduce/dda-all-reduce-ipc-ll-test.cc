/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_reduce/dda_all_reduce_ipc_ll.cu: the LL one-shot eligibility on the
// IPC LL region and its bank, the IPC Simple grid, and the launch it shares with the fabric launcher
// (dda_ll_launch.cu).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_ALL_REDUCE_IPC_LL_CC_PATH
#include DDA_LL_LAUNCH_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);

template <typename T, int N>
const void* LLOneShot() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL<T, N>);
}
template <typename T, int N>
const void* LLOneShotInPlace() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL<T, N, true>);
}
// Floats in a message of `bytes`.
constexpr size_t Floats(size_t bytes) {
  return bytes / sizeof(float);
}

class DdaAllReduceIpcLLMicrotest : public ::testing::Test {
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

  bool Eligible(size_t count, ncclDataType_t datatype = ncclFloat32, ncclRedOp_t op = ncclSum,
                const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    return ncclAllReduceDdaIpcLLEligible(mock_.get(), sendbuff, recvbuff, count, datatype, op);
  }

  ncclResult_t RunLL(size_t count, ncclDataType_t datatype = ncclFloat32, rcclDdaLaunchCap cap = {}) {
    return ncclAllReduceDdaIpcLL(kSendbuff, kRecvbuff, count, datatype, ncclSum, mock_.get(), kStream, cap);
  }

  const DdaLaunch& Only() {
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  const DdaLaunch& RunOneLL(size_t count, ncclDataType_t datatype = ncclFloat32) {
    g_ddaLaunches.clear();
    EXPECT_EQ(RunLL(count, datatype), ncclSuccess);
    return Only();
  }

  const DdaLaunch& RunOneLLOn(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllReduceDdaIpcLL(sendbuff, recvbuff, count, datatype, ncclSum, mock_.get(), kStream, {}),
              ncclSuccess);
    return Only();
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
};

// gfx942/gfx950 only: the one-shot needs the LL region, the epoch cells and the 8-rank single-node comm.
TEST_F(DdaAllReduceIpcLLMicrotest, Eligible_NeedsTheLLRegionAndEpochCells) {
  EXPECT_TRUE(Eligible(64));
  // No pointer enters the decision: a 2-byte aligned in-place bf16 buffer qualifies on every rank.
  void* odd = reinterpret_cast<void*>(0x2002);
  EXPECT_TRUE(Eligible(64, ncclBfloat16, ncclSum, odd, odd));
  for (int missing = 0; missing < 9; ++missing) {
    mock_.setIpcResourcesPresent();
    comm().ddaLLEpochDev = missing == 0 ? nullptr : comm().ddaLLEpochDev;
    comm().ddaLLEpochLen = missing == 1 ? 0 : comm().ddaLLEpochLen;
    comm().nRanks = missing == 2 ? 4 : comm().nRanks;
    comm().nNodes = missing == 3 ? 2 : comm().nNodes;
    comm().ddaIpcMemHandler = missing == 4 ? nullptr : comm().ddaIpcMemHandler;
    comm().archName = missing == 5 ? const_cast<char*>("gfx1250") : comm().archName;
    comm().ddaScratch = missing == 6 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 7 ? nullptr : comm().ddaPeerPtrsDev;
    // A fabric handler next to the IPC one: the fabric handler wins.
    comm().ddaFabricMemHandler =
        missing == 8 ? reinterpret_cast<ncclFabricMemHandler*>(0x1) : comm().ddaFabricMemHandler;
    EXPECT_FALSE(Eligible(64)) << "missing " << missing;
  }
  mock_.setIpcResourcesPresent();
  comm().archName = const_cast<char*>("gfx942");
  EXPECT_TRUE(Eligible(64));
}

// The slot is a 4 MiB bank's per-rank share, 256 KiB of payload, whatever the Simple scratch below it holds. A fabric
// comm is never this launcher's, whatever its scratch.
TEST_F(DdaAllReduceIpcLLMicrotest, Eligible_SlotIsTheLLBank) {
  EXPECT_TRUE(Eligible(Floats(256u << 10)));
  EXPECT_FALSE(Eligible(Floats(256u << 10) + 4));
  comm().ddaScratchBytes = 4096;
  EXPECT_TRUE(Eligible(Floats(256u << 10)));
  EXPECT_FALSE(Eligible(Floats(256u << 10) + 4));
  comm().ddaIpcMemHandler = nullptr;
  comm().ddaFabricMemHandler = reinterpret_cast<ncclFabricMemHandler*>(0x1);
  comm().ddaScratchBytes = DDA_IPC_BUFFER_SIZE;
  EXPECT_FALSE(Eligible(64));
}

// The one-shot cap, the op, the datatype and the 16 B rule, as on fabric.
TEST_F(DdaAllReduceIpcLLMicrotest, Eligible_OneShotCapSumDatatypeAnd16Bytes) {
  g_rcclDdaLLOneShotThreshold = [](const ncclComm*) { return size_t{1024}; };
  EXPECT_TRUE(Eligible(Floats(1024)));
  EXPECT_FALSE(Eligible(Floats(1024) + 4));
  EXPECT_FALSE(Eligible(64, ncclFloat32, ncclMax));
  EXPECT_FALSE(Eligible(64, ncclInt32));
  EXPECT_FALSE(Eligible(0));
  EXPECT_FALSE(Eligible(2)) << "8 B message";
  EXPECT_FALSE(ncclAllReduceDdaIpcLLEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaAllReduceIpcLLMicrotest, RunLL_PassesTheLLRegionPeersAndBank) {
  const DdaLaunch& launch = RunOneLL(64);
  EXPECT_EQ(launch.kernel, (LLOneShot<float, 8>()));
  EXPECT_EQ(launch.block.x, 512u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<float**>(0), mock_.ipcLLPeers<float>());
  EXPECT_EQ(launch.Arg<int>(5), 8);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), dda::common::kDdaIpcLLRegionBytes / 2);
}

// The IPC Simple kernel's grid for the message or the epoch cells, whichever is less; the kernel strides it. Only the
// one-shot runs on IPC.
TEST_F(DdaAllReduceIpcLLMicrotest, RunLL_GridIsTheIpcKernelGrid) {
  const std::pair<size_t, unsigned> cases[] = {{2u << 10, 1},  {4u << 10, 1},   {8u << 10, 1},   {16u << 10, 2},
                                               {32u << 10, 4}, {64u << 10, 8},  {128u << 10, 16}, {256u << 10, 24}};
  for (const auto& [bytes, blocks] : cases) {
    EXPECT_EQ(RunOneLL(Floats(bytes)).grid.x, blocks) << "bytes " << bytes;
    EXPECT_EQ(Only().kernel, (LLOneShot<float, 8>())) << "bytes " << bytes;
    EXPECT_EQ(ncclAllReduceDdaIpcLLBlocks(mock_.get(), Floats(bytes), ncclFloat32), blocks) << "bytes " << bytes;
    EXPECT_EQ(nccl_dda_detail::ddaIpcSimpleGeom(bytes, 1).first.x, blocks) << "bytes " << bytes;
  }
  // 16 B is one packet: one block.
  EXPECT_EQ(RunOneLL(4).grid.x, 1u);
  comm().ddaLLEpochLen = 10;
  EXPECT_EQ(RunOneLL(Floats(256u << 10)).grid.x, 10u);
}

// sendbuff == recvbuff takes the kInPlace one-shot, which reads its input through recvbuff.
TEST_F(DdaAllReduceIpcLLMicrotest, RunLL_InPlaceTakesTheInPlaceOneShot) {
  ASSERT_NE((LLOneShot<float, 8>()), (LLOneShotInPlace<float, 8>()));
  EXPECT_EQ(RunOneLLOn(kRecvbuff, kRecvbuff, 64, ncclFloat32).kernel, (LLOneShotInPlace<float, 8>()));
  EXPECT_EQ(Only().Arg<float*>(1), kRecvbuff);
  EXPECT_EQ(Only().Arg<const float*>(2), kRecvbuff);
  EXPECT_EQ(RunOneLLOn(kRecvbuff, kRecvbuff, 128, ncclBfloat16).kernel, (LLOneShotInPlace<bf16, 8>()));
  EXPECT_EQ(RunOneLLOn(kSendbuff, kRecvbuff, 128, ncclBfloat16).kernel, (LLOneShot<bf16, 8>()));
  // Overlapping but distinct buffers are not an in-place call.
  void* shifted = static_cast<char*>(kRecvbuff) + 16;
  EXPECT_EQ(RunOneLLOn(kRecvbuff, shifted, 64, ncclFloat32).kernel, (LLOneShot<float, 8>()));
}

// fp8 is DDA-eligible on gfx1250 only, so the gate is opened to reach every instance the launcher dispatches.
TEST_F(DdaAllReduceIpcLLMicrotest, RunLL_EachDatatypeLaunchesItsOwnKernel) {
  g_rcclDdaDatatypeSupported = [](const ncclComm*, ncclDataType_t) { return true; };
  EXPECT_EQ(RunOneLL(16, ncclFloat32).kernel, (LLOneShot<float, 8>()));
  EXPECT_EQ(RunOneLL(16, ncclFloat16).kernel, (LLOneShot<half, 8>()));
  EXPECT_EQ(RunOneLL(16, ncclBfloat16).kernel, (LLOneShot<bf16, 8>()));
  EXPECT_EQ(RunOneLL(16, ncclFloat8e4m3).kernel, (LLOneShot<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL(16, ncclFloat8e5m2).kernel, (LLOneShot<dda::common::fp8e5m2, 8>()));
}

// A message the one-shot does not claim is the caller's mistake: nothing launches.
TEST_F(DdaAllReduceIpcLLMicrotest, RunLL_UnclaimedMessageIsAnInternalError) {
  EXPECT_EQ(RunLL(Floats(256u << 10) + 4), ncclInternalError);
  EXPECT_EQ(RunLL(16, ncclInt32), ncclInternalError);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllReduceIpcLLMicrotest, RunLL_LaunchErrorIsReported) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(RunLL(64), ncclUnhandledCudaError);
}

}  // namespace
