/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only tests for genk_model.cc; the fake mask admits kernels that AMD does not build.

#include <gtest/gtest.h>

#include <memory>

#include "ScopedHook.h"
#include "fakes/nccl_fakes.h"
#include "fakes/sym_kernels_index_fakes.h"
#include "tuning/cost_model.h"

static std::function<ncclResult_t(ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningModelState*)> g_genkTreeSim;
static std::function<ncclResult_t(ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningModelState*)> g_genkRingSim;

#define ncclTuningTreeModelSim g_genkTreeSim
#define ncclTuningRingModelSim g_genkRingSim
#include GENK_MODEL_CC_PATH
#undef ncclTuningTreeModelSim
#undef ncclTuningRingModelSim

namespace {

class GenkModelMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    ResetNcclFakes();
    ResetSymKernelsIndexFakes();
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = 4;
    comm_->nChannels = 8;
    comm_->config.maxCTAs = 8;
    input_.comm = comm_.get();
    input_.func = ncclFuncAllReduce;
    input_.nBytes = 1 << 24;
    input_.minCTAs = 1;
    input_.maxCTAs = 8;
    result_.algo = NCCL_ALGO_RING;
    result_.proto = NCCL_PROTO_SIMPLE;
    result_.valid = 1;
  }

  void TearDown() override {
    ResetSymKernelsIndexFakes();
    ResetNcclFakes();
  }

  ncclResult_t Sim(ncclSymkKernelId kernel) {
    result_.symKernelId = kernel;
    ScopedHook mask(g_genkKernelMask, [kernel] { return uint64_t(1) << kernel; });
    return ncclTuningGenkModelSim(&input_, &result_);
  }

  ncclResult_t General(ncclTuningInput_t* in, ncclTuningResult_t* out, ncclTuningModelState* state, int algo) {
    EXPECT_EQ(&input_, in);
    EXPECT_NE(&result_, out);
    EXPECT_EQ(nullptr, state);
    EXPECT_EQ(algo, out->algo);
    EXPECT_EQ(ncclSymkKernelId_Count, out->symKernelId);
    out->timeUs = algo == NCCL_ALGO_TREE ? 13.f : 17.f;
    return ncclSuccess;
  }

  std::unique_ptr<ncclComm> comm_;
  ncclTuningInput_t input_{};
  ncclTuningResult_t result_ = NCCL_TUNING_RESULT_INIT;
  ScopedHook<ncclResult_t(ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningModelState*)> tree_{
    g_genkTreeSim, [this](auto* in, auto* out, auto* state) { return General(in, out, state, NCCL_ALGO_TREE); }};
  ScopedHook<ncclResult_t(ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningModelState*)> ring_{
    g_genkRingSim, [this](auto* in, auto* out, auto* state) { return General(in, out, state, NCCL_ALGO_RING); }};
};

TEST_F(GenkModelMicrotest, DecodeMapsEveryGeneralKernelToItsAlgorithmAndProtocol) {
  struct Case { ncclSymkKernelId kernel; int algo, proto; };
  const Case cases[] = {
    {ncclSymkKernelId_AllReduce_Tree_LL, NCCL_ALGO_TREE, NCCL_PROTO_LL},
    {ncclSymkKernelId_AllReduce_Tree_LL128, NCCL_ALGO_TREE, NCCL_PROTO_LL128},
    {ncclSymkKernelId_AllReduce_Tree_Simple, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE},
    {ncclSymkKernelId_AllReduce_Ring_LL, NCCL_ALGO_RING, NCCL_PROTO_LL},
    {ncclSymkKernelId_AllReduce_Ring_LL128, NCCL_ALGO_RING, NCCL_PROTO_LL128},
    {ncclSymkKernelId_AllReduce_Ring_Simple, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE},
    {ncclSymkKernelId_AllGather_Ring_LL, NCCL_ALGO_RING, NCCL_PROTO_LL},
    {ncclSymkKernelId_AllGather_Ring_LL128, NCCL_ALGO_RING, NCCL_PROTO_LL128},
    {ncclSymkKernelId_AllGather_Ring_Simple, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE},
    {ncclSymkKernelId_ReduceScatter_Ring_LL, NCCL_ALGO_RING, NCCL_PROTO_LL},
    {ncclSymkKernelId_ReduceScatter_Ring_LL128, NCCL_ALGO_RING, NCCL_PROTO_LL128},
    {ncclSymkKernelId_ReduceScatter_Ring_Simple, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE},
    {ncclSymkKernelId_Broadcast_Ring_LL, NCCL_ALGO_RING, NCCL_PROTO_LL},
    {ncclSymkKernelId_Broadcast_Ring_LL128, NCCL_ALGO_RING, NCCL_PROTO_LL128},
    {ncclSymkKernelId_Broadcast_Ring_Simple, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE},
    {ncclSymkKernelId_Reduce_Ring_LL, NCCL_ALGO_RING, NCCL_PROTO_LL},
    {ncclSymkKernelId_Reduce_Ring_LL128, NCCL_ALGO_RING, NCCL_PROTO_LL128},
    {ncclSymkKernelId_Reduce_Ring_Simple, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE},
  };
  for (auto c : cases) {
    SCOPED_TRACE(c.kernel);
    ScopedHook mask(g_genkKernelMask, [c] { return uint64_t(1) << c.kernel; });
    int algo = -9, proto = -9;
    ASSERT_EQ(ncclSuccess, ncclGenkGetAlgorithmProtocol(c.kernel, &algo, &proto));
    EXPECT_EQ(c.algo, algo);
    EXPECT_EQ(c.proto, proto);
  }
}

TEST_F(GenkModelMicrotest, DecodeRejectsAbsentAndNonGeneralKernels) {
  result_.symKernelId = ncclSymkKernelId_AllReduce_Ring_Simple;
  EXPECT_EQ(ncclInternalError, ncclTuningGenkModelSim(&input_, &result_));
  EXPECT_EQ(ncclInternalError, Sim(ncclSymkKernelId_AllGather_LL));
  EXPECT_EQ(0, tree_.calls);
  EXPECT_EQ(0, ring_.calls);
}

TEST_F(GenkModelMicrotest, ChannelsUseProtocolChunksAndOnlyMultiplyRingAllReduceByRanks) {
  for (int algo : {NCCL_ALGO_TREE, NCCL_ALGO_RING}) {
    for (auto func : {ncclFuncAllReduce, ncclFuncAllGather}) {
      for (int proto : {NCCL_PROTO_LL, NCCL_PROTO_LL128, NCCL_PROTO_SIMPLE}) {
        SCOPED_TRACE(::testing::Message() << algo << "/" << func << "/" << proto);
        const int chunk = proto == NCCL_PROTO_LL ? 4096 :
          proto == NCCL_PROTO_LL128 ? (algo == NCCL_ALGO_TREE ? 8192 : 16384) :
                                     (algo == NCCL_ALGO_TREE ? 16384 : 32768);
        const int multiplicity = algo == NCCL_ALGO_RING && func == ncclFuncAllReduce ? 4 : 1;
        result_.algo = algo;
        result_.proto = proto;
        input_.func = func;
        for (int extra : {0, 1}) {
          result_.maxChannels = -1;
          input_.nBytes = 2 * chunk * multiplicity + extra;
          ASSERT_EQ(ncclSuccess, ncclTuningGenkGetChannels(&input_, &result_));
          EXPECT_EQ(2 + extra, result_.nChannels);
          EXPECT_EQ(2 + extra, result_.maxChannels);
          EXPECT_EQ(chunk, result_.minChunkPayloadBytes);
        }
      }
    }
  }
}

TEST_F(GenkModelMicrotest, ChannelsRespectModelPerCallAndAllocatedLimits) {
  struct Case { int modelMax, minCtas, maxCtas, allocated, configMax, channels, publishedMax; };
  for (auto c : {Case{3, 1, 8, 8, 8, 3, 3}, {20, 1, 8, 8, 8, 8, 8}, {0, 1, 2, 8, 8, 2, 8},
                 {2, 5, 8, 8, 8, 5, 2}, {0, 12, 16, 8, 8, 8, 8}, {0, 12, 16, 8, 6, 6, 8}}) {
    SCOPED_TRACE(::testing::Message() << c.modelMax << "/" << c.minCtas << "/" << c.configMax);
    result_.maxChannels = c.modelMax;
    input_.minCTAs = c.minCtas;
    input_.maxCTAs = c.maxCtas;
    comm_->nChannels = c.allocated;
    comm_->config.maxCTAs = c.configMax;
    ASSERT_EQ(ncclSuccess, ncclTuningGenkGetChannels(&input_, &result_));
    EXPECT_EQ(c.channels, result_.nChannels);
    EXPECT_EQ(c.publishedMax, result_.maxChannels);
  }
}

TEST_F(GenkModelMicrotest, WorkersShrinkAtThePayloadBoundaryButKeepTwoWarps) {
  for (int proto : {NCCL_PROTO_LL, NCCL_PROTO_LL128, NCCL_PROTO_SIMPLE}) {
    result_.proto = proto;
    const int bytesPerThread = proto == NCCL_PROTO_LL ? 8 : proto == NCCL_PROTO_LL128 ? 15 : 16;
    for (size_t bytes : {size_t(0), size_t(64 * bytesPerThread * 4), size_t(64 * bytesPerThread * 4 + 1)}) {
      SCOPED_TRACE(::testing::Message() << proto << "/" << bytes);
      result_.maxChannels = -1;
      input_.nBytes = bytes;
      ASSERT_EQ(ncclSuccess, ncclTuningGenkGetChannels(&input_, &result_));
      EXPECT_EQ(1, result_.nChannels);
      EXPECT_EQ(bytes > size_t(64 * bytesPerThread * 4) ? 3 : 2, result_.nWarps);
    }
  }
}

TEST_F(GenkModelMicrotest, SimCopiesTheGeneralCostAndAddsProtocolSignalingWarps) {
  struct Case { ncclSymkKernelId kernel; int chunk, smallWarps, largeWarps; float time; };
  for (auto c : {Case{ncclSymkKernelId_AllReduce_Ring_Simple, 32768, 4, 10, 17},
                 {ncclSymkKernelId_AllReduce_Tree_Simple, 16384, 8, 12, 13},
                 {ncclSymkKernelId_AllReduce_Ring_LL, 4096, 4, 10, 17},
                 {ncclSymkKernelId_AllReduce_Tree_LL, 4096, 8, 12, 13},
                 {ncclSymkKernelId_AllReduce_Ring_LL128, 16384, 3, 8, 17},
                 {ncclSymkKernelId_AllReduce_Tree_LL128, 8192, 6, 8, 13}}) {
    for (bool small : {false, true}) {
      SCOPED_TRACE(::testing::Message() << c.kernel << "/" << small);
      result_.maxChannels = -1;
      input_.nBytes = small ? 1 : 1 << 24;
      ASSERT_EQ(ncclSuccess, Sim(c.kernel));
      EXPECT_FLOAT_EQ(c.time, result_.timeUs);
      EXPECT_EQ(c.kernel, result_.symKernelId);
      EXPECT_EQ(c.chunk, result_.minChunkPayloadBytes);
      EXPECT_EQ(small ? 1 : 8, result_.nChannels);
      EXPECT_EQ(result_.nChannels, result_.maxChannels);
      EXPECT_EQ(small ? c.smallWarps : c.largeWarps, result_.nWarps);
    }
  }
  EXPECT_EQ(6, tree_.calls);
  EXPECT_EQ(6, ring_.calls);
}

TEST_F(GenkModelMicrotest, SimPropagatesGeneralErrorsAndInvalidCosts) {
  ScopedHook fail(g_genkTreeSim, [](auto*, auto*, auto*) { return ncclSystemError; });
  EXPECT_EQ(ncclSystemError, Sim(ncclSymkKernelId_AllReduce_Tree_Simple));
  ScopedHook invalid(g_genkRingSim, [](auto*, ncclTuningResult_t* out, auto*) {
    out->valid = 0;
    out->timeUs = -37;
    return ncclSuccess;
  });
  result_.nChannels = 71;
  EXPECT_EQ(ncclSuccess, Sim(ncclSymkKernelId_AllReduce_Ring_Simple));
  EXPECT_EQ(0, result_.valid);
  EXPECT_FLOAT_EQ(-37, result_.timeUs);
  EXPECT_EQ(71, result_.nChannels);
}

}  // namespace
