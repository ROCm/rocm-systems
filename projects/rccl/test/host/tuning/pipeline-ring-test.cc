/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/tuning/pipeline_model/ring.cc.

#include "PipelineTest.h"

#include PIPELINE_RING_CC_PATH

namespace {

class PipelineRingMicrotest : public PipelineMicrotestBase {
 protected:
  void SetUp() override {
    PipelineMicrotestBase::SetUp();
    ASSERT_EQ(ncclSuccess, ncclTuningPipelineRingModelInit(comm_.get(), 0, nullptr, &state_));
  }
};

TEST_F(PipelineRingMicrotest, InitRejectsMissingStateAndLimitsTheAlgorithm) {
  EXPECT_EQ(ncclInvalidArgument, ncclTuningPipelineRingModelInit(comm_.get(), 0, nullptr, nullptr));
  ASSERT_NE(nullptr, state_.pipeline.isValid);
  EXPECT_EQ(1, state_.pipeline.isValid(&input_, &result_));
  result_.algo = NCCL_ALGO_TREE;
  EXPECT_EQ(0, state_.pipeline.isValid(&input_, &result_));
}

TEST_F(PipelineRingMicrotest, StepsSeparateLocalAndNetworkHops) {
  struct Case { int nodes, ranks; ncclFunc_t func; int intra, inter; };
  for (auto c : {Case{1, 8, ncclFuncAllReduce, 14, 0}, {2, 8, ncclFuncAllReduce, 10, 4},
                 {2, 8, ncclFuncAllGather, 5, 2}, {2, 8, ncclFuncReduceScatter, 5, 2},
                 {2, 8, ncclFuncBroadcast, 6, 2}, {4, 4, ncclFuncAllReduce, 0, 6}}) {
    SCOPED_TRACE(::testing::Message() << c.nodes << "/" << c.ranks << "/" << c.func);
    comm_->nNodes = c.nodes;
    comm_->nRanks = c.ranks;
    ncclTuningPipelineStep intra{}, inter{};
    ASSERT_EQ(ncclSuccess, state_.pipeline.getAlgoStep(comm_.get(), NCCL_PROTO_SIMPLE, NCCL_ALGO_RING,
                                                    c.func, &intra, &inter));
    EXPECT_EQ(c.intra, intra.stepCount);
    EXPECT_EQ(c.inter, inter.stepCount);
    EXPECT_FLOAT_EQ(4, intra.lat);
    EXPECT_FLOAT_EQ(c.nodes == 1 ? 4 : 10, inter.lat);
    EXPECT_FLOAT_EQ(20000, intra.busBw);
    EXPECT_FLOAT_EQ(6000, inter.busBw);
  }
}

TEST_F(PipelineRingMicrotest, StepsApplyProtocolEfficiencyAndHardwareLatency) {
  comm_->graphs[NCCL_ALGO_RING].typeIntra = PATH_PIX;
  for (int proto : {NCCL_PROTO_LL, NCCL_PROTO_LL128}) {
    ncclTuningPipelineStep intra{}, inter{};
    ASSERT_EQ(ncclSuccess, state_.pipeline.getAlgoStep(comm_.get(), proto, NCCL_ALGO_RING,
                                                    input_.func, &intra, &inter));
    EXPECT_FLOAT_EQ(proto == NCCL_PROTO_LL ? 10000 : 18750, intra.busBw);
    EXPECT_FLOAT_EQ(proto == NCCL_PROTO_LL ? 3000 : 5625, inter.busBw);
    EXPECT_FLOAT_EQ(7, intra.lat);
    EXPECT_FLOAT_EQ(10, inter.lat);
  }
}

TEST_F(PipelineRingMicrotest, MaxBandwidthUsesNodeCountAndProtocolCaps) {
  EXPECT_FLOAT_EQ(36, state_.pipeline.maxBusBw(&input_, &result_));
  comm_->nNodes = 1;
  EXPECT_FLOAT_EQ(120, state_.pipeline.maxBusBw(&input_, &result_));
  result_.proto = NCCL_PROTO_LL128;
  EXPECT_FLOAT_EQ(112.5, state_.pipeline.maxBusBw(&input_, &result_));
  comm_->tuningContext.tuningConstants.perChMaxRingLL128Bws[NCCL_HOPPER_COMPCAP_IDX][0] = 5;
  EXPECT_FLOAT_EQ(30, state_.pipeline.maxBusBw(&input_, &result_));
}

TEST_F(PipelineRingMicrotest, PipelineCountsCollectiveTrafficAndTheAllReduceGhostSlice) {
  ExpectPipeline(32768, 4096, 4096, 2048, 27);
  for (auto func : {ncclFuncAllGather, ncclFuncReduceScatter}) {
    input_.func = func;
    ExpectPipeline(32768, 4096, 4096, 2048, 14);
  }
  input_.func = ncclFuncBroadcast;
  ExpectPipeline(32768, 4096, 4096, 2048, 16);
}

TEST_F(PipelineRingMicrotest, PipelineAlignsRankChunksAndRoundsPartialSlices) {
  input_.nBytes = 521;
  ExpectPipeline(261, 4096, 48, 48, 10);
  input_.func = ncclFuncBroadcast;
  ExpectPipeline(261, 4096, 261, 192, 2);
  input_.datatype = ncclInt8;
  ExpectPipeline(261, 4096, 261, 144, 2);
  input_.datatype = ncclInt64;
  ExpectPipeline(261, 4096, 261, 256, 2);
}

TEST_F(PipelineRingMicrotest, PipelineKeepsTheGhostSliceForTwoRanks) {
  comm_->nRanks = 2;
  ExpectPipeline(32768, 4096, 4096, 2048, 16);
}

TEST_F(PipelineRingMicrotest, PipelineHandlesEmptyAndSubElementPayloads) {
  input_.nBytes = 0;
  ExpectPipeline(0, 4096, 0, 0, 0);
  input_.nBytes = 1;
  ExpectPipeline(1, 4096, 1, 1, 1);
}

TEST_F(PipelineRingMicrotest, PipelineUsesLlAndLl128PayloadSizes) {
  result_.proto = NCCL_PROTO_LL;
  ExpectPipeline(32768, 512, 512, 512, 111);
  result_.proto = NCCL_PROTO_LL128;
  // The host LL128 layout reserves eight flag bytes per 64-byte line.
  ExpectPipeline(32768, 896, 896, 896, 64);
  input_.nBytes = 521;
  ExpectPipeline(261, 896, 48, 48, 10);
}

}  // namespace
