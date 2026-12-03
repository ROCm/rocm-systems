/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/tuning/pipeline_model/tree.cc.

#include "PipelineTest.h"

#include PIPELINE_TREE_CC_PATH

namespace {

class PipelineTreeMicrotest : public PipelineMicrotestBase {
 protected:
  void SetUp() override {
    PipelineMicrotestBase::SetUp();
    result_.algo = NCCL_ALGO_TREE;
    ASSERT_EQ(ncclSuccess, ncclTuningPipelineTreeModelInit(comm_.get(), 0, nullptr, &state_));
  }
};

TEST_F(PipelineTreeMicrotest, InitRejectsMissingStateAndOnlyAcceptsTreeAllReduce) {
  EXPECT_EQ(ncclInvalidArgument, ncclTuningPipelineTreeModelInit(comm_.get(), 0, nullptr, nullptr));
  ASSERT_NE(nullptr, state_.pipeline.isValid);
  EXPECT_EQ(1, state_.pipeline.isValid(&input_, &result_));
  result_.algo = NCCL_ALGO_RING;
  EXPECT_EQ(0, state_.pipeline.isValid(&input_, &result_));
  result_.algo = NCCL_ALGO_TREE;
  input_.func = ncclFuncAllGather;
  EXPECT_EQ(0, state_.pipeline.isValid(&input_, &result_));
}

TEST_F(PipelineTreeMicrotest, StepsUseLocalRanksAndNetworkTreeDepth) {
  struct Case { int nodes, localRanks, intra, inter; };
  for (auto c : {Case{1, 8, 14, 0}, {2, 4, 6, 2}, {4, 3, 4, 4}, {8, 1, 0, 6}}) {
    SCOPED_TRACE(c.nodes);
    comm_->nNodes = c.nodes;
    comm_->maxLocalRanks = c.localRanks;
    comm_->nRanks = c.nodes * c.localRanks;
    ncclTuningPipelineStep intra{}, inter{};
    ASSERT_EQ(ncclSuccess, state_.pipeline.getAlgoStep(comm_.get(), NCCL_PROTO_SIMPLE, NCCL_ALGO_TREE,
                                                    input_.func, &intra, &inter));
    EXPECT_EQ(c.intra, intra.stepCount);
    EXPECT_EQ(c.inter, inter.stepCount);
    EXPECT_FLOAT_EQ(4, intra.lat);
    EXPECT_FLOAT_EQ(c.nodes == 1 ? 4 : 10, inter.lat);
    EXPECT_FLOAT_EQ(20000, intra.busBw);
    EXPECT_FLOAT_EQ(6000, inter.busBw);
  }
}

TEST_F(PipelineTreeMicrotest, StepsRejectOtherCollectivesWithoutWritingOutputs) {
  ncclTuningPipelineStep intra{71, 3, 5}, inter{73, 7, 11};
  EXPECT_EQ(ncclInternalError, state_.pipeline.getAlgoStep(comm_.get(), NCCL_PROTO_SIMPLE, NCCL_ALGO_TREE,
                                                        ncclFuncAllGather, &intra, &inter));
  EXPECT_EQ(71, intra.stepCount);
  EXPECT_EQ(73, inter.stepCount);
}

TEST_F(PipelineTreeMicrotest, StepsApplyProtocolEfficiencyAndHardwareLatency) {
  comm_->graphs[NCCL_ALGO_TREE].typeIntra = PATH_PIX;
  for (int proto : {NCCL_PROTO_LL, NCCL_PROTO_LL128}) {
    ncclTuningPipelineStep intra{}, inter{};
    ASSERT_EQ(ncclSuccess, state_.pipeline.getAlgoStep(comm_.get(), proto, NCCL_ALGO_TREE,
                                                    input_.func, &intra, &inter));
    EXPECT_FLOAT_EQ(proto == NCCL_PROTO_LL ? 10000 : 18750, intra.busBw);
    EXPECT_FLOAT_EQ(proto == NCCL_PROTO_LL ? 3000 : 5625, inter.busBw);
    EXPECT_FLOAT_EQ(7, intra.lat);
    EXPECT_FLOAT_EQ(10, inter.lat);
  }
}

TEST_F(PipelineTreeMicrotest, MaxBandwidthAccountsForRanksAndCapsPerCta) {
  EXPECT_FLOAT_EQ(31.5, state_.pipeline.maxBusBw(&input_, &result_));
  comm_->nNodes = 1;
  EXPECT_FLOAT_EQ(105, state_.pipeline.maxBusBw(&input_, &result_));
  comm_->tuningContext.tuningConstants.perChMaxTreeBws[NCCL_HOPPER_COMPCAP_IDX][0] = 5;
  EXPECT_FLOAT_EQ(30, state_.pipeline.maxBusBw(&input_, &result_));
}

TEST_F(PipelineTreeMicrotest, PipelineTransfersEachSliceTwiceExceptTheGhostSlice) {
  ExpectPipeline(32768, 1024, 1024, 1024, 63);
  input_.nBytes = 2050;
  ExpectPipeline(1025, 1024, 1024, 1024, 3);
  input_.nBytes = 521;
  ExpectPipeline(261, 1024, 261, 261, 1);
}

TEST_F(PipelineTreeMicrotest, PipelineHandlesEmptyAndUnsupportedCollectives) {
  input_.nBytes = 0;
  ExpectPipeline(0, 1024, 0, 0, 0);
  input_.nBytes = 65536;
  input_.func = ncclFuncBroadcast;
  ExpectPipeline(32768, 1024, 1024, 1024, 0);
}

TEST_F(PipelineTreeMicrotest, PipelineUsesLlAndLl128PayloadSizes) {
  result_.proto = NCCL_PROTO_LL;
  ExpectPipeline(32768, 512, 512, 512, 127);
  result_.proto = NCCL_PROTO_LL128;
  ExpectPipeline(32768, 896, 896, 896, 73);
}

}  // namespace
