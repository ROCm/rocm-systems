/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_HOST_PIPELINE_TEST_H_
#define RCCL_HOST_PIPELINE_TEST_H_

#include <gtest/gtest.h>

#include <memory>

#include "fakes/nccl_fakes.h"
#include "tuning/cost_model.h"

namespace {

class PipelineMicrotestBase : public ::testing::Test {
 protected:
  void SetUp() override {
    ResetNcclFakes();
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = 8;
    comm_->nNodes = 2;
    comm_->maxLocalRanks = 4;
    comm_->minCompCap = 94;
    for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto) comm_->buffSizes[proto] = 8192;
    for (int algo : {NCCL_ALGO_RING, NCCL_ALGO_TREE}) {
      auto& graph = comm_->graphs[algo];
      graph.nChannels = 3;
      graph.nCtasPerChannel = 2;
      graph.bwIntra = 40;
      graph.bwInter = 12;
      graph.typeIntra = PATH_NVL;
      for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto) {
        auto& lat = comm_->tuningContext.tuningConstants.hwLatencies;
        lat[NCCL_HW_NVLINK][algo][proto] = 4;
        lat[NCCL_HW_PCI][algo][proto] = 7;
        lat[NCCL_HW_NET][algo][proto] = 10;
      }
    }
    input_.comm = comm_.get();
    input_.func = ncclFuncAllReduce;
    input_.datatype = ncclFloat32;
    input_.chunkSteps = 4;
    input_.sliceSteps = 2;
    input_.nBytes = 65536;
    input_.numPipeOps = 1;
    result_.algo = NCCL_ALGO_RING;
    result_.proto = NCCL_PROTO_SIMPLE;
    result_.nChannels = 2;
  }

  void TearDown() override { ResetNcclFakes(); }

  void ExpectProtocolSteps(int algo) {
    comm_->graphs[algo].typeIntra = PATH_PIX;
    for (int proto : {NCCL_PROTO_LL, NCCL_PROTO_LL128}) {
      ncclTuningPipelineStep intra{}, inter{};
      ASSERT_EQ(ncclSuccess, state_.pipeline.getAlgoStep(comm_.get(), proto, algo,
                                                      input_.func, &intra, &inter));
      EXPECT_FLOAT_EQ(proto == NCCL_PROTO_LL ? 10000 : 18750, intra.busBw);
      EXPECT_FLOAT_EQ(proto == NCCL_PROTO_LL ? 3000 : 5625, inter.busBw);
      EXPECT_FLOAT_EQ(7, intra.lat);
      EXPECT_FLOAT_EQ(10, inter.lat);
    }
  }

  void ExpectPipeline(size_t channel, size_t nominal, size_t chunk, size_t slice, size_t count) {
    ncclTuningPipeline pipeline{};
    ASSERT_NE(nullptr, state_.pipeline.computePipeline);
    ASSERT_EQ(ncclSuccess, state_.pipeline.computePipeline(&input_, &result_, &pipeline));
    EXPECT_EQ(channel, pipeline.channelSize);
    EXPECT_EQ(nominal, pipeline.nominalChunkSize);
    EXPECT_EQ(chunk, pipeline.chunkSize);
    EXPECT_EQ(slice, pipeline.sliceSize);
    EXPECT_EQ(count, pipeline.nSlices);
  }

  std::unique_ptr<ncclComm> comm_;
  ncclTuningInput_t input_{};
  ncclTuningResult_t result_ = NCCL_TUNING_RESULT_INIT;
  ncclTuningModelState state_{};
};

}  // namespace

#endif  // RCCL_HOST_PIPELINE_TEST_H_
