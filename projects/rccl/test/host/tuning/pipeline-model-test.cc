/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/tuning/pipeline_model/pipeline_model.cc.

#include "PipelineTest.h"

#include <limits>

#include "ScopedHook.h"

static std::function<ncclResult_t(ncclTuningInput_t*, ncclTuningResult_t*, bool)> g_pipelineChannels;
static std::function<int(ncclTuningInput_t*, const ncclTuningResult_t*)> g_pipelineActiveChannels;
static std::function<float(ncclTuningInput_t*, int, float, float)> g_pipelineTime;

// Keep channel selection and the final time conversion observable without a runtime-linked communicator.
#define ncclTuningGetChannels g_pipelineChannels
#define ncclTuningGetActiveChannels g_pipelineActiveChannels
#define ncclTuningGetTime g_pipelineTime
#include PIPELINE_MODEL_CC_PATH
#undef ncclTuningGetChannels
#undef ncclTuningGetActiveChannels
#undef ncclTuningGetTime

namespace {

class PipelineModelMicrotest : public PipelineMicrotestBase {
 protected:
  void SetUp() override {
    PipelineMicrotestBase::SetUp();
    result_.valid = 1;
    result_.timeUs = 99;
    comm_->tuningContext.tuningConstants.baseLatencies[NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 7;
    state_.pipeline.isValid = [](ncclTuningInput_t*, ncclTuningResult_t*) { return 1; };
    state_.pipeline.computePipeline = [](ncclTuningInput_t*, ncclTuningResult_t* r, ncclTuningPipeline* p) {
      EXPECT_EQ(2, r->nChannels);
      *p = {16000, 4000, 4000, 4000, 3};
      return ncclSuccess;
    };
    state_.pipeline.getAlgoStep = [](ncclComm*, int proto, int algo, ncclFunc_t func,
                                     ncclTuningPipelineStep* intra, ncclTuningPipelineStep* inter) {
      EXPECT_EQ(NCCL_PROTO_SIMPLE, proto);
      EXPECT_EQ(NCCL_ALGO_RING, algo);
      EXPECT_EQ(ncclFuncAllReduce, func);
      *intra = {2, 4, 2000};
      *inter = {1, 6, 1000};
      return ncclSuccess;
    };
    state_.pipeline.maxBusBw = [](ncclTuningInput_t*, ncclTuningResult_t*) { return 40.f; };
  }

  ncclResult_t Sim() { return ncclTuningPipelineModelSim(&input_, &result_, &state_); }

  ScopedHook<ncclResult_t(ncclTuningInput_t*, ncclTuningResult_t*, bool)> channels_{
      g_pipelineChannels, [this](ncclTuningInput_t* in, ncclTuningResult_t* r, bool forceMax) {
        EXPECT_EQ(&input_, in);
        EXPECT_EQ(&result_, r);
        EXPECT_TRUE(forceMax);
        r->nChannels = 5;
        return ncclSuccess;
      }};
  ScopedHook<int(ncclTuningInput_t*, const ncclTuningResult_t*)> active_{
      g_pipelineActiveChannels, [this](ncclTuningInput_t* in, const ncclTuningResult_t* r) {
        EXPECT_EQ(&input_, in);
        EXPECT_EQ(5, r->nChannels);
        return 2;
      }};
  float latency_ = -1, bandwidth_ = -1;
  ScopedHook<float(ncclTuningInput_t*, int, float, float)> time_{
      g_pipelineTime, [this](ncclTuningInput_t* in, int algo, float latency, float bandwidth) {
        EXPECT_EQ(&input_, in);
        EXPECT_EQ(NCCL_ALGO_RING, algo);
        latency_ = latency;
        bandwidth_ = bandwidth;
        return 53.f;
      }};
};

TEST_F(PipelineModelMicrotest, TimingUsesFirstSliceLatencyAndTheActiveBottleneck) {
  EXPECT_FLOAT_EQ(15, pipelineModel(4000, 1, {2, 4, 2000}, {1, 6, 1000}));
  EXPECT_FLOAT_EQ(23, pipelineModel(4000, 3, {2, 4, 2000}, {1, 6, 1000}));
  EXPECT_FLOAT_EQ(12, pipelineModel(4000, 3, {2, 4, 2000}, {0, 99, 1}));
  EXPECT_FLOAT_EQ(15, pipelineModel(4000, 3, {0, 99, 1}, {1, 6, 1000}));
}

TEST_F(PipelineModelMicrotest, PrecomputeRoundsChannelPayloadsAndAppliesProtocolSliceSizes) {
  struct Case { int proto, channels; size_t bytes, channel, nominal, chunk, slice; };
  for (auto c : {Case{NCCL_PROTO_SIMPLE, 3, 4096, 1366, 4096, 1366, 704},
                 {NCCL_PROTO_SIMPLE, 2, 521, 261, 4096, 261, 192},
                 {NCCL_PROTO_SIMPLE, 2, 1, 1, 4096, 1, 1},
                 {NCCL_PROTO_SIMPLE, 0, 4096, 0, 4096, 0, 0},
                 {NCCL_PROTO_LL, 2, 521, 261, 512, 261, 261},
                 {NCCL_PROTO_LL128, 2, 521, 261, 896, 261, 261}}) {
    SCOPED_TRACE(::testing::Message() << c.proto << "/" << c.channels << "/" << c.bytes);
    input_.nBytes = c.bytes;
    result_.proto = c.proto;
    result_.nChannels = c.channels;
    ncclTuningPipeline pipeline{};
    ASSERT_EQ(ncclSuccess, ncclTuningPreComputePipeline(&input_, &result_, &pipeline));
    EXPECT_EQ(c.channel, pipeline.channelSize);
    EXPECT_EQ(c.nominal, pipeline.nominalChunkSize);
    EXPECT_EQ(c.chunk, pipeline.chunkSize);
    EXPECT_EQ(c.slice, pipeline.sliceSize);
  }
}

TEST_F(PipelineModelMicrotest, SimRejectsMissingStateOrValidityCallback) {
  EXPECT_EQ(ncclInternalError, ncclTuningPipelineModelSim(&input_, &result_, nullptr));
  state_.pipeline.isValid = nullptr;
  EXPECT_EQ(ncclInternalError, Sim());
  EXPECT_EQ(0, channels_.calls);
}

TEST_F(PipelineModelMicrotest, SimInvalidModelSkipsChannelSelection) {
  state_.pipeline.isValid = [](ncclTuningInput_t*, ncclTuningResult_t*) { return 0; };
  EXPECT_EQ(ncclSuccess, Sim());
  EXPECT_EQ(0, result_.valid);
  EXPECT_FLOAT_EQ(-1, result_.timeUs);
  EXPECT_EQ(0, channels_.calls);
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimPropagatesChannelSelectionFailure) {
  ScopedHook fail(g_pipelineChannels, [](ncclTuningInput_t*, ncclTuningResult_t*, bool) {
    return ncclSystemError;
  });
  EXPECT_EQ(ncclSystemError, Sim());
  EXPECT_EQ(0, active_.calls);
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimZeroActiveChannelsInvalidatesTheResult) {
  ScopedHook empty(g_pipelineActiveChannels, [](ncclTuningInput_t*, const ncclTuningResult_t*) { return 0; });
  state_.pipeline.computePipeline = nullptr;
  EXPECT_EQ(ncclSuccess, Sim());
  EXPECT_EQ(0, result_.valid);
  EXPECT_FLOAT_EQ(-1, result_.timeUs);
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimRejectsMissingPipelineCallbacks) {
  auto compute = state_.pipeline.computePipeline;
  state_.pipeline.computePipeline = nullptr;
  EXPECT_EQ(ncclInternalError, Sim());
  state_.pipeline.computePipeline = compute;
  state_.pipeline.getAlgoStep = nullptr;
  EXPECT_EQ(ncclInternalError, Sim());
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimPropagatesPipelineAndStepErrors) {
  auto compute = state_.pipeline.computePipeline;
  state_.pipeline.computePipeline = [](ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningPipeline*) {
    return ncclInvalidArgument;
  };
  EXPECT_EQ(ncclInvalidArgument, Sim());
  state_.pipeline.computePipeline = compute;
  state_.pipeline.getAlgoStep = [](ncclComm*, int, int, ncclFunc_t,
                                  ncclTuningPipelineStep*, ncclTuningPipelineStep*) { return ncclRemoteError; };
  EXPECT_EQ(ncclRemoteError, Sim());
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimRejectsZeroSliceSizeOrCount) {
  state_.pipeline.computePipeline = [](ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningPipeline* p) {
    *p = {16000, 4000, 4000, 0, 3};
    return ncclSuccess;
  };
  EXPECT_EQ(ncclInternalError, Sim());
  state_.pipeline.computePipeline = [](ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningPipeline* p) {
    *p = {16000, 4000, 4000, 4000, 0};
    return ncclSuccess;
  };
  EXPECT_EQ(ncclInternalError, Sim());
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimRejectsNonpositiveAndNonfinitePipelineTimes) {
  state_.pipeline.getAlgoStep = [](ncclComm* comm, int, int, ncclFunc_t,
                                  ncclTuningPipelineStep* intra, ncclTuningPipelineStep* inter) {
    *intra = {1, static_cast<float>(comm->tuningContext.tuningConstants.baseLatencies[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE]), 1000};
    *inter = {0, 0, 1000};
    return ncclSuccess;
  };
  for (float latency : {-26.f, -24.f, std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(latency);
    comm_->tuningContext.tuningConstants.baseLatencies[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] = latency;
    EXPECT_EQ(ncclInternalError, Sim());
  }
  EXPECT_EQ(0, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimUsesActiveChannelsAndKeepsLaunchLatencyOutsideThePipeline) {
  ASSERT_EQ(ncclSuccess, Sim());
  EXPECT_EQ(1, result_.valid);
  EXPECT_EQ(2, result_.nChannels);
  EXPECT_FLOAT_EQ(53, result_.timeUs);
  EXPECT_FLOAT_EQ(7, latency_);
  // Two 16 kB channels in 23 us; the 40 GB/s bus cap becomes 160/7 GB/s for eight-rank AllReduce.
  EXPECT_NEAR(1.3912174, bandwidth_, 1e-5);
  EXPECT_EQ(1, channels_.calls);
  EXPECT_EQ(1, active_.calls);
  EXPECT_EQ(1, time_.calls);
}

TEST_F(PipelineModelMicrotest, SimConvertsTheBusCapToAlgorithmBandwidth) {
  state_.pipeline.maxBusBw = [](ncclTuningInput_t*, ncclTuningResult_t*) { return 0.175f; };
  ASSERT_EQ(ncclSuccess, Sim());
  EXPECT_NEAR(0.1, bandwidth_, 1e-6);
}

}  // namespace
