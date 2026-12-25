/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Direct host tests of the inherited Rubin policy; platform dispatch remains disabled on AMD.

#include <gtest/gtest.h>

#include <memory>

#include "fakes/nccl_fakes.h"
#include "tuning/cost_model.h"

// The map stores these callbacks; these tests inspect its routing without simulating a pipeline.
#define PIPELINE_INIT_FLOOR(Name) \
  ncclResult_t ncclTuningPipeline##Name##ModelInit(ncclComm*, int, int*, ncclTuningModelState*) { \
    ADD_FAILURE() << "Unexpected pipeline init"; \
    return ncclInternalError; \
  }
PIPELINE_INIT_FLOOR(Tree)
PIPELINE_INIT_FLOOR(Ring)
PIPELINE_INIT_FLOOR(Nvls)
PIPELINE_INIT_FLOOR(NvlsTree)
#undef PIPELINE_INIT_FLOOR

ncclResult_t ncclTuningPipelineModelSim(ncclTuningInput_t*, ncclTuningResult_t*, ncclTuningModelState*) {
  ADD_FAILURE() << "Unexpected pipeline simulation";
  return ncclInternalError;
}

#include RUBIN_H_PATH
#include "tuning/platforms/platforms.h"

namespace {

class RubinMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    ResetNcclFakes();
    comm_ = std::make_unique<ncclComm>();
  }
  void TearDown() override { ResetNcclFakes(); }
  std::unique_ptr<ncclComm> comm_;
};

TEST_F(RubinMicrotest, ConstantsSetProtocolLatenciesAndPreserveOtherHardware) {
  auto& k = comm_->tuningContext.tuningConstants;
  for (auto& hardware : k.hwLatencies) {
    for (auto& algo : hardware) {
      for (double& value : algo) value = -19;
    }
  }
  ncclTuningRubinTuningConstants(&k);
  const double treeLocal[] = {3.49, 5.06, 11.41}, treeNet[] = {19.56, 27.64, 36.32};
  const double ringLocal[] = {2.35, 3.32, 9.5}, ringNet[] = {26, 45, 219.5};
  for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto) {
    EXPECT_DOUBLE_EQ(treeLocal[proto], k.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_TREE][proto]);
    EXPECT_DOUBLE_EQ(treeNet[proto], k.hwLatencies[NCCL_HW_NET][NCCL_ALGO_TREE][proto]);
    EXPECT_DOUBLE_EQ(ringLocal[proto], k.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][proto]);
    EXPECT_DOUBLE_EQ(ringNet[proto], k.hwLatencies[NCCL_HW_NET][NCCL_ALGO_RING][proto]);
    EXPECT_DOUBLE_EQ(-19, k.hwLatencies[NCCL_HW_PCI][NCCL_ALGO_RING][proto]);
    EXPECT_DOUBLE_EQ(-19, k.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_PAT][proto]);
  }
  EXPECT_DOUBLE_EQ(41.35, k.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_NVLS][NCCL_PROTO_SIMPLE]);
  EXPECT_DOUBLE_EQ(40.48, k.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_NVLS_TREE][NCCL_PROTO_SIMPLE]);
  EXPECT_DOUBLE_EQ(34.37, k.hwLatencies[NCCL_HW_NET][NCCL_ALGO_NVLS_TREE][NCCL_PROTO_SIMPLE]);
}

TEST_F(RubinMicrotest, PreInitAdjustsRingLatencyAt64RanksAndForMultipleNodes) {
  struct Case { int nodes, ranks; double latency; };
  for (auto c : {Case{1, 63, 9.5}, {1, 64, 22.5}, {2, 64, 17.3}, {4, 128, 17.3}}) {
    SCOPED_TRACE(::testing::Message() << c.nodes << "/" << c.ranks);
    comm_->nNodes = c.nodes;
    comm_->nRanks = c.ranks;
    ncclTuningRubinPreInit(comm_.get());
    const auto& latencies = comm_->tuningContext.tuningConstants.hwLatencies;
    EXPECT_DOUBLE_EQ(c.latency, latencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][NCCL_PROTO_SIMPLE]);
  }
}

TEST_F(RubinMicrotest, ModelEntrySelectsPipelineCallbacksAndPreservesTheFallback) {
  ncclTuningModelEntry_t fallback{};
  for (int algo = 0; algo < NCCL_NUM_ALGORITHMS; ++algo) {
    for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto) {
      SCOPED_TRACE(::testing::Message() << algo << "/" << proto);
      ncclTuningModelEntry_t* entry = &fallback;
      ASSERT_EQ(ncclSuccess, ncclTuningRubinGetModelEntry(110, algo * NCCL_NUM_PROTOCOLS + proto, &entry));
      ncclTuningModelInitFn_t expected = nullptr;
      if (algo == NCCL_ALGO_TREE) expected = ncclTuningPipelineTreeModelInit;
      if (algo == NCCL_ALGO_RING) expected = ncclTuningPipelineRingModelInit;
      if (algo == NCCL_ALGO_NVLS && proto == NCCL_PROTO_SIMPLE) expected = ncclTuningPipelineNvlsModelInit;
      if (algo == NCCL_ALGO_NVLS_TREE && proto == NCCL_PROTO_SIMPLE) expected = ncclTuningPipelineNvlsTreeModelInit;
      if (expected == nullptr) {
        EXPECT_EQ(&fallback, entry);
        continue;
      }
      ASSERT_NE(&fallback, entry);
      EXPECT_EQ(expected, entry->init);
      EXPECT_EQ(ncclTuningPipelineModelSim, entry->model);
      EXPECT_EQ(nullptr, entry->finalize);
      for (int func = 0; func < NCCL_NUM_FUNCTIONS; ++func) {
        bool enabled = algo == NCCL_ALGO_RING || func == ncclFuncAllReduce ||
          (algo != NCCL_ALGO_TREE && (func == ncclFuncAllGather || func == ncclFuncReduceScatter));
        EXPECT_EQ(enabled, entry->enabled[func]);
      }
    }
  }
}

TEST_F(RubinMicrotest, ChannelCapChecksNodeRankAndMessageBoundaries) {
  struct Case { int nodes, localRanks, algo; size_t bytes; int initial, minimum, expected; };
  constexpr size_t kTwoGiB = size_t(2) << 30;
  for (auto c : {Case{2, 56, NCCL_ALGO_RING, kTwoGiB, 32, 1, 24},
                 {2, 55, NCCL_ALGO_RING, kTwoGiB, 32, 1, 32},
                 {1, 56, NCCL_ALGO_RING, kTwoGiB, 32, 1, 32},
                 {2, 56, NCCL_ALGO_TREE, kTwoGiB, 32, 1, 32},
                 {2, 56, NCCL_ALGO_RING, kTwoGiB + 1, 32, 1, 32},
                 {2, 56, NCCL_ALGO_RING, kTwoGiB - 1, 16, 1, 16},
                 {2, 56, NCCL_ALGO_RING, kTwoGiB, 32, 28, 28},
                 {2, 55, NCCL_ALGO_RING, kTwoGiB, 16, 20, 20}}) {
    SCOPED_TRACE(::testing::Message() << c.nodes << "/" << c.localRanks << "/" << c.bytes << "/" << c.minimum);
    comm_->nNodes = c.nodes;
    comm_->minLocalRanks = c.localRanks;
    ncclTuningInput_t input{};
    input.comm = comm_.get();
    input.nBytes = c.bytes;
    input.minCTAs = c.minimum;
    ncclTuningResult_t result = NCCL_TUNING_RESULT_INIT;
    result.algo = c.algo;
    int channels = c.initial;
    ASSERT_EQ(ncclSuccess, ncclTuningRubinChannelTuning(&input, &result, &channels));
    EXPECT_EQ(c.expected, channels);
  }
}

TEST_F(RubinMicrotest, AmdPlatformDispatchLeavesTheInheritedPolicyDisabled) {
  comm_->nNodes = 2;
  comm_->nRanks = 112;
  comm_->minLocalRanks = 56;
  ncclTuningModelEntry_t fallback{};
  ncclTuningInput_t input{};
  input.comm = comm_.get();
  input.nBytes = size_t(2) << 30;
  ncclTuningResult_t result = NCCL_TUNING_RESULT_INIT;
  result.algo = NCCL_ALGO_RING;
  auto& latency = comm_->tuningContext.tuningConstants.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][NCCL_PROTO_SIMPLE];
  for (int compCap : {107, 110, 125}) {
    SCOPED_TRACE(compCap);
    comm_->minCompCap = compCap;
    latency = -31;
    ncclTuningModelEntry_t* entry = &fallback;
    int channels = 32;
    ASSERT_EQ(ncclSuccess, ncclTuningGetModelPlatformEntry(compCap, NCCL_ALGO_RING * NCCL_NUM_PROTOCOLS, &entry));
    EXPECT_EQ(&fallback, entry);
    ASSERT_EQ(ncclSuccess, ncclTuningPlatformPreInit(comm_.get()));
    EXPECT_DOUBLE_EQ(-31, latency);
    ASSERT_EQ(ncclSuccess, ncclTuningPlatformChannelTuning(&input, &result, &channels));
    EXPECT_EQ(32, channels);
  }
}

}  // namespace
