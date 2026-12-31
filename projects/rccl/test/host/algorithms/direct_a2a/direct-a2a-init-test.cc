/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for rcclDirectA2aAllReduceCommInit in
 * src/algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.cu: what this
 * rank proposes, and that every rank then runs with the agreed limits.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include <cstdlib>
#include <functional>
#include <memory>
#include <map>
#include <string>

#include "fakes/bootstrap_stubs.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"  // RCCL_DIRECT_A2A_* per test through g_loadParam

#include "algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h"
#include "comm.h"

#include DIRECT_A2A_ALL_REDUCE_CC_PATH

namespace {

constexpr int kNRanks = 3;
constexpr int kRank = 1;
constexpr int kPeer = 2;  // the rank a case speaks for
void* const kBootstrap = reinterpret_cast<void*>(0xB007);
char kGfx1151[] = "gfx1151";
char kGfx950[] = "gfx950";

class DirectA2aInitMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The path is opt-in; every case but the ones that say otherwise runs enabled, with the limits at their defaults.
    g_loadParam = ParamOverride({{"RCCL_DIRECT_A2A_ENABLE", 1}});
    g_cuMemEnable = [] { return 0; };  // the scratch is a plain device allocation here
    g_hipThreadExchangeStreamCaptureMode = [](hipStreamCaptureMode*) { return hipSuccess; };
    g_hipExtMallocWithFlags = [this](void** ptr, size_t size, unsigned) {
      if (failAlloc_) {
        *ptr = nullptr;
        return hipErrorOutOfMemory;
      }
      *ptr = std::malloc(size);
      if (*ptr == nullptr) return hipErrorOutOfMemory;
      live_[*ptr] = size;
      return hipSuccess;
    };
    g_hipFree = [this](void* ptr) {
      if (ptr != nullptr) {
        EXPECT_EQ(1u, live_.erase(ptr)) << "free of an untracked pointer";
        std::free(ptr);
      }
      return hipSuccess;
    };
    // The free path reads the allocation's range before releasing it.
    g_hipMemGetAddressRange = [this](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
      auto it = live_.find(ptr);
      if (it == live_.end()) return hipErrorInvalidValue;
      *base = it->first;
      *size = it->second;
      return hipSuccess;
    };
    // Every peer proposes what this rank proposed, except where a case overrides one peer's slot.
    g_bootstrapAllGather = [this](void* state, void* allData, int size) {
      EXPECT_EQ(kBootstrap, state);
      EXPECT_EQ(static_cast<int>(sizeof(rcclDirectA2aLimits)), size);
      auto* slots = static_cast<rcclDirectA2aLimits*>(allData);
      published_ = slots[kRank];
      ++gathers_;
      for (int r = 0; r < kNRanks; ++r) {
        if (r != kRank) slots[r] = slots[kRank];
      }
      if (peerOverride_) peerOverride_(slots[kPeer]);
      return gatherResult_;
    };

    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = kNRanks;
    comm_->nNodes = kNRanks;
    comm_->rank = kRank;
    comm_->minLocalRanks = 1;
    comm_->maxLocalRanks = 1;
    comm_->bootstrap = kBootstrap;
    comm_->archName = kGfx1151;
    comm_->config.launchOrderImplicit = 0;
  }

  void TearDown() override {
    EXPECT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommFini(comm_.get()));
    EXPECT_TRUE(live_.empty()) << live_.size() << " device allocation(s) leaked";
    g_loadParam = [](const char*, int64_t deftVal) { return deftVal; };
    ResetBootstrapStubs();
    ResetHipFakes();
    ResetNcclFakes();
  }

  // What this rank proposes on its own, for comparison with what the comm ends up using.
  static rcclDirectA2aLimits LocalLimits() { return rcclDirectA2aLocalLimits(kNRanks); }

  void ExpectDisabled() const {
    EXPECT_EQ(nullptr, comm_->directA2aScratch);
    EXPECT_EQ(0u, comm_->directA2aScratchBytes);
    EXPECT_EQ(0u, comm_->directA2aMaxBytes);
    EXPECT_EQ(0u, comm_->directA2aOneShotBytes);
    EXPECT_FALSE(comm_->directA2aGraph);
    EXPECT_TRUE(live_.empty()) << "scratch kept while the path is off";
  }

  std::unique_ptr<ncclComm> comm_;
  std::map<void*, size_t> live_;
  std::function<void(rcclDirectA2aLimits&)> peerOverride_;
  rcclDirectA2aLimits published_{};
  int gathers_ = 0;
  bool failAlloc_ = false;
  ncclResult_t gatherResult_ = ncclSuccess;
};

TEST_F(DirectA2aInitMicrotest, CommInit_PublishesThisRanksLimitsAndKeepsTheScratch) {
  ASSERT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommInit(comm_.get()));

  EXPECT_EQ(1, gathers_);
  EXPECT_EQ(LocalLimits().maxBytes, published_.maxBytes);
  EXPECT_EQ(LocalLimits().oneShotBytes, published_.oneShotBytes);
  EXPECT_EQ(1, published_.ready);
  EXPECT_EQ(0, published_.graph) << "RCCL_DIRECT_A2A_GRAPH is unset here";
  EXPECT_NE(nullptr, comm_->directA2aScratch);
  EXPECT_EQ(rcclDirectA2aAllReduceScratchBytes(kNRanks), comm_->directA2aScratchBytes);
  EXPECT_EQ(LocalLimits().maxBytes, comm_->directA2aMaxBytes);
  EXPECT_EQ(LocalLimits().oneShotBytes, comm_->directA2aOneShotBytes);
  EXPECT_FALSE(comm_->directA2aGraph);
}

// The graph path is the one setting every rank has to allow, so it is on only when they all propose it.
TEST_F(DirectA2aInitMicrotest, CommInit_EveryRankAllowsGraph_TakesTheGraphPath) {
  g_loadParam = ParamOverride({{"RCCL_DIRECT_A2A_ENABLE", 1}, {"RCCL_DIRECT_A2A_GRAPH", 1}});

  ASSERT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommInit(comm_.get()));

  EXPECT_EQ(1, published_.graph);
  EXPECT_TRUE(comm_->directA2aGraph);
}

// The agreed limits, not this rank's proposal, are what the comm runs with.
TEST_F(DirectA2aInitMicrotest, CommInit_PeerProposesLess_UsesTheAgreedLimits) {
  g_loadParam = ParamOverride({{"RCCL_DIRECT_A2A_ENABLE", 1}, {"RCCL_DIRECT_A2A_GRAPH", 1}});
  peerOverride_ = [](rcclDirectA2aLimits& peer) {
    peer.maxBytes /= 4;
    peer.oneShotBytes /= 8;
    peer.graph = 0;
  };

  ASSERT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommInit(comm_.get()));

  EXPECT_EQ(LocalLimits().maxBytes / 4, comm_->directA2aMaxBytes);
  EXPECT_EQ(LocalLimits().oneShotBytes / 8, comm_->directA2aOneShotBytes);
  EXPECT_FALSE(comm_->directA2aGraph) << "graph taken although a peer disallows it";
  // The scratch is sized from this rank's own, larger, limits, so it still covers the agreed ones.
  EXPECT_EQ(rcclDirectA2aAllReduceScratchBytes(kNRanks), comm_->directA2aScratchBytes);
}

TEST_F(DirectA2aInitMicrotest, CommInit_PeerNotReady_FreesTheScratchAndStaysOff) {
  peerOverride_ = [](rcclDirectA2aLimits& peer) { peer.ready = 0; };

  ASSERT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommInit(comm_.get()));

  EXPECT_EQ(1, published_.ready) << "this rank was ready and has to say so";
  ExpectDisabled();
}

TEST_F(DirectA2aInitMicrotest, CommInit_GatherFails_FreesTheScratchAndFails) {
  gatherResult_ = ncclSystemError;

  EXPECT_EQ(ncclSystemError, rcclDirectA2aAllReduceCommInit(comm_.get()));

  ExpectDisabled();
}

// Only comm-wide checks may skip the gather: a rank that returns early for a rank-local reason blocks its peers in it.
TEST_F(DirectA2aInitMicrotest, CommInit_CommWideGate_ReturnsWithoutGathering) {
  comm_->nNodes = kNRanks - 1;  // more than one rank on a node

  ASSERT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommInit(comm_.get()));

  EXPECT_EQ(0, gathers_);
  ExpectDisabled();
}

// A rank-local reason not to take the path reaches the gather as not ready, so every rank falls back together.
enum class LocalGate { Disabled, OtherArch, ImplicitLaunchOrder, AllocFailed };

struct LocalGateCase {
  const char* name;
  LocalGate gate;
};

class DirectA2aInitLocalGateMicrotest : public DirectA2aInitMicrotest,
                                        public ::testing::WithParamInterface<LocalGateCase> {};

TEST_P(DirectA2aInitLocalGateMicrotest, CommInit_LocalGate_ProposesNotReady) {
  switch (GetParam().gate) {
    case LocalGate::Disabled: g_loadParam = [](const char*, int64_t deftVal) { return deftVal; }; break;
    case LocalGate::OtherArch: comm_->archName = kGfx950; break;
    case LocalGate::ImplicitLaunchOrder: comm_->config.launchOrderImplicit = 1; break;
    case LocalGate::AllocFailed: failAlloc_ = true; break;
  }

  ASSERT_EQ(ncclSuccess, rcclDirectA2aAllReduceCommInit(comm_.get()));

  EXPECT_EQ(1, gathers_) << "the peers are waiting in this gather";
  EXPECT_EQ(0, published_.ready);
  ExpectDisabled();
}

INSTANTIATE_TEST_SUITE_P(DirectA2aInitLocalGates, DirectA2aInitLocalGateMicrotest,
                         ::testing::Values(LocalGateCase{"Disabled", LocalGate::Disabled},
                                           LocalGateCase{"OtherArch", LocalGate::OtherArch},
                                           LocalGateCase{"ImplicitLaunchOrder", LocalGate::ImplicitLaunchOrder},
                                           LocalGateCase{"AllocFailed", LocalGate::AllocFailed}),
                         [](const ::testing::TestParamInfo<LocalGateCase>& info) {
                           return std::string(info.param.name);
                         });

}  // namespace
