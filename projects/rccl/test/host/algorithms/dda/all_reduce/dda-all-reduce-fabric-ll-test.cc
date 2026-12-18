/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_reduce/dda_all_reduce_fabric_ll.cu: the LL and LL128 one-shot
// and two-shot eligibility, their slot sizing from the all_reduce_dda_ll*.h headers, tier selection, the grids,
// and the launches.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include DDA_ALL_REDUCE_FABRIC_LL_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
uint64_t* const kReadMarks = reinterpret_cast<uint64_t*>(0x3000);
// An LL128 slice carries 1920 payload bytes in 2 KiB on the wire.
constexpr size_t kSliceData = 1920;
constexpr size_t kSliceWire = 2048;

template <typename T, int N>
const void* LLOneShot() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL<T, N>);
}
template <typename T, int N>
const void* LLOneShotInPlace() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL<T, N, true>);
}
template <typename T, int N>
const void* LLTwoShot() {
  return KernelPtr(&dda::common::ddaAllReduceTwoShotLL<T, N>);
}
template <typename T, int N>
const void* LLSpread() {
  return KernelPtr(&dda::common::ddaAllReduceSpreadTwoShotLL<T, N>);
}
// The LL one-shot or spread instance of T the launcher picks for nRanks.
template <typename T>
const void* LLTier(bool spread, int nRanks) {
  if (nRanks == 4) {
    return spread ? LLSpread<T, 4>() : LLOneShot<T, 4>();
  }
  if (nRanks == 8) {
    return spread ? LLSpread<T, 8>() : LLOneShot<T, 8>();
  }
  return spread ? LLSpread<T, 0>() : LLOneShot<T, 0>();
}
// The LL one-shot or spread instance the launcher picks for datatype and nRanks.
const void* LLTypeTier(bool spread, ncclDataType_t datatype, int nRanks) {
  switch (datatype) {
  case ncclFloat16:
    return LLTier<half>(spread, nRanks);
  case ncclBfloat16:
    return LLTier<bf16>(spread, nRanks);
  case ncclFloat8e4m3:
    return LLTier<dda::common::fp8e4m3>(spread, nRanks);
  case ncclFloat8e5m2:
    return LLTier<dda::common::fp8e5m2>(spread, nRanks);
  default:
    return LLTier<float>(spread, nRanks);
  }
}
// Floats in a message of `bytes`.
constexpr size_t Floats(size_t bytes) {
  return bytes / sizeof(float);
}
template <typename T, int N, bool kAligned = true>
const void* LL128OneShot() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL128<T, N, kAligned>);
}
template <typename T, int N, bool kAligned = true>
const void* LL128TwoShot() {
  return KernelPtr(&dda::common::ddaAllReduceTwoShotLL128<T, N, dda::common::kDdaLL128WireCoop, kAligned>);
}

using EligibleFn = bool (*)(ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t);

class DdaAllReduceFabricLLMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      if (it != params_.end()) {
        return it->second;
      }
      auto pinned = pinned_.find(env);
      return pinned == pinned_.end() ? deftVal : pinned->second;
    };
    // The narrow widths the gfx1250 SPX table sets for 16 ranks or fewer.
    g_rcclDdaFabricNarrowThreads = [](const ncclComm*) { return 256; };
    comm().rank = 5;
    comm().addonStopEvent = kStopEvent;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
    ResetNcclFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(EligibleFn fn, size_t count, ncclDataType_t datatype = ncclFloat32, ncclRedOp_t op = ncclSum,
                const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    return fn(mock_.get(), sendbuff, recvbuff, count, datatype, op);
  }

  ncclResult_t RunLL(size_t count, ncclDataType_t datatype = ncclFloat32, rcclDdaLaunchCap cap = {},
                     const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    return ncclAllReduceDdaFabricLL(sendbuff, recvbuff, count, datatype, ncclSum, mock_.get(), kStream, cap);
  }

  const DdaLaunch& RunOneLLOn(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllReduceDdaFabricLL(sendbuff, recvbuff, count, datatype, ncclSum, mock_.get(), kStream, {}),
              ncclSuccess);
    return Only();
  }

  ncclResult_t RunLL128(size_t count, ncclDataType_t datatype = ncclFloat32, rcclDdaLaunchCap cap = {}) {
    return ncclAllReduceDdaFabricLL128(kSendbuff, kRecvbuff, count, datatype, ncclSum, mock_.get(), kStream, cap);
  }

  const DdaLaunch& Only() {
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  const DdaLaunch& RunOneLL(size_t count, ncclDataType_t datatype = ncclFloat32, rcclDdaLaunchCap cap = {},
                           const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    g_ddaLaunches.clear();
    EXPECT_EQ(RunLL(count, datatype, cap, sendbuff, recvbuff), ncclSuccess);
    return Only();
  }

  const DdaLaunch& RunOneLL128(size_t count, ncclDataType_t datatype = ncclFloat32, rcclDdaLaunchCap cap = {}) {
    g_ddaLaunches.clear();
    EXPECT_EQ(RunLL128(count, datatype, cap), ncclSuccess);
    return Only();
  }

  // The kernel the LL128 launcher picks for fp32 `count` on these buffers.
  const void* LL128KernelFor(size_t count, uintptr_t sendbuff, uintptr_t recvbuff) {
    g_ddaLaunches.clear();
    EXPECT_EQ(ncclAllReduceDdaFabricLL128(reinterpret_cast<const void*>(sendbuff), reinterpret_cast<void*>(recvbuff),
                                          count, ncclFloat32, ncclSum, mock_.get(), kStream, rcclDdaLaunchCap{}),
              ncclSuccess);
    return Only().kernel;
  }

  // One-shot thresholds low enough that 1 KiB messages and up run two-shot.
  void OnlyTwoShot() {
    params_["RCCL_DDA_LL_ONESHOT_THRESHOLD"] = 512;
    params_["RCCL_DDA_LL128_ONESHOT_THRESHOLD"] = 512;
  }

  // Whether `tier` is the one that launches `count` elements: one-shot first, else two-shot.
  template <typename Tier>
  bool TierRuns(const Tier& tier, size_t count, ncclDataType_t datatype) {
    const bool oneShot = Eligible(tier.ll128 ? ddaLL128ArOneShotEligible : ddaLLArOneShotEligible, count, datatype);
    const bool twoShot = Eligible(tier.ll128 ? ddaLL128ArTwoShotEligible : ddaLLArTwoShotEligible, count, datatype);
    return tier.twoShot ? !oneShot && twoShot : oneShot;
  }

  // Launches `count` elements on `tier`'s path (LL or LL128) under `cap`.
  template <typename Tier>
  DdaLaunch RunTier(const Tier& tier, size_t count, ncclDataType_t datatype, rcclDdaLaunchCap cap = {}) {
    return tier.ll128 ? RunOneLL128(count, datatype, cap) : RunOneLL(count, datatype, cap);
  }

  // Calls fn(maxBlocks, tier, nRanks, type, bytes, count) for every sweep case a tier runs; 20+ cases per tier.
  template <typename Fn>
  void ForEachTierCase(Fn fn);

  // Blocks `tier`'s path reports for `count` elements under `cap`.
  template <typename Tier>
  uint32_t ReportTier(const Tier& tier, size_t count, ncclDataType_t datatype, rcclDdaLaunchCap cap) {
    return tier.ll128 ? ncclAllReduceDdaFabricLL128Blocks(mock_.get(), count, datatype, cap)
                      : ncclAllReduceDdaFabricLLBlocks(mock_.get(), count, datatype, cap);
  }

  // Common to all four tiers: everything the shape checks look at but the size.
  void ExpectShapeRejections(EligibleFn fn) {
    EXPECT_TRUE(Eligible(fn, 64));
    EXPECT_FALSE(Eligible(fn, 0));
    EXPECT_FALSE(fn(nullptr, kSendbuff, kRecvbuff, 64, ncclFloat32, ncclSum));
    for (ncclRedOp_t op : {ncclProd, ncclMax, ncclMin, ncclAvg}) {
      EXPECT_FALSE(Eligible(fn, 64, ncclFloat32, op)) << "op " << op;
    }
    EXPECT_TRUE(Eligible(fn, 128, ncclFloat16));
    EXPECT_TRUE(Eligible(fn, 128, ncclBfloat16));
    for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
      EXPECT_FALSE(Eligible(fn, 256, datatype)) << "datatype " << datatype;
    }
    EXPECT_TRUE(Eligible(fn, 256, ncclFloat8e4m3));
    EXPECT_TRUE(Eligible(fn, 256, ncclFloat8e5m2));
    g_rcclDdaDatatypeSupported = [](const ncclComm*, ncclDataType_t datatype) { return datatype == ncclFloat8e5m2; };
    EXPECT_FALSE(Eligible(fn, 128, ncclFloat16));
    EXPECT_FALSE(Eligible(fn, 256, ncclFloat8e4m3));
    EXPECT_TRUE(Eligible(fn, 256, ncclFloat8e5m2));
    ResetDdaCollSeams();
    for (int nRanks : {1, 145}) {
      comm().nRanks = nRanks;
      EXPECT_FALSE(Eligible(fn, 64)) << "nRanks " << nRanks;
    }
    comm().nRanks = 2;
    EXPECT_TRUE(Eligible(fn, 64));
    comm().nRanks = 144;
    EXPECT_TRUE(Eligible(fn, 144 * 4));
    comm().nRanks = 8;
    comm().bootstrap = nullptr;
    EXPECT_FALSE(Eligible(fn, 64));
    comm().bootstrap = &mock_.bootstrapPlaceholder;
    comm().ddaFabricBarrierState = nullptr;
    EXPECT_TRUE(Eligible(fn, 64));
    for (int missing = 0; missing < 3; ++missing) {
      mock_.setFabricResourcesPresent(true);
      comm().ddaFabricMemHandler = missing == 0 ? nullptr : comm().ddaFabricMemHandler;
      comm().ddaRegionLL.self = missing == 1 ? nullptr : comm().ddaRegionLL.self;
      comm().ddaRegionLL128.self = missing == 1 ? nullptr : comm().ddaRegionLL128.self;
      comm().ddaRegionLL.peersDev = missing == 2 ? nullptr : comm().ddaRegionLL.peersDev;
      comm().ddaRegionLL128.peersDev = missing == 2 ? nullptr : comm().ddaRegionLL128.peersDev;
      EXPECT_FALSE(Eligible(fn, 64)) << "missing resource " << missing;
    }
    mock_.setFabricResourcesPresent(true);
  }

  DdaFabricMockComm mock_;
  std::map<std::string, int64_t> params_;
  // Params a fixture fixes for all its tests; params_ (which tests clear) overrides them. These tests cover the
  // one-warp-per-slice LL128 kernels; DdaAllReduceFabricLL128PeerParMicrotest covers the peer-parallel default.
  std::map<std::string, int64_t> pinned_{{"RCCL_DDA_LL128_AR_PEER_PARALLEL", 0}};
};

TEST_F(DdaAllReduceFabricLLMicrotest, LLOneShotEligible_SharedShapeChecks) {
  ExpectShapeRejections(ddaLLArOneShotEligible);
  comm().ddaLLEpochDev = nullptr;
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, 64));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LLTwoShotEligible_SharedShapeChecks) {
  ExpectShapeRejections(ddaLLArTwoShotEligible);
  comm().ddaLLEpochDev = nullptr;
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, 64));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LL128OneShotEligible_SharedShapeChecksAndEpoch) {
  ExpectShapeRejections(ddaLL128ArOneShotEligible);
  comm().ddaLLEpochLen = 0;
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, 64));
  comm().ddaLLEpochLen = 1;
  comm().ddaLLEpochDev = nullptr;
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, 64));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LL128TwoShotEligible_SharedShapeChecksAndEpoch) {
  ExpectShapeRejections(ddaLL128ArTwoShotEligible);
  comm().ddaLLEpochLen = 0;
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, 64));
  comm().ddaLLEpochLen = 1;
  comm().ddaLLEpochDev = nullptr;
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, 64));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LLOneShotEligible_UpToOneShotThresholdOnWholeMessage) {
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, (1u << 20) / 4));
  EXPECT_FALSE(Eligible(ddaLLArOneShotEligible, (1u << 20) / 4 + 4));
  params_["RCCL_DDA_LL_ONESHOT_THRESHOLD"] = 1024;
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, 256));
  EXPECT_FALSE(Eligible(ddaLLArOneShotEligible, 260));
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, 512, ncclFloat16));
}

// The ceiling is this comm's rcclDdaLLOneShotThreshold (the arch table's 32-rank 4 MiB, for one), not the env default.
TEST_F(DdaAllReduceFabricLLMicrotest, LLOneShotEligible_UpToOneShotThresholdOfThisComm) {
  const ncclComm* seen = nullptr;
  g_rcclDdaLLOneShotThreshold = [&](const ncclComm* c) {
    seen = c;
    return size_t{4} << 20;
  };
  comm().ddaRegionLL.bytes = 1u << 30;
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, (4u << 20) / 4));
  EXPECT_EQ(seen, mock_.get());
  EXPECT_FALSE(Eligible(ddaLLArOneShotEligible, (4u << 20) / 4 + 4));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LLOneShotEligible_WholeMessageIn16ByteUnitsWithinTheSlot) {
  EXPECT_FALSE(Eligible(ddaLLArOneShotEligible, 6));
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, 12));
  // 8 ranks, a 4 KiB bank: 32 packets, 256 B, per slot.
  comm().ddaRegionLL.bytes = 8192;
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, 64));
  EXPECT_FALSE(Eligible(ddaLLArOneShotEligible, 68));
  // 31 packets per rank floor to a 16-packet slot.
  comm().ddaRegionLL.bytes = 2 * 8 * 31 * 16;
  EXPECT_TRUE(Eligible(ddaLLArOneShotEligible, 32));
  EXPECT_FALSE(Eligible(ddaLLArOneShotEligible, 36));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LLTwoShotEligible_UpToTwoShotThresholdOfThisComm) {
  const ncclComm* seen = nullptr;
  size_t threshold = 2u << 20;
  g_rcclDdaLLTwoShotThreshold = [&](const ncclComm* c) {
    seen = c;
    return threshold;
  };
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, (2u << 20) / 4));
  EXPECT_EQ(seen, mock_.get());
  EXPECT_FALSE(Eligible(ddaLLArTwoShotEligible, (2u << 20) / 4 + 32));
  threshold = 1024;
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, 256));
  EXPECT_FALSE(Eligible(ddaLLArTwoShotEligible, 288));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LLTwoShotEligible_EachShardIn16ByteUnitsWithinHalfASlot) {
  comm().nRanks = 3;
  EXPECT_FALSE(Eligible(ddaLLArTwoShotEligible, 4));
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, 12));
  comm().nRanks = 8;
  EXPECT_FALSE(Eligible(ddaLLArTwoShotEligible, 16));
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, 32));
  // 8 ranks, a 4 KiB bank holding two staging areas: 16 packets, 128 B, per shard.
  comm().ddaRegionLL.bytes = 8192;
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, 256));
  EXPECT_FALSE(Eligible(ddaLLArTwoShotEligible, 288));
  // 31 packets per shard floor to 16.
  comm().ddaRegionLL.bytes = 2 * 2 * 8 * 31 * 16;
  EXPECT_TRUE(Eligible(ddaLLArTwoShotEligible, 256));
  EXPECT_FALSE(Eligible(ddaLLArTwoShotEligible, 288));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LL128OneShotEligible_UpToOneShotThresholdOnWholeMessage) {
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, (4u << 20) / 4));
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, (4u << 20) / 4 + 4));
  params_["RCCL_DDA_LL128_ONESHOT_THRESHOLD"] = 1024;
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, 256));
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, 260));
}

// Buffer alignment differs between ranks and every rank must pick the same tier, so it never decides eligibility.
TEST_F(DdaAllReduceFabricLLMicrotest, LL128OneShotEligible_AlignedWholeMessageWithinTheSlotSlices) {
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, 6));
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, 64, ncclFloat32, ncclSum, reinterpret_cast<void*>(0x1008)));
  EXPECT_TRUE(
      Eligible(ddaLL128ArOneShotEligible, 64, ncclFloat32, ncclSum, kSendbuff, reinterpret_cast<void*>(0x2001)));
  // 8 ranks, a bank of two 2 KiB slices per rank.
  comm().ddaRegionLL128.bytes = 2 * 8 * 2 * kSliceWire;
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, 2 * kSliceData / 4));
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, 2 * kSliceData / 4 + 4));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LL128TwoShotEligible_UpToTwoShotThresholdOfThisComm) {
  const ncclComm* seen = nullptr;
  size_t threshold = 64u << 20;
  g_rcclDdaLL128TwoShotThreshold = [&](const ncclComm* c) {
    seen = c;
    return threshold;
  };
  EXPECT_TRUE(Eligible(ddaLL128ArTwoShotEligible, (64u << 20) / 4));
  EXPECT_EQ(seen, mock_.get());
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, (64u << 20) / 4 + 32));
  threshold = 1024;
  EXPECT_TRUE(Eligible(ddaLL128ArTwoShotEligible, 256));
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, 288));
}

TEST_F(DdaAllReduceFabricLLMicrotest, LL128TwoShotEligible_AlignedShardsWithinHalfTheSlotSlices) {
  comm().nRanks = 3;
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, 4));
  EXPECT_TRUE(Eligible(ddaLL128ArTwoShotEligible, 12));
  comm().nRanks = 8;
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, 16));
  EXPECT_TRUE(Eligible(ddaLL128ArTwoShotEligible, 64, ncclFloat32, ncclSum, reinterpret_cast<void*>(0x1004)));
  EXPECT_TRUE(
      Eligible(ddaLL128ArTwoShotEligible, 64, ncclFloat32, ncclSum, kSendbuff, reinterpret_cast<void*>(0x2002)));
  // 8 ranks, a bank holding two staging areas of two 2 KiB slices per rank.
  comm().ddaRegionLL128.bytes = 2 * 2 * 8 * 2 * kSliceWire;
  EXPECT_TRUE(Eligible(ddaLL128ArTwoShotEligible, 8 * 2 * kSliceData / 4));
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, 8 * (2 * kSliceData + 16) / 4));
}

TEST_F(DdaAllReduceFabricLLMicrotest, TierEligible_EitherShotQualifies) {
  EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(mock_.get(), kSendbuff, kRecvbuff, 64, ncclFloat32, ncclSum));
  EXPECT_TRUE(ncclAllReduceDdaFabricLL128Eligible(mock_.get(), kSendbuff, kRecvbuff, 64, ncclFloat32, ncclSum));
  OnlyTwoShot();
  EXPECT_TRUE(ncclAllReduceDdaFabricLLEligible(mock_.get(), kSendbuff, kRecvbuff, 256, ncclFloat32, ncclSum));
  EXPECT_TRUE(ncclAllReduceDdaFabricLL128Eligible(mock_.get(), kSendbuff, kRecvbuff, 256, ncclFloat32, ncclSum));
  // 260 floats do not split into 16-byte shards across 8 ranks.
  EXPECT_FALSE(ncclAllReduceDdaFabricLLEligible(mock_.get(), kSendbuff, kRecvbuff, 260, ncclFloat32, ncclSum));
  EXPECT_FALSE(ncclAllReduceDdaFabricLL128Eligible(mock_.get(), kSendbuff, kRecvbuff, 260, ncclFloat32, ncclSum));
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_OneShotFirstThenTwoShotElseInternalError) {
  EXPECT_EQ(RunOneLL(64).kernel, (LLOneShot<float, 8>()));
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL(256).kernel, (LLTwoShot<float, 8>()));
  g_ddaLaunches.clear();
  EXPECT_EQ(RunLL(260), ncclInternalError);
  EXPECT_EQ(RunLL(256, ncclInt32), ncclInternalError);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_OneShotFirstThenTwoShotElseInternalError) {
  EXPECT_EQ(RunOneLL128(64).kernel, (LL128OneShot<float, 8>()));
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL128(256).kernel, (LL128TwoShot<float, 8>()));
  g_ddaLaunches.clear();
  EXPECT_EQ(RunLL128(260), ncclInternalError);
  EXPECT_EQ(RunLL128(256, ncclInt32), ncclInternalError);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

// Each LL128 kernel comes in an aligned and an any-address instance; my own buffers pick which.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_AlignedKernelFrom16ByteOwnBuffersOnly) {
  EXPECT_EQ(LL128KernelFor(64, 0x1000, 0x2010), (LL128OneShot<float, 8, true>()));
  EXPECT_EQ(LL128KernelFor(64, 0x1008, 0x2000), (LL128OneShot<float, 8, false>()));
  EXPECT_EQ(LL128KernelFor(64, 0x1000, 0x2001), (LL128OneShot<float, 8, false>()));
  OnlyTwoShot();
  EXPECT_EQ(LL128KernelFor(256, 0x1010, 0x2000), (LL128TwoShot<float, 8, true>()));
  EXPECT_EQ(LL128KernelFor(256, 0x1004, 0x2000), (LL128TwoShot<float, 8, false>()));
  EXPECT_EQ(LL128KernelFor(256, 0x1000, 0x2002), (LL128TwoShot<float, 8, false>()));
  comm().nRanks = 6;
  EXPECT_EQ(LL128KernelFor(240, 0x1000, 0x2008), (LL128TwoShot<float, 0, false>()));
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_EachDatatypeLaunchesItsOwnKernelForBothShots) {
  EXPECT_EQ(RunOneLL(64, ncclFloat16).kernel, (LLOneShot<half, 8>()));
  EXPECT_EQ(RunOneLL(64, ncclBfloat16).kernel, (LLOneShot<bf16, 8>()));
  EXPECT_EQ(RunOneLL(256, ncclFloat8e4m3).kernel, (LLOneShot<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL(256, ncclFloat8e5m2).kernel, (LLOneShot<dda::common::fp8e5m2, 8>()));
  EXPECT_EQ(RunOneLL(64, ncclFloat16).Arg<const half*>(2), kSendbuff);
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL(512, ncclFloat16).kernel, (LLTwoShot<half, 8>()));
  EXPECT_EQ(RunOneLL(512, ncclBfloat16).kernel, (LLTwoShot<bf16, 8>()));
  EXPECT_EQ(RunOneLL(2048, ncclFloat8e4m3).kernel, (LLTwoShot<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL(2048, ncclFloat8e5m2).kernel, (LLTwoShot<dda::common::fp8e5m2, 8>()));
  EXPECT_EQ(RunOneLL(512, ncclBfloat16).Arg<bf16*>(1), kRecvbuff);
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_EachDatatypeLaunchesItsOwnKernelForBothShots) {
  EXPECT_EQ(RunOneLL128(64, ncclFloat16).kernel, (LL128OneShot<half, 8>()));
  EXPECT_EQ(RunOneLL128(64, ncclBfloat16).kernel, (LL128OneShot<bf16, 8>()));
  EXPECT_EQ(RunOneLL128(256, ncclFloat8e4m3).kernel, (LL128OneShot<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL128(256, ncclFloat8e5m2).kernel, (LL128OneShot<dda::common::fp8e5m2, 8>()));
  EXPECT_EQ(RunOneLL128(64, ncclFloat16).Arg<const half*>(2), kSendbuff);
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL128(512, ncclFloat16).kernel, (LL128TwoShot<half, 8>()));
  EXPECT_EQ(RunOneLL128(512, ncclBfloat16).kernel, (LL128TwoShot<bf16, 8>()));
  EXPECT_EQ(RunOneLL128(2048, ncclFloat8e4m3).kernel, (LL128TwoShot<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL128(2048, ncclFloat8e5m2).kernel, (LL128TwoShot<dda::common::fp8e5m2, 8>()));
  EXPECT_EQ(RunOneLL128(512, ncclBfloat16).Arg<bf16*>(1), kRecvbuff);
}

TEST_F(DdaAllReduceFabricLLMicrotest, Run_FourAndEightRanksUnrolledOthersRuntimeInEveryTier) {
  struct Case {
    int nRanks;
    const void* kernels[4];
  };
  const Case cases[] = {
      {4, {LLOneShot<float, 4>(), LLTwoShot<float, 4>(), LL128OneShot<float, 4>(), LL128TwoShot<float, 4>()}},
      {8, {LLOneShot<float, 8>(), LLTwoShot<float, 8>(), LL128OneShot<float, 8>(), LL128TwoShot<float, 8>()}},
      {2, {LLOneShot<float, 0>(), LLTwoShot<float, 0>(), LL128OneShot<float, 0>(), LL128TwoShot<float, 0>()}},
      {16, {LLOneShot<float, 0>(), LLTwoShot<float, 0>(), LL128OneShot<float, 0>(), LL128TwoShot<float, 0>()}}};
  for (const Case& c : cases) {
    params_.clear();
    comm().nRanks = c.nRanks;
    EXPECT_EQ(RunOneLL(64).kernel, c.kernels[0]) << "nRanks " << c.nRanks;
    EXPECT_EQ(RunOneLL128(64).kernel, c.kernels[2]) << "nRanks " << c.nRanks;
    OnlyTwoShot();
    EXPECT_EQ(RunOneLL(1024).kernel, c.kernels[1]) << "nRanks " << c.nRanks;
    EXPECT_EQ(Only().Arg<int>(5), c.nRanks);
    EXPECT_EQ(RunOneLL128(1024).kernel, c.kernels[3]) << "nRanks " << c.nRanks;
    EXPECT_EQ(Only().Arg<int>(5), c.nRanks);
  }
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_OneShotPassesWholeMessageEpochAndBank) {
  comm().ddaRegionLL.bytes = (64u << 20) + 40;
  const DdaLaunch& launch = RunOneLL(64);
  EXPECT_EQ(launch.block.x, 256u);
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<float**>(0), comm().ddaRegionLL.peersDev);
  EXPECT_EQ(launch.Arg<float*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const float*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 64u);
  EXPECT_EQ(launch.Arg<int>(4), 5);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 32u << 20);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(9).flag, comm().abortFlagDev);
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_TwoShotPassesWholeCountEpochAndBank) {
  OnlyTwoShot();
  comm().ddaRegionLL.bytes = (64u << 20) + 40;
  const DdaLaunch& launch = RunOneLL(256);
  EXPECT_EQ(launch.block.x, 1024u);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<float**>(0), comm().ddaRegionLL.peersDev);
  EXPECT_EQ(launch.Arg<float*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const float*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 256u);
  EXPECT_EQ(launch.Arg<int>(4), 5);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 32u << 20);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(9).flag, comm().abortFlagDev);
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_OneShotPassesBytesSlicesEpochAndBank) {
  comm().ddaRegionLL128.bytes = (64u << 20) + 40;
  const DdaLaunch& launch = RunOneLL128(1000, ncclBfloat16);
  EXPECT_EQ(launch.block.x, 512u);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 11u);
  EXPECT_EQ(launch.Arg<bf16**>(0), comm().ddaRegionLL128.peersDev);
  EXPECT_EQ(launch.Arg<bf16*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const bf16*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 2000u);
  EXPECT_EQ(launch.Arg<int>(4), 5);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 2u);
  EXPECT_EQ(launch.Arg<size_t>(9), 32u << 20);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(10).flag, comm().abortFlagDev);
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_TwoShotPassesShardBytesAndSlices) {
  OnlyTwoShot();
  comm().ddaRegionLL128.bytes = (64u << 20) + 40;
  const DdaLaunch& launch = RunOneLL128(8 * 1000, ncclBfloat16);
  EXPECT_EQ(launch.block.x, 512u);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  ASSERT_EQ(launch.args.size(), 11u);
  EXPECT_EQ(launch.Arg<bf16**>(0), comm().ddaRegionLL128.peersDev);
  EXPECT_EQ(launch.Arg<bf16*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const bf16*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 2000u);
  EXPECT_EQ(launch.Arg<int>(4), 5);
  EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
  EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
  EXPECT_EQ(launch.Arg<size_t>(8), 2u);
  EXPECT_EQ(launch.Arg<size_t>(9), 32u << 20);
  EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(10).flag, comm().abortFlagDev);
}

// One-shot LL: a block per 256 packets of the message, capped at ddaFabricMaxBlocks.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_OneShotGridFollowsMessagePackets) {
  EXPECT_EQ(RunOneLL(512).grid.x, 1u);
  EXPECT_EQ(RunOneLL(516).grid.x, 2u);
  EXPECT_EQ(RunOneLL(1024, ncclFloat16).grid.x, 1u);
  EXPECT_EQ(RunOneLL(1u << 16).grid.x, 128u);
  EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), 1u << 16, ncclFloat32), 128u);
  comm().ddaFabricMaxBlocks = 5;
  EXPECT_EQ(RunOneLL(1u << 16).grid.x, 5u);
  EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), 1u << 16, ncclFloat32), 5u);
  comm().ddaFabricMaxBlocks = 0;
  EXPECT_EQ(RunOneLL(1u << 16).grid.x, 1u);
  EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), 1u << 16, ncclFloat32), 1u);
}

// sendbuff == recvbuff takes the kInPlace one-shot, which reads its input through recvbuff.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_InPlaceTakesTheInPlaceOneShot) {
  ASSERT_NE((LLOneShot<float, 8>()), (LLOneShotInPlace<float, 8>()));
  const std::pair<int, std::pair<const void*, const void*>> cases[] = {
      {4, {LLOneShot<float, 4>(), LLOneShotInPlace<float, 4>()}},
      {8, {LLOneShot<float, 8>(), LLOneShotInPlace<float, 8>()}},
      {2, {LLOneShot<float, 0>(), LLOneShotInPlace<float, 0>()}}};
  for (const auto& [nRanks, kernels] : cases) {
    comm().nRanks = nRanks;
    EXPECT_EQ(RunOneLLOn(kRecvbuff, kRecvbuff, 64, ncclFloat32).kernel, kernels.second) << "nRanks " << nRanks;
    EXPECT_EQ(Only().Arg<float*>(1), kRecvbuff);
    EXPECT_EQ(Only().Arg<const float*>(2), kRecvbuff);
    EXPECT_EQ(RunOneLLOn(kSendbuff, kRecvbuff, 64, ncclFloat32).kernel, kernels.first) << "nRanks " << nRanks;
  }
  comm().nRanks = 8;
  EXPECT_EQ(RunOneLLOn(kRecvbuff, kRecvbuff, 128, ncclBfloat16).kernel, (LLOneShotInPlace<bf16, 8>()));
  EXPECT_EQ(RunOneLLOn(kSendbuff, kRecvbuff, 128, ncclBfloat16).kernel, (LLOneShot<bf16, 8>()));
  // Overlapping but distinct buffers are not an in-place call.
  void* shifted = static_cast<char*>(kRecvbuff) + 16;
  EXPECT_EQ(RunOneLLOn(kRecvbuff, shifted, 64, ncclFloat32).kernel, (LLOneShot<float, 8>()));
}

// Two-shot LL: a block per 1024 packets of one shard.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_TwoShotGridFollowsShardPackets) {
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL(8 * 2048).grid.x, 1u);
  EXPECT_EQ(RunOneLL(8 * 2052).grid.x, 2u);
  EXPECT_EQ(RunOneLL(8 * 6144).grid.x, 3u);
  comm().ddaFabricMaxBlocks = 2;
  EXPECT_EQ(RunOneLL(8 * 6144).grid.x, 2u);
  comm().ddaFabricMaxBlocks = 0;
  EXPECT_EQ(RunOneLL(8 * 6144).grid.x, 1u);
}

// With no ddaNarrowThreads (DPX, larger SPX comms, no table) the LL one-shot keeps its 512-thread blocks and the
// spread rule measures a 512-thread one-shot block; the two-shot tiers are 1024 / 512 either way.
TEST_F(DdaAllReduceFabricLLMicrotest, Run_WithoutNarrowThreadsKeepsTheWideBlocks) {
  g_rcclDdaFabricNarrowThreads = [](const ncclComm*) { return 0; };
  comm().ddaFabricMaxBlocks = 256;
  comm().ddaRegionLL.bytes = 1u << 30;
  EXPECT_EQ(RunOneLL(1u << 16).block.x, 512u);
  EXPECT_EQ(Only().grid.x, 64u);
  EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), 1u << 16, ncclFloat32), 64u);
  comm().nRanks = 16;
  EXPECT_EQ(RunOneLL(Floats(4096)).kernel, (LLSpread<float, 0>())) << "512 packets x 16 B x 15 = 120 KiB a block";
  comm().nRanks = 8;
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL(8 * 1536).block.x, 1024u);
  EXPECT_EQ(Only().grid.x, 1u);
  EXPECT_EQ(RunOneLL128(8 * 8 * kSliceData / 4).block.x, 512u);
  EXPECT_EQ(Only().grid.x, 1u);
}

// One-shot LL128: a warp per slice, 16 warps a block.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_OneShotGridFollowsMessageSlices) {
  EXPECT_EQ(RunOneLL128(16 * kSliceData / 4).grid.x, 1u);
  EXPECT_EQ(RunOneLL128(17 * kSliceData / 4).grid.x, 2u);
  EXPECT_EQ(RunOneLL128(17 * kSliceData / 4).Arg<size_t>(8), 17u);
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), 17 * kSliceData / 4, ncclFloat32), 2u);
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), 17 * kSliceData / 4, ncclFloat16), 1u);
  comm().ddaFabricMaxBlocks = 1;
  EXPECT_EQ(RunOneLL128(17 * kSliceData / 4).grid.x, 1u);
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), 17 * kSliceData / 4, ncclFloat32), 1u);
  comm().ddaFabricMaxBlocks = 0;
  EXPECT_EQ(RunOneLL128(17 * kSliceData / 4).grid.x, 1u);
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), 17 * kSliceData / 4, ncclFloat32), 1u);
}

// Two-shot LL128: sized on one shard's slices.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_TwoShotGridFollowsShardSlices) {
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL128(8 * 16 * kSliceData / 4).grid.x, 1u);
  EXPECT_EQ(RunOneLL128(8 * 17 * kSliceData / 4).grid.x, 2u);
  EXPECT_EQ(Only().Arg<size_t>(8), 17u);
  comm().ddaFabricMaxBlocks = 1;
  EXPECT_EQ(RunOneLL128(8 * 17 * kSliceData / 4).grid.x, 1u);
  comm().ddaFabricMaxBlocks = 0;
  EXPECT_EQ(RunOneLL128(8 * 17 * kSliceData / 4).grid.x, 1u);
}

// Grid sweep inputs: every LL datatype, odd and even per-rank sizes (16B multiples), and 2 to 16 ranks.
constexpr ncclDataType_t kLLTypes[] = {ncclFloat32, ncclFloat16, ncclBfloat16, ncclFloat8e4m3, ncclFloat8e5m2};
constexpr size_t kShardBytes[] = {16, 48, 1040, 17 * kSliceData, 3 * 8192 + 16, 65536 + 112, 262144};
constexpr int kSweepRanks[] = {2, 3, 4, 8, 16};

// The fixed shape of each tier before caps existed: threads per block and threads per unit of work. The LL one-shot
// tier's spread messages run kSpreadThreads-wide blocks instead.
struct FixedTier {
  bool ll128;
  bool twoShot;
  unsigned threads;
  unsigned unitThreads;
};
constexpr FixedTier kTiers[] = {
    {false, false, 256, 1}, {false, true, 1024, 1}, {true, false, 512, 32}, {true, true, 512, 32}};
constexpr unsigned kSpreadThreads = dda::common::kDdaLLSpreadThreads;

// Units of work a tier covers: LL packets (8B) or LL128 slices, of the message (one-shot) or one shard (two-shot).
size_t TierUnits(const FixedTier& tier, size_t bytes, int nRanks) {
  const size_t span = tier.twoShot ? bytes / (size_t)nRanks : bytes;
  return tier.ll128 ? dda::common::ddaLL128Slices(span) : span >> 3;
}

// Blocks of the fixed shape: ceil(units / units per block), at most ddaFabricMaxBlocks, at least one.
unsigned FixedBlocks(size_t units, unsigned threads, unsigned unitThreads, int maxBlocks) {
  const size_t perBlock = threads / unitThreads;
  size_t blocks = (units + perBlock - 1) / perBlock;
  blocks = std::min(blocks, (size_t)std::max(maxBlocks, 1));
  return (unsigned)std::max<size_t>(blocks, 1);
}

template <typename Fn>
void DdaAllReduceFabricLLMicrotest::ForEachTierCase(Fn fn) {
  for (int maxBlocks : {256, 5}) {
    comm().ddaFabricMaxBlocks = maxBlocks;
    for (const FixedTier& tier : kTiers) {
      params_.clear();
      if (tier.twoShot) {
        OnlyTwoShot();
      }
      int cases = 0;
      for (int nRanks : kSweepRanks) {
        comm().nRanks = nRanks;
        for (ncclDataType_t type : kLLTypes) {
          for (size_t shard : kShardBytes) {
            const size_t bytes = shard * (size_t)nRanks;
            const size_t count = bytes / ncclTypeSize(type);
            if (!TierRuns(tier, count, type)) {
              continue;
            }
            ++cases;
            SCOPED_TRACE(testing::Message() << "ll128=" << tier.ll128 << " twoShot=" << tier.twoShot
                                            << " maxBlocks=" << maxBlocks << " nRanks=" << nRanks << " type=" << type
                                            << " bytes=" << bytes);
            fn(maxBlocks, tier, nRanks, type, bytes, count);
          }
        }
      }
      EXPECT_GE(cases, 20) << "ll128=" << tier.ll128 << " twoShot=" << tier.twoShot;
    }
  }
}

// Without a cap every tier launches its fixed shape, and its reporter reports the grid it launches.
TEST_F(DdaAllReduceFabricLLMicrotest, Run_NoCapKeepsTheFixedShapeInEveryTier) {
  ForEachTierCase([&](int maxBlocks, const FixedTier& tier, int nRanks, ncclDataType_t type, size_t bytes,
                      size_t count) {
    const DdaLaunch launch = RunTier(tier, count, type);
    const size_t units = TierUnits(tier, bytes, nRanks);
    const unsigned threads =
        launch.kernel == LLTypeTier(true, type, nRanks) ? kSpreadThreads : tier.threads;
    EXPECT_EQ(launch.block.x, threads);
    EXPECT_EQ(launch.grid.x, FixedBlocks(units, threads, tier.unitThreads, maxBlocks));
    const DdaLaunch zero = RunTier(tier, count, type, {0, 0});
    EXPECT_EQ(zero.grid.x, launch.grid.x);
    EXPECT_EQ(zero.block.x, launch.block.x);
    EXPECT_EQ(ReportTier(tier, count, type, {0, 0}), launch.grid.x * launch.grid.y);
  });
}

// A capped launch stays within the cap's blocks and its threads (whole 64-thread granules, at least one) in every tier,
// keeps its kernel, and its reporter reports the grid it launches; the next uncapped call is the fixed shape again.
// Caps above and below ddaFabricMaxBlocks both stay within it. A narrowed block runs the LL one-shot for the spread.
TEST_F(DdaAllReduceFabricLLMicrotest, Run_CapBoundsTheGridAndTheReporterInEveryTier) {
  const rcclDdaLaunchCap caps[] = {{1, 64}, {3, 192}, {17, 256},   {3, 0},  {0, 192}, {17, 96}, {2, 1024},
                                   {1, 0},  {0, 64},  {1000, 4096}, {0, 480}, {0, 992}, {1, 32},  {0, 1}};
  ForEachTierCase([&](int maxBlocks, const FixedTier& tier, int nRanks, ncclDataType_t type, size_t bytes,
                      size_t count) {
    const DdaLaunch fixed = RunTier(tier, count, type);
    for (const rcclDdaLaunchCap& cap : caps) {
      SCOPED_TRACE(testing::Message() << "cap={" << cap.blocks << "," << cap.threads << "}");
      const DdaLaunch capped = RunTier(tier, count, type, cap);
      const bool spread = fixed.kernel == LLTypeTier(true, type, nRanks);
      const bool narrowedSpread = spread && cap.threads > 0 && cap.threads < kSpreadThreads;
      EXPECT_EQ(capped.kernel, narrowedSpread ? LLTypeTier(false, type, nRanks) : fixed.kernel);
      const int blockBound = cap.blocks > 0 ? std::min<int>(cap.blocks, maxBlocks) : maxBlocks;
      const size_t units = TierUnits(tier, bytes, nRanks);
      const unsigned width = spread && !narrowedSpread ? kSpreadThreads : tier.threads;
      EXPECT_GE(capped.grid.x, 1u);
      EXPECT_LE(capped.grid.x, (unsigned)maxBlocks);
      if (cap.blocks > 0) {
        EXPECT_LE(capped.grid.x, cap.blocks);
      }
      EXPECT_LE(capped.block.x, width);
      if (cap.threads >= 64) {
        EXPECT_LE(capped.block.x, cap.threads);
      }
      EXPECT_EQ(capped.block.x % 64, 0u);
      const unsigned threads = capped.block.x;
      EXPECT_EQ(threads, cap.threads > 0 && cap.threads < width ? std::max(cap.threads / 64 * 64, 64u) : width);
      EXPECT_EQ(capped.grid.x, FixedBlocks(units, threads, tier.unitThreads, blockBound))
          << "the capped width sizes the grid";
      EXPECT_EQ(ReportTier(tier, count, type, cap), capped.grid.x * capped.grid.y)
          << "the reporter reports the capped grid";
    }
    const DdaLaunch next = RunTier(tier, count, type);
    EXPECT_EQ(next.grid.x, fixed.grid.x);
    EXPECT_EQ(next.block.x, fixed.block.x);
  });
}

TEST_F(DdaAllReduceFabricLLMicrotest, Blocks_EmptyMessageStillReportsOneBlock) {
  EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), 0, ncclFloat32), 1u);
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), 0, ncclFloat32), 1u);
}

TEST_F(DdaAllReduceFabricLLMicrotest, Run_LaunchErrorIsReportedFromEveryTier) {
  g_hipGetLastError = [] { return hipErrorLaunchFailure; };
  EXPECT_EQ(RunLL(64), ncclUnhandledCudaError);
  EXPECT_EQ(RunLL128(64), ncclUnhandledCudaError);
  OnlyTwoShot();
  EXPECT_EQ(RunLL(256), ncclUnhandledCudaError);
  EXPECT_EQ(RunLL128(256), ncclUnhandledCudaError);
  EXPECT_EQ(g_ddaLaunches.size(), 4u);
}

// Spread once the one-shot's block wire, 16 B x min(packets, 256) x (n - 1), reaches 96 KiB or its saved wire 4 MiB.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_SpreadWhereOneShotBlockWireOrSavedWireIsLarge) {
  comm().ddaRegionLL.bytes = 1u << 30;
  struct Case {
    int nRanks;
    size_t bytes;
    bool spread;
  };
  const Case cases[] = {
      {16, 2048, false},       // 256 packets x 16 B x 15 = 60 KiB a block
      {16, 4096, false},       // still 60 KiB a block, 105 KiB saved
      {16, 128 << 10, false},  // 3.28 MiB saved
      {16, 256 << 10, true},   // 6.56 MiB saved
      {32, 1024, false},       // 128 packets x 16 B x 31 = 62 KiB
      {32, 2048, true},        // 124 KiB
      {12, 4096, false},       // 44 KiB, and 2 x 11 x 10 / 12 x 4 KiB of saved wire
      {64, 1024, true},        // 126 KiB
      {8, 256 << 10, false},   // 28 KiB a block, 2.6 MiB saved
      {8, 512 << 10, true},    // 5.25 MiB saved
      {4, 1 << 20, false},     // 3 MiB saved
      {2, 1 << 20, false},     // nothing saved at 2 ranks
  };
  for (const Case& c : cases) {
    comm().nRanks = c.nRanks;
    EXPECT_EQ(RunOneLL(Floats(c.bytes)).kernel, LLTier<float>(c.spread, c.nRanks)) << c.nRanks << " ranks, " << c.bytes;
  }
}

// Both rules at their exact edges and just below: 96 KiB of block wire at 25 ranks, 4 MiB of saved wire.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_SpreadRuleEdges) {
  EXPECT_TRUE(ddaLLArSpreadWins(2048, 25, 256));       // 256 packets x 16 B x 24 = 96 KiB
  EXPECT_FALSE(ddaLLArSpreadWins(2032, 25, 256));      // 254 packets: 95.25 KiB
  EXPECT_FALSE(ddaLLArSpreadWins(64 << 10, 24, 256));  // a full block: 92 KiB, and 2.8 MiB saved
  EXPECT_TRUE(ddaLLArSpreadWins(3 << 20, 3, 256));     // 2 x 2 x 1 / 3 x 3 MiB = 4 MiB
  EXPECT_FALSE(ddaLLArSpreadWins(1398101, 4, 256));    // 2 x 3 x 2 / 4 x bytes = 4 MiB - 1
  EXPECT_TRUE(ddaLLArSpreadWins(4096, 16, 512));       // 512 packets x 16 B x 15 = 120 KiB
  EXPECT_FALSE(ddaLLArSpreadWins(4096, 16, 256));      // 256 packets: 60 KiB
  comm().nRanks = 25;
  comm().ddaRegionLL.bytes = 1u << 30;
  EXPECT_EQ(RunOneLL(Floats(2048)).kernel, (LLSpread<float, 0>()));
  EXPECT_EQ(RunOneLL(Floats(2032)).kernel, (LLOneShot<float, 0>()));
}

// The spread runs its own grid of kSpreadThreads-wide blocks, which the reporter also returns.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_SpreadTakesItsOwnGridAndArguments) {
  comm().nRanks = 32;
  comm().ddaRegionLL.bytes = (256u << 20) + 40;
  for (size_t bytes : {size_t{2048}, size_t{64} << 10, size_t{1} << 20}) {
    comm().addonStopEvent = kStopEvent;
    const DdaLaunch& launch = RunOneLL(Floats(bytes));
    ASSERT_EQ(launch.kernel, (LLSpread<float, 0>())) << bytes;
    EXPECT_EQ(launch.grid.x, std::max<size_t>(1, bytes / 8 / 512)) << bytes;
    EXPECT_EQ(launch.grid.x, ncclAllReduceDdaFabricLLBlocks(mock_.get(), Floats(bytes), ncclFloat32)) << bytes;
    EXPECT_EQ(launch.block.x, 512u);
    EXPECT_EQ(launch.sharedMemBytes, 0u);
    EXPECT_EQ(launch.stopEvent, kStopEvent);
    ASSERT_EQ(launch.args.size(), 10u);
    EXPECT_EQ(launch.Arg<float**>(0), comm().ddaRegionLL.peersDev);
    EXPECT_EQ(launch.Arg<float*>(1), kRecvbuff);
    EXPECT_EQ(launch.Arg<const float*>(2), kSendbuff);
    EXPECT_EQ(launch.Arg<size_t>(3), Floats(bytes));
    EXPECT_EQ(launch.Arg<int>(4), 5);
    EXPECT_EQ(launch.Arg<int>(5), 32);
    EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
    EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
    EXPECT_EQ(launch.Arg<size_t>(8), 128u << 20);
    EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(9).flag, comm().abortFlagDev);
  }
  comm().ddaFabricMaxBlocks = 5;
  EXPECT_EQ(RunOneLL(Floats(1 << 20)).grid.x, 5u);
  comm().ddaFabricMaxBlocks = 256;
  const DdaLaunch& oneShot = RunOneLL(Floats(1024));  // 128 packets: 62 KiB a block keeps the one-shot
  ASSERT_EQ(oneShot.kernel, (LLOneShot<float, 0>()));
  EXPECT_EQ(oneShot.block.x, 256u);
}

// Shards need not be equal: a rank count that does not divide the message gives the last ranks shorter shards.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_SpreadTakesUnevenShards) {
  comm().nRanks = 25;
  comm().ddaRegionLL.bytes = 1u << 30;
  EXPECT_EQ(RunOneLL(Floats(8192)).kernel, (LLSpread<float, 0>()));   // 1024 packets: 24 shards of 41, one of 40
  comm().nRanks = 64;
  EXPECT_EQ(RunOneLL(Floats(784)).kernel, (LLSpread<float, 0>()));    // 98 packets: 49 shards of 2, 15 empty
  comm().nRanks = 12;
  EXPECT_EQ(RunOneLL(Floats(512 << 10)).kernel, (LLSpread<float, 0>()));
}

// The shard must fit the two-shot slot: a scratch whose two-shot slot is below a shard keeps the one-shot.
TEST_F(DdaAllReduceFabricLLMicrotest, LLSpreadSelected_ShardMustFitTheTwoShotSlot) {
  comm().nRanks = 32;
  comm().ddaRegionLL.bytes = 2 * 32 * 16 * 2 * 16;  // bank 16 KiB: one-shot slot 32 packets, two-shot slot 16
  ASSERT_EQ(dda::common::ddaLLArSlotPkts(dda::common::ddaBankSize(comm().ddaRegionLL.bytes), 32), 32u);
  ASSERT_EQ(dda::common::ddaLLArTwoShotSlotPkts(dda::common::ddaBankSize(comm().ddaRegionLL.bytes), 32), 16u);
  constexpr unsigned kFull = dda::common::kDdaLLSpreadThreads;
  EXPECT_TRUE(ddaLLArSpreadSelected(mock_.get(), 32 * 16 * 8, kFull)) << "16-packet shards fill the 16-packet slot";
  EXPECT_FALSE(ddaLLArSpreadSelected(mock_.get(), 32 * 16 * 8 + 16, kFull)) << "17-packet shards, rounded up";
  EXPECT_FALSE(ddaLLArSpreadSelected(mock_.get(), 1u << 20, kFull));
  comm().ddaRegionLL.bytes = 1u << 30;
  EXPECT_TRUE(ddaLLArSpreadSelected(mock_.get(), 1u << 20, kFull));
  EXPECT_FALSE(ddaLLArSpreadSelected(mock_.get(), 1u << 20, kFull - 64)) << "a narrowed block keeps the one-shot";
}

// A spread block's slice is the even split rounded up to a multiple of 16 packets (256 B of LL lines); an even split
// below 16 packets is kept.
TEST_F(DdaAllReduceFabricLLMicrotest, LLSpreadBlockPkts_EvenSplitRoundedUpTo16Packets) {
  using dda::common::ddaLLSpreadBlockPkts;
  constexpr size_t kAlign = dda::common::kDdaLLSpreadBlockAlignPkts;
  static_assert(kAlign == 16, "16 packets: 256 B of LL lines");
  EXPECT_EQ(ddaLLSpreadBlockPkts(6656, 192), 48u) << "16 ranks, 832 KiB: 35 packets a block unrounded";
  EXPECT_EQ(ddaLLSpreadBlockPkts(8192, 192), 48u) << "16 ranks, 1 MiB: 43 unrounded";
  EXPECT_EQ(ddaLLSpreadBlockPkts(14336, 192), 80u) << "8 ranks, 896 KiB: 75 unrounded";
  EXPECT_EQ(ddaLLSpreadBlockPkts(6144, 192), 32u) << "16 ranks, 768 KiB: already a multiple of 16";
  EXPECT_EQ(ddaLLSpreadBlockPkts(256, 16), 16u) << "32 ranks, 64 KiB: already 16";
  EXPECT_EQ(ddaLLSpreadBlockPkts(512, 64), 8u) << "64 ranks, 256 KiB: 8 packets kept, all 64 blocks busy";
  EXPECT_EQ(ddaLLSpreadBlockPkts(2048, 192), 11u) << "64 ranks, 1 MiB: 11 kept, 187 blocks busy";
  EXPECT_EQ(ddaLLSpreadBlockPkts(911, 192), 5u) << "144 ranks, 1 MiB: 5 kept, one LDS pass of 14";
  EXPECT_EQ(ddaLLSpreadBlockPkts(1, 192), 1u) << "a short shard keeps its 1 packet";
  EXPECT_EQ(ddaLLSpreadBlockPkts(0, 192), 0u) << "an empty shard gives every block an empty slice";
  for (size_t shard : {1u, 5u, 17u, 256u, 308u, 4096u, 14336u, 28672u, 87382u}) {
    for (size_t blocks : {1u, 2u, 7u, 128u, 192u}) {
      SCOPED_TRACE(::testing::Message() << shard << " packets on " << blocks << " blocks");
      const size_t even = (shard + blocks - 1) / blocks;
      const size_t got = ddaLLSpreadBlockPkts(shard, blocks);
      if (even < kAlign) {
        EXPECT_EQ(got, even);
      } else {
        EXPECT_EQ(got % kAlign, 0u);
        EXPECT_GE(got, even);
        EXPECT_LT(got, even + kAlign);
      }
    }
  }
}

// A cap that narrows the blocks keeps the one-shot; one that lowers only the blocks runs the spread on the capped grid.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_SpreadNeedsFullWidthBlocksUnderACap) {
  comm().nRanks = 32;
  comm().ddaRegionLL.bytes = 1u << 30;
  const size_t count = Floats(1 << 20);  // 131072 packets: 256 spread blocks uncapped
  ASSERT_EQ(RunOneLL(count).kernel, (LLSpread<float, 0>()));
  for (uint32_t threads : {64u, 256u, 448u, 511u}) {
    const DdaLaunch& narrowed = RunOneLL(count, ncclFloat32, {0, threads});
    EXPECT_EQ(narrowed.kernel, (LLOneShot<float, 0>())) << threads;
    EXPECT_LT(narrowed.block.x, 512u) << threads;
  }
  for (const rcclDdaLaunchCap cap : {rcclDdaLaunchCap{3, 0}, rcclDdaLaunchCap{17, 512}, rcclDdaLaunchCap{1, 4096}}) {
    const DdaLaunch& capped = RunOneLL(count, ncclFloat32, cap);
    EXPECT_EQ(capped.kernel, (LLSpread<float, 0>())) << cap.blocks;
    EXPECT_EQ(capped.block.x, 512u) << cap.blocks;
    EXPECT_EQ(capped.grid.x, cap.blocks) << cap.blocks;
    EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), count, ncclFloat32, cap), cap.blocks) << cap.blocks;
  }
}

// Every datatype has its own spread kernel.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL_SpreadEachDatatypeLaunchesItsOwnKernel) {
  comm().nRanks = 32;
  comm().ddaRegionLL.bytes = 1u << 30;
  EXPECT_EQ(RunOneLL(2048 / 2, ncclFloat16).kernel, (LLSpread<half, 0>()));
  EXPECT_EQ(RunOneLL(2048 / 2, ncclBfloat16).kernel, (LLSpread<bf16, 0>()));
  EXPECT_EQ(RunOneLL(2048, ncclFloat8e4m3).kernel, (LLSpread<dda::common::fp8e4m3, 0>()));
  EXPECT_EQ(RunOneLL(2048, ncclFloat8e5m2).kernel, (LLSpread<dda::common::fp8e5m2, 0>()));
}

// ---- LDS-staged LL128 wire writer ----

template <typename T, int N, int W, bool kAligned = true>
const void* LL128TwoShotW() {
  return KernelPtr(&dda::common::ddaAllReduceTwoShotLL128<T, N, W, kAligned>);
}

constexpr int kAsync = dda::common::kDdaLL128WireAsync;
constexpr size_t kMiB = 1024 * 1024;

// RCCL_DDA_LL128_ASYNC_WIRE unset or 0: a gfx1250 wave32 comm keeps the cooperative writer and no LDS at every shard.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_StagedWriterOffByDefault) {
  comm().WarpSize = 32;
  for (const bool unset : {true, false}) {
    if (!unset) {
      params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 0;
    }
    for (const size_t count : {16 * kMiB / 4, 32 * kMiB / 4}) {  // 8 ranks: 2 and 4 MiB shards, two-shot
      const DdaLaunch& launch = RunOneLL128(count);
      EXPECT_EQ(launch.kernel, (LL128TwoShot<float, 8>())) << "unset " << unset << " count " << count;
      EXPECT_EQ(launch.sharedMemBytes, 0u) << "unset " << unset << " count " << count;
    }
  }
  params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 1;
  EXPECT_EQ(RunOneLL128(16 * kMiB / 4).kernel, (LL128TwoShotW<float, 8, kAsync>())) << "1 opts in";
}

TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_StagedWriterAlignedKernelFrom16ByteOwnBuffersOnly) {
  params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 1;
  comm().WarpSize = 32;
  EXPECT_EQ(LL128KernelFor(16 * kMiB / 4, 0x1000, 0x2000), (LL128TwoShotW<float, 8, kAsync, true>()));
  EXPECT_EQ(LL128KernelFor(16 * kMiB / 4, 0x1004, 0x2000), (LL128TwoShotW<float, 8, kAsync, false>()));
}

// With RCCL_DDA_LL128_ASYNC_WIRE=1, from a 2 MiB shard a gfx1250 wave32 comm takes the staged writer on the same grid.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_StagedWriterFromTwoMegShardsOnTheSameGrid) {
  params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 1;
  const size_t big = 16 * kMiB / 4;  // 8 ranks: a 2 MiB shard, two-shot
  const DdaLaunch coop = RunOneLL128(big);
  EXPECT_EQ(coop.kernel, (LL128TwoShot<float, 8>())) << "WarpSize 0: the cooperative writer";
  EXPECT_EQ(coop.sharedMemBytes, 0u);
  comm().WarpSize = 32;
  const DdaLaunch staged = RunOneLL128(big);
  EXPECT_EQ(staged.kernel, (LL128TwoShotW<float, 8, kAsync>()));
  EXPECT_EQ(staged.grid.x, coop.grid.x);
  EXPECT_EQ(staged.block.x, coop.block.x);
  EXPECT_EQ(staged.sharedMemBytes, staged.block.x / 32 * 2 * 2048);
  EXPECT_EQ(staged.Arg<size_t>(3), coop.Arg<size_t>(3)) << "same shard bytes";
  EXPECT_EQ(staged.Arg<size_t>(8), coop.Arg<size_t>(8)) << "same slices";

  const DdaLaunch& below = RunOneLL128(16 * kMiB / 4 - 8 * 4);  // one 16 B chunk short of a 2 MiB shard
  EXPECT_EQ(below.kernel, (LL128TwoShot<float, 8>()));
  EXPECT_EQ(below.sharedMemBytes, 0u);
  EXPECT_EQ(RunOneLL128(8 * kMiB / 4).kernel, (LL128TwoShot<float, 8>())) << "1 MiB shard";

  comm().WarpSize = 64;
  const DdaLaunch& wave64 = RunOneLL128(big);
  EXPECT_EQ(wave64.kernel, (LL128TwoShot<float, 8>())) << "an LL128 warp must be one wave";
  EXPECT_EQ(wave64.sharedMemBytes, 0u);

  comm().WarpSize = 32;
  comm().archName = const_cast<char*>("gfx1201");
  const DdaLaunch& noAsync = RunOneLL128(big);
  EXPECT_EQ(noAsync.kernel, (LL128TwoShot<float, 8>())) << "the async LDS stores are gfx1250 only";
  EXPECT_EQ(noAsync.sharedMemBytes, 0u);
}

// The one-shot keeps the cooperative writer at every size: it sends the whole message to each peer.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_OneShotKeepsTheCooperativeWriter) {
  params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 1;
  comm().WarpSize = 32;
  comm().nRanks = 2;
  const DdaLaunch& two = RunOneLL128(4 * kMiB / 4);
  EXPECT_EQ(two.kernel, (LL128OneShot<float, 0>()));
  EXPECT_EQ(two.sharedMemBytes, 0u);
}

// Every rank count and datatype gets its own staged instantiation.
TEST_F(DdaAllReduceFabricLLMicrotest, RunLL128_StagedKernelsPerRankCountAndDatatype) {
  params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 1;
  comm().WarpSize = 32;
  const struct {
    int nRanks;
    const void* two;
  } cases[] = {{4, LL128TwoShotW<float, 4, kAsync>()},
               {8, LL128TwoShotW<float, 8, kAsync>()},
               {16, LL128TwoShotW<float, 0, kAsync>()},
               {32, LL128TwoShotW<float, 0, kAsync>()}};
  for (const auto& c : cases) {
    comm().nRanks = c.nRanks;
    EXPECT_EQ(RunOneLL128(c.nRanks * 2 * kMiB / 4).kernel, c.two) << c.nRanks;
  }
  comm().nRanks = 8;
  EXPECT_EQ(RunOneLL128(16 * kMiB / 2, ncclBfloat16).kernel, (LL128TwoShotW<bf16, 8, kAsync>()));
  EXPECT_EQ(RunOneLL128(16 * kMiB / 2, ncclFloat16).kernel, (LL128TwoShotW<half, 8, kAsync>()));
  EXPECT_EQ(RunOneLL128(16 * kMiB, ncclFloat8e4m3).kernel, (LL128TwoShotW<dda::common::fp8e4m3, 8, kAsync>()));
  EXPECT_EQ(RunOneLL128(16 * kMiB, ncclFloat8e5m2).kernel, (LL128TwoShotW<dda::common::fp8e5m2, 8, kAsync>()));
}

// ---- Peer-parallel LL128 kernels (RCCL_DDA_LL128_AR_PEER_PARALLEL, on by default) ----

template <typename T, int N, bool kAligned = true>
const void* LL128OneShotPP() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL128PeerPar<T, N, kAligned>);
}
template <typename T, int N, bool kAligned = true>
const void* LL128TwoShotPP() {
  return KernelPtr(&dda::common::ddaAllReduceTwoShotLL128PeerPar<T, N, kAligned>);
}

// Floats in `slices` LL128 slices.
constexpr size_t SliceFloats(size_t slices) {
  return slices * kSliceData / 4;
}

// The peer-parallel launch shape: a group of one warp per rank (at most the block) per block, the block doubling up
// to 512 threads only while the group-per-block grid would pass the block cap.
struct PeerParShape {
  unsigned threads;
  unsigned blocks;
};
PeerParShape PeerParModel(int nRanks, size_t slices, int maxBlocks, rcclDdaLaunchCap cap) {
  const unsigned maxThreads = dda::common::ddaCapThreads(512, cap.threads);
  const unsigned group = std::min<unsigned>((unsigned)nRanks, maxThreads / 32) * 32;
  const size_t blockCap = dda::common::ddaCapBlocks((size_t)std::max(maxBlocks, 1), cap.blocks);
  unsigned threads = group;
  while (threads * 2 <= maxThreads && (slices + threads / group - 1) / (threads / group) > blockCap) {
    threads *= 2;
  }
  const size_t groups = threads / group;
  const size_t blocks = std::min((slices + groups - 1) / groups, blockCap);
  return {threads, (unsigned)std::max<size_t>(blocks, 1)};
}

// The production default: peer-parallel on.
class DdaAllReduceFabricLL128PeerParMicrotest : public DdaAllReduceFabricLLMicrotest {
 protected:
  void SetUp() override {
    DdaAllReduceFabricLLMicrotest::SetUp();
    pinned_.clear();
  }
};

TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_BothShotsTakeThePeerParallelKernelOfEachDatatype) {
  EXPECT_EQ(RunOneLL128(64).kernel, (LL128OneShotPP<float, 8>()));
  EXPECT_EQ(RunOneLL128(64, ncclFloat16).kernel, (LL128OneShotPP<half, 8>()));
  EXPECT_EQ(RunOneLL128(64, ncclBfloat16).kernel, (LL128OneShotPP<bf16, 8>()));
  EXPECT_EQ(RunOneLL128(256, ncclFloat8e4m3).kernel, (LL128OneShotPP<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL128(256, ncclFloat8e5m2).kernel, (LL128OneShotPP<dda::common::fp8e5m2, 8>()));
  OnlyTwoShot();
  EXPECT_EQ(RunOneLL128(256).kernel, (LL128TwoShotPP<float, 8>()));
  EXPECT_EQ(RunOneLL128(512, ncclFloat16).kernel, (LL128TwoShotPP<half, 8>()));
  EXPECT_EQ(RunOneLL128(512, ncclBfloat16).kernel, (LL128TwoShotPP<bf16, 8>()));
  EXPECT_EQ(RunOneLL128(2048, ncclFloat8e4m3).kernel, (LL128TwoShotPP<dda::common::fp8e4m3, 8>()));
  EXPECT_EQ(RunOneLL128(2048, ncclFloat8e5m2).kernel, (LL128TwoShotPP<dda::common::fp8e5m2, 8>()));
}

TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_AlignedKernelFrom16ByteOwnBuffersOnly) {
  EXPECT_EQ(LL128KernelFor(64, 0x1000, 0x2000), (LL128OneShotPP<float, 8, true>()));
  EXPECT_EQ(LL128KernelFor(64, 0x1008, 0x2000), (LL128OneShotPP<float, 8, false>()));
  EXPECT_EQ(LL128KernelFor(64, 0x1000, 0x2004), (LL128OneShotPP<float, 8, false>()));
  OnlyTwoShot();
  EXPECT_EQ(LL128KernelFor(256, 0x1000, 0x2000), (LL128TwoShotPP<float, 8, true>()));
  EXPECT_EQ(LL128KernelFor(256, 0x1001, 0x2000), (LL128TwoShotPP<float, 8, false>()));
  EXPECT_EQ(LL128KernelFor(256, 0x1000, 0x2008), (LL128TwoShotPP<float, 8, false>()));
}

// RCCL_DDA_LL128_AR_PEER_PARALLEL=0 restores the one-warp-per-slice kernels and their 512-thread blocks.
TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_OffSwitchRestoresTheFlatKernels) {
  params_["RCCL_DDA_LL128_AR_PEER_PARALLEL"] = 0;
  const DdaLaunch& one = RunOneLL128(64);
  EXPECT_EQ(one.kernel, (LL128OneShot<float, 8>()));
  EXPECT_EQ(one.block.x, 512u);
  OnlyTwoShot();
  const DdaLaunch& two = RunOneLL128(256);
  EXPECT_EQ(two.kernel, (LL128TwoShot<float, 8>()));
  EXPECT_EQ(two.block.x, 512u);
}

// A block holds one warp group, one warp per rank up to 16 warps: 64 / 96 / 128 / 256 / 512 threads at 2 / 3 / 4 / 8 /
// 16+ ranks, so one slice is one block.
TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_BlockIsOneWarpGroup) {
  const struct {
    int nRanks;
    unsigned threads;
  } cases[] = {{2, 64}, {3, 96}, {4, 128}, {8, 256}, {16, 512}, {32, 512}};
  for (const auto& c : cases) {
    comm().nRanks = c.nRanks;
    const DdaLaunch& one = RunOneLL128(16);
    EXPECT_EQ(one.block.x, c.threads) << "nRanks " << c.nRanks;
    EXPECT_EQ(one.grid.x, 1u) << "nRanks " << c.nRanks;
    EXPECT_EQ(one.sharedMemBytes, c.threads / 32 * kSliceWire) << "a wire slice of LDS per warp, nRanks " << c.nRanks;
    EXPECT_EQ(RunOneLL128(SliceFloats(17)).grid.x, 17u) << "a block per slice, nRanks " << c.nRanks;
  }
}

// Blocks widen, two groups then four, only once a group per block would pass the block cap; past that they loop.
TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_BlocksWidenOnlyPastTheBlockCap) {
  comm().nRanks = 4;  // 128-thread groups
  comm().ddaFabricMaxBlocks = 2;
  const struct {
    size_t slices;
    unsigned threads;
    unsigned blocks;
  } cases[] = {{2, 128, 2}, {3, 256, 2}, {4, 256, 2}, {5, 512, 2}, {100, 512, 2}};
  for (const auto& c : cases) {
    const DdaLaunch& one = RunOneLL128(SliceFloats(c.slices));
    EXPECT_EQ(one.block.x, c.threads) << "slices " << c.slices;
    EXPECT_EQ(one.grid.x, c.blocks) << "slices " << c.slices;
    EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), SliceFloats(c.slices), ncclFloat32), c.blocks);
  }
  OnlyTwoShot();
  const DdaLaunch& two = RunOneLL128(4 * SliceFloats(3));  // three slices a shard
  EXPECT_EQ(two.block.x, 256u);
  EXPECT_EQ(two.grid.x, 2u);
}

// Every LL128 sweep case: uncapped, the launch is the peer-parallel shape. Capped, DDA runs another backend's call,
// so the launch is the one RCCL_DDA_LL128_AR_PEER_PARALLEL=0 gives under the same cap. The reporter reports its grid.
TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_PeerParallelOnlyUncapped) {
  const rcclDdaLaunchCap caps[] = {{1, 64}, {3, 192}, {17, 256}, {3, 0},  {0, 192},
                                   {17, 96}, {2, 1024}, {0, 64}, {0, 480}, {1, 32}, {0, 1}};
  ForEachTierCase([&](int maxBlocks, const FixedTier& tier, int nRanks, ncclDataType_t type, size_t bytes,
                      size_t count) {
    if (!tier.ll128) {
      return;
    }
    const DdaLaunch uncapped = RunTier(tier, count, type);
    const PeerParShape shape = PeerParModel(nRanks, TierUnits(tier, bytes, nRanks), maxBlocks, {});
    EXPECT_EQ(uncapped.block.x, shape.threads);
    EXPECT_EQ(uncapped.grid.x, shape.blocks);
    EXPECT_EQ(ReportTier(tier, count, type, {}), uncapped.grid.x * uncapped.grid.y);
    for (const rcclDdaLaunchCap& cap : caps) {
      SCOPED_TRACE(testing::Message() << "cap={" << cap.blocks << "," << cap.threads << "}");
      params_["RCCL_DDA_LL128_AR_PEER_PARALLEL"] = 0;
      const DdaLaunch flat = RunTier(tier, count, type, cap);
      params_.erase("RCCL_DDA_LL128_AR_PEER_PARALLEL");
      const DdaLaunch launch = RunTier(tier, count, type, cap);
      EXPECT_EQ(launch.kernel, flat.kernel);
      EXPECT_EQ(launch.block.x, flat.block.x);
      EXPECT_EQ(launch.grid.x, flat.grid.x);
      EXPECT_EQ(launch.sharedMemBytes, flat.sharedMemBytes);
      EXPECT_EQ(ReportTier(tier, count, type, cap), launch.grid.x * launch.grid.y);
    }
  });
}

// The two-shot is peer-parallel with the cooperative writer only: from a 2 MiB shard, RCCL_DDA_LL128_ASYNC_WIRE=1 on a
// gfx1250 wave32 comm keeps the staged one-warp-per-slice kernel on its 512-thread blocks.
TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, RunLL128_TwoShotPeerParallelOnlyWithTheCooperativeWriter) {
  params_["RCCL_DDA_LL128_ASYNC_WIRE"] = 1;
  comm().WarpSize = 32;
  const size_t big = 16 * kMiB / 4;  // 8 ranks: a 2 MiB shard, two-shot
  const DdaLaunch& staged = RunOneLL128(big);
  EXPECT_EQ(staged.kernel, (LL128TwoShotW<float, 8, kAsync>()));
  EXPECT_EQ(staged.block.x, 512u);
  EXPECT_GT(staged.sharedMemBytes, 0u);
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), big, ncclFloat32), staged.grid.x);
  const DdaLaunch& below = RunOneLL128(big - 8 * 4);  // one 16 B chunk short of a 2 MiB shard
  EXPECT_EQ(below.kernel, (LL128TwoShotPP<float, 8>()));
  EXPECT_EQ(below.sharedMemBytes, below.block.x / 32 * kSliceWire) << "the fold's slice per warp";
  comm().WarpSize = 64;
  EXPECT_EQ(RunOneLL128(big).kernel, (LL128TwoShotPP<float, 8>())) << "no staged writer on wave64";
  EXPECT_EQ(RunOneLL128(64).kernel, (LL128OneShotPP<float, 8>())) << "the one-shot never stages";
}

// Past the rank-scaled cap the one-shot gives way, but only to a two-shot that splits the message into whole 16 B
// shards; anything else stays on the one-shot up to RCCL_DDA_LL128_ONESHOT_THRESHOLD. A capped launch keeps that
// unscaled cap.
TEST_F(DdaAllReduceFabricLL128PeerParMicrotest, LL128OneShotEligible_PastTheRankScaledCapOnlyForTheTwoShot) {
  comm().nRanks = 4;
  const ncclComm* seen = nullptr;
  g_rcclDdaLL128OneShotThreshold = [&](const ncclComm* c) {
    seen = c;
    return 1 * kMiB;  // 4 MiB / 4 ranks
  };
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, kMiB / 4));
  const size_t splits = kMiB / 4 + 16;  // 4 shards of 256 KiB + 16 B
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, splits));
  EXPECT_EQ(seen, mock_.get());
  EXPECT_TRUE(Eligible(ddaLL128ArTwoShotEligible, splits));
  EXPECT_EQ(RunOneLL128(splits).kernel, (LL128TwoShotPP<float, 4>()));
  const size_t ragged = kMiB / 4 + 4;  // shards of 256 KiB + 4 B
  EXPECT_FALSE(Eligible(ddaLL128ArTwoShotEligible, ragged));
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, ragged));
  EXPECT_EQ(RunOneLL128(ragged).kernel, (LL128OneShotPP<float, 4>()));
  EXPECT_TRUE(Eligible(ddaLL128ArOneShotEligible, 4 * kMiB / 4 - 4)) << "ragged, at the unscaled cap";
  EXPECT_FALSE(Eligible(ddaLL128ArOneShotEligible, 4 * kMiB / 4 + 4)) << "ragged, past the unscaled cap";
  const rcclDdaLaunchCap cap{2, 256};
  const DdaLaunch& capped = RunOneLL128(splits, ncclFloat32, cap);
  EXPECT_EQ(capped.kernel, (LL128OneShot<float, 4>())) << "capped: the one-warp one-shot";
  EXPECT_EQ(ncclAllReduceDdaFabricLL128Blocks(mock_.get(), splits, ncclFloat32, cap), capped.grid.x);
}

// The LL tier on gfx1250 wave32 comms, uncapped (ddaArLLGfx1250Uncapped), at the production defaults.
class DdaAllReduceFabricLLGfx1250Microtest : public DdaAllReduceFabricLLMicrotest {
 protected:
  void SetUp() override {
    DdaAllReduceFabricLLMicrotest::SetUp();
    pinned_.clear();  // the production default: the LL128 peer-parallel kernels on
    // The SPX table's narrow LL one-shot blocks, for 16 ranks or fewer only (ddaNarrowMaxRanks).
    g_rcclDdaFabricNarrowThreads = [](const ncclComm* c) { return c->nRanks <= 16 ? 256 : 0; };
    comm().WarpSize = 32;
    // Unequal regions, so a kernel's bank argument shows which region it stages through.
    comm().ddaRegionLL.bytes = size_t{1} << 30;
    comm().ddaRegionLL128.bytes = size_t{1} << 31;
    comm().ddaReadMarksDev = kReadMarks;
    // The gfx1250 tables' AllReduce LL128 tier: on at every rank count.
    g_rcclDdaLL128Threshold = [](const ncclComm*, ncclFunc_t func) {
      return func == ncclFuncAllReduce ? size_t{256} << 20 : 0;
    };
  }

  // The launch of a bf16 message of `bytes` on nRanks, by default out of place on 16 B aligned buffers.
  const DdaLaunch& RunBytes(int nRanks, size_t bytes, const void* sendbuff = kSendbuff, void* recvbuff = kRecvbuff) {
    comm().nRanks = nRanks;
    return RunOneLL(bytes / sizeof(bf16), ncclBfloat16, {}, sendbuff, recvbuff);
  }

  // The same launch in place.
  const DdaLaunch& RunBytesInPlace(int nRanks, size_t bytes) { return RunBytes(nRanks, bytes, kRecvbuff, kRecvbuff); }

  // Blocks the reporter gives the same message.
  uint32_t Reported(int nRanks, size_t bytes) {
    comm().nRanks = nRanks;
    return ncclAllReduceDdaFabricLLBlocks(mock_.get(), bytes / sizeof(bf16), ncclBfloat16);
  }
};

// The split-send instance of the LL128 peer-parallel one-shot.
template <typename T, int N, bool kAligned = true>
const void* LL128SplitSendPP() {
  return KernelPtr(&dda::common::ddaAllReduceFlatLL128PeerParSplitSend<T, N, kAligned>);
}

// The kernel family of a bf16 LL tier launch. Families differ in slot layout or flag placement, so every rank of a
// call must launch the same one; the instance (rank count, alignment, split send) may differ.
template <int N>
void AddBf16Families(std::map<const void*, std::string>& families) {
  families[LLOneShot<bf16, N>()] = "LL one-shot";
  families[LLOneShotInPlace<bf16, N>()] = "LL one-shot";
  families[LLSpread<bf16, N>()] = "LL spread";
  families[LL128OneShotPP<bf16, N>()] = "LL128 one-shot";
  families[LL128OneShotPP<bf16, N, false>()] = "LL128 one-shot";
  families[LL128SplitSendPP<bf16, N>()] = "LL128 one-shot";
  families[LL128SplitSendPP<bf16, N, false>()] = "LL128 one-shot";
  families[LL128TwoShotPP<bf16, N>()] = "LL128 two-shot";
  families[LL128TwoShotPP<bf16, N, false>()] = "LL128 two-shot";
}
std::string Bf16Family(const void* kernel) {
  static const std::map<const void*, std::string> families = [] {
    std::map<const void*, std::string> m;
    AddBf16Families<0>(m);
    AddBf16Families<4>(m);
    AddBf16Families<8>(m);
    m[KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>)] = "LL peer-parallel";
    m[KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16, true>)] = "LL peer-parallel";
    return m;
  }();
  const auto it = families.find(kernel);
  return it == families.end() ? "unknown" : it->second;
}

// Buffers no LL128 kernel may take as 16 B aligned: 8 B off, which the LL kernels' 4 B words still take.
void* const kSendbuffOff8 = reinterpret_cast<void*>(0x1008);
void* const kRecvbuffOff8 = reinterpret_cast<void*>(0x2008);

// The LL peer-parallel one-shot: up to 2 KiB, from 32 KiB of one-shot block wire, (nRanks - 1) x 16 B x packets.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParUpTo2KiBFrom32KiBOfBlockWire) {
  struct Case {
    int nRanks;
    size_t bytes;
    unsigned blocks;   // a block per two peers + one per 64 KiB of wire, raised to 256 items a block, one LDS pass
    unsigned threads;  // a block's (peer, packet) items in 64-thread granules
  };
  const Case cases[] = {{16, 2048, 16, 256}, {17, 1024, 9, 256}, {32, 1024, 17, 256}, {32, 2048, 32, 256},
                        {64, 1024, 34, 256}, {64, 2048, 64, 256}, {12, 2048, 12, 256}};
  for (const Case& c : cases) {
    const DdaLaunch& launch = RunBytes(c.nRanks, c.bytes);
    EXPECT_EQ(launch.kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>)) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(launch.grid.x, c.blocks) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(launch.block.x, c.threads) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(launch.sharedMemBytes, 0u) << "static LDS only";
    EXPECT_EQ(Reported(c.nRanks, c.bytes), c.blocks) << c.nRanks << " " << c.bytes;
    ASSERT_EQ(launch.args.size(), 10u);
    EXPECT_EQ(launch.Arg<bf16**>(0), comm().ddaRegionLL.peersDev);
    EXPECT_EQ(launch.Arg<bf16*>(1), kRecvbuff);
    EXPECT_EQ(launch.Arg<const bf16*>(2), kSendbuff);
    EXPECT_EQ(launch.Arg<size_t>(3), c.bytes / sizeof(bf16));
    EXPECT_EQ(launch.Arg<int>(4), 5);
    EXPECT_EQ(launch.Arg<int>(5), c.nRanks);
    EXPECT_EQ(launch.Arg<uint32_t*>(6), comm().ddaLLEpochDev);
    EXPECT_EQ(launch.Arg<int>(7), comm().ddaLLEpochLen);
    EXPECT_EQ(launch.Arg<size_t>(8), size_t{1} << 29);
    EXPECT_EQ(launch.Arg<dda::common::DdaKernelParams>(9).flag, comm().abortFlagDev);
  }
  // Below 32 KiB of block wire: 16 ranks x 1 KiB is 30 KiB, 8 ranks x 2 KiB 28 KiB. Both keep the one-shot.
  EXPECT_EQ(RunBytes(16, 1024).kernel, LLTypeTier(false, ncclBfloat16, 16));
  EXPECT_EQ(RunBytes(8, 2048).kernel, LLTypeTier(false, ncclBfloat16, 8));
  // Past 2 KiB the LL128 peer-parallel one-shot takes the 32-rank spread.
  EXPECT_EQ(RunBytes(32, 2048 + 16).kernel, (LL128SplitSendPP<bf16, 0>()));
}

// 33 ranks at 2 KiB hold exactly 256 (peer, packet) items a block: 32 peers x 8 packets on 32 blocks. With 31 epoch
// cells a block would hold 32 x 9, so the rule's spread runs.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParTakesExactly256ItemsABlock) {
  const DdaLaunch& launch = RunBytes(33, 2048);
  EXPECT_EQ(launch.kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  EXPECT_EQ(launch.grid.x, 32u);
  EXPECT_EQ(launch.block.x, 256u);
  comm().ddaLLEpochLen = 31;
  const DdaLaunch& rule = RunBytes(33, 2048);
  EXPECT_EQ(rule.kernel, LLTypeTier(true, ncclBfloat16, 33));
  EXPECT_EQ(rule.grid.x, 1u);
}

// A cap on the threads alone also keeps the rule: the LL one-shot on its capped blocks, as the spread needs full
// 512-thread blocks.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, ThreadsOnlyCapKeepsTheRule) {
  comm().nRanks = 32;
  for (const size_t bytes : {size_t{1024}, size_t{4} << 10, size_t{128} << 10}) {
    const DdaLaunch& capped = RunOneLL(bytes / sizeof(bf16), ncclBfloat16, {0, 256});
    EXPECT_EQ(capped.kernel, LLTypeTier(false, ncclBfloat16, 32)) << bytes;
    EXPECT_EQ(capped.block.x, 256u) << bytes;
    EXPECT_EQ(capped.grid.x, std::max<size_t>(bytes / 8 / 256, 1)) << bytes;
    EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), bytes / sizeof(bf16), ncclBfloat16, {0, 256}), capped.grid.x)
      << bytes;
  }
}

// Wave64, another arch, or a launch cap keep the rule's one-shot.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParOffOtherArchesWave64AndCaps) {
  ASSERT_EQ(RunBytes(32, 1024).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  comm().WarpSize = 64;
  EXPECT_EQ(RunBytes(32, 1024).kernel, LLTypeTier(false, ncclBfloat16, 32));
  EXPECT_EQ(Reported(32, 1024), 1u);
  comm().WarpSize = 32;
  comm().archName = const_cast<char*>("gfx950");
  EXPECT_EQ(RunBytes(32, 1024).kernel, LLTypeTier(false, ncclBfloat16, 32));
  comm().archName = const_cast<char*>("gfx1250");
  comm().nRanks = 32;
  const DdaLaunch& capped = RunOneLL(1024 / sizeof(bf16), ncclBfloat16, {16, 0});
  EXPECT_EQ(capped.kernel, LLTypeTier(false, ncclBfloat16, 32));
  EXPECT_EQ(capped.grid.x, 1u);
  const size_t count = 1024 / sizeof(bf16);
  EXPECT_EQ(ncclAllReduceDdaFabricLLBlocks(mock_.get(), count, ncclBfloat16, {16, 0}), 1u);
}

// Each datatype launches its own LL peer-parallel instance.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParEachDatatypeLaunchesItsOwnKernel) {
  comm().nRanks = 32;
  EXPECT_EQ(RunOneLL(1024 / 4, ncclFloat32).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<float>));
  EXPECT_EQ(RunOneLL(1024 / 2, ncclFloat16).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<half>));
  EXPECT_EQ(RunOneLL(1024 / 2, ncclBfloat16).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  EXPECT_EQ(RunOneLL(1024, ncclFloat8e4m3).kernel,
            KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<dda::common::fp8e4m3>));
  EXPECT_EQ(RunOneLL(1024, ncclFloat8e5m2).kernel,
            KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<dda::common::fp8e5m2>));
}

// In place the LL peer-parallel one-shot takes its kInPlace instance on the out-of-place grid; distinct buffers take
// the regular one.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParInPlaceTakesTheInPlaceInstance) {
  const void* const regular = KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>);
  const void* const inPlaceKernel = KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16, true>);
  ASSERT_NE(regular, inPlaceKernel);
  const std::pair<int, size_t> cells[] = {{12, 2048}, {32, 1024}, {96, 2048}};
  for (const auto& [nRanks, bytes] : cells) {
    const DdaLaunch outOfPlace = RunBytes(nRanks, bytes);
    EXPECT_EQ(outOfPlace.kernel, regular) << nRanks << " " << bytes;
    const DdaLaunch inPlace = RunBytesInPlace(nRanks, bytes);
    EXPECT_EQ(inPlace.kernel, inPlaceKernel) << nRanks << " " << bytes;
    EXPECT_EQ(inPlace.grid.x, outOfPlace.grid.x) << nRanks << " " << bytes;
    EXPECT_EQ(inPlace.block.x, outOfPlace.block.x) << nRanks << " " << bytes;
    EXPECT_EQ(Reported(nRanks, bytes), inPlace.grid.x) << nRanks << " " << bytes;
    ASSERT_EQ(inPlace.args.size(), 10u) << nRanks << " " << bytes;
    EXPECT_EQ(inPlace.Arg<bf16*>(1), kRecvbuff);
    EXPECT_EQ(inPlace.Arg<const bf16*>(2), kRecvbuff);
  }
  // Overlapping but distinct buffers are not an in-place call.
  EXPECT_EQ(RunBytes(32, 1024, kRecvbuff, static_cast<char*>(kRecvbuff) + 16).kernel, regular);
  comm().nRanks = 32;
  EXPECT_EQ(RunOneLL(1024 / 4, ncclFloat32, {}, kRecvbuff, kRecvbuff).kernel,
            KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<float, true>));
  EXPECT_EQ(RunOneLL(1024 / 2, ncclFloat16, {}, kRecvbuff, kRecvbuff).kernel,
            KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<half, true>));
  EXPECT_EQ(RunOneLL(1024, ncclFloat8e4m3, {}, kRecvbuff, kRecvbuff).kernel,
            KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<dda::common::fp8e4m3, true>));
  EXPECT_EQ(RunOneLL(1024, ncclFloat8e5m2, {}, kRecvbuff, kRecvbuff).kernel,
            KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<dda::common::fp8e5m2, true>));
}

// The LL peer-parallel grid stays within the LL epoch cells; where they cannot hold 256 items a block, the rule.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParGridKeepsTheEpochCells) {
  EXPECT_EQ(RunBytes(64, 2048).grid.x, 64u);
  comm().ddaLLEpochLen = 64;
  EXPECT_EQ(RunBytes(64, 2048).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  EXPECT_EQ(Reported(64, 2048), 64u);
  comm().ddaLLEpochLen = 63;  // 63 x 5 items a block
  const DdaLaunch& rule = RunBytes(64, 2048);
  EXPECT_EQ(rule.kernel, LLTypeTier(true, ncclBfloat16, 64));
  EXPECT_EQ(rule.grid.x, 1u);
  EXPECT_EQ(Reported(64, 2048), 1u);
}

// The LL peer-parallel one-shot needs a grid of at most 256 (peer, packet) items a block within the CUs: 96 ranks at
// 2 KiB want 128 blocks of 95 x 2 items; on 96 CUs a block would hold 95 x 3, so the rule's spread runs.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParNeedsAtMost256ItemsABlock) {
  const DdaLaunch& wide = RunBytes(96, 2048);
  EXPECT_EQ(wide.kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  EXPECT_EQ(wide.grid.x, 128u);
  EXPECT_EQ(wide.block.x, 192u);
  comm().ddaFabricMaxBlocks = 96;
  const DdaLaunch& rule = RunBytes(96, 2048);
  EXPECT_EQ(rule.kernel, LLTypeTier(true, ncclBfloat16, 96));
  EXPECT_EQ(rule.grid.x, 1u);
  EXPECT_EQ(rule.block.x, 512u);
  EXPECT_EQ(Reported(96, 2048), 1u);
  // 1 KiB holds 95 x 2 items on 64 of the 96 blocks.
  const DdaLaunch& oneKiB = RunBytes(96, 1024);
  EXPECT_EQ(oneKiB.kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  EXPECT_EQ(oneKiB.grid.x, 64u);
  EXPECT_EQ(oneKiB.block.x, 192u);
}

// The LL128 peer-parallel one-shot's grid: a block a slice group while it fits the CUs, plus a sender column per peer
// where that fits too. The default CTA policy lets it take more blocks than the rule's launch.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParOneShotGridAndSplit) {
  struct Case {
    int nRanks;
    size_t bytes;
    unsigned blocks;
    unsigned threads;
    int teamBlocks;
    bool split;
  };
  const Case cases[] = {
    {16, 4 << 10, 18, 512, 3, true},       // 3 slices + 15 one-block columns
    {32, 4 << 10, 34, 512, 3, true},
    {32, 64 << 10, 128, 512, 35, true},    // 35 + 31 x 3
    {32, 128 << 10, 224, 512, 69, true},   // egress 3.9 MiB: 69 + 31 x 5
    {16, 128 << 10, 144, 512, 69, true},   // 69 + 15 x 5
    {8, 128 << 10, 132, 256, 69, true},    // egress 896 KiB: 69 + 7 x 9
    {8, 256 << 10, 137, 256, 137, false},  // 137 + 7 x 18 passes 256: no split
    {4, 512 << 10, 242, 256, 137, true},   // 274 slices: two groups a block, 137 + 3 x 35
    {4, 1 << 20, 242, 512, 137, true},     // 547 slices: four groups a block, 137 + 3 x 35
  };
  for (const Case& c : cases) {
    const DdaLaunch& launch = RunBytes(c.nRanks, c.bytes);
    const int ct = c.nRanks == 4 || c.nRanks == 8 ? c.nRanks : 0;
    const void* kernel = ct == 4   ? (c.split ? LL128SplitSendPP<bf16, 4>() : LL128OneShotPP<bf16, 4>())
                         : ct == 8 ? (c.split ? LL128SplitSendPP<bf16, 8>() : LL128OneShotPP<bf16, 8>())
                                   : (c.split ? LL128SplitSendPP<bf16, 0>() : LL128OneShotPP<bf16, 0>());
    EXPECT_EQ(launch.kernel, kernel) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(launch.grid.x, c.blocks) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(launch.block.x, c.threads) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(Reported(c.nRanks, c.bytes), c.blocks) << c.nRanks << " " << c.bytes;
    EXPECT_EQ(launch.sharedMemBytes, c.threads / 32 * kSliceWire) << "a wire slice of LDS a warp";
    // The split-send kernel takes the team blocks after the one-shot's arguments; without a split they are the grid.
    ASSERT_EQ(launch.args.size(), c.split ? 13u : 11u);
    EXPECT_EQ(launch.Arg<bf16**>(0), comm().ddaRegionLL128.peersDev);
    EXPECT_EQ(launch.Arg<size_t>(3), c.bytes);
    EXPECT_EQ(launch.Arg<size_t>(8), (c.bytes + kSliceData - 1) / kSliceData);
    EXPECT_EQ(launch.Arg<size_t>(9), size_t{1} << 30);
    if (c.split) {
      EXPECT_EQ(launch.Arg<int>(11), c.teamBlocks) << c.nRanks << " " << c.bytes;
    }
  }
}

// Under the EFFICIENCY CTA policy an LL128 pick replaces the rule only on at most its blocks: 4 ranks at 1 MiB and
// 512 KiB (242 of 256), not 8 ranks at 128 KiB (132 of 64) or 16 ranks at 4 KiB and 128 KiB, where the spread rule
// on 512-thread blocks picks the spread but the one-shot runs, nor the 32-rank spread on 1 block.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParEgressPickKeepsTheRulesBlocksUnderEfficiency) {
  comm().config.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  EXPECT_EQ(RunBytes(4, 1 << 20).kernel, (LL128SplitSendPP<bf16, 4>()));
  EXPECT_EQ(RunBytes(4, 1 << 20).grid.x, 242u);
  EXPECT_EQ(RunBytes(4, 512 << 10).kernel, (LL128SplitSendPP<bf16, 4>()));
  EXPECT_EQ(RunBytes(4, 512 << 10).grid.x, 242u);
  const DdaLaunch& eight = RunBytes(8, 128 << 10);
  EXPECT_EQ(eight.kernel, LLTypeTier(false, ncclBfloat16, 8));
  EXPECT_EQ(eight.grid.x, 64u);
  EXPECT_EQ(Reported(8, 128 << 10), 64u);
  EXPECT_EQ(RunBytes(8, 256 << 10).grid.x, 128u);
  for (const size_t bytes : {size_t{4} << 10, size_t{128} << 10}) {
    const DdaLaunch& sixteen = RunBytes(16, bytes);
    EXPECT_EQ(sixteen.kernel, LLTypeTier(false, ncclBfloat16, 16)) << bytes;
    EXPECT_EQ(sixteen.grid.x, bytes / 8 / 256) << bytes;
    EXPECT_EQ(sixteen.block.x, 256u) << bytes;
  }
  const DdaLaunch& spread = RunBytes(32, 4 << 10);
  EXPECT_EQ(spread.kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(spread.grid.x, 1u);
  EXPECT_EQ(Reported(32, 4 << 10), 1u);
}

// EFFICIENCY and ZERO keep the rule's grid for every pick: the LL peer-parallel one-shot (32 ranks at 1 KiB, 17 blocks
// over 1), the LL128 one-shot over the spread (32 ranks at 4 KiB, 34 over 1); a pick on exactly the rule's blocks runs
// (4 ranks at 1 MiB on 242 CUs: 137 team blocks + 3 x 35 sender blocks), and the two-shot on fewer.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, CtaPolicyKeepsTheRulesGridForEveryPick) {
  for (const int policy : {NCCL_CTA_POLICY_EFFICIENCY, NCCL_CTA_POLICY_ZERO}) {
    SCOPED_TRACE(::testing::Message() << "CTA policy " << policy);
    comm().config.CTAPolicy = policy;
    comm().ddaFabricMaxBlocks = DDA_FABRIC_MAXBLOCKS;
    const DdaLaunch& ll = RunBytes(32, 1024);
    EXPECT_EQ(ll.kernel, LLTypeTier(false, ncclBfloat16, 32));
    EXPECT_EQ(ll.grid.x, 1u);
    EXPECT_EQ(Reported(32, 1024), 1u);
    EXPECT_EQ(RunBytesInPlace(32, 1024).grid.x, 1u);
    const DdaLaunch& spread = RunBytes(32, 4 << 10);
    EXPECT_EQ(spread.kernel, LLTypeTier(true, ncclBfloat16, 32));
    EXPECT_EQ(spread.grid.x, 1u);
    EXPECT_EQ(RunBytesInPlace(32, 4 << 10).kernel, LLTypeTier(true, ncclBfloat16, 32));
    const DdaLaunch& twoShot = RunBytes(8, 1 << 20);
    EXPECT_EQ(twoShot.kernel, (LL128TwoShotPP<bf16, 8>()));
    EXPECT_EQ(twoShot.grid.x, 69u);
    comm().ddaFabricMaxBlocks = 242;
    const DdaLaunch& equal = RunBytes(4, 1 << 20);
    EXPECT_EQ(equal.kernel, (LL128SplitSendPP<bf16, 4>()));
    EXPECT_EQ(equal.grid.x, 242u);
    EXPECT_EQ(Reported(4, 1 << 20), 242u);
    comm().ddaFabricMaxBlocks = 241;  // the split no longer fits: the one-shot's 137 team blocks, within 241
    const DdaLaunch& noSplit = RunBytes(4, 1 << 20);
    EXPECT_EQ(noSplit.kernel, (LL128OneShotPP<bf16, 4>()));
    EXPECT_EQ(noSplit.grid.x, 137u);
  }
}

// Under EFFICIENCY and ZERO no launch of the LL tier takes more blocks than the rule's (the launch with the picks off,
// here on wave64), in place or out of place; under the default policy some do.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, CtaPolicyGridNeverPassesTheRulesGrid) {
  int wider = 0;
  for (const int policy : {NCCL_CTA_POLICY_DEFAULT, NCCL_CTA_POLICY_EFFICIENCY, NCCL_CTA_POLICY_ZERO}) {
    comm().config.CTAPolicy = policy;
    for (const int nRanks : {4, 8, 9, 16, 17, 24, 32, 33, 64, 96}) {
      for (size_t bytes = 256; bytes <= (size_t{1} << 20); bytes *= 2) {
        comm().WarpSize = 64;
        const unsigned ruleGrid = RunBytes(nRanks, bytes).grid.x;
        comm().WarpSize = 32;
        const unsigned outOfPlace = RunBytes(nRanks, bytes).grid.x;
        const unsigned inPlace = RunBytesInPlace(nRanks, bytes).grid.x;
        if (policy == NCCL_CTA_POLICY_DEFAULT) {
          wider += outOfPlace > ruleGrid ? 1 : 0;
          continue;
        }
        EXPECT_LE(outOfPlace, ruleGrid) << "policy " << policy << ", " << nRanks << " ranks, " << bytes << " B";
        EXPECT_LE(inPlace, ruleGrid) << "policy " << policy << ", " << nRanks << " ranks, " << bytes << " B in place";
      }
    }
  }
  EXPECT_GT(wider, 0) << "no pick took more blocks than the rule under the default policy";
}

// In place the LL128 peer-parallel one-shot launches the split send on the out-of-place call's grid and arguments.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParInPlaceLaunchesTheSplitGrid) {
  const DdaLaunch& inPlace = RunBytesInPlace(16, 4 << 10);
  EXPECT_EQ(inPlace.kernel, (LL128SplitSendPP<bf16, 0>()));
  EXPECT_EQ(inPlace.grid.x, 18u);  // 3 team blocks + 15 one-block columns
  EXPECT_EQ(inPlace.block.x, 512u);
  EXPECT_EQ(inPlace.sharedMemBytes, 512 / 32 * kSliceWire);
  ASSERT_EQ(inPlace.args.size(), 13u);
  EXPECT_EQ(inPlace.Arg<bf16*>(1), kRecvbuff);
  EXPECT_EQ(inPlace.Arg<const bf16*>(2), kRecvbuff);
  EXPECT_EQ(inPlace.Arg<int>(11), 3);
  EXPECT_EQ(inPlace.Arg<uint64_t*>(12), kReadMarks);
  EXPECT_EQ(Reported(16, 4 << 10), 18u);
  EXPECT_EQ(Reported(32, 128 << 10), 224u);
}

// Buffers that are not 16 B aligned take the kAligned=false instance on the aligned launch's grid, block, LDS and
// arguments, so the rank meets aligned peers: misaligned sendbuff or recvbuff, out of place or in place.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParUnalignedBuffersKeepTheFamilyAndTheGrid) {
  struct Case {
    int nRanks;
    size_t bytes;
    const void* aligned;  // the out-of-place, 16 B aligned instance
    const void* unaligned;
  };
  const Case cases[] = {
    {8, 128 << 10, LL128SplitSendPP<bf16, 8>(), LL128SplitSendPP<bf16, 8, false>()},
    {16, 4 << 10, LL128SplitSendPP<bf16, 0>(), LL128SplitSendPP<bf16, 0, false>()},
    {32, 4 << 10, LL128SplitSendPP<bf16, 0>(), LL128SplitSendPP<bf16, 0, false>()},
    {8, 256 << 10, LL128OneShotPP<bf16, 8>(), LL128OneShotPP<bf16, 8, false>()},  // no split
    {8, 1 << 20, LL128TwoShotPP<bf16, 8>(), LL128TwoShotPP<bf16, 8, false>()},
  };
  const std::pair<const void*, void*> misaligned[] = {{kSendbuffOff8, kRecvbuff}, {kSendbuff, kRecvbuffOff8}};
  for (const Case& c : cases) {
    const DdaLaunch aligned = RunBytes(c.nRanks, c.bytes);
    ASSERT_EQ(aligned.kernel, c.aligned) << c.nRanks << " " << c.bytes;
    for (const auto& [send, recv] : misaligned) {
      const DdaLaunch& launch = RunBytes(c.nRanks, c.bytes, send, recv);
      EXPECT_EQ(launch.kernel, c.unaligned) << c.nRanks << " " << c.bytes;
      EXPECT_EQ(launch.grid.x, aligned.grid.x) << c.nRanks << " " << c.bytes;
      EXPECT_EQ(launch.block.x, aligned.block.x) << c.nRanks << " " << c.bytes;
      EXPECT_EQ(launch.sharedMemBytes, aligned.sharedMemBytes) << c.nRanks << " " << c.bytes;
      ASSERT_EQ(launch.args.size(), aligned.args.size()) << c.nRanks << " " << c.bytes;
      EXPECT_EQ(launch.Arg<bf16*>(1), recv);
      EXPECT_EQ(launch.Arg<const bf16*>(2), send);
      EXPECT_EQ(launch.Arg<size_t>(3), aligned.Arg<size_t>(3));
      EXPECT_EQ(launch.Arg<size_t>(8), aligned.Arg<size_t>(8));
    }
  }
  // In place on a misaligned buffer: the unaligned split send on the aligned grid and team blocks.
  comm().nRanks = 16;
  const DdaLaunch& inPlace = RunOneLL((4 << 10) / sizeof(bf16), ncclBfloat16, {}, kRecvbuffOff8, kRecvbuffOff8);
  EXPECT_EQ(inPlace.kernel, (LL128SplitSendPP<bf16, 0, false>()));
  EXPECT_EQ(inPlace.grid.x, 18u);
  ASSERT_EQ(inPlace.args.size(), 13u);
  EXPECT_EQ(inPlace.Arg<int>(11), 3);
}

// In place takes the out-of-place call's launch at 17 to 32 ranks, where a slice folds in two rounds, and the reporter
// says so. Pinned grids are teamBlocks + (nRanks - 1) x column height. Where out of place does not split, both keep
// the rule.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParInPlaceTakesTheOutOfPlaceLaunch) {
  struct Pinned {
    int nRanks;
    size_t bytes;
    unsigned blocks;
    int teamBlocks;
  };
  const Pinned pinned[] = {
    {32, 4 << 10, 34, 3}, {32, 8 << 10, 36, 5}, {32, 16 << 10, 40, 9}, {32, 32 << 10, 80, 18},
    {24, 4 << 10, 26, 3}, {24, 8 << 10, 28, 5}, {24, 16 << 10, 32, 9}, {24, 32 << 10, 64, 18},
  };
  for (const Pinned& p : pinned) {
    const DdaLaunch inPlace = RunBytesInPlace(p.nRanks, p.bytes);
    EXPECT_EQ(inPlace.kernel, (LL128SplitSendPP<bf16, 0>())) << p.nRanks << " " << p.bytes;
    EXPECT_EQ(inPlace.grid.x, p.blocks) << p.nRanks << " " << p.bytes;
    ASSERT_EQ(inPlace.args.size(), 13u) << p.nRanks << " " << p.bytes;
    EXPECT_EQ(inPlace.Arg<int>(11), p.teamBlocks) << p.nRanks << " " << p.bytes;
    EXPECT_EQ(Reported(p.nRanks, p.bytes), p.blocks) << p.nRanks << " " << p.bytes;
  }
  int split = 0;
  for (int nRanks = 17; nRanks <= 32; ++nRanks) {
    for (size_t bytes = 4 << 10; bytes <= (32 << 10); bytes *= 2) {
      const DdaLaunch outOfPlace = RunBytes(nRanks, bytes);
      const DdaLaunch inPlace = RunBytesInPlace(nRanks, bytes);
      EXPECT_EQ(inPlace.kernel, outOfPlace.kernel) << nRanks << " " << bytes;
      EXPECT_EQ(inPlace.grid.x, outOfPlace.grid.x) << nRanks << " " << bytes;
      EXPECT_EQ(inPlace.block.x, outOfPlace.block.x) << nRanks << " " << bytes;
      EXPECT_EQ(inPlace.sharedMemBytes, outOfPlace.sharedMemBytes) << nRanks << " " << bytes;
      ASSERT_EQ(inPlace.args.size(), outOfPlace.args.size()) << nRanks << " " << bytes;
      if (outOfPlace.kernel == (LL128SplitSendPP<bf16, 0>())) {
        ++split;
        EXPECT_EQ(inPlace.Arg<int>(11), outOfPlace.Arg<int>(11)) << nRanks << " " << bytes;
      }
    }
  }
  EXPECT_GT(split, 0) << "no cell took the split send";
  // 17 ranks at 256 KiB would need 137 + 16 x 9 sender blocks: no split, so the rule's spread in and out of place.
  EXPECT_EQ(RunBytes(17, 256 << 10).kernel, LLTypeTier(true, ncclBfloat16, 17));
  EXPECT_EQ(RunBytesInPlace(17, 256 << 10).kernel, LLTypeTier(true, ncclBfloat16, 17));
}

// Every rank of a call launches the same kernel family whatever its buffers: out of place or in place, 16 B aligned
// or 8 B off, under each CTA policy, at rank counts and sizes on every side of the picks' edges.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, KernelFamilyIgnoresThisRanksBuffers) {
  const std::pair<const void*, void*> buffers[] = {{kSendbuff, kRecvbuff},     {kRecvbuff, kRecvbuff},
                                                   {kSendbuffOff8, kRecvbuff}, {kSendbuff, kRecvbuffOff8},
                                                   {kRecvbuffOff8, kRecvbuffOff8}};
  int ll128Cells = 0;
  for (const int policy : {NCCL_CTA_POLICY_DEFAULT, NCCL_CTA_POLICY_EFFICIENCY, NCCL_CTA_POLICY_ZERO}) {
    comm().config.CTAPolicy = policy;
    for (const int nRanks : {2, 4, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64, 96}) {
      for (size_t bytes = 256; bytes <= (size_t{1} << 20); bytes *= 2) {
        std::string family;
        for (const auto& [send, recv] : buffers) {
          const std::string got = Bf16Family(RunBytes(nRanks, bytes, send, recv).kernel);
          ASSERT_NE(got, "unknown") << nRanks << " " << bytes;
          if (family.empty()) {
            family = got;
            ll128Cells += family.rfind("LL128", 0) == 0 ? 1 : 0;
          }
          EXPECT_EQ(got, family) << "policy " << policy << ", " << nRanks << " ranks, " << bytes << " B, send "
                                 << send << ", recv " << recv;
        }
      }
    }
  }
  EXPECT_GT(ll128Cells, 0) << "no cell reached an LL128 pick";
}

// Rule edges: two ranks a warp at most (32 ranks yes, 33 and 64 no), egress to 4 MiB, from 832 KiB off the spread.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParRankRoundsAndEgressEdges) {
  EXPECT_EQ(RunBytes(32, 8 << 10).kernel, (LL128SplitSendPP<bf16, 0>()));
  EXPECT_EQ(RunBytes(33, 8 << 10).kernel, LLTypeTier(true, ncclBfloat16, 33));
  const DdaLaunch& wide = RunBytes(64, 8 << 10);
  EXPECT_EQ(wide.kernel, LLTypeTier(true, ncclBfloat16, 64));
  EXPECT_EQ(wide.grid.x, 2u);
  // 32 ranks: 31 x 135296 B is 4 MiB - 128 B of egress; 16 B more is past it and no 16 B shard, so the spread.
  EXPECT_EQ(RunBytes(32, 135296).kernel, (LL128SplitSendPP<bf16, 0>()));
  EXPECT_EQ(RunBytes(32, 135312).kernel, LLTypeTier(true, ncclBfloat16, 32));
  // 9 ranks run the one-shot: 8 x 104 KiB is 832 KiB of egress, 16 B less keeps the rule's one-shot.
  EXPECT_EQ(RunBytes(9, 104 << 10).kernel, (LL128SplitSendPP<bf16, 0>()));
  const DdaLaunch& below = RunBytes(9, (104 << 10) - 16);
  EXPECT_EQ(below.kernel, LLTypeTier(false, ncclBfloat16, 9));
  EXPECT_EQ(below.grid.x, 52u);
  EXPECT_EQ(below.block.x, 256u);
  // 4 and 8 ranks: 768 and 448 KiB of egress keep the rule's one-shot.
  EXPECT_EQ(RunBytes(4, 256 << 10).kernel, LLTypeTier(false, ncclBfloat16, 4));
  EXPECT_EQ(RunBytes(8, 64 << 10).kernel, LLTypeTier(false, ncclBfloat16, 8));
  // Where the rule runs the spread on 16 KiB shards or more it keeps it, whatever the egress.
  const DdaLaunch& spread16 = RunBytes(16, 256 << 10);
  EXPECT_EQ(spread16.kernel, LLTypeTier(true, ncclBfloat16, 16));
  EXPECT_EQ(spread16.grid.x, 64u);
  EXPECT_EQ(RunBytes(8, 512 << 10).kernel, LLTypeTier(true, ncclBfloat16, 8));
  EXPECT_EQ(RunBytes(16, (256 << 10) - 16 * 16).kernel, (LL128OneShotPP<bf16, 0>()));  // shard 16 KiB - 16 B
}

// 17 ranks at 256 KiB send exactly 4 MiB of egress on 15420 B shards, where the spread rule picks the spread: the
// LL128 split send takes it once its 137 + 16 x 9 blocks fit the CUs. 16 B more passes 4 MiB, and no 16 B shard
// splits it, so the rule's spread runs.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParOneShotTakesExactly4MiBOfEgress) {
  comm().ddaFabricMaxBlocks = 512;
  comm().ddaLLEpochLen = 512;
  const DdaLaunch& launch = RunBytes(17, 256 << 10);
  EXPECT_EQ(launch.kernel, (LL128SplitSendPP<bf16, 0>()));
  EXPECT_EQ(launch.grid.x, 281u);
  ASSERT_EQ(launch.args.size(), 13u);
  EXPECT_EQ(launch.Arg<int>(11), 137);
  EXPECT_EQ(RunBytes(17, (256 << 10) + 16).kernel, LLTypeTier(true, ncclBfloat16, 17));
}

// Past 4 MiB of egress the LL128 peer-parallel two-shot takes whole 16 B shards from 128 KiB, a group a slice.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParTwoShotFrom128KiBShards) {
  const DdaLaunch& launch = RunBytes(8, 1 << 20);
  EXPECT_EQ(launch.kernel, (LL128TwoShotPP<bf16, 8>()));
  EXPECT_EQ(launch.grid.x, 69u);
  EXPECT_EQ(launch.block.x, 256u);
  EXPECT_EQ(Reported(8, 1 << 20), 69u);
  EXPECT_EQ(launch.sharedMemBytes, 256 / 32 * kSliceWire) << "a wire slice of LDS a warp";
  ASSERT_EQ(launch.args.size(), 11u);
  const size_t shard = (1 << 20) / 8;
  EXPECT_EQ(launch.Arg<bf16**>(0), comm().ddaRegionLL128.peersDev);
  EXPECT_EQ(launch.Arg<size_t>(3), shard);
  EXPECT_EQ(launch.Arg<size_t>(8), (shard + kSliceData - 1) / kSliceData);
  EXPECT_EQ(launch.Arg<size_t>(9), size_t{1} << 30);
  // 16 B under 128 KiB shards, and 64 KiB shards, keep the rule's spread.
  EXPECT_EQ(RunBytes(8, (1 << 20) - 8 * 16).kernel, LLTypeTier(true, ncclBfloat16, 8));
  const DdaLaunch& small = RunBytes(16, 1 << 20);
  EXPECT_EQ(small.kernel, LLTypeTier(true, ncclBfloat16, 16));
  EXPECT_EQ(small.grid.x, 256u);
  EXPECT_EQ(RunBytes(32, 1 << 20).kernel, LLTypeTier(true, ncclBfloat16, 32));
  // A message no rank count divides into 16 B shards keeps the rule.
  EXPECT_EQ(RunBytes(12, 1 << 20).kernel, LLTypeTier(true, ncclBfloat16, 12));
}

// Wave64, another arch, or a launch cap keep the rule's launch.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParOffOtherArchesWave64AndCaps) {
  const size_t bytes = 4096;  // 32 ranks: the spread on its one-shot grid, 1 block
  ASSERT_EQ(RunBytes(32, bytes).kernel, (LL128SplitSendPP<bf16, 0>()));
  comm().WarpSize = 64;
  EXPECT_EQ(RunBytes(32, bytes).kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(RunBytes(32, bytes).grid.x, 1u);
  EXPECT_EQ(Reported(32, bytes), 1u);
  comm().WarpSize = 32;
  comm().archName = const_cast<char*>("gfx950");
  EXPECT_EQ(RunBytes(32, bytes).kernel, LLTypeTier(true, ncclBfloat16, 32));
  comm().archName = const_cast<char*>("gfx1250");
  comm().nRanks = 32;
  const DdaLaunch& capped = RunOneLL(bytes / sizeof(bf16), ncclBfloat16, {16, 0});
  EXPECT_EQ(capped.kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(capped.grid.x, 1u);
}

// Each datatype launches its own LL128 peer-parallel instance.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParEachDatatypeLaunchesItsOwnKernel) {
  comm().nRanks = 32;
  EXPECT_EQ(RunOneLL(4096 / 4, ncclFloat32).kernel, (LL128SplitSendPP<float, 0>()));
  EXPECT_EQ(RunOneLL(4096 / 2, ncclFloat16).kernel, (LL128SplitSendPP<half, 0>()));
  EXPECT_EQ(RunOneLL(4096 / 2, ncclBfloat16).kernel, (LL128SplitSendPP<bf16, 0>()));
  EXPECT_EQ(RunOneLL(4096, ncclFloat8e4m3).kernel, (LL128SplitSendPP<dda::common::fp8e4m3, 0>()));
  EXPECT_EQ(RunOneLL(4096, ncclFloat8e5m2).kernel, (LL128SplitSendPP<dda::common::fp8e5m2, 0>()));
}

// The LL128 picks' grids stay within the CUs and the LL epoch cells.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParGridsKeepTheEpochCells) {
  comm().ddaLLEpochLen = 100;
  EXPECT_EQ(RunBytes(16, 128 << 10).grid.x, 69u);  // 69 + 75 sender blocks would pass 100 cells: no split
  EXPECT_EQ(RunBytes(16, 128 << 10).args.size(), 11u);
  comm().ddaLLEpochLen = 40;
  EXPECT_EQ(RunBytes(4, 1 << 20).grid.x, 40u);  // 547 slices on 40 blocks of four groups
  EXPECT_EQ(RunBytes(4, 1 << 20).block.x, 512u);
}

// LL128 picks need the LL128 region's slot: 3 slices at 16 ranks and 4 KiB, 69 for the 8-rank 1 MiB two-shot. A bank
// 128 B short keeps the rule.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParPicksFitTheLL128RegionsSlots) {
  comm().ddaRegionLL128.bytes = 2 * 3 * 16 * kSliceWire;
  EXPECT_EQ(RunBytes(16, 4 << 10).kernel, (LL128SplitSendPP<bf16, 0>()));
  comm().ddaRegionLL128.bytes -= 256;
  EXPECT_EQ(RunBytes(16, 4 << 10).kernel, LLTypeTier(false, ncclBfloat16, 16));
  EXPECT_EQ(Reported(16, 4 << 10), 2u);
  comm().ddaRegionLL128.bytes = 2 * 2 * 69 * 8 * kSliceWire;
  EXPECT_EQ(RunBytes(8, 1 << 20).kernel, (LL128TwoShotPP<bf16, 8>()));
  comm().ddaRegionLL128.bytes -= 256;
  EXPECT_EQ(RunBytes(8, 1 << 20).kernel, LLTypeTier(true, ncclBfloat16, 8));
}

// With the AllReduce LL128 tier off (RCCL_DDA_LL128=0 or RCCL_DDA_LL128_THRESHOLD=0) no LL128 kernel runs: the LL128
// picks keep the rule's launch, one-shot and two-shot alike; the LL peer-parallel one-shot stays.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128TierOffKeepsTheRuleForTheLL128Picks) {
  ASSERT_EQ(RunBytes(32, 4 << 10).kernel, (LL128SplitSendPP<bf16, 0>()));
  ASSERT_EQ(RunBytes(8, 1 << 20).kernel, (LL128TwoShotPP<bf16, 8>()));
  g_rcclDdaLL128Threshold = [](const ncclComm*, ncclFunc_t) { return size_t{0}; };
  const DdaLaunch& spread = RunBytes(32, 4 << 10);
  EXPECT_EQ(spread.kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(spread.grid.x, 1u);
  EXPECT_EQ(Reported(32, 4 << 10), 1u);
  EXPECT_EQ(RunBytesInPlace(32, 4 << 10).kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(RunBytes(8, 1 << 20).kernel, LLTypeTier(true, ncclBfloat16, 8));
  EXPECT_EQ(RunBytes(16, 128 << 10).kernel, LLTypeTier(false, ncclBfloat16, 16));
  EXPECT_EQ(RunBytes(32, 1024).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
  // Only the AllReduce entry gates them.
  g_rcclDdaLL128Threshold = [](const ncclComm*, ncclFunc_t func) {
    return func == ncclFuncAllReduce ? size_t{0} : size_t{256} << 20;
  };
  EXPECT_EQ(RunBytes(32, 4 << 10).kernel, LLTypeTier(true, ncclBfloat16, 32));
}

// RCCL_DDA_LL_AR_PEER_PARALLEL=0 keeps the rule's launch where the LL peer-parallel one-shot would run, also at 2 KiB,
// where the LL128 one-shot would otherwise take the 32-rank spread; the LL128 picks past 2 KiB stay.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LLPeerParOffKeepsTheRuleForItsMessages) {
  params_["RCCL_DDA_LL_AR_PEER_PARALLEL"] = 0;
  const DdaLaunch& oneShot = RunBytes(32, 1024);
  EXPECT_EQ(oneShot.kernel, LLTypeTier(false, ncclBfloat16, 32));
  EXPECT_EQ(oneShot.grid.x, 1u);
  EXPECT_EQ(oneShot.block.x, 512u);
  EXPECT_EQ(Reported(32, 1024), 1u);
  EXPECT_EQ(RunBytesInPlace(32, 1024).kernel, (LLOneShotInPlace<bf16, 0>()));
  const DdaLaunch& spread = RunBytes(32, 2048);
  EXPECT_EQ(spread.kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(spread.grid.x, 1u);
  EXPECT_EQ(RunBytes(96, 512).kernel, LLTypeTier(false, ncclBfloat16, 96));
  EXPECT_EQ(RunBytes(16, 2048).kernel, LLTypeTier(false, ncclBfloat16, 16));
  EXPECT_EQ(RunBytes(32, 4 << 10).kernel, (LL128SplitSendPP<bf16, 0>()));
  EXPECT_EQ(RunBytes(8, 1 << 20).kernel, (LL128TwoShotPP<bf16, 8>()));
}

// RCCL_DDA_LL128_AR_PEER_PARALLEL=0 takes the LL128 picks back to the rule's launch; the LL peer-parallel one stays.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParOffKeepsTheRuleForTheLL128Picks) {
  params_["RCCL_DDA_LL128_AR_PEER_PARALLEL"] = 0;
  EXPECT_EQ(RunBytes(32, 4 << 10).kernel, LLTypeTier(true, ncclBfloat16, 32));
  EXPECT_EQ(RunBytes(8, 1 << 20).kernel, LLTypeTier(true, ncclBfloat16, 8));
  EXPECT_EQ(RunBytes(32, 1024).kernel, KernelPtr(&dda::common::ddaAllReduceFlatLLPeerPar<bf16>));
}

// The split send needs its whole grid resident, so it takes its columns only while team blocks plus columns fit
// ddaArLLPickMaxBlocks, the CUs within the epoch cells: 16 ranks at 4 KiB need 3 + 15 = 18 blocks.
TEST_F(DdaAllReduceFabricLLGfx1250Microtest, LL128PeerParSplitsOnlyWithinThePickBlocks) {
  for (const bool cuBound : {true, false}) {
    SCOPED_TRACE(cuBound ? "CUs" : "epoch cells");
    for (const unsigned most : {18u, 17u}) {
      comm().ddaFabricMaxBlocks = cuBound ? (int)most : DDA_FABRIC_MAXBLOCKS;
      comm().ddaLLEpochLen = cuBound ? DDA_FABRIC_MAXBLOCKS : (int)most;
      const DdaLaunch launch = RunBytes(16, 4 << 10);
      const bool split = most == 18;
      EXPECT_EQ(launch.kernel, split ? (LL128SplitSendPP<bf16, 0>()) : (LL128OneShotPP<bf16, 0>())) << most;
      EXPECT_EQ(launch.grid.x, split ? 18u : 3u) << most;
      EXPECT_EQ(Reported(16, 4 << 10), split ? 18u : 3u) << most;
    }
  }
}

}  // namespace
