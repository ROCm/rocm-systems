/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/algorithms/dda/all_gather/dda_all_gather_fabric_hier.cu: the topology check, the
// window and chunk sizing, the grid, eligibility (off unless RCCL_DDA_AG_HIER=1) and the launch.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include "../common/DdaFabricTestHelpers.hpp"
#include "algorithms/dda/DdaCollSeams.h"

#include "fakes/param_redirect.h"

#include DDA_ALL_GATHER_FABRIC_HIER_CC_PATH

#undef hipExtLaunchKernelGGL

namespace {

using dda::common::FabricGpuBarrier;
using nccl_dda_detail::DdaFabricBarrierState;
using RcclUnitTesting::DdaFabricMockComm;

void* const kSendbuff = reinterpret_cast<void*>(0x1000);
void* const kRecvbuff = reinterpret_cast<void*>(0x2000);
const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
constexpr size_t kLine = 16;  // The kernel moves 16-byte lines.
constexpr size_t kMiB = size_t{1} << 20;
constexpr int kNRanks = 8;  // Four devices of two partitions each.

class DdaAllGatherFabricHierMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipGetLastError = [] { return hipSuccess; };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
    comm().ddaFabricBarrierState = barrier_;
    comm().nRanks = kNRanks;
    comm().rank = 3;
    comm().ddaHierScaleIn = 2;
    comm().addonStopEvent = kStopEvent;
    params_["RCCL_DDA_AG_HIER"] = 1;
  }

  void TearDown() override {
    ResetDdaCollSeams();
    ResetHipFakes();
    ResetNcclFakes();
  }

  ncclComm& comm() { return mock_.comm; }

  bool Eligible(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaFabricHierEligible(mock_.get(), kSendbuff, kRecvbuff, sendcount, datatype);
  }

  ncclResult_t Run(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    return ncclAllGatherDdaFabricHier(kSendbuff, kRecvbuff, sendcount, datatype, mock_.get(), kStream);
  }

  const DdaLaunch& RunOne(size_t sendcount, ncclDataType_t datatype = ncclFloat32) {
    g_ddaLaunches.clear();
    comm().addonStopEvent = kStopEvent;  // Each launch takes it.
    EXPECT_EQ(Run(sendcount, datatype), ncclSuccess);
    EXPECT_EQ(g_ddaLaunches.size(), 1u);
    return g_ddaLaunches.at(0);
  }

  // fp32 count whose per-rank chunk is `lines` 16-byte lines.
  static size_t CountOfLines(size_t lines) { return lines * kLine / sizeof(float); }

  DdaFabricMockComm mock_;
  DdaFabricBarrierState* const barrier_ = SharedBarrierState<DdaFabricBarrierState>(0x5a);
  std::map<std::string, int64_t> params_;
};

// ---------------------------------------------------------------------------
// Off unless RCCL_DDA_AG_HIER=1
// ---------------------------------------------------------------------------

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_NotTakenByDefault) {
  params_.erase("RCCL_DDA_AG_HIER");
  EXPECT_FALSE(Eligible(4));
  EXPECT_FALSE(Eligible(8, ncclFloat16));
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_NotTakenWhenZero) {
  params_["RCCL_DDA_AG_HIER"] = 0;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_TakenWhenOne) {
  params_["RCCL_DDA_AG_HIER"] = 1;
  EXPECT_TRUE(Eligible(4));
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
}

// ---------------------------------------------------------------------------
// ddaAllGatherFabricHierTopologyOk
// ---------------------------------------------------------------------------

// Two or more devices of 2 to kDdaAgHierMaxScaleIn consecutive ranks each.
TEST_F(DdaAllGatherFabricHierMicrotest, TopologyOk_TwoOrMoreDevicesOfTwoToMaxScaleInRanks) {
  constexpr int kMaxScaleIn = dda::common::kDdaAgHierMaxScaleIn;
  const struct {
    int scaleIn;
    int nRanks;
    bool ok;
  } cases[] = {
      {0, 8, false},                          // ranks not grouped by device (SPX)
      {1, 8, false},                          // one rank a device
      {2, 2, false},                          // a single device
      {2, 4, true},                           // two devices
      {2, 8, true},                           // four devices
      {3, 8, false},                          // not a whole number of devices
      {3, 6, true},                           // two devices of three
      {kMaxScaleIn, 2 * kMaxScaleIn, true},   // the widest device
      {kMaxScaleIn, kMaxScaleIn, false},      // a single device of the widest size
      {kMaxScaleIn + 1, 2 * (kMaxScaleIn + 1), false},  // wider than the kernel handles
      {-2, 8, false},
  };
  for (const auto& c : cases) {
    comm().ddaHierScaleIn = c.scaleIn;
    comm().nRanks = c.nRanks;
    EXPECT_EQ(ddaAllGatherFabricHierTopologyOk(mock_.get()), c.ok)
        << "scaleIn " << c.scaleIn << " nRanks " << c.nRanks;
  }
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_TopologyMustBeSupported) {
  comm().ddaHierScaleIn = 0;
  EXPECT_FALSE(Eligible(4));
  comm().ddaHierScaleIn = 2;
  comm().nRanks = 2;  // one device
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 4;
  EXPECT_TRUE(Eligible(4));
}

// ---------------------------------------------------------------------------
// ddaAllGatherFabricHierWindowLines
// ---------------------------------------------------------------------------

// A chunk that fits one slot per rank of the scratch is one round of the whole chunk.
TEST_F(DdaAllGatherFabricHierMicrotest, WindowLines_OneRoundWhenEveryRanksChunkFitsTheScratch) {
  comm().ddaScratchBytes = kNRanks * 8 * kLine;  // 8 lines a rank
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 1 * kLine), 1u);
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 7 * kLine), 7u);
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 8 * kLine), 8u);
}

// One line past that, the chunk runs in rounds of half the scratch: 4 lines a rank.
TEST_F(DdaAllGatherFabricHierMicrotest, WindowLines_RoundsOfHalfTheScratchOnceTheChunkOutgrowsIt) {
  comm().ddaScratchBytes = kNRanks * 8 * kLine;
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 9 * kLine), 4u);
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 1000 * kLine), 4u);
}

// A scratch that does not divide evenly rounds down.
TEST_F(DdaAllGatherFabricHierMicrotest, WindowLines_RoundsDownWithTheScratchRemainder) {
  comm().ddaScratchBytes = kNRanks * 8 * kLine + 5 * kLine;  // 69 lines: 8 a rank for one round, 4 for rounds
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 8 * kLine), 8u);
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 9 * kLine), 4u);
}

// Rounds need a line per rank in each half.
TEST_F(DdaAllGatherFabricHierMicrotest, WindowLines_ZeroWhenAHalfHoldsNoLinePerRank) {
  comm().ddaScratchBytes = 2 * kNRanks * kLine;
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 2 * kLine), 2u);  // one round
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 3 * kLine), 1u);  // rounds of one line
  comm().ddaScratchBytes = 2 * kNRanks * kLine - kLine;
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 1 * kLine), 1u);  // one round of one line
  EXPECT_EQ(ddaAllGatherFabricHierWindowLines(mock_.get(), 2 * kLine), 0u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_ScratchWithoutALinePerRankPerHalfRejects) {
  comm().ddaScratchBytes = 2 * kNRanks * kLine;
  EXPECT_TRUE(Eligible(CountOfLines(2)));
  EXPECT_TRUE(Eligible(CountOfLines(1024)));  // 1024 rounds of one line
  comm().ddaScratchBytes = 2 * kNRanks * kLine - kLine;
  EXPECT_TRUE(Eligible(CountOfLines(1)));
  EXPECT_FALSE(Eligible(CountOfLines(2)));
}

// ---------------------------------------------------------------------------
// ddaAllGatherFabricHierChunkLines
// ---------------------------------------------------------------------------

TEST_F(DdaAllGatherFabricHierMicrotest, ChunkLines_DefaultIs32KiB) {
  EXPECT_EQ(ddaAllGatherFabricHierChunkLines(), 2048u);
  params_["RCCL_DDA_AG_HIER_CHUNK_BYTES"] = 0;
  EXPECT_EQ(ddaAllGatherFabricHierChunkLines(), 2048u);
  params_["RCCL_DDA_AG_HIER_CHUNK_BYTES"] = -16;
  EXPECT_EQ(ddaAllGatherFabricHierChunkLines(), 2048u);
}

// Rounded down to 16 bytes, and at least one line.
TEST_F(DdaAllGatherFabricHierMicrotest, ChunkLines_OverrideRoundsDownToLinesWithAMinimumOfOne) {
  const std::pair<int64_t, size_t> cases[] = {{4096, 256}, {1000, 62}, {32, 2}, {31, 1}, {16, 1}, {8, 1}, {1, 1}};
  for (const auto& [bytes, lines] : cases) {
    params_["RCCL_DDA_AG_HIER_CHUNK_BYTES"] = bytes;
    EXPECT_EQ(ddaAllGatherFabricHierChunkLines(), lines) << "bytes " << bytes;
  }
}

// ---------------------------------------------------------------------------
// ddaAllGatherFabricHierGeom
// ---------------------------------------------------------------------------

// 72 blocks while the total (per-rank bytes times nRanks) is up to 32 MiB, 96 above.
TEST_F(DdaAllGatherFabricHierMicrotest, Geom_DefaultBlocksFollowTheTotalMessageSize) {
  comm().ddaFabricMaxBlocks = 256;
  const size_t perRank32MiBTotal = 32 * kMiB / kNRanks;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), perRank32MiBTotal).first.x, 72u);
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), perRank32MiBTotal + kLine).first.x, 96u);
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 96u);
  comm().nRanks = 32;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 32 * kMiB / 32).first.x, 72u);
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 96u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Geom_BlockIs256ThreadsAndGridIsOneDimensional) {
  comm().ddaFabricMaxBlocks = 256;
  const auto geom = ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB);
  EXPECT_EQ(geom.first.y, 1u);
  EXPECT_EQ(geom.first.z, 1u);
  EXPECT_EQ(geom.second.x, 256u);
}

// No block without a full row of 256 lines.
TEST_F(DdaAllGatherFabricHierMicrotest, Geom_NoBlockWithoutAFullRowOfLines) {
  comm().ddaFabricMaxBlocks = 256;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 10 * 256 * kLine).first.x, 10u);
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 10 * 256 * kLine + 255 * kLine).first.x, 10u);
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 1 * kLine).first.x, 1u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Geom_AtMostTheInitBlockCap) {
  comm().ddaFabricMaxBlocks = 48;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 48u);
  comm().ddaFabricMaxBlocks = 0;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 1u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Geom_BlocksOverrideReplacesTheDefaultButNotTheCaps) {
  comm().ddaFabricMaxBlocks = 256;
  params_["RCCL_DDA_AG_HIER_BLOCKS"] = 24;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 24u);
  params_["RCCL_DDA_AG_HIER_BLOCKS"] = 1000;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 256u);
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 5 * 256 * kLine).first.x, 5u);
  params_["RCCL_DDA_AG_HIER_BLOCKS"] = 0;
  EXPECT_EQ(ddaAllGatherFabricHierGeom(mock_.get(), 64 * kMiB).first.x, 96u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Blocks_IsTheGridOfTheSizedChunk) {
  comm().ddaFabricMaxBlocks = 256;
  EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock_.get(), 64 * kMiB / sizeof(float), ncclFloat32), 96u);
  EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock_.get(), 4 * kMiB / sizeof(float), ncclFloat32), 72u);
  // Sized on bytes, not elements.
  EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock_.get(), 10 * 256 * kLine / sizeof(uint16_t), ncclFloat16), 10u);
}

// ---------------------------------------------------------------------------
// ncclAllGatherDdaFabricHierEligible
// ---------------------------------------------------------------------------

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_NeedsCommAndBootstrap) {
  EXPECT_FALSE(ncclAllGatherDdaFabricHierEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32));
  comm().bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_EachMissingFabricResourceRejects) {
  for (int missing = 0; missing < 4; ++missing) {
    mock_.setFabricResourcesPresent(true);
    comm().ddaFabricMemHandler = missing == 0 ? nullptr : comm().ddaFabricMemHandler;
    comm().ddaFabricBarrierState = missing == 1 ? nullptr : barrier_;
    comm().ddaScratch = missing == 2 ? nullptr : comm().ddaScratch;
    comm().ddaPeerPtrsDev = missing == 3 ? nullptr : comm().ddaPeerPtrsDev;
    EXPECT_FALSE(Eligible(4)) << "missing resource " << missing;
  }
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_ZeroCountRejects) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_RanksUpToMaxDdaRanks) {
  comm().ddaHierScaleIn = 2;
  comm().nRanks = 144;
  EXPECT_TRUE(Eligible(4));
  comm().nRanks = 146;
  EXPECT_FALSE(Eligible(4));
  comm().nRanks = 1;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_OnlyDatatypesTheDdaGateAdmits) {
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
  for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
    EXPECT_FALSE(Eligible(16, datatype)) << "datatype " << datatype;
  }
  EXPECT_TRUE(Eligible(16, ncclFloat8e4m3));
  g_rcclDdaDatatypeSupported = [](const ncclComm*, ncclDataType_t datatype) { return datatype == ncclFloat8e5m2; };
  EXPECT_FALSE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(16, ncclFloat8e5m2));
}

// The kernel moves 16-byte lines.
TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_PerRankBytesMustBeAMultipleOf16) {
  EXPECT_FALSE(Eligible(3));
  EXPECT_FALSE(Eligible(12, ncclFloat16));
  EXPECT_TRUE(Eligible(4));
  EXPECT_TRUE(Eligible(16, ncclBfloat16));
}

// Alignment differs between ranks and every rank has to take the same path, so it never decides eligibility.
TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_IgnoresUserBufferAlignment) {
  void* const unaligned = reinterpret_cast<void*>(0x1008);
  EXPECT_TRUE(ncclAllGatherDdaFabricHierEligible(mock_.get(), unaligned, kRecvbuff, 4, ncclFloat32));
  EXPECT_TRUE(ncclAllGatherDdaFabricHierEligible(mock_.get(), kSendbuff, unaligned, 4, ncclFloat32));
  EXPECT_TRUE(ncclAllGatherDdaFabricHierEligible(mock_.get(), unaligned, unaligned, 4, ncclFloat32));
}

// In place, sendbuff is this rank's slot of recvbuff.
TEST_F(DdaAllGatherFabricHierMicrotest, Eligible_InPlace) {
  char* recv = static_cast<char*>(kRecvbuff);
  EXPECT_TRUE(ncclAllGatherDdaFabricHierEligible(mock_.get(), recv + comm().rank * 16, recv, 4, ncclFloat32));
}

// ---------------------------------------------------------------------------
// ncclAllGatherDdaFabricHier
// ---------------------------------------------------------------------------

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_UnsupportedDatatypeReturnsInvalidArgument) {
  for (ncclDataType_t datatype : {ncclInt8, ncclInt32, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(Run(16, datatype), ncclInvalidArgument) << "datatype " << datatype;
  }
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_MissingResourcesOrTopologyReturnInvalidUsage) {
  comm().ddaHierScaleIn = 0;
  EXPECT_EQ(Run(4), ncclInvalidUsage);
  comm().ddaHierScaleIn = 2;
  comm().ddaFabricBarrierState = nullptr;
  EXPECT_EQ(Run(4), ncclInvalidUsage);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_ScratchWithoutALinePerRankPerHalfReturnsInvalidArgument) {
  comm().ddaScratchBytes = 2 * kNRanks * kLine - kLine;
  EXPECT_EQ(Run(CountOfLines(2)), ncclInvalidArgument);
  EXPECT_TRUE(g_ddaLaunches.empty());
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_PassesBuffersGeometryWindowAndBarrier) {
  // 1024 B a rank is 64 lines. The 1024 B scratch holds 8 lines a rank, so it runs in rounds of 4 lines a rank.
  comm().ddaScratchBytes = 1024;
  comm().ddaFabricMaxBlocks = 256;
  const DdaLaunch& launch = RunOne(1024 / sizeof(float));
  EXPECT_EQ(launch.kernel, KernelPtr(&dda::common::ddaAllGatherFabricHier<int8_t, true>));
  EXPECT_EQ(launch.stream, kStream);
  EXPECT_EQ(launch.startEvent, nullptr);
  EXPECT_EQ(launch.stopEvent, kStopEvent);
  EXPECT_EQ(comm().addonStopEvent, nullptr);
  EXPECT_EQ(launch.sharedMemBytes, 0u);
  EXPECT_EQ(launch.flags, 0u);
  EXPECT_EQ(launch.grid.x, 1u);  // 64 lines are less than a row of 256
  EXPECT_EQ(launch.block.x, 256u);
  ASSERT_EQ(launch.args.size(), 10u);
  EXPECT_EQ(launch.Arg<int8_t**>(0), reinterpret_cast<int8_t**>(comm().ddaPeerPtrsDev));
  EXPECT_EQ(launch.Arg<int8_t*>(1), kRecvbuff);
  EXPECT_EQ(launch.Arg<const int8_t*>(2), kSendbuff);
  EXPECT_EQ(launch.Arg<size_t>(3), 1024u);
  EXPECT_EQ(launch.Arg<int>(4), 3);
  EXPECT_EQ(launch.Arg<int>(5), kNRanks);
  EXPECT_EQ(launch.Arg<int>(6), 2);
  EXPECT_EQ(launch.Arg<size_t>(7), 2048u);  // default chunk: 32 KiB of lines
  EXPECT_EQ(launch.Arg<size_t>(8), 4u);  // window lines
  EXPECT_TRUE(SameBarrier(launch.Arg<FabricGpuBarrier>(9), barrier_->barrierHost));
}

// A rank with an unaligned user buffer runs the any-address instance of the same kernel and wire.
TEST_F(DdaAllGatherFabricHierMicrotest, Launch_UnalignedUserBufferPicksTheAnyAddressKernel) {
  void* const unaligned = reinterpret_cast<void*>(0x1008);
  for (const auto& [send, recv] : {std::pair<const void*, void*>{unaligned, kRecvbuff},
                                   std::pair<const void*, void*>{kSendbuff, unaligned}}) {
    g_ddaLaunches.clear();
    comm().addonStopEvent = kStopEvent;
    ASSERT_EQ(ncclAllGatherDdaFabricHier(send, recv, 4, ncclFloat32, mock_.get(), kStream), ncclSuccess);
    ASSERT_EQ(g_ddaLaunches.size(), 1u);
    const DdaLaunch& launch = g_ddaLaunches.at(0);
    EXPECT_EQ(launch.kernel, KernelPtr(&dda::common::ddaAllGatherFabricHier<int8_t, false>));
    EXPECT_EQ(launch.args.size(), 10u);
  }
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_OneRoundWindowIsTheWholeChunk) {
  const DdaLaunch& launch = RunOne(CountOfLines(64));
  EXPECT_EQ(launch.Arg<size_t>(3), 64 * kLine);
  EXPECT_EQ(launch.Arg<size_t>(8), 64u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_ChunkBytesOverrideReachesTheKernel) {
  params_["RCCL_DDA_AG_HIER_CHUNK_BYTES"] = 1000;
  EXPECT_EQ(RunOne(CountOfLines(64)).Arg<size_t>(7), 62u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_BlocksOverrideSizesTheGrid) {
  comm().ddaFabricMaxBlocks = 256;
  params_["RCCL_DDA_AG_HIER_BLOCKS"] = 7;
  const DdaLaunch& launch = RunOne(CountOfLines(64 * 256));
  EXPECT_EQ(launch.grid.x, 7u);
  EXPECT_EQ(ncclAllGatherDdaFabricHierBlocks(mock_.get(), CountOfLines(64 * 256), ncclFloat32), 7u);
}

TEST_F(DdaAllGatherFabricHierMicrotest, Launch_SixteenBitTypesAreSizedOnBytes) {
  EXPECT_EQ(RunOne(32, ncclBfloat16).Arg<size_t>(3), 64u);
}

}  // namespace
