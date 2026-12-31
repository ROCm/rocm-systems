/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the sizing helpers in src/include/coll_sizes.h, shared by the enqueue path, the host
// cost model and the device primitives, plus ncclCollTrafficPerChannel from src/channel.cc.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "channel.h"
#include "coll_sizes.h"

namespace {

constexpr ncclFunc_t kSizedFuncs[] = {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncAlltoAll, ncclFuncReduceScatter,
                                      ncclFuncBroadcast, ncclFuncGather,    ncclFuncScatter,  ncclFuncReduce};

// The expression every call site used before the helper existed (device ring/tree primitives, collectives.h).
int64_t LegacySliceSize(int64_t nelem, int slicesPerChunk, int64_t nominalSliceSize) {
  return std::max<int64_t>(((nelem + 16 * slicesPerChunk - 1) / (16 * slicesPerChunk)) * 16, nominalSliceSize / 32);
}

TEST(CollSizesMicrotest, DefaultSteps_ArePinnedPerCollective) {
  // Written out rather than through the *_STEPS macros, so a changed constant fails here.
  static_assert(NCCL_STEPS == 8, "the expected values below assume 8 steps per buffer");
  for (ncclFunc_t f : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter}) {
    EXPECT_EQ(4, ncclDefaultChunkStep(f)) << f;
    EXPECT_EQ(2, ncclDefaultSliceStep(f)) << f;
  }
  for (ncclFunc_t f : {ncclFuncAlltoAll, ncclFuncBroadcast, ncclFuncGather, ncclFuncScatter, ncclFuncReduce}) {
    EXPECT_EQ(1, ncclDefaultChunkStep(f)) << f;
    EXPECT_EQ(1, ncclDefaultSliceStep(f)) << f;
  }
}

TEST(CollSizesMicrotest, DefaultSteps_ChunkIsAWholeNumberOfSlicesWithinTheMaximum) {
  for (ncclFunc_t f : kSizedFuncs) {
    int chunk = ncclDefaultChunkStep(f), slice = ncclDefaultSliceStep(f);
    EXPECT_GT(slice, 0) << f;
    EXPECT_EQ(0, chunk % slice) << f;
    EXPECT_LE(chunk / slice, NCCL_MAX_SLICE_PER_CHUNK) << f;
  }
}

TEST(CollSizesMicrotest, DefaultSteps_UnlistedCollectivesGetOneStep) {
  EXPECT_EQ(1, ncclDefaultChunkStep(ncclFuncSend));
  EXPECT_EQ(1, ncclDefaultSliceStep(ncclFuncSend));
}

TEST(CollSizesMicrotest, StepsPerProtocol_OnlyRingSimpleKeepsTheRequestedSteps) {
  for (int proto : {NCCL_PROTO_SIMPLE, NCCL_PROTO_LL, NCCL_PROTO_LL128}) {
    for (int algo : {NCCL_ALGO_TREE, NCCL_ALGO_RING, NCCL_ALGO_PAT}) {
      bool keep = proto == NCCL_PROTO_SIMPLE && algo == NCCL_ALGO_RING;
      EXPECT_EQ(keep ? 4 : 1, ncclGetChunkSteps(proto, algo, 4)) << proto << "/" << algo;
      EXPECT_EQ(keep ? 2 : 1, ncclGetSliceSteps(proto, algo, 2)) << proto << "/" << algo;
    }
  }
}

TEST(CollSizesMicrotest, SizePerChannel_RoundsUpAndIsZeroWithoutChannels) {
  EXPECT_EQ(size_t(25), ncclSizePerChannel(100, 4));
  EXPECT_EQ(size_t(26), ncclSizePerChannel(101, 4));
  EXPECT_EQ(size_t(1), ncclSizePerChannel(1, 64));
  EXPECT_EQ(size_t(0), ncclSizePerChannel(0, 8));
  EXPECT_EQ(size_t(0), ncclSizePerChannel(1 << 20, 0));
  EXPECT_EQ(size_t(0), ncclSizePerChannel(1 << 20, -1));
}

TEST(CollSizesMicrotest, ChunkSize_SimpleIsStepSizeTimesSteps) {
  EXPECT_EQ(size_t(512 * 1024) * 4, ncclGetChunkSize(NCCL_PROTO_SIMPLE, 512 * 1024, 4));
  EXPECT_EQ(size_t(512 * 1024), ncclGetChunkSize(NCCL_PROTO_SIMPLE, 512 * 1024, 1));
}

TEST(CollSizesMicrotest, ChunkSize_LLHalvesAndLL128KeepsOnlyTheDataElements) {
  EXPECT_EQ(size_t(256 * 1024), ncclGetChunkSize(NCCL_PROTO_LL, 512 * 1024, 1));
  // Host code sees 64-byte LL128 lines: 512 KiB is 8192 lines carrying 56 data bytes each.
  // Enqueue uses comm->ll128LineElems/ll128DataElems, but pipeline_model.h calls this helper: pin the host value.
  EXPECT_EQ(size_t(458752), ncclGetChunkSize(NCCL_PROTO_LL128, 256 * 1024, 2));
}

TEST(CollSizesMicrotest, NominalSliceSize_IsChunkOverChunkStepsTimesSliceSteps) {
  EXPECT_EQ(size_t(1 << 20), ncclNominalSliceSize(4 << 20, 4, 1));
  EXPECT_EQ(size_t(2 << 20), ncclNominalSliceSize(4 << 20, 4, 2));
  EXPECT_EQ(size_t(4 << 20), ncclNominalSliceSize(4 << 20, 1, 1));
  EXPECT_EQ(size_t(0), ncclNominalSliceSize(4 << 20, 0, 1));
  EXPECT_EQ(size_t(0), ncclNominalSliceSize(4 << 20, -1, 1));
}

TEST(CollSizesMicrotest, SimpleSliceSize_SmallChunksFallToTheMinimum) {
  // 1 << 20 elements nominal: the floor is 1 << 15; four elements per slice would otherwise round to 16.
  EXPECT_EQ(1 << 15, ncclSimpleSliceSize<int>(4, 2, 1 << 20));
  EXPECT_EQ(int64_t(1) << 15, ncclSimpleSliceSize<int64_t>(0, 2, int64_t(1) << 20));
}

TEST(CollSizesMicrotest, SimpleSliceSize_LargeChunksAlignToSixteenElementsPerSlice) {
  // 1000 elements over 2 slices: ceil(1000 / 32) * 16 = 512.
  EXPECT_EQ(512, ncclSimpleSliceSize<int>(1000, 2, 1024));
  EXPECT_EQ(16, ncclSimpleSliceSize<int>(1, 1, 16));
  EXPECT_EQ(0, ncclSimpleSliceSize<int>(0, 1, 16));
}

TEST(CollSizesMicrotest, SimpleSliceSize_EqualsTheExpressionTheCallSitesUsedBefore) {
  for (int spc : {1, 2}) {
    for (int64_t nominal : {int64_t(0), int64_t(32), int64_t(1) << 10, int64_t(1) << 18, int64_t(1) << 22}) {
      for (int64_t n : {0, 1, 15, 16, 17, 31, 32, 33, 1000, 4096, 100000, 1 << 24}) {
        EXPECT_EQ(LegacySliceSize(n, spc, nominal), ncclSimpleSliceSize<int64_t>(n, spc, nominal))
          << "nelem=" << n << " slicesPerChunk=" << spc << " nominal=" << nominal;
        EXPECT_EQ(LegacySliceSize(n, spc, nominal), ncclSimpleSliceSize<int>(int(n), spc, int(nominal)))
          << "nelem=" << n << " slicesPerChunk=" << spc << " nominal=" << nominal;
      }
    }
  }
}

TEST(CollSizesMicrotest, ElementAlignedDivUp_RoundsEachShareUpToTheAlignment) {
  // 100 floats over 8 ranks: 13 each, aligned to 16-byte (4-element) units -> 16.
  EXPECT_EQ(size_t(16), ncclElementAlignedDivUp<size_t>(100, 8, 4, 16));
  // Already aligned: nothing added.
  EXPECT_EQ(size_t(16), ncclElementAlignedDivUp<size_t>(128, 8, 4, 16));
  // Bytes-sized elements: 17 elements over 4 ranks is 5, aligned to 16 -> 16.
  EXPECT_EQ(size_t(16), ncclElementAlignedDivUp<size_t>(17, 4, 1, 16));
  // 25 each: the unit is 4 elements (16 bytes of floats), not 16 elements -> 28, not 32.
  EXPECT_EQ(size_t(28), ncclElementAlignedDivUp<size_t>(100, 4, 4, 16));
  EXPECT_EQ(size_t(0), ncclElementAlignedDivUp<size_t>(0, 4, 4, 16));
}

TEST(CollSizesMicrotest, MinTrafficPerChannel_IsRcclsSixteenKiloBytes) {
  // RCCL keeps its own 16 KiB floor where upstream uses 32 KiB; the channel-cell size derives from it.
  EXPECT_EQ(size_t(16 << 10), ncclMinTrafficPerChannel);
  EXPECT_EQ(size_t(16 << 10), ncclComputeCollChannelLayout(1, 1, 1, 16 << 10, 0, 0, 1).elementsPerCell);
}

TEST(CollSizesMicrotest, CollTrafficPerChannel_RoundsTheShareUpToSixteenBytes) {
  EXPECT_EQ(size_t(256), ncclCollTrafficPerChannel(1000, 4));
  EXPECT_EQ(size_t(16), ncclCollTrafficPerChannel(1, 1));
  EXPECT_EQ(size_t(1 << 20), ncclCollTrafficPerChannel(size_t(32) << 20, 32));
  EXPECT_EQ(size_t(0), ncclCollTrafficPerChannel(0, 4));
}

TEST(CollSizesMicrotest, CollTrafficPerChannel_IsZeroWithoutChannels) {
  EXPECT_EQ(size_t(0), ncclCollTrafficPerChannel(1 << 20, 0));
  EXPECT_EQ(size_t(0), ncclCollTrafficPerChannel(1 << 20, -3));
}

TEST(CollSizesMicrotest, CollTrafficPerChannel_RoundsTheTruncatedShareUpToSixteenBytes) {
  for (size_t bytes : {size_t(1), size_t(15), size_t(4097), size_t(1) << 22, (size_t(1) << 30) + 7}) {
    for (int ch : {1, 2, 3, 7, 32, 64}) {
      size_t per = ncclCollTrafficPerChannel(bytes, ch);
      EXPECT_EQ(size_t(0), per % 16) << bytes << "/" << ch;
      EXPECT_GE(per, bytes / ch) << bytes << "/" << ch;
      EXPECT_LT(per, bytes / ch + 16) << bytes << "/" << ch;
    }
  }
}

}  // namespace
