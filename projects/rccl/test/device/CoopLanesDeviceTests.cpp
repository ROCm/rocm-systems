/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Device tests for ncclCoopLanes::thread_rank() and ncclCoopBcast(ncclCoopLanes) with lanes across the whole wave.

#include <cstdint>
#include <vector>

#include "DeviceTestBase.hpp"

#include "nccl_device.h"

namespace RcclUnitTesting {
namespace {

// Each mask uses lanes 32-63 of a wave64 wave. On wave32 only the low 32 bits apply.
constexpr uint64_t kMasks[] = {
  ~0ull,                  // whole wave
  0xFFFFFFFF00000000ull,  // upper half
  0x0000F0000000000Full,  // lanes 0-3 and 44-47
  0xAAAAAAAAAAAAAAAAull,  // odd lanes
  0x8000000000000001ull,  // lanes 0 and 63
  0x8000000000000000ull,  // lane 63 alone
};

struct Wide {
  uint32_t w[4];
};

__host__ __device__ Wide wideValue(int lane) {
  const uint32_t x = 0x9E3779B9u * uint32_t(lane + 1);
  return Wide{{x, ~x, x ^ 0x5A5A5A5Au, uint32_t(lane)}};
}

__host__ __device__ int intValue(int lane) {
  return 1000 + lane;
}

uint64_t laneMaskFor(uint64_t mask, int waveSize) {
  return waveSize == 64 ? mask : mask & 0xFFFFFFFFull;
}

int popcount64(uint64_t x) {
  return __builtin_popcountll(x);
}

// Lane holding rank `rank` of the lanes in `mask`.
int laneOfRank(uint64_t mask, int rank) {
  for (int lane = 0; lane < 64; ++lane) {
    if (((mask >> lane) & 1) && rank-- == 0) return lane;
  }
  return -1;
}

// Launched as one wave per block. Lanes outside the mask do not take part.
__global__ void kernelLanesRank(uint64_t mask, int* rank, int* size) {
  const int lane = threadIdx.x;
  ncclCoopLanes coop(mask);
  if ((coop.lmask >> lane) & 1) {
    rank[lane] = coop.thread_rank();
    size[lane] = coop.size();
  }
}

__global__ void kernelLanesBcast(uint64_t mask, int root, int* outInt, Wide* outWide) {
  const int lane = threadIdx.x;
  ncclCoopLanes coop(mask);
  if ((coop.lmask >> lane) & 1) {
    outInt[lane] = ncclCoopBcast(coop, intValue(lane), root);
    outWide[lane] = ncclCoopBcast(coop, wideValue(lane), root);
  }
}

class CoopLanesDeviceTest : public DeviceTestBase {
protected:
  void SetUp() override {
    DeviceTestBase::SetUp();
    ASSERT_EQ(hipDeviceGetAttribute(&waveSize_, hipDeviceAttributeWarpSize, 0), hipSuccess);
    ASSERT_TRUE(waveSize_ == 32 || waveSize_ == 64) << waveSize_;
  }
  int waveSize_ = 0;
};

TEST_F(CoopLanesDeviceTest, ThreadRankAndSize) {
  DeviceBuffer<int> rank(waveSize_);
  DeviceBuffer<int> size(waveSize_);
  for (const uint64_t rawMask : kMasks) {
    const uint64_t mask = laneMaskFor(rawMask, waveSize_);
    if (mask == 0) continue;
    SCOPED_TRACE(testing::Message() << "mask 0x" << std::hex << mask);
    ASSERT_NO_FATAL_FAILURE(rank.copyFrom(std::vector<int>(waveSize_, -1)));
    ASSERT_NO_FATAL_FAILURE(size.copyFrom(std::vector<int>(waveSize_, -1)));
    kernelLanesRank<<<1, waveSize_>>>(rawMask, rank.ptr, size.ptr);
    ASSERT_NO_FATAL_FAILURE(syncAndCheck());

    const std::vector<int> gotRank = rank.copyTo();
    const std::vector<int> gotSize = size.copyTo();
    for (int lane = 0; lane < waveSize_; ++lane) {
      const bool member = (mask >> lane) & 1;
      const int expectedRank = member ? popcount64(mask & ((1ull << lane) - 1)) : -1;
      const int expectedSize = member ? popcount64(mask) : -1;
      EXPECT_EQ(gotRank[lane], expectedRank) << "lane " << lane;
      EXPECT_EQ(gotSize[lane], expectedSize) << "lane " << lane;
    }
  }
}

TEST_F(CoopLanesDeviceTest, BcastFromEveryRoot) {
  DeviceBuffer<int> outInt(waveSize_);
  DeviceBuffer<Wide> outWide(waveSize_);
  for (const uint64_t rawMask : kMasks) {
    const uint64_t mask = laneMaskFor(rawMask, waveSize_);
    if (mask == 0) continue;
    for (int root = 0; root < popcount64(mask); ++root) {
      SCOPED_TRACE(testing::Message() << "mask 0x" << std::hex << mask << std::dec << ", root " << root);
      ASSERT_NO_FATAL_FAILURE(outInt.copyFrom(std::vector<int>(waveSize_, -1)));
      ASSERT_NO_FATAL_FAILURE(outWide.zero());
      kernelLanesBcast<<<1, waveSize_>>>(rawMask, root, outInt.ptr, outWide.ptr);
      ASSERT_NO_FATAL_FAILURE(syncAndCheck());

      const int rootLane = laneOfRank(mask, root);
      const std::vector<int> gotInt = outInt.copyTo();
      const std::vector<Wide> gotWide = outWide.copyTo();
      const Wide expectedWide = wideValue(rootLane);
      for (int lane = 0; lane < waveSize_; ++lane) {
        if (!((mask >> lane) & 1)) {
          EXPECT_EQ(gotInt[lane], -1) << "lane " << lane;
          continue;
        }
        EXPECT_EQ(gotInt[lane], intValue(rootLane)) << "lane " << lane;
        for (int i = 0; i < 4; ++i) {
          EXPECT_EQ(gotWide[lane].w[i], expectedWide.w[i]) << "lane " << lane << ", word " << i;
        }
      }
    }
  }
}

}  // namespace
}  // namespace RcclUnitTesting
