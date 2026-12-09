/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host unit tests for the GIN tile geometry in
// projects/rccl/src/include/nccl_device/gin/gin_tile.h, compiled as plain host
// C++ (GIN_TILE_HOST_ONLY). The same functions drive ncclGin::putTile/getTile
// on device: the generic per-run fallback (ncclGinTileRunAt) and the Anvil SDMA
// sub-window packets (ncclGinTileSubWinAt).
//
// Core invariant, checked by brute force for every case: the runs, and the
// sub-window boxes, cover exactly the (dst byte, src byte) pairs of the tile.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#define GIN_TILE_HOST_ONLY 1
#include "nccl_device/gin/gin_tile.h"

namespace {

struct Case {
  int ndim;
  size_t ext[4];
  size_t dstStrides[4];
  size_t srcStrides[4];
  size_t elemSize;
};

using BytePairs = std::vector<std::pair<size_t, size_t>>;

BytePairs referencePairs(const Case& c) {
  BytePairs out;
  size_t total = 1;
  for (int i = 0; i < c.ndim; ++i) total *= c.ext[i];
  for (size_t e = 0; e < total; ++e) {
    size_t rem = e, d = 0, s = 0;
    for (int k = c.ndim - 1; k >= 0; --k) {
      const size_t idx = rem % c.ext[k];
      rem /= c.ext[k];
      d += idx * c.dstStrides[k] * c.elemSize;
      s += idx * c.srcStrides[k] * c.elemSize;
    }
    for (size_t b = 0; b < c.elemSize; ++b) out.emplace_back(d + b, s + b);
  }
  std::sort(out.begin(), out.end());
  return out;
}

BytePairs runPairs(const ncclGinTileDesc& d) {
  BytePairs out;
  for (size_t r = 0; r < ncclGinTileNumRuns(d); ++r) {
    size_t dOff, sOff;
    ncclGinTileRunAt(d, r, &dOff, &sOff);
    for (size_t b = 0; b < d.unitBytes; ++b) out.emplace_back(dOff + b, sOff + b);
  }
  std::sort(out.begin(), out.end());
  return out;
}

BytePairs subWinPairs(const ncclGinTileSubWinPlan& p, size_t maxBoxBytes) {
  BytePairs out;
  for (size_t i = 0; i < p.count; ++i) {
    const ncclGinTileSubWin w = ncclGinTileSubWinAt(p, i);
    EXPECT_LE(size_t(w.rectX) * w.rectY * w.rectZ, maxBoxBytes) << "box " << i;
    EXPECT_GE(w.rectY, 1u);
    EXPECT_GE(w.rectZ, 1u);
    for (size_t z = 0; z < w.rectZ; ++z)
      for (size_t y = 0; y < w.rectY; ++y)
        for (size_t x = 0; x < w.rectX; ++x)
          out.emplace_back(w.dstOff + z * w.dstSlicePitch + y * w.dstPitch + x,
                           w.srcOff + z * w.srcSlicePitch + y * w.srcPitch + x);
  }
  std::sort(out.begin(), out.end());
  return out;
}

ncclGinTileDesc make(const Case& c) {
  ncclGinTileDesc d;
  EXPECT_TRUE(ncclGinTileMake(&d, c.dstStrides, c.srcStrides, c.ext, c.ndim, c.elemSize));
  return d;
}

const Case kCases[] = {
    {2, {4, 8}, {16, 1}, {8, 1}, 4},                       // row-major sub-block
    {2, {4, 8}, {8, 1}, {8, 1}, 4},                        // fully packed
    {2, {5, 3}, {1, 7}, {1, 5}, 2},                        // column slice (strided innermost)
    {3, {3, 4, 5}, {40, 10, 1}, {20, 5, 1}, 1},            // outer dims merge
    {4, {2, 3, 4, 5}, {200, 50, 10, 1}, {60, 20, 5, 1}, 1},
    {4, {2, 1, 4, 5}, {200, 50, 10, 2}, {60, 20, 5, 1}, 4},
    {1, {7}, {3}, {1}, 8},
    {3, {2, 3, 4}, {12, 4, 1}, {12, 4, 1}, 1},
    {4, {2, 2, 2, 4}, {32, 16, 8, 1}, {16, 8, 4, 1}, 1},
};

TEST(GinTileDesc, RunsCoverExactlyTheTile) {
  for (const Case& c : kCases) {
    SCOPED_TRACE(::testing::Message() << "ndim=" << c.ndim << " ext0=" << c.ext[0]);
    const ncclGinTileDesc d = make(c);
    EXPECT_EQ(runPairs(d), referencePairs(c));
  }
}

TEST(GinTileDesc, SubWindowsCoverExactlyTheTile) {
  for (const size_t cap : {size_t(30), size_t(64), size_t(1) << 20}) {
    for (const Case& c : kCases) {
      SCOPED_TRACE(::testing::Message() << "cap=" << cap << " ndim=" << c.ndim << " ext0=" << c.ext[0]);
      const ncclGinTileDesc d = make(c);
      ncclGinTileSubWinPlan p;
      if (!ncclGinTileSubWinPlanMake(&p, d, cap)) {
        // Only contiguous tiles, or runs larger than the box cap, are rejected.
        EXPECT_TRUE(ncclGinTileIsContiguous(d) || d.unitBytes > cap);
        continue;
      }
      EXPECT_EQ(subWinPairs(p, cap), referencePairs(c));
    }
  }
}

TEST(GinTileDesc, Normalization) {
  {
    SCOPED_TRACE("packed tile collapses to one run");
    const ncclGinTileDesc d = make({3, {2, 3, 4}, {12, 4, 1}, {12, 4, 1}, 2});
    EXPECT_TRUE(ncclGinTileIsContiguous(d));
    EXPECT_EQ(d.unitBytes, 48u);
    EXPECT_EQ(ncclGinTileNumRuns(d), 1u);
  }
  {
    SCOPED_TRACE("extent-1 dims are dropped");
    const ncclGinTileDesc d = make({4, {1, 3, 1, 8}, {999, 16, 777, 1}, {555, 8, 333, 1}, 4});
    EXPECT_EQ(d.ndim, 1);
    EXPECT_EQ(d.unitBytes, 32u);
    EXPECT_EQ(d.ext[0], 3u);
    EXPECT_EQ(d.dstStride[0], 64u);
    EXPECT_EQ(d.srcStride[0], 32u);
  }
  {
    SCOPED_TRACE("strided innermost keeps single-element runs");
    const ncclGinTileDesc d = make({2, {5, 3}, {1, 7}, {1, 5}, 2});
    EXPECT_EQ(d.unitBytes, 2u);
    EXPECT_EQ(d.ndim, 2);
    EXPECT_EQ(ncclGinTileNumRuns(d), 15u);
    EXPECT_EQ(ncclGinTileBytes(d), 30u);
  }
  {
    SCOPED_TRACE("zero extent is an empty tile");
    const ncclGinTileDesc d = make({2, {0, 3}, {3, 1}, {3, 1}, 4});
    EXPECT_TRUE(ncclGinTileEmpty(d));
    EXPECT_EQ(ncclGinTileNumRuns(d), 0u);
  }
}

TEST(GinTileDesc, RejectsInvalidInput) {
  ncclGinTileDesc d;
  const size_t one[4] = {1, 1, 1, 1};
  EXPECT_FALSE(ncclGinTileMake(&d, one, one, one, 0, 4));
  EXPECT_FALSE(ncclGinTileMake(&d, one, one, one, 5, 4));
  EXPECT_FALSE(ncclGinTileMake(&d, one, one, one, 1, 0));
}

TEST(GinTileDesc, SubWindowBandsAndLimits) {
  {
    SCOPED_TRACE("rows band when one slice exceeds the cap");
    // 10 rows x 100 B, cap 350 B -> 3 rows per box, 4 boxes.
    const ncclGinTileDesc d = make({2, {10, 100}, {200, 1}, {100 + 28, 1}, 1});
    ncclGinTileSubWinPlan p;
    ASSERT_TRUE(ncclGinTileSubWinPlanMake(&p, d, 350));
    EXPECT_EQ(p.count, 4u);
    EXPECT_EQ(ncclGinTileSubWinAt(p, 3).rectY, 1u);
  }
  {
    SCOPED_TRACE("a run larger than the cap cannot be a box");
    const ncclGinTileDesc d = make({2, {2, 1000}, {2000, 1}, {1000 + 8, 1}, 1});
    ncclGinTileSubWinPlan p;
    EXPECT_FALSE(ncclGinTileSubWinPlanMake(&p, d, 512));
  }
  {
    SCOPED_TRACE("row pitch beyond 32 bits cannot be a box");
    const ncclGinTileDesc d = make({2, {2, 8}, {size_t(1) << 33, 1}, {16, 1}, 1});
    ncclGinTileSubWinPlan p;
    EXPECT_FALSE(ncclGinTileSubWinPlanMake(&p, d, size_t(1) << 27));
  }
  {
    SCOPED_TRACE("slice pitch beyond 48 bits demotes z to an outer dim");
    const ncclGinTileDesc d = make({3, {2, 3, 8}, {size_t(1) << 49, 16, 1}, {64, 16, 1}, 1});
    ncclGinTileSubWinPlan p;
    ASSERT_TRUE(ncclGinTileSubWinPlanMake(&p, d, size_t(1) << 27));
    EXPECT_EQ(p.count, 2u);
    EXPECT_EQ(ncclGinTileSubWinAt(p, 0).rectZ, 1u);
    EXPECT_EQ(ncclGinTileSubWinAt(p, 1).dstOff, size_t(1) << 49);
  }
}

}  // namespace
