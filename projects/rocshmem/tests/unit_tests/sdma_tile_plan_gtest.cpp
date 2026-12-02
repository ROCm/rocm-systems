/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "../src/sdma/sdma_tile_plan.hpp"

using namespace sdma_anvil;

namespace {

// Executes packets the way the engine addresses memory, reading the encoded fields back so a
// value truncated by its bitfield shows up as a wrong copy.
void emulate(const SDMA_PKT_COPY_LINEAR& pkt) {
  ASSERT_EQ(pkt.HEADER_UNION.op, SDMA_OP_COPY);
  ASSERT_EQ(pkt.HEADER_UNION.sub_op, SDMA_SUBOP_COPY_LINEAR);
  const uint64_t src = pkt.SRC_ADDR_LO_UNION.src_addr_31_0 |
                       (uint64_t{pkt.SRC_ADDR_HI_UNION.src_addr_63_32} << 32);
  const uint64_t dst = pkt.DST_ADDR_LO_UNION.dst_addr_31_0 |
                       (uint64_t{pkt.DST_ADDR_HI_UNION.dst_addr_63_32} << 32);
  std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
              pkt.COUNT_UNION.count + 1);
}

void emulate(const SDMA_PKT_COPY_LINEAR_SUB_WINDOW& pkt) {
  ASSERT_EQ(pkt.HEADER_UNION.op, SDMA_OP_COPY);
  ASSERT_EQ(pkt.HEADER_UNION.sub_op, SDMA_SUBOP_COPY_LINEAR_SUB_WINDOW);
  ASSERT_LE(pkt.HEADER_UNION.element, 4u);
  const uint64_t esz = 1ull << pkt.HEADER_UNION.element;
  const uint64_t src = pkt.SRC_ADDR_LO_UNION.src_addr_31_0 |
                       (uint64_t{pkt.SRC_ADDR_HI_UNION.src_addr_63_32} << 32);
  const uint64_t dst = pkt.DST_ADDR_LO_UNION.dst_addr_31_0 |
                       (uint64_t{pkt.DST_ADDR_HI_UNION.dst_addr_63_32} << 32);
  ASSERT_EQ(src & 3, 0u);
  ASSERT_EQ(dst & 3, 0u);
  const uint64_t s_pitch = pkt.SRC_PARAMETER_2_UNION.src_pitch + 1ull;
  const uint64_t d_pitch = pkt.DST_PARAMETER_2_UNION.dst_pitch + 1ull;
  const uint64_t s_slice = pkt.SRC_PARAMETER_3_UNION.src_slice_pitch + 1ull;
  const uint64_t d_slice = pkt.DST_PARAMETER_3_UNION.dst_slice_pitch + 1ull;
  const uint64_t s_x = pkt.SRC_PARAMETER_1_UNION.src_offset_x;
  const uint64_t d_x = pkt.DST_PARAMETER_1_UNION.dst_offset_x;
  const uint64_t s_y = pkt.SRC_PARAMETER_1_UNION.src_offset_y;
  const uint64_t d_y = pkt.DST_PARAMETER_1_UNION.dst_offset_y;
  const uint64_t s_z = pkt.SRC_PARAMETER_2_UNION.src_offset_z;
  const uint64_t d_z = pkt.DST_PARAMETER_2_UNION.dst_offset_z;
  for (uint64_t z = 0; z <= pkt.RECT_PARAMETER_2_UNION.rect_z; z++) {
    for (uint64_t y = 0; y <= pkt.RECT_PARAMETER_1_UNION.rect_y; y++) {
      for (uint64_t x = 0; x <= pkt.RECT_PARAMETER_1_UNION.rect_x; x++) {
        const uint64_t s = src + ((s_z + z) * s_slice + (s_y + y) * s_pitch + s_x + x) * esz;
        const uint64_t d = dst + ((d_z + z) * d_slice + (d_y + y) * d_pitch + d_x + x) * esz;
        std::memcpy(reinterpret_cast<void*>(d), reinterpret_cast<const void*>(s), esz);
      }
    }
  }
}

void emulate(const TilePlan& plan) {
  for (uint32_t i = 0; i < plan.num_packets; i++) {
    if (plan.linear) {
      emulate(makeTileLinearPacket(plan, i));
    } else {
      emulate(makeTileSubWindowPacket(plan, i));
    }
  }
}

struct Geometry {
  std::vector<uint64_t> ext;
  std::vector<uint64_t> src_s;  // elements
  std::vector<uint64_t> dst_s;  // elements
  uint64_t elem_bytes;
  uint64_t src_misalign = 0;  // bytes added to the buffer base
  uint64_t dst_misalign = 0;
};

uint64_t span(const std::vector<uint64_t>& ext, const std::vector<uint64_t>& s, uint64_t eb) {
  uint64_t last = 0;
  for (size_t d = 0; d < ext.size(); d++) {
    if (ext[d] == 0) return 0;
    last += (ext[d] - 1) * s[d];
  }
  return (last + 1) * eb;
}

void referenceCopy(const Geometry& g, uint8_t* dst, const uint8_t* src) {
  const int n = static_cast<int>(g.ext.size());
  std::vector<uint64_t> idx(n, 0);
  for (uint64_t e : g.ext) {
    if (e == 0) return;
  }
  while (true) {
    uint64_t so = 0, d_o = 0;
    for (int d = 0; d < n; d++) {
      so += idx[d] * g.src_s[d];
      d_o += idx[d] * g.dst_s[d];
    }
    std::memcpy(dst + d_o * g.elem_bytes, src + so * g.elem_bytes, g.elem_bytes);
    int d = n - 1;
    while (d >= 0 && ++idx[d] == g.ext[d]) idx[d--] = 0;
    if (d < 0) return;
  }
}

constexpr uint64_t kGuard = 64;

// Plans g, runs the packets on host buffers and compares against an elementwise copy, including
// guard bytes around the destination. Returns whether the planner accepted the tile.
bool planAndCheck(const Geometry& g, TilePlan* out = nullptr) {
  const uint64_t src_span = span(g.ext, g.src_s, g.elem_bytes);
  const uint64_t dst_span = span(g.ext, g.dst_s, g.elem_bytes);
  std::vector<uint8_t> src(g.src_misalign + src_span + 2 * kGuard);
  std::vector<uint8_t> dst(g.dst_misalign + dst_span + 2 * kGuard, 0xcd);
  std::vector<uint8_t> ref(dst);
  std::mt19937 rng(static_cast<uint32_t>(src_span * 31 + dst_span));
  for (auto& b : src) b = static_cast<uint8_t>(rng());

  uint8_t* s = src.data() + kGuard + g.src_misalign;
  uint8_t* d = dst.data() + kGuard + g.dst_misalign;

  TilePlan plan;
  const bool ok = planTile(reinterpret_cast<uintptr_t>(d), reinterpret_cast<uintptr_t>(s),
                           g.ext.data(), g.src_s.data(), g.dst_s.data(),
                           static_cast<int>(g.ext.size()), g.elem_bytes, &plan);
  if (out) *out = plan;
  if (!ok) return false;
  EXPECT_LE(plan.num_packets, kTileMaxPackets);

  emulate(plan);
  referenceCopy(g, ref.data() + kGuard + g.dst_misalign, s);
  EXPECT_EQ(dst, ref);
  return true;
}

bool plans(const Geometry& g, uint64_t dst = 0x100000, uint64_t src = 0x200000) {
  TilePlan plan;
  return planTile(dst, src, g.ext.data(), g.src_s.data(), g.dst_s.data(),
                  static_cast<int>(g.ext.size()), g.elem_bytes, &plan);
}

}  // namespace

TEST(SdmaTilePlan, RowMajorSubTile) {
  for (uint64_t eb : {1, 2, 4, 8, 16}) {
    TilePlan plan;
    ASSERT_TRUE(planAndCheck({{37, 53}, {71, 1}, {64, 1}, eb}, &plan)) << eb;
    EXPECT_FALSE(plan.linear);
    EXPECT_EQ(plan.num_packets, 1u);
  }
}

TEST(SdmaTilePlan, ColMajorSubTile) {
  for (uint64_t eb : {1, 4, 8}) {
    ASSERT_TRUE(planAndCheck({{53, 37}, {1, 71}, {1, 64}, eb})) << eb;
  }
}

TEST(SdmaTilePlan, ElementSizeFollowsAlignment) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{8, 16}, {32, 1}, {16, 1}, 4}, &plan));
  EXPECT_EQ(plan.element, 4u);
  // A row stride that is not a 16-byte multiple narrows the element to the stride's alignment.
  ASSERT_TRUE(planAndCheck({{8, 4}, {33, 1}, {16, 1}, 4}, &plan));
  EXPECT_EQ(plan.element, 2u);
  // An odd base forces byte elements even though the run is DWORD sized.
  ASSERT_TRUE(planAndCheck({{8, 4}, {32, 1}, {16, 1}, 4, 0, 1}, &plan));
  EXPECT_EQ(plan.element, 0u);
}

TEST(SdmaTilePlan, MisalignedBases) {
  for (uint64_t sm = 0; sm < 4; sm++) {
    for (uint64_t dm = 0; dm < 4; dm++) {
      for (uint64_t eb : {1, 2, 4}) {
        ASSERT_TRUE(planAndCheck({{9, 13}, {20, 1}, {17, 1}, eb, sm * eb % 16, dm})) << sm << dm;
      }
    }
  }
}

TEST(SdmaTilePlan, ContiguousIsLinear) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{1000}, {1}, {1}, 4}, &plan));
  EXPECT_TRUE(plan.linear);
  EXPECT_EQ(plan.num_packets, 1u);
  // Rows packed on both sides merge into one run.
  ASSERT_TRUE(planAndCheck({{64, 128}, {128, 1}, {128, 1}, 8}, &plan));
  EXPECT_TRUE(plan.linear);
  ASSERT_TRUE(planAndCheck({{4, 8, 16}, {8 * 16, 16, 1}, {8 * 16, 16, 1}, 2}, &plan));
  EXPECT_TRUE(plan.linear);
  // Packed outer dimensions merge with each other but stay strided against the run.
  ASSERT_TRUE(planAndCheck({{4, 8, 16}, {8 * 20, 20, 1}, {8 * 24, 24, 1}, 2}, &plan));
  EXPECT_FALSE(plan.linear);
  EXPECT_EQ(plan.z.ext, 1u);
  EXPECT_EQ(plan.y.ext, 32u);
}

TEST(SdmaTilePlan, LinearChunks) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{3 * kLinearCopyMaxBytes + 77}, {1}, {1}, 1, 3, 1}, &plan));
  EXPECT_TRUE(plan.linear);
  EXPECT_EQ(plan.num_packets, 4u);
}

TEST(SdmaTilePlan, WideX) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{3, 40001}, {40100, 1}, {40007, 1}, 1}, &plan));
  EXPECT_EQ(plan.nx, 3u);
  ASSERT_TRUE(planAndCheck({{3, 40001}, {40100, 1}, {40007, 1}, 1, 1, 2}, &plan));
}

TEST(SdmaTilePlan, TallY) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{20000, 3}, {5, 1}, {4, 1}, 2}, &plan));
  EXPECT_EQ(plan.ny, 2u);
}

TEST(SdmaTilePlan, DeepZ) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{3000, 3, 4}, {20, 5, 1}, {16, 4, 1}, 4}, &plan));
  EXPECT_EQ(plan.nz, 2u);
}

TEST(SdmaTilePlan, ThreeAndFourDims) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{5, 6, 7}, {6 * 9 * 2, 9, 1}, {6 * 8 + 3, 8, 1}, 4}, &plan));
  EXPECT_EQ(plan.num_packets, 1u);
  ASSERT_TRUE(planAndCheck({{3, 5, 6, 7}, {1000, 6 * 9 * 2, 9, 1}, {700, 6 * 8 + 3, 8, 1}, 2},
                           &plan));
  EXPECT_EQ(plan.w.ext, 3u);
  EXPECT_EQ(plan.num_packets, 3u);
}

TEST(SdmaTilePlan, PermutedOuterStrides) {
  // Y is the smaller stride on the source but the larger on the destination.
  ASSERT_TRUE(planAndCheck({{6, 5, 8}, {10, 64, 1}, {5 * 10, 10, 1}, 4}));
  ASSERT_TRUE(planAndCheck({{6, 5, 8}, {64, 10, 1}, {10, 6 * 10, 1}, 1}));
}

TEST(SdmaTilePlan, StartOffsetsAndPartialTiles) {
  // A tile clipped from a larger tensor is a plain geometry once the base is offset.
  ASSERT_TRUE(planAndCheck({{7, 3}, {128, 1}, {128, 1}, 4, 4 * (2 * 128 + 5), 4 * 3}));
}

TEST(SdmaTilePlan, WidePitchFallsBackToZ) {
  TilePlan plan;
  // Byte elements: a 600000-byte row stride overflows the 19-bit pitch but fits the slice.
  ASSERT_TRUE(planAndCheck({{3, 33}, {600001, 1}, {64, 1}, 1}, &plan));
  EXPECT_EQ(plan.y.ext, 1u);
  EXPECT_EQ(plan.z.ext, 3u);
  // A wide outer dimension is fine as Z while a narrow one takes the pitch...
  ASSERT_TRUE(planAndCheck({{2, 3, 33}, {64, 600001, 1}, {64 * 3, 64, 1}, 1}, &plan));
  EXPECT_EQ(plan.y.ext, 2u);
  EXPECT_EQ(plan.z.ext, 3u);
  // ...but with two wide ones there is nowhere left to put the second.
  EXPECT_FALSE(plans({{2, 3, 33}, {700001, 600001, 1}, {64 * 3, 64, 1}, 1}));
}

TEST(SdmaTilePlan, Rejections) {
  // No dimension is unit-stride on both sides.
  EXPECT_FALSE(plans({{16, 16}, {48, 3}, {16, 1}, 4}));
  EXPECT_FALSE(plans({{16}, {2}, {1}, 4}));
  // Rows overlapping the run.
  EXPECT_FALSE(plans({{4, 16}, {8, 1}, {16, 1}, 4}));
  // Slice pitch beyond 28 bits of byte elements.
  EXPECT_FALSE(plans({{2, 3, 33}, {(1ull << 28) + 1, 64, 1}, {200, 64, 1}, 1}));
  // Too many packets: Y split 129 ways, a software W loop of 129, or too many linear chunks.
  EXPECT_FALSE(plans({{kSubWindowMaxY * 129, 2}, {4, 1}, {4, 1}, 4}));
  EXPECT_FALSE(plans({{129, 3, 2, 4}, {100, 30, 8, 1}, {100, 30, 8, 1}, 4}));
  EXPECT_FALSE(plans({{(kTileMaxPackets + 1) * kLinearCopyMaxBytes}, {1}, {1}, 1}));
  // Invalid arguments.
  EXPECT_FALSE(plans({{4}, {1}, {1}, 0}));
  EXPECT_FALSE(plans({{2, 2, 2, 2, 2}, {16, 8, 4, 2, 1}, {16, 8, 4, 2, 1}, 4}));
}

TEST(SdmaTilePlan, DegenerateTiles) {
  TilePlan plan;
  ASSERT_TRUE(planAndCheck({{0, 16}, {16, 1}, {16, 1}, 4}, &plan));
  EXPECT_EQ(plan.num_packets, 0u);
  // All extents of one: a single element, whatever the strides.
  ASSERT_TRUE(planAndCheck({{1, 1}, {48, 3}, {16, 5}, 8}, &plan));
  EXPECT_TRUE(plan.linear);
  EXPECT_EQ(plan.num_packets, 1u);
  // Unit-extent dimensions with odd strides do not constrain the plan.
  ASSERT_TRUE(planAndCheck({{1, 9, 1, 12}, {7, 20, 3, 1}, {5, 16, 11, 1}, 4}, &plan));
  EXPECT_EQ(plan.element, 4u);
}

TEST(SdmaTilePlan, RandomGeometries) {
  std::mt19937 rng(1234);
  auto pick = [&rng](uint64_t lo, uint64_t hi) {
    return std::uniform_int_distribution<uint64_t>(lo, hi)(rng);
  };
  int accepted = 0;
  for (int iter = 0; iter < 2000; iter++) {
    Geometry g;
    const int n = static_cast<int>(pick(1, 4));
    g.elem_bytes = uint64_t{1} << pick(0, 3);
    g.ext.resize(n);
    for (auto& e : g.ext) e = pick(1, n > 2 ? 9 : 40);
    // Lay out each side as a padded tensor with a random dimension order, unit stride innermost.
    for (auto* s : {&g.src_s, &g.dst_s}) {
      std::vector<int> order(n);
      for (int i = 0; i < n; i++) order[i] = i;
      std::shuffle(order.begin(), order.end(), rng);
      s->assign(n, 0);
      uint64_t stride = 1;
      for (int k = n - 1; k >= 0; k--) {
        (*s)[order[k]] = stride;
        stride *= g.ext[order[k]] + (pick(0, 2) == 0 ? 0 : pick(1, 5));
      }
    }
    g.src_misalign = pick(0, 7) * g.elem_bytes % 32;
    g.dst_misalign = pick(0, 31);
    TilePlan plan;
    if (planAndCheck(g, &plan)) accepted++;
    if (HasFailure()) FAIL() << "iteration " << iter;
  }
  // Only tiles without a shared unit-stride dimension may be rejected.
  EXPECT_GT(accepted, 400);
}
