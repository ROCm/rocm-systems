// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Public BVH intersection results, including triangle rounding, box ordering and masked writes.
#include "common/cpu.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#include <algorithm>
#include <array>
#include <bit>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace {
// RX 9070 XT instance, nontrivial coefficients and a flipped parent.
// A mask miss still transforms both vectors. Treat the two 2-term
// sums independently before the final truncated addition.
TEST(Gfx12BvhPair, TruncatedInstanceTransformAndInheritedFlags) {
  constexpr uint32_t instance[] = {0x405b9f3c, 0x3fe4bab8, 0xc039715e, 0xc03ebf90,
                                   0x407c94f6, 0x4008c692, 0xbfefd84c, 0x3f2a62f8,
                                   0xbfbd5744, 0x401036fa, 0x3feba748, 0xbfae2e28,
                                   0x2000,     0x5b800000, 0x45,       0x7af09c33};
  const uint32_t xyz[] = {0x406723c8, 0x4009719a, 0xc06b03f2, 0x4002ba26, 0x400f9fe4, 0x4074ee84};
  const uint32_t expected[] = {0x41bf200f, 0x41d31d3d, 0xc109fd8d,
                               0xbd8e5900, 0x40b5f5ad, 0x41114c48};
  for (int lanes : {32, 64}) {
    uint32_t nodes[64][32]{};
    rj_internal_arith_bvh_ray rays[64]{};
    rj_internal_arith_bvh_controls controls{};
    rj_internal_arith_bvh_pair pair{};
    controls.gfx12 = controls.pointer_flags = 1;
    const uint64_t mask = 1u | (uint64_t{1} << (lanes - 1));
    pair.fetch[0] = mask;
    pair.instance_mask[0] = 0xb4;
    for (int l : {0, lanes - 1}) {
      std::copy(std::begin(instance), std::end(instance), nodes[l]);
      auto &ray = rays[l];
      ray.extent = std::numeric_limits<float>::infinity();
      ray.flags = 0x3c;
      ray.node_type = 6;
      for (unsigned i = 0; i < 3; ++i) {
        ray.origin[i] = std::bit_cast<float>(xyz[i]);
        ray.direction[i] = std::bit_cast<float>(xyz[3 + i]);
      }
    }
    EXPECT_EQ(rj_internal_arith_gfx12_bvh_instance_lanes(mask, rays), mask);
    for (uint64_t sem : rocjitsu::arith::test::semantics_modes()) {
      for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
        rj_internal_arith_bvh_pair_result out[64]{};
        out[1].words[7] = 0xdeadbeef;
        const int status =
            lanes == 32 ? rj_internal_arith_image_bvh_pair_w32_gfx12(
                              cpu | sem, uint32_t(mask), 0, out, nodes, rays, &controls, &pair)
                        : rj_internal_arith_image_bvh_pair_w64_gfx12(cpu | sem, mask, 0, out, nodes,
                                                                     rays, &controls, &pair);
        ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(out[1].words[7], 0xdeadbeefu);
        for (int l : {0, lanes - 1}) {
          EXPECT_EQ(out[l].transformed, 1u);
          EXPECT_EQ(out[l].words[2], 0x2000u);
          EXPECT_EQ(out[l].words[3], 0x59800000u);
          EXPECT_EQ(out[l].words[6], 0xf09c33u);
          EXPECT_EQ(out[l].words[7], l == 0 ? 0x45u : UINT32_MAX);
          for (unsigned i = 0; i < 3; ++i) {
            EXPECT_EQ(out[l].origin[i], expected[i]);
            EXPECT_EQ(out[l].direction[i], expected[3 + i]);
          }
        }
      }
    }
  }
}

// On the RX 9070 XT with a nonzero subnormal X direction, the near plane
// at 1.0 just fits a finite maximum extent. A parallel ray misses.
TEST(Gfx12BvhPair, SubnormalDirectionDiffersFromZero) {
  uint32_t nodes[32][32]{};
  rj_internal_arith_bvh_ray rays[32]{};
  rj_internal_arith_bvh_controls controls{};
  controls.gfx12 = 1;
  rj_internal_arith_bvh_pair pair{};
  pair.fetch[0] = 7;
  constexpr uint32_t box[] = {41,         ~0u,        ~0u,        ~0u,        0x3f800000,
                              0xbf800000, 0xbf800000, 0x40000000, 0x3f800000, 0x3f800000};
  for (int i = 0; i < 3; ++i) {
    std::copy(std::begin(box), std::end(box), nodes[i]);
    pair.second_type[i] = 7;
    rays[i].node_type = 5;
    rays[i].direction[0] = std::bit_cast<float>(i == 0 ? 0u : 0x007fffffu);
    rays[i].extent = std::bit_cast<float>(i == 2 ? 0x7f7ffffeu : 0x7f7fffffu);
  }
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    rj_internal_arith_bvh_pair_result out[32]{};
    ASSERT_EQ(
        rj_internal_arith_image_bvh_pair_w32_gfx12(cpu, 7, 0, out, nodes, rays, &controls, &pair),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(out[0].words[0], UINT32_MAX);
    EXPECT_EQ(out[1].words[0], 41u);
    EXPECT_EQ(out[2].words[0], UINT32_MAX);
  }
}

TEST(Gfx12BvhPair, InvalidSecondTagLeavesEveryDestinationUntouched) {
  rj_internal_arith_bvh_pair_result out[32]{};
  rj_internal_arith_bvh_ray rays[32]{};
  rj_internal_arith_bvh_controls controls{};
  controls.gfx12 = 1;
  rj_internal_arith_bvh_pair pair{};
  pair.fetch[1] = 2;
  pair.second_type[1] = 6;
  const auto flags = rocjitsu::arith::test::supported_cpu_levels().front();
  out[0].words[0] = 123;
  EXPECT_EQ(
      rj_internal_arith_image_bvh_pair_w32_gfx12(flags, 3, 0, out, nullptr, rays, &controls, &pair),
      RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(out[0].words[0], 123u);
  EXPECT_EQ(rj_internal_arith_image_bvh_pair_w32_gfx12(flags, 0, 0, nullptr, nullptr, nullptr,
                                                       nullptr, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
}

TEST(BvhIntersection, Arithmetic) {
  // Existing W7900 projected-barycentric case, including nontrivial RTZ steps.
  constexpr uint32_t vertices[] = {0x40c88e04, 0xc0b760b3, 0xbfc5c580, 0xc0a232a0, 0x3f285210,
                                   0x40a6ef68, 0xc0fd5513, 0x3ff1a668, 0x402993f4};
  constexpr uint32_t origin[] = {0xc0c9b3cb, 0x40651057, 0x3d2c07a0};
  constexpr uint32_t direction[] = {0x40b0161c, 0xc0a534f0, 0x3f8313e8};
  constexpr uint32_t golden[] = {0xc57b32f7, 0xc55f49c1, 0xc45f49c0, 0xc45f49c7};
  for (bool boxes : {false, true}) {
    for (int lanes : {32, 64}) {
      for (bool alias : {false, true}) {
        for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
          for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
            SCOPED_TRACE(testing::Message() << boxes << ":" << lanes << ":" << alias << ":"
                                            << semantics << ":" << cpu);
            uint32_t nodes[64 * 32]{}, output[4][64], before[4][64];
            rj_internal_arith_bvh_ray rays[64]{};
            rj_internal_arith_bvh_controls controls{0, 0, 1, uint32_t(!boxes), 0, 0, 0, 0};
            uint32_t *d[4];
            for (int i = 0; i < 4; ++i) {
              d[i] = alias ? nodes + i * 64 : output[i];
            }
            for (int lane : {1, lanes - 1}) {
              if (boxes) {
                rays[lane].node_type = 5;
                rays[lane].extent = 10;
                for (int axis = 0; axis < 3; ++axis) {
                  rays[lane].origin[axis] = -1;
                  rays[lane].inverse[axis] = 1;
                }
                for (int child = 0; child < 4; ++child) {
                  nodes[lane * 32 + child] = uint32_t(8 * (child + 1) + 5);
                  for (int axis = 0; axis < 3; ++axis) {
                    nodes[lane * 32 + 4 + 6 * child + axis] = std::bit_cast<uint32_t>(float(child));
                    nodes[lane * 32 + 7 + 6 * child + axis] =
                        std::bit_cast<uint32_t>(float(child + 1));
                  }
                }
              } else {
                std::copy(std::begin(vertices), std::end(vertices), nodes + lane * 32);
                nodes[lane * 32 + 15] = 9;
                for (int axis = 0; axis < 3; ++axis) {
                  rays[lane].origin[axis] = std::bit_cast<float>(origin[axis]);
                  rays[lane].direction[axis] = std::bit_cast<float>(direction[axis]);
                }
              }
            }
            if (!alias) {
              for (auto &row : output) {
                std::fill_n(row, 64, 0xdeadbeef);
              }
            }
            for (int i = 0; i < 4; ++i) {
              std::copy_n(d[i], 64, before[i]);
            }
            const uint64_t exec_mask = (1ULL << (lanes - 1)) | 6;
            const uint64_t fetch_mask = exec_mask & ~4ULL;
            int status = lanes == 32 ? rj_internal_arith_image_bvh_intersect_ray_w32(
                                           cpu | semantics, uint32_t(exec_mask), 0, d, nodes, 128,
                                           uint32_t(fetch_mask), rays, &controls)
                                     : rj_internal_arith_image_bvh_intersect_ray_w64(
                                           cpu | semantics, exec_mask, 0, d, nodes, 128, fetch_mask,
                                           rays, &controls);
            ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
            for (int i = 0; i < 4; ++i) {
              for (int lane = 0; lane < lanes; ++lane) {
                uint32_t expected = before[i][lane];
                if ((exec_mask >> lane) & 1) {
                  expected = lane == 2 ? 0xffffffff : boxes ? uint32_t(8 * (i + 1) + 5) : golden[i];
                }
                EXPECT_EQ(d[i][lane], expected);
              }
            }
          }
        }
      }
    }
  }
}

using Words = std::array<uint32_t, 4>;

template <int Count, int NodeSize>
void check_bvh(const uint32_t (&nodes)[Count][NodeSize],
               const rj_internal_arith_bvh_ray (&rays)[Count],
               const rj_internal_arith_bvh_controls &controls, const Words (&expected)[Count],
               bool gfx1100 = false) {
  static_assert(Count < 32);
  constexpr uint32_t mask = (1u << Count) - 1;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t mode : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (int width : {32, 64}) {
        SCOPED_TRACE(testing::Message() << "cpu=" << cpu << " mode=" << mode << " width=" << width);
        uint32_t output[4][64]{};
        uint32_t *d[] = {output[0], output[1], output[2], output[3]};
        const auto w32 = gfx1100 || controls.gfx12
                             ? rj_internal_arith_image_bvh_intersect_ray_w32
                             : rj_internal_arith_image_bvh_intersect_ray_w32_gfx1150;
        const auto w64 = gfx1100 || controls.gfx12
                             ? rj_internal_arith_image_bvh_intersect_ray_w64
                             : rj_internal_arith_image_bvh_intersect_ray_w64_gfx1150;
        const int status =
            width == 32
                ? w32(cpu | mode, mask, 0, d, nodes, sizeof(nodes[0]), mask, rays, &controls)
                : w64(cpu | mode, mask, 0, d, nodes, sizeof(nodes[0]), mask, rays, &controls);
        ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Count; ++lane) {
          const Words actual{d[0][lane], d[1][lane], d[2][lane], d[3][lane]};
          EXPECT_EQ(actual, expected[lane]) << "lane=" << lane;
        }
      }
    }
  }
}

// W7900, IMAGE_BVH_INTERSECT_RAY: all entry distances are 0 * Inf.
// An infinite exit and extent admit the child on GFX1100.
TEST(Gfx1100Bvh, ParallelCornerWithInfiniteExtent) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr uint32_t one = 0x3f800000;
  const uint32_t nodes[1][32] = {{5, ~0u, ~0u, ~0u, 0, 0, 0, one, one, one}};
  const rj_internal_arith_bvh_ray rays[1] = {{{}, {}, {inf, inf, inf}, inf, 0, 5}};
  rj_internal_arith_bvh_controls controls{};
  const Words hit[1] = {{5, ~0u, ~0u, ~0u}}, miss[1] = {{~0u, ~0u, ~0u, ~0u}};
  check_bvh(nodes, rays, controls, hit, true);
  check_bvh(nodes, rays, controls, miss);
  controls.gfx12 = 1;
  check_bvh(nodes, rays, controls, miss);
}

// W7900: the four length keys are unordered, finite, -Inf and finite.
// The unordered key follows -Inf but precedes both finite keys.
// This child order also exercises a cycle in the pairwise comparisons.
TEST(Gfx1100Bvh, InfiniteLengthsResolveAroundEarliestChild) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  const uint32_t nodes[1][32] = {{
      4,          20,         36,         52,         0x7f800000, 0xbf800000, 0xbf800000,
      0x7f800000, 0x3f800000, 0x7f800000, 0xbf800000, 0xbf800000, 0xbfc00000, 0x40000000,
      0x3f800000, 0x7f800000, 0,          0xbf800000, 0xbf800000, 0x7f800000, 0x3f800000,
      0x80800001, 0xbf800000, 0xbf800000, 0xbf800001, 0x40000000, 0x3f800000, 0x7f800000,
  }};
  const rj_internal_arith_bvh_ray rays[1] = {{{0, 0, -1}, {1, 0, 0}, {1, inf, -inf}, inf, 0, 5}};
  rj_internal_arith_bvh_controls controls{};
  controls.sort = controls.sort_enabled = 1;
  const Words expected[1] = {{36, 4, 20, 52}};
  check_bvh(nodes, rays, controls, expected, true);
}

// W7900 midpoint sort. In the first box, Z starts at -FLT_MAX and the ray
// originates at FLT_MAX. Its saturated distance ties the NaN exit's key.
TEST(Gfx1100Bvh, OverflowingSlabDifferenceSaturatesBeforeMidpointSort) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  const uint32_t nodes[1][32] = {{
      4,
      20,
      ~0u,
      ~0u,
      0xff800000,
      0xbf800000,
      0xff7fffff,
      0x7f800000,
      0x3f800000,
      0xffc00001,
      0,
      0xbf800000,
      0xff800000,
      0,
      0x3f800000,
      0x7f800000,
  }};
  const rj_internal_arith_bvh_ray rays[1] = {
      {{0, 0, std::numeric_limits<float>::max()}, {1, 0, 0}, {1, inf, inf}, inf, 0, 5}};
  rj_internal_arith_bvh_controls controls{};
  controls.sort_enabled = 1;
  controls.sort = 2;
  const Words expected[1] = {{20, 4, ~0u, ~0u}};
  check_bvh(nodes, rays, controls, expected, true);
}

// W7900: a subnormal Z inverse flushes for all slab tests but
// contributes its significand when an Inf - Inf key is compared.
TEST(Gfx1100Bvh, SubnormalInverseAffectsUnorderedLength) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  const uint32_t nodes[1][32] = {
      {4,          20,         36,         52,         0x7f800000, 0xbf800000, 0x3f680f1f,
       0x7f800000, 0x3f800000, 0x7f800000, 0,          0xbf800000, 0xff800000, 0,
       0x3f800000, 0x7f800000, 0,          0xbf800000, 0xff800000, 0,          0x3f800000,
       0x7f800000, 0x7f800000, 0xbf800000, 0x3f680f20, 0x7f800000, 0x3f800000, 0xffc6b280}};
  const rj_internal_arith_bvh_ray rays[1] = {{{0, 0, std::bit_cast<float>(0x3f680f20u)},
                                              {1, 0, 0},
                                              {1, inf, std::bit_cast<float>(0x006aa35du)},
                                              inf,
                                              0,
                                              5}};
  rj_internal_arith_bvh_controls controls{};
  controls.sort = controls.sort_enabled = 1;
  const Words expected[1] = {{4, 20, 36, 52}};
  check_bvh(nodes, rays, controls, expected, true);
}

// gfx1201 IMAGE_BVH64_INTERSECT_RAY, BOX_NODE_64B, no sorting. Each child
// has the same encoded lower and upper X plane. Its outer endpoint still
// includes the discarded mantissa bits, even for a zero mantissa.
TEST(Gfx1201Bvh, HighPrecisionBoxIncludesOuterQuantizationEndpoints) {
  constexpr uint32_t box[] = {0x00000020, 0x800000d1, 0x00007f7f, 0x000c0000,
                              0x00000010, 0x14000100, 0xc0002000, 0x00050000,
                              0x00100008, 0x00020040, 0x10000c00, 0x00000080,
                              0x40b40001, 0x00c00021, 0x08502d00, 0x40001000};
  constexpr uint32_t outer[] = {0x37ffffff, 0xb87fffff, 0x3c803fff, 0xbe205fff};
  constexpr uint32_t child[] = {0x100, 0x109, 0x112, 0x11b};
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr int count = 12;
  uint32_t nodes[count][16];
  rj_internal_arith_bvh_ray rays[count]{};
  Words expected[count];
  for (int i = 0; i < count; ++i) {
    std::copy_n(box, 16, nodes[i]);
    // One ULP inside, exactly on the boundary, then one ULP outside.
    const float x = std::bit_cast<float>(outer[i / 3] - 1 + i % 3);
    rays[i] = {{x, 0, 0}, {0, 0, 1}, {inf, inf, 1}, 5, 0, 4};
    expected[i].fill(UINT32_MAX);
    if (i % 3 != 2) {
      expected[i][i / 3] = child[i / 3];
    }
  }
  rj_internal_arith_bvh_controls controls{};
  controls.gfx12 = controls.box_node_64b = 1;
  check_bvh(nodes, rays, controls, expected);
}

// gfx1201 high-precision nodes. Reversing the first child's Y planes
// marks a group of boxes that refer to the same pointer.
TEST(Gfx1201Bvh, SharedBoxPointersKeepTheFirstSlabKeyAndFlags) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr uint32_t nodes[3][16] = {
      // Multiple hits return one pointer and sort by the first slab.
      {0x20000010, 0x7f000007, 0x6a137f7f, 0x00040001, 0x007ffff0, 0x04000300, 0xc0000f74,
       0xffff0000, 0x00100007, 0x01226840, 0xf0000c00, 0x00007fff, 0xa6b40001, 0x00c0000a,
       0x07ffff00, 0x40001000},
      // The shared box inherits the metadata used for primitive culling.
      {0xc0000010, 0x7fc7207c, 0xcd887f7f, 0x00040002, 0x0025ad30, 0x0c000300, 0xc00015f3,
       0xcd3b0000, 0x00100004, 0x02214e40, 0x30000c00, 0x00003384, 0x62240001, 0x00c00016,
       0x04490b00, 0x40001000},
      // A disabled first slab sorts last when a sibling hits.
      {0x20000010, 0x7fbed35f, 0x00007f7f, 0x00040000, 0x00ca9a70, 0x04000300, 0xc0000000,
       0x3a530000, 0x00100005, 0x00000040, 0xf0000c00, 0x0000299b, 0x00040001, 0x00c00000,
       0x04824b00, 0x40001000},
  };
  constexpr rj_internal_arith_bvh_ray rays[] = {
      {{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, 1.5f, 0, 4},
      {{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, 1.5f, 0x223, 4},
      {{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, inf, 0, 4},
  };
  constexpr Words expected[] = {
      {0x90, 0x88, 0x81, ~0u}, {~0u, ~0u, ~0u, ~0u}, {0x8b, 0x95, 0x81, ~0u}};
  rj_internal_arith_bvh_controls controls{};
  controls.gfx12 = controls.box_node_64b = controls.sort_enabled = controls.pointer_flags = 1;
  check_bvh(nodes, rays, controls, expected);
}

// R9700 IMAGE_BVH64_INTERSECT_RAY with pointer flags and barycentric returns.
TEST(Gfx1201Bvh, PrimitiveFlagsAndSkipModes) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr rj_internal_arith_bvh_ray base{{0.125f, 0.25f, 0}, {0, 0, 1}, {inf, inf, 1}, 5, 0, 0};
  constexpr uint32_t flags[] = {8, 1, 256, 48, 256, 512, 0};
  constexpr uint8_t ids[] = {9, 9, 9, 25, 73, 73, 201};
  constexpr int count = std::size(flags);
  uint32_t nodes[count][32]{};
  rj_internal_arith_bvh_ray rays[count]{};
  for (int i = 0; i < count; ++i) {
    // Vertices (0,0,1), (0,1,1), (1,0,1).
    for (unsigned word : {2u, 4u, 5u, 6u, 8u}) {
      nodes[i][word] = 0x3f800000;
    }
    nodes[i][15] = ids[i];
    rays[i] = base;
    rays[i].flags = flags[i];
  }
  constexpr Words expected[] = {
      {0xbf800000, 0xbf800000, 0x3e800000, 0xbe000000}, // Flip winding.
      {0x3f800000, 0x3f800000, 0x3e800000, 0x3e000000}, // Force opaque.
      {0x7f800000, 0x3f800000, 0x3e800000, 0xbe000000}, // Skip triangle.
      {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}, // Cull both faces.
      {0, 0x3f800000, 0xbf800000, 0xbf800000},          // Procedural survives skip triangle.
      {0x7f800000, 0x3f800000, 0xbf800000, 0xbf800000}, // Skip procedural.
      {0, 0x3f800000, 0xbf800000, 0x3f800000},          // Opaque procedural.
  };
  rj_internal_arith_bvh_controls controls{};
  controls.gfx12 = controls.pointer_flags = controls.barycentrics = 1;
  check_bvh(nodes, rays, controls, expected);
}

// gfx1151 IMAGE_BVH64_INTERSECT_RAY, tag 0, with barycentric selectors 1 and 2.
TEST(Gfx1151Bvh, TriangleCoverageAndFlushing) {
  constexpr Words hit{0xc0400000, 0xc0400000, 0xbf800000, 0xbf800000};
  constexpr Words invalid{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
  constexpr Words expected[] = {
      hit,                                              // Subnormal origin flushes.
      {0xe8000000, 0xe8000000, 0xe7800000, 0},          // Saturated edge products cancel.
      {0x96000000, 0x80800000, 0x80800000, 0},          // Edge covered despite a flushed weight.
      {0xff800000, 0xf0400000, 0xef800000, 0xef800000}, // Negative distance would divide to -0.
      invalid,
      invalid,
      invalid,
      hit};
  constexpr int count = std::size(expected);
  uint32_t nodes[count][16]{};
  rj_internal_arith_bvh_ray rays[count]{};
  const auto bits = [](float x) { return std::bit_cast<uint32_t>(x); };
  for (int lane = 0; lane < count; ++lane) {
    constexpr float vertices[] = {1, 0, 1, 0, 1, 1, -1, -1, 1};
    std::transform(std::begin(vertices), std::end(vertices), nodes[lane], bits);
    nodes[lane][15] = 9;
    rays[lane].extent = 10;
    rays[lane].direction[2] = rays[lane].inverse[2] = 1;
    rays[lane].inverse[0] = rays[lane].inverse[1] = std::numeric_limits<float>::infinity();
  }
  rays[0].origin[2] = 0x1p-149f;
  nodes[1][0] = nodes[1][4] = bits(0x1p81f);
  nodes[1][1] = nodes[1][3] = bits(0x1p80f);
  nodes[2][4] = bits(0.5f);
  rays[2].direction[2] = 0x1p-42f;
  rays[2].inverse[2] = 0x1p42f;
  nodes[3][2] = nodes[3][5] = nodes[3][8] = bits(-0x1p-125f);
  rays[3].direction[2] = 0x1p32f;
  rays[3].inverse[2] = 0x1p-32f;
  rays[4].origin[0] = std::numeric_limits<float>::infinity();
  rays[5].inverse[0] = std::bit_cast<float>(0x7ffc0001u);
  rays[6].flags = 0x30; // Culling both faces discards the node.
  rays[7].flags = 0x34; // A double-sided ray disables face culling.

  constexpr rj_internal_arith_bvh_controls controls{0, 0, 0, 1, 1, 0, 0, 0};
  check_bvh(nodes, rays, controls, expected);
}

TEST(Gfx1151Bvh, BoxBoundaryDistances) {
  // IMAGE_BVH64_INTERSECT_RAY on gfx1151 with sorting and GROW=2.
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float max = std::numeric_limits<float>::max();
  constexpr uint32_t miss = UINT32_MAX;
  constexpr Words expected[] = {
      {12, 28, miss, miss},   // Subtracting 2^-100 rounds down. GROW crosses 2, truncating to 2.
      {60, 28, 12, miss},     // In Box16, 1.5 * (1 + 2^-23) truncates to 1.5 + 2^-23.
      {12, 28, miss, miss},   // Two subnormal Box32 faces flush to zero.
      {44, miss, miss, miss}, // Culling both faces discards the triangle and triangle-only boxes.
      {12, miss, miss, miss}, // GROW saturates at max, below the parallel slab's infinite entry.
  };
  constexpr rj_internal_arith_bvh_ray rays[] = {
      {{0x1p-100f, 0, 0}, {1, 0, 0}, {1, inf, inf}, 0x1.fffffep+0f, 0, 5},
      {{0, 0, 0}, {0x1.fffffcp-1f, 0, 0}, {0x1.000002p+0f, inf, inf}, 0x1.7ffffep+0f, 0, 4},
      {{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, 0, 0, 5},
      {{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, 1, 0x30, 5},
      {{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, max, 0, 5},
  };
  constexpr uint16_t half_faces[] = {0x3e00, 0x3d00, 0x3f00, 0x3c00};
  constexpr uint32_t bounds[] = {0x3f800000, 0xbf800000, 0xbf800000,
                                 0x40400000, 0x40400000, 0x3f800000};
  uint32_t nodes[std::size(expected)][32]{};
  for (int j = 0; j < 4; ++j) {
    for (auto &node : nodes) {
      node[j] = 12 + 16 * j;
    }
    const int face = 4 + j * 6;
    for (int lane : {0, 2, 3, 4}) {
      std::copy_n(bounds, 6, nodes[lane] + face);
    }
    nodes[0][face] = 0x40000000u + j;
    nodes[2][face] = 0x007ffffeu + j;
    nodes[4][face + 1] = j ? 0x3f800000 : 0xbf800000;
    nodes[4][face + 3] = std::bit_cast<uint32_t>(max);
    nodes[1][4 + j * 3] = 0xbc000000u | half_faces[j];
    nodes[1][5 + j * 3] = 0x4200bc00;
    nodes[1][6 + j * 3] = 0x3c004200;
  }
  nodes[3][0] = 8;
  nodes[3][28] = 0x04000400u;
  constexpr rj_internal_arith_bvh_controls controls{2, 0, 1, 0, 1, 0, 0, 0};
  check_bvh(nodes, rays, controls, expected);
}

TEST(Gfx1151Bvh, BoxSortKeyRounding) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr rj_internal_arith_bvh_ray ray{{0, 0, 0}, {1, 0, 0}, {1, inf, inf}, 8, 0, 5};
  rj_internal_arith_bvh_ray rays[] = {ray, ray, ray};
  rays[2].extent = inf;
  // Lane 0 places the keys near rounding midpoints. Truncation ties three
  // lengths and all four sums. Lane 1 ties the subnormal keys with zero.
  // Lane 2 produces Inf - Inf for one length and -Inf + Inf for one sum.
  constexpr float min = 0x1p-126f, next = 0x1.000002p-126f;
  constexpr float enter[][4] = {{0x1.000002p-24f, 0x1p-24f, 0x1.000002p-25f, 0x1p-25f},
                                {min, min, -min, -min},
                                {-inf, 0, inf, -inf}};
  constexpr float leave[][4] = {{1, 1, 1, 1}, {min, next, next, min}, {inf, inf, inf, 0}};
  constexpr int count = std::size(rays);
  uint32_t nodes[count][32]{};
  for (int lane = 0; lane < count; ++lane) {
    for (int j = 0; j < 4; ++j) {
      nodes[lane][j] = 12 + 16 * j;
      const float faces[] = {enter[lane][j], -1, -1, leave[lane][j], 1, 1};
      std::transform(std::begin(faces), std::end(faces), nodes[lane] + 4 + 6 * j,
                     [](float x) { return std::bit_cast<uint32_t>(x); });
    }
  }
  constexpr Words by_length[] = {{44, 28, 60, 12}, {44, 60, 12, 28}, {12, 28, 60, 44}};
  constexpr Words by_midpoint[] = {{12, 28, 44, 60}, {44, 60, 12, 28}, {60, 12, 44, 28}};
  check_bvh(nodes, rays, {0, 1, 1, 0, 0, 0, 0, 0}, by_length);
  check_bvh(nodes, rays, {0, 2, 1, 0, 0, 0, 0, 0}, by_midpoint);
}

TEST(BvhIntersection, TriangleDistanceRoundsTowardZero) {
  // Viewed along +Z, the vertices (x, 0), (0, 1), (-x, -1) each have weight -x.
  // The distance numerator is the ordered sum of the three weighted depths.
  constexpr float tiny = 0x1p-100f, max = std::numeric_limits<float>::max();
  constexpr struct {
    const char *name;
    float x, origin_z, z[3], numerator;
    bool hit;
  } cases[] = {
      // 1 - tiny rounds to the float immediately below 1 for each vertex.
      {"depth subtraction", 1, tiny, {1, 1, 1}, -0x1.7ffffep+1f, true},
      // (-1 + tiny) + 1 is positive after truncation, putting the hit behind
      // the ray origin. Rounding to nearest would report a hit at distance zero.
      {"near-origin miss", 1, 0, {1, -tiny, -1}, std::numeric_limits<float>::infinity(), false},
      // Reverse the first two terms so the smaller magnitude is the left operand.
      {"small operand first", 1, 0, {-tiny, 1, -1}, std::numeric_limits<float>::infinity(), false},
      // Each product is -1.5 subnormal units and truncates to -1 unit.
      {"subnormal distance", 0x1p-148f, 0, {0.75f, 0.75f, 0.75f}, -0x1.8p-148f, true},
      // Both the products and their sum saturate at the largest finite magnitude.
      {"finite overflow", 2, 0, {max, max, max}, -max, true},
  };
  const rj_internal_arith_bvh_controls controls{};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const auto &c : cases) {
      SCOPED_TRACE(testing::Message() << c.name << " cpu=" << cpu);
      const float node[16] = {c.x, 0, c.z[0], 0, 1, c.z[1], -c.x, -1, c.z[2]};
      rj_internal_arith_bvh_ray rays[32]{};
      rays[0].origin[2] = c.origin_z;
      rays[0].direction[2] = 1;
      uint32_t output[4][32]{};
      for (auto &word : output) {
        word[0] = 0xdeadbeef;
      }
      uint32_t *d[] = {output[0], output[1], output[2], output[3]};
#if defined(__x86_64__)
      // Guest truncation must preserve host controls. Sticky exception flags may change.
      const auto host_controls = _mm_getcsr() & ~uint32_t(_MM_EXCEPT_MASK);
#endif
      ASSERT_EQ(rj_internal_arith_image_bvh_intersect_ray_w32(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1, 0, d, node, sizeof(node), 1, rays,
                    &controls),
                RJ_INTERNAL_ARITH_SUCCESS);
#if defined(__x86_64__)
      EXPECT_EQ(_mm_getcsr() & ~uint32_t(_MM_EXCEPT_MASK), host_controls);
#endif
      EXPECT_EQ(output[3][0], uint32_t(c.hit));
      EXPECT_EQ(output[0][0], std::bit_cast<uint32_t>(c.numerator));
      EXPECT_EQ(output[1][0], std::bit_cast<uint32_t>(c.hit ? -3 * c.x : 1.0f));
    }
  }
}

TEST(Gfx1030Bvh, UnsupportedControlsCannotPublishPartialResults) {
  rj_internal_arith_bvh_ray rays[32]{};
  uint32_t node[16]{}, output[4][32]{};
  uint32_t *d[] = {output[0], output[1], output[2], output[3]};
  for (auto &reg : output) {
    reg[0] = 0x12345678u;
  }
  rj_internal_arith_bvh_controls controls{};
  const auto run = [&](uint32_t fetch) {
    return rj_internal_arith_image_bvh_intersect_ray_w32_gfx1030(
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, 0, d, node, sizeof(node), fetch, rays,
        &controls);
  };
  controls.sort = 1;
  EXPECT_EQ(run(1), RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  controls.sort = 0;
  controls.pointer_flags = 1;
  EXPECT_EQ(run(1), RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  controls.pointer_flags = 0;
  rays[0].flags = 1;
  EXPECT_EQ(run(1), RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  for (const auto &reg : output) {
    EXPECT_EQ(reg[0], 0x12345678u);
  }
  // A failed fetch only consumes the node tag.
  EXPECT_EQ(run(0), RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(output[0][0], 0x7f800000u);
}

// gfx1030 clips the slab distances after multiplication.
// A zero inverse can collapse reversed faces to the same distance.
TEST(Gfx1030Bvh, ReversedSlabDistances) {
  rj_internal_arith_bvh_ray rays[64]{};
  rj_internal_arith_bvh_controls ctrl{};
  uint32_t nodes[4][32]{};
  for (unsigned lane = 0; lane < 4; ++lane) {
    const bool half = lane & 1u;
    rays[lane].node_type = half ? 4 : 5;
    rays[lane].extent = 1;
    rays[lane].inverse[0] = lane < 2 ? 0 : 1;
    nodes[lane][0] = 0x14;
    std::fill_n(nodes[lane] + 1, 3, ~0u);
    nodes[lane][4] = half ? 0x3c00u : 0x3f800000u;
  }
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t policy : rocjitsu::arith::test::hardware_semantics()) {
      uint32_t output[4][64]{};
      uint32_t *d[] = {output[0], output[1], output[2], output[3]};
      for (unsigned width : {32, 64}) {
        const int status =
            width == 32 ? rj_internal_arith_image_bvh_intersect_ray_w32_gfx1030(
                              cpu | policy, 15, 0, d, nodes, sizeof(nodes[0]), 15, rays, &ctrl)
                        : rj_internal_arith_image_bvh_intersect_ray_w64_gfx1030(
                              cpu | policy, 15, 0, d, nodes, sizeof(nodes[0]), 15, rays, &ctrl);
        ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
        for (unsigned lane = 0; lane < 4; ++lane) {
          EXPECT_EQ(output[0][lane], lane < 2 ? 0x14u : ~0u);
        }
      }
    }
  }
}

// gfx1030 returns a miss record for an invalid triangle.
TEST(Gfx1030Bvh, InvalidRaysAndUnorderedDistances) {
  constexpr uint32_t inf = 0x7f800000u, one = 0x3f800000u, nan = 0xffc00000u;
  rj_internal_arith_bvh_ray rays[64]{};
  uint32_t nodes[4][32]{};
  // Lane 0 has a nonfinite origin. Lane 1 addresses an unfetched triangle.
  rays[0].origin[0] = std::bit_cast<float>(inf);
  rays[1].node_type = 3;
  // A NaN vertex produces a NaN denominator and a negative infinite numerator.
  rays[2].direction[2] = 1;
  nodes[2][0] = nan;
  nodes[2][15] = 9;
  // Entering [0,1]^3 from the origin with inverse (+Inf,+Inf,+Inf)
  // produces three unordered entry distances. The exit is +Inf.
  rays[3].node_type = 5;
  std::fill_n(rays[3].inverse, 3, std::bit_cast<float>(inf));
  nodes[3][0] = 0x18;
  std::fill_n(nodes[3] + 1, 3, ~0u);
  std::fill_n(nodes[3] + 7, 3, one);
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t policy : rocjitsu::arith::test::hardware_semantics()) {
      for (bool bary : {false, true}) {
        rj_internal_arith_bvh_controls ctrl{};
        ctrl.barycentrics = bary;
        for (bool unlimited : {false, true}) {
          rays[3].extent = std::bit_cast<float>(unlimited ? inf : one);
          uint32_t output[4][64]{};
          uint32_t *d[] = {output[0], output[1], output[2], output[3]};
          for (unsigned width : {32, 64}) {
            const int status =
                width == 32 ? rj_internal_arith_image_bvh_intersect_ray_w32_gfx1030(
                                  cpu | policy, 15, 0, d, nodes, sizeof(nodes[0]), 13, rays, &ctrl)
                            : rj_internal_arith_image_bvh_intersect_ray_w64_gfx1030(
                                  cpu | policy, 15, 0, d, nodes, sizeof(nodes[0]), 13, rays, &ctrl);
            ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
            const auto result = [&](unsigned lane) {
              return Words{d[0][lane], d[1][lane], d[2][lane], d[3][lane]};
            };
            const Words miss{inf, one, bary ? 0u : ~0u, 0};
            EXPECT_EQ(result(0), miss);
            EXPECT_EQ(result(1), miss);
            EXPECT_EQ(result(2),
                      (bary ? Words{0xff800000u, nan, nan, nan} : Words{inf, one, 9, 0}));
            EXPECT_EQ(result(3), (Words{unlimited ? 0x18u : ~0u, ~0u, ~0u, ~0u}));
            EXPECT_EQ(result(4), Words{});
          }
        }
      }
    }
  }
}

TEST(BvhIntersection, NaNVertices) {
  // Two NaN coordinates expose host-dependent sign and payload propagation.
  uint32_t node[16]{0xffc00001, 0x7f800001, 0xbfc5c580, 0xc0a232a0, 0x3f285210,
                    0x40a6ef68, 0xc0fd5513, 0x3ff1a668, 0x402993f4};
  node[15] = 9; // Return the weights of vertices 1 and 2.
  rj_internal_arith_bvh_ray rays[32]{};
  constexpr uint32_t origin[] = {0xc0c9b3cb, 0x40651057, 0x3d2c07a0};
  constexpr uint32_t direction[] = {0x40b0161c, 0xc0a534f0, 0x3f8313e8};
  for (int axis = 0; axis < 3; ++axis) {
    rays[0].origin[axis] = std::bit_cast<float>(origin[axis]);
    rays[0].direction[axis] = std::bit_cast<float>(direction[axis]);
  }
  const rj_internal_arith_bvh_controls controls{0, 0, 1, 1, 0, 0, 0, 0};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    {
      SCOPED_TRACE(testing::Message() << cpu << ":" << RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
      uint32_t output[4][32]{};
      uint32_t *d[] = {output[0], output[1], output[2], output[3]};
      ASSERT_EQ(rj_internal_arith_image_bvh_intersect_ray_w32(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1, 0, d, node, sizeof(node), 1, rays,
                    &controls),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(output[0][0], 0x7f800000u);
      for (int word = 1; word < 4; ++word) {
        EXPECT_EQ(output[word][0], 0xffc00000u);
      }
    }
  }
}
} // namespace
