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
               const rj_internal_arith_bvh_controls &controls, const Words (&expected)[Count]) {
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
        const auto w32 = controls.gfx12 ? rj_internal_arith_image_bvh_intersect_ray_w32
                                        : rj_internal_arith_image_bvh_intersect_ray_w32_gfx1150;
        const auto w64 = controls.gfx12 ? rj_internal_arith_image_bvh_intersect_ray_w64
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
