// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Older FP32 MAD's two rounding steps, forced flushing, modifiers and overlaps.

#include "common/contracts.h"
#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <bit>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>
#include <type_traits>

namespace {
// Check the inherited two-operation model; finite default-mode arithmetic has
// an ordinary volatile multiply/add reference, deliberately preventing FMA.
template <int Lanes, bool Legacy, typename Call> void check(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  Registers<4, Lanes> input;
  std::minstd_rand random;
  uint32_t expected[Lanes];
  for (int lane = 0; lane < Lanes; ++lane) {
    for (int operand = 0; operand < 3; ++operand) {
      input.v[operand][lane] = 0x3f000000U | (uint32_t(random()) >> 8);
    }
    volatile float product =
        std::bit_cast<float>(input.v[0][lane]) * std::bit_cast<float>(input.v[1][lane]);
    expected[lane] =
        std::bit_cast<uint32_t>(float(product) + std::bit_cast<float>(input.v[2][lane]));
  }
  const struct {
    int lane;
    uint32_t a, b, c, result;
  } special[] = {
      {0, 0x3f800001, 0x3f7ffffe, 0xbf800000, 0}, // FMA would retain -2^-46.
      {1, 0x00800000, 0x3f000000, 0, 0},          // Flush the rounded product.
      {2, 0x80000000, 0x40000000, 0x80000000, Legacy ? 0U : 0x80000000U},
      {3, 0, 0x7f800000, 0x3f800000, Legacy ? 0x3f800000U : 0xffc00000U},
      {4, 0x7f800123, 0x40000000, 0, 0x7fc00123},
      {5, 0x7f800000, 0x40000000, 0x3f800000, 0x7f800000},
      {6, 1, 0x3f800000, 0x00800000, 0x00800000},
  };
  for (const auto &s : special) {
    input.v[0][s.lane] = s.a;
    input.v[1][s.lane] = s.b;
    input.v[2][s.lane] = s.c;
    expected[s.lane] = s.result;
  }
  const auto cpus = supported_cpu_levels();
  for (uint64_t cpu : cpus) {
    for (uint64_t semantics : semantics_modes()) {
      for (int aliasing_offset : {0, 1, 2, 3}) {
        for (Mask exec_mask : {Mask(0), Mask(1), ~Mask(0), Mask(1) << (Lanes - 1)}) {
          auto r = input;
          const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
          uint32_t state = 0x80000000;
          const int status =
              call(cpu | semantics, exec_mask, 0, r.v + aliasing_offset, &a, &b, &c, &state);
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            EXPECT_EQ(status, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
            r.expect_preserved(input, 0, 0);
          } else {
            ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
            r.expect_preserved(input, aliasing_offset, 1);
            for (int lane = 0; lane < Lanes; ++lane) {
              if (!((exec_mask >> lane) & 1)) {
                EXPECT_EQ(r.v[aliasing_offset][lane], input.v[aliasing_offset][lane]);
              } else if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
                expect_f32(r.v[aliasing_offset][lane], std::bit_cast<float>(expected[lane]),
                           semantics, /*atol=*/1e-6, /*rtol=*/1e-6);
              } else {
                EXPECT_EQ(r.v[aliasing_offset][lane], expected[lane]) << "lane=" << lane;
              }
            }
          }
          EXPECT_EQ(state, 0x80000000U);
        }
      }
    }
    {
      auto r = input;
      r.v[0][0] = 0xbf000000;
      r.v[1][0] = 0x3e800000;
      r.v[2][0] = 0x3e000000;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, Mask(1),
                     RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                         RJ_INTERNAL_ARITH_ALU_NEG_C,
                     r.v + 3, &a, &b, &c, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], 0xbe800000U);
    }
    for (bool preserve_nan : {false, true}) {
      auto r = input;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                         (preserve_nan ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0),
                     Mask(1) << 4, RJ_INTERNAL_ARITH_ALU_CLAMP, r.v + 3, &a, &b, &c, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][4], preserve_nan ? 0x7fc00123U : 0U);
    }
    // Effective OMOD can overflow after exact MAD arithmetic. Toward-zero
    // scaling saturates to max finite rather than returning infinity.
    for (int rounding : {0, 3}) {
      auto r = input;
      r.v[0][0] = 0x7f7fffff;
      r.v[1][0] = 0x3f800000;
      r.v[2][0] = 0;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | (uint64_t(rounding) << 24),
                     Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 3, &a, &b, &c, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], rounding == 0 ? 0x7f800000U : 0x7f7fffffU);
    }
    // A product just above one differs under upward rounding, before C cancels one.
    for (int rounding = 0; rounding < 4; ++rounding) {
      auto r = input;
      r.v[0][0] = r.v[1][0] = 0x3f800001;
      r.v[2][0] = 0xbf800000;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(
          call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | (uint64_t(rounding) << 24),
               Mask(1), 0, r.v + 3, &a, &b, &c, nullptr),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], rounding == 1 ? 0x34c00000U : 0x34800000U);
    }
    // Packing precedes flushing: directed rounding rescues these tiny products.
    for (bool negative : {false, true}) {
      auto r = input;
      r.v[0][0] = negative ? 0x80800000U : 0x00800000U;
      r.v[1][0] = 0x3f7fffffU;
      r.v[2][0] = 0;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(
          call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                   (negative ? RJ_INTERNAL_ARITH_FP_ROUND_DOWN : RJ_INTERNAL_ARITH_FP_ROUND_UP),
               Mask(1), 0, r.v + 3, &a, &b, &c, nullptr),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], negative ? 0x80800000U : 0x00800000U);
    }
    // OMOD gates on the original guest denormal/IEEE state; source modifiers
    // apply before both operations and CLAMP uses the guest DX10 NaN policy.
    for (uint64_t mode :
         {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
          RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
      auto r = input;
      r.v[0][0] = 0xbf000000;
      r.v[1][0] = 0x3f800000;
      r.v[2][0] = 0;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | mode, Mask(1),
                     RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 3, &a, &b,
                     &c, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0],
                mode == RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS ? 0x3f800000U : 0x3f000000U);
    }
  }
  const uint64_t supported = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                             RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_A |
                             RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
                             RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  expect_invalid_flags(
      [&](uint64_t flags, uint64_t modifiers) {
        return call(flags, Mask(0), modifiers, nullptr, nullptr, nullptr, nullptr, nullptr);
      },
      supported);
}
} // namespace

TEST(MadF32W32, Arithmetic) { check<32, false>(rj_internal_arith_v_mad_f32_w32); }
TEST(MadF32W64, Arithmetic) { check<64, false>(rj_internal_arith_v_mad_f32_w64); }
TEST(MadLegacyF32W32, Arithmetic) { check<32, true>(rj_internal_arith_v_mad_legacy_f32_w32); }
TEST(MadLegacyF32W64, Arithmetic) { check<64, true>(rj_internal_arith_v_mad_legacy_f32_w64); }

namespace {
// Provenance: captured on AMD Radeon RX 5700 XT (gfx1010 / RDNA1), corpora
// hw2-gfx1010 (IEEE=1), hw2-gfx1010-ieee0 (IEEE=0), and gfx1010-sdwa/hw3a,
// across v_mac_f32, v_mac_legacy_f32, v_mad_f32, v_mad_legacy_f32,
// v_madak_f32, and v_madmk_f32 (all 42 kernels, MODE 0x0..0xff & 0x8000xx).
template <int Lanes, bool Legacy, typename Call> void check_gfx1010(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;

  // Non-uniform per-lane witness table spanning all 32 / 64 lanes and lane groups
  // (including lanes 0, 7, 8, 15, 16, 31, 32, 47, and 63).
  struct Witness {
    uint32_t a, b, c;
    uint32_t ieee0; // MODE=0xf0 (RN, preserve denorms requested, IEEE=0)
    uint32_t ieee1; // MODE=0xf0 (RN, preserve denorms requested, IEEE=1)
  };
  const Witness base_witnesses[] = {
      // Separately rounded MAD != FMA (0x3f800001 * 0x3f7ffffe -> 1.0, - 1.0 -> +0.0).
      {0x3f800001U, 0x3f7ffffeU, 0xbf800000U, 0x00000000U, 0x00000000U},
      // v_madak_f32__k1 lane 251: unbounded-exponent tininess flushes tiny product
      // 0x3f7fffff * 0x00800000 = 2^-126 * (1 - 2^-24) to +0.0 (not 0x00800000).
      {0x3f7fffffU, 0x00800000U, 0x80000001U, 0x00000000U, 0x00000000U},
      // v_madak_f32__k1 lane 927: negative unbounded-exponent tininess + flushed -0.0 -> -0.0.
      {0x3f7fffffU, 0x80800000U, 0x80000001U, 0x80000000U, 0x80000000U},
      // v_mad_f32__e64 / v_mad_legacy_f32__e64 lane 1106: 0 * +inf + 1.0.
      {0x00000000U, 0x7f800000U, 0x3f800000U, Legacy ? 0x3f800000U : 0xffc00000U,
       Legacy ? 0x3f800000U : 0xffc00000U},
      // lane 168: 0 * sNaN + 0 -> legacy +0, non-legacy sNaN (IEEE=0) / qNaN (IEEE=1).
      {0x00000000U, 0x7f800001U, 0x00000000U, Legacy ? 0x00000000U : 0x7f800001U,
       Legacy ? 0x00000000U : 0x7fc00001U},
      // lane 12: sNaN * 0 + 0 -> legacy +0, non-legacy sNaN (IEEE=0) / qNaN (IEEE=1).
      {0x7f800001U, 0x00000000U, 0x00000000U, Legacy ? 0x00000000U : 0x7f800001U,
       Legacy ? 0x00000000U : 0x7fc00001U},
      // lane 170: subnormal * sNaN + 0 -> input flush turns subnormal to 0 -> legacy +0.
      {0x00000001U, 0x7f800001U, 0x00000000U, Legacy ? 0x00000000U : 0x7f800001U,
       Legacy ? 0x00000000U : 0x7fc00001U},
      // lane 166: sNaN * qNaN + 0 -> first-NaN priority preserves sNaN under IEEE=0.
      {0x7f800001U, 0x7fc00000U, 0x00000000U, 0x7f800001U, 0x7fc00001U},
      // lane 179: qNaN * sNaN + 0 -> first-NaN priority picks A (qNaN).
      {0x7fc00000U, 0x7f800001U, 0x00000000U, 0x7fc00000U, 0x7fc00000U},
      // lane 2478: 0 * +inf + sNaN -> legacy passes C (sNaN/qNaN); non-legacy 0xffc00000.
      {0x00000000U, 0x7f800000U, 0x7f800001U, Legacy ? 0x7f800001U : 0xffc00000U,
       Legacy ? 0x7fc00001U : 0xffc00000U},
      // (-0.0) * 1.0 + (-0.0): legacy forces +0 product -> +0.0; non-legacy -> -0.0.
      {0x80000000U, 0x3f800000U, 0x80000000U, Legacy ? 0x00000000U : 0x80000000U,
       Legacy ? 0x00000000U : 0x80000000U},
      // Unconditional input and output subnormal flush (even when MODE requests preserve).
      {0x00800000U, 0x3f000000U, 0x00000001U, 0x00000000U, 0x00000000U},
      // RX 5700 XT, 2026-12-03 probe4_rdna1_mad_interp.hip, Probe 4A:
      // normal operands cancel to a subnormal final sum, which flushes to -0.
      {0x00800000U, 0x3f800000U, 0x80800001U, 0x80000000U, 0x80000000U},
      // Ordinary finite arithmetic with distinct values across lanes.
      {0x40490fdbU, 0x3fc00000U, 0xbf000000U, 0x4086cbe4U, 0x4086cbe4U},
  };
  constexpr int kNumWitness = int(sizeof(base_witnesses) / sizeof(base_witnesses[0]));

  Registers<4, Lanes> input;
  uint32_t expected_ieee0[Lanes], expected_ieee1[Lanes];
  for (int lane = 0; lane < Lanes; ++lane) {
    // Rotate witnesses across every lane so lane groups (0..7, 8..15, 16..31, 32..63)
    // and lane 63 receive non-uniform combinations of normal, special, and tiny inputs.
    const auto &w = base_witnesses[(lane * 5 + 3) % kNumWitness];
    input.v[0][lane] = w.a;
    input.v[1][lane] = w.b;
    input.v[2][lane] = w.c;
    input.v[3][lane] = 0xdead0000U | uint32_t(lane);
    expected_ieee0[lane] = w.ieee0;
    expected_ieee1[lane] = w.ieee1;
  }

  const auto cpus = supported_cpu_levels();
  for (uint64_t cpu : cpus) {
    for (uint64_t semantics : semantics_modes()) {
      for (bool ieee : {false, true}) {
        const uint64_t ieee_flag = ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0;
        const uint32_t *expected = ieee ? expected_ieee1 : expected_ieee0;
        for (int aliasing_offset : {0, 1, 2, 3}) {
          const Mask masks[] = {Mask(0), Mask(1), ~Mask(0), Mask(1) << (Lanes - 1),
                                Mask(0x5a5a5a5a5a5a5a5aULL)};
          for (Mask exec_mask : masks) {
            auto r = input;
            const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
            uint32_t state = 0x80000055U;
            const int status = call(cpu | semantics | ieee_flag, exec_mask, 0,
                                    r.v + aliasing_offset, &a, &b, &c, &state);
            ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
            r.expect_preserved(input, aliasing_offset, 1);
            for (int lane = 0; lane < Lanes; ++lane) {
              if (!((exec_mask >> lane) & 1)) {
                EXPECT_EQ(r.v[aliasing_offset][lane], input.v[aliasing_offset][lane]);
              } else if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
                expect_f32(r.v[aliasing_offset][lane], std::bit_cast<float>(expected[lane]),
                           semantics, /*atol=*/1e-6, /*rtol=*/1e-6);
              } else {
                EXPECT_EQ(r.v[aliasing_offset][lane], expected[lane])
                    << "cpu=" << cpu << " sem=" << semantics << " ieee=" << ieee
                    << " alias=" << aliasing_offset << " lane=" << lane;
              }
            }
            EXPECT_EQ(state, 0x80000055U);
          }
        }
      }
    }

    const uint64_t mode2 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;

    // v_madak_f32__k0 lanes 251 & 927 (c = pi = 0x40490fdb): unbounded-exponent
    // tininess flushes 0x3f7fffff * +-0x00800000 to +-0.0 in ALL 4 rounding modes
    // (including RU where post-packing flush would wrongly rescue +2^-126 and bump pi).
    for (int rounding = 0; rounding < 4; ++rounding) {
      for (bool ieee : {false, true}) {
        auto r = input;
        r.v[0][0] = 0x3f7fffffU;
        r.v[1][0] = 0x00800000U;
        r.v[2][0] = 0x40490fdbU;
        r.v[0][Lanes - 1] = 0x3f7fffffU;
        r.v[1][Lanes - 1] = 0x80800000U;
        r.v[2][Lanes - 1] = 0x40490fdbU;
        const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
        const Mask mask = Mask(1) | (Mask(1) << (Lanes - 1));
        ASSERT_EQ(
            call(mode2 | (uint64_t(rounding) << 24) | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0),
                 mask, 0, r.v + 3, &a, &b, &c, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0], 0x40490fdbU);
        EXPECT_EQ(r.v[3][Lanes - 1], 0x40490fdbU);
      }
    }

    // RX 5700 XT, 2026-12-03 probe4_rdna1_mad_interp.hip / out4_gfx1010.txt,
    // Probe 4A: 24-bit unbounded-exponent rounding rescues this tiny product
    // under RNE/RU, but not RD/RTZ. Guest denormals are preserved here.
    {
      for (int rounding = 0; rounding < 4; ++rounding) {
        for (bool ieee : {false, true}) {
          auto r = input;
          r.v[0][0] = 0x3f7ffffeU;
          r.v[1][0] = 0x00800001U;
          r.v[2][0] = 0;
          r.v[0][Lanes - 1] = 0x3f7ffffeU;
          r.v[1][Lanes - 1] = 0x00800001U;
          r.v[2][Lanes - 1] = 0x40490fdbU;
          const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
          const Mask mask = Mask(1) | (Mask(1) << (Lanes - 1));
          ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                             (uint64_t(rounding) << 24) |
                             (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0),
                         mask, 0, r.v + 3, &a, &b, &c, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[3][0], rounding < 2 ? 0x00800000U : 0U);
          EXPECT_EQ(r.v[3][Lanes - 1], rounding == 1 ? 0x40490fdcU : 0x40490fdbU);
          for (int lane = 1; lane < Lanes - 1; ++lane) {
            EXPECT_EQ(r.v[3][lane], input.v[3][lane]);
          }
        }
      }
    }

    // All 4 directed rounding modes on finite separate multiply + add:
    // 0x3f800001 * 0x3f800001 + (-1.0) -> RU gives 0x34c00000, RN/RD/RZ give 0x34800000;
    // exact cancellation 1.0 * 1.0 + (-1.0) -> -0.0 only under RD.
    for (int rounding = 0; rounding < 4; ++rounding) {
      auto r = input;
      r.v[0][0] = r.v[1][0] = 0x3f800001U;
      r.v[2][0] = 0xbf800000U;
      r.v[0][1] = r.v[1][1] = 0x3f800000U;
      r.v[2][1] = 0xbf800000U;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(call(mode2 | (uint64_t(rounding) << 24), Mask(3), 0, r.v + 3, &a, &b, &c, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], rounding == 1 ? 0x34c00000U : 0x34800000U);
      EXPECT_EQ(r.v[3][1], rounding == 2 ? 0x80000000U : 0x00000000U);
    }

    // OMOD (mul:2, mul:4, div:2) on gfx1010: active under IEEE=0 even when guest
    // MODE requests preserved output denormals (MODE=0xf0, FLUSH_OUTPUT clear),
    // and ignored under IEEE=1 even when output denormals are flushed (MODE=0x0).
    // Witnesses from hw2-gfx1010-ieee0 / hw2-gfx1010 v_mad_f32__{mul2,mul4,div2}:
    //   lane 74 (0x00800000 * 1 + 0), lane 78 (0x7f7fffff * 1 + 0),
    //   lane 267 (-0.0 * 1 + -0.0), lane 12 (0x7f800001 * 0 + 0).
    for (uint64_t omod : {RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_OMOD_4,
                          RJ_INTERNAL_ARITH_ALU_OMOD_HALF}) {
      for (bool ieee : {false, true}) {
        for (uint64_t denorm_flag : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
          for (int rounding : {0, 3}) {
            auto r = input;
            r.v[0][0] = 0x00800000U;
            r.v[1][0] = 0x3f800000U;
            r.v[2][0] = 0x00000000U;
            r.v[0][1] = 0x80800000U;
            r.v[1][1] = 0x3f800000U;
            r.v[2][1] = 0x00000000U;
            r.v[0][2] = 0x7f7fffffU;
            r.v[1][2] = 0x3f800000U;
            r.v[2][2] = 0x00000000U;
            r.v[0][3] = 0x80000000U;
            r.v[1][3] = 0x3f800000U;
            r.v[2][3] = 0x80000000U;
            r.v[0][4] = 0x7f800001U;
            r.v[1][4] = 0x3f800000U;
            r.v[2][4] = 0x00000000U;
            const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
            ASSERT_EQ(call(mode2 | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) | denorm_flag |
                               (uint64_t(rounding) << 24),
                           Mask(0x1f), omod, r.v + 3, &a, &b, &c, nullptr),
                      RJ_INTERNAL_ARITH_SUCCESS);
            const uint32_t exp_min = ieee                                   ? 0x00800000U
                                     : omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 ? 0x01000000U
                                     : omod == RJ_INTERNAL_ARITH_ALU_OMOD_4 ? 0x01800000U
                                                                            : 0x00000000U;
            const uint32_t exp_nmin = ieee                                   ? 0x80800000U
                                      : omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 ? 0x81000000U
                                      : omod == RJ_INTERNAL_ARITH_ALU_OMOD_4 ? 0x81800000U
                                                                             : 0x80000000U;
            const uint32_t exp_max = ieee                                      ? 0x7f7fffffU
                                     : omod == RJ_INTERNAL_ARITH_ALU_OMOD_HALF ? 0x7effffffU
                                     : rounding == 0                           ? 0x7f800000U
                                                                               : 0x7f7fffffU;
            // Active OMOD maps -0.0 -> +0.0; legacy already produces +0.0 for -0*1 + -0.
            const uint32_t exp_nzero = (Legacy || !ieee) ? 0x00000000U : 0x80000000U;
            const uint32_t exp_snan = ieee ? 0x7fc00001U : 0x7f800001U;
            EXPECT_EQ(r.v[3][0], exp_min);
            EXPECT_EQ(r.v[3][1], exp_nmin);
            EXPECT_EQ(r.v[3][2], exp_max);
            EXPECT_EQ(r.v[3][3], exp_nzero);
            EXPECT_EQ(r.v[3][4], exp_snan);
          }
        }
      }
    }

    // Source NEG on negative sNaN (v_mad_f32__neg0 lane 4176): sign flips before
    // IEEE=0 sNaN pass-through (0xffb983cb -> 0x7fb983cb) or IEEE=1 quieting (0x7ff983cb).
    for (bool ieee : {false, true}) {
      auto r = input;
      r.v[0][0] = 0xffb983cbU;
      r.v[1][0] = 0x41065eebU;
      r.v[2][0] = 0xc3064000U;
      const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
      ASSERT_EQ(call(mode2 | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0), Mask(1),
                     RJ_INTERNAL_ARITH_ALU_NEG_A, r.v + 3, &a, &b, &c, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], ieee ? 0x7ff983cbU : 0x7fb983cbU);
    }

    // CLAMP & DX10_CLAMP_OFF with sNaN under IEEE=0 and IEEE=1.
    for (bool ieee : {false, true}) {
      for (bool dx10_off : {false, true}) {
        auto r = input;
        r.v[0][0] = 0x7f800001U;
        r.v[1][0] = 0x3f800000U;
        r.v[2][0] = 0x00000000U;
        r.v[0][1] = 0xc0000000U;
        r.v[1][1] = 0x3f800000U;
        r.v[2][1] = 0x00000000U;
        r.v[0][2] = 0x40000000U;
        r.v[1][2] = 0x3f800000U;
        r.v[2][2] = 0x00000000U;
        const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
        ASSERT_EQ(call(mode2 | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                           (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0),
                       Mask(7), RJ_INTERNAL_ARITH_ALU_CLAMP, r.v + 3, &a, &b, &c, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0], !dx10_off ? 0x00000000U : ieee ? 0x7fc00001U : 0x7f800001U);
        EXPECT_EQ(r.v[3][1], 0x00000000U);
        EXPECT_EQ(r.v[3][2], 0x3f800000U);
      }
    }
  }

  const uint64_t supported = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                             RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_A |
                             RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
                             RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  expect_alu_invalid_flags<!Legacy>(
      [&](uint64_t flags, uint64_t modifiers) {
        return call(flags, Mask(0), modifiers, nullptr, nullptr, nullptr, nullptr, nullptr);
      },
      supported);
}
} // namespace

TEST(MadF32W32Gfx1010, HardwareRules) {
  check_gfx1010<32, false>(rj_internal_arith_v_mad_f32_w32_gfx1010);
}
TEST(MadF32W64Gfx1010, HardwareRules) {
  check_gfx1010<64, false>(rj_internal_arith_v_mad_f32_w64_gfx1010);
}
TEST(MadLegacyF32W32Gfx1010, HardwareRules) {
  check_gfx1010<32, true>(rj_internal_arith_v_mad_legacy_f32_w32_gfx1010);
}
TEST(MadLegacyF32W64Gfx1010, HardwareRules) {
  check_gfx1010<64, true>(rj_internal_arith_v_mad_legacy_f32_w64_gfx1010);
}

namespace {
template <int Lanes, typename Op> void check_routed_mac(Op op) {
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  constexpr unsigned last = Lanes - 1;
  constexpr Mask exec = Mask(1) << last;
  constexpr uint64_t shift = RJ_INTERNAL_ARITH_DPP16 |
                             (0x111ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                             RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (unsigned route : {0u, 1u, 2u}) {
        for (bool missing : {false, true}) {
          uint32_t a[Lanes]{}, b[Lanes]{}, output[Lanes]{};
          a[last - 1] = 0x3f800001;
          b[last] = 0x3f7ffffe;
          a[last] = 0x7f800123;
          output[last] = route == 2 ? 0xbf800000 : 0x7f800456;
          output[last - 1] = 0xdeadbeef;
          const uint32_t *src = a, *rhs = b, *acc = output;
          uint32_t *dst = output, sticky = 0x42;
          const uint64_t mods = shift | (route == 1   ? RJ_INTERNAL_ARITH_DPP_BOUND_CTRL
                                         : route == 2 ? RJ_INTERNAL_ARITH_DPP_FI
                                                      : 0);
          ASSERT_EQ(op(cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE, exec, mods, &dst, &src,
                       &rhs, &acc, missing ? nullptr : &sticky),
                    RJ_INTERNAL_ARITH_SUCCESS);
          for (uint64_t invalid :
               {shift | RJ_INTERNAL_ARITH_ALU_NEG_C, shift | RJ_INTERNAL_ARITH_ALU_OMOD_2,
                uint64_t(RJ_INTERNAL_ARITH_DPP8) | RJ_INTERNAL_ARITH_ALU_NEG_A}) {
            const uint32_t saved = output[last];
            EXPECT_EQ(op(cpu | semantics, exec, invalid, &dst, &src, &rhs, &acc, &sticky),
                      RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
            EXPECT_EQ(output[last], saved);
          }
          // BC=0 suppresses the write. BC=1 injects zero and quiets the old accumulator.
          // FI=1 reads the inactive multiplier; rounding its product before adding -1 gives zero.
          EXPECT_EQ(output[last], route == 0 ? 0x7f800456u : route == 1 ? 0x7fc00456u : 0u);
          EXPECT_EQ(output[last - 1], 0xdeadbeefu);
          EXPECT_EQ(sticky, 0x42u);
        }
      }
    }
  }
}
} // namespace

TEST(MadF32Gfx1010, RoutedMacUsesOriginalAccumulatorAndPreservesStatus) {
  check_routed_mac<32>(rj_internal_arith_v_mad_f32_w32_gfx1010);
  check_routed_mac<64>(rj_internal_arith_v_mad_f32_w64_gfx1010);
}
