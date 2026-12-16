// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CDNA three-source selection: shared arithmetic/API checks plus the inherited
// second-NaN priority and MED3's numerical equality of opposite-signed zeros.

#include "common/cpu.h"
#include "common/registers.h"
#include "fp/reference.h"
#include "fp/selection_test.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <cmath>
#include <gtest/gtest.h>
#include <stdint.h>

namespace {
// Exercise modifiers, EXEC, aliases and selected legacy encoding differences.
template <int Width, int Lanes, bool Gfx950 = false, class Call>
void check(Call call, int operation) {
  using namespace rocjitsu::arith::test;
  check_selection<Width, Lanes, 3>(call, [=](double x, double y, double z) {
    auto pick = [](double a, double b, bool maximum) { return select_fp(a, b, maximum, false); };
    if (operation != 2) {
      return pick(pick(x, y, operation == 1), z, operation == 1);
    }
    if (std::isnan(x) || std::isnan(y) || std::isnan(z)) {
      return pick(pick(x, y, false), z, false);
    }
    if constexpr (Gfx950) {
      return pick(pick(x, y, false), pick(pick(x, y, true), z, false), true);
    }
    double largest = pick(pick(x, y, true), z, true);
    return largest == x ? pick(y, z, true) : largest == y ? pick(x, z, true) : pick(x, y, true);
  });
  constexpr uint64_t sign = 1ULL << (Width - 1);
  constexpr uint64_t infinity = Width == 16 ? 0x7c00ULL : 0x7f800000ULL;
  constexpr uint64_t quiet = Width == 16 ? 0x0200ULL : 0x00400000ULL;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool ieee : {false, true}) {
      Registers<8, Lanes> r;
      // The first lane distinguishes CDNA3's median zero tie from CDNA4/RDNA's.
      write_fp(r.v, 0, Width, sign);
      write_fp(r.v + 2, 0, Width, 0);
      write_fp(r.v + 4, 0, Width, sign);
      for (int source = 0; source < 3; ++source) {
        write_fp(r.v + source * 2, 1, Width, infinity | quiet | (source + 1));
        write_fp(r.v + source * 2, 2, Width, infinity | (source + 1));
      }
      uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                       (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
      ASSERT_EQ(call(flags, 7, 0, r.v[6], r.v[0], r.v[2], r.v[4], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 6, 0, Width),
                Gfx950 ? (operation == 1 ? 0 : sign) : (operation == 0 ? sign : 0));
      EXPECT_EQ(read_fp(r.v + 6, 1, Width), infinity | quiet | (Gfx950 ? 1 : 3));
      EXPECT_EQ(read_fp(r.v + 6, 2, Width),
                infinity | (ieee ? quiet : 0) | (Gfx950 && !ieee ? 1 : 3));
    }
  }
  if constexpr (Lanes == 32) {
    check_selection_omod<Width, 3>(call);
    check_selection_omod_nan<Width, 3>(call);
  }
}
} // namespace

TEST(FpCdnaTernarySelection, F16Wave32) {
  check<16, 32>(rj_internal_arith_v_min3_f16_w32_gfx942, 0);
  check<16, 32>(rj_internal_arith_v_max3_f16_w32_gfx942, 1);
  check<16, 32>(rj_internal_arith_v_med3_f16_w32_gfx942, 2);
}

TEST(FpCdnaTernarySelection, F16Wave64) {
  check<16, 64>(rj_internal_arith_v_min3_f16_w64_gfx942, 0);
  check<16, 64>(rj_internal_arith_v_max3_f16_w64_gfx942, 1);
  check<16, 64>(rj_internal_arith_v_med3_f16_w64_gfx942, 2);
}

TEST(FpCdnaTernarySelection, F32Wave32) {
  check<32, 32>(rj_internal_arith_v_min3_f32_w32_gfx942, 0);
  check<32, 32>(rj_internal_arith_v_max3_f32_w32_gfx942, 1);
  check<32, 32>(rj_internal_arith_v_med3_f32_w32_gfx942, 2);
}

TEST(FpCdnaTernarySelection, F32Wave64) {
  check<32, 64>(rj_internal_arith_v_min3_f32_w64_gfx942, 0);
  check<32, 64>(rj_internal_arith_v_max3_f32_w64_gfx942, 1);
  check<32, 64>(rj_internal_arith_v_med3_f32_w64_gfx942, 2);
}

TEST(FpCdnaTernarySelection, F16Wave32Gfx950) {
  check<16, 32, true>(rj_internal_arith_v_min3_f16_w32_gfx950, 0);
  check<16, 32, true>(rj_internal_arith_v_max3_f16_w32_gfx950, 1);
  check<16, 32, true>(rj_internal_arith_v_med3_f16_w32_gfx950, 2);
}

TEST(FpCdnaTernarySelection, F16Wave64Gfx950) {
  check<16, 64, true>(rj_internal_arith_v_min3_f16_w64_gfx950, 0);
  check<16, 64, true>(rj_internal_arith_v_max3_f16_w64_gfx950, 1);
  check<16, 64, true>(rj_internal_arith_v_med3_f16_w64_gfx950, 2);
}

TEST(FpCdnaTernarySelection, F32Wave32Gfx950) {
  check<32, 32, true>(rj_internal_arith_v_min3_f32_w32_gfx950, 0);
  check<32, 32, true>(rj_internal_arith_v_max3_f32_w32_gfx950, 1);
  check<32, 32, true>(rj_internal_arith_v_med3_f32_w32_gfx950, 2);
}

TEST(FpCdnaTernarySelection, F32Wave64Gfx950) {
  check<32, 64, true>(rj_internal_arith_v_min3_f32_w64_gfx950, 0);
  check<32, 64, true>(rj_internal_arith_v_max3_f32_w64_gfx950, 1);
  check<32, 64, true>(rj_internal_arith_v_med3_f32_w64_gfx950, 2);
}

namespace {
// Propagating selection keeps the first NaN and honors CLAMP. MI350X ignores OMOD in every MODE.
template <int Lanes, class Call> void check_propagating(Call call, bool maximum) {
  using namespace rocjitsu::arith::test;
  check_selection<32, Lanes, 3>(call, [=](double x, double y, double z) {
    return select_fp(select_fp(x, y, maximum, true), z, maximum, true);
  });
  // MI350X values for every IEEE x DX10_CLAMP x FP32-denormal MODE and every OMOD: minimum3 /
  // maximum3 of (1, 2, 3) are 1 / 3; CLAMP maps (2, 3, 4) to 1, (-1, -2, -3) to +0, and
  // (sNaN 0x7f800001, 2, 3) to +0 under DX10_CLAMP or 0x7fc00001 without it.
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (bool ieee : {false, true}) {
        for (bool flush : {false, true}) {
          for (bool preserve_nan : {false, true}) {
            for (uint64_t omod : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
                                  uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4),
                                  uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
              uint64_t flags = cpu | semantics | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                               (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                                      : 0) |
                               (preserve_nan ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
              constexpr uint32_t sources[3][4] = {
                  {0x3f800000U, 0x40000000U, 0xbf800000U, 0x7f800001U},
                  {0x40000000U, 0x40400000U, 0xc0000000U, 0x40000000U},
                  {0x40400000U, 0x40800000U, 0xc0400000U, 0x40400000U}};
              Registers<4, Lanes> r;
              for (int source = 0; source < 3; ++source) {
                for (int lane = 0; lane < 4; ++lane) {
                  r.v[source][lane] = sources[source][lane];
                }
              }
              ASSERT_EQ(call(flags, 15, omod, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(r.v[3][0], maximum ? 0x40400000U : 0x3f800000U);
              EXPECT_EQ(r.v[3][1], maximum ? 0x40800000U : 0x40000000U);
              EXPECT_EQ(r.v[3][2], maximum ? 0xbf800000U : 0xc0400000U);
              EXPECT_EQ(r.v[3][3], 0x7fc00001U);
              ASSERT_EQ(call(flags, 15, omod | RJ_INTERNAL_ARITH_ALU_CLAMP, r.v[3], r.v[0], r.v[1],
                             r.v[2], nullptr),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(r.v[3][0], 0x3f800000U);
              EXPECT_EQ(r.v[3][1], 0x3f800000U);
              EXPECT_EQ(r.v[3][2], 0U);
              EXPECT_EQ(r.v[3][3], preserve_nan ? 0x7fc00001U : 0U);
            }
          }
        }
      }
    }
  }
  // FP status reporting is not modeled for these instructions.
  Registers<4, Lanes> r;
  EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1,
                 RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
            RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
}
} // namespace

TEST(FpCdnaTernarySelection, PropagatingF32Wave32) {
  check_propagating<32>(rj_internal_arith_v_minimum3_f32_w32_gfx950, false);
  check_propagating<32>(rj_internal_arith_v_maximum3_f32_w32_gfx950, true);
}

TEST(FpCdnaTernarySelection, PropagatingF32Wave64) {
  check_propagating<64>(rj_internal_arith_v_minimum3_f32_w64_gfx950, false);
  check_propagating<64>(rj_internal_arith_v_maximum3_f32_w64_gfx950, true);
}
