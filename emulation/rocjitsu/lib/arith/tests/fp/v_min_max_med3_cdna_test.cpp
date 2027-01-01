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
  check_selection<Width, Lanes, 3, /*Packed=*/false, /*ReportsOrdinary=*/Gfx950>(
      call, [=](double x, double y, double z) {
        auto pick = [](double a, double b, bool maximum) {
          return select_fp(a, b, maximum, false);
        };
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
    check_selection_omod_nan<Width, 3, Gfx950>(call);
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
  check_selection<32, Lanes, 3, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      call, [=](double x, double y, double z) {
        return select_fp(select_fp(x, y, maximum, true), z, maximum, true);
      });
  // MI350X values for every IEEE x DX10_CLAMP x FP32-denormal MODE and every OMOD: minimum3 /
  // maximum3 of (1, 2, 3) are 1 / 3; CLAMP maps (2, 3, 4) to 1, (-1, -2, -3) to +0, and
  // (sNaN 0x7f800001, 2, 3) to +0 under DX10_CLAMP or 0x7fc00001 without it. TRAPSTS reports
  // INVALID on lane 3 when DX10_CLAMP and CLAMP are inactive, regardless of encoded OMOD.
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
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
              const bool report =
                  semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
              uint32_t status = 0x80U;
              ASSERT_EQ(
                  call(flags, 15, omod, r.v[3], r.v[0], r.v[1], r.v[2], report ? &status : nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(r.v[3][0], maximum ? 0x40400000U : 0x3f800000U);
              EXPECT_EQ(r.v[3][1], maximum ? 0x40800000U : 0x40000000U);
              EXPECT_EQ(r.v[3][2], maximum ? 0xbf800000U : 0xc0400000U);
              EXPECT_EQ(r.v[3][3], 0x7fc00001U);
              EXPECT_EQ(status,
                        0x80U |
                            (report && preserve_nan ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0U));
              status = 0x80U;
              ASSERT_EQ(call(flags, 15, omod | RJ_INTERNAL_ARITH_ALU_CLAMP, r.v[3], r.v[0], r.v[1],
                             r.v[2], report ? &status : nullptr),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(r.v[3][0], 0x3f800000U);
              EXPECT_EQ(r.v[3][1], 0x3f800000U);
              EXPECT_EQ(r.v[3][2], 0U);
              EXPECT_EQ(r.v[3][3], preserve_nan ? 0x7fc00001U : 0U);
              EXPECT_EQ(status, 0x80U);
            }
          }
        }
      }
    }
  }
  Registers<4, Lanes> r;
  uint32_t status = 0x80U;
  EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1,
                 RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  constexpr uint64_t dpp8 =
      RJ_INTERNAL_ARITH_DPP8 | (0x53977ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT);
  EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1, dpp8, r.v[3],
                 r.v[0], r.v[1], r.v[2], &status),
            RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
  EXPECT_EQ(status, 0x80U);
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

// MI350X does not gate stage-1 INPUT_DENORM on C for V_MINIMUM3/MAXIMUM3_F32 (unlike GFX12), and
// ignores OMOD for TRAPSTS on propagating ternary selection while OMOD mutes legacy MIN3/MAX3/MED3.
TEST(FpCdnaTernarySelection, Gfx950TrapstsUngatedPropagatingAndLegacy) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    Registers<4, 64> r;
    // (-0.5, -max_subnorm, -sNaN) -> quieted C, INVALID | INPUT_DENORM (0x03), even under mul:2.
    r.v[0][0] = 0xbf000000U;
    r.v[1][0] = 0x807fffffU;
    r.v[2][0] = 0xff800042U;
    // (1.0, min_subnorm, +inf) -> +inf on MAXIMUM3, still raises INPUT_DENORM (0x02) on gfx950.
    r.v[0][1] = 0x3f800000U;
    r.v[1][1] = 0x00000001U;
    r.v[2][1] = 0x7f800000U;
    for (auto fn : {rj_internal_arith_v_minimum3_f32_w32_gfx950,
                    rj_internal_arith_v_maximum3_f32_w32_gfx950}) {
      for (uint64_t mod : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
        uint32_t status = 0x40U;
        ASSERT_EQ(fn(flags, 1U, mod, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0], 0xffc00042U);
        EXPECT_EQ(status, 0x43U);
      }
      uint32_t status = 0x40U;
      ASSERT_EQ(fn(flags, 2U, 0, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x42U);
    }

    // Legacy MIN3/MAX3 raise staged INPUT_DENORM | INVALID (0x03) when a finite subnormal stage-1
    // pair meets sNaN in src2 under DX10_CLAMP_OFF (muted by OMOD_2), whereas MI350X MED3_F16/F32
    // reports INVALID only (0x01) whenever any source is NaN (w5_p1_valu_sel_cmp m2f0_d3_rne).
    uint32_t status = 0x40U;
    ASSERT_EQ(rj_internal_arith_v_min3_f32_w64_gfx950(flags, 1ULL, 0, r.v[3], r.v[0], r.v[1],
                                                      r.v[2], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x43U);
    status = 0x40U;
    ASSERT_EQ(rj_internal_arith_v_min3_f32_w64_gfx950(flags, 1ULL, RJ_INTERNAL_ARITH_ALU_OMOD_2,
                                                      r.v[3], r.v[0], r.v[1], r.v[2], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x40U);

    r.v[0][0] = 0x3f800000U;
    r.v[1][0] = 0x00000001U;
    r.v[2][0] = 0x7f800001U;
    const uint64_t mode_2f0 = flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
    for (uint64_t mod :
         {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
          uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF), uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP)}) {
      status = 0x40U;
      ASSERT_EQ(rj_internal_arith_v_min3_f32_w64_gfx950(mode_2f0, 1ULL, mod, r.v[3], r.v[0], r.v[1],
                                                        r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, mod == 0 ? 0x43U : 0x40U);
      status = 0x40U;
      ASSERT_EQ(rj_internal_arith_v_minimum3_f32_w64_gfx950(mode_2f0, 1ULL, mod, r.v[3], r.v[0],
                                                            r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, (mod & RJ_INTERNAL_ARITH_ALU_CLAMP) ? 0x40U : 0x43U);
    }
    for (uint64_t ieee : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
      status = 0x40U;
      ASSERT_EQ(rj_internal_arith_v_med3_f32_w64_gfx950(flags | ieee, 1ULL, 0, r.v[3], r.v[0],
                                                        r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], ieee ? 0x7fc00001U : 0x00000001U);
      EXPECT_EQ(status, 0x41U);
    }
    status = 0x40U;
    ASSERT_EQ(rj_internal_arith_v_med3_f32_w64_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE, 1ULL,
                                                      RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3], r.v[0],
                                                      r.v[1], r.v[2], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x40U);

    // Stage-1 (sNaN, min_subnormal) with finite src2 raises INVALID only at IEEE=1 (0x41), and
    // INVALID | INPUT_DENORM at IEEE=0 (0x43) when stage 1 selects the subnormal into stage 2.
    r.v[0][0] = 0x7c01U;
    r.v[1][0] = 0x0001U;
    r.v[2][0] = 0x3c00U;
    for (uint64_t ieee : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
      r.v[3][0] = 0xdead0000U;
      status = 0x40U;
      ASSERT_EQ(rj_internal_arith_v_min3_f16_w64_gfx950(flags | ieee, 1ULL, 0, r.v[3], r.v[0],
                                                        r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], 0xdead0000U | (ieee ? 0x3c00U : 0x0001U));
      EXPECT_EQ(status, ieee ? 0x41U : 0x43U);
    }

    r.v[0][0] = 0x3c00U;
    r.v[1][0] = 0x0001U;
    r.v[2][0] = 0x7c01U;
    for (uint64_t ieee : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
      r.v[3][0] = 0xdead0000U;
      status = 0x40U;
      ASSERT_EQ(rj_internal_arith_v_med3_f16_w64_gfx950(flags | ieee, 1ULL, 0, r.v[3], r.v[0],
                                                        r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], 0xdead0000U | (ieee ? 0x7e01U : 0x0001U));
      EXPECT_EQ(status, 0x41U); // MED3 requires all three finite for INPUT_DENORM.
    }
    r.v[2][0] = 0x4000U;
    status = 0x40U;
    ASSERT_EQ(rj_internal_arith_v_med3_f16_w64_gfx950(flags, 1ULL, 0, r.v[3], r.v[0], r.v[1],
                                                      r.v[2], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x42U);

    // Distinct sNaN payloads under mode-3 OMOD (mul:2 and div:2): _gfx950 selects the first sNaN
    // (0x7c01) at IEEE=0, while at IEEE=1 stage 1 quiets 0x7c01 to 0x7e01 so stage 2 prioritizes
    // sNaN 0x7c03 -> 0x7e03, muting TRAPSTS in both modes across all CPU levels.
    r.v[0][0] = 0x7c01U;
    r.v[1][0] = 0x7c02U;
    r.v[2][0] = 0x7c03U;
    for (uint64_t ieee : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
      const uint32_t expected_f16 = 0xdead0000U | (ieee ? 0x7e03U : 0x7c01U);
      for (uint64_t mod :
           {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
        for (auto fn32 :
             {rj_internal_arith_v_min3_f16_w32_gfx950, rj_internal_arith_v_max3_f16_w32_gfx950,
              rj_internal_arith_v_med3_f16_w32_gfx950}) {
          r.v[3][0] = 0xdead0000U;
          status = 0x40U;
          ASSERT_EQ(fn32(flags | ieee, 1U, mod, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[3][0], expected_f16);
          EXPECT_EQ(status, 0x40U);
        }
        for (auto fn64 :
             {rj_internal_arith_v_min3_f16_w64_gfx950, rj_internal_arith_v_max3_f16_w64_gfx950,
              rj_internal_arith_v_med3_f16_w64_gfx950}) {
          r.v[3][0] = 0xdead0000U;
          status = 0x40U;
          ASSERT_EQ(fn64(flags | ieee, 1ULL, mod, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[3][0], expected_f16);
          EXPECT_EQ(status, 0x40U);
        }
      }
    }

    // Uncaptured mul:4 (OMOD_4) rejects mode 3 across all 12 _gfx950 MIN3/MAX3/MED3 entry points,
    // preserving destination and TRAPSTS, while propagating MINIMUM3/MAXIMUM3 ignores OMOD_4.
    r.v[0][0] = 0x3f800000U;
    r.v[1][0] = 0x00000001U;
    r.v[2][0] = 0x7f800001U;
    for (auto fn32 :
         {rj_internal_arith_v_min3_f32_w32_gfx950, rj_internal_arith_v_max3_f32_w32_gfx950,
          rj_internal_arith_v_med3_f32_w32_gfx950, rj_internal_arith_v_min3_f16_w32_gfx950,
          rj_internal_arith_v_max3_f16_w32_gfx950, rj_internal_arith_v_med3_f16_w32_gfx950}) {
      r.v[3][0] = 0xdeadbeefU;
      status = 0x80U;
      EXPECT_EQ(fn32(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE, 1U, RJ_INTERNAL_ARITH_ALU_OMOD_4,
                     r.v[3], r.v[0], r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(r.v[3][0], 0xdeadbeefU);
      EXPECT_EQ(status, 0x80U);
    }
    for (auto fn64 :
         {rj_internal_arith_v_min3_f32_w64_gfx950, rj_internal_arith_v_max3_f32_w64_gfx950,
          rj_internal_arith_v_med3_f32_w64_gfx950, rj_internal_arith_v_min3_f16_w64_gfx950,
          rj_internal_arith_v_max3_f16_w64_gfx950, rj_internal_arith_v_med3_f16_w64_gfx950}) {
      r.v[3][0] = 0xdeadbeefU;
      status = 0x80U;
      EXPECT_EQ(fn64(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE, 1ULL, RJ_INTERNAL_ARITH_ALU_OMOD_4,
                     r.v[3], r.v[0], r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(r.v[3][0], 0xdeadbeefU);
      EXPECT_EQ(status, 0x80U);
    }
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_minimum3_f32_w64_gfx950(flags | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                                          1ULL, RJ_INTERNAL_ARITH_ALU_OMOD_4,
                                                          r.v[3], r.v[0], r.v[1], r.v[2], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[3][0], 0x7fc00001U);
    EXPECT_EQ(status, 0x83U);
  }
}
