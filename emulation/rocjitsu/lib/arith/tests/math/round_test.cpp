// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for rounding to integral values and rounding-related FP status.

#include "common/cpu.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "math/older_half_unary_test.h"
#include "math/unary_test.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_math.h"

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_trunc_f32_w32, 0, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_ceil_f32_w32, 1, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_rndne_f32_w32, 2, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_floor_f32_w32, 3, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_trunc_f32_w32_gfx12, 0,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_ceil_f32_w32_gfx12, 1,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_rndne_f32_w32_gfx12, 2,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_floor_f32_w32_gfx12, 3,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_trunc_f32_w64, 0, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_ceil_f32_w64, 1, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_rndne_f32_w64, 2, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_floor_f32_w64, 3, false,
                                                       0, true,
                                                       /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_trunc_f32_w64_gfx12, 0,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_ceil_f32_w64_gfx12, 1,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_rndne_f32_w64_gfx12, 2,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_floor_f32_w64_gfx12, 3,
                                                      false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_trunc_f16_w32, 0, false,
                                                      0, true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_ceil_f16_w32, 1, false, 0,
                                                      true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_rndne_f16_w32, 2, false,
                                                      0, true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_floor_f16_w32, 3, false,
                                                      0, true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_trunc_f16_w32_gfx12, 0,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_ceil_f16_w32_gfx12, 1,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_rndne_f16_w32_gfx12, 2,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_floor_f16_w32_gfx12, 3,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_trunc_f16_w64, 0, false,
                                                      0, true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_ceil_f16_w64, 1, false, 0,
                                                      true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_rndne_f16_w64, 2, false,
                                                      0, true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_floor_f16_w64, 3, false,
                                                      0, true,
                                                      /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathTruncF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_trunc_f16_w64_gfx12, 0,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathCeilF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_ceil_f16_w64_gfx12, 1,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRndneF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_rndne_f16_w64_gfx12, 2,
                                                     false, 0, true, /*integral_status=*/true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathFloorF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_floor_f16_w64_gfx12, 3,
                                                     false, 0, true, /*integral_status=*/true);
}

// Captured TRANS overflow ignores ROUND; integral OMOD still honors it.
TEST(MathOutputControls, OverflowAndSignalingNan) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    uint32_t a[32]{}, d[32]{};
    const uint32_t *source[] = {a};
    uint32_t *destination[] = {d};
    uint32_t status = 0;
    const auto exact = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    for (auto semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (auto call :
           {rj_internal_arith_v_rcp_f16_w32_gfx12, rj_internal_arith_v_exp_f16_w32_gfx12}) {
        a[0] = call == rj_internal_arith_v_rcp_f16_w32_gfx12 ? 0x0400 : 0x4b80; // EXP(15).
        ASSERT_EQ(call(cpu | semantics | RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 1,
                       RJ_INTERNAL_ARITH_ALU_OMOD_4, destination, source, &status),
                  0);
        EXPECT_EQ(d[0], 0x7c00U);
      }
    }
    a[0] = 0x42fe0000; // EXP(127), then multiply by two.
    ASSERT_EQ(rj_internal_arith_v_exp_f32_w32_gfx12(exact | RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 1,
                                                    RJ_INTERNAL_ARITH_ALU_OMOD_2, destination,
                                                    source, &status),
              0);
    EXPECT_EQ(d[0], 0x7f800000U);
    {
      a[0] = 0x7f7fffff;
      ASSERT_EQ(rj_internal_arith_v_trunc_f32_w32_gfx12(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 1,
                    RJ_INTERNAL_ARITH_ALU_OMOD_2, destination, source, &status),
                0);
      EXPECT_EQ(d[0], 0x7f7fffffU);
    }
    for (auto call :
         {rj_internal_arith_v_trunc_f32_w32, rj_internal_arith_v_ceil_f32_w32,
          rj_internal_arith_v_floor_f32_w32, rj_internal_arith_v_rndne_f32_w32,
          rj_internal_arith_v_frexp_mant_f32_w32, rj_internal_arith_v_rcp_iflag_f32_w32}) {
      for (auto ieee : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        a[0] = 0x7f800001;
        ASSERT_EQ(call(exact | ieee, 1, 0, destination, source, &status), 0);
        EXPECT_EQ(d[0], ieee ? 0x7fc00001U : 0x7f800001U);
      }
    }
    for (auto call : {rj_internal_arith_v_trunc_f16_w32, rj_internal_arith_v_ceil_f16_w32,
                      rj_internal_arith_v_floor_f16_w32, rj_internal_arith_v_rndne_f16_w32,
                      rj_internal_arith_v_frexp_mant_f16_w32}) {
      for (auto ieee : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        a[0] = 0x7c01;
        d[0] = 0;
        ASSERT_EQ(call(exact | ieee, 1, 0, destination, source, &status), 0);
        EXPECT_EQ(d[0], ieee ? 0x7e01U : 0x7c01U);
      }
    }
    for (auto call : {rj_internal_arith_v_fract_f32_w32, rj_internal_arith_v_fract_f16_w32}) {
      for (auto semantics : hardware_semantics()) {
        const bool half = call == rj_internal_arith_v_fract_f16_w32;
        a[0] = half ? 0x7c01 : 0x7f800001;
        d[0] = 0;
        ASSERT_EQ(call(cpu | semantics, 1, 0, destination, source, &status), 0);
        EXPECT_EQ(d[0], a[0]);
      }
    }
    a[0] = 0x813c;
    d[0] = 0;
    ASSERT_EQ(rj_internal_arith_v_sin_f16_w32_gfx12(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1,
                                                    RJ_INTERNAL_ARITH_ALU_OMOD_HALF, destination,
                                                    source, &status),
              0);
    EXPECT_EQ(d[0], 0x8000U);
  }
}

// Hardware RCP overflow ignores guest ROUND, unlike ordinary FP64 arithmetic.
TEST(MathOutputControls, DoubleReciprocalOverflow) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (auto call : {rj_internal_arith_v_rcp_f64_w32, rj_internal_arith_v_rcp_f64_w32_gfx12}) {
      uint32_t lo[32]{}, hi[32]{}, dlo[32]{}, dhi[32]{};
      const uint32_t *a[] = {lo, hi};
      uint32_t *d[] = {dlo, dhi};
      uint32_t status = 0;
      for (uint32_t sign : {0U, 0x80000000U}) {
        hi[0] = 0x00100000 | sign;
        for (auto rounding : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
          auto flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | rounding |
                       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
          ASSERT_EQ(call(flags, 1, RJ_INTERNAL_ARITH_ALU_OMOD_4, d, a, &status), 0);
          EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0],
                    (uint64_t(sign) << 32) | 0x7ff0000000000000ULL);
        }
      }
    }
  }
}

// Captured sine gates/scaling differ from cosine when denormals are preserved.
TEST(MathOutputControls, TrigDenormalScaling) {
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    {
      uint32_t input[32]{}, result[32]{};
      const uint32_t *a[] = {input};
      uint32_t *d[] = {result};
      input[0] = 0x3e800000; // 0.25 turns.
      ASSERT_EQ(rj_internal_arith_v_sin_f32_w32(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1,
                                                RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a, nullptr),
                0);
      EXPECT_EQ(result[0], 0x3f800000U);
      ASSERT_EQ(rj_internal_arith_v_sin_f32_w32(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                                                    RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                                1, RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a, nullptr),
                0);
      EXPECT_EQ(result[0], 0x40000000U);
      for (uint32_t bits : {0x00100000U, 0x80100000U}) {
        input[0] = bits;
        ASSERT_EQ(rj_internal_arith_v_sin_f32_w32_gfx12(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1,
                                                        RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a,
                                                        nullptr),
                  0);
        EXPECT_EQ(result[0], 0U);
        ASSERT_EQ(rj_internal_arith_v_cos_f32_w32(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1,
                                                  RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a, nullptr),
                  0);
        EXPECT_EQ(result[0], 0x40000000U);
      }
    }
  }
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathTruncF16W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, true>(
      rj_internal_arith_v_trunc_f16_w32_gfx942, 0);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathTruncF16W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, true>(
      rj_internal_arith_v_trunc_f16_w64_gfx942, 0);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathTruncF32W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, false>(
      rj_internal_arith_v_trunc_f32_w32_gfx942, 0);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathTruncF32W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, false>(
      rj_internal_arith_v_trunc_f32_w64_gfx942, 0);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathCeilF16W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, true>(
      rj_internal_arith_v_ceil_f16_w32_gfx942, 1);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathCeilF16W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, true>(
      rj_internal_arith_v_ceil_f16_w64_gfx942, 1);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathCeilF32W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, false>(
      rj_internal_arith_v_ceil_f32_w32_gfx942, 1);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathCeilF32W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, false>(
      rj_internal_arith_v_ceil_f32_w64_gfx942, 1);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathRndneF16W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, true>(
      rj_internal_arith_v_rndne_f16_w32_gfx942, 2);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathRndneF16W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, true>(
      rj_internal_arith_v_rndne_f16_w64_gfx942, 2);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathRndneF32W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, false>(
      rj_internal_arith_v_rndne_f32_w32_gfx942, 2);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathRndneF32W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, false>(
      rj_internal_arith_v_rndne_f32_w64_gfx942, 2);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathFloorF16W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, true>(
      rj_internal_arith_v_floor_f16_w32_gfx942, 3);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathFloorF16W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, true>(
      rj_internal_arith_v_floor_f16_w64_gfx942, 3);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathFloorF32W32Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<32, false>(
      rj_internal_arith_v_floor_f32_w32_gfx942, 3);
}

// Share the arithmetic contract while checking the CDNA NaN-policy difference.
TEST(MathFloorF32W64Gfx942, Arithmetic) {
  rocjitsu::arith::test::check_cdna_integral_unary<64, false>(
      rj_internal_arith_v_floor_f32_w64_gfx942, 3);
}

TEST(MathIntegralF32Legacy, Arithmetic) {
  using Function32 =
      int (*)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *, uint32_t *);
  using Function64 =
      int (*)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *, uint32_t *);
  const Function32 wave32[] = {
      rj_internal_arith_v_trunc_f32_w32_gfx908, rj_internal_arith_v_ceil_f32_w32_gfx908,
      rj_internal_arith_v_rndne_f32_w32_gfx908, rj_internal_arith_v_floor_f32_w32_gfx908};
  const Function64 wave64[] = {
      rj_internal_arith_v_trunc_f32_w64_gfx908, rj_internal_arith_v_ceil_f32_w64_gfx908,
      rj_internal_arith_v_rndne_f32_w64_gfx908, rj_internal_arith_v_floor_f32_w64_gfx908};
  // The inherited model agrees with fixed-direction rounding and always quiets NaNs.
  const uint32_t source[] = {0x3fc00000, 0xbfc00000, 0x40200000, 0xc0200000,
                             1,          0x80000001, 0x7f812345, 0xff812345};
  const uint32_t expected[][8] = {
      {0x3f800000, 0xbf800000, 0x40000000, 0xc0000000, 0, 0x80000000, 0x7fc12345, 0xffc12345},
      {0x40000000, 0xbf800000, 0x40400000, 0xc0000000, 0x3f800000, 0x80000000, 0x7fc12345,
       0xffc12345},
      {0x40000000, 0xc0000000, 0x40000000, 0xc0000000, 0, 0x80000000, 0x7fc12345, 0xffc12345},
      {0x3f800000, 0xc0000000, 0x40000000, 0xc0400000, 0, 0xbf800000, 0x7fc12345, 0xffc12345}};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (int lanes : {32, 64}) {
      for (int op = 0; op < 4; ++op) {
        for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
          SCOPED_TRACE(::testing::Message()
                       << cpu << ':' << lanes << ':' << op << ':' << semantics);
          uint32_t input[64], output[64];
          for (int lane = 0; lane < lanes; ++lane) {
            input[lane] = source[lane % 8];
            output[lane] = 0xdeadbeef;
          }
          const uint32_t *a = input;
          uint32_t *d = output, status = 0x100;
          const uint64_t exec_mask = (lanes == 64 ? ~0ULL : 0xffffffffULL) & 0x80000003fffffffeULL;
          const int error =
              lanes == 32 ? wave32[op](cpu | semantics, uint32_t(exec_mask), 0, &d, &a, &status)
                          : wave64[op](cpu | semantics, exec_mask, 0, &d, &a, &status);
          const bool strict =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
          ASSERT_EQ(error, strict ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                                  : RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, 0x100U);
          for (int lane = 0; lane < lanes; ++lane) {
            const bool written = !strict && (exec_mask >> lane & 1);
            if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE && written) {
              rocjitsu::arith::test::expect_f32(
                  output[lane], std::bit_cast<float>(expected[op][lane % 8]), semantics,
                  /*atol=*/1e-6, /*rtol=*/1e-6);
            } else {
              EXPECT_EQ(output[lane], written ? expected[op][lane % 8] : 0xdeadbeefU) << lane;
            }
          }
        }
      }
    }
  }
}

TEST(MathRoundF32, DirectedOmodOverflow) {
  using namespace rocjitsu::arith::test;
  for (uint64_t semantics :
       {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
    for (auto call :
         {rj_internal_arith_v_trunc_f32_w32_gfx12, rj_internal_arith_v_ceil_f32_w32_gfx12,
          rj_internal_arith_v_rndne_f32_w32_gfx12, rj_internal_arith_v_floor_f32_w32_gfx12}) {
      for (uint64_t cpu : supported_cpu_levels()) {
        for (uint64_t rounding = 0; rounding < 4; ++rounding) {
          for (uint64_t mode : {RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_OMOD_4}) {
            Registers<2, 32> values{};
            values.v[0][0] = 0x7f7fffffU;
            values.v[0][1] = 0xff7fffffU;
            const uint64_t flags = cpu | semantics | (rounding << 24);
            ASSERT_EQ(call(flags, 3, mode, values.v + 1, values.v, nullptr),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(values.v[1][0], rounding == 0 || rounding == 1 ? 0x7f800000U : 0x7f7fffffU)
                << cpu << ':' << rounding << ':' << mode;
            EXPECT_EQ(values.v[1][1], rounding == 0 || rounding == 2 ? 0xff800000U : 0xff7fffffU)
                << cpu << ':' << rounding << ':' << mode;
          }
        }
      }
    }
  }
}
