// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for reciprocal, reciprocal-square-root, and square-root entry points.

#include "math/older_half_unary_test.h"
#include "math/unary_test.h"
#include "rj_arith/detail/rj_arith_math.h"

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_arith_v_sqrt_f32_w32, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_arith_v_rcp_f32_w32, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_arith_v_rsq_f32_w32, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_arith_v_sqrt_f32_w32_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_arith_v_rcp_f32_w32_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_arith_v_rsq_f32_w32_gfx12, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_arith_v_sqrt_f32_w64, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_arith_v_rcp_f32_w64, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_arith_v_rsq_f32_w64, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_arith_v_sqrt_f32_w64_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_arith_v_rcp_f32_w64_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_arith_v_rsq_f32_w64_gfx12, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_arith_v_sqrt_f16_w32, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_arith_v_rcp_f16_w32, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_arith_v_rsq_f16_w32, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_arith_v_sqrt_f16_w32_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_arith_v_rcp_f16_w32_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_arith_v_rsq_f16_w32_gfx12, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_arith_v_sqrt_f16_w64, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_arith_v_rcp_f16_w64, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_arith_v_rsq_f16_w64, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_arith_v_sqrt_f16_w64_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_arith_v_rcp_f16_w64_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_arith_v_rsq_f16_w64_gfx12, 6);
}

// Inherited half mappings share selected-half aliasing and qualification checks.
TEST(MathOlderHalfRoots, Arithmetic) {
  rocjitsu::arith::test::check_older_half_unary<32>(rj_arith_v_rcp_f16_w32_gfx908, 5);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_arith_v_rcp_f16_w64_gfx908, 5);
  rocjitsu::arith::test::check_older_half_unary<32>(rj_arith_v_rsq_f16_w32_gfx908, 6);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_arith_v_rsq_f16_w64_gfx908, 6);
  rocjitsu::arith::test::check_older_half_unary<32>(rj_arith_v_sqrt_f16_w32_gfx908, 7);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_arith_v_sqrt_f16_w64_gfx908, 7);
}

// gfx1201 hardware-verified status for v_sqrt_f32: sNaN and negative normal/inf raise INV;
// negative subnormal flushes without INV; positive non-exact normal raises INX unless OMOD/CLAMP.
TEST(MathSqrtF32Gfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t input;
    uint32_t mode;
    uint32_t causes;
  } cases[] = {
      {0x40800000U, 0, 0},
      {0x40000000U, 0, RJ_ARITH_EXCEPTION_INEXACT},
      {0x40000000U, RJ_ARITH_ALU_OMOD_2, 0},
      {0x40000000U, RJ_ARITH_ALU_CLAMP, 0},
      {0x80000001U, 0, 0},
      {0xc0800000U, 0, RJ_ARITH_EXCEPTION_INVALID},
      {0xc0800000U, RJ_ARITH_ALU_CLAMP, 0},
      {0x7f800001U, 0, RJ_ARITH_EXCEPTION_INVALID},
      {0x7fc00000U, 0, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_ARITH_SEMANTICS_COMPATIBILITY, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (const auto &sample : cases) {
        Registers<2, 32> r;
        r.v[0][0] = sample.input;
        uint32_t status = 0x80U;
        ASSERT_EQ(
            rj_arith_v_sqrt_f32_w32_gfx12(cpu | semantics, 1U, sample.mode, r.v + 1, r.v, &status),
            RJ_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x80U | sample.causes);
      }
    }
  }
}

// IEEE disables numerical scaling on pre-GFX12 RDNA. Its encoded OMOD still disables all causes.
TEST(MathSqrtF32, EncodedControlsAndCdnaIsolation) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (auto call :
         {rj_arith_v_sqrt_f32_w32_gfx10, rj_arith_v_sqrt_f32_w32, rj_arith_v_sqrt_f32_w32_gfx12}) {
      const bool gfx12 = call == rj_arith_v_sqrt_f32_w32_gfx12;
      for (uint64_t semantics :
           {RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, RJ_ARITH_SEMANTICS_COMPATIBILITY}) {
        for (bool dx10_off : {false, true}) {
          if (gfx12 && dx10_off) {
            continue;
          }
          const uint64_t flags =
              cpu | semantics | RJ_ARITH_FP_IEEE_MODE | (dx10_off ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0);
          for (uint32_t modifier : {0U, RJ_ARITH_ALU_OMOD_2, RJ_ARITH_ALU_CLAMP}) {
            Registers<2, 32> r;
            r.v[0][0] = 0x40000000U;
            r.v[0][1] = 0x7f800001U;
            r.v[0][2] = 0x80000001U;
            uint32_t status = 0x80U;
            ASSERT_EQ(call(flags, 7, modifier, r.v, r.v, &status), RJ_ARITH_SUCCESS);
            const uint32_t causes = modifier == RJ_ARITH_ALU_CLAMP || (!gfx12 && !dx10_off) ? 0
                                    : modifier == RJ_ARITH_ALU_OMOD_2 ? (gfx12 ? 1U : 0U)
                                                                      : 0x21U;
            EXPECT_EQ(status, 0x80U | causes);
            EXPECT_EQ(r.v[0][0], modifier == RJ_ARITH_ALU_CLAMP ? 0x3f800000U
                                 : gfx12 && modifier            ? 0x403504f3U
                                                                : 0x3fb504f3U);
          }
        }
      }
    }
    for (auto call : {rj_arith_v_sqrt_f32_w32_gfx942, rj_arith_v_sqrt_f32_w32_gfx950,
                      rj_arith_v_sqrt_f32_w32_gfx1250}) {
      Registers<2, 32> r;
      r.v[0][0] = 0x80000001U;
      r.v[0][1] = 0x40000000U;
      uint32_t status = 0x80U;
      ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY, 3, RJ_ARITH_ALU_CLAMP, r.v + 1, r.v,
                     &status),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x81U);
    }
  }
}
