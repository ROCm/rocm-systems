// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for mixed FP16/FP32 FMA entry points.

#include "fp/mixed_fma_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 32>(rj_arith_v_fma_mix_f32_w32_gfx12, /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 32>(rj_arith_v_fma_mix_f32_w32, /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 64>(rj_arith_v_fma_mix_f32_w64_gfx12, /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 64>(rj_arith_v_fma_mix_f32_w64, /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 32>(rj_arith_v_fma_mixlo_f16_w32_gfx12, /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 32>(rj_arith_v_fma_mixlo_f16_w32, /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 64>(rj_arith_v_fma_mixlo_f16_w64_gfx12, /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 64>(rj_arith_v_fma_mixlo_f16_w64, /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 32>(rj_arith_v_fma_mixhi_f16_w32_gfx12, /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 32>(rj_arith_v_fma_mixhi_f16_w32, /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 64>(rj_arith_v_fma_mixhi_f16_w64_gfx12, /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 64>(rj_arith_v_fma_mixhi_f16_w64, /*gfx12=*/false);
}

// Saturate overflow from finite operands; genuine input infinities stay infinite.
TEST(FpFmaMixloF16W32, FiniteOverflowSaturation) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto call : {rj_arith_v_fma_mixlo_f16_w32, rj_arith_v_fma_mixlo_f16_w32_gfx12}) {
      for (uint32_t b : {0x7f7fffffU, 0x7f800000U}) {
        rocjitsu::arith::test::Registers<4, 32> r;
        for (int lane = 0; lane < 2; ++lane) {
          r.v[0][lane] = 0x4000; // FP16 two.
          r.v[1][lane] = b | (uint32_t(lane) << 31);
          r.v[2][lane] = 0;
        }
        const auto before = r;
        ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_LOOSE | RJ_ARITH_FP16_OVFL, 3U, RJ_ARITH_MIX_F16_A,
                       r.v + 3, r.v, r.v + 1, r.v + 2, nullptr),
                  RJ_ARITH_SUCCESS);
        const uint32_t expected = b == 0x7f800000U ? 0x7c00U : 0x7bffU;
        EXPECT_EQ(r.v[3][0], 0xdead0000U | expected) << cpu;
        EXPECT_EQ(r.v[3][1], 0xdead8000U | expected) << cpu;
        EXPECT_EQ(r.v[3][2], 0xdeadbeefU);
        r.expect_preserved(before, 3, 1);
      }
    }
  }
}

// abs(-1) * 1 + 2^-11 is halfway between FP16 1 and its successor.
TEST(FpFmaMixhiF16W64Gfx11, RoundUpWithAliasedSourceInLastLane) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    SCOPED_TRACE(cpu);
    rocjitsu::arith::test::Registers<3, 64> r;
    for (int lane = 0; lane < 64; ++lane) {
      r.v[0][lane] = 0xbc003555u; // A is FP16 -1 in the high half of D.
      r.v[1][lane] = 0x3f800000u;
      r.v[2][lane] = 0x3a000000u;
    }
    const auto before = r;
    ASSERT_EQ(rj_arith_v_fma_mixhi_f16_w64(
                  cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | RJ_ARITH_FP_ROUND_UP,
                  uint64_t{1} << 63, RJ_ARITH_MIX_F16_A | RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_ABS_A,
                  r.v, r.v, r.v + 1, r.v + 2, nullptr),
              RJ_ARITH_SUCCESS);
    for (int lane = 0; lane < 64; ++lane) {
      EXPECT_EQ(r.v[0][lane], lane == 63 ? 0x3c013555u : 0xbc003555u) << lane;
    }
    r.expect_preserved(before, 0, 1);
  }
}
