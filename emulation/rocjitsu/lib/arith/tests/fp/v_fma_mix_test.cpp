// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for mixed FP16/FP32 FMA entry points.

#include "fp/mixed_fma_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 32>(rj_internal_arith_v_fma_mix_f32_w32_gfx12,
                                                /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 32>(rj_internal_arith_v_fma_mix_f32_w32,
                                                /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 64>(rj_internal_arith_v_fma_mix_f32_w64_gfx12,
                                                /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<0, 64>(rj_internal_arith_v_fma_mix_f32_w64,
                                                /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 32>(rj_internal_arith_v_fma_mixlo_f16_w32_gfx12,
                                                /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 32>(rj_internal_arith_v_fma_mixlo_f16_w32,
                                                /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 64>(rj_internal_arith_v_fma_mixlo_f16_w64_gfx12,
                                                /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixloF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<1, 64>(rj_internal_arith_v_fma_mixlo_f16_w64,
                                                /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 32>(rj_internal_arith_v_fma_mixhi_f16_w32_gfx12,
                                                /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 32>(rj_internal_arith_v_fma_mixhi_f16_w32,
                                                /*gfx12=*/false);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 64>(rj_internal_arith_v_fma_mixhi_f16_w64_gfx12,
                                                /*gfx12=*/true);
}

// Check mixed-precision results, halfword preservation, and guest FP controls.
TEST(FpFmaMixhiF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_mixed_fma<2, 64>(rj_internal_arith_v_fma_mixhi_f16_w64,
                                                /*gfx12=*/false);
}

// Saturate overflow from finite operands; genuine input infinities stay infinite.
TEST(FpFmaMixloF16W32, FiniteOverflowSaturation) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto call :
         {rj_internal_arith_v_fma_mixlo_f16_w32, rj_internal_arith_v_fma_mixlo_f16_w32_gfx12}) {
      for (uint32_t b : {0x7f7fffffU, 0x7f800000U}) {
        rocjitsu::arith::test::Registers<4, 32> r;
        for (int lane = 0; lane < 2; ++lane) {
          r.v[0][lane] = 0x4000; // FP16 two.
          r.v[1][lane] = b | (uint32_t(lane) << 31);
          r.v[2][lane] = 0;
        }
        const auto before = r;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | RJ_INTERNAL_ARITH_FP16_OVFL, 3U,
                       RJ_INTERNAL_ARITH_MIX_F16_A, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint32_t expected = b == 0x7f800000U ? 0x7c00U : 0x7bffU;
        EXPECT_EQ(r.v[3][0], 0xdead0000U | expected) << cpu;
        EXPECT_EQ(r.v[3][1], 0xdead8000U | expected) << cpu;
        EXPECT_EQ(r.v[3][2], 0xdeadbeefU);
        r.expect_preserved(before, 3, 1);
      }
    }
  }
}

namespace {

// gfx1250 reuses RDNA4's mixed-FMA values but has no exception-status evidence of its own, so the
// _gfx1250 entries keep the inherited non-reporting model. Check that an explicit mode-3 request is
// refused and disturbs nothing, that control validation still runs ahead of the refusal, that the
// _gfx12 entry being wrapped does accept mode 3 (so the refusal is gfx1250-specific rather than a
// reverted qualification), and that every other mode reproduces _gfx12 bit for bit.
template <int Lanes, typename Mask, typename Call>
void check_gfx1250_mixed_fma_isolation(Call gfx1250, Call gfx12) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (Mask exec_mask : {Mask(0), Mask(3)}) {
      SCOPED_TRACE(::testing::Message() << cpu << '/' << uint64_t(exec_mask));
      rocjitsu::arith::test::Registers<4, Lanes> input;
      for (int lane = 0; lane < Lanes; ++lane) {
        input.v[0][lane] = 0x3f800000U; // FP32 one.
        input.v[1][lane] = 0x40000000U; // FP32 two.
        input.v[2][lane] = 0x3f800000U; // FP32 one.
      }
      auto refused = input;
      uint32_t status = 0x5a5a5a5aU;
      EXPECT_EQ(gfx1250(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                        exec_mask, 0, refused.v[3], refused.v[0], refused.v[1], refused.v[2],
                        &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(status, 0x5a5a5a5aU);
      refused.expect_preserved(input, 0, 0);
      // An invalid control outranks the status refusal: the shared entry validates first.
      EXPECT_EQ(gfx1250(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                        exec_mask, RJ_INTERNAL_ARITH_ALU_HIGH_D, refused.v[3], refused.v[0],
                        refused.v[1], refused.v[2], &status),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      refused.expect_preserved(input, 0, 0);
      // RDNA4 keeps the qualification Wave 1 gave it.
      auto rdna4 = input;
      uint32_t rdna4_status = 0;
      EXPECT_EQ(gfx12(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, exec_mask,
                      0, rdna4.v[3], rdna4.v[0], rdna4.v[1], rdna4.v[2], &rdna4_status),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (uint64_t semantics :
           {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
        SCOPED_TRACE(::testing::Message() << "semantics=" << semantics);
        auto actual = input, expected = input;
        uint32_t actual_status = 0x5a5a5a5aU, expected_status = 0x5a5a5a5aU;
        ASSERT_EQ(gfx1250(cpu | semantics, exec_mask, 0, actual.v[3], actual.v[0], actual.v[1],
                          actual.v[2], &actual_status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        ASSERT_EQ(gfx12(cpu | semantics, exec_mask, 0, expected.v[3], expected.v[0], expected.v[1],
                        expected.v[2], &expected_status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(actual_status, expected_status);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(actual.v[3][lane], expected.v[3][lane]) << lane;
        }
        actual.expect_preserved(input, 3, 1);
      }
    }
  }
}

} // namespace

// gfx1250 refuses explicit FP-status reporting for every mixed-FMA form and wave size.
TEST(FpFmaMixGfx1250, RefusesFpStatusAndOtherwiseMatchesGfx12) {
  check_gfx1250_mixed_fma_isolation<32, uint32_t>(rj_internal_arith_v_fma_mix_f32_w32_gfx1250,
                                                  rj_internal_arith_v_fma_mix_f32_w32_gfx12);
  check_gfx1250_mixed_fma_isolation<64, uint64_t>(rj_internal_arith_v_fma_mix_f32_w64_gfx1250,
                                                  rj_internal_arith_v_fma_mix_f32_w64_gfx12);
  check_gfx1250_mixed_fma_isolation<32, uint32_t>(rj_internal_arith_v_fma_mixlo_f16_w32_gfx1250,
                                                  rj_internal_arith_v_fma_mixlo_f16_w32_gfx12);
  check_gfx1250_mixed_fma_isolation<64, uint64_t>(rj_internal_arith_v_fma_mixlo_f16_w64_gfx1250,
                                                  rj_internal_arith_v_fma_mixlo_f16_w64_gfx12);
  check_gfx1250_mixed_fma_isolation<32, uint32_t>(rj_internal_arith_v_fma_mixhi_f16_w32_gfx1250,
                                                  rj_internal_arith_v_fma_mixhi_f16_w32_gfx12);
  check_gfx1250_mixed_fma_isolation<64, uint64_t>(rj_internal_arith_v_fma_mixhi_f16_w64_gfx1250,
                                                  rj_internal_arith_v_fma_mixhi_f16_w64_gfx12);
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
    ASSERT_EQ(
        rj_internal_arith_v_fma_mixhi_f16_w64(
            cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | RJ_INTERNAL_ARITH_FP_ROUND_UP,
            uint64_t{1} << 63,
            RJ_INTERNAL_ARITH_MIX_F16_A | RJ_INTERNAL_ARITH_ALU_HIGH_A |
                RJ_INTERNAL_ARITH_ALU_ABS_A,
            r.v[0], r.v[0], r.v[1], r.v[2], nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
    for (int lane = 0; lane < 64; ++lane) {
      EXPECT_EQ(r.v[0][lane], lane == 63 ? 0x3c013555u : 0xbc003555u) << lane;
    }
    r.expect_preserved(before, 0, 1);
  }
}
