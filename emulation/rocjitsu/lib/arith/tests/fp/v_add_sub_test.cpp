// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP add/subtract and reversed-subtract entry points.

#include "fp/binary_arithmetic_test.h"
#include "fp/captured_gfx11_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>

// gfx1201 V_ADD_F16. A one-bit subnormal tips an outward rounding across
// the overflow boundary. Saturation leaves the causes unchanged.
TEST(FpAddF16Gfx12, OmodOverflowUsesGuestRounding) {
  struct Case {
    uint64_t rounding;
    uint32_t omod, a, b, result, causes;
  };
  constexpr Case cases[] = {
      {0, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x77ff, 1, 0x7bff, 2},
      {RJ_INTERNAL_ARITH_FP_ROUND_UP, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x77ff, 1, 0x7c00, 0xa},
      {RJ_INTERNAL_ARITH_FP_ROUND_UP | RJ_INTERNAL_ARITH_FP16_OVFL, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       0x77ff, 1, 0x7bff, 0xa},
      {RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0xf3ff, 0x8001, 0xfc00, 0xa},
      {RJ_INTERNAL_ARITH_FP_ROUND_UP, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x7bff, 1, 0x7c00, 0xa},
      {RJ_INTERNAL_ARITH_FP_ROUND_ZERO, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x7bff, 0x4c00, 0x77ff, 0},
  };
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const auto &c : cases) {
      uint32_t a[32]{c.a}, b[32]{c.b}, d[32]{0xabcd0000}, status = 0x40;
      const uint64_t flags =
          cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | c.rounding;
      ASSERT_EQ(rj_internal_arith_v_add_f16_w32_gfx12(flags, 1, c.omod, d, a, b, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d[0], 0xabcd0000u | c.result);
      EXPECT_EQ(status, 0x40u | c.causes);
    }
  }
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_add_f16_w32_gfx12, [](double x, double y) { return x + y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_add_f16_w32, [](double x, double y) { return x + y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_add_f16_w64_gfx12, [](double x, double y) { return x + y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_add_f16_w64, [](double x, double y) { return x + y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 32>(
      rj_internal_arith_v_add_f32_w32_gfx12, [](double x, double y) { return x + y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 32>(
      rj_internal_arith_v_add_f32_w32, [](double x, double y) { return x + y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 64>(
      rj_internal_arith_v_add_f32_w64_gfx12, [](double x, double y) { return x + y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 64>(
      rj_internal_arith_v_add_f32_w64, [](double x, double y) { return x + y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<64, 32>(
      rj_internal_arith_v_add_f64_w32_gfx12, [](double x, double y) { return x + y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<64, 32>(
      rj_internal_arith_v_add_f64_w32, [](double x, double y) { return x + y; }, /*gfx12=*/false,
      /*fp_status_supported=*/true);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<64, 64>(
      rj_internal_arith_v_add_f64_w64_gfx12, [](double x, double y) { return x + y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpAddF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<64, 64>(
      rj_internal_arith_v_add_f64_w64, [](double x, double y) { return x + y; }, /*gfx12=*/false,
      /*fp_status_supported=*/true);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_sub_f16_w32_gfx12, [](double x, double y) { return x - y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_sub_f16_w32, [](double x, double y) { return x - y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_sub_f16_w64_gfx12, [](double x, double y) { return x - y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_sub_f16_w64, [](double x, double y) { return x - y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 32>(
      rj_internal_arith_v_sub_f32_w32_gfx12, [](double x, double y) { return x - y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 32>(
      rj_internal_arith_v_sub_f32_w32, [](double x, double y) { return x - y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 64>(
      rj_internal_arith_v_sub_f32_w64_gfx12, [](double x, double y) { return x - y; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 64>(
      rj_internal_arith_v_sub_f32_w64, [](double x, double y) { return x - y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_subrev_f16_w32_gfx12, [](double x, double y) { return y - x; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_subrev_f16_w32, [](double x, double y) { return y - x; },
      /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_subrev_f16_w64_gfx12, [](double x, double y) { return y - x; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_subrev_f16_w64, [](double x, double y) { return y - x; },
      /*gfx12=*/false);
}

// gfx1250 keeps the gfx12 model but refuses strict exact until its captures are reviewed.
TEST(FpAddF16W32Gfx1250, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_add_f16_w32_gfx1250, [](double x, double y) { return x + y; },
      /*gfx12=*/true, /*fp_status_supported=*/false,
      /*options=*/{.half_exact = false});
}

// GFX10 arithmetic preserves the unselected destination half and reports the active-lane causes.
TEST(FpAddF16W32Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_add_f16_w32_gfx10, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/true,
      {.half_selectors = false, .full_status_domain = true});
}

// gfx1250 keeps the gfx12 model but refuses strict exact until its captures are reviewed.
TEST(FpAddF16W64Gfx1250, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_add_f16_w64_gfx1250, [](double x, double y) { return x + y; },
      /*gfx12=*/true, /*fp_status_supported=*/false,
      /*options=*/{.half_exact = false});
}

// GFX10 arithmetic preserves the unselected destination half and reports the active-lane causes.
TEST(FpAddF16W64Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_add_f16_w64_gfx10, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/true,
      {.half_selectors = false, .full_status_domain = true});
}

// gfx1250 keeps the gfx12 model but refuses strict exact until its captures are reviewed.
TEST(FpSubF16W32Gfx1250, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_sub_f16_w32_gfx1250, [](double x, double y) { return x - y; },
      /*gfx12=*/true, /*fp_status_supported=*/false,
      /*options=*/{.half_exact = false});
}

// GFX10 arithmetic preserves the unselected destination half and reports the active-lane causes.
TEST(FpSubF16W32Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_sub_f16_w32_gfx10, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/true,
      {.half_selectors = false, .full_status_domain = true});
}

// gfx1250 keeps the gfx12 model but refuses strict exact until its captures are reviewed.
TEST(FpSubF16W64Gfx1250, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_sub_f16_w64_gfx1250, [](double x, double y) { return x - y; },
      /*gfx12=*/true, /*fp_status_supported=*/false,
      /*options=*/{.half_exact = false});
}

// GFX10 arithmetic preserves the unselected destination half and reports the active-lane causes.
TEST(FpSubF16W64Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_sub_f16_w64_gfx10, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/true,
      {.half_selectors = false, .full_status_domain = true});
}

// gfx1250 keeps the gfx12 model but refuses strict exact until its captures are reviewed.
TEST(FpSubrevF16W32Gfx1250, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_subrev_f16_w32_gfx1250, [](double x, double y) { return y - x; },
      /*gfx12=*/true, /*fp_status_supported=*/false,
      /*options=*/{.half_exact = false});
}

// GFX10 arithmetic preserves the unselected destination half and reports the active-lane causes.
TEST(FpSubrevF16W32Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_internal_arith_v_subrev_f16_w32_gfx10, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/true,
      {.half_selectors = false, .full_status_domain = true});
}

// gfx1250 keeps the gfx12 model but refuses strict exact until its captures are reviewed.
TEST(FpSubrevF16W64Gfx1250, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_subrev_f16_w64_gfx1250, [](double x, double y) { return y - x; },
      /*gfx12=*/true, /*fp_status_supported=*/false,
      /*options=*/{.half_exact = false});
}

// GFX10 arithmetic preserves the unselected destination half and reports the active-lane causes.
TEST(FpSubrevF16W64Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_internal_arith_v_subrev_f16_w64_gfx10, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/true,
      {.half_selectors = false, .full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 32>(
      rj_internal_arith_v_subrev_f32_w32_gfx12, [](double x, double y) { return y - x; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 32>(
      rj_internal_arith_v_subrev_f32_w32, [](double x, double y) { return y - x; },
      /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 64>(
      rj_internal_arith_v_subrev_f32_w64_gfx12, [](double x, double y) { return y - x; },
      /*gfx12=*/true,
      /*fp_status_supported=*/true, {.full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpSubrevF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<32, 64>(
      rj_internal_arith_v_subrev_f32_w64, [](double x, double y) { return y - x; },
      /*gfx12=*/false);
}

// gfx1100/gfx1201 subtraction captures select NaNs in original source order.
TEST(FpSubtractF32, NaNSignAndPriority) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (auto call : {rj_internal_arith_v_sub_f32_w32, rj_internal_arith_v_sub_f32_w32_gfx12}) {
      Registers<3, 32> r;
      r.v[0][0] = 0x3f800000U;
      r.v[1][0] = 0x7fc00001U;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, 0, r.v[2], r.v[0],
                     r.v[1], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[2][0], 0xffc00001U);
    }
    for (auto call :
         {rj_internal_arith_v_subrev_f32_w32, rj_internal_arith_v_subrev_f32_w32_gfx12}) {
      Registers<3, 32> r;
      r.v[0][0] = 0x7fc00001U;
      r.v[1][0] = 0xffc00002U;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, 0, r.v[2], r.v[0],
                     r.v[1], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[2][0], 0xffc00001U);
    }
    // RDNA3 FMA's inherited IEEE-clear model preserves the selected signaling NaN.
    for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
      Registers<3, 32> r;
      r.v[0][0] = 0x3f800000U;
      r.v[1][0] = 0x7f800001U;
      ASSERT_EQ(
          rj_internal_arith_v_sub_f32_w32(cpu | ieee | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                          1, 0, r.v[2], r.v[0], r.v[1], nullptr),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[2][0], ieee ? 0xffc00001U : 0xff800001U);
    }
  }
}

// DX10_CLAMP_OFF is a shared guest control, including for ordinary RDNA3 binary arithmetic.
TEST(FpBinaryF32, NaNClampControl) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (auto call : {rj_internal_arith_v_add_f32_w32, rj_internal_arith_v_sub_f32_w32,
                        rj_internal_arith_v_subrev_f32_w32, rj_internal_arith_v_mul_f32_w32,
                        rj_internal_arith_v_mul_dx9_zero_f32_w32}) {
        Registers<3, 32> r;
        r.v[0][0] = 0x7fc00001U;
        r.v[1][0] = 0x3f800000U;
        ASSERT_EQ(call(cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1,
                       RJ_INTERNAL_ARITH_ALU_CLAMP, r.v[2], r.v[0], r.v[1], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_GT(r.v[2][0] & 0x7fffffffU, 0x7f800000U);
      }
    }
  }
}

TEST(FpSubF16, NanSigns) {
  using namespace rocjitsu::arith::test;
  constexpr uint16_t inputs[][4] = {
      {0x8000, 0x7e00, 0xfe00, 0x7e00},
      {0x0000, 0x7c01, 0xfe01, 0x7e01},
      {0x7e00, 0x7e00, 0x7e00, 0xfe00},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      for (bool reverse : {false, true}) {
        auto call = reverse ? rj_internal_arith_v_subrev_f16_w32_gfx12
                            : rj_internal_arith_v_sub_f16_w32_gfx12;
        for (const auto &sample : inputs) {
          Registers<3, 32> r;
          r.v[0][0] = sample[0];
          r.v[1][0] = sample[1];
          uint32_t status = 0;
          ASSERT_EQ(call(cpu | semantics, 1, 0, r.v[2], r.v[0], r.v[1], &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[2][0] & 0xffffU, sample[reverse ? 3 : 2]);
        }
      }
    }
  }
}

// Gfx11 quiets signaling NaNs only when IEEE is set.
TEST(FpBinaryF16, SignalingNan) {
  using namespace rocjitsu::arith::test;
  const auto calls = {rj_internal_arith_v_add_f16_w32, rj_internal_arith_v_sub_f16_w32,
                      rj_internal_arith_v_mul_f16_w32};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      for (auto call : calls) {
        for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
          for (uint64_t rounding : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP}) {
            for (uint64_t omod : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
              Registers<3, 32> r;
              r.v[0][0] = 0x3c00U;
              r.v[1][0] = 0x7c01U;
              // gfx11 OMOD is enabled by output flushing and IEEE clear.
              uint64_t flags = cpu | semantics | ieee | rounding |
                               (omod ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
              ASSERT_EQ(call(flags, 1, omod, r.v[2], r.v[0], r.v[1], nullptr),
                        RJ_INTERNAL_ARITH_SUCCESS);
              const uint32_t quiet = ieee ? 0x0200U : 0;
              EXPECT_EQ(r.v[2][0] & 0xffffU,
                        (call == rj_internal_arith_v_sub_f16_w32 ? 0xfc01U : 0x7c01U) | quiet);
            }
          }
        }
      }
    }
  }
}

TEST(FpAddF64, GuestRounding) {
  using rocjitsu::arith::test::check_binary64_rounding;
  const struct {
    uint64_t a, b, expected[4];
  } cases[] = {{0x3ff0000000000000ULL,
                0x3ca8000000000000ULL,
                {0x3ff0000000000001ULL, 0x3ff0000000000001ULL, 0x3ff0000000000000ULL,
                 0x3ff0000000000000ULL}},
               {0xbff0000000000000ULL,
                0xbca8000000000000ULL,
                {0xbff0000000000001ULL, 0xbff0000000000000ULL, 0xbff0000000000001ULL,
                 0xbff0000000000000ULL}},
               {0x3ff0000000000000ULL, 0xbff0000000000000ULL, {0, 0, 0x8000000000000000ULL, 0}},
               {0x7fefffffffffffffULL,
                0x7fefffffffffffffULL,
                {0x7ff0000000000000ULL, 0x7ff0000000000000ULL, 0x7fefffffffffffffULL,
                 0x7fefffffffffffffULL}}};
  for (const auto &sample : cases) {
    check_binary64_rounding<32>(rj_internal_arith_v_add_f64_w32, sample.a, sample.b,
                                sample.expected, 0, 0, false);
    check_binary64_rounding<32>(rj_internal_arith_v_add_f64_w32_gfx12, sample.a, sample.b,
                                sample.expected);
    check_binary64_rounding<64>(rj_internal_arith_v_add_f64_w64, sample.a, sample.b,
                                sample.expected, 0, 0, false);
    check_binary64_rounding<64>(rj_internal_arith_v_add_f64_w64_gfx12, sample.a, sample.b,
                                sample.expected);
  }
}

// gfx1201 captures: FP64 ADD returns the first NaN source, quieted, in operand order under every
// guest rounding mode.
TEST(FpAddF64, NanPriority) {
  using rocjitsu::arith::test::check_binary64_rounding;
  const uint64_t cases[][3] = {
      {0x7ff0000000000001ULL, 0x7ff8000000000000ULL, 0x7ff8000000000001ULL},
      {0xfff8000000000000ULL, 0x7ff8000000000000ULL, 0xfff8000000000000ULL},
      {0x7ff4000012345678ULL, 0x7ff8000000000000ULL, 0x7ffc000012345678ULL},
      {0x7ff8000000000000ULL, 0x7ff0000000000001ULL, 0x7ff8000000000000ULL},
      {0xfff8000000000000ULL, 0x7ff0000000000001ULL, 0xfff8000000000000ULL},
  };
  for (const auto &sample : cases) {
    const uint64_t expected[] = {sample[2], sample[2], sample[2], sample[2]};
    check_binary64_rounding<32>(rj_internal_arith_v_add_f64_w32_gfx12, sample[0], sample[1],
                                expected);
    check_binary64_rounding<64>(rj_internal_arith_v_add_f64_w64_gfx12, sample[0], sample[1],
                                expected);
  }
}

namespace {
using rocjitsu::arith::test::CapturedGfx11;

// gfx1100 lanes from the MODE.IEEE-clear corpus (hw1100-noieee), plus AbsA/AbsB from a W7900
// probe: a signaling NaN source is returned unquieted, after ABS, NEG and the SUB sign flip, also
// under directed rounding and OMOD.
const CapturedGfx11 add_f16_lanes[] = {
    {"E32Mode00", 0, 0x100, 0x63377c01, 0x12680000, 0, 0xa5a57c01},
    {"E32RoundDown", 0, 0x15a, 0xaabb0000, 0xd5d77c01, 0, 0xa5a57c01},
    {"NegB", RJ_INTERNAL_ARITH_ALU_NEG_B, 0x1f0, 0x2d450000, 0x452b7c01, 0, 0xa5a5fc01},
    {"Mul2", RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x100, 0xc9457c01, 0xba620000, 0, 0xa5a57c01},
    {"AbsA", RJ_INTERNAL_ARITH_ALU_ABS_A, 0x1f0, 0xa5a5fc01, 0xa5a53c00, 0, 0xa5a57c01},
    {"HighHalves",
     RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D,
     0x1f0, 0xaf2ec100, 0xfd498000, 0, 0xfd49a5a5},
};
const CapturedGfx11 sub_f16_lanes[] = {
    {"E32Mode00", 0, 0x100, 0xbd0b7c01, 0x78430000, 0, 0xa5a57c01},
    {"E32RoundDownSubtrahend", 0, 0x15a, 0x7a990000, 0x0e867c01, 0, 0xa5a5fc01},
    {"NegB", RJ_INTERNAL_ARITH_ALU_NEG_B, 0x1f0, 0xadab0000, 0xb5ff7c01, 0, 0xa5a57c01},
    {"Mul2", RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x100, 0x76637c01, 0xb7bd0000, 0, 0xa5a57c01},
    {"AbsB", RJ_INTERNAL_ARITH_ALU_ABS_B, 0x1f0, 0xa5a53c00, 0xa5a5fc01, 0, 0xa5a5fc01},
    {"HighHalves",
     RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D,
     0x1f0, 0xa6ec83ff, 0xfce20000, 0, 0x7ce2a5a5},
};
const CapturedGfx11 subrev_f16_lanes[] = {
    {"E32Mode00", 0, 0x100, 0xa4e67c01, 0x42b40000, 0, 0xa5a5fc01},
    {"E32RoundDown", 0, 0x15a, 0x940d0000, 0x9faf7c01, 0, 0xa5a57c01},
    {"NegB", RJ_INTERNAL_ARITH_ALU_NEG_B, 0x1f0, 0x1b0d0000, 0x0e5b7c01, 0, 0xa5a5fc01},
    {"Mul2", RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x100, 0xc29d7c01, 0x569b0000, 0, 0xa5a5fc01},
    {"HighHalves",
     RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D,
     0x1f0, 0x4d62fe00, 0x7d338000, 0, 0x7d33a5a5},
};

// gfx1100 (W7900) CLAMP lanes with a signaling-NaN source. DX10_CLAMP clear lets the NaN
// through CLAMP, unquieted with IEEE clear and quieted with IEEE set; DX10_CLAMP set gives 0.
const CapturedGfx11 add_f16_clamp_lanes[] = {
    {"Dx10ClampOff", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x0f0, 0xa5a57c01, 0xa5a53c00, 0, 0xa5a57c01},
    {"Dx10ClampOffFlush", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x000, 0xa5a57c01, 0xa5a53c00, 0,
     0xa5a57c01},
    {"Dx10ClampOn", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x1f0, 0xa5a57c01, 0xa5a53c00, 0, 0xa5a50000},
    {"IeeeSet", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x2f0, 0xa5a57c01, 0xa5a53c00, 0, 0xa5a57e01},
};
const CapturedGfx11 sub_f16_clamp_lanes[] = {
    {"Dx10ClampOff", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x0f0, 0xa5a53c00, 0xa5a57c01, 0, 0xa5a5fc01},
    {"Dx10ClampOn", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x1f0, 0xa5a53c00, 0xa5a57c01, 0, 0xa5a50000},
    {"IeeeSet", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x2f0, 0xa5a53c00, 0xa5a57c01, 0, 0xa5a5fe01},
};
const CapturedGfx11 subrev_f16_clamp_lanes[] = {
    {"Dx10ClampOff", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x0f0, 0xa5a57c01, 0xa5a53c00, 0, 0xa5a5fc01},
    {"Dx10ClampOn", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x1f0, 0xa5a57c01, 0xa5a53c00, 0, 0xa5a50000},
    {"IeeeSet", RJ_INTERNAL_ARITH_ALU_CLAMP, 0x2f0, 0xa5a57c01, 0xa5a53c00, 0, 0xa5a5fe01},
};

// gfx1100 ADD_F64 returns the first NaN source with its modifiers applied, quieted only when
// MODE.IEEE is set. IEEE-set lanes are from the gfx1100 v2 capture (hw2-gfx1100).
const CapturedGfx11 add_f64_lanes[] = {
    {"SignalingFirst", 0, 0x1f0, 0x7ff0000000000001, 0x7ff8000000000000, 0, 0x7ff0000000000001},
    {"NegativeQuietFirst", 0, 0x1f0, 0xfff8000000000000, 0x7ff8000000000000, 0, 0xfff8000000000000},
    {"PayloadFirst", 0, 0x1f0, 0x7ff8000012345678, 0x7ff8000000000000, 0, 0x7ff8000012345678},
    {"SignalingSecondRoundZero", 0, 0x1ff, 0x0, 0x7ff0000000000001, 0, 0x7ff0000000000001},
    {"NegA", RJ_INTERNAL_ARITH_ALU_NEG_A, 0x1f0, 0x7ff8000000000000, 0x7ff8000000000000, 0,
     0xfff8000000000000},
    {"Mul2", RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x100, 0x7ff0000000000001, 0x0, 0, 0x7ff0000000000001},
    {"IeeeSetSignalingFirst", 0, 0x3f0, 0x7ff0000000000001, 0x7ff8000000000000, 0,
     0x7ff8000000000001},
    {"IeeeSetNegativeQuietFirst", 0, 0x3f0, 0xfff8000000000000, 0x7ff8000000000000, 0,
     0xfff8000000000000},
};
} // namespace

TEST(FpAddSubF16Gfx11, CapturedSignalingNans) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_add_f16_w32, add_f16_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_add_f16_w64, add_f16_lanes);
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_sub_f16_w32, sub_f16_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_sub_f16_w64, sub_f16_lanes);
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_subrev_f16_w32, subrev_f16_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_subrev_f16_w64, subrev_f16_lanes);
}

TEST(FpAddSubF16Gfx11, CapturedClampedNans) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_add_f16_w32, add_f16_clamp_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_add_f16_w64, add_f16_clamp_lanes);
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_sub_f16_w32, sub_f16_clamp_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_sub_f16_w64, sub_f16_clamp_lanes);
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_subrev_f16_w32, subrev_f16_clamp_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_subrev_f16_w64, subrev_f16_clamp_lanes);
}

namespace {
// gfx1100 (W7900, mkm2) Track C corpora, 2026-11-18, dispatch MODE with DX10_CLAMP set and
// FP16 denormals kept. hw1100-wide-ieee1: with IEEE set the signaling NaN source is quieted
// (the IEEE-clear rows above keep it). hw1100-wide: 1.0 + 2^-14 and -1.0 + 2^-14 round away
// from 1.0 only toward +infinity; a kernel that ignores the guest rounding mode fails two rows.
const CapturedGfx11 add_f16_mode_lanes[] = {
    {"IeeeSetSignalingNanQuieted", 0, 0x3f0, 0x4b957c01, 0x173b0000, 0, 0xa5a57e01},
    {"IeeeSetSignalingPayloadQuieted", 0, 0x3f0, 0xf8ae7d55, 0x1a8f0000, 0, 0xa5a57f55},
    {"OnePlusMinNormalRoundUp", 0, 0x1f5, 0x7e583c00, 0x51e60400, 0, 0xa5a53c01},
    {"OnePlusMinNormalRoundDown", 0, 0x1fa, 0x7e583c00, 0x51e60400, 0, 0xa5a53c00},
    {"MinusOnePlusMinNormalRoundUp", 0, 0x1f5, 0x3b1ebc00, 0xa5410400, 0, 0xa5a5bbff},
    {"MinusOnePlusMinNormalRoundDown", 0, 0x1fa, 0x3b1ebc00, 0xa5410400, 0, 0xa5a5bc00},
};

// gfx1201 (RX 9070 XT, rj-valu-audit-local hw, 2026-11-05; directed-rounding rows from the
// R9700 hw-r9700-wide corpus, 2026-11-18), FP16 denormals kept. The first NaN source wins and
// is quieted (gfx12 quiets regardless of IEEE); a second-source NaN is returned when the first
// is finite; SUB negates a NaN subtrahend and SUBREV negates a NaN first source. A kernel that
// lets the host pick the NaN, or that skips quieting, fails these rows.
const CapturedGfx11 add_f16_gfx12_lanes[] = {
    {"FirstNanWins", 0, 0xf0, 0x6aed7e55, 0x3a737e00, 0, 0xa5a57e55},
    {"FirstSignalingNanQuieted", 0, 0xf0, 0x515b7d55, 0xecbf7e00, 0, 0xa5a57f55},
    {"NegativeSignalingFirstQuieted", 0, 0xf0, 0x2c07fc01, 0xf0a77e00, 0, 0xa5a5fe01},
    {"SecondNan", 0, 0xf0, 0x3b4f0400, 0xa00c7e00, 0, 0xa5a57e00},
    {"SignalingNanQuieted", 0, 0xf0, 0x4b957c01, 0x173b0000, 0, 0xa5a57e01},
    {"OnePlusMinNormalRoundUp", 0, 0xf5, 0x7e583c00, 0x51e60400, 0, 0xa5a53c01},
    {"OnePlusMinNormalRoundDown", 0, 0xfa, 0x7e583c00, 0x51e60400, 0, 0xa5a53c00},
    {"MinusOnePlusMinNormalRoundUp", 0, 0xf5, 0x3b1ebc00, 0xa5410400, 0, 0xa5a5bbff},
    {"MinusOnePlusMinNormalRoundDown", 0, 0xfa, 0x3b1ebc00, 0xa5410400, 0, 0xa5a5bc00},
    {"ClampNan", RJ_INTERNAL_ARITH_ALU_CLAMP, 0xf0, 0x3d3a7e00, 0xa5a90400, 0, 0xa5a50000},
    {"ClampSignalingNan", RJ_INTERNAL_ARITH_ALU_CLAMP, 0xf0, 0xc0b87c01, 0x2dac0400, 0, 0xa5a50000},
};
const CapturedGfx11 sub_f16_gfx12_lanes[] = {
    {"NanSubtrahendNegated", 0, 0xf0, 0x91520400, 0xedac7e00, 0, 0xa5a5fe00},
    {"NanSubtrahendNegatedNearOne", 0, 0xf0, 0x3e393c00, 0xe9637e00, 0, 0xa5a5fe00},
};
const CapturedGfx11 subrev_f16_gfx12_lanes[] = {
    {"NanFirstSourceNegated", 0, 0xf0, 0xf6077e00, 0xd8700400, 0, 0xa5a5fe00},
    {"SignalingFirstSourceQuietedNegated", 0, 0xf0, 0x29f07c01, 0xb5880400, 0, 0xa5a5fe01},
};
} // namespace

TEST(FpAddF16Gfx11, CapturedIeeeAndDirectedRounding) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 16>(rj_internal_arith_v_add_f16_w32, add_f16_mode_lanes);
  check_captured_gfx11_exact<64, 16>(rj_internal_arith_v_add_f16_w64, add_f16_mode_lanes);
}

TEST(FpAddSubF16Gfx12, CapturedNanPriorityAndRounding) {
  using rocjitsu::arith::test::check_captured_gfx12_exact;
  check_captured_gfx12_exact<32, 16>(rj_internal_arith_v_add_f16_w32_gfx12, add_f16_gfx12_lanes);
  check_captured_gfx12_exact<64, 16>(rj_internal_arith_v_add_f16_w64_gfx12, add_f16_gfx12_lanes);
  check_captured_gfx12_exact<32, 16>(rj_internal_arith_v_sub_f16_w32_gfx12, sub_f16_gfx12_lanes);
  check_captured_gfx12_exact<64, 16>(rj_internal_arith_v_sub_f16_w64_gfx12, sub_f16_gfx12_lanes);
  check_captured_gfx12_exact<32, 16>(rj_internal_arith_v_subrev_f16_w32_gfx12,
                                     subrev_f16_gfx12_lanes);
  check_captured_gfx12_exact<64, 16>(rj_internal_arith_v_subrev_f16_w64_gfx12,
                                     subrev_f16_gfx12_lanes);
}

TEST(FpAddF64Gfx11, CapturedNans) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 64>(rj_internal_arith_v_add_f64_w32, add_f64_lanes);
  check_captured_gfx11_exact<64, 64>(rj_internal_arith_v_add_f64_w64, add_f64_lanes);
}

namespace {
// gfx1100 (W7900, mkm2) Track C hw1100-wide corpus (2026-11-18), MODE.IEEE clear, denormals
// kept: min normal + -1.0 rounds to -1.0 only to nearest and toward -inf; toward +inf and zero
// give the predecessor. A kernel that ignores guest rounding fails two of the four rows.
const CapturedGfx11 add_f64_rounding_lanes[] = {
    {"MinNormalMinusOneNearest", 0, 0x1f0, 0x0010000000000000, 0xbff0000000000000, 0,
     0xbff0000000000000},
    {"MinNormalMinusOneRoundUp", 0, 0x1f5, 0x0010000000000000, 0xbff0000000000000, 0,
     0xbfefffffffffffff},
    {"MinNormalMinusOneRoundDown", 0, 0x1fa, 0x0010000000000000, 0xbff0000000000000, 0,
     0xbff0000000000000},
    {"MinNormalMinusOneRoundZero", 0, 0x1ff, 0x0010000000000000, 0xbff0000000000000, 0,
     0xbfefffffffffffff},
};
} // namespace

TEST(FpAddF64Gfx11, CapturedDirectedRounding) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 64>(rj_internal_arith_v_add_f64_w32, add_f64_rounding_lanes);
  check_captured_gfx11_exact<64, 64>(rj_internal_arith_v_add_f64_w64, add_f64_rounding_lanes);
}

// ADD/SUB/SUBREV and selection retain the inherited bridge classifiers, as does RDNA3 MUL,
// which reports nothing for zero times infinity. gfx12 MUL reports the shared hardware
// classifier: gfx1201 (R9700, 2026-11-18) raises INVALID there, and raises nothing for a
// quiet NaN times a denormal or when input flushing turns the denormal factor into zero.

namespace {
// Exercise rounded-result scaling, masked aliases, status preservation and rejected combinations.
template <int Lanes, typename Call> void check_sdwa_binary(Call call, uint32_t expected) {
  using namespace rocjitsu::arith::test;
  using Mask = WaveMask<Lanes>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (int aliasing_offset : {0, 1, 2}) {
        Registers<3, Lanes> input;
        for (int lane = 0; lane < Lanes; ++lane) {
          input.v[0][lane] = 0x3fc00000U; // 1.5
          input.v[1][lane] = 0x3f000000U; // 0.5
        }
        Registers<3, Lanes> actual = input;
        const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        const uint64_t mode = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2;
        const Mask exec_mask = Mask(1) | (Mask(1) << (Lanes - 1));
        uint32_t status = 0x100;
        const int result = call(flags, exec_mask, mode, actual.v[aliasing_offset], actual.v[0],
                                actual.v[1], &status);
        EXPECT_EQ(status, 0x100U);
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
          EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
          actual.expect_preserved(input, 0, 0);
          continue;
        }
        ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(actual.v[aliasing_offset][lane],
                    (exec_mask >> lane) & 1U ? expected : input.v[aliasing_offset][lane]);
        }
        actual.expect_preserved(input, aliasing_offset, 1);
        EXPECT_EQ(call(flags, Mask(0), mode, nullptr, nullptr, nullptr, nullptr), 0);
        EXPECT_EQ(call(flags, Mask(0), mode | RJ_INTERNAL_ARITH_DPP16, nullptr, nullptr, nullptr,
                       nullptr),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      }
    }
  }
}
} // namespace

// The four ordinary FP32 operations share SDWA output rules for both wave widths.
TEST(FpBinary, SdwaOutput) {
  using Call32 = decltype(&rj_internal_arith_v_add_f32_w32);
  using Call64 = decltype(&rj_internal_arith_v_add_f32_w64);
  struct Case {
    Call32 wave32;
    Call64 wave64;
    uint32_t expected;
  };
  const Case cases[] = {
      {rj_internal_arith_v_add_f32_w32, rj_internal_arith_v_add_f32_w64, 0x40800000U},
      {rj_internal_arith_v_sub_f32_w32, rj_internal_arith_v_sub_f32_w64, 0x40000000U},
      {rj_internal_arith_v_subrev_f32_w32, rj_internal_arith_v_subrev_f32_w64, 0xc0000000U},
      {rj_internal_arith_v_mul_f32_w32, rj_internal_arith_v_mul_f32_w64, 0x3fc00000U},
  };
  for (const Case &sample : cases) {
    check_sdwa_binary<32>(sample.wave32, sample.expected);
    check_sdwa_binary<64>(sample.wave64, sample.expected);
  }
}

// Each pair below represents x+y. SUB and SUBREV negate the corresponding source
// to exercise the same mathematical sum through all three instruction encodings.
TEST(FpAddSubF32Gfx12, ExactValuesAndExceptionCauses) {
  using namespace rocjitsu::arith::test;
  struct Case {
    uint32_t a, b, value, causes;
    uint64_t flags = 0, modifiers = 0;
  };
  const Case cases[] = {
      {0x3f800000, 0x33800000, 0x3f800000, 0x20},
      {0x3f800000, 0x33800000, 0x3f800001, 0x20, RJ_INTERNAL_ARITH_FP_ROUND_UP},
      {0x00800001, 0x80800000, 0, 0x30, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS},
      {0x7f7fffff, 0x7f7fffff, 0x7f7fffff, 0x28, RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0x7f000000, 0, 0x7f800000, 0x08, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2},
      {0x7f7fffff, 0x7f7fffff, 0x3f800000, 0, 0, RJ_INTERNAL_ARITH_ALU_CLAMP},
  };
  auto check = [&]<int Lanes>(auto add, auto sub, auto subrev) {
    using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
    for (auto cpu : supported_cpu_levels()) {
      for (auto semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        for (const auto &tc : cases) {
          for (auto op : {add, sub, subrev}) {
            Registers<3, Lanes> r;
            r.v[0][Lanes - 1] = tc.a ^ (op == subrev ? 0x80000000u : 0);
            r.v[1][Lanes - 1] = tc.b ^ (op == sub ? 0x80000000u : 0);
            uint32_t status = 0x80000000;
            ASSERT_EQ(op(cpu | semantics | tc.flags, Mask(1) << (Lanes - 1), tc.modifiers, r.v[2],
                         r.v[0], r.v[1], &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(status, 0x80000000u | tc.causes);
            EXPECT_EQ(r.v[2][Lanes - 1], tc.value);
          }
        }
      }
    }
  };
  check.template operator()<32>(rj_internal_arith_v_add_f32_w32_gfx12,
                                rj_internal_arith_v_sub_f32_w32_gfx12,
                                rj_internal_arith_v_subrev_f32_w32_gfx12);
  check.template operator()<64>(rj_internal_arith_v_add_f32_w64_gfx12,
                                rj_internal_arith_v_sub_f32_w64_gfx12,
                                rj_internal_arith_v_subrev_f32_w64_gfx12);
}

// Gfx1010, gfx1036 and gfx1100 raw witnesses. The encoded OMOD suppresses
// even INVALID when IEEE mode makes the numeric OMOD inactive.
TEST(RdnaFp32Binary, OrdinaryStatusAndEncodedControls) {
  auto check = []<int Width>(auto add, auto sub, auto reverse, auto mul) {
    using namespace rocjitsu::arith::test;
    using Mask = WaveMask<Width>;
    constexpr Mask last = Mask(1) << (Width - 1);
    for (auto call : {add, sub, reverse, mul}) {
      for (auto cpu : supported_cpu_levels()) {
        for (auto policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
          for (auto controls : {0U, RJ_INTERNAL_ARITH_ALU_CLAMP, RJ_INTERNAL_ARITH_ALU_OMOD_2}) {
            for (auto dx10 : {uint64_t(0), RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}) {
              Registers<2, Width> r;
              r.v[0][Width - 1] = 0x7f800001;
              r.v[1][Width - 1] = 0x3f800000;
              uint32_t status = 0x80;
              const auto flags = cpu | policy | RJ_INTERNAL_ARITH_FP_IEEE_MODE | dx10;
              ASSERT_EQ(call(flags, last, controls, r.v[0], r.v[0], r.v[1], &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(status,
                        0x80U | (dx10 && !controls ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0));
            }
          }
        }
      }
    }
    Registers<2, Width> r;
    r.v[0][Width - 1] = 0x00800000;
    r.v[1][Width - 1] = 0x3f000001;
    uint32_t status = 0x80;
    ASSERT_EQ(mul(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                  last, 0, r.v[0], r.v[0], r.v[1], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[0][Width - 1], 0x00400000U);
    EXPECT_EQ(status, 0xb0U);
  };
  check.template operator()<32>(
      rj_internal_arith_v_add_f32_w32_gfx10, rj_internal_arith_v_sub_f32_w32_gfx10,
      rj_internal_arith_v_subrev_f32_w32_gfx10, rj_internal_arith_v_mul_f32_w32_gfx10);
  check.template operator()<64>(
      rj_internal_arith_v_add_f32_w64_gfx10, rj_internal_arith_v_sub_f32_w64_gfx10,
      rj_internal_arith_v_subrev_f32_w64_gfx10, rj_internal_arith_v_mul_f32_w64_gfx10);
}

TEST(FpBinaryF32Gfx10, DppSourceRoutingAndCausesUseTheOriginalWave64Exec) {
  const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  const uint64_t row_shr1 = RJ_INTERNAL_ARITH_DPP16 |
                            (uint64_t{0x111} << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                            (uint64_t{4} << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT) |
                            (uint64_t{2} << RJ_INTERNAL_ARITH_DPP_BANK_SHIFT);
  struct Case {
    decltype(&rj_internal_arith_v_add_f32_w64_gfx10) op;
    uint32_t zero_result, nan_result;
  };
  for (const auto &[op, zero_result, nan_result] :
       {Case{rj_internal_arith_v_add_f32_w64_gfx10, 0x3f800000, 0x7fc00001},
        Case{rj_internal_arith_v_sub_f32_w64_gfx10, 0xbf800000, 0x7fc00001},
        Case{rj_internal_arith_v_subrev_f32_w64_gfx10, 0x3f800000, 0xffc00001},
        Case{rj_internal_arith_v_mul_f32_w64_gfx10, 0, 0x7fc00001}}) {
    for (bool fi : {false, true}) {
      for (bool bound : {false, true}) {
        uint32_t raw[64]{}, rhs[64]{};
        raw[35] = 0x7f800001;
        raw[36] = 0xdeadbeef;
        rhs[36] = 0x3f800000;
        const uint32_t *a = raw, *b = rhs;
        uint32_t *d = raw;
        uint32_t state = 0x40;
        const uint64_t descriptor = row_shr1 | (fi ? RJ_INTERNAL_ARITH_DPP_FI : 0) |
                                    (bound ? RJ_INTERNAL_ARITH_DPP_BOUND_CTRL : 0);
        ASSERT_EQ(op(flags, 1ULL << 36, descriptor, d, a, b, &state), RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(raw[36], fi ? nan_result : bound ? zero_result : 0xdeadbeefu);
        EXPECT_EQ(raw[35], 0x7f800001u);
        EXPECT_EQ(state, 0x40u | (fi ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0));
      }
    }
  }
}

TEST(FpBinaryF32, WideExponentGapAndStickyInvalidOnUpperWave64Lane) {
  using namespace rocjitsu::arith::test;
  for (auto call : {rj_internal_arith_v_add_f32_w64_gfx10, rj_internal_arith_v_add_f32_w64_gfx12}) {
    const uint64_t profile =
        call == rj_internal_arith_v_add_f32_w64_gfx10 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0;
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        Registers<2, 64> r{};
        r.v[0][0] = 0x7f800001;
        r.v[0][63] = 0x3f800000;
        r.v[1][63] = 0x00800000;
        uint32_t status = 0x100;
        ASSERT_EQ(call(cpu | profile | policy, 1ULL << 63, 0, r.v[0], r.v[0], r.v[1], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[0][63], 0x3f800000u);
        EXPECT_EQ(r.v[0][0], 0x7f800001u);
        EXPECT_EQ(status, 0x100u | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
        ASSERT_EQ(call(cpu | profile | policy, 1, 0, r.v[0], r.v[0], r.v[1], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x100u | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT |
                              RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
      }
    }
  }
}

// Mode 3 classifies the DPP-routed source of each written lane. With row_shr:1, lane 1 adds
// lane 0's A to its own B and overflows; lane 0 has no source and contributes no cause unless
// BOUND_CTRL supplies +0. Unrouted operands would raise INVALID (lane 1's sNaN) instead.
TEST(FpAddF32Gfx12, StatusFollowsDpp16Routing) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool bound_ctrl : {false, true}) {
      SCOPED_TRACE(::testing::Message() << cpu << '/' << bound_ctrl);
      Registers<3, 32> r;
      r.v[0][0] = 0x7f7fffffU;
      r.v[0][1] = 0x7f800001U;
      r.v[1][0] = 0x3f800000U;
      r.v[1][1] = 0x7f7fffffU;
      r.v[2][0] = 0xdeadbeefU;
      r.v[2][1] = 0xdeadbeefU;
      const uint64_t dpp = RJ_INTERNAL_ARITH_DPP16 |
                           (0x111ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                           RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK |
                           (bound_ctrl ? RJ_INTERNAL_ARITH_DPP_BOUND_CTRL : 0);
      uint32_t status = 0x80000000U;
      ASSERT_EQ(rj_internal_arith_v_add_f32_w32_gfx12(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 3, dpp,
                    r.v[2], r.v[0], r.v[1], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80000028U);
      EXPECT_EQ(r.v[2][0], bound_ctrl ? 0x3f800000U : 0xdeadbeefU);
      EXPECT_EQ(r.v[2][1], 0x7f800000U);
    }
  }
}
