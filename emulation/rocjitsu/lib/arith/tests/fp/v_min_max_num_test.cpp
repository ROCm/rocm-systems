// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for numeric-preferred FP min/max.

#include "fp/reference.h"
#include "fp/selection_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMinNumF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_min_num_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMinNumF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_min_num_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMinNumF32W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 32, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_min_num_f32_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMinNumF32W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 64, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_min_num_f32_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMinNumF64W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<64, 32, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_min_num_f64_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMinNumF64W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<64, 64, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_min_num_f64_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMaxNumF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_max_num_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMaxNumF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_max_num_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMaxNumF32W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 32, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_max_num_f32_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMaxNumF32W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 64, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_max_num_f32_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMaxNumF64W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<64, 32, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_max_num_f64_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMaxNumF64W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<64, 64, 2, /*Packed=*/false, /*ReportsOrdinary=*/true>(
      rj_internal_arith_v_max_num_f64_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

TEST(FpMinNumF32Gfx1250, Arithmetic) {
  auto reference = [](double x, double y) {
    return rocjitsu::arith::test::select_fp(x, y, false, false);
  };
  rocjitsu::arith::test::check_selection<32, 32, 2>(rj_internal_arith_v_min_num_f32_w32_gfx1250,
                                                    reference);
  rocjitsu::arith::test::check_selection<32, 64, 2>(rj_internal_arith_v_min_num_f32_w64_gfx1250,
                                                    reference);
}

TEST(FpMaxNumF32Gfx1250, Arithmetic) {
  auto reference = [](double x, double y) {
    return rocjitsu::arith::test::select_fp(x, y, true, false);
  };
  rocjitsu::arith::test::check_selection<32, 32, 2>(rj_internal_arith_v_max_num_f32_w32_gfx1250,
                                                    reference);
  rocjitsu::arith::test::check_selection<32, 64, 2>(rj_internal_arith_v_max_num_f32_w64_gfx1250,
                                                    reference);
}

TEST(FpMinNumF32, Gfx12SignalingNaNTakesPriorityOverOmodOverflow) {
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    uint32_t a[64]{}, b[64]{};
    uint32_t *d = a;
    const uint32_t *ap = a, *bp = b;
    for (uint32_t nan : {0x7f800001u, 0x7fc00001u}) {
      a[63] = 0x7f7fffff;
      b[63] = nan;
      uint32_t status = 0x80;
      ASSERT_EQ(rj_internal_arith_v_min_num_f32_w64(
                    cpu | policy, 1ULL << 63, RJ_INTERNAL_ARITH_ALU_OMOD_2, &d, &ap, &bp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[63], 0x7f800000u);
      EXPECT_EQ(status, 0x80u | (nan == 0x7f800001u ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID
                                                    : RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW));
    }
  }
}

// gfx12 MODE=0xf0 keeps denormals. Reverse DPP8 sources lane 63 from inactive lane 56, so FI=1
// selects its sNaN and raises INVALID while FI=0 substitutes +0; both return 1.0. Lane 63's own
// subnormal must not be read.
TEST(FpMaxNumF32, Gfx12Wave64Dpp8ReportsFetchedInactiveSignalingNaN) {
  constexpr uint64_t reverse =
      RJ_INTERNAL_ARITH_DPP8 | (0x53977ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT);
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t fi : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_DPP_FI)}) {
      uint32_t a[64]{}, b[64]{}, result[64]{};
      a[56] = 0x7f800001;
      a[63] = 0x00000001;
      b[63] = 0x3f800000;
      uint32_t *d = result;
      const uint32_t *ap = a, *bp = b;
      uint32_t status = 0x100;
      ASSERT_EQ(rj_internal_arith_v_max_num_f32_w64(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL << 63,
                    reverse | fi, &d, &ap, &bp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result[63], 0x3f800000u) << fi;
      EXPECT_EQ(status, fi ? 0x101u : 0x100u);
    }
  }
}
