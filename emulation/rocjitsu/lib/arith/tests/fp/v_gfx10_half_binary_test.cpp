// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Gfx10 FP16 numeric requests and inherited Compatibility status, including both
// wave sizes and CPU levels, aliases, DPP, partial EXEC and strict-mode rejection.

#include "common/cpu.h"
#include "common/registers.h"
#include "fp/binary_arithmetic_test.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

namespace {

// Pin a signaling NaN and arithmetic overflow without reusing the implementation classifier.
// Only Compatibility accumulates these inherited causes; other semantics leave status alone.
template <int Lanes, bool Reporting, typename Call>
void check_status(Call call, uint16_t overflow_a, uint16_t overflow_b) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  struct Case {
    uint16_t a, b;
    uint32_t causes;
  };
  const Case cases[] = {
      {0x7c01, 0x3c00, RJ_ARITH_EXCEPTION_INVALID},
      {overflow_a, overflow_b, RJ_ARITH_EXCEPTION_OVERFLOW | RJ_ARITH_EXCEPTION_INEXACT},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_ARITH_SEMANTICS_LOOSE, RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_ARITH_SEMANTICS_COMPATIBILITY}) {
      for (const auto &c : cases) {
        Registers<3, Lanes> input;
        input.v[0][Lanes - 1] = c.a;
        input.v[1][Lanes - 1] = c.b;
        uint32_t prior = 0x80000000U | RJ_ARITH_EXCEPTION_FLOAT_DIV0;
        uint32_t status = prior;
        ASSERT_EQ(call(cpu | semantics, Mask(1) << (Lanes - 1), 0, input.v + 2, input.v,
                       input.v + 1, &status),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(status,
                  prior |
                      (Reporting && semantics == RJ_ARITH_SEMANTICS_COMPATIBILITY ? c.causes : 0));
      }
    }
  }
}

} // namespace

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_add_f16_w32_gfx1010, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<32, true>(rj_arith_v_add_f16_w32_gfx1010, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_add_f16_w64_gfx1010, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<64, true>(rj_arith_v_add_f16_w64_gfx1010, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_sub_f16_w32_gfx1010, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = false});
  check_status<32, false>(rj_arith_v_sub_f16_w32_gfx1010, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_sub_f16_w64_gfx1010, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = false});
  check_status<64, false>(rj_arith_v_sub_f16_w64_gfx1010, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_subrev_f16_w32_gfx1010, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = false});
  check_status<32, false>(rj_arith_v_subrev_f16_w32_gfx1010, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_subrev_f16_w64_gfx1010, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = false});
  check_status<64, false>(rj_arith_v_subrev_f16_w64_gfx1010, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_mul_f16_w32_gfx1010, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = false});
  check_status<32, false>(rj_arith_v_mul_f16_w32_gfx1010, 0x7bff, 0x4000);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_mul_f16_w64_gfx1010, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = false});
  check_status<64, false>(rj_arith_v_mul_f16_w64_gfx1010, 0x7bff, 0x4000);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_add_f16_w32_gfx1030, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<32, true>(rj_arith_v_add_f16_w32_gfx1030, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_add_f16_w64_gfx1030, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<64, true>(rj_arith_v_add_f16_w64_gfx1030, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_sub_f16_w32_gfx1030, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<32, true>(rj_arith_v_sub_f16_w32_gfx1030, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_sub_f16_w64_gfx1030, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<64, true>(rj_arith_v_sub_f16_w64_gfx1030, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_subrev_f16_w32_gfx1030, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<32, true>(rj_arith_v_subrev_f16_w32_gfx1030, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_subrev_f16_w64_gfx1030, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<64, true>(rj_arith_v_subrev_f16_w64_gfx1030, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_mul_f16_w32_gfx1030, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<32, true>(rj_arith_v_mul_f16_w32_gfx1030, 0x7bff, 0x4000);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_mul_f16_w64_gfx1030, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = false});
  check_status<64, true>(rj_arith_v_mul_f16_w64_gfx1030, 0x7bff, 0x4000);
}

TEST(OrdinaryRdnaHalf, PackedSelectedCausesAndLane63) {
  uint32_t aa[64]{}, bb[64]{}, cc[64]{}, dd[64]{};
  aa[63] = 0x7bff0000;
  bb[63] = 0x40007c00;
  cc[63] = 0x00013c00;
  const uint32_t *a = aa, *b = bb, *c = cc;
  uint32_t *d = dd;
  for (auto call : {rj_arith_v_pk_fma_f16_w64_gfx11, rj_arith_v_pk_fma_f16_w64_gfx1201}) {
    for (uint64_t semantics :
         {RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, RJ_ARITH_SEMANTICS_COMPATIBILITY}) {
      const uint64_t flags =
          semantics | (call == rj_arith_v_pk_fma_f16_w64_gfx11 ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0);
      const uint64_t selectors = RJ_ARITH_PK_NEG_LO_A | RJ_ARITH_PK_NEG_HI_B |
                                 RJ_ARITH_PK_LO_A_HIGH | RJ_ARITH_PK_LO_C_HIGH |
                                 RJ_ARITH_PK_HI_A_LOW | RJ_ARITH_PK_HI_C_LOW;
      for (uint64_t mode : {uint64_t{0}, selectors}) {
        uint32_t status = 0x40;
        dd[0] = 0xdeadbeef;
        ASSERT_EQ(call(flags, 1ULL << 63, mode, &d, &a, &b, &c, &status), RJ_ARITH_SUCCESS);
        EXPECT_EQ(dd[63], mode ? 0x3c00fc00u : 0x7c00fe00u);
        EXPECT_EQ(status, mode ? 0x42u : 0x6bu);
        EXPECT_EQ(dd[0], 0xdeadbeefu);
      }
    }
  }
}

TEST(OrdinaryRdnaHalf, PackedFmacUsesBothHalvesOfOldDestination) {
  for (auto op : {rj_arith_v_pk_fmac_f16_w64_gfx11, rj_arith_v_pk_fmac_f16_w64_gfx1201}) {
    uint32_t aa[64]{}, bb[64]{}, dd[64]{};
    aa[63] = 0x7bff0000;
    bb[63] = 0x40007c00;
    dd[63] = 0x00013c00;
    const uint32_t *a = aa, *b = bb;
    uint32_t *d = dd, status = 0x40;
    const uint64_t flags =
        RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
        (op == rj_arith_v_pk_fmac_f16_w64_gfx11 ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0);
    ASSERT_EQ(op(flags, 1ULL << 63, RJ_ARITH_PK_NEG_LO_C, &d, &a, &b, &status),
              RJ_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(status, 0x40u);
    EXPECT_EQ(dd[63], 0x00013c00u);
    ASSERT_EQ(op(flags, 1ULL << 63, 0, &d, &a, &b, &status), RJ_ARITH_SUCCESS);
    EXPECT_EQ(dd[63], 0x7c00fe00u);
    EXPECT_EQ(status, 0x6bu);
  }
}
