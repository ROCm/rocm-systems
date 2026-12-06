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
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<32, true>(rj_arith_v_add_f16_w32_gfx1010, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_add_f16_w64_gfx1010, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<64, true>(rj_arith_v_add_f16_w64_gfx1010, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_sub_f16_w32_gfx1010, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = true});
  check_status<32, false>(rj_arith_v_sub_f16_w32_gfx1010, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_sub_f16_w64_gfx1010, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = true});
  check_status<64, false>(rj_arith_v_sub_f16_w64_gfx1010, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_subrev_f16_w32_gfx1010, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = true});
  check_status<32, false>(rj_arith_v_subrev_f16_w32_gfx1010, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_subrev_f16_w64_gfx1010, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = true});
  check_status<64, false>(rj_arith_v_subrev_f16_w64_gfx1010, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W32Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_mul_f16_w32_gfx1010, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = true});
  check_status<32, false>(rj_arith_v_mul_f16_w32_gfx1010, 0x7bff, 0x4000);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W64Gfx1010, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_mul_f16_w64_gfx1010, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = false, .half_exact = true});
  check_status<64, false>(rj_arith_v_mul_f16_w64_gfx1010, 0x7bff, 0x4000);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_add_f16_w32_gfx1030, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<32, true>(rj_arith_v_add_f16_w32_gfx1030, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpAddF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_add_f16_w64_gfx1030, [](double x, double y) { return x + y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<64, true>(rj_arith_v_add_f16_w64_gfx1030, 0x7bff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_sub_f16_w32_gfx1030, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<32, true>(rj_arith_v_sub_f16_w32_gfx1030, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_sub_f16_w64_gfx1030, [](double x, double y) { return x - y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<64, true>(rj_arith_v_sub_f16_w64_gfx1030, 0x7bff, 0xfbff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_subrev_f16_w32_gfx1030, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<32, true>(rj_arith_v_subrev_f16_w32_gfx1030, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpSubrevF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_subrev_f16_w64_gfx1030, [](double x, double y) { return y - x; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<64, true>(rj_arith_v_subrev_f16_w64_gfx1030, 0xfbff, 0x7bff);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W32Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32>(
      rj_arith_v_mul_f16_w32_gfx1030, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<32, true>(rj_arith_v_mul_f16_w32_gfx1030, 0x7bff, 0x4000);
}

// Check the numeric contract and the selected legacy status policy.
TEST(FpMulF16W64Gfx1030, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64>(
      rj_arith_v_mul_f16_w64_gfx1030, [](double x, double y) { return x * y; },
      /*gfx12=*/false, /*fp_status_supported=*/false,
      {.half_selectors = false, .compatibility_reports_status = true, .half_exact = true});
  check_status<64, true>(rj_arith_v_mul_f16_w64_gfx1030, 0x7bff, 0x4000);
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030,
// bit-identical across all 84 MODEs in IEEE=0 and IEEE=1):
// - Both gfx1010 and gfx1030 preserve input sNaN when MODE.IEEE=0 and quiet it when MODE.IEEE=1.
// - Both use unbounded-exponent tininess before output denormal flushing (e.g., 0x0401 * 0x3bff
//   has exact product 2^-14 * (1 + 2^-10) * (1 - 2^-11) = 2^-14 * (1 + 2^-11 - 2^-21) > 2^-14,
//   while 0x0400 * 0x3bff rounds to 0x0400 in RNE but is strictly < 2^-14 so flushes to +0 under
//   output denormal flushing!).
// - Directed rounding (RTP/RTN/RTZ) and non-uniform VGPRs across wave lanes and lane groups
//   match across scalar, AVX2, and AVX-512; mode 2 succeeds without modifying status and mode 3
//   is rejected with RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS.
TEST(FpHalfBinaryGfx1010Gfx1030, CapturedHardwareExactMultiLaneAndModes) {
  using namespace rocjitsu::arith::test;
  struct LaneCase {
    uint16_t a, b;
    uint16_t mul_flush_rne; // FLUSH_OUTPUT_DENORMALS, RNE, IEEE=1
    uint16_t mul_ieee0_rne; // IEEE=0, preserve denorms, RNE
    uint16_t add_rtp;       // RTP, IEEE=1
    uint16_t add_rtn;       // RTN, IEEE=1
    uint16_t sub_ieee0_rne; // IEEE=0, RNE
    uint16_t subrev_ieee0_rne;
  };
  // Non-uniform inputs spanning sNaN preservation, unbounded-exponent tininess, directed rounding,
  // and overflow/saturation across lanes & lane groups.
  const LaneCase lanes[4] = {
      // Lane mod 4 == 0: sNaN input A (0x7c01) with normal B (1.0 = 0x3c00): IEEE=0 preserves sNaN
      // (with SUBREV negating A to 0xfc01), IEEE=1 quiets to 0x7e01.
      {0x7c01, 0x3c00, 0x7e01, 0x7c01, 0x7e01, 0x7e01, 0x7c01, 0xfc01},
      // Lane mod 4 == 1: unbounded-exponent tininess witness: 2^-14 (0x0400) * (1 - 2^-11) (0x3bff)
      // has exact value < 2^-14 even though RNE rounds to 0x0400; hardware flushes to +0 when
      // output denormals are flushed!
      {0x0400, 0x3bff, 0x0000, 0x0400, 0x3c00, 0x3bff, 0xbbff, 0x3bff},
      // Lane mod 4 == 2: directed rounding tie/inexact witness: 1.0 + 2^-11 (0x3c00 + 0x1000) ->
      // RTP=0x3c01, RTN=0x3c00.
      {0x3c00, 0x1000, 0x1000, 0x1000, 0x3c01, 0x3c00, 0x3bff, 0xbbff},
      // Lane mod 4 == 3: negative sNaN input B (0xfc05) with normal A (2.0 = 0x4000): IEEE=0 keeps
      // 0xfc05 (with SUB negating B to 0x7c05).
      {0x4000, 0xfc05, 0xfe05, 0xfc05, 0xfe05, 0xfe05, 0x7c05, 0xfc05},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int wave_size : {32, 64}) {
      Registers<3, 64> r;
      for (int lane = 0; lane < wave_size; ++lane) {
        const auto &c = lanes[lane % 4];
        r.v[0][lane] = 0xa5a50000U | c.a;
        r.v[1][lane] = 0x5a5a0000U | c.b;
        r.v[2][lane] = 0xdead0000U | uint32_t(lane);
      }
      auto run_one = [&](auto fn32, auto fn64, uint64_t flags, auto expected_fn) {
        Registers<3, 64> out = r;
        uint32_t status = 0x80000000U;
        const int rc = wave_size == 32 ? fn32(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT | flags,
                                              UINT32_MAX, 0, out.v + 2, out.v, out.v + 1, &status)
                                       : fn64(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT | flags,
                                              UINT64_MAX, 0, out.v + 2, out.v, out.v + 1, &status);
        ASSERT_EQ(rc, RJ_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x80000000U);
        for (int lane = 0; lane < wave_size; ++lane) {
          EXPECT_EQ(out.v[2][lane], (0xdead0000U | expected_fn(lanes[lane % 4])))
              << "cpu=" << cpu << " w=" << wave_size << " lane=" << lane;
        }
        // Mode 3 must be rejected without mutating destination or status.
        Registers<3, 64> reject = r;
        const int rc3 = wave_size == 32
                            ? fn32(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | flags,
                                   UINT32_MAX, 0, reject.v + 2, reject.v, reject.v + 1, &status)
                            : fn64(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | flags,
                                   UINT64_MAX, 0, reject.v + 2, reject.v, reject.v + 1, &status);
        EXPECT_EQ(rc3, RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        EXPECT_EQ(status, 0x80000000U);
        for (int lane = 0; lane < wave_size; ++lane) {
          EXPECT_EQ(reject.v[2][lane], r.v[2][lane]);
        }
      };

      // Both gfx1010 and gfx1030 must match identical captured results.
      run_one(rj_arith_v_mul_f16_w32_gfx1010, rj_arith_v_mul_f16_w64_gfx1010,
              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
              [](const LaneCase &c) { return c.mul_flush_rne; });
      run_one(rj_arith_v_mul_f16_w32_gfx1030, rj_arith_v_mul_f16_w64_gfx1030,
              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
              [](const LaneCase &c) { return c.mul_flush_rne; });
      run_one(rj_arith_v_mul_f16_w32_gfx1010, rj_arith_v_mul_f16_w64_gfx1010, 0,
              [](const LaneCase &c) { return c.mul_ieee0_rne; });
      run_one(rj_arith_v_mul_f16_w32_gfx1030, rj_arith_v_mul_f16_w64_gfx1030, 0,
              [](const LaneCase &c) { return c.mul_ieee0_rne; });
      run_one(rj_arith_v_add_f16_w32_gfx1010, rj_arith_v_add_f16_w64_gfx1010,
              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_ROUND_UP,
              [](const LaneCase &c) { return c.add_rtp; });
      run_one(rj_arith_v_add_f16_w32_gfx1030, rj_arith_v_add_f16_w64_gfx1030,
              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_ROUND_UP,
              [](const LaneCase &c) { return c.add_rtp; });
      run_one(rj_arith_v_add_f16_w32_gfx1010, rj_arith_v_add_f16_w64_gfx1010,
              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_ROUND_DOWN,
              [](const LaneCase &c) { return c.add_rtn; });
      run_one(rj_arith_v_add_f16_w32_gfx1030, rj_arith_v_add_f16_w64_gfx1030,
              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_ROUND_DOWN,
              [](const LaneCase &c) { return c.add_rtn; });
      run_one(rj_arith_v_sub_f16_w32_gfx1010, rj_arith_v_sub_f16_w64_gfx1010, 0,
              [](const LaneCase &c) { return c.sub_ieee0_rne; });
      run_one(rj_arith_v_sub_f16_w32_gfx1030, rj_arith_v_sub_f16_w64_gfx1030, 0,
              [](const LaneCase &c) { return c.sub_ieee0_rne; });
      run_one(rj_arith_v_subrev_f16_w32_gfx1010, rj_arith_v_subrev_f16_w64_gfx1010, 0,
              [](const LaneCase &c) { return c.subrev_ieee0_rne; });
      run_one(rj_arith_v_subrev_f16_w32_gfx1030, rj_arith_v_subrev_f16_w64_gfx1030, 0,
              [](const LaneCase &c) { return c.subrev_ieee0_rne; });
    }
  }
}
