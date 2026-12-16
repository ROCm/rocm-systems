// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for fused arithmetic across FP widths, aliases, FP-status reporting, and guest controls.

#include "common/cpu.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "fp/captured_gfx11_test.h"
#include "fp/elementwise.h"
#include "fp/fma_dpp_test.h"
#include "fp/fma_reference.h"
#include "fp/fma_simd_test.h"
#include "fp/fma_test.h"
#include "fp/half_fma_test.h"
#include "fp/reference.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include <array>
#include <bit>
#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

namespace {

// The status pointer is an output of the whole wave. An upper-half-only
// invocation must reject missing storage before it reads any operand.
TEST(RdnaArithmeticStorage, ActiveReportingRequiresStorageBeforeInputs) {
  constexpr uint64_t report = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  constexpr uint64_t upper = uint64_t{1} << 63;
  for (uint64_t exec : {uint64_t{0}, upper}) {
    const int expected = exec ? RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS : RJ_INTERNAL_ARITH_SUCCESS;
    for (auto add :
         {rj_internal_arith_v_add_f16_w64_gfx11, rj_internal_arith_v_add_f32_w64_gfx10,
          rj_internal_arith_v_add_f32_w64_gfx12, rj_internal_arith_v_pk_add_f16_w64_gfx1201,
          rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx11}) {
      EXPECT_EQ(add(report, exec, 0, nullptr, nullptr, nullptr, nullptr), expected);
    }
    for (auto fma : {rj_internal_arith_v_fma_f16_w64_gfx11, rj_internal_arith_v_fma_f16_w64_gfx12,
                     rj_internal_arith_v_fma_f32_w64_gfx10, rj_internal_arith_v_fma_f32_w64_gfx12,
                     rj_internal_arith_v_pk_fma_f16_w64_gfx12}) {
      EXPECT_EQ(fma(report, exec, 0, nullptr, nullptr, nullptr, nullptr, nullptr), expected);
    }
    EXPECT_EQ(rj_internal_arith_v_fmaak_f32_w64_gfx10(report, exec, 0, nullptr, nullptr, nullptr, 0,
                                                      nullptr),
              expected);
    EXPECT_EQ(rj_internal_arith_v_fmamk_f32_w64_gfx12(report, exec, 0, nullptr, nullptr, 0, nullptr,
                                                      nullptr),
              expected);
  }
}

// FP exception contributions from the inherited rocjitsu model and the
// old suite's gfx1201-validated cases. Test each cause alone, then accumulated;
// an inactive exceptional lane must not contribute. No host flags are read.
using rocjitsu::arith::test::StatusCase;

const StatusCase status_cases_f16[] = {
    {0x3c00U, 0x3c00U, 0x0U, 0},
    {0x0U, 0x7c00U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x7bffU, 0x4000U, 0x0U,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3c01U, 0x3c01U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x1U, 0x3800U, 0x0U,
     RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
         RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
};
} // namespace

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmaF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<32, /*Packed=*/false, /*Accumulate=*/false>(
      rj_internal_arith_v_fma_f16_w32_gfx12, /*gfx12=*/true, status_cases_f16);
}

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmaF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<32, /*Packed=*/false, /*Accumulate=*/false>(
      rj_internal_arith_v_fma_f16_w32, /*gfx12=*/false, status_cases_f16);
}

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmaF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<64, /*Packed=*/false, /*Accumulate=*/false>(
      rj_internal_arith_v_fma_f16_w64_gfx12, /*gfx12=*/true, status_cases_f16);
}

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmaF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<64, /*Packed=*/false, /*Accumulate=*/false>(
      rj_internal_arith_v_fma_f16_w64, /*gfx12=*/false, status_cases_f16);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 32>(rj_internal_arith_v_fma_f32_w32_gfx12, /*gfx12=*/true);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 32>(rj_internal_arith_v_fma_f32_w32, /*gfx12=*/false);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 64>(rj_internal_arith_v_fma_f32_w64_gfx12, /*gfx12=*/true);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 64>(rj_internal_arith_v_fma_f32_w64, /*gfx12=*/false);
}

TEST(FpFmaF16W32Gfx12, Dpp16) {
  rocjitsu::arith::test::check_fma_dpp16<32, true>(rj_internal_arith_v_fma_f16_w32_gfx12);
}
TEST(FpFmaF32W32Gfx11, Dpp16) {
  rocjitsu::arith::test::check_fma_dpp16<32>(rj_internal_arith_v_fma_f32_w32);
}
TEST(FpFmaF16W32Gfx11, Dpp16) {
  rocjitsu::arith::test::check_fma_dpp16<32, true>(rj_internal_arith_v_fma_f16_w32);
}
TEST(FpFmaF32W32Gfx12, Dpp16) {
  rocjitsu::arith::test::check_fma_dpp16<32>(rj_internal_arith_v_fma_f32_w32_gfx12);
}
TEST(FpFmaF32W64Gfx12, Dpp16) {
  rocjitsu::arith::test::check_fma_dpp16<64>(rj_internal_arith_v_fma_f32_w64_gfx12);
}
TEST(FpFmaF16W64Gfx12, Dpp16) {
  rocjitsu::arith::test::check_fma_dpp16<64, true>(rj_internal_arith_v_fma_f16_w64_gfx12);
}

// Halfway additions distinguish guest rounding, and a tiny product distinguishes
// both guest flushing controls. These witnesses use exactly representable inputs.
template <bool Half, typename Call> static void check_guest_controls(Call call) {
  using namespace rocjitsu::arith::test;
  constexpr uint32_t one = Half ? 0x3c00U : 0x3f800000U;
  constexpr uint32_t half_ulp = Half ? 0x1000U : 0x33800000U;
  for (uint64_t cpu : supported_cpu_levels()) {
    if constexpr (Half) {
      // Both sums round to the same FP32 midpoint. Only lane 1 is below the tininess threshold.
      Registers<4, 32> r;
      r.v[0][0] = 0x0800;
      r.v[1][0] = 0x8800;
      r.v[0][1] = 0x0842;
      r.v[1][1] = 0x8784;
      r.v[2][0] = r.v[2][1] = 0x0400;
      r.v[3][0] = r.v[3][1] = 0;
      for (bool flush : {false, true}) {
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0),
                       3, flush ? 0 : RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3], r.v[0], r.v[1], r.v[2],
                       nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0], flush ? 0x0400u : 0x0800u);
        EXPECT_EQ(r.v[3][1], 0u);
      }
    }
    if constexpr (!Half) {
      // Existing rocjitsu FmaF32FlushesTinySignificandBeforePacking witness.
      Registers<4, 32> r;
      r.v[0][0] = r.v[1][0] = 1;
      r.v[2][0] = 0x007fffff;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                     1, 0, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], 0U);

      // A flushed subnormal times infinity overrides the addend's NaN payload.
      r.v[0][0] = r.v[1][1] = 1;
      r.v[1][0] = r.v[0][1] = 0x7f800000;
      r.v[2][0] = r.v[2][1] = 0x7fc12345;
      for (uint64_t flush : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS}) {
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | flush, 3, 0, r.v[3],
                       r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint32_t expected = flush ? 0xffc00000U : 0x7fc12345U;
        EXPECT_EQ(r.v[3][0], expected);
        EXPECT_EQ(r.v[3][1], expected);
      }
    }

    for (uint64_t rounding : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP,
                              RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      if constexpr (!Half) {
        // Tiny negative product promotes to minimum normal only after significand rounding.
        Registers<4, 32> boundary;
        boundary.v[0][0] = 0x80000001;
        boundary.v[1][0] = 1;
        boundary.v[2][0] = 0x00800000;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | rounding |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                       1, 0, boundary.v[3], boundary.v[0], boundary.v[1], boundary.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(boundary.v[3][0],
                  rounding == 0 || rounding == RJ_INTERNAL_ARITH_FP_ROUND_UP ? 0x00800000U : 0U);
      }
      Registers<4, 32> r;
      r.v[0][0] = r.v[1][0] = one;
      r.v[2][0] = half_ulp;
      r.v[3][0] = 0;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | rounding, 1, 0, r.v[3],
                     r.v[0], r.v[1], r.v[2], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], one + (rounding == RJ_INTERNAL_ARITH_FP_ROUND_UP));
      // Loose may keep host nearest rounding under the same guest control word.
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | rounding, 1, 0, r.v[3], r.v[0],
                     r.v[1], r.v[2], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      expect_fp(r.v[3][0], one, Half ? 16 : 32, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                /*atol=*/0, /*rtol=*/Half ? 1e-3 : 1e-6);
    }
    for (uint64_t flushing : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
      for (uint64_t semantics :
           {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
        Registers<4, 32> r;
        r.v[0][0] = 1;
        r.v[1][0] = one;
        r.v[2][0] = r.v[3][0] = 0;
        ASSERT_EQ(call(cpu | semantics | flushing, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0], flushing ? 0U : 1U);
      }
    }
  }
}
TEST(FpFmaF16W32Gfx12, GuestControls) {
  check_guest_controls<true>(rj_internal_arith_v_fma_f16_w32_gfx12);
}
TEST(FpFmaF32W32Gfx12, GuestControls) {
  check_guest_controls<false>(rj_internal_arith_v_fma_f32_w32_gfx12);
}
// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_fma<64, 32>(rj_internal_arith_v_fma_f64_w32_gfx12, /*gfx12=*/true);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_fma<64, 32>(rj_internal_arith_v_fma_f64_w32, /*gfx12=*/false);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_fma<64, 64>(rj_internal_arith_v_fma_f64_w64_gfx12, /*gfx12=*/true);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmaF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_fma<64, 64>(rj_internal_arith_v_fma_f64_w64, /*gfx12=*/false);
}

// RDNA2 shares the captured pre-GFX12 value and status model.
TEST(FpFmaF64W32Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_fma<64, 32>(rj_internal_arith_v_fma_f64_w32_gfx10, /*gfx12=*/false);
}

TEST(FpFmaF64W64Gfx10, Arithmetic) {
  rocjitsu::arith::test::check_fma<64, 64>(rj_internal_arith_v_fma_f64_w64_gfx10, /*gfx12=*/false);
}

// gfx1201 WAVE_EXCP_FLAG_USER observations under MODE=0xf0 (RNE, preserve denormals).
// FP16_OVFL rows additionally set MODE bit 23 (MODE=0x008000f0).
// These cases distinguish tininess, NaN suppression, and finite saturation.
template <int Lanes, typename Call> static void check_fma16_status(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  constexpr Mask high_lane = Mask(1) << (Lanes - 1);
  const struct {
    uint16_t a, b, c, expected;
    uint32_t causes;
    uint64_t flags;
    uint32_t instruction_flags = 0;
  } cases[] = {
      {0x3c00, 0x3c00, 0, 0x3c00, 0, 0},
      {0x3c01, 0x3c01, 0, 0x3c02, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT, 0},
      {1, 0x3800, 0, 0,
       RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
           RJ_INTERNAL_ARITH_EXCEPTION_INEXACT,
       0},
      // gfx1201 VOP3 lane 31, EXEC=0x80000000, MODE=0x010000f0.
      {0x3c00, 0x3c00, 0x7c01, 0x7e01, RJ_INTERNAL_ARITH_EXCEPTION_INVALID, 0},
      {0x3c00, 0x7c00, 0xfc00, 0xfe00, RJ_INTERNAL_ARITH_EXCEPTION_INVALID, 0},
      {0, 0x7c00, 1, 0xfe00, RJ_INTERNAL_ARITH_EXCEPTION_INVALID, 0},

      // Also observed by the reviewer on gfx1201 (R9700), with and without FP16_OVFL.
      {1, 0xb800, 0x0400, 0x0400,
       RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
           RJ_INTERNAL_ARITH_EXCEPTION_INEXACT,
       0},
      {1, 0xb400, 0x0400, 0x0400,
       RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT, 0},
      {0x0400, 0x3bff, 0, 0x0400,
       RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT, 0},
      {1, 0x3c00, 0, 1, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM, 0},
      {1, 0x3c00, 0x7e00, 0x7e00, 0, 0},
      {1, 0x7c00, 0, 0x7c00, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM, 0},
      {0x7c01, 0x3c00, 0, 0x7e01, RJ_INTERNAL_ARITH_EXCEPTION_INVALID, 0},
      {0x7e02, 0x7c01, 0, 0x7e02, RJ_INTERNAL_ARITH_EXCEPTION_INVALID, 0},
      {0x7c00, 0x3c00, 0xfc00, 0xfe00, RJ_INTERNAL_ARITH_EXCEPTION_INVALID, 0},
      {0x7c00, 0x3c00, 0x7c00, 0x7c00, 0, 0},
      {1, 0x7c00, 0x7c00, 0x7c00, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM, 0},
      {0x7bff, 0x4000, 0, 0x7bff,
       RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT,
       RJ_INTERNAL_ARITH_FP16_OVFL},
      // gfx1201 Wave32, RNE, preserved denormals: OMOD changes the reported causes.
      {0x7800, 0x3c00, 0, 0x7c00, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW, 0,
       RJ_INTERNAL_ARITH_ALU_OMOD_2},
      {0x7400, 0x3c00, 0, 0x7c00, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW, 0,
       RJ_INTERNAL_ARITH_ALU_OMOD_4},
      {0x3c01, 0x3c01, 0, 0x4002, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2},
      {0x0400, 0x3bff, 0, 0, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2},
      {1, 0x3c00, 0x3c00, 0x4000, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM, 0,
       RJ_INTERNAL_ARITH_ALU_OMOD_2},
  };
  constexpr uint32_t preserved = 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &sample : cases) {
      SCOPED_TRACE(testing::Message() << "cpu=" << cpu << " a=" << sample.a << " b=" << sample.b
                                      << " c=" << sample.c << " flags=" << sample.flags);
      Registers<4, Lanes> r;
      r.v[0][Lanes - 1] = sample.a;
      r.v[1][Lanes - 1] = sample.b;
      r.v[2][Lanes - 1] = sample.c;
      uint32_t status = preserved;
      ASSERT_EQ(
          call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | sample.flags,
               high_lane, sample.instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2], &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(uint16_t(r.v[3][Lanes - 1]), sample.expected);
      EXPECT_EQ(status, preserved | sample.causes);
    }
    for (uint32_t instruction_flags : {0U, RJ_INTERNAL_ARITH_ALU_OMOD_2}) {
      // Each exceptional lane contributes independently, and masked lanes contribute nothing.
      for (Mask exec_mask : {Mask(0), Mask(1), high_lane, high_lane | Mask(1)}) {
        SCOPED_TRACE(testing::Message() << "cpu=" << cpu << " exec_mask=" << exec_mask);
        Registers<4, Lanes> r;
        r.v[0][0] = 0;
        r.v[1][0] = 0x7c00;
        r.v[2][0] = 0;
        r.v[0][Lanes - 1] = 0x7bff;
        r.v[1][Lanes - 1] = 0x4000;
        r.v[2][Lanes - 1] = 0;
        uint32_t status = preserved;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, exec_mask,
                       instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        uint32_t expected = preserved;
        if (exec_mask & 1) {
          expected |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
        }
        if (exec_mask & high_lane) {
          expected |= RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
                      (instruction_flags ? 0 : RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
        }
        EXPECT_EQ(status, expected);
      }
    }
  }
}

// The architectural causes accumulate identically across both EXEC widths.
TEST(FpFmaF16W32Gfx12, StatusBoundariesAndExec) {
  check_fma16_status<32>(rj_internal_arith_v_fma_f16_w32_gfx12);
}
TEST(FpFmaF16W64Gfx12, StatusBoundariesAndExec) {
  check_fma16_status<64>(rj_internal_arith_v_fma_f16_w64_gfx12);
}

// Directed numeric regression cases shared across wave widths.
template <int Lanes, typename Call> void check_fma16_rounding_boundaries(Call call) {
  using namespace rocjitsu::arith::test;
  struct Case {
    uint16_t a, b, c, expected, saturated;
    uint32_t expected_status;
  };
  const Case cases[] = {
      // Overflow is classified after rounding, not by comparison with 65504.
      {0x4300, 0x7492, 0, 0x7c00, 0x7bff,
       RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x88e4, 0x0a8b, 0x81ff, 0x81ff, 0x81ff,
       RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
           RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x32f9, 0xb0b7, 0x3780, 0x36fd, 0x36fd, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x4300, 0x7492, 0x9400, 0x7bff, 0x7bff, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0xc300, 0x7492, 0x1400, 0xfbff, 0xfbff, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x7bff, 0x4000, 0, 0x7c00, 0x7bff,
       RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0xfbff, 0x4000, 0, 0xfc00, 0xfbff,
       RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x7c00, 0x3c00, 0, 0x7c00, 0x7c00, 0},
      {0xfc00, 0x3c00, 0, 0xfc00, 0xfc00, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      // These goldens distinguish single rounding; Loose arithmetic is checked separately.
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
        continue;
      }
      for (uint64_t fp_flags : {uint64_t{0}, RJ_INTERNAL_ARITH_FP16_OVFL}) {
        for (const auto &sample : cases) {
          SCOPED_TRACE(testing::Message()
                       << "cpu=" << cpu << " semantics=" << semantics << " fp_flags=" << fp_flags
                       << " a=" << sample.a << " b=" << sample.b << " c=" << sample.c);
          Registers<4, Lanes> r;
          r.v[0][0] = sample.a;
          r.v[1][0] = sample.b;
          r.v[2][0] = sample.c;
          uint32_t status = 0;
          ASSERT_EQ(call(cpu | semantics | fp_flags, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(uint16_t(r.v[3][0]), fp_flags ? sample.saturated : sample.expected);
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            EXPECT_EQ(status, sample.expected_status);
          }
        }
      }
    }
  }
}
TEST(FpFmaF16W32Gfx12, RoundingBoundaries) {
  check_fma16_rounding_boundaries<32>(rj_internal_arith_v_fma_f16_w32_gfx12);
}
TEST(FpFmaF16W64Gfx12, RoundingBoundaries) {
  check_fma16_rounding_boundaries<64>(rj_internal_arith_v_fma_f16_w64_gfx12);
}

// Directed numeric regression cases shared across wave widths.
template <int Lanes, bool Rdna3 = false, typename Call>
void check_fma16_exact_encodings(Call call) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint16_t a, b, c, expected;
    uint64_t flags;
  } cases[] = {
      // MODE.IEEE=0: gfx11 preserves the selected signaling NaN; gfx12 quiets it.
      {0x3c00, 0x7c05, 0x7c07, Rdna3 ? 0x7c05U : 0x7e05U, 0}, // B precedes C.
      {0x3c00, 0x3c00, 0x7c07, Rdna3 ? 0x7c07U : 0x7e07U, 0}, // C selected.

      {0x7e01, 0x7c03, 0, 0x7e01, 0},      // Earlier qNaN beats later sNaN.
      {0x3c00, 0x7e05, 0x7d07, 0x7e05, 0}, // B NaN beats C sNaN.
      {0x7c00, 0x3c00, 0xfc00, 0xfe00, 0}, // Opposite infinities.
      {0x8000, 0x3c00, 0x8000, 0x8000, 0}, // Matching negative zeros.
      {0x8001, 0x3800, 0, 0x8000, 0},      // Negative halfway underflow.
      {0x0001, 0x3800, 0, 0x0000, 0},      // Tie rounds to even zero.
      {0x0003, 0x3800, 0, 0x0002, 0},      // Tie rounds up to even subnormal.

      {0x4782, 0xda00, 0x03e1, 0xe5a1, 0},                      // Rounding witness.
      {0, 0x7c00, 0x7e01, 0xfe00, 0},                           // Invalid product precedes C NaN.
      {0x7c03, 0x7e01, 0, Rdna3 ? 0x7c03U : 0x7e03U, 0},        // Select the first source NaN.
      {0x7bff, 0x7bff, 0, 0x7c00, 0},                           // Finite overflow.
      {0x7bff, 0x7bff, 0, 0x7bff, RJ_INTERNAL_ARITH_FP16_OVFL}, // Saturate finite overflow.
      {0x3c00, 0x3c00, 0xbc00, 0, 0},                           // Exact cancellation.
      {1, 0x3c00, 0, 1, 0},                                     // Exact subnormal result.
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      if (Rdna3 && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
        continue;
      }
      for (const auto &sample : cases) {
        SCOPED_TRACE(testing::Message()
                     << "cpu=" << cpu << " semantics=" << semantics << " a=" << sample.a
                     << " b=" << sample.b << " c=" << sample.c << " flags=" << sample.flags);
        Registers<4, Lanes> r;
        r.v[0][0] = sample.a;
        r.v[1][0] = sample.b;
        r.v[2][0] = sample.c;
        uint32_t status = 0;
        ASSERT_EQ(
            call(cpu | semantics | sample.flags, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2], &status),
            RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(uint16_t(r.v[3][0]), sample.expected);
      }
    }
  }
}
TEST(FpFmaF16W32Gfx12, ExactEncodings) {
  check_fma16_exact_encodings<32>(rj_internal_arith_v_fma_f16_w32_gfx12);
}
TEST(FpFmaF16W64Gfx12, ExactEncodings) {
  check_fma16_exact_encodings<64>(rj_internal_arith_v_fma_f16_w64_gfx12);
}
TEST(FpFmaF16W32Gfx11, ExactEncodings) {
  check_fma16_exact_encodings<32, true>(rj_internal_arith_v_fma_f16_w32);
}
TEST(FpFmaF16W64Gfx11, ExactEncodings) {
  check_fma16_exact_encodings<64, true>(rj_internal_arith_v_fma_f16_w64);
}

// Directed numeric regression cases shared across wave widths.
template <int Lanes, bool Rdna3 = false, typename Call>
void check_fma32_exact_encodings(Call call) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t a, b, c, expected;
  } cases[] = {
      // Boundary encodings confirmed by the gfx1201 probes in PR #13939's review.
      {0x3f7fffff, 0x3f800000, 0x33000000, 0x3f800000}, // Carry into next binade.
      {1, 0x3f400000, 0, 1},                            // Above underflow midpoint.
      {1, 0x3f000000, 0, 0},                            // Tie to even zero.
      {0x7f800000, 0x3f800000, 0xff800000, 0xffc00000}, // Opposite infinities.
      {0x3f800000, 0x7f800001, 0x7fc00002, Rdna3 ? 0x7f800001U : 0x7fc00001U}, // B NaN precedes C.
      {0x7f7fffff, 0x40000000, 0, 0x7f800000},                                 // Finite overflow.
      {0x007fffff, 0x3f800001, 0, 0x00800000},                                 // Promote to normal.
      {0x3f800001, 0x3f7ffffe, 0xbf800000, 0xa8800000}, // Fused cancellation.
      {0, 0x7f800000, 0x7fc12345, 0xffc00000},          // Invalid product beats C NaN.
      {0x7f800003, 0x7fc00005, 0,
       Rdna3 ? 0x7f800003U : 0x7fc00003U},              // Select the first source NaN.
      {0x80000000, 0x3f800000, 0x80000000, 0x80000000}, // Matching negative zeros.
      {3, 0x3f000000, 0, 2},                            // Subnormal halfway rounds to even.
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (uint64_t fp_flags : {uint64_t{0}, RJ_INTERNAL_ARITH_FP16_OVFL}) {
        for (const auto &sample : cases) {
          SCOPED_TRACE(testing::Message()
                       << "cpu=" << cpu << " semantics=" << semantics << " fp_flags=" << fp_flags
                       << " a=" << sample.a << " b=" << sample.b << " c=" << sample.c);
          Registers<4, Lanes> r;
          r.v[0][0] = sample.a;
          r.v[1][0] = sample.b;
          r.v[2][0] = sample.c;
          ASSERT_EQ(call(cpu | semantics | fp_flags, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[3][0], sample.expected);
        }
      }
    }
  }
}
TEST(FpFmaF32W32Gfx12, ExactEncodings) {
  check_fma32_exact_encodings<32>(rj_internal_arith_v_fma_f32_w32_gfx12);
}
TEST(FpFmaF32W64Gfx12, ExactEncodings) {
  check_fma32_exact_encodings<64>(rj_internal_arith_v_fma_f32_w64_gfx12);
}
TEST(FpFmaF32W32Gfx11, ExactEncodings) {
  check_fma32_exact_encodings<32, true>(rj_internal_arith_v_fma_f32_w32);
}
TEST(FpFmaF32W64Gfx11, ExactEncodings) {
  check_fma32_exact_encodings<64, true>(rj_internal_arith_v_fma_f32_w64);
}

// Literal OMOD boundaries: directed overflow, signed zero, and FP16 saturation.
// gfx11 shares this model when output flushing enables OMOD and IEEE is clear.
namespace {
struct OmodCase {
  uint32_t a, b, c, expected;
  uint32_t instruction_flags;
  uint64_t guest;
};

// Check raw encodings, including the sign of zero, in both wave sizes and CPU paths.
template <int Lanes, bool Half, typename Call, size_t N>
void check_omod_rounding(Call call, bool gfx12, const OmodCase (&cases)[N]) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  for (uint64_t cpu : supported_cpu_levels()) {
    constexpr uint32_t one = Half ? 0x3c00U : 0x3f800000U;
    constexpr uint32_t sign = Half ? 0x8000U : 0x80000000U;
    // Cancellation takes the guest rounding sign; matching zero terms keep their sign.
    for (uint64_t rounding : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP,
                              RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      const uint32_t zero_cases[][4] = {
          {one, one, one | sign, rounding == RJ_INTERNAL_ARITH_FP_ROUND_DOWN ? sign : 0U},
          {0, one, 0, 0},
          {sign, one, sign, sign}};
      for (const auto &sample : zero_cases) {
        Registers<4, Lanes> regs;
        regs.v[0][Lanes - 1] = sample[0];
        regs.v[1][Lanes - 1] = sample[1];
        regs.v[2][Lanes - 1] = sample[2];
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | rounding,
                       Mask(1) << (Lanes - 1), 0, regs.v[3], regs.v[0], regs.v[1], regs.v[2],
                       nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(regs.v[3][Lanes - 1] & (Half ? 0xffffU : 0xffffffffU), sample[3]);
      }
    }
    // Unlike gfx11, gfx12 retains OMOD under IEEE mode, with either output-denormal setting.
    if (gfx12) {
      for (uint64_t flushing : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
        Registers<4, Lanes> regs;
        regs.v[0][0] = regs.v[1][0] = one;
        regs.v[2][0] = 0;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE | flushing,
                       1, RJ_INTERNAL_ARITH_ALU_OMOD_2, regs.v[3], regs.v[0], regs.v[1], regs.v[2],
                       nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(regs.v[3][0] & (Half ? 0xffffU : 0xffffffffU), Half ? 0x4000U : 0x40000000U);
      }
    }
    for (const auto &sample : cases) {
      Registers<4, Lanes> regs;
      regs.v[0][Lanes - 1] = sample.a;
      regs.v[1][Lanes - 1] = sample.b;
      regs.v[2][Lanes - 1] = sample.c;
      uint64_t guest = sample.guest | (gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
      uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | guest;
      ASSERT_EQ(call(flags, Mask(1) << (Lanes - 1), sample.instruction_flags, regs.v[3], regs.v[0],
                     regs.v[1], regs.v[2], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(regs.v[3][Lanes - 1] & (Half ? 0xffffU : 0xffffffffU), sample.expected);
      if constexpr (Half) {
        EXPECT_EQ(half_fma_reference::evaluate(sample.a, sample.b, sample.c,
                                               sample.instruction_flags,
                                               guest & RJ_INTERNAL_ARITH_FP16_OVFL, guest, !gfx12),
                  sample.expected);
      }
    }
  }
}
} // namespace

TEST(FpFmaF16, GuestOmodRounding) {
  const OmodCase cases[] = {
      {0x7800, 0x3c00, 0, 0x7bff, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP_ROUND_DOWN},
      {0x7800, 0x3c00, 0, 0x7bff, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0xf800, 0x3c00, 0, 0xfbff, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP_ROUND_UP},
      {0xf800, 0x3c00, 0, 0xfbff, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0x7400, 0x3c00, 0, 0x7bff, RJ_INTERNAL_ARITH_ALU_OMOD_4, RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0x0001, 0x3900, 0x03ff, 0x0800, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP_ROUND_UP},
      {0x07ff, 0x3c00, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
      {0x87ff, 0x3c00, 0, 0x8000, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
      {0x8001, 0x3c00, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
      {0x7800, 0x3c00, 0, 0x7bff, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7bff, 0x4000, 0, 0x77ff, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7bff, 0x4000, 0, 0x7c00, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
  };
  check_omod_rounding<32, true>(rj_internal_arith_v_fma_f16_w32_gfx12, true, cases);
  check_omod_rounding<64, true>(rj_internal_arith_v_fma_f16_w64_gfx12, true, cases);
  check_omod_rounding<32, true>(rj_internal_arith_v_fma_f16_w32, false, cases);
  check_omod_rounding<64, true>(rj_internal_arith_v_fma_f16_w64, false, cases);
}

TEST(FpFmaF32, GuestOmodRounding) {
  const OmodCase cases[] = {
      {0x7f000000, 0x3f800000, 0, 0x7f7fffff, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0xff000000, 0x3f800000, 0, 0xff7fffff, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0x7f000000, 0x3f800000, 0, 0x7f7fffff, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_FP_ROUND_DOWN},
      {0xff000000, 0x3f800000, 0, 0xff7fffff, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_FP_ROUND_UP},
      {0x7f000000, 0x3f800000, 0, 0x7f800000, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_FP_ROUND_UP},
      {0xff000000, 0x3f800000, 0, 0xff800000, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_FP_ROUND_DOWN},
      {0x00ffffff, 0x3f800000, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
      {0x80ffffff, 0x3f800000, 0, 0x80000000, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
      {0x80000001, 0x3f800000, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
  };
  check_omod_rounding<32, false>(rj_internal_arith_v_fma_f32_w32_gfx12, true, cases);
  check_omod_rounding<64, false>(rj_internal_arith_v_fma_f32_w64_gfx12, true, cases);
  check_omod_rounding<32, false>(rj_internal_arith_v_fma_f32_w32, false, cases);
  check_omod_rounding<64, false>(rj_internal_arith_v_fma_f32_w64, false, cases);
}

// Invalid routing and selectors reject before operand access, even with empty EXEC.
template <bool Half, typename Call> static void check_fma_invalid_controls(Call call) {
  using namespace rocjitsu::arith::test;
  uint64_t invalid[] = {RJ_INTERNAL_ARITH_DPP16 | (0x100ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT),
                        RJ_INTERNAL_ARITH_DPP16 | (0x110ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT),
                        RJ_INTERNAL_ARITH_DPP16 | (0x130ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT),
                        RJ_INTERNAL_ARITH_DPP16 | (0x142ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT),
                        RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16,
                        RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP_BOUND_CTRL,
                        Half ? (1ULL << 31) : uint64_t(RJ_INTERNAL_ARITH_ALU_HIGH_A),
                        Half ? (1ULL << 31) : uint64_t(RJ_INTERNAL_ARITH_ALU_HIGH_D)};
  for (uint64_t instruction_flags : invalid) {
    for (uint32_t exec_mask : {0U, ~0U}) {
      Registers<4, 32> input;
      auto r = input;
      uint32_t status = 0x80000000U;
      uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      EXPECT_EQ(call(flags, exec_mask, instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      r.expect_preserved(input, 0, 0);
      EXPECT_EQ(
          call(flags, exec_mask, instruction_flags, nullptr, nullptr, nullptr, nullptr, &status),
          RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(status, 0x80000000U);
    }
  }
  for (uint64_t invalid_flags : {uint64_t(1) << 63, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                                 RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16}) {
    EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | invalid_flags, 0,
                   0, nullptr, nullptr, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  }
  EXPECT_EQ(
      call(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr),
      RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
}
TEST(FpFmaF16W32Gfx12, InvalidControls) {
  check_fma_invalid_controls<true>(rj_internal_arith_v_fma_f16_w32_gfx12);
}
TEST(FpFmaF32W32Gfx12, InvalidControls) {
  check_fma_invalid_controls<false>(rj_internal_arith_v_fma_f32_w32_gfx12);
}

// gfx11 IEEE gates OMOD and NaN quieting; DX10 controls NaN clamping.
// Literal expectations cover each encoding without relying on the arithmetic oracle.
template <bool Half, int Lanes, typename Call> static void check_gfx11_controls(Call call) {
  using namespace rocjitsu::arith::test;
  constexpr uint32_t one = Half ? 0x3c00U : 0x3f800000U;
  constexpr uint32_t snan = Half ? 0x7c01U : 0x7f800001U;
  constexpr uint32_t quiet = Half ? 0x0200U : 0x00400000U;
  struct Case {
    uint64_t flags;
    uint32_t instruction_flags, a, expected;
  };
  const Case cases[] = {
      {RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, RJ_INTERNAL_ARITH_ALU_OMOD_2, one,
       Half ? 0x4000U : 0x40000000U},
      {RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, RJ_INTERNAL_ARITH_ALU_OMOD_4, one,
       Half ? 0x4400U : 0x40800000U},
      {RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, one,
       Half ? 0x3800U : 0x3f000000U},
      {RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
       RJ_INTERNAL_ARITH_ALU_OMOD_2, one, one},
      {0, 0, snan, snan},
      {RJ_INTERNAL_ARITH_FP_IEEE_MODE, 0, snan, snan | quiet},
      {0, RJ_INTERNAL_ARITH_ALU_CLAMP, snan, 0},
      {RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, RJ_INTERNAL_ARITH_ALU_CLAMP, snan, snan}};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &test : cases) {
      SCOPED_TRACE(testing::Message() << cpu << '/' << test.flags << '/' << test.instruction_flags);
      Registers<4, Lanes> r;
      r.v[0][Lanes - 1] = test.a;
      r.v[1][Lanes - 1] = one;
      r.v[2][Lanes - 1] = r.v[3][Lanes - 1] = 0;
      using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | test.flags,
                     Mask(1) << (Lanes - 1), test.instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2],
                     nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][Lanes - 1], test.expected);
    }
  }
}
TEST(FpFmaF16W64Gfx11, GuestControls) {
  check_gfx11_controls<true, 64>(rj_internal_arith_v_fma_f16_w64);
}
TEST(FpFmaF32W32Gfx11, GuestControls) {
  check_gfx11_controls<false, 32>(rj_internal_arith_v_fma_f32_w32);
}

// Loose and exact share DX10's NaN-preserving clamp policy.
TEST(FpFmaF32W32Gfx11, LooseNanClamp) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t guest : {uint64_t(0), RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}) {
      Registers<4, 32> r;
      r.v[0][0] = 0x7fc12345U;
      r.v[1][0] = 0x3f800000U;
      r.v[2][0] = 0;
      ASSERT_EQ(rj_internal_arith_v_fma_f32_w32(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | guest, 1,
                                                RJ_INTERNAL_ARITH_ALU_CLAMP, r.v[3], r.v[0], r.v[1],
                                                r.v[2], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      if (guest) {
        EXPECT_GT(r.v[3][0] & 0x7fffffffU, 0x7f800000U);
      } else {
        EXPECT_EQ(r.v[3][0], 0U);
      }
    }
  }
}

// Tiny loose results need raw-bit checks: fuzzy tolerances also accept minimum normal.
TEST(FpFmaF16, LooseTinyResults) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t a, b, instruction_flags, expected;
  } cases[] = {{0x07ff, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
               {0x87ff, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x8000},
               {0x0400, 0x3bff, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
               {0x0400, 0x3bff, 0, 0},
               {0x8400, 0x3bff, 0, 0x8000}};
  for (auto call : {rj_internal_arith_v_fma_f16_w32, rj_internal_arith_v_fma_f16_w32_gfx12}) {
    for (uint64_t cpu : supported_cpu_levels()) {
      for (const auto &sample : cases) {
        Registers<4, 32> r;
        r.v[0][0] = sample.a;
        r.v[1][0] = sample.b;
        r.v[2][0] = 0;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                       1, sample.instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0] & 0xffffU, sample.expected);
      }
    }
  }
}

// Exact literal witnesses for guest rounding, independent of host rounding controls.
TEST(FpFmaF64, GuestRounding) {
  using namespace rocjitsu::arith::test;
  const struct {
    double a, b, c;
    uint64_t expected[4];
    uint64_t instruction_flags = 0;
  } cases[] = {
      {1,
       0x1p-53,
       1,
       {0x3ff0000000000000ULL, 0x3ff0000000000001ULL, 0x3ff0000000000000ULL,
        0x3ff0000000000000ULL}},
      {-1,
       0x1p-53,
       -1,
       {0xbff0000000000000ULL, 0xbff0000000000000ULL, 0xbff0000000000001ULL,
        0xbff0000000000000ULL}},
      {1, 1, -1, {0, 0, 0x8000000000000000ULL, 0}},
      {0x1p-1074, 0.5, 0, {0, 1, 0, 0}},
      {0x1.fffffffffffffp1023,
       2,
       0,
       {0x7ff0000000000000ULL, 0x7ff0000000000000ULL, 0x7fefffffffffffffULL,
        0x7fefffffffffffffULL}},
      {0x1p1023,
       1,
       0,
       {0x7ff0000000000000ULL, 0x7ff0000000000000ULL, 0x7fefffffffffffffULL, 0x7fefffffffffffffULL},
       RJ_INTERNAL_ARITH_ALU_OMOD_2},
      {-0x1p1023,
       1,
       0,
       {0xfff0000000000000ULL, 0xffefffffffffffffULL, 0xfff0000000000000ULL, 0xffefffffffffffffULL},
       RJ_INTERNAL_ARITH_ALU_OMOD_2},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      for (const auto &sample : cases) {
        Registers<8, 32> r;
        const double inputs[] = {sample.a, sample.b, sample.c};
        for (int operand = 0; operand < 3; ++operand) {
          const uint64_t bits = std::bit_cast<uint64_t>(inputs[operand]);
          r.v[2 * operand][31] = uint32_t(bits);
          r.v[2 * operand + 1][31] = uint32_t(bits >> 32);
        }
        ASSERT_EQ(rj_internal_arith_v_fma_f64_w32_gfx12(
                      cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                          (uint64_t(rounding) << 24),
                      0x80000000U, sample.instruction_flags, r.v + 6, r.v, r.v + 2, r.v + 4,
                      nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(uint64_t(r.v[6][31]) | (uint64_t(r.v[7][31]) << 32), sample.expected[rounding]);
      }
    }
  }
}

// Tininess is judged after rounding. (1 - 2^-53) * 2^-1022 is exact at full precision, so it
// is tiny in every rounding mode although subnormal rounding can reach the smallest normal;
// (1 - 2^-52) * (2^-1022 + 2^-1074) is not tiny unless rounded down. Flushing outputs and OMOD
// zero tiny results, OMOD even when MODE keeps denormals. Adding the smallest subnormal to the
// first product puts the exact sum half an ULP above the smallest normal, so the recheck must
// include the addend. Expected results are gfx1201 captures of V_FMA_F64 (input denormals
// kept), in nearest, up, down and zero rounding.
TEST(FpFmaF64, RoundedMinimumNormal) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint64_t a, b, c, fp_flags;
    uint32_t instruction_flags;
    uint64_t expected[4];
  } cases[] = {
      {0x3fefffffffffffffULL,
       0x0010000000000000ULL,
       0,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
       0,
       {}},
      {0x3fefffffffffffffULL,
       0x0010000000000000ULL,
       0,
       0,
       0,
       {0x0010000000000000ULL, 0x0010000000000000ULL, 0x000fffffffffffffULL,
        0x000fffffffffffffULL}},
      {0x3fefffffffffffffULL, 0x0010000000000000ULL, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2, {}},
      {0x3fefffffffffffffULL,
       0x0010000000000000ULL,
       1,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
       0,
       {0x0010000000000000ULL, 0x0010000000000001ULL, 0x0010000000000000ULL,
        0x0010000000000000ULL}},
      {0x3fefffffffffffffULL,
       0x0010000000000000ULL,
       1,
       0,
       RJ_INTERNAL_ARITH_ALU_OMOD_2,
       {0x0020000000000000ULL, 0x0020000000000001ULL, 0x0020000000000000ULL,
        0x0020000000000000ULL}},
      {0x3feffffffffffffeULL,
       0x0010000000000001ULL,
       0,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
       0,
       {0x0010000000000000ULL, 0x0010000000000000ULL, 0, 0}},
      {0x3feffffffffffffeULL,
       0x0010000000000001ULL,
       0,
       0,
       RJ_INTERNAL_ARITH_ALU_OMOD_2,
       {0x0020000000000000ULL, 0x0020000000000000ULL, 0, 0}},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      for (const auto &test : cases) {
        for (unsigned rounding = 0; rounding < 4; ++rounding) {
          Registers<8, 32> r;
          write_fp(r.v, 0, 64, test.a);
          write_fp(r.v + 2, 0, 64, test.b);
          write_fp(r.v + 4, 0, 64, test.c);
          ASSERT_EQ(rj_internal_arith_v_fma_f64_w32_gfx12(
                        cpu | semantics | test.fp_flags | (uint64_t(rounding) << 24), 1,
                        test.instruction_flags, r.v + 6, r.v, r.v + 2, r.v + 4, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(read_fp(r.v + 6, 0, 64), test.expected[rounding])
              << std::hex << test.a << " * " << test.b << " + " << test.c << " rounding "
              << rounding;
        }
      }
    }
  }
}

// gfx1201 captures: an invalid FP64 FMA product (0 * infinity, after input flushing) gives the
// default NaN even when the addend is a NaN; otherwise the first NaN source is quieted.
template <int Lanes, typename Call> void check_fma_f64_nan(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  constexpr uint64_t infinity = 0x7ff0000000000000ULL, default_nan = 0xfff8000000000000ULL;
  constexpr uint64_t flush =
      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const struct {
    uint64_t a, b, c, flags, expected;
  } cases[] = {
      {0, infinity, 0x7ff4000000000001ULL, 0, default_nan},
      {0xfff0000000000000ULL, 0x8000000000000000ULL, 0x7ff8000000000005ULL, flush, default_nan},
      {infinity, 1, 0x7ff0000000000001ULL, flush, default_nan},
      {infinity, 1, 0x7ff0000000000001ULL, 0, 0x7ff8000000000001ULL},
      {0x7ff4000000000007ULL, 0x7ff8000000000009ULL, 0x7ff800000000000bULL, 0,
       0x7ffc000000000007ULL},
      {0x3ff0000000000000ULL, 0x7ff4000000000007ULL, 0x7ff800000000000bULL, flush,
       0x7ffc000000000007ULL},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      for (const auto &sample : cases) {
        for (uint64_t rounding = 0; rounding < 4; ++rounding) {
          for (bool alone : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << std::hex << cpu << '/' << semantics << '/' << sample.a << '/'
                         << sample.b << '/' << sample.c << '/' << rounding << '/' << alone);
            constexpr uint64_t one = 0x3ff0000000000000ULL, two = 0x4000000000000000ULL;
            Registers<8, Lanes> r;
            for (int lane = 0; lane < Lanes; ++lane) {
              const bool sampled = !alone || lane == 0;
              write_fp(r.v, lane, 64, sampled ? sample.a : one);
              write_fp(r.v + 2, lane, 64, sampled ? sample.b : one);
              write_fp(r.v + 4, lane, 64, sampled ? sample.c : one);
            }
            ASSERT_EQ(call(cpu | semantics | sample.flags | (rounding << 24), ~Mask(0), 0, r.v + 6,
                           r.v, r.v + 2, r.v + 4, nullptr),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < Lanes; ++lane) {
              EXPECT_EQ(read_fp(r.v + 6, lane, 64), !alone || lane == 0 ? sample.expected : two)
                  << lane;
            }
          }
        }
      }
    }
  }
}

TEST(FpFmaF64, NanPriority) {
  check_fma_f64_nan<32>(rj_internal_arith_v_fma_f64_w32_gfx12);
  check_fma_f64_nan<64>(rj_internal_arith_v_fma_f64_w64_gfx12);
}

namespace {
using rocjitsu::arith::test::CapturedGfx11;

// gfx1100 FMA_F64 lanes from the MODE.IEEE-clear corpus (hw1100-noieee): the first NaN source is
// returned unquieted, and 0 * infinity gives the default NaN even with a NaN addend. IEEE-set
// lanes are from the gfx1100 v2 capture (hw2-gfx1100).
const CapturedGfx11 fma_f64_lanes[] = {
    {"SignalingB", 0, 0x100, 0x0, 0x7ff0000000000001, 0x0, 0x7ff0000000000001},
    {"SignalingBRoundDown", 0, 0x15a, 0x0, 0x7ff0000000000001, 0x0, 0x7ff0000000000001},
    {"SignalingAddend", 0, 0x1f0, 0x0, 0x0, 0x7ff0000000000001, 0x7ff0000000000001},
    {"SignalingBeforeQuiet", 0, 0x1f0, 0x7ff0000000000001, 0x7ff8000000000000, 0x0,
     0x7ff0000000000001},
    {"InvalidProductQuietAddend", 0, 0x1f0, 0x7ff0000000000000, 0x0, 0x7ff8000000000000,
     0xfff8000000000000},
    {"NegC", RJ_INTERNAL_ARITH_ALU_NEG_C, 0x1f0, 0x7ff0000000000001, 0x0, 0x7ff8000000000000,
     0x7ff0000000000001},
    {"Div2", RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x100, 0x7ff0000000000001, 0x0, 0x0,
     0x7ff0000000000001},
    {"IeeeSetInvalidProductQuietAddend", 0, 0x300, 0x0, 0x7ff0000000000000, 0x7ff8000000000000,
     0xfff8000000000000},
};
} // namespace

TEST(FpFmaF64Gfx11, CapturedNans) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 64>(rj_internal_arith_v_fma_f64_w32, fma_f64_lanes);
  check_captured_gfx11_exact<64, 64>(rj_internal_arith_v_fma_f64_w64, fma_f64_lanes);
}

namespace {
// gfx1100 (W7900, mkm2) hw1100-noieee lanes (2026-09-25, MODE.IEEE clear): with input denormals
// kept and output denormals flushed (0x150), a tiny product added to min normal keeps min normal
// while 1.0 * min normal + min normal doubles it; with all denormals flushed (0x100) the tiny
// sum -min normal + min normal is +0. Max + tiny product toward zero stays max.
const CapturedGfx11 fma_f64_rules[] = {
    {"TinyProductPlusMinNormal", 0, 0x150, 0x0010000000000000, 0x0010000000000000,
     0x0010000000000000, 0x0010000000000000},
    {"MinNormalPlusMinNormal", 0, 0x150, 0x3ff0000000000000, 0x0010000000000000, 0x0010000000000000,
     0x0020000000000000},
    {"NegMinNormalPlusMinNormalFlushed", 0, 0x100, 0xbff0000000000000, 0x0010000000000000,
     0x0010000000000000, 0},
    {"MaxPlusTinyProductRoundZero", 0, 0x1ff, 0x3ff8000000000000, 0x0010000000000000,
     0x7fefffffffffffff, 0x7fefffffffffffff},
};
} // namespace

TEST(FpFmaF64Gfx11, CapturedTininess) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 64>(rj_internal_arith_v_fma_f64_w32, fma_f64_rules);
  check_captured_gfx11_exact<64, 64>(rj_internal_arith_v_fma_f64_w64, fma_f64_rules);
}

// Every CPU path applies the same CDNA OMOD underflow rule before flushing the output.
TEST(FpFmaF64Cdna, ScaledMinimumNormal) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (auto call :
         {rj_internal_arith_v_fma_f64_w32_gfx942, rj_internal_arith_v_fma_f64_w32_gfx950,
          rj_internal_arith_v_fma_f64_w32_gfx1250}) {
      // Output flushing precedes OMOD, which also canonicalizes tiny scaled results.
      for (bool flush_core : {false, true}) {
        if (call != rj_internal_arith_v_fma_f64_w32_gfx1250) {
          continue; // gfx942 disables OMOD when guest denormals are preserved.
        }
        Registers<8, 32> r;
        r.v[0][0] = 0;
        r.v[1][0] = flush_core ? 0x00080000U : 0x80100000U;
        r.v[2][0] = 0;
        r.v[3][0] = 0x3ff00000U;
        r.v[4][0] = r.v[5][0] = 0;
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               (flush_core ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
        ASSERT_EQ(call(flags, 1,
                       flush_core ? RJ_INTERNAL_ARITH_ALU_OMOD_2 : RJ_INTERNAL_ARITH_ALU_OMOD_HALF,
                       r.v + 6, r.v, r.v + 2, r.v + 4, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[6][0], 0U);
        EXPECT_EQ(r.v[7][0], 0U);
      }
      for (unsigned rounding = 0; rounding < 4; ++rounding) {
        Registers<8, 32> r;
        r.v[0][0] = 0xffffffffU;
        r.v[1][0] = 0x001fffffU;
        r.v[2][0] = 0;
        r.v[3][0] = 0x3ff00000U;
        r.v[4][0] = r.v[5][0] = 0;
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                               (uint64_t(rounding) << 24);
        ASSERT_EQ(call(flags, 1, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, r.v + 6, r.v, r.v + 2, r.v + 4,
                       nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[6][0], 0U);
        // MI300X, MI210 and RX 5700 XT flush 0x001fffff_ffffffff div:2 to +0 even under RNE and
        // RUP: tininess is judged before rounding. gfx1250 keeps rounding first.
        EXPECT_EQ(r.v[7][0], call == rj_internal_arith_v_fma_f64_w32_gfx1250 && rounding <= 1
                                 ? 0x00100000U
                                 : 0U);
      }
    }
  }
}

// Retain tiny-product and pre-packing flush witnesses from the retired VM helper tests.
TEST(FpFmaF16, TinyProductAndOutputFlush) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t rounding : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP,
                              RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      Registers<4, 32> r{};
      r.v[0][0] = r.v[1][0] = 1;
      r.v[2][0] = 0x7bff;
      const uint64_t flags = cpu | rounding | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
      ASSERT_EQ(rj_internal_arith_v_fma_f16_w32_gfx12(flags, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2],
                                                      nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(uint16_t(r.v[3][0]), rounding == RJ_INTERNAL_ARITH_FP_ROUND_UP ? 0x7c00U : 0x7bffU);
      for (uint32_t sign : {0U, 0x8000U}) {
        r.v[1][0] = r.v[2][0] = sign | 0x03ff;
        ASSERT_EQ(rj_internal_arith_v_fma_f16_w32_gfx12(
                      flags | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1, 0, r.v[3], r.v[0],
                      r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(uint16_t(r.v[3][0]), sign);
      }
    }
  }
}

// gfx1201 hardware-verified FP32 FMA exception rules: 0*inf+qNaN raises INVALID without
// INPUT_DENORM, inf-inf suppresses INPUT_DENORM, CLAMP suppresses all causes, and OMOD drops
// INX/UNF while keeping INV/DEN/OVF.
TEST(FpFmaF32Gfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t a, b, c;
    uint64_t fp_flags;
    uint32_t mode;
    uint32_t causes;
  } cases[] = {
      {0x3f800000U, 0x3f800000U, 0, 0, 0, 0},
      {0, 0x7f800000U, 0x7fc00000U, 0, 0, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
      {1, 0x7f800000U, 0x7fc00000U, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, 0,
       RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
      {1, 0x7f800000U, 0xff800000U, 0, 0, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
      {0x3f800000U, 0x3f800000U, 1, 0, 0,
       RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x7f7fffffU, 0x40000000U, 0, 0, 0,
       RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x7f7fffffU, 0x40000000U, 0, 0, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
      {0x7f000000U, 0x3f800000U, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW},
      {0x3f800001U, 0x3f800001U, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (const auto &sample : cases) {
        Registers<4, 32> r;
        r.v[0][0] = sample.a;
        r.v[1][0] = sample.b;
        r.v[2][0] = sample.c;
        uint32_t status = 0x80U;
        ASSERT_EQ(rj_internal_arith_v_fma_f32_w32_gfx12(cpu | semantics | sample.fp_flags, 1U,
                                                        sample.mode, r.v[3], r.v[0], r.v[1], r.v[2],
                                                        &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x80U | sample.causes);
      }
    }
  }
}

TEST(FpFmaF32Gfx12, UnderflowInUpperWave64Lane) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t mode : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      Registers<4, 64> r{};
      r.v[0][63] = 0x00800000;
      r.v[1][63] = 0x3f000001;
      r.v[2][63] = 0;
      r.v[3][0] = 0xdeadbeef;
      uint32_t status = 0x80000000;
      ASSERT_EQ(rj_internal_arith_v_fma_f32_w64_gfx12(cpu | mode, 1ULL << 63, 0, r.v[3], r.v[0],
                                                      r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][63], 0x00400000u);
      EXPECT_EQ(r.v[3][0], 0xdeadbeefu);
      EXPECT_EQ(status, 0x80000030u);
    }
  }
}

TEST(FpFmaF32Gfx10, StatusReadsActiveAliasesBeforeWriteback) {
  uint32_t av[64]{}, bv[64]{}, cv[64]{};
  const uint32_t *a = av, *b = bv, *c = cv;
  uint32_t *d = av;
  constexpr uint64_t last = 1ULL << 63;
  for (auto policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
    for (bool dx10_off : {false, true}) {
      for (uint32_t modifiers :
           {0u, uint32_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint32_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
        av[63] = 0x7f800001;
        av[0] = bv[0] = 1;
        uint32_t state = 0x100;
        const uint64_t flags = policy | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                               (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
        ASSERT_EQ(rj_internal_arith_v_fma_f32_w64_gfx10(flags, last, modifiers, d, a, b, c, &state),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(state,
                  0x100u | (dx10_off && !modifiers ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0u));
        EXPECT_EQ(av[0], 1u);
      }
    }
  }
  // Simultaneous DPP8 and DPP16 selectors are invalid before writeback.
  av[63] = 0x7f800001;
  uint32_t state = 0x100;
  EXPECT_EQ(rj_internal_arith_v_fma_f32_w64_gfx10(
                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, last,
                RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16, d, a, b, c, &state),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(av[63], 0x7f800001u);
  EXPECT_EQ(state, 0x100u);
}

// FMAC has no explicit C operand, so C modifiers are invalid with or without DPP.
TEST(FpFmacF32Gfx10, RejectsCModifiersOnEveryRoute) {
  constexpr uint64_t identity_dpp16 =
      RJ_INTERNAL_ARITH_DPP16 | (0xe4ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT);
  for (uint64_t mode : {uint64_t{RJ_INTERNAL_ARITH_SEMANTICS_LOOSE},
                        uint64_t{RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}}) {
    for (uint64_t c_modifier :
         {uint64_t{RJ_INTERNAL_ARITH_ALU_NEG_C}, uint64_t{RJ_INTERNAL_ARITH_ALU_ABS_C}}) {
      for (uint64_t route : {uint64_t{0}, identity_dpp16}) {
        for (int wave : {32, 64}) {
          uint32_t av[64], bv[64], dv[64];
          for (int i = 0; i < 64; ++i) {
            av[i] = bv[i] = 0x3f800000;
            dv[i] = 0xbf800000;
          }
          const uint32_t *a = av, *b = bv;
          uint32_t *d = dv;
          uint32_t state = 0x100;
          const uint64_t modifiers = c_modifier | route;
          const int status = wave == 32 ? rj_internal_arith_v_fmac_f32_w32_gfx10(
                                              mode, UINT32_MAX, modifiers, d, a, b, &state)
                                        : rj_internal_arith_v_fmac_f32_w64_gfx10(
                                              mode, UINT64_MAX, modifiers, d, a, b, &state);
          EXPECT_EQ(status, RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS)
              << "mode=" << mode << " modifier=" << c_modifier << " dpp=" << route
              << " wave=" << wave;
          EXPECT_EQ(dv[0], 0xbf800000u);
          EXPECT_EQ(dv[wave - 1], 0xbf800000u);
          EXPECT_EQ(state, 0x100u);
        }
      }
    }
  }
}

TEST(FpFmaF32, RoundingResidualAndOppositeSignsAcrossWave64) {
  using namespace rocjitsu::arith::test;
  for (const auto call :
       {rj_internal_arith_v_fma_f32_w64_gfx10, rj_internal_arith_v_fma_f32_w64_gfx12}) {
    const uint64_t profile =
        call == rj_internal_arith_v_fma_f32_w64_gfx10 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0;
    for (const uint64_t cpu : supported_cpu_levels()) {
      for (const uint64_t policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        Registers<4, 64> r{};
        r.v[0][0] = 0x7f800001; // inactive sNaN
        for (const auto sample :
             {std::array<uint32_t, 5>{0x3f800000, 0x3f800000, 0x00800000, 0x3f800000,
                                      RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
              {0x00800000, 0x3f800000, 0x3f800000, 0x3f800000, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
              {0x3f800000, 0x3fc00000, 0xbf000000, 0x3f800000, 0}}) {
          r.v[0][63] = sample[0];
          r.v[1][63] = sample[1];
          r.v[2][63] = sample[2];
          uint32_t state = 0x100;
          ASSERT_EQ(
              call(cpu | profile | policy, 1ULL << 63, 0, r.v[0], r.v[0], r.v[1], r.v[2], &state),
              RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[0][0], 0x7f800001u);
          EXPECT_EQ(r.v[0][63], sample[3]);
          EXPECT_EQ(state, 0x100u | sample[4]);
        }
      }
    }
  }
}

TEST(FpFmaF16, PackedAccumulatesBothSelectorsBeforeAliasedWave64Writeback) {
  using namespace rocjitsu::arith::test;
  for (const auto call :
       {rj_internal_arith_v_pk_fma_f16_w64_gfx11, rj_internal_arith_v_pk_fma_f16_w64_gfx1201}) {
    const uint64_t profile =
        call == rj_internal_arith_v_pk_fma_f16_w64_gfx11
            ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_IEEE_MODE
            : 0;
    for (const uint64_t cpu : supported_cpu_levels()) {
      for (const uint64_t policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        Registers<3, 64> r{};
        r.v[0][0] = 0xcafebabe;
        r.v[0][63] = 0x7c013c01;
        r.v[1][63] = 0x3c003c01;
        r.v[2][63] = 0x3c000001;
        uint32_t state = 0x100;
        ASSERT_EQ(
            call(cpu | policy | profile, 1ULL << 63, 0, r.v[0], r.v[0], r.v[1], r.v[2], &state),
            RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[0][0], 0xcafebabeu);
        EXPECT_EQ(r.v[0][63], 0x7e013c02u);
        EXPECT_EQ(state, 0x100u | RJ_INTERNAL_ARITH_EXCEPTION_INVALID |
                             RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM |
                             RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
      }
    }
  }
}
